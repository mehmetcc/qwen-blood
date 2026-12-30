// ============================================================================
// Full Attention: Q/K RMSNorm + Partial NeoX RoPE + KV Cache & GQA Decode
// ============================================================================

struct AttnPrepParams {
    uint num_q_heads;   // 16
    uint num_kv_heads;  // 4
    uint head_dim;      // 256
    uint rotary_dim;    // 64
    uint pos;           // current token position
    uint max_ctx;       // KV cache capacity
    float rope_theta;   // 1e7
    float eps;          // 1e-6
    uint norm_dtype;    // 0=F32, 1=F16, 2=BF16
    uint add_one;       // 0=MLX, 1=HF
};

kernel void attn_qk_norm_rope_kv_append(
    device const float* q_proj_out  [[buffer(0)]],
    device const float* k_proj_out  [[buffer(1)]],
    device const float* v_proj_out  [[buffer(2)]],
    device const uchar* q_norm_w    [[buffer(3)]],
    device const uchar* k_norm_w    [[buffer(4)]],
    device float* q_out             [[buffer(5)]],
    device float* gate_out          [[buffer(6)]],
    device cache_scalar* k_cache    [[buffer(7)]],
    device cache_scalar* v_cache    [[buffer(8)]],
    constant AttnPrepParams& p      [[buffer(9)]],
    uint head_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[256];
    threadgroup float shared_sum[8];
    uint half_rot = p.rotary_dim / 2u;
    float w_off = float(p.add_one);

    if (head_idx < p.num_q_heads) {
        device const float* src_q = q_proj_out + head_idx * (2u * p.head_dim);
        device const float* src_g = src_q + p.head_dim;
        float val = (tid < p.head_dim) ? src_q[tid] : 0.0f;
        if (tid < p.head_dim) {
            gate_out[head_idx * p.head_dim + tid] = src_g[tid];
        }
        float sq = simd_sum(val * val);
        if (simd_lane == 0u) shared_sum[simd_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float t = (simd_lane < 8u) ? shared_sum[simd_lane] : 0.0f;
            t = simd_sum(t);
            if (simd_lane == 0u) shared_sum[0] = rsqrt(t / float(p.head_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.head_dim) {
            float w = load_scalar_f32(q_norm_w, tid, p.norm_dtype) + w_off;
            buf[tid] = activation(val * shared_sum[0] * w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.head_dim) {
            float out_v = buf[tid];
            if (tid < half_rot) {
                float freq = 1.0f / pow(p.rope_theta, float(2u * tid) / float(p.rotary_dim));
                float angle = float(p.pos) * freq;
                float c = cos(angle);
                float s = sin(angle);
                out_v = buf[tid] * c - buf[tid + half_rot] * s;
            } else if (tid < p.rotary_dim) {
                uint j = tid - half_rot;
                float freq = 1.0f / pow(p.rope_theta, float(2u * j) / float(p.rotary_dim));
                float angle = float(p.pos) * freq;
                float c = cos(angle);
                float s = sin(angle);
                out_v = buf[j] * s + buf[tid] * c;
            }
            q_out[head_idx * p.head_dim + tid] = activation(out_v);
        }
    } else {
        uint kv_h = head_idx - p.num_q_heads;
        if (kv_h >= p.num_kv_heads) return;

        device const float* src_k = k_proj_out + kv_h * p.head_dim;
        device const float* src_v = v_proj_out + kv_h * p.head_dim;
        float val = (tid < p.head_dim) ? src_k[tid] : 0.0f;

        float sq = simd_sum(val * val);
        if (simd_lane == 0u) shared_sum[simd_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float t = (simd_lane < 8u) ? shared_sum[simd_lane] : 0.0f;
            t = simd_sum(t);
            if (simd_lane == 0u) shared_sum[0] = rsqrt(t / float(p.head_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.head_dim) {
            float w = load_scalar_f32(k_norm_w, tid, p.norm_dtype) + w_off;
            buf[tid] = activation(val * shared_sum[0] * w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.head_dim) {
            float out_k = buf[tid];
            if (tid < half_rot) {
                float freq = 1.0f / pow(p.rope_theta, float(2u * tid) / float(p.rotary_dim));
                float angle = float(p.pos) * freq;
                float c = cos(angle);
                float s = sin(angle);
                out_k = buf[tid] * c - buf[tid + half_rot] * s;
            } else if (tid < p.rotary_dim) {
                uint j = tid - half_rot;
                float freq = 1.0f / pow(p.rope_theta, float(2u * j) / float(p.rotary_dim));
                float angle = float(p.pos) * freq;
                float c = cos(angle);
                float s = sin(angle);
                out_k = buf[j] * s + buf[tid] * c;
            }
            uint64_t slot = (uint64_t(kv_h) * p.max_ctx + p.pos) * p.head_dim + tid;
            k_cache[slot] = cache_scalar(out_k);
            v_cache[slot] = cache_scalar(src_v[tid]);
        }
    }
}

struct GqaDecodeParams {
    uint num_q_heads;  // 16
    uint num_kv_heads; // 4
    uint head_dim;     // 256
    uint seq_len;      // pos + 1
    uint max_ctx;
    float scale;       // 1 / sqrt(head_dim)
};

kernel void gqa_decode_attn_gated(
    device const float* q_in           [[buffer(0)]],
    device const float* gate_in        [[buffer(1)]],
    device const cache_scalar* k_cache [[buffer(2)]],
    device const cache_scalar* v_cache [[buffer(3)]],
    device float* out                  [[buffer(4)]],
    constant GqaDecodeParams& p        [[buffer(5)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (qh >= p.num_q_heads) return;
    uint kv_h = qh / (p.num_q_heads / p.num_kv_heads);

    threadgroup float q_shared[256];
    threadgroup float shared_dot[8];
    threadgroup float shared_prob;

    float q_val = (tid < p.head_dim) ? q_in[qh * p.head_dim + tid] : 0.0f;
    if (tid < p.head_dim) q_shared[tid] = q_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const cache_scalar* k_head = k_cache + uint64_t(kv_h) * p.max_ctx * p.head_dim;
    device const cache_scalar* v_head = v_cache + uint64_t(kv_h) * p.max_ctx * p.head_dim;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_i = 0.0f;

    for (uint t = 0u; t < p.seq_len; ++t) {
        float k_val = (tid < p.head_dim) ? float(k_head[uint64_t(t) * p.head_dim + tid]) : 0.0f;
        float partial = simd_sum(q_val * k_val);
        if (simd_lane == 0u) shared_dot[simd_id] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            float dot_val = (simd_lane < 8u) ? shared_dot[simd_lane] : 0.0f;
            dot_val = simd_sum(dot_val) * p.scale;
            if (simd_lane == 0u) shared_prob = dot_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = shared_prob;
        float v_val = (tid < p.head_dim) ? float(v_head[uint64_t(t) * p.head_dim + tid]) : 0.0f;
        if (t == 0u) {
            m_i = score;
            l_i = 1.0f;
            o_i = v_val;
        } else {
            float m_new = max(m_i, score);
            float alpha = exp(m_i - m_new);
            float beta = exp(score - m_new);
            o_i = o_i * alpha + beta * v_val;
            l_i = l_i * alpha + beta;
            m_i = m_new;
        }
    }

    if (tid < p.head_dim) {
        float attn_out = o_i / l_i;
        float g_val = gate_in[qh * p.head_dim + tid];
        out[qh * p.head_dim + tid] = activation(activation(attn_out) * activation(sigmoid_f32(g_val)));
    }
}

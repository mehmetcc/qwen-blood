#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Helpers: BF16 / F16 conversion & activations
// ============================================================================

inline float load_scalar_f32(device const uchar* base, uint idx, uint dtype_code) {
    if (dtype_code == 0u) {
        return ((device const float*)base)[idx];
    } else if (dtype_code == 1u) {
        return float(((device const half*)base)[idx]);
    } else {
        // BF16 (dtype_code == 2)
        ushort h = ((device const ushort*)base)[idx];
        return as_type<float>(uint(h) << 16);
    }
}

inline float load_scale_or_bias(device const uchar* base, uint idx, uint dtype_code) {
    if (dtype_code == 1u) {
        return float(((device const half*)base)[idx]);
    } else {
        ushort h = ((device const ushort*)base)[idx];
        return as_type<float>(uint(h) << 16);
    }
}

// Keep fp32 accumulators and recurrent state. Materialized activations follow
// the embedding dtype, including rounding between projections and residual adds.
#if QB_ACTIVATION_DTYPE == 2
typedef bfloat cache_scalar;
inline float activation(float x) { return float(bfloat(x)); }
#elif QB_ACTIVATION_DTYPE == 1
typedef half cache_scalar;
inline float activation(float x) { return float(half(x)); }
#else
typedef half cache_scalar;
inline float activation(float x) { return x; }
#endif

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

// ============================================================================
// 1. 4-bit Affine Embedding Lookup (embed_tokens)
// ============================================================================

struct EmbedParams {
    uint token_id;
    uint hidden_size;
    uint group_size;
    uint scale_dtype; // 1=F16, 2=BF16
};

kernel void embed_q4_affine(
    device const uint* w_packed [[buffer(0)]],
    device const uchar* scales  [[buffer(1)]],
    device const uchar* biases  [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant EmbedParams& p     [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.hidden_size) return;
    uint words_per_row = p.hidden_size / 8u;
    uint groups_per_row = p.hidden_size / p.group_size;
    uint word_idx = tid / 8u;
    uint nib_idx = tid & 7u;
    uint grp_idx = tid / p.group_size;

    uint word = w_packed[uint64_t(p.token_id) * words_per_row + word_idx];
    float q = float((word >> (nib_idx * 4u)) & 0xFu);
    uint sb_idx = p.token_id * groups_per_row + grp_idx;
    float s = load_scale_or_bias(scales, sb_idx, p.scale_dtype);
    float b = load_scale_or_bias(biases, sb_idx, p.scale_dtype);
    out[tid] = activation(fma(q, s, b));
}

// ============================================================================
// 2. RMSNorm (f32 input -> f32 output, supports F32/F16/BF16 weight + optional +1 offset)
// ============================================================================

struct RmsNormParams {
    uint dim;
    float eps;
    uint weight_dtype; // 0=F32, 1=F16, 2=BF16
    uint add_one;      // 0=MLX baked, 1=HF offset
};

kernel void rmsnorm_f32(
    device const float* x       [[buffer(0)]],
    device const uchar* weight  [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant RmsNormParams& p   [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float shared_sum[8];
    float acc = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = x[i];
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        shared_sum[simd_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simds = (tg_size + 31u) / 32u;
    float total = 0.0f;
    if (simd_id == 0u) {
        total = (simd_lane < num_simds) ? shared_sum[simd_lane] : 0.0f;
        total = simd_sum(total);
        if (simd_lane == 0u) {
            shared_sum[0] = rsqrt(total / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_sum[0];
    float offset = float(p.add_one);
    for (uint i = tid; i < p.dim; i += tg_size) {
        float w = load_scalar_f32(weight, i, p.weight_dtype) + offset;
        out[i] = activation(x[i] * inv_rms * w);
    }
}

// ============================================================================
// 3. MLX 4-bit Affine GEMV (group_size = 64, M3 32-thread simdgroup optimized)
//    Each simdgroup computes 1 output row; 8 simdgroups per threadgroup (256 threads).
//    Each lane processes 1 full uint32 word (8 nibbles) per step -> 256 cols/iter.
//    Supports optional residual accumulate (add_residual != 0).
// ============================================================================

struct GemvQ4Params {
    uint out_features;
    uint in_features;
    uint group_size;   // 64
    uint scale_dtype;  // 1=F16, 2=BF16
    uint add_residual; // 0: out[r] = sum, 1: out[r] += sum
};

kernel void gemv_q4_affine(
    device const uint* w_packed [[buffer(0)]],
    device const uchar* scales  [[buffer(1)]],
    device const uchar* biases  [[buffer(2)]],
    device const float* x       [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant GemvQ4Params& p    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id * 8u + simd_id;
    if (row >= p.out_features) return;

    uint words_per_row = p.in_features / 8u;
    uint groups_per_row = p.in_features / 64u;
    device const uint* w_row = w_packed + uint64_t(row) * words_per_row;
    uint sb_row_base = row * groups_per_row;

    // 32 lanes * 8 elements = 256 elements = 4 groups of 64 per iteration
    // Lane l handles word (iter * 32 + l), which belongs to group ((iter * 32 + l) / 8)
    float acc = 0.0f;
    for (uint w_idx = simd_lane; w_idx < words_per_row; w_idx += 32u) {
        uint word = w_row[w_idx];
        uint grp = w_idx >> 3; // w_idx / 8 since group_size = 64 = 8 words
        float s = load_scale_or_bias(scales, sb_row_base + grp, p.scale_dtype);
        float b = load_scale_or_bias(biases, sb_row_base + grp, p.scale_dtype);

        uint col = w_idx * 8u;
        float4 x0 = ((device const float4*)(x + col))[0];
        float4 x1 = ((device const float4*)(x + col))[1];

        float q0 = float((word      ) & 0xFu);
        float q1 = float((word >>  4) & 0xFu);
        float q2 = float((word >>  8) & 0xFu);
        float q3 = float((word >> 12) & 0xFu);
        float q4 = float((word >> 16) & 0xFu);
        float q5 = float((word >> 20) & 0xFu);
        float q6 = float((word >> 24) & 0xFu);
        float q7 = float((word >> 28) & 0xFu);

        float dot_q = q0 * x0.x + q1 * x0.y + q2 * x0.z + q3 * x0.w
                    + q4 * x1.x + q5 * x1.y + q6 * x1.z + q7 * x1.w;
        float sum_x = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        acc = fma(dot_q, s, fma(sum_x, b, acc));
    }

    float sum = simd_sum(acc);
    if (simd_lane == 0u) {
        if (p.add_residual != 0u) {
            out[row] = activation(out[row] + activation(sum));
        } else {
            out[row] = activation(sum);
        }
    }
}

// ============================================================================
// 4. Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
// ============================================================================

kernel void fused_swiglu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    out[tid] = activation(silu_f32(gate[tid]) * up[tid]);
}

// ============================================================================
// 5. Fused DeltaNet 1D Depthwise Conv Shift + SiLU
//    conv_state: [K-1, conv_dim] (K=4 => 3 rows of 8192 floats)
//    conv_w: [conv_dim, 4] (MLX layout: shape[-1]==1) or [conv_dim, 1, 4] (same contiguous 4 elements per channel!)
// ============================================================================

struct ConvStepParams {
    uint conv_dim;
    uint kernel_size; // 4
    uint w_dtype;     // 0=F32, 1=F16, 2=BF16
};

kernel void deltanet_conv_silu_step(
    device const float* qkv_in   [[buffer(0)]], // [conv_dim]
    device float* conv_state     [[buffer(1)]], // [(K-1) * conv_dim]
    device const uchar* conv_w   [[buffer(2)]], // [conv_dim * K]
    device float* conv_out       [[buffer(3)]], // [conv_dim]
    constant ConvStepParams& p   [[buffer(4)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.conv_dim) return;
    // State rows: s0 = t-3, s1 = t-2, s2 = t-1, new = qkv_in[c]
    float s0 = conv_state[0u * p.conv_dim + c];
    float s1 = conv_state[1u * p.conv_dim + c];
    float s2 = conv_state[2u * p.conv_dim + c];
    float s3 = qkv_in[c];

    // Shift state in place: [s1, s2, s3]
    conv_state[0u * p.conv_dim + c] = s1;
    conv_state[1u * p.conv_dim + c] = s2;
    conv_state[2u * p.conv_dim + c] = s3;

    uint w_base = c * 4u;
    float w0 = load_scalar_f32(conv_w, w_base + 0u, p.w_dtype);
    float w1 = load_scalar_f32(conv_w, w_base + 1u, p.w_dtype);
    float w2 = load_scalar_f32(conv_w, w_base + 2u, p.w_dtype);
    float w3 = load_scalar_f32(conv_w, w_base + 3u, p.w_dtype);

    float y = fma(s0, w0, fma(s1, w1, fma(s2, w2, s3 * w3)));
    conv_out[c] = activation(silu_f32(activation(y)));
}

// ============================================================================
// 6. Fused Gated DeltaNet Recurrent Step + RMSNormGated
//    1 threadgroup per value head `hv` (grid: num_v_heads = 32, TG: 256 threads = 8 simdgroups).
//    - Normalizes q[hk] and k[hk] in threadgroup memory (L2 norm, q *= 1/sqrt(dk))
//    - Computes g = exp(-exp(A_log[hv]) * softplus(a[hv] + dt_bias[hv])) and beta = sigmoid(b[hv])
//    - Each simdgroup updates 16 rows of dv (128 / 8 = 16); each of 32 lanes owns 4 dk cols (32*4 = 128)!
//    - Single read + single write of S[hv, dv, dk] in fp32
//    - Fused RMSNormGated(y[hv, :], norm_w, z[hv, :]) -> out[hv, :]
// ============================================================================

struct DeltaNetParams {
    uint num_k_heads; // 16
    uint num_v_heads; // 32
    uint head_k_dim;  // 128
    uint head_v_dim;  // 128
    float eps;        // 1e-6
    uint a_log_dtype; // 0=F32, 1=F16, 2=BF16
    uint dt_dtype;    // 0=F32, 1=F16, 2=BF16
    uint norm_dtype;  // 0=F32, 1=F16, 2=BF16
};

kernel void deltanet_recurrent_step(
    device const float* conv_out [[buffer(0)]], // [q(key_dim), k(key_dim), v(value_dim)]
    device const float* z_in     [[buffer(1)]], // [num_v_heads * head_v_dim]
    device const float* a_in     [[buffer(2)]], // [num_v_heads]
    device const float* b_in     [[buffer(3)]], // [num_v_heads]
    device const uchar* a_log    [[buffer(4)]], // [num_v_heads]
    device const uchar* dt_bias  [[buffer(5)]], // [num_v_heads]
    device const uchar* norm_w   [[buffer(6)]], // [head_v_dim]
    device float* state          [[buffer(7)]], // [num_v_heads * head_v_dim * head_k_dim] fp32
    device float* out            [[buffer(8)]], // [num_v_heads * head_v_dim]
    constant DeltaNetParams& p   [[buffer(9)]],
    uint hv [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (hv >= p.num_v_heads) return;

    uint key_dim = p.num_k_heads * p.head_k_dim;
    uint repeat_factor = p.num_v_heads / p.num_k_heads;
    uint hk = hv / repeat_factor;

    threadgroup float q_shared[128];
    threadgroup float k_shared[128];
    threadgroup float y_shared[128];
    threadgroup float tg_scalars[8];

    // Step 1: Load q[hk] and k[hk] into threadgroup memory & L2-normalize
    if (tid < 128u) {
        q_shared[tid] = conv_out[hk * 128u + tid];
        k_shared[tid] = conv_out[key_dim + hk * 128u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup 0 computes L2 norm of q, simdgroup 1 computes L2 norm of k
    if (simd_id == 0u) {
        float q2 = 0.0f;
        for (uint i = simd_lane; i < 128u; i += 32u) {
            float v = q_shared[i];
            q2 = fma(v, v, q2);
        }
        q2 = simd_sum(q2);
        if (simd_lane == 0u) {
            // normalize_qk: inv_scale = 1/sqrt(128), q = (q / sqrt(sum(q^2) + eps)) * inv_scale
            tg_scalars[0] = rsqrt((q2 + p.eps) / float(p.head_k_dim));
        }
    } else if (simd_id == 1u) {
        float k2 = 0.0f;
        for (uint i = simd_lane; i < 128u; i += 32u) {
            float v = k_shared[i];
            k2 = fma(v, v, k2);
        }
        k2 = simd_sum(k2);
        if (simd_lane == 0u) {
            tg_scalars[1] = rsqrt((k2 + p.eps) / float(p.head_k_dim));
        }
    } else if (simd_id == 2u && simd_lane == 0u) {
        float alog = load_scalar_f32(a_log, hv, p.a_log_dtype);
        float dtb = load_scalar_f32(dt_bias, hv, p.dt_dtype);
        float g = exp(-exp(alog) * activation(softplus_f32(activation(a_in[hv] + dtb))));
        float beta = activation(sigmoid_f32(b_in[hv]));
        tg_scalars[2] = g;
        tg_scalars[3] = beta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        q_shared[tid] = activation(activation(q_shared[tid] * tg_scalars[0]) / float(p.head_k_dim));
        k_shared[tid] = activation(activation(k_shared[tid] * tg_scalars[1]) * activation(rsqrt(float(p.head_k_dim))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g = tg_scalars[2];
    float beta = tg_scalars[3];

    // Load 4 k and 4 q values for this lane (lane l owns dk = 4*l .. 4*l+3)
    uint dk0 = simd_lane * 4u;
    float4 kv = float4(k_shared[dk0], k_shared[dk0 + 1u], k_shared[dk0 + 2u], k_shared[dk0 + 3u]);
    float4 qv = float4(q_shared[dk0], q_shared[dk0 + 1u], q_shared[dk0 + 2u], q_shared[dk0 + 3u]);

    device const float* v_head = conv_out + 2u * key_dim + hv * 128u;
    device float* s_head = state + uint64_t(hv) * 128u * 128u;

    // Step 2: Each of 8 simdgroups processes 16 rows of dv (0..127)
    for (uint dv = simd_id; dv < 128u; dv += 8u) {
        device float4* s_row = (device float4*)(s_head + dv * 128u);
        float4 sv = s_row[simd_lane] * g;

        float kv_mem = simd_sum(dot(sv, kv));
        float delta = (v_head[dv] - kv_mem) * beta;

        sv = fma(kv, float4(delta), sv);
        s_row[simd_lane] = sv;

        float y_val = simd_sum(dot(sv, qv));
        if (simd_lane == 0u) {
            y_shared[dv] = activation(y_val);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Fused RMSNormGated(y_shared, norm_w, z_in[hv])
    if (simd_id == 0u) {
        float y2 = 0.0f;
        for (uint i = simd_lane; i < 128u; i += 32u) {
            float v = y_shared[i];
            y2 = fma(v, v, y2);
        }
        y2 = simd_sum(y2);
        if (simd_lane == 0u) {
            tg_scalars[4] = rsqrt(y2 / 128.0f + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        float inv_rms = tg_scalars[4];
        float nw = load_scalar_f32(norm_w, tid, p.norm_dtype);
        float z_val = z_in[hv * 128u + tid];
        float normed = y_shared[tid] * inv_rms * nw;
        out[hv * 128u + tid] = activation(activation(normed) * silu_f32(z_val));
    }
}

// ============================================================================
// 7. Full Attention: Fused Q/K RMSNorm + Partial NeoX RoPE + KV Cache Append
//    q_proj_out layout: [num_heads, 2 * head_dim] where first head_dim is Q, second is gate
//    Writes normalized+rotated Q to q_out [num_heads, head_dim] and gate to gate_out [num_heads, head_dim]
//    Writes normalized+rotated K and V to kv_cache at slot `pos` (fp16)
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
    device const float* q_proj_out [[buffer(0)]], // [num_q_heads * 2 * head_dim]
    device const float* k_proj_out [[buffer(1)]], // [num_kv_heads * head_dim]
    device const float* v_proj_out [[buffer(2)]], // [num_kv_heads * head_dim]
    device const uchar* q_norm_w   [[buffer(3)]], // [head_dim]
    device const uchar* k_norm_w   [[buffer(4)]], // [head_dim]
    device float* q_out            [[buffer(5)]], // [num_q_heads * head_dim]
    device float* gate_out         [[buffer(6)]], // [num_q_heads * head_dim]
    device cache_scalar* k_cache           [[buffer(7)]], // [num_kv_heads * max_ctx * head_dim]
    device cache_scalar* v_cache           [[buffer(8)]], // [num_kv_heads * max_ctx * head_dim]
    constant AttnPrepParams& p     [[buffer(9)]],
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
        // Process Q head + copy gate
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
        // Process K & V head (head_idx in num_q_heads .. num_q_heads + num_kv_heads - 1)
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

// ============================================================================
// 8. Fused GQA Decode Attention + Sigmoid Output Gate
//    1 threadgroup (256 threads) per Q head (grid: num_q_heads = 16).
//    Online softmax in fp32 over seq_len = pos + 1 tokens.
// ============================================================================

struct GqaDecodeParams {
    uint num_q_heads;  // 16
    uint num_kv_heads; // 4
    uint head_dim;     // 256
    uint seq_len;      // pos + 1
    uint max_ctx;
    float scale;       // 1 / sqrt(head_dim)
};

kernel void gqa_decode_attn_gated(
    device const float* q_in    [[buffer(0)]], // [num_q_heads * head_dim]
    device const float* gate_in [[buffer(1)]], // [num_q_heads * head_dim]
    device const cache_scalar* k_cache  [[buffer(2)]], // [num_kv_heads * max_ctx * head_dim]
    device const cache_scalar* v_cache  [[buffer(3)]], // [num_kv_heads * max_ctx * head_dim]
    device float* out           [[buffer(4)]], // [num_q_heads * head_dim]
    constant GqaDecodeParams& p [[buffer(5)]],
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
    float o_i = 0.0f; // Each thread tid owns output dimension tid (0..255)!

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

// ============================================================================
// 9. GPU Argmax (for deterministic greedy decoding without copying 248.3k logits)
// ============================================================================

kernel void argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_idx       [[buffer(1)]],
    constant uint& vocab_size  [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_val[8];
    threadgroup uint tg_idx[8];

    float best_v = -FLT_MAX;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < vocab_size; i += tg_size) {
        float v = logits[i];
        if (best_i == 0xFFFFFFFFu || v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Simdgroup reduction (guarded for inactive lanes when vocab_size < tg_size)
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (oi != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }

    if (simd_lane == 0u) {
        tg_val[simd_id] = best_v;
        tg_idx[simd_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = tg_val[0];
        uint fi = tg_idx[0];
        uint num_simds = (tg_size + 31u) / 32u;
        for (uint s = 1u; s < num_simds; ++s) {
            uint si = tg_idx[s];
            if (si != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || tg_val[s] > fv || (tg_val[s] == fv && si < fi))) {
                fv = tg_val[s];
                fi = si;
            }
        }
        out_idx[0] = (fi == 0xFFFFFFFFu) ? 0u : fi;
    }
}

// One group computes eight prompt tokens by 32 output rows. Each packed weight
// is expanded once per tile, and the recurrent kernels still run in token order.
struct GemmParams {
    uint rows, cols, group_size, dtype, residual, tokens, stride;
};

kernel void gemm_q4_affine(
    device const uint* packed [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const uchar* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float inputs[8 * 64], weights[32 * 64], result[8 * 32];
    simdgroup_float8x8 acc(0.0f);
    for (uint k = 0; k < p.cols; k += 64) {
        for (uint i = tid; i < 8 * 64; i += 128) {
            uint token = tile.y * 8 + i / 64;
            inputs[i] = token < p.tokens ? x[token * p.stride + k + i % 64] : 0.0f;
        }
        for (uint word = tid; word < 32 * 8; word += 128) {
            uint row = tile.x * 32 + word / 8;
            uint bits = 0;
            float scale = 0, bias = 0;
            if (row < p.rows) {
                bits = packed[row * (p.cols / 8) + k / 8 + word % 8];
                uint group = row * (p.cols / 64) + k / 64;
                scale = load_scale_or_bias(scales, group, p.dtype);
                bias = load_scale_or_bias(biases, group, p.dtype);
            }
            for (uint n = 0; n < 8; ++n) {
                weights[word * 8 + n] = activation(fma(float(bits & 15), scale, bias));
                bits >>= 4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint col = 0; col < 64; col += 8) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, inputs + col, 64);
            simdgroup_load(b, weights + simd * 8 * 64 + col, 64, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, result + simd * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 8 * 32; i += 128) {
        uint token = tile.y * 8 + i / 32, row = tile.x * 32 + i % 32;
        if (token < p.tokens && row < p.rows) {
            uint at = token * p.stride + row;
            float v = activation(result[i]);
            out[at] = p.residual ? activation(out[at] + v) : v;
        }
    }
}

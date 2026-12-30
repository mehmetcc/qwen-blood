// ============================================================================
// Gated DeltaNet: 1D Depthwise Conv Shift + SiLU & Fused Recurrent Step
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
    float s0 = conv_state[0u * p.conv_dim + c];
    float s1 = conv_state[1u * p.conv_dim + c];
    float s2 = conv_state[2u * p.conv_dim + c];
    float s3 = qkv_in[c];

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

    if (tid < 128u) {
        q_shared[tid] = conv_out[hk * 128u + tid];
        k_shared[tid] = conv_out[key_dim + hk * 128u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float q2 = 0.0f;
        for (uint i = simd_lane; i < 128u; i += 32u) {
            float v = q_shared[i];
            q2 = fma(v, v, q2);
        }
        q2 = simd_sum(q2);
        if (simd_lane == 0u) {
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

    uint dk0 = simd_lane * 4u;
    float4 kv = float4(k_shared[dk0], k_shared[dk0 + 1u], k_shared[dk0 + 2u], k_shared[dk0 + 3u]);
    float4 qv = float4(q_shared[dk0], q_shared[dk0 + 1u], q_shared[dk0 + 2u], q_shared[dk0 + 3u]);

    device const float* v_head = conv_out + 2u * key_dim + hv * 128u;
    device float* s_head = state + uint64_t(hv) * 128u * 128u;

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

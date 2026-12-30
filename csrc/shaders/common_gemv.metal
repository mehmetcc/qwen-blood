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

    float acc = 0.0f;
    for (uint w_idx = simd_lane; w_idx < words_per_row; w_idx += 32u) {
        uint word = w_row[w_idx];
        uint grp = w_idx >> 3;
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
// 4. Batched MLX 4-bit Affine GEMM (8 tokens x 32 rows per threadgroup)
// ============================================================================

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

// ============================================================================
// 5. Fused SwiGLU & GPU Argmax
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

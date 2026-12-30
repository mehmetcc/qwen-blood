#include "metal_internal.h"

typedef struct { uint32_t token_id, hidden_size, group_size, scale_dtype; } EmbedParamsC;
typedef struct { uint32_t dim; float eps; uint32_t weight_dtype, add_one; } RmsNormParamsC;
typedef struct { uint32_t out_features, in_features, group_size, scale_dtype, add_residual; } GemvQ4ParamsC;
typedef struct { uint32_t conv_dim, kernel_size, w_dtype; } ConvStepParamsC;
typedef struct {
    uint32_t num_k_heads, num_v_heads, head_k_dim, head_v_dim;
    float eps;
    uint32_t a_log_dtype, dt_dtype, norm_dtype;
} DeltaNetParamsC;
typedef struct {
    uint32_t num_q_heads, num_kv_heads, head_dim, rotary_dim, pos, max_ctx;
    float rope_theta, eps;
    uint32_t norm_dtype, add_one;
} AttnPrepParamsC;
typedef struct {
    uint32_t num_q_heads, num_kv_heads, head_dim, seq_len, max_ctx;
    float scale;
} GqaDecodeParamsC;

int32_t qb_op_embed_q4(
    uint32_t w_buf, uint64_t w_off,
    uint32_t s_buf, uint64_t s_off,
    uint32_t b_buf, uint64_t b_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t token_id, uint32_t hidden_size, uint32_t group_size, uint32_t scale_dtype)
{
    if (!g_enc) return -1;
    id<MTLBuffer> bw = qb_get_buf(w_buf, w_off);
    id<MTLBuffer> bs = qb_get_buf(s_buf, s_off);
    id<MTLBuffer> bb = qb_get_buf(b_buf, b_off);
    id<MTLBuffer> bo = qb_get_buf(out_buf, out_off);
    if (!bw || !bs || !bb || !bo) return -2;

    EmbedParamsC p = { token_id, hidden_size, group_size, scale_dtype };
    [g_enc setComputePipelineState:g_pso_embed_q4];
    [g_enc setBuffer:bw offset:(NSUInteger)w_off atIndex:0];
    [g_enc setBuffer:bs offset:(NSUInteger)s_off atIndex:1];
    [g_enc setBuffer:bb offset:(NSUInteger)b_off atIndex:2];
    [g_enc setBuffer:bo offset:(NSUInteger)out_off atIndex:3];
    [g_enc setBytes:&p length:sizeof(p) atIndex:4];
    [g_enc dispatchThreads:MTLSizeMake(hidden_size, 1, 1)
     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int32_t qb_op_rmsnorm(
    uint32_t x_buf, uint64_t x_off,
    uint32_t w_buf, uint64_t w_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t dim, float eps, uint32_t w_dtype, uint32_t add_one)
{
    if (!g_enc) return -1;
    id<MTLBuffer> bx = qb_get_buf(x_buf, x_off);
    id<MTLBuffer> bw = qb_get_buf(w_buf, w_off);
    id<MTLBuffer> bo = qb_get_buf(out_buf, out_off);
    if (!bx || !bw || !bo) return -2;

    RmsNormParamsC p = { dim, eps, w_dtype, add_one };
    [g_enc setComputePipelineState:g_pso_rmsnorm];
    [g_enc setBuffer:bx offset:(NSUInteger)x_off atIndex:0];
    [g_enc setBuffer:bw offset:(NSUInteger)w_off atIndex:1];
    [g_enc setBuffer:bo offset:(NSUInteger)out_off atIndex:2];
    [g_enc setBytes:&p length:sizeof(p) atIndex:3];
    [g_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int32_t qb_op_gemv_q4(
    uint32_t w_buf, uint64_t w_off,
    uint32_t s_buf, uint64_t s_off,
    uint32_t b_buf, uint64_t b_off,
    uint32_t x_buf, uint64_t x_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t out_features, uint32_t in_features,
    uint32_t group_size, uint32_t scale_dtype, uint32_t add_residual)
{
    if (!g_enc) return -1;
    id<MTLBuffer> bw = qb_get_buf(w_buf, w_off);
    id<MTLBuffer> bs = qb_get_buf(s_buf, s_off);
    id<MTLBuffer> bb = qb_get_buf(b_buf, b_off);
    id<MTLBuffer> bx = qb_get_buf(x_buf, x_off);
    id<MTLBuffer> bo = qb_get_buf(out_buf, out_off);
    if (!bw || !bs || !bb || !bx || !bo) return -2;

    GemvQ4ParamsC p = { out_features, in_features, group_size, scale_dtype, add_residual };
    uint32_t n_tg = (out_features + 7u) / 8u;
    [g_enc setComputePipelineState:g_pso_gemv_q4];
    [g_enc setBuffer:bw offset:(NSUInteger)w_off atIndex:0];
    [g_enc setBuffer:bs offset:(NSUInteger)s_off atIndex:1];
    [g_enc setBuffer:bb offset:(NSUInteger)b_off atIndex:2];
    [g_enc setBuffer:bx offset:(NSUInteger)x_off atIndex:3];
    [g_enc setBuffer:bo offset:(NSUInteger)out_off atIndex:4];
    [g_enc setBytes:&p length:sizeof(p) atIndex:5];
    [g_enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int32_t qb_op_gemm_q4(
    uint32_t w_buf, uint64_t w_off,
    uint32_t s_buf, uint64_t s_off,
    uint32_t b_buf, uint64_t b_off,
    uint32_t x_buf, uint64_t x_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t out_features, uint32_t in_features,
    uint32_t group_size, uint32_t scale_dtype, uint32_t add_residual, uint32_t tokens, uint32_t stride)
{
    if (!g_enc) return -1;
    if (!tokens || tokens > 32 || !out_features || !in_features ||
        group_size != 64 || in_features % 64 || scale_dtype < 1 || scale_dtype > 2 ||
        stride < in_features || stride < out_features || stride % 2) return -2;
    id<MTLBuffer> bw = qb_get_buf(w_buf, w_off);
    id<MTLBuffer> bs = qb_get_buf(s_buf, s_off);
    id<MTLBuffer> bb = qb_get_buf(b_buf, b_off);
    id<MTLBuffer> bx = qb_get_buf(x_buf, x_off);
    id<MTLBuffer> bo = qb_get_buf(out_buf, out_off);
    uint64_t elements = (uint64_t)out_features * in_features;
    uint64_t last_row = (uint64_t)(tokens - 1) * stride;
    if (!bw || !bs || !bb || !bx || !bo ||
        elements / 2 > g_slots[w_buf].size_bytes - w_off ||
        elements / 32 > g_slots[s_buf].size_bytes - s_off ||
        elements / 32 > g_slots[b_buf].size_bytes - b_off ||
        (last_row + in_features) * 4 > g_slots[x_buf].size_bytes - x_off ||
        (last_row + out_features) * 4 > g_slots[out_buf].size_bytes - out_off) return -2;

    uint32_t p[] = {out_features, in_features, group_size, scale_dtype, add_residual, tokens, stride};
    uint32_t n_tg = (out_features + 31u) / 32u;
    [g_enc setComputePipelineState:g_pso_gemm_q4];
    [g_enc setBuffer:bw offset:(NSUInteger)w_off atIndex:0];
    [g_enc setBuffer:bs offset:(NSUInteger)s_off atIndex:1];
    [g_enc setBuffer:bb offset:(NSUInteger)b_off atIndex:2];
    [g_enc setBuffer:bx offset:(NSUInteger)x_off atIndex:3];
    [g_enc setBuffer:bo offset:(NSUInteger)out_off atIndex:4];
    [g_enc setBytes:&p length:sizeof(p) atIndex:5];
    [g_enc dispatchThreadgroups:MTLSizeMake(n_tg, (tokens + 7u) / 8u, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 0;
}

int32_t qb_op_swiglu(
    uint32_t gate_buf, uint64_t gate_off,
    uint32_t up_buf, uint64_t up_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t n)
{
    if (!g_enc) return -1;
    id<MTLBuffer> bg = qb_get_buf(gate_buf, gate_off);
    id<MTLBuffer> bu = qb_get_buf(up_buf, up_off);
    id<MTLBuffer> bo = qb_get_buf(out_buf, out_off);
    if (!bg || !bu || !bo) return -2;

    [g_enc setComputePipelineState:g_pso_swiglu];
    [g_enc setBuffer:bg offset:(NSUInteger)gate_off atIndex:0];
    [g_enc setBuffer:bu offset:(NSUInteger)up_off atIndex:1];
    [g_enc setBuffer:bo offset:(NSUInteger)out_off atIndex:2];
    [g_enc setBytes:&n length:sizeof(n) atIndex:3];
    [g_enc dispatchThreads:MTLSizeMake(n, 1, 1)
     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int32_t qb_op_deltanet_conv(
    uint32_t qkv_buf, uint64_t qkv_off,
    uint32_t state_buf, uint64_t state_off,
    uint32_t w_buf, uint64_t w_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t conv_dim, uint32_t kernel_size, uint32_t w_dtype)
{
    if (!g_enc) return -1;
    id<MTLBuffer> bq = qb_get_buf(qkv_buf, qkv_off);
    id<MTLBuffer> bs = qb_get_buf(state_buf, state_off);
    id<MTLBuffer> bw = qb_get_buf(w_buf, w_off);
    id<MTLBuffer> bo = qb_get_buf(out_buf, out_off);
    if (!bq || !bs || !bw || !bo) return -2;

    ConvStepParamsC p = { conv_dim, kernel_size, w_dtype };
    [g_enc setComputePipelineState:g_pso_deltanet_conv];
    [g_enc setBuffer:bq offset:(NSUInteger)qkv_off atIndex:0];
    [g_enc setBuffer:bs offset:(NSUInteger)state_off atIndex:1];
    [g_enc setBuffer:bw offset:(NSUInteger)w_off atIndex:2];
    [g_enc setBuffer:bo offset:(NSUInteger)out_off atIndex:3];
    [g_enc setBytes:&p length:sizeof(p) atIndex:4];
    [g_enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1)
     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int32_t qb_op_deltanet_step(
    uint32_t conv_out_buf, uint64_t conv_out_off,
    uint32_t z_buf, uint64_t z_off,
    uint32_t a_buf, uint64_t a_off,
    uint32_t b_buf, uint64_t b_off,
    uint32_t alog_buf, uint64_t alog_off,
    uint32_t dt_buf, uint64_t dt_off,
    uint32_t norm_w_buf, uint64_t norm_w_off,
    uint32_t state_buf, uint64_t state_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t num_k_heads, uint32_t num_v_heads,
    uint32_t head_k_dim, uint32_t head_v_dim,
    float eps, uint32_t alog_dtype, uint32_t dt_dtype, uint32_t norm_dtype)
{
    if (!g_enc) return -1;
    id<MTLBuffer> b0 = qb_get_buf(conv_out_buf, conv_out_off);
    id<MTLBuffer> b1 = qb_get_buf(z_buf, z_off);
    id<MTLBuffer> b2 = qb_get_buf(a_buf, a_off);
    id<MTLBuffer> b3 = qb_get_buf(b_buf, b_off);
    id<MTLBuffer> b4 = qb_get_buf(alog_buf, alog_off);
    id<MTLBuffer> b5 = qb_get_buf(dt_buf, dt_off);
    id<MTLBuffer> b6 = qb_get_buf(norm_w_buf, norm_w_off);
    id<MTLBuffer> b7 = qb_get_buf(state_buf, state_off);
    id<MTLBuffer> b8 = qb_get_buf(out_buf, out_off);
    if (!b0 || !b1 || !b2 || !b3 || !b4 || !b5 || !b6 || !b7 || !b8) return -2;

    DeltaNetParamsC p = { num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps, alog_dtype, dt_dtype, norm_dtype };
    [g_enc setComputePipelineState:g_pso_deltanet_step];
    [g_enc setBuffer:b0 offset:(NSUInteger)conv_out_off atIndex:0];
    [g_enc setBuffer:b1 offset:(NSUInteger)z_off atIndex:1];
    [g_enc setBuffer:b2 offset:(NSUInteger)a_off atIndex:2];
    [g_enc setBuffer:b3 offset:(NSUInteger)b_off atIndex:3];
    [g_enc setBuffer:b4 offset:(NSUInteger)alog_off atIndex:4];
    [g_enc setBuffer:b5 offset:(NSUInteger)dt_off atIndex:5];
    [g_enc setBuffer:b6 offset:(NSUInteger)norm_w_off atIndex:6];
    [g_enc setBuffer:b7 offset:(NSUInteger)state_off atIndex:7];
    [g_enc setBuffer:b8 offset:(NSUInteger)out_off atIndex:8];
    [g_enc setBytes:&p length:sizeof(p) atIndex:9];
    [g_enc dispatchThreadgroups:MTLSizeMake(num_v_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int32_t qb_op_attn_prep(
    uint32_t q_proj_buf, uint64_t q_proj_off,
    uint32_t k_proj_buf, uint64_t k_proj_off,
    uint32_t v_proj_buf, uint64_t v_proj_off,
    uint32_t q_norm_buf, uint64_t q_norm_off,
    uint32_t k_norm_buf, uint64_t k_norm_off,
    uint32_t q_out_buf, uint64_t q_out_off,
    uint32_t gate_out_buf, uint64_t gate_out_off,
    uint32_t k_cache_buf, uint64_t k_cache_off,
    uint32_t v_cache_buf, uint64_t v_cache_off,
    uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t head_dim, uint32_t rotary_dim,
    uint32_t pos, uint32_t max_ctx,
    float rope_theta, float eps, uint32_t norm_dtype, uint32_t add_one)
{
    if (!g_enc) return -1;
    id<MTLBuffer> b0 = qb_get_buf(q_proj_buf, q_proj_off);
    id<MTLBuffer> b1 = qb_get_buf(k_proj_buf, k_proj_off);
    id<MTLBuffer> b2 = qb_get_buf(v_proj_buf, v_proj_off);
    id<MTLBuffer> b3 = qb_get_buf(q_norm_buf, q_norm_off);
    id<MTLBuffer> b4 = qb_get_buf(k_norm_buf, k_norm_off);
    id<MTLBuffer> b5 = qb_get_buf(q_out_buf, q_out_off);
    id<MTLBuffer> b6 = qb_get_buf(gate_out_buf, gate_out_off);
    id<MTLBuffer> b7 = qb_get_buf(k_cache_buf, k_cache_off);
    id<MTLBuffer> b8 = qb_get_buf(v_cache_buf, v_cache_off);
    if (!b0 || !b1 || !b2 || !b3 || !b4 || !b5 || !b6 || !b7 || !b8) return -2;

    AttnPrepParamsC p = { num_q_heads, num_kv_heads, head_dim, rotary_dim, pos, max_ctx, rope_theta, eps, norm_dtype, add_one };
    [g_enc setComputePipelineState:g_pso_attn_prep];
    [g_enc setBuffer:b0 offset:(NSUInteger)q_proj_off atIndex:0];
    [g_enc setBuffer:b1 offset:(NSUInteger)k_proj_off atIndex:1];
    [g_enc setBuffer:b2 offset:(NSUInteger)v_proj_off atIndex:2];
    [g_enc setBuffer:b3 offset:(NSUInteger)q_norm_off atIndex:3];
    [g_enc setBuffer:b4 offset:(NSUInteger)k_norm_off atIndex:4];
    [g_enc setBuffer:b5 offset:(NSUInteger)q_out_off atIndex:5];
    [g_enc setBuffer:b6 offset:(NSUInteger)gate_out_off atIndex:6];
    [g_enc setBuffer:b7 offset:(NSUInteger)k_cache_off atIndex:7];
    [g_enc setBuffer:b8 offset:(NSUInteger)v_cache_off atIndex:8];
    [g_enc setBytes:&p length:sizeof(p) atIndex:9];
    [g_enc dispatchThreadgroups:MTLSizeMake(num_q_heads + num_kv_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int32_t qb_op_gqa_decode(
    uint32_t q_buf, uint64_t q_off,
    uint32_t gate_buf, uint64_t gate_off,
    uint32_t k_cache_buf, uint64_t k_cache_off,
    uint32_t v_cache_buf, uint64_t v_cache_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t head_dim, uint32_t seq_len, uint32_t max_ctx, float scale)
{
    if (!g_enc) return -1;
    id<MTLBuffer> b0 = qb_get_buf(q_buf, q_off);
    id<MTLBuffer> b1 = qb_get_buf(gate_buf, gate_off);
    id<MTLBuffer> b2 = qb_get_buf(k_cache_buf, k_cache_off);
    id<MTLBuffer> b3 = qb_get_buf(v_cache_buf, v_cache_off);
    id<MTLBuffer> b4 = qb_get_buf(out_buf, out_off);
    if (!b0 || !b1 || !b2 || !b3 || !b4) return -2;

    GqaDecodeParamsC p = { num_q_heads, num_kv_heads, head_dim, seq_len, max_ctx, scale };
    [g_enc setComputePipelineState:g_pso_gqa_decode];
    [g_enc setBuffer:b0 offset:(NSUInteger)q_off atIndex:0];
    [g_enc setBuffer:b1 offset:(NSUInteger)gate_off atIndex:1];
    [g_enc setBuffer:b2 offset:(NSUInteger)k_cache_off atIndex:2];
    [g_enc setBuffer:b3 offset:(NSUInteger)v_cache_off atIndex:3];
    [g_enc setBuffer:b4 offset:(NSUInteger)out_off atIndex:4];
    [g_enc setBytes:&p length:sizeof(p) atIndex:5];
    [g_enc dispatchThreadgroups:MTLSizeMake(num_q_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int32_t qb_op_argmax(
    uint32_t logits_buf, uint64_t logits_off,
    uint32_t out_idx_buf, uint64_t out_idx_off,
    uint32_t vocab_size)
{
    if (!g_enc) return -1;
    id<MTLBuffer> b0 = qb_get_buf(logits_buf, logits_off);
    id<MTLBuffer> b1 = qb_get_buf(out_idx_buf, out_idx_off);
    if (!b0 || !b1) return -2;

    [g_enc setComputePipelineState:g_pso_argmax];
    [g_enc setBuffer:b0 offset:(NSUInteger)logits_off atIndex:0];
    [g_enc setBuffer:b1 offset:(NSUInteger)out_idx_off atIndex:1];
    [g_enc setBytes:&vocab_size length:sizeof(vocab_size) atIndex:2];
    [g_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

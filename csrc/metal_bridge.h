#ifndef QWEN_BLOOD_METAL_BRIDGE_H
#define QWEN_BLOOD_METAL_BRIDGE_H

#include <stdint.h>
#include <stddef.h>

// Lifecycle & Shader Compilation
int32_t qb_metal_init(const char* shader_path, uint32_t activation_dtype);
void    qb_metal_shutdown(void);

// Memory & Swap Telemetry (macOS M3 16 GB SSD-health guard)
uint64_t qb_metal_recommended_max_bytes(void);
uint64_t qb_sys_total_ram(void);
uint64_t qb_sys_peak_phys_footprint(void);
uint64_t qb_sys_swap_used_bytes(void);

// Zero-copy mmap + Metal Buffer Management (handle 0 = invalid)
// Never calls mlock(); strictly PROT_READ | MAP_PRIVATE file-backed pages.
uint32_t qb_metal_mmap_shard(const char* path);
uint32_t qb_metal_alloc_buf(uint64_t nbytes);
void     qb_metal_zero_buf(uint32_t handle, uint64_t offset, uint64_t nbytes);
void     qb_metal_release_buf(uint32_t handle);
int32_t  qb_metal_write_buf(uint32_t handle, uint64_t offset, const void* src, uint64_t nbytes);
int32_t  qb_metal_read_buf(uint32_t handle, uint64_t offset, void* dst, uint64_t nbytes);

// Static Single-Command-Buffer Graph Execution
int32_t  qb_metal_begin_graph(void);
int64_t qb_metal_end_graph_sync(void); // GPU elapsed ns on success, negative on failure

// Encoded Compute Ops (all execute inside active command buffer)
int32_t qb_op_embed_q4(
    uint32_t w_buf, uint64_t w_off,
    uint32_t s_buf, uint64_t s_off,
    uint32_t b_buf, uint64_t b_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t token_id, uint32_t hidden_size, uint32_t group_size, uint32_t scale_dtype);

int32_t qb_op_rmsnorm(
    uint32_t x_buf, uint64_t x_off,
    uint32_t w_buf, uint64_t w_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t dim, float eps, uint32_t w_dtype, uint32_t add_one);

int32_t qb_op_gemv_q4(
    uint32_t w_buf, uint64_t w_off,
    uint32_t s_buf, uint64_t s_off,
    uint32_t b_buf, uint64_t b_off,
    uint32_t x_buf, uint64_t x_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t out_features, uint32_t in_features,
    uint32_t group_size, uint32_t scale_dtype, uint32_t add_residual);

int32_t qb_op_gemm_q4(
    uint32_t w_buf, uint64_t w_off,
    uint32_t s_buf, uint64_t s_off,
    uint32_t b_buf, uint64_t b_off,
    uint32_t x_buf, uint64_t x_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t out_features, uint32_t in_features,
    uint32_t group_size, uint32_t scale_dtype, uint32_t add_residual, uint32_t tokens, uint32_t stride);

int32_t qb_op_swiglu(
    uint32_t gate_buf, uint64_t gate_off,
    uint32_t up_buf, uint64_t up_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t n);

int32_t qb_op_deltanet_conv(
    uint32_t qkv_buf, uint64_t qkv_off,
    uint32_t state_buf, uint64_t state_off,
    uint32_t w_buf, uint64_t w_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t conv_dim, uint32_t kernel_size, uint32_t w_dtype);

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
    float eps, uint32_t alog_dtype, uint32_t dt_dtype, uint32_t norm_dtype);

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
    float rope_theta, float eps, uint32_t norm_dtype, uint32_t add_one);

int32_t qb_op_gqa_decode(
    uint32_t q_buf, uint64_t q_off,
    uint32_t gate_buf, uint64_t gate_off,
    uint32_t k_cache_buf, uint64_t k_cache_off,
    uint32_t v_cache_buf, uint64_t v_cache_off,
    uint32_t out_buf, uint64_t out_off,
    uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t head_dim, uint32_t seq_len, uint32_t max_ctx, float scale);

int32_t qb_op_argmax(
    uint32_t logits_buf, uint64_t logits_off,
    uint32_t out_idx_buf, uint64_t out_idx_off,
    uint32_t vocab_size);

#endif

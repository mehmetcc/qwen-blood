#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_bridge.h"

#include <fcntl.h>
#include <mach/mach.h>
#include <mach/task_info.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#define QB_MAX_BUFFERS 512

typedef struct {
    id<MTLBuffer> buf;
    void* mmap_ptr;
    size_t mmap_len;
    uint64_t size_bytes;
    int is_mmap;
} QbBufSlot;

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_lib = nil;

static id<MTLComputePipelineState> g_pso_embed_q4 = nil;
static id<MTLComputePipelineState> g_pso_rmsnorm = nil;
static id<MTLComputePipelineState> g_pso_gemv_q4 = nil;
static id<MTLComputePipelineState> g_pso_gemm_q4 = nil;
static id<MTLComputePipelineState> g_pso_swiglu = nil;
static id<MTLComputePipelineState> g_pso_deltanet_conv = nil;
static id<MTLComputePipelineState> g_pso_deltanet_step = nil;
static id<MTLComputePipelineState> g_pso_attn_prep = nil;
static id<MTLComputePipelineState> g_pso_gqa_decode = nil;
static id<MTLComputePipelineState> g_pso_argmax = nil;

static id<MTLCommandBuffer> g_cmd = nil;
static id<MTLComputeCommandEncoder> g_enc = nil;

static QbBufSlot g_slots[QB_MAX_BUFFERS];

static id<MTLComputePipelineState> make_pso(NSString* name) {
    id<MTLFunction> fn = [g_lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[qwen-blood metal] missing shader function: %s\n", [name UTF8String]);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[qwen-blood metal] PSO error (%s): %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    return pso;
}

static uint32_t g_activation_dtype;

int32_t qb_metal_init(const char* shader_path, uint32_t activation_dtype) {
    @autoreleasepool {
        if (g_dev != nil) return g_activation_dtype == activation_dtype && g_pso_argmax ? 0 : -6;
        g_activation_dtype = activation_dtype;
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            fprintf(stderr, "[qwen-blood metal] failed to create default Metal device\n");
            return -1;
        }
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) return -2;

        FILE* f = fopen(shader_path, "rb");
        if (!f) {
            fprintf(stderr, "[qwen-blood metal] failed to open shader %s\n", shader_path);
            return -3;
        }
        fseek(f, 0, SEEK_END);
        long fsz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (fsz <= 0) {
            fclose(f);
            return -3;
        }
        char* raw = (char*)malloc((size_t)fsz + 1);
        if (!raw) {
            fclose(f);
            return -3;
        }
        size_t nread = fread(raw, 1, (size_t)fsz, f);
        fclose(f);
        raw[nread] = '\0';

        NSString* src = [[NSString alloc] initWithBytes:raw
                                                 length:nread
                                               encoding:NSUTF8StringEncoding];
        free(raw);
        NSError* err = nil;
        if (!src) {
            fprintf(stderr, "[qwen-blood metal] failed to decode shader %s\n", shader_path);
            return -3;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSString* prefix = activation_dtype == 2 ? @"#define QB_ACTIVATION_DTYPE 2\n" :
                           activation_dtype == 1 ? @"#define QB_ACTIVATION_DTYPE 1\n" :
                                                   @"#define QB_ACTIVATION_DTYPE 0\n";
        src = [prefix stringByAppendingString:src];
        opts.fastMathEnabled = NO;
        g_lib = [g_dev newLibraryWithSource:src options:opts error:&err];
        if (!g_lib) {
            fprintf(stderr, "[qwen-blood metal] shader compile error: %s\n",
                    [[err localizedDescription] UTF8String]);
            return -4;
        }

        g_pso_embed_q4      = make_pso(@"embed_q4_affine");
        g_pso_rmsnorm       = make_pso(@"rmsnorm_f32");
        g_pso_gemv_q4       = make_pso(@"gemv_q4_affine");
        g_pso_gemm_q4       = make_pso(@"gemm_q4_affine");
        g_pso_swiglu        = make_pso(@"fused_swiglu_mul");
        g_pso_deltanet_conv = make_pso(@"deltanet_conv_silu_step");
        g_pso_deltanet_step = make_pso(@"deltanet_recurrent_step");
        g_pso_attn_prep     = make_pso(@"attn_qk_norm_rope_kv_append");
        g_pso_gqa_decode    = make_pso(@"gqa_decode_attn_gated");
        g_pso_argmax        = make_pso(@"argmax_f32");

        if (!g_pso_embed_q4 || !g_pso_rmsnorm || !g_pso_gemv_q4 || !g_pso_gemm_q4 || !g_pso_swiglu ||
            !g_pso_deltanet_conv || !g_pso_deltanet_step || !g_pso_attn_prep ||
            !g_pso_gqa_decode || !g_pso_argmax) {
            return -5;
        }
        return 0;
    }
}

void qb_metal_shutdown(void) {
    @autoreleasepool {
        if (g_enc) {
            [g_enc endEncoding];
            g_enc = nil;
        }
        g_cmd = nil;
        for (uint32_t i = 1; i < QB_MAX_BUFFERS; ++i) {
            if (g_slots[i].buf != nil) {
                qb_metal_release_buf(i);
            }
        }
        g_pso_embed_q4 = nil;
        g_pso_rmsnorm = nil;
        g_pso_gemv_q4 = nil;
        g_pso_gemm_q4 = nil;
        g_pso_swiglu = nil;
        g_pso_deltanet_conv = nil;
        g_pso_deltanet_step = nil;
        g_pso_attn_prep = nil;
        g_pso_gqa_decode = nil;
        g_pso_argmax = nil;
        g_lib = nil;
        g_queue = nil;
        g_dev = nil;
    }
}

uint64_t qb_metal_recommended_max_bytes(void) {
    if (!g_dev) {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d ? (uint64_t)[d recommendedMaxWorkingSetSize] : 0;
    }
    return (uint64_t)[g_dev recommendedMaxWorkingSetSize];
}

uint64_t qb_sys_total_ram(void) {
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0) {
        return mem;
    }
    return 0;
}

uint64_t qb_sys_peak_phys_footprint(void) {
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count);
    if (kr == KERN_SUCCESS && count >= TASK_VM_INFO_REV3_COUNT) {
        return (uint64_t)vm_info.ledger_phys_footprint_peak;
    }
    return 0;
}

uint64_t qb_sys_swap_used_bytes(void) {
    struct xsw_usage xsw;
    size_t len = sizeof(xsw);
    if (sysctlbyname("vm.swapusage", &xsw, &len, NULL, 0) == 0) {
        return (uint64_t)xsw.xsu_used;
    }
    return 0;
}

static uint32_t alloc_slot(void) {
    for (uint32_t i = 1; i < QB_MAX_BUFFERS; ++i) {
        if (g_slots[i].buf == nil) return i;
    }
    return 0;
}

static id<MTLBuffer> get_buf(uint32_t handle, uint64_t off) {
    if (handle == 0 || handle >= QB_MAX_BUFFERS) return nil;
    QbBufSlot* s = &g_slots[handle];
    if (s->buf == nil || off > s->size_bytes) return nil;
    return s->buf;
}

uint32_t qb_metal_mmap_shard(const char* path) {
    @autoreleasepool {
        if (!g_dev) return 0;
        int fd = open(path, O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[qwen-blood metal] open failed: %s\n", path);
            return 0;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close(fd);
            return 0;
        }
        size_t file_size = (size_t)st.st_size;
        size_t page_size = (size_t)getpagesize();
        size_t aligned_len = (file_size + page_size - 1u) & ~(page_size - 1u);

        // Read-only file-backed private mmap: zero copies, zero mlock(), clean reclaimable pages.
        void* ptr = mmap(NULL, aligned_len, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (ptr == MAP_FAILED) {
            fprintf(stderr, "[qwen-blood metal] mmap failed: %s\n", path);
            return 0;
        }

        id<MTLBuffer> buf = [g_dev newBufferWithBytesNoCopy:ptr
                                                     length:aligned_len
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
        if (!buf) {
            munmap(ptr, aligned_len);
            fprintf(stderr, "[qwen-blood metal] newBufferWithBytesNoCopy failed: %s\n", path);
            return 0;
        }

        uint32_t slot = alloc_slot();
        if (slot == 0) {
            buf = nil;
            munmap(ptr, aligned_len);
            return 0;
        }
        g_slots[slot].buf = buf;
        g_slots[slot].mmap_ptr = ptr;
        g_slots[slot].mmap_len = aligned_len;
        g_slots[slot].size_bytes = (uint64_t)aligned_len;
        g_slots[slot].is_mmap = 1;
        return slot;
    }
}

uint32_t qb_metal_alloc_buf(uint64_t nbytes) {
    @autoreleasepool {
        if (!g_dev || nbytes == 0) return 0;
        uint32_t slot = alloc_slot();
        if (slot == 0) return 0;
        id<MTLBuffer> buf = [g_dev newBufferWithLength:(NSUInteger)nbytes
                                               options:MTLResourceStorageModeShared];
        if (!buf) return 0;
        memset([buf contents], 0, (size_t)nbytes);
        g_slots[slot].buf = buf;
        g_slots[slot].mmap_ptr = NULL;
        g_slots[slot].mmap_len = 0;
        g_slots[slot].size_bytes = nbytes;
        g_slots[slot].is_mmap = 0;
        return slot;
    }
}

void qb_metal_zero_buf(uint32_t handle, uint64_t offset, uint64_t nbytes) {
    if (handle == 0 || handle >= QB_MAX_BUFFERS) return;
    QbBufSlot* s = &g_slots[handle];
    if (!s->buf || s->is_mmap || offset + nbytes > s->size_bytes) return;
    memset((uint8_t*)[s->buf contents] + offset, 0, (size_t)nbytes);
}

void qb_metal_release_buf(uint32_t handle) {
    @autoreleasepool {
        if (handle == 0 || handle >= QB_MAX_BUFFERS) return;
        QbBufSlot* s = &g_slots[handle];
        if (!s->buf) return;
        s->buf = nil;
        if (s->is_mmap && s->mmap_ptr) {
            munmap(s->mmap_ptr, s->mmap_len);
        }
        s->mmap_ptr = NULL;
        s->mmap_len = 0;
        s->size_bytes = 0;
        s->is_mmap = 0;
    }
}

int32_t qb_metal_write_buf(uint32_t handle, uint64_t offset, const void* src, uint64_t nbytes) {
    if (handle == 0 || handle >= QB_MAX_BUFFERS || !src) return -1;
    QbBufSlot* s = &g_slots[handle];
    if (!s->buf || s->is_mmap || offset + nbytes > s->size_bytes) return -2;
    memcpy((uint8_t*)[s->buf contents] + offset, src, (size_t)nbytes);
    return 0;
}

int32_t qb_metal_read_buf(uint32_t handle, uint64_t offset, void* dst, uint64_t nbytes) {
    if (handle == 0 || handle >= QB_MAX_BUFFERS || !dst) return -1;
    QbBufSlot* s = &g_slots[handle];
    if (!s->buf || offset + nbytes > s->size_bytes) return -2;
    memcpy(dst, (const uint8_t*)[s->buf contents] + offset, (size_t)nbytes);
    return 0;
}

int32_t qb_metal_begin_graph(void) {
    if (!g_queue || g_enc != nil) return -1;
    g_cmd = [g_queue commandBufferWithUnretainedReferences];
    if (!g_cmd) return -2;
    // Serial dispatch encoder guarantees hazard-free ordering across fused ops in one command buffer.
    g_enc = [g_cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    if (!g_enc) {
        g_cmd = nil;
        return -3;
    }
    return 0;
}

int64_t qb_metal_end_graph_sync(void) {
    if (!g_cmd || !g_enc) return -1;
    [g_enc endEncoding];
    g_enc = nil;
    id<MTLCommandBuffer> cmd = g_cmd;
    g_cmd = nil;
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return -2;
    double dt = [cmd GPUEndTime] - [cmd GPUStartTime];
    if (dt < 0.0) return 0;
    return (int64_t)(dt * 1e9);
}

// ============================================================================
// Encoded Ops
// ============================================================================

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
    id<MTLBuffer> bw = get_buf(w_buf, w_off);
    id<MTLBuffer> bs = get_buf(s_buf, s_off);
    id<MTLBuffer> bb = get_buf(b_buf, b_off);
    id<MTLBuffer> bo = get_buf(out_buf, out_off);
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
    id<MTLBuffer> bx = get_buf(x_buf, x_off);
    id<MTLBuffer> bw = get_buf(w_buf, w_off);
    id<MTLBuffer> bo = get_buf(out_buf, out_off);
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
    id<MTLBuffer> bw = get_buf(w_buf, w_off);
    id<MTLBuffer> bs = get_buf(s_buf, s_off);
    id<MTLBuffer> bb = get_buf(b_buf, b_off);
    id<MTLBuffer> bx = get_buf(x_buf, x_off);
    id<MTLBuffer> bo = get_buf(out_buf, out_off);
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
    id<MTLBuffer> bw = get_buf(w_buf, w_off);
    id<MTLBuffer> bs = get_buf(s_buf, s_off);
    id<MTLBuffer> bb = get_buf(b_buf, b_off);
    id<MTLBuffer> bx = get_buf(x_buf, x_off);
    id<MTLBuffer> bo = get_buf(out_buf, out_off);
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
    id<MTLBuffer> bg = get_buf(gate_buf, gate_off);
    id<MTLBuffer> bu = get_buf(up_buf, up_off);
    id<MTLBuffer> bo = get_buf(out_buf, out_off);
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
    id<MTLBuffer> bq = get_buf(qkv_buf, qkv_off);
    id<MTLBuffer> bs = get_buf(state_buf, state_off);
    id<MTLBuffer> bw = get_buf(w_buf, w_off);
    id<MTLBuffer> bo = get_buf(out_buf, out_off);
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
    id<MTLBuffer> b0 = get_buf(conv_out_buf, conv_out_off);
    id<MTLBuffer> b1 = get_buf(z_buf, z_off);
    id<MTLBuffer> b2 = get_buf(a_buf, a_off);
    id<MTLBuffer> b3 = get_buf(b_buf, b_off);
    id<MTLBuffer> b4 = get_buf(alog_buf, alog_off);
    id<MTLBuffer> b5 = get_buf(dt_buf, dt_off);
    id<MTLBuffer> b6 = get_buf(norm_w_buf, norm_w_off);
    id<MTLBuffer> b7 = get_buf(state_buf, state_off);
    id<MTLBuffer> b8 = get_buf(out_buf, out_off);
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
    id<MTLBuffer> b0 = get_buf(q_proj_buf, q_proj_off);
    id<MTLBuffer> b1 = get_buf(k_proj_buf, k_proj_off);
    id<MTLBuffer> b2 = get_buf(v_proj_buf, v_proj_off);
    id<MTLBuffer> b3 = get_buf(q_norm_buf, q_norm_off);
    id<MTLBuffer> b4 = get_buf(k_norm_buf, k_norm_off);
    id<MTLBuffer> b5 = get_buf(q_out_buf, q_out_off);
    id<MTLBuffer> b6 = get_buf(gate_out_buf, gate_out_off);
    id<MTLBuffer> b7 = get_buf(k_cache_buf, k_cache_off);
    id<MTLBuffer> b8 = get_buf(v_cache_buf, v_cache_off);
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
    id<MTLBuffer> b0 = get_buf(q_buf, q_off);
    id<MTLBuffer> b1 = get_buf(gate_buf, gate_off);
    id<MTLBuffer> b2 = get_buf(k_cache_buf, k_cache_off);
    id<MTLBuffer> b3 = get_buf(v_cache_buf, v_cache_off);
    id<MTLBuffer> b4 = get_buf(out_buf, out_off);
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
    id<MTLBuffer> b0 = get_buf(logits_buf, logits_off);
    id<MTLBuffer> b1 = get_buf(out_idx_buf, out_idx_off);
    if (!b0 || !b1) return -2;

    [g_enc setComputePipelineState:g_pso_argmax];
    [g_enc setBuffer:b0 offset:(NSUInteger)logits_off atIndex:0];
    [g_enc setBuffer:b1 offset:(NSUInteger)out_idx_off atIndex:1];
    [g_enc setBytes:&vocab_size length:sizeof(vocab_size) atIndex:2];
    [g_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

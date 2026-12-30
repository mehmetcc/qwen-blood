#include "metal_internal.h"

#include <fcntl.h>
#include <mach/mach.h>
#include <mach/task_info.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

id<MTLDevice> g_dev = nil;
id<MTLCommandQueue> g_queue = nil;
id<MTLLibrary> g_lib = nil;

id<MTLComputePipelineState> g_pso_embed_q4 = nil;
id<MTLComputePipelineState> g_pso_rmsnorm = nil;
id<MTLComputePipelineState> g_pso_gemv_q4 = nil;
id<MTLComputePipelineState> g_pso_gemm_q4 = nil;
id<MTLComputePipelineState> g_pso_swiglu = nil;
id<MTLComputePipelineState> g_pso_deltanet_conv = nil;
id<MTLComputePipelineState> g_pso_deltanet_step = nil;
id<MTLComputePipelineState> g_pso_attn_prep = nil;
id<MTLComputePipelineState> g_pso_gqa_decode = nil;
id<MTLComputePipelineState> g_pso_argmax = nil;

id<MTLCommandBuffer> g_cmd = nil;
id<MTLComputeCommandEncoder> g_enc = nil;

QbBufSlot g_slots[QB_MAX_BUFFERS];
static uint32_t g_activation_dtype = 0;

static char* read_file_cstr(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 0) { fclose(f); return NULL; }
    char* raw = (char*)malloc((size_t)fsz + 1);
    if (!raw) { fclose(f); return NULL; }
    size_t nread = fread(raw, 1, (size_t)fsz, f);
    fclose(f);
    raw[nread] = '\0';
    if (out_len) *out_len = nread;
    return raw;
}

// Expands `// @include <relpath>` directives relative to `shader_path`'s parent directory
// in pure C so shaders stay modular on disk while compiling into a single MTLLibrary.
static NSString* load_shader_source(const char* shader_path) {
    size_t root_len = 0;
    char* root = read_file_cstr(shader_path, &root_len);
    if (!root) return nil;
    const char* slash = strrchr(shader_path, '/');
    size_t dir_len = slash ? (size_t)(slash - shader_path + 1) : 0;

    NSMutableString* out = [[NSMutableString alloc] initWithCapacity:root_len + 16384];
    const char* cur = root;
    while (*cur) {
        const char* nl = strchr(cur, '\n');
        size_t line_len = nl ? (size_t)(nl - cur) : strlen(cur);
        if (line_len > 12 && memcmp(cur, "// @include ", 12) == 0) {
            const char* p = cur + 12;
            size_t rlen = line_len - 12;
            while (rlen > 0 && (*p == ' ' || *p == '\t')) { p++; rlen--; }
            while (rlen > 0 && (p[rlen - 1] == ' ' || p[rlen - 1] == '\t' || p[rlen - 1] == '\r')) rlen--;
            char full[1024];
            if (dir_len + rlen + 1 >= sizeof(full)) { free(root); return nil; }
            memcpy(full, shader_path, dir_len);
            memcpy(full + dir_len, p, rlen);
            full[dir_len + rlen] = '\0';
            size_t inc_len = 0;
            char* inc = read_file_cstr(full, &inc_len);
            if (!inc) {
                fprintf(stderr, "[qwen-blood metal] failed to include shader %s\n", full);
                free(root);
                return nil;
            }
            NSString* inc_ns = [[NSString alloc] initWithBytes:inc length:inc_len encoding:NSUTF8StringEncoding];
            free(inc);
            if (!inc_ns) { free(root); return nil; }
            [out appendString:inc_ns];
            [out appendString:@"\n"];
        } else {
            NSString* line_ns = [[NSString alloc] initWithBytes:cur length:line_len encoding:NSUTF8StringEncoding];
            if (line_ns) [out appendString:line_ns];
            [out appendString:@"\n"];
        }
        cur = nl ? (nl + 1) : (cur + line_len);
    }
    free(root);
    return out;
}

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

        NSString* src = load_shader_source(shader_path);
        if (!src) {
            fprintf(stderr, "[qwen-blood metal] failed to load shader %s\n", shader_path);
            return -3;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSString* prefix = activation_dtype == 2 ? @"#define QB_ACTIVATION_DTYPE 2\n" :
                           activation_dtype == 1 ? @"#define QB_ACTIVATION_DTYPE 1\n" :
                                                   @"#define QB_ACTIVATION_DTYPE 0\n";
        src = [prefix stringByAppendingString:src];
        opts.fastMathEnabled = NO;
        NSError* err = nil;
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
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0) return mem;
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
    if (sysctlbyname("vm.swapusage", &xsw, &len, NULL, 0) == 0) return (uint64_t)xsw.xsu_used;
    return 0;
}

static uint32_t alloc_slot(void) {
    for (uint32_t i = 1; i < QB_MAX_BUFFERS; ++i) {
        if (g_slots[i].buf == nil) return i;
    }
    return 0;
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
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return 0; }
        size_t file_size = (size_t)st.st_size;
        size_t page_size = (size_t)getpagesize();
        size_t aligned_len = (file_size + page_size - 1u) & ~(page_size - 1u);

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
        if (slot == 0) { buf = nil; munmap(ptr, aligned_len); return 0; }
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
        if (s->is_mmap && s->mmap_ptr) munmap(s->mmap_ptr, s->mmap_len);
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
    g_enc = [g_cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    if (!g_enc) { g_cmd = nil; return -3; }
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

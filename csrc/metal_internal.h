#ifndef QWEN_BLOOD_METAL_INTERNAL_H
#define QWEN_BLOOD_METAL_INTERNAL_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_bridge.h"

#define QB_MAX_BUFFERS 512

typedef struct {
    id<MTLBuffer> buf;
    void* mmap_ptr;
    size_t mmap_len;
    uint64_t size_bytes;
    int is_mmap;
} QbBufSlot;

extern id<MTLDevice> g_dev;
extern id<MTLCommandQueue> g_queue;
extern id<MTLLibrary> g_lib;

extern id<MTLComputePipelineState> g_pso_embed_q4;
extern id<MTLComputePipelineState> g_pso_rmsnorm;
extern id<MTLComputePipelineState> g_pso_gemv_q4;
extern id<MTLComputePipelineState> g_pso_gemm_q4;
extern id<MTLComputePipelineState> g_pso_swiglu;
extern id<MTLComputePipelineState> g_pso_deltanet_conv;
extern id<MTLComputePipelineState> g_pso_deltanet_step;
extern id<MTLComputePipelineState> g_pso_attn_prep;
extern id<MTLComputePipelineState> g_pso_gqa_decode;
extern id<MTLComputePipelineState> g_pso_argmax;

extern id<MTLCommandBuffer> g_cmd;
extern id<MTLComputeCommandEncoder> g_enc;

extern QbBufSlot g_slots[QB_MAX_BUFFERS];

static inline id<MTLBuffer> qb_get_buf(uint32_t handle, uint64_t off) {
    if (handle == 0 || handle >= QB_MAX_BUFFERS) return nil;
    QbBufSlot* s = &g_slots[handle];
    if (s->buf == nil || off > s->size_bytes) return nil;
    return s->buf;
}

#endif

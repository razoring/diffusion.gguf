#pragma once

#include "common.cuh"
#include <cstdint>

// Fused ADD -> RMS_NORM -> MUL (2 outputs: add_dst = a + b, mul_dst = rms_norm(a + b) * weight)
// Eliminates HBM round-trip of residual tensor between ADD, RMS_NORM, and MUL across all 64 layers.
bool ggml_cuda_can_fuse_add_rms_norm_mul(
    const ggml_cgraph * cgraph,
    int                 node_idx,
    ggml_tensor      ** out_a,
    ggml_tensor      ** out_b,
    ggml_tensor      ** out_w,
    ggml_tensor      ** out_add,
    ggml_tensor      ** out_rms,
    ggml_tensor      ** out_mul);

void ggml_cuda_op_fused_add_rms_norm_mul(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * a,
    const ggml_tensor         * b,
    const ggml_tensor         * w,
    ggml_tensor               * add_dst,
    const ggml_tensor         * rms_node,
    ggml_tensor               * mul_dst);

// Ampere+ (cc >= 80) L2 Cache Persistence policy window on hot compute activations (up to 2 MB)
void ggml_cuda_configure_l2_persistence(
    int          device_id,
    cudaStream_t stream,
    void       * hot_base_ptr,
    size_t       hot_bytes);

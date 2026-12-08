#pragma once

#include "common.cuh"
#include <cstdint>

struct ggml_cuda_marlin_meta {
    ggml_type orig_type;
    int32_t   device_id;
    int64_t   ne0; // K (cols, multiple of 256)
    int64_t   ne1; // M (rows per slice, multiple of 16)
    int64_t   ne2; // E (1 for 2D weights, n_experts for 3D MoE experts)
};

// Returns true if this quantization type is supported for in-VRAM Marlin repacking
bool ggml_cuda_marlin_type_supported(ggml_type type);

// Repack a 2D weight tensor in-place in GPU VRAM using a caller-owned reusable scratch buffer.
// Zero net VRAM increase (repacked tile layout is byte-for-byte identical in size to native GGML).
// Returns true if repacked and registered.
bool ggml_cuda_marlin_repack_tensor(
    int32_t   device_id,
    void    * d_weight,
    ggml_type type,
    int64_t   ne0,
    int64_t   ne1,
    void   ** d_scratch_inout,
    size_t  * scratch_cap_inout);

// Repack a 3D MoE expert weight tensor [ne0, ne1, ne2] one expert slice at a time in VRAM.
bool ggml_cuda_marlin_repack_tensor_3d(
    int32_t   device_id,
    void    * d_weight,
    ggml_type type,
    int64_t   ne0,
    int64_t   ne1,
    int64_t   ne2,
    void   ** d_scratch_inout,
    size_t  * scratch_cap_inout);

void ggml_cuda_marlin_free_scratch(int32_t device_id, void * d_scratch);

// Unregister all repacked tensors belonging to a freed buffer range [base, base + size)
void ggml_cuda_marlin_unregister_range(int32_t device_id, const void * base, size_t size);

// Clear entire registry
void ggml_cuda_marlin_clear();

// O(1) check whether a weight pointer on device_id is Marlin-repacked
bool ggml_cuda_marlin_lookup(int32_t device_id, const void * data, ggml_cuda_marlin_meta * out = nullptr);

// Execute Ampere+ Tensor Core GEMM/GEMV on a Marlin-repacked weight matrix:
// dst [ne1, ne11] = src0 [ne0, ne1] @ src1 [ne0, ne11]
// Supports all batch sizes ne11 >= 1 (optimal for W = 1..16 diffusion waves, also handles prefill).
void ggml_cuda_marlin_mul_mat(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * src0,
    const ggml_tensor         * src1,
    ggml_tensor               * dst);

// Execute Ampere+ Tensor Core MoE MUL_MAT_ID on a Marlin-repacked 3D expert weight tensor.
void ggml_cuda_marlin_mul_mat_id(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * src0,
    const ggml_tensor         * src1,
    const ggml_tensor         * ids,
    ggml_tensor               * dst);

// Device helper exposed for Step 5 fused sub-layer megakernels (reads repacked tile directly)
bool ggml_cuda_marlin_mul_mat_raw(
    int32_t       device_id,
    const void  * d_weight,
    ggml_type     type,
    const float * d_x,
    float       * d_y,
    int64_t       K,
    int64_t       M,
    int64_t       N,
    const float * d_residual_add, // optional epilogue: y += d_residual_add
    cudaStream_t  stream);

// Fused Gate + Up + GLU (SwiGLU / GeGLU / ReGLU) on Marlin-repacked weights in ONE kernel launch!
// Supports both same-quant and mixed-quant (gate, up) pairs; reads X once; zero intermediate HBM writes.
bool ggml_cuda_marlin_fused_glu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * w_gate,
    const ggml_tensor         * w_up,
    const ggml_tensor         * src1,
    ggml_tensor               * dst_glu,
    ggml_glu_op                 glu_op);

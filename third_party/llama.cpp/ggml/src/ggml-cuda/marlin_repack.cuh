#pragma once

#include "common.cuh"

bool ggml_cuda_marlin_supported_type(ggml_type type);
bool ggml_cuda_marlin_is_repacked(int device, const void * data);
void ggml_cuda_marlin_invalidate_range(int device, const void * base, size_t size);

bool ggml_cuda_marlin_can_use(
    int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

bool ggml_cuda_marlin_mul_mat(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

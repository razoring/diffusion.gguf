#pragma once

#include "ggml-cuda.h"
#include <cuda_runtime.h>
#include <cstddef>

ggml_cuda_tuning_config ggml_cuda_make_default_tuning_config();
void ggml_cuda_set_tuning_config(const ggml_cuda_tuning_config * cfg);
const ggml_cuda_tuning_config & ggml_cuda_get_tuning_config();

// CUDA 13+ stream-ordered async host memory pool allocation (falls back cleanly to cudaHostAlloc
// if cudaDevAttrHostMemoryPoolsSupported is 0 on the active driver/OS).
struct ggml_cuda_host_alloc_handle {
    void * ptr = nullptr;
    bool   from_pool = false;
};

cudaError_t ggml_cuda_host_alloc_async_or_pinned(
    int                           device_id,
    size_t                        bytes,
    cudaStream_t                  stream,
    ggml_cuda_host_alloc_handle * out);

void ggml_cuda_host_free_async_or_pinned(
    int                                 device_id,
    cudaStream_t                        stream,
    const ggml_cuda_host_alloc_handle & handle);

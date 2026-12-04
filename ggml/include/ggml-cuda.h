#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#include <stddef.h>
#include <stdint.h>

#define GGML_CUDA_MAX_DEVICES       16

struct ggml_cuda_tuning_config {
    uint32_t struct_size;

    // DeltaLog VRAM budget fraction (replaces static 0.62)
    float    deltalog_vram_fraction;

    // AllReduce tuning (replaces static thresholds / block counts)
    int32_t  ar_kernel_blocks;
    size_t   ar_copy_threshold_bytes;
    size_t   ar_copy_chunk_min_bytes;
    size_t   ar_copy_chunk_max_bytes;
    size_t   ar_bf16_threshold_bytes;
    int32_t  ar_prefer_p2p;

    // Per-device L2 persistence target in bytes (0 = auto from device properties)
    size_t   l2_persist_target_bytes[GGML_CUDA_MAX_DEVICES];

    // CUDA 13+ kernel & conditional graph execution settings
    int32_t  enable_smem_spilling;
    int32_t  enable_cond_graph_loop; // 0=off, 1=single-GPU, 2=multi-GPU TP
    int32_t  graph_burst_iters;
    int32_t  use_async_host_pool;
};

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);
GGML_BACKEND_API void * ggml_backend_cuda_get_stream(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif

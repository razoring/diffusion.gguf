#include "kernels/spec_feature_gather.h"

#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <algorithm>
#include <cstring>

namespace diffusion {
namespace kernels {

namespace {

struct InlineGatherParams {
    const float* layer_ptrs[SPEC_GATHER_INLINE_MAX_LAYERS];
    int32_t      src_rows[SPEC_GATHER_INLINE_MAX_TOKENS];
    bool         use_inline_rows;
};

__global__ void spec_feature_gather_inline_f4_kernel(
    InlineGatherParams params,
    uint32_t           n_layers,
    int32_t            n_tokens,
    int64_t            n_embd_vec4,
    float4* __restrict__ d_out) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const uint32_t k  = static_cast<uint32_t>(blockIdx.y);
    if (tok >= n_tokens || k >= n_layers) return;

    const int32_t srow = params.use_inline_rows ? params.src_rows[tok] : tok;
    const float4* __restrict__ src =
        reinterpret_cast<const float4*>(params.layer_ptrs[k]) +
        static_cast<int64_t>(srow) * n_embd_vec4;
    float4* __restrict__ dst =
        d_out + (static_cast<int64_t>(tok) * static_cast<int64_t>(n_layers) + static_cast<int64_t>(k)) * n_embd_vec4;

    for (int64_t idx = threadIdx.x; idx < n_embd_vec4; idx += blockDim.x) {
        dst[idx] = src[idx];
    }
}

__global__ void spec_feature_gather_inline_f1_kernel(
    InlineGatherParams params,
    uint32_t           n_layers,
    int32_t            n_tokens,
    int64_t            n_embd_tgt,
    float* __restrict__ d_out) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const uint32_t k  = static_cast<uint32_t>(blockIdx.y);
    if (tok >= n_tokens || k >= n_layers) return;

    const int32_t srow = params.use_inline_rows ? params.src_rows[tok] : tok;
    const float* __restrict__ src = params.layer_ptrs[k] + static_cast<int64_t>(srow) * n_embd_tgt;
    float* __restrict__ dst =
        d_out + (static_cast<int64_t>(tok) * static_cast<int64_t>(n_layers) + static_cast<int64_t>(k)) * n_embd_tgt;

    for (int64_t idx = threadIdx.x; idx < n_embd_tgt; idx += blockDim.x) {
        dst[idx] = src[idx];
    }
}

__global__ void spec_feature_gather_ptr_f4_kernel(
    const float* const* __restrict__ d_layer_ptrs,
    const int32_t* __restrict__      d_src_rows,
    uint32_t                         n_layers,
    int32_t                          n_tokens,
    int64_t                          n_embd_vec4,
    float4* __restrict__             d_out) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const uint32_t k  = static_cast<uint32_t>(blockIdx.y);
    if (tok >= n_tokens || k >= n_layers) return;

    const int32_t srow = d_src_rows ? d_src_rows[tok] : tok;
    const float4* __restrict__ src =
        reinterpret_cast<const float4*>(d_layer_ptrs[k]) +
        static_cast<int64_t>(srow) * n_embd_vec4;
    float4* __restrict__ dst =
        d_out + (static_cast<int64_t>(tok) * static_cast<int64_t>(n_layers) + static_cast<int64_t>(k)) * n_embd_vec4;

    for (int64_t idx = threadIdx.x; idx < n_embd_vec4; idx += blockDim.x) {
        dst[idx] = src[idx];
    }
}

__global__ void spec_feature_gather_ptr_f1_kernel(
    const float* const* __restrict__ d_layer_ptrs,
    const int32_t* __restrict__      d_src_rows,
    uint32_t                         n_layers,
    int32_t                          n_tokens,
    int64_t                          n_embd_tgt,
    float* __restrict__              d_out) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const uint32_t k  = static_cast<uint32_t>(blockIdx.y);
    if (tok >= n_tokens || k >= n_layers) return;

    const int32_t srow = d_src_rows ? d_src_rows[tok] : tok;
    const float* __restrict__ src = d_layer_ptrs[k] + static_cast<int64_t>(srow) * n_embd_tgt;
    float* __restrict__ dst =
        d_out + (static_cast<int64_t>(tok) * static_cast<int64_t>(n_layers) + static_cast<int64_t>(k)) * n_embd_tgt;

    for (int64_t idx = threadIdx.x; idx < n_embd_tgt; idx += blockDim.x) {
        dst[idx] = src[idx];
    }
}

} // namespace

bool spec_feature_gather_cuda(
    int32_t             dev_id,
    void*               stream,
    const float* const* h_layer_ptrs,
    const int32_t*      h_src_rows,
    uint32_t            n_layers,
    int32_t             n_tokens,
    int64_t             n_embd_tgt,
    float*              d_out,
    const float**       d_layer_ptrs_scratch,
    int32_t*            d_src_rows_scratch) {
    if (dev_id < 0 || !h_layer_ptrs || !d_out || n_layers == 0 || n_tokens <= 0 || n_embd_tgt <= 0) {
        return false;
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != dev_id && cudaSetDevice(dev_id) != cudaSuccess) {
        return false;
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(n_tokens), static_cast<unsigned int>(n_layers), 1);
    const bool vec4_ok = (n_embd_tgt % 4 == 0) && ((reinterpret_cast<uintptr_t>(d_out) & 15u) == 0);
    bool aligned_ptrs = vec4_ok;
    if (aligned_ptrs) {
        for (uint32_t k = 0; k < n_layers; ++k) {
            if (!h_layer_ptrs[k] || (reinterpret_cast<uintptr_t>(h_layer_ptrs[k]) & 15u) != 0) {
                aligned_ptrs = false;
                break;
            }
        }
    }

    const int64_t work_elems = aligned_ptrs ? (n_embd_tgt / 4) : n_embd_tgt;
    const int block_x = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(32, ((work_elems + 31) / 32) * 32)));

    if (n_layers <= SPEC_GATHER_INLINE_MAX_LAYERS &&
        (!h_src_rows || n_tokens <= SPEC_GATHER_INLINE_MAX_TOKENS)) {
        InlineGatherParams params{};
        for (uint32_t k = 0; k < n_layers; ++k) {
            params.layer_ptrs[k] = h_layer_ptrs[k];
        }
        params.use_inline_rows = (h_src_rows != nullptr);
        if (h_src_rows) {
            std::memcpy(params.src_rows, h_src_rows, static_cast<size_t>(n_tokens) * sizeof(int32_t));
        }
        if (aligned_ptrs) {
            spec_feature_gather_inline_f4_kernel<<<grid, block_x, 0, s>>>(
                params, n_layers, n_tokens, n_embd_tgt / 4, reinterpret_cast<float4*>(d_out));
        } else {
            spec_feature_gather_inline_f1_kernel<<<grid, block_x, 0, s>>>(
                params, n_layers, n_tokens, n_embd_tgt, d_out);
        }
    } else {
        if (!d_layer_ptrs_scratch || (h_src_rows && !d_src_rows_scratch)) {
            if (prev_dev != dev_id) cudaSetDevice(prev_dev);
            return false;
        }
        cudaMemcpyAsync(
            const_cast<float**>(d_layer_ptrs_scratch), h_layer_ptrs,
            static_cast<size_t>(n_layers) * sizeof(const float*),
            cudaMemcpyHostToDevice, s);
        const int32_t* d_rows = nullptr;
        if (h_src_rows) {
            cudaMemcpyAsync(
                d_src_rows_scratch, h_src_rows,
                static_cast<size_t>(n_tokens) * sizeof(int32_t),
                cudaMemcpyHostToDevice, s);
            d_rows = d_src_rows_scratch;
        }
        if (aligned_ptrs) {
            spec_feature_gather_ptr_f4_kernel<<<grid, block_x, 0, s>>>(
                d_layer_ptrs_scratch, d_rows, n_layers, n_tokens, n_embd_tgt / 4,
                reinterpret_cast<float4*>(d_out));
        } else {
            spec_feature_gather_ptr_f1_kernel<<<grid, block_x, 0, s>>>(
                d_layer_ptrs_scratch, d_rows, n_layers, n_tokens, n_embd_tgt, d_out);
        }
    }

    const cudaError_t err = cudaGetLastError();
    if (prev_dev != dev_id) cudaSetDevice(prev_dev);
    return err == cudaSuccess;
}

} // namespace kernels
} // namespace diffusion
#endif

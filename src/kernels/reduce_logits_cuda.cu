#include "reduce_logits.h"

#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace diffusion {
namespace kernels {

namespace {

constexpr int SPLITK_MAX = 8;

struct SplitKPartial {
    int32_t tok[4];
    float   logit[4];
    float   sum_exp;
    float   sum_z_exp;
};

__device__ __forceinline__ void insert_top4_dev(float m[4], int32_t t[4], float val, int32_t idx) {
    if (val <= m[3]) return;
    if (val > m[0]) {
        m[3] = m[2]; t[3] = t[2];
        m[2] = m[1]; t[2] = t[1];
        m[1] = m[0]; t[1] = t[0];
        m[0] = val;  t[0] = idx;
    } else if (val > m[1]) {
        m[3] = m[2]; t[3] = t[2];
        m[2] = m[1]; t[2] = t[1];
        m[1] = val;  t[1] = idx;
    } else if (val > m[2]) {
        m[3] = m[2]; t[3] = t[2];
        m[2] = val;  t[2] = idx;
    } else {
        m[3] = val;  t[3] = idx;
    }
}

__device__ __forceinline__ void update_online_top4(
    float m[4], int32_t t[4],
    float& Z, float& S,
    float x, int32_t idx
) {
    if (x > m[0]) {
        float d = m[0] - x;
        float e = (d > -20.0f) ? __expf(d) : 0.0f;
        S = (S + Z * d) * e;
        Z = Z * e + 1.0f;
        m[3] = m[2]; t[3] = t[2];
        m[2] = m[1]; t[2] = t[1];
        m[1] = m[0]; t[1] = t[0];
        m[0] = x;    t[0] = idx;
    } else {
        insert_top4_dev(m, t, x, idx);
        float d = x - m[0];
        if (d > -20.0f) {
            float e = __expf(d);
            Z += e;
            S += d * e;
        }
    }
}

__device__ __forceinline__ void merge_online_state(
    float m[4], int32_t t[4], float& Z, float& S,
    const float om[4], const int32_t ot[4], float oZ, float oS
) {
    if (ot[0] < 0) return;
    if (t[0] < 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            m[k] = om[k];
            t[k] = ot[k];
        }
        Z = oZ;
        S = oS;
        return;
    }
    float M = fmaxf(m[0], om[0]);
    float dA = m[0] - M;
    float dB = om[0] - M;
    float eA = (dA > -20.0f) ? __expf(dA) : 0.0f;
    float eB = (dB > -20.0f) ? __expf(dB) : 0.0f;
    S = eA * (S + dA * Z) + eB * (oS + dB * oZ);
    Z = Z * eA + oZ * eB;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (ot[k] >= 0) {
            insert_top4_dev(m, t, om[k], ot[k]);
        }
    }
}

__device__ __forceinline__ void warp_reduce_online_top4(
    float m[4], int32_t t[4], float& Z, float& S
) {
    unsigned int mask = 0xffffffff;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float om[4];
        int32_t ot[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            om[k] = __shfl_down_sync(mask, m[k], offset);
            ot[k] = __shfl_down_sync(mask, t[k], offset);
        }
        float oZ = __shfl_down_sync(mask, Z, offset);
        float oS = __shfl_down_sync(mask, S, offset);
        merge_online_state(m, t, Z, S, om, ot, oZ, oS);
    }
}

__global__ void reduce_logits_splitk_stage1_kernel(
    const float* __restrict__ logits,
    size_t n_vocab,
    int32_t vocab_offset,
    int split_k,
    SplitKPartial* __restrict__ partials
) {
    const size_t b = blockIdx.x;
    const int k_id = blockIdx.y;
    const float* row = logits + (b * n_vocab);

    const size_t chunk = (n_vocab + split_k - 1) / split_k;
    const size_t v_start = static_cast<size_t>(k_id) * chunk;
    const size_t v_end = (v_start + chunk < n_vocab) ? (v_start + chunk) : n_vocab;

    float l_m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t l_t[4] = {-1, -1, -1, -1};
    float l_Z = 0.0f;
    float l_S = 0.0f;

    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15) == 0;
    if (aligned16 && v_start < v_end) {
        const size_t vec_start = (v_start + 3) / 4;
        const size_t vec_end = v_end / 4;
        for (size_t i = v_start + threadIdx.x; i < vec_start * 4 && i < v_end; i += blockDim.x) {
            update_online_top4(l_m, l_t, l_Z, l_S, __ldg(row + i), vocab_offset + static_cast<int32_t>(i));
        }
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (size_t iv = vec_start + threadIdx.x; iv < vec_end; iv += blockDim.x) {
            float4 v = __ldg(row4 + iv);
            int32_t base = vocab_offset + static_cast<int32_t>(iv * 4);
            update_online_top4(l_m, l_t, l_Z, l_S, v.x, base + 0);
            update_online_top4(l_m, l_t, l_Z, l_S, v.y, base + 1);
            update_online_top4(l_m, l_t, l_Z, l_S, v.z, base + 2);
            update_online_top4(l_m, l_t, l_Z, l_S, v.w, base + 3);
        }
        for (size_t i = vec_end * 4 + threadIdx.x; i < v_end; i += blockDim.x) {
            update_online_top4(l_m, l_t, l_Z, l_S, __ldg(row + i), vocab_offset + static_cast<int32_t>(i));
        }
    } else {
        for (size_t i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
            update_online_top4(l_m, l_t, l_Z, l_S, __ldg(row + i), vocab_offset + static_cast<int32_t>(i));
        }
    }

    warp_reduce_online_top4(l_m, l_t, l_Z, l_S);

    __shared__ float s_m[8][4];
    __shared__ int32_t s_t[8][4];
    __shared__ float s_Z[8];
    __shared__ float s_S[8];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_m[warp_id][k] = l_m[k];
            s_t[warp_id][k] = l_t[k];
        }
        s_Z[warp_id] = l_Z;
        s_S[warp_id] = l_S;
    }
    __syncthreads();

    if (warp_id == 0) {
        float bm[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bt[4] = {-1, -1, -1, -1};
        float bZ = 0.0f;
        float bS = 0.0f;
        if (lane < num_warps) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                bm[k] = s_m[lane][k];
                bt[k] = s_t[lane][k];
            }
            bZ = s_Z[lane];
            bS = s_S[lane];
        }
        warp_reduce_online_top4(bm, bt, bZ, bS);
        if (lane == 0) {
            SplitKPartial& dst = partials[b * split_k + k_id];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst.tok[k] = bt[k];
                dst.logit[k] = bm[k];
            }
            dst.sum_exp = bZ;
            dst.sum_z_exp = bS;
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void reduce_logits_splitk_merge_top4_kernel(
    const SplitKPartial* __restrict__ partials,
    int split_k,
    size_t n_vocab_entropy,
    LogitsReduction4* __restrict__ out
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaGridDependencySynchronize();
#endif
    const size_t b = blockIdx.x;
    const int lane = threadIdx.x;

    float bm[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t bt[4] = {-1, -1, -1, -1};
    float bZ = 0.0f;
    float bS = 0.0f;

    if (lane < split_k) {
        const SplitKPartial& p = partials[b * split_k + lane];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            bm[k] = p.logit[k];
            bt[k] = p.tok[k];
        }
        bZ = p.sum_exp;
        bS = p.sum_z_exp;
    }

    warp_reduce_online_top4(bm, bt, bZ, bS);

    if (lane == 0) {
        float inv_z = 1.0f / fmaxf(bZ, 1e-12f);
        float raw_h = fmaxf(0.0f, logf(fmaxf(bZ, 1.0f)) - bS * inv_z);
        float norm_h = fminf(1.0f, raw_h / fmaxf(logf(static_cast<float>(n_vocab_entropy)), 1.0f));

        LogitsReduction4& dst = out[b];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst.tok[k] = bt[k];
            dst.logit[k] = bm[k];
            dst.prob[k] = (bt[k] >= 0) ? fminf(1.0f, fmaxf(0.0f, __expf(bm[k] - bm[0]) * inv_z)) : 0.0f;
        }
        dst.sum_exp = bZ;
        dst.sum_z_exp = bS;
        dst.entropy_estimate = norm_h;
    }
}

__global__ void reduce_logits_splitk_merge_legacy_kernel(
    const SplitKPartial* __restrict__ partials,
    int split_k,
    size_t n_vocab_entropy,
    LogitsReduction* __restrict__ out
) {
    const size_t b = blockIdx.x;
    const int lane = threadIdx.x;

    float bm[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t bt[4] = {-1, -1, -1, -1};
    float bZ = 0.0f;
    float bS = 0.0f;

    if (lane < split_k) {
        const SplitKPartial& p = partials[b * split_k + lane];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            bm[k] = p.logit[k];
            bt[k] = p.tok[k];
        }
        bZ = p.sum_exp;
        bS = p.sum_z_exp;
    }

    warp_reduce_online_top4(bm, bt, bZ, bS);

    if (lane == 0) {
        float inv_z = 1.0f / fmaxf(bZ, 1e-12f);
        float p1 = fminf(1.0f, fmaxf(0.0f, inv_z));
        float p2 = (bt[1] >= 0) ? fminf(1.0f - p1, fmaxf(0.0f, __expf(bm[1] - bm[0]) * inv_z)) : 0.0f;
        float raw_h = fmaxf(0.0f, logf(fmaxf(bZ, 1.0f)) - bS * inv_z);
        float norm_h = fminf(1.0f, raw_h / fmaxf(logf(static_cast<float>(n_vocab_entropy)), 1.0f));

        out[b].top_token        = bt[0];
        out[b].second_token     = bt[1] >= 0 ? bt[1] : bt[0];
        out[b].max_logit        = bm[0];
        out[b].second_logit     = bm[1];
        out[b].top_prob         = p1;
        out[b].second_prob      = p2;
        out[b].entropy_estimate = norm_h;
    }
}

inline int resolve_device_id(int device_id, const float* d_ptr) {
    if (device_id >= 0) return device_id;
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, d_ptr) == cudaSuccess && attr.device >= 0) {
        return attr.device;
    }
    cudaGetLastError();
    int cur = 0;
    cudaGetDevice(&cur);
    return cur;
}

} // namespace

struct ReduceLogitsCudaWorkspace {
    static constexpr int MAX_DEVS = 16;
    struct DevSlot {
        SplitKPartial* d_partials = nullptr;
        size_t partials_cap = 0;
        LogitsReduction4* d_out = nullptr;
        size_t out_cap = 0;
        LogitsReduction4* h_pinned = nullptr;
        size_t pinned_cap = 0;
        cudaEvent_t done_event = nullptr;
        bool event_created = false;
        int cc_major = -1; // Cached compute capability for sm_90+ CUDA 13 PDL launch guard
    } devs[MAX_DEVS];
};

static inline void launch_splitk_merge_top4(
    ReduceLogitsCudaWorkspace::DevSlot& slot,
    int dev,
    size_t batch_size,
    int split_k,
    size_t n_vocab_entropy,
    cudaStream_t stream
) {
    if (slot.cc_major < 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            slot.cc_major = maj;
        } else {
            slot.cc_major = 0;
        }
    }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (slot.cc_major >= 9) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim  = dim3(static_cast<unsigned int>(batch_size), 1, 1);
        cfg.blockDim = dim3(32, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        if (cudaLaunchKernelEx(&cfg, reduce_logits_splitk_merge_top4_kernel,
                               slot.d_partials, split_k, n_vocab_entropy, slot.d_out) == cudaSuccess) {
            return;
        }
        cudaGetLastError();
    }
#endif
    reduce_logits_splitk_merge_top4_kernel<<<static_cast<unsigned int>(batch_size), 32, 0, stream>>>(
        slot.d_partials, split_k, n_vocab_entropy, slot.d_out
    );
}

ReduceLogitsCudaWorkspace* reduce_logits_cuda_workspace_create() {
    return new ReduceLogitsCudaWorkspace();
}

void reduce_logits_cuda_workspace_destroy(ReduceLogitsCudaWorkspace* ws) {
    if (!ws) return;
    int orig_dev = 0;
    cudaGetDevice(&orig_dev);
    for (int d = 0; d < ReduceLogitsCudaWorkspace::MAX_DEVS; ++d) {
        auto& slot = ws->devs[d];
        if (slot.d_partials || slot.d_out || slot.event_created) {
            cudaSetDevice(d);
            if (slot.d_partials) cudaFree(slot.d_partials);
            if (slot.d_out) cudaFree(slot.d_out);
            if (slot.event_created && slot.done_event) cudaEventDestroy(slot.done_event);
        }
        if (slot.h_pinned) {
            cudaFreeHost(slot.h_pinned);
        }
    }
    cudaSetDevice(orig_dev);
    delete ws;
}

static bool ensure_workspace_slot(ReduceLogitsCudaWorkspace::DevSlot& slot, int dev_id, size_t batch_size, int split_k) {
    const size_t need_partials = batch_size * static_cast<size_t>(split_k);
    if (need_partials > slot.partials_cap || !slot.d_partials) {
        if (slot.d_partials) cudaFree(slot.d_partials);
        slot.partials_cap = std::max<size_t>(need_partials, 64 * SPLITK_MAX);
        if (cudaMalloc(&slot.d_partials, slot.partials_cap * sizeof(SplitKPartial)) != cudaSuccess) {
            slot.d_partials = nullptr;
            slot.partials_cap = 0;
            return false;
        }
    }
    if (batch_size > slot.out_cap || !slot.d_out) {
        if (slot.d_out) cudaFree(slot.d_out);
        slot.out_cap = std::max<size_t>(batch_size, 64);
        if (cudaMalloc(&slot.d_out, slot.out_cap * sizeof(LogitsReduction4)) != cudaSuccess) {
            slot.d_out = nullptr;
            slot.out_cap = 0;
            return false;
        }
    }
    if (batch_size > slot.pinned_cap || !slot.h_pinned) {
        if (slot.h_pinned) cudaFreeHost(slot.h_pinned);
        slot.pinned_cap = std::max<size_t>(batch_size, 64);
        if (cudaHostAlloc(&slot.h_pinned, slot.pinned_cap * sizeof(LogitsReduction4), cudaHostAllocPortable) != cudaSuccess) {
            slot.h_pinned = nullptr;
            slot.pinned_cap = 0;
            return false;
        }
    }
    if (!slot.event_created) {
        if (cudaEventCreateWithFlags(&slot.done_event, cudaEventDisableTiming) == cudaSuccess) {
            slot.event_created = true;
        }
    }
    (void)dev_id;
    return true;
}

void reduce_logits_cuda_top4_to_host(
    ReduceLogitsCudaWorkspace* ws,
    const float* d_logits,
    size_t n_vocab,
    size_t batch_size,
    LogitsReduction4* h_out,
    int device_id,
    void* cuda_stream
) {
    if (!ws || !d_logits || !h_out || batch_size == 0 || n_vocab == 0) return;

    const int dev = resolve_device_id(device_id, d_logits);
    if (dev < 0 || dev >= ReduceLogitsCudaWorkspace::MAX_DEVS) return;

    int orig_dev = 0;
    cudaGetDevice(&orig_dev);
    if (orig_dev != dev) cudaSetDevice(dev);

    const int split_k = (n_vocab >= 16384) ? SPLITK_MAX : 1;
    auto& slot = ws->devs[dev];
    if (!ensure_workspace_slot(slot, dev, batch_size, split_k)) {
        if (orig_dev != dev) cudaSetDevice(orig_dev);
        return;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid1(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(split_k));
    dim3 block1(256);
    reduce_logits_splitk_stage1_kernel<<<grid1, block1, 0, stream>>>(
        d_logits, n_vocab, 0, split_k, slot.d_partials
    );
    launch_splitk_merge_top4(slot, dev, batch_size, split_k, n_vocab, stream);

    cudaMemcpyAsync(slot.h_pinned, slot.d_out, batch_size * sizeof(LogitsReduction4), cudaMemcpyDeviceToHost, stream);
    if (slot.event_created) {
        cudaEventRecord(slot.done_event, stream);
        cudaEventSynchronize(slot.done_event);
    } else {
        cudaStreamSynchronize(stream);
    }

    std::copy(slot.h_pinned, slot.h_pinned + batch_size, h_out);
    if (orig_dev != dev) cudaSetDevice(orig_dev);
}

void reduce_logits_cuda_shards_to_host(
    ReduceLogitsCudaWorkspace* ws,
    const LogitsShardInput* shards,
    size_t n_shards,
    size_t batch_size,
    size_t total_vocab,
    LogitsReduction4* h_out
) {
    if (!ws || !shards || n_shards == 0 || batch_size == 0 || !h_out) return;
    if (n_shards == 1) {
        reduce_logits_cuda_top4_to_host(ws, shards[0].d_logits, shards[0].n_vocab_shard, batch_size, h_out, shards[0].device_id, shards[0].cuda_stream);
        return;
    }

    int orig_dev = 0;
    cudaGetDevice(&orig_dev);

    std::vector<const LogitsReduction4*> shard_ptrs(n_shards, nullptr);
    std::vector<int> shard_devs(n_shards, -1);

    // Enqueue all shards asynchronously across GPUs first
    for (size_t s = 0; s < n_shards; ++s) {
        const auto& sh = shards[s];
        if (!sh.d_logits || sh.n_vocab_shard == 0) continue;
        int dev = resolve_device_id(sh.device_id, sh.d_logits);
        if (dev < 0 || dev >= ReduceLogitsCudaWorkspace::MAX_DEVS) continue;
        shard_devs[s] = dev;
        cudaSetDevice(dev);

        const int split_k = (sh.n_vocab_shard >= 8192) ? SPLITK_MAX : 1;
        auto& slot = ws->devs[dev];
        if (!ensure_workspace_slot(slot, dev, batch_size, split_k)) continue;

        cudaStream_t stream = static_cast<cudaStream_t>(sh.cuda_stream);
        dim3 grid1(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(split_k));
        reduce_logits_splitk_stage1_kernel<<<grid1, 256, 0, stream>>>(
            sh.d_logits, sh.n_vocab_shard, sh.vocab_offset, split_k, slot.d_partials
        );
        launch_splitk_merge_top4(slot, dev, batch_size, split_k, total_vocab > 0 ? total_vocab : sh.n_vocab_shard, stream);
        cudaMemcpyAsync(slot.h_pinned, slot.d_out, batch_size * sizeof(LogitsReduction4), cudaMemcpyDeviceToHost, stream);
        if (slot.event_created) {
            cudaEventRecord(slot.done_event, stream);
        }
        shard_ptrs[s] = slot.h_pinned;
    }

    // Synchronize all shard events
    std::vector<const LogitsReduction4*> valid_ptrs;
    valid_ptrs.reserve(n_shards);
    for (size_t s = 0; s < n_shards; ++s) {
        int dev = shard_devs[s];
        if (dev < 0 || !shard_ptrs[s]) continue;
        cudaSetDevice(dev);
        auto& slot = ws->devs[dev];
        if (slot.event_created) {
            cudaEventSynchronize(slot.done_event);
        } else {
            cudaStreamSynchronize(static_cast<cudaStream_t>(shards[s].cuda_stream));
        }
        valid_ptrs.push_back(shard_ptrs[s]);
    }

    cudaSetDevice(orig_dev);
    merge_logits_shards_top4(valid_ptrs.data(), valid_ptrs.size(), batch_size, total_vocab, h_out);
}

void reduce_logits_cuda(
    const float* d_logits,
    size_t n_vocab,
    size_t batch_size,
    LogitsReduction* d_out_reductions,
    void* cuda_stream
) {
    if (!d_logits || !d_out_reductions || batch_size == 0 || n_vocab == 0) return;

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const int split_k = (n_vocab >= 16384) ? SPLITK_MAX : 1;
    SplitKPartial* d_partials = nullptr;
    if (cudaMallocAsync(&d_partials, batch_size * split_k * sizeof(SplitKPartial), stream) != cudaSuccess) {
        if (cudaMalloc(&d_partials, batch_size * split_k * sizeof(SplitKPartial)) != cudaSuccess) return;
        dim3 grid1(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(split_k));
        reduce_logits_splitk_stage1_kernel<<<grid1, 256, 0, stream>>>(d_logits, n_vocab, 0, split_k, d_partials);
        reduce_logits_splitk_merge_legacy_kernel<<<static_cast<unsigned int>(batch_size), 32, 0, stream>>>(d_partials, split_k, n_vocab, d_out_reductions);
        cudaStreamSynchronize(stream);
        cudaFree(d_partials);
        return;
    }

    dim3 grid1(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(split_k));
    reduce_logits_splitk_stage1_kernel<<<grid1, 256, 0, stream>>>(d_logits, n_vocab, 0, split_k, d_partials);
    reduce_logits_splitk_merge_legacy_kernel<<<static_cast<unsigned int>(batch_size), 32, 0, stream>>>(d_partials, split_k, n_vocab, d_out_reductions);
    cudaFreeAsync(d_partials, stream);
}

void reduce_logits_cuda_to_host(const float* d_logits, size_t n_vocab, size_t batch_size, LogitsReduction* h_out, void** d_buf, size_t* d_cap, int device_id, void* cuda_stream) {
    if (!d_logits || !h_out || batch_size == 0 || n_vocab == 0 || !d_buf || !d_cap) return;

    int orig_device = 0;
    cudaGetDevice(&orig_device);
    const int dev = resolve_device_id(device_id, d_logits);
    if (dev >= 0 && dev != orig_device) {
        cudaSetDevice(dev);
    }

    const int split_k = (n_vocab >= 16384) ? SPLITK_MAX : 1;
    const size_t need_bytes = batch_size * sizeof(LogitsReduction) + batch_size * split_k * sizeof(SplitKPartial) + 64;
    if (need_bytes > *d_cap || !*d_buf) {
        if (*d_buf) cudaFree(*d_buf);
        const size_t min_bytes = 64 * (sizeof(LogitsReduction) + SPLITK_MAX * sizeof(SplitKPartial)) + 64;
        *d_cap = std::max(need_bytes, min_bytes);
        if (cudaMalloc(d_buf, *d_cap) != cudaSuccess) {
            *d_buf = nullptr;
            *d_cap = 0;
            if (dev != orig_device) cudaSetDevice(orig_device);
            return;
        }
    }

    LogitsReduction* d_out = static_cast<LogitsReduction*>(*d_buf);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(d_out + batch_size);
    const uintptr_t aligned_addr = (base_addr + 63) & ~uintptr_t(63);
    SplitKPartial* d_partials = reinterpret_cast<SplitKPartial*>(aligned_addr);

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid1(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(split_k));
    reduce_logits_splitk_stage1_kernel<<<grid1, 256, 0, stream>>>(
        d_logits, n_vocab, 0, split_k, d_partials
    );
    reduce_logits_splitk_merge_legacy_kernel<<<static_cast<unsigned int>(batch_size), 32, 0, stream>>>(
        d_partials, split_k, n_vocab, d_out
    );
    cudaMemcpyAsync(h_out, d_out, batch_size * sizeof(LogitsReduction), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (dev >= 0 && dev != orig_device) {
        cudaSetDevice(orig_device);
    }
}

void reduce_logits_cuda_free(void* d_buf, int device_id) {
    if (d_buf) {
        int orig_device = 0;
        if (device_id >= 0) {
            cudaGetDevice(&orig_device);
            cudaSetDevice(device_id);
        }
        cudaFree(d_buf);
        if (device_id >= 0) {
            cudaSetDevice(orig_device);
        }
    }
}

} // namespace kernels
} // namespace diffusion
#endif

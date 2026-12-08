#include "kernels/spec_verify.h"

#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace diffusion {
namespace kernels {

namespace {

constexpr int SPEC_MAX_ROWS    = 64;
constexpr int SPEC_MAX_DEVS    = 16;

struct ArgmaxPair {
    float   val;
    int32_t idx;
};

__device__ __forceinline__ void warp_argmax(float& val, int32_t& idx) {
    constexpr unsigned int mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float   ov = __shfl_down_sync(mask, val, offset);
        const int32_t oi = __shfl_down_sync(mask, idx, offset);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__global__ void spec_verify_splitk_argmax_kernel(
    const float* __restrict__ logits,
    size_t                    n_vocab,
    int32_t                   vocab_offset,
    int                       split_k,
    ArgmaxPair*  __restrict__ partials
) {
    const size_t row_id = blockIdx.x;
    const int    k_id   = blockIdx.y;
    const float* row    = logits + row_id * n_vocab;

    const size_t chunk   = (n_vocab + static_cast<size_t>(split_k) - 1) / static_cast<size_t>(split_k);
    const size_t v_start = static_cast<size_t>(k_id) * chunk;
    const size_t v_end   = (v_start + chunk < n_vocab) ? (v_start + chunk) : n_vocab;

    float   best_v = -1e30f;
    int32_t best_i = vocab_offset;

    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15) == 0;
    if (aligned16 && v_start < v_end) {
        const size_t vec_start = (v_start + 3) / 4;
        const size_t vec_end   = v_end / 4;
        for (size_t i = v_start + threadIdx.x; i < vec_start * 4 && i < v_end; i += blockDim.x) {
            const float x = __ldg(row + i);
            const int32_t id = vocab_offset + static_cast<int32_t>(i);
            if (x > best_v) { best_v = x; best_i = id; }
        }
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (size_t iv = vec_start + threadIdx.x; iv < vec_end; iv += blockDim.x) {
            const float4 v = __ldg(row4 + iv);
            const int32_t base = vocab_offset + static_cast<int32_t>(iv * 4);
            if (v.x > best_v) { best_v = v.x; best_i = base + 0; }
            if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
            if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
            if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
        }
        for (size_t i = vec_end * 4 + threadIdx.x; i < v_end; i += blockDim.x) {
            const float x = __ldg(row + i);
            const int32_t id = vocab_offset + static_cast<int32_t>(i);
            if (x > best_v) { best_v = x; best_i = id; }
        }
    } else {
        for (size_t i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
            const float x = __ldg(row + i);
            const int32_t id = vocab_offset + static_cast<int32_t>(i);
            if (x > best_v) { best_v = x; best_i = id; }
        }
    }

    warp_argmax(best_v, best_i);

    __shared__ float   s_val[32];
    __shared__ int32_t s_idx[32];
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float   wv = (lane < nwarps) ? s_val[lane] : -1e30f;
        int32_t wi = (lane < nwarps) ? s_idx[lane] : vocab_offset;
        warp_argmax(wv, wi);
        if (lane == 0) {
            partials[row_id * static_cast<size_t>(split_k) + static_cast<size_t>(k_id)] = { wv, wi };
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Stage 2A: Reduce split_k partials for all n_rows, compare against draft_tokens[0..n_draft-1],
// and emit compact 16-byte SpecVerifyResult. Launched as 1 block of 64 threads (covers up to 64 rows).
__global__ void spec_verify_linear_merge_kernel(
    const ArgmaxPair* __restrict__ partials,
    int                            split_k,
    const int32_t*    __restrict__ draft_tokens,
    int32_t                        n_draft,
    SpecVerifyResult* __restrict__ out_result
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const int32_t n_rows = n_draft + 1;
    __shared__ int32_t s_argmax[SPEC_MAX_ROWS];

    const int r = static_cast<int>(threadIdx.x);
    if (r < n_rows && r < SPEC_MAX_ROWS) {
        float   bv = -1e30f;
        int32_t bi = 0;
        const ArgmaxPair* base = partials + static_cast<size_t>(r) * static_cast<size_t>(split_k);
        for (int k = 0; k < split_k; ++k) {
            const ArgmaxPair p = base[k];
            if (p.val > bv || (p.val == bv && p.idx < bi)) {
                bv = p.val;
                bi = p.idx;
            }
        }
        s_argmax[r] = bi;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t acc = 0;
        const int32_t lim = (n_draft < SPEC_MAX_ROWS - 1) ? n_draft : (SPEC_MAX_ROWS - 1);
        for (int32_t i = 0; i < lim; ++i) {
            if (s_argmax[i] == draft_tokens[i]) {
                acc++;
            } else {
                break;
            }
        }
        SpecVerifyResult res;
        res.n_accepted       = acc;
        res.bonus_token      = s_argmax[acc];
        res.bonus_prob       = 1.0f;
        res.first_reject_pos = acc;
        *out_result = res;
    }
}

// Stage 2B: Reduce split_k partials into per-row ArgmaxPair (for multi-GPU shard merge or tree argmax).
__global__ void spec_argmax_rows_merge_kernel(
    const ArgmaxPair* __restrict__ partials,
    int                            split_k,
    int32_t                        n_rows,
    ArgmaxPair*       __restrict__ out_pairs,
    int32_t*          __restrict__ out_tokens
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const int32_t r = static_cast<int32_t>(threadIdx.x);
    if (r < n_rows) {
        float   bv = -1e30f;
        int32_t bi = 0;
        const ArgmaxPair* base = partials + static_cast<size_t>(r) * static_cast<size_t>(split_k);
        for (int k = 0; k < split_k; ++k) {
            const ArgmaxPair p = base[k];
            if (p.val > bv || (p.val == bv && p.idx < bi)) {
                bv = p.val;
                bi = p.idx;
            }
        }
        if (out_pairs)  out_pairs[r]  = { bv, bi };
        if (out_tokens) out_tokens[r] = bi;
    }
}

inline int choose_split_k(size_t n_vocab, int32_t n_rows) {
    if (n_vocab >= 131072 && n_rows <= 8)  return 8;
    if (n_vocab >= 65536  && n_rows <= 16) return 4;
    if (n_vocab >= 32768  && n_rows <= 32) return 2;
    return 1;
}

inline int infer_device_id(const void* d_ptr, int hint) {
    if (hint >= 0) return hint;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, d_ptr) == cudaSuccess && attr.device >= 0) {
        return attr.device;
    }
    cudaGetLastError();
    int cur = 0;
    cudaGetDevice(&cur);
    return cur;
}

} // namespace

struct SpecVerifyCudaWorkspace {
    struct DevSlot {
        ArgmaxPair*       d_partials     = nullptr;
        size_t            partials_cap   = 0;
        int32_t*          d_draft_toks   = nullptr;
        size_t            draft_cap      = 0;
        SpecVerifyResult* d_result       = nullptr;
        SpecVerifyResult* h_result_pin   = nullptr;
        ArgmaxPair*       d_pairs        = nullptr;
        ArgmaxPair*       h_pairs_pin    = nullptr;
        size_t            pairs_cap      = 0;
        int32_t*          d_row_argmax   = nullptr;
        int32_t*          h_row_argmax   = nullptr;
        size_t            argmax_cap     = 0;
        void*             d_stoch_part   = nullptr;
        size_t            stoch_part_cap = 0;
        void*             d_stoch_rows   = nullptr;
        void*             h_stoch_pin    = nullptr;
        float*            d_draft_probs  = nullptr;
        float*            d_u_rand       = nullptr;
        size_t            stoch_rows_cap = 0;
        cudaEvent_t       done_event     = nullptr;
        int               cc_major       = -1;
    } devs[SPEC_MAX_DEVS];
};

static inline int query_cc_major(SpecVerifyCudaWorkspace::DevSlot& slot, int dev) {
    if (slot.cc_major < 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            slot.cc_major = maj;
        } else {
            slot.cc_major = 0;
        }
    }
    return slot.cc_major;
}

static inline void ensure_slot_buffers(SpecVerifyCudaWorkspace::DevSlot& slot, int dev, size_t n_partials, size_t n_rows) {
    cudaSetDevice(dev);
    if (slot.partials_cap < n_partials) {
        if (slot.d_partials) cudaFree(slot.d_partials);
        cudaMalloc(&slot.d_partials, n_partials * sizeof(ArgmaxPair));
        slot.partials_cap = n_partials;
    }
    if (slot.draft_cap < n_rows) {
        if (slot.d_draft_toks) cudaFree(slot.d_draft_toks);
        cudaMalloc(&slot.d_draft_toks, n_rows * sizeof(int32_t));
        slot.draft_cap = n_rows;
    }
    if (!slot.d_result) {
        cudaMalloc(&slot.d_result, sizeof(SpecVerifyResult));
    }
    if (!slot.h_result_pin) {
        cudaMallocHost(&slot.h_result_pin, sizeof(SpecVerifyResult));
    }
    if (slot.pairs_cap < n_rows) {
        if (slot.d_pairs)     cudaFree(slot.d_pairs);
        if (slot.h_pairs_pin) cudaFreeHost(slot.h_pairs_pin);
        cudaMalloc(&slot.d_pairs, n_rows * sizeof(ArgmaxPair));
        cudaMallocHost(&slot.h_pairs_pin, n_rows * sizeof(ArgmaxPair));
        slot.pairs_cap = n_rows;
    }
    if (slot.argmax_cap < n_rows) {
        if (slot.d_row_argmax) cudaFree(slot.d_row_argmax);
        if (slot.h_row_argmax) cudaFreeHost(slot.h_row_argmax);
        cudaMalloc(&slot.d_row_argmax, n_rows * sizeof(int32_t));
        cudaMallocHost(&slot.h_row_argmax, n_rows * sizeof(int32_t));
        slot.argmax_cap = n_rows;
    }
    if (!slot.done_event) {
        cudaEventCreateWithFlags(&slot.done_event, cudaEventDisableTiming);
    }
}

SpecVerifyCudaWorkspace* spec_verify_cuda_workspace_create() {
    return new SpecVerifyCudaWorkspace();
}

void spec_verify_cuda_workspace_destroy(SpecVerifyCudaWorkspace* ws) {
    if (!ws) return;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    for (int d = 0; d < SPEC_MAX_DEVS; ++d) {
        auto& s = ws->devs[d];
        if (!s.d_partials && !s.d_result && !s.done_event) continue;
        cudaSetDevice(d);
        if (s.d_partials)   cudaFree(s.d_partials);
        if (s.d_draft_toks) cudaFree(s.d_draft_toks);
        if (s.d_result)     cudaFree(s.d_result);
        if (s.h_result_pin) cudaFreeHost(s.h_result_pin);
        if (s.d_pairs)      cudaFree(s.d_pairs);
        if (s.h_pairs_pin)  cudaFreeHost(s.h_pairs_pin);
        if (s.d_row_argmax)  cudaFree(s.d_row_argmax);
        if (s.h_row_argmax)  cudaFreeHost(s.h_row_argmax);
        if (s.d_stoch_part)  cudaFree(s.d_stoch_part);
        if (s.d_stoch_rows)  cudaFree(s.d_stoch_rows);
        if (s.h_stoch_pin)   cudaFreeHost(s.h_stoch_pin);
        if (s.d_draft_probs) cudaFree(s.d_draft_probs);
        if (s.d_u_rand)      cudaFree(s.d_u_rand);
        if (s.done_event)    cudaEventDestroy(s.done_event);
    }
    cudaSetDevice(prev_dev);
    delete ws;
}

SpecVerifyResult spec_verify_greedy_cuda(
    SpecVerifyCudaWorkspace* ws,
    const float*             d_logits,
    size_t                   n_vocab,
    const int32_t*           h_draft_tokens,
    int32_t                  n_draft,
    int                      device_id,
    void*                    cuda_stream
) {
    SpecVerifyResult out{};
    if (!ws || !d_logits || n_vocab == 0 || n_draft < 0 || n_draft >= SPEC_MAX_ROWS) {
        return out;
    }
    const int32_t n_rows = n_draft + 1;
    const int dev = infer_device_id(d_logits, device_id);
    if (dev < 0 || dev >= SPEC_MAX_DEVS) return out;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    auto& slot = ws->devs[dev];
    const int split_k = choose_split_k(n_vocab, n_rows);
    ensure_slot_buffers(slot, dev, static_cast<size_t>(n_rows) * static_cast<size_t>(split_k), static_cast<size_t>(n_rows));

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    if (n_draft > 0 && h_draft_tokens) {
        cudaMemcpyAsync(slot.d_draft_toks, h_draft_tokens, static_cast<size_t>(n_draft) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    }

    dim3 grid1(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(split_k), 1);
    spec_verify_splitk_argmax_kernel<<<grid1, 256, 0, stream>>>(
        d_logits, n_vocab, 0, split_k, slot.d_partials
    );

    const unsigned int block2 = (n_rows <= 32) ? 32u : 64u;
    bool launched_pdl = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (query_cc_major(slot, dev) >= 9) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim  = dim3(1, 1, 1);
        cfg.blockDim = dim3(block2, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        if (cudaLaunchKernelEx(&cfg, spec_verify_linear_merge_kernel,
                               slot.d_partials, split_k, slot.d_draft_toks, n_draft, slot.d_result) == cudaSuccess) {
            launched_pdl = true;
        } else {
            cudaGetLastError();
        }
    }
#endif
    if (!launched_pdl) {
        spec_verify_linear_merge_kernel<<<1, block2, 0, stream>>>(
            slot.d_partials, split_k, slot.d_draft_toks, n_draft, slot.d_result
        );
    }

    cudaMemcpyAsync(slot.h_result_pin, slot.d_result, sizeof(SpecVerifyResult), cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(slot.done_event, stream);
    cudaEventSynchronize(slot.done_event);
    out = *slot.h_result_pin;

    if (prev_dev != dev) cudaSetDevice(prev_dev);
    return out;
}

void spec_argmax_rows_cuda(
    SpecVerifyCudaWorkspace* ws,
    const float*             d_logits,
    size_t                   n_vocab,
    int32_t                  n_rows,
    int32_t*                 h_out_argmax,
    int                      device_id,
    void*                    cuda_stream
) {
    if (!ws || !d_logits || !h_out_argmax || n_vocab == 0 || n_rows <= 0 || n_rows > SPEC_MAX_ROWS) {
        return;
    }
    const int dev = infer_device_id(d_logits, device_id);
    if (dev < 0 || dev >= SPEC_MAX_DEVS) return;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    auto& slot = ws->devs[dev];
    const int split_k = choose_split_k(n_vocab, n_rows);
    ensure_slot_buffers(slot, dev, static_cast<size_t>(n_rows) * static_cast<size_t>(split_k), static_cast<size_t>(n_rows));

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid1(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(split_k), 1);
    spec_verify_splitk_argmax_kernel<<<grid1, 256, 0, stream>>>(
        d_logits, n_vocab, 0, split_k, slot.d_partials
    );

    const unsigned int block2 = (n_rows <= 32) ? 32u : 64u;
    spec_argmax_rows_merge_kernel<<<1, block2, 0, stream>>>(
        slot.d_partials, split_k, n_rows, nullptr, slot.d_row_argmax
    );

    cudaMemcpyAsync(slot.h_row_argmax, slot.d_row_argmax, static_cast<size_t>(n_rows) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(slot.done_event, stream);
    cudaEventSynchronize(slot.done_event);
    for (int32_t r = 0; r < n_rows; ++r) {
        h_out_argmax[r] = slot.h_row_argmax[r];
    }

    if (prev_dev != dev) cudaSetDevice(prev_dev);
}

void spec_argmax_rows_cuda_shards(
    SpecVerifyCudaWorkspace* ws,
    const LogitsShardInput*  shards,
    size_t                   n_shards,
    int32_t                  n_rows,
    int32_t*                 h_out_argmax
) {
    if (!ws || !shards || n_shards == 0 || !h_out_argmax || n_rows <= 0 || n_rows > SPEC_MAX_ROWS) {
        return;
    }
    if (n_shards == 1) {
        spec_argmax_rows_cuda(ws, shards[0].d_logits, shards[0].n_vocab_shard, n_rows, h_out_argmax, shards[0].device_id, shards[0].cuda_stream);
        return;
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    int shard_devs[SPEC_MAX_DEVS];
    const size_t use_shards = std::min<size_t>(n_shards, SPEC_MAX_DEVS);

    for (size_t s = 0; s < use_shards; ++s) {
        const auto& sh = shards[s];
        const int dev = infer_device_id(sh.d_logits, sh.device_id);
        shard_devs[s] = dev;
        auto& slot = ws->devs[dev];
        const int split_k = choose_split_k(sh.n_vocab_shard, n_rows);
        ensure_slot_buffers(slot, dev, static_cast<size_t>(n_rows) * static_cast<size_t>(split_k), static_cast<size_t>(n_rows));

        cudaStream_t stream = static_cast<cudaStream_t>(sh.cuda_stream);
        dim3 grid1(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(split_k), 1);
        spec_verify_splitk_argmax_kernel<<<grid1, 256, 0, stream>>>(
            sh.d_logits, sh.n_vocab_shard, sh.vocab_offset, split_k, slot.d_partials
        );
        const unsigned int block2 = (n_rows <= 32) ? 32u : 64u;
        spec_argmax_rows_merge_kernel<<<1, block2, 0, stream>>>(
            slot.d_partials, split_k, n_rows, slot.d_pairs, nullptr
        );
        cudaMemcpyAsync(slot.h_pairs_pin, slot.d_pairs, static_cast<size_t>(n_rows) * sizeof(ArgmaxPair), cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(slot.done_event, stream);
    }

    for (size_t s = 0; s < use_shards; ++s) {
        const int dev = shard_devs[s];
        cudaSetDevice(dev);
        cudaEventSynchronize(ws->devs[dev].done_event);
    }

    for (int32_t r = 0; r < n_rows; ++r) {
        float   bv = -std::numeric_limits<float>::infinity();
        int32_t bi = 0;
        for (size_t s = 0; s < use_shards; ++s) {
            const ArgmaxPair p = ws->devs[shard_devs[s]].h_pairs_pin[r];
            if (p.val > bv || (p.val == bv && p.idx < bi)) {
                bv = p.val;
                bi = p.idx;
            }
        }
        h_out_argmax[r] = bi;
    }

    cudaSetDevice(prev_dev);
}

SpecVerifyResult spec_verify_greedy_cuda_shards(
    SpecVerifyCudaWorkspace* ws,
    const LogitsShardInput*  shards,
    size_t                   n_shards,
    const int32_t*           h_draft_tokens,
    int32_t                  n_draft
) {
    SpecVerifyResult out{};
    if (!ws || !shards || n_shards == 0 || n_draft < 0 || n_draft >= SPEC_MAX_ROWS) {
        return out;
    }
    if (n_shards == 1) {
        return spec_verify_greedy_cuda(ws, shards[0].d_logits, shards[0].n_vocab_shard, h_draft_tokens, n_draft, shards[0].device_id, shards[0].cuda_stream);
    }
    int32_t row_argmax[SPEC_MAX_ROWS];
    spec_argmax_rows_cuda_shards(ws, shards, n_shards, n_draft + 1, row_argmax);
    int32_t acc = 0;
    for (int32_t i = 0; i < n_draft; ++i) {
        if (h_draft_tokens && row_argmax[i] == h_draft_tokens[i]) {
            acc++;
        } else {
            break;
        }
    }
    out.n_accepted       = acc;
    out.bonus_token      = row_argmax[acc];
    out.bonus_prob       = 1.0f;
    out.first_reject_pos = acc;
    return out;
}

namespace {

struct StochPartial {
    float   max_z;
    float   sum_exp;
    float   gumbel_score;
    float   q_z;
    int32_t gumbel_tok;
    int32_t pad;
};

__device__ __forceinline__ void stoch_combine_lse(float& m1, float& s1, float m2, float s2) {
    if (m2 > -1e29f) {
        if (m1 <= -1e29f) {
            m1 = m2;
            s1 = s2;
        } else {
            const float nm = fmaxf(m1, m2);
            s1 = s1 * __expf(m1 - nm) + s2 * __expf(m2 - nm);
            m1 = nm;
        }
    }
}

__device__ __forceinline__ uint32_t pcg_hash32(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__global__ void spec_verify_splitk_stochastic_kernel(
    const float* __restrict__ d_logits,
    size_t                    n_vocab,
    int32_t                   vocab_offset,
    int32_t                   split_k,
    const int32_t* __restrict__ d_draft_toks,
    int32_t                   n_draft,
    float                     inv_temp,
    uint32_t                  seed,
    StochPartial* __restrict__ d_partials
) {
    const int32_t row   = static_cast<int32_t>(blockIdx.x);
    const int32_t slice = static_cast<int32_t>(blockIdx.y);
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t lane  = tid & 31;
    const int32_t warp  = tid >> 5;

    const int32_t q_tok = (d_draft_toks && row < n_draft) ? d_draft_toks[row] : -1;
    const uint32_t row_seed = seed ^ (static_cast<uint32_t>(row) * 2654435761u) ^ 0x9e3779b9u;

    const float* row_ptr = d_logits + static_cast<size_t>(row) * n_vocab;
    const size_t chunk = (n_vocab + static_cast<size_t>(split_k) - 1) / static_cast<size_t>(split_k);
    const size_t start = static_cast<size_t>(slice) * chunk;
    const size_t end   = min(n_vocab, start + chunk);

    float   t_max_z  = -1e30f;
    float   t_sum    = 0.0f;
    float   t_best_g = -1e30f;
    int32_t t_best_t = 0;
    float   t_qz     = -1e30f;

    for (size_t i = start + static_cast<size_t>(tid); i < end; i += 256) {
        const float lv = row_ptr[i];
        const float z  = lv * inv_temp;
        if (z > t_max_z) {
            t_sum = (t_max_z > -1e29f ? t_sum * __expf(t_max_z - z) : 0.0f) + 1.0f;
            t_max_z = z;
        } else {
            t_sum += __expf(z - t_max_z);
        }
        const int32_t g_tok = vocab_offset + static_cast<int32_t>(i);
        if (g_tok == q_tok) {
            t_qz = z;
        } else {
            const uint32_t h = pcg_hash32(row_seed ^ static_cast<uint32_t>(g_tok));
            const float u = (static_cast<float>(h & 0x00FFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
            const float g = z - __logf(-__logf(u));
            if (g > t_best_g || (g == t_best_g && g_tok < t_best_t)) {
                t_best_g = g;
                t_best_t = g_tok;
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float   om = __shfl_down_sync(0xffffffffu, t_max_z,  off);
        const float   os = __shfl_down_sync(0xffffffffu, t_sum,    off);
        const float   og = __shfl_down_sync(0xffffffffu, t_best_g, off);
        const int32_t ot = __shfl_down_sync(0xffffffffu, t_best_t, off);
        const float   oq = __shfl_down_sync(0xffffffffu, t_qz,     off);
        stoch_combine_lse(t_max_z, t_sum, om, os);
        if (og > t_best_g || (og == t_best_g && ot < t_best_t)) {
            t_best_g = og;
            t_best_t = ot;
        }
        t_qz = fmaxf(t_qz, oq);
    }

    __shared__ float   sm_m[8], sm_s[8], sm_g[8], sm_q[8];
    __shared__ int32_t sm_t[8];
    if (lane == 0) {
        sm_m[warp] = t_max_z;
        sm_s[warp] = t_sum;
        sm_g[warp] = t_best_g;
        sm_t[warp] = t_best_t;
        sm_q[warp] = t_qz;
    }
    __syncthreads();

    if (warp == 0 && lane < 8) {
        float   bm = sm_m[lane];
        float   bs = sm_s[lane];
        float   bg = sm_g[lane];
        int32_t bt = sm_t[lane];
        float   bq = sm_q[lane];
        for (int off = 4; off > 0; off >>= 1) {
            const float   om = __shfl_down_sync(0xffu, bm, off);
            const float   os = __shfl_down_sync(0xffu, bs, off);
            const float   og = __shfl_down_sync(0xffu, bg, off);
            const int32_t ot = __shfl_down_sync(0xffu, bt, off);
            const float   oq = __shfl_down_sync(0xffu, bq, off);
            stoch_combine_lse(bm, bs, om, os);
            if (og > bg || (og == bg && ot < bt)) {
                bg = og;
                bt = ot;
            }
            bq = fmaxf(bq, oq);
        }
        if (lane == 0) {
            d_partials[row * split_k + slice] = StochPartial{bm, bs, bg, bq, bt, 0};
        }
    }
}

__global__ void spec_verify_stochastic_merge_kernel(
    const StochPartial* __restrict__ d_partials,
    int32_t                          split_k,
    const float*        __restrict__ d_draft_probs,
    const float*        __restrict__ d_u_rand,
    int32_t                          n_draft,
    StochPartial*       __restrict__ d_out_rows,
    SpecVerifyResult*   __restrict__ d_result
) {
    const int32_t r = static_cast<int32_t>(threadIdx.x);
    const int32_t n_rows = n_draft + 1;

    __shared__ float   s_p[SPEC_MAX_ROWS];
    __shared__ int32_t s_tok[SPEC_MAX_ROWS];

    if (r < n_rows) {
        const StochPartial* base = d_partials + r * split_k;
        StochPartial acc = base[0];
        for (int32_t k = 1; k < split_k; ++k) {
            const StochPartial o = base[k];
            stoch_combine_lse(acc.max_z, acc.sum_exp, o.max_z, o.sum_exp);
            if (o.gumbel_score > acc.gumbel_score || (o.gumbel_score == acc.gumbel_score && o.gumbel_tok < acc.gumbel_tok)) {
                acc.gumbel_score = o.gumbel_score;
                acc.gumbel_tok   = o.gumbel_tok;
            }
            acc.q_z = fmaxf(acc.q_z, o.q_z);
        }
        if (d_out_rows) {
            d_out_rows[r] = acc;
        }
        s_tok[r] = acc.gumbel_tok;
        s_p[r]   = (acc.q_z > -1e29f && acc.sum_exp > 0.0f)
            ? (__expf(acc.q_z - acc.max_z) / acc.sum_exp)
            : 0.0f;
    }
    __syncthreads();

    if (d_result && r == 0) {
        int32_t n_acc = 0;
        for (int32_t i = 0; i < n_draft; ++i) {
            const float p_tgt = s_p[i];
            const float q_p   = fmaxf(1e-6f, d_draft_probs[i]);
            if (p_tgt >= q_p || d_u_rand[i] * q_p <= p_tgt) {
                n_acc++;
            } else {
                break;
            }
        }
        SpecVerifyResult out{};
        out.n_accepted       = n_acc;
        out.bonus_token      = s_tok[n_acc];
        out.bonus_prob       = 1.0f;
        out.first_reject_pos = n_acc;
        *d_result = out;
    }
}

static inline void ensure_stoch_slot(SpecVerifyCudaWorkspace::DevSlot& slot, int dev, size_t n_partials, size_t n_rows) {
    ensure_slot_buffers(slot, dev, n_partials, n_rows);
    if (slot.stoch_part_cap < n_partials) {
        if (slot.d_stoch_part) cudaFree(slot.d_stoch_part);
        cudaMalloc(&slot.d_stoch_part, n_partials * sizeof(StochPartial));
        slot.stoch_part_cap = n_partials;
    }
    if (slot.stoch_rows_cap < n_rows) {
        if (slot.d_stoch_rows)  cudaFree(slot.d_stoch_rows);
        if (slot.h_stoch_pin)   cudaFreeHost(slot.h_stoch_pin);
        if (slot.d_draft_probs) cudaFree(slot.d_draft_probs);
        if (slot.d_u_rand)      cudaFree(slot.d_u_rand);
        cudaMalloc(&slot.d_stoch_rows,  n_rows * sizeof(StochPartial));
        cudaMallocHost(&slot.h_stoch_pin, n_rows * sizeof(StochPartial));
        cudaMalloc(&slot.d_draft_probs, n_rows * sizeof(float));
        cudaMalloc(&slot.d_u_rand,      n_rows * sizeof(float));
        slot.stoch_rows_cap = n_rows;
    }
}

} // namespace

SpecVerifyResult spec_verify_stochastic_cuda(
    SpecVerifyCudaWorkspace* ws,
    const float*             d_logits,
    size_t                   n_vocab,
    const int32_t*           h_draft_tokens,
    const float*             h_draft_probs,
    int32_t                  n_draft,
    float                    temperature,
    const float*             h_u_rand,
    uint32_t                 seed,
    int                      device_id,
    void*                    cuda_stream
) {
    if (temperature <= 0.0f) {
        return spec_verify_greedy_cuda(ws, d_logits, n_vocab, h_draft_tokens, n_draft, device_id, cuda_stream);
    }
    SpecVerifyResult out{};
    if (!ws || !d_logits || n_vocab == 0 || n_draft < 0 || n_draft >= SPEC_MAX_ROWS || !h_u_rand) {
        return out;
    }
    const int32_t n_rows = n_draft + 1;
    const int dev = infer_device_id(d_logits, device_id);
    if (dev < 0 || dev >= SPEC_MAX_DEVS) return out;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    auto& slot = ws->devs[dev];
    const int split_k = choose_split_k(n_vocab, n_rows);
    ensure_stoch_slot(slot, dev, static_cast<size_t>(n_rows) * static_cast<size_t>(split_k), static_cast<size_t>(n_rows));

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    if (n_draft > 0 && h_draft_tokens && h_draft_probs) {
        cudaMemcpyAsync(slot.d_draft_toks,  h_draft_tokens, static_cast<size_t>(n_draft) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(slot.d_draft_probs, h_draft_probs,  static_cast<size_t>(n_draft) * sizeof(float),   cudaMemcpyHostToDevice, stream);
    }
    cudaMemcpyAsync(slot.d_u_rand, h_u_rand, static_cast<size_t>(n_rows) * sizeof(float), cudaMemcpyHostToDevice, stream);

    const float inv_t = 1.0f / std::max(1e-5f, temperature);
    dim3 grid1(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(split_k), 1);
    spec_verify_splitk_stochastic_kernel<<<grid1, 256, 0, stream>>>(
        d_logits, n_vocab, 0, split_k, slot.d_draft_toks, n_draft, inv_t, seed,
        static_cast<StochPartial*>(slot.d_stoch_part)
    );

    const unsigned int block2 = (n_rows <= 32) ? 32u : 64u;
    spec_verify_stochastic_merge_kernel<<<1, block2, 0, stream>>>(
        static_cast<const StochPartial*>(slot.d_stoch_part), split_k,
        slot.d_draft_probs, slot.d_u_rand, n_draft,
        nullptr, slot.d_result
    );

    cudaMemcpyAsync(slot.h_result_pin, slot.d_result, sizeof(SpecVerifyResult), cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(slot.done_event, stream);
    cudaEventSynchronize(slot.done_event);
    out = *slot.h_result_pin;

    if (prev_dev != dev) cudaSetDevice(prev_dev);
    return out;
}

SpecVerifyResult spec_verify_stochastic_cuda_shards(
    SpecVerifyCudaWorkspace* ws,
    const LogitsShardInput*  shards,
    size_t                   n_shards,
    const int32_t*           h_draft_tokens,
    const float*             h_draft_probs,
    int32_t                  n_draft,
    float                    temperature,
    const float*             h_u_rand,
    uint32_t                 seed
) {
    if (temperature <= 0.0f) {
        return spec_verify_greedy_cuda_shards(ws, shards, n_shards, h_draft_tokens, n_draft);
    }
    SpecVerifyResult out{};
    if (!ws || !shards || n_shards == 0 || n_draft < 0 || n_draft >= SPEC_MAX_ROWS || !h_u_rand) {
        return out;
    }
    if (n_shards == 1) {
        return spec_verify_stochastic_cuda(
            ws, shards[0].d_logits, shards[0].n_vocab_shard,
            h_draft_tokens, h_draft_probs, n_draft, temperature, h_u_rand, seed,
            shards[0].device_id, shards[0].cuda_stream);
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    const size_t use_shards = std::min(n_shards, static_cast<size_t>(SPEC_MAX_DEVS));
    const int32_t n_rows = n_draft + 1;
    const float inv_t = 1.0f / std::max(1e-5f, temperature);

    bool distinct_devs = true;
    int shard_devs[SPEC_MAX_DEVS];
    for (size_t s = 0; s < use_shards; ++s) {
        const int dev = infer_device_id(shards[s].d_logits, shards[s].device_id);
        shard_devs[s] = dev;
        for (size_t p = 0; p < s; ++p) {
            if (shard_devs[p] == dev) distinct_devs = false;
        }
    }

    std::vector<StochPartial> shard_host_rows(use_shards * static_cast<size_t>(n_rows));

    for (size_t s = 0; s < use_shards; ++s) {
        const auto& sh = shards[s];
        const int dev = shard_devs[s];
        if (dev < 0 || dev >= SPEC_MAX_DEVS) continue;

        auto& slot = ws->devs[dev];
        const int split_k = choose_split_k(sh.n_vocab_shard, n_rows);
        ensure_stoch_slot(slot, dev, static_cast<size_t>(n_rows) * static_cast<size_t>(split_k), static_cast<size_t>(n_rows));

        cudaStream_t stream = static_cast<cudaStream_t>(sh.cuda_stream);
        if (n_draft > 0 && h_draft_tokens) {
            cudaMemcpyAsync(slot.d_draft_toks, h_draft_tokens, static_cast<size_t>(n_draft) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        }

        dim3 grid1(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(split_k), 1);
        spec_verify_splitk_stochastic_kernel<<<grid1, 256, 0, stream>>>(
            sh.d_logits, sh.n_vocab_shard, sh.vocab_offset, split_k,
            slot.d_draft_toks, n_draft, inv_t, seed,
            static_cast<StochPartial*>(slot.d_stoch_part)
        );
        const unsigned int block2 = (n_rows <= 32) ? 32u : 64u;
        spec_verify_stochastic_merge_kernel<<<1, block2, 0, stream>>>(
            static_cast<const StochPartial*>(slot.d_stoch_part), split_k,
            nullptr, nullptr, n_draft,
            static_cast<StochPartial*>(slot.d_stoch_rows), nullptr
        );
        cudaMemcpyAsync(slot.h_stoch_pin, slot.d_stoch_rows, static_cast<size_t>(n_rows) * sizeof(StochPartial), cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(slot.done_event, stream);
        if (!distinct_devs) {
            cudaEventSynchronize(slot.done_event);
            std::memcpy(
                shard_host_rows.data() + s * static_cast<size_t>(n_rows),
                slot.h_stoch_pin,
                static_cast<size_t>(n_rows) * sizeof(StochPartial));
        }
    }

    if (distinct_devs) {
        for (size_t s = 0; s < use_shards; ++s) {
            const int dev = shard_devs[s];
            if (dev < 0) continue;
            cudaSetDevice(dev);
            cudaEventSynchronize(ws->devs[dev].done_event);
            std::memcpy(
                shard_host_rows.data() + s * static_cast<size_t>(n_rows),
                ws->devs[dev].h_stoch_pin,
                static_cast<size_t>(n_rows) * sizeof(StochPartial));
        }
    }

    int32_t n_acc = 0;
    bool rejected = false;
    int32_t bonus_tok = 0;
    for (int32_t r = 0; r < n_rows; ++r) {
        StochPartial merged{ -1e30f, 0.0f, -1e30f, -1e30f, 0, 0 };
        for (size_t s = 0; s < use_shards; ++s) {
            if (shard_devs[s] < 0) continue;
            const StochPartial& o = shard_host_rows[s * static_cast<size_t>(n_rows) + static_cast<size_t>(r)];
            if (o.max_z > -1e29f) {
                if (merged.max_z <= -1e29f) {
                    merged.max_z   = o.max_z;
                    merged.sum_exp = o.sum_exp;
                } else {
                    const float nm = std::max(merged.max_z, o.max_z);
                    merged.sum_exp = merged.sum_exp * std::exp(merged.max_z - nm) + o.sum_exp * std::exp(o.max_z - nm);
                    merged.max_z   = nm;
                }
            }
            if (o.gumbel_score > merged.gumbel_score || (o.gumbel_score == merged.gumbel_score && o.gumbel_tok < merged.gumbel_tok)) {
                merged.gumbel_score = o.gumbel_score;
                merged.gumbel_tok   = o.gumbel_tok;
            }
            merged.q_z = std::max(merged.q_z, o.q_z);
        }
        if (r < n_draft && !rejected) {
            const float p_tgt = (merged.q_z > -1e29f && merged.sum_exp > 0.0f)
                ? (std::exp(merged.q_z - merged.max_z) / merged.sum_exp)
                : 0.0f;
            const float q_p = h_draft_probs ? std::max(1e-6f, h_draft_probs[r]) : 1e-6f;
            if (p_tgt >= q_p || h_u_rand[r] * q_p <= p_tgt) {
                n_acc++;
            } else {
                rejected = true;
                bonus_tok = merged.gumbel_tok;
                break;
            }
        } else if (r == n_draft && !rejected) {
            bonus_tok = merged.gumbel_tok;
        }
    }

    cudaSetDevice(prev_dev);
    out.n_accepted       = n_acc;
    out.bonus_token      = bonus_tok;
    out.bonus_prob       = 1.0f;
    out.first_reject_pos = n_acc;
    return out;
}

} // namespace kernels
} // namespace diffusion
#endif

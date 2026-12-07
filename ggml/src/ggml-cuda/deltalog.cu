#include "deltalog.cuh"
#include "cuda_tuning.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

namespace {

struct DeltaLogBuf {
    void * dev_ptr  = nullptr;
    void * host_ptr = nullptr; // non-null iff allocated with cudaHostAllocMapped
    size_t bytes    = 0;

    bool is_host_mapped() const { return host_ptr != nullptr; }

    bool alloc_vram(size_t n_bytes) {
        free_mem();
        if (n_bytes == 0) return true;
        if (cudaMalloc(&dev_ptr, n_bytes) != cudaSuccess) {
            dev_ptr = nullptr;
            return false;
        }
        cudaMemset(dev_ptr, 0, n_bytes);
        bytes = n_bytes;
        return true;
    }

    bool alloc_host_mapped(size_t n_bytes) {
        free_mem();
        if (n_bytes == 0) return true;
        if (cudaHostAlloc(&host_ptr, n_bytes, cudaHostAllocMapped) != cudaSuccess) {
            host_ptr = nullptr;
            return false;
        }
        if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) != cudaSuccess) {
            cudaFreeHost(host_ptr);
            host_ptr = nullptr;
            dev_ptr  = nullptr;
            return false;
        }
        memset(host_ptr, 0, n_bytes);
        bytes = n_bytes;
        return true;
    }

    bool alloc_auto(size_t n_bytes, bool prefer_host) {
        if (!prefer_host && alloc_vram(n_bytes)) return true;
        return alloc_host_mapped(n_bytes);
    }

    void free_mem() {
        if (host_ptr) {
            cudaFreeHost(host_ptr);
        } else if (dev_ptr) {
            cudaFree(dev_ptr);
        }
        dev_ptr  = nullptr;
        host_ptr = nullptr;
        bytes    = 0;
    }
};

__global__ void deltalog_zero_bytes_kernel(uint8_t * __restrict__ ptr, size_t n_bytes) {
    const size_t idx    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_bytes; i += stride) {
        ptr[i] = 0;
    }
}

static void deltalog_zero_async(void * dev_ptr, size_t n_bytes, cudaStream_t stream) {
    if (!dev_ptr || n_bytes == 0) return;
    const uint32_t threads = 256;
    const uint32_t blocks  = (uint32_t) std::min<size_t>((n_bytes + threads - 1) / threads, 1024);
    deltalog_zero_bytes_kernel<<<blocks, threads, 0, stream>>>(static_cast<uint8_t *>(dev_ptr), n_bytes);
}

struct ReplayBlockPlan {
    int32_t start_chk;    // -1 = S_prompt, >=0 = S_pool slot
    int32_t from_pos;     // replay start token pos (inclusive)
    int32_t to_pos;       // replay end token pos (exclusive)
    int32_t cache_slot;   // >=0: also cache materialized state into this S_pool slot
};

// Device-resident descriptor table entry so ONE kernel launch per GPU handles ALL recurrent layers!
struct DeltaLogLayerDevDesc {
    float         * s_base;
    float         * r_base;
    float         * d_s_prompt;
    float         * d_r_prompt;
    half          * d_s_pool;
    block_q8_0_dl * d_log_k;
    block_q8_0_dl * d_log_delta;
    half          * d_log_g;
    block_q8_0_dl * d_log_conv;
    uint8_t       * d_log_valid;
    int32_t         S_v;
    int32_t         H_v;
    int32_t         H_k;
    int32_t         d_conv_m1;
    int32_t         conv_dim;
    int32_t         is_kda;
    int32_t         ple_kern;
};

struct DeltaLogDevChkState {
    int32_t  n_chk;
    uint64_t lru_clock;
    int32_t  chk_pos[16];
    uint64_t chk_lru[16];
    uint8_t  chk_dirty[16];
};

// Pinned host + device control block per GPU (256 bytes total -> 1 async H2D memcpy per GPU per pass!)
struct DeltaLogDevCtrl {
    ggml_cuda_deltalog_pass_dev pass;
    ReplayBlockPlan             plans[GGML_CUDA_DELTALOG_MAX_BLOCKS];
};

struct DeltaLogLayerState {
    ggml_cuda_deltalog_layer_desc desc{};
    int32_t max_tokens = 0;
    int32_t n_chk      = 0;

    DeltaLogBuf buf_s_prompt;
    DeltaLogBuf buf_r_prompt;
    DeltaLogBuf buf_s_pool;
    DeltaLogBuf buf_log_k;
    DeltaLogBuf buf_log_delta;
    DeltaLogBuf buf_delta_scratch;
    DeltaLogBuf buf_log_g;
    DeltaLogBuf buf_log_conv;
    DeltaLogBuf buf_log_valid;

    float         * d_s_prompt      = nullptr;
    float         * d_r_prompt      = nullptr;
    half          * d_s_pool        = nullptr;
    block_q8_0_dl * d_log_k         = nullptr;
    block_q8_0_dl * d_log_delta     = nullptr;
    float         * d_delta_scratch = nullptr;
    half          * d_log_g         = nullptr;
    block_q8_0_dl * d_log_conv      = nullptr;
    uint8_t       * d_log_valid     = nullptr;

    void free_gpu() {
        if (desc.device_id < 0) return;
        ggml_cuda_set_device(desc.device_id);
        buf_s_prompt.free_mem();
        buf_r_prompt.free_mem();
        buf_s_pool.free_mem();
        buf_log_k.free_mem();
        buf_log_delta.free_mem();
        buf_delta_scratch.free_mem();
        buf_log_g.free_mem();
        buf_log_conv.free_mem();
        buf_log_valid.free_mem();
        d_s_prompt      = nullptr;
        d_r_prompt      = nullptr;
        d_s_pool        = nullptr;
        d_log_k         = nullptr;
        d_log_delta     = nullptr;
        d_delta_scratch = nullptr;
        d_log_g         = nullptr;
        d_log_conv      = nullptr;
        d_log_valid     = nullptr;
    }
};

struct DeltaLogDeviceGroup {
    int32_t device_id    = -1;
    int32_t n_layers     = 0;
    int32_t max_S_v      = 0;
    int32_t max_H_v      = 0;
    int32_t max_conv_dim = 0;
    int32_t is_kda       = 0;

    DeltaLogDevCtrl              * h_ctrl_pinned = nullptr;
    ggml_cuda_host_alloc_handle    h_ctrl_handle{};
    DeltaLogDevCtrl              * d_ctrl        = nullptr;
    DeltaLogDevChkState          * d_chk_state   = nullptr;
    DeltaLogLayerDevDesc         * d_layer_descs = nullptr;

    void free_gpu() {
        if (h_ctrl_handle.ptr) {
            ggml_cuda_host_free_async_or_pinned(device_id, nullptr, h_ctrl_handle);
            h_ctrl_handle = {};
            h_ctrl_pinned = nullptr;
        } else if (h_ctrl_pinned) {
            cudaFreeHost(h_ctrl_pinned);
            h_ctrl_pinned = nullptr;
        }
        if (device_id >= 0) {
            ggml_cuda_set_device(device_id);
            if (d_ctrl)        { cudaFree(d_ctrl);        d_ctrl = nullptr; }
            if (d_chk_state)   { cudaFree(d_chk_state);   d_chk_state = nullptr; }
            if (d_layer_descs) { cudaFree(d_layer_descs); d_layer_descs = nullptr; }
        }
        device_id = -1;
        n_layers = 0;
    }
};

struct DeltaLogGlobal {
    std::mutex mutex;
    std::vector<DeltaLogLayerState> layers;
    DeltaLogDeviceGroup dev_groups[GGML_CUDA_MAX_DEVICES];
    bool configured   = false;
    bool pass_active  = false;
    int32_t max_tokens = 0;
    int32_t n_chk      = 0;
    int32_t cur_n_blocks  = 0;
    int32_t cur_block_len = 0;

    std::vector<int32_t>  chk_pos;
    std::vector<uint8_t>  chk_dirty;
    std::vector<uint64_t> chk_lru;
    uint64_t              lru_clock = 0;
};

static DeltaLogGlobal & dl_global() {
    static DeltaLogGlobal g;
    return g;
}

// ONE single batched kernel launch per GPU materializes S_in[0..n_blocks-1] for ALL recurrent layers!
template <int S_v, bool KDA>
__global__ void deltalog_replay_batched_kernel(
        const DeltaLogLayerDevDesc * __restrict__ layers,
        int32_t                                   n_layers,
        const DeltaLogDevCtrl      * __restrict__ ctrl) {
    // grid: (max_H_v, n_blocks, n_layers * (S_v / 4)), block: (32, 4, 1)
    const int32_t col_blocks = S_v / 4;
    const int32_t layer_idx  = blockIdx.z / col_blocks;
    const int32_t col_blk_z  = blockIdx.z % col_blocks;
    if (layer_idx >= n_layers) return;

    const DeltaLogLayerDevDesc L = layers[layer_idx];
    if (L.S_v <= 0) return;
    const uint32_t h_idx   = blockIdx.x;
    const uint32_t seq_idx = blockIdx.y;
    if (h_idx >= (uint32_t) L.H_v) return;

    const int lane = threadIdx.x;
    const int col  = col_blk_z * blockDim.y + threadIdx.y;
    if (col >= S_v) return;

    const ReplayBlockPlan plan = ctrl->plans[seq_idx];
    const int64_t head_stride  = (int64_t) S_v * S_v;
    const int64_t state_stride = (int64_t) L.H_v * head_stride;

    constexpr int warp_size = 32;
    constexpr int rows_per_lane = S_v / warp_size;
    float s_shard[rows_per_lane];

    if (plan.start_chk < 0) {
        const float * src = L.d_s_prompt + (int64_t) h_idx * head_stride + col * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) s_shard[r] = src[r * warp_size + lane];
    } else {
        const half * src = L.d_s_pool + (int64_t) plan.start_chk * state_stride + (int64_t) h_idx * head_stride + col * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) s_shard[r] = __half2float(src[r * warp_size + lane]);
    }

    const uint32_t h_k_idx = (L.H_k > 0) ? (h_idx % (uint32_t) L.H_k) : 0;
    const int32_t  n_blk_per_head = S_v / 32;
    const int32_t  col_blk = col >> 5;
    const int32_t  col_in  = col & 31;

    const int32_t to_pos_safe = min(plan.to_pos, ctrl->pass.max_tokens);
    for (int32_t p = plan.from_pos; p < to_pos_safe; ++p) {
        if (!L.d_log_valid[p]) continue;

        const block_q8_0_dl & d_blk = L.d_log_delta[((int64_t) p * L.H_v + h_idx) * n_blk_per_head + col_blk];
        const float delta_col = __half2float(d_blk.d) * (float) d_blk.qs[col_in];
        const block_q8_0_dl * k_head = L.d_log_k + ((int64_t) p * L.H_k + h_k_idx) * n_blk_per_head;

        if constexpr (!KDA) {
            const float g_val = __half2float(L.d_log_g[(int64_t) p * L.H_v + h_idx]);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const float k_val = __half2float(k_head[r].d) * (float) k_head[r].qs[lane];
                s_shard[r] = g_val * s_shard[r] + k_val * delta_col;
            }
        } else {
            const half * g_head = L.d_log_g + ((int64_t) p * L.H_v + h_idx) * S_v;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                const float g_val = __half2float(g_head[i]);
                const float k_val = __half2float(k_head[r].d) * (float) k_head[r].qs[lane];
                s_shard[r] = g_val * s_shard[r] + k_val * delta_col;
            }
        }
    }

    float * dst = L.s_base + (int64_t) seq_idx * state_stride + (int64_t) h_idx * head_stride + col * S_v;
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) dst[r * warp_size + lane] = s_shard[r];

    if (plan.cache_slot >= 0) {
        half * dst_chk = L.d_s_pool + (int64_t) plan.cache_slot * state_stride + (int64_t) h_idx * head_stride + col * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) dst_chk[r * warp_size + lane] = __float2half(s_shard[r]);
    }
}

// ONE single batched kernel launch per GPU gathers conv_in[0..n_blocks-1] for ALL recurrent layers!
__global__ void deltalog_gather_conv_batched_kernel(
        const DeltaLogLayerDevDesc * __restrict__ layers,
        int32_t                                   n_layers,
        const DeltaLogDevCtrl      * __restrict__ ctrl) {
    // grid: (n_blocks, ceil(max_conv_dim / 256), n_layers), block: (256)
    const int32_t layer_idx = blockIdx.z;
    if (layer_idx >= n_layers) return;

    const DeltaLogLayerDevDesc L = layers[layer_idx];
    const int32_t seq_idx = blockIdx.x;
    const int32_t c       = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= L.conv_dim) return;

    const int32_t p_start = ctrl->pass.block_starts[seq_idx];
    const int32_t n_blk_c = (L.conv_dim + 31) / 32;
    const int32_t c_blk   = c >> 5;
    const int32_t c_in    = c & 31;

    float * dst_row = L.r_base + (int64_t) seq_idx * L.d_conv_m1 * L.conv_dim + (int64_t) c * L.d_conv_m1;

    for (int32_t d = 0; d < L.d_conv_m1; ++d) {
        const int32_t q = p_start - L.d_conv_m1 + d;
        float val = 0.0f;
        if (q < 0) {
            val = L.d_r_prompt[(int64_t) c * L.d_conv_m1 + (L.d_conv_m1 + q)];
        } else if (q < ctrl->pass.max_tokens && L.d_log_valid[q]) {
            const block_q8_0_dl & blk = L.d_log_conv[(int64_t) q * n_blk_c + c_blk];
            val = __half2float(blk.d) * (float) blk.qs[c_in];
        }
        dst_row[d] = val;
    }
}

__global__ void deltalog_quantize_delta_kernel(
        const float                       * __restrict__ d_delta_scratch,
        block_q8_0_dl                     * __restrict__ d_log_delta,
        uint8_t                           * __restrict__ d_log_valid,
        const ggml_cuda_deltalog_pass_dev * __restrict__ d_pass,
        int32_t                                          H_v,
        int32_t                                          S_v) {
    const int32_t h_idx   = blockIdx.x;
    const int32_t seq_idx = blockIdx.y;
    const int32_t t       = blockIdx.z;
    const int32_t tid     = threadIdx.x;
    const int32_t lane    = tid & 31;
    const int32_t warp    = tid >> 5;

    const int32_t p = d_pass->block_starts[seq_idx] + t;
    if (p < 0 || p >= d_pass->max_tokens) return;

    const int32_t block_len = d_pass->block_len;
    const float val = d_delta_scratch[(((int64_t) seq_idx * block_len + t) * H_v + h_idx) * S_v + tid];

    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    const float d     = amax / 127.0f;
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;

    const int32_t n_blk = S_v / 32;
    block_q8_0_dl * blk = &d_log_delta[((int64_t) p * H_v + h_idx) * n_blk + warp];
    if (lane == 0) blk->d = __float2half(d);
    blk->qs[lane] = (int8_t) __float2int_rn(val * inv_d);

    if (h_idx == 0 && tid == 0) d_log_valid[p] = 1;
}

__global__ void deltalog_save_conv_q8_0_kernel(
        const float                       * __restrict__ conv_input,
        int64_t                                          nb1_floats,
        int64_t                                          nb2_floats,
        block_q8_0_dl                     * __restrict__ d_log_conv,
        const ggml_cuda_deltalog_pass_dev * __restrict__ d_pass,
        int32_t                                          d_conv_m1,
        int32_t                                          conv_dim) {
    const int32_t seq_idx = blockIdx.x;
    const int32_t t       = blockIdx.y;
    const int32_t c_blk   = blockIdx.z;
    const int32_t lane    = threadIdx.x;

    const int32_t p = d_pass->block_starts[seq_idx] + t;
    if (p < 0 || p >= d_pass->max_tokens) return;

    const int32_t c = c_blk * 32 + lane;
    float val = 0.0f;
    if (c < conv_dim) {
        val = conv_input[seq_idx * nb2_floats + (int64_t) c * nb1_floats + (d_conv_m1 + t)];
    }

    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    const float d     = amax / 127.0f;
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;

    const int32_t n_blk_c = (conv_dim + 31) / 32;
    block_q8_0_dl * blk = &d_log_conv[(int64_t) p * n_blk_c + c_blk];
    if (lane == 0) blk->d = __float2half(d);
    blk->qs[lane] = (int8_t) __float2int_rn(val * inv_d);
}

__global__ void deltalog_save_ple_q8_0_kernel(
        const float                       * __restrict__ ple_im2col,
        int64_t                                          nb1_floats,
        int64_t                                          nb2_floats,
        int64_t                                          nb3_floats,
        block_q8_0_dl                     * __restrict__ d_log_conv,
        uint8_t                           * __restrict__ d_log_valid,
        const ggml_cuda_deltalog_pass_dev * __restrict__ d_pass,
        int32_t                                          ple_kern,
        int32_t                                          conv_dim) {
    const int32_t seq_idx = blockIdx.x;
    const int32_t t       = blockIdx.y;
    const int32_t c_blk   = blockIdx.z;
    const int32_t lane    = threadIdx.x;

    const int32_t p = d_pass->block_starts[seq_idx] + t;
    if (p < 0 || p >= d_pass->max_tokens) return;

    const int32_t c = c_blk * 32 + lane;
    float val = 0.0f;
    if (c < conv_dim) {
        val = ple_im2col[(int64_t) seq_idx * nb3_floats + (int64_t) c * nb2_floats + (int64_t) t * nb1_floats + (ple_kern - 1)];
    }

    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    const float d     = amax / 127.0f;
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;

    const int32_t n_blk_c = (conv_dim + 31) / 32;
    block_q8_0_dl * blk = &d_log_conv[(int64_t) p * n_blk_c + c_blk];
    if (lane == 0) blk->d = __float2half(d);
    blk->qs[lane] = (int8_t) __float2int_rn(val * inv_d);
    if (c_blk == 0 && lane == 0) d_log_valid[p] = 1;
}

template <int SV>
static void launch_batched_replay_sv(const DeltaLogDeviceGroup & grp, int32_t n_blocks, cudaStream_t stream) {
    const int num_warps = 4;
    const int col_blocks = SV / num_warps;
    dim3 grid((uint32_t) grp.max_H_v, (uint32_t) n_blocks, (uint32_t) (grp.n_layers * col_blocks));
    dim3 block(32, num_warps, 1);
    if (grp.is_kda) {
        deltalog_replay_batched_kernel<SV, true><<<grid, block, 0, stream>>>(grp.d_layer_descs, grp.n_layers, grp.d_ctrl);
    } else {
        deltalog_replay_batched_kernel<SV, false><<<grid, block, 0, stream>>>(grp.d_layer_descs, grp.n_layers, grp.d_ctrl);
    }
}

} // namespace

void ggml_cuda_deltalog_clear() {
    auto & g = dl_global();
    std::lock_guard<std::mutex> lk(g.mutex);
    for (auto & st : g.layers) st.free_gpu();
    g.layers.clear();
    for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) g.dev_groups[dev].free_gpu();
    g.configured    = false;
    g.pass_active   = false;
    g.max_tokens    = 0;
    g.n_chk         = 0;
    g.cur_n_blocks  = 0;
    g.cur_block_len = 0;
    g.chk_pos.clear();
    g.chk_dirty.clear();
    g.chk_lru.clear();
}

bool ggml_cuda_deltalog_configure(
        const ggml_cuda_deltalog_layer_desc * layers,
        int32_t                               n_layers,
        int32_t                               max_tokens,
        int32_t                               n_checkpoints) {
    ggml_cuda_deltalog_clear();
    if (!layers || n_layers <= 0 || max_tokens <= 0) return false;

    auto & g = dl_global();
    std::lock_guard<std::mutex> lk(g.mutex);

    n_checkpoints = std::max<int32_t>(0, std::min<int32_t>(n_checkpoints, 12));

    int max_dev = 0;
    for (int i = 0; i < n_layers; ++i) max_dev = std::max(max_dev, layers[i].device_id);
    if (max_dev >= GGML_CUDA_MAX_DEVICES) return false;

    std::vector<size_t> bytes_scratch_dev(max_dev + 1, 0);
    std::vector<size_t> bytes_prompt_dev(max_dev + 1, 0);
    std::vector<size_t> bytes_per_chk_dev(max_dev + 1, 0);
    std::vector<size_t> bytes_per_tok_dev(max_dev + 1, 0);

    for (int i = 0; i < n_layers; ++i) {
        const auto & d = layers[i];
        if (d.device_id < 0) return false;
        if (d.ple_kern > 0) {
            if (d.conv_dim <= 0 || d.d_conv_m1 <= 0 || !d.r_base || !d.conv_w) return false;
        } else {
            if (d.S_v <= 0 || (d.S_v % 32) != 0) return false;
        }
        const size_t s_elems = d.S_v > 0 ? (size_t) d.S_v * d.S_v * d.H_v : 0;
        const size_t r_elems = (size_t) d.d_conv_m1 * d.conv_dim;
        const size_t n_blk_s = d.S_v > 0 ? (size_t) d.S_v / 32 : 0;
        const size_t n_blk_c = ((size_t) d.conv_dim + 31) / 32;

        bytes_scratch_dev[d.device_id] += (d.S_v > 0 ? (size_t) GGML_CUDA_DELTALOG_MAX_BLOCKS * 8 * d.H_v * d.S_v * sizeof(float) : 0) + 4096;
        bytes_prompt_dev[d.device_id]  += s_elems * sizeof(float) + r_elems * sizeof(float);
        if (d.S_v > 0) {
            bytes_per_chk_dev[d.device_id] += s_elems * sizeof(half);
        }
        bytes_per_tok_dev[d.device_id] += ((d.S_v > 0 ? ((size_t) d.H_k * n_blk_s + (size_t) d.H_v * n_blk_s) : 0) + n_blk_c) * sizeof(block_q8_0_dl)
                                        + (d.S_v > 0 ? (size_t) d.H_v * (d.is_kda ? d.S_v : 1) * sizeof(half) : 0) + 1;
    }

    // Per-GPU tier selection: VRAM -> hybrid (VRAM prompt + pinned-host pool/logs) -> full pinned-host (0 MiB VRAM).
    std::vector<bool> dev_active(max_dev + 1, false);
    std::vector<bool> host_pool(max_dev + 1, false);
    std::vector<bool> host_logs(max_dev + 1, false);
    std::vector<bool> host_prompt(max_dev + 1, false);
    std::vector<bool> host_scratch(max_dev + 1, false);

    for (int dev = 0; dev <= max_dev; ++dev) {
        if (bytes_prompt_dev[dev] + bytes_scratch_dev[dev] == 0) continue;
        dev_active[dev] = true;
        ggml_cuda_set_device(dev);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) continue;

        const float  frac   = std::clamp(ggml_cuda_get_tuning_config().deltalog_vram_fraction, 0.25f, 0.85f);
        const size_t budget = (size_t) ((double) free_b * (double) frac);
        const size_t fixed_ps = bytes_scratch_dev[dev] + bytes_prompt_dev[dev];
        const size_t pool_sz  = (size_t) n_checkpoints * bytes_per_chk_dev[dev];
        const size_t logs_sz  = (size_t) max_tokens * bytes_per_tok_dev[dev];

        if (fixed_ps + pool_sz + logs_sz <= budget) {
            // Tier 1: All buffers in VRAM
        } else if (fixed_ps + logs_sz <= budget) {
            // Tier 2a: Keep scratch, prompt anchor, and logs in VRAM; spill LRU pool to pinned host
            host_pool[dev] = true;
        } else if (fixed_ps <= budget) {
            // Tier 2b: Keep scratch and prompt anchor in VRAM; spill pool and logs to pinned host
            host_pool[dev] = true;
            host_logs[dev] = true;
        } else {
            // Tier 2c: Tight VRAM (< prompt + scratch): spill prompt, pool, and logs to pinned zero-copy host
            host_pool[dev]    = true;
            host_logs[dev]    = true;
            host_prompt[dev]  = true;
            host_scratch[dev] = (bytes_scratch_dev[dev] > budget);
        }
    }

    g.layers.resize(n_layers);
    bool ok = true;
    std::vector<size_t> actual_vram_dev(max_dev + 1, 0);
    std::vector<size_t> actual_host_dev(max_dev + 1, 0);

    for (int i = 0; i < n_layers; ++i) {
        auto & st = g.layers[i];
        st.desc       = layers[i];
        st.max_tokens = max_tokens;
        st.n_chk      = n_checkpoints;

        const auto & d = st.desc;
        ggml_cuda_set_device(d.device_id);
        const size_t s_elems = d.S_v > 0 ? (size_t) d.S_v * d.S_v * d.H_v : 0;
        const size_t r_elems = (size_t) d.d_conv_m1 * d.conv_dim;
        const size_t n_blk_s = d.S_v > 0 ? (size_t) d.S_v / 32 : 0;
        const size_t n_blk_c = ((size_t) d.conv_dim + 31) / 32;

        auto alloc_b = [&](DeltaLogBuf & buf, auto ** ptr, size_t bytes, bool pref_host) -> bool {
            if (bytes == 0) {
                *ptr = nullptr;
                return true;
            }
            if (!buf.alloc_auto(bytes, pref_host)) {
                *ptr = nullptr;
                return false;
            }
            using elem_ptr_t = typename std::remove_reference<decltype(*ptr)>::type;
            *ptr = static_cast<elem_ptr_t>(buf.dev_ptr);
            if (buf.is_host_mapped()) {
                actual_host_dev[d.device_id] += bytes;
            } else {
                actual_vram_dev[d.device_id] += bytes;
            }
            return true;
        };

        if (d.S_v > 0) {
            ok = ok
                && alloc_b(st.buf_s_prompt,      &st.d_s_prompt,      s_elems * sizeof(float),                                      host_prompt[d.device_id])
                && alloc_b(st.buf_s_pool,        &st.d_s_pool,        (size_t) n_checkpoints * s_elems * sizeof(half),              host_pool[d.device_id])
                && alloc_b(st.buf_log_k,         &st.d_log_k,         (size_t) max_tokens * d.H_k * n_blk_s * sizeof(block_q8_0_dl), host_logs[d.device_id])
                && alloc_b(st.buf_log_delta,     &st.d_log_delta,     (size_t) max_tokens * d.H_v * n_blk_s * sizeof(block_q8_0_dl), host_logs[d.device_id])
                && alloc_b(st.buf_delta_scratch, &st.d_delta_scratch, (size_t) GGML_CUDA_DELTALOG_MAX_BLOCKS * 8 * d.H_v * d.S_v * sizeof(float), host_scratch[d.device_id])
                && alloc_b(st.buf_log_g,         &st.d_log_g,         (size_t) max_tokens * d.H_v * (d.is_kda ? d.S_v : 1) * sizeof(half), host_logs[d.device_id]);
        }
        ok = ok
            && alloc_b(st.buf_r_prompt, &st.d_r_prompt, r_elems * sizeof(float),                              host_prompt[d.device_id])
            && alloc_b(st.buf_log_conv, &st.d_log_conv, (size_t) max_tokens * n_blk_c * sizeof(block_q8_0_dl), host_logs[d.device_id])
            && alloc_b(st.buf_log_valid,&st.d_log_valid,(size_t) max_tokens * sizeof(uint8_t),                 host_logs[d.device_id]);
        if (!ok) break;
    }

    if (ok) {
        for (int dev = 0; dev <= max_dev; ++dev) {
            if (!dev_active[dev]) continue;
            const char * mode = (actual_host_dev[dev] == 0) ? "vram"
                              : (actual_vram_dev[dev] > 0)  ? "hybrid-host"
                                                            : "pinned-host";
            std::fprintf(stderr,
                "[DeltaLog] CUDA%d: mode=%s max_tokens=%d chk=%d (vram=%.1f MiB, pinned=%.1f MiB)\n",
                dev, mode, max_tokens, n_checkpoints,
                actual_vram_dev[dev] / (1024.0 * 1024.0),
                actual_host_dev[dev] / (1024.0 * 1024.0));
        }
    }

    // Build per-device batched descriptor tables + pinned host/device control blocks
    if (ok) {
        for (int dev = 0; dev <= max_dev; ++dev) {
            std::vector<DeltaLogLayerDevDesc> host_descs;
            auto & grp = g.dev_groups[dev];
            for (const auto & st : g.layers) {
                if (st.desc.device_id != dev) continue;
                DeltaLogLayerDevDesc dd{};
                dd.s_base      = (float *) st.desc.s_base;
                dd.r_base      = (float *) st.desc.r_base;
                dd.d_s_prompt  = st.d_s_prompt;
                dd.d_r_prompt  = st.d_r_prompt;
                dd.d_s_pool    = st.d_s_pool;
                dd.d_log_k     = st.d_log_k;
                dd.d_log_delta = st.d_log_delta;
                dd.d_log_g     = st.d_log_g;
                dd.d_log_conv  = st.d_log_conv;
                dd.d_log_valid = st.d_log_valid;
                dd.S_v         = st.desc.S_v;
                dd.H_v         = st.desc.H_v;
                dd.H_k         = st.desc.H_k;
                dd.d_conv_m1   = st.desc.d_conv_m1;
                dd.conv_dim    = st.desc.conv_dim;
                dd.is_kda      = st.desc.is_kda;
                dd.ple_kern    = st.desc.ple_kern;
                host_descs.push_back(dd);

                if (dd.S_v > 0) {
                    grp.max_S_v = std::max(grp.max_S_v, dd.S_v);
                    grp.max_H_v = std::max(grp.max_H_v, dd.H_v);
                    grp.is_kda  = dd.is_kda;
                }
                grp.max_conv_dim = std::max(grp.max_conv_dim, dd.conv_dim);
            }
            if (host_descs.empty()) continue;

            ggml_cuda_set_device(dev);
            grp.device_id = dev;
            grp.n_layers  = (int32_t) host_descs.size();
            if (ggml_cuda_host_alloc_async_or_pinned(dev, sizeof(DeltaLogDevCtrl), nullptr, &grp.h_ctrl_handle) != cudaSuccess ||
                cudaMalloc((void **) &grp.d_ctrl, sizeof(DeltaLogDevCtrl)) != cudaSuccess ||
                cudaMalloc((void **) &grp.d_chk_state, sizeof(DeltaLogDevChkState)) != cudaSuccess ||
                cudaMalloc((void **) &grp.d_layer_descs, host_descs.size() * sizeof(DeltaLogLayerDevDesc)) != cudaSuccess) {
                ok = false;
                break;
            }
            grp.h_ctrl_pinned = static_cast<DeltaLogDevCtrl *>(grp.h_ctrl_handle.ptr);
            if (grp.h_ctrl_handle.from_pool) {
                cudaStreamSynchronize(nullptr);
            }
            memset(grp.h_ctrl_pinned, 0, sizeof(DeltaLogDevCtrl));
            cudaMemset(grp.d_ctrl, 0, sizeof(DeltaLogDevCtrl));
            cudaMemset(grp.d_chk_state, 0, sizeof(DeltaLogDevChkState));
            cudaMemcpy(grp.d_layer_descs, host_descs.data(), host_descs.size() * sizeof(DeltaLogLayerDevDesc), cudaMemcpyHostToDevice);
        }
    }

    if (!ok) {
        for (auto & st : g.layers) st.free_gpu();
        g.layers.clear();
        for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) g.dev_groups[dev].free_gpu();
        return false;
    }

    g.configured = true;
    g.pass_active = false;
    g.max_tokens = max_tokens;
    g.n_chk      = n_checkpoints;
    g.chk_pos.assign(n_checkpoints, -1);
    g.chk_dirty.assign(n_checkpoints, 1);
    g.chk_lru.assign(n_checkpoints, 0);
    g.lru_clock = 1;
    return true;
}

void ggml_cuda_deltalog_capture_prompt(void * const * streams_by_dev, int32_t n_devs) {
    auto & g = dl_global();
    std::lock_guard<std::mutex> lk(g.mutex);
    if (!g.configured) return;

    for (auto & st : g.layers) {
        const auto & d = st.desc;
        ggml_cuda_set_device(d.device_id);
        cudaStream_t stream = (streams_by_dev && d.device_id < n_devs)
                              ? (cudaStream_t) streams_by_dev[d.device_id]
                              : nullptr;
        const size_t r_bytes = (size_t) d.d_conv_m1 * d.conv_dim * sizeof(float);
        if (d.S_v > 0) {
            const size_t s_bytes = (size_t) d.S_v * d.S_v * d.H_v * sizeof(float);
            cudaMemcpyAsync(st.d_s_prompt, d.s_base, s_bytes, cudaMemcpyDefault, stream);
        }
        cudaMemcpyAsync(st.d_r_prompt, d.r_base, r_bytes, cudaMemcpyDefault, stream);
        deltalog_zero_async(st.d_log_valid, (size_t) st.max_tokens * sizeof(uint8_t), stream);
    }

    std::fill(g.chk_pos.begin(), g.chk_pos.end(), -1);
    std::fill(g.chk_dirty.begin(), g.chk_dirty.end(), 1);
    std::fill(g.chk_lru.begin(), g.chk_lru.end(), 0);
    g.lru_clock = 1;
    g.pass_active = false;
}

void ggml_cuda_deltalog_prepare_blocks(
        const int32_t * block_starts,
        int32_t         n_blocks,
        int32_t         block_len,
        void * const  * streams_by_dev,
        int32_t         n_devs) {
    auto & g = dl_global();
    std::lock_guard<std::mutex> lk(g.mutex);
    if (!g.configured || !block_starts || n_blocks <= 0 || n_blocks > GGML_CUDA_DELTALOG_MAX_BLOCKS) {
        g.pass_active = false;
        return;
    }

    DeltaLogDevCtrl ctrl_tmp{};
    ctrl_tmp.pass.n_blocks   = n_blocks;
    ctrl_tmp.pass.block_len  = block_len;
    ctrl_tmp.pass.max_tokens = g.max_tokens;

    std::vector<bool> pinned_chk(g.n_chk, false);

    for (int j = 0; j < n_blocks; ++j) {
        const int32_t p_start = block_starts[j];
        ctrl_tmp.pass.block_starts[j] = p_start;

        int32_t best_c   = -1;
        int32_t best_pos = 0;
        for (int c = 0; c < g.n_chk; ++c) {
            if (!g.chk_dirty[c] && g.chk_pos[c] >= 0 && g.chk_pos[c] <= p_start && g.chk_pos[c] >= best_pos) {
                best_pos = g.chk_pos[c];
                best_c   = c;
            }
        }
        if (best_c >= 0) {
            pinned_chk[best_c] = true;
            g.chk_lru[best_c] = ++g.lru_clock;
        }
        ctrl_tmp.plans[j].start_chk  = best_c;
        ctrl_tmp.plans[j].from_pos   = best_pos;
        ctrl_tmp.plans[j].to_pos     = p_start;
        ctrl_tmp.plans[j].cache_slot = -1;
        // Cache replayed state so subsequent passes start near p_start with minimal replay
        // (n_blocks == 1 is sequential speculative verify: cache every >=2 tokens for near-0 replay).
        const int32_t cache_thresh = (n_blocks == 1) ? 2 : 8;
        if (p_start - best_pos >= cache_thresh) {
            int32_t cslot = -1;
            for (int c = 0; c < g.n_chk; ++c) {
                if (!pinned_chk[c] && (g.chk_pos[c] < 0 || g.chk_dirty[c])) { cslot = c; break; }
            }
            if (cslot < 0) {
                uint64_t oldest = UINT64_MAX;
                for (int c = 0; c < g.n_chk; ++c) {
                    if (!pinned_chk[c] && g.chk_lru[c] < oldest) { oldest = g.chk_lru[c]; cslot = c; }
                }
            }
            if (cslot >= 0) {
                pinned_chk[cslot]  = true;
                g.chk_pos[cslot]   = p_start;
                g.chk_dirty[cslot] = 0;
                g.chk_lru[cslot]   = ++g.lru_clock;
                ctrl_tmp.plans[j].cache_slot = cslot;
            }
        }
    }

    for (int j = 0; j < n_blocks; ++j) {
        const int32_t end_pos = block_starts[j] + block_len;
        int32_t slot = -1;
        for (int c = 0; c < g.n_chk; ++c) {
            if (!pinned_chk[c] && g.chk_pos[c] == end_pos) { slot = c; break; }
        }
        if (slot < 0) {
            for (int c = 0; c < g.n_chk; ++c) {
                if (!pinned_chk[c] && (g.chk_pos[c] < 0 || g.chk_dirty[c])) { slot = c; break; }
            }
        }
        if (slot < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int c = 0; c < g.n_chk; ++c) {
                if (!pinned_chk[c] && g.chk_lru[c] < oldest) { oldest = g.chk_lru[c]; slot = c; }
            }
        }
        ctrl_tmp.pass.out_chk_slot[j] = slot;
        if (slot >= 0) {
            pinned_chk[slot]  = true;
            g.chk_pos[slot]   = end_pos;
            g.chk_dirty[slot] = 0;
            g.chk_lru[slot]   = ++g.lru_clock;
        }
    }

    // ONE pinned async H2D memcpy + ONE batched replay kernel + ONE batched conv-gather kernel per GPU!
    // Cuts 384 WDDM API calls/pass down to 6!
    for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
        auto & grp = g.dev_groups[dev];
        if (grp.device_id < 0 || grp.n_layers <= 0) continue;

        ggml_cuda_set_device(dev);
        cudaStream_t stream = (streams_by_dev && dev < n_devs)
                              ? (cudaStream_t) streams_by_dev[dev]
                              : nullptr;

        *grp.h_ctrl_pinned = ctrl_tmp;
        cudaMemcpyAsync(grp.d_ctrl, grp.h_ctrl_pinned, sizeof(DeltaLogDevCtrl), cudaMemcpyHostToDevice, stream);

        switch (grp.max_S_v) {
            case 32:  launch_batched_replay_sv<32>(grp, n_blocks, stream);  break;
            case 64:  launch_batched_replay_sv<64>(grp, n_blocks, stream);  break;
            case 128: launch_batched_replay_sv<128>(grp, n_blocks, stream); break;
            default: break;
        }

        dim3 cgrid((uint32_t) n_blocks, (uint32_t) ((grp.max_conv_dim + 255) / 256), (uint32_t) grp.n_layers);
        deltalog_gather_conv_batched_kernel<<<cgrid, 256, 0, stream>>>(grp.d_layer_descs, grp.n_layers, grp.d_ctrl);
    }

    g.cur_n_blocks  = n_blocks;
    g.cur_block_len = block_len;
    g.pass_active   = true;
}

void ggml_cuda_deltalog_set_active(bool active) {
    auto & g = dl_global();
    std::lock_guard<std::mutex> lk(g.mutex);
    g.pass_active = g.configured && active;
}

void ggml_cuda_deltalog_invalidate_from(int32_t canvas_pos) {
    auto & g = dl_global();
    std::lock_guard<std::mutex> lk(g.mutex);
    if (!g.configured) return;
    for (int c = 0; c < g.n_chk; ++c) {
        if (g.chk_pos[c] > canvas_pos) {
            g.chk_dirty[c] = 1;
        }
    }
}

int32_t ggml_cuda_deltalog_max_tokens() {
    auto & g = dl_global();
    std::lock_guard<std::mutex> lk(g.mutex);
    return g.configured ? g.max_tokens : 0;
}

bool ggml_cuda_deltalog_advance_anchor(
        int32_t        advance_tokens,
        void * const * streams_by_dev,
        int32_t        n_devs) {
    auto & g = dl_global();
    std::lock_guard<std::mutex> lk(g.mutex);
    if (!g.configured || advance_tokens <= 0 || advance_tokens >= g.max_tokens) {
        return false;
    }

    int32_t best_c   = -1;
    int32_t best_pos = 0;
    for (int c = 0; c < g.n_chk; ++c) {
        if (!g.chk_dirty[c] && g.chk_pos[c] >= 0 && g.chk_pos[c] <= advance_tokens && g.chk_pos[c] >= best_pos) {
            best_pos = g.chk_pos[c];
            best_c   = c;
        }
    }

    DeltaLogDevCtrl ctrl_tmp{};
    ctrl_tmp.pass.n_blocks        = 1;
    ctrl_tmp.pass.block_len       = 1;
    ctrl_tmp.pass.max_tokens      = g.max_tokens;
    ctrl_tmp.pass.block_starts[0] = advance_tokens;
    ctrl_tmp.pass.out_chk_slot[0] = -1;
    ctrl_tmp.plans[0].start_chk   = best_c;
    ctrl_tmp.plans[0].from_pos    = best_pos;
    ctrl_tmp.plans[0].to_pos      = advance_tokens;
    ctrl_tmp.plans[0].cache_slot  = -1;

    for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
        auto & grp = g.dev_groups[dev];
        if (grp.device_id < 0 || grp.n_layers <= 0) continue;

        ggml_cuda_set_device(dev);
        cudaStream_t stream = (streams_by_dev && dev < n_devs)
                              ? (cudaStream_t) streams_by_dev[dev]
                              : nullptr;

        *grp.h_ctrl_pinned = ctrl_tmp;
        cudaMemcpyAsync(grp.d_ctrl, grp.h_ctrl_pinned, sizeof(DeltaLogDevCtrl), cudaMemcpyHostToDevice, stream);

        switch (grp.max_S_v) {
            case 32:  launch_batched_replay_sv<32>(grp, 1, stream);  break;
            case 64:  launch_batched_replay_sv<64>(grp, 1, stream);  break;
            case 128: launch_batched_replay_sv<128>(grp, 1, stream); break;
            default:  return false;
        }

        dim3 cgrid(1u, (uint32_t) ((grp.max_conv_dim + 255) / 256), (uint32_t) grp.n_layers);
        deltalog_gather_conv_batched_kernel<<<cgrid, 256, 0, stream>>>(grp.d_layer_descs, grp.n_layers, grp.d_ctrl);
    }

    const int32_t keep = g.max_tokens - advance_tokens;
    auto shift_buf = [](void * base, size_t elem_bytes, int32_t adv, int32_t keep_cnt, int32_t total_cnt, cudaStream_t s) {
        char * p = static_cast<char *>(base);
        int32_t moved = 0;
        while (moved < keep_cnt) {
            const int32_t chunk = std::min(adv, keep_cnt - moved);
            cudaMemcpyAsync(
                p + (size_t) moved * elem_bytes,
                p + (size_t) (moved + adv) * elem_bytes,
                (size_t) chunk * elem_bytes,
                cudaMemcpyDefault, s);
            moved += chunk;
        }
        deltalog_zero_async(
            p + (size_t) keep_cnt * elem_bytes,
            (size_t) (total_cnt - keep_cnt) * elem_bytes, s);
    };

    for (auto & st : g.layers) {
        const auto & d = st.desc;
        ggml_cuda_set_device(d.device_id);
        cudaStream_t stream = (streams_by_dev && d.device_id < n_devs)
                              ? (cudaStream_t) streams_by_dev[d.device_id]
                              : nullptr;

        const size_t r_bytes = (size_t) d.d_conv_m1 * d.conv_dim * sizeof(float);
        if (d.S_v > 0) {
            const size_t s_bytes = (size_t) d.S_v * d.S_v * d.H_v * sizeof(float);
            cudaMemcpyAsync(st.d_s_prompt, d.s_base, s_bytes, cudaMemcpyDefault, stream);
        }
        cudaMemcpyAsync(st.d_r_prompt, d.r_base, r_bytes, cudaMemcpyDefault, stream);

        const size_t n_blk_c = ((size_t) d.conv_dim + 31) / 32;
        if (d.S_v > 0) {
            const size_t n_blk_s = (size_t) d.S_v / 32;
            shift_buf(st.d_log_k,     d.H_k * n_blk_s * sizeof(block_q8_0_dl),       advance_tokens, keep, st.max_tokens, stream);
            shift_buf(st.d_log_delta, d.H_v * n_blk_s * sizeof(block_q8_0_dl),       advance_tokens, keep, st.max_tokens, stream);
            shift_buf(st.d_log_g,     d.H_v * (d.is_kda ? d.S_v : 1) * sizeof(half), advance_tokens, keep, st.max_tokens, stream);
        }
        shift_buf(st.d_log_conv,  n_blk_c * sizeof(block_q8_0_dl),               advance_tokens, keep, st.max_tokens, stream);
        shift_buf(st.d_log_valid, sizeof(uint8_t),                               advance_tokens, keep, st.max_tokens, stream);
    }

    for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
        auto & grp = g.dev_groups[dev];
        if (grp.device_id < 0 || grp.n_layers <= 0) continue;
        ggml_cuda_set_device(dev);
        cudaStream_t stream = (streams_by_dev && dev < n_devs)
                              ? (cudaStream_t) streams_by_dev[dev]
                              : nullptr;
        cudaStreamSynchronize(stream);
    }

    for (int c = 0; c < g.n_chk; ++c) {
        if (!g.chk_dirty[c] && g.chk_pos[c] >= advance_tokens) {
            g.chk_pos[c] -= advance_tokens;
        } else {
            g.chk_pos[c]   = -1;
            g.chk_dirty[c] = 1;
            g.chk_lru[c]   = 0;
        }
    }
    g.pass_active = false;
    return true;
}

static void fill_layer_view(const DeltaLogGlobal & g, const DeltaLogLayerState & st, ggml_cuda_deltalog_layer_view * out) {
    out->active          = g.pass_active;
    out->n_blocks        = g.cur_n_blocks;
    out->block_len       = g.cur_block_len;
    out->S_v             = st.desc.S_v;
    out->H_v             = st.desc.H_v;
    out->H_k             = st.desc.H_k;
    out->d_conv_m1       = st.desc.d_conv_m1;
    out->conv_dim        = st.desc.conv_dim;
    out->ple_kern        = st.desc.ple_kern;
    out->max_tokens      = st.max_tokens;
    out->d_pass          = &g.dev_groups[st.desc.device_id].d_ctrl->pass;
    out->d_log_k         = st.d_log_k;
    out->d_delta_scratch = st.d_delta_scratch;
    out->d_log_delta     = st.d_log_delta;
    out->d_log_g         = st.d_log_g;
    out->d_s_pool        = st.d_s_pool;
    out->d_log_conv      = st.d_log_conv;
    out->d_log_valid     = st.d_log_valid;
}

bool ggml_cuda_deltalog_lookup_by_s(int device_id, const void * s_ptr, ggml_cuda_deltalog_layer_view * out) {
    auto & g = dl_global();
    if (!g.pass_active || !s_ptr) return false;
    for (const auto & st : g.layers) {
        if (st.desc.device_id == device_id && st.desc.s_base == s_ptr) {
            fill_layer_view(g, st, out);
            return true;
        }
    }
    return false;
}

bool ggml_cuda_deltalog_lookup_by_conv_w(int device_id, const void * conv_w_ptr, ggml_cuda_deltalog_layer_view * out) {
    auto & g = dl_global();
    if (!g.pass_active || !conv_w_ptr) return false;
    for (const auto & st : g.layers) {
        if (st.desc.device_id == device_id && st.desc.ple_kern == 0 && st.desc.conv_w == conv_w_ptr) {
            fill_layer_view(g, st, out);
            return true;
        }
    }
    return false;
}

bool ggml_cuda_deltalog_lookup_by_ple_w(int device_id, const void * conv_w_ptr, ggml_cuda_deltalog_layer_view * out) {
    auto & g = dl_global();
    if (!g.pass_active || !conv_w_ptr) return false;
    for (const auto & st : g.layers) {
        if (st.desc.device_id == device_id && st.desc.ple_kern > 0 && st.desc.conv_w == conv_w_ptr) {
            fill_layer_view(g, st, out);
            return true;
        }
    }
    return false;
}

void ggml_cuda_deltalog_quantize_delta(const ggml_cuda_deltalog_layer_view & view, cudaStream_t stream) {
    if (!view.active || view.n_blocks <= 0 || view.block_len <= 0) return;
    dim3 grid(view.H_v, view.n_blocks, view.block_len);
    deltalog_quantize_delta_kernel<<<grid, view.S_v, 0, stream>>>(
        view.d_delta_scratch, view.d_log_delta, view.d_log_valid, view.d_pass, view.H_v, view.S_v);
}

void ggml_cuda_deltalog_save_conv_input(
        const ggml_cuda_deltalog_layer_view & view,
        const float                         * conv_input_d,
        int64_t                               nb1_bytes,
        int64_t                               nb2_bytes,
        cudaStream_t                          stream) {
    if (!view.active || view.n_blocks <= 0 || view.block_len <= 0) return;
    const int32_t n_blk_c = (view.conv_dim + 31) / 32;
    dim3 grid(view.n_blocks, view.block_len, n_blk_c);
    deltalog_save_conv_q8_0_kernel<<<grid, 32, 0, stream>>>(
        conv_input_d, nb1_bytes / (int64_t) sizeof(float), nb2_bytes / (int64_t) sizeof(float),
        view.d_log_conv, view.d_pass, view.d_conv_m1, view.conv_dim);
}

void ggml_cuda_deltalog_save_ple_input(
        const ggml_cuda_deltalog_layer_view & view,
        const float                         * ple_im2col_d,
        int64_t                               nb1_bytes,
        int64_t                               nb2_bytes,
        int64_t                               nb3_bytes,
        cudaStream_t                          stream) {
    if (!view.active || view.n_blocks <= 0 || view.block_len <= 0 || view.ple_kern <= 0) return;
    const int32_t n_blk_c = (view.conv_dim + 31) / 32;
    dim3 grid(view.n_blocks, view.block_len, n_blk_c);
    deltalog_save_ple_q8_0_kernel<<<grid, 32, 0, stream>>>(
        ple_im2col_d,
        nb1_bytes / (int64_t) sizeof(float),
        nb2_bytes / (int64_t) sizeof(float),
        nb3_bytes / (int64_t) sizeof(float),
        view.d_log_conv, view.d_log_valid, view.d_pass, view.ple_kern, view.conv_dim);
}

namespace {

__global__ void deltalog_gpu_plan_kernel(
        DeltaLogDevCtrl       * ctrl,
        DeltaLogDevChkState   * chk,
        const int32_t         * block_starts,
        int32_t                 n_blocks,
        int32_t                 block_len,
        int32_t                 max_tokens) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    ctrl->pass.n_blocks   = n_blocks;
    ctrl->pass.block_len  = block_len;
    ctrl->pass.max_tokens = max_tokens;

    const int32_t n_chk = chk->n_chk < 16 ? chk->n_chk : 16;
    bool pinned[16] = {};

    for (int j = 0; j < n_blocks; ++j) {
        const int32_t p_start = block_starts[j];
        ctrl->pass.block_starts[j] = p_start;

        int32_t best_c   = -1;
        int32_t best_pos = 0;
        for (int c = 0; c < n_chk; ++c) {
            if (!chk->chk_dirty[c] && chk->chk_pos[c] >= 0 && chk->chk_pos[c] <= p_start && chk->chk_pos[c] >= best_pos) {
                best_pos = chk->chk_pos[c];
                best_c   = c;
            }
        }
        if (best_c >= 0) {
            pinned[best_c] = true;
            chk->chk_lru[best_c] = ++chk->lru_clock;
        }
        ctrl->plans[j].start_chk  = best_c;
        ctrl->plans[j].from_pos   = best_pos;
        ctrl->plans[j].to_pos     = p_start;
        ctrl->plans[j].cache_slot = -1;

        if (p_start - best_pos >= 8) {
            int32_t cslot = -1;
            for (int c = 0; c < n_chk; ++c) {
                if (!pinned[c] && (chk->chk_pos[c] < 0 || chk->chk_dirty[c])) { cslot = c; break; }
            }
            if (cslot < 0) {
                uint64_t oldest = UINT64_MAX;
                for (int c = 0; c < n_chk; ++c) {
                    if (!pinned[c] && chk->chk_lru[c] < oldest) { oldest = chk->chk_lru[c]; cslot = c; }
                }
            }
            if (cslot >= 0) {
                pinned[cslot]         = true;
                chk->chk_pos[cslot]   = p_start;
                chk->chk_dirty[cslot] = 0;
                chk->chk_lru[cslot]   = ++chk->lru_clock;
                ctrl->plans[j].cache_slot = cslot;
            }
        }
    }

    for (int j = 0; j < n_blocks; ++j) {
        const int32_t p_start = block_starts[j];
        const int32_t p_end   = p_start + block_len;
        int32_t end_slot = -1;
        for (int c = 0; c < n_chk; ++c) {
            if (!chk->chk_dirty[c] && chk->chk_pos[c] == p_end) { end_slot = c; break; }
        }
        if (end_slot < 0) {
            for (int c = 0; c < n_chk; ++c) {
                if (!pinned[c] && (chk->chk_pos[c] < 0 || chk->chk_dirty[c])) { end_slot = c; break; }
            }
        }
        if (end_slot < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int c = 0; c < n_chk; ++c) {
                if (!pinned[c] && chk->chk_lru[c] < oldest) { oldest = chk->chk_lru[c]; end_slot = c; }
            }
        }
        if (end_slot >= 0) {
            pinned[end_slot]         = true;
            chk->chk_pos[end_slot]   = p_end;
            chk->chk_dirty[end_slot] = 0;
            chk->chk_lru[end_slot]   = ++chk->lru_clock;
        }
        ctrl->pass.out_chk_slot[j] = end_slot;
    }
}

__global__ void deltalog_gpu_invalidate_kernel(DeltaLogDevChkState * chk, const int32_t * d_min_dirty_pos) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int32_t pos = *d_min_dirty_pos;
    if (pos == 0x7fffffff) return;
    const int32_t n_chk = chk->n_chk < 16 ? chk->n_chk : 16;
    for (int c = 0; c < n_chk; ++c) {
        if (chk->chk_pos[c] > pos) {
            chk->chk_dirty[c] = 1;
        }
    }
}

} // namespace

bool ggml_cuda_deltalog_sync_host_to_device(int32_t device_id, void * cuda_stream) {
    auto & g = dl_global();
    std::lock_guard<std::mutex> lk(g.mutex);
    if (!g.configured || device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES) return false;
    auto & grp = g.dev_groups[device_id];
    if (grp.device_id < 0 || !grp.d_chk_state) return false;

    DeltaLogDevChkState hs{};
    hs.n_chk = std::min<int32_t>(g.n_chk, 16);
    hs.lru_clock = g.lru_clock;
    for (int c = 0; c < hs.n_chk; ++c) {
        hs.chk_pos[c]   = g.chk_pos[c];
        hs.chk_dirty[c] = g.chk_dirty[c];
        hs.chk_lru[c]   = g.chk_lru[c];
    }
    ggml_cuda_set_device(device_id);
    return cudaMemcpyAsync(grp.d_chk_state, &hs, sizeof(hs), cudaMemcpyHostToDevice, (cudaStream_t) cuda_stream) == cudaSuccess;
}

bool ggml_cuda_deltalog_sync_device_to_host(int32_t device_id, void * cuda_stream) {
    auto & g = dl_global();
    std::lock_guard<std::mutex> lk(g.mutex);
    if (!g.configured || device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES) return false;
    auto & grp = g.dev_groups[device_id];
    if (grp.device_id < 0 || !grp.d_chk_state) return false;

    DeltaLogDevChkState hs{};
    ggml_cuda_set_device(device_id);
    if (cudaMemcpyAsync(&hs, grp.d_chk_state, sizeof(hs), cudaMemcpyDeviceToHost, (cudaStream_t) cuda_stream) != cudaSuccess) {
        return false;
    }
    cudaStreamSynchronize((cudaStream_t) cuda_stream);
    g.lru_clock = hs.lru_clock;
    for (int c = 0; c < std::min<int32_t>(g.n_chk, 16); ++c) {
        g.chk_pos[c]   = hs.chk_pos[c];
        g.chk_dirty[c] = hs.chk_dirty[c];
        g.chk_lru[c]   = hs.chk_lru[c];
    }
    return true;
}

bool ggml_cuda_deltalog_emit_graph_step(
        int32_t         device_id,
        const int32_t * d_block_starts,
        int32_t         n_blocks,
        int32_t         block_len,
        void          * cuda_stream) {
    auto & g = dl_global();
    if (!g.configured || device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES) return false;
    auto & grp = g.dev_groups[device_id];
    if (grp.device_id < 0 || grp.n_layers <= 0 || !d_block_starts || n_blocks <= 0 || n_blocks > GGML_CUDA_DELTALOG_MAX_BLOCKS) {
        return false;
    }
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    deltalog_gpu_plan_kernel<<<1, 1, 0, stream>>>(
        grp.d_ctrl, grp.d_chk_state, d_block_starts, n_blocks, block_len, g.max_tokens);

    switch (grp.max_S_v) {
        case 32:  launch_batched_replay_sv<32>(grp, n_blocks, stream);  break;
        case 64:  launch_batched_replay_sv<64>(grp, n_blocks, stream);  break;
        case 128: launch_batched_replay_sv<128>(grp, n_blocks, stream); break;
        default:  return false;
    }

    dim3 cgrid((uint32_t) n_blocks, (uint32_t) ((grp.max_conv_dim + 255) / 256), (uint32_t) grp.n_layers);
    deltalog_gather_conv_batched_kernel<<<cgrid, 256, 0, stream>>>(grp.d_layer_descs, grp.n_layers, grp.d_ctrl);
    return true;
}

void ggml_cuda_deltalog_emit_graph_invalidate(
        int32_t         device_id,
        const int32_t * d_min_dirty_pos,
        void          * cuda_stream) {
    auto & g = dl_global();
    if (!g.configured || device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES || !d_min_dirty_pos) return;
    auto & grp = g.dev_groups[device_id];
    if (grp.device_id < 0 || !grp.d_chk_state) return;
    deltalog_gpu_invalidate_kernel<<<1, 1, 0, (cudaStream_t) cuda_stream>>>(grp.d_chk_state, d_min_dirty_pos);
}

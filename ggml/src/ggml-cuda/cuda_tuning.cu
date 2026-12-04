#include "cuda_tuning.cuh"

#include <algorithm>
#include <cstring>
#include <mutex>

ggml_cuda_tuning_config ggml_cuda_make_default_tuning_config() {
    ggml_cuda_tuning_config cfg{};
    cfg.struct_size              = sizeof(ggml_cuda_tuning_config);
    cfg.deltalog_vram_fraction   = 0.62f;
    cfg.ar_kernel_blocks         = 8;
    cfg.ar_copy_threshold_bytes  = 1024ULL * 1024ULL;
    cfg.ar_copy_chunk_min_bytes  = 512ULL * 1024ULL;
    cfg.ar_copy_chunk_max_bytes  = 2ULL * 1024ULL * 1024ULL;
    cfg.ar_bf16_threshold_bytes  = 1;
    cfg.ar_prefer_p2p            = 0;
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        cfg.l2_persist_target_bytes[i] = 0; // 0 = auto from prop.persistingL2CacheMaxSize
    }
    cfg.enable_smem_spilling     = 1;
    cfg.enable_cond_graph_loop   = 1;
    cfg.graph_burst_iters        = 8;
    cfg.use_async_host_pool      = 1;
    return cfg;
}

namespace {
std::mutex & tuning_mutex() {
    static std::mutex m;
    return m;
}
ggml_cuda_tuning_config & tuning_storage() {
    static ggml_cuda_tuning_config cfg = ggml_cuda_make_default_tuning_config();
    return cfg;
}

struct HostPoolState {
    std::mutex  mutex;
    bool        probed[GGML_CUDA_MAX_DEVICES] = { false };
    bool        supported[GGML_CUDA_MAX_DEVICES] = { false };
    cudaMemPool_t pools[GGML_CUDA_MAX_DEVICES] = { nullptr };
};

HostPoolState & host_pool_state() {
    static HostPoolState s;
    return s;
}

static cudaMemPool_t get_or_create_host_pool(int device_id) {
#if CUDART_VERSION >= 13000 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    if (!ggml_cuda_get_tuning_config().use_async_host_pool) {
        return nullptr;
    }
    auto & st = host_pool_state();
    std::lock_guard<std::mutex> lk(st.mutex);
    if (!st.probed[device_id]) {
        st.probed[device_id] = true;
        int sup = 0;
        if (cudaDeviceGetAttribute(&sup, cudaDevAttrHostMemoryPoolsSupported, device_id) == cudaSuccess && sup != 0) {
            cudaMemPoolProps props{};
            props.allocType = cudaMemAllocationTypePinned;
            props.handleTypes = cudaMemHandleTypeNone;
            props.location.type = cudaMemLocationTypeHost;
            props.location.id = 0;
            cudaMemPool_t pool = nullptr;
            if (cudaMemPoolCreate(&pool, &props) == cudaSuccess && pool != nullptr) {
                uint64_t threshold = UINT64_MAX;
                cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
                cudaMemAccessDesc desc{};
                desc.location.type = cudaMemLocationTypeDevice;
                desc.location.id = device_id;
                desc.flags = cudaMemAccessFlagsProtReadWrite;
                cudaMemPoolSetAccess(pool, &desc, 1);
                st.pools[device_id] = pool;
                st.supported[device_id] = true;
            } else {
                cudaGetLastError();
            }
        }
    }
    return st.supported[device_id] ? st.pools[device_id] : nullptr;
#else
    (void) device_id;
    return nullptr;
#endif
}
} // namespace

void ggml_cuda_set_tuning_config(const ggml_cuda_tuning_config * cfg) {
    if (!cfg || cfg->struct_size == 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(tuning_mutex());
    ggml_cuda_tuning_config next = ggml_cuda_make_default_tuning_config();
    const size_t copy_bytes = std::min<size_t>(sizeof(next), cfg->struct_size);
    std::memcpy(&next, cfg, copy_bytes);
    next.struct_size = sizeof(ggml_cuda_tuning_config);

    // Clamp safety bounds
    next.deltalog_vram_fraction  = std::clamp(next.deltalog_vram_fraction, 0.25f, 0.85f);
    next.ar_kernel_blocks        = std::clamp(next.ar_kernel_blocks, 4, 32);
    next.ar_copy_chunk_min_bytes = std::max<size_t>(256ULL * 1024ULL, next.ar_copy_chunk_min_bytes);
    next.ar_copy_chunk_max_bytes = std::max<size_t>(next.ar_copy_chunk_min_bytes, next.ar_copy_chunk_max_bytes);
    next.ar_copy_threshold_bytes = std::max<size_t>(64ULL * 1024ULL, next.ar_copy_threshold_bytes);
    next.graph_burst_iters       = std::clamp(next.graph_burst_iters, 1, 64);

    tuning_storage() = next;
}

const ggml_cuda_tuning_config & ggml_cuda_get_tuning_config() {
    return tuning_storage();
}

cudaError_t ggml_cuda_host_alloc_async_or_pinned(
        int                           device_id,
        size_t                        bytes,
        cudaStream_t                  stream,
        ggml_cuda_host_alloc_handle * out) {
    if (!out || bytes == 0) {
        return cudaErrorInvalidValue;
    }
    out->ptr = nullptr;
    out->from_pool = false;

#if CUDART_VERSION >= 13000 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    cudaMemPool_t pool = get_or_create_host_pool(device_id);
    if (pool) {
        cudaError_t rc = cudaMallocFromPoolAsync(&out->ptr, bytes, pool, stream);
        if (rc == cudaSuccess && out->ptr != nullptr) {
            out->from_pool = true;
            return cudaSuccess;
        }
        cudaGetLastError();
        out->ptr = nullptr;
    }
#else
    (void) device_id;
    (void) stream;
#endif
    return cudaHostAlloc(&out->ptr, bytes, cudaHostAllocPortable);
}

void ggml_cuda_host_free_async_or_pinned(
        int                                 device_id,
        cudaStream_t                        stream,
        const ggml_cuda_host_alloc_handle & handle) {
    (void) device_id;
    if (!handle.ptr) {
        return;
    }
#if CUDART_VERSION >= 13000 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (handle.from_pool) {
        cudaFreeAsync(handle.ptr, stream);
        return;
    }
#else
    (void) stream;
#endif
    cudaFreeHost(handle.ptr);
}

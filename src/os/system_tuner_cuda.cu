#include "system_tuner.h"

#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <dlfcn.h>
#endif

namespace diffusion {
namespace os {

namespace {

// Dynamic NVML query (zero link deps) so Windows WDDM reports TRUE cross-process free VRAM
// matching nvidia-smi rather than cudaMemGetInfo's evictable/shared-budget overestimate.
struct NvmlMemInfo {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

static bool query_nvml_free_vram_by_pci(const char* pci_bus_id, size_t* out_free, size_t* out_total) {
    if (!pci_bus_id || !pci_bus_id[0] || !out_free) return false;
    using nvml_init_fn   = int (*)();
    using nvml_handle_fn = int (*)(const char*, void**);
    using nvml_mem_fn    = int (*)(void*, NvmlMemInfo*);

    static bool tried = false;
    static nvml_handle_fn p_get_handle = nullptr;
    static nvml_mem_fn    p_get_mem    = nullptr;
    if (!tried) {
        tried = true;
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("nvml.dll");
        if (h) {
            auto p_init = reinterpret_cast<nvml_init_fn>(GetProcAddress(h, "nvmlInit_v2"));
            if (!p_init) p_init = reinterpret_cast<nvml_init_fn>(GetProcAddress(h, "nvmlInit"));
            auto p_hdl  = reinterpret_cast<nvml_handle_fn>(GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2"));
            if (!p_hdl) p_hdl = reinterpret_cast<nvml_handle_fn>(GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId"));
            auto p_mem  = reinterpret_cast<nvml_mem_fn>(GetProcAddress(h, "nvmlDeviceGetMemoryInfo"));
            if (p_init && p_hdl && p_mem && p_init() == 0) {
                p_get_handle = p_hdl;
                p_get_mem    = p_mem;
            }
        }
#elif defined(__linux__)
        void* h = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (h) {
            auto p_init = reinterpret_cast<nvml_init_fn>(dlsym(h, "nvmlInit_v2"));
            if (!p_init) p_init = reinterpret_cast<nvml_init_fn>(dlsym(h, "nvmlInit"));
            auto p_hdl  = reinterpret_cast<nvml_handle_fn>(dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2"));
            if (!p_hdl) p_hdl = reinterpret_cast<nvml_handle_fn>(dlsym(h, "nvmlDeviceGetHandleByPciBusId"));
            auto p_mem  = reinterpret_cast<nvml_mem_fn>(dlsym(h, "nvmlDeviceGetMemoryInfo"));
            if (p_init && p_hdl && p_mem && p_init() == 0) {
                p_get_handle = p_hdl;
                p_get_mem    = p_mem;
            }
        }
#endif
    }
    if (!p_get_handle || !p_get_mem) return false;
    void* dev = nullptr;
    if (p_get_handle(pci_bus_id, &dev) != 0 || !dev) return false;
    NvmlMemInfo mem{};
    if (p_get_mem(dev, &mem) != 0) return false;
    *out_free = static_cast<size_t>(mem.free);
    if (out_total) *out_total = static_cast<size_t>(mem.total);
    return true;
}

static std::string uuid_to_hex(const cudaUUID_t& u) {
    static const char hex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) {
        uint8_t b = static_cast<uint8_t>(u.bytes[i]);
        out[i * 2]     = hex[(b >> 4) & 0xF];
        out[i * 2 + 1] = hex[b & 0xF];
    }
    return out;
}

static double estimate_fp16_ops_per_sm_cycle(int cc) {
    if (cc >= 1000) return 4096.0; // Blackwell Tensor Cores
    if (cc >= 900)  return 2048.0; // Hopper Tensor Cores
    if (cc >= 890)  return 512.0;  // Ada Lovelace dense FP16 w/ FP32 accum
    if (cc >= 860)  return 512.0;  // Ampere GA10x
    if (cc >= 800)  return 1024.0; // Ampere GA100
    return 512.0;                  // Turing sm_75
}

static nlohmann::json load_probe_cache(const std::string& path) {
    try {
        std::ifstream f(path);
        if (!f.good()) return nlohmann::json::object();
        nlohmann::json j = nlohmann::json::parse(f, nullptr, false);
        if (j.is_object()) return j;
    } catch (...) {}
    return nlohmann::json::object();
}

static void save_probe_cache(const std::string& path, const nlohmann::json& j) {
    try {
        std::filesystem::path p(path);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path());
        }
        std::string tmp = path + ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out.good()) return;
            out << j.dump(2);
        }
        std::error_code ec;
        std::filesystem::rename(tmp, p, ec);
        if (ec) {
            std::filesystem::remove(p, ec);
            std::filesystem::rename(tmp, p, ec);
        }
    } catch (...) {}
}

struct DeviceBenchResult {
    double measured_vram_bw_gbps = 0.0;
    double h2d_bw_gbps = 0.0;
    double d2h_bw_gbps = 0.0;
    double host_latency_us = 0.0;
};

static DeviceBenchResult benchmark_device(int dev, size_t free_vram) {
    DeviceBenchResult res{};
    if (free_vram < (128ULL << 20)) {
        return res;
    }

    constexpr size_t HOST_BYTES = 4ULL << 20;  // 4 MB
    constexpr size_t D2D_BYTES  = 8ULL << 20;  // 8 MB (allocated 16 MB total)
    constexpr size_t LAT_BYTES  = 4096;

    cudaSetDevice(dev);
    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    void* h_buf = nullptr;
    void* d_buf = nullptr;

    auto cleanup = [&]() {
        if (d_buf) cudaFree(d_buf);
        if (h_buf) cudaFreeHost(h_buf);
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        if (stream) cudaStreamDestroy(stream);
    };

    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess ||
        cudaHostAlloc(&h_buf, HOST_BYTES, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_buf, D2D_BYTES * 2) != cudaSuccess) {
        cleanup();
        return res;
    }

    char* d_a = static_cast<char*>(d_buf);
    char* d_b = d_a + D2D_BYTES;

    // 1. D2D VRAM bandwidth
    for (int w = 0; w < 2; ++w) cudaMemcpyAsync(d_b, d_a, D2D_BYTES, cudaMemcpyDeviceToDevice, stream);
    cudaEventRecord(ev0, stream);
    for (int it = 0; it < 4; ++it) cudaMemcpyAsync(d_b, d_a, D2D_BYTES, cudaMemcpyDeviceToDevice, stream);
    cudaEventRecord(ev1, stream);
    if (cudaEventSynchronize(ev1) == cudaSuccess) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.01f) {
            // D2D reads D2D_BYTES + writes D2D_BYTES = 2 * D2D_BYTES DRAM traffic
            res.measured_vram_bw_gbps = (2.0 * (double)D2D_BYTES * 4.0) / ((double)ms * 1.0e6);
        }
    }

    // 2. H2D PCIe bandwidth
    for (int w = 0; w < 2; ++w) cudaMemcpyAsync(d_a, h_buf, HOST_BYTES, cudaMemcpyHostToDevice, stream);
    cudaEventRecord(ev0, stream);
    for (int it = 0; it < 4; ++it) cudaMemcpyAsync(d_a, h_buf, HOST_BYTES, cudaMemcpyHostToDevice, stream);
    cudaEventRecord(ev1, stream);
    if (cudaEventSynchronize(ev1) == cudaSuccess) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.01f) {
            res.h2d_bw_gbps = ((double)HOST_BYTES * 4.0) / ((double)ms * 1.0e6);
        }
    }

    // 3. D2H PCIe bandwidth
    for (int w = 0; w < 2; ++w) cudaMemcpyAsync(h_buf, d_a, HOST_BYTES, cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(ev0, stream);
    for (int it = 0; it < 4; ++it) cudaMemcpyAsync(h_buf, d_a, HOST_BYTES, cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(ev1, stream);
    if (cudaEventSynchronize(ev1) == cudaSuccess) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.01f) {
            res.d2h_bw_gbps = ((double)HOST_BYTES * 4.0) / ((double)ms * 1.0e6);
        }
    }

    // 4. Small-message host staging latency (4 KB)
    for (int w = 0; w < 4; ++w) cudaMemcpyAsync(d_a, h_buf, LAT_BYTES, cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 8; ++it) {
        cudaMemcpyAsync(d_a, h_buf, LAT_BYTES, cudaMemcpyHostToDevice, stream);
    }
    cudaStreamSynchronize(stream);
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    res.host_latency_us = std::max(1.0, us / 8.0);

    cleanup();
    return res;
}

static void benchmark_peer(
    int src_dev, int dst_dev,
    const GpuDeviceSpec& src_spec, const GpuDeviceSpec& dst_spec,
    GpuPeerLink& link
) {
    int can_p2p = 0;
    int atomic_sup = 0;
    cudaDeviceCanAccessPeer(&can_p2p, src_dev, dst_dev);
    if (can_p2p) {
        cudaDeviceGetP2PAttribute(&atomic_sup, cudaDevP2PAttrNativeAtomicSupported, src_dev, dst_dev);
    }
    link.p2p_access = (can_p2p != 0);
    link.p2p_native_atomic = (atomic_sup != 0);

    if (can_p2p && src_spec.free_vram_bytes >= (64ULL << 20) && dst_spec.free_vram_bytes >= (64ULL << 20)) {
        constexpr size_t P2P_BYTES = 4ULL << 20;
        void* d_src = nullptr;
        void* d_dst = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;

        cudaSetDevice(src_dev);
        cudaError_t pe = cudaDeviceEnablePeerAccess(dst_dev, 0);
        if (pe == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();

        bool ok = (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess) &&
                  (cudaEventCreate(&ev0) == cudaSuccess) &&
                  (cudaEventCreate(&ev1) == cudaSuccess) &&
                  (cudaMalloc(&d_src, P2P_BYTES) == cudaSuccess);
        if (ok) {
            cudaSetDevice(dst_dev);
            ok = (cudaMalloc(&d_dst, P2P_BYTES) == cudaSuccess);
        }
        if (ok) {
            cudaSetDevice(src_dev);
            for (int w = 0; w < 2; ++w) cudaMemcpyPeerAsync(d_dst, dst_dev, d_src, src_dev, P2P_BYTES, stream);
            cudaEventRecord(ev0, stream);
            for (int it = 0; it < 4; ++it) cudaMemcpyPeerAsync(d_dst, dst_dev, d_src, src_dev, P2P_BYTES, stream);
            cudaEventRecord(ev1, stream);
            if (cudaEventSynchronize(ev1) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.01f) {
                    link.bw_gbps = ((double)P2P_BYTES * 4.0) / ((double)ms * 1.0e6);
                }
            }

            cudaStreamSynchronize(stream);
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 8; ++it) {
                cudaMemcpyPeerAsync(d_dst, dst_dev, d_src, src_dev, 4096, stream);
            }
            cudaStreamSynchronize(stream);
            auto t1 = std::chrono::steady_clock::now();
            link.latency_us = std::max(0.5, std::chrono::duration<double, std::micro>(t1 - t0).count() / 8.0);
            link.is_nvlink = (link.bw_gbps >= 80.0);
        }
        if (d_src) { cudaSetDevice(src_dev); cudaFree(d_src); }
        if (d_dst) { cudaSetDevice(dst_dev); cudaFree(d_dst); }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        if (stream) cudaStreamDestroy(stream);
    }

    if (link.bw_gbps <= 0.0) {
        // Fallback: pinned host bounce throughput & combined latency
        double min_leg = std::min({
            src_spec.d2h_bw_gbps > 0.0 ? src_spec.d2h_bw_gbps : 12.0,
            src_spec.h2d_bw_gbps > 0.0 ? src_spec.h2d_bw_gbps : 12.0,
            dst_spec.d2h_bw_gbps > 0.0 ? dst_spec.d2h_bw_gbps : 12.0,
            dst_spec.h2d_bw_gbps > 0.0 ? dst_spec.h2d_bw_gbps : 12.0
        });
        link.bw_gbps = min_leg * 0.85;
        link.latency_us = (src_spec.host_latency_us > 0.0 && dst_spec.host_latency_us > 0.0)
            ? (src_spec.host_latency_us + dst_spec.host_latency_us)
            : 12.0;
        link.is_nvlink = false;
    }
}

} // namespace

void query_cuda_specs(SystemProfile& profile, bool force_reprobe) {
    int driver_ver = 0;
    if (cudaDriverGetVersion(&driver_ver) == cudaSuccess) {
        profile.cuda_driver_version = driver_ver;
        if (driver_ver > 0 && driver_ver < 13000) {
            std::cerr << "[Auto-Tuning] ERROR: NVIDIA driver supports CUDA "
                      << (driver_ver / 1000) << "." << ((driver_ver % 1000) / 10)
                      << ", but CUDA 13.0+ (Driver R580+) is required for NVIDIA GPUs.\n";
            profile.gpu_count = 0;
            return;
        }
    }

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        profile.gpu_count = 0;
        return;
    }

    const char* reprobe_env = std::getenv("DIFFUSION_REPROBE_HW");
    const bool bypass_cache = force_reprobe || (reprobe_env && reprobe_env[0] == '1');
    const std::string cache_path = get_hw_probe_cache_path();
    nlohmann::json cache = bypass_cache ? nlohmann::json::object() : load_probe_cache(cache_path);
    bool cache_dirty = false;

    profile.gpu_count = count;
    profile.gpus.reserve(count);

    for (int i = 0; i < count; ++i) {
        GpuDeviceSpec spec{};
        spec.device_index = i;
        spec.vendor = GpuVendor::NVIDIA;

        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
            spec.name = prop.name;
            spec.uuid = uuid_to_hex(prop.uuid);
            spec.cc_major = prop.major;
            spec.cc_minor = prop.minor;
            spec.total_vram_bytes = prop.totalGlobalMem;
            spec.persisting_l2_max_bytes = static_cast<size_t>(std::max(0, prop.persistingL2CacheMaxSize));
            spec.access_policy_max_window_bytes = static_cast<size_t>(std::max(0, prop.accessPolicyMaxWindowSize));
            if (i == 0) {
                profile.primary_gpu_name = prop.name;
                profile.primary_gpu_vram_bytes = prop.totalGlobalMem;
            }
            profile.total_vram_bytes += prop.totalGlobalMem;
        }

        if (spec.cc_major * 10 + spec.cc_minor < 75) {
            std::cerr << "[Auto-Tuning] WARNING: Device " << i << " (" << spec.name
                      << ", sm_" << spec.cc_major << spec.cc_minor
                      << ") is pre-Turing and unsupported on CUDA 13+; disabling GPU offload.\n";
            profile.gpu_count = 0;
            profile.gpus.clear();
            profile.total_vram_bytes = 0;
            profile.free_vram_bytes = 0;
            return;
        }

        char bus_id[64] = {};
        if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), i) == cudaSuccess) {
            spec.pci_bus_id = bus_id;
        }

        cudaSetDevice(i);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            size_t nvml_free = 0, nvml_total = 0;
            if (!spec.pci_bus_id.empty() && query_nvml_free_vram_by_pci(spec.pci_bus_id.c_str(), &nvml_free, &nvml_total)) {
                if (nvml_free < free_b) {
                    free_b = nvml_free;
                }
            }
            spec.free_vram_bytes = free_b;
            if (total_b > 0 && spec.total_vram_bytes == 0) {
                spec.total_vram_bytes = total_b;
            }
            if (i == 0) {
                profile.primary_gpu_free_vram_bytes = free_b;
            }
            profile.free_vram_bytes += free_b;
        }

        int attr_val = 0;
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrClockRate, i) == cudaSuccess) spec.core_clock_khz = attr_val;
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrMemoryClockRate, i) == cudaSuccess) spec.mem_clock_khz = attr_val;
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrGlobalMemoryBusWidth, i) == cudaSuccess) spec.mem_bus_width_bits = attr_val;
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrMultiProcessorCount, i) == cudaSuccess) spec.sm_count = attr_val;
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrL2CacheSize, i) == cudaSuccess) spec.l2_cache_bytes = static_cast<size_t>(std::max(0, attr_val));
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrMaxSharedMemoryPerMultiprocessor, i) == cudaSuccess) spec.shared_mem_per_sm_bytes = static_cast<size_t>(std::max(0, attr_val));
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrMaxRegistersPerMultiprocessor, i) == cudaSuccess) spec.regs_per_sm = attr_val;
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrTccDriver, i) == cudaSuccess) {
#if defined(_WIN32)
            spec.is_wddm = (attr_val == 0);
#else
            spec.is_wddm = false;
#endif
        }
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrKernelExecTimeout, i) == cudaSuccess) {
            spec.is_display_gpu = spec.is_wddm ? (i == 0) : (attr_val != 0);
        } else {
            spec.is_display_gpu = (spec.is_wddm && i == 0);
        }

        if (spec.mem_clock_khz > 0 && spec.mem_bus_width_bits > 0) {
            spec.peak_vram_bw_gbps = 2.0 * static_cast<double>(spec.mem_clock_khz) *
                                     (static_cast<double>(spec.mem_bus_width_bits) / 8.0) / 1.0e6;
        }
        if (spec.sm_count > 0 && spec.core_clock_khz > 0) {
            double ops = estimate_fp16_ops_per_sm_cycle(spec.cc());
            spec.peak_fp16_tflops = static_cast<double>(spec.sm_count) *
                                    (static_cast<double>(spec.core_clock_khz) * 1.0e-6) * ops / 1000.0;
        }

        // Check microbenchmark cache for device telemetry
        const std::string dev_key = spec.uuid + "|" + spec.pci_bus_id + "|" + std::to_string(driver_ver) + "|" + profile.os_name;
        if (!bypass_cache && cache.contains("devices") && cache["devices"].contains(dev_key)) {
            const auto& entry = cache["devices"][dev_key];
            spec.measured_vram_bw_gbps = entry.value("measured_vram_bw_gbps", 0.0);
            spec.h2d_bw_gbps           = entry.value("h2d_bw_gbps", 0.0);
            spec.d2h_bw_gbps           = entry.value("d2h_bw_gbps", 0.0);
            spec.host_latency_us       = entry.value("host_latency_us", 0.0);
            spec.bench_from_cache      = (spec.h2d_bw_gbps > 0.0);
        }
        if (!spec.bench_from_cache) {
            DeviceBenchResult bench = benchmark_device(i, spec.free_vram_bytes);
            spec.measured_vram_bw_gbps = bench.measured_vram_bw_gbps;
            spec.h2d_bw_gbps           = bench.h2d_bw_gbps;
            spec.d2h_bw_gbps           = bench.d2h_bw_gbps;
            spec.host_latency_us       = bench.host_latency_us;
            if (bench.h2d_bw_gbps > 0.0) {
                cache["devices"][dev_key] = {
                    {"name", spec.name},
                    {"measured_vram_bw_gbps", bench.measured_vram_bw_gbps},
                    {"h2d_bw_gbps", bench.h2d_bw_gbps},
                    {"d2h_bw_gbps", bench.d2h_bw_gbps},
                    {"host_latency_us", bench.host_latency_us}
                };
                cache_dirty = true;
            }
        }

        profile.gpu_total_vram_bytes.push_back(spec.total_vram_bytes);
        profile.gpu_free_vram_bytes.push_back(spec.free_vram_bytes);
        profile.gpus.push_back(std::move(spec));
    }

    // Peer link probe (cached by pair UUIDs + PCIe bus IDs + driver version)
    for (int i = 0; i < count; ++i) {
        for (int j = i + 1; j < count; ++j) {
            GpuPeerLink link{};
            link.src_dev = i;
            link.dst_dev = j;
            const std::string link_key = profile.gpus[i].uuid + "->" + profile.gpus[j].uuid + "|" +
                                         profile.gpus[i].pci_bus_id + "->" + profile.gpus[j].pci_bus_id + "|" +
                                         std::to_string(driver_ver);
            bool cached = false;
            if (!bypass_cache && cache.contains("peers") && cache["peers"].contains(link_key)) {
                const auto& pe = cache["peers"][link_key];
                link.p2p_access        = pe.value("p2p_access", false);
                link.p2p_native_atomic = pe.value("p2p_native_atomic", false);
                link.is_nvlink         = pe.value("is_nvlink", false);
                link.bw_gbps           = pe.value("bw_gbps", 0.0);
                link.latency_us        = pe.value("latency_us", 0.0);
                cached = (link.bw_gbps > 0.0);
            }
            if (!cached) {
                benchmark_peer(i, j, profile.gpus[i], profile.gpus[j], link);
                if (link.bw_gbps > 0.0) {
                    cache["peers"][link_key] = {
                        {"p2p_access", link.p2p_access},
                        {"p2p_native_atomic", link.p2p_native_atomic},
                        {"is_nvlink", link.is_nvlink},
                        {"bw_gbps", link.bw_gbps},
                        {"latency_us", link.latency_us}
                    };
                    cache_dirty = true;
                }
            }
            profile.peer_links.push_back(link);
        }
    }

    if (cache_dirty) {
        save_probe_cache(cache_path, cache);
    }

    cudaSetDevice(0);
}

} // namespace os
} // namespace diffusion
#else
namespace diffusion {
namespace os {
void query_cuda_specs(SystemProfile& profile, bool /*force_reprobe*/) {
    profile.gpu_count = 0;
}
} // namespace os
} // namespace diffusion
#endif

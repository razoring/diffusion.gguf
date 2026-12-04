#include "system_tuner.h"
#include "gguf.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <regex>
#include <thread>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

namespace diffusion {
namespace os {

// Defined in system_tuner_cuda.cu when CUDA enabled
void query_cuda_specs(SystemProfile& profile, bool force_reprobe);

std::string get_hw_probe_cache_path() {
#if defined(_WIN32)
    const char* local_app = std::getenv("LOCALAPPDATA");
    std::filesystem::path base = local_app ? std::filesystem::path(local_app) : std::filesystem::temp_directory_path();
    return (base / "diffusion.gguf" / "hw_probe_cache.json").string();
#else
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    std::filesystem::path base;
    if (xdg && xdg[0] != '\0') {
        base = xdg;
    } else {
        const char* home = std::getenv("HOME");
        base = home ? (std::filesystem::path(home) / ".cache") : std::filesystem::temp_directory_path();
    }
    return (base / "diffusion.gguf" / "hw_probe_cache.json").string();
#endif
}

SystemProfile detect_system_profile(bool force_reprobe) {
    SystemProfile p;

#if defined(_WIN32)
    p.os_name = "Windows";
    MEMORYSTATUSEX mem_info;
    mem_info.dwLength = sizeof(MEMORYSTATUSEX);
    if (GlobalMemoryStatusEx(&mem_info)) {
        p.total_ram_bytes = mem_info.ullTotalPhys;
        p.free_ram_bytes = mem_info.ullAvailPhys;
    }
#elif defined(__linux__)
    p.os_name = "Linux";
    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        p.total_ram_bytes = static_cast<size_t>(si.totalram) * si.mem_unit;
        p.free_ram_bytes = static_cast<size_t>(si.freeram) * si.mem_unit;
    }
#elif defined(__APPLE__)
    p.os_name = "macOS";
    int mib[2] = {CTL_HW, HW_MEMSIZE};
    int64_t size = 0;
    size_t len = sizeof(size);
    if (sysctl(mib, 2, &size, &len, NULL, 0) == 0) {
        p.total_ram_bytes = static_cast<size_t>(size);
        p.free_ram_bytes = static_cast<size_t>(size / 2);
    }
#else
    p.os_name = "Generic POSIX";
#endif

    unsigned int hw = std::thread::hardware_concurrency();
    p.cpu_threads = (hw > 0) ? static_cast<int>(hw) : 4;

    query_cuda_specs(p, force_reprobe);

    return p;
}

namespace {

static bool str_ends_with(const std::string& str, const std::string& suffix) {
    if (str.length() < suffix.length()) return false;
    return str.compare(str.length() - suffix.length(), suffix.length(), suffix) == 0;
}

static size_t align_pow2_clamp(double val, size_t lo, size_t hi) {
    if (val <= static_cast<double>(lo)) return lo;
    if (val >= static_cast<double>(hi)) return hi;
    size_t p = 1;
    while (p * 2 <= static_cast<size_t>(val) && p < hi) {
        p *= 2;
    }
    return std::clamp(p, lo, hi);
}

static void normalize_profile_gpus(const SystemProfile& in, std::vector<GpuDeviceSpec>& out) {
    if (!in.gpus.empty()) {
        out = in.gpus;
        return;
    }
    // Backfill specs when a caller/test provides only legacy VRAM vectors
    int count = std::max(in.gpu_count, static_cast<int>(in.gpu_total_vram_bytes.size()));
    for (int i = 0; i < count; ++i) {
        GpuDeviceSpec g{};
        g.device_index = i;
        g.vendor = GpuVendor::NVIDIA;
        g.name = in.primary_gpu_name.empty() ? "Generic GPU" : in.primary_gpu_name;
        g.cc_major = 8;
        g.cc_minor = 0;
        g.sm_count = 32;
        g.core_clock_khz = 1700000;
        g.peak_vram_bw_gbps = 400.0;
        g.peak_fp16_tflops = 55.0;
        g.h2d_bw_gbps = 12.0;
        g.d2h_bw_gbps = 12.0;
        g.host_latency_us = 10.0;
        g.is_wddm = (in.os_name == "Windows");
        g.is_display_gpu = (g.is_wddm && i == 0);
        if (i < static_cast<int>(in.gpu_total_vram_bytes.size())) {
            g.total_vram_bytes = in.gpu_total_vram_bytes[i];
        } else if (count > 0) {
            g.total_vram_bytes = in.total_vram_bytes / count;
        }
        if (i < static_cast<int>(in.gpu_free_vram_bytes.size())) {
            g.free_vram_bytes = in.gpu_free_vram_bytes[i];
        } else if (count > 0) {
            g.free_vram_bytes = in.free_vram_bytes / count;
        }
        if (g.free_vram_bytes == 0) g.free_vram_bytes = g.total_vram_bytes;
        out.push_back(std::move(g));
    }
}

struct ModelMeta {
    size_t   model_bytes = 0;
    size_t   cpu_overridden_tensor_bytes = 0;
    size_t   mmproj_bytes = 0;
    size_t   draft_model_bytes = 0;
    int      n_layer_all = 0;
    int      n_head_kv = 0;
    int      key_length = 0;
    int      full_attention_interval = 1;
    int      nextn_predict_layers = 0;
    uint32_t train_ctx_len = 0;
    uint32_t embd = 0;
    uint32_t n_vocab = 0;
    uint32_t n_head = 0;
    uint32_t ssm_state_size = 0;
    uint32_t ssm_time_step_rank = 0;
    std::string model_arch;
};

static bool is_cpu_buffer_type_name(const std::string& buft_name) {
    if (buft_name.empty()) return true;
    std::string up = buft_name;
    for (char& c : up) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return up.find("CUDA") == std::string::npos &&
           up.find("ROCM") == std::string::npos &&
           up.find("HIP") == std::string::npos &&
           up.find("METAL") == std::string::npos &&
           up.find("VULKAN") == std::string::npos &&
           up.find("SYCL") == std::string::npos;
}

static size_t compute_cpu_overridden_bytes_from_gguf(
    struct gguf_context* gctx,
    const BackendConfig& backend,
    const ExplicitFlags& flags
) {
    const bool has_explicit_override =
        flags.override_tensor || flags.cpu_moe || flags.n_cpu_moe ||
        backend.cpu_moe || backend.n_cpu_moe > 0 ||
        !backend.tensor_buft_override_specs.empty() || !backend.tensor_buft_overrides.empty();
    if (!gctx || !has_explicit_override) {
        return 0;
    }

    std::vector<std::regex> patterns;
    auto push_pattern = [&](const std::string& p) {
        if (p.empty()) return;
        try {
            patterns.emplace_back(p, std::regex::ECMAScript | std::regex::optimize);
        } catch (...) {
        }
    };

    if (backend.cpu_moe) {
        push_pattern(R"(blk\.[0-9]+\.ffn_(gate|up|down)_exps\..*)");
    }
    for (int l = 0; l < backend.n_cpu_moe; ++l) {
        push_pattern("blk\\." + std::to_string(l) + R"(\.ffn_(gate|up|down)_exps\..*)");
    }
    for (const auto& spec : backend.tensor_buft_override_specs) {
        size_t eq = spec.find('=');
        if (eq == std::string::npos) continue;
        std::string pat = spec.substr(0, eq);
        std::string buft = spec.substr(eq + 1);
        if (is_cpu_buffer_type_name(buft)) {
            push_pattern(pat);
        }
    }
    for (const auto& tbo : backend.tensor_buft_overrides) {
        if (!tbo.pattern) break;
        const char* bname = tbo.buft ? ggml_backend_buft_name(tbo.buft) : "CPU";
        if (bname && is_cpu_buffer_type_name(bname)) {
            push_pattern(tbo.pattern);
        }
    }

    if (patterns.empty()) return 0;

    size_t saved_bytes = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    for (int64_t t = 0; t < n_tensors; ++t) {
        const char* tname = gguf_get_tensor_name(gctx, t);
        if (!tname) continue;
        for (const auto& rx : patterns) {
            if (std::regex_search(tname, rx)) {
                saved_bytes += gguf_get_tensor_size(gctx, t);
                break;
            }
        }
    }
    return saved_bytes;
}

static ModelMeta inspect_model_meta(
    const std::string& path,
    const BackendConfig& backend,
    const ExplicitFlags& flags,
    const std::string& draft_path
) {
    ModelMeta m;
    if (!backend.mmproj_path.empty() && !backend.no_mmproj) {
        try {
            if (std::filesystem::exists(backend.mmproj_path)) {
                m.mmproj_bytes = std::filesystem::file_size(backend.mmproj_path);
            }
        } catch (...) {}
    }
    if (!draft_path.empty()) {
        try {
            if (std::filesystem::exists(draft_path)) {
                m.draft_model_bytes = std::filesystem::file_size(draft_path);
            }
        } catch (...) {}
    }
    if (path.empty()) return m;
    try {
        if (!std::filesystem::exists(path)) return m;
        m.model_bytes = std::filesystem::file_size(path);
        struct gguf_init_params p = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        struct gguf_context* gctx = gguf_init_from_file(path.c_str(), p);
        if (!gctx) return m;

        int64_t n_kv = gguf_get_n_kv(gctx);
        for (int64_t i = 0; i < n_kv; ++i) {
            const char* k = gguf_get_key(gctx, i);
            if (!k) continue;
            std::string key(k);

            if (key == "general.architecture") {
                const char* arch_val = gguf_get_val_str(gctx, i);
                if (arch_val) m.model_arch = arch_val;
            } else if (str_ends_with(key, ".block_count") && m.n_layer_all == 0) {
                m.n_layer_all = static_cast<int>(gguf_get_val_u32(gctx, i));
            } else if (str_ends_with(key, ".attention.head_count_kv") && m.n_head_kv == 0) {
                m.n_head_kv = static_cast<int>(gguf_get_val_u32(gctx, i));
            } else if (str_ends_with(key, ".attention.key_length") && m.key_length == 0) {
                m.key_length = static_cast<int>(gguf_get_val_u32(gctx, i));
            } else if (str_ends_with(key, ".full_attention_interval")) {
                m.full_attention_interval = static_cast<int>(gguf_get_val_u32(gctx, i));
            } else if (str_ends_with(key, ".nextn_predict_layers")) {
                m.nextn_predict_layers = static_cast<int>(gguf_get_val_u32(gctx, i));
            } else if (str_ends_with(key, ".context_length")) {
                m.train_ctx_len = gguf_get_val_u32(gctx, i);
            } else if (str_ends_with(key, ".embedding_length") && m.embd == 0) {
                m.embd = gguf_get_val_u32(gctx, i);
            } else if (str_ends_with(key, ".attention.head_count") && m.n_head == 0) {
                m.n_head = gguf_get_val_u32(gctx, i);
            } else if (str_ends_with(key, ".ssm.state_size") && m.ssm_state_size == 0) {
                m.ssm_state_size = gguf_get_val_u32(gctx, i);
            } else if (str_ends_with(key, ".ssm.time_step_rank") && m.ssm_time_step_rank == 0) {
                m.ssm_time_step_rank = gguf_get_val_u32(gctx, i);
            } else if (key == "tokenizer.ggml.tokens") {
                m.n_vocab = static_cast<uint32_t>(gguf_get_arr_n(gctx, i));
            }
        }
        m.cpu_overridden_tensor_bytes = compute_cpu_overridden_bytes_from_gguf(gctx, backend, flags);
        gguf_free(gctx);
    } catch (...) {}
    return m;
}

} // namespace

void auto_tune_system_with_profile(
    const SystemProfile& sys,
    BackendConfig& backend,
    GenParams& params,
    const ExplicitFlags& flags,
    bool verbose,
    const ModelMetaHint* model_hint
) {
    ModelMeta meta;
    if (model_hint) {
        meta.model_bytes                 = model_hint->model_bytes;
        meta.cpu_overridden_tensor_bytes = model_hint->cpu_overridden_tensor_bytes;
        meta.mmproj_bytes                = model_hint->mmproj_bytes;
        meta.draft_model_bytes           = model_hint->draft_model_bytes;
        meta.nextn_predict_layers        = model_hint->nextn_predict_layers;
        meta.n_layer_all                 = model_hint->n_layer_all;
        meta.n_head_kv                   = model_hint->n_head_kv;
        meta.key_length                  = model_hint->key_length;
        meta.full_attention_interval     = model_hint->full_attention_interval;
        meta.train_ctx_len               = model_hint->train_ctx_len;
        meta.embd                        = model_hint->embd;
        meta.n_vocab                     = model_hint->n_vocab;
        meta.ssm_state_size              = model_hint->ssm_state_size;
        meta.ssm_time_step_rank          = model_hint->ssm_time_step_rank;
        meta.model_arch                  = model_hint->model_arch;
    } else {
        meta = inspect_model_meta(backend.model_path, backend, flags, params.speculative.draft_model_path);
    }

    const size_t gpu_model_bytes = (meta.model_bytes > meta.cpu_overridden_tensor_bytes)
        ? (meta.model_bytes - meta.cpu_overridden_tensor_bytes)
        : 0ULL;

    // Multimodal projector VRAM footprint (--mmproj / --no-mmproj-offload)
    const bool has_mmproj = (!backend.mmproj_path.empty() || meta.mmproj_bytes > 0) && !backend.no_mmproj;
    size_t mmproj_vram_reserve = (has_mmproj && backend.mmproj_use_gpu && meta.mmproj_bytes > 0)
        ? (meta.mmproj_bytes + (256ULL << 20))
        : 0ULL;

    // Strictly opt-in speculative draft & MTP reservation (0 bytes unless explicitly requested)
    size_t draft_vram_reserve = 0ULL;
    const bool has_draft_model = params.speculative.is_enabled() &&
        (!params.speculative.draft_model_path.empty() || meta.draft_model_bytes > 0);

    // RAM cache cap accounting (--cache-ram)
    bool cache_ram_clamped = false;
    if (flags.cache_ram_mib && backend.cache_ram_mib > 0 && sys.free_ram_bytes > 0) {
        const size_t safe_ram_mib = static_cast<size_t>(
            (static_cast<double>(sys.free_ram_bytes) * 0.70) / static_cast<double>(1024ULL * 1024ULL));
        if (static_cast<size_t>(backend.cache_ram_mib) > safe_ram_mib && safe_ram_mib > 0) {
            backend.cache_ram_mib = static_cast<int32_t>(safe_ram_mib);
            cache_ram_clamped = true;
        }
    }

    // Opt-in MTP synchronization (never enabled automatically)
    if (backend.enable_mtp || params.enable_mtp) {
        backend.enable_mtp = true;
        params.enable_mtp = true;
        if (meta.nextn_predict_layers > 0) {
            if (!flags.nextn && backend.nextn <= 0) {
                backend.nextn = meta.nextn_predict_layers;
                params.nextn = meta.nextn_predict_layers;
            } else if (backend.nextn > meta.nextn_predict_layers) {
                backend.nextn = meta.nextn_predict_layers;
                params.nextn = meta.nextn_predict_layers;
            }
        }
    } else {
        backend.enable_mtp = false;
        params.enable_mtp = false;
        backend.nextn = 0;
        params.nextn = 0;
    }

    if (meta.key_length == 0 && meta.embd > 0 && meta.n_head > 0) {
        meta.key_length = static_cast<int>(meta.embd / meta.n_head);
    }
    if (meta.n_layer_all <= 0) {
        meta.n_layer_all = std::clamp(static_cast<int>(meta.model_bytes / (240ULL * 1024 * 1024)), 24, 80);
    }
    if (meta.n_head_kv <= 0) meta.n_head_kv = 8;
    if (meta.key_length <= 0) meta.key_length = 128;
    if (meta.full_attention_interval <= 0) meta.full_attention_interval = 1;
    if (meta.embd == 0) meta.embd = 4096;
    if (meta.n_vocab == 0) meta.n_vocab = 151936;

    const int num_attn_layers = (meta.full_attention_interval > 0)
        ? std::max(1, meta.n_layer_all / meta.full_attention_interval)
        : meta.n_layer_all;
    const int recurrent_layers = std::max(0, meta.n_layer_all - num_attn_layers);
    const int seq_count = std::max(1, backend.n_seq_max);
    const size_t kv_elems_per_token =
        static_cast<size_t>(num_attn_layers) * 2ULL * meta.n_head_kv * meta.key_length * static_cast<size_t>(seq_count);

    // 1. Gather hardware specs per GPU
    std::vector<GpuDeviceSpec> gpus;
    normalize_profile_gpus(sys, gpus);
    const int gpu_count = static_cast<int>(gpus.size());

    double min_vram_bw_gbps = 1e9;
    double min_fp16_tflops = 1e9;
    int    min_sm_count = 1024;
    double max_host_latency_us = 10.0;
    bool   any_wddm = false;

    std::vector<size_t> gpu_headroom(gpu_count, 0);
    std::vector<size_t> gpu_usable(gpu_count, 0);
    size_t usable_vram = 0;

    for (int g = 0; g < gpu_count; ++g) {
        const auto& dev = gpus[g];
        const size_t total_b = dev.total_vram_bytes > 0 ? dev.total_vram_bytes : dev.free_vram_bytes;
        const size_t free_b  = dev.free_vram_bytes > 0 ? dev.free_vram_bytes : total_b;

        const size_t base_reserve = dev.is_display_gpu
            ? (dev.is_wddm ? (384ULL << 20) : (192ULL << 20))
            : (128ULL << 20);
        const size_t frac_reserve = static_cast<size_t>(static_cast<double>(total_b) * (dev.is_display_gpu ? 0.06 : 0.03));
        gpu_headroom[g] = std::clamp(base_reserve + frac_reserve, size_t(256ULL << 20), size_t(2048ULL << 20));
        gpu_usable[g] = (free_b > gpu_headroom[g]) ? (free_b - gpu_headroom[g]) : (free_b / 2);
        usable_vram += gpu_usable[g];

        min_vram_bw_gbps = std::min(min_vram_bw_gbps, std::max(40.0, dev.effective_vram_bw_gbps()));
        min_fp16_tflops  = std::min(min_fp16_tflops,  std::max(4.0,  dev.peak_fp16_tflops));
        if (dev.sm_count > 0) min_sm_count = std::min(min_sm_count, dev.sm_count);
        if (dev.host_latency_us > 0.0) max_host_latency_us = std::max(max_host_latency_us, dev.host_latency_us);
        if (dev.is_wddm) any_wddm = true;
    }
    if (gpu_count == 0) {
        min_vram_bw_gbps = 50.0;
        min_fp16_tflops = 1.0;
        min_sm_count = 0;
    }

    double min_peer_bw_gbps = 12.0;
    double max_peer_latency_us = max_host_latency_us * 2.0;
    bool all_peers_nvlink = (gpu_count >= 2 && !sys.peer_links.empty());
    bool all_peers_p2p = (gpu_count >= 2 && !sys.peer_links.empty());
    if (!sys.peer_links.empty()) {
        min_peer_bw_gbps = 1e9;
        max_peer_latency_us = 0.0;
        for (const auto& lk : sys.peer_links) {
            min_peer_bw_gbps = std::min(min_peer_bw_gbps, std::max(1.0, lk.bw_gbps));
            max_peer_latency_us = std::max(max_peer_latency_us, std::max(0.5, lk.latency_us));
            if (!lk.is_nvlink) all_peers_nvlink = false;
            if (!lk.p2p_access) all_peers_p2p = false;
        }
    } else if (gpu_count >= 2) {
        double min_host_bw = 1e9;
        for (const auto& dev : gpus) {
            if (dev.h2d_bw_gbps > 0.0) min_host_bw = std::min(min_host_bw, dev.h2d_bw_gbps);
            if (dev.d2h_bw_gbps > 0.0) min_host_bw = std::min(min_host_bw, dev.d2h_bw_gbps);
        }
        if (min_host_bw < 1e8) min_peer_bw_gbps = min_host_bw * 0.85;
        all_peers_nvlink = false;
        all_peers_p2p = false;
    }

    // 2. Generation defaults (sparse wave width & steps from ridge point)
    if (!flags.diffusion_steps) {
        params.diffusion_steps = 3;
    }
    const double ridge_flops_per_byte = (min_fp16_tflops * 1000.0) / std::max(50.0, min_vram_bw_gbps);
    if (!flags.block_size && !flags.sparse_blocks && gpu_count > 0) {
        // 4-bit weights perform 4*W FLOPs per byte loaded: if ridge > 240, W=8 sits inside BW regime
        params.block_size = 4;
        params.sparse_blocks = (ridge_flops_per_byte >= 240.0) ? 2 : 1;
    }

    // Draft model opt-in accounting: auto-offload to GPU only if residual VRAM permits
    if (has_draft_model && meta.draft_model_bytes > 0) {
        const size_t draft_est = meta.draft_model_bytes + (128ULL << 20);
        if (params.speculative.draft_gpu_layers == 0) {
            draft_vram_reserve = 0ULL;
        } else if (usable_vram > gpu_model_bytes + mmproj_vram_reserve + draft_est + (1536ULL << 20)) {
            draft_vram_reserve = draft_est;
            if (!flags.draft_gpu_layers) params.speculative.draft_gpu_layers = 999;
        } else {
            if (!flags.draft_gpu_layers) params.speculative.draft_gpu_layers = 0;
            draft_vram_reserve = (flags.draft_gpu_layers && params.speculative.draft_gpu_layers > 0) ? draft_est : 0ULL;
        }
    }

    // 3. Context Size Tuning (uses gpu_model_bytes minus CPU-pinned -ot/-ncmoe/-cmoe tensors)
    const size_t base_gpu_weights = gpu_model_bytes + mmproj_vram_reserve + draft_vram_reserve;
    if (!flags.n_ctx) {
        if (meta.train_ctx_len > 0 && meta.train_ctx_len < 4096) {
            backend.n_ctx = static_cast<int32_t>(meta.train_ctx_len);
        } else if (usable_vram > base_gpu_weights + (8ULL << 30)) {
            backend.n_ctx = 16384;
        } else if (usable_vram > base_gpu_weights + (4ULL << 30)) {
            backend.n_ctx = 8192;
        } else if (usable_vram > base_gpu_weights + (1536ULL << 20)) {
            backend.n_ctx = 4096;
        } else {
            backend.n_ctx = 2048;
        }
    }

    // 4. Analytical Scratch Footprint & Micro-batch Scaling
    const uint32_t s_v = (meta.ssm_state_size > 0) ? meta.ssm_state_size : 128u;
    const uint32_t h_v = (meta.ssm_time_step_rank > 0) ? meta.ssm_time_step_rank : 32u;
    const size_t recurrent_state_bytes = (recurrent_layers > 0)
        ? static_cast<size_t>(recurrent_layers) * h_v * s_v * s_v * sizeof(float) * 4ULL
        : 0ULL;
    const size_t logits_buf_bytes = static_cast<size_t>(meta.n_vocab) * 64ULL * sizeof(float);
    const size_t mtp_buf_bytes = backend.enable_mtp
        ? static_cast<size_t>(std::max(64, backend.n_ubatch)) * meta.embd * sizeof(float)
        : 0ULL;

    const int ctx = std::max(128, backend.n_ctx);
    const size_t kv_bytes_f16  = backend.no_kv_offload ? 0ULL : static_cast<size_t>(ctx * kv_elems_per_token * 2.0);
    const size_t kv_bytes_q8_0 = backend.no_kv_offload ? 0ULL : static_cast<size_t>(ctx * kv_elems_per_token * 1.0625);
    const size_t preliminary_scratch = recurrent_state_bytes + logits_buf_bytes + mtp_buf_bytes + (256ULL << 20);

    // 5. KV Cache Quantization Cascade
    bool kv_auto_quantized = false;
    if (!flags.cache_type_k && !flags.cache_type_v) {
        if (base_gpu_weights + kv_bytes_f16 + preliminary_scratch <= usable_vram) {
            backend.cache_type_k = "f16";
            backend.cache_type_v = "f16";
        } else if (base_gpu_weights + kv_bytes_q8_0 + preliminary_scratch <= usable_vram) {
            backend.cache_type_k = "q8_0";
            backend.cache_type_v = "q8_0";
            backend.flash_attn = true;
            kv_auto_quantized = true;
        } else {
            backend.cache_type_k = "q4_0";
            backend.cache_type_v = "q4_0";
            backend.flash_attn = true;
            kv_auto_quantized = true;
        }
    }

    double bpe = 2.0;
    if (backend.cache_type_k == "q8_0" || backend.cache_type_v == "q8_0") bpe = 1.0625;
    else if (backend.cache_type_k == "q4_0" || backend.cache_type_v == "q4_0" ||
             backend.cache_type_k == "q4_1" || backend.cache_type_v == "q4_1" ||
             backend.cache_type_k == "iq4_nl" || backend.cache_type_v == "iq4_nl") bpe = 0.5625;
    const size_t selected_kv_bytes = static_cast<size_t>(ctx * kv_elems_per_token * bpe);
    const size_t kv_vram_bytes = backend.no_kv_offload ? 0ULL : selected_kv_bytes;

    // Auto-fallback mmproj to CPU if tight VRAM and user didn't force GPU offload
    if (mmproj_vram_reserve > 0 && !flags.mmproj_offload &&
        gpu_model_bytes + kv_vram_bytes + preliminary_scratch + mmproj_vram_reserve > usable_vram) {
        backend.mmproj_use_gpu = false;
        mmproj_vram_reserve = 0ULL;
    }

    // Scale n_ubatch and n_batch dynamically from free VRAM headroom & compute TFLOPS
    const size_t total_fixed_gpu = gpu_model_bytes + kv_vram_bytes + mmproj_vram_reserve + draft_vram_reserve;
    const size_t vram_slack = (usable_vram > total_fixed_gpu)
        ? (usable_vram - total_fixed_gpu)
        : 0ULL;
    const size_t slack_per_gpu = (gpu_count > 0) ? (vram_slack / static_cast<size_t>(gpu_count)) : 0ULL;

    if (!flags.n_ubatch) {
        if (gpu_count == 0) {
            backend.n_ubatch = std::min(backend.n_ubatch, 512);
        } else if (slack_per_gpu >= (6ULL << 30) && min_fp16_tflops >= 80.0) {
            backend.n_ubatch = 512;
        } else if (slack_per_gpu >= (3ULL << 30) && min_fp16_tflops >= 35.0) {
            backend.n_ubatch = 256;
        } else if (slack_per_gpu >= (1ULL << 30)) {
            backend.n_ubatch = 128;
        } else {
            backend.n_ubatch = 64;
        }
    }
    if (!flags.n_batch) {
        backend.n_batch = std::clamp(backend.n_ubatch * 4, 256, std::min(2048, ctx));
    }

    const size_t compute_graph_bytes =
        static_cast<size_t>(std::max(64, backend.n_ubatch)) * static_cast<size_t>(meta.embd) * sizeof(float) * 16ULL +
        (192ULL << 20);
    const size_t scratch_bytes = recurrent_state_bytes + logits_buf_bytes + mtp_buf_bytes + compute_graph_bytes;

    // 6. GPU Layer Allocation & Overflow Protection
    const size_t total_vram_needed = gpu_model_bytes + kv_vram_bytes + mmproj_vram_reserve + draft_vram_reserve + scratch_bytes;
    bool layers_clamped = false;

    if (gpu_count > 0 && usable_vram > 0) {
        if (total_vram_needed <= usable_vram) {
            if (!flags.n_gpu_layers) {
                backend.n_gpu_layers = 999;
            }
        } else {
            size_t vram_for_weights = 0;
            const size_t fixed_non_layer = kv_vram_bytes + mmproj_vram_reserve + draft_vram_reserve + scratch_bytes;
            if (usable_vram > fixed_non_layer) {
                vram_for_weights = usable_vram - fixed_non_layer;
            }
            const size_t effective_model_bytes = gpu_model_bytes > 0 ? gpu_model_bytes : meta.model_bytes;
            const size_t bytes_per_layer = (meta.n_layer_all > 0 && effective_model_bytes > 0)
                ? (effective_model_bytes / static_cast<size_t>(meta.n_layer_all))
                : (240ULL * 1024 * 1024);
            int safe_layers = static_cast<int>(vram_for_weights / std::max<size_t>(1, bytes_per_layer));
            safe_layers = std::clamp(safe_layers, 0, meta.n_layer_all);

            if (!flags.n_gpu_layers) {
                backend.n_gpu_layers = safe_layers;
            } else if (backend.n_gpu_layers > safe_layers) {
                std::cerr << "[Auto-Tuning] WARNING: Explicit n_gpu_layers=" << backend.n_gpu_layers
                          << " with n_ctx=" << backend.n_ctx << " exceeds physical GPU VRAM. Auto-clamping to "
                          << safe_layers << " layers to prevent CUDA Out-Of-Memory crash.\n";
                backend.n_gpu_layers = safe_layers;
                layers_clamped = true;
            }
        }
    } else {
        backend.n_gpu_layers = 0;
    }

    // 7. Flash Attention
    if (!flags.flash_attn) {
        backend.flash_attn = (gpu_count > 0 && backend.n_gpu_layers > 0);
    }

    // 8. Analytical Multi-GPU Split Mode & General N-GPU Layer Balancing
    double est_tp_ms = 0.0;
    double est_layer_ms = 0.0;
    bool tp_cost_evaluated = false;

    if (!flags.split_mode) {
        if (gpu_count > 1 && backend.n_gpu_layers > 0) {
            bool can_tensor_split = (backend.n_gpu_layers >= 999) &&
                                    !meta.model_arch.empty() &&
                                    llama_arch_name_supports_sm_tensor(meta.model_arch.c_str());

            if (can_tensor_split) {
                // Physical VRAM balance across GPUs: TP replicates norms/KV scalars and shards equal layers
                size_t min_u = gpu_usable[0];
                for (int g = 1; g < gpu_count; ++g) min_u = std::min(min_u, gpu_usable[g]);
                const size_t tp_budget = static_cast<size_t>(0.92 * static_cast<double>(min_u) * gpu_count);
                if (total_vram_needed > tp_budget) {
                    can_tensor_split = false;
                }
            }

            if (can_tensor_split && gpu_model_bytes > 0) {
                // Analytical PCIe/NVLink Bandwidth-vs-Compute Cost Model
                tp_cost_evaluated = true;
                const int w_sparse = std::max(1, params.block_size * params.sparse_blocks);
                const size_t ar_bytes = static_cast<size_t>(w_sparse) * meta.embd * 2ULL; // BF16 wire
                const double t_weight_1gpu_ms = ((static_cast<double>(gpu_model_bytes) / 1e9) /
                                                 std::max(40.0, min_vram_bw_gbps)) * 1000.0;
                const double t_weight_tp_ms = t_weight_1gpu_ms / static_cast<double>(gpu_count);
                const double t_ar_ms = (2.0 * meta.n_layer_all) *
                    ((static_cast<double>(ar_bytes) / (std::max(1.0, min_peer_bw_gbps) * 1e6)) +
                     (max_peer_latency_us * 1e-3));

                est_layer_ms = t_weight_1gpu_ms;
                est_tp_ms    = t_weight_tp_ms + t_ar_ms;
                if (est_tp_ms >= 0.95 * est_layer_ms) {
                    can_tensor_split = false;
                }
            }

            backend.split_mode = can_tensor_split ? 3 : 1;
            backend.split_auto = true;
        } else {
            backend.split_mode = 0;
        }
    }

    if (!flags.tensor_split && gpu_count >= 2 && backend.split_mode == 1) {
        // Generalized N-GPU Layer Split proportional to usable VRAM after reserving exact output footprint on last GPU
        const size_t lm_head_bytes = static_cast<size_t>(meta.n_vocab) * meta.embd / 2ULL; // Q4/Q8 average estimate
        const size_t output_reserve = std::max<size_t>(256ULL << 20, lm_head_bytes + logits_buf_bytes + recurrent_state_bytes);

        std::vector<double> eff_vram(gpu_count, 1.0);
        double sum_eff = 0.0;
        for (int g = 0; g < gpu_count; ++g) {
            size_t cap = gpu_usable[g];
            if (g == gpu_count - 1) {
                const size_t max_deduct = static_cast<size_t>(static_cast<double>(cap) * 0.45);
                const size_t deduct = std::min(output_reserve, max_deduct);
                cap = (cap > deduct) ? (cap - deduct) : (cap / 2);
            }
            eff_vram[g] = static_cast<double>(std::max<size_t>(cap, 1));
            sum_eff += eff_vram[g];
        }
        std::string split_s;
        int pct_rem = 100;
        for (int g = 0; g < gpu_count; ++g) {
            int share = (g + 1 < gpu_count)
                ? std::clamp(static_cast<int>(std::round((eff_vram[g] / sum_eff) * 100.0)), 1, pct_rem - (gpu_count - 1 - g))
                : std::max(1, pct_rem);
            pct_rem -= share;
            if (g > 0) split_s += ",";
            split_s += std::to_string(share);
        }
        backend.tensor_split_str = split_s;
    }

    // 9. CPU Thread Scaling
    if (!flags.n_threads) {
        if (backend.n_gpu_layers >= 999) {
            backend.n_threads = std::clamp(std::max(2, gpu_count * 2), 2, std::max(2, std::min(8, sys.cpu_threads / 2)));
        } else {
            backend.n_threads = std::max(1, sys.cpu_threads / 2);
        }
    }
    if (!flags.n_threads_batch) {
        backend.n_threads_batch = backend.n_threads;
    }

    // 10. Hardware-Driven DeltaLog Budget & Checkpoints
    const float deltalog_vram_frac = (gpu_count == 0 || any_wddm)
        ? ((gpu_count > 0 && gpu_usable[0] < (2ULL << 30)) ? 0.50f : 0.60f)
        : 0.72f;

    if (!flags.deltalog_checkpoints && params.deltalog_checkpoints <= 0) {
        if (gpu_count > 0 && backend.n_gpu_layers > 0 && usable_vram > total_vram_needed) {
            const size_t headroom_per_gpu = (usable_vram - total_vram_needed) / static_cast<size_t>(gpu_count);
            const size_t chk_bytes_per_gpu = (recurrent_layers > 0)
                ? (static_cast<size_t>(recurrent_layers) * h_v * s_v * s_v * sizeof(uint16_t)) / static_cast<size_t>(gpu_count)
                : (64ULL << 20);
            const size_t dl_budget = static_cast<size_t>(static_cast<double>(headroom_per_gpu) * deltalog_vram_frac);
            const int ideal_chk = (min_vram_bw_gbps >= 900.0) ? 6 : (min_vram_bw_gbps >= 500.0 ? 8 : 12);
            const int max_fit_chk = (chk_bytes_per_gpu > 0)
                ? static_cast<int>((dl_budget / 2) / chk_bytes_per_gpu)
                : ideal_chk;
            params.deltalog_checkpoints = std::clamp(std::min(ideal_chk, max_fit_chk), 2, 16);
        } else {
            params.deltalog_checkpoints = 2;
        }
    }

    // 11. Populate ggml_cuda_tuning_config (pushes hardware telemetry into ggml-cuda)
    ggml_cuda_tuning_config& ct = backend.cuda_tuning;
    ct = ggml_cuda_tuning_config{};
    ct.struct_size             = sizeof(ggml_cuda_tuning_config);
    ct.deltalog_vram_fraction  = deltalog_vram_frac;
    ct.ar_kernel_blocks        = (min_sm_count > 0) ? std::clamp(min_sm_count / 4, 4, 32) : 8;
    ct.ar_copy_chunk_min_bytes = align_pow2_clamp(min_peer_bw_gbps * 50.0 * 1024.0,  256ULL << 10, 2ULL << 20);
    ct.ar_copy_chunk_max_bytes = align_pow2_clamp(min_peer_bw_gbps * 200.0 * 1024.0, 1ULL << 20,   8ULL << 20);
    if (ct.ar_copy_chunk_max_bytes < ct.ar_copy_chunk_min_bytes) {
        ct.ar_copy_chunk_max_bytes = ct.ar_copy_chunk_min_bytes;
    }
    ct.ar_copy_threshold_bytes = align_pow2_clamp(min_peer_bw_gbps * 64.0 * 1024.0, 512ULL << 10, 4ULL << 20);
    ct.ar_bf16_threshold_bytes = all_peers_nvlink ? 65536ULL : 1ULL;
    ct.ar_prefer_p2p           = (all_peers_p2p && all_peers_nvlink) ? 1 : 0;

    for (int g = 0; g < std::min(gpu_count, GGML_CUDA_MAX_DEVICES); ++g) {
        if (gpus[g].cc() >= 800 && gpus[g].persisting_l2_max_bytes > 0) {
            size_t cap = gpus[g].access_policy_max_window_bytes > 0
                ? gpus[g].access_policy_max_window_bytes
                : gpus[g].persisting_l2_max_bytes;
            size_t tgt = std::clamp(gpus[g].persisting_l2_max_bytes / 2, size_t(1ULL << 20), size_t(48ULL << 20));
            ct.l2_persist_target_bytes[g] = std::min(tgt, cap);
        } else {
            ct.l2_persist_target_bytes[g] = 0;
        }
    }

    ct.enable_smem_spilling = 1;
    if (!backend.cond_graph_loop) {
        ct.enable_cond_graph_loop = 0;
    } else if (backend.split_mode == 3 && gpu_count >= 2) {
        ct.enable_cond_graph_loop = 2;
    } else if (gpu_count >= 1 && backend.n_gpu_layers >= 999) {
        ct.enable_cond_graph_loop = 1;
    } else {
        ct.enable_cond_graph_loop = 0;
    }
    ct.graph_burst_iters   = any_wddm ? 8 : 16;
    ct.use_async_host_pool = 1;

    if (verbose) {
        std::cerr << "\n================================================================================\n"
                  << " [Auto-Tuning] Native Diffusion Engine Boot Diagnostics\n"
                  << "================================================================================\n"
                  << " OS: " << sys.os_name << " | CPU Threads: " << sys.cpu_threads
                  << " | System RAM: " << (sys.total_ram_bytes / (1024 * 1024 * 1024)) << " GB";
        if (sys.cuda_driver_version > 0) {
            std::cerr << " | CUDA Driver: " << (sys.cuda_driver_version / 1000) << "." << ((sys.cuda_driver_version % 1000) / 10);
        }
        std::cerr << "\n";
        if (gpu_count > 0) {
            std::cerr << " Detected GPU(s): " << gpu_count << "x " << (gpus[0].name.empty() ? sys.primary_gpu_name : gpus[0].name)
                      << " (sm_" << gpus[0].cc_major << gpus[0].cc_minor
                      << ", " << gpus[0].sm_count << " SMs"
                      << ", Core " << (gpus[0].core_clock_khz / 1000) << " MHz"
                      << ", VRAM BW " << std::fixed << std::setprecision(1) << gpus[0].effective_vram_bw_gbps() << " GB/s"
                      << (gpus[0].h2d_bw_gbps > 0.0 ? (", H2D " + std::to_string(static_cast<int>(gpus[0].h2d_bw_gbps + 0.5)) + " GB/s") : "")
                      << (gpus[0].bench_from_cache ? " [cached]" : "") << ")\n"
                      << " VRAM Summary: Total " << (sys.total_vram_bytes / (1024 * 1024)) << " MB"
                      << ", Free " << (sys.free_vram_bytes / (1024 * 1024)) << " MB\n";
            if (!sys.peer_links.empty()) {
                std::cerr << " Interconnect (0<->1): " << (sys.peer_links[0].is_nvlink ? "NVLink" : (sys.peer_links[0].p2p_access ? "PCIe P2P" : "PCIe Host-Bounce"))
                          << " (" << std::fixed << std::setprecision(1) << sys.peer_links[0].bw_gbps << " GB/s, "
                          << std::setprecision(1) << sys.peer_links[0].latency_us << " us lat)\n";
            }
        } else {
            std::cerr << " GPU: None detected -> CPU execution mode\n";
        }
        if (meta.model_bytes > 0) {
            std::cerr << " Model Weights: " << (meta.model_bytes / (1024 * 1024)) << " MB"
                      << " (" << meta.n_layer_all << " layers, " << num_attn_layers << " attn layers)\n";
            if (meta.cpu_overridden_tensor_bytes > 0) {
                std::cerr << "  - cpu_override: " << (meta.cpu_overridden_tensor_bytes / (1024 * 1024))
                          << " MB pinned to CPU (-ot/-cmoe/-ncmoe), GPU weights: "
                          << (gpu_model_bytes / (1024 * 1024)) << " MB\n";
            }
        }
        if (has_mmproj) {
            std::cerr << "  - mmproj:       " << (meta.mmproj_bytes / (1024 * 1024)) << " MB ("
                      << (backend.mmproj_use_gpu ? "GPU" : "CPU")
                      << (flags.mmproj_offload ? " [user]" : " [auto]") << ")\n";
        }
        if (has_draft_model) {
            std::cerr << "  - draft_model:  " << (meta.draft_model_bytes / (1024 * 1024)) << " MB ("
                      << "ngld=" << params.speculative.draft_gpu_layers << ")\n";
        }
        if (flags.cache_ram_mib) {
            std::cerr << "  - cache_ram:    " << backend.cache_ram_mib << " MiB"
                      << (cache_ram_clamped ? " [clamped to free RAM]" : " [user]") << "\n";
        }
        std::cerr << " Context & KV Cache:\n"
                  << "  - n_ctx:        " << backend.n_ctx << (flags.n_ctx ? " [user]" : " [auto]") << "\n"
                  << "  - cache_type_k: " << backend.cache_type_k << (flags.cache_type_k ? " [user]" : (kv_auto_quantized ? " [auto-quant]" : " [auto]")) << "\n"
                  << "  - cache_type_v: " << backend.cache_type_v << (flags.cache_type_v ? " [user]" : (kv_auto_quantized ? " [auto-quant]" : " [auto]")) << "\n"
                  << "  - est_kv_size:  " << (selected_kv_bytes / (1024 * 1024)) << " MB\n"
                  << " Configuration Applied:\n"
                  << "  - n_gpu_layers: " << backend.n_gpu_layers << (layers_clamped ? " [clamped]" : (flags.n_gpu_layers ? " [user]" : " [auto]")) << "\n"
                  << "  - split_mode:   "
                  << (backend.split_mode == 3 ? "tensor (multi-GPU TP)"
                    : backend.split_mode == 2 ? "row (multi-GPU)"
                    : backend.split_mode == 1 ? "layer (multi-GPU)" : "none")
                  << (flags.split_mode ? " [user]" : " [auto]");
        if (!backend.tensor_split_str.empty()) {
            std::cerr << " (split: " << backend.tensor_split_str << ")";
        }
        if (tp_cost_evaluated) {
            std::cerr << " [est TP " << std::fixed << std::setprecision(2) << est_tp_ms
                      << " ms vs Layer " << est_layer_ms << " ms]";
        }
        std::cerr << "\n"
                  << "  - flash_attn:   " << (backend.flash_attn ? "on" : "off") << (flags.flash_attn ? " [user]" : " [auto]") << "\n"
                  << "  - n_batch/ub:   " << backend.n_batch << " / " << backend.n_ubatch << "\n"
                  << "  - threads:      " << backend.n_threads << (flags.n_threads ? " [user]" : " [auto]") << "\n"
                  << "  - diff_steps:   " << params.diffusion_steps << " | sparse: " << params.sparse_blocks << "x" << params.block_size << "\n"
                  << "  - deltalog_chk: " << params.deltalog_checkpoints << " (budget " << std::setprecision(0) << (deltalog_vram_frac * 100.0f) << "%)\n"
                  << "  - cuda_tuning:  ar_blk=" << ct.ar_kernel_blocks
                  << ", ar_copy=" << (ct.ar_copy_threshold_bytes / 1024) << "KB"
                  << ", l2_persist=" << (gpu_count > 0 ? (ct.l2_persist_target_bytes[0] / 1024) : 0) << "KB"
                  << ", cond_graph=" << ct.enable_cond_graph_loop << "\n";
        if (backend.enable_mtp) {
            std::cerr << "  - enable_mtp:   on [user]\n";
        }
        std::cerr << "================================================================================\n\n";
        std::cerr.flush();
    }
}

void auto_tune_system(
    BackendConfig& backend,
    GenParams& params,
    const ExplicitFlags& flags,
    bool verbose
) {
    SystemProfile sys = detect_system_profile(backend.reprobe_hw);
    auto_tune_system_with_profile(sys, backend, params, flags, verbose);
}

} // namespace os
} // namespace diffusion

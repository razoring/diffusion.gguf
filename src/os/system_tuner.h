#pragma once

#include "diffusion/engine.h"
#include "llama/backend_llama.h"
#include <string>
#include <vector>

namespace diffusion {
namespace os {

enum class GpuVendor : int32_t {
    NONE   = 0,
    NVIDIA = 1,
    AMD    = 2,
    APPLE  = 3,
    INTEL  = 4,
    OTHER  = 5
};

struct GpuDeviceSpec {
    int32_t     device_index = 0;
    GpuVendor   vendor = GpuVendor::NONE;
    std::string name;
    std::string uuid;
    std::string pci_bus_id;

    int32_t cc_major = 0;
    int32_t cc_minor = 0;
    int32_t cc() const { return cc_major * 100 + cc_minor * 10; }

    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
    size_t l2_cache_bytes = 0;
    size_t persisting_l2_max_bytes = 0;
    size_t access_policy_max_window_bytes = 0;
    size_t shared_mem_per_sm_bytes = 0;
    int32_t regs_per_sm = 0;

    int32_t sm_count = 0;
    int32_t core_clock_khz = 0;
    int32_t mem_clock_khz = 0;
    int32_t mem_bus_width_bits = 0;
    double  peak_vram_bw_gbps = 0.0;
    double  measured_vram_bw_gbps = 0.0;
    double  peak_fp16_tflops = 0.0;
    bool    is_wddm = false;
    bool    is_display_gpu = false;

    double  h2d_bw_gbps = 0.0;
    double  d2h_bw_gbps = 0.0;
    double  host_latency_us = 0.0;
    bool    bench_from_cache = false;

    double effective_vram_bw_gbps() const {
        return measured_vram_bw_gbps > 0.0 ? measured_vram_bw_gbps : peak_vram_bw_gbps;
    }
};

struct GpuPeerLink {
    int32_t src_dev = 0;
    int32_t dst_dev = 0;
    bool    p2p_access = false;
    bool    p2p_native_atomic = false;
    bool    is_nvlink = false;
    double  bw_gbps = 0.0;
    double  latency_us = 0.0;
};

struct SystemProfile {
    std::string os_name;
    int cpu_threads = 4;
    size_t total_ram_bytes = 0;
    size_t free_ram_bytes = 0;

    int32_t cuda_driver_version = 0;
    int gpu_count = 0;
    std::string primary_gpu_name;
    size_t primary_gpu_vram_bytes = 0;
    size_t primary_gpu_free_vram_bytes = 0;
    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
    std::vector<size_t> gpu_total_vram_bytes;
    std::vector<size_t> gpu_free_vram_bytes;

    std::vector<GpuDeviceSpec> gpus;
    std::vector<GpuPeerLink> peer_links;
};

// Probe operating system, CPU, RAM, and GPUs (running/loading cached ~10ms microbenchmark).
SystemProfile detect_system_profile(bool force_reprobe = false);

struct ExplicitFlags {
    bool n_gpu_layers = false;
    bool split_mode = false;
    bool main_gpu = false;
    bool tensor_split = false;
    bool flash_attn = false;
    bool n_threads = false;
    bool n_threads_batch = false;
    bool n_ctx = false;
    bool n_batch = false;
    bool n_ubatch = false;
    bool cache_type_k = false;
    bool cache_type_v = false;
    bool diffusion_steps = false;
    bool block_size = false;
    bool sparse_blocks = false;
    bool deltalog_checkpoints = false;
    bool enable_mtp = false;
    bool nextn = false;
    bool mtp_vocab_limit = false;
    bool cond_graph = false;
    bool use_mmap = false;
    bool use_direct_io = false;
    bool use_extra_bufts = false;
    bool no_host = false;
    bool override_tensor = false;
    bool cpu_moe = false;
    bool n_cpu_moe = false;
    bool cache_ram_mib = false;
    bool mmproj = false;
    bool mmproj_offload = false;
    bool draft_gpu_layers = false;
    bool draft_ctx_size = false;
    bool draft_cache_type_k = false;
    bool draft_cache_type_v = false;
    bool draft_max = false;
    bool draft_min = false;
    bool draft_p_min = false;
    bool draft_margin_min = false;
    bool spec_type = false;
    bool spec_adl = false;
    bool spec_cps = false;
    bool spec_tree = false;
    bool spec_suffix = false;
    bool spec_verify_max = false;
    bool jinja = false;
    bool reasoning = false;
    bool reasoning_format = false;
    bool no_kv_offload = false;
    bool no_warmup = false;
};

struct ModelMetaHint {
    size_t   model_bytes = 0;
    int      n_layer_all = 0;
    int      n_head_kv = 0;
    int      key_length = 0;
    int      full_attention_interval = 1;
    uint32_t train_ctx_len = 0;
    uint32_t embd = 0;
    uint32_t n_vocab = 0;
    uint32_t ssm_state_size = 0;
    uint32_t ssm_time_step_rank = 0;
    uint32_t hc_mult = 1;
    uint32_t indexer_head_size = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    size_t   moe_exps_bytes = 0;
    size_t   ple_table_bytes = 0;
    size_t   cpu_overridden_tensor_bytes = 0;
    size_t   mmproj_bytes = 0;
    size_t   draft_model_bytes = 0;
    int      nextn_predict_layers = 0;
    std::string model_arch;

    // Optional draft GGUF metadata (only inspected when speculative decoding is explicitly opted in)
    std::string draft_arch;
    int      draft_n_layer = 0;
    int      draft_n_head_kv = 0;
    int      draft_key_length = 0;
    int      draft_block_size = 0;
    int      draft_n_extract_layers = 0;
    bool     draft_has_dflash2_conv = false;
    bool     draft_has_dflash2_selector = false;
};

// Inspect GGUF metadata (or model_hint) to tune BackendConfig, GenParams, and CUDA runtime config.
void auto_tune_system_with_profile(
    const SystemProfile& sys,
    BackendConfig& backend,
    GenParams& params,
    const ExplicitFlags& flags,
    bool verbose = true,
    const ModelMetaHint* model_hint = nullptr
);

// Detect hardware profile and automatically adjust BackendConfig and GenParams.
void auto_tune_system(
    BackendConfig& backend,
    GenParams& params,
    const ExplicitFlags& flags,
    bool verbose = true
);

// Helper for cache path & unit tests
std::string get_hw_probe_cache_path();

} // namespace os
} // namespace diffusion

#include "os/system_tuner.h"
#include "ggml.h"
#include "gguf.h"
#include <cassert>
#include <chrono>
#include <filesystem>
#include <iostream>

using namespace diffusion;
using namespace diffusion::os;

static ModelMetaHint make_27b_hybrid_model() {
    ModelMetaHint m;
    m.model_bytes = 15ULL << 30;
    m.n_layer_all = 64;
    m.n_head_kv = 4;
    m.key_length = 256;
    m.full_attention_interval = 4;
    m.train_ctx_len = 262144;
    m.embd = 5120;
    m.n_vocab = 248320;
    m.ssm_state_size = 128;
    m.ssm_time_step_rank = 48;
    m.model_arch = "qwen35";
    return m;
}

static ModelMetaHint make_8b_model() {
    ModelMetaHint m;
    m.model_bytes = 4500ULL << 20;
    m.n_layer_all = 32;
    m.n_head_kv = 8;
    m.key_length = 128;
    m.full_attention_interval = 1;
    m.train_ctx_len = 131072;
    m.embd = 4096;
    m.n_vocab = 128256;
    m.model_arch = "llama";
    return m;
}

static GpuDeviceSpec make_gpu(
    int idx, const char* name, int major, int minor,
    size_t vram_gb, int sms, int core_mhz, double vram_bw, double tflops,
    size_t l2_mb, size_t persist_l2_mb, double pcie_gbps, double host_lat_us, bool wddm
) {
    GpuDeviceSpec g{};
    g.device_index = idx;
    g.vendor = GpuVendor::NVIDIA;
    g.name = name;
    g.cc_major = major;
    g.cc_minor = minor;
    g.total_vram_bytes = vram_gb * (1ULL << 30);
    g.free_vram_bytes = g.total_vram_bytes - (256ULL << 20);
    g.sm_count = sms;
    g.core_clock_khz = core_mhz * 1000;
    g.peak_vram_bw_gbps = vram_bw;
    g.measured_vram_bw_gbps = vram_bw;
    g.peak_fp16_tflops = tflops;
    g.l2_cache_bytes = l2_mb << 20;
    g.persisting_l2_max_bytes = persist_l2_mb << 20;
    g.access_policy_max_window_bytes = persist_l2_mb << 20;
    g.h2d_bw_gbps = pcie_gbps;
    g.d2h_bw_gbps = pcie_gbps;
    g.host_latency_us = host_lat_us;
    g.is_wddm = wddm;
    g.is_display_gpu = wddm && (idx == 0);
    return g;
}

int main() {
    // 1. Laptop 4 GB Turing GPU (sm_75, narrow bus) running 4.5 GB model -> overflows VRAM safely + auto KV quant
    {
        SystemProfile sys;
        sys.os_name = "Windows";
        sys.cpu_threads = 8;
        sys.gpus.push_back(make_gpu(0, "RTX 2050 Laptop", 7, 5, 4, 16, 1477, 112.0, 24.0, 1, 0, 10.0, 12.0, true));
        sys.gpu_count = 1;

        BackendConfig b;
        GenParams p;
        ExplicitFlags f;
        auto m = make_8b_model();
        auto_tune_system_with_profile(sys, b, p, f, false, &m);

        assert(b.n_gpu_layers < m.n_layer_all); // Partial offload, no OOM
        assert(b.cache_type_k == "q4_0");       // Tight VRAM forces Q4_0 KV
        assert(b.n_ubatch == 64);
        assert(p.sparse_blocks == 1);
        assert(b.cuda_tuning.l2_persist_target_bytes[0] == 0); // Turing has no Ampere L2 persist
        assert(b.cuda_tuning.enable_cond_graph_loop == 0);     // Partial offload cannot use whole-GPU graph loop
    }

    // 2. Single 12 GB Ampere GPU -> L2 persistence <= persisting_l2_max / 2, no AR/split
    {
        SystemProfile sys;
        sys.os_name = "Linux";
        sys.cpu_threads = 16;
        sys.gpus.push_back(make_gpu(0, "Generic 12GB Ampere", 8, 6, 12, 28, 1777, 360.0, 51.0, 3, 2, 12.0, 8.0, false));
        sys.gpu_count = 1;

        BackendConfig b;
        GenParams p;
        ExplicitFlags f;
        auto m = make_8b_model();
        auto_tune_system_with_profile(sys, b, p, f, false, &m);

        assert(b.n_gpu_layers == 999);
        assert(b.split_mode == 0);
        assert(b.cuda_tuning.l2_persist_target_bytes[0] == (1ULL << 20)); // half of 2 MB = 1 MB
        assert(b.cuda_tuning.enable_cond_graph_loop == 1);
    }

    // 3. Dual 16 GB GPUs bottlenecked on slow PCIe Gen3 x4 (2.5 GB/s, 30 us lat) running 15 GB 27B -> rejects TP, picks Layer Split!
    {
        SystemProfile sys;
        sys.os_name = "Windows";
        sys.cpu_threads = 16;
        sys.gpus.push_back(make_gpu(0, "GPU A", 8, 6, 16, 48, 1800, 500.0, 90.0, 4, 3, 2.5, 30.0, true));
        sys.gpus.push_back(make_gpu(1, "GPU B", 8, 6, 16, 48, 1800, 500.0, 90.0, 4, 3, 2.5, 30.0, true));
        sys.gpu_count = 2;
        GpuPeerLink lk{0, 1, false, false, false, 2.5, 45.0};
        sys.peer_links.push_back(lk);

        BackendConfig b;
        GenParams p;
        ExplicitFlags f;
        auto m = make_27b_hybrid_model();
        auto_tune_system_with_profile(sys, b, p, f, false, &m);

        assert(b.split_mode == 1); // Analytical PCIe model rejects TP on 2.5 GB/s x4 link!
        assert(!b.tensor_split_str.empty());
    }

    // 4. Dual 16 GB GPUs on fast PCIe Gen4 x16 (22 GB/s, 5 us lat) running 15 GB 27B -> picks Tensor Split!
    {
        SystemProfile sys;
        sys.os_name = "Linux";
        sys.cpu_threads = 32;
        sys.gpus.push_back(make_gpu(0, "GPU A", 8, 9, 16, 48, 2200, 320.0, 108.0, 16, 12, 24.0, 4.0, false));
        sys.gpus.push_back(make_gpu(1, "GPU B", 8, 9, 16, 48, 2200, 320.0, 108.0, 16, 12, 24.0, 4.0, false));
        sys.gpu_count = 2;
        GpuPeerLink lk{0, 1, false, false, false, 22.0, 5.0};
        sys.peer_links.push_back(lk);

        BackendConfig b;
        GenParams p;
        ExplicitFlags f;
        auto m = make_27b_hybrid_model();
        auto_tune_system_with_profile(sys, b, p, f, false, &m);

        assert(b.split_mode == 3); // TP wins analytically on 22 GB/s PCIe when VRAM BW = 320 GB/s
        assert(b.cuda_tuning.ar_kernel_blocks == 12); // 48 SMs / 4 = 12
        assert(b.cuda_tuning.ar_bf16_threshold_bytes == 1);
        assert(b.cuda_tuning.enable_cond_graph_loop == 2);
    }

    // 5. High-end Blackwell 32 GB GPU (sm_120, 1792 GB/s, 170 SMs, 96 MB L2) -> wide wave + large L2 persist + 6 checkpoints
    {
        SystemProfile sys;
        sys.os_name = "Linux";
        sys.cpu_threads = 32;
        sys.gpus.push_back(make_gpu(0, "Blackwell Workstation 32GB", 12, 0, 32, 170, 2400, 1792.0, 1670.0, 96, 64, 52.0, 3.0, false));
        sys.gpu_count = 1;

        BackendConfig b;
        GenParams p;
        ExplicitFlags f;
        auto m = make_27b_hybrid_model();
        auto_tune_system_with_profile(sys, b, p, f, false, &m);

        assert(b.n_gpu_layers == 999);
        assert(b.n_ubatch == 512);
        assert(p.sparse_blocks == 2); // High compute-to-BW ridge unlocks W_sparse=8
        assert(p.deltalog_checkpoints == 6); // 1792 GB/s replays quickly, saves VRAM
        assert(b.cuda_tuning.l2_persist_target_bytes[0] == (32ULL << 20)); // half of 64 MB
    }

    // 6. Dual 80 GB NVLink Datacenter H100 (sm_90, NVLink 450 GB/s) -> P2P enabled, BF16 threshold 64KB, 32 AR blocks
    {
        SystemProfile sys;
        sys.os_name = "Linux";
        sys.cpu_threads = 64;
        sys.gpus.push_back(make_gpu(0, "Datacenter 80GB A", 9, 0, 80, 132, 1830, 3350.0, 989.0, 50, 40, 55.0, 2.0, false));
        sys.gpus.push_back(make_gpu(1, "Datacenter 80GB B", 9, 0, 80, 132, 1830, 3350.0, 989.0, 50, 40, 55.0, 2.0, false));
        sys.gpu_count = 2;
        GpuPeerLink lk{0, 1, true, true, true, 450.0, 1.5};
        sys.peer_links.push_back(lk);

        BackendConfig b;
        GenParams p;
        ExplicitFlags f;
        auto m = make_27b_hybrid_model();
        auto_tune_system_with_profile(sys, b, p, f, false, &m);

        assert(b.split_mode == 3);
        assert(b.cuda_tuning.ar_kernel_blocks == 32); // clamp(132/4=33, 4, 32)
        assert(b.cuda_tuning.ar_bf16_threshold_bytes == 65536ULL);
        assert(b.cuda_tuning.ar_prefer_p2p == 1);
        assert(b.cuda_tuning.deltalog_vram_fraction > 0.70f);
    }

    // 7. CPU-only fallback (no GPU)
    {
        SystemProfile sys;
        sys.os_name = "Linux";
        sys.cpu_threads = 16;
        sys.gpu_count = 0;

        BackendConfig b;
        GenParams p;
        ExplicitFlags f;
        auto m = make_8b_model();
        auto_tune_system_with_profile(sys, b, p, f, false, &m);

        assert(b.n_gpu_layers == 0);
        assert(b.flash_attn == false);
        assert(b.cuda_tuning.enable_cond_graph_loop == 0);
    }

    // 8. Live hardware probe + cache speed verification
    {
        SystemProfile live1 = detect_system_profile(true); // cold microbenchmark
        auto t0 = std::chrono::steady_clock::now();
        SystemProfile live2 = detect_system_profile(false); // warm cached
        auto t1 = std::chrono::steady_clock::now();
        double warm_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "[test_system_tuner] live GPUs=" << live1.gpu_count
                  << ", warm_cache_ms=" << warm_ms << "\n";
        assert(live1.gpu_count == live2.gpu_count);
        if (live2.gpu_count > 0) {
            assert(live2.gpus[0].effective_vram_bw_gbps() > 0.0);
        }
    }

    // 9. Explicit flag adjustments (-ot / -ncmoe / --mmproj / -md) without auto-enabling CPU MoE or draft
    {
        SystemProfile sys;
        sys.os_name = "Linux";
        sys.cpu_threads = 16;
        sys.total_ram_bytes = 64ULL << 30;
        sys.free_ram_bytes = 48ULL << 30;
        sys.gpus.push_back(make_gpu(0, "Generic 12GB GPU", 8, 6, 12, 28, 1777, 360.0, 51.0, 3, 2, 12.0, 8.0, false));
        sys.gpu_count = 1;

        // Baseline 15 GB model with NO overrides -> partial offload on 12 GB GPU
        auto m = make_27b_hybrid_model();
        {
            BackendConfig b;
            GenParams p;
            ExplicitFlags f;
            auto_tune_system_with_profile(sys, b, p, f, false, &m);
            assert(b.n_gpu_layers < m.n_layer_all);
            assert(b.enable_mtp == false && p.speculative.is_enabled() == false);
        }

        // With explicit -ncmoe / -ot saving 7 GB -> full 100% GPU offload & higher context!
        {
            BackendConfig b;
            GenParams p;
            ExplicitFlags f;
            f.n_cpu_moe = true;
            b.n_cpu_moe = 32;
            auto m_ot = m;
            m_ot.cpu_overridden_tensor_bytes = 7ULL << 30;
            auto_tune_system_with_profile(sys, b, p, f, false, &m_ot);
            assert(b.n_gpu_layers >= m_ot.n_layer_all);
        }

        // Real GGUF tensor inspection for -ncmoe / -ot
        auto tmp_gguf = (std::filesystem::temp_directory_path() / "test_moe_tuner.gguf").string();
        {
            ggml_init_params gp = { 4ULL * 1024 * 1024, nullptr, true };
            ggml_context* gc = ggml_init(gp);
            gguf_context* gf = gguf_init_empty();
            gguf_set_val_str(gf, "general.architecture", "qwen35moe");
            gguf_set_val_u32(gf, "qwen35moe.block_count", 4);
            gguf_set_val_u32(gf, "qwen35moe.embedding_length", 64);
            gguf_set_val_u32(gf, "qwen35moe.attention.head_count", 4);
            gguf_set_val_u32(gf, "qwen35moe.attention.head_count_kv", 2);
            auto add_t = [&](const char* nm, int64_t n0, int64_t n1) {
                ggml_tensor* t = ggml_new_tensor_2d(gc, GGML_TYPE_F32, n0, n1);
                ggml_set_name(t, nm);
                gguf_add_tensor(gf, t);
            };
            add_t("blk.0.ffn_gate_exps.weight", 64, 64);
            add_t("blk.1.ffn_up_exps.weight", 64, 64);
            add_t("blk.0.attn_q.weight", 64, 64);
            assert(gguf_write_to_file(gf, tmp_gguf.c_str(), true));
            gguf_free(gf);
            ggml_free(gc);

            BackendConfig b;
            b.model_path = tmp_gguf;
            b.n_cpu_moe = 1;
            GenParams p;
            ExplicitFlags f;
            f.n_cpu_moe = true;
            auto_tune_system_with_profile(sys, b, p, f, false, nullptr);
            assert(b.n_gpu_layers >= 4);
            std::filesystem::remove(tmp_gguf);
        }

        // mmproj tight VRAM fallback + cache-ram clamp
        {
            BackendConfig b;
            GenParams p;
            ExplicitFlags f;
            f.cache_ram_mib = true;
            b.cache_ram_mib = 999999; // exceeds free RAM -> clamped
            b.mmproj_path = "fake.gguf";
            b.mmproj_use_gpu = true;
            auto m_tight = make_8b_model();
            m_tight.model_bytes = 9ULL << 30;
            m_tight.mmproj_bytes = 3ULL << 30;
            auto_tune_system_with_profile(sys, b, p, f, false, &m_tight);
            assert(b.cache_ram_mib < 999999);
            assert(b.mmproj_use_gpu == false); // Auto-fallback to CPU when mmproj won't fit
        }
    }

    // 10. Opt-in Speculative Decoding & MTP Autotuning (NEVER auto-enabled; multi-vendor NVIDIA/AMD/Apple)
    {
        // 10a. Model WITH nextn_predict_layers=1 and NO user opt-in -> MUST stay OFF!
        SystemProfile sys_nv;
        sys_nv.os_name = "Linux";
        sys_nv.cpu_threads = 32;
        sys_nv.gpus.push_back(make_gpu(0, "Blackwell 32GB", 12, 0, 32, 170, 2400, 1792.0, 1670.0, 96, 64, 52.0, 3.0, false));
        sys_nv.gpu_count = 1;

        auto m_qwen_mtp = make_27b_hybrid_model();
        m_qwen_mtp.nextn_predict_layers = 1;
        {
            BackendConfig b;
            GenParams p;
            ExplicitFlags f;
            auto_tune_system_with_profile(sys_nv, b, p, f, false, &m_qwen_mtp);
            assert(b.enable_mtp == false);
            assert(p.enable_mtp == false);
            assert(b.nextn == 0 && p.nextn == 0);
            assert(p.speculative.is_enabled() == false);
            assert(p.speculative.draft_max == 0);
        }

        // 10b. User opts into --enable-mtp on 1-head iterative MTP model -> autotuner chooses iterative rollout 3..4!
        {
            BackendConfig b;
            GenParams p;
            ExplicitFlags f;
            b.enable_mtp = true;
            p.enable_mtp = true;
            f.enable_mtp = true;
            auto_tune_system_with_profile(sys_nv, b, p, f, false, &m_qwen_mtp);
            assert(b.enable_mtp == true && p.enable_mtp == true);
            assert(b.nextn >= 3 && b.nextn <= 4); // Single-head iterative rollout unlocked!
            assert(p.nextn == b.nextn);
            assert(p.speculative.is_enabled() == false); // MUST NOT accidentally enable external speculator!
            assert(p.speculative.draft_margin_min > 0.0f);
        }

        // 10c. User explicitly sets --nextn 2 -> autotuner MUST NOT overwrite explicit user value!
        {
            BackendConfig b;
            GenParams p;
            ExplicitFlags f;
            b.enable_mtp = true; p.enable_mtp = true; f.enable_mtp = true;
            b.nextn = 2; p.nextn = 2; f.nextn = true;
            auto_tune_system_with_profile(sys_nv, b, p, f, false, &m_qwen_mtp);
            assert(b.nextn == 2 && p.nextn == 2);
        }

        // 10d. AMD ROCm / Vulkan GPU with opt-in DFlash2 draft model -> auto-detects draft-dflash, widens draft_max & wave!
        {
            SystemProfile sys_amd;
            sys_amd.os_name = "Linux";
            sys_amd.cpu_threads = 24;
            GpuDeviceSpec g = make_gpu(0, "AMD Radeon RX 7900 XTX", 0, 0, 24, 96, 2500, 960.0, 123.0, 96, 0, 24.0, 8.0, false);
            g.vendor = GpuVendor::AMD;
            sys_amd.gpus.push_back(g);
            sys_amd.gpu_count = 1;

            auto m_df2 = make_8b_model();
            m_df2.draft_model_bytes = 600ULL << 20;
            m_df2.draft_arch = "dflash";
            m_df2.draft_block_size = 16;
            m_df2.draft_n_extract_layers = 5;
            m_df2.draft_has_dflash2_conv = true;
            m_df2.draft_has_dflash2_selector = true;

            BackendConfig b;
            GenParams p;
            ExplicitFlags f;
            p.speculative.draft_model_path = "qwen_dflash2.gguf";
            auto_tune_system_with_profile(sys_amd, b, p, f, false, &m_df2);
            assert(p.speculative.is_enabled() == true);
            assert(p.speculative.spec_type == "draft-dflash");
            assert(p.speculative.draft_gpu_layers == 999);
            assert(p.speculative.draft_max >= 11 && p.speculative.draft_max <= 15);
            assert(p.speculative.draft_ctx_size == b.n_ctx);
            assert(p.speculative.draft_margin_min > 0.0f);
            assert(b.enable_mtp == false); // Never auto-enables MTP!
        }

        // 10e. Apple Silicon Metal with DMTP hybrid (user enables BOTH --enable-mtp AND -md DFlash2) + explicit draft_max guard
        {
            SystemProfile sys_apple;
            sys_apple.os_name = "macOS";
            sys_apple.cpu_threads = 16;
            GpuDeviceSpec g = make_gpu(0, "Apple M3 Max", 0, 0, 48, 40, 1400, 400.0, 28.0, 16, 0, 400.0, 4.0, false);
            g.vendor = GpuVendor::APPLE;
            sys_apple.gpus.push_back(g);
            sys_apple.gpu_count = 1;

            auto m_dmtp = make_8b_model();
            m_dmtp.nextn_predict_layers = 1;
            m_dmtp.draft_model_bytes = 500ULL << 20;
            m_dmtp.draft_arch = "dflash";
            m_dmtp.draft_block_size = 16;

            BackendConfig b;
            GenParams p;
            ExplicitFlags f;
            b.enable_mtp = true; p.enable_mtp = true; f.enable_mtp = true;
            p.speculative.draft_model_path = "dflash.gguf";
            p.speculative.draft_max = 9;
            f.draft_max = true; // User explicitly pinned draft_max=9!
            auto_tune_system_with_profile(sys_apple, b, p, f, false, &m_dmtp);
            assert(b.nextn == 1 && p.nextn == 1);      // DMTP tunes MTP to fast 1-step anchor!
            assert(p.speculative.draft_max == 9);      // Explicit user draft_max preserved!
            assert(p.speculative.spec_type == "draft-dflash");
        }
    }

    // 11. qwen4exp: host-paged PLE table excluded from VRAM, mirrored idx KV counted, cond_graph_loop forced off
    {
        SystemProfile sys_nv;
        sys_nv.os_name = "Windows";
        sys_nv.cpu_threads = 16;
        sys_nv.gpus.push_back(make_gpu(0, "RTX 4090", 8, 9, 24, 128, 2520, 1008.0, 330.0, 72, 48, 26.0, 8.0, true));
        sys_nv.gpu_count = 1;

        ModelMetaHint m_q4;
        m_q4.model_bytes = 25ULL << 30;
        m_q4.ple_table_bytes = 6ULL << 30; // host-paged by default -> 19 GiB GPU weight
        m_q4.n_layer_all = 40;
        m_q4.n_head_kv = 4;
        m_q4.key_length = 128;
        m_q4.full_attention_interval = 4;
        m_q4.train_ctx_len = 262144;
        m_q4.embd = 2048;
        m_q4.n_vocab = 248320;
        m_q4.ssm_state_size = 128;
        m_q4.ssm_time_step_rank = 32;
        m_q4.hc_mult = 4;
        m_q4.indexer_head_size = 128;
        m_q4.model_arch = "qwen4exp";

        BackendConfig b;
        GenParams p;
        ExplicitFlags f;
        auto_tune_system_with_profile(sys_nv, b, p, f, false, &m_q4);
        assert(b.n_gpu_layers >= 40);                  // fits 24 GB once 6 GiB PLE table excluded
        assert(b.cuda_tuning.enable_cond_graph_loop == 0); // disabled for qwen4exp host PLE/kpool inputs
    }

    // 12. qwen4exp on 2x 12 GB WDDM GPUs at -c 32768: 42/42 layers fit & display GPU0 < compute GPU1 split
    {
        SystemProfile sys_dual;
        sys_dual.os_name = "Windows";
        sys_dual.cpu_threads = 16;
        sys_dual.total_ram_bytes = 47ULL << 30;
        sys_dual.free_ram_bytes = 32ULL << 30;
        sys_dual.gpus.push_back(make_gpu(0, "RTX 3060 Display", 8, 6, 12, 28, 1807, 307.7, 35.6, 13, 13, 0.7, 20.0, true));
        sys_dual.gpus.push_back(make_gpu(1, "RTX 3060 Compute", 8, 6, 12, 28, 1807, 307.7, 35.6, 13, 13, 0.7, 20.0, false));
        sys_dual.gpu_count = 2;

        ModelMetaHint m_35b;
        m_35b.model_bytes = 33865ULL << 20; // active GPU weights (20165 MiB) + PLE (13700 MiB)
        m_35b.ple_table_bytes = 13700ULL << 20;
        m_35b.nextn_predict_layers = 1;
        m_35b.n_layer_all = 41;
        m_35b.n_head_kv = 2;
        m_35b.key_length = 256;
        m_35b.full_attention_interval = 4;
        m_35b.train_ctx_len = 1048576;
        m_35b.embd = 2048;
        m_35b.n_vocab = 248320;
        m_35b.ssm_state_size = 128;
        m_35b.ssm_time_step_rank = 32;
        m_35b.hc_mult = 4;
        m_35b.indexer_head_size = 128;
        m_35b.model_arch = "qwen4exp";

        BackendConfig b;
        b.n_ctx = 32768;
        GenParams p;
        ExplicitFlags f;
        f.n_ctx = true;
        auto_tune_system_with_profile(sys_dual, b, p, f, false, &m_35b);
        assert(b.n_gpu_layers >= 999);
        assert(b.split_mode == 1);
        const size_t comma = b.tensor_split_str.find(',');
        assert(comma != std::string::npos);
        const int share0 = std::stoi(b.tensor_split_str.substr(0, comma));
        const int share1 = std::stoi(b.tensor_split_str.substr(comma + 1));
        assert(share0 < share1);
        // Verify MTP stays strictly OFF on qwen4exp unless user opts in!
        assert(b.enable_mtp == false && p.enable_mtp == false && b.enable_spec_tree == false);

        // 12b. Opt-in MTP on qwen4exp (large 248K vocab + hc=4 + QSA k-pool): auto-tunes nextn=3..4 and stays off SpecDec!
        BackendConfig b_mtp;
        b_mtp.n_ctx = 32768;
        b_mtp.enable_mtp = true;
        GenParams p_mtp;
        p_mtp.enable_mtp = true;
        ExplicitFlags f_mtp;
        f_mtp.n_ctx = true;
        f_mtp.enable_mtp = true;
        auto_tune_system_with_profile(sys_dual, b_mtp, p_mtp, f_mtp, false, &m_35b);
        assert(b_mtp.enable_mtp == true && p_mtp.enable_mtp == true);
        assert(b_mtp.nextn >= 3 && b_mtp.nextn <= 4);
        assert(p_mtp.speculative.is_enabled() == false);
        assert(p_mtp.speculative.spec_verify_max >= b_mtp.nextn + 1);
    }

    // 13. Auto n_ctx analytical VRAM solver: generous VRAM scales n_ctx > 8192; tight/occupied GPUs avoid TP OOM
    {
        // 13a. Dual 12GB WDDM GPUs with ~11GB free each + Qwen3.8-27B --mtp (no -c) -> fits >= 16384 ctx safely
        SystemProfile sys_free;
        sys_free.os_name = "Windows";
        sys_free.cpu_threads = 16;
        auto g0 = make_gpu(0, "RTX 3060", 8, 6, 12, 28, 1807, 307.7, 35.6, 3, 2, 13.0, 17.0, true);
        auto g1 = make_gpu(1, "RTX 3060", 8, 6, 12, 28, 1807, 307.7, 35.6, 3, 2, 13.0, 17.0, true);
        g0.free_vram_bytes = 11000ULL << 20;
        g1.free_vram_bytes = 11200ULL << 20;
        sys_free.gpus = { g0, g1 };
        sys_free.gpu_count = 2;

        auto m27 = make_27b_hybrid_model();
        m27.nextn_predict_layers = 1;
        BackendConfig b_hi;
        b_hi.enable_mtp = true;
        GenParams p_hi;
        p_hi.enable_mtp = true;
        ExplicitFlags f_hi;
        f_hi.enable_mtp = true;
        auto_tune_system_with_profile(sys_free, b_hi, p_hi, f_hi, false, &m27);
        assert(b_hi.n_ctx >= 16384); // Scales beyond old hardcoded 8192 cap!
        assert(b_hi.n_gpu_layers == 999);

        // 13b. Same GPUs partially occupied by another process (4.9 GiB + 4.1 GiB free) -> rejects TP, partial offload, compact ctx!
        SystemProfile sys_busy = sys_free;
        sys_busy.gpus[0].free_vram_bytes = 4898ULL << 20;
        sys_busy.gpus[1].free_vram_bytes = 4119ULL << 20;
        BackendConfig b_lo;
        b_lo.enable_mtp = true;
        GenParams p_lo;
        p_lo.enable_mtp = true;
        ExplicitFlags f_lo;
        f_lo.enable_mtp = true;
        auto_tune_system_with_profile(sys_busy, b_lo, p_lo, f_lo, false, &m27);
        assert(b_lo.split_mode != 3);           // MUST NOT pick Meta() TP when GPU1 only has 4.1 GiB free!
        assert(b_lo.n_gpu_layers < m27.n_layer_all); // Partial offload prevents cudaMalloc OOM
        assert(b_lo.n_ctx <= 4096);             // Compact ctx leaves max VRAM for layers
    }

    std::cout << "test_system_tuner PASSED (all 14 cases)\n";
    return 0;
}

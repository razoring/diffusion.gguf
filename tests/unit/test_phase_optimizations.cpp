#include "common/diffusion_flags.h"
#include "os/system_tuner.h"
#include "spec/suffix_automaton.h"

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

using namespace diffusion;
using namespace diffusion::os;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "CHECK FAILED (" << __FILE__ << ":" << __LINE__ << "): " #cond "\n"; \
        return 2; \
    } \
} while (0)

static GpuDeviceSpec make_gpu(int idx, size_t vram_gb, double bw_gbps, bool wddm) {
    GpuDeviceSpec g{};
    g.device_index = idx;
    g.vendor = GpuVendor::NVIDIA;
    g.name = "RTX 3060";
    g.cc_major = 8;
    g.cc_minor = 6;
    g.total_vram_bytes = vram_gb * (1ULL << 30);
    g.free_vram_bytes  = g.total_vram_bytes - (256ULL << 20);
    g.sm_count = 28;
    g.core_clock_khz = 1807000;
    g.peak_vram_bw_gbps = bw_gbps;
    g.measured_vram_bw_gbps = bw_gbps;
    g.peak_fp16_tflops = 35.6;
    g.l2_cache_bytes = 3 << 20;
    g.h2d_bw_gbps = 12.0;
    g.d2h_bw_gbps = 12.0;
    g.host_latency_us = 15.0;
    g.is_wddm = wddm;
    g.is_display_gpu = wddm && (idx == 0);
    return g;
}

int main() {
    // 1. SuffixAutomaton O(N) longest match + prev_pos anti-overlap + reset
    {
        SuffixAutomaton sam;
        std::vector<int32_t> hist = {
            10, 20, 30, 40, 50, 60, 70, 80, 99,
            10, 20, 30, 40, 50, 61, 71, 81,
            10, 20, 30, 40
        };
        sam.append_batch(hist.data(), hist.size());
        std::vector<int32_t> drafted;
        int match_len = 0, occ = 0;
        bool ok = sam.propose(hist.data(), hist.size(), 6, 4, drafted, match_len, occ);
        CHECK(ok);
        CHECK(match_len >= 4);
        CHECK(occ >= 3);
        // Should resolve to most recent completed prior match ending before tail (50, 61, 71, 81)
        CHECK(drafted.size() >= 3);
        CHECK(drafted[0] == 50 && drafted[1] == 61 && drafted[2] == 71);

        sam.clear();
        CHECK(sam.size() == 0);
        CHECK(!sam.propose(hist.data(), hist.size(), 4, 4, drafted, match_len, occ));
    }

    // 2. CLI/Server flags: --ple, --lazy-mode on/off, --mtp-vocab-limit
    {
        auto make_argv = [](const std::vector<std::string>& args, std::vector<char*>& argv) {
            argv.clear();
            for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        };
        std::vector<std::string> args = {
            "diffusion-cli",
            "-m", "main.gguf",
            "--ple", "sidecar_ple.gguf",
            "--lazy-mode", "off",
            "--mtp-vocab-limit", "49152",
            "-ncmoe", "31"
        };
        std::vector<char*> argv;
        make_argv(args, argv);
        BackendConfig b;
        GenParams p;
        ExplicitFlags f;
        std::string err;
        CHECK(parse_diffusion_args(static_cast<int>(argv.size()), argv.data(), DiffusionTarget::CLI,
                                   b, p, f, nullptr, nullptr, err));
        CHECK(b.ple_path == "sidecar_ple.gguf");
        CHECK(b.lazy_mode == false);
        CHECK(b.mtp_vocab_limit == 49152 && f.mtp_vocab_limit);
        CHECK(b.n_cpu_moe == 31 && f.n_cpu_moe);
        CHECK(b.enable_mtp == false && p.enable_mtp == false && p.speculative.is_enabled() == false);

        std::vector<std::string> args2 = { "diffusion-cli", "-m", "main.gguf", "--lazy-mode", "on" };
        make_argv(args2, argv);
        BackendConfig b2; GenParams p2; ExplicitFlags f2;
        CHECK(parse_diffusion_args(static_cast<int>(argv.size()), argv.data(), DiffusionTarget::CLI,
                                   b2, p2, f2, nullptr, nullptr, err));
        CHECK(b2.lazy_mode == true);
    }

    // 3. SystemTuner: Partial CPU MoE must NOT clamp n_threads <= 8; zero silent opt-ins; FR-Spec 32K view
    {
        SystemProfile sys;
        sys.os_name = "Windows";
        sys.cpu_threads = 24;
        sys.total_ram_bytes = 32ULL << 30;
        sys.free_ram_bytes  = 24ULL << 30;
        sys.gpus.push_back(make_gpu(0, 12, 360.0, true));
        sys.gpu_count = 1;

        ModelMetaHint m;
        m.model_bytes = 16ULL << 30;
        m.n_layer_all = 40;
        m.n_expert = 256;
        m.n_expert_used = 8;
        m.moe_exps_bytes = 12ULL << 30;
        m.cpu_overridden_tensor_bytes = 8ULL << 30;
        m.n_head_kv = 2;
        m.key_length = 256;
        m.full_attention_interval = 4;
        m.train_ctx_len = 262144;
        m.embd = 2048;
        m.n_vocab = 248320;
        m.ssm_state_size = 128;
        m.ssm_time_step_rank = 32;
        m.model_arch = "qwen4exp";

        // 3a. Default partial-MoE run: threads stay > 8; MTP & SpecDec stay OFF
        BackendConfig b;
        b.n_gpu_layers = 999;
        b.n_cpu_moe = 31;
        GenParams p;
        ExplicitFlags f;
        f.n_gpu_layers = true;
        f.n_cpu_moe = true;
        auto_tune_system_with_profile(sys, b, p, f, false, &m);
        CHECK(b.n_threads > 8);
        CHECK(b.enable_mtp == false && p.enable_mtp == false);
        CHECK(p.speculative.is_enabled() == false);

        // 3b. Opt-in MTP: FR-Spec auto-sets mtp_vocab_limit = 32768 and suffix_automaton = true
        BackendConfig bm;
        bm.n_gpu_layers = 999;
        bm.enable_mtp = true;
        GenParams pm;
        pm.enable_mtp = true;
        ExplicitFlags fm;
        fm.n_gpu_layers = true;
        fm.enable_mtp = true;
        auto_tune_system_with_profile(sys, bm, pm, fm, false, &m);
        CHECK(bm.mtp_vocab_limit == 32768);
        CHECK(pm.speculative.suffix_automaton == true);
        CHECK(bm.n_rs_seq >= 2);
    }

    std::cout << "test_phase_optimizations PASSED!\n";
    return 0;
}

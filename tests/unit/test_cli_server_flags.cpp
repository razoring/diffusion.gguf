#include "common/diffusion_flags.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace diffusion;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "CHECK FAILED at line " << __LINE__ << ": " #cond "\n"; \
        std::exit(2); \
    } \
} while (0)

static void make_argv(const std::vector<std::string>& args, std::vector<std::string>& storage, std::vector<char*>& ptrs) {
    storage = args;
    ptrs.clear();
    ptrs.reserve(storage.size());
    for (auto& s : storage) {
        ptrs.push_back(const_cast<char*>(s.c_str()));
    }
}

int main() {
    // 1. Strict default state: speculative decoding & MTP MUST be OFF by default
    {
        std::vector<std::string> s;
        std::vector<char*> argv;
        make_argv({"diffusion-cli", "-m", "dummy.gguf", "-p", "hi"}, s, argv);

        BackendConfig b;
        GenParams p;
        os::ExplicitFlags f;
        CliOptions cli;
        std::string err;
        bool ok = parse_diffusion_args(static_cast<int>(argv.size()), argv.data(), DiffusionTarget::CLI,
                                       b, p, f, &cli, nullptr, err);
        if (!ok) std::cerr << "Case 1 err: " << err << "\n";
        CHECK(ok && err.empty());
        CHECK(b.model_path == "dummy.gguf");
        CHECK(b.enable_mtp == false);
        CHECK(p.enable_mtp == false);
        CHECK(b.nextn == 0);
        CHECK(p.speculative.is_enabled() == false);
        CHECK(p.speculative.draft_max == 0);
        CHECK(b.mmproj_use_gpu == true);
        CHECK(b.use_jinja == true);
    }

    // 2. User-requested llama.cpp parity flags across CLI
    {
        std::vector<std::string> s;
        std::vector<char*> argv;
        make_argv({
            "diffusion-cli",
            "-m", "main.gguf",
            "--mmproj", "proj.gguf",
            "--no-mmproj-offload",
            "--image", "a.png,b.jpg",
            "--load-mode=direct",
            "--lazy-mode",
            "--cache-ram", "2048",
            "-ot", R"(blk\.0\.ffn_.*=CPU)",
            "--n-cpu-moe", "4",
            "--no-jinja",
            "--reasoning", "on",
            "--reasoning-format", "deepseek-legacy",
            "--reasoning-budget", "128",
            "--reasoning-budget-message", "Time up.",
            "--reasoning-preserve"
        }, s, argv);

        BackendConfig b;
        GenParams p;
        os::ExplicitFlags f;
        CliOptions cli;
        std::string err;
        bool ok = parse_diffusion_args(static_cast<int>(argv.size()), argv.data(), DiffusionTarget::CLI,
                                       b, p, f, &cli, nullptr, err);
        if (!ok) std::cerr << "Case 2 err: " << err << "\n";
        CHECK(ok && err.empty());
        CHECK(b.mmproj_path == "proj.gguf");
        CHECK(b.mmproj_use_gpu == false);
        CHECK(f.mmproj && f.mmproj_offload);
        CHECK(cli.media_paths.size() == 2);
        CHECK(b.load_mode == "direct");
        CHECK(b.lazy_mode == true);
        CHECK(b.use_mmap == true);
        CHECK(b.no_warmup == true);
        CHECK(b.cache_ram_mib == 2048 && f.cache_ram_mib);
        CHECK(b.n_cpu_moe == 4 && f.n_cpu_moe);
        CHECK(f.override_tensor && b.tensor_buft_override_specs.size() == 1);
        CHECK(b.tensor_buft_overrides.size() >= 6);
        CHECK(b.use_jinja == false && f.jinja);
        CHECK(b.enable_reasoning == 1 && f.reasoning);
        CHECK(b.reasoning_format == "deepseek-legacy" && f.reasoning_format);
        CHECK(p.reasoning_budget == 128);
        CHECK(p.reasoning_budget_message == "Time up.");
        CHECK(b.reasoning_preserve_set && b.reasoning_preserve);
        CHECK(!b.enable_mtp && !p.speculative.is_enabled());
    }

    // 3. Opt-in speculative & MTP flags + compatibility --load-mode no-mmap / eager on Server target
    {
        std::vector<std::string> s;
        std::vector<char*> argv;
        make_argv({
            "diffusion-server",
            "-m", "target.gguf",
            "--host", "0.0.0.0",
            "--port", "9090",
            "-np", "4",
            "--load-mode", "eager",
            "--enable-mtp",
            "--nextn", "2",
            "-md", "draft.gguf",
            "-ngld", "16",
            "--draft-max", "6",
            "--draft-min", "1",
            "--draft-p-min", "0.25",
            "-lcs", "static.bin",
            "-lcd", "dynamic.bin",
            "-nkvo",
            "--no-extra-bufts",
            "--no-host",
            "-dio"
        }, s, argv);

        BackendConfig b;
        GenParams p;
        os::ExplicitFlags f;
        ServerOptions srv;
        std::string err;
        bool ok = parse_diffusion_args(static_cast<int>(argv.size()), argv.data(), DiffusionTarget::SERVER,
                                       b, p, f, nullptr, &srv, err);
        if (!ok) std::cerr << "Case 3 err: " << err << "\n";
        CHECK(ok && err.empty());
        CHECK(srv.host == "0.0.0.0" && srv.port == 9090 && srv.n_parallel == 4);
        CHECK(b.n_seq_max == 4);
        CHECK(b.load_mode == "eager");
        CHECK(b.use_mlock == true && b.use_mmap == false && b.no_warmup == false);
        CHECK(b.use_direct_io == false);
        CHECK(b.no_kv_offload == true && f.no_kv_offload);
        CHECK(b.use_extra_bufts == false && f.use_extra_bufts);
        CHECK(b.no_host == true && f.no_host);
        CHECK(b.enable_mtp == true && b.nextn == 2);
        CHECK(p.enable_mtp == true && p.nextn == 2);
        CHECK(p.speculative.is_enabled() == true);
        CHECK(p.speculative.draft_model_path == "draft.gguf");
        CHECK(p.speculative.draft_gpu_layers == 16 && f.draft_gpu_layers);
        CHECK(p.speculative.draft_max == 6 && p.speculative.draft_min == 1);
        CHECK(p.speculative.lookup_cache_static == "static.bin");
        CHECK(p.speculative.lookup_cache_dynamic == "dynamic.bin");
    }

    // 4. Direct I/O standalone + Autoregressive mode strictly blocked
    {
        std::vector<std::string> s0;
        std::vector<char*> argv0;
        make_argv({"diffusion-cli", "-m", "dummy.gguf", "-dio", "-ngl", "all"}, s0, argv0);
        BackendConfig b0;
        GenParams p0;
        os::ExplicitFlags f0;
        CliOptions c0;
        std::string err0;
        CHECK(parse_diffusion_args(static_cast<int>(argv0.size()), argv0.data(), DiffusionTarget::CLI,
                                   b0, p0, f0, &c0, nullptr, err0));
        CHECK(b0.use_direct_io == true && f0.use_direct_io);
        CHECK(b0.n_gpu_layers == 999 && f0.n_gpu_layers);

        std::vector<std::string> s;
        std::vector<char*> argv;
        make_argv({"diffusion-cli", "-m", "dummy.gguf", "--mode", "ar"}, s, argv);
        BackendConfig b;
        GenParams p;
        os::ExplicitFlags f;
        CliOptions cli;
        std::string err;
        bool ok = parse_diffusion_args(static_cast<int>(argv.size()), argv.data(), DiffusionTarget::CLI,
                                       b, p, f, &cli, nullptr, err);
        CHECK(!ok && !err.empty());
    }

    // 5. New DFlash2/DiffuSpec/Prophet speculative flags & non-activating toggle guard
    {
        // Passing --no-spec-adl / --no-spec-cps alone MUST NOT enable speculative decoding!
        std::vector<std::string> s0;
        std::vector<char*> argv0;
        make_argv({"diffusion-cli", "-m", "dummy.gguf", "--no-spec-adl", "--no-spec-cps"}, s0, argv0);
        BackendConfig b0;
        GenParams p0;
        os::ExplicitFlags f0;
        CliOptions c0;
        std::string err0;
        CHECK(parse_diffusion_args(static_cast<int>(argv0.size()), argv0.data(), DiffusionTarget::CLI,
                                   b0, p0, f0, &c0, nullptr, err0));
        CHECK(p0.speculative.is_enabled() == false);
        CHECK(b0.enable_mtp == false);
        CHECK(p0.speculative.adaptive_draft_len == false && f0.spec_adl);
        CHECK(p0.speculative.candidate_path_search == false && f0.spec_cps);

        // Full opt-in DFlash2 + Prophet margin + draft KV types
        std::vector<std::string> s1;
        std::vector<char*> argv1;
        make_argv({
            "diffusion-cli", "-m", "target.gguf",
            "-md", "dflash2.gguf",
            "--spec-type", "draft-dflash",
            "--draft-max", "11",
            "--draft-min", "2",
            "--draft-p-min", "0.08",
            "--draft-margin-min", "0.05",
            "-ctkd", "q8_0",
            "-ctvd", "q8_0",
            "--spec-adl",
            "--spec-cps"
        }, s1, argv1);
        BackendConfig b1;
        GenParams p1;
        os::ExplicitFlags f1;
        CliOptions c1;
        std::string err1;
        CHECK(parse_diffusion_args(static_cast<int>(argv1.size()), argv1.data(), DiffusionTarget::CLI,
                                   b1, p1, f1, &c1, nullptr, err1));
        CHECK(p1.speculative.is_enabled() == true);
        CHECK(p1.speculative.spec_type == "draft-dflash" && f1.spec_type);
        CHECK(p1.speculative.draft_max == 11 && f1.draft_max);
        CHECK(p1.speculative.draft_min == 2 && f1.draft_min);
        CHECK(p1.speculative.draft_margin_min > 0.04f && p1.speculative.draft_margin_min < 0.06f && f1.draft_margin_min);
        CHECK(p1.speculative.draft_cache_type_k == "q8_0" && f1.draft_cache_type_k);
        CHECK(p1.speculative.draft_cache_type_v == "q8_0" && f1.draft_cache_type_v);
        CHECK(b1.enable_mtp == false);
        CHECK(b1.enable_spec_tree == true);
    }

    // 6. SpecTree / SpecSuffix / SpecVerifyMax non-activating guard + standalone --spec-type suffix
    {
        std::vector<std::string> s0;
        std::vector<char*> argv0;
        make_argv({"diffusion-cli", "-m", "dummy.gguf", "--no-spec-tree", "--no-spec-suffix", "--spec-verify-max", "24"}, s0, argv0);
        BackendConfig b0;
        GenParams p0;
        os::ExplicitFlags f0;
        CliOptions c0;
        std::string err0;
        CHECK(parse_diffusion_args(static_cast<int>(argv0.size()), argv0.data(), DiffusionTarget::CLI,
                                   b0, p0, f0, &c0, nullptr, err0));
        CHECK(p0.speculative.is_enabled() == false);
        CHECK(b0.enable_mtp == false);
        CHECK(b0.enable_spec_tree == false);
        CHECK(p0.speculative.tree_verify == false && f0.spec_tree);
        CHECK(p0.speculative.suffix_automaton == false && f0.spec_suffix);
        CHECK(p0.speculative.spec_verify_max == 24 && f0.spec_verify_max);

        std::vector<std::string> s1;
        std::vector<char*> argv1;
        make_argv({"diffusion-cli", "-m", "dummy.gguf", "--spec-type", "suffix", "--spec-verify-max", "16"}, s1, argv1);
        BackendConfig b1;
        GenParams p1;
        os::ExplicitFlags f1;
        CliOptions c1;
        std::string err1;
        CHECK(parse_diffusion_args(static_cast<int>(argv1.size()), argv1.data(), DiffusionTarget::CLI,
                                   b1, p1, f1, &c1, nullptr, err1));
        CHECK(p1.speculative.is_enabled() == true);
        CHECK(p1.speculative.spec_type == "suffix");
        CHECK(p1.speculative.spec_verify_max == 16);
        CHECK(b1.enable_spec_tree == true);
        CHECK(b1.enable_mtp == false);
    }

    std::cout << "test_cli_server_flags PASSED (all 6 cases)\n";
    return 0;
}

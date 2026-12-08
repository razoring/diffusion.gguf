#include "common/diffusion_flags.h"
#include "arg.h"
#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "speculative.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace diffusion {

namespace {

static std::string to_lower_copy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

static bool looks_like_float(const std::string& s) {
    if (s.empty()) return false;
    char* end = nullptr;
    std::strtof(s.c_str(), &end);
    return end != s.c_str() && *end == '\0';
}

static std::string ggml_type_to_str(ggml_type t) {
    const char* name = ggml_type_name(t);
    return name ? std::string(name) : "f16";
}

static std::string reasoning_format_to_str(common_reasoning_format fmt) {
    switch (fmt) {
        case COMMON_REASONING_FORMAT_NONE:            return "none";
        case COMMON_REASONING_FORMAT_DEEPSEEK:        return "deepseek";
        case COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY: return "deepseek-legacy";
        case COMMON_REASONING_FORMAT_AUTO:
        default:                                      return "auto";
    }
}

static std::string numa_to_str(ggml_numa_strategy numa) {
    switch (numa) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE: return "distribute";
        case GGML_NUMA_STRATEGY_ISOLATE:    return "isolate";
        case GGML_NUMA_STRATEGY_NUMACTL:    return "numactl";
        case GGML_NUMA_STRATEGY_MIRROR:     return "mirror";
        default:                            return "";
    }
}

static std::vector<common_arg> collect_all_llama_options(common_params& cp, DiffusionTarget target) {
    std::vector<common_arg> merged;
    std::set<std::string> seen_primary;

    auto add_from_example = [&](enum llama_example ex) {
        common_params tmp;
        auto ctx = common_params_parser_init(tmp, ex, nullptr);
        for (auto& opt : ctx.options) {
            if (opt.args.empty()) continue;
            std::string key = opt.args[0];
            if (seen_primary.insert(key).second) {
                merged.push_back(std::move(opt));
            }
        }
    };

    if (target == DiffusionTarget::SERVER) {
        add_from_example(LLAMA_EXAMPLE_SERVER);
        add_from_example(LLAMA_EXAMPLE_CLI);
    } else {
        add_from_example(LLAMA_EXAMPLE_CLI);
        add_from_example(LLAMA_EXAMPLE_SERVER);
    }
    add_from_example(LLAMA_EXAMPLE_COMPLETION);
    add_from_example(LLAMA_EXAMPLE_MTMD);
    add_from_example(LLAMA_EXAMPLE_SPECULATIVE);
    add_from_example(LLAMA_EXAMPLE_LOOKUP);
    add_from_example(LLAMA_EXAMPLE_EMBEDDING);

    (void)cp;
    return merged;
}

static void record_explicit_flag(const std::string& arg, const std::vector<std::string>& next_vals, os::ExplicitFlags& flags, BackendConfig& backend) {
    if (arg == "-c" || arg == "--ctx-size" || arg == "-ctx" || arg == "--ctx") {
        flags.n_ctx = true;
    } else if (arg == "-b" || arg == "--batch-size") {
        flags.n_batch = true;
    } else if (arg == "-ub" || arg == "--ubatch-size") {
        flags.n_ubatch = true;
    } else if (arg == "-t" || arg == "--threads") {
        flags.n_threads = true;
    } else if (arg == "-tb" || arg == "--threads-batch") {
        flags.n_threads_batch = true;
    } else if (arg == "-ngl" || arg == "--gpu-layers" || arg == "--n-gpu-layers") {
        if (!next_vals.empty() && to_lower_copy(next_vals[0]) == "auto") {
            flags.n_gpu_layers = false;
        } else {
            flags.n_gpu_layers = true;
        }
    } else if (arg == "-sm" || arg == "--split-mode") {
        flags.split_mode = true;
    } else if (arg == "-mg" || arg == "--main-gpu") {
        flags.main_gpu = true;
    } else if (arg == "-ts" || arg == "--tensor-split") {
        flags.tensor_split = true;
    } else if (arg == "-fa" || arg == "--flash-attn" || arg == "--no-flash-attn") {
        flags.flash_attn = true;
    } else if (arg == "-ctk" || arg == "--cache-type-k") {
        flags.cache_type_k = true;
    } else if (arg == "-ctv" || arg == "--cache-type-v") {
        flags.cache_type_v = true;
    } else if (arg == "--mmap" || arg == "--no-mmap") {
        flags.use_mmap = true;
    } else if (arg == "-dio" || arg == "--direct-io" || arg == "--no-direct-io") {
        flags.use_direct_io = true;
    } else if (arg == "--no-extra-bufts") {
        flags.use_extra_bufts = true;
    } else if (arg == "--no-host") {
        flags.no_host = true;
    } else if (arg == "-ot" || arg == "--override-tensor") {
        flags.override_tensor = true;
        if (!next_vals.empty()) {
            backend.tensor_buft_override_specs.push_back(next_vals[0]);
        }
    } else if (arg == "-cmoe" || arg == "--cpu-moe") {
        flags.cpu_moe = true;
        backend.cpu_moe = true;
    } else if (arg == "-ncmoe" || arg == "--n-cpu-moe") {
        flags.n_cpu_moe = true;
        if (!next_vals.empty()) {
            try { backend.n_cpu_moe = std::max(0, std::stoi(next_vals[0])); } catch (...) {}
        }
    } else if (arg == "-cram" || arg == "--cache-ram") {
        flags.cache_ram_mib = true;
    } else if (arg == "-mm" || arg == "--mmproj" || arg == "-mmu" || arg == "--mmproj-url") {
        flags.mmproj = true;
    } else if (arg == "--mmproj-offload" || arg == "--no-mmproj-offload") {
        flags.mmproj_offload = true;
    } else if (arg == "-ngld" || arg == "--gpu-layers-draft" || arg == "--n-gpu-layers-draft" || arg == "--spec-draft-ngl") {
        flags.draft_gpu_layers = true;
    } else if (arg == "--spec-draft-n-max") {
        flags.draft_max = true;
    } else if (arg == "--spec-draft-n-min") {
        flags.draft_min = true;
    } else if (arg == "--draft-p-min" || arg == "--spec-draft-p-min") {
        flags.draft_p_min = true;
    } else if (arg == "--spec-type") {
        flags.spec_type = true;
    } else if (arg == "--jinja" || arg == "--no-jinja") {
        flags.jinja = true;
    } else if (arg == "-rea" || arg == "--reasoning") {
        flags.reasoning = true;
    } else if (arg == "--reasoning-format") {
        flags.reasoning_format = true;
    } else if (arg == "-nkvo" || arg == "--no-kv-offload") {
        flags.no_kv_offload = true;
    } else if (arg == "--no-warmup") {
        flags.no_warmup = true;
    }
}

} // namespace

void apply_load_mode(const std::string& mode, BackendConfig& backend, os::ExplicitFlags& flags) {
    const std::string m = to_lower_copy(mode);
    backend.load_mode = m;
    if (m == "mmap") {
        backend.use_mmap = true;
        backend.use_direct_io = false;
        flags.use_mmap = true;
        flags.use_direct_io = true;
    } else if (m == "direct" || m == "dio" || m == "direct-io") {
        backend.use_direct_io = true;
        backend.use_mmap = false;
        flags.use_direct_io = true;
        flags.use_mmap = true;
    } else if (m == "no-mmap" || m == "nommap") {
        backend.use_mmap = false;
        backend.use_direct_io = false;
        flags.use_mmap = true;
    } else if (m == "eager") {
        backend.use_mmap = false;
        backend.use_direct_io = false;
        backend.use_mlock = true;
        backend.no_warmup = false;
        flags.use_mmap = true;
        flags.no_warmup = true;
    } else {
        throw std::invalid_argument("Invalid --load-mode '" + mode + "' (expected: mmap, direct, no-mmap, eager)");
    }
}

void apply_lazy_mode(bool lazy, BackendConfig& backend, os::ExplicitFlags& flags) {
    backend.lazy_mode = lazy;
    if (lazy) {
        backend.use_mmap = true;
        backend.no_warmup = true;
        flags.use_mmap = true;
        flags.no_warmup = true;
    } else {
        backend.no_warmup = false;
        flags.no_warmup = true;
    }
}

bool parse_diffusion_args(
    int argc,
    char** argv,
    DiffusionTarget target,
    BackendConfig& out_backend,
    GenParams& out_params,
    os::ExplicitFlags& out_flags,
    CliOptions* out_cli,
    ServerOptions* out_server,
    std::string& out_error
) {
    out_error.clear();
    out_backend = BackendConfig{};
    out_params = GenParams{};
    out_flags = os::ExplicitFlags{};
    if (target == DiffusionTarget::SERVER) {
        out_params.n_predict = 2048;
    }
    if (out_cli) *out_cli = CliOptions{};
    if (out_server) *out_server = ServerOptions{};

    common_params cp;
    cp.n_predict = out_params.n_predict;
    cp.n_ctx = 0;
    cp.n_batch = out_backend.n_batch;
    cp.n_ubatch = out_backend.n_ubatch;
    cp.n_gpu_layers = -1; // auto
    cp.use_mmap = true;
    cp.use_direct_io = false;
    cp.use_jinja = true;
    cp.enable_reasoning = -1;
    cp.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    cp.sampling.temp = out_params.sampling.temp;
    cp.sampling.top_k = out_params.sampling.top_k;
    cp.sampling.top_p = out_params.sampling.top_p;
    cp.sampling.min_p = out_params.sampling.min_p;
    cp.sampling.typ_p = out_params.sampling.typical_p;
    cp.sampling.seed = out_params.sampling.seed;
    cp.sampling.penalty_repeat = out_params.sampling.repeat_penalty;
    cp.sampling.penalty_last_n = out_params.sampling.repeat_last_n;
    cp.sampling.top_n_sigma = 0.0f;
    cp.sampling.reasoning_budget_tokens = -1;
    cp.speculative.draft.n_max = 0; // strictly opt-in OFF by default
    cp.speculative.draft.n_min = 0;
    cp.speculative.draft.p_split = 0.0f;
    cp.speculative.draft.p_min = 0.0f;
    cp.cache_ram_mib = -1;
    cp.warmup = true;
    cp.ctx_shift = true;
    cp.kv_unified = true;
    cp.swa_full = true;
    cp.no_perf = true;

    std::vector<common_arg> options = collect_all_llama_options(cp, target);
    std::unordered_map<std::string, std::pair<common_arg*, bool>> arg_map;
    for (auto& opt : options) {
        for (const char* a : opt.args) {
            arg_map[a] = {&opt, true};
        }
        for (const char* a : opt.args_neg) {
            arg_map[a] = {&opt, false};
        }
    }

    // Apply env vars from upstream llama options cleanly
    for (auto& opt : options) {
        std::string env_val;
        if (!opt.get_value_from_env(env_val)) continue;
        try {
            if (opt.handler_void && common_arg_utils::is_truthy(env_val)) {
                opt.handler_void(cp);
            } else if (opt.handler_int) {
                opt.handler_int(cp, std::stoi(env_val));
            } else if (opt.handler_bool) {
                const std::string lv = to_lower_copy(env_val);
                opt.handler_bool(cp, common_arg_utils::is_truthy(lv));
            } else if (opt.handler_string) {
                opt.handler_string(cp, env_val);
            }
        } catch (...) {
        }
    }

    // Normalize argv (--flag=val, underscore-to-dash, legacy short aliases)
    std::vector<std::string> tokens;
    tokens.reserve(argc);
    for (int i = 1; i < argc; ++i) {
        std::string cur = argv[i];
        if (cur.rfind("--", 0) == 0) {
            size_t eq = cur.find('=');
            if (eq != std::string::npos) {
                std::string k = cur.substr(0, eq);
                std::replace(k.begin(), k.end(), '_', '-');
                tokens.push_back(k);
                tokens.push_back(cur.substr(eq + 1));
                continue;
            }
            std::replace(cur.begin(), cur.end(), '_', '-');
        }
        tokens.push_back(std::move(cur));
    }

    bool user_set_draft_max = false;
    bool user_set_spec_ngram = false;
    bool user_set_temp = false;
    bool user_set_top_n_sigma = false;
    bool user_set_load_mode = false;
    bool user_set_lazy_mode = false;
    std::string pending_load_mode;
    bool pending_lazy_mode = false;
    bool cli_reasoning_preserve_val = false;
    bool cli_reasoning_preserve_set = false;
    std::string explicit_tensor_split;
    std::string custom_chat_tmpl;

    try {
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::string arg = tokens[i];

        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= tokens.size()) {
                throw std::invalid_argument("Option " + flag + " requires an argument");
            }
            return tokens[++i];
        };
        auto need_int = [&](const std::string& flag) -> int {
            return std::stoi(need_val(flag));
        };
        auto need_float = [&](const std::string& flag) -> float {
            return std::stof(need_val(flag));
        };

        // 1. Help & Version
        if (arg == "-h" || arg == "--help" || arg == "--usage") {
            if (out_cli) out_cli->show_help = true;
            if (out_server) out_server->show_help = true;
            return true;
        }
        if (arg == "--version" || arg == "-V" || (arg == "-v" && tokens.size() == 1)) {
            if (out_cli) out_cli->show_version = true;
            if (out_server) out_server->show_version = true;
            return true;
        }

        // 2. Alias normalizations
        if (arg == "-ctx" || arg == "--ctx") arg = "-c";
        else if (arg == "--enable-reasoning") arg = "--reasoning";
        else if (arg == "-temp") arg = "--temp";
        else if (arg == "-top-k") arg = "--top-k";
        else if (arg == "-top-p") arg = "--top-p";
        else if (arg == "-min-p") arg = "--min-p";
        else if (arg == "--n-keep") arg = "--keep";
        else if (arg == "--n-predict" || arg == "--predict") arg = "-n";
        else if (arg == "--n-gpu-layers-draft") arg = "--gpu-layers-draft";
        else if (arg == "--spec-draft-ngl") arg = "--gpu-layers-draft";
        else if (arg == "--draft" || arg == "--draft-n" || arg == "--draft-max") arg = "--spec-draft-n-max";
        else if (arg == "--draft-min" || arg == "--draft-n-min") arg = "--spec-draft-n-min";
        else if (arg == "-ng" || arg == "--spec-ngram-size-n" || arg == "--spec-ngram-mod-n-match") arg = "--spec-ngram-simple-size-n";
        else if (arg == "--spec-ngram-size-m") arg = "--spec-ngram-simple-size-m";
        else if (arg == "--spec-ngram-min-hits") arg = "--spec-ngram-simple-min-hits";

        // 3. Diffusion & compatibility flags not in upstream common_arg (or differing semantics)
        if (arg == "--load-mode") {
            pending_load_mode = need_val("--load-mode");
            user_set_load_mode = true;
            continue;
        }
        if (arg == "--ple") {
            out_backend.ple_path = need_val("--ple");
            continue;
        }
        if (arg == "--lazy-mode") {
            pending_lazy_mode = true;
            if (i + 1 < tokens.size()) {
                std::string nxt = to_lower_copy(tokens[i + 1]);
                if (nxt == "on" || nxt == "off" || nxt == "true" || nxt == "false" || nxt == "1" || nxt == "0") {
                    ++i;
                    pending_lazy_mode = (nxt == "on" || nxt == "true" || nxt == "1");
                }
            }
            user_set_lazy_mode = true;
            continue;
        }
        if (arg == "--no-lazy-mode") {
            pending_lazy_mode = false;
            user_set_lazy_mode = true;
            continue;
        }
        if (arg == "--enable-mtp" || arg == "--mtp") {
            out_backend.enable_mtp = true;
            out_params.enable_mtp = true;
            out_flags.enable_mtp = true;
            continue;
        }
        if (arg == "--nextn" || arg == "-nextn") {
            int n = std::max(0, need_int(arg));
            out_backend.nextn = n;
            out_params.nextn = n;
            out_backend.enable_mtp = true;
            out_params.enable_mtp = true;
            out_flags.enable_mtp = true;
            out_flags.nextn = true;
            continue;
        }
        if (arg == "--mtp-vocab-limit") {
            out_backend.mtp_vocab_limit = std::max(0, need_int("--mtp-vocab-limit"));
            out_flags.mtp_vocab_limit = true;
            continue;
        }
        if (arg == "--mode") {
            std::string m = need_val("--mode");
            if (m == "ar") {
                throw std::runtime_error("Autoregressive mode ('ar') has been completely removed. diffusion.gguf only supports 'block' or 'whole'.");
            }
            out_params.mode = (m == "whole" || m == "jacobi-whole") ? DecodeMode::WHOLE : DecodeMode::BLOCK;
            continue;
        }
        if (arg == "--diffusion-steps" || arg == "--diff-steps") {
            out_params.diffusion_steps = std::max(1, need_int(arg));
            out_flags.diffusion_steps = true;
            continue;
        }
        if (arg == "--block-size") {
            out_params.block_size = std::clamp(need_int("--block-size"), 1, 8);
            out_flags.block_size = true;
            continue;
        }
        if (arg == "--sparse-blocks") {
            out_params.sparse_blocks = std::clamp(need_int("--sparse-blocks"), 1, 4);
            out_flags.sparse_blocks = true;
            continue;
        }
        if (arg == "--deltalog-checkpoints") {
            out_params.deltalog_checkpoints = std::max(2, need_int("--deltalog-checkpoints"));
            out_flags.deltalog_checkpoints = true;
            continue;
        }
        if (arg == "--whole-max") {
            out_params.whole_max = need_int("--whole-max");
            continue;
        }
        if (arg == "--init") {
            std::string s = need_val("--init");
            if (s == "random") out_params.init_strategy = InitStrategy::RANDOM;
            else if (s == "pad") out_params.init_strategy = InitStrategy::PAD;
            else if (s == "ngram") out_params.init_strategy = InitStrategy::NGRAM;
            else out_params.init_strategy = InitStrategy::ADAPTIVE_ENTROPY;
            continue;
        }
        if (arg == "--ngram-n") {
            out_params.ngram_n = need_int("--ngram-n");
            continue;
        }
        if (arg == "--ngram-pool" || arg == "--ngram-pool-max") {
            out_params.ngram_pool_max = need_int(arg);
            continue;
        }
        if (arg == "--max-iters") {
            out_params.max_iters = need_int("--max-iters");
            continue;
        }
        if (arg == "--annealed-attn") {
            out_params.annealed_attention = true;
            continue;
        }
        if (arg == "--no-annealed-attn") {
            out_params.annealed_attention = false;
            continue;
        }
        if (arg == "--canvas-eog-trim") {
            out_params.canvas_eog_trim = true;
            continue;
        }
        if (arg == "--no-canvas-eog-trim") {
            out_params.canvas_eog_trim = false;
            continue;
        }
        if (arg == "--boltzmann-beta") {
            out_params.boltzmann_beta = need_float("--boltzmann-beta");
            continue;
        }
        if (arg == "--boltzmann-floor") {
            out_params.boltzmann_floor = need_float("--boltzmann-floor");
            continue;
        }
        if (arg == "--eq-err-thresh") {
            out_params.eq_err_thresh = need_float("--eq-err-thresh");
            continue;
        }
        if (arg == "--eq-entropy-thresh") {
            out_params.eq_entropy_thresh = need_float("--eq-entropy-thresh");
            continue;
        }
        if (arg == "--debug-ar-oracle") {
            out_params.debug_ar_oracle = true;
            continue;
        }
        if (arg == "--rng-mode") {
            std::string s = need_val("--rng-mode");
            out_params.sampling.rng_mode = (s == "llama-compat") ? RngMode::LLAMA_COMPAT : RngMode::POSITIONAL;
            continue;
        }
        if (arg == "--reprobe-hw") {
            out_backend.reprobe_hw = true;
            continue;
        }
        if (arg == "--no-cuda-graph-loop") {
            out_backend.cond_graph_loop = false;
            out_flags.cond_graph = true;
            continue;
        }
        if (arg == "--discard" || arg == "--n-discard") {
            out_params.n_discard = need_int(arg);
            continue;
        }
        if (arg == "--logprobs") {
            out_params.logprobs = true;
            continue;
        }
        if (arg == "--top-logprobs") {
            out_params.top_logprobs = need_int("--top-logprobs");
            out_params.logprobs = true;
            continue;
        }
        if (arg == "--extract-reasoning") {
            out_params.extract_reasoning = true;
            continue;
        }
        if (arg == "--render") {
            std::string r = need_val("--render");
            if (out_cli) {
                if (r == "live") out_cli->render_mode = 1;
                else if (r == "progress") out_cli->render_mode = 2;
                else if (r == "final") out_cli->render_mode = 3;
                else out_cli->render_mode = 0;
            }
            continue;
        }
        if (arg == "--render-fps") {
            int fps = need_int("--render-fps");
            if (out_cli) out_cli->render_fps = fps;
            continue;
        }
        if (arg == "--stats") {
            if (out_cli) out_cli->show_stats = true;
            continue;
        }
        if (arg == "--tokens-out") {
            std::string p = need_val("--tokens-out");
            if (out_cli) out_cli->tokens_out_file = p;
            continue;
        }
        if (arg == "--perf") {
            cp.no_perf = false;
            out_backend.no_perf = false;
            continue;
        }
        if (arg == "--no-flash-attn") {
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            out_flags.flash_attn = true;
            continue;
        }
        if (arg == "-fa" || arg == "--flash-attn") {
            out_flags.flash_attn = true;
            if (i + 1 < tokens.size()) {
                std::string nxt = to_lower_copy(tokens[i + 1]);
                if (nxt == "on" || nxt == "off" || nxt == "auto" || nxt == "true" || nxt == "false" || nxt == "1" || nxt == "0") {
                    ++i;
                    cp.flash_attn_type = (nxt == "off" || nxt == "false" || nxt == "0")
                        ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                        : ((nxt == "auto") ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_ENABLED);
                    continue;
                }
            }
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            continue;
        }
        if (arg == "--lora-scaled") {
            std::string first = need_val("--lora-scaled");
            if (first.find(':') == std::string::npos && i + 1 < tokens.size() && looks_like_float(tokens[i + 1])) {
                std::string scale_s = tokens[++i];
                first = first + ":" + scale_s;
            }
            auto it = arg_map.find("--lora-scaled");
            if (it != arg_map.end() && it->second.first->handler_string) {
                it->second.first->handler_string(cp, first);
            }
            continue;
        }
        if (arg == "--ctx-size-draft") {
            out_params.speculative.draft_ctx_size = need_int("--ctx-size-draft");
            out_flags.draft_ctx_size = true;
            continue;
        }
        if (arg == "--spec-type") {
            std::string st = to_lower_copy(need_val("--spec-type"));
            if (st == "none" || st == "off") {
                out_params.speculative.spec_type.clear();
            } else {
                out_params.speculative.spec_type = st;
            }
            out_flags.spec_type = true;
            continue;
        }
        if (arg == "--draft-margin-min" || arg == "--spec-margin-min") {
            out_params.speculative.draft_margin_min = std::clamp(need_float(arg), 0.0f, 1.0f);
            out_flags.draft_margin_min = true;
            continue;
        }
        if (arg == "--cache-type-k-draft" || arg == "-ctkd") {
            out_params.speculative.draft_cache_type_k = need_val(arg);
            out_flags.draft_cache_type_k = true;
            continue;
        }
        if (arg == "--cache-type-v-draft" || arg == "-ctvd") {
            out_params.speculative.draft_cache_type_v = need_val(arg);
            out_flags.draft_cache_type_v = true;
            continue;
        }
        if (arg == "--spec-adl") {
            out_params.speculative.adaptive_draft_len = true;
            out_flags.spec_adl = true;
            continue;
        }
        if (arg == "--no-spec-adl") {
            out_params.speculative.adaptive_draft_len = false;
            out_flags.spec_adl = true;
            continue;
        }
        if (arg == "--spec-cps") {
            out_params.speculative.candidate_path_search = true;
            out_flags.spec_cps = true;
            continue;
        }
        if (arg == "--no-spec-cps") {
            out_params.speculative.candidate_path_search = false;
            out_flags.spec_cps = true;
            continue;
        }
        if (arg == "--spec-tree") {
            out_params.speculative.tree_verify = true;
            out_flags.spec_tree = true;
            continue;
        }
        if (arg == "--no-spec-tree") {
            out_params.speculative.tree_verify = false;
            out_flags.spec_tree = true;
            continue;
        }
        if (arg == "--spec-suffix") {
            out_params.speculative.suffix_automaton = true;
            out_flags.spec_suffix = true;
            continue;
        }
        if (arg == "--no-spec-suffix") {
            out_params.speculative.suffix_automaton = false;
            out_flags.spec_suffix = true;
            continue;
        }
        if (arg == "--spec-verify-max") {
            out_params.speculative.spec_verify_max = std::clamp(need_int(arg), 2, 32);
            out_flags.spec_verify_max = true;
            continue;
        }
        if (arg == "--reasoning-preserve" || arg == "--no-reasoning-preserve") {
            cli_reasoning_preserve_val = (arg == "--reasoning-preserve");
            cli_reasoning_preserve_set = true;
            // Also forward to common_arg handler below
        }
        if (arg == "--no-extra-bufts") {
            cp.no_extra_bufts = true;
            out_flags.use_extra_bufts = true;
            continue;
        }
        if (arg == "--extra-bufts") {
            cp.no_extra_bufts = false;
            out_flags.use_extra_bufts = true;
            continue;
        }

        // 4. Upstream llama-common option lookup
        auto it = arg_map.find(arg);
        if (it == arg_map.end()) {
            out_error = "Unknown argument: " + arg;
            return false;
        }

        common_arg* opt = it->second.first;
        bool is_pos = it->second.second;

        // Track explicit flags and special fields before executing handler
        if (arg == "--spec-draft-n-max") {
            user_set_draft_max = true;
        } else if (arg == "--spec-ngram-simple-size-n") {
            user_set_spec_ngram = true;
        } else if (arg == "--temp") {
            user_set_temp = true;
        } else if (arg == "--top-n-sigma") {
            user_set_top_n_sigma = true;
        } else if (arg == "-ts" || arg == "--tensor-split") {
            if (i + 1 < tokens.size()) explicit_tensor_split = tokens[i + 1];
        } else if (arg == "--chat-template") {
            if (i + 1 < tokens.size()) custom_chat_tmpl = tokens[i + 1];
        }

        try {
            if (opt->handler_void) {
                record_explicit_flag(arg, {}, out_flags, out_backend);
                opt->handler_void(cp);
            } else if (opt->handler_bool) {
                record_explicit_flag(arg, {}, out_flags, out_backend);
                opt->handler_bool(cp, is_pos);
            } else if (opt->handler_int) {
                std::string val = need_val(arg);
                record_explicit_flag(arg, {val}, out_flags, out_backend);
                opt->handler_int(cp, std::stoi(val));
            } else if (opt->handler_string) {
                std::string val = need_val(arg);
                record_explicit_flag(arg, {val}, out_flags, out_backend);
                opt->handler_string(cp, val);
            } else if (opt->handler_str_str) {
                std::string val1 = need_val(arg);
                std::string val2 = need_val(arg);
                record_explicit_flag(arg, {val1, val2}, out_flags, out_backend);
                opt->handler_str_str(cp, val1, val2);
            }
        } catch (const std::exception& e) {
            out_error = "Error parsing " + arg + ": " + e.what();
            return false;
        }
    }
    } catch (const std::exception& e) {
        out_error = e.what();
        return false;
    }

    // Null-terminate tensor buffer & kv overrides
    if (!cp.tensor_buft_overrides.empty()) {
        cp.tensor_buft_overrides.push_back({nullptr, nullptr});
    }
    if (!cp.kv_overrides.empty()) {
        cp.kv_overrides.emplace_back();
        cp.kv_overrides.back().key[0] = 0;
    }

    // Copy mapped fields into BackendConfig
    out_backend.model_path = cp.model.path;
    if (out_flags.n_ctx && cp.n_ctx > 0) out_backend.n_ctx = cp.n_ctx;
    if (out_flags.n_batch) out_backend.n_batch = cp.n_batch;
    if (out_flags.n_ubatch) out_backend.n_ubatch = cp.n_ubatch;
    if (cp.n_gpu_layers == -2) {
        out_backend.n_gpu_layers = 999;
        out_flags.n_gpu_layers = true;
    } else if (cp.n_gpu_layers >= 0 && out_flags.n_gpu_layers) {
        out_backend.n_gpu_layers = cp.n_gpu_layers;
    }
    if (out_flags.n_threads && cp.cpuparams.n_threads > 0) {
        out_backend.n_threads = cp.cpuparams.n_threads;
    }
    if (out_flags.n_threads_batch && cp.cpuparams_batch.n_threads > 0) {
        out_backend.n_threads_batch = cp.cpuparams_batch.n_threads;
    }
    if (out_flags.flash_attn) {
        out_backend.flash_attn = (cp.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED);
    }
    out_backend.swa_full = cp.swa_full;
    out_backend.kv_unified = cp.kv_unified;
    out_backend.no_perf = cp.no_perf;
    out_backend.no_warmup = !cp.warmup;
    out_backend.offload_kqv = !cp.no_kv_offload;
    out_backend.no_kv_offload = cp.no_kv_offload;
    out_backend.op_offload = !cp.no_op_offload;
    out_backend.ctx_shift = cp.ctx_shift;

    out_backend.devices = cp.devices;
    out_backend.tensor_buft_overrides = cp.tensor_buft_overrides;
    out_backend.kv_overrides = cp.kv_overrides;
    out_backend.cache_ram_mib = cp.cache_ram_mib;
    out_backend.use_mmap = cp.use_mmap;
    out_backend.use_direct_io = cp.use_direct_io;
    out_backend.use_mlock = cp.use_mlock;
    out_backend.check_tensors = cp.check_tensors;
    out_backend.use_extra_bufts = !cp.no_extra_bufts;
    out_backend.no_host = cp.no_host;

    // Compatibility flags applied after general mmap/dio flags so explicit --load-mode / --lazy-mode win when passed
    if (user_set_load_mode) {
        try {
            apply_load_mode(pending_load_mode, out_backend, out_flags);
        } catch (const std::exception& e) {
            out_error = e.what();
            return false;
        }
    }
    if (user_set_lazy_mode) {
        apply_lazy_mode(pending_lazy_mode, out_backend, out_flags);
    }

    if (out_flags.split_mode) {
        if (cp.split_mode == LLAMA_SPLIT_MODE_NONE) out_backend.split_mode = 0;
        else if (cp.split_mode == LLAMA_SPLIT_MODE_ROW) out_backend.split_mode = 2;
        else if (cp.split_mode == LLAMA_SPLIT_MODE_TENSOR) out_backend.split_mode = 3;
        else out_backend.split_mode = 1;
    }
    if (out_flags.main_gpu) out_backend.main_gpu = cp.main_gpu;
    if (out_flags.tensor_split) out_backend.tensor_split_str = explicit_tensor_split;

    out_backend.mmproj_path = cp.mmproj.path;
    out_backend.mmproj_use_gpu = cp.mmproj_use_gpu;
    out_backend.no_mmproj = cp.no_mmproj;

    out_backend.use_jinja = cp.use_jinja;
    out_backend.enable_reasoning = cp.enable_reasoning;
    out_backend.reasoning_format = reasoning_format_to_str(cp.reasoning_format);
    out_backend.reasoning_preserve_set = cli_reasoning_preserve_set;
    out_backend.reasoning_preserve = cli_reasoning_preserve_val;
    out_backend.custom_chat_template = !custom_chat_tmpl.empty() ? custom_chat_tmpl : cp.chat_template;
    out_backend.chat_template_kwargs = cp.default_template_kwargs;

    if (!cp.lora_adapters.empty()) {
        for (const auto& l : cp.lora_adapters) {
            out_backend.loras.emplace_back(l.path, l.scale);
        }
    }
    if (!cp.control_vectors.empty()) {
        out_backend.control_vector_path = cp.control_vectors[0].fname;
        out_backend.control_vector_scale = cp.control_vectors[0].strength;
    }
    out_backend.control_vector_layer_start = cp.control_vector_layer_start;
    out_backend.control_vector_layer_end = cp.control_vector_layer_end;

    if (out_flags.cache_type_k) out_backend.cache_type_k = ggml_type_to_str(cp.cache_type_k);
    if (out_flags.cache_type_v) out_backend.cache_type_v = ggml_type_to_str(cp.cache_type_v);

    if (cp.rope_scaling_type != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        out_backend.rope_scaling_type = static_cast<int32_t>(cp.rope_scaling_type);
    }
    if (cp.rope_freq_base > 0.0f) out_backend.rope_freq_base = cp.rope_freq_base;
    if (cp.rope_freq_scale > 0.0f) out_backend.rope_freq_scale = cp.rope_freq_scale;
    if (cp.yarn_ext_factor >= 0.0f) out_backend.yarn_ext_factor = cp.yarn_ext_factor;
    if (cp.yarn_attn_factor > 0.0f) out_backend.yarn_attn_factor = cp.yarn_attn_factor;
    if (cp.yarn_beta_fast > 0.0f) out_backend.yarn_beta_fast = cp.yarn_beta_fast;
    if (cp.yarn_beta_slow > 0.0f) out_backend.yarn_beta_slow = cp.yarn_beta_slow;
    if (cp.yarn_orig_ctx > 0) out_backend.yarn_orig_ctx = static_cast<uint32_t>(cp.yarn_orig_ctx);

    if (!cp.path_prompt_cache.empty()) {
        out_backend.prompt_cache_path = cp.path_prompt_cache;
        out_params.prompt_cache_path = cp.path_prompt_cache;
    }
    out_backend.prompt_cache_ro = cp.prompt_cache_ro;
    out_params.prompt_cache_ro = cp.prompt_cache_ro;
    out_backend.prompt_cache_all = cp.prompt_cache_all;
    out_params.prompt_cache_all = cp.prompt_cache_all;

    if (cp.n_parallel > 0) out_backend.n_seq_max = cp.n_parallel;
    out_backend.embeddings = cp.embedding;
    if (cp.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED) {
        out_backend.pooling_type = static_cast<int32_t>(cp.pooling_type);
    }

    // Populate GenParams
    if (cp.n_predict > 0) out_params.n_predict = cp.n_predict;
    out_params.ctx_shift = cp.ctx_shift;
    out_params.n_keep = cp.n_keep;
    out_params.stop_strings.insert(out_params.stop_strings.end(), cp.antiprompt.begin(), cp.antiprompt.end());
    out_params.media_paths = cp.image;

    if (user_set_temp) out_params.sampling.temp = cp.sampling.temp;
    out_params.sampling.dynatemp_range = cp.sampling.dynatemp_range;
    out_params.sampling.dynatemp_exponent = cp.sampling.dynatemp_exponent;
    out_params.sampling.top_k = cp.sampling.top_k;
    out_params.sampling.top_p = cp.sampling.top_p;
    out_params.sampling.min_p = cp.sampling.min_p;
    out_params.sampling.typical_p = cp.sampling.typ_p;
    out_params.sampling.xtc_probability = cp.sampling.xtc_probability;
    out_params.sampling.xtc_threshold = cp.sampling.xtc_threshold;
    out_params.sampling.repeat_penalty = cp.sampling.penalty_repeat;
    out_params.sampling.repeat_last_n = cp.sampling.penalty_last_n;
    out_params.sampling.presence_penalty = cp.sampling.penalty_present;
    out_params.sampling.frequency_penalty = cp.sampling.penalty_freq;
    out_params.sampling.dry_multiplier = cp.sampling.dry_multiplier;
    out_params.sampling.dry_base = cp.sampling.dry_base;
    out_params.sampling.dry_allowed_length = cp.sampling.dry_allowed_length;
    out_params.sampling.dry_penalty_last_n = cp.sampling.dry_penalty_last_n;
    out_params.sampling.mirostat = cp.sampling.mirostat;
    out_params.sampling.mirostat_tau = cp.sampling.mirostat_tau;
    out_params.sampling.mirostat_eta = cp.sampling.mirostat_eta;
    if (user_set_top_n_sigma) out_params.sampling.top_n_sigma = cp.sampling.top_n_sigma;
    out_params.sampling.adaptive_p_target = cp.sampling.adaptive_target;
    out_params.sampling.adaptive_p_decay = cp.sampling.adaptive_decay;
    out_params.sampling.grammar = cp.sampling.grammar.grammar;
    out_params.sampling.seed = cp.sampling.seed;
    for (const auto& lb : cp.sampling.logit_bias) {
        out_params.sampling.logit_bias.push_back({lb.token, lb.bias});
    }

    // Reasoning parameters
    out_params.reasoning_enable = cp.enable_reasoning;
    out_params.reasoning_format = out_backend.reasoning_format;
    out_params.reasoning_budget = cp.sampling.reasoning_budget_tokens;
    out_params.reasoning_budget_message = cp.sampling.reasoning_budget_message;
    out_params.reasoning_preserve = cli_reasoning_preserve_val;
    if (cp.reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK ||
        cp.reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY ||
        cp.enable_reasoning == 1 ||
        cp.sampling.reasoning_budget_tokens >= 0) {
        out_params.extract_reasoning = true;
    }

    // Strictly opt-in speculative decoding parameters (OFF unless user enables -md / --draft-max / --spec-type / -lcs / -lcd)
    out_params.speculative.draft_model_path = cp.speculative.draft.mparams.path;
    if (out_flags.draft_gpu_layers) {
        out_params.speculative.draft_gpu_layers = (cp.speculative.draft.n_gpu_layers == -2) ? 999 : cp.speculative.draft.n_gpu_layers;
    }
    if (user_set_draft_max) {
        out_params.speculative.draft_max = cp.speculative.draft.n_max;
        out_flags.draft_max = true;
    } else if (!out_params.speculative.draft_model_path.empty() ||
               !cp.speculative.ngram_cache.lookup_cache_static.empty() ||
               !cp.speculative.ngram_cache.lookup_cache_dynamic.empty()) {
        out_params.speculative.draft_max = 4;
    }
    out_params.speculative.draft_min = cp.speculative.draft.n_min;
    out_params.speculative.draft_p_min = cp.speculative.draft.p_min;
    out_params.speculative.draft_p_split = cp.speculative.draft.p_split;
    out_params.speculative.lookup_cache_static = cp.speculative.ngram_cache.lookup_cache_static;
    out_params.speculative.lookup_cache_dynamic = cp.speculative.ngram_cache.lookup_cache_dynamic;
    if (!out_flags.spec_type && !cp.speculative.types.empty() && cp.speculative.types[0] != COMMON_SPECULATIVE_TYPE_NONE) {
        out_params.speculative.spec_type = common_speculative_type_name_str(cp.speculative.types);
    }
    if (user_set_spec_ngram) {
        out_params.speculative.spec_ngram_size_n = cp.speculative.ngram_simple.size_n;
        out_params.ngram_n = cp.speculative.ngram_simple.size_n;
    }
    // Enable unified multi-seq tree verification slots ONLY when user opted into SpecDec/MTP and tree verify
    out_backend.enable_spec_tree =
        (out_params.speculative.is_enabled() || out_backend.enable_mtp) &&
        out_params.speculative.tree_verify;

    // Populate target-specific options
    const std::string numa_str = numa_to_str(cp.numa);
    if (out_cli) {
        out_cli->prompt = cp.prompt;
        out_cli->prompt_file = cp.prompt_file;
        out_cli->media_paths = cp.image;
        out_cli->conversation = cp.interactive || cp.interactive_first || (cp.conversation_mode == COMMON_CONVERSATION_MODE_ENABLED);
        out_cli->single_turn = cp.single_turn;
        out_cli->system_prompt = cp.system_prompt;
        out_cli->custom_chat_template = !custom_chat_tmpl.empty() ? custom_chat_tmpl : cp.chat_template;
        out_cli->no_color = !cp.use_color;
        out_cli->numa_mode = numa_str;
        if (cp.simple_io) out_cli->render_mode = 3;
    }
    if (out_server) {
        if (!cp.hostname.empty()) out_server->host = cp.hostname;
        if (cp.port > 0) out_server->port = cp.port;
        if (!cp.api_keys.empty()) out_server->api_key = cp.api_keys.front();
        if (cp.n_parallel > 0) out_server->n_parallel = cp.n_parallel;
        out_server->numa_mode = numa_str;
    }

    return true;
}

void print_diffusion_help(DiffusionTarget target) {
    if (target == DiffusionTarget::SERVER) {
        std::cout << "Usage: diffusion-server -m <model.gguf> [options]\n\n"
                  << "Server Options:\n"
                  << "  --host HOST                     Host address to listen on (default: 127.0.0.1)\n"
                  << "  --port PORT                     Port to listen on (default: 4096)\n"
                  << "  -np, --parallel N               Number of concurrent slots (default: 1)\n"
                  << "  --api-key KEY                   Optional Bearer API key\n\n";
    } else {
        std::cout << "Usage: diffusion-cli -m <model.gguf> [options]\n\n"
                  << "CLI Options:\n"
                  << "  -p, --prompt TEXT               Input prompt\n"
                  << "  -f, --file PATH                 Read prompt from file\n"
                  << "  -cnv, --conversation, -i        Run interactive chat REPL\n"
                  << "  -sys, --system-prompt S         System prompt\n"
                  << "  --render STYLE                  auto, live, progress, final\n"
                  << "  --render-fps N                  Live render FPS (default: 30)\n"
                  << "  --stats                         Print JSON timing and token stats\n"
                  << "  --tokens-out PATH               Dump generated token IDs to file\n\n";
    }

    std::cout << "Hardware, Loading & llama.cpp Parity Options:\n"
              << "  -m, --model PATH                Path to GGUF model file (required)\n"
              << "  -c, --ctx-size, -ctx N          Context size (default: auto-tuned from VRAM)\n"
              << "  -b, --batch-size N              Logical batch size (default: 2048)\n"
              << "  -ub, --ubatch-size N            Physical micro-batch size (default: auto)\n"
              << "  -t, --threads N                 CPU threads (default: auto)\n"
              << "  -tb, --threads-batch N          CPU threads for batch processing\n"
              << "  -ngl, --n-gpu-layers N|auto|all GPU offload layers (default: auto)\n"
              << "  -sm, --split-mode MODE          Multi-GPU split: none, layer (auto), row, tensor\n"
              << "  -mg, --main-gpu N               Main GPU index\n"
              << "  -ts, --tensor-split S           Fraction of model per GPU (e.g. '50,50')\n"
              << "  -fa, --flash-attn [on|off|auto] Flash Attention\n"
              << "  --no-flash-attn                 Disable Flash Attention\n"
              << "  -ctk, --cache-type-k TYPE       KV cache K type (f16, q8_0, q4_0, ...)\n"
              << "  -ctv, --cache-type-v TYPE       KV cache V type (f16, q8_0, q4_0, ...)\n"
              << "  -ot, --override-tensor PAT=BUFT Override tensor buffer placement (e.g. blk\\..*\\.ffn_.*_exps=CPU)\n"
              << "  -cmoe, --cpu-moe                Keep all MoE expert weights on CPU\n"
              << "  -ncmoe, --n-cpu-moe N           Keep first N layers' MoE expert weights on CPU\n"
              << "  -cram, --cache-ram N            Prompt RAM cache limit in MiB (-1=unlimited, 0=disable)\n"
              << "  --load-mode MODE                Loader compat alias: mmap, direct, no-mmap, eager\n"
              << "  --ple PATH                      External PLE n-gram embedding GGUF sidecar path\n"
              << "  --lazy-mode [on|off] / --no-lazy-mode Defer weight paging / skip eager warmup\n"
              << "  -dio, --direct-io / --no-direct-io Toggle direct disk I/O\n"
              << "  --mmap / --no-mmap              Toggle memory-mapped weights\n"
              << "  --mlock                         Force lock model weights in RAM\n"
              << "  --no-extra-bufts                Disable weight repacking extra buffers\n"
              << "  --no-host                       Bypass host buffer allowance\n"
              << "  -nkvo, --no-kv-offload          Keep KV cache in host RAM\n"
              << "  --reprobe-hw                    Force re-run GPU/PCIe calibration\n"
              << "  --no-cuda-graph-loop            Disable CUDA 13 conditional graph loop\n\n"
              << "Multimodal, Jinja & Reasoning Options:\n"
              << "  -mm, --mmproj PATH              Multimodal vision projector GGUF path\n"
              << "  --mmproj-offload / --no-mmproj-offload Offload vision projector to GPU (default: on)\n"
              << "  --mmproj-auto / --no-mmproj     Enable/disable automatic multimodal projector\n"
              << "  --image PATH[,PATH...]          Image file(s) for multimodal prompt\n"
              << "  --jinja / --no-jinja            Use Jinja chat template engine (default: on)\n"
              << "  --chat-template T               Custom Jinja or built-in template name\n"
              << "  --chat-template-file PATH       Load custom chat template from file\n"
              << "  --chat-template-kwargs JSON     Extra JSON kwargs passed to chat template\n"
              << "  -rea, --reasoning on|off|auto   Enable/disable thinking in chat templates\n"
              << "  --reasoning-format FMT          none, deepseek, deepseek-legacy, auto\n"
              << "  --reasoning-budget N            Thinking token limit (-1=unrestricted, 0=immediate)\n"
              << "  --reasoning-budget-message S    Message injected before closing </think>\n"
              << "  --reasoning-preserve / --no-reasoning-preserve Keep thinking across turns\n"
              << "  --extract-reasoning             Extract <think>...</think> into reasoning_content\n\n"
              << "Opt-In Speculative & MTP Options (OFF by default):\n"
              << "  --enable-mtp, --mtp             Enable Multi-Token Prediction (NextN) layers\n"
              << "  --mtp-vocab-limit N             MTP FR-Spec LM head vocab shortlist (0=full vocab, default=auto)\n"
              << "  --nextn N                       Number of NextN prediction steps/layers\n"
              << "  -md, --model-draft PATH         Draft model GGUF for speculative diffusion\n"
              << "  -ngld, --gpu-layers-draft N     GPU layers for draft model (auto when enabled)\n"
              << "  --ctx-size-draft N              Draft model context size (auto when enabled)\n"
              << "  -ctkd / -ctvd TYPE              Draft KV cache K/V type (auto when enabled)\n"
              << "  --draft-max N / --draft-min N   Max/min tokens drafted per block\n"
              << "  --draft-p-min FLOAT             Draft stopping probability threshold\n"
              << "  --draft-margin-min FLOAT        Prophet top-2 confidence margin cutoff\n"
              << "  --spec-adl / --no-spec-adl      Toggle DiffuSpec adaptive draft length (default: on when spec/MTP enabled)\n"
              << "  --spec-cps / --no-spec-cps      Toggle DFlash2/DiffuSpec candidate path search (default: on when spec/MTP enabled)\n"
              << "  --spec-tree / --no-spec-tree    Toggle Top-2 speculative tree verification (default: on when spec/MTP enabled)\n"
              << "  --spec-suffix / --no-spec-suffix Toggle Tier-0 suffix automaton drafting (default: on when spec/MTP enabled)\n"
              << "  --spec-verify-max N             Max target verification width W (2..32, 0=auto)\n"
              << "  --spec-type TYPE                Speculative method (draft-dflash, draft-eagle3, draft-simple, suffix, ngram-*)\n"
              << "  -ng, --spec-ngram-size-n N      N-gram lookup size\n"
              << "  -lcs / -lcd PATH                Static/dynamic lookup cache files\n\n"
              << "Diffusion Engine & Sampling Options:\n"
              << "  --mode block|whole              Diffusion mode (whole default)\n"
              << "  --diffusion-steps N             Diffusion passes per horizon\n"
              << "  --block-size N                  Micro-block width (1..8)\n"
              << "  --sparse-blocks K               Parallel blocks per sparse wave (1..4)\n"
              << "  --deltalog-checkpoints N        Async DeltaLog checkpoints (auto)\n"
              << "  -n, --n-predict N               Max generated tokens\n"
              << "  --temp, --top-k, --top-p, --min-p, --dry-*, --xtc-*, --mirostat*, -l, -j, --grammar, -s\n";
}

} // namespace diffusion

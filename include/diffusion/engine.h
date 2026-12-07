#pragma once

#include "events.h"
#include <cstdint>
#include <string>
#include <vector>

namespace diffusion {

enum class DecodeMode {
    BLOCK = 0,
    WHOLE
};

enum class InitStrategy {
    ADAPTIVE_ENTROPY = 0,
    NGRAM,
    RANDOM,
    PAD
};

enum class RngMode {
    POSITIONAL = 0,
    LLAMA_COMPAT
};

struct SamplerParams {
    float temp = 0.8f;
    float dynatemp_range = 0.0f;
    float dynatemp_exponent = 1.0f;
    int32_t top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float typical_p = 1.0f;
    float xtc_probability = 0.0f;
    float xtc_threshold = 0.1f;

    // Penalties
    float repeat_penalty = 1.0f;
    int32_t repeat_last_n = 64;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;

    // DRY
    float dry_multiplier = 0.0f;
    float dry_base = 1.75f;
    int32_t dry_allowed_length = 2;
    int32_t dry_penalty_last_n = -1;

    // Mirostat
    int32_t mirostat = 0; // 0=disabled, 1=v1, 2=v2
    float mirostat_tau = 5.0f;
    float mirostat_eta = 0.1f;

    // Logit bias (token_id -> bias value)
    std::vector<std::pair<int32_t, float>> logit_bias;

    // Additional samplers
    float top_n_sigma = 0.0f;
    float adaptive_p_target = -1.0f;
    float adaptive_p_decay = 0.9f;
    bool infill = false;

    // Grammar & constraints
    std::string grammar;
    std::string json_schema;

    uint32_t seed = 42;
    RngMode rng_mode = RngMode::POSITIONAL;
};

struct LogprobItem {
    int32_t token = 0;
    std::string piece;
    float logprob = 0.0f;
};

struct TokenLogprobs {
    int32_t token = 0;
    std::string piece;
    float logprob = 0.0f;
    std::vector<LogprobItem> top_logprobs;
};

struct SpeculativeConfig {
    std::string draft_model_path;       // -md / --model-draft
    int32_t draft_gpu_layers = -1;      // -ngld / --gpu-layers-draft (-1 = auto if draft enabled)
    int32_t draft_ctx_size = 0;         // --ctx-size-draft (0 = auto if draft enabled)
    std::string draft_cache_type_k;     // --cache-type-k-draft (empty = auto if draft enabled)
    std::string draft_cache_type_v;     // --cache-type-v-draft (empty = auto if draft enabled)
    int32_t draft_max = 0;              // --draft / --draft-max / --draft-n (0 = OFF unless other spec flag set)
    int32_t draft_min = 0;              // --draft-min
    float   draft_p_min = 0.0f;         // --draft-p-min
    float   draft_p_split = 0.0f;       // --draft-p-split
    float   draft_margin_min = 0.0f;    // --draft-margin-min (Prophet top-2 margin cutoff; 0 = auto if enabled)
    bool    adaptive_draft_len = true;  // --spec-adl / --no-spec-adl (DiffuSpec ADL; only active when spec/MTP enabled)
    bool    candidate_path_search = true; // --spec-cps / --no-spec-cps (DFlash2/DiffuSpec Top-K path selection)
    bool    tree_verify = true;         // --spec-tree / --no-spec-tree (Top-2 tree verify; only active when spec/MTP enabled)
    bool    suffix_automaton = true;    // --spec-suffix / --no-spec-suffix (Tier-0 suffix matcher; only active when spec/MTP enabled)
    int32_t spec_verify_max = 0;        // --spec-verify-max N (0 = auto, capped at 32; only active when spec/MTP enabled)
    std::string draft_split_mode;
    std::string spec_type;              // --spec-type (none|draft-simple|draft-dflash|draft-eagle3|suffix|ngram-*)
    int32_t spec_ngram_size_n = 12;     // -ng / --spec-ngram-size-n
    int32_t spec_ngram_size_m = 48;     // --spec-ngram-size-m
    int32_t spec_ngram_min_hits = 1;    // --spec-ngram-min-hits
    std::string lookup_cache_static;    // -lcs / --lookup-cache-static
    std::string lookup_cache_dynamic;   // -lcd / --lookup-cache-dynamic

    bool is_enabled() const {
        return !draft_model_path.empty() || draft_max > 0 || !spec_type.empty() ||
               !lookup_cache_static.empty() || !lookup_cache_dynamic.empty();
    }
};

struct MediaInput {
    std::string path;
    std::vector<uint8_t> raw_bytes;
};

struct GenParams {
    int32_t n_predict = 2048;
    DecodeMode mode = DecodeMode::WHOLE;
    int32_t diffusion_steps = 3; // Default M=3 multi-pass discrete denoising schedule
    int32_t whole_max = 512;
    InitStrategy init_strategy = InitStrategy::ADAPTIVE_ENTROPY;
    int32_t ngram_n = 3;
    int32_t ngram_pool_max = 4096;
    int32_t max_iters = 0; // 0 = default (n_predict + 8)

    // Hybrid Annealed Diffusion Attention & K=2 Branch Budget
    bool annealed_attention = false;
    float entropy_fork_threshold = 0.85f;
    float entropy_det_threshold = 0.40f;
    float max_branch_ratio = 0.20f;
    float momentum_beta = 0.30f;
    int32_t multi_candidate_k = 2;

    // Lock-Free Whole-Output Asynchronous Sparse Random-Block Diffusion
    int32_t block_size = 4;               // Micro-block size b (2, 4, 6, or 8)
    int32_t sparse_blocks = 1;            // Distinct blocks k sampled per pass (W_sparse = k * b)
    int32_t deltalog_checkpoints = 0;     // 0 = auto-tuned by SystemTuner based on VRAM headroom
    bool canvas_eog_trim = true;          // Soft EOG-bounded dynamic active span (100% overwritable)
    float boltzmann_beta = 3.0f;          // Inverse temperature for Boltzmann/Gibbs block sampling
    float boltzmann_floor = 0.02f;        // Non-zero revisit floor so EVERY block remains overwritable
    float eq_err_thresh = 0.06f;          // Global approximate fast-exit mean error bound
    float eq_entropy_thresh = 0.15f;      // Global approximate fast-exit mean entropy bound
    bool debug_ar_oracle = false;         // Explicit unit-test-only AR oracle (strictly off by default)

    // Prompt cache options
    std::string prompt_cache_path;
    bool prompt_cache_ro = false;
    bool prompt_cache_all = false;

    // Context management
    bool ctx_shift = true;
    int32_t n_keep = 0;
    int32_t n_discard = 0;

    // Logprobs
    bool logprobs = false;
    int32_t top_logprobs = 0;

    // Reasoning extraction (<think> ... </think>)
    bool extract_reasoning = false;
    int32_t reasoning_budget = -1; // -1 = unrestricted, 0 = immediate end, N > 0 = token budget
    int32_t reasoning_enable = -1; // -1 = auto, 0 = off, 1 = on (-rea / --reasoning)
    std::string reasoning_format = "auto"; // none, deepseek, deepseek-legacy, auto
    std::string reasoning_budget_message;
    bool reasoning_preserve = false;

    // Strictly opt-in speculative decoding & MTP (OFF by default)
    SpeculativeConfig speculative;
    bool enable_mtp = false;
    int32_t nextn = 0;

    // Multimodal media inputs (--image / image_url) and internal prefill handoff
    std::vector<std::string> media_paths;
    int32_t prefilled_pos_end = 0;

    // Multi-sequence slot id
    int32_t seq_id = 0;

    std::vector<std::string> stop_strings;
    SamplerParams sampling;
};

struct GenResult {
    std::vector<int32_t> tokens;
    std::string text;
    std::string reasoning_content;
    std::vector<TokenLogprobs> token_logprobs;
    int iterations = 0;
    double tok_per_iter = 0.0;
    double tok_per_s = 0.0;
    double total_time_ms = 0.0;
    StopReason stop_reason = StopReason::NONE;

    // Diffusion telemetry (C_effective KPI)
    int cumulative_active_work = 0;
    int total_diffusion_passes = 0;
    double avg_active_tokens_per_pass = 0.0;
    int total_blocks = 0;
    double avg_passes_per_block = 0.0;

    // Opt-in speculative decoding / MTP telemetry (0 when disabled)
    int spec_drafted_tokens = 0;
    int spec_accepted_tokens = 0;
    double spec_accept_rate = 0.0;
    double spec_avg_draft_len = 0.0;
};

} // namespace diffusion

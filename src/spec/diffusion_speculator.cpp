#include "spec/diffusion_speculator.h"
#include "kernels/reduce_logits.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>

namespace diffusion {

DiffusionSpeculator::DiffusionSpeculator(const SpeculativeConfig& cfg, const BackendConfig& target_cfg)
    : cfg_(cfg) {
    if (!cfg_.is_enabled()) {
        return;
    }

    if (!cfg_.draft_model_path.empty()) {
        BackendConfig dcfg = target_cfg;
        dcfg.model_path = cfg_.draft_model_path;
        dcfg.n_gpu_layers = (cfg_.draft_gpu_layers >= 0) ? cfg_.draft_gpu_layers : target_cfg.n_gpu_layers;
        dcfg.n_ctx = (cfg_.draft_ctx_size > 0) ? cfg_.draft_ctx_size : target_cfg.n_ctx;
        dcfg.split_mode = 0; // Draft model uses single main GPU for lowest latency
        dcfg.tensor_split_str.clear();
        dcfg.enable_mtp = false;
        dcfg.nextn = 0;
        dcfg.mmproj_path.clear();
        dcfg.loras.clear();
        dcfg.control_vector_path.clear();
        dcfg.tensor_buft_overrides.clear();
        dcfg.tensor_buft_override_specs.clear();
        dcfg.cpu_moe = false;
        dcfg.n_cpu_moe = 0;
        dcfg.cond_graph_loop = false;
        dcfg.no_warmup = true;
        draft_backend_ = std::make_unique<BackendLlama>(dcfg);
        std::cerr << "[speculative] Loaded draft model: " << cfg_.draft_model_path
                  << " (ngld=" << dcfg.n_gpu_layers << ", draft_max=" << cfg_.draft_max << ")\n";
    }

    const bool has_ngram_spec =
        !cfg_.lookup_cache_static.empty() ||
        !cfg_.lookup_cache_dynamic.empty() ||
        cfg_.spec_type.find("ngram") != std::string::npos;

    if (has_ngram_spec) {
        use_ngram_cache_ = true;
        if (!cfg_.lookup_cache_static.empty() && std::filesystem::exists(cfg_.lookup_cache_static)) {
            nc_static_ = common_ngram_cache_load(cfg_.lookup_cache_static);
        }
        if (!cfg_.lookup_cache_dynamic.empty() && std::filesystem::exists(cfg_.lookup_cache_dynamic)) {
            nc_dynamic_ = common_ngram_cache_load(cfg_.lookup_cache_dynamic);
        }
    }
}

DiffusionSpeculator::~DiffusionSpeculator() {
    if (use_ngram_cache_ && !cfg_.lookup_cache_dynamic.empty() && !nc_dynamic_.empty()) {
        try {
            common_ngram_cache_save(nc_dynamic_, cfg_.lookup_cache_dynamic);
        } catch (...) {
        }
    }
}

bool DiffusionSpeculator::is_ready() const {
    return (draft_backend_ != nullptr) || use_ngram_cache_;
}

void DiffusionSpeculator::reset_sequence(int32_t seq_id) {
    draft_kv_tokens_.clear();
    observed_tokens_.clear();
    nc_context_cursor_ = 0;
    if (draft_backend_) {
        draft_backend_->kv_clear(seq_id);
    }
}

void DiffusionSpeculator::observe(const std::vector<int32_t>& tokens) {
    if (!use_ngram_cache_ || tokens.empty()) return;
    observed_tokens_.insert(observed_tokens_.end(), tokens.begin(), tokens.end());
    const int n_new = static_cast<int>(observed_tokens_.size() - nc_context_cursor_);
    if (n_new > 0 && observed_tokens_.size() >= 4) {
        const int n_min = std::clamp(cfg_.spec_ngram_min_hits > 0 ? 2 : 2, 2, 4);
        const int n_max = std::clamp(cfg_.spec_ngram_size_n, 4, 16);
        std::vector<llama_token> data(observed_tokens_.begin(), observed_tokens_.end());
        common_ngram_cache_update(nc_context_, n_min, n_max, data, n_new, false);
        if (!cfg_.lookup_cache_dynamic.empty()) {
            common_ngram_cache_update(nc_dynamic_, n_min, n_max, data, n_new, false);
        }
        nc_context_cursor_ = observed_tokens_.size();
    }
}

int DiffusionSpeculator::propose(
    const std::vector<int32_t>& prefix,
    int n_max,
    std::vector<int32_t>& out_tokens,
    std::vector<float>& out_probs
) {
    out_tokens.clear();
    out_probs.clear();
    if (prefix.empty() || n_max <= 0 || !is_ready()) {
        return 0;
    }

    const int target_n = (cfg_.draft_max > 0) ? std::min(n_max, cfg_.draft_max) : std::min(n_max, 4);

    // 1. N-gram lookup cache drafting (if enabled)
    if (use_ngram_cache_ && (!nc_context_.empty() || !nc_dynamic_.empty() || !nc_static_.empty())) {
        std::vector<llama_token> inp(prefix.begin(), prefix.end());
        std::vector<llama_token> draft_seq = { prefix.back() };
        common_ngram_cache_draft(inp, draft_seq, target_n, 2, std::clamp(cfg_.spec_ngram_size_n, 4, 16),
                                 nc_context_, nc_dynamic_, nc_static_);
        for (size_t i = 1; i < draft_seq.size(); ++i) {
            out_tokens.push_back(draft_seq[i]);
            out_probs.push_back(0.65f);
        }
        if (!out_tokens.empty()) {
            return static_cast<int>(out_tokens.size());
        }
    }

    // 2. Draft model auto-rollout (-md / --model-draft)
    if (!draft_backend_) {
        return 0;
    }

    const int n_vocab = draft_backend_->n_vocab();
    // Sync draft KV cache prefix efficiently
    int lcp = 0;
    const int lim = std::min(static_cast<int>(prefix.size()), static_cast<int>(draft_kv_tokens_.size()));
    while (lcp < lim && prefix[lcp] == draft_kv_tokens_[lcp]) {
        ++lcp;
    }
    if (lcp < static_cast<int>(draft_kv_tokens_.size())) {
        draft_backend_->kv_truncate(lcp, 0);
        draft_kv_tokens_.resize(static_cast<size_t>(lcp));
    }

    LogitsView lv{};
    if (lcp < static_cast<int>(prefix.size())) {
        const int rem = static_cast<int>(prefix.size()) - lcp;
        lv = draft_backend_->eval(prefix.data() + lcp, rem, lcp, false, 0);
        draft_kv_tokens_.insert(draft_kv_tokens_.end(), prefix.begin() + lcp, prefix.end());
    } else if (!prefix.empty()) {
        const int last_pos = static_cast<int>(prefix.size()) - 1;
        draft_backend_->kv_truncate(last_pos, 0);
        draft_kv_tokens_.resize(static_cast<size_t>(last_pos));
        lv = draft_backend_->eval(&prefix.back(), 1, last_pos, false, 0);
        draft_kv_tokens_.push_back(prefix.back());
    }

    if (!lv.data) return 0;

    int cur_pos = static_cast<int>(prefix.size());
    for (int step = 0; step < target_n; ++step) {
        kernels::LogitsReduction4 red{};
        kernels::reduce_logits_cpu_top4(lv.data, static_cast<size_t>(n_vocab), 1, &red);
        if (red.tok[0] < 0) break;
        if (step >= cfg_.draft_min && cfg_.draft_p_min > 0.0f && red.prob[0] < cfg_.draft_p_min) {
            break;
        }
        out_tokens.push_back(red.tok[0]);
        out_probs.push_back(red.prob[0]);

        if (step + 1 < target_n) {
            lv = draft_backend_->eval(&red.tok[0], 1, cur_pos, false, 0);
            draft_kv_tokens_.push_back(red.tok[0]);
            cur_pos += 1;
            if (!lv.data) break;
        }
    }

    return static_cast<int>(out_tokens.size());
}

} // namespace diffusion

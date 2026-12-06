#include "engine.h"
#include "init_guess.h"
#include "mtmd/mtmd_adapter.h"
#include "scheduler_diffusion.h"
#include "os/os_tuning.h"
#include <algorithm>
#include <stdexcept>

namespace diffusion {

Engine::Engine(const BackendConfig& config)
    : config_(config) {
    os::tune_process_for_inference();
    backend_ = std::make_unique<BackendLlama>(config);
    tokenizer_ = std::make_unique<TokenizerLlama>(backend_->raw_vocab());
    chat_formatter_ = std::make_unique<ChatLlama>(backend_->raw_model(), config);
    if (!config.mmproj_path.empty() && !config.no_mmproj) {
        vision_ = std::make_unique<mtmd::ClipVisionContext>();
        if (!vision_->load(config.mmproj_path, config.mmproj_use_gpu, config.main_gpu,
                           config.n_threads > 0 ? config.n_threads : 4)) {
            throw std::runtime_error("Failed to load multimodal projector: " + config.mmproj_path);
        }
    }
}

Engine::~Engine() {
    os::restore_process_tuning();
}

GenResult Engine::generate(
    const std::string& prompt,
    const GenParams& params,
    const StepCallback& callback
) {
    if (prompt.empty() && params.media_paths.empty()) return GenResult{};
    if (!params.media_paths.empty()) {
        std::vector<MediaInput> media;
        media.reserve(params.media_paths.size());
        for (const auto& mp : params.media_paths) {
            MediaInput mi;
            mi.path = mp;
            media.push_back(std::move(mi));
        }
        return generate_multimodal(prompt, media, params, 0, callback);
    }
    std::vector<int32_t> prompt_tokens = tokenizer_->tokenize(prompt, true, true);
    return generate(prompt_tokens, params, 0, callback);
}

GenResult Engine::generate_multimodal(
    const std::string& prompt,
    const std::vector<MediaInput>& media,
    const GenParams& params,
    int reuse_prefix_len,
    const StepCallback& callback
) {
    if (media.empty() || !vision_ || !vision_->is_loaded()) {
        if (!media.empty()) {
            throw std::runtime_error("Image input provided, but engine has no --mmproj projector loaded.");
        }
        std::vector<int32_t> prompt_tokens = tokenizer_->tokenize(prompt, true, true);
        return generate(prompt_tokens, params, reuse_prefix_len, callback);
    }

    auto chunks = mtmd::tokenize_and_encode_multimodal(
        prompt, media, *vision_, *tokenizer_, backend_->n_embd_inp()
    );
    backend_->kv_clear(params.seq_id);
    const int pos_end = mtmd::prefill_multimodal_chunks(
        *backend_, chunks, params.seq_id, backend_->uses_mrope()
    );

    GenParams mm_params = params;
    mm_params.prefilled_pos_end = pos_end;
    std::vector<int32_t> flattened_tokens;
    for (const auto& c : chunks) {
        if (!c.is_image) {
            flattened_tokens.insert(flattened_tokens.end(), c.tokens.begin(), c.tokens.end());
        }
    }
    if (flattened_tokens.empty()) {
        flattened_tokens.push_back(tokenizer_->bos() >= 0 ? tokenizer_->bos() : 0);
    }
    return generate(flattened_tokens, mm_params, 0, callback);
}

GenResult Engine::generate(
    const std::vector<int32_t>& prompt_tokens,
    const GenParams& params,
    int reuse_prefix_len,
    const StepCallback& callback
) {
    if (prompt_tokens.empty() && params.prefilled_pos_end <= 0) return GenResult{};

    // Handle prompt cache restoration
    std::vector<int32_t> session_tokens;
    if (!params.prompt_cache_path.empty()) {
        if (backend_->load_prompt_cache(params.prompt_cache_path, session_tokens)) {
            size_t match_len = 0;
            while (match_len < prompt_tokens.size() && match_len < session_tokens.size() &&
                   prompt_tokens[match_len] == session_tokens[match_len]) {
                match_len++;
            }
            reuse_prefix_len = std::max(reuse_prefix_len, static_cast<int>(match_len));
        }
    }

    auto sampler = SamplerLlama::create(
        backend_->raw_vocab(),
        backend_->n_vocab(),
        params.sampling
    );

    if (!sampler) {
        throw std::runtime_error("Failed to construct sampler chain");
    }

    InitGuesser guesser(
        params.init_strategy,
        *tokenizer_,
        backend_->n_vocab(),
        params.sampling.seed,
        params.ngram_n,
        params.ngram_pool_max
    );
    int diff_steps = (params.diffusion_steps > 0) ? params.diffusion_steps : 3;
    if (params.speculative.is_enabled()) {
        if (!speculator_ ||
            speculator_->config().draft_model_path != params.speculative.draft_model_path ||
            speculator_->config().lookup_cache_static != params.speculative.lookup_cache_static ||
            speculator_->config().lookup_cache_dynamic != params.speculative.lookup_cache_dynamic ||
            speculator_->config().spec_type != params.speculative.spec_type) {
            speculator_ = std::make_unique<DiffusionSpeculator>(params.speculative, config_, backend_.get());
        } else {
            speculator_->reset_sequence(params.seq_id);
        }
    }
    SchedulerDiffusion scheduler(
        *backend_,
        *tokenizer_,
        *sampler,
        diff_steps,
        &guesser,
        params.speculative.is_enabled() ? speculator_.get() : nullptr
    );
    GenResult result = scheduler.run(prompt_tokens, params, reuse_prefix_len, callback);

    // Save prompt cache if requested
    if (!params.prompt_cache_path.empty() && !params.prompt_cache_ro) {
        if (params.prompt_cache_all) {
            std::vector<int32_t> all_tokens = prompt_tokens;
            all_tokens.insert(all_tokens.end(), result.tokens.begin(), result.tokens.end());
            backend_->save_prompt_cache(params.prompt_cache_path, all_tokens);
        } else {
            backend_->save_prompt_cache(params.prompt_cache_path, prompt_tokens);
        }
    }

    // Apply reasoning budget enforcement (--reasoning-budget / --reasoning-budget-message)
    if (params.reasoning_budget >= 0) {
        const std::string think_start = "<think>";
        const std::string think_end = "</think>";
        size_t s_pos = result.text.find(think_start);
        if (s_pos != std::string::npos) {
            size_t content_start = s_pos + think_start.size();
            size_t e_pos = result.text.find(think_end, content_start);
            if (e_pos == std::string::npos) {
                std::string thought_body = result.text.substr(content_start);
                auto thought_toks = tokenizer_->tokenize(thought_body, false, false);
                if (static_cast<int32_t>(thought_toks.size()) > params.reasoning_budget) {
                    if (params.reasoning_budget == 0) {
                        thought_body.clear();
                    } else {
                        thought_toks.resize(static_cast<size_t>(params.reasoning_budget));
                        thought_body.clear();
                        for (int32_t t : thought_toks) {
                            thought_body += tokenizer_->piece(t);
                        }
                    }
                    result.text = result.text.substr(0, content_start) + thought_body +
                                  params.reasoning_budget_message + think_end + "\n";
                }
            }
        }
    }

    // Reasoning format handling (--reasoning-format: none, deepseek, deepseek-legacy, auto)
    std::string rfmt = params.reasoning_format;
    if (rfmt.empty() || rfmt == "auto") {
        rfmt = (params.extract_reasoning || params.reasoning_enable == 1 || params.reasoning_budget >= 0)
            ? "deepseek"
            : "none";
    }
    if (rfmt != "none") {
        const std::string think_start = "<think>";
        const std::string think_end = "</think>";
        size_t s_pos = result.text.find(think_start);
        if (s_pos != std::string::npos) {
            size_t content_start = s_pos + think_start.size();
            size_t e_pos = result.text.find(think_end, content_start);
            if (e_pos != std::string::npos) {
                result.reasoning_content = result.text.substr(content_start, e_pos - content_start);
                if (rfmt == "deepseek") {
                    std::string before = result.text.substr(0, s_pos);
                    std::string after = result.text.substr(e_pos + think_end.size());
                    size_t first_non_ws = after.find_first_not_of(" \t\r\n");
                    if (first_non_ws != std::string::npos) {
                        after = after.substr(first_non_ws);
                    }
                    result.text = before + after;
                }
            } else {
                result.reasoning_content = result.text.substr(content_start);
                if (rfmt == "deepseek") {
                    result.text = result.text.substr(0, s_pos);
                }
            }
        }
    }

    return result;
}

} // namespace diffusion

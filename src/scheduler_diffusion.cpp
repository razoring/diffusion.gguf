#include "scheduler_diffusion.h"
#include "init_guess.h"
#include "fast_math.h"
#include "kernels/diff_graph_loop.h"
#include "spec/diffusion_speculator.h"
#include "spec/suffix_automaton.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace diffusion {

namespace {

// Lock-Free Whole-Output Asynchronous Sparse Random-Block Diffusion Data Structures
// Zero token locking: NO SOFT_LOCKED, NO HARD_LOCKED, NO irreversible freezing.
struct AsyncCanvasSlot {
    int32_t  tok[4]        = {-1, -1, -1, -1}; // Top-4 candidate tokens from neural posterior
    float    prob[4]       = {0.0f, 0.0f, 0.0f, 0.0f};
    float    entropy       = 1.0f;             // Normalized Shannon entropy H_u in [0, 1]
    float    temp_anneal   = 1.0f;             // Smooth continuous temperature (NO discrete lock)
    uint16_t visits        = 0;                // Neural evaluation count for this slot
    uint16_t stable_streak = 0;                // Consecutive visits with unchanged tok[0]
};

struct AsyncBlockState {
    int32_t  start_pos    = 0;                 // m * b
    int32_t  len          = 0;                 // b (or tail length)
    float    mean_entropy = 1.0f;              // Mean H_u across block
    float    mean_err     = 1.0f;              // Mean (1 - prob[0]) across block
    float    fp_resid     = 1.0f;              // Fixed-point flip residual in [0, 1] (0 when 0 flips!)
    float    staleness    = 0.0f;              // Causal surprise debt from upstream/self overwrites
    uint32_t last_pass    = 0;                 // Last pass this block was sampled
    uint16_t visits       = 0;
    bool     has_eog      = false;             // True if any slot's tok[0] is EOG
    bool     in_kv        = false;             // True if block K/V currently resides in KV cache
};

struct Xoshiro256pp {
    uint64_t s[4];

    explicit Xoshiro256pp(uint64_t seed) {
        auto splitmix64 = [](uint64_t& x) -> uint64_t {
            uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        uint64_t x = seed ? seed : 0x123456789abcdef0ULL;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
    }

    uint64_t next_u64() {
        auto rotl = [](uint64_t x, int k) { return (x << k) | (x >> (64 - k)); };
        const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    float next_unit() {
        // Uniform in (1e-7, 1 - 1e-7) safe for log(-log(u))
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::clamp(u, 1e-7, 1.0 - 1e-7));
    }
};

struct ModelTransition {
    int32_t  tok[4]  = {-1, -1, -1, -1};
    float    prob[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint16_t count   = 0;
};

static inline uint64_t hash_pair(int32_t a, int32_t b) {
    uint64_t h = 0xcbf29ce484222325ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(a));
    h *= 0x100000001b3ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(b));
    h *= 0x100000001b3ULL;
    return h;
}

static inline uint64_t hash_triple(int32_t a, int32_t b, int32_t c) {
    uint64_t h = hash_pair(a, b);
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(c));
    h *= 0x100000001b3ULL;
    return h;
}

// Compute on-manifold Soft-Thinking Top-4 continuous superposition weights (NO mask token, NO hard lock)
static inline void compute_soft_thinking_weights(
    const AsyncCanvasSlot& slot,
    bool slot_is_agreed,
    float block_staleness,
    int32_t fallback_tok,
    int32_t out_tok[4],
    float out_w[4]
) {
    const int32_t t0 = (slot.tok[0] >= 0) ? slot.tok[0] : fallback_tok;
    out_tok[0] = t0;
    out_tok[1] = (slot.tok[1] >= 0) ? slot.tok[1] : t0;
    out_tok[2] = (slot.tok[2] >= 0) ? slot.tok[2] : t0;
    out_tok[3] = (slot.tok[3] >= 0) ? slot.tok[3] : t0;

    // Agreed slot, virgin slot, or confident/stable posterior -> discrete on-manifold top-1 (100% overwritable!)
    if (slot_is_agreed ||
        slot.visits == 0 ||
        slot.prob[0] >= 0.45f ||
        slot.entropy <= 0.45f ||
        (slot.stable_streak >= 1 && block_staleness < 0.35f) ||
        slot.prob[1] <= 1e-2f) {
        out_w[0] = 1.0f;
        out_w[1] = 0.0f;
        out_w[2] = 0.0f;
        out_w[3] = 0.0f;
        return;
    }

    // Tight on-manifold Soft-Thinking continuous annealing; re-heats automatically when upstream overwrites inject staleness
    const float anneal = 1.0f / static_cast<float>(1 + slot.stable_streak);
    const float tau = std::clamp((0.30f * slot.entropy + 0.25f * block_staleness) * anneal, 0.08f, 0.35f);
    const float inv_tau = 1.0f / tau;

    float raw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum = 0.0f;
    for (int c = 0; c < 4; ++c) {
        if (slot.tok[c] >= 0 && slot.prob[c] > 1e-5f) {
            raw[c] = std::pow(std::max(1e-5f, slot.prob[c]), inv_tau);
            sum += raw[c];
        }
    }
    if (sum <= 1e-6f) {
        out_w[0] = 1.0f; out_w[1] = 0.0f; out_w[2] = 0.0f; out_w[3] = 0.0f;
        return;
    }
    const float inv_sum = 1.0f / sum;
    for (int c = 0; c < 4; ++c) {
        out_w[c] = raw[c] * inv_sum;
    }
}

struct SkipLogitsGuard {
    IModelBackend& backend;
    bool active = false;
    explicit SkipLogitsGuard(IModelBackend& b, bool enable) : backend(b), active(enable) {
        if (active) backend.set_skip_host_logits_copy(true);
    }
    ~SkipLogitsGuard() {
        if (active) backend.set_skip_host_logits_copy(false);
    }
};

struct DeltaLogSessionGuard {
    IModelBackend& backend;
    explicit DeltaLogSessionGuard(IModelBackend& b) : backend(b) {}
    ~DeltaLogSessionGuard() {
        backend.deltalog_end_blocks();
        backend.kv_set_min_n_kv(0);
    }
};

static bool check_stop_strings(const std::string& text, const std::vector<std::string>& stop_strings) {
    for (const auto& s : stop_strings) {
        if (!s.empty() && text.find(s) != std::string::npos) {
            return true;
        }
    }
    return false;
}

} // namespace

SchedulerDiffusion::SchedulerDiffusion(
    IModelBackend& backend,
    const ITokenizer& tokenizer,
    ISamplerChain& sampler,
    int default_max_diffusion_steps,
    InitGuesser* guesser,
    IDiffusionSpeculator* speculator
) : backend_(backend),
    tokenizer_(tokenizer),
    sampler_(sampler),
    default_max_diffusion_steps_(default_max_diffusion_steps > 0 ? default_max_diffusion_steps : 3),
    guesser_(guesser),
    speculator_(speculator) {
}

SchedulerDiffusion::~SchedulerDiffusion() {
    if (device_bufs_allocated_) {
        kernels::diff_device_free(device_bufs_);
        device_bufs_allocated_ = false;
    }
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
    if (logits_cuda_ws_) {
        kernels::reduce_logits_cuda_workspace_destroy(logits_cuda_ws_);
        logits_cuda_ws_ = nullptr;
    }
    if (spec_verify_cuda_ws_) {
        kernels::spec_verify_cuda_workspace_destroy(spec_verify_cuda_ws_);
        spec_verify_cuda_ws_ = nullptr;
    }
    if (d_reductions_) {
        kernels::reduce_logits_cuda_free(d_reductions_, d_reductions_dev_);
        d_reductions_ = nullptr;
        d_reductions_cap_ = 0;
        d_reductions_dev_ = -1;
    }
#endif
}

GenResult SchedulerDiffusion::run(
    const std::vector<int32_t>& prompt,
    const GenParams& params,
    int reuse_prefix_len,
    const StepCallback& callback
) {
    GenResult result;
    if (prompt.empty() && params.prefilled_pos_end <= 0) return result;

    // Ensure clean non-deltalog mode for prefill
    backend_.deltalog_end_blocks();
    backend_.kv_set_min_n_kv(0);
    DeltaLogSessionGuard dl_guard(backend_);

    std::vector<int32_t> effective_prompt = prompt;
    if (params.prefilled_pos_end <= 0 && backend_.n_ctx() > 0 && static_cast<int>(effective_prompt.size()) >= backend_.n_ctx()) {
        int max_prompt = std::max(1, backend_.n_ctx() - std::max(64, params.n_predict > 0 ? std::min(params.n_predict, 512) : 128));
        if (static_cast<int>(effective_prompt.size()) > max_prompt) {
            std::vector<int32_t> trimmed;
            trimmed.push_back(effective_prompt.front());
            int offset = static_cast<int>(effective_prompt.size()) - (max_prompt - 1);
            trimmed.insert(trimmed.end(), effective_prompt.begin() + offset, effective_prompt.end());
            effective_prompt = std::move(trimmed);
            reuse_prefix_len = 0;
        }
    }

    const int prompt_len = (params.prefilled_pos_end > 0)
        ? params.prefilled_pos_end
        : static_cast<int>(effective_prompt.size());
    if (reuse_prefix_len < 0) reuse_prefix_len = 0;
    if (reuse_prefix_len > prompt_len) reuse_prefix_len = prompt_len;

    const int max_avail_ctx = (backend_.n_ctx() > prompt_len + 8) ? (backend_.n_ctx() - prompt_len - 4) : std::max(1, params.n_predict);
    const int n_predict = std::max(1, std::min(params.n_predict > 0 ? params.n_predict : 128, max_avail_ctx));
    const int n_vocab = backend_.n_vocab();
    const bool pure_greedy = sampler_.is_pure_greedy() && !params.logprobs;

    backend_.set_sampler(params.seq_id, nullptr);

    // Unified Top-4 logits reducer (sharded multi-GPU Split-K CUDA -> single-GPU Split-K CUDA -> CPU fallback)
    auto reduce_rows_top4 = [&](const LogitsView& L, int n_rows) -> std::vector<kernels::LogitsReduction4> {
        std::vector<kernels::LogitsReduction4> out(static_cast<size_t>(std::max(0, n_rows)));
        if (n_rows <= 0 || L.data == nullptr) return out;
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
        std::vector<BackendLogitsShard> shards;
        const int n_shards = backend_.get_logits_shards(shards);
        if (n_shards > 0) {
            if (!logits_cuda_ws_) {
                logits_cuda_ws_ = kernels::reduce_logits_cuda_workspace_create();
            }
            if (logits_cuda_ws_) {
                std::vector<kernels::LogitsShardInput> inputs(static_cast<size_t>(n_shards));
                for (int s = 0; s < n_shards; ++s) {
                    inputs[s].d_logits      = shards[s].device_ptr;
                    inputs[s].n_vocab_shard = static_cast<size_t>(shards[s].vocab_count);
                    inputs[s].vocab_offset  = shards[s].vocab_offset;
                    inputs[s].device_id     = shards[s].device_id;
                    inputs[s].cuda_stream   = shards[s].cuda_stream;
                }
                kernels::reduce_logits_cuda_shards_to_host(
                    logits_cuda_ws_, inputs.data(), static_cast<size_t>(n_shards),
                    static_cast<size_t>(n_rows), static_cast<size_t>(n_vocab), out.data());
                return out;
            }
        }
        const float* d_logits = backend_.get_logits_device_ptr();
        const int dev_id = backend_.get_logits_device_id();
        if (d_logits != nullptr && L.data == d_logits && dev_id >= 0) {
            if (!logits_cuda_ws_) {
                logits_cuda_ws_ = kernels::reduce_logits_cuda_workspace_create();
            }
            if (logits_cuda_ws_) {
                kernels::reduce_logits_cuda_top4_to_host(
                    logits_cuda_ws_, d_logits, static_cast<size_t>(n_vocab), static_cast<size_t>(n_rows),
                    out.data(), dev_id, backend_.get_logits_cuda_stream());
                return out;
            }
        }
#endif
        kernels::reduce_logits_cpu_top4(L.data, static_cast<size_t>(n_vocab), static_cast<size_t>(n_rows), out.data());
        return out;
    };

    auto sample_row = [&](const LogitsView& L, int row, int abs_pos, const kernels::LogitsReduction4& red) -> int32_t {
        if (pure_greedy || L.data == nullptr || backend_.get_logits_device_ptr() == L.data) {
            return red.tok[0];
        }
        float p_out = 0.0f;
        return sampler_.sample(L.data + static_cast<size_t>(row) * static_cast<size_t>(n_vocab), abs_pos, &p_out);
    };

    SkipLogitsGuard skip_guard(backend_, pure_greedy && kernels::has_gpu_reduction());

    // 1. Prompt Prefill
    const auto t_start = std::chrono::steady_clock::now();
    LogitsView prefill_logits;
    const bool use_speculator = (speculator_ != nullptr && params.speculative.is_enabled());
    const bool use_mtp = (params.enable_mtp && backend_.has_mtp());
    const bool prefill_all = (params.prefilled_pos_end <= 0) && pure_greedy && !params.debug_ar_oracle && !use_speculator && !use_mtp && (reuse_prefix_len == 0) && (prompt_len <= 64);
    const bool sync_features = (use_mtp || (use_speculator && speculator_->needs_target_features()));

    auto eval_prefill = [&](int start, int len, bool want_all_logits) -> LogitsView {
        if (!sync_features || len <= 0) {
            return backend_.eval(effective_prompt.data() + start, len, start, want_all_logits, params.seq_id);
        }
        if (use_mtp && reuse_prefix_len == 0 && start == 0) {
            backend_.mtp_reset(params.seq_id);
        }
        const int chunk_cap = std::max(1, backend_.n_batch());
        std::vector<int32_t> chunk_pos(static_cast<size_t>(std::min(len, chunk_cap)));
        LogitsView last_lv;
        for (int off = 0; off < len; off += chunk_cap) {
            const int cur_n = std::min(chunk_cap, len - off);
            const int cur_pos0 = start + off;
            const bool is_last = (off + cur_n == len);
            last_lv = backend_.eval(effective_prompt.data() + cur_pos0, cur_n, cur_pos0,
                                    want_all_logits && is_last, params.seq_id);
            for (int i = 0; i < cur_n; ++i) {
                chunk_pos[static_cast<size_t>(i)] = cur_pos0 + i;
            }
            if (use_mtp) {
                backend_.mtp_sync_prefix(effective_prompt.data() + cur_pos0, chunk_pos.data(), cur_n, params.seq_id);
            }
            if (use_speculator && speculator_->needs_target_features()) {
                speculator_->on_target_eval(effective_prompt.data() + cur_pos0, chunk_pos.data(), cur_n, params.seq_id);
            }
        }
        return last_lv;
    };

    if (params.prefilled_pos_end > 0) {
        prefill_logits = backend_.last_logits_view();
        for (int32_t tok : effective_prompt) {
            sampler_.accept(tok);
        }
    } else {
        if (reuse_prefix_len == 0) {
            backend_.kv_clear(params.seq_id);
            prefill_logits = eval_prefill(0, prompt_len, prefill_all);
            for (int32_t tok : effective_prompt) {
                sampler_.accept(tok);
            }
        } else {
            backend_.kv_truncate(reuse_prefix_len, params.seq_id);
            const int new_len = prompt_len - reuse_prefix_len;
            if (new_len > 0) {
                prefill_logits = eval_prefill(reuse_prefix_len, new_len, false);
                for (int i = reuse_prefix_len; i < prompt_len; ++i) {
                    sampler_.accept(effective_prompt[i]);
                }
            } else {
                backend_.kv_truncate(prompt_len - 1, params.seq_id);
                prefill_logits = eval_prefill(prompt_len - 1, 1, false);
            }
        }
    }

    const int P_0 = prompt_len;
    if (guesser_) {
        guesser_->update_ngram(effective_prompt);
    }

    // In-context neural transition tables (strictly for seeding virgin visits==0 slots; NEVER overwrites visited slots!)
    std::unordered_map<int32_t, ModelTransition> unigram_table;
    std::unordered_map<uint64_t, ModelTransition> bigram_table;
    std::unordered_map<uint64_t, ModelTransition> trigram_table;
    unigram_table.reserve(512);
    bigram_table.reserve(1024);
    trigram_table.reserve(1024);

    auto record_transition = [&](int32_t prev2, int32_t prev1, int32_t cur_tok, const kernels::LogitsReduction4& red) {
        if (cur_tok < 0 || red.tok[0] < 0 || tokenizer_.is_eog(red.tok[0])) return;
        auto upd = [&](ModelTransition& e) {
            if (e.tok[0] == red.tok[0]) {
                e.count = static_cast<uint16_t>(std::min<int>(65535, e.count + 1));
                for (int c = 0; c < 4; ++c) { e.tok[c] = red.tok[c]; e.prob[c] = std::max(e.prob[c], red.prob[c]); }
            } else {
                for (int c = 0; c < 4; ++c) { e.tok[c] = red.tok[c]; e.prob[c] = red.prob[c]; }
                e.count = 1;
            }
        };
        if (red.prob[0] >= 0.25f || unigram_table.find(cur_tok) != unigram_table.end()) upd(unigram_table[cur_tok]);
        if (prev1 >= 0 && (red.prob[0] >= 0.20f || bigram_table.find(hash_pair(prev1, cur_tok)) != bigram_table.end())) {
            upd(bigram_table[hash_pair(prev1, cur_tok)]);
        }
        if (prev2 >= 0 && prev1 >= 0 && (red.prob[0] >= 0.15f || trigram_table.find(hash_triple(prev2, prev1, cur_tok)) != trigram_table.end())) {
            upd(trigram_table[hash_triple(prev2, prev1, cur_tok)]);
        }
    };

    kernels::LogitsReduction4 first_red;
    {
        auto preds = reduce_rows_top4(prefill_logits, prefill_logits.n_rows);
        if (prefill_all && static_cast<int>(preds.size()) == prompt_len) {
            for (int i = 0; i < prompt_len; ++i) {
                const int32_t p2 = (i >= 2) ? effective_prompt[i - 2] : -1;
                const int32_t p1 = (i >= 1) ? effective_prompt[i - 1] : -1;
                record_transition(p2, p1, effective_prompt[i], preds[i]);
            }
        }
        if (!preds.empty()) {
            first_red = preds.back();
        }
    }
    if (!pure_greedy && prefill_logits.data != nullptr && backend_.get_logits_device_ptr() != prefill_logits.data) {
        first_red.tok[0] = sample_row(prefill_logits, prefill_logits.n_rows - 1, P_0, first_red);
    }

    // Optional unit-test-only AR oracle (--debug-ar-oracle; strictly OFF by default)
    if (params.debug_ar_oracle) {
        std::vector<int32_t> toks;
        toks.reserve(n_predict);
        int32_t cur_tok = first_red.tok[0];
        StopReason stop_reason = StopReason::MAX_TOKENS;
        int iters = 0;
        for (int step = 0; step < n_predict; ++step) {
            toks.push_back(cur_tok);
            iters++;
            if (tokenizer_.is_eog(cur_tok)) {
                stop_reason = StopReason::EOG;
                break;
            }
            if (step + 1 >= n_predict) break;
            LogitsView lv = backend_.eval(&cur_tok, 1, P_0 + step, false, params.seq_id);
            auto r = reduce_rows_top4(lv, 1);
            cur_tok = sample_row(lv, 0, P_0 + step + 1, r[0]);
        }
        const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        result.tokens = toks;
        for (int32_t t : toks) if (!tokenizer_.is_eog(t)) result.text += tokenizer_.piece(t);
        result.iterations = iters;
        result.total_diffusion_passes = iters;
        result.cumulative_active_work = static_cast<int>(toks.size());
        result.total_blocks = iters;
        result.avg_active_tokens_per_pass = 1.0;
        result.avg_passes_per_block = 1.0;
        result.tok_per_iter = iters > 0 ? static_cast<double>(toks.size()) / iters : 0.0;
        result.total_time_ms = total_ms;
        result.tok_per_s = total_ms > 0.0 ? (toks.size() * 1000.0 / total_ms) : 0.0;
        result.stop_reason = stop_reason;
        if (callback) {
            StepEvent ev;
            ev.step = iters;
            ev.committed_upto = static_cast<int>(toks.size());
            ev.committed_new = toks;
            ev.canvas = toks;
            ev.active_len = static_cast<int>(toks.size());
            ev.done = true;
            ev.reason = stop_reason;
            ev.tok_per_s = result.tok_per_s;
            ev.tok_per_iter = result.tok_per_iter;
            callback(ev);
        }
        return result;
    }

    // 1b. Strictly Opt-In Dedicated 1-Pass Wide-Batch & Tree Speculative-Verify-Commit Fast Path
    // Active ONLY when user explicitly enabled MTP (--enable-mtp) or Speculative Decoding (-md / --spec-type / -lcs / -lcd).
    // Default mode (!use_mtp && !use_speculator) bypasses this completely and runs Lock-Free Whole-Output Diffusion.
    if (use_mtp || use_speculator) {
        const bool profile_spec = (std::getenv("DIFFUSION_PROFILE_SPEC") != nullptr);
        if (profile_spec) {
            backend_.reset_cuda_graph_stats();
        }
        const int32_t fallback_tok = std::max<int32_t>(0, tokenizer_.pad_or_fallback());
        const bool spec_needs_features = use_speculator && speculator_->needs_target_features();
        const bool spec_block_parallel = use_speculator && speculator_->is_block_parallel();
        const bool has_grammar = !params.sampling.grammar.empty() || !params.sampling.json_schema.empty();
        // Keep logits in VRAM for unconstrained stochastic verify too (0 MB host logits PCIe copy!)
        SkipLogitsGuard stoch_skip_guard(
            backend_,
            !pure_greedy && !has_grammar && !params.logprobs && kernels::has_gpu_reduction());

        int max_verify_w = (params.speculative.spec_verify_max >= 2)
            ? std::min(32, params.speculative.spec_verify_max)
            : (use_speculator ? (spec_block_parallel ? 24 : 16) : 12);

        // Configure recurrent/hybrid rollback: prefer zero-sync native n_rs_seq ring when available;
        // otherwise fall back to compact linear-window DeltaLog (64..128 tokens, 2 checkpoints) instead of 2048-token block log.
        bool deltalog_ok = false;
        int dl_max_tokens = 0;
        int dl_base_pos = 0;
        if (backend_.is_recurrent_or_hybrid()) {
            const int rs_rb = backend_.max_rs_rollback();
            if (backend_.supports_kv_truncate() && rs_rb > 0) {
                max_verify_w = std::min(max_verify_w, rs_rb + 1);
            } else {
                const int n_chk = (params.deltalog_checkpoints > 0) ? std::min(params.deltalog_checkpoints, 2) : 2;
                const int req_dl_toks = std::clamp(max_verify_w * 4, 64, 128);
                deltalog_ok = backend_.deltalog_configure(req_dl_toks, n_chk);
                if (deltalog_ok) {
                    backend_.deltalog_capture_prompt();
                    dl_max_tokens = backend_.deltalog_max_tokens();
                } else if (!backend_.supports_kv_truncate()) {
                    throw std::runtime_error("Recurrent/hybrid rollback (n_rs_seq or DeltaLog) failed to configure");
                }
            }
        }

        const int draft_span_max = use_speculator
            ? std::clamp(params.speculative.draft_max > 0 ? params.speculative.draft_max : (spec_block_parallel ? 15 : 8), 1, max_verify_w - 1)
            : std::clamp(params.nextn > 0 ? params.nextn : std::max(1, backend_.nextn_layers()), 1, max_verify_w - 1);
        const int draft_span_min = std::clamp(params.speculative.draft_min > 0 ? params.speculative.draft_min : 1, 1, draft_span_max);
        const float draft_p_min = params.speculative.draft_p_min;
        const float draft_margin_min = params.speculative.draft_margin_min;
        const bool adl_enabled = params.speculative.adaptive_draft_len;

        int cur_draft_span = draft_span_max;
        float accept_ewma = 0.70f;
        float cost_ratio_ewma = 0.0f; // EWMA of T_mtp_step / T_tgt_pass for cost-aware MTP early stop
        float step_acc_ewma[32];
        for (int j = 0; j < 32; ++j) {
            step_acc_ewma[j] = std::pow(0.84f, static_cast<float>(j + 1));
        }

        const bool use_mtp_sam = (use_mtp && !use_speculator && params.speculative.suffix_automaton);
        SuffixAutomaton mtp_sam;
        std::vector<int32_t> sam_match_buf;
        std::vector<int32_t> sam_sync_pos_buf;
        int32_t mtp_synced_until = P_0;
        int mtp_sam_hits = 0;

        // Static 256-token KV padding so kq_mask->ne[0] stays fixed -> ~100% ggml CUDA Graph hits
        uint32_t cur_min_n_kv = static_cast<uint32_t>(
            std::min(backend_.n_ctx(), ((P_0 + std::min(n_predict, 256) + 255) / 256) * 256));
        backend_.kv_set_min_n_kv(cur_min_n_kv);

        std::vector<int32_t> committed_toks;
        committed_toks.reserve(static_cast<size_t>(n_predict));
        std::string committed_text;
        committed_text.reserve(static_cast<size_t>(n_predict) * 4);

        std::vector<int32_t> full_prefix;
        full_prefix.reserve(static_cast<size_t>(P_0 + n_predict));
        full_prefix.insert(full_prefix.end(), effective_prompt.begin(), effective_prompt.end());

        StopReason stop_reason = StopReason::MAX_TOKENS;
        bool finished = false;

        // Commit first generated token y_0 from exact prefill logits
        int32_t y0 = first_red.tok[0];
        committed_toks.push_back(y0);
        full_prefix.push_back(y0);
        sampler_.accept(y0);
        if (tokenizer_.is_eog(y0)) {
            stop_reason = StopReason::EOG;
            finished = true;
        } else {
            committed_text += tokenizer_.piece(y0);
            if (!params.stop_strings.empty() && check_stop_strings(committed_text, params.stop_strings)) {
                stop_reason = StopReason::STOP_STRING;
                finished = true;
            }
        }
        if (static_cast<int>(committed_toks.size()) >= n_predict) {
            finished = true;
        }

        if (use_speculator) {
            speculator_->observe(effective_prompt);
            speculator_->observe({ y0 });
        } else if (use_mtp_sam) {
            mtp_sam.reserve(static_cast<size_t>(P_0 + n_predict));
            mtp_sam.append_batch(effective_prompt.data(), effective_prompt.size());
            mtp_sam.append(y0);
        }

        auto verify_linear_cuda_or_cpu = [&](const LogitsView& L, const int32_t* draft_toks, const float* draft_probs, int32_t n_draft, int32_t base_abs_pos) -> kernels::SpecVerifyResult {
            if (pure_greedy) {
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
                std::vector<BackendLogitsShard> shards;
                const int n_shards = backend_.get_logits_shards(shards);
                if (n_shards > 0) {
                    if (!spec_verify_cuda_ws_) {
                        spec_verify_cuda_ws_ = kernels::spec_verify_cuda_workspace_create();
                    }
                    if (spec_verify_cuda_ws_) {
                        kernels::LogitsShardInput inputs[16];
                        const int use_n = std::min(n_shards, 16);
                        for (int s = 0; s < use_n; ++s) {
                            inputs[s].d_logits      = shards[s].device_ptr;
                            inputs[s].n_vocab_shard = static_cast<size_t>(shards[s].vocab_count);
                            inputs[s].vocab_offset  = shards[s].vocab_offset;
                            inputs[s].device_id     = shards[s].device_id;
                            inputs[s].cuda_stream   = shards[s].cuda_stream;
                        }
                        return kernels::spec_verify_greedy_cuda_shards(
                            spec_verify_cuda_ws_, inputs, static_cast<size_t>(use_n), draft_toks, n_draft);
                    }
                }
                const float* d_ptr = backend_.get_logits_device_ptr();
                const int dev_id   = backend_.get_logits_device_id();
                if (d_ptr != nullptr && L.data == d_ptr && dev_id >= 0) {
                    if (!spec_verify_cuda_ws_) {
                        spec_verify_cuda_ws_ = kernels::spec_verify_cuda_workspace_create();
                    }
                    if (spec_verify_cuda_ws_) {
                        return kernels::spec_verify_greedy_cuda(
                            spec_verify_cuda_ws_, d_ptr, static_cast<size_t>(n_vocab),
                            draft_toks, n_draft, dev_id, backend_.get_logits_cuda_stream());
                    }
                }
#endif
                return kernels::spec_verify_greedy_cpu(L.data, static_cast<size_t>(n_vocab), draft_toks, n_draft);
            }

            // Stochastic / constrained sampling verification
            if (has_grammar || L.data == nullptr) {
                kernels::SpecVerifyResult res{};
                auto reds = reduce_rows_top4(L, n_draft + 1);
                int32_t acc = 0;
                for (int32_t i = 0; i < n_draft; ++i) {
                    const int32_t pred = sample_row(L, i, base_abs_pos + i + 1, reds[static_cast<size_t>(i)]);
                    if (draft_toks && pred == draft_toks[i]) {
                        acc++;
                    } else {
                        res.n_accepted       = acc;
                        res.bonus_token      = pred;
                        res.bonus_prob       = 1.0f;
                        res.first_reject_pos = acc;
                        return res;
                    }
                }
                res.n_accepted       = n_draft;
                res.bonus_token      = sample_row(L, n_draft, base_abs_pos + n_draft + 1, reds[static_cast<size_t>(n_draft)]);
                res.bonus_prob       = 1.0f;
                res.first_reject_pos = n_draft;
                return res;
            }

            // Exact lossless speculative rejection sampling (temp > 0)
            float u_rand[64];
            uint32_t st = params.sampling.seed ^ static_cast<uint32_t>(base_abs_pos * 2654435761u);
            for (int32_t i = 0; i <= n_draft && i < 64; ++i) {
                st ^= st << 13; st ^= st >> 17; st ^= st << 5;
                u_rand[i] = static_cast<float>(st & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
            }
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
            {
                std::vector<BackendLogitsShard> shards;
                const int n_shards = backend_.get_logits_shards(shards);
                if (n_shards > 0) {
                    if (!spec_verify_cuda_ws_) {
                        spec_verify_cuda_ws_ = kernels::spec_verify_cuda_workspace_create();
                    }
                    if (spec_verify_cuda_ws_) {
                        kernels::LogitsShardInput inputs[16];
                        const int use_n = std::min(n_shards, 16);
                        for (int s = 0; s < use_n; ++s) {
                            inputs[s].d_logits      = shards[s].device_ptr;
                            inputs[s].n_vocab_shard = static_cast<size_t>(shards[s].vocab_count);
                            inputs[s].vocab_offset  = shards[s].vocab_offset;
                            inputs[s].device_id     = shards[s].device_id;
                            inputs[s].cuda_stream   = shards[s].cuda_stream;
                        }
                        return kernels::spec_verify_stochastic_cuda_shards(
                            spec_verify_cuda_ws_, inputs, static_cast<size_t>(use_n),
                            draft_toks, draft_probs, n_draft, params.sampling.temp, u_rand, st);
                    }
                }
                const float* d_ptr = backend_.get_logits_device_ptr();
                const int dev_id   = backend_.get_logits_device_id();
                if (d_ptr != nullptr && L.data == d_ptr && dev_id >= 0) {
                    if (!spec_verify_cuda_ws_) {
                        spec_verify_cuda_ws_ = kernels::spec_verify_cuda_workspace_create();
                    }
                    if (spec_verify_cuda_ws_) {
                        return kernels::spec_verify_stochastic_cuda(
                            spec_verify_cuda_ws_, d_ptr, static_cast<size_t>(n_vocab),
                            draft_toks, draft_probs, n_draft, params.sampling.temp, u_rand, st,
                            dev_id, backend_.get_logits_cuda_stream());
                    }
                }
            }
#endif
            return kernels::spec_verify_stochastic_cpu(
                L.data, static_cast<size_t>(n_vocab), draft_toks, draft_probs, n_draft, params.sampling.temp, u_rand);
        };

        auto argmax_rows_cuda_or_cpu = [&](const LogitsView& L, int32_t n_rows, int32_t* out_argmax) {
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
            std::vector<BackendLogitsShard> shards;
            const int n_shards = backend_.get_logits_shards(shards);
            if (n_shards > 0) {
                if (!spec_verify_cuda_ws_) {
                    spec_verify_cuda_ws_ = kernels::spec_verify_cuda_workspace_create();
                }
                if (spec_verify_cuda_ws_) {
                    kernels::LogitsShardInput inputs[16];
                    const int use_n = std::min(n_shards, 16);
                    for (int s = 0; s < use_n; ++s) {
                        inputs[s].d_logits      = shards[s].device_ptr;
                        inputs[s].n_vocab_shard = static_cast<size_t>(shards[s].vocab_count);
                        inputs[s].vocab_offset  = shards[s].vocab_offset;
                        inputs[s].device_id     = shards[s].device_id;
                        inputs[s].cuda_stream   = shards[s].cuda_stream;
                    }
                    kernels::spec_argmax_rows_cuda_shards(
                        spec_verify_cuda_ws_, inputs, static_cast<size_t>(use_n), n_rows, out_argmax);
                    return;
                }
            }
            const float* d_ptr = backend_.get_logits_device_ptr();
            const int dev_id   = backend_.get_logits_device_id();
            if (d_ptr != nullptr && L.data == d_ptr && dev_id >= 0) {
                if (!spec_verify_cuda_ws_) {
                    spec_verify_cuda_ws_ = kernels::spec_verify_cuda_workspace_create();
                }
                if (spec_verify_cuda_ws_) {
                    kernels::spec_argmax_rows_cuda(
                        spec_verify_cuda_ws_, d_ptr, static_cast<size_t>(n_vocab),
                        n_rows, out_argmax, dev_id, backend_.get_logits_cuda_stream());
                    return;
                }
            }
#endif
            kernels::spec_argmax_rows_cpu(L.data, static_cast<size_t>(n_vocab), n_rows, out_argmax);
        };

        const bool is_moe = backend_.is_moe_model();
        const bool is_meta = backend_.uses_meta_backend();
        auto snap_verify_bucket = [&](int w_actual, int w_max) -> int {
            if (w_actual <= 1) return 1;
            // On MoE without Meta(), avoid dummy padding that inflates E_uniq(W); gf_res_buckets (cap 16) caches exact widths.
            if (is_moe && !is_meta) {
                if (w_actual <= 16) return w_actual;
                static constexpr int kLargeMoEBuckets[] = { 20, 24, 32 };
                for (int bk : kLargeMoEBuckets) {
                    if (bk >= w_actual && bk <= w_max) return bk;
                }
                return w_actual;
            }
            // For dense MTP or Meta() TP, keep ONE constant verify width W_fixed = draft_span_max + 1
            // so target graph topology NEVER changes (100% CUDA Graph hits even under Meta() multi-GPU TP!).
            if (!use_speculator && draft_span_max <= 7) {
                const int w_fixed = std::min(draft_span_max + 1, w_max);
                if (w_fixed >= w_actual) return w_fixed;
            }
            static constexpr int kBuckets[] = { 4, 8, 12, 16, 24, 32 };
            for (int bk : kBuckets) {
                if (bk >= w_actual && bk <= w_max) return bk;
            }
            return w_actual;
        };

        // Initial draft proposal before Cycle 0
        std::vector<DraftSlotCandidate> cur_lattice;
        double t_tgt_total_ms = 0.0;
        double t_ver_total_ms = 0.0;
        double t_rb_total_ms  = 0.0;
        double t_dft_total_ms = 0.0;
        int cycles = 0;
        int tree_cycles = 0;
        int total_eval_tokens = 0;
        int total_spec_drafted = 0;
        int total_spec_accepted = 0;
        int total_spec_calls = 0;

        if (!finished) {
            const auto td0 = std::chrono::steady_clock::now();
            if (use_speculator) {
                speculator_->propose_lattice(full_prefix, cur_draft_span, cur_lattice, params.seq_id);
            }
            if (use_mtp) {
                bool sam_handled = false;
                if (use_mtp_sam) {
                    int mlen = 0, mocc = 0;
                    if (mtp_sam.propose(full_prefix.data(), full_prefix.size(), std::min(draft_span_max, 8), 5, sam_match_buf, mlen, mocc) &&
                        mocc >= 2 && static_cast<int>(sam_match_buf.size()) >= 2) {
                        cur_lattice.clear();
                        cur_lattice.reserve(sam_match_buf.size());
                        for (int32_t tok : sam_match_buf) {
                            DraftSlotCandidate c;
                            c.tok[0] = tok;
                            c.prob[0] = 0.90f;
                            c.margin = 0.85f;
                            c.entropy = 0.15f;
                            cur_lattice.push_back(c);
                        }
                        mtp_sam_hits++;
                        sam_handled = true;
                    }
                }
                if (!sam_handled) {
                    std::vector<DraftSlotCandidate> mtp_lat;
                    const int mtp_k = use_speculator ? 1 : cur_draft_span;
                    backend_.mtp_sync_and_draft_lattice(
                        nullptr, 0, y0, P_0, mtp_k,
                        use_speculator ? 0.0f : draft_p_min,
                        use_speculator ? 0.0f : draft_margin_min,
                        0.0f, /*use_target_h=*/false, mtp_lat, params.seq_id);
                    mtp_synced_until = static_cast<int32_t>(full_prefix.size());
                    if (!use_speculator) {
                        cur_lattice = std::move(mtp_lat);
                    } else if (!mtp_lat.empty()) {
                        if (cur_lattice.empty()) {
                            cur_lattice.push_back(mtp_lat[0]);
                        } else if (mtp_lat[0].margin >= cur_lattice[0].margin) {
                            cur_lattice[0] = mtp_lat[0]; // DMTP slot-0 anchor override
                        }
                    }
                }
            }
            t_dft_total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            if (!cur_lattice.empty()) total_spec_calls++;
        }

        // Emit initial y_0 event if streaming
        if (callback && !finished) {
            StepEvent ev;
            ev.step = 0;
            ev.committed_upto = 1;
            ev.committed_new = { y0 };
            ev.canvas = committed_toks;
            ev.active_len = 1;
            callback(ev);
        }

        std::vector<int32_t> verify_toks(36, 0);
        std::vector<float>   verify_probs(36, 1.0f);
        std::vector<int32_t> newly_committed;
        newly_committed.reserve(36);
        std::vector<int32_t> eval_kept_toks;
        std::vector<int32_t> eval_kept_pos;
        eval_kept_toks.reserve(36);
        eval_kept_pos.reserve(36);

        while (!finished) {
            const int32_t anchor_tok = committed_toks.back();
            const int32_t cur_pos    = P_0 + static_cast<int32_t>(committed_toks.size()) - 1;
            const int rem_predict    = n_predict - static_cast<int>(committed_toks.size());
            const int rem_ctx        = (backend_.n_ctx() > 0) ? (backend_.n_ctx() - cur_pos - 2) : max_verify_w;
            if (rem_predict <= 0 || rem_ctx <= 0) {
                finished = true;
                break;
            }

            const int max_k = std::max(0, std::min({ static_cast<int>(cur_lattice.size()), rem_predict, max_verify_w - 1, rem_ctx - 1 }));

            // Decide compact Top-2 tree verify vs 1-pass linear verify
            SpecTreeBatch tree{};
            bool use_tree = false;
            if ((use_speculator || use_mtp) && pure_greedy && params.speculative.tree_verify &&
                params.seq_id == 0 && backend_.supports_tree_verify() && max_k >= 2 &&
                rem_ctx >= max_verify_w) {
                std::vector<DraftSlotCandidate> trimmed(cur_lattice.begin(), cur_lattice.begin() + max_k);
                DiffusionSpeculator::build_compact_tree(
                    anchor_tok, cur_pos, trimmed, max_verify_w,
                    backend_.is_recurrent_or_hybrid() ? 2 : 8, tree,
                    backend_.is_recurrent_or_hybrid());
                if (tree.n_branches >= 2 && tree.n_nodes <= max_verify_w && tree.n_nodes <= rem_ctx) {
                    use_tree = true;
                }
            }

            const int w_needed = use_tree ? tree.n_nodes : (max_k + 1);
            const uint32_t req_kv = static_cast<uint32_t>(
                std::min(backend_.n_ctx(), ((cur_pos + std::max(w_needed, max_verify_w) + 255) / 256) * 256));
            if (req_kv > cur_min_n_kv) {
                cur_min_n_kv = req_kv;
                backend_.kv_set_min_n_kv(cur_min_n_kv);
            }

            int32_t n_accepted = 0;
            int32_t bonus_tok  = fallback_tok;
            int32_t W_eval     = w_needed;
            int32_t accepted_nodes[SpecTreeBatch::MAX_NODES] = {};
            const int32_t* kept_src_rows = nullptr;

            double cycle_tgt_ms = 0.0;
            if (use_tree) {
                tree_cycles++;
                const auto tt0 = std::chrono::steady_clock::now();
                for (int b = 1; b < tree.n_branches; ++b) {
                    backend_.kv_cp(0, b, 0, cur_pos);
                }
                const int32_t* seq_ptrs[SpecTreeBatch::MAX_NODES];
                for (int i = 0; i < tree.n_nodes; ++i) {
                    seq_ptrs[i] = tree.seq_ids[i];
                }
                LogitsView lv = backend_.eval_tree(tree.tokens, tree.pos, seq_ptrs, tree.n_seq_ids, tree.n_nodes, true);
                const auto tt1 = std::chrono::steady_clock::now();
                cycle_tgt_ms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
                t_tgt_total_ms += cycle_tgt_ms;

                int32_t row_argmax[SpecTreeBatch::MAX_NODES] = {};
                argmax_rows_cuda_or_cpu(lv, tree.n_nodes, row_argmax);
                const int32_t n_path = kernels::spec_verify_walk_tree_greedy(
                    tree.tokens, tree.parent_idx, row_argmax, tree.n_nodes, accepted_nodes, &bonus_tok);
                n_accepted = std::max(0, n_path - 1);
                const auto tt2 = std::chrono::steady_clock::now();
                t_ver_total_ms += std::chrono::duration<double, std::milli>(tt2 - tt1).count();

                // Compact winning branch KV back onto seq_id 0 (zero KV data duplication)
                const int32_t last_node = accepted_nodes[n_accepted];
                const int32_t win_b = tree.primary_branch[last_node];
                if (win_b == 0) {
                    for (int b = 1; b < tree.n_branches; ++b) {
                        backend_.kv_clear(b);
                    }
                    backend_.kv_rm_range(cur_pos + n_accepted + 1, -1, 0);
                } else {
                    for (int b = 1; b < tree.n_branches; ++b) {
                        if (b != win_b) backend_.kv_clear(b);
                    }
                    if (backend_.is_recurrent_or_hybrid()) {
                        const int32_t branch_len = tree.n_nodes / std::max(1, tree.n_branches);
                        if (n_accepted + 1 < branch_len) {
                            backend_.kv_rm_range(cur_pos + n_accepted + 1, -1, win_b);
                        }
                    }
                    backend_.kv_rm_range(cur_pos, -1, 0);
                    backend_.kv_cp(win_b, 0, cur_pos, cur_pos + n_accepted + 1);
                    backend_.kv_clear(win_b);
                }
                t_rb_total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt2).count();

                eval_kept_toks.clear();
                eval_kept_pos.clear();
                for (int32_t i = 0; i <= n_accepted; ++i) {
                    eval_kept_toks.push_back(tree.tokens[accepted_nodes[i]]);
                    eval_kept_pos.push_back(cur_pos + i);
                }
                kept_src_rows = accepted_nodes;
            } else {
                // 1-Pass Wide Linear Verification (fixed bucket width for >98% CUDA Graph hits)
                const int max_dl_w = (deltalog_ok && dl_max_tokens > 4) ? std::min(max_verify_w, dl_max_tokens / 2) : max_verify_w;
                W_eval = snap_verify_bucket(max_k + 1, std::min({ max_verify_w, rem_ctx, max_dl_w }));
                if (W_eval < max_k + 1) W_eval = max_k + 1;

                verify_toks[0] = anchor_tok;
                for (int i = 0; i < max_k; ++i) {
                    verify_toks[static_cast<size_t>(i + 1)] = cur_lattice[static_cast<size_t>(i)].tok[0];
                    verify_probs[static_cast<size_t>(i)]    = std::max(1e-6f, cur_lattice[static_cast<size_t>(i)].prob[0]);
                }
                for (int i = max_k + 1; i < W_eval; ++i) {
                    verify_toks[static_cast<size_t>(i)] = fallback_tok;
                }

                int32_t rel_start = 0;
                if (deltalog_ok) {
                    rel_start = (cur_pos - P_0) - dl_base_pos;
                    if (rel_start + W_eval > dl_max_tokens && rel_start > 0) {
                        const int32_t adv = std::min(rel_start, std::max(1, dl_max_tokens / 2));
                        if (backend_.deltalog_advance_anchor(adv)) {
                            dl_base_pos += adv;
                            rel_start = (cur_pos - P_0) - dl_base_pos;
                        }
                    }
                    backend_.deltalog_prepare_blocks(&rel_start, 1, W_eval);
                }

                const auto tt0 = std::chrono::steady_clock::now();
                LogitsView lv = backend_.eval(verify_toks.data(), W_eval, cur_pos, true, params.seq_id);
                const auto tt1 = std::chrono::steady_clock::now();
                cycle_tgt_ms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
                t_tgt_total_ms += cycle_tgt_ms;

                const kernels::SpecVerifyResult vr = verify_linear_cuda_or_cpu(
                    lv, (max_k > 0) ? (verify_toks.data() + 1) : nullptr,
                    (max_k > 0) ? verify_probs.data() : nullptr,
                    max_k, cur_pos);
                n_accepted = std::clamp(vr.n_accepted, 0, max_k);
                bonus_tok  = vr.bonus_token;
                const auto tt2 = std::chrono::steady_clock::now();
                t_ver_total_ms += std::chrono::duration<double, std::milli>(tt2 - tt1).count();

                // Exact suffix rollback for rejected drafts & any bucket padding
                if (n_accepted + 1 < W_eval) {
                    backend_.kv_rm_range(cur_pos + n_accepted + 1, -1, params.seq_id);
                    if (deltalog_ok) {
                        backend_.deltalog_invalidate_from(rel_start + n_accepted + 1);
                    }
                }
                t_rb_total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt2).count();

                eval_kept_toks.clear();
                eval_kept_pos.clear();
                for (int32_t i = 0; i <= n_accepted; ++i) {
                    eval_kept_toks.push_back(verify_toks[static_cast<size_t>(i)]);
                    eval_kept_pos.push_back(cur_pos + i);
                }
                kept_src_rows = nullptr;
            }

            cycles++;
            total_eval_tokens += W_eval;
            total_spec_drafted += max_k;
            total_spec_accepted += n_accepted;

            // Commit the n_accepted draft tokens + 1 free bonus/correction token
            newly_committed.clear();
            auto try_commit_tok = [&](int32_t tok) -> bool {
                if (static_cast<int>(committed_toks.size()) >= n_predict) {
                    finished = true;
                    return false;
                }
                committed_toks.push_back(tok);
                full_prefix.push_back(tok);
                newly_committed.push_back(tok);
                sampler_.accept(tok);
                if (tokenizer_.is_eog(tok)) {
                    stop_reason = StopReason::EOG;
                    finished = true;
                    return false;
                }
                committed_text += tokenizer_.piece(tok);
                if (!params.stop_strings.empty() && check_stop_strings(committed_text, params.stop_strings)) {
                    stop_reason = StopReason::STOP_STRING;
                    finished = true;
                    return false;
                }
                if (static_cast<int>(committed_toks.size()) >= n_predict) {
                    finished = true;
                    return false;
                }
                return true;
            };

            bool keep_going = true;
            for (int32_t i = 1; i <= n_accepted && keep_going; ++i) {
                keep_going = try_commit_tok(eval_kept_toks[static_cast<size_t>(i)]);
            }
            if (keep_going) {
                try_commit_tok(bonus_tok);
            }

            // DiffuSpec Adaptive Draft Length (ADL) controller & speculator feedback
            if (use_speculator) {
                speculator_->on_feedback(max_k, n_accepted, params.seq_id);
            }
            if (adl_enabled && max_k > 0) {
                const float rate = static_cast<float>(n_accepted) / static_cast<float>(max_k);
                accept_ewma = 0.72f * accept_ewma + 0.28f * rate;
                if (use_mtp && !use_speculator && cost_ratio_ewma > 0.01f) {
                    // Online hazard-rate K* optimizer: K* = argmax_K (1 + sum_{j=0}^{K-1} prod alpha_m) / (1 + K * c_ratio)
                    const int lim = std::min(max_k, 31);
                    for (int j = 0; j < n_accepted && j < lim; ++j) {
                        step_acc_ewma[j] = 0.85f * step_acc_ewma[j] + 0.15f * 1.0f;
                    }
                    if (n_accepted < lim) {
                        step_acc_ewma[n_accepted] = 0.85f * step_acc_ewma[n_accepted] + 0.15f * 0.0f;
                    }
                    int best_k = cur_draft_span;
                    double best_gain = 1.0;
                    double surv = 1.0;
                    double exp_acc = 0.0;
                    const int max_k_search = std::min(draft_span_max, 31);
                    for (int k = 1; k <= max_k_search; ++k) {
                        surv *= std::clamp(static_cast<double>(step_acc_ewma[k - 1]), 0.05, 0.99);
                        exp_acc += surv;
                        const double gain = (1.0 + exp_acc) / (1.0 + static_cast<double>(k) * static_cast<double>(cost_ratio_ewma));
                        if (k >= draft_span_min && gain > best_gain + 1e-4) {
                            best_gain = gain;
                            best_k = k;
                        }
                    }
                    cur_draft_span = std::clamp(best_k, draft_span_min, draft_span_max);
                } else {
                    if (accept_ewma > 0.78f && cur_draft_span < draft_span_max) {
                        cur_draft_span = std::min(draft_span_max, cur_draft_span + (spec_block_parallel ? 2 : 1));
                    } else if (accept_ewma < 0.28f && cur_draft_span > draft_span_min) {
                        cur_draft_span = std::max(draft_span_min, cur_draft_span - 1);
                    }
                }
            }

            if (callback && !newly_committed.empty()) {
                const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                StepEvent ev;
                ev.step = cycles;
                ev.committed_upto = static_cast<int>(committed_toks.size());
                ev.committed_new = newly_committed;
                ev.canvas = committed_toks;
                ev.active_len = static_cast<int>(committed_toks.size());
                ev.tok_per_s = elapsed_ms > 0.0 ? (committed_toks.size() * 1000.0 / elapsed_ms) : 0.0;
                ev.tok_per_iter = cycles > 0 ? (static_cast<double>(committed_toks.size()) / cycles) : 0.0;
                callback(ev);
            }

            if (finished) break;

            // Sync accepted features/KV and draft next cycle's candidates
            const auto td0 = std::chrono::steady_clock::now();
            cur_lattice.clear();
            if (use_speculator) {
                speculator_->observe(newly_committed);
                if (spec_needs_features && !eval_kept_toks.empty()) {
                    speculator_->on_target_eval(
                        eval_kept_toks.data(), eval_kept_pos.data(),
                        static_cast<int>(eval_kept_toks.size()), params.seq_id, kept_src_rows);
                }
                speculator_->propose_lattice(full_prefix, cur_draft_span, cur_lattice, params.seq_id);
            }
            if (use_mtp_sam && !newly_committed.empty()) {
                mtp_sam.append_batch(newly_committed.data(), newly_committed.size());
            }
            if (use_mtp) {
                bool sam_handled = false;
                if (use_mtp_sam) {
                    int mlen = 0, mocc = 0;
                    if (mtp_sam.propose(full_prefix.data(), full_prefix.size(), std::min(draft_span_max, 8), 5, sam_match_buf, mlen, mocc) &&
                        mocc >= 2 && static_cast<int>(sam_match_buf.size()) >= 2) {
                        cur_lattice.clear();
                        cur_lattice.reserve(sam_match_buf.size());
                        for (int32_t tok : sam_match_buf) {
                            DraftSlotCandidate c;
                            c.tok[0] = tok;
                            c.prob[0] = 0.90f;
                            c.margin = 0.85f;
                            c.entropy = 0.15f;
                            cur_lattice.push_back(c);
                        }
                        mtp_sam_hits++;
                        sam_handled = true;
                    }
                }
                if (!sam_handled) {
                    const int32_t gap_end = cur_pos + 1;
                    if (mtp_synced_until < gap_end) {
                        const int gap_n = gap_end - mtp_synced_until;
                        sam_sync_pos_buf.resize(static_cast<size_t>(gap_n));
                        for (int g = 0; g < gap_n; ++g) {
                            sam_sync_pos_buf[static_cast<size_t>(g)] = mtp_synced_until + g;
                        }
                        backend_.mtp_sync_prefix(full_prefix.data() + mtp_synced_until, sam_sync_pos_buf.data(), gap_n, params.seq_id);
                        mtp_synced_until = gap_end;
                    }
                    std::vector<DraftSlotCandidate> mtp_lat;
                    const int32_t* acc_ptr = (n_accepted > 0) ? (eval_kept_toks.data() + 1) : nullptr;
                    const int mtp_k = use_speculator ? 1 : cur_draft_span;
                    backend_.mtp_sync_and_draft_lattice(
                        acc_ptr, n_accepted, bonus_tok, gap_end,
                        mtp_k,
                        use_speculator ? 0.0f : draft_p_min,
                        use_speculator ? 0.0f : draft_margin_min,
                        use_speculator ? 0.0f : cost_ratio_ewma,
                        /*use_target_h=*/true, mtp_lat, params.seq_id);
                    mtp_synced_until = static_cast<int32_t>(full_prefix.size());
                    if (!use_speculator) {
                        cur_lattice = std::move(mtp_lat);
                    } else if (!mtp_lat.empty()) {
                        if (cur_lattice.empty()) {
                            cur_lattice.push_back(mtp_lat[0]);
                        } else if (mtp_lat[0].margin >= cur_lattice[0].margin) {
                            cur_lattice[0] = mtp_lat[0]; // DMTP slot-0 anchor override
                        }
                    }
                }
            }
            const double dft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            t_dft_total_ms += dft_ms;
            if (!cur_lattice.empty()) {
                total_spec_calls++;
                if (use_mtp && cycle_tgt_ms > 0.05) {
                    const float step_ratio = static_cast<float>((dft_ms / static_cast<double>(cur_lattice.size())) / cycle_tgt_ms);
                    cost_ratio_ewma = (cost_ratio_ewma <= 0.0f) ? step_ratio : (0.80f * cost_ratio_ewma + 0.20f * step_ratio);
                }
            }
        }

        const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        result.tokens = committed_toks;
        result.text   = committed_text;
        result.iterations = std::max(1, cycles);
        result.total_diffusion_passes = std::max(1, cycles);
        result.cumulative_active_work = std::max(1, total_eval_tokens);
        result.total_blocks = std::max(1, cycles);
        result.avg_active_tokens_per_pass = cycles > 0 ? (static_cast<double>(total_eval_tokens) / cycles) : 1.0;
        result.avg_passes_per_block = 1.0;
        result.tok_per_iter = cycles > 0 ? (static_cast<double>(committed_toks.size()) / cycles) : static_cast<double>(committed_toks.size());
        result.total_time_ms = total_ms;
        result.tok_per_s = total_ms > 0.0 ? (committed_toks.size() * 1000.0 / total_ms) : 0.0;
        result.stop_reason = stop_reason;
        result.spec_drafted_tokens = total_spec_drafted;
        result.spec_accepted_tokens = total_spec_accepted;
        result.spec_accept_rate = total_spec_drafted > 0
            ? (static_cast<double>(total_spec_accepted) / static_cast<double>(total_spec_drafted))
            : 0.0;
        result.spec_avg_draft_len = total_spec_calls > 0
            ? (static_cast<double>(total_spec_drafted) / static_cast<double>(total_spec_calls))
            : 0.0;

        if (profile_spec) {
            const double avg_commit = cycles > 0 ? (static_cast<double>(committed_toks.size()) / cycles) : 0.0;
            const double avg_w_eval = cycles > 0 ? (static_cast<double>(total_eval_tokens) / cycles) : 0.0;
            uint64_t cg_hits = 0, cg_misses = 0;
            backend_.get_cuda_graph_stats(cg_hits, cg_misses);
            fprintf(stderr,
                "[profile-spec] mode=%s cycles=%d (tree=%d sam_hits=%d) toks=%zu avg_commit=%.2f avg_W_eval=%.2f "
                "accept=%d/%d (%.1f%%) t_tgt=%.1fms t_ver=%.1fms t_rb=%.1fms t_dft=%.1fms "
                "cost_ratio=%.3f n_splits=%d marlin_repacked=%d cuda_graph=%llu/%llu speed=%.2f tok/s\n",
                use_speculator ? "specdec" : "mtp",
                cycles, tree_cycles, mtp_sam_hits, committed_toks.size(), avg_commit, avg_w_eval,
                total_spec_accepted, total_spec_drafted, result.spec_accept_rate * 100.0,
                t_tgt_total_ms, t_ver_total_ms, t_rb_total_ms, t_dft_total_ms,
                cost_ratio_ewma, backend_.graph_n_splits(), backend_.marlin_repacked_count(),
                static_cast<unsigned long long>(cg_hits), static_cast<unsigned long long>(cg_misses),
                result.tok_per_s);
            fflush(stderr);
        }

        if (callback) {
            StepEvent ev;
            ev.step = cycles;
            ev.committed_upto = static_cast<int>(committed_toks.size());
            ev.canvas = committed_toks;
            ev.active_len = static_cast<int>(committed_toks.size());
            ev.done = true;
            ev.reason = stop_reason;
            ev.tok_per_s = result.tok_per_s;
            ev.tok_per_iter = result.tok_per_iter;
            callback(ev);
        }
        return result;
    }

    // 2. Configure Whole-Output Lock-Free Asynchronous Sparse Random-Block Canvas
    const int b = std::max(1, std::min(8, params.block_size));
    const int M = std::max(1, (n_predict + b - 1) / b);
    const int L_padded = M * b;
    const int k_req = std::max(1, std::min(4, params.sparse_blocks));
    const int32_t fallback_tok = std::max<int32_t>(0, tokenizer_.pad_or_fallback());

    // Configure Async Sparse DeltaLog for recurrent/hybrid models (zero n_rs_seq snapshots!)
    bool deltalog_ok = false;
    int dl_max_tokens = 0;
    int dl_base_pos = 0;
    int min_mutable_block = 0;
    if (backend_.is_recurrent_or_hybrid()) {
        const int n_chk = (params.deltalog_checkpoints > 0) ? params.deltalog_checkpoints : 6;
        const int req_dl_toks = std::min(L_padded + b, 2048);
        deltalog_ok = backend_.deltalog_configure(req_dl_toks, n_chk);
        if (deltalog_ok) {
            backend_.deltalog_capture_prompt();
            dl_max_tokens = backend_.deltalog_max_tokens();
        } else if (!backend_.supports_kv_truncate()) {
            throw std::runtime_error(
                "Diffusion invariant violated: DeltaLog failed to configure on recurrent/hybrid model "
                "(refusing autoregressive fallback)");
        }
    }

    // Static padded KV window (rounded up to 256) so kq_mask->ne[0] stays constant -> 100% CUDA Graph hits
    uint32_t cur_min_n_kv = static_cast<uint32_t>(std::min(backend_.n_ctx(), ((P_0 + std::min(L_padded, 256) + 255) / 256) * 256));
    backend_.kv_set_min_n_kv(cur_min_n_kv);

    // Allocate whole-output canvas [0, L_padded + 1) (extra +1 slot receives prediction from last position)
    std::vector<AsyncCanvasSlot> canvas(static_cast<size_t>(L_padded + 1));
    std::vector<AsyncBlockState> blocks(static_cast<size_t>(M));
    std::vector<uint8_t> slot_in_kv(static_cast<size_t>(L_padded + 1), 0);
    std::vector<uint8_t> slot_agreed(static_cast<size_t>(L_padded + 1), 0);
    for (int m = 0; m < M; ++m) {
        blocks[m].start_pos = m * b;
        blocks[m].len = b;
    }

    // Initialize slot 0 from exact prefill posterior (remains 100% overwritable — NO locking!)
    for (int c = 0; c < 4; ++c) {
        canvas[0].tok[c]  = (first_red.tok[c] >= 0) ? first_red.tok[c] : fallback_tok;
        canvas[0].prob[c] = first_red.prob[c];
    }
    canvas[0].entropy = first_red.entropy_estimate;
    canvas[0].visits  = 1;
    slot_agreed[0]    = 1;

    // Seed virgin slots ONLY (visits == 0) using ContextTrie(12) / in-context n-gram transition prior
    auto predict_prior_tok = [&](int p, ModelTransition* out_hit) -> int32_t {
        if (out_hit) *out_hit = ModelTransition{};
        auto prev_tok = [&](int offset) -> int32_t {
            const int idx = p - offset;
            if (idx >= 0) return (canvas[idx].tok[0] >= 0) ? canvas[idx].tok[0] : fallback_tok;
            const int pr_idx = P_0 + idx;
            return (pr_idx >= 0 && pr_idx < P_0) ? effective_prompt[pr_idx] : -1;
        };
        const int32_t p1 = prev_tok(1);
        const int32_t p2 = prev_tok(2);
        const int32_t p3 = prev_tok(3);

        // 1. Check longest suffix match via ContextTrie (up to 12 tokens) + NgramPool first!
        if (guesser_) {
            std::vector<int32_t> ctx_toks;
            ctx_toks.reserve(12);
            for (int off = 12; off >= 1; --off) {
                int32_t t = prev_tok(off);
                if (t >= 0) ctx_toks.push_back(t);
            }
            if (!ctx_toks.empty()) {
                auto g_out = guesser_->make_guesses(1, ctx_toks);
                if (!g_out.empty() && g_out[0] >= 0 && g_out[0] != fallback_tok) {
                    return g_out[0];
                }
            }
        }

        // 2. Fallback to live neural transition table (3-gram -> confirmed 2-gram only; no 1-gram collisions!)
        const ModelTransition* hit = nullptr;
        if (p3 >= 0 && p2 >= 0 && p1 >= 0) {
            auto it = trigram_table.find(hash_triple(p3, p2, p1));
            if (it != trigram_table.end()) hit = &it->second;
        }
        if (!hit && p2 >= 0 && p1 >= 0) {
            auto it = bigram_table.find(hash_pair(p2, p1));
            if (it != bigram_table.end() && it->second.count >= 2) hit = &it->second;
        }
        if (hit && hit->tok[0] >= 0) {
            if (out_hit) *out_hit = *hit;
            return hit->tok[0];
        }
        return -1;
    };

    auto seed_virgin_range = [&](int from_p, int to_p) {
        for (int p = std::max(1, from_p); p < std::min(L_padded, to_p); ++p) {
            if (canvas[p].visits > 0) continue; // Zero Field Amnesia: NEVER touch visited neural slots!
            ModelTransition hit;
            int32_t guess = predict_prior_tok(p, &hit);
            if (hit.tok[0] >= 0) {
                for (int c = 0; c < 4; ++c) {
                    canvas[p].tok[c]  = (hit.tok[c] >= 0) ? hit.tok[c] : hit.tok[0];
                    canvas[p].prob[c] = hit.prob[c];
                }
                continue;
            }
            if (guess < 0) {
                guess = fallback_tok;
            }
            canvas[p].tok[0] = guess;
            canvas[p].prob[0] = 0.25f;
        }
    };

    // Dynamic Soft EOG-Bounded Active Span M_active (100% Overwritable!)
    // Opt-in Speculative / MTP Adaptive Draft-Length (DiffuSpec ADL), Top-4 Lattice Seeding,
    // DFlash2/DiffuSpec Causal-Consistency Path Search (CPS), Prophet Margin & DMTP Anchor.
    const bool spec_block_parallel = use_speculator && speculator_->is_block_parallel();
    const bool spec_needs_features = use_speculator && speculator_->needs_target_features();
    const int draft_span_max = use_speculator
        ? std::max(1, params.speculative.draft_max > 0 ? params.speculative.draft_max : 4)
        : (use_mtp ? std::max(1, params.nextn > 0 ? params.nextn : backend_.nextn_layers()) : 0);
    const int draft_span_min = (use_speculator || use_mtp)
        ? std::clamp(params.speculative.draft_min > 0 ? params.speculative.draft_min : 1, 1, std::max(1, draft_span_max))
        : 0;
    const float draft_p_min = params.speculative.draft_p_min;
    const float draft_margin_min = params.speculative.draft_margin_min;
    const bool adl_enabled = (use_speculator || use_mtp) && params.speculative.adaptive_draft_len;
    const bool cps_enabled = (use_speculator || use_mtp) && params.speculative.candidate_path_search;

    int cur_draft_span = draft_span_max;
    float accept_ewma = 0.65f;
    int adl_cooldown = 0;
    int total_spec_drafted = 0;
    int total_spec_accepted = 0;
    int total_spec_calls = 0;
    int last_reseed_iter = -10;
    int feature_synced_upto = 0;

    std::vector<uint8_t> slot_drafted(static_cast<size_t>(L_padded + 1), 0);
    std::vector<float>   slot_draft_margin(static_cast<size_t>(L_padded + 1), 0.0f);

    auto seed_speculative_frontier = [&](int start_p) {
        if ((!use_speculator && !use_mtp) || cur_draft_span <= 0) return;
        if (adl_cooldown > 0) {
            adl_cooldown--;
            return;
        }
        if (start_p <= 0 || start_p >= L_padded || canvas[start_p].visits > 0) return;

        const int32_t anchor_tok = (canvas[start_p - 1].tok[0] >= 0) ? canvas[start_p - 1].tok[0] : fallback_tok;
        std::vector<DraftSlotCandidate> lattice;
        std::vector<DraftSlotCandidate> mtp_anchor_lat;

        // DMTP first-token anchor: when BOTH MTP and external speculator are opted in,
        // obtain target MTP head-0 distribution for the critical first frontier position start_p.
        bool have_mtp_anchor = false;
        if (use_mtp && use_speculator && anchor_tok >= 0) {
            have_mtp_anchor = backend_.predict_nextn_lattice(
                anchor_tok, P_0 + start_p - 1, 1, 0.0f, 0.0f, mtp_anchor_lat, params.seq_id) &&
                !mtp_anchor_lat.empty();
        }

        bool drafted = false;
        if (use_speculator) {
            std::vector<int32_t> full_prefix = effective_prompt;
            full_prefix.reserve(effective_prompt.size() + static_cast<size_t>(start_p));
            for (int i = 0; i < start_p && i < L_padded; ++i) {
                full_prefix.push_back(canvas[i].tok[0] >= 0 ? canvas[i].tok[0] : fallback_tok);
            }
            drafted = speculator_->propose_lattice(full_prefix, cur_draft_span, lattice, params.seq_id) > 0;
        }
        if (!drafted && use_mtp && anchor_tok >= 0) {
            drafted = backend_.predict_nextn_lattice(
                anchor_tok, P_0 + start_p - 1, cur_draft_span, draft_p_min, draft_margin_min, lattice, params.seq_id);
        }
        if (!drafted || lattice.empty()) return;

        // Apply DMTP Product-of-Experts fusion at slot 0 if both MTP anchor and draft lattice exist
        if (have_mtp_anchor && use_speculator && !lattice.empty()) {
            const auto& ma = mtp_anchor_lat[0];
            auto& d0 = lattice[0];
            if (ma.margin >= 0.45f && ma.tok[0] >= 0 && ma.tok[0] != d0.tok[0]) {
                // MTP has high Prophet margin on slot 0 -> promote MTP anchor as primary candidate, keep draft as runner-up
                DraftSlotCandidate fused = ma;
                bool dup = false;
                for (int c = 0; c < 4; ++c) {
                    if (fused.tok[c] == d0.tok[0]) { dup = true; break; }
                }
                if (!dup) {
                    fused.tok[3]  = d0.tok[0];
                    fused.prob[3] = d0.prob[0] * 0.5f;
                }
                d0 = fused;
            }
        }

        // Training-free DiffuSpec / DFlash2 Causal-Consistency Path Search (CPS) using live neural transitions
        if (cps_enabled && lattice.size() >= 2) {
            auto neural_pair_bonus = [&](int /*pos_idx*/, int32_t a, int32_t b_tok) -> float {
                auto it_bi = bigram_table.find(hash_pair(a, b_tok));
                if (it_bi != bigram_table.end() && it_bi->second.count >= 2) {
                    return 0.35f;
                }
                auto it_uni = unigram_table.find(a);
                if (it_uni != unigram_table.end()) {
                    for (int c = 0; c < 4; ++c) {
                        if (it_uni->second.tok[c] == b_tok) {
                            return 0.30f * it_uni->second.prob[c];
                        }
                    }
                }
                return 0.0f;
            };
            DiffusionSpeculator::select_coherent_candidate_path(anchor_tok, lattice, neural_pair_bonus);
        }

        int written = 0;
        for (size_t d = 0; d < lattice.size(); ++d) {
            const int p = start_p + static_cast<int>(d);
            if (p >= L_padded || canvas[p].visits > 0) break; // Zero locking: NEVER overwrite visited neural slots
            const auto& cand = lattice[d];
            if (cand.tok[0] < 0) break;
            for (int c = 0; c < 4; ++c) {
                canvas[p].tok[c]  = (cand.tok[c] >= 0) ? cand.tok[c] : cand.tok[0];
                canvas[p].prob[c] = std::clamp(cand.prob[c], 0.0f, 0.99f);
            }
            if (canvas[p].prob[0] < 0.1f) canvas[p].prob[0] = 0.75f;
            canvas[p].entropy = std::clamp(cand.entropy, 0.0f, 1.0f);
            slot_drafted[p] = 1;
            slot_draft_margin[p] = cand.margin;
            written++;
        }
        if (written > 0) {
            total_spec_drafted += written;
            total_spec_calls++;
        }
    };

    if (use_speculator) {
        speculator_->observe(effective_prompt);
    }

    const int init_dl_M_lim = (deltalog_ok && dl_max_tokens > 2 * b)
        ? std::max(1, (dl_max_tokens - b) / b)
        : M;
    int M_active = (params.canvas_eog_trim || init_dl_M_lim < M)
        ? std::min({M, init_dl_M_lim, std::max(k_req, k_req * 2)})
        : M;
    int ngram_indexed_upto = 0;
    seed_virgin_range(1, M_active * b);
    seed_speculative_frontier(1);

    auto recompute_block_stats = [&](int m) {
        auto& blk = blocks[m];
        float sum_h = 0.0f;
        float sum_err = 0.0f;
        int unagreed = 0;
        bool eog = false;
        const int p0 = blk.start_pos;
        const int p1 = std::min(L_padded, p0 + blk.len);
        const int cnt = std::max(1, p1 - p0);
        for (int p = p0; p < p1; ++p) {
            sum_h += canvas[p].entropy;
            sum_err += (1.0f - std::clamp(canvas[p].prob[0], 0.0f, 1.0f));
            if (!slot_agreed[p]) unagreed++;
            if (canvas[p].tok[0] >= 0 && tokenizer_.is_eog(canvas[p].tok[0])) {
                eog = true;
            }
        }
        blk.mean_entropy = sum_h / static_cast<float>(cnt);
        blk.mean_err     = sum_err / static_cast<float>(cnt);
        blk.fp_resid     = static_cast<float>(unagreed) / static_cast<float>(cnt);
        blk.has_eog      = eog;
    };
    for (int m = 0; m < M_active; ++m) recompute_block_stats(m);

    // Budget & Boltzmann / Gibbs sampling state
    const int max_iters = (params.max_iters > 0)
        ? params.max_iters
        : std::max(64, n_predict + 64);

    Xoshiro256pp rng(static_cast<uint64_t>(params.sampling.seed) ^ 0x9e3779b97f4a7c15ULL);
    const float w_H   = 0.20f;
    const float w_FP  = 2.6f;
    const float w_S   = 2.4f;
    const float w_V   = 1.8f;
    const float w_age = 0.10f;
    const float beta  = std::max(0.1f, params.boltzmann_beta);
    const float eps_floor = std::max(1e-4f, params.boltzmann_floor);

    std::deque<float> recent_flip_rates;
    int total_passes = 0;
    int total_block_evals = 0;
    int cumulative_active_work = 0;
    StopReason stop_reason = StopReason::MAX_TOKENS;

    const bool profile_pass = (std::getenv("DIFFUSION_PROFILE_PASS") != nullptr);
    double prof_kv_ms = 0.0, prof_dl_ms = 0.0, prof_fwd_ms = 0.0, prof_red_ms = 0.0, prof_cpu_ms = 0.0;

    // Reusable per-pass host buffers (zero heap allocation inside loop!)
    std::vector<int32_t> sel_blocks;
    std::vector<int32_t> block_starts;
    std::vector<int32_t> rel_block_starts;
    std::vector<int32_t> custom_pos;
    std::vector<int32_t> tok1, tok2, tok3, tok4;
    std::vector<float>   w1, w2, w3, w4;
    std::vector<std::pair<float, int32_t>> gumbel_keys;
    sel_blocks.reserve(4);
    block_starts.reserve(4);
    rel_block_starts.reserve(4);
    gumbel_keys.reserve(static_cast<size_t>(M));

    // CUDA 13 Conditional WHILE Graph Loop State (Phase 4A Single-GPU & Phase 4B Multi-GPU TP)
    // Enabled for opt-in AR/n-gram speculators directly via burst-boundary frontier seeding,
    // and for feature-conditioned DFlash/EAGLE3/MTP once active horizon has finished expanding!
    llama_context* raw_ctx = static_cast<llama_context*>(backend_.raw_llama_context());
    const int cg_mode = backend_.cond_graph_loop_mode();
    const bool graph_loop_eligible =
        (raw_ctx != nullptr) &&
        (cg_mode > 0) &&
        !params.debug_ar_oracle &&
        !params.logprobs &&
        params.sampling.grammar.empty() &&
        params.sampling.json_schema.empty() &&
        params.sampling.logit_bias.empty() &&
        params.sampling.mirostat == 0 &&
        params.sampling.repeat_penalty == 1.0f &&
        params.sampling.frequency_penalty == 0.0f &&
        params.sampling.presence_penalty == 0.0f &&
        !profile_pass &&
        (k_req * b <= 32) &&
        (M >= k_req);

    bool graph_loop_failed = false;
    bool need_graph_reinspect = true;
    int  warmup_passes_since_kv_change = 0;
    int  last_graph_W_sparse = -1;
    uint64_t cg_rng_state = static_cast<uint64_t>(params.sampling.seed) ^ 0x9e3779b97f4a7c15ULL;
    kernels::Cuda13GraphLoopRunner cg_runner;
    kernels::CudaGraphLoopParams cg_params;
    std::vector<kernels::GraphSlotData>  cg_canvas;
    std::vector<kernels::GraphBlockData> cg_blocks;
    if (graph_loop_eligible) {
        cg_params.prompt_len        = P_0;
        cg_params.n_predict         = n_predict;
        cg_params.block_size        = b;
        cg_params.k_req             = k_req;
        cg_params.L_padded          = L_padded;
        cg_params.M_total           = M;
        cg_params.max_iters         = max_iters;
        cg_params.burst_limit       = std::max(1, backend_.graph_burst_iters());
        cg_params.fallback_tok      = fallback_tok;
        cg_params.seq_id            = params.seq_id;
        cg_params.deltalog_ok       = deltalog_ok ? 1 : 0;
        cg_params.dl_max_tokens     = dl_max_tokens;
        cg_params.dl_base_pos       = dl_base_pos;
        cg_params.min_mutable_block = min_mutable_block;
        cg_params.canvas_eog_trim   = params.canvas_eog_trim ? 1 : 0;
        cg_params.exit_on_frontier_expand = (use_speculator || use_mtp) ? 1 : 0;
        if (use_speculator || use_mtp) {
            cg_params.burst_limit = std::clamp(std::max(1, draft_span_max / std::max(1, b)) + 1, 2, std::max(2, backend_.graph_burst_iters()));
        }
        cg_params.boltzmann_beta    = beta;
        cg_params.boltzmann_floor   = eps_floor;
        cg_params.eq_err_thresh     = params.eq_err_thresh;
        cg_params.eq_entropy_thresh = params.eq_entropy_thresh;
        cg_params.temp              = params.sampling.temp;
        cg_params.min_p             = params.sampling.min_p;
        cg_params.rng_seed          = params.sampling.seed;
        for (int32_t t = 0; t < backend_.n_vocab(); ++t) {
            if (tokenizer_.is_eog(t) && cg_params.eog_tokens.size() < 16) {
                cg_params.eog_tokens.push_back(t);
            }
        }
        cg_canvas.resize(canvas.size());
        cg_blocks.resize(blocks.size());
    }

    // 3. Main Lock-Free Asynchronous Sparse Random-Block Diffusion Loop
    for (int iter = 1; iter <= max_iters; ++iter) {
        // Advance sliding DeltaLog anchor once agreed prefix moves sufficiently ahead of dl_base_pos
        if (deltalog_ok && dl_max_tokens > 4 * b && M * b > dl_base_pos + dl_max_tokens - 2 * b) {
            const int active_rel_toks = M_active * b - dl_base_pos;
            const int trigger_toks = std::max(4 * b, dl_max_tokens - std::max(8 * b, dl_max_tokens / 4));
            if (active_rel_toks >= trigger_toks) {
                const int cushion_blocks = std::max(k_req + 2, 8);
                const int max_anchor_blk = std::max(min_mutable_block, M_active - cushion_blocks);
                int safe_blk = min_mutable_block;
                while (safe_blk < max_anchor_blk) {
                    const auto& blk = blocks[safe_blk];
                    if (blk.visits == 0 || blk.fp_resid > 0.0f || blk.staleness > 0.05f) break;
                    bool slots_ok = true;
                    const int p0 = safe_blk * b;
                    for (int r = 0; r < b; ++r) {
                        if (!slot_agreed[p0 + r] || !slot_in_kv[p0 + r]) { slots_ok = false; break; }
                    }
                    if (!slots_ok || !slot_agreed[p0 + b]) break;
                    safe_blk++;
                }
                const int adv = (safe_blk - min_mutable_block) * b;
                const int min_adv = std::max(2 * b, std::min(64, dl_max_tokens / 4));
                if (adv >= min_adv && adv < dl_max_tokens) {
                    if (backend_.deltalog_advance_anchor(adv)) {
                        dl_base_pos += adv;
                        min_mutable_block = dl_base_pos / b;
                        cg_params.dl_base_pos = dl_base_pos;
                        cg_params.min_mutable_block = min_mutable_block;
                    }
                }
            }
        }

        // Grow static padded KV window in 256-token increments only when active canvas crosses boundary
        const uint32_t needed_kv = static_cast<uint32_t>(std::min(backend_.n_ctx(), ((P_0 + M_active * b + 255) / 256) * 256));
        const int cur_W_sparse = std::min(std::max(1, M_active - min_mutable_block), k_req) * b;
        if (needed_kv > cur_min_n_kv || (last_graph_W_sparse > 0 && cur_W_sparse != last_graph_W_sparse)) {
            if (needed_kv > cur_min_n_kv) {
                cur_min_n_kv = needed_kv;
                backend_.kv_set_min_n_kv(cur_min_n_kv);
            }
            warmup_passes_since_kv_change = 0;
            need_graph_reinspect = true;
        }
        last_graph_W_sparse = cur_W_sparse;

        // Phase 4A/4B: Launch GPU-resident Conditional WHILE Graph Burst (Single-GPU or Multi-GPU TP).
        // For AR/n-gram speculators (no per-token hidden-state extraction), run directly with exit_on_frontier_expand=1;
        // for feature-conditioned DFlash/EAGLE3/separate-KV MTP, engage once horizon is fully expanded (M_active == M).
        const bool burst_allowed_for_spec =
            (!spec_needs_features && !use_mtp) || (M_active >= M);
        if (graph_loop_eligible && !graph_loop_failed && burst_allowed_for_spec && warmup_passes_since_kv_change >= 2) {
            if (use_speculator || use_mtp) {
                cg_params.burst_limit = std::clamp(std::max(1, cur_draft_span / std::max(1, b)) + 1, 2, std::max(2, backend_.graph_burst_iters()));
            }
            if (cg_runner.prepare_any(raw_ctx, cg_mode, cg_params, need_graph_reinspect)) {
                need_graph_reinspect = false;
                for (size_t i = 0; i < canvas.size(); ++i) {
                    auto& dst = cg_canvas[i];
                    const auto& src = canvas[i];
                    for (int c = 0; c < 4; ++c) {
                        dst.tok[c]  = src.tok[c];
                        dst.prob[c] = src.prob[c];
                    }
                    dst.entropy       = src.entropy;
                    dst.stable_streak = src.stable_streak;
                    dst.visits        = src.visits;
                }
                for (size_t m = 0; m < blocks.size(); ++m) {
                    auto& dst = cg_blocks[m];
                    const auto& src = blocks[m];
                    dst.start_pos    = src.start_pos;
                    dst.len          = src.len;
                    dst.mean_entropy = src.mean_entropy;
                    dst.mean_err     = src.mean_err;
                    dst.fp_resid     = src.fp_resid;
                    dst.staleness    = src.staleness;
                    dst.visits       = src.visits;
                    dst.last_pass    = src.last_pass;
                    dst.has_eog      = src.has_eog ? 1 : 0;
                }

                const int prev_M_active = M_active;
                bool eq_reached = false;
                int32_t confirmed_eog_blk = -1;
                int32_t burst_flips = 0;
                double burst_ms = 0.0;
                if (cg_runner.run_burst(
                        raw_ctx, cg_params, cg_canvas, cg_blocks, slot_agreed, slot_in_kv,
                        M_active, total_passes, total_block_evals, cumulative_active_work,
                        cg_rng_state, eq_reached, confirmed_eog_blk, burst_flips, burst_ms)) {
                    for (size_t i = 0; i < canvas.size(); ++i) {
                        auto& dst = canvas[i];
                        const auto& src = cg_canvas[i];
                        for (int c = 0; c < 4; ++c) {
                            dst.tok[c]  = src.tok[c];
                            dst.prob[c] = src.prob[c];
                        }
                        dst.entropy       = src.entropy;
                        dst.stable_streak = src.stable_streak;
                        dst.visits        = src.visits;
                    }
                    for (size_t m = 0; m < blocks.size(); ++m) {
                        auto& dst = blocks[m];
                        const auto& src = cg_blocks[m];
                        dst.mean_entropy = src.mean_entropy;
                        dst.mean_err     = src.mean_err;
                        dst.fp_resid     = src.fp_resid;
                        dst.staleness    = src.staleness;
                        dst.visits       = static_cast<uint16_t>(std::min<uint32_t>(65535u, src.visits));
                        dst.last_pass    = src.last_pass;
                        dst.has_eog      = (src.has_eog != 0);
                        dst.in_kv        = (src.visits > 0);
                    }
                    if (guesser_ || use_speculator) {
                        int agreed_toks = 0;
                        const int span_lim = M_active * b;
                        while (agreed_toks < span_lim && slot_agreed[agreed_toks]) agreed_toks++;
                        if (agreed_toks > ngram_indexed_upto) {
                            std::vector<int32_t> chunk;
                            chunk.reserve(static_cast<size_t>(agreed_toks - ngram_indexed_upto));
                            for (int p = ngram_indexed_upto; p < agreed_toks && p < L_padded; ++p) {
                                if (canvas[p].tok[0] >= 0) chunk.push_back(canvas[p].tok[0]);
                            }
                            if (!chunk.empty()) {
                                if (guesser_) guesser_->update_ngram(chunk);
                                if (use_speculator) speculator_->observe(chunk);
                            }
                            ngram_indexed_upto = agreed_toks;
                        }
                    }
                    if (M_active > prev_M_active) {
                        seed_virgin_range(1, M_active * b);
                        if (use_speculator || use_mtp) {
                            // Track burst acceptance on previously drafted slots before seeding fresh frontier
                            int b_ver = 0, b_acc = 0;
                            for (int p = 1; p < prev_M_active * b && p < L_padded; ++p) {
                                if (slot_drafted[p] && canvas[p].visits > 0) {
                                    slot_drafted[p] = 0;
                                    b_ver++;
                                    if (slot_agreed[p]) b_acc++;
                                }
                            }
                            if (b_ver > 0) {
                                total_spec_accepted += b_acc;
                                const float ratio = static_cast<float>(b_acc) / static_cast<float>(b_ver);
                                accept_ewma = 0.70f * accept_ewma + 0.30f * ratio;
                                if (use_speculator) speculator_->on_feedback(b_ver, b_acc, params.seq_id);
                                if (adl_enabled) {
                                    if (accept_ewma >= 0.70f) cur_draft_span = std::min(draft_span_max, cur_draft_span + 2);
                                    else if (accept_ewma >= 0.55f) cur_draft_span = std::min(draft_span_max, cur_draft_span + 1);
                                    else if (accept_ewma < 0.35f) cur_draft_span = std::max(draft_span_min, cur_draft_span - 1);
                                }
                            }
                            seed_speculative_frontier(prev_M_active * b);
                        }
                        for (int m = prev_M_active; m < M_active; ++m) {
                            if (blocks[m].visits == 0) recompute_block_stats(m);
                        }
                    }

                    iter = total_passes;
                    if (callback && !eq_reached) {
                        const double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                        StepEvent ev;
                        ev.step = iter;
                        ev.active_len = std::min(n_predict, M_active * b);
                        ev.committed_upto = 0;
                        ev.canvas.resize(static_cast<size_t>(ev.active_len));
                        for (int p = 0; p < ev.active_len; ++p) ev.canvas[p] = canvas[p].tok[0];
                        ev.done = false;
                        ev.tok_per_iter = total_passes > 0 ? (static_cast<double>(ev.active_len) / static_cast<double>(total_passes)) : 0.0;
                        ev.tok_per_s = el_ms > 0.0 ? (ev.active_len * 1000.0 / el_ms) : 0.0;
                        if (!callback(ev)) {
                            stop_reason = StopReason::CANCELLED;
                            break;
                        }
                    }
                    if (eq_reached) {
                        stop_reason = (confirmed_eog_blk >= 0) ? StopReason::EOG : StopReason::MAX_TOKENS;
                        break;
                    }
                    continue;
                } else {
                    graph_loop_failed = true;
                }
            } else {
                // Single-GPU graph inspect / prepare unavailable (e.g. non-CUDA or multi-GPU pending 4B)
                graph_loop_failed = true;
            }
        }

        const int m_min = std::min(std::max(0, min_mutable_block), std::max(0, M_active - 1));
        const int k = std::min(std::max(1, M_active - m_min), k_req);
        const int W_sparse = k * b;

        // 3a. Boltzmann / Gibbs Free-Energy Weighted Random Block Sampling (Gumbel-top-k without replacement)
        // Find earliest unsettled block (for causal-wave energy shaping; NEVER locks any earlier block!)
        int earliest_unsettled = M_active;
        for (int m = m_min; m < M_active; ++m) {
            if (blocks[m].visits == 0 || blocks[m].fp_resid > 0.05f || blocks[m].staleness > 0.15f) {
                earliest_unsettled = m;
                break;
            }
        }

        gumbel_keys.clear();
        float sum_free_energy = 0.0f;
        for (int m = m_min; m < M_active; ++m) {
            const auto& blk = blocks[m];
            const float unvisited = (blk.visits == 0) ? 1.0f : 0.0f;
            const float age = std::min(1.0f, static_cast<float>(iter - static_cast<int>(blk.last_pass)) / static_cast<float>(std::max(1, M_active - m_min)));

            float F_m = w_V * unvisited + w_FP * blk.fp_resid + w_S * blk.staleness
                      + w_H * blk.mean_entropy * (blk.fp_resid > 0.0f || blk.staleness > 0.05f ? 1.0f : 0.15f)
                      + w_age * age;
            float eff_floor = eps_floor;

            if (m >= earliest_unsettled) {
                const int dist = m - earliest_unsettled;
                if (dist == 0) {
                    F_m += 2.6f; // Primary causal wavefront block
                } else if (dist < k) {
                    F_m += 1.4f; // Parallel wavefront lookahead block(s)
                } else {
                    // Damp far-future unready blocks so compute focuses on causally ready wavefront
                    // (remains strictly > 0 + eps_floor so any block can still be sampled!)
                    F_m *= std::exp(-1.1f * static_cast<float>(dist - k + 1));
                }
            } else if (blk.fp_resid == 0.0f && blk.staleness <= 0.05f && (earliest_unsettled - m) > 16) {
                const float damp = 1.0f / (1.0f + 0.25f * static_cast<float>(earliest_unsettled - m - 16));
                F_m *= damp;
                eff_floor *= damp;
            }
            // Prophet top-2 margin shaping: high-margin drafted unvisited blocks beyond primary wavefront
            // yield priority to uncertain frontier blocks while remaining strictly overwritable!
            if ((use_speculator || use_mtp) && blk.visits == 0 && m > earliest_unsettled) {
                float margin_sum = 0.0f;
                int drafted_cnt = 0;
                const int p0_m = blk.start_pos;
                const int p1_m = std::min(L_padded, p0_m + blk.len);
                for (int pp = p0_m; pp < p1_m; ++pp) {
                    if (slot_drafted[pp]) {
                        margin_sum += slot_draft_margin[pp];
                        drafted_cnt++;
                    }
                }
                if (drafted_cnt > 0) {
                    const float mean_margin = margin_sum / static_cast<float>(drafted_cnt);
                    if (mean_margin >= 0.55f) {
                        F_m *= 0.85f;
                    }
                }
            }
            sum_free_energy += F_m;

            const float score = std::exp(std::min(12.0f, beta * F_m)) + eff_floor;
            const float u = rng.next_unit();
            const float gumbel = -std::log(-std::log(u));
            const float key = std::log(score) + gumbel;
            gumbel_keys.emplace_back(key, m);
        }
        const float mean_F = sum_free_energy / static_cast<float>(std::max(1, M_active - m_min));

        std::nth_element(gumbel_keys.begin(), gumbel_keys.begin() + k, gumbel_keys.end(),
                         [](const auto& a, const auto& b_item) { return a.first > b_item.first; });
        sel_blocks.clear();
        for (int j = 0; j < k; ++j) {
            sel_blocks.push_back(gumbel_keys[j].second);
        }
        // Sort selected blocks ascending by position for causal consistency
        std::sort(sel_blocks.begin(), sel_blocks.end());

        // 3b. Prepare dKV-Cache (selective per-block refresh) & Async Sparse DeltaLog
        block_starts.clear();
        rel_block_starts.clear();
        custom_pos.resize(static_cast<size_t>(W_sparse));
        tok1.resize(static_cast<size_t>(W_sparse));
        tok2.resize(static_cast<size_t>(W_sparse));
        tok3.resize(static_cast<size_t>(W_sparse));
        tok4.resize(static_cast<size_t>(W_sparse));
        w1.resize(static_cast<size_t>(W_sparse));
        w2.resize(static_cast<size_t>(W_sparse));
        w3.resize(static_cast<size_t>(W_sparse));
        w4.resize(static_cast<size_t>(W_sparse));

        const auto tp0 = std::chrono::steady_clock::now();
        bool all_discrete = true;
        for (int j = 0; j < k; ++j) {
            const int m = sel_blocks[j];
            int p0 = blocks[m].start_pos;

            // Wavefront alignment: when evaluating the primary unsettled wavefront block (and not
            // revisiting an earlier block via Boltzmann eps_floor or staleness), align the b-token
            // window to start at (first_unagreed - 1) so all b slots perform fresh forward work
            // without wasting slots re-running already-agreed interior tokens. Zero token locking:
            // any earlier block m < earliest_unsettled still runs at its exact [m*b, m*b+b) range!
            if (m == earliest_unsettled && blocks[m].staleness <= 0.15f) {
                int first_unagreed = -1;
                const int scan_end = M_active * b;
                for (int p = std::max({1, dl_base_pos, blocks[m].start_pos}); p < scan_end; ++p) {
                    if (!slot_agreed[p]) {
                        first_unagreed = p;
                        break;
                    }
                }
                if (first_unagreed >= 1) {
                    int max_p0 = M_active * b - b;
                    if (j + 1 < k) {
                        max_p0 = std::min(max_p0, blocks[sel_blocks[j + 1]].start_pos - b);
                    }
                    p0 = std::max(dl_base_pos, std::min(first_unagreed - 1, max_p0));
                }
            }
            block_starts.push_back(p0);
            rel_block_starts.push_back(std::max(0, p0 - dl_base_pos));

            // dKV-Cache: remove ONLY previously populated KV cells inside [p0, p0 + b)
            bool any_in_kv = false;
            for (int r = 0; r < b; ++r) {
                if (slot_in_kv[p0 + r]) { any_in_kv = true; break; }
            }
            if (any_in_kv) {
                backend_.kv_rm_range(P_0 + p0, P_0 + p0 + b, params.seq_id);
            }

            for (int r = 0; r < b; ++r) {
                const int idx = j * b + r;
                const int p = p0 + r;
                custom_pos[idx] = P_0 + p;
                const int m_owner = std::min(M - 1, p / b);
                int32_t st_tok[4];
                float   st_w[4];
                compute_soft_thinking_weights(canvas[p], slot_agreed[p] != 0, blocks[m_owner].staleness, fallback_tok, st_tok, st_w);
                tok1[idx] = st_tok[0]; tok2[idx] = st_tok[1]; tok3[idx] = st_tok[2]; tok4[idx] = st_tok[3];
                w1[idx]   = st_w[0];   w2[idx]   = st_w[1];   w3[idx]   = st_w[2];   w4[idx]   = st_w[3];
                if (st_w[0] < 0.9999f) all_discrete = false;
            }
        }
        const auto tp1 = std::chrono::steady_clock::now();

        if (deltalog_ok) {
            backend_.deltalog_prepare_blocks(rel_block_starts.data(), k, b);
        }
        const auto tp2 = std::chrono::steady_clock::now();

        // 3c. Single Parallel Forward Pass across all k selected sparse blocks (W_sparse = k * b tokens)
        // Fast discrete path avoids 14 redundant superpos cudaMemcpy stalls when all active tokens are sharp,
        // EXCEPT during warmup passes for conditional graph capture where top-4 leaf tensors must exist.
        const bool force_superpos_capture = (graph_loop_eligible && !graph_loop_failed && warmup_passes_since_kv_change < 2);
        LogitsView lv = (all_discrete && !force_superpos_capture)
            ? backend_.eval_custom_pos(tok1.data(), W_sparse, custom_pos.data(), /*want_all=*/true, params.seq_id)
            : backend_.eval_superpos_top4(
                tok1.data(), tok2.data(), tok3.data(), tok4.data(),
                w1.data(), w2.data(), w3.data(), w4.data(),
                W_sparse, custom_pos.data(), /*want_all=*/true, params.seq_id);
        warmup_passes_since_kv_change++;
        const auto tp3 = std::chrono::steady_clock::now();

        auto preds = reduce_rows_top4(lv, W_sparse);
        const auto tp4 = std::chrono::steady_clock::now();
        if (profile_pass) {
            prof_kv_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            prof_dl_ms  += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
            prof_fwd_ms += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
            prof_red_ms += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
        }
        total_passes++;
        total_block_evals += k;
        cumulative_active_work += W_sparse;

        // 3d. Apply Posterior Updates, Emit TokenDiffs, Propagate Forward Causal & Backward Continuation Ripples
        // CRITICAL: Clear pre-pass staleness for all evaluated blocks BEFORE ripple propagation
        // so ripples from an earlier co-sampled block m_0 into m_1 > m_0 are NEVER erased!
        for (int j = 0; j < k; ++j) {
            const int m = sel_blocks[j];
            const int p0 = block_starts[j];
            for (int r = 0; r < b; ++r) slot_in_kv[p0 + r] = 1;
            const int m_lo = std::max(0, p0 / b);
            const int m_hi = std::min(M_active - 1, (p0 + b - 1) / b);
            for (int mm = m_lo; mm <= m_hi; ++mm) {
                blocks[mm].in_kv = true;
                blocks[mm].visits++;
                blocks[mm].last_pass = static_cast<uint32_t>(iter);
                blocks[mm].staleness = 0.0f;
            }
            blocks[m].staleness = 0.0f;
            if (blocks[m].visits == 0) blocks[m].visits = 1;
            blocks[m].last_pass = static_cast<uint32_t>(iter);
        }

        std::vector<TokenDiff> step_diffs;
        int pass_flips = 0;
        int earliest_dirty_pos = INT32_MAX;
        int verified_drafts_pass = 0;
        int accepted_drafts_pass = 0;
        int synced_block0_ok = 0;

        for (int j = 0; j < k; ++j) {
            const int m = sel_blocks[j];
            const int p0 = block_starts[j];

            int interior_flips = 0;
            int boundary_flip  = 0;
            float kl_shift_sum = 0.0f;
            bool upstream_flipped_in_blk = false;
            const bool base_consistent = (p0 == 0) || (slot_agreed[p0] != 0);

            for (int r = 0; r < b; ++r) {
                const int row = j * b + r;
                if (w1[static_cast<size_t>(row)] < 0.9999f) {
                    upstream_flipped_in_blk = true;
                }
                const int target_p = p0 + r + 1;
                if (target_p >= L_padded) continue;

                kernels::LogitsReduction4 red = preds[static_cast<size_t>(row)];
                if (!pure_greedy) {
                    const int32_t sampled = sample_row(lv, row, P_0 + target_p, red);
                    if (sampled >= 0 && sampled != red.tok[0]) {
                        red.tok[0] = sampled;
                    }
                }
                if (red.tok[0] < 0) red.tok[0] = fallback_tok;

                // Record in-context neural transitions only when input token was causally consistent
                const int cur_p = p0 + r;
                if (base_consistent && !upstream_flipped_in_blk) {
                    const int32_t c_tok = tok1[static_cast<size_t>(row)];
                    const int32_t p1 = (cur_p >= 1) ? canvas[cur_p - 1].tok[0] : (P_0 >= 1 ? effective_prompt[P_0 - 1] : -1);
                    const int32_t p2 = (cur_p >= 2) ? canvas[cur_p - 2].tok[0] : (P_0 >= 2 ? effective_prompt[P_0 - 2] : -1);
                    record_transition(p2, p1, c_tok, red);
                }

                // If an earlier slot inside THIS block already flipped and target_p is still virgin (visits == 0),
                // seed it from a strong multi-token ContextTrie/ModelTransition match; never hijack visited neural slots!
                if (upstream_flipped_in_blk && canvas[target_p].visits == 0) {
                    ModelTransition prior_hit;
                    const int32_t prior_tok = predict_prior_tok(target_p, &prior_hit);
                    if (prior_tok >= 0 && !tokenizer_.is_eog(prior_tok)) {
                        red.tok[0] = prior_tok;
                        if (prior_hit.tok[0] >= 0) {
                            for (int c = 0; c < 4; ++c) {
                                red.tok[c] = (prior_hit.tok[c] >= 0) ? prior_hit.tok[c] : prior_tok;
                                red.prob[c] = prior_hit.prob[c];
                            }
                        } else {
                            red.prob[0] = 0.55f;
                        }
                    }
                }

                auto& dst = canvas[target_p];
                const int32_t old_tok = dst.tok[0];
                const bool tok_changed = (old_tok != red.tok[0]);
                const bool flipped = (dst.visits == 0) || tok_changed;

                // Track draft verification outcome for DiffuSpec ADL & telemetry
                if (slot_drafted[target_p]) {
                    slot_drafted[target_p] = 0;
                    verified_drafts_pass++;
                    if (!tok_changed) {
                        accepted_drafts_pass++;
                    }
                }

                // Causally consistent prediction: target_p now holds the exact neural prediction
                // from an agreed prefix! (Still 100% overwritable — NO locking!)
                if (base_consistent && !upstream_flipped_in_blk) {
                    slot_agreed[target_p] = 1;
                    if (j == 0 && p0 == feature_synced_upto && r == synced_block0_ok) {
                        synced_block0_ok++;
                    }
                } else {
                    slot_agreed[target_p] = 0;
                }

                if (!flipped) {
                    // Smooth posterior blend when top-1 agrees (NO locking!)
                    for (int c = 0; c < 4; ++c) {
                        dst.tok[c]  = (red.tok[c] >= 0) ? red.tok[c] : red.tok[0];
                        dst.prob[c] = 0.5f * dst.prob[c] + 0.5f * red.prob[c];
                    }
                    dst.entropy = 0.5f * dst.entropy + 0.5f * red.entropy_estimate;
                    dst.stable_streak = static_cast<uint16_t>(std::min<int>(65535, dst.stable_streak + 1));
                } else {
                    const float p_old = std::max(1e-4f, dst.prob[0]);
                    const float p_new = std::max(1e-4f, red.prob[0]);
                    kl_shift_sum += std::abs(p_new - p_old);
                    for (int c = 0; c < 4; ++c) {
                        dst.tok[c]  = (red.tok[c] >= 0) ? red.tok[c] : red.tok[0];
                        dst.prob[c] = red.prob[c];
                    }
                    dst.entropy = red.entropy_estimate;
                    dst.stable_streak = 0;

                    if (tok_changed) {
                        pass_flips++;
                        if (r < b - 1) {
                            interior_flips++;
                            upstream_flipped_in_blk = true;
                        } else {
                            boundary_flip++;
                        }
                        earliest_dirty_pos = std::min(earliest_dirty_pos, target_p);
                        if (callback) {
                            step_diffs.push_back(TokenDiff{target_p, old_tok, red.tok[0], "", "", red.prob[0]});
                        }
                    }
                }
                dst.visits = static_cast<uint16_t>(std::min<int>(65535, dst.visits + 1));
            }

            // If an earlier revisit flipped a token, mark all downstream slots > earliest_dirty_pos un-agreed
            // so downstream blocks causally re-verify against the newly overwritten token!
            if (m < earliest_unsettled && (interior_flips + boundary_flip) > 0 && earliest_dirty_pos < L_padded) {
                for (int p_dn = earliest_dirty_pos + 1; p_dn < M_active * b; ++p_dn) {
                    slot_agreed[p_dn] = 0;
                }
            }

            const int m_lo = std::max(0, p0 / b);
            const int m_hi = std::min(M_active - 1, (p0 + b) / b);
            for (int mm = m_lo; mm <= m_hi; ++mm) {
                recompute_block_stats(mm);
            }

            // Forward causal staleness ripple to downstream blocks when an earlier block overwrote tokens
            const int total_block_flips = interior_flips + boundary_flip;
            if (total_block_flips > 0 && m < earliest_unsettled) {
                const float delta_F = (static_cast<float>(total_block_flips) / static_cast<float>(b)) * (1.2f + kl_shift_sum);
                const int dn_end = std::min(M_active, m + 8);
                for (int m_dn = m + 1; m_dn < dn_end; ++m_dn) {
                    const float ripple = delta_F * std::exp(-0.55f * static_cast<float>(m_dn - m));
                    if (ripple > 0.08f) {
                        blocks[m_dn].staleness += ripple;
                    }
                }
            }

            // Backward continuation ripple: if block m exhibits extreme perplexity spike on a fresh pass, nudge m-1!
            if (blocks[m].visits <= 2 && blocks[m].mean_entropy > 0.85f && blocks[m].mean_err > 0.88f && m > min_mutable_block) {
                blocks[m - 1].staleness += 0.30f * (blocks[m].mean_entropy - 0.85f);
            }
        }

        // Sync live target hidden states into MTP / DFlash / EAGLE3 KV cache when wavefront block 0
        // advanced contiguously from feature_synced_upto (zero extra target forward pass!).
        if ((use_mtp || spec_needs_features) && synced_block0_ok > 0 && block_starts[0] == feature_synced_upto) {
            if (use_mtp) {
                backend_.mtp_sync_prefix(tok1.data(), custom_pos.data(), synced_block0_ok, params.seq_id);
            }
            if (spec_needs_features) {
                speculator_->on_target_eval(tok1.data(), custom_pos.data(), synced_block0_ok, params.seq_id);
            }
            feature_synced_upto += synced_block0_ok;
        }

        // DiffuSpec Adaptive Draft-Length (ADL) controller update from online draft verification feedback
        if ((use_speculator || use_mtp) && verified_drafts_pass > 0) {
            total_spec_accepted += accepted_drafts_pass;
            const float pass_acc = static_cast<float>(accepted_drafts_pass) / static_cast<float>(verified_drafts_pass);
            accept_ewma = 0.70f * accept_ewma + 0.30f * pass_acc;
            if (use_speculator) {
                speculator_->on_feedback(verified_drafts_pass, accepted_drafts_pass, params.seq_id);
            }
            if (adl_enabled) {
                if (spec_block_parallel) {
                    // Parallel block-diffusion drafters (DFlash/DFlash2) cost 1 pass regardless of width;
                    // keep width high unless acceptance severely drops.
                    if (accept_ewma >= 0.50f) {
                        cur_draft_span = std::min(draft_span_max, cur_draft_span + 2);
                    } else if (accept_ewma < 0.25f) {
                        cur_draft_span = std::max(draft_span_min, cur_draft_span - 2);
                    }
                } else {
                    if (accept_ewma >= 0.70f) {
                        cur_draft_span = std::min(draft_span_max, cur_draft_span + 2);
                    } else if (accept_ewma >= 0.55f) {
                        cur_draft_span = std::min(draft_span_max, cur_draft_span + 1);
                    } else if (accept_ewma < 0.15f) {
                        cur_draft_span = draft_span_min;
                        adl_cooldown = 2;
                    } else if (accept_ewma < 0.35f) {
                        cur_draft_span = std::max(draft_span_min, cur_draft_span - 1);
                    }
                }
            }
        }

        // Feed newly agreed prefix into ContextTrie(12) + NgramPool (and opt-in speculator)
        int agreed_toks = 0;
        {
            const int span_lim = M_active * b;
            while (agreed_toks < span_lim && slot_agreed[agreed_toks]) {
                agreed_toks++;
            }
            if ((guesser_ || use_speculator) && agreed_toks > ngram_indexed_upto) {
                std::vector<int32_t> chunk;
                chunk.reserve(static_cast<size_t>(agreed_toks - ngram_indexed_upto));
                for (int p = ngram_indexed_upto; p < agreed_toks && p < L_padded; ++p) {
                    if (canvas[p].tok[0] >= 0) chunk.push_back(canvas[p].tok[0]);
                }
                if (!chunk.empty()) {
                    if (guesser_) guesser_->update_ngram(chunk);
                    if (use_speculator) speculator_->observe(chunk);
                }
                ngram_indexed_upto = agreed_toks;
            }
        }
        if (earliest_dirty_pos < INT32_MAX) {
            if (earliest_dirty_pos < feature_synced_upto) {
                feature_synced_upto = earliest_dirty_pos;
            }
            // Re-seed any unvisited downstream slots using the newly updated prefix!
            seed_virgin_range(earliest_dirty_pos + 1, M_active * b);
            // Rate-limited frontier re-seeding after prefix flip when virgin downstream slots are exposed
            if ((use_speculator || use_mtp) &&
                (iter - last_reseed_iter) >= 2 &&
                earliest_dirty_pos + 1 < M_active * b &&
                canvas[earliest_dirty_pos + 1].visits == 0) {
                seed_speculative_frontier(earliest_dirty_pos + 1);
                last_reseed_iter = iter;
            }
        }

        // Lazy DeltaLog checkpoint invalidation downstream of earliest flipped position
        if (deltalog_ok && earliest_dirty_pos < INT32_MAX) {
            backend_.deltalog_invalidate_from(std::max(0, earliest_dirty_pos - dl_base_pos));
        }

        // 3e. Dynamic Soft EOG Horizon Management (100% Overwritable!)
        int confirmed_eog_blk = -1;
        const int cur_dl_M_lim = (deltalog_ok && dl_max_tokens > 2 * b)
            ? std::min(M, (dl_base_pos + dl_max_tokens - b) / b)
            : M;
        if (params.canvas_eog_trim) {
            for (int m = 0; m < M_active; ++m) {
                if (blocks[m].has_eog && blocks[m].visits >= 1 && blocks[m].fp_resid <= 0.05f) {
                    confirmed_eog_blk = m;
                    break;
                }
            }
        }
        if (confirmed_eog_blk >= 0) {
            // Trim active horizon right at the EOG block (still 100% mutable/overwritable!)
            M_active = std::min(cur_dl_M_lim, std::max(k_req, confirmed_eog_blk + 1));
        } else if ((params.canvas_eog_trim || cur_dl_M_lim < M) && M_active < cur_dl_M_lim) {
            // Expand active span smoothly once prefix up to M_active - k_req is settled
            int unsettled_prefix = 0;
            const int check_end = std::max(std::max(1, min_mutable_block), M_active - k_req);
            for (int m = min_mutable_block; m < check_end; ++m) {
                if (blocks[m].visits == 0 || blocks[m].fp_resid > 0.05f || blocks[m].staleness > 0.15f) {
                    unsettled_prefix++;
                }
            }
            if (unsettled_prefix == 0) {
                const int old_active = M_active;
                M_active = std::min(cur_dl_M_lim, M_active + std::max(k_req * 2, 2));
                seed_virgin_range(old_active * b, M_active * b);
                if (use_speculator || use_mtp) {
                    seed_speculative_frontier(old_active * b);
                }
                for (int m = old_active; m < M_active; ++m) recompute_block_stats(m);
            }
        }

        // Track rolling flip rate
        const float flip_rate = static_cast<float>(pass_flips) / static_cast<float>(std::max(1, W_sparse));
        const size_t flip_win = static_cast<size_t>(std::max(4, M_active / 4));
        recent_flip_rates.push_back(flip_rate);
        while (recent_flip_rates.size() > flip_win) recent_flip_rates.pop_front();
        float rolling_flip = 0.0f;
        for (float f : recent_flip_rates) rolling_flip += f;
        rolling_flip /= static_cast<float>(std::max<size_t>(1, recent_flip_rates.size()));

        // 3f. Global Approximate Fast-Exit Equilibrium Check across [0, check_blocks)
        // Measures true fixed-point convergence (fp_resid + staleness + flip stability) WITHOUT token locking!
        const int check_blocks = (confirmed_eog_blk >= 0) ? (confirmed_eog_blk + 1) : M_active;
        bool all_visited = true;
        float sum_fp_resid = 0.0f;
        float max_fp_resid = 0.0f;
        float max_stale = 0.0f;
        bool has_confirmed_eog = (confirmed_eog_blk >= 0);

        for (int m = 0; m < check_blocks; ++m) {
            if (blocks[m].visits == 0) all_visited = false;
            sum_fp_resid += blocks[m].fp_resid;
            max_fp_resid = std::max(max_fp_resid, blocks[m].fp_resid);
            max_stale = std::max(max_stale, blocks[m].staleness);
            if (blocks[m].has_eog && blocks[m].visits >= 1 && blocks[m].fp_resid <= 0.05f) {
                has_confirmed_eog = true;
            }
        }
        const float mean_fp_resid = sum_fp_resid / static_cast<float>(std::max(1, check_blocks));

        const bool span_complete = (!params.canvas_eog_trim) || (M_active == M) || has_confirmed_eog;
        const bool equilibrium = all_visited && span_complete &&
                                 (mean_fp_resid <= params.eq_err_thresh) &&
                                 (max_fp_resid <= 0.25f) &&
                                 (max_stale <= 0.15f) &&
                                 (pass_flips == 0 || rolling_flip <= 0.02f || has_confirmed_eog);

        // Emit live progress event (whole canvas, non-final)
        if (callback && !equilibrium) {
            const double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            StepEvent ev;
            ev.step = iter;
            ev.active_len = std::min(n_predict, M_active * b);
            ev.committed_upto = 0; // Zero premature locking!
            ev.updated_blocks = sel_blocks;
            ev.mean_free_energy = mean_F;
            ev.diffs = std::move(step_diffs);
            ev.canvas.resize(static_cast<size_t>(ev.active_len));
            for (int p = 0; p < ev.active_len; ++p) ev.canvas[p] = canvas[p].tok[0];
            ev.done = false;
            ev.tok_per_iter = static_cast<double>(ev.active_len) / static_cast<double>(total_passes);
            ev.tok_per_s = el_ms > 0.0 ? (ev.active_len * 1000.0 / el_ms) : 0.0;
            if (!callback(ev)) {
                stop_reason = StopReason::CANCELLED;
                break;
            }
        }

        if (equilibrium) {
            stop_reason = has_confirmed_eog ? StopReason::EOG : StopReason::MAX_TOKENS;
            break;
        }
    }

    // 4. Finalize Converged Canvas (trim at earliest EOG or stop string or n_predict)
    int final_limit = std::min(n_predict, M_active * b);
    if (stop_reason == StopReason::MAX_TOKENS) {
        while (final_limit > 1 && canvas[final_limit - 1].visits == 0) {
            final_limit--;
        }
    }
    result.tokens.reserve(static_cast<size_t>(final_limit));
    for (int p = 0; p < final_limit; ++p) {
        const int32_t tok = (canvas[p].tok[0] >= 0) ? canvas[p].tok[0] : fallback_tok;
        result.tokens.push_back(tok);
        if (tokenizer_.is_eog(tok)) {
            stop_reason = StopReason::EOG;
            break;
        }
        result.text += tokenizer_.piece(tok);
        if (!params.stop_strings.empty() && check_stop_strings(result.text, params.stop_strings)) {
            stop_reason = StopReason::STOP_STRING;
            break;
        }
    }

    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    if (profile_pass && total_passes > 0) {
        const double inv_p = 1.0 / static_cast<double>(total_passes);
        const double sum_p = prof_kv_ms + prof_dl_ms + prof_fwd_ms + prof_red_ms;
        prof_cpu_ms = std::max(0.0, total_ms - sum_p);
        std::cerr << "[profile_pass] passes=" << total_passes
                  << " total=" << (total_ms * inv_p) << "ms/pass"
                  << " | kv=" << (prof_kv_ms * inv_p)
                  << " dl=" << (prof_dl_ms * inv_p)
                  << " fwd=" << (prof_fwd_ms * inv_p)
                  << " red=" << (prof_red_ms * inv_p)
                  << " other=" << (prof_cpu_ms * inv_p) << " ms/pass\n";
    }
    result.iterations = total_passes;
    result.total_diffusion_passes = total_passes;
    result.cumulative_active_work = cumulative_active_work;
    result.total_blocks = total_block_evals;
    result.avg_active_tokens_per_pass = total_passes > 0 ? static_cast<double>(cumulative_active_work) / total_passes : 0.0;
    result.avg_passes_per_block = M_active > 0 ? static_cast<double>(total_block_evals) / static_cast<double>(M_active) : 0.0;
    result.tok_per_iter = total_passes > 0 ? static_cast<double>(result.tokens.size()) / static_cast<double>(total_passes) : 0.0;
    result.total_time_ms = total_ms;
    result.tok_per_s = total_ms > 0.0 ? (static_cast<double>(result.tokens.size()) * 1000.0 / total_ms) : 0.0;
    result.stop_reason = stop_reason;
    result.spec_drafted_tokens  = total_spec_drafted;
    result.spec_accepted_tokens = total_spec_accepted;
    result.spec_accept_rate     = total_spec_drafted > 0
        ? static_cast<double>(total_spec_accepted) / static_cast<double>(total_spec_drafted)
        : 0.0;
    result.spec_avg_draft_len   = total_spec_calls > 0
        ? static_cast<double>(total_spec_drafted) / static_cast<double>(total_spec_calls)
        : 0.0;

    if (callback) {
        StepEvent ev;
        ev.step = total_passes;
        ev.committed_upto = static_cast<int>(result.tokens.size());
        ev.committed_new = result.tokens;
        ev.canvas = result.tokens;
        ev.active_len = static_cast<int>(result.tokens.size());
        ev.mean_free_energy = 0.0f;
        ev.done = true;
        ev.reason = stop_reason;
        ev.tok_per_s = result.tok_per_s;
        ev.tok_per_iter = result.tok_per_iter;
        callback(ev);
    }

    return result;
}

} // namespace diffusion

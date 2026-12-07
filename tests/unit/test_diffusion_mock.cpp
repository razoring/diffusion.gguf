#include "diffusion/backend.h"
#include "diffusion/engine.h"
#include "diffusion/sampler.h"
#include "diffusion/tokenizer.h"
#include "scheduler_diffusion.h"
#include "spec/diffusion_speculator.h"
#include <algorithm>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
#include <vector>

using namespace diffusion;

class MockTokenizer : public ITokenizer {
public:
    std::vector<int32_t> tokenize(std::string_view, bool, bool) const override {
        return {1}; // BOS
    }
    std::string piece(int32_t tok) const override {
        return "t" + std::to_string(tok) + " ";
    }
    bool is_eog(int32_t tok) const override {
        return tok == 999;
    }
    int32_t pad_or_fallback() const override { return 0; }
    int32_t bos() const override { return 1; }
    int32_t eos() const override { return 999; }
};

class MockSampler : public ISamplerChain {
public:
    MockSampler() = default;

    std::unique_ptr<ISamplerChain> clone() const override {
        auto copy = std::make_unique<MockSampler>();
        copy->history_ = history_;
        return copy;
    }

    void accept(int32_t tok) override {
        history_.push_back(tok);
    }

    bool can_accept(int32_t) const override {
        return true;
    }

    int32_t sample(const float* logits, int, float* out_prob) override {
        int best_idx = 0;
        float best_val = logits[0];
        for (int i = 1; i < 1000; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_idx = i;
            }
        }
        if (out_prob) *out_prob = 1.0f;
        return best_idx;
    }

private:
    std::vector<int32_t> history_;
};

class MockBackend : public IModelBackend {
public:
    std::vector<int32_t> target = {1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 999};
    bool flip_early_on_revisit = false;
    int eval_calls = 0;

    int n_vocab() const override { return 1000; }
    int n_ctx() const override { return 2048; }
    bool supports_kv_truncate() const override { return true; }

    LogitsView eval(const int32_t* toks, int n, int pos0, bool want_all, int32_t seq_id = 0) override {
        (void)toks;
        (void)seq_id;
        int n_rows = want_all ? n : 1;
        buf_.assign(static_cast<size_t>(n_rows) * 1000, -100.0f);

        for (int r = 0; r < n_rows; ++r) {
            int token_pos = want_all ? (pos0 + r) : (pos0 + n - 1);
            int next_target_pos = token_pos + 1;
            int32_t correct_tok = (next_target_pos < static_cast<int>(target.size())) ? target[next_target_pos] : 999;
            buf_[static_cast<size_t>(r) * 1000 + correct_tok] = 100.0f;
        }
        return LogitsView{buf_.data(), 1000, n_rows};
    }

    LogitsView eval_custom_pos(const int32_t* toks, int n, const int32_t* custom_pos, bool want_all = true, int32_t seq_id = 0) override {
        (void)toks;
        (void)seq_id;
        eval_calls++;
        int n_rows = want_all ? n : 1;
        buf_.assign(static_cast<size_t>(n_rows) * 1000, -100.0f);
        for (int r = 0; r < n_rows; ++r) {
            int token_pos = custom_pos ? custom_pos[r] : r;
            int next_target_pos = token_pos + 1;
            int32_t correct_tok = (next_target_pos < static_cast<int>(target.size())) ? target[next_target_pos] : 999;

            // Lock-free overwrite test: on call 1, pos 1 predicts 20 with moderate uncertainty;
            // on call >= 2, posterior shifts to 22 (must overwrite token 20 -> 22, proving zero locking!)
            if (flip_early_on_revisit && next_target_pos == 2) {
                if (eval_calls == 1) {
                    buf_[static_cast<size_t>(r) * 1000 + 20] = 2.0f;
                    buf_[static_cast<size_t>(r) * 1000 + 22] = 1.2f;
                    continue;
                } else {
                    correct_tok = 22;
                }
            }
            buf_[static_cast<size_t>(r) * 1000 + correct_tok] = 100.0f;
        }
        return LogitsView{buf_.data(), 1000, n_rows};
    }

    void kv_truncate(int pos, int32_t seq_id = 0) override {
        (void)seq_id;
        last_truncate_pos = pos;
    }

    void kv_clear(int32_t seq_id = -1) override {
        (void)seq_id;
        last_truncate_pos = 0;
    }

    int last_truncate_pos = -1;

private:
    std::vector<float> buf_;
};

int main() {
    MockTokenizer tokenizer;
    MockSampler sampler;
    MockBackend backend;

    std::cout << "[test_diffusion_mock] Starting unit tests for Lock-Free Async Sparse SchedulerDiffusion...\n";

    // Test 1: Explicit --debug-ar-oracle reference baseline
    {
        SchedulerDiffusion scheduler(backend, tokenizer, sampler, 1);
        GenParams params;
        params.n_predict = 10;
        params.debug_ar_oracle = true;
        std::vector<int32_t> prompt = {1};

        GenResult res = scheduler.run(prompt, params);
        std::cout << "[Test 1: Debug AR Oracle] Generated " << res.tokens.size() << " tokens. Stop reason: " << (int)res.stop_reason << "\n";
        assert(!res.tokens.empty());
        assert(res.tokens.front() == 10);
        assert(res.tokens.back() == 999);
        assert(res.stop_reason == StopReason::EOG);
        assert(res.cumulative_active_work == static_cast<int>(res.tokens.size()));
        std::cout << "  Passed!\n";
    }

    // Test 2: Lock-Free Whole-Output Asynchronous Sparse Random-Block Diffusion
    {
        MockSampler sampler2;
        SchedulerDiffusion scheduler(backend, tokenizer, sampler2, 4);
        GenParams params;
        params.n_predict = 10;
        params.block_size = 4;
        params.sparse_blocks = 2;
        std::vector<int32_t> prompt = {1};

        GenResult res = scheduler.run(prompt, params);
        std::cout << "[Test 2: Lock-Free Async Sparse] Generated " << res.tokens.size()
                  << " tokens in " << res.iterations << " passes (" << res.tok_per_iter << " tok/it).\n";
        assert(res.tokens.size() == 10);
        assert(res.tokens[0] == 10);
        assert(res.tokens[1] == 20);
        assert(res.tokens[8] == 90);
        assert(res.tokens[9] == 999);
        assert(res.stop_reason == StopReason::EOG);
        assert(res.cumulative_active_work > 0);
        assert(res.total_blocks > 0);
        assert(res.total_diffusion_passes > 0);
        std::cout << "  Passed!\n";
    }

    // Test 3: Lock-Free Overwrite Invariant (earlier canvas token MUST remain overwritable!)
    {
        MockBackend overwrite_backend;
        overwrite_backend.flip_early_on_revisit = true;
        MockSampler sampler3;
        SchedulerDiffusion scheduler(overwrite_backend, tokenizer, sampler3, 4);
        GenParams params;
        params.n_predict = 10;
        params.block_size = 4;
        params.sparse_blocks = 2;
        std::vector<int32_t> prompt = {1};

        GenResult res = scheduler.run(prompt, params);
        std::cout << "[Test 3: Lock-Free Overwrite] tok[1]=" << res.tokens[1] << " (expected 22 after revisit)\n";
        assert(res.tokens.size() == 10);
        assert(res.tokens[0] == 10);
        assert(res.tokens[1] == 22); // Proves block 0 was NOT locked and WAS overwritten!
        assert(res.tokens[9] == 999);
        std::cout << "  Passed!\n";
    }

    // Test 4: Opt-in Speculative Seeding vs Baseline (draft reduces passes; wrong draft is cleanly overwritten!)
    {
        struct MockSpeculator : public IDiffusionSpeculator {
            bool inaccurate = false;
            int propose_calls = 0;
            void observe(const std::vector<int32_t>&) override {}
            int propose(const std::vector<int32_t>& prefix, int n_max,
                        std::vector<int32_t>& out_tokens, std::vector<float>& out_probs) override {
                propose_calls++;
                out_tokens.clear();
                out_probs.clear();
                if (prefix.empty()) return 0;
                int32_t cur = prefix.back();
                for (int i = 0; i < n_max; ++i) {
                    int32_t nxt = inaccurate ? 5 : ((cur == 1) ? 10 : (cur == 90 ? 999 : (cur + 10)));
                    out_tokens.push_back(nxt);
                    out_probs.push_back(0.95f);
                    cur = nxt;
                    if (nxt == 999) break;
                }
                return static_cast<int>(out_tokens.size());
            }
        };

        MockSampler sampler4;
        SchedulerDiffusion sched_base(backend, tokenizer, sampler4, 4);
        GenParams p_base;
        p_base.n_predict = 10;
        p_base.block_size = 4;
        p_base.sparse_blocks = 1;
        GenResult r_base = sched_base.run({1}, p_base);

        MockSpeculator good_spec;
        SchedulerDiffusion sched_spec(backend, tokenizer, sampler4, 4, nullptr, &good_spec);
        GenParams p_spec = p_base;
        p_spec.speculative.draft_model_path = "mock_draft.gguf";
        p_spec.speculative.draft_max = 8;
        GenResult r_spec = sched_spec.run({1}, p_spec);
        assert(good_spec.propose_calls > 0);
        assert(r_spec.tokens == r_base.tokens);
        assert(r_spec.iterations <= r_base.iterations);

        // Wrong draft gets cleanly overwritten without token locking
        MockSpeculator bad_spec;
        bad_spec.inaccurate = true;
        SchedulerDiffusion sched_bad(backend, tokenizer, sampler4, 4, nullptr, &bad_spec);
        GenResult r_bad = sched_bad.run({1}, p_spec);
        assert(r_bad.tokens == r_base.tokens);
        std::cout << "[Test 4: Opt-In Speculative Diffusion] base_iters=" << r_base.iterations
                  << " spec_iters=" << r_spec.iterations << " Passed!\n";
    }

    // Test 5: Sliding-Anchor DeltaLog for Hybrid/Recurrent Models exceeding dl_max_tokens
    {
        class MockHybridBackend : public MockBackend {
        public:
            int32_t capped_dl_max = 64;
            int32_t tracked_anchor = 0;
            int advance_calls = 0;
            std::vector<int32_t> last_rel_starts;
            int last_block_len = 0;

            bool is_recurrent_or_hybrid() const override { return true; }
            bool deltalog_configure(int32_t, int32_t) override {
                tracked_anchor = 0;
                return true;
            }
            int32_t deltalog_max_tokens() const override { return capped_dl_max; }
            void deltalog_prepare_blocks(const int32_t* block_starts, int32_t n_blocks, int32_t block_len) override {
                last_rel_starts.assign(block_starts, block_starts + n_blocks);
                last_block_len = block_len;
                for (int j = 0; j < n_blocks; ++j) {
                    assert(block_starts[j] >= 0);
                    assert(block_starts[j] + block_len <= capped_dl_max);
                }
            }
            bool deltalog_advance_anchor(int32_t advance_tokens) override {
                assert(advance_tokens > 0 && advance_tokens < capped_dl_max);
                tracked_anchor += advance_tokens;
                advance_calls++;
                return true;
            }
            LogitsView eval_custom_pos(const int32_t* toks, int n, const int32_t* custom_pos, bool want_all = true, int32_t seq_id = 0) override {
                if (!last_rel_starts.empty() && custom_pos && last_block_len > 0) {
                    // Verify pos[0] (prompt_len=1 + p0) matches tracked_anchor + rel_block_starts[0]
                    assert(custom_pos[0] - 1 == tracked_anchor + last_rel_starts[0]);
                }
                return MockBackend::eval_custom_pos(toks, n, custom_pos, want_all, seq_id);
            }
        };

        MockHybridBackend hybrid_backend;
        hybrid_backend.target.clear();
        hybrid_backend.target.push_back(1); // BOS prompt
        for (int i = 0; i < 199; ++i) {
            hybrid_backend.target.push_back(10 + (i % 500));
        }
        hybrid_backend.target.push_back(999); // EOG at token 200

        MockSampler sampler5;
        SchedulerDiffusion sched_hybrid(hybrid_backend, tokenizer, sampler5, 4);
        GenParams p_hyb;
        p_hyb.n_predict = 220;
        p_hyb.block_size = 4;
        p_hyb.sparse_blocks = 1;
        GenResult r_hyb = sched_hybrid.run({1}, p_hyb);

        assert(hybrid_backend.advance_calls >= 3);
        assert(r_hyb.tokens.size() == 200);
        assert(r_hyb.stop_reason == StopReason::EOG);
        for (int i = 0; i < 199; ++i) {
            assert(r_hyb.tokens[i] == 10 + (i % 500));
        }
        assert(r_hyb.tokens[199] == 999);
        std::cout << "[Test 5: Sliding-Anchor DeltaLog] Generated " << r_hyb.tokens.size()
                  << " tokens with dl_max=64, anchor_advances=" << hybrid_backend.advance_calls
                  << " final_anchor=" << hybrid_backend.tracked_anchor << " Passed!\n";
    }

    // Test 6: DFlash2 / DiffuSpec Causal-Consistency Path Search (CPS) over Top-4 Lattice
    {
        std::vector<DraftSlotCandidate> lat(2);
        // Slot 0: tok 10 (p=0.52) vs tok 11 (p=0.45)
        lat[0].tok[0] = 10; lat[0].prob[0] = 0.52f;
        lat[0].tok[1] = 11; lat[0].prob[1] = 0.45f;
        // Slot 1: stutter tok 10 (p=0.40) vs coherent continuation tok 20 (p=0.39)
        lat[1].tok[0] = 10; lat[1].prob[0] = 0.40f;
        lat[1].tok[1] = 20; lat[1].prob[1] = 0.39f;

        auto strong_pair = [](int pos, int32_t a, int32_t b) -> float {
            if (pos == 1 && a == 10 && b == 20) return 0.50f; // Strong coherent transition 10 -> 20
            return 0.0f;
        };
        DiffusionSpeculator::select_coherent_candidate_path(1, lat, strong_pair);
        assert(lat[0].tok[0] == 10);
        assert(lat[1].tok[0] == 20); // CPS resolved stutter 10->10 into coherent 10->20!
        assert(lat[1].tok[1] == 10); // Runner-up preserved for Soft-Thinking Top-4 superposition!
        std::cout << "[Test 6: DFlash2/DiffuSpec CPS] Passed!\n";
    }

    // Test 7: Opt-In Parallel Block-Diffusion Lattice, ADL Feedback, DMTP First-Token Anchor & Default-Off Telemetry
    {
        // 7a. Baseline run with spec/MTP OFF produces zero spec telemetry
        MockSampler s_off;
        SchedulerDiffusion sched_off(backend, tokenizer, s_off, 4);
        GenParams p_off;
        p_off.n_predict = 10;
        p_off.block_size = 4;
        p_off.sparse_blocks = 1;
        GenResult r_off = sched_off.run({1}, p_off);
        assert(r_off.spec_drafted_tokens == 0);
        assert(r_off.spec_accepted_tokens == 0);

        // 7b. Mock parallel DFlash-style speculator returning Top-4 lattices + verifying feedback
        struct MockDFlashSpec : public IDiffusionSpeculator {
            int feedback_calls = 0;
            int total_fb_accepted = 0;
            bool force_wrong_first = false;
            void observe(const std::vector<int32_t>&) override {}
            bool is_block_parallel() const override { return true; }
            int propose(const std::vector<int32_t>&, int, std::vector<int32_t>&, std::vector<float>&) override { return 0; }
            int propose_lattice(const std::vector<int32_t>& prefix, int n_max,
                                std::vector<DraftSlotCandidate>& out, int32_t) override {
                out.clear();
                if (prefix.empty()) return 0;
                int32_t cur = prefix.back();
                for (int i = 0; i < n_max; ++i) {
                    int32_t nxt = (cur == 1) ? 10 : (cur == 90 ? 999 : (cur + 10));
                    DraftSlotCandidate c;
                    c.tok[0]  = (force_wrong_first && i == 0) ? 777 : nxt;
                    c.tok[1]  = (force_wrong_first && i == 0) ? nxt : 5;
                    c.prob[0] = 0.85f;
                    c.prob[1] = 0.10f;
                    c.entropy = 0.12f;
                    c.margin  = 0.75f;
                    out.push_back(c);
                    cur = nxt;
                    if (nxt == 999) break;
                }
                return static_cast<int>(out.size());
            }
            void on_feedback(int /*drafted*/, int accepted, int32_t) override {
                feedback_calls++;
                total_fb_accepted += accepted;
            }
        };

        MockDFlashSpec dflash_spec;
        MockSampler s_df;
        SchedulerDiffusion sched_df(backend, tokenizer, s_df, 4, nullptr, &dflash_spec);
        GenParams p_df = p_off;
        p_df.speculative.draft_model_path = "mock_dflash2.gguf";
        p_df.speculative.spec_type = "draft-dflash";
        p_df.speculative.draft_max = 8;
        GenResult r_df = sched_df.run({1}, p_df);
        assert(r_df.tokens == r_off.tokens);
        assert(r_df.spec_drafted_tokens > 0);
        assert(r_df.spec_accepted_tokens > 0);
        assert(dflash_spec.feedback_calls > 0);
        assert(dflash_spec.total_fb_accepted > 0);

        // 7c. DMTP Hybrid: MTP backend anchors slot 0 even when external draft proposes wrong token 777
        class MockMtpBackend : public MockBackend {
        public:
            int sync_calls = 0;
            int mtp_lattice_calls = 0;
            bool has_mtp() const override { return true; }
            int nextn_layers() const override { return 1; }
            bool mtp_sync_prefix(const int32_t*, const int32_t*, int n_tokens, int32_t) override {
                if (n_tokens > 0) sync_calls++;
                return true;
            }
            bool predict_nextn_lattice(int32_t last_tok, int32_t, int k_steps, float, float,
                                       std::vector<DraftSlotCandidate>& out, int32_t) override {
                mtp_lattice_calls++;
                out.clear();
                int32_t cur = last_tok;
                for (int i = 0; i < k_steps; ++i) {
                    int32_t nxt = (cur == 1) ? 10 : (cur == 90 ? 999 : (cur + 10));
                    DraftSlotCandidate c;
                    c.tok[0] = nxt; c.prob[0] = 0.92f;
                    c.tok[1] = 5;   c.prob[1] = 0.04f;
                    c.entropy = 0.08f;
                    c.margin = 0.88f; // High Prophet margin triggers DMTP slot-0 anchor!
                    out.push_back(c);
                    cur = nxt;
                    if (nxt == 999) break;
                }
                return !out.empty();
            }
        };

        MockMtpBackend mtp_backend;
        MockDFlashSpec wrong0_spec;
        wrong0_spec.force_wrong_first = true;
        MockSampler s_dmtp;
        SchedulerDiffusion sched_dmtp(mtp_backend, tokenizer, s_dmtp, 4, nullptr, &wrong0_spec);
        GenParams p_dmtp = p_df;
        p_dmtp.enable_mtp = true;
        p_dmtp.nextn = 1;
        GenResult r_dmtp = sched_dmtp.run({1}, p_dmtp);
        assert(mtp_backend.sync_calls > 0);
        assert(mtp_backend.mtp_lattice_calls > 0);
        assert(r_dmtp.tokens == r_off.tokens);
        assert(r_dmtp.spec_accepted_tokens > 0);
        std::cout << "[Test 7: DFlash Lattice + ADL + DMTP Anchor] drafted=" << r_df.spec_drafted_tokens
                  << " accepted=" << r_df.spec_accepted_tokens
                  << " mtp_sync=" << mtp_backend.sync_calls << " Passed!\n";

        // 7d. 1-Pass Fused MTP Sync+Draft Parity + Wide SpecDec + Top-2 Tree Builder & Greedy Walk + SpecVerify CPU
        {
            // Verify pure MTP mode via 1-pass verify loop (strictly matches No-MTP baseline tokens!)
            MockMtpBackend pure_mtp_be;
            MockSampler s_mtp;
            SchedulerDiffusion sched_mtp(pure_mtp_be, tokenizer, s_mtp, 4);
            GenParams p_mtp = p_off;
            p_mtp.enable_mtp = true;
            p_mtp.nextn = 4;
            GenResult r_mtp = sched_mtp.run({1}, p_mtp);
            assert(r_mtp.tokens == r_off.tokens);
            assert(r_mtp.spec_accepted_tokens > 0);
            assert(r_mtp.tok_per_iter > 2.0); // Multi-token acceptance per target verify pass!

            // Verify compact Top-2 tree builder & greedy tree walk recovery on wrong tok[0] / right tok[1]
            std::vector<DraftSlotCandidate> tree_lat(4);
            for (int i = 0; i < 4; ++i) {
                tree_lat[i].tok[0] = (i == 1) ? 777 : (10 * (i + 1));
                tree_lat[i].tok[1] = (i == 1) ? 20 : 5;
                tree_lat[i].prob[0] = (i == 1) ? 0.52f : 0.90f;
                tree_lat[i].prob[1] = (i == 1) ? 0.40f : 0.05f;
                tree_lat[i].margin  = tree_lat[i].prob[0] - tree_lat[i].prob[1];
            }
            SpecTreeBatch tb{};
            DiffusionSpeculator::build_compact_tree(1, 10, tree_lat, 16, 8, tb);
            assert(tb.n_branches >= 2);
            assert(tb.n_nodes >= 6 && tb.n_nodes <= 16);

            // Simulate target argmax matching root->10->20 (fork branch!)->30, then bonus 40
            int32_t row_argmax[SpecTreeBatch::MAX_NODES] = {};
            for (int u = 0; u < tb.n_nodes; ++u) {
                if (tb.tokens[u] == 1)       row_argmax[u] = 10;
                else if (tb.tokens[u] == 10) row_argmax[u] = 20;
                else if (tb.tokens[u] == 20) row_argmax[u] = 30;
                else if (tb.tokens[u] == 30) row_argmax[u] = 40;
                else                         row_argmax[u] = 99;
            }
            int32_t acc_nodes[SpecTreeBatch::MAX_NODES] = {};
            int32_t bonus = -1;
            const int32_t n_path = kernels::spec_verify_walk_tree_greedy(
                tb.tokens, tb.parent_idx, row_argmax, tb.n_nodes, acc_nodes, &bonus);
            assert(n_path == 4); // anchor(1) + 10 + 20(fork!) + 30(continuation!)
            assert(bonus == 40);

            // Verify Tier-0 Suffix Automaton standalone (--spec-type suffix)
            SpeculativeConfig sfx_cfg;
            sfx_cfg.spec_type = "suffix";
            sfx_cfg.draft_max = 16;
            sfx_cfg.suffix_automaton = true;
            BackendConfig dummy_bcfg;
            DiffusionSpeculator sfx_spec(sfx_cfg, dummy_bcfg, nullptr);
            assert(sfx_spec.is_ready());
            sfx_spec.observe({ 10, 20, 30, 40, 50, 60, 70, 80, 90 });
            std::vector<DraftSlotCandidate> sfx_lat;
            const int n_sfx = sfx_spec.propose_lattice({ 5, 6, 10, 20, 30, 40 }, 8, sfx_lat, 0);
            assert(n_sfx == 5);
            assert(sfx_lat[0].tok[0] == 50 && sfx_lat[4].tok[0] == 90);
            std::cout << "[Test 7d: 1-Pass Fused MTP + Top-2 Tree Walk + Tier-0 Suffix] mtp_tok/iter="
                      << r_mtp.tok_per_iter << " tree_path=" << n_path << " sfx=" << n_sfx << " Passed!\n";
        }
    }

    std::cout << "[test_diffusion_mock] ALL TESTS PASSED!\n";
    return 0;
}

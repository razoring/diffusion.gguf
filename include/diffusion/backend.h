#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace diffusion {

struct BackendLogitsShard {
    const float* device_ptr = nullptr;
    int32_t device_id = -1;
    void* cuda_stream = nullptr;
    int32_t vocab_offset = 0;
    int32_t vocab_count = 0;
};

struct LogitsView {
    const float* data = nullptr;
    int n_vocab = 0;
    int n_rows = 0;

    const float* row(int i) const {
        return (data && i >= 0 && i < n_rows) ? (data + static_cast<size_t>(i) * n_vocab) : nullptr;
    }
};

struct DraftSlotCandidate {
    int32_t tok[4]  = {-1, -1, -1, -1};
    float   prob[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float   entropy = 1.0f;
    float   margin  = 0.0f; // Prophet top-2 confidence margin (prob[0] - prob[1])
};

// Compact Top-2 speculative tree batch (W <= 32 nodes, B <= 8 branches) for 1-pass target verification.
// Node 0 is always the anchor token at base_pos with parent_idx[0] == -1.
struct SpecTreeBatch {
    static constexpr int MAX_NODES    = 32;
    static constexpr int MAX_BRANCHES = 8;

    int32_t n_nodes    = 0;
    int32_t n_branches = 1;
    int32_t tokens[MAX_NODES]      = {};
    int32_t pos[MAX_NODES]         = {};
    int32_t parent_idx[MAX_NODES]  = {};
    int32_t depth[MAX_NODES]       = {}; // 0 for anchor, >=1 for drafts
    int32_t n_seq_ids[MAX_NODES]   = {};
    int32_t seq_ids[MAX_NODES][MAX_BRANCHES] = {};
    int32_t primary_branch[MAX_NODES] = {}; // canonical branch id owning this node
};

class IDiffusionSpeculator {
public:
    virtual ~IDiffusionSpeculator() = default;
    virtual void observe(const std::vector<int32_t>& tokens) = 0;
    virtual int propose(
        const std::vector<int32_t>& prefix,
        int n_max,
        std::vector<int32_t>& out_tokens,
        std::vector<float>& out_probs
    ) = 0;

    // Full Top-4 candidate lattice proposal (supports Soft-Thinking superposition + CPS + Prophet margin)
    virtual int propose_lattice(
        const std::vector<int32_t>& prefix,
        int n_max,
        std::vector<DraftSlotCandidate>& out_lattice,
        int32_t seq_id = 0
    ) {
        (void)seq_id;
        out_lattice.clear();
        std::vector<int32_t> toks;
        std::vector<float> probs;
        int n = propose(prefix, n_max, toks, probs);
        out_lattice.reserve(static_cast<size_t>(std::max(0, n)));
        for (int i = 0; i < n && i < static_cast<int>(toks.size()); ++i) {
            DraftSlotCandidate c;
            c.tok[0] = toks[i];
            c.prob[0] = (i < static_cast<int>(probs.size())) ? probs[i] : 0.75f;
            c.margin = c.prob[0];
            c.entropy = 1.0f - c.prob[0];
            out_lattice.push_back(c);
        }
        return static_cast<int>(out_lattice.size());
    }

    // Target evaluation hook for feature-conditioned drafters (DFlash/DFlash2/EAGLE3)
    virtual void on_target_eval(
        const int32_t* toks,
        const int32_t* pos,
        int n_tokens,
        int32_t seq_id = 0,
        const int32_t* src_rows = nullptr
    ) {
        (void)toks; (void)pos; (void)n_tokens; (void)seq_id; (void)src_rows;
    }

    // Online verification feedback for acceptance-aware adaptation (DiffuSpec ADL)
    virtual void on_feedback(int drafted, int accepted, int32_t seq_id = 0) {
        (void)drafted; (void)accepted; (void)seq_id;
    }

    // True for parallel block-diffusion drafters (DFlash/DFlash2) where drafting n_max costs 1 pass
    virtual bool is_block_parallel() const { return false; }

    // True if the drafter requires per-layer target features extracted during prefill/agreed passes
    virtual bool needs_target_features() const { return false; }
};

class IModelBackend {
public:
    virtual ~IModelBackend() = default;

    virtual int  n_vocab() const = 0;
    virtual int  n_ctx() const = 0;
    virtual int  n_batch() const { return n_ctx(); }
    virtual bool supports_kv_truncate() const = 0;
    virtual bool is_recurrent_or_hybrid() const { return false; }

    // Evaluates tokens at absolute positions [pos0, pos0 + n).
    // want_all=true -> returns logits for all n rows; want_all=false -> last row only.
    virtual LogitsView eval(const int32_t* toks, int n, int pos0, bool want_all, int32_t seq_id = 0) = 0;

    // Evaluates tokens at absolute positions [pos0, pos0 + n) with active query mask.
    // active_mask[i] != 0 indicates position i requires output logits.
    virtual LogitsView eval_active(const int32_t* toks, int n, int pos0, const uint8_t* active_mask, int32_t seq_id = 0) {
        (void)active_mask;
        return eval(toks, n, pos0, true, seq_id);
    }

    // Evaluates tokens with custom position mapping (e.g. for annealed diffusion attention schedules)
    virtual LogitsView eval_custom_pos(const int32_t* toks, int n, const int32_t* custom_pos, bool want_all = true, int32_t seq_id = 0) {
        (void)custom_pos;
        return eval(toks, n, custom_pos ? custom_pos[0] : 0, want_all, seq_id);
    }

    // Evaluates a speculative tree batch in a single target forward pass using per-node seq_id bitsets.
    virtual bool supports_tree_verify() const { return false; }
    virtual LogitsView eval_tree(
        const int32_t* tokens,
        const int32_t* pos,
        const int32_t* const* seq_ids,
        const int32_t* n_seq_ids,
        int n_nodes,
        bool want_all = true
    ) {
        (void)tokens; (void)pos; (void)seq_ids; (void)n_seq_ids; (void)n_nodes; (void)want_all;
        return LogitsView{};
    }

    virtual LogitsView eval_superpos(
        const int32_t* tok1,
        const int32_t* tok2,
        int32_t mask_id,
        const float* w1,
        const float* w2,
        const float* wm,
        int n,
        const int32_t* custom_pos,
        bool want_all = true,
        int32_t seq_id = 0
    ) {
        (void)tok2; (void)mask_id; (void)w1; (void)w2; (void)wm;
        return eval_custom_pos(tok1, n, custom_pos, want_all, seq_id);
    }

    virtual LogitsView eval_superpos_top4(
        const int32_t* tok1,
        const int32_t* tok2,
        const int32_t* tok3,
        const int32_t* tok4,
        const float* w1,
        const float* w2,
        const float* w3,
        const float* w4,
        int n,
        const int32_t* custom_pos,
        bool want_all = true,
        int32_t seq_id = 0
    ) {
        (void)tok2; (void)tok3; (void)tok4; (void)w1; (void)w2; (void)w3; (void)w4;
        return eval_custom_pos(tok1, n, custom_pos, want_all, seq_id);
    }

    virtual const float* get_logits_device_ptr() const { return nullptr; }
    virtual int32_t get_logits_device_id() const { return -1; }
    virtual void* get_logits_cuda_stream() const { return nullptr; }
    virtual int get_logits_shards(std::vector<BackendLogitsShard>& out) const { out.clear(); return 0; }
    virtual void set_skip_host_logits_copy(bool skip) { (void)skip; }
    virtual bool kv_rm_range(int32_t p0, int32_t p1, int32_t seq_id = 0) { (void)p0; (void)p1; (void)seq_id; return false;
    }

    // Async Sparse DeltaLog & static KV padding (no-op defaults for non-recurrent/mock backends)
    virtual bool deltalog_configure(int32_t max_canvas_len, int32_t n_checkpoints) {
        (void)max_canvas_len; (void)n_checkpoints; return false;
    }
    virtual void deltalog_capture_prompt() {}
    virtual void deltalog_prepare_blocks(const int32_t* block_starts, int32_t n_blocks, int32_t block_len) {
        (void)block_starts; (void)n_blocks; (void)block_len;
    }
    virtual void deltalog_end_blocks() {}
    virtual void deltalog_invalidate_from(int32_t canvas_pos) { (void)canvas_pos; }
    virtual int32_t deltalog_max_tokens() const { return 0; }
    virtual bool deltalog_advance_anchor(int32_t advance_tokens) { (void)advance_tokens; return false; }
    virtual void kv_set_min_n_kv(uint32_t min_n_kv) { (void)min_n_kv; }
    virtual void* raw_llama_context() const { return nullptr; }
    virtual int cond_graph_loop_mode() const { return 0; }
    virtual int graph_burst_iters() const { return 8; }
    virtual bool is_moe_model() const { return false; }
    virtual bool uses_meta_backend() const { return false; }
    virtual int graph_n_splits() const { return 0; }
    virtual int marlin_repacked_count() const { return 0; }
    virtual int max_rs_rollback() const { return 0; }
    virtual void get_cuda_graph_stats(uint64_t& hits, uint64_t& misses) const { hits = 0; misses = 0; }
    virtual void reset_cuda_graph_stats() {}

    // Direct access to logits of the i-th token in the last batch (or nullptr if logits[i] == 0)
    virtual const float* get_logits_ith(int32_t i) const {
        (void)i;
        return nullptr;
    }

    // Backend GPU Sampler Offload
    virtual bool set_sampler(int32_t seq_id, void* sampler) { (void)seq_id; (void)sampler; return false; }
    virtual int32_t get_sampled_token(int32_t idx = 0) const { (void)idx; return -1; }

    // Drops KV cache for absolute positions >= pos
    virtual void kv_truncate(int pos, int32_t seq_id = 0) = 0;

    // Clears entire KV cache, or specific sequence if seq_id >= 0
    virtual void kv_clear(int32_t seq_id = -1) = 0;

    // KV Cache shifting and sequence management
    virtual bool supports_kv_shift() const { return false; }
    virtual void kv_shift(int32_t seq_id, int32_t p0, int32_t p1, int32_t delta) { (void)seq_id; (void)p0; (void)p1; (void)delta; }
    virtual void kv_cp(int32_t src_seq, int32_t dst_seq, int32_t p0, int32_t p1) { (void)src_seq; (void)dst_seq; (void)p0; (void)p1; }

    // LoRA Adapters
    virtual bool apply_lora_adapters(const std::vector<std::pair<std::string, float>>& adapters) { (void)adapters; return false; }
    virtual bool clear_lora_adapters() { return false; }
    virtual std::vector<std::pair<std::string, float>> get_lora_adapters() const { return {}; }

    // Prompt Cache State
    virtual bool save_prompt_cache(const std::string& path, const std::vector<int32_t>& tokens) { (void)path; (void)tokens; return false; }
    virtual bool load_prompt_cache(const std::string& path, std::vector<int32_t>& tokens) { (void)path; (void)tokens; return false; }

    // Embeddings & Multimodal vision injection
    virtual void set_embeddings(bool enable) { (void)enable; }
    virtual int n_embd() const { return 0; }
    virtual int n_embd_inp() const { return n_embd(); }
    virtual bool uses_mrope() const { return false; }
    virtual LogitsView last_logits_view() const { return LogitsView{}; }
    virtual bool eval_embd(
        const float* embd,
        int n_tokens,
        int n_embd_dim,
        int pos0,
        bool non_causal,
        int32_t seq_id = 0,
        const int32_t* mrope_pos = nullptr,
        bool want_logits = true
    ) {
        (void)embd; (void)n_tokens; (void)n_embd_dim; (void)pos0; (void)non_causal; (void)seq_id; (void)mrope_pos; (void)want_logits;
        return false;
    }
    virtual std::vector<float> get_embeddings_seq(int32_t seq_id = 0) const { (void)seq_id; return {}; }

    // Opt-in MTP / NextN hooks (inactive unless enable_mtp == true)
    virtual bool has_mtp() const { return false; }
    virtual int nextn_layers() const { return 0; }
    virtual bool is_mtp_chained() const { return false; }
    virtual void mtp_reset(int32_t seq_id = 0) { (void)seq_id; }
    virtual bool mtp_sync_prefix(
        const int32_t* toks,
        const int32_t* pos,
        int n_tokens,
        int32_t seq_id = 0
    ) {
        (void)toks; (void)pos; (void)n_tokens; (void)seq_id;
        return false;
    }
    virtual bool predict_nextn(
        int32_t last_token,
        int32_t pos,
        int k_steps,
        std::vector<int32_t>& out_tokens,
        std::vector<float>& out_probs,
        int32_t seq_id = 0
    ) {
        (void)last_token; (void)pos; (void)k_steps; (void)out_tokens; (void)out_probs; (void)seq_id;
        return false;
    }
    virtual bool predict_nextn_lattice(
        int32_t last_token,
        int32_t pos,
        int k_steps,
        float p_min,
        float margin_min,
        std::vector<DraftSlotCandidate>& out_lattice,
        int32_t seq_id = 0
    ) {
        (void)p_min; (void)margin_min;
        out_lattice.clear();
        std::vector<int32_t> toks;
        std::vector<float> probs;
        if (!predict_nextn(last_token, pos, k_steps, toks, probs, seq_id)) return false;
        out_lattice.reserve(toks.size());
        for (size_t i = 0; i < toks.size(); ++i) {
            DraftSlotCandidate c;
            c.tok[0] = toks[i];
            c.prob[0] = (i < probs.size()) ? probs[i] : 0.75f;
            c.margin = c.prob[0];
            c.entropy = 1.0f - c.prob[0];
            out_lattice.push_back(c);
        }
        return !out_lattice.empty();
    }

    // Fused MTP KV-sync + initial draft + cost-aware early-stopped iterative rollout.
    // Default implementation falls back to predict_nextn_lattice for mock/simple backends.
    virtual bool mtp_sync_and_draft_lattice(
        const int32_t* accepted_drafts,
        int n_accepted,
        int32_t bonus_token,
        int32_t first_draft_pos,
        int k_steps,
        float p_min,
        float margin_min,
        float cost_ratio,
        bool use_target_h_from_last_eval,
        std::vector<DraftSlotCandidate>& out_lattice,
        int32_t seq_id = 0
    ) {
        (void)accepted_drafts; (void)cost_ratio; (void)use_target_h_from_last_eval;
        return predict_nextn_lattice(bonus_token, first_draft_pos + n_accepted, k_steps, p_min, margin_min, out_lattice, seq_id);
    }
};

} // namespace diffusion

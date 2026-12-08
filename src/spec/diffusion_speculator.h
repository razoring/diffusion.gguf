#pragma once

#include "diffusion/backend.h"
#include "diffusion/engine.h"
#include "ggml-backend.h"
#include "kernels/reduce_logits.h"
#include "llama/backend_llama.h"
#include "ngram-cache.h"
#include "spec/suffix_automaton.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace diffusion {

class DiffusionSpeculator : public IDiffusionSpeculator {
public:
    enum class DraftMode {
        NONE = 0,
        SUFFIX_ONLY,
        NGRAM_ONLY,
        AR_MODEL,
        DFLASH,
        EAGLE3
    };

    DiffusionSpeculator(
        const SpeculativeConfig& cfg,
        const BackendConfig& target_cfg,
        BackendLlama* target_backend = nullptr
    );
    ~DiffusionSpeculator() override;

    bool is_ready() const;
    DraftMode mode() const { return mode_; }
    const SpeculativeConfig& config() const { return cfg_; }
    bool has_dflash2_conv() const { return dflash2_has_conv_; }
    bool has_dflash2_selector() const { return dflash2_sel_rank_ > 0; }

    void observe(const std::vector<int32_t>& tokens) override;
    int propose(
        const std::vector<int32_t>& prefix,
        int n_max,
        std::vector<int32_t>& out_tokens,
        std::vector<float>& out_probs
    ) override;
    int propose_lattice(
        const std::vector<int32_t>& prefix,
        int n_max,
        std::vector<DraftSlotCandidate>& out_lattice,
        int32_t seq_id = 0
    ) override;
    void on_target_eval(
        const int32_t* toks,
        const int32_t* pos,
        int n_tokens,
        int32_t seq_id = 0,
        const int32_t* src_rows = nullptr
    ) override;
    void on_feedback(int drafted, int accepted, int32_t seq_id = 0) override;
    bool is_block_parallel() const override { return mode_ == DraftMode::DFLASH; }
    bool needs_target_features() const override {
        return mode_ == DraftMode::DFLASH || mode_ == DraftMode::EAGLE3;
    }

    void reset_sequence(int32_t seq_id = 0);

    // Training-free DFlash2 / DiffuSpec Causal-Consistency Path Search (CPS) over a Top-4 candidate lattice.
    // Reorders slot[t].tok[0] to the highest-coherence Viterbi path while preserving all 4 candidates & probs.
    // Optional pair_bonus(pos_idx, prev_tok, cur_tok) supplies extra transition score (e.g. neural bigram/DFlash2 bilinear).
    static void select_coherent_candidate_path(
        int32_t anchor_tok,
        std::vector<DraftSlotCandidate>& lattice,
        const std::function<float(int, int32_t, int32_t)>& pair_bonus = nullptr
    );

    // Builds a compact Top-2 speculative tree (W <= max_nodes <= 32, B <= max_branches <= 8)
    // from a candidate lattice by forking at the highest expected-gain low-margin positions.
    static void build_compact_tree(
        int32_t anchor_tok,
        int32_t base_pos,
        const std::vector<DraftSlotCandidate>& lattice,
        int32_t max_nodes,
        int32_t max_branches,
        SpecTreeBatch& out_tree,
        bool equal_length_2branch = false
    );

private:
    int propose_suffix(
        const std::vector<int32_t>& prefix,
        int n_max,
        std::vector<DraftSlotCandidate>& out_lattice
    );
    void index_suffix_range(size_t from_idx);
    bool init_feature_draft(const BackendConfig& target_cfg);
    bool ensure_gpu_gather_workspace(ggml_backend_t be, int32_t dev_id, int32_t max_rows);
    void free_gpu_gather_workspace();
    bool try_gpu_gather_features(
        llama_context* ctx_tgt,
        const int32_t* src_rows,
        int32_t        offset,
        int32_t        n_chunk,
        ggml_backend_t preferred_be);
    int propose_dflash(
        const std::vector<int32_t>& prefix,
        int n_max,
        std::vector<DraftSlotCandidate>& out_lattice,
        int32_t seq_id
    );
    int propose_eagle3(
        const std::vector<int32_t>& prefix,
        int n_max,
        std::vector<DraftSlotCandidate>& out_lattice,
        int32_t seq_id
    );
    int propose_ar_draft(
        const std::vector<int32_t>& prefix,
        int n_max,
        std::vector<DraftSlotCandidate>& out_lattice,
        int32_t seq_id
    );
    bool reduce_draft_logits_batch(
        llama_context* ctx,
        int n_vocab,
        int n_rows,
        std::vector<kernels::LogitsReduction4>& out
    );

    SpeculativeConfig cfg_;
    DraftMode mode_ = DraftMode::NONE;
    BackendLlama* target_backend_ = nullptr;

    // Generic AR draft backend
    std::unique_ptr<BackendLlama> draft_backend_;
    std::vector<int32_t> draft_kv_tokens_;
    std::vector<int32_t> observed_tokens_;

    // Feature-conditioned draft model (DFlash / DFlash2 / EAGLE3 sharing ctx_other with target)
    llama_model* draft_model_ = nullptr;
    llama_context* draft_ctx_ = nullptr;
    const int32_t* target_layer_ids_ = nullptr;
    uint32_t target_layer_ids_n_ = 0;
    int32_t n_embd_tgt_ = 0;
    int32_t n_embd_dec_ = 0;
    int32_t n_embd_enc_ = 0;
    int32_t dflash_block_size_ = 16;
    int32_t dflash_mask_tok_ = 0;
    bool dflash2_has_conv_ = false;
    uint32_t dflash2_sel_rank_ = 0;
    uint32_t draft_min_n_kv_ = 0;

    llama_batch batch_noise_{};
    llama_batch batch_inject_{};
    bool feature_batches_init_ = false;
    std::vector<float> features_buf_;
    std::vector<float> eagle3_last_g_;
    int32_t feature_kv_synced_pos_ = 0;

    // N-gram lookup cache & Tier-0 O(N) Suffix Automaton
    bool use_ngram_cache_ = false;
    bool use_suffix_automaton_ = false;
    common_ngram_cache nc_context_;
    common_ngram_cache nc_dynamic_;
    common_ngram_cache nc_static_;
    size_t nc_context_cursor_ = 0;
    size_t suffix_indexed_cursor_ = 0;
    SuffixAutomaton suffix_sam_;

    // Zero-PCIe GPU feature gather workspace (ggml CUDA tensor for direct tensor_copy_async)
    ggml_context*         gather_ggml_ctx_    = nullptr;
    ggml_backend_buffer_t gather_ggml_buf_    = nullptr;
    ggml_tensor*          gather_tensor_      = nullptr;
    ggml_tensor*          gather_ptrs_tensor_ = nullptr;
    ggml_tensor*          gather_rows_tensor_ = nullptr;
    ggml_backend_t        gather_backend_     = nullptr;
    int32_t               gather_dev_id_      = -1;
    int32_t               gather_max_rows_    = 0;
    bool                  gpu_feature_gather_checked_ = false;
    bool                  gpu_feature_gather_ok_      = false;

    // Telemetry
    int total_drafted_ = 0;
    int total_accepted_ = 0;

#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
    kernels::ReduceLogitsCudaWorkspace* logits_cuda_ws_ = nullptr;
#endif
};

} // namespace diffusion

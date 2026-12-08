#pragma once

#include "diffusion/backend.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "kernels/reduce_logits.h"
#include "llama.h"
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace diffusion {

struct BackendConfig {
    std::string model_path;
    int32_t n_ctx = 2048;
    int32_t n_batch = 2048;
    int32_t n_ubatch = 512;
    int32_t n_gpu_layers = 0;
    int32_t n_threads = 0; // 0 = auto-detect hardware concurrency
    int32_t n_threads_batch = 0;
    bool flash_attn = true;
    bool swa_full = true;
    bool kv_unified = true;
    bool enable_mtp = false; // Strictly OFF by default
    bool enable_spec_tree = false; // Strictly OFF unless user opted into SpecDec tree verify
    int32_t nextn = 0;
    int32_t mtp_vocab_limit = -1; // -1 = auto (32768 when vocab > 65536), 0 = full vocab, >0 = explicit FR-Spec shortlist
    uint32_t n_rs_seq = 0; // Native recurrent snapshot ring slots for linear SpecDec/MTP rollback (auto-sized by SystemTuner)
    bool no_perf = true;
    bool no_warmup = false;
    bool offload_kqv = true;
    bool no_kv_offload = false;
    bool op_offload = true;
    float defrag_thold = -1.0f;
    bool ctx_shift = true;

    // Multi-GPU options
    int32_t split_mode = 1; // 0=none, 1=layer (default), 2=row, 3=tensor
    bool split_auto = false;
    int32_t main_gpu = 0;
    std::string tensor_split_str; // comma-separated proportions, e.g. "3,2" or "1,1"
    std::vector<ggml_backend_dev_t> devices;

    // Tensor / MoE buffer placement & memory flags (-ot, -cmoe, -ncmoe, -cram, -dio, --load-mode, --lazy-mode)
    std::vector<std::string> tensor_buft_override_specs;
    std::vector<llama_model_tensor_buft_override> tensor_buft_overrides;
    std::vector<llama_model_kv_override> kv_overrides;
    int32_t n_cpu_moe = 0;
    bool cpu_moe = false;
    int32_t cache_ram_mib = -1;
    std::string load_mode;
    bool lazy_mode = false;
    bool use_mmap = true;
    bool use_direct_io = false;
    bool use_mlock = false;
    bool check_tensors = false;
    bool use_extra_bufts = true;
    bool no_host = false;

    // Multimodal projector (--mmproj, --no-mmproj-offload) and optional PLE sidecar (--ple)
    std::string mmproj_path;
    std::string ple_path;
    bool mmproj_use_gpu = true;
    bool no_mmproj = false;

    // Chat templating & reasoning defaults (--jinja, --reasoning*)
    bool use_jinja = true;
    int32_t enable_reasoning = -1; // -1 = auto, 0 = off, 1 = on
    std::string reasoning_format = "auto";
    bool reasoning_preserve_set = false;
    bool reasoning_preserve = false;
    std::string custom_chat_template;
    std::map<std::string, std::string> chat_template_kwargs;

    // Model adaptation (Phase 1)
    std::vector<std::pair<std::string, float>> loras;
    std::string control_vector_path;
    float control_vector_scale = 1.0f;
    int32_t control_vector_layer_start = -1;
    int32_t control_vector_layer_end = -1;

    // KV Cache Quantization (Phase 1)
    std::string cache_type_k = "f16";
    std::string cache_type_v = "f16";

    // RoPE and YaRN (Phase 2)
    int32_t rope_scaling_type = -1; // -1 = default / from model
    float rope_freq_base = 0.0f;
    float rope_freq_scale = 0.0f;
    float yarn_ext_factor = -1.0f;
    float yarn_attn_factor = 1.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    uint32_t yarn_orig_ctx = 0;

    // Prompt cache (Phase 2)
    std::string prompt_cache_path;
    bool prompt_cache_ro = false;
    bool prompt_cache_all = false;

    // Concurrency / slots (Phase 4)
    int32_t n_seq_max = 1;

    // Embeddings (Phase 4)
    bool embeddings = false;
    int32_t pooling_type = 0; // 0=none, 1=mean, 2=cls, 3=last

    // Hardware-tuned CUDA 13+ runtime config (populated by SystemTuner)
    ggml_cuda_tuning_config cuda_tuning{};
    bool reprobe_hw = false;
    bool cond_graph_loop = true;
};

class BackendLlama : public IModelBackend {
public:
    explicit BackendLlama(const BackendConfig& config);
    ~BackendLlama() override;

    int n_vocab() const override { return n_vocab_; }
    int n_ctx() const override { return n_ctx_; }
    int n_batch() const override { return batch_capacity_; }
    int n_embd() const override { return n_embd_; }
    bool supports_kv_truncate() const override;
    bool is_recurrent_or_hybrid() const override;
    bool supports_kv_shift() const override;

    LogitsView eval(const int32_t* toks, int n, int pos0, bool want_all, int32_t seq_id = 0) override;
    LogitsView eval_active(const int32_t* toks, int n, int pos0, const uint8_t* active_mask, int32_t seq_id = 0) override;
    LogitsView eval_custom_pos(const int32_t* toks, int n, const int32_t* custom_pos, bool want_all = true, int32_t seq_id = 0) override;
    bool supports_tree_verify() const override { return tree_verify_supported_; }
    LogitsView eval_tree(
        const int32_t* tokens,
        const int32_t* pos,
        const int32_t* const* seq_ids,
        const int32_t* n_seq_ids,
        int n_nodes,
        bool want_all = true
    ) override;
    LogitsView eval_superpos(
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
    ) override;
    LogitsView eval_superpos_top4(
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
    ) override;
    const float* get_logits_device_ptr() const override;
    int32_t get_logits_device_id() const override;
    void* get_logits_cuda_stream() const override;
    int get_logits_shards(std::vector<BackendLogitsShard>& out) const override;
    void set_skip_host_logits_copy(bool skip) override;
    bool kv_rm_range(int32_t p0, int32_t p1, int32_t seq_id = 0) override;
    bool deltalog_configure(int32_t max_canvas_len, int32_t n_checkpoints) override;
    void deltalog_capture_prompt() override;
    void deltalog_prepare_blocks(const int32_t* block_starts, int32_t n_blocks, int32_t block_len) override;
    void deltalog_end_blocks() override;
    void deltalog_invalidate_from(int32_t canvas_pos) override;
    int32_t deltalog_max_tokens() const override;
    bool deltalog_advance_anchor(int32_t advance_tokens) override;
    void kv_set_min_n_kv(uint32_t min_n_kv) override;
    void* raw_llama_context() const override { return ctx_; }
    int cond_graph_loop_mode() const override { return cond_graph_loop_mode_; }
    int graph_burst_iters() const override { return graph_burst_iters_; }
    bool is_moe_model() const override;
    bool uses_meta_backend() const override;
    int graph_n_splits() const override;
    int marlin_repacked_count() const override { return marlin_repacked_; }
    int max_rs_rollback() const override;
    void get_cuda_graph_stats(uint64_t& hits, uint64_t& misses) const override;
    void reset_cuda_graph_stats() override;
    const float* get_logits_ith(int32_t i) const override;
    bool set_sampler(int32_t seq_id, void* sampler) override;
    int32_t get_sampled_token(int32_t idx = 0) const override;
    void kv_truncate(int pos, int32_t seq_id = 0) override;
    void kv_clear(int32_t seq_id = -1) override;
    void kv_shift(int32_t seq_id, int32_t p0, int32_t p1, int32_t delta) override;
    void kv_cp(int32_t src_seq, int32_t dst_seq, int32_t p0, int32_t p1) override;

    bool apply_lora_adapters(const std::vector<std::pair<std::string, float>>& adapters) override;
    bool clear_lora_adapters() override;
    std::vector<std::pair<std::string, float>> get_lora_adapters() const override;

    bool save_prompt_cache(const std::string& path, const std::vector<int32_t>& tokens) override;
    bool load_prompt_cache(const std::string& path, std::vector<int32_t>& tokens) override;

    void set_embeddings(bool enable) override;
    int n_embd_inp() const override { return n_embd_inp_; }
    bool uses_mrope() const override;
    LogitsView last_logits_view() const override;
    bool eval_embd(
        const float* embd,
        int n_tokens,
        int n_embd_dim,
        int pos0,
        bool non_causal,
        int32_t seq_id = 0,
        const int32_t* mrope_pos = nullptr,
        bool want_logits = true
    ) override;
    std::vector<float> get_embeddings_seq(int32_t seq_id = 0) const override;

    bool has_mtp() const override;
    int nextn_layers() const override;
    bool is_mtp_chained() const override { return mtp_chain_heads_; }
    void mtp_reset(int32_t seq_id = 0) override;
    bool mtp_sync_prefix(
        const int32_t* toks,
        const int32_t* pos,
        int n_tokens,
        int32_t seq_id = 0
    ) override;
    bool predict_nextn(
        int32_t last_token,
        int32_t pos,
        int k_steps,
        std::vector<int32_t>& out_tokens,
        std::vector<float>& out_probs,
        int32_t seq_id = 0
    ) override;
    bool predict_nextn_lattice(
        int32_t last_token,
        int32_t pos,
        int k_steps,
        float p_min,
        float margin_min,
        std::vector<DraftSlotCandidate>& out_lattice,
        int32_t seq_id = 0
    ) override;
    bool mtp_sync_and_draft_lattice(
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
    ) override;

    llama_model* raw_model() const { return model_; }
    llama_context* raw_context() const { return ctx_; }
    const llama_vocab* raw_vocab() const;

private:
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    llama_context* mtp_ctx_ = nullptr;
    bool mtp_enabled_ = false;
    bool mtp_mem_shared_ = false;
    bool mtp_chain_heads_ = false;
    int32_t mtp_model_layers_ = 0;
    int32_t mtp_nextn_ = 0;
    llama_batch mtp_batch_{};
    int mtp_batch_cap_ = 0;
    bool mtp_batch_initialized_ = false;
    std::unordered_map<int32_t, std::vector<float>> mtp_pending_h_;
    std::unordered_map<int32_t, bool> mtp_pending_valid_;
    std::unordered_map<int32_t, int32_t> mtp_kv_synced_pos_;
    std::vector<float> mtp_cur_h_;
    std::vector<float> mtp_chain_h_;
    uint32_t mtp_min_n_kv_ = 0;
    ggml_backend_t        mtp_h_backend_    = nullptr;
    ggml_context*         mtp_h_ggml_ctx_   = nullptr;
    ggml_backend_buffer_t mtp_h_dev_buf_    = nullptr;
    ggml_tensor*          d_mtp_h_          = nullptr;
    int32_t               mtp_gpu_h_cap_    = 0;
    bool                  mtp_gpu_h_active_ = false;
    bool                  tree_verify_supported_ = false;
    int32_t               batch_n_seq_max_  = 1;
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
    kernels::ReduceLogitsCudaWorkspace* mtp_logits_cuda_ws_ = nullptr;
#endif
    int n_vocab_ = 0;
    int n_ctx_ = 0;
    int n_embd_ = 0;
    int n_embd_inp_ = 0;
    int n_embd_out_ = 0;
    int last_decode_n_tokens_ = 0;
    bool skip_host_logits_copy_ = false;
    std::vector<float> superpos_embd_buf_;
    float* superpos_pinned_buf_ = nullptr;
    size_t superpos_pinned_elems_ = 0;
    int batch_capacity_ = 0;
    llama_batch batch_{};
    bool batch_initialized_ = false;
    mutable int32_t last_sampled_token_ = -1;
    bool gpu_sampler_active_ = false;
    int cond_graph_loop_mode_ = 0;
    int graph_burst_iters_ = 8;
    int marlin_repacked_ = 0;

    std::vector<std::pair<std::string, float>> active_loras_;
    std::vector<std::pair<llama_adapter_lora*, std::string>> loaded_adapters_;
};

} // namespace diffusion

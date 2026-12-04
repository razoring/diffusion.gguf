#pragma once

#include "diffusion/backend.h"
#include "ggml-cuda.h"
#include "llama.h"
#include <string>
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
    bool enable_mtp = false;
    int32_t nextn = 0;
    bool no_perf = true;
    bool no_warmup = false;

    // Multi-GPU options
    int32_t split_mode = 1; // 0=none, 1=layer (default), 2=row, 3=tensor
    bool split_auto = false;
    int32_t main_gpu = 0;
    std::string tensor_split_str; // comma-separated proportions, e.g. "3,2" or "1,1"

    // Model adaptation (Phase 1)
    std::vector<std::pair<std::string, float>> loras;
    std::string control_vector_path;
    float control_vector_scale = 1.0f;
    int32_t control_vector_layer_start = -1;
    int32_t control_vector_layer_end = -1;

    // KV Cache Quantization (Phase 1)
    std::string cache_type_k = "f16";
    std::string cache_type_v = "f16";

    // Memory locking & mapping (Phase 2)
    bool use_mmap = true;
    bool use_mlock = false;
    bool check_tensors = false;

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
    int n_embd() const override { return n_embd_; }
    bool supports_kv_truncate() const override;
    bool is_recurrent_or_hybrid() const override;
    bool supports_kv_shift() const override;

    LogitsView eval(const int32_t* toks, int n, int pos0, bool want_all, int32_t seq_id = 0) override;
    LogitsView eval_active(const int32_t* toks, int n, int pos0, const uint8_t* active_mask, int32_t seq_id = 0) override;
    LogitsView eval_custom_pos(const int32_t* toks, int n, const int32_t* custom_pos, bool want_all = true, int32_t seq_id = 0) override;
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
    void kv_set_min_n_kv(uint32_t min_n_kv) override;
    void* raw_llama_context() const override { return ctx_; }
    int cond_graph_loop_mode() const override { return cond_graph_loop_mode_; }
    int graph_burst_iters() const override { return graph_burst_iters_; }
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
    std::vector<float> get_embeddings_seq(int32_t seq_id = 0) const override;

    llama_model* raw_model() const { return model_; }
    llama_context* raw_context() const { return ctx_; }
    const llama_vocab* raw_vocab() const;

private:
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    int n_vocab_ = 0;
    int n_ctx_ = 0;
    int n_embd_ = 0;
    int n_embd_inp_ = 0;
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

    std::vector<std::pair<std::string, float>> active_loras_;
    std::vector<std::pair<llama_adapter_lora*, std::string>> loaded_adapters_;
};

} // namespace diffusion

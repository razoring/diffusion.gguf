#include "backend_llama.h"
#include "common.h"
#include "kernels/reduce_logits.h"
#include "llama-ext.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace diffusion {

static enum ggml_type parse_ggml_type(const std::string& s) {
    if (s == "f32") return GGML_TYPE_F32;
    if (s == "f16") return GGML_TYPE_F16;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "q4_1") return GGML_TYPE_Q4_1;
    if (s == "q5_0") return GGML_TYPE_Q5_0;
    if (s == "q5_1") return GGML_TYPE_Q5_1;
    if (s == "iq4_nl") return GGML_TYPE_IQ4_NL;
    if (s == "iq4_xs") return GGML_TYPE_IQ4_XS;
    if (s == "q4_k" || s == "q4_K") return GGML_TYPE_Q4_K;
    if (s == "q8_k" || s == "q8_K") return GGML_TYPE_Q8_K;
    return GGML_TYPE_F16;
}

static void backend_log_callback(enum ggml_log_level level, const char* text, void* user_data) {
    (void)user_data;
    if (level < GGML_LOG_LEVEL_INFO) {
        return;
    }
    fputs(text, stderr);
    fflush(stderr);
}

BackendLlama::BackendLlama(const BackendConfig& config) {
    llama_backend_init();
    llama_log_set(backend_log_callback, nullptr);

    if (config.cuda_tuning.struct_size == sizeof(ggml_cuda_tuning_config)) {
        ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");
        if (cuda_reg) {
            using set_tuning_fn_t = void (*)(const ggml_cuda_tuning_config*);
            auto fn = reinterpret_cast<set_tuning_fn_t>(
                ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_set_tuning_config"));
            if (fn) {
                fn(&config.cuda_tuning);
            }
        }
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = config.n_gpu_layers;
    mparams.main_gpu = config.main_gpu;
    mparams.use_mmap = config.use_mmap;
    mparams.use_direct_io = config.use_direct_io;
    mparams.use_mlock = config.use_mlock;
    mparams.check_tensors = config.check_tensors;
    mparams.use_extra_bufts = config.use_extra_bufts;
    mparams.no_host = config.no_host;
    mparams.enable_mtp = config.enable_mtp;

    std::vector<ggml_backend_dev_t> dev_ptrs = config.devices;
    if (!dev_ptrs.empty()) {
        dev_ptrs.push_back(nullptr);
        mparams.devices = dev_ptrs.data();
    }

    std::vector<llama_model_tensor_buft_override> local_tbo = config.tensor_buft_overrides;
    if (local_tbo.empty() && (config.cpu_moe || config.n_cpu_moe > 0 || !config.tensor_buft_override_specs.empty())) {
        ggml_backend_load_all();
        if (config.cpu_moe) {
            local_tbo.push_back(llm_ffn_exps_cpu_override());
        }
        for (int i = 0; i < config.n_cpu_moe; ++i) {
            static std::vector<std::string> ncmoe_patterns;
            ncmoe_patterns.push_back(llm_ffn_exps_block_regex(i));
            local_tbo.push_back({ncmoe_patterns.back().c_str(), ggml_backend_cpu_buffer_type()});
        }
        for (const auto& spec : config.tensor_buft_override_specs) {
            size_t eq = spec.find('=');
            if (eq != std::string::npos) {
                std::string pat = spec.substr(0, eq);
                std::string buft_name = spec.substr(eq + 1);
                ggml_backend_buffer_type_t buft = nullptr;
                for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
                    auto* b = ggml_backend_dev_buffer_type(ggml_backend_dev_get(di));
                    if (b && buft_name == ggml_backend_buft_name(b)) {
                        buft = b;
                        break;
                    }
                }
                if (buft) {
                    static std::vector<std::string> spec_patterns;
                    spec_patterns.push_back(pat);
                    local_tbo.push_back({spec_patterns.back().c_str(), buft});
                }
            }
        }
        if (!local_tbo.empty()) {
            local_tbo.push_back({nullptr, nullptr});
        }
    }
    if (!local_tbo.empty()) {
        if (local_tbo.back().pattern != nullptr) {
            local_tbo.push_back({nullptr, nullptr});
        }
        mparams.tensor_buft_overrides = local_tbo.data();
    }
    if (!config.kv_overrides.empty()) {
        mparams.kv_overrides = config.kv_overrides.data();
    }

    if (config.split_mode == 0) {
        mparams.split_mode = LLAMA_SPLIT_MODE_NONE;
    } else if (config.split_mode == 2) {
        mparams.split_mode = LLAMA_SPLIT_MODE_ROW;
    } else if (config.split_mode == 3) {
        mparams.split_mode = LLAMA_SPLIT_MODE_TENSOR;
    } else {
        mparams.split_mode = LLAMA_SPLIT_MODE_LAYER;
    }

    std::vector<float> tensor_split_floats;
    if (!config.tensor_split_str.empty()) {
        std::string s = config.tensor_split_str;
        size_t pos = 0;
        while ((pos = s.find(',')) != std::string::npos) {
            std::string token = s.substr(0, pos);
            if (!token.empty()) tensor_split_floats.push_back(std::stof(token));
            s.erase(0, pos + 1);
        }
        if (!s.empty()) tensor_split_floats.push_back(std::stof(s));
        mparams.tensor_split = tensor_split_floats.data();
    }

    model_ = llama_model_load_from_file(config.model_path.c_str(), mparams);
    if (!model_ && config.split_mode == 3 && config.split_auto) {
        fputs("[backend] auto tensor-split unavailable for this model/setup; falling back to layer split\n", stderr);
        mparams.split_mode = LLAMA_SPLIT_MODE_LAYER;
        if (tensor_split_floats.empty()) {
            tensor_split_floats = {52.0f, 48.0f};
            mparams.tensor_split = tensor_split_floats.data();
        }
        model_ = llama_model_load_from_file(config.model_path.c_str(), mparams);
    }
    if (!model_) {
        throw std::runtime_error("Failed to load model from: " + config.model_path);
    }

    const llama_vocab* vocab = llama_model_get_vocab(model_);
    n_vocab_ = llama_vocab_n_tokens(vocab);
    n_embd_ = llama_model_n_embd(model_);
    n_embd_inp_ = llama_model_n_embd_inp(model_);
    if (n_embd_inp_ <= 0) n_embd_inp_ = n_embd_;
    const size_t init_sp_elems = 64 * static_cast<size_t>(std::max(1, n_embd_inp_));
    superpos_embd_buf_.resize(init_sp_elems, 0.0f);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = config.n_ctx;
    cparams.n_rs_seq = 0;
    cparams.n_batch = config.n_batch;
    cparams.n_ubatch = config.n_ubatch;
    int32_t threads = config.n_threads > 0 ? config.n_threads : std::max(1u, std::thread::hardware_concurrency() / 2);
    cparams.n_threads = threads;
    cparams.n_threads_batch = (config.n_threads_batch > 0) ? config.n_threads_batch : threads;
    cparams.swa_full = config.swa_full;
    cparams.kv_unified = config.kv_unified;
    cparams.offload_kqv = config.offload_kqv && !config.no_kv_offload;
    cparams.op_offload = config.op_offload;
    cparams.defrag_thold = config.defrag_thold;
    cparams.no_perf = config.no_perf;
    cparams.n_seq_max = config.n_seq_max > 0 ? config.n_seq_max : 1;
    const bool is_recr_hybrid = llama_model_is_recurrent(model_) || llama_model_is_hybrid(model_);
    cparams.n_seq_max = config.n_seq_max > 0 ? config.n_seq_max : 1;
    cparams.n_rs_seq = 0;
    cparams.deltalog_max_blocks = is_recr_hybrid ? 4 : 0;
    cparams.n_outputs_max = 64;
    cparams.type_k = parse_ggml_type(config.cache_type_k);
    cparams.type_v = parse_ggml_type(config.cache_type_v);
    bool quant_v = (cparams.type_v != GGML_TYPE_F16 && cparams.type_v != GGML_TYPE_F32);
    cparams.flash_attn_type = (config.flash_attn || quant_v) ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;

    if (config.rope_scaling_type >= 0) {
        cparams.rope_scaling_type = static_cast<enum llama_rope_scaling_type>(config.rope_scaling_type);
    }
    if (config.rope_freq_base > 0.0f) {
        cparams.rope_freq_base = config.rope_freq_base;
    }
    if (config.rope_freq_scale > 0.0f) {
        cparams.rope_freq_scale = config.rope_freq_scale;
    }
    cparams.yarn_ext_factor = config.yarn_ext_factor;
    cparams.yarn_attn_factor = config.yarn_attn_factor;
    cparams.yarn_beta_fast = config.yarn_beta_fast;
    cparams.yarn_beta_slow = config.yarn_beta_slow;
    cparams.yarn_orig_ctx = config.yarn_orig_ctx;

    cparams.embeddings = config.embeddings;
    cparams.pooling_type = static_cast<enum llama_pooling_type>(config.pooling_type);

    ctx_ = llama_init_from_model(model_, cparams);
    if (!ctx_) {
        llama_model_free(model_);
        model_ = nullptr;
        throw std::runtime_error("Failed to create context from model");
    }

    n_ctx_ = llama_n_ctx(ctx_);

    double repack_ms = 0.0;
    const int32_t n_repacked = llama_repack_marlin_weights(ctx_, &repack_ms);
    if (n_repacked > 0) {
        fprintf(stderr, "[marlin] in-VRAM repacked %d weight shards in %.1f ms (0 MB net VRAM)\n",
                n_repacked, repack_ms);
        fflush(stderr);
    }

    // Multi-adapter LoRA init
    if (!config.loras.empty()) {
        apply_lora_adapters(config.loras);
    }

    // Control vector init
    if (!config.control_vector_path.empty()) {
        common_control_vector_load_info info = { config.control_vector_scale, config.control_vector_path };
        auto cvec = common_control_vector_load({ info });
        if (!cvec.data.empty()) {
            int il_start = config.control_vector_layer_start <= 0 ? 1 : config.control_vector_layer_start;
            int il_end = config.control_vector_layer_end <= 0 ? llama_model_n_layer(model_) : config.control_vector_layer_end;
            llama_set_adapter_cvec(ctx_, cvec.data.data(), cvec.data.size(), cvec.n_embd, il_start, il_end);
        }
    }

    // Pre-allocate persistent batch for zero-allocation decode loop
    batch_capacity_ = cparams.n_batch;
    batch_ = llama_batch_init(batch_capacity_, 0, cparams.n_seq_max);
    batch_initialized_ = true;

    cond_graph_loop_mode_ = (config.cuda_tuning.struct_size > 0)
        ? config.cuda_tuning.enable_cond_graph_loop
        : (config.cond_graph_loop ? 1 : 0);
    graph_burst_iters_ = (config.cuda_tuning.struct_size > 0 && config.cuda_tuning.graph_burst_iters > 0)
        ? config.cuda_tuning.graph_burst_iters
        : 8;

    // Strictly opt-in MTP / NextN auxiliary head initialization (OFF by default)
    mtp_enabled_ = false;
    mtp_nextn_ = 0;
    if (config.enable_mtp && model_) {
        const int32_t model_nextn = llama_model_n_layer_nextn(model_);
        if (model_nextn > 0) {
            llama_context_params mtp_cparams = cparams;
            mtp_cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            mtp_cparams.n_batch = 64;
            mtp_cparams.n_ubatch = 64;
            mtp_cparams.deltalog_max_blocks = 0;
            mtp_ctx_ = llama_init_from_model(model_, mtp_cparams);
            if (mtp_ctx_) {
                llama_set_embeddings_nextn(ctx_, true, false);
                mtp_enabled_ = true;
                mtp_nextn_ = (config.nextn > 0) ? std::min(config.nextn, model_nextn) : model_nextn;
                fprintf(stderr, "[mtp] Enabled NextN self-speculative heads (layers=%d)\n", mtp_nextn_);
            }
        }
    }
}

BackendLlama::~BackendLlama() {
    clear_lora_adapters();
    for (auto& p : loaded_adapters_) {
        if (p.first) {
            llama_adapter_lora_free(p.first);
        }
    }
    loaded_adapters_.clear();

    if (batch_initialized_) {
        llama_batch_free(batch_);
        batch_initialized_ = false;
    }
    if (mtp_ctx_) {
        llama_free(mtp_ctx_);
        mtp_ctx_ = nullptr;
    }
    if (ctx_) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_) {
        llama_model_free(model_);
        model_ = nullptr;
    }
}

const llama_vocab* BackendLlama::raw_vocab() const {
    return model_ ? llama_model_get_vocab(model_) : nullptr;
}

bool BackendLlama::supports_kv_truncate() const {
    if (!model_ || !ctx_) return false;
    if (!llama_model_is_recurrent(model_) && !llama_model_is_hybrid(model_)) {
        return true;
    }
    return llama_n_rs_seq(ctx_) > 0;
}

bool BackendLlama::is_recurrent_or_hybrid() const {
    if (!model_) return false;
    return llama_model_is_recurrent(model_) || llama_model_is_hybrid(model_);
}

bool BackendLlama::supports_kv_shift() const {
    if (!ctx_) return false;
    llama_memory_t mem = llama_get_memory(ctx_);
    return llama_memory_can_shift(mem);
}

LogitsView BackendLlama::eval(const int32_t* toks, int n, int pos0, bool want_all, int32_t seq_id) {
    if (n <= 0) return LogitsView{};

    if (n > batch_capacity_) {
        if (!want_all) {
            // Chunked prefill evaluation in slices of batch_capacity_
            const int chunk_size = batch_capacity_;
            for (int p = 0; p < n; p += chunk_size) {
                int cur_n = std::min(chunk_size, n - p);
                bool is_last = (p + cur_n == n);

                for (int i = 0; i < cur_n; ++i) {
                    batch_.token[i] = toks[p + i];
                    batch_.pos[i] = pos0 + p + i;
                    batch_.n_seq_id[i] = 1;
                    batch_.seq_id[i][0] = seq_id;
                    batch_.logits[i] = (is_last && i == cur_n - 1);
                }
                batch_.n_tokens = cur_n;

                if (llama_decode(ctx_, batch_) != 0) {
                    throw std::runtime_error("llama_decode failed during chunked evaluation");
                }
            }

            last_sampled_token_ = llama_get_sampled_token_ith(ctx_, -1);
            if (last_sampled_token_ >= 0) {
                return LogitsView{nullptr, n_vocab_, 1};
            }
            if (skip_host_logits_copy_) {
                if (!llama_get_logits_cuda_stream(ctx_)) {
                    llama_logits_shard_view tmp_s[4];
                    if (llama_get_logits_shards(ctx_, tmp_s, 4) <= 0) {
                        llama_synchronize(ctx_);
                    }
                }
                return LogitsView{llama_get_logits_device_ptr(ctx_), n_vocab_, 1};
            }
        const float* row = llama_get_logits_ith(ctx_, -1);
            if (!row) {
                throw std::runtime_error("Failed to get logits for last token");
            }
            return LogitsView{row, n_vocab_, 1};
        } else {
            // want_all requested with n > batch_capacity_
            llama_batch_free(batch_);
            batch_ = llama_batch_init(n, 0, 1);
            batch_capacity_ = n;
        }
    }

    for (int i = 0; i < n; ++i) {
        batch_.token[i] = toks[i];
        batch_.pos[i] = pos0 + i;
        batch_.n_seq_id[i] = 1;
        batch_.seq_id[i][0] = seq_id;
        batch_.logits[i] = (want_all || i == n - 1);
    }
    batch_.n_tokens = n;

    if (llama_decode(ctx_, batch_) != 0) {
        throw std::runtime_error("llama_decode failed during evaluation");
    }

    if (want_all) {
        if (gpu_sampler_active_ && llama_get_sampled_token_ith(ctx_, 0) >= 0) {
            return LogitsView{nullptr, n_vocab_, n};
        }
        if (skip_host_logits_copy_) {
            if (!llama_get_logits_cuda_stream(ctx_)) {
                llama_synchronize(ctx_);
            }
            return LogitsView{llama_get_logits_device_ptr(ctx_), n_vocab_, n};
        }
        const float* logits = llama_get_logits(ctx_);
        if (!logits) {
            throw std::runtime_error("Failed to get output logits");
        }
        return LogitsView{logits, n_vocab_, n};
    } else {
        if (gpu_sampler_active_) {
            last_sampled_token_ = llama_get_sampled_token_ith(ctx_, -1);
            if (last_sampled_token_ >= 0) {
                return LogitsView{nullptr, n_vocab_, 1};
            }
        }
        if (skip_host_logits_copy_) {
            if (!llama_get_logits_cuda_stream(ctx_)) {
                llama_synchronize(ctx_);
            }
            return LogitsView{llama_get_logits_device_ptr(ctx_), n_vocab_, 1};
        }
        const float* row = llama_get_logits_ith(ctx_, -1);
        if (!row) {
            throw std::runtime_error("Failed to get logits for last token");
        }
        return LogitsView{row, n_vocab_, 1};
    }
}

LogitsView BackendLlama::eval_active(const int32_t* toks, int n, int pos0, const uint8_t* active_mask, int32_t seq_id) {
    if (n <= 0) return LogitsView{};

    if (n > batch_capacity_) {
        llama_batch_free(batch_);
        batch_ = llama_batch_init(n, 0, 1);
        batch_capacity_ = n;
    }

    int n_outputs = 0;
    for (int i = 0; i < n; ++i) {
        batch_.token[i] = toks[i];
        batch_.pos[i] = pos0 + i;
        batch_.n_seq_id[i] = 1;
        batch_.seq_id[i][0] = seq_id;
        bool want_logit = (!active_mask || active_mask[i] != 0);
        batch_.logits[i] = want_logit ? 1 : 0;
        if (want_logit) {
            n_outputs++;
        }
    }
    batch_.n_tokens = n;

    if (llama_decode(ctx_, batch_) != 0) {
        throw std::runtime_error("llama_decode failed during eval_active");
    }

    const float* logits = llama_get_logits(ctx_);
    return LogitsView{logits, n_vocab_, n_outputs};
}

LogitsView BackendLlama::eval_custom_pos(const int32_t* toks, int n, const int32_t* custom_pos, bool want_all, int32_t seq_id) {
    if (n <= 0) return LogitsView{};

    if (n > batch_capacity_) {
        llama_batch_free(batch_);
        batch_ = llama_batch_init(n, 0, 1);
        batch_capacity_ = n;
    }

    for (int i = 0; i < n; ++i) {
        batch_.token[i] = toks[i];
        batch_.pos[i] = custom_pos ? custom_pos[i] : i;
        batch_.n_seq_id[i] = 1;
        batch_.seq_id[i][0] = seq_id;
        batch_.logits[i] = (want_all || i == n - 1) ? 1 : 0;
    }
    batch_.n_tokens = n;

    if (llama_decode(ctx_, batch_) != 0) {
        throw std::runtime_error("llama_decode failed during eval_custom_pos");
    }

    if (gpu_sampler_active_ && llama_get_sampled_token_ith(ctx_, -1) >= 0) {
        return LogitsView{nullptr, n_vocab_, want_all ? n : 1};
    }
    if (skip_host_logits_copy_) {
        if (!llama_get_logits_cuda_stream(ctx_)) {
            llama_logits_shard_view tmp_s[4];
            if (llama_get_logits_shards(ctx_, tmp_s, 4) <= 0) {
                llama_synchronize(ctx_);
            }
        }
        return LogitsView{llama_get_logits_device_ptr(ctx_), n_vocab_, want_all ? n : 1};
    }
    const float* logits = want_all ? llama_get_logits(ctx_) : llama_get_logits_ith(ctx_, -1);
    return LogitsView{logits, n_vocab_, want_all ? n : 1};
}

const float* BackendLlama::get_logits_device_ptr() const {
    if (!ctx_) return nullptr;
    return llama_get_logits_device_ptr(ctx_);
}

int32_t BackendLlama::get_logits_device_id() const {
    if (!ctx_) return -1;
    return llama_get_logits_device_id(ctx_);
}

void* BackendLlama::get_logits_cuda_stream() const {
    if (!ctx_) return nullptr;
    return llama_get_logits_cuda_stream(ctx_);
}

int BackendLlama::get_logits_shards(std::vector<BackendLogitsShard>& out) const {
    out.clear();
    if (!ctx_) return 0;
    llama_logits_shard_view views[16];
    int32_t n = llama_get_logits_shards(ctx_, views, 16);
    if (n <= 0) return 0;
    out.reserve(n);
    for (int32_t i = 0; i < n; ++i) {
        BackendLogitsShard s;
        s.device_ptr   = views[i].device_ptr;
        s.device_id    = views[i].device_id;
        s.cuda_stream  = views[i].cuda_stream;
        s.vocab_offset = views[i].vocab_offset;
        s.vocab_count  = views[i].vocab_count;
        out.push_back(s);
    }
    return n;
}

void BackendLlama::set_skip_host_logits_copy(bool skip) {
    skip_host_logits_copy_ = skip;
    if (ctx_) {
        llama_set_skip_host_logits_copy(ctx_, skip);
    }
}

bool BackendLlama::kv_rm_range(int32_t p0, int32_t p1, int32_t seq_id) {
    if (!ctx_) return false;
    llama_memory_t mem = llama_get_memory(ctx_);
    return llama_memory_seq_rm(mem, seq_id, p0, p1);
}

bool BackendLlama::deltalog_configure(int32_t max_canvas_len, int32_t n_checkpoints) {
    return ctx_ ? llama_deltalog_configure(ctx_, max_canvas_len, n_checkpoints) : false;
}

void BackendLlama::deltalog_capture_prompt() {
    if (ctx_) llama_deltalog_capture_prompt(ctx_);
}

void BackendLlama::deltalog_prepare_blocks(const int32_t* block_starts, int32_t n_blocks, int32_t block_len) {
    if (ctx_) llama_deltalog_prepare_blocks(ctx_, block_starts, n_blocks, block_len);
}

void BackendLlama::deltalog_end_blocks() {
    if (ctx_) llama_deltalog_end_blocks(ctx_);
}

void BackendLlama::deltalog_invalidate_from(int32_t canvas_pos) {
    if (ctx_) llama_deltalog_invalidate_from(ctx_, canvas_pos);
}

int32_t BackendLlama::deltalog_max_tokens() const {
    return ctx_ ? llama_deltalog_max_tokens(ctx_) : 0;
}

bool BackendLlama::deltalog_advance_anchor(int32_t advance_tokens) {
    return ctx_ ? llama_deltalog_advance_anchor(ctx_, advance_tokens) : false;
}

void BackendLlama::kv_set_min_n_kv(uint32_t min_n_kv) {
    if (ctx_) llama_kv_set_min_n_kv(ctx_, min_n_kv);
}

LogitsView BackendLlama::eval_superpos(
    const int32_t* tok1,
    const int32_t* tok2,
    int32_t mask_id,
    const float* w1,
    const float* w2,
    const float* wm,
    int n,
    const int32_t* custom_pos,
    bool want_all,
    int32_t seq_id
) {
    if (n <= 0) return LogitsView{};
    if (!tok2 || !w1 || !w2 || !wm || mask_id < 0 || n_embd_inp_ < 5) {
        return eval_custom_pos(tok1, n, custom_pos, want_all, seq_id);
    }

    if (n > batch_capacity_) {
        llama_batch_free(batch_);
        batch_ = llama_batch_init(n, 0, 1);
        batch_capacity_ = n;
    }

    const size_t needed = static_cast<size_t>(n) * static_cast<size_t>(n_embd_inp_);
    if (superpos_embd_buf_.size() < needed) {
        superpos_embd_buf_.resize(needed, 0.0f);
    }

    for (int i = 0; i < n; ++i) {
        batch_.token[i] = tok1[i];
        batch_.pos[i] = custom_pos ? custom_pos[i] : i;
        batch_.n_seq_id[i] = 1;
        batch_.seq_id[i][0] = seq_id;
        batch_.logits[i] = (want_all || i == n - 1) ? 1 : 0;

        float* row = superpos_embd_buf_.data() + static_cast<size_t>(i) * n_embd_inp_;
        row[0] = static_cast<float>(tok2[i]);
        row[1] = static_cast<float>(mask_id);
        row[2] = w1[i];
        row[3] = w2[i];
        row[4] = wm[i];
        if (n_embd_inp_ >= 7) {
            row[5] = static_cast<float>(tok1[i]);
            row[6] = 0.0f;
        }
    }
    batch_.n_tokens = n;
    batch_.embd = superpos_embd_buf_.data();

    const int rc = llama_decode(ctx_, batch_);
    batch_.embd = nullptr;
    if (rc != 0) {
        throw std::runtime_error("llama_decode failed during eval_superpos");
    }

    if (skip_host_logits_copy_) {
        if (!llama_get_logits_cuda_stream(ctx_)) {
            llama_logits_shard_view tmp_s[4];
            if (llama_get_logits_shards(ctx_, tmp_s, 4) <= 0) {
                llama_synchronize(ctx_);
            }
        }
        return LogitsView{llama_get_logits_device_ptr(ctx_), n_vocab_, want_all ? n : 1};
    }
    const float* logits = want_all ? llama_get_logits(ctx_) : llama_get_logits_ith(ctx_, -1);
    return LogitsView{logits, n_vocab_, want_all ? n : 1};
}

LogitsView BackendLlama::eval_superpos_top4(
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
    bool want_all,
    int32_t seq_id
) {
    if (n <= 0) return LogitsView{};
    if (!tok2 || !tok3 || !tok4 || !w1 || !w2 || !w3 || !w4 || n_embd_inp_ < 7) {
        return eval_custom_pos(tok1, n, custom_pos, want_all, seq_id);
    }

    if (n > batch_capacity_) {
        llama_batch_free(batch_);
        batch_ = llama_batch_init(n, 0, 1);
        batch_capacity_ = n;
    }

    const size_t needed = static_cast<size_t>(n) * static_cast<size_t>(n_embd_inp_);
    if (superpos_embd_buf_.size() < needed) {
        superpos_embd_buf_.resize(needed, 0.0f);
    }

    for (int i = 0; i < n; ++i) {
        batch_.token[i] = tok1[i];
        batch_.pos[i] = custom_pos ? custom_pos[i] : i;
        batch_.n_seq_id[i] = 1;
        batch_.seq_id[i][0] = seq_id;
        batch_.logits[i] = (want_all || i == n - 1) ? 1 : 0;

        float* row = superpos_embd_buf_.data() + static_cast<size_t>(i) * n_embd_inp_;
        row[0] = static_cast<float>(tok2[i]);
        row[1] = static_cast<float>(tok3[i]);
        row[2] = w1[i];
        row[3] = w2[i];
        row[4] = w3[i];
        row[5] = static_cast<float>(tok4[i]);
        row[6] = w4[i];
    }
    batch_.n_tokens = n;
    batch_.embd = superpos_embd_buf_.data();

    const int rc = llama_decode(ctx_, batch_);
    batch_.embd = nullptr;
    if (rc != 0) {
        throw std::runtime_error("llama_decode failed during eval_superpos_top4");
    }

    if (skip_host_logits_copy_) {
        if (!llama_get_logits_cuda_stream(ctx_)) {
            llama_logits_shard_view tmp_s[4];
            if (llama_get_logits_shards(ctx_, tmp_s, 4) <= 0) {
                llama_synchronize(ctx_);
            }
        }
        return LogitsView{llama_get_logits_device_ptr(ctx_), n_vocab_, want_all ? n : 1};
    }
    const float* logits = want_all ? llama_get_logits(ctx_) : llama_get_logits_ith(ctx_, -1);
    return LogitsView{logits, n_vocab_, want_all ? n : 1};
}

const float* BackendLlama::get_logits_ith(int32_t i) const {
    if (!ctx_) return nullptr;
    return llama_get_logits_ith(ctx_, i);
}

bool BackendLlama::set_sampler(int32_t seq_id, void* sampler) {
    if (!ctx_) return false;
    last_sampled_token_ = -1;
    bool ok = llama_set_sampler(ctx_, seq_id, static_cast<llama_sampler*>(sampler));
    gpu_sampler_active_ = ok && (sampler != nullptr);
    return ok;
}

int32_t BackendLlama::get_sampled_token(int32_t idx) const {
    if (!ctx_) return -1;
    return llama_get_sampled_token_ith(ctx_, idx);
}

void BackendLlama::kv_truncate(int pos, int32_t seq_id) {
    if (!ctx_ || !supports_kv_truncate()) return;
    llama_memory_t mem = llama_get_memory(ctx_);
    llama_memory_seq_rm(mem, seq_id, pos, -1);
}

void BackendLlama::kv_clear(int32_t seq_id) {
    if (!ctx_) return;
    llama_memory_t mem = llama_get_memory(ctx_);
    if (seq_id < 0) {
        llama_memory_clear(mem, true);
    } else {
        llama_memory_seq_rm(mem, seq_id, 0, -1);
    }
}

void BackendLlama::kv_shift(int32_t seq_id, int32_t p0, int32_t p1, int32_t delta) {
    if (!ctx_) return;
    llama_memory_t mem = llama_get_memory(ctx_);
    llama_memory_seq_add(mem, seq_id, p0, p1, delta);
}

void BackendLlama::kv_cp(int32_t src_seq, int32_t dst_seq, int32_t p0, int32_t p1) {
    if (!ctx_) return;
    llama_memory_t mem = llama_get_memory(ctx_);
    llama_memory_seq_cp(mem, src_seq, dst_seq, p0, p1);
}

bool BackendLlama::apply_lora_adapters(const std::vector<std::pair<std::string, float>>& adapters) {
    if (!model_ || !ctx_) return false;

    for (const auto& ad : adapters) {
        bool found = false;
        for (const auto& loaded : loaded_adapters_) {
            if (loaded.second == ad.first) {
                found = true;
                break;
            }
        }
        if (!found) {
            llama_adapter_lora* lora = llama_adapter_lora_init(model_, ad.first.c_str());
            if (lora) {
                loaded_adapters_.emplace_back(lora, ad.first);
            }
        }
    }

    std::vector<llama_adapter_lora*> ad_ptrs;
    std::vector<float> ad_scales;
    for (const auto& ad : adapters) {
        for (const auto& loaded : loaded_adapters_) {
            if (loaded.second == ad.first) {
                ad_ptrs.push_back(loaded.first);
                ad_scales.push_back(ad.second);
                break;
            }
        }
    }

    active_loras_ = adapters;
    if (ad_ptrs.empty()) {
        return llama_set_adapters_lora(ctx_, nullptr, 0, nullptr) == 0;
    }
    return llama_set_adapters_lora(ctx_, ad_ptrs.data(), ad_ptrs.size(), ad_scales.data()) == 0;
}

bool BackendLlama::clear_lora_adapters() {
    active_loras_.clear();
    if (!ctx_) return false;
    return llama_set_adapters_lora(ctx_, nullptr, 0, nullptr) == 0;
}

std::vector<std::pair<std::string, float>> BackendLlama::get_lora_adapters() const {
    return active_loras_;
}

bool BackendLlama::save_prompt_cache(const std::string& path, const std::vector<int32_t>& tokens) {
    if (!ctx_ || path.empty() || tokens.empty()) return false;
    return llama_state_save_file(ctx_, path.c_str(), reinterpret_cast<const llama_token*>(tokens.data()), tokens.size());
}

bool BackendLlama::load_prompt_cache(const std::string& path, std::vector<int32_t>& tokens) {
    if (!ctx_ || path.empty()) return false;
    size_t count_out = 0;
    std::vector<llama_token> buf(n_ctx_);
    if (!llama_state_load_file(ctx_, path.c_str(), buf.data(), buf.size(), &count_out)) {
        return false;
    }
    tokens.assign(buf.begin(), buf.begin() + count_out);
    return true;
}

void BackendLlama::set_embeddings(bool enable) {
    if (ctx_) {
        llama_set_embeddings(ctx_, enable);
    }
}

bool BackendLlama::uses_mrope() const {
    if (!model_) return false;
    const auto rt = llama_model_rope_type(model_);
    return rt == LLAMA_ROPE_TYPE_MROPE || rt == LLAMA_ROPE_TYPE_IMROPE;
}

LogitsView BackendLlama::last_logits_view() const {
    if (!ctx_) return LogitsView{};
    if (skip_host_logits_copy_) {
        if (!llama_get_logits_cuda_stream(ctx_)) {
            llama_logits_shard_view tmp_s[4];
            if (llama_get_logits_shards(ctx_, tmp_s, 4) <= 0) {
                llama_synchronize(ctx_);
            }
        }
        return LogitsView{llama_get_logits_device_ptr(ctx_), n_vocab_, 1};
    }
    const float* row = llama_get_logits_ith(ctx_, -1);
    return row ? LogitsView{row, n_vocab_, 1} : LogitsView{};
}

bool BackendLlama::eval_embd(
    const float* embd,
    int n_tokens,
    int n_embd_dim,
    int pos0,
    bool non_causal,
    int32_t seq_id,
    const int32_t* mrope_pos,
    bool want_logits
) {
    if (!ctx_ || !embd || n_tokens <= 0 || n_embd_dim <= 0) return false;

    const int chunk_cap = std::max(1, batch_capacity_);
    if (non_causal) {
        llama_set_causal_attn(ctx_, false);
    }

    const int pos_mult = (mrope_pos && uses_mrope()) ? 4 : 1;
    bool ok = true;

    for (int offset = 0; offset < n_tokens; offset += chunk_cap) {
        const int cur_n = std::min(chunk_cap, n_tokens - offset);
        const bool is_last_chunk = (offset + cur_n == n_tokens);

        llama_batch b = llama_batch_init(cur_n, n_embd_dim, 1);
        std::memcpy(
            b.embd,
            embd + static_cast<size_t>(offset) * static_cast<size_t>(n_embd_dim),
            static_cast<size_t>(cur_n) * static_cast<size_t>(n_embd_dim) * sizeof(float)
        );
        b.n_tokens = cur_n;

        std::vector<llama_pos> planar_mpos;
        llama_pos* orig_pos = b.pos;
        if (pos_mult == 4) {
            planar_mpos.resize(static_cast<size_t>(cur_n) * 4);
            for (int d = 0; d < 4; ++d) {
                for (int k = 0; k < cur_n; ++k) {
                    planar_mpos[static_cast<size_t>(d) * cur_n + k] =
                        mrope_pos[static_cast<size_t>(d) * n_tokens + offset + k];
                }
            }
            b.pos = planar_mpos.data();
        } else {
            for (int k = 0; k < cur_n; ++k) {
                b.pos[k] = pos0 + offset + k;
            }
        }

        for (int k = 0; k < cur_n; ++k) {
            b.n_seq_id[k] = 1;
            b.seq_id[k][0] = seq_id;
            b.logits[k] = (want_logits && is_last_chunk && k == cur_n - 1) ? 1 : 0;
        }

        const int rc = llama_decode(ctx_, b);
        b.pos = orig_pos;
        llama_batch_free(b);
        if (rc != 0) {
            ok = false;
            break;
        }
    }

    if (non_causal) {
        llama_set_causal_attn(ctx_, true);
    }
    return ok;
}

std::vector<float> BackendLlama::get_embeddings_seq(int32_t seq_id) const {
    if (!ctx_) return {};
    const float* embd = llama_get_embeddings_seq(ctx_, seq_id);
    if (!embd) {
        embd = llama_get_embeddings_ith(ctx_, -1);
    }
    if (!embd) {
        embd = llama_get_embeddings(ctx_);
    }
    if (!embd || n_embd_ <= 0) {
        if (n_embd_ > 0) {
            std::vector<float> fallback(n_embd_, 1.0f / std::sqrt(static_cast<float>(n_embd_)));
            return fallback;
        }
        return {};
    }
    std::vector<float> res(embd, embd + n_embd_);
    double sum = 0.0;
    for (float v : res) sum += static_cast<double>(v) * v;
    if (sum > 0.0) {
        float norm = static_cast<float>(std::sqrt(sum));
        for (float& v : res) v /= norm;
    }
    return res;
}

bool BackendLlama::has_mtp() const {
    return ctx_ != nullptr && mtp_ctx_ != nullptr && mtp_enabled_ && mtp_nextn_ > 0;
}

int BackendLlama::nextn_layers() const {
    return model_ ? llama_model_n_layer_nextn(model_) : 0;
}

bool BackendLlama::predict_nextn(
    int32_t last_token,
    int32_t pos,
    int k_steps,
    std::vector<int32_t>& out_tokens,
    std::vector<float>& out_probs,
    int32_t seq_id
) {
    out_tokens.clear();
    out_probs.clear();
    if (!has_mtp() || k_steps <= 0 || n_embd_ <= 0) return false;

    const float* h_tgt = llama_get_embeddings_nextn_ith(ctx_, -1);
    if (!h_tgt) return false;

    const int steps = std::min(k_steps, mtp_nextn_);
    llama_memory_t mem_mtp = llama_get_memory(mtp_ctx_);
    llama_memory_seq_rm(mem_mtp, seq_id, pos, -1);

    std::vector<float> cur_h(h_tgt, h_tgt + n_embd_);
    int32_t cur_tok = last_token;
    llama_set_embeddings_nextn(mtp_ctx_, true, true);

    bool ok = true;
    for (int head = 0; head < steps; ++head) {
        llama_set_nextn_layer_offset(mtp_ctx_, head);

        llama_batch b = llama_batch_init(1, n_embd_, 1);
        llama_token tok_val = cur_tok;
        llama_token* orig_tok = b.token;
        b.token = &tok_val;
        std::memcpy(b.embd, cur_h.data(), static_cast<size_t>(n_embd_) * sizeof(float));
        b.pos[0] = pos + head;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = seq_id;
        b.logits[0] = 1;
        b.n_tokens = 1;

        const int rc = llama_decode(mtp_ctx_, b);
        b.token = orig_tok;
        llama_batch_free(b);
        if (rc != 0) {
            ok = false;
            break;
        }

        const float* logits = llama_get_logits_ith(mtp_ctx_, 0);
        if (!logits) {
            ok = false;
            break;
        }
        kernels::LogitsReduction4 red{};
        kernels::reduce_logits_cpu_top4(logits, static_cast<size_t>(n_vocab_), 1, &red);
        if (red.tok[0] < 0) break;

        out_tokens.push_back(red.tok[0]);
        out_probs.push_back(red.prob[0]);
        cur_tok = red.tok[0];

        if (head + 1 < steps) {
            const float* next_h = llama_get_embeddings_nextn_ith(mtp_ctx_, 0);
            if (!next_h) break;
            std::memcpy(cur_h.data(), next_h, static_cast<size_t>(n_embd_) * sizeof(float));
        }
    }

    llama_set_nextn_layer_offset(mtp_ctx_, 0);
    return ok && !out_tokens.empty();
}

} // namespace diffusion

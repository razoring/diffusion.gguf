#include "backend_llama.h"
#include "common.h"
#include "kernels/reduce_logits.h"
#include "llama-ext.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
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
    static const bool allow_debug = (std::getenv("GGML_SCHED_DEBUG") != nullptr);
    if (level < (allow_debug ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_INFO)) {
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
    mparams.ple_path = config.ple_path.empty() ? nullptr : config.ple_path.c_str();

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
            static std::deque<std::string> ncmoe_patterns;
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
                    static std::deque<std::string> spec_patterns;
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
    n_embd_out_ = llama_model_n_embd_out(model_);
    if (n_embd_out_ <= 0) n_embd_out_ = n_embd_;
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
    const bool is_recr_hybrid = llama_model_is_recurrent(model_) || llama_model_is_hybrid(model_);
    cparams.n_seq_max = config.n_seq_max > 0 ? config.n_seq_max : 1;
    cparams.n_rs_seq = is_recr_hybrid ? config.n_rs_seq : 0;
    if (config.enable_spec_tree && (!is_recr_hybrid || cparams.n_rs_seq > 0)) {
        cparams.n_seq_max = std::max<uint32_t>(cparams.n_seq_max, is_recr_hybrid ? 2u : 8u);
        cparams.kv_unified = true;
    }
    tree_verify_supported_ = cparams.kv_unified &&
        (is_recr_hybrid ? (cparams.n_rs_seq > 0 && cparams.n_seq_max >= 2u) : (cparams.n_seq_max >= 8u));
    batch_n_seq_max_ = static_cast<int32_t>(cparams.n_seq_max);
    cparams.deltalog_max_blocks = (is_recr_hybrid && cparams.n_rs_seq == 0) ? 4 : 0;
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
    marlin_repacked_ = llama_repack_marlin_weights(ctx_, &repack_ms);
    if (marlin_repacked_ > 0) {
        fprintf(stderr, "[marlin] in-VRAM repacked %d weight shards in %.1f ms (0 MB net VRAM)\n",
                marlin_repacked_, repack_ms);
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
    {
        char arch_buf[64] = {};
        if (llama_model_meta_val_str(model_, "general.architecture", arch_buf, sizeof(arch_buf)) > 0 &&
            std::string(arch_buf) == "qwen4exp") {
            cond_graph_loop_mode_ = 0;
        }
    }
    graph_burst_iters_ = (config.cuda_tuning.struct_size > 0 && config.cuda_tuning.graph_burst_iters > 0)
        ? config.cuda_tuning.graph_burst_iters
        : 8;

    // Strictly opt-in MTP / NextN auxiliary head initialization (OFF by default)
    mtp_enabled_ = false;
    mtp_mem_shared_ = false;
    mtp_chain_heads_ = false;
    mtp_model_layers_ = 0;
    mtp_nextn_ = 0;
    if (config.enable_mtp && model_) {
        const int32_t model_nextn = llama_model_n_layer_nextn(model_);
        if (model_nextn > 0) {
            llama_context_params mtp_cparams = cparams;
            mtp_cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            mtp_cparams.n_seq_max = std::max<uint32_t>(1, config.n_seq_max > 0 ? config.n_seq_max : 1);
            mtp_cparams.n_batch = std::min(std::max(64, config.n_ubatch), 512);
            mtp_cparams.n_ubatch = mtp_cparams.n_batch;
            mtp_cparams.deltalog_max_blocks = 0;
            mtp_cparams.mtp_vocab_limit = std::max(0, config.mtp_vocab_limit);
            mtp_cparams.n_outputs_max = 16;
            mtp_ctx_ = llama_init_from_model(model_, mtp_cparams);
            if (mtp_h_dev_buf_) {
        ggml_backend_buffer_free(mtp_h_dev_buf_);
        mtp_h_dev_buf_ = nullptr;
    }
    if (mtp_h_ggml_ctx_) {
        ggml_free(mtp_h_ggml_ctx_);
        mtp_h_ggml_ctx_ = nullptr;
        d_mtp_h_ = nullptr;
    }
    if (mtp_ctx_) {
                llama_set_embeddings_nextn(ctx_, true, false);
                llama_set_embeddings_nextn(mtp_ctx_, true, true);
                mtp_enabled_ = true;
                mtp_model_layers_ = model_nextn;
                mtp_mem_shared_ = (llama_get_ctx_other(mtp_ctx_) == ctx_);
                mtp_chain_heads_ = (model_nextn > 1 && !mtp_mem_shared_);
                // Chained multi-head MTP caps at trained heads; single-head MTP (Qwen3.5/3.6) supports iterative rollout!
                mtp_nextn_ = mtp_chain_heads_
                    ? ((config.nextn > 0) ? std::min(config.nextn, model_nextn) : model_nextn)
                    : ((config.nextn > 0) ? config.nextn : std::max(1, model_nextn));

                // Pre-allocate persistent dual token+embd batch (zero heap alloc per rollout/sync)
                mtp_batch_cap_ = mtp_cparams.n_batch;
                mtp_batch_ = llama_batch_init(mtp_batch_cap_, n_embd_out_, 1);
                mtp_batch_.token = static_cast<llama_token*>(std::malloc(sizeof(llama_token) * static_cast<size_t>(mtp_batch_cap_)));
                mtp_batch_initialized_ = (mtp_batch_.token != nullptr);
                mtp_cur_h_.resize(static_cast<size_t>(n_embd_out_), 0.0f);
                if (mtp_chain_heads_) {
                    mtp_chain_h_.reserve(static_cast<size_t>(mtp_nextn_ + 1) * static_cast<size_t>(n_embd_out_));
                }
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
                if (config.n_gpu_layers > 0 && kernels::has_gpu_reduction()) {
                    llama_set_skip_host_logits_copy(mtp_ctx_, true);
                }
#endif
                // Allocate tiny device-resident h_nextn staging buffer for zero-PCIe GPU->GPU handoff.
                if (config.n_gpu_layers > 0 && !mtp_chain_heads_ && n_embd_out_ > 0) {
                    mtp_h_backend_ = llama_get_nextn_h_backend(mtp_ctx_);
                    if (mtp_h_backend_) {
                        constexpr int32_t kStageRows = 32;
                        ggml_init_params gip{};
                        gip.mem_size   = ggml_tensor_overhead() * 4;
                        gip.mem_buffer = nullptr;
                        gip.no_alloc   = true;
                        mtp_h_ggml_ctx_ = ggml_init(gip);
                        if (mtp_h_ggml_ctx_) {
                            d_mtp_h_ = ggml_new_tensor_2d(mtp_h_ggml_ctx_, GGML_TYPE_F32, n_embd_out_, kStageRows);
                            mtp_h_dev_buf_ = ggml_backend_alloc_ctx_tensors(mtp_h_ggml_ctx_, mtp_h_backend_);
                            if (mtp_h_dev_buf_ && d_mtp_h_ && d_mtp_h_->data) {
                                mtp_gpu_h_cap_ = kStageRows;
                            } else {
                                if (mtp_h_dev_buf_) { ggml_backend_buffer_free(mtp_h_dev_buf_); mtp_h_dev_buf_ = nullptr; }
                                ggml_free(mtp_h_ggml_ctx_);
                                mtp_h_ggml_ctx_ = nullptr;
                                d_mtp_h_ = nullptr;
                                mtp_h_backend_ = nullptr;
                            }
                        }
                    }
                }
                fprintf(stderr, "[mtp] Enabled NextN self-speculative heads (model_layers=%d, rollout=%d, mode=%s, gpu_h=%s)\n",
                        mtp_model_layers_, mtp_nextn_,
                        mtp_mem_shared_ ? "shared-kv" : (mtp_chain_heads_ ? "chained" : "iterative"),
                        (d_mtp_h_ != nullptr) ? "ready" : "host");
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
    if (mtp_batch_initialized_) {
        if (mtp_batch_.token) {
            std::free(mtp_batch_.token);
            mtp_batch_.token = nullptr;
        }
        llama_batch_free(mtp_batch_);
        mtp_batch_initialized_ = false;
    }
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
    if (mtp_logits_cuda_ws_) {
        kernels::reduce_logits_cuda_workspace_destroy(mtp_logits_cuda_ws_);
        mtp_logits_cuda_ws_ = nullptr;
    }
#endif
    if (mtp_h_dev_buf_) {
        ggml_backend_buffer_free(mtp_h_dev_buf_);
        mtp_h_dev_buf_ = nullptr;
    }
    if (mtp_h_ggml_ctx_) {
        ggml_free(mtp_h_ggml_ctx_);
        mtp_h_ggml_ctx_ = nullptr;
        d_mtp_h_ = nullptr;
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
                last_decode_n_tokens_ = cur_n;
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
    last_decode_n_tokens_ = n;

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

LogitsView BackendLlama::eval_tree(
    const int32_t* tokens,
    const int32_t* pos,
    const int32_t* const* seq_ids,
    const int32_t* n_seq_ids,
    int n_nodes,
    bool want_all
) {
    if (!tokens || !pos || !seq_ids || !n_seq_ids || n_nodes <= 0) {
        return LogitsView{};
    }
    if (n_nodes > batch_capacity_) {
        llama_batch_free(batch_);
        batch_ = llama_batch_init(n_nodes, 0, batch_n_seq_max_);
        batch_capacity_ = n_nodes;
    }
    for (int i = 0; i < n_nodes; ++i) {
        batch_.token[i] = tokens[i];
        batch_.pos[i]   = pos[i];
        const int ns    = std::min(n_seq_ids[i], batch_n_seq_max_);
        batch_.n_seq_id[i] = ns;
        for (int s = 0; s < ns; ++s) {
            batch_.seq_id[i][s] = seq_ids[i][s];
        }
        batch_.logits[i] = (want_all || i == n_nodes - 1) ? 1 : 0;
    }
    batch_.n_tokens = n_nodes;

    if (llama_decode(ctx_, batch_) != 0) {
        throw std::runtime_error("llama_decode failed during tree verification");
    }
    last_decode_n_tokens_ = n_nodes;

    if (skip_host_logits_copy_) {
        if (!llama_get_logits_cuda_stream(ctx_)) {
            llama_synchronize(ctx_);
        }
        return LogitsView{llama_get_logits_device_ptr(ctx_), n_vocab_, want_all ? n_nodes : 1};
    }
    const float* logits = want_all ? llama_get_logits(ctx_) : llama_get_logits_ith(ctx_, -1);
    if (!logits) {
        throw std::runtime_error("Failed to get output logits after tree verification");
    }
    return LogitsView{logits, n_vocab_, want_all ? n_nodes : 1};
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
    last_decode_n_tokens_ = n;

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
    last_decode_n_tokens_ = n;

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
    last_decode_n_tokens_ = n;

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
    last_decode_n_tokens_ = n;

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
        last_decode_n_tokens_ = cur_n;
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
    return ctx_ != nullptr && mtp_ctx_ != nullptr && mtp_enabled_ && mtp_nextn_ > 0 && mtp_batch_initialized_;
}

int BackendLlama::nextn_layers() const {
    return model_ ? llama_model_n_layer_nextn(model_) : 0;
}

void BackendLlama::mtp_reset(int32_t seq_id) {
    if (!has_mtp()) return;
    if (!mtp_mem_shared_) {
        llama_memory_t mem_mtp = llama_get_memory(mtp_ctx_);
        if (seq_id < 0) {
            llama_memory_clear(mem_mtp, true);
        } else {
            llama_memory_seq_rm(mem_mtp, seq_id, 0, -1);
        }
    }
    if (seq_id < 0) {
        mtp_pending_h_.clear();
        mtp_pending_valid_.clear();
        mtp_kv_synced_pos_.clear();
    } else {
        mtp_pending_h_[seq_id].assign(static_cast<size_t>(std::max(1, n_embd_out_)), 0.0f);
        mtp_pending_valid_[seq_id] = false;
        mtp_kv_synced_pos_[seq_id] = 0;
    }
    // Re-enable host nextn copy during next prompt prefill; mtp_sync_prefix re-probes GPU->GPU handoff.
    mtp_gpu_h_active_ = false;
    if (ctx_)     llama_set_skip_host_nextn_copy(ctx_, false);
    if (mtp_ctx_) llama_set_skip_host_nextn_copy(mtp_ctx_, false);
}

bool BackendLlama::mtp_sync_prefix(
    const int32_t* toks,
    const int32_t* pos,
    int n_tokens,
    int32_t seq_id
) {
    if (!has_mtp() || !toks || !pos || n_tokens <= 0 || n_embd_out_ <= 0 || last_decode_n_tokens_ <= 0) return false;

    const float* h_tgt_base = llama_get_embeddings_nextn(ctx_);
    if (!h_tgt_base) {
        return false;
    }

    if (n_tokens > last_decode_n_tokens_) {
        const int skip = n_tokens - last_decode_n_tokens_;
        toks += skip;
        pos += skip;
        n_tokens = last_decode_n_tokens_;
    }

    auto& pend = mtp_pending_h_[seq_id];
    if (pend.size() != static_cast<size_t>(n_embd_out_)) {
        pend.assign(static_cast<size_t>(n_embd_out_), 0.0f);
    }
    const size_t row_bytes = static_cast<size_t>(n_embd_out_) * sizeof(float);

    if (!mtp_mem_shared_) {
        llama_memory_t mem_mtp = llama_get_memory(mtp_ctx_);
        const int32_t first_pos = pos[0];
        llama_memory_seq_rm(mem_mtp, seq_id, first_pos, -1);

        // Pad MTP KV window in 256-token buckets for ggml CUDA Graph stability
        const uint32_t req_kv = static_cast<uint32_t>(
            std::min(n_ctx_, ((pos[n_tokens - 1] + 16 + 255) / 256) * 256));
        if (req_kv > mtp_min_n_kv_) {
            mtp_min_n_kv_ = req_kv;
            llama_kv_set_min_n_kv(mtp_ctx_, mtp_min_n_kv_);
        }

        // Feed shifted (h_{p-1}, x_p) pairs in chunks of mtp_batch_cap_ to populate MTP KV cache
        const int n_heads = mtp_chain_heads_ ? mtp_model_layers_ : 1;
        for (int head = 0; head < n_heads; ++head) {
            if (mtp_chain_heads_) {
                llama_memory_seq_rm(mem_mtp, seq_id, first_pos, -1);
                llama_set_nextn_layer_offset(mtp_ctx_, head);
            }
            std::vector<float> carry = pend;
            for (int off = 0; off < n_tokens; off += mtp_batch_cap_) {
                const int cur_n = std::min(mtp_batch_cap_, n_tokens - off);
                for (int i = 0; i < cur_n; ++i) {
                    const int idx = off + i;
                    mtp_batch_.token[i]    = toks[idx];
                    mtp_batch_.pos[i]      = pos[idx];
                    mtp_batch_.n_seq_id[i] = 1;
                    mtp_batch_.seq_id[i][0]= seq_id;
                    mtp_batch_.logits[i]   = 0;
                    const float* h_src = (idx == 0)
                        ? carry.data()
                        : (h_tgt_base + static_cast<size_t>(idx - 1) * static_cast<size_t>(n_embd_out_));
                    std::memcpy(mtp_batch_.embd + static_cast<size_t>(i) * static_cast<size_t>(n_embd_out_),
                                h_src, row_bytes);
                }
                mtp_batch_.n_tokens = cur_n;
                if (llama_decode(mtp_ctx_, mtp_batch_) != 0) {
                    if (mtp_chain_heads_) llama_set_nextn_layer_offset(mtp_ctx_, 0);
                    return false;
                }
            }
        }
        if (mtp_chain_heads_) {
            llama_set_nextn_layer_offset(mtp_ctx_, 0);
        }
    }

    // Stash last hidden state h_{last} for pairing with the next frontier anchor token
    const float* h_last = h_tgt_base + static_cast<size_t>(n_tokens - 1) * static_cast<size_t>(n_embd_out_);
    std::memcpy(pend.data(), h_last, row_bytes);
    mtp_pending_valid_[seq_id] = true;
    mtp_kv_synced_pos_[seq_id] = pos[n_tokens - 1] + 1;

    // Self-probe GPU->GPU h_nextn handoff once after prefill so decode can skip host h copies
    if (d_mtp_h_ && mtp_h_backend_ && !mtp_chain_heads_) {
        if (llama_copy_nextn_h_to_tensor(ctx_, mtp_h_backend_, d_mtp_h_, n_tokens - 1, 0, 1)) {
            mtp_gpu_h_active_ = true;
            llama_set_skip_host_nextn_copy(ctx_, true);
            llama_set_skip_host_nextn_copy(mtp_ctx_, true);
        } else {
            mtp_gpu_h_active_ = false;
            llama_set_skip_host_nextn_copy(ctx_, false);
            llama_set_skip_host_nextn_copy(mtp_ctx_, false);
        }
    }
    return true;
}

bool BackendLlama::mtp_sync_and_draft_lattice(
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
    int32_t seq_id
) {
    out_lattice.clear();
    if (!has_mtp() || k_steps <= 0 || n_embd_out_ <= 0) return false;
    if (n_accepted < 0) n_accepted = 0;

    // Chained multi-head MTP (Step3.5 / HY-V3) uses existing host sync + chain path
    if (mtp_chain_heads_) {
        if (use_target_h_from_last_eval && n_accepted > 0 && accepted_drafts) {
            std::vector<int32_t> sync_pos(static_cast<size_t>(n_accepted));
            for (int i = 0; i < n_accepted; ++i) sync_pos[i] = first_draft_pos + i;
            mtp_sync_prefix(accepted_drafts, sync_pos.data(), n_accepted, seq_id);
        }
        return predict_nextn_lattice(bonus_token, first_draft_pos + n_accepted, k_steps, p_min, margin_min, out_lattice, seq_id);
    }

    const int steps = std::min(k_steps, 16);
    if (steps <= 0) return false;

    const size_t row_bytes = static_cast<size_t>(n_embd_out_) * sizeof(float);
    llama_memory_t mem_mtp = llama_get_memory(mtp_ctx_);

    // Helper: reduce the single active logit row of mtp_ctx_ on GPU (or CPU fallback)
    auto reduce_mtp_row = [&](int eval_row, kernels::LogitsReduction4& red) -> bool {
        bool reduced_on_gpu = false;
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
        if (kernels::has_gpu_reduction()) {
            llama_logits_shard_view shard_views[16];
            const int32_t n_shards = llama_get_logits_shards(mtp_ctx_, shard_views, 16);
            if (n_shards > 0) {
                if (!mtp_logits_cuda_ws_) {
                    mtp_logits_cuda_ws_ = kernels::reduce_logits_cuda_workspace_create();
                }
                if (mtp_logits_cuda_ws_) {
                    kernels::LogitsShardInput inputs[16];
                    size_t mtp_shard_vocab = 0;
                    for (int32_t s = 0; s < n_shards; ++s) {
                        inputs[s].d_logits      = shard_views[s].device_ptr;
                        inputs[s].n_vocab_shard = static_cast<size_t>(shard_views[s].vocab_count);
                        inputs[s].vocab_offset  = shard_views[s].vocab_offset;
                        inputs[s].device_id     = shard_views[s].device_id;
                        inputs[s].cuda_stream   = shard_views[s].cuda_stream;
                        mtp_shard_vocab        += inputs[s].n_vocab_shard;
                    }
                    kernels::reduce_logits_cuda_shards_to_host(
                        mtp_logits_cuda_ws_, inputs, static_cast<size_t>(n_shards),
                        1, mtp_shard_vocab > 0 ? mtp_shard_vocab : static_cast<size_t>(n_vocab_), &red);
                    reduced_on_gpu = true;
                }
            }
            if (!reduced_on_gpu) {
                const float* d_logits = llama_get_logits_device_ptr(mtp_ctx_);
                const int32_t dev_id  = llama_get_logits_device_id(mtp_ctx_);
                const int32_t v_cnt   = llama_get_logits_vocab_count(mtp_ctx_);
                const size_t mtp_v    = v_cnt > 0 ? static_cast<size_t>(v_cnt) : static_cast<size_t>(n_vocab_);
                if (d_logits != nullptr && dev_id >= 0) {
                    if (!mtp_logits_cuda_ws_) {
                        mtp_logits_cuda_ws_ = kernels::reduce_logits_cuda_workspace_create();
                    }
                    if (mtp_logits_cuda_ws_) {
                        kernels::reduce_logits_cuda_top4_to_host(
                            mtp_logits_cuda_ws_, d_logits, mtp_v, 1,
                            &red, dev_id, llama_get_logits_cuda_stream(mtp_ctx_));
                        reduced_on_gpu = true;
                    }
                }
            }
        }
#endif
        if (!reduced_on_gpu) {
            const float* logits = llama_get_logits_ith(mtp_ctx_, eval_row);
            if (!logits) return false;
            const int32_t v_cnt = llama_get_logits_vocab_count(mtp_ctx_);
            const size_t mtp_v  = v_cnt > 0 ? static_cast<size_t>(v_cnt) : static_cast<size_t>(n_vocab_);
            kernels::reduce_logits_cpu_top4(logits, mtp_v, 1, &red);
        }
        return red.tok[0] >= 0;
    };

    // Fused step 0:
    // - If use_target_h_from_last_eval && !mtp_mem_shared_: feed [accepted_drafts[0..a-1], bonus_token]
    //   at [first_draft_pos .. first_draft_pos + a] paired with h_tgt[0..a] in ONE pass (logits only on last row).
    // - If use_target_h_from_last_eval && mtp_mem_shared_: feed 1 token (h_tgt[a], bonus_token) at first_draft_pos + a.
    // - If !use_target_h_from_last_eval: post-prefill anchor (h_stashed, bonus_token) at first_draft_pos.
    const int n_fused = (use_target_h_from_last_eval && !mtp_mem_shared_) ? (n_accepted + 1) : 1;
    const int32_t anchor_pos = use_target_h_from_last_eval ? (first_draft_pos + n_accepted) : first_draft_pos;

    if (n_fused > mtp_batch_cap_) return false;

    if (!mtp_mem_shared_) {
        const int32_t rm_from = use_target_h_from_last_eval ? first_draft_pos : anchor_pos;
        llama_memory_seq_rm(mem_mtp, seq_id, rm_from, -1);
        const uint32_t req_kv = static_cast<uint32_t>(
            std::min(n_ctx_, ((anchor_pos + steps + 16 + 255) / 256) * 256));
        if (req_kv > mtp_min_n_kv_) {
            mtp_min_n_kv_ = req_kv;
            llama_kv_set_min_n_kv(mtp_ctx_, mtp_min_n_kv_);
        }
    }

    if (n_fused > 1) {
        for (int i = 0; i < n_accepted; ++i) {
            mtp_batch_.token[i]     = accepted_drafts[i];
            mtp_batch_.pos[i]       = first_draft_pos + i;
            mtp_batch_.n_seq_id[i]  = 1;
            mtp_batch_.seq_id[i][0] = seq_id;
            mtp_batch_.logits[i]    = 0;
        }
        mtp_batch_.token[n_accepted]     = bonus_token;
        mtp_batch_.pos[n_accepted]       = anchor_pos;
        mtp_batch_.n_seq_id[n_accepted]  = 1;
        mtp_batch_.seq_id[n_accepted][0] = seq_id;
        mtp_batch_.logits[n_accepted]    = 1;
    } else {
        mtp_batch_.token[0]     = bonus_token;
        mtp_batch_.pos[0]       = anchor_pos;
        mtp_batch_.n_seq_id[0]  = 1;
        mtp_batch_.seq_id[0][0] = seq_id;
        mtp_batch_.logits[0]    = 1;
    }
    mtp_batch_.n_tokens = n_fused;

    bool use_gpu_h = mtp_gpu_h_active_ && d_mtp_h_ && mtp_h_backend_ && (n_fused <= mtp_gpu_h_cap_);
    if (use_gpu_h && use_target_h_from_last_eval) {
        const int64_t src_off = mtp_mem_shared_ ? n_accepted : 0;
        if (!llama_copy_nextn_h_to_tensor(ctx_, mtp_h_backend_, d_mtp_h_, src_off, 0, n_fused)) {
            use_gpu_h = false;
        }
    }

    if (use_gpu_h) {
        llama_set_nextn_h_device_input(mtp_ctx_, mtp_h_backend_, d_mtp_h_, 0);
        llama_batch dev_batch = mtp_batch_;
        dev_batch.embd = nullptr;
        if (llama_decode(mtp_ctx_, dev_batch) != 0) {
            return false;
        }
    } else {
        if (use_target_h_from_last_eval) {
            const float* h_tgt = llama_get_embeddings_nextn(ctx_);
            if (!h_tgt) return false;
            const int64_t src_off = mtp_mem_shared_ ? n_accepted : 0;
            std::memcpy(mtp_batch_.embd,
                        h_tgt + static_cast<size_t>(src_off) * static_cast<size_t>(n_embd_out_),
                        static_cast<size_t>(n_fused) * row_bytes);
        } else {
            const float* h_init = nullptr;
            auto it_v = mtp_pending_valid_.find(seq_id);
            if (it_v != mtp_pending_valid_.end() && it_v->second) {
                auto it_h = mtp_pending_h_.find(seq_id);
                if (it_h != mtp_pending_h_.end() && it_h->second.size() == static_cast<size_t>(n_embd_out_)) {
                    h_init = it_h->second.data();
                }
            }
            if (!h_init) h_init = llama_get_embeddings_nextn_ith(ctx_, -1);
            if (!h_init) return false;
            std::memcpy(mtp_batch_.embd, h_init, row_bytes);
        }
        if (llama_decode(mtp_ctx_, mtp_batch_) != 0) {
            return false;
        }
    }

    out_lattice.reserve(static_cast<size_t>(steps));
    kernels::LogitsReduction4 red{};
    if (!reduce_mtp_row(n_fused - 1, red)) {
        return false;
    }

    auto make_cand = [](const kernels::LogitsReduction4& r) {
        DraftSlotCandidate c;
        for (int j = 0; j < 4; ++j) {
            c.tok[j]  = (r.tok[j] >= 0) ? r.tok[j] : r.tok[0];
            c.prob[j] = r.prob[j];
        }
        c.entropy = r.entropy_estimate;
        c.margin  = std::max(0.0f, c.prob[0] - c.prob[1]);
        return c;
    };

    DraftSlotCandidate cand = make_cand(red);
    out_lattice.push_back(cand);
    float p_surv = cand.prob[0];
    int32_t cur_tok = cand.tok[0];

    // Iterative steps 1..steps-1 with BEFORE-launch cost-aware & Prophet early stopping
    for (int step = 1; step < steps; ++step) {
        // Gate BEFORE paying for the next MTP lm_head forward pass
        if (cost_ratio > 0.0f && p_surv < cost_ratio * 1.35f) break;
        if (p_min > 0.0f && cand.prob[0] < p_min) break;
        if (margin_min > 0.0f && cand.margin < margin_min) break;
        if (p_surv < 0.12f) break;

        mtp_batch_.token[0]     = cur_tok;
        mtp_batch_.pos[0]       = anchor_pos + step;
        mtp_batch_.n_seq_id[0]  = 1;
        mtp_batch_.seq_id[0][0] = seq_id;
        mtp_batch_.logits[0]    = 1;
        mtp_batch_.n_tokens     = 1;

        bool step_gpu_h = use_gpu_h &&
                          llama_copy_nextn_h_to_tensor(mtp_ctx_, mtp_h_backend_, d_mtp_h_, 0, 0, 1);
        if (step_gpu_h) {
            llama_set_nextn_h_device_input(mtp_ctx_, mtp_h_backend_, d_mtp_h_, 0);
            llama_batch dev_batch = mtp_batch_;
            dev_batch.embd = nullptr;
            if (llama_decode(mtp_ctx_, dev_batch) != 0) break;
        } else {
            const int prev_eval_row = (step == 1) ? (n_fused - 1) : 0;
            const float* next_h = llama_get_embeddings_nextn_ith(mtp_ctx_, prev_eval_row);
            if (!next_h) break;
            std::memcpy(mtp_batch_.embd, next_h, row_bytes);
            if (llama_decode(mtp_ctx_, mtp_batch_) != 0) break;
        }

        kernels::LogitsReduction4 step_red{};
        if (!reduce_mtp_row(0, step_red)) break;

        cand = make_cand(step_red);
        out_lattice.push_back(cand);
        p_surv *= cand.prob[0];
        cur_tok = cand.tok[0];
    }

    mtp_kv_synced_pos_[seq_id] = anchor_pos + 1;
    return !out_lattice.empty();
}

bool BackendLlama::predict_nextn_lattice(
    int32_t last_token,
    int32_t pos,
    int k_steps,
    float p_min,
    float margin_min,
    std::vector<DraftSlotCandidate>& out_lattice,
    int32_t seq_id
) {
    out_lattice.clear();
    if (!has_mtp() || k_steps <= 0 || n_embd_out_ <= 0) return false;

    const float* h_init = nullptr;
    auto it_v = mtp_pending_valid_.find(seq_id);
    if (it_v != mtp_pending_valid_.end() && it_v->second) {
        auto it_h = mtp_pending_h_.find(seq_id);
        if (it_h != mtp_pending_h_.end() && it_h->second.size() == static_cast<size_t>(n_embd_out_)) {
            h_init = it_h->second.data();
        }
    }
    if (!h_init) {
        h_init = llama_get_embeddings_nextn_ith(ctx_, -1);
    }
    if (!h_init) return false;

    const int steps = mtp_chain_heads_ ? std::min(k_steps, mtp_model_layers_) : std::min(k_steps, 16);
    if (steps <= 0) return false;

    const size_t row_bytes = static_cast<size_t>(n_embd_out_) * sizeof(float);
    llama_memory_t mem_mtp = llama_get_memory(mtp_ctx_);
    if (!mtp_mem_shared_) {
        llama_memory_seq_rm(mem_mtp, seq_id, pos, -1);
        const uint32_t req_kv = static_cast<uint32_t>(std::min(n_ctx_, ((pos + steps + 255) / 256) * 256));
        if (req_kv > mtp_min_n_kv_) {
            mtp_min_n_kv_ = req_kv;
            llama_kv_set_min_n_kv(mtp_ctx_, mtp_min_n_kv_);
        }
    }

    if (mtp_cur_h_.size() != static_cast<size_t>(n_embd_out_)) {
        mtp_cur_h_.resize(static_cast<size_t>(n_embd_out_));
    }
    std::memcpy(mtp_cur_h_.data(), h_init, row_bytes);

    std::vector<int32_t> chain_toks;
    if (mtp_chain_heads_) {
        mtp_chain_h_.assign(h_init, h_init + n_embd_out_);
        chain_toks.reserve(static_cast<size_t>(steps + 1));
        chain_toks.push_back(last_token);
    }

    int32_t cur_tok = last_token;
    out_lattice.reserve(static_cast<size_t>(steps));

    bool ok = true;
    for (int step = 0; step < steps; ++step) {
        int eval_row = 0;
        if (mtp_chain_heads_) {
            llama_memory_seq_rm(mem_mtp, seq_id, pos, -1);
            llama_set_nextn_layer_offset(mtp_ctx_, step);
            const int n_chain = static_cast<int>(chain_toks.size());
            if (n_chain > mtp_batch_cap_) break;
            for (int c = 0; c < n_chain; ++c) {
                mtp_batch_.token[c]     = chain_toks[static_cast<size_t>(c)];
                mtp_batch_.pos[c]       = pos + c;
                mtp_batch_.n_seq_id[c]  = 1;
                mtp_batch_.seq_id[c][0] = seq_id;
                mtp_batch_.logits[c]    = (c == n_chain - 1) ? 1 : 0;
                std::memcpy(mtp_batch_.embd + static_cast<size_t>(c) * static_cast<size_t>(n_embd_out_),
                            mtp_chain_h_.data() + static_cast<size_t>(c) * static_cast<size_t>(n_embd_out_),
                            row_bytes);
            }
            mtp_batch_.n_tokens = n_chain;
            eval_row = n_chain - 1;
        } else {
            mtp_batch_.token[0]     = cur_tok;
            mtp_batch_.pos[0]       = pos + step;
            mtp_batch_.n_seq_id[0]  = 1;
            mtp_batch_.seq_id[0][0] = seq_id;
            mtp_batch_.logits[0]    = 1;
            std::memcpy(mtp_batch_.embd, mtp_cur_h_.data(), row_bytes);
            mtp_batch_.n_tokens     = 1;
            eval_row                = 0;
        }

        if (llama_decode(mtp_ctx_, mtp_batch_) != 0) {
            ok = false;
            break;
        }

        kernels::LogitsReduction4 red{};
        bool reduced_on_gpu = false;
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
        if (kernels::has_gpu_reduction()) {
            llama_logits_shard_view shard_views[16];
            const int32_t n_shards = llama_get_logits_shards(mtp_ctx_, shard_views, 16);
            if (n_shards > 0) {
                if (!mtp_logits_cuda_ws_) {
                    mtp_logits_cuda_ws_ = kernels::reduce_logits_cuda_workspace_create();
                }
                if (mtp_logits_cuda_ws_) {
                    kernels::LogitsShardInput inputs[16];
                    size_t mtp_shard_vocab = 0;
                    for (int32_t s = 0; s < n_shards; ++s) {
                        inputs[s].d_logits      = shard_views[s].device_ptr;
                        inputs[s].n_vocab_shard = static_cast<size_t>(shard_views[s].vocab_count);
                        inputs[s].vocab_offset  = shard_views[s].vocab_offset;
                        inputs[s].device_id     = shard_views[s].device_id;
                        inputs[s].cuda_stream   = shard_views[s].cuda_stream;
                        mtp_shard_vocab        += inputs[s].n_vocab_shard;
                    }
                    kernels::reduce_logits_cuda_shards_to_host(
                        mtp_logits_cuda_ws_, inputs, static_cast<size_t>(n_shards),
                        1, mtp_shard_vocab > 0 ? mtp_shard_vocab : static_cast<size_t>(n_vocab_), &red);
                    reduced_on_gpu = true;
                }
            }
            if (!reduced_on_gpu) {
                const float* d_logits = llama_get_logits_device_ptr(mtp_ctx_);
                const int32_t dev_id = llama_get_logits_device_id(mtp_ctx_);
                const int32_t v_cnt  = llama_get_logits_vocab_count(mtp_ctx_);
                const size_t mtp_v   = v_cnt > 0 ? static_cast<size_t>(v_cnt) : static_cast<size_t>(n_vocab_);
                if (d_logits != nullptr && dev_id >= 0) {
                    if (!mtp_logits_cuda_ws_) {
                        mtp_logits_cuda_ws_ = kernels::reduce_logits_cuda_workspace_create();
                    }
                    if (mtp_logits_cuda_ws_) {
                        kernels::reduce_logits_cuda_top4_to_host(
                            mtp_logits_cuda_ws_, d_logits, mtp_v, 1,
                            &red, dev_id, llama_get_logits_cuda_stream(mtp_ctx_));
                        reduced_on_gpu = true;
                    }
                }
            }
        }
#endif
        if (!reduced_on_gpu) {
            const float* logits = llama_get_logits_ith(mtp_ctx_, eval_row);
            if (!logits) {
                ok = false;
                break;
            }
            const int32_t v_cnt = llama_get_logits_vocab_count(mtp_ctx_);
            const size_t mtp_v  = v_cnt > 0 ? static_cast<size_t>(v_cnt) : static_cast<size_t>(n_vocab_);
            kernels::reduce_logits_cpu_top4(logits, mtp_v, 1, &red);
        }
        if (red.tok[0] < 0) break;

        DraftSlotCandidate cand;
        for (int c = 0; c < 4; ++c) {
            cand.tok[c]  = (red.tok[c] >= 0) ? red.tok[c] : red.tok[0];
            cand.prob[c] = red.prob[c];
        }
        cand.entropy = red.entropy_estimate;
        cand.margin  = std::max(0.0f, cand.prob[0] - cand.prob[1]);

        // Prophet top-2 margin & probability early cutoff (keep step 0 anchor)
        if (step >= 1) {
            if (p_min > 0.0f && cand.prob[0] < p_min) break;
            if (margin_min > 0.0f && cand.margin < margin_min) break;
        }

        out_lattice.push_back(cand);
        cur_tok = cand.tok[0];

        if (step + 1 < steps) {
            const float* next_h = llama_get_embeddings_nextn_ith(mtp_ctx_, eval_row);
            if (!next_h) break;
            if (mtp_chain_heads_) {
                chain_toks.push_back(cur_tok);
                mtp_chain_h_.insert(mtp_chain_h_.end(), next_h, next_h + n_embd_out_);
            } else {
                std::memcpy(mtp_cur_h_.data(), next_h, row_bytes);
            }
        }
    }

    if (mtp_chain_heads_) {
        llama_set_nextn_layer_offset(mtp_ctx_, 0);
    }
    return ok && !out_lattice.empty();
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
    std::vector<DraftSlotCandidate> lat;
    if (!predict_nextn_lattice(last_token, pos, k_steps, 0.0f, 0.0f, lat, seq_id)) {
        return false;
    }
    out_tokens.reserve(lat.size());
    out_probs.reserve(lat.size());
    for (const auto& c : lat) {
        out_tokens.push_back(c.tok[0]);
        out_probs.push_back(c.prob[0]);
    }
    return !out_tokens.empty();
}

bool BackendLlama::is_moe_model() const {
    return llama_model_is_moe(model_);
}

bool BackendLlama::uses_meta_backend() const {
    return llama_context_has_meta_backend(ctx_);
}

int BackendLlama::graph_n_splits() const {
    return llama_get_graph_n_splits(ctx_);
}

int BackendLlama::max_rs_rollback() const {
    return ctx_ ? static_cast<int>(llama_n_rs_seq(ctx_)) : 0;
}

void BackendLlama::get_cuda_graph_stats(uint64_t& hits, uint64_t& misses) const {
    llama_get_cuda_graph_stats(&hits, &misses);
}

void BackendLlama::reset_cuda_graph_stats() {
    llama_reset_cuda_graph_stats();
}

} // namespace diffusion

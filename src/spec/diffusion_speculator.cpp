#include "spec/diffusion_speculator.h"
#include "gguf.h"
#include "kernels/reduce_logits.h"
#include "kernels/spec_feature_gather.h"
#include "llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>

namespace diffusion {

namespace {

static enum ggml_type parse_draft_kv_type(const std::string& s, const std::string& fallback) {
    const std::string& v = !s.empty() ? s : fallback;
    if (v == "f32") return GGML_TYPE_F32;
    if (v == "f16") return GGML_TYPE_F16;
    if (v == "bf16") return GGML_TYPE_BF16;
    if (v == "q8_0") return GGML_TYPE_Q8_0;
    if (v == "q4_0") return GGML_TYPE_Q4_0;
    if (v == "q4_1") return GGML_TYPE_Q4_1;
    if (v == "iq4_nl") return GGML_TYPE_IQ4_NL;
    return GGML_TYPE_F16;
}

static std::string probe_gguf_arch(const std::string& path) {
    if (path.empty()) return {};
    try {
        if (!std::filesystem::exists(path)) return {};
        struct gguf_init_params p = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        struct gguf_context* gctx = gguf_init_from_file(path.c_str(), p);
        if (!gctx) return {};
        std::string arch;
        const int64_t idx = gguf_find_key(gctx, "general.architecture");
        if (idx >= 0) {
            const char* s = gguf_get_val_str(gctx, idx);
            if (s) arch = s;
        }
        gguf_free(gctx);
        return arch;
    } catch (...) {
        return {};
    }
}

static DraftSlotCandidate reduction_to_candidate(const kernels::LogitsReduction4& red) {
    DraftSlotCandidate cand{};
    for (int c = 0; c < 4; ++c) {
        cand.tok[c]  = (red.tok[c] >= 0) ? red.tok[c] : red.tok[0];
        cand.prob[c] = red.prob[c];
    }
    cand.entropy = red.entropy_estimate;
    cand.margin  = std::max(0.0f, cand.prob[0] - cand.prob[1]);
    return cand;
}

static inline uint64_t hash_tok_ngram(const int32_t* data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL ^ (static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < len; ++i) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(data[i]));
        h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

} // namespace

void DiffusionSpeculator::build_compact_tree(
    int32_t anchor_tok,
    int32_t base_pos,
    const std::vector<DraftSlotCandidate>& lattice,
    int32_t max_nodes,
    int32_t max_branches,
    SpecTreeBatch& out_tree,
    bool equal_length_2branch
) {
    out_tree = SpecTreeBatch{};
    const int32_t cap_nodes = std::clamp(max_nodes, 1, SpecTreeBatch::MAX_NODES);
    const int32_t cap_branches = std::clamp(max_branches, 1, SpecTreeBatch::MAX_BRANCHES);

    if (equal_length_2branch) {
        // Hybrid-recurrent shallow equal-length 2-branch root fork:
        // Both seq 0 and seq 1 receive L_b tokens with n_seq_ids == 1 so ubatch.equal_seqs() and PLE hold.
        const int32_t L_b = std::min<int32_t>(static_cast<int32_t>(lattice.size()) + 1, cap_nodes / 2);
        if (!lattice.empty() && cap_branches >= 2 && L_b >= 2 &&
            lattice[0].tok[1] >= 0 && lattice[0].tok[1] != lattice[0].tok[0] &&
            lattice[0].prob[1] >= 0.25f && lattice[0].prob[0] < 0.65f) {
            out_tree.n_branches = 2;
            out_tree.n_nodes    = 2 * L_b;
            // Branch 0 on seq_id = 0: nodes 0 .. L_b - 1
            for (int32_t i = 0; i < L_b; ++i) {
                out_tree.tokens[i]         = (i == 0) ? anchor_tok : lattice[static_cast<size_t>(i - 1)].tok[0];
                out_tree.pos[i]            = base_pos + i;
                out_tree.parent_idx[i]     = (i == 0) ? -1 : (i - 1);
                out_tree.depth[i]          = i;
                out_tree.n_seq_ids[i]      = 1;
                out_tree.seq_ids[i][0]     = 0;
                out_tree.primary_branch[i] = 0;
            }
            // Branch 1 on seq_id = 1: node L_b is anchor state carrier (parent_idx = -2),
            // node L_b + 1 is top-2 root fork (logical child of node 0 in walk_tree).
            for (int32_t i = 0; i < L_b; ++i) {
                const int32_t u = L_b + i;
                out_tree.tokens[u] = (i == 0) ? anchor_tok
                    : ((i == 1) ? lattice[0].tok[1] : lattice[static_cast<size_t>(i - 1)].tok[0]);
                out_tree.pos[u]            = base_pos + i;
                out_tree.parent_idx[u]     = (i == 0) ? -2 : ((i == 1) ? 0 : (u - 1));
                out_tree.depth[u]          = i;
                out_tree.n_seq_ids[u]      = 1;
                out_tree.seq_ids[u][0]     = 1;
                out_tree.primary_branch[u] = 1;
            }
            return;
        }
    }

    // Node 0: anchor token at base_pos on branch 0
    out_tree.n_nodes           = 1;
    out_tree.n_branches        = 1;
    out_tree.tokens[0]         = anchor_tok;
    out_tree.pos[0]            = base_pos;
    out_tree.parent_idx[0]     = -1;
    out_tree.depth[0]          = 0;
    out_tree.n_seq_ids[0]      = 1;
    out_tree.seq_ids[0][0]     = 0;
    out_tree.primary_branch[0] = 0;

    if (lattice.empty() || cap_nodes <= 1) return;

    // 1. Main greedy spine (branch 0): nodes 1..L_chain
    const int32_t L_chain = std::min<int32_t>(static_cast<int32_t>(lattice.size()), cap_nodes - 1);
    for (int32_t i = 0; i < L_chain; ++i) {
        const int32_t u = out_tree.n_nodes++;
        out_tree.tokens[u]         = lattice[static_cast<size_t>(i)].tok[0];
        out_tree.pos[u]            = base_pos + i + 1;
        out_tree.parent_idx[u]     = i; // previous spine node
        out_tree.depth[u]          = i + 1;
        out_tree.n_seq_ids[u]      = 1;
        out_tree.seq_ids[u][0]     = 0;
        out_tree.primary_branch[u] = 0;
    }

    if (cap_branches <= 1 || out_tree.n_nodes >= cap_nodes) return;

    // 2. Rank fork candidates along the spine by expected gain = p_surv(t) * prob[1]
    struct ForkCand {
        int32_t spine_idx; // lattice index t in [0..L_chain-1], parent node is t
        float   gain;
    };
    std::vector<ForkCand> forks;
    forks.reserve(static_cast<size_t>(L_chain));
    float p_surv = 1.0f;
    for (int32_t t = 0; t < L_chain; ++t) {
        const auto& slot = lattice[static_cast<size_t>(t)];
        if (slot.tok[1] >= 0 && slot.tok[1] != slot.tok[0] && slot.prob[1] >= 0.08f && slot.margin < 0.70f) {
            forks.push_back({ t, p_surv * slot.prob[1] });
        }
        p_surv *= std::clamp(slot.prob[0], 0.05f, 1.0f);
    }
    std::sort(forks.begin(), forks.end(), [](const ForkCand& a, const ForkCand& b) {
        return a.gain > b.gain;
    });

    // 3. Attach Top-2 alternative branches within node & branch budgets
    for (const auto& fc : forks) {
        if (out_tree.n_branches >= cap_branches || out_tree.n_nodes >= cap_nodes) break;
        const int32_t branch_id = out_tree.n_branches++;
        const int32_t t         = fc.spine_idx;
        const auto& slot        = lattice[static_cast<size_t>(t)];

        // Share ancestor spine nodes [0..t] with branch_id
        for (int32_t anc = 0; anc <= t; ++anc) {
            int32_t& ns = out_tree.n_seq_ids[anc];
            if (ns < SpecTreeBatch::MAX_BRANCHES) {
                out_tree.seq_ids[anc][ns++] = branch_id;
            }
        }

        // Fork node for tok[1] at pos = base_pos + t + 1
        const int32_t u = out_tree.n_nodes++;
        out_tree.tokens[u]         = slot.tok[1];
        out_tree.pos[u]            = base_pos + t + 1;
        out_tree.parent_idx[u]     = t;
        out_tree.depth[u]          = t + 1;
        out_tree.n_seq_ids[u]      = 1;
        out_tree.seq_ids[u][0]     = branch_id;
        out_tree.primary_branch[u] = branch_id;

        // Optional 1-token continuation on the alternative branch if budget permits
        if (out_tree.n_nodes < cap_nodes && t + 1 < L_chain) {
            const auto& next_slot = lattice[static_cast<size_t>(t + 1)];
            if (next_slot.tok[0] >= 0 && next_slot.prob[0] >= 0.35f) {
                const int32_t v = out_tree.n_nodes++;
                out_tree.tokens[v]         = next_slot.tok[0];
                out_tree.pos[v]            = base_pos + t + 2;
                out_tree.parent_idx[v]     = u;
                out_tree.depth[v]          = t + 2;
                out_tree.n_seq_ids[v]      = 1;
                out_tree.seq_ids[v][0]     = branch_id;
                out_tree.primary_branch[v] = branch_id;
            }
        }
    }
}

void DiffusionSpeculator::select_coherent_candidate_path(
    int32_t anchor_tok,
    std::vector<DraftSlotCandidate>& lattice,
    const std::function<float(int, int32_t, int32_t)>& pair_bonus
) {
    const int L = static_cast<int>(lattice.size());
    if (L <= 0) return;

    // Viterbi DP over the L x 4 candidate lattice: O(16 * L) — sub-microsecond!
    // Combines unary log-probability + optional pairwise transition bonus (DFlash2 bilinear or neural/trie)
    // + anti-stutter regularization for low-confidence repeated tokens.
    static constexpr int K = 4;
    static constexpr float NEG_INF = -1e20f;
    std::vector<float> dp_prev(K, NEG_INF);
    std::vector<float> dp_curr(K, NEG_INF);
    std::vector<int> backptr(static_cast<size_t>(L) * K, 0);

    auto score_unary = [](const DraftSlotCandidate& slot, int c) -> float {
        if (slot.tok[c] < 0) return NEG_INF;
        // Deduplicate identical fallback entries
        for (int p = 0; p < c; ++p) {
            if (slot.tok[p] == slot.tok[c]) return NEG_INF;
        }
        return std::log(std::max(1e-6f, slot.prob[c]));
    };

    auto score_pair = [&](int pos_idx, int32_t a, const DraftSlotCandidate& slot, int c) -> float {
        const int32_t b = slot.tok[c];
        float s = 0.0f;
        if (pair_bonus && a >= 0 && b >= 0) {
            s += pair_bonus(pos_idx, a, b);
        }
        // Penalize immediate token stutter when confidence is weak (classic parallel block-diffusion artifact)
        if (a >= 0 && a == b && slot.prob[c] < 0.72f) {
            s -= 0.45f * (0.72f - slot.prob[c]);
        }
        return s;
    };

    // Position 0 conditioned on verified anchor_tok
    for (int c = 0; c < K; ++c) {
        const float u = score_unary(lattice[0], c);
        if (u <= NEG_INF * 0.5f) {
            dp_prev[c] = NEG_INF;
        } else {
            dp_prev[c] = u + score_pair(0, anchor_tok, lattice[0], c);
        }
        backptr[static_cast<size_t>(c)] = 0;
    }

    // Positions 1 .. L-1
    for (int t = 1; t < L; ++t) {
        for (int c = 0; c < K; ++c) {
            const float u = score_unary(lattice[t], c);
            if (u <= NEG_INF * 0.5f) {
                dp_curr[c] = NEG_INF;
                backptr[static_cast<size_t>(t) * K + c] = 0;
                continue;
            }
            float best_s = NEG_INF;
            int best_p = 0;
            for (int p = 0; p < K; ++p) {
                if (dp_prev[p] <= NEG_INF * 0.5f) continue;
                const float cand_s = dp_prev[p] + u + score_pair(t, lattice[t - 1].tok[p], lattice[t], c);
                if (cand_s > best_s) {
                    best_s = cand_s;
                    best_p = p;
                }
            }
            dp_curr[c] = best_s;
            backptr[static_cast<size_t>(t) * K + c] = best_p;
        }
        dp_prev.swap(dp_curr);
    }

    // Backtrack optimal coherent path and promote chosen candidate to index 0 (preserving all 4 candidates!)
    int best_last = 0;
    for (int c = 1; c < K; ++c) {
        if (dp_prev[c] > dp_prev[best_last]) best_last = c;
    }

    std::vector<int> chosen(static_cast<size_t>(L), 0);
    chosen[static_cast<size_t>(L - 1)] = best_last;
    for (int t = L - 1; t >= 1; --t) {
        chosen[static_cast<size_t>(t - 1)] = backptr[static_cast<size_t>(t) * K + chosen[static_cast<size_t>(t)]];
    }

    for (int t = 0; t < L; ++t) {
        const int idx = chosen[static_cast<size_t>(t)];
        if (idx > 0 && idx < K && lattice[t].tok[idx] >= 0) {
            std::swap(lattice[t].tok[0],  lattice[t].tok[idx]);
            std::swap(lattice[t].prob[0], lattice[t].prob[idx]);
            // Recompute margin against strongest runner-up
            float p2 = 0.0f;
            for (int c = 1; c < K; ++c) {
                if (lattice[t].tok[c] != lattice[t].tok[0]) {
                    p2 = std::max(p2, lattice[t].prob[c]);
                }
            }
            lattice[t].margin = std::max(0.0f, lattice[t].prob[0] - p2);
        }
    }
}

DiffusionSpeculator::DiffusionSpeculator(
    const SpeculativeConfig& cfg,
    const BackendConfig& target_cfg,
    BackendLlama* target_backend
) : cfg_(cfg), target_backend_(target_backend) {
    if (!cfg_.is_enabled()) {
        return;
    }

    const bool has_suffix_spec =
        cfg_.suffix_automaton ||
        cfg_.spec_type == "suffix" ||
        cfg_.spec_type == "suffix-automaton";

    if (has_suffix_spec) {
        use_suffix_automaton_ = true;
        if (cfg_.spec_type == "suffix" || cfg_.spec_type == "suffix-automaton") {
            mode_ = DraftMode::SUFFIX_ONLY;
        }
    }

    const bool has_ngram_spec =
        !cfg_.lookup_cache_static.empty() ||
        !cfg_.lookup_cache_dynamic.empty() ||
        cfg_.spec_type.find("ngram") != std::string::npos;

    if (has_ngram_spec) {
        use_ngram_cache_ = true;
        mode_ = DraftMode::NGRAM_ONLY;
        if (!cfg_.lookup_cache_static.empty() && std::filesystem::exists(cfg_.lookup_cache_static)) {
            nc_static_ = common_ngram_cache_load(cfg_.lookup_cache_static);
        }
        if (!cfg_.lookup_cache_dynamic.empty() && std::filesystem::exists(cfg_.lookup_cache_dynamic)) {
            nc_dynamic_ = common_ngram_cache_load(cfg_.lookup_cache_dynamic);
        }
    }

    if (!cfg_.draft_model_path.empty()) {
        const std::string draft_arch = probe_gguf_arch(cfg_.draft_model_path);
        const bool want_dflash = (draft_arch == "dflash" || cfg_.spec_type == "draft-dflash");
        const bool want_eagle3 = (draft_arch == "eagle3" || cfg_.spec_type == "draft-eagle3");

        if ((want_dflash || want_eagle3) && target_backend_ && target_backend_->raw_context()) {
            mode_ = want_dflash ? DraftMode::DFLASH : DraftMode::EAGLE3;
            if (init_feature_draft(target_cfg)) {
                return;
            }
            std::cerr << "[speculative] WARNING: Failed to initialize " << (want_dflash ? "DFlash" : "EAGLE3")
                      << " feature-conditioned draft; falling back to standard draft mode.\n";
            mode_ = use_ngram_cache_ ? DraftMode::NGRAM_ONLY : DraftMode::NONE;
        }

        // Standard AR draft model (-md / --model-draft)
        BackendConfig dcfg = target_cfg;
        dcfg.model_path = cfg_.draft_model_path;
        dcfg.n_gpu_layers = (cfg_.draft_gpu_layers >= 0) ? cfg_.draft_gpu_layers : target_cfg.n_gpu_layers;
        dcfg.n_ctx = (cfg_.draft_ctx_size > 0) ? cfg_.draft_ctx_size : target_cfg.n_ctx;
        if (!cfg_.draft_cache_type_k.empty()) dcfg.cache_type_k = cfg_.draft_cache_type_k;
        if (!cfg_.draft_cache_type_v.empty()) dcfg.cache_type_v = cfg_.draft_cache_type_v;
        dcfg.split_mode = 0; // Single main GPU for lowest draft latency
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
        mode_ = DraftMode::AR_MODEL;
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
        if (kernels::has_gpu_reduction()) {
            draft_backend_->set_skip_host_logits_copy(true);
            logits_cuda_ws_ = kernels::reduce_logits_cuda_workspace_create();
        }
#endif
        std::cerr << "[speculative] Loaded AR draft model: " << cfg_.draft_model_path
                  << " (ngld=" << dcfg.n_gpu_layers << ", draft_max=" << cfg_.draft_max << ")\n";
    }
}

bool DiffusionSpeculator::init_feature_draft(const BackendConfig& target_cfg) {
    llama_context* ctx_tgt = target_backend_->raw_context();
    const llama_model* model_tgt = target_backend_->raw_model();
    if (!ctx_tgt || !model_tgt) return false;

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = (cfg_.draft_gpu_layers >= 0) ? cfg_.draft_gpu_layers : target_cfg.n_gpu_layers;
    mparams.main_gpu     = target_cfg.main_gpu;
    mparams.split_mode   = LLAMA_SPLIT_MODE_NONE; // Avoid multi-GPU tensor-split layout conflicts
    mparams.use_mmap     = target_cfg.use_mmap;
    mparams.use_direct_io = target_cfg.use_direct_io;
    mparams.use_extra_bufts = target_cfg.use_extra_bufts;
    mparams.enable_mtp   = false;

    draft_model_ = llama_model_load_from_file(cfg_.draft_model_path.c_str(), mparams);
    if (!draft_model_) return false;

    target_layer_ids_   = llama_model_target_layer_ids(draft_model_);
    target_layer_ids_n_ = llama_model_target_layer_ids_n(draft_model_);
    if (!target_layer_ids_ || target_layer_ids_n_ == 0) {
        llama_model_free(draft_model_);
        draft_model_ = nullptr;
        return false;
    }

    n_embd_tgt_ = llama_model_n_embd(model_tgt);
    n_embd_dec_ = llama_model_n_embd(draft_model_);
    n_embd_enc_ = static_cast<int32_t>(target_layer_ids_n_) * n_embd_tgt_;

    dflash_block_size_ = 16;
    if (mode_ == DraftMode::DFLASH) {
        char buf[32] = {};
        if (llama_model_meta_val_str(draft_model_, "dflash.block_size", buf, sizeof(buf)) >= 0) {
            int parsed = std::atoi(buf);
            if (parsed >= 2 && parsed <= 64) dflash_block_size_ = parsed;
        }
        const llama_vocab* v_dft = llama_model_get_vocab(draft_model_);
        dflash_mask_tok_ = v_dft ? llama_vocab_mask(v_dft) : 0;
        if (dflash_mask_tok_ < 0) dflash_mask_tok_ = 0;
        dflash2_has_conv_ = llama_model_dflash2_has_conv(draft_model_);
        dflash2_sel_rank_ = llama_model_dflash2_selector_rank(draft_model_);
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (cfg_.draft_ctx_size > 0) ? cfg_.draft_ctx_size : target_backend_->n_ctx();
    cparams.n_batch         = std::min<int32_t>(512, std::max<int32_t>(64, cparams.n_ctx));
    cparams.n_ubatch        = cparams.n_batch;
    cparams.n_threads       = target_cfg.n_threads > 0 ? target_cfg.n_threads : 4;
    cparams.n_threads_batch = target_cfg.n_threads_batch > 0 ? target_cfg.n_threads_batch : cparams.n_threads;
    cparams.n_seq_max       = std::max(1, target_cfg.n_seq_max);
    cparams.type_k          = parse_draft_kv_type(cfg_.draft_cache_type_k, target_cfg.cache_type_k);
    cparams.type_v          = parse_draft_kv_type(cfg_.draft_cache_type_v, target_cfg.cache_type_v);
    cparams.flash_attn_type = target_cfg.flash_attn ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.offload_kqv     = target_cfg.offload_kqv && !target_cfg.no_kv_offload;
    cparams.no_perf         = true;
    cparams.n_outputs_max   = std::max<int32_t>(32, dflash_block_size_ + 4);
    cparams.ctx_other       = ctx_tgt; // Share target tok_embd & lm_head -> zero duplicate VRAM!

    draft_ctx_ = llama_init_from_model(draft_model_, cparams);
    if (!draft_ctx_) {
        llama_model_free(draft_model_);
        draft_model_ = nullptr;
        return false;
    }

    // Register target layer extraction hooks on target context
    for (uint32_t k = 0; k < target_layer_ids_n_; ++k) {
        llama_set_embeddings_layer_inp(ctx_tgt, static_cast<uint32_t>(target_layer_ids_[k]), true);
    }
    llama_set_embeddings_nextn(draft_ctx_, true, /*masked=*/true);
    if (mode_ == DraftMode::DFLASH) {
        llama_set_causal_attn(draft_ctx_, false); // Non-causal block diffusion
    }

    // Pre-allocate persistent batches (zero per-step heap alloc!)
    const int32_t cap = std::max<int32_t>(64, cparams.n_batch);
    if (mode_ == DraftMode::DFLASH) {
        batch_noise_  = llama_batch_init(std::max<int32_t>(64, dflash_block_size_ + 4), 0, 1);
        batch_inject_ = llama_batch_init(cap, n_embd_dec_, 1);
    } else {
        // EAGLE3 decoder requires both token and embd simultaneously
        batch_noise_  = llama_batch_init(cap, n_embd_dec_, 1);
        batch_noise_.token = static_cast<llama_token*>(std::malloc(sizeof(llama_token) * static_cast<size_t>(cap)));
        batch_inject_ = llama_batch_init(1, 0, 1);
    }
    feature_batches_init_ = true;

#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
    if (kernels::has_gpu_reduction()) {
        llama_set_skip_host_logits_copy(draft_ctx_, true);
        logits_cuda_ws_ = kernels::reduce_logits_cuda_workspace_create();
    }
#endif

    std::cerr << "[speculative] Loaded "
              << (mode_ == DraftMode::DFLASH ? (dflash2_has_conv_ || dflash2_sel_rank_ > 0 ? "DFlash2" : "DFlash") : "EAGLE3")
              << " block-diffusion draft: " << cfg_.draft_model_path
              << " (block_size=" << dflash_block_size_
              << ", extract_layers=" << target_layer_ids_n_
              << ", conv2=" << (dflash2_has_conv_ ? "on" : "off")
              << ", sel_rank=" << dflash2_sel_rank_
              << ", draft_max=" << cfg_.draft_max << ")\n";
    return true;
}

DiffusionSpeculator::~DiffusionSpeculator() {
    if (use_ngram_cache_ && !cfg_.lookup_cache_dynamic.empty() && !nc_dynamic_.empty()) {
        try {
            common_ngram_cache_save(nc_dynamic_, cfg_.lookup_cache_dynamic);
        } catch (...) {
        }
    }
    if (feature_batches_init_) {
        if (mode_ == DraftMode::EAGLE3 && batch_noise_.token) {
            std::free(batch_noise_.token);
            batch_noise_.token = nullptr;
        }
        llama_batch_free(batch_noise_);
        llama_batch_free(batch_inject_);
        feature_batches_init_ = false;
    }
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
    if (logits_cuda_ws_) {
        kernels::reduce_logits_cuda_workspace_destroy(logits_cuda_ws_);
        logits_cuda_ws_ = nullptr;
    }
#endif
    free_gpu_gather_workspace();
    if (draft_ctx_) {
        llama_free(draft_ctx_);
        draft_ctx_ = nullptr;
    }
    if (draft_model_) {
        llama_model_free(draft_model_);
        draft_model_ = nullptr;
    }
}

bool DiffusionSpeculator::is_ready() const {
    return (draft_ctx_ != nullptr) || (draft_backend_ != nullptr) || use_ngram_cache_ || use_suffix_automaton_;
}

void DiffusionSpeculator::reset_sequence(int32_t seq_id) {
    draft_kv_tokens_.clear();
    observed_tokens_.clear();
    nc_context_cursor_ = 0;
    suffix_indexed_cursor_ = 0;
    suffix_sam_.clear();
    feature_kv_synced_pos_ = 0;
    eagle3_last_g_.clear();
    draft_min_n_kv_ = 0;
    if (draft_backend_) {
        draft_backend_->kv_clear(seq_id);
    }
    if (draft_ctx_) {
        llama_memory_t mem = llama_get_memory(draft_ctx_);
        if (mem) {
            if (seq_id < 0) llama_memory_clear(mem, true);
            else llama_memory_seq_rm(mem, seq_id, 0, -1);
        }
        llama_kv_set_min_n_kv(draft_ctx_, 0);
    }
}

void DiffusionSpeculator::index_suffix_range(size_t from_idx) {
    if (from_idx < observed_tokens_.size()) {
        suffix_sam_.append_batch(
            observed_tokens_.data() + from_idx,
            observed_tokens_.size() - from_idx);
    }
    suffix_indexed_cursor_ = observed_tokens_.size();
}

int DiffusionSpeculator::propose_suffix(
    const std::vector<int32_t>& prefix,
    int n_max,
    std::vector<DraftSlotCandidate>& out_lattice
) {
    if (!use_suffix_automaton_ || prefix.size() < 4 || suffix_sam_.size() < 5 || n_max <= 0) {
        return 0;
    }
    std::vector<int32_t> matched;
    int match_len = 0;
    int match_occ = 0;
    if (!suffix_sam_.propose(prefix.data(), prefix.size(), std::min(n_max, 24), 4, matched, match_len, match_occ)) {
        return 0;
    }
    out_lattice.clear();
    out_lattice.reserve(matched.size());
    const float base_conf = (match_len >= 12) ? 0.94f : ((match_len >= 8) ? 0.90f : ((match_len >= 6) ? 0.86f : 0.80f));
    for (size_t i = 0; i < matched.size(); ++i) {
        DraftSlotCandidate cand{};
        const float conf = std::clamp(base_conf - 0.015f * static_cast<float>(i), 0.50f, 0.96f);
        cand.tok[0]  = matched[i];
        cand.prob[0] = conf;
        cand.margin  = conf * 0.85f;
        cand.entropy = 1.0f - conf;
        out_lattice.push_back(cand);
    }
    return static_cast<int>(out_lattice.size());
}

void DiffusionSpeculator::observe(const std::vector<int32_t>& tokens) {
    if ((!use_ngram_cache_ && !use_suffix_automaton_) || tokens.empty()) return;
    const size_t prev_sz = observed_tokens_.size();
    observed_tokens_.insert(observed_tokens_.end(), tokens.begin(), tokens.end());
    if (use_suffix_automaton_) {
        index_suffix_range(prev_sz);
    }
    if (use_ngram_cache_) {
        const int n_new = static_cast<int>(observed_tokens_.size() - nc_context_cursor_);
        if (n_new > 0 && observed_tokens_.size() >= 4) {
            const int n_min = 2;
            const int n_max = std::clamp(cfg_.spec_ngram_size_n, 4, 16);
            std::vector<llama_token> data(observed_tokens_.begin(), observed_tokens_.end());
            common_ngram_cache_update(nc_context_, n_min, n_max, data, n_new, false);
            if (!cfg_.lookup_cache_dynamic.empty()) {
                common_ngram_cache_update(nc_dynamic_, n_min, n_max, data, n_new, false);
            }
            nc_context_cursor_ = observed_tokens_.size();
        }
    }
}

void DiffusionSpeculator::on_feedback(int drafted, int accepted, int32_t /*seq_id*/) {
    total_drafted_  += std::max(0, drafted);
    total_accepted_ += std::max(0, accepted);
}

bool DiffusionSpeculator::ensure_gpu_gather_workspace(ggml_backend_t be, int32_t dev_id, int32_t max_rows) {
    if (!be || dev_id < 0 || max_rows <= 0 || n_embd_enc_ <= 0 || target_layer_ids_n_ == 0) {
        return false;
    }
    if (gather_ggml_buf_ && gather_backend_ == be && gather_dev_id_ == dev_id && gather_max_rows_ >= max_rows) {
        return true;
    }
    free_gpu_gather_workspace();

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    gather_ggml_ctx_ = ggml_init(ip);
    if (!gather_ggml_ctx_) return false;

    gather_tensor_ = ggml_new_tensor_2d(gather_ggml_ctx_, GGML_TYPE_F32, n_embd_enc_, max_rows);
    gather_ptrs_tensor_ = ggml_new_tensor_1d(
        gather_ggml_ctx_, GGML_TYPE_I32, static_cast<int64_t>(target_layer_ids_n_) * 2);
    gather_rows_tensor_ = ggml_new_tensor_1d(gather_ggml_ctx_, GGML_TYPE_I32, max_rows);
    gather_ggml_buf_ = ggml_backend_alloc_ctx_tensors(gather_ggml_ctx_, be);
    if (!gather_ggml_buf_ || !gather_tensor_->data) {
        free_gpu_gather_workspace();
        return false;
    }
    gather_backend_  = be;
    gather_dev_id_   = dev_id;
    gather_max_rows_ = max_rows;
    return true;
}

void DiffusionSpeculator::free_gpu_gather_workspace() {
    if (gather_ggml_buf_) {
        ggml_backend_buffer_free(gather_ggml_buf_);
        gather_ggml_buf_ = nullptr;
    }
    if (gather_ggml_ctx_) {
        ggml_free(gather_ggml_ctx_);
        gather_ggml_ctx_ = nullptr;
    }
    gather_tensor_      = nullptr;
    gather_ptrs_tensor_ = nullptr;
    gather_rows_tensor_ = nullptr;
    gather_backend_     = nullptr;
    gather_dev_id_      = -1;
    gather_max_rows_    = 0;
}

bool DiffusionSpeculator::try_gpu_gather_features(
    llama_context* ctx_tgt,
    const int32_t* src_rows,
    int32_t        offset,
    int32_t        n_chunk,
    ggml_backend_t preferred_be
) {
    if (!ctx_tgt || target_layer_ids_n_ == 0 || n_chunk <= 0) {
        return false;
    }
    std::vector<uint32_t> lids(target_layer_ids_n_);
    for (uint32_t k = 0; k < target_layer_ids_n_; ++k) {
        lids[k] = static_cast<uint32_t>(target_layer_ids_[k]);
    }
    std::vector<const float*> ptrs(target_layer_ids_n_, nullptr);
    std::vector<int32_t> devs(target_layer_ids_n_, -1);
    std::vector<ggml_backend_t> bes(target_layer_ids_n_, nullptr);
    std::vector<void*> streams(target_layer_ids_n_, nullptr);
    int64_t row_floats = 0;
    int64_t n_rows     = 0;
    if (!llama_get_layer_inp_device_ptrs(
            ctx_tgt, preferred_be, lids.data(), target_layer_ids_n_,
            ptrs.data(), devs.data(), bes.data(), streams.data(), &row_floats, &n_rows)) {
        return false;
    }
    if (row_floats != n_embd_tgt_) {
        return false;
    }
    const int32_t dev0 = devs[0];
    for (uint32_t k = 1; k < target_layer_ids_n_; ++k) {
        if (devs[k] != dev0 || !bes[k]) {
            return false;
        }
    }
    if (!ensure_gpu_gather_workspace(bes[0], dev0, std::max<int32_t>(n_chunk, 64))) {
        return false;
    }

    std::vector<int32_t> seq_rows;
    const int32_t* chunk_rows = nullptr;
    if (src_rows != nullptr) {
        chunk_rows = src_rows + offset;
    } else if (offset > 0) {
        seq_rows.resize(static_cast<size_t>(n_chunk));
        for (int32_t i = 0; i < n_chunk; ++i) {
            seq_rows[static_cast<size_t>(i)] = offset + i;
        }
        chunk_rows = seq_rows.data();
    }

    return kernels::spec_feature_gather_cuda(
        dev0,
        streams[0],
        ptrs.data(),
        chunk_rows,
        target_layer_ids_n_,
        n_chunk,
        n_embd_tgt_,
        static_cast<float*>(gather_tensor_->data),
        static_cast<const float**>(gather_ptrs_tensor_ ? gather_ptrs_tensor_->data : nullptr),
        static_cast<int32_t*>(gather_rows_tensor_ ? gather_rows_tensor_->data : nullptr));
}

void DiffusionSpeculator::on_target_eval(
    const int32_t* toks,
    const int32_t* pos,
    int n_tokens,
    int32_t seq_id,
    const int32_t* src_rows
) {
    if (!draft_ctx_ || !target_backend_ || !target_backend_->raw_context() || n_tokens <= 0 || !pos) {
        return;
    }
    if (mode_ != DraftMode::DFLASH && mode_ != DraftMode::EAGLE3) {
        return;
    }

    llama_context* ctx_tgt = target_backend_->raw_context();
    const int32_t n_ubatch = std::max<int32_t>(1, static_cast<int32_t>(llama_n_ubatch(draft_ctx_)));
    ggml_backend_t preferred_be = llama_get_nextn_h_backend(draft_ctx_);

    // Pad draft KV window to 256-token buckets for ggml CUDA Graph hit stability
    const int32_t max_pos = pos[n_tokens - 1];
    const uint32_t req_kv = static_cast<uint32_t>(
        std::min<int32_t>(static_cast<int32_t>(llama_n_ctx(draft_ctx_)), ((max_pos + dflash_block_size_ + 255) / 256) * 256));
    if (req_kv > draft_min_n_kv_) {
        draft_min_n_kv_ = req_kv;
        llama_kv_set_min_n_kv(draft_ctx_, draft_min_n_kv_);
    }

    auto host_gather_chunk = [&](int32_t offset, int32_t n_chunk, float* dst_base) -> bool {
        for (uint32_t k = 0; k < target_layer_ids_n_; ++k) {
            const float* layer = llama_get_embeddings_layer_inp(ctx_tgt, static_cast<uint32_t>(target_layer_ids_[k]));
            if (!layer) return false;
            for (int32_t i = 0; i < n_chunk; ++i) {
                const int32_t srow = src_rows ? src_rows[offset + i] : (offset + i);
                float* dst = dst_base + static_cast<size_t>(i) * n_embd_enc_ + static_cast<size_t>(k) * n_embd_tgt_;
                const float* src = layer + static_cast<size_t>(srow) * n_embd_tgt_;
                std::memcpy(dst, src, static_cast<size_t>(n_embd_tgt_) * sizeof(float));
            }
        }
        return true;
    };

    if (mode_ == DraftMode::DFLASH) {
        llama_memory_t mem_dft = llama_get_memory(draft_ctx_);
        if (mem_dft) {
            llama_memory_seq_rm(mem_dft, seq_id, pos[0], -1);
        }

        for (int32_t offset = 0; offset < n_tokens; offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, n_tokens - offset);
            features_buf_.resize(static_cast<size_t>(n_chunk) * static_cast<size_t>(n_embd_enc_));

            const bool gpu_ok = (!gpu_feature_gather_checked_ || gpu_feature_gather_ok_) &&
                try_gpu_gather_features(ctx_tgt, src_rows, offset, n_chunk, preferred_be);
            if (!gpu_feature_gather_checked_) {
                gpu_feature_gather_checked_ = true;
                gpu_feature_gather_ok_ = gpu_ok;
                if (gpu_ok) {
                    llama_set_skip_host_layer_inp_copy(ctx_tgt, true);
                }
            }
            if (gpu_ok) {
                llama_set_embd_device_input(draft_ctx_, gather_backend_, gather_tensor_, 0);
                llama_set_skip_host_nextn_copy(draft_ctx_, true);
            } else {
                if (!host_gather_chunk(offset, n_chunk, features_buf_.data())) return;
                llama_set_skip_host_nextn_copy(draft_ctx_, false);
            }

            // 1. Fuse extracted multi-layer target features through DFlash encoder (fc + RMSNorm)
            llama_batch enc_batch = {
                n_chunk, nullptr, features_buf_.data(), nullptr, nullptr, nullptr, nullptr
            };
            if (llama_encode(draft_ctx_, enc_batch) != 0) {
                llama_set_skip_host_nextn_copy(draft_ctx_, dflash2_sel_rank_ == 0);
                return;
            }

            // 2. Inject projected K/V into DFlash decoder KV cache directly GPU->GPU when available
            batch_inject_.n_tokens = n_chunk;
            for (int32_t i = 0; i < n_chunk; ++i) {
                batch_inject_.pos[i]       = pos[offset + i];
                batch_inject_.n_seq_id[i]  = 1;
                batch_inject_.seq_id[i][0] = seq_id;
                batch_inject_.logits[i]    = 0;
            }
            ggml_backend_t enc_be = nullptr;
            const ggml_tensor* enc_t = nullptr;
            int32_t enc_dev = -1;
            if (gpu_ok && llama_get_nextn_h_device_tensor(draft_ctx_, &enc_be, &enc_t, &enc_dev)) {
                llama_set_embd_device_input(draft_ctx_, enc_be, enc_t, 0);
            } else {
                if (gpu_ok) {
                    // Restore host nextn copy if tensor not direct device-copyable
                    llama_set_skip_host_nextn_copy(draft_ctx_, false);
                    if (llama_encode(draft_ctx_, enc_batch) != 0) {
                        llama_set_skip_host_nextn_copy(draft_ctx_, dflash2_sel_rank_ == 0);
                        return;
                    }
                }
                const float* inp_g = llama_get_embeddings_nextn(draft_ctx_);
                if (!inp_g) {
                    llama_set_skip_host_nextn_copy(draft_ctx_, dflash2_sel_rank_ == 0);
                    return;
                }
                std::memcpy(batch_inject_.embd, inp_g, static_cast<size_t>(n_chunk) * n_embd_dec_ * sizeof(float));
            }
            const int dec_rc = llama_decode(draft_ctx_, batch_inject_);
            llama_set_skip_host_nextn_copy(draft_ctx_, dflash2_sel_rank_ == 0);
            if (dec_rc != 0) {
                return;
            }
        }
        feature_kv_synced_pos_ = max_pos + 1;
        return;
    }

    // EAGLE3: fuse extracted target features and advance EAGLE3 decoder KV cache
    if (mode_ == DraftMode::EAGLE3 && toks != nullptr) {
        llama_memory_t mem_dft = llama_get_memory(draft_ctx_);
        if (mem_dft && pos[0] > 0) {
            llama_memory_seq_rm(mem_dft, seq_id, pos[0] - 1, -1);
        }
        const int32_t last_idx = n_tokens - 1;
        std::vector<float> fused_all(static_cast<size_t>(n_tokens) * n_embd_dec_);
        llama_set_skip_host_nextn_copy(draft_ctx_, false);
        for (int32_t offset = 0; offset < n_tokens; offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, n_tokens - offset);
            features_buf_.resize(static_cast<size_t>(n_chunk) * static_cast<size_t>(n_embd_enc_));

            const bool gpu_ok = (!gpu_feature_gather_checked_ || gpu_feature_gather_ok_) &&
                try_gpu_gather_features(ctx_tgt, src_rows, offset, n_chunk, preferred_be);
            if (!gpu_feature_gather_checked_) {
                gpu_feature_gather_checked_ = true;
                gpu_feature_gather_ok_ = gpu_ok;
                if (gpu_ok) {
                    llama_set_skip_host_layer_inp_copy(ctx_tgt, true);
                }
            }
            if (gpu_ok) {
                llama_set_embd_device_input(draft_ctx_, gather_backend_, gather_tensor_, 0);
            } else {
                if (!host_gather_chunk(offset, n_chunk, features_buf_.data())) return;
            }

            llama_batch enc_batch = {
                n_chunk, nullptr, features_buf_.data(),
                nullptr, nullptr, nullptr, nullptr
            };
            if (llama_encode(draft_ctx_, enc_batch) != 0) return;
            const float* g_chunk = llama_get_embeddings_nextn(draft_ctx_);
            if (!g_chunk) return;
            std::memcpy(fused_all.data() + static_cast<size_t>(offset) * n_embd_dec_,
                        g_chunk, static_cast<size_t>(n_chunk) * n_embd_dec_ * sizeof(float));
        }

        // Feed paired (token[P+1], g[P]) into EAGLE3 decoder KV for positions 0..n_tokens-2
        if (n_tokens >= 2) {
            const int32_t n_pairs = n_tokens - 1;
            for (int32_t offset = 0; offset < n_pairs; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_pairs - offset);
                batch_noise_.n_tokens = n_chunk;
                for (int32_t i = 0; i < n_chunk; ++i) {
                    batch_noise_.token[i]     = toks[offset + i + 1];
                    batch_noise_.pos[i]       = pos[offset + i];
                    batch_noise_.n_seq_id[i]  = 1;
                    batch_noise_.seq_id[i][0] = seq_id;
                    batch_noise_.logits[i]    = 0;
                    std::memcpy(batch_noise_.embd + static_cast<size_t>(i) * n_embd_dec_,
                                fused_all.data() + static_cast<size_t>(offset + i) * n_embd_dec_,
                                static_cast<size_t>(n_embd_dec_) * sizeof(float));
                }
                if (llama_decode(draft_ctx_, batch_noise_) != 0) return;
            }
        }
        eagle3_last_g_.assign(
            fused_all.data() + static_cast<size_t>(last_idx) * n_embd_dec_,
            fused_all.data() + static_cast<size_t>(last_idx + 1) * n_embd_dec_);
        feature_kv_synced_pos_ = max_pos;
    }
}

bool DiffusionSpeculator::reduce_draft_logits_batch(
    llama_context* ctx,
    int n_vocab,
    int n_rows,
    std::vector<kernels::LogitsReduction4>& out
) {
    out.assign(static_cast<size_t>(std::max(0, n_rows)), kernels::LogitsReduction4{});
    if (!ctx || n_rows <= 0 || n_vocab <= 0) return false;

#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
    if (logits_cuda_ws_) {
        const float* d_logits = llama_get_logits_device_ptr(ctx);
        const int32_t dev_id  = llama_get_logits_device_id(ctx);
        if (d_logits && dev_id >= 0) {
            kernels::reduce_logits_cuda_top4_to_host(
                logits_cuda_ws_, d_logits, static_cast<size_t>(n_vocab), static_cast<size_t>(n_rows),
                out.data(), dev_id, llama_get_logits_cuda_stream(ctx));
            return true;
        }
    }
#endif
    const float* h_logits = llama_get_logits(ctx);
    if (!h_logits) return false;
    kernels::reduce_logits_cpu_top4(h_logits, static_cast<size_t>(n_vocab), static_cast<size_t>(n_rows), out.data());
    return true;
}

int DiffusionSpeculator::propose_dflash(
    const std::vector<int32_t>& prefix,
    int n_max,
    std::vector<DraftSlotCandidate>& out_lattice,
    int32_t seq_id
) {
    out_lattice.clear();
    if (!draft_ctx_ || !draft_model_ || prefix.empty() || n_max <= 0) return 0;

    const int n_draft = std::min(n_max, std::max(1, dflash_block_size_ - 1));
    const int n_block_tokens = n_draft + 1; // [anchor, MASK * n_draft]
    const int32_t n_past = static_cast<int32_t>(prefix.size()) - 1;

    llama_memory_t mem_dft = llama_get_memory(draft_ctx_);
    if (mem_dft) {
        llama_memory_seq_rm(mem_dft, seq_id, n_past, -1);
    }

    const uint32_t req_kv = static_cast<uint32_t>(
        std::min<int32_t>(static_cast<int32_t>(llama_n_ctx(draft_ctx_)), ((n_past + n_block_tokens + 255) / 256) * 256));
    if (req_kv > draft_min_n_kv_) {
        draft_min_n_kv_ = req_kv;
        llama_kv_set_min_n_kv(draft_ctx_, draft_min_n_kv_);
    }

    batch_noise_.n_tokens = n_block_tokens;
    for (int i = 0; i < n_block_tokens; ++i) {
        batch_noise_.token[i]     = (i == 0) ? prefix.back() : dflash_mask_tok_;
        batch_noise_.pos[i]       = n_past + i;
        batch_noise_.n_seq_id[i]  = 1;
        batch_noise_.seq_id[i][0] = seq_id;
        batch_noise_.logits[i]    = (i >= 1) ? 1 : 0; // Compute logits only for the n_draft noise slots
    }

    // Single parallel non-causal forward pass for the entire block!
    if (llama_decode(draft_ctx_, batch_noise_) != 0) {
        return 0;
    }

    const int n_vocab = target_backend_->n_vocab();
    std::vector<kernels::LogitsReduction4> preds;
    if (!reduce_draft_logits_batch(draft_ctx_, n_vocab, n_draft, preds)) {
        return 0;
    }

    out_lattice.reserve(static_cast<size_t>(n_draft));
    for (int i = 0; i < n_draft; ++i) {
        if (preds[static_cast<size_t>(i)].tok[0] < 0) break;
        DraftSlotCandidate cand = reduction_to_candidate(preds[static_cast<size_t>(i)]);
        if (i >= cfg_.draft_min) {
            if (cfg_.draft_p_min > 0.0f && cand.prob[0] < cfg_.draft_p_min) break;
            if (cfg_.draft_margin_min > 0.0f && cand.margin < cfg_.draft_margin_min) break;
        }
        out_lattice.push_back(cand);
    }

    // DFlash2 batched low-rank bilinear candidate path selector (or training-free CPS fallback)
    if (cfg_.candidate_path_search && !out_lattice.empty()) {
        if (dflash2_sel_rank_ > 0) {
            const float* h_ctx_all = llama_get_embeddings_nextn(draft_ctx_);
            const uint32_t rank = dflash2_sel_rank_;
            const int L = static_cast<int>(out_lattice.size());
            // Precompute all L transition score matrices in batched 4x4 calls (16x fewer FFI/dequant calls)
            std::vector<float> trans_scores(static_cast<size_t>(L) * 16, 0.0f);
            std::vector<uint8_t> trans_valid(static_cast<size_t>(L), 0);
            for (int pos_idx = 0; pos_idx < L; ++pos_idx) {
                const float* h_ctx = h_ctx_all ? (h_ctx_all + static_cast<size_t>(pos_idx) * rank) : nullptr;
                int32_t pred_toks[4];
                int32_t succ_toks[4];
                int32_t n_pred = (pos_idx == 0) ? 1 : 4;
                if (pos_idx == 0) {
                    pred_toks[0] = prefix.back();
                } else {
                    for (int p = 0; p < 4; ++p) {
                        pred_toks[p] = (out_lattice[static_cast<size_t>(pos_idx - 1)].tok[p] >= 0)
                            ? out_lattice[static_cast<size_t>(pos_idx - 1)].tok[p]
                            : out_lattice[static_cast<size_t>(pos_idx - 1)].tok[0];
                    }
                }
                for (int c = 0; c < 4; ++c) {
                    succ_toks[c] = (out_lattice[static_cast<size_t>(pos_idx)].tok[c] >= 0)
                        ? out_lattice[static_cast<size_t>(pos_idx)].tok[c]
                        : out_lattice[static_cast<size_t>(pos_idx)].tok[0];
                }
                if (llama_model_dflash2_score_transitions(
                        draft_model_, h_ctx, pred_toks, n_pred, succ_toks, 4,
                        trans_scores.data() + static_cast<size_t>(pos_idx) * 16)) {
                    trans_valid[static_cast<size_t>(pos_idx)] = 1;
                }
            }
            auto dflash2_bonus = [&](int pos_idx, int32_t pred_tok, int32_t succ_tok) -> float {
                if (pos_idx < 0 || pos_idx >= L || !trans_valid[static_cast<size_t>(pos_idx)]) return 0.0f;
                int p_i = 0;
                if (pos_idx > 0) {
                    const auto& prev_slot = out_lattice[static_cast<size_t>(pos_idx - 1)];
                    for (int p = 0; p < 4; ++p) {
                        if (prev_slot.tok[p] == pred_tok) { p_i = p; break; }
                    }
                }
                int c_i = 0;
                const auto& cur_slot = out_lattice[static_cast<size_t>(pos_idx)];
                for (int c = 0; c < 4; ++c) {
                    if (cur_slot.tok[c] == succ_tok) { c_i = c; break; }
                }
                return trans_scores[static_cast<size_t>(pos_idx) * 16 + static_cast<size_t>(p_i) * 4 + static_cast<size_t>(c_i)];
            };
            select_coherent_candidate_path(prefix.back(), out_lattice, dflash2_bonus);
        } else {
            select_coherent_candidate_path(prefix.back(), out_lattice);
        }
    }

    // Remove temporary noise block K/V from draft cache (context K/V stays intact!)
    if (mem_dft) {
        llama_memory_seq_rm(mem_dft, seq_id, n_past, -1);
    }

    return static_cast<int>(out_lattice.size());
}

int DiffusionSpeculator::propose_eagle3(
    const std::vector<int32_t>& prefix,
    int n_max,
    std::vector<DraftSlotCandidate>& out_lattice,
    int32_t seq_id
) {
    out_lattice.clear();
    if (!draft_ctx_ || eagle3_last_g_.empty() || prefix.empty() || n_max <= 0) return 0;

    const int n_vocab = target_backend_->n_vocab();
    const int32_t start_pos = feature_kv_synced_pos_;
    llama_memory_t mem_dft = llama_get_memory(draft_ctx_);
    if (mem_dft) {
        llama_memory_seq_rm(mem_dft, seq_id, start_pos, -1);
    }

    std::vector<float> cur_g = eagle3_last_g_;
    int32_t cur_tok = prefix.back();
    out_lattice.reserve(static_cast<size_t>(n_max));

    for (int step = 0; step < n_max; ++step) {
        batch_noise_.n_tokens     = 1;
        batch_noise_.token[0]     = cur_tok;
        batch_noise_.pos[0]       = start_pos + step;
        batch_noise_.n_seq_id[0]  = 1;
        batch_noise_.seq_id[0][0] = seq_id;
        batch_noise_.logits[0]    = 1;
        std::memcpy(batch_noise_.embd, cur_g.data(), static_cast<size_t>(n_embd_dec_) * sizeof(float));

        if (llama_decode(draft_ctx_, batch_noise_) != 0) break;

        std::vector<kernels::LogitsReduction4> preds;
        if (!reduce_draft_logits_batch(draft_ctx_, n_vocab, 1, preds) || preds[0].tok[0] < 0) break;

        DraftSlotCandidate cand = reduction_to_candidate(preds[0]);
        if (step >= cfg_.draft_min) {
            if (cfg_.draft_p_min > 0.0f && cand.prob[0] < cfg_.draft_p_min) break;
            if (cfg_.draft_margin_min > 0.0f && cand.margin < cfg_.draft_margin_min) break;
        }
        out_lattice.push_back(cand);
        cur_tok = cand.tok[0];

        if (step + 1 < n_max) {
            const float* next_g = llama_get_embeddings_nextn_ith(draft_ctx_, 0);
            if (!next_g) break;
            std::memcpy(cur_g.data(), next_g, static_cast<size_t>(n_embd_dec_) * sizeof(float));
        }
    }
    return static_cast<int>(out_lattice.size());
}

int DiffusionSpeculator::propose_ar_draft(
    const std::vector<int32_t>& prefix,
    int n_max,
    std::vector<DraftSlotCandidate>& out_lattice,
    int32_t seq_id
) {
    out_lattice.clear();
    if (!draft_backend_ || prefix.empty() || n_max <= 0) return 0;

    const int n_vocab = draft_backend_->n_vocab();
    int lcp = 0;
    const int lim = std::min(static_cast<int>(prefix.size()), static_cast<int>(draft_kv_tokens_.size()));
    while (lcp < lim && prefix[lcp] == draft_kv_tokens_[lcp]) {
        ++lcp;
    }
    if (lcp < static_cast<int>(draft_kv_tokens_.size())) {
        draft_backend_->kv_truncate(lcp, seq_id);
        draft_kv_tokens_.resize(static_cast<size_t>(lcp));
    }

    // Pad AR draft KV to 256-token buckets for ggml CUDA Graph stability
    const uint32_t req_kv = static_cast<uint32_t>(
        std::min<int>(draft_backend_->n_ctx(), ((static_cast<int>(prefix.size()) + n_max + 255) / 256) * 256));
    if (req_kv > draft_min_n_kv_) {
        draft_min_n_kv_ = req_kv;
        draft_backend_->kv_set_min_n_kv(draft_min_n_kv_);
    }

    LogitsView lv{};
    if (lcp < static_cast<int>(prefix.size())) {
        const int rem = static_cast<int>(prefix.size()) - lcp;
        lv = draft_backend_->eval(prefix.data() + lcp, rem, lcp, false, seq_id);
        draft_kv_tokens_.insert(draft_kv_tokens_.end(), prefix.begin() + lcp, prefix.end());
    } else {
        const int last_pos = static_cast<int>(prefix.size()) - 1;
        draft_backend_->kv_truncate(last_pos, seq_id);
        draft_kv_tokens_.resize(static_cast<size_t>(last_pos));
        lv = draft_backend_->eval(&prefix.back(), 1, last_pos, false, seq_id);
        draft_kv_tokens_.push_back(prefix.back());
    }
    if (!lv.data) return 0;

    auto reduce_ar_1 = [&](const LogitsView& view, kernels::LogitsReduction4& red) -> bool {
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
        if (logits_cuda_ws_) {
            const float* d_ptr = draft_backend_->get_logits_device_ptr();
            const int dev_id   = draft_backend_->get_logits_device_id();
            if (d_ptr && view.data == d_ptr && dev_id >= 0) {
                kernels::reduce_logits_cuda_top4_to_host(
                    logits_cuda_ws_, d_ptr, static_cast<size_t>(n_vocab), 1,
                    &red, dev_id, draft_backend_->get_logits_cuda_stream());
                return true;
            }
        }
#endif
        if (!view.data) return false;
        kernels::reduce_logits_cpu_top4(view.data, static_cast<size_t>(n_vocab), 1, &red);
        return true;
    };

    int cur_pos = static_cast<int>(prefix.size());
    out_lattice.reserve(static_cast<size_t>(n_max));
    for (int step = 0; step < n_max; ++step) {
        kernels::LogitsReduction4 red{};
        if (!reduce_ar_1(lv, red) || red.tok[0] < 0) break;

        DraftSlotCandidate cand = reduction_to_candidate(red);
        if (step >= cfg_.draft_min) {
            if (cfg_.draft_p_min > 0.0f && cand.prob[0] < cfg_.draft_p_min) break;
            if (cfg_.draft_margin_min > 0.0f && cand.margin < cfg_.draft_margin_min) break;
        }
        out_lattice.push_back(cand);

        if (step + 1 < n_max) {
            lv = draft_backend_->eval(&cand.tok[0], 1, cur_pos, false, seq_id);
            draft_kv_tokens_.push_back(cand.tok[0]);
            cur_pos += 1;
            if (!lv.data) break;
        }
    }

    return static_cast<int>(out_lattice.size());
}

int DiffusionSpeculator::propose_lattice(
    const std::vector<int32_t>& prefix,
    int n_max,
    std::vector<DraftSlotCandidate>& out_lattice,
    int32_t seq_id
) {
    out_lattice.clear();
    if (prefix.empty() || n_max <= 0 || !is_ready()) {
        return 0;
    }

    const int target_n = (cfg_.draft_max > 0)
        ? std::min(n_max, cfg_.draft_max)
        : std::min(n_max, (mode_ == DraftMode::DFLASH) ? std::max(1, dflash_block_size_ - 1) : 16);

    // 0. Tier-0 rolling suffix-hash automaton (<5 us, 0 GPU cost on verbatim prompt/output spans!)
    if (use_suffix_automaton_) {
        const int n_sfx = propose_suffix(prefix, target_n, out_lattice);
        if (n_sfx > 0) {
            return n_sfx;
        }
    }

    // 1. N-gram lookup cache drafting (zero GPU latency when hit!)
    if (use_ngram_cache_ && (!nc_context_.empty() || !nc_dynamic_.empty() || !nc_static_.empty())) {
        std::vector<llama_token> inp(prefix.begin(), prefix.end());
        std::vector<llama_token> draft_seq = { prefix.back() };
        common_ngram_cache_draft(inp, draft_seq, target_n, 2, std::clamp(cfg_.spec_ngram_size_n, 4, 16),
                                 nc_context_, nc_dynamic_, nc_static_);
        if (draft_seq.size() > 1) {
            const size_t n_found = draft_seq.size() - 1;
            out_lattice.reserve(n_found);
            // Confidence decays smoothly with suffix distance from matched anchor
            for (size_t i = 1; i < draft_seq.size(); ++i) {
                DraftSlotCandidate cand{};
                const float conf = std::clamp(0.82f - 0.04f * static_cast<float>(i - 1), 0.45f, 0.85f);
                cand.tok[0]  = draft_seq[i];
                cand.prob[0] = conf;
                cand.margin  = conf * 0.7f;
                cand.entropy = 1.0f - conf;
                out_lattice.push_back(cand);
            }
            return static_cast<int>(out_lattice.size());
        }
    }

    // 2. Dispatch to hardware-accelerated drafter
    if (mode_ == DraftMode::DFLASH) {
        return propose_dflash(prefix, target_n, out_lattice, seq_id);
    }
    if (mode_ == DraftMode::EAGLE3) {
        return propose_eagle3(prefix, target_n, out_lattice, seq_id);
    }
    if (mode_ == DraftMode::AR_MODEL) {
        return propose_ar_draft(prefix, target_n, out_lattice, seq_id);
    }
    return 0;
}

int DiffusionSpeculator::propose(
    const std::vector<int32_t>& prefix,
    int n_max,
    std::vector<int32_t>& out_tokens,
    std::vector<float>& out_probs
) {
    out_tokens.clear();
    out_probs.clear();
    std::vector<DraftSlotCandidate> lattice;
    const int n = propose_lattice(prefix, n_max, lattice, 0);
    out_tokens.reserve(static_cast<size_t>(std::max(0, n)));
    out_probs.reserve(static_cast<size_t>(std::max(0, n)));
    for (const auto& c : lattice) {
        out_tokens.push_back(c.tok[0]);
        out_probs.push_back(c.prob[0]);
    }
    return static_cast<int>(out_tokens.size());
}

} // namespace diffusion

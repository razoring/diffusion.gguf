#include "diff_graph_loop.h"

#if (defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)) && defined(__CUDACC__)
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace diffusion {
namespace kernels {

namespace {

static constexpr int MAX_K = 4;
static constexpr int MAX_B = 8;
static constexpr int MAX_W = MAX_K * MAX_B;
static constexpr int MAX_EOG = 16;
static constexpr int MAX_FLIP_HIST = 16;
static constexpr int MAX_DEVS = 4;

struct alignas(64) TpGraphSync {
    volatile int32_t go_epoch;
    volatile int32_t prep_seq;
    volatile int32_t rank1_ready;
    volatile int32_t r0_M0_ready;
    volatile int32_t r1_M0_ready;

    int32_t cur_epoch;
    int32_t cur_k;
    int32_t earliest_dirty_pos;
    int32_t block_starts[MAX_K];

    int32_t inp_tokens[MAX_W];
    int32_t inp_tokens2[MAX_W];
    int32_t inp_tokens_m[MAX_W];
    int32_t inp_tokens4[MAX_W];
    float   inp_w1[MAX_W];
    float   inp_w2[MAX_W];
    float   inp_wm[MAX_W];
    float   inp_w4[MAX_W];
    int32_t inp_pos[MAX_W];

    // Logit shard summaries (Rank 0 <-> Rank 1 exchange: ~2 KB total)
    float   r0_M0[MAX_W];
    float   r1_M0[MAX_W];
    float   r1_topv[MAX_W * 4];
    int32_t r1_topt[MAX_W * 4];
    float   r1_denom[MAX_W];
    float   r1_sum_wlog[MAX_W];
    float   r1_best_gval[MAX_W];
    int32_t r1_best_gtok[MAX_W];
};

struct DevGraphState {
    // Fixed per-generation scalars
    int32_t  prompt_len;
    int32_t  n_predict;
    int32_t  block_size;
    int32_t  k_req;
    int32_t  L_padded;
    int32_t  M_total;
    int32_t  max_iters;
    int32_t  burst_limit;
    int32_t  fallback_tok;
    int32_t  deltalog_ok;
    int32_t  dl_max_tokens;
    int32_t  dl_base_pos;
    int32_t  min_mutable_block;
    int32_t  canvas_eog_trim;
    int32_t  exit_on_frontier_expand;
    int32_t  burst_start_M_active;
    int32_t  n_vocab;
    int32_t  logits_vocab_off;
    int32_t  logits_vocab_cnt;
    int32_t  n_eog;
    int32_t  eog_tokens[MAX_EOG];

    float    boltzmann_beta;
    float    boltzmann_floor;
    float    eq_err_thresh;
    float    eq_entropy_thresh;
    float    temp;
    float    min_p;
    uint32_t rng_seed;

    // KV mask geometry
    int64_t  n_kv;
    int64_t  n_kv_swa;
    int32_t  kq_mask_is_f16;
    int32_t  kq_mask_swa_is_f16;
    int32_t  n_swa;
    int32_t  swa_type;
    int32_t  n_pos_per_embd;

    // Pointers into ggml captured forward graph leaf buffers for THIS rank
    int32_t* d_inp_tokens;
    int32_t* d_inp_tokens2;
    int32_t* d_inp_tokens_m;
    int32_t* d_inp_tokens4;
    float*   d_inp_w1;
    float*   d_inp_w2;
    float*   d_inp_wm;
    float*   d_inp_w4;
    int32_t* d_inp_pos;
    int64_t* d_k_idxs;
    int64_t* d_v_idxs;
    int64_t* d_k_idxs_swa;
    int64_t* d_v_idxs_swa;
    void*    d_kq_mask;
    void*    d_kq_mask_swa;
    float*   d_logits;

    // Device arrays owned by runner
    GraphSlotData*  d_canvas;         // [L_padded + 1]
    GraphBlockData* d_blocks;         // [M_total]
    uint8_t*        d_slot_agreed;    // [L_padded + 1]
    int32_t*        d_pos_to_cell_base;
    int32_t*        d_cell_pos_base;
    uint8_t*        d_cell_valid_base;
    int32_t*        d_pos_to_cell_swa;
    int32_t*        d_cell_pos_swa;
    uint8_t*        d_cell_valid_swa;

    // Per-device AllReduce epoch pointer for TP graph loop
    int32_t*        d_epoch;
    int32_t         tp_cur_epoch;
    int32_t         tp_iter_seq;

    // Current pass scratch
    int32_t  cur_k;
    int32_t  sel_blocks[MAX_K];
    int32_t  block_starts[MAX_K];
    int32_t  dl_rel_block_starts[MAX_K];
    int32_t  dl_rel_earliest_dirty;
    int32_t  red_tok[MAX_W * 4];
    float    red_prob[MAX_W * 4];
    float    red_ent[MAX_W];
    int32_t  red_sampled[MAX_W];

    // TP Rank 0 intermediate shard reduction before merge
    float    sh_m[MAX_W * 4];
    int32_t  sh_t[MAX_W * 4];
    float    sh_Z[MAX_W];
    float    sh_S[MAX_W];
    float    sh_gval[MAX_W];
    int32_t  sh_gtok[MAX_W];

    // Mutable loop scalars
    int32_t  M_active;
    int32_t  confirmed_eog_blk;
    int32_t  earliest_unsettled;
    int32_t  earliest_dirty_pos;
    int32_t  burst_iter;
    int32_t  total_passes;
    int32_t  total_block_evals;
    int32_t  cumulative_work;
    int32_t  equilibrium_reached;
    int32_t  last_pass_flips;
    float    flip_hist[MAX_FLIP_HIST];
    int32_t  flip_hist_cnt;
    uint64_t rng_state;

    // Conditional graph handle for terminating WHILE loop on-device
    cudaGraphConditionalHandle h_while;
};

__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float next_unit_dev(uint64_t& s) {
    s = splitmix64_dev(s);
    double u = static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
    float f = static_cast<float>(u);
    if (f <= 1e-7f) f = 1e-7f;
    if (f >= 1.0f - 1e-7f) f = 1.0f - 1e-7f;
    return f;
}

__device__ __forceinline__ bool is_eog_dev(const DevGraphState* st, int32_t tok) {
    if (tok < 0) return false;
    for (int i = 0; i < st->n_eog; ++i) {
        if (st->eog_tokens[i] == tok) return true;
    }
    return false;
}

__device__ __forceinline__ bool is_masked_swa_dev(int32_t n_swa, int32_t swa_type, int32_t p0, int32_t p1) {
    if (swa_type == 0 || n_swa <= 0) return false;
    if (swa_type == 1) { // STANDARD
        return (p1 - p0) >= n_swa;
    }
    if (swa_type == 2) { // CHUNKED
        const int32_t chunk_start = (p1 / n_swa) * n_swa;
        return p0 < chunk_start;
    }
    return false;
}

__device__ __forceinline__ void compute_soft_weights_dev(
    const GraphSlotData& slot, bool slot_is_agreed, float block_staleness, int32_t fallback_tok,
    int32_t out_tok[4], float out_w[4]
) {
    const int32_t t0 = (slot.tok[0] >= 0) ? slot.tok[0] : fallback_tok;
    out_tok[0] = t0;
    out_tok[1] = (slot.tok[1] >= 0) ? slot.tok[1] : t0;
    out_tok[2] = (slot.tok[2] >= 0) ? slot.tok[2] : t0;
    out_tok[3] = (slot.tok[3] >= 0) ? slot.tok[3] : t0;

    if (slot_is_agreed ||
        slot.visits == 0 ||
        slot.prob[0] >= 0.45f ||
        slot.entropy <= 0.45f ||
        (slot.stable_streak >= 1 && block_staleness < 0.35f) ||
        slot.prob[1] <= 1e-2f) {
        out_w[0] = 1.0f; out_w[1] = 0.0f; out_w[2] = 0.0f; out_w[3] = 0.0f;
        return;
    }

    const float anneal = 1.0f / static_cast<float>(1 + slot.stable_streak);
    const float tau = fminf(0.35f, fmaxf(0.08f, (0.30f * slot.entropy + 0.25f * block_staleness) * anneal));
    const float inv_tau = 1.0f / tau;

    float raw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (slot.tok[c] >= 0 && slot.prob[c] > 1e-5f) {
            raw[c] = powf(fmaxf(1e-5f, slot.prob[c]), inv_tau);
            sum += raw[c];
        }
    }
    if (sum <= 1e-6f) {
        out_w[0] = 1.0f; out_w[1] = 0.0f; out_w[2] = 0.0f; out_w[3] = 0.0f;
        return;
    }
    const float inv_sum = 1.0f / sum;
    #pragma unroll
    for (int c = 0; c < 4; ++c) out_w[c] = raw[c] * inv_sum;
}

__device__ __forceinline__ void write_kv_idx_and_valid_dev(DevGraphState* st, int idx, int p) {
    if (st->d_k_idxs && st->d_pos_to_cell_base) {
        const int32_t cell = st->d_pos_to_cell_base[p];
        st->d_k_idxs[idx] = static_cast<int64_t>(cell);
        if (st->d_v_idxs) st->d_v_idxs[idx] = static_cast<int64_t>(cell);
        if (st->d_cell_valid_base && cell >= 0) st->d_cell_valid_base[cell] = 1;
    }
    if (st->d_k_idxs_swa && st->d_pos_to_cell_swa) {
        const int32_t cell_s = st->d_pos_to_cell_swa[p];
        st->d_k_idxs_swa[idx] = static_cast<int64_t>(cell_s);
        if (st->d_v_idxs_swa) st->d_v_idxs_swa[idx] = static_cast<int64_t>(cell_s);
        if (st->d_cell_valid_swa && cell_s >= 0) st->d_cell_valid_swa[cell_s] = 1;
    }
}

// Kernel 1 (Rank 0 / Single-GPU): Boltzmann Gumbel-top-k block selection + forward input prep
__global__ void diff_graph_prepare_pass_kernel(DevGraphState* st, TpGraphSync* tp_sync) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const int b = st->block_size;
    const int M_active = st->M_active;
    const int m_min = min(max(0, st->min_mutable_block), max(0, M_active - 1));
    const int k = min(max(1, M_active - m_min), st->k_req);
    st->cur_k = k;

    int earliest = M_active;
    for (int m = m_min; m < M_active; ++m) {
        const auto& blk = st->d_blocks[m];
        if (blk.visits == 0 || blk.fp_resid > 0.05f || blk.staleness > 0.15f) {
            earliest = m;
            break;
        }
    }
    st->earliest_unsettled = earliest;

    float best_keys[MAX_K];
    int32_t best_m[MAX_K];
    for (int j = 0; j < k; ++j) {
        best_keys[j] = -1e30f;
        best_m[j] = min(M_active - 1, m_min + j);
    }

    const float w_H   = 0.20f;
    const float w_FP  = 2.6f;
    const float w_S   = 2.4f;
    const float w_V   = 1.8f;
    const float w_age = 0.10f;
    const float beta  = fmaxf(0.1f, st->boltzmann_beta);
    const float eps_floor = fmaxf(1e-4f, st->boltzmann_floor);
    const int cur_iter = st->total_passes + 1;

    for (int m = m_min; m < M_active; ++m) {
        const auto& blk = st->d_blocks[m];
        const float unvisited = (blk.visits == 0) ? 1.0f : 0.0f;
        const float age = fminf(1.0f, static_cast<float>(cur_iter - static_cast<int>(blk.last_pass)) /
                                       static_cast<float>(max(1, M_active - m_min)));
        float F_m = w_V * unvisited + w_FP * blk.fp_resid + w_S * blk.staleness
                  + w_H * blk.mean_entropy * (blk.fp_resid > 0.0f || blk.staleness > 0.05f ? 1.0f : 0.15f)
                  + w_age * age;
        float eff_floor = eps_floor;

        if (m >= earliest) {
            const int dist = m - earliest;
            if (dist == 0) {
                F_m += 2.6f;
            } else if (dist < k) {
                F_m += 1.4f;
            } else {
                F_m *= expf(-1.1f * static_cast<float>(dist - k + 1));
            }
        } else if (blk.fp_resid == 0.0f && blk.staleness <= 0.05f && (earliest - m) > 16) {
            const float damp = 1.0f / (1.0f + 0.25f * static_cast<float>(earliest - m - 16));
            F_m *= damp;
            eff_floor *= damp;
        }

        const float score = expf(fminf(12.0f, beta * F_m)) + eff_floor;
        const float u = next_unit_dev(st->rng_state);
        const float gumbel = -logf(-logf(u));
        const float key = logf(score) + gumbel;

        if (key > best_keys[k - 1]) {
            int pos_ins = k - 1;
            while (pos_ins > 0 && key > best_keys[pos_ins - 1]) {
                best_keys[pos_ins] = best_keys[pos_ins - 1];
                best_m[pos_ins]    = best_m[pos_ins - 1];
                pos_ins--;
            }
            best_keys[pos_ins] = key;
            best_m[pos_ins]    = m;
        }
    }

    for (int i = 0; i < k; ++i) {
        for (int j = i + 1; j < k; ++j) {
            if (best_m[j] < best_m[i]) {
                int32_t tmp = best_m[i];
                best_m[i] = best_m[j];
                best_m[j] = tmp;
            }
        }
    }

    for (int j = 0; j < k; ++j) {
        const int m = best_m[j];
        st->sel_blocks[j] = m;
        int p0 = st->d_blocks[m].start_pos;

        if (m == earliest && st->d_blocks[m].staleness <= 0.15f) {
            int first_unagreed = -1;
            const int scan_end = M_active * b;
            for (int p = max(max(1, st->dl_base_pos), st->d_blocks[m].start_pos); p < scan_end; ++p) {
                if (!st->d_slot_agreed[p]) {
                    first_unagreed = p;
                    break;
                }
            }
            if (first_unagreed >= 1) {
                int max_p0 = M_active * b - b;
                if (j + 1 < k) {
                    max_p0 = min(max_p0, st->d_blocks[best_m[j + 1]].start_pos - b);
                }
                p0 = max(st->dl_base_pos, min(first_unagreed - 1, max_p0));
            }
        }
        st->block_starts[j] = p0;
        st->dl_rel_block_starts[j] = max(0, p0 - st->dl_base_pos);
        if (tp_sync) tp_sync->block_starts[j] = p0;

        for (int r = 0; r < b; ++r) {
            const int idx = j * b + r;
            const int p   = p0 + r;
            const int32_t abs_p = st->prompt_len + p;
            const int W_cur = k * b;
            st->d_inp_pos[idx] = abs_p;
            if (st->n_pos_per_embd == 4) {
                st->d_inp_pos[    W_cur + idx] = abs_p;
                st->d_inp_pos[2 * W_cur + idx] = abs_p;
                st->d_inp_pos[3 * W_cur + idx] = 0;
            }
            write_kv_idx_and_valid_dev(st, idx, p);

            const int m_owner = min(st->M_total - 1, p / b);
            int32_t st_tok[4];
            float   st_w[4];
            compute_soft_weights_dev(st->d_canvas[p], st->d_slot_agreed[p] != 0, st->d_blocks[m_owner].staleness, st->fallback_tok, st_tok, st_w);
            st->d_inp_tokens[idx] = st_tok[0];
            if (st->d_inp_tokens2)  st->d_inp_tokens2[idx]  = st_tok[1];
            if (st->d_inp_tokens_m) st->d_inp_tokens_m[idx] = st_tok[2];
            if (st->d_inp_tokens4)  st->d_inp_tokens4[idx]  = st_tok[3];
            if (st->d_inp_w1)       st->d_inp_w1[idx]       = st_w[0];
            if (st->d_inp_w2)       st->d_inp_w2[idx]       = st_w[1];
            if (st->d_inp_wm)       st->d_inp_wm[idx]       = st_w[2];
            if (st->d_inp_w4)       st->d_inp_w4[idx]       = st_w[3];

            if (tp_sync) {
                tp_sync->inp_pos[idx]      = abs_p;
                tp_sync->inp_tokens[idx]   = st_tok[0];
                tp_sync->inp_tokens2[idx]  = st_tok[1];
                tp_sync->inp_tokens_m[idx] = st_tok[2];
                tp_sync->inp_tokens4[idx]  = st_tok[3];
                tp_sync->inp_w1[idx]       = st_w[0];
                tp_sync->inp_w2[idx]       = st_w[1];
                tp_sync->inp_wm[idx]       = st_w[2];
                tp_sync->inp_w4[idx]       = st_w[3];
            }
        }

        const int m_lo = max(0, p0 / b);
        const int m_hi = min(M_active - 1, (p0 + b - 1) / b);
        for (int mm = m_lo; mm <= m_hi; ++mm) {
            st->d_blocks[mm].visits++;
            st->d_blocks[mm].last_pass = static_cast<uint32_t>(cur_iter);
            st->d_blocks[mm].staleness = 0.0f;
        }
        st->d_blocks[m].staleness = 0.0f;
        if (st->d_blocks[m].visits == 0) st->d_blocks[m].visits = 1;
        st->d_blocks[m].last_pass = static_cast<uint32_t>(cur_iter);
    }

    if (tp_sync) {
        if (st->d_epoch) {
            *(st->d_epoch) = st->tp_cur_epoch;
        }
        tp_sync->cur_epoch = st->tp_cur_epoch;
        tp_sync->cur_k = k;
        st->tp_iter_seq++;
        __threadfence_system();
        tp_sync->prep_seq = st->tp_iter_seq;
        __threadfence_system();
    }
}

// Kernel 1b (Rank 1 TP follower): Wait for Rank 0 prepared inputs & populate Rank 1 leaves + KV cells
__global__ void diff_graph_tp_rank1_prepare_kernel(DevGraphState* st, TpGraphSync* tp_sync) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    st->tp_iter_seq++;
    const int32_t target_seq = st->tp_iter_seq;
    while (tp_sync->prep_seq < target_seq) {
        __nanosleep(100);
    }
    __threadfence_system();

    const int k = tp_sync->cur_k;
    const int b = st->block_size;
    st->cur_k = k;
    st->tp_cur_epoch = tp_sync->cur_epoch;
    if (st->d_epoch) {
        *(st->d_epoch) = st->tp_cur_epoch;
    }

    for (int j = 0; j < k; ++j) {
        const int p0 = tp_sync->block_starts[j];
        const int W_cur = k * b;
        st->block_starts[j] = p0;
        st->dl_rel_block_starts[j] = max(0, p0 - st->dl_base_pos);
        for (int r = 0; r < b; ++r) {
            const int idx = j * b + r;
            const int p   = p0 + r;
            const int32_t abs_p = tp_sync->inp_pos[idx];
            st->d_inp_pos[idx] = abs_p;
            if (st->n_pos_per_embd == 4) {
                st->d_inp_pos[    W_cur + idx] = abs_p;
                st->d_inp_pos[2 * W_cur + idx] = abs_p;
                st->d_inp_pos[3 * W_cur + idx] = 0;
            }
            write_kv_idx_and_valid_dev(st, idx, p);

            st->d_inp_tokens[idx] = tp_sync->inp_tokens[idx];
            if (st->d_inp_tokens2)  st->d_inp_tokens2[idx]  = tp_sync->inp_tokens2[idx];
            if (st->d_inp_tokens_m) st->d_inp_tokens_m[idx] = tp_sync->inp_tokens_m[idx];
            if (st->d_inp_tokens4)  st->d_inp_tokens4[idx]  = tp_sync->inp_tokens4[idx];
            if (st->d_inp_w1)       st->d_inp_w1[idx]       = tp_sync->inp_w1[idx];
            if (st->d_inp_w2)       st->d_inp_w2[idx]       = tp_sync->inp_w2[idx];
            if (st->d_inp_wm)       st->d_inp_wm[idx]       = tp_sync->inp_wm[idx];
            if (st->d_inp_w4)       st->d_inp_w4[idx]       = tp_sync->inp_w4[idx];
        }
    }
}

// Kernel 2: Parallel KV attention mask update on device (shared by 1-GPU & multi-GPU TP ranks)
__global__ void diff_graph_fill_kq_mask_kernel(DevGraphState* st, bool is_swa) {
    const int64_t n_kv = is_swa ? st->n_kv_swa : st->n_kv;
    void* mask_ptr     = is_swa ? st->d_kq_mask_swa : st->d_kq_mask;
    const int32_t* cell_pos   = is_swa ? st->d_cell_pos_swa : st->d_cell_pos_base;
    const uint8_t* cell_valid = is_swa ? st->d_cell_valid_swa : st->d_cell_valid_base;
    const int32_t  is_f16     = is_swa ? st->kq_mask_swa_is_f16 : st->kq_mask_is_f16;

    if (!mask_ptr || !cell_pos || !cell_valid || n_kv <= 0) return;

    const int row = static_cast<int>(blockIdx.y);
    const int W   = st->cur_k * st->block_size;
    if (row >= W) return;

    const int32_t p1 = st->d_inp_pos[row];
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_kv) return;

    const int32_t p0 = cell_pos[col];
    bool keep = (cell_valid[col] != 0) && (p0 >= 0) && (p0 <= p1);
    if (keep && is_swa) {
        if (is_masked_swa_dev(st->n_swa, st->swa_type, p0, p1)) {
            keep = false;
        }
    }

    const int64_t out_idx = static_cast<int64_t>(row) * n_kv + col;
    if (is_f16) {
        reinterpret_cast<uint16_t*>(mask_ptr)[out_idx] = keep ? uint16_t(0x0000u) : uint16_t(0xfc00u);
    } else {
        reinterpret_cast<float*>(mask_ptr)[out_idx] = keep ? 0.0f : __int_as_float(0xff800000);
    }
}

__device__ __forceinline__ void ins_top4(float m[4], int32_t t[4], float val, int32_t idx) {
    if (val <= m[3]) return;
    if (val > m[0]) {
        m[3] = m[2]; t[3] = t[2]; m[2] = m[1]; t[2] = t[1]; m[1] = m[0]; t[1] = t[0]; m[0] = val; t[0] = idx;
    } else if (val > m[1]) {
        m[3] = m[2]; t[3] = t[2]; m[2] = m[1]; t[2] = t[1]; m[1] = val; t[1] = idx;
    } else if (val > m[2]) {
        m[3] = m[2]; t[3] = t[2]; m[2] = val; t[2] = idx;
    } else {
        m[3] = val; t[3] = idx;
    }
}

__device__ __forceinline__ void upd_online(float m[4], int32_t t[4], float& Z, float& S, float x, int32_t idx) {
    if (x > m[0]) {
        float d = m[0] - x;
        float e = (d > -20.0f) ? __expf(d) : 0.0f;
        S = (S + Z * d) * e;
        Z = Z * e + 1.0f;
        m[3] = m[2]; t[3] = t[2]; m[2] = m[1]; t[2] = t[1]; m[1] = m[0]; t[1] = t[0]; m[0] = x; t[0] = idx;
    } else {
        ins_top4(m, t, x, idx);
        float d = x - m[0];
        if (d > -20.0f) {
            float e = __expf(d);
            Z += e;
            S += d * e;
        }
    }
}

__device__ __forceinline__ void mrg_online(
    float m[4], int32_t t[4], float& Z, float& S,
    const float om[4], const int32_t ot[4], float oZ, float oS
) {
    if (ot[0] < 0) return;
    if (t[0] < 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { m[k] = om[k]; t[k] = ot[k]; }
        Z = oZ; S = oS; return;
    }
    float M = fmaxf(m[0], om[0]);
    float dA = m[0] - M;
    float dB = om[0] - M;
    float eA = (dA > -20.0f) ? __expf(dA) : 0.0f;
    float eB = (dB > -20.0f) ? __expf(dB) : 0.0f;
    S = eA * (S + dA * Z) + eB * (oS + dB * oZ);
    Z = Z * eA + oZ * eB;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (ot[k] >= 0) ins_top4(m, t, om[k], ot[k]);
    }
}

// Shared block-level online top-4 shard reduction (tid == 0..255)
__device__ void reduce_shard_online_dev(
    const float* row, int32_t vocab_off, int32_t vocab_cnt,
    float out_m[4], int32_t out_t[4], float& out_Z, float& out_S
) {
    const int tid = static_cast<int>(threadIdx.x);
    float l_m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t l_t[4] = {-1, -1, -1, -1};
    float l_Z = 0.0f, l_S = 0.0f;

    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15) == 0;
    if (aligned16) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int n4 = vocab_cnt / 4;
        for (int iv = tid; iv < n4; iv += blockDim.x) {
            float4 v = __ldg(row4 + iv);
            int32_t base = vocab_off + iv * 4;
            upd_online(l_m, l_t, l_Z, l_S, v.x, base + 0);
            upd_online(l_m, l_t, l_Z, l_S, v.y, base + 1);
            upd_online(l_m, l_t, l_Z, l_S, v.z, base + 2);
            upd_online(l_m, l_t, l_Z, l_S, v.w, base + 3);
        }
        for (int i = n4 * 4 + tid; i < vocab_cnt; i += blockDim.x) {
            upd_online(l_m, l_t, l_Z, l_S, __ldg(row + i), vocab_off + i);
        }
    } else {
        for (int i = tid; i < vocab_cnt; i += blockDim.x) {
            upd_online(l_m, l_t, l_Z, l_S, __ldg(row + i), vocab_off + i);
        }
    }

    unsigned int mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om[4]; int32_t ot[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            om[k] = __shfl_down_sync(mask, l_m[k], off);
            ot[k] = __shfl_down_sync(mask, l_t[k], off);
        }
        float oZ = __shfl_down_sync(mask, l_Z, off);
        float oS = __shfl_down_sync(mask, l_S, off);
        mrg_online(l_m, l_t, l_Z, l_S, om, ot, oZ, oS);
    }

    __shared__ float s_m[8][4];
    __shared__ int32_t s_t[8][4];
    __shared__ float s_Z[8], s_S[8];

    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0 && warp < 8) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { s_m[warp][k] = l_m[k]; s_t[warp][k] = l_t[k]; }
        s_Z[warp] = l_Z; s_S[warp] = l_S;
    }
    __syncthreads();

    if (warp == 0) {
        float wm[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t wt[4] = {-1, -1, -1, -1};
        float wZ = 0.0f, wS = 0.0f;
        const int nw = blockDim.x >> 5;
        if (lane < nw) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { wm[k] = s_m[lane][k]; wt[k] = s_t[lane][k]; }
            wZ = s_Z[lane]; wS = s_S[lane];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om[4]; int32_t ot[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                om[k] = __shfl_down_sync(mask, wm[k], off);
                ot[k] = __shfl_down_sync(mask, wt[k], off);
            }
            float oZ = __shfl_down_sync(mask, wZ, off);
            float oS = __shfl_down_sync(mask, wS, off);
            mrg_online(wm, wt, wZ, wS, om, ot, oZ, oS);
        }
        if (lane == 0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { out_m[k] = wm[k]; out_t[k] = wt[k]; }
            out_Z = wZ;
            out_S = wS;
        }
    }
}

// Shared block-level positional Gumbel-Max categorical sampler over [vocab_off, vocab_off + vocab_cnt)
__device__ void sample_gumbel_shard_dev(
    const DevGraphState* st, int row_idx,
    const float* row, int32_t vocab_off, int32_t vocab_cnt, float global_M0,
    float& out_gval, int32_t& out_gtok
) {
    const int b = st->block_size;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    unsigned int mask = 0xffffffffu;

    const int j = row_idx / b;
    const int r = row_idx % b;
    const int target_p = st->block_starts[j] + r + 1;
    const int abs_pos  = st->prompt_len + target_p;
    const uint64_t pos_key = static_cast<uint64_t>(st->rng_seed) ^
                             (static_cast<uint64_t>(abs_pos) * 0x9e3779b97f4a7c15ULL);

    const float temp = fmaxf(1e-4f, st->temp);
    const float inv_t = 1.0f / temp;
    const float min_p_cut = (st->min_p > 0.0f) ? (global_M0 + temp * logf(fmaxf(st->min_p, 1e-6f))) : -1e30f;

    float best_gval = -1e30f;
    int32_t best_tok = -1;
    for (int v = tid; v < vocab_cnt; v += blockDim.x) {
        float l = __ldg(row + v);
        if (l >= min_p_cut) {
            const int32_t gv_tok = vocab_off + v;
            uint64_t h = splitmix64_dev(pos_key ^ (static_cast<uint64_t>(gv_tok) * 0xbf58476d1ce4e5b9ULL));
            float u = static_cast<float>((h >> 40) + 1ULL) * (1.0f / 16777218.0f);
            float gv = l * inv_t - logf(-logf(u));
            if (gv > best_gval) {
                best_gval = gv;
                best_tok = gv_tok;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float og = __shfl_down_sync(mask, best_gval, off);
        int32_t ot = __shfl_down_sync(mask, best_tok, off);
        if (og > best_gval) { best_gval = og; best_tok = ot; }
    }
    __shared__ float sg[8];
    __shared__ int32_t st_tok[8];
    if (lane == 0 && warp < 8) { sg[warp] = best_gval; st_tok[warp] = best_tok; }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        float bg = (lane < nw) ? sg[lane] : -1e30f;
        int32_t bt = (lane < nw) ? st_tok[lane] : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float og = __shfl_down_sync(mask, bg, off);
            int32_t ot = __shfl_down_sync(mask, bt, off);
            if (og > bg) { bg = og; bt = ot; }
        }
        if (lane == 0) {
            out_gval = bg;
            out_gtok = bt;
        }
    }
}

__device__ __forceinline__ void finalize_top4_ent_dev(
    DevGraphState* st, int row_idx,
    const float wm[4], const int32_t wt[4], float wZ, float wS
) {
    float denom = (wZ > 1e-12f) ? wZ : 1.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        st->red_tok[row_idx * 4 + k] = (wt[k] >= 0) ? wt[k] : 0;
        float dk = wm[k] - wm[0];
        st->red_prob[row_idx * 4 + k] = (wt[k] >= 0 && dk > -20.0f) ? (__expf(dk) / denom) : 0.0f;
    }
    float ent = logf(denom) - (wS / denom);
    if (!(ent >= 0.0f)) ent = 0.0f;
    st->red_ent[row_idx] = fminf(1.5f, ent / 3.0f);
    st->red_sampled[row_idx] = (wt[0] >= 0) ? wt[0] : 0;
}

// Kernel 3 (Single-GPU Phase 4A): Full-vocab reduction + optional Gumbel-Max sampling
__global__ void diff_graph_reduce_sample_kernel(DevGraphState* st) {
    const int row_idx = static_cast<int>(blockIdx.x);
    const int W = st->cur_k * st->block_size;
    if (row_idx >= W) return;

    const float* row = st->d_logits + static_cast<size_t>(row_idx) * static_cast<size_t>(st->logits_vocab_cnt);
    float wm[4]; int32_t wt[4]; float wZ = 0.0f, wS = 0.0f;
    reduce_shard_online_dev(row, 0, st->logits_vocab_cnt, wm, wt, wZ, wS);

    __shared__ float s_M0;
    if (threadIdx.x == 0) {
        s_M0 = wm[0];
        finalize_top4_ent_dev(st, row_idx, wm, wt, wZ, wS);
    }
    __syncthreads();

    if (st->temp <= 0.0f) return;

    float gval = -1e30f; int32_t gtok = -1;
    sample_gumbel_shard_dev(st, row_idx, row, 0, st->logits_vocab_cnt, s_M0, gval, gtok);
    if (threadIdx.x == 0 && gtok >= 0 && gval > -1e29f) {
        st->red_sampled[row_idx] = gtok;
    }
}

// Kernels 3-TP (Phase 4B): Symmetric Sharded Online Top-4 + Gumbel-Max across 2 GPUs
__global__ void diff_graph_tp_shard_phase1_kernel(DevGraphState* st, TpGraphSync* tp_sync, int rank) {
    const int row_idx = static_cast<int>(blockIdx.x);
    const int W = st->cur_k * st->block_size;
    if (row_idx >= W || st->logits_vocab_cnt <= 0) return;

    const float* row = st->d_logits + static_cast<size_t>(row_idx) * static_cast<size_t>(st->logits_vocab_cnt);
    float wm[4]; int32_t wt[4]; float wZ = 0.0f, wS = 0.0f;
    reduce_shard_online_dev(row, st->logits_vocab_off, st->logits_vocab_cnt, wm, wt, wZ, wS);

    if (threadIdx.x == 0) {
        if (rank == 0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                st->sh_m[row_idx * 4 + k] = wm[k];
                st->sh_t[row_idx * 4 + k] = wt[k];
            }
            st->sh_Z[row_idx] = wZ;
            st->sh_S[row_idx] = wS;
            tp_sync->r0_M0[row_idx] = wm[0];
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                tp_sync->r1_topv[row_idx * 4 + k] = wm[k];
                tp_sync->r1_topt[row_idx * 4 + k] = wt[k];
            }
            tp_sync->r1_denom[row_idx]    = wZ;
            tp_sync->r1_sum_wlog[row_idx] = wS;
            tp_sync->r1_M0[row_idx]       = wm[0];
            tp_sync->r1_best_gval[row_idx] = -1e30f;
            tp_sync->r1_best_gtok[row_idx] = -1;
        }
    }
}

__global__ void diff_graph_tp_signal_m0_kernel(DevGraphState* st, TpGraphSync* tp_sync, int rank) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    __threadfence_system();
    if (rank == 0) {
        tp_sync->r0_M0_ready = st->tp_cur_epoch;
    } else {
        tp_sync->r1_M0_ready = st->tp_cur_epoch;
    }
    __threadfence_system();
}

__global__ void diff_graph_tp_shard_phase2_gumbel_kernel(DevGraphState* st, TpGraphSync* tp_sync, int rank, bool peer_has_shard) {
    const int row_idx = static_cast<int>(blockIdx.x);
    const int W = st->cur_k * st->block_size;
    if (row_idx >= W || st->logits_vocab_cnt <= 0 || st->temp <= 0.0f) return;

    __shared__ float s_global_M0;
    if (threadIdx.x == 0) {
        float m_mine = (rank == 0) ? st->sh_m[row_idx * 4] : tp_sync->r1_M0[row_idx];
        if (peer_has_shard) {
            if (rank == 0) {
                while (tp_sync->r1_M0_ready != st->tp_cur_epoch) __nanosleep(100);
                __threadfence_system();
                m_mine = fmaxf(m_mine, tp_sync->r1_M0[row_idx]);
            } else {
                while (tp_sync->r0_M0_ready != st->tp_cur_epoch) __nanosleep(100);
                __threadfence_system();
                m_mine = fmaxf(m_mine, tp_sync->r0_M0[row_idx]);
            }
        }
        s_global_M0 = m_mine;
    }
    __syncthreads();

    const float* row = st->d_logits + static_cast<size_t>(row_idx) * static_cast<size_t>(st->logits_vocab_cnt);
    float gval = -1e30f; int32_t gtok = -1;
    sample_gumbel_shard_dev(st, row_idx, row, st->logits_vocab_off, st->logits_vocab_cnt, s_global_M0, gval, gtok);
    if (threadIdx.x == 0) {
        if (rank == 0) {
            st->sh_gval[row_idx] = gval;
            st->sh_gtok[row_idx] = gtok;
        } else {
            tp_sync->r1_best_gval[row_idx] = gval;
            tp_sync->r1_best_gtok[row_idx] = gtok;
        }
    }
}

__global__ void diff_graph_tp_rank1_finish_reduce_kernel(DevGraphState* st, TpGraphSync* tp_sync, int has_shard) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (!has_shard) {
        const int W = st->cur_k * st->block_size;
        for (int i = 0; i < W; ++i) {
            tp_sync->r1_topt[i * 4]     = -1;
            tp_sync->r1_denom[i]        = 0.0f;
            tp_sync->r1_sum_wlog[i]     = 0.0f;
            tp_sync->r1_best_gtok[i]    = -1;
            tp_sync->r1_best_gval[i]    = -1e30f;
        }
        tp_sync->r1_M0_ready = st->tp_cur_epoch;
    }
    __threadfence_system();
    tp_sync->rank1_ready = st->tp_cur_epoch;
    __threadfence_system();
}

__device__ __forceinline__ void recompute_block_stats_dev(DevGraphState* st, int m) {
    auto& blk = st->d_blocks[m];
    float sum_h = 0.0f, sum_err = 0.0f;
    int unagreed = 0;
    uint8_t eog = 0;
    const int p0 = blk.start_pos;
    const int p1 = min(st->L_padded, p0 + blk.len);
    const int cnt = max(1, p1 - p0);
    for (int p = p0; p < p1; ++p) {
        const auto& sl = st->d_canvas[p];
        sum_h += sl.entropy;
        float p0v = fminf(1.0f, fmaxf(0.0f, sl.prob[0]));
        sum_err += (1.0f - p0v);
        if (!st->d_slot_agreed[p]) unagreed++;
        if (is_eog_dev(st, sl.tok[0])) eog = 1;
    }
    blk.mean_entropy = sum_h / static_cast<float>(cnt);
    blk.mean_err     = sum_err / static_cast<float>(cnt);
    blk.fp_resid     = static_cast<float>(unagreed) / static_cast<float>(cnt);
    blk.has_eog      = eog;
}

__device__ void update_state_common_dev(DevGraphState* st) {
    const int k = st->cur_k;
    const int b = st->block_size;
    int M_active = st->M_active;

    st->total_passes++;
    st->total_block_evals += k;
    st->cumulative_work += k * b;

    int pass_flips = 0;
    int earliest_dirty = 0x7fffffff;

    for (int j = 0; j < k; ++j) {
        const int m  = st->sel_blocks[j];
        const int p0 = st->block_starts[j];
        int interior_flips = 0, boundary_flip = 0;
        float kl_shift_sum = 0.0f;
        bool upstream_flipped_in_blk = false;
        const bool base_consistent = (p0 == 0) || (st->d_slot_agreed[p0] != 0);

        for (int r = 0; r < b; ++r) {
            const int row = j * b + r;
            if (st->d_inp_w1 && st->d_inp_w1[row] < 0.9999f) {
                upstream_flipped_in_blk = true;
            }
            const int target_p = p0 + r + 1;
            if (target_p >= st->L_padded) continue;

            int32_t tok0 = st->red_tok[row * 4];
            if (st->temp > 0.0f && st->red_sampled[row] >= 0) {
                tok0 = st->red_sampled[row];
            }
            if (tok0 < 0) tok0 = st->fallback_tok;

            auto& dst = st->d_canvas[target_p];
            const int32_t old_tok = dst.tok[0];
            const bool tok_changed = (old_tok != tok0);
            const bool flipped = (dst.visits == 0) || tok_changed;

            st->d_slot_agreed[target_p] = (base_consistent && !upstream_flipped_in_blk) ? 1 : 0;

            if (!flipped) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int32_t rt = (c == 0) ? tok0 : st->red_tok[row * 4 + c];
                    dst.tok[c]  = (rt >= 0) ? rt : tok0;
                    dst.prob[c] = 0.5f * dst.prob[c] + 0.5f * st->red_prob[row * 4 + c];
                }
                dst.entropy = 0.5f * dst.entropy + 0.5f * st->red_ent[row];
                dst.stable_streak = static_cast<uint16_t>(min(65535, static_cast<int>(dst.stable_streak) + 1));
            } else {
                const float p_old = fmaxf(1e-4f, dst.prob[0]);
                const float p_new = fmaxf(1e-4f, st->red_prob[row * 4]);
                kl_shift_sum += fabsf(p_new - p_old);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int32_t rt = (c == 0) ? tok0 : st->red_tok[row * 4 + c];
                    dst.tok[c]  = (rt >= 0) ? rt : tok0;
                    dst.prob[c] = st->red_prob[row * 4 + c];
                }
                dst.entropy = st->red_ent[row];
                dst.stable_streak = 0;
                if (tok_changed) {
                    pass_flips++;
                    if (r < b - 1) {
                        interior_flips++;
                        upstream_flipped_in_blk = true;
                    } else {
                        boundary_flip++;
                    }
                    earliest_dirty = min(earliest_dirty, target_p);
                }
            }
            dst.visits = static_cast<uint16_t>(min(65535, static_cast<int>(dst.visits) + 1));
        }

        if (m < st->earliest_unsettled && (interior_flips + boundary_flip) > 0 && earliest_dirty < st->L_padded) {
            for (int p_dn = earliest_dirty + 1; p_dn < M_active * b; ++p_dn) {
                st->d_slot_agreed[p_dn] = 0;
            }
        }

        const int m_lo = max(0, p0 / b);
        const int m_hi = min(M_active - 1, (p0 + b) / b);
        for (int mm = m_lo; mm <= m_hi; ++mm) {
            recompute_block_stats_dev(st, mm);
        }

        const int total_block_flips = interior_flips + boundary_flip;
        if (total_block_flips > 0 && m < st->earliest_unsettled) {
            const float delta_F = (static_cast<float>(total_block_flips) / static_cast<float>(b)) * (1.2f + kl_shift_sum);
            const int dn_end = min(M_active, m + 8);
            for (int m_dn = m + 1; m_dn < dn_end; ++m_dn) {
                const float ripple = delta_F * expf(-0.55f * static_cast<float>(m_dn - m));
                if (ripple > 0.08f) st->d_blocks[m_dn].staleness += ripple;
            }
        }
        if (st->d_blocks[m].visits <= 2 && st->d_blocks[m].mean_entropy > 0.85f && st->d_blocks[m].mean_err > 0.88f && m > st->min_mutable_block) {
            st->d_blocks[m - 1].staleness += 0.30f * (st->d_blocks[m].mean_entropy - 0.85f);
        }
    }

    st->earliest_dirty_pos = earliest_dirty;
    st->dl_rel_earliest_dirty = (earliest_dirty == 0x7fffffff)
        ? 0x7fffffff
        : max(0, earliest_dirty - st->dl_base_pos);
    st->last_pass_flips = pass_flips;

    int confirmed_eog_blk = -1;
    const int dl_M_lim = (st->deltalog_ok && st->dl_max_tokens > 2 * b)
        ? min(st->M_total, (st->dl_base_pos + st->dl_max_tokens - b) / b)
        : st->M_total;
    if (st->canvas_eog_trim) {
        for (int m = 0; m < M_active; ++m) {
            if (st->d_blocks[m].has_eog && st->d_blocks[m].visits >= 1 && st->d_blocks[m].fp_resid <= 0.05f) {
                confirmed_eog_blk = m;
                break;
            }
        }
    }
    if (confirmed_eog_blk >= 0) {
        M_active = min(dl_M_lim, max(st->k_req, confirmed_eog_blk + 1));
    } else if ((st->canvas_eog_trim || dl_M_lim < st->M_total) && M_active < dl_M_lim) {
        int unsettled_prefix = 0;
        const int check_end = max(max(1, st->min_mutable_block), M_active - st->k_req);
        for (int m = st->min_mutable_block; m < check_end; ++m) {
            const auto& blk = st->d_blocks[m];
            if (blk.visits == 0 || blk.fp_resid > 0.05f || blk.staleness > 0.15f) unsettled_prefix++;
        }
        if (unsettled_prefix == 0) {
            M_active = min(dl_M_lim, M_active + max(st->k_req * 2, 2));
        }
    }
    st->M_active = M_active;
    st->confirmed_eog_blk = confirmed_eog_blk;

    const float flip_rate = static_cast<float>(pass_flips) / static_cast<float>(max(1, k * b));
    const int win = min(MAX_FLIP_HIST, max(4, M_active / 4));
    if (st->flip_hist_cnt < win) {
        st->flip_hist[st->flip_hist_cnt++] = flip_rate;
    } else {
        for (int i = 1; i < win; ++i) st->flip_hist[i - 1] = st->flip_hist[i];
        st->flip_hist[win - 1] = flip_rate;
    }
    float rolling_flip = 0.0f;
    for (int i = 0; i < st->flip_hist_cnt; ++i) rolling_flip += st->flip_hist[i];
    rolling_flip /= static_cast<float>(max(1, st->flip_hist_cnt));

    const int check_blocks = (confirmed_eog_blk >= 0) ? (confirmed_eog_blk + 1) : M_active;
    bool all_visited = true;
    float sum_fp_resid = 0.0f, max_fp_resid = 0.0f, max_stale = 0.0f;
    bool has_eog = (confirmed_eog_blk >= 0);
    for (int m = 0; m < check_blocks; ++m) {
        const auto& blk = st->d_blocks[m];
        if (blk.visits == 0) all_visited = false;
        sum_fp_resid += blk.fp_resid;
        max_fp_resid = fmaxf(max_fp_resid, blk.fp_resid);
        max_stale    = fmaxf(max_stale, blk.staleness);
        if (blk.has_eog && blk.visits >= 1 && blk.fp_resid <= 0.05f) has_eog = true;
    }
    const float mean_fp_resid = sum_fp_resid / static_cast<float>(max(1, check_blocks));
    const bool span_complete = (!st->canvas_eog_trim) || (M_active == st->M_total) || has_eog;
    const bool eq = all_visited && span_complete &&
                    (mean_fp_resid <= st->eq_err_thresh) &&
                    (max_fp_resid <= 0.25f) &&
                    (max_stale <= 0.15f) &&
                    (pass_flips == 0 || rolling_flip <= 0.02f || has_eog);

    st->equilibrium_reached = eq ? 1 : 0;
    st->burst_iter++;
}

__global__ void diff_graph_update_state_kernel(DevGraphState* st) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    update_state_common_dev(st);
}

// Kernel 4-TP (Rank 0): Wait for Rank 1 logits summary, merge shards, update diffusion state
__global__ void diff_graph_tp_rank0_merge_update_kernel(DevGraphState* st, TpGraphSync* tp_sync) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    while (tp_sync->rank1_ready != st->tp_cur_epoch) {
        __nanosleep(100);
    }
    __threadfence_system();

    const int W = st->cur_k * st->block_size;
    for (int row = 0; row < W; ++row) {
        float wm[4]; int32_t wt[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            wm[c] = st->sh_m[row * 4 + c];
            wt[c] = st->sh_t[row * 4 + c];
        }
        float wZ = st->sh_Z[row];
        float wS = st->sh_S[row];

        if (tp_sync->r1_topt[row * 4] >= 0) {
            float om[4]; int32_t ot[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                om[c] = tp_sync->r1_topv[row * 4 + c];
                ot[c] = tp_sync->r1_topt[row * 4 + c];
            }
            mrg_online(wm, wt, wZ, wS, om, ot, tp_sync->r1_denom[row], tp_sync->r1_sum_wlog[row]);
        }
        finalize_top4_ent_dev(st, row, wm, wt, wZ, wS);

        if (st->temp > 0.0f) {
            float   best_gv = st->sh_gval[row];
            int32_t best_gt = st->sh_gtok[row];
            if (tp_sync->r1_best_gtok[row] >= 0 && tp_sync->r1_best_gval[row] > best_gv) {
                best_gv = tp_sync->r1_best_gval[row];
                best_gt = tp_sync->r1_best_gtok[row];
            }
            if (best_gt >= 0 && best_gv > -1e29f) {
                st->red_sampled[row] = best_gt;
            }
        }
    }

    update_state_common_dev(st);
    tp_sync->earliest_dirty_pos = st->earliest_dirty_pos;
    __threadfence_system();
}

// Kernel 5 (Rank 0 / Single-GPU): Evaluate loop condition AFTER DeltaLog invalidation & broadcast to Rank 1
__global__ void diff_graph_check_cond_kernel(DevGraphState* st, TpGraphSync* tp_sync) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int32_t max_active_kv_tokens = static_cast<int32_t>(st->n_kv) - st->prompt_len;
    const bool kv_window_ok = (st->n_kv <= 0) || (st->M_active * st->block_size <= max_active_kv_tokens);
    bool dl_window_ok = true;
    if (st->deltalog_ok && st->dl_max_tokens > 4 * st->block_size &&
        st->M_total * st->block_size > st->dl_base_pos + st->dl_max_tokens - 2 * st->block_size) {
        const int32_t active_rel = st->M_active * st->block_size - st->dl_base_pos;
        const int32_t trigger = max(4 * st->block_size, st->dl_max_tokens - max(8 * st->block_size, st->dl_max_tokens / 4));
        if (active_rel >= trigger && st->earliest_unsettled > st->min_mutable_block + 8) {
            dl_window_ok = false;
        }
    }
    const bool frontier_ok = (!st->exit_on_frontier_expand) || (st->M_active <= st->burst_start_M_active);
    const bool keep_going = (!st->equilibrium_reached) &&
                            (st->burst_iter < st->burst_limit) &&
                            (st->total_passes < st->max_iters) &&
                            kv_window_ok &&
                            dl_window_ok &&
                            frontier_ok;

    if (tp_sync) {
        const int32_t cur_ep = st->tp_cur_epoch;
        const int32_t next_ep = cur_ep + 1;
        if (keep_going) {
            st->tp_cur_epoch = next_ep;
            tp_sync->cur_epoch = next_ep;
        }
        __threadfence_system();
        tp_sync->go_epoch = keep_going ? next_ep : -1;
        __threadfence_system();
    }
    cudaGraphSetConditional(st->h_while, keep_going ? 1u : 0u);
}

// Kernel 5b (Rank 1 TP follower): Wait for Rank 0 loop continuation decision
__global__ void diff_graph_tp_rank1_wait_decision_kernel(DevGraphState* st, TpGraphSync* tp_sync) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int32_t cur_ep = st->tp_cur_epoch;
    int32_t g = tp_sync->go_epoch;
    while (g == cur_ep) {
        __nanosleep(100);
        g = tp_sync->go_epoch;
    }
    __threadfence_system();
    st->earliest_dirty_pos = tp_sync->earliest_dirty_pos;
    st->dl_rel_earliest_dirty = (st->earliest_dirty_pos == 0x7fffffff)
        ? 0x7fffffff
        : max(0, st->earliest_dirty_pos - st->dl_base_pos);
    if (g > 0) {
        st->tp_cur_epoch = g;
        cudaGraphSetConditional(st->h_while, 1u);
    } else {
        cudaGraphSetConditional(st->h_while, 0u);
    }
}

static bool get_sink_nodes(cudaGraph_t graph, std::vector<cudaGraphNode_t>& out_sinks) {
    out_sinks.clear();
    size_t num_nodes = 0;
    if (cudaGraphGetNodes(graph, nullptr, &num_nodes) != cudaSuccess || num_nodes == 0) return true;
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    if (cudaGraphGetNodes(graph, nodes.data(), &num_nodes) != cudaSuccess) return false;

    for (size_t i = 0; i < num_nodes; ++i) {
        size_t num_deps = 0;
        cudaGraphNodeGetDependentNodes(nodes[i], nullptr, nullptr, &num_deps);
        if (num_deps == 0) out_sinks.push_back(nodes[i]);
    }
    return true;
}

} // namespace

struct Cuda13GraphLoopRunner::Impl {
    llama_diffusion_graph_io io{};

    cudaGraph_t     main_graphs[MAX_DEVS] = {};
    cudaGraphExec_t main_execs[MAX_DEVS]  = {};
    cudaGraphConditionalHandle h_whiles[MAX_DEVS] = {};

    DevGraphState* d_states[MAX_DEVS] = {};
    DevGraphState  h_states[MAX_DEVS] = {};
    int32_t*       d_epochs[MAX_DEVS] = {};

    TpGraphSync*   h_tp_sync = nullptr;
    TpGraphSync*   d_tp_sync = nullptr;
    int32_t        tp_next_epoch = 1;

    std::vector<int32_t> h_pos_to_cell_base;
    std::vector<int32_t> h_cell_pos_base;
    std::vector<uint8_t> h_cell_valid_base;
    std::vector<int32_t> h_pos_to_cell_swa;
    std::vector<int32_t> h_cell_pos_swa;
    std::vector<uint8_t> h_cell_valid_swa;

    void free_all() {
        const int n_devs = std::clamp(io.n_devs > 0 ? io.n_devs : (io.device_id >= 0 ? 1 : 0), 0, MAX_DEVS);
        for (int r = 0; r < MAX_DEVS; ++r) {
            const int32_t dev = (r < n_devs) ? io.dev_ids[r] : -1;
            if (dev >= 0) cudaSetDevice(dev);
            if (main_execs[r])  { cudaGraphExecDestroy(main_execs[r]); main_execs[r] = nullptr; }
            if (main_graphs[r]) { cudaGraphDestroy(main_graphs[r]);    main_graphs[r] = nullptr; }
            if (io.owns_cuda_graphs && r < n_devs && io.dev_cuda_graphs[r]) {
                cudaGraphDestroy(static_cast<cudaGraph_t>(io.dev_cuda_graphs[r]));
                io.dev_cuda_graphs[r] = nullptr;
            }
            if (d_epochs[r]) { cudaFree(d_epochs[r]); d_epochs[r] = nullptr; }
            auto& hs = h_states[r];
            if (d_states[r]) {
                if (hs.d_canvas)          cudaFree(hs.d_canvas);
                if (hs.d_blocks)          cudaFree(hs.d_blocks);
                if (hs.d_slot_agreed)     cudaFree(hs.d_slot_agreed);
                if (hs.d_pos_to_cell_base) cudaFree(hs.d_pos_to_cell_base);
                if (hs.d_cell_pos_base)   cudaFree(hs.d_cell_pos_base);
                if (hs.d_cell_valid_base) cudaFree(hs.d_cell_valid_base);
                if (hs.d_pos_to_cell_swa) cudaFree(hs.d_pos_to_cell_swa);
                if (hs.d_cell_pos_swa)    cudaFree(hs.d_cell_pos_swa);
                if (hs.d_cell_valid_swa)  cudaFree(hs.d_cell_valid_swa);
                cudaFree(d_states[r]);
                d_states[r] = nullptr;
            }
            std::memset(&hs, 0, sizeof(hs));
            h_whiles[r] = 0;
        }
        if (h_tp_sync) {
            cudaFreeHost(h_tp_sync);
            h_tp_sync = nullptr;
            d_tp_sync = nullptr;
        }
        io = {};
    }
};

Cuda13GraphLoopRunner::Cuda13GraphLoopRunner() : impl_(new Impl()) {}
Cuda13GraphLoopRunner::~Cuda13GraphLoopRunner() { release(); delete impl_; }

void Cuda13GraphLoopRunner::release() {
    if (impl_) impl_->free_all();
    ready_ = false;
}

static bool dev_alloc_zero(void** p, size_t bytes) {
    if (bytes == 0) { *p = nullptr; return true; }
    return cudaMalloc(p, bytes) == cudaSuccess;
}

bool Cuda13GraphLoopRunner::prepare(
    llama_context* raw_ctx, const llama_diffusion_graph_io& io, const CudaGraphLoopParams& params
) {
    if (!raw_ctx || !io.valid) return false;
    const int n_devs = (io.n_devs > 0) ? io.n_devs : 1;
    if (n_devs < 1 || n_devs > 2) return false;
    if (io.n_tokens <= 0 || io.n_tokens > MAX_W || params.k_req > MAX_K || params.block_size > MAX_B) return false;

    for (int r = 0; r < n_devs; ++r) {
        if (io.dev_ids[r] < 0 || !io.dev_cuda_graphs[r] || !io.dev_cuda_streams[r] ||
            !io.dev_tokens[r] || !io.dev_pos[r]) {
            return false;
        }
    }

    if (ready_ &&
        !io.owns_cuda_graphs &&
        impl_->io.n_devs == n_devs &&
        impl_->io.dev_ids[0] == io.dev_ids[0] &&
        impl_->io.dev_cuda_graphs[0] == io.dev_cuda_graphs[0] &&
        impl_->io.n_kv == io.n_kv &&
        impl_->io.n_kv_swa == io.n_kv_swa &&
        impl_->io.d_logits == io.d_logits) {
        return true;
    }

    // Preserve external d_epochs if already owned before free_all clears them: if prepare()
    // is entered with io.owns_cuda_graphs == true (TP capture already referenced d_epochs[]!),
    // prepare_any() already allocated d_epochs cleanly or we take ownership carefully.
    int32_t* pre_epochs[MAX_DEVS] = {};
    if (io.owns_cuda_graphs) {
        for (int r = 0; r < n_devs; ++r) {
            pre_epochs[r] = impl_->d_epochs[r];
            impl_->d_epochs[r] = nullptr;
        }
    }
    release();
    if (io.owns_cuda_graphs) {
        for (int r = 0; r < n_devs; ++r) impl_->d_epochs[r] = pre_epochs[r];
    }

    impl_->io = io;
    impl_->io.n_devs = n_devs;
    impl_->tp_next_epoch = std::max(1, io.tp_base_epoch);

    if (n_devs > 1) {
        cudaSetDevice(io.dev_ids[0]);
        if (cudaHostAlloc(reinterpret_cast<void**>(&impl_->h_tp_sync), sizeof(TpGraphSync),
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(reinterpret_cast<void**>(&impl_->d_tp_sync), impl_->h_tp_sync, 0) != cudaSuccess) {
            release();
            return false;
        }
        std::memset(impl_->h_tp_sync, 0, sizeof(TpGraphSync));
    }

    for (int r = 0; r < n_devs; ++r) {
        cudaSetDevice(io.dev_ids[r]);
        auto& hs = impl_->h_states[r];
        std::memset(&hs, 0, sizeof(hs));
        hs.prompt_len         = params.prompt_len;
        hs.n_predict          = params.n_predict;
        hs.block_size         = params.block_size;
        hs.k_req              = params.k_req;
        hs.L_padded           = params.L_padded;
        hs.M_total            = params.M_total;
        hs.max_iters          = params.max_iters;
        hs.burst_limit        = std::max(1, params.burst_limit);
        hs.fallback_tok       = params.fallback_tok;
        hs.deltalog_ok        = params.deltalog_ok;
        hs.dl_max_tokens      = params.dl_max_tokens;
        hs.dl_base_pos        = params.dl_base_pos;
        hs.min_mutable_block  = params.min_mutable_block;
        hs.canvas_eog_trim    = params.canvas_eog_trim;
        hs.n_vocab            = io.n_vocab;
        hs.logits_vocab_off   = io.logits_vocab_off[r];
        hs.logits_vocab_cnt   = io.logits_vocab_cnt[r];
        hs.n_eog              = std::min<int32_t>(MAX_EOG, static_cast<int32_t>(params.eog_tokens.size()));
        for (int i = 0; i < hs.n_eog; ++i) hs.eog_tokens[i] = params.eog_tokens[i];
        hs.boltzmann_beta     = params.boltzmann_beta;
        hs.boltzmann_floor    = params.boltzmann_floor;
        hs.eq_err_thresh      = params.eq_err_thresh;
        hs.eq_entropy_thresh  = params.eq_entropy_thresh;
        hs.temp               = params.temp;
        hs.min_p              = params.min_p;
        hs.rng_seed           = params.rng_seed;
        hs.n_kv               = io.n_kv;
        hs.n_kv_swa           = io.n_kv_swa;
        hs.kq_mask_is_f16     = io.kq_mask_is_f16;
        hs.kq_mask_swa_is_f16 = io.kq_mask_swa_is_f16;
        hs.n_swa              = io.n_swa;
        hs.swa_type           = io.swa_type;
        hs.n_pos_per_embd     = (io.n_pos_per_embd > 0) ? io.n_pos_per_embd : 1;

        hs.d_inp_tokens   = io.dev_tokens[r];
        hs.d_inp_tokens2  = io.dev_tokens2[r];
        hs.d_inp_tokens_m = io.dev_tokens_m[r];
        hs.d_inp_tokens4  = io.dev_tokens4[r];
        hs.d_inp_w1       = io.dev_w1[r];
        hs.d_inp_w2       = io.dev_w2[r];
        hs.d_inp_wm       = io.dev_wm[r];
        hs.d_inp_w4       = io.dev_w4[r];
        hs.d_inp_pos      = io.dev_pos[r];
        hs.d_k_idxs       = io.dev_k_idxs[r];
        hs.d_v_idxs       = io.dev_v_idxs[r];
        hs.d_k_idxs_swa   = io.dev_k_idxs_swa[r];
        hs.d_v_idxs_swa   = io.dev_v_idxs_swa[r];
        hs.d_kq_mask      = io.dev_kq_mask[r];
        hs.d_kq_mask_swa  = io.dev_kq_mask_swa[r];
        hs.d_logits       = io.dev_logits[r];
        hs.d_epoch        = impl_->d_epochs[r];

        bool ok = dev_alloc_zero(reinterpret_cast<void**>(&impl_->d_states[r]), sizeof(DevGraphState)) &&
                  dev_alloc_zero(reinterpret_cast<void**>(&hs.d_pos_to_cell_base), static_cast<size_t>(params.L_padded) * sizeof(int32_t)) &&
                  dev_alloc_zero(reinterpret_cast<void**>(&hs.d_cell_pos_base), static_cast<size_t>(std::max<int64_t>(0, io.n_kv)) * sizeof(int32_t)) &&
                  dev_alloc_zero(reinterpret_cast<void**>(&hs.d_cell_valid_base), static_cast<size_t>(std::max<int64_t>(0, io.n_kv)) * sizeof(uint8_t)) &&
                  dev_alloc_zero(reinterpret_cast<void**>(&hs.d_pos_to_cell_swa), static_cast<size_t>(io.n_kv_swa > 0 ? params.L_padded : 0) * sizeof(int32_t)) &&
                  dev_alloc_zero(reinterpret_cast<void**>(&hs.d_cell_pos_swa), static_cast<size_t>(std::max<int64_t>(0, io.n_kv_swa)) * sizeof(int32_t)) &&
                  dev_alloc_zero(reinterpret_cast<void**>(&hs.d_cell_valid_swa), static_cast<size_t>(std::max<int64_t>(0, io.n_kv_swa)) * sizeof(uint8_t));
        if (r == 0) {
            ok = ok &&
                 dev_alloc_zero(reinterpret_cast<void**>(&hs.d_canvas), static_cast<size_t>(params.L_padded + 1) * sizeof(GraphSlotData)) &&
                 dev_alloc_zero(reinterpret_cast<void**>(&hs.d_blocks), static_cast<size_t>(params.M_total) * sizeof(GraphBlockData)) &&
                 dev_alloc_zero(reinterpret_cast<void**>(&hs.d_slot_agreed), static_cast<size_t>(params.L_padded + 1) * sizeof(uint8_t));
        }
        if (!ok) {
            release();
            return false;
        }
    }

    // Build CUDA 13 Conditional WHILE Graph on each device in [0, n_devs)
    for (int r = 0; r < n_devs; ++r) {
        cudaSetDevice(io.dev_ids[r]);
        cudaStream_t stream = static_cast<cudaStream_t>(io.dev_cuda_streams[r]);

        if (cudaGraphCreate(&impl_->main_graphs[r], 0) != cudaSuccess) { release(); return false; }
        if (cudaGraphConditionalHandleCreate(&impl_->h_whiles[r], impl_->main_graphs[r], 1, cudaGraphCondAssignDefault) != cudaSuccess) {
            release(); return false;
        }
        impl_->h_states[r].h_while = impl_->h_whiles[r];

        cudaGraphNodeParams np{};
        np.type               = cudaGraphNodeTypeConditional;
        np.conditional.handle = impl_->h_whiles[r];
        np.conditional.type   = cudaGraphCondTypeWhile;
        np.conditional.size   = 1;

        cudaGraphNode_t while_node = nullptr;
        if (cudaGraphAddNode(&while_node, impl_->main_graphs[r], nullptr, nullptr, 0, &np) != cudaSuccess) {
            release(); return false;
        }
        cudaGraph_t body = np.conditional.phGraph_out[0];

        if (cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            release(); return false;
        }
        if (r == 0) {
            diff_graph_prepare_pass_kernel<<<1, 1, 0, stream>>>(impl_->d_states[0], (n_devs > 1) ? impl_->d_tp_sync : nullptr);
        } else {
            diff_graph_tp_rank1_prepare_kernel<<<1, 1, 0, stream>>>(impl_->d_states[1], impl_->d_tp_sync);
        }
        if (io.n_kv > 0 && io.dev_kq_mask[r]) {
            dim3 kq_grid(static_cast<uint32_t>((io.n_kv + 255) / 256), static_cast<uint32_t>(io.n_tokens), 1);
            diff_graph_fill_kq_mask_kernel<<<kq_grid, 256, 0, stream>>>(impl_->d_states[r], false);
        }
        if (io.n_kv_swa > 0 && io.dev_kq_mask_swa[r]) {
            dim3 swa_grid(static_cast<uint32_t>((io.n_kv_swa + 255) / 256), static_cast<uint32_t>(io.n_tokens), 1);
            diff_graph_fill_kq_mask_kernel<<<swa_grid, 256, 0, stream>>>(impl_->d_states[r], true);
        }
        if (params.deltalog_ok) {
            auto* d_blk_starts = reinterpret_cast<const int32_t*>(
                reinterpret_cast<const char*>(impl_->d_states[r]) + offsetof(DevGraphState, dl_rel_block_starts));
            llama_diffusion_deltalog_emit_graph_step(
                raw_ctx, io.dev_ids[r], d_blk_starts, params.k_req, params.block_size, stream);
        }
        cudaGraph_t dummy = nullptr;
        if (cudaStreamEndCapture(stream, &dummy) != cudaSuccess) {
            release(); return false;
        }

        std::vector<cudaGraphNode_t> sinks;
        if (!get_sink_nodes(body, sinks)) { release(); return false; }

        cudaGraphNode_t fwd_child_node = nullptr;
        if (cudaGraphAddChildGraphNode(
                &fwd_child_node, body, sinks.empty() ? nullptr : sinks.data(), sinks.size(),
                static_cast<cudaGraph_t>(io.dev_cuda_graphs[r])) != cudaSuccess) {
            release(); return false;
        }

        if (cudaStreamBeginCaptureToGraph(stream, body, &fwd_child_node, nullptr, 1, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            release(); return false;
        }

        auto* d_earliest_dirty = reinterpret_cast<const int32_t*>(
            reinterpret_cast<const char*>(impl_->d_states[r]) + offsetof(DevGraphState, dl_rel_earliest_dirty));

        if (n_devs == 1) {
            diff_graph_reduce_sample_kernel<<<static_cast<uint32_t>(io.n_tokens), 256, 0, stream>>>(impl_->d_states[0]);
            diff_graph_update_state_kernel<<<1, 1, 0, stream>>>(impl_->d_states[0]);
            if (params.deltalog_ok) {
                llama_diffusion_deltalog_emit_graph_invalidate(raw_ctx, io.dev_ids[0], d_earliest_dirty, stream);
            }
            diff_graph_check_cond_kernel<<<1, 1, 0, stream>>>(impl_->d_states[0], nullptr);
        } else if (r == 0) {
            const bool r1_has = (io.logits_vocab_cnt[1] > 0);
            diff_graph_tp_shard_phase1_kernel<<<static_cast<uint32_t>(io.n_tokens), 256, 0, stream>>>(impl_->d_states[0], impl_->d_tp_sync, 0);
            if (params.temp > 0.0f) {
                if (r1_has) {
                    diff_graph_tp_signal_m0_kernel<<<1, 1, 0, stream>>>(impl_->d_states[0], impl_->d_tp_sync, 0);
                }
                diff_graph_tp_shard_phase2_gumbel_kernel<<<static_cast<uint32_t>(io.n_tokens), 256, 0, stream>>>(impl_->d_states[0], impl_->d_tp_sync, 0, r1_has);
            }
            diff_graph_tp_rank0_merge_update_kernel<<<1, 1, 0, stream>>>(impl_->d_states[0], impl_->d_tp_sync);
            if (params.deltalog_ok) {
                llama_diffusion_deltalog_emit_graph_invalidate(raw_ctx, io.dev_ids[0], d_earliest_dirty, stream);
            }
            diff_graph_check_cond_kernel<<<1, 1, 0, stream>>>(impl_->d_states[0], impl_->d_tp_sync);
        } else {
            const bool r1_has = (io.logits_vocab_cnt[1] > 0);
            if (r1_has) {
                diff_graph_tp_shard_phase1_kernel<<<static_cast<uint32_t>(io.n_tokens), 256, 0, stream>>>(impl_->d_states[1], impl_->d_tp_sync, 1);
                if (params.temp > 0.0f) {
                    diff_graph_tp_signal_m0_kernel<<<1, 1, 0, stream>>>(impl_->d_states[1], impl_->d_tp_sync, 1);
                    diff_graph_tp_shard_phase2_gumbel_kernel<<<static_cast<uint32_t>(io.n_tokens), 256, 0, stream>>>(impl_->d_states[1], impl_->d_tp_sync, 1, true);
                }
            }
            diff_graph_tp_rank1_finish_reduce_kernel<<<1, 1, 0, stream>>>(impl_->d_states[1], impl_->d_tp_sync, r1_has ? 1 : 0);
            diff_graph_tp_rank1_wait_decision_kernel<<<1, 1, 0, stream>>>(impl_->d_states[1], impl_->d_tp_sync);
            if (params.deltalog_ok) {
                llama_diffusion_deltalog_emit_graph_invalidate(raw_ctx, io.dev_ids[1], d_earliest_dirty, stream);
            }
        }

        if (cudaStreamEndCapture(stream, &dummy) != cudaSuccess) {
            release(); return false;
        }
        if (cudaGraphInstantiate(&impl_->main_execs[r], impl_->main_graphs[r], nullptr, nullptr, 0) != cudaSuccess) {
            release(); return false;
        }
    }

    impl_->h_pos_to_cell_base.resize(params.L_padded);
    if (io.n_kv > 0) {
        impl_->h_cell_pos_base.resize(io.n_kv);
        impl_->h_cell_valid_base.resize(io.n_kv);
    } else {
        impl_->h_cell_pos_base.clear();
        impl_->h_cell_valid_base.clear();
    }
    if (io.n_kv_swa > 0) {
        impl_->h_pos_to_cell_swa.resize(params.L_padded);
        impl_->h_cell_pos_swa.resize(io.n_kv_swa);
        impl_->h_cell_valid_swa.resize(io.n_kv_swa);
    } else {
        impl_->h_pos_to_cell_swa.clear();
        impl_->h_cell_pos_swa.clear();
        impl_->h_cell_valid_swa.clear();
    }

    const bool dbg_g = (std::getenv("DIFFUSION_DEBUG_GRAPH") != nullptr);
    if (dbg_g) {
        std::fprintf(stderr, "[graph-loop] prepare_any OK: n_devs=%d devs=(%d,%d) W=%d n_kv=%lld n_pos=%d logits_cnt=(%d,%d) deltalog=%d temp=%.2f\n",
                     impl_->io.n_devs, impl_->io.dev_ids[0], impl_->io.dev_ids[1],
                     impl_->io.n_tokens, (long long)impl_->io.n_kv, impl_->io.n_pos_per_embd,
                     impl_->io.logits_vocab_cnt[0], impl_->io.logits_vocab_cnt[1],
                     params.deltalog_ok, params.temp);
        std::fflush(stderr);
    }
    ready_ = true;
    return true;
}

bool Cuda13GraphLoopRunner::prepare_any(
    llama_context* raw_ctx, int cond_graph_mode, const CudaGraphLoopParams& params, bool force_reinspect
) {
    if (!raw_ctx || cond_graph_mode <= 0) return false;
    const int expected_W = params.k_req * params.block_size;

    // 1. Try single-GPU Phase 4A inspection first
    llama_diffusion_graph_io io{};
    if (llama_diffusion_graph_inspect(raw_ctx, &io)) {
        if (io.n_tokens != expected_W || io.d_tokens2 == nullptr) return false;
        return prepare(raw_ctx, io, params);
    }

    // 2. Multi-GPU TP Phase 4B inspection & graph capture
    if (cond_graph_mode < 2) return false;
    if (ready_ && impl_->io.n_devs == 2 && !force_reinspect && impl_->io.n_tokens == expected_W) {
        return true;
    }

    release();
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) return false;

    int32_t* ep[2] = {nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        if (cudaMalloc(reinterpret_cast<void**>(&ep[r]), sizeof(int32_t)) != cudaSuccess) {
            for (int k = 0; k < r; ++k) { cudaSetDevice(k); cudaFree(ep[k]); }
            return false;
        }
    }

    llama_diffusion_graph_io tp_io{};
    const int32_t* ep_c[2] = {ep[0], ep[1]};
    if (std::getenv("DIFFUSION_DEBUG_GRAPH")) {
        std::fprintf(stderr, "[graph-loop] calling inspect_tp...\n");
        std::fflush(stderr);
    }
    if (!llama_diffusion_graph_inspect_tp(raw_ctx, ep_c, 2, &tp_io)) {
        if (std::getenv("DIFFUSION_DEBUG_GRAPH")) {
            std::fprintf(stderr, "[graph-loop] inspect_tp returned false\n");
            std::fflush(stderr);
        }
        for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaFree(ep[r]); }
        return false;
    }
    if (std::getenv("DIFFUSION_DEBUG_GRAPH")) {
        std::fprintf(stderr, "[graph-loop] inspect_tp OK: devs=(%d,%d) W=%d n_kv=%lld lcnt=(%d,%d) tok2=(%p,%p)\n",
                     tp_io.dev_ids[0], tp_io.dev_ids[1], tp_io.n_tokens, (long long)tp_io.n_kv,
                     tp_io.logits_vocab_cnt[0], tp_io.logits_vocab_cnt[1],
                     (void*)tp_io.dev_tokens2[0], (void*)tp_io.dev_tokens2[1]);
        std::fflush(stderr);
    }

    if (tp_io.n_tokens != expected_W || tp_io.dev_tokens2[0] == nullptr || tp_io.dev_tokens2[1] == nullptr) {
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            cudaFree(ep[r]);
            if (tp_io.owns_cuda_graphs && tp_io.dev_cuda_graphs[r]) {
                cudaGraphDestroy(static_cast<cudaGraph_t>(tp_io.dev_cuda_graphs[r]));
            }
        }
        return false;
    }

    // Re-home ep[] into actual dev_ids[r] in case device ordering differs from 0, 1
    if (tp_io.dev_ids[0] != 0 || tp_io.dev_ids[1] != 1) {
        cudaSetDevice(0); cudaFree(ep[0]);
        cudaSetDevice(1); cudaFree(ep[1]);
        cudaSetDevice(tp_io.dev_ids[0]); cudaMalloc(reinterpret_cast<void**>(&ep[0]), sizeof(int32_t));
        cudaSetDevice(tp_io.dev_ids[1]); cudaMalloc(reinterpret_cast<void**>(&ep[1]), sizeof(int32_t));
        const int32_t* ep_c2[2] = {ep[0], ep[1]};
        for (int r = 0; r < 2; ++r) {
            if (tp_io.owns_cuda_graphs && tp_io.dev_cuda_graphs[r]) {
                cudaGraphDestroy(static_cast<cudaGraph_t>(tp_io.dev_cuda_graphs[r]));
            }
        }
        tp_io = {};
        if (!llama_diffusion_graph_inspect_tp(raw_ctx, ep_c2, 2, &tp_io)) {
            cudaSetDevice(0); cudaFree(ep[0]);
            cudaSetDevice(1); cudaFree(ep[1]);
            return false;
        }
    }

    impl_->d_epochs[0] = ep[0];
    impl_->d_epochs[1] = ep[1];
    return prepare(raw_ctx, tp_io, params);
}

bool Cuda13GraphLoopRunner::run_burst(
    llama_context* raw_ctx,
    const CudaGraphLoopParams& params,
    std::vector<GraphSlotData>& io_canvas,
    std::vector<GraphBlockData>& io_blocks,
    std::vector<uint8_t>& io_slot_agreed,
    std::vector<uint8_t>& io_slot_in_kv,
    int32_t& io_M_active,
    int32_t& io_total_passes,
    int32_t& io_total_block_evals,
    int32_t& io_cumulative_work,
    uint64_t& io_rng_state,
    bool& out_equilibrium,
    int32_t& out_confirmed_eog_blk,
    int32_t& out_pass_flips,
    double& out_burst_ms
) {
    const int n_devs = std::clamp(impl_->io.n_devs, 1, 2);
    if (!ready_ || !impl_->d_states[0] || !impl_->main_execs[0]) return false;
    if (n_devs > 1 && (!impl_->d_states[1] || !impl_->main_execs[1] || !impl_->h_tp_sync)) return false;

    // 1. Snapshot KV cell maps & DeltaLog checkpoints before launching burst
    if (!llama_diffusion_kv_map(
            raw_ctx, params.seq_id, params.prompt_len, params.L_padded, io_slot_in_kv.data(),
            impl_->h_pos_to_cell_base.empty() ? nullptr : impl_->h_pos_to_cell_base.data(),
            impl_->h_cell_pos_base.empty() ? nullptr : impl_->h_cell_pos_base.data(),
            impl_->h_cell_valid_base.empty() ? nullptr : impl_->h_cell_valid_base.data(),
            static_cast<int32_t>(impl_->io.n_kv),
            impl_->h_pos_to_cell_swa.empty() ? nullptr : impl_->h_pos_to_cell_swa.data(),
            impl_->h_cell_pos_swa.empty() ? nullptr : impl_->h_cell_pos_swa.data(),
            impl_->h_cell_valid_swa.empty() ? nullptr : impl_->h_cell_valid_swa.data(),
            static_cast<int32_t>(impl_->io.n_kv_swa))) {
        return false;
    }
    if (params.deltalog_ok) {
        for (int r = 0; r < n_devs; ++r) {
            if (!llama_diffusion_deltalog_sync_to_device(
                    raw_ctx, impl_->io.dev_ids[r], static_cast<cudaStream_t>(impl_->io.dev_cuda_streams[r]))) {
                return false;
            }
        }
    }

    if (n_devs > 1) {
        impl_->h_tp_sync->go_epoch    = impl_->tp_next_epoch;
        impl_->h_tp_sync->cur_epoch   = impl_->tp_next_epoch;
        impl_->h_tp_sync->prep_seq    = 0;
        impl_->h_tp_sync->rank1_ready = 0;
        impl_->h_tp_sync->r0_M0_ready = 0;
        impl_->h_tp_sync->r1_M0_ready = 0;
    }

    for (int r = 0; r < n_devs; ++r) {
        cudaSetDevice(impl_->io.dev_ids[r]);
        cudaStream_t stream = static_cast<cudaStream_t>(impl_->io.dev_cuda_streams[r]);
        auto& hs = impl_->h_states[r];
        hs.M_active            = io_M_active;
        hs.burst_start_M_active = io_M_active;
        hs.exit_on_frontier_expand = params.exit_on_frontier_expand;
        hs.dl_max_tokens       = params.dl_max_tokens;
        hs.dl_base_pos         = params.dl_base_pos;
        hs.min_mutable_block   = params.min_mutable_block;
        hs.burst_iter          = 0;
        hs.burst_limit         = std::max(1, params.burst_limit);
        hs.total_passes        = io_total_passes;
        hs.total_block_evals   = io_total_block_evals;
        hs.cumulative_work     = io_cumulative_work;
        hs.equilibrium_reached = 0;
        hs.confirmed_eog_blk   = -1;
        hs.rng_state           = io_rng_state;
        hs.tp_cur_epoch        = impl_->tp_next_epoch;
        hs.tp_iter_seq         = 0;

        if (r == 0) {
            cudaMemcpyAsync(hs.d_canvas, io_canvas.data(), io_canvas.size() * sizeof(GraphSlotData), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(hs.d_blocks, io_blocks.data(), io_blocks.size() * sizeof(GraphBlockData), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(hs.d_slot_agreed, io_slot_agreed.data(), io_slot_agreed.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
        }
        if (!impl_->h_pos_to_cell_base.empty()) {
            cudaMemcpyAsync(hs.d_pos_to_cell_base, impl_->h_pos_to_cell_base.data(), impl_->h_pos_to_cell_base.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(hs.d_cell_pos_base,   impl_->h_cell_pos_base.data(),   impl_->h_cell_pos_base.size() * sizeof(int32_t),   cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(hs.d_cell_valid_base, impl_->h_cell_valid_base.data(), impl_->h_cell_valid_base.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
        }
        if (!impl_->h_pos_to_cell_swa.empty()) {
            cudaMemcpyAsync(hs.d_pos_to_cell_swa, impl_->h_pos_to_cell_swa.data(), impl_->h_pos_to_cell_swa.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(hs.d_cell_pos_swa,   impl_->h_cell_pos_swa.data(),   impl_->h_cell_pos_swa.size() * sizeof(int32_t),   cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(hs.d_cell_valid_swa, impl_->h_cell_valid_swa.data(), impl_->h_cell_valid_swa.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
        }
        cudaMemcpyAsync(impl_->d_states[r], &hs, sizeof(DevGraphState), cudaMemcpyHostToDevice, stream);
    }

    const bool dbg_g = (std::getenv("DIFFUSION_DEBUG_GRAPH") != nullptr);
    if (dbg_g) { std::fprintf(stderr, "[graph-loop] run_burst launching %d devs...\n", n_devs); std::fflush(stderr); }
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < n_devs; ++r) {
        cudaSetDevice(impl_->io.dev_ids[r]);
        cudaError_t lerr = cudaGraphLaunch(impl_->main_execs[r], static_cast<cudaStream_t>(impl_->io.dev_cuda_streams[r]));
        if (lerr != cudaSuccess) {
            if (dbg_g) { std::fprintf(stderr, "[graph-loop] launch failed dev %d: %s\n", impl_->io.dev_ids[r], cudaGetErrorString(lerr)); std::fflush(stderr); }
            return false;
        }
    }

    // 2. Read back converged state on Rank 0 & synchronize all participating devices
    cudaSetDevice(impl_->io.dev_ids[0]);
    cudaStream_t s0 = static_cast<cudaStream_t>(impl_->io.dev_cuda_streams[0]);
    auto& hs0 = impl_->h_states[0];
    cudaMemcpyAsync(&hs0, impl_->d_states[0], sizeof(DevGraphState), cudaMemcpyDeviceToHost, s0);
    cudaMemcpyAsync(io_canvas.data(), hs0.d_canvas, io_canvas.size() * sizeof(GraphSlotData), cudaMemcpyDeviceToHost, s0);
    cudaMemcpyAsync(io_blocks.data(), hs0.d_blocks, io_blocks.size() * sizeof(GraphBlockData), cudaMemcpyDeviceToHost, s0);
    cudaMemcpyAsync(io_slot_agreed.data(), hs0.d_slot_agreed, io_slot_agreed.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost, s0);
    if (!impl_->h_cell_valid_base.empty()) {
        cudaMemcpyAsync(impl_->h_cell_valid_base.data(), hs0.d_cell_valid_base, impl_->h_cell_valid_base.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost, s0);
    }
    if (!impl_->h_cell_valid_swa.empty()) {
        cudaMemcpyAsync(impl_->h_cell_valid_swa.data(), hs0.d_cell_valid_swa, impl_->h_cell_valid_swa.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost, s0);
    }
    for (int r = 0; r < n_devs; ++r) {
        cudaSetDevice(impl_->io.dev_ids[r]);
        cudaError_t serr = cudaStreamSynchronize(static_cast<cudaStream_t>(impl_->io.dev_cuda_streams[r]));
        if (serr != cudaSuccess) {
            if (dbg_g) { std::fprintf(stderr, "[graph-loop] sync failed dev %d: %s\n", impl_->io.dev_ids[r], cudaGetErrorString(serr)); std::fflush(stderr); }
            return false;
        }
    }
    if (dbg_g) { std::fprintf(stderr, "[graph-loop] run_burst OK: passes=%d eq=%d\n", hs0.total_passes, hs0.equilibrium_reached); std::fflush(stderr); }
    const auto t1 = std::chrono::steady_clock::now();
    out_burst_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    impl_->tp_next_epoch  = hs0.tp_cur_epoch + 1;
    io_M_active           = hs0.M_active;
    io_total_passes       = hs0.total_passes;
    io_total_block_evals  = hs0.total_block_evals;
    io_cumulative_work    = hs0.cumulative_work;
    io_rng_state          = hs0.rng_state;
    out_equilibrium       = (hs0.equilibrium_reached != 0);
    out_confirmed_eog_blk = hs0.confirmed_eog_blk;
    out_pass_flips        = hs0.last_pass_flips;

    for (int p = 0; p < params.L_padded; ++p) {
        if (!impl_->h_pos_to_cell_base.empty()) {
            const int32_t c = impl_->h_pos_to_cell_base[p];
            if (c >= 0 && impl_->h_cell_valid_base[c]) {
                io_slot_in_kv[p] = 1;
            }
        }
    }
    llama_diffusion_kv_sync(
        raw_ctx, params.seq_id, params.prompt_len, params.L_padded,
        impl_->h_pos_to_cell_base.empty() ? nullptr : impl_->h_pos_to_cell_base.data(),
        impl_->h_cell_valid_base.empty() ? nullptr : impl_->h_cell_valid_base.data(),
        impl_->h_pos_to_cell_swa.empty() ? nullptr : impl_->h_pos_to_cell_swa.data(),
        impl_->h_cell_valid_swa.empty() ? nullptr : impl_->h_cell_valid_swa.data());

    if (params.deltalog_ok) {
        for (int r = 0; r < n_devs; ++r) {
            llama_diffusion_deltalog_sync_from_device(
                raw_ctx, impl_->io.dev_ids[r], static_cast<cudaStream_t>(impl_->io.dev_cuda_streams[r]));
        }
    }
    return true;
}

} // namespace kernels
} // namespace diffusion
#else
namespace diffusion {
namespace kernels {

struct Cuda13GraphLoopRunner::Impl {};
Cuda13GraphLoopRunner::Cuda13GraphLoopRunner() : impl_(nullptr) {}
Cuda13GraphLoopRunner::~Cuda13GraphLoopRunner() {}
void Cuda13GraphLoopRunner::release() { ready_ = false; }
bool Cuda13GraphLoopRunner::prepare(llama_context*, const llama_diffusion_graph_io&, const CudaGraphLoopParams&) { return false; }
bool Cuda13GraphLoopRunner::prepare_any(llama_context*, int, const CudaGraphLoopParams&, bool) { return false; }
bool Cuda13GraphLoopRunner::run_burst(
    llama_context*, const CudaGraphLoopParams&, std::vector<GraphSlotData>&, std::vector<GraphBlockData>&,
    std::vector<uint8_t>&, std::vector<uint8_t>&, int32_t&, int32_t&, int32_t&, int32_t&,
    uint64_t&, bool&, int32_t&, int32_t&, double&) { return false; }

} // namespace kernels
} // namespace diffusion
#endif

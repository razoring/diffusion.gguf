#include "deltalog-cpu.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct block_q8_0_cpu {
    ggml_fp16_t d;
    int8_t      qs[32];
};

static inline void quantize_q8_0_32(const float * src, int32_t n_valid, block_q8_0_cpu * dst) {
    float amax = 0.0f;
    for (int32_t i = 0; i < n_valid; ++i) {
        amax = std::max(amax, std::fabs(src[i]));
    }
    const float d     = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    dst->d = ggml_fp32_to_fp16(d);
    for (int32_t i = 0; i < 32; ++i) {
        const float v = (i < n_valid) ? src[i] : 0.0f;
        dst->qs[i] = static_cast<int8_t>(std::lrintf(v * inv_d));
    }
}

static inline void dequantize_q8_0_vec(const block_q8_0_cpu * blks, int32_t dim, float * dst) {
    const int32_t n_blk = (dim + 31) / 32;
    for (int32_t b = 0; b < n_blk; ++b) {
        const float d = ggml_fp16_to_fp32(blks[b].d);
        const int32_t lim = std::min<int32_t>(32, dim - b * 32);
        for (int32_t i = 0; i < lim; ++i) {
            dst[b * 32 + i] = d * static_cast<float>(blks[b].qs[i]);
        }
    }
}

struct ReplayBlockPlan {
    int32_t start_chk  = -1;
    int32_t from_pos   = 0;
    int32_t to_pos     = 0;
    int32_t cache_slot = -1;
};

struct CpuDeltaLogLayer {
    ggml_cpu_deltalog_layer_desc desc{};
    int32_t max_tokens = 0;
    int32_t n_chk      = 0;

    std::vector<float>          h_s_prompt;
    std::vector<float>          h_r_prompt;
    std::vector<ggml_fp16_t>    h_s_pool;
    std::vector<block_q8_0_cpu> h_log_k;
    std::vector<block_q8_0_cpu> h_log_delta;
    std::vector<ggml_fp16_t>    h_log_g;
    std::vector<block_q8_0_cpu> h_log_conv;
    std::vector<uint8_t>        h_log_valid;
};

struct CpuDeltaLogGlobal {
    std::mutex                    mutex;
    std::vector<CpuDeltaLogLayer> layers;
    bool                          configured    = false;
    int32_t                       max_tokens    = 0;
    int32_t                       n_chk         = 0;
    int32_t                       cur_n_blocks  = 0;
    int32_t                       cur_block_len = 0;

    int32_t                       block_starts[GGML_CPU_DELTALOG_MAX_BLOCKS] = {};
    int32_t                       out_chk_slot[GGML_CPU_DELTALOG_MAX_BLOCKS] = {};
    ReplayBlockPlan               plans[GGML_CPU_DELTALOG_MAX_BLOCKS];

    std::vector<int32_t>          chk_pos;
    std::vector<uint8_t>          chk_dirty;
    std::vector<uint64_t>         chk_lru;
    uint64_t                      lru_clock = 0;
};

static std::atomic<bool> g_cpu_dl_active{false};

static CpuDeltaLogGlobal & cpu_dl() {
    static CpuDeltaLogGlobal g;
    return g;
}

static void replay_gdn_layer(CpuDeltaLogLayer & L, const CpuDeltaLogGlobal & g) {
    const auto & d = L.desc;
    if (d.S_v <= 0 || !d.s_base) return;

    const int32_t S_v     = d.S_v;
    const int32_t H_v     = d.H_v;
    const int32_t H_k     = d.H_k;
    const int32_t n_blk_s = S_v / 32;
    const int64_t head_elems  = static_cast<int64_t>(S_v) * S_v;
    const int64_t state_elems = static_cast<int64_t>(H_v) * head_elems;
    const bool    is_kda      = (d.is_kda != 0);

    float * s_base = static_cast<float *>(d.s_base);

    std::vector<float> k_buf(static_cast<size_t>(S_v), 0.0f);
    std::vector<float> d_buf(static_cast<size_t>(S_v), 0.0f);
    std::vector<float> g_buf(static_cast<size_t>(is_kda ? S_v : 1), 0.0f);

    for (int32_t seq_idx = 0; seq_idx < g.cur_n_blocks; ++seq_idx) {
        const ReplayBlockPlan & plan = g.plans[seq_idx];
        const int32_t to_pos_safe = std::min(plan.to_pos, g.max_tokens);

        for (int32_t h_idx = 0; h_idx < H_v; ++h_idx) {
            float * dst = s_base + static_cast<int64_t>(seq_idx) * state_elems + static_cast<int64_t>(h_idx) * head_elems;

            if (plan.start_chk < 0) {
                const float * src = L.h_s_prompt.data() + static_cast<int64_t>(h_idx) * head_elems;
                std::memcpy(dst, src, static_cast<size_t>(head_elems) * sizeof(float));
            } else {
                const ggml_fp16_t * src = L.h_s_pool.data() + static_cast<int64_t>(plan.start_chk) * state_elems +
                                          static_cast<int64_t>(h_idx) * head_elems;
                for (int64_t e = 0; e < head_elems; ++e) {
                    dst[e] = ggml_fp16_to_fp32(src[e]);
                }
            }

            const int32_t h_k_idx = (H_k > 0) ? (h_idx % H_k) : 0;
            for (int32_t p = plan.from_pos; p < to_pos_safe; ++p) {
                if (!L.h_log_valid[p]) continue;

                dequantize_q8_0_vec(&L.h_log_k[(static_cast<int64_t>(p) * H_k + h_k_idx) * n_blk_s], S_v, k_buf.data());
                dequantize_q8_0_vec(&L.h_log_delta[(static_cast<int64_t>(p) * H_v + h_idx) * n_blk_s], S_v, d_buf.data());

                if (!is_kda) {
                    const float g_val = ggml_fp16_to_fp32(L.h_log_g[static_cast<int64_t>(p) * H_v + h_idx]);
                    for (int32_t j = 0; j < S_v; ++j) {
                        float * row = dst + static_cast<int64_t>(j) * S_v;
                        const float dv = d_buf[j];
                        for (int32_t i = 0; i < S_v; ++i) {
                            row[i] = g_val * row[i] + dv * k_buf[i];
                        }
                    }
                } else {
                    const ggml_fp16_t * g_head = &L.h_log_g[(static_cast<int64_t>(p) * H_v + h_idx) * S_v];
                    for (int32_t i = 0; i < S_v; ++i) {
                        g_buf[i] = ggml_fp16_to_fp32(g_head[i]);
                    }
                    for (int32_t j = 0; j < S_v; ++j) {
                        float * row = dst + static_cast<int64_t>(j) * S_v;
                        const float dv = d_buf[j];
                        for (int32_t i = 0; i < S_v; ++i) {
                            row[i] = g_buf[i] * row[i] + dv * k_buf[i];
                        }
                    }
                }
            }

            if (plan.cache_slot >= 0 && plan.cache_slot < L.n_chk) {
                ggml_fp16_t * dst_chk = L.h_s_pool.data() + static_cast<int64_t>(plan.cache_slot) * state_elems +
                                        static_cast<int64_t>(h_idx) * head_elems;
                for (int64_t e = 0; e < head_elems; ++e) {
                    dst_chk[e] = ggml_fp32_to_fp16(dst[e]);
                }
            }
        }
    }
}

static void gather_conv_layer(const CpuDeltaLogLayer & L, const CpuDeltaLogGlobal & g) {
    const auto & d = L.desc;
    if (!d.r_base || d.conv_dim <= 0 || d.d_conv_m1 <= 0) return;

    const int32_t conv_dim  = d.conv_dim;
    const int32_t d_conv_m1 = d.d_conv_m1;
    const int32_t n_blk_c   = (conv_dim + 31) / 32;
    float * r_base = static_cast<float *>(d.r_base);

    for (int32_t seq_idx = 0; seq_idx < g.cur_n_blocks; ++seq_idx) {
        const int32_t p_start = g.block_starts[seq_idx];
        for (int32_t c = 0; c < conv_dim; ++c) {
            const int32_t c_blk = c >> 5;
            const int32_t c_in  = c & 31;
            float * dst_row = r_base + (static_cast<int64_t>(seq_idx) * conv_dim + c) * d_conv_m1;

            for (int32_t k = 0; k < d_conv_m1; ++k) {
                const int32_t q = p_start - d_conv_m1 + k;
                float val = 0.0f;
                if (q < 0) {
                    val = L.h_r_prompt[static_cast<int64_t>(c) * d_conv_m1 + (d_conv_m1 + q)];
                } else if (q < g.max_tokens && L.h_log_valid[q]) {
                    const block_q8_0_cpu & blk = L.h_log_conv[static_cast<int64_t>(q) * n_blk_c + c_blk];
                    val = ggml_fp16_to_fp32(blk.d) * static_cast<float>(blk.qs[c_in]);
                }
                dst_row[k] = val;
            }
        }
    }
}

static void plan_blocks_lru(CpuDeltaLogGlobal & g, const int32_t * starts, int32_t n_blocks, int32_t block_len) {
    g.cur_n_blocks  = n_blocks;
    g.cur_block_len = block_len;

    std::vector<bool> pinned_chk(static_cast<size_t>(g.n_chk), false);

    for (int32_t j = 0; j < n_blocks; ++j) {
        const int32_t p_start = starts[j];
        g.block_starts[j] = p_start;

        int32_t best_c   = -1;
        int32_t best_pos = 0;
        for (int32_t c = 0; c < g.n_chk; ++c) {
            if (!g.chk_dirty[c] && g.chk_pos[c] >= 0 && g.chk_pos[c] <= p_start && g.chk_pos[c] >= best_pos) {
                best_pos = g.chk_pos[c];
                best_c   = c;
            }
        }
        if (best_c >= 0) {
            pinned_chk[best_c] = true;
            g.chk_lru[best_c] = ++g.lru_clock;
        }
        g.plans[j].start_chk  = best_c;
        g.plans[j].from_pos   = best_pos;
        g.plans[j].to_pos     = p_start;
        g.plans[j].cache_slot = -1;

        if (p_start - best_pos >= 8 && g.n_chk > 0) {
            int32_t cslot = -1;
            for (int32_t c = 0; c < g.n_chk; ++c) {
                if (!pinned_chk[c] && (g.chk_pos[c] < 0 || g.chk_dirty[c])) { cslot = c; break; }
            }
            if (cslot < 0) {
                uint64_t oldest = UINT64_MAX;
                for (int32_t c = 0; c < g.n_chk; ++c) {
                    if (!pinned_chk[c] && g.chk_lru[c] < oldest) { oldest = g.chk_lru[c]; cslot = c; }
                }
            }
            if (cslot >= 0) {
                pinned_chk[cslot]  = true;
                g.chk_pos[cslot]   = p_start;
                g.chk_dirty[cslot] = 0;
                g.chk_lru[cslot]   = ++g.lru_clock;
                g.plans[j].cache_slot = cslot;
            }
        }
    }

    for (int32_t j = 0; j < n_blocks; ++j) {
        const int32_t end_pos = starts[j] + block_len;
        int32_t slot = -1;
        for (int32_t c = 0; c < g.n_chk; ++c) {
            if (!pinned_chk[c] && g.chk_pos[c] == end_pos) { slot = c; break; }
        }
        if (slot < 0) {
            for (int32_t c = 0; c < g.n_chk; ++c) {
                if (!pinned_chk[c] && (g.chk_pos[c] < 0 || g.chk_dirty[c])) { slot = c; break; }
            }
        }
        if (slot < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int32_t c = 0; c < g.n_chk; ++c) {
                if (!pinned_chk[c] && g.chk_lru[c] < oldest) { oldest = g.chk_lru[c]; slot = c; }
            }
        }
        g.out_chk_slot[j] = slot;
        if (slot >= 0) {
            pinned_chk[slot]  = true;
            g.chk_pos[slot]   = end_pos;
            g.chk_dirty[slot] = 0;
            g.chk_lru[slot]   = ++g.lru_clock;
        }
    }
}

} // namespace

void ggml_cpu_deltalog_clear(void) {
    g_cpu_dl_active.store(false, std::memory_order_release);
    auto & g = cpu_dl();
    std::lock_guard<std::mutex> lk(g.mutex);
    g.layers.clear();
    g.configured    = false;
    g.max_tokens    = 0;
    g.n_chk         = 0;
    g.cur_n_blocks  = 0;
    g.cur_block_len = 0;
    g.chk_pos.clear();
    g.chk_dirty.clear();
    g.chk_lru.clear();
}

bool ggml_cpu_deltalog_configure(
        const struct ggml_cpu_deltalog_layer_desc * layers,
        int32_t                                     n_layers,
        int32_t                                     max_tokens,
        int32_t                                     n_checkpoints) {
    ggml_cpu_deltalog_clear();
    if (!layers || n_layers <= 0 || max_tokens <= 0) return false;

    n_checkpoints = std::max<int32_t>(0, std::min<int32_t>(n_checkpoints, 12));

    auto & g = cpu_dl();
    std::lock_guard<std::mutex> lk(g.mutex);

    try {
        g.layers.resize(static_cast<size_t>(n_layers));
        size_t total_bytes = 0;
        for (int32_t i = 0; i < n_layers; ++i) {
            auto & st = g.layers[i];
            st.desc       = layers[i];
            st.max_tokens = max_tokens;
            st.n_chk      = n_checkpoints;

            const auto & d = st.desc;
            if (d.ple_kern > 0) {
                if (d.conv_dim <= 0 || d.d_conv_m1 <= 0 || !d.r_base || !d.conv_w) {
                    g.layers.clear();
                    return false;
                }
            } else {
                if (d.S_v <= 0 || (d.S_v % 32) != 0 || d.S_v > 256 || !d.s_base || !d.r_base || !d.conv_w) {
                    g.layers.clear();
                    return false;
                }
            }

            const size_t s_elems = d.S_v > 0 ? static_cast<size_t>(d.S_v) * d.S_v * d.H_v : 0;
            const size_t r_elems = static_cast<size_t>(d.d_conv_m1) * d.conv_dim;
            const size_t n_blk_s = d.S_v > 0 ? static_cast<size_t>(d.S_v) / 32 : 0;
            const size_t n_blk_c = (static_cast<size_t>(d.conv_dim) + 31) / 32;

            if (d.S_v > 0) {
                st.h_s_prompt.assign(s_elems, 0.0f);
                st.h_s_pool.assign(static_cast<size_t>(n_checkpoints) * s_elems, ggml_fp32_to_fp16(0.0f));
                st.h_log_k.resize(static_cast<size_t>(max_tokens) * d.H_k * n_blk_s);
                st.h_log_delta.resize(static_cast<size_t>(max_tokens) * d.H_v * n_blk_s);
                st.h_log_g.resize(static_cast<size_t>(max_tokens) * d.H_v * (d.is_kda ? d.S_v : 1));
                total_bytes += st.h_s_prompt.size() * sizeof(float)
                             + st.h_s_pool.size() * sizeof(ggml_fp16_t)
                             + st.h_log_k.size() * sizeof(block_q8_0_cpu)
                             + st.h_log_delta.size() * sizeof(block_q8_0_cpu)
                             + st.h_log_g.size() * sizeof(ggml_fp16_t);
            }
            st.h_r_prompt.assign(r_elems, 0.0f);
            st.h_log_conv.resize(static_cast<size_t>(max_tokens) * n_blk_c);
            st.h_log_valid.assign(static_cast<size_t>(max_tokens), 0);
            total_bytes += st.h_r_prompt.size() * sizeof(float)
                         + st.h_log_conv.size() * sizeof(block_q8_0_cpu)
                         + st.h_log_valid.size();
        }

        g.configured    = true;
        g.max_tokens    = max_tokens;
        g.n_chk         = n_checkpoints;
        g.cur_n_blocks  = 0;
        g.cur_block_len = 0;
        g.chk_pos.assign(static_cast<size_t>(n_checkpoints), -1);
        g.chk_dirty.assign(static_cast<size_t>(n_checkpoints), 1);
        g.chk_lru.assign(static_cast<size_t>(n_checkpoints), 0);
        g.lru_clock     = 1;

        std::fprintf(stderr, "[DeltaLog] CPU: mode=host-ram layers=%d max_tokens=%d chk=%d (ram=%.1f MiB)\n",
            n_layers, max_tokens, n_checkpoints, total_bytes / (1024.0 * 1024.0));
        return true;
    } catch (...) {
        g.layers.clear();
        g.configured = false;
        return false;
    }
}

void ggml_cpu_deltalog_capture_prompt(void) {
    g_cpu_dl_active.store(false, std::memory_order_release);
    auto & g = cpu_dl();
    std::lock_guard<std::mutex> lk(g.mutex);
    if (!g.configured) return;

    for (auto & st : g.layers) {
        const auto & d = st.desc;
        if (d.S_v > 0 && d.s_base && !st.h_s_prompt.empty()) {
            std::memcpy(st.h_s_prompt.data(), d.s_base, st.h_s_prompt.size() * sizeof(float));
        }
        if (d.r_base && !st.h_r_prompt.empty()) {
            std::memcpy(st.h_r_prompt.data(), d.r_base, st.h_r_prompt.size() * sizeof(float));
        }
        std::fill(st.h_log_valid.begin(), st.h_log_valid.end(), 0);
    }
    std::fill(g.chk_pos.begin(), g.chk_pos.end(), -1);
    std::fill(g.chk_dirty.begin(), g.chk_dirty.end(), 1);
    std::fill(g.chk_lru.begin(), g.chk_lru.end(), 0);
    g.lru_clock = 1;
}

void ggml_cpu_deltalog_prepare_blocks(const int32_t * block_starts, int32_t n_blocks, int32_t block_len) {
    auto & g = cpu_dl();
    std::lock_guard<std::mutex> lk(g.mutex);
    if (!g.configured || !block_starts || n_blocks <= 0 || n_blocks > GGML_CPU_DELTALOG_MAX_BLOCKS) {
        g_cpu_dl_active.store(false, std::memory_order_release);
        return;
    }

    plan_blocks_lru(g, block_starts, n_blocks, block_len);

    for (auto & st : g.layers) {
        replay_gdn_layer(st, g);
        gather_conv_layer(st, g);
    }

    g_cpu_dl_active.store(true, std::memory_order_release);
}

void ggml_cpu_deltalog_set_active(bool active) {
    auto & g = cpu_dl();
    std::lock_guard<std::mutex> lk(g.mutex);
    g_cpu_dl_active.store(g.configured && active, std::memory_order_release);
}

void ggml_cpu_deltalog_invalidate_from(int32_t canvas_pos) {
    auto & g = cpu_dl();
    std::lock_guard<std::mutex> lk(g.mutex);
    if (!g.configured) return;
    for (int32_t c = 0; c < g.n_chk; ++c) {
        if (g.chk_pos[c] > canvas_pos) {
            g.chk_dirty[c] = 1;
        }
    }
}

int32_t ggml_cpu_deltalog_max_tokens(void) {
    auto & g = cpu_dl();
    std::lock_guard<std::mutex> lk(g.mutex);
    return g.configured ? g.max_tokens : 0;
}

bool ggml_cpu_deltalog_advance_anchor(int32_t advance_tokens) {
    g_cpu_dl_active.store(false, std::memory_order_release);
    auto & g = cpu_dl();
    std::lock_guard<std::mutex> lk(g.mutex);
    if (!g.configured || advance_tokens <= 0 || advance_tokens >= g.max_tokens) {
        return false;
    }

    int32_t best_c   = -1;
    int32_t best_pos = 0;
    for (int32_t c = 0; c < g.n_chk; ++c) {
        if (!g.chk_dirty[c] && g.chk_pos[c] >= 0 && g.chk_pos[c] <= advance_tokens && g.chk_pos[c] >= best_pos) {
            best_pos = g.chk_pos[c];
            best_c   = c;
        }
    }

    g.cur_n_blocks       = 1;
    g.cur_block_len      = 1;
    g.block_starts[0]    = advance_tokens;
    g.out_chk_slot[0]    = -1;
    g.plans[0].start_chk = best_c;
    g.plans[0].from_pos  = best_pos;
    g.plans[0].to_pos    = advance_tokens;
    g.plans[0].cache_slot = -1;

    const int32_t keep = g.max_tokens - advance_tokens;
    auto shift_vec = [advance_tokens, keep](auto & vec, size_t elem_count_per_tok) {
        using ElemT = typename std::decay_t<decltype(vec)>::value_type;
        const size_t adv_elems  = static_cast<size_t>(advance_tokens) * elem_count_per_tok;
        const size_t keep_elems = static_cast<size_t>(keep) * elem_count_per_tok;
        std::memmove(vec.data(), vec.data() + adv_elems, keep_elems * sizeof(ElemT));
        std::memset(vec.data() + keep_elems, 0, adv_elems * sizeof(ElemT));
    };

    for (auto & st : g.layers) {
        replay_gdn_layer(st, g);
        gather_conv_layer(st, g);

        const auto & d = st.desc;
        if (d.S_v > 0 && d.s_base && !st.h_s_prompt.empty()) {
            std::memcpy(st.h_s_prompt.data(), d.s_base, st.h_s_prompt.size() * sizeof(float));
        }
        if (d.r_base && !st.h_r_prompt.empty()) {
            std::memcpy(st.h_r_prompt.data(), d.r_base, st.h_r_prompt.size() * sizeof(float));
        }

        const size_t n_blk_c = (static_cast<size_t>(d.conv_dim) + 31) / 32;
        if (d.S_v > 0) {
            const size_t n_blk_s = static_cast<size_t>(d.S_v) / 32;
            shift_vec(st.h_log_k,     static_cast<size_t>(d.H_k) * n_blk_s);
            shift_vec(st.h_log_delta, static_cast<size_t>(d.H_v) * n_blk_s);
            shift_vec(st.h_log_g,     static_cast<size_t>(d.H_v) * (d.is_kda ? d.S_v : 1));
        }
        shift_vec(st.h_log_conv,  n_blk_c);
        shift_vec(st.h_log_valid, 1);
    }

    for (int32_t c = 0; c < g.n_chk; ++c) {
        if (!g.chk_dirty[c] && g.chk_pos[c] >= advance_tokens) {
            g.chk_pos[c] -= advance_tokens;
        } else {
            g.chk_pos[c]   = -1;
            g.chk_dirty[c] = 1;
            g.chk_lru[c]   = 0;
        }
    }
    return true;
}

bool ggml_cpu_deltalog_is_active(void) {
    return g_cpu_dl_active.load(std::memory_order_acquire);
}

int32_t ggml_cpu_deltalog_find_gdn_layer(const void * s_base, int32_t * out_n_blocks, int32_t * out_block_len) {
    if (!s_base || !g_cpu_dl_active.load(std::memory_order_acquire)) return -1;
    const auto & g = cpu_dl();
    for (int32_t i = 0; i < static_cast<int32_t>(g.layers.size()); ++i) {
        if (g.layers[i].desc.S_v > 0 && g.layers[i].desc.s_base == s_base) {
            if (out_n_blocks)  *out_n_blocks  = g.cur_n_blocks;
            if (out_block_len) *out_block_len = g.cur_block_len;
            return i;
        }
    }
    return -1;
}

void ggml_cpu_deltalog_record_gdn_token(
        int32_t       layer_idx,
        int32_t       seq_idx,
        int32_t       t,
        int32_t       h_idx,
        int32_t       h_k_idx,
        const float * k_d,
        const float * delta_d,
        const float * g_exp_d,
        bool          is_kda) {
    auto & g = cpu_dl();
    if (layer_idx < 0 || layer_idx >= static_cast<int32_t>(g.layers.size())) return;
    if (seq_idx < 0 || seq_idx >= g.cur_n_blocks) return;

    auto & L = g.layers[layer_idx];
    const auto & d = L.desc;
    const int32_t p = g.block_starts[seq_idx] + t;
    if (p < 0 || p >= g.max_tokens) return;

    const int32_t n_blk_s = d.S_v / 32;

    // One V-head per K-head writes K log cleanly without cross-thread write collisions when H_v > H_k
    if (h_idx < d.H_k && h_idx == h_k_idx) {
        block_q8_0_cpu * k_blk = &L.h_log_k[(static_cast<int64_t>(p) * d.H_k + h_k_idx) * n_blk_s];
        for (int32_t r = 0; r < n_blk_s; ++r) {
            quantize_q8_0_32(k_d + r * 32, 32, &k_blk[r]);
        }
    }

    block_q8_0_cpu * d_blk = &L.h_log_delta[(static_cast<int64_t>(p) * d.H_v + h_idx) * n_blk_s];
    for (int32_t r = 0; r < n_blk_s; ++r) {
        quantize_q8_0_32(delta_d + r * 32, 32, &d_blk[r]);
    }

    if (!is_kda) {
        L.h_log_g[static_cast<int64_t>(p) * d.H_v + h_idx] = ggml_fp32_to_fp16(g_exp_d[0]);
    } else {
        ggml_fp16_t * g_dst = &L.h_log_g[(static_cast<int64_t>(p) * d.H_v + h_idx) * d.S_v];
        for (int32_t i = 0; i < d.S_v; ++i) {
            g_dst[i] = ggml_fp32_to_fp16(g_exp_d[i]);
        }
    }

    if (h_idx == 0) {
        L.h_log_valid[p] = 1;
    }
}

void ggml_cpu_deltalog_record_gdn_block_end(
        int32_t       layer_idx,
        int32_t       seq_idx,
        int32_t       h_idx,
        const float * s_out) {
    auto & g = cpu_dl();
    if (layer_idx < 0 || layer_idx >= static_cast<int32_t>(g.layers.size())) return;
    if (seq_idx < 0 || seq_idx >= g.cur_n_blocks) return;

    const int32_t out_slot = g.out_chk_slot[seq_idx];
    if (out_slot < 0 || out_slot >= g.n_chk) return;

    auto & L = g.layers[layer_idx];
    const auto & d = L.desc;
    if (L.h_s_pool.empty()) return;

    const int64_t head_elems = static_cast<int64_t>(d.S_v) * d.S_v;
    ggml_fp16_t * dst_chk = L.h_s_pool.data() + (static_cast<int64_t>(out_slot) * d.H_v + h_idx) * head_elems;
    for (int64_t e = 0; e < head_elems; ++e) {
        dst_chk[e] = ggml_fp32_to_fp16(s_out[e]);
    }
}

void ggml_cpu_deltalog_on_ssm_conv(const struct ggml_tensor * src0, const struct ggml_tensor * src1) {
    if (!src0 || !src1 || !g_cpu_dl_active.load(std::memory_order_acquire)) return;
    auto & g = cpu_dl();
    const void * w_ptr = src1->data;
    if (!w_ptr) return;

    CpuDeltaLogLayer * target = nullptr;
    for (auto & L : g.layers) {
        if (L.desc.ple_kern == 0 && L.desc.conv_w == w_ptr) {
            target = &L;
            break;
        }
    }
    if (!target) return;

    const int32_t d_conv_m1 = static_cast<int32_t>(src1->ne[0]) - 1;
    const int32_t conv_dim  = static_cast<int32_t>(src0->ne[1]);
    const int32_t n_s       = static_cast<int32_t>(src0->ne[2]);
    const int32_t n_t       = static_cast<int32_t>(src0->ne[0]) - d_conv_m1;
    if (d_conv_m1 != target->desc.d_conv_m1 || conv_dim != target->desc.conv_dim ||
        n_s != g.cur_n_blocks || n_t != g.cur_block_len) {
        return;
    }

    const int32_t n_blk_c = (conv_dim + 31) / 32;
    float chunk[32];
    for (int32_t seq_idx = 0; seq_idx < n_s; ++seq_idx) {
        for (int32_t t = 0; t < n_t; ++t) {
            const int32_t p = g.block_starts[seq_idx] + t;
            if (p < 0 || p >= g.max_tokens) continue;

            for (int32_t c_blk = 0; c_blk < n_blk_c; ++c_blk) {
                const int32_t c_base = c_blk * 32;
                const int32_t valid  = std::min<int32_t>(32, conv_dim - c_base);
                for (int32_t i = 0; i < valid; ++i) {
                    const int32_t c = c_base + i;
                    const float * row = reinterpret_cast<const float *>(
                        static_cast<const char *>(src0->data) +
                        static_cast<int64_t>(c) * src0->nb[1] +
                        static_cast<int64_t>(seq_idx) * src0->nb[2]);
                    chunk[i] = row[d_conv_m1 + t];
                }
                quantize_q8_0_32(chunk, valid, &target->h_log_conv[static_cast<int64_t>(p) * n_blk_c + c_blk]);
            }
        }
    }
}

void ggml_cpu_deltalog_on_ple_mul_mat(const void * w_ptr, const struct ggml_tensor * x_im2col) {
    if (!w_ptr || !x_im2col || !g_cpu_dl_active.load(std::memory_order_acquire)) return;
    auto & g = cpu_dl();

    CpuDeltaLogLayer * target = nullptr;
    for (auto & L : g.layers) {
        if (L.desc.ple_kern > 0 && L.desc.conv_w == w_ptr) {
            target = &L;
            break;
        }
    }
    if (!target) return;

    const int32_t ple_kern = static_cast<int32_t>(x_im2col->ne[0]);
    const int32_t n_t      = static_cast<int32_t>(x_im2col->ne[1]);
    const int32_t conv_dim = static_cast<int32_t>(x_im2col->ne[2]);
    const int32_t n_s      = static_cast<int32_t>(x_im2col->ne[3]);
    if (ple_kern != target->desc.ple_kern || conv_dim != target->desc.conv_dim ||
        n_s != g.cur_n_blocks || n_t != g.cur_block_len) {
        return;
    }

    const int32_t n_blk_c = (conv_dim + 31) / 32;
    float chunk[32];
    for (int32_t seq_idx = 0; seq_idx < n_s; ++seq_idx) {
        for (int32_t t = 0; t < n_t; ++t) {
            const int32_t p = g.block_starts[seq_idx] + t;
            if (p < 0 || p >= g.max_tokens) continue;

            for (int32_t c_blk = 0; c_blk < n_blk_c; ++c_blk) {
                const int32_t c_base = c_blk * 32;
                const int32_t valid  = std::min<int32_t>(32, conv_dim - c_base);
                for (int32_t i = 0; i < valid; ++i) {
                    const int32_t c = c_base + i;
                    const float * row = reinterpret_cast<const float *>(
                        static_cast<const char *>(x_im2col->data) +
                        static_cast<int64_t>(seq_idx) * x_im2col->nb[3] +
                        static_cast<int64_t>(c) * x_im2col->nb[2] +
                        static_cast<int64_t>(t) * x_im2col->nb[1]);
                    chunk[i] = row[ple_kern - 1];
                }
                quantize_q8_0_32(chunk, valid, &target->h_log_conv[static_cast<int64_t>(p) * n_blk_c + c_blk]);
            }
            target->h_log_valid[p] = 1;
        }
    }
}

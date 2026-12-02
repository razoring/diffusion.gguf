#include "reduce_logits.h"
#include <cmath>
#include <algorithm>
#include <limits>
#include <vector>

namespace diffusion {
namespace kernels {

bool has_gpu_reduction() {
#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA) || \
    defined(GGML_USE_HIP) || defined(DIFFUSION_USE_HIP) || \
    defined(GGML_USE_METAL) || defined(DIFFUSION_USE_METAL)
    return true;
#else
    return false;
#endif
}

static inline void insert_top4_cpu(float m[4], int32_t t[4], float val, int32_t idx) {
    if (val <= m[3]) return;
    int pos = 3;
    while (pos > 0 && val > m[pos - 1]) {
        m[pos] = m[pos - 1];
        t[pos] = t[pos - 1];
        --pos;
    }
    m[pos] = val;
    t[pos] = idx;
}

void reduce_logits_cpu_top4(
    const float* logits,
    size_t n_vocab,
    size_t batch_size,
    LogitsReduction4* out_reductions
) {
    if (!logits || !out_reductions || n_vocab == 0) return;

    const float inv_log_v = 1.0f / std::max(1.0f, std::log(static_cast<float>(n_vocab)));

    for (size_t b = 0; b < batch_size; ++b) {
        const float* row = logits + (b * n_vocab);

        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t t[4] = {0, -1, -1, -1};

        for (size_t v = 0; v < n_vocab; ++v) {
            insert_top4_cpu(m, t, row[v], static_cast<int32_t>(v));
        }

        double sum_exp = 0.0;
        double sum_z_exp = 0.0;
        const float max1 = m[0];
        for (size_t v = 0; v < n_vocab; ++v) {
            float d = row[v] - max1;
            if (d > -20.0f) {
                double e = std::exp(static_cast<double>(d));
                sum_exp += e;
                sum_z_exp += static_cast<double>(d) * e;
            }
        }

        const float inv_z = static_cast<float>(1.0 / std::max(sum_exp, 1e-12));
        const float raw_h = std::max(0.0f, static_cast<float>(std::log(std::max(sum_exp, 1.0)) - sum_z_exp / std::max(sum_exp, 1e-12)));
        const float norm_h = std::min(1.0f, raw_h * inv_log_v);

        LogitsReduction4& dst = out_reductions[b];
        for (int k = 0; k < 4; ++k) {
            dst.tok[k] = t[k];
            dst.logit[k] = m[k];
            dst.prob[k] = (t[k] >= 0) ? std::min(1.0f, std::max(0.0f, std::exp(m[k] - max1) * inv_z)) : 0.0f;
        }
        dst.sum_exp = static_cast<float>(sum_exp);
        dst.sum_z_exp = static_cast<float>(sum_z_exp);
        dst.entropy_estimate = norm_h;
    }
}

void reduce_logits_cpu(
    const float* logits,
    size_t n_vocab,
    size_t batch_size,
    LogitsReduction* out_reductions
) {
    if (!logits || !out_reductions || n_vocab == 0 || batch_size == 0) return;
    std::vector<LogitsReduction4> tmp(batch_size);
    reduce_logits_cpu_top4(logits, n_vocab, batch_size, tmp.data());
    for (size_t b = 0; b < batch_size; ++b) {
        out_reductions[b] = tmp[b].to_legacy();
    }
}

void merge_logits_shards_top4(
    const LogitsReduction4* const* shard_results,
    size_t n_shards,
    size_t batch_size,
    size_t total_vocab,
    LogitsReduction4* out_merged
) {
    if (!shard_results || n_shards == 0 || batch_size == 0 || !out_merged) return;

    const float inv_log_v = 1.0f / std::max(1.0f, std::log(static_cast<float>(total_vocab > 0 ? total_vocab : 2)));

    for (size_t b = 0; b < batch_size; ++b) {
        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t t[4] = {-1, -1, -1, -1};
        double Z = 0.0;
        double S = 0.0;
        double M = -1e30;

        bool first = true;
        for (size_t s = 0; s < n_shards; ++s) {
            const LogitsReduction4& r = shard_results[s][b];
            if (r.tok[0] < 0) continue;
            if (first) {
                for (int k = 0; k < 4; ++k) {
                    m[k] = r.logit[k];
                    t[k] = r.tok[k];
                }
                M = r.logit[0];
                Z = r.sum_exp;
                S = r.sum_z_exp;
                first = false;
            } else {
                const double M_new = std::max(M, static_cast<double>(r.logit[0]));
                const double dA = M - M_new;
                const double dB = static_cast<double>(r.logit[0]) - M_new;
                const double eA = (dA > -30.0) ? std::exp(dA) : 0.0;
                const double eB = (dB > -30.0) ? std::exp(dB) : 0.0;
                S = eA * (S + dA * Z) + eB * (static_cast<double>(r.sum_z_exp) + dB * static_cast<double>(r.sum_exp));
                Z = Z * eA + static_cast<double>(r.sum_exp) * eB;
                M = M_new;
                for (int k = 0; k < 4; ++k) {
                    if (r.tok[k] >= 0) {
                        insert_top4_cpu(m, t, r.logit[k], r.tok[k]);
                    }
                }
            }
        }

        LogitsReduction4& dst = out_merged[b];
        const double inv_z = 1.0 / std::max(Z, 1e-12);
        const float raw_h = std::max(0.0f, static_cast<float>(std::log(std::max(Z, 1.0)) - S * inv_z));
        for (int k = 0; k < 4; ++k) {
            dst.tok[k] = t[k];
            dst.logit[k] = m[k];
            dst.prob[k] = (t[k] >= 0) ? std::min(1.0f, std::max(0.0f, static_cast<float>(std::exp(static_cast<double>(m[k]) - M) * inv_z))) : 0.0f;
        }
        dst.sum_exp = static_cast<float>(Z);
        dst.sum_z_exp = static_cast<float>(S);
        dst.entropy_estimate = std::min(1.0f, raw_h * inv_log_v);
    }
}

} // namespace kernels
} // namespace diffusion

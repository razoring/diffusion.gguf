#include "kernels/spec_verify.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace diffusion {
namespace kernels {

namespace {

inline int32_t argmax_row_f32(const float* row, size_t n_vocab) {
    if (!row || n_vocab == 0) {
        return 0;
    }
    // 4-way unrolled scalar/auto-vectorized argmax for SIMD friendliness.
    float   best0 = -std::numeric_limits<float>::infinity();
    float   best1 = -std::numeric_limits<float>::infinity();
    float   best2 = -std::numeric_limits<float>::infinity();
    float   best3 = -std::numeric_limits<float>::infinity();
    int32_t idx0 = 0, idx1 = 0, idx2 = 0, idx3 = 0;

    size_t i = 0;
    const size_t n4 = n_vocab & ~size_t(3);
    for (; i < n4; i += 4) {
        const float v0 = row[i + 0];
        const float v1 = row[i + 1];
        const float v2 = row[i + 2];
        const float v3 = row[i + 3];
        if (v0 > best0) { best0 = v0; idx0 = static_cast<int32_t>(i + 0); }
        if (v1 > best1) { best1 = v1; idx1 = static_cast<int32_t>(i + 1); }
        if (v2 > best2) { best2 = v2; idx2 = static_cast<int32_t>(i + 2); }
        if (v3 > best3) { best3 = v3; idx3 = static_cast<int32_t>(i + 3); }
    }
    float   best = best0;
    int32_t idx  = idx0;
    if (best1 > best) { best = best1; idx = idx1; }
    if (best2 > best) { best = best2; idx = idx2; }
    if (best3 > best) { best = best3; idx = idx3; }
    for (; i < n_vocab; ++i) {
        if (row[i] > best) {
            best = row[i];
            idx  = static_cast<int32_t>(i);
        }
    }
    return idx;
}

inline void softmax_row_f32(const float* row, size_t n_vocab, float inv_temp, std::vector<float>& probs) {
    probs.resize(n_vocab);
    float max_v = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n_vocab; ++i) {
        const float v = row[i] * inv_temp;
        if (v > max_v) max_v = v;
    }
    double sum = 0.0;
    for (size_t i = 0; i < n_vocab; ++i) {
        const float d = row[i] * inv_temp - max_v;
        const float e = (d > -30.0f) ? std::exp(d) : 0.0f;
        probs[i] = e;
        sum += e;
    }
    const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (size_t i = 0; i < n_vocab; ++i) {
        probs[i] *= inv_sum;
    }
}

} // namespace

void spec_argmax_rows_cpu(
    const float* logits,
    size_t       n_vocab,
    int32_t      n_rows,
    int32_t*     out_row_argmax
) {
    if (!logits || !out_row_argmax || n_vocab == 0 || n_rows <= 0) {
        return;
    }
    for (int32_t r = 0; r < n_rows; ++r) {
        out_row_argmax[r] = argmax_row_f32(logits + static_cast<size_t>(r) * n_vocab, n_vocab);
    }
}

SpecVerifyResult spec_verify_greedy_cpu(
    const float*   logits,
    size_t         n_vocab,
    const int32_t* draft_tokens,
    int32_t        n_draft,
    int32_t*       out_row_argmax
) {
    SpecVerifyResult res{};
    if (!logits || n_vocab == 0 || n_draft < 0) {
        return res;
    }
    int32_t accepted = 0;
    for (int32_t i = 0; i < n_draft; ++i) {
        const int32_t pred = argmax_row_f32(logits + static_cast<size_t>(i) * n_vocab, n_vocab);
        if (out_row_argmax) {
            out_row_argmax[i] = pred;
        }
        if (draft_tokens && pred == draft_tokens[i]) {
            accepted++;
        } else {
            res.n_accepted       = accepted;
            res.bonus_token      = pred;
            res.bonus_prob       = 1.0f;
            res.first_reject_pos = accepted;
            if (out_row_argmax) {
                for (int32_t j = i + 1; j <= n_draft; ++j) {
                    out_row_argmax[j] = argmax_row_f32(logits + static_cast<size_t>(j) * n_vocab, n_vocab);
                }
            }
            return res;
        }
    }
    const int32_t bonus = argmax_row_f32(logits + static_cast<size_t>(n_draft) * n_vocab, n_vocab);
    if (out_row_argmax) {
        out_row_argmax[n_draft] = bonus;
    }
    res.n_accepted       = n_draft;
    res.bonus_token      = bonus;
    res.bonus_prob       = 1.0f;
    res.first_reject_pos = n_draft;
    return res;
}

SpecVerifyResult spec_verify_stochastic_cpu(
    const float*   logits,
    size_t         n_vocab,
    const int32_t* draft_tokens,
    const float*   draft_probs,
    int32_t        n_draft,
    float          temperature,
    const float*   u_rand
) {
    if (temperature <= 1e-4f || !u_rand) {
        return spec_verify_greedy_cpu(logits, n_vocab, draft_tokens, n_draft);
    }
    SpecVerifyResult res{};
    if (!logits || n_vocab == 0 || n_draft < 0) {
        return res;
    }
    const float inv_temp = 1.0f / temperature;
    std::vector<float> p_tgt;

    int32_t accepted = 0;
    for (int32_t i = 0; i < n_draft; ++i) {
        softmax_row_f32(logits + static_cast<size_t>(i) * n_vocab, n_vocab, inv_temp, p_tgt);
        const int32_t d_tok = draft_tokens ? draft_tokens[i] : -1;
        const float   p_d   = (d_tok >= 0 && static_cast<size_t>(d_tok) < n_vocab) ? p_tgt[d_tok] : 0.0f;
        const float   q_d   = (draft_probs && draft_probs[i] > 1e-7f) ? draft_probs[i] : 1.0f;
        const float   alpha = std::min(1.0f, p_d / q_d);

        if (u_rand[i] < alpha) {
            accepted++;
            continue;
        }

        // Rejected at position i: sample exact residual token from norm(max(0, p_tgt - q_point))
        // where q_point places mass q_d on d_tok.
        double norm = 0.0;
        for (size_t v = 0; v < n_vocab; ++v) {
            float pv = p_tgt[v];
            if (static_cast<int32_t>(v) == d_tok) {
                pv = std::max(0.0f, pv - q_d);
            }
            p_tgt[v] = pv;
            norm += pv;
        }
        int32_t sampled = argmax_row_f32(logits + static_cast<size_t>(i) * n_vocab, n_vocab);
        float   s_prob  = p_d;
        if (norm > 1e-12) {
            const double target = static_cast<double>(std::clamp(u_rand[n_draft], 0.0f, 0.999999f)) * norm;
            double acc = 0.0;
            for (size_t v = 0; v < n_vocab; ++v) {
                acc += p_tgt[v];
                if (acc >= target) {
                    sampled = static_cast<int32_t>(v);
                    s_prob  = static_cast<float>(p_tgt[v] / norm);
                    break;
                }
            }
        }
        res.n_accepted       = accepted;
        res.bonus_token      = sampled;
        res.bonus_prob       = s_prob;
        res.first_reject_pos = accepted;
        return res;
    }

    // All n_draft accepted: sample bonus token from row n_draft.
    softmax_row_f32(logits + static_cast<size_t>(n_draft) * n_vocab, n_vocab, inv_temp, p_tgt);
    const double target = static_cast<double>(std::clamp(u_rand[n_draft], 0.0f, 0.999999f));
    double acc = 0.0;
    int32_t bonus = 0;
    float   b_prob = 0.0f;
    for (size_t v = 0; v < n_vocab; ++v) {
        acc += p_tgt[v];
        if (acc >= target) {
            bonus  = static_cast<int32_t>(v);
            b_prob = p_tgt[v];
            break;
        }
    }
    res.n_accepted       = n_draft;
    res.bonus_token      = bonus;
    res.bonus_prob       = b_prob;
    res.first_reject_pos = n_draft;
    return res;
}

int32_t spec_verify_walk_tree_greedy(
    const int32_t* tree_tokens,
    const int32_t* parent_idx,
    const int32_t* row_argmax,
    int32_t        n_nodes,
    int32_t*       out_accepted_nodes,
    int32_t*       out_bonus_token
) {
    if (!tree_tokens || !parent_idx || !row_argmax || n_nodes <= 0) {
        if (out_bonus_token) *out_bonus_token = 0;
        return 0;
    }
    int32_t cur   = 0;
    int32_t count = 0;
    if (out_accepted_nodes) {
        out_accepted_nodes[count] = 0;
    }
    count++;

    while (cur >= 0 && cur < n_nodes) {
        const int32_t pred = row_argmax[cur];
        int32_t next_child = -1;
        for (int32_t u = cur + 1; u < n_nodes; ++u) {
            if (parent_idx[u] == cur && tree_tokens[u] == pred) {
                next_child = u;
                break;
            }
        }
        if (next_child < 0) {
            if (out_bonus_token) {
                *out_bonus_token = pred;
            }
            break;
        }
        cur = next_child;
        if (out_accepted_nodes) {
            out_accepted_nodes[count] = cur;
        }
        count++;
    }
    return count;
}

} // namespace kernels
} // namespace diffusion

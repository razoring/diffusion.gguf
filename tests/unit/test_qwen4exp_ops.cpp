#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

static std::vector<float> fill_pattern(size_t n, float scale, float offset = 0.0f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = offset + scale * std::sinf((float) (i + 1) * 0.37f);
    }
    return v;
}

using BuildGraphFn = std::function<ggml_tensor *(ggml_context *, ggml_cgraph *)>;
using UploadInputsFn = std::function<void(ggml_context *)>;

static std::vector<float> eval_on_backend(
        ggml_backend_t backend,
        const BuildGraphFn & build_fn,
        const UploadInputsFn & upload_fn) {
    ggml_init_params params {
        /* .mem_size   = */ 4 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * out = build_fn(ctx, gf);
    CHECK(out != nullptr);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr);

    upload_fn(ctx);

    ggml_status st = ggml_backend_graph_compute(backend, gf);
    CHECK(st == GGML_STATUS_SUCCESS);

    const int64_t n_elem = ggml_nelements(out);
    std::vector<float> res(n_elem);
    if (out->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(out, res.data(), 0, n_elem * sizeof(float));
    } else if (out->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n_elem);
        ggml_backend_tensor_get(out, tmp.data(), 0, n_elem * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), res.data(), n_elem);
    } else {
        CHECK(false && "unexpected output type");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static void check_parity(
        const char * name,
        ggml_backend_t cpu,
        ggml_backend_t cuda,
        float tol,
        const BuildGraphFn & build_fn,
        const UploadInputsFn & upload_fn) {
    const auto ref = eval_on_backend(cpu,  build_fn, upload_fn);
    const auto got = eval_on_backend(cuda, build_fn, upload_fn);
    CHECK(ref.size() == got.size());

    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isinf(ref[i]) || std::isinf(got[i])) {
            CHECK(std::isinf(ref[i]) && std::isinf(got[i]) && (std::signbit(ref[i]) == std::signbit(got[i])));
            continue;
        }
        CHECK(!std::isnan(ref[i]) && !std::isnan(got[i]));
        max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
    }
    std::printf("[qwen4exp_ops] %-24s elements=%zu max_diff=%.6g\n", name, ref.size(), max_diff);
    CHECK(max_diff <= tol);
}

static void test_dsv4_hc_ops(ggml_backend_t cpu, ggml_backend_t cuda) {
    constexpr int64_t hc = 4;
    constexpr int64_t n_embd = 64;
    constexpr int64_t n_tokens = 5;
    constexpr int64_t hc_mix_dim = (2 + hc) * hc; // 24

    const auto mixes_data = fill_pattern(hc_mix_dim * n_tokens, 0.4f);
    const auto scale_data = std::vector<float>{0.5f, 0.7f, 0.3f};
    const auto base_data  = fill_pattern(hc_mix_dim, 0.2f);
    const auto x_hc_data  = fill_pattern(n_embd * hc * n_tokens, 0.8f);
    const auto gate_data  = fill_pattern(n_embd * hc * n_tokens, 0.6f);
    const auto x_out_data = fill_pattern(n_embd * n_tokens, 0.5f);
    const auto inj_data   = fill_pattern(hc * n_tokens, 0.5f);

    // 1. DSV4_HC_COMB
    check_parity("dsv4_hc_comb", cpu, cuda, 1e-4f,
        [&](ggml_context * ctx, ggml_cgraph *) {
            auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc_mix_dim, n_tokens); ggml_set_name(m, "m");
            auto * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);                    ggml_set_name(s, "s");
            auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hc_mix_dim);           ggml_set_name(b, "b");
            return ggml_dsv4_hc_comb(ctx, m, s, b, 1e-6f, 20);
        },
        [&](ggml_context * ctx) {
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), mixes_data.data(), 0, mixes_data.size() * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "s"), scale_data.data(), 0, scale_data.size() * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "b"), base_data.data(),  0, base_data.size()  * sizeof(float));
        });

    // 2. DSV4_HC_PRE_GATED
    check_parity("dsv4_hc_pre_gated", cpu, cuda, 1e-4f,
        [&](ggml_context * ctx, ggml_cgraph *) {
            auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens); ggml_set_name(x, "x");
            auto * g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens); ggml_set_name(g, "g");
            return ggml_dsv4_hc_pre_gated(ctx, x, g, 1.0f / (float) hc);
        },
        [&](ggml_context * ctx) {
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "x"), x_hc_data.data(), 0, x_hc_data.size() * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "g"), gate_data.data(), 0, gate_data.size() * sizeof(float));
        });

    // 3. Fused 3-op pattern: SIGMOID -> SCALE(2.0f) -> DSV4_HC_POST (comb == nullptr)
    check_parity("dsv4_hc_post_fused", cpu, cuda, 1e-4f,
        [&](ggml_context * ctx, ggml_cgraph *) {
            auto * xo  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);     ggml_set_name(xo,  "xo");
            auto * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens); ggml_set_name(res, "res");
            auto * inj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);         ggml_set_name(inj, "inj");
            auto * w   = ggml_scale(ctx, ggml_sigmoid(ctx, inj), 2.0f);
            return ggml_dsv4_hc_post(ctx, xo, res, w, nullptr);
        },
        [&](ggml_context * ctx) {
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "xo"),  x_out_data.data(), 0, x_out_data.size() * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "res"), x_hc_data.data(),  0, x_hc_data.size()  * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "inj"), inj_data.data(),   0, inj_data.size()   * sizeof(float));
        });
}

static void test_top_k_mask_and_indexer(ggml_backend_t cpu, ggml_backend_t cuda) {
    // 4. TOP_K_MASK (with F16 mask, blocks + tail + n_kv sentinels + -inf invisible scores)
    constexpr int64_t n_kv = 16;
    constexpr int64_t n_tokens = 3;
    constexpr int64_t kpool = 2;
    constexpr int64_t n_pool = 4;
    constexpr int64_t n_top = 2;
    constexpr int64_t n_tail = 2;

    const std::vector<float> score_data = {
        3.0f, 1.0f, 0.5f, -INFINITY,
        0.1f, -INFINITY, 2.0f, 0.2f,
        -INFINITY, 4.0f, 1.5f, 0.0f,
    };
    const std::vector<int32_t> top_k_data = {
        0, 3,   // block 0 visible (cells 0,1), block 3 invisible (-inf)
        2, 1,   // block 2 visible (cells 4,5), block 1 invisible
        1, 2,   // both visible (cells 2,3,4,5)
    };
    const std::vector<int32_t> blocks_data = {
        0, 1,
        2, 3,
        4, 5,
        6, (int32_t) n_kv,
    };
    const std::vector<int32_t> extra_data = {
        8, (int32_t) n_kv,
        9, 10,
        (int32_t) n_kv, 15,
    };

    check_parity("top_k_mask_f16", cpu, cuda, 1e-4f,
        [&](ggml_context * ctx, ggml_cgraph *) {
            auto * keep  = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_kv), 0.0f);
            auto * topk  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, n_tokens);   ggml_set_name(topk,  "topk");
            auto * score = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pool, n_tokens);  ggml_set_name(score, "score");
            auto * blks  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);     ggml_set_name(blks,  "blks");
            auto * extra = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tail, n_tokens);  ggml_set_name(extra, "extra");
            return ggml_top_k_mask(ctx, keep, topk, score, blks, extra);
        },
        [&](ggml_context * ctx) {
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "topk"),  top_k_data.data(),  0, top_k_data.size()  * sizeof(int32_t));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "score"), score_data.data(),  0, score_data.size()  * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "blks"),  blocks_data.data(), 0, blocks_data.size() * sizeof(int32_t));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "extra"), extra_data.data(),  0, extra_data.size()  * sizeof(int32_t));
        });

    // 5. LIGHTNING_INDEXER (head_dim=128, n_heads=4)
    constexpr int64_t idx_dim = 128;
    constexpr int64_t n_idx_h = 4;
    constexpr int64_t n_kv_idx = 12;
    const auto q_data = fill_pattern(idx_dim * n_idx_h * n_tokens, 0.3f, 0.05f);
    const auto k_data_f32 = fill_pattern(idx_dim * n_kv_idx, 0.25f, -0.02f);
    std::vector<ggml_fp16_t> k_data_f16(k_data_f32.size());
    ggml_fp32_to_fp16_row(k_data_f32.data(), k_data_f16.data(), (int) k_data_f32.size());

    std::vector<ggml_fp16_t> mask_data(n_kv_idx * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t kv = 0; kv < n_kv_idx; ++kv) {
            mask_data[kv + t * n_kv_idx] = ggml_fp32_to_fp16((kv <= 6 + t) ? 0.0f : -INFINITY);
        }
    }
    const std::vector<float> w_data(n_idx_h * n_tokens, 1.0f / std::sqrtf((float) idx_dim));

    check_parity("lightning_indexer", cpu, cuda, 2e-3f,
        [&](ggml_context * ctx, ggml_cgraph *) {
            auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, idx_dim, n_idx_h, n_tokens); ggml_set_name(q, "q");
            auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, idx_dim, 1, n_kv_idx);       ggml_set_name(k, "k");
            auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_idx_h, n_tokens);          ggml_set_name(w, "w");
            auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_idx, n_tokens);         ggml_set_name(m, "m");
            return ggml_lightning_indexer(ctx, q, k, w, m);
        },
        [&](ggml_context * ctx) {
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "q"), q_data.data(),     0, q_data.size()     * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "k"), k_data_f16.data(), 0, k_data_f16.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "w"), w_data.data(),     0, w_data.size()     * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), mask_data.data(),  0, mask_data.size()  * sizeof(ggml_fp16_t));
        });
}

static void test_gated_delta_net_mma(ggml_backend_t cpu, ggml_backend_t cuda) {
    // 6. GATED_DELTA_NET MMA fast path (K = 1, n_tokens = 8, S_v = 128, H = 4)
    constexpr int64_t S = 128;
    constexpr int64_t H = 4;
    constexpr int64_t T = 8;
    constexpr int64_t B = 1;

    const auto q_data    = fill_pattern(S * H * T * B, 0.1f);
    const auto k_data    = fill_pattern(S * H * T * B, 0.1f, 0.01f);
    const auto v_data    = fill_pattern(S * H * T * B, 0.2f);
    const auto g_data    = fill_pattern(H * T * B,     0.2f, -0.3f);
    const auto beta_data = fill_pattern(H * T * B,     0.2f,  0.5f);
    const auto s0_data   = fill_pattern(S * S * H * B, 0.02f);

    check_parity("gated_delta_net_mma", cpu, cuda, 2e-3f,
        [&](ggml_context * ctx, ggml_cgraph *) {
            auto * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B); ggml_set_name(q, "q");
            auto * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B); ggml_set_name(k, "k");
            auto * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B); ggml_set_name(v, "v");
            auto * g    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, B); ggml_set_name(g, "g");
            auto * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, B); ggml_set_name(beta, "beta");
            auto * st   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, B); ggml_set_name(st, "st");
            return ggml_gated_delta_net(ctx, q, k, v, g, beta, st, 1);
        },
        [&](ggml_context * ctx) {
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "q"),    q_data.data(),    0, q_data.size()    * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "k"),    k_data.data(),    0, k_data.size()    * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "v"),    v_data.data(),    0, v_data.size()    * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "g"),    g_data.data(),    0, g_data.size()    * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "beta"), beta_data.data(), 0, beta_data.size() * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "st"),   s0_data.data(),   0, s0_data.size()   * sizeof(float));
        });

    // 7. GATED_DELTA_NET multi-slot rollback snapshot (n_tokens = 4, K = 4 -> exercises target_slot = T - 1 = 3 for n_accepted=0!)
    constexpr int64_t K_rs = 4;
    constexpr int64_t T_rs = 4;
    const auto q_rs   = fill_pattern(S * H * T_rs * B, 0.1f);
    const auto k_rs   = fill_pattern(S * H * T_rs * B, 0.1f, 0.02f);
    const auto v_rs   = fill_pattern(S * H * T_rs * B, 0.2f);
    const auto g_rs   = fill_pattern(H * T_rs * B,     0.2f, -0.3f);
    const auto b_rs   = fill_pattern(H * T_rs * B,     0.2f,  0.5f);
    const auto st_rs0 = fill_pattern(S * S * H * B,    0.01f);

    check_parity("gated_delta_net_rs_k4", cpu, cuda, 2e-3f,
        [&](ggml_context * ctx, ggml_cgraph *) {
            auto * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T_rs, B); ggml_set_name(q, "q");
            auto * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T_rs, B); ggml_set_name(k, "k");
            auto * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T_rs, B); ggml_set_name(v, "v");
            auto * g    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T_rs, B); ggml_set_name(g, "g");
            auto * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T_rs, B); ggml_set_name(beta, "beta");
            auto * st   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, B);    ggml_set_name(st, "st");
            return ggml_gated_delta_net(ctx, q, k, v, g, beta, st, K_rs);
        },
        [&](ggml_context * ctx) {
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "q"),    q_rs.data(),   0, q_rs.size()   * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "k"),    k_rs.data(),   0, k_rs.size()   * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "v"),    v_rs.data(),   0, v_rs.size()   * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "g"),    g_rs.data(),   0, g_rs.size()   * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "beta"), b_rs.data(),   0, b_rs.size()   * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "st"),   st_rs0.data(), 0, st_rs0.size() * sizeof(float));
        });
}

} // namespace

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t cpu_dev  = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t cuda_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    CHECK(cpu_dev != nullptr);

    if (!cuda_dev) {
        std::printf("[qwen4exp_ops] No GPU backend available, skipping CUDA parity tests\n");
        return 0;
    }

    ggml_backend_t cpu  = ggml_backend_dev_init(cpu_dev,  nullptr);
    ggml_backend_t cuda = ggml_backend_dev_init(cuda_dev, nullptr);
    CHECK(cpu != nullptr && cuda != nullptr);

    test_dsv4_hc_ops(cpu, cuda);
    test_top_k_mask_and_indexer(cpu, cuda);
    test_gated_delta_net_mma(cpu, cuda);

    ggml_backend_free(cuda);
    ggml_backend_free(cpu);

    std::printf("test_qwen4exp_ops PASSED (6/6 CUDA vs CPU kernel parity)\n");
    return 0;
}

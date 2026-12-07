#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

struct dl_desc_abi {
    int32_t      device_id;
    void       * s_base;
    void       * r_base;
    const void * conv_w;
    int32_t      S_v;
    int32_t      H_v;
    int32_t      H_k;
    int32_t      d_conv_m1;
    int32_t      conv_dim;
    int32_t      is_kda;
    int32_t      ple_kern;
};

static void fill_det(std::vector<float> & v, float scale, float phase = 0.0f) {
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = scale * std::sinf((float) (i + 1) * 0.29f + phase);
    }
}

static void test_cpu_tiered_deltalog(ggml_backend_t cpu) {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
    CHECK(reg != nullptr);

    using cfg_t  = bool (*)(const dl_desc_abi *, int32_t, int32_t, int32_t);
    using clr_t  = void (*)(void);
    using cap_t  = void (*)(void);
    using prep_t = void (*)(const int32_t *, int32_t, int32_t);
    using act_t  = void (*)(bool);
    using inv_t  = void (*)(int32_t);
    using max_t  = int32_t (*)(void);
    using adv_t  = bool (*)(int32_t);

    auto fn_cfg  = (cfg_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cpu_deltalog_configure");
    auto fn_clr  = (clr_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cpu_deltalog_clear");
    auto fn_cap  = (cap_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cpu_deltalog_capture_prompt");
    auto fn_prep = (prep_t) ggml_backend_reg_get_proc_address(reg, "ggml_cpu_deltalog_prepare_blocks");
    auto fn_act  = (act_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cpu_deltalog_set_active");
    auto fn_inv  = (inv_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cpu_deltalog_invalidate_from");
    auto fn_max  = (max_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cpu_deltalog_max_tokens");
    auto fn_adv  = (adv_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cpu_deltalog_advance_anchor");
    CHECK(fn_cfg && fn_clr && fn_cap && fn_prep && fn_act && fn_inv && fn_max && fn_adv);

    const int32_t S_v = 32;
    const int32_t H_v = 4;
    const int32_t H_k = 2;
    const int32_t d_conv = 4;
    const int32_t d_conv_m1 = d_conv - 1;
    const int32_t conv_dim = S_v * H_k * 2 + S_v * H_v; // 256
    const int32_t ple_kern = 3;
    const int32_t ple_hist = 4;
    const int32_t ple_dim  = 64;
    const int32_t max_toks = 12;
    const int32_t b        = 4;
    const int32_t max_seqs = 2;

    // Persistent host tensors
    ggml_init_params p_persist{ 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx_p = ggml_init(p_persist);
    ggml_tensor * s_all  = ggml_new_tensor_2d(ctx_p, GGML_TYPE_F32, S_v * S_v * H_v, max_seqs);
    ggml_tensor * r_all  = ggml_new_tensor_2d(ctx_p, GGML_TYPE_F32, d_conv_m1 * conv_dim, max_seqs);
    ggml_tensor * p_all  = ggml_new_tensor_2d(ctx_p, GGML_TYPE_F32, ple_hist * ple_dim, max_seqs);
    ggml_tensor * conv_w = ggml_new_tensor_2d(ctx_p, GGML_TYPE_F32, d_conv, conv_dim);
    ggml_tensor * ple_w  = ggml_new_tensor_3d(ctx_p, GGML_TYPE_F32, ple_kern, 1, ple_dim);
    ggml_backend_buffer_t buf_p = ggml_backend_alloc_ctx_tensors(ctx_p, cpu);
    CHECK(buf_p != nullptr);

    std::vector<float> s0_init(S_v * S_v * H_v);
    std::vector<float> r0_init(d_conv_m1 * conv_dim);
    std::vector<float> p0_init(ple_hist * ple_dim);
    std::vector<float> cw_init(d_conv * conv_dim);
    std::vector<float> pw_init(ple_kern * ple_dim);
    fill_det(s0_init, 0.1f, 0.1f);
    fill_det(r0_init, 0.2f, 0.2f);
    fill_det(p0_init, 0.15f, 0.3f);
    fill_det(cw_init, 0.25f, 0.4f);
    fill_det(pw_init, 0.2f, 0.5f);

    ggml_backend_tensor_set(conv_w, cw_init.data(), 0, cw_init.size() * sizeof(float));
    ggml_backend_tensor_set(ple_w,  pw_init.data(), 0, pw_init.size() * sizeof(float));

    // Deterministic input sequence of 12 tokens
    std::vector<float> seq_qkv(max_toks * conv_dim);
    std::vector<float> seq_g(max_toks * H_v);
    std::vector<float> seq_beta(max_toks * H_v);
    std::vector<float> seq_ple(max_toks * ple_dim);
    fill_det(seq_qkv,  0.3f, 0.7f);
    fill_det(seq_g,   -0.2f, 0.9f);
    for (size_t i = 0; i < seq_beta.size(); ++i) {
        seq_beta[i] = 0.2f + 0.5f * std::fabs(std::sinf((float) i * 0.41f));
    }
    fill_det(seq_ple, 0.25f, 1.1f);

    auto run_eval = [&](const int32_t * starts, int32_t n_blk, int32_t blk_len, bool is_deltalog) -> std::vector<float> {
        const int32_t n_seqs = n_blk;
        ggml_init_params p{ 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx);

        ggml_tensor * in_qkv  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, conv_dim, blk_len, n_seqs);
        ggml_tensor * in_g    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, blk_len, n_seqs);
        ggml_tensor * in_beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, blk_len, n_seqs);
        ggml_tensor * in_ple  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ple_dim, blk_len, n_seqs);

        ggml_tensor * r_v = ggml_view_2d(ctx, r_all, d_conv_m1 * conv_dim, n_seqs, r_all->nb[1], 0);
        r_v = ggml_reshape_3d(ctx, r_v, d_conv_m1, conv_dim, n_seqs);
        ggml_tensor * conv_in = ggml_concat(ctx, r_v, ggml_transpose(ctx, in_qkv), 0);
        if (!is_deltalog) {
            ggml_tensor * tail = ggml_view_3d(ctx, conv_in, d_conv_m1, conv_dim, 1,
                conv_in->nb[1], conv_in->nb[2], (size_t) blk_len * sizeof(float));
            ggml_tensor * dst_r = ggml_view_2d(ctx, r_all, d_conv_m1 * conv_dim, 1, r_all->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, tail, ggml_reshape_3d(ctx, dst_r, d_conv_m1, conv_dim, 1)));
        }
        ggml_tensor * conv_out = ggml_ssm_conv(ctx, conv_in, conv_w);
        ggml_tensor * q = ggml_l2_norm(ctx, ggml_view_4d(ctx, conv_out, S_v, H_k, blk_len, n_seqs,
            ggml_row_size(conv_out->type, S_v), conv_out->nb[1], conv_out->nb[1] * blk_len, 0), 1e-6f);
        ggml_tensor * k = ggml_l2_norm(ctx, ggml_view_4d(ctx, conv_out, S_v, H_k, blk_len, n_seqs,
            ggml_row_size(conv_out->type, S_v), conv_out->nb[1], conv_out->nb[1] * blk_len,
            (size_t) S_v * H_k * sizeof(float)), 1e-6f);
        ggml_tensor * v = ggml_view_4d(ctx, conv_out, S_v, H_v, blk_len, n_seqs,
            ggml_row_size(conv_out->type, S_v), conv_out->nb[1], conv_out->nb[1] * blk_len,
            (size_t) 2 * S_v * H_k * sizeof(float));

        ggml_tensor * s_v = ggml_view_2d(ctx, s_all, S_v * S_v * H_v, n_seqs, s_all->nb[1], 0);
        s_v = ggml_reshape_4d(ctx, s_v, S_v, S_v, H_v, n_seqs);
        ggml_tensor * gdn_out = ggml_gated_delta_net(ctx, q, k, v, in_g, in_beta, s_v, 1);
        if (!is_deltalog) {
            const int64_t elems = (int64_t) S_v * H_v * blk_len * n_seqs;
            ggml_tensor * new_s = ggml_view_2d(ctx, gdn_out, S_v * S_v * H_v, 1,
                ggml_row_size(gdn_out->type, S_v * S_v * H_v), (size_t) elems * sizeof(float));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, new_s, ggml_view_2d(ctx, s_all, S_v * S_v * H_v, 1, s_all->nb[1], 0)));
        }

        ggml_tensor * gdn_attn = ggml_view_4d(ctx, gdn_out, S_v, H_v, blk_len, n_seqs,
            ggml_row_size(gdn_out->type, S_v), ggml_row_size(gdn_out->type, S_v * H_v),
            ggml_row_size(gdn_out->type, S_v * H_v * blk_len), 0);
        ggml_tensor * gdn_flat = ggml_cont_2d(ctx, gdn_attn, S_v * H_v, blk_len * n_seqs);

        // PLE dilated conv (dilation = 2 -> hist = (3-1)*2 = 4)
        ggml_tensor * p_v = ggml_view_2d(ctx, p_all, ple_hist * ple_dim, n_seqs, p_all->nb[1], 0);
        p_v = ggml_reshape_3d(ctx, p_v, ple_hist, ple_dim, n_seqs);
        ggml_tensor * p_in = ggml_concat(ctx, p_v, ggml_transpose(ctx, in_ple), 0);
        if (!is_deltalog) {
            ggml_tensor * tail = ggml_view_3d(ctx, p_in, ple_hist, ple_dim, 1,
                p_in->nb[1], p_in->nb[2], (size_t) blk_len * sizeof(float));
            ggml_tensor * dst_p = ggml_view_2d(ctx, p_all, ple_hist * ple_dim, 1, p_all->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, tail, ggml_reshape_3d(ctx, dst_p, ple_hist, ple_dim, 1)));
        }
        ggml_tensor * p2 = ggml_reshape_3d(ctx, p_in, p_in->ne[0], 1, ple_dim * n_seqs);
        ggml_tensor * kshape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ple_kern, 1);
        ggml_tensor * im = ggml_im2col(ctx, kshape, p2, 1, 0, 0, 0, 2, 0, false, GGML_TYPE_F32);
        ggml_tensor * x_ple = ggml_reshape_4d(ctx, im, ple_kern, blk_len, ple_dim, n_seqs);
        ggml_tensor * y_ple = ggml_mul_mat(ctx, ple_w, x_ple);
        ggml_tensor * y_flat = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, y_ple, 2, 1, 0, 3)), ple_dim, blk_len * n_seqs);

        ggml_tensor * out = ggml_concat(ctx, gdn_flat, y_flat, 0);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        CHECK(buf != nullptr);

        std::vector<float> host_qkv((size_t) n_seqs * blk_len * conv_dim);
        std::vector<float> host_g((size_t) n_seqs * blk_len * H_v);
        std::vector<float> host_beta((size_t) n_seqs * blk_len * H_v);
        std::vector<float> host_ple((size_t) n_seqs * blk_len * ple_dim);
        for (int32_t s = 0; s < n_seqs; ++s) {
            const int32_t p0 = starts[s];
            std::memcpy(host_qkv.data()  + (size_t) s * blk_len * conv_dim, &seq_qkv[(size_t) p0 * conv_dim], (size_t) blk_len * conv_dim * sizeof(float));
            std::memcpy(host_g.data()    + (size_t) s * blk_len * H_v,      &seq_g[(size_t) p0 * H_v],        (size_t) blk_len * H_v * sizeof(float));
            std::memcpy(host_beta.data() + (size_t) s * blk_len * H_v,      &seq_beta[(size_t) p0 * H_v],     (size_t) blk_len * H_v * sizeof(float));
            std::memcpy(host_ple.data()  + (size_t) s * blk_len * ple_dim,  &seq_ple[(size_t) p0 * ple_dim],  (size_t) blk_len * ple_dim * sizeof(float));
        }
        ggml_backend_tensor_set(in_qkv,  host_qkv.data(),  0, host_qkv.size() * sizeof(float));
        ggml_backend_tensor_set(in_g,    host_g.data(),    0, host_g.size() * sizeof(float));
        ggml_backend_tensor_set(in_beta, host_beta.data(), 0, host_beta.size() * sizeof(float));
        ggml_backend_tensor_set(in_ple,  host_ple.data(),  0, host_ple.size() * sizeof(float));

        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    };

    // 1. Sequential reference across 0..11
    ggml_backend_tensor_set(s_all, s0_init.data(), 0, s0_init.size() * sizeof(float));
    ggml_backend_tensor_set(r_all, r0_init.data(), 0, r0_init.size() * sizeof(float));
    ggml_backend_tensor_set(p_all, p0_init.data(), 0, p0_init.size() * sizeof(float));
    const int32_t zero_start = 0;
    const auto ref_all = run_eval(&zero_start, 1, max_toks, false);

    // 2. Multi-block CPU DeltaLog with n_chk = 2 AND n_chk = 0
    for (int32_t n_chk : {2, 0}) {
        ggml_backend_tensor_set(s_all, s0_init.data(), 0, s0_init.size() * sizeof(float));
        ggml_backend_tensor_set(r_all, r0_init.data(), 0, r0_init.size() * sizeof(float));
        ggml_backend_tensor_set(p_all, p0_init.data(), 0, p0_init.size() * sizeof(float));

        dl_desc_abi descs[2] = {
            { -1, s_all->data, r_all->data, conv_w->data, S_v, H_v, H_k, d_conv_m1, conv_dim, 0, 0 },
            { -1, nullptr,     p_all->data, ple_w->data,  0,   0,   0,   ple_hist,  ple_dim,  0, ple_kern },
        };
        CHECK(fn_cfg(descs, 2, max_toks, n_chk));
        CHECK(fn_max() == max_toks);
        fn_cap();

        // Pass 1: evaluate [0..3] and [4..7] in parallel from prompt anchor
        const int32_t pass1[2] = { 0, 4 };
        fn_prep(pass1, 2, b);
        const auto got_0_4 = run_eval(pass1, 2, b, true);
        fn_act(false);

        // Pass 2: backtrack & refine [4..7] now that [0..3] is valid, in parallel with speculative [8..11]
        fn_inv(4);
        const int32_t pass2[2] = { 4, 8 };
        fn_prep(pass2, 2, b);
        const auto got_4_8_stale = run_eval(pass2, 2, b, true);
        fn_act(false);

        // Pass 3: re-evaluate [8..11] now that [4..7] settled (plus backtrack [4..7] alongside)
        fn_inv(8);
        const int32_t pass3[2] = { 4, 8 };
        fn_prep(pass3, 2, b);
        const auto got_4_8 = run_eval(pass3, 2, b, true);
        fn_act(false);

        // Compare pos=8..11 (got_4_8 second block) against sequential ref_all[8..11]
        const int32_t gdn_dim = S_v * H_v;
        const int32_t out_dim = gdn_dim + ple_dim;
        float max_diff_gdn = 0.0f, max_diff_ple = 0.0f;
        for (int32_t t = 0; t < b; ++t) {
            for (int32_t d = 0; d < out_dim; ++d) {
                const float r = ref_all[(size_t) (8 + t) * out_dim + d];
                const float g = got_4_8[(size_t) (b + t) * out_dim + d];
                const float diff = std::fabs(r - g);
                if (d < gdn_dim) max_diff_gdn = std::max(max_diff_gdn, diff);
                else             max_diff_ple = std::max(max_diff_ple, diff);
            }
        }
        const float max_diff = std::max(max_diff_gdn, max_diff_ple);
        std::printf("[deltalog_tiered] CPU n_chk=%d block[8..11] gdn_diff=%.6g ple_diff=%.6g\n",
            n_chk, max_diff_gdn, max_diff_ple);
        std::fflush(stdout);
        CHECK(max_diff < 1.5e-2f);
        (void) got_4_8_stale;

        // Advance anchor by 4 -> re-evaluate abs [8..11] using relative canvas pos [4..7]
        CHECK(fn_adv(4));
        const int32_t rel_4 = 4;
        const int32_t abs_8 = 8;
        fn_prep(&rel_4, 1, b);
        const auto got_shifted = run_eval(&abs_8, 1, b, true);
        fn_act(false);

        float max_diff_adv = 0.0f;
        for (int32_t t = 0; t < b; ++t) {
            for (int32_t d = 0; d < out_dim; ++d) {
                const float r = ref_all[(size_t) (8 + t) * out_dim + d];
                const float g = got_shifted[(size_t) t * out_dim + d];
                max_diff_adv = std::max(max_diff_adv, std::fabs(r - g));
            }
        }
        std::printf("[deltalog_tiered] CPU n_chk=%d post-advance_anchor(4) max_diff=%.6g\n", n_chk, max_diff_adv);
        std::fflush(stdout);
        CHECK(max_diff_adv < 1.5e-2f);
        (void) got_0_4;
        fn_clr();
    }

    ggml_backend_buffer_free(buf_p);
    ggml_free(ctx_p);
}

static void test_cuda_tiered_deltalog(ggml_backend_t cuda) {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (!reg) return;

    using cfg_t = bool (*)(const dl_desc_abi *, int32_t, int32_t, int32_t);
    using clr_t = void (*)();
    using cap_t = void (*)(void * const *, int32_t);
    using prep_t = void (*)(const int32_t *, int32_t, int32_t, void * const *, int32_t);
    using inv_t = void (*)(int32_t);
    using max_t = int32_t (*)();
    using adv_t = bool (*)(int32_t, void * const *, int32_t);

    auto fn_cfg  = (cfg_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cuda_deltalog_configure");
    auto fn_clr  = (clr_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cuda_deltalog_clear");
    auto fn_cap  = (cap_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cuda_deltalog_capture_prompt");
    auto fn_prep = (prep_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_deltalog_prepare_blocks");
    auto fn_inv  = (inv_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cuda_deltalog_invalidate_from");
    auto fn_max  = (max_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cuda_deltalog_max_tokens");
    auto fn_adv  = (adv_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cuda_deltalog_advance_anchor");
    if (!fn_cfg) return;

    ggml_init_params gp{ 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    const int32_t S_v = 128, H_v = 32, H_k = 16, d_conv_m1 = 3, conv_dim = 8192;
    ggml_tensor * s_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S_v * S_v * H_v, 4);
    ggml_tensor * r_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv_m1 * conv_dim, 4);
    ggml_tensor * w_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, conv_dim);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    CHECK(buf != nullptr);

    // Request huge checkpoint + token counts to exercise GPU spillover cleanly when tight, plus n_chk = 0
    dl_desc_abi desc{ 0, s_t->data, r_t->data, w_t->data, S_v, H_v, H_k, d_conv_m1, conv_dim, 0, 0 };
    for (int32_t n_chk : { 2, 0 }) {
        CHECK(fn_cfg(&desc, 1, 2048, n_chk));
        CHECK(fn_max() > 0);
        void * null_stream[1] = { nullptr };
        fn_cap(null_stream, 1);
        const int32_t starts[2] = { 0, 4 };
        fn_prep(starts, 2, 4, null_stream, 1);
        fn_inv(4);
        CHECK(fn_adv(4, null_stream, 1));
        fn_clr();
    }
    std::printf("[deltalog_tiered] CUDA configure/capture/prepare/advance/clear PASSED\n");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr);
    test_cpu_tiered_deltalog(cpu);

    ggml_backend_t cuda = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (cuda) {
        test_cuda_tiered_deltalog(cuda);
        ggml_backend_free(cuda);
    }
    ggml_backend_free(cpu);
    std::printf("test_deltalog_tiered PASSED\n");
    return 0;
}

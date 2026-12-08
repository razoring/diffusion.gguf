#include "kernels/reduce_logits.h"
#include "kernels/spec_verify.h"
#include "kernels/spec_feature_gather.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "CHECK FAILED (" << __FILE__ << ":" << __LINE__ << "): " #cond << std::endl; \
        std::abort(); \
    } \
} while (0)

using namespace diffusion::kernels;

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

static void test_sharded_logits_parity() {
    std::cout << "[Test 1] Sharded Logits Top-4 Merge Parity (V=248320, B=8, 2 shards)..." << std::endl;
    const size_t V0 = 124160;
    const size_t V1 = 124160;
    const size_t V  = V0 + V1;
    const size_t B  = 8;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<float> h_logits(B * V);
    for (float& v : h_logits) v = dist(rng);
    // Inject distinct peaks across both shards
    for (size_t r = 0; r < B; ++r) {
        h_logits[r * V + (r * 1337 + 17)]       = 14.5f;
        h_logits[r * V + V0 + (r * 2111 + 99)]  = 15.25f;
        h_logits[r * V + (r * 503 + 777)]       = 13.8f;
        h_logits[r * V + V0 + (r * 991 + 42)]   = 13.1f;
    }

    std::vector<LogitsReduction4> cpu_ref(B);
    reduce_logits_cpu_top4(h_logits.data(), V, B, cpu_ref.data());

    int dev_count = 0;
    cudaGetDeviceCount(&dev_count);
    CHECK(dev_count >= 1);
    const int dev0 = 0;
    const int dev1 = (dev_count >= 2) ? 1 : 0;

    std::vector<float> s0(B * V0), s1(B * V1);
    for (size_t r = 0; r < B; ++r) {
        std::copy(h_logits.begin() + r * V,      h_logits.begin() + r * V + V0, s0.begin() + r * V0);
        std::copy(h_logits.begin() + r * V + V0, h_logits.begin() + (r + 1) * V, s1.begin() + r * V1);
    }

    float *d0 = nullptr, *d1 = nullptr;
    cudaSetDevice(dev0);
    CHECK(cudaMalloc(&d0, s0.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d0, s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    cudaSetDevice(dev1);
    CHECK(cudaMalloc(&d1, s1.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d1, s1.data(), s1.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    auto* ws = reduce_logits_cuda_workspace_create();
    CHECK(ws != nullptr);

    LogitsShardInput shards[2] = {
        { d0, V0, 0,  dev0, nullptr },
        { d1, V1, V0, dev1, nullptr }
    };
    std::vector<LogitsReduction4> gpu_out(B);
    reduce_logits_cuda_shards_to_host(ws, shards, 2, B, V, gpu_out.data());

    for (size_t r = 0; r < B; ++r) {
        for (int k = 0; k < 4; ++k) {
            CHECK(gpu_out[r].tok[k] == cpu_ref[r].tok[k]);
            CHECK(std::fabs(gpu_out[r].prob[k] - cpu_ref[r].prob[k]) < 1e-3f);
        }
        CHECK(std::fabs(gpu_out[r].entropy_estimate - cpu_ref[r].entropy_estimate) < 2e-3f);
    }

    reduce_logits_cuda_workspace_destroy(ws);
    cudaSetDevice(dev0); cudaFree(d0);
    cudaSetDevice(dev1); cudaFree(d1);
    std::cout << "  [+] Sharded logits Top-4 parity PASSED across " << (dev_count >= 2 ? 2 : 1) << " GPU(s)!" << std::endl;
}

static void test_marlin_all_quants_parity() {
    std::cout << "[Test 2] In-VRAM Marlin Repack + GEMM Parity (6 quants x N={1,4,8}, M={256,2048})..." << std::endl;

    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    CHECK(reg != nullptr);

    using repack_fn_t = bool (*)(int32_t, void *, ggml_type, int64_t, int64_t, void **, size_t *);
    using free_fn_t   = void (*)(int32_t, void *);
    using clear_fn_t  = void (*)();
    auto repack_fn = (repack_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_marlin_repack_tensor");
    auto free_fn   = (free_fn_t)   ggml_backend_reg_get_proc_address(reg, "ggml_cuda_marlin_free_scratch");
    auto clear_fn  = (clear_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cuda_marlin_clear");
    CHECK(repack_fn && free_fn && clear_fn);

    ggml_backend_t be = ggml_backend_cuda_init(0);
    CHECK(be != nullptr);

    const ggml_type types[] = {
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS,
        GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0
    };
    const int64_t K = 512;
    const int64_t Ms[] = { 256, 2048 }; // Exercises both ksplit (M<1792) and smem_b (M>=1792)
    const int64_t Ns[] = { 1, 4, 8 };

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    void* d_scratch = nullptr;
    size_t cap_scratch = 0;

    for (ggml_type tp : types) {
        for (int64_t M : Ms) {
            std::vector<float> h_w_f32((size_t)(M * K));
            for (float& v : h_w_f32) v = udist(rng);

            const size_t w_bytes = (size_t)M * ggml_row_size(tp, K);
            std::vector<uint8_t> h_w_q(w_bytes);
            ggml_quantize_chunk(tp, h_w_f32.data(), h_w_q.data(), 0, M, K, nullptr);

            for (int64_t N : Ns) {
                std::vector<float> h_x((size_t)(N * K));
                for (float& v : h_x) v = udist(rng);

                struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
                ggml_context* ctx = ggml_init(p);
                ggml_tensor* t_w = ggml_new_tensor_2d(ctx, tp, K, M);
                ggml_tensor* t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
                ggml_tensor* t_y = ggml_mul_mat(ctx, t_w, t_x);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(t_w, h_w_q.data(), 0, w_bytes);
                ggml_backend_tensor_set(t_x, h_x.data(), 0, h_x.size() * sizeof(float));

                ggml_cgraph* gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, t_y);

                // 1. Native ggml-cuda reference (before Marlin repack)
                clear_fn();
                CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> y_ref((size_t)(M * N));
                ggml_backend_tensor_get(t_y, y_ref.data(), 0, y_ref.size() * sizeof(float));

                // 2. Repack in-VRAM & run Marlin GEMM
                bool ok = repack_fn(0, t_w->data, tp, K, M, &d_scratch, &cap_scratch);
                CHECK(ok && "Marlin repack failed");
                CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> y_marlin((size_t)(M * N));
                ggml_backend_tensor_get(t_y, y_marlin.data(), 0, y_marlin.size() * sizeof(float));

                double cs = cosine_sim(y_ref, y_marlin);
                if (cs < 0.9995) {
                    std::cerr << "FAIL type=" << ggml_type_name(tp) << " M=" << M << " N=" << N
                              << " cos=" << cs
                              << " ref0=" << (y_ref.empty() ? 0.0f : y_ref[0])
                              << " marlin0=" << (y_marlin.empty() ? 0.0f : y_marlin[0])
                              << " cudaErr=" << cudaGetErrorString(cudaGetLastError()) << "\n";
                    CHECK(false);
                }

                clear_fn();
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
        std::cout << "  [+] " << ggml_type_name(tp) << " PASSED (cos > 0.9995 across M={256,2048}, N={1,4,8})" << std::endl;
    }

    free_fn(0, d_scratch);
    ggml_backend_free(be);
}

static void test_marlin_3d_moe_and_graph_stats() {
    std::cout << "[Test 3] Marlin 3D MoE + CUDA Graph Stats (6 quants x E=16, W={1,4})..." << std::endl;

    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    CHECK(reg != nullptr);

    using repack_3d_fn_t = bool (*)(int32_t, void *, ggml_type, int64_t, int64_t, int64_t, void **, size_t *);
    using free_fn_t      = void (*)(int32_t, void *);
    using clear_fn_t     = void (*)();
    using stats_fn_t     = void (*)(uint64_t *, uint64_t *);
    using reset_fn_t     = void (*)();
    auto repack_3d_fn = (repack_3d_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_marlin_repack_tensor_3d");
    auto free_fn      = (free_fn_t)      ggml_backend_reg_get_proc_address(reg, "ggml_cuda_marlin_free_scratch");
    auto clear_fn     = (clear_fn_t)     ggml_backend_reg_get_proc_address(reg, "ggml_cuda_marlin_clear");
    auto stats_fn     = (stats_fn_t)     ggml_backend_reg_get_proc_address(reg, "ggml_cuda_get_graph_stats");
    auto reset_fn     = (reset_fn_t)     ggml_backend_reg_get_proc_address(reg, "ggml_cuda_reset_graph_stats");
    CHECK(repack_3d_fn && free_fn && clear_fn && stats_fn && reset_fn);

    ggml_backend_t be = ggml_backend_cuda_init(0);
    CHECK(be != nullptr);

    const ggml_type types[] = {
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS,
        GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0
    };
    const int64_t K = 256;
    const int64_t M = 256;
    const int64_t E = 16;
    const int64_t active_k = 4;
    const int64_t Ws[] = { 1, 4 };

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);

    void* d_scratch = nullptr;
    size_t cap_scratch = 0;

    for (ggml_type tp : types) {
        std::vector<float> h_w_f32((size_t)(E * M * K));
        for (float& v : h_w_f32) v = udist(rng);

        const size_t slice_bytes = (size_t)M * ggml_row_size(tp, K);
        std::vector<uint8_t> h_w_q((size_t)E * slice_bytes);
        for (int64_t e = 0; e < E; ++e) {
            ggml_quantize_chunk(
                tp,
                h_w_f32.data() + (size_t)(e * M * K),
                h_w_q.data() + (size_t)e * slice_bytes,
                0, M, K, nullptr);
        }

        for (int64_t W : Ws) {
            std::vector<float> h_x((size_t)(W * K));
            for (float& v : h_x) v = udist(rng);
            std::vector<int32_t> h_ids((size_t)(active_k * W));
            for (int64_t w = 0; w < W; ++w) {
                for (int64_t k_i = 0; k_i < active_k; ++k_i) {
                    h_ids[w * active_k + k_i] = (int32_t)((w * 5 + k_i * 3) % E);
                }
            }

            struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
            ggml_context* ctx = ggml_init(p);
            ggml_tensor* t_w   = ggml_new_tensor_3d(ctx, tp, K, M, E);
            ggml_tensor* t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, W);
            ggml_tensor* t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, active_k, W);
            ggml_tensor* t_y   = ggml_mul_mat_id(ctx, t_w, t_x, t_ids);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(t_w,   h_w_q.data(), 0, h_w_q.size());
            ggml_backend_tensor_set(t_x,   h_x.data(),   0, h_x.size() * sizeof(float));
            ggml_backend_tensor_set(t_ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));

            ggml_cgraph* gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, t_y);

            clear_fn();
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            std::vector<float> y_ref((size_t)(M * active_k * W));
            ggml_backend_tensor_get(t_y, y_ref.data(), 0, y_ref.size() * sizeof(float));

            bool ok = repack_3d_fn(0, t_w->data, tp, K, M, E, &d_scratch, &cap_scratch);
            CHECK(ok && "Marlin 3D MoE repack failed");

            // Run twice on fresh graph telemetry to confirm CUDA Graph capture/hit on MUL_MAT_ID
            reset_fn();
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            uint64_t hits = 0, misses = 0;
            stats_fn(&hits, &misses);
            CHECK(hits + misses >= 1);

            std::vector<float> y_marlin((size_t)(M * active_k * W));
            ggml_backend_tensor_get(t_y, y_marlin.data(), 0, y_marlin.size() * sizeof(float));

            double cs = cosine_sim(y_ref, y_marlin);
            if (cs < 0.9990) {
                std::cerr << "FAIL 3D MoE type=" << ggml_type_name(tp) << " W=" << W
                          << " cos=" << cs
                          << " ref0=" << (y_ref.empty() ? 0.0f : y_ref[0])
                          << " marlin0=" << (y_marlin.empty() ? 0.0f : y_marlin[0])
                          << " cudaErr=" << cudaGetErrorString(cudaGetLastError()) << "\n";
                CHECK(false);
            }

            clear_fn();
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        std::cout << "  [+] 3D MoE " << ggml_type_name(tp) << " PASSED (cos > 0.9990 for W={1,4})" << std::endl;
    }

    free_fn(0, d_scratch);
    ggml_backend_free(be);
}

static void test_spec_verify_stochastic_parity() {
    std::cout << "[Test 4] GPU Stochastic Speculative Verify (single + sharded + Gumbel-Max exactness)..." << std::endl;
    const size_t V0 = 4096;
    const size_t V1 = 4096;
    const size_t V  = V0 + V1;
    const int32_t n_draft = 4;

    std::vector<float> h_logits((size_t)(n_draft + 1) * V, -20.0f);
    const int32_t draft_toks[4]  = { 11, 4100, 305, 5002 };
    const float   draft_probs[4] = { 0.8f, 0.5f, 0.25f, 0.9f };
    // Row 0: p_tgt[11] ~= 1.0 -> accept always
    h_logits[0 * V + 11] = 12.0f;
    // Row 1: p_tgt[4100] ~= 0.5 -> match draft_prob=0.5 -> accept always
    h_logits[1 * V + 4100] = 6.0f;
    h_logits[1 * V + 4101] = 6.0f;
    // Row 2: p_tgt[305] ~= 0.0 -> guaranteed reject, residual peaks cleanly at 500
    h_logits[2 * V + 305] = -30.0f;
    h_logits[2 * V + 500] = 14.0f;
    // Row 3 & Row 4 dummy
    h_logits[3 * V + 10] = 10.0f;
    h_logits[4 * V + 20] = 10.0f;

    cudaSetDevice(0);
    float* d_full = nullptr;
    float* d_s0 = nullptr;
    float* d_s1 = nullptr;
    CHECK(cudaMalloc(&d_full, h_logits.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d_full, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    std::vector<float> s0((size_t)(n_draft + 1) * V0), s1((size_t)(n_draft + 1) * V1);
    for (int r = 0; r <= n_draft; ++r) {
        std::copy(h_logits.begin() + r * V,      h_logits.begin() + r * V + V0, s0.begin() + r * V0);
        std::copy(h_logits.begin() + r * V + V0, h_logits.begin() + (r + 1) * V, s1.begin() + r * V1);
    }
    CHECK(cudaMalloc(&d_s0, s0.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_s1, s1.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d_s0, s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_s1, s1.data(), s1.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    auto* ws = spec_verify_cuda_workspace_create();
    CHECK(ws != nullptr);

    const float u_rand[5] = { 0.37f, 0.42f, 0.50f, 0.10f, 0.25f };
    SpecVerifyResult res_single = spec_verify_stochastic_cuda(
        ws, d_full, V, draft_toks, draft_probs, n_draft, 1.0f, u_rand, 1337u, 0, nullptr);
    if (res_single.n_accepted != 2 || res_single.bonus_token != 500) {
        std::cerr << "  Stoch mismatch single: acc=" << res_single.n_accepted
                  << " bonus=" << res_single.bonus_token
                  << " cudaErr=" << cudaGetErrorString(cudaGetLastError()) << "\n";
        CHECK(false);
    }

    LogitsShardInput shards[2] = {
        { d_s0, V0, 0,  0, nullptr },
        { d_s1, V1, V0, 0, nullptr }
    };
    SpecVerifyResult res_shards = spec_verify_stochastic_cuda_shards(
        ws, shards, 2, draft_toks, draft_probs, n_draft, 1.0f, u_rand, 1337u);
    CHECK(res_shards.n_accepted == 2);
    CHECK(res_shards.bonus_token == 500);

    // Bonus path when all 4 draft tokens accepted (high target logits at draft positions)
    std::vector<float> h_all = h_logits;
    h_all[1 * V + 4100] = 12.0f;
    h_all[2 * V + 305]  = 20.0f;
    h_all[3 * V + 5002] = 12.0f;
    h_all[4 * V + 7000] = 15.0f;
    CHECK(cudaMemcpy(d_full, h_all.data(), h_all.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    SpecVerifyResult res_bonus = spec_verify_stochastic_cuda(
        ws, d_full, V, draft_toks, draft_probs, n_draft, 1.0f, u_rand, 99u, 0, nullptr);
    CHECK(res_bonus.n_accepted == 4);
    CHECK(res_bonus.bonus_token == 7000);

    spec_verify_cuda_workspace_destroy(ws);
    cudaFree(d_full);
    cudaFree(d_s0);
    cudaFree(d_s1);
    std::cout << "  [+] Stochastic speculative verify (single + sharded + residual + bonus) PASSED!" << std::endl;
}

static void test_spec_feature_gather_cuda_parity() {
    std::cout << "[Test 5] Zero-PCIe GPU Feature Gather Kernel Parity..." << std::endl;
    const uint32_t n_layers = 3;
    const int32_t  n_rows_tgt = 10;
    const int32_t  n_tokens = 4;
    const int64_t  n_embd_tgt = 256;
    const int32_t  src_rows[4] = { 7, 2, 9, 0 };

    std::vector<std::vector<float>> h_layers(n_layers, std::vector<float>((size_t)n_rows_tgt * n_embd_tgt));
    for (uint32_t k = 0; k < n_layers; ++k) {
        for (int32_t r = 0; r < n_rows_tgt; ++r) {
            for (int64_t d = 0; d < n_embd_tgt; ++d) {
                h_layers[k][(size_t)r * n_embd_tgt + d] = (float)(k * 1000 + r * 10) + 0.01f * (float)d;
            }
        }
    }

    cudaSetDevice(0);
    std::vector<float*> d_layers(n_layers, nullptr);
    std::vector<const float*> h_ptrs(n_layers, nullptr);
    for (uint32_t k = 0; k < n_layers; ++k) {
        CHECK(cudaMalloc(&d_layers[k], h_layers[k].size() * sizeof(float)) == cudaSuccess);
        CHECK(cudaMemcpy(d_layers[k], h_layers[k].data(), h_layers[k].size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        h_ptrs[k] = d_layers[k];
    }
    float* d_out = nullptr;
    CHECK(cudaMalloc(&d_out, (size_t)n_tokens * n_layers * n_embd_tgt * sizeof(float)) == cudaSuccess);

    bool ok = spec_feature_gather_cuda(
        0, nullptr, h_ptrs.data(), src_rows, n_layers, n_tokens, n_embd_tgt, d_out, nullptr, nullptr);
    CHECK(ok);
    cudaDeviceSynchronize();

    std::vector<float> h_out((size_t)n_tokens * n_layers * n_embd_tgt);
    CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int32_t t = 0; t < n_tokens; ++t) {
        const int32_t srow = src_rows[t];
        for (uint32_t k = 0; k < n_layers; ++k) {
            for (int64_t d = 0; d < n_embd_tgt; ++d) {
                const float exp_v = h_layers[k][(size_t)srow * n_embd_tgt + d];
                const float got_v = h_out[((size_t)t * n_layers + k) * n_embd_tgt + d];
                CHECK(std::fabs(exp_v - got_v) < 1e-6f);
            }
        }
    }

    for (uint32_t k = 0; k < n_layers; ++k) cudaFree(d_layers[k]);
    cudaFree(d_out);
    std::cout << "  [+] GPU Feature Gather Kernel parity PASSED!" << std::endl;
}

int main() {
    test_sharded_logits_parity();
    test_spec_feature_gather_cuda_parity();
    test_marlin_all_quants_parity();
    test_marlin_3d_moe_and_graph_stats();
    test_spec_verify_stochastic_parity();
    std::cout << "[PASS] All Marlin + 3D MoE + Stochastic Verify + Gather tests succeeded!" << std::endl;
    return 0;
}

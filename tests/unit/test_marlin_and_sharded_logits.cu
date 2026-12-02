#include "kernels/reduce_logits.h"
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
    assert(dev_count >= 1);
    const int dev0 = 0;
    const int dev1 = (dev_count >= 2) ? 1 : 0;

    std::vector<float> s0(B * V0), s1(B * V1);
    for (size_t r = 0; r < B; ++r) {
        std::copy(h_logits.begin() + r * V,      h_logits.begin() + r * V + V0, s0.begin() + r * V0);
        std::copy(h_logits.begin() + r * V + V0, h_logits.begin() + (r + 1) * V, s1.begin() + r * V1);
    }

    float *d0 = nullptr, *d1 = nullptr;
    cudaSetDevice(dev0);
    assert(cudaMalloc(&d0, s0.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMemcpy(d0, s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    cudaSetDevice(dev1);
    assert(cudaMalloc(&d1, s1.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMemcpy(d1, s1.data(), s1.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    auto* ws = reduce_logits_cuda_workspace_create();
    assert(ws != nullptr);

    LogitsShardInput shards[2] = {
        { d0, V0, 0,  dev0, nullptr },
        { d1, V1, V0, dev1, nullptr }
    };
    std::vector<LogitsReduction4> gpu_out(B);
    reduce_logits_cuda_shards_to_host(ws, shards, 2, B, V, gpu_out.data());

    for (size_t r = 0; r < B; ++r) {
        for (int k = 0; k < 4; ++k) {
            assert(gpu_out[r].tok[k] == cpu_ref[r].tok[k]);
            assert(std::fabs(gpu_out[r].prob[k] - cpu_ref[r].prob[k]) < 1e-3f);
        }
        assert(std::fabs(gpu_out[r].entropy_estimate - cpu_ref[r].entropy_estimate) < 2e-3f);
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
    assert(reg != nullptr);

    using repack_fn_t = bool (*)(int32_t, void *, ggml_type, int64_t, int64_t, void **, size_t *);
    using free_fn_t   = void (*)(int32_t, void *);
    using clear_fn_t  = void (*)();
    auto repack_fn = (repack_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_marlin_repack_tensor");
    auto free_fn   = (free_fn_t)   ggml_backend_reg_get_proc_address(reg, "ggml_cuda_marlin_free_scratch");
    auto clear_fn  = (clear_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_cuda_marlin_clear");
    assert(repack_fn && free_fn && clear_fn);

    ggml_backend_t be = ggml_backend_cuda_init(0);
    assert(be != nullptr);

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
                assert(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> y_ref((size_t)(M * N));
                ggml_backend_tensor_get(t_y, y_ref.data(), 0, y_ref.size() * sizeof(float));

                // 2. Repack in-VRAM & run Marlin GEMM
                bool ok = repack_fn(0, t_w->data, tp, K, M, &d_scratch, &cap_scratch);
                assert(ok && "Marlin repack failed");
                assert(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> y_marlin((size_t)(M * N));
                ggml_backend_tensor_get(t_y, y_marlin.data(), 0, y_marlin.size() * sizeof(float));

                double cs = cosine_sim(y_ref, y_marlin);
                if (cs < 0.9995) {
                    std::cerr << "FAIL type=" << ggml_type_name(tp) << " M=" << M << " N=" << N << " cos=" << cs << "\n";
                    assert(false);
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

int main() {
    test_sharded_logits_parity();
    test_marlin_all_quants_parity();
    std::cout << "[PASS] All Marlin + Sharded Logits parity tests succeeded!" << std::endl;
    return 0;
}

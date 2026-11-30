#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct QuantCase {
    ggml_type type;
    const char * name;
    int K;
    int N;
};

static bool run_case(ggml_backend_t cuda_bk, const QuantCase & qc, int W, std::mt19937 & rng) {
    const int K = qc.K;
    const int N = qc.N;

    std::normal_distribution<float> dist_w(0.0f, 0.5f);
    std::normal_distribution<float> dist_x(0.0f, 1.0f);

    std::vector<float> h_w_f32((size_t) K * N);
    std::vector<float> h_x_f32((size_t) K * W);
    for (float & v : h_w_f32) v = dist_w(rng);
    for (float & v : h_x_f32) v = dist_x(rng);

    const size_t row_bytes = ggml_row_size(qc.type, K);
    const size_t q_bytes = row_bytes * N;
    std::vector<uint8_t> h_w_q(q_bytes);
    ggml_quantize_init(qc.type);
    ggml_quantize_chunk(qc.type, h_w_f32.data(), h_w_q.data(), 0, N, K, nullptr);

    // Exact FP32 reference from dequantized quantized weights
    const auto * traits = ggml_get_type_traits(qc.type);
    std::vector<float> h_w_dq(K);
    std::vector<float> y_ref((size_t) N * W, 0.0f);
    for (int r = 0; r < N; ++r) {
        traits->to_float(h_w_q.data() + (size_t) r * row_bytes, h_w_dq.data(), K);
        for (int c = 0; c < W; ++c) {
            double acc = 0.0;
            const float * x_col = h_x_f32.data() + (size_t) c * K;
            for (int k = 0; k < K; ++k) {
                acc += (double) h_w_dq[k] * (double) x_col[k];
            }
            y_ref[(size_t) c * N + r] = (float) acc;
        }
    }

    ggml_init_params gp{ /*.mem_size =*/ 64 * 1024 * 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * w_ctx = ggml_init(gp);
    ggml_tensor * t_w = ggml_new_tensor_2d(w_ctx, qc.type, K, N);
    ggml_set_name(t_w, "blk.0.ffn_gate.weight");
    ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors_from_buft(
        w_ctx, ggml_backend_get_default_buffer_type(cuda_bk));
    ggml_backend_tensor_set(t_w, h_w_q.data(), 0, q_bytes);

    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, W);
    ggml_set_name(t_x, "x");
    ggml_tensor * t_y = ggml_mul_mat(ctx, t_w, t_x);
    ggml_backend_buffer_t act_buf = ggml_backend_alloc_ctx_tensors(ctx, cuda_bk);
    ggml_backend_tensor_set(t_x, h_x_f32.data(), 0, h_x_f32.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_y);

    // Warmup (includes lazy repack + CUDA graph capture warmup)
    for (int i = 0; i < 16; ++i) {
        ggml_backend_graph_compute(cuda_bk, gf);
    }
    ggml_backend_synchronize(cuda_bk);

    std::vector<float> y_gpu((size_t) N * W);
    ggml_backend_tensor_get(t_y, y_gpu.data(), 0, y_gpu.size() * sizeof(float));

    const int iters = (K >= 4096) ? 50 : 20;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0, 0);
    for (int it = 0; it < iters; ++it) {
        ggml_backend_graph_compute(cuda_bk, gf);
    }
    cudaEventRecord(ev1, 0);
    cudaEventSynchronize(ev1);
    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    const double ms = (double) total_ms / iters;
    const double gbps = ((double) q_bytes / 1e9) / (ms / 1e3);

    ggml_backend_buffer_free(act_buf);
    ggml_backend_buffer_free(w_buf);
    ggml_free(w_ctx);
    ggml_free(ctx);

    double dot = 0.0, n_ref = 0.0, n_gpu = 0.0, sse = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        const double a = y_ref[i];
        const double b = y_gpu[i];
        if (!std::isfinite(b)) {
            std::printf("FAIL %s W=%d: NaN/Inf at %zu\n", qc.name, W, i);
            return false;
        }
        dot += a * b;
        n_ref += a * a;
        n_gpu += b * b;
        const double d = a - b;
        sse += d * d;
        max_abs = std::max(max_abs, std::fabs(d));
    }
    const double cos = dot / (std::sqrt(n_ref * n_gpu) + 1e-12);
    const double rel_rmse = std::sqrt(sse / y_ref.size()) / (std::sqrt(n_ref / y_ref.size()) + 1e-12);

    const bool ok = (cos > 0.99999) && (rel_rmse < 2e-3);
    std::printf("%-7s K=%4d N=%4d W=%2d: cos=%.7f rel_rmse=%.6f max_abs=%.4f %6.3f ms (%5.1f GB/s) [%s]\n",
                qc.name, K, N, W, cos, rel_rmse, max_abs, ms, gbps, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    ggml_backend_t cuda_bk = ggml_backend_cuda_init(0);
    if (!cuda_bk) {
        std::printf("SKIP: cuda init failed\n");
        return 1;
    }

    const QuantCase cases[] = {
        {GGML_TYPE_Q4_K,   "Q4_K",   512,  512},
        {GGML_TYPE_Q5_K,   "Q5_K",   512,  512},
        {GGML_TYPE_Q6_K,   "Q6_K",   512,  512},
        {GGML_TYPE_IQ4_XS, "IQ4_XS", 512,  512},
        {GGML_TYPE_Q8_0,   "Q8_0",   512,  512},
        {GGML_TYPE_Q4_0,   "Q4_0",   512,  512},
        {GGML_TYPE_IQ4_NL, "IQ4_NL", 512,  512},
        {GGML_TYPE_IQ4_XS, "IQ4_XS", 4096, 4096},
        {GGML_TYPE_Q4_K,   "Q4_K",   4096, 4096},
        {GGML_TYPE_Q5_K,   "Q5_K",   4096, 4096},
    };
    const int widths[] = {1, 4, 6, 8, 12, 16, 24};

    std::mt19937 rng(42);
    int fails = 0;
    for (const auto & qc : cases) {
        for (int W : widths) {
            if (qc.K >= 4096 && W != 1 && W != 6 && W != 8 && W != 16) {
                continue;
            }
            if (!run_case(cuda_bk, qc, W, rng)) {
                ++fails;
            }
        }
    }

    ggml_backend_free(cuda_bk);
    std::printf("TOTAL FAILS: %d\n", fails);
    return fails == 0 ? 0 : 1;
}

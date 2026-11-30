// Correctness + latency microbenchmark for GPU logits reduction.
// Synthetic [W, n_vocab] logits resident on device; compares GPU reduction against CPU reference.
#include "kernels/reduce_logits.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace diffusion::kernels;

static int check(const std::vector<LogitsReduction>& gpu, const std::vector<LogitsReduction>& ref, const char* tag) {
    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const auto& a = gpu[i];
        const auto& b = ref[i];
        const bool tok_ok = a.top_token == b.top_token && a.second_token == b.second_token;
        const bool num_ok = std::fabs(a.top_prob - b.top_prob) < 1e-3f &&
                            std::fabs(a.second_prob - b.second_prob) < 1e-3f &&
                            std::fabs(a.entropy_estimate - b.entropy_estimate) < 2e-3f;
        if (!tok_ok || !num_ok) {
            ++bad;
            std::printf("[%s] row %zu MISMATCH gpu(t1=%d t2=%d p1=%.5f p2=%.5f H=%.5f) ref(t1=%d t2=%d p1=%.5f p2=%.5f H=%.5f)\n",
                        tag, i, a.top_token, a.second_token, a.top_prob, a.second_prob, a.entropy_estimate,
                        b.top_token, b.second_token, b.top_prob, b.second_prob, b.entropy_estimate);
        }
    }
    return bad;
}

int main() {
    int fails = 0;
    const size_t vocabs[] = {248320, 151936, 32000, 262144, 100003}; // incl. non-multiple-of-4
    const size_t widths[] = {1, 4, 8, 16};
    std::mt19937 rng(1234);

    for (size_t n_vocab : vocabs) {
        for (size_t W : widths) {
            std::vector<float> h(W * n_vocab);
            std::normal_distribution<float> nd(0.0f, 2.5f);
            for (auto& v : h) v = nd(rng);
            // peaked rows for realistic confidence spread
            for (size_t r = 0; r < W; ++r) {
                h[r * n_vocab + (r * 7919) % n_vocab] += 8.0f + (float)r;
                h[r * n_vocab + (r * 104729 + 3) % n_vocab] += 6.0f;
            }
            float* d = nullptr;
            cudaMalloc(&d, h.size() * sizeof(float));
            cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);

            std::vector<LogitsReduction> ref(W), gpu(W);
            reduce_logits_cpu(h.data(), n_vocab, W, ref.data());

            void* dbuf = nullptr;
            size_t dcap = 0;
            reduce_logits_cuda_to_host(d, n_vocab, W, gpu.data(), &dbuf, &dcap, 0);
            int bad = check(gpu, ref, "gpu");
            fails += bad;

            // latency (steady state)
            const int iters = 300;
            for (int i = 0; i < 20; ++i) reduce_logits_cuda_to_host(d, n_vocab, W, gpu.data(), &dbuf, &dcap, 0);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) reduce_logits_cuda_to_host(d, n_vocab, W, gpu.data(), &dbuf, &dcap, 0);
            auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            std::printf("vocab=%-7zu W=%-2zu  %8.1f us/call  mismatches=%d\n", n_vocab, W, us, bad);

            reduce_logits_cuda_free(dbuf, 0);
            cudaFree(d);
        }
    }
    std::printf(fails == 0 ? "PASS\n" : "FAIL (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}

// Per-pass latency probe: times BackendLlama::eval for W tokens/pass under different configs.
// usage: bench_decode <model.gguf> <split: layer|tensor> <n_rs_seq|-1> [ubatch=128] [profile_W]
// With -DUSE_CUPTI and profile_W given, records every GPU kernel (CUPTI activity API, no admin
// perf-counter permission needed) during the timed iterations and prints a per-pass kernel breakdown.
#include "llama/backend_llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#ifdef USE_CUPTI
#include <cupti.h>
#include <malloc.h>
struct KStat { double ns = 0; long n = 0; };
static std::map<std::string, KStat> g_stats[8];
static double g_busy_ns[8] = {0};
static void CUPTIAPI bufReq(uint8_t** b, size_t* size, size_t* maxRec) {
    *size = 16 * 1024 * 1024; *maxRec = 0; *b = (uint8_t*)_aligned_malloc(*size, 8);
}
static void CUPTIAPI bufDone(CUcontext, uint32_t, uint8_t* b, size_t, size_t valid) {
    CUpti_Activity* rec = nullptr;
    while (cuptiActivityGetNextRecord(b, valid, &rec) == CUPTI_SUCCESS) {
        if (rec->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || rec->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            auto* k = (CUpti_ActivityKernel11*)rec;
            const int dev = k->deviceId < 8 ? (int)k->deviceId : 7;
            std::string name = k->name ? k->name : "?";
            if (name.size() > 110) name.resize(110);
            auto& s = g_stats[dev][name];
            s.ns += (double)(k->end - k->start); s.n++;
            g_busy_ns[dev] += (double)(k->end - k->start);
        }
    }
    _aligned_free(b);
}
#endif

using namespace diffusion;

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: bench_decode model split n_rs_seq [ubatch] [profile_W]\n"); return 2; }
    BackendConfig cfg;
    cfg.model_path = argv[1];
    cfg.split_mode = (std::strcmp(argv[2], "tensor") == 0) ? 3 : 1;
    cfg.n_rs_seq = std::atoi(argv[3]);
    cfg.n_ubatch = argc > 4 ? std::atoi(argv[4]) : 128;
    const int profW = argc > 5 ? std::atoi(argv[5]) : 0;
    cfg.n_batch = 512;
    cfg.n_ctx = 2048;
    cfg.n_gpu_layers = 999;
    cfg.n_threads = 4;
    cfg.flash_attn = true;
    if (cfg.split_mode == 1) cfg.tensor_split_str = "52,48";

    BackendLlama be(cfg);
    be.set_skip_host_logits_copy(true); // eval() then synchronizes without a host logits copy
    std::vector<int32_t> prompt(32);
    for (int i = 0; i < 32; ++i) prompt[i] = 1000 + i;
    be.kv_clear(0);
    be.eval(prompt.data(), 32, 0, false, 0);

    int pos = 32;
    const int Ws[] = {1, 2, 4, 6, 8};
    for (int W : Ws) {
        if (profW && W != profW) continue;
        std::vector<int32_t> t(W);
        for (int i = 0; i < W; ++i) t[i] = 2000 + i;
        for (int i = 0; i < 8; ++i) { be.eval(t.data(), W, pos, true, 0); pos += W; }
        const int iters = 30;
#ifdef USE_CUPTI
        if (profW) {
            cuptiActivityRegisterCallbacks(bufReq, bufDone);
            cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
        }
#endif
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) { be.eval(t.data(), W, pos, true, 0); pos += W; }
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::printf("RESULT split=%s rs=%s W=%d  %.2f ms/pass  (%.1f pass/s)\n", argv[2], argv[3], W, ms, 1000.0 / ms);
#ifdef USE_CUPTI
        if (profW) {
            cuptiActivityFlushAll(1);
            for (int d = 0; d < 2; ++d) {
                std::printf("PROF dev%d kernel-busy %.2f ms/pass of %.2f ms wall/pass\n", d, g_busy_ns[d] / 1e6 / iters, ms);
                std::vector<std::pair<std::string, KStat>> v(g_stats[d].begin(), g_stats[d].end());
                std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.ns > b.second.ns; });
                for (size_t i = 0; i < v.size() && i < 14; ++i)
                    std::printf("PROF dev%d %7.3f ms/pass  %6.1f launches/pass  %s\n", d, v[i].second.ns / 1e6 / iters,
                                (double)v[i].second.n / iters, v[i].first.c_str());
            }
        }
#endif
        std::fflush(stdout);
    }
    return 0;
}

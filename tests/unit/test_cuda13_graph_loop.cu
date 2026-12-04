#include "kernels/diff_graph_loop.h"
#include "llama/backend_llama.h"
#include "llama/tokenizer_llama.h"
#include "llama/sampler_llama.h"
#include "os/system_tuner.h"
#include "scheduler_diffusion.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

struct DevLoopProbe {
    cudaGraphConditionalHandle handle;
    int32_t counter;
    int32_t limit;
    int32_t accum;
};

__global__ void probe_child_kernel(DevLoopProbe* p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        p->accum += (p->counter + 1) * 10;
    }
}

__global__ void probe_step_cond_kernel(DevLoopProbe* p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        p->counter++;
        cudaGraphSetConditional(p->handle, (p->counter < p->limit) ? 1u : 0u);
    }
}

static bool test_cuda13_while_child_graph_mechanics() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("[skip] No CUDA device present\n");
        return true;
    }
    cudaSetDevice(0);
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess);

    DevLoopProbe* d_probe = nullptr;
    CHECK(cudaMalloc(&d_probe, sizeof(DevLoopProbe)) == cudaSuccess);

    // Build reusable child graph: probe_child_kernel
    cudaGraph_t child_graph = nullptr;
    CHECK(cudaGraphCreate(&child_graph, 0) == cudaSuccess);
    CHECK(cudaStreamBeginCaptureToGraph(stream, child_graph, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) == cudaSuccess);
    probe_child_kernel<<<1, 1, 0, stream>>>(d_probe);
    cudaGraph_t dummy = nullptr;
    CHECK(cudaStreamEndCapture(stream, &dummy) == cudaSuccess);

    // Build main graph with WHILE conditional + child graph node
    cudaGraph_t main_graph = nullptr;
    CHECK(cudaGraphCreate(&main_graph, 0) == cudaSuccess);

    cudaGraphConditionalHandle handle = 0;
    CHECK(cudaGraphConditionalHandleCreate(&handle, main_graph, 1, cudaGraphCondAssignDefault) == cudaSuccess);

    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = handle;
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t while_node = nullptr;
    CHECK(cudaGraphAddNode(&while_node, main_graph, nullptr, nullptr, 0, &np) == cudaSuccess);
    cudaGraph_t body = np.conditional.phGraph_out[0];

    cudaGraphNode_t child_node = nullptr;
    CHECK(cudaGraphAddChildGraphNode(&child_node, body, nullptr, 0, child_graph) == cudaSuccess);
    CHECK(cudaStreamBeginCaptureToGraph(stream, body, &child_node, nullptr, 1, cudaStreamCaptureModeRelaxed) == cudaSuccess);
    probe_step_cond_kernel<<<1, 1, 0, stream>>>(d_probe);
    CHECK(cudaStreamEndCapture(stream, &dummy) == cudaSuccess);

    cudaGraphExec_t exec = nullptr;
    CHECK(cudaGraphInstantiate(&exec, main_graph, nullptr, nullptr, 0) == cudaSuccess);

    DevLoopProbe hp{handle, 0, 5, 0};
    CHECK(cudaMemcpyAsync(d_probe, &hp, sizeof(hp), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess);
    CHECK(cudaMemcpyAsync(&hp, d_probe, sizeof(hp), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);

    CHECK(hp.counter == 5);
    CHECK(hp.accum == 10 + 20 + 30 + 40 + 50);

    // Re-run cleanly with default handle reset (=1) and limit=3 -> 10+20+30=60
    hp = DevLoopProbe{handle, 0, 3, 0};
    CHECK(cudaMemcpyAsync(d_probe, &hp, sizeof(hp), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess);
    CHECK(cudaMemcpyAsync(&hp, d_probe, sizeof(hp), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);

    CHECK(hp.counter == 3);
    CHECK(hp.accum == 60);

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(main_graph);
    cudaGraphDestroy(child_graph);
    cudaFree(d_probe);
    cudaStreamDestroy(stream);
    std::printf("[ok] CUDA 13 WHILE + ChildGraphNode mechanics passed\n");
    return true;
}

struct DualSync {
    volatile int32_t go_step;
    volatile int32_t r1_done;
};

__global__ void tp_r0_step(DualSync* sync, int32_t* epoch, int32_t* sum0, cudaGraphConditionalHandle h_while, int limit) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int e = *epoch;
    *sum0 += e;
    while (sync->r1_done != e) __nanosleep(100);
    __threadfence_system();
    const bool keep = (e < limit);
    sync->go_step = keep ? (e + 1) : -1;
    __threadfence_system();
    if (keep) *epoch = e + 1;
    cudaGraphSetConditional(h_while, keep ? 1u : 0u);
}

__global__ void tp_r1_step(DualSync* sync, int32_t* epoch, int32_t* sum1, cudaGraphConditionalHandle h_while) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int e = *epoch;
    *sum1 += e * 2;
    __threadfence_system();
    sync->r1_done = e;
    __threadfence_system();
    int32_t g = sync->go_step;
    while (g == e) {
        __nanosleep(100);
        g = sync->go_step;
    }
    if (g > 0) {
        *epoch = g;
        cudaGraphSetConditional(h_while, 1u);
    } else {
        cudaGraphSetConditional(h_while, 0u);
    }
}

static bool test_cuda13_tp_lockstep_while_mechanics() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[skip] < 2 CUDA GPUs for TP lockstep WHILE test\n");
        return true;
    }
    DualSync* h_sync = nullptr;
    DualSync* d_sync = nullptr;
    CHECK(cudaHostAlloc(&h_sync, sizeof(DualSync), cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess);
    CHECK(cudaHostGetDevicePointer(&d_sync, h_sync, 0) == cudaSuccess);
    h_sync->go_step = 1;
    h_sync->r1_done = 0;

    cudaStream_t s[2] = {};
    int32_t* d_ep[2] = {};
    int32_t* d_sum[2] = {};
    cudaGraph_t gr[2] = {};
    cudaGraphExec_t ex[2] = {};
    cudaGraphConditionalHandle hw[2] = {};

    for (int r = 0; r < 2; ++r) {
        CHECK(cudaSetDevice(r) == cudaSuccess);
        CHECK(cudaStreamCreate(&s[r]) == cudaSuccess);
        CHECK(cudaMalloc(&d_ep[r], sizeof(int32_t)) == cudaSuccess);
        CHECK(cudaMalloc(&d_sum[r], sizeof(int32_t)) == cudaSuccess);
        int32_t one = 1, zero = 0;
        CHECK(cudaMemcpy(d_ep[r], &one, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_sum[r], &zero, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

        CHECK(cudaGraphCreate(&gr[r], 0) == cudaSuccess);
        CHECK(cudaGraphConditionalHandleCreate(&hw[r], gr[r], 1, cudaGraphCondAssignDefault) == cudaSuccess);
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = hw[r];
        np.conditional.type = cudaGraphCondTypeWhile;
        np.conditional.size = 1;
        cudaGraphNode_t wn = nullptr;
        CHECK(cudaGraphAddNode(&wn, gr[r], nullptr, nullptr, 0, &np) == cudaSuccess);
        cudaGraph_t body = np.conditional.phGraph_out[0];
        CHECK(cudaStreamBeginCaptureToGraph(s[r], body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) == cudaSuccess);
        if (r == 0) tp_r0_step<<<1, 1, 0, s[0]>>>(d_sync, d_ep[0], d_sum[0], hw[0], 6);
        else        tp_r1_step<<<1, 1, 0, s[1]>>>(d_sync, d_ep[1], d_sum[1], hw[1]);
        cudaGraph_t dummy = nullptr;
        CHECK(cudaStreamEndCapture(s[r], &dummy) == cudaSuccess);
        CHECK(cudaGraphInstantiate(&ex[r], gr[r], nullptr, nullptr, 0) == cudaSuccess);
    }

    for (int r = 0; r < 2; ++r) {
        CHECK(cudaSetDevice(r) == cudaSuccess);
        CHECK(cudaGraphLaunch(ex[r], s[r]) == cudaSuccess);
    }
    int32_t h_sum[2] = {0, 0};
    for (int r = 0; r < 2; ++r) {
        CHECK(cudaSetDevice(r) == cudaSuccess);
        CHECK(cudaStreamSynchronize(s[r]) == cudaSuccess);
        CHECK(cudaMemcpy(&h_sum[r], d_sum[r], sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    CHECK(h_sum[0] == 21); // 1+2+3+4+5+6
    CHECK(h_sum[1] == 42); // 2*(1+2+3+4+5+6)

    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaGraphExecDestroy(ex[r]);
        cudaGraphDestroy(gr[r]);
        cudaFree(d_ep[r]);
        cudaFree(d_sum[r]);
        cudaStreamDestroy(s[r]);
    }
    cudaFreeHost(h_sync);
    std::printf("[ok] CUDA 13 2-GPU TP lockstep WHILE handshake passed\n");
    return true;
}

static void test_runner_defensive_lifecycle() {
    diffusion::kernels::Cuda13GraphLoopRunner runner;
    CHECK(!runner.is_ready());
    llama_diffusion_graph_io invalid_io{};
    diffusion::kernels::CudaGraphLoopParams params{};
    CHECK(!runner.prepare(nullptr, invalid_io, params));
    CHECK(!runner.is_ready());
    runner.release();
    std::printf("[ok] Cuda13GraphLoopRunner defensive lifecycle passed\n");
}

static bool test_model_eager_vs_graph(const std::string& model_path) {
    using namespace diffusion;
    BackendConfig bcfg;
    bcfg.model_path = model_path;
    bcfg.n_ctx = 1024;
    bcfg.flash_attn = true;

    GenParams gparams;
    gparams.n_predict = 32;
    gparams.sampling.temp = 0.0f;
    gparams.sampling.seed = 42;
    os::ExplicitFlags flags;
    flags.n_ctx = true;
    os::auto_tune_system(bcfg, gparams, flags, false);

    // Test Eager baseline
    bcfg.cond_graph_loop = false;
    bcfg.cuda_tuning.enable_cond_graph_loop = 0;
    BackendLlama be_eager(bcfg);
    TokenizerLlama tok_eager(be_eager.raw_vocab());
    auto smp_eager = SamplerLlama::create(be_eager.raw_vocab(), be_eager.n_vocab(), gparams.sampling);
    SchedulerDiffusion sched_eager(be_eager, tok_eager, *smp_eager);
    std::vector<int32_t> prompt = tok_eager.tokenize("Write a two-sentence summary of why GPUs are parallel processors.", true, false);
    const auto r_eager = sched_eager.run(prompt, gparams);
    CHECK(!r_eager.tokens.empty());

    // Test CUDA 13 Conditional Graph Loop
    bcfg.cond_graph_loop = true;
    bcfg.cuda_tuning.enable_cond_graph_loop = (bcfg.split_mode == 3) ? 2 : 1;
    BackendLlama be_graph(bcfg);
    TokenizerLlama tok_graph(be_graph.raw_vocab());
    auto smp_graph = SamplerLlama::create(be_graph.raw_vocab(), be_graph.n_vocab(), gparams.sampling);
    SchedulerDiffusion sched_graph(be_graph, tok_graph, *smp_graph);
    const auto r_graph = sched_graph.run(prompt, gparams);
    CHECK(!r_graph.tokens.empty());

    std::printf("[ok] Model Eager vs Graph: eager=%.2f tok/s (%d tok), graph=%.2f tok/s (%d tok)\n",
                r_eager.tok_per_s, static_cast<int>(r_eager.tokens.size()),
                r_graph.tok_per_s, static_cast<int>(r_graph.tokens.size()));
    return true;
}

} // namespace

int main(int argc, char** argv) {
    CHECK(test_cuda13_while_child_graph_mechanics());
    CHECK(test_cuda13_tp_lockstep_while_mechanics());
    test_runner_defensive_lifecycle();

    std::string model_path;
    if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
        model_path = argv[1];
    } else if (const char* env_m = std::getenv("DIFFUSION_TEST_MODEL")) {
        model_path = env_m;
    }
    if (!model_path.empty()) {
        CHECK(test_model_eager_vs_graph(model_path));
    }
    std::printf("test_cuda13_graph_loop PASSED\n");
    return 0;
}

#pragma once

#include <cstdint>
#include <cstddef>

namespace diffusion {
namespace kernels {

struct LogitsReduction {
    int32_t top_token;
    int32_t second_token;
    float max_logit;
    float second_logit;
    float top_prob;
    float second_prob;
    float entropy_estimate;
};

struct LogitsReduction4 {
    int32_t tok[4]   = {-1, -1, -1, -1};
    float   logit[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float   prob[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float   sum_exp  = 0.0f;
    float   sum_z_exp = 0.0f;
    float   entropy_estimate = 1.0f;

    LogitsReduction to_legacy() const {
        return LogitsReduction{
            tok[0], tok[1],
            logit[0], logit[1],
            prob[0], prob[1],
            entropy_estimate
        };
    }
};

struct LogitsShardInput {
    const float* d_logits = nullptr;
    size_t n_vocab_shard = 0;
    int32_t vocab_offset = 0;
    int32_t device_id = -1;
    void* cuda_stream = nullptr;
};

// Evaluates whether a GPU reduction backend is available for current platform
bool has_gpu_reduction();

// Host fallback SIMD reduction
void reduce_logits_cpu(
    const float* logits,
    size_t n_vocab,
    size_t batch_size,
    LogitsReduction* out_reductions
);

void reduce_logits_cpu_top4(
    const float* logits,
    size_t n_vocab,
    size_t batch_size,
    LogitsReduction4* out_reductions
);

// Merges already-reduced shard partial structs (one array per shard of size batch_size)
void merge_logits_shards_top4(
    const LogitsReduction4* const* shard_results,
    size_t n_shards,
    size_t batch_size,
    size_t total_vocab,
    LogitsReduction4* out_merged
);

#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
struct ReduceLogitsCudaWorkspace;
ReduceLogitsCudaWorkspace* reduce_logits_cuda_workspace_create();
void reduce_logits_cuda_workspace_destroy(ReduceLogitsCudaWorkspace* ws);

void reduce_logits_cuda_top4_to_host(
    ReduceLogitsCudaWorkspace* ws,
    const float* d_logits,
    size_t n_vocab,
    size_t batch_size,
    LogitsReduction4* h_out,
    int device_id = -1,
    void* cuda_stream = nullptr
);

void reduce_logits_cuda_shards_to_host(
    ReduceLogitsCudaWorkspace* ws,
    const LogitsShardInput* shards,
    size_t n_shards,
    size_t batch_size,
    size_t total_vocab,
    LogitsReduction4* h_out
);

void reduce_logits_cuda_to_host(const float* d_logits, size_t n_vocab, size_t batch_size, LogitsReduction* h_out, void** d_buf, size_t* d_cap, int device_id = -1, void* cuda_stream = nullptr);
void reduce_logits_cuda_free(void* d_buf, int device_id = -1);
void reduce_logits_cuda(
    const float* d_logits,
    size_t n_vocab,
    size_t batch_size,
    LogitsReduction* d_out_reductions,
    void* cuda_stream
);
#endif

#if defined(GGML_USE_HIP) || defined(DIFFUSION_USE_HIP)
void reduce_logits_hip(
    const float* d_logits,
    size_t n_vocab,
    size_t batch_size,
    LogitsReduction* d_out_reductions,
    void* hip_stream
);
#endif

#if defined(GGML_USE_METAL) || defined(DIFFUSION_USE_METAL)
void reduce_logits_metal(
    const void* d_logits_buffer,
    size_t n_vocab,
    size_t batch_size,
    void* d_out_buffer,
    void* command_queue
);
#endif

#if defined(GGML_USE_VULKAN) || defined(DIFFUSION_USE_VULKAN)
void reduce_logits_vulkan(
    const void* d_logits_buf,
    size_t n_vocab,
    size_t batch_size,
    void* d_out_buf,
    void* vk_queue
);
#endif

} // namespace kernels
} // namespace diffusion

#pragma once

#include "common.cuh"
#include <cstdint>

struct block_q8_0_dl {
    half   d;
    int8_t qs[32];
};

static constexpr int GGML_CUDA_DELTALOG_MAX_BLOCKS = 8;

struct ggml_cuda_deltalog_pass_dev {
    int32_t n_blocks;
    int32_t block_len;
    int32_t max_tokens;
    int32_t pad0;
    int32_t block_starts[GGML_CUDA_DELTALOG_MAX_BLOCKS];
    int32_t out_chk_slot[GGML_CUDA_DELTALOG_MAX_BLOCKS];
};

struct ggml_cuda_deltalog_layer_desc {
    int32_t      device_id;
    void       * s_base;       // float* device ptr to cache_s_l[il]
    void       * r_base;       // float* device ptr to cache_r_l[il]
    const void * conv_w;       // device ptr to ssm_conv1d weight (unique per layer)
    int32_t      S_v;
    int32_t      H_v;
    int32_t      H_k;
    int32_t      d_conv_m1;
    int32_t      conv_dim;
    int32_t      is_kda;
    int32_t      ple_kern;     // 0 for GDN/KDA, > 0 for PLE conv1d (S_v == 0)
};

struct ggml_cuda_deltalog_layer_view {
    bool                                active;
    int32_t                             n_blocks;
    int32_t                             block_len;
    int32_t                             S_v;
    int32_t                             H_v;
    int32_t                             H_k;
    int32_t                             d_conv_m1;
    int32_t                             conv_dim;
    int32_t                             ple_kern;
    int32_t                             max_tokens;
    const ggml_cuda_deltalog_pass_dev * d_pass;
    block_q8_0_dl                     * d_log_k;
    float                             * d_delta_scratch;
    block_q8_0_dl                     * d_log_delta;
    half                              * d_log_g;
    half                              * d_s_pool;
    block_q8_0_dl                     * d_log_conv;
    uint8_t                           * d_log_valid;
};

// Host-side management functions (called via ggml-cuda proc address from llama.cpp)
bool ggml_cuda_deltalog_configure(
    const ggml_cuda_deltalog_layer_desc * layers,
    int32_t                               n_layers,
    int32_t                               max_tokens,
    int32_t                               n_checkpoints);

void ggml_cuda_deltalog_clear();

void ggml_cuda_deltalog_capture_prompt(void * const * streams_by_dev, int32_t n_devs);

void ggml_cuda_deltalog_prepare_blocks(
    const int32_t * block_starts,
    int32_t         n_blocks,
    int32_t         block_len,
    void * const  * streams_by_dev,
    int32_t         n_devs);

void ggml_cuda_deltalog_set_active(bool active);

void ggml_cuda_deltalog_invalidate_from(int32_t canvas_pos);

int32_t ggml_cuda_deltalog_max_tokens();

bool ggml_cuda_deltalog_advance_anchor(
    int32_t        advance_tokens,
    void * const * streams_by_dev,
    int32_t        n_devs);

// CUDA 13 graph-loop helpers: sync host LRU <-> device, append prepare/replay/gather kernels
// onto `cuda_stream` during capture, and invalidate device checkpoints after a token flip.
bool ggml_cuda_deltalog_sync_host_to_device(int32_t device_id, void * cuda_stream);
bool ggml_cuda_deltalog_sync_device_to_host(int32_t device_id, void * cuda_stream);
bool ggml_cuda_deltalog_emit_graph_step(
    int32_t         device_id,
    const int32_t * d_block_starts,
    int32_t         n_blocks,
    int32_t         block_len,
    void          * cuda_stream);
void ggml_cuda_deltalog_emit_graph_invalidate(
    int32_t         device_id,
    const int32_t * d_min_dirty_pos,
    void          * cuda_stream);

// Fast O(1) lookup used inside gated_delta_net.cu, ssm-conv.cu, and ggml-cuda.cu (PLE conv)
bool ggml_cuda_deltalog_lookup_by_s(int device_id, const void * s_ptr, ggml_cuda_deltalog_layer_view * out);
bool ggml_cuda_deltalog_lookup_by_conv_w(int device_id, const void * conv_w_ptr, ggml_cuda_deltalog_layer_view * out);
bool ggml_cuda_deltalog_lookup_by_ple_w(int device_id, const void * conv_w_ptr, ggml_cuda_deltalog_layer_view * out);

// Post-GDN delta Q8_0 quantization & post-ssm_conv / PLE raw token Q8_0 logging
void ggml_cuda_deltalog_quantize_delta(const ggml_cuda_deltalog_layer_view & view, cudaStream_t stream);
void ggml_cuda_deltalog_save_conv_input(
    const ggml_cuda_deltalog_layer_view & view,
    const float                         * conv_input_d,
    int64_t                               nb1_bytes,
    int64_t                               nb2_bytes,
    cudaStream_t                          stream);
void ggml_cuda_deltalog_save_ple_input(
    const ggml_cuda_deltalog_layer_view & view,
    const float                         * ple_im2col_d,
    int64_t                               nb1_bytes,
    int64_t                               nb2_bytes,
    int64_t                               nb3_bytes,
    cudaStream_t                          stream);

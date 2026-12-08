#pragma once

#include <cstdint>

namespace diffusion {
namespace kernels {

static constexpr uint32_t SPEC_GATHER_INLINE_MAX_LAYERS = 16;
static constexpr int32_t  SPEC_GATHER_INLINE_MAX_TOKENS = 64;

// Gathers [n_layers][src_row][n_embd_tgt] layer input activations on a single CUDA device
// directly into packed [n_tokens, n_layers * n_embd_tgt] F32 device memory on `stream`
// (or default stream 0 when nullptr), avoiding all D2H/H2D PCIe transfers.
// Note: d_layer_ptrs_scratch (>= n_layers pointers) and d_src_rows_scratch (>= n_tokens ints)
// are only required when n_layers > 16 or (h_src_rows != nullptr && n_tokens > 64).
bool spec_feature_gather_cuda(
    int32_t            dev_id,
    void*              stream,
    const float* const* h_layer_ptrs,
    const int32_t*     h_src_rows,
    uint32_t           n_layers,
    int32_t            n_tokens,
    int64_t            n_embd_tgt,
    float*             d_out,
    const float**      d_layer_ptrs_scratch,
    int32_t*           d_src_rows_scratch);

#if !defined(GGML_USE_CUDA) && !defined(DIFFUSION_USE_CUDA)
inline bool spec_feature_gather_cuda(
    int32_t,
    void*,
    const float* const*,
    const int32_t*,
    uint32_t,
    int32_t,
    int64_t,
    float*,
    const float**,
    int32_t*) {
    return false;
}
#endif

} // namespace kernels
} // namespace diffusion

#pragma once

#include <cstddef>
#include <cstdint>
#include "kernels/reduce_logits.h"

namespace diffusion {
namespace kernels {

// Compact 16-byte verification outcome copied D2H from GPU (or produced on CPU).
struct SpecVerifyResult {
    int32_t n_accepted       = 0;    // Number of draft tokens accepted in [0..n_draft]
    int32_t bonus_token      = 0;    // Exact target token at position n_accepted (committed with accepted prefix)
    float   bonus_prob       = 1.0f; // Probability / confidence of bonus_token (1.0f for greedy fast path)
    int32_t first_reject_pos = 0;    // Index of first mismatch (== n_accepted for linear verify)
};

static_assert(sizeof(SpecVerifyResult) == 16, "SpecVerifyResult must remain 16 bytes for minimal D2H copy");

// Linear greedy verification on CPU (all non-CUDA vendors and CPU fallback).
// logits: [n_draft + 1, n_vocab] row-major float logits.
// draft_tokens: [n_draft] proposed tokens (draft_tokens[i] verified against logits row i).
// out_row_argmax (optional): if non-null, receives argmax token for every row [0..n_draft].
SpecVerifyResult spec_verify_greedy_cpu(
    const float*   logits,
    size_t         n_vocab,
    const int32_t* draft_tokens,
    int32_t        n_draft,
    int32_t*       out_row_argmax = nullptr
);

// Row-wise greedy argmax on CPU (for tree verification on non-CUDA vendors).
void spec_argmax_rows_cpu(
    const float* logits,
    size_t       n_vocab,
    int32_t      n_rows,
    int32_t*     out_row_argmax
);

// Lossless stochastic speculative verification (rejection sampling min(1, p_tgt / p_dft)
// + residual sampling norm(max(0, p_tgt - p_dft)) at first rejection, or sampling from
// row n_draft if all accepted). Exact for temp > 0 on all vendors.
// draft_probs: [n_draft] draft probabilities q(d_i) at each draft step (clamped > 0).
// u_rand: [n_draft + 1] uniform random values in [0, 1); u_rand[0..n_draft-1] for accept test,
//         u_rand[n_draft] for residual/bonus categorical draw.
SpecVerifyResult spec_verify_stochastic_cpu(
    const float*   logits,
    size_t         n_vocab,
    const int32_t* draft_tokens,
    const float*   draft_probs,
    int32_t        n_draft,
    float          temperature,
    const float*   u_rand
);

// Walks a compact speculative tree given per-node target argmax tokens.
// node 0 is the root/anchor (parent_idx[0] == -1).
// Writes accepted node indices (starting with 0) into out_accepted_nodes and returns count (>= 1).
// Sets out_bonus_token = row_argmax[last_accepted_node].
int32_t spec_verify_walk_tree_greedy(
    const int32_t* tree_tokens,
    const int32_t* parent_idx,
    const int32_t* row_argmax,
    int32_t        n_nodes,
    int32_t*       out_accepted_nodes,
    int32_t*       out_bonus_token
);

#if defined(GGML_USE_CUDA) || defined(DIFFUSION_USE_CUDA)
struct SpecVerifyCudaWorkspace;
SpecVerifyCudaWorkspace* spec_verify_cuda_workspace_create();
void spec_verify_cuda_workspace_destroy(SpecVerifyCudaWorkspace* ws);

// Fused on-device greedy linear verification for single-GPU logits.
// Copies only 16 bytes (SpecVerifyResult) D2H. Uses CUDA 13 PDL on sm_90+.
SpecVerifyResult spec_verify_greedy_cuda(
    SpecVerifyCudaWorkspace* ws,
    const float*             d_logits,
    size_t                   n_vocab,
    const int32_t*           h_draft_tokens,
    int32_t                  n_draft,
    int                      device_id = -1,
    void*                    cuda_stream = nullptr
);

// Fused on-device greedy linear verification across multi-GPU vocab-sharded logits.
SpecVerifyResult spec_verify_greedy_cuda_shards(
    SpecVerifyCudaWorkspace* ws,
    const LogitsShardInput*  shards,
    size_t                   n_shards,
    const int32_t*           h_draft_tokens,
    int32_t                  n_draft
);

// Fused on-device lossless stochastic speculative verification (temp > 0) for single GPU.
// Uses online LogSumExp + Gumbel-Max residual sampling; copies only 16 bytes D2H.
SpecVerifyResult spec_verify_stochastic_cuda(
    SpecVerifyCudaWorkspace* ws,
    const float*             d_logits,
    size_t                   n_vocab,
    const int32_t*           h_draft_tokens,
    const float*             h_draft_probs,
    int32_t                  n_draft,
    float                    temperature,
    const float*             h_u_rand,
    uint32_t                 seed,
    int                      device_id = -1,
    void*                    cuda_stream = nullptr
);

// Fused on-device lossless stochastic speculative verification across multi-GPU shards.
SpecVerifyResult spec_verify_stochastic_cuda_shards(
    SpecVerifyCudaWorkspace* ws,
    const LogitsShardInput*  shards,
    size_t                   n_shards,
    const int32_t*           h_draft_tokens,
    const float*             h_draft_probs,
    int32_t                  n_draft,
    float                    temperature,
    const float*             h_u_rand,
    uint32_t                 seed
);

// On-device row-wise argmax for tree verification (copies n_rows * 4 bytes D2H).
void spec_argmax_rows_cuda(
    SpecVerifyCudaWorkspace* ws,
    const float*             d_logits,
    size_t                   n_vocab,
    int32_t                  n_rows,
    int32_t*                 h_out_argmax,
    int                      device_id = -1,
    void*                    cuda_stream = nullptr
);

// On-device row-wise argmax across multi-GPU vocab-sharded logits.
void spec_argmax_rows_cuda_shards(
    SpecVerifyCudaWorkspace* ws,
    const LogitsShardInput*  shards,
    size_t                   n_shards,
    int32_t                  n_rows,
    int32_t*                 h_out_argmax
);
#endif

} // namespace kernels
} // namespace diffusion

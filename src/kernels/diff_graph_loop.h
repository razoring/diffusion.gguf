#pragma once

#include "diffusion/engine.h"
#include "llama.h"
#include <cstdint>
#include <vector>

namespace diffusion {
namespace kernels {

struct GraphSlotData {
    int32_t  tok[4]        = {-1, -1, -1, -1};
    float    prob[4]       = {0.0f, 0.0f, 0.0f, 0.0f};
    float    entropy       = 1.0f;
    uint16_t stable_streak = 0;
    uint16_t visits        = 0;
};

struct GraphBlockData {
    int32_t  start_pos    = 0;
    int32_t  len          = 4;
    float    mean_entropy = 1.0f;
    float    mean_err     = 1.0f;
    float    fp_resid     = 1.0f;
    float    staleness    = 0.0f;
    uint32_t visits       = 0;
    uint32_t last_pass    = 0;
    uint8_t  has_eog      = 0;
};

struct CudaGraphLoopParams {
    int32_t  prompt_len        = 0;
    int32_t  n_predict         = 0;
    int32_t  block_size        = 4;
    int32_t  k_req             = 1;
    int32_t  L_padded          = 0;
    int32_t  M_total           = 0;
    int32_t  max_iters         = 0;
    int32_t  burst_limit       = 8;
    int32_t  fallback_tok      = 0;
    int32_t  seq_id            = 0;
    int32_t  deltalog_ok       = 0;
    int32_t  dl_max_tokens     = 0;
    int32_t  dl_base_pos       = 0;
    int32_t  min_mutable_block = 0;
    int32_t  canvas_eog_trim   = 1;
    int32_t  exit_on_frontier_expand = 0; // Exit burst early when M_active grows (for opt-in DFlash/MTP frontier seeding)

    float    boltzmann_beta    = 3.0f;
    float    boltzmann_floor   = 0.02f;
    float    eq_err_thresh     = 0.06f;
    float    eq_entropy_thresh = 0.15f;

    float    temp              = 0.0f;
    float    min_p             = 0.05f;
    uint32_t rng_seed          = 42;

    std::vector<int32_t> eog_tokens;
};

class Cuda13GraphLoopRunner {
public:
    Cuda13GraphLoopRunner();
    ~Cuda13GraphLoopRunner();

    Cuda13GraphLoopRunner(const Cuda13GraphLoopRunner&) = delete;
    Cuda13GraphLoopRunner& operator=(const Cuda13GraphLoopRunner&) = delete;

    // Build / rebuild conditional WHILE graph for single-GPU (Phase 4A) or Multi-GPU TP (Phase 4B).
    bool prepare(llama_context* raw_ctx, const llama_diffusion_graph_io& io, const CudaGraphLoopParams& params);
    bool prepare_any(llama_context* raw_ctx, int cond_graph_mode, const CudaGraphLoopParams& params, bool force_reinspect = false);

    // Run one device-resident burst of up to params.burst_limit passes without CPU roundtrips.
    // Syncs host canvas/blocks/KV/DeltaLog cleanly before returning.
    bool run_burst(
        llama_context* raw_ctx,
        const CudaGraphLoopParams& params,
        std::vector<GraphSlotData>& io_canvas,
        std::vector<GraphBlockData>& io_blocks,
        std::vector<uint8_t>& io_slot_agreed,
        std::vector<uint8_t>& io_slot_in_kv,
        int32_t& io_M_active,
        int32_t& io_total_passes,
        int32_t& io_total_block_evals,
        int32_t& io_cumulative_work,
        uint64_t& io_rng_state,
        bool& out_equilibrium,
        int32_t& out_confirmed_eog_blk,
        int32_t& out_pass_flips,
        double& out_burst_ms
    );

    void release();
    bool is_ready() const { return ready_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool ready_ = false;
};

} // namespace kernels
} // namespace diffusion

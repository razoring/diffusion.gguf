#pragma once

#include "diffusion/backend.h"
#include "diffusion/engine.h"
#include "llama/backend_llama.h"
#include "ngram-cache.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace diffusion {

class DiffusionSpeculator : public IDiffusionSpeculator {
public:
    DiffusionSpeculator(const SpeculativeConfig& cfg, const BackendConfig& target_cfg);
    ~DiffusionSpeculator() override;

    bool is_ready() const;
    const SpeculativeConfig& config() const { return cfg_; }

    void observe(const std::vector<int32_t>& tokens) override;
    int propose(
        const std::vector<int32_t>& prefix,
        int n_max,
        std::vector<int32_t>& out_tokens,
        std::vector<float>& out_probs
    ) override;

    void reset_sequence(int32_t seq_id = 0);

private:
    SpeculativeConfig cfg_;
    std::unique_ptr<BackendLlama> draft_backend_;
    std::vector<int32_t> draft_kv_tokens_;
    std::vector<int32_t> observed_tokens_;

    bool use_ngram_cache_ = false;
    common_ngram_cache nc_context_;
    common_ngram_cache nc_dynamic_;
    common_ngram_cache nc_static_;
    size_t nc_context_cursor_ = 0;
};

} // namespace diffusion

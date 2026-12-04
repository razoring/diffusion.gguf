#pragma once

#include "diffusion/engine.h"
#include "diffusion/events.h"
#include "llama/backend_llama.h"
#include "llama/chat_llama.h"
#include "llama/sampler_llama.h"
#include "llama/tokenizer_llama.h"
#include "mtmd/clip_vision.h"
#include "spec/diffusion_speculator.h"
#include <memory>
#include <string>
#include <vector>

namespace diffusion {

class Engine {
public:
    explicit Engine(const BackendConfig& config);
    ~Engine();

    GenResult generate(
        const std::string& prompt,
        const GenParams& params,
        const StepCallback& callback = nullptr
    );

    GenResult generate(
        const std::vector<int32_t>& prompt_tokens,
        const GenParams& params,
        int reuse_prefix_len = 0,
        const StepCallback& callback = nullptr
    );

    GenResult generate_multimodal(
        const std::string& prompt,
        const std::vector<MediaInput>& media,
        const GenParams& params,
        int reuse_prefix_len = 0,
        const StepCallback& callback = nullptr
    );

    bool has_vision() const { return vision_ && vision_->is_loaded(); }
    const ITokenizer& tokenizer() const { return *tokenizer_; }
    const IChatFormatter& chat_formatter() const { return *chat_formatter_; }
    IModelBackend& backend() { return *backend_; }

private:
    BackendConfig config_;
    std::unique_ptr<BackendLlama> backend_;
    std::unique_ptr<TokenizerLlama> tokenizer_;
    std::unique_ptr<ChatLlama> chat_formatter_;
    std::unique_ptr<mtmd::ClipVisionContext> vision_;
    std::unique_ptr<DiffusionSpeculator> speculator_;
};

} // namespace diffusion

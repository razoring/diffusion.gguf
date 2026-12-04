#pragma once

#include "diffusion/chat.h"
#include "llama/backend_llama.h"
#include "llama.h"
#include <memory>
#include <string>

struct common_chat_templates;

namespace diffusion {

class ChatLlama : public IChatFormatter {
public:
    ChatLlama(const llama_model* model, const std::string& custom_template = "");
    ChatLlama(const llama_model* model, const BackendConfig& config);
    ~ChatLlama() override;

    std::string apply(const std::vector<ChatMsg>& msgs, bool add_generation_prompt) const override {
        return apply(msgs, {}, add_generation_prompt);
    }
    std::string apply(const std::vector<ChatMsg>& msgs, const std::vector<ToolDef>& tools, bool add_generation_prompt) const override {
        return apply(msgs, tools, add_generation_prompt, default_opts_);
    }
    std::string apply(const std::vector<ChatMsg>& msgs, const std::vector<ToolDef>& tools, bool add_generation_prompt, const ChatApplyOptions& opts) const override;

    const ChatApplyOptions& default_options() const { return default_opts_; }

private:
    struct common_chat_templates* templates_ = nullptr;
    ChatApplyOptions default_opts_;
};

} // namespace diffusion

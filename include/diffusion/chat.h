#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace diffusion {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct ToolDef {
    std::string name;
    std::string description;
    std::string parameters;
};

struct ChatMsg {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::string tool_name;
    std::vector<ToolCall> tool_calls;
};

struct ChatApplyOptions {
    bool use_jinja = true;
    int32_t enable_reasoning = -1; // -1 = auto, 0 = off, 1 = on
    std::string reasoning_format = "auto";
    bool reasoning_preserve_set = false;
    bool reasoning_preserve = false;
    std::map<std::string, std::string> chat_template_kwargs;
};

class IChatFormatter {
public:
    virtual ~IChatFormatter() = default;

    virtual std::string apply(const std::vector<ChatMsg>& msgs,
                              bool add_generation_prompt = true) const {
        return apply(msgs, {}, add_generation_prompt);
    }

    virtual std::string apply(const std::vector<ChatMsg>& msgs,
                              const std::vector<ToolDef>& tools,
                              bool add_generation_prompt = true) const = 0;

    virtual std::string apply(const std::vector<ChatMsg>& msgs,
                              const std::vector<ToolDef>& tools,
                              bool add_generation_prompt,
                              const ChatApplyOptions& opts) const {
        (void)opts;
        return apply(msgs, tools, add_generation_prompt);
    }
};

} // namespace diffusion

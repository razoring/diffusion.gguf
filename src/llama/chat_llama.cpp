#include "chat_llama.h"
#include "chat.h"
#include <nlohmann/json.hpp>
#include <iostream>

namespace diffusion {

namespace {

static common_reasoning_format parse_reasoning_fmt(const std::string& fmt) {
    if (fmt == "none")            return COMMON_REASONING_FORMAT_NONE;
    if (fmt == "deepseek")        return COMMON_REASONING_FORMAT_DEEPSEEK;
    if (fmt == "deepseek-legacy") return COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY;
    return COMMON_REASONING_FORMAT_AUTO;
}

static std::string ensure_json_value(const std::string& val) {
    if (nlohmann::json::accept(val)) {
        return val;
    }
    return nlohmann::json(val).dump();
}

} // namespace

ChatLlama::ChatLlama(const llama_model* model, const std::string& custom_template) {
    try {
        const char* tmpl = custom_template.empty() ? nullptr : custom_template.c_str();
        auto ptr = common_chat_templates_init(model, tmpl ? tmpl : "");
        templates_ = ptr.release();
    } catch (...) {
        templates_ = nullptr;
    }
}

ChatLlama::ChatLlama(const llama_model* model, const BackendConfig& config)
    : ChatLlama(model, config.custom_chat_template) {
    default_opts_.use_jinja = config.use_jinja;
    default_opts_.enable_reasoning = config.enable_reasoning;
    default_opts_.reasoning_format = config.reasoning_format;
    default_opts_.reasoning_preserve_set = config.reasoning_preserve_set;
    default_opts_.reasoning_preserve = config.reasoning_preserve;
    default_opts_.chat_template_kwargs = config.chat_template_kwargs;
}

ChatLlama::~ChatLlama() {
    if (templates_) {
        common_chat_templates_free(templates_);
        templates_ = nullptr;
    }
}

std::string ChatLlama::apply(
    const std::vector<ChatMsg>& msgs,
    const std::vector<ToolDef>& tools,
    bool add_generation_prompt,
    const ChatApplyOptions& opts
) const {
    if (!templates_) {
        std::string res;
        for (const auto& m : msgs) {
            res += m.role + ": " + m.content + "\n";
        }
        if (add_generation_prompt) res += "assistant: ";
        return res;
    }

    try {
        common_chat_templates_inputs inputs;
        inputs.add_generation_prompt = add_generation_prompt;
        inputs.use_jinja = opts.use_jinja;
        inputs.reasoning_format = parse_reasoning_fmt(opts.reasoning_format);

        // Merge configured defaults and per-request template kwargs
        for (const auto& kv : default_opts_.chat_template_kwargs) {
            inputs.chat_template_kwargs[kv.first] = ensure_json_value(kv.second);
        }
        for (const auto& kv : opts.chat_template_kwargs) {
            inputs.chat_template_kwargs[kv.first] = ensure_json_value(kv.second);
        }
        if (opts.enable_reasoning == 1) {
            inputs.enable_thinking = true;
            inputs.chat_template_kwargs["enable_thinking"] = "true";
        } else if (opts.enable_reasoning == 0) {
            inputs.enable_thinking = false;
            inputs.chat_template_kwargs["enable_thinking"] = "false";
        }
        if (opts.reasoning_preserve_set) {
            const char* pval = opts.reasoning_preserve ? "true" : "false";
            inputs.chat_template_kwargs["preserve_reasoning"] = pval;
            inputs.chat_template_kwargs["preserve_thinking"] = pval;
        }

        for (const auto& t : tools) {
            common_chat_tool ct;
            ct.name = t.name;
            ct.description = t.description;
            ct.parameters = t.parameters.empty() ? "{}" : t.parameters;
            inputs.tools.push_back(std::move(ct));
        }

        for (const auto& m : msgs) {
            common_chat_msg msg;
            msg.role = m.role;
            msg.content = m.content;
            msg.reasoning_content = m.reasoning_content;
            msg.tool_call_id = m.tool_call_id;
            msg.tool_name = m.tool_name;
            for (const auto& tc : m.tool_calls) {
                common_chat_tool_call ctc;
                ctc.id = tc.id;
                ctc.name = tc.name;
                ctc.arguments = tc.arguments.empty() ? "{}" : tc.arguments;
                msg.tool_calls.push_back(std::move(ctc));
            }
            inputs.messages.push_back(std::move(msg));
        }

        try {
            common_chat_params params = common_chat_templates_apply(templates_, inputs);
            return params.prompt;
        } catch (const std::exception& e) {
            if (inputs.use_jinja) {
                std::cerr << "Warning: jinja chat template apply failed: " << e.what() << ", retrying legacy template\n";
                inputs.use_jinja = false;
                common_chat_params params = common_chat_templates_apply(templates_, inputs);
                return params.prompt;
            }
            throw;
        }
    } catch (const std::exception& e) {
        std::cerr << "Warning: chat template apply failed: " << e.what() << ", using fallback formatting\n";
        std::string res;
        for (const auto& m : msgs) {
            res += "<start_of_turn>" + m.role + "\n" + m.content + "<end_of_turn>\n";
        }
        if (add_generation_prompt) res += "<start_of_turn>assistant\n";
        return res;
    } catch (...) {
        std::cerr << "Warning: unknown error in chat template apply, using fallback formatting\n";
        std::string res;
        for (const auto& m : msgs) {
            res += m.role + ": " + m.content + "\n";
        }
        if (add_generation_prompt) res += "assistant: ";
        return res;
    }
}

} // namespace diffusion

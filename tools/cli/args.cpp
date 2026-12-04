#include "args.h"
#include "common/diffusion_flags.h"
#include "os/system_tuner.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace diffusion {

void print_cli_help() {
    print_diffusion_help(DiffusionTarget::CLI);
}

CliArgs parse_cli_args(int argc, char** argv) {
    CliArgs args;
    CliOptions cli_opts;
    os::ExplicitFlags flags;
    std::string err;

    if (!parse_diffusion_args(
            argc, argv, DiffusionTarget::CLI,
            args.backend, args.params, flags, &cli_opts, nullptr, err)) {
        throw std::runtime_error(err);
    }

    args.speculative = args.params.speculative;
    args.prompt = std::move(cli_opts.prompt);
    args.prompt_file = std::move(cli_opts.prompt_file);
    args.tokens_out_file = std::move(cli_opts.tokens_out_file);
    args.media_paths = std::move(cli_opts.media_paths);
    args.params.media_paths = args.media_paths;
    args.render_mode = static_cast<RenderMode>(cli_opts.render_mode);
    args.conversation = cli_opts.conversation;
    args.single_turn = cli_opts.single_turn;
    args.system_prompt = std::move(cli_opts.system_prompt);
    args.custom_chat_template = std::move(cli_opts.custom_chat_template);
    if (!args.custom_chat_template.empty() && args.backend.custom_chat_template.empty()) {
        args.backend.custom_chat_template = args.custom_chat_template;
    }
    args.show_stats = cli_opts.show_stats;
    args.show_version = cli_opts.show_version;
    args.show_help = cli_opts.show_help;
    args.no_color = cli_opts.no_color;
    args.render_fps = cli_opts.render_fps;
    args.numa_mode = std::move(cli_opts.numa_mode);

    if (args.show_help || args.show_version) {
        return args;
    }

    if (!args.prompt_file.empty()) {
        std::ifstream f(args.prompt_file);
        if (!f) {
            throw std::runtime_error("Error: could not open prompt file: " + args.prompt_file);
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        args.prompt = ss.str();
    }

    if (!args.backend.model_path.empty()) {
        os::auto_tune_system(args.backend, args.params, flags, true);
        args.speculative = args.params.speculative;
    }

    return args;
}

} // namespace diffusion

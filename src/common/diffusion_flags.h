#pragma once

#include "diffusion/engine.h"
#include "llama/backend_llama.h"
#include "os/system_tuner.h"
#include <string>
#include <vector>

namespace diffusion {

enum class DiffusionTarget {
    CLI = 0,
    SERVER = 1
};

struct CliOptions {
    std::string prompt;
    std::string prompt_file;
    std::string tokens_out_file;
    std::vector<std::string> media_paths;
    int render_mode = 0; // 0=auto, 1=live, 2=progress, 3=final
    bool conversation = false;
    bool single_turn = false;
    std::string system_prompt;
    std::string custom_chat_template;
    bool show_stats = false;
    bool show_version = false;
    bool show_help = false;
    bool no_color = false;
    int render_fps = 30;
    std::string numa_mode;
};

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 4096;
    std::string api_key;
    int n_parallel = 1;
    std::string numa_mode;
    bool show_help = false;
    bool show_version = false;
};

// Compatibility loader helpers (--load-mode / --lazy-mode)
void apply_load_mode(const std::string& mode, BackendConfig& backend, os::ExplicitFlags& flags);
void apply_lazy_mode(bool lazy, BackendConfig& backend, os::ExplicitFlags& flags);

// Unified flag parser across diffusion-cli and diffusion-server backed by llama-common arg definitions.
bool parse_diffusion_args(
    int argc,
    char** argv,
    DiffusionTarget target,
    BackendConfig& out_backend,
    GenParams& out_params,
    os::ExplicitFlags& out_flags,
    CliOptions* out_cli,
    ServerOptions* out_server,
    std::string& out_error
);

void print_diffusion_help(DiffusionTarget target);

} // namespace diffusion

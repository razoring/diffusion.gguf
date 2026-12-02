#include "render_live.h"
#include "utf8.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <unordered_set>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <io.h>
#define is_terminal(fd) (_isatty(fd) != 0)
#else
#include <unistd.h>
#include <sys/ioctl.h>
#define is_terminal(fd) (isatty(fd) != 0)
#endif

namespace diffusion {

RenderLive::RenderLive(const CliArgs& args, const ITokenizer& tokenizer)
    : args_(args), tokenizer_(tokenizer) {
#ifdef _WIN32
    is_tty_ = is_terminal(_fileno(stdout));
    if (is_tty_) {
        HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
        if (hOut != INVALID_HANDLE_VALUE) {
            DWORD dwMode = 0;
            if (GetConsoleMode(hOut, &dwMode)) {
                dwMode |= ENABLE_VIRTUAL_TERMINAL_PROCESSING;
                SetConsoleMode(hOut, dwMode);
            }
        }
    }
#else
    is_tty_ = is_terminal(fileno(stdout));
#endif

    color_enabled_ = is_tty_ && !args_.no_color && (std::getenv("NO_COLOR") == nullptr);
    last_render_time_ = std::chrono::steady_clock::now();
}

RenderLive::~RenderLive() {
    clear_tail();
}

void RenderLive::get_terminal_size(int& cols, int& rows) {
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi)) {
        cols = csbi.srWindow.Right - csbi.srWindow.Left + 1;
        rows = csbi.srWindow.Bottom - csbi.srWindow.Top + 1;
        if (cols > 0 && rows > 0) return;
    }
#else
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        cols = ws.ws_col;
        rows = ws.ws_row;
        return;
    }
#endif
    cols = 80;
    rows = 24;
}

void RenderLive::clear_tail() {
    if (last_lines_down_ > 0) {
        std::cout << "\x1b[" << last_lines_down_ << "A"
                  << "\x1b[" << (last_start_col_ + 1) << "G"
                  << "\x1b[J";
        last_lines_down_ = 0;
    }
}

bool RenderLive::on_step(const StepEvent& ev) {
    if (ev.done) {
        if (is_tty_) {
            clear_tail();
        }
        const auto& final_toks = !ev.committed_new.empty() ? ev.committed_new : ev.canvas;
        for (int32_t tok : final_toks) {
            if (tok >= 0 && !tokenizer_.is_eog(tok)) {
                std::cout << tokenizer_.piece(tok);
            }
        }
        std::cout << "\n";
        std::cout.flush();
        return true;
    }

    if (!is_tty_) {
        // Non-TTY / benchmark pipe: wait for final equilibrium output (zero ANSI clutter)
        return true;
    }

    // Throttle live ANSI whole-canvas redraw to render_fps (default 30 Hz) so terminal I/O never stalls GPU
    const int fps = std::max(1, args_.render_fps);
    const auto now = std::chrono::steady_clock::now();
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_render_time_).count();
    if (elapsed_ms < (1000 / fps) && ev.step > 1) {
        return true;
    }
    last_render_time_ = now;

    int cols = 80, rows = 24;
    get_terminal_size(cols, rows);
    clear_tail();
    render_canvas_and_status(ev, cols, rows);
    return true;
}

void RenderLive::render_canvas_and_status(const StepEvent& ev, int cols, int rows) {
    if (ev.canvas.empty()) return;

    std::unordered_set<int> diff_set;
    for (const auto& d : ev.diffs) {
        diff_set.insert(d.pos);
    }

    const int max_tail_lines = std::max(2, rows - 3);
    const int wrap_cols = std::max(20, cols);

    // Build wrapped display lines so we can show the trailing viewport window (always showing newest text)
    std::vector<std::string> lines(1);
    int col = last_start_col_;

    for (size_t i = 0; i < ev.canvas.size(); ++i) {
        int32_t tok = ev.canvas[i];
        if (tok < 0) continue;
        if (tokenizer_.is_eog(tok)) break;
        std::string piece = tokenizer_.piece(tok);
        if (piece.empty()) continue;

        const bool is_diff = diff_set.count(static_cast<int>(i)) > 0;
        if (color_enabled_) {
            lines.back() += is_diff ? "\x1b[1;36m" : "\x1b[2m";
        }

        for (size_t j = 0; j < piece.size(); ++j) {
            const unsigned char ch = static_cast<unsigned char>(piece[j]);
            if (ch == '\r') continue;
            if (ch == '\n') {
                if (color_enabled_) lines.back() += "\x1b[0m";
                lines.emplace_back();
                if (color_enabled_) lines.back() += (is_diff ? "\x1b[1;36m" : "\x1b[2m");
                col = 0;
                continue;
            }
            lines.back().push_back(static_cast<char>(ch));
            // Count only UTF-8 lead bytes toward terminal column width
            if ((ch & 0xC0) != 0x80) {
                col++;
                if (col >= wrap_cols) {
                    if (color_enabled_) lines.back() += "\x1b[0m";
                    lines.emplace_back();
                    if (color_enabled_) lines.back() += (is_diff ? "\x1b[1;36m" : "\x1b[2m");
                    col = 0;
                }
            }
        }

        if (color_enabled_) {
            lines.back() += "\x1b[0m";
        }
    }

    const int start_line = (static_cast<int>(lines.size()) > max_tail_lines)
        ? (static_cast<int>(lines.size()) - max_tail_lines)
        : 0;
    int line_count = 0;

    std::cout << "\x1b[?25l"; // Hide cursor during redraw to eliminate flicker/jumps
    if (start_line > 0) {
        std::cout << (color_enabled_ ? "\x1b[2m… (scrolling)\x1b[0m\n" : "... (scrolling)\n");
        line_count++;
    }
    for (int l = start_line; l < static_cast<int>(lines.size()); ++l) {
        std::cout << lines[l] << "\n";
        line_count++;
    }

    if (color_enabled_) {
        std::cout << "\x1b[90m"; // Dim gray
    }

    const int n_predict = args_.params.n_predict > 0 ? args_.params.n_predict : 128;
    const int shown_len = ev.active_len > 0 ? ev.active_len : static_cast<int>(ev.canvas.size());

    std::cout << "pass " << ev.step
              << " · canvas " << shown_len << "/" << n_predict
              << " · F=" << std::fixed << std::setprecision(3) << ev.mean_free_energy
              << " · " << std::fixed << std::setprecision(2) << ev.tok_per_iter << " tok/it"
              << " · " << std::fixed << std::setprecision(1) << ev.tok_per_s << " tok/s";

    if (color_enabled_) {
        std::cout << "\x1b[0m";
    }
    std::cout << "\x1b[?25h"; // Restore cursor
    std::cout.flush();
    last_lines_down_ = line_count;
}

void RenderLive::finish(const GenResult& result) {
    clear_tail();
    std::cout.flush();

    if (!args_.tokens_out_file.empty()) {
        std::ofstream f(args_.tokens_out_file);
        if (f) {
            for (size_t i = 0; i < result.tokens.size(); ++i) {
                if (i > 0) f << ",";
                f << result.tokens[i];
            }
            f << "\n";
        }
    }

    std::cerr << "{\n"
              << "  \"tokens\": " << result.tokens.size() << ",\n"
              << "  \"iterations\": " << result.iterations << ",\n"
              << "  \"tokens_per_iteration\": " << result.tok_per_iter << ",\n"
              << "  \"tokens_per_second\": " << result.tok_per_s << ",\n"
              << "  \"total_time_ms\": " << result.total_time_ms << "\n"
              << "}\n";
}

} // namespace diffusion

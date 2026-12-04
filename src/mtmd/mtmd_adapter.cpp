#include "mtmd/mtmd_adapter.h"

#include <stdexcept>

namespace diffusion {
namespace mtmd {

namespace {

static bool find_next_marker(const std::string& text, size_t from, size_t& out_pos, size_t& out_len) {
    static const char* kMarkers[] = {
        "<__media__>",
        "<|image_pad|>",
        "<start_of_image>",
        "<image>",
    };
    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    for (const char* m : kMarkers) {
        size_t pos = text.find(m, from);
        if (pos != std::string::npos && pos < best_pos) {
            best_pos = pos;
            best_len = std::char_traits<char>::length(m);
        }
    }
    if (best_pos == std::string::npos) return false;
    out_pos = best_pos;
    out_len = best_len;
    return true;
}

} // namespace

std::vector<PromptChunk> tokenize_and_encode_multimodal(
    const std::string& prompt,
    const std::vector<MediaInput>& media,
    const ClipVisionContext& vision,
    const ITokenizer& tokenizer,
    int32_t n_embd_inp
) {
    if (!vision.is_loaded()) {
        throw std::runtime_error("Multimodal image supplied, but --mmproj projector is not loaded.");
    }

    std::string expanded = prompt;
    size_t test_pos = 0, test_len = 0;
    if (!media.empty() && !find_next_marker(expanded, 0, test_pos, test_len)) {
        std::string prefix;
        for (size_t i = 0; i < media.size(); ++i) {
            prefix += default_media_marker();
            prefix += "\n";
        }
        expanded = prefix + expanded;
    }

    std::vector<PromptChunk> chunks;
    size_t cursor = 0;
    size_t media_idx = 0;
    bool first_text = true;

    while (cursor < expanded.size()) {
        size_t m_pos = 0, m_len = 0;
        if (!find_next_marker(expanded, cursor, m_pos, m_len)) {
            std::string tail = expanded.substr(cursor);
            if (!tail.empty()) {
                PromptChunk tc;
                tc.is_image = false;
                tc.tokens = tokenizer.tokenize(tail, first_text, true);
                if (!tc.tokens.empty()) chunks.push_back(std::move(tc));
                first_text = false;
            }
            break;
        }

        if (m_pos > cursor) {
            std::string seg = expanded.substr(cursor, m_pos - cursor);
            PromptChunk tc;
            tc.is_image = false;
            tc.tokens = tokenizer.tokenize(seg, first_text, true);
            if (!tc.tokens.empty()) chunks.push_back(std::move(tc));
            first_text = false;
        }

        if (media_idx < media.size()) {
            RgbImage img;
            const auto& mi = media[media_idx++];
            bool ok = !mi.raw_bytes.empty()
                ? ClipVisionContext::load_image_from_memory(mi.raw_bytes.data(), mi.raw_bytes.size(), img)
                : ClipVisionContext::load_image_from_uri(mi.path, img);
            if (!ok) {
                throw std::runtime_error("Failed to decode image input: " + (mi.path.empty() ? "<memory>" : mi.path));
            }
            PromptChunk ic;
            ic.is_image = true;
            if (!vision.encode(img, n_embd_inp, ic.image)) {
                throw std::runtime_error("Failed to encode image with mmproj vision projector.");
            }
            chunks.push_back(std::move(ic));
        }

        cursor = m_pos + m_len;
    }

    while (media_idx < media.size()) {
        RgbImage img;
        const auto& mi = media[media_idx++];
        bool ok = !mi.raw_bytes.empty()
            ? ClipVisionContext::load_image_from_memory(mi.raw_bytes.data(), mi.raw_bytes.size(), img)
            : ClipVisionContext::load_image_from_uri(mi.path, img);
        if (!ok) {
            throw std::runtime_error("Failed to decode trailing image input.");
        }
        PromptChunk ic;
        ic.is_image = true;
        if (!vision.encode(img, n_embd_inp, ic.image)) {
            throw std::runtime_error("Failed to encode trailing image with mmproj vision projector.");
        }
        chunks.push_back(std::move(ic));
    }

    return chunks;
}

int prefill_multimodal_chunks(
    IModelBackend& backend,
    const std::vector<PromptChunk>& chunks,
    int32_t seq_id,
    bool use_mrope
) {
    int pos = 0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto& c = chunks[ci];
        const bool is_last = (ci + 1 == chunks.size());
        if (!c.is_image) {
            if (c.tokens.empty()) continue;
            backend.eval(c.tokens.data(), static_cast<int>(c.tokens.size()), pos, false, seq_id);
            pos += static_cast<int>(c.tokens.size());
        } else {
            const int n_tok = c.image.n_tokens;
            if (n_tok <= 0) continue;
            if (use_mrope && c.image.grid_x > 0 && c.image.grid_y > 0) {
                std::vector<int32_t> mpos(static_cast<size_t>(n_tok) * 4, 0);
                // Planar MRoPE layout expected by llama_ubatch: [t_0..t_n, y_0..y_n, x_0..x_n, e_0..e_n]
                for (int k = 0; k < n_tok; ++k) {
                    const int gx = k % c.image.grid_x;
                    const int gy = k / c.image.grid_x;
                    mpos[0 * n_tok + k] = pos;
                    mpos[1 * n_tok + k] = pos + gy;
                    mpos[2 * n_tok + k] = pos + gx;
                    mpos[3 * n_tok + k] = 0;
                }
                backend.eval_embd(
                    c.image.embd.data(), n_tok, c.image.embd_dim, pos,
                    c.image.use_non_causal_attn, seq_id, mpos.data(), is_last
                );
                pos += std::max(c.image.grid_x, c.image.grid_y);
            } else {
                backend.eval_embd(
                    c.image.embd.data(), n_tok, c.image.embd_dim, pos,
                    c.image.use_non_causal_attn, seq_id, nullptr, is_last
                );
                pos += n_tok;
            }
        }
    }
    return pos;
}

} // namespace mtmd
} // namespace diffusion

#pragma once

#include "diffusion/backend.h"
#include "diffusion/engine.h"
#include "diffusion/tokenizer.h"
#include "mtmd/clip_vision.h"

#include <cstdint>
#include <string>
#include <vector>

namespace diffusion {
namespace mtmd {

struct PromptChunk {
    bool is_image = false;
    std::vector<int32_t> tokens;
    VisionEncodedImage image;
};

// Splits formatted prompt around media markers (<__media__>, <image>, <|image_pad|>, <start_of_image>)
// and interleaves tokenized text with encoded vision embeddings.
std::vector<PromptChunk> tokenize_and_encode_multimodal(
    const std::string& prompt,
    const std::vector<MediaInput>& media,
    const ClipVisionContext& vision,
    const ITokenizer& tokenizer,
    int32_t n_embd_inp
);

// Prefill interleaved text + image chunks into backend KV cache and return final prompt position.
// Outputs last chunk's text tokens in out_tail_tokens for SchedulerDiffusion reuse if non-empty.
int prefill_multimodal_chunks(
    IModelBackend& backend,
    const std::vector<PromptChunk>& chunks,
    int32_t seq_id,
    bool use_mrope = false
);

// Canonical default media marker string
inline const char* default_media_marker() { return "<__media__>"; }

} // namespace mtmd
} // namespace diffusion

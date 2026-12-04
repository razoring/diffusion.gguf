#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;
struct gguf_context;

namespace diffusion {
namespace mtmd {

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data; // RGB interleaved (size == width * height * 3)
};

struct VisionEncodedImage {
    std::vector<float> embd; // [n_tokens * embd_dim]
    int n_tokens = 0;
    int embd_dim = 0;
    int grid_x = 0;
    int grid_y = 0;
    bool use_non_causal_attn = false;
};

struct ClipVisionHparams {
    std::string projector_type = "mlp";
    int32_t image_size = 224;
    int32_t patch_size = 14;
    int32_t spatial_merge_size = 1;
    int32_t hidden_size = 0;
    int32_t n_layers = 0;
    int32_t n_heads = 0;
    int32_t ffn_dim = 0;
    int32_t projection_dim = 0;
    float   ln_eps = 1e-6f;
    bool    has_llava_proj = false;
    bool    has_qwen_merger = false;
    bool    has_gemma3_proj = false;
    bool    use_gelu = true;
    float   image_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float   image_std[3]  = {0.26862954f, 0.26130258f, 0.27577711f};
};

class ClipVisionContext {
public:
    ClipVisionContext();
    ~ClipVisionContext();

    ClipVisionContext(const ClipVisionContext&) = delete;
    ClipVisionContext& operator=(const ClipVisionContext&) = delete;

    // Load an mmproj GGUF file onto GPU (if offload_gpu && CUDA available) or CPU.
    bool load(const std::string& mmproj_path, bool offload_gpu, int32_t main_gpu = 0, int32_t n_threads = 4);
    void unload();

    bool is_loaded() const;
    bool is_gpu_offloaded() const;
    const ClipVisionHparams& hparams() const { return hparams_; }

    // Image loading utilities (local path, file://, or data:image/...;base64,...)
    static bool load_image_from_file(const std::string& path, RgbImage& out_img);
    static bool load_image_from_memory(const uint8_t* bytes, size_t len, RgbImage& out_img);
    static bool load_image_from_uri(const std::string& uri_or_path, RgbImage& out_img);

    // Encode decoded RGB image into LLM input embeddings [n_tokens, target_embd_dim].
    bool encode(const RgbImage& img, int32_t target_embd_dim, VisionEncodedImage& out_enc) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    ClipVisionHparams hparams_;
};

} // namespace mtmd
} // namespace diffusion

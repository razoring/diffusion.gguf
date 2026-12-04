#include "mtmd/clip_vision.h"
#include "base64.hpp"
#include "ggml.h"
#include "gguf.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <vector>

using namespace diffusion::mtmd;

// Construct minimal valid 24-bit uncompressed 8x8 BMP image in memory
static std::vector<uint8_t> make_test_bmp(int w, int h) {
    const int row_stride = ((w * 3 + 3) / 4) * 4;
    const int pix_bytes = row_stride * h;
    const int file_size = 54 + pix_bytes;
    std::vector<uint8_t> bmp(static_cast<size_t>(file_size), 0);

    bmp[0] = 'B'; bmp[1] = 'M';
    bmp[2] = file_size & 0xFF;
    bmp[3] = (file_size >> 8) & 0xFF;
    bmp[4] = (file_size >> 16) & 0xFF;
    bmp[5] = (file_size >> 24) & 0xFF;
    bmp[10] = 54; // pixel data offset

    bmp[14] = 40; // DIB header size
    bmp[18] = w & 0xFF; bmp[19] = (w >> 8) & 0xFF;
    bmp[22] = h & 0xFF; bmp[23] = (h >> 8) & 0xFF;
    bmp[26] = 1;  // planes
    bmp[28] = 24; // bits per pixel

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t idx = 54 + static_cast<size_t>(y) * row_stride + static_cast<size_t>(x) * 3;
            bmp[idx + 0] = static_cast<uint8_t>((x * 31 + 20) & 0xFF); // B
            bmp[idx + 1] = static_cast<uint8_t>((y * 29 + 60) & 0xFF); // G
            bmp[idx + 2] = static_cast<uint8_t>(((x + y) * 19 + 40) & 0xFF); // R
        }
    }
    return bmp;
}

static bool write_synthetic_mmproj_gguf(const std::string& path) {
    constexpr int img_sz = 8;
    constexpr int patch = 4;
    constexpr int hidden = 8;
    constexpr int llm_dim = 16;
    constexpr int ffn = 16;

    ggml_init_params gp = { 8ULL * 1024 * 1024, nullptr, false };
    ggml_context* ctx = ggml_init(gp);
    if (!ctx) return false;

    gguf_context* g = gguf_init_empty();
    gguf_set_val_str(g, "clip.projector_type", "mlp");
    gguf_set_val_u32(g, "clip.vision.image_size", img_sz);
    gguf_set_val_u32(g, "clip.vision.patch_size", patch);
    gguf_set_val_u32(g, "clip.vision.embedding_length", hidden);
    gguf_set_val_u32(g, "clip.vision.block_count", 1);
    gguf_set_val_u32(g, "clip.vision.attention.head_count", 2);
    gguf_set_val_u32(g, "clip.vision.feed_forward_length", ffn);
    gguf_set_val_u32(g, "clip.vision.projection_dim", llm_dim);
    gguf_set_val_f32(g, "clip.vision.attention.layer_norm_epsilon", 1e-6f);

    auto make_f32 = [&](const char* name, std::initializer_list<int64_t> ne, float init_val) {
        std::vector<int64_t> dims(ne);
        ggml_tensor* t = nullptr;
        if (dims.size() == 1) t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dims[0]);
        else if (dims.size() == 2) t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dims[0], dims[1]);
        else t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dims[0], dims[1], dims[2], dims[3]);
        ggml_set_name(t, name);
        float* ptr = reinterpret_cast<float*>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            ptr[i] = init_val * ((i % 2 == 0) ? 1.0f : 0.5f);
        }
        gguf_add_tensor(g, t);
    };

    make_f32("v.patch_embd.weight", {patch, patch, 3, hidden}, 0.05f);
    make_f32("v.patch_embd.bias", {hidden}, 0.01f);
    make_f32("v.blk.0.ln1.weight", {hidden}, 1.0f);
    make_f32("v.blk.0.ln1.bias", {hidden}, 0.0f);
    make_f32("v.blk.0.attn_q.weight", {hidden, hidden}, 0.08f);
    make_f32("v.blk.0.attn_k.weight", {hidden, hidden}, 0.08f);
    make_f32("v.blk.0.attn_v.weight", {hidden, hidden}, 0.08f);
    make_f32("v.blk.0.attn_out.weight", {hidden, hidden}, 0.08f);
    make_f32("v.blk.0.ln2.weight", {hidden}, 1.0f);
    make_f32("v.blk.0.ln2.bias", {hidden}, 0.0f);
    make_f32("v.blk.0.ffn_up.weight", {hidden, ffn}, 0.05f);
    make_f32("v.blk.0.ffn_down.weight", {ffn, hidden}, 0.05f);
    make_f32("v.post_ln.weight", {hidden}, 1.0f);
    make_f32("v.post_ln.bias", {hidden}, 0.0f);
    make_f32("mm.0.weight", {hidden, llm_dim}, 0.1f);
    make_f32("mm.2.weight", {llm_dim, llm_dim}, 0.1f);

    bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

int main() {
    auto tmp_dir = std::filesystem::temp_directory_path();
    std::string mmproj_path = (tmp_dir / "test_synthetic_mmproj.gguf").string();
    assert(write_synthetic_mmproj_gguf(mmproj_path));

    // Decode data URI base64 BMP
    auto bmp = make_test_bmp(8, 8);
    std::string raw_s(reinterpret_cast<const char*>(bmp.data()), bmp.size());
    std::string data_uri = "data:image/bmp;base64," + base64::encode(raw_s);

    RgbImage img;
    assert(ClipVisionContext::load_image_from_uri(data_uri, img));
    assert(img.width == 8 && img.height == 8);
    assert(img.data.size() == 8 * 8 * 3);

    // Test CPU-only load (--no-mmproj-offload) & forward pass
    {
        ClipVisionContext vctx;
        assert(vctx.load(mmproj_path, /*offload_gpu=*/false, 0, 2));
        assert(vctx.is_loaded());
        assert(!vctx.is_gpu_offloaded());

        VisionEncodedImage enc;
        assert(vctx.encode(img, 16, enc));
        assert(enc.n_tokens == 4); // (8/4)*(8/4) = 4 patches
        assert(enc.embd_dim == 16);
        assert(enc.embd.size() == 4 * 16);
        float abs_sum = 0.0f;
        for (float v : enc.embd) {
            assert(std::isfinite(v));
            abs_sum += std::abs(v);
        }
        assert(abs_sum > 0.0f);
    }

    std::filesystem::remove(mmproj_path);
    std::cout << "test_mtmd_clip PASSED\n";
    return 0;
}

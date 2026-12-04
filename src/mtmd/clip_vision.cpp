#include "mtmd/clip_vision.h"

#include "base64.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#ifdef DIFFUSION_USE_CUDA
#include "ggml-cuda.h"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_TGA
#define STBI_ONLY_WEBP
#include "stb/stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unordered_map>

namespace diffusion {
namespace mtmd {

struct ClipLayerTensors {
    ggml_tensor* ln1_w = nullptr;
    ggml_tensor* ln1_b = nullptr;
    ggml_tensor* ln2_w = nullptr;
    ggml_tensor* ln2_b = nullptr;
    ggml_tensor* qkv_w = nullptr;
    ggml_tensor* qkv_b = nullptr;
    ggml_tensor* q_w = nullptr;
    ggml_tensor* q_b = nullptr;
    ggml_tensor* k_w = nullptr;
    ggml_tensor* k_b = nullptr;
    ggml_tensor* v_w = nullptr;
    ggml_tensor* v_b = nullptr;
    ggml_tensor* o_w = nullptr;
    ggml_tensor* o_b = nullptr;
    ggml_tensor* ffn_up_w = nullptr;
    ggml_tensor* ffn_up_b = nullptr;
    ggml_tensor* ffn_gate_w = nullptr;
    ggml_tensor* ffn_gate_b = nullptr;
    ggml_tensor* ffn_down_w = nullptr;
    ggml_tensor* ffn_down_b = nullptr;
    ggml_tensor* ls1 = nullptr;
    ggml_tensor* ls2 = nullptr;
};

struct ClipVisionContext::Impl {
    gguf_context* gguf_ctx = nullptr;
    ggml_context* weight_ctx = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    ggml_backend_t backend_gpu = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    bool gpu_offloaded = false;
    int32_t n_threads = 4;

    std::unordered_map<std::string, ggml_tensor*> tensors;

    // Common vision backbone tensors
    ggml_tensor* patch_embd_w = nullptr;
    ggml_tensor* patch_embd_w1 = nullptr;
    ggml_tensor* patch_embd_b = nullptr;
    ggml_tensor* class_embd = nullptr;
    ggml_tensor* pos_embd_w = nullptr;
    ggml_tensor* pre_ln_w = nullptr;
    ggml_tensor* pre_ln_b = nullptr;
    ggml_tensor* post_ln_w = nullptr;
    ggml_tensor* post_ln_b = nullptr;
    std::vector<ClipLayerTensors> layers;

    // Projector tensors
    ggml_tensor* mm_0_w = nullptr;
    ggml_tensor* mm_0_b = nullptr;
    ggml_tensor* mm_1_w = nullptr;
    ggml_tensor* mm_1_b = nullptr;
    ggml_tensor* mm_2_w = nullptr;
    ggml_tensor* mm_2_b = nullptr;
    ggml_tensor* mm_norm_w = nullptr;
    ggml_tensor* mm_norm_b = nullptr;
    ggml_tensor* mm_soft_emb_norm_w = nullptr;
    ggml_tensor* mm_inp_proj_w = nullptr;
    ggml_tensor* vis_proj_w = nullptr;

    ggml_tensor* find_t(std::initializer_list<const char*> names) const {
        for (const char* n : names) {
            auto it = tensors.find(n);
            if (it != tensors.end()) return it->second;
        }
        return nullptr;
    }
};

namespace {

static std::string str_format_idx(const char* prefix, int idx, const char* suffix) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s%d%s", prefix, idx, suffix);
    return std::string(buf);
}

static bool get_gguf_u32(gguf_context* g, const char* key, int32_t& out) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return false;
    enum gguf_type t = gguf_get_kv_type(g, id);
    if (t == GGUF_TYPE_UINT32) out = static_cast<int32_t>(gguf_get_val_u32(g, id));
    else if (t == GGUF_TYPE_INT32) out = gguf_get_val_i32(g, id);
    else return false;
    return true;
}

static bool get_gguf_f32(gguf_context* g, const char* key, float& out) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return false;
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT32) {
        out = gguf_get_val_f32(g, id);
        return true;
    }
    return false;
}

static void resize_bilinear_rgb(
    const uint8_t* src, int sw, int sh,
    std::vector<float>& dst_planar, int dw, int dh,
    const float mean[3], const float std_v[3]
) {
    dst_planar.resize(static_cast<size_t>(dw) * dh * 3);
    const float scale_x = static_cast<float>(sw) / static_cast<float>(std::max(1, dw));
    const float scale_y = static_cast<float>(sh) / static_cast<float>(std::max(1, dh));
    const size_t plane = static_cast<size_t>(dw) * dh;

    for (int y = 0; y < dh; ++y) {
        const float fy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, sh - 1);
        const int y1 = std::min(y0 + 1, sh - 1);
        const float wy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);

        for (int x = 0; x < dw; ++x) {
            const float fx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, sw - 1);
            const int x1 = std::min(x0 + 1, sw - 1);
            const float wx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);

            const size_t idx_00 = (static_cast<size_t>(y0) * sw + x0) * 3;
            const size_t idx_01 = (static_cast<size_t>(y0) * sw + x1) * 3;
            const size_t idx_10 = (static_cast<size_t>(y1) * sw + x0) * 3;
            const size_t idx_11 = (static_cast<size_t>(y1) * sw + x1) * 3;

            for (int c = 0; c < 3; ++c) {
                const float v00 = src[idx_00 + c];
                const float v01 = src[idx_01 + c];
                const float v10 = src[idx_10 + c];
                const float v11 = src[idx_11 + c];
                const float v = (v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) +
                                (v10 * (1.0f - wx) + v11 * wx) * wy;
                const float norm = ((v / 255.0f) - mean[c]) / std::max(1e-6f, std_v[c]);
                dst_planar[static_cast<size_t>(c) * plane + static_cast<size_t>(y) * dw + x] = norm;
            }
        }
    }
}

static ggml_tensor* build_norm(
    ggml_context* ctx,
    ggml_tensor* x,
    ggml_tensor* w,
    ggml_tensor* b,
    float eps,
    bool rms_only = false
) {
    ggml_tensor* out = (rms_only || !b) ? ggml_rms_norm(ctx, x, eps) : ggml_norm(ctx, x, eps);
    if (w) out = ggml_mul(ctx, out, w);
    if (b) out = ggml_add(ctx, out, b);
    return out;
}

static ggml_tensor* build_linear(
    ggml_context* ctx,
    ggml_tensor* x,
    ggml_tensor* w,
    ggml_tensor* b
) {
    if (!w) return x;
    ggml_tensor* out = ggml_mul_mat(ctx, w, x);
    if (b) out = ggml_add(ctx, out, b);
    return out;
}

} // namespace

ClipVisionContext::ClipVisionContext() = default;

ClipVisionContext::~ClipVisionContext() {
    unload();
}

void ClipVisionContext::unload() {
    if (!impl_) return;
    if (impl_->sched) {
        ggml_backend_sched_free(impl_->sched);
        impl_->sched = nullptr;
    }
    if (impl_->weight_buf) {
        ggml_backend_buffer_free(impl_->weight_buf);
        impl_->weight_buf = nullptr;
    }
    if (impl_->weight_ctx) {
        ggml_free(impl_->weight_ctx);
        impl_->weight_ctx = nullptr;
    }
    if (impl_->gguf_ctx) {
        gguf_free(impl_->gguf_ctx);
        impl_->gguf_ctx = nullptr;
    }
    if (impl_->backend_gpu) {
        ggml_backend_free(impl_->backend_gpu);
        impl_->backend_gpu = nullptr;
    }
    if (impl_->backend_cpu) {
        ggml_backend_free(impl_->backend_cpu);
        impl_->backend_cpu = nullptr;
    }
    impl_.reset();
}

bool ClipVisionContext::is_loaded() const {
    return impl_ && impl_->sched && impl_->weight_buf;
}

bool ClipVisionContext::is_gpu_offloaded() const {
    return impl_ && impl_->gpu_offloaded;
}

bool ClipVisionContext::load_image_from_memory(const uint8_t* bytes, size_t len, RgbImage& out_img) {
    if (!bytes || len == 0) return false;
    int w = 0, h = 0, comp = 0;
    unsigned char* raw = stbi_load_from_memory(bytes, static_cast<int>(len), &w, &h, &comp, 3);
    if (!raw || w <= 0 || h <= 0) {
        if (raw) stbi_image_free(raw);
        return false;
    }
    out_img.width = w;
    out_img.height = h;
    out_img.data.assign(raw, raw + static_cast<size_t>(w) * h * 3);
    stbi_image_free(raw);
    return true;
}

bool ClipVisionContext::load_image_from_file(const std::string& path, RgbImage& out_img) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz <= 0) return false;
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
    return load_image_from_memory(buf.data(), buf.size(), out_img);
}

bool ClipVisionContext::load_image_from_uri(const std::string& uri_or_path, RgbImage& out_img) {
    if (uri_or_path.rfind("data:", 0) == 0) {
        size_t comma = uri_or_path.find(',');
        if (comma == std::string::npos) return false;
        std::string b64 = uri_or_path.substr(comma + 1);
        std::string decoded;
        try {
            decoded = base64::decode(b64);
        } catch (...) {
            return false;
        }
        return load_image_from_memory(reinterpret_cast<const uint8_t*>(decoded.data()), decoded.size(), out_img);
    }
    if (uri_or_path.rfind("file://", 0) == 0) {
        std::string p = uri_or_path.substr(7);
#ifdef _WIN32
        if (p.size() > 2 && p[0] == '/' && std::isalpha(static_cast<unsigned char>(p[1])) && p[2] == ':') {
            p.erase(0, 1);
        }
#endif
        return load_image_from_file(p, out_img);
    }
    return load_image_from_file(uri_or_path, out_img);
}

bool ClipVisionContext::load(const std::string& mmproj_path, bool offload_gpu, int32_t main_gpu, int32_t n_threads) {
    unload();
    if (mmproj_path.empty()) return false;

    auto impl = std::make_unique<Impl>();
    impl->n_threads = std::max(1, n_threads);

    gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ &impl->weight_ctx };
    impl->gguf_ctx = gguf_init_from_file(mmproj_path.c_str(), gparams);
    if (!impl->gguf_ctx || !impl->weight_ctx) {
        std::cerr << "[mtmd] Failed to open mmproj GGUF: " << mmproj_path << "\n";
        return false;
    }

    gguf_context* g = impl->gguf_ctx;
    hparams_ = ClipVisionHparams{};
    int64_t pt_id = gguf_find_key(g, "clip.projector_type");
    if (pt_id >= 0 && gguf_get_kv_type(g, pt_id) == GGUF_TYPE_STRING) {
        const char* pt = gguf_get_val_str(g, pt_id);
        if (pt) hparams_.projector_type = pt;
    }
    get_gguf_u32(g, "clip.vision.image_size", hparams_.image_size);
    get_gguf_u32(g, "clip.vision.patch_size", hparams_.patch_size);
    get_gguf_u32(g, "clip.vision.spatial_merge_size", hparams_.spatial_merge_size);
    get_gguf_u32(g, "clip.vision.embedding_length", hparams_.hidden_size);
    get_gguf_u32(g, "clip.vision.block_count", hparams_.n_layers);
    get_gguf_u32(g, "clip.vision.attention.head_count", hparams_.n_heads);
    get_gguf_u32(g, "clip.vision.feed_forward_length", hparams_.ffn_dim);
    get_gguf_u32(g, "clip.vision.projection_dim", hparams_.projection_dim);
    get_gguf_f32(g, "clip.vision.attention.layer_norm_epsilon", hparams_.ln_eps);

    int64_t gelu_id = gguf_find_key(g, "clip.use_gelu");
    if (gelu_id >= 0 && gguf_get_kv_type(g, gelu_id) == GGUF_TYPE_BOOL) {
        hparams_.use_gelu = gguf_get_val_bool(g, gelu_id);
    }
    int64_t mean_id = gguf_find_key(g, "clip.vision.image_mean");
    if (mean_id >= 0 && gguf_get_arr_n(g, mean_id) >= 3) {
        const float* arr = reinterpret_cast<const float*>(gguf_get_arr_data(g, mean_id));
        if (arr) std::memcpy(hparams_.image_mean, arr, sizeof(float) * 3);
    }
    int64_t std_id = gguf_find_key(g, "clip.vision.image_std");
    if (std_id >= 0 && gguf_get_arr_n(g, std_id) >= 3) {
        const float* arr = reinterpret_cast<const float*>(gguf_get_arr_data(g, std_id));
        if (arr) std::memcpy(hparams_.image_std, arr, sizeof(float) * 3);
    }

    // Initialize compute backends
#ifdef DIFFUSION_USE_CUDA
    if (offload_gpu && ggml_backend_cuda_get_device_count() > 0) {
        const int dev = std::clamp(main_gpu, 0, ggml_backend_cuda_get_device_count() - 1);
        impl->backend_gpu = ggml_backend_cuda_init(dev);
    }
#else
    (void)offload_gpu;
    (void)main_gpu;
#endif
    impl->backend_cpu = ggml_backend_cpu_init();
    if (!impl->backend_cpu) {
        return false;
    }
    ggml_backend_cpu_set_n_threads(impl->backend_cpu, impl->n_threads);

    ggml_backend_t primary = impl->backend_gpu ? impl->backend_gpu : impl->backend_cpu;
    impl->gpu_offloaded = (impl->backend_gpu != nullptr);

    impl->weight_buf = ggml_backend_alloc_ctx_tensors(impl->weight_ctx, primary);
    if (!impl->weight_buf) {
        std::cerr << "[mtmd] Failed to allocate mmproj weight buffer\n";
        return false;
    }

    // Stream tensor weights from file
    FILE* fp = std::fopen(mmproj_path.c_str(), "rb");
    if (!fp) {
        std::cerr << "[mtmd] Failed to open mmproj binary payload: " << mmproj_path << "\n";
        return false;
    }
    const size_t data_offset = gguf_get_data_offset(g);
    const int64_t n_tensors = gguf_get_n_tensors(g);
    std::vector<uint8_t> stage;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* name = gguf_get_tensor_name(g, i);
        ggml_tensor* t = name ? ggml_get_tensor(impl->weight_ctx, name) : nullptr;
        if (!t) continue;
        impl->tensors[name] = t;
        const size_t nbytes = ggml_nbytes(t);
        if (nbytes == 0) continue;
        stage.resize(nbytes);
        const size_t file_off = data_offset + gguf_get_tensor_offset(g, i);
#ifdef _WIN32
        _fseeki64(fp, static_cast<long long>(file_off), SEEK_SET);
#else
        std::fseek(fp, static_cast<long>(file_off), SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, nbytes, fp) != nbytes) {
            std::fclose(fp);
            std::cerr << "[mtmd] Truncated tensor payload in " << mmproj_path << ": " << name << "\n";
            return false;
        }
        ggml_backend_tensor_set(t, stage.data(), 0, nbytes);
    }
    std::fclose(fp);

    // Map known vision backbone tensors
    impl->patch_embd_w  = impl->find_t({"v.patch_embd.weight", "vision_model.embeddings.patch_embedding.weight"});
    impl->patch_embd_w1 = impl->find_t({"v.patch_embd.weight.1"});
    impl->patch_embd_b  = impl->find_t({"v.patch_embd.bias", "vision_model.embeddings.patch_embedding.bias"});
    impl->class_embd    = impl->find_t({"v.class_embd", "vision_model.embeddings.class_embedding"});
    impl->pos_embd_w    = impl->find_t({"v.position_embd.weight", "vision_model.embeddings.position_embedding.weight"});
    impl->pre_ln_w      = impl->find_t({"v.pre_ln.weight"});
    impl->pre_ln_b      = impl->find_t({"v.pre_ln.bias"});
    impl->post_ln_w     = impl->find_t({"v.post_ln.weight", "vision_model.post_layernorm.weight"});
    impl->post_ln_b     = impl->find_t({"v.post_ln.bias", "vision_model.post_layernorm.bias"});

    // Infer hidden_size & layer count from tensors if GGUF KVs omitted
    if (hparams_.hidden_size <= 0 && impl->patch_embd_w) {
        hparams_.hidden_size = static_cast<int32_t>(impl->patch_embd_w->ne[3] > 1 ? impl->patch_embd_w->ne[3] : impl->patch_embd_w->ne[2]);
    }
    if (hparams_.n_layers <= 0) {
        int l = 0;
        while (impl->tensors.count(str_format_idx("v.blk.", l, ".ln1.weight")) ||
               impl->tensors.count(str_format_idx("v.blk.", l, ".attn_q.weight")) ||
               impl->tensors.count(str_format_idx("v.blk.", l, ".attn_qkv.weight"))) {
            ++l;
        }
        hparams_.n_layers = l;
    }
    if (hparams_.n_heads <= 0) hparams_.n_heads = 16;

    impl->layers.resize(std::max(0, hparams_.n_layers));
    for (int l = 0; l < hparams_.n_layers; ++l) {
        auto& lt = impl->layers[l];
        auto get_l = [&](const char* suf) -> ggml_tensor* {
            auto it = impl->tensors.find(str_format_idx("v.blk.", l, suf));
            return (it != impl->tensors.end()) ? it->second : nullptr;
        };
        lt.ln1_w      = get_l(".ln1.weight");
        lt.ln1_b      = get_l(".ln1.bias");
        lt.ln2_w      = get_l(".ln2.weight");
        lt.ln2_b      = get_l(".ln2.bias");
        lt.qkv_w      = get_l(".attn_qkv.weight");
        lt.qkv_b      = get_l(".attn_qkv.bias");
        lt.q_w        = get_l(".attn_q.weight");
        lt.q_b        = get_l(".attn_q.bias");
        lt.k_w        = get_l(".attn_k.weight");
        lt.k_b        = get_l(".attn_k.bias");
        lt.v_w        = get_l(".attn_v.weight");
        lt.v_b        = get_l(".attn_v.bias");
        lt.o_w        = get_l(".attn_out.weight");
        lt.o_b        = get_l(".attn_out.bias");
        lt.ffn_up_w   = get_l(".ffn_up.weight");
        lt.ffn_up_b   = get_l(".ffn_up.bias");
        lt.ffn_gate_w = get_l(".ffn_gate.weight");
        lt.ffn_gate_b = get_l(".ffn_gate.bias");
        lt.ffn_down_w = get_l(".ffn_down.weight");
        lt.ffn_down_b = get_l(".ffn_down.bias");
        lt.ls1        = get_l(".ls1.weight");
        lt.ls2        = get_l(".ls2.weight");
    }

    impl->mm_0_w = impl->find_t({"mm.0.weight", "mm.linear_fc1.weight", "mm.model.mlp.0.weight"});
    impl->mm_0_b = impl->find_t({"mm.0.bias",   "mm.linear_fc1.bias",   "mm.model.mlp.0.bias"});
    impl->mm_1_w = impl->find_t({"mm.1.weight"});
    impl->mm_1_b = impl->find_t({"mm.1.bias"});
    impl->mm_2_w = impl->find_t({"mm.2.weight", "mm.linear_fc2.weight", "mm.model.mlp.2.weight"});
    impl->mm_2_b = impl->find_t({"mm.2.bias",   "mm.linear_fc2.bias",   "mm.model.mlp.2.bias"});
    impl->mm_norm_w = impl->find_t({"mm.norm.weight", "mm.post_norm.weight"});
    impl->mm_norm_b = impl->find_t({"mm.norm.bias",   "mm.post_norm.bias"});
    impl->mm_soft_emb_norm_w = impl->find_t({"mm.soft_emb_norm.weight"});
    impl->mm_inp_proj_w      = impl->find_t({"mm.input_projection.weight"});
    impl->vis_proj_w         = impl->find_t({"v.visual_projection.weight"});

    hparams_.has_qwen_merger = (hparams_.projector_type.find("qwen") != std::string::npos);
    hparams_.has_gemma3_proj = (hparams_.projector_type.find("gemma3") != std::string::npos || impl->mm_inp_proj_w != nullptr);
    hparams_.has_llava_proj  = (impl->mm_0_w != nullptr);

    std::vector<ggml_backend_t> sched_backends;
    if (impl->backend_gpu) sched_backends.push_back(impl->backend_gpu);
    sched_backends.push_back(impl->backend_cpu);
    impl->sched = ggml_backend_sched_new(sched_backends.data(), nullptr, static_cast<int>(sched_backends.size()), GGML_DEFAULT_GRAPH_SIZE, false, true);
    if (!impl->sched) {
        return false;
    }

    impl_ = std::move(impl);
    std::cerr << "[mtmd] Loaded mmproj (" << hparams_.projector_type
              << ", layers=" << hparams_.n_layers
              << ", img=" << hparams_.image_size
              << ", patch=" << hparams_.patch_size
              << ", offload=" << (impl_->gpu_offloaded ? "GPU" : "CPU") << ")\n";
    return true;
}

bool ClipVisionContext::encode(const RgbImage& img, int32_t target_embd_dim, VisionEncodedImage& out_enc) const {
    if (!is_loaded() || img.width <= 0 || img.height <= 0 || img.data.empty()) {
        return false;
    }

    const int patch = std::max(1, hparams_.patch_size);
    const int merge = std::max(1, hparams_.spatial_merge_size);
    int target_size = std::max(patch * merge, hparams_.image_size);
    // Align target_size down/nearest to patch * merge
    const int align_unit = patch * merge;
    target_size = std::max(align_unit, ((target_size + align_unit / 2) / align_unit) * align_unit);

    const int nx = target_size / patch;
    const int ny = target_size / patch;
    const int n_patches = nx * ny;

    std::vector<float> img_planar;
    resize_bilinear_rgb(img.data.data(), img.width, img.height, img_planar, target_size, target_size,
                        hparams_.image_mean, hparams_.image_std);

    // Build compute graph inside temporary meta context
    const size_t ctx_size = ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false);
    std::vector<uint8_t> ctx_buf(ctx_size);
    ggml_init_params cparams = { ctx_size, ctx_buf.data(), /*.no_alloc =*/ true };
    ggml_context* ctx = ggml_init(cparams);
    if (!ctx) return false;

    ggml_tensor* inp_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, target_size, target_size, 3, 1);
    ggml_set_name(inp_raw, "inp_raw");
    ggml_set_input(inp_raw);

    ggml_tensor* inp = nullptr;
    const int hidden = hparams_.hidden_size > 0 ? hparams_.hidden_size : 768;

    if (impl_->patch_embd_w) {
        // ggml_conv_2d expects F16 or F32 kernel weights cleanly via ggml_im2col + mul_mat
        ggml_tensor* kw = impl_->patch_embd_w;
        ggml_tensor* patches = ggml_im2col(ctx, kw, inp_raw, patch, patch, 0, 0, 1, 1, true, GGML_TYPE_F32);
        // patches: [patch*patch*3, nx, ny, 1] -> reshape to 2D [k, n_patches]
        const int64_t k_dim = patches->ne[0];
        patches = ggml_reshape_2d(ctx, patches, k_dim, n_patches);
        ggml_tensor* kw_2d = ggml_reshape_2d(ctx, kw, k_dim, kw->ne[3]);
        inp = ggml_mul_mat(ctx, kw_2d, patches);
        if (impl_->patch_embd_w1) {
            ggml_tensor* kw1_2d = ggml_reshape_2d(ctx, impl_->patch_embd_w1, k_dim, impl_->patch_embd_w1->ne[3]);
            inp = ggml_add(ctx, inp, ggml_mul_mat(ctx, kw1_2d, patches));
        }
        if (impl_->patch_embd_b) {
            inp = ggml_add(ctx, inp, impl_->patch_embd_b);
        }
    } else {
        // Fallback linear projection when GGUF stores flat synthetic patch embeddings
        inp = ggml_reshape_2d(ctx, inp_raw, hidden, (static_cast<int64_t>(target_size) * target_size * 3) / hidden);
    }

    int n_tokens = static_cast<int>(inp->ne[1]);
    int n_cls = 0;
    if (impl_->class_embd) {
        ggml_tensor* cls = ggml_reshape_2d(ctx, impl_->class_embd, hidden, 1);
        inp = ggml_concat(ctx, cls, inp, 1);
        n_cls = 1;
        n_tokens += 1;
    }

    if (impl_->pos_embd_w && impl_->pos_embd_w->ne[1] == n_tokens) {
        inp = ggml_add(ctx, inp, impl_->pos_embd_w);
    }
    if (impl_->pre_ln_w) {
        inp = build_norm(ctx, inp, impl_->pre_ln_w, impl_->pre_ln_b, hparams_.ln_eps);
    }

    const int n_head = std::max(1, hparams_.n_heads);
    const int d_head = std::max(1, hidden / n_head);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(d_head));

    for (const auto& lt : impl_->layers) {
        ggml_tensor* cur = build_norm(ctx, inp, lt.ln1_w, lt.ln1_b, hparams_.ln_eps);
        ggml_tensor* Qcur = nullptr;
        ggml_tensor* Kcur = nullptr;
        ggml_tensor* Vcur = nullptr;
        if (lt.qkv_w) {
            ggml_tensor* qkv = build_linear(ctx, cur, lt.qkv_w, lt.qkv_b);
            const size_t step = static_cast<size_t>(hidden) * sizeof(float);
            Qcur = ggml_view_2d(ctx, qkv, hidden, n_tokens, qkv->nb[1], 0);
            Kcur = ggml_view_2d(ctx, qkv, hidden, n_tokens, qkv->nb[1], step);
            Vcur = ggml_view_2d(ctx, qkv, hidden, n_tokens, qkv->nb[1], 2 * step);
        } else {
            Qcur = build_linear(ctx, cur, lt.q_w, lt.q_b);
            Kcur = build_linear(ctx, cur, lt.k_w, lt.k_b);
            Vcur = build_linear(ctx, cur, lt.v_w, lt.v_b);
        }

        ggml_tensor* Q = ggml_permute(ctx, ggml_reshape_3d(ctx, Qcur, d_head, n_head, n_tokens), 0, 2, 1, 3);
        ggml_tensor* K = ggml_permute(ctx, ggml_reshape_3d(ctx, Kcur, d_head, n_head, n_tokens), 0, 2, 1, 3);
        ggml_tensor* V = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, Vcur, d_head, n_head, n_tokens), 1, 2, 0, 3));

        ggml_tensor* kq = ggml_mul_mat(ctx, K, Q);
        kq = ggml_scale(ctx, kq, attn_scale);
        kq = ggml_soft_max(ctx, kq);
        ggml_tensor* kqv = ggml_mul_mat(ctx, V, kq);
        ggml_tensor* attn_merged = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));
        attn_merged = ggml_reshape_2d(ctx, attn_merged, hidden, n_tokens);
        ggml_tensor* attn_out = build_linear(ctx, attn_merged, lt.o_w, lt.o_b);
        if (lt.ls1) attn_out = ggml_mul(ctx, attn_out, lt.ls1);
        inp = ggml_add(ctx, inp, attn_out);

        ggml_tensor* ffn_in = build_norm(ctx, inp, lt.ln2_w, lt.ln2_b, hparams_.ln_eps);
        ggml_tensor* ffn_out = nullptr;
        if (lt.ffn_gate_w) {
            ggml_tensor* up = build_linear(ctx, ffn_in, lt.ffn_up_w, lt.ffn_up_b);
            ggml_tensor* gate = ggml_silu(ctx, build_linear(ctx, ffn_in, lt.ffn_gate_w, lt.ffn_gate_b));
            ffn_out = build_linear(ctx, ggml_mul(ctx, up, gate), lt.ffn_down_w, lt.ffn_down_b);
        } else {
            ggml_tensor* up = build_linear(ctx, ffn_in, lt.ffn_up_w, lt.ffn_up_b);
            up = hparams_.use_gelu ? ggml_gelu_erf(ctx, up) : ggml_gelu_quick(ctx, up);
            ffn_out = build_linear(ctx, up, lt.ffn_down_w, lt.ffn_down_b);
        }
        if (lt.ls2) ffn_out = ggml_mul(ctx, ffn_out, lt.ls2);
        inp = ggml_add(ctx, inp, ffn_out);
    }

    if (impl_->post_ln_w) {
        inp = build_norm(ctx, inp, impl_->post_ln_w, impl_->post_ln_b, hparams_.ln_eps);
    }
    if (n_cls > 0 && n_tokens > 1) {
        inp = ggml_view_2d(ctx, inp, hidden, n_tokens - 1, inp->nb[1], inp->nb[1]);
        n_tokens -= 1;
    }

    int out_gx = nx;
    int out_gy = ny;
    if (merge > 1 && n_tokens == nx * ny && impl_->mm_0_w && impl_->mm_0_w->ne[0] == hidden * merge * merge) {
        inp = ggml_reshape_2d(ctx, inp, hidden * merge * merge, n_tokens / (merge * merge));
        out_gx = std::max(1, nx / merge);
        out_gy = std::max(1, ny / merge);
        n_tokens = static_cast<int>(inp->ne[1]);
    }

    if (impl_->mm_norm_w) {
        inp = build_norm(ctx, inp, impl_->mm_norm_w, impl_->mm_norm_b, hparams_.ln_eps, !impl_->mm_norm_b);
    }
    if (impl_->mm_0_w) {
        inp = build_linear(ctx, inp, impl_->mm_0_w, impl_->mm_0_b);
        if (impl_->mm_2_w) {
            inp = hparams_.use_gelu ? ggml_gelu_erf(ctx, inp) : ggml_silu(ctx, inp);
            inp = build_linear(ctx, inp, impl_->mm_2_w, impl_->mm_2_b);
        }
    } else if (impl_->mm_inp_proj_w) {
        if (impl_->mm_soft_emb_norm_w) {
            inp = build_norm(ctx, inp, impl_->mm_soft_emb_norm_w, nullptr, hparams_.ln_eps, true);
        }
        inp = ggml_mul_mat(ctx, impl_->mm_inp_proj_w, inp);
    } else if (impl_->vis_proj_w) {
        inp = ggml_mul_mat(ctx, impl_->vis_proj_w, inp);
    }

    ggml_set_name(inp, "vis_out");
    ggml_set_output(inp);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(gf, inp);

    ggml_backend_sched_reset(impl_->sched);
    if (!ggml_backend_sched_alloc_graph(impl_->sched, gf)) {
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(inp_raw, img_planar.data(), 0, img_planar.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(impl_->sched, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }

    const int raw_dim = static_cast<int>(inp->ne[0]);
    const int raw_tok = static_cast<int>(inp->ne[1]);
    std::vector<float> raw_out(static_cast<size_t>(raw_dim) * raw_tok, 0.0f);
    ggml_backend_tensor_get(inp, raw_out.data(), 0, raw_out.size() * sizeof(float));
    ggml_free(ctx);

    const int final_dim = (target_embd_dim > 0) ? target_embd_dim : raw_dim;
    out_enc.n_tokens = raw_tok;
    out_enc.embd_dim = final_dim;
    out_enc.grid_x = out_gx;
    out_enc.grid_y = out_gy;
    out_enc.use_non_causal_attn = hparams_.has_gemma3_proj;
    out_enc.embd.assign(static_cast<size_t>(raw_tok) * final_dim, 0.0f);

    const int copy_dim = std::min(raw_dim, final_dim);
    for (int t = 0; t < raw_tok; ++t) {
        std::memcpy(
            out_enc.embd.data() + static_cast<size_t>(t) * final_dim,
            raw_out.data() + static_cast<size_t>(t) * raw_dim,
            static_cast<size_t>(copy_dim) * sizeof(float)
        );
    }
    return true;
}

} // namespace mtmd
} // namespace diffusion

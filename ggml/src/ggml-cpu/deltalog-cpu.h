#pragma once

#include <stdbool.h>
#include <stdint.h>

struct ggml_tensor;

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_CPU_DELTALOG_MAX_BLOCKS 8

struct ggml_cpu_deltalog_layer_desc {
    int32_t      device_id; // unused on CPU (-1)
    void       * s_base;    // float* host ptr to cache_s_l[il] (NULL for PLE-only entries)
    void       * r_base;    // float* host ptr to cache_r_l[il] or cache_p_l[il]
    const void * conv_w;    // host ptr to ssm_conv1d or ple_conv1d weight (unique per layer)
    int32_t      S_v;       // 0 for PLE conv entries, >0 for GDN/KDA
    int32_t      H_v;
    int32_t      H_k;
    int32_t      d_conv_m1;
    int32_t      conv_dim;
    int32_t      is_kda;
    int32_t      ple_kern;  // 0 for GDN/KDA, >0 for PLE dilated conv1d
};

// Proc-address management API (exposed via ggml_backend_cpu_get_proc_address)
bool    ggml_cpu_deltalog_configure(const struct ggml_cpu_deltalog_layer_desc * layers, int32_t n_layers, int32_t max_tokens, int32_t n_checkpoints);
void    ggml_cpu_deltalog_clear(void);
void    ggml_cpu_deltalog_capture_prompt(void);
void    ggml_cpu_deltalog_prepare_blocks(const int32_t * block_starts, int32_t n_blocks, int32_t block_len);
void    ggml_cpu_deltalog_set_active(bool active);
void    ggml_cpu_deltalog_invalidate_from(int32_t canvas_pos);
int32_t ggml_cpu_deltalog_max_tokens(void);
bool    ggml_cpu_deltalog_advance_anchor(int32_t advance_tokens);

// Kernel capture hooks (called inside ggml-cpu compute ops)
bool    ggml_cpu_deltalog_is_active(void);
int32_t ggml_cpu_deltalog_find_gdn_layer(const void * s_base, int32_t * out_n_blocks, int32_t * out_block_len);
void    ggml_cpu_deltalog_record_gdn_token(
    int32_t       layer_idx,
    int32_t       seq_idx,
    int32_t       t,
    int32_t       h_idx,
    int32_t       h_k_idx,
    const float * k_d,
    const float * delta_d,
    const float * g_exp_d,
    bool          is_kda);
void    ggml_cpu_deltalog_record_gdn_block_end(
    int32_t       layer_idx,
    int32_t       seq_idx,
    int32_t       h_idx,
    const float * s_out);
void    ggml_cpu_deltalog_on_ssm_conv(const struct ggml_tensor * src0, const struct ggml_tensor * src1);
void    ggml_cpu_deltalog_on_ple_mul_mat(const void * w_ptr, const struct ggml_tensor * x_im2col);

#ifdef __cplusplus
}
#endif

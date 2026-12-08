#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"

#include <cstdint>
#include <map>

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

// Skip copying nextn hidden states from GPU to host during decode() when using
// device-resident GPU->GPU handoff (llama_copy_nextn_h_to_tensor / llama_set_nextn_h_device_input).
LLAMA_API void llama_set_skip_host_nextn_copy(struct llama_context * ctx, bool skip);
LLAMA_API ggml_backend_t llama_get_nextn_h_backend(struct llama_context * ctx);
LLAMA_API bool llama_copy_nextn_h_to_tensor(
        struct llama_context * src_ctx,
        ggml_backend_t         dst_backend,
        struct ggml_tensor   * dst_tensor,
        int64_t                src_row_off,
        int64_t                dst_row_off,
        int64_t                n_rows);
LLAMA_API void llama_set_nextn_h_device_input(
        struct llama_context     * dst_ctx,
        ggml_backend_t             src_backend,
        const struct ggml_tensor * src_tensor,
        int64_t                    src_row_off);

// Select which appended NextN block the DECODER_MTP graph runs (offset past
// the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
// chain multiple trained NextN heads. Default 0 (first head).
LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

// Zero-PCIe GPU feature gather & encode->decode device handoff helpers
LLAMA_API void llama_set_skip_host_layer_inp_copy(struct llama_context * ctx, bool skip);
LLAMA_API bool llama_get_layer_inp_device_ptrs(
        const struct llama_context * ctx,
        ggml_backend_t               preferred_be,
        const uint32_t             * layer_ids,
        uint32_t                     n_layers,
        const float               ** out_ptrs,
        int32_t                    * out_dev_ids,
        ggml_backend_t             * out_backends,
        void                      ** out_streams,
        int64_t                    * out_row_floats,
        int64_t                    * out_n_rows);
LLAMA_API bool llama_get_nextn_h_device_tensor(
        const struct llama_context  * ctx,
        ggml_backend_t              * out_backend,
        const struct ggml_tensor   ** out_tensor,
        int32_t                     * out_dev_id);
LLAMA_API void llama_set_embd_device_input(
        struct llama_context     * dst_ctx,
        ggml_backend_t             src_backend,
        const struct ggml_tensor * src_tensor,
        int64_t                    src_row_off);

LLAMA_API int32_t llama_get_graph_n_splits(const struct llama_context * ctx);
LLAMA_API int32_t llama_get_logits_vocab_count(const struct llama_context * ctx);
LLAMA_API void    llama_get_cuda_graph_stats(uint64_t * out_hits, uint64_t * out_misses);
LLAMA_API void    llama_reset_cuda_graph_stats(void);
LLAMA_API bool    llama_model_is_moe(const struct llama_model * model);
LLAMA_API bool    llama_context_has_meta_backend(const struct llama_context * ctx);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

//
// model/context data extraction
//

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

// DFlash2 optional grouped dynamic conv & low-rank bilinear candidate path selector helpers
LLAMA_API bool     llama_model_dflash2_has_conv       (const struct llama_model * model);
LLAMA_API uint32_t llama_model_dflash2_selector_rank  (const struct llama_model * model);
LLAMA_API uint32_t llama_model_dflash2_selector_top_k (const struct llama_model * model);
// Computes bilinear pairwise transition scores <A(pred[i]) * h_ctx, B(succ[j])>
// into out_scores[i * n_succ + j] (row-major). Returns true if DFlash2 selector tensors are present.
LLAMA_API bool     llama_model_dflash2_score_transitions(
        const struct llama_model * model,
        const float   * h_ctx,
        const int32_t * pred_toks,
        int32_t         n_pred,
        const int32_t * succ_toks,
        int32_t         n_succ,
        float         * out_scores);

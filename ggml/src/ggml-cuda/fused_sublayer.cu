#include "fused_sublayer.cuh"
#include "cuda_tuning.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

namespace {

template <int BLOCK_SIZE>
__global__ void fused_add_rms_norm_mul_f32_kernel(
        const float * __restrict__ a,
        const float * __restrict__ b,
        const float * __restrict__ w,
        float       * __restrict__ add_dst,
        float       * __restrict__ mul_dst,
        int64_t                    ncols,
        float                      eps) {
    const int64_t row = blockIdx.x;
    const int     tid = threadIdx.x;

    const float * a_row = a + row * ncols;
    const float * b_row = b + row * ncols;
    float       * d_add = add_dst + row * ncols;
    float       * d_mul = mul_dst + row * ncols;

    // Pass 1: compute sum = a + b, write residual output to L2-pinned buffer, accumulate sum of squares
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(a_row) | reinterpret_cast<uintptr_t>(b_row) |
                               reinterpret_cast<uintptr_t>(w)     | reinterpret_cast<uintptr_t>(d_add) |
                               reinterpret_cast<uintptr_t>(d_mul);
    const bool aligned32 = ((ptr_bits & 31) == 0) && ((ncols & 7) == 0);
    const bool aligned16 = ((ptr_bits & 15) == 0) && ((ncols & 3) == 0);

    float sq_sum = 0.0f;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (aligned32) {
        const int64_t n8 = ncols >> 3;
        for (int64_t i = tid; i < n8; i += BLOCK_SIZE) {
            const u32x8_t ua = ggml_cuda_ldg_256(a_row + i * 8);
            const u32x8_t ub = ggml_cuda_ldg_256(b_row + i * 8);
            u32x8_t ud;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float va, vb;
                memcpy(&va, &ua.v[k], sizeof(float));
                memcpy(&vb, &ub.v[k], sizeof(float));
                const float vs = va + vb;
                memcpy(&ud.v[k], &vs, sizeof(float));
                sq_sum += vs * vs;
            }
            ggml_cuda_stg_256(d_add + i * 8, ud);
        }
    } else
#endif
    if (aligned16) {
        const int64_t n4 = ncols >> 2;
        const float4 * a4 = reinterpret_cast<const float4 *>(a_row);
        const float4 * b4 = reinterpret_cast<const float4 *>(b_row);
        float4       * o4 = reinterpret_cast<float4 *>(d_add);
        for (int64_t i = tid; i < n4; i += BLOCK_SIZE) {
            const float4 va = __ldg(a4 + i);
            const float4 vb = __ldg(b4 + i);
            const float4 vs = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
            o4[i] = vs;
            sq_sum += vs.x * vs.x + vs.y * vs.y + vs.z * vs.z + vs.w * vs.w;
        }
    } else {
        for (int64_t c = tid; c < ncols; c += BLOCK_SIZE) {
            const float v = a_row[c] + b_row[c];
            d_add[c] = v;
            sq_sum += v * v;
        }
    }

    // Warp + block reduction
    sq_sum = warp_reduce_sum<32>(sq_sum);
    __shared__ float s_warp[BLOCK_SIZE / 32];
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    if (lane == 0) {
        s_warp[warp_id] = sq_sum;
    }
    __syncthreads();

    __shared__ float s_inv_rms;
    if (warp_id == 0) {
        float tot = (lane < (BLOCK_SIZE / 32)) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum<32>(tot);
        if (lane == 0) {
            s_inv_rms = rsqrtf(tot / (float) ncols + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    // Pass 2: read L2-hot residual (d_add) * inv_rms * w -> d_mul
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (aligned32) {
        const int64_t n8 = ncols >> 3;
        for (int64_t i = tid; i < n8; i += BLOCK_SIZE) {
            const u32x8_t ua = ggml_cuda_ldg_256(d_add + i * 8);
            const u32x8_t uw = ggml_cuda_ldg_256(w + i * 8);
            u32x8_t um;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float va, vw;
                memcpy(&va, &ua.v[k], sizeof(float));
                memcpy(&vw, &uw.v[k], sizeof(float));
                const float vo = va * inv_rms * vw;
                memcpy(&um.v[k], &vo, sizeof(float));
            }
            ggml_cuda_stg_256(d_mul + i * 8, um);
        }
    } else
#endif
    if (aligned16) {
        const int64_t n4 = ncols >> 2;
        const float4 * d4 = reinterpret_cast<const float4 *>(d_add);
        const float4 * w4 = reinterpret_cast<const float4 *>(w);
        float4       * m4 = reinterpret_cast<float4 *>(d_mul);
        for (int64_t i = tid; i < n4; i += BLOCK_SIZE) {
            const float4 va = d4[i];
            const float4 vw = __ldg(w4 + i);
            m4[i] = make_float4(va.x * inv_rms * vw.x, va.y * inv_rms * vw.y, va.z * inv_rms * vw.z, va.w * inv_rms * vw.w);
        }
    } else {
        for (int64_t c = tid; c < ncols; c += BLOCK_SIZE) {
            d_mul[c] = d_add[c] * inv_rms * __ldg(w + c);
        }
    }
}

struct L2PersistState {
    std::mutex   mutex;
    bool         limit_set[GGML_CUDA_MAX_DEVICES] = { false };
    size_t       max_window[GGML_CUDA_MAX_DEVICES] = { 0 };
    void       * last_ptr[GGML_CUDA_MAX_DEVICES] = { nullptr };
    size_t       last_bytes[GGML_CUDA_MAX_DEVICES] = { 0 };
    cudaStream_t last_stream[GGML_CUDA_MAX_DEVICES] = { nullptr };
};

static L2PersistState & l2_state() {
    static L2PersistState s;
    return s;
}

} // namespace

bool ggml_cuda_can_fuse_add_rms_norm_mul(
        const ggml_cgraph * cgraph,
        int                 node_idx,
        ggml_tensor      ** out_a,
        ggml_tensor      ** out_b,
        ggml_tensor      ** out_w,
        ggml_tensor      ** out_add,
        ggml_tensor      ** out_rms,
        ggml_tensor      ** out_mul) {
    if (node_idx + 2 >= cgraph->n_nodes) return false;

    ggml_tensor * add_n = cgraph->nodes[node_idx];
    ggml_tensor * rms_n = cgraph->nodes[node_idx + 1];
    ggml_tensor * mul_n = cgraph->nodes[node_idx + 2];

    if (add_n->op != GGML_OP_ADD || rms_n->op != GGML_OP_RMS_NORM || mul_n->op != GGML_OP_MUL) {
        return false;
    }

    // Topology check: rms_n consumes add_n; mul_n consumes rms_n and 1D weight w
    if (rms_n->src[0] != add_n) return false;
    ggml_tensor * w = nullptr;
    if (mul_n->src[0] == rms_n) {
        w = mul_n->src[1];
    } else if (mul_n->src[1] == rms_n) {
        w = mul_n->src[0];
    } else {
        return false;
    }

    // rms_n must be strictly internal (use_count == 1) and not a graph output
    const ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int out_nodes[2] = { node_idx, node_idx + 2 };
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, 3, ops, out_nodes, 2)) {
        return false;
    }

    ggml_tensor * a = add_n->src[0];
    ggml_tensor * b = add_n->src[1];
    if (!a || !b || !w) return false;

    // Require F32 contiguous same-shape add operands and 1D F32 weight matching ne[0]
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        add_n->type != GGML_TYPE_F32 || rms_n->type != GGML_TYPE_F32 || mul_n->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, add_n) || !ggml_are_same_shape(a, mul_n)) {
        return false;
    }
    if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(add_n) || !ggml_is_contiguous(mul_n)) {
        return false;
    }
    if (w->ne[0] != a->ne[0] || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    // Avoid aliasing mul_dst with a or b (add_dst aliasing a or b is safe since pass 1 reads before write per index,
    // and mul_dst aliasing add_dst is avoided when add_dst is still live)
    if (add_n->data == mul_n->data) {
        return false;
    }

    *out_a   = a;
    *out_b   = b;
    *out_w   = w;
    *out_add = add_n;
    *out_rms = rms_n;
    *out_mul = mul_n;
    return true;
}

void ggml_cuda_op_fused_add_rms_norm_mul(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * a,
        const ggml_tensor         * b,
        const ggml_tensor         * w,
        ggml_tensor               * add_dst,
        const ggml_tensor         * rms_node,
        ggml_tensor               * mul_dst) {
    const int64_t ncols = a->ne[0];
    const int64_t nrows = ggml_nrows(a);
    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    const float * a_d = (const float *) a->data;
    const float * b_d = (const float *) b->data;
    const float * w_d = (const float *) w->data;
    float * add_d     = (float *) add_dst->data;
    float * mul_d     = (float *) mul_dst->data;

    cudaStream_t stream = ctx.stream();
    if (ncols >= 4096) {
        fused_add_rms_norm_mul_f32_kernel<1024><<<(uint32_t) nrows, 1024, 0, stream>>>(
            a_d, b_d, w_d, add_d, mul_d, ncols, eps);
    } else if (ncols >= 2048) {
        fused_add_rms_norm_mul_f32_kernel<512><<<(uint32_t) nrows, 512, 0, stream>>>(
            a_d, b_d, w_d, add_d, mul_d, ncols, eps);
    } else {
        fused_add_rms_norm_mul_f32_kernel<256><<<(uint32_t) nrows, 256, 0, stream>>>(
            a_d, b_d, w_d, add_d, mul_d, ncols, eps);
    }
}

void ggml_cuda_configure_l2_persistence(
        int          device_id,
        cudaStream_t stream,
        void       * hot_base_ptr,
        size_t       hot_bytes) {
#if CUDART_VERSION >= 11000
    if (device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES || !hot_base_ptr || hot_bytes == 0 || !stream) {
        return;
    }
    const int cc = ggml_cuda_info().devices[device_id].cc;
    if (cc < GGML_CUDA_CC_AMPERE) {
        return;
    }

    auto & st = l2_state();
    std::lock_guard<std::mutex> lk(st.mutex);

    const size_t tuned_target = ggml_cuda_get_tuning_config().l2_persist_target_bytes[device_id];
    if (!st.limit_set[device_id]) {
        st.limit_set[device_id] = true;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess && prop.persistingL2CacheMaxSize > 0) {
            const size_t auto_target = std::min<size_t>(
                std::max<size_t>(1024u * 1024u, (size_t) prop.persistingL2CacheMaxSize / 2u),
                (size_t) prop.persistingL2CacheMaxSize);
            const size_t raw_target = (tuned_target > 0) ? tuned_target : auto_target;
            const size_t target = std::min<size_t>(raw_target, (size_t) prop.persistingL2CacheMaxSize);
            ggml_cuda_set_device(device_id);
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target) == cudaSuccess) {
                st.max_window[device_id] = std::min<size_t>(target, (size_t) prop.accessPolicyMaxWindowSize);
            }
        }
    }

    const size_t win_cap = st.max_window[device_id];
    if (win_cap == 0) return;

    const size_t clamped = std::min(hot_bytes, win_cap);
    if (st.last_ptr[device_id] == hot_base_ptr && st.last_bytes[device_id] == clamped && st.last_stream[device_id] == stream) {
        return;
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = hot_base_ptr;
    attr.accessPolicyWindow.num_bytes = clamped;
    attr.accessPolicyWindow.hitRatio  = 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;

    ggml_cuda_set_device(device_id);
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
        st.last_ptr[device_id]    = hot_base_ptr;
        st.last_bytes[device_id]  = clamped;
        st.last_stream[device_id] = stream;
    }
#else
    GGML_UNUSED(device_id); GGML_UNUSED(stream); GGML_UNUSED(hot_base_ptr); GGML_UNUSED(hot_bytes);
#endif
}

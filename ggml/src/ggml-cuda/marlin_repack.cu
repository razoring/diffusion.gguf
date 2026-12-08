#include "marlin_repack.cuh"
#include "mmid.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

struct MarlinKey {
    int32_t      dev;
    const void * ptr;
    bool operator==(const MarlinKey & o) const { return dev == o.dev && ptr == o.ptr; }
};

struct MarlinKeyHash {
    size_t operator()(const MarlinKey & k) const {
        return std::hash<const void *>()(k.ptr) ^ (size_t(k.dev) * 0x9e3779b97f4a7c15ULL);
    }
};

struct MarlinRegistry {
    std::mutex mutex;
    std::unordered_map<MarlinKey, ggml_cuda_marlin_meta, MarlinKeyHash> map;
};

static MarlinRegistry & marlin_reg() {
    static MarlinRegistry r;
    return r;
}

// ============================================================================
// Byte-Exact Marlin Super-Tile Structs (16 rows x 256 cols == 16 * native size)
// ============================================================================

struct alignas(16) marlin_tile_q4_K {
    half2    dm[16];          //   64 B
    uint32_t scales[16 * 3];  //  192 B (3 x uint32 per row for 32-bit coalesced load)
    uint2    qs[8 * 32];      // 2048 B
};
static_assert(sizeof(marlin_tile_q4_K) == 16 * sizeof(block_q4_K), "marlin_tile_q4_K size mismatch");

struct alignas(16) marlin_tile_q5_K {
    half2    dm[16];          //   64 B
    uint32_t scales[16 * 3];  //  192 B
    uint16_t qh[8 * 32];      //  512 B
    uint2    qs[8 * 32];      // 2048 B
};
static_assert(sizeof(marlin_tile_q5_K) == 16 * sizeof(block_q5_K), "marlin_tile_q5_K size mismatch");

struct alignas(16) marlin_tile_iq4_xs {
    half     d[16];           //   32 B
    uint16_t scales_h[16];    //   32 B
    uint32_t scales_l[16];    //   64 B (1 x uint32 per row)
    uint2    qs[8 * 32];      // 2048 B
};
static_assert(sizeof(marlin_tile_iq4_xs) == 16 * sizeof(block_iq4_xs), "marlin_tile_iq4_xs size mismatch");

struct alignas(16) marlin_tile_q6_K {
    half     d[16];           //   32 B
    uint4    scales[16];      //  256 B (1 x uint4 = 16 int8 per row)
    uint32_t qh[8 * 32];      // 1024 B
    uint2    ql[8 * 32];      // 2048 B
};
static_assert(sizeof(marlin_tile_q6_K) == 16 * sizeof(block_q6_K), "marlin_tile_q6_K size mismatch");

struct alignas(16) marlin_tile_q8_0 {
    half  d[16][8];           //  256 B (row-major [16][8] -> 1 x uint4 load per row!)
    uint4 qs[8 * 32];         // 4096 B
};
static_assert(sizeof(marlin_tile_q8_0) == 16 * 8 * sizeof(block_q8_0), "marlin_tile_q8_0 size mismatch");

struct alignas(16) marlin_tile_q4_0 {
    half  d[16][8];           //  256 B (row-major [16][8] -> 1 x uint4 load per row!)
    uint2 qs[8 * 32];         // 2048 B
};
static_assert(sizeof(marlin_tile_q4_0) == 16 * 8 * sizeof(block_q4_0), "marlin_tile_q4_0 size mismatch");

__device__ __forceinline__ int marlin_lane_k(int sb, int lane, int idx) {
    const int tid = lane & 3;
    return sb * 32 + ((idx & 4) << 2) + ((idx & 2) << 2) + tid * 2 + (idx & 1);
}

// ============================================================================
// Native Block Element Extractors
// ============================================================================

__device__ __forceinline__ uint8_t extract_q4_K_nibble(const block_q4_K & b, int k) {
    const int chunk = k >> 6;
    const int rem   = k & 63;
    const uint8_t byte = b.qs[chunk * 32 + (rem & 31)];
    return (rem < 32) ? (byte & 0x0F) : (byte >> 4);
}

__device__ __forceinline__ uint8_t extract_q5_K_low(const block_q5_K & b, int k) {
    const int chunk = k >> 6;
    const int rem   = k & 63;
    const uint8_t byte = b.qs[chunk * 32 + (rem & 31)];
    return (rem < 32) ? (byte & 0x0F) : (byte >> 4);
}

__device__ __forceinline__ uint8_t extract_q5_K_high(const block_q5_K & b, int k) {
    return (b.qh[k & 31] >> (k >> 5)) & 1;
}

__device__ __forceinline__ uint8_t extract_iq4_xs_nibble(const block_iq4_xs & b, int k) {
    const int sb  = k >> 5;
    const int rem = k & 31;
    const uint8_t byte = b.qs[sb * 16 + (rem & 15)];
    return (rem < 16) ? (byte & 0x0F) : (byte >> 4);
}

__device__ __forceinline__ void extract_q6_K_parts(const block_q6_K & b, int k, uint8_t & lo4, uint8_t & hi2) {
    const int half128 = k >> 7;
    const int rem128  = k & 127;
    const int q32     = rem128 >> 5;
    const int l       = rem128 & 31;
    const uint8_t * ql = b.ql + half128 * 64;
    const uint8_t * qh = b.qh + half128 * 32;
    const uint8_t ql_byte = (q32 == 0 || q32 == 2) ? ql[l] : ql[l + 32];
    lo4 = (q32 < 2) ? (ql_byte & 0x0F) : (ql_byte >> 4);
    hi2 = (qh[l] >> (q32 * 2)) & 0x03;
}

__device__ __forceinline__ uint8_t extract_q4_0_nibble(const block_q4_0 * row_blocks, int k) {
    const int sb  = k >> 5;
    const int rem = k & 31;
    const uint8_t byte = row_blocks[sb].qs[rem & 15];
    return (rem < 16) ? (byte & 0x0F) : (byte >> 4);
}

__device__ __forceinline__ uint8_t extract_q8_0_byte(const block_q8_0 * row_blocks, int k) {
    return (uint8_t) row_blocks[k >> 5].qs[k & 31];
}

// ============================================================================
// One-Time Load-Time GPU Repack Kernels
// ============================================================================

__global__ void repack_q4_K_kernel(const block_q4_K * __restrict__ src, marlin_tile_q4_K * __restrict__ dst, int64_t n_tiles_k, int64_t n_tiles_m) {
    const int64_t tk = blockIdx.x;
    const int64_t tm = blockIdx.y;
    const int     lane = threadIdx.x;
    if (tk >= n_tiles_k || tm >= n_tiles_m) return;

    marlin_tile_q4_K & out = dst[tm * n_tiles_k + tk];
    if (lane < 16) {
        const block_q4_K & b = src[(tm * 16 + lane) * n_tiles_k + tk];
        out.dm[lane] = b.dm;
        uint8_t * dst_sc = reinterpret_cast<uint8_t *>(&out.scales[lane * 3]);
        for (int i = 0; i < 12; ++i) dst_sc[i] = b.scales[i];
    }

    const int group = lane >> 2;
    const block_q4_K & b0 = src[(tm * 16 + group) * n_tiles_k + tk];
    const block_q4_K & b1 = src[(tm * 16 + group + 8) * n_tiles_k + tk];
    for (int sb = 0; sb < 8; ++sb) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            const int k = marlin_lane_k(sb, lane, idx);
            w0 |= uint32_t(extract_q4_K_nibble(b0, k)) << (idx * 4);
            w1 |= uint32_t(extract_q4_K_nibble(b1, k)) << (idx * 4);
        }
        out.qs[sb * 32 + lane] = make_uint2(w0, w1);
    }
}

__global__ void repack_q5_K_kernel(const block_q5_K * __restrict__ src, marlin_tile_q5_K * __restrict__ dst, int64_t n_tiles_k, int64_t n_tiles_m) {
    const int64_t tk = blockIdx.x;
    const int64_t tm = blockIdx.y;
    const int     lane = threadIdx.x;
    if (tk >= n_tiles_k || tm >= n_tiles_m) return;

    marlin_tile_q5_K & out = dst[tm * n_tiles_k + tk];
    if (lane < 16) {
        const block_q5_K & b = src[(tm * 16 + lane) * n_tiles_k + tk];
        out.dm[lane] = b.dm;
        uint8_t * dst_sc = reinterpret_cast<uint8_t *>(&out.scales[lane * 3]);
        for (int i = 0; i < 12; ++i) dst_sc[i] = b.scales[i];
    }

    const int group = lane >> 2;
    const block_q5_K & b0 = src[(tm * 16 + group) * n_tiles_k + tk];
    const block_q5_K & b1 = src[(tm * 16 + group + 8) * n_tiles_k + tk];
    for (int sb = 0; sb < 8; ++sb) {
        uint32_t w0 = 0, w1 = 0;
        uint16_t h0 = 0, h1 = 0;
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            const int k = marlin_lane_k(sb, lane, idx);
            w0 |= uint32_t(extract_q5_K_low(b0, k))  << (idx * 4);
            w1 |= uint32_t(extract_q5_K_low(b1, k))  << (idx * 4);
            h0 |= uint16_t(extract_q5_K_high(b0, k)) << idx;
            h1 |= uint16_t(extract_q5_K_high(b1, k)) << idx;
        }
        out.qs[sb * 32 + lane] = make_uint2(w0, w1);
        out.qh[sb * 32 + lane] = h0 | (h1 << 8);
    }
}

__global__ void repack_iq4_xs_kernel(const block_iq4_xs * __restrict__ src, marlin_tile_iq4_xs * __restrict__ dst, int64_t n_tiles_k, int64_t n_tiles_m) {
    const int64_t tk = blockIdx.x;
    const int64_t tm = blockIdx.y;
    const int     lane = threadIdx.x;
    if (tk >= n_tiles_k || tm >= n_tiles_m) return;

    marlin_tile_iq4_xs & out = dst[tm * n_tiles_k + tk];
    if (lane < 16) {
        const block_iq4_xs & b = src[(tm * 16 + lane) * n_tiles_k + tk];
        out.d[lane]        = b.d;
        out.scales_h[lane] = b.scales_h;
        uint32_t sl = 0;
        memcpy(&sl, b.scales_l, 4);
        out.scales_l[lane] = sl;
    }

    const int group = lane >> 2;
    const block_iq4_xs & b0 = src[(tm * 16 + group) * n_tiles_k + tk];
    const block_iq4_xs & b1 = src[(tm * 16 + group + 8) * n_tiles_k + tk];
    for (int sb = 0; sb < 8; ++sb) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            const int k = marlin_lane_k(sb, lane, idx);
            w0 |= uint32_t(extract_iq4_xs_nibble(b0, k)) << (idx * 4);
            w1 |= uint32_t(extract_iq4_xs_nibble(b1, k)) << (idx * 4);
        }
        out.qs[sb * 32 + lane] = make_uint2(w0, w1);
    }
}

__global__ void repack_q6_K_kernel(const block_q6_K * __restrict__ src, marlin_tile_q6_K * __restrict__ dst, int64_t n_tiles_k, int64_t n_tiles_m) {
    const int64_t tk = blockIdx.x;
    const int64_t tm = blockIdx.y;
    const int     lane = threadIdx.x;
    if (tk >= n_tiles_k || tm >= n_tiles_m) return;

    marlin_tile_q6_K & out = dst[tm * n_tiles_k + tk];
    if (lane < 16) {
        const block_q6_K & b = src[(tm * 16 + lane) * n_tiles_k + tk];
        out.d[lane] = b.d;
        uint4 sc;
        memcpy(&sc, b.scales, 16);
        out.scales[lane] = sc;
    }

    const int group = lane >> 2;
    const block_q6_K & b0 = src[(tm * 16 + group) * n_tiles_k + tk];
    const block_q6_K & b1 = src[(tm * 16 + group + 8) * n_tiles_k + tk];
    for (int sb = 0; sb < 8; ++sb) {
        uint32_t l0 = 0, l1 = 0, h01 = 0;
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            const int k = marlin_lane_k(sb, lane, idx);
            uint8_t lo0, hi0, lo1, hi1;
            extract_q6_K_parts(b0, k, lo0, hi0);
            extract_q6_K_parts(b1, k, lo1, hi1);
            l0  |= uint32_t(lo0) << (idx * 4);
            l1  |= uint32_t(lo1) << (idx * 4);
            h01 |= (uint32_t(hi0) << (idx * 2)) | (uint32_t(hi1) << (16 + idx * 2));
        }
        out.ql[sb * 32 + lane] = make_uint2(l0, l1);
        out.qh[sb * 32 + lane] = h01;
    }
}

__global__ void repack_q8_0_kernel(const block_q8_0 * __restrict__ src, marlin_tile_q8_0 * __restrict__ dst, int64_t n_tiles_k, int64_t n_tiles_m) {
    const int64_t tk = blockIdx.x;
    const int64_t tm = blockIdx.y;
    const int     lane = threadIdx.x;
    if (tk >= n_tiles_k || tm >= n_tiles_m) return;

    const int64_t row_blocks_stride = n_tiles_k * 8;
    marlin_tile_q8_0 & out = dst[tm * n_tiles_k + tk];
    if (lane < 16) {
        const block_q8_0 * rb = src + (tm * 16 + lane) * row_blocks_stride + tk * 8;
        for (int sb = 0; sb < 8; ++sb) out.d[lane][sb] = rb[sb].d;
    }

    const int group = lane >> 2;
    const block_q8_0 * rb0 = src + (tm * 16 + group) * row_blocks_stride + tk * 8;
    const block_q8_0 * rb1 = src + (tm * 16 + group + 8) * row_blocks_stride + tk * 8;
    for (int sb = 0; sb < 8; ++sb) {
        uint32_t w0_lo = 0, w0_hi = 0, w1_lo = 0, w1_hi = 0;
#pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const int k_lo = marlin_lane_k(sb, lane, idx);
            const int k_hi = marlin_lane_k(sb, lane, idx + 4);
            w0_lo |= uint32_t(extract_q8_0_byte(rb0, k_lo)) << (idx * 8);
            w0_hi |= uint32_t(extract_q8_0_byte(rb0, k_hi)) << (idx * 8);
            w1_lo |= uint32_t(extract_q8_0_byte(rb1, k_lo)) << (idx * 8);
            w1_hi |= uint32_t(extract_q8_0_byte(rb1, k_hi)) << (idx * 8);
        }
        out.qs[sb * 32 + lane] = make_uint4(w0_lo, w0_hi, w1_lo, w1_hi);
    }
}

__global__ void repack_q4_0_kernel(const block_q4_0 * __restrict__ src, marlin_tile_q4_0 * __restrict__ dst, int64_t n_tiles_k, int64_t n_tiles_m) {
    const int64_t tk = blockIdx.x;
    const int64_t tm = blockIdx.y;
    const int     lane = threadIdx.x;
    if (tk >= n_tiles_k || tm >= n_tiles_m) return;

    const int64_t row_blocks_stride = n_tiles_k * 8;
    marlin_tile_q4_0 & out = dst[tm * n_tiles_k + tk];
    if (lane < 16) {
        const block_q4_0 * rb = src + (tm * 16 + lane) * row_blocks_stride + tk * 8;
        for (int sb = 0; sb < 8; ++sb) out.d[lane][sb] = rb[sb].d;
    }

    const int group = lane >> 2;
    const block_q4_0 * rb0 = src + (tm * 16 + group) * row_blocks_stride + tk * 8;
    const block_q4_0 * rb1 = src + (tm * 16 + group + 8) * row_blocks_stride + tk * 8;
    for (int sb = 0; sb < 8; ++sb) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            const int k = marlin_lane_k(sb, lane, idx);
            w0 |= uint32_t(extract_q4_0_nibble(rb0, k)) << (idx * 4);
            w1 |= uint32_t(extract_q4_0_nibble(rb1, k)) << (idx * 4);
        }
        out.qs[sb * 32 + lane] = make_uint2(w0, w1);
    }
}

// ============================================================================
// Sync-Free K-Split Ampere+ Tensor Core mma.sync.m16n8k16 GEMM/GEMV Kernel
// 4 warps/CTA cooperate on 16 output rows (splitting K by 4), zero __syncthreads
// inside the K loop, hoisted tile headers, warp-shuffle LUT for IQ4_XS!
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_f16(
        float & d0, float & d1, float & d2, float & d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED(d0); GGML_UNUSED(d1); GGML_UNUSED(d2); GGML_UNUSED(d3);
    GGML_UNUSED(a0); GGML_UNUSED(a1); GGML_UNUSED(a2); GGML_UNUSED(a3);
    GGML_UNUSED(b0); GGML_UNUSED(b1);
#endif
}

__device__ __forceinline__ half2 u16x2_to_h2(uint32_t lo_hi, float bias_sub) {
    const uint32_t bits = lo_hi | 0x64006400u;
    const half2 h = *reinterpret_cast<const half2 *>(&bits);
    return __hsub2(h, __float2half2_rn(bias_sub));
}

__device__ __forceinline__ uint32_t h2_to_u32(half2 h) {
    return *reinterpret_cast<const uint32_t *>(&h);
}

// Decode K-quant 6-bit scale & min from 3 hoisted uint32 registers (0 global memory traffic!)
__device__ __forceinline__ void unpack_k4_sc_mn_reg(int j, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t & sc, uint32_t & mn) {
    if (j < 4) {
        const int sh = j * 8;
        sc = (r0 >> sh) & 63u;
        mn = (r1 >> sh) & 63u;
    } else {
        const int sh = (j - 4) * 8;
        const uint32_t b = (r2 >> sh) & 0xFFu;
        sc = (b & 0xFu) | ((((r0 >> sh) >> 6) & 3u) << 4);
        mn = (b >> 4)   | ((((r1 >> sh) >> 6) & 3u) << 4);
    }
}

__device__ __forceinline__ float init_iq4nl_lane_val(int lane) {
    constexpr int8_t tbl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    return (float) tbl[lane & 15];
}

// Process one complete [16 x 256] tile for N_TILES_8 (1 or 2) n8-tiles, loading X directly via __ldg (L1/L2 hot!)
template <ggml_type TYPE, int N_TILES_8>
__device__ __forceinline__ void marlin_exec_tile(
        const void  * __restrict__ tile_ptr,
        const float * __restrict__ d_x,
        int64_t K, int64_t N, int64_t n0, int64_t k_tile_base,
        int lane, float iq4_lut_reg,
        float c0[N_TILES_8], float c1[N_TILES_8], float c2[N_TILES_8], float c3[N_TILES_8]);

// Helper: load B fragment for one 32-element subblock directly from L1/L2 via __ldg
template <int N_TILES_8>
struct GlobalBLoader {
    const float * __restrict__ d_x;
    int64_t K, N, n0, k_tile_base;

    __device__ __forceinline__ void load(
            int sb, int group, int tid,
            uint32_t b0[N_TILES_8], uint32_t b1[N_TILES_8], uint32_t b2[N_TILES_8], uint32_t b3[N_TILES_8]) const {
        const int64_t k_sb_base = k_tile_base + sb * 32;
#pragma unroll
        for (int nt = 0; nt < N_TILES_8; ++nt) {
            const int64_t n_glob = n0 + nt * 8 + group;
            if (n_glob < N) {
                const float * xp = d_x + n_glob * K + k_sb_base + tid * 2;
                const float2 f0 = __ldg(reinterpret_cast<const float2 *>(xp));
                const float2 f1 = __ldg(reinterpret_cast<const float2 *>(xp + 8));
                const float2 f2 = __ldg(reinterpret_cast<const float2 *>(xp + 16));
                const float2 f3 = __ldg(reinterpret_cast<const float2 *>(xp + 24));
                b0[nt] = h2_to_u32(__float22half2_rn(f0));
                b1[nt] = h2_to_u32(__float22half2_rn(f1));
                b2[nt] = h2_to_u32(__float22half2_rn(f2));
                b3[nt] = h2_to_u32(__float22half2_rn(f3));
            } else {
                b0[nt] = 0u; b1[nt] = 0u; b2[nt] = 0u; b3[nt] = 0u;
            }
        }
    }
};

// Bank-conflict-free SMEM B loader: s_b[N_TILES_8 * 8][264] (stride 264 half = 132 u32 -> 0% bank conflicts!)
static constexpr int MARLIN_SB_STRIDE = 264;

template <int N_TILES_8>
struct SmemBLoader {
    const half (*s_b)[MARLIN_SB_STRIDE];

    __device__ __forceinline__ void load(
            int sb, int group, int tid,
            uint32_t b0[N_TILES_8], uint32_t b1[N_TILES_8], uint32_t b2[N_TILES_8], uint32_t b3[N_TILES_8]) const {
        const int k_off = sb * 32 + tid * 2;
#pragma unroll
        for (int nt = 0; nt < N_TILES_8; ++nt) {
            const half * sp = &s_b[nt * 8 + group][k_off];
            b0[nt] = *reinterpret_cast<const uint32_t *>(sp);
            b1[nt] = *reinterpret_cast<const uint32_t *>(sp + 8);
            b2[nt] = *reinterpret_cast<const uint32_t *>(sp + 16);
            b3[nt] = *reinterpret_cast<const uint32_t *>(sp + 24);
        }
    }
};

// Cooperatively load [N_TILES_8 * 8 x 256] FP32 -> FP16 tile from d_x (32B LDG.256 on Blackwell sm_100+ when 32B aligned, 16B float4 otherwise)
template <int N_TILES_8>
__device__ __forceinline__ void load_x_tile_to_smem(
        const float * __restrict__ d_x, int64_t K, int64_t N, int64_t n0, int64_t k_base,
        half s_b[N_TILES_8 * 8][MARLIN_SB_STRIDE], int tid_linear, bool first_tile) {
    const int n_rem    = (int) (N - n0);
    const int n_active = n_rem < (N_TILES_8 * 8) ? (n_rem > 0 ? n_rem : 0) : (N_TILES_8 * 8);
    const int r_limit  = first_tile ? (N_TILES_8 * 8) : n_active;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (((reinterpret_cast<uintptr_t>(d_x) & 31) == 0) && ((K & 7) == 0)) {
        const int col_k8   = tid_linear & 31; // 0..31 -> 32 * 8 = 256 floats
        const int row_base = tid_linear >> 5; // 0..3
        const int k_off    = col_k8 * 8;
#pragma unroll
        for (int r = row_base; r < N_TILES_8 * 8; r += 4) {
            if (r >= r_limit) break;
            uint4 packed;
            if (r < n_active) {
                const u32x8_t u = ggml_cuda_ldg_256(d_x + (n0 + r) * K + k_base + k_off);
                float f[8];
                memcpy(f, &u, 32);
                packed.x = h2_to_u32(__float22half2_rn(make_float2(f[0], f[1])));
                packed.y = h2_to_u32(__float22half2_rn(make_float2(f[2], f[3])));
                packed.z = h2_to_u32(__float22half2_rn(make_float2(f[4], f[5])));
                packed.w = h2_to_u32(__float22half2_rn(make_float2(f[6], f[7])));
            } else {
                packed = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4 *>(&s_b[r][k_off]) = packed;
        }
        return;
    }
#endif

    const int col_k4   = tid_linear & 63; // 0..63 -> 64 float4s = 256 floats
    const int row_base = tid_linear >> 6; // 0 or 1
    const int k_off    = col_k4 * 4;
#pragma unroll
    for (int r = row_base; r < N_TILES_8 * 8; r += 2) {
        if (r >= r_limit) break;
        uint2 packed;
        if (r < n_active) {
            const float4 v = __ldg(reinterpret_cast<const float4 *>(d_x + (n0 + r) * K + k_base + k_off));
            packed.x = h2_to_u32(__float22half2_rn(make_float2(v.x, v.y)));
            packed.y = h2_to_u32(__float22half2_rn(make_float2(v.z, v.w)));
        } else {
            packed = make_uint2(0u, 0u);
        }
        *reinterpret_cast<uint2 *>(&s_b[r][k_off]) = packed;
    }
}

template <int N_TILES_8>
__device__ __forceinline__ void fire_mma_pair(
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t a4, uint32_t a5, uint32_t a6, uint32_t a7,
        const uint32_t b0[N_TILES_8], const uint32_t b1[N_TILES_8],
        const uint32_t b2[N_TILES_8], const uint32_t b3[N_TILES_8],
        float c0[N_TILES_8], float c1[N_TILES_8], float c2[N_TILES_8], float c3[N_TILES_8]) {
#pragma unroll
    for (int nt = 0; nt < N_TILES_8; ++nt) {
        mma_m16n8k16_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0[nt], b1[nt]);
        mma_m16n8k16_f16(c0[nt], c1[nt], c2[nt], c3[nt], a4, a5, a6, a7, b2[nt], b3[nt]);
    }
}

template <int N_TILES_8, typename BLoader>
__device__ __forceinline__ void exec_tile_q4_K(
        const marlin_tile_q4_K * __restrict__ tile, const BLoader & b_loader,
        int lane, float c0[N_TILES_8], float c1[N_TILES_8], float c2[N_TILES_8], float c3[N_TILES_8]) {
    const int m0 = lane >> 2;
    const int m1 = m0 + 8;
    const int tid = lane & 3;

    // Hoist ALL header loads ONCE per 256-elem tile!
    const float2 dm0 = __half22float2(__ldg(&tile->dm[m0]));
    const float2 dm1 = __half22float2(__ldg(&tile->dm[m1]));
    const uint32_t r0_0 = __ldg(&tile->scales[m0 * 3 + 0]);
    const uint32_t r0_1 = __ldg(&tile->scales[m0 * 3 + 1]);
    const uint32_t r0_2 = __ldg(&tile->scales[m0 * 3 + 2]);
    const uint32_t r1_0 = __ldg(&tile->scales[m1 * 3 + 0]);
    const uint32_t r1_1 = __ldg(&tile->scales[m1 * 3 + 1]);
    const uint32_t r1_2 = __ldg(&tile->scales[m1 * 3 + 2]);

#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        uint32_t sc0, mn0, sc1, mn1;
        unpack_k4_sc_mn_reg(sb, r0_0, r0_1, r0_2, sc0, mn0);
        unpack_k4_sc_mn_reg(sb, r1_0, r1_1, r1_2, sc1, mn1);
        const half2 s0 = __float2half2_rn(dm0.x * (float) sc0);
        const half2 z0 = __float2half2_rn(-dm0.y * (float) mn0);
        const half2 s1 = __float2half2_rn(dm1.x * (float) sc1);
        const half2 z1 = __float2half2_rn(-dm1.y * (float) mn1);

        const uint2 qw = __ldcs(&tile->qs[sb * 32 + lane]);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        auto unpack4 = [](uint32_t w, half2 s, half2 z, uint32_t & u0, uint32_t & u1, uint32_t & u2, uint32_t & u3) {
            u0 = h2_to_u32(__hfma2(u16x2_to_h2((w & 0xFu) | ((w & 0xF0u) << 12), 1024.0f), s, z));
            u1 = h2_to_u32(__hfma2(u16x2_to_h2(((w >> 8) & 0xFu) | (((w >> 12) & 0xFu) << 16), 1024.0f), s, z));
            u2 = h2_to_u32(__hfma2(u16x2_to_h2(((w >> 16) & 0xFu) | (((w >> 20) & 0xFu) << 16), 1024.0f), s, z));
            u3 = h2_to_u32(__hfma2(u16x2_to_h2(((w >> 24) & 0xFu) | (((w >> 28) & 0xFu) << 16), 1024.0f), s, z));
        };
        unpack4(qw.x, s0, z0, a0, a2, a4, a6);
        unpack4(qw.y, s1, z1, a1, a3, a5, a7);

        uint32_t b0[N_TILES_8], b1[N_TILES_8], b2[N_TILES_8], b3[N_TILES_8];
        b_loader.load(sb, m0, tid, b0, b1, b2, b3);
        fire_mma_pair<N_TILES_8>(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, c0, c1, c2, c3);
    }
}

template <int N_TILES_8, typename BLoader>
__device__ __forceinline__ void exec_tile_q5_K(
        const marlin_tile_q5_K * __restrict__ tile, const BLoader & b_loader,
        int lane, float c0[N_TILES_8], float c1[N_TILES_8], float c2[N_TILES_8], float c3[N_TILES_8]) {
    const int m0 = lane >> 2;
    const int m1 = m0 + 8;
    const int tid = lane & 3;

    const float2 dm0 = __half22float2(__ldg(&tile->dm[m0]));
    const float2 dm1 = __half22float2(__ldg(&tile->dm[m1]));
    const uint32_t r0_0 = __ldg(&tile->scales[m0 * 3 + 0]);
    const uint32_t r0_1 = __ldg(&tile->scales[m0 * 3 + 1]);
    const uint32_t r0_2 = __ldg(&tile->scales[m0 * 3 + 2]);
    const uint32_t r1_0 = __ldg(&tile->scales[m1 * 3 + 0]);
    const uint32_t r1_1 = __ldg(&tile->scales[m1 * 3 + 1]);
    const uint32_t r1_2 = __ldg(&tile->scales[m1 * 3 + 2]);

#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        uint32_t sc0, mn0, sc1, mn1;
        unpack_k4_sc_mn_reg(sb, r0_0, r0_1, r0_2, sc0, mn0);
        unpack_k4_sc_mn_reg(sb, r1_0, r1_1, r1_2, sc1, mn1);
        const half2 s0 = __float2half2_rn(dm0.x * (float) sc0);
        const half2 z0 = __float2half2_rn(-dm0.y * (float) mn0);
        const half2 s1 = __float2half2_rn(dm1.x * (float) sc1);
        const half2 z1 = __float2half2_rn(-dm1.y * (float) mn1);

        const uint2    qw  = __ldcs(&tile->qs[sb * 32 + lane]);
        const uint16_t qhb = __ldcs(&tile->qh[sb * 32 + lane]);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        auto unpack5 = [](uint32_t w, uint32_t hb, half2 s, half2 z, uint32_t & u0, uint32_t & u1, uint32_t & u2, uint32_t & u3) {
            auto pair5 = [&](int idx_lo) -> uint32_t {
                const uint32_t v0 = ((w >> (idx_lo * 4)) & 0xFu) | (((hb >> idx_lo) & 1u) << 4);
                const uint32_t v1 = ((w >> ((idx_lo + 1) * 4)) & 0xFu) | (((hb >> (idx_lo + 1)) & 1u) << 4);
                return h2_to_u32(__hfma2(u16x2_to_h2(v0 | (v1 << 16), 1024.0f), s, z));
            };
            u0 = pair5(0); u1 = pair5(2); u2 = pair5(4); u3 = pair5(6);
        };
        unpack5(qw.x, qhb & 0xFFu, s0, z0, a0, a2, a4, a6);
        unpack5(qw.y, qhb >> 8,    s1, z1, a1, a3, a5, a7);

        uint32_t b0[N_TILES_8], b1[N_TILES_8], b2[N_TILES_8], b3[N_TILES_8];
        b_loader.load(sb, m0, tid, b0, b1, b2, b3);
        fire_mma_pair<N_TILES_8>(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, c0, c1, c2, c3);
    }
}

template <int N_TILES_8, typename BLoader>
__device__ __forceinline__ void exec_tile_iq4_xs(
        const marlin_tile_iq4_xs * __restrict__ tile, const BLoader & b_loader,
        int lane, float iq4_lut_reg,
        float c0[N_TILES_8], float c1[N_TILES_8], float c2[N_TILES_8], float c3[N_TILES_8]) {
    const int m0 = lane >> 2;
    const int m1 = m0 + 8;
    const int tid = lane & 3;

    const float    d0  = __half2float(__ldg(&tile->d[m0]));
    const float    d1  = __half2float(__ldg(&tile->d[m1]));
    const uint32_t sh0 = __ldg(&tile->scales_h[m0]);
    const uint32_t sh1 = __ldg(&tile->scales_h[m1]);
    const uint32_t sl0 = __ldg(&tile->scales_l[m0]);
    const uint32_t sl1 = __ldg(&tile->scales_l[m1]);

#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        const int ls0 = (int) (((sl0 >> (sb * 4)) & 0xFu) | (((sh0 >> (sb * 2)) & 3u) << 4)) - 32;
        const int ls1 = (int) (((sl1 >> (sb * 4)) & 0xFu) | (((sh1 >> (sb * 2)) & 3u) << 4)) - 32;
        const half2 s0 = __float2half2_rn(d0 * (float) ls0);
        const half2 s1 = __float2half2_rn(d1 * (float) ls1);

        const uint2 qw = __ldcs(&tile->qs[sb * 32 + lane]);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        // Warp-shuffle LUT: ZERO constant-cache serialization!
        auto unpack_iq4 = [&](uint32_t w, half2 s, uint32_t & u0, uint32_t & u1, uint32_t & u2, uint32_t & u3) {
            auto pair_iq = [&](int shift) -> uint32_t {
                const float v0 = __shfl_sync(0xffffffff, iq4_lut_reg, (w >> shift) & 0xFu, 16);
                const float v1 = __shfl_sync(0xffffffff, iq4_lut_reg, (w >> (shift + 4)) & 0xFu, 16);
                return h2_to_u32(__hmul2(__floats2half2_rn(v0, v1), s));
            };
            u0 = pair_iq(0); u1 = pair_iq(8); u2 = pair_iq(16); u3 = pair_iq(24);
        };
        unpack_iq4(qw.x, s0, a0, a2, a4, a6);
        unpack_iq4(qw.y, s1, a1, a3, a5, a7);

        uint32_t b0[N_TILES_8], b1[N_TILES_8], b2[N_TILES_8], b3[N_TILES_8];
        b_loader.load(sb, m0, tid, b0, b1, b2, b3);
        fire_mma_pair<N_TILES_8>(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, c0, c1, c2, c3);
    }
}

template <int N_TILES_8, typename BLoader>
__device__ __forceinline__ void exec_tile_q6_K(
        const marlin_tile_q6_K * __restrict__ tile, const BLoader & b_loader,
        int lane, float c0[N_TILES_8], float c1[N_TILES_8], float c2[N_TILES_8], float c3[N_TILES_8]) {
    const int m0 = lane >> 2;
    const int m1 = m0 + 8;
    const int tid = lane & 3;

    const float d0 = __half2float(__ldg(&tile->d[m0]));
    const float d1 = __half2float(__ldg(&tile->d[m1]));
    const uint4 sc0_u4 = __ldg(&tile->scales[m0]);
    const uint4 sc1_u4 = __ldg(&tile->scales[m1]);
    const int8_t * sc0_b = reinterpret_cast<const int8_t *>(&sc0_u4);
    const int8_t * sc1_b = reinterpret_cast<const int8_t *>(&sc1_u4);

#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        const half2 s0_lo = __float2half2_rn(d0 * (float) sc0_b[sb * 2]);
        const half2 s0_hi = __float2half2_rn(d0 * (float) sc0_b[sb * 2 + 1]);
        const half2 s1_lo = __float2half2_rn(d1 * (float) sc1_b[sb * 2]);
        const half2 s1_hi = __float2half2_rn(d1 * (float) sc1_b[sb * 2 + 1]);

        const uint2    ql = __ldcs(&tile->ql[sb * 32 + lane]);
        const uint32_t qh = __ldcs(&tile->qh[sb * 32 + lane]);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        auto unpack6 = [](uint32_t w, uint32_t h16, half2 s_lo, half2 s_hi, uint32_t & u0, uint32_t & u1, uint32_t & u2, uint32_t & u3) {
            auto pair6 = [&](int idx_lo, half2 s) -> uint32_t {
                const uint32_t v0 = ((w >> (idx_lo * 4)) & 0xFu) | (((h16 >> (idx_lo * 2)) & 3u) << 4);
                const uint32_t v1 = ((w >> ((idx_lo + 1) * 4)) & 0xFu) | (((h16 >> ((idx_lo + 1) * 2)) & 3u) << 4);
                return h2_to_u32(__hmul2(u16x2_to_h2(v0 | (v1 << 16), 1056.0f), s));
            };
            u0 = pair6(0, s_lo); u1 = pair6(2, s_lo); u2 = pair6(4, s_hi); u3 = pair6(6, s_hi);
        };
        unpack6(ql.x, qh & 0xFFFFu, s0_lo, s0_hi, a0, a2, a4, a6);
        unpack6(ql.y, qh >> 16,     s1_lo, s1_hi, a1, a3, a5, a7);

        uint32_t b0[N_TILES_8], b1[N_TILES_8], b2[N_TILES_8], b3[N_TILES_8];
        b_loader.load(sb, m0, tid, b0, b1, b2, b3);
        fire_mma_pair<N_TILES_8>(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, c0, c1, c2, c3);
    }
}

template <int N_TILES_8, typename BLoader>
__device__ __forceinline__ void exec_tile_q8_0(
        const marlin_tile_q8_0 * __restrict__ tile, const BLoader & b_loader,
        int lane, float c0[N_TILES_8], float c1[N_TILES_8], float c2[N_TILES_8], float c3[N_TILES_8]) {
    const int m0 = lane >> 2;
    const int m1 = m0 + 8;
    const int tid = lane & 3;

    const uint4 d0_u4 = __ldg(reinterpret_cast<const uint4 *>(&tile->d[m0][0]));
    const uint4 d1_u4 = __ldg(reinterpret_cast<const uint4 *>(&tile->d[m1][0]));
    const half * d0_h = reinterpret_cast<const half *>(&d0_u4);
    const half * d1_h = reinterpret_cast<const half *>(&d1_u4);

#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        const half2 s0 = __half2half2(d0_h[sb]);
        const half2 s1 = __half2half2(d1_h[sb]);
        const uint4 qw = __ldcs(&tile->qs[sb * 32 + lane]);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        auto unpack8 = [](uint32_t lo4, uint32_t hi4, half2 s, uint32_t & u0, uint32_t & u1, uint32_t & u2, uint32_t & u3) {
            auto pair8 = [&](uint32_t w, int shift) -> uint32_t {
                const uint32_t b0 = ((w >> shift) & 0xFFu) ^ 0x80u;
                const uint32_t b1 = ((w >> (shift + 8)) & 0xFFu) ^ 0x80u;
                return h2_to_u32(__hmul2(u16x2_to_h2(b0 | (b1 << 16), 1152.0f), s));
            };
            u0 = pair8(lo4, 0); u1 = pair8(lo4, 16); u2 = pair8(hi4, 0); u3 = pair8(hi4, 16);
        };
        unpack8(qw.x, qw.y, s0, a0, a2, a4, a6);
        unpack8(qw.z, qw.w, s1, a1, a3, a5, a7);

        uint32_t b0[N_TILES_8], b1[N_TILES_8], b2[N_TILES_8], b3[N_TILES_8];
        b_loader.load(sb, m0, tid, b0, b1, b2, b3);
        fire_mma_pair<N_TILES_8>(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, c0, c1, c2, c3);
    }
}

template <int N_TILES_8, typename BLoader>
__device__ __forceinline__ void exec_tile_q4_0(
        const marlin_tile_q4_0 * __restrict__ tile, const BLoader & b_loader,
        int lane, float c0[N_TILES_8], float c1[N_TILES_8], float c2[N_TILES_8], float c3[N_TILES_8]) {
    const int m0 = lane >> 2;
    const int m1 = m0 + 8;
    const int tid = lane & 3;

    const uint4 d0_u4 = __ldg(reinterpret_cast<const uint4 *>(&tile->d[m0][0]));
    const uint4 d1_u4 = __ldg(reinterpret_cast<const uint4 *>(&tile->d[m1][0]));
    const half * d0_h = reinterpret_cast<const half *>(&d0_u4);
    const half * d1_h = reinterpret_cast<const half *>(&d1_u4);

#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        const half2 s0 = __half2half2(d0_h[sb]);
        const half2 s1 = __half2half2(d1_h[sb]);
        const uint2 qw = __ldcs(&tile->qs[sb * 32 + lane]);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        auto unpack4 = [](uint32_t w, half2 s, uint32_t & u0, uint32_t & u1, uint32_t & u2, uint32_t & u3) {
            u0 = h2_to_u32(__hmul2(u16x2_to_h2((w & 0xFu) | ((w & 0xF0u) << 12), 1032.0f), s));
            u1 = h2_to_u32(__hmul2(u16x2_to_h2(((w >> 8) & 0xFu) | (((w >> 12) & 0xFu) << 16), 1032.0f), s));
            u2 = h2_to_u32(__hmul2(u16x2_to_h2(((w >> 16) & 0xFu) | (((w >> 20) & 0xFu) << 16), 1032.0f), s));
            u3 = h2_to_u32(__hmul2(u16x2_to_h2(((w >> 24) & 0xFu) | (((w >> 28) & 0xFu) << 16), 1032.0f), s));
        };
        unpack4(qw.x, s0, a0, a2, a4, a6);
        unpack4(qw.y, s1, a1, a3, a5, a7);

        uint32_t b0[N_TILES_8], b1[N_TILES_8], b2[N_TILES_8], b3[N_TILES_8];
        b_loader.load(sb, m0, tid, b0, b1, b2, b3);
        fire_mma_pair<N_TILES_8>(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, c0, c1, c2, c3);
    }
}

template <ggml_type TYPE> struct marlin_tile_traits;
template <> struct marlin_tile_traits<GGML_TYPE_Q4_K>   { using tile_t = marlin_tile_q4_K; };
template <> struct marlin_tile_traits<GGML_TYPE_Q5_K>   { using tile_t = marlin_tile_q5_K; };
template <> struct marlin_tile_traits<GGML_TYPE_IQ4_XS> { using tile_t = marlin_tile_iq4_xs; };
template <> struct marlin_tile_traits<GGML_TYPE_Q6_K>   { using tile_t = marlin_tile_q6_K; };
template <> struct marlin_tile_traits<GGML_TYPE_Q8_0>   { using tile_t = marlin_tile_q8_0; };
template <> struct marlin_tile_traits<GGML_TYPE_Q4_0>   { using tile_t = marlin_tile_q4_0; };

template <ggml_type TYPE, int N_TILES_8, typename BLoader>
__device__ __forceinline__ void exec_tile_typed(
        const typename marlin_tile_traits<TYPE>::tile_t * __restrict__ tile,
        const BLoader & b_loader, int lane, float iq4_lut_reg,
        float c0[N_TILES_8], float c1[N_TILES_8], float c2[N_TILES_8], float c3[N_TILES_8]) {
    if constexpr (TYPE == GGML_TYPE_Q4_K) {
        exec_tile_q4_K<N_TILES_8>(tile, b_loader, lane, c0, c1, c2, c3);
    } else if constexpr (TYPE == GGML_TYPE_Q5_K) {
        exec_tile_q5_K<N_TILES_8>(tile, b_loader, lane, c0, c1, c2, c3);
    } else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
        exec_tile_iq4_xs<N_TILES_8>(tile, b_loader, lane, iq4_lut_reg, c0, c1, c2, c3);
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        exec_tile_q6_K<N_TILES_8>(tile, b_loader, lane, c0, c1, c2, c3);
    } else if constexpr (TYPE == GGML_TYPE_Q8_0) {
        exec_tile_q8_0<N_TILES_8>(tile, b_loader, lane, c0, c1, c2, c3);
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        exec_tile_q4_0<N_TILES_8>(tile, b_loader, lane, c0, c1, c2, c3);
    }
}

// 4 warps/CTA -> ALL 4 warps split K for the SAME 16 output rows (used for N==1 or small M < 3584)
template <ggml_type TYPE, int N_TILES_8>
__global__ void __launch_bounds__(128, 6)
marlin_gemm_ksplit_kernel(
        const void  * __restrict__ d_w,
        const float * __restrict__ d_x,
        float       * __restrict__ d_y,
        const float * __restrict__ d_res_add,
        int64_t K,
        int64_t M,
        int64_t N) {
    using tile_t = typename marlin_tile_traits<TYPE>::tile_t;

    const int warp_id = threadIdx.y; // 0..3 (K-split rank)
    const int lane    = threadIdx.x; // 0..31
    const int group   = lane >> 2;   // 0..7
    const int tid     = lane & 3;    // 0..3

    const int64_t tm        = blockIdx.x;
    const int64_t n0        = (int64_t) blockIdx.y * (N_TILES_8 * 8);
    const int64_t n_tiles_k = K / 256;

    float c0[N_TILES_8] = {0.0f}, c1[N_TILES_8] = {0.0f}, c2[N_TILES_8] = {0.0f}, c3[N_TILES_8] = {0.0f};
    float iq4_lut_reg = 0.0f;
    if constexpr (TYPE == GGML_TYPE_IQ4_XS) iq4_lut_reg = init_iq4nl_lane_val(lane);
    const tile_t * w_row = ((const tile_t *) d_w) + tm * n_tiles_k;

    for (int64_t tk = warp_id; tk < n_tiles_k; tk += 4) {
        GlobalBLoader<N_TILES_8> bl{d_x, K, N, n0, tk * 256};
        exec_tile_typed<TYPE, N_TILES_8>(w_row + tk, bl, lane, iq4_lut_reg, c0, c1, c2, c3);
    }

    __shared__ float s_red[4][N_TILES_8 * 4][32];
#pragma unroll
    for (int nt = 0; nt < N_TILES_8; ++nt) {
        s_red[warp_id][nt * 4 + 0][lane] = c0[nt];
        s_red[warp_id][nt * 4 + 1][lane] = c1[nt];
        s_red[warp_id][nt * 4 + 2][lane] = c2[nt];
        s_red[warp_id][nt * 4 + 3][lane] = c3[nt];
    }
    __syncthreads();

    if (warp_id == 0) {
        const int64_t row0 = tm * 16 + group;
        const int64_t row1 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < N_TILES_8; ++nt) {
            const float sum0 = s_red[0][nt * 4 + 0][lane] + s_red[1][nt * 4 + 0][lane] + s_red[2][nt * 4 + 0][lane] + s_red[3][nt * 4 + 0][lane];
            const float sum1 = s_red[0][nt * 4 + 1][lane] + s_red[1][nt * 4 + 1][lane] + s_red[2][nt * 4 + 1][lane] + s_red[3][nt * 4 + 1][lane];
            const float sum2 = s_red[0][nt * 4 + 2][lane] + s_red[1][nt * 4 + 2][lane] + s_red[2][nt * 4 + 2][lane] + s_red[3][nt * 4 + 2][lane];
            const float sum3 = s_red[0][nt * 4 + 3][lane] + s_red[1][nt * 4 + 3][lane] + s_red[2][nt * 4 + 3][lane] + s_red[3][nt * 4 + 3][lane];

            const int64_t col0 = n0 + nt * 8 + tid * 2;
            const int64_t col1 = col0 + 1;
            if (col0 < N) {
                const int64_t off0 = col0 * M + row0;
                const int64_t off1 = col0 * M + row1;
                d_y[off0] = d_res_add ? (sum0 + d_res_add[off0]) : sum0;
                d_y[off1] = d_res_add ? (sum2 + d_res_add[off1]) : sum2;
            }
            if (col1 < N) {
                const int64_t off0 = col1 * M + row0;
                const int64_t off1 = col1 * M + row1;
                d_y[off0] = d_res_add ? (sum1 + d_res_add[off0]) : sum1;
                d_y[off1] = d_res_add ? (sum3 + d_res_add[off1]) : sum3;
            }
        }
    }
}

// 64-row CTA with 100% coalesced float4 cooperative SMEM B tile (4x less X traffic, 0% bank conflicts!)
template <ggml_type TYPE, int N_TILES_8>
__global__ void __launch_bounds__(128, 6)
marlin_gemm_smem_b_kernel(
        const void  * __restrict__ d_w,
        const float * __restrict__ d_x,
        float       * __restrict__ d_y,
        const float * __restrict__ d_res_add,
        int64_t K,
        int64_t M,
        int64_t N) {
    using tile_t = typename marlin_tile_traits<TYPE>::tile_t;

    const int warp_id    = threadIdx.y; // 0..3 -> each warp owns 16 distinct output rows
    const int lane       = threadIdx.x; // 0..31
    const int tid_linear = warp_id * 32 + lane;
    const int group      = lane >> 2;
    const int tid        = lane & 3;

    const int64_t n_tiles_m = M / 16;
    const int64_t tm        = (int64_t) blockIdx.x * 4 + warp_id;
    const int64_t n0        = (int64_t) blockIdx.y * (N_TILES_8 * 8);
    const int64_t n_tiles_k = K / 256;

    __shared__ half s_b[2][N_TILES_8 * 8][MARLIN_SB_STRIDE];

    float c0[N_TILES_8] = {0.0f}, c1[N_TILES_8] = {0.0f}, c2[N_TILES_8] = {0.0f}, c3[N_TILES_8] = {0.0f};
    float iq4_lut_reg = 0.0f;
    if constexpr (TYPE == GGML_TYPE_IQ4_XS) iq4_lut_reg = init_iq4nl_lane_val(lane);

    const bool active_row = (tm < n_tiles_m);
    const tile_t * w_row = active_row ? (((const tile_t *) d_w) + tm * n_tiles_k) : nullptr;

    load_x_tile_to_smem<N_TILES_8>(d_x, K, N, n0, 0, s_b[0], tid_linear, true);
    __syncthreads();
    for (int64_t tk = 0; tk < n_tiles_k; ++tk) {
        const int cur_buf = (int) (tk & 1);
        const int nxt_buf = cur_buf ^ 1;
        if (tk + 1 < n_tiles_k) {
            load_x_tile_to_smem<N_TILES_8>(d_x, K, N, n0, (tk + 1) * 256, s_b[nxt_buf], tid_linear, tk == 0);
        }
        if (active_row) {
            SmemBLoader<N_TILES_8> smem_bl{s_b[cur_buf]};
            exec_tile_typed<TYPE, N_TILES_8>(w_row + tk, smem_bl, lane, iq4_lut_reg, c0, c1, c2, c3);
        }
        __syncthreads();
    }

    if (active_row) {
        const int64_t row0 = tm * 16 + group;
        const int64_t row1 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < N_TILES_8; ++nt) {
            const int64_t col0 = n0 + nt * 8 + tid * 2;
            const int64_t col1 = col0 + 1;
            if (col0 < N) {
                const int64_t off0 = col0 * M + row0;
                const int64_t off1 = col0 * M + row1;
                d_y[off0] = d_res_add ? (c0[nt] + d_res_add[off0]) : c0[nt];
                d_y[off1] = d_res_add ? (c2[nt] + d_res_add[off1]) : c2[nt];
            }
            if (col1 < N) {
                const int64_t off0 = col1 * M + row0;
                const int64_t off1 = col1 * M + row1;
                d_y[off0] = d_res_add ? (c1[nt] + d_res_add[off0]) : c1[nt];
                d_y[off1] = d_res_add ? (c3[nt] + d_res_add[off1]) : c3[nt];
            }
        }
    }
}

template <ggml_type TYPE>
static void launch_marlin_gemm_typed(
        const void * d_w, const float * d_x, float * d_y, const float * d_res_add,
        int64_t K, int64_t M, int64_t N, cudaStream_t stream) {
    dim3 block(32, 4, 1);
    const bool use_smem_b = (N >= 2 && M >= 1792);
    if (use_smem_b) {
        const uint32_t grid_m = (uint32_t) ((M / 16 + 3) / 4);
        if (N <= 8) {
            dim3 grid(grid_m, 1, 1);
            marlin_gemm_smem_b_kernel<TYPE, 1><<<grid, block, 0, stream>>>(d_w, d_x, d_y, d_res_add, K, M, N);
        } else {
            dim3 grid(grid_m, (uint32_t) ((N + 15) / 16), 1);
            marlin_gemm_smem_b_kernel<TYPE, 2><<<grid, block, 0, stream>>>(d_w, d_x, d_y, d_res_add, K, M, N);
        }
    } else {
        const uint32_t grid_m = (uint32_t) (M / 16);
        if (N <= 8) {
            dim3 grid(grid_m, 1, 1);
            marlin_gemm_ksplit_kernel<TYPE, 1><<<grid, block, 0, stream>>>(d_w, d_x, d_y, d_res_add, K, M, N);
        } else {
            dim3 grid(grid_m, (uint32_t) ((N + 15) / 16), 1);
            marlin_gemm_ksplit_kernel<TYPE, 2><<<grid, block, 0, stream>>>(d_w, d_x, d_y, d_res_add, K, M, N);
        }
    }
}

} // namespace

bool ggml_cuda_marlin_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}

static bool repack_marlin_slice(
        void * d_slice, ggml_type type, int64_t n_tiles_k, int64_t n_tiles_m,
        void * d_scratch, size_t nbytes, cudaStream_t stream) {
    dim3 grid((uint32_t) n_tiles_k, (uint32_t) n_tiles_m, 1);
    dim3 block(32, 1, 1);

    switch (type) {
        case GGML_TYPE_Q4_K:
            repack_q4_K_kernel<<<grid, block, 0, stream>>>((const block_q4_K *) d_slice, (marlin_tile_q4_K *) d_scratch, n_tiles_k, n_tiles_m);
            break;
        case GGML_TYPE_Q5_K:
            repack_q5_K_kernel<<<grid, block, 0, stream>>>((const block_q5_K *) d_slice, (marlin_tile_q5_K *) d_scratch, n_tiles_k, n_tiles_m);
            break;
        case GGML_TYPE_IQ4_XS:
            repack_iq4_xs_kernel<<<grid, block, 0, stream>>>((const block_iq4_xs *) d_slice, (marlin_tile_iq4_xs *) d_scratch, n_tiles_k, n_tiles_m);
            break;
        case GGML_TYPE_Q6_K:
            repack_q6_K_kernel<<<grid, block, 0, stream>>>((const block_q6_K *) d_slice, (marlin_tile_q6_K *) d_scratch, n_tiles_k, n_tiles_m);
            break;
        case GGML_TYPE_Q8_0:
            repack_q8_0_kernel<<<grid, block, 0, stream>>>((const block_q8_0 *) d_slice, (marlin_tile_q8_0 *) d_scratch, n_tiles_k, n_tiles_m);
            break;
        case GGML_TYPE_Q4_0:
            repack_q4_0_kernel<<<grid, block, 0, stream>>>((const block_q4_0 *) d_slice, (marlin_tile_q4_0 *) d_scratch, n_tiles_k, n_tiles_m);
            break;
        default:
            return false;
    }

    return cudaMemcpyAsync(d_slice, d_scratch, nbytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
}

bool ggml_cuda_marlin_repack_tensor_3d(
        int32_t   device_id,
        void    * d_weight,
        ggml_type type,
        int64_t   ne0,
        int64_t   ne1,
        int64_t   ne2,
        void   ** d_scratch_inout,
        size_t  * scratch_cap_inout) {
    if (!d_weight || device_id < 0 || ne2 <= 0 || !ggml_cuda_marlin_type_supported(type)) {
        return false;
    }
    if (ne0 <= 0 || ne1 <= 0 || (ne0 % 256) != 0 || (ne1 % 16) != 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device_id].cc;
    if (cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    const size_t slice_bytes = (size_t) ne1 * ggml_row_size(type, ne0);
    ggml_cuda_set_device(device_id);

    if (*scratch_cap_inout < slice_bytes) {
        if (*d_scratch_inout) {
            cudaFree(*d_scratch_inout);
            *d_scratch_inout = nullptr;
            *scratch_cap_inout = 0;
        }
        if (cudaMalloc(d_scratch_inout, slice_bytes) != cudaSuccess) {
            return false;
        }
        *scratch_cap_inout = slice_bytes;
    }

    const int64_t n_tiles_k = ne0 / 256;
    const int64_t n_tiles_m = ne1 / 16;

    for (int64_t e = 0; e < ne2; ++e) {
        void * d_slice = (char *) d_weight + (size_t) e * slice_bytes;
        if (!repack_marlin_slice(d_slice, type, n_tiles_k, n_tiles_m, *d_scratch_inout, slice_bytes, 0)) {
            return false;
        }
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        return false;
    }

    auto & reg = marlin_reg();
    std::lock_guard<std::mutex> lk(reg.mutex);
    reg.map[MarlinKey{device_id, d_weight}] = ggml_cuda_marlin_meta{type, device_id, ne0, ne1, ne2};
    return true;
}

bool ggml_cuda_marlin_repack_tensor(
        int32_t   device_id,
        void    * d_weight,
        ggml_type type,
        int64_t   ne0,
        int64_t   ne1,
        void   ** d_scratch_inout,
        size_t  * scratch_cap_inout) {
    return ggml_cuda_marlin_repack_tensor_3d(
        device_id, d_weight, type, ne0, ne1, 1, d_scratch_inout, scratch_cap_inout);
}

void ggml_cuda_marlin_free_scratch(int32_t device_id, void * d_scratch) {
    if (!d_scratch || device_id < 0) return;
    ggml_cuda_set_device(device_id);
    cudaFree(d_scratch);
}

void ggml_cuda_marlin_unregister_range(int32_t device_id, const void * base, size_t size) {
    if (!base || size == 0) return;
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    auto & reg = marlin_reg();
    std::lock_guard<std::mutex> lk(reg.mutex);
    for (auto it = reg.map.begin(); it != reg.map.end(); ) {
        const uintptr_t p = (uintptr_t) it->first.ptr;
        if (it->first.dev == device_id && p >= lo && p < hi) {
            it = reg.map.erase(it);
        } else {
            ++it;
        }
    }
}

void ggml_cuda_marlin_clear() {
    auto & reg = marlin_reg();
    std::lock_guard<std::mutex> lk(reg.mutex);
    reg.map.clear();
}

bool ggml_cuda_marlin_lookup(int32_t device_id, const void * data, ggml_cuda_marlin_meta * out) {
    if (!data) return false;
    auto & reg = marlin_reg();
    if (reg.map.empty()) return false;
    std::lock_guard<std::mutex> lk(reg.mutex);
    auto it = reg.map.find(MarlinKey{device_id, data});
    if (it == reg.map.end()) return false;
    if (out) *out = it->second;
    return true;
}

bool ggml_cuda_marlin_mul_mat_raw(
        int32_t       device_id,
        const void  * d_weight,
        ggml_type     type,
        const float * d_x,
        float       * d_y,
        int64_t       K,
        int64_t       M,
        int64_t       N,
        const float * d_residual_add,
        cudaStream_t  stream) {
    GGML_UNUSED(device_id);
    if (!d_weight || !d_x || !d_y || K <= 0 || M <= 0 || N <= 0) return false;
    if ((K % 256) != 0 || (M % 16) != 0) return false;

    switch (type) {
        case GGML_TYPE_Q4_K:   launch_marlin_gemm_typed<GGML_TYPE_Q4_K>(d_weight, d_x, d_y, d_residual_add, K, M, N, stream);   return true;
        case GGML_TYPE_Q5_K:   launch_marlin_gemm_typed<GGML_TYPE_Q5_K>(d_weight, d_x, d_y, d_residual_add, K, M, N, stream);   return true;
        case GGML_TYPE_IQ4_XS: launch_marlin_gemm_typed<GGML_TYPE_IQ4_XS>(d_weight, d_x, d_y, d_residual_add, K, M, N, stream); return true;
        case GGML_TYPE_Q6_K:   launch_marlin_gemm_typed<GGML_TYPE_Q6_K>(d_weight, d_x, d_y, d_residual_add, K, M, N, stream);   return true;
        case GGML_TYPE_Q8_0:   launch_marlin_gemm_typed<GGML_TYPE_Q8_0>(d_weight, d_x, d_y, d_residual_add, K, M, N, stream);   return true;
        case GGML_TYPE_Q4_0:   launch_marlin_gemm_typed<GGML_TYPE_Q4_0>(d_weight, d_x, d_y, d_residual_add, K, M, N, stream);   return true;
        default: return false;
    }
}

void ggml_cuda_marlin_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst) {
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1] * src1->ne[2] * src1->ne[3];
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(src1) && ggml_is_contiguous(dst));
    ggml_cuda_marlin_mul_mat_raw(
        ctx.device, src0->data, src0->type,
        (const float *) src1->data, (float *) dst->data,
        K, M, N, nullptr, ctx.stream());
}

namespace {

__device__ __forceinline__ float apply_glu_act(float g, float u, int glu_op_id) {
    if (glu_op_id == (int) GGML_GLU_OP_SWIGLU) {
        return (g / (1.0f + __expf(-g))) * u;
    }
    if (glu_op_id == (int) GGML_GLU_OP_REGLU) {
        return (g > 0.0f ? g : 0.0f) * u;
    }
    // GEGLU (tanh approx)
    const float c = 0.7978845608f * g * (1.0f + 0.044715f * g * g);
    return 0.5f * g * (1.0f + tanhf(c)) * u;
}

// Compile-time specialized 64-row Fused Gate+Up+GLU kernel sharing ONE coalesced SMEM B tile
// across all 4 warps AND both gate+up projections (8x less X traffic, zero runtime switch!)
template <ggml_type TYPE_G, ggml_type TYPE_U, int N_TILES_8>
__global__ void __launch_bounds__(128, 4)
marlin_fused_glu_smem_b_kernel(
        const void  * __restrict__ d_w_gate,
        const void  * __restrict__ d_w_up,
        const float * __restrict__ d_x,
        float       * __restrict__ d_y,
        int64_t K,
        int64_t M,
        int64_t N,
        int     glu_op_id) {
    using tile_g_t = typename marlin_tile_traits<TYPE_G>::tile_t;
    using tile_u_t = typename marlin_tile_traits<TYPE_U>::tile_t;

    const int warp_id    = threadIdx.y; // 0..3 -> each warp owns 16 distinct output rows
    const int lane       = threadIdx.x; // 0..31
    const int tid_linear = warp_id * 32 + lane;
    const int group      = lane >> 2;
    const int tid        = lane & 3;

    const int64_t n_tiles_m = M / 16;
    const int64_t tm        = (int64_t) blockIdx.x * 4 + warp_id;
    const int64_t n0        = (int64_t) blockIdx.y * (N_TILES_8 * 8);
    const int64_t n_tiles_k = K / 256;

    __shared__ half s_b[2][N_TILES_8 * 8][MARLIN_SB_STRIDE];

    float g0[N_TILES_8] = {0.0f}, g1[N_TILES_8] = {0.0f}, g2[N_TILES_8] = {0.0f}, g3[N_TILES_8] = {0.0f};
    float u0[N_TILES_8] = {0.0f}, u1[N_TILES_8] = {0.0f}, u2[N_TILES_8] = {0.0f}, u3[N_TILES_8] = {0.0f};

    float iq4_lut_reg = 0.0f;
    if constexpr (TYPE_G == GGML_TYPE_IQ4_XS || TYPE_U == GGML_TYPE_IQ4_XS) {
        iq4_lut_reg = init_iq4nl_lane_val(lane);
    }

    const bool active_row = (tm < n_tiles_m);
    const tile_g_t * wg_row = active_row ? (((const tile_g_t *) d_w_gate) + tm * n_tiles_k) : nullptr;
    const tile_u_t * wu_row = active_row ? (((const tile_u_t *) d_w_up)   + tm * n_tiles_k) : nullptr;

    load_x_tile_to_smem<N_TILES_8>(d_x, K, N, n0, 0, s_b[0], tid_linear, true);
    __syncthreads();
    for (int64_t tk = 0; tk < n_tiles_k; ++tk) {
        const int cur_buf = (int) (tk & 1);
        const int nxt_buf = cur_buf ^ 1;
        if (tk + 1 < n_tiles_k) {
            load_x_tile_to_smem<N_TILES_8>(d_x, K, N, n0, (tk + 1) * 256, s_b[nxt_buf], tid_linear, tk == 0);
        }
        if (active_row) {
            SmemBLoader<N_TILES_8> smem_bl{s_b[cur_buf]};
            exec_tile_typed<TYPE_G, N_TILES_8>(wg_row + tk, smem_bl, lane, iq4_lut_reg, g0, g1, g2, g3);
            exec_tile_typed<TYPE_U, N_TILES_8>(wu_row + tk, smem_bl, lane, iq4_lut_reg, u0, u1, u2, u3);
        }
        __syncthreads();
    }

    if (active_row) {
        const int64_t row0 = tm * 16 + group;
        const int64_t row1 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < N_TILES_8; ++nt) {
            const int64_t col0 = n0 + nt * 8 + tid * 2;
            const int64_t col1 = col0 + 1;
            if (col0 < N) {
                d_y[col0 * M + row0] = apply_glu_act(g0[nt], u0[nt], glu_op_id);
                d_y[col0 * M + row1] = apply_glu_act(g2[nt], u2[nt], glu_op_id);
            }
            if (col1 < N) {
                d_y[col1 * M + row0] = apply_glu_act(g1[nt], u1[nt], glu_op_id);
                d_y[col1 * M + row1] = apply_glu_act(g3[nt], u3[nt], glu_op_id);
            }
        }
    }
}

template <ggml_type TYPE_G, ggml_type TYPE_U>
static bool launch_marlin_fused_glu_pair(
        const void * d_wg, const void * d_wu, const float * d_x, float * d_y,
        int64_t K, int64_t M, int64_t N, int glu_op_id, cudaStream_t stream) {
    dim3 block(32, 4, 1);
    const uint32_t grid_m = (uint32_t) ((M / 16 + 3) / 4);
    if (N <= 8) {
        dim3 grid(grid_m, 1, 1);
        marlin_fused_glu_smem_b_kernel<TYPE_G, TYPE_U, 1><<<grid, block, 0, stream>>>(
            d_wg, d_wu, d_x, d_y, K, M, N, glu_op_id);
    } else {
        dim3 grid(grid_m, (uint32_t) ((N + 15) / 16), 1);
        marlin_fused_glu_smem_b_kernel<TYPE_G, TYPE_U, 2><<<grid, block, 0, stream>>>(
            d_wg, d_wu, d_x, d_y, K, M, N, glu_op_id);
    }
    return true;
}

} // namespace

bool ggml_cuda_marlin_fused_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w_gate,
        const ggml_tensor         * w_up,
        const ggml_tensor         * src1,
        ggml_tensor               * dst_glu,
        ggml_glu_op                 glu_op) {
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU && glu_op != GGML_GLU_OP_REGLU) {
        return false;
    }
    if (!w_gate || !w_up || !src1 || !dst_glu) return false;
    if (src1->type != GGML_TYPE_F32 || dst_glu->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst_glu)) return false;
    if (w_gate->ne[0] != w_up->ne[0] || w_gate->ne[1] != w_up->ne[1]) return false;
    if (w_gate->ne[2] != 1 || w_gate->ne[3] != 1 || w_up->ne[2] != 1 || w_up->ne[3] != 1) return false;
    if (!ggml_cuda_marlin_lookup(ctx.device, w_gate->data) || !ggml_cuda_marlin_lookup(ctx.device, w_up->data)) {
        return false;
    }

    const int64_t K = w_gate->ne[0];
    const int64_t M = w_gate->ne[1];
    const int64_t N = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if ((K % 256) != 0 || (M % 16) != 0 || N <= 0) return false;

    const void  * d_wg = w_gate->data;
    const void  * d_wu = w_up->data;
    const float * d_x  = (const float *) src1->data;
    float       * d_y  = (float *) dst_glu->data;
    cudaStream_t  st   = ctx.stream();
    const int     op   = (int) glu_op;

    const ggml_type tg = w_gate->type;
    const ggml_type tu = w_up->type;

    if (tg == tu) {
        switch (tg) {
            case GGML_TYPE_Q4_K:   return launch_marlin_fused_glu_pair<GGML_TYPE_Q4_K,   GGML_TYPE_Q4_K>  (d_wg, d_wu, d_x, d_y, K, M, N, op, st);
            case GGML_TYPE_Q5_K:   return launch_marlin_fused_glu_pair<GGML_TYPE_Q5_K,   GGML_TYPE_Q5_K>  (d_wg, d_wu, d_x, d_y, K, M, N, op, st);
            case GGML_TYPE_IQ4_XS: return launch_marlin_fused_glu_pair<GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS>(d_wg, d_wu, d_x, d_y, K, M, N, op, st);
            case GGML_TYPE_Q6_K:   return launch_marlin_fused_glu_pair<GGML_TYPE_Q6_K,   GGML_TYPE_Q6_K>  (d_wg, d_wu, d_x, d_y, K, M, N, op, st);
            case GGML_TYPE_Q8_0:   return launch_marlin_fused_glu_pair<GGML_TYPE_Q8_0,   GGML_TYPE_Q8_0>  (d_wg, d_wu, d_x, d_y, K, M, N, op, st);
            case GGML_TYPE_Q4_0:   return launch_marlin_fused_glu_pair<GGML_TYPE_Q4_0,   GGML_TYPE_Q4_0>  (d_wg, d_wu, d_x, d_y, K, M, N, op, st);
            default: return false;
        }
    }
    // Common mixed-quant Unsloth UD Gate+Up pairs
    if (tg == GGML_TYPE_Q5_K   && tu == GGML_TYPE_Q4_K)   return launch_marlin_fused_glu_pair<GGML_TYPE_Q5_K,   GGML_TYPE_Q4_K>  (d_wg, d_wu, d_x, d_y, K, M, N, op, st);
    if (tg == GGML_TYPE_Q4_K   && tu == GGML_TYPE_Q5_K)   return launch_marlin_fused_glu_pair<GGML_TYPE_Q4_K,   GGML_TYPE_Q5_K>  (d_wg, d_wu, d_x, d_y, K, M, N, op, st);
    if (tg == GGML_TYPE_IQ4_XS && tu == GGML_TYPE_Q4_K)   return launch_marlin_fused_glu_pair<GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K>  (d_wg, d_wu, d_x, d_y, K, M, N, op, st);
    if (tg == GGML_TYPE_Q4_K   && tu == GGML_TYPE_IQ4_XS) return launch_marlin_fused_glu_pair<GGML_TYPE_Q4_K,   GGML_TYPE_IQ4_XS>(d_wg, d_wu, d_x, d_y, K, M, N, op, st);
    if (tg == GGML_TYPE_IQ4_XS && tu == GGML_TYPE_Q5_K)   return launch_marlin_fused_glu_pair<GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K>  (d_wg, d_wu, d_x, d_y, K, M, N, op, st);
    if (tg == GGML_TYPE_Q5_K   && tu == GGML_TYPE_IQ4_XS) return launch_marlin_fused_glu_pair<GGML_TYPE_Q5_K,   GGML_TYPE_IQ4_XS>(d_wg, d_wu, d_x, d_y, K, M, N, op, st);
    return false;
}

namespace {

struct SingleVecBLoader {
    const float * __restrict__ d_vec;
    int64_t k_tile_base;

    __device__ __forceinline__ void load(
            int sb, int group, int tid,
            uint32_t b0[1], uint32_t b1[1], uint32_t b2[1], uint32_t b3[1]) const {
        if (group == 0) {
            const float * xp = d_vec + k_tile_base + sb * 32 + tid * 2;
            b0[0] = h2_to_u32(__float22half2_rn(__ldg(reinterpret_cast<const float2 *>(xp))));
            b1[0] = h2_to_u32(__float22half2_rn(__ldg(reinterpret_cast<const float2 *>(xp + 8))));
            b2[0] = h2_to_u32(__float22half2_rn(__ldg(reinterpret_cast<const float2 *>(xp + 16))));
            b3[0] = h2_to_u32(__float22half2_rn(__ldg(reinterpret_cast<const float2 *>(xp + 24))));
        } else {
            b0[0] = 0u; b1[0] = 0u; b2[0] = 0u; b3[0] = 0u;
        }
    }
};

template <ggml_type TYPE>
__global__ void __launch_bounds__(128, 6)
marlin_mmid_w1_kernel(
        const void    * __restrict__ d_w,
        const float   * __restrict__ d_x,
        const int32_t * __restrict__ ids,
        float         * __restrict__ d_y,
        int64_t K,
        int64_t M,
        int64_t nchannels_y,
        int64_t s11,
        int64_t dst_s1) {
    using tile_t = typename marlin_tile_traits<TYPE>::tile_t;

    const int warp_id = threadIdx.y; // 0..3 K-split rank
    const int lane    = threadIdx.x; // 0..31
    const int group   = lane >> 2;   // 0..7
    const int tid     = lane & 3;    // 0..3

    const int64_t tm         = blockIdx.x;
    const int     iex        = (int) blockIdx.y;
    const int     expert     = ids[iex];
    const int64_t n_tiles_k  = K / 256;
    const int64_t n_tiles_m  = M / 16;

    const float * x_vec = d_x + (int64_t) (iex % nchannels_y) * s11;
    const tile_t * w_row = ((const tile_t *) d_w) + ((int64_t) expert * n_tiles_m + tm) * n_tiles_k;

    float c0[1] = {0.0f}, c1[1] = {0.0f}, c2[1] = {0.0f}, c3[1] = {0.0f};
    float iq4_lut_reg = 0.0f;
    if constexpr (TYPE == GGML_TYPE_IQ4_XS) iq4_lut_reg = init_iq4nl_lane_val(lane);

    for (int64_t tk = warp_id; tk < n_tiles_k; tk += 4) {
        SingleVecBLoader bl{x_vec, tk * 256};
        exec_tile_typed<TYPE, 1>(w_row + tk, bl, lane, iq4_lut_reg, c0, c1, c2, c3);
    }

    __shared__ float s_red[4][2][32];
    s_red[warp_id][0][lane] = c0[0];
    s_red[warp_id][1][lane] = c2[0];
    __syncthreads();

    if (warp_id == 0 && tid == 0) {
        const float sum0 = s_red[0][0][lane] + s_red[1][0][lane] + s_red[2][0][lane] + s_red[3][0][lane];
        const float sum2 = s_red[0][1][lane] + s_red[1][1][lane] + s_red[2][1][lane] + s_red[3][1][lane];
        const int64_t out_base = (int64_t) iex * dst_s1 + tm * 16;
        d_y[out_base + group]     = sum0;
        d_y[out_base + group + 8] = sum2;
    }
}

__global__ void __launch_bounds__(32, 1)
marlin_compact_active_experts_kernel(
        const int32_t * __restrict__ expert_bounds,
        int32_t n_experts,
        int32_t * __restrict__ active_experts,
        int32_t * __restrict__ d_n_active) {
    int32_t cnt = 0;
    const int lane = threadIdx.x;
    for (int e_base = 0; e_base < n_experts; e_base += 32) {
        const int e = e_base + lane;
        const bool active = (e < n_experts) && (expert_bounds[e + 1] > expert_bounds[e]);
        const uint32_t mask = __ballot_sync(0xffffffffu, active);
        if (active) {
            const int off = __popc(mask & ((1u << lane) - 1u));
            active_experts[cnt + off] = e;
        }
        cnt += __popc(mask);
    }
    if (lane == 0) {
        *d_n_active = cnt;
    }
}

template <ggml_type TYPE>
__global__ void __launch_bounds__(128, 6)
marlin_mmid_batch_kernel(
        const void    * __restrict__ d_w,
        const float   * __restrict__ d_x,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ active_experts,
        const int32_t * __restrict__ d_n_active,
        float         * __restrict__ d_y,
        int64_t K,
        int64_t M,
        int64_t n_expert_used,
        int64_t s11,
        int64_t dst_s1,
        int64_t dst_s2) {
    if ((int) blockIdx.y >= *d_n_active) return;

    using tile_t = typename marlin_tile_traits<TYPE>::tile_t;

    const int warp_id    = threadIdx.y; // 0..3 -> 4 * 16 = 64 output rows per CTA
    const int lane       = threadIdx.x; // 0..31
    const int tid_linear = warp_id * 32 + lane;
    const int group      = lane >> 2;
    const int tid        = lane & 3;

    const int     expert    = active_experts[blockIdx.y];
    const int     start     = expert_bounds[expert];
    const int     n_e       = expert_bounds[expert + 1] - start;
    const int64_t n_tiles_m = M / 16;
    const int64_t n_tiles_k = K / 256;
    const int64_t tm        = (int64_t) blockIdx.x * 4 + warp_id;
    const bool    active_row = (tm < n_tiles_m);
    const tile_t * w_row    = active_row ? (((const tile_t *) d_w) + ((int64_t) expert * n_tiles_m + tm) * n_tiles_k) : nullptr;

    __shared__ half s_b[2][8][MARLIN_SB_STRIDE];
    __shared__ const float * s_x_ptrs[8];
    __shared__ int32_t s_dst_idx[8];

    float iq4_lut_reg = 0.0f;
    if constexpr (TYPE == GGML_TYPE_IQ4_XS) iq4_lut_reg = init_iq4nl_lane_val(lane);

    const int col_k4   = tid_linear & 63;
    const int row_base = tid_linear >> 6;
    const int k_off    = col_k4 * 4;

    for (int c0 = 0; c0 < n_e; c0 += 8) {
        const int n_chunk = (n_e - c0 < 8) ? (n_e - c0) : 8;
        if (tid_linear < 8) {
            s_x_ptrs[tid_linear]  = (tid_linear < n_chunk) ? (d_x + (int64_t) ids_src1[start + c0 + tid_linear] * s11) : nullptr;
            s_dst_idx[tid_linear] = (tid_linear < n_chunk) ? ids_dst[start + c0 + tid_linear] : 0;
        }
        __syncthreads();

        auto load_chunk_x = [&](int64_t k_base, half dst_s[8][MARLIN_SB_STRIDE], bool clear_pad) {
#pragma unroll
            for (int r = row_base; r < 8; r += 2) {
                uint2 packed = make_uint2(0u, 0u);
                if (r < n_chunk) {
                    const float4 v = __ldg(reinterpret_cast<const float4 *>(s_x_ptrs[r] + k_base + k_off));
                    packed.x = h2_to_u32(__float22half2_rn(make_float2(v.x, v.y)));
                    packed.y = h2_to_u32(__float22half2_rn(make_float2(v.z, v.w)));
                } else if (!clear_pad) {
                    continue;
                }
                *reinterpret_cast<uint2 *>(&dst_s[r][k_off]) = packed;
            }
        };

        float c0_acc[1] = {0.0f}, c1_acc[1] = {0.0f}, c2_acc[1] = {0.0f}, c3_acc[1] = {0.0f};
        load_chunk_x(0, s_b[0], true);
        __syncthreads();

        for (int64_t tk = 0; tk < n_tiles_k; ++tk) {
            const int cur_buf = (int) (tk & 1);
            const int nxt_buf = cur_buf ^ 1;
            if (tk + 1 < n_tiles_k) {
                load_chunk_x((tk + 1) * 256, s_b[nxt_buf], tk == 0);
            }
            if (active_row) {
                exec_tile_typed<TYPE, 1>(w_row + tk, SmemBLoader<1>{s_b[cur_buf]}, lane, iq4_lut_reg, c0_acc, c1_acc, c2_acc, c3_acc);
            }
            __syncthreads();
        }

        if (active_row) {
            const int64_t row0 = tm * 16 + group;
            const int64_t row1 = row0 + 8;
            const int col0 = tid * 2;
            const int col1 = col0 + 1;
            if (col0 < n_chunk) {
                const int didx = s_dst_idx[col0];
                const int64_t off = (int64_t) (didx % n_expert_used) * dst_s1 + (int64_t) (didx / n_expert_used) * dst_s2;
                d_y[off + row0] = c0_acc[0];
                d_y[off + row1] = c2_acc[0];
            }
            if (col1 < n_chunk) {
                const int didx = s_dst_idx[col1];
                const int64_t off = (int64_t) (didx % n_expert_used) * dst_s1 + (int64_t) (didx / n_expert_used) * dst_s2;
                d_y[off + row0] = c1_acc[0];
                d_y[off + row1] = c3_acc[0];
            }
        }
        __syncthreads();
    }
}

template <ggml_type TYPE>
static void launch_marlin_mmid_typed(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t n_experts = src0->ne[2];
    const int64_t nchannels_y = src1->ne[1];
    const int64_t n_tokens = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t dst_s1 = dst->nb[1] / sizeof(float);
    const int64_t dst_s2 = dst->nb[2] / sizeof(float);
    cudaStream_t stream = ctx.stream();

    if (n_tokens == 1) {
        dim3 grid((uint32_t) (M / 16), (uint32_t) n_expert_used, 1);
        dim3 block(32, 4, 1);
        marlin_mmid_w1_kernel<TYPE><<<grid, block, 0, stream>>>(
            src0->data, (const float *) src1->data, (const int32_t *) ids->data, (float *) dst->data,
            K, M, nchannels_y, s11, dst_s1);
        return;
    }

    const int64_t ne_get_rows = n_tokens * n_expert_used;
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), n_experts + 1);
    ggml_cuda_pool_alloc<int32_t> active_experts(ctx.pool(), n_experts);
    ggml_cuda_pool_alloc<int32_t> d_n_active(ctx.pool(), 1);

    const int si1  = (int) (ids->nb[1] / ggml_element_size(ids));
    const int sis1 = (int) (src1->nb[2] / src1->nb[1]);
    ggml_cuda_launch_mm_ids_helper(
        (const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
        (int) n_experts, (int) n_tokens, (int) n_expert_used, (int) nchannels_y, si1, sis1, stream);

    marlin_compact_active_experts_kernel<<<1, 32, 0, stream>>>(
        expert_bounds.get(), (int32_t) n_experts, active_experts.get(), d_n_active.get());

    const uint32_t grid_m = (uint32_t) ((M / 16 + 3) / 4);
    const uint32_t grid_y = (uint32_t) std::min(n_experts, ne_get_rows);
    dim3 grid(grid_m, grid_y, 1);
    dim3 block(32, 4, 1);
    marlin_mmid_batch_kernel<TYPE><<<grid, block, 0, stream>>>(
        src0->data, (const float *) src1->data,
        ids_src1.get(), ids_dst.get(), expert_bounds.get(),
        active_experts.get(), d_n_active.get(),
        (float *) dst->data,
        K, M, n_expert_used, s11, dst_s1, dst_s2);
}

} // namespace

void ggml_cuda_marlin_mul_mat_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        const ggml_tensor         * ids,
        ggml_tensor               * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(ids && ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t));
    GGML_ASSERT((src0->ne[0] % 256) == 0 && (src0->ne[1] % 16) == 0);
    GGML_ASSERT(src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));

    switch (src0->type) {
        case GGML_TYPE_Q4_K:   launch_marlin_mmid_typed<GGML_TYPE_Q4_K>(ctx, src0, src1, ids, dst);   break;
        case GGML_TYPE_Q5_K:   launch_marlin_mmid_typed<GGML_TYPE_Q5_K>(ctx, src0, src1, ids, dst);   break;
        case GGML_TYPE_IQ4_XS: launch_marlin_mmid_typed<GGML_TYPE_IQ4_XS>(ctx, src0, src1, ids, dst); break;
        case GGML_TYPE_Q6_K:   launch_marlin_mmid_typed<GGML_TYPE_Q6_K>(ctx, src0, src1, ids, dst);   break;
        case GGML_TYPE_Q8_0:   launch_marlin_mmid_typed<GGML_TYPE_Q8_0>(ctx, src0, src1, ids, dst);   break;
        case GGML_TYPE_Q4_0:   launch_marlin_mmid_typed<GGML_TYPE_Q4_0>(ctx, src0, src1, ids, dst);   break;
        default: GGML_ABORT("unsupported type for ggml_cuda_marlin_mul_mat_id");
    }
}

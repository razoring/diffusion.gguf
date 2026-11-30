#include "marlin_repack.cuh"

#include <cstring>

namespace {

constexpr int MARLIN_TILE_M = 16;
constexpr int MARLIN_TILE_K = 256;
constexpr size_t MARLIN_POOL_THRESHOLD = 64ULL * 1024ULL * 1024ULL;

static __device__ __constant__ int8_t c_marlin_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct MarlinDeviceRegistry {
    std::mutex mtx;
    std::unordered_map<uintptr_t, size_t> ptrs;
};

static MarlinDeviceRegistry g_marlin_reg[GGML_CUDA_MAX_DEVICES];

static __device__ __forceinline__ void get_scale_min_u32(int j, uint32_t q0, uint32_t q1, uint32_t q2, uint8_t & d, uint8_t & m) {
    // q0 = scales[0..3], q1 = scales[4..7], q2 = scales[8..11]
    if (j < 4) {
        d = (uint8_t) ((q0 >> (8 * j)) & 63u);
        m = (uint8_t) ((q1 >> (8 * j)) & 63u);
    } else {
        const int s = j - 4;
        const uint32_t b_hi = (q2 >> (8 * s)) & 0xFFu;
        const uint32_t b_q0 = (q0 >> (8 * s)) & 0xFFu;
        const uint32_t b_q1 = (q1 >> (8 * s)) & 0xFFu;
        d = (uint8_t) ((b_hi & 0xFu) | ((b_q0 >> 6) << 4));
        m = (uint8_t) ((b_hi >>  4) | ((b_q1 >> 6) << 4));
    }
}

template <ggml_type type>
static __device__ __forceinline__ size_t marlin_tile_bytes() {
    if constexpr (type == GGML_TYPE_Q4_K)   return MARLIN_TILE_M * sizeof(block_q4_K);
    if constexpr (type == GGML_TYPE_Q5_K)   return MARLIN_TILE_M * sizeof(block_q5_K);
    if constexpr (type == GGML_TYPE_Q6_K)   return MARLIN_TILE_M * sizeof(block_q6_K);
    if constexpr (type == GGML_TYPE_IQ4_XS) return MARLIN_TILE_M * sizeof(block_iq4_xs);
    if constexpr (type == GGML_TYPE_Q8_0)   return MARLIN_TILE_M * (MARLIN_TILE_K / QK8_0) * sizeof(block_q8_0);
    if constexpr (type == GGML_TYPE_Q4_0)   return MARLIN_TILE_M * (MARLIN_TILE_K / QK4_0) * sizeof(block_q4_0);
    if constexpr (type == GGML_TYPE_IQ4_NL) return MARLIN_TILE_M * (MARLIN_TILE_K / QK4_NL) * sizeof(block_iq4_nl);
    return 0;
}

template <ggml_type type>
static __device__ __forceinline__ int fetch_quant_val(
        const char * __restrict__ src_row, int k, int & extra_bits) {
    extra_bits = 0;
    if constexpr (type == GGML_TYPE_Q4_K) {
        const block_q4_K * b = (const block_q4_K *) src_row;
        const int il = k >> 6;
        const int is = k >> 5;
        const int q_idx = 32 * il + (k & 31);
        const int shift = (is & 1) ? 4 : 0;
        return (b->qs[q_idx] >> shift) & 0xF;
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        const block_q5_K * b = (const block_q5_K *) src_row;
        const int il = k >> 6;
        const int is = k >> 5;
        const int rem = k & 31;
        const int q_idx = 32 * il + rem;
        const int shift = (is & 1) ? 4 : 0;
        extra_bits = (b->qh[rem] >> is) & 1;
        return (b->qs[q_idx] >> shift) & 0xF;
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        const block_q6_K * b = (const block_q6_K *) src_row;
        const int ip = k >> 7;
        const int rem = k & 127;
        const int qtr = rem >> 5;
        const int il = rem & 31;
        const int ql_idx = 64 * ip + ((qtr & 1) ? 32 : 0) + il;
        const int ql_shift = (qtr >= 2) ? 4 : 0;
        const int qh_idx = 32 * ip + il;
        const int qh_shift = 2 * qtr;
        extra_bits = (b->qh[qh_idx] >> qh_shift) & 3;
        return (b->ql[ql_idx] >> ql_shift) & 0xF;
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs * b = (const block_iq4_xs *) src_row;
        const int ib = k >> 5;
        const int rem = k & 31;
        const uint8_t byte_q = b->qs[16 * ib + (rem & 15)];
        return (rem < 16) ? (byte_q & 0xF) : (byte_q >> 4);
    } else if constexpr (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_IQ4_NL) {
        const block_q4_0 * b = (const block_q4_0 *) src_row;
        const int ib = k >> 5;
        const int rem = k & 31;
        const uint8_t byte_q = b[ib].qs[rem & 15];
        return (rem < 16) ? (byte_q & 0xF) : (byte_q >> 4);
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) src_row;
        const int ib = k >> 5;
        const int rem = k & 31;
        return (int) (uint8_t) ((int) b[ib].qs[rem] + 128);
    }
    return 0;
}

template <ggml_type type>
static __global__ void marlin_repack_tile_kernel(
        const char * __restrict__ src,
        char * __restrict__ dst,
        int n_tk,
        int n_tm,
        int64_t row_bytes) {
    const int tk = blockIdx.x;
    const int tm = blockIdx.y;
    const int lane = threadIdx.x;

    const int r0 = tm * MARLIN_TILE_M;
    const size_t t_bytes = marlin_tile_bytes<type>();
    const size_t tile_idx = (size_t) tm * (size_t) n_tk + (size_t) tk;
    char * tile_dst = dst + tile_idx * t_bytes;

    const size_t sb_bytes = t_bytes / MARLIN_TILE_M;
    const char * src_tile = src + (size_t) r0 * (size_t) row_bytes + (size_t) tk * sb_bytes;

    const int g = lane >> 2;
    const int t = lane & 3;

    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        if (lane < MARLIN_TILE_M) {
            const char * srow = src_tile + (size_t) lane * (size_t) row_bytes;
            uint4 meta;
            memcpy(&meta, srow, sizeof(meta));
            *((uint4 *) tile_dst + lane) = meta;
        }
        uint4 * q_dst = (uint4 *) (tile_dst + 256);

        const char * r_a = src_tile + (size_t) g * (size_t) row_bytes;
        const char * r_b = src_tile + (size_t) (g + 8) * (size_t) row_bytes;
        uint32_t h_words[4] = {0, 0, 0, 0};

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t w[4];
            uint32_t h32 = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int k0 = (4 * s + p) * 16 + 2 * t;
                int e0, e1, e2, e3, e4, e5, e6, e7;
                const int q0 = fetch_quant_val<type>(r_a, k0 + 0, e0);
                const int q1 = fetch_quant_val<type>(r_a, k0 + 1, e1);
                const int q2 = fetch_quant_val<type>(r_b, k0 + 0, e2);
                const int q3 = fetch_quant_val<type>(r_b, k0 + 1, e3);
                const int q4 = fetch_quant_val<type>(r_a, k0 + 8, e4);
                const int q5 = fetch_quant_val<type>(r_a, k0 + 9, e5);
                const int q6 = fetch_quant_val<type>(r_b, k0 + 8, e6);
                const int q7 = fetch_quant_val<type>(r_b, k0 + 9, e7);
                w[p] = (uint32_t) q0 | ((uint32_t) q2 << 4) | ((uint32_t) q4 << 8) | ((uint32_t) q6 << 12) |
                       ((uint32_t) q1 << 16) | ((uint32_t) q3 << 20) | ((uint32_t) q5 << 24) | ((uint32_t) q7 << 28);
                if constexpr (type == GGML_TYPE_Q5_K) {
                    const uint32_t hb = (uint32_t) e0 | ((uint32_t) e2 << 1) | ((uint32_t) e4 << 2) | ((uint32_t) e6 << 3) |
                                        ((uint32_t) e1 << 4) | ((uint32_t) e3 << 5) | ((uint32_t) e5 << 6) | ((uint32_t) e7 << 7);
                    h32 |= (hb << (8 * p));
                }
            }
            q_dst[s * 32 + lane] = make_uint4(w[0], w[1], w[2], w[3]);
            if constexpr (type == GGML_TYPE_Q5_K) {
                h_words[s] = h32;
            }
        }
        if constexpr (type == GGML_TYPE_Q5_K) {
            uint4 * qh_dst = (uint4 *) (tile_dst + 256 + 2048);
            qh_dst[lane] = make_uint4(h_words[0], h_words[1], h_words[2], h_words[3]);
        }
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        if (lane < MARLIN_TILE_M) {
            const char * srow = src_tile + (size_t) lane * (size_t) row_bytes;
            uint2 meta;
            memcpy(&meta, srow, sizeof(meta));
            *((uint2 *) tile_dst + lane) = meta;
        }
        uint4 * q_dst = (uint4 *) (tile_dst + 128);
        const char * r_a = src_tile + (size_t) g * (size_t) row_bytes;
        const char * r_b = src_tile + (size_t) (g + 8) * (size_t) row_bytes;

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t w[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int k0 = (4 * s + p) * 16 + 2 * t;
                int dummy;
                const int q0 = fetch_quant_val<type>(r_a, k0 + 0, dummy);
                const int q1 = fetch_quant_val<type>(r_a, k0 + 1, dummy);
                const int q2 = fetch_quant_val<type>(r_b, k0 + 0, dummy);
                const int q3 = fetch_quant_val<type>(r_b, k0 + 1, dummy);
                const int q4 = fetch_quant_val<type>(r_a, k0 + 8, dummy);
                const int q5 = fetch_quant_val<type>(r_a, k0 + 9, dummy);
                const int q6 = fetch_quant_val<type>(r_b, k0 + 8, dummy);
                const int q7 = fetch_quant_val<type>(r_b, k0 + 9, dummy);
                // Keep linear nibble order (q0,q2,q4,q6 | q1,q3,q5,q7) so extraction is uniform!
                w[p] = (uint32_t) q0 | ((uint32_t) q2 << 4) | ((uint32_t) q4 << 8) | ((uint32_t) q6 << 12) |
                       ((uint32_t) q1 << 16) | ((uint32_t) q3 << 20) | ((uint32_t) q5 << 24) | ((uint32_t) q7 << 28);
            }
            q_dst[s * 32 + lane] = make_uint4(w[0], w[1], w[2], w[3]);
        }
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        if (lane < MARLIN_TILE_M) {
            const block_q6_K * srow = (const block_q6_K *) (src_tile + (size_t) lane * (size_t) row_bytes);
            *((ggml_half *) tile_dst + lane) = srow->d;
            uint4 sc;
            memcpy(&sc, srow->scales, sizeof(sc));
            *((uint4 *) (tile_dst + 32) + lane) = sc;
        }
        uint4 * q_dst  = (uint4 *) (tile_dst + 288);
        uint2 * qh_dst = (uint2 *) (tile_dst + 288 + 2048);

        const char * r_a = src_tile + (size_t) g * (size_t) row_bytes;
        const char * r_b = src_tile + (size_t) (g + 8) * (size_t) row_bytes;

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t w[4];
            uint32_t h32[2] = {0, 0};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int k0 = (4 * s + p) * 16 + 2 * t;
                int e0, e1, e2, e3, e4, e5, e6, e7;
                const int q0 = fetch_quant_val<type>(r_a, k0 + 0, e0);
                const int q1 = fetch_quant_val<type>(r_a, k0 + 1, e1);
                const int q2 = fetch_quant_val<type>(r_b, k0 + 0, e2);
                const int q3 = fetch_quant_val<type>(r_b, k0 + 1, e3);
                const int q4 = fetch_quant_val<type>(r_a, k0 + 8, e4);
                const int q5 = fetch_quant_val<type>(r_a, k0 + 9, e5);
                const int q6 = fetch_quant_val<type>(r_b, k0 + 8, e6);
                const int q7 = fetch_quant_val<type>(r_b, k0 + 9, e7);
                w[p] = (uint32_t) q0 | ((uint32_t) q2 << 4) | ((uint32_t) q4 << 8) | ((uint32_t) q6 << 12) |
                       ((uint32_t) q1 << 16) | ((uint32_t) q3 << 20) | ((uint32_t) q5 << 24) | ((uint32_t) q7 << 28);
                const uint32_t h16 = (uint32_t) e0 | ((uint32_t) e2 << 2) | ((uint32_t) e4 << 4) | ((uint32_t) e6 << 6) |
                                     ((uint32_t) e1 << 8) | ((uint32_t) e3 << 10) | ((uint32_t) e5 << 12) | ((uint32_t) e7 << 14);
                h32[p >> 1] |= (h16 << (16 * (p & 1)));
            }
            q_dst[s * 32 + lane] = make_uint4(w[0], w[1], w[2], w[3]);
            qh_dst[s * 32 + lane] = make_uint2(h32[0], h32[1]);
        }
    } else if constexpr (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_IQ4_NL) {
        if (lane < MARLIN_TILE_M) {
            const block_q4_0 * srow = (const block_q4_0 *) (src_tile + (size_t) lane * (size_t) row_bytes);
            ggml_half ds[8];
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                ds[ib] = srow[ib].d;
            }
            uint4 d4;
            memcpy(&d4, ds, sizeof(d4));
            *((uint4 *) tile_dst + lane) = d4;
        }
        uint4 * q_dst = (uint4 *) (tile_dst + 256);
        const char * r_a = src_tile + (size_t) g * (size_t) row_bytes;
        const char * r_b = src_tile + (size_t) (g + 8) * (size_t) row_bytes;

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t w[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int k0 = (4 * s + p) * 16 + 2 * t;
                int dummy;
                const int q0 = fetch_quant_val<type>(r_a, k0 + 0, dummy);
                const int q1 = fetch_quant_val<type>(r_a, k0 + 1, dummy);
                const int q2 = fetch_quant_val<type>(r_b, k0 + 0, dummy);
                const int q3 = fetch_quant_val<type>(r_b, k0 + 1, dummy);
                const int q4 = fetch_quant_val<type>(r_a, k0 + 8, dummy);
                const int q5 = fetch_quant_val<type>(r_a, k0 + 9, dummy);
                const int q6 = fetch_quant_val<type>(r_b, k0 + 8, dummy);
                const int q7 = fetch_quant_val<type>(r_b, k0 + 9, dummy);
                w[p] = (uint32_t) q0 | ((uint32_t) q2 << 4) | ((uint32_t) q4 << 8) | ((uint32_t) q6 << 12) |
                       ((uint32_t) q1 << 16) | ((uint32_t) q3 << 20) | ((uint32_t) q5 << 24) | ((uint32_t) q7 << 28);
            }
            q_dst[s * 32 + lane] = make_uint4(w[0], w[1], w[2], w[3]);
        }
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        if (lane < MARLIN_TILE_M) {
            const block_q8_0 * srow = (const block_q8_0 *) (src_tile + (size_t) lane * (size_t) row_bytes);
            ggml_half ds[8];
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                ds[ib] = srow[ib].d;
            }
            uint4 d4;
            memcpy(&d4, ds, sizeof(d4));
            *((uint4 *) tile_dst + lane) = d4;
        }
        uint4 * q_dst = (uint4 *) (tile_dst + 256);
        const char * r_a = src_tile + (size_t) g * (size_t) row_bytes;
        const char * r_b = src_tile + (size_t) (g + 8) * (size_t) row_bytes;

#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            uint32_t words[4];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int k0 = (2 * sb + p) * 16 + 2 * t;
                int dummy;
                const int q0 = fetch_quant_val<type>(r_a, k0 + 0, dummy);
                const int q1 = fetch_quant_val<type>(r_a, k0 + 1, dummy);
                const int q2 = fetch_quant_val<type>(r_b, k0 + 0, dummy);
                const int q3 = fetch_quant_val<type>(r_b, k0 + 1, dummy);
                const int q4 = fetch_quant_val<type>(r_a, k0 + 8, dummy);
                const int q5 = fetch_quant_val<type>(r_a, k0 + 9, dummy);
                const int q6 = fetch_quant_val<type>(r_b, k0 + 8, dummy);
                const int q7 = fetch_quant_val<type>(r_b, k0 + 9, dummy);
                words[2 * p + 0] = (uint32_t) q0 | ((uint32_t) q2 << 8) | ((uint32_t) q1 << 16) | ((uint32_t) q3 << 24);
                words[2 * p + 1] = (uint32_t) q4 | ((uint32_t) q6 << 8) | ((uint32_t) q5 << 16) | ((uint32_t) q7 << 24);
            }
            q_dst[sb * 32 + lane] = make_uint4(words[0], words[1], words[2], words[3]);
        }
    }
}

template <bool COMPUTE_SUMX>
static __global__ void marlin_prep_act_kernel(
        const float * __restrict__ src1,
        uint32_t * __restrict__ act_h2,
        float * __restrict__ sum_x,
        int K,
        int ne11,
        int64_t s11) {
    // Each thread converts 1 float2 pair; block handles 256 pairs = 512 K-elems (16 subblocks of 32)
    const int c = blockIdx.y;
    const int k_pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int k_pairs_total = K >> 1;
    if (k_pair >= k_pairs_total) {
        return;
    }

    const float * p = src1 + (size_t) c * (size_t) s11 + (size_t) k_pair * 2;
    const float2 fv = make_float2(p[0], p[1]);
    const half2 hv = __float22half2_rn(fv);
    uint32_t bits;
    memcpy(&bits, &hv, sizeof(bits));
    act_h2[(size_t) c * (size_t) k_pairs_total + (size_t) k_pair] = bits;

    if constexpr (COMPUTE_SUMX) {
        float s = fv.x + fv.y;
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
        if ((threadIdx.x & 15) == 0) {
            sum_x[(size_t) c * (size_t) (K >> 5) + (size_t) (k_pair >> 4)] = s;
        }
    }
}

static __device__ __forceinline__ void mma_m16n8k16_f32(
        float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

static __device__ __forceinline__ uint32_t sub_half2_offset(uint32_t h2_bits, uint32_t magic_h2_bits) {
    half2 a, b, res;
    memcpy(&a, &h2_bits, sizeof(a));
    memcpy(&b, &magic_h2_bits, sizeof(b));
    res = __hsub2(a, b);
    uint32_t out;
    memcpy(&out, &res, sizeof(out));
    return out;
}

static __device__ __forceinline__ void iq4_decode_prmt(uint32_t w, uint32_t (&a)[4]) {
    constexpr uint32_t K03 = 0x3F2D1801u; // {-127,-104,-83,-65} + 128
    constexpr uint32_t K47 = 0x766A5D4Fu; // { -49, -35,-22,-10} + 128
    constexpr uint32_t K8B = 0xA6998D81u; // {   1,  13, 25, 38} + 128
    constexpr uint32_t KCF = 0xF1D9C5B5u; // {  53,  69, 89,113} + 128
    constexpr uint32_t H2_1024 = 0x64006400u;
    constexpr uint32_t H2_1152 = 0x64806480u;

    const uint32_t s_ev = w & 0x7777u;
    const uint32_t s_od = (w >> 16) & 0x7777u;
    const uint32_t lo_ev = __byte_perm(K03, K47, s_ev);
    const uint32_t hi_ev = __byte_perm(K8B, KCF, s_ev);
    const uint32_t lo_od = __byte_perm(K03, K47, s_od);
    const uint32_t hi_od = __byte_perm(K8B, KCF, s_od);

    const uint32_t x_ev = ((w >> 3) & 0x0001u) | ((w << 1) & 0x0100u) |
                          ((w << 5) & 0x00010000u) | ((w << 9) & 0x01000000u);
    const uint32_t m_ev = x_ev * 0xFFu;
    const uint32_t x_od = ((w >> 19) & 0x0001u) | ((w >> 15) & 0x0100u) |
                          ((w >> 11) & 0x00010000u) | ((w >> 7) & 0x01000000u);
    const uint32_t m_od = x_od * 0xFFu;

    const uint32_t b_ev = (hi_ev & m_ev) | (lo_ev & ~m_ev);
    const uint32_t b_od = (hi_od & m_od) | (lo_od & ~m_od);

    const uint32_t p01 = __byte_perm(b_ev, b_od, 0x5410u);
    const uint32_t p23 = __byte_perm(b_ev, b_od, 0x7632u);

    a[0] = sub_half2_offset(((p01 >> 0) & 0x00FF00FFu) | H2_1024, H2_1152);
    a[1] = sub_half2_offset(((p01 >> 8) & 0x00FF00FFu) | H2_1024, H2_1152);
    a[2] = sub_half2_offset(((p23 >> 0) & 0x00FF00FFu) | H2_1024, H2_1152);
    a[3] = sub_half2_offset(((p23 >> 8) & 0x00FF00FFu) | H2_1024, H2_1152);
}

template <ggml_type type, int NT_MAX, bool SPLIT_Z>
static __global__ void __launch_bounds__(64, 8) marlin_gemm_kernel(
        const char * __restrict__ src0_repacked,
        const uint32_t * __restrict__ act_h2,
        const float * __restrict__ sum_x,
        float * __restrict__ dst,
        int ne00,
        int ne01,
        int ne11,
        int64_t s1,
        int n_tk) {
    // Zero SMEM (maximizes SM L1 data cache for act_h2!), 2 warps/block = 32 rows, zero barriers!
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int tm = blockIdx.x * 2 + warp_id;
    if (tm * MARLIN_TILE_M >= ne01) {
        return;
    }

    const int col0 = blockIdx.y * (NT_MAX * 8);
    const int w_valid = min(NT_MAX * 8, ne11 - col0);
    const int k_pairs_total = ne00 >> 1;
    const int n_sb_total = ne00 >> 5;

    float c_acc[NT_MAX][4];
#pragma unroll
    for (int nt = 0; nt < NT_MAX; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            c_acc[nt][i] = 0.0f;
        }
    }

    const size_t t_bytes = marlin_tile_bytes<type>();
    const char * row_tile_base = src0_repacked + (size_t) tm * (size_t) n_tk * t_bytes;

    constexpr uint32_t H2_1024 = 0x64006400u;
    constexpr uint32_t H2_1032 = 0x64086408u;
    constexpr uint32_t H2_1056 = 0x64206420u;
    constexpr uint32_t H2_1152 = 0x64806480u;

    for (int tk = blockIdx.z; tk < n_tk; tk += gridDim.z) {
        const char * tile_ptr = row_tile_base + (size_t) tk * t_bytes;
        const int act_k_pair_base = tk * (MARLIN_TILE_K >> 1);

        if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
            const uint4 m0_u4 = __ldg((const uint4 *) tile_ptr + g);
            const uint4 m1_u4 = __ldg((const uint4 *) tile_ptr + g + 8);
            const uint4 * q_ptr = (const uint4 *) (tile_ptr + 256);

            // Issue all 4 coalesced uint4 loads upfront so DRAM latency overlaps cleanly!
            const uint4 q0 = __ldg(&q_ptr[0 * 32 + lane]);
            const uint4 q1 = __ldg(&q_ptr[1 * 32 + lane]);
            const uint4 q2 = __ldg(&q_ptr[2 * 32 + lane]);
            const uint4 q3 = __ldg(&q_ptr[3 * 32 + lane]);
            const uint4 q_groups[4] = {q0, q1, q2, q3};

            uint4 qh_my{};
            if constexpr (type == GGML_TYPE_Q5_K) {
                qh_my = __ldg((const uint4 *) (tile_ptr + 256 + 2048) + lane);
            }

            ggml_half2 dm0_h, dm1_h;
            memcpy(&dm0_h, &m0_u4.x, sizeof(dm0_h));
            memcpy(&dm1_h, &m1_u4.x, sizeof(dm1_h));
            const float2 dm0 = __half22float2(dm0_h);
            const float2 dm1 = __half22float2(dm1_h);

#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t w_arr[4] = {q_groups[s].x, q_groups[s].y, q_groups[s].z, q_groups[s].w};
                uint32_t h32 = 0;
                if constexpr (type == GGML_TYPE_Q5_K) {
                    h32 = (s == 0) ? qh_my.x : (s == 1 ? qh_my.y : (s == 2 ? qh_my.z : qh_my.w));
                }

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = 2 * s + sub;
                    float acc_sb[NT_MAX][4];
#pragma unroll
                    for (int nt = 0; nt < NT_MAX; ++nt) {
                        acc_sb[nt][0] = acc_sb[nt][1] = acc_sb[nt][2] = acc_sb[nt][3] = 0.0f;
                    }

#pragma unroll
                    for (int k_sub = 0; k_sub < 2; ++k_sub) {
                        const int p = 2 * sub + k_sub;
                        const uint32_t w = w_arr[p];
                        uint32_t a[4];
                        if constexpr (type == GGML_TYPE_Q4_K) {
                            a[0] = sub_half2_offset(((w >>  0) & 0x000F000Fu) | H2_1024, H2_1024);
                            a[1] = sub_half2_offset(((w >>  4) & 0x000F000Fu) | H2_1024, H2_1024);
                            a[2] = sub_half2_offset(((w >>  8) & 0x000F000Fu) | H2_1024, H2_1024);
                            a[3] = sub_half2_offset(((w >> 12) & 0x000F000Fu) | H2_1024, H2_1024);
                        } else {
                            const uint32_t h8 = (h32 >> (8 * p)) & 0xFFu;
                            const uint32_t hi0 = (((h8 >> 0) & 0x11u) * 0x00010010u) & 0x00100010u;
                            const uint32_t hi1 = (((h8 >> 1) & 0x11u) * 0x00010010u) & 0x00100010u;
                            const uint32_t hi2 = (((h8 >> 2) & 0x11u) * 0x00010010u) & 0x00100010u;
                            const uint32_t hi3 = (((h8 >> 3) & 0x11u) * 0x00010010u) & 0x00100010u;
                            a[0] = sub_half2_offset(((w >>  0) & 0x000F000Fu) | hi0 | H2_1024, H2_1024);
                            a[1] = sub_half2_offset(((w >>  4) & 0x000F000Fu) | hi1 | H2_1024, H2_1024);
                            a[2] = sub_half2_offset(((w >>  8) & 0x000F000Fu) | hi2 | H2_1024, H2_1024);
                            a[3] = sub_half2_offset(((w >> 12) & 0x000F000Fu) | hi3 | H2_1024, H2_1024);
                        }

                        const int kp = act_k_pair_base + (4 * s + p) * 8 + t;
#pragma unroll
                        for (int nt = 0; nt < NT_MAX; ++nt) {
                            const int c = nt * 8 + g;
                            uint32_t b[2] = {0, 0};
                            if (c < w_valid) {
                                const uint32_t * col_act = act_h2 + (size_t) (col0 + c) * (size_t) k_pairs_total;
                                b[0] = __ldg(&col_act[kp + 0]);
                                b[1] = __ldg(&col_act[kp + 4]);
                            }
                            mma_m16n8k16_f32(acc_sb[nt], a, b, acc_sb[nt]);
                        }
                    }

                    uint8_t s0, m0, s1_sc, m1;
                    get_scale_min_u32(sb, m0_u4.y, m0_u4.z, m0_u4.w, s0, m0);
                    get_scale_min_u32(sb, m1_u4.y, m1_u4.z, m1_u4.w, s1_sc, m1);
                    const float d0_f = dm0.x * (float) s0;
                    const float n0_f = dm0.y * (float) m0;
                    const float d1_f = dm1.x * (float) s1_sc;
                    const float n1_f = dm1.y * (float) m1;
                    const int sb_global = tk * 8 + sb;

#pragma unroll
                    for (int nt = 0; nt < NT_MAX; ++nt) {
                        const int c_ev = nt * 8 + 2 * t;
                        const float sx0 = (c_ev + 0 < w_valid) ? __ldg(&sum_x[(size_t) (col0 + c_ev + 0) * (size_t) n_sb_total + sb_global]) : 0.0f;
                        const float sx1 = (c_ev + 1 < w_valid) ? __ldg(&sum_x[(size_t) (col0 + c_ev + 1) * (size_t) n_sb_total + sb_global]) : 0.0f;
                        c_acc[nt][0] += d0_f * acc_sb[nt][0] - n0_f * sx0;
                        c_acc[nt][1] += d0_f * acc_sb[nt][1] - n0_f * sx1;
                        c_acc[nt][2] += d1_f * acc_sb[nt][2] - n1_f * sx0;
                        c_acc[nt][3] += d1_f * acc_sb[nt][3] - n1_f * sx1;
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_IQ4_XS) {
            const uint2 m0_u2 = __ldg((const uint2 *) tile_ptr + g);
            const uint2 m1_u2 = __ldg((const uint2 *) tile_ptr + g + 8);
            const uint4 * q_ptr = (const uint4 *) (tile_ptr + 128);
            const uint4 q0 = __ldg(&q_ptr[0 * 32 + lane]);
            const uint4 q1 = __ldg(&q_ptr[1 * 32 + lane]);
            const uint4 q2 = __ldg(&q_ptr[2 * 32 + lane]);
            const uint4 q3 = __ldg(&q_ptr[3 * 32 + lane]);
            const uint4 q_groups[4] = {q0, q1, q2, q3};

            block_iq4_xs b0_hdr, b1_hdr;
            memcpy(&b0_hdr, &m0_u2, 8);
            memcpy(&b1_hdr, &m1_u2, 8);
            const float d0_base = __half2float(b0_hdr.d);
            const float d1_base = __half2float(b1_hdr.d);

#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t w_arr[4] = {q_groups[s].x, q_groups[s].y, q_groups[s].z, q_groups[s].w};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = 2 * s + sub;
                    float acc_sb[NT_MAX][4];
#pragma unroll
                    for (int nt = 0; nt < NT_MAX; ++nt) {
                        acc_sb[nt][0] = acc_sb[nt][1] = acc_sb[nt][2] = acc_sb[nt][3] = 0.0f;
                    }
#pragma unroll
                    for (int k_sub = 0; k_sub < 2; ++k_sub) {
                        const int p = 2 * sub + k_sub;
                        const uint32_t w = w_arr[p];
                        uint32_t a[4];
                        iq4_decode_prmt(w, a);

                        const int kp = act_k_pair_base + (4 * s + p) * 8 + t;
#pragma unroll
                        for (int nt = 0; nt < NT_MAX; ++nt) {
                            const int c = nt * 8 + g;
                            uint32_t b[2] = {0, 0};
                            if (c < w_valid) {
                                const uint32_t * col_act = act_h2 + (size_t) (col0 + c) * (size_t) k_pairs_total;
                                b[0] = __ldg(&col_act[kp + 0]);
                                b[1] = __ldg(&col_act[kp + 4]);
                            }
                            mma_m16n8k16_f32(acc_sb[nt], a, b, acc_sb[nt]);
                        }
                    }
                    const int sc0 = (((b0_hdr.scales_l[sb >> 1] >> (4 * (sb & 1))) & 0xF) |
                                     (((b0_hdr.scales_h >> (2 * sb)) & 3) << 4)) - 32;
                    const int sc1 = (((b1_hdr.scales_l[sb >> 1] >> (4 * (sb & 1))) & 0xF) |
                                     (((b1_hdr.scales_h >> (2 * sb)) & 3) << 4)) - 32;
                    const float ds0 = d0_base * (float) sc0;
                    const float ds1 = d1_base * (float) sc1;
#pragma unroll
                    for (int nt = 0; nt < NT_MAX; ++nt) {
                        c_acc[nt][0] += ds0 * acc_sb[nt][0];
                        c_acc[nt][1] += ds0 * acc_sb[nt][1];
                        c_acc[nt][2] += ds1 * acc_sb[nt][2];
                        c_acc[nt][3] += ds1 * acc_sb[nt][3];
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q6_K) {
            const float d0_base = __half2float(__ldg((const ggml_half *) tile_ptr + g));
            const float d1_base = __half2float(__ldg((const ggml_half *) tile_ptr + g + 8));
            const uint4 sc0_u4 = __ldg((const uint4 *) (tile_ptr + 32) + g);
            const uint4 sc1_u4 = __ldg((const uint4 *) (tile_ptr + 32) + g + 8);
            const uint32_t sc0_w[4] = {sc0_u4.x, sc0_u4.y, sc0_u4.z, sc0_u4.w};
            const uint32_t sc1_w[4] = {sc1_u4.x, sc1_u4.y, sc1_u4.z, sc1_u4.w};

            const uint4 * q_ptr  = (const uint4 *) (tile_ptr + 288);
            const uint2 * qh_ptr = (const uint2 *) (tile_ptr + 288 + 2048);
            const uint4 q0 = __ldg(&q_ptr[0 * 32 + lane]);
            const uint4 q1 = __ldg(&q_ptr[1 * 32 + lane]);
            const uint4 q2 = __ldg(&q_ptr[2 * 32 + lane]);
            const uint4 q3 = __ldg(&q_ptr[3 * 32 + lane]);
            const uint2 h0 = __ldg(&qh_ptr[0 * 32 + lane]);
            const uint2 h1 = __ldg(&qh_ptr[1 * 32 + lane]);
            const uint2 h2 = __ldg(&qh_ptr[2 * 32 + lane]);
            const uint2 h3 = __ldg(&qh_ptr[3 * 32 + lane]);
            const uint4 q_groups[4] = {q0, q1, q2, q3};
            const uint2 h_groups[4] = {h0, h1, h2, h3};

#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t w_arr[4] = {q_groups[s].x, q_groups[s].y, q_groups[s].z, q_groups[s].w};
                const uint32_t h_arr[2] = {h_groups[s].x, h_groups[s].y};
                const uint32_t sc0_pack = sc0_w[s];
                const uint32_t sc1_pack = sc1_w[s];

#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t w = w_arr[p];
                    const uint32_t h16 = (h_arr[p >> 1] >> (16 * (p & 1))) & 0xFFFFu;
                    uint32_t a[4];
#pragma unroll
                    for (int ii = 0; ii < 4; ++ii) {
                        const uint32_t hi = (((h16 >> (2 * ii)) & 0x0303u) * 0x00001010u) & 0x00300030u;
                        a[ii] = sub_half2_offset(((w >> (4 * ii)) & 0x000F000Fu) | hi | H2_1024, H2_1056);
                    }

                    float acc_sb[NT_MAX][4];
                    const int kp = act_k_pair_base + (4 * s + p) * 8 + t;
#pragma unroll
                    for (int nt = 0; nt < NT_MAX; ++nt) {
                        acc_sb[nt][0] = acc_sb[nt][1] = acc_sb[nt][2] = acc_sb[nt][3] = 0.0f;
                        const int c = nt * 8 + g;
                        uint32_t b[2] = {0, 0};
                        if (c < w_valid) {
                            const uint32_t * col_act = act_h2 + (size_t) (col0 + c) * (size_t) k_pairs_total;
                            b[0] = __ldg(&col_act[kp + 0]);
                            b[1] = __ldg(&col_act[kp + 4]);
                        }
                        mma_m16n8k16_f32(acc_sb[nt], a, b, acc_sb[nt]);
                    }

                    const int8_t sc0_b = (int8_t) ((sc0_pack >> (8 * p)) & 0xFFu);
                    const int8_t sc1_b = (int8_t) ((sc1_pack >> (8 * p)) & 0xFFu);
                    const float ds0 = d0_base * (float) sc0_b;
                    const float ds1 = d1_base * (float) sc1_b;
#pragma unroll
                    for (int nt = 0; nt < NT_MAX; ++nt) {
                        c_acc[nt][0] += ds0 * acc_sb[nt][0];
                        c_acc[nt][1] += ds0 * acc_sb[nt][1];
                        c_acc[nt][2] += ds1 * acc_sb[nt][2];
                        c_acc[nt][3] += ds1 * acc_sb[nt][3];
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_IQ4_NL) {
            const uint4 d0_u4 = __ldg((const uint4 *) tile_ptr + g);
            const uint4 d1_u4 = __ldg((const uint4 *) tile_ptr + g + 8);
            const uint4 * q_ptr = (const uint4 *) (tile_ptr + 256);
            const uint4 q0 = __ldg(&q_ptr[0 * 32 + lane]);
            const uint4 q1 = __ldg(&q_ptr[1 * 32 + lane]);
            const uint4 q2 = __ldg(&q_ptr[2 * 32 + lane]);
            const uint4 q3 = __ldg(&q_ptr[3 * 32 + lane]);
            const uint4 q_groups[4] = {q0, q1, q2, q3};
            ggml_half d0[8], d1[8];
            memcpy(d0, &d0_u4, 16);
            memcpy(d1, &d1_u4, 16);

#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t w_arr[4] = {q_groups[s].x, q_groups[s].y, q_groups[s].z, q_groups[s].w};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = 2 * s + sub;
                    float acc_sb[NT_MAX][4];
#pragma unroll
                    for (int nt = 0; nt < NT_MAX; ++nt) {
                        acc_sb[nt][0] = acc_sb[nt][1] = acc_sb[nt][2] = acc_sb[nt][3] = 0.0f;
                    }
#pragma unroll
                    for (int k_sub = 0; k_sub < 2; ++k_sub) {
                        const int p = 2 * sub + k_sub;
                        const uint32_t w = w_arr[p];
                        uint32_t a[4];
                        if constexpr (type == GGML_TYPE_IQ4_NL) {
                            iq4_decode_prmt(w, a);
                        } else {
                            a[0] = sub_half2_offset(((w >>  0) & 0x000F000Fu) | H2_1024, H2_1032);
                            a[1] = sub_half2_offset(((w >>  4) & 0x000F000Fu) | H2_1024, H2_1032);
                            a[2] = sub_half2_offset(((w >>  8) & 0x000F000Fu) | H2_1024, H2_1032);
                            a[3] = sub_half2_offset(((w >> 12) & 0x000F000Fu) | H2_1024, H2_1032);
                        }
                        const int kp = act_k_pair_base + (4 * s + p) * 8 + t;
#pragma unroll
                        for (int nt = 0; nt < NT_MAX; ++nt) {
                            const int c = nt * 8 + g;
                            uint32_t b[2] = {0, 0};
                            if (c < w_valid) {
                                const uint32_t * col_act = act_h2 + (size_t) (col0 + c) * (size_t) k_pairs_total;
                                b[0] = __ldg(&col_act[kp + 0]);
                                b[1] = __ldg(&col_act[kp + 4]);
                            }
                            mma_m16n8k16_f32(acc_sb[nt], a, b, acc_sb[nt]);
                        }
                    }
                    const float ds0 = __half2float(d0[sb]);
                    const float ds1 = __half2float(d1[sb]);
#pragma unroll
                    for (int nt = 0; nt < NT_MAX; ++nt) {
                        c_acc[nt][0] += ds0 * acc_sb[nt][0];
                        c_acc[nt][1] += ds0 * acc_sb[nt][1];
                        c_acc[nt][2] += ds1 * acc_sb[nt][2];
                        c_acc[nt][3] += ds1 * acc_sb[nt][3];
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q8_0) {
            const uint4 d0_u4 = __ldg((const uint4 *) tile_ptr + g);
            const uint4 d1_u4 = __ldg((const uint4 *) tile_ptr + g + 8);
            const uint4 * q_ptr = (const uint4 *) (tile_ptr + 256);
            ggml_half d0[8], d1[8];
            memcpy(d0, &d0_u4, 16);
            memcpy(d1, &d1_u4, 16);

#pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                const uint4 q_u4 = __ldg(&q_ptr[sb * 32 + lane]);
                const uint32_t words[4] = {q_u4.x, q_u4.y, q_u4.z, q_u4.w};
                float acc_sb[NT_MAX][4];
#pragma unroll
                for (int nt = 0; nt < NT_MAX; ++nt) {
                    acc_sb[nt][0] = acc_sb[nt][1] = acc_sb[nt][2] = acc_sb[nt][3] = 0.0f;
                }
#pragma unroll
                for (int k_sub = 0; k_sub < 2; ++k_sub) {
                    const uint32_t lo = words[2 * k_sub + 0];
                    const uint32_t hi = words[2 * k_sub + 1];
                    uint32_t a[4];
                    a[0] = sub_half2_offset(((lo >> 0) & 0x00FF00FFu) | H2_1024, H2_1152);
                    a[1] = sub_half2_offset(((lo >> 8) & 0x00FF00FFu) | H2_1024, H2_1152);
                    a[2] = sub_half2_offset(((hi >> 0) & 0x00FF00FFu) | H2_1024, H2_1152);
                    a[3] = sub_half2_offset(((hi >> 8) & 0x00FF00FFu) | H2_1024, H2_1152);

                    const int kp = act_k_pair_base + (2 * sb + k_sub) * 8 + t;
#pragma unroll
                    for (int nt = 0; nt < NT_MAX; ++nt) {
                        const int c = nt * 8 + g;
                        uint32_t b[2] = {0, 0};
                        if (c < w_valid) {
                            const uint32_t * col_act = act_h2 + (size_t) (col0 + c) * (size_t) k_pairs_total;
                            b[0] = __ldg(&col_act[kp + 0]);
                            b[1] = __ldg(&col_act[kp + 4]);
                        }
                        mma_m16n8k16_f32(acc_sb[nt], a, b, acc_sb[nt]);
                    }
                }
                const float ds0 = __half2float(d0[sb]);
                const float ds1 = __half2float(d1[sb]);
#pragma unroll
                for (int nt = 0; nt < NT_MAX; ++nt) {
                    c_acc[nt][0] += ds0 * acc_sb[nt][0];
                    c_acc[nt][1] += ds0 * acc_sb[nt][1];
                    c_acc[nt][2] += ds1 * acc_sb[nt][2];
                    c_acc[nt][3] += ds1 * acc_sb[nt][3];
                }
            }
        }
    }

    (void) H2_1024;
    (void) H2_1032;
    (void) H2_1056;
    (void) H2_1152;
    (void) sum_x;
    (void) n_sb_total;

    const int r_a = tm * MARLIN_TILE_M + g;
    const int r_b = tm * MARLIN_TILE_M + g + 8;
#pragma unroll
    for (int nt = 0; nt < NT_MAX; ++nt) {
        const int c0 = col0 + nt * 8 + 2 * t + 0;
        const int c1 = col0 + nt * 8 + 2 * t + 1;
        if (c0 < ne11) {
            if constexpr (SPLIT_Z) {
                atomicAdd(&dst[(size_t) c0 * (size_t) s1 + r_a], c_acc[nt][0]);
                atomicAdd(&dst[(size_t) c0 * (size_t) s1 + r_b], c_acc[nt][2]);
            } else {
                dst[(size_t) c0 * (size_t) s1 + r_a] = c_acc[nt][0];
                dst[(size_t) c0 * (size_t) s1 + r_b] = c_acc[nt][2];
            }
        }
        if (c1 < ne11) {
            if constexpr (SPLIT_Z) {
                atomicAdd(&dst[(size_t) c1 * (size_t) s1 + r_a], c_acc[nt][1]);
                atomicAdd(&dst[(size_t) c1 * (size_t) s1 + r_b], c_acc[nt][3]);
            } else {
                dst[(size_t) c1 * (size_t) s1 + r_a] = c_acc[nt][1];
                dst[(size_t) c1 * (size_t) s1 + r_b] = c_acc[nt][3];
            }
        }
    }
}

template <ggml_type type>
static void launch_repack_type(
        const char * src, char * dst, int n_tk, int n_tm, int64_t row_bytes, cudaStream_t stream) {
    dim3 grid(n_tk, n_tm, 1);
    dim3 block(32, 1, 1);
    marlin_repack_tile_kernel<type><<<grid, block, 0, stream>>>(src, dst, n_tk, n_tm, row_bytes);
}

static bool ensure_repacked(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, cudaStream_t stream) {
    const int dev = ctx.device;
    const uintptr_t key = (uintptr_t) src0->data;
    {
        std::lock_guard<std::mutex> lock(g_marlin_reg[dev].mtx);
        if (g_marlin_reg[dev].ptrs.find(key) != g_marlin_reg[dev].ptrs.end()) {
            return true;
        }
    }

    const size_t nbytes = ggml_nbytes(src0);
    const int n_tk = (int) (src0->ne[0] / MARLIN_TILE_K);
    const int n_tm = (int) (src0->ne[1] / MARLIN_TILE_M);
    const int64_t row_bytes = src0->nb[1];

    char * scratch = nullptr;
    bool owned_scratch = false;
    ggml_cuda_pool_alloc<char> pool_buf(ctx.pool());
    if (nbytes <= MARLIN_POOL_THRESHOLD) {
        scratch = pool_buf.alloc(nbytes);
    } else {
        CUDA_CHECK(cudaMalloc((void **) &scratch, nbytes));
        owned_scratch = true;
    }

    char * wptr = (char *) src0->data;
    switch (src0->type) {
        case GGML_TYPE_Q4_K:   launch_repack_type<GGML_TYPE_Q4_K>(wptr, scratch, n_tk, n_tm, row_bytes, stream); break;
        case GGML_TYPE_Q5_K:   launch_repack_type<GGML_TYPE_Q5_K>(wptr, scratch, n_tk, n_tm, row_bytes, stream); break;
        case GGML_TYPE_Q6_K:   launch_repack_type<GGML_TYPE_Q6_K>(wptr, scratch, n_tk, n_tm, row_bytes, stream); break;
        case GGML_TYPE_IQ4_XS: launch_repack_type<GGML_TYPE_IQ4_XS>(wptr, scratch, n_tk, n_tm, row_bytes, stream); break;
        case GGML_TYPE_Q8_0:   launch_repack_type<GGML_TYPE_Q8_0>(wptr, scratch, n_tk, n_tm, row_bytes, stream); break;
        case GGML_TYPE_Q4_0:   launch_repack_type<GGML_TYPE_Q4_0>(wptr, scratch, n_tk, n_tm, row_bytes, stream); break;
        case GGML_TYPE_IQ4_NL: launch_repack_type<GGML_TYPE_IQ4_NL>(wptr, scratch, n_tk, n_tm, row_bytes, stream); break;
        default:
            if (owned_scratch) CUDA_CHECK(cudaFree(scratch));
            return false;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(wptr, scratch, nbytes, cudaMemcpyDeviceToDevice, stream));
    if (owned_scratch) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(scratch));
    }

    std::lock_guard<std::mutex> lock(g_marlin_reg[dev].mtx);
    g_marlin_reg[dev].ptrs[key] = nbytes;
    return true;
}

template <ggml_type type>
static void dispatch_marlin_gemm(
        ggml_backend_cuda_context & ctx,
        const char * src0_d, const float * src1_d, float * dst_d,
        int ne00, int ne01, int ne11, int64_t s11, int64_t s1, cudaStream_t stream) {
    constexpr bool need_sumx = (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K);
    const size_t n_h2 = (size_t) ne11 * (size_t) (ne00 >> 1);
    const size_t n_sx = need_sumx ? (size_t) ne11 * (size_t) (ne00 >> 5) : 0;
    const size_t prep_bytes = n_h2 * sizeof(uint32_t) + n_sx * sizeof(float);

    ggml_cuda_pool_alloc<char> prep_buf(ctx.pool(), prep_bytes);
    uint32_t * act_h2 = (uint32_t *) prep_buf.get();
    float * sum_x = need_sumx ? (float *) (act_h2 + n_h2) : nullptr;

    {
        const dim3 prep_grid((ne00 / 2 + 255) / 256, ne11, 1);
        const dim3 prep_block(256, 1, 1);
        marlin_prep_act_kernel<need_sumx><<<prep_grid, prep_block, 0, stream>>>(
            src1_d, act_h2, sum_x, ne00, ne11, s11);
    }

    const int n_tk = ne00 / MARLIN_TILE_K;
    const int n_m32 = (ne01 + 31) / 32;
    const int nt_max = (ne11 <= 8) ? 1 : 2;
    const int n_col_blocks = (ne11 + nt_max * 8 - 1) / (nt_max * 8);

    int split_z = 1;
    if (s1 == ne01 && n_m32 * n_col_blocks < 56 && n_tk >= 4) {
        split_z = (n_m32 * n_col_blocks <= 16 && n_tk >= 8) ? 4 : 2;
    }
    if (split_z > 1) {
        CUDA_CHECK(cudaMemsetAsync(dst_d, 0, (size_t) ne11 * (size_t) s1 * sizeof(float), stream));
    }

    const dim3 grid(n_m32, n_col_blocks, split_z);
    const dim3 block(32, 2, 1);

    if (nt_max == 1) {
        if (split_z > 1) {
            marlin_gemm_kernel<type, 1, true><<<grid, block, 0, stream>>>(
                src0_d, act_h2, sum_x, dst_d, ne00, ne01, ne11, s1, n_tk);
        } else {
            marlin_gemm_kernel<type, 1, false><<<grid, block, 0, stream>>>(
                src0_d, act_h2, sum_x, dst_d, ne00, ne01, ne11, s1, n_tk);
        }
    } else {
        if (split_z > 1) {
            marlin_gemm_kernel<type, 2, true><<<grid, block, 0, stream>>>(
                src0_d, act_h2, sum_x, dst_d, ne00, ne01, ne11, s1, n_tk);
        } else {
            marlin_gemm_kernel<type, 2, false><<<grid, block, 0, stream>>>(
                src0_d, act_h2, sum_x, dst_d, ne00, ne01, ne11, s1, n_tk);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool ggml_cuda_marlin_supported_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_marlin_is_repacked(int device, const void * data) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !data) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_marlin_reg[device].mtx);
    return g_marlin_reg[device].ptrs.find((uintptr_t) data) != g_marlin_reg[device].ptrs.end();
}

void ggml_cuda_marlin_invalidate_range(int device, const void * base, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !base || size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_marlin_reg[device].mtx);
    auto & map = g_marlin_reg[device].ptrs;
    for (auto it = map.begin(); it != map.end(); ) {
        if (it->first >= lo && it->first < hi) {
            it = map.erase(it);
        } else {
            ++it;
        }
    }
}

bool ggml_cuda_marlin_can_use(
        int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MARLIN") != nullptr &&
                                 std::atoi(getenv("GGML_CUDA_DISABLE_MARLIN")) != 0;
    if (disabled) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (!ggml_cuda_marlin_supported_type(src0->type)) {
        return false;
    }
    if (src0->op != GGML_OP_NONE || src0->view_src != nullptr || !ggml_is_contiguous(src0)) {
        return false;
    }
    if (src0->buffer == nullptr ||
        ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src1)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] % MARLIN_TILE_K != 0 || src0->ne[1] % MARLIN_TILE_M != 0) {
        return false;
    }
    if (std::strstr(src0->name, "embd") != nullptr) {
        return false;
    }
    return true;
}

bool ggml_cuda_marlin_mul_mat(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_marlin_can_use(cc, src0, src1, dst)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    if (!ensure_repacked(ctx, src0, stream)) {
        return false;
    }

    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t s1  = dst->nb[1]  / sizeof(float);
    const char * src0_d = (const char *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float * dst_d = (float *) dst->data;

    switch (src0->type) {
        case GGML_TYPE_Q4_K:   dispatch_marlin_gemm<GGML_TYPE_Q4_K>(ctx, src0_d, src1_d, dst_d, src0->ne[0], src0->ne[1], src1->ne[1], s11, s1, stream); break;
        case GGML_TYPE_Q5_K:   dispatch_marlin_gemm<GGML_TYPE_Q5_K>(ctx, src0_d, src1_d, dst_d, src0->ne[0], src0->ne[1], src1->ne[1], s11, s1, stream); break;
        case GGML_TYPE_Q6_K:   dispatch_marlin_gemm<GGML_TYPE_Q6_K>(ctx, src0_d, src1_d, dst_d, src0->ne[0], src0->ne[1], src1->ne[1], s11, s1, stream); break;
        case GGML_TYPE_IQ4_XS: dispatch_marlin_gemm<GGML_TYPE_IQ4_XS>(ctx, src0_d, src1_d, dst_d, src0->ne[0], src0->ne[1], src1->ne[1], s11, s1, stream); break;
        case GGML_TYPE_Q8_0:   dispatch_marlin_gemm<GGML_TYPE_Q8_0>(ctx, src0_d, src1_d, dst_d, src0->ne[0], src0->ne[1], src1->ne[1], s11, s1, stream); break;
        case GGML_TYPE_Q4_0:   dispatch_marlin_gemm<GGML_TYPE_Q4_0>(ctx, src0_d, src1_d, dst_d, src0->ne[0], src0->ne[1], src1->ne[1], s11, s1, stream); break;
        case GGML_TYPE_IQ4_NL: dispatch_marlin_gemm<GGML_TYPE_IQ4_NL>(ctx, src0_d, src1_d, dst_d, src0->ne[0], src0->ne[1], src1->ne[1], s11, s1, stream); break;
        default: return false;
    }
    return true;
}

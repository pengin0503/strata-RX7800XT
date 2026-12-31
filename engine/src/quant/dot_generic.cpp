// src/quant/dot_generic.cpp - the Generic-contract dot products: one weight row against one quantized activation row, plain C++.
//
// Derived from ggml-cpu's `ggml_vec_dot_*_generic` (llama.cpp ggml/src/ggml-cpu/quants.c at 3cf03257f219afbe7334045ff7c6a06ac68c627d,
// Copyright (c) 2023-2026 The ggml authors, MIT; third_party/strata-ggml/LICENSE), ported to C++ and to the layer's signature.  These are the
// layer's scalar REFERENCE: what a build without SIMD gives (ggml's STRATA_ISA_FLOOR=none flavour), and what the self-checks compare against.
// Float accumulation is sequential in block order, exactly as in ggml's `_generic` code.
#define STRATA_QUANT_TABLES
#include "internal.hpp"
#include "dot_guard.hpp"

#include <cassert>
#include <cstdlib>

#include "registry.hpp"
#include "strata/quant/dot.hpp"

namespace strata::quant {
namespace generic {

#define STRATA_DOT_GUARD(n, s, vx, vy) \
    do { \
        if ((s) == nullptr) [[unlikely]] return; \
        if ((n) <= 0 || (vx) == nullptr || (vy) == nullptr) [[unlikely]] { *(s) = 0.0f; return; } \
    } while (0)

namespace {

template <size_t Bytes>
inline void prefetch_l1(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    const char* p = static_cast<const char*>(ptr);
    __builtin_prefetch(p, 0, 3);
    if constexpr (Bytes > 64)  __builtin_prefetch(p + 64,  0, 3);
    if constexpr (Bytes > 128) __builtin_prefetch(p + 128, 0, 3);
    if constexpr (Bytes > 192) __builtin_prefetch(p + 192, 0, 3);
    if constexpr (Bytes > 256) __builtin_prefetch(p + 256, 0, 3);
#else
    (void) ptr;
#endif
}

inline void unpack_k45_scales_mins_scalar(const uint8_t* STRATA_RESTRICT sc, uint32_t utmp[4]) noexcept {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f;
    static constexpr uint32_t kmask2 = 0x0f0f0f0f;
    static constexpr uint32_t kmask3 = 0x03030303;
    std::memcpy(utmp, sc, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
}

inline void accum_q8_a_8(const int8_t* STRATA_RESTRICT q8, const int8_t* STRATA_RESTRICT a,
                         int32_t scale, int32_t aux32[8]) noexcept {
    for (int l = 0; l < 8; ++l) {
        aux32[l] += scale * static_cast<int32_t>(static_cast<int16_t>(q8[l] * a[l]));
    }
}

inline void accum_q8_a_n(const int8_t* STRATA_RESTRICT& q8, const int8_t*& a, int32_t scale, int32_t aux32[8], int chunks8) noexcept {
    for (int c = 0; c < chunks8; ++c) {
        accum_q8_a_8(q8, a, scale, aux32);
        q8 += 8;
        a  += 8;
    }
}

inline int32_t dot_signed_grid8(const uint8_t* STRATA_RESTRICT grid, const int8_t* STRATA_RESTRICT q8, uint8_t signs) noexcept {
    int32_t sumi = 0;
    for (int j = 0; j < 8; ++j) {
        sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
    }
    return sumi;
}

inline int32_t dot_signed_grid4x2(const uint8_t* STRATA_RESTRICT grid1, const uint8_t* STRATA_RESTRICT grid2,
                                  const int8_t* STRATA_RESTRICT q8, uint8_t signs) noexcept {
    int32_t sumi = 0;
    for (int j = 0; j < 4; ++j) {
        sumi += grid1[j] * q8[j + 0] * (signs & kmask_iq2xs[j + 0] ? -1 : 1);
        sumi += grid2[j] * q8[j + 4] * (signs & kmask_iq2xs[j + 4] ? -1 : 1);
    }
    return sumi;
}

inline int32_t dot_iq3_s_sub32(uint8_t qh_byte, const uint8_t* STRATA_RESTRICT qs,
                               const uint8_t* STRATA_RESTRICT signs, const int8_t* STRATA_RESTRICT q8) noexcept {
    int32_t sumi = 0;
    for (int l = 0; l < 4; ++l) {
        const uint8_t* grid1 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 0] | ((qh_byte << (8 - 2 * l)) & 256)));
        const uint8_t* grid2 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 1] | ((qh_byte << (7 - 2 * l)) & 256)));
        sumi += dot_signed_grid4x2(grid1, grid2, q8 + 8 * l, signs[l]);
    }
    return sumi;
}

inline int dot_iq4_nl_32(const uint8_t* STRATA_RESTRICT qs, const int8_t* STRATA_RESTRICT q8) noexcept {
    int sumi1 = 0, sumi2 = 0;
    for (int j = 0; j < 16; ++j) {
        sumi1 += q8[j +  0] * kvalues_iq4nl[qs[j] & 0xf];
        sumi2 += q8[j + 16] * kvalues_iq4nl[qs[j] >>  4];
    }
    return sumi1 + sumi2;
}

}  // namespace

void dot_q2_0_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    const int qk = QK2_0;
    const int nb = n / qk;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    if ((n % qk) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_q2_0* STRATA_RESTRICT x = (const block_q2_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        if (i + 4 < nb) {
            prefetch_l1<sizeof(block_q2_0)>(&x[i + 4]);
            prefetch_l1<2 * sizeof(block_q8_0)>(&y[(i + 4) * 2]);
        }
        const float d0 = fp16_to_fp32(x[i].d);

        float sumi = 0.0f;

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * STRATA_RESTRICT yb = &y[i * 2 + k];
            const float d1 = fp16_to_fp32(yb->d);
            int sumi_block = 0;

            const uint8_t * STRATA_RESTRICT qs = &x[i].qs[k * 8];
            const int8_t  * STRATA_RESTRICT qy = yb->qs;

            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                // Extract 4 two-bit values, map {0,1,2,3} -> {-1,0,1,2}
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void dot_q4_0_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    const int qk = QK8_0;
    const int nb = n / qk;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    if ((n % qk) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_q4_0* STRATA_RESTRICT x = (const block_q4_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            prefetch_l1<sizeof(block_q4_0)>(&x[ib + 4]);
            prefetch_l1<sizeof(block_q8_0)>(&y[ib + 4]);
        }
        const uint8_t* STRATA_RESTRICT qx = x[ib].qs;
        const int8_t*  STRATA_RESTRICT qy = y[ib].qs;
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t b = qx[j];
            const int v0 = (b & 0x0F) - 8;
            const int v1 = (b >>   4) - 8;

            sumi0 += (v0 * qy[j]);
            sumi1 += (v1 * qy[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*fp16_to_fp32(x[ib].d)*fp16_to_fp32(y[ib].d);
    }

    *s = sumf;
}

void dot_q4_1_q8_1_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    const int qk = QK8_1;
    const int nb = n / qk;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    if ((n % qk) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_q4_1* STRATA_RESTRICT x = (const block_q4_1*) vx;
    const block_q8_1* STRATA_RESTRICT y = (const block_q8_1*) vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            prefetch_l1<sizeof(block_q4_1)>(&x[ib + 4]);
            prefetch_l1<sizeof(block_q8_1)>(&y[ib + 4]);
        }
        const uint8_t* STRATA_RESTRICT qx = x[ib].qs;
        const int8_t*  STRATA_RESTRICT qy = y[ib].qs;
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t b = qx[j];
            const int v0 = (b & 0x0F);
            const int v1 = (b >>   4);

            sumi0 += (v0 * qy[j]);
            sumi1 += (v1 * qy[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (fp16_to_fp32(x[ib].d)*fp16_to_fp32(y[ib].d))*sumi + fp16_to_fp32(x[ib].m)*fp16_to_fp32(y[ib].s);
    }

    *s = sumf;
}

void dot_q5_0_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    const int qk = QK8_0;
    const int nb = n / qk;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    int ib = 0;
    float sumf = 0;

    if ((n % qk) != 0) [[unlikely]] { *s = 0.0f; return; }
    assert(qk == QK5_0);

    const block_q5_0* STRATA_RESTRICT x = (const block_q5_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    for (; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            prefetch_l1<sizeof(block_q5_0)>(&x[ib + 4]);
            prefetch_l1<sizeof(block_q8_0)>(&y[ib + 4]);
        }
        uint32_t qh;
        std::memcpy(&qh, x[ib].qh, sizeof(qh));
        const uint8_t* STRATA_RESTRICT qx = x[ib].qs;
        const int8_t*  STRATA_RESTRICT qy = y[ib].qs;

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));
            const uint8_t b = qx[j];

            const int32_t x0 = (int8_t)(((b & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((b >>   4) | xh_1) - 16);

            sumi0 += (x0 * qy[j]);
            sumi1 += (x1 * qy[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (fp16_to_fp32(x[ib].d)*fp16_to_fp32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void dot_q5_1_q8_1_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    const int qk = QK8_1;
    const int nb = n / qk;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    int ib = 0;
    float sumf = 0;

    if ((n % qk) != 0) [[unlikely]] { *s = 0.0f; return; }
    assert(qk == QK5_1);

    const block_q5_1* STRATA_RESTRICT x = (const block_q5_1*) vx;
    const block_q8_1* STRATA_RESTRICT y = (const block_q8_1*) vy;

    for (; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            prefetch_l1<sizeof(block_q5_1)>(&x[ib + 4]);
            prefetch_l1<sizeof(block_q8_1)>(&y[ib + 4]);
        }
        uint32_t qh;
        std::memcpy(&qh, x[ib].qh, sizeof(qh));
        const uint8_t* STRATA_RESTRICT qx = x[ib].qs;
        const int8_t*  STRATA_RESTRICT qy = y[ib].qs;

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;
            const uint8_t b = qx[j];

            const int32_t x0 = (b & 0xF) | xh_0;
            const int32_t x1 = (b >>  4) | xh_1;

            sumi0 += (x0 * qy[j]);
            sumi1 += (x1 * qy[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (fp16_to_fp32(x[ib].d)*fp16_to_fp32(y[ib].d))*sumi + fp16_to_fp32(x[ib].m)*fp16_to_fp32(y[ib].s);
    }

    *s = sumf;
}

void dot_q8_0_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    const int qk = QK8_0;
    const int nb = n / qk;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    if ((n % qk) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_q8_0* STRATA_RESTRICT x = (const block_q8_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            prefetch_l1<sizeof(block_q8_0)>(&x[ib + 4]);
            prefetch_l1<sizeof(block_q8_0)>(&y[ib + 4]);
        }
        const int8_t* STRATA_RESTRICT qx = x[ib].qs;
        const int8_t* STRATA_RESTRICT qy = y[ib].qs;
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += qx[j]*qy[j];
        }

        sumf += sumi*(fp16_to_fp32(x[ib].d)*fp16_to_fp32(y[ib].d));
    }

    *s = sumf;
}

void dot_iq4_nl_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK4_NL) != 0) [[unlikely]] { *s = 0.0f; return; }
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl* STRATA_RESTRICT x = (const block_iq4_nl*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const int nb = n / QK4_NL;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    float sumf = 0;
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            prefetch_l1<sizeof(block_iq4_nl)>(&x[ib + 4]);
            prefetch_l1<sizeof(block_q8_0)>(&y[ib + 4]);
        }
        const float d = fp16_to_fp32(y[ib].d)*fp16_to_fp32(x[ib].d);
        sumf += d * dot_iq4_nl_32(x[ib].qs, y[ib].qs);
    }
    *s = sumf;
}

void dot_mxfp4_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_MXFP4) != 0) [[unlikely]] { *s = 0.0f; return; }
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4* STRATA_RESTRICT x = (const block_mxfp4*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const int nb = n / QK_MXFP4;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            prefetch_l1<sizeof(block_mxfp4)>(&x[ib + 4]);
            prefetch_l1<sizeof(block_q8_0)>(&y[ib + 4]);
        }
        const float d = fp16_to_fp32(y[ib].d)*e8m0_to_fp32_half(x[ib].e);
        const uint8_t* STRATA_RESTRICT qx = x[ib].qs;
        const int8_t*  STRATA_RESTRICT qy = y[ib].qs;

        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            const uint8_t b = qx[j];
            sumi1 += qy[j +          0] * kvalues_mxfp4[b & 0xf];
            sumi2 += qy[j + QK_MXFP4/2] * kvalues_mxfp4[b >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void dot_nvfp4_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_NVFP4) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_nvfp4* STRATA_RESTRICT x = (const block_nvfp4*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const int nb = n / QK_NVFP4;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    float sumf = 0;

    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            prefetch_l1<sizeof(block_nvfp4)>(&x[ib + 4]);
            prefetch_l1<2 * sizeof(block_q8_0)>(&y[(ib + 4) * 2]);
        }
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = ue4m3_to_fp32(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off   = (s_idx % 2) * QK_NVFP4_SUB;
            const block_q8_0& yb = y[2*ib + q8_block];
            const float dy = fp16_to_fp32(yb.d);
            const uint8_t* STRATA_RESTRICT qx = x[ib].qs + s_idx * (QK_NVFP4_SUB / 2);
            const int8_t*  STRATA_RESTRICT qy = yb.qs + q8_off;

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = qx[j];
                sumi_lo += qy[j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += qy[j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }

            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
    *s = sumf;
}

void dot_q2_K_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_q2_K* STRATA_RESTRICT x = (const block_q2_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_q2_K)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }

        const uint8_t * q2 = x[i].qs;
        const  int8_t * q8 = y[i].qs;
        const uint8_t * sc = x[i].scales;

        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        const float dall = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * fp16_to_fp32(x[i].dmin);

        int isum = 0;
        int is = 0;
        int d;
        for (int k = 0; k < QK_K/128; ++k) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                d = sc[is++] & 0xF;
                int isuml = 0;
                for (int l =  0; l < 16; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                d = sc[is++] & 0xF;
                isuml = 0;
                for (int l = 16; l < 32; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf += dall * isum - dmin * summs;
    }
    *s = sumf;
}

void dot_q3_K_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K* STRATA_RESTRICT x = (const block_q3_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    alignas(32) int8_t  aux8[QK_K];
    alignas(32) float   sums [8];
    alignas(32) int32_t aux32[8];
    std::memset(sums, 0, 8*sizeof(float));

    uint32_t auxs[4];
    const int8_t * scales = (const int8_t*)auxs;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_q3_K)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }
        const uint8_t * STRATA_RESTRICT q3 = x[i].qs;
        const uint8_t * STRATA_RESTRICT hm = x[i].hmask;
        const  int8_t * STRATA_RESTRICT q8 = y[i].qs;
        std::memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * STRATA_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K; j += 128) {
            for (int shift = 0; shift < 8; shift += 2) {
                for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>(((q3[l] >> shift) & 3) - (hm[l] & m ? 0 : 4));
                a += 32;
                m <<= 1;
            }
            q3 += 32;
        }
        const int8_t* ap = aux8;

        std::memcpy(auxs, x[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int j = 0; j < QK_K/16; ++j) {
            accum_q8_a_n(q8, ap, scales[j] - 32, aux32, 2);
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void dot_q4_K_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_q4_K* STRATA_RESTRICT x = (const block_q4_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    uint32_t utmp[4];
    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    alignas(32) int8_t  aux8[QK_K];
    alignas(32) float   sums [8];
    alignas(32) int32_t aux32[8];
    std::memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_q4_K)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }
        const uint8_t * STRATA_RESTRICT q4 = x[i].qs;
        const  int8_t * STRATA_RESTRICT q8 = y[i].qs;
        std::memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * STRATA_RESTRICT a = aux8;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            a += 32;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            a += 32; q4 += 32;
        }
        unpack_k45_scales_mins_scalar(x[i].scales, utmp);

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        const int8_t* ap = aux8;
        for (int j = 0; j < QK_K/32; ++j) {
            accum_q8_a_n(q8, ap, scales[j], aux32, 4);
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void dot_q5_K_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_q5_K* STRATA_RESTRICT x = (const block_q5_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    uint32_t utmp[4];
    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    alignas(32) int8_t  aux8[QK_K];
    alignas(32) float   sums [8];
    alignas(32) int32_t aux32[8];
    std::memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_q5_K)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }
        const uint8_t * STRATA_RESTRICT q4 = x[i].qs;
        const uint8_t * STRATA_RESTRICT hm = x[i].qh;
        const  int8_t * STRATA_RESTRICT q8 = y[i].qs;
        std::memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * STRATA_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>((q4[l] & 0xF) + (hm[l] & m ? 16 : 0));
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>((q4[l]  >> 4) + (hm[l] & m ? 16 : 0));
            a += 32; m <<= 1;
            q4 += 32;
        }
        unpack_k45_scales_mins_scalar(x[i].scales, utmp);

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        const int8_t* ap = aux8;
        for (int j = 0; j < QK_K/32; ++j) {
            accum_q8_a_n(q8, ap, scales[j], aux32, 4);
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void dot_q6_K_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_q6_K* STRATA_RESTRICT x = (const block_q6_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    alignas(32) int8_t  aux8[QK_K];
    alignas(32) float   sums [8];
    alignas(32) int32_t aux32[8];
    std::memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_q6_K)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }
        const uint8_t * STRATA_RESTRICT q4 = x[i].ql;
        const uint8_t * STRATA_RESTRICT qh = x[i].qh;
        const  int8_t * STRATA_RESTRICT q8 = y[i].qs;
        std::memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * STRATA_RESTRICT a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a  += 128;
            q4 += 64;
            qh += 32;
        }
        const int8_t* ap = aux8;
        for (int j = 0; j < QK_K/16; ++j) {
            accum_q8_a_n(q8, ap, x[i].scales[j], aux32, 2);
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void dot_iq1_s_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_iq1_s* STRATA_RESTRICT x = (const block_iq1_s*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    float sumf = 0;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_iq1_s)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = 2*((qh[ib] >> 12) & 7) + 1;
            const int delta = qh[ib] & 0x8000 ? -1 : 1;
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh[ib] >> 3*l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) {
                    lsum += q8[j] * grid[j];
                }
                q8 += 8;
            }
            sumi  += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]);
            qs += 4;
        }

        sumf += fp16_to_fp32(x[i].d) * y[i].d * (sumi + IQ1S_DELTA * sumi1);
    }

    *s = sumf;
}

void dot_iq1_m_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_iq1_m* STRATA_RESTRICT x = (const block_iq1_m*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    int sum1[2], sum2[2], delta[4];

    float sumf = 0;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_iq1_m)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        uint16_t sc[4];
        std::memcpy(sc, x[i].scales, sizeof(sc));

        const uint16_t scale_u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));

        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            delta[0] = qh[0] & 0x08 ? -1 : 1;
            delta[1] = qh[0] & 0x80 ? -1 : 1;
            delta[2] = qh[1] & 0x08 ? -1 : 1;
            delta[3] = qh[1] & 0x80 ? -1 : 1;
            sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((uint16_t)qh[l/2] << (8 - 4*(l%2))) & 0x700)));
                int lsum1 = 0, lsum2 = 0;
                for (int j = 0; j < 8; ++j) {
                    lsum1 += q8[j] * grid[j];
                    lsum2 += q8[j];
                }
                q8 += 8;
                sum1[l/2] += lsum1;
                sum2[l/2] += lsum2*delta[l];
            }

            const int ls1 = 2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1;
            const int ls2 = 2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1;

            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
            qs += 4;
            qh += 2;
        }

        sumf += fp16_to_fp32(scale_u16) * y[i].d * (sumi1 + IQ1M_DELTA * sumi2);
    }

    *s = sumf;
}

void dot_iq2_xxs_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_iq2_xxs* STRATA_RESTRICT x = (const block_iq2_xxs*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_iq2_xxs)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint16_t * STRATA_RESTRICT q2 = x[i].qs;
        const int8_t   * STRATA_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            std::memcpy(aux32, q2, 2*sizeof(uint32_t));
            q2 += 4;
            const uint32_t ls = 2*(aux32[1] >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                sumi += dot_signed_grid8(grid, q8, signs);
                q8 += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void dot_iq2_xs_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_iq2_xs* STRATA_RESTRICT x = (const block_iq2_xs*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_iq2_xs)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint16_t * STRATA_RESTRICT q2 = x[i].qs;
        const uint8_t  * STRATA_RESTRICT sc = x[i].scales;
        const int8_t   * STRATA_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint16_t ls[2] = {
                static_cast<uint16_t>(2 * (sc[ib32] & 0xf) + 1),
                static_cast<uint16_t>(2 * (sc[ib32] >>  4) + 1),
            };
            for (int h = 0; h < 2; ++h) {
                int32_t sumi = 0;
                for (int l = 2 * h; l < 2 * h + 2; ++l) {
                    const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                    const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                    sumi += dot_signed_grid8(grid, q8, signs);
                    q8 += 8;
                }
                bsum += sumi * ls[h];
            }
            q2 += 4;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void dot_iq2_s_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_iq2_s* STRATA_RESTRICT x = (const block_iq2_s*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    float sumf = 0;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_iq2_s)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }

        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const int8_t  * q8 = y[i].qs;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = qs + QK_K/8;

        int bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const int ls[2] = {
                1 + 2 * (x[i].scales[ib32] & 0xf),
                1 + 2 * (x[i].scales[ib32] >>  4),
            };
            for (int h = 0; h < 2; ++h) {
                int sumi = 0;
                for (int l = 2 * h; l < 2 * h + 2; ++l) {
                    const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | ((static_cast<uint32_t>(qh[ib32]) << (8 - 2*l)) & 0x300u)));
                    sumi += dot_signed_grid8(grid, q8, signs[l]);
                    q8 += 8;
                }
                bsum += ls[h] * sumi;
            }
            qs += 4;
            signs += 4;
        }

        sumf += d * bsum;
    }

    *s = 0.125f * sumf;
}

void dot_iq3_xxs_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_iq3_xxs* STRATA_RESTRICT x = (const block_iq3_xxs*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    uint32_t aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_iq3_xxs)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t * STRATA_RESTRICT q3 = x[i].qs;
        const uint8_t * STRATA_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * STRATA_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            std::memcpy(&aux32, gas, sizeof(uint32_t)); gas += sizeof(uint32_t);
            const uint32_t ls = 2*(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*l+0]);
                const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*l+1]);
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                sumi += dot_signed_grid4x2(grid1, grid2, q8, signs);
                q8 += 8;
            }
            q3 += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.25f * sumf;
}

void dot_iq3_s_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_iq3_s* STRATA_RESTRICT x = (const block_iq3_s*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1<sizeof(block_iq3_s)>(&x[i + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[i + 2]);
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t * STRATA_RESTRICT qs = x[i].qs;
        const uint8_t * STRATA_RESTRICT qh = x[i].qh;
        const uint8_t * STRATA_RESTRICT signs = x[i].signs;
        const int8_t  * STRATA_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const uint32_t ls1 = 2*(x[i].scales[ib32/2] & 0xf) + 1;
            const uint32_t ls2 = 2*(x[i].scales[ib32/2] >>  4) + 1;
            bsum += dot_iq3_s_sub32(qh[ib32 + 0], qs, signs, q8) * ls1;
            qs += 8; signs += 4; q8 += 32;
            bsum += dot_iq3_s_sub32(qh[ib32 + 1], qs, signs, q8) * ls2;
            qs += 8; signs += 4; q8 += 32;
        }
        sumf += d * bsum;
    }
    *s = sumf;
}

void dot_iq4_xs_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    STRATA_DOT_GUARD(n, s, vx, vy);
    if ((n % QK_K) != 0) [[unlikely]] { *s = 0.0f; return; }

    const block_iq4_xs* STRATA_RESTRICT x = (const block_iq4_xs*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;
    if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        if (ibl + 2 < nb) {
            prefetch_l1<sizeof(block_iq4_xs)>(&x[ibl + 2]);
            prefetch_l1<sizeof(block_q8_K)>(&y[ibl + 2]);
        }
        const float d4d8 = fp16_to_fp32(x[ibl].d) * y[ibl].d;
        uint16_t h = x[ibl].scales_h;
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint8_t ls1 = (x[ibl].scales_l[ib/2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (x[ibl].scales_l[ib/2] >>  4) | ((h << 2) & 0x30);
            h >>= 4;
            sumf += (d4d8 * (ls1 - 32)) * dot_iq4_nl_32(qs, q8);
            qs += 16; q8 += 32;
            sumf += (d4d8 * (ls2 - 32)) * dot_iq4_nl_32(qs, q8);
            qs += 16; q8 += 32;
        }
    }
    *s = sumf;
}

}  // namespace generic

namespace {
#define ENTRY(T, ACT, NAME) {generic::dot_##NAME##_generic, Type::T, Type::ACT, Arith::Generic, Isa::Scalar, "generic_" #NAME}
const DotKernel kGeneric[] = {
    ENTRY(Q2_0, Q8_0, q2_0_q8_0),   ENTRY(Q4_0, Q8_0, q4_0_q8_0),   ENTRY(Q4_1, Q8_1, q4_1_q8_1),   ENTRY(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY(Q5_1, Q8_1, q5_1_q8_1),   ENTRY(Q8_0, Q8_0, q8_0_q8_0),   ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0), ENTRY(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY(NVFP4, Q8_0, nvfp4_q8_0), ENTRY(Q2_K, Q8_K, q2_K_q8_K),   ENTRY(Q3_K, Q8_K, q3_K_q8_K),   ENTRY(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY(Q5_K, Q8_K, q5_K_q8_K),   ENTRY(Q6_K, Q8_K, q6_K_q8_K),   ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),  ENTRY(IQ1_M, Q8_K, iq1_m_q8_K),
    ENTRY(IQ2_XXS, Q8_K, iq2_xxs_q8_K), ENTRY(IQ2_XS, Q8_K, iq2_xs_q8_K), ENTRY(IQ2_S, Q8_K, iq2_s_q8_K), ENTRY(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY(IQ3_S, Q8_K, iq3_s_q8_K), ENTRY(IQ4_XS, Q8_K, iq4_xs_q8_K),
};
#undef ENTRY
}  // namespace

DotTable generic_dot_table() noexcept { return {kGeneric, (int) (sizeof kGeneric / sizeof kGeneric[0])}; }

void dot_ref(Type w, int n, float* s, const void* wrow, const void* act) {
    for (const DotKernel& k : kGeneric)
        if (k.weight == w) {
            k.fn(n, s, wrow, act);
            return;
        }
    std::abort();
}

}  // namespace strata::quant

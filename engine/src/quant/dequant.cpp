// src/quant/dequant.cpp - block -> float row dequantizers.
//
// Derived from ggml's `dequantize_row_*` (llama.cpp ggml/src/ggml-quants.c at 3cf03257f219afbe7334045ff7c6a06ac68c627d, Copyright (c) 2023-2026 The ggml
// authors, MIT; third_party/strata-ggml/LICENSE).  Scalar and exact: the same float operations as ggml's, so a requantizer built on them (--mtp-q4) gives
// the same bytes.  fp16 -> fp32 conversions are exact whatever the instruction set.
#define STRATA_QUANT_TABLES
#include "internal.hpp"

#include <cassert>
#include <cstring>
#include <limits>

#include "strata/quant/dequant.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/e4m3fn.hpp"
#include "strata/quant/legacy_block_decode.hpp"
#include "strata/quant/gguf_wire_layout.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#include <type_traits>
#define STRATA_PREPARED_HALF_X86 1
#endif

namespace strata::quant {
namespace {

using DequantFn = void (*)(const void*, float*, int64_t);

template <Type T, typename BlockT, void (*Fn)(const BlockT* STRATA_RESTRICT, float* STRATA_RESTRICT, int64_t)>
void dequant_adapt(const void* src, float* dst, int64_t n) {
    if (src == nullptr || dst == nullptr || n <= 0) [[unlikely]] return;
    constexpr auto layout=[] {
        for (const auto& entry : kGgufWireLayouts)
            if (entry.id==static_cast<uint32_t>(T)) return entry;
        return GgufWireLayout{};
    }();
    static_assert(layout.elements>0 && layout.bytes==sizeof(BlockT),"CPU decode block disagrees with physical wire layout");
    if constexpr (alignof(BlockT)>1) {
        // Packed payloads can be embedded at arbitrary byte offsets. Copy
        // only in the rare unaligned case; the ordinary mapped/aligned
        // row takes the same vectorizable whole-row reference path.
        if (reinterpret_cast<uintptr_t>(src)%alignof(BlockT)) [[unlikely]] {
            const auto* p=static_cast<const uint8_t*>(src);
            for (int64_t i=0;i<n;i+=layout.elements,p+=sizeof(BlockT)) {
                BlockT local;
                std::memcpy(&local,p,sizeof(local));
                Fn(&local,dst+i,layout.elements);
            }
            return;
        }
    }
    Fn(static_cast<const BlockT*>(src), dst, n);
}

inline void prefetch_dequant(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void) p;
#endif
}

#define STRATA_DEQUANT_GUARD(QK)                                                       \
    if (x == nullptr || y == nullptr || k <= 0 || (k % (QK)) != 0) [[unlikely]] return; \
    const int64_t nb = k / (QK)

inline void get_scale_min_k4(int j, const uint8_t* STRATA_RESTRICT q, uint8_t* STRATA_RESTRICT d, uint8_t* STRATA_RESTRICT m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// A float sign flip, not a signed-byte conversion: preserve signed zero
// and IEEE NaN payload bits, including when the block scale is negative.
inline float xor_grid_sign(float v, uint8_t signs, unsigned bit) noexcept {
    uint32_t bits;
    std::memcpy(&bits,&v,4);
    bits ^= (uint32_t(signs) << (31u-bit)) & 0x80000000u;
    std::memcpy(&v,&bits,4);
    return v;
}
template<bool Branchless=false>
inline void decode_signed_grid8(float dl, const uint8_t* STRATA_RESTRICT grid, uint8_t signs, float* STRATA_RESTRICT y) {
    for (int j = 0; j < 8; ++j) {
        const float v = dl * grid[j];
        if constexpr (Branchless) y[j] = xor_grid_sign(v,signs,j);
        else y[j] = (signs & kmask_iq2xs[j]) ? -v : v;
    }
}

template<bool Branchless=false>
inline void decode_signed_grid4x2(float db, const uint8_t* STRATA_RESTRICT grid1, const uint8_t* STRATA_RESTRICT grid2,
                                  uint8_t signs, float* STRATA_RESTRICT y) {
    for (int j = 0; j < 4; ++j) {
        const float v0 = db * grid1[j];
        const float v1 = db * grid2[j];
        if constexpr (Branchless) {
            y[j+0] = xor_grid_sign(v0,signs,j);
            y[j+4] = xor_grid_sign(v1,signs,j+4);
        } else {
            y[j + 0] = (signs & kmask_iq2xs[j + 0]) ? -v0 : v0;
            y[j + 4] = (signs & kmask_iq2xs[j + 4]) ? -v1 : v1;
        }
    }
}

inline void decode_iq4nl_32(float dl, const uint8_t* STRATA_RESTRICT qs, float* STRATA_RESTRICT y) {
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = qs[j];
        y[j +  0] = dl * kvalues_iq4nl[q & 0xf];
        y[j + 16] = dl * kvalues_iq4nl[q >>  4];
    }
}

// The Q1 stream is LSB first; choose a signed scale rather than multiply
// a decoded +/-1 so that even signed zeros and NaN payloads match ggml.
void dequant_q1_0(const block_q1_0* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK1_0);
    for (int64_t b=0; b<nb; ++b) {
        const float d=fp16_to_fp32(x[b].d);
        for (auto bits : x[b].qs) {
            for (unsigned j=0; j<8; ++j) *y++=(bits & (1u<<j)) ? d : -d;
        }
    }
}

// Unlike Strata Q2_0, a TQ2_0 plane spans 32 bytes. The fourth code
// evaluates to 2*d in ggml even though valid ternary writers do not emit it.
void dequant_tq2_0(const block_tq2_0* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);
    for (int64_t b=0; b<nb; ++b) {
        const float d=fp16_to_fp32(x[b].d);
        for (int chunk=0; chunk<64; chunk+=32)
            for (int shift=0; shift<8; shift+=2)
                for (int j=0; j<32; ++j)
                    *y++=(int((x[b].qs[chunk+j]>>shift)&3)-1)*d;
    }
}

template<unsigned Width,unsigned Planes>
inline float* expand_trit_planes(const uint8_t* src, float* dst, float scale) {
    unsigned pow3=1;
    for (unsigned p=0;p<Planes;++p,pow3*=3) {
        for (unsigned j=0;j<Width;++j) {
            const uint8_t rotated=static_cast<uint8_t>(src[j]*pow3);
            *dst++=(int((unsigned(rotated)*3u)>>8)-1)*scale;
        }
    }
    return dst;
}

void dequant_tq1_0(const block_tq1_0* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);
    for (int64_t b=0; b<nb; ++b) {
        const float d=fp16_to_fp32(x[b].d);
        y=expand_trit_planes<32,5>(x[b].qs,y,d);
        y=expand_trit_planes<16,5>(x[b].qs+32,y,d);
        y=expand_trit_planes<4,4>(x[b].qh,y,d);
    }
}

template<typename Block,int Width>
void dequant_q8_aux(const Block* STRATA_RESTRICT x,float* STRATA_RESTRICT y,int64_t k) {
    STRATA_DEQUANT_GUARD(Width);
    for (int64_t b=0;b<nb;++b) {
        const float d=[](const Block& block) {
            if constexpr (Width==QK_K) return block.d;
            else return fp16_to_fp32(block.d);
        }(x[b]);
        // s and bsums are activation reductions, not weight values.
        for (int j=0;j<Width;++j) *y++=d*x[b].qs[j];
    }
}

void dequant_q2_0(const block_q2_0* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    static constexpr int qk = QK2_0;
    STRATA_DEQUANT_GUARD(qk);

    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        float* STRATA_RESTRICT yb = y + i * qk;
        for (int b = 0; b < qk / 4; ++b) {
            const uint8_t byte = qs[b];
            // 00=-1, 01=0, 10=+1, 11=+2
            yb[b * 4 + 0] = (static_cast<int>((byte >> 0) & 0x03) - 1) * d;
            yb[b * 4 + 1] = (static_cast<int>((byte >> 2) & 0x03) - 1) * d;
            yb[b * 4 + 2] = (static_cast<int>((byte >> 4) & 0x03) - 1) * d;
            yb[b * 4 + 3] = (static_cast<int>((byte >> 6) & 0x03) - 1) * d;
        }
    }
}

void dequant_q4_0(const block_q4_0* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    static constexpr int qk = QK4_0;
    STRATA_DEQUANT_GUARD(qk);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        float* STRATA_RESTRICT yb = y + i * qk;
        for (int j = 0; j < qk / 2; ++j) {
            const uint8_t q = qs[j];
            const int x0 = (q & 0x0F) - 8;
            const int x1 = (q >>   4) - 8;
            yb[j + 0     ] = x0 * d;
            yb[j + qk / 2] = x1 * d;
        }
    }
}

void dequant_q4_1(const block_q4_1* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    static constexpr int qk = QK4_1;
    STRATA_DEQUANT_GUARD(qk);

    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const float m = fp16_to_fp32(x[i].m);
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        float* STRATA_RESTRICT yb = y + i * qk;
        decode_split_nibbles32<false,true>(qs,0,d,m,yb);
    }
}

void dequant_q5_0(const block_q5_0* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    static constexpr int qk = QK5_0;
    STRATA_DEQUANT_GUARD(qk);

    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        uint32_t qh = 0;
        std::memcpy(&qh, x[i].qh, sizeof(qh));
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        float* STRATA_RESTRICT yb = y + i * qk;

        decode_split_nibbles32<true,false>(qs,qh,d,0.f,yb);
    }
}

void dequant_q5_1(const block_q5_1* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    static constexpr int qk = QK5_1;
    STRATA_DEQUANT_GUARD(qk);

    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const float m = fp16_to_fp32(x[i].m);
        uint32_t qh = 0;
        std::memcpy(&qh, x[i].qh, sizeof(qh));
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        float* STRATA_RESTRICT yb = y + i * qk;

        decode_split_nibbles32<true,true>(qs,qh,d,m,yb);
    }
}

void dequant_q8_0(const block_q8_0* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    static constexpr int qk = QK8_0;
    STRATA_DEQUANT_GUARD(qk);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const float d = fp16_to_fp32(x[i].d);
        const int8_t* STRATA_RESTRICT qs = x[i].qs;
        float* STRATA_RESTRICT yb = y + i * qk;
        for (int j = 0; j < qk; ++j) {
            yb[j] = qs[j] * d;
        }
    }
}

void dequant_mxfp4(const block_mxfp4* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    static constexpr int qk = QK_MXFP4;
    STRATA_DEQUANT_GUARD(qk);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const float d = e8m0_to_fp32_half(x[i].e);
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        float* STRATA_RESTRICT yb = y + i * qk;
        for (int j = 0; j < qk / 2; ++j) {
            const uint8_t q = qs[j];
            yb[j + 0     ] = kvalues_mxfp4[q & 0x0F] * d;
            yb[j + qk / 2] = kvalues_mxfp4[q >>   4] * d;
        }
    }
}

void dequant_nvfp4(const block_nvfp4* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    static constexpr int qk = QK_NVFP4;
    static constexpr int qk_sub = QK_NVFP4_SUB;
    static constexpr int n_sub = QK_NVFP4 / QK_NVFP4_SUB;
    STRATA_DEQUANT_GUARD(qk);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        for (int s = 0; s < n_sub; ++s) {
            const float d = ue4m3_to_fp32(x[i].d[s]);
            const uint8_t* STRATA_RESTRICT qs = x[i].qs + s * (qk_sub / 2);
            float* STRATA_RESTRICT yb = y + i * qk + s * qk_sub;
            for (int j = 0; j < qk_sub / 2; ++j) {
                const uint8_t q = qs[j];
                yb[j + 0         ] = kvalues_mxfp4[q & 0x0F] * d;
                yb[j + qk_sub / 2] = kvalues_mxfp4[q >>   4] * d;
            }
        }
    }
}

void dequant_q2_K(const block_q2_K* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        const uint8_t* q = x[i].qs;

        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = x[i].scales[is++];
                float dl = d * (sc & 0xF);
                float ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * (static_cast<int8_t>((q[l] >> shift) & 3)) - ml;

                sc = x[i].scales[is++];
                dl = d * (sc & 0xF);
                ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * (static_cast<int8_t>((q[l + 16] >> shift) & 3)) - ml;

                shift += 2;
            }
            q += 32;
        }
    }
}

void dequant_q3_K(const block_q3_K* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;

    uint32_t aux[4];
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const float d_all = fp16_to_fp32(x[i].d);
        const uint8_t* STRATA_RESTRICT q = x[i].qs;
        const uint8_t* STRATA_RESTRICT hm = x[i].hmask;
        uint8_t m = 1;

        std::memcpy(aux, x[i].scales, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * (static_cast<int8_t>((q[l +  0] >> shift) & 3) - ((hm[l +  0] & m) ? 0 : 4));
                }

                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * (static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }

                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

void dequant_q4_K(const block_q4_K* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const uint8_t* q = x[i].qs;
        const float d   = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);

        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l]  >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

void dequant_q5_K(const block_q5_K* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const uint8_t* ql = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);

        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l]  >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

void dequant_q6_K(const block_q6_K* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* STRATA_RESTRICT ql = x[i].ql;
        const uint8_t* STRATA_RESTRICT qh = x[i].qh;
        const int8_t*  STRATA_RESTRICT sc = x[i].scales;

        for (int n = 0; n < QK_K; n += 128) {
            for (int is = 0; is < 2; ++is) {
                const float ds0 = d * sc[is + 0];
                const float ds2 = d * sc[is + 2];
                const float ds4 = d * sc[is + 4];
                const float ds6 = d * sc[is + 6];
                const int l_base = is * 16;
                for (int l = l_base; l < l_base + 16; ++l) {
                    const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = static_cast<int8_t>((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = static_cast<int8_t>((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = ds0 * q1;
                    y[l + 32] = ds2 * q2;
                    y[l + 64] = ds4 * q3;
                    y[l + 96] = ds6 * q4;
                }
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

template<bool Branchless=false>
void dequant_iq2_xxs(const block_iq2_xxs* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    uint32_t aux32[2];
    const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);

    for (int64_t i = 0; i < nb; ++i) {
        const float d_raw = fp16_to_fp32(x[i].d);
        const float d = std::isfinite(d_raw) ? d_raw : 0.0f;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            std::memcpy(aux32, x[i].qs + 4 * ib32, 2 * sizeof(uint32_t));
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                decode_signed_grid8<Branchless>(db, grid, signs, y);
                y += 8;
            }
        }
    }
}

template<bool Branchless=false>
void dequant_iq2_xs(const block_iq2_xs* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    float db[2];
    for (int64_t i = 0; i < nb; ++i) {
        const float d_raw = fp16_to_fp32(x[i].d);
        const float d = std::isfinite(d_raw) ? d_raw : 0.0f;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2xs_grid + (x[i].qs[4 * ib32 + l] & 511));
                const uint8_t  signs = ksigns_iq2xs[x[i].qs[4 * ib32 + l] >> 9];
                decode_signed_grid8<Branchless>(db[l / 2], grid, signs, y);
                y += 8;
            }
        }
    }
}

template<bool Branchless=false>
void dequant_iq2_s(const block_iq2_s* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    float db[2];
    for (int64_t i = 0; i < nb; ++i) {
        const float d_raw = fp16_to_fp32(x[i].d);
        const float d = std::isfinite(d_raw) ? d_raw : 0.0f;
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = qs + QK_K / 8;

        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
                decode_signed_grid8<Branchless>(db[l / 2], grid, signs[l], y);
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

template<bool Branchless=false>
void dequant_iq3_xxs(const block_iq3_xxs* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    uint32_t aux32 = 0;
    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* scales_and_signs = qs + QK_K / 4;

        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + qs[2 * l + 1]);
                decode_signed_grid4x2<Branchless>(db, grid1, grid2, signs, y);
                y += 8;
            }
            qs += 8;
        }
    }
}

template<bool Branchless=false>
inline void decode_iq3_s_sub32(float db, uint8_t qh_byte, const uint8_t* STRATA_RESTRICT qs,
                               const uint8_t* STRATA_RESTRICT signs, float* STRATA_RESTRICT y) {
    for (int l = 0; l < 4; ++l) {
        const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2 * l + 0] | ((qh_byte << (8 - 2 * l)) & 256)));
        const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2 * l + 1] | ((qh_byte << (7 - 2 * l)) & 256)));
        decode_signed_grid4x2<Branchless>(db, grid1, grid2, signs[l], y);
        y += 8;
    }
}

template<bool Branchless=false>
void dequant_iq3_s(const block_iq3_s* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = x[i].signs;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float db1 = d * (1 + 2 * (x[i].scales[ib32 / 2] & 0xf));
            const float db2 = d * (1 + 2 * (x[i].scales[ib32 / 2] >>  4));
            decode_iq3_s_sub32<Branchless>(db1, qh[0], qs, signs, y);
            y += 32;
            qs += 8;
            signs += 4;
            decode_iq3_s_sub32<Branchless>(db2, qh[1], qs, signs, y);
            y += 32;
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

void dequant_iq1_s(const block_iq1_s* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    for (int64_t i = 0; i < nb; ++i) {
        const float d_raw = fp16_to_fp32(x[i].d);
        const float d = std::isfinite(d_raw) ? d_raw : 0.0f;
        const uint8_t*  qs = x[i].qs;
        const uint16_t* qh = x[i].qh;

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
            const float delta = qh[ib] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const int8_t* grid = reinterpret_cast<const int8_t*>(iq1s_grid + (qs[l] | (((qh[ib] >> (3 * l)) & 7) << 8)));
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * (grid[j] + delta);
                }
                y += 8;
            }
            qs += 4;
        }
    }
}

void dequant_iq1_m(const block_iq1_m* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    float delta[4];
    uint16_t idx[4];

    for (int64_t i = 0; i < nb; ++i) {
        uint16_t sc[4];
        std::memcpy(sc, x[i].scales, sizeof(sc));
        const uint16_t scale_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        ggml_half scale_f16{};
        std::memcpy(&scale_f16, &scale_u16, sizeof(scale_f16));
        const float d_raw = fp16_to_fp32(scale_f16);
        const float d = std::isfinite(d_raw) ? d_raw : 0.0f;

        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl[2] = {
                d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1),
                d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1),
            };
            idx[0] = qs[0] | ((qh[0] << 8) & 0x700);
            idx[1] = qs[1] | ((qh[0] << 4) & 0x700);
            idx[2] = qs[2] | ((qh[1] << 8) & 0x700);
            idx[3] = qs[3] | ((qh[1] << 4) & 0x700);
            delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const int8_t* grid = reinterpret_cast<const int8_t*>(iq1s_grid + idx[l]);
                const float scale_l = dl[l / 2];
                for (int j = 0; j < 8; ++j) {
                    y[j] = scale_l * (grid[j] + delta[l]);
                }
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

void dequant_iq4_nl(const block_iq4_nl* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK4_NL);

    for (int64_t i = 0; i < nb; ++i) {
        decode_iq4nl_32(fp16_to_fp32(x[i].d), x[i].qs, y);
        y += QK4_NL;
    }
}

void dequant_iq4_xs(const block_iq4_xs* STRATA_RESTRICT x, float* STRATA_RESTRICT y, int64_t k) {
    STRATA_DEQUANT_GUARD(QK_K);

    const int64_t pf_end = nb - 2;
    for (int64_t i = 0; i < nb; ++i) {
        if (i < pf_end) prefetch_dequant(&x[i + 2]);
        const uint8_t* qs = x[i].qs;
        const float d = fp16_to_fp32(x[i].d);

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((x[i].scales_h >> (2 * ib)) & 3) << 4);
            decode_iq4nl_32(d * (ls - 32), qs, y);
            y  += 32;
            qs += 16;
        }
    }
}

#undef STRATA_DEQUANT_GUARD

void expand_e4m3fn_row(const void* src,float* dst,int64_t n) {
    const auto* codes=static_cast<const uint8_t*>(src);
    for (int64_t i=0;i<n;++i) dst[i]=kE4m3fnF32[codes[i]];
}

constexpr size_t kDequantLutSize = 48;

struct DequantLut {
    DequantFn fn[kDequantLutSize]{};
    constexpr DequantLut() noexcept {
        fn[static_cast<size_t>(Type::F8_E4M3)] = expand_e4m3fn_row;
        fn[static_cast<size_t>(Type::Q1_0)] = &dequant_adapt<Type::Q1_0, block_q1_0, dequant_q1_0>;
        fn[static_cast<size_t>(Type::TQ1_0)] = &dequant_adapt<Type::TQ1_0, block_tq1_0, dequant_tq1_0>;
        fn[static_cast<size_t>(Type::TQ2_0)] = &dequant_adapt<Type::TQ2_0, block_tq2_0, dequant_tq2_0>;
        fn[static_cast<size_t>(Type::Q8_1)] = &dequant_adapt<Type::Q8_1, block_q8_1, dequant_q8_aux<block_q8_1,QK8_1>>;
        fn[static_cast<size_t>(Type::Q8_K)] = &dequant_adapt<Type::Q8_K, block_q8_K, dequant_q8_aux<block_q8_K,QK_K>>;
        fn[static_cast<size_t>(Type::Q2_0)]    = &dequant_adapt<Type::Q2_0, block_q2_0,    dequant_q2_0>;
        fn[static_cast<size_t>(Type::Q4_0)]    = &dequant_adapt<Type::Q4_0, block_q4_0,    dequant_q4_0>;
        fn[static_cast<size_t>(Type::Q4_1)]    = &dequant_adapt<Type::Q4_1, block_q4_1,    dequant_q4_1>;
        fn[static_cast<size_t>(Type::Q5_0)]    = &dequant_adapt<Type::Q5_0, block_q5_0,    dequant_q5_0>;
        fn[static_cast<size_t>(Type::Q5_1)]    = &dequant_adapt<Type::Q5_1, block_q5_1,    dequant_q5_1>;
        fn[static_cast<size_t>(Type::Q8_0)]    = &dequant_adapt<Type::Q8_0, block_q8_0,    dequant_q8_0>;
        fn[static_cast<size_t>(Type::MXFP4)]   = &dequant_adapt<Type::MXFP4, block_mxfp4,   dequant_mxfp4>;
        fn[static_cast<size_t>(Type::NVFP4)]   = &dequant_adapt<Type::NVFP4, block_nvfp4,   dequant_nvfp4>;
        fn[static_cast<size_t>(Type::Q2_K)]    = &dequant_adapt<Type::Q2_K, block_q2_K,    dequant_q2_K>;
        fn[static_cast<size_t>(Type::Q3_K)]    = &dequant_adapt<Type::Q3_K, block_q3_K,    dequant_q3_K>;
        fn[static_cast<size_t>(Type::Q4_K)]    = &dequant_adapt<Type::Q4_K, block_q4_K,    dequant_q4_K>;
        fn[static_cast<size_t>(Type::Q5_K)]    = &dequant_adapt<Type::Q5_K, block_q5_K,    dequant_q5_K>;
        fn[static_cast<size_t>(Type::Q6_K)]    = &dequant_adapt<Type::Q6_K, block_q6_K,    dequant_q6_K>;
        fn[static_cast<size_t>(Type::IQ2_XXS)] = &dequant_adapt<Type::IQ2_XXS, block_iq2_xxs, dequant_iq2_xxs<false>>;
        fn[static_cast<size_t>(Type::IQ2_XS)]  = &dequant_adapt<Type::IQ2_XS, block_iq2_xs,  dequant_iq2_xs<false>>;
        fn[static_cast<size_t>(Type::IQ2_S)]   = &dequant_adapt<Type::IQ2_S, block_iq2_s,   dequant_iq2_s<false>>;
        fn[static_cast<size_t>(Type::IQ3_XXS)] = &dequant_adapt<Type::IQ3_XXS, block_iq3_xxs, dequant_iq3_xxs<false>>;
        fn[static_cast<size_t>(Type::IQ3_S)]   = &dequant_adapt<Type::IQ3_S, block_iq3_s,   dequant_iq3_s<false>>;
        fn[static_cast<size_t>(Type::IQ1_S)]   = &dequant_adapt<Type::IQ1_S, block_iq1_s,   dequant_iq1_s>;
        fn[static_cast<size_t>(Type::IQ1_M)]   = &dequant_adapt<Type::IQ1_M, block_iq1_m,   dequant_iq1_m>;
        fn[static_cast<size_t>(Type::IQ4_NL)]  = &dequant_adapt<Type::IQ4_NL, block_iq4_nl,  dequant_iq4_nl>;
        fn[static_cast<size_t>(Type::IQ4_XS)]  = &dequant_adapt<Type::IQ4_XS, block_iq4_xs,  dequant_iq4_xs>;
    }
};

constexpr DequantLut kDequantLut{};

inline DequantFn dequant_fn_for(Type t) noexcept {
    const unsigned idx = static_cast<unsigned>(static_cast<int32_t>(t));
    if (idx < kDequantLutSize) [[likely]] {
        return kDequantLut.fn[idx];
    }
    return nullptr;
}

// All IQ2/IQ3 codebook formats share sign-plane expansion. Resolve
// the branch-free version only once per prepared matrix.
DequantFn prepared_grid_decoder(Type type) noexcept {
    switch(type) {
    case Type::IQ2_XXS: return dequant_adapt<Type::IQ2_XXS, block_iq2_xxs, dequant_iq2_xxs<true>>;
    case Type::IQ2_XS: return dequant_adapt<Type::IQ2_XS, block_iq2_xs, dequant_iq2_xs<true>>;
    case Type::IQ2_S: return dequant_adapt<Type::IQ2_S, block_iq2_s, dequant_iq2_s<true>>;
    case Type::IQ3_XXS: return dequant_adapt<Type::IQ3_XXS, block_iq3_xxs, dequant_iq3_xxs<true>>;
    case Type::IQ3_S: return dequant_adapt<Type::IQ3_S, block_iq3_s, dequant_iq3_s<true>>;
    default: return nullptr;
    }
}

// Integer wire auxiliaries (bias, offsets or explicitly numeric rows) are
// exactly representable in F32. This does not enable any packed dot kernel.
template<class T>
void expand_integer_row(const void* src,float* dst,int64_t n) {
    const auto* bytes=static_cast<const uint8_t*>(src);
    for (int64_t i=0;i<n;++i) {
        T v;
        std::memcpy(&v,bytes+i*sizeof(T),sizeof(T));
        dst[i]=static_cast<float>(v);
    }
}

void copy_f32_row(const void* src, float* dst, int64_t n) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
}
template<bool PreserveNaN>
void expand_f16_row(const void* src, float* dst, int64_t n) {
    const auto* bytes = static_cast<const uint8_t*>(src);
    for (int64_t i = 0; i < n; ++i) {
        uint16_t h;
        // File payloads need not be naturally aligned.
        std::memcpy(&h, bytes + 2*static_cast<size_t>(i), sizeof(h));
        if constexpr (PreserveNaN) {
            if ((h & 0x7fffu) > 0x7c00u) {
                const uint32_t bits = (uint32_t(h & 0x8000u) << 16) | 0x7f800000u |
                                      (uint32_t(h & 0x03ffu) << 13);
                std::memcpy(dst + i, &bits, sizeof(bits));
                continue;
            }
        }
        dst[i] = fp16_to_fp32(h);
    }
}
void expand_bf16_row(const void* src, float* dst, int64_t n) {
    const auto* bytes = static_cast<const uint8_t*>(src);
    for (int64_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, bytes + 2*static_cast<size_t>(i), sizeof(h));
        const uint32_t bits = uint32_t(h) << 16;
        std::memcpy(dst + i, &bits, sizeof(bits));
    }
}

#if defined(STRATA_PREPARED_HALF_X86)

__attribute__((target("avx2")))
void expand_bf16_row_avx2(const void* src, float* dst, int64_t n) {
    const auto* bytes = static_cast<const uint8_t*>(src);
    int64_t i = 0;
    for (; i <= n - 8; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes + 2*static_cast<size_t>(i)));
        const __m256i bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h),16);
        _mm256_storeu_ps(dst+i,_mm256_castsi256_ps(bits));
    }
    expand_bf16_row(bytes+2*static_cast<size_t>(i),dst+i,n-i);
}

// Preserve the existing half conversion policy, including signaling NaN
// and FP exception behavior. F16C conversion is exact for all finite
// binary16 values; blocks containing non-finite data use the scalar oracle.
template<bool PreserveNaN>
__attribute__((target("avx2,f16c")))
void expand_f16_row_avx2(const void* src, float* dst, int64_t n) {
    const auto* bytes = static_cast<const uint8_t*>(src);
    const __m128i exp = _mm_set1_epi16(0x7c00);
    int64_t i = 0;
    for (; i <= n - 8; i += 8) {
        const auto* in = bytes+2*static_cast<size_t>(i);
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in));
        if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(h,exp),exp))) [[unlikely]] {
            expand_f16_row<PreserveNaN>(in,dst+i,8);
        } else {
            _mm256_storeu_ps(dst+i,_mm256_cvtph_ps(h));
        }
    }
    expand_f16_row<PreserveNaN>(bytes+2*static_cast<size_t>(i),dst+i,n-i);
}


// Reusable packed-byte conversion primitives. Widen codes to signed int32,
// convert exactly to FP32, then multiply by the existing wire scale.
// No changed accumulation or activation quantization.
__attribute__((target("avx2")))
inline void store_scaled8(__m128i codes, __m256 scale, float* dst) {
    _mm256_storeu_ps(dst, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)),scale));
}
__attribute__((target("avx2")))
inline void store_scaled16(__m128i codes, __m256 scale, float* dst) {
    store_scaled8(codes,scale,dst);
    store_scaled8(_mm_srli_si128(codes,8),scale,dst+8);
}
__attribute__((target("avx2")))
inline void store_nibble16(__m128i packed, __m128i lut, float scale, float* dst) {
    const __m128i mask = _mm_set1_epi8(15);
    const __m256 d = _mm256_set1_ps(scale);
    store_scaled16(_mm_shuffle_epi8(lut,_mm_and_si128(packed,mask)),d,dst);
    store_scaled16(_mm_shuffle_epi8(lut,_mm_and_si128(_mm_srli_epi16(packed,4),mask)),d,dst+16);
}
__attribute__((target("avx2")))
inline void store_nibble8(__m128i packed, __m128i lut, float scale, float* dst) {
    const __m128i mask = _mm_set1_epi8(15);
    const __m256 d = _mm256_set1_ps(scale);
    store_scaled8(_mm_shuffle_epi8(lut,_mm_and_si128(packed,mask)),d,dst);
    store_scaled8(_mm_shuffle_epi8(lut,_mm_and_si128(_mm_srli_epi16(packed,4),mask)),d,dst+8);
}
inline uint16_t load_half_bits(const uint8_t* src) {
    uint16_t h;
    std::memcpy(&h,src,sizeof(h));
    return h;
}
inline bool nonfinite_half(uint16_t h) noexcept { return (h & 0x7c00u) == 0x7c00u; }

__attribute__((target("avx2")))
void dequant_prepared_iq4_nl_avx2(const void* src, float* dst, int64_t n) {
    using Block = block_iq4_nl;
    static_assert(sizeof(Block)==18 && offsetof(Block,qs)==2);
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const auto* raw = static_cast<const uint8_t*>(src);
    for (int64_t i=0; i<n; i+=32, raw+=sizeof(Block)) {
        const uint16_t h = load_half_bits(raw);
        if (nonfinite_half(h)) [[unlikely]] {
            Block local;
            std::memcpy(&local,raw,sizeof(local));
            dequant_iq4_nl(&local,dst+i,32);
            continue;
        }
        store_nibble16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(raw+offsetof(Block,qs))),
                       lut,fp16_to_fp32(h),dst+i);
    }
}
__attribute__((target("avx2")))
void dequant_prepared_mxfp4_avx2(const void* src, float* dst, int64_t n) {
    const auto* raw = static_cast<const uint8_t*>(src);
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4));
    for (int64_t i=0; i<n; i+=QK_MXFP4,raw+=sizeof(block_mxfp4)) {
        store_nibble16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(raw+offsetof(block_mxfp4,qs))),
                       lut,e8m0_to_fp32_half(raw[offsetof(block_mxfp4,e)]),dst+i);
    }
}
__attribute__((target("avx2")))
void dequant_prepared_nvfp4_avx2(const void* src, float* dst, int64_t n) {
    const auto* raw = static_cast<const uint8_t*>(src);
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4));
    for (int64_t i=0; i<n; i+=QK_NVFP4,raw+=sizeof(block_nvfp4)) {
        for (int sub=0; sub<QK_NVFP4/QK_NVFP4_SUB; ++sub) {
            const auto* q = raw + offsetof(block_nvfp4,qs) + sub*(QK_NVFP4_SUB/2);
            const auto scale = ue4m3_to_fp32(raw[offsetof(block_nvfp4,d)+sub]);
            store_nibble8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q)),lut,scale,dst+i+sub*QK_NVFP4_SUB);
        }
    }
}
__attribute__((target("avx2")))
void dequant_prepared_iq4_xs_avx2(const void* src, float* dst, int64_t n) {
    const auto* raw = static_cast<const uint8_t*>(src);
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    for (int64_t i=0; i<n; i+=QK_K,raw+=sizeof(block_iq4_xs)) {
        const uint16_t h = load_half_bits(raw+offsetof(block_iq4_xs,d));
        if (nonfinite_half(h)) [[unlikely]] {
            block_iq4_xs local;
            std::memcpy(&local,raw,sizeof(local));
            dequant_iq4_xs(&local,dst+i,QK_K);
            continue;
        }
        const float d = fp16_to_fp32(h);
        const uint16_t scales_h = load_half_bits(raw+offsetof(block_iq4_xs,scales_h));
        const auto* scales_l = raw+offsetof(block_iq4_xs,scales_l);
        const auto* q = raw+offsetof(block_iq4_xs,qs);
        for (int sub=0;sub<QK_K/32;++sub) {
            const int ls = ((scales_l[sub/2] >> (4*(sub%2))) & 15) |
                           (((scales_h >> (2*sub)) & 3) << 4);
            store_nibble16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q+sub*16)),
                           lut,d*(ls-32),dst+i+sub*32);
        }
    }
}
__attribute__((target("avx2")))
void dequant_prepared_q2_0_avx2(const void* src, float* dst, int64_t n) {
    const auto* raw = static_cast<const uint8_t*>(src);
    const __m128i mask = _mm_set1_epi8(3), one = _mm_set1_epi8(1);
    for (int64_t i=0; i<n; i+=QK2_0,raw+=sizeof(block_q2_0)) {
        const uint16_t h = load_half_bits(raw);
        if (nonfinite_half(h)) [[unlikely]] {
            block_q2_0 local;
            std::memcpy(&local,raw,sizeof(local));
            dequant_q2_0(&local,dst+i,QK2_0);
            continue;
        }
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(raw+offsetof(block_q2_0,qs)));
        const __m128i a = _mm_sub_epi8(_mm_and_si128(q,mask),one);
        const __m128i b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q,2),mask),one);
        const __m128i c = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q,4),mask),one);
        const __m128i d = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q,6),mask),one);
        const __m128i ab_lo = _mm_unpacklo_epi8(a,b), ab_hi = _mm_unpackhi_epi8(a,b);
        const __m128i cd_lo = _mm_unpacklo_epi8(c,d), cd_hi = _mm_unpackhi_epi8(c,d);
        const __m256 scale = _mm256_set1_ps(fp16_to_fp32(h));
        store_scaled16(_mm_unpacklo_epi16(ab_lo,cd_lo),scale,dst+i);
        store_scaled16(_mm_unpackhi_epi16(ab_lo,cd_lo),scale,dst+i+16);
        store_scaled16(_mm_unpacklo_epi16(ab_hi,cd_hi),scale,dst+i+32);
        store_scaled16(_mm_unpackhi_epi16(ab_hi,cd_hi),scale,dst+i+48);
    }
}
// K-quant 2-bit planes are stored as 32 bytes per 128 values. Each
// extracted plane has two independently scaled groups of 16 consecutive
// values. Q3_K uses the same planes plus its inverted sign/high-bit mask.
__attribute__((target("avx2")))
inline __m128i kquant_plane16(__m128i packed, int shift) {
    return _mm_and_si128(_mm_srl_epi16(packed,_mm_cvtsi32_si128(shift)),_mm_set1_epi8(3));
}
__attribute__((target("avx2")))
inline void store_affine16(__m128i codes, float scale, float minimum, float* dst) {
    const __m256 d=_mm256_set1_ps(scale), m=_mm256_set1_ps(minimum);
    _mm256_storeu_ps(dst,_mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)),d),m));
    _mm256_storeu_ps(dst+8,_mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(codes,8))),d),m));
}
__attribute__((target("avx2")))
void dequant_prepared_q2_K_avx2(const void* src, float* dst, int64_t n) {
    const auto* raw=static_cast<const uint8_t*>(src);
    for (int64_t i=0;i<n;i+=QK_K,raw+=sizeof(block_q2_K)) {
        const uint16_t d_bits=load_half_bits(raw+offsetof(block_q2_K,d));
        const uint16_t m_bits=load_half_bits(raw+offsetof(block_q2_K,dmin));
        if (nonfinite_half(d_bits)||nonfinite_half(m_bits)) [[unlikely]] {
            block_q2_K local;
            std::memcpy(&local,raw,sizeof(local));
            dequant_q2_K(&local,dst+i,QK_K);
            continue;
        }
        const float d=fp16_to_fp32(d_bits), m=fp16_to_fp32(m_bits);
        const auto* scales=raw+offsetof(block_q2_K,scales);
        const auto* q=raw+offsetof(block_q2_K,qs);
        for (int half=0;half<2;++half) {
            const __m128i q0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(q+half*32));
            const __m128i q1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(q+half*32+16));
            for (int plane=0;plane<4;++plane) {
                const uint8_t sc0=scales[half*8+plane*2],sc1=scales[half*8+plane*2+1];
                store_affine16(kquant_plane16(q0,plane*2),d*(sc0&15),m*(sc0>>4),dst+i+half*128+plane*32);
                store_affine16(kquant_plane16(q1,plane*2),d*(sc1&15),m*(sc1>>4),dst+i+half*128+plane*32+16);
            }
        }
    }
}
__attribute__((target("avx2")))
void dequant_prepared_q3_K_avx2(const void* src,float* dst,int64_t n) {
    const auto* raw=static_cast<const uint8_t*>(src);
    for (int64_t i=0;i<n;i+=QK_K,raw+=sizeof(block_q3_K)) {
        const uint16_t h=load_half_bits(raw+offsetof(block_q3_K,d));
        if (nonfinite_half(h)) [[unlikely]] {
            block_q3_K local;
            std::memcpy(&local,raw,sizeof(local));
            dequant_q3_K(&local,dst+i,QK_K);
            continue;
        }
        const float d=fp16_to_fp32(h);
        const auto* sc=raw+offsetof(block_q3_K,scales);
        const auto* q=raw+offsetof(block_q3_K,qs);
        const auto* hm=raw+offsetof(block_q3_K,hmask);
        const __m128i hm0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(hm));
        const __m128i hm1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(hm+16));
        const __m128i zero=_mm_setzero_si128(),four=_mm_set1_epi8(4);
        for (int half=0;half<2;++half) {
            const __m128i q0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(q+half*32));
            const __m128i q1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(q+half*32+16));
            for (int plane=0;plane<4;++plane) {
                const int sub=half*8+plane*2;
                const __m128i mask=_mm_set1_epi8(static_cast<char>(1u<<(half*4+plane)));
                const __m128i correction0=_mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm0,mask),zero),four);
                const __m128i correction1=_mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm1,mask),zero),four);
                // The low nibbles are grouped in the first eight bytes;
                // four two-bit scale planes occupy the last four bytes.
                const int sc0=((sc[sub%8]>>(4*(sub/8)))&15)|(((sc[8+sub%4]>>(2*(sub/4)))&3)<<4);
                const int sc1=((sc[(sub+1)%8]>>(4*((sub+1)/8)))&15)|(((sc[8+(sub+1)%4]>>(2*((sub+1)/4)))&3)<<4);
                store_scaled16(_mm_sub_epi8(kquant_plane16(q0,plane*2),correction0),_mm256_set1_ps(d*(sc0-32)),dst+i+sub*16);
                store_scaled16(_mm_sub_epi8(kquant_plane16(q1,plane*2),correction1),_mm256_set1_ps(d*(sc1-32)),dst+i+(sub+1)*16);
            }
        }
    }
}
// Gather the low nibble and the corresponding two high bits before
// widening to FP32. All four 16-lane subgroups reuse one high-bit load.
__attribute__((target("avx2")))
void decode_k6_avx2(const void* src,float* dst,int64_t n) {
    using B=block_q6_K;
    const auto* raw=static_cast<const uint8_t*>(src);
    for(int64_t i=0;i<n;i+=QK_K,raw+=sizeof(B)) {
        const uint16_t h=load_half_bits(raw+offsetof(B,d));
        if(nonfinite_half(h)) [[unlikely]] {
            B local; std::memcpy(&local,raw,sizeof(B)); dequant_q6_K(&local,dst+i,QK_K); continue;
        }
        const float d=fp16_to_fp32(h);
        for(int half=0;half<2;++half) for(int k=0;k<32;k+=16) {
            const auto* low=raw+offsetof(B,ql)+half*64+k;
            const __m128i a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(low));
            const __m128i b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(low+32));
            const __m128i high=_mm_loadu_si128(reinterpret_cast<const __m128i*>(raw+offsetof(B,qh)+half*32+k));
            const auto* sc=raw+offsetof(B,scales)+half*8+k/16;
            for(int p=0;p<4;++p) {
                const auto l=(p&1)?b:a;
                const auto nib=_mm_and_si128(p<2?l:_mm_srli_epi16(l,4),_mm_set1_epi8(15));
                const auto codes=_mm_sub_epi8(_mm_or_si128(nib,_mm_slli_epi16(kquant_plane16(high,p*2),4)),_mm_set1_epi8(32));
                store_scaled16(codes,_mm256_set1_ps(d*static_cast<int8_t>(sc[p*2])),dst+i+half*128+p*32+k);
            }
        }
    }
}
#include "x86/prepared_wire_avx2.inl"
DequantFn prepared_quant_avx2(Type type) noexcept {
    switch(type) {
    // Q8_0 / Q4_0's existing scalar loops are already efficiently
    // auto-vectorized, and explicit variants did not improve measured time.
    case Type::IQ1_S: return decode_iq1_grid<false>;
    case Type::IQ1_M: return decode_iq1_grid<true>;
    case Type::TQ1_0: return decode_trit_planes;
    case Type::Q5_0: return decode_legacy_q5<false>;
    case Type::Q5_1: return decode_legacy_q5<true>;
    case Type::Q4_K: return decode_k45<false>;
    case Type::Q5_K: return decode_k45<true>;
    case Type::Q1_0: return decode_sign_bitmap;
    case Type::TQ2_0: return decode_ternary_plane;
    case Type::IQ4_NL: return dequant_prepared_iq4_nl_avx2;
    case Type::MXFP4: return dequant_prepared_mxfp4_avx2;
    case Type::NVFP4: return dequant_prepared_nvfp4_avx2;
    case Type::IQ4_XS: return dequant_prepared_iq4_xs_avx2;
    case Type::Q2_0: return dequant_prepared_q2_0_avx2;
    case Type::Q6_K: return decode_k6_avx2;
    case Type::Q2_K: return dequant_prepared_q2_K_avx2;
    case Type::Q3_K: return dequant_prepared_q3_K_avx2;
    default: return nullptr;
    }
}
#endif

}  // namespace

bool can_dequant(Type t) noexcept {
    return dequant_fn_for(t) != nullptr;
}

bool dequant_row(Type t, const void* src, float* dst, int64_t n) {
    const DequantFn fn = dequant_fn_for(t);
    if (fn == nullptr) [[unlikely]] return false;
    const TypeInfo* ti = type_info(t);
    if (ti == nullptr || ti->blck <= 0) [[unlikely]] return false;
    if (n < 0 || (n % ti->blck) != 0) [[unlikely]] return false;
    if (n == 0) [[unlikely]] return true;
    if (src == nullptr || dst == nullptr) [[unlikely]] return false;
    const uint64_t nu = static_cast<uint64_t>(n);
    const uint64_t nb = nu / static_cast<uint64_t>(ti->blck);
    if (nu > (std::numeric_limits<size_t>::max() / sizeof(float))) [[unlikely]] return false;
    if (ti->bytes > 0 && nb > (std::numeric_limits<size_t>::max() / ti->bytes)) [[unlikely]] return false;
    fn(src, dst, n);
    return true;
}

PreparedF32RowDecoder prepare_f32_row_decoder(Type type, int64_t elements, HalfNanPolicy half_nan) noexcept {
    PreparedF32RowDecoder plan;
    if (elements <= 0 || uint64_t(elements) > std::numeric_limits<size_t>::max() / sizeof(float)) return plan;
    const size_t rb = row_bytes(static_cast<int>(type), elements);
    if (!rb) return plan;
    auto fn = dequant_fn_for(type);
    if (type == Type::F32) fn = copy_f32_row;
    else if (type == Type::I8) fn = expand_integer_row<int8_t>;
    else if (type == Type::I16) fn = expand_integer_row<int16_t>;
    else if (type == Type::BF16) fn = expand_bf16_row;
    else if (type == Type::F16) fn = half_nan == HalfNanPolicy::PreservePayload
                                      ? expand_f16_row<true> : expand_f16_row<false>;
    else if (const auto grid = prepared_grid_decoder(type)) fn=grid;
#if defined(STRATA_PREPARED_HALF_X86)
    if (elements >= 8 && (type == Type::F16 || type == Type::BF16)) {
        // Select once at plan construction, not per row. The same CPU
        // capability probe also obeys STRATA_FORCE_ISA for parity tests.
        const auto& c = caps();
        // AVX2/F16C already saturates much of the streaming memory
        // bandwidth. A 512-bit variant was slower in the controlled CPU
        // comparison; use the 256-bit path even on wider CPUs.
        if (c.avx2) {
            if (type == Type::BF16) fn = expand_bf16_row_avx2;
            else fn = half_nan == HalfNanPolicy::PreservePayload
                         ? expand_f16_row_avx2<true> : expand_f16_row_avx2<false>;
        }
    } else if (const auto vector_fn = prepared_quant_avx2(type); vector_fn && caps().avx2) {
        fn = vector_fn;
    }
#endif
    if (!fn) return plan;
    plan.fn_ = fn;
    plan.row_bytes_ = rb;
    plan.elements_ = elements;
    return plan;
}

}  // namespace strata::quant

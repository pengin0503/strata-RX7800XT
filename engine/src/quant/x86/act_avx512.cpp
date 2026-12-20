// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/quant/x86/act_avx512.cpp - isolated AVX-512 activation quantizers for the Avx2 contract (Q8_0, Q8_1, Q8_K).
// Compiled strictly in this AVX-512 TU so act_avx2.cpp emits 0 EVEX/ZMM instructions (safe for Alder/Raptor Lake).
// Runtime-gated behind Isa::Avx512 (F/DQ/BW/VL + VNNI); bit-exact to act_avx2.cpp / quantize_q8_K_ref.
#include "tier_common.hpp"

#include "../registry.hpp"
#include "strata/quant/act.hpp"

#if !defined(_MSC_VER) && (!defined(__AVX512F__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__) || !defined(__AVX512VL__))
#error "act_avx512.cpp needs AVX-512 F, DQ, BW, and VL"
#endif

// GCC <= 12 <avx512fintrin.h> implements _mm512_undefined_* as `__Y = __Y`, triggering -W(maybe-)uninitialized under -Werror.
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

namespace strata::quant {
namespace avx512 {

static inline int q8k_ctz64_avx512(uint64_t m) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
#if defined(_M_X64) || defined(_M_AMD64)
    _BitScanForward64(&idx, m);
    return (int) idx;
#else
    if ((uint32_t) m != 0u) {
        _BitScanForward(&idx, (unsigned long) (uint32_t) m);
        return (int) idx;
    }
    _BitScanForward(&idx, (unsigned long) (uint32_t) (m >> 32));
    return 32 + (int) idx;
#endif
#else
    return __builtin_ctzll(m);
#endif
}

static inline bool zmm_all_finite_pair(__m512 v0, __m512 v1, __m512 absm, __m512 vinf) noexcept {
    const __mmask16 m0 = _mm512_cmp_ps_mask(_mm512_and_ps(v0, absm), vinf, _CMP_LT_OQ);
    const __mmask16 m1 = _mm512_cmp_ps_mask(_mm512_and_ps(v1, absm), vinf, _CMP_LT_OQ);
    return (m0 & m1) == 0xFFFFu;
}

static inline float zmm_hmax_abs_pair(__m512 v0, __m512 v1, __m512 absm) {
    const __m512 max_abs = _mm512_max_ps(_mm512_and_ps(v0, absm), _mm512_and_ps(v1, absm));
    return _mm512_reduce_max_ps(max_abs);
}

static inline __m512i zmm_scale_round_i32(__m512 v, __m512 mul) {
    // Single EVEX vcvtps2dq {rn-sae}: fuses round-to-nearest-even + int32 conversion, eliminating vrndscaleps.
    return _mm512_cvt_roundps_epi32(_mm512_mul_ps(v, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

static inline __m512i zmm_concat_i128x4(__m128i b0, __m128i b1, __m128i b2, __m128i b3) {
    const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
    const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(b2), b3, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static inline void store_q8k_bsums4(int16_t* dst, __m512i p512, __m512i sign80, __m512i zero,
                                    __m128i ones16, __m128i c2048) {
    // Compute all 4 16-byte signed sub-block sums in one ZMM VPSADBW and store all 4 int16_t in one 64-bit store (0 GPR crossings).
    // Each 64-bit lane of `sad` holds an 8-byte unsigned sum in [0, 2040], so pairwise sums minus 2048 are in [-2048, +2032].
    const __m512i sad = _mm512_sad_epu8(_mm512_xor_si512(p512, sign80), zero);
    const __m128i s16 = _mm512_cvtepi64_epi16(sad);
    const __m128i pairs = _mm_sub_epi32(_mm_madd_epi16(s16, ones16), c2048);
    _mm_storel_epi64((__m128i*) dst, _mm_packs_epi32(pairs, pairs));
}

static constexpr float kFp16Max = 65504.0f;

static inline float q8_clamp_fp16_pos(float v) noexcept {
    return std::fmin(kFp16Max, v);
}

static inline float q8_clamp_fp16_sym(float v) noexcept {
    return std::fmax(-kFp16Max, std::fmin(kFp16Max, v));
}

static inline float q8_safe_inv_127(float max_abs) noexcept {
    const float inv = (max_abs > 0.0f) ? (127.f / max_abs) : 0.0f;
    return std::isfinite(inv) ? inv : 0.0f;
}

static inline bool q8_invalid_args(const float* x, const void* vy, int64_t k, int64_t blk) noexcept {
    if (x == nullptr || vy == nullptr || k <= 0 || (k % blk) != 0) [[unlikely]] return true;
    return static_cast<uint64_t>(k) > (SIZE_MAX / sizeof(float));
}

void quantize_q8_0_avx512(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    if (q8_invalid_args(x, vy, k, QK8_0)) [[unlikely]] return;

    const int64_t nb = k / QK8_0;
    const int64_t pf_end = (nb > 7) ? (nb - 7) : 0;
    block_q8_0* STRATA_RESTRICT y = (block_q8_0*) vy;
    const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const __m512 vinf = _mm512_set1_ps(std::numeric_limits<float>::infinity());

    int64_t i = 0;
    // 2-block unroll overlaps dual 512-bit horizontal max, vdivss, and F16C conversions on Zen 5 pipes.
    for (; i + 1 < nb; i += 2, x += 64) {
        if (i < pf_end) {
            _mm_prefetch((const char*) (x + 192), _MM_HINT_T0);
            _mm_prefetch((const char*) (x + 224), _MM_HINT_T0);
        }
        const __m512 a0 = _mm512_loadu_ps(x +  0);
        const __m512 a1 = _mm512_loadu_ps(x + 16);
        const __m512 b0 = _mm512_loadu_ps(x + 32);
        const __m512 b1 = _mm512_loadu_ps(x + 48);

        const bool fin_a = zmm_all_finite_pair(a0, a1, absm, vinf);
        const bool fin_b = zmm_all_finite_pair(b0, b1, absm, vinf);
        if (!fin_a || !fin_b) [[unlikely]] {
            if (!fin_a) {
                y[i + 0].d = f2h(0.0f);
                std::memset(y[i + 0].qs, 0, QK8_0);
            } else {
                const float max_a = zmm_hmax_abs_pair(a0, a1, absm);
                y[i + 0].d = f2h(q8_clamp_fp16_pos(max_a / 127.f));
                const __m512 mul_a = _mm512_set1_ps(q8_safe_inv_127(max_a));
                _mm_storeu_si128((__m128i*) (y[i + 0].qs +  0), _mm512_cvtsepi32_epi8(zmm_scale_round_i32(a0, mul_a)));
                _mm_storeu_si128((__m128i*) (y[i + 0].qs + 16), _mm512_cvtsepi32_epi8(zmm_scale_round_i32(a1, mul_a)));
            }
            if (!fin_b) {
                y[i + 1].d = f2h(0.0f);
                std::memset(y[i + 1].qs, 0, QK8_0);
            } else {
                const float max_b = zmm_hmax_abs_pair(b0, b1, absm);
                y[i + 1].d = f2h(q8_clamp_fp16_pos(max_b / 127.f));
                const __m512 mul_b = _mm512_set1_ps(q8_safe_inv_127(max_b));
                _mm_storeu_si128((__m128i*) (y[i + 1].qs +  0), _mm512_cvtsepi32_epi8(zmm_scale_round_i32(b0, mul_b)));
                _mm_storeu_si128((__m128i*) (y[i + 1].qs + 16), _mm512_cvtsepi32_epi8(zmm_scale_round_i32(b1, mul_b)));
            }
            continue;
        }

        const float max_a = zmm_hmax_abs_pair(a0, a1, absm);
        const float max_b = zmm_hmax_abs_pair(b0, b1, absm);
        const float d_a = q8_clamp_fp16_pos(max_a / 127.f);
        const float d_b = q8_clamp_fp16_pos(max_b / 127.f);
        y[i + 0].d = f2h(d_a);
        y[i + 1].d = f2h(d_b);
        const __m512 mul_a = _mm512_set1_ps(q8_safe_inv_127(max_a));
        const __m512 mul_b = _mm512_set1_ps(q8_safe_inv_127(max_b));

        const __m512i ia0 = zmm_scale_round_i32(a0, mul_a);
        const __m512i ia1 = zmm_scale_round_i32(a1, mul_a);
        const __m512i ib0 = zmm_scale_round_i32(b0, mul_b);
        const __m512i ib1 = zmm_scale_round_i32(b1, mul_b);
        _mm_storeu_si128((__m128i*) (y[i + 0].qs +  0), _mm512_cvtsepi32_epi8(ia0));
        _mm_storeu_si128((__m128i*) (y[i + 0].qs + 16), _mm512_cvtsepi32_epi8(ia1));
        _mm_storeu_si128((__m128i*) (y[i + 1].qs +  0), _mm512_cvtsepi32_epi8(ib0));
        _mm_storeu_si128((__m128i*) (y[i + 1].qs + 16), _mm512_cvtsepi32_epi8(ib1));
    }
    if (i < nb) [[unlikely]] {
        const __m512 v0 = _mm512_loadu_ps(x);
        const __m512 v1 = _mm512_loadu_ps(x + 16);
        if (!zmm_all_finite_pair(v0, v1, absm, vinf)) [[unlikely]] {
            y[i].d = f2h(0.0f);
            std::memset(y[i].qs, 0, QK8_0);
            return;
        }

        const float max_scalar = zmm_hmax_abs_pair(v0, v1, absm);
        const float d = q8_clamp_fp16_pos(max_scalar / 127.f);
        y[i].d = f2h(d);
        const __m512 mul = _mm512_set1_ps(q8_safe_inv_127(max_scalar));

        const __m512i i0 = zmm_scale_round_i32(v0, mul);
        const __m512i i1 = zmm_scale_round_i32(v1, mul);
        _mm_storeu_si128((__m128i*) (y[i].qs +  0), _mm512_cvtsepi32_epi8(i0));
        _mm_storeu_si128((__m128i*) (y[i].qs + 16), _mm512_cvtsepi32_epi8(i1));
    }
}

void quantize_q8_1_avx512(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    assert(QK8_1 == 32);
    if (q8_invalid_args(x, vy, k, QK8_1)) [[unlikely]] return;

    const int64_t nb = k / QK8_1;
    const int64_t pf_end = (nb > 7) ? (nb - 7) : 0;
    block_q8_1* STRATA_RESTRICT y = (block_q8_1*) vy;
    const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const __m512 vinf = _mm512_set1_ps(std::numeric_limits<float>::infinity());

    int64_t i = 0;
    for (; i + 1 < nb; i += 2, x += 64) {
        if (i < pf_end) {
            _mm_prefetch((const char*) (x + 192), _MM_HINT_T0);
            _mm_prefetch((const char*) (x + 224), _MM_HINT_T0);
        }
        const __m512 a0 = _mm512_loadu_ps(x +  0);
        const __m512 a1 = _mm512_loadu_ps(x + 16);
        const __m512 b0 = _mm512_loadu_ps(x + 32);
        const __m512 b1 = _mm512_loadu_ps(x + 48);

        const bool fin_a = zmm_all_finite_pair(a0, a1, absm, vinf);
        const bool fin_b = zmm_all_finite_pair(b0, b1, absm, vinf);
        if (!fin_a || !fin_b) [[unlikely]] {
            if (!fin_a) {
                y[i + 0].d = f2h(0.0f);
                y[i + 0].s = f2h(0.0f);
                std::memset(y[i + 0].qs, 0, QK8_1);
            } else {
                const float max_a = zmm_hmax_abs_pair(a0, a1, absm);
                const float d_a = q8_clamp_fp16_pos(max_a / 127.f);
                y[i + 0].d = f2h(d_a);
                const __m512 mul_a = _mm512_set1_ps(q8_safe_inv_127(max_a));
                const __m512i ia0 = zmm_scale_round_i32(a0, mul_a);
                const __m512i ia1 = zmm_scale_round_i32(a1, mul_a);
                const int sumi_a = _mm512_reduce_add_epi32(_mm512_add_epi32(ia0, ia1));
                y[i + 0].s = f2h(q8_clamp_fp16_sym(d_a * (float) sumi_a));
                _mm_storeu_si128((__m128i*) (y[i + 0].qs +  0), _mm512_cvtsepi32_epi8(ia0));
                _mm_storeu_si128((__m128i*) (y[i + 0].qs + 16), _mm512_cvtsepi32_epi8(ia1));
            }
            if (!fin_b) {
                y[i + 1].d = f2h(0.0f);
                y[i + 1].s = f2h(0.0f);
                std::memset(y[i + 1].qs, 0, QK8_1);
            } else {
                const float max_b = zmm_hmax_abs_pair(b0, b1, absm);
                const float d_b = q8_clamp_fp16_pos(max_b / 127.f);
                y[i + 1].d = f2h(d_b);
                const __m512 mul_b = _mm512_set1_ps(q8_safe_inv_127(max_b));
                const __m512i ib0 = zmm_scale_round_i32(b0, mul_b);
                const __m512i ib1 = zmm_scale_round_i32(b1, mul_b);
                const int sumi_b = _mm512_reduce_add_epi32(_mm512_add_epi32(ib0, ib1));
                y[i + 1].s = f2h(q8_clamp_fp16_sym(d_b * (float) sumi_b));
                _mm_storeu_si128((__m128i*) (y[i + 1].qs +  0), _mm512_cvtsepi32_epi8(ib0));
                _mm_storeu_si128((__m128i*) (y[i + 1].qs + 16), _mm512_cvtsepi32_epi8(ib1));
            }
            continue;
        }

        const float max_a = zmm_hmax_abs_pair(a0, a1, absm);
        const float max_b = zmm_hmax_abs_pair(b0, b1, absm);
        const float d_a = q8_clamp_fp16_pos(max_a / 127.f);
        const float d_b = q8_clamp_fp16_pos(max_b / 127.f);
        y[i + 0].d = f2h(d_a);
        y[i + 1].d = f2h(d_b);
        const __m512 mul_a = _mm512_set1_ps(q8_safe_inv_127(max_a));
        const __m512 mul_b = _mm512_set1_ps(q8_safe_inv_127(max_b));

        const __m512i ia0 = zmm_scale_round_i32(a0, mul_a);
        const __m512i ia1 = zmm_scale_round_i32(a1, mul_a);
        const __m512i ib0 = zmm_scale_round_i32(b0, mul_b);
        const __m512i ib1 = zmm_scale_round_i32(b1, mul_b);
        const int sumi_a = _mm512_reduce_add_epi32(_mm512_add_epi32(ia0, ia1));
        const int sumi_b = _mm512_reduce_add_epi32(_mm512_add_epi32(ib0, ib1));
        y[i + 0].s = f2h(q8_clamp_fp16_sym(d_a * (float) sumi_a));
        y[i + 1].s = f2h(q8_clamp_fp16_sym(d_b * (float) sumi_b));
        _mm_storeu_si128((__m128i*) (y[i + 0].qs +  0), _mm512_cvtsepi32_epi8(ia0));
        _mm_storeu_si128((__m128i*) (y[i + 0].qs + 16), _mm512_cvtsepi32_epi8(ia1));
        _mm_storeu_si128((__m128i*) (y[i + 1].qs +  0), _mm512_cvtsepi32_epi8(ib0));
        _mm_storeu_si128((__m128i*) (y[i + 1].qs + 16), _mm512_cvtsepi32_epi8(ib1));
    }
    if (i < nb) [[unlikely]] {
        const __m512 v0 = _mm512_loadu_ps(x);
        const __m512 v1 = _mm512_loadu_ps(x + 16);
        if (!zmm_all_finite_pair(v0, v1, absm, vinf)) [[unlikely]] {
            y[i].d = f2h(0.0f);
            y[i].s = f2h(0.0f);
            std::memset(y[i].qs, 0, QK8_1);
            return;
        }

        const float max_scalar = zmm_hmax_abs_pair(v0, v1, absm);
        const float d = q8_clamp_fp16_pos(max_scalar / 127.f);
        y[i].d = f2h(d);
        const __m512 mul = _mm512_set1_ps(q8_safe_inv_127(max_scalar));

        const __m512i i0 = zmm_scale_round_i32(v0, mul);
        const __m512i i1 = zmm_scale_round_i32(v1, mul);
        const int sumi = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
        y[i].s = f2h(q8_clamp_fp16_sym(d * (float) sumi));
        _mm_storeu_si128((__m128i*) (y[i].qs +  0), _mm512_cvtsepi32_epi8(i0));
        _mm_storeu_si128((__m128i*) (y[i].qs + 16), _mm512_cvtsepi32_epi8(i1));
    }
}

void quantize_q8_K_avx512(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    if (q8_invalid_args(x, vy, k, QK_K)) [[unlikely]] return;

    block_q8_K* STRATA_RESTRICT y = (block_q8_K*) vy;
    const int64_t nb = k / QK_K;
    const int64_t pf_end = (nb > 1) ? (nb - 1) : 0;

    const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const __m512 magic = _mm512_set1_ps(12582912.f);
    const __m512i mant = _mm512_set1_epi32(0x007fffff);
    const __m512i off = _mm512_set1_epi32(0x00400000);
    const __m512i c127 = _mm512_set1_epi32(127);
    const __m512i sign80 = _mm512_set1_epi8((char) 0x80);
    const __m512i zero = _mm512_setzero_si512();
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i c2048 = _mm_set1_epi32(2048);

    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        if (i < pf_end) {
            _mm_prefetch((const char*) (x + QK_K +   0), _MM_HINT_T0);
            _mm_prefetch((const char*) (x + QK_K +  64), _MM_HINT_T0);
            _mm_prefetch((const char*) (x + QK_K + 128), _MM_HINT_T0);
            _mm_prefetch((const char*) (x + QK_K + 192), _MM_HINT_T0);
        }

        // 4x ZMM max(abs(x)): 4 iterations cover all 256 floats across Zen 5 dual 512-bit pipes
        __m512 m0 = _mm512_setzero_ps();
        __m512 m1 = _mm512_setzero_ps();
        __m512 m2 = _mm512_setzero_ps();
        __m512 m3 = _mm512_setzero_ps();
        const __m512 vinf = _mm512_set1_ps(std::numeric_limits<float>::infinity());
        __mmask16 fin = 0xFFFFu;
        for (int j = 0; j < QK_K; j += 64) {
            const __m512 a0 = _mm512_and_ps(_mm512_loadu_ps(x + j +  0), absm);
            const __m512 a1 = _mm512_and_ps(_mm512_loadu_ps(x + j + 16), absm);
            const __m512 a2 = _mm512_and_ps(_mm512_loadu_ps(x + j + 32), absm);
            const __m512 a3 = _mm512_and_ps(_mm512_loadu_ps(x + j + 48), absm);
            fin &= _mm512_cmp_ps_mask(a0, vinf, _CMP_LT_OQ);
            fin &= _mm512_cmp_ps_mask(a1, vinf, _CMP_LT_OQ);
            fin &= _mm512_cmp_ps_mask(a2, vinf, _CMP_LT_OQ);
            fin &= _mm512_cmp_ps_mask(a3, vinf, _CMP_LT_OQ);
            m0 = _mm512_max_ps(a0, m0);
            m1 = _mm512_max_ps(a1, m1);
            m2 = _mm512_max_ps(a2, m2);
            m3 = _mm512_max_ps(a3, m3);
        }
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));
        if (fin != 0xFFFFu || !(amax > 0.0f) || !std::isfinite(amax)) [[unlikely]] {
            y[i].d = 0;
            _mm512_storeu_si512((__m512i*) (y[i].qs +   0), zero);
            _mm512_storeu_si512((__m512i*) (y[i].qs +  64), zero);
            _mm512_storeu_si512((__m512i*) (y[i].qs + 128), zero);
            _mm512_storeu_si512((__m512i*) (y[i].qs + 192), zero);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }

        // Exact first-occurrence sign scan matching q8_K_ref (`if (ax > amax)`): 64 floats/iter via 4x ZMM opmasks
        float mx = 0.f;
        const __m512 va = _mm512_set1_ps(amax);
        for (int j = 0; j < QK_K; j += 64) {
            const uint64_t m0k = (uint64_t) (uint16_t) _mm512_cmp_ps_mask(_mm512_and_ps(_mm512_loadu_ps(x + j +  0), absm), va, _CMP_EQ_OQ);
            const uint64_t m1k = (uint64_t) (uint16_t) _mm512_cmp_ps_mask(_mm512_and_ps(_mm512_loadu_ps(x + j + 16), absm), va, _CMP_EQ_OQ);
            const uint64_t m2k = (uint64_t) (uint16_t) _mm512_cmp_ps_mask(_mm512_and_ps(_mm512_loadu_ps(x + j + 32), absm), va, _CMP_EQ_OQ);
            const uint64_t m3k = (uint64_t) (uint16_t) _mm512_cmp_ps_mask(_mm512_and_ps(_mm512_loadu_ps(x + j + 48), absm), va, _CMP_EQ_OQ);
            const uint64_t msk = m0k | (m1k << 16) | (m2k << 32) | (m3k << 48);
            if (msk) {
                mx = x[j + q8k_ctz64_avx512(msk)];
                break;
            }
        }
        if (mx == 0.0f) [[unlikely]] {
            y[i].d = 0;
            _mm512_storeu_si512((__m512i*) (y[i].qs +   0), zero);
            _mm512_storeu_si512((__m512i*) (y[i].qs +  64), zero);
            _mm512_storeu_si512((__m512i*) (y[i].qs + 128), zero);
            _mm512_storeu_si512((__m512i*) (y[i].qs + 192), zero);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }

        const float iscale = -127.f / mx;
        if (!std::isfinite(iscale) || iscale == 0.0f) [[unlikely]] {
            y[i].d = 0;
            _mm512_storeu_si512((__m512i*) (y[i].qs +   0), zero);
            _mm512_storeu_si512((__m512i*) (y[i].qs +  64), zero);
            _mm512_storeu_si512((__m512i*) (y[i].qs + 128), zero);
            _mm512_storeu_si512((__m512i*) (y[i].qs + 192), zero);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const __m512 vis = _mm512_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 64) {
            __m128i b[4];
            for (int q = 0; q < 4; ++q) {
                __m512 p = _mm512_mul_ps(vis, _mm512_loadu_ps(x + j + 16 * q));
#if defined(__GNUC__)
                // Keep multiply rounded before add to match scalar nearest_int(iscale * x) bit-for-bit
                __asm__("" : "+v"(p));
#endif
                const __m512 t = _mm512_add_ps(p, magic);
                const __m512i vi = _mm512_min_epi32(_mm512_sub_epi32(_mm512_and_si512(_mm512_castps_si512(t), mant), off), c127);
                b[q] = _mm512_cvtepi32_epi8(vi);
            }
            const __m512i p512 = zmm_concat_i128x4(b[0], b[1], b[2], b[3]);
            _mm512_storeu_si512((__m512i*) (y[i].qs + j), p512);
            store_q8k_bsums4(y[i].bsums + j / 16, p512, sign80, zero, ones16, c2048);
        }
        y[i].d = 1 / iscale;
    }
}

}  // namespace avx512

#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic pop
#endif

namespace {
const ActKernel kTable[] = {
    {avx512::quantize_q8_0_avx512, Type::Q8_0, Arith::Avx2, Isa::Avx512, "avx512_q8_0"},
    {avx512::quantize_q8_1_avx512, Type::Q8_1, Arith::Avx2, Isa::Avx512, "avx512_q8_1"},
    {avx512::quantize_q8_K_avx512, Type::Q8_K, Arith::Avx2, Isa::Avx512, "avx512_q8_K"},
};
}  // namespace

ActTable avx512_act_table() noexcept { return {kTable, (int) (sizeof kTable / sizeof kTable[0])}; }

}  // namespace strata::quant

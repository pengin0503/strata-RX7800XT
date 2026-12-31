// src/quant/act_ref.cpp - the reference activation quantizers (Generic contract) and the Q4_0 requantizer.
//
// Derived from ggml's `quantize_row_q8_0_ref`, `quantize_row_q8_1_ref`, `quantize_row_q8_K_ref` and `quantize_row_q4_0_ref` (llama.cpp
// ggml/src/ggml-quants.c at 3cf03257f219afbe7334045ff7c6a06ac68c627d, Copyright (c) 2023-2026 The ggml authors, MIT).  Q8_0 / Q8_1 round half
// away from zero (roundf) here; ggml's AVX / AVX2 quantizers round half to even (x86/act_avx*.cpp).  Q8_K is ggml's scalar code on every x86
// flavour, and its scale is -127/max, not -128/max (the comment in the loop says why): do not "fix" that.
// Zen 5 AVX-512F / F16C / L1D+L2 prefetch fast paths preserve bit-exact Generic rounding semantics.
#include "strata/quant/act.hpp"

#include <cassert>
#include <algorithm>
#include <limits>

#if defined(__AVX512F__) || defined(__F16C__) || \
    (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
#include <immintrin.h>
#endif

#include "internal.hpp"
#include "registry.hpp"

#define GGML_UNUSED(x) (void) (x)
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

namespace strata::quant {
namespace {

inline void act_prefetch_l1(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#else
    (void) p;
#endif
}

inline void act_prefetch_l2(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 2);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T1);
#else
    (void) p;
#endif
}

inline uint16_t act_fp32_to_fp16(float f) noexcept {
#if defined(__F16C__)
    return static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
#else
    return fp32_to_fp16(f);
#endif
}

#if defined(__AVX512F__)
inline int act_ctz16(unsigned m) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, m);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(m);
#endif
}

// Bit-exact IEEE-754 roundf (round half away from zero) for 16 float lanes in [-127, 127].
inline __m512i avx512_roundf_epi32(__m512 v) noexcept {
    const __m512i sign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const __m512 v_abs = _mm512_abs_ps(v);
    const __m512 v_trunc = _mm512_roundscale_ps(v_abs, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m512 frac = _mm512_sub_ps(v_abs, v_trunc);
    const __mmask16 ge_half = _mm512_cmp_ps_mask(frac, _mm512_set1_ps(0.5f), _CMP_GE_OQ);
    const __m512 v_round_abs = _mm512_mask_add_ps(v_trunc, ge_half, v_trunc, _mm512_set1_ps(1.0f));
    const __m512i v_bits = _mm512_or_si512(
        _mm512_castps_si512(v_round_abs),
        _mm512_and_si512(_mm512_castps_si512(v), sign_mask));
    return _mm512_cvttps_epi32(_mm512_castsi512_ps(v_bits));
}
inline bool avx512_all_finite(__m512 v) noexcept {
    const __m512 vinf = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    return _mm512_cmp_ps_mask(_mm512_abs_ps(v), vinf, _CMP_LT_OQ) == 0xFFFFu;
}
#endif

void q8_0_ref(const float* STRATA_RESTRICT x, block_q8_0* STRATA_RESTRICT y, int64_t k) {
    assert(k % QK8_0 == 0);
    if (k <= 0 || (k % QK8_0) != 0 || x == nullptr || y == nullptr) return;
    const int64_t nb = k / QK8_0;

    for (int64_t i = 0; i < nb; i++) {
        if (i + 2 < nb) act_prefetch_l1(x + (size_t) (i + 2) * QK8_0);
        if (i + 8 < nb) act_prefetch_l2(x + (size_t) (i + 8) * QK8_0);
#if defined(__AVX512F__)
        static_assert(QK8_0 == 32, "QK8_0 must be 32");
        const float* xb = x + (size_t) i * QK8_0;
        const __m512 v0 = _mm512_loadu_ps(xb);
        const __m512 v1 = _mm512_loadu_ps(xb + 16);
        if (!avx512_all_finite(v0) || !avx512_all_finite(v1)) {
            y[i].d = act_fp32_to_fp16(0.0f);
            std::memset(y[i].qs, 0, QK8_0);
            continue;
        }
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
        constexpr float kFp16Max = 65504.0f;
        const float d = std::isfinite(amax) ? std::fmin(kFp16Max, amax / ((1 << 7) - 1)) : 0.0f;
        const float id = (d > 0.0f && std::isfinite(1.0f / d)) ? 1.0f / d : 0.0f;
        y[i].d = act_fp32_to_fp16(d);
        const __m512 vid = _mm512_set1_ps(id);
        __m512 scaled0 = _mm512_mul_ps(v0,vid), scaled1 = _mm512_mul_ps(v1,vid);
        // When the half scale clips, clamp before the integer conversion.
        // The ordinary rows retain the original SIMD rounding sequence.
        if (amax > kFp16Max * 127.0f) [[unlikely]] {
            const auto clamp = [](__m512 v) { return _mm512_max_ps(_mm512_set1_ps(-127.0f),
                                                     _mm512_min_ps(_mm512_set1_ps(127.0f),v)); };
            scaled0 = clamp(scaled0); scaled1 = clamp(scaled1);
        }
        const __m512i q0 = avx512_roundf_epi32(scaled0);
        const __m512i q1 = avx512_roundf_epi32(scaled1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y[i].qs), _mm512_cvtsepi32_epi8(q0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y[i].qs + 16), _mm512_cvtsepi32_epi8(q1));
#else
        float amax = 0.0f; // absolute max
        bool has_nonfinite = false;

        for (int j = 0; j < QK8_0; j++) {
            const float v = x[i*QK8_0 + j];
            if (!std::isfinite(v)) { has_nonfinite = true; break; }
            amax = MAX(amax, fabsf(v));
        }

        if (has_nonfinite) {
            y[i].d = act_fp32_to_fp16(0.0f);
            std::memset(y[i].qs, 0, QK8_0);
            continue;
        }

        constexpr float kFp16Max = 65504.0f;
        const float d = std::isfinite(amax) ? std::fmin(kFp16Max, amax / ((1 << 7) - 1)) : 0.0f;
        const float id = (d > 0.0f && std::isfinite(1.0f / d)) ? 1.0f / d : 0.0f;

        y[i].d = act_fp32_to_fp16(d);

        for (int j = 0; j < QK8_0; ++j) {
            const float x0 = std::fmax(-127.0f, std::fmin(127.0f, x[i*QK8_0 + j]*id));

            y[i].qs[j] = static_cast<int8_t>(roundf(x0));
        }
#endif
    }
}

void q8_1_ref(const float* STRATA_RESTRICT x, block_q8_1* STRATA_RESTRICT y, int64_t k) {
    assert(QK8_1 == 32);
    assert(k % QK8_1 == 0);
    if (k <= 0 || (k % QK8_1) != 0 || x == nullptr || y == nullptr) return;
    const int64_t nb = k / QK8_1;

    for (int64_t i = 0; i < nb; i++) {
        if (i + 2 < nb) act_prefetch_l1(x + (size_t) (i + 2) * QK8_1);
        if (i + 8 < nb) act_prefetch_l2(x + (size_t) (i + 8) * QK8_1);
#if defined(__AVX512F__)
        static_assert(QK8_1 == 32, "QK8_1 must be 32");
        const float* xb = x + (size_t) i * QK8_1;
        const __m512 v0 = _mm512_loadu_ps(xb);
        const __m512 v1 = _mm512_loadu_ps(xb + 16);
        if (!avx512_all_finite(v0) || !avx512_all_finite(v1)) {
            y[i].d = act_fp32_to_fp16(0.0f);
            y[i].s = act_fp32_to_fp16(0.0f);
            std::memset(y[i].qs, 0, QK8_1);
            continue;
        }
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
        constexpr float kFp16Max = 65504.0f;
        const float d = std::isfinite(amax) ? std::fmin(kFp16Max, amax / ((1 << 7) - 1)) : 0.0f;
        const float id = (d > 0.0f && std::isfinite(1.0f / d)) ? 1.0f / d : 0.0f;
        y[i].d = act_fp32_to_fp16(d);
        const __m512 vid = _mm512_set1_ps(id);
        __m512 scaled0 = _mm512_mul_ps(v0,vid), scaled1 = _mm512_mul_ps(v1,vid);
        if (amax > kFp16Max * 127.0f) [[unlikely]] {
            const auto clamp = [](__m512 v) { return _mm512_max_ps(_mm512_set1_ps(-127.0f),
                                                     _mm512_min_ps(_mm512_set1_ps(127.0f),v)); };
            scaled0 = clamp(scaled0); scaled1 = clamp(scaled1);
        }
        const __m128i qb0 = _mm512_cvtsepi32_epi8(avx512_roundf_epi32(scaled0));
        const __m128i qb1 = _mm512_cvtsepi32_epi8(avx512_roundf_epi32(scaled1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y[i].qs), qb0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y[i].qs + 16), qb1);
        const int sum = _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_cvtepi8_epi32(qb0), _mm512_cvtepi8_epi32(qb1)));
        const float s = std::fmax(-kFp16Max, std::fmin(kFp16Max, sum * d));
        y[i].s = act_fp32_to_fp16(s);
#else
        float amax = 0.0f; // absolute max
        bool has_nonfinite = false;

        for (int j = 0; j < QK8_1; j++) {
            const float v = x[i*QK8_1 + j];
            if (!std::isfinite(v)) { has_nonfinite = true; break; }
            amax = MAX(amax, fabsf(v));
        }

        if (has_nonfinite) {
            y[i].d = act_fp32_to_fp16(0.0f);
            y[i].s = act_fp32_to_fp16(0.0f);
            std::memset(y[i].qs, 0, QK8_1);
            continue;
        }

        constexpr float kFp16Max = 65504.0f;
        const float d = std::isfinite(amax) ? std::fmin(kFp16Max, amax / ((1 << 7) - 1)) : 0.0f;
        const float id = (d > 0.0f && std::isfinite(1.0f / d)) ? 1.0f / d : 0.0f;

        y[i].d = act_fp32_to_fp16(d);

        int sum = 0;

        for (int j = 0; j < QK8_1/2; ++j) {
            const float v0 = std::fmax(-127.0f, std::fmin(127.0f, x[i*QK8_1           + j]*id));
            const float v1 = std::fmax(-127.0f, std::fmin(127.0f, x[i*QK8_1 + QK8_1/2 + j]*id));

            y[i].qs[          j] = static_cast<int8_t>(roundf(v0));
            y[i].qs[QK8_1/2 + j] = static_cast<int8_t>(roundf(v1));

            sum += y[i].qs[          j];
            sum += y[i].qs[QK8_1/2 + j];
        }

        const float s = std::fmax(-kFp16Max, std::fmin(kFp16Max, sum * d));
        y[i].s = act_fp32_to_fp16(s);
#endif
    }
}

void q8_K_ref(const float* STRATA_RESTRICT x, block_q8_K* STRATA_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    if (k <= 0 || (k % QK_K) != 0 || x == nullptr || y == nullptr) return;
    const int64_t nb = k / QK_K;

    for (int64_t i = 0; i < nb; i++) {
        if (i + 1 < nb) act_prefetch_l1(x + QK_K);
        if (i + 2 < nb) act_prefetch_l2(x + 2 * QK_K);
#if defined(__AVX512F__)
        static_assert(QK_K == 256, "QK_K must be 256");
        __m512 vmax0 = _mm512_setzero_ps();
        __m512 vmax1 = _mm512_setzero_ps();
        const __m512 vinf = _mm512_set1_ps(std::numeric_limits<float>::infinity());
        __mmask16 fin = 0xFFFFu;
        for (int j = 0; j < QK_K; j += 32) {
            const __m512 a0 = _mm512_abs_ps(_mm512_loadu_ps(x + j));
            const __m512 a1 = _mm512_abs_ps(_mm512_loadu_ps(x + j + 16));
            fin &= _mm512_cmp_ps_mask(a0, vinf, _CMP_LT_OQ);
            fin &= _mm512_cmp_ps_mask(a1, vinf, _CMP_LT_OQ);
            vmax0 = _mm512_max_ps(a0, vmax0);
            vmax1 = _mm512_max_ps(a1, vmax1);
        }
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
        if (fin != 0xFFFFu || !(amax > 0.0f) || !std::isfinite(amax)) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        // Locate the first element achieving `amax` (matches scalar `if (ax > amax) { amax = ax; max = x[j]; }`).
        const __m512 vamax = _mm512_set1_ps(amax);
        float max = 0.0f;
        for (int j = 0; j < QK_K; j += 16) {
            const __mmask16 eq = _mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_loadu_ps(x + j)), vamax, _CMP_EQ_OQ);
            if (eq != 0) {
                const int lane = act_ctz16(static_cast<unsigned>(eq));
                max = x[j + lane];
                break;
            }
        }
        if (max == 0.0f) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        //const float iscale = -128.f/max;
        // We need this change for IQ2_XXS, else the AVX implementation becomes very awkward
        const float iscale = -127.f / max;
        if (!std::isfinite(iscale) || iscale == 0.0f) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        const __m512 viscale = _mm512_set1_ps(iscale);
        const __m512i v127 = _mm512_set1_epi32(127);
        for (int g = 0; g < QK_K / 16; ++g) {
            const __m512 xv = _mm512_loadu_ps(x + g * 16);
            // `_mm512_cvtps_epi32` uses round-half-to-even (matching `nearest_int` for |v| <= 4194303).
            const __m512i qi = _mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(xv, viscale)), v127);
            const __m128i qb = _mm512_cvtepi32_epi8(qi);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y[i].qs + g * 16), qb);
            y[i].bsums[g] = static_cast<int16_t>(_mm512_reduce_add_epi32(_mm512_cvtepi8_epi32(qb)));
        }
        y[i].d = 1 / iscale;
        x += QK_K;
#else
        float max = 0;
        float amax = 0;
        bool has_nonfinite = false;
        for (int j = 0; j < QK_K; ++j) {
            if (!std::isfinite(x[j])) { has_nonfinite = true; break; }
            float ax = fabsf(x[j]);
            if (ax > amax) {
                amax = ax; max = x[j];
            }
        }
        if (has_nonfinite || !(amax > 0.0f) || !std::isfinite(amax)) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        //const float iscale = -128.f/max;
        // We need this change for IQ2_XXS, else the AVX implementation becomes very awkward
        const float iscale = -127.f/max;
        if (!std::isfinite(iscale) || iscale == 0.0f) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        for (int j = 0; j < QK_K; ++j) {
            int v = nearest_int(iscale*x[j]);
            y[i].qs[j] = MIN(127, v);
        }
        for (int j = 0; j < QK_K/16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) {
                sum += y[i].qs[j*16 + ii];
            }
            y[i].bsums[j] = sum;
        }
        y[i].d = 1/iscale;
        x += QK_K;
#endif
    }
}

void q4_0_ref(const float* STRATA_RESTRICT x, block_q4_0* STRATA_RESTRICT y, int64_t k) {
    static const int qk = QK4_0;

    assert(k % qk == 0);
    if (k <= 0 || (k % qk) != 0 || x == nullptr || y == nullptr) return;

    const int64_t nb = k / qk;

    for (int64_t i = 0; i < nb; i++) {
        if (i + 2 < nb) act_prefetch_l1(x + (size_t) (i + 2) * qk);
        if (i + 8 < nb) act_prefetch_l2(x + (size_t) (i + 8) * qk);
#if defined(__AVX512F__)
        static_assert(QK4_0 == 32, "QK4_0 must be 32");
        const float* xb = x + (size_t) i * qk;
        const __m512 v0 = _mm512_loadu_ps(xb);
        const __m512 v1 = _mm512_loadu_ps(xb + 16);
        if (!avx512_all_finite(v0) || !avx512_all_finite(v1)) {
            y[i].d = act_fp32_to_fp16(0.0f);
            std::memset(y[i].qs, 0, qk / 2);
            continue;
        }
        const __m512 a0 = _mm512_abs_ps(v0);
        const __m512 a1 = _mm512_abs_ps(v1);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        float max = 0.0f;
        if (amax > 0.0f) {
            const __m512 vamax = _mm512_set1_ps(amax);
            const __mmask16 m0 = _mm512_cmp_ps_mask(a0, vamax, _CMP_EQ_OQ);
            if (m0 != 0) {
                max = xb[act_ctz16(static_cast<unsigned>(m0))];
            } else {
                const __mmask16 m1 = _mm512_cmp_ps_mask(a1, vamax, _CMP_EQ_OQ);
                if (m1 != 0) max = xb[16 + act_ctz16(static_cast<unsigned>(m1))];
            }
        }
        constexpr float kFp16Max = 65504.0f;
        const float d  = std::isfinite(max) ? std::fmax(-kFp16Max, std::fmin(kFp16Max, max / -8)) : 0.0f;
        const float id = (d != 0.0f && std::isfinite(1.0f / d)) ? 1.0f / d : 0.0f;
        y[i].d = act_fp32_to_fp16(d);
        const __m512 vid = _mm512_set1_ps(id);
        const __m512 v85 = _mm512_set1_ps(8.5f);
        const __m512i v15 = _mm512_set1_epi32(15);
        __m512 shifted0 = _mm512_add_ps(_mm512_mul_ps(v0,vid),v85);
        __m512 shifted1 = _mm512_add_ps(_mm512_mul_ps(v1,vid),v85);
        if (amax > kFp16Max * 8.0f) [[unlikely]] {
            const auto clamp = [](__m512 v) { return _mm512_max_ps(_mm512_setzero_ps(),
                                               _mm512_min_ps(_mm512_set1_ps(15.0f),v)); };
            shifted0=clamp(shifted0); shifted1=clamp(shifted1);
        }
        const __m512i xi0 = _mm512_min_epi32(_mm512_cvttps_epi32(shifted0),v15);
        const __m512i xi1 = _mm512_min_epi32(_mm512_cvttps_epi32(shifted1),v15);
        const __m512i packed = _mm512_or_si512(_mm512_and_si512(xi0, v15), _mm512_slli_epi32(xi1, 4));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y[i].qs), _mm512_cvtepi32_epi8(packed));
#else
        float amax = 0.0f; // absolute max
        float max  = 0.0f;
        bool has_nonfinite = false;

        for (int j = 0; j < qk; j++) {
            const float v = x[i*qk + j];
            if (!std::isfinite(v)) { has_nonfinite = true; break; }
            if (amax < fabsf(v)) {
                amax = fabsf(v);
                max  = v;
            }
        }

        if (has_nonfinite) {
            y[i].d = act_fp32_to_fp16(0.0f);
            std::memset(y[i].qs, 0, qk / 2);
            continue;
        }

        constexpr float kFp16Max = 65504.0f;
        const float d  = std::isfinite(max) ? std::fmax(-kFp16Max, std::fmin(kFp16Max, max / -8)) : 0.0f;
        const float id = (d != 0.0f && std::isfinite(1.0f / d)) ? 1.0f / d : 0.0f;

        y[i].d = act_fp32_to_fp16(d);

        if (amax > kFp16Max * 8.0f) [[unlikely]] {
            // Rare clipped scale: the normalized value need not fit in
            // an int8. Clamp the floating value before narrowing.
            for (int j = 0; j < qk/2; ++j) {
                const auto code = [&](float v) {
                    return static_cast<uint8_t>(std::clamp(v*id+8.5f,0.0f,15.0f));
                };
                y[i].qs[j] = static_cast<uint8_t>(code(x[i*qk+j]) | (code(x[i*qk+qk/2+j])<<4));
            }
        } else {
            for (int j = 0; j < qk/2; ++j) {
                const float x0 = x[i*qk + 0    + j]*id;
                const float x1 = x[i*qk + qk/2 + j]*id;
                const uint8_t xi0 = MIN(15, (int8_t)(x0 + 8.5f));
                const uint8_t xi1 = MIN(15, (int8_t)(x1 + 8.5f));

                y[i].qs[j]  = xi0;
                y[i].qs[j] |= xi1 << 4;
            }
        }
#endif
    }
}

}  // namespace

void quantize_q8_0_ref(const float* x, void* y, int64_t n) { q8_0_ref(x, (block_q8_0*) y, n); }
void quantize_q8_1_ref(const float* x, void* y, int64_t n) { q8_1_ref(x, (block_q8_1*) y, n); }
void quantize_q8_K_ref(const float* x, void* y, int64_t n) { q8_K_ref(x, (block_q8_K*) y, n); }
void quantize_q4_0_ref(const float* x, void* y, int64_t n) { q4_0_ref(x, (block_q4_0*) y, n); }

namespace {
const ActKernel kGenericAct[] = {
    {quantize_q8_0_ref, Type::Q8_0, Arith::Generic, Isa::Scalar, "generic_q8_0"},
    {quantize_q8_1_ref, Type::Q8_1, Arith::Generic, Isa::Scalar, "generic_q8_1"},
    {quantize_q8_K_ref, Type::Q8_K, Arith::Generic, Isa::Scalar, "generic_q8_K"},
};
}  // namespace

ActTable generic_act_table() noexcept { return {kGenericAct, 3}; }

}  // namespace strata::quant

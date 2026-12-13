// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/quant/x86/dot_avx512.cpp - the Avx2 contract on CPUs with AVX-512 F/DQ/BW/VL + VNNI:
//   1. Ported ggml x86 dots whose mul_sum_us8_pairs_float helper takes VPDPBUSD (`__AVX512VNNI__ && __AVX512VL__`), and
//   2. Dedicated 512-bit ZMM AVX512BW + AVX512_VNNI dots for Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ3_XXS, and IQ3_S (`*_zmm`),
//      using VPDPWSSD/VPDPBUSD, dual accumulators, precomputed 64B scale/hbit tables, and L1 prefetching while preserving
//      the exact 8-lane int32 sums and float superblock accumulation order of dot_avx2.cpp (0 ULP diff, zero VBMI).
//   3. 4-row shared-activation VPDPBUSD/VPDPWSSD (`dot_*_x4`) kernels for Q4_0, Q8_0, MXFP4, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS.
// Compiled with the AVX-512 flags of cmake/backends/quant.cmake; only ever called when caps() says AVX-512 F/DQ/BW/VL + VNNI (Isa::Avx512).
#include "tier_common.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "strata/quant/dot.hpp"

// MSVC cl.exe under /arch:AVX512 exposes _mm256_dpbusd_epi32, _mm512_dpbusd_epi32, and _mm512_dpwssd_epi32 in <immintrin.h>
// without predefining __AVX512VNNI__; define it for this TU (gated at runtime by caps() checking CPUID AVX512_VNNI).
#if defined(_MSC_VER) && !defined(__clang__) && defined(__AVX512VL__) && !defined(__AVX512VNNI__)
#define __AVX512VNNI__ 1
#endif

#if !defined(_MSC_VER) && (!defined(__AVX512VNNI__) || !defined(__AVX512VL__) || !defined(__AVX512BW__))
#error "dot_avx512.cpp needs AVX-512 BW, VL, and VNNI"
#endif

// GCC <= 12 <avx512fintrin.h> implements _mm512_undefined_* as `__Y = __Y`, triggering -W(maybe-)uninitialized under -Werror.
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

namespace strata::quant {
namespace avx512 {

#include "x86_helpers.inc"
#include "x86_dots.inc"

// Precomputed 64-byte aligned ZMM scale-shuffle masks for Q4_K / Q5_K (eliminates two 256b loads + vinserti64x4 per iter).
alignas(64) static constexpr uint8_t kScaleShuffleK4Zmm[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,  8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
};

// Precomputed 64-byte aligned Q5_K high-bit test masks (low 32B tests bit 2*j, high 32B tests bit 2*j+1).
alignas(64) static constexpr uint8_t kQ5kHbitMaskZmm[256] = {
    0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
    0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
    0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02,
    0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02,
    0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04, 0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04,
    0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04, 0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04,
    0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08, 0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,
    0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08, 0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,
    0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10, 0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
    0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10, 0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
    0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20, 0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,
    0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20, 0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40, 0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40, 0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,
    0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,
};

// Precomputed 64-byte aligned vpermw (AVX512BW) index tables for Q6_K int16 scales (32 int16 lanes per ZMM).
alignas(64) static constexpr uint16_t kQ6kScalePermW[4][32] = {
    { 0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,  2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3},
    { 4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,  6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7},
    { 8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9, 10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11},
    {12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13, 14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15},
};

// ---- Shared AVX-512 / Zen 5 static inline helpers ----

static inline __m512i zmm_concat_i256(__m256i lo, __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static inline __m256i zmm_fold_add_epi32(__m512i s0, __m512i s1) {
    const __m512i s = _mm512_add_epi32(s0, s1);
    return _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
}

static inline __m512i zmm_set_epi16_halves(int16_t lo_val, int16_t hi_val) {
    return zmm_concat_i256(_mm256_set1_epi16(lo_val), _mm256_set1_epi16(hi_val));
}

static inline float hsum_float_4(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_movehdup_ps(v));
    return _mm_cvtss_f32(v);
}

static inline __m256i vnni_dot_i8_256(__m256i zero, __m256i qx, __m256i qy) {
    return _mm256_dpbusd_epi32(zero, _mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qy, qx));
}

static inline __m512i vnni_dot_i8_512(__m512i zero, __m512i qx, __m512i qy) {
    const __m512i ax = _mm512_abs_epi8(qx);
    const __mmask64 neg = _mm512_movepi8_mask(qx);
    const __m512i sy = _mm512_mask_sub_epi8(qy, neg, zero, qy);
    return _mm512_dpbusd_epi32(zero, ax, sy);
}

static inline __m256i unpack_k45_scales_mins(const uint8_t* scales) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f;
    static constexpr uint32_t kmask2 = 0x0f0f0f0f;
    static constexpr uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    std::memcpy(utmp, scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    return _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
}

static inline __m128i load_q8k_bsums_hadd(const int16_t* bsums) {
    const __m256i q8sums = _mm256_loadu_si256((const __m256i*) bsums);
    return _mm256_cvtepi32_epi16(_mm256_madd_epi16(q8sums, _mm256_set1_epi16(1)));
}

static inline void load_q8k_qs_zmm4(const int8_t* qs, __m512i out[4]) {
    out[0] = _mm512_loadu_si512((const __m512i*) (qs +   0));
    out[1] = _mm512_loadu_si512((const __m512i*) (qs +  64));
    out[2] = _mm512_loadu_si512((const __m512i*) (qs + 128));
    out[3] = _mm512_loadu_si512((const __m512i*) (qs + 192));
}

static inline void load_zmm4_aligned(const uint8_t* table, __m512i out[4]) {
    out[0] = _mm512_load_si512((const __m512i*) (table +   0));
    out[1] = _mm512_load_si512((const __m512i*) (table +  64));
    out[2] = _mm512_load_si512((const __m512i*) (table + 128));
    out[3] = _mm512_load_si512((const __m512i*) (table + 192));
}

static inline int32_t hsum_epi32_4(__m128i v) {
    const __m128i sum2 = _mm_add_epi32(v, _mm_unpackhi_epi64(v, v));
    const __m128i sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtsi128_si32(sum1);
}

static inline int32_t hsum_epi32_8(__m256i v) {
    return hsum_epi32_4(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}

static inline float q5k_accum_min(float summs, float dmin, __m128i mins16, __m128i q8s) {
    const int32_t total = hsum_epi32_4(_mm_madd_epi16(mins16, q8s));
    return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(summs),
                         _mm_mul_ss(_mm_set_ss(dmin), _mm_cvtsi32_ss(_mm_setzero_ps(), total))));
}

static inline __m512i unpack_nibbles_64_zmm(const uint8_t* p, __m512i m4) {
    const __m256i bits = _mm256_loadu_si256((const __m256i*) p);
    return _mm512_and_si512(zmm_concat_i256(bits, _mm256_srli_epi16(bits, 4)), m4);
}

static inline __m512i unpack_iq4xs_nibbles_64(const uint8_t* qs, __m512i m4b, __m512i perm_q) {
    const __m256i raw = _mm256_loadu_si256((const __m256i*) qs);
    const __m256i hi = _mm256_srli_epi16(raw, 4);
    const __m512i merged = _mm512_permutex2var_epi64(_mm512_castsi256_si512(raw), perm_q, _mm512_castsi256_si512(hi));
    return _mm512_and_si512(merged, m4b);
}

static inline __m256i q4k_zmm_block_sum(const uint8_t* q4, const __m512i q8v[4], __m512i scales512,
                                        const __m512i shufs[4], __m512i m4) {
    __m512i sumi0 = _mm512_setzero_si512();
    __m512i sumi1 = _mm512_setzero_si512();
    for (int j = 0; j < 4; ++j) {
        const __m512i scale_lh = _mm512_shuffle_epi8(scales512, shufs[j]);
        const __m512i q4_lh = unpack_nibbles_64_zmm(q4 + 32 * j, m4);
        const __m512i p16 = _mm512_maddubs_epi16(q4_lh, q8v[j]);
        if (j & 1) sumi1 = _mm512_dpwssd_epi32(sumi1, scale_lh, p16);
        else       sumi0 = _mm512_dpwssd_epi32(sumi0, scale_lh, p16);
    }
    return zmm_fold_add_epi32(sumi0, sumi1);
}

static inline __m256i q5k_zmm_block_sum(const uint8_t* q5, const uint8_t* qh, const __m512i q8v[4], __m512i scales512,
                                        const __m512i shufs[4], const __m512i hms[4], __m512i m4, __m512i m16) {
    const __m512i hbits512 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) qh));
    __m512i sumi0 = _mm512_setzero_si512();
    __m512i sumi1 = _mm512_setzero_si512();
    for (int j = 0; j < 4; ++j) {
        const __m512i scale_lh = _mm512_shuffle_epi8(scales512, shufs[j]);
        const __m512i q5_lo = unpack_nibbles_64_zmm(q5 + 32 * j, m4);
        const __mmask64 hb = _mm512_test_epi8_mask(hbits512, hms[j]);
        const __m512i q5_lh = _mm512_mask_add_epi8(q5_lo, hb, q5_lo, m16);
        const __m512i p16 = _mm512_maddubs_epi16(q5_lh, q8v[j]);
        if (j & 1) sumi1 = _mm512_dpwssd_epi32(sumi1, scale_lh, p16);
        else       sumi0 = _mm512_dpwssd_epi32(sumi0, scale_lh, p16);
    }
    return zmm_fold_add_epi32(sumi0, sumi1);
}

static inline __m256i q6k_zmm_block_sum(const block_q6_K& bx, __m256i q8sums, const __m512i q8v[4],
                                        __m512i m15, __m512i m48, const __m512i sperm[4]) {
    const __m128i scales = _mm_loadu_si128((const __m128i*) bx.scales);
    const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
    const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
    const __m512i scales_zmm = _mm512_castsi256_si512(scales_16);

    __m512i sumi0 = _mm512_setzero_si512();
    __m512i sumi1 = _mm512_setzero_si512();
    for (int j = 0; j < 2; ++j) {
        const __m512i q4bits12 = _mm512_loadu_si512((const __m512i*) (bx.ql + 64 * j));
        const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*) (bx.qh + 32 * j));

        const __m512i q4h_01 = _mm512_and_si512(
            zmm_concat_i256(_mm256_slli_epi16(q4bitsH, 4), _mm256_slli_epi16(q4bitsH, 2)), m48);
        const __m512i q4h_23 = _mm512_and_si512(
            zmm_concat_i256(q4bitsH, _mm256_srli_epi16(q4bitsH, 2)), m48);

        // vpternlogd 0xEA: (A & B) | C
        const __m512i q4_01 = _mm512_ternarylogic_epi32(q4bits12, m15, q4h_01, 0xEA);
        const __m512i q4_23 = _mm512_ternarylogic_epi32(_mm512_srli_epi16(q4bits12, 4), m15, q4h_23, 0xEA);

        const __m512i p16_01 = _mm512_maddubs_epi16(q4_01, q8v[2 * j + 0]);
        const __m512i p16_23 = _mm512_maddubs_epi16(q4_23, q8v[2 * j + 1]);

        const __m512i sc_01 = _mm512_permutexvar_epi16(sperm[2 * j + 0], scales_zmm);
        const __m512i sc_23 = _mm512_permutexvar_epi16(sperm[2 * j + 1], scales_zmm);

        sumi0 = _mm512_dpwssd_epi32(sumi0, sc_01, p16_01);
        sumi1 = _mm512_dpwssd_epi32(sumi1, sc_23, p16_23);
    }
    return _mm256_sub_epi32(zmm_fold_add_epi32(sumi0, sumi1), q8sclsub);
}

static inline __m256i iq4xs_zmm_block_sum(const block_iq4_xs& bx, const __m512i q8v[4],
                                          __m512i abs_values512, __m512i m4b, __m512i bit3, __m512i perm_q, __m512i zero) {
    uint16_t sh = bx.scales_h;
    __m512i sumi0 = zero;
    __m512i sumi1 = zero;
    for (int j = 0; j < 4; ++j) {
        const __m512i nib512 = unpack_iq4xs_nibbles_64(bx.qs + 32 * j, m4b, perm_q);
        const __m512i ax = _mm512_shuffle_epi8(abs_values512, nib512);
        const __mmask64 neg = _mm512_testn_epi8_mask(nib512, bit3);
        const __m512i sy = _mm512_mask_sub_epi8(q8v[j], neg, zero, q8v[j]);
        const __m512i p16 = _mm512_maddubs_epi16(ax, sy);
        const int16_t ls1 = (int16_t) (((bx.scales_l[j] & 0xf) | ((sh << 4) & 0x30)) - 32);
        const int16_t ls2 = (int16_t) (((bx.scales_l[j] >>  4) | ((sh << 2) & 0x30)) - 32);
        sh >>= 4;
        const __m512i sc16 = zmm_set_epi16_halves(ls1, ls2);
        if (j & 1) sumi1 = _mm512_dpwssd_epi32(sumi1, p16, sc16);
        else       sumi0 = _mm512_dpwssd_epi32(sumi0, p16, sc16);
    }
    return zmm_fold_add_epi32(sumi0, sumi1);
}

static inline __m512i iq3xxs_load_grid_64(const uint8_t* p3) {
    const __m256i lo = _mm256_set_epi32(
        (int) iq3xxs_grid[p3[ 7]], (int) iq3xxs_grid[p3[ 6]], (int) iq3xxs_grid[p3[ 5]], (int) iq3xxs_grid[p3[ 4]],
        (int) iq3xxs_grid[p3[ 3]], (int) iq3xxs_grid[p3[ 2]], (int) iq3xxs_grid[p3[ 1]], (int) iq3xxs_grid[p3[ 0]]);
    const __m256i hi = _mm256_set_epi32(
        (int) iq3xxs_grid[p3[15]], (int) iq3xxs_grid[p3[14]], (int) iq3xxs_grid[p3[13]], (int) iq3xxs_grid[p3[12]],
        (int) iq3xxs_grid[p3[11]], (int) iq3xxs_grid[p3[10]], (int) iq3xxs_grid[p3[ 9]], (int) iq3xxs_grid[p3[ 8]]);
    return zmm_concat_i256(lo, hi);
}

static inline __mmask64 iq3xxs_sign_mask64(uint32_t a0, uint32_t a1) {
    const uint64_t lo =
         (uint64_t) ksigns_iq2xs[(a0 >>  0) & 127]        |
        ((uint64_t) ksigns_iq2xs[(a0 >>  7) & 127] <<  8) |
        ((uint64_t) ksigns_iq2xs[(a0 >> 14) & 127] << 16) |
        ((uint64_t) ksigns_iq2xs[(a0 >> 21) & 127] << 24);
    const uint64_t hi =
         (uint64_t) ksigns_iq2xs[(a1 >>  0) & 127]        |
        ((uint64_t) ksigns_iq2xs[(a1 >>  7) & 127] <<  8) |
        ((uint64_t) ksigns_iq2xs[(a1 >> 14) & 127] << 16) |
        ((uint64_t) ksigns_iq2xs[(a1 >> 21) & 127] << 24);
    return _cvtu64_mask64(lo | (hi << 32));
}

static inline __m256i iq3xxs_zmm_block_sum(const block_iq3_xxs& bx, const __m512i q8v[4], __m512i zero) {
    const uint8_t* q3 = bx.qs;
    const uint8_t* gas = bx.qs + QK_K / 4;
    uint32_t aux32[2];
    __m512i sumi0 = zero;
    __m512i sumi1 = zero;
    for (int j = 0; j < 4; ++j) {
        const __m512i q2_512 = iq3xxs_load_grid_64(q3 + 16 * j);
        std::memcpy(aux32, gas + 8 * j, 8);
        const __m512i q8s_512 = _mm512_mask_sub_epi8(q8v[j], iq3xxs_sign_mask64(aux32[0], aux32[1]), zero, q8v[j]);
        const __m512i p16 = _mm512_maddubs_epi16(q2_512, q8s_512);
        const __m512i sc16 = zmm_set_epi16_halves((int16_t) (2 * (aux32[0] >> 28) + 1),
                                                  (int16_t) (2 * (aux32[1] >> 28) + 1));
        if (j & 1) sumi1 = _mm512_dpwssd_epi32(sumi1, p16, sc16);
        else       sumi0 = _mm512_dpwssd_epi32(sumi0, p16, sc16);
    }
    return zmm_fold_add_epi32(sumi0, sumi1);
}

// ---- 512-bit ZMM AVX512BW + AVX512_VNNI bit-exact kernels (Arith::Avx2 float order, zero VBMI instructions) ----

void dot_q8_0_q8_0_zmm(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    if (s == nullptr) [[unlikely]] return;
    if (n <= 0 || vx == nullptr || vy == nullptr) [[unlikely]] {
        *s = 0.0f;
        return;
    }
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const block_q8_0* STRATA_RESTRICT x = (const block_q8_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    // Native 512-bit Zen 5 ZMM VNNI (2 blocks per vpdpbusd + single vcvtdq2ps), preserving exact per-block float FMA order (0 ULP diff).
    const __m512i zero512 = _mm512_setzero_si512();
    const __m256i zero256 = _mm256_setzero_si256();
    __m256 acc = _mm256_setzero_ps();

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 4 < nb) {
            _mm_prefetch((const char*) &x[ib + 4], _MM_HINT_T0);
            _mm_prefetch((const char*) &y[ib + 4], _MM_HINT_T0);
        }
        const __m256 d0 = _mm256_set1_ps(h2f(x[ib + 0].d) * h2f(y[ib + 0].d));
        const __m256 d1 = _mm256_set1_ps(h2f(x[ib + 1].d) * h2f(y[ib + 1].d));

        const __m512i qx = zmm_concat_i256(_mm256_loadu_si256((const __m256i*) x[ib + 0].qs),
                                           _mm256_loadu_si256((const __m256i*) x[ib + 1].qs));
        const __m512i qy = zmm_concat_i256(_mm256_loadu_si256((const __m256i*) y[ib + 0].qs),
                                           _mm256_loadu_si256((const __m256i*) y[ib + 1].qs));

        const __m512 qf = _mm512_cvtepi32_ps(vnni_dot_i8_512(zero512, qx, qy));

        acc = _mm256_fmadd_ps(d0, _mm512_castps512_ps256(qf), acc);
        acc = _mm256_fmadd_ps(d1, _mm512_extractf32x8_ps(qf, 1), acc);
    }
    for (; ib < nb; ++ib) {
        const __m256 d = _mm256_set1_ps(h2f(x[ib].d) * h2f(y[ib].d));
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs);
        const __m256 q = _mm256_cvtepi32_ps(vnni_dot_i8_256(zero256, qx, qy));
        acc = _mm256_fmadd_ps(d, q, acc);
    }

    *s = hsum_float_8(acc);
}

void dot_mxfp4_q8_0_zmm(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    if (s == nullptr) [[unlikely]] return;
    if (n <= 0 || vx == nullptr || vy == nullptr) [[unlikely]] {
        *s = 0.0f;
        return;
    }
    assert(n % QK_MXFP4 == 0);
    const int nb = n / QK_MXFP4;
    const block_mxfp4* STRATA_RESTRICT x = (const block_mxfp4*) vx;
    const block_q8_0*  STRATA_RESTRICT y = (const block_q8_0*) vy;

    alignas(16) static constexpr uint8_t kFp4Plus12[16] = {
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10,  9,  8,  6,  4,  0,
    };
    const __m128i lut128 = _mm_load_si128((const __m128i*) kFp4Plus12);
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m512i m4b = _mm512_set1_epi8(0x0F);
    const __m512i c12 = _mm512_set1_epi8(12);
    const __m512i perm_q = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i zero512 = _mm512_setzero_si512();

    // Low 8 lanes = accum1 (even blocks), high 8 lanes = accum2 (odd blocks): bit-exact to dot_avx2.cpp.
    __m512 acc = _mm512_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 4 < nb) {
            _mm_prefetch((const char*) &x[ib + 4], _MM_HINT_T0);
            _mm_prefetch((const char*) &y[ib + 4], _MM_HINT_T0);
        }
        const __m512i q8_512 = zmm_concat_i256(_mm256_loadu_si256((const __m256i*) y[ib + 0].qs),
                                               _mm256_loadu_si256((const __m256i*) y[ib + 1].qs));
        const __m256i raw01 = MM256_SET_M128I(_mm_loadu_si128((const __m128i*) x[ib + 1].qs),
                                              _mm_loadu_si128((const __m128i*) x[ib + 0].qs));
        const __m256i hi01 = _mm256_srli_epi16(raw01, 4);
        const __m512i nib512 = _mm512_and_si512(
            _mm512_permutex2var_epi64(_mm512_castsi256_si512(raw01), perm_q, _mm512_castsi256_si512(hi01)), m4b);
        const __m512i u512 = _mm512_shuffle_epi8(lut512, nib512);
        const __m512i bias512 = _mm512_dpbusd_epi32(zero512, c12, q8_512);
        const __m512i p512 = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u512, q8_512), bias512);

        const float s0 = h2f(y[ib + 0].d) * e8m0_to_fp32_half(x[ib + 0].e);
        const float s1 = h2f(y[ib + 1].d) * e8m0_to_fp32_half(x[ib + 1].e);
        const __m512 sc512 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), 0xFF00, _mm_set_ss(s1));
        acc = _mm512_fmadd_ps(sc512, _mm512_cvtepi32_ps(p512), acc);
    }

    float sumf = hsum_float_8(_mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps(acc, 1)));
    if (ib < nb) {
        const float d = h2f(y[ib].d) * e8m0_to_fp32_half(x[ib].e);
        const __m256i q8_256 = _mm256_loadu_si256((const __m256i*) y[ib].qs);
        const __m128i raw = _mm_loadu_si128((const __m128i*) x[ib].qs);
        const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), _mm512_castsi512_si256(m4b));
        const __m256i u = _mm256_shuffle_epi8(_mm512_castsi512_si256(lut512), nib);
        const __m256i z256 = _mm256_setzero_si256();
        const __m256i p = _mm256_sub_epi32(_mm256_dpbusd_epi32(z256, u, q8_256),
                                           _mm256_dpbusd_epi32(z256, _mm512_castsi512_si256(c12), q8_256));
        sumf += d * (float) hsum_epi32_8(p);
    }
    *s = sumf;
}

void dot_q4_K_q8_K_zmm(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    if (s == nullptr) [[unlikely]] return;
    if (n <= 0 || vx == nullptr || vy == nullptr) [[unlikely]] {
        *s = 0.0f;
        return;
    }
    assert(n % QK_K == 0);

    const block_q4_K* STRATA_RESTRICT x = (const block_q4_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const __m512i m4 = _mm512_set1_epi8(0x0F);
    __m512i shufs[4];
    load_zmm4_aligned(kScaleShuffleK4Zmm, shufs);
    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char* px = (const char*) &x[i + 2];
            const char* py = (const char*) &y[i + 2];
            _mm_prefetch(px,       _MM_HINT_T0);
            _mm_prefetch(px + 64,  _MM_HINT_T0);
            _mm_prefetch(px + 128, _MM_HINT_T0);
            _mm_prefetch(py,       _MM_HINT_T0);
            _mm_prefetch(py + 64,  _MM_HINT_T0);
            _mm_prefetch(py + 128, _MM_HINT_T0);
            _mm_prefetch(py + 192, _MM_HINT_T0);
        }
        const float d = y[i].d * h2f(x[i].d);
        const float dmin = -y[i].d * h2f(x[i].dmin);

        const __m256i mins_and_scales = unpack_k45_scales_mins(x[i].scales);
        const __m128i q8s = load_q8k_bsums_hadd(y[i].bsums);
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        __m512i q8v[4];
        load_q8k_qs_zmm4(y[i].qs, q8v);
        const __m512i scales512 = _mm512_broadcast_i32x4(_mm256_castsi256_si128(mins_and_scales));
        const __m256i sumi = q4k_zmm_block_sum(x[i].qs, q8v, scales512, shufs, m4);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    *s = hsum_float_8(acc) + hsum_float_4(acc_m);
}

void dot_q5_K_q8_K_zmm(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    if (s == nullptr) [[unlikely]] return;
    if (n <= 0 || vx == nullptr || vy == nullptr) [[unlikely]] {
        *s = 0.0f;
        return;
    }
    assert(n % QK_K == 0);

    const block_q5_K* STRATA_RESTRICT x = (const block_q5_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i m16 = _mm512_set1_epi8(16);
    __m512i shufs[4], hms[4];
    load_zmm4_aligned(kScaleShuffleK4Zmm, shufs);
    load_zmm4_aligned(kQ5kHbitMaskZmm, hms);

    __m256 acc = _mm256_setzero_ps();
    float summs = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char* px = (const char*) &x[i + 2];
            const char* py = (const char*) &y[i + 2];
            _mm_prefetch(px,       _MM_HINT_T0);
            _mm_prefetch(px + 64,  _MM_HINT_T0);
            _mm_prefetch(px + 128, _MM_HINT_T0);
            _mm_prefetch(py,       _MM_HINT_T0);
            _mm_prefetch(py + 64,  _MM_HINT_T0);
            _mm_prefetch(py + 128, _MM_HINT_T0);
            _mm_prefetch(py + 192, _MM_HINT_T0);
        }
        const float d = y[i].d * h2f(x[i].d);
        const float dmin = -y[i].d * h2f(x[i].dmin);

        const __m256i mins_and_scales = unpack_k45_scales_mins(x[i].scales);
        const __m128i q8s = load_q8k_bsums_hadd(y[i].bsums);
        summs = q5k_accum_min(summs, dmin, _mm256_extracti128_si256(mins_and_scales, 1), q8s);

        __m512i q8v[4];
        load_q8k_qs_zmm4(y[i].qs, q8v);
        const __m512i scales512 = _mm512_broadcast_i32x4(_mm256_castsi256_si128(mins_and_scales));
        const __m256i sumi = q5k_zmm_block_sum(x[i].qs, x[i].qh, q8v, scales512, shufs, hms, m4, m16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    *s = hsum_float_8(acc) + summs;
}

void dot_q6_K_q8_K_zmm(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    if (s == nullptr) [[unlikely]] return;
    if (n <= 0 || vx == nullptr || vy == nullptr) [[unlikely]] {
        *s = 0.0f;
        return;
    }
    assert(n % QK_K == 0);

    const block_q6_K* STRATA_RESTRICT x = (const block_q6_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const __m512i m15 = _mm512_set1_epi8(15);
    const __m512i m48 = _mm512_set1_epi8(0x30);
    __m512i sperm[4];
    load_zmm4_aligned((const uint8_t*) kQ6kScalePermW, sperm);

    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char* px = (const char*) &x[i + 2];
            const char* py = (const char*) &y[i + 2];
            _mm_prefetch(px,       _MM_HINT_T0);
            _mm_prefetch(px + 64,  _MM_HINT_T0);
            _mm_prefetch(px + 128, _MM_HINT_T0);
            _mm_prefetch(px + 192, _MM_HINT_T0);
            _mm_prefetch(py,       _MM_HINT_T0);
            _mm_prefetch(py + 64,  _MM_HINT_T0);
            _mm_prefetch(py + 128, _MM_HINT_T0);
            _mm_prefetch(py + 192, _MM_HINT_T0);
        }
        const float d = y[i].d * h2f(x[i].d);
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums);
        __m512i q8v[4];
        load_q8k_qs_zmm4(y[i].qs, q8v);
        const __m256i sumi = q6k_zmm_block_sum(x[i], q8sums, q8v, m15, m48, sperm);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    *s = hsum_float_8(acc);
}

void dot_iq4_xs_q8_K_zmm(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    if (s == nullptr) [[unlikely]] return;
    if (n <= 0 || vx == nullptr || vy == nullptr) [[unlikely]] {
        *s = 0.0f;
        return;
    }
    assert(n % QK_K == 0);

    const block_iq4_xs* STRATA_RESTRICT x = (const block_iq4_xs*) vx;
    const block_q8_K*   STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    alignas(16) static constexpr uint8_t kAbsIq4nl[16] = {127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113};
    const __m512i abs_values512 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kAbsIq4nl));
    const __m512i m4b = _mm512_set1_epi8(0x0F);
    const __m512i bit3 = _mm512_set1_epi8(0x08);
    const __m512i perm_q = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i zero = _mm512_setzero_si512();

    __m256 accum = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        if (ibl + 2 < nb) {
            const char* px = (const char*) &x[ibl + 2];
            const char* py = (const char*) &y[ibl + 2];
            _mm_prefetch(px,       _MM_HINT_T0);
            _mm_prefetch(px + 64,  _MM_HINT_T0);
            _mm_prefetch(px + 128, _MM_HINT_T0);
            _mm_prefetch(py,       _MM_HINT_T0);
            _mm_prefetch(py + 64,  _MM_HINT_T0);
            _mm_prefetch(py + 128, _MM_HINT_T0);
            _mm_prefetch(py + 192, _MM_HINT_T0);
        }
        __m512i q8v[4];
        load_q8k_qs_zmm4(y[ibl].qs, q8v);
        const __m256i sum12 = iq4xs_zmm_block_sum(x[ibl], q8v, abs_values512, m4b, bit3, perm_q, zero);
        accum = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x[ibl].d) * y[ibl].d), _mm256_cvtepi32_ps(sum12), accum);
    }

    *s = hsum_float_8(accum);
}

void dot_iq3_xxs_q8_K_zmm(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    if (s == nullptr) [[unlikely]] return;
    if (n <= 0 || vx == nullptr || vy == nullptr) [[unlikely]] {
        *s = 0.0f;
        return;
    }
    assert(n % QK_K == 0);

    const block_iq3_xxs* STRATA_RESTRICT x = (const block_iq3_xxs*) vx;
    const block_q8_K*    STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char* px = (const char*) &x[i + 2];
            const char* py = (const char*) &y[i + 2];
            _mm_prefetch(px,       _MM_HINT_T0);
            _mm_prefetch(px + 64,  _MM_HINT_T0);
            _mm_prefetch(py,       _MM_HINT_T0);
            _mm_prefetch(py + 64,  _MM_HINT_T0);
            _mm_prefetch(py + 128, _MM_HINT_T0);
            _mm_prefetch(py + 192, _MM_HINT_T0);
        }
        const float d = h2f(x[i].d) * y[i].d;
        __m512i q8v[4];
        load_q8k_qs_zmm4(y[i].qs, q8v);
        const __m256i sum12 = iq3xxs_zmm_block_sum(x[i], q8v, zero);
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum12), accumf);
    }

    *s = 0.25f * hsum_float_8(accumf);
}

void dot_iq3_s_q8_K_zmm(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    if (s == nullptr) [[unlikely]] return;
    if (n <= 0 || vx == nullptr || vy == nullptr) [[unlikely]] {
        *s = 0.0f;
        return;
    }
    assert(n % QK_K == 0);

    const block_iq3_s* STRATA_RESTRICT x = (const block_iq3_s*) vx;
    const block_q8_K*  STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char* px = (const char*) &x[i + 2];
            const char* py = (const char*) &y[i + 2];
            _mm_prefetch(px,       _MM_HINT_T0);
            _mm_prefetch(px + 64,  _MM_HINT_T0);
            _mm_prefetch(py,       _MM_HINT_T0);
            _mm_prefetch(py + 64,  _MM_HINT_T0);
            _mm_prefetch(py + 128, _MM_HINT_T0);
            _mm_prefetch(py + 192, _MM_HINT_T0);
        }
        const float d = h2f(x[i].d) * y[i].d;
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        const uint8_t* STRATA_RESTRICT qh = x[i].qh;
        const uint8_t* STRATA_RESTRICT signs = x[i].signs;
        const int8_t*  STRATA_RESTRICT q8 = y[i].qs;
        __m512i sumi0 = zero;
        __m512i sumi1 = zero;

        for (int j = 0; j < 4; ++j) {
            const int ib32 = 2 * j;
            const __m512i q8_512 = _mm512_loadu_si512((const __m512i*) (q8 + 64 * j));
            const uint8_t* ps = qs + 16 * j;
            const uint32_t h0 = qh[ib32 + 0];
            const uint32_t h1 = qh[ib32 + 1];
            const __m256i q2_lo = _mm256_set_epi32(
                (int) iq3s_grid[ps[ 7] | ((h0 << 1) & 256u)], (int) iq3s_grid[ps[ 6] | ((h0 << 2) & 256u)],
                (int) iq3s_grid[ps[ 5] | ((h0 << 3) & 256u)], (int) iq3s_grid[ps[ 4] | ((h0 << 4) & 256u)],
                (int) iq3s_grid[ps[ 3] | ((h0 << 5) & 256u)], (int) iq3s_grid[ps[ 2] | ((h0 << 6) & 256u)],
                (int) iq3s_grid[ps[ 1] | ((h0 << 7) & 256u)], (int) iq3s_grid[ps[ 0] | ((h0 << 8) & 256u)]);
            const __m256i q2_hi = _mm256_set_epi32(
                (int) iq3s_grid[ps[15] | ((h1 << 1) & 256u)], (int) iq3s_grid[ps[14] | ((h1 << 2) & 256u)],
                (int) iq3s_grid[ps[13] | ((h1 << 3) & 256u)], (int) iq3s_grid[ps[12] | ((h1 << 4) & 256u)],
                (int) iq3s_grid[ps[11] | ((h1 << 5) & 256u)], (int) iq3s_grid[ps[10] | ((h1 << 6) & 256u)],
                (int) iq3s_grid[ps[ 9] | ((h1 << 7) & 256u)], (int) iq3s_grid[ps[ 8] | ((h1 << 8) & 256u)]);
            const __m512i q2_512 = zmm_concat_i256(q2_lo, q2_hi);
            uint64_t s64;
            std::memcpy(&s64, signs + 8 * j, 8);
            const __m512i q8s_512 = _mm512_mask_sub_epi8(q8_512, _cvtu64_mask64(s64), zero, q8_512);
            const __m512i p16 = _mm512_maddubs_epi16(q2_512, q8s_512);
            const __m512i sc16 = zmm_set_epi16_halves((int16_t) (2 * (x[i].scales[j] & 0xf) + 1),
                                                      (int16_t) (2 * (x[i].scales[j] >>  4) + 1));
            if (j & 1) sumi1 = _mm512_dpwssd_epi32(sumi1, p16, sc16);
            else       sumi0 = _mm512_dpwssd_epi32(sumi0, p16, sc16);
        }

        const __m256i sum12 = zmm_fold_add_epi32(sumi0, sumi1);
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum12), accumf);
    }

    *s = hsum_float_8(accumf);
}

// ---- 4-row shared-activation VPDPBUSD/VPDPWSSD (`dot_*_x4`) kernels (MIT, bit-exact to Arith::Avx2 1-row dots) ----

void dot_q4_0_q8_0_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    if (out == nullptr) [[unlikely]] return;
    if (n <= 0 || w_base == nullptr || vy == nullptr) [[unlikely]] {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_q4_0* rows[4] = {
        (const block_q4_0*) (wb + 0 * row_bytes),
        (const block_q4_0*) (wb + 1 * row_bytes),
        (const block_q4_0*) (wb + 2 * row_bytes),
        (const block_q4_0*) (wb + 3 * row_bytes),
    };
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4_512 = _mm512_set1_epi8(0x0F);
    const __m512i bias8_512 = _mm512_set1_epi8(8);
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m256i bias8_256 = _mm256_set1_epi8(8);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 4 < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch((const char*) &rows[r][ib + 4], _MM_HINT_T0);
        }
        const float dy0 = h2f(y[ib + 0].d);
        const float dy1 = h2f(y[ib + 1].d);
        const __m512i qy = zmm_concat_i256(_mm256_loadu_si256((const __m256i*) y[ib + 0].qs),
                                           _mm256_loadu_si256((const __m256i*) y[ib + 1].qs));
        const __m512i ybias = _mm512_dpbusd_epi32(zero512, bias8_512, qy);
        const __m512i perm_q = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);

        for (int r = 0; r < 4; ++r) {
            const __m256i raw01 = MM256_SET_M128I(_mm_loadu_si128((const __m128i*) rows[r][ib + 1].qs),
                                                  _mm_loadu_si128((const __m128i*) rows[r][ib + 0].qs));
            const __m256i hi01 = _mm256_srli_epi16(raw01, 4);
            const __m512i u = _mm512_and_si512(
                _mm512_permutex2var_epi64(_mm512_castsi256_si512(raw01), perm_q, _mm512_castsi256_si512(hi01)), m4_512);
            const __m512i prod = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u, qy), ybias);
            const __m512 prodf = _mm512_cvtepi32_ps(prod);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(rows[r][ib + 0].d) * dy0),
                                     _mm512_castps512_ps256(prodf), acc[r]);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(rows[r][ib + 1].d) * dy1),
                                     _mm512_extractf32x8_ps(prodf, 1), acc[r]);
        }
    }
    for (; ib < nb; ++ib) {
        const float dy = h2f(y[ib].d);
        const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs);
        const __m256i ybias = _mm256_dpbusd_epi32(zero256, bias8_256, qy);
        for (int r = 0; r < 4; ++r) {
            const __m128i raw = _mm_loadu_si128((const __m128i*) rows[r][ib].qs);
            const __m256i u = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4_256);
            const __m256i prod = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero256, u, qy), ybias);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(rows[r][ib].d) * dy), _mm256_cvtepi32_ps(prod), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

void dot_q8_0_q8_0_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    if (out == nullptr) [[unlikely]] return;
    if (n <= 0 || w_base == nullptr || vy == nullptr) [[unlikely]] {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_q8_0* rows[4] = {
        (const block_q8_0*) (wb + 0 * row_bytes),
        (const block_q8_0*) (wb + 1 * row_bytes),
        (const block_q8_0*) (wb + 2 * row_bytes),
        (const block_q8_0*) (wb + 3 * row_bytes),
    };
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m512i zero512 = _mm512_setzero_si512();
    const __m256i zero256 = _mm256_setzero_si256();
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 4 < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch((const char*) &rows[r][ib + 4], _MM_HINT_T0);
        }
        const float dy0 = h2f(y[ib + 0].d);
        const float dy1 = h2f(y[ib + 1].d);
        const __m512i qy = zmm_concat_i256(_mm256_loadu_si256((const __m256i*) y[ib + 0].qs),
                                           _mm256_loadu_si256((const __m256i*) y[ib + 1].qs));

        for (int r = 0; r < 4; ++r) {
            const __m512i qx = zmm_concat_i256(_mm256_loadu_si256((const __m256i*) rows[r][ib + 0].qs),
                                               _mm256_loadu_si256((const __m256i*) rows[r][ib + 1].qs));
            const __m512i p32 = vnni_dot_i8_512(zero512, qx, qy);
            const __m512 pf = _mm512_cvtepi32_ps(p32);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(rows[r][ib + 0].d) * dy0),
                                     _mm512_castps512_ps256(pf), acc[r]);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(rows[r][ib + 1].d) * dy1),
                                     _mm512_extractf32x8_ps(pf, 1), acc[r]);
        }
    }
    for (; ib < nb; ++ib) {
        const float dy = h2f(y[ib].d);
        const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs);
        for (int r = 0; r < 4; ++r) {
            const __m256i qx = _mm256_loadu_si256((const __m256i*) rows[r][ib].qs);
            const __m256 q = _mm256_cvtepi32_ps(vnni_dot_i8_256(zero256, qx, qy));
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(rows[r][ib].d) * dy), q, acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

void dot_mxfp4_q8_0_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    if (out == nullptr) [[unlikely]] return;
    if (n <= 0 || w_base == nullptr || vy == nullptr) [[unlikely]] {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    assert(n % QK_MXFP4 == 0);
    const int nb = n / QK_MXFP4;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_mxfp4* rows[4] = {
        (const block_mxfp4*) (wb + 0 * row_bytes),
        (const block_mxfp4*) (wb + 1 * row_bytes),
        (const block_mxfp4*) (wb + 2 * row_bytes),
        (const block_mxfp4*) (wb + 3 * row_bytes),
    };
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    alignas(16) static constexpr uint8_t kFp4Plus12[16] = {
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10,  9,  8,  6,  4,  0,
    };
    const __m512i lut512 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kFp4Plus12));
    const __m512i m4b = _mm512_set1_epi8(0x0F);
    const __m512i c12 = _mm512_set1_epi8(12);
    const __m512i perm_q = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i zero512 = _mm512_setzero_si512();

    __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 4 < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch((const char*) &rows[r][ib + 4], _MM_HINT_T0);
            _mm_prefetch((const char*) &y[ib + 4], _MM_HINT_T0);
        }
        const float dy0 = h2f(y[ib + 0].d);
        const float dy1 = h2f(y[ib + 1].d);
        const __m512i q8_512 = zmm_concat_i256(_mm256_loadu_si256((const __m256i*) y[ib + 0].qs),
                                               _mm256_loadu_si256((const __m256i*) y[ib + 1].qs));
        const __m512i bias512 = _mm512_dpbusd_epi32(zero512, c12, q8_512);

        for (int r = 0; r < 4; ++r) {
            const __m256i raw01 = MM256_SET_M128I(_mm_loadu_si128((const __m128i*) rows[r][ib + 1].qs),
                                                  _mm_loadu_si128((const __m128i*) rows[r][ib + 0].qs));
            const __m256i hi01 = _mm256_srli_epi16(raw01, 4);
            const __m512i nib512 = _mm512_and_si512(
                _mm512_permutex2var_epi64(_mm512_castsi256_si512(raw01), perm_q, _mm512_castsi256_si512(hi01)), m4b);
            const __m512i u512 = _mm512_shuffle_epi8(lut512, nib512);
            const __m512i p512 = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u512, q8_512), bias512);
            const float s0 = dy0 * e8m0_to_fp32_half(rows[r][ib + 0].e);
            const float s1 = dy1 * e8m0_to_fp32_half(rows[r][ib + 1].e);
            const __m512 sc512 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), 0xFF00, _mm_set_ss(s1));
            acc[r] = _mm512_fmadd_ps(sc512, _mm512_cvtepi32_ps(p512), acc[r]);
        }
    }
    const __m256i z256 = _mm256_setzero_si256();
    const __m256i q8_tail = (ib < nb) ? _mm256_loadu_si256((const __m256i*) y[ib].qs) : z256;
    const __m256i bias_tail = (ib < nb) ? _mm256_dpbusd_epi32(z256, _mm512_castsi512_si256(c12), q8_tail) : z256;
    const float dy_tail = (ib < nb) ? h2f(y[ib].d) : 0.0f;
    for (int r = 0; r < 4; ++r) {
        float sumf = hsum_float_8(_mm256_add_ps(_mm512_castps512_ps256(acc[r]), _mm512_extractf32x8_ps(acc[r], 1)));
        if (ib < nb) {
            const float d = dy_tail * e8m0_to_fp32_half(rows[r][ib].e);
            const __m128i raw = _mm_loadu_si128((const __m128i*) rows[r][ib].qs);
            const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), _mm512_castsi512_si256(m4b));
            const __m256i u = _mm256_shuffle_epi8(_mm512_castsi512_si256(lut512), nib);
            const __m256i p = _mm256_sub_epi32(_mm256_dpbusd_epi32(z256, u, q8_tail), bias_tail);
            sumf += d * (float) hsum_epi32_8(p);
        }
        out[r] = sumf;
    }
}

void dot_q4_K_q8_K_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    if (out == nullptr) [[unlikely]] return;
    if (n <= 0 || w_base == nullptr || vy == nullptr) [[unlikely]] {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_q4_K* rows[4] = {
        (const block_q4_K*) (wb + 0 * row_bytes),
        (const block_q4_K*) (wb + 1 * row_bytes),
        (const block_q4_K*) (wb + 2 * row_bytes),
        (const block_q4_K*) (wb + 3 * row_bytes),
    };
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const __m512i m4 = _mm512_set1_epi8(0x0F);
    __m512i shufs[4];
    load_zmm4_aligned(kScaleShuffleK4Zmm, shufs);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m128 acc_m[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            for (int r = 0; r < 4; ++r) {
                const char* pr = (const char*) &rows[r][i + 2];
                _mm_prefetch(pr,       _MM_HINT_T0);
                _mm_prefetch(pr + 64,  _MM_HINT_T0);
                _mm_prefetch(pr + 128, _MM_HINT_T0);
            }
            const char* py = (const char*) &y[i + 2];
            _mm_prefetch(py,       _MM_HINT_T0);
            _mm_prefetch(py + 64,  _MM_HINT_T0);
            _mm_prefetch(py + 128, _MM_HINT_T0);
            _mm_prefetch(py + 192, _MM_HINT_T0);
        }
        const float yd = y[i].d;
        const __m128i q8s = load_q8k_bsums_hadd(y[i].bsums);
        __m512i q8v[4];
        load_q8k_qs_zmm4(y[i].qs, q8v);

        for (int r = 0; r < 4; ++r) {
            const block_q4_K& bx = rows[r][i];
            const float d = yd * h2f(bx.d);
            const float dmin = -yd * h2f(bx.dmin);
            const __m256i mins_and_scales = unpack_k45_scales_mins(bx.scales);
            const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
            acc_m[r] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[r]);

            const __m512i scales512 = _mm512_broadcast_i32x4(_mm256_castsi256_si128(mins_and_scales));
            const __m256i sumi = q4k_zmm_block_sum(bx.qs, q8v, scales512, shufs, m4);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]) + hsum_float_4(acc_m[r]);
}

void dot_q5_K_q8_K_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    if (out == nullptr) [[unlikely]] return;
    if (n <= 0 || w_base == nullptr || vy == nullptr) [[unlikely]] {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_q5_K* rows[4] = {
        (const block_q5_K*) (wb + 0 * row_bytes),
        (const block_q5_K*) (wb + 1 * row_bytes),
        (const block_q5_K*) (wb + 2 * row_bytes),
        (const block_q5_K*) (wb + 3 * row_bytes),
    };
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i m16 = _mm512_set1_epi8(16);
    __m512i shufs[4], hms[4];
    load_zmm4_aligned(kScaleShuffleK4Zmm, shufs);
    load_zmm4_aligned(kQ5kHbitMaskZmm, hms);

    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    float summs[4] = {0.f, 0.f, 0.f, 0.f};

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            for (int r = 0; r < 4; ++r) {
                const char* pr = (const char*) &rows[r][i + 2];
                _mm_prefetch(pr,       _MM_HINT_T0);
                _mm_prefetch(pr + 64,  _MM_HINT_T0);
                _mm_prefetch(pr + 128, _MM_HINT_T0);
            }
            const char* py = (const char*) &y[i + 2];
            _mm_prefetch(py,       _MM_HINT_T0);
            _mm_prefetch(py + 64,  _MM_HINT_T0);
            _mm_prefetch(py + 128, _MM_HINT_T0);
            _mm_prefetch(py + 192, _MM_HINT_T0);
        }
        const float yd = y[i].d;
        const __m128i q8s = load_q8k_bsums_hadd(y[i].bsums);
        __m512i q8v[4];
        load_q8k_qs_zmm4(y[i].qs, q8v);

        for (int r = 0; r < 4; ++r) {
            const block_q5_K& bx = rows[r][i];
            const float d = yd * h2f(bx.d);
            const float dmin = -yd * h2f(bx.dmin);
            const __m256i mins_and_scales = unpack_k45_scales_mins(bx.scales);
            summs[r] = q5k_accum_min(summs[r], dmin, _mm256_extracti128_si256(mins_and_scales, 1), q8s);

            const __m512i scales512 = _mm512_broadcast_i32x4(_mm256_castsi256_si128(mins_and_scales));
            const __m256i sumi = q5k_zmm_block_sum(bx.qs, bx.qh, q8v, scales512, shufs, hms, m4, m16);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]) + summs[r];
}

void dot_q6_K_q8_K_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    if (out == nullptr) [[unlikely]] return;
    if (n <= 0 || w_base == nullptr || vy == nullptr) [[unlikely]] {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_q6_K* rows[4] = {
        (const block_q6_K*) (wb + 0 * row_bytes),
        (const block_q6_K*) (wb + 1 * row_bytes),
        (const block_q6_K*) (wb + 2 * row_bytes),
        (const block_q6_K*) (wb + 3 * row_bytes),
    };
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const __m512i m15 = _mm512_set1_epi8(15);
    const __m512i m48 = _mm512_set1_epi8(0x30);
    __m512i sperm[4];
    load_zmm4_aligned((const uint8_t*) kQ6kScalePermW, sperm);

    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            for (int r = 0; r < 4; ++r) {
                const char* pr = (const char*) &rows[r][i + 2];
                _mm_prefetch(pr,       _MM_HINT_T0);
                _mm_prefetch(pr + 64,  _MM_HINT_T0);
                _mm_prefetch(pr + 128, _MM_HINT_T0);
                _mm_prefetch(pr + 192, _MM_HINT_T0);
            }
            const char* py = (const char*) &y[i + 2];
            _mm_prefetch(py,       _MM_HINT_T0);
            _mm_prefetch(py + 64,  _MM_HINT_T0);
            _mm_prefetch(py + 128, _MM_HINT_T0);
            _mm_prefetch(py + 192, _MM_HINT_T0);
        }
        const float yd = y[i].d;
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums);
        __m512i q8v[4];
        load_q8k_qs_zmm4(y[i].qs, q8v);

        for (int r = 0; r < 4; ++r) {
            const float d = yd * h2f(rows[r][i].d);
            const __m256i sumi = q6k_zmm_block_sum(rows[r][i], q8sums, q8v, m15, m48, sperm);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

void dot_iq4_xs_q8_K_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    if (out == nullptr) [[unlikely]] return;
    if (n <= 0 || w_base == nullptr || vy == nullptr) [[unlikely]] {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_iq4_xs* rows[4] = {
        (const block_iq4_xs*) (wb + 0 * row_bytes),
        (const block_iq4_xs*) (wb + 1 * row_bytes),
        (const block_iq4_xs*) (wb + 2 * row_bytes),
        (const block_iq4_xs*) (wb + 3 * row_bytes),
    };
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    alignas(16) static constexpr uint8_t kAbsIq4nl[16] = {127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113};
    const __m512i abs_values512 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kAbsIq4nl));
    const __m512i m4b = _mm512_set1_epi8(0x0F);
    const __m512i bit3 = _mm512_set1_epi8(0x08);
    const __m512i perm_q = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i zero = _mm512_setzero_si512();

    __m256 accum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int ibl = 0; ibl < nb; ++ibl) {
        if (ibl + 2 < nb) {
            for (int r = 0; r < 4; ++r) {
                const char* pr = (const char*) &rows[r][ibl + 2];
                _mm_prefetch(pr,       _MM_HINT_T0);
                _mm_prefetch(pr + 64,  _MM_HINT_T0);
                _mm_prefetch(pr + 128, _MM_HINT_T0);
            }
            const char* py = (const char*) &y[ibl + 2];
            _mm_prefetch(py,       _MM_HINT_T0);
            _mm_prefetch(py + 64,  _MM_HINT_T0);
            _mm_prefetch(py + 128, _MM_HINT_T0);
            _mm_prefetch(py + 192, _MM_HINT_T0);
        }
        const float yd = y[ibl].d;
        __m512i q8v[4];
        load_q8k_qs_zmm4(y[ibl].qs, q8v);
        for (int r = 0; r < 4; ++r) {
            const __m256i sum12 = iq4xs_zmm_block_sum(rows[r][ibl], q8v, abs_values512, m4b, bit3, perm_q, zero);
            accum[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(rows[r][ibl].d) * yd), _mm256_cvtepi32_ps(sum12), accum[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(accum[r]);
}

void dot_iq3_xxs_q8_K_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    if (out == nullptr) [[unlikely]] return;
    if (n <= 0 || w_base == nullptr || vy == nullptr) [[unlikely]] {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_iq3_xxs* rows[4] = {
        (const block_iq3_xxs*) (wb + 0 * row_bytes),
        (const block_iq3_xxs*) (wb + 1 * row_bytes),
        (const block_iq3_xxs*) (wb + 2 * row_bytes),
        (const block_iq3_xxs*) (wb + 3 * row_bytes),
    };
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const __m512i zero = _mm512_setzero_si512();

    __m256 accumf[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            for (int r = 0; r < 4; ++r) {
                _mm_prefetch((const char*) &rows[r][i + 2], _MM_HINT_T0);
                _mm_prefetch((const char*) &rows[r][i + 2] + 64, _MM_HINT_T0);
            }
        }
        const float yd = y[i].d;
        __m512i q8v[4];
        load_q8k_qs_zmm4(y[i].qs, q8v);

        for (int r = 0; r < 4; ++r) {
            const __m256i sum12 = iq3xxs_zmm_block_sum(rows[r][i], q8v, zero);
            accumf[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(rows[r][i].d) * yd), _mm256_cvtepi32_ps(sum12), accumf[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = 0.25f * hsum_float_8(accumf[r]);
}

}  // namespace avx512

#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic pop
#endif

namespace {
#define ENTRY(T, ACT, NAME)     {avx512::dot_##NAME,       Type::T, Type::ACT, Arith::Avx2, Isa::Avx512, "avx512_" #NAME}
#define ENTRY_ZMM(T, ACT, NAME) {avx512::dot_##NAME##_zmm, Type::T, Type::ACT, Arith::Avx2, Isa::Avx512, "avx512_" #NAME}
#define ENTRY_X4(T, ACT, NAME)  {avx512::dot_##NAME##_x4,  Type::T, Type::ACT, Arith::Avx2, Isa::Avx512, "avx512_" #NAME "_x4"}
const DotKernel kTable[] = {
    ENTRY(Q4_0, Q8_0, q4_0_q8_0), ENTRY(Q4_1, Q8_1, q4_1_q8_1), ENTRY(Q5_0, Q8_0, q5_0_q8_0), ENTRY(Q5_1, Q8_1, q5_1_q8_1),
    ENTRY_ZMM(Q8_0, Q8_0, q8_0_q8_0), ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0), ENTRY_ZMM(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY(NVFP4, Q8_0, nvfp4_q8_0),
    ENTRY_ZMM(Q4_K, Q8_K, q4_K_q8_K), ENTRY_ZMM(Q5_K, Q8_K, q5_K_q8_K), ENTRY_ZMM(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY_ZMM(IQ4_XS, Q8_K, iq4_xs_q8_K), ENTRY_ZMM(IQ3_XXS, Q8_K, iq3_xxs_q8_K), ENTRY_ZMM(IQ3_S, Q8_K, iq3_s_q8_K),
};
const DotX4Kernel kX4Table[] = {
    ENTRY_X4(Q4_0, Q8_0, q4_0_q8_0),
    ENTRY_X4(Q8_0, Q8_0, q8_0_q8_0),
    ENTRY_X4(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY_X4(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_X4(Q5_K, Q8_K, q5_K_q8_K),
    ENTRY_X4(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY_X4(IQ4_XS, Q8_K, iq4_xs_q8_K),
    ENTRY_X4(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
};
#undef ENTRY_X4
#undef ENTRY_ZMM
#undef ENTRY
}  // namespace

DotTable avx512_dot_table() noexcept { return {kTable, (int) (sizeof kTable / sizeof kTable[0])}; }
DotX4Table avx512_dot_x4_table() noexcept { return {kX4Table, (int) (sizeof kX4Table / sizeof kX4Table[0])}; }

}  // namespace strata::quant

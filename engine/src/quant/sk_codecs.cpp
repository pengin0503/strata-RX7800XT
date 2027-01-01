// src/quant/sk_codecs.cpp - Native .strata v1.0 S_K codecs & AVX-512 VNNI / AVX2 / Scalar dot products
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(STRATA_SK_TIER_NS)
#define STRATA_SK_NS_OPEN namespace strata::quant::sk::STRATA_SK_TIER_NS {
#define STRATA_SK_NS_CLOSE }
#else
#define STRATA_SK_NS_OPEN namespace strata::quant::sk {
#define STRATA_SK_NS_CLOSE }
#endif

// Runtime-tiered x86 build (STRATA_SK_X86_TIERS): compiled 3x (base / avx2 / avx512) with -ffp-contract=off so S_K ops are BIT-identical across tiers.
#if defined(STRATA_SK_TIER_BASE)
// plain C++ (no SIMD include)
#elif defined(STRATA_SK_TIER_AVX512)
#include <immintrin.h>
#define STRATA_SK_AVX512_VNNI 1
#elif defined(STRATA_SK_TIER_AVX2)
#include <immintrin.h>
#define STRATA_SK_AVX2 1
#elif defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
#define STRATA_SK_AVX512_VNNI 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define STRATA_SK_AVX2 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#endif
#define STRATA_SK_NEON_DOTPROD 1
#endif

STRATA_SK_NS_OPEN
namespace {

inline void prefetch_sb(const void* p, size_t sb_b) noexcept {
#if defined(STRATA_SK_AVX512_VNNI) || defined(STRATA_SK_AVX2)
    const char* pc = static_cast<const char*>(p);
    _mm_prefetch(pc, _MM_HINT_T0);
    if (sb_b > 64)  _mm_prefetch(pc + 64,  _MM_HINT_T0);
    if (sb_b > 128) _mm_prefetch(pc + 128, _MM_HINT_T0);
    if (sb_b > 192) _mm_prefetch(pc + 192, _MM_HINT_T0);
    if (sb_b > 256) _mm_prefetch(pc + 256, _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    const char* pc = static_cast<const char*>(p);
    __builtin_prefetch(pc, 0, 3);
    if (sb_b > 64)  __builtin_prefetch(pc + 64,  0, 3);
    if (sb_b > 128) __builtin_prefetch(pc + 128, 0, 3);
    if (sb_b > 192) __builtin_prefetch(pc + 192, 0, 3);
    if (sb_b > 256) __builtin_prefetch(pc + 256, 0, 3);
#else
    (void) p;
    (void) sb_b;
#endif
}

inline void zero_q8_1_block(BlockQ8_1_G64& blk) noexcept {
    std::memset(blk.qs, 0, SUB_G);
    blk.d = 0.0f;
    blk.s = 0.0f;
}

inline bool mul_overflow_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0 && b > (std::numeric_limits<size_t>::max() / a)) [[unlikely]] return true;
    out = a * b;
    return false;
}

// Fixed-width wire groups have no partial final record; returning after
// silently processing a prefix publishes wrong logits for malformed shapes.
constexpr bool whole_groups(size_t n,size_t width) noexcept { return n!=0 && n%width==0; }

inline float safe_inv_scale(float d) noexcept {
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    return std::isfinite(inv) ? inv : 0.0f;
}

inline float fp16_to_fp32(uint16_t h) noexcept {
#if !defined(STRATA_SK_TIER_BASE) && (defined(STRATA_SK_AVX512_VNNI) || defined(STRATA_SK_AVX2)) && \
    (defined(__F16C__) || defined(_MSC_VER))
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t e = 127 - 14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

// Exact match to S125_CODEBOOK in tools/squant/codecs.py
alignas(64) constexpr int8_t kS125Codebook[32][4] = {
    {-1, -1, -1, -1}, {-1, -1, -1,  1}, {-1, -1,  1, -1}, {-1, -1,  1,  1},
    {-1,  1, -1, -1}, {-1,  1, -1,  1}, {-1,  1,  1, -1}, {-1,  1,  1,  1},
    { 1, -1, -1, -1}, { 1, -1, -1,  1}, { 1, -1,  1, -1}, { 1, -1,  1,  1},
    { 1,  1, -1, -1}, { 1,  1, -1,  1}, { 1,  1,  1, -1}, { 1,  1,  1,  1},
    { 2,  0,  0,  0}, {-2,  0,  0,  0}, { 0,  2,  0,  0}, { 0, -2,  0,  0},
    { 0,  0,  2,  0}, { 0,  0, -2,  0}, { 0,  0,  0,  2}, { 0,  0,  0, -2},
    { 0,  0,  0,  0}, { 2,  2,  0,  0}, {-2, -2,  0,  0}, { 0,  0,  2,  2},
    { 0,  0, -2, -2}, { 2, -2,  0,  0}, { 0,  0,  2, -2}, { 2,  0,  2,  0},
};

struct Trit5Table {
    int8_t v[256][5]{};
    constexpr Trit5Table() {
        for (int b = 0; b < 243; ++b) {
            int x = b;
            for (int j = 0; j < 5; ++j) {
                v[b][j] = static_cast<int8_t>((x % 3) - 1);
                x /= 3;
            }
        }
    }
};
constexpr Trit5Table kT5{};

#if defined(STRATA_SK_NEON_DOTPROD)
static inline bool sk_has_neon_dp() noexcept {
    static const bool v = []() {
#if defined(__linux__)
        return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(__ARM_FEATURE_DOTPROD) || defined(__APPLE__)
        return true;
#else
        return false;
#endif
    }();
    return v;
}
#if !defined(__ARM_FEATURE_DOTPROD) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("+dotprod")))
#endif
static inline int32_t dot_u8_i8_64_neon_dp(const uint8_t* w, const int8_t* x) noexcept {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vld1q_u8(w + 0)), vld1q_s8(x + 0));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vld1q_u8(w + 16)), vld1q_s8(x + 16));
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vld1q_u8(w + 32)), vld1q_s8(x + 32));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vld1q_u8(w + 48)), vld1q_s8(x + 48));
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}
#if !defined(__ARM_FEATURE_DOTPROD) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("+dotprod")))
#endif
static inline int32_t dot_i8_i8_64_neon_dp(const int8_t* w, const int8_t* x) noexcept {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    acc0 = vdotq_s32(acc0, vld1q_s8(w + 0), vld1q_s8(x + 0));
    acc1 = vdotq_s32(acc1, vld1q_s8(w + 16), vld1q_s8(x + 16));
    acc0 = vdotq_s32(acc0, vld1q_s8(w + 32), vld1q_s8(x + 32));
    acc1 = vdotq_s32(acc1, vld1q_s8(w + 48), vld1q_s8(x + 48));
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}
#endif

#if defined(STRATA_SK_AVX2)
inline int32_t hsum_epi32_avx2(__m256i s) noexcept {
    __m128i a = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    a = _mm_add_epi32(a, _mm_unpackhi_epi64(a, a));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 1));
    return _mm_cvtsi128_si32(a);
}

inline float hsum_ps_avx2(__m256 v) noexcept {
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
}
#endif

#if !defined(STRATA_SK_AVX512_VNNI)
inline int32_t dot_u8_i8_64(const uint8_t* w, const int8_t* x) noexcept {
#if defined(STRATA_SK_AVX2)
    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32));
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32));
    const __m256i p0 = _mm256_maddubs_epi16(w0, x0);
    const __m256i p1 = _mm256_maddubs_epi16(w1, x1);
    const __m256i ones = _mm256_set1_epi16(1);
    return hsum_epi32_avx2(_mm256_add_epi32(_mm256_madd_epi16(p0, ones), _mm256_madd_epi16(p1, ones)));
#else
#if defined(STRATA_SK_NEON_DOTPROD)
    if (sk_has_neon_dp()) return dot_u8_i8_64_neon_dp(w, x);
#endif
    int32_t s = 0;
    for (int i = 0; i < 64; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    return s;
#endif
}

inline int32_t dot_i8_i8_64(const int8_t* w, const int8_t* x) noexcept {
#if defined(STRATA_SK_AVX2)
    // |w| as u8 against sign(x, w): the product of each pair stays within int16 (|w| <= 128, |x| <= 127), so VPMADDUBSW is exact.
    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32));
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32));
    const __m256i p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x0, w0));
    const __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x1, w1));
    const __m256i ones = _mm256_set1_epi16(1);
    return hsum_epi32_avx2(_mm256_add_epi32(_mm256_madd_epi16(p0, ones), _mm256_madd_epi16(p1, ones)));
#else
#if defined(STRATA_SK_NEON_DOTPROD)
    if (sk_has_neon_dp()) return dot_i8_i8_64_neon_dp(w, x);
#endif
    int32_t s = 0;
    for (int i = 0; i < 64; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    return s;
#endif
}
#endif

#if defined(STRATA_SK_AVX2)
// AVX2 unpackers (the integer results are the same as the scalar loops': exact).
inline void sk_avx2_2bit_16(const uint8_t* p, __m256i& u0, __m256i& u1) noexcept {
    const __m128i v  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i a0 = _mm_and_si128(v, m3);
    const __m128i a1 = _mm_and_si128(_mm_srli_epi16(v, 2), m3);
    const __m128i a2 = _mm_and_si128(_mm_srli_epi16(v, 4), m3);
    const __m128i a3 = _mm_and_si128(_mm_srli_epi16(v, 6), m3);
    const __m128i p01l = _mm_unpacklo_epi8(a0, a1), p01h = _mm_unpackhi_epi8(a0, a1);
    const __m128i p23l = _mm_unpacklo_epi8(a2, a3), p23h = _mm_unpackhi_epi8(a2, a3);
    u0 = _mm256_set_m128i(_mm_unpackhi_epi16(p01l, p23l), _mm_unpacklo_epi16(p01l, p23l));
    u1 = _mm256_set_m128i(_mm_unpackhi_epi16(p01h, p23h), _mm_unpacklo_epi16(p01h, p23h));
}
inline void sk_avx2_nibbles_32(const uint8_t* p, __m256i& u0, __m256i& u1) noexcept {
    const __m256i v   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i lo  = _mm256_and_si256(v, m0f);
    const __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
    const __m256i ul  = _mm256_unpacklo_epi8(lo, hi);
    const __m256i uh  = _mm256_unpackhi_epi8(lo, hi);
    u0 = _mm256_permute2x128_si256(ul, uh, 0x20);
    u1 = _mm256_permute2x128_si256(ul, uh, 0x31);
}
inline void sk_avx2_flag_bytes_8(const uint8_t* p8, int value, __m256i& f0, __m256i& f1) noexcept {
    const __m256i t = _mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8)));
    const __m256i idx0 = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i idx1 = _mm256_setr_epi8(4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7);
    const __m256i sel = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i val = _mm256_set1_epi8(static_cast<char>(value));
    f0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(t, idx0), sel), sel), val);
    f1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(t, idx1), sel), sel), val);
}
#endif

#if defined(STRATA_SK_AVX512_VNNI)
// Register-only 64-byte (one subgroup) AVX-512 unpackers for S2_K..S6_K (zero stack round-trips)
inline int32_t dot_u8_i8_64_zmm(__m512i vw, const int8_t* x) noexcept {
    return _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), vw, _mm512_loadu_si512(x)));
}
inline int32_t dot_i8_i8_64_zmm_prebiased(__m512i vwu, const int8_t* x, __m512i ones) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i vx = _mm512_loadu_si512(x);
    const __m512i acc = _mm512_dpbusd_epi32(zero, vwu, vx);
    const __m512i sumx = _mm512_dpbusd_epi32(zero, ones, vx);
    return _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, _mm512_slli_epi32(sumx, 7)));
}
inline __m512i sk512_2bit_64(const uint8_t* p16) noexcept {
    const __m512i m3 = _mm512_set1_epi32(0x03);
    const __m512i w = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p16)));
    const __m512i q0 = _mm512_and_si512(w, m3);
    const __m512i q1 = _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(w, 2), m3), 8);
    const __m512i q2 = _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(w, 4), m3), 16);
    const __m512i q3 = _mm512_slli_epi32(_mm512_srli_epi32(w, 6), 24);
    const __m512i q012 = _mm512_ternarylogic_epi32(q0, q1, q2, 0xFE);
    return _mm512_or_si512(q012, q3);
}
inline __m512i sk512_nib_64(const uint8_t* p32) noexcept {
    const __m512i w = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p32)));
    const __m512i hi = _mm512_slli_epi16(_mm512_srli_epi16(w, 4), 8);
    // (w & 0x000F) | hi via vpternlogd (truth table: (A & B) | C = 0xEA)
    return _mm512_ternarylogic_epi32(w, _mm512_set1_epi16(0x000F), hi, 0xEA);
}
inline __m512i sk512_unpack_u64(SkCode code, const uint8_t* pl, int c) noexcept {
    if (code == SkCode::S2_K) return sk512_2bit_64(pl + c * 16);
    if (code == SkCode::S3_K) {
        const __m512i lo = sk512_2bit_64(pl + c * 16);
        uint64_t m = 0;
        std::memcpy(&m, pl + 64 + c * 8, 8);
        return _mm512_mask_add_epi8(lo, static_cast<__mmask64>(m), lo, _mm512_set1_epi8(4));
    }
    const __m512i lo = sk512_nib_64(pl + c * 32);
    if (code == SkCode::S4_K) return lo;
    if (code == SkCode::S5_K) {
        uint64_t m = 0;
        std::memcpy(&m, pl + 128 + c * 8, 8);
        return _mm512_mask_add_epi8(lo, static_cast<__mmask64>(m), lo, _mm512_set1_epi8(16));
    }
    return _mm512_or_si512(lo, _mm512_slli_epi16(sk512_2bit_64(pl + 128 + c * 16), 4));
}
inline bool sk512_unsigned_half(SkCode code, float& half) noexcept {
    switch (code) {
        case SkCode::S2_K: half = 1.5f;  return true;
        case SkCode::S3_K: half = 3.5f;  return true;
        case SkCode::S4_K: half = 7.5f;  return true;
        case SkCode::S5_K: half = 15.5f; return true;
        case SkCode::S6_K: half = 31.5f; return true;
        default:           return false;
    }
}
#else
inline void unpack_s2k_sb(const uint8_t* pl, uint8_t q[256]) noexcept {
#if defined(STRATA_SK_AVX2)
    for (int c = 0; c < 4; ++c) {
        __m256i u0, u1;
        sk_avx2_2bit_16(pl + c * 16, u0, u1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64), u0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64 + 32), u1);
    }
#else
    for (int i = 0; i < 64; ++i) {
        const uint8_t b = pl[i];
        q[4 * i + 0] = b & 0x03u;
        q[4 * i + 1] = (b >> 2) & 0x03u;
        q[4 * i + 2] = (b >> 4) & 0x03u;
        q[4 * i + 3] = (b >> 6) & 0x03u;
    }
#endif
}

inline void unpack_s3k_sb(const uint8_t* pl, uint8_t q[256]) noexcept {
#if defined(STRATA_SK_AVX2)
    for (int c = 0; c < 4; ++c) {
        __m256i u0, u1, f0, f1;
        sk_avx2_2bit_16(pl + c * 16, u0, u1);
        sk_avx2_flag_bytes_8(pl + 64 + c * 8, 4, f0, f1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64), _mm256_or_si256(u0, f0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64 + 32), _mm256_or_si256(u1, f1));
    }
#else
    unpack_s2k_sb(pl, q);
    const uint8_t* p_hi = pl + 64;
    for (int i = 0; i < 32; ++i) {
        const uint8_t h = p_hi[i];
        for (int b = 0; b < 8; ++b) q[8 * i + b] |= static_cast<uint8_t>(((h >> b) & 1u) << 2);
    }
#endif
}

inline void unpack_s4k_sb(const uint8_t* pl, uint8_t q[256]) noexcept {
#if defined(STRATA_SK_AVX2)
    for (int c = 0; c < 4; ++c) {
        __m256i u0, u1;
        sk_avx2_nibbles_32(pl + c * 32, u0, u1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64), u0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64 + 32), u1);
    }
#else
    for (int i = 0; i < 128; ++i) {
        const uint8_t b = pl[i];
        q[2 * i + 0] = b & 0x0Fu;
        q[2 * i + 1] = (b >> 4) & 0x0Fu;
    }
#endif
}

inline void unpack_s5k_sb(const uint8_t* pl, uint8_t q[256]) noexcept {
#if defined(STRATA_SK_AVX2)
    for (int c = 0; c < 4; ++c) {
        __m256i u0, u1, f0, f1;
        sk_avx2_nibbles_32(pl + c * 32, u0, u1);
        sk_avx2_flag_bytes_8(pl + 128 + c * 8, 16, f0, f1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64), _mm256_or_si256(u0, f0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64 + 32), _mm256_or_si256(u1, f1));
    }
#else
    unpack_s4k_sb(pl, q);
    const uint8_t* p_hi = pl + 128;
    for (int i = 0; i < 32; ++i) {
        const uint8_t h = p_hi[i];
        for (int b = 0; b < 8; ++b) q[8 * i + b] |= static_cast<uint8_t>(((h >> b) & 1u) << 4);
    }
#endif
}

inline void unpack_s6k_sb(const uint8_t* pl, uint8_t q[256]) noexcept {
#if defined(STRATA_SK_AVX2)
    for (int c = 0; c < 4; ++c) {
        __m256i u0, u1, h0, h1;
        sk_avx2_nibbles_32(pl + c * 32, u0, u1);
        sk_avx2_2bit_16(pl + 128 + c * 16, h0, h1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64), _mm256_or_si256(u0, _mm256_slli_epi16(h0, 4)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64 + 32), _mm256_or_si256(u1, _mm256_slli_epi16(h1, 4)));
    }
#else
    unpack_s4k_sb(pl, q);
    const uint8_t* p_hi = pl + 128;
    for (int i = 0; i < 64; ++i) {
        const uint8_t h = p_hi[i];
        q[4 * i + 0] |= static_cast<uint8_t>((h & 0x03u) << 4);
        q[4 * i + 1] |= static_cast<uint8_t>(((h >> 2) & 0x03u) << 4);
        q[4 * i + 2] |= static_cast<uint8_t>(((h >> 4) & 0x03u) << 4);
        q[4 * i + 3] |= static_cast<uint8_t>(((h >> 6) & 0x03u) << 4);
    }
#endif
}
#endif

inline void unpack_s15_sb(const uint8_t* pl, int8_t q[256]) noexcept {
    for (int i = 0; i < 51; ++i) {
        const int8_t* t = kT5.v[pl[i]];
        q[5 * i + 0] = t[0];
        q[5 * i + 1] = t[1];
        q[5 * i + 2] = t[2];
        q[5 * i + 3] = t[3];
        q[5 * i + 4] = t[4];
    }
    q[255] = kT5.v[pl[51]][0];
}

inline void unpack_s125_sb(const uint8_t* pl, int8_t q[256], float fine[4]) noexcept {
    for (int g = 0; g < 8; ++g) {
        const uint8_t* p = pl + g * 5;
        const uint64_t bits40 =
            static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8) |
            (static_cast<uint64_t>(p[2]) << 16) | (static_cast<uint64_t>(p[3]) << 24) |
            (static_cast<uint64_t>(p[4]) << 32);
        for (int j = 0; j < 8; ++j) {
            const uint32_t idx = static_cast<uint32_t>((bits40 >> (5 * j)) & 0x1Fu);
            const int8_t* c = kS125Codebook[idx];
            const int base = (g * 8 + j) * 4;
            q[base + 0] = c[0];
            q[base + 1] = c[1];
            q[base + 2] = c[2];
            q[base + 3] = c[3];
        }
    }
    const uint8_t f0 = pl[40], f1 = pl[41];
    fine[0] = 0.5f + static_cast<float>(f0 & 0x0Fu) / 15.0f;
    fine[1] = 0.5f + static_cast<float>((f0 >> 4) & 0x0Fu) / 15.0f;
    fine[2] = 0.5f + static_cast<float>(f1 & 0x0Fu) / 15.0f;
    fine[3] = 0.5f + static_cast<float>((f1 >> 4) & 0x0Fu) / 15.0f;
}

struct SkHeader {
    float D;
    const uint8_t* u;
    const uint8_t* pl;
};

inline SkHeader load_sk_header(const uint8_t* blk) noexcept {
    uint16_t d_bits = 0;
    std::memcpy(&d_bits, blk, 2);
    const float d = fp16_to_fp32(d_bits);
    return SkHeader{std::isfinite(d) ? d : 0.0f, blk + 2, blk + 6};
}

inline bool is_signed_sk(SkCode code) noexcept {
    return code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25;
}

inline void decode_signed_sk_sb(
    SkCode code, const uint8_t* pl, int8_t buf[256], const int8_t*& q, float fine[4], bool& has_fine) noexcept {
    has_fine = false;
    if (code == SkCode::S8_K) {
        q = reinterpret_cast<const int8_t*>(pl);
    } else if (code == SkCode::S1_5) {
        unpack_s15_sb(pl, buf);
        q = buf;
    } else {
        unpack_s125_sb(pl, buf, fine);
        q = buf;
        has_fine = true;
    }
}

#if !defined(STRATA_SK_AVX512_VNNI)
inline bool unpack_unsigned_sk_sb(SkCode code, const uint8_t* pl, uint8_t q[256], float& half) noexcept {
    switch (code) {
        case SkCode::S2_K: unpack_s2k_sb(pl, q); half = 1.5f;  return true;
        case SkCode::S3_K: unpack_s3k_sb(pl, q); half = 3.5f;  return true;
        case SkCode::S4_K: unpack_s4k_sb(pl, q); half = 7.5f;  return true;
        case SkCode::S5_K: unpack_s5k_sb(pl, q); half = 15.5f; return true;
        case SkCode::S6_K: unpack_s6k_sb(pl, q); half = 31.5f; return true;
        default:           return false;
    }
}
#endif

inline float sk_sub_eff(const SkHeader& hdr, int g, const float fine[4], bool has_fine) noexcept {
    const float base = hdr.D * (static_cast<float>(hdr.u[g]) / 255.0f);
    return has_fine ? (base * fine[g]) : base;
}

// Unified S_K superblock dot kernel for 1-row GEMV, 1-row GEMM, paired-2 GEMV, and paired-2 GEMM.
// Preserves exact per-subgroup float accumulation order (bit-identical across base / avx2 / avx512).
template <bool Paired, bool SingleToken>
inline bool dot_sk_sb_tile(
    const uint8_t* blk,
    SkCode code,
    const BlockQ8_1_G64* xs,
    size_t x_stride,
    size_t t0,
    size_t m_tile,
    size_t& sub_global,
    float* acc0,
    float* acc1) noexcept {
    const SkHeader hdr = load_sk_header(blk);
    if (is_signed_sk(code)) {
        alignas(64) int8_t qbuf[256];
        const int8_t* q = nullptr;
        float fine[4] = {1.f, 1.f, 1.f, 1.f};
        bool has_fine = false;
        decode_signed_sk_sb(code, hdr.pl, qbuf, q, fine, has_fine);
#if defined(STRATA_SK_AVX512_VNNI)
        const __m512i bias = _mm512_set1_epi8(static_cast<char>(0x80));
        const __m512i ones = _mm512_set1_epi8(1);
#endif
        for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
            const bool is_r1 = Paired && (sub_global >= x_stride);
            const size_t xg = is_r1 ? (sub_global - x_stride) : sub_global;
            const float eff = sk_sub_eff(hdr, g, fine, has_fine);
            float* dst_acc = is_r1 ? acc1 : acc0;
#if defined(STRATA_SK_AVX512_VNNI)
            const __m512i vwu = _mm512_xor_si512(_mm512_loadu_si512(q + g * SUB_G), bias);
#endif
            if constexpr (SingleToken) {
                const auto& xb = xs[xg];
#if defined(STRATA_SK_AVX512_VNNI)
                const int32_t isum = dot_i8_i8_64_zmm_prebiased(vwu, xb.qs, ones);
#else
                const int32_t isum = dot_i8_i8_64(q + g * SUB_G, xb.qs);
#endif
                dst_acc[0] += eff * xb.d * static_cast<float>(isum);
            } else {
                for (size_t t = 0; t < m_tile; ++t) {
                    const auto& xb = xs[(t0 + t) * x_stride + xg];
#if defined(STRATA_SK_AVX512_VNNI)
                    const int32_t isum = dot_i8_i8_64_zmm_prebiased(vwu, xb.qs, ones);
#else
                    const int32_t isum = dot_i8_i8_64(q + g * SUB_G, xb.qs);
#endif
                    dst_acc[t] += eff * xb.d * static_cast<float>(isum);
                }
            }
        }
        return true;
    }

    float half = 0.0f;
#if defined(STRATA_SK_AVX512_VNNI)
    if (!sk512_unsigned_half(code, half)) [[unlikely]] return false;
#else
    alignas(64) uint8_t q[256];
    if (!unpack_unsigned_sk_sb(code, hdr.pl, q, half)) [[unlikely]] return false;
#endif
    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
#if defined(STRATA_SK_AVX512_VNNI)
        const __m512i vq = sk512_unpack_u64(code, hdr.pl, g);
#endif
        const bool is_r1 = Paired && (sub_global >= x_stride);
        const size_t xg = is_r1 ? (sub_global - x_stride) : sub_global;
        const float eff = hdr.D * (static_cast<float>(hdr.u[g]) / 255.0f);
        float* dst_acc = is_r1 ? acc1 : acc0;
        if constexpr (SingleToken) {
            const auto& xb = xs[xg];
#if defined(STRATA_SK_AVX512_VNNI)
            const int32_t isum = dot_u8_i8_64_zmm(vq, xb.qs);
#else
            const int32_t isum = dot_u8_i8_64(q + g * SUB_G, xb.qs);
#endif
            dst_acc[0] += eff * (xb.d * static_cast<float>(isum) - half * xb.s);
        } else {
            for (size_t t = 0; t < m_tile; ++t) {
                const auto& xb = xs[(t0 + t) * x_stride + xg];
#if defined(STRATA_SK_AVX512_VNNI)
                const int32_t isum = dot_u8_i8_64_zmm(vq, xb.qs);
#else
                const int32_t isum = dot_u8_i8_64(q + g * SUB_G, xb.qs);
#endif
                dst_acc[t] += eff * (xb.d * static_cast<float>(isum) - half * xb.s);
            }
        }
    }
    return true;
}

}  // namespace

const char* active_sk_isa() noexcept {
#if defined(STRATA_SK_AVX512_VNNI)
    return "avx512-vnni";
#elif defined(STRATA_SK_AVX2)
    return "avx2";
#elif defined(STRATA_SK_NEON_DOTPROD)
    return sk_has_neon_dp() ? "neon-dotprod" : "scalar";
#else
    return "scalar";
#endif
}

void quantize_q8_1_g64(const float* x, BlockQ8_1_G64* out, size_t n) noexcept {
    if (x == nullptr || out == nullptr || !whole_groups(n,SUB_G) ||
        n > (std::numeric_limits<size_t>::max() / sizeof(float))) [[unlikely]] return;
    const size_t nb = n / SUB_G;
    if (nb > (std::numeric_limits<size_t>::max() / sizeof(BlockQ8_1_G64))) [[unlikely]] return;
#if defined(STRATA_SK_AVX512_VNNI)
    const __m512 amask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const __m512i vmin = _mm512_set1_epi32(-127), vmax = _mm512_set1_epi32(127);
    const size_t pf_end = (nb > 2) ? (nb - 2) : 0;
    for (size_t b = 0; b < nb; ++b) {
        if (b < pf_end) {
            const char* px = reinterpret_cast<const char*>(x + (b + 2) * SUB_G);
            _mm_prefetch(px,       _MM_HINT_T0);
            _mm_prefetch(px + 64,  _MM_HINT_T0);
            _mm_prefetch(px + 128, _MM_HINT_T0);
            _mm_prefetch(px + 192, _MM_HINT_T0);
        }
        const float* xb = x + b * SUB_G;
        const __m512 x0 = _mm512_loadu_ps(xb),      x1 = _mm512_loadu_ps(xb + 16),
                     x2 = _mm512_loadu_ps(xb + 32), x3 = _mm512_loadu_ps(xb + 48);
        const __m512 ax0 = _mm512_and_ps(x0, amask), ax1 = _mm512_and_ps(x1, amask),
                     ax2 = _mm512_and_ps(x2, amask), ax3 = _mm512_and_ps(x3, amask);
        const __mmask16 nf =
            _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(ax0), exp_mask), exp_mask) |
            _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(ax1), exp_mask), exp_mask) |
            _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(ax2), exp_mask), exp_mask) |
            _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(ax3), exp_mask), exp_mask);
        if (nf != 0) [[unlikely]] {
            zero_q8_1_block(out[b]);
            continue;
        }
        const float raw_max = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(ax0, ax1), _mm512_max_ps(ax2, ax3)));
        const float d = std::isfinite(raw_max) ? (std::max(0.0f, raw_max) / 127.0f) : 0.0f;
        const float inv_s = safe_inv_scale(d);
        if (inv_s == 0.0f) [[unlikely]] {
            zero_q8_1_block(out[b]);
            continue;
        }
        const __m512 vinv = _mm512_set1_ps(inv_s);
        auto q16 = [&](__m512 v, int off) noexcept {
            const __m512i q = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v, vinv)), vmin), vmax);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + off), _mm512_cvtepi32_epi8(q));
            return q;
        };
        const __m512i s01 = _mm512_add_epi32(q16(x0, 0), q16(x1, 16));
        const __m512i s23 = _mm512_add_epi32(q16(x2, 32), q16(x3, 48));
        const float s = d * static_cast<float>(_mm512_reduce_add_epi32(_mm512_add_epi32(s01, s23)));
        out[b].d = d;
        out[b].s = std::isfinite(s) ? s : 0.0f;
    }
#elif defined(STRATA_SK_AVX2)
    const __m256 amask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i vmin = _mm256_set1_epi32(-127), vmax = _mm256_set1_epi32(127);
    const __m128i shuf_i32_to_i8 = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * SUB_G;
        __m256 xv[8];
        __m256i nf_any = _mm256_setzero_si256();
        __m256 vmax0 = _mm256_setzero_ps(), vmax1 = _mm256_setzero_ps();
        for (int k = 0; k < 8; k += 2) {
            xv[k]     = _mm256_loadu_ps(xb + k * 8);
            xv[k + 1] = _mm256_loadu_ps(xb + (k + 1) * 8);
            const __m256 ax0 = _mm256_and_ps(xv[k], amask);
            const __m256 ax1 = _mm256_and_ps(xv[k + 1], amask);
            nf_any = _mm256_or_si256(nf_any, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(ax0), exp_mask), exp_mask));
            nf_any = _mm256_or_si256(nf_any, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(ax1), exp_mask), exp_mask));
            vmax0 = _mm256_max_ps(vmax0, ax0);
            vmax1 = _mm256_max_ps(vmax1, ax1);
        }
        if (!_mm256_testz_si256(nf_any, nf_any)) [[unlikely]] {
            zero_q8_1_block(out[b]);
            continue;
        }
        const __m256 vm = _mm256_max_ps(vmax0, vmax1);
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float raw_max = _mm_cvtss_f32(m4);
        const float d = std::isfinite(raw_max) ? (std::max(0.0f, raw_max) / 127.0f) : 0.0f;
        const float inv_s = safe_inv_scale(d);
        if (inv_s == 0.0f) [[unlikely]] {
            zero_q8_1_block(out[b]);
            continue;
        }
        const __m256 vinv = _mm256_set1_ps(inv_s);
        __m256i sum0 = _mm256_setzero_si256(), sum1 = _mm256_setzero_si256();
        for (int k = 0; k < 8; k += 2) {
            const __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(xv[k],     vinv)), vmin), vmax);
            const __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(xv[k + 1], vinv)), vmin), vmax);
            sum0 = _mm256_add_epi32(sum0, q0);
            sum1 = _mm256_add_epi32(sum1, q1);
            const __m128i p0 = _mm_shuffle_epi8(_mm256_castsi256_si128(q0), shuf_i32_to_i8);
            const __m128i p1 = _mm_shuffle_epi8(_mm256_extracti128_si256(q0, 1), shuf_i32_to_i8);
            const __m128i p2 = _mm_shuffle_epi8(_mm256_castsi256_si128(q1), shuf_i32_to_i8);
            const __m128i p3 = _mm_shuffle_epi8(_mm256_extracti128_si256(q1, 1), shuf_i32_to_i8);
            const __m128i lo = _mm_unpacklo_epi32(p0, p1);
            const __m128i hi = _mm_unpacklo_epi32(p2, p3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + k * 8), _mm_unpacklo_epi64(lo, hi));
        }
        const float s = d * static_cast<float>(hsum_epi32_avx2(_mm256_add_epi32(sum0, sum1)));
        out[b].d = d;
        out[b].s = std::isfinite(s) ? s : 0.0f;
    }
#else
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * SUB_G;
        float amax = 0.0f;
        bool non_finite = false;
        for (int i = 0; i < SUB_G; ++i) {
            const float a = std::fabs(xb[i]);
            if (!std::isfinite(a)) { non_finite = true; break; }
            amax = std::max(amax, a);
        }
        const float d = non_finite ? 0.0f : (amax / 127.0f);
        const float inv = safe_inv_scale(d);
        if (inv == 0.0f) [[unlikely]] {
            zero_q8_1_block(out[b]);
            continue;
        }
        int32_t sum = 0;
        for (int i = 0; i < SUB_G; ++i) {
            int v = std::clamp(static_cast<int>(std::nearbyintf(xb[i] * inv)), -127, 127);
            out[b].qs[i] = static_cast<int8_t>(v);
            sum += v;
        }
        const float s = d * static_cast<float>(sum);
        out[b].d = d;
        out[b].s = std::isfinite(s) ? s : 0.0f;
    }
#endif
}

void fwht64_f32(const float* in, float* out, size_t n) noexcept {
    if (in == nullptr || out == nullptr || !whole_groups(n,64) ||
        n > (std::numeric_limits<size_t>::max() / sizeof(float))) [[unlikely]] return;
    const size_t nb = n / 64;
    constexpr float kInv8 = 0.125f;
#if defined(STRATA_SK_AVX512_VNNI)
    auto fwht16 = [](__m512 v) noexcept -> __m512 {
        __m512 sw = _mm512_permute_ps(v, 0xB1);
        v = _mm512_mask_sub_ps(_mm512_add_ps(v, sw), 0xAAAAu, sw, v);
        sw = _mm512_permute_ps(v, 0x4E);
        v = _mm512_mask_sub_ps(_mm512_add_ps(v, sw), 0xCCCCu, sw, v);
        sw = _mm512_shuffle_f32x4(v, v, 0xB1);
        v = _mm512_mask_sub_ps(_mm512_add_ps(v, sw), 0xF0F0u, sw, v);
        sw = _mm512_shuffle_f32x4(v, v, 0x4E);
        return _mm512_mask_sub_ps(_mm512_add_ps(v, sw), 0xFF00u, sw, v);
    };
    const __m512 vinv8 = _mm512_set1_ps(kInv8);
    const size_t pf_end = (nb > 2) ? (nb - 2) : 0;
    for (size_t b = 0; b < nb; ++b) {
        if (b < pf_end) {
            prefetch_sb(in + (b + 2) * 64, 64 * sizeof(float));
        }
        const float* s = in + b * 64;
        float* d = out + b * 64;
        const __m512 v0 = fwht16(_mm512_loadu_ps(s)),      v1 = fwht16(_mm512_loadu_ps(s + 16));
        const __m512 v2 = fwht16(_mm512_loadu_ps(s + 32)), v3 = fwht16(_mm512_loadu_ps(s + 48));
        const __m512 t0 = _mm512_add_ps(v0, v1), t1 = _mm512_sub_ps(v0, v1);
        const __m512 t2 = _mm512_add_ps(v2, v3), t3 = _mm512_sub_ps(v2, v3);
        _mm512_storeu_ps(d,      _mm512_mul_ps(_mm512_add_ps(t0, t2), vinv8));
        _mm512_storeu_ps(d + 16, _mm512_mul_ps(_mm512_add_ps(t1, t3), vinv8));
        _mm512_storeu_ps(d + 32, _mm512_mul_ps(_mm512_sub_ps(t0, t2), vinv8));
        _mm512_storeu_ps(d + 48, _mm512_mul_ps(_mm512_sub_ps(t1, t3), vinv8));
    }
#else
    for (size_t b = 0; b < nb; ++b) {
        float tmp[64];
        std::memcpy(tmp, in + b * 64, 64 * sizeof(float));
        for (int len = 1; len < 64; len <<= 1) {
            for (int i = 0; i < 64; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float u = tmp[i + j], v = tmp[i + j + len];
                    tmp[i + j] = u + v;
                    tmp[i + j + len] = u - v;
                }
            }
        }
        float* dst = out + b * 64;
        for (int i = 0; i < 64; ++i) dst[i] = tmp[i] * kInv8;
    }
#endif
}

void dequant_sk_row(const uint8_t* raw, SkCode code, float* out, size_t n) noexcept {
    const size_t sb_b = superblock_bytes(code);
    if (raw == nullptr || out == nullptr || sb_b == 0 || !whole_groups(n,QK_S) ||
        n > (std::numeric_limits<size_t>::max() / sizeof(float))) [[unlikely]] return;
    const size_t n_sb = n / QK_S;
    size_t raw_bytes = 0;
    if (mul_overflow_size(n_sb, sb_b, raw_bytes)) [[unlikely]] return;
    const size_t pf_end = (n_sb > 2) ? (n_sb - 2) : 0;
    const bool is_signed = is_signed_sk(code);

    if (is_signed) {
        for (size_t s = 0; s < n_sb; ++s) {
            if (s < pf_end) prefetch_sb(raw + (s + 2) * sb_b, sb_b);
            const SkHeader hdr = load_sk_header(raw + s * sb_b);
            float* dst = out + s * QK_S;
            alignas(64) int8_t qbuf[256];
            const int8_t* q = nullptr;
            float fine[4] = {1.f, 1.f, 1.f, 1.f};
            bool has_fine = false;
            decode_signed_sk_sb(code, hdr.pl, qbuf, q, fine, has_fine);
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = sk_sub_eff(hdr, g, fine, has_fine);
#if defined(STRATA_SK_AVX512_VNNI)
                const __m512 veff = _mm512_set1_ps(eff);
                for (int i = 0; i < SUB_G; i += 16) {
                    const __m128i qi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + g * SUB_G + i));
                    _mm512_storeu_ps(dst + g * SUB_G + i, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qi)), veff));
                }
#else
                for (int i = 0; i < SUB_G; ++i) dst[g * SUB_G + i] = static_cast<float>(q[g * SUB_G + i]) * eff;
#endif
            }
        }
    } else {
#if defined(STRATA_SK_AVX512_VNNI)
        float half = 0.0f;
        if (!sk512_unsigned_half(code, half)) return;
        const __m512 vh = _mm512_set1_ps(half);
        for (size_t s = 0; s < n_sb; ++s) {
            if (s < pf_end) prefetch_sb(raw + (s + 2) * sb_b, sb_b);
            const SkHeader hdr = load_sk_header(raw + s * sb_b);
            float* dst = out + s * QK_S;
            for (int g = 0; g < NUM_SUB; ++g) {
                const __m512i vq = sk512_unpack_u64(code, hdr.pl, g);
                const __m512 ve = _mm512_set1_ps(hdr.D * (static_cast<float>(hdr.u[g]) / 255.0f));
                auto store16 = [&](__m128i lane, int off) noexcept {
                    _mm512_storeu_ps(dst + g * SUB_G + off, _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lane)), vh), ve));
                };
                store16(_mm512_castsi512_si128(vq), 0);
                store16(_mm512_extracti32x4_epi32(vq, 1), 16);
                store16(_mm512_extracti32x4_epi32(vq, 2), 32);
                store16(_mm512_extracti32x4_epi32(vq, 3), 48);
            }
        }
#else
        for (size_t s = 0; s < n_sb; ++s) {
            if (s < pf_end) prefetch_sb(raw + (s + 2) * sb_b, sb_b);
            const SkHeader hdr = load_sk_header(raw + s * sb_b);
            float* dst = out + s * QK_S;
            alignas(64) uint8_t q[256];
            float half = 0.0f;
            if (!unpack_unsigned_sk_sb(code, hdr.pl, q, half)) return;
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = hdr.D * (static_cast<float>(hdr.u[g]) / 255.0f);
                for (int i = 0; i < SUB_G; ++i) dst[g * SUB_G + i] = (static_cast<float>(q[g * SUB_G + i]) - half) * eff;
            }
        }
#endif
    }
}

float dot_sk_q8_1_row(const uint8_t* raw, SkCode code, const BlockQ8_1_G64* x, size_t n) noexcept {
    const size_t sb_b = superblock_bytes(code);
    if (raw == nullptr || x == nullptr || sb_b == 0 || !whole_groups(n,QK_S)) [[unlikely]] return 0.0f;
    const size_t n_sb = n / QK_S;
    size_t raw_bytes = 0;
    if (mul_overflow_size(n_sb, sb_b, raw_bytes) ||
        n/SUB_G>std::numeric_limits<size_t>::max()/sizeof(BlockQ8_1_G64)) [[unlikely]] return 0.0f;
    const size_t pf_end = (n_sb > 2) ? (n_sb - 2) : 0;
    float total = 0.0f;
    size_t sub_global = 0;

    for (size_t s = 0; s < n_sb; ++s) {
        if (s < pf_end) {
            prefetch_sb(raw + (s + 2) * sb_b, sb_b);
            prefetch_sb(x + (s + 2) * NUM_SUB, static_cast<size_t>(NUM_SUB) * sizeof(BlockQ8_1_G64));
        }
        if (!dot_sk_sb_tile<false, true>(raw + s * sb_b, code, x, 0, 0, 1, sub_global, &total, nullptr)) return 0.0f;
    }
    return total;
}

void gemm_sk_q8_1(
    const uint8_t* weights,
    SkCode code,
    const BlockQ8_1_G64* xs,
    float* out,
    size_t nrows,
    size_t ncols,
    size_t m) noexcept {
    const size_t sb_b = superblock_bytes(code);
    if (weights == nullptr || xs == nullptr || out == nullptr || sb_b == 0 ||
        nrows == 0 || m == 0 || !whole_groups(ncols,QK_S)) [[unlikely]] {
        return;
    }
    const size_t n_sb = ncols / QK_S;
    const size_t x_stride = ncols / SUB_G;
    size_t row_bytes = 0, total_w_bytes = 0, total_x_blocks = 0, total_out_elems = 0;
    if (mul_overflow_size(n_sb, sb_b, row_bytes) ||
        mul_overflow_size(nrows, row_bytes, total_w_bytes) ||
        mul_overflow_size(m, x_stride, total_x_blocks) ||
        mul_overflow_size(m, nrows, total_out_elems) ||
        total_x_blocks>std::numeric_limits<size_t>::max()/sizeof(BlockQ8_1_G64) ||
        total_out_elems>std::numeric_limits<size_t>::max()/sizeof(float)) [[unlikely]] {
        return;
    }
    const size_t pf_end = (n_sb > 2) ? (n_sb - 2) : 0;

    // Decode each weight row once and dot against all m tokens (2x-16x weight reuse; tiled for m > 16)
    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = std::min<size_t>(16, m - t0);
        for (size_t r = 0; r < nrows; ++r) {
            const uint8_t* row = weights + r * row_bytes;
            if (m_tile == 1) {
                out[t0 * nrows + r] = (dot_sk_q8_1_row)(row, code, xs + t0 * x_stride, ncols);   // (f)(...): no ADL, so a tier calls its own copy, not the public dispatcher
                continue;
            }
            float acc[16]{};
            size_t sub_global = 0;
            for (size_t s = 0; s < n_sb; ++s) {
                if (s < pf_end) prefetch_sb(row + (s + 2) * sb_b, sb_b);
                if (!dot_sk_sb_tile<false, false>(row + s * sb_b, code, xs, x_stride, t0, m_tile, sub_global, acc, nullptr)) [[unlikely]] return;
            }
            for (size_t t = 0; t < m_tile; ++t) out[(t0 + t) * nrows + r] = acc[t];
        }
    }
}

namespace {

alignas(64) constexpr float kE2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Exact 2x integer LUT for 1-instruction pshufb / vqtbl1q E2M1 decode (scaled by 0.5f via block scale)
alignas(16) constexpr int8_t kE2M1Lut2xI8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

struct E4M3Table {
    float v[256];
    constexpr E4M3Table() : v{} {
        for (int c = 0; c < 256; ++c) {
            const int exp = (c & 0x7F) >> 3;
            const int man = c & 0x07;
            float val = 0.0f;
            if ((c & 0x7F) == 0x7F) {
                val = 0.0f;  // NaN sentinel guarded in encoder
            } else if (exp == 0) {
                val = static_cast<float>(man) * (1.0f / 512.0f);
            } else {
                const int shift = exp - 7;
                const float base = 1.0f + static_cast<float>(man) * 0.125f;
                float p2 = 1.0f;
                if (shift > 0) {
                    for (int k = 0; k < shift; ++k) p2 *= 2.0f;
                } else if (shift < 0) {
                    for (int k = 0; k < -shift; ++k) p2 *= 0.5f;
                }
                val = base * p2;
            }
            v[c] = (c & 0x80) ? -val : val;
        }
    }
};

constexpr E4M3Table kE4M3Lut{};

#if defined(STRATA_SK_AVX2) && !defined(STRATA_SK_AVX512_VNNI)
// Reuse the exact 1-KiB codebook (including signed-zero sentinels).
// An eight-byte load/gather replaces 8 scalar LUT loads and a scratch spill.
inline __m256 mx8_lookup8(const uint8_t* p) noexcept {
    const auto idx=_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    return _mm256_i32gather_ps(kE4M3Lut.v,idx,4);
}
#endif


inline float ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 0) return 5.877471754111438e-39f;  // 2^-127
    if (e == 255) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

#if defined(STRATA_SK_AVX512_VNNI)
// Pure-AVX-512 branchless FP8 E4M3FN -> FP32 x16 decoder: 0-ULP bit-exact to kE4M3Lut
// for all 256 byte values (including 0x7F -> +0.0f, 0xFF -> -0.0f, and subnormals man * 2^-9).
inline __m512 fp8_e4m3_x16_to_f32(__m128i bytes16) noexcept {
    const __m512i u = _mm512_cvtepu8_epi32(bytes16);
    const __m512i sign = _mm512_slli_epi32(_mm512_and_si512(u, _mm512_set1_epi32(0x80)), 24);
    const __m512i abs7 = _mm512_and_si512(u, _mm512_set1_epi32(0x7F));
    const __mmask16 is_sub = _mm512_cmplt_epu32_mask(abs7, _mm512_set1_epi32(8));
    const __mmask16 is_nan = _mm512_cmpeq_epi32_mask(abs7, _mm512_set1_epi32(0x7F));
    const __m512i norm_raw = _mm512_add_epi32(_mm512_slli_epi32(abs7, 20), _mm512_set1_epi32(120 << 23));
    const __m512i norm_bits = _mm512_maskz_mov_epi32(static_cast<__mmask16>(~is_nan), norm_raw);
    const __m512 sub_f = _mm512_mul_ps(_mm512_cvtepi32_ps(abs7), _mm512_set1_ps(1.0f / 512.0f));
    const __m512i mag_bits = _mm512_mask_mov_epi32(norm_bits, is_sub, _mm512_castps_si512(sub_f));
    return _mm512_castsi512_ps(_mm512_or_si512(mag_bits, sign));
}
#endif

#if defined(STRATA_SK_AVX512_VNNI) || defined(STRATA_SK_AVX2)
inline __m128i sf4_unpack_16_i8_x86(const uint8_t* p, __m128i lut, __m128i mask0f) noexcept {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i lo = _mm_and_si128(raw, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    return _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
}
#elif defined(STRATA_SK_NEON_DOTPROD)
inline int8x16_t sf4_unpack_16_i8_neon(const uint8_t* p, int8x16_t lut, uint8x8_t mask0f) noexcept {
    const uint8x8_t raw = vld1_u8(p);
    const uint8x8_t lo = vand_u8(raw, mask0f);
    const uint8x8_t hi = vshr_n_u8(raw, 4);
    const uint8x8x2_t zp = vzip_u8(lo, hi);
    return vqtbl1q_s8(lut, vcombine_u8(zp.val[0], zp.val[1]));
}
#endif

}  // namespace

void dequant_sf4_row(
    const uint8_t* packed_e2m1,
    const uint8_t* scales_e4m3,
    float outer_scale,
    float* out,
    size_t ncols) noexcept {
    if (packed_e2m1 == nullptr || scales_e4m3 == nullptr || out == nullptr || !whole_groups(ncols,16) ||
        ncols > (std::numeric_limits<size_t>::max() / sizeof(float))) [[unlikely]] return;
    const size_t n_blk = ncols / 16;
#if defined(STRATA_SK_AVX512_VNNI)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    const size_t pf_end = (n_blk > 8) ? (n_blk - 8) : 0;
    for (size_t b = 0; b < n_blk; ++b) {
        if (b < pf_end) {
            _mm_prefetch(reinterpret_cast<const char*>(packed_e2m1 + (b + 8) * 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(scales_e4m3 + (b + 8)), _MM_HINT_T0);
        }
        const __m512 sc = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i w2x = sf4_unpack_16_i8_x86(packed_e2m1 + b * 8, lut, mask0f);
        const __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x));
        _mm512_storeu_ps(out + b * 16, _mm512_mul_ps(wf, sc));
    }
#elif defined(STRATA_SK_AVX2)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    for (size_t b = 0; b < n_blk; ++b) {
        const __m256 sc = _mm256_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i w2x = sf4_unpack_16_i8_x86(packed_e2m1 + b * 8, lut, mask0f);
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x, 8)));
        _mm256_storeu_ps(out + b * 16,     _mm256_mul_ps(w0, sc));
        _mm256_storeu_ps(out + b * 16 + 8, _mm256_mul_ps(w1, sc));
    }
#elif defined(STRATA_SK_NEON_DOTPROD)
    const int8x16_t lut = vld1q_s8(kE2M1Lut2xI8);
    const uint8x8_t mask0f = vdup_n_u8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    for (size_t b = 0; b < n_blk; ++b) {
        const float32x4_t sc = vdupq_n_f32(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const int8x16_t w2x = sf4_unpack_16_i8_neon(packed_e2m1 + b * 8, lut, mask0f);
        const int16x8_t wlo = vmovl_s8(vget_low_s8(w2x));
        const int16x8_t whi = vmovl_s8(vget_high_s8(w2x));
        float* dst = out + b * 16;
        vst1q_f32(dst + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wlo))),  sc));
        vst1q_f32(dst + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wlo))), sc));
        vst1q_f32(dst + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(whi))),  sc));
        vst1q_f32(dst + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(whi))), sc));
    }
#else
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = kE4M3Lut.v[scales_e4m3[b]] * outer_scale;
        const uint8_t* p = packed_e2m1 + b * 8;
        float* dst = out + b * 16;
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = p[j];
            dst[2 * j]     = kE2M1Lut[byte & 0x0F] * sc;
            dst[2 * j + 1] = kE2M1Lut[byte >> 4] * sc;
        }
    }
#endif
}

float dot_sf4_f32_row(
    const uint8_t* packed_e2m1,
    const uint8_t* scales_e4m3,
    float outer_scale,
    const float* x,
    size_t ncols) noexcept {
    if (packed_e2m1 == nullptr || scales_e4m3 == nullptr || x == nullptr || !whole_groups(ncols,16) ||
        ncols > (std::numeric_limits<size_t>::max() / sizeof(float))) [[unlikely]] return 0.0f;
    const size_t n_blk = ncols / 16;
#if defined(STRATA_SK_AVX512_VNNI)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    __m512 vacc0 = _mm512_setzero_ps();
    __m512 vacc1 = _mm512_setzero_ps();
    const size_t pf_end = (n_blk > 8) ? (n_blk - 8) : 0;
    size_t b = 0;
    for (; b + 1 < n_blk; b += 2) {
        if (b < pf_end) {
            _mm_prefetch(reinterpret_cast<const char*>(packed_e2m1 + (b + 8) * 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(scales_e4m3 + (b + 8)), _MM_HINT_T0);
            const char* px = reinterpret_cast<const char*>(x + (b + 8) * 16);
            _mm_prefetch(px,      _MM_HINT_T0);
            _mm_prefetch(px + 64, _MM_HINT_T0);
        }
        const __m512 sc0 = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b + 0]] * half_outer);
        const __m512 sc1 = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b + 1]] * half_outer);
        const __m128i w0 = sf4_unpack_16_i8_x86(packed_e2m1 + (b + 0) * 8, lut, mask0f);
        const __m128i w1 = sf4_unpack_16_i8_x86(packed_e2m1 + (b + 1) * 8, lut, mask0f);
        const __m512 wf0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w0)), sc0);
        const __m512 wf1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w1)), sc1);
        vacc0 = _mm512_fmadd_ps(wf0, _mm512_loadu_ps(x + (b + 0) * 16), vacc0);
        vacc1 = _mm512_fmadd_ps(wf1, _mm512_loadu_ps(x + (b + 1) * 16), vacc1);
    }
    if (b < n_blk) [[unlikely]] {
        const __m512 sc = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i w2x = sf4_unpack_16_i8_x86(packed_e2m1 + b * 8, lut, mask0f);
        const __m512 wf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x)), sc);
        vacc0 = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + b * 16), vacc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(vacc0, vacc1));
#elif defined(STRATA_SK_AVX2)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blk; ++b) {
        const __m256 sc = _mm256_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i w2x = sf4_unpack_16_i8_x86(packed_e2m1 + b * 8, lut, mask0f);
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x)), sc);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x, 8))), sc);
        const float* xb = x + b * 16;
        vacc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), vacc0);
        vacc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), vacc1);
    }
    return hsum_ps_avx2(_mm256_add_ps(vacc0, vacc1));
#elif defined(STRATA_SK_NEON_DOTPROD)
    const int8x16_t lut = vld1q_s8(kE2M1Lut2xI8);
    const uint8x8_t mask0f = vdup_n_u8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < n_blk; ++b) {
        const float32x4_t sc = vdupq_n_f32(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const int8x16_t w2x = sf4_unpack_16_i8_neon(packed_e2m1 + b * 8, lut, mask0f);
        const int16x8_t wlo = vmovl_s8(vget_low_s8(w2x));
        const int16x8_t whi = vmovl_s8(vget_high_s8(w2x));
        const float* xb = x + b * 16;
        acc0 = vfmaq_f32(acc0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wlo))),  sc), vld1q_f32(xb + 0));
        acc1 = vfmaq_f32(acc1, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wlo))), sc), vld1q_f32(xb + 4));
        acc0 = vfmaq_f32(acc0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(whi))),  sc), vld1q_f32(xb + 8));
        acc1 = vfmaq_f32(acc1, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(whi))), sc), vld1q_f32(xb + 12));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float total = 0.0f;
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = kE4M3Lut.v[scales_e4m3[b]] * outer_scale;
        const uint8_t* p = packed_e2m1 + b * 8;
        const float* xb = x + b * 16;
        float acc = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = p[j];
            acc += kE2M1Lut[byte & 0x0F] * xb[2 * j] + kE2M1Lut[byte >> 4] * xb[2 * j + 1];
        }
        total += acc * sc;
    }
    return total;
#endif
}

void dequant_mx8_row(
    const uint8_t* weights_e4m3,
    const uint8_t* scales_ue8m0,
    float* out,
    size_t ncols) noexcept {
    if (weights_e4m3 == nullptr || scales_ue8m0 == nullptr || out == nullptr || !whole_groups(ncols,32) ||
        ncols > (std::numeric_limits<size_t>::max() / sizeof(float))) [[unlikely]] return;
    const size_t n_blk = ncols / 32;
#if defined(STRATA_SK_AVX512_VNNI)
    const size_t pf_end = (n_blk > 2) ? (n_blk - 2) : 0;
#endif
    for (size_t b = 0; b < n_blk; ++b) {
#if defined(STRATA_SK_AVX512_VNNI)
        if (b < pf_end) {
            _mm_prefetch(reinterpret_cast<const char*>(weights_e4m3 + (b + 2) * 32), _MM_HINT_T0);
        }
#endif
        const float sc = ue8m0_to_f32(scales_ue8m0[b]);
        const uint8_t* w = weights_e4m3 + b * 32;
        float* dst = out + b * 32;
#if defined(STRATA_SK_AVX512_VNNI)
        const __m512 w0 = fp8_e4m3_x16_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w)));
        const __m512 w1 = fp8_e4m3_x16_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16)));
        const __m512 vsc = _mm512_set1_ps(sc);
        _mm512_storeu_ps(dst,      _mm512_mul_ps(w0, vsc));
        _mm512_storeu_ps(dst + 16, _mm512_mul_ps(w1, vsc));
#elif defined(STRATA_SK_AVX2)
        const auto d=_mm256_set1_ps(sc);
        for (int j=0;j<32;j+=8) _mm256_storeu_ps(dst+j,_mm256_mul_ps(mx8_lookup8(w+j),d));
#else
        for (int j = 0; j < 32; ++j) dst[j] = kE4M3Lut.v[w[j]] * sc;
#endif
    }
}

float dot_f32(const float* a, const float* b, size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0 ||
        n > (std::numeric_limits<size_t>::max() / sizeof(float))) [[unlikely]] return 0.0f;
    size_t i = 0;
#if defined(STRATA_SK_AVX512_VNNI)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    const size_t pf_end = (n >= 192) ? (n - 192) : 0;
    for (; i + 64 <= n; i += 64) {
        if (i <= pf_end && pf_end != 0) {
            const char* pa = reinterpret_cast<const char*>(a + i + 128);
            const char* pb = reinterpret_cast<const char*>(b + i + 128);
            _mm_prefetch(pa,       _MM_HINT_T0);
            _mm_prefetch(pa + 64,  _MM_HINT_T0);
            _mm_prefetch(pa + 128, _MM_HINT_T0);
            _mm_prefetch(pa + 192, _MM_HINT_T0);
            _mm_prefetch(pb,       _MM_HINT_T0);
            _mm_prefetch(pb + 64,  _MM_HINT_T0);
            _mm_prefetch(pb + 128, _MM_HINT_T0);
            _mm_prefetch(pb + 192, _MM_HINT_T0);
        }
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    for (; i + 16 <= n; i += 16) s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
#elif defined(STRATA_SK_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float s = hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
#elif defined(STRATA_SK_NEON_DOTPROD)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f), s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    // the plain 4-accumulator sum the CPU backend used before (the base tier is bit-identical to it)
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

float dot_mx8_f32_row(
    const uint8_t* weights_e4m3,
    const uint8_t* scales_ue8m0,
    const float* x,
    size_t ncols) noexcept {
    if (weights_e4m3 == nullptr || scales_ue8m0 == nullptr || x == nullptr || !whole_groups(ncols,32) ||
        ncols > (std::numeric_limits<size_t>::max() / sizeof(float))) [[unlikely]] return 0.0f;
    const size_t n_blk = ncols / 32;
#if defined(STRATA_SK_AVX512_VNNI)
    // Pure-AVX-512 branchless FP8 E4M3FN decode + 2x native 512-bit FMA (0-ULP bit-exact to kE4M3Lut, zero stack traffic).
    __m512 vacc0 = _mm512_setzero_ps();
    __m512 vacc1 = _mm512_setzero_ps();
    const size_t pf_end = (n_blk > 2) ? (n_blk - 2) : 0;
    for (size_t b = 0; b < n_blk; ++b) {
        if (b < pf_end) {
            _mm_prefetch(reinterpret_cast<const char*>(weights_e4m3 + (b + 2) * 32), _MM_HINT_T0);
            const char* px = reinterpret_cast<const char*>(x + (b + 2) * 32);
            _mm_prefetch(px,      _MM_HINT_T0);
            _mm_prefetch(px + 64, _MM_HINT_T0);
        }
        const __m512 vsc = _mm512_set1_ps(ue8m0_to_f32(scales_ue8m0[b]));
        const uint8_t* w = weights_e4m3 + b * 32;
        const float* xb = x + b * 32;
        const __m512 w0 = fp8_e4m3_x16_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w)));
        const __m512 w1 = fp8_e4m3_x16_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16)));
        vacc0 = _mm512_fmadd_ps(_mm512_mul_ps(w0, vsc), _mm512_loadu_ps(xb),      vacc0);
        vacc1 = _mm512_fmadd_ps(_mm512_mul_ps(w1, vsc), _mm512_loadu_ps(xb + 16), vacc1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(vacc0, vacc1));
#elif defined(STRATA_SK_AVX2)
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blk; ++b) {
        const __m256 vsc = _mm256_set1_ps(ue8m0_to_f32(scales_ue8m0[b]));
        const uint8_t* w = weights_e4m3 + b * 32;
        const float* xb = x + b * 32;
        vacc0 = _mm256_fmadd_ps(_mm256_mul_ps(mx8_lookup8(w +  0), vsc), _mm256_loadu_ps(xb +  0), vacc0);
        vacc1 = _mm256_fmadd_ps(_mm256_mul_ps(mx8_lookup8(w +  8), vsc), _mm256_loadu_ps(xb +  8), vacc1);
        vacc0 = _mm256_fmadd_ps(_mm256_mul_ps(mx8_lookup8(w + 16), vsc), _mm256_loadu_ps(xb + 16), vacc0);
        vacc1 = _mm256_fmadd_ps(_mm256_mul_ps(mx8_lookup8(w + 24), vsc), _mm256_loadu_ps(xb + 24), vacc1);
    }
    return hsum_ps_avx2(_mm256_add_ps(vacc0, vacc1));
#else
    float total = 0.0f;
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = ue8m0_to_f32(scales_ue8m0[b]);
        const uint8_t* w = weights_e4m3 + b * 32;
        const float* xb = x + b * 32;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int j = 0; j < 32; j += 4) {
            acc0 += kE4M3Lut.v[w[j + 0]] * xb[j + 0];
            acc1 += kE4M3Lut.v[w[j + 1]] * xb[j + 1];
            acc2 += kE4M3Lut.v[w[j + 2]] * xb[j + 2];
            acc3 += kE4M3Lut.v[w[j + 3]] * xb[j + 3];
        }
        total += ((acc0 + acc1) + (acc2 + acc3)) * sc;
    }
    return total;
#endif
}

void dequant_paired2_sk_rows(
    const uint8_t* pair_raw,
    SkCode code,
    float* out_row0,
    float* out_row1,
    size_t ncols) noexcept {
    const size_t sb_b = superblock_bytes(code);
    if (pair_raw == nullptr || out_row0 == nullptr || out_row1 == nullptr || sb_b == 0 ||
        !whole_groups(ncols,QK_S/2) ||
        ncols > (std::numeric_limits<size_t>::max() / (2u * sizeof(float)))) [[unlikely]] {
        return;
    }
    const size_t n_sb = ncols / (QK_S / 2);
    size_t pair_raw_bytes = 0;
    if (mul_overflow_size(n_sb, sb_b, pair_raw_bytes)) [[unlikely]] return;
    // Decode runs wholly owned by a row straight to the final buffer. Only
    // the one superblock straddling both rows requires a temporary split.
    const size_t whole=ncols/QK_S, rem=ncols%QK_S;
    if (whole) (dequant_sk_row)(pair_raw,code,out_row0,whole*QK_S);
    const auto* right=pair_raw+whole*sb_b;
    if (rem) {
        alignas(64) float boundary[QK_S];
        (dequant_sk_row)(right,code,boundary,QK_S);
        std::memcpy(out_row0+whole*QK_S,boundary,rem*sizeof(float));
        std::memcpy(out_row1,boundary+rem,(QK_S-rem)*sizeof(float));
        right+=sb_b;
    }
    if (whole) (dequant_sk_row)(right,code,out_row1+(rem?QK_S-rem:0),whole*QK_S);
}

void gemv_paired2_sk_q8_1(
    const uint8_t* weights,
    SkCode code,
    const BlockQ8_1_G64* x,
    float* out,
    size_t nrows,
    size_t ncols) noexcept {
    const size_t sb_b = superblock_bytes(code);
    if (weights == nullptr || x == nullptr || out == nullptr || sb_b == 0 ||
        !whole_groups(nrows,2) || !whole_groups(ncols,QK_S/2)) [[unlikely]] {
        return;
    }
    const size_t n_pairs = nrows / 2;
    const size_t sb_per_pair = ncols / (QK_S / 2);
    const size_t sub_per_row = ncols / SUB_G;
    size_t pair_bytes = 0, total_w_bytes = 0;
    if (mul_overflow_size(sb_per_pair, sb_b, pair_bytes) ||
        mul_overflow_size(n_pairs, pair_bytes, total_w_bytes) ||
        sub_per_row>std::numeric_limits<size_t>::max()/sizeof(BlockQ8_1_G64) ||
        nrows>std::numeric_limits<size_t>::max()/sizeof(float)) [[unlikely]] {
        return;
    }
    const size_t pf_end = (sb_per_pair > 2) ? (sb_per_pair - 2) : 0;

    for (size_t p = 0; p < n_pairs; ++p) {
        const uint8_t* pr = weights + p * pair_bytes;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        size_t sub_global = 0;
        for (size_t s = 0; s < sb_per_pair; ++s) {
            if (s < pf_end) {
                prefetch_sb(pr + (s + 2) * sb_b, sb_b);
                const size_t next_sg = (s + 2) * static_cast<size_t>(NUM_SUB);
                const size_t xg_next = (next_sg >= sub_per_row) ? (next_sg - sub_per_row) : next_sg;
                if (xg_next < sub_per_row) {
                    const size_t pf_n = std::min<size_t>(static_cast<size_t>(NUM_SUB), sub_per_row - xg_next);
                    prefetch_sb(x + xg_next, pf_n * sizeof(BlockQ8_1_G64));
                }
            }
            if (!dot_sk_sb_tile<true, true>(pr + s * sb_b, code, x, sub_per_row, 0, 1, sub_global, &acc0, &acc1)) return;
        }
        out[2 * p]     = acc0;
        out[2 * p + 1] = acc1;
    }
}

void gemm_paired2_sk_q8_1(
    const uint8_t* weights,
    SkCode code,
    const BlockQ8_1_G64* xs,
    float* out,
    size_t nrows,
    size_t ncols,
    size_t m) noexcept {
    const size_t sb_b = superblock_bytes(code);
    if (weights == nullptr || xs == nullptr || out == nullptr || sb_b == 0 ||
        !whole_groups(nrows,2) || m == 0 || !whole_groups(ncols,QK_S/2)) [[unlikely]] {
        return;
    }
    if (m == 1) {
        (gemv_paired2_sk_q8_1)(weights, code, xs, out, nrows, ncols);   // no ADL: this tier's copy
        return;
    }
    const size_t n_pairs = nrows / 2;
    const size_t sb_per_pair = ncols / (QK_S / 2);
    const size_t sub_per_row = ncols / SUB_G;
    size_t pair_bytes = 0, total_w_bytes = 0, total_x_blocks = 0, total_out_elems = 0;
    if (mul_overflow_size(sb_per_pair, sb_b, pair_bytes) ||
        mul_overflow_size(n_pairs, pair_bytes, total_w_bytes) ||
        mul_overflow_size(m, sub_per_row, total_x_blocks) ||
        mul_overflow_size(m, nrows, total_out_elems) ||
        total_x_blocks>std::numeric_limits<size_t>::max()/sizeof(BlockQ8_1_G64) ||
        total_out_elems>std::numeric_limits<size_t>::max()/sizeof(float)) [[unlikely]] {
        return;
    }
    const size_t pf_end = (sb_per_pair > 2) ? (sb_per_pair - 2) : 0;

    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = std::min<size_t>(16, m - t0);
        for (size_t p = 0; p < n_pairs; ++p) {
            const uint8_t* pr = weights + p * pair_bytes;
            float acc0[16]{};
            float acc1[16]{};
            size_t sub_global = 0;
            for (size_t s = 0; s < sb_per_pair; ++s) {
                if (s < pf_end) prefetch_sb(pr + (s + 2) * sb_b, sb_b);
                if (!dot_sk_sb_tile<true, false>(pr + s * sb_b, code, xs, sub_per_row, t0, m_tile, sub_global, acc0, acc1)) [[unlikely]] return;
            }
            for (size_t t = 0; t < m_tile; ++t) {
                out[(t0 + t) * nrows + 2 * p]     = acc0[t];
                out[(t0 + t) * nrows + 2 * p + 1] = acc1[t];
            }
        }
    }
}

STRATA_SK_NS_CLOSE

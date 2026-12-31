// src/artifact/dequant.cpp - bounds/alignment/subnormal-safe dequantization runtime & `strata-dequant` CLI.
// Zen 5 AVX-512F/F16C fast paths, L1D/L2 software prefetching, hardened bounds checking, unaligned-safe loads,
// subnormal/non-finite handling, and IQ2 hard-block enforcement.
#include "strata/artifact/dequant.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__F16C__) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
#include <immintrin.h>
#endif

namespace strata::artifact {

enum class DequantStatus : int32_t {
    Ok = 0,
    NullPointer = 1,
    ZeroElements = 2,
    UnalignedElementCount = 3,
    BufferTooSmall = 4,
    UnsupportedType = 5,
    ForbiddenIq2 = 6,
    NonFiniteDetected = 7,
};

struct DequantSafeOptions {
    // All safety transforms are strictly opt-in default OFF so default mode is bit-exact (Delta-KLD = 0).
    bool flush_subnormals = false;
    bool sanitize_nonfinite = false;
    bool reject_nonfinite = false;
    bool block_iq2 = false;

    static DequantSafeOptions from_env() noexcept;
};

DequantSafeOptions DequantSafeOptions::from_env() noexcept {
    DequantSafeOptions opts;
    auto flag_on = [](const char* name) noexcept -> bool {
        const char* raw = std::getenv(name);
        return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
    };
    opts.flush_subnormals = flag_on("STRATA_DEQUANT_FLUSH_SUBNORMALS");
    opts.sanitize_nonfinite = flag_on("STRATA_DEQUANT_SANITIZE_NONFINITE");
    opts.reject_nonfinite = flag_on("STRATA_DEQUANT_REJECT_NONFINITE");
    opts.block_iq2 = flag_on("STRATA_DEQUANT_STRICT_IQ2_BLOCK");
    return opts;
}

// GGUF ggml_type IDs for IQ2 variants (strictly forbidden under Fixed-Baseline KLD policy).
bool is_gguf_type_iq2(int32_t ggml_type) noexcept {
    return ggml_type == 16 /* IQ2_XXS */ || ggml_type == 17 /* IQ2_XS */ || ggml_type == 22 /* IQ2_S */;
}

namespace {

inline void prefetch_l1(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#else
    (void) p;
#endif
}

inline void prefetch_l2(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 2);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T1);
#else
    (void) p;
#endif
}

inline uint32_t safe_read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline float apply_scalar_safety(float v, const DequantSafeOptions& opts, bool& had_nonfinite) noexcept {
    if (!std::isfinite(v)) {
        had_nonfinite = true;
        return opts.sanitize_nonfinite ? 0.0f : v;
    }
    if (opts.flush_subnormals && std::fpclassify(v) == FP_SUBNORMAL) {
        return 0.0f;
    }
    return v;
}

inline float safe_fp16_to_fp32_impl(uint16_t h, const DequantSafeOptions& opts, bool& had_nonfinite) noexcept {
    const uint32_t exp_bits = static_cast<uint32_t>(h) & 0x7C00u;
    if (exp_bits == 0x7C00u) {
        had_nonfinite = true;
        if (opts.sanitize_nonfinite) return 0.0f;
    } else if (exp_bits == 0u && (h & 0x03FFu) != 0u && opts.flush_subnormals) {
        return 0.0f;
    }
#if defined(__F16C__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return strata::fp16_to_fp32(h);
#endif
}

inline float safe_bf16_to_fp32_impl(uint16_t h, const DequantSafeOptions& opts, bool& had_nonfinite) noexcept {
    return apply_scalar_safety(strata::bf16_to_fp32(h), opts, had_nonfinite);
}

// Fast Zen 5 AVX-512F / AVX2 / unrolled Q2_0 block dequantizer using 4-entry LUT {-d, 0, +d, +2d}.
inline void dequant_block_q2_0_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                    bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(strata::read_u16(block), opts, had_nonfinite);
    const uint8_t* qs = block + 2;
#if defined(__AVX512F__)
    const __m512 vlut = _mm512_broadcast_f32x4(_mm_setr_ps(-d, 0.0f, d, 2.0f * d));
    const __m512i mask3 = _mm512_set1_epi32(0x03);
    const __m512i shifts = _mm512_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6);
    const __m512i q32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs)));
    const __m512i step4 = _mm512_set1_epi32(4);
    __m512i idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    for (int g = 0; g < 4; ++g) {
        const __m512i bytes = _mm512_permutexvar_epi32(idx, q32);
        const __m512i codes = _mm512_and_si512(_mm512_srlv_epi32(bytes, shifts), mask3);
        _mm512_storeu_ps(out + g * 16, _mm512_permutexvar_ps(codes, vlut));
        idx = _mm512_add_epi32(idx, step4);
    }
#elif defined(__AVX2__)
    const __m256 vlut = _mm256_setr_ps(-d, 0.0f, d, 2.0f * d, -d, 0.0f, d, 2.0f * d);
    const __m256i mask3 = _mm256_set1_epi32(0x03);
    const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    for (int g = 0; g < 8; ++g) {
        const int b0 = qs[g * 2 + 0];
        const int b1 = qs[g * 2 + 1];
        const __m256i bytes = _mm256_setr_epi32(b0, b0, b0, b0, b1, b1, b1, b1);
        const __m256i codes = _mm256_and_si256(_mm256_srlv_epi32(bytes, shifts), mask3);
        _mm256_storeu_ps(out + g * 8, _mm256_permutevar8x32_ps(vlut, codes));
    }
#else
    const float lut[4] = {-d, 0.0f, d, 2.0f * d};
    for (int i = 0; i < 16; ++i) {
        const uint8_t packed = qs[i];
        float* y = out + i * 4;
        y[0] = lut[(packed >> 0u) & 0x03u];
        y[1] = lut[(packed >> 2u) & 0x03u];
        y[2] = lut[(packed >> 4u) & 0x03u];
        y[3] = lut[(packed >> 6u) & 0x03u];
    }
#endif
}

// Fast Zen 5 AVX-512F / AVX2 / unrolled Q4_0 block dequantizer.
inline void dequant_block_q4_0_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                    bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(strata::read_u16(block), opts, had_nonfinite);
    const uint8_t* qs = block + 2;
#if defined(__AVX512F__)
    const __m512 vd = _mm512_set1_ps(d);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bias8 = _mm512_set1_epi32(8);
    const __m512i q32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs)));
    const __m512i lo = _mm512_sub_epi32(_mm512_and_si512(q32, mask0f), bias8);
    const __m512i hi = _mm512_sub_epi32(_mm512_srli_epi32(q32, 4), bias8);
    _mm512_storeu_ps(out, _mm512_mul_ps(_mm512_cvtepi32_ps(lo), vd));
    _mm512_storeu_ps(out + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(hi), vd));
#elif defined(__AVX2__)
    const __m256 vd = _mm256_set1_ps(d);
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i bias8 = _mm256_set1_epi32(8);
    const __m256i q0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs)));
    const __m256i q1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8)));
    _mm256_storeu_ps(out, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(q0, mask0f), bias8)), vd));
    _mm256_storeu_ps(out + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(q1, mask0f), bias8)), vd));
    _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(q0, 4), bias8)), vd));
    _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(q1, 4), bias8)), vd));
#else
    for (int j = 0; j < 16; j += 4) {
        const uint8_t b0 = qs[j + 0], b1 = qs[j + 1], b2 = qs[j + 2], b3 = qs[j + 3];
        out[j + 0] = static_cast<float>(static_cast<int>(b0 & 0x0Fu) - 8) * d;
        out[j + 1] = static_cast<float>(static_cast<int>(b1 & 0x0Fu) - 8) * d;
        out[j + 2] = static_cast<float>(static_cast<int>(b2 & 0x0Fu) - 8) * d;
        out[j + 3] = static_cast<float>(static_cast<int>(b3 & 0x0Fu) - 8) * d;
        out[j + 16] = static_cast<float>(static_cast<int>(b0 >> 4u) - 8) * d;
        out[j + 17] = static_cast<float>(static_cast<int>(b1 >> 4u) - 8) * d;
        out[j + 18] = static_cast<float>(static_cast<int>(b2 >> 4u) - 8) * d;
        out[j + 19] = static_cast<float>(static_cast<int>(b3 >> 4u) - 8) * d;
    }
#endif
}

// Fast Zen 5 AVX-512F / AVX2 / unrolled Q8_0 block dequantizer.
inline void dequant_block_q8_0_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                    bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(strata::read_u16(block), opts, had_nonfinite);
    const uint8_t* qs = block + 2;
#if defined(__AVX512F__)
    const __m512 vd = _mm512_set1_ps(d);
    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16));
    _mm512_storeu_ps(out, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vd));
    _mm512_storeu_ps(out + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vd));
#elif defined(__AVX2__)
    const __m256 vd = _mm256_set1_ps(d);
    for (int g = 0; g < 32; g += 8) {
        const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + g));
        _mm256_storeu_ps(out + g, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), vd));
    }
#else
    for (int j = 0; j < 32; j += 4) {
        out[j + 0] = static_cast<float>(static_cast<int8_t>(qs[j + 0])) * d;
        out[j + 1] = static_cast<float>(static_cast<int8_t>(qs[j + 1])) * d;
        out[j + 2] = static_cast<float>(static_cast<int8_t>(qs[j + 2])) * d;
        out[j + 3] = static_cast<float>(static_cast<int8_t>(qs[j + 3])) * d;
    }
#endif
}

// Unified AVX-512F / AVX2 / scalar Q5_0 (HasMin=false) and Q5_1 (HasMin=true) block dequantizer.
template <bool HasMin>
inline void dequant_block_q5_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                  bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(strata::read_u16(block), opts, had_nonfinite);
    const float m = HasMin ? safe_fp16_to_fp32_impl(strata::read_u16(block + 2), opts, had_nonfinite) : 0.0f;
    const uint32_t h = safe_read_u32_le(block + (HasMin ? 4 : 2));
    const uint8_t* qs = block + (HasMin ? 8 : 6);
#if defined(__AVX512F__)
    const __m512 vd = _mm512_set1_ps(d);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bit4 = _mm512_set1_epi32(16);
    const __m512i q32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs)));
    const __m512i lo4 = _mm512_and_si512(q32, mask0f);
    const __m512i hi4 = _mm512_srli_epi32(q32, 4);
    if constexpr (HasMin) {
        const __m512i x_lo = _mm512_mask_or_epi32(lo4, static_cast<__mmask16>(h & 0xFFFFu), lo4, bit4);
        const __m512i x_hi = _mm512_mask_or_epi32(hi4, static_cast<__mmask16>(h >> 16), hi4, bit4);
        const __m512 vm = _mm512_set1_ps(m);
        _mm512_storeu_ps(out, _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(x_lo), vd), vm));
        _mm512_storeu_ps(out + 16, _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(x_hi), vd), vm));
    } else {
        // High-bit 1: (lo4 | 16) - 16 == lo4; high-bit 0: lo4 - 16 (single masked sub, bit-exact).
        const __m512i x_lo = _mm512_mask_sub_epi32(lo4, static_cast<__mmask16>(~(h & 0xFFFFu)), lo4, bit4);
        const __m512i x_hi = _mm512_mask_sub_epi32(hi4, static_cast<__mmask16>(~(h >> 16)), hi4, bit4);
        _mm512_storeu_ps(out, _mm512_mul_ps(_mm512_cvtepi32_ps(x_lo), vd));
        _mm512_storeu_ps(out + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(x_hi), vd));
    }
#elif defined(__AVX2__)
    const __m256 vd = _mm256_set1_ps(d);
    const __m256 vm = _mm256_set1_ps(m);
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i mask1 = _mm256_set1_epi32(1);
    const __m256i bias16 = _mm256_set1_epi32(16);
    const __m256i sh0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i sh8 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i vh_lo = _mm256_set1_epi32(static_cast<int>(h));
    const __m256i vh_hi = _mm256_set1_epi32(static_cast<int>(h >> 16));
    const __m256i q0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs)));
    const __m256i q1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8)));
    auto emit8 = [&](float* dst8, __m256i nib, __m256i vh, __m256i sh) noexcept {
        const __m256i b = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(vh, sh), mask1), 4);
        __m256i x = _mm256_or_si256(nib, b);
        if constexpr (HasMin) {
            _mm256_storeu_ps(dst8, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(x), vd), vm));
        } else {
            _mm256_storeu_ps(dst8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(x, bias16)), vd));
        }
    };
    emit8(out, _mm256_and_si256(q0, mask0f), vh_lo, sh0);
    emit8(out + 8, _mm256_and_si256(q1, mask0f), vh_lo, sh8);
    emit8(out + 16, _mm256_srli_epi32(q0, 4), vh_hi, sh0);
    emit8(out + 24, _mm256_srli_epi32(q1, 4), vh_hi, sh8);
#else
    for (int j = 0; j < 16; ++j) {
        const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((h >> static_cast<unsigned>(j)) & 1u) << 4u);
        const int x1 = static_cast<int>(qs[j] >> 4u) | static_cast<int>(((h >> static_cast<unsigned>(j + 16)) & 1u) << 4u);
        if constexpr (HasMin) {
            out[j] = static_cast<float>(x0) * d + m;
            out[j + 16] = static_cast<float>(x1) * d + m;
        } else {
            out[j] = static_cast<float>(x0 - 16) * d;
            out[j + 16] = static_cast<float>(x1 - 16) * d;
        }
    }
#endif
}

// Fast Zen 5 AVX-512F / AVX2 / safe-scalar IQ4_NL block dequantizer.
inline void dequant_block_iq4_nl_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                      bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(strata::read_u16(block), opts, had_nonfinite);
#if defined(__AVX512F__)
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strata::kvalues_iq4nl));
    const __m128i mask128 = _mm_set1_epi8(0x0F);
    const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2));
    const __m128i lo_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(codes, mask128));
    const __m128i hi_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(codes, 4), mask128));
    const __m512 scale = _mm512_set1_ps(d);
    _mm512_storeu_ps(out, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8))));
    _mm512_storeu_ps(out + 16, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8))));
#elif defined(__AVX2__)
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(strata::kvalues_iq4nl)));
    const __m256i mask256 = _mm256_set1_epi8(0x0F);
    const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2));
    const __m256i idx = _mm256_and_si256(
        _mm256_inserti128_si256(_mm256_castsi128_si256(codes), _mm_srli_epi16(codes, 4), 1), mask256);
    const __m256i vals = _mm256_shuffle_epi8(lut256, idx);
    const __m128i lo_i8 = _mm256_castsi256_si128(vals);
    const __m128i hi_i8 = _mm256_extracti128_si256(vals, 1);
    const __m256 scale = _mm256_set1_ps(d);
    _mm256_storeu_ps(out, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8))));
    _mm256_storeu_ps(out + 8, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)))));
    _mm256_storeu_ps(out + 16, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8))));
    _mm256_storeu_ps(out + 24, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)))));
#else
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = d * static_cast<float>(strata::kvalues_iq4nl[qs[j] & 0x0Fu]);
        out[j + 16] = d * static_cast<float>(strata::kvalues_iq4nl[qs[j] >> 4u]);
    }
#endif
}

// Fast Zen 5 AVX-512F / AVX2 / safe-scalar Q4_K super-block dequantizer (256 elems, 144 bytes).
inline void dequant_block_q4_K_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                    bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(strata::read_u16(block), opts, had_nonfinite);
    const float mn = safe_fp16_to_fp32_impl(strata::read_u16(block + 2), opts, had_nonfinite);
    const uint8_t* scales = block + 4;
    const uint8_t* q = block + 16;
    float* y = out;
    int is = 0;
#if defined(__AVX512F__)
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        strata::get_scale_min_k4(is + 0, scales, sc, m);
        const __m512 vd1 = _mm512_set1_ps(d * static_cast<float>(sc));
        const __m512 vm1 = _mm512_set1_ps(mn * static_cast<float>(m));
        strata::get_scale_min_k4(is + 1, scales, sc, m);
        const __m512 vd2 = _mm512_set1_ps(d * static_cast<float>(sc));
        const __m512 vm2 = _mm512_set1_ps(mn * static_cast<float>(m));
        const __m512i q0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q)));
        const __m512i q1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16)));
        _mm512_storeu_ps(y + 0,  _mm512_sub_ps(_mm512_mul_ps(vd1, _mm512_cvtepi32_ps(_mm512_and_si512(q0, mask0f))), vm1));
        _mm512_storeu_ps(y + 16, _mm512_sub_ps(_mm512_mul_ps(vd1, _mm512_cvtepi32_ps(_mm512_and_si512(q1, mask0f))), vm1));
        _mm512_storeu_ps(y + 32, _mm512_sub_ps(_mm512_mul_ps(vd2, _mm512_cvtepi32_ps(_mm512_srli_epi32(q0, 4))), vm2));
        _mm512_storeu_ps(y + 48, _mm512_sub_ps(_mm512_mul_ps(vd2, _mm512_cvtepi32_ps(_mm512_srli_epi32(q1, 4))), vm2));
        y += 64;
        q += 32;
        is += 2;
    }
#elif defined(__AVX2__)
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        strata::get_scale_min_k4(is + 0, scales, sc, m);
        const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc));
        const __m256 vm1 = _mm256_set1_ps(mn * static_cast<float>(m));
        strata::get_scale_min_k4(is + 1, scales, sc, m);
        const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc));
        const __m256 vm2 = _mm256_set1_ps(mn * static_cast<float>(m));
        for (int l = 0; l < 32; l += 8) {
            const __m256i q8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + l)));
            _mm256_storeu_ps(y + l,      _mm256_sub_ps(_mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_and_si256(q8, mask0f))), vm1));
            _mm256_storeu_ps(y + 32 + l, _mm256_sub_ps(_mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_srli_epi32(q8, 4))), vm2));
        }
        y += 64;
        q += 32;
        is += 2;
    }
#else
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        strata::get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * static_cast<float>(sc), m1 = mn * static_cast<float>(m);
        strata::get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * static_cast<float>(sc), m2 = mn * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) y[l] = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
        for (int l = 0; l < 32; ++l) y[32 + l] = d2 * static_cast<float>(q[l] >> 4u) - m2;
        y += 64;
        q += 32;
        is += 2;
    }
#endif
}

// Fast Zen 5 AVX-512F / AVX2 / safe-scalar Q5_K super-block dequantizer (256 elems, 176 bytes).
inline void dequant_block_q5_K_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                    bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(strata::read_u16(block), opts, had_nonfinite);
    const float mn = safe_fp16_to_fp32_impl(strata::read_u16(block + 2), opts, had_nonfinite);
    const uint8_t* scales = block + 4;
    const uint8_t* qh = block + 16;
    const uint8_t* ql = block + 48;
    float* y = out;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
#if defined(__AVX512F__)
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bit4 = _mm512_set1_epi32(16);
    const __m512i qh0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh)));
    const __m512i qh1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 16)));
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        strata::get_scale_min_k4(is + 0, scales, sc, m);
        const __m512 vd1 = _mm512_set1_ps(d * static_cast<float>(sc));
        const __m512 vm1 = _mm512_set1_ps(mn * static_cast<float>(m));
        strata::get_scale_min_k4(is + 1, scales, sc, m);
        const __m512 vd2 = _mm512_set1_ps(d * static_cast<float>(sc));
        const __m512 vm2 = _mm512_set1_ps(mn * static_cast<float>(m));
        const __m512i vu1 = _mm512_set1_epi32(static_cast<int>(u1));
        const __m512i vu2 = _mm512_set1_epi32(static_cast<int>(u2));
        const __m512i q0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ql)));
        const __m512i q1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 16)));
        const __m512i lo0 = _mm512_and_si512(q0, mask0f);
        const __m512i lo1 = _mm512_and_si512(q1, mask0f);
        const __m512i hi0 = _mm512_srli_epi32(q0, 4);
        const __m512i hi1 = _mm512_srli_epi32(q1, 4);
        const __m512i x0 = _mm512_mask_or_epi32(lo0, _mm512_test_epi32_mask(qh0, vu1), lo0, bit4);
        const __m512i x1 = _mm512_mask_or_epi32(lo1, _mm512_test_epi32_mask(qh1, vu1), lo1, bit4);
        const __m512i x2 = _mm512_mask_or_epi32(hi0, _mm512_test_epi32_mask(qh0, vu2), hi0, bit4);
        const __m512i x3 = _mm512_mask_or_epi32(hi1, _mm512_test_epi32_mask(qh1, vu2), hi1, bit4);
        _mm512_storeu_ps(y + 0,  _mm512_sub_ps(_mm512_mul_ps(vd1, _mm512_cvtepi32_ps(x0)), vm1));
        _mm512_storeu_ps(y + 16, _mm512_sub_ps(_mm512_mul_ps(vd1, _mm512_cvtepi32_ps(x1)), vm1));
        _mm512_storeu_ps(y + 32, _mm512_sub_ps(_mm512_mul_ps(vd2, _mm512_cvtepi32_ps(x2)), vm2));
        _mm512_storeu_ps(y + 48, _mm512_sub_ps(_mm512_mul_ps(vd2, _mm512_cvtepi32_ps(x3)), vm2));
        y += 64;
        ql += 32;
        is += 2;
        u1 = static_cast<uint8_t>(u1 << 2u);
        u2 = static_cast<uint8_t>(u2 << 2u);
    }
#elif defined(__AVX2__)
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i bit4 = _mm256_set1_epi32(16);
    const __m256i vzero = _mm256_setzero_si256();
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        strata::get_scale_min_k4(is + 0, scales, sc, m);
        const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc));
        const __m256 vm1 = _mm256_set1_ps(mn * static_cast<float>(m));
        strata::get_scale_min_k4(is + 1, scales, sc, m);
        const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc));
        const __m256 vm2 = _mm256_set1_ps(mn * static_cast<float>(m));
        const __m256i vu1 = _mm256_set1_epi32(static_cast<int>(u1));
        const __m256i vu2 = _mm256_set1_epi32(static_cast<int>(u2));
        for (int l = 0; l < 32; l += 8) {
            const __m256i q8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + l)));
            const __m256i h8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh + l)));
            const __m256i hb1 = _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(h8, vu1), vzero), bit4);
            const __m256i hb2 = _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(h8, vu2), vzero), bit4);
            const __m256i x0 = _mm256_or_si256(_mm256_and_si256(q8, mask0f), hb1);
            const __m256i x1 = _mm256_or_si256(_mm256_srli_epi32(q8, 4), hb2);
            _mm256_storeu_ps(y + l,      _mm256_sub_ps(_mm256_mul_ps(vd1, _mm256_cvtepi32_ps(x0)), vm1));
            _mm256_storeu_ps(y + 32 + l, _mm256_sub_ps(_mm256_mul_ps(vd2, _mm256_cvtepi32_ps(x1)), vm2));
        }
        y += 64;
        ql += 32;
        is += 2;
        u1 = static_cast<uint8_t>(u1 << 2u);
        u2 = static_cast<uint8_t>(u2 << 2u);
    }
#else
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        strata::get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * static_cast<float>(sc), m1 = mn * static_cast<float>(m);
        strata::get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * static_cast<float>(sc), m2 = mn * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) y[l] = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - m1;
        for (int l = 0; l < 32; ++l) y[32 + l] = d2 * static_cast<float>((ql[l] >> 4u) + ((qh[l] & u2) ? 16u : 0u)) - m2;
        y += 64;
        ql += 32;
        is += 2;
        u1 = static_cast<uint8_t>(u1 << 2u);
        u2 = static_cast<uint8_t>(u2 << 2u);
    }
#endif
}

// Fast Zen 5 AVX-512F / AVX2 / safe-scalar Q6_K super-block dequantizer (256 elems, 210 bytes).
inline void dequant_block_q6_K_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                    bool& had_nonfinite) noexcept {
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
    const float d = safe_fp16_to_fp32_impl(strata::read_u16(block + 208), opts, had_nonfinite);
    float* y = out;
#if defined(__AVX512F__)
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i mask03 = _mm512_set1_epi32(0x03);
    const __m512i bias32 = _mm512_set1_epi32(32);
    for (int n = 0; n < 256; n += 128) {
        for (int is = 0; is < 2; ++is) {
            const int off = is * 16;
            const __m512i l0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + off)));
            const __m512i l1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + off + 32)));
            const __m512i h0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + off)));
            const __m512i q1 = _mm512_sub_epi32(_mm512_or_si512(_mm512_and_si512(l0, mask0f), _mm512_slli_epi32(_mm512_and_si512(h0, mask03), 4)), bias32);
            const __m512i q2 = _mm512_sub_epi32(_mm512_or_si512(_mm512_and_si512(l1, mask0f), _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(h0, 2), mask03), 4)), bias32);
            const __m512i q3 = _mm512_sub_epi32(_mm512_or_si512(_mm512_srli_epi32(l0, 4),     _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(h0, 4), mask03), 4)), bias32);
            const __m512i q4 = _mm512_sub_epi32(_mm512_or_si512(_mm512_srli_epi32(l1, 4),     _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(h0, 6), mask03), 4)), bias32);
            const __m512 s0 = _mm512_set1_ps(d * static_cast<float>(sc[is + 0]));
            const __m512 s2 = _mm512_set1_ps(d * static_cast<float>(sc[is + 2]));
            const __m512 s4 = _mm512_set1_ps(d * static_cast<float>(sc[is + 4]));
            const __m512 s6 = _mm512_set1_ps(d * static_cast<float>(sc[is + 6]));
            _mm512_storeu_ps(y + off + 0,  _mm512_mul_ps(s0, _mm512_cvtepi32_ps(q1)));
            _mm512_storeu_ps(y + off + 32, _mm512_mul_ps(s2, _mm512_cvtepi32_ps(q2)));
            _mm512_storeu_ps(y + off + 64, _mm512_mul_ps(s4, _mm512_cvtepi32_ps(q3)));
            _mm512_storeu_ps(y + off + 96, _mm512_mul_ps(s6, _mm512_cvtepi32_ps(q4)));
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
#elif defined(__AVX2__)
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i mask03 = _mm256_set1_epi32(0x03);
    const __m256i bias32 = _mm256_set1_epi32(32);
    for (int n = 0; n < 256; n += 128) {
        for (int is = 0; is < 2; ++is) {
            const __m256 s0 = _mm256_set1_ps(d * static_cast<float>(sc[is + 0]));
            const __m256 s2 = _mm256_set1_ps(d * static_cast<float>(sc[is + 2]));
            const __m256 s4 = _mm256_set1_ps(d * static_cast<float>(sc[is + 4]));
            const __m256 s6 = _mm256_set1_ps(d * static_cast<float>(sc[is + 6]));
            for (int sub = 0; sub < 16; sub += 8) {
                const int off = is * 16 + sub;
                const __m256i l0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + off)));
                const __m256i l1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + off + 32)));
                const __m256i h0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh + off)));
                const __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(l0, mask0f), _mm256_slli_epi32(_mm256_and_si256(h0, mask03), 4)), bias32);
                const __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(l1, mask0f), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h0, 2), mask03), 4)), bias32);
                const __m256i q3 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(l0, 4),     _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h0, 4), mask03), 4)), bias32);
                const __m256i q4 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(l1, 4),     _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h0, 6), mask03), 4)), bias32);
                _mm256_storeu_ps(y + off + 0,  _mm256_mul_ps(s0, _mm256_cvtepi32_ps(q1)));
                _mm256_storeu_ps(y + off + 32, _mm256_mul_ps(s2, _mm256_cvtepi32_ps(q2)));
                _mm256_storeu_ps(y + off + 64, _mm256_mul_ps(s4, _mm256_cvtepi32_ps(q3)));
                _mm256_storeu_ps(y + off + 96, _mm256_mul_ps(s6, _mm256_cvtepi32_ps(q4)));
            }
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
#else
    for (int n = 0; n < 256; n += 128) {
        for (int is = 0; is < 2; ++is) {
            const float s0 = d * static_cast<float>(sc[is + 0]);
            const float s2 = d * static_cast<float>(sc[is + 2]);
            const float s4 = d * static_cast<float>(sc[is + 4]);
            const float s6 = d * static_cast<float>(sc[is + 6]);
            for (int k = 0; k < 16; ++k) {
                const int l = is * 16 + k;
                const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0u) & 3u) << 4u)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2u) & 3u) << 4u)) - 32;
                const int q3 = static_cast<int>((ql[l + 0] >> 4u) | (((qh[l] >> 4u) & 3u) << 4u)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4u) | (((qh[l] >> 6u) & 3u) << 4u)) - 32;
                y[l + 0] = s0 * static_cast<float>(q1);
                y[l + 32] = s2 * static_cast<float>(q2);
                y[l + 64] = s4 * static_cast<float>(q3);
                y[l + 96] = s6 * static_cast<float>(q4);
            }
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
#endif
}

// Fast Zen 5 AVX-512F / AVX2 / safe-scalar IQ4_XS super-block dequantizer (256 elems, 136 bytes).
inline void dequant_block_iq4_xs_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                      bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(strata::read_u16(block), opts, had_nonfinite);
    const uint16_t scales_h = strata::read_u16(block + 2);
    const uint8_t* scales_l = block + 4;
    const uint8_t* qs = block + 8;
    float* y = out;
#if defined(__AVX512F__)
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strata::kvalues_iq4nl));
    const __m128i mask128 = _mm_set1_epi8(0x0F);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i lo_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(codes, mask128));
        const __m128i hi_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(codes, 4), mask128));
        const __m512 scale = _mm512_set1_ps(dl);
        _mm512_storeu_ps(y,      _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8))));
        _mm512_storeu_ps(y + 16, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8))));
        y += 32;
        qs += 16;
    }
#elif defined(__AVX2__)
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(strata::kvalues_iq4nl)));
    const __m256i mask256 = _mm256_set1_epi8(0x0F);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m256i idx = _mm256_and_si256(
            _mm256_inserti128_si256(_mm256_castsi128_si256(codes), _mm_srli_epi16(codes, 4), 1), mask256);
        const __m256i vals = _mm256_shuffle_epi8(lut256, idx);
        const __m128i lo_i8 = _mm256_castsi256_si128(vals);
        const __m128i hi_i8 = _mm256_extracti128_si256(vals, 1);
        const __m256 scale = _mm256_set1_ps(dl);
        _mm256_storeu_ps(y,      _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8))));
        _mm256_storeu_ps(y + 8,  _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)))));
        _mm256_storeu_ps(y + 16, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8))));
        _mm256_storeu_ps(y + 24, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)))));
        y += 32;
        qs += 16;
    }
#else
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * static_cast<float>(strata::kvalues_iq4nl[qs[j] & 0x0Fu]);
            y[j + 16] = dl * static_cast<float>(strata::kvalues_iq4nl[qs[j] >> 4u]);
        }
        y += 32;
        qs += 16;
    }
#endif
}

template <size_t BlockBytes, size_t BlockElems, size_t L2Dist, typename Fn>
inline void dequant_blocks(const uint8_t* src, float* dst, size_t nblocks, Fn&& fn) noexcept {
    const uint8_t* sp = src;
    float* dp = dst;
    const size_t l1_limit = (nblocks > 2u) ? (nblocks - 2u) : 0u;
    const size_t l2_limit = (nblocks > L2Dist) ? (nblocks - L2Dist) : 0u;
    for (size_t b = 0; b < nblocks; ++b, sp += BlockBytes, dp += BlockElems) {
        if (b < l1_limit) {
            const uint8_t* p1 = sp + 2 * BlockBytes;
            prefetch_l1(p1);
            if constexpr (BlockBytes > 64u)  prefetch_l1(p1 + 64u);
            if constexpr (BlockBytes > 128u) prefetch_l1(p1 + 128u);
            if constexpr (BlockBytes > 192u) prefetch_l1(p1 + 192u);
        }
        if (b < l2_limit) {
            const uint8_t* p2 = sp + L2Dist * BlockBytes;
            prefetch_l2(p2);
            if constexpr (BlockBytes > 64u)  prefetch_l2(p2 + 64u);
            if constexpr (BlockBytes > 128u) prefetch_l2(p2 + 128u);
        }
        fn(sp, dp);
    }
}

struct BlockGeom {
    size_t elems;
    size_t bytes;
};

inline bool lookup_block_geom(int32_t ggml_type, BlockGeom& g) noexcept {
    switch (ggml_type) {
        case 0:  g = {1, 4};     return true;  // F32
        case 1:  g = {1, 2};     return true;  // F16
        case 2:  g = {32, 18};   return true;  // Q4_0
        case 6:  g = {32, 22};   return true;  // Q5_0
        case 7:  g = {32, 24};   return true;  // Q5_1
        case 8:  g = {32, 34};   return true;  // Q8_0
        case 11: g = {256, 110}; return true;  // Q3_K
        case 12: g = {256, 144}; return true;  // Q4_K
        case 13: g = {256, 176}; return true;  // Q5_K
        case 14: g = {256, 210}; return true;  // Q6_K
        case 20: g = {32, 18};   return true;  // IQ4_NL
        case 23: g = {256, 136}; return true;  // IQ4_XS
        case 30: g = {1, 2};     return true;  // BF16
        case 42: g = {64, 18};   return true;  // Q2_0
        default: return false;
    }
}

}  // namespace

float safe_fp16_to_fp32(uint16_t h, const DequantSafeOptions& opts, bool* had_nonfinite_out) noexcept {
    bool nonfinite = false;
    const float v = safe_fp16_to_fp32_impl(h, opts, nonfinite);
    if (had_nonfinite_out != nullptr) *had_nonfinite_out = nonfinite;
    return v;
}

float safe_bf16_to_fp32(uint16_t h, const DequantSafeOptions& opts, bool* had_nonfinite_out) noexcept {
    bool nonfinite = false;
    const float v = safe_bf16_to_fp32_impl(h, opts, nonfinite);
    if (had_nonfinite_out != nullptr) *had_nonfinite_out = nonfinite;
    return v;
}

DequantStatus dequantize_row_safe(int32_t ggml_type,
                                  const uint8_t* src,
                                  size_t src_bytes,
                                  float* dst,
                                  size_t dst_elems,
                                  const DequantSafeOptions& opts) noexcept {
    if (opts.block_iq2 && is_gguf_type_iq2(ggml_type)) {
        return DequantStatus::ForbiddenIq2;
    }
    if (src == nullptr || dst == nullptr) {
        return DequantStatus::NullPointer;
    }
    if (dst_elems == 0) {
        return DequantStatus::ZeroElements;
    }

    BlockGeom geom{0, 0};
    if (!lookup_block_geom(ggml_type, geom)) {
        return is_gguf_type_iq2(ggml_type) ? DequantStatus::ForbiddenIq2 : DequantStatus::UnsupportedType;
    }
    if ((dst_elems % geom.elems) != 0) {
        return DequantStatus::UnalignedElementCount;
    }

    const size_t nblocks = dst_elems / geom.elems;
    // Overflow-safe byte-bound verification (never wraps `nblocks * geom.bytes`).
    if (nblocks > src_bytes / geom.bytes) {
        return DequantStatus::BufferTooSmall;
    }

    bool had_nonfinite = false;
    bool need_post_scan = opts.flush_subnormals || opts.sanitize_nonfinite || opts.reject_nonfinite;

    switch (ggml_type) {
        case 0:  // F32
            std::memcpy(dst, src, dst_elems * sizeof(float));
            break;
        case 1: {  // F16
            size_t i = 0;
#if defined(__AVX512F__) && defined(__F16C__)
            if (!need_post_scan) {
                for (; i + 16 <= dst_elems; i += 16) {
                    if (i + 64 < dst_elems) prefetch_l1(src + (i + 64) * 2);
                    const __m256i h16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 2));
                    _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(h16));
                }
            }
#elif defined(__AVX2__) && defined(__F16C__)
            if (!need_post_scan) {
                for (; i + 8 <= dst_elems; i += 8) {
                    if (i + 64 < dst_elems) prefetch_l1(src + (i + 64) * 2);
                    const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
                    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h8));
                }
            }
#endif
            for (; i < dst_elems; ++i) {
                dst[i] = safe_fp16_to_fp32_impl(strata::read_u16(src + i * 2), opts, had_nonfinite);
            }
            need_post_scan = false;  // Already checked per element in scalar path.
            break;
        }
        case 30: {  // BF16
            size_t i = 0;
#if defined(__AVX512F__)
            if (!need_post_scan) {
                for (; i + 16 <= dst_elems; i += 16) {
                    if (i + 64 < dst_elems) prefetch_l1(src + (i + 64) * 2);
                    const __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 2));
                    const __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
                    _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(u32));
                }
            }
#elif defined(__AVX2__)
            if (!need_post_scan) {
                for (; i + 8 <= dst_elems; i += 8) {
                    if (i + 64 < dst_elems) prefetch_l1(src + (i + 64) * 2);
                    const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
                    const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
                    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u32));
                }
            }
#endif
            for (; i < dst_elems; ++i) {
                dst[i] = safe_bf16_to_fp32_impl(strata::read_u16(src + i * 2), opts, had_nonfinite);
            }
            need_post_scan = false;  // Already checked per element in scalar path.
            break;
        }
        case 42:  // Q2_0
            dequant_blocks<18, 64, 8>(src, dst, nblocks, [&](const uint8_t* s, float* d) {
                dequant_block_q2_0_fast(s, d, opts, had_nonfinite);
            });
            break;
        case 2:   // Q4_0
            dequant_blocks<18, 32, 8>(src, dst, nblocks, [&](const uint8_t* s, float* d) {
                dequant_block_q4_0_fast(s, d, opts, had_nonfinite);
            });
            break;
        case 6:   // Q5_0
            dequant_blocks<22, 32, 8>(src, dst, nblocks, [&](const uint8_t* s, float* d) {
                dequant_block_q5_fast<false>(s, d, opts, had_nonfinite);
            });
            break;
        case 7:   // Q5_1
            dequant_blocks<24, 32, 8>(src, dst, nblocks, [&](const uint8_t* s, float* d) {
                dequant_block_q5_fast<true>(s, d, opts, had_nonfinite);
            });
            break;
        case 8:   // Q8_0
            dequant_blocks<34, 32, 8>(src, dst, nblocks, [&](const uint8_t* s, float* d) {
                dequant_block_q8_0_fast(s, d, opts, had_nonfinite);
            });
            break;
        case 11:  // Q3_K
            dequant_blocks<110, 256, 6>(src, dst, nblocks, strata::dequantize_q3_K);
            break;
        case 12:  // Q4_K
            dequant_blocks<144, 256, 6>(src, dst, nblocks, [&](const uint8_t* s, float* d) {
                dequant_block_q4_K_fast(s, d, opts, had_nonfinite);
            });
            break;
        case 13:  // Q5_K
            dequant_blocks<176, 256, 6>(src, dst, nblocks, [&](const uint8_t* s, float* d) {
                dequant_block_q5_K_fast(s, d, opts, had_nonfinite);
            });
            break;
        case 14:  // Q6_K
            dequant_blocks<210, 256, 6>(src, dst, nblocks, [&](const uint8_t* s, float* d) {
                dequant_block_q6_K_fast(s, d, opts, had_nonfinite);
            });
            break;
        case 20:  // IQ4_NL
            dequant_blocks<18, 32, 8>(src, dst, nblocks, [&](const uint8_t* s, float* d) {
                dequant_block_iq4_nl_fast(s, d, opts, had_nonfinite);
            });
            break;
        case 23:  // IQ4_XS
            dequant_blocks<136, 256, 6>(src, dst, nblocks, [&](const uint8_t* s, float* d) {
                dequant_block_iq4_xs_fast(s, d, opts, had_nonfinite);
            });
            break;
        default:
            return DequantStatus::UnsupportedType;
    }

    if (need_post_scan) {
        for (size_t i = 0; i < dst_elems; ++i) {
            dst[i] = apply_scalar_safety(dst[i], opts, had_nonfinite);
        }
    }
    if (opts.reject_nonfinite && had_nonfinite) {
        return DequantStatus::NonFiniteDetected;
    }
    return DequantStatus::Ok;
}

}  // namespace strata::artifact

#ifdef STRATA_DEQUANT_SELFTEST
int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: dequant <file.gguf>\n");
        return 2;
    }
    try {
        strata::GgufFile g(argv[1]);
        const auto opts = strata::artifact::DequantSafeOptions::from_env();
        const uint64_t payload_bytes = (g.file_size() >= g.data_start()) ? (g.file_size() - g.data_start()) : 0u;
        auto avail_blocks = [&](const strata::TensorInfo& t, size_t bsz, size_t nel) -> uint64_t {
            if (t.offset > payload_bytes) return 0;
            const uint64_t max_by_file = (payload_bytes - t.offset) / bsz;
            const uint64_t by_elems = t.elements() / nel;
            return by_elems < max_by_file ? by_elems : max_by_file;
        };

        int checked = 0, bad = 0, iq2_violations = 0;
        for (const auto& t : g.tensors()) {
            if (strata::artifact::is_gguf_type_iq2(static_cast<int32_t>(t.type))) {
                ++iq2_violations;
                if (iq2_violations <= 4) {
                    std::printf("  IQ2_GATE_VIOLATION %s (type=%u): IQ2 is strictly forbidden\n",
                                t.name.c_str(), static_cast<unsigned>(t.type));
                }
            }
        }

        for (const auto& t : g.tensors()) {
            if (t.type != 42) continue;
            if (checked >= 8) break;
            const uint64_t nblocks=std::min<uint64_t>(avail_blocks(t,18,64),64);
            if(!nblocks) continue;
            const uint8_t* base=g.diagnostic_tensor_prefix(t,nblocks*18);
            for (uint64_t b = 0; b < nblocks && b < 64; ++b) {
                const uint8_t* blk = base + b * 18;
                float out[64];
                strata::dequantize_q2_0(blk, out);
                const float d = strata::fp16_to_fp32(strata::read_u16(blk));
                for (int j = 0; j < 64; ++j) {
                    const float v = out[j];
                    const bool ok = std::isfinite(v) && std::isfinite(d) &&
                                    ((v == -d) || (v == 0.0f) || (v == d) || (v == 2.0f * d));
                    if (!ok && ++bad < 4) {
                        std::printf("  VIOLATION %s block %llu elem %d: v=%g d=%g\n", t.name.c_str(),
                                    (unsigned long long) b, j, v, d);
                    }
                }
            }
            if (checked == 0) {
                double sum = 0, sumabs = 0;
                for (uint64_t b = 0; b < nblocks && b < 64; ++b) {
                    float out[64];
                    if (strata::artifact::dequantize_row_safe(42, base + b * 18, 18, out, 64, opts) !=
                        strata::artifact::DequantStatus::Ok) {
                        ++bad;
                        break;
                    }
                    for (float v : out) {
                        sum += v;
                        sumabs += std::fabs(v);
                    }
                }
                std::printf("  CHECKSUM %s sum=%.10g sumabs=%.10g\n", t.name.c_str(), sum, sumabs);
            }
            ++checked;
        }

        for (const auto& t : g.tensors()) {
            if (t.type != 6 && t.type != 20 && t.type != 14 && t.type != 12 && t.type != 13 && t.type != 11 &&
                t.type != 23)
                continue;
            int el = 0, by = 0;
            if (!strata::block_geometry(t.type, el, by) || el <= 0 || by <= 0) continue;
            const size_t nel = static_cast<size_t>(el), bsz = static_cast<size_t>(by);
            const uint64_t nb=std::min<uint64_t>(avail_blocks(t,bsz,nel),64);
            if(!nb) continue;
            const uint8_t* base=g.diagnostic_tensor_prefix(t,nb*bsz);
            double sum = 0, sumabs = 0;
            for (uint64_t b = 0; b < nb && b < 64; ++b) {
                float out[256];
                if (strata::artifact::dequantize_row_safe(static_cast<int32_t>(t.type), base + b * bsz, bsz, out, nel,
                                                          opts) != strata::artifact::DequantStatus::Ok) {
                    ++bad;
                    break;
                }
                for (size_t j = 0; j < nel; ++j) {
                    sum += out[j];
                    sumabs += std::fabs(out[j]);
                }
            }
            std::printf("  CHECKSUM %s %s sum=%.10g sumabs=%.10g\n", t.type_name(), t.name.c_str(), sum, sumabs);
            float f8[256];
            if (strata::artifact::dequantize_row_safe(static_cast<int32_t>(t.type), base, bsz, f8, nel, opts) ==
                strata::artifact::DequantStatus::Ok) {
                std::printf("  REF first8:");
                for (int j = 0; j < 8; ++j) std::printf(" %.6g", f8[j]);
                std::printf("\n");
            }
            if (t.type == 23) break;
        }

        const bool failed = (bad != 0) || (opts.block_iq2 && iq2_violations != 0);
        std::printf("%s\n  Q2_0 tensors spot-checked: %d\n  symbolic invariant violations: %d\n  IQ2 tensors found: %d -> %s\n",
                    argv[1], checked, bad, iq2_violations, failed ? "FAIL" : "PASS");
        return failed ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
}
#endif

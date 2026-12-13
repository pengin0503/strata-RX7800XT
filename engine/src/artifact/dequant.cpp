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
        return raw != nullptr && std::strcmp(raw, "1") == 0;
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

inline uint16_t safe_read_u16_le(const uint8_t* p) noexcept {
    // Alignment-safe little-endian 16-bit read (zero UB on unaligned buffers).
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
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
        if (opts.sanitize_nonfinite) return 0.0f;
        return v;
    }
    if (opts.flush_subnormals && std::fpclassify(v) == FP_SUBNORMAL) {
        return 0.0f;
    }
    return v;
}

inline float safe_fp16_to_fp32_impl(uint16_t h, const DequantSafeOptions& opts, bool& had_nonfinite) noexcept {
#if defined(__F16C__)
    const uint32_t exp_bits = static_cast<uint32_t>(h) & 0x7C00u;
    if (exp_bits == 0x7C00u) {
        had_nonfinite = true;
        if (opts.sanitize_nonfinite) return 0.0f;
    } else if (exp_bits == 0u && (h & 0x03FFu) != 0u && opts.flush_subnormals) {
        return 0.0f;
    }
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    const uint32_t sign = (static_cast<uint32_t>(h) >> 15u) & 1u;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    uint32_t man = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0u) {
        if (man == 0u) {
            f = sign << 31u;
        } else if (opts.flush_subnormals) {
            f = 0u;
        } else {
            exp = 127u - 15u + 1u;
            while ((man & 0x400u) == 0u) {
                man <<= 1u;
                --exp;
            }
            man &= 0x3FFu;
            f = (sign << 31u) | (exp << 23u) | (man << 13u);
        }
    } else if (exp == 31u) {
        had_nonfinite = true;
        if (opts.sanitize_nonfinite) {
            return 0.0f;
        }
        f = (sign << 31u) | 0x7F800000u | (man << 13u);
    } else {
        f = (sign << 31u) | ((exp - 15u + 127u) << 23u) | (man << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

inline float safe_bf16_to_fp32_impl(uint16_t h, const DequantSafeOptions& opts, bool& had_nonfinite) noexcept {
    const uint32_t f = static_cast<uint32_t>(h) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return apply_scalar_safety(out, opts, had_nonfinite);
}

// Fast Zen 5 AVX-512F / AVX2 / unrolled Q2_0 block dequantizer using 4-entry LUT {-d, 0, +d, +2d}.
inline void dequant_block_q2_0_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                    bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(safe_read_u16_le(block), opts, had_nonfinite);
    const uint8_t* qs = block + 2;
#if defined(__AVX512F__)
    alignas(64) const float lut16[16] = {
        -d, 0.0f, d, 2.0f * d, -d, 0.0f, d, 2.0f * d,
        -d, 0.0f, d, 2.0f * d, -d, 0.0f, d, 2.0f * d
    };
    const __m512 vlut = _mm512_load_ps(lut16);
    const __m512i mask3 = _mm512_set1_epi32(0x03);
    const __m512i shifts = _mm512_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6);
    const __m512i q32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs)));
    const __m512i step4 = _mm512_set1_epi32(4);
    __m512i idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    // Unpack 4 bytes -> 16 2-bit codes per ZMM store via single vpermd (4 iterations = 64 elements).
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
    const float d = safe_fp16_to_fp32_impl(safe_read_u16_le(block), opts, had_nonfinite);
    const uint8_t* qs = block + 2;
#if defined(__AVX512F__)
    const __m512 vd = _mm512_set1_ps(d);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bias8 = _mm512_set1_epi32(8);
    const __m128i q_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m512i q32 = _mm512_cvtepu8_epi32(q_bytes);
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
    const float d = safe_fp16_to_fp32_impl(safe_read_u16_le(block), opts, had_nonfinite);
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

// Fast Zen 5 AVX-512F / AVX2 / alignment-safe Q5_0 block dequantizer.
inline void dequant_block_q5_0_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                    bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(safe_read_u16_le(block), opts, had_nonfinite);
    const uint32_t h = safe_read_u32_le(block + 2);
    const uint8_t* qs = block + 6;
#if defined(__AVX512F__)
    const __m512 vd = _mm512_set1_ps(d);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bit4 = _mm512_set1_epi32(16);
    const __m128i q_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m512i q32 = _mm512_cvtepu8_epi32(q_bytes);
    const __m512i lo4 = _mm512_and_si512(q32, mask0f);
    const __m512i hi4 = _mm512_srli_epi32(q32, 4);
    const __m512i x_lo = _mm512_sub_epi32(_mm512_mask_or_epi32(lo4, static_cast<__mmask16>(h & 0xFFFFu), lo4, bit4), bit4);
    const __m512i x_hi = _mm512_sub_epi32(_mm512_mask_or_epi32(hi4, static_cast<__mmask16>(h >> 16), hi4, bit4), bit4);
    _mm512_storeu_ps(out, _mm512_mul_ps(_mm512_cvtepi32_ps(x_lo), vd));
    _mm512_storeu_ps(out + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(x_hi), vd));
#elif defined(__AVX2__)
    const __m256 vd = _mm256_set1_ps(d);
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i mask1 = _mm256_set1_epi32(1);
    const __m256i bias16 = _mm256_set1_epi32(16);
    const __m256i sh0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i sh8 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i vh_lo = _mm256_set1_epi32(static_cast<int>(h));
    const __m256i vh_hi = _mm256_set1_epi32(static_cast<int>(h >> 16));
    const __m256i q0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs)));
    const __m256i q1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8)));
    const __m256i b0 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(vh_lo, sh0), mask1), 4);
    const __m256i b1 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(vh_lo, sh8), mask1), 4);
    const __m256i b2 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(vh_hi, sh0), mask1), 4);
    const __m256i b3 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(vh_hi, sh8), mask1), 4);
    _mm256_storeu_ps(out, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(q0, mask0f), b0), bias16)), vd));
    _mm256_storeu_ps(out + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(q1, mask0f), b1), bias16)), vd));
    _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(q0, 4), b2), bias16)), vd));
    _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(q1, 4), b3), bias16)), vd));
#else
    for (int j = 0; j < 16; ++j) {
        const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((h >> static_cast<unsigned>(j)) & 1u) << 4u);
        const int x1 = static_cast<int>(qs[j] >> 4u) | static_cast<int>(((h >> static_cast<unsigned>(j + 16)) & 1u) << 4u);
        out[j] = static_cast<float>(x0 - 16) * d;
        out[j + 16] = static_cast<float>(x1 - 16) * d;
    }
#endif
}

// Fast Zen 5 AVX-512F / AVX2 / alignment-safe Q5_1 block dequantizer.
inline void dequant_block_q5_1_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                    bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(safe_read_u16_le(block), opts, had_nonfinite);
    const float m = safe_fp16_to_fp32_impl(safe_read_u16_le(block + 2), opts, had_nonfinite);
    const uint32_t h = safe_read_u32_le(block + 4);
    const uint8_t* qs = block + 8;
#if defined(__AVX512F__)
    const __m512 vd = _mm512_set1_ps(d);
    const __m512 vm = _mm512_set1_ps(m);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bit4 = _mm512_set1_epi32(16);
    const __m128i q_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m512i q32 = _mm512_cvtepu8_epi32(q_bytes);
    const __m512i lo4 = _mm512_and_si512(q32, mask0f);
    const __m512i hi4 = _mm512_srli_epi32(q32, 4);
    const __m512i x_lo = _mm512_mask_or_epi32(lo4, static_cast<__mmask16>(h & 0xFFFFu), lo4, bit4);
    const __m512i x_hi = _mm512_mask_or_epi32(hi4, static_cast<__mmask16>(h >> 16), hi4, bit4);
    _mm512_storeu_ps(out, _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(x_lo), vd), vm));
    _mm512_storeu_ps(out + 16, _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(x_hi), vd), vm));
#elif defined(__AVX2__)
    const __m256 vd = _mm256_set1_ps(d);
    const __m256 vm = _mm256_set1_ps(m);
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i mask1 = _mm256_set1_epi32(1);
    const __m256i sh0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i sh8 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i vh_lo = _mm256_set1_epi32(static_cast<int>(h));
    const __m256i vh_hi = _mm256_set1_epi32(static_cast<int>(h >> 16));
    const __m256i q0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs)));
    const __m256i q1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8)));
    const __m256i b0 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(vh_lo, sh0), mask1), 4);
    const __m256i b1 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(vh_lo, sh8), mask1), 4);
    const __m256i b2 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(vh_hi, sh0), mask1), 4);
    const __m256i b3 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(vh_hi, sh8), mask1), 4);
    _mm256_storeu_ps(out, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(q0, mask0f), b0)), vd), vm));
    _mm256_storeu_ps(out + 8, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(q1, mask0f), b1)), vd), vm));
    _mm256_storeu_ps(out + 16, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(q0, 4), b2)), vd), vm));
    _mm256_storeu_ps(out + 24, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(q1, 4), b3)), vd), vm));
#else
    for (int j = 0; j < 16; ++j) {
        const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((h >> static_cast<unsigned>(j)) & 1u) << 4u);
        const int x1 = static_cast<int>(qs[j] >> 4u) | static_cast<int>(((h >> static_cast<unsigned>(j + 16)) & 1u) << 4u);
        out[j] = static_cast<float>(x0) * d + m;
        out[j + 16] = static_cast<float>(x1) * d + m;
    }
#endif
}

// Fast Zen 5 AVX-512F / AVX2 / safe-scalar IQ4_NL block dequantizer.
inline void dequant_block_iq4_nl_fast(const uint8_t* block, float* out, const DequantSafeOptions& opts,
                                      bool& had_nonfinite) noexcept {
    const float d = safe_fp16_to_fp32_impl(safe_read_u16_le(block), opts, had_nonfinite);
#if defined(__AVX512F__) && defined(__AVX2__)
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(strata::kvalues_iq4nl)));
    const __m256i mask256 = _mm256_set1_epi8(0x0F);
    const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2));
    const __m128i hi_codes = _mm_srli_epi16(codes, 4);
    const __m256i idx = _mm256_and_si256(
        _mm256_inserti128_si256(_mm256_castsi128_si256(codes), hi_codes, 1), mask256);
    const __m256i vals = _mm256_shuffle_epi8(lut256, idx);
    const __m512 scale = _mm512_set1_ps(d);
    const __m128i lo_i8 = _mm256_castsi256_si128(vals);
    const __m128i hi_i8 = _mm256_extracti128_si256(vals, 1);
    _mm512_storeu_ps(out, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8))));
    _mm512_storeu_ps(out + 16, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8))));
#elif defined(__AVX2__)
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(strata::kvalues_iq4nl)));
    const __m256i mask256 = _mm256_set1_epi8(0x0F);
    const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2));
    const __m128i hi_codes = _mm_srli_epi16(codes, 4);
    const __m256i idx = _mm256_and_si256(
        _mm256_inserti128_si256(_mm256_castsi128_si256(codes), hi_codes, 1), mask256);
    const __m256i vals = _mm256_shuffle_epi8(lut256, idx);
    const __m256 scale = _mm256_set1_ps(d);
    const __m128i lo_i8 = _mm256_castsi256_si128(vals);
    const __m128i hi_i8 = _mm256_extracti128_si256(vals, 1);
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
    const bool post_scan = opts.flush_subnormals || opts.sanitize_nonfinite || opts.reject_nonfinite;

    switch (ggml_type) {
        case 0: {  // F32
            std::memcpy(dst, src, dst_elems * sizeof(float));
            break;
        }
        case 1: {  // F16
            size_t i = 0;
#if defined(__AVX512F__) && defined(__F16C__)
            if (!post_scan) {
                for (; i + 16 <= dst_elems; i += 16) {
                    if (i + 64 < dst_elems) prefetch_l1(src + (i + 64) * 2);
                    const __m256i h16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 2));
                    _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(h16));
                }
            }
#elif defined(__AVX2__) && defined(__F16C__)
            if (!post_scan) {
                for (; i + 8 <= dst_elems; i += 8) {
                    if (i + 64 < dst_elems) prefetch_l1(src + (i + 64) * 2);
                    const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
                    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h8));
                }
            }
#endif
            for (; i < dst_elems; ++i) {
                dst[i] = safe_fp16_to_fp32_impl(safe_read_u16_le(src + i * 2), opts, had_nonfinite);
            }
            break;
        }
        case 30: {  // BF16
            size_t i = 0;
#if defined(__AVX512F__)
            if (!post_scan) {
                for (; i + 16 <= dst_elems; i += 16) {
                    if (i + 64 < dst_elems) prefetch_l1(src + (i + 64) * 2);
                    const __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 2));
                    const __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
                    _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(u32));
                }
            }
#elif defined(__AVX2__)
            if (!post_scan) {
                for (; i + 8 <= dst_elems; i += 8) {
                    if (i + 64 < dst_elems) prefetch_l1(src + (i + 64) * 2);
                    const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
                    const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
                    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u32));
                }
            }
#endif
            for (; i < dst_elems; ++i) {
                dst[i] = safe_bf16_to_fp32_impl(safe_read_u16_le(src + i * 2), opts, had_nonfinite);
            }
            break;
        }
        case 42: {  // Q2_0
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 18);
                if (b + 8 < nblocks) prefetch_l2(src + (b + 8) * 18);
                dequant_block_q2_0_fast(src + b * 18, dst + b * 64, opts, had_nonfinite);
            }
            break;
        }
        case 2: {  // Q4_0
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 18);
                if (b + 8 < nblocks) prefetch_l2(src + (b + 8) * 18);
                dequant_block_q4_0_fast(src + b * 18, dst + b * 32, opts, had_nonfinite);
            }
            break;
        }
        case 6: {  // Q5_0
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 22);
                if (b + 8 < nblocks) prefetch_l2(src + (b + 8) * 22);
                dequant_block_q5_0_fast(src + b * 22, dst + b * 32, opts, had_nonfinite);
            }
            break;
        }
        case 7: {  // Q5_1
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 24);
                if (b + 8 < nblocks) prefetch_l2(src + (b + 8) * 24);
                dequant_block_q5_1_fast(src + b * 24, dst + b * 32, opts, had_nonfinite);
            }
            break;
        }
        case 8: {  // Q8_0
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 34);
                if (b + 8 < nblocks) prefetch_l2(src + (b + 8) * 34);
                dequant_block_q8_0_fast(src + b * 34, dst + b * 32, opts, had_nonfinite);
            }
            break;
        }
        case 11: {  // Q3_K
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 110);
                if (b + 6 < nblocks) prefetch_l2(src + (b + 6) * 110);
                strata::dequantize_q3_K(src + b * 110, dst + b * 256);
            }
            break;
        }
        case 12: {  // Q4_K
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 144);
                if (b + 6 < nblocks) prefetch_l2(src + (b + 6) * 144);
                strata::dequantize_q4_K(src + b * 144, dst + b * 256);
            }
            break;
        }
        case 13: {  // Q5_K
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 176);
                if (b + 6 < nblocks) prefetch_l2(src + (b + 6) * 176);
                strata::dequantize_q5_K(src + b * 176, dst + b * 256);
            }
            break;
        }
        case 14: {  // Q6_K
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 210);
                if (b + 6 < nblocks) prefetch_l2(src + (b + 6) * 210);
                strata::dequantize_q6_K(src + b * 210, dst + b * 256);
            }
            break;
        }
        case 20: {  // IQ4_NL
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 18);
                if (b + 8 < nblocks) prefetch_l2(src + (b + 8) * 18);
                dequant_block_iq4_nl_fast(src + b * 18, dst + b * 32, opts, had_nonfinite);
            }
            break;
        }
        case 23: {  // IQ4_XS
            for (size_t b = 0; b < nblocks; ++b) {
                if (b + 2 < nblocks) prefetch_l1(src + (b + 2) * 136);
                if (b + 6 < nblocks) prefetch_l2(src + (b + 6) * 136);
                strata::dequantize_iq4_xs(src + b * 136, dst + b * 256);
            }
            break;
        }
        default:
            return DequantStatus::UnsupportedType;
    }

    if (post_scan) {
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
        const strata::artifact::DequantSafeOptions opts = strata::artifact::DequantSafeOptions::from_env();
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
            if (t.type != 42) continue;  // Q2_0 only for now
            if (checked >= 8) break;
            const uint8_t* base = g.tensor_data(t);
            const uint64_t nblocks = t.elements() / 64;
            if (base == nullptr || nblocks == 0) continue;
            for (uint64_t b = 0; b < nblocks && b < 64; ++b) {
                const uint8_t* blk = base + b * 18;
                float out[64];
                strata::dequantize_q2_0(blk, out);
                const float d = strata::fp16_to_fp32(strata::read_u16(blk));
                // STRUCTURAL INVARIANT: every value must be finite and one of {-d, 0, d, 2d}.
                for (int j = 0; j < 64; ++j) {
                    const float v = out[j];
                    const bool finite = std::isfinite(v) && std::isfinite(d);
                    const bool ok = finite && ((v == -d) || (v == 0.0f) || (v == d) || (v == 2.0f * d));
                    if (!ok) {
                        ++bad;
                        if (bad < 4)
                            std::printf("  VIOLATION %s block %llu elem %d: v=%g d=%g\n", t.name.c_str(),
                                        (unsigned long long) b, j, v, d);
                    }
                }
            }
            if (checked == 0) {
                double sum = 0, sumabs = 0;
                for (uint64_t b = 0; b < nblocks && b < 64; ++b) {
                    float out[64];
                    const auto st = strata::artifact::dequantize_row_safe(42, base + b * 18, 18, out, 64, opts);
                    if (st != strata::artifact::DequantStatus::Ok) {
                        ++bad;
                        break;
                    }
                    for (int j = 0; j < 64; ++j) {
                        sum += out[j];
                        sumabs += std::fabs(out[j]);
                    }
                }
                std::printf("  CHECKSUM %s sum=%.10g sumabs=%.10g\n", t.name.c_str(), sum, sumabs);
            }
            ++checked;
        }

        // Cross-check on the same 64-block window gguf-py is given.
        for (const auto& t : g.tensors()) {
            if (t.type != 6 && t.type != 20 && t.type != 14 && t.type != 12 && t.type != 13 && t.type != 11 &&
                t.type != 23)
                continue;
            const uint8_t* base = g.tensor_data(t);
            const size_t bsz =
                (t.type == 20)
                    ? 18u
                    : (t.type == 14
                           ? 210u
                           : (t.type == 12
                                  ? 144u
                                  : (t.type == 13 ? 176u : (t.type == 11 ? 110u : (t.type == 23 ? 136u : 22u)))));
            const size_t nel =
                (t.type == 14 || t.type == 12 || t.type == 13 || t.type == 11 || t.type == 23) ? 256u : 32u;
            const uint64_t nb = t.elements() / static_cast<uint64_t>(nel);
            if (base == nullptr || nb == 0) continue;  // Guard against undersized tensors (fixes OOB read)
            double sum = 0, sumabs = 0;
            for (uint64_t b = 0; b < nb && b < 64; ++b) {
                float out[256];
                const auto st = strata::artifact::dequantize_row_safe(static_cast<int32_t>(t.type), base + b * bsz, bsz,
                                                                      out, nel, opts);
                if (st != strata::artifact::DequantStatus::Ok) {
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
            const auto st0 =
                strata::artifact::dequantize_row_safe(static_cast<int32_t>(t.type), base, bsz, f8, nel, opts);
            if (st0 == strata::artifact::DequantStatus::Ok) {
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

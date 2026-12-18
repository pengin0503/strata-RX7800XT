#pragma once

#include "../nemochonk_config.hpp"
#include "../nemochonk_moe_scheduler.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE__)
#include <xmmintrin.h>
#endif

// GCC 12's <avx512fintrin.h> internally uses `_mm512_undefined_*()` (`__Y = __Y`)
// in unmasked AVX-512 intrinsics, triggering spurious -Wmaybe-uninitialized under -O2 -Wall -Werror.
#if defined(__AVX512F__) && defined(__GNUC__) && !defined(__clang__)
#define NEMOCHONK_AVX512_DIAG_PUSH \
  _Pragma("GCC diagnostic push")   \
  _Pragma("GCC diagnostic ignored \"-Wmaybe-uninitialized\"")
#define NEMOCHONK_AVX512_DIAG_POP _Pragma("GCC diagnostic pop")
#else
#define NEMOCHONK_AVX512_DIAG_PUSH
#define NEMOCHONK_AVX512_DIAG_POP
#endif

namespace strata::nemochonk::cpu {

// ============================================================================
// Quantization-Agnostic Ryzen 7 9700X Zen 5 AVX-512 VBMI / AVX-512F / AVX2 / Scalar
// Cold-Expert CPU Compute & Dequantizer Dispatch (0-SSD DDR5-5600 Architecture)
// ============================================================================

inline constexpr const char* active_simd_isa_name() noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
  return "avx512_vbmi";
#elif defined(__AVX512F__)
  return "avx512f";
#elif defined(__AVX2__)
  return "avx2";
#else
  return "scalar";
#endif
}

// Non-temporal streaming prefetch lead distance: 2 Zen 5 cache lines (128 B).
// Keeps cold DDR5-5600 routed experts from thrashing the 32 MiB L3 cache.
inline constexpr size_t kNtaPrefetchAheadBytes = 128U;

// Bounds-checked non-temporal prefetch (never forms a pointer past base + total_bytes).
inline bool prefetch_cold_expert_nta(const uint8_t* base,
                                     size_t current_offset,
                                     size_t total_bytes,
                                     size_t ahead_bytes = kNtaPrefetchAheadBytes) noexcept {
  if (!base || current_offset >= total_bytes) return false;
  if (total_bytes - current_offset <= ahead_bytes) return false;
  const uint8_t* target = base + current_offset + ahead_bytes;
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE__)
  _mm_prefetch(reinterpret_cast<const char*>(target), _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(target, 0, 0);
#else
  (void)target;
#endif
  return true;
}

// Strict finite guard for scalar float inputs/scales/outputs.
inline float sanitize_finite_f32(float x) noexcept {
  return std::isfinite(x) ? x : 0.0f;
}

// Exact 16-entry FP4 E2M1 LUT (OCP MXFP4 specification):
// codes 0..7 positive, codes 8..15 negative (bit 3 = sign).
inline constexpr std::array<float, 16> kFp4E2M1Lut = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Exact 2x-scaled int8 FP4 E2M1 LUT (repeated 4x to fill a 64-byte ZMM register)
// for 2-instruction Zen 5 AVX-512 VBMI `_mm512_permutexvar_epi8` 64-weight dequantization.
// Every E2M1 value is an exact multiple of 0.5, so multiplying by 2 produces exact int8 [-12, +12]
// and multiplying the block E8M0 power-of-two scale by 0.5f is bit-exact.
alignas(64) inline constexpr std::array<int8_t, 64> kFp4E2M1Lut2xInt8 = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

// Exact 16-entry centered signed INT4 LUT (codes 0..15 -> -8..+7, Q4_0 convention).
inline constexpr std::array<float, 16> kInt4SignedLut = {
    -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f,
     0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,
};

alignas(64) inline constexpr std::array<int8_t, 64> kInt4SignedLutInt8 = {
    -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,
    -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,
    -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,
    -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,
};

// Exact OCP MX E8M0 power-of-two scale -> IEEE-754 binary32 with finite guard:
//   e == 0   -> 2^-127 (exact float32 subnormal 0x00400000)
//   1..254   -> 2^(e - 127)
//   e == 255 -> OCP MX NaN, guarded to 0.0f
inline float e8m0_to_fp32(uint8_t e) noexcept {
  if (e == 255U) return 0.0f;
  if (e == 0U) return std::bit_cast<float>(uint32_t{0x00400000U});
  const uint32_t bits = static_cast<uint32_t>(e) << 23U;
  return std::bit_cast<float>(bits);
}

// Encodes a positive float scale into the nearest power-of-two E8M0 exponent.
inline uint8_t fp32_to_e8m0(float scale) noexcept {
  if (!std::isfinite(scale) || scale <= 0.0f) return 0U;
  int exp = 0;
  const float mant = std::frexp(scale, &exp); // scale = mant * 2^exp, mant in [0.5, 1.0)
  int p = exp - 1;
  if (mant >= 0.70710678f) ++p; // sqrt(2)/2 threshold
  const int biased = p + 127;
  if (biased <= 0) return 0U;
  if (biased >= 254) return 254U;
  return static_cast<uint8_t>(biased);
}

// Portable exact IEEE-754 binary16 -> binary32 with finite guard (Inf/NaN -> 0.0f)
// and exact subnormal conversion. Does not require F16C ISA.
inline float fp16_to_fp32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h >> 15U) & 1U;
  const uint32_t exp = static_cast<uint32_t>(h >> 10U) & 0x1FU;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFU;

  if (exp == 31U) {
    // Inf or NaN -> guarded to 0.0f for zero SIMD/scalar divergence.
    return 0.0f;
  }
  if (exp == 0U) {
    if (mant == 0U) {
      return std::bit_cast<float>(sign << 31U);
    }
    uint32_t e = 127U - 14U;
    uint32_t m = mant;
    while ((m & 0x0400U) == 0U) {
      m <<= 1U;
      --e;
    }
    m &= 0x03FFU;
    const uint32_t bits = (sign << 31U) | (e << 23U) | (m << 13U);
    return std::bit_cast<float>(bits);
  }
  const uint32_t bits = (sign << 31U) | ((exp + 112U) << 23U) | (mant << 13U);
  return std::bit_cast<float>(bits);
}

// Portable IEEE-754 binary32 -> binary16 (round-to-nearest-even).
inline uint16_t fp32_to_fp16(float f) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  const uint16_t sign = static_cast<uint16_t>((bits >> 16U) & 0x8000U);
  const uint32_t exp = (bits >> 23U) & 0xFFU;
  const uint32_t mant = bits & 0x007FFFFFU;

  if (exp == 0xFFU) {
    if (mant != 0U) return static_cast<uint16_t>(sign | 0x7E00U); // quiet NaN
    return static_cast<uint16_t>(sign | 0x7C00U);                 // Inf
  }

  const int32_t unbiased = static_cast<int32_t>(exp) - 127;
  if (unbiased > 15) {
    return static_cast<uint16_t>(sign | 0x7C00U); // overflow to Inf
  }
  if (unbiased < -24) {
    return sign; // underflow to signed zero
  }
  if (unbiased < -14) {
    // Subnormal binary16
    const uint32_t full_mant = mant | 0x00800000U;
    const uint32_t shift = static_cast<uint32_t>(-14 - unbiased) + 13U;
    uint32_t sub = full_mant >> shift;
    const uint32_t rem = full_mant & ((uint32_t{1U} << shift) - 1U);
    const uint32_t half = uint32_t{1U} << (shift - 1U);
    if (rem > half || (rem == half && (sub & 1U) != 0U)) ++sub;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
  }

  uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
  uint32_t h_mant = mant >> 13U;
  const uint32_t rem = mant & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (h_mant & 1U) != 0U)) {
    ++h_mant;
    if (h_mant == 0x0400U) {
      h_mant = 0U;
      ++h_exp;
      if (h_exp >= 31U) return static_cast<uint16_t>(sign | 0x7C00U);
    }
  }
  return static_cast<uint16_t>(sign | static_cast<uint16_t>(h_exp << 10U) |
                               static_cast<uint16_t>(h_mant));
}

// ============================================================================
// Block Formats & Packing Helpers
// ============================================================================

inline constexpr uint32_t kMxfp4BlockSize = 32;
inline constexpr uint32_t kMxfp4BytesPerBlock = 17; // 1B E8M0 + 16B (32 x 4-bit)

struct Mxfp4Block {
  uint8_t e8m0_scale = 127;
  uint8_t qs[16]{};
};
static_assert(sizeof(Mxfp4Block) == kMxfp4BytesPerBlock);

inline void pack_mxfp4_block(const uint8_t codes[32], uint8_t e8m0_scale, uint8_t* dst) noexcept {
  Mxfp4Block blk{};
  blk.e8m0_scale = e8m0_scale;
  for (uint32_t i = 0; i < 16U; ++i) {
    const uint8_t lo = static_cast<uint8_t>(codes[2U * i] & 0x0FU);
    const uint8_t hi = static_cast<uint8_t>(codes[2U * i + 1U] & 0x0FU);
    blk.qs[i] = static_cast<uint8_t>(lo | static_cast<uint8_t>(hi << 4U));
  }
  std::memcpy(dst, &blk, sizeof(blk));
}

inline constexpr uint32_t kInt4BlockSize = 32;
inline constexpr uint32_t kInt4BytesPerBlock = 18; // 2B FP16 scale + 16B (32 x 4-bit signed LUT)

struct Int4Block {
  uint16_t d_fp16 = 0;
  uint8_t qs[16]{};
};
static_assert(sizeof(Int4Block) == kInt4BytesPerBlock);

inline void pack_int4_block(const uint8_t codes[32], uint16_t d_fp16, uint8_t* dst) noexcept {
  Int4Block blk{};
  blk.d_fp16 = d_fp16;
  for (uint32_t i = 0; i < 16U; ++i) {
    const uint8_t lo = static_cast<uint8_t>(codes[2U * i] & 0x0FU);
    const uint8_t hi = static_cast<uint8_t>(codes[2U * i + 1U] & 0x0FU);
    blk.qs[i] = static_cast<uint8_t>(lo | static_cast<uint8_t>(hi << 4U));
  }
  std::memcpy(dst, &blk, sizeof(blk));
}

inline constexpr uint32_t kQ8_0BlockSize = 32;
inline constexpr uint32_t kQ8_0BytesPerBlock = 34;    // 2B FP16 scale + 32B int8
inline constexpr uint32_t kQ8_0F32BytesPerBlock = 36; // 4B FP32 scale + 32B int8

struct Q8_0Block {
  uint16_t d_fp16 = 0;
  int8_t qs[32]{};
};
static_assert(sizeof(Q8_0Block) == kQ8_0BytesPerBlock);

struct Q8_0F32Block {
  float d_fp32 = 0.0f;
  int8_t qs[32]{};
};
static_assert(sizeof(Q8_0F32Block) == kQ8_0F32BytesPerBlock);

inline void pack_q8_0_block(const int8_t qs[32], uint16_t d_fp16, uint8_t* dst) noexcept {
  Q8_0Block blk{};
  blk.d_fp16 = d_fp16;
  std::memcpy(blk.qs, qs, 32);
  std::memcpy(dst, &blk, sizeof(blk));
}

inline void pack_q8_0_f32_block(const int8_t qs[32], float d_fp32, uint8_t* dst) noexcept {
  Q8_0F32Block blk{};
  blk.d_fp32 = d_fp32;
  std::memcpy(blk.qs, qs, 32);
  std::memcpy(dst, &blk, sizeof(blk));
}

inline constexpr uint32_t kBlockGtq3BlockSize = 64;
inline constexpr uint32_t kBlockGtq3BytesPerBlock = 28; // 2B FP16 scale + 2B FP16 zero + 24B (64 x 3-bit)

struct BlockGtq3Block {
  uint16_t scale_fp16 = 0;
  uint16_t zero_fp16 = 0;
  uint8_t qs[24]{}; // 8 groups of 3 bytes; each 3 bytes packs 8 x 3-bit codes (0..7)
};
static_assert(sizeof(BlockGtq3Block) == kBlockGtq3BytesPerBlock);

inline void pack_block_gtq3_block(const uint8_t codes[64],
                                  uint16_t scale_fp16,
                                  uint16_t zero_fp16,
                                  uint8_t* dst) noexcept {
  BlockGtq3Block blk{};
  blk.scale_fp16 = scale_fp16;
  blk.zero_fp16 = zero_fp16;
  for (uint32_t g = 0; g < 8U; ++g) {
    uint32_t word = 0U;
    for (uint32_t j = 0; j < 8U; ++j) {
      const uint32_t c = static_cast<uint32_t>(codes[g * 8U + j] & 0x07U);
      word |= (c << (3U * j));
    }
    blk.qs[g * 3U + 0U] = static_cast<uint8_t>(word & 0xFFU);
    blk.qs[g * 3U + 1U] = static_cast<uint8_t>((word >> 8U) & 0xFFU);
    blk.qs[g * 3U + 2U] = static_cast<uint8_t>((word >> 16U) & 0xFFU);
  }
  std::memcpy(dst, &blk, sizeof(blk));
}

// ============================================================================
// Internal SIMD Helpers (Finite-Guarded Loads, VBMI LUT Unpack & Reductions)
// ============================================================================

namespace detail {

inline float finalize_dot(double total) noexcept {
  if (!std::isfinite(total)) return 0.0f;
  const double max_f = static_cast<double>(std::numeric_limits<float>::max());
  if (total > max_f || total < -max_f) return 0.0f;
  const float out = static_cast<float>(total);
  return std::isfinite(out) ? out : 0.0f;
}

#if defined(__AVX2__)
inline __m256 load_sanitized_f32_avx2(const float* ptr) noexcept {
  const __m256 v = _mm256_loadu_ps(ptr);
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 inf_vec = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  const __m256 fin_mask = _mm256_cmp_ps(_mm256_and_ps(v, abs_mask), inf_vec, _CMP_LT_OQ);
  return _mm256_and_ps(v, fin_mask);
}

inline __m256 fmadd_avx2(__m256 a, __m256 b, __m256 c) noexcept {
#if defined(__FMA__)
  return _mm256_fmadd_ps(a, b, c);
#else
  return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

inline float hsum_avx2(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
  sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
  return _mm_cvtss_f32(sum);
}
#endif

#if defined(__AVX512F__)
NEMOCHONK_AVX512_DIAG_PUSH
inline __m512 load_sanitized_f32_avx512(const float* ptr) noexcept {
  const __m512 v = _mm512_loadu_ps(ptr);
  // Use integer AND (AVX-512F) rather than _mm512_and_ps (AVX-512DQ) for broad AVX-512F compatibility.
  const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
  const __m512 abs_v = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
  const __m512 inf_vec = _mm512_set1_ps(std::numeric_limits<float>::infinity());
  const __mmask16 fin_mask = _mm512_cmp_ps_mask(abs_v, inf_vec, _CMP_LT_OQ);
  return _mm512_maskz_mov_ps(fin_mask, v);
}

// Computes an unreduced 16-wide ZMM accumulator for 32 int8 weights x 32 sanitized fp32 activations.
inline __m512 dot_i8x32_lanes_zmm(__m128i q_lo, __m128i q_hi, const float* act) noexcept {
  const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo));
  const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi));
  const __m512 a0 = load_sanitized_f32_avx512(act + 0);
  const __m512 a1 = load_sanitized_f32_avx512(act + 16);
  return _mm512_fmadd_ps(w1, a1, _mm512_mul_ps(w0, a0));
}

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
// Zen 5 AVX-512 VBMI 64-weight 4-bit nibble LUT dequantizer:
// Unpacks two 16-byte packed 4-bit blocks (64 nibbles total) and maps all 64 codes through
// `lut64` using 2 `_mm512_permutexvar_epi8` instructions.
// Output layout:
//   lane 0 (bytes  0..15): qs0 weights  0..15
//   lane 1 (bytes 16..31): qs0 weights 16..31
//   lane 2 (bytes 32..47): qs1 weights  0..15
//   lane 3 (bytes 48..63): qs1 weights 16..31
inline __m512i unpack_64_nibbles_lut_vbmi(const uint8_t* qs0,
                                          const uint8_t* qs1,
                                          __m512i lut64) noexcept {
  const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0));
  const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1));
  const __m256i r01 = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
  const __m512i raw_zmm = _mm512_castsi256_si512(r01);

  alignas(64) static constexpr uint8_t kDup32To64Idx[64] = {
       0,  0,  1,  1,  2,  2,  3,  3,  4,  4,  5,  5,  6,  6,  7,  7,
       8,  8,  9,  9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15,
      16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23,
      24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31,
  };
  const __m512i dup = _mm512_maskz_permutexvar_epi8(0xFFFFFFFFFFFFFFFFULL, _mm512_load_si512(kDup32To64Idx), raw_zmm);
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i lo = _mm512_and_si512(dup, mask0f);
  const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(dup, 4), mask0f);
  const __m512i nib64 = _mm512_mask_mov_epi8(lo, 0xAAAAAAAAAAAAAAAAULL, hi);
  return _mm512_maskz_permutexvar_epi8(0xFFFFFFFFFFFFFFFFULL, nib64, lut64);
}
#endif
NEMOCHONK_AVX512_DIAG_POP
#endif

#if defined(__AVX512F__)
NEMOCHONK_AVX512_DIAG_PUSH
// Shared 4-block unrolled AVX-512F dot-product driver (replaces duplicated loops across MXFP4/INT4/Q8_0/Q8_0_F32).
template <uint32_t kBlockSize, uint32_t kBytesPerBlock, typename ReadScaleFn, typename BlockZmmFn, typename TailScalarFn>
inline float dot_row_avx512_4x(const uint8_t* weights,
                               const float* act,
                               uint32_t k,
                               ReadScaleFn&& read_scale,
                               BlockZmmFn&& block_zmm,
                               TailScalarFn&& tail_scalar) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kBlockSize;
  const uint32_t rem = k % kBlockSize;
  const size_t total_bytes = static_cast<size_t>(full_blocks) * kBytesPerBlock;

  auto accum_scaled = [&](__m512 acc, float s) noexcept {
    if (s != 0.0f) {
      const float v = _mm512_reduce_add_ps(acc) * s;
      if (std::isfinite(v)) total += static_cast<double>(v);
    }
  };

  uint32_t b = 0;
  for (; b + 4U <= full_blocks; b += 4U) {
    const size_t off0 = static_cast<size_t>(b) * kBytesPerBlock;
    prefetch_cold_expert_nta(weights, off0, total_bytes);
    const uint8_t* p0 = weights + off0;
    const uint8_t* p1 = p0 + kBytesPerBlock;
    const uint8_t* p2 = p1 + kBytesPerBlock;
    const uint8_t* p3 = p2 + kBytesPerBlock;
    const float* a = act + static_cast<size_t>(b) * kBlockSize;

    const __m512 acc0 = block_zmm(p0, a + 0 * kBlockSize);
    const __m512 acc1 = block_zmm(p1, a + 1 * kBlockSize);
    const __m512 acc2 = block_zmm(p2, a + 2 * kBlockSize);
    const __m512 acc3 = block_zmm(p3, a + 3 * kBlockSize);

    accum_scaled(acc0, read_scale(p0));
    accum_scaled(acc1, read_scale(p1));
    accum_scaled(acc2, read_scale(p2));
    accum_scaled(acc3, read_scale(p3));
  }
  for (; b < full_blocks; ++b) {
    const uint8_t* p = weights + static_cast<size_t>(b) * kBytesPerBlock;
    const float s = read_scale(p);
    if (s == 0.0f) continue;
    accum_scaled(block_zmm(p, act + static_cast<size_t>(b) * kBlockSize), s);
  }
  if (rem > 0U) {
    total += static_cast<double>(tail_scalar(
        weights + static_cast<size_t>(full_blocks) * kBytesPerBlock,
        act + static_cast<size_t>(full_blocks) * kBlockSize,
        rem));
  }
  return finalize_dot(total);
}

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
// Shared Zen 5 AVX-512 VBMI+BW 4-block unrolled 4-bit LUT dot-product driver (MXFP4 & INT4).
template <uint32_t kBlockSize, uint32_t kBytesPerBlock, uint32_t kDataOffset, typename ReadScaleFn, typename TailScalarFn>
inline float dot_row_nibble_vbmi_4x(const uint8_t* weights,
                                    const float* act,
                                    uint32_t k,
                                    __m512i lut2x,
                                    __m512 lut_f32,
                                    float vbmi_scale_mul,
                                    ReadScaleFn&& read_scale,
                                    TailScalarFn&& tail_scalar) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kBlockSize;
  const uint32_t rem = k % kBlockSize;
  const size_t total_bytes = static_cast<size_t>(full_blocks) * kBytesPerBlock;
  const __m128i mask0f = _mm_set1_epi8(0x0F);

  auto accum_pair = [&](const uint8_t* p0, const uint8_t* p1, const float* a) noexcept {
    const float s0 = read_scale(p0);
    const float s1 = read_scale(p1);
    const __m512i q01 = unpack_64_nibbles_lut_vbmi(p0 + kDataOffset, p1 + kDataOffset, lut2x);
    const __m512 acc0 = dot_i8x32_lanes_zmm(
        _mm512_castsi512_si128(q01), _mm512_extracti32x4_epi32(q01, 1), a + 0);
    const __m512 acc1 = dot_i8x32_lanes_zmm(
        _mm512_extracti32x4_epi32(q01, 2), _mm512_extracti32x4_epi32(q01, 3), a + 32);
    if (s0 != 0.0f) {
      const float v = _mm512_reduce_add_ps(acc0) * (s0 * vbmi_scale_mul);
      if (std::isfinite(v)) total += static_cast<double>(v);
    }
    if (s1 != 0.0f) {
      const float v = _mm512_reduce_add_ps(acc1) * (s1 * vbmi_scale_mul);
      if (std::isfinite(v)) total += static_cast<double>(v);
    }
  };

  uint32_t b = 0;
  for (; b + 4U <= full_blocks; b += 4U) {
    const size_t off0 = static_cast<size_t>(b) * kBytesPerBlock;
    prefetch_cold_expert_nta(weights, off0, total_bytes);
    const uint8_t* p0 = weights + off0;
    const uint8_t* p1 = p0 + kBytesPerBlock;
    const uint8_t* p2 = p1 + kBytesPerBlock;
    const uint8_t* p3 = p2 + kBytesPerBlock;
    const float* a = act + static_cast<size_t>(b) * kBlockSize;

    const __m512i q01 = unpack_64_nibbles_lut_vbmi(p0 + kDataOffset, p1 + kDataOffset, lut2x);
    const __m512i q23 = unpack_64_nibbles_lut_vbmi(p2 + kDataOffset, p3 + kDataOffset, lut2x);
    const __m512 acc0 = dot_i8x32_lanes_zmm(
        _mm512_castsi512_si128(q01), _mm512_extracti32x4_epi32(q01, 1), a + 0);
    const __m512 acc1 = dot_i8x32_lanes_zmm(
        _mm512_extracti32x4_epi32(q01, 2), _mm512_extracti32x4_epi32(q01, 3), a + 32);
    const __m512 acc2 = dot_i8x32_lanes_zmm(
        _mm512_castsi512_si128(q23), _mm512_extracti32x4_epi32(q23, 1), a + 64);
    const __m512 acc3 = dot_i8x32_lanes_zmm(
        _mm512_extracti32x4_epi32(q23, 2), _mm512_extracti32x4_epi32(q23, 3), a + 96);

    const float scales[4] = {read_scale(p0), read_scale(p1), read_scale(p2), read_scale(p3)};
    const __m512 accs[4] = {acc0, acc1, acc2, acc3};
    for (int i = 0; i < 4; ++i) {
      if (scales[i] != 0.0f) {
        const float v = _mm512_reduce_add_ps(accs[i]) * (scales[i] * vbmi_scale_mul);
        if (std::isfinite(v)) total += static_cast<double>(v);
      }
    }
  }
  if (b + 2U <= full_blocks) {
    const uint8_t* p0 = weights + static_cast<size_t>(b) * kBytesPerBlock;
    accum_pair(p0, p0 + kBytesPerBlock, act + static_cast<size_t>(b) * kBlockSize);
    b += 2U;
  }
  for (; b < full_blocks; ++b) {
    const uint8_t* blk_ptr = weights + static_cast<size_t>(b) * kBytesPerBlock;
    const float scale = read_scale(blk_ptr);
    if (scale == 0.0f) continue;
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_ptr + kDataOffset));
    const __m128i lo_nib = _mm_and_si128(raw, mask0f);
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m512 w0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo_nib, hi_nib)), lut_f32);
    const __m512 w1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo_nib, hi_nib)), lut_f32);
    const float* a = act + static_cast<size_t>(b) * kBlockSize;
    const __m512 acc = _mm512_fmadd_ps(
        w1, load_sanitized_f32_avx512(a + 16),
        _mm512_mul_ps(w0, load_sanitized_f32_avx512(a + 0)));
    const float scaled = _mm512_reduce_add_ps(acc) * scale;
    if (std::isfinite(scaled)) total += static_cast<double>(scaled);
  }
  if (rem > 0U) {
    total += static_cast<double>(tail_scalar(
        weights + static_cast<size_t>(full_blocks) * kBytesPerBlock,
        act + static_cast<size_t>(full_blocks) * kBlockSize,
        rem));
  }
  return finalize_dot(total);
}
#endif
NEMOCHONK_AVX512_DIAG_POP
#endif

} // namespace detail

// ============================================================================
// 1. MXFP4 Dot-Product Kernels (Scalar / AVX2 / AVX-512F / Zen 5 AVX-512 VBMI)
// ============================================================================

inline float dot_row_mxfp4_scalar(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kMxfp4BlockSize;
  const uint32_t rem = k % kMxfp4BlockSize;

  for (uint32_t b = 0; b < full_blocks; ++b) {
    Mxfp4Block blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(b) * kMxfp4BytesPerBlock, sizeof(blk));
    const float scale = e8m0_to_fp32(blk.e8m0_scale);
    if (scale == 0.0f) continue;

    const float* a = act + static_cast<size_t>(b) * kMxfp4BlockSize;
    float block_acc = 0.0f;
    for (uint32_t i = 0; i < 16U; ++i) {
      const uint8_t packed = blk.qs[i];
      const float w0 = kFp4E2M1Lut[packed & 0x0FU];
      const float w1 = kFp4E2M1Lut[packed >> 4U];
      const float a0 = sanitize_finite_f32(a[2U * i]);
      const float a1 = sanitize_finite_f32(a[2U * i + 1U]);
      block_acc += w0 * a0 + w1 * a1;
    }
    const float scaled = block_acc * scale;
    if (std::isfinite(scaled)) total += static_cast<double>(scaled);
  }

  if (rem > 0U) {
    Mxfp4Block blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(full_blocks) * kMxfp4BytesPerBlock, sizeof(blk));
    const float scale = e8m0_to_fp32(blk.e8m0_scale);
    if (scale != 0.0f) {
      const float* a = act + static_cast<size_t>(full_blocks) * kMxfp4BlockSize;
      float block_acc = 0.0f;
      for (uint32_t i = 0; i < rem; ++i) {
        const uint8_t packed = blk.qs[i >> 1U];
        const uint8_t code = ((i & 1U) == 0U) ? static_cast<uint8_t>(packed & 0x0FU)
                                              : static_cast<uint8_t>(packed >> 4U);
        block_acc += kFp4E2M1Lut[code] * sanitize_finite_f32(a[i]);
      }
      const float scaled = block_acc * scale;
      if (std::isfinite(scaled)) total += static_cast<double>(scaled);
    }
  }
  return detail::finalize_dot(total);
}

#if defined(__AVX2__)
inline float dot_row_mxfp4_avx2(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kMxfp4BlockSize;
  const uint32_t rem = k % kMxfp4BlockSize;
  const size_t total_bytes = static_cast<size_t>(full_blocks) * kMxfp4BytesPerBlock;

  const __m256 mag_lut = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m256i mask7 = _mm256_set1_epi32(7);
  const __m256i mask8 = _mm256_set1_epi32(8);

  auto decode8 = [&](__m128i bytes8) noexcept -> __m256 {
    const __m256i idx = _mm256_cvtepu8_epi32(bytes8);
    const __m256 mag = _mm256_permutevar8x32_ps(mag_lut, _mm256_and_si256(idx, mask7));
    const __m256 sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(idx, mask8), 28));
    return _mm256_xor_ps(mag, sign);
  };

  for (uint32_t b = 0; b < full_blocks; ++b) {
    const size_t offset = static_cast<size_t>(b) * kMxfp4BytesPerBlock;
    prefetch_cold_expert_nta(weights, offset, total_bytes);
    const uint8_t* blk_ptr = weights + offset;
    const float scale = e8m0_to_fp32(blk_ptr[0]);
    if (scale == 0.0f) continue;

    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_ptr + 1));
    const __m128i lo_nib = _mm_and_si128(raw, mask0f);
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m128i codes_0_15 = _mm_unpacklo_epi8(lo_nib, hi_nib);
    const __m128i codes_16_31 = _mm_unpackhi_epi8(lo_nib, hi_nib);

    const float* a = act + static_cast<size_t>(b) * kMxfp4BlockSize;
    __m256 acc = _mm256_setzero_ps();
    acc = detail::fmadd_avx2(decode8(codes_0_15), detail::load_sanitized_f32_avx2(a + 0), acc);
    acc = detail::fmadd_avx2(decode8(_mm_srli_si128(codes_0_15, 8)),
                             detail::load_sanitized_f32_avx2(a + 8), acc);
    acc = detail::fmadd_avx2(decode8(codes_16_31), detail::load_sanitized_f32_avx2(a + 16), acc);
    acc = detail::fmadd_avx2(decode8(_mm_srli_si128(codes_16_31, 8)),
                             detail::load_sanitized_f32_avx2(a + 24), acc);

    const float scaled = detail::hsum_avx2(acc) * scale;
    if (std::isfinite(scaled)) total += static_cast<double>(scaled);
  }

  if (rem > 0U) {
    total += static_cast<double>(dot_row_mxfp4_scalar(
        weights + static_cast<size_t>(full_blocks) * kMxfp4BytesPerBlock,
        act + static_cast<size_t>(full_blocks) * kMxfp4BlockSize,
        rem));
  }
  return detail::finalize_dot(total);
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
NEMOCHONK_AVX512_DIAG_PUSH
inline float dot_row_mxfp4_avx512(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  return detail::dot_row_nibble_vbmi_4x<kMxfp4BlockSize, kMxfp4BytesPerBlock, 1U>(
      weights, act, k,
      _mm512_load_si512(kFp4E2M1Lut2xInt8.data()),
      _mm512_loadu_ps(kFp4E2M1Lut.data()),
      0.5f,
      [](const uint8_t* p) noexcept { return e8m0_to_fp32(p[0]); },
      dot_row_mxfp4_scalar);
}
NEMOCHONK_AVX512_DIAG_POP
#elif defined(__AVX512F__)
NEMOCHONK_AVX512_DIAG_PUSH
inline float dot_row_mxfp4_avx512(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  const __m512 lut = _mm512_loadu_ps(kFp4E2M1Lut.data());
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  return detail::dot_row_avx512_4x<kMxfp4BlockSize, kMxfp4BytesPerBlock>(
      weights, act, k,
      [](const uint8_t* p) noexcept { return e8m0_to_fp32(p[0]); },
      [lut, mask0f](const uint8_t* p, const float* a) noexcept -> __m512 {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1));
        const __m128i lo_nib = _mm_and_si128(raw, mask0f);
        const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m512 w0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo_nib, hi_nib)), lut);
        const __m512 w1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo_nib, hi_nib)), lut);
        return _mm512_fmadd_ps(w1, detail::load_sanitized_f32_avx512(a + 16),
                               _mm512_mul_ps(w0, detail::load_sanitized_f32_avx512(a + 0)));
      },
      dot_row_mxfp4_scalar);
}
NEMOCHONK_AVX512_DIAG_POP
#endif

inline float dot_row_mxfp4(const uint8_t* weights, const float* act, uint32_t k) noexcept {
#if defined(__AVX512F__)
  return dot_row_mxfp4_avx512(weights, act, k);
#elif defined(__AVX2__)
  return dot_row_mxfp4_avx2(weights, act, k);
#else
  return dot_row_mxfp4_scalar(weights, act, k);
#endif
}

// ============================================================================
// 1b. INT4 (Centered Signed 4-bit LUT, FP16 scale) Kernels
//     (Scalar / AVX2 / AVX-512F / Zen 5 AVX-512 VBMI)
// ============================================================================

inline float dot_row_int4_scalar(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kInt4BlockSize;
  const uint32_t rem = k % kInt4BlockSize;

  for (uint32_t b = 0; b < full_blocks; ++b) {
    Int4Block blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(b) * kInt4BytesPerBlock, sizeof(blk));
    const float scale = fp16_to_fp32(blk.d_fp16);
    if (scale == 0.0f) continue;

    const float* a = act + static_cast<size_t>(b) * kInt4BlockSize;
    float block_acc = 0.0f;
    for (uint32_t i = 0; i < 16U; ++i) {
      const uint8_t packed = blk.qs[i];
      const float w0 = kInt4SignedLut[packed & 0x0FU];
      const float w1 = kInt4SignedLut[packed >> 4U];
      const float a0 = sanitize_finite_f32(a[2U * i]);
      const float a1 = sanitize_finite_f32(a[2U * i + 1U]);
      block_acc += w0 * a0 + w1 * a1;
    }
    const float scaled = block_acc * scale;
    if (std::isfinite(scaled)) total += static_cast<double>(scaled);
  }

  if (rem > 0U) {
    Int4Block blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(full_blocks) * kInt4BytesPerBlock, sizeof(blk));
    const float scale = fp16_to_fp32(blk.d_fp16);
    if (scale != 0.0f) {
      const float* a = act + static_cast<size_t>(full_blocks) * kInt4BlockSize;
      float block_acc = 0.0f;
      for (uint32_t i = 0; i < rem; ++i) {
        const uint8_t packed = blk.qs[i >> 1U];
        const uint8_t code = ((i & 1U) == 0U) ? static_cast<uint8_t>(packed & 0x0FU)
                                              : static_cast<uint8_t>(packed >> 4U);
        block_acc += kInt4SignedLut[code] * sanitize_finite_f32(a[i]);
      }
      const float scaled = block_acc * scale;
      if (std::isfinite(scaled)) total += static_cast<double>(scaled);
    }
  }
  return detail::finalize_dot(total);
}

#if defined(__AVX2__)
inline float dot_row_int4_avx2(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kInt4BlockSize;
  const uint32_t rem = k % kInt4BlockSize;
  const size_t total_bytes = static_cast<size_t>(full_blocks) * kInt4BytesPerBlock;
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m256i bias8 = _mm256_set1_epi32(8);

  auto decode8 = [&](__m128i bytes8) noexcept -> __m256 {
    return _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(bytes8), bias8));
  };

  for (uint32_t b = 0; b < full_blocks; ++b) {
    const size_t offset = static_cast<size_t>(b) * kInt4BytesPerBlock;
    prefetch_cold_expert_nta(weights, offset, total_bytes);
    const uint8_t* blk_ptr = weights + offset;
    uint16_t d_fp16 = 0;
    std::memcpy(&d_fp16, blk_ptr, sizeof(d_fp16));
    const float scale = fp16_to_fp32(d_fp16);
    if (scale == 0.0f) continue;

    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_ptr + 2));
    const __m128i lo_nib = _mm_and_si128(raw, mask0f);
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m128i codes_0_15 = _mm_unpacklo_epi8(lo_nib, hi_nib);
    const __m128i codes_16_31 = _mm_unpackhi_epi8(lo_nib, hi_nib);

    const float* a = act + static_cast<size_t>(b) * kInt4BlockSize;
    __m256 acc = _mm256_setzero_ps();
    acc = detail::fmadd_avx2(decode8(codes_0_15), detail::load_sanitized_f32_avx2(a + 0), acc);
    acc = detail::fmadd_avx2(decode8(_mm_srli_si128(codes_0_15, 8)),
                             detail::load_sanitized_f32_avx2(a + 8), acc);
    acc = detail::fmadd_avx2(decode8(codes_16_31), detail::load_sanitized_f32_avx2(a + 16), acc);
    acc = detail::fmadd_avx2(decode8(_mm_srli_si128(codes_16_31, 8)),
                             detail::load_sanitized_f32_avx2(a + 24), acc);

    const float scaled = detail::hsum_avx2(acc) * scale;
    if (std::isfinite(scaled)) total += static_cast<double>(scaled);
  }

  if (rem > 0U) {
    total += static_cast<double>(dot_row_int4_scalar(
        weights + static_cast<size_t>(full_blocks) * kInt4BytesPerBlock,
        act + static_cast<size_t>(full_blocks) * kInt4BlockSize,
        rem));
  }
  return detail::finalize_dot(total);
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
NEMOCHONK_AVX512_DIAG_PUSH
inline float dot_row_int4_avx512(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  return detail::dot_row_nibble_vbmi_4x<kInt4BlockSize, kInt4BytesPerBlock, 2U>(
      weights, act, k,
      _mm512_load_si512(kInt4SignedLutInt8.data()),
      _mm512_loadu_ps(kInt4SignedLut.data()),
      1.0f,
      [](const uint8_t* p) noexcept {
        uint16_t d16 = 0;
        std::memcpy(&d16, p, sizeof(d16));
        return fp16_to_fp32(d16);
      },
      dot_row_int4_scalar);
}
NEMOCHONK_AVX512_DIAG_POP
#elif defined(__AVX512F__)
NEMOCHONK_AVX512_DIAG_PUSH
inline float dot_row_int4_avx512(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  const __m512 lut = _mm512_loadu_ps(kInt4SignedLut.data());
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  return detail::dot_row_avx512_4x<kInt4BlockSize, kInt4BytesPerBlock>(
      weights, act, k,
      [](const uint8_t* p) noexcept {
        uint16_t d16 = 0;
        std::memcpy(&d16, p, sizeof(d16));
        return fp16_to_fp32(d16);
      },
      [lut, mask0f](const uint8_t* p, const float* a) noexcept -> __m512 {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
        const __m128i lo_nib = _mm_and_si128(raw, mask0f);
        const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m512 w0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo_nib, hi_nib)), lut);
        const __m512 w1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo_nib, hi_nib)), lut);
        return _mm512_fmadd_ps(w1, detail::load_sanitized_f32_avx512(a + 16),
                               _mm512_mul_ps(w0, detail::load_sanitized_f32_avx512(a + 0)));
      },
      dot_row_int4_scalar);
}
NEMOCHONK_AVX512_DIAG_POP
#endif

inline float dot_row_int4(const uint8_t* weights, const float* act, uint32_t k) noexcept {
#if defined(__AVX512F__)
  return dot_row_int4_avx512(weights, act, k);
#elif defined(__AVX2__)
  return dot_row_int4_avx2(weights, act, k);
#else
  return dot_row_int4_scalar(weights, act, k);
#endif
}

// ============================================================================
// 2. Q8_0 (FP16 scale) and Q8_0_F32 (FP32 scale) Kernels (Scalar/AVX2/AVX-512)
// ============================================================================

namespace detail {

inline float dot_i8x32_scalar(const int8_t* qs, const float* act, uint32_t count) noexcept {
  float acc = 0.0f;
  for (uint32_t i = 0; i < count; ++i) {
    acc += static_cast<float>(qs[i]) * sanitize_finite_f32(act[i]);
  }
  return acc;
}

#if defined(__AVX2__)
inline float dot_i8x32_avx2(const int8_t* qs, const float* act) noexcept {
  __m256 acc = _mm256_setzero_ps();
  for (uint32_t c = 0; c < 4U; ++c) {
    const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + c * 8U));
    const __m256 w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
    const __m256 a = load_sanitized_f32_avx2(act + c * 8U);
    acc = fmadd_avx2(w, a, acc);
  }
  return hsum_avx2(acc);
}
#endif

#if defined(__AVX512F__)
NEMOCHONK_AVX512_DIAG_PUSH
inline __m512 dot_i8x32_zmm_avx512(const int8_t* qs, const float* act) noexcept {
  const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 0));
  const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16));
  return dot_i8x32_lanes_zmm(q0, q1, act);
}

inline float dot_i8x32_avx512(const int8_t* qs, const float* act) noexcept {
  return _mm512_reduce_add_ps(dot_i8x32_zmm_avx512(qs, act));
}
NEMOCHONK_AVX512_DIAG_POP
#endif

} // namespace detail

inline float dot_row_q8_0_scalar(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kQ8_0BlockSize;
  const uint32_t rem = k % kQ8_0BlockSize;

  for (uint32_t b = 0; b < full_blocks; ++b) {
    Q8_0Block blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(b) * kQ8_0BytesPerBlock, sizeof(blk));
    const float scale = fp16_to_fp32(blk.d_fp16);
    if (scale == 0.0f) continue;
    const float block_dot =
        detail::dot_i8x32_scalar(blk.qs, act + static_cast<size_t>(b) * kQ8_0BlockSize, 32U);
    const float scaled = block_dot * scale;
    if (std::isfinite(scaled)) total += static_cast<double>(scaled);
  }
  if (rem > 0U) {
    Q8_0Block blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(full_blocks) * kQ8_0BytesPerBlock, sizeof(blk));
    const float scale = fp16_to_fp32(blk.d_fp16);
    if (scale != 0.0f) {
      const float block_dot = detail::dot_i8x32_scalar(
          blk.qs, act + static_cast<size_t>(full_blocks) * kQ8_0BlockSize, rem);
      const float scaled = block_dot * scale;
      if (std::isfinite(scaled)) total += static_cast<double>(scaled);
    }
  }
  return detail::finalize_dot(total);
}

#if defined(__AVX2__)
inline float dot_row_q8_0_avx2(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kQ8_0BlockSize;
  const uint32_t rem = k % kQ8_0BlockSize;
  const size_t total_bytes = static_cast<size_t>(full_blocks) * kQ8_0BytesPerBlock;

  for (uint32_t b = 0; b < full_blocks; ++b) {
    const size_t offset = static_cast<size_t>(b) * kQ8_0BytesPerBlock;
    prefetch_cold_expert_nta(weights, offset, total_bytes);
    const uint8_t* blk_ptr = weights + offset;
    uint16_t d_fp16 = 0;
    std::memcpy(&d_fp16, blk_ptr, sizeof(d_fp16));
    const float scale = fp16_to_fp32(d_fp16);
    if (scale == 0.0f) continue;
    const float block_dot = detail::dot_i8x32_avx2(
        reinterpret_cast<const int8_t*>(blk_ptr + 2),
        act + static_cast<size_t>(b) * kQ8_0BlockSize);
    const float scaled = block_dot * scale;
    if (std::isfinite(scaled)) total += static_cast<double>(scaled);
  }
  if (rem > 0U) {
    total += static_cast<double>(dot_row_q8_0_scalar(
        weights + static_cast<size_t>(full_blocks) * kQ8_0BytesPerBlock,
        act + static_cast<size_t>(full_blocks) * kQ8_0BlockSize,
        rem));
  }
  return detail::finalize_dot(total);
}
#endif

#if defined(__AVX512F__)
NEMOCHONK_AVX512_DIAG_PUSH
inline float dot_row_q8_0_avx512(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  return detail::dot_row_avx512_4x<kQ8_0BlockSize, kQ8_0BytesPerBlock>(
      weights, act, k,
      [](const uint8_t* p) noexcept {
        uint16_t d16 = 0;
        std::memcpy(&d16, p, sizeof(d16));
        return fp16_to_fp32(d16);
      },
      [](const uint8_t* p, const float* a) noexcept -> __m512 {
        return detail::dot_i8x32_zmm_avx512(reinterpret_cast<const int8_t*>(p + 2), a);
      },
      dot_row_q8_0_scalar);
}
NEMOCHONK_AVX512_DIAG_POP
#endif

inline float dot_row_q8_0(const uint8_t* weights, const float* act, uint32_t k) noexcept {
#if defined(__AVX512F__)
  return dot_row_q8_0_avx512(weights, act, k);
#elif defined(__AVX2__)
  return dot_row_q8_0_avx2(weights, act, k);
#else
  return dot_row_q8_0_scalar(weights, act, k);
#endif
}

inline float dot_row_q8_0_f32_scalar(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kQ8_0BlockSize;
  const uint32_t rem = k % kQ8_0BlockSize;

  for (uint32_t b = 0; b < full_blocks; ++b) {
    Q8_0F32Block blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(b) * kQ8_0F32BytesPerBlock, sizeof(blk));
    const float scale = sanitize_finite_f32(blk.d_fp32);
    if (scale == 0.0f) continue;
    const float block_dot =
        detail::dot_i8x32_scalar(blk.qs, act + static_cast<size_t>(b) * kQ8_0BlockSize, 32U);
    const float scaled = block_dot * scale;
    if (std::isfinite(scaled)) total += static_cast<double>(scaled);
  }
  if (rem > 0U) {
    Q8_0F32Block blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(full_blocks) * kQ8_0F32BytesPerBlock, sizeof(blk));
    const float scale = sanitize_finite_f32(blk.d_fp32);
    if (scale != 0.0f) {
      const float block_dot = detail::dot_i8x32_scalar(
          blk.qs, act + static_cast<size_t>(full_blocks) * kQ8_0BlockSize, rem);
      const float scaled = block_dot * scale;
      if (std::isfinite(scaled)) total += static_cast<double>(scaled);
    }
  }
  return detail::finalize_dot(total);
}

#if defined(__AVX2__)
inline float dot_row_q8_0_f32_avx2(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kQ8_0BlockSize;
  const uint32_t rem = k % kQ8_0BlockSize;
  const size_t total_bytes = static_cast<size_t>(full_blocks) * kQ8_0F32BytesPerBlock;

  for (uint32_t b = 0; b < full_blocks; ++b) {
    const size_t offset = static_cast<size_t>(b) * kQ8_0F32BytesPerBlock;
    prefetch_cold_expert_nta(weights, offset, total_bytes);
    const uint8_t* blk_ptr = weights + offset;
    float d_fp32 = 0.0f;
    std::memcpy(&d_fp32, blk_ptr, sizeof(d_fp32));
    const float scale = sanitize_finite_f32(d_fp32);
    if (scale == 0.0f) continue;
    const float block_dot = detail::dot_i8x32_avx2(
        reinterpret_cast<const int8_t*>(blk_ptr + 4),
        act + static_cast<size_t>(b) * kQ8_0BlockSize);
    const float scaled = block_dot * scale;
    if (std::isfinite(scaled)) total += static_cast<double>(scaled);
  }
  if (rem > 0U) {
    total += static_cast<double>(dot_row_q8_0_f32_scalar(
        weights + static_cast<size_t>(full_blocks) * kQ8_0F32BytesPerBlock,
        act + static_cast<size_t>(full_blocks) * kQ8_0BlockSize,
        rem));
  }
  return detail::finalize_dot(total);
}
#endif

#if defined(__AVX512F__)
NEMOCHONK_AVX512_DIAG_PUSH
inline float dot_row_q8_0_f32_avx512(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  return detail::dot_row_avx512_4x<kQ8_0BlockSize, kQ8_0F32BytesPerBlock>(
      weights, act, k,
      [](const uint8_t* p) noexcept {
        float scale = 0.0f;
        std::memcpy(&scale, p, sizeof(scale));
        return sanitize_finite_f32(scale);
      },
      [](const uint8_t* p, const float* a) noexcept -> __m512 {
        return detail::dot_i8x32_zmm_avx512(reinterpret_cast<const int8_t*>(p + 4), a);
      },
      dot_row_q8_0_f32_scalar);
}
NEMOCHONK_AVX512_DIAG_POP
#endif

inline float dot_row_q8_0_f32(const uint8_t* weights, const float* act, uint32_t k) noexcept {
#if defined(__AVX512F__)
  return dot_row_q8_0_f32_avx512(weights, act, k);
#elif defined(__AVX2__)
  return dot_row_q8_0_f32_avx2(weights, act, k);
#else
  return dot_row_q8_0_f32_scalar(weights, act, k);
#endif
}

// ============================================================================
// 3. BlockGTQ_3_0b Dot-Product Kernels (3-bit packed: 8 values in 3 bytes,
//    block scale + zero-point per 64 elements, Scalar / AVX2 / AVX-512F / VBMI)
// ============================================================================

inline float dot_row_block_gtq3_scalar(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kBlockGtq3BlockSize;
  const uint32_t rem = k % kBlockGtq3BlockSize;

  for (uint32_t b = 0; b < full_blocks; ++b) {
    BlockGtq3Block blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(b) * kBlockGtq3BytesPerBlock, sizeof(blk));
    const float scale = fp16_to_fp32(blk.scale_fp16);
    const float zp = fp16_to_fp32(blk.zero_fp16);
    if (scale == 0.0f && zp == 0.0f) continue;

    const float* a = act + static_cast<size_t>(b) * kBlockGtq3BlockSize;
    float code_dot = 0.0f;
    float act_sum = 0.0f;
    for (uint32_t g = 0; g < 8U; ++g) {
      const uint32_t word = static_cast<uint32_t>(blk.qs[g * 3U + 0U]) |
                            (static_cast<uint32_t>(blk.qs[g * 3U + 1U]) << 8U) |
                            (static_cast<uint32_t>(blk.qs[g * 3U + 2U]) << 16U);
      for (uint32_t j = 0; j < 8U; ++j) {
        const uint32_t code = (word >> (3U * j)) & 0x07U;
        const float aj = sanitize_finite_f32(a[g * 8U + j]);
        code_dot += static_cast<float>(code) * aj;
        act_sum += aj;
      }
    }
    const float contrib = scale * code_dot + zp * act_sum;
    if (std::isfinite(contrib)) total += static_cast<double>(contrib);
  }

  if (rem > 0U) {
    BlockGtq3Block blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(full_blocks) * kBlockGtq3BytesPerBlock, sizeof(blk));
    const float scale = fp16_to_fp32(blk.scale_fp16);
    const float zp = fp16_to_fp32(blk.zero_fp16);
    if (scale != 0.0f || zp != 0.0f) {
      const float* a = act + static_cast<size_t>(full_blocks) * kBlockGtq3BlockSize;
      float code_dot = 0.0f;
      float act_sum = 0.0f;
      for (uint32_t i = 0; i < rem; ++i) {
        const uint32_t g = i >> 3U;
        const uint32_t j = i & 7U;
        const uint32_t word = static_cast<uint32_t>(blk.qs[g * 3U + 0U]) |
                              (static_cast<uint32_t>(blk.qs[g * 3U + 1U]) << 8U) |
                              (static_cast<uint32_t>(blk.qs[g * 3U + 2U]) << 16U);
        const uint32_t code = (word >> (3U * j)) & 0x07U;
        const float aj = sanitize_finite_f32(a[i]);
        code_dot += static_cast<float>(code) * aj;
        act_sum += aj;
      }
      const float contrib = scale * code_dot + zp * act_sum;
      if (std::isfinite(contrib)) total += static_cast<double>(contrib);
    }
  }
  return detail::finalize_dot(total);
}

#if defined(__AVX2__)
inline float dot_row_block_gtq3_avx2(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kBlockGtq3BlockSize;
  const uint32_t rem = k % kBlockGtq3BlockSize;
  const size_t total_bytes = static_cast<size_t>(full_blocks) * kBlockGtq3BytesPerBlock;

  const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
  const __m256i mask7 = _mm256_set1_epi32(7);

  for (uint32_t b = 0; b < full_blocks; ++b) {
    const size_t offset = static_cast<size_t>(b) * kBlockGtq3BytesPerBlock;
    prefetch_cold_expert_nta(weights, offset, total_bytes);
    const uint8_t* blk_ptr = weights + offset;
    uint16_t scale_fp16 = 0;
    uint16_t zero_fp16 = 0;
    std::memcpy(&scale_fp16, blk_ptr + 0, sizeof(scale_fp16));
    std::memcpy(&zero_fp16, blk_ptr + 2, sizeof(zero_fp16));
    const float scale = fp16_to_fp32(scale_fp16);
    const float zp = fp16_to_fp32(zero_fp16);
    if (scale == 0.0f && zp == 0.0f) continue;

    const uint8_t* qs = blk_ptr + 4;
    const float* a = act + static_cast<size_t>(b) * kBlockGtq3BlockSize;
    __m256 v_dot = _mm256_setzero_ps();
    __m256 v_sum = _mm256_setzero_ps();

    for (uint32_t g = 0; g < 8U; ++g) {
      const uint32_t word = static_cast<uint32_t>(qs[g * 3U + 0U]) |
                            (static_cast<uint32_t>(qs[g * 3U + 1U]) << 8U) |
                            (static_cast<uint32_t>(qs[g * 3U + 2U]) << 16U);
      const __m256i vword = _mm256_set1_epi32(static_cast<int>(word));
      const __m256i codes_i = _mm256_and_si256(_mm256_srlv_epi32(vword, shifts), mask7);
      const __m256 codes_f = _mm256_cvtepi32_ps(codes_i);
      const __m256 va = detail::load_sanitized_f32_avx2(a + g * 8U);
      v_dot = detail::fmadd_avx2(codes_f, va, v_dot);
      v_sum = _mm256_add_ps(v_sum, va);
    }

    const float contrib = scale * detail::hsum_avx2(v_dot) + zp * detail::hsum_avx2(v_sum);
    if (std::isfinite(contrib)) total += static_cast<double>(contrib);
  }

  if (rem > 0U) {
    total += static_cast<double>(dot_row_block_gtq3_scalar(
        weights + static_cast<size_t>(full_blocks) * kBlockGtq3BytesPerBlock,
        act + static_cast<size_t>(full_blocks) * kBlockGtq3BlockSize,
        rem));
  }
  return detail::finalize_dot(total);
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
NEMOCHONK_AVX512_DIAG_PUSH
// Zen 5 AVX-512 VBMI 3-bit unpack + 4-accumulator FMA + NTA prefetch for BlockGTQ_3_0b.
inline float dot_row_block_gtq3_avx512(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kBlockGtq3BlockSize;
  const uint32_t rem = k % kBlockGtq3BlockSize;
  const size_t total_bytes = static_cast<size_t>(full_blocks) * kBlockGtq3BytesPerBlock;

  const __m512i shifts = _mm512_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21,
                                           0, 3, 6, 9, 12, 15, 18, 21);
  const __m512i mask7 = _mm512_set1_epi32(7);
  constexpr __mmask64 kLane3ByteMask = 0x7777777777777777ULL;

  alignas(64) static constexpr uint8_t kPerm01[64] = {
       0, 1, 2, 0,  0, 1, 2, 0,  0, 1, 2, 0,  0, 1, 2, 0,
       0, 1, 2, 0,  0, 1, 2, 0,  0, 1, 2, 0,  0, 1, 2, 0,
       3, 4, 5, 0,  3, 4, 5, 0,  3, 4, 5, 0,  3, 4, 5, 0,
       3, 4, 5, 0,  3, 4, 5, 0,  3, 4, 5, 0,  3, 4, 5, 0,
  };
  alignas(64) static constexpr uint8_t kPerm23[64] = {
       6, 7, 8, 0,  6, 7, 8, 0,  6, 7, 8, 0,  6, 7, 8, 0,
       6, 7, 8, 0,  6, 7, 8, 0,  6, 7, 8, 0,  6, 7, 8, 0,
       9,10,11, 0,  9,10,11, 0,  9,10,11, 0,  9,10,11, 0,
       9,10,11, 0,  9,10,11, 0,  9,10,11, 0,  9,10,11, 0,
  };
  alignas(64) static constexpr uint8_t kPerm45[64] = {
      12,13,14, 0, 12,13,14, 0, 12,13,14, 0, 12,13,14, 0,
      12,13,14, 0, 12,13,14, 0, 12,13,14, 0, 12,13,14, 0,
      15,16,17, 0, 15,16,17, 0, 15,16,17, 0, 15,16,17, 0,
      15,16,17, 0, 15,16,17, 0, 15,16,17, 0, 15,16,17, 0,
  };
  alignas(64) static constexpr uint8_t kPerm67[64] = {
      18,19,20, 0, 18,19,20, 0, 18,19,20, 0, 18,19,20, 0,
      18,19,20, 0, 18,19,20, 0, 18,19,20, 0, 18,19,20, 0,
      21,22,23, 0, 21,22,23, 0, 21,22,23, 0, 21,22,23, 0,
      21,22,23, 0, 21,22,23, 0, 21,22,23, 0, 21,22,23, 0,
  };
  const __m512i p01 = _mm512_load_si512(kPerm01);
  const __m512i p23 = _mm512_load_si512(kPerm23);
  const __m512i p45 = _mm512_load_si512(kPerm45);
  const __m512i p67 = _mm512_load_si512(kPerm67);

  for (uint32_t b = 0; b < full_blocks; ++b) {
    const size_t offset = static_cast<size_t>(b) * kBlockGtq3BytesPerBlock;
    prefetch_cold_expert_nta(weights, offset, total_bytes);
    const uint8_t* blk_ptr = weights + offset;
    uint16_t scale_fp16 = 0;
    uint16_t zero_fp16 = 0;
    std::memcpy(&scale_fp16, blk_ptr + 0, sizeof(scale_fp16));
    std::memcpy(&zero_fp16, blk_ptr + 2, sizeof(zero_fp16));
    const float scale = fp16_to_fp32(scale_fp16);
    const float zp = fp16_to_fp32(zero_fp16);
    if (scale == 0.0f && zp == 0.0f) continue;

    // Load exact 24 packed bytes (16B + 8B) without out-of-bounds read
    const uint8_t* qs = blk_ptr + 4;
    const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i hi8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16));
    const __m512i raw_zmm = _mm512_castsi256_si512(
        _mm256_inserti128_si256(_mm256_castsi128_si256(lo16), hi8, 1));

    const __m512 c0 = _mm512_cvtepi32_ps(_mm512_and_si512(
        _mm512_srlv_epi32(_mm512_maskz_permutexvar_epi8(kLane3ByteMask, p01, raw_zmm), shifts), mask7));
    const __m512 c1 = _mm512_cvtepi32_ps(_mm512_and_si512(
        _mm512_srlv_epi32(_mm512_maskz_permutexvar_epi8(kLane3ByteMask, p23, raw_zmm), shifts), mask7));
    const __m512 c2 = _mm512_cvtepi32_ps(_mm512_and_si512(
        _mm512_srlv_epi32(_mm512_maskz_permutexvar_epi8(kLane3ByteMask, p45, raw_zmm), shifts), mask7));
    const __m512 c3 = _mm512_cvtepi32_ps(_mm512_and_si512(
        _mm512_srlv_epi32(_mm512_maskz_permutexvar_epi8(kLane3ByteMask, p67, raw_zmm), shifts), mask7));

    const float* a = act + static_cast<size_t>(b) * kBlockGtq3BlockSize;
    const __m512 a0 = detail::load_sanitized_f32_avx512(a + 0);
    const __m512 a1 = detail::load_sanitized_f32_avx512(a + 16);
    const __m512 a2 = detail::load_sanitized_f32_avx512(a + 32);
    const __m512 a3 = detail::load_sanitized_f32_avx512(a + 48);

    // 4 independent FMA/mul chains across the 64-element block
    const __m512 d0 = _mm512_mul_ps(c0, a0);
    const __m512 d1 = _mm512_mul_ps(c1, a1);
    const __m512 d2 = _mm512_mul_ps(c2, a2);
    const __m512 d3 = _mm512_mul_ps(c3, a3);

    const __m512 v_dot = _mm512_add_ps(_mm512_add_ps(d0, d1), _mm512_add_ps(d2, d3));
    const __m512 v_sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));

    const float contrib =
        scale * _mm512_reduce_add_ps(v_dot) + zp * _mm512_reduce_add_ps(v_sum);
    if (std::isfinite(contrib)) total += static_cast<double>(contrib);
  }

  if (rem > 0U) {
    total += static_cast<double>(dot_row_block_gtq3_scalar(
        weights + static_cast<size_t>(full_blocks) * kBlockGtq3BytesPerBlock,
        act + static_cast<size_t>(full_blocks) * kBlockGtq3BlockSize,
        rem));
  }
  return detail::finalize_dot(total);
}
NEMOCHONK_AVX512_DIAG_POP
#elif defined(__AVX512F__)
NEMOCHONK_AVX512_DIAG_PUSH
inline float dot_row_block_gtq3_avx512(const uint8_t* weights, const float* act, uint32_t k) noexcept {
  if (!weights || !act || k == 0U) return 0.0f;
  double total = 0.0;
  const uint32_t full_blocks = k / kBlockGtq3BlockSize;
  const uint32_t rem = k % kBlockGtq3BlockSize;
  const size_t total_bytes = static_cast<size_t>(full_blocks) * kBlockGtq3BytesPerBlock;

  const __m512i shifts = _mm512_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21,
                                           0, 3, 6, 9, 12, 15, 18, 21);
  const __m512i mask7 = _mm512_set1_epi32(7);

  for (uint32_t b = 0; b < full_blocks; ++b) {
    const size_t offset = static_cast<size_t>(b) * kBlockGtq3BytesPerBlock;
    prefetch_cold_expert_nta(weights, offset, total_bytes);
    const uint8_t* blk_ptr = weights + offset;
    uint16_t scale_fp16 = 0;
    uint16_t zero_fp16 = 0;
    std::memcpy(&scale_fp16, blk_ptr + 0, sizeof(scale_fp16));
    std::memcpy(&zero_fp16, blk_ptr + 2, sizeof(zero_fp16));
    const float scale = fp16_to_fp32(scale_fp16);
    const float zp = fp16_to_fp32(zero_fp16);
    if (scale == 0.0f && zp == 0.0f) continue;

    const uint8_t* qs = blk_ptr + 4;
    const float* a = act + static_cast<size_t>(b) * kBlockGtq3BlockSize;
    __m512 v_dot = _mm512_setzero_ps();
    __m512 v_sum = _mm512_setzero_ps();

    for (uint32_t g = 0; g < 8U; g += 2U) {
      const uint32_t w0 = static_cast<uint32_t>(qs[g * 3U + 0U]) |
                          (static_cast<uint32_t>(qs[g * 3U + 1U]) << 8U) |
                          (static_cast<uint32_t>(qs[g * 3U + 2U]) << 16U);
      const uint32_t w1 = static_cast<uint32_t>(qs[(g + 1U) * 3U + 0U]) |
                          (static_cast<uint32_t>(qs[(g + 1U) * 3U + 1U]) << 8U) |
                          (static_cast<uint32_t>(qs[(g + 1U) * 3U + 2U]) << 16U);
      const __m512i vwords = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(w0))),
          _mm256_set1_epi32(static_cast<int>(w1)), 1);
      const __m512i codes_i = _mm512_and_si512(_mm512_srlv_epi32(vwords, shifts), mask7);
      const __m512 codes_f = _mm512_cvtepi32_ps(codes_i);
      const __m512 va = detail::load_sanitized_f32_avx512(a + g * 8U);
      v_dot = _mm512_fmadd_ps(codes_f, va, v_dot);
      v_sum = _mm512_add_ps(v_sum, va);
    }

    const float contrib =
        scale * _mm512_reduce_add_ps(v_dot) + zp * _mm512_reduce_add_ps(v_sum);
    if (std::isfinite(contrib)) total += static_cast<double>(contrib);
  }

  if (rem > 0U) {
    total += static_cast<double>(dot_row_block_gtq3_scalar(
        weights + static_cast<size_t>(full_blocks) * kBlockGtq3BytesPerBlock,
        act + static_cast<size_t>(full_blocks) * kBlockGtq3BlockSize,
        rem));
  }
  return detail::finalize_dot(total);
}
NEMOCHONK_AVX512_DIAG_POP
#endif

inline float dot_row_block_gtq3(const uint8_t* weights, const float* act, uint32_t k) noexcept {
#if defined(__AVX512F__)
  return dot_row_block_gtq3_avx512(weights, act, k);
#elif defined(__AVX2__)
  return dot_row_block_gtq3_avx2(weights, act, k);
#else
  return dot_row_block_gtq3_scalar(weights, act, k);
#endif
}

// ============================================================================
// Pluggable ExpertDequantDotRegistry
// ============================================================================

using DotRowFn = float (*)(const uint8_t* weights, const float* act, uint32_t k);

struct DotKernelEntry {
  std::string codec_name;
  uint32_t block_size = 32;
  uint32_t bytes_per_block = 0;
  DotRowFn dot_row = nullptr;
  DotRowFn dot_row_scalar = nullptr;
  const char* active_isa = "scalar";
};

class ExpertDequantDotRegistry {
 public:
  ExpertDequantDotRegistry() { register_builtins(); }

  bool register_kernel(const DotKernelEntry& entry) {
    if (entry.codec_name.empty() || entry.dot_row == nullptr) return false;
    kernels_[entry.codec_name] = entry;
    return true;
  }

  bool register_kernel(std::string codec_name,
                       DotRowFn fn,
                       uint32_t block_size = 32,
                       uint32_t bytes_per_block = 0,
                       DotRowFn scalar_ref = nullptr,
                       const char* isa = "custom") {
    return register_kernel(DotKernelEntry{
        std::move(codec_name), block_size, bytes_per_block, fn, scalar_ref, isa});
  }

  const DotKernelEntry* find(std::string_view codec_name) const {
    auto it = kernels_.find(std::string(codec_name));
    if (it == kernels_.end()) return nullptr;
    return &it->second;
  }

  DotRowFn find_fn(std::string_view codec_name) const {
    const auto* entry = find(codec_name);
    return entry ? entry->dot_row : nullptr;
  }

  bool has_kernel(std::string_view codec_name) const { return find(codec_name) != nullptr; }

  std::vector<std::string> list_codecs() const {
    std::vector<std::string> out;
    out.reserve(kernels_.size());
    for (const auto& kv : kernels_) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
  }

  uint64_t row_stride_bytes(std::string_view codec_name, uint32_t k) const {
    const auto* entry = find(codec_name);
    if (!entry || entry->block_size == 0U || entry->bytes_per_block == 0U || k == 0U) return 0ULL;
    const uint64_t blocks = (static_cast<uint64_t>(k) + entry->block_size - 1ULL) / entry->block_size;
    return blocks * static_cast<uint64_t>(entry->bytes_per_block);
  }

  float dot_row(std::string_view codec_name,
                const uint8_t* weights,
                const float* act,
                uint32_t k,
                bool* ok = nullptr) const {
    const auto* entry = find(codec_name);
    if (!entry || !entry->dot_row) {
      if (ok) *ok = false;
      return 0.0f;
    }
    if (ok) *ok = true;
    return sanitize_finite_f32(entry->dot_row(weights, act, k));
  }

  // Row-major quantized GEMV: out[r] = dot(matrix_weights[r], act, k).
  // If row_stride_bytes_override == 0, stride is derived from block_size and bytes_per_block.
  bool gemv(std::string_view codec_name,
            const uint8_t* matrix_weights,
            uint64_t row_stride_bytes_override,
            const float* act,
            float* out,
            uint32_t rows,
            uint32_t k) const {
    const auto* entry = find(codec_name);
    if (!entry || !entry->dot_row || !matrix_weights || !act || !out) return false;
    const uint64_t stride = (row_stride_bytes_override != 0ULL)
                                ? row_stride_bytes_override
                                : row_stride_bytes(codec_name, k);
    if (rows > 0U && k > 0U && stride == 0ULL) return false;
    const DotRowFn fn = entry->dot_row;
    const size_t total_mat_bytes = static_cast<size_t>(rows) * static_cast<size_t>(stride);
    for (uint32_t r = 0; r < rows; ++r) {
      const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(stride);
      prefetch_cold_expert_nta(matrix_weights, row_off, total_mat_bytes);
      out[r] = sanitize_finite_f32(fn(matrix_weights + row_off, act, k));
    }
    return true;
  }

 private:
  void register_builtins() {
    const char* isa = active_simd_isa_name();
    register_kernel({"MXFP4", kMxfp4BlockSize, kMxfp4BytesPerBlock,
                     &dot_row_mxfp4, &dot_row_mxfp4_scalar, isa});
    register_kernel({"INT4", kInt4BlockSize, kInt4BytesPerBlock,
                     &dot_row_int4, &dot_row_int4_scalar, isa});
    register_kernel({"Q8_0", kQ8_0BlockSize, kQ8_0BytesPerBlock,
                     &dot_row_q8_0, &dot_row_q8_0_scalar, isa});
    register_kernel({"Q8_0_F32", kQ8_0BlockSize, kQ8_0F32BytesPerBlock,
                     &dot_row_q8_0_f32, &dot_row_q8_0_f32_scalar, isa});
    register_kernel({"BlockGTQ_3_0b", kBlockGtq3BlockSize, kBlockGtq3BytesPerBlock,
                     &dot_row_block_gtq3, &dot_row_block_gtq3_scalar, isa});
  }

  std::unordered_map<std::string, DotKernelEntry> kernels_;
};

// ============================================================================
// Bottleneck Cold-Expert FFN Helper (expert_latent=768 / expert_hidden=4096)
// + squared_relu_tanh_clamp16
// ============================================================================

struct BottleneckExpertDims {
  uint32_t latent_dim = kMoeExpertLatentDim; // 768 (4x narrower than d_model=3072)
  uint32_t hidden_dim = kMoeExpertHiddenDim; // 4096
};

struct BottleneckExpertWeights {
  const uint8_t* w_up = nullptr;         // [hidden_dim x latent_dim] quantized rows
  const uint8_t* w_down = nullptr;       // [latent_dim x hidden_dim] quantized rows
  uint64_t up_row_stride_bytes = 0;      // 0 => auto-derived from registry
  uint64_t down_row_stride_bytes = 0;    // 0 => auto-derived from registry
};

// Executes a single cold routed expert in bottleneck space:
//   h[j]        = squared_relu_tanh_clamp16(dot(w_up[j],   x_latent, latent_dim))
//   y_latent[i] = dot(w_down[i], h, hidden_dim)
// Quantization-agnostic: dispatches through `registry` for `codec_name`.
inline bool run_bottleneck_expert_ffn(const ExpertDequantDotRegistry& registry,
                                      std::string_view codec_name,
                                      const BottleneckExpertWeights& weights,
                                      const float* x_latent,
                                      float* y_latent,
                                      const BottleneckExpertDims& dims = BottleneckExpertDims{},
                                      std::vector<float>* scratch_hidden = nullptr) {
  if (!weights.w_up || !weights.w_down || !x_latent || !y_latent) return false;
  if (dims.latent_dim == 0U || dims.hidden_dim == 0U) return false;

  const auto* entry = registry.find(codec_name);
  if (!entry || !entry->dot_row) return false;

  const uint64_t up_stride = (weights.up_row_stride_bytes != 0ULL)
                                 ? weights.up_row_stride_bytes
                                 : registry.row_stride_bytes(codec_name, dims.latent_dim);
  const uint64_t down_stride = (weights.down_row_stride_bytes != 0ULL)
                                   ? weights.down_row_stride_bytes
                                   : registry.row_stride_bytes(codec_name, dims.hidden_dim);
  if (up_stride == 0ULL || down_stride == 0ULL) return false;

  std::vector<float> local_scratch;
  std::vector<float>& hidden = scratch_hidden ? *scratch_hidden : local_scratch;
  hidden.resize(dims.hidden_dim);

  const DotRowFn fn = entry->dot_row;
  const size_t total_up_bytes = static_cast<size_t>(dims.hidden_dim) * static_cast<size_t>(up_stride);
  for (uint32_t j = 0; j < dims.hidden_dim; ++j) {
    const size_t off = static_cast<size_t>(j) * static_cast<size_t>(up_stride);
    prefetch_cold_expert_nta(weights.w_up, off, total_up_bytes);
    const float pre = fn(weights.w_up + off, x_latent, dims.latent_dim);
    hidden[j] = squared_relu_tanh_clamp16(pre);
  }

  const size_t total_down_bytes = static_cast<size_t>(dims.latent_dim) * static_cast<size_t>(down_stride);
  for (uint32_t i = 0; i < dims.latent_dim; ++i) {
    const size_t off = static_cast<size_t>(i) * static_cast<size_t>(down_stride);
    prefetch_cold_expert_nta(weights.w_down, off, total_down_bytes);
    const float val = fn(weights.w_down + off, hidden.data(), dims.hidden_dim);
    y_latent[i] = sanitize_finite_f32(val);
  }
  return true;
}

// Accumulates weighted outputs of multiple routed cold experts in bottleneck latent space:
//   y_latent_accum[i] += pick.weight * FFN_expert(x_latent)[i]
inline bool accumulate_routed_cold_experts_ffn(
    const ExpertDequantDotRegistry& registry,
    std::string_view codec_name,
    const RoutedExpertPick* picks,
    uint32_t num_picks,
    const BottleneckExpertWeights* expert_weights_table,
    uint32_t num_experts_in_table,
    const float* x_latent,
    float* y_latent_accum,
    const BottleneckExpertDims& dims = BottleneckExpertDims{},
    bool zero_init_output = true) {
  if (!x_latent || !y_latent_accum || dims.latent_dim == 0U || dims.hidden_dim == 0U) return false;
  if (zero_init_output) {
    std::fill_n(y_latent_accum, dims.latent_dim, 0.0f);
  }
  if (num_picks == 0U) return true;
  if (!picks || !expert_weights_table) return false;

  std::vector<float> scratch_hidden(dims.hidden_dim);
  std::vector<float> expert_out(dims.latent_dim);

  for (uint32_t p = 0; p < num_picks; ++p) {
    const uint16_t eid = picks[p].expert_id;
    const float route_w = sanitize_finite_f32(picks[p].weight);
    if (eid >= num_experts_in_table) return false;
    if (route_w == 0.0f) continue;

    if (!run_bottleneck_expert_ffn(registry, codec_name, expert_weights_table[eid],
                                   x_latent, expert_out.data(), dims, &scratch_hidden)) {
      return false;
    }
    for (uint32_t i = 0; i < dims.latent_dim; ++i) {
      const float next = y_latent_accum[i] + route_w * expert_out[i];
      y_latent_accum[i] = sanitize_finite_f32(next);
    }
  }
  return true;
}

} // namespace strata::nemochonk::cpu

#undef NEMOCHONK_AVX512_DIAG_PUSH
#undef NEMOCHONK_AVX512_DIAG_POP

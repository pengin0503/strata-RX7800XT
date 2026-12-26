#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Fast Q8_1 Activation Quantizer + SNR/Error Verifier
//
// Drop-in C++20 header (namespace strata::glimmer::q8_fast) implementing:
//   - Align-safe 36-byte block_q8_1 (fp16 d, fp16 s = d * sum(qs), int8_t qs[32])
//   - Branchless zero-norm / NaN / Inf sanitization, FP16 max clamp (65504.0f)
//   - Optional #ifdef __AVX2__ fast path + portable C++20 reference path
//   - dequantize_row_q8_1_fast + measure_q8_1_snr_db + sum-invariant verifier
//   - Zero-allocation fused_centered_rmsnorm_q8_1_fast: (x/rms)*(1 + w_norm) -> Q8_1
//
// Model geometry constants (Muse Glimmer 1.5 30B):
//   - hidden_size       =  6656 -> 208 blocks ( 7488 bytes)
//   - intermediate_size = 19968 -> 624 blocks (22464 bytes)
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include "glimmer_quant_dequant.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace strata::glimmer::q8_fast {

// ============================================================================
// Format & Muse Glimmer 1.5 30B Geometry Constants
// ============================================================================
inline constexpr size_t kBlockSize = 32U;
inline constexpr size_t kBlockBytes = 36U;  // 2 (fp16 d) + 2 (fp16 s) + 32 (int8_t qs)
inline constexpr float kFp16Max = 65504.0f;

inline constexpr size_t kHiddenSize = 6656U;
inline constexpr size_t kHiddenBlocks = kHiddenSize / kBlockSize;        // 208
inline constexpr size_t kHiddenQ8Bytes = kHiddenBlocks * kBlockBytes;    // 7488

inline constexpr size_t kIntermediateSize = 19968U;
inline constexpr size_t kIntermediateBlocks = kIntermediateSize / kBlockSize;      // 624
inline constexpr size_t kIntermediateQ8Bytes = kIntermediateBlocks * kBlockBytes;  // 22464

inline constexpr size_t q8_1_row_bytes(size_t n_elems) noexcept {
  return (n_elems / kBlockSize) * kBlockBytes;
}

// Logical layout documentation (always serialized/deserialized via memcpy for
// strict align-safety across arbitrary byte spans).
struct BlockQ8_1 {
  uint16_t d_bits;            // IEEE-754 binary16 scale
  uint16_t s_bits;            // IEEE-754 binary16 d * sum(qs)
  int8_t qs[kBlockSize];      // symmetric INT8 quantized values in [-127, 127]
};
static_assert(sizeof(BlockQ8_1) == kBlockBytes, "block_q8_1 must be exactly 36 bytes");

// ============================================================================
// Align-Safe Little-Endian Helpers & High-Precision FP16 Converters
// ============================================================================
[[nodiscard]] inline uint16_t read_le_u16(const uint8_t* p) noexcept {
  return quant::read_le_u16(p);
}

inline void write_le_u16(uint8_t* p, uint16_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

// Branchless FP32 sanitization: maps NaN / +Inf / -Inf -> 0.0f.
[[nodiscard]] inline float sanitize_f32(float x) noexcept {
  return quant::sanitize_f32(x);
}

// IEEE-754 binary16 -> binary32 with NaN/Inf/-0.0/subnormal safety.
[[nodiscard]] inline float fp16_to_fp32_safe(uint16_t h) noexcept {
  return quant::fp16_to_fp32_safe(h);
}

// IEEE-754 binary32 -> binary16 using round-to-nearest-even (RNE) with
// NaN/Inf -> 0 and overflow clamped to +/- kFp16Max (0x7BFF / 0xFBFF).
[[nodiscard]] inline uint16_t fp32_to_fp16_rne_safe(float f) noexcept {
  f = sanitize_f32(f);
  if (f == 0.0f) {
    return 0U;
  }
  uint32_t bits = 0U;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16U) & 0x8000U);
  const int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127;
  uint32_t mant = bits & 0x007FFFFFU;

  if (exp > 15) {
    return static_cast<uint16_t>(sign | 0x7BFFU);
  }
  if (exp < -25) {
    return 0U;
  }
  if (exp < -14) {
    // Subnormal binary16 path with RNE rounding.
    mant |= 0x00800000U;
    const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
    const uint32_t rem_mask = (1U << shift) - 1U;
    const uint32_t half = 1U << (shift - 1U);
    const uint32_t rem = mant & rem_mask;
    uint32_t sub = mant >> shift;
    if (rem > half || (rem == half && (sub & 1U) != 0U)) {
      ++sub;
    }
    if (sub == 0U) {
      return 0U;
    }
    if (sub >= 0x0400U) {
      // Rounded up into smallest normal (exp = -14 -> biased 1, mant = 0).
      return static_cast<uint16_t>(sign | 0x0400U);
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
  }

  // Normal binary16 path with RNE rounding.
  const uint32_t rem = mant & 0x1FFFU;
  uint32_t hmant = mant >> 13U;
  if (rem > 0x1000U || (rem == 0x1000U && (hmant & 1U) != 0U)) {
    ++hmant;
  }
  int32_t hexp = exp + 15;
  if (hmant >= 0x0400U) {
    hmant = 0U;
    ++hexp;
  }
  if (hexp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFU);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(hexp) << 10U) |
                               static_cast<uint16_t>(hmant));
}

// ============================================================================
// Single-Block Q8_1 Quantizer (Portable Reference + AVX2 Fast Path)
// ============================================================================
namespace detail {

inline void quantize_block_q8_1_scalar(const float* src, uint8_t* dst_blk) noexcept {
  float clean[kBlockSize];
  float amax = 0.0f;
  for (size_t j = 0U; j < kBlockSize; ++j) {
    const float v = sanitize_f32(src[j]);
    clean[j] = v;
    const float av = std::fabs(v);
    amax = (av > amax) ? av : amax;
  }

  const float d_raw = std::min(amax * (1.0f / 127.0f), kFp16Max);
  const uint16_t d_bits = fp32_to_fp16_rne_safe(d_raw);
  const float d_q = fp16_to_fp32_safe(d_bits);
  const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;

  int32_t sum_qs = 0;
  int8_t qs[kBlockSize];
  for (size_t j = 0U; j < kBlockSize; ++j) {
    const float scaled = clean[j] * inv_d;
    // Wave s11p33/s11p39: Clamp in float BEFORE int32_t cast to prevent UB/sign-flip on outliers,
    // matching AVX2 _mm256_cvtps_epi32 bit-for-bit on exact .5 ties.
    const float rounded = std::clamp(std::nearbyint(scaled), -127.0f, 127.0f);
    const int32_t q_clamped = std::isfinite(rounded) ? static_cast<int32_t>(rounded) : 0;
    qs[j] = static_cast<int8_t>(q_clamped);
    sum_qs += q_clamped;
  }

  const float s = static_cast<float>(std::clamp(
      static_cast<double>(d_q) * static_cast<double>(sum_qs),
      -static_cast<double>(kFp16Max), static_cast<double>(kFp16Max)));
  const uint16_t s_bits = fp32_to_fp16_rne_safe(s);

  write_le_u16(dst_blk, d_bits);
  write_le_u16(dst_blk + 2U, s_bits);
  std::memcpy(dst_blk + 4U, qs, kBlockSize);
}

#if defined(__AVX2__)
inline __m256 sanitize_f32_avx2(__m256 x) noexcept {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 exp_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000));
  const __m256 abs_x = _mm256_and_ps(x, abs_mask);
  const __m256 finite_mask = _mm256_cmp_ps(abs_x, exp_mask, _CMP_LT_OQ);
  return _mm256_and_ps(x, finite_mask);
}

inline float hmax_abs_avx2(__m256 v) noexcept {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 a = _mm256_and_ps(v, abs_mask);
  __m128 hi = _mm256_extractf128_ps(a, 1);
  __m128 lo = _mm256_castps256_ps128(a);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
  return _mm_cvtss_f32(m);
}

inline void quantize_block_q8_1_avx2(const float* src, uint8_t* dst_blk) noexcept {
  const __m256 v0 = sanitize_f32_avx2(_mm256_loadu_ps(src + 0));
  const __m256 v1 = sanitize_f32_avx2(_mm256_loadu_ps(src + 8));
  const __m256 v2 = sanitize_f32_avx2(_mm256_loadu_ps(src + 16));
  const __m256 v3 = sanitize_f32_avx2(_mm256_loadu_ps(src + 24));

  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
  const __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
  const float amax = hmax_abs_avx2(_mm256_max_ps(m01, m23));

  const float d_raw = std::min(amax * (1.0f / 127.0f), kFp16Max);
  const uint16_t d_bits = fp32_to_fp16_rne_safe(d_raw);
  const float d_q = fp16_to_fp32_safe(d_bits);
  const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;

  const __m256 vinv = _mm256_set1_ps(inv_d);
  const __m256 vmin = _mm256_set1_ps(-127.0f);
  const __m256 vmax = _mm256_set1_ps(127.0f);

  const __m256i q0 = _mm256_cvtps_epi32(
      _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(v0, vinv))));
  const __m256i q1 = _mm256_cvtps_epi32(
      _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(v1, vinv))));
  const __m256i q2 = _mm256_cvtps_epi32(
      _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(v2, vinv))));
  const __m256i q3 = _mm256_cvtps_epi32(
      _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(v3, vinv))));

  // Horizontal int32 sum of all 32 quantized values.
  const __m256i qsum = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
  __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(qsum), _mm256_extracti128_si256(qsum, 1));
  s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
  s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
  const int32_t sum_qs = _mm_cvtsi128_si32(s128);

  // Wave s11p34: Pack 4x8 int32 -> 32 int8 using 1x vpermd instead of 3x vpermq.
  const __m256i p01 = _mm256_packs_epi32(q0, q1);
  const __m256i p23 = _mm256_packs_epi32(q2, q3);
  const __m256i packed = _mm256_permutevar8x32_epi32(
      _mm256_packs_epi16(p01, p23), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));

  const float s = static_cast<float>(std::clamp(
      static_cast<double>(d_q) * static_cast<double>(sum_qs),
      -static_cast<double>(kFp16Max), static_cast<double>(kFp16Max)));
  const uint16_t s_bits = fp32_to_fp16_rne_safe(s);

  write_le_u16(dst_blk, d_bits);
  write_le_u16(dst_blk + 2U, s_bits);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blk + 4U), packed);
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
inline __m512 sanitize_f32_avx512(__m512 x) noexcept {
  const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
  const __mmask16 finite_mask = _mm512_cmpneq_epi32_mask(
      _mm512_and_si512(_mm512_castps_si512(x), exp_mask), exp_mask);
  return _mm512_maskz_mov_ps(finite_mask, x);
}

inline void quantize_block_q8_1_avx512(const float* src, uint8_t* dst_blk) noexcept {
  const __m512 v0 = sanitize_f32_avx512(_mm512_loadu_ps(src + 0));
  const __m512 v1 = sanitize_f32_avx512(_mm512_loadu_ps(src + 16));

  const __m512 abs_max = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
  const float amax = _mm512_reduce_max_ps(abs_max);

  const float d_raw = std::min(amax * (1.0f / 127.0f), kFp16Max);
  const uint16_t d_bits = fp32_to_fp16_rne_safe(d_raw);
  const float d_q = fp16_to_fp32_safe(d_bits);
  const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;

  const __m512 vinv = _mm512_set1_ps(inv_d);
  const __m512 vmin = _mm512_set1_ps(-127.0f);
  const __m512 vmax = _mm512_set1_ps(127.0f);

  const __m512i q0 = _mm512_cvtps_epi32(
      _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v0, vinv))));
  const __m512i q1 = _mm512_cvtps_epi32(
      _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v1, vinv))));

  const int32_t sum_qs = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));

  // Narrow 2x16 int32 (clamped to [-127, 127]) -> 32 int8 with zero cross-lane permutes.
  const __m128i b0 = _mm512_cvtepi32_epi8(q0);
  const __m128i b1 = _mm512_cvtepi32_epi8(q1);

  const float s = static_cast<float>(std::clamp(
      static_cast<double>(d_q) * static_cast<double>(sum_qs),
      -static_cast<double>(kFp16Max), static_cast<double>(kFp16Max)));
  const uint16_t s_bits = fp32_to_fp16_rne_safe(s);

  write_le_u16(dst_blk, d_bits);
  write_le_u16(dst_blk + 2U, s_bits);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_blk + 4U), b0);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_blk + 20U), b1);
}
#endif

inline void quantize_block_q8_1(const float* src, uint8_t* dst_blk) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
  quantize_block_q8_1_avx512(src, dst_blk);
#elif defined(__AVX2__)
  quantize_block_q8_1_avx2(src, dst_blk);
#else
  quantize_block_q8_1_scalar(src, dst_blk);
#endif
}

inline void dequantize_block_q8_1_scalar(const uint8_t* src_blk, float* dst) noexcept {
  const float d = fp16_to_fp32_safe(read_le_u16(src_blk));
  int8_t qs[kBlockSize];
  std::memcpy(qs, src_blk + 4U, kBlockSize);
  for (size_t j = 0U; j < kBlockSize; ++j) {
    dst[j] = d * static_cast<float>(qs[j]);
  }
}

#if defined(__AVX2__)
inline void dequantize_block_q8_1_avx2(const uint8_t* src_blk, float* dst) noexcept {
  const float d = fp16_to_fp32_safe(read_le_u16(src_blk));
  const __m256 vd = _mm256_set1_ps(d);
  const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_blk + 4U));
  const __m128i lo128 = _mm256_castsi256_si128(raw);
  const __m128i hi128 = _mm256_extracti128_si256(raw, 1);

  const __m256 f0 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128)));
  const __m256 f1 = _mm256_mul_ps(
      vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8))));
  const __m256 f2 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128)));
  const __m256 f3 = _mm256_mul_ps(
      vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8))));

  _mm256_storeu_ps(dst + 0, f0);
  _mm256_storeu_ps(dst + 8, f1);
  _mm256_storeu_ps(dst + 16, f2);
  _mm256_storeu_ps(dst + 24, f3);
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
inline void dequantize_block_q8_1_avx512(const uint8_t* src_blk, float* dst) noexcept {
  const float d = fp16_to_fp32_safe(read_le_u16(src_blk));
  const __m512 vd = _mm512_set1_ps(d);
  const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_blk + 4U));
  const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_blk + 20U));
  _mm512_storeu_ps(dst + 0, _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b0))));
  _mm512_storeu_ps(dst + 16, _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b1))));
}
#endif

}  // namespace detail

// ============================================================================
// Public API
// ============================================================================

// Returns true if compiled with AVX2 fast path enabled.
[[nodiscard]] inline constexpr bool has_avx2_fast_path() noexcept {
#if defined(__AVX2__)
  return true;
#else
  return false;
#endif
}

// Quantizes a row of floats (size must be a multiple of 32) into align-safe
// 36-byte Q8_1 blocks in dst_bytes.
[[nodiscard]] inline bool quantize_row_q8_1_fast(std::span<const float> src,
                                                 std::span<uint8_t> dst_bytes) noexcept {
  const size_t n = src.size();
  if ((n % kBlockSize) != 0U) {
    return false;
  }
  const size_t nb = n / kBlockSize;
  if (nb == 0U) {
    return true;
  }
  if (dst_bytes.size() / kBlockBytes < nb) {
    return false;
  }
  const float* s_ptr = src.data();
  uint8_t* d_ptr = dst_bytes.data();
  for (size_t b = 0U; b < nb; ++b) {
    detail::quantize_block_q8_1(s_ptr + b * kBlockSize, d_ptr + b * kBlockBytes);
  }
  return true;
}

// Dequantizes align-safe 36-byte Q8_1 blocks back to float32.
[[nodiscard]] inline bool dequantize_row_q8_1_fast(std::span<const uint8_t> src_bytes,
                                                   std::span<float> dst) noexcept {
  const size_t n = dst.size();
  if ((n % kBlockSize) != 0U) {
    return false;
  }
  const size_t nb = n / kBlockSize;
  if (nb == 0U) {
    return true;
  }
  if (src_bytes.size() / kBlockBytes < nb) {
    return false;
  }
  const uint8_t* s_ptr = src_bytes.data();
  float* d_ptr = dst.data();
  for (size_t b = 0U; b < nb; ++b) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    detail::dequantize_block_q8_1_avx512(s_ptr + b * kBlockBytes, d_ptr + b * kBlockSize);
#elif defined(__AVX2__)
    detail::dequantize_block_q8_1_avx2(s_ptr + b * kBlockBytes, d_ptr + b * kBlockSize);
#else
    detail::dequantize_block_q8_1_scalar(s_ptr + b * kBlockBytes, d_ptr + b * kBlockSize);
#endif
  }
  return true;
}

// Error summary returned by measure_q8_1_error_metrics.
struct Q8_1ErrorMetrics {
  double snr_db = 0.0;
  double mse = 0.0;
  double rmse = 0.0;
  double max_abs_err = 0.0;
  double signal_energy = 0.0;
  double noise_energy = 0.0;
};

[[nodiscard]] inline Q8_1ErrorMetrics measure_q8_1_error_metrics(
    std::span<const float> orig, std::span<const float> recon) noexcept {
  Q8_1ErrorMetrics out{};
  if (orig.size() != recon.size() || orig.empty()) {
    return out;
  }
  double sig = 0.0;
  double noise = 0.0;
  double max_err = 0.0;
  const size_t n = orig.size();
  for (size_t i = 0U; i < n; ++i) {
    const double o = static_cast<double>(sanitize_f32(orig[i]));
    const double r = static_cast<double>(sanitize_f32(recon[i]));
    const double e = o - r;
    sig += o * o;
    noise += e * e;
    const double ae = std::fabs(e);
    if (ae > max_err) {
      max_err = ae;
    }
  }
  out.signal_energy = sig;
  out.noise_energy = noise;
  out.mse = noise / static_cast<double>(n);
  out.rmse = std::sqrt(out.mse);
  out.max_abs_err = max_err;
  if (noise == 0.0) {
    out.snr_db = std::numeric_limits<double>::infinity();
  } else if (sig == 0.0) {
    out.snr_db = -std::numeric_limits<double>::infinity();
  } else {
    out.snr_db = 10.0 * std::log10(sig / noise);
  }
  return out;
}

// Convenience SNR (dB) verifier.
[[nodiscard]] inline double measure_q8_1_snr_db(std::span<const float> orig,
                                                std::span<const float> recon) noexcept {
  return measure_q8_1_error_metrics(orig, recon).snr_db;
}

// Verifies the exact block_q8_1 invariant: stored s_bits == fp16(d * sum(qs))
// across all blocks (bit-exact match after FP16 rounding of d * sum(qs)).
[[nodiscard]] inline bool verify_q8_1_sum_invariant(std::span<const uint8_t> q8_bytes,
                                                    size_t n_elems) noexcept {
  if ((n_elems % kBlockSize) != 0U || q8_bytes.size() < q8_1_row_bytes(n_elems)) {
    return false;
  }
  const size_t nb = n_elems / kBlockSize;
  const uint8_t* ptr = q8_bytes.data();
  for (size_t b = 0U; b < nb; ++b) {
    const uint8_t* blk = ptr + b * kBlockBytes;
    const uint16_t d_bits = read_le_u16(blk);
    const uint16_t s_bits = read_le_u16(blk + 2U);
    const float d = fp16_to_fp32_safe(d_bits);
    int8_t qs[kBlockSize];
    std::memcpy(qs, blk + 4U, kBlockSize);
    int32_t sum_qs = 0;
    for (size_t j = 0U; j < kBlockSize; ++j) {
      sum_qs += static_cast<int32_t>(qs[j]);
    }
    const float expected_s = static_cast<float>(std::clamp(
        static_cast<double>(d) * static_cast<double>(sum_qs),
        -static_cast<double>(kFp16Max), static_cast<double>(kFp16Max)));
    const uint16_t expected_s_bits = fp32_to_fp16_rne_safe(expected_s);
    if (s_bits != expected_s_bits) {
      return false;
    }
  }
  return true;
}

// Fused Centered RMSNorm + Q8_1 quantization with zero heap allocations:
//   y[i] = (x[i] / sqrt(mean(x^2) + eps)) * (1.0f + w_norm[i])
//   dst_bytes <- quantize_q8_1(y)
// Writes directly into 36-byte Q8_1 blocks using only a 32-float stack buffer.
[[nodiscard]] inline bool fused_centered_rmsnorm_q8_1_fast(
    std::span<const float> x,
    std::span<const float> w_norm,
    float eps,
    std::span<uint8_t> dst_bytes) noexcept {
  const size_t n = x.size();
  if (n == 0U || (n % kBlockSize) != 0U || w_norm.size() != n) {
    return false;
  }
  if (dst_bytes.size() < q8_1_row_bytes(n)) {
    return false;
  }
  const float safe_eps = (std::isfinite(eps) && eps >= 0.0f) ? eps : 1e-5f;

  double sum_sq = 0.0;
  const float* x_ptr = x.data();
  size_t i = 0U;
#if defined(__AVX512F__) && defined(__AVX512BW__)
  __m512d acc0 = _mm512_setzero_pd();
  __m512d acc1 = _mm512_setzero_pd();
  for (; i + 16U <= n; i += 16U) {
    const __m512 vx = detail::sanitize_f32_avx512(_mm512_loadu_ps(x_ptr + i));
    const __m512d lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vx));
    const __m512d hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vx, 1));
    acc0 = _mm512_fmadd_pd(lo, lo, acc0);
    acc1 = _mm512_fmadd_pd(hi, hi, acc1);
  }
  sum_sq = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
#endif
  for (; i < n; ++i) {
    const double v = static_cast<double>(sanitize_f32(x_ptr[i]));
    sum_sq += v * v;
  }
  const double mean_sq = sum_sq / static_cast<double>(n);
  // Wave s11p39: Guard denom == 0 (when eps == 0 and input is all zeros) to avoid +Inf/NaN.
  const double denom = mean_sq + static_cast<double>(safe_eps);
  const float inv_rms = (denom > 0.0) ? static_cast<float>(1.0 / std::sqrt(denom)) : 0.0f;

  alignas(64) float buf[kBlockSize];
  const float* w_ptr = w_norm.data();
  uint8_t* d_ptr = dst_bytes.data();
  const size_t nb = n / kBlockSize;
#if defined(__AVX512F__) && defined(__AVX512BW__)
  const __m512 v_inv = _mm512_set1_ps(inv_rms);
  const __m512 v_one = _mm512_set1_ps(1.0f);
  for (size_t b = 0U; b < nb; ++b) {
    const size_t base = b * kBlockSize;
    const __m512 x0 = detail::sanitize_f32_avx512(_mm512_loadu_ps(x_ptr + base));
    const __m512 w0 = detail::sanitize_f32_avx512(_mm512_loadu_ps(w_ptr + base));
    const __m512 x1 = detail::sanitize_f32_avx512(_mm512_loadu_ps(x_ptr + base + 16U));
    const __m512 w1 = detail::sanitize_f32_avx512(_mm512_loadu_ps(w_ptr + base + 16U));
    const __m512 y0 = detail::sanitize_f32_avx512(
        _mm512_mul_ps(_mm512_mul_ps(x0, v_inv), _mm512_add_ps(v_one, w0)));
    const __m512 y1 = detail::sanitize_f32_avx512(
        _mm512_mul_ps(_mm512_mul_ps(x1, v_inv), _mm512_add_ps(v_one, w1)));
    _mm512_store_ps(buf, y0);
    _mm512_store_ps(buf + 16U, y1);
    detail::quantize_block_q8_1_avx512(buf, d_ptr + b * kBlockBytes);
  }
#else
  for (size_t b = 0U; b < nb; ++b) {
    const size_t base = b * kBlockSize;
    for (size_t j = 0U; j < kBlockSize; ++j) {
      const float xi = sanitize_f32(x_ptr[base + j]);
      const float wi = sanitize_f32(w_ptr[base + j]);
      buf[j] = sanitize_f32((xi * inv_rms) * (1.0f + wi));
    }
    detail::quantize_block_q8_1(buf, d_ptr + b * kBlockBytes);
  }
#endif
  return true;
}

}  // namespace strata::glimmer::q8_fast

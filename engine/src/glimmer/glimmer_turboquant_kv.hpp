#pragma once

// ============================================================================
// glimmer_turboquant_kv.hpp
// TurboQuant KV Cache Compression for Meta Muse Glimmer 1.5 30B
// (head_dim = 128, 13 Global NoPE layers, RX 7800 XT 16 GB VRAM / ROCm 10.2)
//
// Reference math:
//   - TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate
//     (arXiv:2504.19874, ICLR 2026)
//   - domvox/llama.cpp-turboquant-hip (ggml/src/ggml-cuda/turbo-quant.cuh)
//
// Block formats (per single head_dim=128 vector, align-safe via std::memcpy):
//   - BlockTurbo3_0: 2-bit Lloyd-Max PolarQuant + 1-bit QJL residual sign
//                    + FP16 norm/rnorm = 52 B/head (3.25 bpw)
//   - BlockTurbo4_0: 3-bit Lloyd-Max PolarQuant + 1-bit QJL residual sign
//                    + FP16 norm/rnorm = 68 B/head (4.25 bpw)
// ============================================================================

#include "glimmer_config.hpp"

#if defined(__has_include)
#if __has_include("strata/quant/fp16.hpp")
#include "strata/quant/fp16.hpp"
#else
#include "../../include/strata/quant/fp16.hpp"
#endif
#else
#include "../../include/strata/quant/fp16.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include <limits>

namespace strata::glimmer::turboquant {

// ============================================================================
// Core Constants (Meta Muse Glimmer 1.5 30B Global Layers)
// ============================================================================
inline constexpr uint32_t kHeadDim = GlimmerConfig::kHeadDim;              // 128
inline constexpr uint32_t kNumKvHeads = GlimmerConfig::kNumKvHeads;        // 2
inline constexpr uint32_t kNumGlobalLayers = GlimmerConfig::kNumGlobalLayers;  // 13
inline constexpr float kInvSqrt128 = 0.08838834764831845f;                 // 1 / sqrt(128)
inline constexpr float kSqrtPiOver2 = 1.2533141373155001f;                 // sqrt(pi / 2)
inline constexpr float kQjlScaleFactor = kSqrtPiOver2 * kInvSqrt128;       // sqrt(pi / 2) / sqrt(128)
inline constexpr float kMaxFp16Scale = 65504.0f;

// ============================================================================
// Lloyd-Max Optimal Centroids & Decision Midpoints for N(0, 1/128)
// Matching domvox/llama.cpp-turboquant-hip (ggml/src/ggml-cuda/turbo-quant.cuh)
// ============================================================================
inline constexpr std::array<float, 4> kCentroids2Bit = {
    -0.133462f, -0.039994f, 0.039994f, 0.133462f
};

inline constexpr std::array<float, 3> kMidpoints2Bit = {
    -0.086728f, 0.0f, 0.086728f
};

inline constexpr std::array<float, 8> kCentroids3Bit = {
    -0.190685f, -0.117832f, -0.065717f, -0.021460f,
     0.021460f,  0.065717f,  0.117832f,  0.190685f
};

inline constexpr std::array<float, 7> kMidpoints3Bit = {
    -0.154259f, -0.091775f, -0.043589f, 0.0f,
     0.043589f,  0.091775f,  0.154259f
};

// Wave s11p53: Optimal 16-level Lloyd-Max codebook for N(0, 1/128) (MSE=0.009501, SQNR=20.22 dB;
// improves +3.29 dB over previous compressed codebook, matching RedStrata TurboQuant-4).
inline constexpr std::array<float, 16> kCentroids4Bit = {
    -0.241537f, -0.182886f, -0.143026f, -0.111045f,
    -0.083300f, -0.058056f, -0.034303f, -0.011350f,
     0.011350f,  0.034303f,  0.058056f,  0.083300f,
     0.111045f,  0.143026f,  0.182886f,  0.241537f
};

inline constexpr std::array<float, 15> kMidpoints4Bit = {
    -0.212212f, -0.162956f, -0.127036f, -0.097172f,
    -0.070678f, -0.046179f, -0.022826f,  0.000000f,
     0.022826f,  0.046179f,  0.070678f,  0.097172f,
     0.127036f,  0.162956f,  0.212212f
};

// ============================================================================
// Deterministic WHT Sign-Flip Vectors (seed=42)
// Exact match to domvox/llama.cpp-turboquant-hip TURBO_WHT_SIGNS1 / SIGNS2
// ============================================================================
inline constexpr std::array<float, 128> kWhtSigns1 = {
    -1.0f,  1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f,  1.0f,  1.0f,  1.0f,  1.0f,  1.0f,
     1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f, -1.0f, -1.0f,
    -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,
     1.0f,  1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    -1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f,  1.0f,  1.0f,
     1.0f, -1.0f, -1.0f,  1.0f,  1.0f,  1.0f, -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f,
    -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f,
     1.0f, -1.0f,  1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f
};

inline constexpr std::array<float, 128> kWhtSigns2 = {
     1.0f,  1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f,
     1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,  1.0f,
     1.0f,  1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f,  1.0f,  1.0f, -1.0f,
     1.0f, -1.0f,  1.0f,  1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f,  1.0f,
     1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f,  1.0f,
    -1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f,
     1.0f, -1.0f,  1.0f,  1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f, -1.0f,  1.0f,
    -1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f
};

// Independent sign-flip vectors for the orthogonal QJL residual projection
// (deterministic splitmix64-derived +/-1 sequence, seed=0x517cc1b727220a95ULL)
[[nodiscard]] constexpr std::array<float, 128> make_qjl_signs(uint64_t seed) noexcept {
  std::array<float, 128> signs{};
  uint64_t s = seed;
  for (size_t i = 0; i < 128; ++i) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31U);
    signs[i] = ((z & 1ULL) != 0ULL) ? 1.0f : -1.0f;
  }
  return signs;
}

inline constexpr std::array<float, 128> kQjlSigns1 = make_qjl_signs(0x517cc1b727220a95ULL);
inline constexpr std::array<float, 128> kQjlSigns2 = make_qjl_signs(0x9e3779b97f4a7c15ULL);

// ============================================================================
// Align-safe scalar helpers & NaN/Inf guards
// ============================================================================
[[nodiscard]] inline float sanitize_finite(float v) noexcept {
  return std::isfinite(v) ? v : 0.0f;
}

[[nodiscard]] inline uint16_t read_u16_aligned(const void* ptr) noexcept {
  uint16_t val = 0;
  std::memcpy(&val, ptr, sizeof(val));
  return val;
}

inline void write_u16_aligned(void* ptr, uint16_t val) noexcept {
  std::memcpy(ptr, &val, sizeof(val));
}

[[nodiscard]] inline float load_fp16_safe(const uint16_t* ptr) noexcept {
  const float v = strata::quant::fp16_to_fp32(read_u16_aligned(ptr));
  return sanitize_finite(v);
}

inline void store_fp16_safe(uint16_t* ptr, float v) noexcept {
  const float clamped = std::clamp(sanitize_finite(v), 0.0f, kMaxFp16Scale);
  write_u16_aligned(ptr, strata::quant::fp32_to_fp16(clamped));
}

// ============================================================================
// Deterministic Fast Walsh-Hadamard Transform (O(n log n) = 896 ops for n=128)
// ============================================================================
inline void fwht_128_inplace(float* x) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
  // Wave s11p35: All 128 floats resident in 16 YMM registers (zero intermediate spills, ~12.5x, bit-exact).
  const __m256 s1 = _mm256_setr_ps(1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f);
  const __m256 s2 = _mm256_setr_ps(1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f);
  const __m256 s3 = _mm256_setr_ps(1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f);
  const __m256 inv = _mm256_set1_ps(kInvSqrt128);
  __m256 v[16];
  for (int i = 0; i < 16; ++i) {
    __m256 r = _mm256_loadu_ps(x + i * 8);
    r = _mm256_fmadd_ps(r, s1, _mm256_permute_ps(r, 0xB1));
    r = _mm256_fmadd_ps(r, s2, _mm256_permute_ps(r, 0x4E));
    r = _mm256_fmadd_ps(r, s3, _mm256_permute2f128_ps(r, r, 0x01));
    v[i] = r;
  }
  for (int i = 0; i < 16; i += 2) {
    const __m256 a = v[i], b = v[i + 1];
    v[i] = _mm256_add_ps(a, b);
    v[i + 1] = _mm256_sub_ps(a, b);
  }
  for (int i = 0; i < 16; i += 4) {
    for (int j = 0; j < 2; ++j) {
      const __m256 a = v[i + j], b = v[i + j + 2];
      v[i + j] = _mm256_add_ps(a, b);
      v[i + j + 2] = _mm256_sub_ps(a, b);
    }
  }
  for (int i = 0; i < 16; i += 8) {
    for (int j = 0; j < 4; ++j) {
      const __m256 a = v[i + j], b = v[i + j + 4];
      v[i + j] = _mm256_add_ps(a, b);
      v[i + j + 4] = _mm256_sub_ps(a, b);
    }
  }
  for (int j = 0; j < 8; ++j) {
    const __m256 a = v[j], b = v[j + 8];
    _mm256_storeu_ps(x + j * 8, _mm256_mul_ps(_mm256_add_ps(a, b), inv));
    _mm256_storeu_ps(x + (j + 8) * 8, _mm256_mul_ps(_mm256_sub_ps(a, b), inv));
  }
#else
  for (size_t h = 1; h < kHeadDim; h <<= 1U) {
    for (size_t i = 0; i < kHeadDim; i += (h << 1U)) {
      for (size_t j = i; j < i + h; ++j) {
        const float a = x[j];
        const float b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
    }
  }
  for (size_t i = 0; i < kHeadDim; ++i) {
    x[i] *= kInvSqrt128;
  }
#endif
}

// Forward randomized Hadamard rotation: D2 * H * D1
inline void rotate_forward_128(float* x) noexcept {
  for (size_t i = 0; i < kHeadDim; ++i) {
    x[i] *= kWhtSigns1[i];
  }
  fwht_128_inplace(x);
  for (size_t i = 0; i < kHeadDim; ++i) {
    x[i] *= kWhtSigns2[i];
  }
}

// Inverse randomized Hadamard rotation: (D2 * H * D1)^T = D1 * H * D2
inline void rotate_inverse_128(float* x) noexcept {
  for (size_t i = 0; i < kHeadDim; ++i) {
    x[i] *= kWhtSigns2[i];
  }
  fwht_128_inplace(x);
  for (size_t i = 0; i < kHeadDim; ++i) {
    x[i] *= kWhtSigns1[i];
  }
}

// Forward QJL orthogonal projection: S = D_qjl2 * H * D_qjl1
inline void qjl_project_forward_128(float* x) noexcept {
  for (size_t i = 0; i < kHeadDim; ++i) {
    x[i] *= kQjlSigns1[i];
  }
  fwht_128_inplace(x);
  for (size_t i = 0; i < kHeadDim; ++i) {
    x[i] *= kQjlSigns2[i];
  }
}

// Inverse QJL orthogonal projection: S^T = D_qjl1 * H * D_qjl2
inline void qjl_project_inverse_128(float* x) noexcept {
  for (size_t i = 0; i < kHeadDim; ++i) {
    x[i] *= kQjlSigns2[i];
  }
  fwht_128_inplace(x);
  for (size_t i = 0; i < kHeadDim; ++i) {
    x[i] *= kQjlSigns1[i];
  }
}

// ============================================================================
// Nearest Centroid Lookup Helpers
// ============================================================================
// Wave s11p34: branchless Lloyd-Max centroid lookup eliminates data-dependent branch mispredictions.
[[nodiscard]] constexpr uint8_t nearest_centroid_2bit(float val) noexcept {
  return static_cast<uint8_t>(
      static_cast<uint32_t>(val >= kMidpoints2Bit[0]) +
      static_cast<uint32_t>(val >= kMidpoints2Bit[1]) +
      static_cast<uint32_t>(val >= kMidpoints2Bit[2]));
}

[[nodiscard]] constexpr uint8_t nearest_centroid_3bit(float val) noexcept {
  return static_cast<uint8_t>(
      static_cast<uint32_t>(val >= kMidpoints3Bit[0]) +
      static_cast<uint32_t>(val >= kMidpoints3Bit[1]) +
      static_cast<uint32_t>(val >= kMidpoints3Bit[2]) +
      static_cast<uint32_t>(val >= kMidpoints3Bit[3]) +
      static_cast<uint32_t>(val >= kMidpoints3Bit[4]) +
      static_cast<uint32_t>(val >= kMidpoints3Bit[5]) +
      static_cast<uint32_t>(val >= kMidpoints3Bit[6]));
}

// ============================================================================
// Bit-packing helpers for 3-bit indices (8 values <-> 3 bytes)
// ============================================================================
inline void pack_8x3bit(const uint8_t idx[8], uint8_t out[3]) noexcept {
  const uint32_t packed =
      (static_cast<uint32_t>(idx[0] & 0x7U) << 0U) |
      (static_cast<uint32_t>(idx[1] & 0x7U) << 3U) |
      (static_cast<uint32_t>(idx[2] & 0x7U) << 6U) |
      (static_cast<uint32_t>(idx[3] & 0x7U) << 9U) |
      (static_cast<uint32_t>(idx[4] & 0x7U) << 12U) |
      (static_cast<uint32_t>(idx[5] & 0x7U) << 15U) |
      (static_cast<uint32_t>(idx[6] & 0x7U) << 18U) |
      (static_cast<uint32_t>(idx[7] & 0x7U) << 21U);
  out[0] = static_cast<uint8_t>(packed & 0xFFU);
  out[1] = static_cast<uint8_t>((packed >> 8U) & 0xFFU);
  out[2] = static_cast<uint8_t>((packed >> 16U) & 0xFFU);
}

inline void unpack_8x3bit(const uint8_t in[3], uint8_t idx[8]) noexcept {
  const uint32_t packed =
      static_cast<uint32_t>(in[0]) |
      (static_cast<uint32_t>(in[1]) << 8U) |
      (static_cast<uint32_t>(in[2]) << 16U);
  for (size_t i = 0; i < 8; ++i) {
    idx[i] = static_cast<uint8_t>((packed >> (i * 3U)) & 0x7U);
  }
}

// ============================================================================
// BlockTurbo3_0: 2-bit PolarQuant + 1-bit QJL residual sign (52 B/head = 3.25 bpw)
// ============================================================================
struct alignas(2) BlockTurbo3_0 {
  uint16_t norm = 0;         //  2 B: FP16 L2 norm ||x||_2
  uint16_t rnorm = 0;        //  2 B: FP16 residual norm ||r||_2 (normalized domain)
  uint8_t qs[32]{};          // 32 B: 128 x 2-bit Lloyd-Max indices (4 per byte)
  uint8_t qjl_signs[16]{};   // 16 B: 128 x 1-bit QJL signs of S*(u - u_hat)
};
static_assert(sizeof(BlockTurbo3_0) == 52, "BlockTurbo3_0 must be 52 bytes (3.25 bpw)");

// ============================================================================
// BlockTurbo4_0: 3-bit PolarQuant + 1-bit QJL residual sign (68 B/head = 4.25 bpw)
// ============================================================================
struct alignas(2) BlockTurbo4_0 {
  uint16_t norm = 0;         //  2 B: FP16 L2 norm ||x||_2
  uint16_t rnorm = 0;        //  2 B: FP16 residual norm ||r||_2 (normalized domain)
  uint8_t qs[48]{};          // 48 B: 128 x 3-bit Lloyd-Max indices (8 per 3 bytes)
  uint8_t qjl_signs[16]{};   // 16 B: 128 x 1-bit QJL signs of S*(u - u_hat)
};
static_assert(sizeof(BlockTurbo4_0) == 68, "BlockTurbo4_0 must be 68 bytes (4.25 bpw)");

// ============================================================================
// Wave s11p36: AVX2/FMA Helpers for Quantize / Dequantize (bit-exact parity)
// ============================================================================
#if defined(__AVX2__) && defined(__FMA__)
namespace detail_q_avx2 {
inline double hsum4_pd(__m256d v) noexcept {
  const __m128d lo = _mm256_castpd256_pd128(v);
  const __m128d hi = _mm256_extractf128_pd(v, 1);
  __m128d s = _mm_add_pd(lo, hi);
  s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
  return _mm_cvtsd_f64(s);
}
inline __m256 sanitize_finite_ps(__m256 v) noexcept {
  const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
  const __m256i is_nf =
      _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask);
  return _mm256_andnot_ps(_mm256_castsi256_ps(is_nf), v);
}
inline void expand_qjl_signs_avx2(const uint8_t* signs16, float* sgn128) noexcept {
  const __m256i bit_masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  const __m256 v_neg1 = _mm256_set1_ps(-1.0f);
  const __m256 v_pos1 = _mm256_set1_ps(1.0f);
  for (size_t g = 0; g < 16; ++g) {
    const __m256i b = _mm256_set1_epi32(static_cast<int>(signs16[g]));
    const __m256i nz = _mm256_cmpeq_epi32(_mm256_and_si256(b, bit_masks), bit_masks);
    _mm256_store_ps(sgn128 + g * 8, _mm256_blendv_ps(v_neg1, v_pos1, _mm256_castsi256_ps(nz)));
  }
}
inline void apply_qjl_and_project_unit_avx2(const uint8_t* signs16, float r_norm,
                                            float* u_hat) noexcept {
  alignas(32) float sgn[kHeadDim];
  expand_qjl_signs_avx2(signs16, sgn);
  qjl_project_inverse_128(sgn);
  const __m256 v_scale = _mm256_set1_ps(r_norm * kQjlScaleFactor);
  __m256d n2_0 = _mm256_setzero_pd(), n2_1 = _mm256_setzero_pd();
  for (size_t i = 0; i < kHeadDim; i += 8) {
    const __m256 u = sanitize_finite_ps(
        _mm256_fmadd_ps(v_scale, _mm256_load_ps(sgn + i), _mm256_load_ps(u_hat + i)));
    _mm256_store_ps(u_hat + i, u);
    const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(u));
    const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(u, 1));
    n2_0 = _mm256_fmadd_pd(lo, lo, n2_0);
    n2_1 = _mm256_fmadd_pd(hi, hi, n2_1);
  }
  const double n2 = hsum4_pd(_mm256_add_pd(n2_0, n2_1));
  if (n2 > 1.0 && std::isfinite(n2)) {
    const __m256 v_inv = _mm256_set1_ps(static_cast<float>(1.0 / std::sqrt(n2)));
    for (size_t i = 0; i < kHeadDim; i += 8) {
      _mm256_store_ps(u_hat + i, _mm256_mul_ps(_mm256_load_ps(u_hat + i), v_inv));
    }
  }
}
}  // namespace detail_q_avx2
#endif

// ============================================================================
// Quantize / Dequantize: BlockTurbo3_0
// ============================================================================
inline void quantize_turbo3_0(const float* src128, BlockTurbo3_0& dst) noexcept {
  dst = BlockTurbo3_0{};
#if defined(__AVX2__) && defined(__FMA__)
  alignas(32) float buf[kHeadDim];
  __m256d sum0 = _mm256_setzero_pd(), sum1 = _mm256_setzero_pd();
  for (size_t i = 0; i < kHeadDim; i += 8) {
    const __m256 v = detail_q_avx2::sanitize_finite_ps(_mm256_loadu_ps(src128 + i));
    _mm256_store_ps(buf + i, v);
    const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
    const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
    sum0 = _mm256_fmadd_pd(lo, lo, sum0);
    sum1 = _mm256_fmadd_pd(hi, hi, sum1);
  }
  const float norm = static_cast<float>(std::sqrt(detail_q_avx2::hsum4_pd(_mm256_add_pd(sum0, sum1))));
  if (!(norm > 1e-12f) || !std::isfinite(norm)) return;
  store_fp16_safe(&dst.norm, norm);
  const float eff_norm = load_fp16_safe(&dst.norm);
  if (!(eff_norm > 0.0f)) { dst = BlockTurbo3_0{}; return; }

  const __m256 v_inv_norm = _mm256_set1_ps(1.0f / eff_norm);
  for (size_t i = 0; i < kHeadDim; i += 8) {
    _mm256_store_ps(buf + i, _mm256_mul_ps(_mm256_load_ps(buf + i), v_inv_norm));
  }
  rotate_forward_128(buf);

  const __m256 m0 = _mm256_set1_ps(kMidpoints2Bit[0]);
  const __m256 m1 = _mm256_set1_ps(kMidpoints2Bit[1]);
  const __m256 m2 = _mm256_set1_ps(kMidpoints2Bit[2]);
  const __m256 lut = _mm256_setr_ps(kCentroids2Bit[0], kCentroids2Bit[1],
                                    kCentroids2Bit[2], kCentroids2Bit[3], 0.0f, 0.0f, 0.0f, 0.0f);
  const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
  alignas(32) float res[kHeadDim];
  __m256d rsum0 = _mm256_setzero_pd(), rsum1 = _mm256_setzero_pd();
  for (size_t i = 0; i < kHeadDim; i += 8) {
    const __m256 v = _mm256_load_ps(buf + i);
    const __m256i idx = _mm256_sub_epi32(_mm256_setzero_si256(),
        _mm256_add_epi32(_mm256_add_epi32(
            _mm256_castps_si256(_mm256_cmp_ps(v, m0, _CMP_GE_OQ)),
            _mm256_castps_si256(_mm256_cmp_ps(v, m1, _CMP_GE_OQ))),
            _mm256_castps_si256(_mm256_cmp_ps(v, m2, _CMP_GE_OQ))));
    const __m256 r = _mm256_sub_ps(v, _mm256_permutevar8x32_ps(lut, idx));
    _mm256_store_ps(res + i, r);
    const __m256d rlo = _mm256_cvtps_pd(_mm256_castps256_ps128(r));
    const __m256d rhi = _mm256_cvtps_pd(_mm256_extractf128_ps(r, 1));
    rsum0 = _mm256_fmadd_pd(rlo, rlo, rsum0);
    rsum1 = _mm256_fmadd_pd(rhi, rhi, rsum1);
    const __m256i sh = _mm256_sllv_epi32(idx, shifts);
    const __m128i o1 = _mm_or_si128(_mm256_castsi256_si128(sh), _mm256_extracti128_si256(sh, 1));
    const __m128i o2 = _mm_or_si128(o1, _mm_srli_si128(o1, 8));
    const uint16_t packed = static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_or_si128(o2, _mm_srli_si128(o2, 4))));
    std::memcpy(&dst.qs[i >> 2U], &packed, sizeof(packed));
  }
  const float r_norm = static_cast<float>(std::sqrt(detail_q_avx2::hsum4_pd(_mm256_add_pd(rsum0, rsum1))));
  if (r_norm > 1e-12f && std::isfinite(r_norm)) {
    store_fp16_safe(&dst.rnorm, r_norm);
    qjl_project_forward_128(res);
    const __m256 vzero = _mm256_setzero_ps();
    for (size_t g = 0; g < 16; ++g) {
      dst.qjl_signs[g] = static_cast<uint8_t>(_mm256_movemask_ps(
          _mm256_cmp_ps(_mm256_load_ps(res + g * 8), vzero, _CMP_GE_OQ)));
    }
  }
#else
  std::array<float, kHeadDim> buf{};
  double sum_sq = 0.0;
  for (size_t i = 0; i < kHeadDim; ++i) {
    const float v = sanitize_finite(src128[i]);
    buf[i] = v;
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const float norm = static_cast<float>(std::sqrt(sum_sq));
  if (!(norm > 1e-12f) || !std::isfinite(norm)) return;
  store_fp16_safe(&dst.norm, norm);
  const float eff_norm = load_fp16_safe(&dst.norm);
  if (!(eff_norm > 0.0f)) { dst = BlockTurbo3_0{}; return; }
  const float inv_norm = 1.0f / eff_norm;
  for (size_t i = 0; i < kHeadDim; ++i) buf[i] *= inv_norm;
  rotate_forward_128(buf.data());
  std::array<float, kHeadDim> res{};
  double res_sq = 0.0;
  for (size_t i = 0; i < kHeadDim; ++i) {
    const uint8_t idx = nearest_centroid_2bit(buf[i]);
    dst.qs[i >> 2U] |= static_cast<uint8_t>((idx & 0x3U) << ((i & 3U) * 2U));
    const float r = buf[i] - kCentroids2Bit[idx];
    res[i] = r;
    res_sq += static_cast<double>(r) * static_cast<double>(r);
  }
  const float r_norm = static_cast<float>(std::sqrt(res_sq));
  if (r_norm > 1e-12f && std::isfinite(r_norm)) {
    store_fp16_safe(&dst.rnorm, r_norm);
    qjl_project_forward_128(res.data());
    for (size_t i = 0; i < kHeadDim; ++i) {
      if (res[i] >= 0.0f) dst.qjl_signs[i >> 3U] |= static_cast<uint8_t>(1U << (i & 7U));
    }
  }
#endif
}

inline void dequantize_turbo3_0(const BlockTurbo3_0& src, float* dst128,
                                bool apply_qjl_residual = false) noexcept {
  const float norm = load_fp16_safe(&src.norm);
  if (!(norm > 0.0f)) {
    std::memset(dst128, 0, kHeadDim * sizeof(float));
    return;
  }
#if defined(__AVX2__) && defined(__FMA__)
  alignas(32) float u_hat[kHeadDim];
  const __m256 lut = _mm256_setr_ps(kCentroids2Bit[0], kCentroids2Bit[1],
                                    kCentroids2Bit[2], kCentroids2Bit[3], 0.0f, 0.0f, 0.0f, 0.0f);
  const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
  const __m256i mask2 = _mm256_set1_epi32(0x3);
  for (size_t i = 0; i < kHeadDim; i += 8) {
    uint16_t packed = 0;
    std::memcpy(&packed, &src.qs[i >> 2U], sizeof(packed));
    const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(packed), shifts), mask2);
    _mm256_store_ps(u_hat + i, _mm256_permutevar8x32_ps(lut, idx));
  }
  if (apply_qjl_residual) {
    const float r_norm = load_fp16_safe(&src.rnorm);
    if (r_norm > 0.0f) {
      detail_q_avx2::apply_qjl_and_project_unit_avx2(src.qjl_signs, r_norm, u_hat);
    }
  }
  rotate_inverse_128(u_hat);
  const __m256 v_norm = _mm256_set1_ps(norm);
  for (size_t i = 0; i < kHeadDim; i += 8) {
    _mm256_storeu_ps(dst128 + i, detail_q_avx2::sanitize_finite_ps(_mm256_mul_ps(_mm256_load_ps(u_hat + i), v_norm)));
  }
#else
  std::array<float, kHeadDim> u_hat{};
  for (size_t i = 0; i < kHeadDim; ++i) {
    const uint8_t idx = static_cast<uint8_t>((src.qs[i >> 2U] >> ((i & 3U) * 2U)) & 0x3U);
    u_hat[i] = kCentroids2Bit[idx];
  }
  if (apply_qjl_residual) {
    const float r_norm = load_fp16_safe(&src.rnorm);
    if (r_norm > 0.0f) {
      std::array<float, kHeadDim> sgn{};
      for (size_t i = 0; i < kHeadDim; ++i) {
        const bool pos = ((src.qjl_signs[i >> 3U] >> (i & 7U)) & 1U) != 0U;
        sgn[i] = pos ? 1.0f : -1.0f;
      }
      qjl_project_inverse_128(sgn.data());
      const float qjl_scale = r_norm * kQjlScaleFactor;
      for (size_t i = 0; i < kHeadDim; ++i) u_hat[i] += qjl_scale * sgn[i];
      double n2 = 0.0;
      for (size_t i = 0; i < kHeadDim; ++i) {
        const float v = sanitize_finite(u_hat[i]);
        u_hat[i] = v;
        n2 += static_cast<double>(v) * static_cast<double>(v);
      }
      if (n2 > 1.0 && std::isfinite(n2)) {
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (size_t i = 0; i < kHeadDim; ++i) u_hat[i] *= inv;
      }
    }
  }
  rotate_inverse_128(u_hat.data());
  for (size_t i = 0; i < kHeadDim; ++i) dst128[i] = sanitize_finite(u_hat[i] * norm);
#endif
}

// ============================================================================
// Quantize / Dequantize: BlockTurbo4_0
// ============================================================================
inline void quantize_turbo4_0(const float* src128, BlockTurbo4_0& dst) noexcept {
  dst = BlockTurbo4_0{};
#if defined(__AVX2__) && defined(__FMA__)
  alignas(32) float buf[kHeadDim];
  __m256d sum0 = _mm256_setzero_pd(), sum1 = _mm256_setzero_pd();
  for (size_t i = 0; i < kHeadDim; i += 8) {
    const __m256 v = detail_q_avx2::sanitize_finite_ps(_mm256_loadu_ps(src128 + i));
    _mm256_store_ps(buf + i, v);
    const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
    const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
    sum0 = _mm256_fmadd_pd(lo, lo, sum0);
    sum1 = _mm256_fmadd_pd(hi, hi, sum1);
  }
  const float norm = static_cast<float>(std::sqrt(detail_q_avx2::hsum4_pd(_mm256_add_pd(sum0, sum1))));
  if (!(norm > 1e-12f) || !std::isfinite(norm)) return;
  store_fp16_safe(&dst.norm, norm);
  const float eff_norm = load_fp16_safe(&dst.norm);
  if (!(eff_norm > 0.0f)) { dst = BlockTurbo4_0{}; return; }

  const __m256 v_inv_norm = _mm256_set1_ps(1.0f / eff_norm);
  for (size_t i = 0; i < kHeadDim; i += 8) {
    _mm256_store_ps(buf + i, _mm256_mul_ps(_mm256_load_ps(buf + i), v_inv_norm));
  }
  rotate_forward_128(buf);

  const __m256 m0 = _mm256_set1_ps(kMidpoints3Bit[0]);
  const __m256 m1 = _mm256_set1_ps(kMidpoints3Bit[1]);
  const __m256 m2 = _mm256_set1_ps(kMidpoints3Bit[2]);
  const __m256 m3 = _mm256_set1_ps(kMidpoints3Bit[3]);
  const __m256 m4 = _mm256_set1_ps(kMidpoints3Bit[4]);
  const __m256 m5 = _mm256_set1_ps(kMidpoints3Bit[5]);
  const __m256 m6 = _mm256_set1_ps(kMidpoints3Bit[6]);
  const __m256 lut = _mm256_loadu_ps(kCentroids3Bit.data());
  const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
  alignas(32) float res[kHeadDim];
  __m256d rsum0 = _mm256_setzero_pd(), rsum1 = _mm256_setzero_pd();
  for (size_t g = 0; g < kHeadDim / 8; ++g) {
    const __m256 v = _mm256_load_ps(buf + g * 8);
    __m256i acc_cmp = _mm256_castps_si256(_mm256_cmp_ps(v, m0, _CMP_GE_OQ));
    acc_cmp = _mm256_add_epi32(acc_cmp, _mm256_castps_si256(_mm256_cmp_ps(v, m1, _CMP_GE_OQ)));
    acc_cmp = _mm256_add_epi32(acc_cmp, _mm256_castps_si256(_mm256_cmp_ps(v, m2, _CMP_GE_OQ)));
    acc_cmp = _mm256_add_epi32(acc_cmp, _mm256_castps_si256(_mm256_cmp_ps(v, m3, _CMP_GE_OQ)));
    acc_cmp = _mm256_add_epi32(acc_cmp, _mm256_castps_si256(_mm256_cmp_ps(v, m4, _CMP_GE_OQ)));
    acc_cmp = _mm256_add_epi32(acc_cmp, _mm256_castps_si256(_mm256_cmp_ps(v, m5, _CMP_GE_OQ)));
    acc_cmp = _mm256_add_epi32(acc_cmp, _mm256_castps_si256(_mm256_cmp_ps(v, m6, _CMP_GE_OQ)));
    const __m256i idx = _mm256_sub_epi32(_mm256_setzero_si256(), acc_cmp);
    const __m256 r = _mm256_sub_ps(v, _mm256_permutevar8x32_ps(lut, idx));
    _mm256_store_ps(res + g * 8, r);
    const __m256d rlo = _mm256_cvtps_pd(_mm256_castps256_ps128(r));
    const __m256d rhi = _mm256_cvtps_pd(_mm256_extractf128_ps(r, 1));
    rsum0 = _mm256_fmadd_pd(rlo, rlo, rsum0);
    rsum1 = _mm256_fmadd_pd(rhi, rhi, rsum1);
    const __m256i sh = _mm256_sllv_epi32(idx, shifts);
    const __m128i o1 = _mm_or_si128(_mm256_castsi256_si128(sh), _mm256_extracti128_si256(sh, 1));
    const __m128i o2 = _mm_or_si128(o1, _mm_srli_si128(o1, 8));
    const uint32_t packed = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_or_si128(o2, _mm_srli_si128(o2, 4))));
    dst.qs[g * 3 + 0] = static_cast<uint8_t>(packed & 0xFFU);
    dst.qs[g * 3 + 1] = static_cast<uint8_t>((packed >> 8U) & 0xFFU);
    dst.qs[g * 3 + 2] = static_cast<uint8_t>((packed >> 16U) & 0xFFU);
  }
  const float r_norm = static_cast<float>(std::sqrt(detail_q_avx2::hsum4_pd(_mm256_add_pd(rsum0, rsum1))));
  if (r_norm > 1e-12f && std::isfinite(r_norm)) {
    store_fp16_safe(&dst.rnorm, r_norm);
    qjl_project_forward_128(res);
    const __m256 vzero = _mm256_setzero_ps();
    for (size_t g = 0; g < 16; ++g) {
      dst.qjl_signs[g] = static_cast<uint8_t>(_mm256_movemask_ps(
          _mm256_cmp_ps(_mm256_load_ps(res + g * 8), vzero, _CMP_GE_OQ)));
    }
  }
#else
  std::array<float, kHeadDim> buf{};
  double sum_sq = 0.0;
  for (size_t i = 0; i < kHeadDim; ++i) {
    const float v = sanitize_finite(src128[i]);
    buf[i] = v;
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const float norm = static_cast<float>(std::sqrt(sum_sq));
  if (!(norm > 1e-12f) || !std::isfinite(norm)) return;
  store_fp16_safe(&dst.norm, norm);
  const float eff_norm = load_fp16_safe(&dst.norm);
  if (!(eff_norm > 0.0f)) { dst = BlockTurbo4_0{}; return; }
  const float inv_norm = 1.0f / eff_norm;
  for (size_t i = 0; i < kHeadDim; ++i) buf[i] *= inv_norm;
  rotate_forward_128(buf.data());
  std::array<float, kHeadDim> res{};
  double res_sq = 0.0;
  for (size_t g = 0; g < kHeadDim / 8; ++g) {
    uint8_t idx8[8]{};
    for (size_t j = 0; j < 8; ++j) {
      const size_t i = g * 8 + j;
      const uint8_t idx = nearest_centroid_3bit(buf[i]);
      idx8[j] = idx;
      const float r = buf[i] - kCentroids3Bit[idx];
      res[i] = r;
      res_sq += static_cast<double>(r) * static_cast<double>(r);
    }
    pack_8x3bit(idx8, &dst.qs[g * 3]);
  }
  const float r_norm = static_cast<float>(std::sqrt(res_sq));
  if (r_norm > 1e-12f && std::isfinite(r_norm)) {
    store_fp16_safe(&dst.rnorm, r_norm);
    qjl_project_forward_128(res.data());
    for (size_t i = 0; i < kHeadDim; ++i) {
      if (res[i] >= 0.0f) dst.qjl_signs[i >> 3U] |= static_cast<uint8_t>(1U << (i & 7U));
    }
  }
#endif
}

inline void dequantize_turbo4_0(const BlockTurbo4_0& src, float* dst128,
                                bool apply_qjl_residual = false) noexcept {
  const float norm = load_fp16_safe(&src.norm);
  if (!(norm > 0.0f)) {
    std::memset(dst128, 0, kHeadDim * sizeof(float));
    return;
  }
#if defined(__AVX2__) && defined(__FMA__)
  alignas(32) float u_hat[kHeadDim];
  const __m256 lut = _mm256_loadu_ps(kCentroids3Bit.data());
  const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
  const __m256i mask3 = _mm256_set1_epi32(0x7);
  for (size_t g = 0; g < kHeadDim / 8; ++g) {
    const uint32_t w = static_cast<uint32_t>(src.qs[g * 3 + 0]) |
                       (static_cast<uint32_t>(src.qs[g * 3 + 1]) << 8U) |
                       (static_cast<uint32_t>(src.qs[g * 3 + 2]) << 16U);
    const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), shifts), mask3);
    _mm256_store_ps(u_hat + g * 8, _mm256_permutevar8x32_ps(lut, idx));
  }
  if (apply_qjl_residual) {
    const float r_norm = load_fp16_safe(&src.rnorm);
    if (r_norm > 0.0f) {
      detail_q_avx2::apply_qjl_and_project_unit_avx2(src.qjl_signs, r_norm, u_hat);
    }
  }
  rotate_inverse_128(u_hat);
  const __m256 v_norm = _mm256_set1_ps(norm);
  for (size_t i = 0; i < kHeadDim; i += 8) {
    _mm256_storeu_ps(dst128 + i, detail_q_avx2::sanitize_finite_ps(_mm256_mul_ps(_mm256_load_ps(u_hat + i), v_norm)));
  }
#else
  std::array<float, kHeadDim> u_hat{};
  for (size_t g = 0; g < kHeadDim / 8; ++g) {
    uint8_t idx8[8]{};
    unpack_8x3bit(&src.qs[g * 3], idx8);
    for (size_t j = 0; j < 8; ++j) u_hat[g * 8 + j] = kCentroids3Bit[idx8[j]];
  }
  if (apply_qjl_residual) {
    const float r_norm = load_fp16_safe(&src.rnorm);
    if (r_norm > 0.0f) {
      std::array<float, kHeadDim> sgn{};
      for (size_t i = 0; i < kHeadDim; ++i) {
        const bool pos = ((src.qjl_signs[i >> 3U] >> (i & 7U)) & 1U) != 0U;
        sgn[i] = pos ? 1.0f : -1.0f;
      }
      qjl_project_inverse_128(sgn.data());
      const float qjl_scale = r_norm * kQjlScaleFactor;
      for (size_t i = 0; i < kHeadDim; ++i) u_hat[i] += qjl_scale * sgn[i];
      double n2 = 0.0;
      for (size_t i = 0; i < kHeadDim; ++i) {
        const float v = sanitize_finite(u_hat[i]);
        u_hat[i] = v;
        n2 += static_cast<double>(v) * static_cast<double>(v);
      }
      if (n2 > 1.0 && std::isfinite(n2)) {
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (size_t i = 0; i < kHeadDim; ++i) u_hat[i] *= inv;
      }
    }
  }
  rotate_inverse_128(u_hat.data());
  for (size_t i = 0; i < kHeadDim; ++i) dst128[i] = sanitize_finite(u_hat[i] * norm);
#endif
}

// ============================================================================
// Fused Inner Products (with unbiased QJL residual correction)
//   <q, k> = ||k||_2 * ( <Rq, u_hat> + sqrt(pi/2)/sqrt(d) * ||r||_2 * <S*Rq, sgn> )
// Wave s11p34: PreparedTurboQuery precomputes R*q and S*R*q ONCE per query head
// (eliminating 2x 128-pt FWHT per KV token -> ~5x faster attention scoring).
// ============================================================================
struct PreparedTurboQuery {
  std::array<float, kHeadDim> rq{};
  std::array<float, kHeadDim> srq{};
};

[[nodiscard]] inline PreparedTurboQuery prepare_turbo_query(const float* q128) noexcept {
  PreparedTurboQuery pq{};
  for (size_t i = 0; i < kHeadDim; ++i) {
    pq.rq[i] = sanitize_finite(q128[i]);
  }
  rotate_forward_128(pq.rq.data());
  pq.srq = pq.rq;
  qjl_project_forward_128(pq.srq.data());
  return pq;
}

#if defined(__AVX2__) && defined(__FMA__)
namespace detail {

inline float hsum8_tq(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
  return _mm_cvtss_f32(s);
}

inline float qjl_sign_dot_avx2(const float* srq, const uint8_t* qjl_signs) noexcept {
  const __m256i vzero = _mm256_setzero_si256();
  const __m256i bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  const __m256i sign_bit = _mm256_set1_epi32(static_cast<int>(0x80000000U));
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  for (size_t g = 0; g < 16; g += 2) {
    const __m256i b0 = _mm256_set1_epi32(static_cast<int>(qjl_signs[g]));
    const __m256i m0 = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(b0, bit_mask), vzero), sign_bit);
    acc0 = _mm256_add_ps(acc0, _mm256_xor_ps(_mm256_loadu_ps(srq + g * 8), _mm256_castsi256_ps(m0)));

    const __m256i b1 = _mm256_set1_epi32(static_cast<int>(qjl_signs[g + 1]));
    const __m256i m1 = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(b1, bit_mask), vzero), sign_bit);
    acc1 = _mm256_add_ps(acc1, _mm256_xor_ps(_mm256_loadu_ps(srq + (g + 1) * 8), _mm256_castsi256_ps(m1)));
  }
  return hsum8_tq(_mm256_add_ps(acc0, acc1));
}

}  // namespace detail
#endif

[[nodiscard]] inline float dot_prepared_q_turbo3_k(const PreparedTurboQuery& pq,
                                                   const BlockTurbo3_0& k) noexcept {
  const float norm = load_fp16_safe(&k.norm);
  if (!(norm > 0.0f)) return 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
  const __m256 lut = _mm256_setr_ps(
      kCentroids2Bit[0], kCentroids2Bit[1], kCentroids2Bit[2], kCentroids2Bit[3],
      0.0f, 0.0f, 0.0f, 0.0f);
  const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
  const __m256i mask2 = _mm256_set1_epi32(3);
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  for (size_t g = 0; g < 16; g += 2) {
    uint16_t w0 = 0, w1 = 0;
    std::memcpy(&w0, &k.qs[g * 2], 2);
    std::memcpy(&w1, &k.qs[(g + 1) * 2], 2);
    const __m256i idx0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w0)), shifts), mask2);
    const __m256i idx1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w1)), shifts), mask2);
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(&pq.rq[g * 8]), _mm256_permutevar8x32_ps(lut, idx0), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(&pq.rq[(g + 1) * 8]), _mm256_permutevar8x32_ps(lut, idx1), acc1);
  }
  const float mse_dot = detail::hsum8_tq(_mm256_add_ps(acc0, acc1));
  float qjl_dot = 0.0f;
  const float r_norm = load_fp16_safe(&k.rnorm);
  if (r_norm > 0.0f) {
    qjl_dot = r_norm * kQjlScaleFactor * detail::qjl_sign_dot_avx2(pq.srq.data(), k.qjl_signs);
  }
  return sanitize_finite(norm * (mse_dot + qjl_dot));
#else
  double mse_dot = 0.0;
  for (size_t i = 0; i < kHeadDim; ++i) {
    const uint8_t idx = static_cast<uint8_t>((k.qs[i >> 2U] >> ((i & 3U) * 2U)) & 0x3U);
    mse_dot += static_cast<double>(pq.rq[i]) * static_cast<double>(kCentroids2Bit[idx]);
  }
  double qjl_dot = 0.0;
  const float r_norm = load_fp16_safe(&k.rnorm);
  if (r_norm > 0.0f) {
    double sign_sum = 0.0;
    for (size_t i = 0; i < kHeadDim; ++i) {
      const uint32_t bit = (static_cast<uint32_t>(k.qjl_signs[i >> 3U]) >> (i & 7U)) & 1U;
      uint32_t fb = 0U;
      std::memcpy(&fb, &pq.srq[i], sizeof(fb));
      fb ^= ((bit ^ 1U) << 31U);
      float signed_val = 0.0f;
      std::memcpy(&signed_val, &fb, sizeof(signed_val));
      sign_sum += static_cast<double>(signed_val);
    }
    qjl_dot = static_cast<double>(r_norm) * static_cast<double>(kQjlScaleFactor) * sign_sum;
  }
  return sanitize_finite(static_cast<float>(static_cast<double>(norm) * (mse_dot + qjl_dot)));
#endif
}

[[nodiscard]] inline float dot_prepared_q_turbo4_k(const PreparedTurboQuery& pq,
                                                   const BlockTurbo4_0& k) noexcept {
  const float norm = load_fp16_safe(&k.norm);
  if (!(norm > 0.0f)) return 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
  const __m256 lut = _mm256_loadu_ps(kCentroids3Bit.data());
  const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
  const __m256i mask3 = _mm256_set1_epi32(7);
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  for (size_t g = 0; g < 16; g += 2) {
    const uint8_t* p0 = &k.qs[g * 3];
    const uint32_t w0 = static_cast<uint32_t>(p0[0]) |
                        (static_cast<uint32_t>(p0[1]) << 8U) |
                        (static_cast<uint32_t>(p0[2]) << 16U);
    const uint8_t* p1 = &k.qs[(g + 1) * 3];
    const uint32_t w1 = static_cast<uint32_t>(p1[0]) |
                        (static_cast<uint32_t>(p1[1]) << 8U) |
                        (static_cast<uint32_t>(p1[2]) << 16U);
    const __m256i idx0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w0)), shifts), mask3);
    const __m256i idx1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w1)), shifts), mask3);
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(&pq.rq[g * 8]), _mm256_permutevar8x32_ps(lut, idx0), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(&pq.rq[(g + 1) * 8]), _mm256_permutevar8x32_ps(lut, idx1), acc1);
  }
  const float mse_dot = detail::hsum8_tq(_mm256_add_ps(acc0, acc1));
  float qjl_dot = 0.0f;
  const float r_norm = load_fp16_safe(&k.rnorm);
  if (r_norm > 0.0f) {
    qjl_dot = r_norm * kQjlScaleFactor * detail::qjl_sign_dot_avx2(pq.srq.data(), k.qjl_signs);
  }
  return sanitize_finite(norm * (mse_dot + qjl_dot));
#else
  double mse_dot = 0.0;
  for (size_t g = 0; g < kHeadDim / 8; ++g) {
    uint8_t idx8[8]{};
    unpack_8x3bit(&k.qs[g * 3], idx8);
    for (size_t j = 0; j < 8; ++j) {
      mse_dot += static_cast<double>(pq.rq[g * 8 + j]) * static_cast<double>(kCentroids3Bit[idx8[j]]);
    }
  }
  double qjl_dot = 0.0;
  const float r_norm = load_fp16_safe(&k.rnorm);
  if (r_norm > 0.0f) {
    double sign_sum = 0.0;
    for (size_t i = 0; i < kHeadDim; ++i) {
      const uint32_t bit = (static_cast<uint32_t>(k.qjl_signs[i >> 3U]) >> (i & 7U)) & 1U;
      uint32_t fb = 0U;
      std::memcpy(&fb, &pq.srq[i], sizeof(fb));
      fb ^= ((bit ^ 1U) << 31U);
      float signed_val = 0.0f;
      std::memcpy(&signed_val, &fb, sizeof(signed_val));
      sign_sum += static_cast<double>(signed_val);
    }
    qjl_dot = static_cast<double>(r_norm) * static_cast<double>(kQjlScaleFactor) * sign_sum;
  }
  return sanitize_finite(static_cast<float>(static_cast<double>(norm) * (mse_dot + qjl_dot)));
#endif
}

[[nodiscard]] inline float dot_q_turbo3_k(const float* q128, const BlockTurbo3_0& k) noexcept {
  const float norm = load_fp16_safe(&k.norm);
  if (!(norm > 0.0f)) {
    return 0.0f;
  }

  std::array<float, kHeadDim> rq{};
  for (size_t i = 0; i < kHeadDim; ++i) {
    rq[i] = sanitize_finite(q128[i]);
  }
  rotate_forward_128(rq.data());

  double mse_dot = 0.0;
  for (size_t i = 0; i < kHeadDim; ++i) {
    const uint8_t idx = static_cast<uint8_t>((k.qs[i >> 2U] >> ((i & 3U) * 2U)) & 0x3U);
    mse_dot += static_cast<double>(rq[i]) * static_cast<double>(kCentroids2Bit[idx]);
  }

  double qjl_dot = 0.0;
  const float r_norm = load_fp16_safe(&k.rnorm);
  if (r_norm > 0.0f) {
    qjl_project_forward_128(rq.data());
    double sign_sum = 0.0;
    for (size_t i = 0; i < kHeadDim; ++i) {
      const bool pos = ((k.qjl_signs[i >> 3U] >> (i & 7U)) & 1U) != 0U;
      sign_sum += pos ? static_cast<double>(rq[i]) : -static_cast<double>(rq[i]);
    }
    qjl_dot = static_cast<double>(r_norm) * static_cast<double>(kQjlScaleFactor) * sign_sum;
  }

  const float result = static_cast<float>(static_cast<double>(norm) * (mse_dot + qjl_dot));
  return sanitize_finite(result);
}

[[nodiscard]] inline float dot_q_turbo4_k(const float* q128, const BlockTurbo4_0& k) noexcept {
  const float norm = load_fp16_safe(&k.norm);
  if (!(norm > 0.0f)) {
    return 0.0f;
  }

  std::array<float, kHeadDim> rq{};
  for (size_t i = 0; i < kHeadDim; ++i) {
    rq[i] = sanitize_finite(q128[i]);
  }
  rotate_forward_128(rq.data());

  double mse_dot = 0.0;
  for (size_t g = 0; g < kHeadDim / 8; ++g) {
    uint8_t idx8[8]{};
    unpack_8x3bit(&k.qs[g * 3], idx8);
    for (size_t j = 0; j < 8; ++j) {
      mse_dot += static_cast<double>(rq[g * 8 + j]) * static_cast<double>(kCentroids3Bit[idx8[j]]);
    }
  }

  double qjl_dot = 0.0;
  const float r_norm = load_fp16_safe(&k.rnorm);
  if (r_norm > 0.0f) {
    qjl_project_forward_128(rq.data());
    double sign_sum = 0.0;
    for (size_t i = 0; i < kHeadDim; ++i) {
      const bool pos = ((k.qjl_signs[i >> 3U] >> (i & 7U)) & 1U) != 0U;
      sign_sum += pos ? static_cast<double>(rq[i]) : -static_cast<double>(rq[i]);
    }
    qjl_dot = static_cast<double>(r_norm) * static_cast<double>(kQjlScaleFactor) * sign_sum;
  }

  const float result = static_cast<float>(static_cast<double>(norm) * (mse_dot + qjl_dot));
  return sanitize_finite(result);
}

// ============================================================================
// KV Cache Memory Calculator (13 Global Layers, 2 KV Heads, head_dim=128)
// Compares FP16, Q8_0, K8V4, TURBO4_0, TURBO3_0 across 131K / 256K / 512K ctx
// ============================================================================
enum class KvCacheFormat : uint8_t {
  kFp16 = 0,
  kQ8_0 = 1,
  kK8V4 = 2,
  kTurbo4_0 = 3,
  kTurbo3_0 = 4,
};

[[nodiscard]] constexpr size_t bytes_per_kv_pair_per_head(KvCacheFormat fmt) noexcept {
  // Each token/head stores one K vector (128 elems) and one V vector (128 elems).
  // Q8_0: 4 blocks * 34 B = 136 B/head; Q4_0: 4 blocks * 18 B = 72 B/head.
  switch (fmt) {
    case KvCacheFormat::kFp16:     return 2ULL * kHeadDim * sizeof(uint16_t);      // 512 B
    case KvCacheFormat::kQ8_0:     return 2ULL * (4ULL * 34ULL);                   // 272 B
    case KvCacheFormat::kK8V4:     return (4ULL * 34ULL) + (4ULL * 18ULL);         // 208 B
    case KvCacheFormat::kTurbo4_0: return 2ULL * sizeof(BlockTurbo4_0);            // 136 B
    case KvCacheFormat::kTurbo3_0: return 2ULL * sizeof(BlockTurbo3_0);            // 104 B
  }
  return 0ULL;
}

[[nodiscard]] constexpr double bits_per_weight(KvCacheFormat fmt) noexcept {
  return (static_cast<double>(bytes_per_kv_pair_per_head(fmt)) * 8.0) /
         static_cast<double>(2ULL * kHeadDim);
}

[[nodiscard]] constexpr size_t bytes_per_token_all_global_layers(
    KvCacheFormat fmt,
    uint32_t num_global_layers = kNumGlobalLayers,
    uint32_t num_kv_heads = kNumKvHeads) noexcept {
  return static_cast<size_t>(num_global_layers) *
         static_cast<size_t>(num_kv_heads) *
         bytes_per_kv_pair_per_head(fmt);
}

[[nodiscard]] constexpr size_t total_global_kv_bytes(
    KvCacheFormat fmt,
    size_t context_tokens,
    uint32_t num_global_layers = kNumGlobalLayers,
    uint32_t num_kv_heads = kNumKvHeads) noexcept {
  return context_tokens * bytes_per_token_all_global_layers(fmt, num_global_layers, num_kv_heads);
}

[[nodiscard]] constexpr double total_global_kv_mib(
    KvCacheFormat fmt,
    size_t context_tokens,
    uint32_t num_global_layers = kNumGlobalLayers,
    uint32_t num_kv_heads = kNumKvHeads) noexcept {
  return static_cast<double>(total_global_kv_bytes(fmt, context_tokens, num_global_layers, num_kv_heads)) /
         (1024.0 * 1024.0);
}

struct KvFormatSummary {
  KvCacheFormat format;
  const char* name;
  double bpw;
  size_t bytes_per_tok_global;
  double mib_131k;
  double mib_256k;
  double mib_512k;
  double savings_vs_q8_pct;
  double savings_vs_k8v4_pct;
};

[[nodiscard]] constexpr KvFormatSummary summarize_format(KvCacheFormat fmt, const char* name) noexcept {
  const size_t bpt = bytes_per_token_all_global_layers(fmt);
  const size_t bpt_q8 = bytes_per_token_all_global_layers(KvCacheFormat::kQ8_0);
  const size_t bpt_k8v4 = bytes_per_token_all_global_layers(KvCacheFormat::kK8V4);
  return KvFormatSummary{
      .format = fmt,
      .name = name,
      .bpw = bits_per_weight(fmt),
      .bytes_per_tok_global = bpt,
      .mib_131k = total_global_kv_mib(fmt, 131072ULL),
      .mib_256k = total_global_kv_mib(fmt, 262144ULL),
      .mib_512k = total_global_kv_mib(fmt, 524288ULL),
      .savings_vs_q8_pct = 100.0 * (1.0 - static_cast<double>(bpt) / static_cast<double>(bpt_q8)),
      .savings_vs_k8v4_pct = 100.0 * (1.0 - static_cast<double>(bpt) / static_cast<double>(bpt_k8v4)),
  };
}

[[nodiscard]] constexpr std::array<KvFormatSummary, 5> global_kv_memory_table() noexcept {
  return {{
      summarize_format(KvCacheFormat::kFp16, "FP16"),
      summarize_format(KvCacheFormat::kQ8_0, "Q8_0"),
      summarize_format(KvCacheFormat::kK8V4, "K8V4"),
      summarize_format(KvCacheFormat::kTurbo4_0, "TURBO4_0"),
      summarize_format(KvCacheFormat::kTurbo3_0, "TURBO3_0"),
  }};
}

static_assert(bytes_per_kv_pair_per_head(KvCacheFormat::kFp16) == 512);
static_assert(bytes_per_kv_pair_per_head(KvCacheFormat::kQ8_0) == 272);
static_assert(bytes_per_kv_pair_per_head(KvCacheFormat::kK8V4) == 208);
static_assert(bytes_per_kv_pair_per_head(KvCacheFormat::kTurbo4_0) == 136);
static_assert(bytes_per_kv_pair_per_head(KvCacheFormat::kTurbo3_0) == 104);

}  // namespace strata::glimmer::turboquant

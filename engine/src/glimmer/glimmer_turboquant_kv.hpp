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

inline constexpr std::array<float, 16> kCentroids4Bit = {
    -0.173926f, -0.117195f, -0.089527f, -0.068756f,
    -0.051262f, -0.035597f, -0.020989f, -0.006938f,
     0.006938f,  0.020989f,  0.035597f,  0.051262f,
     0.068756f,  0.089527f,  0.117195f,  0.173926f
};

inline constexpr std::array<float, 15> kMidpoints4Bit = {
    -0.145561f, -0.103361f, -0.079142f, -0.060009f,
    -0.043430f, -0.028293f, -0.013964f,  0.000000f,
     0.013964f,  0.028293f,  0.043430f,  0.060009f,
     0.079142f,  0.103361f,  0.145561f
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
[[nodiscard]] constexpr uint8_t nearest_centroid_2bit(float val) noexcept {
  if (val < kMidpoints2Bit[0]) return 0U;
  if (val < kMidpoints2Bit[1]) return 1U;
  if (val < kMidpoints2Bit[2]) return 2U;
  return 3U;
}

[[nodiscard]] constexpr uint8_t nearest_centroid_3bit(float val) noexcept {
  if (val < kMidpoints3Bit[0]) return 0U;
  if (val < kMidpoints3Bit[1]) return 1U;
  if (val < kMidpoints3Bit[2]) return 2U;
  if (val < kMidpoints3Bit[3]) return 3U;
  if (val < kMidpoints3Bit[4]) return 4U;
  if (val < kMidpoints3Bit[5]) return 5U;
  if (val < kMidpoints3Bit[6]) return 6U;
  return 7U;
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
// Quantize / Dequantize: BlockTurbo3_0
// ============================================================================
inline void quantize_turbo3_0(const float* src128, BlockTurbo3_0& dst) noexcept {
  dst = BlockTurbo3_0{};
  std::array<float, kHeadDim> buf{};
  double sum_sq = 0.0;
  for (size_t i = 0; i < kHeadDim; ++i) {
    const float v = sanitize_finite(src128[i]);
    buf[i] = v;
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const float norm = static_cast<float>(std::sqrt(sum_sq));
  if (!(norm > 1e-12f) || !std::isfinite(norm)) {
    return;  // zero block
  }

  store_fp16_safe(&dst.norm, norm);
  const float eff_norm = load_fp16_safe(&dst.norm);
  if (!(eff_norm > 0.0f)) {
    dst = BlockTurbo3_0{};
    return;
  }

  // Normalize to unit sphere, then rotate with deterministic R = D2 * H * D1
  const float inv_norm = 1.0f / eff_norm;
  for (size_t i = 0; i < kHeadDim; ++i) {
    buf[i] *= inv_norm;
  }
  rotate_forward_128(buf.data());

  // 2-bit Lloyd-Max PolarQuant + compute residual r = u - u_hat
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
    // Project residual through orthogonal QJL operator S and record 1-bit signs
    qjl_project_forward_128(res.data());
    for (size_t i = 0; i < kHeadDim; ++i) {
      if (res[i] >= 0.0f) {
        dst.qjl_signs[i >> 3U] |= static_cast<uint8_t>(1U << (i & 7U));
      }
    }
  }
}

inline void dequantize_turbo3_0(const BlockTurbo3_0& src, float* dst128,
                                bool apply_qjl_residual = false) noexcept {
  const float norm = load_fp16_safe(&src.norm);
  if (!(norm > 0.0f)) {
    std::memset(dst128, 0, kHeadDim * sizeof(float));
    return;
  }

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
      for (size_t i = 0; i < kHeadDim; ++i) {
        u_hat[i] += qjl_scale * sgn[i];
      }
    }
  }

  rotate_inverse_128(u_hat.data());
  for (size_t i = 0; i < kHeadDim; ++i) {
    dst128[i] = sanitize_finite(u_hat[i] * norm);
  }
}

// ============================================================================
// Quantize / Dequantize: BlockTurbo4_0
// ============================================================================
inline void quantize_turbo4_0(const float* src128, BlockTurbo4_0& dst) noexcept {
  dst = BlockTurbo4_0{};
  std::array<float, kHeadDim> buf{};
  double sum_sq = 0.0;
  for (size_t i = 0; i < kHeadDim; ++i) {
    const float v = sanitize_finite(src128[i]);
    buf[i] = v;
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const float norm = static_cast<float>(std::sqrt(sum_sq));
  if (!(norm > 1e-12f) || !std::isfinite(norm)) {
    return;  // zero block
  }

  store_fp16_safe(&dst.norm, norm);
  const float eff_norm = load_fp16_safe(&dst.norm);
  if (!(eff_norm > 0.0f)) {
    dst = BlockTurbo4_0{};
    return;
  }

  const float inv_norm = 1.0f / eff_norm;
  for (size_t i = 0; i < kHeadDim; ++i) {
    buf[i] *= inv_norm;
  }
  rotate_forward_128(buf.data());

  // 3-bit Lloyd-Max PolarQuant + residual r = u - u_hat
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
      if (res[i] >= 0.0f) {
        dst.qjl_signs[i >> 3U] |= static_cast<uint8_t>(1U << (i & 7U));
      }
    }
  }
}

inline void dequantize_turbo4_0(const BlockTurbo4_0& src, float* dst128,
                                bool apply_qjl_residual = false) noexcept {
  const float norm = load_fp16_safe(&src.norm);
  if (!(norm > 0.0f)) {
    std::memset(dst128, 0, kHeadDim * sizeof(float));
    return;
  }

  std::array<float, kHeadDim> u_hat{};
  for (size_t g = 0; g < kHeadDim / 8; ++g) {
    uint8_t idx8[8]{};
    unpack_8x3bit(&src.qs[g * 3], idx8);
    for (size_t j = 0; j < 8; ++j) {
      u_hat[g * 8 + j] = kCentroids3Bit[idx8[j]];
    }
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
      for (size_t i = 0; i < kHeadDim; ++i) {
        u_hat[i] += qjl_scale * sgn[i];
      }
    }
  }

  rotate_inverse_128(u_hat.data());
  for (size_t i = 0; i < kHeadDim; ++i) {
    dst128[i] = sanitize_finite(u_hat[i] * norm);
  }
}

// ============================================================================
// Fused Inner Products (with unbiased QJL residual correction)
//   <q, k> = ||k||_2 * ( <Rq, u_hat> + sqrt(pi/2)/sqrt(d) * ||r||_2 * <S*Rq, sgn> )
// ============================================================================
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

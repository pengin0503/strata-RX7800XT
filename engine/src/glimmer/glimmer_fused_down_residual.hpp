#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Phase 7: Fused FFN Down-Proj + Post-FFW Residual +
// Optional ControlVector + Next-Layer Centered RMSNorm + Q8_1 Re-Quantization
//
// Target geometry (Meta Muse Glimmer 1.5 30B, RX 7800 XT gfx1101):
//   - hidden_size       = 6656  (208 Q8_1 blocks of 32, 26 IQ3_XXS blocks of 256)
//   - intermediate_size = 19968 (78 IQ3_XXS blocks of 256)
//   - num_layers        = 52
//
// Eliminates the standalone post-FFW centered RMSNorm + Q8_1 quant kernel
// launch (-52 launches/tok) and avoids the intermediate [6656] FP16 VRAM
// write-then-read round-trip (26,624 B/layer, 1,384,448 B/tok across 52 layers).
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_quant_dequant.hpp"

#include <algorithm>
#include <cmath>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace strata::glimmer::fused_down {

// ============================================================================
// Architecture & Format Constants
// ============================================================================
static constexpr uint32_t kDefaultHiddenSize = GlimmerConfig::kHiddenSize;             // 6656
static constexpr uint32_t kDefaultIntermediateSize = GlimmerConfig::kIntermediateSize; // 19968
static constexpr uint32_t kDefaultNumLayers = GlimmerConfig::kNumLayers;               // 52
static constexpr uint32_t kQ8_1BlockSize = 32U;
static constexpr uint32_t kIq3XxsBlockSize = 256U;
static constexpr size_t kQ8_1BlockBytes = sizeof(block_q8_1);
static constexpr size_t kIq3XxsBlockBytes = sizeof(block_iq3_xxs);
static constexpr float kQ8_1ScaleEps = 1e-7f;

static_assert(kQ8_1BlockSize == QK8_1, "Q8_1 block size must be 32");
static_assert(kQ8_1BlockBytes == 36U, "block_q8_1 must be 36 bytes");
static_assert(kIq3XxsBlockBytes == 98U, "block_iq3_xxs must be 98 bytes");
static_assert((kDefaultHiddenSize % kQ8_1BlockSize) == 0U, "hidden must divide 32");
static_assert((kDefaultIntermediateSize % kIq3XxsBlockSize) == 0U,
              "intermediate must divide 256");

// ============================================================================
// Align-Safe Helpers & Sanitizers
// ============================================================================
[[nodiscard]] inline float sanitize_f32(float x) noexcept {
  return std::isfinite(x) ? x : 0.0f;
}

[[nodiscard]] inline double sanitize_f64(double x) noexcept {
  return std::isfinite(x) ? x : 0.0;
}

inline void pack_block_q8_1_safe(block_q8_1* dst,
                                 float d,
                                 float s,
                                 const int8_t qs[kQ8_1BlockSize]) noexcept {
  const uint16_t d_h = quant::fp32_to_fp16_safe(d);
  const uint16_t s_h = quant::fp32_to_fp16_safe(s);
  uint8_t* raw = reinterpret_cast<uint8_t*>(dst);
  std::memcpy(raw + 0U, &d_h, sizeof(d_h));
  std::memcpy(raw + 2U, &s_h, sizeof(s_h));
  std::memcpy(raw + 4U, qs, kQ8_1BlockSize);
}

[[nodiscard]] inline bool block_q8_1_equal(const block_q8_1& a,
                                           const block_q8_1& b) noexcept {
  return std::memcmp(&a, &b, sizeof(block_q8_1)) == 0;
}

inline void quantize_block_q8_1_safe(const float vals[kQ8_1BlockSize],
                                     block_q8_1* dst) noexcept {
  float amax = 0.0f;
  for (uint32_t j = 0; j < kQ8_1BlockSize; ++j) {
    const float v = sanitize_f32(vals[j]);
    amax = std::max(amax, std::fabs(v));
  }
  const float d = (amax > kQ8_1ScaleEps && std::isfinite(amax)) ? (amax / 127.0f) : 0.0f;
  const float inv_d = (d > kQ8_1ScaleEps && std::isfinite(1.0f / d)) ? (1.0f / d) : 0.0f;

  int8_t qs[kQ8_1BlockSize]{};
  float q_sum = 0.0f;
  for (uint32_t j = 0; j < kQ8_1BlockSize; ++j) {
    const float v = sanitize_f32(vals[j]);
    int32_t q = 0;
    if (inv_d > 0.0f) {
      const float scaled = sanitize_f32(v * inv_d);
      q = static_cast<int32_t>(std::lrintf(scaled));
      if (q < -127) q = -127;
      if (q > 127) q = 127;
    }
    qs[j] = static_cast<int8_t>(q);
    q_sum += static_cast<float>(q);
  }
  const float s = sanitize_f32(d * q_sum);
  pack_block_q8_1_safe(dst, d, s, qs);
}

[[nodiscard]] inline float compute_safe_inv_rms(double sum_sq,
                                                size_t n,
                                                float eps) noexcept {
  if (n == 0U || !std::isfinite(sum_sq) || sum_sq <= 0.0) {
    return 0.0f;
  }
  const double safe_eps =
      (std::isfinite(eps) && eps > 0.0f) ? static_cast<double>(eps) : 1e-12;
  const double denom = sum_sq / static_cast<double>(n) + safe_eps;
  if (!std::isfinite(denom) || denom <= 0.0) {
    return 0.0f;
  }
  const double inv = 1.0 / std::sqrt(denom);
  return std::isfinite(inv) ? static_cast<float>(inv) : 0.0f;
}

// ============================================================================
// Exact Traffic & Launch-Count Analyzer
// ============================================================================
struct FusedDownSavingsReport {
  uint32_t hidden_size = kDefaultHiddenSize;
  uint32_t intermediate_size = kDefaultIntermediateSize;
  uint32_t num_layers = kDefaultNumLayers;

  // Launch counts per token
  uint32_t unfused_launches_per_layer = 2U;  // down_proj+res, standalone norm+q8_1
  uint32_t fused_launches_per_layer = 1U;
  uint32_t launches_saved_per_layer = 1U;
  uint32_t unfused_launches_total = 0U;
  uint32_t fused_launches_total = 0U;
  uint32_t launches_saved_total = 0U;  // 52 for Glimmer 1.5 30B

  // VRAM traffic saved by eliminating the intermediate [hidden] FP16 round-trip
  size_t fp16_hidden_bytes_per_layer = 0U;
  size_t vram_bytes_saved_per_layer = 0U;   // write + read of intermediate [H] FP16
  size_t vram_bytes_saved_total = 0U;       // across all layers per token
  size_t q8_1_blocks_per_layer = 0U;
  size_t q8_1_bytes_per_layer = 0U;
  double launch_reduction_pct = 0.0;
};

[[nodiscard]] constexpr FusedDownSavingsReport analyze_fused_down_savings(
    uint32_t hidden_size = kDefaultHiddenSize,
    uint32_t intermediate_size = kDefaultIntermediateSize,
    uint32_t num_layers = kDefaultNumLayers) noexcept {
  FusedDownSavingsReport r{};
  r.hidden_size = hidden_size;
  r.intermediate_size = intermediate_size;
  r.num_layers = num_layers;

  r.unfused_launches_per_layer = 2U;
  r.fused_launches_per_layer = 1U;
  r.launches_saved_per_layer = r.unfused_launches_per_layer - r.fused_launches_per_layer;
  r.unfused_launches_total = r.unfused_launches_per_layer * num_layers;
  r.fused_launches_total = r.fused_launches_per_layer * num_layers;
  r.launches_saved_total = r.launches_saved_per_layer * num_layers;

  r.fp16_hidden_bytes_per_layer = static_cast<size_t>(hidden_size) * sizeof(uint16_t);
  // Intermediate [hidden_size] FP16 write-then-read round-trip eliminated per layer.
  r.vram_bytes_saved_per_layer = 2U * r.fp16_hidden_bytes_per_layer;
  r.vram_bytes_saved_total = r.vram_bytes_saved_per_layer * static_cast<size_t>(num_layers);

  r.q8_1_blocks_per_layer = static_cast<size_t>(hidden_size) / kQ8_1BlockSize;
  r.q8_1_bytes_per_layer = r.q8_1_blocks_per_layer * kQ8_1BlockBytes;

  if (r.unfused_launches_total > 0U) {
    r.launch_reduction_pct =
        100.0 * static_cast<double>(r.launches_saved_total) /
        static_cast<double>(r.unfused_launches_total);
  }
  return r;
}

// ============================================================================
// Single-Pass Fused Kernel Reference Implementations (Host / CPU-Mirror)
//
// Operation (single pass over output rows h = 0..H-1, no [H] FP16 temp buffer):
//   1. proj[h] = dot_f64(w_down[h, 0..I-1], ffn_mid[0..I-1])
//   2. y = sanitize(residual_io[h]) + proj[h]
//          + (cvec ? sanitize(cvec_scale * sanitize(cvec[h])) : 0.0f)
//      residual_io[h] = y
//      sum_sq += double(y) * double(y)
//   3. inv_rms = safe_inv_rms(sum_sq, H, eps)
//      For each Q8_1 block b = 0..(H/32 - 1):
//        nv[j] = y[b*32+j] * inv_rms * (weight_shift + sanitize(next_norm_w[b*32+j]))
//        out_q8_1[b] = quantize_q8_1(nv)  (d = amax/127, s = d*sum(qs))
// ============================================================================
[[nodiscard]] inline bool fused_down_residual_rmsnorm_q8_1_f32(
    std::span<const float> w_down,          // [H * I], row-major
    std::span<const float> ffn_mid,         // [I]
    std::span<float> residual_io,           // [H], updated in-place
    std::span<const float> next_norm_w,     // [H]
    std::span<block_q8_1> out_q8_1,         // [H / 32]
    std::span<const float> control_vec = {},// optional [H]
    float control_scale = 1.0f,
    float eps = GlimmerConfig::kPreNormEps,
    float weight_shift = GlimmerConfig::kBlockNormWeightShift) noexcept {
  const size_t h = residual_io.size();
  const size_t inter = ffn_mid.size();
  if (h == 0U || inter == 0U || (h % kQ8_1BlockSize) != 0U) return false;
  if (h > (std::numeric_limits<size_t>::max() / inter)) return false;
  if (w_down.size() < h * inter) return false;
  if (next_norm_w.size() != h) return false;
  if (out_q8_1.size() != (h / kQ8_1BlockSize)) return false;
  if (!control_vec.empty() && control_vec.size() != h) return false;

  const bool has_cvec = !control_vec.empty();
  const float safe_cscale = sanitize_f32(control_scale);
  const float safe_wshift = sanitize_f32(weight_shift);

  // Wave s11p37: hoist sanitize_f32(ffn_mid) once (I calls vs H*I) + AVX2/FMA FP64 dot (0.0 err, ~4x faster).
  thread_local std::vector<float> mid_san;
  if (mid_san.size() < inter) mid_san.resize(inter);
  for (size_t k = 0; k < inter; ++k) mid_san[k] = sanitize_f32(ffn_mid[k]);

  double sum_sq = 0.0;
  for (size_t row = 0; row < h; ++row) {
    const float* w_row = w_down.data() + row * inter;
    double acc = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
    {
      const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
      __m256d acc0 = _mm256_setzero_pd();
      __m256d acc1 = _mm256_setzero_pd();
      const size_t k_vec_end = inter & ~static_cast<size_t>(7U);
      size_t k = 0;
      for (; k < k_vec_end; k += 8) {
        const __m256 wv = _mm256_loadu_ps(w_row + k);
        const __m256i cmp = _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_castps_si256(wv), exp_mask), exp_mask);
        if (__builtin_expect(_mm256_testz_si256(cmp, cmp) != 0, 1)) {
          const __m256 mv = _mm256_loadu_ps(mid_san.data() + k);
          acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(wv)),
                                 _mm256_cvtps_pd(_mm256_castps256_ps128(mv)), acc0);
          acc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(wv, 1)),
                                 _mm256_cvtps_pd(_mm256_extractf128_ps(mv, 1)), acc1);
        } else {
          double tail = 0.0;
          for (size_t j = 0; j < 8; ++j) {
            tail += static_cast<double>(sanitize_f32(w_row[k + j])) *
                    static_cast<double>(mid_san[k + j]);
          }
          acc0 = _mm256_add_pd(acc0, _mm256_set_pd(0.0, 0.0, 0.0, tail));
        }
      }
      acc0 = _mm256_add_pd(acc0, acc1);
      alignas(32) double tmp[4];
      _mm256_store_pd(tmp, acc0);
      acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
      for (; k < inter; ++k) {
        acc += static_cast<double>(sanitize_f32(w_row[k])) *
               static_cast<double>(mid_san[k]);
      }
    }
#else
    for (size_t k = 0; k < inter; ++k) {
      acc += static_cast<double>(sanitize_f32(w_row[k])) *
             static_cast<double>(mid_san[k]);
    }
#endif
    const float proj = sanitize_f32(static_cast<float>(acc));
    float y = sanitize_f32(residual_io[row]) + proj;
    if (has_cvec) {
      y += sanitize_f32(safe_cscale * sanitize_f32(control_vec[row]));
    }
    y = sanitize_f32(y);
    residual_io[row] = y;
    const double yd = static_cast<double>(y);
    sum_sq += yd * yd;
  }

  const float inv_rms = compute_safe_inv_rms(sum_sq, h, eps);
  const size_t num_blocks = h / kQ8_1BlockSize;
  for (size_t b = 0; b < num_blocks; ++b) {
    float normed[kQ8_1BlockSize]{};
    const size_t base = b * kQ8_1BlockSize;
    for (uint32_t j = 0; j < kQ8_1BlockSize; ++j) {
      const size_t idx = base + static_cast<size_t>(j);
      const float w = safe_wshift + sanitize_f32(next_norm_w[idx]);
      normed[j] = sanitize_f32(residual_io[idx] * inv_rms * w);
    }
    quantize_block_q8_1_safe(normed, &out_q8_1[b]);
  }
  return true;
}

// Wave s11p57: generic quantized fused Down+Residual+RMSNorm+Q8_1 for all 14 GSQ-RCO types.
[[nodiscard]] inline bool fused_down_residual_rmsnorm_q8_1_quant(
    mckp::GgmlType type,
    std::span<const uint8_t> w_down_quant,  // [H * row_bytes(type, I)]
    std::span<const float> ffn_mid,         // [I], I % qk == 0
    std::span<float> residual_io,           // [H], updated in-place
    std::span<const float> next_norm_w,     // [H]
    std::span<block_q8_1> out_q8_1,         // [H / 32]
    std::span<const float> control_vec = {},// optional [H]
    float control_scale = 1.0f,
    float eps = GlimmerConfig::kPreNormEps,
    float weight_shift = GlimmerConfig::kBlockNormWeightShift) noexcept {
  const size_t h = residual_io.size();
  const size_t inter = ffn_mid.size();
  if (h == 0U || inter == 0U || (h % kQ8_1BlockSize) != 0U) return false;
  const size_t row_bytes = mckp::row_bytes(type, inter);
  if (row_bytes == 0U) return false;
  if (h > (std::numeric_limits<size_t>::max() / row_bytes)) return false;
  if (w_down_quant.size() < h * row_bytes) return false;
  if (next_norm_w.size() != h) return false;
  if (out_q8_1.size() != (h / kQ8_1BlockSize)) return false;
  if (!control_vec.empty() && control_vec.size() != h) return false;

  const bool has_cvec = !control_vec.empty();
  const float safe_cscale = sanitize_f32(control_scale);
  const float safe_wshift = sanitize_f32(weight_shift);

  double sum_sq = 0.0;
  for (size_t row = 0; row < h; ++row) {
    float proj = 0.0f;
    if (!quant::vec_dot_quant_f32(type,
                                  w_down_quant.data() + row * row_bytes,
                                  row_bytes,
                                  ffn_mid.data(),
                                  inter,
                                  proj)) {
      return false;
    }
    float y = sanitize_f32(residual_io[row]) + sanitize_f32(proj);
    if (has_cvec) {
      y += sanitize_f32(safe_cscale * sanitize_f32(control_vec[row]));
    }
    y = sanitize_f32(y);
    residual_io[row] = y;
    const double yd = static_cast<double>(y);
    sum_sq += yd * yd;
  }

  const float inv_rms = compute_safe_inv_rms(sum_sq, h, eps);
  const size_t num_blocks = h / kQ8_1BlockSize;
  for (size_t b = 0; b < num_blocks; ++b) {
    float normed[kQ8_1BlockSize]{};
    const size_t base = b * kQ8_1BlockSize;
    for (uint32_t j = 0; j < kQ8_1BlockSize; ++j) {
      const size_t idx = base + static_cast<size_t>(j);
      const float w = safe_wshift + sanitize_f32(next_norm_w[idx]);
      normed[j] = sanitize_f32(residual_io[idx] * inv_rms * w);
    }
    quantize_block_q8_1_safe(normed, &out_q8_1[b]);
  }
  return true;
}

[[nodiscard]] inline bool fused_down_residual_rmsnorm_q8_1_iq3xxs(
    std::span<const uint8_t> w_down_iq3xxs, // [H * (I/256) * 98]
    std::span<const float> ffn_mid,         // [I], I % 256 == 0
    std::span<float> residual_io,           // [H], updated in-place
    std::span<const float> next_norm_w,     // [H]
    std::span<block_q8_1> out_q8_1,         // [H / 32]
    std::span<const float> control_vec = {},// optional [H]
    float control_scale = 1.0f,
    float eps = GlimmerConfig::kPreNormEps,
    float weight_shift = GlimmerConfig::kBlockNormWeightShift) noexcept {
  return fused_down_residual_rmsnorm_q8_1_quant(
      mckp::GgmlType::kIQ3_XXS,
      w_down_iq3xxs, ffn_mid, residual_io, next_norm_w, out_q8_1,
      control_vec, control_scale, eps, weight_shift);
}

// ============================================================================
// Unfused 3-Step Reference (for parity verification)
//   Step 1: down_proj -> temp_down[H]
//   Step 2: residual_io += temp_down + cvec
//   Step 3: centered_rmsnorm(residual_io, next_norm_w) -> quant_q8_1(out_q8_1)
// ============================================================================
namespace ref {

[[nodiscard]] inline bool unfused_down_residual_rmsnorm_q8_1_f32(
    std::span<const float> w_down,
    std::span<const float> ffn_mid,
    std::span<float> temp_down,
    std::span<float> residual_io,
    std::span<const float> next_norm_w,
    std::span<float> temp_normed,
    std::span<block_q8_1> out_q8_1,
    std::span<const float> control_vec = {},
    float control_scale = 1.0f,
    float eps = GlimmerConfig::kPreNormEps,
    float weight_shift = GlimmerConfig::kBlockNormWeightShift) noexcept {
  const size_t h = residual_io.size();
  const size_t inter = ffn_mid.size();
  if (h == 0U || inter == 0U || (h % kQ8_1BlockSize) != 0U) return false;
  if (temp_down.size() != h || temp_normed.size() != h || next_norm_w.size() != h) return false;
  if (out_q8_1.size() != (h / kQ8_1BlockSize)) return false;
  if (h > (std::numeric_limits<size_t>::max() / inter) || w_down.size() < h * inter) return false;
  if (!control_vec.empty() && control_vec.size() != h) return false;

  // Step 1: down_proj
  for (size_t row = 0; row < h; ++row) {
    const float* w_row = w_down.data() + row * inter;
    double acc = 0.0;
    for (size_t k = 0; k < inter; ++k) {
      acc += static_cast<double>(sanitize_f32(w_row[k])) *
             static_cast<double>(sanitize_f32(ffn_mid[k]));
    }
    temp_down[row] = sanitize_f32(static_cast<float>(acc));
  }

  // Step 2: residual + optional cvec
  const bool has_cvec = !control_vec.empty();
  const float safe_cscale = sanitize_f32(control_scale);
  for (size_t i = 0; i < h; ++i) {
    float y = sanitize_f32(residual_io[i]) + sanitize_f32(temp_down[i]);
    if (has_cvec) {
      y += sanitize_f32(safe_cscale * sanitize_f32(control_vec[i]));
    }
    residual_io[i] = sanitize_f32(y);
  }

  // Step 3: centered_rmsnorm + quant_q8_1
  double sum_sq = 0.0;
  for (size_t i = 0; i < h; ++i) {
    const double yd = static_cast<double>(residual_io[i]);
    sum_sq += yd * yd;
  }
  const float inv_rms = compute_safe_inv_rms(sum_sq, h, eps);
  const float safe_wshift = sanitize_f32(weight_shift);
  for (size_t i = 0; i < h; ++i) {
    const float w = safe_wshift + sanitize_f32(next_norm_w[i]);
    temp_normed[i] = sanitize_f32(residual_io[i] * inv_rms * w);
  }
  const size_t num_blocks = h / kQ8_1BlockSize;
  for (size_t b = 0; b < num_blocks; ++b) {
    quantize_block_q8_1_safe(temp_normed.data() + b * kQ8_1BlockSize, &out_q8_1[b]);
  }
  return true;
}

[[nodiscard]] inline bool unfused_down_residual_rmsnorm_q8_1_iq3xxs(
    std::span<const uint8_t> w_down_iq3xxs,
    std::span<const float> ffn_mid,
    std::span<float> temp_down,
    std::span<float> residual_io,
    std::span<const float> next_norm_w,
    std::span<float> temp_normed,
    std::span<block_q8_1> out_q8_1,
    std::span<const float> control_vec = {},
    float control_scale = 1.0f,
    float eps = GlimmerConfig::kPreNormEps,
    float weight_shift = GlimmerConfig::kBlockNormWeightShift) noexcept {
  const size_t h = residual_io.size();
  const size_t inter = ffn_mid.size();
  if (h == 0U || inter == 0U || (h % kQ8_1BlockSize) != 0U || (inter % kIq3XxsBlockSize) != 0U) {
    return false;
  }
  if (temp_down.size() != h || temp_normed.size() != h || next_norm_w.size() != h) return false;
  if (out_q8_1.size() != (h / kQ8_1BlockSize)) return false;
  const size_t row_bytes = (inter / kIq3XxsBlockSize) * kIq3XxsBlockBytes;
  if (h > (std::numeric_limits<size_t>::max() / row_bytes) ||
      w_down_iq3xxs.size() < h * row_bytes) {
    return false;
  }
  if (!control_vec.empty() && control_vec.size() != h) return false;

  // Step 1: IQ3_XXS down_proj
  for (size_t row = 0; row < h; ++row) {
    float proj = 0.0f;
    if (!quant::vec_dot_quant_f32(mckp::GgmlType::kIQ3_XXS,
                                  w_down_iq3xxs.data() + row * row_bytes,
                                  row_bytes,
                                  ffn_mid.data(),
                                  inter,
                                  proj)) {
      return false;
    }
    temp_down[row] = sanitize_f32(proj);
  }

  // Step 2: residual + optional cvec
  const bool has_cvec = !control_vec.empty();
  const float safe_cscale = sanitize_f32(control_scale);
  for (size_t i = 0; i < h; ++i) {
    float y = sanitize_f32(residual_io[i]) + sanitize_f32(temp_down[i]);
    if (has_cvec) {
      y += sanitize_f32(safe_cscale * sanitize_f32(control_vec[i]));
    }
    residual_io[i] = sanitize_f32(y);
  }

  // Step 3: centered_rmsnorm + quant_q8_1
  double sum_sq = 0.0;
  for (size_t i = 0; i < h; ++i) {
    const double yd = static_cast<double>(residual_io[i]);
    sum_sq += yd * yd;
  }
  const float inv_rms = compute_safe_inv_rms(sum_sq, h, eps);
  const float safe_wshift = sanitize_f32(weight_shift);
  for (size_t i = 0; i < h; ++i) {
    const float w = safe_wshift + sanitize_f32(next_norm_w[i]);
    temp_normed[i] = sanitize_f32(residual_io[i] * inv_rms * w);
  }
  const size_t num_blocks = h / kQ8_1BlockSize;
  for (size_t b = 0; b < num_blocks; ++b) {
    quantize_block_q8_1_safe(temp_normed.data() + b * kQ8_1BlockSize, &out_q8_1[b]);
  }
  return true;
}

}  // namespace ref

struct ParityResult {
  float max_abs_err = 0.0f;
  bool q8_1_exact_match = true;
  size_t mismatch_blocks = 0U;
  size_t first_mismatch_block = 0U;
};

[[nodiscard]] inline ParityResult compare_parity(
    std::span<const float> ref_hidden,
    std::span<const float> fused_hidden,
    std::span<const block_q8_1> ref_q8_1,
    std::span<const block_q8_1> fused_q8_1) noexcept {
  ParityResult res{};
  const size_t hn = std::min(ref_hidden.size(), fused_hidden.size());
  for (size_t i = 0; i < hn; ++i) {
    const float err = std::fabs(ref_hidden[i] - fused_hidden[i]);
    if (err > res.max_abs_err) res.max_abs_err = err;
  }
  const size_t bn = std::min(ref_q8_1.size(), fused_q8_1.size());
  for (size_t b = 0; b < bn; ++b) {
    if (!block_q8_1_equal(ref_q8_1[b], fused_q8_1[b])) {
      if (res.q8_1_exact_match) {
        res.q8_1_exact_match = false;
        res.first_mismatch_block = b;
      }
      ++res.mismatch_blocks;
    }
  }
  if (ref_q8_1.size() != fused_q8_1.size()) {
    res.q8_1_exact_match = false;
  }
  return res;
}

}  // namespace strata::glimmer::fused_down

#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Phase 8: Dynamic 256-Element Super-Block FFN Sparsity
//
// PowerInfer / TEAL / Q-Sparse-style activation-gated block skipping for the
// FFN down-projection (W_down [6656, 19968]) on RX 7800 XT (gfx1101, 624 GB/s
// GDDR6 bandwidth wall).
//
// Target geometry (Meta Muse Glimmer 1.5 30B):
//   - hidden_size       = 6,656  (26 x 256)
//   - intermediate_size = 19,968 (78 x 256 super-blocks)
//   - num_layers        = 52
//   - IQ3_XXS block     = 98 B / 256 weights -> 7,644 B / row -> 50.88 MB / layer
//
// Design:
//   - 78-bit compact mask (uint64_t words[2]) tracks active 256-element blocks.
//   - Per-block L-infinity norm (max |x_i|) > tau marks a block active.
//     * At tau = 0.0f: skips exact-zero blocks with bit-exact 0.0 error.
//     * At tau > 0.0f: opt-in near-zero block skipping to save GDDR6 traffic.
//   - Sparse down-proj skips inactive super-blocks completely without touching
//     their weight bytes in memory.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_quant_dequant.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace strata::glimmer::ffn_sparse {

// ============================================================================
// Architecture & Format Constants
// ============================================================================
static constexpr uint32_t kDefaultHiddenSize = GlimmerConfig::kHiddenSize;             // 6656
static constexpr uint32_t kDefaultIntermediateSize = GlimmerConfig::kIntermediateSize; // 19968
static constexpr uint32_t kDefaultNumLayers = GlimmerConfig::kNumLayers;               // 52
static constexpr uint32_t kSuperBlockSize = 256U;
static constexpr uint32_t kNumSuperBlocks = kDefaultIntermediateSize / kSuperBlockSize; // 78
static constexpr uint32_t kMaskWords = 2U;
static constexpr uint64_t kWord1ValidMask = (1ULL << (kNumSuperBlocks - 64U)) - 1ULL;  // 14 bits
static constexpr size_t kIq3XxsBlockBytes = sizeof(block_iq3_xxs);                     // 98 B
static constexpr size_t kF32SuperBlockBytes = static_cast<size_t>(kSuperBlockSize) * sizeof(float); // 1024 B
static constexpr double kRx7800XtBandwidthGBs = 624.0;                                 // decimal GB/s

static_assert(kDefaultIntermediateSize == kNumSuperBlocks * kSuperBlockSize,
              "intermediate_size must equal 78 * 256");
static_assert(kNumSuperBlocks == 78U, "expected 78 super-blocks for Glimmer 1.5 30B");
static_assert(kNumSuperBlocks <= kMaskWords * 64U, "mask must hold all 78 bits");
static_assert(kIq3XxsBlockBytes == 98U, "block_iq3_xxs must be 98 bytes");

// ============================================================================
// 1. Compact 78-Bit Super-Block Activity Mask (words[0]: 0..63, words[1]: 64..77)
// ============================================================================
struct FfnBlockMask78 {
  uint64_t words[kMaskWords]{0ULL, 0ULL};

  constexpr void clear() noexcept {
    words[0] = 0ULL;
    words[1] = 0ULL;
  }

  constexpr void set_active(uint32_t b, bool active = true) noexcept {
    if (b >= kNumSuperBlocks) {
      return;
    }
    const uint32_t word_idx = b >> 6U;
    const uint64_t bit = 1ULL << (b & 63U);
    if (active) {
      words[word_idx] |= bit;
    } else {
      words[word_idx] &= ~bit;
    }
  }

  [[nodiscard]] constexpr bool is_active(uint32_t b) const noexcept {
    if (b >= kNumSuperBlocks) {
      return false;
    }
    const uint32_t word_idx = b >> 6U;
    const uint64_t bit = 1ULL << (b & 63U);
    return (words[word_idx] & bit) != 0ULL;
  }

  [[nodiscard]] constexpr uint32_t active_count() const noexcept {
    const uint64_t w0 = words[0];
    const uint64_t w1 = words[1] & kWord1ValidMask;
    return static_cast<uint32_t>(std::popcount(w0) + std::popcount(w1));
  }

  [[nodiscard]] constexpr uint32_t active_count_in(uint32_t num_blocks) const noexcept {
    const uint32_t capped = (num_blocks < kNumSuperBlocks) ? num_blocks : kNumSuperBlocks;
    uint32_t count = 0U;
    for (uint32_t b = 0U; b < capped; ++b) {
      if (is_active(b)) {
        ++count;
      }
    }
    return count;
  }

  [[nodiscard]] constexpr uint32_t inactive_count() const noexcept {
    return kNumSuperBlocks - active_count();
  }

  [[nodiscard]] constexpr double sparsity_ratio() const noexcept {
    return static_cast<double>(inactive_count()) / static_cast<double>(kNumSuperBlocks);
  }

  [[nodiscard]] constexpr double sparsity_ratio_in(uint32_t num_blocks) const noexcept {
    const uint32_t capped = (num_blocks < kNumSuperBlocks) ? num_blocks : kNumSuperBlocks;
    if (capped == 0U) {
      return 0.0;
    }
    return static_cast<double>(capped - active_count_in(capped)) / static_cast<double>(capped);
  }
};

// ============================================================================
// 2. Per-256-Block L-Infinity Norm Mask Builder
//    Marks block b active iff max_{i in block b} |x_i| > tau.
//    At tau == 0.0f: exact-zero blocks (amax == 0.0f) are skipped with 0 error.
//    At tau > 0.0f: near-zero blocks (amax <= tau) are skipped (opt-in lossy).
// ============================================================================
[[nodiscard]] inline FfnBlockMask78 build_ffn_active_block_mask(
    std::span<const float> ffn_mid,
    float tau = 0.0f) noexcept {
  FfnBlockMask78 mask{};
  const float safe_tau = (std::isfinite(tau) && tau >= 0.0f) ? tau : 0.0f;
  const size_t full_blocks = ffn_mid.size() / kSuperBlockSize;
  const uint32_t num_blocks = static_cast<uint32_t>(
      std::min<size_t>(full_blocks, kNumSuperBlocks));

  for (uint32_t b = 0U; b < num_blocks; ++b) {
    const size_t base = static_cast<size_t>(b) * kSuperBlockSize;
    float block_amax = 0.0f;
    for (size_t j = 0U; j < kSuperBlockSize; ++j) {
      const float v = quant::sanitize_f32(ffn_mid[base + j]);
      const float av = std::fabs(v);
      if (av > block_amax) {
        block_amax = av;
      }
    }
    if (block_amax > safe_tau) {
      mask.set_active(b, true);
    }
  }
  return mask;
}

// ============================================================================
// 3. Block-Sparse Down-Projection Kernels (Host / CPU-Mirror)
//    Inactive super-blocks are skipped completely — their weight bytes are
//    never read from memory.
// ============================================================================
[[nodiscard]] inline bool ffn_down_block_sparse_f32(
    std::span<const float> w_down,   // [H * I], row-major
    std::span<const float> ffn_mid,  // [I], I must be multiple of 256 and <= 78 * 256
    const FfnBlockMask78& mask,
    std::span<float> out,            // [H]
    size_t* blocks_read = nullptr,
    size_t* bytes_read = nullptr) noexcept {
  const size_t n_out = out.size();
  const size_t k = ffn_mid.size();
  if (n_out == 0U || k == 0U) {
    return false;
  }
  if ((k % kSuperBlockSize) != 0U) {
    return false;
  }
  const size_t num_blocks_sz = k / kSuperBlockSize;
  if (num_blocks_sz > kNumSuperBlocks) {
    return false;
  }
  if (n_out > (std::numeric_limits<size_t>::max() / k)) {
    return false;
  }
  if (w_down.size() < n_out * k) {
    return false;
  }

  const uint32_t num_blocks = static_cast<uint32_t>(num_blocks_sz);
  size_t touched_blocks = 0U;

  for (size_t h = 0U; h < n_out; ++h) {
    const float* w_row = w_down.data() + h * k;
    double acc = 0.0;
    for (uint32_t b = 0U; b < num_blocks; ++b) {
      if (!mask.is_active(b)) {
        continue;
      }
      ++touched_blocks;
      const size_t base = static_cast<size_t>(b) * kSuperBlockSize;
      const float* w_blk = w_row + base;
      const float* x_blk = ffn_mid.data() + base;
      for (size_t j = 0U; j < kSuperBlockSize; ++j) {
        acc += static_cast<double>(quant::sanitize_f32(w_blk[j])) *
               static_cast<double>(quant::sanitize_f32(x_blk[j]));
      }
    }
    out[h] = quant::sanitize_f32(static_cast<float>(acc));
  }

  if (blocks_read != nullptr) {
    *blocks_read = touched_blocks;
  }
  if (bytes_read != nullptr) {
    *bytes_read = touched_blocks * kF32SuperBlockBytes;
  }
  return true;
}

[[nodiscard]] inline bool ffn_down_block_sparse_iq3xxs(
    std::span<const uint8_t> w_down_iq3xxs, // [H * (I / 256) * 98]
    std::span<const float> ffn_mid,         // [I], I must be multiple of 256 and <= 78 * 256
    const FfnBlockMask78& mask,
    std::span<float> out,                   // [H]
    size_t* blocks_read = nullptr,
    size_t* bytes_read = nullptr) noexcept {
  const size_t n_out = out.size();
  const size_t k = ffn_mid.size();
  if (n_out == 0U || k == 0U) {
    return false;
  }
  if ((k % kSuperBlockSize) != 0U) {
    return false;
  }
  const size_t num_blocks_sz = k / kSuperBlockSize;
  if (num_blocks_sz > kNumSuperBlocks) {
    return false;
  }
  const size_t row_bytes = num_blocks_sz * kIq3XxsBlockBytes;
  if (n_out > (std::numeric_limits<size_t>::max() / row_bytes)) {
    return false;
  }
  if (w_down_iq3xxs.size() < n_out * row_bytes) {
    return false;
  }

  const uint32_t num_blocks = static_cast<uint32_t>(num_blocks_sz);
  size_t touched_blocks = 0U;
  float deq_buf[kSuperBlockSize]{};

  for (size_t h = 0U; h < n_out; ++h) {
    const uint8_t* w_row = w_down_iq3xxs.data() + h * row_bytes;
    double acc = 0.0;
    for (uint32_t b = 0U; b < num_blocks; ++b) {
      if (!mask.is_active(b)) {
        continue;
      }
      ++touched_blocks;
      const uint8_t* blk = w_row + static_cast<size_t>(b) * kIq3XxsBlockBytes;
      if (!quant::dequantize_row_iq3_xxs(blk, deq_buf, kSuperBlockSize)) {
        return false;
      }
      const float* x_blk = ffn_mid.data() + static_cast<size_t>(b) * kSuperBlockSize;
      for (size_t j = 0U; j < kSuperBlockSize; ++j) {
        acc += static_cast<double>(deq_buf[j]) *
               static_cast<double>(quant::sanitize_f32(x_blk[j]));
      }
    }
    out[h] = quant::sanitize_f32(static_cast<float>(acc));
  }

  if (blocks_read != nullptr) {
    *blocks_read = touched_blocks;
  }
  if (bytes_read != nullptr) {
    *bytes_read = touched_blocks * kIq3XxsBlockBytes;
  }
  return true;
}

// ============================================================================
// 4. Bandwidth Savings & Accuracy Report (52-Layer GDDR6 Accounting)
// ============================================================================
struct FfnSparsityBandwidthReport {
  uint32_t hidden_size = kDefaultHiddenSize;
  uint32_t intermediate_size = kDefaultIntermediateSize;
  uint32_t num_layers = kDefaultNumLayers;
  uint32_t num_super_blocks = kNumSuperBlocks;
  size_t bytes_per_super_block = kIq3XxsBlockBytes;

  double sparsity_ratio = 0.0;            // fraction in [0.0, 1.0]
  double dense_bytes_per_layer = 0.0;
  double sparse_bytes_per_layer = 0.0;
  double saved_bytes_per_layer = 0.0;
  double dense_mb_per_tok = 0.0;          // decimal MB (10^6 bytes) across all layers
  double sparse_mb_per_tok = 0.0;         // decimal MB (10^6 bytes) across all layers
  double saved_mb_per_tok = 0.0;          // decimal MB (10^6 bytes) saved per token
  double est_ms_saved_at_624gbs = 0.0;    // estimated GDDR6 time saved on RX 7800 XT

  // Numerical fidelity vs dense down-proj
  double cosine_similarity = 1.0;
  float max_abs_error = 0.0f;
  float mean_abs_error = 0.0f;
};

[[nodiscard]] constexpr FfnSparsityBandwidthReport compute_bandwidth_report(
    double sparsity_ratio,
    size_t bytes_per_super_block = kIq3XxsBlockBytes,
    uint32_t hidden_size = kDefaultHiddenSize,
    uint32_t intermediate_size = kDefaultIntermediateSize,
    uint32_t num_layers = kDefaultNumLayers) noexcept {
  FfnSparsityBandwidthReport r{};
  const double clamped_s = (sparsity_ratio < 0.0) ? 0.0
                         : (sparsity_ratio > 1.0) ? 1.0
                                                  : sparsity_ratio;
  r.hidden_size = hidden_size;
  r.intermediate_size = intermediate_size;
  r.num_layers = num_layers;
  r.num_super_blocks = intermediate_size / kSuperBlockSize;
  r.bytes_per_super_block = bytes_per_super_block;
  r.sparsity_ratio = clamped_s;

  const double row_bytes = static_cast<double>(r.num_super_blocks) *
                           static_cast<double>(bytes_per_super_block);
  r.dense_bytes_per_layer = static_cast<double>(hidden_size) * row_bytes;
  r.saved_bytes_per_layer = r.dense_bytes_per_layer * clamped_s;
  r.sparse_bytes_per_layer = r.dense_bytes_per_layer - r.saved_bytes_per_layer;

  const double total_dense_bytes = r.dense_bytes_per_layer * static_cast<double>(num_layers);
  const double total_saved_bytes = r.saved_bytes_per_layer * static_cast<double>(num_layers);
  const double total_sparse_bytes = total_dense_bytes - total_saved_bytes;

  r.dense_mb_per_tok = total_dense_bytes / 1.0e6;
  r.sparse_mb_per_tok = total_sparse_bytes / 1.0e6;
  r.saved_mb_per_tok = total_saved_bytes / 1.0e6;
  // GB/s == MB/ms in decimal units.
  r.est_ms_saved_at_624gbs = r.saved_mb_per_tok / kRx7800XtBandwidthGBs;
  return r;
}

[[nodiscard]] constexpr std::array<FfnSparsityBandwidthReport, 3>
compute_gddr6_sparsity_sweep_iq3xxs() noexcept {
  return {
      compute_bandwidth_report(0.20, kIq3XxsBlockBytes),
      compute_bandwidth_report(0.35, kIq3XxsBlockBytes),
      compute_bandwidth_report(0.50, kIq3XxsBlockBytes),
  };
}

[[nodiscard]] inline bool evaluate_sparsity_error(
    std::span<const float> dense_out,
    std::span<const float> sparse_out,
    FfnSparsityBandwidthReport& report) noexcept {
  if (dense_out.size() != sparse_out.size() || dense_out.empty()) {
    return false;
  }
  double dot = 0.0;
  double norm_d = 0.0;
  double norm_s = 0.0;
  double sum_abs_err = 0.0;
  float max_err = 0.0f;

  for (size_t i = 0U; i < dense_out.size(); ++i) {
    const float df = quant::sanitize_f32(dense_out[i]);
    const float sf = quant::sanitize_f32(sparse_out[i]);
    const double d = static_cast<double>(df);
    const double s = static_cast<double>(sf);
    dot += d * s;
    norm_d += d * d;
    norm_s += s * s;
    const float err = std::fabs(df - sf);
    sum_abs_err += static_cast<double>(err);
    if (err > max_err) {
      max_err = err;
    }
  }

  report.max_abs_error = max_err;
  report.mean_abs_error = static_cast<float>(sum_abs_err / static_cast<double>(dense_out.size()));
  if (norm_d == 0.0 && norm_s == 0.0) {
    report.cosine_similarity = 1.0;
  } else if (norm_d == 0.0 || norm_s == 0.0) {
    report.cosine_similarity = 0.0;
  } else {
    report.cosine_similarity = dot / (std::sqrt(norm_d) * std::sqrt(norm_s));
  }
  return true;
}

}  // namespace strata::glimmer::ffn_sparse

#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — RDNA3 (gfx1101 / RX 7800 XT)
// Split-K & Wave32 Occupancy Auto-Tuner (Header-Only, C++20)
//
// Target GPU: AMD Radeon RX 7800 XT (gfx1101)
//   - 60 Compute Units (30 WGPs, 2 CUs/WGP)
//   - 120 Dual-Issue SIMD32 units (2 SIMDs/CU, Wave32 native)
//   - Max 16 waves/SIMD (32 waves/CU), VGPR occupancy cliffs at 64 / 96 / 128
//   - 64 KiB LDS per WGP (32 KiB/CU nominal), 32 banks x 4 B
//   - 624 GB/s peak GDDR6 (256-bit), 64 MiB MALL (Infinity Cache)
//
// Warning-clean under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_config.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/gfx1101/rdna3_external_kernels_adapt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

namespace strata::glimmer::autotune {

// ============================================================================
// 1. Exact gfx1101 (RX 7800 XT) Hardware & Occupancy Model
// ============================================================================
struct Gfx1101HardwareModel {
  static constexpr uint32_t kNumCus = 60U;
  static constexpr uint32_t kNumWgps = 30U;
  static constexpr uint32_t kCusPerWgp = 2U;

  static constexpr uint32_t kWaveSize = 32U;
  static constexpr uint32_t kSimdsPerCu = 2U;
  static constexpr uint32_t kTotalSimds = kNumCus * kSimdsPerCu;       // 120
  static constexpr uint32_t kMaxWavesPerSimd = 16U;
  static constexpr uint32_t kMaxWavesPerCu = kSimdsPerCu * kMaxWavesPerSimd;  // 32
  static constexpr uint32_t kMaxWavesPerGpu = kNumCus * kMaxWavesPerCu;       // 1920

  // RDNA3 Dual-Issue SIMD32 VGPR occupancy cliff thresholds (per thread).
  static constexpr uint32_t kVgprCliffLow = 64U;
  static constexpr uint32_t kVgprCliffMid = 96U;
  static constexpr uint32_t kVgprCliffHigh = 128U;
  static constexpr uint32_t kVgprAllocGranule = 24U;
  static constexpr uint32_t kVgprBudgetPerSimd = 1536U;  // 48 KiB-equivalent Wave32 VGPR file

  // Wave32 resident-wave ceiling at each VGPR cliff band (per SIMD32).
  static constexpr uint32_t kWavesAt64Vgpr = 16U;   // <= 64 VGPRs/thread -> full 16 waves/SIMD
  static constexpr uint32_t kWavesAt96Vgpr = 12U;   // 65..96 VGPRs/thread -> 12 waves/SIMD
  static constexpr uint32_t kWavesAt128Vgpr = 8U;   // 97..128 VGPRs/thread -> 8 waves/SIMD
  static constexpr uint32_t kWavesAbove128Vgpr = 4U;  // > 128 VGPRs/thread -> 4 waves/SIMD

  // LDS per WGP (two CUs share 64 KiB LDS in WGP mode).
  static constexpr uint32_t kLdsBytesPerWgp = 64U * 1024U;             // 65,536 B
  static constexpr uint32_t kLdsBytesPerCu = kLdsBytesPerWgp / kCusPerWgp;  // 32,768 B
  static constexpr uint32_t kLdsAllocGranuleBytes = 512U;
  static constexpr uint32_t kLdsBanks = 32U;

  // Memory hierarchy
  static constexpr uint64_t kMallBytes = 64ULL * 1024ULL * 1024ULL;    // 64 MiB
  static constexpr uint64_t kMallCacheLineBytes = 256ULL;
  static constexpr double kGddr6PeakBandwidthGBs = 624.0;
  static constexpr double kGddr6EffectiveBandwidthGBs = 512.0;        // ~82% sustained
  static constexpr double kMallBandwidthGBs = 2100.0;
  static constexpr double kKernelLaunchOverheadUs = 3.5;
  static constexpr double kSplitkReduceLaunchUs = 2.0;

  [[nodiscard]] static constexpr uint32_t align_up(uint32_t value, uint32_t granule) noexcept {
    if (granule == 0U) return value;
    const uint32_t rem = value % granule;
    return (rem == 0U) ? value : (value + (granule - rem));
  }

  [[nodiscard]] static constexpr uint32_t max_waves_per_simd_by_vgpr(
      uint32_t vgprs_per_thread) noexcept {
    if (vgprs_per_thread == 0U) return kMaxWavesPerSimd;
    if (vgprs_per_thread <= kVgprCliffLow) return kWavesAt64Vgpr;
    if (vgprs_per_thread <= kVgprCliffMid) return kWavesAt96Vgpr;
    if (vgprs_per_thread <= kVgprCliffHigh) return kWavesAt128Vgpr;
    return kWavesAbove128Vgpr;
  }

  [[nodiscard]] static constexpr uint32_t max_waves_per_cu_by_vgpr(
      uint32_t vgprs_per_thread) noexcept {
    return kSimdsPerCu * max_waves_per_simd_by_vgpr(vgprs_per_thread);
  }

  [[nodiscard]] static constexpr bool is_above_vgpr_cliff(uint32_t vgprs_per_thread) noexcept {
    return vgprs_per_thread > kVgprCliffLow;
  }

  [[nodiscard]] static constexpr bool fits_lds_wgp(uint32_t lds_bytes_per_wg) noexcept {
    return lds_bytes_per_wg <= kLdsBytesPerWgp;
  }

  [[nodiscard]] static constexpr uint32_t max_wgs_per_wgp_by_lds(
      uint32_t lds_bytes_per_wg) noexcept {
    if (lds_bytes_per_wg == 0U) return kCusPerWgp * kMaxWavesPerCu;
    const uint32_t aligned = align_up(lds_bytes_per_wg, kLdsAllocGranuleBytes);
    if (aligned > kLdsBytesPerWgp) return 0U;
    return kLdsBytesPerWgp / aligned;
  }

  [[nodiscard]] static constexpr uint32_t max_wgs_per_cu_by_lds(
      uint32_t lds_bytes_per_wg) noexcept {
    if (lds_bytes_per_wg == 0U) return kMaxWavesPerCu;
    const uint32_t aligned = align_up(lds_bytes_per_wg, kLdsAllocGranuleBytes);
    if (aligned > kLdsBytesPerWgp) return 0U;
    const uint32_t per_wgp = kLdsBytesPerWgp / aligned;
    // In WGP mode, a single CU can hold up to per_wgp if the sibling CU is idle,
    // but sustained symmetric CU occupancy is per_wgp / 2 (at least 1 when it fits in WGP).
    const uint32_t sym = per_wgp / kCusPerWgp;
    return (sym > 0U) ? sym : 1U;
  }

  [[nodiscard]] static constexpr uint32_t max_wgs_per_cu(uint32_t warps_per_wg,
                                                         uint32_t vgprs_per_thread,
                                                         uint32_t lds_bytes_per_wg) noexcept {
    if (warps_per_wg == 0U) return 0U;
    const uint32_t max_waves_cu = max_waves_per_cu_by_vgpr(vgprs_per_thread);
    const uint32_t by_vgpr = max_waves_cu / warps_per_wg;
    const uint32_t by_lds = max_wgs_per_cu_by_lds(lds_bytes_per_wg);
    const uint32_t cap = std::min(by_vgpr, by_lds);
    return std::min(cap, kMaxWavesPerCu);
  }

  [[nodiscard]] static constexpr uint32_t max_resident_waves_per_cu(
      uint32_t warps_per_wg,
      uint32_t vgprs_per_thread,
      uint32_t lds_bytes_per_wg) noexcept {
    return max_wgs_per_cu(warps_per_wg, vgprs_per_thread, lds_bytes_per_wg) * warps_per_wg;
  }
};

// Verify alignment with repository-wide gfx1101 hardware constants.
static_assert(Gfx1101HardwareModel::kNumCus == strata::common::Gfx1101HardwareSpec::kNumCus);
static_assert(Gfx1101HardwareModel::kNumWgps == strata::common::Gfx1101HardwareSpec::kNumWgps);
static_assert(Gfx1101HardwareModel::kWaveSize == strata::common::Gfx1101HardwareSpec::kWaveSize);
static_assert(Gfx1101HardwareModel::kTotalSimds == 120U);
static_assert(Gfx1101HardwareModel::kMaxWavesPerSimd ==
              strata::common::Gfx1101HardwareSpec::kMaxWavesPerSimd);
static_assert(Gfx1101HardwareModel::kMallBytes == strata::common::Gfx1101HardwareSpec::kMallBytes);
static_assert(Gfx1101HardwareModel::kGddr6PeakBandwidthGBs ==
              strata::common::Gfx1101HardwareSpec::kGddr6PeakBandwidthGBs);
static_assert(Gfx1101HardwareModel::max_waves_per_simd_by_vgpr(64U) == 16U);
static_assert(Gfx1101HardwareModel::max_waves_per_simd_by_vgpr(65U) == 12U);
static_assert(Gfx1101HardwareModel::max_waves_per_simd_by_vgpr(96U) == 12U);
static_assert(Gfx1101HardwareModel::max_waves_per_simd_by_vgpr(97U) == 8U);
static_assert(Gfx1101HardwareModel::max_waves_per_simd_by_vgpr(128U) == 8U);
static_assert(Gfx1101HardwareModel::max_waves_per_simd_by_vgpr(129U) == 4U);

// ============================================================================
// 2. Quantization Block Geometry (aligned with GGML & Glimmer MCKP dispatch)
// ============================================================================
enum class QuantType : uint8_t {
  kF32 = 0,
  kF16 = 1,
  kBF16 = 2,
  kQ4_0 = 3,
  kQ8_0 = 4,
  kQ3_K = 5,
  kQ4_K = 6,
  kQ5_K = 7,
  kQ6_K = 8,
  kIQ3_XXS = 9,
  kIQ3_S = 10,
};

struct QuantLayout {
  uint32_t qk = 256U;
  uint32_t block_bytes = 144U;
  uint32_t lds_lut_bytes = 0U;
};

[[nodiscard]] constexpr QuantLayout quant_layout(QuantType qt) noexcept {
  switch (qt) {
    case QuantType::kF32:
      return {1U, 4U, 0U};
    case QuantType::kF16:
    case QuantType::kBF16:
      return {1U, 2U, 0U};
    case QuantType::kQ4_0:
      return {32U, 18U, 0U};
    case QuantType::kQ8_0:
      return {32U, 34U, 0U};
    case QuantType::kQ3_K:
      return {256U, 110U, 0U};
    case QuantType::kQ4_K:
      return {256U, 144U, 0U};
    case QuantType::kQ5_K:
      return {256U, 176U, 0U};
    case QuantType::kQ6_K:
      return {256U, 210U, 0U};
    case QuantType::kIQ3_XXS:
      return {256U, 98U, 1152U};
    case QuantType::kIQ3_S:
      return {256U, 110U, 2048U};
  }
  return {256U, 144U, 0U};
}

[[nodiscard]] constexpr uint64_t row_bytes(uint32_t k, QuantType qt) noexcept {
  const QuantLayout layout = quant_layout(qt);
  const uint64_t blocks = (static_cast<uint64_t>(k) + layout.qk - 1ULL) / layout.qk;
  return blocks * static_cast<uint64_t>(layout.block_bytes);
}

[[nodiscard]] constexpr uint64_t matrix_bytes(uint32_t n, uint32_t k, QuantType qt) noexcept {
  return static_cast<uint64_t>(n) * row_bytes(k, qt);
}

// ============================================================================
// 3. Canonical Meta Muse Glimmer 1.5 30B Matrix Shapes
// ============================================================================
enum class GlimmerShapeId : uint8_t {
  kQGate = 0,
  kKV = 1,
  kFfnGateUp = 2,
  kFfnDown = 3,
  kLmHead = 4,
};

struct GlimmerMatrixShape {
  GlimmerShapeId id = GlimmerShapeId::kQGate;
  std::string_view name;
  uint32_t n = 0U;
  uint32_t k = 0U;
  uint32_t count_per_layer = 0U;
  QuantType default_quant = QuantType::kQ4_K;
};

inline constexpr std::array<GlimmerMatrixShape, 5> kMuseGlimmer15Shapes = {{
    {GlimmerShapeId::kQGate, "Q/Gate", GlimmerConfig::kQDim, GlimmerConfig::kHiddenSize, 2U,
     QuantType::kQ4_K},
    {GlimmerShapeId::kKV, "K/V", GlimmerConfig::kKvDim, GlimmerConfig::kHiddenSize, 2U,
     QuantType::kQ8_0},
    {GlimmerShapeId::kFfnGateUp, "FFN Gate+Up", GlimmerConfig::kIntermediateSize,
     GlimmerConfig::kHiddenSize, 2U, QuantType::kQ4_K},
    {GlimmerShapeId::kFfnDown, "FFN Down", GlimmerConfig::kHiddenSize,
     GlimmerConfig::kIntermediateSize, 1U, QuantType::kQ4_K},
    {GlimmerShapeId::kLmHead, "LM Head", GlimmerConfig::kVocabSize, GlimmerConfig::kHiddenSize, 0U,
     QuantType::kQ6_K},
}};

static_assert(kMuseGlimmer15Shapes[0].n == 4096U && kMuseGlimmer15Shapes[0].k == 6656U);
static_assert(kMuseGlimmer15Shapes[1].n == 256U && kMuseGlimmer15Shapes[1].k == 6656U);
static_assert(kMuseGlimmer15Shapes[2].n == 19968U && kMuseGlimmer15Shapes[2].k == 6656U);
static_assert(kMuseGlimmer15Shapes[3].n == 6656U && kMuseGlimmer15Shapes[3].k == 19968U);
static_assert(kMuseGlimmer15Shapes[4].n == 202048U && kMuseGlimmer15Shapes[4].k == 6656U);

// ============================================================================
// 4. Launch Configuration & Split-K / Wave32 Auto-Tuner
// ============================================================================
struct GemvLaunchConfig {
  uint32_t grid_x = 1U;
  uint32_t grid_y = 1U;  // split_k
  uint32_t block_x = Gfx1101HardwareModel::kWaveSize;
  uint32_t warps_per_wg = 1U;
  uint32_t rows_per_wg = 1U;
  double active_cu_pct = 0.0;
  double est_waves_per_cu = 0.0;
  bool use_nt_loads = false;
  bool needs_splitk_reduce = false;

  // Derived diagnostic telemetry
  uint32_t total_wgs = 1U;
  uint32_t max_wgs_per_cu = 1U;
  uint32_t total_lds_bytes_per_wg = 0U;
  double est_bandwidth_gbs = 0.0;
  double est_kernel_us = 0.0;
  double est_reduce_us = 0.0;
  double est_total_us = 0.0;
  bool under_saturated_without_splitk = false;
};

namespace detail {

[[nodiscard]] constexpr uint32_t div_ceil_u32(uint32_t a, uint32_t b) noexcept {
  return (b == 0U) ? 0U : ((a + b - 1U) / b);
}

[[nodiscard]] inline double estimate_effective_bw_gbs(double active_cu_pct,
                                                      double est_waves_per_cu,
                                                      bool use_nt_loads,
                                                      uint64_t weight_bytes,
                                                      uint32_t m_batch) noexcept {
  // Latency-hiding factor from active CUs and resident waves per CU.
  const double cu_frac = std::clamp(active_cu_pct / 100.0, 0.02, 1.0);
  // On gfx1101, >= 4 waves/CU approaches good memory-level parallelism; >= 8 saturates GDDR6.
  const double wave_mlp = std::min(1.0, 0.35 + 0.65 * (est_waves_per_cu / 8.0));
  const double peak =
      (!use_nt_loads && weight_bytes <= (Gfx1101HardwareModel::kMallBytes / 2ULL))
          ? std::min(Gfx1101HardwareModel::kMallBandwidthGBs * 0.45,
                     Gfx1101HardwareModel::kGddr6PeakBandwidthGBs * 1.35)
          : Gfx1101HardwareModel::kGddr6EffectiveBandwidthGBs;

  // Slight NT-streaming bonus on large weight matrices (avoids MALL thrashing).
  const double nt_bonus = (use_nt_loads && weight_bytes > Gfx1101HardwareModel::kMallBytes)
                              ? 1.05
                              : 1.0;
  // M=16 reuses weights across 16 tokens in WMMA/batch registers, reducing per-row stall sensitivity.
  const double batch_factor = (m_batch >= 16U) ? 1.08 : 1.0;
  return std::max(1.0, peak * cu_frac * wave_mlp * nt_bonus * batch_factor);
}

[[nodiscard]] inline double evaluate_candidate(uint32_t n,
                                               uint32_t k,
                                               uint32_t m,
                                               QuantType qt,
                                               uint32_t vgprs_per_thread,
                                               uint32_t lds_bytes_per_wg,
                                               uint32_t warps_per_wg,
                                               uint32_t rows_per_wg,
                                               uint32_t split_k,
                                               GemvLaunchConfig& out) noexcept {
  const QuantLayout layout = quant_layout(qt);
  const uint32_t total_lds = lds_bytes_per_wg + layout.lds_lut_bytes;
  if (!Gfx1101HardwareModel::fits_lds_wgp(total_lds)) {
    return std::numeric_limits<double>::infinity();
  }

  const uint32_t max_wgs_cu =
      Gfx1101HardwareModel::max_wgs_per_cu(warps_per_wg, vgprs_per_thread, total_lds);
  if (max_wgs_cu == 0U) {
    return std::numeric_limits<double>::infinity();
  }

  const uint32_t grid_x = div_ceil_u32(n, rows_per_wg);
  const uint32_t grid_y = split_k;
  const uint32_t total_wgs = grid_x * grid_y;
  const uint32_t active_cus = std::min(total_wgs, Gfx1101HardwareModel::kNumCus);
  const double active_cu_pct =
      100.0 * static_cast<double>(active_cus) / static_cast<double>(Gfx1101HardwareModel::kNumCus);

  const uint32_t resident_wgs_per_cu =
      std::min(max_wgs_cu, div_ceil_u32(total_wgs, Gfx1101HardwareModel::kNumCus));
  const double est_waves_per_cu =
      static_cast<double>(resident_wgs_per_cu * warps_per_wg);

  const uint64_t w_bytes = matrix_bytes(n, k, qt);
  // Non-temporal streaming loads protect the 64 MiB MALL from thrashing on large weight matrices.
  const bool use_nt_loads = w_bytes >= (Gfx1101HardwareModel::kMallBytes / 2ULL);

  // Input activation reads scale with split_k (and batch M), partially cached in MALL.
  const uint64_t act_read_bytes =
      static_cast<uint64_t>(split_k) * static_cast<uint64_t>(m) * static_cast<uint64_t>(k) * 2ULL;
  const uint64_t partial_write_bytes =
      (split_k > 1U) ? (static_cast<uint64_t>(split_k) * static_cast<uint64_t>(n) *
                        static_cast<uint64_t>(m) * sizeof(float))
                     : 0ULL;
  const uint64_t out_bytes =
      static_cast<uint64_t>(n) * static_cast<uint64_t>(m) * sizeof(float);

  const double eff_bw_gbs =
      estimate_effective_bw_gbs(active_cu_pct, est_waves_per_cu, use_nt_loads, w_bytes, m);

  // Weight read is dominant; activations hit MALL heavily for M <= 16.
  const double effective_traffic_bytes =
      static_cast<double>(w_bytes) + 0.15 * static_cast<double>(act_read_bytes) +
      static_cast<double>(partial_write_bytes) + static_cast<double>(out_bytes);
  // GB/s == bytes / ns, so us = bytes / (GB/s * 1000).
  const double mem_us = effective_traffic_bytes / (eff_bw_gbs * 1000.0);

  // Compute estimate for M=16 WMMA or large batch; negligible for M=1 GEMV.
  const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(k) *
                       static_cast<double>(m);
  const double peak_tflops = (m >= 16U) ? 45.0 : 12.0;  // effective dequant/FMA/WMMA throughput
  const double compute_us =
      flops / (peak_tflops * 1e6 * std::clamp(active_cu_pct / 100.0, 0.05, 1.0));

  const double kernel_us =
      Gfx1101HardwareModel::kKernelLaunchOverheadUs + std::max(mem_us, compute_us);

  const bool needs_reduce = (split_k > 1U);
  double reduce_us = 0.0;
  if (needs_reduce) {
    const double reduce_bytes =
        static_cast<double>(split_k + 1U) * static_cast<double>(n) * static_cast<double>(m) *
        static_cast<double>(sizeof(float));
    const double reduce_bw = (reduce_bytes <= static_cast<double>(Gfx1101HardwareModel::kMallBytes))
                                 ? Gfx1101HardwareModel::kMallBandwidthGBs * 0.5
                                 : Gfx1101HardwareModel::kGddr6EffectiveBandwidthGBs;
    reduce_us =
        Gfx1101HardwareModel::kSplitkReduceLaunchUs + reduce_bytes / (reduce_bw * 1000.0);
  }

  // Slight tail-effect penalty if total_wgs causes poor wave quantization across 60 CUs.
  const uint32_t wave_slots = Gfx1101HardwareModel::kNumCus * max_wgs_cu;
  const double rem_ratio =
      (wave_slots > 0U && total_wgs > Gfx1101HardwareModel::kNumCus)
          ? (static_cast<double>(total_wgs % Gfx1101HardwareModel::kNumCus) /
             static_cast<double>(Gfx1101HardwareModel::kNumCus))
          : 0.0;
  const double tail_penalty_us = (rem_ratio > 0.0 && rem_ratio < 0.35) ? 0.35 : 0.0;

  // Strongly penalize under-saturation when split_k == 1 could have been increased.
  const double sat_penalty_us =
      (active_cu_pct < 100.0) ? ((100.0 - active_cu_pct) * 0.25) : 0.0;

  // Also avoid over-splitting tiny K slices (< 256 elements per split).
  const double slice_elems = static_cast<double>(k) / static_cast<double>(split_k);
  const double over_split_penalty_us = (slice_elems < 256.0) ? 10.0 : 0.0;

  out.grid_x = grid_x;
  out.grid_y = grid_y;
  out.block_x = warps_per_wg * Gfx1101HardwareModel::kWaveSize;
  out.warps_per_wg = warps_per_wg;
  out.rows_per_wg = rows_per_wg;
  out.active_cu_pct = active_cu_pct;
  out.est_waves_per_cu = est_waves_per_cu;
  out.use_nt_loads = use_nt_loads;
  out.needs_splitk_reduce = needs_reduce;
  out.total_wgs = total_wgs;
  out.max_wgs_per_cu = max_wgs_cu;
  out.total_lds_bytes_per_wg = total_lds;
  out.est_bandwidth_gbs = eff_bw_gbs;
  out.est_kernel_us = kernel_us;
  out.est_reduce_us = reduce_us;
  out.est_total_us = kernel_us + reduce_us;

  return out.est_total_us + tail_penalty_us + sat_penalty_us + over_split_penalty_us;
}

}  // namespace detail

// vLLM ROCm wvSplitK MALL guard (gfx1101 64 MiB MALL):
// Bypass skinny Split-K GEMV when 1 < m <= 5 and weight_bytes > 64 MiB
// (e.g. LM head V=202,048), where streaming weight reloads thrash MALL.
[[nodiscard]] constexpr bool mall_guard_permits_skinny_gemv(
    uint64_t weight_bytes, uint32_t m) noexcept {
  return strata::gfx1101::ext_kernels::plan_wv_splitk_gfx1101(
      /*m_out_rows=*/1U, m, weight_bytes).use_skinny_path;
}

// Select optimal Split-K and Wave32 launch configuration for gfx1101.
[[nodiscard]] inline GemvLaunchConfig select_optimal_gemv_launch(
    uint32_t n,
    uint32_t k,
    uint32_t m,
    QuantType quant_type,
    uint32_t vgprs_per_thread = 64U,
    uint32_t lds_bytes_per_wg = 0U) noexcept {
  GemvLaunchConfig best{};
  if (n == 0U || k == 0U || m == 0U) {
    return best;
  }

  const uint64_t w_bytes = matrix_bytes(n, k, quant_type);
  const bool allow_skinny_splitk = mall_guard_permits_skinny_gemv(w_bytes, m);

  // Baseline naive launch without Split-K uses 16-row tiles (WMMA-aligned tile size).
  constexpr uint32_t kNaiveRowsPerWg = 16U;
  const uint32_t naive_grid_x = detail::div_ceil_u32(n, kNaiveRowsPerWg);
  const bool under_sat_no_splitk = (naive_grid_x < Gfx1101HardwareModel::kNumCus);

  // Small-N projections (e.g. Glimmer K/V: N=256, K=6656) have only 16 WGs at rows_per_wg=16.
  // Use Split-K {8, 16} with 16-row tiles to saturate all 60 CUs cleanly without shrinking
  // the per-WG row tile.
  if (under_sat_no_splitk && allow_skinny_splitk) {
    constexpr std::array<uint32_t, 2> kSmallNWarps = {4U, 8U};
    constexpr std::array<uint32_t, 2> kSmallNSplitK = {8U, 16U};
    const uint32_t fixed_rows = (n >= 16U) ? 16U : n;

    double best_score = std::numeric_limits<double>::infinity();
    for (uint32_t warps : kSmallNWarps) {
      for (uint32_t sk : kSmallNSplitK) {
        GemvLaunchConfig cand{};
        const double score = detail::evaluate_candidate(
            n, k, m, quant_type, vgprs_per_thread, lds_bytes_per_wg, warps, fixed_rows, sk, cand);
        if (score < best_score) {
          best_score = score;
          best = cand;
        }
      }
    }
    if (best_score == std::numeric_limits<double>::infinity()) {
      // Fallback if caller requested unusually high LDS/VGPR.
      (void)detail::evaluate_candidate(n, k, m, quant_type, vgprs_per_thread, lds_bytes_per_wg,
                                       1U, fixed_rows, 8U, best);
    }
    best.under_saturated_without_splitk = true;
    return best;
  }

  // Standard / large-N projections: sweep Wave32 warps, row tiling, and Split-K.
  constexpr std::array<uint32_t, 4> kWarpCandidates = {1U, 2U, 4U, 8U};
  constexpr std::array<uint32_t, 4> kRowCandidates = {1U, 2U, 4U, 8U};
  constexpr std::array<uint32_t, 4> kSplitKCandidates = {1U, 2U, 4U, 8U};

  double best_score = std::numeric_limits<double>::infinity();
  for (uint32_t warps : kWarpCandidates) {
    for (uint32_t rows : kRowCandidates) {
      if (rows > n) continue;
      // Avoid launching > 64K WGs when smaller row tiling is unnecessary.
      if (detail::div_ceil_u32(n, rows) > 65536U && rows < 8U) continue;
      for (uint32_t sk : kSplitKCandidates) {
        if (!allow_skinny_splitk && sk > 1U) continue;
        // For saturated large-N GEMV, Split-K adds reduce overhead; only allow sk > 1
        // when grid_x alone is close to or below 2x CU count.
        if (sk > 1U && detail::div_ceil_u32(n, rows) >= Gfx1101HardwareModel::kNumCus * 2U) {
          continue;
        }
        GemvLaunchConfig cand{};
        const double score = detail::evaluate_candidate(
            n, k, m, quant_type, vgprs_per_thread, lds_bytes_per_wg, warps, rows, sk, cand);
        if (score < best_score) {
          best_score = score;
          best = cand;
        }
      }
    }
  }

  best.under_saturated_without_splitk = under_sat_no_splitk;
  return best;
}

// Baseline (no Split-K, fixed 16-row tile, 4 warps/WG = 128 threads) for before/after comparison.
[[nodiscard]] inline GemvLaunchConfig select_baseline_nosplitk_launch(
    uint32_t n,
    uint32_t k,
    uint32_t m,
    QuantType quant_type,
    uint32_t vgprs_per_thread = 64U,
    uint32_t lds_bytes_per_wg = 0U) noexcept {
  GemvLaunchConfig cfg{};
  const uint32_t rows = (n >= 16U) ? 16U : std::max(1U, n);
  (void)detail::evaluate_candidate(n, k, m, quant_type, vgprs_per_thread, lds_bytes_per_wg, 4U,
                                   rows, 1U, cfg);
  cfg.under_saturated_without_splitk = (cfg.grid_x < Gfx1101HardwareModel::kNumCus);
  return cfg;
}

// ============================================================================
// 5. Full-Layer & Full-Model Decode Schedule Evaluator
// ============================================================================
struct ShapeScheduleEntry {
  GlimmerShapeId id = GlimmerShapeId::kQGate;
  std::string_view name;
  uint32_t n = 0U;
  uint32_t k = 0U;
  uint32_t count_per_layer = 0U;
  QuantType quant = QuantType::kQ4_K;
  GemvLaunchConfig baseline{};
  GemvLaunchConfig tuned{};
};

struct FullLayerScheduleReport {
  std::array<ShapeScheduleEntry, 5> entries{};
  uint32_t m_batch = 1U;
  uint32_t num_layers = GlimmerConfig::kNumLayers;

  double avg_cu_util_before_pct = 0.0;
  double avg_cu_util_after_pct = 0.0;

  double est_layer_ms_before = 0.0;
  double est_layer_ms_after = 0.0;

  double est_decode_ms_per_tok_before = 0.0;
  double est_decode_ms_per_tok_after = 0.0;
  double speedup_x = 1.0;

  uint32_t kv_split_k_after = 1U;
  double kv_cu_pct_before = 0.0;
  double kv_cu_pct_after = 0.0;
};

[[nodiscard]] inline FullLayerScheduleReport evaluate_full_layer_schedule(
    uint32_t m_batch = 1U,
    uint32_t vgprs_per_thread = 64U,
    uint32_t lds_bytes_per_wg = 0U) noexcept {
  FullLayerScheduleReport report{};
  report.m_batch = m_batch;

  double layer_us_before = 0.0;
  double layer_us_after = 0.0;
  double weighted_cu_before = 0.0;
  double weighted_cu_after = 0.0;
  uint32_t total_layer_ops = 0U;

  for (size_t i = 0; i < kMuseGlimmer15Shapes.size(); ++i) {
    const GlimmerMatrixShape& s = kMuseGlimmer15Shapes[i];
    ShapeScheduleEntry e{};
    e.id = s.id;
    e.name = s.name;
    e.n = s.n;
    e.k = s.k;
    e.count_per_layer = s.count_per_layer;
    e.quant = s.default_quant;
    e.baseline =
        select_baseline_nosplitk_launch(s.n, s.k, m_batch, s.default_quant, vgprs_per_thread,
                                        lds_bytes_per_wg);
    e.tuned = select_optimal_gemv_launch(s.n, s.k, m_batch, s.default_quant, vgprs_per_thread,
                                         lds_bytes_per_wg);
    report.entries[i] = e;

    if (s.id == GlimmerShapeId::kKV) {
      report.kv_split_k_after = e.tuned.grid_y;
      report.kv_cu_pct_before = e.baseline.active_cu_pct;
      report.kv_cu_pct_after = e.tuned.active_cu_pct;
    }

    if (s.count_per_layer > 0U) {
      const double mult = static_cast<double>(s.count_per_layer);
      layer_us_before += mult * e.baseline.est_total_us;
      layer_us_after += mult * e.tuned.est_total_us;
      weighted_cu_before += mult * e.baseline.active_cu_pct;
      weighted_cu_after += mult * e.tuned.active_cu_pct;
      total_layer_ops += s.count_per_layer;
    }
  }

  // Output projection O [6656, 4096] uses Q/Gate-class size (one per layer).
  const GemvLaunchConfig o_base =
      select_baseline_nosplitk_launch(GlimmerConfig::kHiddenSize, GlimmerConfig::kQDim, m_batch,
                                      QuantType::kQ4_K, vgprs_per_thread, lds_bytes_per_wg);
  const GemvLaunchConfig o_tuned =
      select_optimal_gemv_launch(GlimmerConfig::kHiddenSize, GlimmerConfig::kQDim, m_batch,
                                 QuantType::kQ4_K, vgprs_per_thread, lds_bytes_per_wg);
  layer_us_before += o_base.est_total_us;
  layer_us_after += o_tuned.est_total_us;
  weighted_cu_before += o_base.active_cu_pct;
  weighted_cu_after += o_tuned.active_cu_pct;
  total_layer_ops += 1U;

  report.avg_cu_util_before_pct =
      (total_layer_ops > 0U) ? (weighted_cu_before / static_cast<double>(total_layer_ops)) : 0.0;
  report.avg_cu_util_after_pct =
      (total_layer_ops > 0U) ? (weighted_cu_after / static_cast<double>(total_layer_ops)) : 0.0;

  report.est_layer_ms_before = layer_us_before / 1000.0;
  report.est_layer_ms_after = layer_us_after / 1000.0;

  // Full 52-layer text decoder + LM Head (single token decode; divide by m_batch if batched verify).
  const ShapeScheduleEntry& lm_head = report.entries[4];
  const double total_us_before =
      static_cast<double>(report.num_layers) * layer_us_before + lm_head.baseline.est_total_us;
  const double total_us_after =
      static_cast<double>(report.num_layers) * layer_us_after + lm_head.tuned.est_total_us;

  report.est_decode_ms_per_tok_before = (total_us_before / 1000.0) / static_cast<double>(m_batch);
  report.est_decode_ms_per_tok_after = (total_us_after / 1000.0) / static_cast<double>(m_batch);
  report.speedup_x = (report.est_decode_ms_per_tok_after > 0.0)
                         ? (report.est_decode_ms_per_tok_before / report.est_decode_ms_per_tok_after)
                         : 1.0;

  return report;
}

}  // namespace strata::glimmer::autotune

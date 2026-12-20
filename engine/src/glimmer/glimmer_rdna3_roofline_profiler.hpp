#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 8: Exact RX 7800 XT (gfx1101)
// End-to-End Roofline Performance Profiler & Auto-Config Recommender
//
// Unifies Phase 1–8 optimizations into a single analytical roofline model:
//   - Weight quant: Magnitude-IQ3_XXS, IQ3_KT, IQ2_KT, MCKP-Q3_K_M
//   - KV quant:     Q8_0, K8V4, TURBO4_0, TURBO3_0 (13 Global NoPE layers;
//                   39 Local SWA layers fixed 2048-tok window in FP16)
//   - Layout:       Wave32 uint4 SoA repack (gfx1101 128-bit coalescing)
//   - Fusion:       364 -> 104 launches/tok (fused down-proj + residual + norm)
//   - Attention:    Split-K KV GEMV for long-context Global layers
//   - Sampler:      Zero-sync GPU-resident sampler (68 B vs 808 KB / 12.9 MB D2H)
//   - Sparsity:     FFN block sparsity ratio [0.0 .. 0.5]
//   - LM Head:      Tiled top-K shortlist with hit rate [0.0 .. 1.0]
//   - Speculation:  DFlash-2 M=16 WMMA tree verify (expected accept 1.0..6.5)
//   - Prefill:      Radix prefix cache hit ratio [0.0 .. 1.0]
//
// Warning-clean under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_memory_planner.hpp"
#include "glimmer_splitk_gemv_autotuner.hpp"
#include "glimmer_trellis_dequant.hpp"
#include "glimmer_turboquant_kv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>

namespace strata::glimmer::roofline {

// ============================================================================
// 1. Hardware Constants — AMD Radeon RX 7800 XT (gfx1101)
// ============================================================================
struct Rx7800XtSpec {
  static constexpr std::string_view kDeviceName = "AMD Radeon RX 7800 XT";
  static constexpr std::string_view kGfxArch = "gfx1101";
  static constexpr uint32_t kNumCus = autotune::Gfx1101HardwareModel::kNumCus;  // 60
  static constexpr double kPeakGddr6GBs = 624.0;
  static constexpr double kMallMiB = 64.0;
  static constexpr double kSwaMallSliceMiB = 40.0;
  static constexpr double kTotalVramMiB = 16384.0;
  static constexpr double kMaxUsableVramMiB = 15616.0;  // 16384 - 768 MiB reserve
  static constexpr double kPeakFp16WmmaTflops = 74.0;
  static constexpr double kKernelLaunchUs =
      autotune::Gfx1101HardwareModel::kKernelLaunchOverheadUs;  // 3.5 us
  static constexpr double kSplitkReduceUs =
      autotune::Gfx1101HardwareModel::kSplitkReduceLaunchUs;    // 2.0 us
  static constexpr double kPcie4x16GBs = 24.0;
  static constexpr double kHostSyncRoundTripUs = 120.0;
};

// ============================================================================
// 2. Quantization & Optimization Knob Enumerations
// ============================================================================
enum class WeightQuantKind : uint8_t {
  kMagnitudeIq3Xxs = 0,
  kIq3Kt = 1,
  kIq2Kt = 2,
  kMckpQ3KM = 3,
};

enum class KvQuantKind : uint8_t {
  kQ8_0 = 0,
  kK8V4 = 1,
  kTurbo4_0 = 2,
  kTurbo3_0 = 3,
};

enum class BottleneckKind : uint8_t {
  kMemoryBandwidthBound = 0,
  kLaunchOverheadBound = 1,
  kComputeBound = 2,
};

[[nodiscard]] constexpr std::string_view to_string(WeightQuantKind q) noexcept {
  switch (q) {
    case WeightQuantKind::kMagnitudeIq3Xxs: return "Magnitude-IQ3_XXS";
    case WeightQuantKind::kIq3Kt:           return "IQ3_KT";
    case WeightQuantKind::kIq2Kt:           return "IQ2_KT";
    case WeightQuantKind::kMckpQ3KM:        return "MCKP-Q3_K_M";
  }
  return "Unknown";
}

[[nodiscard]] constexpr std::string_view to_string(KvQuantKind kv) noexcept {
  switch (kv) {
    case KvQuantKind::kQ8_0:     return "Q8_0";
    case KvQuantKind::kK8V4:     return "K8V4";
    case KvQuantKind::kTurbo4_0: return "TURBO4_0";
    case KvQuantKind::kTurbo3_0: return "TURBO3_0";
  }
  return "Unknown";
}

[[nodiscard]] constexpr std::string_view to_string(BottleneckKind b) noexcept {
  switch (b) {
    case BottleneckKind::kMemoryBandwidthBound: return "MemoryBandwidthBound";
    case BottleneckKind::kLaunchOverheadBound:  return "LaunchOverheadBound";
    case BottleneckKind::kComputeBound:         return "ComputeBound";
  }
  return "Unknown";
}

// ============================================================================
// 3. Knob Set & Report Structures
// ============================================================================
struct RooflineKnobSet {
  WeightQuantKind weight_quant = WeightQuantKind::kMagnitudeIq3Xxs;
  KvQuantKind kv_quant = KvQuantKind::kQ8_0;
  bool repack_wave32 = true;
  bool fused_364_to_104 = true;
  bool splitk_kv = true;
  bool gpu_sampler = true;
  double ffn_block_sparsity_ratio = 0.0;      // [0.0 .. 0.5]
  bool lmhead_tiled_topk = true;
  double lmhead_shortlist_hit_rate = 0.85;    // [0.0 .. 1.0]
  double dflash2_tree_expected_accept = 5.0;  // 1.0 AR .. 3.5..6.5 tree spec
  double radix_prefix_hit_ratio = 0.0;        // [0.0 .. 1.0]
};

struct RooflineReport {
  RooflineKnobSet knobs{};
  uint32_t ctx_len = 0U;

  // Per-token GDDR6 bytes read (decode M=1)
  uint64_t weight_bytes_per_tok = 0ULL;
  uint64_t kv_bytes_per_tok = 0ULL;
  uint64_t lmhead_bytes_per_tok = 0ULL;
  uint64_t total_gddr6_bytes_per_tok = 0ULL;

  // Launch & timing breakdown (per M=1 AR token)
  uint32_t launches_per_tok = 0U;
  double launch_overhead_us = 0.0;
  double memory_time_us = 0.0;
  double compute_time_us = 0.0;
  double sampler_d2h_us = 0.0;
  double effective_gddr6_gbs = 0.0;

  // Throughput metrics
  double m1_ar_tok_s = 0.0;
  double m16_dflash2_tok_s = 0.0;

  // Time-to-first-token (ms) at standard context lengths
  double ttft_8k_ms = 0.0;
  double ttft_32k_ms = 0.0;
  double ttft_131k_ms = 0.0;

  // VRAM footprint (MiB)
  double weights_vram_mib = 0.0;
  double kv_vram_mib = 0.0;
  double dflash2_vram_mib = 0.0;
  double workspace_vram_mib = 0.0;
  double total_vram_mib = 0.0;
  bool fits_in_15616_mib = false;

  BottleneckKind bottleneck = BottleneckKind::kMemoryBandwidthBound;
};

// ============================================================================
// 4. Exact Per-Format Byte Helpers (grounded in repo Phase 1–7 headers)
// ============================================================================
namespace detail {

inline constexpr double kMiB = static_cast<double>(mem::kMiB);

// Per-layer parameter breakdown from GlimmerConfig / mem::ModelParams
inline constexpr uint64_t kAttnParamsPerLayer =
    mem::ModelParams::kAttnQ + mem::ModelParams::kAttnK +
    mem::ModelParams::kAttnV + mem::ModelParams::kAttnO +
    mem::ModelParams::kAttnGate;                                 // 85,196,800
inline constexpr uint64_t kFfnParamsPerLayer =
    3ULL * mem::ModelParams::kFfnEach;                           // 398,721,024
inline constexpr uint64_t kDecoderLayers = GlimmerConfig::kNumLayers;      // 52
inline constexpr uint64_t kSwaLayers = GlimmerConfig::kNumSwaLayers;       // 39
inline constexpr uint64_t kGlobalLayers = GlimmerConfig::kNumGlobalLayers; // 13
inline constexpr uint64_t kSwaWindow = GlimmerConfig::kSwaWindow;          // 2048
inline constexpr uint64_t kLmHeadParams = mem::ModelParams::kLmHead;       // 1,344,831,488
inline constexpr uint64_t kEmbedParams = mem::ModelParams::kEmbed;         // 1,344,831,488

// Bytes per 256-element super-block (for non-row-scale payload)
[[nodiscard]] constexpr double effective_bytes_per_param(WeightQuantKind q) noexcept {
  switch (q) {
    case WeightQuantKind::kMagnitudeIq3Xxs:
      return 98.0 / 256.0;
    case WeightQuantKind::kIq3Kt:
      return static_cast<double>(trellis::trellis_spec(trellis::TrellisFormat::kIq3Kt).block_bytes) /
             static_cast<double>(trellis::trellis_spec(trellis::TrellisFormat::kIq3Kt).qk);
    case WeightQuantKind::kIq2Kt:
      return static_cast<double>(trellis::trellis_spec(trellis::TrellisFormat::kIq2Kt).block_bytes) /
             static_cast<double>(trellis::trellis_spec(trellis::TrellisFormat::kIq2Kt).qk);
    case WeightQuantKind::kMckpQ3KM:
      return 110.0 / 256.0;
  }
  return 98.0 / 256.0;
}

// Total on-GPU decoder + embed + lm_head weight bytes (includes row/norm scales).
[[nodiscard]] constexpr double total_weight_footprint_bytes(WeightQuantKind q) noexcept {
  switch (q) {
    case WeightQuantKind::kMagnitudeIq3Xxs:
      return static_cast<double>(mem::get_quant_spec(mem::WeightQuant::kMagnitudeIq3Xxs).measured_file_bytes);
    case WeightQuantKind::kIq3Kt: {
      const double bpp = effective_bytes_per_param(q);
      const double body = static_cast<double>(kDecoderLayers * mem::ModelParams::kLayerMat +
                                              kEmbedParams + kLmHeadParams) * bpp;
      // Add modest 4B FP32 row scales (~0.02% overhead) + norm weights
      return body * 1.008;
    }
    case WeightQuantKind::kIq2Kt: {
      const double bpp = effective_bytes_per_param(q);
      const double body = static_cast<double>(kDecoderLayers * mem::ModelParams::kLayerMat +
                                              kEmbedParams + kLmHeadParams) * bpp;
      return body * 1.010;
    }
    case WeightQuantKind::kMckpQ3KM:
      return static_cast<double>(mem::get_quant_spec(mem::WeightQuant::kKldqQ3KM).measured_file_bytes);
  }
  return static_cast<double>(mem::get_quant_spec(mem::WeightQuant::kMagnitudeIq3Xxs).measured_file_bytes);
}

// Global KV bytes per token per layer (2 KV heads x 128 head_dim, K + V)
[[nodiscard]] constexpr double global_kv_bytes_per_tok_layer(KvQuantKind kv) noexcept {
  switch (kv) {
    case KvQuantKind::kQ8_0:
      // 512 elems / 32 * 34 B = 544 B/tok/L
      return static_cast<double>(mem::kv_bytes(1U, 1U, mem::KvFormat::kQ8_0));
    case KvQuantKind::kK8V4:
      // K=256/32*34 (272) + V=256/32*18 (144) = 416 B/tok/L
      return static_cast<double>(mem::kv_bytes(1U, 1U, mem::KvFormat::kK8V4));
    case KvQuantKind::kTurbo4_0:
      // 68 B/head * 2 heads * 2 (K+V) = 272 B/tok/L (4.25 bpw)
      return 68.0 * static_cast<double>(GlimmerConfig::kNumKvHeads) * 2.0;
    case KvQuantKind::kTurbo3_0:
      // 52 B/head * 2 heads * 2 (K+V) = 208 B/tok/L (3.25 bpw)
      return 52.0 * static_cast<double>(GlimmerConfig::kNumKvHeads) * 2.0;
  }
  return 544.0;
}

// Local SWA KV bytes per token per layer (FP16: 512 elems * 2 B = 1024 B/tok/L)
inline constexpr double kSwaKvBytesPerTokLayer = 1024.0;

[[nodiscard]] inline double clamp_unit(double v) noexcept {
  if (!std::isfinite(v)) return 0.0;
  return std::clamp(v, 0.0, 1.0);
}

[[nodiscard]] inline double clamp_sparsity(double v) noexcept {
  if (!std::isfinite(v)) return 0.0;
  return std::clamp(v, 0.0, 0.5);
}

// Compute TTFT in ms for a given prefill length under the knob set.
[[nodiscard]] inline double estimate_ttft_ms(const RooflineKnobSet& knobs,
                                             uint32_t prefill_len,
                                             double eff_gddr6_gbs,
                                             double total_weight_bytes_all_layers) noexcept {
  const double hit = clamp_unit(knobs.radix_prefix_hit_ratio);
  const double eff_tokens = static_cast<double>(prefill_len) * (1.0 - hit);
  if (eff_tokens <= 0.0) {
    // Pure prefix-cache hit: minimal last-token forward + launch overhead
    return 1.5;
  }

  // Prefill FLOPs per token: 2 * (52 * layer_mat + lm_head) + attention quadratic term
  const double lin_params =
      static_cast<double>(kDecoderLayers * mem::ModelParams::kLayerMat + kLmHeadParams);
  const double eff_lin_params =
      lin_params - static_cast<double>(kDecoderLayers * kFfnParamsPerLayer) *
                       clamp_sparsity(knobs.ffn_block_sparsity_ratio);
  const double lin_flops = 2.0 * eff_lin_params * eff_tokens;

  // Attention FLOPs (39 SWA capped at 2048, 13 Global triangular up to prefill_len)
  const double swa_ctx = std::min(static_cast<double>(prefill_len), static_cast<double>(kSwaWindow));
  const double attn_flops_per_tok =
      static_cast<double>(kSwaLayers) * 4.0 * static_cast<double>(GlimmerConfig::kQDim) * swa_ctx +
      static_cast<double>(kGlobalLayers) * 4.0 * static_cast<double>(GlimmerConfig::kQDim) *
          (0.5 * static_cast<double>(prefill_len));
  const double total_flops = lin_flops + attn_flops_per_tok * eff_tokens;

  // Effective compute throughput on gfx1101 WMMA FP16 prefill (~55% peak sustained,
  // +10% with wave32 repack coalescing).
  const double compute_eff = knobs.repack_wave32 ? 0.60 : 0.50;
  const double eff_flops_per_ms = Rx7800XtSpec::kPeakFp16WmmaTflops * 1e9 * compute_eff;
  const double compute_ms = total_flops / eff_flops_per_ms;

  // Weight read amortized per 512-token microbatch
  constexpr double kUbatch = 512.0;
  const double num_batches = std::ceil(eff_tokens / kUbatch);
  const double mem_bytes = num_batches * total_weight_bytes_all_layers;
  const double mem_ms = mem_bytes / (eff_gddr6_gbs * 1e6);

  // Launch overhead per microbatch
  const double launches_per_batch = knobs.fused_364_to_104 ? 110.0 : 372.0;
  const double launch_ms = num_batches * launches_per_batch * (Rx7800XtSpec::kKernelLaunchUs * 1e-3);

  return std::max(compute_ms, mem_ms) + launch_ms;
}

}  // namespace detail

// ============================================================================
// 5. Core Roofline Simulator
// ============================================================================
[[nodiscard]] inline RooflineReport simulate_rx7800xt_roofline(
    const RooflineKnobSet& raw_knobs,
    uint32_t ctx_len) noexcept {
  RooflineKnobSet knobs = raw_knobs;
  knobs.ffn_block_sparsity_ratio = detail::clamp_sparsity(knobs.ffn_block_sparsity_ratio);
  knobs.lmhead_shortlist_hit_rate = detail::clamp_unit(knobs.lmhead_shortlist_hit_rate);
  knobs.radix_prefix_hit_ratio = detail::clamp_unit(knobs.radix_prefix_hit_ratio);
  if (!std::isfinite(knobs.dflash2_tree_expected_accept) ||
      knobs.dflash2_tree_expected_accept < 1.0) {
    knobs.dflash2_tree_expected_accept = 1.0;
  }

  RooflineReport r{};
  r.knobs = knobs;
  r.ctx_len = ctx_len;

  // --- Bandwidth efficiency model (gfx1101 GDDR6 624 GB/s peak) ---
  // Un-repacked AoS block loads achieve ~78% sustained; Wave32 uint4 SoA repack
  // lifts effective bandwidth to ~90% sustained. Split-K helps KV utilization at
  // long context lengths.
  double bw_eff = knobs.repack_wave32 ? 0.90 : 0.78;
  if (knobs.splitk_kv && ctx_len >= 4096U) {
    bw_eff = std::min(0.93, bw_eff + 0.02);
  }
  r.effective_gddr6_gbs = Rx7800XtSpec::kPeakGddr6GBs * bw_eff;

  // --- Per-token GDDR6 weight bytes (52 layers) ---
  const double bpp = detail::effective_bytes_per_param(knobs.weight_quant);
  const double attn_bytes =
      static_cast<double>(detail::kDecoderLayers * detail::kAttnParamsPerLayer) * bpp;
  const double ffn_dense_bytes =
      static_cast<double>(detail::kDecoderLayers * detail::kFfnParamsPerLayer) * bpp;
  const double ffn_bytes = ffn_dense_bytes * (1.0 - knobs.ffn_block_sparsity_ratio);
  const double fusion_roundtrip_saved = knobs.fused_364_to_104 ? 0.0 : (52.0 * 26624.0);
  const double weight_bytes_read = attn_bytes + ffn_bytes + fusion_roundtrip_saved;
  r.weight_bytes_per_tok = static_cast<uint64_t>(std::llround(weight_bytes_read));

  // --- Per-token GDDR6 LM head bytes ---
  const double lmhead_full_bytes = static_cast<double>(detail::kLmHeadParams) * bpp;
  double lmhead_read_frac = 1.0;
  if (knobs.lmhead_tiled_topk) {
    // On shortlist hit, only ~8% of vocab rows are scored via tiled top-K
    constexpr double kShortlistMissFrac = 1.0;
    constexpr double kShortlistHitFrac = 0.08;
    const double h = knobs.lmhead_shortlist_hit_rate;
    lmhead_read_frac = (1.0 - h) * kShortlistMissFrac + h * kShortlistHitFrac;
  }
  const double lmhead_bytes_read = lmhead_full_bytes * lmhead_read_frac;
  r.lmhead_bytes_per_tok = static_cast<uint64_t>(std::llround(lmhead_bytes_read));

  // --- Per-token GDDR6 KV cache bytes ---
  const double swa_active_toks =
      std::min(static_cast<double>(ctx_len), static_cast<double>(detail::kSwaWindow));
  const double swa_kv_raw_bytes =
      static_cast<double>(detail::kSwaLayers) * swa_active_toks * detail::kSwaKvBytesPerTokLayer;
  // 40 MiB MALL slice caches ~50% of the 78 MiB max SWA ring
  const double swa_mall_hit = std::min(0.51, (Rx7800XtSpec::kSwaMallSliceMiB * detail::kMiB) /
                                                 std::max(1.0, swa_kv_raw_bytes));
  const double swa_gddr6_bytes = swa_kv_raw_bytes * (1.0 - swa_mall_hit);

  const double global_kv_b_per_tok_layer = detail::global_kv_bytes_per_tok_layer(knobs.kv_quant);
  const double global_kv_raw_bytes =
      static_cast<double>(detail::kGlobalLayers) * static_cast<double>(ctx_len) *
      global_kv_b_per_tok_layer;
  // Without split-K KV, long-context under-occupied CUs incur ~1.25x effective stall factor
  const double global_kv_eff_factor = (!knobs.splitk_kv && ctx_len >= 8192U) ? 1.25 : 1.0;
  const double kv_gddr6_bytes = swa_gddr6_bytes + global_kv_raw_bytes * global_kv_eff_factor;
  r.kv_bytes_per_tok = static_cast<uint64_t>(std::llround(kv_gddr6_bytes));

  r.total_gddr6_bytes_per_tok =
      r.weight_bytes_per_tok + r.kv_bytes_per_tok + r.lmhead_bytes_per_tok;

  // --- Launch count & overhead (launches * 3.5 us) ---
  uint32_t launches = knobs.fused_364_to_104 ? 104U : 364U;
  launches += knobs.gpu_sampler ? 4U : 8U;  // head/tail + sampler/verify
  if (knobs.lmhead_tiled_topk) {
    launches += 1U;
  }
  r.launches_per_tok = launches;
  double launch_us = static_cast<double>(launches) * Rx7800XtSpec::kKernelLaunchUs;
  if (knobs.splitk_kv && ctx_len >= 4096U) {
    launch_us += static_cast<double>(detail::kGlobalLayers) * Rx7800XtSpec::kSplitkReduceUs;
  }
  r.launch_overhead_us = launch_us;

  // --- Memory, compute, and sampler D2H times (M=1 AR decode) ---
  const double bw_bytes_per_us = r.effective_gddr6_gbs * 1e3;  // GB/s == 1000 B/us
  r.memory_time_us = static_cast<double>(r.total_gddr6_bytes_per_tok) / bw_bytes_per_us;

  const double m1_flops =
      2.0 * (static_cast<double>(detail::kDecoderLayers * detail::kAttnParamsPerLayer) +
             static_cast<double>(detail::kDecoderLayers * detail::kFfnParamsPerLayer) *
                 (1.0 - knobs.ffn_block_sparsity_ratio) +
             static_cast<double>(detail::kLmHeadParams) * lmhead_read_frac);
  // Decode M=1 uses SIMD/VALU vector path (~25% of FP16 WMMA peak)
  const double decode_flops_per_us = Rx7800XtSpec::kPeakFp16WmmaTflops * 1e6 * 0.25;
  r.compute_time_us = m1_flops / decode_flops_per_us;

  if (knobs.gpu_sampler) {
    // 68 B zero-sync D2H
    r.sampler_d2h_us = 0.5;
  } else {
    // 808,192 B raw FP32 logits D2H over PCIe 4.0 x16 + host sync round-trip
    constexpr double kM1LogitsBytes = static_cast<double>(GlimmerConfig::kVocabSize) * 4.0;
    r.sampler_d2h_us =
        (kM1LogitsBytes / (Rx7800XtSpec::kPcie4x16GBs * 1e3)) + Rx7800XtSpec::kHostSyncRoundTripUs;
  }

  // Total M=1 AR step time (roofline max + launch overhead + unhidden D2H)
  const double m1_step_us =
      std::max({r.memory_time_us, r.compute_time_us}) + r.launch_overhead_us + r.sampler_d2h_us;
  r.m1_ar_tok_s = (m1_step_us > 0.0) ? (1e6 / m1_step_us) : 0.0;

  // --- M=16 DFlash-2 Tree Speculative effective tok/s ---
  // Target reads weights once per M=16 WMMA verify batch; compute scales by 16x
  // but runs on native RDNA3 M=16x16x16 WMMA path (~60% peak).
  const double m16_flops = m1_flops * 16.0;
  const double wmma_flops_per_us = Rx7800XtSpec::kPeakFp16WmmaTflops * 1e6 * 0.60;
  const double m16_compute_us = m16_flops / wmma_flops_per_us;
  const double m16_d2h_us =
      knobs.gpu_sampler
          ? 0.8
          : ((static_cast<double>(GlimmerConfig::kVocabSize) * 4.0 * 16.0) /
                 (Rx7800XtSpec::kPcie4x16GBs * 1e3) +
             Rx7800XtSpec::kHostSyncRoundTripUs);
  // DFlash-2 5-layer Q4_0 drafter step (~1.48 GiB weights / eff BW + small launch overhead)
  const double dflash2_draft_us =
      (static_cast<double>(mem::kDFlash2Q4_0Bytes) / bw_bytes_per_us) + 80.0;
  // Slightly wider LM head pass on M=16 verify
  const double m16_mem_us =
      (static_cast<double>(r.weight_bytes_per_tok + r.kv_bytes_per_tok) +
       lmhead_full_bytes * std::min(1.0, lmhead_read_frac * 1.5)) /
      bw_bytes_per_us;
  const double m16_verify_us =
      std::max(m16_mem_us, m16_compute_us) + r.launch_overhead_us + m16_d2h_us;
  const double total_spec_step_us = m16_verify_us + dflash2_draft_us;
  r.m16_dflash2_tok_s =
      (total_spec_step_us > 0.0)
          ? (knobs.dflash2_tree_expected_accept * 1e6 / total_spec_step_us)
          : 0.0;

  // --- TTFT at 8K / 32K / 131K ---
  const double total_weights_all = detail::total_weight_footprint_bytes(knobs.weight_quant);
  r.ttft_8k_ms = detail::estimate_ttft_ms(knobs, 8192U, r.effective_gddr6_gbs, total_weights_all);
  r.ttft_32k_ms =
      detail::estimate_ttft_ms(knobs, 32768U, r.effective_gddr6_gbs, total_weights_all);
  r.ttft_131k_ms =
      detail::estimate_ttft_ms(knobs, 131072U, r.effective_gddr6_gbs, total_weights_all);

  // --- Total VRAM footprint (MiB) ---
  r.weights_vram_mib = total_weights_all / detail::kMiB;
  const double total_kv_bytes = swa_kv_raw_bytes + global_kv_raw_bytes;
  r.kv_vram_mib = total_kv_bytes / detail::kMiB;
  // Include DFlash-2 Q4_0 drafter when speculative accept > 1.0
  r.dflash2_vram_mib =
      (knobs.dflash2_tree_expected_accept > 1.0)
          ? (static_cast<double>(mem::kDFlash2Q4_0Bytes) / detail::kMiB)
          : 0.0;
  r.workspace_vram_mib = 512.0 + (static_cast<double>(mem::kRefusalControlVecBytes) / detail::kMiB);
  r.total_vram_mib =
      r.weights_vram_mib + r.kv_vram_mib + r.dflash2_vram_mib + r.workspace_vram_mib;
  r.fits_in_15616_mib = (r.total_vram_mib <= Rx7800XtSpec::kMaxUsableVramMiB);

  // --- Bottleneck classification (dominant M=1 step component) ---
  if (r.launch_overhead_us >= r.memory_time_us && r.launch_overhead_us >= r.compute_time_us) {
    r.bottleneck = BottleneckKind::kLaunchOverheadBound;
  } else if (r.compute_time_us >= r.memory_time_us) {
    r.bottleneck = BottleneckKind::kComputeBound;
  } else {
    r.bottleneck = BottleneckKind::kMemoryBandwidthBound;
  }

  return r;
}

// ============================================================================
// 6. Auto-Config Recommender (Max Throughput Under 15,616 MiB VRAM)
// ============================================================================
[[nodiscard]] inline RooflineKnobSet recommend_max_speed_knobs(
    uint32_t ctx_len,
    bool allow_lossy_ffn_sparse = false) noexcept {
  constexpr std::array<WeightQuantKind, 4> kWeights = {
      WeightQuantKind::kMagnitudeIq3Xxs,
      WeightQuantKind::kIq3Kt,
      WeightQuantKind::kIq2Kt,
      WeightQuantKind::kMckpQ3KM,
  };
  constexpr std::array<KvQuantKind, 4> kKvs = {
      KvQuantKind::kQ8_0,
      KvQuantKind::kK8V4,
      KvQuantKind::kTurbo4_0,
      KvQuantKind::kTurbo3_0,
  };
  constexpr std::array<bool, 2> kSplitKOpts = {false, true};

  RooflineKnobSet best{};
  best.weight_quant = WeightQuantKind::kIq2Kt;
  best.kv_quant = KvQuantKind::kTurbo3_0;
  best.repack_wave32 = true;
  best.fused_364_to_104 = true;
  best.splitk_kv = true;
  best.gpu_sampler = true;
  best.ffn_block_sparsity_ratio = allow_lossy_ffn_sparse ? 0.5 : 0.0;
  best.lmhead_tiled_topk = true;
  best.lmhead_shortlist_hit_rate = 0.85;
  best.dflash2_tree_expected_accept = 5.0;
  best.radix_prefix_hit_ratio = 0.0;

  double best_spec_tok_s = -1.0;
  double best_ar_tok_s = -1.0;
  double best_vram_mib = std::numeric_limits<double>::max();
  bool found_feasible = false;

  for (const auto wq : kWeights) {
    for (const auto kv : kKvs) {
      for (const bool sk : kSplitKOpts) {
        RooflineKnobSet cand = best;
        cand.weight_quant = wq;
        cand.kv_quant = kv;
        cand.splitk_kv = sk;

        const RooflineReport rep = simulate_rx7800xt_roofline(cand, ctx_len);
        if (!rep.fits_in_15616_mib) {
          continue;
        }
        const bool better =
            (!found_feasible) ||
            (rep.m16_dflash2_tok_s > best_spec_tok_s + 1e-6) ||
            (std::fabs(rep.m16_dflash2_tok_s - best_spec_tok_s) <= 1e-6 &&
             rep.m1_ar_tok_s > best_ar_tok_s + 1e-6) ||
            (std::fabs(rep.m16_dflash2_tok_s - best_spec_tok_s) <= 1e-6 &&
             std::fabs(rep.m1_ar_tok_s - best_ar_tok_s) <= 1e-6 &&
             rep.total_vram_mib < best_vram_mib);
        if (better) {
          found_feasible = true;
          best = cand;
          best_spec_tok_s = rep.m16_dflash2_tok_s;
          best_ar_tok_s = rep.m1_ar_tok_s;
          best_vram_mib = rep.total_vram_mib;
        }
      }
    }
  }

  return best;
}

// ============================================================================
// 7. Human-Readable CLI Report Formatter (--roofline)
// ============================================================================
[[nodiscard]] inline std::string format_roofline_report(const RooflineReport& r) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2);
  oss << "=== Muse Glimmer 1.5 30B — RX 7800 XT (gfx1101) Roofline Report ===\n";
  oss << "Device: " << Rx7800XtSpec::kDeviceName << " (" << Rx7800XtSpec::kGfxArch
      << ", " << Rx7800XtSpec::kNumCus << " CUs, 624 GB/s GDDR6, 64 MiB MALL)\n";
  oss << "Context: " << r.ctx_len << " tokens\n";
  oss << "Config: weight=" << to_string(r.knobs.weight_quant)
      << " | kv=" << to_string(r.knobs.kv_quant)
      << " | repack_wave32=" << (r.knobs.repack_wave32 ? "on" : "off")
      << " | fused_104=" << (r.knobs.fused_364_to_104 ? "on" : "off")
      << " | splitk_kv=" << (r.knobs.splitk_kv ? "on" : "off")
      << " | gpu_sampler=" << (r.knobs.gpu_sampler ? "on" : "off") << "\n";
  oss << "        ffn_sparsity=" << (r.knobs.ffn_block_sparsity_ratio * 100.0) << "%"
      << " | lmhead_topk=" << (r.knobs.lmhead_tiled_topk ? "on" : "off")
      << " (hit=" << (r.knobs.lmhead_shortlist_hit_rate * 100.0) << "%)"
      << " | dflash2_accept=" << r.knobs.dflash2_tree_expected_accept
      << " | radix_hit=" << (r.knobs.radix_prefix_hit_ratio * 100.0) << "%\n";
  oss << "-------------------------------------------------------------------\n";
  oss << "Per-Token GDDR6 Reads:\n";
  oss << "  Weights : " << (static_cast<double>(r.weight_bytes_per_tok) / detail::kMiB) << " MiB ("
      << r.weight_bytes_per_tok << " B)\n";
  oss << "  KV Cache: " << (static_cast<double>(r.kv_bytes_per_tok) / detail::kMiB) << " MiB ("
      << r.kv_bytes_per_tok << " B)\n";
  oss << "  LM Head : " << (static_cast<double>(r.lmhead_bytes_per_tok) / detail::kMiB) << " MiB ("
      << r.lmhead_bytes_per_tok << " B)\n";
  oss << "  Total   : " << (static_cast<double>(r.total_gddr6_bytes_per_tok) / detail::kMiB)
      << " MiB/tok @ " << r.effective_gddr6_gbs << " GB/s eff.\n";
  oss << "Timing Breakdown (M=1):\n";
  oss << "  Memory  : " << (r.memory_time_us * 1e-3) << " ms\n";
  oss << "  Compute : " << (r.compute_time_us * 1e-3) << " ms\n";
  oss << "  Launch  : " << (r.launch_overhead_us * 1e-3) << " ms (" << r.launches_per_tok
      << " launches x " << Rx7800XtSpec::kKernelLaunchUs << " us)\n";
  oss << "  D2H/Sync: " << (r.sampler_d2h_us * 1e-3) << " ms\n";
  oss << "  Bound   : " << to_string(r.bottleneck) << "\n";
  oss << "Throughput:\n";
  oss << "  M=1 AR            : " << r.m1_ar_tok_s << " tok/s\n";
  oss << "  M=16 DFlash-2 Tree: " << r.m16_dflash2_tok_s << " tok/s\n";
  oss << "TTFT (ms):\n";
  oss << "  8K=" << r.ttft_8k_ms << " ms | 32K=" << r.ttft_32k_ms
      << " ms | 131K=" << r.ttft_131k_ms << " ms\n";
  oss << "VRAM Footprint (ceiling " << Rx7800XtSpec::kMaxUsableVramMiB << " MiB):\n";
  oss << "  Weights=" << r.weights_vram_mib << " MiB | KV=" << r.kv_vram_mib
      << " MiB | DFlash-2=" << r.dflash2_vram_mib << " MiB | Work=" << r.workspace_vram_mib
      << " MiB\n";
  oss << "  Total=" << r.total_vram_mib << " MiB ["
      << (r.fits_in_15616_mib ? "FITS" : "OVER_BUDGET") << "]\n";
  return oss.str();
}

}  // namespace strata::glimmer::roofline

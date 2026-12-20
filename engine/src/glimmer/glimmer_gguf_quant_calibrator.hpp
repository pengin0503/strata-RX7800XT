#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Layer-Wise Sensitivity & 0-1 MCKP Bit-Allocation
// Calibrator (Phase 9)
//
// Targets RX 7800 XT 16 GiB VRAM budgets (52 layers: 39 SWA + 13 Global NoPE,
// H = 6656, I = 19968, Q_dim = 4096, KV_dim = 256, attn_gate [4096, 6656]).
//
// Provides:
//   1. QuantChoice catalog (IQ2_KT, IQ3_XXS, IQ3_KT, Q3_K_M, Q4_K, Q6_K) with
//      exact Glimmer per-layer byte costs (attn_bytes + ffn_bytes) and
//      calibrated KL-divergence / perplexity-delta distortion proxies.
//   2. build_glimmer_default_sensitivity_profile() weighting Layer 0, Layer 51,
//      Global NoPE layers (l % 4 == 3), and Attention Gate tensors above middle
//      SWA FFN layers.
//   3. solve_mckp_bit_allocation(profile, weight_budget_bytes) solving a
//      constrained 0-1 Multiple-Choice Knapsack across all 52 layers (104
//      tensor groups: 52 Attention + 52 FFN) via convex marginal-gain-per-byte
//      allocation + discrete packing pass, strictly guaranteeing
//      total_weight_bytes <= weight_budget_bytes.
//   4. format_mckp_allocation_report() for --mckp-calibrate CLI output.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_memory_planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::glimmer::quant_cal {

inline constexpr uint32_t kNumLayers = GlimmerConfig::kNumLayers;  // 52
inline constexpr uint32_t kBlockElems = 256U;
inline constexpr uint64_t kMiB = strata::glimmer::mem::kMiB;
inline constexpr uint64_t kGiB = strata::glimmer::mem::kGiB;

// RX 7800 XT 16 GiB canonical weight budget presets (excluding KV/runtime overhead)
inline constexpr uint64_t kRx7800XtTotalVramBytes = 16ULL * kGiB;
inline constexpr uint64_t kRx7800XtBudget11_5GiB = (23ULL * kGiB) / 2ULL;  // 11.5 GiB
inline constexpr uint64_t kRx7800XtBudget12_5GiB = (25ULL * kGiB) / 2ULL;  // 12.5 GiB
inline constexpr uint64_t kRx7800XtBudget13_5GiB = (27ULL * kGiB) / 2ULL;  // 13.5 GiB
inline constexpr uint64_t kRx7800XtBudget14_0GiB = 14ULL * kGiB;           // 14.0 GiB

// Exact per-layer parameter counts derived from GlimmerConfig / ModelParams
struct LayerParamCounts {
  static constexpr uint64_t kAttnQ = strata::glimmer::mem::ModelParams::kAttnQ;        // 27,262,976
  static constexpr uint64_t kAttnK = strata::glimmer::mem::ModelParams::kAttnK;        //  1,703,936
  static constexpr uint64_t kAttnV = strata::glimmer::mem::ModelParams::kAttnV;        //  1,703,936
  static constexpr uint64_t kAttnO = strata::glimmer::mem::ModelParams::kAttnO;        // 27,262,976
  static constexpr uint64_t kAttnGate = strata::glimmer::mem::ModelParams::kAttnGate;  // 27,262,976
  static constexpr uint64_t kAttnTotal =
      kAttnQ + kAttnK + kAttnV + kAttnO + kAttnGate;                                   // 85,196,800

  static constexpr uint64_t kFfnEach = strata::glimmer::mem::ModelParams::kFfnEach;    // 132,907,008
  static constexpr uint64_t kFfnTotal = 3ULL * kFfnEach;                               // 398,721,024

  static constexpr uint64_t kLayerMatTotal = kAttnTotal + kFfnTotal;                   // 483,917,824
  static constexpr uint64_t kLayerNormElems = strata::glimmer::mem::ModelParams::kLayerNorm;
  static constexpr uint64_t kLayerNormBytesFp32 = kLayerNormElems * 4ULL;              // 106,496 B
};

static_assert(LayerParamCounts::kAttnTotal % kBlockElems == 0ULL);
static_assert(LayerParamCounts::kFfnTotal % kBlockElems == 0ULL);
static_assert(LayerParamCounts::kLayerMatTotal ==
              strata::glimmer::mem::ModelParams::kLayerMat);

// Quantization choices ordered strictly by increasing bits-per-weight (bpw).
enum class QuantChoice : uint8_t {
  kIq2Kt = 0,   // ~2.03 bpw (65 B / 256 elems)
  kIq3Xxs = 1,  // ~3.06 bpw (98 B / 256 elems)
  kIq3Kt = 2,   // ~3.13 bpw (100 B / 256 elems)
  kQ3KM = 3,    // ~3.44 bpw (110 B / 256 elems)
  kQ4K = 4,     // ~4.50 bpw (144 B / 256 elems)
  kQ6K = 5,     // ~6.56 bpw (210 B / 256 elems)
  kCount = 6,
};

inline constexpr std::size_t kNumQuantChoices =
    static_cast<std::size_t>(QuantChoice::kCount);

struct QuantChoiceSpec {
  QuantChoice choice;
  std::string_view name;
  uint32_t block_elems;     // 256
  uint32_t block_bytes;     // exact block byte size
  double nominal_bpw;       // (block_bytes * 8) / block_elems
  double base_kl_div;       // calibrated per-unit-sensitivity KL-divergence proxy
  double base_ppl_delta;    // calibrated per-unit-sensitivity delta-PPL proxy
};

// Strictly ordered by increasing bpw with strictly decreasing convex slopes
// (delta_kl / delta_bpw) so every option lies on the lower convex hull.
inline constexpr std::array<QuantChoiceSpec, kNumQuantChoices> kQuantCatalog = {{
    {QuantChoice::kIq2Kt,  "IQ2_KT",  256U,  65U, 2.03125, 0.1450, 1.8500},
    {QuantChoice::kIq3Xxs, "IQ3_XXS", 256U,  98U, 3.06250, 0.0320, 0.2900},
    {QuantChoice::kIq3Kt,  "IQ3_KT",  256U, 100U, 3.12500, 0.0285, 0.2500},
    {QuantChoice::kQ3KM,   "Q3_K_M",  256U, 110U, 3.43750, 0.0195, 0.1650},
    {QuantChoice::kQ4K,    "Q4_K",    256U, 144U, 4.50000, 0.0068, 0.0550},
    {QuantChoice::kQ6K,    "Q6_K",    256U, 210U, 6.56250, 0.0012, 0.0090},
}};

[[nodiscard]] constexpr const QuantChoiceSpec& get_quant_choice_spec(
    QuantChoice q) noexcept {
  const std::size_t idx = static_cast<std::size_t>(q);
  if (idx >= kNumQuantChoices) {
    return kQuantCatalog[0];
  }
  return kQuantCatalog[idx];
}

[[nodiscard]] constexpr std::string_view quant_choice_name(QuantChoice q) noexcept {
  return get_quant_choice_spec(q).name;
}

[[nodiscard]] constexpr uint64_t quant_bytes_for_params(uint64_t num_params,
                                                        QuantChoice q) noexcept {
  const auto& spec = get_quant_choice_spec(q);
  return (num_params / uint64_t{spec.block_elems}) * uint64_t{spec.block_bytes};
}

[[nodiscard]] constexpr uint64_t layer_attn_bytes(QuantChoice q) noexcept {
  return quant_bytes_for_params(LayerParamCounts::kAttnTotal, q);
}

[[nodiscard]] constexpr uint64_t layer_ffn_bytes(QuantChoice q) noexcept {
  return quant_bytes_for_params(LayerParamCounts::kFfnTotal, q);
}

[[nodiscard]] constexpr uint64_t layer_total_bytes(QuantChoice q) noexcept {
  return layer_attn_bytes(q) + layer_ffn_bytes(q);
}

// ============================================================================
// Layer-Wise Sensitivity Profile
// ============================================================================

struct LayerSensitivity {
  uint32_t layer_idx = 0;
  bool is_global = false;

  // Individual tensor sensitivity weights (unitless relative multipliers).
  double attn_q_weight = 1.0;
  double attn_k_weight = 1.0;
  double attn_v_weight = 1.0;
  double attn_o_weight = 1.0;
  double attn_gate_weight = 1.0;

  double ffn_gate_weight = 1.0;
  double ffn_up_weight = 1.0;
  double ffn_down_weight = 1.0;

  // Aggregated parameter-weighted group sensitivities (scaled to share of layer).
  double attn_sensitivity = 1.0;
  double ffn_sensitivity = 1.0;
  double total_sensitivity = 1.0;
};

struct SensitivityProfile {
  std::string profile_name = "glimmer-1.5-30b-default";
  std::array<LayerSensitivity, kNumLayers> layers{};
  double total_attn_sensitivity = 0.0;
  double total_ffn_sensitivity = 0.0;
  double total_sensitivity = 0.0;

  void recompute_totals() noexcept {
    total_attn_sensitivity = 0.0;
    total_ffn_sensitivity = 0.0;
    total_sensitivity = 0.0;
    for (uint32_t l = 0; l < kNumLayers; ++l) {
      auto& ls = layers[l];
      const double attn_param_sum =
          (static_cast<double>(LayerParamCounts::kAttnQ) * ls.attn_q_weight) +
          (static_cast<double>(LayerParamCounts::kAttnK) * ls.attn_k_weight) +
          (static_cast<double>(LayerParamCounts::kAttnV) * ls.attn_v_weight) +
          (static_cast<double>(LayerParamCounts::kAttnO) * ls.attn_o_weight) +
          (static_cast<double>(LayerParamCounts::kAttnGate) * ls.attn_gate_weight);
      const double attn_mean =
          attn_param_sum / static_cast<double>(LayerParamCounts::kAttnTotal);

      const double ffn_param_sum =
          (static_cast<double>(LayerParamCounts::kFfnEach) * ls.ffn_gate_weight) +
          (static_cast<double>(LayerParamCounts::kFfnEach) * ls.ffn_up_weight) +
          (static_cast<double>(LayerParamCounts::kFfnEach) * ls.ffn_down_weight);
      const double ffn_mean =
          ffn_param_sum / static_cast<double>(LayerParamCounts::kFfnTotal);

      // Weight each group by its share of layer parameters so distortion adds
      // consistently to the homogeneous layer baseline.
      const double attn_share =
          static_cast<double>(LayerParamCounts::kAttnTotal) /
          static_cast<double>(LayerParamCounts::kLayerMatTotal);
      const double ffn_share =
          static_cast<double>(LayerParamCounts::kFfnTotal) /
          static_cast<double>(LayerParamCounts::kLayerMatTotal);

      ls.attn_sensitivity = attn_mean * attn_share;
      ls.ffn_sensitivity = ffn_mean * ffn_share;
      ls.total_sensitivity = ls.attn_sensitivity + ls.ffn_sensitivity;

      total_attn_sensitivity += ls.attn_sensitivity;
      total_ffn_sensitivity += ls.ffn_sensitivity;
      total_sensitivity += ls.total_sensitivity;
    }
  }
};

// Builds the default calibrated sensitivity profile for Meta Muse Glimmer 1.5 30B:
//   - Layer 0 (input boundary) and Layer 51 (final projection boundary) receive
//     the highest structural sensitivity boost.
//   - Global NoPE layers (l % 4 == 3, 13 total) are weighted substantially above
//     SWA layers because they carry long-range 1M-context routing.
//   - self_attn.gate_proj is weighted higher than standard Q/O/FFN tensors
//     because multiplicative gating amplifies quantization noise nonlinearly.
//   - Middle SWA FFN layers receive the lowest relative weights.
[[nodiscard]] inline SensitivityProfile build_glimmer_default_sensitivity_profile() {
  SensitivityProfile profile{};
  profile.profile_name = "glimmer-1.5-30b-default";

  for (uint32_t l = 0; l < kNumLayers; ++l) {
    LayerSensitivity ls{};
    ls.layer_idx = l;
    ls.is_global = GlimmerConfig::is_global_layer(l);

    // Smooth U-shaped depth multiplier (middle layers lower, ends higher).
    const double t =
        (static_cast<double>(l) / static_cast<double>(kNumLayers - 1U)) * 2.0 - 1.0;
    double depth_mult = 0.72 + (0.48 * t * t);  // 0.72 at middle, 1.20 near ends

    if (l == 0U) {
      depth_mult = 2.45;  // Embedding-entry boundary layer
    } else if (l == (kNumLayers - 1U)) {
      depth_mult = 2.60;  // Final LM-head boundary layer (also Global NoPE)
    } else if (l == 1U || l == (kNumLayers - 2U)) {
      depth_mult *= 1.30;
    }

    // Global NoPE layers carry un-windowed full-context routing.
    const double global_mult = ls.is_global ? 1.65 : 1.00;

    // Attention tensors (especially Attention Gate and K/V projections).
    const double attn_base = depth_mult * global_mult;
    ls.attn_q_weight = attn_base * 1.25;
    ls.attn_k_weight = attn_base * 1.45;
    ls.attn_v_weight = attn_base * 1.45;
    ls.attn_o_weight = attn_base * 1.20;
    ls.attn_gate_weight = attn_base * 1.85;  // Gated attention amplification

    // FFN tensors: down_proj slightly more sensitive than gate/up;
    // middle SWA FFN layers remain the cheapest place to trim bits.
    const double ffn_base = depth_mult * (ls.is_global ? 1.25 : 0.85);
    ls.ffn_gate_weight = ffn_base * 0.92;
    ls.ffn_up_weight = ffn_base * 0.88;
    ls.ffn_down_weight = ffn_base * 1.06;

    profile.layers[l] = ls;
  }

  profile.recompute_totals();
  return profile;
}

// ============================================================================
// Distortion Proxy & Uniform Baseline Evaluation
// ============================================================================

[[nodiscard]] constexpr double group_kl_distortion(double sensitivity,
                                                   QuantChoice q) noexcept {
  return sensitivity * get_quant_choice_spec(q).base_kl_div;
}

[[nodiscard]] constexpr double group_ppl_delta(double sensitivity,
                                               QuantChoice q) noexcept {
  return sensitivity * get_quant_choice_spec(q).base_ppl_delta;
}

[[nodiscard]] inline double evaluate_uniform_kl(const SensitivityProfile& profile,
                                                QuantChoice q) noexcept {
  return profile.total_sensitivity * get_quant_choice_spec(q).base_kl_div;
}

[[nodiscard]] inline double evaluate_uniform_ppl_delta(
    const SensitivityProfile& profile,
    QuantChoice q) noexcept {
  return profile.total_sensitivity * get_quant_choice_spec(q).base_ppl_delta;
}

// Computes the linearly interpolated KL distortion of a uniform bit-rate whose
// exact total weight bytes match `target_bytes`. Used to compare MCKP strictly
// against uniform quantization at the exact same byte budget.
[[nodiscard]] inline double evaluate_interpolated_uniform_kl(
    const SensitivityProfile& profile,
    uint64_t target_bytes) noexcept {
  const uint64_t min_bytes = uint64_t{kNumLayers} * layer_total_bytes(kQuantCatalog.front().choice);
  const uint64_t max_bytes = uint64_t{kNumLayers} * layer_total_bytes(kQuantCatalog.back().choice);
  if (target_bytes <= min_bytes) {
    return evaluate_uniform_kl(profile, kQuantCatalog.front().choice);
  }
  if (target_bytes >= max_bytes) {
    return evaluate_uniform_kl(profile, kQuantCatalog.back().choice);
  }

  for (std::size_t i = 0; i + 1U < kNumQuantChoices; ++i) {
    const uint64_t b0 = uint64_t{kNumLayers} * layer_total_bytes(kQuantCatalog[i].choice);
    const uint64_t b1 = uint64_t{kNumLayers} * layer_total_bytes(kQuantCatalog[i + 1U].choice);
    if (target_bytes >= b0 && target_bytes <= b1) {
      const double alpha =
          static_cast<double>(target_bytes - b0) / static_cast<double>(b1 - b0);
      const double kl0 = evaluate_uniform_kl(profile, kQuantCatalog[i].choice);
      const double kl1 = evaluate_uniform_kl(profile, kQuantCatalog[i + 1U].choice);
      return kl0 + alpha * (kl1 - kl0);
    }
  }
  return evaluate_uniform_kl(profile, kQuantCatalog.back().choice);
}

// ============================================================================
// 0-1 Multiple-Choice Knapsack (MCKP) Allocation Result & Solver
// ============================================================================

struct LayerQuantAssignment {
  uint32_t layer_idx = 0;
  bool is_global = false;
  QuantChoice attn_quant = QuantChoice::kIq2Kt;
  QuantChoice ffn_quant = QuantChoice::kIq2Kt;
  uint64_t attn_bytes = 0;
  uint64_t ffn_bytes = 0;
  uint64_t total_bytes = 0;
  double kl_distortion = 0.0;
  double ppl_delta = 0.0;
};

struct McKpAllocationResult {
  bool feasible = false;
  std::string error_message;

  uint64_t weight_budget_bytes = 0;
  uint64_t total_weight_bytes = 0;
  uint64_t headroom_bytes = 0;
  double effective_bpw = 0.0;

  double total_kl_distortion = 0.0;
  double total_ppl_delta = 0.0;

  // Baseline comparison: uniform quantization at the same byte budget.
  QuantChoice uniform_floor_choice = QuantChoice::kIq2Kt;
  uint64_t uniform_floor_bytes = 0;
  double uniform_floor_kl = 0.0;
  double uniform_interp_kl = 0.0;
  double kl_reduction_vs_uniform_pct = 0.0;

  // Per-group choice histogram [kNumQuantChoices]
  std::array<uint32_t, kNumQuantChoices> attn_histogram{};
  std::array<uint32_t, kNumQuantChoices> ffn_histogram{};

  std::array<LayerQuantAssignment, kNumLayers> layers{};
};

namespace detail {

enum class GroupKind : uint8_t {
  kAttn = 0,
  kFfn = 1,
};

struct KnapsackGroup {
  uint32_t layer_idx = 0;
  GroupKind kind = GroupKind::kAttn;
  uint64_t num_params = 0;
  double sensitivity = 0.0;
  std::size_t choice_idx = 0;
};

[[nodiscard]] inline uint64_t group_bytes(const KnapsackGroup& g,
                                          std::size_t c_idx) noexcept {
  return quant_bytes_for_params(g.num_params, kQuantCatalog[c_idx].choice);
}

[[nodiscard]] inline double group_kl(const KnapsackGroup& g,
                                     std::size_t c_idx) noexcept {
  return g.sensitivity * kQuantCatalog[c_idx].base_kl_div;
}

}  // namespace detail

// Solves the 0-1 Multiple-Choice Knapsack optimal bit allocation across all
// 52 Glimmer layers (104 independent groups: 52 Attention + 52 FFN).
//
// Algorithm:
//   1. Validate budget >= minimum possible weight (all groups at kIq2Kt).
//   2. Greedy marginal-gain-per-byte (delta_KL / delta_bytes) upgrades across
//      the convex envelope until no single-step upgrade fits in budget.
//   3. Discrete swap polish: checks if downgrading one group by 1 tier frees
//      enough budget to upgrade another group for strictly lower total KL.
//   4. Computes exact byte usage, effective bpw, and uniform-budget baselines.
[[nodiscard]] inline McKpAllocationResult solve_mckp_bit_allocation(
    const SensitivityProfile& profile,
    uint64_t weight_budget_bytes) {
  McKpAllocationResult res{};
  res.weight_budget_bytes = weight_budget_bytes;

  constexpr std::size_t kNumGroups = static_cast<std::size_t>(kNumLayers) * 2U;
  std::array<detail::KnapsackGroup, kNumGroups> groups{};

  uint64_t min_total_bytes = 0;
  for (uint32_t l = 0; l < kNumLayers; ++l) {
    const auto& ls = profile.layers[l];
    auto& g_attn = groups[static_cast<std::size_t>(l) * 2U];
    g_attn.layer_idx = l;
    g_attn.kind = detail::GroupKind::kAttn;
    g_attn.num_params = LayerParamCounts::kAttnTotal;
    g_attn.sensitivity = ls.attn_sensitivity;
    g_attn.choice_idx = 0;

    auto& g_ffn = groups[static_cast<std::size_t>(l) * 2U + 1U];
    g_ffn.layer_idx = l;
    g_ffn.kind = detail::GroupKind::kFfn;
    g_ffn.num_params = LayerParamCounts::kFfnTotal;
    g_ffn.sensitivity = ls.ffn_sensitivity;
    g_ffn.choice_idx = 0;

    min_total_bytes += detail::group_bytes(g_attn, 0);
    min_total_bytes += detail::group_bytes(g_ffn, 0);
  }

  if (weight_budget_bytes < min_total_bytes) {
    res.feasible = false;
    res.error_message =
        "weight_budget_bytes is below the minimum IQ2_KT footprint for 52 Glimmer layers";
    return res;
  }

  uint64_t used_bytes = min_total_bytes;

  // Phase 1: Greedy marginal-gain-per-byte upgrades (exact on convex hull).
  while (true) {
    double best_ratio = -1.0;
    std::size_t best_group = kNumGroups;
    std::size_t best_next_choice = 0;
    uint64_t best_delta_bytes = 0;

    for (std::size_t i = 0; i < kNumGroups; ++i) {
      const auto& g = groups[i];
      const std::size_t cur = g.choice_idx;
      if (cur + 1U >= kNumQuantChoices) continue;

      const uint64_t b_cur = detail::group_bytes(g, cur);
      const double kl_cur = detail::group_kl(g, cur);

      // Evaluate next tier (and higher tiers in case a non-convex input appears).
      for (std::size_t nxt = cur + 1U; nxt < kNumQuantChoices; ++nxt) {
        const uint64_t b_nxt = detail::group_bytes(g, nxt);
        if (b_nxt <= b_cur) continue;
        const uint64_t delta_b = b_nxt - b_cur;
        if (used_bytes + delta_b > weight_budget_bytes) continue;

        const double kl_nxt = detail::group_kl(g, nxt);
        const double delta_kl = kl_cur - kl_nxt;
        if (delta_kl <= 0.0) continue;

        const double ratio = delta_kl / static_cast<double>(delta_b);
        if (ratio > best_ratio ||
            (ratio == best_ratio && delta_b < best_delta_bytes)) {
          best_ratio = ratio;
          best_group = i;
          best_next_choice = nxt;
          best_delta_bytes = delta_b;
        }
      }
    }

    if (best_group == kNumGroups) break;
    groups[best_group].choice_idx = best_next_choice;
    used_bytes += best_delta_bytes;
  }

  // Phase 2: Bounded discrete 1-for-1 swap polish for residual budget packing.
  for (int iter = 0; iter < 64; ++iter) {
    double best_gain = 1e-12;
    std::size_t drop_idx = kNumGroups;
    std::size_t add_idx = kNumGroups;

    for (std::size_t d = 0; d < kNumGroups; ++d) {
      if (groups[d].choice_idx == 0U) continue;
      const uint64_t d_freed =
          detail::group_bytes(groups[d], groups[d].choice_idx) -
          detail::group_bytes(groups[d], groups[d].choice_idx - 1U);
      const double d_loss =
          detail::group_kl(groups[d], groups[d].choice_idx - 1U) -
          detail::group_kl(groups[d], groups[d].choice_idx);

      for (std::size_t a = 0; a < kNumGroups; ++a) {
        if (a == d) continue;
        if (groups[a].choice_idx + 1U >= kNumQuantChoices) continue;
        const uint64_t a_cost =
            detail::group_bytes(groups[a], groups[a].choice_idx + 1U) -
            detail::group_bytes(groups[a], groups[a].choice_idx);
        if (used_bytes - d_freed + a_cost > weight_budget_bytes) continue;

        const double a_gain =
            detail::group_kl(groups[a], groups[a].choice_idx) -
            detail::group_kl(groups[a], groups[a].choice_idx + 1U);
        const double net_gain = a_gain - d_loss;
        if (net_gain > best_gain) {
          best_gain = net_gain;
          drop_idx = d;
          add_idx = a;
        }
      }
    }

    if (drop_idx == kNumGroups) break;
    const uint64_t d_freed =
        detail::group_bytes(groups[drop_idx], groups[drop_idx].choice_idx) -
        detail::group_bytes(groups[drop_idx], groups[drop_idx].choice_idx - 1U);
    const uint64_t a_cost =
        detail::group_bytes(groups[add_idx], groups[add_idx].choice_idx + 1U) -
        detail::group_bytes(groups[add_idx], groups[add_idx].choice_idx);
    groups[drop_idx].choice_idx -= 1U;
    groups[add_idx].choice_idx += 1U;
    used_bytes = used_bytes - d_freed + a_cost;
  }

  // Materialize per-layer output & summary metrics.
  res.feasible = true;
  res.total_weight_bytes = 0;
  res.total_kl_distortion = 0.0;
  res.total_ppl_delta = 0.0;
  res.attn_histogram.fill(0);
  res.ffn_histogram.fill(0);

  for (uint32_t l = 0; l < kNumLayers; ++l) {
    const auto& g_attn = groups[static_cast<std::size_t>(l) * 2U];
    const auto& g_ffn = groups[static_cast<std::size_t>(l) * 2U + 1U];

    const QuantChoice qa = kQuantCatalog[g_attn.choice_idx].choice;
    const QuantChoice qf = kQuantCatalog[g_ffn.choice_idx].choice;

    LayerQuantAssignment la{};
    la.layer_idx = l;
    la.is_global = GlimmerConfig::is_global_layer(l);
    la.attn_quant = qa;
    la.ffn_quant = qf;
    la.attn_bytes = layer_attn_bytes(qa);
    la.ffn_bytes = layer_ffn_bytes(qf);
    la.total_bytes = la.attn_bytes + la.ffn_bytes;
    la.kl_distortion = group_kl_distortion(g_attn.sensitivity, qa) +
                       group_kl_distortion(g_ffn.sensitivity, qf);
    la.ppl_delta = group_ppl_delta(g_attn.sensitivity, qa) +
                   group_ppl_delta(g_ffn.sensitivity, qf);

    res.layers[l] = la;
    res.total_weight_bytes += la.total_bytes;
    res.total_kl_distortion += la.kl_distortion;
    res.total_ppl_delta += la.ppl_delta;
    res.attn_histogram[g_attn.choice_idx] += 1U;
    res.ffn_histogram[g_ffn.choice_idx] += 1U;
  }

  res.headroom_bytes = weight_budget_bytes - res.total_weight_bytes;
  const double total_params =
      static_cast<double>(kNumLayers) * static_cast<double>(LayerParamCounts::kLayerMatTotal);
  res.effective_bpw =
      (static_cast<double>(res.total_weight_bytes) * 8.0) / total_params;

  // Baseline: highest uniform QuantChoice fitting within the budget.
  res.uniform_floor_choice = kQuantCatalog.front().choice;
  for (std::size_t i = 0; i < kNumQuantChoices; ++i) {
    const uint64_t b = uint64_t{kNumLayers} * layer_total_bytes(kQuantCatalog[i].choice);
    if (b <= weight_budget_bytes) {
      res.uniform_floor_choice = kQuantCatalog[i].choice;
      res.uniform_floor_bytes = b;
    }
  }
  res.uniform_floor_kl = evaluate_uniform_kl(profile, res.uniform_floor_choice);
  res.uniform_interp_kl = evaluate_interpolated_uniform_kl(profile, res.total_weight_bytes);
  if (res.uniform_interp_kl > 0.0) {
    res.kl_reduction_vs_uniform_pct =
        ((res.uniform_interp_kl - res.total_kl_distortion) / res.uniform_interp_kl) * 100.0;
  }

  return res;
}

// ============================================================================
// CLI Report Formatter (--mckp-calibrate)
// ============================================================================

[[nodiscard]] inline std::string format_mckp_allocation_report(
    const McKpAllocationResult& r) {
  std::ostringstream os;
  os << std::fixed;
  os << "=== Muse Glimmer 1.5 30B MCKP Quantization Calibration (--mckp-calibrate) ===\n";
  if (!r.feasible) {
    os << "Status: INFEASIBLE\n";
    os << "Reason: " << r.error_message << "\n";
    return os.str();
  }

  const auto to_gib = [](uint64_t b) noexcept -> double {
    return static_cast<double>(b) / static_cast<double>(kGiB);
  };
  const auto to_mib = [](uint64_t b) noexcept -> double {
    return static_cast<double>(b) / static_cast<double>(kMiB);
  };

  os << "Status:          FEASIBLE\n";
  os << "Budget:          " << std::setprecision(3) << to_gib(r.weight_budget_bytes)
     << " GiB (" << r.weight_budget_bytes << " B)\n";
  os << "Allocated:       " << std::setprecision(3) << to_gib(r.total_weight_bytes)
     << " GiB (" << r.total_weight_bytes << " B)\n";
  os << "Headroom:        " << std::setprecision(2) << to_mib(r.headroom_bytes)
     << " MiB (" << r.headroom_bytes << " B)\n";
  os << "Effective bpw:   " << std::setprecision(3) << r.effective_bpw << " bits/weight\n";
  os << "Total KL proxy:  " << std::setprecision(4) << r.total_kl_distortion
     << " (Delta-PPL proxy: " << std::setprecision(4) << r.total_ppl_delta << ")\n";
  os << "Uniform floor:   " << quant_choice_name(r.uniform_floor_choice)
     << " (" << std::setprecision(3) << to_gib(r.uniform_floor_bytes)
     << " GiB, KL=" << std::setprecision(4) << r.uniform_floor_kl << ")\n";
  os << "Uniform @ bytes: KL=" << std::setprecision(4) << r.uniform_interp_kl
     << " | MCKP KL reduction: " << std::setprecision(2)
     << r.kl_reduction_vs_uniform_pct << "%\n\n";

  os << "Quant Tier Histogram (52 Attention / 52 FFN groups):\n";
  for (std::size_t i = 0; i < kNumQuantChoices; ++i) {
    const auto& spec = kQuantCatalog[i];
    os << "  " << std::left << std::setw(8) << spec.name
       << " (" << std::right << std::fixed << std::setprecision(2) << spec.nominal_bpw
       << " bpw): attn=" << std::setw(2) << r.attn_histogram[i]
       << "  ffn=" << std::setw(2) << r.ffn_histogram[i] << "\n";
  }

  os << "\nLayer  Type    Attn      FFN       Total (MiB)   KL Proxy\n";
  os << "-----  ------  --------  --------  -----------  ----------\n";
  for (const auto& la : r.layers) {
    os << std::right << std::setw(5) << la.layer_idx << "  "
       << std::left << std::setw(6) << (la.is_global ? "Global" : "SWA") << "  "
       << std::setw(8) << quant_choice_name(la.attn_quant) << "  "
       << std::setw(8) << quant_choice_name(la.ffn_quant) << "  "
       << std::right << std::setw(11) << std::setprecision(2) << to_mib(la.total_bytes) << "  "
       << std::setw(10) << std::setprecision(5) << la.kl_distortion << "\n";
  }

  return os.str();
}

}  // namespace strata::glimmer::quant_cal

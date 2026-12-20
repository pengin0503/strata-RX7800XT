// SPDX-License-Identifier: MIT
// engine/include/strata/core/dynamic_rope_ntk_yarn_planner.hpp
//
// Pack 27 Lane 8 — Wave 9 SOTA Import #2 (100% Model-Agnostic & Future-Proof)
// Universal Dynamic RoPE Context-Extension & Scaling Planner
// (None / Linear / Dynamic-NTK / YaRN + Hardware KV-Cache Budget Guard)
//
// Hard Invariants:
//   - Reuses strata/core/sota_common_primitives.hpp (STRATA_KV_FP8=0,
//     STRATA_HC_Q8=0, 0-SSD PASS, GDN Linear-Only).
//   - Dynamic env toggle STRATA_DYNAMIC_ROPE_PLANNER via
//     dynamic_rope_planner_enabled() (default OFF, NEVER static-const cached).
//   - Fail-closed on runtime_invariants_violated(), FP8 KV, SSD spill,
//     integer overflow, and NaN/Inf/subnormal inputs.
//   - Unique symbol prefix: DynamicRopePlan* (zero ODR collisions).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "strata/core/sota_common_primitives.hpp"

namespace strata::core {

inline constexpr const char* kDynamicRopePlanEnvVar = "STRATA_DYNAMIC_ROPE_PLANNER";
inline constexpr std::uint64_t kDynamicRopePlanDefaultVramHeadroomBytes = 512ULL * 1024ULL * 1024ULL;
inline constexpr double kDynamicRopePlanTwoPi = 6.283185307179586476925286766559;
inline constexpr double kDynamicRopePlanMaxFreqBase = 1e30;

// Dynamic runtime env toggle (default OFF, NEVER static-const cached).
// Fails closed if any global Strata safety invariant is violated.
inline bool dynamic_rope_planner_enabled() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return false;
#else
  if (sota_common::runtime_invariants_violated()) return false;
  return sota_common::env_flag_enabled(kDynamicRopePlanEnvVar);
#endif
}

enum class DynamicRopePlanMode : std::uint8_t { None = 0, Linear = 1, DynamicNtk = 2, Yarn = 3, Auto = 4 };
enum class DynamicRopePlanKvFormat : std::uint8_t { F16 = 0, BF16 = 1, F32 = 2, Q8_0 = 3, Q4_0 = 4, Fp8Forbidden = 5 };
enum class DynamicRopePlanHwProfile : std::uint8_t { Rx7800Xt16G = 0, Rtx306012G = 1, DualGpu28G = 2, Custom = 3 };

enum class DynamicRopePlanStatus : std::uint8_t {
  Ok = 0,
  InvariantViolated = 1,
  Fp8KvForbidden = 2,
  SsdSpillForbidden = 3,
  InvalidConfig = 4,
  NumericOverflow = 5,
  BudgetExceeded = 6,
};

struct DynamicRopePlanModelSpec {
  std::uint32_t num_layers = 0u;       // Attention layers with KV cache (dense/MoE/hybrid)
  std::uint32_t num_kv_heads = 0u;     // 1=MQA, <num_q_heads=GQA, ==num_q_heads=MHA
  std::uint32_t head_dim = 0u;         // Any positive dim, including odd dims
  std::uint32_t rotary_dim = 0u;       // 0 => head_dim; supports partial RoPE & odd dims
  std::uint32_t value_head_dim = 0u;   // 0 => head_dim; supports asymmetric K/V (e.g. MLA)
  std::uint32_t batch_size = 1u;
  std::uint64_t original_ctx = 0u;     // Native trained context length
  double base_freq = 10000.0;          // Base theta (finite > 1.0)
  DynamicRopePlanKvFormat kv_format = DynamicRopePlanKvFormat::F16;
};

struct DynamicRopePlanScalingSpec {
  DynamicRopePlanMode mode = DynamicRopePlanMode::Auto;
  std::uint64_t target_ctx = 0u;
  double ntk_alpha = 1.0;              // Dynamic-NTK alpha (>= 1.0)
  double beta_fast = 32.0;             // YaRN high-freq rotation bound (> beta_slow > 0)
  double beta_slow = 1.0;              // YaRN low-freq rotation bound (> 0)
  double yarn_mscale = 1.0;            // YaRN attention temperature coeff (>= 0)
  double yarn_mscale_all_dim = 0.0;    // Optional denominator mscale (<= 0 disables)
  double attn_factor_override = 0.0;   // Optional explicit attn_factor (> 0 overrides)
};

struct DynamicRopePlanBudgetSpec {
  DynamicRopePlanHwProfile hw_profile = DynamicRopePlanHwProfile::Rx7800Xt16G;
  std::uint64_t custom_vram_bytes = 0u;
  std::uint64_t model_weights_vram_bytes = 0u;
  std::uint64_t vram_headroom_bytes = kDynamicRopePlanDefaultVramHeadroomBytes;
  bool allow_pinned_ddr5_spill = false;
  std::uint64_t pinned_ddr5_budget_bytes = sota_common::kHostPinnedSafeCapBytes;
  bool allow_ssd_spill = false;        // Must remain false (0-SSD PASS invariant)
  bool clamp_target_ctx_to_budget = false;
};

struct DynamicRopePlanDimCoeff {
  double base_inv_freq = 0.0;
  double effective_inv_freq = 0.0;
  double interp_ramp = 0.0;            // 0.0 = pure extrapolation, 1.0 = pure interpolation
};

struct DynamicRopePlanResult {
  DynamicRopePlanStatus status = DynamicRopePlanStatus::InvalidConfig;
  DynamicRopePlanMode selected_mode = DynamicRopePlanMode::None;
  std::uint64_t original_ctx = 0u;
  std::uint64_t requested_target_ctx = 0u;
  std::uint64_t effective_target_ctx = 0u;
  std::uint64_t max_fitting_ctx = 0u;
  double base_freq = 0.0;
  double effective_freq_base = 0.0;
  double scale_factor = 1.0;
  double freq_scale = 1.0;
  double attn_factor = 1.0;            // YaRN mscale attention temperature
  double corr_dim_low = 0.0;
  double corr_dim_high = 0.0;
  std::uint32_t rotary_even_dim = 0u;  // 2 * num_rotary_pairs
  std::uint32_t num_rotary_pairs = 0u;
  std::uint32_t unrotated_dim = 0u;    // head_dim - rotary_even_dim (includes odd tail)
  bool has_odd_rotary_tail = false;
  std::uint64_t kv_bytes_per_token = 0u;
  std::uint64_t required_kv_bytes = 0u;
  std::uint64_t available_vram_kv_bytes = 0u;
  std::uint64_t available_pinned_ddr5_bytes = 0u;
  std::uint64_t total_kv_budget_bytes = 0u;
  bool fits_vram_only = false;
  bool uses_pinned_ddr5 = false;
  bool fits_budget = false;
  bool clamped_by_budget = false;
};

namespace dynamic_rope_plan_detail {

inline double clamp_f64(double v, double lo, double hi) noexcept {
  const double s = sota_common::sanitize_finite_f64(v, lo);
  return (s < lo) ? lo : ((s > hi) ? hi : s);
}

inline bool is_valid_pos_f64(double v) noexcept {
  return std::isfinite(v) && std::fpclassify(v) != FP_SUBNORMAL && v > 0.0;
}

inline constexpr bool is_valid_mode(DynamicRopePlanMode m) noexcept {
  return m == DynamicRopePlanMode::None || m == DynamicRopePlanMode::Linear ||
         m == DynamicRopePlanMode::DynamicNtk || m == DynamicRopePlanMode::Yarn ||
         m == DynamicRopePlanMode::Auto;
}

inline constexpr bool is_valid_supported_kv_format(DynamicRopePlanKvFormat fmt) noexcept {
  return fmt == DynamicRopePlanKvFormat::F16 || fmt == DynamicRopePlanKvFormat::BF16 ||
         fmt == DynamicRopePlanKvFormat::F32 || fmt == DynamicRopePlanKvFormat::Q8_0 ||
         fmt == DynamicRopePlanKvFormat::Q4_0;
}

inline constexpr bool is_valid_hw_profile(DynamicRopePlanHwProfile p) noexcept {
  return p == DynamicRopePlanHwProfile::Rx7800Xt16G || p == DynamicRopePlanHwProfile::Rtx306012G ||
         p == DynamicRopePlanHwProfile::DualGpu28G || p == DynamicRopePlanHwProfile::Custom;
}

inline std::uint64_t hw_vram_bytes(DynamicRopePlanHwProfile p, std::uint64_t custom) noexcept {
  switch (p) {
    case DynamicRopePlanHwProfile::Rx7800Xt16G: return sota_common::kRx7800XtVramBytes;
    case DynamicRopePlanHwProfile::Rtx306012G: return sota_common::kRtx3060VramBytes;
    case DynamicRopePlanHwProfile::DualGpu28G:
      return sota_common::kRx7800XtVramBytes + sota_common::kRtx3060VramBytes;
    case DynamicRopePlanHwProfile::Custom: return custom;
  }
  return 0u;
}

inline bool kv_bytes_for_elems(std::uint64_t elems, DynamicRopePlanKvFormat fmt, std::uint64_t& out) noexcept {
  switch (fmt) {
    case DynamicRopePlanKvFormat::F16:
    case DynamicRopePlanKvFormat::BF16: return sota_common::checked_mul_u64(elems, 2u, out);
    case DynamicRopePlanKvFormat::F32: return sota_common::checked_mul_u64(elems, 4u, out);
    case DynamicRopePlanKvFormat::Q8_0: {
      const std::uint64_t blk = (elems / 32u) + ((elems % 32u) != 0u ? 1u : 0u);
      return sota_common::checked_mul_u64(blk, 34u, out);
    }
    case DynamicRopePlanKvFormat::Q4_0: {
      const std::uint64_t blk = (elems / 32u) + ((elems % 32u) != 0u ? 1u : 0u);
      return sota_common::checked_mul_u64(blk, 18u, out);
    }
    case DynamicRopePlanKvFormat::Fp8Forbidden: return false;
  }
  return false;
}

inline double yarn_mscale_part(double scale, double coeff) noexcept {
  if (!is_valid_pos_f64(scale) || scale <= 1.0) return 1.0;
  const double c = sota_common::sanitize_finite_f64(coeff, 0.0);
  if (c <= 0.0) return 1.0;
  const double val = 0.1 * c * std::log(scale) + 1.0;
  return is_valid_pos_f64(val) ? val : 1.0;
}

inline double yarn_corr_dim(double n_rot, std::uint32_t even_dim, double base_freq,
                            std::uint64_t orig_ctx) noexcept {
  const double num = static_cast<double>(even_dim) *
                     (std::log(static_cast<double>(orig_ctx)) - std::log(kDynamicRopePlanTwoPi) - std::log(n_rot));
  const double den = 2.0 * std::log(base_freq);
  if (!is_valid_pos_f64(den) || !std::isfinite(num)) return 0.0;
  return sota_common::sanitize_finite_f64(num / den, 0.0);
}

}  // namespace dynamic_rope_plan_detail

// Compute model-agnostic KV-cache bytes per token (overflow-safe).
inline DynamicRopePlanStatus dynamic_rope_plan_kv_bytes_per_token(
    const DynamicRopePlanModelSpec& model, std::uint64_t& out_bytes_per_token) noexcept {
  out_bytes_per_token = 0u;
  if (model.kv_format == DynamicRopePlanKvFormat::Fp8Forbidden) return DynamicRopePlanStatus::Fp8KvForbidden;
  if (!dynamic_rope_plan_detail::is_valid_supported_kv_format(model.kv_format)) {
    return DynamicRopePlanStatus::InvalidConfig;
  }
  if (model.num_layers == 0u || model.num_kv_heads == 0u || model.head_dim == 0u || model.batch_size == 0u) {
    return DynamicRopePlanStatus::InvalidConfig;
  }
  const std::uint32_t v_dim = (model.value_head_dim == 0u) ? model.head_dim : model.value_head_dim;
  std::uint64_t lh = 0u, lhb = 0u, k_el = 0u, v_el = 0u, kb = 0u, vb = 0u;
  if (!sota_common::checked_mul_u64(model.num_layers, model.num_kv_heads, lh) ||
      !sota_common::checked_mul_u64(lh, model.batch_size, lhb) ||
      !sota_common::checked_mul_u64(lhb, model.head_dim, k_el) ||
      !sota_common::checked_mul_u64(lhb, v_dim, v_el) ||
      !dynamic_rope_plan_detail::kv_bytes_for_elems(k_el, model.kv_format, kb) ||
      !dynamic_rope_plan_detail::kv_bytes_for_elems(v_el, model.kv_format, vb) ||
      !sota_common::checked_add_u64(kb, vb, out_bytes_per_token)) {
    out_bytes_per_token = 0u;
    return DynamicRopePlanStatus::NumericOverflow;
  }
  return DynamicRopePlanStatus::Ok;
}

// Plan RoPE context extension parameters and cross-check hardware KV budgets.
inline DynamicRopePlanResult dynamic_rope_plan_compute(
    const DynamicRopePlanModelSpec& model,
    const DynamicRopePlanScalingSpec& scaling,
    const DynamicRopePlanBudgetSpec& budget) noexcept {
  DynamicRopePlanResult res{};
  res.original_ctx = model.original_ctx;
  res.requested_target_ctx = scaling.target_ctx;

  if (sota_common::runtime_invariants_violated()) {
    res.status = DynamicRopePlanStatus::InvariantViolated;
    return res;
  }
  if (model.kv_format == DynamicRopePlanKvFormat::Fp8Forbidden) {
    res.status = DynamicRopePlanStatus::Fp8KvForbidden;
    return res;
  }
  if (budget.allow_ssd_spill) {
    res.status = DynamicRopePlanStatus::SsdSpillForbidden;
    return res;
  }

  const std::uint32_t eff_rotary = (model.rotary_dim == 0u) ? model.head_dim : model.rotary_dim;
  if (!dynamic_rope_plan_detail::is_valid_mode(scaling.mode) ||
      !dynamic_rope_plan_detail::is_valid_supported_kv_format(model.kv_format) ||
      !dynamic_rope_plan_detail::is_valid_hw_profile(budget.hw_profile) ||
      !std::isfinite(scaling.attn_factor_override) ||
      scaling.attn_factor_override < 0.0 ||
      (scaling.attn_factor_override > 0.0 &&
       !dynamic_rope_plan_detail::is_valid_pos_f64(scaling.attn_factor_override)) ||
      model.num_layers == 0u || model.num_kv_heads == 0u || model.head_dim == 0u ||
      model.batch_size == 0u || model.original_ctx == 0u || scaling.target_ctx == 0u ||
      eff_rotary < 2u || eff_rotary > model.head_dim ||
      !dynamic_rope_plan_detail::is_valid_pos_f64(model.base_freq) ||
      model.base_freq <= 1.0 || model.base_freq > kDynamicRopePlanMaxFreqBase) {
    res.status = DynamicRopePlanStatus::InvalidConfig;
    return res;
  }

  res.base_freq = model.base_freq;
  res.num_rotary_pairs = eff_rotary / 2u;
  res.rotary_even_dim = res.num_rotary_pairs * 2u;
  res.has_odd_rotary_tail = (eff_rotary & 1u) != 0u;
  res.unrotated_dim = model.head_dim - res.rotary_even_dim;

  const auto kv_st = dynamic_rope_plan_kv_bytes_per_token(model, res.kv_bytes_per_token);
  if (kv_st != DynamicRopePlanStatus::Ok) {
    res.status = kv_st;
    return res;
  }

  const std::uint64_t total_vram =
      dynamic_rope_plan_detail::hw_vram_bytes(budget.hw_profile, budget.custom_vram_bytes);
  if (total_vram == 0u) {
    res.status = DynamicRopePlanStatus::InvalidConfig;
    return res;
  }
  const std::uint64_t reserved =
      sota_common::saturating_add_u64(budget.model_weights_vram_bytes, budget.vram_headroom_bytes);
  res.available_vram_kv_bytes = (total_vram > reserved) ? (total_vram - reserved) : 0u;
  res.available_pinned_ddr5_bytes =
      budget.allow_pinned_ddr5_spill
          ? ((budget.pinned_ddr5_budget_bytes <= sota_common::kHostPinnedSafeCapBytes)
                 ? budget.pinned_ddr5_budget_bytes
                 : sota_common::kHostPinnedSafeCapBytes)
          : 0u;
  if (!sota_common::checked_add_u64(res.available_vram_kv_bytes, res.available_pinned_ddr5_bytes,
                                    res.total_kv_budget_bytes)) {
    res.status = DynamicRopePlanStatus::NumericOverflow;
    return res;
  }
  res.max_fitting_ctx =
      (res.kv_bytes_per_token > 0u) ? (res.total_kv_budget_bytes / res.kv_bytes_per_token) : 0u;

  std::uint64_t planned_ctx = scaling.target_ctx;
  std::uint64_t req_bytes = 0u;
  const bool req_ok = sota_common::checked_mul_u64(planned_ctx, res.kv_bytes_per_token, req_bytes);
  if (!req_ok || req_bytes > res.total_kv_budget_bytes) {
    if (budget.clamp_target_ctx_to_budget && res.max_fitting_ctx > 0u) {
      planned_ctx = res.max_fitting_ctx;
      if (!sota_common::checked_mul_u64(planned_ctx, res.kv_bytes_per_token, req_bytes)) {
        res.status = DynamicRopePlanStatus::NumericOverflow;
        return res;
      }
      res.clamped_by_budget = true;
    } else {
      res.required_kv_bytes = req_ok ? req_bytes : (std::numeric_limits<std::uint64_t>::max)();
      res.status = req_ok ? DynamicRopePlanStatus::BudgetExceeded : DynamicRopePlanStatus::NumericOverflow;
      return res;
    }
  }

  res.effective_target_ctx = planned_ctx;
  res.required_kv_bytes = req_bytes;
  res.fits_vram_only = (req_bytes <= res.available_vram_kv_bytes);
  res.uses_pinned_ddr5 = (!res.fits_vram_only && req_bytes <= res.total_kv_budget_bytes);
  res.fits_budget = (req_bytes <= res.total_kv_budget_bytes);

  const double raw_scale =
      (planned_ctx > model.original_ctx)
          ? (static_cast<double>(planned_ctx) / static_cast<double>(model.original_ctx))
          : 1.0;
  if (!dynamic_rope_plan_detail::is_valid_pos_f64(raw_scale)) {
    res.status = DynamicRopePlanStatus::NumericOverflow;
    return res;
  }
  res.scale_factor = raw_scale;

  DynamicRopePlanMode mode = scaling.mode;
  if (mode == DynamicRopePlanMode::Auto) {
    mode = (raw_scale <= 1.0) ? DynamicRopePlanMode::None
                              : ((raw_scale <= 2.0) ? DynamicRopePlanMode::DynamicNtk
                                                    : DynamicRopePlanMode::Yarn);
  }
  res.selected_mode = mode;
  res.effective_freq_base = model.base_freq;
  res.freq_scale = 1.0;
  res.attn_factor = 1.0;

  if (mode == DynamicRopePlanMode::None || raw_scale <= 1.0) {
    if (scaling.attn_factor_override > 0.0) {
      res.attn_factor = scaling.attn_factor_override;
    }
    res.status = DynamicRopePlanStatus::Ok;
    return res;
  }
  if (mode == DynamicRopePlanMode::Linear) {
    res.freq_scale = 1.0 / raw_scale;
  } else if (mode == DynamicRopePlanMode::DynamicNtk) {
    if (!dynamic_rope_plan_detail::is_valid_pos_f64(scaling.ntk_alpha) || scaling.ntk_alpha < 1.0) {
      res.status = DynamicRopePlanStatus::InvalidConfig;
      return res;
    }
    const double ntk_mult = scaling.ntk_alpha * (raw_scale - 1.0) + 1.0;
    const double exp_pow = (res.rotary_even_dim > 2u)
                               ? (static_cast<double>(res.rotary_even_dim) /
                                  static_cast<double>(res.rotary_even_dim - 2u))
                               : 1.0;
    const double eff_base = model.base_freq * std::pow(ntk_mult, exp_pow);
    if (!dynamic_rope_plan_detail::is_valid_pos_f64(eff_base) || eff_base > kDynamicRopePlanMaxFreqBase) {
      res.status = DynamicRopePlanStatus::NumericOverflow;
      return res;
    }
    res.effective_freq_base = eff_base;
  } else if (mode == DynamicRopePlanMode::Yarn) {
    if (!dynamic_rope_plan_detail::is_valid_pos_f64(scaling.beta_fast) ||
        !dynamic_rope_plan_detail::is_valid_pos_f64(scaling.beta_slow) ||
        scaling.beta_fast <= scaling.beta_slow ||
        !std::isfinite(scaling.yarn_mscale) || scaling.yarn_mscale < 0.0 ||
        !std::isfinite(scaling.yarn_mscale_all_dim)) {
      res.status = DynamicRopePlanStatus::InvalidConfig;
      return res;
    }
    res.freq_scale = 1.0 / raw_scale;
    const double max_pair = static_cast<double>(res.num_rotary_pairs - 1u);
    double low = dynamic_rope_plan_detail::clamp_f64(
        std::floor(dynamic_rope_plan_detail::yarn_corr_dim(
            scaling.beta_fast, res.rotary_even_dim, model.base_freq, model.original_ctx)),
        0.0, max_pair);
    double high = dynamic_rope_plan_detail::clamp_f64(
        std::ceil(dynamic_rope_plan_detail::yarn_corr_dim(
            scaling.beta_slow, res.rotary_even_dim, model.base_freq, model.original_ctx)),
        0.0, max_pair);
    if (high < low) high = low;
    if (high == low) high = low + 0.001;
    res.corr_dim_low = low;
    res.corr_dim_high = high;

    const double num_m = dynamic_rope_plan_detail::yarn_mscale_part(raw_scale, scaling.yarn_mscale);
    const double den_m =
        (scaling.yarn_mscale_all_dim > 0.0)
            ? dynamic_rope_plan_detail::yarn_mscale_part(raw_scale, scaling.yarn_mscale_all_dim)
            : 1.0;
    const double attn = num_m / den_m;
    if (!dynamic_rope_plan_detail::is_valid_pos_f64(attn)) {
      res.status = DynamicRopePlanStatus::NumericOverflow;
      return res;
    }
    res.attn_factor = attn;
  }

  if (dynamic_rope_plan_detail::is_valid_pos_f64(scaling.attn_factor_override)) {
    res.attn_factor = scaling.attn_factor_override;
  }
  res.status = DynamicRopePlanStatus::Ok;
  return res;
}

// Compute exact per-dimension-pair inverse frequency and interpolation ramp.
inline DynamicRopePlanDimCoeff dynamic_rope_plan_dim_coeff(
    const DynamicRopePlanResult& plan, std::uint32_t pair_index) noexcept {
  DynamicRopePlanDimCoeff c{};
  if (plan.status != DynamicRopePlanStatus::Ok || pair_index >= plan.num_rotary_pairs ||
      plan.rotary_even_dim < 2u || !dynamic_rope_plan_detail::is_valid_pos_f64(plan.base_freq)) {
    return c;
  }
  const double exp_i = -2.0 * static_cast<double>(pair_index) / static_cast<double>(plan.rotary_even_dim);
  const double base_inv = sota_common::sanitize_finite_f64(std::pow(plan.base_freq, exp_i), 0.0);
  c.base_inv_freq = base_inv;

  if (plan.selected_mode == DynamicRopePlanMode::None || plan.scale_factor <= 1.0) {
    c.interp_ramp = 0.0;
    c.effective_inv_freq = base_inv;
  } else if (plan.selected_mode == DynamicRopePlanMode::Linear) {
    c.interp_ramp = 1.0;
    const double fs = dynamic_rope_plan_detail::is_valid_pos_f64(plan.freq_scale) ? plan.freq_scale : 0.0;
    c.effective_inv_freq = sota_common::sanitize_finite_f64(base_inv * fs, 0.0);
  } else if (plan.selected_mode == DynamicRopePlanMode::DynamicNtk) {
    c.interp_ramp = 0.0;
    c.effective_inv_freq =
        dynamic_rope_plan_detail::is_valid_pos_f64(plan.effective_freq_base)
            ? sota_common::sanitize_finite_f64(std::pow(plan.effective_freq_base, exp_i), 0.0)
            : 0.0;
  } else if (plan.selected_mode == DynamicRopePlanMode::Yarn) {
    const double span = plan.corr_dim_high - plan.corr_dim_low;
    const double ramp =
        (std::isfinite(span) && span > 0.0)
            ? dynamic_rope_plan_detail::clamp_f64(
                  (static_cast<double>(pair_index) - plan.corr_dim_low) / span, 0.0, 1.0)
            : 1.0;
    const double fs = dynamic_rope_plan_detail::is_valid_pos_f64(plan.freq_scale) ? plan.freq_scale : 0.0;
    c.interp_ramp = ramp;
    c.effective_inv_freq =
        sota_common::sanitize_finite_f64(base_inv * ((1.0 - ramp) + ramp * fs), 0.0);
  } else {
    return DynamicRopePlanDimCoeff{};
  }
  return c;
}

// Fill caller-owned array of per-pair coefficients (zero allocation, bounds-safe).
inline std::size_t dynamic_rope_plan_fill_dim_coeffs(
    const DynamicRopePlanResult& plan, DynamicRopePlanDimCoeff* out, std::size_t out_len) noexcept {
  if (plan.status != DynamicRopePlanStatus::Ok || out == nullptr || out_len == 0u) return 0u;
  const std::size_t n =
      (out_len < plan.num_rotary_pairs) ? out_len : static_cast<std::size_t>(plan.num_rotary_pairs);
  for (std::size_t i = 0u; i < n; ++i) {
    out[i] = dynamic_rope_plan_dim_coeff(plan, static_cast<std::uint32_t>(i));
  }
  return n;
}

}  // namespace strata::core

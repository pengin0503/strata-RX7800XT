// SPDX-License-Identifier: MIT
// engine/tests/dynamic_rope_ntk_yarn_planner_test.cpp

#include "strata/core/dynamic_rope_ntk_yarn_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace strata::core;

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::cerr << "[FAIL] line " << line << ": " << msg << "\n";
    ++g_failures;
  }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

bool approx_eq(double a, double b, double rel_tol = 1e-9, double abs_tol = 1e-12) {
  if (!std::isfinite(a) || !std::isfinite(b)) return false;
  const double diff = std::fabs(a - b);
  const double scale = std::fmax(std::fabs(a), std::fabs(b));
  return diff <= abs_tol + rel_tol * scale;
}

struct ScopedEnv {
  const char* key;
  explicit ScopedEnv(const char* k, const char* val = nullptr) : key(k) {
    if (val != nullptr) {
      ::setenv(key, val, 1);
    } else {
      ::unsetenv(key);
    }
  }
  ~ScopedEnv() { ::unsetenv(key); }
};

void clear_all_strata_env() {
  ::unsetenv(kDynamicRopePlanEnvVar);
  ::unsetenv("STRATA_KV_FP8");
  ::unsetenv("STRATA_HC_Q8");
  ::unsetenv("STRATA_ALLOW_SSD_KV_SPILL");
  ::unsetenv("STRATA_ZERO_SSD_PASS");
  ::unsetenv("STRATA_GDN_LINEAR_ONLY");
}

DynamicRopePlanModelSpec make_gqa_model() {
  DynamicRopePlanModelSpec m{};
  m.num_layers = 32u;
  m.num_kv_heads = 8u;
  m.head_dim = 128u;
  m.rotary_dim = 128u;
  m.value_head_dim = 128u;
  m.batch_size = 1u;
  m.original_ctx = 4096u;
  m.base_freq = 10000.0;
  m.kv_format = DynamicRopePlanKvFormat::F16;
  return m;
}

DynamicRopePlanBudgetSpec make_rx7800xt_budget(std::uint64_t weights_gib = 8u) {
  DynamicRopePlanBudgetSpec b{};
  b.hw_profile = DynamicRopePlanHwProfile::Rx7800Xt16G;
  b.model_weights_vram_bytes = weights_gib * 1024ULL * 1024ULL * 1024ULL;
  b.vram_headroom_bytes = 512ULL * 1024ULL * 1024ULL;
  b.allow_pinned_ddr5_spill = false;
  b.allow_ssd_spill = false;
  return b;
}

void test_dynamic_env_toggle_and_invariants() {
  clear_all_strata_env();
  CHECK(!dynamic_rope_planner_enabled());

  {
    ScopedEnv on1(kDynamicRopePlanEnvVar, "1");
    CHECK(dynamic_rope_planner_enabled());
  }
  CHECK(!dynamic_rope_planner_enabled());

  {
    ScopedEnv on_ws(kDynamicRopePlanEnvVar, "  TrUe \t");
    CHECK(dynamic_rope_planner_enabled());
    ::setenv(kDynamicRopePlanEnvVar, "0", 1);
    CHECK(!dynamic_rope_planner_enabled());
    ::setenv(kDynamicRopePlanEnvVar, "YES", 1);
    CHECK(dynamic_rope_planner_enabled());
    ::setenv(kDynamicRopePlanEnvVar, "off", 1);
    CHECK(!dynamic_rope_planner_enabled());
  }

  // Fail-closed when any global safety invariant is violated
  {
    ScopedEnv on(kDynamicRopePlanEnvVar, "1");
    CHECK(dynamic_rope_planner_enabled());

    {
      ScopedEnv bad_fp8("STRATA_KV_FP8", "1");
      CHECK(!dynamic_rope_planner_enabled());
      auto res = dynamic_rope_plan_compute(
          make_gqa_model(),
          DynamicRopePlanScalingSpec{DynamicRopePlanMode::Yarn, 16384u},
          make_rx7800xt_budget());
      CHECK(res.status == DynamicRopePlanStatus::InvariantViolated);
    }
    {
      ScopedEnv bad_hc("STRATA_HC_Q8", "true");
      CHECK(!dynamic_rope_planner_enabled());
    }
    {
      ScopedEnv bad_ssd("STRATA_ALLOW_SSD_KV_SPILL", "1");
      CHECK(!dynamic_rope_planner_enabled());
    }
    {
      ScopedEnv bad_zero_ssd("STRATA_ZERO_SSD_PASS", "0");
      CHECK(!dynamic_rope_planner_enabled());
    }
    {
      ScopedEnv bad_gdn("STRATA_GDN_LINEAR_ONLY", "false");
      CHECK(!dynamic_rope_planner_enabled());
    }
    CHECK(dynamic_rope_planner_enabled());
  }
  clear_all_strata_env();
}

void test_fp8_and_ssd_spill_rejected() {
  clear_all_strata_env();
  auto model = make_gqa_model();
  model.kv_format = DynamicRopePlanKvFormat::Fp8Forbidden;
  std::uint64_t bpt = 999u;
  CHECK(dynamic_rope_plan_kv_bytes_per_token(model, bpt) ==
        DynamicRopePlanStatus::Fp8KvForbidden);
  CHECK(bpt == 0u);

  DynamicRopePlanScalingSpec sc{};
  sc.mode = DynamicRopePlanMode::Yarn;
  sc.target_ctx = 8192u;
  auto res_fp8 = dynamic_rope_plan_compute(model, sc, make_rx7800xt_budget());
  CHECK(res_fp8.status == DynamicRopePlanStatus::Fp8KvForbidden);

  auto good_model = make_gqa_model();
  auto bad_budget = make_rx7800xt_budget();
  bad_budget.allow_ssd_spill = true;
  auto res_ssd = dynamic_rope_plan_compute(good_model, sc, bad_budget);
  CHECK(res_ssd.status == DynamicRopePlanStatus::SsdSpillForbidden);
}

void test_rope_modes_math_exact() {
  clear_all_strata_env();
  auto model = make_gqa_model();
  auto budget = make_rx7800xt_budget(6u);

  // 1. None
  {
    DynamicRopePlanScalingSpec sc{};
    sc.mode = DynamicRopePlanMode::None;
    sc.target_ctx = 4096u;
    auto r = dynamic_rope_plan_compute(model, sc, budget);
    CHECK(r.status == DynamicRopePlanStatus::Ok);
    CHECK(r.selected_mode == DynamicRopePlanMode::None);
    CHECK(approx_eq(r.scale_factor, 1.0));
    CHECK(approx_eq(r.effective_freq_base, 10000.0));
    CHECK(approx_eq(r.freq_scale, 1.0));
    CHECK(approx_eq(r.attn_factor, 1.0));
    auto c0 = dynamic_rope_plan_dim_coeff(r, 0u);
    CHECK(approx_eq(c0.base_inv_freq, 1.0));
    CHECK(approx_eq(c0.effective_inv_freq, 1.0));
    CHECK(approx_eq(c0.interp_ramp, 0.0));
  }

  // 2. Linear (4x)
  {
    DynamicRopePlanScalingSpec sc{};
    sc.mode = DynamicRopePlanMode::Linear;
    sc.target_ctx = 16384u;
    auto r = dynamic_rope_plan_compute(model, sc, budget);
    CHECK(r.status == DynamicRopePlanStatus::Ok);
    CHECK(r.selected_mode == DynamicRopePlanMode::Linear);
    CHECK(approx_eq(r.scale_factor, 4.0));
    CHECK(approx_eq(r.freq_scale, 0.25));
    CHECK(approx_eq(r.effective_freq_base, 10000.0));
    CHECK(approx_eq(r.attn_factor, 1.0));
    auto c5 = dynamic_rope_plan_dim_coeff(r, 5u);
    CHECK(approx_eq(c5.interp_ramp, 1.0));
    CHECK(approx_eq(c5.effective_inv_freq, c5.base_inv_freq * 0.25));
  }

  // 3. Dynamic-NTK (2x, alpha=1.0 and alpha=2.0)
  {
    DynamicRopePlanScalingSpec sc{};
    sc.mode = DynamicRopePlanMode::DynamicNtk;
    sc.target_ctx = 8192u;
    sc.ntk_alpha = 1.0;
    auto r = dynamic_rope_plan_compute(model, sc, budget);
    CHECK(r.status == DynamicRopePlanStatus::Ok);
    CHECK(r.selected_mode == DynamicRopePlanMode::DynamicNtk);
    const double expected_base = 10000.0 * std::pow(2.0, 128.0 / 126.0);
    CHECK(approx_eq(r.effective_freq_base, expected_base, 1e-9));
    CHECK(approx_eq(r.freq_scale, 1.0));
    auto c10 = dynamic_rope_plan_dim_coeff(r, 10u);
    CHECK(approx_eq(c10.interp_ramp, 0.0));
    CHECK(approx_eq(c10.effective_inv_freq,
                    std::pow(expected_base, -20.0 / 128.0), 1e-9));

    sc.ntk_alpha = 2.0;
    auto r2 = dynamic_rope_plan_compute(model, sc, budget);
    CHECK(r2.status == DynamicRopePlanStatus::Ok);
    const double expected_base2 = 10000.0 * std::pow(3.0, 128.0 / 126.0);
    CHECK(approx_eq(r2.effective_freq_base, expected_base2, 1e-9));
  }

  // 4. YaRN (8x): mscale + monotonic wavelength band ramp [beta_fast, beta_slow]
  {
    DynamicRopePlanScalingSpec sc{};
    sc.mode = DynamicRopePlanMode::Yarn;
    sc.target_ctx = 32768u;
    sc.beta_fast = 32.0;
    sc.beta_slow = 1.0;
    sc.yarn_mscale = 1.0;
    auto r = dynamic_rope_plan_compute(model, sc, budget);
    CHECK(r.status == DynamicRopePlanStatus::Ok);
    CHECK(r.selected_mode == DynamicRopePlanMode::Yarn);
    CHECK(approx_eq(r.scale_factor, 8.0));
    CHECK(approx_eq(r.freq_scale, 0.125));
    const double expected_attn = 0.1 * std::log(8.0) + 1.0;
    CHECK(approx_eq(r.attn_factor, expected_attn, 1e-9));
    CHECK(r.corr_dim_low < r.corr_dim_high);

    std::vector<DynamicRopePlanDimCoeff> coeffs(r.num_rotary_pairs);
    const std::size_t filled =
        dynamic_rope_plan_fill_dim_coeffs(r, coeffs.data(), coeffs.size());
    CHECK(filled == 64u);
    CHECK(approx_eq(coeffs.front().interp_ramp, 0.0));
    CHECK(approx_eq(coeffs.front().effective_inv_freq, coeffs.front().base_inv_freq));
    CHECK(approx_eq(coeffs.back().interp_ramp, 1.0));
    CHECK(approx_eq(coeffs.back().effective_inv_freq,
                    coeffs.back().base_inv_freq * 0.125));
    for (std::size_t i = 1u; i < coeffs.size(); ++i) {
      CHECK(coeffs[i].interp_ramp >= coeffs[i - 1u].interp_ramp - 1e-12);
      CHECK(coeffs[i].effective_inv_freq <= coeffs[i - 1u].effective_inv_freq + 1e-12);
    }

    // YaRN mscale_all_dim ratio variant
    sc.yarn_mscale = 1.0;
    sc.yarn_mscale_all_dim = 0.5;
    auto r_ratio = dynamic_rope_plan_compute(model, sc, budget);
    CHECK(r_ratio.status == DynamicRopePlanStatus::Ok);
    const double expected_ratio =
        (0.1 * 1.0 * std::log(8.0) + 1.0) / (0.1 * 0.5 * std::log(8.0) + 1.0);
    CHECK(approx_eq(r_ratio.attn_factor, expected_ratio, 1e-9));
  }

  // 5. Auto mode routing
  {
    DynamicRopePlanScalingSpec sc{};
    sc.mode = DynamicRopePlanMode::Auto;
    sc.target_ctx = 4096u;
    CHECK(dynamic_rope_plan_compute(model, sc, budget).selected_mode ==
          DynamicRopePlanMode::None);
    sc.target_ctx = 8192u;
    CHECK(dynamic_rope_plan_compute(model, sc, budget).selected_mode ==
          DynamicRopePlanMode::DynamicNtk);
    sc.target_ctx = 16384u;
    CHECK(dynamic_rope_plan_compute(model, sc, budget).selected_mode ==
          DynamicRopePlanMode::Yarn);
  }
}

void test_model_agnostic_odd_dims_mla_and_kv_formats() {
  clear_all_strata_env();
  // Odd head_dim & odd rotary_dim + asymmetric value_head_dim (partial RoPE / MLA-like)
  DynamicRopePlanModelSpec m{};
  m.num_layers = 40u;
  m.num_kv_heads = 4u;
  m.head_dim = 191u;
  m.rotary_dim = 65u;       // 32 pairs + 1 odd tail
  m.value_head_dim = 127u;  // Asymmetric V head dim
  m.batch_size = 2u;
  m.original_ctx = 8192u;
  m.base_freq = 500000.0;
  m.kv_format = DynamicRopePlanKvFormat::Q8_0;

  DynamicRopePlanScalingSpec sc{};
  sc.mode = DynamicRopePlanMode::Yarn;
  sc.target_ctx = 32768u;
  auto b = make_rx7800xt_budget(4u);

  auto r = dynamic_rope_plan_compute(m, sc, b);
  CHECK(r.status == DynamicRopePlanStatus::Ok);
  CHECK(r.num_rotary_pairs == 32u);
  CHECK(r.rotary_even_dim == 64u);
  CHECK(r.has_odd_rotary_tail);
  CHECK(r.unrotated_dim == 191u - 64u);

  // Verify exact Q8_0 block rounding (34 bytes per 32-elem block)
  const std::uint64_t lhb = 40ULL * 4ULL * 2ULL;
  const std::uint64_t k_elems = lhb * 191ULL;
  const std::uint64_t v_elems = lhb * 127ULL;
  const std::uint64_t k_blocks = (k_elems + 31ULL) / 32ULL;
  const std::uint64_t v_blocks = (v_elems + 31ULL) / 32ULL;
  CHECK(r.kv_bytes_per_token == (k_blocks + v_blocks) * 34ULL);

  // Q4_0 check (18 bytes per 32-elem block)
  m.kv_format = DynamicRopePlanKvFormat::Q4_0;
  std::uint64_t q4_bpt = 0u;
  CHECK(dynamic_rope_plan_kv_bytes_per_token(m, q4_bpt) == DynamicRopePlanStatus::Ok);
  CHECK(q4_bpt == (k_blocks + v_blocks) * 18ULL);

  // rotary_dim == 2 edge case in Dynamic-NTK (avoids d - 2 == 0)
  DynamicRopePlanModelSpec tiny = make_gqa_model();
  tiny.head_dim = 3u;
  tiny.rotary_dim = 3u;  // 1 pair, rotary_even_dim = 2
  DynamicRopePlanScalingSpec ntk{};
  ntk.mode = DynamicRopePlanMode::DynamicNtk;
  ntk.target_ctx = 8192u;
  auto r_tiny = dynamic_rope_plan_compute(tiny, ntk, b);
  CHECK(r_tiny.status == DynamicRopePlanStatus::Ok);
  CHECK(r_tiny.num_rotary_pairs == 1u);
  CHECK(approx_eq(r_tiny.effective_freq_base, 20000.0, 1e-9));
}

void test_hardware_budgets_and_pinned_ddr5_cap() {
  clear_all_strata_env();
  // Heavy MHA model: 32 layers * 32 kv_heads * 128 dim * 2(K+V) * 2(F16) = 524,288 B/tok (512 KiB/tok)
  DynamicRopePlanModelSpec mha = make_gqa_model();
  mha.num_kv_heads = 32u;
  mha.original_ctx = 4096u;

  DynamicRopePlanScalingSpec sc{};
  sc.mode = DynamicRopePlanMode::Yarn;
  sc.target_ctx = 32768u;  // 32768 * 512 KiB = 16 GiB KV!

  // RTX 3060 (12 GiB) with 6 GiB weights -> cannot fit 16 GiB KV in VRAM
  DynamicRopePlanBudgetSpec b3060{};
  b3060.hw_profile = DynamicRopePlanHwProfile::Rtx306012G;
  b3060.model_weights_vram_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL;
  b3060.vram_headroom_bytes = 512ULL * 1024ULL * 1024ULL;
  auto r3060 = dynamic_rope_plan_compute(mha, sc, b3060);
  CHECK(r3060.status == DynamicRopePlanStatus::BudgetExceeded);
  CHECK(r3060.max_fitting_ctx == (5632ULL * 1024ULL * 1024ULL) / 524288ULL);

  // Enable clamping on RTX 3060 -> succeeds with clamped_by_budget=true
  b3060.clamp_target_ctx_to_budget = true;
  auto r3060_clamped = dynamic_rope_plan_compute(mha, sc, b3060);
  CHECK(r3060_clamped.status == DynamicRopePlanStatus::Ok);
  CHECK(r3060_clamped.clamped_by_budget);
  CHECK(r3060_clamped.effective_target_ctx == r3060_clamped.max_fitting_ctx);
  CHECK(r3060_clamped.fits_vram_only);

  // Dual-GPU (28 GiB) with 10 GiB weights + 512 MiB headroom -> 17.5 GiB VRAM KV fits 16 GiB!
  DynamicRopePlanBudgetSpec bdual{};
  bdual.hw_profile = DynamicRopePlanHwProfile::DualGpu28G;
  bdual.model_weights_vram_bytes = 10ULL * 1024ULL * 1024ULL * 1024ULL;
  bdual.vram_headroom_bytes = 512ULL * 1024ULL * 1024ULL;
  auto rdual = dynamic_rope_plan_compute(mha, sc, bdual);
  CHECK(rdual.status == DynamicRopePlanStatus::Ok);
  CHECK(rdual.fits_vram_only);
  CHECK(!rdual.uses_pinned_ddr5);
  CHECK(rdual.required_kv_bytes == 16ULL * 1024ULL * 1024ULL * 1024ULL);

  // RX 7800 XT (16 GiB) with 10 GiB weights + pinned DDR5 spill (requesting 64 GiB -> capped at 20 GiB!)
  DynamicRopePlanBudgetSpec brx = make_rx7800xt_budget(10u);
  brx.allow_pinned_ddr5_spill = true;
  brx.pinned_ddr5_budget_bytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;
  auto rrx = dynamic_rope_plan_compute(mha, sc, brx);
  CHECK(rrx.status == DynamicRopePlanStatus::Ok);
  CHECK(rrx.available_pinned_ddr5_bytes == sota_common::kHostPinnedSafeCapBytes);
  CHECK(!rrx.fits_vram_only);
  CHECK(rrx.uses_pinned_ddr5);
  CHECK(rrx.fits_budget);
}

void test_nan_inf_subnormal_and_overflow_safety() {
  clear_all_strata_env();
  auto model = make_gqa_model();
  auto budget = make_rx7800xt_budget(4u);
  DynamicRopePlanScalingSpec sc{};
  sc.mode = DynamicRopePlanMode::Yarn;
  sc.target_ctx = 8192u;

  // NaN / Inf / subnormal base_freq
  model.base_freq = std::numeric_limits<double>::quiet_NaN();
  CHECK(dynamic_rope_plan_compute(model, sc, budget).status ==
        DynamicRopePlanStatus::InvalidConfig);
  model.base_freq = std::numeric_limits<double>::infinity();
  CHECK(dynamic_rope_plan_compute(model, sc, budget).status ==
        DynamicRopePlanStatus::InvalidConfig);
  model.base_freq = std::numeric_limits<double>::denorm_min();
  CHECK(dynamic_rope_plan_compute(model, sc, budget).status ==
        DynamicRopePlanStatus::InvalidConfig);
  model.base_freq = 10000.0;

  // NaN / inverted YaRN beta bounds
  sc.beta_fast = std::numeric_limits<double>::quiet_NaN();
  CHECK(dynamic_rope_plan_compute(model, sc, budget).status ==
        DynamicRopePlanStatus::InvalidConfig);
  sc.beta_fast = 1.0;
  sc.beta_slow = 32.0;
  CHECK(dynamic_rope_plan_compute(model, sc, budget).status ==
        DynamicRopePlanStatus::InvalidConfig);

  // Integer overflow on target_ctx * kv_bytes_per_token
  sc.beta_fast = 32.0;
  sc.beta_slow = 1.0;
  sc.target_ctx = (std::numeric_limits<std::uint64_t>::max)();
  CHECK(dynamic_rope_plan_compute(model, sc, budget).status ==
        DynamicRopePlanStatus::NumericOverflow);

  // Out-of-bounds dim coeff & null buffer fill safety
  sc.target_ctx = 8192u;
  auto ok_plan = dynamic_rope_plan_compute(model, sc, budget);
  CHECK(ok_plan.status == DynamicRopePlanStatus::Ok);
  auto oob = dynamic_rope_plan_dim_coeff(ok_plan, 9999u);
  CHECK(oob.base_inv_freq == 0.0 && oob.effective_inv_freq == 0.0);
  CHECK(dynamic_rope_plan_fill_dim_coeffs(ok_plan, nullptr, 10u) == 0u);
}

void test_adversarial_enum_and_override_regressions() {
  clear_all_strata_env();
  auto model = make_gqa_model();
  auto budget = make_rx7800xt_budget(4u);
  DynamicRopePlanScalingSpec sc{};
  sc.mode = DynamicRopePlanMode::Yarn;
  sc.target_ctx = 8192u;

  // Invalid scaling.mode enum cast -> InvalidConfig (never Ok)
  auto bad_mode = sc;
  bad_mode.mode = static_cast<DynamicRopePlanMode>(99u);
  CHECK(dynamic_rope_plan_compute(model, bad_mode, budget).status ==
        DynamicRopePlanStatus::InvalidConfig);

  // Invalid kv_format enum cast -> InvalidConfig (not NumericOverflow)
  auto bad_fmt = model;
  bad_fmt.kv_format = static_cast<DynamicRopePlanKvFormat>(99u);
  std::uint64_t bpt = 123u;
  CHECK(dynamic_rope_plan_kv_bytes_per_token(bad_fmt, bpt) ==
        DynamicRopePlanStatus::InvalidConfig);
  CHECK(dynamic_rope_plan_compute(bad_fmt, sc, budget).status ==
        DynamicRopePlanStatus::InvalidConfig);

  // Invalid hw_profile enum cast -> InvalidConfig
  auto bad_hw = budget;
  bad_hw.hw_profile = static_cast<DynamicRopePlanHwProfile>(99u);
  CHECK(dynamic_rope_plan_compute(model, sc, bad_hw).status ==
        DynamicRopePlanStatus::InvalidConfig);

  // Subnormal / NaN / Inf attn_factor_override must be rejected (never zero out attn_factor)
  auto bad_ov = sc;
  bad_ov.attn_factor_override = std::numeric_limits<double>::denorm_min();
  CHECK(dynamic_rope_plan_compute(model, bad_ov, budget).status ==
        DynamicRopePlanStatus::InvalidConfig);
  bad_ov.attn_factor_override = std::numeric_limits<double>::quiet_NaN();
  CHECK(dynamic_rope_plan_compute(model, bad_ov, budget).status ==
        DynamicRopePlanStatus::InvalidConfig);
  bad_ov.attn_factor_override = std::numeric_limits<double>::infinity();
  CHECK(dynamic_rope_plan_compute(model, bad_ov, budget).status ==
        DynamicRopePlanStatus::InvalidConfig);

  // Malformed DynamicRopePlanResult in dim_coeff returns safe zeros
  auto ok_plan = dynamic_rope_plan_compute(model, sc, budget);
  CHECK(ok_plan.status == DynamicRopePlanStatus::Ok);
  auto forged = ok_plan;
  forged.selected_mode = static_cast<DynamicRopePlanMode>(99u);
  auto c_bad = dynamic_rope_plan_dim_coeff(forged, 0u);
  CHECK(c_bad.base_inv_freq == 0.0 && c_bad.effective_inv_freq == 0.0);

  auto forged_inf = ok_plan;
  forged_inf.corr_dim_high = std::numeric_limits<double>::infinity();
  auto c_inf = dynamic_rope_plan_dim_coeff(forged_inf, 1u);
  CHECK(std::isfinite(c_inf.interp_ramp) && std::isfinite(c_inf.effective_inv_freq));
}

}  // namespace

int main() {
  test_dynamic_env_toggle_and_invariants();
  test_fp8_and_ssd_spill_rejected();
  test_rope_modes_math_exact();
  test_model_agnostic_odd_dims_mla_and_kv_formats();
  test_hardware_budgets_and_pinned_ddr5_cap();
  test_nan_inf_subnormal_and_overflow_safety();
  test_adversarial_enum_and_override_regressions();

  if (g_failures != 0) {
    std::cerr << "FAILED with " << g_failures << " error(s).\n";
    return 1;
  }
  std::cout << "ALL dynamic_rope_ntk_yarn_planner tests PASSED.\n";
  return 0;
}

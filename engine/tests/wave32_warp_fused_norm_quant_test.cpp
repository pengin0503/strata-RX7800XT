// engine/tests/wave32_warp_fused_norm_quant_test.cpp
//
// Pack 27 Lane 9 — Wave 9 Novel Hybrid #19:
// Standalone C++20 unit test suite for Wave32/Warp32/Zen5 Fused RMSNorm +
// Per-Group Q8_1 / SymmetricInt8 Activation Quantization Planner & Host Kernel.

#include "strata/core/wave32_warp_fused_norm_quant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace strata::core;

int g_tests_passed = 0;

void fail(const char* expr, int line) {
  std::fprintf(stderr, "FAIL at line %d: %s\n", line, expr);
  std::exit(1);
}

#define CHECK(expr)                \
  do {                             \
    if (!(expr)) {                 \
      fail(#expr, __LINE__);       \
    }                              \
  } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
  _putenv_s(name, value ? value : "");
#else
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
#endif
}

void clear_all_relevant_env() {
  set_env_var(kWave32FusedNormQuantEnvVar, nullptr);
  set_env_var("STRATA_HC_Q8", nullptr);
  set_env_var("STRATA_KV_FP8", nullptr);
  set_env_var("STRATA_ALLOW_SSD_KV_SPILL", nullptr);
  set_env_var("STRATA_ZERO_SSD_PASS", nullptr);
  set_env_var("STRATA_GDN_LINEAR_ONLY", nullptr);
}

void test_dynamic_env_toggle() {
  clear_all_relevant_env();
  CHECK(!wave32_fused_norm_quant_enabled());

  set_env_var(kWave32FusedNormQuantEnvVar, "1");
  CHECK(wave32_fused_norm_quant_enabled());

  set_env_var(kWave32FusedNormQuantEnvVar, "0");
  CHECK(!wave32_fused_norm_quant_enabled());

  set_env_var(kWave32FusedNormQuantEnvVar, "  TRUE ");
  CHECK(wave32_fused_norm_quant_enabled());

  set_env_var(kWave32FusedNormQuantEnvVar, "off");
  CHECK(!wave32_fused_norm_quant_enabled());

  set_env_var(kWave32FusedNormQuantEnvVar, "yes");
  CHECK(wave32_fused_norm_quant_enabled());

  clear_all_relevant_env();
  CHECK(!wave32_fused_norm_quant_enabled());
  ++g_tests_passed;
}

void test_fail_closed_invariants() {
  clear_all_relevant_env();
  set_env_var(kWave32FusedNormQuantEnvVar, "1");
  CHECK(wave32_fused_norm_quant_enabled());

  const std::vector<float> dummy_in(64u, 1.0f);
  Wave32FusedNormQuantRequest req{};
  req.hidden_dim = 4096u;
  req.group_size = 32u;
  req.batch_tokens = 1u;
  req.require_env_enabled = false;

  // 1. STRATA_HC_Q8=1 must fail closed.
  set_env_var("STRATA_HC_Q8", "1");
  CHECK(!wave32_fused_norm_quant_enabled());
  auto p1 = Wave32FusedNormQuantBuildPlan(req);
  CHECK(!p1.can_fuse);
  CHECK(p1.fallback_reason == Wave32FusedNormQuantFallbackReason::InvariantViolation);
  auto r1 = Wave32FusedNormQuantExecuteHostRow(dummy_in.data(), nullptr, 64u, 32u);
  CHECK(!r1.ok);
  CHECK(r1.fallback_reason == Wave32FusedNormQuantFallbackReason::InvariantViolation);
  set_env_var("STRATA_HC_Q8", nullptr);

  // 2. STRATA_KV_FP8=1 must fail closed.
  set_env_var("STRATA_KV_FP8", "1");
  CHECK(!wave32_fused_norm_quant_enabled());
  auto p2 = Wave32FusedNormQuantBuildPlan(req);
  CHECK(!p2.can_fuse);
  CHECK(p2.fallback_reason == Wave32FusedNormQuantFallbackReason::InvariantViolation);
  set_env_var("STRATA_KV_FP8", nullptr);

  // 3. 0-SSD PASS violation (STRATA_ZERO_SSD_PASS=0 or STRATA_ALLOW_SSD_KV_SPILL=1).
  set_env_var("STRATA_ZERO_SSD_PASS", "0");
  CHECK(!wave32_fused_norm_quant_enabled());
  auto p3 = Wave32FusedNormQuantBuildPlan(req);
  CHECK(!p3.can_fuse);
  CHECK(p3.fallback_reason == Wave32FusedNormQuantFallbackReason::InvariantViolation);
  set_env_var("STRATA_ZERO_SSD_PASS", nullptr);

  set_env_var("STRATA_ALLOW_SSD_KV_SPILL", "1");
  CHECK(!wave32_fused_norm_quant_enabled());
  auto p4 = Wave32FusedNormQuantBuildPlan(req);
  CHECK(!p4.can_fuse);
  CHECK(p4.fallback_reason == Wave32FusedNormQuantFallbackReason::InvariantViolation);
  set_env_var("STRATA_ALLOW_SSD_KV_SPILL", nullptr);

  // Recovery once invariants are restored.
  CHECK(wave32_fused_norm_quant_enabled());
  auto p_ok = Wave32FusedNormQuantBuildPlan(req);
  CHECK(p_ok.can_fuse);
  clear_all_relevant_env();
  ++g_tests_passed;
}

void test_hardware_targets_rx7800xt_rtx3060_zen5() {
  clear_all_relevant_env();
  set_env_var(kWave32FusedNormQuantEnvVar, "1");

  // 1. AMD RX 7800 XT (gfx1101) — hidden_dim=4096, FP16, Q8_1, batch=16
  {
    Wave32FusedNormQuantRequest req{};
    req.target = Wave32FusedNormQuantTarget::Rx7800XtGfx1101;
    req.hidden_dim = 4096u;
    req.group_size = 32u;
    req.batch_tokens = 16u;
    req.input_dtype = Wave32FusedNormQuantInputDtype::Fp16;
    req.quant_format = Wave32FusedNormQuantFormat::Q8_1;
    const auto plan = Wave32FusedNormQuantBuildPlan(req);

    CHECK(plan.can_fuse);
    CHECK(plan.reduce_kind == Wave32FusedNormQuantReduceKind::Rdna3DppRowShfl);
    CHECK(plan.lanes_per_wave == 32u);
    CHECK(plan.dpp_or_shfl_steps == 5u);
    CHECK(plan.vec_width_elems == 8u);  // half8
    CHECK(plan.waves_per_block == 8u);
    CHECK(plan.threads_per_block == 256u);
    CHECK(plan.grid_blocks == 16u);
    CHECK(plan.stages_norm_in_shared);  // 16 KiB + 32B <= 48 KiB soft LDS
    CHECK(plan.shared_mem_bytes <= sota_common::kRx7800XtLdsBytes);
    CHECK(plan.uses_zero_lds_intra_wave);
    CHECK(plan.bandwidth_reduction_ratio > 2.0);
  }

  // 2. NVIDIA RTX 3060 (sm_86) — hidden_dim=4096, FP32, SymmetricInt8, batch=1
  {
    Wave32FusedNormQuantRequest req{};
    req.target = Wave32FusedNormQuantTarget::Rtx3060Sm86;
    req.hidden_dim = 4096u;
    req.group_size = 64u;
    req.batch_tokens = 1u;
    req.input_dtype = Wave32FusedNormQuantInputDtype::Fp32;
    req.quant_format = Wave32FusedNormQuantFormat::SymmetricInt8;
    const auto plan = Wave32FusedNormQuantBuildPlan(req);

    CHECK(plan.can_fuse);
    CHECK(plan.reduce_kind == Wave32FusedNormQuantReduceKind::CudaWarpShflXor);
    CHECK(plan.lanes_per_wave == 32u);
    CHECK(plan.dpp_or_shfl_steps == 5u);
    CHECK(plan.vec_width_elems == 4u);  // float4
    CHECK(plan.stages_norm_in_shared);  // 16 KiB <= 32 KiB soft SMEM
    CHECK(plan.shared_mem_bytes <= sota_common::kRtx3060SmemBytes);
    CHECK(plan.bandwidth_reduction_ratio > 1.8);
  }

  // 3. Staging boundary: hidden_dim=10240 (40 KiB FP32) stages on RX 7800 XT (48 KiB soft),
  //    but streams without full row staging on RTX 3060 (32 KiB soft).
  {
    Wave32FusedNormQuantRequest req{};
    req.hidden_dim = 10240u;
    req.group_size = 128u;
    req.batch_tokens = 2u;

    req.target = Wave32FusedNormQuantTarget::Rx7800XtGfx1101;
    const auto amd_plan = Wave32FusedNormQuantBuildPlan(req);
    CHECK(amd_plan.can_fuse);
    CHECK(amd_plan.stages_norm_in_shared);
    CHECK(amd_plan.shared_mem_bytes <= sota_common::kRx7800XtLdsBytes);

    req.target = Wave32FusedNormQuantTarget::Rtx3060Sm86;
    const auto nv_plan = Wave32FusedNormQuantBuildPlan(req);
    CHECK(nv_plan.can_fuse);
    CHECK(!nv_plan.stages_norm_in_shared);
    CHECK(nv_plan.shared_mem_bytes == nv_plan.inter_wave_scratch_bytes);
    CHECK(nv_plan.shared_mem_bytes <= sota_common::kRtx3060SmemBytes);
  }

  // 4. Ryzen 7 9700X (Zen 5 AVX-512) — 64B cache line, 8 cores
  {
    Wave32FusedNormQuantRequest req{};
    req.target = Wave32FusedNormQuantTarget::Zen5Avx512;
    req.hidden_dim = 4096u;
    req.group_size = 32u;
    req.batch_tokens = 32u;
    req.input_dtype = Wave32FusedNormQuantInputDtype::Fp32;
    req.input_align_bytes = 64u;
    const auto plan = Wave32FusedNormQuantBuildPlan(req);

    CHECK(plan.can_fuse);
    CHECK(plan.reduce_kind == Wave32FusedNormQuantReduceKind::Zen5Avx512Horizontal);
    CHECK(plan.lanes_per_wave == 16u);
    CHECK(plan.dpp_or_shfl_steps == 4u);
    CHECK(plan.vec_width_elems == 16u);  // 64B ZMM FP32
    CHECK(plan.grid_blocks == sota_common::kZen5PhysicalCores);
    CHECK(plan.shared_mem_bytes == 0u);
    CHECK(!plan.stages_norm_in_shared);
    CHECK(plan.bandwidth_reduction_ratio > 2.0);
  }

  clear_all_relevant_env();
  ++g_tests_passed;
}

void test_model_agnostic_sweep() {
  clear_all_relevant_env();
  set_env_var(kWave32FusedNormQuantEnvVar, "1");

  const std::uint32_t dims[] = {128u, 256u, 768u, 1536u, 2048u, 3072u, 3584u,
                                4096u, 5120u, 6144u, 8192u, 12288u, 16384u};
  const std::uint32_t groups[] = {32u, 64u, 128u};
  const Wave32FusedNormQuantTarget targets[] = {
      Wave32FusedNormQuantTarget::Rx7800XtGfx1101,
      Wave32FusedNormQuantTarget::Rtx3060Sm86,
      Wave32FusedNormQuantTarget::Zen5Avx512};

  for (auto t : targets) {
    const auto hw = Wave32FusedNormQuantGetHwSpec(t);
    for (auto d : dims) {
      for (auto g : groups) {
        if ((d % g) != 0u) continue;
        Wave32FusedNormQuantRequest req{};
        req.target = t;
        req.hidden_dim = d;
        req.group_size = g;
        req.batch_tokens = 8u;
        req.input_dtype = Wave32FusedNormQuantInputDtype::Bf16;
        const auto plan = Wave32FusedNormQuantBuildPlan(req);

        CHECK(plan.can_fuse);
        CHECK(plan.groups_per_row == d / g);
        CHECK(plan.shared_mem_bytes <= hw.shared_mem_cap_bytes);
        CHECK(plan.threads_per_block <= hw.max_threads_per_block);
        CHECK(plan.saved_vram_bytes ==
              static_cast<std::uint64_t>(req.batch_tokens) * d * 2u * 2u);
        CHECK(plan.unfused_vram_bytes == plan.fused_vram_bytes + plan.saved_vram_bytes);
        CHECK(plan.bandwidth_reduction_ratio > 1.7);
      }
    }
  }

  clear_all_relevant_env();
  ++g_tests_passed;
}

void test_safe_fallbacks_and_alignment() {
  clear_all_relevant_env();

  // Env disabled fallback
  {
    Wave32FusedNormQuantRequest req{};
    req.require_env_enabled = true;
    const auto plan = Wave32FusedNormQuantBuildPlan(req);
    CHECK(!plan.can_fuse);
    CHECK(plan.fallback_reason == Wave32FusedNormQuantFallbackReason::EnvDisabled);
    CHECK(plan.bandwidth_reduction_ratio == 1.0);
  }

  set_env_var(kWave32FusedNormQuantEnvVar, "1");

  // Zero dimensions
  {
    Wave32FusedNormQuantRequest req{};
    req.hidden_dim = 0u;
    const auto plan = Wave32FusedNormQuantBuildPlan(req);
    CHECK(!plan.can_fuse);
    CHECK(plan.fallback_reason == Wave32FusedNormQuantFallbackReason::InvalidDimensions);
  }

  // Unsupported group size
  {
    Wave32FusedNormQuantRequest req{};
    req.hidden_dim = 4096u;
    req.group_size = 48u;
    const auto plan = Wave32FusedNormQuantBuildPlan(req);
    CHECK(!plan.can_fuse);
    CHECK(plan.fallback_reason == Wave32FusedNormQuantFallbackReason::UnsupportedGroupSize);
  }

  // Hidden dim not divisible by group size
  {
    Wave32FusedNormQuantRequest req{};
    req.hidden_dim = 4100u;
    req.group_size = 32u;
    const auto plan = Wave32FusedNormQuantBuildPlan(req);
    CHECK(!plan.can_fuse);
    CHECK(plan.fallback_reason ==
          Wave32FusedNormQuantFallbackReason::HiddenDimNotDivisibleByGroup);
  }

  // Misaligned buffer
  {
    Wave32FusedNormQuantRequest req{};
    req.hidden_dim = 4096u;
    req.group_size = 32u;
    req.input_dtype = Wave32FusedNormQuantInputDtype::Fp16;
    req.input_align_bytes = 1u;
    const auto plan = Wave32FusedNormQuantBuildPlan(req);
    CHECK(!plan.can_fuse);
    CHECK(plan.fallback_reason == Wave32FusedNormQuantFallbackReason::MisalignedBuffer);
  }

  // Graceful vector width narrowing when 8B-aligned instead of 16B-aligned
  {
    Wave32FusedNormQuantRequest req{};
    req.hidden_dim = 4096u;
    req.group_size = 32u;
    req.input_dtype = Wave32FusedNormQuantInputDtype::Fp16;
    req.input_align_bytes = 8u;
    const auto plan = Wave32FusedNormQuantBuildPlan(req);
    CHECK(plan.can_fuse);
    CHECK(plan.vec_width_elems == 4u);  // half4
  }

  // Disallowed quant format enum cast
  {
    Wave32FusedNormQuantRequest req{};
    req.quant_format = static_cast<Wave32FusedNormQuantFormat>(99u);
    const auto plan = Wave32FusedNormQuantBuildPlan(req);
    CHECK(!plan.can_fuse);
    CHECK(plan.fallback_reason ==
          Wave32FusedNormQuantFallbackReason::DisallowedQuantFormat);
  }

  // Single-wave zero-LDS inter-wave scratch check (small hidden_dim=256, half8 -> 32 packets -> 1 wave)
  {
    Wave32FusedNormQuantRequest req{};
    req.target = Wave32FusedNormQuantTarget::Rx7800XtGfx1101;
    req.hidden_dim = 256u;
    req.group_size = 32u;
    req.input_dtype = Wave32FusedNormQuantInputDtype::Fp16;
    const auto plan = Wave32FusedNormQuantBuildPlan(req);
    CHECK(plan.can_fuse);
    CHECK(plan.waves_per_block == 1u);
    CHECK(plan.inter_wave_scratch_bytes == 0u);
  }

  clear_all_relevant_env();
  ++g_tests_passed;
}

void test_host_fused_rmsnorm_q8_1_numerical_accuracy() {
  clear_all_relevant_env();

  const std::size_t hidden_dim = 256u;
  const float eps = 1e-5f;
  std::vector<float> x(hidden_dim, 0.0f);
  std::vector<float> w(hidden_dim, 1.0f);
  for (std::size_t i = 0; i < hidden_dim; ++i) {
    const float angle = static_cast<float>(i) * 0.173f;
    x[i] = std::sin(angle) * 3.5f + std::cos(angle * 0.5f) * 1.25f;
    w[i] = 0.75f + 0.5f * std::sin(static_cast<float>(i) * 0.091f);
  }

  // Independent unfused FP64 reference RMSNorm.
  double sum_sq = 0.0;
  for (float v : x) sum_sq += static_cast<double>(v) * static_cast<double>(v);
  const double ref_rms_inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(hidden_dim) + eps);
  std::vector<float> ref_norm(hidden_dim, 0.0f);
  for (std::size_t i = 0; i < hidden_dim; ++i) {
    ref_norm[i] = static_cast<float>(static_cast<double>(x[i]) * ref_rms_inv * w[i]);
  }

  for (std::uint32_t gs : {32u, 64u, 128u}) {
    const auto q8 = Wave32FusedNormQuantExecuteHostRow(
        x.data(), w.data(), hidden_dim, gs, eps, Wave32FusedNormQuantFormat::Q8_1);
    CHECK(q8.ok);
    CHECK(!q8.had_non_finite);
    CHECK(q8.quants.size() == hidden_dim);
    CHECK(q8.group_scales.size() == hidden_dim / gs);
    CHECK(q8.group_sums.size() == hidden_dim / gs);
    CHECK(std::fabs(q8.rms_inv - static_cast<float>(ref_rms_inv)) < 1e-6f);

    const auto deq = Wave32FusedNormQuantDequantizeHostRow(q8);
    CHECK(deq.size() == hidden_dim);

    double dot = 0.0;
    double n_ref = 0.0;
    double n_deq = 0.0;
    for (std::size_t i = 0; i < hidden_dim; ++i) {
      const std::size_t g = i / gs;
      const float err = std::fabs(deq[i] - ref_norm[i]);
      CHECK(err <= 0.5f * q8.group_scales[g] + 1e-5f);
      dot += static_cast<double>(ref_norm[i]) * static_cast<double>(deq[i]);
      n_ref += static_cast<double>(ref_norm[i]) * static_cast<double>(ref_norm[i]);
      n_deq += static_cast<double>(deq[i]) * static_cast<double>(deq[i]);
    }
    const double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_deq));
    CHECK(cos_sim > 0.9999);

    // Verify Q8_1 group sum metadata exactness: s = d * sum(q_i)
    for (std::size_t g = 0; g < hidden_dim / gs; ++g) {
      std::int32_t qsum = 0;
      for (std::uint32_t j = 0; j < gs; ++j) {
        qsum += q8.quants[g * gs + j];
      }
      const float expected_s = q8.group_scales[g] * static_cast<float>(qsum);
      CHECK(std::fabs(q8.group_sums[g] - expected_s) < 1e-5f);
    }

    // SymmetricInt8 mode leaves group_sums == 0.0f
    const auto sym = Wave32FusedNormQuantExecuteHostRow(
        x.data(), w.data(), hidden_dim, gs, eps, Wave32FusedNormQuantFormat::SymmetricInt8);
    CHECK(sym.ok);
    for (float s : sym.group_sums) CHECK(s == 0.0f);
  }

  ++g_tests_passed;
}

void test_host_kernel_edge_cases() {
  clear_all_relevant_env();

  // All-zero input + nullptr weight (unit gamma)
  {
    const std::vector<float> zeros(64u, 0.0f);
    const auto res = Wave32FusedNormQuantExecuteHostRow(zeros.data(), nullptr, 64u, 32u);
    CHECK(res.ok);
    CHECK(!res.had_non_finite);
    CHECK(std::isfinite(res.rms_inv) && res.rms_inv > 0.0f);
    for (auto q : res.quants) CHECK(q == 0);
    for (auto d : res.group_scales) CHECK(d == 0.0f);
    for (auto s : res.group_sums) CHECK(s == 0.0f);
  }

  // NaN / +Inf / -Inf / subnormal sanitization
  {
    std::vector<float> dirty(64u, 1.0f);
    dirty[0] = std::numeric_limits<float>::quiet_NaN();
    dirty[1] = std::numeric_limits<float>::infinity();
    dirty[2] = -std::numeric_limits<float>::infinity();
    dirty[3] = std::numeric_limits<float>::denorm_min();
    const auto res = Wave32FusedNormQuantExecuteHostRow(dirty.data(), nullptr, 64u, 32u);
    CHECK(res.ok);
    CHECK(res.had_non_finite);
    CHECK(std::isfinite(res.rms_inv));
    CHECK(res.quants[0] == 0);
    CHECK(res.quants[1] == 0);
    CHECK(res.quants[2] == 0);
    CHECK(res.quants[3] == 0);
    for (auto d : res.group_scales) CHECK(std::isfinite(d));
    for (auto s : res.group_sums) CHECK(std::isfinite(s));
  }

  // Non-divisible hidden_dim fails closed
  {
    const std::vector<float> odd(50u, 1.0f);
    const auto res = Wave32FusedNormQuantExecuteHostRow(odd.data(), nullptr, 50u, 32u);
    CHECK(!res.ok);
    CHECK(res.fallback_reason ==
          Wave32FusedNormQuantFallbackReason::HiddenDimNotDivisibleByGroup);
  }

  ++g_tests_passed;
}

void test_adversarial_regressions() {
  clear_all_relevant_env();
  set_env_var(kWave32FusedNormQuantEnvVar, "1");

  // Unvalidated target and input_dtype enum casts fail closed
  {
    Wave32FusedNormQuantRequest req{};
    req.target = static_cast<Wave32FusedNormQuantTarget>(99u);
    const auto p = Wave32FusedNormQuantBuildPlan(req);
    CHECK(!p.can_fuse);
    CHECK(p.fallback_reason == Wave32FusedNormQuantFallbackReason::InvalidDimensions);
  }
  {
    Wave32FusedNormQuantRequest req{};
    req.input_dtype = static_cast<Wave32FusedNormQuantInputDtype>(99u);
    const auto p = Wave32FusedNormQuantBuildPlan(req);
    CHECK(!p.can_fuse);
    CHECK(p.fallback_reason == Wave32FusedNormQuantFallbackReason::DisallowedQuantFormat);
  }

  // Alignment divisibility checks (6B align cannot use 4B/8B vec width; 3B or 6B output fails)
  {
    Wave32FusedNormQuantRequest req{};
    req.input_dtype = Wave32FusedNormQuantInputDtype::Fp16;
    req.input_align_bytes = 6u;
    const auto p = Wave32FusedNormQuantBuildPlan(req);
    CHECK(p.can_fuse);
    CHECK(p.vec_width_elems == 1u);

    req.input_align_bytes = 3u;
    const auto p2 = Wave32FusedNormQuantBuildPlan(req);
    CHECK(!p2.can_fuse);
    CHECK(p2.fallback_reason == Wave32FusedNormQuantFallbackReason::MisalignedBuffer);

    req.input_align_bytes = 16u;
    req.output_align_bytes = 6u;
    const auto p3 = Wave32FusedNormQuantBuildPlan(req);
    CHECK(!p3.can_fuse);
    CHECK(p3.fallback_reason == Wave32FusedNormQuantFallbackReason::MisalignedBuffer);
  }

  // Subnormal scale regression: absmax = 1e-37f -> scale = absmax/127 is subnormal;
  // must NOT produce inv_scale=+Inf or std::lround(NaN) UB!
  {
    std::vector<float> tiny(64u, 0.0f);
    std::vector<float> tiny_w(64u, 1e-37f);
    tiny[0] = 1.0f;
    const auto res = Wave32FusedNormQuantExecuteHostRow(
        tiny.data(), tiny_w.data(), 64u, 32u, std::numeric_limits<float>::denorm_min());
    CHECK(res.ok);
    CHECK(std::isfinite(res.rms_inv));
    for (float s : res.group_scales) CHECK(std::isfinite(s));
    for (float gs : res.group_sums) CHECK(std::isfinite(gs));
    for (std::size_t i = 1u; i < 64u; ++i) CHECK(res.quants[i] == 0);
  }

  // Dequantize OOB protection when group_scales is truncated or quants not divisible
  {
    Wave32FusedNormQuantRowResult bad{};
    bad.ok = true;
    bad.group_size = 32u;
    bad.quants.assign(64u, 1);
    bad.group_scales.clear();  // Truncated!
    CHECK(Wave32FusedNormQuantDequantizeHostRow(bad).empty());

    bad.group_scales.assign(2u, 1.0f);
    bad.quants.assign(50u, 1);  // Not divisible by 32!
    CHECK(Wave32FusedNormQuantDequantizeHostRow(bad).empty());
  }

  clear_all_relevant_env();
  ++g_tests_passed;
}

}  // namespace

int main() {
  test_dynamic_env_toggle();
  test_fail_closed_invariants();
  test_hardware_targets_rx7800xt_rtx3060_zen5();
  test_model_agnostic_sweep();
  test_safe_fallbacks_and_alignment();
  test_host_fused_rmsnorm_q8_1_numerical_accuracy();
  test_host_kernel_edge_cases();
  test_adversarial_regressions();

  std::printf("ALL %d wave32_warp_fused_norm_quant tests PASSED.\n", g_tests_passed);
  return 0;
}

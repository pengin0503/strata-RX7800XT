#include "strata/kernels/r21_gdn_state_vgpr_fusion.hpp"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::r21;

struct TestCaseSpec {
  std::uint32_t num_heads;
  std::uint32_t d_k;
  std::uint32_t d_v;
  std::uint32_t window_steps;
  std::uint32_t accepted_steps;
  std::uint32_t seed;
};

bool run_parity_case(const TestCaseSpec& tc) {
  std::mt19937 rng(tc.seed);
  std::uniform_real_distribution<float> vec_dist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> log_decay_dist(-1.2f, -0.02f);
  std::uniform_real_distribution<float> beta_logit_dist(-2.5f, 2.5f);

  const GdnWindowShape shape{
      tc.num_heads, tc.d_k, tc.d_v, tc.window_steps, tc.accepted_steps};

  const std::size_t qk_size =
      static_cast<std::size_t>(tc.window_steps) * tc.num_heads * tc.d_k;
  const std::size_t v_size =
      static_cast<std::size_t>(tc.window_steps) * tc.num_heads * tc.d_v;
  const std::size_t gate_size = static_cast<std::size_t>(tc.window_steps) * tc.num_heads;
  const std::size_t state_size =
      static_cast<std::size_t>(tc.num_heads) * tc.d_k * tc.d_v;

  std::vector<float> q(qk_size);
  std::vector<float> k(qk_size);
  std::vector<float> v(v_size);
  std::vector<float> log_decay(gate_size);
  std::vector<float> beta_logit(gate_size);
  std::vector<float> s0(state_size);

  for (float& x : q) x = vec_dist(rng);
  for (float& x : k) x = vec_dist(rng);
  for (float& x : v) x = vec_dist(rng);
  for (float& x : log_decay) x = log_decay_dist(rng);
  for (float& x : beta_logit) x = beta_logit_dist(rng);
  for (float& x : s0) x = vec_dist(rng);

  // Normalize k vectors per (t, h) to reflect realistic GDN recurrence scaling.
  for (std::uint32_t t = 0U; t < tc.window_steps; ++t) {
    for (std::uint32_t h = 0U; h < tc.num_heads; ++h) {
      const std::size_t base =
          (static_cast<std::size_t>(t) * tc.num_heads + h) * tc.d_k;
      float norm_sq = 0.0f;
      for (std::uint32_t i = 0U; i < tc.d_k; ++i) {
        norm_sq += k[base + i] * k[base + i];
      }
      const float inv_norm = 1.0f / std::sqrt(norm_sq + 1e-6f);
      for (std::uint32_t i = 0U; i < tc.d_k; ++i) {
        k[base + i] *= inv_norm;
      }
    }
  }

  const GdnWindowInputs inputs{q, k, v, log_decay, beta_logit};

  std::vector<float> ref_state(state_size, 0.0f);
  std::vector<float> ref_y(v_size, 0.0f);
  const GdnFusionMetrics ref_metrics =
      run_gdn_window_unfused_reference(shape, inputs, s0, ref_state, ref_y);

  // 1) Verify default-OFF config delegates cleanly to unfused reference.
  const GdnStateVgprFuser default_off_fuser{};
  if (default_off_fuser.config().enabled) {
    std::cerr << "FAIL: Default config must be OFF.\n";
    return false;
  }
  std::vector<float> off_state(state_size, 0.0f);
  std::vector<float> off_y(v_size, 0.0f);
  const GdnFusionMetrics off_metrics =
      default_off_fuser.execute(shape, inputs, s0, off_state, off_y);
  if (off_metrics.used_vgpr_fusion || !is_bit_exact_fp32(ref_state, off_state) ||
      !is_bit_exact_fp32(ref_y, off_y)) {
    std::cerr << "FAIL: Default-OFF path diverged from reference.\n";
    return false;
  }

  // 2) Verify opt-in fused VGPR path achieves bit-exact FP32 parity.
  GdnStateVgprFusionConfig opt_in{};
  opt_in.enabled = true;
  opt_in.precompute_step_gates = true;
  const GdnStateVgprFuser fuser(opt_in);

  std::vector<float> fused_state(state_size, 0.0f);
  std::vector<float> fused_y(v_size, 0.0f);
  const GdnFusionMetrics fused_metrics =
      fuser.execute(shape, inputs, s0, fused_state, fused_y);

  if (!fused_metrics.used_vgpr_fusion) {
    std::cerr << "FAIL: Opt-in fuser did not execute VGPR fusion path.\n";
    return false;
  }
  if (!is_bit_exact_fp32(ref_state, fused_state)) {
    std::cerr << "FAIL: Bit-exact state mismatch for T=" << tc.window_steps
              << " accepted=" << tc.accepted_steps << "\n";
    return false;
  }
  if (!is_bit_exact_fp32(ref_y, fused_y)) {
    std::cerr << "FAIL: Bit-exact y_out mismatch for T=" << tc.window_steps
              << " accepted=" << tc.accepted_steps << "\n";
    return false;
  }

  // 3) Verify exact DRAM byte and transcendental op accounting.
  const std::uint64_t state_bytes = static_cast<std::uint64_t>(state_size) * sizeof(float);
  const std::uint64_t expected_eliminated_bytes =
      2ULL * static_cast<std::uint64_t>(tc.window_steps - 1U) * state_bytes;
  const std::uint64_t expected_eliminated_ops =
      static_cast<std::uint64_t>(tc.window_steps) * tc.num_heads * (tc.d_v - 1U);

  if (fused_metrics.dram_state_read_bytes != state_bytes ||
      fused_metrics.dram_state_write_bytes != state_bytes ||
      fused_metrics.eliminated_dram_bytes != expected_eliminated_bytes) {
    std::cerr << "FAIL: DRAM byte accounting mismatch for T=" << tc.window_steps << "\n";
    return false;
  }
  if (fused_metrics.eliminated_exp_ops != expected_eliminated_ops ||
      fused_metrics.eliminated_sigmoid_ops != expected_eliminated_ops ||
      ref_metrics.exp_ops_executed !=
          fused_metrics.exp_ops_executed + fused_metrics.eliminated_exp_ops) {
    std::cerr << "FAIL: exp/sigmoid op accounting mismatch for T=" << tc.window_steps << "\n";
    return false;
  }

  // 4) When accepted == 0, verify S_commit is bit-exact with S_0.
  if (tc.accepted_steps == 0U && !is_bit_exact_fp32(s0, fused_state)) {
    std::cerr << "FAIL: Zero-accept rollback did not preserve S_0.\n";
    return false;
  }

  std::cout << "[PASS] T=" << tc.window_steps << " accepted=" << tc.accepted_steps
            << " (H=" << tc.num_heads << ", dk=" << tc.d_k << ", dv=" << tc.d_v << ")"
            << " | Bit-exact FP32 (0 ULP, Delta-KLD=0.0)"
            << " | Eliminated DRAM=" << fused_metrics.eliminated_dram_bytes << " B"
            << " | Eliminated exp=" << fused_metrics.eliminated_exp_ops
            << " | Eliminated sigmoid=" << fused_metrics.eliminated_sigmoid_ops << "\n";
  return true;
}

}  // namespace

int main() {
  static_assert(alignof(GdnStepGateCacheLds) == 16U);
  static_assert(alignof(GdnStateColumnTileLds) == 16U);

  const std::vector<TestCaseSpec> cases = {
      // T = 1 (single-step decode, full accept + zero-accept rollback)
      {8U, 128U, 128U, 1U, 1U, 101U},
      {8U, 128U, 128U, 1U, 0U, 102U},
      // T = 3 (speculative window, full accept + partial-accept rollback)
      {8U, 128U, 128U, 3U, 3U, 201U},
      {8U, 128U, 128U, 3U, 1U, 202U},
      {8U, 128U, 128U, 3U, 2U, 203U},
      // T = 4 (speculative window, full accept + partial-accept rollback)
      {8U, 128U, 128U, 4U, 4U, 301U},
      {8U, 128U, 128U, 4U, 2U, 302U},
      {8U, 128U, 128U, 4U, 0U, 303U},
      // T = 6 (max speculative window, full accept + partial-accept rollback)
      {8U, 128U, 128U, 6U, 6U, 401U},
      {8U, 128U, 128U, 6U, 3U, 402U},
      {8U, 128U, 128U, 6U, 1U, 403U},
  };

  for (const auto& tc : cases) {
    if (!run_parity_case(tc)) {
      return 1;
    }
  }

  std::cout << "\n=== 30-Layer GDN Model Projection (H=32, dk=128, dv=128, FP32 state=60 MiB) ===\n";
  for (const std::uint32_t t : {1U, 3U, 4U, 6U}) {
    const GdnFusionMetrics proj = GdnStateVgprFuser::project_model_savings(
        kDefaultGdnLayers, kDefaultGdnHeads, kDefaultHeadDimK, kDefaultHeadDimV, t, t);
    const double base_mib =
        static_cast<double>(proj.baseline_dram_state_read_bytes +
                            proj.baseline_dram_state_write_bytes) /
        (1024.0 * 1024.0);
    const double fused_mib =
        static_cast<double>(proj.dram_state_read_bytes + proj.dram_state_write_bytes) /
        (1024.0 * 1024.0);
    const double saved_mib =
        static_cast<double>(proj.eliminated_dram_bytes) / (1024.0 * 1024.0);
    std::cout << std::fixed << std::setprecision(1)
              << "T=" << t << ": DRAM " << base_mib << " MiB -> " << fused_mib
              << " MiB (saved " << saved_mib << " MiB) | exp/sigmoid each "
              << proj.baseline_exp_ops << " -> " << proj.exp_ops_executed << " (saved "
              << proj.eliminated_exp_ops << ")\n";
  }

  std::cout << "\nALL R21 LANE 01 GDN STATE VGPR FUSION TESTS PASSED.\n";
  return 0;
}

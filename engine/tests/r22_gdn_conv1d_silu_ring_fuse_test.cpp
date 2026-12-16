#include "strata/kernels/r22_gdn_conv1d_silu_ring_fuse.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace strata::kernels::r22;

void require(bool cond, const char* msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

std::uint32_t ulp_diff_fp32(float a, float b) noexcept {
  const std::uint32_t ua = std::bit_cast<std::uint32_t>(a);
  const std::uint32_t ub = std::bit_cast<std::uint32_t>(b);
  if (ua == ub) {
    return 0U;
  }
  const auto to_ordered = [](std::uint32_t u) noexcept -> std::uint32_t {
    return (u & 0x80000000U) ? (~u) : (u | 0x80000000U);
  };
  const std::uint32_t oa = to_ordered(ua);
  const std::uint32_t ob = to_ordered(ub);
  return (oa > ob) ? (oa - ob) : (ob - oa);
}

std::uint32_t verify_bit_exact(std::span<const float> ref,
                               std::span<const float> test,
                               std::uint64_t& elements_checked) {
  require(ref.size() == test.size(), "Span size mismatch during bit-exact check.");
  std::uint32_t max_ulp = 0U;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const std::uint32_t u = ulp_diff_fp32(ref[i], test[i]);
    if (u > max_ulp) {
      max_ulp = u;
    }
    require(std::bit_cast<std::uint32_t>(ref[i]) == std::bit_cast<std::uint32_t>(test[i]),
            "Bit-exact FP32 mismatch detected.");
  }
  elements_checked += ref.size();
  return max_ulp;
}

std::vector<float> make_random_vec(std::size_t n, std::mt19937& rng, float lo, float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (float& v : out) {
    v = dist(rng);
  }
  return out;
}

void test_env_flag_and_defaults() {
  const GdnConv1dRingFuseConfig default_cfg{};
  require(!default_cfg.enabled, "Default config must be OFF.");

  unsetenv(kEnvGdnConv1dRingFuse);
  require(!load_gdn_conv1d_ring_fuse_config().enabled, "Unset env must default to OFF.");

  setenv(kEnvGdnConv1dRingFuse, "0", 1);
  require(!load_gdn_conv1d_ring_fuse_config().enabled, "Env=0 must be OFF.");

  setenv(kEnvGdnConv1dRingFuse, "off", 1);
  require(!load_gdn_conv1d_ring_fuse_config().enabled, "Env=off must be OFF.");

  setenv(kEnvGdnConv1dRingFuse, "1", 1);
  require(load_gdn_conv1d_ring_fuse_config().enabled, "Env=1 must enable fusion.");

  setenv(kEnvGdnConv1dRingFuse, "true", 1);
  require(load_gdn_conv1d_ring_fuse_config().enabled, "Env=true must enable fusion.");

  setenv(kEnvGdnConv1dRingFuse, "0", 1);
  require(!load_gdn_conv1d_ring_fuse_config().enabled, "Env=0 toggle back must be OFF.");
  unsetenv(kEnvGdnConv1dRingFuse);
}

void test_single_window_matrix(std::uint64_t& total_elements_checked,
                               std::uint32_t& global_max_ulp,
                               std::uint64_t& cases_passed) {
  std::mt19937 rng(20261216U);
  const std::array<std::uint32_t, 4> t_values = {1U, 3U, 4U, 6U};
  const std::array<std::uint32_t, 3> d_values = {77U, 256U, 4096U};
  const std::array<bool, 2> bias_modes = {true, false};

  GdnConv1dRingFuseConfig cfg_on{};
  cfg_on.enabled = true;
  const GdnConv1dRingFuseConfig cfg_off{};

  for (std::uint32_t d : d_values) {
    const auto weights = make_random_vec(static_cast<std::size_t>(kConvKernelSize) * d, rng, -0.5f, 0.5f);
    const auto bias = make_random_vec(d, rng, -0.25f, 0.25f);
    const auto init_hist = make_random_vec(static_cast<std::size_t>(kConvHistoryLen) * d, rng, -2.0f, 2.0f);

    for (std::uint32_t t : t_values) {
      const auto x = make_random_vec(static_cast<std::size_t>(t) * d, rng, -3.0f, 3.0f);

      for (bool has_bias : bias_modes) {
        for (std::uint32_t accepted = 0U; accepted <= t; ++accepted) {
          GdnConv1dWindowShape shape{};
          shape.d_inner = d;
          shape.kernel_size = kConvKernelSize;
          shape.window_steps = t;
          shape.accepted_steps = accepted;
          shape.has_bias = has_bias;

          GdnConv1dWindowInputs inputs{};
          inputs.x = x;
          inputs.weights = weights;
          inputs.bias = has_bias ? std::span<const float>(bias) : std::span<const float>{};

          std::vector<float> y_ref(static_cast<std::size_t>(t) * d, 0.0f);
          std::vector<float> hist_ref_out(static_cast<std::size_t>(kConvHistoryLen) * d, 0.0f);
          const auto ref_metrics = run_gdn_conv1d_silu_unfused_reference(
              shape, inputs, init_hist, hist_ref_out, y_ref);
          require(!ref_metrics.used_ring_fusion, "Reference must not report ring fusion.");

          // Test fused path starting at non-zero wraparound write_pos.
          GdnConv1dRingState ring_fused{};
          ring_fused.init_from_linear_history(d, init_hist, /*initial_write_pos=*/13U);
          std::vector<float> y_fused(static_cast<std::size_t>(t) * d, 0.0f);
          const auto fused_metrics = run_gdn_conv1d_silu_ring_fused(
              cfg_on, shape, inputs, ring_fused, y_fused);

          require(fused_metrics.used_ring_fusion, "Fused run must report used_ring_fusion=true.");
          require(fused_metrics.executed_launches == 1U, "Fused run must execute in 1 launch.");
          require(fused_metrics.executed_rollback_bytes == 0U, "Fused rollback must be 0 bytes.");
          require(fused_metrics.eliminated_dram_bytes > 0U, "Fused run must eliminate DRAM traffic.");

          std::vector<float> hist_fused_out(static_cast<std::size_t>(kConvHistoryLen) * d, 0.0f);
          ring_fused.extract_linear_history(hist_fused_out);

          global_max_ulp = std::max(global_max_ulp,
                                    verify_bit_exact(y_ref, y_fused, total_elements_checked));
          global_max_ulp = std::max(global_max_ulp,
                                    verify_bit_exact(hist_ref_out, hist_fused_out, total_elements_checked));

          // Also verify default-OFF fallback on d=77.
          if (d == 77U && has_bias) {
            GdnConv1dRingState ring_off{};
            ring_off.init_from_linear_history(d, init_hist, /*initial_write_pos=*/15U);
            std::vector<float> y_off(static_cast<std::size_t>(t) * d, 0.0f);
            const auto off_metrics = run_gdn_conv1d_silu_ring_fused(
                cfg_off, shape, inputs, ring_off, y_off);
            require(!off_metrics.used_ring_fusion, "Default-OFF must not report fusion.");
            require(off_metrics.eliminated_dram_bytes == 0U, "Default-OFF must eliminate 0 bytes.");
            std::vector<float> hist_off_out(static_cast<std::size_t>(kConvHistoryLen) * d, 0.0f);
            ring_off.extract_linear_history(hist_off_out);
            global_max_ulp = std::max(global_max_ulp,
                                      verify_bit_exact(y_ref, y_off, total_elements_checked));
            global_max_ulp = std::max(global_max_ulp,
                                      verify_bit_exact(hist_ref_out, hist_off_out, total_elements_checked));
          }
          ++cases_passed;
        }
      }
    }
  }
}

void test_multi_window_deferred_o1_rollback(std::uint64_t& total_elements_checked,
                                            std::uint32_t& global_max_ulp,
                                            std::uint64_t& cases_passed) {
  std::mt19937 rng(780022U);
  constexpr std::uint32_t d = 512U;
  const auto weights = make_random_vec(static_cast<std::size_t>(kConvKernelSize) * d, rng, -0.4f, 0.4f);
  const auto bias = make_random_vec(d, rng, -0.2f, 0.2f);
  std::vector<float> ref_hist = make_random_vec(static_cast<std::size_t>(kConvHistoryLen) * d, rng, -1.5f, 1.5f);

  GdnConv1dRingState ring{};
  ring.init_from_linear_history(d, ref_hist, /*initial_write_pos=*/11U);

  GdnConv1dRingFuseConfig cfg_on{};
  cfg_on.enabled = true;

  // 25 sequential speculative windows with wraparound & mixed partial/full/zero acceptance.
  const std::array<std::pair<std::uint32_t, std::uint32_t>, 25> schedule = {{
      {6, 2}, {4, 0}, {3, 3}, {6, 5}, {1, 1},
      {4, 1}, {6, 0}, {3, 2}, {6, 6}, {4, 3},
      {3, 1}, {6, 4}, {1, 0}, {4, 4}, {6, 1},
      {3, 0}, {6, 3}, {4, 2}, {1, 1}, {6, 5},
      {3, 3}, {4, 0}, {6, 2}, {3, 1}, {6, 6},
  }};

  for (const auto& [t, accepted] : schedule) {
    const auto x = make_random_vec(static_cast<std::size_t>(t) * d, rng, -2.5f, 2.5f);

    GdnConv1dWindowShape ref_shape{};
    ref_shape.d_inner = d;
    ref_shape.window_steps = t;
    ref_shape.accepted_steps = accepted;
    ref_shape.has_bias = true;

    GdnConv1dWindowInputs inputs{x, weights, bias};

    std::vector<float> y_ref(static_cast<std::size_t>(t) * d, 0.0f);
    std::vector<float> next_ref_hist(static_cast<std::size_t>(kConvHistoryLen) * d, 0.0f);
    run_gdn_conv1d_silu_unfused_reference(ref_shape, inputs, ref_hist, next_ref_hist, y_ref);

    // Simulate real speculative decoding: kernel runs before acceptance is known
    // (tentatively advancing by T), then verifier commits/rolls back in O(1).
    const GdnConv1dRollbackCheckpoint ckpt{ring.write_pos, t};
    GdnConv1dWindowShape spec_shape = ref_shape;
    spec_shape.accepted_steps = t;  // Speculative advance
    std::vector<float> y_fused(static_cast<std::size_t>(t) * d, 0.0f);
    run_gdn_conv1d_silu_ring_fused(cfg_on, spec_shape, inputs, ring, y_fused);

    // Deferred O(1) rollback after verification returns `accepted`.
    commit_or_rollback_ring_o1(ring, ckpt, accepted);

    std::vector<float> fused_hist(static_cast<std::size_t>(kConvHistoryLen) * d, 0.0f);
    ring.extract_linear_history(fused_hist);

    global_max_ulp = std::max(global_max_ulp,
                              verify_bit_exact(y_ref, y_fused, total_elements_checked));
    global_max_ulp = std::max(global_max_ulp,
                              verify_bit_exact(next_ref_hist, fused_hist, total_elements_checked));

    ref_hist = std::move(next_ref_hist);
    ++cases_passed;
  }
}

void test_numerical_edge_cases(std::uint64_t& total_elements_checked,
                               std::uint32_t& global_max_ulp,
                               std::uint64_t& cases_passed) {
  constexpr std::uint32_t d = 32U;
  constexpr std::uint32_t t = 4U;
  std::vector<float> weights(static_cast<std::size_t>(kConvKernelSize) * d, 0.25f);
  std::vector<float> bias(d, 0.0f);
  std::vector<float> hist(static_cast<std::size_t>(kConvHistoryLen) * d, 0.0f);
  std::vector<float> x(static_cast<std::size_t>(t) * d, 0.0f);

  const std::array<float, 8> specials = {0.0f, -0.0f, 1e-6f, -1e-6f, 20.0f, -20.0f, 40.0f, -40.0f};
  for (std::uint32_t c = 0U; c < d; ++c) {
    bias[c] = specials[c % specials.size()] * 0.1f;
    hist[0U * d + c] = specials[(c + 1U) % specials.size()];
    hist[1U * d + c] = specials[(c + 2U) % specials.size()];
    hist[2U * d + c] = specials[(c + 3U) % specials.size()];
    for (std::uint32_t s = 0U; s < t; ++s) {
      x[s * d + c] = specials[(c + s + 4U) % specials.size()];
    }
  }

  GdnConv1dWindowShape shape{};
  shape.d_inner = d;
  shape.window_steps = t;
  shape.accepted_steps = 2U;
  shape.has_bias = true;

  GdnConv1dWindowInputs inputs{x, weights, bias};
  std::vector<float> y_ref(t * d, 0.0f);
  std::vector<float> hist_ref(kConvHistoryLen * d, 0.0f);
  run_gdn_conv1d_silu_unfused_reference(shape, inputs, hist, hist_ref, y_ref);

  GdnConv1dRingState ring{};
  ring.init_from_linear_history(d, hist, /*initial_write_pos=*/0U);
  GdnConv1dRingFuseConfig cfg_on{};
  cfg_on.enabled = true;
  std::vector<float> y_fused(t * d, 0.0f);
  run_gdn_conv1d_silu_ring_fused(cfg_on, shape, inputs, ring, y_fused);

  std::vector<float> hist_fused(kConvHistoryLen * d, 0.0f);
  ring.extract_linear_history(hist_fused);

  global_max_ulp = std::max(global_max_ulp, verify_bit_exact(y_ref, y_fused, total_elements_checked));
  global_max_ulp = std::max(global_max_ulp, verify_bit_exact(hist_ref, hist_fused, total_elements_checked));
  ++cases_passed;
}

void print_model_accounting_table() {
  std::cout << "\n=== R22 L02 Exact 30-Layer GDN Conv1d+SiLU+Ring Accounting (d_conv=4, d_inner=4096, FP32) ===\n";
  std::cout << std::left
            << std::setw(6) << "T"
            << std::setw(10) << "Accepted"
            << std::setw(14) << "Base_DRAM_MB"
            << std::setw(14) << "Fuse_DRAM_MB"
            << std::setw(14) << "Saved_DRAM_MB"
            << std::setw(10) << "Saved_%"
            << std::setw(12) << "Base_Lnch"
            << std::setw(12) << "Fuse_Lnch"
            << std::setw(12) << "Saved_Lnch"
            << "\n";

  const std::array<std::pair<std::uint32_t, std::uint32_t>, 7> configs = {{
      {1U, 1U},
      {3U, 3U},
      {3U, 1U},
      {4U, 4U},
      {4U, 2U},
      {6U, 6U},
      {6U, 3U},
  }};

  for (const auto& [t, acc] : configs) {
    const auto a = compute_model_accounting(kDefaultGdnLayers, kDefaultDInner, t, acc, true);
    const double base_mb = static_cast<double>(a.baseline_total_dram_bytes) / (1024.0 * 1024.0);
    const double fuse_mb = static_cast<double>(a.fused_total_dram_bytes) / (1024.0 * 1024.0);
    const double save_mb = static_cast<double>(a.eliminated_total_dram_bytes) / (1024.0 * 1024.0);
    std::cout << std::fixed << std::setprecision(3)
              << std::left
              << std::setw(6) << t
              << std::setw(10) << acc
              << std::setw(14) << base_mb
              << std::setw(14) << fuse_mb
              << std::setw(14) << save_mb
              << std::setw(10) << a.dram_reduction_pct
              << std::setw(12) << a.baseline_total_launches
              << std::setw(12) << a.fused_total_launches
              << std::setw(12) << a.eliminated_total_launches
              << "\n";
  }

  const auto sample = compute_model_accounting(kDefaultGdnLayers, kDefaultDInner, 6U, 3U, true);
  std::cout << std::fixed << std::setprecision(2)
            << "Ring State Footprint (30 layers, R=16, d_inner=4096, FP32): "
            << (static_cast<double>(sample.ring_state_footprint_bytes) / (1024.0 * 1024.0))
            << " MiB (" << sample.mall_occupancy_pct << "% of 64 MiB MALL)\n";
  std::cout << "LDS Tile Alignment: GdnConv1dWeightTileLds=" << alignof(GdnConv1dWeightTileLds)
            << "B (" << sizeof(GdnConv1dWeightTileLds) << "B), GdnConv1dRingTileLds="
            << alignof(GdnConv1dRingTileLds) << "B (" << sizeof(GdnConv1dRingTileLds) << "B)\n";
}

}  // namespace

int main() {
  std::uint64_t total_elements_checked = 0U;
  std::uint32_t global_max_ulp = 0U;
  std::uint64_t cases_passed = 0U;

  test_env_flag_and_defaults();
  test_single_window_matrix(total_elements_checked, global_max_ulp, cases_passed);
  test_multi_window_deferred_o1_rollback(total_elements_checked, global_max_ulp, cases_passed);
  test_numerical_edge_cases(total_elements_checked, global_max_ulp, cases_passed);

  print_model_accounting_table();

  std::cout << "\n[PASS] R22 L02 GDN Conv1d+SiLU+Ring Fuse Verification\n"
            << "  Cases Passed:           " << cases_passed << "\n"
            << "  FP32 Elements Verified: " << total_elements_checked << "\n"
            << "  Max ULP Error:          " << global_max_ulp << " (Delta-KLD = 0.0)\n";
  return 0;
}

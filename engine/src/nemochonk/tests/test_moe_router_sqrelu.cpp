// C++20 host verification test for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
// Phase 10: Wave32 Zero-LDS Top-10 MoE Router (`v_max_f32` + `update_dpp` + `permlanex16`),
// Fused SqReLU (`v_max_f32` + `v_mul_f32`) with `v_rsq_f32` fast normalization,
// `RouterIsaStats` zero-LDS telemetry, and exact C++20 host parity (Delta-KLD = 0.0).
//
// Compile & run:
//   g++ -std=c++20 -O2 -UNDEBUG -Wall -Wextra -Wconversion -Werror -Iengine/src/nemochonk -Iengine/src/nemochonk/hip -Iengine/include engine/src/nemochonk/tests/test_moe_router_sqrelu.cpp -o /tmp/test_moe_router_sqrelu && /tmp/test_moe_router_sqrelu

#include "nemochonk_config.hpp"
#include "nemochonk_moe_scheduler.hpp"
#include "nemochonk_moe_router_sqrelu_gfx1101.hip"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::nemochonk::RoutedExpertPick;
using strata::nemochonk::kDim;
using strata::nemochonk::kMoeExpertHiddenDim;
using strata::nemochonk::kMoeExpertLatentDim;
using strata::nemochonk::kMoeNumRoutedExperts;
using strata::nemochonk::kMoeNumSharedExperts;
using strata::nemochonk::kMoeRoutedScale;
using strata::nemochonk::kMoeTopK;
using strata::nemochonk::kNumMoeLayers;
using strata::nemochonk::kShortcutMoePos1;
using strata::nemochonk::kSquaredReluTanhClamp;

namespace hip_router = strata::nemochonk::hip_gfx1101;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

std::array<RoutedExpertPick, kMoeTopK> run_wave32_zero_lds_router(
    const float* logits,
    const float* load_balance_bias,
    uint32_t num_experts = kMoeNumRoutedExperts,
    float routed_scale = kMoeRoutedScale,
    hip_router::RouterIsaStats* out_stats = nullptr) {
  std::array<uint16_t, kMoeTopK> ids{};
  std::array<float, kMoeTopK> weights{};
  const bool ok = hip_router::host_route_512_top10_wave32_zero_lds(
      logits, load_balance_bias, ids.data(), weights.data(), num_experts, routed_scale, out_stats);
  check(ok, "host_route_512_top10_wave32_zero_lds returned true");

  std::array<RoutedExpertPick, kMoeTopK> out{};
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    out[k].expert_id = ids[k];
    out[k].weight = weights[k];
  }
  return out;
}

double delta_kld_between(const std::array<RoutedExpertPick, kMoeTopK>& ref,
                         const std::array<RoutedExpertPick, kMoeTopK>& dut) {
  std::array<uint16_t, kMoeTopK> ref_ids{};
  std::array<float, kMoeTopK> ref_w{};
  std::array<uint16_t, kMoeTopK> dut_ids{};
  std::array<float, kMoeTopK> dut_w{};
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    ref_ids[k] = ref[k].expert_id;
    ref_w[k] = ref[k].weight;
    dut_ids[k] = dut[k].expert_id;
    dut_w[k] = dut[k].weight;
  }
  return hip_router::compute_router_delta_kld(
      ref_ids.data(), ref_w.data(), dut_ids.data(), dut_w.data(), kMoeTopK);
}

void verify_picks_unique_and_bounded(const std::array<RoutedExpertPick, kMoeTopK>& picks,
                                     const std::string& label) {
  std::array<bool, kMoeNumRoutedExperts> seen{};
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    check(picks[k].expert_id < kMoeNumRoutedExperts, label + ": expert_id out of range");
    check(!seen[picks[k].expert_id], label + ": duplicate expert_id in Top-10");
    seen[picks[k].expert_id] = true;
    check(std::isfinite(picks[k].weight), label + ": non-finite weight");
    check(picks[k].weight >= 0.0f, label + ": negative weight");
  }
}

void test_architecture_constants() {
  check(kNumMoeLayers == 28u, "kNumMoeLayers == 28");
  check(kMoeNumRoutedExperts == 512u, "kMoeNumRoutedExperts == 512");
  check(kMoeTopK == 10u, "kMoeTopK == 10");
  check(kMoeNumSharedExperts == 1u, "kMoeNumSharedExperts == 1");
  check(kMoeExpertHiddenDim == 4096u, "kMoeExpertHiddenDim == 4096");
  check(kMoeExpertLatentDim == 768u, "kMoeExpertLatentDim == 768");
  check(kDim == 3072u, "kDim == 3072");
  check(std::fabs(kMoeRoutedScale - 3.16f) < 1e-6f, "kMoeRoutedScale == 3.16f");
  check(std::fabs(kSquaredReluTanhClamp - 16.0f) < 1e-6f, "kSquaredReluTanhClamp == 16.0f");
  check(kShortcutMoePos1, "kShortcutMoePos1 == true");

  const auto moe_layers = strata::nemochonk::extract_all_moe_sublayer_indices();
  check(moe_layers.size() == kNumMoeLayers, "extract_all_moe_sublayer_indices returns 28 layers");
}

void test_router_isa_stats_telemetry() {
  constexpr hip_router::RouterIsaStats stats = hip_router::router_isa_stats();
  check(stats.lds_bytes_used == 0u, "RouterIsaStats: lds_bytes_used == 0");
  check(stats.barriers_used == 0u, "RouterIsaStats: barriers_used == 0");
  check(stats.wave_size == 32u, "RouterIsaStats: wave_size == 32");
  check(stats.experts_per_lane == 16u, "RouterIsaStats: experts_per_lane == 16");
  check(stats.num_routed_experts == 512u, "RouterIsaStats: num_routed_experts == 512");
  check(stats.top_k == 10u, "RouterIsaStats: top_k == 10");
  check(stats.dpp_reduction_stages == 5u, "RouterIsaStats: dpp_reduction_stages == 5");
  check(stats.uses_update_dpp, "RouterIsaStats: uses_update_dpp == true");
  check(stats.uses_permlanex16, "RouterIsaStats: uses_permlanex16 == true");
  check(!stats.uses_raw_mov_dpp, "RouterIsaStats: uses_raw_mov_dpp == false");
  check(stats.uses_v_max_f32, "RouterIsaStats: uses_v_max_f32 == true");
  check(stats.uses_v_rsq_f32, "RouterIsaStats: uses_v_rsq_f32 == true");
  check(stats.uses_fused_sqrelu_isa, "RouterIsaStats: uses_fused_sqrelu_isa == true");
  check(stats.delta_kld == 0.0, "RouterIsaStats: delta_kld == 0.0");

  // Also verify runtime telemetry populated by host_route_512_top10_wave32_zero_lds.
  std::array<float, kMoeNumRoutedExperts> logits{};
  logits.fill(0.25f);
  hip_router::RouterIsaStats runtime_stats{};
  runtime_stats.lds_bytes_used = 999u;
  runtime_stats.barriers_used = 99u;
  (void)run_wave32_zero_lds_router(logits.data(), nullptr, kMoeNumRoutedExperts, kMoeRoutedScale, &runtime_stats);
  check(runtime_stats.lds_bytes_used == 0u, "runtime RouterIsaStats: lds_bytes_used == 0");
  check(runtime_stats.barriers_used == 0u, "runtime RouterIsaStats: barriers_used == 0");
  check(runtime_stats.experts_per_lane == 16u, "runtime RouterIsaStats: experts_per_lane == 16");
  check(runtime_stats.top_k == 10u, "runtime RouterIsaStats: top_k == 10");
}

void test_load_balance_bias_and_exact_scale() {
  std::array<float, kMoeNumRoutedExperts> logits{};
  std::array<float, kMoeNumRoutedExperts> bias{};
  logits.fill(-4.0f);
  bias.fill(0.0f);

  // Give experts 0..9 high raw logits (sigmoid ~ 0.9526),
  // but give experts 500..509 moderate logits (sigmoid = 0.5) + large positive bias (+2.0).
  // Selection MUST pick 500..509 (score = 2.5 > 0.9526),
  // while output weights MUST normalize sigmoid(0.0) = 0.5 -> equal weights 3.16 / 10 = 0.316 each.
  for (uint32_t i = 0u; i < 10u; ++i) {
    logits[i] = 3.0f;
  }
  for (uint32_t i = 500u; i < 510u; ++i) {
    logits[i] = 0.0f;
    bias[i] = 2.0f + static_cast<float>(509u - i) * 0.01f; // strictly decreasing rank 500..509
  }

  const auto ref = strata::nemochonk::route_512_top10_normalized_sigmoid(logits.data(), bias.data());
  const auto dut = run_wave32_zero_lds_router(logits.data(), bias.data());

  verify_picks_unique_and_bounded(ref, "bias_ref");
  verify_picks_unique_and_bounded(dut, "bias_dut");

  float ref_sum = 0.0f;
  float dut_sum = 0.0f;
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    const uint16_t expected_id = static_cast<uint16_t>(500u + k);
    check(ref[k].expert_id == expected_id, "bias_ref selected biased expert");
    check(dut[k].expert_id == expected_id, "bias_dut selected biased expert");
    check(std::fabs(ref[k].weight - 0.316f) < 1e-5f, "bias_ref weight ignores bias in normalization");
    check(std::fabs(dut[k].weight - 0.316f) < 1e-5f, "bias_dut weight ignores bias in normalization");
    ref_sum += ref[k].weight;
    dut_sum += dut[k].weight;
  }
  check(std::fabs(ref_sum - kMoeRoutedScale) < 1e-5f, "bias_ref weight sum == 3.16");
  check(std::fabs(dut_sum - kMoeRoutedScale) < 1e-5f, "bias_dut weight sum == 3.16");
  check(delta_kld_between(ref, dut) == 0.0, "bias Delta-KLD == 0.0");
}

void test_deterministic_tie_breaking() {
  // Case 1: All 512 experts have identical logit & bias -> must pick 0..9 in order.
  std::array<float, kMoeNumRoutedExperts> logits{};
  std::array<float, kMoeNumRoutedExperts> bias{};
  logits.fill(1.25f);
  bias.fill(0.5f);

  const auto ref = strata::nemochonk::route_512_top10_normalized_sigmoid(logits.data(), bias.data());
  const auto dut = run_wave32_zero_lds_router(logits.data(), bias.data());

  float sum = 0.0f;
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    check(ref[k].expert_id == static_cast<uint16_t>(k), "tie_ref picks lowest IDs 0..9");
    check(dut[k].expert_id == static_cast<uint16_t>(k), "tie_dut picks lowest IDs 0..9");
    sum += dut[k].weight;
  }
  check(std::fabs(sum - kMoeRoutedScale) < 1e-5f, "tie_dut weight sum == 3.16");
  check(delta_kld_between(ref, dut) == 0.0, "tie_all Delta-KLD == 0.0");

  // Case 2: Cross-lane & cross-half-wave (permlanex16 boundary 15/16) ties with multi-slot collisions.
  logits.fill(-5.0f);
  bias.fill(0.0f);
  // Tier A (score = sigmoid(2.0) + 1.0): 6 tied experts spanning both Wave32 halves & multiple slots.
  const std::array<uint32_t, 6> tier_a = {511u, 336u, 144u, 48u, 16u, 15u};
  for (uint32_t id : tier_a) {
    logits[id] = 2.0f;
    bias[id] = 1.0f;
  }
  // Tier B (score = sigmoid(1.0) + 0.5): 8 tied experts; lowest 4 must win slots 6..9.
  const std::array<uint32_t, 8> tier_b = {500u, 400u, 300u, 200u, 100u, 64u, 31u, 17u};
  for (uint32_t id : tier_b) {
    logits[id] = 1.0f;
    bias[id] = 0.5f;
  }

  const auto ref_cross = strata::nemochonk::route_512_top10_normalized_sigmoid(logits.data(), bias.data());
  const auto dut_cross = run_wave32_zero_lds_router(logits.data(), bias.data());
  verify_picks_unique_and_bounded(dut_cross, "tie_cross_dut");

  const std::array<uint16_t, kMoeTopK> expected_ids = {15u, 16u, 48u, 144u, 336u, 511u, 17u, 31u, 64u, 100u};
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    check(ref_cross[k].expert_id == expected_ids[k], "tie_cross ref exact lower-ID order");
    check(dut_cross[k].expert_id == expected_ids[k], "tie_cross dut exact lower-ID order");
    check(std::fabs(ref_cross[k].weight - dut_cross[k].weight) < 1e-5f, "tie_cross weight parity");
  }
  check(delta_kld_between(ref_cross, dut_cross) == 0.0, "tie_cross Delta-KLD == 0.0");
}

void test_negative_logits_and_negative_scores() {
  // Case 1: All 512 logits are strictly negative (-25.0 .. -1.0) and biases are negative (-5.0 .. -1.0),
  // making every selection score strictly negative -> verifies v_max_f32 never clamps negative scores to 0.
  std::array<float, kMoeNumRoutedExperts> logits{};
  std::array<float, kMoeNumRoutedExperts> bias{};
  for (uint32_t i = 0u; i < kMoeNumRoutedExperts; ++i) {
    logits[i] = -25.0f + 0.04f * static_cast<float>(i); // [-25.0, -4.56]
    bias[i] = -3.0f - 0.002f * static_cast<float>(i % 17u);
  }
  // Elevate 10 specific negative-logit experts across different lanes & slots.
  const std::array<uint32_t, kMoeTopK> boosted = {5u, 37u, 99u, 160u, 224u, 288u, 352u, 416u, 479u, 510u};
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    logits[boosted[k]] = -1.5f - 0.1f * static_cast<float>(k);
    bias[boosted[k]] = -0.5f; // score = sigmoid(-1.5 - 0.1*k) - 0.5 < 0 (strictly negative!)
  }

  const auto ref = strata::nemochonk::route_512_top10_normalized_sigmoid(logits.data(), bias.data());
  const auto dut = run_wave32_zero_lds_router(logits.data(), bias.data());
  verify_picks_unique_and_bounded(ref, "neg_ref");
  verify_picks_unique_and_bounded(dut, "neg_dut");

  float ref_sum = 0.0f;
  float dut_sum = 0.0f;
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    check(ref[k].expert_id == static_cast<uint16_t>(boosted[k]), "neg_ref selected expected negative-score expert");
    check(dut[k].expert_id == static_cast<uint16_t>(boosted[k]), "neg_dut selected expected negative-score expert");
    check(std::fabs(ref[k].weight - dut[k].weight) < 1e-5f, "neg weight parity");
    ref_sum += ref[k].weight;
    dut_sum += dut[k].weight;
  }
  check(std::fabs(ref_sum - kMoeRoutedScale) < 1e-5f, "neg_ref weight sum == 3.16");
  check(std::fabs(dut_sum - kMoeRoutedScale) < 1e-5f, "neg_dut weight sum == 3.16");
  check(delta_kld_between(ref, dut) == 0.0, "neg Delta-KLD == 0.0");

  // Case 2: Deeply negative logits (-60.0f) where sum_sig is below 1e-12f -> safe 0.0f weights, no NaN/Inf.
  logits.fill(-60.0f);
  bias.fill(-10.0f);
  const auto ref_deep = strata::nemochonk::route_512_top10_normalized_sigmoid(logits.data(), bias.data());
  const auto dut_deep = run_wave32_zero_lds_router(logits.data(), bias.data());
  verify_picks_unique_and_bounded(dut_deep, "neg_deep_dut");
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    check(ref_deep[k].expert_id == static_cast<uint16_t>(k), "neg_deep ref lowest IDs 0..9");
    check(dut_deep[k].expert_id == static_cast<uint16_t>(k), "neg_deep dut lowest IDs 0..9");
    check(ref_deep[k].weight == 0.0f && dut_deep[k].weight == 0.0f, "neg_deep underflow weights == 0.0f");
  }
  check(delta_kld_between(ref_deep, dut_deep) == 0.0, "neg_deep Delta-KLD == 0.0");
}

void test_nan_inf_router_safety() {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  const float ninf = -std::numeric_limits<float>::infinity();

  // Case 1: Mixed NaN/+Inf/-Inf logits and biases alongside valid experts.
  std::array<float, kMoeNumRoutedExperts> logits{};
  std::array<float, kMoeNumRoutedExperts> bias{};
  for (uint32_t i = 0u; i < kMoeNumRoutedExperts; ++i) {
    if (i % 7u == 0u) {
      logits[i] = qnan;
      bias[i] = pinf;
    } else if (i % 11u == 0u) {
      logits[i] = pinf;
      bias[i] = ninf;
    } else if (i % 13u == 0u) {
      logits[i] = ninf;
      bias[i] = qnan;
    } else {
      logits[i] = -2.0f + 0.01f * static_cast<float>(i % 100u);
      bias[i] = 0.05f * static_cast<float>(i % 5u);
    }
  }

  const auto ref = strata::nemochonk::route_512_top10_normalized_sigmoid(logits.data(), bias.data());
  const auto dut = run_wave32_zero_lds_router(logits.data(), bias.data());
  verify_picks_unique_and_bounded(ref, "nan_mixed_ref");
  verify_picks_unique_and_bounded(dut, "nan_mixed_dut");

  float ref_sum = 0.0f;
  float dut_sum = 0.0f;
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    check(ref[k].expert_id == dut[k].expert_id, "nan_mixed ref/dut expert_id parity");
    check(std::fabs(ref[k].weight - dut[k].weight) < 1e-5f, "nan_mixed ref/dut weight parity");
    ref_sum += ref[k].weight;
    dut_sum += dut[k].weight;
  }
  check(std::fabs(ref_sum - kMoeRoutedScale) < 1e-5f, "nan_mixed_ref weight sum == 3.16");
  check(std::fabs(dut_sum - kMoeRoutedScale) < 1e-5f, "nan_mixed_dut weight sum == 3.16");
  check(delta_kld_between(ref, dut) == 0.0, "nan_mixed Delta-KLD == 0.0");

  // Case 2: All 512 logits are non-finite -> must produce finite 0.0f weights, zero NaNs.
  logits.fill(qnan);
  logits[0] = pinf;
  logits[511] = ninf;
  bias.fill(qnan);

  const auto ref_all_nan =
      strata::nemochonk::route_512_top10_normalized_sigmoid(logits.data(), bias.data());
  const auto dut_all_nan = run_wave32_zero_lds_router(logits.data(), bias.data());
  verify_picks_unique_and_bounded(ref_all_nan, "all_nan_ref");
  verify_picks_unique_and_bounded(dut_all_nan, "all_nan_dut");
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    check(ref_all_nan[k].weight == 0.0f, "all_nan_ref weight == 0.0f");
    check(dut_all_nan[k].weight == 0.0f, "all_nan_dut weight == 0.0f");
  }
  check(delta_kld_between(ref_all_nan, dut_all_nan) == 0.0, "all_nan Delta-KLD == 0.0");
}

void test_randomized_512_expert_parity() {
  std::mt19937 rng(20261218u);
  std::normal_distribution<float> logit_dist(0.0f, 3.5f);
  std::uniform_real_distribution<float> bias_dist(-0.4f, 0.4f);

  std::array<float, kMoeNumRoutedExperts> logits{};
  std::array<float, kMoeNumRoutedExperts> bias{};

  double max_kld = 0.0;
  for (uint32_t tok = 0u; tok < 128u; ++tok) {
    for (uint32_t e = 0u; e < kMoeNumRoutedExperts; ++e) {
      logits[e] = logit_dist(rng);
      bias[e] = bias_dist(rng);
    }

    const auto ref =
        strata::nemochonk::route_512_top10_normalized_sigmoid(logits.data(), bias.data());
    const auto dut = run_wave32_zero_lds_router(logits.data(), bias.data());
    verify_picks_unique_and_bounded(dut, "rand_dut_tok_" + std::to_string(tok));

    float ref_sum = 0.0f;
    float dut_sum = 0.0f;
    for (uint32_t k = 0u; k < kMoeTopK; ++k) {
      check(ref[k].expert_id == dut[k].expert_id,
            "rand tok " + std::to_string(tok) + " expert_id parity");
      check(std::fabs(ref[k].weight - dut[k].weight) < 1e-5f,
            "rand tok " + std::to_string(tok) + " weight parity");
      ref_sum += ref[k].weight;
      dut_sum += dut[k].weight;
    }
    check(std::fabs(ref_sum - kMoeRoutedScale) < 1e-5f,
          "rand tok " + std::to_string(tok) + " ref sum == 3.16");
    check(std::fabs(dut_sum - kMoeRoutedScale) < 1e-5f,
          "rand tok " + std::to_string(tok) + " dut sum == 3.16");

    const double kld = delta_kld_between(ref, dut);
    max_kld = std::max(max_kld, kld);
    check(kld == 0.0, "rand tok " + std::to_string(tok) + " Delta-KLD == 0.0");
  }
  check(max_kld == 0.0, "randomized 128-token max Delta-KLD == 0.0");
}

void test_squared_relu_tanh_clamp16() {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  const float ninf = -std::numeric_limits<float>::infinity();

  // Negative, zero, and non-finite inputs must return exact 0.0f.
  const std::array<float, 8> zero_cases = {-1e6f, -16.0f, -1.0f, -1e-7f, -0.0f, 0.0f, qnan, ninf};
  for (float x : zero_cases) {
    const float y_ref = strata::nemochonk::squared_relu_tanh_clamp16(x);
    const float y_hip = hip_router::nemochonk_sqrelu_tanh16_f32(x);
    check(y_ref == 0.0f && std::isfinite(y_ref), "sqrelu ref non-positive/NaN/-Inf -> 0.0f");
    check(y_hip == 0.0f && std::isfinite(y_hip), "sqrelu hip non-positive/NaN/-Inf -> 0.0f");
  }
  check(strata::nemochonk::squared_relu_tanh_clamp16(pinf) == 0.0f, "sqrelu ref +Inf -> 0.0f");
  check(hip_router::nemochonk_sqrelu_tanh16_f32(pinf) == 0.0f, "sqrelu hip +Inf -> 0.0f");

  // Positive inputs: verify monotonicity, formula accuracy, strict [0, 256] bounds, and HIP parity.
  const std::array<float, 10> pos_cases = {
      1e-4f, 0.5f, 1.0f, 4.0f, 8.0f, 16.0f, 32.0f, 128.0f, 1000.0f, 1e30f};
  float prev = 0.0f;
  for (float x : pos_cases) {
    const float y_ref = strata::nemochonk::squared_relu_tanh_clamp16(x);
    const float y_hip = hip_router::nemochonk_sqrelu_tanh16_f32(x);
    const float expected_clamped = 16.0f * std::tanh(x / 16.0f);
    const float expected = expected_clamped * expected_clamped;
    check(std::isfinite(y_ref) && std::isfinite(y_hip), "sqrelu positive finite");
    check(y_ref >= 0.0f && y_ref <= 256.0f, "sqrelu ref positive within [0, 256]");
    check(y_hip >= 0.0f && y_hip <= 256.0f, "sqrelu hip positive within [0, 256]");
    check(y_hip >= prev, "sqrelu hip monotonically non-decreasing for x >= 0");
    check(std::fabs(y_ref - expected) < 1e-4f, "sqrelu ref matches (16 * tanh(x / 16))^2");
    check(std::fabs(y_hip - y_ref) < 1e-5f, "sqrelu hip/ref exact parity");
    prev = y_hip;
  }

  // Exact midpoint check at x = 16: (16 * tanh(1))^2 ~= 148.46489f
  const float y16 = hip_router::nemochonk_sqrelu_tanh16_f32(16.0f);
  const float ref16 = (16.0f * std::tanh(1.0f)) * (16.0f * std::tanh(1.0f));
  check(std::fabs(y16 - ref16) < 1e-5f, "sqrelu(16) == (16 * tanh(1))^2");

  // Asymptotic saturation check: x = 1000.0f saturates to 256.0f
  const float y1000 = hip_router::nemochonk_sqrelu_tanh16_f32(1000.0f);
  check(std::fabs(y1000 - 256.0f) < 1e-4f && y1000 <= 256.0f, "sqrelu(1000) saturates to 256.0f");
}

void test_fused_sqrelu_and_fast_norm_isa() {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  const float ninf = -std::numeric_limits<float>::infinity();

  // Plain fused SqReLU: v_max_f32(x, 0.0f) followed by v_mul_f32.
  check(hip_router::nemochonk_fused_sqrelu_f32(-5.0f) == 0.0f, "fused_sqrelu(-5) == 0");
  check(hip_router::nemochonk_fused_sqrelu_f32(0.0f) == 0.0f, "fused_sqrelu(0) == 0");
  check(hip_router::nemochonk_fused_sqrelu_f32(qnan) == 0.0f, "fused_sqrelu(NaN) == 0");
  check(hip_router::nemochonk_fused_sqrelu_f32(pinf) == 0.0f, "fused_sqrelu(+Inf) == 0");
  check(hip_router::nemochonk_fused_sqrelu_f32(ninf) == 0.0f, "fused_sqrelu(-Inf) == 0");
  check(std::fabs(hip_router::nemochonk_fused_sqrelu_f32(3.5f) - 12.25f) < 1e-6f,
        "fused_sqrelu(3.5) == 12.25");

  // v_rsq_f32-based fast reciprocal and inverse square root accuracy across [1e-4, 1e4].
  const std::array<float, 7> norm_vals = {1e-4f, 0.05f, 0.5f, 1.0f, 3.16f, 10.0f, 1e4f};
  for (float v : norm_vals) {
    const float recip = hip_router::rdna3_fast_recip_f32(v);
    const float exact_recip = 1.0f / v;
    const float rel_recip = std::fabs(recip - exact_recip) / exact_recip;
    check(rel_recip < 1e-6f, "rdna3_fast_recip_f32 relative error < 1e-6");

    const float rsqrt = hip_router::rdna3_fast_rsqrt_f32(v);
    const float exact_rsqrt = 1.0f / std::sqrt(v);
    const float rel_rsqrt = std::fabs(rsqrt - exact_rsqrt) / exact_rsqrt;
    check(rel_rsqrt < 1e-6f, "rdna3_fast_rsqrt_f32 relative error < 1e-6");
  }

  // P1: Non-positive and non-finite inputs (0, -0, negative, NaN, +Inf, -Inf) must not trap
  // and must yield non-finite IEEE results (domain is strictly positive finite x > 0).
  const std::array<float, 6> bad_norm_vals = {0.0f, -0.0f, -4.0f, qnan, pinf, ninf};
  for (float v : bad_norm_vals) {
    const float r = hip_router::rdna3_fast_recip_f32(v);
    const float s_val = hip_router::rdna3_fast_rsqrt_f32(v);
    check(!std::isfinite(r), "rdna3_fast_recip_f32 non-positive/non-finite yields non-finite");
    check(!std::isfinite(s_val), "rdna3_fast_rsqrt_f32 non-positive/non-finite yields non-finite");
  }
}

} // namespace

int main() {
  test_architecture_constants();
  test_router_isa_stats_telemetry();
  test_load_balance_bias_and_exact_scale();
  test_deterministic_tie_breaking();
  test_negative_logits_and_negative_scores();
  test_nan_inf_router_safety();
  test_randomized_512_expert_parity();
  test_squared_relu_tanh_clamp16();
  test_fused_sqrelu_and_fast_norm_isa();

  if (g_failures != 0) {
    std::cerr << "FAILED: " << g_failures << " assertion(s) failed.\n";
    return 1;
  }
  std::cout << "PASS: NemoChonk-Nano Phase 10 Wave32 Zero-LDS 512-Expert Top-10 MoE Router & "
               "Fused Squared-ReLU verified (9/9 suites, Delta-KLD = 0.0).\n";
  return 0;
}

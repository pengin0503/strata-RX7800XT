// SPDX-License-Identifier: MIT
// engine/tests/adaptive_softcap_turbokv_test.cpp
//
// Standalone C++20 unit test for Pack 24 Lane 7 — Original Novel Hybrid #14:
// Adaptive-Softcap-TurboKV (Logit-Softcap-Aware Per-Channel Asymmetric INT4/INT8
// KV Quantizer + Virtual Sink Guard).

#include "strata/core/adaptive_softcap_turbokv.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::core;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& name) {
  if (cond) {
    ++g_passed;
    std::cout << "[PASS] " << name << "\n";
  } else {
    ++g_failed;
    std::cerr << "[FAIL] " << name << "\n";
  }
}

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

void reset_safety_envs() {
  set_env_var(kAdaptiveSoftcapKvEnvVar, nullptr);
  set_env_var(kAdaptiveSoftcapFp8EnvVar, "0");
  set_env_var(kAdaptiveSoftcapHcQ8EnvVar, "0");
  set_env_var(kAdaptiveSoftcapAllowSsdSpillEnvVar, "0");
}

void test_dynamic_env_toggle() {
  reset_safety_envs();
  check(!adaptive_softcap_kv_enabled(),
        "STRATA_ADAPTIVE_SOFTCAP_KV unset -> default OFF");

  set_env_var(kAdaptiveSoftcapKvEnvVar, "0");
  check(!adaptive_softcap_kv_enabled(),
        "STRATA_ADAPTIVE_SOFTCAP_KV=0 -> OFF");

  set_env_var(kAdaptiveSoftcapKvEnvVar, "1");
  check(adaptive_softcap_kv_enabled(),
        "STRATA_ADAPTIVE_SOFTCAP_KV=1 -> dynamically ON");

  set_env_var(kAdaptiveSoftcapKvEnvVar, "0");
  check(!adaptive_softcap_kv_enabled(),
        "STRATA_ADAPTIVE_SOFTCAP_KV=0 after ON -> dynamically OFF (not static-const cached)");

  set_env_var(kAdaptiveSoftcapKvEnvVar, "true");
  check(adaptive_softcap_kv_enabled(),
        "STRATA_ADAPTIVE_SOFTCAP_KV=true -> dynamically ON");

  set_env_var(kAdaptiveSoftcapKvEnvVar, "OFF");
  check(!adaptive_softcap_kv_enabled(),
        "STRATA_ADAPTIVE_SOFTCAP_KV=OFF -> dynamically OFF");

  set_env_var(kAdaptiveSoftcapKvEnvVar, nullptr);
  check(!adaptive_softcap_kv_enabled(),
        "STRATA_ADAPTIVE_SOFTCAP_KV unset again -> OFF");
}

void test_hard_safety_invariants() {
  reset_safety_envs();
  set_env_var(kAdaptiveSoftcapKvEnvVar, "1");

  AdaptiveSoftcapKvPolicy policy{};
  check(validate_policy_invariants(policy) == SoftcapQuantStatus::Ok,
        "Default policy passes all safety invariants under FP8=0, HC_Q8=0, 0-SSD");

  // 1. FP8 format enum rejection.
  check(is_forbidden_fp8_format(SoftcapKvFormat::FP8_E4M3_FORBIDDEN),
        "FP8_E4M3_FORBIDDEN flagged as forbidden");
  check(is_forbidden_fp8_format(SoftcapKvFormat::FP8_E5M2_FORBIDDEN),
        "FP8_E5M2_FORBIDDEN flagged as forbidden");

  AdaptiveSoftcapKvPolicy fp8_k = policy;
  fp8_k.key_format_k8 = SoftcapKvFormat::FP8_E4M3_FORBIDDEN;
  check(validate_policy_invariants(fp8_k) == SoftcapQuantStatus::RejectedFp8Forbidden,
        "Policy with FP8 key format strictly rejected");

  AdaptiveSoftcapKvPolicy fp8_v = policy;
  fp8_v.value_format = SoftcapKvFormat::FP8_E5M2_FORBIDDEN;
  check(validate_policy_invariants(fp8_v) == SoftcapQuantStatus::RejectedFp8Forbidden,
        "Policy with FP8 value format strictly rejected");

  // 2. STRATA_KV_FP8=1 env rejection.
  set_env_var(kAdaptiveSoftcapFp8EnvVar, "1");
  check(!adaptive_softcap_fp8_invariant_ok(),
        "STRATA_KV_FP8=1 violates FP8 invariant");
  check(validate_policy_invariants(policy) == SoftcapQuantStatus::RejectedFp8Forbidden,
        "validate_policy_invariants rejects STRATA_KV_FP8=1");
  check(decide_layer_quant_action(SoftcapKvLayerKind::FullAttention, policy) ==
            LayerQuantAction::RejectInvariantViolation,
        "decide_layer_quant_action rejects FullAttention when STRATA_KV_FP8=1");
  set_env_var(kAdaptiveSoftcapFp8EnvVar, "0");

  // 3. STRATA_HC_Q8=0 enforcement.
  set_env_var(kAdaptiveSoftcapHcQ8EnvVar, "1");
  check(!adaptive_softcap_hc_q8_invariant_ok(),
        "STRATA_HC_Q8=1 violates HC_Q8=0 invariant");
  check(validate_policy_invariants(policy) == SoftcapQuantStatus::RejectedHcQ8Enabled,
        "validate_policy_invariants rejects STRATA_HC_Q8=1");
  check(decide_layer_quant_action(SoftcapKvLayerKind::FullAttention, policy) ==
            LayerQuantAction::RejectInvariantViolation,
        "decide_layer_quant_action rejects FullAttention when STRATA_HC_Q8=1");
  set_env_var(kAdaptiveSoftcapHcQ8EnvVar, "0");

  // 4. 0-SSD PASS invariant.
  AdaptiveSoftcapKvPolicy ssd_policy = policy;
  ssd_policy.allow_ssd_offload = true;
  check(validate_policy_invariants(ssd_policy) ==
            SoftcapQuantStatus::RejectedZeroSsdViolation,
        "Policy with allow_ssd_offload=true rejected by 0-SSD invariant");

  AdaptiveSoftcapKvPolicy ssd_spill = policy;
  ssd_spill.requested_ssd_spill_bytes = 4096;
  check(validate_policy_invariants(ssd_spill) ==
            SoftcapQuantStatus::RejectedZeroSsdViolation,
        "Policy with non-zero SSD spill bytes rejected by 0-SSD invariant");

  // 5. GDN Linear-Only bypass (NEVER quantize GDN linear recurrence state).
  check(decide_layer_quant_action(SoftcapKvLayerKind::GdnLinearRecurrence, policy) ==
            LayerQuantAction::BypassGdnLinearOnly,
        "GDN Linear Recurrence layer strictly bypassed by decide_layer_quant_action");

  std::vector<float> dummy_k(64 * 128, 0.5f);
  std::vector<float> dummy_v(64 * 128, 0.25f);
  AdaptiveSoftcapKvHeadBlock gdn_block{};
  const SoftcapQuantStatus gdn_st = quantize_head_kv(
      SoftcapKvLayerKind::GdnLinearRecurrence, dummy_k.data(), dummy_v.data(),
      64, 128, policy, gdn_block);
  check(gdn_st == SoftcapQuantStatus::BypassedGdnLinearOnly,
        "quantize_head_kv returns BypassedGdnLinearOnly on GDN layer");
  check(gdn_block.quant_k_data.empty() && gdn_block.quant_v_data.empty(),
        "GDN bypass emits zero quantized KV buffers");

  // 6. Env OFF bypasses quantization cleanly.
  set_env_var(kAdaptiveSoftcapKvEnvVar, "0");
  check(decide_layer_quant_action(SoftcapKvLayerKind::FullAttention, policy) ==
            LayerQuantAction::BypassDisabledEnv,
        "FullAttention bypassed when STRATA_ADAPTIVE_SOFTCAP_KV=0");
}

void test_softcap_sensitivity_and_advantage() {
  reset_safety_envs();
  set_env_var(kAdaptiveSoftcapKvEnvVar, "1");

  // Sensitivity monotonicity: sech^2(0) == 1.0, sech^2(large) << 1.0.
  const float s0 = softcap_sensitivity(0.0f, 30.0f);
  const float s_mid = softcap_sensitivity(30.0f, 30.0f);
  const float s_tail = softcap_sensitivity(90.0f, 30.0f);
  check(std::fabs(s0 - 1.0f) < 1e-6f, "Softcap sensitivity at z=0 is 1.0");
  check(s_mid < s0 && s_tail < s_mid && s_tail < 0.02f,
        "Softcap sensitivity strictly decays in outer logit tails");

  // Construct heavy-tailed keys where a few outer-tail spikes sit far beyond softcap,
  // while 92% of tokens live near zero (where softcap derivative ~ 1.0).
  const std::size_t seq_len = 256;
  const std::size_t head_dim = 64;
  std::mt19937 rng(20261212u);
  std::normal_distribution<float> core_dist(0.0f, 1.0f);

  std::vector<float> keys(seq_len * head_dim);
  std::vector<float> vals(seq_len * head_dim);
  for (std::size_t t = 0; t < seq_len; ++t) {
    for (std::size_t d = 0; d < head_dim; ++d) {
      float k = core_dist(rng);
      // Inject occasional outer-tail values (scaled to saturate softcap=20).
      if (t % 37 == 5 && (d % 4 == 0)) {
        k = (d % 8 == 0) ? 24.0f : -24.0f;
      }
      keys[t * head_dim + d] = k;
      vals[t * head_dim + d] = 0.5f * core_dist(rng);
    }
  }

  // Compare Softcap-Aware K4V4 (softcap=20, query_rms=16 -> logit_scale=2.0)
  // against Naive Unclipped Min-Max K4V4 (softcap=0).
  AdaptiveSoftcapKvPolicy pol_softcap{};
  pol_softcap.physical_sink_tokens = 0;
  pol_softcap.recent_window_tokens = 0;
  pol_softcap.max_virtual_sinks = 0;
  pol_softcap.head_mode_pref = HeadModePreference::ForceK4V4;
  pol_softcap.logit_softcap = 20.0f;
  pol_softcap.expected_query_rms = 16.0f;
  pol_softcap.min_softcap_clip_ratio = 0.72f;

  AdaptiveSoftcapKvPolicy pol_naive = pol_softcap;
  pol_naive.logit_softcap = 0.0f;  // Disables softcap weighting -> naive min-max

  AdaptiveSoftcapKvHeadBlock blk_softcap{};
  AdaptiveSoftcapKvHeadBlock blk_naive{};
  check(quantize_head_kv(SoftcapKvLayerKind::FullAttention, keys.data(), vals.data(),
                         seq_len, head_dim, pol_softcap, blk_softcap) ==
            SoftcapQuantStatus::Ok,
        "Softcap-aware K4V4 quantization succeeds");
  check(quantize_head_kv(SoftcapKvLayerKind::FullAttention, keys.data(), vals.data(),
                         seq_len, head_dim, pol_naive, blk_naive) ==
            SoftcapQuantStatus::Ok,
        "Naive min-max K4V4 quantization succeeds");

  std::vector<float> k_softcap, v_softcap, k_naive, v_naive;
  check(dequantize_head_kv(blk_softcap, k_softcap, v_softcap) == SoftcapQuantStatus::Ok,
        "Softcap-aware K4V4 dequantization succeeds");
  check(dequantize_head_kv(blk_naive, k_naive, v_naive) == SoftcapQuantStatus::Ok,
        "Naive K4V4 dequantization succeeds");

  const float logit_scale =
      pol_softcap.expected_query_rms / std::sqrt(static_cast<float>(head_dim));
  const SoftcapErrorMetrics m_softcap = compute_softcap_error_metrics(
      keys.data(), k_softcap.data(), keys.size(), logit_scale,
      pol_softcap.logit_softcap, 2.0f);
  const SoftcapErrorMetrics m_naive = compute_softcap_error_metrics(
      keys.data(), k_naive.data(), keys.size(), logit_scale,
      pol_softcap.logit_softcap, 2.0f);

  std::cout << std::fixed << std::setprecision(6)
            << "  [INFO] Softcap K4 SW-MSE=" << m_softcap.softcap_weighted_mse
            << " vs Naive K4 SW-MSE=" << m_naive.softcap_weighted_mse
            << " | Near-zero MSE: " << m_softcap.near_zero_mse
            << " vs " << m_naive.near_zero_mse << "\n";

  check(m_softcap.softcap_weighted_mse < m_naive.softcap_weighted_mse,
        "Softcap-aware K4 achieves strictly lower Softcap-Weighted MSE than naive min-max K4");
  check(m_softcap.near_zero_mse < m_naive.near_zero_mse,
        "Softcap-aware K4 achieves strictly better near-zero resolution than naive min-max K4");

  // Verify end-to-end softcapped attention logit MSE with a query vector.
  std::vector<float> query(head_dim, 0.0f);
  for (std::size_t d = 0; d < head_dim; ++d) {
    query[d] = 2.0f * core_dist(rng);
  }
  const double logit_mse_softcap = compute_softcapped_logit_mse(
      query.data(), keys.data(), k_softcap.data(), seq_len, head_dim, 20.0f);
  const double logit_mse_naive = compute_softcapped_logit_mse(
      query.data(), keys.data(), k_naive.data(), seq_len, head_dim, 20.0f);
  std::cout << "  [INFO] Softcapped Logit MSE: Adaptive=" << logit_mse_softcap
            << " vs Naive=" << logit_mse_naive << "\n";
  check(logit_mse_softcap < logit_mse_naive,
        "Softcap-aware K4 achieves lower end-to-end softcapped attention logit MSE");
}

void test_virtual_sink_guard_fp16_pinning() {
  reset_safety_envs();
  set_env_var(kAdaptiveSoftcapKvEnvVar, "1");

  const std::size_t seq_len = 300;
  const std::size_t head_dim = 64;
  std::mt19937 rng(42u);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  std::vector<float> keys(seq_len * head_dim);
  std::vector<float> vals(seq_len * head_dim);
  std::vector<float> attn_mass(seq_len, 0.001f);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    keys[i] = dist(rng);
    vals[i] = dist(rng);
  }

  // Inject 2 mid-sequence virtual sinks:
  //   pos 80: massive activation norm spike (8x normal)
  //   pos 150: high attention mass trigger (0.15 >= 0.08)
  for (std::size_t d = 0; d < head_dim; ++d) {
    keys[80 * head_dim + d] *= 8.0f;
    vals[80 * head_dim + d] = 1.25f * dist(rng);
  }
  attn_mass[150] = 0.15f;

  AdaptiveSoftcapKvPolicy policy{};
  policy.physical_sink_tokens = 4;
  policy.recent_window_tokens = 32;
  policy.max_virtual_sinks = 8;
  policy.head_mode_pref = HeadModePreference::ForceK4V4;

  AdaptiveSoftcapKvHeadBlock block{};
  check(quantize_head_kv(SoftcapKvLayerKind::FullAttention, keys.data(), vals.data(),
                         seq_len, head_dim, policy, block, attn_mass.data()) ==
            SoftcapQuantStatus::Ok,
        "Virtual Sink Guard quantization succeeds");

  check(block.token_classes[0] == SinkClass::PhysicalSink &&
            block.token_classes[3] == SinkClass::PhysicalSink,
        "Physical prefix sinks [0..3] pinned");
  check(block.token_classes[80] == SinkClass::VirtualSink,
        "Mid-sequence massive-activation token pos=80 pinned as VirtualSink");
  check(block.token_classes[150] == SinkClass::VirtualSink,
        "Mid-sequence high-attention token pos=150 pinned as VirtualSink");
  check(block.token_classes[299] == SinkClass::RecentWindow &&
            block.token_classes[268] == SinkClass::RecentWindow,
        "Recent local window [268..299] pinned");
  check(block.token_classes[50] == SinkClass::None,
        "Normal middle token pos=50 routed to quantization");

  std::vector<float> dec_k, dec_v;
  check(dequantize_head_kv(block, dec_k, dec_v) == SoftcapQuantStatus::Ok,
        "Dequantization with Virtual Sink Guard succeeds");

  // Verify FP16-level near-lossless accuracy on Virtual Sink pos=80 and pos=150.
  const SoftcapErrorMetrics m_vs80 = compute_softcap_error_metrics(
      keys.data() + 80 * head_dim, dec_k.data() + 80 * head_dim, head_dim, 1.0f, 0.0f);
  const SoftcapErrorMetrics m_vs150 = compute_softcap_error_metrics(
      vals.data() + 150 * head_dim, dec_v.data() + 150 * head_dim, head_dim, 1.0f, 0.0f);
  check(m_vs80.normalized_mse < 1e-6,
        "Virtual Sink pos=80 K preserves FP16 precision (NMSE < 1e-6)");
  check(m_vs150.normalized_mse < 1e-6,
        "Virtual Sink pos=150 V preserves FP16 precision (NMSE < 1e-6)");
}

void test_per_head_outlier_aware_k8v4_and_k4v4_kernels() {
  reset_safety_envs();
  set_env_var(kAdaptiveSoftcapKvEnvVar, "1");

  const std::size_t seq_len = 160;
  const std::size_t head_dim = 65;  // Odd head_dim to stress 4-bit nibble packing!
  std::mt19937 rng(1337u);
  std::normal_distribution<float> smooth_dist(0.0f, 1.0f);

  // Smooth head -> should auto-select K4V4.
  std::vector<float> smooth_k(seq_len * head_dim);
  std::vector<float> smooth_v(seq_len * head_dim);
  for (std::size_t i = 0; i < smooth_k.size(); ++i) {
    smooth_k[i] = std::clamp(smooth_dist(rng), -2.5f, 2.5f);
    smooth_v[i] = std::clamp(smooth_dist(rng), -2.0f, 2.0f);
  }

  // Outlier-heavy head -> should auto-select K8V4.
  std::vector<float> outlier_k = smooth_k;
  for (std::size_t t = 10; t < 120; ++t) {
    outlier_k[t * head_dim + 7] = 18.0f + 0.1f * smooth_dist(rng);
  }

  AdaptiveSoftcapKvPolicy policy{};
  policy.physical_sink_tokens = 4;
  policy.recent_window_tokens = 16;
  policy.max_virtual_sinks = 0;
  policy.head_mode_pref = HeadModePreference::AutoOutlierAware;
  policy.logit_softcap = 50.0f;

  AdaptiveSoftcapKvHeadBlock blk_smooth{}, blk_outlier{};
  check(quantize_head_kv(SoftcapKvLayerKind::FullAttention, smooth_k.data(),
                         smooth_v.data(), seq_len, head_dim, policy, blk_smooth) ==
            SoftcapQuantStatus::Ok,
        "AutoOutlierAware quantize smooth head (odd head_dim=65) succeeds");
  check(quantize_head_kv(SoftcapKvLayerKind::FullAttention, outlier_k.data(),
                         smooth_v.data(), seq_len, head_dim, policy, blk_outlier) ==
            SoftcapQuantStatus::Ok,
        "AutoOutlierAware quantize outlier head (odd head_dim=65) succeeds");

  check(blk_smooth.mode == AsymmetricKvMode::K4V4,
        "Smooth head auto-routes to K4V4");
  check(blk_outlier.mode == AsymmetricKvMode::K8V4,
        "Outlier-heavy head auto-routes to K8V4");

  std::vector<float> dec_sk, dec_sv, dec_ok, dec_ov;
  check(dequantize_head_kv(blk_smooth, dec_sk, dec_sv) == SoftcapQuantStatus::Ok,
        "Dequantize K4V4 smooth head succeeds");
  check(dequantize_head_kv(blk_outlier, dec_ok, dec_ov) == SoftcapQuantStatus::Ok,
        "Dequantize K8V4 outlier head succeeds");

  const SoftcapErrorMetrics m_k4 = compute_softcap_error_metrics(
      smooth_k.data(), dec_sk.data(), smooth_k.size(), 0.25f, 50.0f);
  const SoftcapErrorMetrics m_k8 = compute_softcap_error_metrics(
      outlier_k.data(), dec_ok.data(), outlier_k.size(), 0.25f, 50.0f);
  const SoftcapErrorMetrics m_v4 = compute_softcap_error_metrics(
      smooth_v.data(), dec_sv.data(), smooth_v.size(), 1.0f, 0.0f);

  std::cout << std::fixed << std::setprecision(6)
            << "  [INFO] K4V4 Key NMSE=" << m_k4.normalized_mse
            << " cos=" << m_k4.cosine_similarity
            << " | K8V4 Key NMSE=" << m_k8.normalized_mse
            << " cos=" << m_k8.cosine_similarity
            << " | V4 NMSE=" << m_v4.normalized_mse << "\n";

  check(m_k4.cosine_similarity > 0.992 && m_k4.normalized_mse < 0.015,
        "K4V4 Key roundtrip maintains high cosine similarity (>0.992) and low NMSE");
  check(m_k8.cosine_similarity > 0.9999 && m_k8.normalized_mse < 1e-4,
        "K8V4 Key roundtrip maintains ultra-high fidelity (cos>0.9999, NMSE<1e-4)");
  check(m_v4.cosine_similarity > 0.990 && m_v4.normalized_mse < 0.02,
        "V4 Value roundtrip maintains high cosine similarity (>0.990) and low NMSE");

  const std::size_t fp16_bytes = 2u * seq_len * head_dim * sizeof(std::uint16_t);
  check(blk_smooth.total_payload_bytes() < fp16_bytes / 2u,
        "K4V4 payload achieves >2x compression over FP16 even at short 160-token sequence");
}

void test_rx7800xt_and_dual_gpu_192k_to_1m_capacity() {
  reset_safety_envs();
  set_env_var(kAdaptiveSoftcapKvEnvVar, "1");

  const HardwareVramProfile rx7800xt = HardwareVramProfile::Rx7800XtSingle();
  const HardwareVramProfile dual_gpu = HardwareVramProfile::DualGpuRx7800XtRtx3060();
  check(rx7800xt.total_vram_bytes == 16ULL * kGiB,
        "RX 7800 XT profile has 16 GiB VRAM (gfx1101)");
  check(dual_gpu.total_vram_bytes == 28ULL * kGiB,
        "Dual-GPU profile has 28 GiB VRAM (gfx1101 + sm_86)");

  // Hybrid GDN + QSA model (e.g. Qwen4-35B-A3B geometry: 30 GDN linear + 10 QSA KV layers,
  // 2 KV heads, head_dim=256, 60 MiB unquantized GDN state).
  // Single RX 7800 XT resident footprint example: 10.5 GiB active weights -> ~3.4 GiB KV budget.
  ModelKvGeometry hybrid_single{};
  hybrid_single.model_name = "Hybrid-GDN30-QSA10-Single16G";
  hybrid_single.num_attention_kv_layers = 10;
  hybrid_single.num_gdn_linear_layers = 30;
  hybrid_single.num_kv_heads = 2;
  hybrid_single.head_dim = 256;
  hybrid_single.gdn_state_bytes = 60ULL * kMiB;
  hybrid_single.resident_weights_bytes = 10500ULL * kMiB;
  hybrid_single.runtime_workspace_bytes = 512ULL * kMiB;
  hybrid_single.k4v4_head_fraction = 0.5;  // Balanced K8V4/K4V4 mix

  AdaptiveSoftcapKvPolicy policy{};

  const KvCapacityEstimate est_192k_single =
      estimate_kv_capacity(rx7800xt, hybrid_single, policy, 196608ULL);
  const KvCapacityEstimate est_512k_single =
      estimate_kv_capacity(rx7800xt, hybrid_single, policy, 524288ULL);

  std::cout << "  [INFO] RX 7800 XT (16 GiB) 192K KV: FP16="
            << (est_192k_single.kv_bytes_fp16 / kMiB) << " MiB -> Adaptive="
            << (est_192k_single.kv_bytes_adaptive / kMiB) << " MiB ("
            << std::setprecision(2) << est_192k_single.compression_ratio
            << "x), max_tokens=" << est_192k_single.max_tokens_in_vram
            << ", 0-SSD=" << (est_192k_single.zero_ssd_pass() ? "PASS" : "FAIL") << "\n";

  check(est_192k_single.zero_ssd_pass(),
        "RX 7800 XT (16 GiB) fits 192K KV with 0-SSD PASS");
  check(est_192k_single.compression_ratio > 3.0,
        "Adaptive-Softcap-TurboKV achieves >3.0x compression at 192K");
  check(est_192k_single.gdn_state_bytes == 60ULL * kMiB,
        "GDN state remains unquantized at 60 MiB in capacity estimate");
  check(est_512k_single.max_tokens_in_vram >= 524288ULL && est_512k_single.zero_ssd_pass(),
        "RX 7800 XT (16 GiB) fits 512K hybrid KV with 0-SSD PASS");

  // Dual-GPU (28 GiB: gfx1101 + sm_86) with 18.0 GiB resident weights -> ~7.0 GiB KV budget
  // easily reaches 1M (1,048,576) tokens with 0-SSD PASS!
  ModelKvGeometry hybrid_dual = hybrid_single;
  hybrid_dual.model_name = "Hybrid-GDN30-QSA10-Dual28G";
  hybrid_dual.resident_weights_bytes = 18ULL * kGiB;
  hybrid_dual.k4v4_head_fraction = 0.75;

  const KvCapacityEstimate est_1m_dual =
      estimate_kv_capacity(dual_gpu, hybrid_dual, policy, 1048576ULL);

  std::cout << "  [INFO] Dual-GPU (28 GiB) 1M KV: FP16="
            << (est_1m_dual.kv_bytes_fp16 / kMiB) << " MiB -> Adaptive="
            << (est_1m_dual.kv_bytes_adaptive / kMiB) << " MiB ("
            << std::setprecision(2) << est_1m_dual.compression_ratio
            << "x), max_tokens=" << est_1m_dual.max_tokens_in_vram
            << ", 0-SSD=" << (est_1m_dual.zero_ssd_pass() ? "PASS" : "FAIL") << "\n";

  check(est_1m_dual.zero_ssd_pass(),
        "Dual-GPU (gfx1101 + sm_86, 28 GiB) fits 1M KV with 0-SSD PASS");
  check(est_1m_dual.max_tokens_in_vram >= 1048576ULL,
        "Dual-GPU max_tokens_in_vram >= 1,048,576 (1M)");
  check(est_1m_dual.compression_ratio > 3.3,
        "Dual-GPU 1M KV achieves >3.3x compression over FP16");

  // Verify 0-SSD verdict fails if SSD offload is requested.
  AdaptiveSoftcapKvPolicy bad_ssd = policy;
  bad_ssd.allow_ssd_offload = true;
  const KvCapacityEstimate est_bad_ssd =
      estimate_kv_capacity(dual_gpu, hybrid_dual, bad_ssd, 196608ULL);
  check(!est_bad_ssd.zero_ssd_pass() &&
            est_bad_ssd.zero_ssd_verdict == ZeroSsdVerdict::FailSsdOffloadRequested,
        "Capacity estimator rejects allow_ssd_offload=true (0-SSD FAIL)");
}


void test_adversarial_regressions_pack25() {
  reset_safety_envs();
  set_env_var(kAdaptiveSoftcapKvEnvVar, "1");

  // Regression 1: NaN-safe softcap math (never returns NaN).
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();
  check(std::isfinite(softcap_sensitivity(nan_f, 30.0f)),
        "softcap_sensitivity(NaN) returns finite floor");
  check(std::isfinite(apply_logit_softcap(nan_f, 30.0f)),
        "apply_logit_softcap(NaN) returns finite 0");
  check(std::isfinite(element_softcap_weight(nan_f, 1.0f, 30.0f)),
        "element_softcap_weight(NaN) returns finite floor");

  // Regression 2: NaN/Inf/FLT_MAX in keys, values, and attn_mass (no UBSan, fail-safe K8V4).
  {
    const std::size_t seq_len = 32;
    const std::size_t head_dim = 16;
    std::vector<float> k(seq_len * head_dim, 0.5f);
    std::vector<float> v(seq_len * head_dim, 0.25f);
    std::vector<float> attn(seq_len, 0.01f);
    k[0] = nan_f;
    k[10 * head_dim + 0] = nan_f;
    k[11 * head_dim + 1] = inf_f;
    k[12 * head_dim + 2] = -std::numeric_limits<float>::max();
    k[13 * head_dim + 2] = std::numeric_limits<float>::max();
    v[10 * head_dim + 0] = nan_f;
    v[11 * head_dim + 1] = -inf_f;
    attn[10] = nan_f;
    attn[12] = 0.25f;

    AdaptiveSoftcapKvPolicy pol{};
    pol.physical_sink_tokens = 2;
    pol.recent_window_tokens = 2;
    pol.max_virtual_sinks = 2;
    pol.head_mode_pref = HeadModePreference::AutoOutlierAware;

    AdaptiveSoftcapKvHeadBlock blk{};
    check(quantize_head_kv(SoftcapKvLayerKind::FullAttention, k.data(), v.data(),
                           seq_len, head_dim, pol, blk, attn.data()) == SoftcapQuantStatus::Ok,
          "quantize_head_kv handles NaN/Inf/FLT_MAX without UB");
    check(blk.mode == AsymmetricKvMode::K8V4,
          "AutoOutlierAware fails safe to K8V4 when NaN/Inf present");

    std::vector<float> dk, dv;
    check(dequantize_head_kv(blk, dk, dv) == SoftcapQuantStatus::Ok,
          "dequantize_head_kv succeeds on NaN/Inf-sanitized block");
    bool all_quant_finite = true;
    for (std::uint32_t t : blk.quant_token_indices) {
      for (std::size_t d = 0; d < head_dim; ++d) {
        if (!std::isfinite(dk[t * head_dim + d]) || !std::isfinite(dv[t * head_dim + d])) {
          all_quant_finite = false;
        }
      }
    }
    check(all_quant_finite, "Quantized tokens dequantize to strictly finite values");
  }

  // Regression 3: validate_policy_invariants rejects NaN thresholds & STRATA_ALLOW_SSD_KV_SPILL=1.
  {
    AdaptiveSoftcapKvPolicy bad_p{};
    bad_p.k8v4_outlier_threshold = nan_f;
    check(validate_policy_invariants(bad_p) == SoftcapQuantStatus::RejectedInvalidArgs,
          "validate_policy_invariants rejects NaN k8v4_outlier_threshold");
    bad_p = AdaptiveSoftcapKvPolicy{};
    bad_p.virtual_sink_attn_threshold = 2.0f;
    check(validate_policy_invariants(bad_p) == SoftcapQuantStatus::RejectedInvalidArgs,
          "validate_policy_invariants rejects out-of-range virtual_sink_attn_threshold");

    set_env_var(kAdaptiveSoftcapAllowSsdSpillEnvVar, "1");
    AdaptiveSoftcapKvPolicy ok_p{};
    check(validate_policy_invariants(ok_p) == SoftcapQuantStatus::RejectedZeroSsdViolation,
          "validate_policy_invariants rejects STRATA_ALLOW_SSD_KV_SPILL=1");
    set_env_var(kAdaptiveSoftcapAllowSsdSpillEnvVar, "0");
  }

  // Regression 4: dequantize_head_kv rejects malformed/truncated blocks (no buffer overflow).
  {
    AdaptiveSoftcapKvHeadBlock bad_blk{};
    bad_blk.seq_len = 4;
    bad_blk.head_dim = 8;
    bad_blk.pinned_token_indices = {99u};  // Out of bounds
    bad_blk.pinned_k_fp16.resize(8, 0u);
    bad_blk.pinned_v_fp16.resize(8, 0u);
    std::vector<float> dk, dv;
    check(dequantize_head_kv(bad_blk, dk, dv) == SoftcapQuantStatus::RejectedInvalidArgs,
          "dequantize_head_kv rejects out-of-bounds pinned token index");

    bad_blk.pinned_token_indices = {0u};
    bad_blk.pinned_k_fp16.resize(4, 0u);  // Truncated
    check(dequantize_head_kv(bad_blk, dk, dv) == SoftcapQuantStatus::RejectedInvalidArgs,
          "dequantize_head_kv rejects truncated pinned_k_fp16 buffer");
  }

  // Regression 5: estimate_kv_capacity saturates on u64 overflow & NaN k4v4_head_fraction.
  {
    const HardwareVramProfile rx = HardwareVramProfile::Rx7800XtSingle();
    ModelKvGeometry huge{};
    huge.num_attention_kv_layers = 1000000u;
    huge.num_kv_heads = 1000000u;
    huge.head_dim = 1000000u;
    huge.resident_weights_bytes = std::numeric_limits<std::uint64_t>::max() - 100ULL;
    huge.gdn_state_bytes = 500ULL;
    huge.runtime_workspace_bytes = 500ULL;
    huge.k4v4_head_fraction = std::numeric_limits<double>::quiet_NaN();
    AdaptiveSoftcapKvPolicy pol{};

    const KvCapacityEstimate est =
        estimate_kv_capacity(rx, huge, pol, std::numeric_limits<std::uint64_t>::max());
    check(!est.zero_ssd_pass() &&
              est.zero_ssd_verdict == ZeroSsdVerdict::FailVramBudgetExceeded,
          "estimate_kv_capacity saturates without u64 wraparound -> FailVramBudgetExceeded");

    set_env_var(kAdaptiveSoftcapAllowSsdSpillEnvVar, "1");
    ModelKvGeometry small{};
    const KvCapacityEstimate est_env = estimate_kv_capacity(rx, small, pol, 1024ULL);
    check(!est_env.zero_ssd_pass() &&
              est_env.zero_ssd_verdict == ZeroSsdVerdict::FailSsdOffloadRequested,
          "estimate_kv_capacity fails closed on STRATA_ALLOW_SSD_KV_SPILL=1");
    set_env_var(kAdaptiveSoftcapAllowSsdSpillEnvVar, "0");
  }
}

}  // namespace

int main() {
  std::cout << "=== Adaptive-Softcap-TurboKV Unit Tests (Pack 24 Lane 7) ===\n";
  test_dynamic_env_toggle();
  test_hard_safety_invariants();
  test_softcap_sensitivity_and_advantage();
  test_virtual_sink_guard_fp16_pinning();
  test_per_head_outlier_aware_k8v4_and_k4v4_kernels();
  test_rx7800xt_and_dual_gpu_192k_to_1m_capacity();
  test_adversarial_regressions_pack25();

  std::cout << "=== Summary: " << g_passed << " passed, " << g_failed
            << " failed ===\n";
  return (g_failed == 0) ? 0 : 1;
}

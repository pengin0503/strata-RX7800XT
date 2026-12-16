#include "strata/kv/r22_tiered_kv_compression_guard.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

using namespace strata::kv::r22;

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

void check_near(double actual, double expected, double tol, const char* msg) {
  if (std::fabs(actual - expected) > tol) {
    std::cerr << "[FAIL] " << msg << " (actual=" << actual
              << ", expected=" << expected << ", tol=" << tol << ")\n";
    ++g_failures;
  }
}

float deterministic_val(std::uint32_t token, std::uint32_t dim) {
  const std::uint32_t h = (token * 2654435761U) ^ (dim * 2246822519U);
  const float u = static_cast<float>(h & 0xFFFFU) / 65535.0f;
  return (u * 2.0f - 1.0f) * 1.5f;
}

void test_alignment_invariants() {
  static_assert(alignof(BlockQ4_0) >= 16U);
  static_assert(alignof(BlockQ8_0) >= 16U);
  static_assert(alignof(TieredKvConfig) >= 16U);
  static_assert(alignof(HeadGuardState) >= 16U);
  static_assert(alignof(HeadKillSwitchDecision) >= 16U);
  static_assert(alignof(KldDriftMetrics) >= 16U);
  static_assert(alignof(BandwidthReport) >= 16U);
  check(alignof(BlockQ4_0) == 16U, "BlockQ4_0 alignment == 16");
  check(alignof(TieredKvConfig) == 16U, "TieredKvConfig alignment == 16");
  std::cout << "[PASS] Alignment invariants (all structs alignas(16))\n";
}

void test_default_off_and_uncached_env() {
  // Ensure unset => default OFF
  unsetenv(kEnvTrackBEnable);
  TieredKvConfig cfg_unset = TieredKvConfig::from_env_uncached();
  check(!cfg_unset.enabled, "Default-OFF when STRATA_R22_TRACKB_TIERED_KV unset");

  // Explicitly 0 => OFF
  setenv(kEnvTrackBEnable, "0", 1);
  TieredKvConfig cfg_zero = TieredKvConfig::from_env_uncached();
  check(!cfg_zero.enabled, "OFF when STRATA_R22_TRACKB_TIERED_KV=0");

  // Guard stays lossless when OFF even if cold attention mass is 0.0
  TieredKvCompressionGuard guard_off(cfg_zero);
  auto dec = guard_off.evaluate_head(0U, 32768U, 0.0f, 0.0f, 0.0f);
  check(dec.tier == ActiveHeadTier::Lossless, "Head stays lossless when default-OFF");
  check(dec.reason == FallbackReason::OptInDisabled, "Reason is OptInDisabled");
  check(guard_off.active_compressed_head_count() == 0U, "0 compressed heads when OFF");

  auto bw_off = guard_off.compute_live_bandwidth_report(32768U);
  check(bw_off.bytes_saved_per_step == 0ULL, "0 bytes saved when OFF");
  check_near(bw_off.bandwidth_reduction_pct, 0.0, 1e-9, "0% reduction when OFF");

  // Dynamic toggle ON in the same process verifies zero static-const getenv caching
  setenv(kEnvTrackBEnable, "1", 1);
  TieredKvConfig cfg_on = TieredKvConfig::from_env_uncached();
  check(cfg_on.enabled, "Dynamic uncached env toggle ON works without process restart");

  // Toggle back OFF
  setenv(kEnvTrackBEnable, "0", 1);
  TieredKvConfig cfg_back_off = TieredKvConfig::from_env_uncached();
  check(!cfg_back_off.enabled, "Dynamic uncached env toggle back OFF works");
  unsetenv(kEnvTrackBEnable);

  std::cout << "[PASS] Default-OFF opt-in & uncached dynamic env parsing\n";
}

void test_exact_sink_and_recent_lossless_preservation() {
  constexpr std::uint32_t kSeqLen = 2048U;
  constexpr std::uint32_t kSink = 64U;
  constexpr std::uint32_t kRecent = 1024U;
  constexpr std::uint32_t kHeadDim = 128U;

  TieredKvConfig cfg{};
  cfg.enabled = true;
  cfg.sink_tokens = kSink;
  cfg.recent_window_tokens = kRecent;
  cfg.num_kv_heads = 8U;
  cfg.head_dim = kHeadDim;
  cfg.lossless_tier = LosslessTier::FP16;

  TieredKvCompressionGuard guard(cfg);
  auto dec = guard.evaluate_head(0U, kSeqLen, 0.01f, 0.0005f, 0.01f);
  check(dec.tier == ActiveHeadTier::TieredColdQ4_0,
        "Head enters TieredColdQ4_0 when cold mass & KLD are within bounds");

  TieredKvHeadBuffer buf(kSeqLen, kHeadDim, LosslessTier::FP16);
  std::vector<float> vec(kHeadDim);
  for (std::uint32_t t = 0U; t < kSeqLen; ++t) {
    for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
      vec[d] = deterministic_val(t, d);
    }
    buf.write_token_lossless(t, vec.data());
  }

  const std::uint32_t compressed = buf.compress_cold_middle(guard, dec.tier);
  const std::uint32_t expected_cold = kSeqLen - kSink - kRecent;  // 960
  check(compressed == expected_cold, "Exact cold middle token count compressed");

  float max_sink_err = 0.0f;
  float max_recent_err = 0.0f;
  float max_cold_err = 0.0f;
  std::vector<float> ref(kHeadDim);
  std::vector<float> got(kHeadDim);

  for (std::uint32_t t = 0U; t < kSeqLen; ++t) {
    buf.read_token_lossless_only(t, ref.data());
    buf.read_token(t, guard, dec.tier, got.data());
    float tok_err = 0.0f;
    for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
      tok_err = std::max(tok_err, std::fabs(ref[d] - got[d]));
    }
    if (t < kSink) {
      check(!buf.is_token_compressed(t), "Sink token is never compressed");
      max_sink_err = std::max(max_sink_err, tok_err);
    } else if (t >= kSeqLen - kRecent) {
      check(!buf.is_token_compressed(t), "Recent window token is never compressed");
      max_recent_err = std::max(max_recent_err, tok_err);
    } else {
      check(buf.is_token_compressed(t), "Cold middle token is Q4_0 compressed");
      max_cold_err = std::max(max_cold_err, tok_err);
    }
  }

  check(max_sink_err == 0.0f, "Bit-exact 0.0 error on sink window [0, 64)");
  check(max_recent_err == 0.0f, "Bit-exact 0.0 error on recent window [seq-1024, seq)");
  check(max_cold_err > 0.0f && max_cold_err < 0.25f,
        "Bounded Q4_0 quantization error on cold middle");

  std::cout << "[PASS] Sink+Recent lossless preservation: sink_max_err=" << max_sink_err
            << ", recent_max_err=" << max_recent_err
            << ", cold_q4_max_err=" << max_cold_err
            << ", cold_tokens_compressed=" << compressed << "\n";
}

void test_needle_spike_instant_fallback_and_kld_guard() {
  constexpr std::uint32_t kSeqLen = 2048U;
  constexpr std::uint32_t kHeadDim = 128U;

  TieredKvConfig cfg{};
  cfg.enabled = true;
  cfg.sink_tokens = 64U;
  cfg.recent_window_tokens = 1024U;
  cfg.num_kv_heads = 8U;
  cfg.head_dim = kHeadDim;
  cfg.cold_attn_mass_threshold = 0.05f;
  cfg.kld_threshold = 0.005f;
  cfg.fallback_cooldown_steps = 4U;

  TieredKvCompressionGuard guard(cfg);

  // Step 1: Normal low cold mass across all 8 heads => all 8 compress
  for (std::uint32_t h = 0U; h < 8U; ++h) {
    auto d = guard.evaluate_head(h, kSeqLen, 0.015f, 0.0008f, 0.02f);
    check(d.tier == ActiveHeadTier::TieredColdQ4_0, "Initial steady-state compresses");
  }
  check(guard.active_compressed_head_count() == 8U, "All 8 heads initially compressed");

  // Populate Head 3 buffer and compress cold middle
  TieredKvHeadBuffer h3_buf(kSeqLen, kHeadDim, LosslessTier::FP16);
  std::vector<float> vec(kHeadDim);
  for (std::uint32_t t = 0U; t < kSeqLen; ++t) {
    for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
      vec[d] = deterministic_val(t + 77U, d);
    }
    h3_buf.write_token_lossless(t, vec.data());
  }
  h3_buf.compress_cold_middle(guard, ActiveHeadTier::TieredColdQ4_0);

  // Step 2: Needle-in-a-haystack spike on Head 3 (cold attention mass = 0.38 > 0.05)
  auto spike_dec = guard.evaluate_head(3U, kSeqLen, 0.38f, 0.001f, 0.02f);
  check(spike_dec.tier == ActiveHeadTier::Lossless,
        "Head 3 immediately falls back to Lossless on needle spike");
  check(spike_dec.reason == FallbackReason::ColdAttentionMassSpike,
        "Fallback reason is ColdAttentionMassSpike");
  check(spike_dec.triggered_instant_fallback, "triggered_instant_fallback is true");
  check(guard.head_state(3U).kill_switch_trips == 1U, "Head 3 kill_switch_trips == 1");
  check(guard.active_compressed_head_count() == 7U,
        "Per-head isolation: 7 other heads remain compressed");

  // Verify Head 3 now reads bit-exact lossless values even at needle token 512 (cold!)
  std::vector<float> ref(kHeadDim);
  std::vector<float> got(kHeadDim);
  h3_buf.read_token_lossless_only(512U, ref.data());
  h3_buf.read_token(512U, guard, spike_dec.tier, got.data());
  float needle_err = 0.0f;
  for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
    needle_err = std::max(needle_err, std::fabs(ref[d] - got[d]));
  }
  check(needle_err == 0.0f,
        "Needle token 512 restored with bit-exact 0.0 error after instant fallback");

  // Step 3: Cooldown prevents premature re-compression for 4 steps
  for (std::uint32_t s = 0U; s < 4U; ++s) {
    auto cd = guard.evaluate_head(3U, kSeqLen, 0.01f, 0.0005f, 0.01f);
    check(cd.tier == ActiveHeadTier::Lossless, "Cooldown keeps Head 3 lossless");
    check(cd.reason == FallbackReason::CooldownActive, "Reason is CooldownActive");
  }
  // After cooldown expires, Head 3 safely re-enters TieredColdQ4_0
  auto recover = guard.evaluate_head(3U, kSeqLen, 0.01f, 0.0005f, 0.01f);
  check(recover.tier == ActiveHeadTier::TieredColdQ4_0,
        "Head 3 re-enables tiered compression after cooldown");

  // Step 4: KLD drift guard trip on Head 5 using real softmax logit KLD
  std::vector<float> logits_ref = {4.0f, 1.0f, 0.5f, 0.2f, -1.0f, 3.8f};
  std::vector<float> logits_bad = {3.2f, 1.4f, 0.9f, 0.1f, -0.5f, 4.4f};
  KldDriftMetrics kld_m =
      compute_logits_kld_metrics(logits_ref.data(), logits_bad.data(), logits_ref.size());
  check(kld_m.kld > cfg.kld_threshold, "Synthetic perturbed logits exceed KLD threshold");

  auto kld_dec = guard.evaluate_head(5U,
                                     kSeqLen,
                                     0.01f,
                                     static_cast<float>(kld_m.kld),
                                     static_cast<float>(kld_m.max_abs_value_drift));
  check(kld_dec.tier == ActiveHeadTier::Lossless, "Head 5 falls back on KLD trip");
  check(kld_dec.reason == FallbackReason::KldDriftGuardTripped,
        "Fallback reason is KldDriftGuardTripped");
  check(guard.head_state(5U).kld_guard_trips == 1U, "Head 5 kld_guard_trips == 1");

  std::cout << "[PASS] Needle-spike instant fallback (needle_err=" << needle_err
            << ", active_compressed=7/8) & KLD drift guard (kld=" << kld_m.kld << ")\n";
}

void test_32k_bandwidth_reduction_calculations() {
  constexpr std::uint32_t kSeq32K = 32768U;

  // Scenario A: 32L, 8 KV heads (GQA), head_dim=128, FP16 lossless baseline
  TieredKvConfig cfg_fp16{};
  cfg_fp16.enabled = true;
  cfg_fp16.sink_tokens = 64U;
  cfg_fp16.recent_window_tokens = 1024U;
  cfg_fp16.num_layers = 32U;
  cfg_fp16.num_kv_heads = 8U;
  cfg_fp16.head_dim = 128U;
  cfg_fp16.lossless_tier = LosslessTier::FP16;

  TieredKvCompressionGuard guard_fp16(cfg_fp16);
  BandwidthReport rep_fp16_all = guard_fp16.compute_bandwidth_report(kSeq32K, 8U);
  check(rep_fp16_all.sink_tokens_protected == 64U, "32K sink=64");
  check(rep_fp16_all.recent_tokens_protected == 1024U, "32K recent=1024");
  check(rep_fp16_all.cold_tokens == 31680U, "32K cold=31680");
  check(rep_fp16_all.baseline_bytes_per_step == 4294967296ULL,
        "32K FP16 baseline == 4096 MiB (4,294,967,296 B)");
  check(rep_fp16_all.tiered_bytes_per_step == 1310457856ULL,
        "32K FP16+Q4_0 tiered == 1249.75 MiB (1,310,457,856 B)");
  check(rep_fp16_all.bytes_saved_per_step == 2984509440ULL,
        "32K FP16 saved == 2846.25 MiB (2,984,509,440 B)");
  check_near(rep_fp16_all.bandwidth_reduction_pct, 69.488525390625, 1e-6,
             "32K FP16 BW reduction == 69.488525%");
  check_near(rep_fp16_all.bandwidth_speedup_x, 3.2774554791093585, 1e-6,
             "32K FP16 BW speedup == 3.2775x");

  // Scenario B: 1 of 8 heads tripped needle kill-switch (7/8 compressed)
  BandwidthReport rep_fp16_7of8 = guard_fp16.compute_bandwidth_report(kSeq32K, 7U);
  check_near(rep_fp16_7of8.bandwidth_reduction_pct, 69.488525390625 * 7.0 / 8.0, 1e-6,
             "32K FP16 7/8 heads compressed BW reduction == 60.802460%");

  // Scenario C: Q8_0 lossless baseline (1.0625 B/elem) -> Q8_0 hot + Q4_0 cold
  TieredKvConfig cfg_q8 = cfg_fp16;
  cfg_q8.lossless_tier = LosslessTier::Q8_0;
  TieredKvCompressionGuard guard_q8(cfg_q8);
  BandwidthReport rep_q8_all = guard_q8.compute_bandwidth_report(kSeq32K, 8U);
  check(rep_q8_all.baseline_bytes_per_step == 2281701376ULL,
        "32K Q8_0 baseline == 2176.00 MiB (2,281,701,376 B)");
  check(rep_q8_all.tiered_bytes_per_step == 1243611136ULL,
        "32K Q8_0+Q4_0 tiered == 1186.00 MiB (1,243,611,136 B)");
  check(rep_q8_all.bytes_saved_per_step == 1038090240ULL,
        "32K Q8_0 saved == 990.00 MiB (1,038,090,240 B)");
  check_near(rep_q8_all.bandwidth_reduction_pct, 45.49632352941177, 1e-6,
             "32K Q8_0 BW reduction == 45.496324%");
  check_near(rep_q8_all.bandwidth_speedup_x, 1.8347386172006746, 1e-6,
             "32K Q8_0 BW speedup == 1.8347x");

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "[PASS] 32K KV Bandwidth Reduction Verified (32L, 8 KV heads, head_dim=128):\n";
  std::cout << "  - FP16 baseline -> Tiered (8/8 heads): "
            << (static_cast<double>(rep_fp16_all.baseline_bytes_per_step) / (1024.0 * 1024.0))
            << " MiB -> "
            << (static_cast<double>(rep_fp16_all.tiered_bytes_per_step) / (1024.0 * 1024.0))
            << " MiB | Saved: "
            << (static_cast<double>(rep_fp16_all.bytes_saved_per_step) / (1024.0 * 1024.0))
            << " MiB (" << rep_fp16_all.bandwidth_reduction_pct << "%, "
            << rep_fp16_all.bandwidth_speedup_x << "x) | RX7800XT peak read: "
            << rep_fp16_all.rx7800xt_peak_read_ms_baseline << " ms -> "
            << rep_fp16_all.rx7800xt_peak_read_ms_tiered << " ms\n";
  std::cout << "  - FP16 baseline -> Tiered (7/8 heads, 1 needle fallback): "
            << (static_cast<double>(rep_fp16_7of8.tiered_bytes_per_step) / (1024.0 * 1024.0))
            << " MiB (" << rep_fp16_7of8.bandwidth_reduction_pct << "%, "
            << rep_fp16_7of8.bandwidth_speedup_x << "x)\n";
  std::cout << "  - Q8_0 baseline -> Tiered (8/8 heads): "
            << (static_cast<double>(rep_q8_all.baseline_bytes_per_step) / (1024.0 * 1024.0))
            << " MiB -> "
            << (static_cast<double>(rep_q8_all.tiered_bytes_per_step) / (1024.0 * 1024.0))
            << " MiB | Saved: "
            << (static_cast<double>(rep_q8_all.bytes_saved_per_step) / (1024.0 * 1024.0))
            << " MiB (" << rep_q8_all.bandwidth_reduction_pct << "%, "
            << rep_q8_all.bandwidth_speedup_x << "x) | RX7800XT peak read: "
            << rep_q8_all.rx7800xt_peak_read_ms_baseline << " ms -> "
            << rep_q8_all.rx7800xt_peak_read_ms_tiered << " ms\n";
}

}  // namespace

int main() {
  test_alignment_invariants();
  test_default_off_and_uncached_env();
  test_exact_sink_and_recent_lossless_preservation();
  test_needle_spike_instant_fallback_and_kld_guard();
  test_32k_bandwidth_reduction_calculations();

  if (g_failures != 0) {
    std::cerr << "R22 Lane 08 test suite FAILED with " << g_failures << " error(s).\n";
    return 1;
  }
  std::cout << "ALL R22 LANE 08 TESTS PASSED (0 failures).\n";
  return 0;
}

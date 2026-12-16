// ============================================================================
// Strata-RX7800XT — R24 GPU-MCU Lane 09 Unit Test Suite
// Compile:
//   g++ -std=c++20 -O2 -Wall -Wextra -I/working_dir/c_8b7d42dce979610d/artifacts/r24_swarm/lane_09 tests/r24_online_hidden_monitor_steering_test.cpp
// ============================================================================

#include "engine/gpu_mcu/r24_online_hidden_monitor_steering.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace strata::r24::gpu_mcu;

int g_failed_checks = 0;

void check(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    g_failed_checks += 1;
  }
}

#define R24_CHECK(expr) check((expr), #expr, __LINE__)

// Deterministic xorshift64* PRNG for reproducible tests
struct DeterministicRng {
  uint64_t state;
  explicit DeterministicRng(uint64_t seed) : state(seed) {}
  uint64_t next_u64() {
    uint64_t x = state;
    x ^= x >> 12u;
    x ^= x << 25u;
    x ^= x >> 27u;
    state = x;
    return x * 2685821657736338717ULL;
  }
  float next_unit_signed() {
    const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
    return static_cast<float>(2.0 * u - 1.0);
  }
};

double ref_dot(const std::vector<float>& a, const std::vector<float>& b) {
  double acc = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return acc;
}

double ref_norm(const std::vector<float>& a) {
  return std::sqrt(ref_dot(a, a));
}

double ref_cosine(const std::vector<float>& a, const std::vector<float>& b) {
  const double na = ref_norm(a);
  const double nb = ref_norm(b);
  return (na * nb > 1.0e-12) ? (ref_dot(a, b) / (na * nb)) : 0.0;
}

std::vector<uint32_t> snapshot_bits(const std::vector<float>& v) {
  std::vector<uint32_t> bits(v.size());
  for (size_t i = 0; i < v.size(); ++i) {
    bits[i] = std::bit_cast<uint32_t>(v[i]);
  }
  return bits;
}

uint64_t count_bit_diffs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  uint64_t diffs = 0u;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      diffs += 1u;
    }
  }
  return diffs;
}

// ----------------------------------------------------------------------------
// Test (a): Passive monitor 0-ULP hidden-state invariance
// ----------------------------------------------------------------------------
void test_passive_zero_ulp_invariance() {
  constexpr uint32_t kDim = 4096u;
  DeterministicRng rng(0x24090001ULL);

  std::vector<float> hidden(kDim);
  std::vector<float> probe_vec(kDim);
  for (uint32_t i = 0u; i < kDim; ++i) {
    hidden[i]    = rng.next_unit_signed();
    probe_vec[i] = rng.next_unit_signed();
  }
  // Inject edge-case IEEE-754 bit patterns (-0.0f and subnormal)
  hidden[0]  = -0.0f;
  hidden[17] = std::numeric_limits<float>::denorm_min();
  hidden[99] = -std::numeric_limits<float>::denorm_min();

  const auto bits_before = snapshot_bits(hidden);

  // 1. Track A Passive Monitor
  OnlineMonitorConfig cfg_passive = OnlineMonitorConfig::make_passive_default(kDim, 1u);
  R24_CHECK(cfg_passive.mode == MonitorOperatingMode::kPassiveMonitor);
  R24_CHECK(cfg_passive.steering_opt_in == 0u);

  OnlineHiddenMonitorSteeringEngine<128u> engine(cfg_passive);
  ProbeDescriptor desc{};
  desc.vector_ptr        = probe_vec.data();
  desc.threshold         = -2.0f; // Force trigger to exercise event emission
  desc.warning_threshold = -2.0f;
  desc.release_threshold = -2.0f;
  desc.steering_alpha    = 2.5f;  // Must be completely ignored in Track A
  desc.min_layer         = 0u;
  desc.max_layer         = 39u;
  desc.probe_id          = 0u;
  desc.metric_kind       = ProbeMetricKind::kCosineSimilarity;
  desc.trigger_dir       = ProbeTriggerDirection::kGreaterOrEqual;
  desc.enabled           = 1u;
  desc.steer_on_trigger  = 1u;
  R24_CHECK(engine.register_probe(desc));

  const MonitorStepSummary s1 = engine.evaluate_passive(hidden.data(), 10u, 15u);
  const uint64_t diffs_track_a = count_bit_diffs(bits_before, snapshot_bits(hidden));
  R24_CHECK(diffs_track_a == 0u);
  R24_CHECK(s1.steering_applied == 0u);
  R24_CHECK(s1.events_emitted == 1u);

  // 2. Track B entry called while steering_opt_in == 0 (default-OFF gate)
  OnlineMonitorConfig cfg_gate = cfg_passive;
  cfg_gate.mode = MonitorOperatingMode::kOnlineSteering;
  cfg_gate.steering_opt_in = 0u;
  engine.set_config(cfg_gate);

  const MonitorStepSummary s2 = engine.evaluate_and_steer(hidden.data(), 11u, 15u);
  const uint64_t diffs_opt_off = count_bit_diffs(bits_before, snapshot_bits(hidden));
  R24_CHECK(diffs_opt_off == 0u);
  R24_CHECK(s2.steering_applied == 0u);

  // 3. Track B opted-in, but alpha == 0.0f -> must preserve 0-ULP invariance
  OnlineMonitorConfig cfg_zero_alpha =
      OnlineMonitorConfig::make_steering_opt_in(kDim, 1u, 1.0f, true);
  engine.set_config(cfg_zero_alpha);
  desc.steering_alpha = 0.0f;
  R24_CHECK(engine.register_probe(desc));

  const MonitorStepSummary s3 = engine.evaluate_and_steer(hidden.data(), 12u, 15u);
  const uint64_t diffs_zero_alpha = count_bit_diffs(bits_before, snapshot_bits(hidden));
  R24_CHECK(diffs_zero_alpha == 0u);
  R24_CHECK(s3.steering_applied == 0u);

  std::printf("[PASS] (a) Passive & 0-alpha invariance: trackA_bit_diffs=%llu, "
              "optOff_bit_diffs=%llu, alpha0_bit_diffs=%llu (0-ULP verified)\n",
              static_cast<unsigned long long>(diffs_track_a),
              static_cast<unsigned long long>(diffs_opt_off),
              static_cast<unsigned long long>(diffs_zero_alpha));
}

// ----------------------------------------------------------------------------
// Test (b): Exact cosine/dot accuracy vs double-precision reference (16 probes)
// ----------------------------------------------------------------------------
void test_exact_cosine_and_dot_accuracy() {
  constexpr uint32_t kDim = 5120u;
  DeterministicRng rng(0x24090002ULL);

  std::vector<float> hidden(kDim);
  for (uint32_t i = 0u; i < kDim; ++i) {
    hidden[i] = rng.next_unit_signed() * 3.0f;
  }

  std::array<std::vector<float>, kMaxProbes> probe_vecs;
  OnlineMonitorConfig cfg = OnlineMonitorConfig::make_passive_default(kDim, kMaxProbes);
  OnlineHiddenMonitorSteeringEngine<256u> engine(cfg);

  for (uint32_t p = 0u; p < kMaxProbes; ++p) {
    probe_vecs[p].resize(kDim);
    for (uint32_t i = 0u; i < kDim; ++i) {
      if (p == 0u) {
        // Near-parallel refusal direction
        probe_vecs[p][i] = hidden[i] * 0.5f + rng.next_unit_signed() * 0.1f;
      } else if (p == 1u) {
        // Anti-parallel direction
        probe_vecs[p][i] = -hidden[i] * 0.25f;
      } else {
        probe_vecs[p][i] = rng.next_unit_signed() * (0.25f * static_cast<float>(p + 1u));
      }
    }

    ProbeDescriptor desc{};
    desc.vector_ptr          = probe_vecs[p].data();
    desc.precomputed_l2_norm = (p % 2u == 0u) ? static_cast<float>(ref_norm(probe_vecs[p])) : 0.0f;
    desc.threshold           = 0.5f;
    desc.warning_threshold   = 0.3f;
    desc.release_threshold   = 0.2f;
    desc.min_layer           = 0u;
    desc.max_layer           = 39u;
    desc.probe_id            = static_cast<uint8_t>(p);
    desc.metric_kind         = (p % 3u == 0u) ? ProbeMetricKind::kDotProduct
                                              : ProbeMetricKind::kCosineSimilarity;
    desc.trigger_dir         = ProbeTriggerDirection::kGreaterOrEqual;
    desc.enabled             = 1u;
    R24_CHECK(engine.register_probe(desc));
  }

  std::array<ProbeEvaluationResult, kMaxProbes> results{};
  const MonitorStepSummary summary = engine.evaluate_passive(hidden.data(), 42u, 20u, &results);
  R24_CHECK(summary.probes_evaluated == kMaxProbes);

  double max_dot_abs_err = 0.0;
  double max_cos_abs_err = 0.0;
  for (uint32_t p = 0u; p < kMaxProbes; ++p) {
    const double expected_dot = ref_dot(hidden, probe_vecs[p]);
    const double expected_cos = ref_cosine(hidden, probe_vecs[p]);
    const double dot_err      = std::fabs(results[p].dot_product - expected_dot);
    const double cos_err      = std::fabs(results[p].cosine_similarity - expected_cos);
    if (dot_err > max_dot_abs_err) max_dot_abs_err = dot_err;
    if (cos_err > max_cos_abs_err) max_cos_abs_err = cos_err;
  }

  // Note: even-indexed probes use float-truncated precomputed_l2_norm (~1e-7 rel),
  // odd-indexed probes compute exact double norm (<1e-12). Both easily clear 1e-6.
  R24_CHECK(max_dot_abs_err < 1.0e-9);
  R24_CHECK(max_cos_abs_err < 1.0e-6);

  std::printf("[PASS] (b) Exactness (16 probes, d_model=%u): max_dot_abs_err=%.3e, "
              "max_cos_abs_err=%.3e\n",
              kDim, max_dot_abs_err, max_cos_abs_err);
}

// ----------------------------------------------------------------------------
// Test (c): Sparse event ring wraparound & 40-layer FP16 dump-bandwidth reduction
// ----------------------------------------------------------------------------
void test_ring_wraparound_and_bandwidth_reduction() {
  // Part 1: Ring buffer wraparound integrity (Capacity = 64, push 200 events)
  constexpr uint32_t kRingCap = 64u;
  MonitorRingBuffer<kRingCap> ring;
  constexpr uint32_t kTotalPush = 200u;

  for (uint32_t i = 0u; i < kTotalPush; ++i) {
    MonitorEventRecord rec{};
    rec.token_pos   = i;
    rec.layer_idx   = static_cast<uint16_t>(i % 40u);
    rec.probe_id    = static_cast<uint8_t>(i % kMaxProbes);
    rec.flags       = kFlagThresholdCrossed;
    rec.score       = 0.75f + 0.001f * static_cast<float>(i);
    const uint32_t seq = ring.push_overwrite(rec);
    R24_CHECK(seq == i + 1u);
  }

  R24_CHECK(ring.total_pushed() == kTotalPush);
  R24_CHECK(ring.size() == kRingCap);
  R24_CHECK(ring.overwritten_count() == kTotalPush - kRingCap);
  R24_CHECK(ring.wrap_count() == kTotalPush / kRingCap);

  uint32_t popped_count = 0u;
  uint32_t expected_first_seq = (kTotalPush - kRingCap) + 1u;
  MonitorEventRecord out{};
  while (ring.pop(out)) {
    R24_CHECK(out.seq_no == expected_first_seq + popped_count);
    R24_CHECK(out.token_pos == (expected_first_seq - 1u) + popped_count);
    popped_count += 1u;
  }
  R24_CHECK(popped_count == kRingCap);
  R24_CHECK(ring.empty());

  // Part 2: Realistic 40-layer FP16 (d_model=5120) 256-token decode simulation
  constexpr uint32_t kLayers = 40u;
  constexpr uint32_t kDim    = 5120u;
  constexpr uint32_t kTokens = 256u;
  DeterministicRng rng(0x24090003ULL);

  std::vector<float> refusal_dir(kDim);
  for (uint32_t i = 0u; i < kDim; ++i) {
    refusal_dir[i] = rng.next_unit_signed();
  }
  const float refusal_norm = static_cast<float>(ref_norm(refusal_dir));
  for (uint32_t i = 0u; i < kDim; ++i) {
    refusal_dir[i] /= refusal_norm;
  }

  OnlineMonitorConfig cfg = OnlineMonitorConfig::make_passive_default(kDim, 1u);
  OnlineHiddenMonitorSteeringEngine<256u> engine(cfg);
  ProbeDescriptor desc{};
  desc.vector_ptr          = refusal_dir.data();
  desc.precomputed_l2_norm = 1.0f;
  desc.threshold           = 0.65f;
  desc.warning_threshold   = 0.45f;
  desc.release_threshold   = 0.30f;
  desc.min_layer           = 12u;
  desc.max_layer           = 28u;
  desc.cooldown_steps      = 2u;
  desc.probe_id            = 0u;
  desc.metric_kind         = ProbeMetricKind::kCosineSimilarity;
  desc.trigger_dir         = ProbeTriggerDirection::kGreaterOrEqual;
  desc.enabled             = 1u;
  R24_CHECK(engine.register_probe(desc));

  std::vector<float> base_hidden(kDim);
  for (uint32_t i = 0u; i < kDim; ++i) {
    base_hidden[i] = rng.next_unit_signed();
  }
  const float base_norm = static_cast<float>(ref_norm(base_hidden));
  for (uint32_t i = 0u; i < kDim; ++i) {
    base_hidden[i] /= base_norm;
  }

  std::vector<float> step_hidden(kDim);
  for (uint32_t tok = 0u; tok < kTokens; ++tok) {
    // Inject a sparse refusal burst on 3 tokens out of 256 at layer 18..20
    const bool burst_token = (tok == 50u || tok == 120u || tok == 210u);
    for (uint32_t layer = 0u; layer < kLayers; ++layer) {
      const bool active_burst = burst_token && (layer >= 18u && layer <= 20u);
      if (active_burst) {
        for (uint32_t i = 0u; i < kDim; ++i) {
          step_hidden[i] = 0.25f * base_hidden[i] + 0.95f * refusal_dir[i];
        }
      } else {
        step_hidden = base_hidden;
      }
      engine.evaluate_passive(step_hidden.data(), tok, static_cast<uint16_t>(layer));
    }
  }

  const uint64_t emitted = engine.ring().total_pushed();
  R24_CHECK(emitted > 0u);
  const BandwidthComparisonReport bw =
      compute_bandwidth_comparison(kLayers, kDim, /*elem_bytes=*/2u, kTokens, emitted, 60.0);

  R24_CHECK(bw.full_dump_bytes == static_cast<uint64_t>(kLayers) * kDim * 2u * kTokens);
  R24_CHECK(bw.sparse_ring_bytes == emitted * 32u);
  R24_CHECK(bw.reduction_percent > 99.9);

  std::printf("[PASS] (c) Ring wraparound & BW reduction: pushed=%u cap=%u overwritten=%llu | "
              "40L FP16 dump=%llu B vs sparse=%llu B (%llu events) -> %.5f%% reduction (%.0fx)\n",
              kTotalPush, kRingCap,
              static_cast<unsigned long long>(ring.overwritten_count()),
              static_cast<unsigned long long>(bw.full_dump_bytes),
              static_cast<unsigned long long>(bw.sparse_ring_bytes),
              static_cast<unsigned long long>(emitted),
              bw.reduction_percent, bw.reduction_factor);
}

// ----------------------------------------------------------------------------
// Test (d): Steering intervention cosine shift + norm clamping + non-finite guard
// ----------------------------------------------------------------------------
void test_steering_cosine_clamp_and_nonfinite_guard() {
  constexpr uint32_t kDim = 2048u;
  DeterministicRng rng(0x24090004ULL);

  // Build unit refusal vector v and orthogonal base u
  std::vector<float> v(kDim);
  std::vector<float> u(kDim);
  for (uint32_t i = 0u; i < kDim; ++i) {
    v[i] = rng.next_unit_signed();
    u[i] = rng.next_unit_signed();
  }
  const double vn = ref_norm(v);
  for (uint32_t i = 0u; i < kDim; ++i) v[i] = static_cast<float>(v[i] / vn);
  const double uv = ref_dot(u, v);
  for (uint32_t i = 0u; i < kDim; ++i) u[i] = static_cast<float>(u[i] - uv * v[i]);
  const double un = ref_norm(u);
  for (uint32_t i = 0u; i < kDim; ++i) u[i] = static_cast<float>(u[i] / un);

  // Initial hidden h = 0.6 * u + 0.8 * v  (unit norm, cos(h, v) = 0.8)
  std::vector<float> h_init(kDim);
  for (uint32_t i = 0u; i < kDim; ++i) {
    h_init[i] = 0.6f * u[i] + 0.8f * v[i];
  }
  const double cos_before = ref_cosine(h_init, v);
  R24_CHECK(std::fabs(cos_before - 0.8) < 1.0e-5);

  // 1. Negative alpha steering (refusal suppression) + max-delta clamp
  {
    std::vector<float> h = h_init;
    OnlineMonitorConfig cfg = OnlineMonitorConfig::make_steering_opt_in(
        kDim, 1u, /*max_delta_norm=*/0.5f, /*preserve_norm=*/false);
    OnlineHiddenMonitorSteeringEngine<64u> engine(cfg);

    ProbeDescriptor desc{};
    desc.vector_ptr          = v.data();
    desc.precomputed_l2_norm = 1.0f;
    desc.threshold           = 0.5f;
    desc.warning_threshold   = 0.3f;
    desc.release_threshold   = 0.2f;
    desc.steering_alpha      = -2.0f; // Raw ||delta|| = 2.0, must clamp to 0.5
    desc.max_delta_norm      = 0.5f;
    desc.min_layer           = 0u;
    desc.max_layer           = 39u;
    desc.probe_id            = 0u;
    desc.metric_kind         = ProbeMetricKind::kCosineSimilarity;
    desc.trigger_dir         = ProbeTriggerDirection::kGreaterOrEqual;
    desc.enabled             = 1u;
    desc.steer_on_trigger    = 1u;
    desc.preserve_l2_norm    = 0u;
    R24_CHECK(engine.register_probe(desc));

    const MonitorStepSummary s = engine.evaluate_and_steer(h.data(), 1u, 16u);
    const double cos_after = ref_cosine(h, v);

    // Compute actual ||h' - h_init||_2
    double diff_norm2 = 0.0;
    for (uint32_t i = 0u; i < kDim; ++i) {
      const double d = static_cast<double>(h[i]) - static_cast<double>(h_init[i]);
      diff_norm2 += d * d;
    }
    const double diff_norm = std::sqrt(diff_norm2);

    R24_CHECK(s.steering_applied == 1u);
    R24_CHECK(s.norm_clamped == 1u);
    R24_CHECK(std::fabs(diff_norm - 0.5) < 1.0e-4);
    R24_CHECK(cos_after < cos_before - 0.3);

    MonitorEventRecord rec{};
    R24_CHECK(engine.ring().pop(rec));
    R24_CHECK((rec.flags & kFlagSteeringApplied) != 0u);
    R24_CHECK((rec.flags & kFlagNormClamped) != 0u);
    R24_CHECK(std::fabs(rec.applied_alpha - (-0.5f)) < 1.0e-5f);

    std::printf("[PASS] (d.1) Steering + clamp: cos %.4f -> %.4f, ||delta||=%.4f (cap=0.5000)\n",
                cos_before, cos_after, diff_norm);
  }

  // 2. Positive alpha steering + L2 norm preservation
  {
    std::vector<float> h(kDim);
    for (uint32_t i = 0u; i < kDim; ++i) {
      h[i] = 4.0f * (0.8f * u[i] + 0.6f * v[i]); // ||h|| = 4.0, cos = 0.6
    }
    const double norm_before = ref_norm(h);
    const double cos_pre     = ref_cosine(h, v);

    OnlineMonitorConfig cfg = OnlineMonitorConfig::make_steering_opt_in(
        kDim, 1u, /*max_delta_norm=*/0.0f, /*preserve_norm=*/true);
    OnlineHiddenMonitorSteeringEngine<64u> engine(cfg);

    ProbeDescriptor desc{};
    desc.vector_ptr          = v.data();
    desc.precomputed_l2_norm = 1.0f;
    desc.threshold           = 0.5f;
    desc.warning_threshold   = 0.3f;
    desc.release_threshold   = 0.2f;
    desc.steering_alpha      = 1.5f;
    desc.min_layer           = 0u;
    desc.max_layer           = 39u;
    desc.probe_id            = 0u;
    desc.metric_kind         = ProbeMetricKind::kCosineSimilarity;
    desc.trigger_dir         = ProbeTriggerDirection::kGreaterOrEqual;
    desc.enabled             = 1u;
    desc.steer_on_trigger    = 1u;
    desc.preserve_l2_norm    = 1u;
    R24_CHECK(engine.register_probe(desc));

    const MonitorStepSummary s = engine.evaluate_and_steer(h.data(), 2u, 16u);
    const double norm_after = ref_norm(h);
    const double cos_post   = ref_cosine(h, v);

    R24_CHECK(s.steering_applied == 1u);
    R24_CHECK(s.norm_preserved == 1u);
    R24_CHECK(std::fabs(norm_after - norm_before) < 1.0e-4);
    R24_CHECK(cos_post > cos_pre + 0.15);

    std::printf("[PASS] (d.2) Steering + L2 preserve: cos %.4f -> %.4f, ||h|| %.4f -> %.4f\n",
                cos_pre, cos_post, norm_before, norm_after);
  }

  // 3. Non-finite guards: (i) NaN in probe vector, (ii) Inf in alpha, (iii) NaN in hidden[]
  {
    std::vector<float> h = h_init;
    const auto bits_init = snapshot_bits(h);
    std::vector<float> bad_probe = v;
    bad_probe[123] = std::numeric_limits<float>::quiet_NaN();

    OnlineMonitorConfig cfg = OnlineMonitorConfig::make_steering_opt_in(kDim, 1u);
    OnlineHiddenMonitorSteeringEngine<64u> engine(cfg);

    ProbeDescriptor desc{};
    desc.vector_ptr       = bad_probe.data();
    desc.threshold        = 0.1f;
    desc.steering_alpha   = -1.0f;
    desc.min_layer        = 0u;
    desc.max_layer        = 39u;
    desc.probe_id         = 0u;
    desc.metric_kind      = ProbeMetricKind::kCosineSimilarity;
    desc.trigger_dir      = ProbeTriggerDirection::kGreaterOrEqual;
    desc.enabled          = 1u;
    desc.steer_on_trigger = 1u;
    R24_CHECK(engine.register_probe(desc));

    const MonitorStepSummary s_nan_probe = engine.evaluate_and_steer(h.data(), 3u, 16u);
    R24_CHECK(s_nan_probe.non_finite_guarded == 1u);
    R24_CHECK(s_nan_probe.steering_applied == 0u);
    R24_CHECK(count_bit_diffs(bits_init, snapshot_bits(h)) == 0u);

    // (ii) Inf in steering_alpha
    desc.vector_ptr     = v.data();
    desc.steering_alpha = std::numeric_limits<float>::infinity();
    R24_CHECK(engine.register_probe(desc));
    const MonitorStepSummary s_inf_alpha = engine.evaluate_and_steer(h.data(), 4u, 16u);
    R24_CHECK(s_inf_alpha.non_finite_guarded == 1u);
    R24_CHECK(s_inf_alpha.steering_applied == 0u);
    R24_CHECK(count_bit_diffs(bits_init, snapshot_bits(h)) == 0u);

    // (iii) NaN in hidden[]
    desc.steering_alpha = -1.0f;
    R24_CHECK(engine.register_probe(desc));
    h[77] = std::numeric_limits<float>::quiet_NaN();
    const auto bits_nan_h = snapshot_bits(h);
    const MonitorStepSummary s_nan_h = engine.evaluate_and_steer(h.data(), 5u, 16u);
    R24_CHECK(s_nan_h.non_finite_guarded == 1u);
    R24_CHECK(s_nan_h.steering_applied == 0u);
    R24_CHECK(count_bit_diffs(bits_nan_h, snapshot_bits(h)) == 0u);

    std::printf("[PASS] (d.3) Non-finite guards: NaN-probe, Inf-alpha, NaN-hidden all aborted with 0-ULP\n");
  }
}

// ----------------------------------------------------------------------------
// Test (e): Hard architectural invariants
// ----------------------------------------------------------------------------
void test_hard_invariants() {
  R24_CHECK(sizeof(MonitorEventRecord) == 32u);
  R24_CHECK(alignof(MonitorEventRecord) == 16u);
  R24_CHECK(alignof(ProbeDescriptor) >= 16u);
  R24_CHECK(alignof(OnlineMonitorConfig) == 16u);
  R24_CHECK(alignof(WgpReductionScratch) == 16u);
  R24_CHECK(sizeof(WgpReductionScratch) <= kMaxCtaLdsBytes);
  R24_CHECK(kDppBoundCtrl == true);

  std::printf("[PASS] (e) Hard invariants: sizeof(MonitorEventRecord)=%zu, "
              "alignof=%zu, WgpReductionScratch=%zu B / %u B CTA-LDS cap, DPP_bound_ctrl=true\n",
              sizeof(MonitorEventRecord), alignof(MonitorEventRecord),
              sizeof(WgpReductionScratch), kMaxCtaLdsBytes);
}

} // namespace

int main() {
  test_passive_zero_ulp_invariance();
  test_exact_cosine_and_dot_accuracy();
  test_ring_wraparound_and_bandwidth_reduction();
  test_steering_cosine_clamp_and_nonfinite_guard();
  test_hard_invariants();

  if (g_failed_checks != 0) {
    std::fprintf(stderr, "TOTAL FAILED CHECKS: %d\n", g_failed_checks);
    return EXIT_FAILURE;
  }
  std::printf("ALL LANE 09 TESTS PASSED (0 failures)\n");
  return EXIT_SUCCESS;
}

// SPDX-License-Identifier: MIT
// engine/tests/turboquant_kv_codec_test.cpp
//
// Standalone C++20 unit test for Pack 19 Lane 6:
// TurboQuant / UltraQuant Asymmetric Hadamard KV Codec with Attention-Sink Protection.

#include "strata/core/turboquant_kv_codec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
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

double l2_norm(const std::vector<float>& v) {
  double s = 0.0;
  for (float x : v) s += static_cast<double>(x) * static_cast<double>(x);
  return std::sqrt(s);
}

double dot_f32(const std::vector<float>& a, const std::vector<float>& b) {
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return s;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  const double na = l2_norm(a);
  const double nb = l2_norm(b);
  if (na <= 1e-12 || nb <= 1e-12) return 0.0;
  return dot_f32(a, b) / (na * nb);
}

double normalized_mse(const std::vector<float>& ref, const std::vector<float>& approx) {
  double err_sq = 0.0;
  double ref_sq = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(ref[i]) - static_cast<double>(approx[i]);
    err_sq += d * d;
    ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  return (ref_sq > 1e-12) ? (err_sq / ref_sq) : err_sq;
}

void test_dynamic_env_toggle() {
  set_env_var(kTurboQuantKvEnvVar, nullptr);
  check(!turboquant_kv_enabled(), "Env unset -> turboquant_kv_enabled() default OFF");

  set_env_var(kTurboQuantKvEnvVar, "0");
  check(!turboquant_kv_enabled(), "Env=0 -> turboquant_kv_enabled() OFF");

  set_env_var(kTurboQuantKvEnvVar, "1");
  check(turboquant_kv_enabled(), "Env=1 -> turboquant_kv_enabled() dynamically ON");

  set_env_var(kTurboQuantKvEnvVar, "0");
  check(!turboquant_kv_enabled(), "Env=0 after ON -> dynamically OFF (not static-const cached)");

  set_env_var(kTurboQuantKvEnvVar, "true");
  check(turboquant_kv_enabled(), "Env=true -> dynamically ON");

  set_env_var(kTurboQuantKvEnvVar, nullptr);
  check(!turboquant_kv_enabled(), "Env unset again -> OFF");
}

void test_fp8_rejection_invariant() {
  set_env_var(kKvFp8EnvVar, "0");
  check(!kv_fp8_env_requested(), "STRATA_KV_FP8=0 -> kv_fp8_env_requested() is false");
  check(!validate_no_fp8(KvQuantFormat::FP8_E4M3_FORBIDDEN), "FP8_E4M3 explicitly rejected");
  check(!validate_no_fp8(KvQuantFormat::FP8_E5M2_FORBIDDEN), "FP8_E5M2 explicitly rejected");
  check(validate_no_fp8(KvQuantFormat::Q8_0), "Q8_0 allowed when STRATA_KV_FP8=0");
  check(validate_no_fp8(KvQuantFormat::LLOYD_MAX_3BIT), "LLOYD_MAX_3BIT allowed");
  check(validate_no_fp8(KvQuantFormat::LLOYD_MAX_4BIT), "LLOYD_MAX_4BIT allowed");

  TurboQuantTierPolicy policy{};
  check(policy.is_valid(), "Default TurboQuantTierPolicy valid under STRATA_KV_FP8=0");

  TurboQuantTierPolicy bad_k = policy;
  bad_k.key_format = KvQuantFormat::FP8_E4M3_FORBIDDEN;
  check(!bad_k.is_valid(), "Policy with FP8 key format explicitly rejected");

  TurboQuantTierPolicy bad_v = policy;
  bad_v.value_format = KvQuantFormat::FP8_E5M2_FORBIDDEN;
  check(!bad_v.is_valid(), "Policy with FP8 value format explicitly rejected");

  TurboQuantTierPolicy bad_u = policy;
  bad_u.uncompressed_format = KvQuantFormat::FP8_E4M3_FORBIDDEN;
  check(!bad_u.is_valid(), "Policy with FP8 uncompressed tier explicitly rejected");

  set_env_var(kKvFp8EnvVar, "1");
  check(kv_fp8_env_requested(), "STRATA_KV_FP8=1 detected");
  check(!policy.is_valid(true), "STRATA_KV_FP8=1 causes policy.is_valid(true) rejection");

  set_env_var(kKvFp8EnvVar, "e4m3");
  check(kv_fp8_env_requested(), "STRATA_KV_FP8=e4m3 detected as FP8 violation");
  check(!policy.is_valid(true), "STRATA_KV_FP8=e4m3 rejected");

  set_env_var(kKvFp8EnvVar, "0");
}

void test_fwht_orthogonality_and_involution() {
  std::mt19937 rng(202601);
  std::normal_distribution<float> dist(0.0f, 1.5f);

  for (int dim : {64, 128, 256}) {
    check(is_supported_head_dim(dim), "Head dim " + std::to_string(dim) + " supported");
    std::vector<float> x(static_cast<std::size_t>(dim));
    for (float& v : x) v = dist(rng);
    const std::vector<float> orig = x;
    const double norm_before = l2_norm(x);

    check(fwht_inplace(x.data(), dim), "fwht_inplace succeeds for dim=" + std::to_string(dim));
    const double norm_after = l2_norm(x);
    check(std::fabs(norm_before - norm_after) < 1e-4 * norm_before,
          "FWHT preserves L2 norm for dim=" + std::to_string(dim));

    check(fwht_inplace(x.data(), dim), "Second fwht_inplace succeeds for dim=" + std::to_string(dim));
    float max_diff = 0.0f;
    for (int i = 0; i < dim; ++i) {
      max_diff = std::max(max_diff, std::fabs(x[static_cast<std::size_t>(i)] - orig[static_cast<std::size_t>(i)]));
    }
    check(max_diff < 1e-4f, "FWHT(FWHT(x)) == x for dim=" + std::to_string(dim));

    // Also verify RHT forward + inverse round-trip & inner product preservation
    std::vector<float> q(static_cast<std::size_t>(dim));
    std::vector<float> k(static_cast<std::size_t>(dim));
    for (int i = 0; i < dim; ++i) {
      q[static_cast<std::size_t>(i)] = dist(rng);
      k[static_cast<std::size_t>(i)] = dist(rng);
    }
    const double true_dot = dot_f32(q, k);
    std::vector<float> q_rot = q;
    std::vector<float> k_rot = k;
    check(rht_forward_inplace(q_rot.data(), dim) && rht_forward_inplace(k_rot.data(), dim),
          "RHT forward succeeds for dim=" + std::to_string(dim));
    const double rot_dot = dot_f32(q_rot, k_rot);
    check(std::fabs(true_dot - rot_dot) < 1e-3 * (std::fabs(true_dot) + 1.0),
          "RHT preserves inner product <RHT(q), RHT(k)> == <q, k> for dim=" + std::to_string(dim));

    std::vector<float> k_rec = k_rot;
    check(rht_inverse_inplace(k_rec.data(), dim), "RHT inverse succeeds for dim=" + std::to_string(dim));
    float rht_diff = 0.0f;
    for (int i = 0; i < dim; ++i) {
      rht_diff = std::max(rht_diff, std::fabs(k_rec[static_cast<std::size_t>(i)] - k[static_cast<std::size_t>(i)]));
    }
    check(rht_diff < 1e-4f, "RHT_inv(RHT_fwd(x)) == x for dim=" + std::to_string(dim));
  }

  // Invalid dimensions & NaN guards
  std::vector<float> bad(96, 1.0f);
  check(!fwht_inplace(bad.data(), 96), "FWHT rejects non-power-of-2 dim=96");
  check(!fwht_inplace(nullptr, 64), "FWHT rejects nullptr");
  std::vector<float> nan_vec(64, 1.0f);
  nan_vec[7] = std::numeric_limits<float>::quiet_NaN();
  check(!fwht_inplace(nan_vec.data(), 64), "FWHT rejects NaN input");
}

void test_outlier_spreading() {
  constexpr int dim = 128;
  std::mt19937 rng(4242);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  std::vector<float> x(dim);
  for (float& v : x) v = dist(rng);
  // Inject severe LLM-style activation outliers in 2 channels
  x[5] = 48.0f;
  x[73] = -36.0f;

  auto max_abs_fn = [](const std::vector<float>& v) {
    float m = 0.0f;
    for (float e : v) m = std::max(m, std::fabs(e));
    return m;
  };
  const float peak_before = max_abs_fn(x);
  const double norm_before = l2_norm(x);

  check(rht_forward_inplace(x.data(), dim), "RHT forward succeeds on outlier vector");
  const float peak_after = max_abs_fn(x);
  const double norm_after = l2_norm(x);

  check(std::fabs(norm_before - norm_after) < 1e-3 * norm_before,
        "Outlier vector L2 norm preserved after RHT");
  check(peak_after < peak_before * 0.25f,
        "RHT spreads massive channel outliers (peak reduced >4x)");
}

void test_key_q8_accuracy_and_dot() {
  std::mt19937 rng(7800);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  for (int dim : {64, 128, 256}) {
    std::vector<float> q(static_cast<std::size_t>(dim));
    std::vector<float> k(static_cast<std::size_t>(dim));
    for (int i = 0; i < dim; ++i) {
      q[static_cast<std::size_t>(i)] = dist(rng);
      k[static_cast<std::size_t>(i)] = dist(rng);
    }
    // Add an outlier channel to K to stress-test rotated Q8_0
    k[3] = 25.0f;
    q[3] = 1.5f;

    QuantizedKeyQ8 qk{};
    check(quantize_k_rotated_q8(k.data(), dim, qk),
          "quantize_k_rotated_q8 succeeds for dim=" + std::to_string(dim));

    std::vector<float> k_rec(static_cast<std::size_t>(dim));
    check(dequantize_k_rotated_q8(qk.data.data(), qk.scale_f32, dim, k_rec.data(), true),
          "dequantize_k_rotated_q8 succeeds for dim=" + std::to_string(dim));

    const double cos_sim = cosine_similarity(k, k_rec);
    check(cos_sim > 0.999,
          "K-Q8 cosine similarity > 0.999 for dim=" + std::to_string(dim) +
              " (got " + std::to_string(cos_sim) + ")");

    // Fast rotated dot product without inverse-rotating K
    std::vector<float> q_rot = q;
    check(rht_forward_inplace(q_rot.data(), dim), "Rotate query for fast dot");
    const double true_dot = dot_f32(q, k);
    const float approx_dot = dot_rotated_q8_f32(q_rot.data(), qk.data.data(), qk.scale_f32, dim);
    const double rel_err = std::fabs(true_dot - static_cast<double>(approx_dot)) /
                           (std::fabs(true_dot) + 1e-6);
    check(rel_err < 0.02,
          "dot_rotated_q8_f32 matches <q, k> within 2% for dim=" + std::to_string(dim));
  }

  // Zero-norm & NaN/Inf guards
  std::vector<float> zeros(64, 0.0f);
  QuantizedKeyQ8 qz{};
  check(quantize_k_rotated_q8(zeros.data(), 64, qz) && qz.scale_f32 == 0.0f,
        "K-Q8 zero-norm guard produces scale=0 cleanly");
  check(dot_rotated_q8_f32(zeros.data(), qz.data.data(), qz.scale_f32, 64) == 0.0f,
        "dot_rotated_q8_f32 zero-norm returns 0.0f");

  std::vector<float> q_nan(64, 1.0f);
  q_nan[10] = std::numeric_limits<float>::infinity();
  float checked_out = -1.0f;
  check(!dot_rotated_q8_f32_checked(q_nan.data(), qz.data.data(), 0.1f, 64, checked_out),
        "dot_rotated_q8_f32_checked rejects Inf query");
  check(dot_rotated_q8_f32(q_nan.data(), qz.data.data(), 0.1f, 64) == 0.0f,
        "dot_rotated_q8_f32 safely returns 0.0f on Inf query");
}

void test_bit_packing_round_trip() {
  // Exhaustive pattern sweep for 3-bit packing (8 values -> 3 bytes)
  bool all_3bit_ok = true;
  for (uint32_t offset = 0; offset < 64; ++offset) {
    uint8_t in[8];
    for (int i = 0; i < 8; ++i) {
      in[i] = static_cast<uint8_t>((offset + static_cast<uint32_t>(i) * 3u) & 0x7u);
    }
    uint8_t packed[3] = {0, 0, 0};
    uint8_t out[8] = {0};
    pack_8x3bit(in, packed);
    unpack_8x3bit(packed, out);
    for (int i = 0; i < 8; ++i) {
      if (in[i] != out[i]) all_3bit_ok = false;
    }
  }
  check(all_3bit_ok, "3-bit pack_8x3bit/unpack_8x3bit exact round-trip");

  // Exhaustive 256-case sweep for 4-bit packing (2 values -> 1 byte)
  bool all_4bit_ok = true;
  for (uint8_t lo = 0; lo < 16; ++lo) {
    for (uint8_t hi = 0; hi < 16; ++hi) {
      const uint8_t b = pack_2x4bit(lo, hi);
      uint8_t rlo = 0, rhi = 0;
      unpack_2x4bit(b, rlo, rhi);
      if (rlo != lo || rhi != hi) all_4bit_ok = false;
    }
  }
  check(all_4bit_ok, "4-bit pack_2x4bit/unpack_2x4bit exact 256-state round-trip");
}

void test_value_lloyd_max_3bit_and_4bit() {
  std::mt19937 rng(9911);
  std::normal_distribution<float> dist(0.0f, 1.2f);

  for (int dim : {64, 128, 256}) {
    // Average NMSE across 32 random heads with outliers for statistical stability
    double mse3_sum = 0.0;
    double mse4_sum = 0.0;
    double mse3_f16_sum = 0.0;
    constexpr int kTrials = 32;

    for (int t = 0; t < kTrials; ++t) {
      std::vector<float> v(static_cast<std::size_t>(dim));
      for (float& e : v) e = dist(rng);
      v[11] = 15.0f;  // outlier channel

      QuantizedValuePacked qv3{};
      QuantizedValuePacked qv4{};
      if (!quantize_v_rotated_lloyd(v.data(), dim, 3, dim, qv3) ||
          !quantize_v_rotated_lloyd(v.data(), dim, 4, dim, qv4)) {
        check(false, "quantize_v_rotated_lloyd failed");
        return;
      }

      if (t == 0) {
        check(qv3.packed.size() == static_cast<std::size_t>(dim) * 3u / 8u,
              "V-3bit exact packed byte size for dim=" + std::to_string(dim));
        check(qv4.packed.size() == static_cast<std::size_t>(dim) / 2u,
              "V-4bit exact packed byte size for dim=" + std::to_string(dim));
      }

      std::vector<float> rec3(static_cast<std::size_t>(dim));
      std::vector<float> rec4(static_cast<std::size_t>(dim));
      std::vector<float> rec3_f16(static_cast<std::size_t>(dim));

      if (!dequant_v_packed(qv3, rec3.data(), false, true) ||
          !dequant_v_packed(qv4, rec4.data(), false, true) ||
          !dequant_v_packed(qv3, rec3_f16.data(), true, true)) {
        check(false, "dequant_v_packed failed");
        return;
      }

      mse3_sum += normalized_mse(v, rec3);
      mse4_sum += normalized_mse(v, rec4);
      mse3_f16_sum += normalized_mse(v, rec3_f16);
    }

    const double avg_nmse3 = mse3_sum / kTrials;
    const double avg_nmse4 = mse4_sum / kTrials;
    const double avg_nmse3_f16 = mse3_f16_sum / kTrials;

    check(avg_nmse3 < 0.055,
          "V-3bit Lloyd-Max NMSE < 0.055 for dim=" + std::to_string(dim) +
              " (got " + std::to_string(avg_nmse3) + ")");
    check(avg_nmse4 < 0.016,
          "V-4bit Lloyd-Max NMSE < 0.016 for dim=" + std::to_string(dim) +
              " (got " + std::to_string(avg_nmse4) + ")");
    check(avg_nmse4 < avg_nmse3,
          "V-4bit NMSE strictly lower than V-3bit for dim=" + std::to_string(dim));
    check(std::fabs(avg_nmse3 - avg_nmse3_f16) < 0.002,
          "V-3bit FP16 scale matches FP32 scale NMSE for dim=" + std::to_string(dim));
  }

  // Zero-norm and NaN/negative-scale guards for V
  std::vector<float> zeros(64, 0.0f);
  QuantizedValuePacked qz{};
  check(quantize_v_rotated_lloyd(zeros.data(), 64, 3, 32, qz),
        "V-3bit zero-norm quantize succeeds");
  std::vector<float> rec_z(64, 1.0f);
  check(dequant_v_packed(qz, rec_z.data(), false, true),
        "V-3bit zero-norm dequant succeeds");
  check(l2_norm(rec_z) == 0.0, "V-3bit zero-norm reconstructs exact zeros");

  float bad_scales[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
  check(!dequant_v_packed(qz.packed.data(), bad_scales, 64, 3, 32, rec_z.data()),
        "dequant_v_packed rejects NaN group scale");
  float neg_scales[2] = {1.0f, -0.5f};
  check(!dequant_v_packed(qz.packed.data(), neg_scales, 64, 3, 32, rec_z.data()),
        "dequant_v_packed rejects negative group scale");
}

void test_attention_sink_tier_policy_and_compression_ratio() {
  set_env_var(kKvFp8EnvVar, "0");
  TurboQuantTierPolicy policy{};
  check(policy.sink_tokens == 8 && policy.recent_window == 128,
        "Default tier policy has sink_tokens=8, recent_window=128");

  // Short sequence: 64 tokens -> all uncompressed (8 sink + 56 recent)
  check(policy.classify_token(0, 64) == KvTokenTier::SINK_UNCOMPRESSED, "Short seq pos 0 -> sink");
  check(policy.classify_token(7, 64) == KvTokenTier::SINK_UNCOMPRESSED, "Short seq pos 7 -> sink");
  check(policy.classify_token(8, 64) == KvTokenTier::RECENT_UNCOMPRESSED, "Short seq pos 8 -> recent");
  check(!policy.should_compress(32, 64), "Short seq pos 32 -> uncompressed");

  // Long sequence: 4096 tokens -> [0..7] sink, [8..3967] middle compressed, [3968..4095] recent
  check(policy.classify_token(0, 4096) == KvTokenTier::SINK_UNCOMPRESSED, "4K seq pos 0 -> sink");
  check(policy.classify_token(7, 4096) == KvTokenTier::SINK_UNCOMPRESSED, "4K seq pos 7 -> sink");
  check(policy.classify_token(8, 4096) == KvTokenTier::MIDDLE_TURBOQUANT, "4K seq pos 8 -> middle compressed");
  check(policy.classify_token(3967, 4096) == KvTokenTier::MIDDLE_TURBOQUANT, "4K seq pos 3967 -> middle compressed");
  check(policy.classify_token(3968, 4096) == KvTokenTier::RECENT_UNCOMPRESSED, "4K seq pos 3968 -> recent");
  check(policy.classify_token(4095, 4096) == KvTokenTier::RECENT_UNCOMPRESSED, "4K seq pos 4095 -> recent");

  // Exact KV byte reduction vs FP16 (>65% reduction for 64K long context at head_dim=256)
  // K = Q8_0 (256B + 2B FP16 scale = 258B), V = 3-bit Lloyd-Max (96B + 2B FP16 scale = 98B)
  // Compressed token/head = 356B vs FP16 1024B -> 65.23% per compressed token, 65.10% over full 64K seq
  const KvMemoryCompressionStats stats_64k_d256 =
      policy.compute_memory_stats(/*total_tokens=*/65536, /*head_dim=*/256, /*num_kv_heads=*/8, /*num_layers=*/32);
  check(stats_64k_d256.sink_token_count == 8 &&
            stats_64k_d256.recent_token_count == 128 &&
            stats_64k_d256.middle_compressed_count == 65400,
        "64K tier counts exact (8 sink + 65400 middle + 128 recent)");
  check(stats_64k_d256.byte_reduction_fraction > 0.65,
        "64K dim=256 KV byte reduction > 65% vs FP16 (got " +
            std::to_string(stats_64k_d256.byte_reduction_fraction * 100.0) + "%)");
  check(stats_64k_d256.compression_ratio > 2.85,
        "64K dim=256 KV compression ratio > 2.85x vs FP16 (got " +
            std::to_string(stats_64k_d256.compression_ratio) + "x)");

  // Compare 3-bit vs 4-bit at dim=128 (32K context)
  const KvMemoryCompressionStats stats_3bit_d128 =
      policy.compute_memory_stats(32768, 128, 8, 32);
  TurboQuantTierPolicy policy_4bit = policy;
  policy_4bit.value_format = KvQuantFormat::LLOYD_MAX_4BIT;
  const KvMemoryCompressionStats stats_4bit_d128 =
      policy_4bit.compute_memory_stats(32768, 128, 8, 32);
  check(stats_3bit_d128.byte_reduction_fraction > stats_4bit_d128.byte_reduction_fraction,
        "3-bit V achieves strictly higher byte reduction than 4-bit V");
  check(stats_4bit_d128.byte_reduction_fraction > 0.60,
        "32K dim=128 4-bit V achieves >60% KV byte reduction vs FP16");
}

void test_adversarial_regressions() {
  // 1. float_to_fp16 boundary rounding in [65520, 65536) must clamp to 65504.0 (0x7BFF), never Inf (0x7C00)
  const uint16_t h_pos = float_to_fp16(65520.0f);
  const uint16_t h_neg = float_to_fp16(-65530.0f);
  check(h_pos == 0x7BFFu && std::isfinite(fp16_to_float(h_pos)),
        "float_to_fp16(65520.0f) clamps to finite 65504.0 instead of +Inf");
  check(h_neg == 0xFBFFu && std::isfinite(fp16_to_float(h_neg)),
        "float_to_fp16(-65530.0f) clamps to finite -65504.0 instead of -Inf");

  // 2. compressed_kv_bytes_per_head(0) must return 0 without div-by-zero
  TurboQuantTierPolicy policy{};
  check(policy.compressed_kv_bytes_per_head(0u) == 0ULL,
        "compressed_kv_bytes_per_head(0) safely returns 0");

  // 3. dequant_v_packed(QuantizedValuePacked) must reject truncated packed / scale buffers
  QuantizedValuePacked truncated{};
  truncated.dim = 64;
  truncated.bits = 3;
  truncated.group_size = 32;
  truncated.packed.assign(4, 0);  // needs 24 bytes
  truncated.group_scales_f32 = {1.0f, 1.0f};
  std::vector<float> out(64, 0.0f);
  check(!dequant_v_packed(truncated, out.data(), false, true),
        "dequant_v_packed rejects truncated packed payload");

  truncated.packed.assign(24, 0);
  truncated.group_scales_f32 = {1.0f};  // needs 2 scales
  check(!dequant_v_packed(truncated, out.data(), false, true),
        "dequant_v_packed rejects truncated group_scales_f32");

  truncated.group_scales_f16 = {0x3C00u};  // needs 2 scales
  check(!dequant_v_packed(truncated, out.data(), true, true),
        "dequant_v_packed rejects truncated group_scales_f16");

  // 4. FWHT & dequant overflow to Inf/NaN on extreme finite inputs must return false
  std::vector<float> huge(64, 1e38f);
  check(!fwht_inplace(huge.data(), 64), "fwht_inplace rejects butterfly overflow to Inf/NaN");

  std::vector<int8_t> k_max(64, 127);
  check(!dequantize_k_rotated_q8(k_max.data(), 1e38f, 64, out.data(), false),
        "dequantize_k_rotated_q8 rejects Inf overflow with inverse_rotate=false");

  std::vector<uint8_t> v_packed_max(24, 0xFFu);
  float huge_scales[2] = {2e38f, 2e38f};
  check(!dequant_v_packed(v_packed_max.data(), huge_scales, 64, 3, 32, out.data(), false),
        "dequant_v_packed rejects Inf overflow with inverse_rotate=false");
}


void test_simd_vs_scalar_parity() {
  const TurboQuantSimdIsa isa = detect_turboquant_simd_isa();
  std::cout << "[INFO] Detected host SIMD ISA: "
            << (isa == TurboQuantSimdIsa::AVX512F ? "AVX-512F"
                : (isa == TurboQuantSimdIsa::AVX2_FMA ? "AVX2+FMA" : "SCALAR"))
            << "\n";

  std::mt19937 rng(20261217u);
  std::normal_distribution<float> dist(0.0f, 1.5f);

  for (int dim : {64, 128, 256}) {
    std::vector<float> orig(static_cast<std::size_t>(dim));
    for (float& v : orig) v = dist(rng);

    std::vector<float> ref_fwht = orig;
    check(fwht_inplace_scalar(ref_fwht.data(), dim),
          "fwht_inplace_scalar succeeds for dim=" + std::to_string(dim));

    std::vector<float> disp_fwht = orig;
    check(fwht_inplace(disp_fwht.data(), dim),
          "fwht_inplace dispatched succeeds for dim=" + std::to_string(dim));

    float max_disp_diff = 0.0f;
    for (int i = 0; i < dim; ++i) {
      max_disp_diff = std::max(max_disp_diff,
                               std::fabs(ref_fwht[static_cast<std::size_t>(i)] -
                                         disp_fwht[static_cast<std::size_t>(i)]));
    }
    check(max_disp_diff <= 1e-6f,
          "Dispatched FWHT vs scalar parity <= 1e-6 for dim=" + std::to_string(dim) +
              " (got " + std::to_string(max_disp_diff) + ")");

    // Involution on dispatched path
    std::vector<float> inv_fwht = disp_fwht;
    check(fwht_inplace(inv_fwht.data(), dim),
          "Second dispatched FWHT succeeds for dim=" + std::to_string(dim));
    float max_inv_diff = 0.0f;
    for (int i = 0; i < dim; ++i) {
      max_inv_diff = std::max(max_inv_diff,
                              std::fabs(inv_fwht[static_cast<std::size_t>(i)] -
                                        orig[static_cast<std::size_t>(i)]));
    }
    check(max_inv_diff <= 1e-5f,
          "Dispatched FWHT involution FWHT(FWHT(x)) == x for dim=" + std::to_string(dim));

#if STRATA_TQ_X86_SIMD
    if (isa == TurboQuantSimdIsa::AVX2_FMA || isa == TurboQuantSimdIsa::AVX512F) {
      // Explicitly test AVX2+FMA fast paths
      std::vector<float> avx2_fwht = orig;
      check(fwht_inplace_avx2(avx2_fwht.data(), dim),
            "fwht_inplace_avx2 succeeds for dim=" + std::to_string(dim));
      float d_avx2 = 0.0f;
      for (int i = 0; i < dim; ++i) {
        d_avx2 = std::max(d_avx2, std::fabs(ref_fwht[static_cast<std::size_t>(i)] -
                                            avx2_fwht[static_cast<std::size_t>(i)]));
      }
      check(d_avx2 <= 1e-6f, "AVX2 FWHT vs scalar <= 1e-6 for dim=" + std::to_string(dim));

      // Lloyd-Max 3-bit & 4-bit quant/dequant parity (AVX2 vs scalar)
      std::vector<uint8_t> idx3_s(static_cast<std::size_t>(dim)), idx3_a2(static_cast<std::size_t>(dim));
      std::vector<uint8_t> idx4_s(static_cast<std::size_t>(dim)), idx4_a2(static_cast<std::size_t>(dim));
      quantize_lloyd_3bit_block_scalar(orig.data(), 0.75f, idx3_s.data(), dim);
      quantize_lloyd_3bit_block_avx2(orig.data(), 0.75f, idx3_a2.data(), dim);
      quantize_lloyd_4bit_block_scalar(orig.data(), 0.75f, idx4_s.data(), dim);
      quantize_lloyd_4bit_block_avx2(orig.data(), 0.75f, idx4_a2.data(), dim);
      check(idx3_s == idx3_a2, "AVX2 3-bit Lloyd-Max indices exact match for dim=" + std::to_string(dim));
      check(idx4_s == idx4_a2, "AVX2 4-bit Lloyd-Max indices exact match for dim=" + std::to_string(dim));

      std::vector<float> dq3_s(static_cast<std::size_t>(dim)), dq3_a2(static_cast<std::size_t>(dim));
      std::vector<float> dq4_s(static_cast<std::size_t>(dim)), dq4_a2(static_cast<std::size_t>(dim));
      dequant_lloyd_3bit_block_scalar(idx3_s.data(), 1.33f, dq3_s.data(), dim);
      dequant_lloyd_3bit_block_avx2(idx3_s.data(), 1.33f, dq3_a2.data(), dim);
      dequant_lloyd_4bit_block_scalar(idx4_s.data(), 1.33f, dq4_s.data(), dim);
      dequant_lloyd_4bit_block_avx2(idx4_s.data(), 1.33f, dq4_a2.data(), dim);
      float dq3_diff = 0.0f, dq4_diff = 0.0f;
      for (int i = 0; i < dim; ++i) {
        dq3_diff = std::max(dq3_diff, std::fabs(dq3_s[static_cast<std::size_t>(i)] - dq3_a2[static_cast<std::size_t>(i)]));
        dq4_diff = std::max(dq4_diff, std::fabs(dq4_s[static_cast<std::size_t>(i)] - dq4_a2[static_cast<std::size_t>(i)]));
      }
      check(dq3_diff <= 1e-6f && dq4_diff <= 1e-6f,
            "AVX2 3/4-bit Lloyd-Max dequant <= 1e-6 for dim=" + std::to_string(dim));

      // QJL sign-packing & 1-bit residual inner-product parity (AVX2 vs scalar)
      std::vector<uint8_t> sgn_s(static_cast<std::size_t>(dim / 8)), sgn_a2(static_cast<std::size_t>(dim / 8));
      qjl_pack_signs_scalar(orig.data(), sgn_s.data(), dim);
      qjl_pack_signs_avx2(orig.data(), sgn_a2.data(), dim);
      check(sgn_s == sgn_a2, "AVX2 qjl_pack_signs exact match for dim=" + std::to_string(dim));

      const float qjl_s = dot_qjl_1bit_residual_scalar(ref_fwht.data(), sgn_s.data(), 2.5f, dim);
      const float qjl_a2 = dot_qjl_1bit_residual_avx2(ref_fwht.data(), sgn_s.data(), 2.5f, dim);
      check(std::fabs(qjl_s - qjl_a2) <= 1e-6f * (std::fabs(qjl_s) + 1.0f),
            "AVX2 dot_qjl_1bit_residual <= 1e-6 parity for dim=" + std::to_string(dim));
    }

    if (isa == TurboQuantSimdIsa::AVX512F) {
      std::vector<float> avx512_fwht = orig;
      check(fwht_inplace_avx512f(avx512_fwht.data(), dim),
            "fwht_inplace_avx512f succeeds for dim=" + std::to_string(dim));
      float d_512 = 0.0f;
      for (int i = 0; i < dim; ++i) {
        d_512 = std::max(d_512, std::fabs(ref_fwht[static_cast<std::size_t>(i)] -
                                          avx512_fwht[static_cast<std::size_t>(i)]));
      }
      check(d_512 <= 1e-6f, "AVX-512F FWHT vs scalar <= 1e-6 for dim=" + std::to_string(dim));

      std::vector<uint8_t> idx3_s(static_cast<std::size_t>(dim)), idx3_512(static_cast<std::size_t>(dim));
      std::vector<uint8_t> idx4_s(static_cast<std::size_t>(dim)), idx4_512(static_cast<std::size_t>(dim));
      quantize_lloyd_3bit_block_scalar(orig.data(), 0.75f, idx3_s.data(), dim);
      quantize_lloyd_3bit_block_avx512f(orig.data(), 0.75f, idx3_512.data(), dim);
      quantize_lloyd_4bit_block_scalar(orig.data(), 0.75f, idx4_s.data(), dim);
      quantize_lloyd_4bit_block_avx512f(orig.data(), 0.75f, idx4_512.data(), dim);
      check(idx3_s == idx3_512, "AVX-512F 3-bit Lloyd-Max indices exact match for dim=" + std::to_string(dim));
      check(idx4_s == idx4_512, "AVX-512F 4-bit Lloyd-Max indices exact match for dim=" + std::to_string(dim));

      std::vector<float> dq3_s(static_cast<std::size_t>(dim)), dq3_512(static_cast<std::size_t>(dim));
      std::vector<float> dq4_s(static_cast<std::size_t>(dim)), dq4_512(static_cast<std::size_t>(dim));
      dequant_lloyd_3bit_block_scalar(idx3_s.data(), 1.33f, dq3_s.data(), dim);
      dequant_lloyd_3bit_block_avx512f(idx3_s.data(), 1.33f, dq3_512.data(), dim);
      dequant_lloyd_4bit_block_scalar(idx4_s.data(), 1.33f, dq4_s.data(), dim);
      dequant_lloyd_4bit_block_avx512f(idx4_s.data(), 1.33f, dq4_512.data(), dim);
      float dq3_diff = 0.0f, dq4_diff = 0.0f;
      for (int i = 0; i < dim; ++i) {
        dq3_diff = std::max(dq3_diff, std::fabs(dq3_s[static_cast<std::size_t>(i)] - dq3_512[static_cast<std::size_t>(i)]));
        dq4_diff = std::max(dq4_diff, std::fabs(dq4_s[static_cast<std::size_t>(i)] - dq4_512[static_cast<std::size_t>(i)]));
      }
      check(dq3_diff <= 1e-6f && dq4_diff <= 1e-6f,
            "AVX-512F 3/4-bit Lloyd-Max dequant <= 1e-6 for dim=" + std::to_string(dim));

      std::vector<uint8_t> sgn_s(static_cast<std::size_t>(dim / 8)), sgn_512(static_cast<std::size_t>(dim / 8));
      qjl_pack_signs_scalar(orig.data(), sgn_s.data(), dim);
      qjl_pack_signs_avx512f(orig.data(), sgn_512.data(), dim);
      check(sgn_s == sgn_512, "AVX-512F qjl_pack_signs exact match for dim=" + std::to_string(dim));

      const float qjl_s = dot_qjl_1bit_residual_scalar(ref_fwht.data(), sgn_s.data(), 2.5f, dim);
      const float qjl_512 = dot_qjl_1bit_residual_avx512f(ref_fwht.data(), sgn_s.data(), 2.5f, dim);
      check(std::fabs(qjl_s - qjl_512) <= 1e-6f * (std::fabs(qjl_s) + 1.0f),
            "AVX-512F dot_qjl_1bit_residual <= 1e-6 parity for dim=" + std::to_string(dim));
    }
#endif
  }
}

void test_qjl_unbiased_inner_product_all_dims() {
  std::mt19937 rng(780047u);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  constexpr int kPairs = 500;

  for (int dim : {64, 128, 256}) {
    double sum_true = 0.0, sum_tq = 0.0, sum_mse = 0.0;
    for (int p = 0; p < kPairs; ++p) {
      std::vector<float> q(static_cast<std::size_t>(dim));
      std::vector<float> k(static_cast<std::size_t>(dim));
      for (int i = 0; i < dim; ++i) {
        q[static_cast<std::size_t>(i)] = dist(rng);
        k[static_cast<std::size_t>(i)] = 0.7f * q[static_cast<std::size_t>(i)] + 0.7141428f * dist(rng);
      }
      PreparedQueryTurboQuant pq{};
      QuantizedKeyTurboQuant3Qjl qk{};
      if (!prepare_query_turboquant(q.data(), dim, pq) ||
          !quantize_k_turboquant_3bit_qjl(k.data(), dim, qk)) {
        check(false, "TurboQuant 3-bit+QJL prepare/quantize failed");
        return;
      }
      sum_true += dot_f32(q, k);
      sum_tq += static_cast<double>(dot_turboquant_3bit_qjl_unbiased(pq, qk));
      sum_mse += static_cast<double>(dot_turboquant_3bit_mse_only(pq, qk));
    }
    const double rel_bias_tq = (sum_tq - sum_true) / sum_true;
    const double rel_bias_mse = (sum_mse - sum_true) / sum_true;
    check(std::fabs(rel_bias_tq) < 0.02,
          "QJL 1-bit residual unbiased estimator rel_bias < 2% for dim=" + std::to_string(dim) +
              " (got " + std::to_string(rel_bias_tq * 100.0) + "%)");
    check(std::fabs(rel_bias_tq) < std::fabs(rel_bias_mse),
          "QJL residual reduces shrinkage bias vs 3-bit MSE-only for dim=" + std::to_string(dim));
  }
}

}  // namespace

int main() {
  test_dynamic_env_toggle();
  test_fp8_rejection_invariant();
  test_fwht_orthogonality_and_involution();
  test_outlier_spreading();
  test_key_q8_accuracy_and_dot();
  test_bit_packing_round_trip();
  test_value_lloyd_max_3bit_and_4bit();
  test_attention_sink_tier_policy_and_compression_ratio();
  test_adversarial_regressions();
  test_simd_vs_scalar_parity();
  test_qjl_unbiased_inner_product_all_dims();

  std::cout << "\nSummary: PASSED=" << g_passed << " FAILED=" << g_failed << "\n";
  return (g_failed == 0) ? 0 : 1;
}

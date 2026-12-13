// SPDX-License-Identifier: MIT
// engine/tests/rope_aware_mla_quant_test.cpp
//
// Standalone C++20 unit test suite for DeepSeek MLA / SnapMLA RoPE-Aware
// Heterogeneous Per-Token KV Quantizer (strata::core::rope_aware_mla_quant).

#include "strata/core/rope_aware_mla_quant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::core;

int g_tests_passed = 0;
int g_tests_failed = 0;

void check(bool cond, const char* expr, int line) {
  if (!cond) {
    std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
    ++g_tests_failed;
  }
}

#define EXPECT_TRUE(cond) check((cond), #cond, __LINE__)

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

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na == 0.0 || nb == 0.0) {
    return 0.0;
  }
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

float reference_dot(const std::vector<float>& q_rope,
                    const std::vector<float>& k_rope,
                    const std::vector<float>& q_nope,
                    const std::vector<float>& k_nope) {
  double acc = 0.0;
  for (size_t i = 0; i < q_rope.size(); ++i) {
    acc += static_cast<double>(q_rope[i]) * static_cast<double>(k_rope[i]);
  }
  for (size_t i = 0; i < q_nope.size(); ++i) {
    acc += static_cast<double>(q_nope[i]) * static_cast<double>(k_nope[i]);
  }
  return static_cast<float>(acc);
}

void run_test(const char* name, void (*fn)()) {
  const int before_fail = g_tests_failed;
  fn();
  if (g_tests_failed == before_fail) {
    ++g_tests_passed;
    std::cout << "[PASS] " << name << "\n";
  } else {
    std::cerr << "[FAIL] " << name << "\n";
  }
}

void test_ieee754_fp16_conversion() {
  EXPECT_TRUE(f32_to_f16(0.0f) == 0x0000u);
  EXPECT_TRUE(f32_to_f16(-0.0f) == 0x8000u);
  EXPECT_TRUE(f16_to_f32(0x0000u) == 0.0f);
  EXPECT_TRUE(std::signbit(f16_to_f32(0x8000u)));

  EXPECT_TRUE(f32_to_f16(1.0f) == 0x3C00u);
  EXPECT_TRUE(f32_to_f16(-2.0f) == 0xC000u);
  EXPECT_TRUE(f16_to_f32(0x3C00u) == 1.0f);
  EXPECT_TRUE(f16_to_f32(0xC000u) == -2.0f);
  EXPECT_TRUE(f16_to_f32(f32_to_f16(65504.0f)) == 65504.0f);
  EXPECT_TRUE(f16_to_f32(f32_to_f16(-65504.0f)) == -65504.0f);

  const float min_sub = std::ldexp(1.0f, -24);
  const uint16_t h_sub = f32_to_f16(min_sub);
  EXPECT_TRUE(h_sub == 0x0001u);
  EXPECT_TRUE(std::fabs(f16_to_f32(h_sub) - min_sub) == 0.0f);

  EXPECT_TRUE(std::isinf(f16_to_f32(f32_to_f16(100000.0f))));
  EXPECT_TRUE(std::isinf(f16_to_f32(f32_to_f16(-100000.0f))));
  EXPECT_TRUE(std::isnan(f16_to_f32(f32_to_f16(std::numeric_limits<float>::quiet_NaN()))));
}

void test_rope_angle_preservation_under_nope_outliers() {
  constexpr uint32_t kRopeDim = 64;
  constexpr uint32_t kNopeDim = 512;
  constexpr double kPos = 4096.0;

  std::vector<float> k_rope(kRopeDim);
  std::vector<double> ref_angles(kRopeDim / 2);
  for (uint32_t pair = 0; pair < kRopeDim / 2; ++pair) {
    const double freq = std::pow(10000.0, -2.0 * static_cast<double>(pair) / kRopeDim);
    const double theta = kPos * freq;
    const double radius = 0.5 + 0.05 * static_cast<double>(pair % 7);
    k_rope[2 * pair] = static_cast<float>(radius * std::cos(theta));
    k_rope[2 * pair + 1] = static_cast<float>(radius * std::sin(theta));
    ref_angles[pair] = std::atan2(static_cast<double>(k_rope[2 * pair + 1]),
                                  static_cast<double>(k_rope[2 * pair]));
  }

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> k_nope(kNopeDim);
  for (uint32_t i = 0; i < kNopeDim; ++i) {
    k_nope[i] = dist(rng);
  }
  k_nope[0] = 750.0f;
  k_nope[17] = -640.0f;
  k_nope[255] = 512.0f;

  for (RopeAwareNopeFormat fmt : {RopeAwareNopeFormat::kQ8_0, RopeAwareNopeFormat::kQ4_0}) {
    RopeAwareKvToken tok;
    EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, fmt, tok) == RopeAwareMlaStatus::kOk);

    std::vector<float> rec_rope, rec_nope;
    EXPECT_TRUE(dequantize_mla_token(tok, rec_rope, rec_nope) == RopeAwareMlaStatus::kOk);

    double max_angle_err = 0.0;
    for (uint32_t pair = 0; pair < kRopeDim / 2; ++pair) {
      const double rec_angle = std::atan2(static_cast<double>(rec_rope[2 * pair + 1]),
                                          static_cast<double>(rec_rope[2 * pair]));
      double diff = std::fabs(rec_angle - ref_angles[pair]);
      if (diff > std::numbers::pi) {
        diff = 2.0 * std::numbers::pi - diff;
      }
      if (diff > max_angle_err) {
        max_angle_err = diff;
      }
    }
    EXPECT_TRUE(max_angle_err < 1e-3);
    EXPECT_TRUE(cosine_similarity(k_rope, rec_rope) > 0.99999);
  }
}

void test_fused_dot_accuracy() {
  std::mt19937 rng(202609);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  auto verify_dims = [&](uint32_t rope_dim, uint32_t nope_dim, uint32_t num_tokens) {
    std::vector<float> q_rope(rope_dim), q_nope(nope_dim);
    for (float& v : q_rope) v = dist(rng);
    for (float& v : q_nope) v = dist(rng);

    std::vector<float> ref_scores(num_tokens);
    std::vector<float> q8_scores(num_tokens);
    std::vector<float> q4_scores(num_tokens);

    for (uint32_t t = 0; t < num_tokens; ++t) {
      std::vector<float> k_rope(rope_dim), k_nope(nope_dim);
      for (float& v : k_rope) v = dist(rng);
      for (float& v : k_nope) v = dist(rng);

      ref_scores[t] = reference_dot(q_rope, k_rope, q_nope, k_nope);

      RopeAwareKvToken tok_q8;
      EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ8_0, tok_q8) ==
                  RopeAwareMlaStatus::kOk);
      float dot_q8 = 0.0f;
      EXPECT_TRUE(dot_mla_query_token(q_rope, q_nope, tok_q8, dot_q8) ==
                  RopeAwareMlaStatus::kOk);
      q8_scores[t] = dot_q8;

      std::vector<float> dq_rope, dq_nope;
      EXPECT_TRUE(dequantize_mla_token(tok_q8, dq_rope, dq_nope) == RopeAwareMlaStatus::kOk);
      const float deq_dot_q8 = reference_dot(q_rope, dq_rope, q_nope, dq_nope);
      EXPECT_TRUE(std::fabs(dot_q8 - deq_dot_q8) < 1e-4f);

      RopeAwareKvToken tok_q4;
      EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ4_0, tok_q4) ==
                  RopeAwareMlaStatus::kOk);
      float dot_q4 = 0.0f;
      EXPECT_TRUE(dot_mla_query_token(q_rope, q_nope, tok_q4, dot_q4) ==
                  RopeAwareMlaStatus::kOk);
      q4_scores[t] = dot_q4;

      EXPECT_TRUE(dequantize_mla_token(tok_q4, dq_rope, dq_nope) == RopeAwareMlaStatus::kOk);
      const float deq_dot_q4 = reference_dot(q_rope, dq_rope, q_nope, dq_nope);
      EXPECT_TRUE(std::fabs(dot_q4 - deq_dot_q4) < 1e-4f);
    }

    const double cos_q8 = cosine_similarity(ref_scores, q8_scores);
    const double cos_q4 = cosine_similarity(ref_scores, q4_scores);
    EXPECT_TRUE(cos_q8 > 0.999);
    EXPECT_TRUE(cos_q4 > 0.99);
  };

  verify_dims(64, 512, 128);
  verify_dims(64, 128, 128);
}

void test_fp8_strict_rejection() {
  set_env_var(kRopeAwareKvFp8EnvVar, nullptr);
  EXPECT_TRUE(!rope_aware_kv_fp8_env_requested());

  std::vector<float> k_rope(8, 0.5f);
  std::vector<float> k_nope(16, -0.25f);
  RopeAwareKvToken tok;
  MlaBandwidthStats stats;

  for (RopeAwareNopeFormat fp8_fmt : {RopeAwareNopeFormat::kFp8E4M3,
                                      RopeAwareNopeFormat::kFp8E5M2,
                                      RopeAwareNopeFormat::kFp8Forbidden}) {
    EXPECT_TRUE(is_rope_aware_fp8_format(fp8_fmt));
    EXPECT_TRUE(validate_rope_aware_format(fp8_fmt) == RopeAwareMlaStatus::kFp8Forbidden);
    EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, fp8_fmt, tok) ==
                RopeAwareMlaStatus::kFp8Forbidden);
    EXPECT_TRUE(compute_mla_bandwidth_stats(64, 512, fp8_fmt, 1024, 60, 1, stats) ==
                RopeAwareMlaStatus::kFp8Forbidden);
  }

  set_env_var(kRopeAwareKvFp8EnvVar, "1");
  EXPECT_TRUE(rope_aware_kv_fp8_env_requested());
  EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ8_0, tok) ==
              RopeAwareMlaStatus::kFp8Forbidden);
  EXPECT_TRUE(compute_mla_bandwidth_stats(64, 512, RopeAwareNopeFormat::kQ4_0, 1024, 60, 1, stats) ==
              RopeAwareMlaStatus::kFp8Forbidden);

  set_env_var(kRopeAwareKvFp8EnvVar, "0");
  EXPECT_TRUE(!rope_aware_kv_fp8_env_requested());
  EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ8_0, tok) ==
              RopeAwareMlaStatus::kOk);
  set_env_var(kRopeAwareKvFp8EnvVar, nullptr);
}

void test_bandwidth_and_footprint_stats() {
  MlaBandwidthStats mla_q8{}, mla_q4{};
  EXPECT_TRUE(compute_mla_bandwidth_stats(
                  64, 512, RopeAwareNopeFormat::kQ8_0, 32768ULL, 60, 1, mla_q8) ==
              RopeAwareMlaStatus::kOk);
  EXPECT_TRUE(compute_mla_bandwidth_stats(
                  64, 512, RopeAwareNopeFormat::kQ4_0, 32768ULL, 60, 1, mla_q4) ==
              RopeAwareMlaStatus::kOk);

  EXPECT_TRUE(mla_q8.fp16_bytes_per_token_per_head == 1152ULL);
  EXPECT_TRUE(mla_q8.quant_bytes_per_token_per_head == 644ULL);
  EXPECT_TRUE(mla_q8.quant_bytes_per_token_per_head < mla_q8.fp16_bytes_per_token_per_head);
  EXPECT_TRUE(mla_q8.bandwidth_reduction_ratio > 0.44 && mla_q8.bandwidth_reduction_ratio < 0.45);
  EXPECT_TRUE(mla_q8.bytes_saved == (1152ULL - 644ULL) * 32768ULL * 60ULL);

  EXPECT_TRUE(mla_q4.fp16_bytes_per_token_per_head == 1152ULL);
  EXPECT_TRUE(mla_q4.quant_bytes_per_token_per_head == 388ULL);
  EXPECT_TRUE(mla_q4.bandwidth_reduction_ratio > 0.66 && mla_q4.bandwidth_reduction_ratio < 0.67);
  EXPECT_TRUE(mla_q4.compression_ratio > 2.96 && mla_q4.compression_ratio < 2.98);

  std::vector<float> k_rope(64, 0.25f);
  std::vector<float> k_nope(512, -0.5f);
  RopeAwareKvToken tok_q8, tok_q4;
  EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ8_0, tok_q8) ==
              RopeAwareMlaStatus::kOk);
  EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ4_0, tok_q4) ==
              RopeAwareMlaStatus::kOk);
  EXPECT_TRUE(tok_q8.payload_bytes() == mla_q8.quant_bytes_per_token_per_head);
  EXPECT_TRUE(tok_q4.payload_bytes() == mla_q4.quant_bytes_per_token_per_head);

  MlaBandwidthStats gqa_q4{};
  EXPECT_TRUE(compute_mla_bandwidth_stats(
                  64, 128, RopeAwareNopeFormat::kQ4_0, 8192ULL, 32, 8, gqa_q4) ==
              RopeAwareMlaStatus::kOk);
  EXPECT_TRUE(gqa_q4.fp16_bytes_per_token_per_head == 384ULL);
  EXPECT_TRUE(gqa_q4.quant_bytes_per_token_per_head == 196ULL);
  EXPECT_TRUE(gqa_q4.bandwidth_reduction_ratio > 0.48);
}

void test_safety_guards_and_edge_cases() {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  std::vector<float> k_rope(8, 1.0f);
  std::vector<float> k_nope(16, 1.0f);
  RopeAwareKvToken tok;

  k_rope[3] = qnan;
  EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ8_0, tok) ==
              RopeAwareMlaStatus::kNonFiniteInput);
  k_rope[3] = inf;
  EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ4_0, tok) ==
              RopeAwareMlaStatus::kNonFiniteInput);
  k_rope[3] = 1.0f;

  k_nope[7] = -inf;
  EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ8_0, tok) ==
              RopeAwareMlaStatus::kNonFiniteInput);
  k_nope[7] = qnan;
  EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ4_0, tok) ==
              RopeAwareMlaStatus::kNonFiniteInput);

  std::vector<float> zero_nope(16, 0.0f);
  EXPECT_TRUE(quantize_mla_token(k_rope, zero_nope, RopeAwareNopeFormat::kQ4_0, tok) ==
              RopeAwareMlaStatus::kOk);
  EXPECT_TRUE(tok.nope_scale == 0.0f);
  std::vector<float> rec_rope, rec_nope;
  EXPECT_TRUE(dequantize_mla_token(tok, rec_rope, rec_nope) == RopeAwareMlaStatus::kOk);
  for (float v : rec_nope) {
    EXPECT_TRUE(v == 0.0f);
  }

  std::vector<float> q_rope(8, 1.0f);
  std::vector<float> q_nope(16, 1.0f);
  float dot_val = 0.0f;
  EXPECT_TRUE(dot_mla_query_token(q_rope, q_nope, tok, dot_val) == RopeAwareMlaStatus::kOk);
  EXPECT_TRUE(std::fabs(dot_val - 8.0f) < 1e-4f);

  q_nope[5] = qnan;
  EXPECT_TRUE(dot_mla_query_token(q_rope, q_nope, tok, dot_val) ==
              RopeAwareMlaStatus::kNonFiniteInput);
  q_nope[5] = 1.0f;
  q_rope[2] = inf;
  EXPECT_TRUE(dot_mla_query_token(q_rope, q_nope, tok, dot_val) ==
              RopeAwareMlaStatus::kNonFiniteInput);

  std::vector<float> odd_rope = {0.1f, -0.2f, 0.3f, -0.4f, 0.5f};
  std::vector<float> odd_nope = {1.0f, -0.8f, 0.6f, -0.4f, 0.2f, 0.0f, -0.2f,
                                 0.4f, -0.6f, 0.8f, -1.0f, 0.5f, -0.7f};
  for (RopeAwareNopeFormat fmt : {RopeAwareNopeFormat::kQ8_0, RopeAwareNopeFormat::kQ4_0}) {
    RopeAwareKvToken odd_tok;
    EXPECT_TRUE(quantize_mla_token(odd_rope, odd_nope, fmt, odd_tok) == RopeAwareMlaStatus::kOk);
    if (fmt == RopeAwareNopeFormat::kQ4_0) {
      EXPECT_TRUE(odd_tok.nope_data.size() == 7u);
      EXPECT_TRUE(((odd_tok.nope_data.back() >> 4) & 0x0Fu) == 8u);
    }
    std::vector<float> out_r, out_n;
    EXPECT_TRUE(dequantize_mla_token(odd_tok, out_r, out_n) == RopeAwareMlaStatus::kOk);
    EXPECT_TRUE(out_r.size() == 5u && out_n.size() == 13u);

    float fused_odd = 0.0f;
    EXPECT_TRUE(dot_mla_query_token(odd_rope, odd_nope, odd_tok, fused_odd) ==
                RopeAwareMlaStatus::kOk);
    const float deq_odd = reference_dot(odd_rope, out_r, odd_nope, out_n);
    EXPECT_TRUE(std::fabs(fused_odd - deq_odd) < 1e-4f);
  }

  EXPECT_TRUE(quantize_mla_token(nullptr, 0, nullptr, 0, RopeAwareNopeFormat::kQ8_0, tok) ==
              RopeAwareMlaStatus::kInvalidArgument);
  EXPECT_TRUE(quantize_mla_token(nullptr, 4, k_nope.data(), 16, RopeAwareNopeFormat::kQ8_0, tok) ==
              RopeAwareMlaStatus::kInvalidArgument);

  RopeAwareKvToken valid_tok;
  EXPECT_TRUE(quantize_mla_token(odd_rope, odd_nope, RopeAwareNopeFormat::kQ4_0, valid_tok) ==
              RopeAwareMlaStatus::kOk);
  std::vector<float> bad_q_rope(4, 1.0f);
  EXPECT_TRUE(dot_mla_query_token(bad_q_rope, odd_nope, valid_tok, dot_val) ==
              RopeAwareMlaStatus::kDimensionMismatch);

  RopeAwareKvToken corrupt_tok = valid_tok;
  corrupt_tok.nope_data.pop_back();
  EXPECT_TRUE(!corrupt_tok.is_valid());
  EXPECT_TRUE(dot_mla_query_token(odd_rope, odd_nope, corrupt_tok, dot_val) ==
              RopeAwareMlaStatus::kCorruptToken);

  RopeAwareKvToken neg_scale_tok = valid_tok;
  neg_scale_tok.nope_scale = -1.0f;
  EXPECT_TRUE(dot_mla_query_token(odd_rope, odd_nope, neg_scale_tok, dot_val) ==
              RopeAwareMlaStatus::kCorruptToken);
}

void test_dynamic_env_toggle() {
  set_env_var(kRopeAwareKvQuantEnvVar, nullptr);
  EXPECT_TRUE(!rope_aware_kv_quant_enabled());

  set_env_var(kRopeAwareKvQuantEnvVar, "1");
  EXPECT_TRUE(rope_aware_kv_quant_enabled());

  set_env_var(kRopeAwareKvQuantEnvVar, "0");
  EXPECT_TRUE(!rope_aware_kv_quant_enabled());

  set_env_var(kRopeAwareKvQuantEnvVar, "true");
  EXPECT_TRUE(rope_aware_kv_quant_enabled());

  set_env_var(kRopeAwareKvQuantEnvVar, "OFF");
  EXPECT_TRUE(!rope_aware_kv_quant_enabled());

  set_env_var(kRopeAwareKvQuantEnvVar, "Yes");
  EXPECT_TRUE(rope_aware_kv_quant_enabled());

  set_env_var(kRopeAwareKvQuantEnvVar, "");
  EXPECT_TRUE(!rope_aware_kv_quant_enabled());

  set_env_var(kRopeAwareKvQuantEnvVar, nullptr);
  EXPECT_TRUE(!rope_aware_kv_quant_enabled());
}

void test_adversarial_regressions() {
  // Regression A: whitespace-padded STRATA_KV_FP8=" 1 " / " true " must still trigger FP8 rejection.
  set_env_var(kRopeAwareKvFp8EnvVar, " 1 ");
  EXPECT_TRUE(rope_aware_kv_fp8_env_requested());
  {
    std::vector<float> kr(4, 1.0f), kn(4, 1.0f);
    RopeAwareKvToken tok;
    EXPECT_TRUE(quantize_mla_token(kr, kn, RopeAwareNopeFormat::kQ8_0, tok) ==
                RopeAwareMlaStatus::kFp8Forbidden);
  }
  set_env_var(kRopeAwareKvFp8EnvVar, "\ttrue\n");
  EXPECT_TRUE(rope_aware_kv_fp8_env_requested());
  set_env_var(kRopeAwareKvFp8EnvVar, nullptr);

  set_env_var(kRopeAwareKvQuantEnvVar, " 1 ");
  EXPECT_TRUE(rope_aware_kv_quant_enabled());
  set_env_var(kRopeAwareKvQuantEnvVar, nullptr);

  // Regression B: dot_mla_query_token rejects double -> float overflow instead of returning Inf/UB.
  {
    std::vector<float> k_rope(4, 0.0f);
    std::vector<float> k_nope(4, 1e25f);
    std::vector<float> q_rope(4, 0.0f);
    std::vector<float> q_nope(4, 1e25f);
    RopeAwareKvToken tok;
    EXPECT_TRUE(quantize_mla_token(k_rope, k_nope, RopeAwareNopeFormat::kQ8_0, tok) ==
                RopeAwareMlaStatus::kOk);
    float dot = 0.0f;
    EXPECT_TRUE(dot_mla_query_token(q_rope, q_nope, tok, dot) ==
                RopeAwareMlaStatus::kNonFiniteInput);
  }

  // Regression C: dequantize_mla_token rejects corrupt nope_scale that overflows float.
  {
    RopeAwareKvToken bad_tok;
    bad_tok.rope_dim = 2;
    bad_tok.nope_dim = 2;
    bad_tok.nope_format = RopeAwareNopeFormat::kQ8_0;
    bad_tok.nope_scale = std::numeric_limits<float>::max();
    bad_tok.rope_fp16 = {f32_to_f16(1.0f), f32_to_f16(1.0f)};
    bad_tok.nope_data = {static_cast<uint8_t>(127), static_cast<uint8_t>(127)};
    std::vector<float> out_r, out_n;
    EXPECT_TRUE(dequantize_mla_token(bad_tok, out_r, out_n) ==
                RopeAwareMlaStatus::kCorruptToken);
  }

  // Regression D: compute_mla_bandwidth_stats catches uint64_t multiplication overflow.
  {
    MlaBandwidthStats st{};
    EXPECT_TRUE(compute_mla_bandwidth_stats(
                    64, 512, RopeAwareNopeFormat::kQ8_0,
                    std::numeric_limits<uint64_t>::max(), 60, 1, st) ==
                RopeAwareMlaStatus::kInvalidArgument);
  }
}

}  // namespace

int main() {
  run_test("ieee754_fp16_conversion", test_ieee754_fp16_conversion);
  run_test("rope_angle_preservation_under_nope_outliers",
           test_rope_angle_preservation_under_nope_outliers);
  run_test("fused_dot_accuracy", test_fused_dot_accuracy);
  run_test("fp8_strict_rejection", test_fp8_strict_rejection);
  run_test("bandwidth_and_footprint_stats", test_bandwidth_and_footprint_stats);
  run_test("safety_guards_and_edge_cases", test_safety_guards_and_edge_cases);
  run_test("dynamic_env_toggle", test_dynamic_env_toggle);
  run_test("adversarial_regressions", test_adversarial_regressions);

  std::cout << "SUMMARY: passed=" << g_tests_passed << " failed=" << g_tests_failed << "\n";
  return g_tests_failed == 0 ? 0 : 1;
}

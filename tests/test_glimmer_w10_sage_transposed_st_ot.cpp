// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test for Track 1 (Wave 10 / Session 11 Part 24):
//   glimmer_w10_sage_transposed_st_ot_gfx1101.hpp

#include "glimmer_w10_sage_transposed_st_ot_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace w10 = strata::glimmer::w10_sage_st_ot;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const char* msg) {
  if (cond) {
    ++g_passed;
  } else {
    ++g_failed;
    std::printf("[FAIL] %s\n", msg);
  }
}

static void set_env_var(const char* name, const char* val) {
  if (val == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, val, 1);
  }
}

static uint64_t xorshift64(uint64_t& state) {
  state ^= state >> 12;
  state ^= state << 25;
  state ^= state >> 27;
  return state * 2685821657736338717ULL;
}

static float rand_float(uint64_t& state, float lo, float hi) {
  const double u = static_cast<double>(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>(lo + (hi - lo) * u);
}

static double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na == 0.0 || nb == 0.0) {
    return 0.0;
  }
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > m) {
      m = d;
    }
  }
  return m;
}

static void test_resource_invariants_and_forbidden_tokens() {
  check(w10::kWaveSize == 32U, "wave size == 32");
  check(w10::kSoftmaxCrossLaneShuffles == 0, "compile-time softmax_cross_lane_shuffles == 0");
  check(w10::kSoftmaxLdsBytes == 0ULL, "compile-time softmax_lds_bytes == 0");
  check(w10::kScratchBytes == 0ULL, "compile-time SCR == 0 B");
  check(w10::kMaxVgprBudget <= 64U, "compile-time VGPR budget <= 64");

  const std::string hdr_path =
      "engine/src/glimmer/hip/glimmer_w10_sage_transposed_st_ot_gfx1101.hpp";
  std::ifstream ifs(hdr_path);
  check(ifs.good(), "header file readable from repo root");
  if (ifs.good()) {
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();
    check(text.find("v_dot4_i32_i8") == std::string::npos, "no forbidden v_dot4_i32_i8");
    check(text.find("s_sign_mask[16]") == std::string::npos, "no forbidden s_sign_mask[16]");
    check(text.find("static float* s_scratch") == std::string::npos, "no forbidden static float* s_scratch");
    check(text.find("__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32") != std::string::npos,
          "contains gfx1101 INT8 WMMA builtin");
    check(text.find("__builtin_amdgcn_wmma_f32_16x16x16_f16_w32") != std::string::npos,
          "contains gfx1101 FP16 WMMA builtin");
    check(text.find("#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)") != std::string::npos,
          "device code guarded strictly with __HIP_DEVICE_COMPILE__ && __gfx1101__");
  }
}

static void test_smooth_k_invariance() {
  w10::SageStOtConfig cfg{};
  cfg.num_heads = 2;
  cfg.q_len = 16;
  cfg.kv_len = 64;
  cfg.head_dim = 128;
  cfg.causal = false;

  uint64_t rng = 0x5EED1234ULL;
  const std::size_t q_n = static_cast<std::size_t>(cfg.num_heads) * cfg.q_len * cfg.head_dim;
  const std::size_t kv_n = static_cast<std::size_t>(cfg.num_heads) * cfg.kv_len * cfg.head_dim;
  std::vector<float> q(q_n), k(kv_n), v(kv_n), k_smooth(kv_n);
  std::vector<float> k_mean(static_cast<std::size_t>(cfg.num_heads) * cfg.head_dim, 0.0f);

  for (auto& x : q) x = rand_float(rng, -1.0f, 1.0f);
  for (auto& x : v) x = rand_float(rng, -1.0f, 1.0f);
  // Add strong per-channel bias to K to test invariance under large shift.
  for (int h = 0; h < cfg.num_heads; ++h) {
    for (int t = 0; t < cfg.kv_len; ++t) {
      for (int d = 0; d < cfg.head_dim; ++d) {
        const float bias = 5.0f * std::sin(static_cast<float>(d + h * 17) * 0.13f);
        const std::size_t idx =
            (static_cast<std::size_t>(h) * cfg.kv_len + t) * cfg.head_dim + d;
        k[idx] = bias + rand_float(rng, -0.5f, 0.5f);
      }
    }
  }

  w10::smooth_k_subtract_mean_w10(
      k.data(), k_smooth.data(), k_mean.data(), cfg.num_heads, cfg.kv_len, cfg.head_dim);

  // Verify K_smooth channel mean is ~0.
  double max_residual_mean = 0.0;
  for (int h = 0; h < cfg.num_heads; ++h) {
    for (int d = 0; d < cfg.head_dim; ++d) {
      double s = 0.0;
      for (int t = 0; t < cfg.kv_len; ++t) {
        const std::size_t idx =
            (static_cast<std::size_t>(h) * cfg.kv_len + t) * cfg.head_dim + d;
        s += static_cast<double>(k_smooth[idx]);
      }
      max_residual_mean = std::max(max_residual_mean, std::fabs(s / cfg.kv_len));
    }
  }
  check(max_residual_mean < 1e-6, "SmoothK residual channel mean < 1e-6");

  // Verify FP32 softmax invariance: attn(Q, K, V) == attn(Q, K_smooth, V) within < 1e-6.
  std::vector<float> o_orig(q_n), o_smooth(q_n);
  w10::attention_fp32_ref_w10(cfg, q.data(), k.data(), v.data(), o_orig.data());
  w10::attention_fp32_ref_w10(cfg, q.data(), k_smooth.data(), v.data(), o_smooth.data());
  const double err = max_abs_diff(o_orig, o_smooth);
  std::printf("[INFO] SmoothK invariance max_abs_err=%.3e (residual_mean=%.3e)\n",
              err, max_residual_mean);
  check(err < 1e-6, "SmoothK FP32 attention invariance max_abs_err < 1e-6");
}

static void run_sage_accuracy_case(int kv_len, bool causal, bool biased_k, uint64_t seed) {
  set_env_var(w10::kEnvVar, "1");

  w10::SageStOtConfig cfg{};
  cfg.num_heads = 2;
  cfg.q_len = 32;
  cfg.kv_len = kv_len;
  cfg.head_dim = 128;
  cfg.causal = causal;
  cfg.use_smooth_k = true;

  uint64_t rng = seed;
  const std::size_t q_n = static_cast<std::size_t>(cfg.num_heads) * cfg.q_len * cfg.head_dim;
  const std::size_t kv_n = static_cast<std::size_t>(cfg.num_heads) * cfg.kv_len * cfg.head_dim;
  std::vector<float> q(q_n), k(kv_n), v(kv_n);

  for (auto& x : q) x = rand_float(rng, -1.0f, 1.0f);
  for (auto& x : v) x = rand_float(rng, -1.0f, 1.0f);
  for (int h = 0; h < cfg.num_heads; ++h) {
    for (int t = 0; t < cfg.kv_len; ++t) {
      for (int d = 0; d < cfg.head_dim; ++d) {
        const float bias = biased_k ? (4.0f * std::cos(static_cast<float>(d + h * 7) * 0.21f)) : 0.0f;
        const std::size_t idx =
            (static_cast<std::size_t>(h) * cfg.kv_len + t) * cfg.head_dim + d;
        k[idx] = bias + rand_float(rng, -1.0f, 1.0f);
      }
    }
  }

  std::vector<float> o_ref(q_n), o_sage(q_n);
  w10::attention_fp32_ref_w10(cfg, q.data(), k.data(), v.data(), o_ref.data());

  w10::SageStOtStats stats{};
  const bool ok = w10::sage_transposed_st_ot_attn_w10(
      cfg, q.data(), k.data(), v.data(), o_sage.data(), &stats);

  const double cos = cosine_similarity(o_ref, o_sage);
  const double mae = max_abs_diff(o_ref, o_sage);
  std::printf("[INFO] D=128 kv_len=%d causal=%d biased_k=%d -> cos=%.6f max_abs_err=%.4e shuffles=%d lds=%zu\n",
              kv_len, causal ? 1 : 0, biased_k ? 1 : 0, cos, mae,
              stats.softmax_cross_lane_shuffles, stats.softmax_lds_bytes);

  check(ok, "sage_transposed_st_ot_attn_w10 returned true");
  check(stats.used_sage_st_ot_path, "used Sage S^T/O^T path when enabled");
  check(stats.smooth_k_applied, "SmoothK applied");
  check(stats.softmax_cross_lane_shuffles == 0, "softmax_cross_lane_shuffles == 0");
  check(stats.softmax_lds_bytes == 0ULL, "softmax_lds_bytes == 0");
  check(stats.scratch_bytes == 0ULL, "scratch_bytes == 0");
  check(cos >= 0.998, "cosine similarity >= 0.998 vs FP32 attention");
}

static void test_kill_switch() {
  set_env_var(w10::kEnvVar, nullptr);
  check(w10::w10_sage_st_ot_enabled(), "env unset -> default ON");
  set_env_var(w10::kEnvVar, "1");
  check(w10::w10_sage_st_ot_enabled(), "env='1' -> ON");
  set_env_var(w10::kEnvVar, "0");
  check(!w10::w10_sage_st_ot_enabled(), "env='0' -> OFF");
  set_env_var(w10::kEnvVar, "false");
  check(!w10::w10_sage_st_ot_enabled(), "env='false' -> OFF");
  set_env_var(w10::kEnvVar, "off");
  check(!w10::w10_sage_st_ot_enabled(), "env='off' -> OFF");

  // Run with kill-switch = 0 and verify exact FP32 fallback.
  set_env_var(w10::kEnvVar, "0");
  w10::SageStOtConfig cfg{};
  cfg.num_heads = 1;
  cfg.q_len = 16;
  cfg.kv_len = 64;
  cfg.head_dim = 128;

  uint64_t rng = 0xCAFEBABEULL;
  const std::size_t q_n = static_cast<std::size_t>(cfg.q_len) * cfg.head_dim;
  const std::size_t kv_n = static_cast<std::size_t>(cfg.kv_len) * cfg.head_dim;
  std::vector<float> q(q_n), k(kv_n), v(kv_n), o_ref(q_n), o_off(q_n);
  for (auto& x : q) x = rand_float(rng, -1.0f, 1.0f);
  for (auto& x : k) x = rand_float(rng, -1.0f, 1.0f);
  for (auto& x : v) x = rand_float(rng, -1.0f, 1.0f);

  w10::attention_fp32_ref_w10(cfg, q.data(), k.data(), v.data(), o_ref.data());
  w10::SageStOtStats stats{};
  const bool ok = w10::sage_transposed_st_ot_attn_w10(
      cfg, q.data(), k.data(), v.data(), o_off.data(), &stats);
  check(ok, "kill-switch fallback returns true");
  check(!stats.used_sage_st_ot_path, "kill-switch disables Sage S^T/O^T path");
  check(!stats.smooth_k_applied, "kill-switch skips SmoothK");
  check(max_abs_diff(o_ref, o_off) == 0.0, "kill-switch output matches FP32 reference exactly");

  set_env_var(w10::kEnvVar, nullptr);
}

int main() {
  test_resource_invariants_and_forbidden_tokens();
  test_smooth_k_invariance();
  run_sage_accuracy_case(64, false, false, 0x11112222ULL);
  run_sage_accuracy_case(64, true, false, 0x33334444ULL);
  run_sage_accuracy_case(256, false, false, 0x55556666ULL);
  run_sage_accuracy_case(256, true, false, 0x77778888ULL);
  run_sage_accuracy_case(256, false, true, 0x9999AAAAULL);
  test_kill_switch();

  std::printf("[SUMMARY] passed=%d failed=%d\n", g_passed, g_failed);
  return (g_failed == 0) ? 0 : 1;
}

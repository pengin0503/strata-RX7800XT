// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test for Track 1 (Wave 9 / Session 11 Part 23):
//   glimmer_w9_dual_head_attn8_gfx1101.hpp

#include "glimmer_w9_dual_head_attn8_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace w9 = strata::glimmer::w9_dual_head_attn8;

static int g_passed = 0;
static int g_failed = 0;
static double g_global_max_abs_err = 0.0;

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

// Deterministic PRNG (xorshift64*) for reproducible tests.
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

// Naive two-pass FP32 causal + sliding-window attention reference.
static void naive_fp32_attention_ref(
    const w9::DualHeadAttn8Config& cfg,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    std::vector<float>& o) {
  const int d_dim = cfg.head_dim;
  const float scale = cfg.effective_scale();
  o.assign(static_cast<std::size_t>(cfg.num_q_heads) * cfg.batch_tokens * d_dim, 0.0f);

  std::vector<float> scores(static_cast<std::size_t>(cfg.kv_len));
  for (int qh = 0; qh < cfg.num_q_heads; ++qh) {
    const int kvh = qh / cfg.gqa_ratio;
    for (int tok = 0; tok < cfg.batch_tokens; ++tok) {
      const int q_pos = cfg.q_pos_for_token(tok);
      const float* q_vec =
          q.data() + (static_cast<std::size_t>(qh) * cfg.batch_tokens + tok) * d_dim;

      float max_s = -std::numeric_limits<float>::infinity();
      for (int kp = 0; kp < cfg.kv_len; ++kp) {
        if (!cfg.is_visible(q_pos, kp)) {
          scores[static_cast<std::size_t>(kp)] = -std::numeric_limits<float>::infinity();
          continue;
        }
        const float* k_vec =
            k.data() + (static_cast<std::size_t>(kvh) * cfg.kv_len + kp) * d_dim;
        double dot = 0.0;
        for (int d = 0; d < d_dim; ++d) {
          dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
        }
        const float s = static_cast<float>(dot * static_cast<double>(scale));
        scores[static_cast<std::size_t>(kp)] = s;
        if (s > max_s) {
          max_s = s;
        }
      }

      if (max_s == -std::numeric_limits<float>::infinity()) {
        continue;
      }

      double sum_exp = 0.0;
      for (int kp = 0; kp < cfg.kv_len; ++kp) {
        const float s = scores[static_cast<std::size_t>(kp)];
        if (s == -std::numeric_limits<float>::infinity()) {
          scores[static_cast<std::size_t>(kp)] = 0.0f;
          continue;
        }
        const double w = std::exp(static_cast<double>(s) - static_cast<double>(max_s));
        scores[static_cast<std::size_t>(kp)] = static_cast<float>(w);
        sum_exp += w;
      }

      float* o_vec =
          o.data() + (static_cast<std::size_t>(qh) * cfg.batch_tokens + tok) * d_dim;
      const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
      for (int kp = 0; kp < cfg.kv_len; ++kp) {
        const double w = static_cast<double>(scores[static_cast<std::size_t>(kp)]) * inv_sum;
        if (w == 0.0) {
          continue;
        }
        const float* v_vec =
            v.data() + (static_cast<std::size_t>(kvh) * cfg.kv_len + kp) * d_dim;
        for (int d = 0; d < d_dim; ++d) {
          o_vec[d] += static_cast<float>(w * static_cast<double>(v_vec[d]));
        }
      }
    }
  }
}

static void test_config_and_packing_geometry() {
  w9::DualHeadAttn8Config cfg{};
  cfg.num_q_heads = 32;
  cfg.num_kv_heads = 2;
  cfg.gqa_ratio = 16;
  cfg.head_dim = 128;
  cfg.batch_tokens = 8;
  cfg.kv_len = 512;
  cfg.q_start_pos = 504;
  cfg.swa_window = w9::kSwaWindow512;

  check(cfg.is_valid(), "Glimmer 32Q/2KV GQA-16 batch=8 config is valid");
  check(cfg.pairs_per_kv_head() == 8, "GQA-16 yields 8 head pairs per KV head");
  check(cfg.single_head_workgroups() == 32, "single-head workgroups == 32");
  check(cfg.packed_workgroups() == 16, "packed workgroups == 16");
  check(std::fabs(cfg.workgroup_reduction_ratio() - 2.0) < 1e-12,
        "workgroup reduction ratio == 2.0x");
  check(std::fabs(cfg.kv_load_reduction_ratio() - 2.0) < 1e-12,
        "KV load reduction ratio == 2.0x");

  // Column packing: h0 = 2*g in [0..7], h1 = 2*g+1 in [8..15]
  for (int c = 0; c < 8; ++c) {
    check(w9::DualHeadAttn8Config::col_head_slot(c) == 0,
          "columns [0..7] map to head slot 0 (h0 = 2*g)");
    check(w9::DualHeadAttn8Config::col_token(c) == c,
          "columns [0..7] map to token index c");
  }
  for (int c = 8; c < 16; ++c) {
    check(w9::DualHeadAttn8Config::col_head_slot(c) == 1,
          "columns [8..15] map to head slot 1 (h1 = 2*g+1)");
    check(w9::DualHeadAttn8Config::col_token(c) == c - 8,
          "columns [8..15] map to token index c-8");
  }
  check(cfg.global_q_head(0, 3, 0) == 6, "kv0 pair3 slot0 -> q_head 6");
  check(cfg.global_q_head(0, 3, 1) == 7, "kv0 pair3 slot1 -> q_head 7");
  check(cfg.global_q_head(1, 0, 0) == 16, "kv1 pair0 slot0 -> q_head 16");
  check(cfg.global_q_head(1, 0, 1) == 17, "kv1 pair0 slot1 -> q_head 17");

  // Invalid config checks
  auto bad_batch = cfg;
  bad_batch.batch_tokens = 9;
  check(!bad_batch.is_valid(), "batch_tokens > 8 must be rejected");

  auto bad_zero_batch = cfg;
  bad_zero_batch.batch_tokens = 0;
  check(!bad_zero_batch.is_valid(), "batch_tokens == 0 must be rejected");

  auto bad_gqa = cfg;
  bad_gqa.num_q_heads = 2;
  bad_gqa.num_kv_heads = 2;
  bad_gqa.gqa_ratio = 1;
  check(!bad_gqa.is_valid(), "gqa_ratio < 2 must be rejected");

  auto bad_odd_gqa = cfg;
  bad_odd_gqa.num_q_heads = 6;
  bad_odd_gqa.num_kv_heads = 2;
  bad_odd_gqa.gqa_ratio = 3;
  check(!bad_odd_gqa.is_valid(), "odd gqa_ratio must be rejected");
}

static void run_parity_case(
    int batch_tokens,
    int kv_len,
    int q_start_pos,
    int swa_window,
    uint64_t seed) {
  w9::DualHeadAttn8Config cfg{};
  cfg.num_q_heads = 32;
  cfg.num_kv_heads = 2;
  cfg.gqa_ratio = 16;  // Glimmer 32Q / 2KV
  cfg.head_dim = 64;   // Fast host test, multiple of kWmmaK (16)
  cfg.batch_tokens = batch_tokens;
  cfg.kv_len = kv_len;
  cfg.q_start_pos = q_start_pos;
  cfg.swa_window = swa_window;

  uint64_t rng = seed;
  std::vector<float> q(static_cast<std::size_t>(cfg.num_q_heads) * batch_tokens * cfg.head_dim);
  std::vector<float> k(static_cast<std::size_t>(cfg.num_kv_heads) * kv_len * cfg.head_dim);
  std::vector<float> v(static_cast<std::size_t>(cfg.num_kv_heads) * kv_len * cfg.head_dim);
  for (float& x : q) x = rand_float(rng, -1.0f, 1.0f);
  for (float& x : k) x = rand_float(rng, -1.0f, 1.0f);
  for (float& x : v) x = rand_float(rng, -1.0f, 1.0f);

  std::vector<float> o_ref;
  std::vector<float> o_packed(q.size(), 0.0f);
  naive_fp32_attention_ref(cfg, q, k, v, o_ref);

  set_env_var(w9::kEnvVar, "1");
  w9::DualHeadAttn8Stats stats{};
  const bool ran_packed =
      w9::dual_head_attn8_forward(cfg, q.data(), k.data(), v.data(), o_packed.data(), &stats);

  double max_abs_err = 0.0;
  for (std::size_t i = 0; i < o_ref.size(); ++i) {
    const double err = std::fabs(static_cast<double>(o_packed[i]) - static_cast<double>(o_ref[i]));
    if (err > max_abs_err) {
      max_abs_err = err;
    }
  }
  if (max_abs_err > g_global_max_abs_err) {
    g_global_max_abs_err = max_abs_err;
  }

  std::printf(
      "[CASE] batch=%d kv_len=%d q_start=%d swa=%d | max_abs_err=%.3e | "
      "wg=%d->%d (%.1fx) | kv_loads=%zu->%zu (%.1fx)\n",
      batch_tokens, kv_len, q_start_pos, swa_window, max_abs_err,
      static_cast<int>(stats.single_head_ref_workgroups),
      stats.workgroups_launched,
      stats.workgroup_reduction_factor(),
      stats.single_head_ref_kv_loads,
      stats.kv_token_loads,
      stats.kv_load_reduction_factor());

  check(ran_packed && stats.used_packed_path, "packed path must execute when enabled");
  check(max_abs_err <= 1e-4, "max_abs_err vs naive FP32 reference must be <= 1e-4");
  check(stats.workgroups_launched * 2 == static_cast<int>(stats.single_head_ref_workgroups),
        "workgroup count must be halved (2x reduction)");
  check(stats.kv_token_loads * 2ULL == stats.single_head_ref_kv_loads,
        "KV token loads must be halved (2x reduction)");
  check(stats.scratch_bytes == 0ULL, "SCR must be 0 B");
  check(stats.extra_lds_bytes == 0ULL, "extra LDS must be 0 B");
  check(stats.vgpr_budget <= 64U, "VGPR budget must be <= 64");
}

static void test_kill_switch_and_env() {
  set_env_var(w9::kEnvVar, nullptr);
  check(w9::w9_dual_head_attn8_enabled(), "env switch must be default-ON when unset");

  set_env_var(w9::kEnvVar, "0");
  check(!w9::w9_dual_head_attn8_enabled(), "env switch must disable on \"0\"");

  w9::DualHeadAttn8Config cfg{};
  cfg.num_q_heads = 32;
  cfg.num_kv_heads = 2;
  cfg.gqa_ratio = 16;
  cfg.head_dim = 64;
  cfg.batch_tokens = 4;
  cfg.kv_len = 64;
  cfg.q_start_pos = 60;
  cfg.swa_window = w9::kSwaWindow512;

  uint64_t rng = 0xCAFEBABE12345678ULL;
  std::vector<float> q(static_cast<std::size_t>(cfg.num_q_heads) * cfg.batch_tokens * cfg.head_dim);
  std::vector<float> k(static_cast<std::size_t>(cfg.num_kv_heads) * cfg.kv_len * cfg.head_dim);
  std::vector<float> v(static_cast<std::size_t>(cfg.num_kv_heads) * cfg.kv_len * cfg.head_dim);
  for (float& x : q) x = rand_float(rng, -1.0f, 1.0f);
  for (float& x : k) x = rand_float(rng, -1.0f, 1.0f);
  for (float& x : v) x = rand_float(rng, -1.0f, 1.0f);

  std::vector<float> o_disabled(q.size(), 0.0f);
  w9::DualHeadAttn8Stats stats_off{};
  const bool ran_packed =
      w9::dual_head_attn8_forward(cfg, q.data(), k.data(), v.data(), o_disabled.data(), &stats_off);
  check(!ran_packed && !stats_off.used_packed_path,
        "kill-switch \"0\" must fall back to single-head path");
  check(stats_off.workgroups_launched == 32,
        "single-head fallback launches 32 workgroups");

  set_env_var(w9::kEnvVar, "1");
  check(w9::w9_dual_head_attn8_enabled(), "env switch must enable on \"1\"");

  std::vector<float> o_enabled(q.size(), 0.0f);
  w9::DualHeadAttn8Stats stats_on{};
  const bool ran_packed_on =
      w9::dual_head_attn8_forward(cfg, q.data(), k.data(), v.data(), o_enabled.data(), &stats_on);
  check(ran_packed_on && stats_on.used_packed_path, "env \"1\" must run packed path");

  double max_diff = 0.0;
  for (std::size_t i = 0; i < o_disabled.size(); ++i) {
    max_diff = std::max(
        max_diff, std::fabs(static_cast<double>(o_disabled[i]) - static_cast<double>(o_enabled[i])));
  }
  check(max_diff <= 1e-4, "packed vs kill-switch fallback outputs must match within 1e-4");
  set_env_var(w9::kEnvVar, nullptr);
}

static void test_header_hygiene() {
  const std::string header_path =
      "engine/src/glimmer/hip/glimmer_w9_dual_head_attn8_gfx1101.hpp";
  std::ifstream ifs(header_path);
  check(ifs.is_open(), "header file must be readable for hygiene audit");
  if (!ifs.is_open()) {
    return;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string text = oss.str();

  // Construct forbidden literals indirectly so this test file stays clean too.
  const std::string f1 = std::string("v_dot4_") + "i32_i8";
  const std::string f2 = std::string("s_sign_") + "mask[16]";
  const std::string f3 = std::string("static float* ") + "s_scratch";

  check(text.find(f1) == std::string::npos, "forbidden dot4_i32_i8 absent from header");
  check(text.find(f2) == std::string::npos, "forbidden sign_mask[16] absent from header");
  check(text.find(f3) == std::string::npos, "forbidden static scratch ptr absent from header");
  check(text.find("__HIP_DEVICE_COMPILE__") != std::string::npos &&
            text.find("__gfx1101__") != std::string::npos,
        "device WMMA guarded by __HIP_DEVICE_COMPILE__ && __gfx1101__");
  check(text.find("__builtin_amdgcn_wmma_f32_16x16x16_f16_w32") != std::string::npos,
        "uses RDNA3 v_wmma_f32_16x16x16_f16 builtin");
  check(text.find("STRATA_GLIMMER_W9_DUAL_HEAD_ATTN8") != std::string::npos,
        "contains env switch STRATA_GLIMMER_W9_DUAL_HEAD_ATTN8");
}

int main() {
  test_config_and_packing_geometry();

  // Exact parity matrix: batch = 1, 4, 8; kv_len = 64, 512; gqa_ratio = 16
  // Include causal & sliding-window boundary positions.
  run_parity_case(1, 64, 63, w9::kSwaWindow512, 0x1111222233334444ULL);
  run_parity_case(4, 64, 60, w9::kSwaWindow512, 0x2222333344445555ULL);
  run_parity_case(8, 64, 56, w9::kSwaWindow512, 0x3333444455556666ULL);

  run_parity_case(1, 512, 511, w9::kSwaWindow512, 0x4444555566667777ULL);
  run_parity_case(4, 512, 508, w9::kSwaWindow512, 0x5555666677778888ULL);
  run_parity_case(8, 512, 504, w9::kSwaWindow512, 0x6666777788889999ULL);

  // Additional sliding-window W_swa = 2048 check (with active causal window)
  run_parity_case(8, 512, 480, w9::kSwaWindow2048, 0x777788889999AAAAULL);

  test_kill_switch_and_env();
  test_header_hygiene();

  std::printf(
      "\n[SUMMARY] passed=%d failed=%d global_max_abs_err=%.3e\n",
      g_passed, g_failed, g_global_max_abs_err);
  return (g_failed == 0) ? 0 : 1;
}

// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test for Track 3 (Wave 9 / Session 11 Part 23):
//   glimmer_w9_verify_rows8_head_gfx1101.hpp

#include "glimmer_w9_verify_rows8_head_gfx1101.hpp"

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

namespace w9 = strata::glimmer::w9_verify_rows8_head;

static int g_passed = 0;
static int g_failed = 0;
static double g_max_abs_err_q4k = 0.0;
static double g_max_abs_err_q6k = 0.0;
static double g_max_abs_err_q8_0 = 0.0;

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

static int argmax_row(const float* logits, int vocab_size) {
  int best_i = 0;
  float best_v = -std::numeric_limits<float>::infinity();
  for (int v = 0; v < vocab_size; ++v) {
    if (logits[v] > best_v) {
      best_v = logits[v];
      best_i = v;
    }
  }
  return best_i;
}

static void test_invariants_and_header_audit() {
  static_assert(w9::kWaveSize == 32U);
  static_assert(w9::kNumCusDefault == 60U);
  static_assert(w9::kHeadTileRows8 == 8 && w9::kHeadTileRows16 == 16);
  static_assert(w9::kScratchBytes == 0ULL);
  static_assert(w9::kLdsBytes == 0ULL);
  static_assert(w9::kVgprBudget <= 64U);
  static_assert(w9::kEstimatedTotalVgprs <= 64U);

  check(w9::kScratchBytes == 0ULL, "SCR must be 0 B");
  check(w9::kLdsBytes == 0ULL, "LDS must be 0 B");
  check(w9::kVgprBudget <= 64U, "VGPR budget must be <= 64");
  check(w9::kEstimatedTotalVgprs <= 64U, "Estimated total VGPRs must be <= 64");

  const std::string hdr_path =
      "engine/src/glimmer/hip/glimmer_w9_verify_rows8_head_gfx1101.hpp";
  std::ifstream ifs(hdr_path);
  check(ifs.is_open(), "Able to open W9 header for forbidden-pattern audit");
  if (ifs.is_open()) {
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();

    const std::string bad_dot4 = std::string("v_dot4_") + "i32_i8";
    const std::string bad_lut = std::string("s_sign_") + "mask[16]";
    const std::string bad_scr = std::string("static float* ") + "s_scratch";
    check(src.find(bad_dot4) == std::string::npos, "No forbidden signed-only dot4 opcode");
    check(src.find(bad_lut) == std::string::npos, "No forbidden sign-mask LDS LUT");
    check(src.find(bad_scr) == std::string::npos, "No forbidden static scratch pointer");
    check(src.find("__HIP_DEVICE_COMPILE__") != std::string::npos &&
              src.find("__gfx1101__") != std::string::npos,
          "Device ASM guarded by __HIP_DEVICE_COMPILE__ && __gfx1101__");
    check(src.find("v_dual_fmac_f32") != std::string::npos, "Uses v_dual_fmac_f32 inline ASM");
    check(src.find("ds_swizzle_b32") != std::string::npos, "Uses ds_swizzle_b32 inline ASM");
  }
}

static void test_tile_selector_and_utilization() {
  for (int n = 1; n <= 8; ++n) {
    check(w9::select_head_tile_rows_w9(n) == 8, "select_head_tile_rows_w9(1..8) == 8");
  }
  for (int n = 9; n <= 16; ++n) {
    check(w9::select_head_tile_rows_w9(n) == 16, "select_head_tile_rows_w9(9..16) == 16");
  }

  const auto m8_on = w9::compute_rows8_head_metrics(
      8, w9::kDefaultVocabSize, w9::kDefaultHiddenDim, w9::HeadQuantType::Q4_K, true);
  check(m8_on.used_rows8_fastpath, "n_rows=8 uses rows8 fastpath when enabled");
  check(m8_on.tile_rows_selected == 8, "n_rows=8 selects 8-row tile");
  check(std::fabs(m8_on.lane_utilization - 1.0) < 1e-12, "n_rows=8 achieves 100% lane utilization");
  check(std::fabs(m8_on.wasted_lane_fraction - 0.0) < 1e-12, "n_rows=8 achieves 0% wasted lanes");
  check(std::fabs(m8_on.lane_utilization_16 - 0.5) < 1e-12, "n_rows=8 on 16-row tile is 50% util");
  check(std::fabs(m8_on.wasted_lane_fraction_16 - 0.5) < 1e-12, "n_rows=8 on 16-row tile wastes 50%");
  check(m8_on.useful_flops == m8_on.tile_flops, "n_rows=8 useful FLOPs equal tile FLOPs");

  const uint64_t expected_blocks =
      static_cast<uint64_t>(w9::kDefaultVocabSize) *
      static_cast<uint64_t>(w9::kDefaultHiddenDim / w9::kSuperBlockK);
  check(m8_on.weight_blocks_read == expected_blocks, "Single-pass weight block read accounting");

  const auto m8_off = w9::compute_rows8_head_metrics(
      8, w9::kDefaultVocabSize, w9::kDefaultHiddenDim, w9::HeadQuantType::Q4_K, false);
  check(!m8_off.used_rows8_fastpath, "n_rows=8 disabled uses 16-row fallback");
  check(m8_off.tile_rows_selected == 16, "n_rows=8 disabled selects 16-row tile");
  check(std::fabs(m8_off.lane_utilization - 0.5) < 1e-12, "Disabled fallback has 50% lane utilization");
}

template <typename BlockT, typename MakeBlockFn>
static void run_parity_suite(
    const char* label,
    int vocab_size,
    int hidden_dim,
    int blk_elems,
    uint64_t seed,
    double& out_max_err,
    MakeBlockFn make_blk) {
  uint64_t rng = seed;
  const int n_blocks_per_row = hidden_dim / blk_elems;
  std::vector<BlockT> weights(static_cast<std::size_t>(vocab_size) * n_blocks_per_row);
  for (auto& b : weights) {
    b = make_blk(rng);
  }

  std::vector<float> hidden_max(static_cast<std::size_t>(16) * hidden_dim);
  for (float& x : hidden_max) {
    x = rand_float(rng, -1.0f, 1.0f);
  }

  set_env_var(w9::kEnvVar, "1");
  double max_err = 0.0;

  for (int n_rows = 1; n_rows <= 8; ++n_rows) {
    std::vector<float> logits_w9(static_cast<std::size_t>(n_rows) * vocab_size, 0.0f);
    std::vector<float> logits_ref(static_cast<std::size_t>(n_rows) * vocab_size, 0.0f);

    const auto m = w9::glimmer_verify_rows8_head_w9(
        weights.data(), vocab_size, hidden_dim, hidden_max.data(), n_rows, logits_w9.data());
    w9::glimmer_verify_rows16_ref_w9(
        weights.data(), vocab_size, hidden_dim, hidden_max.data(), n_rows, logits_ref.data());

    check(m.used_rows8_fastpath, "rows8 fastpath active for n_rows=1..8");
    check(m.tile_rows_selected == 8, "tile_rows_selected == 8 for n_rows=1..8");

    bool argmax_ok = true;
    for (int r = 0; r < n_rows; ++r) {
      const float* row_w9 = logits_w9.data() + static_cast<std::size_t>(r) * vocab_size;
      const float* row_ref = logits_ref.data() + static_cast<std::size_t>(r) * vocab_size;
      for (int v = 0; v < vocab_size; ++v) {
        const double err = std::fabs(static_cast<double>(row_w9[v]) - static_cast<double>(row_ref[v]));
        if (err > max_err) {
          max_err = err;
        }
      }
      if (argmax_row(row_w9, vocab_size) != argmax_row(row_ref, vocab_size)) {
        argmax_ok = false;
      }
    }
    check(argmax_ok, (std::string(label) + " argmax parity n_rows=" + std::to_string(n_rows)).c_str());
  }

  out_max_err = max_err;
  check(max_err <= 1e-5, (std::string(label) + " max_abs_err <= 1e-5").c_str());
}

static void test_env_kill_switch() {
  set_env_var(w9::kEnvVar, nullptr);
  check(w9::w9_verify_rows8_head_enabled(), "Env flag defaults ON when unset");

  set_env_var(w9::kEnvVar, "1");
  check(w9::w9_verify_rows8_head_enabled(), "Env flag ON for '1'");

  set_env_var(w9::kEnvVar, "0");
  check(!w9::w9_verify_rows8_head_enabled(), "Env flag OFF for '0'");

  set_env_var(w9::kEnvVar, "false");
  check(!w9::w9_verify_rows8_head_enabled(), "Env flag OFF for 'false'");

  set_env_var(w9::kEnvVar, "no");
  check(!w9::w9_verify_rows8_head_enabled(), "Env flag OFF for 'no'");

  set_env_var(w9::kEnvVar, "off");
  check(!w9::w9_verify_rows8_head_enabled(), "Env flag OFF for 'off'");

  // Verify runtime dispatch honors kill-switch (falls back to 16-row tile with exact parity).
  constexpr int kVocab = 32;
  constexpr int kHidden = 512;
  constexpr int kRows = 8;
  uint64_t rng = 0x51A7A9900ULL;
  std::vector<w9::BlockQ8_0> weights(static_cast<std::size_t>(kVocab) * (kHidden / w9::kBlockQ8));
  for (auto& b : weights) {
    b.d = rand_float(rng, 1e-3f, 2e-2f);
    for (int i = 0; i < w9::kBlockQ8; ++i) {
      b.q[static_cast<std::size_t>(i)] = static_cast<int8_t>(static_cast<int>(xorshift64(rng) % 255ULL) - 127);
    }
  }
  std::vector<float> hidden(static_cast<std::size_t>(kRows) * kHidden);
  for (float& x : hidden) {
    x = rand_float(rng, -1.0f, 1.0f);
  }
  std::vector<float> out_off(static_cast<std::size_t>(kRows) * kVocab, 0.0f);
  std::vector<float> out_ref(static_cast<std::size_t>(kRows) * kVocab, 0.0f);

  set_env_var(w9::kEnvVar, "0");
  const auto m_off = w9::glimmer_verify_rows8_head_w9(
      weights.data(), kVocab, kHidden, hidden.data(), kRows, out_off.data());
  w9::glimmer_verify_rows16_ref_w9(
      weights.data(), kVocab, kHidden, hidden.data(), kRows, out_ref.data());

  check(!m_off.used_rows8_fastpath, "Kill-switch disables rows8 fastpath");
  check(m_off.tile_rows_selected == 16, "Kill-switch selects 16-row tile");
  double err = 0.0;
  for (std::size_t i = 0; i < out_off.size(); ++i) {
    err = std::max(err, std::fabs(static_cast<double>(out_off[i]) - static_cast<double>(out_ref[i])));
  }
  check(err == 0.0, "Kill-switch fallback matches 16-row reference bitwise");

  set_env_var(w9::kEnvVar, nullptr);
}

int main() {
  test_invariants_and_header_audit();
  test_tile_selector_and_utilization();

  run_parity_suite<w9::BlockQ4K>(
      "Q4_K", 64, 512, w9::kSuperBlockK, 0x1111222233334444ULL, g_max_abs_err_q4k,
      [](uint64_t& rng) {
        w9::BlockQ4K b{};
        b.d = rand_float(rng, 1e-4f, 4e-3f);
        b.dmin = rand_float(rng, 5e-5f, 2e-3f);
        for (int s = 0; s < w9::kNumSubBlocksK; ++s) {
          b.scales[static_cast<std::size_t>(s)] = static_cast<uint8_t>(xorshift64(rng) % 64U);
          b.mins[static_cast<std::size_t>(s)] = static_cast<uint8_t>(xorshift64(rng) % 64U);
        }
        for (int i = 0; i < w9::kSuperBlockK; ++i) {
          b.q[static_cast<std::size_t>(i)] = static_cast<uint8_t>(xorshift64(rng) & 0x0FU);
        }
        return b;
      });

  run_parity_suite<w9::BlockQ6K>(
      "Q6_K", 64, 512, w9::kSuperBlockK, 0x2222333344445555ULL, g_max_abs_err_q6k,
      [](uint64_t& rng) {
        w9::BlockQ6K b{};
        b.d = rand_float(rng, 1e-4f, 4e-3f);
        for (int s = 0; s < 16; ++s) {
          b.scales[static_cast<std::size_t>(s)] =
              static_cast<int8_t>(static_cast<int>(xorshift64(rng) % 63ULL) - 31);
        }
        for (int i = 0; i < w9::kSuperBlockK; ++i) {
          b.q[static_cast<std::size_t>(i)] =
              static_cast<int8_t>(static_cast<int>(xorshift64(rng) % 64ULL) - 32);
        }
        return b;
      });

  run_parity_suite<w9::BlockQ8_0>(
      "Q8_0", 64, 512, w9::kBlockQ8, 0x3333444455556666ULL, g_max_abs_err_q8_0,
      [](uint64_t& rng) {
        w9::BlockQ8_0 b{};
        b.d = rand_float(rng, 5e-4f, 1e-2f);
        for (int i = 0; i < w9::kBlockQ8; ++i) {
          b.q[static_cast<std::size_t>(i)] =
              static_cast<int8_t>(static_cast<int>(xorshift64(rng) % 255ULL) - 127);
        }
        return b;
      });

  test_env_kill_switch();

  std::printf(
      "test_glimmer_w9_verify_rows8_head: passed=%d failed=%d "
      "max_abs_err(Q4_K)=%.3e max_abs_err(Q6_K)=%.3e max_abs_err(Q8_0)=%.3e\n",
      g_passed, g_failed, g_max_abs_err_q4k, g_max_abs_err_q6k, g_max_abs_err_q8_0);
  return (g_failed == 0) ? 0 : 1;
}

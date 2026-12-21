// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test for Track 2 (Wave 8 / Session 11 Part 22):
//   glimmer_w8_wmma_mins_32row_gfx1101.hpp

#include "glimmer_w8_wmma_mins_32row_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace w8 = strata::glimmer::w8_wmma_mins;

static int g_passed = 0;
static int g_failed = 0;
static double g_max_err_postloop_q4k = 0.0;
static double g_max_err_postloop_q5k = 0.0;
static double g_max_err_tile_4096 = 0.0;
static double g_max_err_tile_6656 = 0.0;
static double g_max_err_tile_19968 = 0.0;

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

static w8::WeightKSuperBlock make_weight_row(uint64_t& rng, bool is_q5k) {
  w8::WeightKSuperBlock w{};
  const uint32_t q_mask = is_q5k ? 31U : 15U;
  w.d = rand_float(rng, 1.0e-4f, 4.0e-3f);
  w.dmin = rand_float(rng, 5.0e-5f, 2.0e-3f);
  for (int s = 0; s < w8::kNumSubBlocks; ++s) {
    w.scales[s] = static_cast<uint8_t>(xorshift64(rng) % 64U);
    w.mins[s] = static_cast<uint8_t>(xorshift64(rng) % 64U);
  }
  for (int i = 0; i < w8::kSuperBlockSize; ++i) {
    w.q[i] = static_cast<uint8_t>(xorshift64(rng) & q_mask);
  }
  return w;
}

static void make_src1_cols(
    uint64_t& rng,
    int n_cols,
    std::vector<int8_t>& q1_cols,
    std::vector<w8::Src1KBlock>& src1_cols) {
  q1_cols.resize(static_cast<std::size_t>(n_cols * w8::kSuperBlockSize));
  src1_cols.resize(static_cast<std::size_t>(n_cols));
  std::vector<float> x(w8::kSuperBlockSize);
  for (int n = 0; n < n_cols; ++n) {
    for (int i = 0; i < w8::kSuperBlockSize; ++i) {
      x[static_cast<std::size_t>(i)] = rand_float(rng, -1.0f, 1.0f);
    }
    src1_cols[static_cast<std::size_t>(n)] =
        w8::build_src1_kblock(x.data(), q1_cols.data() + n * w8::kSuperBlockSize);
  }
}

static void test_invariants_and_header_audit() {
  static_assert(w8::kWaveSize == 32U);
  static_assert(w8::kNumCusDefault == 60U);
  static_assert(w8::kWmmaTileM == 16 && w8::kWmmaTileN == 16 && w8::kWmmaTileK == 16);
  static_assert(w8::kWmmaNmt == 2);
  static_assert(w8::kMinsIssuedAfterSubblockLoop);
  static_assert(w8::kScratchBytes == 0ULL);
  static_assert(w8::kLdsBytes == 0ULL);
  static_assert(w8::kSignMaskLdsLutBytes == 0ULL);
  static_assert(w8::kUsesForbiddenDot4I8 == 0U);
  static_assert(w8::kUsesStaticScratchPtr == 0U);

  check(w8::kScratchBytes == 0ULL, "SCR must be 0 B");
  check(w8::kLdsBytes == 0ULL, "LDS must be 0 B");
  check(w8::kMinsIssuedAfterSubblockLoop, "Mins must be issued strictly after sub-block loop");

  const std::string hdr_path =
      "engine/src/glimmer/hip/glimmer_w8_wmma_mins_32row_gfx1101.hpp";
  std::ifstream ifs(hdr_path);
  check(ifs.is_open(), "Able to open W8 header for forbidden-pattern audit");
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
          "Device WMMA builtin guarded by __HIP_DEVICE_COMPILE__ && __gfx1101__");
    check(src.find("__builtin_amdgcn_wmma_f32_16x16x16_f16_w32") != std::string::npos,
          "Uses gfx1101 FP16 WMMA builtin");
  }
}

static void test_env_kill_switch() {
  set_env_var(w8::kEnvVar, nullptr);
  check(w8::w8_wmma_mins_32row_enabled(), "Env flag defaults ON when unset");

  set_env_var(w8::kEnvVar, "1");
  check(w8::w8_wmma_mins_32row_enabled(), "Env flag ON for '1'");

  set_env_var(w8::kEnvVar, "0");
  check(!w8::w8_wmma_mins_32row_enabled(), "Env flag OFF for '0'");

  set_env_var(w8::kEnvVar, "false");
  check(!w8::w8_wmma_mins_32row_enabled(), "Env flag OFF for 'false'");

  set_env_var(w8::kEnvVar, "no");
  check(!w8::w8_wmma_mins_32row_enabled(), "Env flag OFF for 'no'");

  set_env_var(w8::kEnvVar, "off");
  check(!w8::w8_wmma_mins_32row_enabled(), "Env flag OFF for 'off'");

  // Verify dispatcher honors kill-switch (forces 16-row FMA fallback, 0 WMMA mins calls).
  uint64_t rng = 0xC0FFEE1234ULL;
  constexpr int kRows = 64;
  constexpr int kCols = 8;
  std::vector<w8::WeightKSuperBlock> w(kRows);
  for (int r = 0; r < kRows; ++r) {
    w[static_cast<std::size_t>(r)] = make_weight_row(rng, false);
  }
  std::vector<int8_t> q1;
  std::vector<w8::Src1KBlock> s1;
  make_src1_cols(rng, kCols, q1, s1);
  std::vector<float> out_off(kRows * kCols, 0.0f);
  std::vector<float> out_ref(kRows * kCols, 0.0f);

  w8::W8KernelStats st_off{};
  set_env_var(w8::kEnvVar, "0");
  w8::dispatch_q4k5k_wmma_w8(
      out_off.data(), kCols, kRows, kCols, w.data(), q1.data(), s1.data(), 60, false, &st_off);
  check(st_off.selected_row_tile == 16, "Kill-switch forces 16-row tile");
  check(st_off.wmma_mins_calls == 0ULL, "Kill-switch skips post-loop WMMA mins");
  check(st_off.src1_fragment_loads == static_cast<uint64_t>(kRows / 16),
        "Kill-switch uses 16-row src1 load count");

  for (int r = 0; r < kRows; r += 16) {
    w8::matmul_q4k5k_16row_per_subblock_fma(
        out_ref.data() + r * kCols, kCols, kCols, w.data() + r, q1.data(), s1.data());
  }
  double max_diff = 0.0;
  for (std::size_t i = 0; i < out_off.size(); ++i) {
    const double d = std::fabs(static_cast<double>(out_off[i]) - static_cast<double>(out_ref[i]));
    if (d > max_diff) max_diff = d;
  }
  check(max_diff == 0.0, "Kill-switch path is bit-exact with per-subblock FMA reference");

  set_env_var(w8::kEnvVar, nullptr);
}

static void test_tile_selector_60cu() {
  static_assert(w8::select_wmma_row_tile_w8(1, 60) == 16);
  static_assert(w8::select_wmma_row_tile_w8(2048, 60) == 16);
  static_assert(w8::select_wmma_row_tile_w8(3839, 60) == 16);
  static_assert(w8::select_wmma_row_tile_w8(3840, 60) == 32);
  static_assert(w8::select_wmma_row_tile_w8(4096, 60, true) == 16);
  static_assert(w8::select_wmma_row_tile_w8(4096, 60, false) == 32);
  static_assert(w8::select_wmma_row_tile_w8(6656, 60) == 32);
  static_assert(w8::select_wmma_row_tile_w8(19968, 60) == 32);
  static_assert(w8::select_wmma_row_tile_w8(6656, 60, true) == 32);
  static_assert(w8::select_wmma_row_tile_w8(19968, 60, true) == 32);
  static_assert(w8::select_wmma_row_tile_w8(1919, 30) == 16);
  static_assert(w8::select_wmma_row_tile_w8(1920, 30) == 32);

  check(w8::select_wmma_row_tile_w8(3839, 60) == 16, "3839 rows -> 16-row on 60 CUs");
  check(w8::select_wmma_row_tile_w8(3840, 60) == 32, "3840 rows -> 32-row on 60 CUs");
  check(w8::select_wmma_row_tile_w8(4096, 60, true) == 16,
        "4096 attn_q with allow_4096_16row -> 16-row on 60 CUs");
  check(w8::select_wmma_row_tile_w8(4096, 60, false) == 32,
        "4096 without allow_4096_16row -> 32-row on 60 CUs");
  check(w8::select_wmma_row_tile_w8(6656, 60) == 32, "6656 rows -> 32-row on 60 CUs");
  check(w8::select_wmma_row_tile_w8(19968, 60) == 32, "19968 rows -> 32-row on 60 CUs");
  check(w8::select_wmma_row_tile_w8(0, 60) == 16, "0 rows -> safe 16-row fallback");
  check(w8::select_wmma_row_tile_w8(6656, 0) == 16, "0 CUs -> safe 16-row fallback");
}

static double run_postloop_vs_fma_parity(bool is_q5k, uint64_t seed) {
  uint64_t rng = seed;
  constexpr int kTiles = 16;
  constexpr int kCols = 16;
  double max_abs_err = 0.0;

  for (int t = 0; t < kTiles; ++t) {
    w8::WeightKSuperBlock w16[16];
    for (int m = 0; m < 16; ++m) {
      w16[m] = make_weight_row(rng, is_q5k);
    }
    std::vector<int8_t> q1;
    std::vector<w8::Src1KBlock> s1;
    make_src1_cols(rng, kCols, q1, s1);

    float out_fma[16 * kCols]{};
    float out_wmma[16 * kCols]{};
    w8::W8KernelStats st{};
    w8::matmul_q4k5k_16row_per_subblock_fma(out_fma, kCols, kCols, w16, q1.data(), s1.data());
    w8::matmul_q4k5k_16row_postloop_wmma(out_wmma, kCols, kCols, w16, q1.data(), s1.data(), &st);
    check(st.wmma_mins_calls == 1ULL, "Single post-loop WMMA mins call per 16-row super-block");
    check(st.src1_fragment_loads == 1ULL, "Single src1 load per 16-row tile");

    for (int i = 0; i < 16 * kCols; ++i) {
      const double err = std::fabs(static_cast<double>(out_wmma[i]) - static_cast<double>(out_fma[i]));
      if (err > max_abs_err) {
        max_abs_err = err;
      }
    }
  }
  return max_abs_err;
}

static double run_32row_vs_16row_shape_parity(int n_rows, bool allow_4096_16row, uint64_t seed) {
  uint64_t rng = seed;
  constexpr int kCols = 16;
  std::vector<w8::WeightKSuperBlock> weights(static_cast<std::size_t>(n_rows));
  for (int r = 0; r < n_rows; ++r) {
    weights[static_cast<std::size_t>(r)] = make_weight_row(rng, (r & 1) != 0);
  }
  std::vector<int8_t> q1;
  std::vector<w8::Src1KBlock> s1;
  make_src1_cols(rng, kCols, q1, s1);

  std::vector<float> out_16(static_cast<std::size_t>(n_rows * kCols), 0.0f);
  std::vector<float> out_32(static_cast<std::size_t>(n_rows * kCols), 0.0f);
  w8::W8KernelStats st16{};
  w8::W8KernelStats st32{};

  // Explicit 16-row post-loop WMMA reference across full shape.
  for (int r = 0; r < n_rows; r += 16) {
    w8::matmul_q4k5k_16row_postloop_wmma(
        out_16.data() + r * kCols, kCols, kCols, weights.data() + r, q1.data(), s1.data(), &st16);
  }

  // Dispatched path (chooses 32-row dual-tile reuse on >= 3840 unless allow_4096_16row).
  set_env_var(w8::kEnvVar, "1");
  w8::dispatch_q4k5k_wmma_w8(
      out_32.data(), kCols, n_rows, kCols, weights.data(), q1.data(), s1.data(),
      60, allow_4096_16row, &st32);

  const int expected_tile = allow_4096_16row && n_rows <= 4096 ? 16 : 32;
  check(st32.selected_row_tile == expected_tile,
        "Dispatcher selects expected row tile for Glimmer shape");
  if (expected_tile == 32) {
    check(st32.src1_fragment_loads * 2ULL == st16.src1_fragment_loads,
          "32-row (NMT=2) cuts src1 fragment loads in half vs 16-row");
  } else {
    check(st32.src1_fragment_loads == st16.src1_fragment_loads,
          "16-row attn_q path matches 16-row src1 load count");
  }
  check(st32.wmma_mins_calls == st16.wmma_mins_calls,
        "WMMA mins call count matches 1 per 16-row tile");

  double max_abs_err = 0.0;
  for (std::size_t i = 0; i < out_16.size(); ++i) {
    const double err = std::fabs(static_cast<double>(out_32[i]) - static_cast<double>(out_16[i]));
    if (err > max_abs_err) {
      max_abs_err = err;
    }
  }
  return max_abs_err;
}

int main() {
  test_invariants_and_header_audit();
  test_env_kill_switch();
  test_tile_selector_60cu();

  g_max_err_postloop_q4k = run_postloop_vs_fma_parity(false, 0x1122334455667788ULL);
  check(g_max_err_postloop_q4k <= 1.0e-4, "Q4_K post-loop WMMA mins vs FMA max_abs_err <= 1e-4");

  g_max_err_postloop_q5k = run_postloop_vs_fma_parity(true, 0x99AABBCCDDEEFF00ULL);
  check(g_max_err_postloop_q5k <= 1.0e-4, "Q5_K post-loop WMMA mins vs FMA max_abs_err <= 1e-4");

  g_max_err_tile_4096 = run_32row_vs_16row_shape_parity(4096, true, 0x40964096ULL);
  check(g_max_err_tile_4096 <= 1.0e-4, "Glimmer shape 4096 parity <= 1e-4");

  g_max_err_tile_6656 = run_32row_vs_16row_shape_parity(6656, false, 0x66566656ULL);
  check(g_max_err_tile_6656 <= 1.0e-4, "Glimmer shape 6656 32-row vs 16-row parity <= 1e-4");

  g_max_err_tile_19968 = run_32row_vs_16row_shape_parity(19968, false, 0x1996819968ULL);
  check(g_max_err_tile_19968 <= 1.0e-4, "Glimmer shape 19968 32-row vs 16-row parity <= 1e-4");

  std::printf(
      "[RESULT] test_glimmer_w8_wmma_mins_32row: passed=%d failed=%d "
      "err_q4k=%.3e err_q5k=%.3e err_4096=%.3e err_6656=%.3e err_19968=%.3e\n",
      g_passed, g_failed,
      g_max_err_postloop_q4k, g_max_err_postloop_q5k,
      g_max_err_tile_4096, g_max_err_tile_6656, g_max_err_tile_19968);
  return (g_failed == 0) ? 0 : 1;
}

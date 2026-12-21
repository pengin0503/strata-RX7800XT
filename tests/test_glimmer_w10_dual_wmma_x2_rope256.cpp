// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test for Track 5 (Wave 10 / Session 11 Part 24):
//   glimmer_w10_dual_wmma_x2_rope256_gfx1101.hpp

#include "glimmer_w10_dual_wmma_x2_rope256_gfx1101.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace w10 = strata::glimmer::w10_dual_wmma_x2_rope256;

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

// Deterministic PRNG (xorshift64*).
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

static void fill_rope_tables(int pos, float base, std::array<float, w10::kRopeHalfDim>& c,
                             std::array<float, w10::kRopeHalfDim>& s) {
  for (int i = 0; i < w10::kRopeHalfDim; ++i) {
    const float freq =
        std::pow(base, -2.0f * static_cast<float>(i) / static_cast<float>(w10::kHeadDim));
    const float angle = static_cast<float>(pos) * freq;
    c[static_cast<std::size_t>(i)] = std::cos(angle);
    s[static_cast<std::size_t>(i)] = std::sin(angle);
  }
}

static void test_static_invariants() {
  check(w10::kWaveSize == 32U, "wave size must be 32");
  check(w10::kNumCusDefault == 60U, "RX 7800 XT CU count must be 60");
  check(w10::kScratchBytes == 0ULL, "SCR must be 0 B");
  check(w10::kIntermediateHbmBytes == 0ULL, "intermediate HBM must be 0 B");
  check(w10::kExtraLdsBytes == 0ULL, "extra LDS must be 0 B");
  check(w10::kMaxVgprBudget <= 64U, "VGPR budget must be <= 64");
  check(w10::kAFragLoadReductionFactor == 2U, "A-fragment load reduction must be 2x");
  check(w10::kHeadDim == 256, "head dim must be 256");
}

static void test_env_kill_switch() {
  set_env_var(w10::kEnvVar, nullptr);
  check(w10::w10_dual_wmma_x2_enabled(), "env unset defaults to ON");
  set_env_var(w10::kEnvVar, "");
  check(w10::w10_dual_wmma_x2_enabled(), "env empty defaults to ON");
  set_env_var(w10::kEnvVar, "1");
  check(w10::w10_dual_wmma_x2_enabled(), "env '1' enables");
  set_env_var(w10::kEnvVar, "0");
  check(!w10::w10_dual_wmma_x2_enabled(), "env '0' disables");
  set_env_var(w10::kEnvVar, "false");
  check(!w10::w10_dual_wmma_x2_enabled(), "env 'false' disables");
  set_env_var(w10::kEnvVar, "no");
  check(!w10::w10_dual_wmma_x2_enabled(), "env 'no' disables");
  set_env_var(w10::kEnvVar, "off");
  check(!w10::w10_dual_wmma_x2_enabled(), "env 'off' disables");
  set_env_var(w10::kEnvVar, nullptr);
}

static double test_paired_wmma_x2_parity() {
  uint64_t rng = 0xD84D86161024BEEFULL;
  double max_err = 0.0;
  bool all_bit_exact = true;

  for (int trial = 0; trial < 16; ++trial) {
    std::array<float, 256> c0_ref{};
    std::array<float, 256> c1_ref{};
    std::array<float, 256> c0_x2{};
    std::array<float, 256> c1_x2{};

    for (std::size_t i = 0; i < 256; ++i) {
      c0_ref[i] = c0_x2[i] = rand_float(rng, -0.5f, 0.5f);
      c1_ref[i] = c1_x2[i] = rand_float(rng, -0.5f, 0.5f);
    }

    // Accumulate across 4 K-tiles to exercise realistic GEMM accumulation.
    for (int kt = 0; kt < 4; ++kt) {
      std::array<uint16_t, 256> a_f16{};
      std::array<uint16_t, 256> b0_f16{};
      std::array<uint16_t, 256> b1_f16{};
      for (std::size_t i = 0; i < 256; ++i) {
        a_f16[i] = w10::fp32_to_fp16_bits(rand_float(rng, -1.5f, 1.5f));
        b0_f16[i] = w10::fp32_to_fp16_bits(rand_float(rng, -1.5f, 1.5f));
        b1_f16[i] = w10::fp32_to_fp16_bits(rand_float(rng, -1.5f, 1.5f));
      }

      // Reference: 2 independent single WMMAs.
      w10::rdna3_mma_f16_f16_single_w10(a_f16, b0_f16, c0_ref);
      w10::rdna3_mma_f16_f16_single_w10(a_f16, b1_f16, c1_ref);

      // Paired x2 fast path.
      set_env_var(w10::kEnvVar, "1");
      const auto stats =
          w10::rdna3_mma_f16_f16_x2_w10(a_f16, b0_f16, b1_f16, c0_x2, c1_x2);
      check(stats.used_fast_path, "paired WMMA x2 fast path active when enabled");
      check(stats.a_frag_loads == 1U, "paired WMMA x2 loads A fragment once");
      check(stats.wmma_ops_issued == 2U, "paired WMMA x2 issues 2 WMMA ops");
      check(stats.scratch_bytes == 0ULL, "paired WMMA x2 uses 0 B scratch");
    }

    if (std::memcmp(c0_ref.data(), c0_x2.data(), sizeof(c0_ref)) != 0 ||
        std::memcmp(c1_ref.data(), c1_x2.data(), sizeof(c1_ref)) != 0) {
      all_bit_exact = false;
    }
    for (std::size_t i = 0; i < 256; ++i) {
      max_err = std::max(max_err, static_cast<double>(std::fabs(c0_ref[i] - c0_x2[i])));
      max_err = std::max(max_err, static_cast<double>(std::fabs(c1_ref[i] - c1_x2[i])));
    }
  }

  check(all_bit_exact, "paired WMMA x2 must be bit-exact vs 2 single WMMAs");
  check(max_err == 0.0, "paired WMMA x2 max_abs_err must be 0.0");

  // Kill-switch test for paired WMMA x2.
  std::array<uint16_t, 256> a_f16{};
  std::array<uint16_t, 256> b0_f16{};
  std::array<uint16_t, 256> b1_f16{};
  std::array<float, 256> c0_off{};
  std::array<float, 256> c1_off{};
  std::array<float, 256> c0_on{};
  std::array<float, 256> c1_on{};
  for (std::size_t i = 0; i < 256; ++i) {
    a_f16[i] = w10::fp32_to_fp16_bits(rand_float(rng, -1.0f, 1.0f));
    b0_f16[i] = w10::fp32_to_fp16_bits(rand_float(rng, -1.0f, 1.0f));
    b1_f16[i] = w10::fp32_to_fp16_bits(rand_float(rng, -1.0f, 1.0f));
  }
  set_env_var(w10::kEnvVar, "0");
  const auto off_stats =
      w10::rdna3_mma_f16_f16_x2_w10(a_f16, b0_f16, b1_f16, c0_off, c1_off);
  check(!off_stats.used_fast_path, "paired WMMA x2 kill-switch disables fast path");
  check(off_stats.a_frag_loads == 2U, "kill-switch fallback loads A twice");
  set_env_var(w10::kEnvVar, "1");
  const auto on_stats =
      w10::rdna3_mma_f16_f16_x2_w10(a_f16, b0_f16, b1_f16, c0_on, c1_on);
  check(on_stats.used_fast_path, "re-enabling env restores paired WMMA x2");
  check(std::memcmp(c0_off.data(), c0_on.data(), sizeof(c0_on)) == 0 &&
            std::memcmp(c1_off.data(), c1_on.data(), sizeof(c1_on)) == 0,
        "kill-switch off vs on yields bit-exact outputs");

  set_env_var(w10::kEnvVar, nullptr);
  return max_err;
}

static void test_fused_qknorm_rope256_i8(double& out_max_pre_quant_err,
                                         double& out_max_quant_err) {
  uint64_t rng = 0x51A7E256991101ULL;
  out_max_pre_quant_err = 0.0;
  out_max_quant_err = 0.0;

  const std::array<w10::RopeLayout, 2> layouts = {
      w10::RopeLayout::kNeoX,
      w10::RopeLayout::kInterleaved,
  };
  const std::array<int, 4> positions = {0, 17, 127, 4095};

  for (w10::RopeLayout layout : layouts) {
    for (int pos : positions) {
      std::array<float, w10::kHeadDim> in_qk{};
      std::array<float, w10::kHeadDim> norm_w{};
      std::array<float, w10::kRopeHalfDim> cos_tbl{};
      std::array<float, w10::kRopeHalfDim> sin_tbl{};
      fill_rope_tables(pos, 10000.0f, cos_tbl, sin_tbl);

      for (int i = 0; i < w10::kHeadDim; ++i) {
        in_qk[static_cast<std::size_t>(i)] = rand_float(rng, -3.0f, 3.0f);
        norm_w[static_cast<std::size_t>(i)] = rand_float(rng, 0.5f, 1.5f);
      }

      std::array<float, w10::kHeadDim> ref_pre{};
      std::array<int8_t, w10::kHeadDim> ref_i8{};
      float ref_scale = 0.0f;
      w10::baseline_3pass_qknorm_rope256_i8(
          in_qk.data(), norm_w.data(), cos_tbl.data(), sin_tbl.data(),
          1e-6f, layout, ref_pre.data(), ref_i8.data(), &ref_scale);

      std::array<float, w10::kHeadDim> fused_pre{};
      std::array<int8_t, w10::kHeadDim> fused_i8{};
      float fused_scale = 0.0f;
      set_env_var(w10::kEnvVar, "1");
      const auto stats = w10::glimmer_fused_qknorm_rope256_i8_w10(
          in_qk.data(), norm_w.data(), cos_tbl.data(), sin_tbl.data(),
          1e-6f, layout, fused_pre.data(), fused_i8.data(), &fused_scale);

      check(stats.used_fast_path, "fused QK-Norm+RoPE-256+INT8 fast path active");
      check(stats.intermediate_hbm_bytes == 0ULL, "fused epilogue uses 0 B intermediate HBM");
      check(stats.scratch_bytes == 0ULL, "fused epilogue uses 0 B scratch");

      for (int i = 0; i < w10::kHeadDim; ++i) {
        const double pre_err =
            std::fabs(static_cast<double>(fused_pre[static_cast<std::size_t>(i)]) -
                      static_cast<double>(ref_pre[static_cast<std::size_t>(i)]));
        out_max_pre_quant_err = std::max(out_max_pre_quant_err, pre_err);

        const double deq_fused =
            static_cast<double>(fused_i8[static_cast<std::size_t>(i)]) * fused_scale;
        const double deq_ref =
            static_cast<double>(ref_i8[static_cast<std::size_t>(i)]) * ref_scale;
        // Compare quantized dequant value against both 3-pass ref and pre-quant FP32.
        const double q_err = std::fabs(deq_fused - static_cast<double>(ref_pre[static_cast<std::size_t>(i)]));
        const double q_vs_q_err = std::fabs(deq_fused - deq_ref);
        out_max_quant_err = std::max(out_max_quant_err, std::max(q_err, q_vs_q_err));
      }
    }
  }

  // Zero-vector edge case.
  {
    std::array<float, w10::kHeadDim> zeros{};
    std::array<float, w10::kHeadDim> ones{};
    ones.fill(1.0f);
    std::array<float, w10::kRopeHalfDim> c{};
    std::array<float, w10::kRopeHalfDim> s{};
    c.fill(1.0f);
    s.fill(0.0f);
    std::array<float, w10::kHeadDim> pre{};
    std::array<int8_t, w10::kHeadDim> q{};
    float sc = 0.0f;
    w10::glimmer_fused_qknorm_rope256_i8_w10(
        zeros.data(), ones.data(), c.data(), s.data(),
        1e-6f, w10::RopeLayout::kNeoX, pre.data(), q.data(), &sc);
    bool all_zero = true;
    for (int i = 0; i < w10::kHeadDim; ++i) {
      if (q[static_cast<std::size_t>(i)] != 0 || pre[static_cast<std::size_t>(i)] != 0.0f) {
        all_zero = false;
      }
    }
    check(all_zero && sc == 1.0f, "zero input produces zero output and safe scale=1.0");
  }

  // Kill-switch test for fused epilogue.
  {
    std::array<float, w10::kHeadDim> in_qk{};
    std::array<float, w10::kHeadDim> norm_w{};
    std::array<float, w10::kRopeHalfDim> c{};
    std::array<float, w10::kRopeHalfDim> s{};
    fill_rope_tables(5, 10000.0f, c, s);
    for (int i = 0; i < w10::kHeadDim; ++i) {
      in_qk[static_cast<std::size_t>(i)] = rand_float(rng, -2.0f, 2.0f);
      norm_w[static_cast<std::size_t>(i)] = 1.0f;
    }
    std::array<int8_t, w10::kHeadDim> q_off{};
    float sc_off = 0.0f;
    set_env_var(w10::kEnvVar, "0");
    const auto off_stats = w10::glimmer_fused_qknorm_rope256_i8_w10(
        in_qk.data(), norm_w.data(), c.data(), s.data(),
        1e-6f, w10::RopeLayout::kNeoX, nullptr, q_off.data(), &sc_off);
    check(!off_stats.used_fast_path, "fused epilogue kill-switch disables fast path");
    check(off_stats.intermediate_hbm_bytes > 0ULL,
          "kill-switch baseline reports nonzero intermediate HBM bytes");
  }

  check(out_max_pre_quant_err <= 1e-5, "pre-quant max_abs_err <= 1e-5");
  check(out_max_quant_err <= 2e-2, "quantized max_abs_err <= 2e-2");
  set_env_var(w10::kEnvVar, nullptr);
}

static void test_forbidden_patterns_absent() {
  const char* path =
      "/working_dir/c_dcaa0d4509f66290/repo_latest/engine/src/glimmer/hip/"
      "glimmer_w10_dual_wmma_x2_rope256_gfx1101.hpp";
  std::ifstream ifs(path);
  check(ifs.good(), "header file readable for hygiene scan");
  if (!ifs.good()) {
    return;
  }
  std::stringstream ss;
  ss << ifs.rdbuf();
  const std::string src = ss.str();

  const std::string forb_dot4 = std::string("v_dot4_") + "i32_i8";
  const std::string forb_lut = std::string("s_sign_") + "mask[16]";
  const std::string forb_scr = std::string("static float* ") + "s_scratch";

  check(src.find(forb_dot4) == std::string::npos, "forbidden dot4 opcode absent");
  check(src.find(forb_lut) == std::string::npos, "forbidden sign-mask LUT absent");
  check(src.find(forb_scr) == std::string::npos, "forbidden static scratch ptr absent");
}

int main() {
  test_static_invariants();
  test_env_kill_switch();
  const double wmma_max_err = test_paired_wmma_x2_parity();
  double pre_quant_max_err = 0.0;
  double quant_max_err = 0.0;
  test_fused_qknorm_rope256_i8(pre_quant_max_err, quant_max_err);
  test_forbidden_patterns_absent();

  std::printf(
      "test_glimmer_w10_dual_wmma_x2_rope256: passed=%d failed=%d "
      "wmma_x2_max_abs_err=%.3e pre_quant_max_abs_err=%.3e quant_max_abs_err=%.3e\n",
      g_passed, g_failed, wmma_max_err, pre_quant_max_err, quant_max_err);
  return (g_failed == 0) ? 0 : 1;
}

// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test for Track 4 (Wave 8 / Session 11 Part 22):
//   glimmer_w8_oneshot_expand_f16_gfx1101.hpp

#include "glimmer_w8_oneshot_expand_f16_gfx1101.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace w8 = strata::glimmer::w8_oneshot_f16;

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

static double compute_l2_rel_err(const std::vector<float>& got,
                                 const std::vector<float>& ref) {
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double diff = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    num += diff * diff;
    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

static void test_invariants_and_header_audit() {
  static_assert(w8::kWaveSize == 32U);
  static_assert(w8::kNumCus == 60U);
  static_assert(w8::kScratchBytes == 0ULL);
  static_assert(w8::kDynamicAllocBytes == 0ULL);
  static_assert(w8::kLdsBytes == 0ULL);
  static_assert(w8::kSignMaskLdsLutBytes == 0ULL);
  static_assert(w8::kUsesForbiddenDot4I8 == 0U);
  static_assert(w8::kUsesStaticScratchPtr == 0U);
  static_assert(sizeof(w8::Q8_0Block32) == 34ULL);
  static_assert(sizeof(w8::Q8_1Block32) == 36ULL);

  check(w8::kScratchBytes == 0ULL, "SCR must be 0 B");
  check(w8::kDynamicAllocBytes == 0ULL, "Dynamic alloc must be 0 B");
  check(w8::kLdsBytes == 0ULL, "LDS must be 0 B");

  const std::string hdr_path =
      "engine/src/glimmer/hip/glimmer_w8_oneshot_expand_f16_gfx1101.hpp";
  std::ifstream ifs(hdr_path);
  check(ifs.is_open(), "Open W8 header for forbidden-pattern audit");
  if (ifs.is_open()) {
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();
    const std::string bad_dot4 = std::string("v_dot4_") + "i32_i8";
    const std::string bad_lut = std::string("s_sign_") + "mask[16]";
    const std::string bad_scr = std::string("static float* ") + "s_scratch";
    check(src.find(bad_dot4) == std::string::npos, "No forbidden signed-only dot4 opcode");
    check(src.find(bad_lut) == std::string::npos, "No forbidden LDS sign-mask LUT");
    check(src.find(bad_scr) == std::string::npos, "No forbidden static scratch pointer");
    check(src.find("__HIP_DEVICE_COMPILE__") != std::string::npos &&
              src.find("__gfx1101__") != std::string::npos,
          "Device inline ASM guarded by __HIP_DEVICE_COMPILE__ && __gfx1101__");
    check(src.find("v_perm_b32") != std::string::npos,
          "Uses v_perm_b32 for 0/2 & 1/3 byte-pair packing");
  }
}

static void test_byte_pair_02_13_exact() {
  const uint32_t cases[] = {
      0x00000000U,
      0xFFFFFFFFU,
      0x04030201U,
      0x807F01FEU,
      0x12345678U,
      0xA55A3CC3U,
  };
  for (uint32_t w : cases) {
    uint32_t pair02 = 0U;
    uint32_t pair13 = 0U;
    w8::rdna3_pack_byte_pairs_02_13(w, pair02, pair13);
    const uint32_t b0 = w & 0xFFU;
    const uint32_t b1 = (w >> 8U) & 0xFFU;
    const uint32_t b2 = (w >> 16U) & 0xFFU;
    const uint32_t b3 = (w >> 24U) & 0xFFU;
    check(pair02 == (b0 | (b2 << 16U)), "pair02 matches bytes 0 & 2");
    check(pair13 == (b1 | (b3 << 16U)), "pair13 matches bytes 1 & 3");
    check(((pair02 & 0xFF00FF00U) == 0U) && ((pair13 & 0xFF00FF00U) == 0U),
          "High bytes of each 16-bit lane are zeroed");
  }

  // Verify exhaustive signed int8 [-128, 127] magic-bias binary16 conversion.
  const uint16_t one_f16 = w8::f32_to_f16_bits(1.0f);
  bool all_i8_exact = true;
  for (int v = -128; v <= 127; ++v) {
    const uint8_t b = static_cast<uint8_t>(static_cast<int8_t>(v));
    const uint32_t packed = static_cast<uint32_t>(b) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(-v - 1))) << 16U);
    uint32_t p02 = 0U;
    uint32_t p13 = 0U;
    w8::rdna3_pack_byte_pairs_02_13(packed, p02, p13);
    const uint32_t h02 = w8::rdna3_i8pair_scale_to_f16x2_bits(p02, one_f16);
    const float f0 = w8::f16_bits_to_f32(static_cast<uint16_t>(h02 & 0xFFFFU));
    const float f2 = w8::f16_bits_to_f32(static_cast<uint16_t>(h02 >> 16U));
    if (f0 != static_cast<float>(v) || f2 != static_cast<float>(-v - 1)) {
      all_i8_exact = false;
      break;
    }
  }
  check(all_i8_exact, "Exhaustive int8 [-128, 127] -> binary16 magic pack is exact");

  // Randomized 4096-word byte-pair verification.
  std::mt19937 rng(20261221U);
  bool fuzz_ok = true;
  for (int i = 0; i < 4096; ++i) {
    const uint32_t w = rng();
    uint32_t p02 = 0U;
    uint32_t p13 = 0U;
    w8::rdna3_pack_byte_pairs_02_13(w, p02, p13);
    const uint32_t exp02 = (w & 0xFFU) | (((w >> 16U) & 0xFFU) << 16U);
    const uint32_t exp13 = ((w >> 8U) & 0xFFU) | (((w >> 24U) & 0xFFU) << 16U);
    if (p02 != exp02 || p13 != exp13) {
      fuzz_ok = false;
      break;
    }
  }
  check(fuzz_ok, "4096-word randomized 0/2 & 1/3 byte-pair unpack exact");
}

static void test_env_kill_switch_and_guards() {
  set_env_var(w8::kEnvVar, nullptr);
  check(w8::oneshot_expand_f16_enabled(), "Env flag defaults ON when unset");

  set_env_var(w8::kEnvVar, "0");
  check(!w8::oneshot_expand_f16_enabled(), "Env flag disables on '0'");

  w8::Q8_0Block32 blk{};
  blk.d_f16 = w8::f32_to_f16_bits(0.125f);
  std::vector<uint16_t> dst(w8::kQ8BlockElems, 0xDEADU);
  w8::SharedF16ActivationBuffer view{};
  const auto disabled_res = w8::glimmer_oneshot_expand_q8_to_f16_w8(
      &blk, w8::Q8Format::kQ8_0, dst.data(), dst.size(), 1, 1,
      w8::ProjectionGroup::kQkv, &view);
  check(!disabled_res.executed, "Expansion skipped when kill-switch=0");
  check(!view.valid, "View marked invalid when kill-switch=0");
  check(dst[0] == 0xDEADU, "Destination buffer untouched when kill-switch=0");

  set_env_var(w8::kEnvVar, "false");
  check(!w8::oneshot_expand_f16_enabled(), "Env flag disables on 'false'");
  set_env_var(w8::kEnvVar, "no");
  check(!w8::oneshot_expand_f16_enabled(), "Env flag disables on 'no'");
  set_env_var(w8::kEnvVar, "off");
  check(!w8::oneshot_expand_f16_enabled(), "Env flag disables on 'off'");
  set_env_var(w8::kEnvVar, "1");
  check(w8::oneshot_expand_f16_enabled(), "Env flag re-enables on '1'");

  // Guard checks
  const auto null_res = w8::glimmer_oneshot_expand_q8_0_to_f16_w8(
      nullptr, dst.data(), dst.size(), 1, 1);
  check(!null_res.executed, "Null source rejected");
  const auto small_res = w8::glimmer_oneshot_expand_q8_0_to_f16_w8(
      &blk, dst.data(), 16, 1, 1);
  check(!small_res.executed, "Small dst capacity rejected");
  const auto bad_shape = w8::glimmer_oneshot_expand_q8_0_to_f16_w8(
      &blk, dst.data(), dst.size(), 0, 1);
  check(!bad_shape.executed, "Zero rows rejected");

  set_env_var(w8::kEnvVar, nullptr);
}

static void test_q8_expansion_accuracy_and_sharing() {
  set_env_var(w8::kEnvVar, nullptr);
  constexpr int M = 8;
  constexpr int n_blocks = 16;  // K = 512
  constexpr int K = n_blocks * w8::kQ8BlockElems;
  constexpr std::size_t total_blocks = static_cast<std::size_t>(M) * n_blocks;
  constexpr std::size_t total_elems = total_blocks * w8::kQ8BlockElems;

  std::mt19937 rng(42U);
  std::uniform_real_distribution<float> scale_dist(0.005f, 0.25f);
  std::uniform_int_distribution<int> q_dist(-127, 127);

  std::vector<w8::Q8_0Block32> x_q80(total_blocks);
  std::vector<w8::Q8_1Block32> x_q81(total_blocks);
  std::vector<float> x_ref_f32(total_elems);

  for (std::size_t b = 0; b < total_blocks; ++b) {
    const float d = scale_dist(rng);
    const uint16_t d_f16 = w8::f32_to_f16_bits(d);
    const float d_quant = w8::f16_bits_to_f32(d_f16);
    x_q80[b].d_f16 = d_f16;
    x_q81[b].d_f16 = d_f16;
    int32_t sum_q = 0;
    for (int i = 0; i < w8::kQ8BlockElems; ++i) {
      const int8_t q = static_cast<int8_t>(q_dist(rng));
      x_q80[b].qs[i] = q;
      x_q81[b].qs[i] = q;
      sum_q += q;
      x_ref_f32[b * w8::kQ8BlockElems + i] = d_quant * static_cast<float>(q);
    }
    x_q81[b].s_f16 = w8::f32_to_f16_bits(d_quant * static_cast<float>(sum_q));
  }

  // Expand Q8_0 once for Q/K/V (3x reuse)
  std::vector<uint16_t> shared_f16_q80(total_elems, 0U);
  w8::SharedF16ActivationBuffer view_qkv{};
  const auto res_q80 = w8::glimmer_oneshot_expand_q8_to_f16_w8(
      x_q80.data(), w8::Q8Format::kQ8_0,
      shared_f16_q80.data(), shared_f16_q80.size(),
      M, n_blocks, w8::ProjectionGroup::kQkv, &view_qkv);
  check(res_q80.executed, "Q8_0 one-shot expansion executed");
  check(view_qkv.valid && view_qkv.reuse_factor == 3U, "QKV view reuse_factor == 3");

  // Expand Q8_1 once for gate/up (2x reuse)
  std::vector<uint16_t> shared_f16_q81(total_elems, 0U);
  w8::SharedF16ActivationBuffer view_gu{};
  const auto res_q81 = w8::glimmer_oneshot_expand_q8_to_f16_w8(
      x_q81.data(), w8::Q8Format::kQ8_1,
      shared_f16_q81.data(), shared_f16_q81.size(),
      M, n_blocks, w8::ProjectionGroup::kGateUp, &view_gu);
  check(res_q81.executed, "Q8_1 one-shot expansion executed");
  check(view_gu.valid && view_gu.reuse_factor == 2U, "gate/up view reuse_factor == 2");

  // Verify Q8_0 and Q8_1 produce identical FP16 output bits.
  check(shared_f16_q80 == shared_f16_q81, "Q8_0 and Q8_1 produce identical FP16 outputs");

  // Measure elementwise expansion relative error against FP32 reference.
  std::vector<float> got_f32(total_elems);
  double max_rel = 0.0;
  for (std::size_t i = 0; i < total_elems; ++i) {
    got_f32[i] = w8::f16_bits_to_f32(shared_f16_q80[i]);
    const double ref = static_cast<double>(x_ref_f32[i]);
    const double err = std::fabs(static_cast<double>(got_f32[i]) - ref);
    if (std::fabs(ref) > 1e-6) {
      const double rel = err / std::fabs(ref);
      if (rel > max_rel) max_rel = rel;
    }
  }
  const double expand_l2_rel = compute_l2_rel_err(got_f32, x_ref_f32);
  std::printf("[INFO] Expansion Q8->FP16: max_rel=%.3e l2_rel=%.3e\n",
              max_rel, expand_l2_rel);
  check(max_rel <= 1e-3, "Q8->FP16 max relative error <= 1e-3");
  check(expand_l2_rel <= 1e-3, "Q8->FP16 L2 relative error <= 1e-3");

  // Multi-projection sharing parity: Q/K/V (3x) and gate/up (2x).
  std::uniform_real_distribution<float> w_dist(-0.5f, 0.5f);
  constexpr int N_proj = 24;
  auto make_w = [&](int cols) {
    std::vector<float> w(static_cast<std::size_t>(cols) * K);
    for (float& v : w) v = w_dist(rng);
    return w;
  };
  auto run_ref_gemm = [&](const std::vector<float>& w, int cols) {
    std::vector<float> y(static_cast<std::size_t>(M) * cols, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < cols; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
          acc += x_ref_f32[static_cast<std::size_t>(m) * K + k] *
                 w[static_cast<std::size_t>(n) * K + k];
        }
        y[static_cast<std::size_t>(m) * cols + n] = acc;
      }
    }
    return y;
  };

  // Q/K/V sharing (3x reuse)
  const auto w_q = make_w(N_proj);
  const auto w_k = make_w(N_proj);
  const auto w_v = make_w(N_proj);
  std::vector<float> y_q(M * N_proj), y_k(M * N_proj), y_v(M * N_proj);
  w8::glimmer_shared_f16_gemm_ref(view_qkv, w_q.data(), y_q.data(), N_proj);
  w8::glimmer_shared_f16_gemm_ref(view_qkv, w_k.data(), y_k.data(), N_proj);
  w8::glimmer_shared_f16_gemm_ref(view_qkv, w_v.data(), y_v.data(), N_proj);

  const double q_err = compute_l2_rel_err(y_q, run_ref_gemm(w_q, N_proj));
  const double k_err = compute_l2_rel_err(y_k, run_ref_gemm(w_k, N_proj));
  const double v_err = compute_l2_rel_err(y_v, run_ref_gemm(w_v, N_proj));
  std::printf("[INFO] QKV sharing L2 rel err: Q=%.3e K=%.3e V=%.3e\n",
              q_err, k_err, v_err);
  check(q_err <= 1e-3 && k_err <= 1e-3 && v_err <= 1e-3,
        "Q/K/V shared-FP16 projections L2 rel err <= 1e-3");

  // gate/up sharing (2x reuse)
  const auto w_gate = make_w(N_proj);
  const auto w_up = make_w(N_proj);
  std::vector<float> y_gate(M * N_proj), y_up(M * N_proj);
  w8::glimmer_shared_f16_gemm_ref(view_gu, w_gate.data(), y_gate.data(), N_proj);
  w8::glimmer_shared_f16_gemm_ref(view_gu, w_up.data(), y_up.data(), N_proj);

  const double g_err = compute_l2_rel_err(y_gate, run_ref_gemm(w_gate, N_proj));
  const double u_err = compute_l2_rel_err(y_up, run_ref_gemm(w_up, N_proj));
  std::printf("[INFO] Gate/Up sharing L2 rel err: gate=%.3e up=%.3e\n",
              g_err, u_err);
  check(g_err <= 1e-3 && u_err <= 1e-3,
        "gate/up shared-FP16 projections L2 rel err <= 1e-3");

  // Traffic & ALU reuse accounting checks.
  const auto& acc_qkv = res_q80.accounting;
  check(acc_qkv.reuse_factor == 3U, "QKV accounting reuse_factor == 3");
  check(acc_qkv.baseline_q8_reads_bytes == acc_qkv.input_bytes_q8 * 3ULL,
        "QKV baseline Q8 reads == 3x input_bytes_q8");
  check(acc_qkv.oneshot_q8_reads_bytes == acc_qkv.input_bytes_q8,
        "QKV oneshot Q8 reads == 1x input_bytes_q8");
  check(acc_qkv.saved_dequant_ops == total_elems * 2ULL,
        "QKV saved dequant ops == 2x total_elems");
  check(acc_qkv.scratch_bytes == 0ULL && acc_qkv.dynamic_alloc_bytes == 0ULL,
        "QKV accounting SCR=0 B & dynamic_alloc=0 B");

  const auto& acc_gu = res_q81.accounting;
  check(acc_gu.reuse_factor == 2U, "gate/up accounting reuse_factor == 2");
  check(acc_gu.baseline_q8_reads_bytes == acc_gu.input_bytes_q8 * 2ULL,
        "gate/up baseline Q8 reads == 2x input_bytes_q8");
  check(acc_gu.oneshot_q8_reads_bytes == acc_gu.input_bytes_q8,
        "gate/up oneshot Q8 reads == 1x input_bytes_q8");
  check(acc_gu.saved_dequant_ops == total_elems,
        "gate/up saved dequant ops == 1x total_elems");
  check(acc_gu.scratch_bytes == 0ULL && acc_gu.dynamic_alloc_bytes == 0ULL,
        "gate/up accounting SCR=0 B & dynamic_alloc=0 B");
}

int main() {
  test_invariants_and_header_audit();
  test_byte_pair_02_13_exact();
  test_env_kill_switch_and_guards();
  test_q8_expansion_accuracy_and_sharing();

  std::printf("[SUMMARY] passed=%d failed=%d\n", g_passed, g_failed);
  return (g_failed == 0) ? 0 : 1;
}

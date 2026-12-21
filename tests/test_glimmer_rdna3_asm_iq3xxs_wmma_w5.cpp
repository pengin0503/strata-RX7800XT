// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: tests/test_glimmer_rdna3_asm_iq3xxs_wmma_w5.cpp
//
// Unit tests for Track 6 (Session 11 Part 19, Wave 5):
//   glimmer_rdna3_asm_iq3xxs_wmma_w5_gfx1101.hpp

#include "glimmer_rdna3_asm_iq3xxs_wmma_w5_gfx1101.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace w5 = strata::glimmer::df2_hip::asm_iq3xxs_w5;

// Static invariants: 0 B LDS, SCR = 0 B, zero sign LUT, zero signed-only dot4.
static_assert(w5::kLdsBytes == 0ULL, "LDS must be 0 B");
static_assert(w5::kScratchBytes == 0ULL, "SCR must be 0 B");
static_assert(w5::kSignLutLdsBytes == 0ULL, "s_sign_mask[16] LDS LUT is prohibited");
static_assert(w5::kUsesSignedOnlyDot4 == 0U, "Signed-only dot4 opcode is prohibited");
static_assert(w5::kUsesHipMemsetAsync == 0U, "Zero hipMemsetAsync required");
static_assert(w5::kSplitK == 2, "Split-K must be 2");
static_assert(w5::kWaveSize == 32U, "gfx1101 Wave32");
static_assert(w5::kWmmaM == 16 && w5::kWmmaN == 16 && w5::kWmmaK == 16, "WMMA 16x16x16");
static_assert(w5::splitk2_part_bytes(16, 6656) == 16ULL * 6656ULL * 4ULL, "part buffer size");

static void test_env_default_on_and_kill_switch() {
  // Pure parser checks.
  assert(w5::asm_iq3xxs_w5_parse_env(nullptr) == true);
  assert(w5::asm_iq3xxs_w5_parse_env("") == true);
  assert(w5::asm_iq3xxs_w5_parse_env("1") == true);
  assert(w5::asm_iq3xxs_w5_parse_env("true") == true);
  assert(w5::asm_iq3xxs_w5_parse_env("on") == true);

  assert(w5::asm_iq3xxs_w5_parse_env("0") == false);
  assert(w5::asm_iq3xxs_w5_parse_env("false") == false);
  assert(w5::asm_iq3xxs_w5_parse_env("FALSE") == false);
  assert(w5::asm_iq3xxs_w5_parse_env("no") == false);
  assert(w5::asm_iq3xxs_w5_parse_env("NO") == false);
  assert(w5::asm_iq3xxs_w5_parse_env("off") == false);
  assert(w5::asm_iq3xxs_w5_parse_env("OFF") == false);

  // Live getenv checks.
  unsetenv("STRATA_GLIMMER_ASM_IQ3XXS_W5");
  assert(w5::asm_iq3xxs_w5_enabled() == true);

  setenv("STRATA_GLIMMER_ASM_IQ3XXS_W5", "0", 1);
  assert(w5::asm_iq3xxs_w5_enabled() == false);

  setenv("STRATA_GLIMMER_ASM_IQ3XXS_W5", "1", 1);
  assert(w5::asm_iq3xxs_w5_enabled() == true);

  unsetenv("STRATA_GLIMMER_ASM_IQ3XXS_W5");
  std::printf("[PASS] test_env_default_on_and_kill_switch\n");
}

static void test_zero_lut_sign_decode_all_128_codes() {
  for (uint32_t g = 0U; g < 4U; ++g) {
    for (uint32_t s7 = 0U; s7 < 128U; ++s7) {
      // Place s7 at bit offset 7*g with arbitrary noise in other lanes.
      uint32_t noise = 0xFFFFFFFFU ^ (0x7FU << (g * 7U));
      uint32_t aux32 = noise | (s7 << (g * 7U));

      uint32_t sg8 = w5::rdna3_iq3xxs_sign8_zero_lut(aux32, g);
      uint32_t pop7 = static_cast<uint32_t>(std::popcount(s7));
      uint32_t expected_bit7 = pop7 & 1U;
      uint32_t expected_sg8 = s7 | (expected_bit7 << 7U);

      assert(sg8 == expected_sg8);
      // Total parity of 8-bit sign byte must always be even.
      assert((std::popcount(sg8) & 1) == 0);
    }
  }
  std::printf("[PASS] test_zero_lut_sign_decode_all_128_codes (512 cases)\n");
}

static void test_v_bfe_u32_and_v_perm_b32() {
  // v_bfe_u32 edge cases.
  const uint32_t src = 0xDEADBEEFU;
  assert(w5::rdna3_v_bfe_u32(src, 0U, 0U) == 0U);
  assert(w5::rdna3_v_bfe_u32(src, 0U, 8U) == 0xEFU);
  assert(w5::rdna3_v_bfe_u32(src, 8U, 8U) == 0xBEU);
  assert(w5::rdna3_v_bfe_u32(src, 16U, 16U) == 0xDEADU);
  assert(w5::rdna3_v_bfe_u32(src, 4U, 12U) == 0xBEEU);
  assert(w5::rdna3_v_bfe_u32(src, 0U, 32U) == src);

  // v_perm_b32: 4-byte pack from hi/lo + zero-fill (0x08..0x0B) + 0xFF-fill (0x0C..0x0F).
  const uint32_t lo = 0x33221100U;
  const uint32_t hi = 0x77665544U;
  assert(w5::rdna3_v_perm_b32(hi, lo, 0x03020100U) == 0x33221100U);
  assert(w5::rdna3_v_perm_b32(hi, lo, 0x07060504U) == 0x77665544U);
  assert(w5::rdna3_v_perm_b32(hi, lo, 0x05010400U) == 0x55114400U);
  assert(w5::rdna3_v_perm_b32(hi, lo, 0x0C080700U) == 0xFF007700U);

  // Sign nibble to byte mask (0..15).
  for (uint32_t nib = 0U; nib < 16U; ++nib) {
    uint32_t mask = w5::rdna3_iq3xxs_sign_nibble_to_byte_mask(nib);
    for (uint32_t b = 0U; b < 4U; ++b) {
      uint32_t expected = ((nib >> b) & 1U) ? 0xFFU : 0x00U;
      assert(((mask >> (b * 8U)) & 0xFFU) == expected);
    }
  }

  // 3-bit IQ3_XXS grid unpack {1,3,5,7,9,11,13,15}.
  for (uint32_t q0 = 0U; q0 < 8U; ++q0) {
    for (uint32_t q1 = 0U; q1 < 8U; ++q1) {
      uint32_t q2 = (q0 + q1) & 7U;
      uint32_t q3 = (q0 ^ q1) & 7U;
      uint32_t q12 = q0 | (q1 << 3U) | (q2 << 6U) | (q3 << 9U);
      uint32_t packed = w5::rdna3_iq3xxs_unpack_3bit_grid4_u8(q12);
      assert((packed & 0xFFU) == (2U * q0 + 1U));
      assert(((packed >> 8U) & 0xFFU) == (2U * q1 + 1U));
      assert(((packed >> 16U) & 0xFFU) == (2U * q2 + 1U));
      assert(((packed >> 24U) & 0xFFU) == (2U * q3 + 1U));
    }
  }

  // Sign flip onto signed int8x4 (range [-127, 127], exact negation).
  const uint32_t q8 = static_cast<uint32_t>(static_cast<uint8_t>(int8_t{-42})) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(int8_t{19})) << 8U) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(int8_t{0})) << 16U) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(int8_t{127})) << 24U);
  for (uint32_t nib = 0U; nib < 16U; ++nib) {
    uint32_t out = w5::rdna3_iq3xxs_sign_flip_i8x4_vgpr(q8, nib);
    const int8_t in_vals[4] = {-42, 19, 0, 127};
    for (int i = 0; i < 4; ++i) {
      int8_t got = static_cast<int8_t>((out >> (i * 8)) & 0xFFU);
      int8_t exp = ((nib >> i) & 1U) ? static_cast<int8_t>(-in_vals[i]) : in_vals[i];
      assert(got == exp);
    }
  }

  std::printf("[PASS] test_v_bfe_u32_and_v_perm_b32\n");
}

static void test_v_dot4_and_wmma_16x16x16_iu8() {
  std::mt19937 rng(0xC0FFEE42U);
  std::uniform_int_distribution<int> u8_dist(0, 255);
  std::uniform_int_distribution<int> i8_dist(-127, 127);

  // Direct v_dot4_i32_iu8 check.
  for (int trial = 0; trial < 256; ++trial) {
    uint32_t a = 0U;
    uint32_t b = 0U;
    int32_t acc = (trial - 128) * 17;
    int64_t ref = acc;
    for (int i = 0; i < 4; ++i) {
      uint8_t au = static_cast<uint8_t>(u8_dist(rng));
      int8_t bs = static_cast<int8_t>(i8_dist(rng));
      a |= (static_cast<uint32_t>(au) << (i * 8));
      b |= (static_cast<uint32_t>(static_cast<uint8_t>(bs)) << (i * 8));
      ref += static_cast<int64_t>(au) * static_cast<int64_t>(bs);
    }
    int32_t got = w5::rdna3_v_dot4_i32_iu8(acc, a, b);
    assert(static_cast<int64_t>(got) == ref);
  }

  // WMMA 16x16x16 IU8 tile check.
  std::array<uint8_t, 256> A{};
  std::array<int8_t, 256> B{};
  std::array<int32_t, 256> C_got{};
  std::array<double, 256> C_fp64{};

  for (std::size_t i = 0; i < 256; ++i) {
    A[i] = static_cast<uint8_t>((u8_dist(rng) & 0x0F) | 1);  // odd unsigned grid values
    B[i] = static_cast<int8_t>(i8_dist(rng));
    C_got[i] = static_cast<int32_t>((i % 7) - 3);
    C_fp64[i] = static_cast<double>(C_got[i]);
  }

  w5::wmma_i32_16x16x16_iu8_host_ref(A.data(), B.data(), C_got.data());

  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      double acc = C_fp64[m * 16 + n];
      for (int k = 0; k < 16; ++k) {
        acc += static_cast<double>(A[m * 16 + k]) * static_cast<double>(B[k * 16 + n]);
      }
      assert(std::fabs(static_cast<double>(C_got[m * 16 + n]) - acc) == 0.0);
    }
  }
  std::printf("[PASS] test_v_dot4_and_wmma_16x16x16_iu8\n");
}

static void test_m16_iq3xxs_q81_splitk2_vopd_parity_fp64() {
  constexpr int M = 16;
  constexpr int N = 32;
  constexpr int nb = 4;  // K = 4 * 256 = 1024

  std::mt19937 rng(0x511B1906U);
  std::uniform_int_distribution<int> q12_dist(0, 4095);
  std::uniform_int_distribution<int> i8_dist(-127, 127);
  std::uniform_int_distribution<uint32_t> u32_dist(0U, 0xFFFFFFFFU);
  std::uniform_real_distribution<float> scale_dist(0.01f, 0.25f);

  std::vector<w5::Iq3xxsSubBlock> w_blocks(static_cast<std::size_t>(N) * nb);
  for (auto& wb : w_blocks) {
    wb.d_weight = scale_dist(rng);
    for (auto& q12 : wb.q12_groups) {
      q12 = static_cast<uint16_t>(q12_dist(rng));
    }
    for (auto& a : wb.aux32) {
      a = u32_dist(rng);
    }
  }

  std::vector<w5::Q8_1Block32> x_blocks(static_cast<std::size_t>(M) * (nb * 8));
  for (auto& xb : x_blocks) {
    xb.d_act = scale_dist(rng);
    for (auto& q : xb.qs) {
      q = static_cast<int8_t>(i8_dist(rng));
    }
  }

  // Poison Split-K=2 buffers with NaN to prove zero hipMemsetAsync dependency.
  const std::size_t elems = static_cast<std::size_t>(M) * N;
  std::vector<float> d_part0(elems, std::numeric_limits<float>::quiet_NaN());
  std::vector<float> d_part1(elems, std::numeric_limits<float>::quiet_NaN());
  std::vector<float> out_w5(elems, 0.0f);

  w5::iq3xxs_q81_wmma_splitk2_m16_ref(
      w_blocks.data(), x_blocks.data(), d_part0.data(), d_part1.data(), M, N, nb);
  w5::splitk2_reduce_direct_f32(d_part0.data(), d_part1.data(), out_w5.data(), M, N);

  // Confirm no NaNs remain in either Split-K=2 partition.
  for (std::size_t i = 0; i < elems; ++i) {
    assert(std::isfinite(d_part0[i]));
    assert(std::isfinite(d_part1[i]));
    assert(std::isfinite(out_w5[i]));
  }

  // Independent FP64 reference.
  double max_abs_err = 0.0;
  double max_rel_err = 0.0;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double ref = 0.0;
      for (int kb = 0; kb < nb; ++kb) {
        const auto& wb = w_blocks[static_cast<std::size_t>(n) * nb + kb];
        for (int q8i = 0; q8i < 8; ++q8i) {
          const auto& xb = x_blocks[static_cast<std::size_t>(m) * (nb * 8) + kb * 8 + q8i];
          const uint32_t aux = wb.aux32[q8i];
          double blk_sum = 0.0;
          for (int g = 0; g < 4; ++g) {
            const uint32_t s7 = (aux >> (g * 7)) & 0x7FU;
            const uint32_t sg8 = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1U) << 7U);
            for (int half = 0; half < 2; ++half) {
              const uint16_t q12 = wb.q12_groups[q8i * 8 + g * 2 + half];
              for (int j = 0; j < 4; ++j) {
                const uint32_t mag = 2U * ((q12 >> (j * 3)) & 7U) + 1U;
                const bool neg = ((sg8 >> (half * 4 + j)) & 1U) != 0U;
                const double w_val = neg ? -static_cast<double>(mag) : static_cast<double>(mag);
                const double x_val = static_cast<double>(xb.qs[g * 8 + half * 4 + j]);
                blk_sum += w_val * x_val;
              }
            }
          }
          ref += blk_sum * static_cast<double>(wb.d_weight) * static_cast<double>(xb.d_act);
        }
      }
      const double got = static_cast<double>(out_w5[static_cast<std::size_t>(m) * N + n]);
      const double abs_err = std::fabs(got - ref);
      const double rel_err = abs_err / std::fmax(1.0, std::fabs(ref));
      if (abs_err > max_abs_err) max_abs_err = abs_err;
      if (rel_err > max_rel_err) max_rel_err = rel_err;
      assert(rel_err < 1e-4);
    }
  }

  std::printf("[PASS] test_m16_iq3xxs_q81_splitk2_vopd_parity_fp64 (max_abs=%.3e, max_rel=%.3e)\n",
              max_abs_err, max_rel_err);
}

static void test_eligibility_and_splitk2_ranges() {
  assert(w5::verify_w5_eligible(16, 6656, 16384, false) == true);
  assert(w5::verify_w5_eligible(16, 6656, 16384, true) == false);
  assert(w5::verify_w5_eligible(17, 6656, 16384, false) == false);
  assert(w5::verify_w5_eligible(16, 6656, 16383, false) == false);

  int b0 = 0, e0 = 0, b1 = 0, e1 = 0;
  w5::splitk2_block_range(64, 0, b0, e0);
  w5::splitk2_block_range(64, 1, b1, e1);
  assert(b0 == 0 && e0 == 32);
  assert(b1 == 32 && e1 == 64);

  w5::splitk2_block_range(65, 0, b0, e0);
  w5::splitk2_block_range(65, 1, b1, e1);
  assert(b0 == 0 && e0 == 32);
  assert(b1 == 32 && e1 == 65);

  std::printf("[PASS] test_eligibility_and_splitk2_ranges\n");
}

int main() {
  test_env_default_on_and_kill_switch();
  test_zero_lut_sign_decode_all_128_codes();
  test_v_bfe_u32_and_v_perm_b32();
  test_v_dot4_and_wmma_16x16x16_iu8();
  test_m16_iq3xxs_q81_splitk2_vopd_parity_fp64();
  test_eligibility_and_splitk2_ranges();
  std::printf("[ALL PASS] Track 6 Wave 5 IQ3_XXS WMMA+VOPD tests\n");
  return 0;
}

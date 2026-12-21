// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: tests/test_glimmer_rdna3_asm_verify_qkv_w6.cpp
//
// Unit tests for Track 7 (Session 11 Part 20, Wave 6):
//   glimmer_rdna3_asm_verify_qkv_w6_gfx1101.hpp

#include "glimmer_rdna3_asm_verify_qkv_w6_gfx1101.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace w6 = strata::glimmer::df2_hip::asm_verify_qkv_w6;

// Static zero-trap invariants: 0 B LDS, SCR = 0 B, 0 B intermediate HBM.
static_assert(w6::kLdsBytes == 0ULL, "LDS must be 0 B");
static_assert(w6::kScratchBytes == 0ULL, "SCR must be 0 B");
static_assert(w6::kIntermediateHbmBytes == 0ULL, "Intermediate HBM must be 0 B");
static_assert(w6::kUsesSignedOnlyDot4 == 0U, "Signed-only dot4 opcode is prohibited");
static_assert(w6::kUsesHipMallocInCapture == 0U, "Zero hipMalloc in capture required");
static_assert(w6::kWaveSize == 32U, "gfx1101 Wave32");
static_assert(w6::kWmmaM == 16 && w6::kWmmaN == 16 && w6::kWmmaK == 16,
              "WMMA F16 tile must be 16x16x16");

static void test_env_default_on_and_kill_switch() {
  assert(w6::asm_verify_qkv_w6_parse_env(nullptr) == true);
  assert(w6::asm_verify_qkv_w6_parse_env("") == true);
  assert(w6::asm_verify_qkv_w6_parse_env("1") == true);
  assert(w6::asm_verify_qkv_w6_parse_env("true") == true);
  assert(w6::asm_verify_qkv_w6_parse_env("on") == true);

  assert(w6::asm_verify_qkv_w6_parse_env("0") == false);
  assert(w6::asm_verify_qkv_w6_parse_env("false") == false);
  assert(w6::asm_verify_qkv_w6_parse_env("FALSE") == false);
  assert(w6::asm_verify_qkv_w6_parse_env("no") == false);
  assert(w6::asm_verify_qkv_w6_parse_env("NO") == false);
  assert(w6::asm_verify_qkv_w6_parse_env("off") == false);
  assert(w6::asm_verify_qkv_w6_parse_env("OFF") == false);

  unsetenv("STRATA_GLIMMER_ASM_VERIFY_QKV_W6");
  assert(w6::asm_verify_qkv_w6_enabled() == true);

  setenv("STRATA_GLIMMER_ASM_VERIFY_QKV_W6", "0", 1);
  assert(w6::asm_verify_qkv_w6_enabled() == false);

  setenv("STRATA_GLIMMER_ASM_VERIFY_QKV_W6", "1", 1);
  assert(w6::asm_verify_qkv_w6_enabled() == true);

  unsetenv("STRATA_GLIMMER_ASM_VERIFY_QKV_W6");
  std::printf("[PASS] test_env_default_on_and_kill_switch\n");
}

static void test_eligibility_and_hbm_savings() {
  assert(w6::verify_qkv_w6_eligible(16, 4096, 4096, 1024, 1024, 128) == true);
  assert(w6::verify_qkv_w6_eligible(1, 256, 256, 128, 128, 64) == true);
  assert(w6::verify_qkv_w6_eligible(0, 4096, 4096, 1024, 1024, 128) == false);
  assert(w6::verify_qkv_w6_eligible(17, 4096, 4096, 1024, 1024, 128) == false);
  assert(w6::verify_qkv_w6_eligible(16, 4095, 4096, 1024, 1024, 128) == false);
  assert(w6::verify_qkv_w6_eligible(16, 4096, 4096, 1024, 1024, 127) == false);

  // Muse Glimmer 1.5-30B M=16 verify FP16 HBM activation traffic accounting.
  const auto stats_fp16 = w6::compute_verify_qkv_hbm_savings(
      16, w6::kDefaultHidden,
      w6::kDefaultNumHeadsQ * w6::kDefaultHeadDim,
      w6::kDefaultNumHeadsKv * w6::kDefaultHeadDim,
      w6::kDefaultNumHeadsKv * w6::kDefaultHeadDim,
      2ULL);
  assert(stats_fp16.intermediate_hbm_bytes == 0ULL);
  assert(stats_fp16.unfused_hbm_bytes > stats_fp16.fused_hbm_bytes);
  assert(stats_fp16.saved_bytes == stats_fp16.unfused_hbm_bytes - stats_fp16.fused_hbm_bytes);
  // Expect > 65% activation HBM reduction (4-pass -> 1-pass).
  assert(stats_fp16.saved_ratio > 0.65);
  assert(stats_fp16.reduction_factor > 3.0);

  std::printf("[PASS] test_eligibility_and_hbm_savings (unfused=%zu B, fused=%zu B, "
              "saved=%.1f%%, intermediate=%zu B, factor=%.2fx)\n",
              stats_fp16.unfused_hbm_bytes,
              stats_fp16.fused_hbm_bytes,
              stats_fp16.saved_ratio * 100.0,
              stats_fp16.intermediate_hbm_bytes,
              stats_fp16.reduction_factor);
}

static void test_wave32_dpp_sum_and_rsq_nr1() {
  std::mt19937 rng(0x7001BEEFU);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

  std::array<float, 32> vals{};
  double ref_sum = 0.0;
  for (std::size_t i = 0; i < 32; ++i) {
    vals[i] = dist(rng);
    ref_sum += static_cast<double>(vals[i]);
  }
  const auto got = w6::simulate_wave32_dpp_sum_f32(vals);
  for (std::size_t i = 0; i < 32; ++i) {
    assert(std::fabs(static_cast<double>(got[i]) - ref_sum) < 1e-5);
  }

  // Test v_rsq_f32 NR1 accuracy across 6 orders of magnitude.
  const std::array<float, 6> xs = {1.0e-5f, 1.0e-2f, 0.25f, 1.0f, 17.5f, 1.0e4f};
  for (float x : xs) {
    const float y = w6::rdna3_v_rsq_f32_nr1(x);
    const double y_ref = 1.0 / std::sqrt(static_cast<double>(x));
    const double rel_err = std::fabs(static_cast<double>(y) - y_ref) / y_ref;
    assert(rel_err < 1e-6);
  }
  std::printf("[PASS] test_wave32_dpp_sum_and_rsq_nr1\n");
}

static void test_pk_fma_f16_and_wmma_f16_tile() {
  // v_pk_fma_f16 check.
  const uint32_t a_pk = w6::pack_fp16x2_bits(1.5f, -2.0f);
  const uint32_t b_pk = w6::pack_fp16x2_bits(3.0f, 0.5f);
  const uint32_t c_pk = w6::pack_fp16x2_bits(-0.5f, 4.0f);
  const uint32_t d_pk = w6::rdna3_v_pk_fma_f16(a_pk, b_pk, c_pk);
  const float d0 = w6::fp16_bits_to_float(static_cast<uint16_t>(d_pk & 0xFFFFU));
  const float d1 = w6::fp16_bits_to_float(static_cast<uint16_t>(d_pk >> 16U));
  assert(std::fabs(d0 - 4.0f) < 1e-3f);
  assert(std::fabs(d1 - 3.0f) < 1e-3f);

  // WMMA 16x16x16 F16->F32 tile check vs FP64.
  std::mt19937 rng(0xABCD1234U);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::array<float, 256> A{};
  std::array<float, 256> B{};
  std::array<float, 256> C{};
  std::array<double, 256> C_ref{};
  for (std::size_t i = 0; i < 256; ++i) {
    A[i] = w6::fp16_bits_to_float(w6::float_to_fp16_bits(dist(rng)));
    B[i] = w6::fp16_bits_to_float(w6::float_to_fp16_bits(dist(rng)));
    C[i] = dist(rng);
    C_ref[i] = static_cast<double>(C[i]);
  }
  w6::wmma_f32_16x16x16_f16_host_ref(A.data(), B.data(), C.data());
  double max_err = 0.0;
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      double acc = C_ref[m * 16 + n];
      for (int k = 0; k < 16; ++k) {
        acc += static_cast<double>(A[m * 16 + k]) * static_cast<double>(B[k * 16 + n]);
      }
      const double err = std::fabs(static_cast<double>(C[m * 16 + n]) - acc);
      if (err > max_err) max_err = err;
    }
  }
  assert(max_err < 1e-5);
  std::printf("[PASS] test_pk_fma_f16_and_wmma_f16_tile (max_err=%.2e)\n", max_err);
}

static void test_m16_fused_verify_qkv_parity_vs_4pass_fp64() {
  constexpr int M = 16;
  constexpr int hidden = 64;
  constexpr int head_dim = 16;
  constexpr int n_heads_q = 4;
  constexpr int n_heads_k = 2;
  constexpr int n_heads_v = 2;
  constexpr int n_q = n_heads_q * head_dim;  // 64
  constexpr int n_k = n_heads_k * head_dim;  // 32
  constexpr int n_v = n_heads_v * head_dim;  // 32
  constexpr int half_dim = head_dim / 2;
  constexpr float eps = 1.0e-6f;

  assert(w6::verify_qkv_w6_eligible(M, hidden, n_q, n_k, n_v, head_dim));

  std::mt19937 rng(0x511B2007U);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
  std::uniform_real_distribution<float> w_dist(0.5f, 1.5f);

  std::vector<float> x(static_cast<std::size_t>(M) * hidden);
  std::vector<float> rms_norm_w(hidden);
  std::vector<float> w_q(static_cast<std::size_t>(n_q) * hidden);
  std::vector<float> w_k(static_cast<std::size_t>(n_k) * hidden);
  std::vector<float> w_v(static_cast<std::size_t>(n_v) * hidden);
  std::vector<float> q_norm_w(head_dim);
  std::vector<float> k_norm_w(head_dim);
  std::vector<float> cos_table(static_cast<std::size_t>(M) * half_dim);
  std::vector<float> sin_table(static_cast<std::size_t>(M) * half_dim);

  for (auto& v : x) v = dist(rng);
  for (auto& v : rms_norm_w) v = w_dist(rng);
  for (auto& v : w_q) v = dist(rng);
  for (auto& v : w_k) v = dist(rng);
  for (auto& v : w_v) v = dist(rng);
  for (auto& v : q_norm_w) v = w_dist(rng);
  for (auto& v : k_norm_w) v = w_dist(rng);
  for (int m = 0; m < M; ++m) {
    for (int p = 0; p < half_dim; ++p) {
      const double freq = std::pow(10000.0, -static_cast<double>(2 * p) / head_dim);
      const double theta = static_cast<double>(m + 1) * freq;
      cos_table[static_cast<std::size_t>(m) * half_dim + p] = static_cast<float>(std::cos(theta));
      sin_table[static_cast<std::size_t>(m) * half_dim + p] = static_cast<float>(std::sin(theta));
    }
  }

  // Run fused W6 reference (zero intermediate HBM).
  std::vector<float> q_fused(static_cast<std::size_t>(M) * n_q, 0.0f);
  std::vector<float> k_fused(static_cast<std::size_t>(M) * n_k, 0.0f);
  std::vector<float> v_fused(static_cast<std::size_t>(M) * n_v, 0.0f);
  w6::VerifyQkvTrafficStats stats{};
  w6::verify_qkv_fused_m16_ref(
      x.data(), rms_norm_w.data(), w_q.data(), w_k.data(), w_v.data(),
      q_norm_w.data(), k_norm_w.data(), cos_table.data(), sin_table.data(),
      q_fused.data(), k_fused.data(), v_fused.data(),
      M, hidden, n_q, n_k, n_v, head_dim, eps,
      /*quantize_wmma_f16=*/false, &stats);

  // Zero intermediate HBM write contract.
  assert(stats.intermediate_hbm_bytes == 0ULL);
  assert(stats.saved_bytes > 0ULL);

  // Independent 4-pass FP64 reference.
  // Pass 1: RMSNorm
  std::vector<double> x_norm(static_cast<std::size_t>(M) * hidden, 0.0);
  for (int m = 0; m < M; ++m) {
    double ss = 0.0;
    for (int k = 0; k < hidden; ++k) {
      const double xv = static_cast<double>(x[static_cast<std::size_t>(m) * hidden + k]);
      ss += xv * xv;
    }
    const double ir = 1.0 / std::sqrt(ss / static_cast<double>(hidden) + static_cast<double>(eps));
    for (int k = 0; k < hidden; ++k) {
      x_norm[static_cast<std::size_t>(m) * hidden + k] =
          static_cast<double>(x[static_cast<std::size_t>(m) * hidden + k]) * ir *
          static_cast<double>(rms_norm_w[k]);
    }
  }

  // Pass 2: QKV GEMM
  auto gemm_fp64 = [&](const std::vector<float>& w, int n_out) {
    std::vector<double> out(static_cast<std::size_t>(M) * n_out, 0.0);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < n_out; ++n) {
        double acc = 0.0;
        for (int k = 0; k < hidden; ++k) {
          acc += x_norm[static_cast<std::size_t>(m) * hidden + k] *
                 static_cast<double>(w[static_cast<std::size_t>(n) * hidden + k]);
        }
        out[static_cast<std::size_t>(m) * n_out + n] = acc;
      }
    }
    return out;
  };
  std::vector<double> q_ref = gemm_fp64(w_q, n_q);
  std::vector<double> k_ref = gemm_fp64(w_k, n_k);
  std::vector<double> v_ref = gemm_fp64(w_v, n_v);

  // Pass 3: QK-RMSNorm
  auto qknorm_fp64 = [&](std::vector<double>& buf, int n_tot, int n_heads,
                         const std::vector<float>& nw) {
    for (int m = 0; m < M; ++m) {
      for (int h = 0; h < n_heads; ++h) {
        double* ptr = buf.data() + static_cast<std::size_t>(m) * n_tot + h * head_dim;
        double ss = 0.0;
        for (int d = 0; d < head_dim; ++d) ss += ptr[d] * ptr[d];
        const double ir =
            1.0 / std::sqrt(ss / static_cast<double>(head_dim) + static_cast<double>(eps));
        for (int d = 0; d < head_dim; ++d) {
          ptr[d] = ptr[d] * ir * static_cast<double>(nw[d]);
        }
      }
    }
  };
  qknorm_fp64(q_ref, n_q, n_heads_q, q_norm_w);
  qknorm_fp64(k_ref, n_k, n_heads_k, k_norm_w);

  // Pass 4: RoPE
  auto rope_fp64 = [&](std::vector<double>& buf, int n_tot, int n_heads) {
    for (int m = 0; m < M; ++m) {
      const float* cr = cos_table.data() + static_cast<std::size_t>(m) * half_dim;
      const float* sr = sin_table.data() + static_cast<std::size_t>(m) * half_dim;
      for (int h = 0; h < n_heads; ++h) {
        double* ptr = buf.data() + static_cast<std::size_t>(m) * n_tot + h * head_dim;
        for (int p = 0; p < half_dim; ++p) {
          const double xe = ptr[2 * p];
          const double xo = ptr[2 * p + 1];
          const double c = static_cast<double>(cr[p]);
          const double s = static_cast<double>(sr[p]);
          ptr[2 * p] = xe * c - xo * s;
          ptr[2 * p + 1] = xe * s + xo * c;
        }
      }
    }
  };
  rope_fp64(q_ref, n_q, n_heads_q);
  rope_fp64(k_ref, n_k, n_heads_k);

  auto max_abs = [](const std::vector<float>& got, const std::vector<double>& ref) {
    double m = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double e = std::fabs(static_cast<double>(got[i]) - ref[i]);
      if (e > m) m = e;
    }
    return m;
  };
  const double err_q = max_abs(q_fused, q_ref);
  const double err_k = max_abs(k_fused, k_ref);
  const double err_v = max_abs(v_fused, v_ref);
  assert(err_q < 1e-4);
  assert(err_k < 1e-4);
  assert(err_v < 1e-4);

  // Also test WMMA-F16 quantized path stays close to FP64 reference.
  std::vector<float> q_f16(static_cast<std::size_t>(M) * n_q, 0.0f);
  std::vector<float> k_f16(static_cast<std::size_t>(M) * n_k, 0.0f);
  std::vector<float> v_f16(static_cast<std::size_t>(M) * n_v, 0.0f);
  w6::VerifyQkvTrafficStats stats_f16{};
  w6::verify_qkv_fused_m16_ref(
      x.data(), rms_norm_w.data(), w_q.data(), w_k.data(), w_v.data(),
      q_norm_w.data(), k_norm_w.data(), cos_table.data(), sin_table.data(),
      q_f16.data(), k_f16.data(), v_f16.data(),
      M, hidden, n_q, n_k, n_v, head_dim, eps,
      /*quantize_wmma_f16=*/true, &stats_f16);
  assert(stats_f16.intermediate_hbm_bytes == 0ULL);
  const double err_q_f16 = max_abs(q_f16, q_ref);
  const double err_k_f16 = max_abs(k_f16, k_ref);
  const double err_v_f16 = max_abs(v_f16, v_ref);
  assert(err_q_f16 < 5e-2);
  assert(err_k_f16 < 5e-2);
  assert(err_v_f16 < 5e-2);

  std::printf("[PASS] test_m16_fused_verify_qkv_parity_vs_4pass_fp64 "
              "(fp32 max_err: Q=%.2e K=%.2e V=%.2e | f16 max_err: Q=%.2e K=%.2e V=%.2e)\n",
              err_q, err_k, err_v, err_q_f16, err_k_f16, err_v_f16);
}

int main() {
  test_env_default_on_and_kill_switch();
  test_eligibility_and_hbm_savings();
  test_wave32_dpp_sum_and_rsq_nr1();
  test_pk_fma_f16_and_wmma_f16_tile();
  test_m16_fused_verify_qkv_parity_vs_4pass_fp64();
  std::printf("ALL_TESTS_PASSED (test_glimmer_rdna3_asm_verify_qkv_w6)\n");
  return 0;
}

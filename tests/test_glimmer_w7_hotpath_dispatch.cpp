// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test for Track 6 (Wave 7 / Session 11 Part 21):
//   glimmer_w7_hotpath_dispatch_gfx1101.hpp

#include "glimmer_w7_hotpath_dispatch_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace w7 = strata::glimmer::w7_hotpath;
namespace iq3w5 = strata::glimmer::df2_hip::asm_iq3xxs_w5;
namespace gq8w5 = strata::glimmer::rdna3_global_q8_w5;
namespace lmw5 = strata::glimmer::rdna3_asm_lmhead_lora_w5;
namespace df2w6 = strata::glimmer::rdna3_df2_draft_w6;
namespace qkvw6 = strata::glimmer::df2_hip::asm_verify_qkv_w6;
namespace law6 = strata::glimmer::rdna3_local_attn_w6;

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

static void clear_all_flags() {
  set_env_var(w7::kMasterEnvVar, nullptr);
  set_env_var("STRATA_GLIMMER_ASM_IQ3XXS_W5", nullptr);
  set_env_var("STRATA_GLIMMER_ASM_GLOBAL_Q8_W5", nullptr);
  set_env_var("STRATA_GLIMMER_ASM_LMHEAD_LORA_W5", nullptr);
  set_env_var("STRATA_GLIMMER_ASM_DF2_DRAFT_W6", nullptr);
  set_env_var("STRATA_GLIMMER_ASM_VERIFY_QKV_W6", nullptr);
  set_env_var("STRATA_GLIMMER_ASM_LOCAL_ATTN_W6", nullptr);
}

static void test_invariants_and_zero_lds_header_audit() {
  static_assert(w7::kScratchBytes == 0ULL);
  static_assert(w7::kLdsBytes == 0ULL);
  static_assert(w7::kSignMaskLdsLutBytes == 0ULL);
  static_assert(w7::kUsesForbiddenDot4I8 == 0U);
  static_assert(w7::kUsesStaticScratchPtr == 0U);
  static_assert(w7::kRoutedPathCount == 6);

  check(w7::kScratchBytes == 0ULL, "SCR must be 0 B");
  check(w7::kSignMaskLdsLutBytes == 0ULL, "Sign-mask LDS LUT must be 0 B");

  // Source-level audit of the new header for forbidden patterns.
  const std::string hdr_path =
      "engine/src/glimmer/hip/glimmer_w7_hotpath_dispatch_gfx1101.hpp";
  std::ifstream ifs(hdr_path);
  check(ifs.is_open(), "Able to open W7 dispatch header for invariant audit");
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
          "Device inline ASM guarded by __HIP_DEVICE_COMPILE__ && __gfx1101__");
  }
}

static void test_env_default_on_and_kill_switch() {
  clear_all_flags();
  check(w7::w7_hotpath_enabled(), "Master flag defaults ON when unset");
  for (int i = 0; i < w7::kRoutedPathCount; ++i) {
    const auto r = static_cast<w7::W7RouteId>(i);
    check(w7::route_enabled(r), "All 6 routes default ON");
  }

  set_env_var(w7::kMasterEnvVar, "0");
  check(!w7::w7_hotpath_enabled(), "Master flag disables on '0'");
  for (int i = 0; i < w7::kRoutedPathCount; ++i) {
    const auto r = static_cast<w7::W7RouteId>(i);
    check(!w7::route_enabled(r), "All 6 routes disabled when master=0");
  }

  set_env_var(w7::kMasterEnvVar, "false");
  check(!w7::w7_hotpath_enabled(), "Master flag disables on 'false'");
  set_env_var(w7::kMasterEnvVar, "no");
  check(!w7::w7_hotpath_enabled(), "Master flag disables on 'no'");
  set_env_var(w7::kMasterEnvVar, "off");
  check(!w7::w7_hotpath_enabled(), "Master flag disables on 'off'");
  set_env_var(w7::kMasterEnvVar, "1");
  check(w7::w7_hotpath_enabled(), "Master flag enables on '1'");

  // Sub-flag disables only its own route.
  set_env_var("STRATA_GLIMMER_ASM_DF2_DRAFT_W6", "0");
  check(!w7::route_enabled(w7::W7RouteId::kDraftDf2Q4kSwigluW6),
        "DF2 sub-flag=0 disables draft route");
  check(w7::route_enabled(w7::W7RouteId::kVerifyIq3xxsWmmaW5),
        "Other routes stay enabled when DF2 sub-flag=0");
  clear_all_flags();
}

static void test_route1_iq3xxs_wmma_w5(double& out_max_err) {
  clear_all_flags();
  constexpr int M = 2;
  constexpr int N = 4;
  constexpr int nb = 64;  // K = 64 * 256 = 16384 (meets kMinVerifyK)

  std::vector<iq3w5::Iq3xxsSubBlock> w(static_cast<std::size_t>(N) * nb);
  std::vector<iq3w5::Q8_1Block32> x(static_cast<std::size_t>(M) * nb * 8);
  for (int n = 0; n < N; ++n) {
    for (int kb = 0; kb < nb; ++kb) {
      auto& wb = w[static_cast<std::size_t>(n) * nb + kb];
      wb.d_weight = 0.01f * static_cast<float>((n + 1) + (kb % 3));
      for (int g = 0; g < 64; ++g) {
        wb.q12_groups[g] = static_cast<uint16_t>(((n * 7 + kb * 3 + g) * 5) & 0x0FFFU);
      }
      for (int q = 0; q < 8; ++q) {
        wb.aux32[q] = static_cast<uint32_t>(0x13579BDFU ^ (n * 0x10101U) ^ (kb * 31U) ^ q);
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    for (int q = 0; q < nb * 8; ++q) {
      auto& xb = x[static_cast<std::size_t>(m) * (nb * 8) + q];
      xb.d_act = 0.02f * static_cast<float>(m + 1);
      for (int i = 0; i < 32; ++i) {
        xb.qs[i] = static_cast<int8_t>(((m * 11 + q * 5 + i * 3) % 15) - 7);
      }
    }
  }

  std::vector<float> p0(M * N, -999.0f), p1(M * N, -999.0f), out(M * N, 0.0f);
  const auto res = w7::dispatch_verify_iq3xxs_w5_host(
      w.data(), x.data(), p0.data(), p1.data(), out.data(), M, N, nb, false);
  check(res.dispatched, "Route 1 IQ3_XXS W5 dispatched");

  // Naive independent scalar reference (verifies zero-LDS sign parity).
  double max_err = 0.0;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double ref = 0.0;
      for (int kb = 0; kb < nb; ++kb) {
        const auto& wb = w[static_cast<std::size_t>(n) * nb + kb];
        for (int q8i = 0; q8i < 8; ++q8i) {
          const auto& xb = x[static_cast<std::size_t>(m) * (nb * 8) + kb * 8 + q8i];
          const uint32_t aux = wb.aux32[q8i];
          int32_t dot = 0;
          for (int g = 0; g < 4; ++g) {
            const uint32_t s7 = (aux >> (g * 7)) & 0x7FU;
            const uint32_t sg8 = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1U) << 7U);
            for (int half = 0; half < 2; ++half) {
              const uint16_t q12 = wb.q12_groups[q8i * 8 + g * 2 + half];
              const uint32_t s4 = (sg8 >> (half * 4)) & 0xFU;
              for (int i = 0; i < 4; ++i) {
                const int32_t mag = static_cast<int32_t>(2U * ((q12 >> (i * 3)) & 7U) + 1U);
                const int32_t sgn = ((s4 >> i) & 1U) ? -1 : 1;
                const int32_t xv = static_cast<int32_t>(xb.qs[g * 8 + half * 4 + i]);
                dot += (sgn * mag) * xv;
              }
            }
          }
          ref += static_cast<double>(dot) * static_cast<double>(wb.d_weight * xb.d_act);
        }
      }
      const double err = std::fabs(static_cast<double>(out[m * N + n]) - ref);
      if (err > max_err) max_err = err;
    }
  }
  out_max_err = max_err;
  check(max_err < 1e-2, "Route 1 IQ3_XXS W5 parity vs scalar ref (< 1e-2)");

  // Kill-switch check
  set_env_var(w7::kMasterEnvVar, "0");
  const auto off_res = w7::dispatch_verify_iq3xxs_w5_host(
      w.data(), x.data(), p0.data(), p1.data(), out.data(), M, N, nb, false);
  check(!off_res.dispatched, "Route 1 respects kill-switch");
  clear_all_flags();
}

static void test_route2_verify_qkv_rope_w6(double& out_ratio) {
  clear_all_flags();
  constexpr int M = 2, H = 32, Nq = 16, Nk = 8, Nv = 8, D = 8;
  constexpr float eps = 1e-6f;
  std::vector<float> x(M * H), rms_w(H, 1.0f);
  std::vector<float> wq(Nq * H), wk(Nk * H), wv(Nv * H);
  std::vector<float> qn(D, 1.0f), kn(D, 1.0f);
  std::vector<float> ct(M * (D / 2)), st(M * (D / 2));
  std::vector<float> q_out(M * Nq), k_out(M * Nk), v_out(M * Nv);

  for (int i = 0; i < M * H; ++i) x[i] = 0.05f * static_cast<float>((i % 13) - 6);
  for (int i = 0; i < Nq * H; ++i) wq[i] = 0.02f * static_cast<float>((i % 7) - 3);
  for (int i = 0; i < Nk * H; ++i) wk[i] = 0.03f * static_cast<float>((i % 5) - 2);
  for (int i = 0; i < Nv * H; ++i) wv[i] = 0.04f * static_cast<float>((i % 9) - 4);
  for (int m = 0; m < M; ++m) {
    for (int p = 0; p < D / 2; ++p) {
      const float ang = 0.1f * static_cast<float>(m + 1) * static_cast<float>(p + 1);
      ct[m * (D / 2) + p] = std::cos(ang);
      st[m * (D / 2) + p] = std::sin(ang);
    }
  }

  qkvw6::VerifyQkvTrafficStats stats{};
  const auto res = w7::dispatch_verify_qkv_rope_w6_host(
      x.data(), rms_w.data(), wq.data(), wk.data(), wv.data(),
      qn.data(), kn.data(), ct.data(), st.data(),
      q_out.data(), k_out.data(), v_out.data(),
      M, H, Nq, Nk, Nv, D, eps, false, &stats);
  check(res.dispatched, "Route 2 Verify QKV+RoPE W6 dispatched");
  check(stats.intermediate_hbm_bytes == 0ULL, "Route 2 writes 0 B intermediate HBM");
  check(stats.saved_bytes > 0ULL && stats.reduction_factor > 1.5,
        "Route 2 achieves significant HBM traffic reduction");
  out_ratio = stats.reduction_factor;

  set_env_var(w7::kMasterEnvVar, "0");
  const auto off_res = w7::dispatch_verify_qkv_rope_w6_host(
      x.data(), rms_w.data(), wq.data(), wk.data(), wv.data(),
      qn.data(), kn.data(), ct.data(), st.data(),
      q_out.data(), k_out.data(), v_out.data(),
      M, H, Nq, Nk, Nv, D, eps, false, &stats);
  check(!off_res.dispatched, "Route 2 respects kill-switch");
  clear_all_flags();
}

static void test_route3_global_q8_w5(double& out_max_err) {
  clear_all_flags();
  constexpr int S = 16;
  constexpr int D = 128;
  std::vector<float> pm(S), pl(S), po(S * D), out_o(D, 0.0f);
  float out_lse = 0.0f;
  for (int s = 0; s < S; ++s) {
    pm[s] = -2.0f + 0.35f * static_cast<float>(s);
    pl[s] = 1.0f + 0.25f * static_cast<float>(s % 5);
    for (int d = 0; d < D; ++d) {
      po[s * D + d] = std::sin(0.07f * static_cast<float>(s * 17 + d));
    }
  }
  const auto res = w7::dispatch_verify_global_q8_w5_host(
      pm.data(), pl.data(), po.data(), out_o.data(), &out_lse, S, D);
  check(res.dispatched, "Route 3 Global Q8 W5 dispatched");

  // FP64 LSE reference
  double gmax = -1e300;
  for (int s = 0; s < S; ++s) if (pm[s] > gmax) gmax = pm[s];
  double gl = 0.0;
  std::vector<double> ref_o(D, 0.0);
  for (int s = 0; s < S; ++s) {
    const double w = std::exp(static_cast<double>(pm[s]) - gmax);
    gl += static_cast<double>(pl[s]) * w;
    for (int d = 0; d < D; ++d) ref_o[d] += static_cast<double>(po[s * D + d]) * w;
  }
  double max_err = std::fabs(static_cast<double>(out_lse) - (gmax + std::log(gl)));
  for (int d = 0; d < D; ++d) {
    const double err = std::fabs(static_cast<double>(out_o[d]) - (ref_o[d] / gl));
    if (err > max_err) max_err = err;
  }
  out_max_err = max_err;
  check(max_err < 1e-5, "Route 3 Global Q8 SK=16 LSE merge parity (< 1e-5)");

  set_env_var(w7::kMasterEnvVar, "0");
  const auto off_res = w7::dispatch_verify_global_q8_w5_host(
      pm.data(), pl.data(), po.data(), out_o.data(), &out_lse, S, D);
  check(!off_res.dispatched, "Route 3 respects kill-switch");
  clear_all_flags();
}

static void test_route4_local_attn_w6() {
  clear_all_flags();
  constexpr int M = 4, QH = 4, KVH = 2, D = 16, W = 1024;
  std::vector<float> q(M * QH * D), nk(M * KVH * D), nv(M * KVH * D), out(M * QH * D, 0.0f);
  std::vector<int8_t> kr(KVH * W * D, 0), vr(KVH * W * D, 0);
  std::vector<float> ks(KVH * W, 0.0f), vs(KVH * W, 0.0f);
  for (int i = 0; i < M * QH * D; ++i) q[i] = 0.1f * std::cos(0.3f * i);
  for (int i = 0; i < M * KVH * D; ++i) {
    nk[i] = 0.2f * std::sin(0.2f * i);
    nv[i] = 0.3f * std::cos(0.15f * i);
  }
  // Start near ring wrap boundary W - 2 to verify bitmask wrap.
  const int base_pos = W - 2;
  const auto res = w7::dispatch_verify_local_attn_w6_host(
      q.data(), nk.data(), nv.data(),
      kr.data(), ks.data(), vr.data(), vs.data(),
      out.data(), base_pos, M, QH, KVH, D, W, 1.0f / std::sqrt(static_cast<float>(D)));
  check(res.dispatched, "Route 4 Local Attn W6 dispatched");
  bool all_finite = true;
  for (float v : out) if (!std::isfinite(v)) all_finite = false;
  check(all_finite, "Route 4 Local Attn outputs finite across ring wrap");
  check(ks[0] > 0.0f && vs[0] > 0.0f, "Route 4 wrapped slot 0 populated");

  set_env_var(w7::kMasterEnvVar, "0");
  const auto off_res = w7::dispatch_verify_local_attn_w6_host(
      q.data(), nk.data(), nv.data(),
      kr.data(), ks.data(), vr.data(), vs.data(),
      out.data(), base_pos, M, QH, KVH, D, W, 0.25f);
  check(!off_res.dispatched, "Route 4 respects kill-switch");
  clear_all_flags();
}

static void test_route5_draft_df2_w6(double& out_max_err) {
  clear_all_flags();
  constexpr int N = 8;
  std::array<float, N> x0{}, x1{}, c{}, s{}, o0{}, o1{}, g{}, u{}, sw{};
  std::array<uint32_t, N> qn{}, alo{}, ahi{};
  std::array<int32_t, N> dot{};
  for (int i = 0; i < N; ++i) {
    x0[i] = 0.5f * static_cast<float>(i + 1);
    x1[i] = -0.3f * static_cast<float>(i + 2);
    const float ang = 0.2f * static_cast<float>(i);
    c[i] = std::cos(ang);
    s[i] = std::sin(ang);
    g[i] = -2.0f + 0.6f * static_cast<float>(i);
    u[i] = 0.7f * static_cast<float>((i % 3) + 1);
    qn[i] = df2w6::pack_8xu4(1, 2, 3, 4, 5, 6, 7, 8);
    alo[i] = df2w6::pack_4xi8(-2, 3, -1, 4);
    ahi[i] = df2w6::pack_4xi8(1, -2, 3, -4);
  }
  const auto res = w7::dispatch_draft_df2_w6_host(
      x0.data(), x1.data(), c.data(), s.data(), o0.data(), o1.data(), N,
      g.data(), u.data(), sw.data(), N,
      qn.data(), alo.data(), ahi.data(), dot.data(), N);
  check(res.dispatched, "Route 5 DF2 Draft W6 dispatched");

  double max_err = 0.0;
  for (int i = 0; i < N; ++i) {
    const double norm_in = std::hypot(x0[i], x1[i]);
    const double norm_out = std::hypot(o0[i], o1[i]);
    max_err = std::max(max_err, std::fabs(norm_in - norm_out));
    const double sw_ref = g[i] * u[i] / (1.0 + std::exp(-g[i]));
    max_err = std::max(max_err, std::fabs(static_cast<double>(sw[i]) - sw_ref));
    // Expected dot: (1*-2 + 2*3 + 3*-1 + 4*4) + (5*1 + 6*-2 + 7*3 + 8*-4) = 17 + (-18) = -1
    check(dot[i] == -1, "Route 5 Q4_K nibble dot4 exact integer result");
  }
  out_max_err = max_err;
  check(max_err < 1e-5, "Route 5 RoPE norm & SwiGLU parity (< 1e-5)");

  set_env_var(w7::kMasterEnvVar, "0");
  const auto off_res = w7::dispatch_draft_df2_w6_host(
      x0.data(), x1.data(), c.data(), s.data(), o0.data(), o1.data(), N,
      g.data(), u.data(), sw.data(), N,
      qn.data(), alo.data(), ahi.data(), dot.data(), N);
  check(!off_res.dispatched, "Route 5 respects kill-switch");
  clear_all_flags();
}

static void test_route6_lmhead_lora_w5() {
  clear_all_flags();
  constexpr int32_t M = 2;
  constexpr int32_t V = 96;
  constexpr int32_t in_pairs = 2;
  std::vector<float> logits(M * V, 0.0f);
  // Plant an exact tie on row 0 (indices 11 and 47) to test min_idx tie-break.
  logits[11] = 15.0f;
  logits[47] = 15.0f;
  logits[V + 73] = 30.0f;  // Saturates softcap-20 close to +20

  std::vector<uint32_t> x_pk(M * in_pairs, lmw5::pack_f16x2(lmw5::f32_to_f16(1.0f), lmw5::f32_to_f16(1.0f)));
  std::vector<uint32_t> a_pk(2 * in_pairs, lmw5::pack_f16x2(lmw5::f32_to_f16(0.5f), lmw5::f32_to_f16(0.5f)));
  std::vector<uint32_t> b_pk(V, lmw5::pack_f16x2(lmw5::f32_to_f16(0.0f), lmw5::f32_to_f16(0.0f)));
  b_pk[47] = lmw5::pack_f16x2(lmw5::f32_to_f16(1.0f), lmw5::f32_to_f16(1.0f));  // Boost idx 47
  std::array<uint32_t, 2> interm{};
  lmw5::LoraAdapterPkF16W5 adapter{a_pk.data(), b_pk.data(), 2, 2.0f, 1.0f};
  std::array<lmw5::ArgmaxPair, M> argmax_out{};

  const auto res = w7::dispatch_lmhead_lora_w5_host(
      x_pk.data(), logits.data(), interm.data(), &adapter, 1,
      M, in_pairs, V, true, argmax_out.data());
  check(res.dispatched, "Route 6 LM-Head+LoRA W5 dispatched");
  check(argmax_out[0].idx == 47, "Route 6 LoRA boost flips winner to idx 47");
  check(argmax_out[1].idx == 73, "Route 6 softcap-20 row 1 picks idx 73");
  check(argmax_out[1].val < 20.0f && argmax_out[1].val > 18.0f,
        "Route 6 softcap-20 bounds logit inside (18, 20)");

  set_env_var(w7::kMasterEnvVar, "0");
  const auto off_res = w7::dispatch_lmhead_lora_w5_host(
      x_pk.data(), logits.data(), interm.data(), &adapter, 1,
      M, in_pairs, V, true, argmax_out.data());
  check(!off_res.dispatched, "Route 6 respects kill-switch");
  clear_all_flags();
}

int main() {
  double iq3_err = 0.0, qkv_ratio = 0.0, gq8_err = 0.0, df2_err = 0.0;
  test_invariants_and_zero_lds_header_audit();
  test_env_default_on_and_kill_switch();
  test_route1_iq3xxs_wmma_w5(iq3_err);
  test_route2_verify_qkv_rope_w6(qkv_ratio);
  test_route3_global_q8_w5(gq8_err);
  test_route4_local_attn_w6();
  test_route5_draft_df2_w6(df2_err);
  test_route6_lmhead_lora_w5();

  std::printf(
      "test_glimmer_w7_hotpath_dispatch: passed=%d failed=%d "
      "iq3_max_err=%.3e qkv_hbm_reduction=%.2fx gq8_max_err=%.3e df2_max_err=%.3e\n",
      g_passed, g_failed, iq3_err, qkv_ratio, gq8_err, df2_err);
  return (g_failed == 0) ? 0 : 1;
}

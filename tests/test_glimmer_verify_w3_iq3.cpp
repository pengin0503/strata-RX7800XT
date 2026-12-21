// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host CPU verification test for Track 6:
//   engine/src/glimmer/hip/glimmer_verify_w3_iq3_gfx1101.hpp
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/src/glimmer/hip
//       tests/test_glimmer_verify_w3_iq3.cpp -o /tmp/test_glimmer_verify_w3_iq3 -lm
//   /tmp/test_glimmer_verify_w3_iq3

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "glimmer_verify_w3_iq3_gfx1101.hpp"

namespace vw3 = strata::glimmer::df2_hip::verify_w3_iq3;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

// Separate baseline reference: simulated hipMemsetAsync(0) + atomicAdd(sk0, sk1)
// followed by separate post_norm_res_next_norm_batched_f16.
void baseline_separate_ref(
    float* res,
    float* bproj,
    const float* partial_sk0,
    const float* partial_sk1,
    const float* w_post,
    const float* w_next,
    float* norm_f32,
    uint16_t* norm_f16,
    int M, int H, float eps_post, float eps_next) {
  const std::size_t elems = static_cast<std::size_t>(M) * static_cast<std::size_t>(H);
  // 1) hipMemsetAsync(bproj, 0, ...)
  std::fill(bproj, bproj + elems, 0.0f);
  // 2) atomicAdd from sk == 0 and sk == 1
  for (std::size_t i = 0; i < elems; ++i) {
    bproj[i] += partial_sk0[i];
  }
  for (std::size_t i = 0; i < elems; ++i) {
    bproj[i] += partial_sk1[i];
  }
  // 3) post_norm_res_next_norm_batched_f16
  for (int m = 0; m < M; ++m) {
    float* r_row = res + static_cast<std::size_t>(m) * H;
    const float* s_row = bproj + static_cast<std::size_t>(m) * H;
    float* n32 = norm_f32 ? (norm_f32 + static_cast<std::size_t>(m) * H) : nullptr;
    uint16_t* n16 = norm_f16 ? (norm_f16 + static_cast<std::size_t>(m) * H) : nullptr;

    float ss1 = 0.0f;
    for (int i = 0; i < H; ++i) {
      const float v = s_row[i];
      ss1 += v * v;
    }
    const float inv1 = 1.0f / std::sqrt(ss1 / static_cast<float>(H) + eps_post);

    float ss2 = 0.0f;
    for (int i = 0; i < H; ++i) {
      const float nr = r_row[i] + s_row[i] * inv1 * w_post[i];
      r_row[i] = nr;
      ss2 += nr * nr;
    }
    if (w_next != nullptr && (n32 != nullptr || n16 != nullptr)) {
      const float inv2 = 1.0f / std::sqrt(ss2 / static_cast<float>(H) + eps_next);
      for (int i = 0; i < H; ++i) {
        const float y = r_row[i] * inv2 * w_next[i];
        if (n32 != nullptr) n32[i] = y;
        if (n16 != nullptr) n16[i] = vw3::vw3_f32_to_f16_bits(y);
      }
    }
  }
}

int f16_ulp_diff(uint16_t a, uint16_t b) {
  auto to_ordered = [](uint16_t h) -> int32_t {
    return (h & 0x8000u) ? (0x8000 - static_cast<int32_t>(h))
                         : (0x8000 + static_cast<int32_t>(h));
  };
  return std::abs(to_ordered(a) - to_ordered(b));
}

float det_val(std::size_t idx, float scale, float phase) {
  return scale * std::sin(static_cast<float>(idx) * 0.01731f + phase);
}

void test_env_default_and_parse() {
  unsetenv("STRATA_GLIMMER_VERIFY_W3_IQ3");
  check(!vw3::verify_w3_iq3_enabled(), "default env unset must be false");
  check(!vw3::verify_w3_iq3_parse_env(nullptr), "nullptr env must be false");
  check(!vw3::verify_w3_iq3_parse_env(""), "empty env must be false");
  check(!vw3::verify_w3_iq3_parse_env("0"), "env=0 must be false");
  check(vw3::verify_w3_iq3_parse_env("1"), "env=1 must be true");
  check(vw3::verify_w3_iq3_parse_env("true"), "env=true must be true");
  check(vw3::verify_w3_iq3_parse_env("TRUE"), "env=TRUE must be true");
  check(vw3::verify_w3_iq3_parse_env("yes"), "env=yes must be true");
  check(vw3::verify_w3_iq3_parse_env("on"), "env=on must be true");
  check(vw3::kExtraScratchBytes == 0ULL, "SCR must be 0 B");
  check(vw3::kSplitK == 2, "Split-K must be 2");
  std::printf("[PASS] env default=0 & parsing & constants\n");
}

void test_splitk2_partition_ranges_and_eligibility() {
  for (int nb : {64, 65, 96, 128}) {
    int b0 = 0, e0 = 0, b1 = 0, e1 = 0;
    vw3::verify_w3_splitk2_range(nb, 0, b0, e0);
    vw3::verify_w3_splitk2_range(nb, 1, b1, e1);
    check(b0 == 0, "sk0 must start at 0");
    check(e0 == b1, "sk0 end must equal sk1 start");
    check(e1 == nb, "sk1 must end at nb");
  }
  check(vw3::verify_w3_eligible(1, 6656, 16384, false), "M=1 eligible");
  check(vw3::verify_w3_eligible(7, 6656, 16384, false), "M=7 eligible");
  check(vw3::verify_w3_eligible(16, 6656, 16384, false), "M=16 eligible");
  check(!vw3::verify_w3_eligible(17, 6656, 16384, false), "M=17 ineligible");
  check(!vw3::verify_w3_eligible(16, 6656, 16384, true), "has_loras ineligible");
  check(!vw3::verify_w3_eligible(16, 6656, 6656, false), "K<16384 ineligible");
  check(vw3::verify_w3_part_bytes(16, 6656) == 425984ULL, "part buffer bytes for [16,6656]");
  std::printf("[PASS] split-k=2 partition ranges & eligibility\n");
}

void test_parity_for_m(int M, int H, bool with_next_norm) {
  const std::size_t elems = static_cast<std::size_t>(M) * static_cast<std::size_t>(H);
  constexpr float kEpsPost = 1e-6f;
  constexpr float kEpsNext = 1e-6f;

  std::vector<float> res_init(elems), res_ref(elems), res_w3(elems);
  std::vector<float> sk0(elems), sk1(elems);
  std::vector<float> bproj(elems, -999.0f);  // sentinel overwritten by baseline memset
  std::vector<float> part0(elems, 123.0f), part1(elems, -456.0f);
  std::vector<float> w_post(H), w_next(H);
  std::vector<float> norm32_ref(elems, 0.0f), norm32_w3(elems, 0.0f);
  std::vector<uint16_t> norm16_ref(elems, 0), norm16_w3(elems, 0);

  for (std::size_t i = 0; i < elems; ++i) {
    res_init[i] = det_val(i, 1.5f, 0.3f);
    sk0[i] = det_val(i, 0.7f, 1.1f);
    sk1[i] = det_val(i, 0.6f, 2.4f);
  }
  for (int i = 0; i < H; ++i) {
    w_post[i] = 0.8f + 0.4f * std::cos(static_cast<float>(i) * 0.031f);
    w_next[i] = 0.9f + 0.3f * std::sin(static_cast<float>(i) * 0.023f);
  }

  res_ref = res_init;
  res_w3 = res_init;

  baseline_separate_ref(
      res_ref.data(), bproj.data(), sk0.data(), sk1.data(),
      w_post.data(), with_next_norm ? w_next.data() : nullptr,
      with_next_norm ? norm32_ref.data() : nullptr,
      with_next_norm ? norm16_ref.data() : nullptr,
      M, H, kEpsPost, kEpsNext);

  vw3::iq3xxs_splitk2_partition_host_ref(
      sk0.data(), sk1.data(), part0.data(), part1.data(), M, H);
  vw3::ffndown_reduce_postnorm_res_prenorm_host_ref(
      res_w3.data(), part0.data(), part1.data(),
      w_post.data(), with_next_norm ? w_next.data() : nullptr,
      with_next_norm ? norm32_w3.data() : nullptr,
      with_next_norm ? norm16_w3.data() : nullptr,
      M, H, kEpsPost, kEpsNext);

  float max_abs_res = 0.0f;
  float max_abs_norm = 0.0f;
  int max_ulp_f16 = 0;
  for (std::size_t i = 0; i < elems; ++i) {
    max_abs_res = std::max(max_abs_res, std::fabs(res_w3[i] - res_ref[i]));
    if (with_next_norm) {
      max_abs_norm = std::max(max_abs_norm, std::fabs(norm32_w3[i] - norm32_ref[i]));
      max_ulp_f16 = std::max(max_ulp_f16, f16_ulp_diff(norm16_w3[i], norm16_ref[i]));
    }
  }
  const float max_abs_f32 = std::max(max_abs_res, max_abs_norm);
  check(max_abs_f32 < 1e-5f, "max_abs_f32 must be < 1e-5");
  check(max_ulp_f16 <= 1, "max_ulp_f16 must be <= 1");
  std::printf("[PASS] parity M=%2d H=%d next_norm=%d max_abs_f32=%.3e max_ulp_f16=%d\n",
              M, H, with_next_norm ? 1 : 0, max_abs_f32, max_ulp_f16);
}

}  // namespace

int main() {
  test_env_default_and_parse();
  test_splitk2_partition_ranges_and_eligibility();
  constexpr int H = vw3::kDefaultH;
  for (int M : {1, 7, 16}) {
    test_parity_for_m(M, H, true);
  }
  test_parity_for_m(16, H, false);  // last layer (w_next == nullptr)

  if (g_failures != 0) {
    std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
    return 1;
  }
  std::printf("ALL TRACK 6 HOST TESTS PASS (0 failures)\n");
  return 0;
}

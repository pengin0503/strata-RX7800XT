// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test verifying wired Glimmer radix top-k safe sampling and
// MALL 32 MiB Infinity Cache 2D tile swizzle via glimmer_w7_hotpath_dispatch_gfx1101.hpp.

#include "glimmer_w7_hotpath_dispatch_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

namespace g = strata::glimmer;
namespace w7 = strata::glimmer::w7_hotpath;
namespace mall = strata::glimmer::mall_swizzle;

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

static void test_compile_time_invariants() {
  static_assert(w7::kWaveSize == 32U);
  static_assert(w7::kNumCus == 60U);
  static_assert(w7::kScratchBytes == 0ULL);
  static_assert(w7::kLdsBytes == 0ULL);
  static_assert(w7::kRoutedPathCount == 6);
  static_assert(mall::kGfx1101Cus == 60U);
  static_assert(mall::kGfx1101Wgps == 30U);
  static_assert(mall::kGfx1101MallUsableBytes == 24ULL * 1024ULL * 1024ULL);
  static_assert(g::kRadixHistBytesTotal <= 16384U);
  check(w7::kScratchBytes == 0ULL, "W7 scratch bytes == 0");
  check(g::kRadixHistBytesReused == 8192U, "Radix reused histogram == 8 KiB");
}

static void test_radix_order_bijection_and_sanitize() {
  const float neg_zero = -0.0f;
  const float pos_zero = 0.0f;
  check(g::float_to_ordered_u32(neg_zero) == 0x80000000U, "-0.0f canonicalizes to 0x80000000");
  check(g::float_to_ordered_u32(pos_zero) == 0x80000000U, "+0.0f canonicalizes to 0x80000000");

  const float ordered[] = {-1e20f, -3.5f, -0.001f, 0.0f, 0.001f, 2.5f, 1e20f};
  for (size_t i = 0; i + 1 < std::size(ordered); ++i) {
    const uint32_t k0 = g::float_to_ordered_u32(ordered[i]);
    const uint32_t k1 = g::float_to_ordered_u32(ordered[i + 1]);
    check(k0 < k1, "float_to_ordered_u32 strictly monotonic on finite floats");
    check(g::ordered_u32_to_float(k0) == ordered[i], "ordered_u32_to_float exact roundtrip");
  }

  const uint32_t floor_key = g::float_to_ordered_u32(-std::numeric_limits<float>::max());
  check(g::float_to_ordered_u32(std::numeric_limits<float>::quiet_NaN()) == floor_key,
        "NaN maps to -FLT_MAX key");
  check(g::float_to_ordered_u32(std::numeric_limits<float>::infinity()) == floor_key,
        "+Inf maps to -FLT_MAX key");
  check(g::float_to_ordered_u32(-std::numeric_limits<float>::infinity()) == floor_key,
        "-Inf maps to -FLT_MAX key");

  std::vector<float> partial = {1.0f, std::numeric_limits<float>::quiet_NaN(),
                                -std::numeric_limits<float>::infinity(), 2.0f};
  const size_t n_san = w7::sanitize_logits_w7(partial.data(), partial.size());
  check(n_san == 2U, "sanitize_logits_w7 counts 2 non-finite logits");
  check(partial[1] == g::kSafeNonFiniteLogitFloor, "NaN sanitized to safe floor");
  check(partial[2] == g::kSafeNonFiniteLogitFloor, "-Inf sanitized to safe floor");

  std::vector<float> all_bad = {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()};
  const size_t n_all = w7::sanitize_logits_w7(all_bad.data(), all_bad.size());
  check(n_all == all_bad.size(), "sanitize_logits_w7 detects all-non-finite");
  for (float v : all_bad) {
    check(v == 0.0f, "all-non-finite resets logits to uniform 0.0f");
  }
}

static void test_radix_topk_exact_parity_and_ties() {
  std::vector<float> scores = {
      1.5f,  -0.0f, 3.0f,  std::numeric_limits<float>::quiet_NaN(),
      3.0f,  0.0f,  std::numeric_limits<float>::infinity(),
      -2.0f, 3.0f,  1.5f,  -std::numeric_limits<float>::infinity(), 2.25f};
  constexpr uint32_t k = 7U;
  std::vector<uint32_t> out_idx(k, 0U);
  std::vector<float> out_val(k, 0.0f);

  const uint32_t emitted = w7::deterministic_radix_topk_w7(
      scores.data(), static_cast<uint32_t>(scores.size()), k,
      out_idx.data(), out_val.data());
  check(emitted == k, "radix top-k emits requested k");

  // Independent reference using std::stable_sort on (ordered_key desc, index asc).
  std::vector<uint32_t> ref_idx(scores.size());
  std::iota(ref_idx.begin(), ref_idx.end(), 0U);
  std::stable_sort(ref_idx.begin(), ref_idx.end(), [&](uint32_t a, uint32_t b) {
    const uint32_t ka = g::float_to_ordered_u32(scores[a]);
    const uint32_t kb = g::float_to_ordered_u32(scores[b]);
    if (ka != kb) return ka > kb;
    return a < b;
  });

  for (uint32_t i = 0; i < k; ++i) {
    check(out_idx[i] == ref_idx[i], "radix top-k index matches canonical stable_sort");
    check(out_val[i] == g::ordered_u32_to_float(g::float_to_ordered_u32(scores[ref_idx[i]])),
          "radix top-k value matches canonical value");
  }

  // Tie-break: lowest index wins for equal 3.0f (indices 2, 4, 8).
  check(out_idx[0] == 2U && out_idx[1] == 4U && out_idx[2] == 8U,
        "radix top-k tie-breaks by lowest index first");
}

static void test_safe_sampling_distribution() {
  std::vector<float> logits = {2.0f, 1.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(),
                               -std::numeric_limits<float>::infinity(), 2.0f};
  const auto dist = w7::safe_topk_topp_normalize_w7(
      logits.data(), logits.size(), /*top_k=*/4U, /*top_p=*/1.0f,
      /*min_p=*/0.0f, /*temperature=*/1.0f);
  check(dist.sanitized_count == 2U, "safe_topk_topp_normalize_w7 reports 2 sanitized");
  check(!dist.all_nonfinite_fallback, "not all-non-finite fallback");
  check(dist.indices.size() == 4U, "min_p == 0.0f retains all top-4 candidates");

  double sum = 0.0;
  for (float p : dist.probs) {
    check(std::isfinite(p) && p >= 0.0f, "probability is finite and non-negative");
    sum += static_cast<double>(p);
  }
  check(std::fabs(sum - 1.0) < 1e-5, "probabilities sum to 1.0");

  // Greedy / zero temperature -> deterministic argmax on lowest index of tie (idx 0).
  const auto greedy = w7::safe_topk_topp_normalize_w7(
      logits.data(), logits.size(), 4U, 0.9f, 0.1f, 0.0f);
  check(greedy.indices.size() == 1U && greedy.indices[0] == 0U && greedy.probs[0] == 1.0f,
        "temperature <= 0 returns deterministic argmax with prob 1.0");

  // All-non-finite fallback -> valid uniform distribution.
  std::vector<float> all_nan(5, std::numeric_limits<float>::quiet_NaN());
  const auto fb = w7::safe_topk_topp_normalize_w7(
      all_nan.data(), all_nan.size(), 0U, 1.0f, 0.0f, 1.0f);
  check(fb.all_nonfinite_fallback, "all-non-finite fallback flag set");
  check(fb.indices.size() == 5U, "all-non-finite fallback retains all entries");
  double fb_sum = 0.0;
  for (float p : fb.probs) fb_sum += static_cast<double>(p);
  check(std::fabs(fb_sum - 1.0) < 1e-5, "all-non-finite fallback sums to 1.0");
}

static void test_mall_tile_swizzle_bijection_and_helpers() {
  struct GridCase {
    uint32_t m;
    uint32_t n;
    uint32_t g;
  };
  const GridCase cases[] = {
      {1, 1, 1},   {1, 7, 4},   {5, 1, 4},   {5, 7, 1},   {5, 7, 2},
      {5, 7, 4},   {5, 7, 8},   {13, 9, 2},  {13, 9, 4},  {13, 9, 8},
      {16, 16, 4}, {17, 11, 3},
  };
  for (const auto& c : cases) {
    const uint32_t total = c.m * c.n;
    std::vector<uint8_t> seen(total, 0U);
    for (uint32_t lid = 0; lid < total; ++lid) {
      const auto coord = w7::mall_swizzle_tile_2d_w7(lid, c.m, c.n, c.g);
      check(coord.tile_m < c.m && coord.tile_n < c.n, "swizzle output in bounds");
      const uint32_t flat = coord.tile_m * c.n + coord.tile_n;
      check(seen[flat] == 0U, "swizzle is injective (no duplicate tiles)");
      seen[flat] = 1U;
      const uint32_t inv = w7::mall_unswizzle_tile_2d_w7(
          coord.tile_m, coord.tile_n, c.m, c.n, c.g);
      check(inv == lid, "unswizzle(swizzle(id)) == id");
    }
    for (uint32_t tm = 0; tm < c.m; ++tm) {
      for (uint32_t tn = 0; tn < c.n; ++tn) {
        const uint32_t inv = w7::mall_unswizzle_tile_2d_w7(tm, tn, c.m, c.n, c.g);
        check(inv < total, "unswizzle output in bounds");
        const auto rt = w7::mall_swizzle_tile_2d_w7(inv, c.m, c.n, c.g);
        check(rt.tile_m == tm && rt.tile_n == tn, "swizzle(unswizzle(m,n)) == (m,n)");
      }
    }
  }

  check(w7::mall_recommend_group_m_w7(1U, 16U, 65536ULL) == 1U, "group_m=1 when tiles_m==1");
  check(w7::mall_recommend_group_m_w7(16U, 16U, 0ULL) == 4U, "group_m=4 default when tile_bytes_b==0");
  // Small tile (64 KiB): 60 cols * 64 KiB = 3.75 MiB <= 24 MiB -> g=1 fits.
  check(w7::mall_recommend_group_m_w7(64U, 64U, 65536ULL) == 1U, "small B-tile picks group_m=1");
  // Large tile (1 MiB): 60 cols=60 MiB>24 MiB, 30 cols=30 MiB>24 MiB, 15 cols=15 MiB<=24 MiB -> g=4.
  check(w7::mall_recommend_group_m_w7(64U, 64U, 1024ULL * 1024ULL) == 4U,
        "1 MiB B-tile picks group_m=4 to fit 24 MiB MALL");
  // Persistent grid caps at 30 * wgs_per_wgp.
  check(w7::mall_persistent_grid_size_w7(100ULL, 1U) == 30U, "persistent grid caps at 30 WGPs");
  check(w7::mall_persistent_grid_size_w7(100ULL, 2U) == 60U, "persistent grid caps at 60 (2/WGP)");
  check(w7::mall_persistent_grid_size_w7(12ULL, 1U) == 12U, "persistent grid does not exceed total_tiles");
}

int main() {
  test_compile_time_invariants();
  test_radix_order_bijection_and_sanitize();
  test_radix_topk_exact_parity_and_ties();
  test_safe_sampling_distribution();
  test_mall_tile_swizzle_bijection_and_helpers();
  std::printf("test_glimmer_wired_radix_mall: passed=%d failed=%d\n",
              g_passed, g_failed);
  return (g_failed == 0) ? 0 : 1;
}

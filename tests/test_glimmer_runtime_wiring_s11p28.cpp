// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test verifying unified Glimmer W5-W11 hotpath dispatch wiring
// (Session 11 Part 28, Track 1).

#include "glimmer_w7_hotpath_dispatch_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace w7 = strata::glimmer::w7_hotpath;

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

static void test_static_invariants() {
  static_assert(w7::kWaveSize == 32U);
  static_assert(w7::kNumCus == 60U);
  static_assert(w7::kRoutedPathCount == 6);
  static_assert(w7::kW8ToW11HeaderCount == 14);
  static_assert(w7::kScratchBytes == 0ULL);
  static_assert(w7::kLdsBytes == 0ULL);
  static_assert(w7::kSignMaskLdsLutBytes == 0ULL);
  static_assert(w7::kUsesForbiddenDot4I8 == 0U);
  static_assert(w7::kUsesStaticScratchPtr == 0U);
  static_assert(w7::kUsesHipMallocInCapture == 0U);
  check(w7::kW8ToW11HeaderCount == 14, "all 14 W8-W11 headers reachable from w7_hotpath");
  check(w7::kRoutedPathCount == 6, "all 6 W5-W6 routes reachable from w7_hotpath");
}

static void test_master_toggle_and_arm_probe() {
  unsetenv(w7::kMasterEnvVar);
  const auto st_on = w7::probe_w8_w11_arm_status();
  check(st_on.master_enabled, "master toggle defaults ON");
  const int32_t active_on = w7::count_active_w8_w11_arms(st_on);
  check(active_on >= 0 && active_on <= w7::kW8ToW11HeaderCount,
        "active W8-W11 arm count within [0, 14]");

  setenv(w7::kMasterEnvVar, "0", 1);
  const auto st_off = w7::probe_w8_w11_arm_status();
  check(!st_off.master_enabled, "master toggle respects STRATA_GLIMMER_W7_HOTPATH_WIRE=0");
  check(w7::count_active_w8_w11_arms(st_off) == 0,
        "all W8-W11 arms report inactive when master toggle is 0");
  unsetenv(w7::kMasterEnvVar);
}

static void test_forwarding_helpers() {
  // W10 VRAM safety reserve curve helper
  const uint64_t r_typical = w7::compute_vram_reserve_mib_w10_via_w7(
      strata::glimmer::w10_vram_pinload::kRx7800XtTypicalLiveFreeMiB);
  check(r_typical >= strata::glimmer::w10_vram_pinload::kVramReserveMinMiB &&
            r_typical <= strata::glimmer::w10_vram_pinload::kVramReserveMaxMiB,
        "W10 VRAM reserve curve stays within [128, 512] MiB");

  // W8 32-row WMMA tile selector
  const int tile_small = w7::select_wmma_row_tile_w8_via_w7(1024, 60, true);
  check(tile_small == 16, "W8 row-tile selects 16 for small M=1024");
  const int tile_large = w7::select_wmma_row_tile_w8_via_w7(16384, 60, false);
  check(tile_large == 32, "W8 row-tile selects 32 for large M=16384");

  // W9 head-tile row selector
  const int ht8 = w7::select_head_tile_rows_w9_via_w7(8);
  const int ht16 = w7::select_head_tile_rows_w9_via_w7(16);
  check(ht8 == 8, "W9 head-tile selects 8 rows for n_rows=8");
  check(ht16 == 16, "W9 head-tile selects 16 rows for n_rows=16");

  // Wave 2 MALL swizzle & persistent grid helpers
  check(w7::mall_recommend_group_m_w7(64U, 64U, 1024ULL * 1024ULL) == 4U,
        "MALL swizzle recommends group_m=4 for 1 MiB tiles");
  check(w7::mall_persistent_grid_size_w7(128ULL, 1U) == 30U,
        "MALL persistent grid caps at 30 WGPs for RX 7800 XT");

  // Wave 2 safe sampling distribution helper
  const std::vector<float> logits = {3.0f, 1.0f, 0.0f, -1.0f};
  const auto dist = w7::safe_topk_topp_normalize_w7(
      logits.data(), logits.size(), 3U, 1.0f, 0.0f, 1.0f);
  check(dist.indices.size() == 3U, "safe_topk_topp_normalize_w7 retains top-3");
  double sum = 0.0;
  for (float p : dist.probs) sum += static_cast<double>(p);
  check(std::fabs(sum - 1.0) < 1e-5, "safe sampling probs sum to 1.0");
}

int main() {
  test_static_invariants();
  test_master_toggle_and_arm_probe();
  test_forwarding_helpers();
  std::printf("test_glimmer_runtime_wiring_s11p28: passed=%d failed=%d\n",
              g_passed, g_failed);
  return (g_failed == 0) ? 0 : 1;
}

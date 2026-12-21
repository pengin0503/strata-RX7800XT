// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test for Track 5 (Wave 8 / Session 11 Part 22):
//   glimmer_w8_dflash_window_inject_gfx1101.hpp

#include "glimmer_w8_dflash_window_inject_gfx1101.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace w8 = strata::glimmer::w8_dflash_window;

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

static bool approx_eq(double a, double b, double tol = 1e-6) {
  return std::fabs(a - b) <= tol;
}

static void set_env_var(const char* name, const char* val) {
  if (val == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, val, 1);
  }
}

static void test_header_invariants_audit() {
  static_assert(w8::kDefaultWindowRows == 2048ULL);
  static_assert(w8::kScratchBytes == 0ULL);
  static_assert(w8::kLdsBytes == 0ULL);
  static_assert(w8::kUsesForbiddenDot4I8 == 0U);
  static_assert(w8::kUsesStaticScratchPtr == 0U);

  check(w8::kScratchBytes == 0ULL, "SCR must be 0 B");
  check(w8::kLdsBytes == 0ULL, "LDS must be 0 B");

  const std::string hdr_path =
      "engine/src/glimmer/hip/glimmer_w8_dflash_window_inject_gfx1101.hpp";
  std::ifstream ifs(hdr_path);
  check(ifs.is_open(), "Open W8 DFlash header for forbidden-pattern audit");
  if (ifs.is_open()) {
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();
    const std::string bad_dot4 = std::string("v_dot4_") + "i32_i8";
    const std::string bad_scr = std::string("static float* ") + "s_scratch";
    check(src.find(bad_dot4) == std::string::npos, "No forbidden signed-only dot4 opcode");
    check(src.find(bad_scr) == std::string::npos, "No forbidden static scratch pointer");
  }
}

static void test_short_prompt_under_window() {
  set_env_var(w8::kEnvVar, nullptr);
  const std::vector<std::size_t> anchors = {1200};
  const auto plan = w8::compute_dflash_inject_spans(1200, w8::kDefaultWindowRows, anchors, false);

  check(plan.enabled, "Short prompt keeps windowing enabled");
  check(plan.full_retention, "Short prompt (< 2048) retains all rows");
  check(plan.spans.size() == 1, "Short prompt yields single span");
  check(plan.spans[0].begin == 0 && plan.spans[0].end == 1200, "Span covers [0, 1200)");
  check(!plan.spans[0].gap_reset, "No gap reset when starting at row 0");
  check(plan.copied_rows == 1200, "Copied rows == 1200");
  check(plan.skipped_rows == 0, "Skipped rows == 0");
  check(plan.gap_reset_count == 0, "Gap reset count == 0");
  check(approx_eq(plan.kept_ratio, 1.0), "Kept ratio == 1.0");
  check(approx_eq(plan.skipped_ratio, 0.0), "Skipped ratio == 0.0");
}

static void test_cold_15700_prompt() {
  set_env_var(w8::kEnvVar, nullptr);
  const std::size_t prompt_len = 15700;
  const std::vector<std::size_t> anchors = {prompt_len};
  const auto plan = w8::compute_dflash_inject_spans(prompt_len, w8::kDefaultWindowRows, anchors, false);

  const double expected_skipped = 1.0 - (2048.0 / 15700.0);
  check(plan.enabled, "15.7k cold prompt enables window filtering");
  check(!plan.full_retention, "15.7k cold prompt is not full retention");
  check(plan.spans.size() == 1, "15.7k cold prompt yields 1 span");
  check(plan.spans[0].begin == 13652 && plan.spans[0].end == 15700,
        "15.7k span covers [13652, 15700)");
  check(plan.spans[0].dst_offset == 0, "15.7k single span dst_offset == 0");
  check(plan.spans[0].gap_reset, "Leading skipped rows [0, 13652) mark gap_reset = true");
  check(plan.copied_rows == 2048, "Copied rows == 2048");
  check(plan.skipped_rows == 13652, "Skipped rows == 13652");
  check(approx_eq(plan.kept_ratio, 2048.0 / 15700.0, 1e-6), "Kept ratio == 2048/15700");
  check(approx_eq(plan.skipped_ratio, expected_skipped, 1e-6), "Skipped ratio == 1 - 2048/15700");
  check(approx_eq(plan.transfer_reduction_ratio, expected_skipped, 1e-6),
        "Transfer reduction ratio matches skipped ratio");
  check(std::fabs(plan.skipped_percent() - 86.955414) < 0.01,
        "Skipped percent ~= 86.96%");

  std::printf("[METRIC] cold_15700: copied=%zu skipped=%zu kept=%.4f%% skipped=%.2f%% "
              "bytes_saved_per_row4k=%zu\n",
              plan.copied_rows, plan.skipped_rows, plan.kept_ratio * 100.0,
              plan.skipped_percent(), plan.skipped_bytes(4096));

  // Verify empty anchors vector defaults to implicit prompt-end anchor.
  const std::vector<std::size_t> empty_anchors{};
  const auto implicit_plan =
      w8::compute_dflash_inject_spans(prompt_len, w8::kDefaultWindowRows, empty_anchors, false);
  check(implicit_plan.copied_rows == 2048 && implicit_plan.skipped_rows == 13652,
        "Implicit prompt-end anchor matches explicit {15700}");
}

static void test_multi_checkpoint_overlapping_and_disjoint() {
  set_env_var(w8::kEnvVar, nullptr);
  // Anchors:
  //   1500  -> [0, 1500)
  //   3000  -> [952, 3000)   (overlaps [0, 1500) -> merged [0, 3000))
  //   10000 -> [7952, 10000) (disjoint gap (3000..7952) -> gap_reset = true)
  //   11000 -> [8952, 11000) (overlaps [7952, 10000) -> merged [7952, 11000))
  //   15700 -> [13652, 15700) (disjoint gap (11000..13652) -> gap_reset = true)
  const std::vector<std::size_t> anchors = {1500, 3000, 10000, 11000, 15700};
  const auto plan = w8::compute_dflash_inject_spans(15700, 2048, anchors, false);

  check(plan.spans.size() == 3, "Merged into exactly 3 disjoint spans");
  check(plan.spans[0].begin == 0 && plan.spans[0].end == 3000 &&
            plan.spans[0].dst_offset == 0 && !plan.spans[0].gap_reset,
        "Span 0: [0, 3000) dst=0 gap_reset=false");
  check(plan.spans[1].begin == 7952 && plan.spans[1].end == 11000 &&
            plan.spans[1].dst_offset == 3000 && plan.spans[1].gap_reset,
        "Span 1: [7952, 11000) dst=3000 gap_reset=true");
  check(plan.spans[2].begin == 13652 && plan.spans[2].end == 15700 &&
            plan.spans[2].dst_offset == 6048 && plan.spans[2].gap_reset,
        "Span 2: [13652, 15700) dst=6048 gap_reset=true");

  const std::size_t expected_copied = 3000 + (11000 - 7952) + (15700 - 13652);  // 8096
  check(plan.copied_rows == expected_copied, "Multi-checkpoint copied_rows == 8096");
  check(plan.skipped_rows == 15700 - expected_copied, "Multi-checkpoint skipped_rows == 7604");
  check(plan.gap_reset_count == 2, "Exactly 2 gap_reset boundaries");

  // Unsorted anchors produce identical result.
  const std::vector<std::size_t> unsorted = {15700, 3000, 11000, 1500, 10000};
  const auto plan_unsorted = w8::compute_dflash_inject_spans(15700, 2048, unsorted, false);
  check(plan_unsorted.copied_rows == plan.copied_rows &&
            plan_unsorted.spans.size() == plan.spans.size() &&
            plan_unsorted.gap_reset_count == plan.gap_reset_count,
        "Unsorted anchors produce identical merged plan");

  std::printf("[METRIC] multi_ckpt_15700: spans=%zu copied=%zu skipped=%zu skipped=%.2f%% resets=%zu\n",
              plan.spans.size(), plan.copied_rows, plan.skipped_rows,
              plan.skipped_percent(), plan.gap_reset_count);
}

static void test_media_override_and_kill_switch() {
  const std::vector<std::size_t> anchors = {15700};

  // Media prompt override forces full retention even when env is ON.
  set_env_var(w8::kEnvVar, "1");
  check(w8::dflash_window_inject_enabled(), "Env flag enabled on '1'");
  const auto media_plan = w8::compute_dflash_inject_spans(15700, 2048, anchors, /*has_media=*/true);
  check(!media_plan.enabled, "Media override disables window filtering");
  check(media_plan.media_override, "media_override flag set");
  check(media_plan.full_retention, "Media override forces full retention");
  check(media_plan.spans.size() == 1 && media_plan.spans[0].begin == 0 &&
            media_plan.spans[0].end == 15700 && !media_plan.spans[0].gap_reset,
        "Media override retains [0, 15700) without gap_reset");
  check(media_plan.copied_rows == 15700 && media_plan.skipped_rows == 0,
        "Media override copies all 15700 rows");

  // Kill switch OFF ("0") forces full retention.
  set_env_var(w8::kEnvVar, "0");
  check(!w8::dflash_window_inject_enabled(), "Env flag disabled on '0'");
  const auto off_plan = w8::compute_dflash_inject_spans(15700, 2048, anchors, /*has_media=*/false);
  check(!off_plan.enabled, "Kill-switch disables window filtering");
  check(off_plan.kill_switch_off, "kill_switch_off flag set");
  check(off_plan.full_retention, "Kill-switch forces full retention");
  check(off_plan.copied_rows == 15700 && off_plan.skipped_rows == 0,
        "Kill-switch copies all 15700 rows");

  // Unset defaults back ON.
  set_env_var(w8::kEnvVar, nullptr);
  check(w8::dflash_window_inject_enabled(), "Env flag defaults ON when unset");
}

static void test_row_gather_helper() {
  set_env_var(w8::kEnvVar, nullptr);
  const std::size_t prompt_len = 6000;
  const std::size_t elems_per_row = 4;
  const std::vector<std::size_t> anchors = {1000, 6000};
  const auto plan = w8::compute_dflash_inject_spans(prompt_len, 2048, anchors, false);

  // Source buffer: row r holds {r*10 + 0, r*10 + 1, r*10 + 2, r*10 + 3}.
  std::vector<int32_t> src(prompt_len * elems_per_row);
  for (std::size_t r = 0; r < prompt_len; ++r) {
    for (std::size_t c = 0; c < elems_per_row; ++c) {
      src[r * elems_per_row + c] = static_cast<int32_t>(r * 10 + c);
    }
  }

  // Contiguous gather.
  std::vector<int32_t> dst(plan.copied_rows * elems_per_row, -1);
  const std::size_t copied =
      w8::gather_dflash_context_rows_typed(plan, src.data(), dst.data(), elems_per_row);
  check(copied == plan.copied_rows, "Gather copied exact row count");

  bool all_match = true;
  for (const auto& sp : plan.spans) {
    for (std::size_t i = 0; i < sp.length(); ++i) {
      const std::size_t sr = sp.begin + i;
      const std::size_t dr = sp.dst_offset + i;
      for (std::size_t c = 0; c < elems_per_row; ++c) {
        if (dst[dr * elems_per_row + c] != static_cast<int32_t>(sr * 10 + c)) {
          all_match = false;
        }
      }
    }
  }
  check(all_match, "Contiguous gathered rows match source exactly");

  // Strided gather (src stride = 6 elems, dst stride = 5 elems, payload = 4 elems).
  const std::size_t src_stride = 6 * sizeof(int32_t);
  const std::size_t dst_stride = 5 * sizeof(int32_t);
  const std::size_t row_bytes = elems_per_row * sizeof(int32_t);
  std::vector<int32_t> src_s(prompt_len * 6, -99);
  for (std::size_t r = 0; r < prompt_len; ++r) {
    for (std::size_t c = 0; c < elems_per_row; ++c) {
      src_s[r * 6 + c] = static_cast<int32_t>(r * 10 + c);
    }
  }
  std::vector<int32_t> dst_s(plan.copied_rows * 5, -77);
  const std::size_t copied_s = w8::gather_dflash_context_rows(
      plan, src_s.data(), src_stride, dst_s.data(), dst_stride, row_bytes);
  check(copied_s == plan.copied_rows, "Strided gather copied exact row count");

  bool stride_match = true;
  for (const auto& sp : plan.spans) {
    for (std::size_t i = 0; i < sp.length(); ++i) {
      const std::size_t sr = sp.begin + i;
      const std::size_t dr = sp.dst_offset + i;
      for (std::size_t c = 0; c < elems_per_row; ++c) {
        if (dst_s[dr * 5 + c] != static_cast<int32_t>(sr * 10 + c)) {
          stride_match = false;
        }
      }
    }
  }
  check(stride_match, "Strided gathered rows match source exactly");
}

int main() {
  test_header_invariants_audit();
  test_short_prompt_under_window();
  test_cold_15700_prompt();
  test_multi_checkpoint_overlapping_and_disjoint();
  test_media_override_and_kill_switch();
  test_row_gather_helper();

  std::printf("SUMMARY: %d passed, %d failed\n", g_passed, g_failed);
  return (g_failed == 0) ? 0 : 1;
}

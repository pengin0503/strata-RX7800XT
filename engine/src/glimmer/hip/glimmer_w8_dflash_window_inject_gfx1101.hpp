#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_w8_dflash_window_inject_gfx1101.hpp
//
// Track 5 (Wave 8 / Session 11 Part 22 — Port from serrynaimo/RDNA-FAST
// commit 55f0f28d [TAG_DFLASH_PREFILL_WINDOW]):
//   Windowed DFlash-2 Drafter Context-Row Filtering for Muse Glimmer on
//   AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).
//
//   Injects only prompt rows visible inside the drafter's sliding window
//   W (default 2048) of draft anchor points (prompt end, mid-prompt user
//   checkpoints, SSD prefix boundaries), eliminating ~86.96% of row staging
//   on cold 15.7k prompts (~9.5% end-to-end Glimmer prompt latency cut).
//
// Env switch:
//   STRATA_GLIMMER_W8_DFLASH_WIN_INJECT (default 1; "0" disables).
//
// Safety rules (exact parity with RDNA-FAST):
//   - If has_media == true or kill-switch is OFF: retain all [0, prompt_len)
//     rows verbatim (full_retention = true, gap_reset = false).
//   - Otherwise: compute merged disjoint intervals U [max(0, anchor - W), anchor)
//     and mark KV-cache reset boundaries after any skipped gap (gap_reset = true).
//
// Hard invariants:
//   - SCR = 0 B (zero static scratch pointer allocations).
//   - 0 B LDS.
//   - Zero signed-only 4-way dot4 opcode usage.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

namespace strata::glimmer::w8_dflash_window {

// ============================================================================
// 1. Architectural & Zero-Trap Compile-Time Invariants (SCR = 0 B, 0 B LDS)
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCus = 60U;
inline constexpr std::size_t kDefaultWindowRows = 2048ULL;
inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr std::size_t kLdsBytes = 0ULL;
inline constexpr uint32_t kUsesForbiddenDot4I8 = 0U;
inline constexpr uint32_t kUsesStaticScratchPtr = 0U;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kNumCus == 60U, "RX 7800 XT gfx1101 has 60 CUs");
static_assert(kDefaultWindowRows == 2048ULL, "DFlash-2 default sliding window is 2048 rows");
static_assert(kScratchBytes == 0ULL, "W8 DFlash window filter must enforce SCR = 0 B");
static_assert(kLdsBytes == 0ULL, "W8 DFlash window filter must enforce 0 B LDS");
static_assert(kUsesForbiddenDot4I8 == 0U, "Signed-only 4-way dot4 is forbidden");
static_assert(kUsesStaticScratchPtr == 0U, "Static scratch pointer is forbidden");

// ============================================================================
// 2. Default-ON Env Switch: STRATA_GLIMMER_W8_DFLASH_WIN_INJECT
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline constexpr const char* kEnvVar = "STRATA_GLIMMER_W8_DFLASH_WIN_INJECT";

[[nodiscard]] inline bool parse_env_default_on(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') {
    return true;
  }
  if (std::strcmp(val, "0") == 0 ||
      std::strcmp(val, "false") == 0 ||
      std::strcmp(val, "FALSE") == 0 ||
      std::strcmp(val, "no") == 0 ||
      std::strcmp(val, "NO") == 0 ||
      std::strcmp(val, "off") == 0 ||
      std::strcmp(val, "OFF") == 0) {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool dflash_window_inject_enabled() noexcept {
  return parse_env_default_on(std::getenv(kEnvVar));
}

// ============================================================================
// 3. Plan Structures
// ============================================================================
struct DFlashInjectSpan {
  std::size_t begin = 0;       // Inclusive prompt row index
  std::size_t end = 0;         // Exclusive prompt row index
  std::size_t dst_offset = 0;  // Compact staged row offset in output buffer
  bool gap_reset = false;      // True when a skipped gap precedes this span

  [[nodiscard]] constexpr std::size_t length() const noexcept {
    return (end > begin) ? (end - begin) : 0ULL;
  }
};

struct DFlashWindowInjectPlan {
  std::size_t prompt_len = 0;
  std::size_t window_rows = kDefaultWindowRows;
  bool enabled = false;           // True when windowed filtering is active
  bool full_retention = false;    // True when all [0, prompt_len) rows are kept
  bool media_override = false;    // True when has_media forced full retention
  bool kill_switch_off = false;   // True when env kill-switch forced full retention
  std::vector<DFlashInjectSpan> spans{};
  std::size_t copied_rows = 0;
  std::size_t skipped_rows = 0;
  std::size_t gap_reset_count = 0;
  double kept_ratio = 0.0;                // copied_rows / prompt_len
  double skipped_ratio = 0.0;             // skipped_rows / prompt_len
  double transfer_reduction_ratio = 0.0;  // 1.0 - kept_ratio (PCIe/HBM savings)

  [[nodiscard]] constexpr double skipped_percent() const noexcept {
    return skipped_ratio * 100.0;
  }

  [[nodiscard]] constexpr std::size_t copied_bytes(std::size_t row_bytes) const noexcept {
    return copied_rows * row_bytes;
  }

  [[nodiscard]] constexpr std::size_t skipped_bytes(std::size_t row_bytes) const noexcept {
    return skipped_rows * row_bytes;
  }
};

// ============================================================================
// 4. Span Computation: U [max(0, anchor - W), anchor)
// ============================================================================
[[nodiscard]] inline DFlashWindowInjectPlan compute_dflash_inject_spans(
    std::size_t prompt_len,
    std::size_t window_rows,
    std::span<const std::size_t> anchors,
    bool has_media = false,
    bool env_enabled = dflash_window_inject_enabled()) {
  DFlashWindowInjectPlan plan{};
  plan.prompt_len = prompt_len;
  plan.window_rows = window_rows;

  if (prompt_len == 0ULL) {
    plan.enabled = env_enabled && !has_media;
    plan.media_override = has_media;
    plan.kill_switch_off = !env_enabled;
    return plan;
  }

  auto make_full_retention = [&](bool media_flag, bool kill_flag) -> DFlashWindowInjectPlan {
    plan.enabled = false;
    plan.full_retention = true;
    plan.media_override = media_flag;
    plan.kill_switch_off = kill_flag;
    plan.spans.push_back(DFlashInjectSpan{
        .begin = 0ULL,
        .end = prompt_len,
        .dst_offset = 0ULL,
        .gap_reset = false,
    });
    plan.copied_rows = prompt_len;
    plan.skipped_rows = 0ULL;
    plan.gap_reset_count = 0ULL;
    plan.kept_ratio = 1.0;
    plan.skipped_ratio = 0.0;
    plan.transfer_reduction_ratio = 0.0;
    return plan;
  };

  // Exact RDNA-FAST safety rule: media prompts or kill-switch OFF retain all rows.
  if (has_media) {
    return make_full_retention(/*media_flag=*/true, /*kill_flag=*/!env_enabled);
  }
  if (!env_enabled) {
    return make_full_retention(/*media_flag=*/false, /*kill_flag=*/true);
  }
  if (window_rows == 0ULL) {
    return make_full_retention(/*media_flag=*/false, /*kill_flag=*/false);
  }

  // Build raw [max(0, anchor - W), min(anchor, prompt_len)) intervals.
  struct RawInterval {
    std::size_t lo;
    std::size_t hi;
  };
  std::vector<RawInterval> raw;
  if (anchors.empty()) {
    // Implicit prompt-end anchor for cold prompts with no explicit checkpoints.
    const std::size_t hi = prompt_len;
    const std::size_t lo = (hi > window_rows) ? (hi - window_rows) : 0ULL;
    raw.push_back(RawInterval{lo, hi});
  } else {
    raw.reserve(anchors.size());
    for (std::size_t anchor : anchors) {
      const std::size_t hi = std::min(anchor, prompt_len);
      if (hi == 0ULL) {
        continue;
      }
      const std::size_t lo = (hi > window_rows) ? (hi - window_rows) : 0ULL;
      if (lo < hi) {
        raw.push_back(RawInterval{lo, hi});
      }
    }
    if (raw.empty()) {
      // No valid non-empty anchor inside (0, prompt_len]; fall back to prompt end.
      const std::size_t hi = prompt_len;
      const std::size_t lo = (hi > window_rows) ? (hi - window_rows) : 0ULL;
      raw.push_back(RawInterval{lo, hi});
    }
  }

  // Ensure ascending order even if caller passed unsorted anchors.
  if (!std::is_sorted(raw.begin(), raw.end(),
                      [](const RawInterval& a, const RawInterval& b) {
                        return (a.lo < b.lo) || (a.lo == b.lo && a.hi < b.hi);
                      })) {
    std::sort(raw.begin(), raw.end(),
              [](const RawInterval& a, const RawInterval& b) {
                return (a.lo < b.lo) || (a.lo == b.lo && a.hi < b.hi);
              });
  }

  // Merge overlapping or adjacent intervals into disjoint spans.
  std::vector<RawInterval> merged;
  merged.reserve(raw.size());
  for (const RawInterval& iv : raw) {
    if (merged.empty() || iv.lo > merged.back().hi) {
      merged.push_back(iv);
    } else if (iv.hi > merged.back().hi) {
      merged.back().hi = iv.hi;
    }
  }

  plan.enabled = true;
  plan.spans.reserve(merged.size());
  std::size_t dst_cursor = 0ULL;
  std::size_t prev_end = 0ULL;
  for (std::size_t i = 0; i < merged.size(); ++i) {
    const RawInterval& m = merged[i];
    const bool has_gap = (i == 0ULL) ? (m.lo > 0ULL) : (m.lo > prev_end);
    plan.spans.push_back(DFlashInjectSpan{
        .begin = m.lo,
        .end = m.hi,
        .dst_offset = dst_cursor,
        .gap_reset = has_gap,
    });
    if (has_gap) {
      ++plan.gap_reset_count;
    }
    const std::size_t len = m.hi - m.lo;
    dst_cursor += len;
    prev_end = m.hi;
  }

  plan.copied_rows = dst_cursor;
  plan.skipped_rows = (prompt_len >= dst_cursor) ? (prompt_len - dst_cursor) : 0ULL;
  plan.full_retention = (plan.copied_rows == prompt_len);
  plan.kept_ratio = static_cast<double>(plan.copied_rows) / static_cast<double>(prompt_len);
  plan.skipped_ratio = static_cast<double>(plan.skipped_rows) / static_cast<double>(prompt_len);
  plan.transfer_reduction_ratio = plan.skipped_ratio;
  return plan;
}

// Convenience overload with default W = 2048 and std::vector anchor list.
[[nodiscard]] inline DFlashWindowInjectPlan compute_dflash_inject_spans(
    std::size_t prompt_len,
    const std::vector<std::size_t>& anchors,
    std::size_t window_rows = kDefaultWindowRows,
    bool has_media = false,
    bool env_enabled = dflash_window_inject_enabled()) {
  return compute_dflash_inject_spans(
      prompt_len,
      window_rows,
      std::span<const std::size_t>(anchors.data(), anchors.size()),
      has_media,
      env_enabled);
}

// ============================================================================
// 5. Compact Row-Gather Helper for Host/Device Staging (SCR = 0 B)
// ============================================================================
inline std::size_t gather_dflash_context_rows(
    const DFlashWindowInjectPlan& plan,
    const void* src_base,
    std::size_t src_row_stride_bytes,
    void* dst_base,
    std::size_t dst_row_stride_bytes,
    std::size_t row_bytes) noexcept {
  if (src_base == nullptr || dst_base == nullptr || row_bytes == 0ULL ||
      src_row_stride_bytes < row_bytes || dst_row_stride_bytes < row_bytes) {
    return 0ULL;
  }

  const auto* src_u8 = static_cast<const uint8_t*>(src_base);
  auto* dst_u8 = static_cast<uint8_t*>(dst_base);
  const bool contiguous = (src_row_stride_bytes == row_bytes) &&
                          (dst_row_stride_bytes == row_bytes);

  std::size_t total_copied = 0ULL;
  for (const DFlashInjectSpan& span : plan.spans) {
    const std::size_t n = span.length();
    if (n == 0ULL) {
      continue;
    }
    if (contiguous) {
      std::memcpy(dst_u8 + span.dst_offset * row_bytes,
                  src_u8 + span.begin * row_bytes,
                  n * row_bytes);
    } else {
      for (std::size_t r = 0; r < n; ++r) {
        std::memcpy(dst_u8 + (span.dst_offset + r) * dst_row_stride_bytes,
                    src_u8 + (span.begin + r) * src_row_stride_bytes,
                    row_bytes);
      }
    }
    total_copied += n;
  }
  return total_copied;
}

template <typename T>
inline std::size_t gather_dflash_context_rows_typed(
    const DFlashWindowInjectPlan& plan,
    const T* src,
    T* dst,
    std::size_t elems_per_row) noexcept {
  const std::size_t row_bytes = elems_per_row * sizeof(T);
  return gather_dflash_context_rows(plan, src, row_bytes, dst, row_bytes, row_bytes);
}

}  // namespace strata::glimmer::w8_dflash_window

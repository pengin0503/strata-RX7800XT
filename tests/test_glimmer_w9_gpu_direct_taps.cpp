// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test for Track 2 (Wave 9 / Session 11 Part 23):
//   glimmer_w9_gpu_direct_taps_gfx1101.hpp

#include "glimmer_w9_gpu_direct_taps_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace w9 = strata::glimmer::w9_gpu_direct_taps;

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

static void test_header_invariants_audit() {
  static_assert(w9::kWaveSize == 32U);
  static_assert(w9::kNumCus == 60U);
  static_assert(w9::kNumTapGroups == 5ULL);
  static_assert(w9::kMaxCommittedRows == 16ULL);
  static_assert(w9::kAnchorRows == 1ULL);
  static_assert(w9::kScratchBytes == 0ULL);
  static_assert(w9::kLdsBytes == 0ULL);
  static_assert(w9::kHostReadbackBytes == 0ULL);
  static_assert(w9::kUsesForbiddenDot4I8 == 0U);
  static_assert(w9::kUsesStaticScratchPtr == 0U);

  check(w9::kScratchBytes == 0ULL, "SCR must be 0 B");
  check(w9::kLdsBytes == 0ULL, "LDS must be 0 B");
  check(w9::kHostReadbackBytes == 0ULL, "Default host_readback_bytes must be 0 B");

  const std::string hdr_path =
      "engine/src/glimmer/hip/glimmer_w9_gpu_direct_taps_gfx1101.hpp";
  std::ifstream ifs(hdr_path);
  check(ifs.is_open(), "Open W9 GPU-direct taps header for forbidden-pattern audit");
  if (ifs.is_open()) {
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();
    const std::string bad_dot4 = std::string("v_dot4_") + "i32_i8";
    const std::string bad_mask = std::string("s_sign_") + "mask[16]";
    const std::string bad_scr = std::string("static float* ") + "s_scratch";
    check(src.find(bad_dot4) == std::string::npos, "No forbidden signed-only dot4 opcode");
    check(src.find(bad_mask) == std::string::npos, "No forbidden s_sign_mask[16]");
    check(src.find(bad_scr) == std::string::npos, "No forbidden static scratch pointer");
    check(src.find("buffer_gl0_inv") != std::string::npos, "Contains gfx1101 buffer_gl0_inv guard");
    check(src.find("v_perm_b32") != std::string::npos, "Contains gfx1101 v_perm_b32 guard");
  }
}

static void run_gather_parity_case(
    uint32_t n_committed,
    std::size_t hidden,
    std::size_t row_stride,
    std::size_t ring_capacity,
    const char* label) {
  std::array<std::vector<uint16_t>, w9::kNumTapGroups> arenas;
  w9::TargetTapArenaBinding binding{};
  binding.row_stride_elems = row_stride;
  binding.hidden = hidden;
  binding.ring_capacity = ring_capacity;
  binding.n_committed = n_committed;
  binding.host_readback_bytes = 0ULL;

  for (std::size_t g = 0; g < w9::kNumTapGroups; ++g) {
    arenas[g].resize(ring_capacity * row_stride);
    for (std::size_t r = 0; r < ring_capacity; ++r) {
      for (std::size_t c = 0; c < row_stride; ++c) {
        const uint32_t pat =
            static_cast<uint32_t>((g * 131U) + (r * 977U) + (c * 17U) + 13U);
        arenas[g][r * row_stride + c] = static_cast<uint16_t>(pat & 0xFFFFU);
      }
    }
    binding.tap_ptrs[g] = arenas[g].data();
  }

  for (uint32_t r = 0; r < n_committed; ++r) {
    // Include ring-buffer wrap-around indices when r grows.
    binding.committed_indices[r] =
        static_cast<uint32_t>((ring_capacity - 3ULL + r * 5ULL) % (ring_capacity * 2ULL));
  }

  check(binding.is_valid(), label);

  // Anchor embedding buffer (16+ rows); pick row 7 as anchor.
  constexpr std::size_t kEmbedRows = 20ULL;
  constexpr std::size_t kAnchorIdx = 7ULL;
  std::vector<uint16_t> embed_src(kEmbedRows * hidden);
  for (std::size_t r = 0; r < kEmbedRows; ++r) {
    for (std::size_t c = 0; c < hidden; ++c) {
      embed_src[r * hidden + c] = static_cast<uint16_t>((r * 251U + c * 31U) & 0xFFFFU);
    }
  }
  std::vector<uint16_t> anchor_dst(hidden, 0xDEADU);

  std::vector<uint16_t> got(binding.output_elems(), 0xBEEFU);
  std::vector<uint16_t> ref(binding.output_elems(), 0xCAFEU);

  set_env_var(w9::kEnvVar, nullptr);
  const auto stats = w9::glimmer_gpu_direct_gather_taps_w9(
      binding, got.data(), embed_src.data(), anchor_dst.data(), kAnchorIdx);
  const std::size_t legacy_bytes =
      w9::reference_host_interleave_gather_taps(binding, ref.data());

  bool bit_exact = (got == ref);
  check(bit_exact, "Bit-exact gather parity vs host-interleaved reference");

  bool anchor_exact = true;
  for (std::size_t c = 0; c < hidden; ++c) {
    if (anchor_dst[c] != embed_src[kAnchorIdx * hidden + c]) {
      anchor_exact = false;
      break;
    }
  }
  check(anchor_exact, "Anchor-only embedding copy matches target row bit-exactly");

  const std::size_t expected_feature_bytes =
      static_cast<std::size_t>(n_committed) * w9::kNumTapGroups * hidden * sizeof(uint16_t);
  check(binding.host_readback_bytes == 0ULL, "Binding host_readback_bytes == 0");
  check(stats.gpu_direct_active, "GPU-direct active by default");
  check(stats.host_readback_bytes == 0ULL, "Stats host_readback_bytes == 0");
  check(stats.gpu_direct_bytes_copied == expected_feature_bytes,
        "GPU-direct bytes copied matches n_committed * 5 * hidden * 2");
  check(stats.legacy_host_bounce_bytes == legacy_bytes,
        "Legacy host bounce matches 2 * feature_bytes");
  check(stats.pcie_bytes_saved == legacy_bytes,
        "PCIe bytes saved equals full legacy bounce");
  check(std::fabs(stats.pcie_reduction_ratio() - 1.0) < 1e-9,
        "PCIe host-bounce reduction ratio == 1.0 (100%)");
  check(stats.anchor_rows_copied == 1ULL, "Anchor-only copy copies exactly 1 row");
  check(std::fabs(stats.anchor_input_reduction_factor() - 16.0) < 1e-9,
        "Anchor-only input copy reduction == 16x");
  check(std::fabs(stats.anchor_total_row_reduction_factor() - 32.0) < 1e-9,
        "Anchor-only total row reduction (16 in + 16 feat -> 1) == 32x");

  std::printf("[METRIC] %s: n=%u hidden=%zu direct=%zu B legacy_bounce=%zu B saved=%zu B "
              "host_readback=%zu B anchor_rows=%zu (%.0fx in / %.0fx total)\n",
              label, n_committed, hidden, stats.gpu_direct_bytes_copied,
              stats.legacy_host_bounce_bytes, stats.pcie_bytes_saved,
              stats.host_readback_bytes, stats.anchor_rows_copied,
              stats.anchor_input_reduction_factor(),
              stats.anchor_total_row_reduction_factor());
}

static void test_gather_parity_all_sizes() {
  // Vectorized aligned sizes (hidden multiple of 8 uint16_t = 16 B)
  run_gather_parity_case(1U, 2048ULL, 2048ULL, 32ULL, "n1_h2048_aligned");
  run_gather_parity_case(5U, 2048ULL, 2048ULL, 32ULL, "n5_h2048_aligned");
  run_gather_parity_case(16U, 2048ULL, 2048ULL, 32ULL, "n16_h2048_aligned");

  // Strided arena + scalar tail (hidden not multiple of 8)
  run_gather_parity_case(5U, 37ULL, 48ULL, 24ULL, "n5_h37_strided_tail");
}

static void test_kill_switch_and_env_default() {
  set_env_var(w9::kEnvVar, nullptr);
  check(w9::gpu_direct_taps_enabled(), "Env switch defaults ON when unset");

  set_env_var(w9::kEnvVar, "1");
  check(w9::gpu_direct_taps_enabled(), "Env switch ON when '1'");

  set_env_var(w9::kEnvVar, "0");
  check(!w9::gpu_direct_taps_enabled(), "Env switch OFF when '0'");

  const std::size_t hidden = 64ULL;
  const uint32_t n_committed = 16U;
  std::array<std::vector<uint16_t>, w9::kNumTapGroups> arenas;
  w9::TargetTapArenaBinding binding{};
  binding.row_stride_elems = hidden;
  binding.hidden = hidden;
  binding.ring_capacity = 32ULL;
  binding.n_committed = n_committed;
  for (std::size_t g = 0; g < w9::kNumTapGroups; ++g) {
    arenas[g].assign(32ULL * hidden, static_cast<uint16_t>(g + 1U));
    binding.tap_ptrs[g] = arenas[g].data();
  }
  for (uint32_t r = 0; r < n_committed; ++r) {
    binding.committed_indices[r] = r;
  }

  std::vector<uint16_t> dst(binding.output_elems(), 0U);
  const auto off_stats = w9::glimmer_gpu_direct_gather_taps_w9(binding, dst.data());
  const std::size_t expected_bounce =
      2ULL * n_committed * w9::kNumTapGroups * hidden * sizeof(uint16_t);
  check(!off_stats.gpu_direct_active, "Kill-switch reports gpu_direct_active = false");
  check(off_stats.host_readback_bytes == expected_bounce,
        "Kill-switch reports full legacy host bounce bytes");
  check(off_stats.pcie_bytes_saved == 0ULL,
        "Kill-switch reports 0 B PCIe saved");

  set_env_var(w9::kEnvVar, nullptr);
  check(w9::gpu_direct_taps_enabled(), "Env switch restored to default ON");
}

int main() {
  test_header_invariants_audit();
  test_gather_parity_all_sizes();
  test_kill_switch_and_env_default();

  std::printf("SUMMARY: %d passed, %d failed\n", g_passed, g_failed);
  return (g_failed == 0) ? 0 : 1;
}

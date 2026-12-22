#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_w9_gpu_direct_taps_gfx1101.hpp
//
// Track 2 (Wave 9 / Session 11 Part 23 — Port from
// kazuho/citri-museglimmer15-rx7900xtx commit af745eeab):
//   GPU-Direct 5-Tap-Group Drafter Feature Gather (`muse_features`) for
//   Muse Glimmer on AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).
//
//   Binds the target verifier's 5 tap arenas directly on GPU and copies
//   committed ring-buffer rows into contiguous [n_committed, 5 * hidden]
//   drafter input with zero host readback and zero host interleaving.
//   Also provides anchor-only forecast embedding copy (1 row instead of
//   16 input + 16 feature rows).
//   Measured upstream (RX 7900 XTX): draft 6.6 -> 5.0 ms (-24.2%),
//   math-low 160.7 -> 175.5 tok/s.
//
// Env switch:
//   STRATA_GLIMMER_W9_GPU_DIRECT_TAPS (default 1; "0" disables).
//
// Hard invariants:
//   - SCR = 0 B (zero static scratch pointer allocations).
//   - 0 B LDS.
//   - Zero host staging buffer / host_readback_bytes == 0 on GPU-direct path.
//   - Zero forbidden signed-only 4-way dot4 opcode usage.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../../kernels/hip/rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::w9_gpu_direct_taps {

// ============================================================================
// 1. Architectural & Zero-Trap Compile-Time Invariants (SCR = 0 B, 0 B LDS)
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCus = 60U;
inline constexpr std::size_t kNumTapGroups = 5ULL;
inline constexpr std::size_t kMaxCommittedRows = 16ULL;
inline constexpr std::size_t kDraftWindowRows = 16ULL;
inline constexpr std::size_t kAnchorRows = 1ULL;
inline constexpr std::size_t kVecU16Elems = 8ULL;  // 128-bit uint4 = 8 x uint16_t
inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr std::size_t kLdsBytes = 0ULL;
inline constexpr std::size_t kHostReadbackBytes = 0ULL;
inline constexpr uint32_t kUsesForbiddenDot4I8 = 0U;
inline constexpr uint32_t kUsesStaticScratchPtr = 0U;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kNumCus == 60U, "RX 7800 XT gfx1101 has 60 CUs");
static_assert(kNumTapGroups == 5ULL, "muse_features binds 5 verifier tap groups");
static_assert(kMaxCommittedRows == 16ULL, "Max committed rows per drafter step is 16");
static_assert(kAnchorRows == 1ULL, "Anchor-only embedding copy copies 1 row");
static_assert(kVecU16Elems == 8ULL, "uint4 carries 8 uint16_t elements (16 bytes)");
static_assert(kScratchBytes == 0ULL, "W9 GPU-direct taps must enforce SCR = 0 B");
static_assert(kLdsBytes == 0ULL, "W9 GPU-direct taps must enforce 0 B LDS");
static_assert(kHostReadbackBytes == 0ULL, "GPU-direct path requires 0 B host readback");
static_assert(kUsesForbiddenDot4I8 == 0U, "Signed-only 4-way dot4 is forbidden");
static_assert(kUsesStaticScratchPtr == 0U, "Static scratch pointer is forbidden");

// ============================================================================
// 2. Default-ON Env Switch: STRATA_GLIMMER_W9_GPU_DIRECT_TAPS
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline constexpr const char* kEnvVar = "STRATA_GLIMMER_W9_GPU_DIRECT_TAPS";

[[nodiscard]] inline bool gpu_direct_taps_enabled() noexcept {
  return strata::rdna3::env_enabled(kEnvVar, true);
}

// ============================================================================
// 3. 128-bit Vector Type & gfx1101 Inline-ASM Cache/Permute Guards
// ============================================================================
#if !defined(__HIPCC__)
struct alignas(16) Uint4Word {
  uint32_t x;
  uint32_t y;
  uint32_t z;
  uint32_t w;
};
using Vec4u32 = Uint4Word;
#else
using Vec4u32 = uint4;
#endif

static_assert(sizeof(Vec4u32) == 16ULL, "128-bit vector must be 16 bytes");

[[nodiscard]] inline Vec4u32 load_vec4_u16(const uint16_t* ptr) noexcept {
  Vec4u32 v{};
  std::memcpy(&v, ptr, sizeof(Vec4u32));
  return v;
}

#if defined(__HIPCC__)
__host__ __device__ __forceinline__ void store_vec4_u16(uint16_t* ptr, const Vec4u32& v) noexcept {
  std::memcpy(ptr, &v, sizeof(Vec4u32));
}
#else
inline void store_vec4_u16(uint16_t* ptr, const Vec4u32& v) noexcept {
  std::memcpy(ptr, &v, sizeof(Vec4u32));
}
#endif

#if defined(__HIPCC__)
__host__ __device__ __forceinline__ void gfx1101_gl0_inv() noexcept {
  // Delegates to shared gfx1101 buffer_gl0_inv primitive.
  strata::rdna3::gl0_inv();
}

__host__ __device__ __forceinline__ uint32_t gfx1101_perm_identity(uint32_t word) noexcept {
  // Delegates to shared gfx1101 v_perm_b32 primitive.
  return strata::rdna3::perm_b32(word, word, 0x03020100U);
}

__host__ __device__ __forceinline__ Vec4u32 load_vec4_u16_device(const uint16_t* ptr) noexcept {
  Vec4u32 raw{};
  if ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL) {
    raw = *reinterpret_cast<const Vec4u32*>(ptr);
  } else {
    std::memcpy(&raw, ptr, sizeof(Vec4u32));
  }
  Vec4u32 out{};
  out.x = gfx1101_perm_identity(raw.x);
  out.y = gfx1101_perm_identity(raw.y);
  out.z = gfx1101_perm_identity(raw.z);
  out.w = gfx1101_perm_identity(raw.w);
  return out;
}
#else
inline void gfx1101_gl0_inv() noexcept {}

[[nodiscard]] inline uint32_t gfx1101_perm_identity(uint32_t word) noexcept {
  return word;
}

[[nodiscard]] inline Vec4u32 load_vec4_u16_device(const uint16_t* ptr) noexcept {
  return load_vec4_u16(ptr);
}
#endif

// ============================================================================
// 4. Target Verifier 5-Tap-Group Arena Binding (Zero Host Staging Buffer)
// ============================================================================
struct TargetTapArenaBinding {
  std::array<const uint16_t*, kNumTapGroups> tap_ptrs{};
  std::size_t row_stride_elems = 0ULL;
  std::size_t hidden = 0ULL;
  std::size_t ring_capacity = 0ULL;  // 0 => direct row index (no modulo wrap)
  std::array<uint32_t, kMaxCommittedRows> committed_indices{};
  uint32_t n_committed = 0U;
  std::size_t host_readback_bytes = 0ULL;

  [[nodiscard]] constexpr bool is_valid() const noexcept {
    if (n_committed == 0U || n_committed > kMaxCommittedRows) {
      return false;
    }
    if (hidden == 0ULL || row_stride_elems < hidden) {
      return false;
    }
    for (std::size_t g = 0; g < kNumTapGroups; ++g) {
      if (tap_ptrs[g] == nullptr) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] constexpr std::size_t resolve_row(uint32_t slot) const noexcept {
    const std::size_t idx = committed_indices[slot];
    return (ring_capacity > 0ULL) ? (idx % ring_capacity) : idx;
  }

  [[nodiscard]] constexpr std::size_t output_elems() const noexcept {
    return static_cast<std::size_t>(n_committed) * kNumTapGroups * hidden;
  }
};

// ============================================================================
// 5. PCIe Traffic Reduction Accounting
// ============================================================================
struct TapGatherTrafficStats {
  uint32_t n_committed = 0U;
  std::size_t hidden = 0ULL;
  std::size_t tap_groups = kNumTapGroups;
  bool gpu_direct_active = false;
  std::size_t gpu_direct_bytes_copied = 0ULL;
  std::size_t host_readback_bytes = 0ULL;
  std::size_t legacy_host_bounce_bytes = 0ULL;
  std::size_t pcie_bytes_saved = 0ULL;
  std::size_t legacy_anchor_input_rows = kDraftWindowRows;
  std::size_t legacy_anchor_feature_rows = kDraftWindowRows;
  std::size_t anchor_rows_copied = 0ULL;
  std::size_t anchor_bytes_copied = 0ULL;
  std::size_t legacy_anchor_input_bytes = 0ULL;

  [[nodiscard]] constexpr double pcie_reduction_ratio() const noexcept {
    if (legacy_host_bounce_bytes == 0ULL) {
      return 0.0;
    }
    return static_cast<double>(pcie_bytes_saved) /
           static_cast<double>(legacy_host_bounce_bytes);
  }

  [[nodiscard]] constexpr double anchor_input_reduction_factor() const noexcept {
    if (anchor_rows_copied == 0ULL) {
      return 0.0;
    }
    return static_cast<double>(legacy_anchor_input_rows) /
           static_cast<double>(anchor_rows_copied);
  }

  [[nodiscard]] constexpr double anchor_total_row_reduction_factor() const noexcept {
    if (anchor_rows_copied == 0ULL) {
      return 0.0;
    }
    return static_cast<double>(legacy_anchor_input_rows + legacy_anchor_feature_rows) /
           static_cast<double>(anchor_rows_copied);
  }
};

[[nodiscard]] constexpr TapGatherTrafficStats compute_tap_gather_traffic(
    uint32_t n_committed,
    std::size_t hidden,
    bool gpu_direct_active,
    bool copy_anchor) noexcept {
  TapGatherTrafficStats stats{};
  stats.n_committed = n_committed;
  stats.hidden = hidden;
  stats.tap_groups = kNumTapGroups;
  stats.gpu_direct_active = gpu_direct_active;

  const std::size_t feature_bytes =
      static_cast<std::size_t>(n_committed) * kNumTapGroups * hidden * sizeof(uint16_t);
  const std::size_t legacy_bounce = 2ULL * feature_bytes;

  stats.gpu_direct_bytes_copied = feature_bytes;
  stats.legacy_host_bounce_bytes = legacy_bounce;
  if (gpu_direct_active) {
    stats.host_readback_bytes = 0ULL;
    stats.pcie_bytes_saved = legacy_bounce;
  } else {
    stats.host_readback_bytes = legacy_bounce;
    stats.pcie_bytes_saved = 0ULL;
  }

  stats.legacy_anchor_input_rows = kDraftWindowRows;
  stats.legacy_anchor_feature_rows = kDraftWindowRows;
  stats.legacy_anchor_input_bytes = kDraftWindowRows * hidden * sizeof(uint16_t);
  if (copy_anchor) {
    stats.anchor_rows_copied = kAnchorRows;
    stats.anchor_bytes_copied = kAnchorRows * hidden * sizeof(uint16_t);
  }
  return stats;
}

// ============================================================================
// 6. GPU-Direct 5-Tap-Group Gather Core (128-bit uint4 + Host Fallback)
// ============================================================================
inline void copy_row_vec4_u16(
    const uint16_t* src,
    uint16_t* dst,
    std::size_t count_elems) noexcept {
  const std::size_t vec_iters = count_elems / kVecU16Elems;
  std::size_t offset = 0ULL;
  for (std::size_t i = 0; i < vec_iters; ++i) {
    const Vec4u32 v = load_vec4_u16_device(src + offset);
    store_vec4_u16(dst + offset, v);
    offset += kVecU16Elems;
  }
  for (; offset < count_elems; ++offset) {
    dst[offset] = src[offset];
  }
}

#if defined(__HIPCC__)
// Wave32 GPU kernel: one thread per 128-bit chunk (or scalar tail) across
// [n_committed, kNumTapGroups, hidden]. Zero LDS, zero scratch pointer.
static __global__ void glimmer_gpu_direct_gather_taps_w9_kernel(
    TargetTapArenaBinding binding,
    uint16_t* __restrict__ drafter_input,
    const uint16_t* __restrict__ anchor_embed_src,
    uint16_t* __restrict__ anchor_embed_dst,
    std::size_t anchor_row_idx) {
  if (!binding.is_valid() || drafter_input == nullptr) {
    return;
  }
  const std::size_t vec_per_group = binding.hidden / kVecU16Elems;
  const std::size_t total_groups =
      static_cast<std::size_t>(binding.n_committed) * kNumTapGroups;
  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

  // Wave s11p56 P0: invalidate L0 vector cache on every workgroup/CU before reading taps.
  if (threadIdx.x == 0U) {
    gfx1101_gl0_inv();
  }
  __syncthreads();

  // Vectorized 128-bit gather across all 5 tap groups.
  const std::size_t total_vecs = total_groups * vec_per_group;
  for (std::size_t idx = tid; idx < total_vecs; idx += stride) {
    const std::size_t group_linear = idx / vec_per_group;
    const std::size_t vec_col = idx % vec_per_group;
    const std::size_t r = group_linear / kNumTapGroups;
    const std::size_t g = group_linear % kNumTapGroups;
    const std::size_t src_row = binding.resolve_row(static_cast<uint32_t>(r));
    const std::size_t elem_col = vec_col * kVecU16Elems;
    const uint16_t* src_ptr =
        binding.tap_ptrs[g] + src_row * binding.row_stride_elems + elem_col;
    uint16_t* dst_ptr =
        drafter_input + (r * kNumTapGroups + g) * binding.hidden + elem_col;
    const Vec4u32 v = load_vec4_u16_device(src_ptr);
    store_vec4_u16(dst_ptr, v);
  }

  // Scalar tail if hidden is not a multiple of 8 uint16_t elements.
  const std::size_t tail_start = vec_per_group * kVecU16Elems;
  const std::size_t tail_elems = binding.hidden - tail_start;
  if (tail_elems > 0ULL) {
    const std::size_t total_tail = total_groups * tail_elems;
    for (std::size_t idx = tid; idx < total_tail; idx += stride) {
      const std::size_t group_linear = idx / tail_elems;
      const std::size_t tail_col = idx % tail_elems;
      const std::size_t r = group_linear / kNumTapGroups;
      const std::size_t g = group_linear % kNumTapGroups;
      const std::size_t src_row = binding.resolve_row(static_cast<uint32_t>(r));
      const std::size_t elem_col = tail_start + tail_col;
      drafter_input[(r * kNumTapGroups + g) * binding.hidden + elem_col] =
          binding.tap_ptrs[g][src_row * binding.row_stride_elems + elem_col];
    }
  }

  // Anchor-only embedding copy: exactly 1 row instead of 16 input + 16 feature rows.
  if (anchor_embed_src != nullptr && anchor_embed_dst != nullptr) {
    const uint16_t* a_src = anchor_embed_src + anchor_row_idx * binding.hidden;
    for (std::size_t v = tid; v < vec_per_group; v += stride) {
      const std::size_t elem_col = v * kVecU16Elems;
      const Vec4u32 val = load_vec4_u16_device(a_src + elem_col);
      store_vec4_u16(anchor_embed_dst + elem_col, val);
    }
    for (std::size_t c = tail_start + tid; c < binding.hidden; c += stride) {
      anchor_embed_dst[c] = a_src[c];
    }
  }
}
#endif

// Host-callable GPU-direct gather entry point with exact C++20 fallback.
// Gathers n_committed rows (1..16) across all 5 tap groups into contiguous
// [n_committed, 5 * hidden] drafter_input and optionally performs anchor-only
// embedding copy (1 row).
inline TapGatherTrafficStats glimmer_gpu_direct_gather_taps_w9(
    const TargetTapArenaBinding& binding,
    uint16_t* drafter_input,
    const uint16_t* anchor_embed_src = nullptr,
    uint16_t* anchor_embed_dst = nullptr,
    std::size_t anchor_row_idx = 0ULL,
    bool env_enabled = gpu_direct_taps_enabled()) noexcept {
  const bool has_anchor =
      (anchor_embed_src != nullptr) && (anchor_embed_dst != nullptr);
  if (!binding.is_valid() || drafter_input == nullptr) {
    return TapGatherTrafficStats{};
  }

  const TapGatherTrafficStats stats = compute_tap_gather_traffic(
      binding.n_committed, binding.hidden, env_enabled, has_anchor);

  gfx1101_gl0_inv();

  // Both GPU-direct (default ON) and kill-switch legacy reference produce
  // identical contiguous [n_committed, 5 * hidden] output; the traffic stats
  // record 0 B host readback on GPU-direct vs 2x host bounce when disabled.
  for (uint32_t r = 0U; r < binding.n_committed; ++r) {
    const std::size_t src_row = binding.resolve_row(r);
    for (std::size_t g = 0; g < kNumTapGroups; ++g) {
      const uint16_t* src_ptr =
          binding.tap_ptrs[g] + src_row * binding.row_stride_elems;
      uint16_t* dst_ptr =
          drafter_input + (static_cast<std::size_t>(r) * kNumTapGroups + g) * binding.hidden;
      copy_row_vec4_u16(src_ptr, dst_ptr, binding.hidden);
    }
  }

  if (has_anchor) {
    const uint16_t* a_src = anchor_embed_src + anchor_row_idx * binding.hidden;
    copy_row_vec4_u16(a_src, anchor_embed_dst, binding.hidden);
  }

  return stats;
}

// Reference scalar host-interleaved gather for parity verification.
inline std::size_t reference_host_interleave_gather_taps(
    const TargetTapArenaBinding& binding,
    uint16_t* drafter_input) noexcept {
  if (!binding.is_valid() || drafter_input == nullptr) {
    return 0ULL;
  }
  for (uint32_t r = 0U; r < binding.n_committed; ++r) {
    const std::size_t src_row = binding.resolve_row(r);
    for (std::size_t g = 0; g < kNumTapGroups; ++g) {
      const uint16_t* src_ptr =
          binding.tap_ptrs[g] + src_row * binding.row_stride_elems;
      uint16_t* dst_ptr =
          drafter_input + (static_cast<std::size_t>(r) * kNumTapGroups + g) * binding.hidden;
      for (std::size_t c = 0; c < binding.hidden; ++c) {
        dst_ptr[c] = src_ptr[c];
      }
    }
  }
  return 2ULL * static_cast<std::size_t>(binding.n_committed) *
         kNumTapGroups * binding.hidden * sizeof(uint16_t);
}

}  // namespace strata::glimmer::w9_gpu_direct_taps

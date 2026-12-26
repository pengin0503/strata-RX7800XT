#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_df2_int4_dispatch_gfx1101.hpp
//
// Track 4: Glimmer DFlash-2 INT4-G16 & TopK16 Dispatch Wiring + VGPR/LDS
// Occupancy Audit (RX 7800 XT gfx1101, Wave32, ROCm 10.2).
//
// Design guarantees:
//   - Caller-owned 48 KiB (49,152 B), 256 B-aligned Df2Int4G16Scratch arena;
//     zero heap/device allocation during CUDA/HIP graph capture.
//   - Opt-in runtime selector STRATA_GLIMMER_DF2_INT4_G16=0|1 (default: 0).
//   - Exact TopK16 chunk -> K_CHUNKS / kPerThread mapping matching
//     df2_topk16_part_kernel<8|13|16> for V <= 262,144.
//   - Compile-time static_assert occupancy checks using rdna3_vgpr_audit.hpp
//     (gfx1101 granule=16, <= 64 VGPR, SCR = 0 B, <= 8 KiB LDS -> >= 7 WGs/CU).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../rdna3_vgpr_audit.hpp"

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::df2_hip {

// --- TopK16 Partitioning Constants (matches glimmer_dflash2_gfx1101.hip) ---
inline constexpr int kDf2TopKParts = 64;
inline constexpr int kDf2TopKChunkMax = 4096;
inline constexpr int kDf2TopKMaxVocab = kDf2TopKParts * kDf2TopKChunkMax;  // 262,144
inline constexpr int kDf2TopKChunkTier8 = 2048;   // V <= 131,072 -> kPerThread = 8
inline constexpr int kDf2TopKChunkTier13 = 3328;  // V <= 212,992 -> kPerThread = 13

// Double-buffered 8-wave reduction LDS footprints (matches glimmer_dflash2_gfx1101.hip).
inline constexpr int32_t kDf2TopKPartLdsBytes = 2 * 8 * (4 + 4);       // 128 B
inline constexpr int32_t kDf2TopKMergeLdsBytes = 2 * 8 * (4 + 4 + 4);  // 192 B

// --- INT4-G16 Scratch Layout Constants (48 KiB, 256 B aligned) ---
inline constexpr int kDf2Int4DefaultNIn = 4096;
inline constexpr int kDf2Int4DefaultMaxBatch = 8;
inline constexpr std::size_t kDf2Int4ScratchAlignBytes = 256ULL;
inline constexpr std::size_t kDf2Int4ExpectedScratchBytes = 48ULL * 1024ULL;  // 49,152 B

// Host-side constexpr scratch sizing (identical formula to glimmer_dflash2_gfx1101.hpp).
inline constexpr std::size_t df2_dispatch_align256(std::size_t n) noexcept {
  return (n + 255ULL) & ~std::size_t{255};
}

inline constexpr std::size_t df2_dispatch_int4_g16_xq_bytes(int n_in, int max_batch) noexcept {
  const std::size_t slots =
      static_cast<std::size_t>(n_in / 16) * static_cast<std::size_t>(max_batch);
  return df2_dispatch_align256(slots * 4ULL * sizeof(int32_t));
}

inline constexpr std::size_t df2_dispatch_int4_g16_xsum_bytes(int n_in, int max_batch) noexcept {
  const std::size_t slots =
      static_cast<std::size_t>(n_in / 16) * static_cast<std::size_t>(max_batch);
  return df2_dispatch_align256(slots * sizeof(int32_t));
}

inline constexpr std::size_t df2_dispatch_int4_g16_sx_bytes(int n_in, int max_batch) noexcept {
  const std::size_t slots =
      static_cast<std::size_t>(n_in / 16) * static_cast<std::size_t>(max_batch);
  return df2_dispatch_align256(slots * sizeof(float));
}

inline constexpr std::size_t df2_dispatch_int4_g16_scratch_bytes(
    int n_in, int max_batch) noexcept {
  return df2_dispatch_int4_g16_xq_bytes(n_in, max_batch) +
         df2_dispatch_int4_g16_xsum_bytes(n_in, max_batch) +
         df2_dispatch_int4_g16_sx_bytes(n_in, max_batch);
}

static_assert(
    df2_dispatch_int4_g16_xq_bytes(kDf2Int4DefaultNIn, kDf2Int4DefaultMaxBatch) == 32768ULL,
    "INT4-G16 d_xq slice must be 32 KiB for n_in=4096, max_batch=8");
static_assert(
    df2_dispatch_int4_g16_xsum_bytes(kDf2Int4DefaultNIn, kDf2Int4DefaultMaxBatch) == 8192ULL,
    "INT4-G16 d_xsum slice must be 8 KiB for n_in=4096, max_batch=8");
static_assert(
    df2_dispatch_int4_g16_sx_bytes(kDf2Int4DefaultNIn, kDf2Int4DefaultMaxBatch) == 8192ULL,
    "INT4-G16 d_sx slice must be 8 KiB for n_in=4096, max_batch=8");
static_assert(
    df2_dispatch_int4_g16_scratch_bytes(kDf2Int4DefaultNIn, kDf2Int4DefaultMaxBatch) ==
        kDf2Int4ExpectedScratchBytes,
    "INT4-G16 total scratch must be exactly 48 KiB (49,152 B) for n_in=4096, max_batch=8");
static_assert(
    (kDf2Int4ExpectedScratchBytes % kDf2Int4ScratchAlignBytes) == 0ULL,
    "INT4-G16 scratch size must be a multiple of 256 B");

// --- Host-accessible mirror of Df2Int4G16Scratch when STRATA_ENABLE_HIP is off ---
#ifndef STRATA_ENABLE_HIP
struct Df2Int4G16Scratch {
  int32_t* d_xq = nullptr;
  int32_t* d_xsum = nullptr;
  float* d_sx = nullptr;
  int max_n_in = 0;
  int max_batch = 0;

  [[nodiscard]] bool valid(int n_in, int n_batch) const noexcept {
    return d_xq != nullptr && d_xsum != nullptr && d_sx != nullptr &&
           n_in > 0 && n_in <= max_n_in && n_batch > 0 && n_batch <= max_batch &&
           ((reinterpret_cast<std::uintptr_t>(d_xq) & 255ULL) == 0ULL) &&
           ((reinterpret_cast<std::uintptr_t>(d_xsum) & 255ULL) == 0ULL) &&
           ((reinterpret_cast<std::uintptr_t>(d_sx) & 255ULL) == 0ULL);
  }

  static Df2Int4G16Scratch from_arena(void* base_256b, int n_in, int max_batch) noexcept {
    Df2Int4G16Scratch s{};
    if (base_256b == nullptr || n_in <= 0 || max_batch <= 0) return s;
    auto* p = static_cast<uint8_t*>(base_256b);
    const std::size_t xq_b = df2_dispatch_int4_g16_xq_bytes(n_in, max_batch);
    const std::size_t xsum_b = df2_dispatch_int4_g16_xsum_bytes(n_in, max_batch);
    s.d_xq = reinterpret_cast<int32_t*>(p);
    s.d_xsum = reinterpret_cast<int32_t*>(p + xq_b);
    s.d_sx = reinterpret_cast<float*>(p + xq_b + xsum_b);
    s.max_n_in = n_in;
    s.max_batch = max_batch;
    return s;
  }
};
#endif  // !STRATA_ENABLE_HIP

// --- Opt-in Env Selector: STRATA_GLIMMER_DF2_INT4_G16=0|1 ---
inline bool df2_int4_g16_parse_env(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') return false;
  return std::strcmp(val, "1") == 0 ||
         std::strcmp(val, "true") == 0 ||
         std::strcmp(val, "TRUE") == 0 ||
         std::strcmp(val, "yes") == 0 ||
         std::strcmp(val, "on") == 0;
}

inline bool df2_int4_g16_enabled() noexcept {
  static const bool s_enabled = df2_int4_g16_parse_env(std::getenv("STRATA_GLIMMER_DF2_INT4_G16"));
  return s_enabled;
}

// --- TopK16 Chunking & Kernel Specialization Selector ---
inline constexpr int df2_topk16_chunk(int vocab_size) noexcept {
  if (vocab_size <= 0) return 0;
  return (vocab_size + kDf2TopKParts - 1) / kDf2TopKParts;
}

// Returns 8, 13, or 16 matching df2_topk16_part_kernel<kPerThread>, or 0 if invalid.
inline constexpr int df2_topk16_k_per_thread(int vocab_size) noexcept {
  const int chunk = df2_topk16_chunk(vocab_size);
  if (chunk <= 0 || chunk > kDf2TopKChunkMax) return 0;
  if (chunk <= kDf2TopKChunkTier8) return 8;
  if (chunk <= kDf2TopKChunkTier13) return 13;
  return 16;
}

inline constexpr bool df2_topk16_validate(
    int vocab_size, int& out_chunk, int& out_k_per_thread) noexcept {
  const int chunk = df2_topk16_chunk(vocab_size);
  const int kpt = df2_topk16_k_per_thread(vocab_size);
  if (kpt == 0) {
    out_chunk = 0;
    out_k_per_thread = 0;
    return false;
  }
  out_chunk = chunk;
  out_k_per_thread = kpt;
  return true;
}

// --- RDNA3 (gfx1101, Wave32, granule=16) Occupancy Audit Bounds ---
inline constexpr int32_t kDf2Gfx1101MaxVgprs = 64;
inline constexpr int32_t kDf2Gfx1101MaxScratchBytes = 0;
inline constexpr int32_t kDf2Gfx1101MaxLdsBytes = 8192;    // 8 KiB budget
inline constexpr int32_t kDf2Gfx1101LdsPerCu = 65536;      // 64 KiB LDS per CU
inline constexpr int32_t kDf2Gfx1101SimdsPerCu = 2;        // 2 Wave32 SIMDs per CU
inline constexpr int32_t kDf2Gfx1101MinWgsPerCu = 7;

struct Df2OccupancyAudit {
  int32_t granule = -1;
  int32_t waves_per_simd = -1;
  int32_t wgs_by_vgpr = 0;
  int32_t wgs_by_lds = 0;
  int32_t wgs_per_cu = 0;
  bool zero_scratch = false;
  bool passes = false;
};

inline constexpr Df2OccupancyAudit df2_audit_gfx1101_occupancy(
    int32_t num_vgprs,
    int32_t lds_bytes,
    int32_t scratch_bytes,
    int32_t threads_per_wg) noexcept {
  Df2OccupancyAudit a{};
  a.granule = strata::glimmer::roofline::rdna_vgpr_granule("gfx1101");
  a.zero_scratch = (scratch_bytes == kDf2Gfx1101MaxScratchBytes);
  if (a.granule != 16 || !a.zero_scratch || num_vgprs <= 0 || num_vgprs > kDf2Gfx1101MaxVgprs ||
      lds_bytes < 0 || lds_bytes > kDf2Gfx1101MaxLdsBytes || threads_per_wg <= 0 ||
      (threads_per_wg % 32) != 0) {
    return a;
  }

  const auto advice = strata::glimmer::roofline::rdna_vgpr_audit("gfx1101", num_vgprs);
  a.waves_per_simd = advice.waves_per_simd;
  const int32_t waves_per_wg = threads_per_wg / 32;
  const int32_t max_waves_per_cu = a.waves_per_simd * kDf2Gfx1101SimdsPerCu;
  a.wgs_by_vgpr = max_waves_per_cu / waves_per_wg;
  a.wgs_by_lds = (lds_bytes == 0) ? a.wgs_by_vgpr : (kDf2Gfx1101LdsPerCu / lds_bytes);
  a.wgs_per_cu = (a.wgs_by_vgpr < a.wgs_by_lds) ? a.wgs_by_vgpr : a.wgs_by_lds;
  a.passes = (a.wgs_per_cu >= kDf2Gfx1101MinWgsPerCu);
  return a;
}

// Compile-time occupancy verification for Track 4 budget & TopK16 LDS bounds.
inline constexpr Df2OccupancyAudit kDf2Int4BudgetAudit =
    df2_audit_gfx1101_occupancy(64, 8192, 0, 128);
static_assert(kDf2Int4BudgetAudit.granule == 16, "gfx1101 VGPR granule must be 16");
static_assert(kDf2Int4BudgetAudit.zero_scratch, "INT4-G16 scratch bytes must be 0");
static_assert(kDf2Int4BudgetAudit.waves_per_simd == 16, "64 VGPRs on gfx1101 allows 16 waves/SIMD");
static_assert(kDf2Int4BudgetAudit.wgs_per_cu >= kDf2Gfx1101MinWgsPerCu,
              "64 VGPR / 8 KiB LDS / 0 B SCR / 128 threads must achieve >= 7 WGs/CU");

inline constexpr Df2OccupancyAudit kDf2TopKPartLdsAudit =
    df2_audit_gfx1101_occupancy(64, kDf2TopKPartLdsBytes, 0, 128);
static_assert(kDf2TopKPartLdsAudit.passes, "df2_topk16_part_kernel LDS budget must pass");
static_assert(kDf2TopKPartLdsBytes <= kDf2Gfx1101MaxLdsBytes, "TopK16 part LDS exceeds 8 KiB");
static_assert(kDf2TopKMergeLdsBytes <= kDf2Gfx1101MaxLdsBytes, "TopK16 merge LDS exceeds 8 KiB");

#ifdef STRATA_ENABLE_HIP
// Opt-in wrapper that enforces STRATA_GLIMMER_DF2_INT4_G16=1 and caller-owned scratch.
// Never allocates internally; safe inside HIP graph capture.
inline bool launch_df2_draft_head_int4_g16_if_enabled(
    const uint32_t* d_q_pack,
    const uint16_t* d_u_pack,
    const float* d_d_row,
    const int8_t* d_signs,
    const float* d_x,
    float* d_out,
    int n_in,
    int64_t n_out,
    int64_t stride_n,
    int n_batch,
    const Df2Int4G16Scratch& scratch,
    hipStream_t stream) {
  if (!df2_int4_g16_enabled()) return false;
  if (!scratch.valid(n_in, n_batch)) return false;
  return launch_df2_draft_head_int4_g16(
      d_q_pack, d_u_pack, d_d_row, d_signs, d_x, d_out,
      n_in, n_out, stride_n, n_batch, scratch, stream);
}
#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::df2_hip

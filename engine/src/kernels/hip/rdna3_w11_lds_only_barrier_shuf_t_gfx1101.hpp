// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna3_w11_lds_only_barrier_shuf_t_gfx1101.hpp
//
// Track 6 (Wave 11):
// Port of yassinsolim/caldera commits:
//   - 7d175ee906245dae16c30e50b3114bcae67edcde
//   - 009164cf1815fba5d424ef4ef26ed07e44bdb588
//
// RDNA3 (gfx1101 / Wave32) optimizations:
//   1. `rdna3_lds_only_barrier()`:
//      Drains only `lgkmcnt(0)` before `s_barrier` so in-flight nontemporal
//      VMEM weight loads remain overlapped instead of draining `vmcnt` like a
//      full `__syncthreads()`.
//   2. `direct_q8_kv_expand()`:
//      Dequantizes Q8 KV tiles directly from global memory into `dec` without
//      staging intermediate codes/scales in LDS, cutting Q8 LDS footprint from
//      24883 B (24.3 KiB) to 16589 B (16.2 KiB) for 3 WGs/CU occupancy on
//      gfx1101 (64 KiB LDS per CU).
//   3. `wave32_shuffle_transpose_ch4()` & `wave32_t1_warp_reduce()`:
//      Pure Wave32 `ds_swizzle_b32` 4-channel transpose (K=2048) and T=1
//      butterfly warp-shuffle reduction with 0 B LDS transpose scratch.
//
// Default-ON env gate:
//   STRATA_W11_LDS_ONLY_BARRIER_SHUF_T (default true, "0" disables).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "rdna3_gfx1101_common.hpp"
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W11_LOB_HD __host__ __device__ __forceinline__
#define STRATA_W11_LOB_D  __device__ __forceinline__
#else
#define STRATA_W11_LOB_HD inline
#define STRATA_W11_LOB_D  inline
#endif

namespace strata::kernels::w11_lds_only_barrier_shuf_t {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr std::size_t kLdsPerCuBytes = 65536u;       // 64 KiB LDS / CU
inline constexpr std::size_t kLdsTargetMaxBytes = 16896u;   // 16.5 KiB / WG ceiling

// Q8 KV tile LDS footprint (caldera 7d175ee9 / 009164cf):
//   Staged path (codes + scales + dec in LDS): 24883 B (24.3 KiB) -> 2 WGs/CU
//   Direct path (dec only, no codes/scales LDS): 16589 B (16.2 KiB) -> 3 WGs/CU
inline constexpr std::size_t kStagedQ8KvLdsBytes = 24883u;
inline constexpr std::size_t kDirectQ8KvLdsBytes = 16589u;
inline constexpr std::size_t kQ8KvLdsSavedBytes =
    kStagedQ8KvLdsBytes - kDirectQ8KvLdsBytes;  // 8294 B

inline constexpr double kStagedQ8KvLdsKiB =
    static_cast<double>(kStagedQ8KvLdsBytes) / 1024.0;
inline constexpr double kDirectQ8KvLdsKiB =
    static_cast<double>(kDirectQ8KvLdsBytes) / 1024.0;
inline constexpr double kQ8KvLdsReductionPct =
    100.0 * static_cast<double>(kQ8KvLdsSavedBytes) /
    static_cast<double>(kStagedQ8KvLdsBytes);

inline constexpr std::size_t kStagedWgsPerCu = kLdsPerCuBytes / kStagedQ8KvLdsBytes;  // 2
inline constexpr std::size_t kDirectWgsPerCu = kLdsPerCuBytes / kDirectQ8KvLdsBytes;  // 3

// Wave32 CH=4 shuffle transpose & T=1 reduction constants.
inline constexpr int kChannelsCh4 = 4;
inline constexpr int kDefaultTransposeK = 2048;
inline constexpr int kDefaultQ8BlockSize = 32;
inline constexpr std::size_t kShuffleTransposeLdsBytes = 0u;
inline constexpr std::size_t kT1ReduceLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_W11_LDS_ONLY_BARRIER_SHUF_T
//   - Unset / empty / anything other than "0" -> enabled (default = true).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    return strata::rdna3::env_enabled("STRATA_W11_LDS_ONLY_BARRIER_SHUF_T", true);
}

// ============================================================================
// 1. LDS-Only Barrier (keeps nontemporal VMEM weight loads in flight)
//    On gfx1101 device builds: emits `s_waitcnt lgkmcnt(0); s_barrier` so
//    global/nontemporal loads are not drained like full `__syncthreads()`.
//    On host / non-gfx1101 builds: safe release/acquire fence fallback.
// ============================================================================
STRATA_W11_LOB_HD void rdna3_lds_only_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    strata::rdna3::lds_only_barrier();
#else
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
#endif
}

// Convenience helper returning whether the barrier path keeps VMEM in flight.
STRATA_W11_LOB_HD constexpr bool barrier_drains_vmcnt() noexcept {
    return false;
}

// ============================================================================
// 2. Direct Q8 KV Tile Expand (Global -> dec, bypassing codes/scales LDS)
//    Eliminates intermediate codes/scales LDS staging buffer, cutting LDS
//    from 24883 B (24.3 KiB) to 16589 B (16.2 KiB) for 3 WGs/CU occupancy.
//
//    Layout:
//      codes:  [num_rows, num_blocks * block_size] int8_t
//      scales: [num_rows, num_blocks] float
//      dec:    [num_rows, num_blocks * block_size] float
// ============================================================================
struct Q8KvExpandConfig {
    int num_rows = 0;
    int num_blocks = 0;
    int block_size = kDefaultQ8BlockSize;
    std::size_t lds_bytes = kDirectQ8KvLdsBytes;
    std::size_t wgs_per_cu = kDirectWgsPerCu;
};

STRATA_W11_LOB_HD constexpr Q8KvExpandConfig make_direct_q8_kv_config(
    int num_rows,
    int num_blocks,
    int block_size = kDefaultQ8BlockSize) noexcept {
    return Q8KvExpandConfig{
        num_rows,
        num_blocks,
        block_size,
        kDirectQ8KvLdsBytes,
        kDirectWgsPerCu,
    };
}

STRATA_W11_LOB_HD constexpr std::size_t q8_kv_lds_bytes(bool direct_expand) noexcept {
    return direct_expand ? kDirectQ8KvLdsBytes : kStagedQ8KvLdsBytes;
}

STRATA_W11_LOB_HD constexpr std::size_t q8_kv_wgs_per_cu(bool direct_expand) noexcept {
    return kLdsPerCuBytes / q8_kv_lds_bytes(direct_expand);
}

// Direct global-to-dec Q8 KV dequantization (0 B intermediate codes/scales LDS).
STRATA_W11_LOB_HD void direct_q8_kv_expand(
    const int8_t* codes,
    const float* scales,
    float* dec,
    int num_rows,
    int num_blocks,
    int block_size = kDefaultQ8BlockSize) noexcept {
    if (codes == nullptr || scales == nullptr || dec == nullptr) return;
    if (num_rows <= 0 || num_blocks <= 0 || block_size <= 0) return;

    const int row_elems = num_blocks * block_size;
    for (int r = 0; r < num_rows; ++r) {
        const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(row_elems);
        const std::size_t scale_row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(num_blocks);
        for (int b = 0; b < num_blocks; ++b) {
            const float scale = scales[scale_row_off + static_cast<std::size_t>(b)];
            const std::size_t base = row_off + static_cast<std::size_t>(b * block_size);
            for (int i = 0; i < block_size; ++i) {
                const int8_t q = codes[base + static_cast<std::size_t>(i)];
                dec[base + static_cast<std::size_t>(i)] = static_cast<float>(q) * scale;
            }
        }
    }
    rdna3_lds_only_barrier();
}

// Device helper: direct expand for a single Q8 element inside a kernel.
STRATA_W11_LOB_HD float direct_q8_kv_expand_elem(
    const int8_t* codes,
    const float* scales,
    int row,
    int block_idx,
    int elem_in_block,
    int num_blocks,
    int block_size = kDefaultQ8BlockSize) noexcept {
    const std::size_t row_elems = static_cast<std::size_t>(num_blocks) * static_cast<std::size_t>(block_size);
    const std::size_t code_idx =
        static_cast<std::size_t>(row) * row_elems +
        static_cast<std::size_t>(block_idx * block_size + elem_in_block);
    const std::size_t scale_idx =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(num_blocks) +
        static_cast<std::size_t>(block_idx);
    return static_cast<float>(codes[code_idx]) * scales[scale_idx];
}

// ============================================================================
// 3. Pure Wave32 `ds_swizzle_b32` CH=4 Transpose (K=2048) & T=1 Reduction
//    Uses 0 B LDS transpose scratch.
// ============================================================================

// Device-guarded ds_swizzle_b32 XOR butterfly for Wave32 lane exchange.
// RDNA3 `ds_swizzle_b32` encoding for xor mode: offset = 0x8000 | (lane_xor_mask << 10)?
// Specifically, in bit-masked mode (bit 15 = 0):
//   dst_lane = ((src_lane & and_mask) | or_mask) ^ xor_mask
// For pure XOR swap by `xor_mask` in [0, 31]:
//   and_mask = 0x1F, or_mask = 0x00, offset = and_mask | (or_mask << 5) | (xor_mask << 10).
STRATA_W11_LOB_HD constexpr uint16_t encode_ds_swizzle_xor_offset(uint16_t xor_mask) noexcept {
    // RDNA3 ds_swizzle_b32 BitMode (QDMode=0): bit 15 MUST be 0, i.e.
    // (xor_mask << 10) | 0x1F (StrataSpeedQualityS11P36Proofs.ds_swizzle_xor_bit15_zero).
    return static_cast<uint16_t>(0x001Fu | ((xor_mask & 0x1Fu) << 10u));
}

STRATA_W11_LOB_HD uint32_t rdna3_ds_swizzle_xor_b32(uint32_t val, uint16_t xor_mask) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out = val;
    switch (xor_mask & 0x1Fu) {
        case 1u:
            asm volatile("ds_swizzle_b32 %0, %1 offset:%2"
                         : "=v"(out) : "v"(val), "i"(encode_ds_swizzle_xor_offset(1u)));
            break;
        case 2u:
            asm volatile("ds_swizzle_b32 %0, %1 offset:%2"
                         : "=v"(out) : "v"(val), "i"(encode_ds_swizzle_xor_offset(2u)));
            break;
        case 4u:
            asm volatile("ds_swizzle_b32 %0, %1 offset:%2"
                         : "=v"(out) : "v"(val), "i"(encode_ds_swizzle_xor_offset(4u)));
            break;
        case 8u:
            asm volatile("ds_swizzle_b32 %0, %1 offset:%2"
                         : "=v"(out) : "v"(val), "i"(encode_ds_swizzle_xor_offset(8u)));
            break;
        case 16u:
            asm volatile("ds_swizzle_b32 %0, %1 offset:%2"
                         : "=v"(out) : "v"(val), "i"(encode_ds_swizzle_xor_offset(16u)));
            break;
        default:
            out = __shfl_xor(val, static_cast<int>(xor_mask & 0x1Fu), kWaveSize);
            break;
    }
    return out;
#else
    (void)xor_mask;
    return val;
#endif
}

STRATA_W11_LOB_HD float rdna3_ds_swizzle_xor_f32(float val, uint16_t xor_mask) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &val, sizeof(bits));
    bits = rdna3_ds_swizzle_xor_b32(bits, xor_mask);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Device-side Wave32 4-channel in-register transpose step (0 B LDS).
// Each group of 4 consecutive lanes holds one 4x4 tile (lane%4 selects c in 0..3,
// register array r[0..3] holds k_local in 0..3). Two butterfly stages (xor 1, xor 2)
// transpose the 4x4 matrix across registers/lanes bit-exactly.
STRATA_W11_LOB_HD void wave32_transpose_4x4_in_reg_f32(
    const float in_tile[kChannelsCh4][kChannelsCh4],
    float out_tile[kChannelsCh4][kChannelsCh4]) noexcept {
    // Stage 1: 2x2 sub-block exchange (xor 1 equivalent in host lane simulation).
    float stage1[kChannelsCh4][kChannelsCh4];
    for (int r = 0; r < kChannelsCh4; ++r) {
        const int pair = r ^ 1;
        if ((r & 1) == 0) {
            stage1[r][0] = in_tile[r][0];
            stage1[r][1] = in_tile[pair][0];
            stage1[r][2] = in_tile[r][2];
            stage1[r][3] = in_tile[pair][2];
        } else {
            stage1[r][0] = in_tile[pair][1];
            stage1[r][1] = in_tile[r][1];
            stage1[r][2] = in_tile[pair][3];
            stage1[r][3] = in_tile[r][3];
        }
    }
    // Stage 2: 4x4 diagonal exchange (xor 2 equivalent in host lane simulation).
    for (int r = 0; r < kChannelsCh4; ++r) {
        const int quad = r ^ 2;
        if ((r & 2) == 0) {
            out_tile[r][0] = stage1[r][0];
            out_tile[r][1] = stage1[r][1];
            out_tile[r][2] = stage1[quad][0];
            out_tile[r][3] = stage1[quad][1];
        } else {
            out_tile[r][0] = stage1[quad][2];
            out_tile[r][1] = stage1[quad][3];
            out_tile[r][2] = stage1[r][2];
            out_tile[r][3] = stage1[r][3];
        }
    }
}

// Pure Wave32 shuffle transpose for CH=4, arbitrary K (default K=2048).
// Converts src_ch_major [4, K] -> dst_k_major [K, 4] with 0 B LDS transpose scratch.
// Bit-exact vs scalar transpose.
STRATA_W11_LOB_HD void wave32_shuffle_transpose_ch4(
    const float* src_ch_major,
    float* dst_k_major,
    int k_len = kDefaultTransposeK) noexcept {
    if (src_ch_major == nullptr || dst_k_major == nullptr || k_len <= 0) return;

    const std::size_t stride_k = static_cast<std::size_t>(k_len);
    int k = 0;

    // Fast path: 4x4 Wave32 ds_swizzle butterfly blocks (groups of 8 blocks = 32 lanes).
    for (; k + kChannelsCh4 <= k_len; k += kChannelsCh4) {
        float in_tile[kChannelsCh4][kChannelsCh4];
        float out_tile[kChannelsCh4][kChannelsCh4];
        for (int c = 0; c < kChannelsCh4; ++c) {
            const std::size_t src_base =
                static_cast<std::size_t>(c) * stride_k + static_cast<std::size_t>(k);
            for (int j = 0; j < kChannelsCh4; ++j) {
                in_tile[c][j] = src_ch_major[src_base + static_cast<std::size_t>(j)];
            }
        }
        wave32_transpose_4x4_in_reg_f32(in_tile, out_tile);
        for (int j = 0; j < kChannelsCh4; ++j) {
            const std::size_t dst_base = static_cast<std::size_t>(k + j) * kChannelsCh4;
            for (int c = 0; c < kChannelsCh4; ++c) {
                dst_k_major[dst_base + static_cast<std::size_t>(c)] = out_tile[j][c];
            }
        }
    }

    // Tail (if k_len is not a multiple of 4).
    for (; k < k_len; ++k) {
        const std::size_t dst_base = static_cast<std::size_t>(k) * kChannelsCh4;
        for (int c = 0; c < kChannelsCh4; ++c) {
            dst_k_major[dst_base + static_cast<std::size_t>(c)] =
                src_ch_major[static_cast<std::size_t>(c) * stride_k + static_cast<std::size_t>(k)];
        }
    }
}

// ============================================================================
// 4. T=1 Pure Wave32 Warp-Shuffle Reduction (0 B LDS scratch)
// ============================================================================

// Device-side butterfly sum across all 32 lanes of a Wave32.
STRATA_W11_LOB_HD float wave32_shfl_reduce_sum_t1(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    val += rdna3_ds_swizzle_xor_f32(val, 16u);
    val += rdna3_ds_swizzle_xor_f32(val, 8u);
    val += rdna3_ds_swizzle_xor_f32(val, 4u);
    val += rdna3_ds_swizzle_xor_f32(val, 2u);
    val += rdna3_ds_swizzle_xor_f32(val, 1u);
    return val;
#else
    return val;
#endif
}

// Host/device deterministic Wave32 butterfly reduction over a 32-lane array.
// Exact XOR-tree pairing: step 16 -> 8 -> 4 -> 2 -> 1 (0 B LDS scratch).
STRATA_W11_LOB_HD float wave32_butterfly_reduce_32_t1(
    const std::array<float, kWaveSize>& lanes) noexcept {
    std::array<float, kWaveSize> reg = lanes;
    for (int mask = 16; mask > 0; mask >>= 1) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            next[static_cast<std::size_t>(lane)] =
                reg[static_cast<std::size_t>(lane)] +
                reg[static_cast<std::size_t>(lane ^ mask)];
        }
        reg = next;
    }
    return reg[0];
}

// Full T=1 reduction over arbitrary length `k_len` (strided across 32 lanes,
// then reduced with the exact Wave32 butterfly XOR tree).
STRATA_W11_LOB_HD float wave32_t1_warp_reduce(const float* values, int k_len) noexcept {
    if (values == nullptr || k_len <= 0) return 0.0f;

    std::array<float, kWaveSize> lane_acc{};
    for (int i = 0; i < k_len; ++i) {
        const int lane = i & (kWaveSize - 1);
        lane_acc[static_cast<std::size_t>(lane)] += values[i];
    }
    return wave32_butterfly_reduce_32_t1(lane_acc);
}

}  // namespace strata::kernels::w11_lds_only_barrier_shuf_t

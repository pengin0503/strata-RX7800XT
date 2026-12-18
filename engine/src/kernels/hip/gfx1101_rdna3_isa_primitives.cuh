// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: A
// @strata-lane: L8
//
// engine/src/kernels/hip/gfx1101_rdna3_isa_primitives.cuh
// Shared AMD RDNA3 (gfx1101 / RX 7800 XT / Wave32) inline ISA primitives header
// for both Qwen4 and NemoChonk-Nano-95B kernels.
//
// Thin compatibility facade delegating to the canonical header suite under
// engine/include/strata/gfx1101/{arch_and_mem,wave32_dpp,quant_cvt}.cuh.
// Preserves 100% of existing strata::gfx1101::isa symbols and signatures.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#if __has_include("strata/gfx1101/arch_and_mem.cuh")
#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/gfx1101/quant_cvt.cuh"
#else
#include "../../../include/strata/gfx1101/arch_and_mem.cuh"
#include "../../../include/strata/gfx1101/wave32_dpp.cuh"
#include "../../../include/strata/gfx1101/quant_cvt.cuh"
#endif

#if defined(__HIPCC__)
#define STRATA_RDNA3_ISA_HD __host__ __device__ __forceinline__
#define STRATA_RDNA3_ISA_D  __device__ __forceinline__
#else
#define STRATA_RDNA3_ISA_HD inline
#define STRATA_RDNA3_ISA_D  inline
#endif

namespace strata::gfx1101::isa {

// ============================================================================
// Wave32 Zero-LDS DPP Reduction (delegated to strata::gfx1101::wave32)
// ============================================================================

/// Wave32 full-wave FP32 sum reduction (ascending 1 -> 2 -> 4 -> 8 -> 16).
STRATA_RDNA3_ISA_HD float rdna3_wave32_dpp_sum_f32(float v) noexcept {
    return strata::gfx1101::wave32::reduce_sum_f32<
        kWaveSize, strata::gfx1101::wave32::ReduceOrder::Asc>(v);
}

/// Host/reference exact 32-lane Wave32 butterfly emulation matching the exact
/// 5-stage DPP reduction sequence (`row_xmask:1 -> 2 -> 4 -> 8 -> permlanex16`).
inline std::array<float, kWaveSize> rdna3_wave32_dpp_sum_f32_emulated(
    const std::array<float, kWaveSize>& lanes) noexcept {
    std::array<float, kWaveSize> cur = lanes;
    constexpr int kOffsets[5] = {1, 2, 4, 8, 16};
    for (int off : kOffsets) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const std::size_t idx = static_cast<std::size_t>(lane);
            const std::size_t partner = static_cast<std::size_t>(lane ^ off);
            next[idx] = cur[idx] + cur[partner];
        }
        cur = next;
    }
    return cur;
}

/// Convenience host/reference Wave32 DPP sum returning lane 0's reduced sum.
inline float rdna3_wave32_dpp_sum_f32(const std::array<float, kWaveSize>& lanes) noexcept {
    return rdna3_wave32_dpp_sum_f32_emulated(lanes)[0];
}

// ============================================================================
// Quantized Dot & OCP MXFP4 Pair Unpack (delegated to strata::gfx1101::cvt)
// ============================================================================

/// Signed 4xINT8 dot product accumulated into `acc` (ROCm#6126 safe).
STRATA_RDNA3_ISA_HD int32_t rdna3_sudot4_safe(int32_t a, int32_t b, int32_t acc) noexcept {
    return strata::gfx1101::cvt::sudot4_safe(a, b, acc);
}

/// Branchless OCP MXFP4 E2M1 pair unpack: low nibble -> `lo`, high nibble -> `hi`.
STRATA_RDNA3_ISA_HD constexpr void rdna3_unpack_e2m1_pair_f32(
    uint8_t packed_byte,
    float& lo,
    float& hi) noexcept {
    strata::gfx1101::cvt::unpack_e2m1_pair_f32(packed_byte, lo, hi);
}

// ============================================================================
// MALL Residency Policy Compatibility Wrapper
// ============================================================================

/// Cache-residency hint for gfx1101 global loads targeting the 64 MiB MALL.
enum class LoadCacheHint : uint8_t {
    kMallResident  = 0u,  // dlc=0, glc=0, slc=0: allocate & keep in 64 MiB MALL
    kDlcBypassMall = 1u,  // dlc=1, glc=0, slc=0: bypass MALL to preserve hot state
};

/// Classifies whether a tensor load should bypass the 64 MiB MALL (`dlc=1`) or
/// allocate into MALL (`dlc=0`).
STRATA_RDNA3_ISA_HD constexpr LoadCacheHint rdna3_mall_residency_policy(
    std::size_t tensor_bytes,
    bool is_cold_expert) noexcept {
    return (select_load_cache_mode(tensor_bytes, is_cold_expert) == LoadCacheMode::DlcBypass)
               ? LoadCacheHint::kDlcBypassMall
               : LoadCacheHint::kMallResident;
}

}  // namespace strata::gfx1101::isa

// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: A
// @strata-lane: L8
//
// engine/src/kernels/hip/gfx1101_rdna3_isa_primitives.cuh
// Shared AMD RDNA3 (gfx1101 / RX 7800 XT / Wave32) inline ISA primitives header
// for both Qwen4 and NemoChonk-Nano-95B kernels.
//
// Safety invariants enforced across all primitives:
//   - Zero raw __builtin_amdgcn_mov_dpp (uses __builtin_amdgcn_update_dpp +
//     __builtin_amdgcn_permlanex16 with safe bound_ctrl=true).
//   - Zero raw inline asm v_dot4_i32_i8 (ROCm#6126 safe via __builtin_amdgcn_sudot4).
//   - Cold-weight streaming loads use RDNA3 dlc (Device-Level Coherent:
//     dlc=1, glc=0, slc=0) to bypass L0/GL1 while keeping GL2/MALL coherent
//     and avoiding non-temporal slc regressions on quantized MMVQ.
//   - Zero static getenv or raw atoi calls.
//   - Header-only dual compile: __HIP_DEVICE_COMPILE__ && __GFX11__ device path
//     with clean C++20 host fallback.
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_RDNA3_ISA_HD __host__ __device__ __forceinline__
#define STRATA_RDNA3_ISA_D  __device__ __forceinline__
#else
#define STRATA_RDNA3_ISA_HD inline
#define STRATA_RDNA3_ISA_D  inline
#endif

namespace strata::gfx1101::isa {

// ============================================================================
// Hardware Constants (AMD Radeon RX 7800 XT / Navi 32 / gfx1101)
// ============================================================================

inline constexpr int         kWaveSize             = 32;
inline constexpr std::size_t kMallCapacityBytes    = 64ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t kLdsPerCuBytes        = 65536ULL;
inline constexpr int         kVgprAllocGranularity = 24;

// ============================================================================
// 1. RDNA3 MALL-Bypass Streaming Loads (dlc=1, glc=0, slc=0) & MALL-Resident
// ============================================================================

/// 16-byte aligned 128-bit load payload portable across HIP device and C++20 host.
struct alignas(16) Load128 {
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
    uint32_t w2 = 0u;
    uint32_t w3 = 0u;

    STRATA_RDNA3_ISA_HD constexpr bool operator==(const Load128& rhs) const noexcept {
        return w0 == rhs.w0 && w1 == rhs.w1 && w2 == rhs.w2 && w3 == rhs.w3;
    }

    STRATA_RDNA3_ISA_HD constexpr bool operator!=(const Load128& rhs) const noexcept {
        return !(*this == rhs);
    }
};

static_assert(sizeof(Load128) == 16u, "Load128 must be exactly 16 bytes");
static_assert(alignof(Load128) == 16u, "Load128 must be 16-byte aligned");

/// 128-bit global load with RDNA3 `dlc` (Device-Level Coherent) modifier
/// (`dlc=1`, `glc=0`, `slc=0`): bypasses L0/GL1 to reduce inner-cache thrashing
/// on cold routed MoE streams while avoiding `slc` non-temporal L2/MALL
/// regressions on quantized MMVQ.
STRATA_RDNA3_ISA_HD Load128 global_load_b128_dlc(const void* ptr) noexcept {
    Load128 out{};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    using v4u32_t = uint32_t __attribute__((ext_vector_type(4)));
    v4u32_t raw{};
    __asm__ volatile("global_load_b128 %0, %1, off dlc"
                     : "=v"(raw)
                     : "v"(ptr)
                     : "memory");
    out.w0 = raw[0];
    out.w1 = raw[1];
    out.w2 = raw[2];
    out.w3 = raw[3];
#else
    std::memcpy(&out, ptr, sizeof(Load128));
#endif
    return out;
}

/// 64-bit global load with RDNA3 `dlc` streaming modifier (`dlc=1`, `glc=0`, `slc=0`; bypasses L0/GL1 without `slc` L2/MALL penalty).
STRATA_RDNA3_ISA_HD uint64_t global_load_b64_dlc(const void* ptr) noexcept {
    uint64_t out = 0ULL;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __asm__ volatile("global_load_b64 %0, %1, off dlc"
                     : "=v"(out)
                     : "v"(ptr)
                     : "memory");
#else
    std::memcpy(&out, ptr, sizeof(uint64_t));
#endif
    return out;
}

/// 32-bit global load with RDNA3 `dlc` streaming modifier (`dlc=1`, `glc=0`, `slc=0`; bypasses L0/GL1 without `slc` L2/MALL penalty).
STRATA_RDNA3_ISA_HD uint32_t global_load_b32_dlc(const void* ptr) noexcept {
    uint32_t out = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __asm__ volatile("global_load_b32 %0, %1, off dlc"
                     : "=v"(out)
                     : "v"(ptr)
                     : "memory");
#else
    std::memcpy(&out, ptr, sizeof(uint32_t));
#endif
    return out;
}

/// Standard 128-bit MALL-resident global load (`dlc=0`, `glc=0`, `slc=0`) for
/// hot shared experts, router weights, draft shortlist, and recurrent state.
STRATA_RDNA3_ISA_HD Load128 global_load_b128_mall_cached(const void* ptr) noexcept {
    Load128 out{};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    using v4u32_t = uint32_t __attribute__((ext_vector_type(4)));
    v4u32_t raw{};
    __asm__ volatile("global_load_b128 %0, %1, off"
                     : "=v"(raw)
                     : "v"(ptr)
                     : "memory");
    out.w0 = raw[0];
    out.w1 = raw[1];
    out.w2 = raw[2];
    out.w3 = raw[3];
#else
    std::memcpy(&out, ptr, sizeof(Load128));
#endif
    return out;
}

// ============================================================================
// 2. Software-Pipelined Memory Latency Hiding (s_waitcnt)
// ============================================================================

/// Compile-time `s_waitcnt vmcnt(N)` for N in [0, 4] (zero dynamic string asm).
/// Allows software-pipelined global loads to remain in flight while consuming
/// earlier tiles.
template <int N>
STRATA_RDNA3_ISA_HD void waitcnt_vmcnt() noexcept {
    static_assert(N >= 0 && N <= 4, "waitcnt_vmcnt<N>() requires N in [0, 4]");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (N == 0) {
        __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
    } else if constexpr (N == 1) {
        __asm__ volatile("s_waitcnt vmcnt(1)" ::: "memory");
    } else if constexpr (N == 2) {
        __asm__ volatile("s_waitcnt vmcnt(2)" ::: "memory");
    } else if constexpr (N == 3) {
        __asm__ volatile("s_waitcnt vmcnt(3)" ::: "memory");
    } else if constexpr (N == 4) {
        __asm__ volatile("s_waitcnt vmcnt(4)" ::: "memory");
    }
#endif
}

/// Compile-time `s_waitcnt lgkmcnt(N)` for N in [0, 2] for LDS double-buffering
/// overlap while keeping global VMEM prefetches in flight.
template <int N>
STRATA_RDNA3_ISA_HD void waitcnt_lgkmcnt() noexcept {
    static_assert(N >= 0 && N <= 2, "waitcnt_lgkmcnt<N>() requires N in [0, 2]");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (N == 0) {
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    } else if constexpr (N == 1) {
        __asm__ volatile("s_waitcnt lgkmcnt(1)" ::: "memory");
    } else if constexpr (N == 2) {
        __asm__ volatile("s_waitcnt lgkmcnt(2)" ::: "memory");
    }
#endif
}

// ============================================================================
// 3. RDNA3 Wave32 Zero-LDS DPP Reduction (rdna3_wave32_dpp_sum_f32)
// ============================================================================

namespace detail {

template <int Off>
STRATA_RDNA3_ISA_HD float dpp_row_xmask_or_perm16_f32(float v) noexcept {
    static_assert(Off == 1 || Off == 2 || Off == 4 || Off == 8 || Off == 16,
                  "DPP XOR offset must be in {1, 2, 4, 8, 16}");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    const int32_t bits = std::bit_cast<int32_t>(v);
    int32_t exchanged = bits;
    if constexpr (Off == 16) {
        exchanged = static_cast<int32_t>(
            __builtin_amdgcn_permlanex16(
                static_cast<unsigned int>(bits),
                static_cast<unsigned int>(bits),
                0x76543210u, 0xfedcba98u, false, false));
    } else {
        // DPP16 row_xmask (0x160 | Off) with row_mask=0xF, bank_mask=0xF, bound_ctrl=true.
        exchanged = __builtin_amdgcn_update_dpp(0, bits, 0x160 | Off, 0xF, 0xF, true);
    }
    return std::bit_cast<float>(exchanged);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __shfl_xor(v, Off, kWaveSize);
#else
    return v;
#endif
}

}  // namespace detail

/// Wave32 full-wave FP32 sum reduction using RDNA3 DPP (`__builtin_amdgcn_update_dpp`
/// row_xmask 1, 2, 4, 8) + `__builtin_amdgcn_permlanex16` (~20 cycles, 0 LDS bytes,
/// 0 barriers). On host scalar calls, returns `v` (single-lane identity).
STRATA_RDNA3_ISA_HD float rdna3_wave32_dpp_sum_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    v += detail::dpp_row_xmask_or_perm16_f32<1>(v);
    v += detail::dpp_row_xmask_or_perm16_f32<2>(v);
    v += detail::dpp_row_xmask_or_perm16_f32<4>(v);
    v += detail::dpp_row_xmask_or_perm16_f32<8>(v);
    v += detail::dpp_row_xmask_or_perm16_f32<16>(v);
    return v;
#else
    return v;
#endif
}

/// Host/reference exact 32-lane Wave32 butterfly emulation matching the exact
/// 5-stage DPP reduction sequence (`row_xmask:1 -> 2 -> 4 -> 8 -> permlanex16`).
/// Returns all 32 lanes after reduction (every lane holds the full wave sum).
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
// 4. RDNA3 Dual-Issue & Quantized Dot Primitives
// ============================================================================

/// Signed 4xINT8 dot product accumulated into `acc`:
///   `acc + sum_{i=0..3} int8(a[i]) * int8(b[i])`
/// Uses `__builtin_amdgcn_sudot4(true, a, true, b, acc, false)` on gfx1101
/// (ROCm#6126 safe — never raw inline asm `v_dot4_i32_i8`).
STRATA_RDNA3_ISA_HD int32_t rdna3_sudot4_safe(int32_t a, int32_t b, int32_t acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t uacc = static_cast<uint32_t>(acc);
    for (unsigned int i = 0u; i < 4u; ++i) {
        const int32_t sa = static_cast<int32_t>(static_cast<int8_t>((ua >> (i * 8u)) & 0xffu));
        const int32_t sb = static_cast<int32_t>(static_cast<int8_t>((ub >> (i * 8u)) & 0xffu));
        uacc += static_cast<uint32_t>(sa * sb);
    }
    return static_cast<int32_t>(uacc);
#endif
}

/// Branchless OCP MXFP4 E2M1 pair unpack: extracts low nibble (bits [3:0]) into
/// `lo` and high nibble (bits [7:4]) into `hi` via a 16-entry constant LUT.
STRATA_RDNA3_ISA_HD constexpr void rdna3_unpack_e2m1_pair_f32(
    uint8_t packed_byte,
    float& lo,
    float& hi) noexcept {
    constexpr float kE2m1Lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const unsigned int lo_idx = static_cast<unsigned int>(packed_byte) & 0x0Fu;
    const unsigned int hi_idx = (static_cast<unsigned int>(packed_byte) >> 4u) & 0x0Fu;
    lo = kE2m1Lut[lo_idx];
    hi = kE2m1Lut[hi_idx];
}

/// Cache-residency hint for gfx1101 global loads targeting the 64 MiB MALL.
enum class LoadCacheHint : uint8_t {
    kMallResident  = 0u,  // dlc=0, glc=0, slc=0: allocate & keep in 64 MiB MALL
    kDlcBypassMall = 1u,  // dlc=1, glc=0, slc=0: bypass MALL to preserve hot state
};

/// Classifies whether a tensor load should bypass the 64 MiB MALL (`dlc=1`) or
/// allocate into MALL (`dlc=0`):
///   - Cold routed MoE experts always bypass MALL (`kDlcBypassMall`).
///   - Non-cold tensors exceeding the 64 MiB MALL capacity also bypass MALL so
///     they do not thrash pinned shared experts, router, or GDP state.
///   - Hot tensors fitting within 64 MiB MALL remain `kMallResident`.
STRATA_RDNA3_ISA_HD constexpr LoadCacheHint rdna3_mall_residency_policy(
    std::size_t tensor_bytes,
    bool is_cold_expert) noexcept {
    if (is_cold_expert || tensor_bytes > kMallCapacityBytes) {
        return LoadCacheHint::kDlcBypassMall;
    }
    return LoadCacheHint::kMallResident;
}

}  // namespace strata::gfx1101::isa

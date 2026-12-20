// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: A
// @strata-lane: L8
//
// engine/include/strata/gfx1101/arch_and_mem.cuh
// Canonical AMD RDNA3 (gfx1101 / RX 7800 XT / Wave32) architecture, MALL/DLC
// streaming load, s_waitcnt, and WGP-safe LDS barrier primitives.
//
// Header-only C++20 / HIP dual-compile:
//   - Reuses hardware constants from strata/common/rdna3_wave32_primitives.hpp.
//   - Matches strata::gfx1101::isa signatures and behavior from
//     engine/src/kernels/hip/gfx1101_rdna3_isa_primitives.cuh.
//   - Zero non-temporal slc=1 misuse; cold-weight bypass uses dlc=1, glc=0, slc=0.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include "strata/common/rdna3_wave32_primitives.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_GFX1101_HD __host__ __device__ __forceinline__
#define STRATA_GFX1101_D  __device__ __forceinline__
#else
#define STRATA_GFX1101_HD inline
#define STRATA_GFX1101_D  inline
#endif

namespace strata::gfx1101::isa {

// ============================================================================
// Hardware Constants (reused from strata::common::Gfx1101HardwareSpec)
// ============================================================================

inline constexpr int         kWaveSize             = static_cast<int>(strata::common::Gfx1101HardwareSpec::kWaveSize);
inline constexpr std::size_t kMallCapacityBytes    = static_cast<std::size_t>(strata::common::Gfx1101HardwareSpec::kMallBytes);
inline constexpr std::size_t kLdsPerCuBytes        = static_cast<std::size_t>(strata::common::Gfx1101HardwareSpec::kLdsBytesPerCu);
inline constexpr uint32_t    kLdsBanks             = strata::common::Gfx1101HardwareSpec::kLdsBanks;
inline constexpr uint32_t    kLdsBankWidthBytes    = strata::common::Gfx1101HardwareSpec::kLdsBankWidthBytes;
inline constexpr uint32_t    kNumCus               = strata::common::Gfx1101HardwareSpec::kNumCus;
inline constexpr uint32_t    kNumWgps              = strata::common::Gfx1101HardwareSpec::kNumWgps;
inline constexpr uint32_t    kCusPerWgp            = strata::common::Gfx1101HardwareSpec::kCusPerWgp;
inline constexpr int         kVgprAllocGranularity = 24;

// GFX11 s_waitcnt simm16 immediate for lgkmcnt(0) only (vmcnt=0x3f, lgkmcnt=0, expcnt=0x7).
inline constexpr unsigned int kGfx11WaitcntLgkm0 = 0xFC07u;

// ============================================================================
// 1. Architecture Identification (Exact Match, No Prefix Traps)
// ============================================================================

/// Returns true iff `gcn_arch` (optionally with ":sramecc-:xnack-" suffixes)
/// matches one of the RDNA3 / RDNA3.5 GFX11 Wave32 WMMA architectures:
/// gfx1100, gfx1101, gfx1102, gfx1103, gfx1150, gfx1151.
constexpr bool is_gfx11_wmma_arch(std::string_view gcn_arch) noexcept {
    const std::size_t colon = gcn_arch.find(':');
    const std::string_view base =
        (colon == std::string_view::npos) ? gcn_arch : gcn_arch.substr(0u, colon);
    return base == "gfx1100" || base == "gfx1101" ||
           base == "gfx1102" || base == "gfx1103" ||
           base == "gfx1150" || base == "gfx1151";
}

// ============================================================================
// 2. Software-Pipelined Memory Latency Hiding (s_waitcnt) & WGP LDS Barrier
// ============================================================================

/// Compile-time `s_waitcnt vmcnt(N)` for N in [0, 4] (zero dynamic string asm).
template <int N>
STRATA_GFX1101_HD void waitcnt_vmcnt() noexcept {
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
STRATA_GFX1101_HD void waitcnt_lgkmcnt() noexcept {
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

/// WGP-safe LDS-only workgroup barrier for ROCm clang on GFX11/GFX12.
/// Drains lgkmcnt(0) + s_barrier without draining in-flight VMEM loads,
/// bracketed by workgroup/local release-acquire fences.
STRATA_GFX1101_HD void lds_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(kGfx11WaitcntLgkm0);
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
}

// ============================================================================
// 3. RDNA3 MALL-Cached & DLC-Bypass Streaming Global Loads
// ============================================================================

/// 16-byte aligned 128-bit load payload portable across HIP device and C++20 host.
struct alignas(16) Load128 {
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
    uint32_t w2 = 0u;
    uint32_t w3 = 0u;

    STRATA_GFX1101_HD constexpr bool operator==(const Load128& rhs) const noexcept {
        return w0 == rhs.w0 && w1 == rhs.w1 && w2 == rhs.w2 && w3 == rhs.w3;
    }

    STRATA_GFX1101_HD constexpr bool operator!=(const Load128& rhs) const noexcept {
        return !(*this == rhs);
    }
};

static_assert(sizeof(Load128) == 16u, "Load128 must be exactly 16 bytes");
static_assert(alignof(Load128) == 16u, "Load128 must be 16-byte aligned");

/// Cache-residency policy for GFX1101 global loads targeting the 64 MiB MALL.
enum class LoadCacheMode : uint8_t {
    MallCached = 0u,  // dlc=0, glc=0, slc=0: allocate & keep in 64 MiB MALL
    DlcBypass  = 1u,  // dlc=1, glc=0, slc=0: bypass L0/GL1 to preserve hot MALL state
};

/// Classifies whether a tensor load should bypass via DLC or allocate in 64 MiB MALL.
STRATA_GFX1101_HD constexpr LoadCacheMode select_load_cache_mode(
    std::size_t tensor_bytes,
    bool is_cold_expert) noexcept {
    if (is_cold_expert || tensor_bytes > kMallCapacityBytes) {
        return LoadCacheMode::DlcBypass;
    }
    return LoadCacheMode::MallCached;
}

/// 128-bit global load with RDNA3 `dlc` modifier (`dlc=1, glc=0, slc=0`),
/// paired with `s_waitcnt vmcnt(0)` so returned words are immediately safe to consume.
STRATA_GFX1101_HD Load128 global_load_b128_dlc(const void* ptr) noexcept {
    Load128 out{};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    using v4u32_t = uint32_t __attribute__((ext_vector_type(4)));
    v4u32_t raw{};
    __asm__ volatile(
        "global_load_b128 %0, %1, off dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(raw)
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

/// 64-bit global load with RDNA3 `dlc` modifier (`dlc=1, glc=0, slc=0`),
/// paired with `s_waitcnt vmcnt(0)` safety contract.
STRATA_GFX1101_HD uint64_t global_load_b64_dlc(const void* ptr) noexcept {
    uint64_t out = 0ULL;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __asm__ volatile(
        "global_load_b64 %0, %1, off dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(out)
        : "v"(ptr)
        : "memory");
#else
    std::memcpy(&out, ptr, sizeof(uint64_t));
#endif
    return out;
}

/// 32-bit global load with RDNA3 `dlc` modifier (`dlc=1, glc=0, slc=0`),
/// paired with `s_waitcnt vmcnt(0)` safety contract.
STRATA_GFX1101_HD uint32_t global_load_b32_dlc(const void* ptr) noexcept {
    uint32_t out = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __asm__ volatile(
        "global_load_b32 %0, %1, off dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(out)
        : "v"(ptr)
        : "memory");
#else
    std::memcpy(&out, ptr, sizeof(uint32_t));
#endif
    return out;
}

/// Standard 128-bit MALL-resident global load (`dlc=0, glc=0, slc=0`) for hot
/// shared experts, router weights, draft shortlist, and recurrent state,
/// paired with `s_waitcnt vmcnt(0)` safety contract.
STRATA_GFX1101_HD Load128 global_load_b128_mall_cached(const void* ptr) noexcept {
    Load128 out{};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    using v4u32_t = uint32_t __attribute__((ext_vector_type(4)));
    v4u32_t raw{};
    __asm__ volatile(
        "global_load_b128 %0, %1, off\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(raw)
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

/// Compile-time dispatched 128-bit global load selecting MALL-cached vs DLC bypass.
template <LoadCacheMode Mode>
STRATA_GFX1101_HD Load128 global_load_b128(const void* ptr) noexcept {
    if constexpr (Mode == LoadCacheMode::DlcBypass) {
        return global_load_b128_dlc(ptr);
    } else {
        return global_load_b128_mall_cached(ptr);
    }
}

}  // namespace strata::gfx1101::isa

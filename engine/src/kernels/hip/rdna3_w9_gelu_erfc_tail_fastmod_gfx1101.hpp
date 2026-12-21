// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna3_w9_gelu_erfc_tail_fastmod_gfx1101.hpp
//
// Track 8 (Wave 9 / Session 11 Part 23):
// Port from serrynaimo/RDNA-FAST commits:
//   - 269ce53d (#35117): Cancellation-Free Exact GELU (`erfcf` only in the
//     cancelling negative tail `x < -5.54f`, zero slowdown on `x >= -5.54f`).
//   - 4f941e77 (#33995): RDNA3 `fastmodulo` Padded Q-Head Wrapper (avoids
//     indexed-bias Q-head grouping regression on RDNA3 while eliminating
//     hardware integer `%` / `/` division via `v_mul_hi_u32`).
//
// Design:
//   - Default-ON env switch: STRATA_W9_GELU_ERFC_FASTMOD (default 1, "0" disables).
//   - Zero extra LDS (0 B) and zero scratch (SCR = 0 B).
//   - All device inline ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - Enforces kGroupQHeadsOnRdna3 = false (matching RDNA-FAST 4f941e77 rule).
//   - Strictly avoids legacy/unsafe dot4 opcodes and static scratch buffers.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W9_GEF_HD __host__ __device__ __forceinline__
#define STRATA_W9_GEF_D  __device__ __forceinline__
#else
#define STRATA_W9_GEF_HD inline
#define STRATA_W9_GEF_D  inline
#endif

namespace strata::kernels::w9_gelu_erfc_fastmod {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr std::size_t kExtraLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;

// Exact GELU constants (serrynaimo/RDNA-FAST 269ce53d / #35117)
inline constexpr float kInvSqrt2 = 0.70710678118654752440f;
inline constexpr float kGeluErfcTailThreshold = -5.54f;

// RDNA3 Q-head grouping policy (serrynaimo/RDNA-FAST 4f941e77 / #33995)
// Indexed-bias Q-head grouping regresses on RDNA3; keep disabled.
inline constexpr bool kGroupQHeadsOnRdna3 = false;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_W9_GELU_ERFC_FASTMOD
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled (falls back to naive GELU / hardware division).
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_W9_GELU_ERFC_FASTMOD");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Device-Guarded High-32 Unsigned Multiply (`v_mul_hi_u32` on gfx1101)
// ============================================================================
STRATA_W9_GEF_HD uint32_t rdna3_mul_hi_u32(uint32_t a, uint32_t b) noexcept {
    uint32_t out = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_mul_hi_u32 %0, %1, %2"
                 : "=v"(out)
                 : "v"(a), "v"(b));
#else
    out = static_cast<uint32_t>(
        (static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
#endif
    return out;
}

// ============================================================================
// (a) Cancellation-Free Exact GELU (RDNA-FAST 269ce53d / #35117)
//
// For x < -5.54f:
//   0.5f * x * (1.0f + erff(x * kInvSqrt2)) suffers catastrophic cancellation
//   because erff(x * kInvSqrt2) approaches -1.0f and zeroes out below ~ -5.9.
//   Using erfcf(-x * kInvSqrt2) eliminates cancellation while keeping the
//   fast `1.0f + erff(...)` path on x >= -5.54f (zero slowdown on normal inputs).
// ============================================================================
STRATA_W9_GEF_HD float rdna3_gelu_exact_naive_w9(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return 0.5f * x * (1.0f + ::erff(x * kInvSqrt2));
#else
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
#endif
}

STRATA_W9_GEF_HD float rdna3_gelu_exact_no_cancel_w9(float x) noexcept {
    if (x < kGeluErfcTailThreshold) {
#if defined(__HIP_DEVICE_COMPILE__)
        return 0.5f * x * ::erfcf(-x * kInvSqrt2);
#else
        return 0.5f * x * std::erfcf(-x * kInvSqrt2);
#endif
    }
#if defined(__HIP_DEVICE_COMPILE__)
    return 0.5f * x * (1.0f + ::erff(x * kInvSqrt2));
#else
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
#endif
}

STRATA_W9_GEF_HD float rdna3_gelu_exact_w9(float x, bool enabled) noexcept {
    return enabled ? rdna3_gelu_exact_no_cancel_w9(x)
                   : rdna3_gelu_exact_naive_w9(x);
}

inline float rdna3_gelu_exact_w9(float x) noexcept {
    return rdna3_gelu_exact_w9(x, env_enabled());
}

// ============================================================================
// (b) Unsigned 32-bit FastModuloU32 (Granlund-Montgomery / Barrett)
//     Precomputed (magic, shift) using `v_mul_hi_u32` on gfx1101.
//     Zero hardware integer division for all divisors d >= 1.
// ============================================================================
struct FastModuloU32 {
    uint32_t divisor = 1u;
    uint32_t magic = 0u;
    uint32_t shift = 0u;  // ceil(log2(divisor)); 0 when divisor == 1

    STRATA_W9_GEF_HD static constexpr FastModuloU32 make(uint32_t d) noexcept {
        FastModuloU32 fm{};
        if (d <= 1u) {
            fm.divisor = 1u;
            fm.magic = 0u;
            fm.shift = 0u;
            return fm;
        }
        uint32_t l = 0u;
        while (l < 32u && (1ULL << l) < static_cast<uint64_t>(d)) {
            ++l;
        }
        // Granlund-Montgomery multiplier:
        //   mp = floor(2^32 * (2^l - d) / d) + 1
        // For power-of-two d = 2^l, (2^l - d) == 0 so mp == 1 and t == 0.
        // For non-power-of-two d >= 3, 1 <= (2^l - d) < d so mp fits in uint32_t.
        const uint64_t pow2_l = 1ULL << l;
        const uint64_t mp = ((1ULL << 32) * (pow2_l - static_cast<uint64_t>(d))) /
                                static_cast<uint64_t>(d) +
                            1ULL;
        fm.divisor = d;
        fm.magic = static_cast<uint32_t>(mp);
        fm.shift = l;
        return fm;
    }

    STRATA_W9_GEF_HD uint32_t div(uint32_t n) const noexcept {
        if (divisor == 1u) {
            return n;
        }
        const uint32_t t = rdna3_mul_hi_u32(n, magic);
        return (t + ((n - t) >> 1)) >> (shift - 1u);
    }

    STRATA_W9_GEF_HD uint32_t mod(uint32_t n) const noexcept {
        if (divisor == 1u) {
            return 0u;
        }
        return n - div(n) * divisor;
    }

    STRATA_W9_GEF_HD uint32_t div_dispatch(uint32_t n, bool enabled) const noexcept {
        return enabled ? div(n) : (n / divisor);
    }

    STRATA_W9_GEF_HD uint32_t mod_dispatch(uint32_t n, bool enabled) const noexcept {
        return enabled ? mod(n) : (n % divisor);
    }
};

// ============================================================================
// Padded Q-Head Wrapper (RDNA-FAST 4f941e77 / #33995)
//
// Maps a padded Q-head launch index cleanly to valid (q_head, kv_head) without
// copying attention bias / sink arrays and while strictly keeping
// kGroupQHeadsOnRdna3 = false on gfx1101.
// ============================================================================
struct PaddedQHeadMap {
    uint32_t n_head_q = 1u;
    uint32_t n_head_kv = 1u;
    uint32_t q_per_kv = 1u;
    FastModuloU32 n_head_q_div{};
    FastModuloU32 q_per_kv_div{};
    static constexpr bool kGroupQHeads = kGroupQHeadsOnRdna3;

    STRATA_W9_GEF_HD static constexpr PaddedQHeadMap make(uint32_t n_q,
                                                          uint32_t n_kv) noexcept {
        PaddedQHeadMap m{};
        m.n_head_q = (n_q == 0u) ? 1u : n_q;
        m.n_head_kv = (n_kv == 0u) ? 1u : n_kv;
        m.q_per_kv = (m.n_head_q >= m.n_head_kv) ? (m.n_head_q / m.n_head_kv) : 1u;
        if (m.q_per_kv == 0u) m.q_per_kv = 1u;
        m.n_head_q_div = FastModuloU32::make(m.n_head_q);
        m.q_per_kv_div = FastModuloU32::make(m.q_per_kv);
        return m;
    }
};

struct WrappedQHead {
    uint32_t q_head = 0u;
    uint32_t kv_head = 0u;
    bool in_bounds = false;
    bool grouped = false;
};

STRATA_W9_GEF_HD WrappedQHead rdna3_wrap_padded_qhead_w9(
    uint32_t padded_q_idx,
    const PaddedQHeadMap& map,
    bool enabled) noexcept {
    static_assert(!kGroupQHeadsOnRdna3,
                  "Q-head grouping must remain disabled on RDNA3 (gfx1101)");
    WrappedQHead out{};
    out.in_bounds = (padded_q_idx < map.n_head_q);
    out.grouped = false;
    if (enabled) {
        out.q_head = map.n_head_q_div.mod(padded_q_idx);
        out.kv_head = map.q_per_kv_div.div(out.q_head);
    } else {
        out.q_head = padded_q_idx % map.n_head_q;
        out.kv_head = out.q_head / map.q_per_kv;
    }
    return out;
}

inline WrappedQHead rdna3_wrap_padded_qhead_w9(
    uint32_t padded_q_idx,
    const PaddedQHeadMap& map) noexcept {
    return rdna3_wrap_padded_qhead_w9(padded_q_idx, map, env_enabled());
}

}  // namespace strata::kernels::w9_gelu_erfc_fastmod

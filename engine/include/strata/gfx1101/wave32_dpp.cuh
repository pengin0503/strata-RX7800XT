// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: A
// @strata-lane: L8
//
// engine/include/strata/gfx1101/wave32_dpp.cuh
// Canonical AMD RDNA3 (gfx1101 / Wave32) zero-LDS DPP butterfly shuffles,
// reductions, argmax, and ballot compaction rank primitives.
//
// Strict RDNA3 hygiene:
//   - NEVER uses __builtin_amdgcn_mov_dpp.
//   - Always passes bound_ctrl=true to __builtin_amdgcn_update_dpp.
//   - Uses __builtin_amdgcn_permlanex16 for cross-half-wave (offset 16) exchange.
//   - Clean C++20 host fallback when !defined(__HIP_DEVICE_COMPILE__).
#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "strata/gfx1101/arch_and_mem.cuh"

namespace strata::gfx1101::wave32 {

inline constexpr int kWaveSize = strata::gfx1101::isa::kWaveSize;

/// Butterfly reduction stage order:
///   - Asc:  1 -> 2 -> 4 -> 8 -> 16
///   - Desc: 16 -> 8 -> 4 -> 2 -> 1
enum class ReduceOrder : uint8_t {
    Asc  = 0u,
    Desc = 1u,
};

// ============================================================================
// 1. Wave32 Zero-LDS DPP XOR Exchange (Offset in {1, 2, 4, 8, 16})
// ============================================================================

/// Exchanges a 32-bit value with lane `(lane_id ^ Off)` within a Wave32.
/// On GFX11 device: uses `__builtin_amdgcn_permlanex16` for Off==16 and
/// `__builtin_amdgcn_update_dpp(..., bound_ctrl=true)` for Off in {1,2,4,8}.
/// On host: returns `v` (single-lane identity).
template <int Off, bool BoundCtrl = false>
STRATA_GFX1101_HD uint32_t dpp_xor_b32(uint32_t v, uint32_t old_val = 0u) noexcept {
    static_assert(Off == 1 || Off == 2 || Off == 4 || Off == 8 || Off == 16,
                  "dpp_xor_b32<Off> requires Off in {1, 2, 4, 8, 16}");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (Off == 16) {
        return __builtin_amdgcn_permlanex16(
            old_val, v, 0x76543210u, 0xfedcba98u, false, BoundCtrl);
    } else {
        // DPP16 row_xmask (0x160 | Off), row_mask=0xF, bank_mask=0xF.
        // BoundCtrl=true zero-fills inactive lanes (safe for sums); BoundCtrl=false preserves old_val.
        return static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
            static_cast<int>(old_val),
            static_cast<int>(v),
            0x160 | Off,
            0xF,
            0xF,
            BoundCtrl));
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    (void)old_val;
    return static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), Off, kWaveSize));
#else
    (void)old_val;
    return v;
#endif
}

/// Typed FP32 convenience wrapper over `dpp_xor_b32<Off, BoundCtrl>`.
template <int Off, bool BoundCtrl = false>
STRATA_GFX1101_HD float dpp_xor_f32(float v, float old_val = 0.0f) noexcept {
    return std::bit_cast<float>(
        dpp_xor_b32<Off, BoundCtrl>(std::bit_cast<uint32_t>(v), std::bit_cast<uint32_t>(old_val)));
}

// ============================================================================
// 2. Wave32 / Sub-Warp FP32 Sum Reduction
// ============================================================================

/// Zero-LDS Wave32 / sub-warp FP32 sum reduction.
/// Supports SubWarp in {2, 4, 8, 16, 32} and Asc/Desc butterfly ordering.
/// On host: returns `v` (single-lane identity).
template <int SubWarp = 32, ReduceOrder Order = ReduceOrder::Desc>
STRATA_GFX1101_HD float reduce_sum_f32(float v) noexcept {
    static_assert(SubWarp == 2 || SubWarp == 4 || SubWarp == 8 ||
                  SubWarp == 16 || SubWarp == 32,
                  "reduce_sum_f32 requires SubWarp in {2, 4, 8, 16, 32}");
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Order == ReduceOrder::Desc) {
        if constexpr (SubWarp >= 32) v += dpp_xor_f32<16, true>(v, 0.0f);
        if constexpr (SubWarp >= 16) v += dpp_xor_f32<8, true>(v, 0.0f);
        if constexpr (SubWarp >= 8)  v += dpp_xor_f32<4, true>(v, 0.0f);
        if constexpr (SubWarp >= 4)  v += dpp_xor_f32<2, true>(v, 0.0f);
        if constexpr (SubWarp >= 2)  v += dpp_xor_f32<1, true>(v, 0.0f);
    } else {
        if constexpr (SubWarp >= 2)  v += dpp_xor_f32<1, true>(v, 0.0f);
        if constexpr (SubWarp >= 4)  v += dpp_xor_f32<2, true>(v, 0.0f);
        if constexpr (SubWarp >= 8)  v += dpp_xor_f32<4, true>(v, 0.0f);
        if constexpr (SubWarp >= 16) v += dpp_xor_f32<8, true>(v, 0.0f);
        if constexpr (SubWarp >= 32) v += dpp_xor_f32<16, true>(v, 0.0f);
    }
    return v;
#else
    return v;
#endif
}

// ============================================================================
// 3. Wave32 FP32 Max Reduction
// ============================================================================

/// Zero-LDS Wave32 FP32 max reduction with configurable butterfly order.
/// On host: returns `v` (single-lane identity).
template <ReduceOrder Order = ReduceOrder::Desc>
STRATA_GFX1101_HD float reduce_max_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Order == ReduceOrder::Desc) {
        v = fmaxf(v, dpp_xor_f32<16>(v, v));
        v = fmaxf(v, dpp_xor_f32<8>(v, v));
        v = fmaxf(v, dpp_xor_f32<4>(v, v));
        v = fmaxf(v, dpp_xor_f32<2>(v, v));
        v = fmaxf(v, dpp_xor_f32<1>(v, v));
    } else {
        v = fmaxf(v, dpp_xor_f32<1>(v, v));
        v = fmaxf(v, dpp_xor_f32<2>(v, v));
        v = fmaxf(v, dpp_xor_f32<4>(v, v));
        v = fmaxf(v, dpp_xor_f32<8>(v, v));
        v = fmaxf(v, dpp_xor_f32<16>(v, v));
    }
    return v;
#else
    return v;
#endif
}

// ============================================================================
// 4. Wave32 FP64 Sum Reduction (Two-Half 32-bit DPP Exchange)
// ============================================================================

namespace detail {

template <int Off>
STRATA_GFX1101_HD double dpp_xor_f64(double v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t bits = std::bit_cast<uint64_t>(v);
    const uint32_t lo = dpp_xor_b32<Off, true>(static_cast<uint32_t>(bits & 0xffffffffULL), 0u);
    const uint32_t hi = dpp_xor_b32<Off, true>(static_cast<uint32_t>(bits >> 32u), 0u);
    const uint64_t out = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
    return std::bit_cast<double>(out);
#else
    return v;
#endif
}

}  // namespace detail

/// Zero-LDS Wave32 FP64 sum reduction (descending 16 -> 8 -> 4 -> 2 -> 1).
/// On host: returns `v` (single-lane identity).
STRATA_GFX1101_HD double reduce_sum_f64(double v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    v += detail::dpp_xor_f64<16>(v);
    v += detail::dpp_xor_f64<8>(v);
    v += detail::dpp_xor_f64<4>(v);
    v += detail::dpp_xor_f64<2>(v);
    v += detail::dpp_xor_f64<1>(v);
    return v;
#else
    return v;
#endif
}

// ============================================================================
// 5. Wave32 Deterministic FP32 ArgMax
// ============================================================================

struct ArgMaxF32 {
    float   value = -std::numeric_limits<float>::infinity();
    int32_t index = -1;
};

/// Zero-LDS Wave32 argmax over `(val, idx)` with deterministic lowest-index
/// tie-breaking and NaN guard. On host: returns `{val, idx}`.
STRATA_GFX1101_HD ArgMaxF32 argmax_f32(float val, int32_t idx) noexcept {
    ArgMaxF32 best{val, idx};
#if defined(__HIP_DEVICE_COMPILE__)
    auto step = [&](auto off_tag) {
        constexpr int kOff = decltype(off_tag)::value;
        const float other_val = dpp_xor_f32<kOff>(best.value, best.value);
        const int32_t other_idx = static_cast<int32_t>(
            dpp_xor_b32<kOff>(static_cast<uint32_t>(best.index),
                              static_cast<uint32_t>(best.index)));
        const bool best_nan  = (best.value != best.value);
        const bool other_nan = (other_val != other_val);
        if (!other_nan &&
            (best_nan || other_val > best.value ||
             (other_val == best.value && other_idx < best.index))) {
            best.value = other_val;
            best.index = other_idx;
        }
    };
    step(std::integral_constant<int, 16>{});
    step(std::integral_constant<int, 8>{});
    step(std::integral_constant<int, 4>{});
    step(std::integral_constant<int, 2>{});
    step(std::integral_constant<int, 1>{});
#endif
    return best;
}

// ============================================================================
// 6. Wave32 Ballot Compaction Rank
// ============================================================================

/// Pure bitmask compaction rank helper: returns the number of set bits strictly
/// below `lane_id` in `wave_mask`, and optionally stores total popcount.
STRATA_GFX1101_HD constexpr uint32_t ballot_compact_rank_from_mask(
    uint32_t wave_mask,
    uint32_t lane_id,
    uint32_t* total_count = nullptr) noexcept {
    if (total_count != nullptr) {
        *total_count = static_cast<uint32_t>(std::popcount(wave_mask));
    }
    const uint32_t lower_mask =
        (lane_id == 0u) ? 0u : ((lane_id >= 32u) ? 0xffffffffu : ((1u << lane_id) - 1u));
    return static_cast<uint32_t>(std::popcount(wave_mask & lower_mask));
}

/// Computes the exclusive Wave32 compaction rank for lanes where `pred` is true
/// (number of lower-numbered lanes in the Wave32 with `pred == true`).
/// Optionally writes total count of matching lanes in the wave to `*total_count`.
/// On host: sets `*total_count = pred ? 1u : 0u` and returns `0u`.
STRATA_GFX1101_HD uint32_t ballot_compact_rank(
    bool pred,
    uint32_t lane_id,
    uint32_t* total_count = nullptr) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t raw_mask = __ballot(pred ? 1 : 0);
    if (total_count != nullptr) {
        *total_count = static_cast<uint32_t>(__popcll(raw_mask));
    }
    const uint64_t lower_mask =
        (lane_id == 0u) ? 0ULL : ((lane_id >= 64u) ? ~0ULL : ((1ULL << lane_id) - 1ULL));
    return static_cast<uint32_t>(__popcll(raw_mask & lower_mask));
#else
    (void)lane_id;
    if (total_count != nullptr) {
        *total_count = pred ? 1u : 0u;
    }
    return 0u;
#endif
}

}  // namespace strata::gfx1101::wave32

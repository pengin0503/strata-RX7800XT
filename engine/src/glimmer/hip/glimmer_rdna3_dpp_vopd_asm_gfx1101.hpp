#pragma once
// ============================================================================
// Muse Glimmer 1.5 — RDNA3 (gfx1101, Wave32, ROCm 10.2) Native DPP,
// v_dot2_f32_f16, and VOPD Dual-Max Inline ISA Header
//
// Namespace: strata::glimmer::rdna3_dpp
// Target:    AMD Radeon RX 7800 XT (gfx1101, Wave32, ROCm 10.2)
//
// Design notes:
//   - All inline ISA paths are guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with clean, warning-free portable C++20/HIP fallbacks outside __gfx1101__.
//   - rdna3_dot2_f32_f16 uses v_dot2_f32_f16 (2x FP16 MACs/instruction/lane =
//     64 FP16 ops/Wave32). NEVER uses raw v_dot4_i32_i8.
//   - rdna3_vopd_dual_max_f32 uses VOPD dual-issue v_dual_max_f32 for
//     simultaneous 2-row online-softmax max tracking.
//   - rdna3_dpp_row_shr_f32<Shift> uses v_mov_b32_dpp with row_shr:<Shift>,
//     row_mask:0xf, bank_mask:0xf (Shift in {1, 2, 4, 8}).
//   - rdna3_wave32_dpp_reduce_max_f32 performs a 5-stage zero-LDS Wave32 max
//     reduction: 4 intra-row DPP shifts (1, 2, 4, 8) + 1 cross-half XOR-16
//     exchange (ds_swizzle_b32 offset:0x401f, zero LDS), plus lane broadcast
//     on device so all 32 lanes observe the Wave32 maximum.
// ============================================================================

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::glimmer::rdna3_dpp {

// ============================================================================
// 1. Hardware Constants & Qualifier Macro
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kDppRowSize = 16U;
inline constexpr uint32_t kDppOpsPerDot2Wave32 = 64U;  // 2 FP16 MACs/lane * 32 lanes
inline constexpr uint16_t kSwizzleXor16Offset = 0x401FU;  // AND=0x1F, OR=0x00, XOR=16

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_RDNA3_DPP_INLINE __host__ __device__ __forceinline__
#elif defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define GLIMMER_RDNA3_DPP_INLINE __host__ __device__ inline
#else
#define GLIMMER_RDNA3_DPP_INLINE inline
#endif

// ============================================================================
// 2. Portable IEEE-754 Binary16 (FP16) Pack / Unpack Helpers
// ============================================================================
[[nodiscard]] constexpr float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
    uint32_t exp = static_cast<uint32_t>((h >> 10U) & 0x1FU);
    uint32_t mant = static_cast<uint32_t>(h & 0x03FFU);

    uint32_t out_bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            out_bits = sign;  // +/- 0.0
        } else {
            // Subnormal FP16 -> normal FP32
            exp = 1U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1U;
                --exp;
            }
            mant &= 0x03FFU;
            const uint32_t f32_exp = (exp + (127U - 15U)) << 23U;
            out_bits = sign | f32_exp | (mant << 13U);
        }
    } else if (exp == 31U) {
        // Inf or NaN
        out_bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        // Normal FP16 -> normal FP32
        const uint32_t f32_exp = (exp + (127U - 15U)) << 23U;
        out_bits = sign | f32_exp | (mant << 13U);
    }
    return std::bit_cast<float>(out_bits);
}

[[nodiscard]] constexpr uint16_t f32_to_fp16_bits_rne(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16U) & 0x8000U);
    const uint32_t abs_bits = bits & 0x7FFFFFFFU;
    const int32_t exp = static_cast<int32_t>((abs_bits >> 23U) & 0xFFU) - 127 + 15;
    const uint32_t mant = abs_bits & 0x007FFFFFU;

    // NaN / Inf
    if (((abs_bits >> 23U) & 0xFFU) == 0xFFU) {
        if (mant != 0U) {
            return static_cast<uint16_t>(sign | 0x7E00U | (mant >> 13U));
        }
        return static_cast<uint16_t>(sign | 0x7C00U);
    }

    // Overflow -> Inf
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }

    // Subnormal or underflow
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        const uint32_t full_mant = mant | 0x00800000U;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_way = 1U << (shift - 1U);
        const uint32_t rem_mask = (1U << shift) - 1U;
        const uint32_t rem = full_mant & rem_mask;
        uint32_t rounded = full_mant >> shift;
        if (rem > half_way || (rem == half_way && (rounded & 1U) != 0U)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    // Normal FP32 -> normal FP16 with round-to-nearest-even
    uint32_t h_exp = static_cast<uint32_t>(exp);
    uint32_t h_mant = mant >> 13U;
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (h_mant & 1U) != 0U)) {
        ++h_mant;
        if (h_mant == 0x0400U) {
            h_mant = 0U;
            ++h_exp;
            if (h_exp >= 31U) {
                return static_cast<uint16_t>(sign | 0x7C00U);
            }
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10U) | h_mant);
}

[[nodiscard]] constexpr uint32_t pack_2xf16(uint16_t lo, uint16_t hi) noexcept {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16U);
}

[[nodiscard]] constexpr uint32_t pack_2xf16_from_f32(float lo, float hi) noexcept {
    return pack_2xf16(f32_to_fp16_bits_rne(lo), f32_to_fp16_bits_rne(hi));
}

// ============================================================================
// 3. RDNA3 (gfx1101, Wave32) Native Inline ISA Primitives
// ============================================================================

// ----------------------------------------------------------------------------
// 3a. Packed FP16 Dot2: v_dot2_f32_f16
//     2x FP16 MACs per instruction per lane = 64 FP16 ops/Wave32.
//     NEVER uses raw v_dot4_i32_i8.
// ----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_RDNA3_DPP_INLINE float rdna3_dot2_f32_f16(
    float acc,
    uint32_t packed_a_2xf16,
    uint32_t packed_b_2xf16) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0"
                 : "+v"(acc)
                 : "v"(packed_a_2xf16), "v"(packed_b_2xf16));
    return acc;
#else
    const float a0 = fp16_bits_to_f32(static_cast<uint16_t>(packed_a_2xf16 & 0xFFFFU));
    const float a1 = fp16_bits_to_f32(static_cast<uint16_t>(packed_a_2xf16 >> 16U));
    const float b0 = fp16_bits_to_f32(static_cast<uint16_t>(packed_b_2xf16 & 0xFFFFU));
    const float b1 = fp16_bits_to_f32(static_cast<uint16_t>(packed_b_2xf16 >> 16U));
    // Matches v_dot2_f32_f16 accumulation in FP32
    const float out = std::fmaf(a0, b0, acc);
    return std::fmaf(a1, b1, out);
#endif
}

// ----------------------------------------------------------------------------
// 3b. Dual-Issue VOPD: v_dual_max_f32
//     Simultaneous 2-row online-softmax max tracking in a single Wave32 cycle.
// ----------------------------------------------------------------------------
GLIMMER_RDNA3_DPP_INLINE void rdna3_vopd_dual_max_f32(
    float& m0,
    float a0,
    float b0,
    float& m1,
    float a1,
    float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Let LLVM's RDNA3 VOPD pass pair into v_dual_max_f32 with valid even/odd dst & bank constraints.
    m0 = fmaxf(a0, b0);
    m1 = fmaxf(a1, b1);
#else
    m0 = std::fmaxf(a0, b0);
    m1 = std::fmaxf(a1, b1);
#endif
}

// ----------------------------------------------------------------------------
// 3c. DPP Intra-Row Shift: v_mov_b32_dpp row_shr:<Shift>
//     Each DPP row spans 16 lanes (0..15 and 16..31).
//     Supported shifts: {1, 2, 4, 8}.
//     Lanes shifted past the row start retain `val` via tied destination.
// ----------------------------------------------------------------------------
template <int Shift>
[[nodiscard]] GLIMMER_RDNA3_DPP_INLINE float rdna3_dpp_row_shr_f32(float val) noexcept {
    static_assert(Shift == 1 || Shift == 2 || Shift == 4 || Shift == 8,
                  "rdna3_dpp_row_shr_f32 Shift must be one of {1, 2, 4, 8}");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = val;
    if constexpr (Shift == 1) {
        asm volatile("v_mov_b32_dpp %0, %1 row_shr:1 row_mask:0xf bank_mask:0xf"
                     : "+v"(res)
                     : "v"(val));
    } else if constexpr (Shift == 2) {
        asm volatile("v_mov_b32_dpp %0, %1 row_shr:2 row_mask:0xf bank_mask:0xf"
                     : "+v"(res)
                     : "v"(val));
    } else if constexpr (Shift == 4) {
        asm volatile("v_mov_b32_dpp %0, %1 row_shr:4 row_mask:0xf bank_mask:0xf"
                     : "+v"(res)
                     : "v"(val));
    } else if constexpr (Shift == 8) {
        asm volatile("v_mov_b32_dpp %0, %1 row_shr:8 row_mask:0xf bank_mask:0xf"
                     : "+v"(res)
                     : "v"(val));
    }
    return res;
#else
    return val;
#endif
}

// ----------------------------------------------------------------------------
// 3d. Cross-Half Exchange (XOR-16) without LDS allocation
// ----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_RDNA3_DPP_INLINE float rdna3_cross_half_xor16_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = val;
    // Zero-LDS VALU cross-half identity exchange; pass selector constants in VGPRs
    // (VOP3 on gfx1101 permits at most one 32-bit literal constant).
    const uint32_t sel_lo = 0x76543210u;
    const uint32_t sel_hi = 0xfedcba98u;
    asm("v_permlanex16_b32 %0, %1, %2, %3"
        : "=v"(res)
        : "v"(val), "v"(sel_lo), "v"(sel_hi));
    return res;
#else
    return val;
#endif
}

// ----------------------------------------------------------------------------
// 3e. Wave32 5-Stage DPP Max Reduction (zero LDS)
//     Stage 1: row_shr:1
//     Stage 2: row_shr:2
//     Stage 3: row_shr:4
//     Stage 4: row_shr:8      -> lane 15 = max(0..15), lane 31 = max(16..31)
//     Stage 5: XOR-16 swizzle -> lanes 15 & 31 = max(0..31)
//     Broadcast lane 31 on device so every lane receives the exact Wave32 max.
// ----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_RDNA3_DPP_INLINE float rdna3_wave32_dpp_reduce_max_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float m = val;
    // bound_ctrl:0 preserves dst on OOB lanes (bound_ctrl:1 injects +0.0f, corrupting all-negative rows).
    asm("v_max_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(m));
    m = std::fmaxf(m, rdna3_cross_half_xor16_f32(m));
    return __builtin_amdgcn_readlane(m, 31);
#else
    float m = val;
    m = std::fmaxf(m, rdna3_dpp_row_shr_f32<1>(m));
    m = std::fmaxf(m, rdna3_dpp_row_shr_f32<2>(m));
    m = std::fmaxf(m, rdna3_dpp_row_shr_f32<4>(m));
    m = std::fmaxf(m, rdna3_dpp_row_shr_f32<8>(m));
    m = std::fmaxf(m, rdna3_cross_half_xor16_f32(m));
    return m;
#endif
}

// ============================================================================
// 4. Host-Callable C++20 Wave32 DPP & v_dot2_f32_f16 Simulators
// ============================================================================

// Single DPP row_shr:<Shift> step across 32 lanes (two 16-lane rows).
// Lanes with (lane % 16) < Shift retain their existing lane value.
template <int Shift>
[[nodiscard]] inline std::array<float, kWaveSize> simulate_wave32_dpp_row_shr(
    const std::array<float, kWaveSize>& lanes) noexcept {
    static_assert(Shift == 1 || Shift == 2 || Shift == 4 || Shift == 8,
                  "Shift must be one of {1, 2, 4, 8}");
    std::array<float, kWaveSize> out = lanes;
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
        const uint32_t lane_in_row = lane & (kDppRowSize - 1U);
        if (lane_in_row >= static_cast<uint32_t>(Shift)) {
            out[lane] = lanes[lane - static_cast<uint32_t>(Shift)];
        }
    }
    return out;
}

// Models the exact 5-stage DPP + cross-half exchange reduction WITHOUT final
// lane-31 broadcast. After stage 5, lanes 15 and 31 hold the Wave32 max.
[[nodiscard]] inline std::array<float, kWaveSize> simulate_wave32_dpp_reduce_max_raw(
    const std::array<float, kWaveSize>& input_lanes) noexcept {
    std::array<float, kWaveSize> m = input_lanes;

    auto apply_shift = [](const std::array<float, kWaveSize>& cur,
                          const std::array<float, kWaveSize>& shifted) noexcept {
        std::array<float, kWaveSize> next{};
        for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
            next[lane] = std::fmaxf(cur[lane], shifted[lane]);
        }
        return next;
    };

    m = apply_shift(m, simulate_wave32_dpp_row_shr<1>(m));
    m = apply_shift(m, simulate_wave32_dpp_row_shr<2>(m));
    m = apply_shift(m, simulate_wave32_dpp_row_shr<4>(m));
    m = apply_shift(m, simulate_wave32_dpp_row_shr<8>(m));

    // Stage 5: cross-half XOR-16 exchange (ds_swizzle_b32 offset:0x401f)
    std::array<float, kWaveSize> stage5{};
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
        stage5[lane] = std::fmaxf(m[lane], m[lane ^ 16U]);
    }
    return stage5;
}

// Full 5-stage DPP Wave32 max reduction with lane-31 broadcast across all 32 lanes.
[[nodiscard]] inline std::array<float, kWaveSize> simulate_wave32_dpp_reduce_max(
    const std::array<float, kWaveSize>& input_lanes) noexcept {
    const std::array<float, kWaveSize> stage5 = simulate_wave32_dpp_reduce_max_raw(input_lanes);
    const float wave_max = stage5[31U];
    std::array<float, kWaveSize> out{};
    out.fill(wave_max);
    return out;
}

#ifndef __HIP_DEVICE_COMPILE__
// Simulates 32-lane parallel v_dot2_f32_f16 execution (64 FP16 MACs/Wave32).
[[nodiscard]] inline std::array<float, kWaveSize> simulate_wave32_dot2_f16(
    const std::array<float, kWaveSize>& acc_lanes,
    const std::array<uint32_t, kWaveSize>& packed_a_lanes,
    const std::array<uint32_t, kWaveSize>& packed_b_lanes) noexcept {
    std::array<float, kWaveSize> out{};
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
        out[lane] = rdna3_dot2_f32_f16(
            acc_lanes[lane], packed_a_lanes[lane], packed_b_lanes[lane]);
    }
    return out;
}
#endif

}  // namespace strata::glimmer::rdna3_dpp

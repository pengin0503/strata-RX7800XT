#pragma once
// ============================================================================
// Muse Glimmer 1.5 — Phase 14: RDNA3 (gfx1101, Wave32, ROCm 10.2)
// Native VOPD Dual-Dot2 + v_bfe_u32 K-Quant Unpack + Zero-LDS DPP Sum ISA Header
//
// Namespace: strata::glimmer::rdna3_p14
// Target:    AMD Radeon RX 7800 XT (gfx1101, Wave32, ROCm 10.2)
//
// Design notes:
//   - All inline ISA paths are guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with clean, warning-free portable C++20/HIP fallbacks outside __gfx1101__.
//   - rdna3_vopd_dual_dot2acc_f32_f16 emits dual-issue VOPD:
//       v_dual_dot2acc_f32_f16 %0, %2, %3 :: v_dual_dot2acc_f32_f16 %1, %4, %5
//     achieving 4 FP16 MACs/cycle/lane = 128 FP16 ops/cycle/Wave32.
//     NEVER uses raw v_dot4_i32_i8.
//   - rdna3_bfe_u32 emits hardware v_bfe_u32 for branchless Q4_K / Q5_K / Q2_K /
//     TurboQuant 2-bit bitfield unpacking.
//   - rdna3_wave32_dpp_reduce_sum_f32 performs a 5-stage zero-LDS Wave32 sum
//     reduction: 4 intra-row DPP shifts (row_shr:1, 2, 4, 8 with bound_ctrl:1
//     zero-fill for additive identity) + 1 cross-half ds_swizzle_b32
//     offset:0x401f + __builtin_amdgcn_readlane(s, 31) (0 B LDS).
// ============================================================================

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::rdna3_p14 {

// ============================================================================
// 1. Hardware Constants & Qualifier Macro
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kDppRowSize = 16U;
inline constexpr uint32_t kDualDot2OpsPerLane = 4U;      // 2x v_dual_dot2acc_f32_f16
inline constexpr uint32_t kDualDot2OpsPerWave32 = 128U;  // 4 FP16 MACs/lane * 32 lanes
inline constexpr uint16_t kSwizzleXor16Offset = 0x401FU; // AND=0x1F, OR=0x00, XOR=16
inline constexpr uint32_t kLdsBytesPerReduce = 0U;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_RDNA3_P14_INLINE __host__ __device__ __forceinline__
#elif defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define GLIMMER_RDNA3_P14_INLINE __host__ __device__ inline
#else
#define GLIMMER_RDNA3_P14_INLINE inline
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
        out_bits = sign | 0x7F800000U | (mant << 13U);
    } else {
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

    if (((abs_bits >> 23U) & 0xFFU) == 0xFFU) {
        if (mant != 0U) {
            return static_cast<uint16_t>(sign | 0x7E00U | (mant >> 13U));
        }
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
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
// 3a. Dual-Issue VOPD: v_dual_dot2acc_f32_f16
//     Executes 2x (2 FP16 MACs) per lane in 1 cycle = 128 FP16 ops/cycle/Wave32.
//     NEVER uses raw v_dot4_i32_i8.
// ----------------------------------------------------------------------------
GLIMMER_RDNA3_P14_INLINE void rdna3_vopd_dual_dot2acc_f32_f16(
    float& acc0,
    uint32_t a0,
    uint32_t b0,
    float& acc1,
    uint32_t a1,
    uint32_t b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Use LLVM fdot2 builtins so the RDNA3 VOPD pass pairs into v_dual_dot2acc_f32_f16
    // while respecting even/odd dst and VGPR bank constraints.
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    f16x2_t va0, vb0, va1, vb1;
    __builtin_memcpy(&va0, &a0, sizeof(va0));
    __builtin_memcpy(&vb0, &b0, sizeof(vb0));
    __builtin_memcpy(&va1, &a1, sizeof(va1));
    __builtin_memcpy(&vb1, &b1, sizeof(vb1));
    acc0 = __builtin_amdgcn_fdot2(va0, vb0, acc0, false);
    acc1 = __builtin_amdgcn_fdot2(va1, vb1, acc1, false);
#else
    const float a0_lo = fp16_bits_to_f32(static_cast<uint16_t>(a0 & 0xFFFFU));
    const float a0_hi = fp16_bits_to_f32(static_cast<uint16_t>(a0 >> 16U));
    const float b0_lo = fp16_bits_to_f32(static_cast<uint16_t>(b0 & 0xFFFFU));
    const float b0_hi = fp16_bits_to_f32(static_cast<uint16_t>(b0 >> 16U));
    acc0 = std::fmaf(a0_hi, b0_hi, std::fmaf(a0_lo, b0_lo, acc0));

    const float a1_lo = fp16_bits_to_f32(static_cast<uint16_t>(a1 & 0xFFFFU));
    const float a1_hi = fp16_bits_to_f32(static_cast<uint16_t>(a1 >> 16U));
    const float b1_lo = fp16_bits_to_f32(static_cast<uint16_t>(b1 & 0xFFFFU));
    const float b1_hi = fp16_bits_to_f32(static_cast<uint16_t>(b1 >> 16U));
    acc1 = std::fmaf(a1_hi, b1_hi, std::fmaf(a1_lo, b1_lo, acc1));
#endif
}

// ----------------------------------------------------------------------------
// 3b. Hardware Bitfield Extract: v_bfe_u32
//     For branchless Q4_K / Q5_K / Q2_K / TurboQuant 2-bit unpacking.
// ----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_RDNA3_P14_INLINE uint32_t rdna3_bfe_u32(
    uint32_t src,
    uint32_t offset,
    uint32_t width) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t dst = 0U;
    asm volatile("v_bfe_u32 %0, %1, %2, %3"
                 : "=v"(dst)
                 : "v"(src), "v"(offset), "v"(width));
    return dst;
#else
    const uint32_t off = offset & 31U;
    const uint32_t w = width & 31U;
    if (w == 0U) {
        return 0U;
    }
    if (off + w >= 32U) {
        return src >> off;
    }
    const uint32_t mask = (1U << w) - 1U;
    return (src >> off) & mask;
#endif
}

// ----------------------------------------------------------------------------
// 3c. DPP Intra-Row Shift with zero-fill (bound_ctrl:1) for Sum Reduction
//     Each DPP row spans 16 lanes (0..15 and 16..31).
//     Supported shifts: {1, 2, 4, 8}.
// ----------------------------------------------------------------------------
template <int Shift>
[[nodiscard]] GLIMMER_RDNA3_P14_INLINE float rdna3_dpp_row_shr_zero_f32(float val) noexcept {
    static_assert(Shift == 1 || Shift == 2 || Shift == 4 || Shift == 8,
                  "rdna3_dpp_row_shr_zero_f32 Shift must be one of {1, 2, 4, 8}");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = 0.0f;
    if constexpr (Shift == 1) {
        asm volatile("v_mov_b32_dpp %0, %1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(res)
                     : "v"(val));
    } else if constexpr (Shift == 2) {
        asm volatile("v_mov_b32_dpp %0, %1 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(res)
                     : "v"(val));
    } else if constexpr (Shift == 4) {
        asm volatile("v_mov_b32_dpp %0, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(res)
                     : "v"(val));
    } else if constexpr (Shift == 8) {
        asm volatile("v_mov_b32_dpp %0, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(res)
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
[[nodiscard]] GLIMMER_RDNA3_P14_INLINE float rdna3_cross_half_xor16_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = 0.0f;
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x401f\n\ts_waitcnt lgkmcnt(0)"
                 : "=v"(res)
                 : "v"(val));
    return res;
#else
    return val;
#endif
}

// ----------------------------------------------------------------------------
// 3e. Wave32 5-Stage DPP Sum Reduction (0 B LDS)
//     Stage 1..4: row_shr:1, 2, 4, 8 -> lane 15 = sum(0..15), lane 31 = sum(16..31)
//     Stage 5:    ds_swizzle_b32 offset:0x401f -> lane 31 = sum(0..31)
//     Broadcast:  __builtin_amdgcn_readlane(s, 31) -> all 32 lanes get sum(0..31)
// ----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_RDNA3_P14_INLINE float rdna3_wave32_dpp_reduce_sum_f32(float val) noexcept {
    float s = val;
    s += rdna3_dpp_row_shr_zero_f32<1>(s);
    s += rdna3_dpp_row_shr_zero_f32<2>(s);
    s += rdna3_dpp_row_shr_zero_f32<4>(s);
    s += rdna3_dpp_row_shr_zero_f32<8>(s);
    s += rdna3_cross_half_xor16_f32(s);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    s = __builtin_amdgcn_readlane(s, 31);
#endif
    return s;
}

// ============================================================================
// 4. Host-Callable C++20 Wave32 Simulators
// ============================================================================

struct Wave32DualDot2Result {
    std::array<float, kWaveSize> acc0{};
    std::array<float, kWaveSize> acc1{};
};

#ifndef __HIP_DEVICE_COMPILE__
// Simulates 32-lane parallel v_dual_dot2acc_f32_f16 execution
// (4 FP16 MACs/cycle/lane = 128 FP16 ops/cycle/Wave32).
[[nodiscard]] inline Wave32DualDot2Result simulate_wave32_dual_dot2(
    const std::array<float, kWaveSize>& init_acc0,
    const std::array<uint32_t, kWaveSize>& a0,
    const std::array<uint32_t, kWaveSize>& b0,
    const std::array<float, kWaveSize>& init_acc1,
    const std::array<uint32_t, kWaveSize>& a1,
    const std::array<uint32_t, kWaveSize>& b1) noexcept {
    Wave32DualDot2Result out{init_acc0, init_acc1};
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
        rdna3_vopd_dual_dot2acc_f32_f16(
            out.acc0[lane], a0[lane], b0[lane],
            out.acc1[lane], a1[lane], b1[lane]);
    }
    return out;
}
#endif

// Single DPP row_shr:<Shift> with bound_ctrl:1 zero-fill across 32 lanes.
template <int Shift>
[[nodiscard]] inline std::array<float, kWaveSize> simulate_wave32_dpp_row_shr_zero(
    const std::array<float, kWaveSize>& lanes) noexcept {
    static_assert(Shift == 1 || Shift == 2 || Shift == 4 || Shift == 8,
                  "Shift must be one of {1, 2, 4, 8}");
    std::array<float, kWaveSize> out{};
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
        const uint32_t lane_in_row = lane & (kDppRowSize - 1U);
        if (lane_in_row >= static_cast<uint32_t>(Shift)) {
            out[lane] = lanes[lane - static_cast<uint32_t>(Shift)];
        } else {
            out[lane] = 0.0f;
        }
    }
    return out;
}

// Simulates the exact 5-stage zero-LDS DPP sum reduction:
//   row_shr:1 -> row_shr:2 -> row_shr:4 -> row_shr:8 -> XOR-16 -> readlane(31).
[[nodiscard]] inline std::array<float, kWaveSize> simulate_wave32_dpp_reduce_sum(
    const std::array<float, kWaveSize>& input_lanes) noexcept {
    std::array<float, kWaveSize> s = input_lanes;

    auto add_shift = [](const std::array<float, kWaveSize>& cur,
                        const std::array<float, kWaveSize>& shifted) noexcept {
        std::array<float, kWaveSize> next{};
        for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
            next[lane] = cur[lane] + shifted[lane];
        }
        return next;
    };

    s = add_shift(s, simulate_wave32_dpp_row_shr_zero<1>(s));
    s = add_shift(s, simulate_wave32_dpp_row_shr_zero<2>(s));
    s = add_shift(s, simulate_wave32_dpp_row_shr_zero<4>(s));
    s = add_shift(s, simulate_wave32_dpp_row_shr_zero<8>(s));

    // Stage 5: cross-half XOR-16 exchange (ds_swizzle_b32 offset:0x401f)
    std::array<float, kWaveSize> stage5{};
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
        stage5[lane] = s[lane] + s[lane ^ 16U];
    }

    // Broadcast lane 31 (__builtin_amdgcn_readlane(s, 31))
    const float wave_sum = stage5[31U];
    std::array<float, kWaveSize> out{};
    out.fill(wave_sum);
    return out;
}

#ifndef __HIP_DEVICE_COMPILE__
// Unpacks 8 packed 4-bit Q4_K nibbles from a 32-bit word via rdna3_bfe_u32.
[[nodiscard]] inline std::array<uint8_t, 8U> simulate_bfe_unpack_q4k_nibbles(
    uint32_t packed_word) noexcept {
    std::array<uint8_t, 8U> nibbles{};
    for (uint32_t i = 0U; i < 8U; ++i) {
        nibbles[i] = static_cast<uint8_t>(rdna3_bfe_u32(packed_word, i * 4U, 4U));
    }
    return nibbles;
}
#endif

}  // namespace strata::glimmer::rdna3_p14

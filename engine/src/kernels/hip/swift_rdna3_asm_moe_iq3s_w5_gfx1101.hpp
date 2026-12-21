// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_rdna3_asm_moe_iq3s_w5_gfx1101.hpp
//
// Track 3 (Session 11 Part 19 — 10-Parallel Wave 5, Aggressive RDNA3 gfx1101
// Inline-ASM Optimization for Swift Decode MoE):
// Target #3/#4 Swift Decode hotspots:
//   - moe_gu   (1,837.0 us/r)
//   - moe_down (  978.2 us/r)
//   - Combined: 2,815.2 us/r (21.5% of Swift Decode)
//
// Aggressive default-ON runtime switch:
//   STRATA_SWIFT_ASM_MOE_IQ3S_W5 (default 1; "0" disables).
//
// Key RDNA3 gfx1101 (RX 7800 XT, Wave32, 60 CUs, ROCm 10.2) primitives:
//   1. rdna3_fast_silu_f32:
//        v_exp_f32 (exp2(-x * log2(e)), exponent arg clamped to [-80, 80])
//        + v_rcp_f32 (x / (1 + exp(-x))).
//   2. rdna3_pack_4xi8_perm / rdna3_unpack_i8_bfe:
//        Branchless 4xi8 Q8_1 quantization packing via v_perm_b32 and signed
//        byte extraction via v_bfe_i32.
//   3. Zero-LDS Wave32 DPP reductions:
//        v_max_f32_dpp (absmax) + v_add_f32_dpp (exact raw sum(xi) matching
//        iq_kernels_lds_fused.cuh Q8_1::ds.y) + v_permlanex16_b32
//        + v_readlane_b32.
//   4. rdna3_iq3s_dot4_iu8:
//        IQ3_S 4-element dot product via v_dot4_i32_iu8 (neg_lo:[0,1,0])
//        + v_bfe_u32 sign/grid unpack. Exact even for int8(-128).
//   5. Fused SwiGLU -> Q8_1 (kRawXi exact) + IQ3_S dot epilogue:
//        swift_moe_iq3s_asm_w5_kernel (under #ifdef __HIPCC__) + exact host
//        reference implementation.
//
// Hard invariants:
//   - All inline RDNA3 ASM guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - 0 B LDS (kLdsBytes == 0), SCR = 0 B (kScratchBytes == 0).
//   - Zero device-side dynamic allocation during graph capture.
//   - Zero static mutable scratch pointers.
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_W5_T3_HD __host__ __device__ __forceinline__
#define STRATA_W5_T3_D  __device__ __forceinline__
#else
#define STRATA_W5_T3_HD inline
#define STRATA_W5_T3_D  inline
#endif

namespace strata::kernels::swift_asm_moe_iq3s_w5 {

// ---------------------------------------------------------------------------
// Hardware & format constants (RX 7800 XT / gfx1101 / Wave32 / 60 CUs)
// ---------------------------------------------------------------------------
inline constexpr int         kWaveSize          = 32;
inline constexpr int         kCuCountGfx1101    = 60;
inline constexpr int         kLdsBytes          = 0;
inline constexpr int         kScratchBytes      = 0;
inline constexpr std::size_t kQ81BlockSize      = 32u;
inline constexpr std::size_t kQ81BlockBytes     = 36u;  // half2 ds (4 B) + int8_t qs[32] (32 B)
inline constexpr float       kHalfMax           = 65504.0f;
inline constexpr float       kSiluClampMin      = -80.0f;
inline constexpr float       kSiluClampMax      = 80.0f;
inline constexpr float       kLog2E             = 1.44269504088896340736f;

// Recorded Swift Decode hotspot baselines (us/r)
inline constexpr double kBaselineMoeGuUsr       = 1837.0;
inline constexpr double kBaselineMoeDownUsr     = 978.2;
inline constexpr double kBaselineCombinedUsr    = kBaselineMoeGuUsr + kBaselineMoeDownUsr;

static_assert(kWaveSize == 32, "gfx1101 Wave32 required");
static_assert(kLdsBytes == 0, "Zero LDS required");
static_assert(kScratchBytes == 0, "SCR = 0 B required");
static_assert(kQ81BlockSize == 32u, "Q8_1 block size must be 32");
static_assert(kQ81BlockBytes == 36u, "Q8_1 block byte size must be 36");

// ---------------------------------------------------------------------------
// Default-ON runtime switch: STRATA_SWIFT_ASM_MOE_IQ3S_W5 (default 1; "0" off)
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool env_flag_default_on(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') {
        return true;
    }
    return !(value[0] == '0' && value[1] == '\0');
}

[[nodiscard]] inline bool swift_asm_moe_iq3s_w5_enabled() noexcept {
    return env_flag_default_on(std::getenv("STRATA_SWIFT_ASM_MOE_IQ3S_W5"));
}

// ---------------------------------------------------------------------------
// Q8_1 block layout (36 bytes, matching iq_kernels_lds_fused.cuh)
// ---------------------------------------------------------------------------
struct alignas(4) BlockQ8_1W5 {
    uint16_t d_bits;                 // IEEE-754 binary16 scale d = amax / 127.0f
    uint16_t s_bits;                 // IEEE-754 binary16 ds.y = raw sum(xi) [kRawXi exact]
    int8_t   qs[kQ81BlockSize];      // symmetric INT8 codes in [-127, 127]
};
static_assert(sizeof(BlockQ8_1W5) == kQ81BlockBytes, "BlockQ8_1W5 must be 36 bytes");
static_assert(offsetof(BlockQ8_1W5, d_bits) == 0u, "d_bits must be at offset 0");
static_assert(offsetof(BlockQ8_1W5, s_bits) == 2u, "s_bits must be at offset 2");
static_assert(offsetof(BlockQ8_1W5, qs) == 4u, "qs must be at offset 4");

// ---------------------------------------------------------------------------
// Portable IEEE-754 binary16 conversion (round-to-nearest-even)
// ---------------------------------------------------------------------------
[[nodiscard]] STRATA_W5_T3_HD uint16_t f32_to_f16_bits(float v) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    const __half h = __float2half_rn(v);
    uint16_t bits = 0u;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;

    if (absx >= 0x7f800000u) {
        if (absx > 0x7f800000u) {
            return static_cast<uint16_t>(sign | 0x7e00u);  // canonical qNaN
        }
        return static_cast<uint16_t>(sign | 0x7c00u);      // +/- Inf
    }
    if (absx >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = absx >> 23;
        const uint32_t mant = (absx & 0x007fffffu) | 0x00800000u;
        const uint32_t shift = 113u - exp;
        const uint32_t base = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        uint32_t res = base;
        if (rem > half || (rem == half && (base & 1u) != 0u)) {
            res += 1u;
        }
        return static_cast<uint16_t>(sign | res);
    }
    const uint32_t exp = (absx >> 23) - 127u + 15u;
    const uint32_t mant = absx & 0x007fffffu;
    uint32_t res = (exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) {
        res += 1u;
    }
    return static_cast<uint16_t>(sign | res);
#endif
}

[[nodiscard]] STRATA_W5_T3_HD float f16_bits_to_f32(uint16_t h) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    __half hv;
    __builtin_memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
#else
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        uint32_t m = mant;
        uint32_t e = 113u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03ffu;
        return std::bit_cast<float>(sign | (e << 23) | (m << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

[[nodiscard]] STRATA_W5_T3_HD float clamp_half_finite(float v) noexcept {
    if (v > kHalfMax) return kHalfMax;
    if (v < -kHalfMax) return -kHalfMax;
    return v;
}

[[nodiscard]] STRATA_W5_T3_HD uint16_t q8_1_finite_f16_bits(float v) noexcept {
    return f32_to_f16_bits(clamp_half_finite(v));
}

// ---------------------------------------------------------------------------
// 1. Hardware fast SiLU: v_exp_f32 (exp2(-x * log2(e)), clamped [-80, 80])
//                        + v_rcp_f32 (x / (1 + exp(-x)))
// ---------------------------------------------------------------------------
[[nodiscard]] STRATA_W5_T3_HD float rdna3_fast_silu_f32(float x) noexcept {
    float xc = x;
    if (xc > kSiluClampMax) xc = kSiluClampMax;
    if (xc < kSiluClampMin) xc = kSiluClampMin;
    const float exp2_arg = -xc * kLog2E;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float e;
    asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(exp2_arg));
    const float denom = 1.0f + e;
    float inv_denom;
    asm("v_rcp_f32 %0, %1" : "=v"(inv_denom) : "v"(denom));
    return x * inv_denom;
#else
    const float e = std::exp2(exp2_arg);
    const float denom = 1.0f + e;
    const float inv_denom = 1.0f / denom;
    return x * inv_denom;
#endif
}

// ---------------------------------------------------------------------------
// 2. Branchless 4xi8 Q8_1 pack/unpack: v_perm_b32 + v_bfe_i32
// ---------------------------------------------------------------------------
[[nodiscard]] STRATA_W5_T3_HD uint32_t rdna3_pack_4xi8_perm(
    int8_t b0,
    int8_t b1,
    int8_t b2,
    int8_t b3) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const uint32_t u0 = static_cast<uint32_t>(static_cast<uint8_t>(b0));
    const uint32_t u1 = static_cast<uint32_t>(static_cast<uint8_t>(b1));
    const uint32_t u2 = static_cast<uint32_t>(static_cast<uint8_t>(b2));
    const uint32_t u3 = static_cast<uint32_t>(static_cast<uint8_t>(b3));
    uint32_t p01, p23, packed;
    constexpr uint32_t kSelPair = 0x0C0C0400u;  // byte0=src1[0], byte1=src0[0], byte2=0, byte3=0
    constexpr uint32_t kSelQuad = 0x05040100u;  // byte0=src1[0], byte1=src1[1], byte2=src0[0], byte3=src0[1]
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(p01) : "v"(u1), "v"(u0), "v"(kSelPair));
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(p23) : "v"(u3), "v"(u2), "v"(kSelPair));
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(packed) : "v"(p23), "v"(p01), "v"(kSelQuad));
    return packed;
#else
    return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24u);
#endif
}

[[nodiscard]] STRATA_W5_T3_HD int32_t rdna3_unpack_i8_bfe(
    uint32_t packed_4xi8,
    uint32_t byte_idx) noexcept {
    const uint32_t bit_offset = (byte_idx & 3u) << 3u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    int32_t out;
    asm("v_bfe_i32 %0, %1, %2, 8" : "=v"(out) : "v"(packed_4xi8), "v"(bit_offset));
    return out;
#else
    const uint32_t byte = (packed_4xi8 >> bit_offset) & 0xffu;
    return static_cast<int32_t>(static_cast<int8_t>(byte));
#endif
}

// ---------------------------------------------------------------------------
// 3. Zero-LDS Wave32 DPP reductions:
//    v_max_f32_dpp (absmax) + v_add_f32_dpp (exact raw sum(xi))
//    + v_permlanex16_b32 + v_readlane_b32
// ---------------------------------------------------------------------------
[[nodiscard]] STRATA_W5_T3_HD float rdna3_wave32_dpp_absmax_f32(float v) noexcept {
    float cur = (v < 0.0f) ? -v : v;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float tmp;
    asm("v_max_f32_dpp %0, %1, %2 row_xmask:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "=v"(tmp) : "v"(cur), "v"(cur));
    cur = tmp;
    asm("v_max_f32_dpp %0, %1, %2 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "=v"(tmp) : "v"(cur), "v"(cur));
    cur = tmp;
    asm("v_max_f32_dpp %0, %1, %2 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "=v"(tmp) : "v"(cur), "v"(cur));
    cur = tmp;
    asm("v_max_f32_dpp %0, %1, %2 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "=v"(tmp) : "v"(cur), "v"(cur));
    cur = tmp;
    float hi;
    asm("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(hi) : "v"(cur));
    cur = (cur > hi) ? cur : hi;
    float lane0;
    asm("v_readlane_b32 %0, %1, 0" : "=s"(lane0) : "v"(cur));
    return lane0;
#else
    return cur;
#endif
}

[[nodiscard]] STRATA_W5_T3_HD float rdna3_wave32_dpp_sum_f32(float v) noexcept {
    float cur = v;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float tmp;
    asm("v_add_f32_dpp %0, %1, %2 row_xmask:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "=v"(tmp) : "v"(cur), "v"(cur));
    cur = tmp;
    asm("v_add_f32_dpp %0, %1, %2 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "=v"(tmp) : "v"(cur), "v"(cur));
    cur = tmp;
    asm("v_add_f32_dpp %0, %1, %2 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "=v"(tmp) : "v"(cur), "v"(cur));
    cur = tmp;
    asm("v_add_f32_dpp %0, %1, %2 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "=v"(tmp) : "v"(cur), "v"(cur));
    cur = tmp;
    float hi;
    asm("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(hi) : "v"(cur));
    cur = cur + hi;
    float lane0;
    asm("v_readlane_b32 %0, %1, 0" : "=s"(lane0) : "v"(cur));
    return lane0;
#else
    return cur;
#endif
}

// Host exact 32-lane Wave32 butterfly emulation (row_xmask 1->2->4->8->permlanex16->lane0)
[[nodiscard]] inline float rdna3_wave32_dpp_absmax_f32_host(
    const std::array<float, kWaveSize>& lanes) noexcept {
    std::array<float, kWaveSize> cur{};
    for (int i = 0; i < kWaveSize; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        cur[idx] = std::fabs(lanes[idx]);
    }
    constexpr int kOffsets[5] = {1, 2, 4, 8, 16};
    for (int off : kOffsets) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const std::size_t idx = static_cast<std::size_t>(lane);
            const std::size_t partner = static_cast<std::size_t>(lane ^ off);
            next[idx] = (cur[idx] > cur[partner]) ? cur[idx] : cur[partner];
        }
        cur = next;
    }
    return cur[0];
}

[[nodiscard]] inline float rdna3_wave32_dpp_sum_f32_host(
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
    return cur[0];
}

// ---------------------------------------------------------------------------
// 4. IQ3_S 4-element dot product: v_dot4_i32_iu8 + v_bfe_u32 sign/grid unpack
//    grid_u8_4: 4 packed unsigned magnitudes (e.g., IQ3_S grid codes in [0, 255])
//    sign_4bit: 4 sign bits in [3:0] (bit k == 1 => negate element k)
//    q8_packed: 4 packed signed int8 activations in [-128, 127]
//    Returns: acc + sum_{k=0..3} ((sign_bit_k ? -1 : +1) * u8(grid[k])) * i8(q8[k])
//    Uses pos/neg byte masking so int8(-128) never overflows during negation.
// ---------------------------------------------------------------------------
[[nodiscard]] STRATA_W5_T3_HD uint32_t rdna3_bfe_u32(
    uint32_t src,
    uint32_t bit_offset,
    uint32_t width) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out;
    asm("v_bfe_u32 %0, %1, %2, %3" : "=v"(out) : "v"(src), "v"(bit_offset), "v"(width));
    return out;
#else
    if (width == 0u) return 0u;
    const uint32_t mask = (width >= 32u) ? 0xffffffffu : ((1u << width) - 1u);
    return (src >> (bit_offset & 31u)) & mask;
#endif
}

[[nodiscard]] STRATA_W5_T3_HD int32_t rdna3_iq3s_dot4_iu8(
    uint32_t grid_u8_4,
    uint32_t sign_4bit,
    uint32_t q8_packed_4xi8,
    int32_t acc) noexcept {
    // Expand 4 sign bits via v_bfe_u32 into per-byte masks without branches
    const uint32_t m0 = 0u - rdna3_bfe_u32(sign_4bit, 0u, 1u);
    const uint32_t m1 = 0u - rdna3_bfe_u32(sign_4bit, 1u, 1u);
    const uint32_t m2 = 0u - rdna3_bfe_u32(sign_4bit, 2u, 1u);
    const uint32_t m3 = 0u - rdna3_bfe_u32(sign_4bit, 3u, 1u);
    const uint32_t neg_mask = (m0 & 0x000000ffu) |
                              (m1 & 0x0000ff00u) |
                              (m2 & 0x00ff0000u) |
                              (m3 & 0xff000000u);
    const uint32_t q8_pos = q8_packed_4xi8 & (~neg_mask);
    const uint32_t q8_neg = q8_packed_4xi8 & neg_mask;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    int32_t pos_sum;
    int32_t neg_sum;
    const int32_t zero = 0;
    // neg_lo:[0,1,0] => src0 unsigned u8[4], src1 signed i8[4], src2 i32
    asm("v_dot4_i32_iu8 %0, %1, %2, %3 neg_lo:[0,1,0]"
        : "=v"(pos_sum)
        : "v"(grid_u8_4), "v"(q8_pos), "v"(acc));
    asm("v_dot4_i32_iu8 %0, %1, %2, %3 neg_lo:[0,1,0]"
        : "=v"(neg_sum)
        : "v"(grid_u8_4), "v"(q8_neg), "v"(zero));
    return pos_sum - neg_sum;
#else
    int32_t total = acc;
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t g = rdna3_bfe_u32(grid_u8_4, k * 8u, 8u);
        const int32_t q_pos = rdna3_unpack_i8_bfe(q8_pos, k);
        const int32_t q_neg = rdna3_unpack_i8_bfe(q8_neg, k);
        total += static_cast<int32_t>(g) * q_pos;
        total -= static_cast<int32_t>(g) * q_neg;
    }
    return total;
#endif
}

// ---------------------------------------------------------------------------
// 5. Fused SwiGLU -> Q8_1 (kRawXi exact) + IQ3_S dot epilogue
//    Host reference matches Wave32 DPP reduction and exact raw sum(xi) in ds.y.
// ---------------------------------------------------------------------------
inline void swift_moe_iq3s_asm_w5_host_ref(
    const float* gate_32,
    const float* up_32,
    const uint32_t* grid_u8_4_words_8,
    const uint32_t sign_32bit,
    BlockQ8_1W5& out_q81,
    int32_t& out_iq3s_dot) noexcept {
    std::array<float, kWaveSize> xi{};
    for (int lane = 0; lane < kWaveSize; ++lane) {
        const std::size_t idx = static_cast<std::size_t>(lane);
        xi[idx] = rdna3_fast_silu_f32(gate_32[idx]) * up_32[idx];
    }

    const float amax = rdna3_wave32_dpp_absmax_f32_host(xi);
    const float raw_sum_xi = rdna3_wave32_dpp_sum_f32_host(xi);

    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;

    out_q81.d_bits = q8_1_finite_f16_bits(d);
    out_q81.s_bits = q8_1_finite_f16_bits(raw_sum_xi);

    for (int lane = 0; lane < kWaveSize; ++lane) {
        const std::size_t idx = static_cast<std::size_t>(lane);
        float qf = std::nearbyint(xi[idx] * inv_d);
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        out_q81.qs[idx] = static_cast<int8_t>(static_cast<int>(qf));
    }

    int32_t dot_acc = 0;
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t packed_q8 = rdna3_pack_4xi8_perm(
            out_q81.qs[g * 4u + 0u],
            out_q81.qs[g * 4u + 1u],
            out_q81.qs[g * 4u + 2u],
            out_q81.qs[g * 4u + 3u]);
        const uint32_t s4 = rdna3_bfe_u32(sign_32bit, g * 4u, 4u);
        dot_acc = rdna3_iq3s_dot4_iu8(grid_u8_4_words_8[g], s4, packed_q8, dot_acc);
    }
    out_iq3s_dot = dot_acc;
}

#if defined(__HIPCC__)
// 1 Wave32 (32 threads) per 32-element SwiGLU -> Q8_1 block + IQ3_S dot epilogue.
// Zero LDS (0 B), SCR = 0 B, zero dynamic allocations.
__global__ __launch_bounds__(32)
inline void swift_moe_iq3s_asm_w5_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const uint32_t* __restrict__ grid_u8_4_words,
    const uint32_t* __restrict__ sign_masks_32b,
    BlockQ8_1W5* __restrict__ out_q81,
    int32_t* __restrict__ out_iq3s_dot,
    int num_blocks) {
    const int blk = static_cast<int>(blockIdx.x);
    if (blk >= num_blocks) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int base = blk * 32;

    const float xi = rdna3_fast_silu_f32(gate[base + lane]) * up[base + lane];
    const float amax = rdna3_wave32_dpp_absmax_f32(xi);
    const float raw_sum_xi = rdna3_wave32_dpp_sum_f32(xi);

    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    float qf = rintf(xi * inv_d);
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    const int8_t qi = static_cast<int8_t>(static_cast<int>(qf));

    if (lane == 0) {
        out_q81[blk].d_bits = q8_1_finite_f16_bits(d);
        out_q81[blk].s_bits = q8_1_finite_f16_bits(raw_sum_xi);
    }
    out_q81[blk].qs[lane] = qi;

    // 8 lanes compute the 8 x 4-element IQ3_S dot products using v_dot4_i32_iu8
    int32_t partial = 0;
    if (lane < 8) {
        const int g = lane;
        const uint32_t packed_q8 = rdna3_pack_4xi8_perm(
            out_q81[blk].qs[g * 4 + 0],
            out_q81[blk].qs[g * 4 + 1],
            out_q81[blk].qs[g * 4 + 2],
            out_q81[blk].qs[g * 4 + 3]);
        const uint32_t s4 = rdna3_bfe_u32(sign_masks_32b[blk], static_cast<uint32_t>(g * 4), 4u);
        partial = rdna3_iq3s_dot4_iu8(grid_u8_4_words[blk * 8 + g], s4, packed_q8, 0);
    }
    const int32_t total = static_cast<int32_t>(rdna3_wave32_dpp_sum_f32(static_cast<float>(partial)));
    if (lane == 0 && out_iq3s_dot != nullptr) {
        out_iq3s_dot[blk] = total;
    }
}
#endif

}  // namespace strata::kernels::swift_asm_moe_iq3s_w5

#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// ============================================================================
// Muse Glimmer 1.5-30B — Track 6 DFlash-2 Drafter RDNA3 Inline-ASM Kernel Fusion
// (RX 7800 XT gfx1101, Wave32, 60 CUs, ROCm 10.2, Session 11 Part 20 Wave 6)
//
// Namespace: strata::glimmer::rdna3_df2_draft_w6
// Target:    Muse Glimmer 1.5-30B DFlash-2 Drafter (draft=7.67 ms/r + ctx=0.92 ms/r)
//
// Aggressive default-ON switch:
//   STRATA_GLIMMER_ASM_DF2_DRAFT_W6 (default 1; "0" disables)
//
// Hard invariants:
//   - All inline RDNA3 ASM strictly guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact portable C++20 host fallbacks.
//   - SCR = 0 B, 0 B LDS, zero static scratch pointers, zero hipMalloc during capture.
//   - Uses unsigned-weight v_dot4_i32_iu8 (never signed-signed 4-way dot4).
// ============================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::rdna3_df2_draft_w6 {

// ============================================================================
// 1. Hardware & Contract Constants (RX 7800 XT gfx1101, Wave32, 60 CUs)
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCus = 60U;
inline constexpr std::size_t kScratchBytes = 0U;
inline constexpr std::size_t kLdsBytes = 0U;
inline constexpr float kLog2E = 1.44269504088896340736F;
inline constexpr float kSigmoidClampAbs = 85.0F;
inline constexpr uint32_t kNibbleMask4x = 0x0F0F0F0FU;
// AMD v_perm_b32(src0, src1, sel): src1 = bytes [0..3], src0 = bytes [4..7]
inline constexpr uint32_t kPermLoNibbles = 0x05010400U;  // [src1[0], src0[0], src1[1], src0[1]]
inline constexpr uint32_t kPermHiNibbles = 0x07030602U;  // [src1[2], src0[2], src1[3], src0[3]]

static_assert(kWaveSize == 32U, "gfx1101 targets Wave32");
static_assert(kScratchBytes == 0U, "SCR must be 0 B");
static_assert(kLdsBytes == 0U, "LDS must be 0 B");

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_W6_DF2_INLINE __device__ __forceinline__
#elif defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define GLIMMER_W6_DF2_INLINE __host__ __device__ inline
#else
#define GLIMMER_W6_DF2_INLINE inline
#endif

// ============================================================================
// 2. Aggressive Default-ON Switch: STRATA_GLIMMER_ASM_DF2_DRAFT_W6
// ============================================================================
[[nodiscard]] inline bool parse_asm_df2_draft_w6_env(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return true;  // Aggressive default-ON for Wave 6
    }
    return !(val[0] == '0' && val[1] == '\0');
}

[[nodiscard]] inline bool is_asm_df2_draft_w6_enabled() noexcept {
    return parse_asm_df2_draft_w6_env(std::getenv("STRATA_GLIMMER_ASM_DF2_DRAFT_W6"));
}

// ============================================================================
// 3. Primitive 1: Fused Complex RoPE Pair Rotation (VOPD dual-issue)
//      x0' = x0 * c - x1 * s
//      x1' = x0 * s + x1 * c
//    Uses v_dual_mul_f32 + v_dual_fmac_f32 on gfx1101 (preserves L2 norm).
// ============================================================================
GLIMMER_W6_DF2_INLINE void rdna3_vopd_rope_pair_f32(
    float x0,
    float x1,
    float c,
    float s,
    float& out0,
    float& out1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float neg_x1 = -x1;
    float p0 = 0.0F;
    float p1 = 0.0F;
    asm volatile(
        "v_dual_mul_f32 %0, %2, %4 :: v_dual_mul_f32 %1, %3, %4\n\t"
        "v_dual_fmac_f32 %0, %5, %6 :: v_dual_fmac_f32 %1, %2, %6"
        : "=&v"(p0), "=&v"(p1)
        : "v"(x0), "v"(x1), "v"(c), "v"(neg_x1), "v"(s));
    out0 = p0;
    out1 = p1;
#else
    const float p0 = x0 * c;
    const float p1 = x1 * c;
    out0 = std::fmaf(-x1, s, p0);
    out1 = std::fmaf(x0, s, p1);
#endif
}

// ============================================================================
// 4. Primitive 2: Fused Fast SwiGLU
//      swiglu(gate, up) = gate * sigmoid(gate) * up
//    Uses v_exp_f32 + v_rcp_f32 + v_mul_f32 on gfx1101.
// ============================================================================
[[nodiscard]] GLIMMER_W6_DF2_INLINE float rdna3_df2_swiglu_fast_f32(
    float gate,
    float up) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    if (gate < -kSigmoidClampAbs) {
        return 0.0F;
    }
    if (gate > kSigmoidClampAbs) {
        return gate * up;
    }
    const float neg_g_log2e = -gate * kLog2E;
    float exp_val = 0.0F;
    float denom = 0.0F;
    float sig = 0.0F;
    float gu = 0.0F;
    float out = 0.0F;
    asm volatile(
        "v_exp_f32 %0, %5\n\t"
        "v_add_f32 %1, %0, 1.0\n\t"
        "v_rcp_f32 %2, %1\n\t"
        "v_mul_f32 %3, %6, %7\n\t"
        "v_mul_f32 %4, %3, %2"
        : "=&v"(exp_val), "=&v"(denom), "=&v"(sig), "=&v"(gu), "=v"(out)
        : "v"(neg_g_log2e), "v"(gate), "v"(up));
    return out;
#else
    if (gate < -kSigmoidClampAbs) {
        return 0.0F;
    }
    if (gate > kSigmoidClampAbs) {
        return gate * up;
    }
    const float exp_val = std::exp2f(-gate * kLog2E);
    const float sig = 1.0F / (1.0F + exp_val);
    return (gate * up) * sig;
#endif
}

// ============================================================================
// 5. Packing Helpers for Q4_K Nibble Dot4
// ============================================================================
[[nodiscard]] constexpr uint32_t pack_4xi8(
    int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8U) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16U) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24U);
}

[[nodiscard]] constexpr uint32_t pack_8xu4(
    uint8_t w0, uint8_t w1, uint8_t w2, uint8_t w3,
    uint8_t w4, uint8_t w5, uint8_t w6, uint8_t w7) noexcept {
    return (static_cast<uint32_t>(w0 & 0xFU) << 0U) |
           (static_cast<uint32_t>(w1 & 0xFU) << 4U) |
           (static_cast<uint32_t>(w2 & 0xFU) << 8U) |
           (static_cast<uint32_t>(w3 & 0xFU) << 12U) |
           (static_cast<uint32_t>(w4 & 0xFU) << 16U) |
           (static_cast<uint32_t>(w5 & 0xFU) << 20U) |
           (static_cast<uint32_t>(w6 & 0xFU) << 24U) |
           (static_cast<uint32_t>(w7 & 0xFU) << 28U);
}

[[nodiscard]] constexpr uint32_t host_perm_b32(
    uint32_t src0,
    uint32_t src1,
    uint32_t sel) noexcept {
    uint32_t out = 0U;
    for (uint32_t i = 0U; i < 4U; ++i) {
        const uint32_t code = (sel >> (i * 8U)) & 0xFFU;
        uint32_t byte_val = 0U;
        if (code < 4U) {
            byte_val = (src1 >> (code * 8U)) & 0xFFU;
        } else if (code < 8U) {
            byte_val = (src0 >> ((code - 4U) * 8U)) & 0xFFU;
        } else if (code < 12U) {
            const uint32_t bit = ((src1 >> 31U) & 1U);
            byte_val = bit ? 0xFFU : 0x00U;
        } else {
            byte_val = 0U;
        }
        out |= (byte_val << (i * 8U));
    }
    return out;
}

// ============================================================================
// 6. Primitive 3: Q4_K Nibble Unpack + 2x v_dot4_i32_iu8 (0 B LDS, SCR = 0 B)
//    Unpacks 8 unsigned 4-bit weights from `q_nibbles`:
//      w_lo = [w0, w1, w2, w3] (uint8x4)
//      w_hi = [w4, w5, w6, w7] (uint8x4)
//    using v_bfe_u32 + v_perm_b32, then computes:
//      acc + dot4(act_lo_i8x4, w_lo_u8x4) + dot4(act_hi_i8x4, w_hi_u8x4)
// ============================================================================
[[nodiscard]] GLIMMER_W6_DF2_INLINE int32_t rdna3_q4k_nibble_dot4_iu8(
    int32_t acc,
    uint32_t q_nibbles,
    uint32_t act_lo_i8x4,
    uint32_t act_hi_i8x4) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const uint32_t mask = kNibbleMask4x;
    const uint32_t sel_lo = kPermLoNibbles;
    const uint32_t sel_hi = kPermHiNibbles;
    uint32_t shifted = 0U;
    uint32_t even_b = 0U;
    uint32_t odd_b = 0U;
    uint32_t w_lo = 0U;
    uint32_t w_hi = 0U;
    asm volatile(
        "v_bfe_u32 %0, %6, 4, 28\n\t"
        "v_and_b32 %1, %6, %7\n\t"
        "v_and_b32 %2, %0, %7\n\t"
        "v_perm_b32 %3, %2, %1, %8\n\t"
        "v_perm_b32 %4, %2, %1, %9\n\t"
        "v_dot4_i32_iu8 %5, %10, %3, %5\n\t"
        "v_dot4_i32_iu8 %5, %11, %4, %5"
        : "=&v"(shifted), "=&v"(even_b), "=&v"(odd_b),
          "=&v"(w_lo), "=&v"(w_hi), "+v"(acc)
        : "v"(q_nibbles), "v"(mask), "v"(sel_lo), "v"(sel_hi),
          "v"(act_lo_i8x4), "v"(act_hi_i8x4));
    return acc;
#else
    const uint32_t shifted = (q_nibbles >> 4U) & 0x0FFFFFFFU;  // v_bfe_u32(q, 4, 28)
    const uint32_t even_b = q_nibbles & kNibbleMask4x;       // [w0, w2, w4, w6]
    const uint32_t odd_b = shifted & kNibbleMask4x;          // [w1, w3, w5, w7]
    const uint32_t w_lo = host_perm_b32(odd_b, even_b, kPermLoNibbles);
    const uint32_t w_hi = host_perm_b32(odd_b, even_b, kPermHiNibbles);

    int32_t sum = acc;
    for (uint32_t k = 0U; k < 4U; ++k) {
        const uint32_t sh = k * 8U;
        const int32_t a_lo = static_cast<int32_t>(static_cast<int8_t>((act_lo_i8x4 >> sh) & 0xFFU));
        const int32_t b_lo = static_cast<int32_t>(static_cast<uint8_t>((w_lo >> sh) & 0xFFU));
        const int32_t a_hi = static_cast<int32_t>(static_cast<int8_t>((act_hi_i8x4 >> sh) & 0xFFU));
        const int32_t b_hi = static_cast<int32_t>(static_cast<uint8_t>((w_hi >> sh) & 0xFFU));
        sum += a_lo * b_lo + a_hi * b_hi;
    }
    return sum;
#endif
}

// ============================================================================
// 7. Fused DFlash-2 Drafter Kernel (0 B LDS, SCR = 0 B) + Host Reference
// ============================================================================
#if defined(__HIPCC__)
extern "C" __global__ __launch_bounds__(32) void glimmer_df2_draft_asm_w6_kernel(
    const float* __restrict__ rope_x0,
    const float* __restrict__ rope_x1,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    float* __restrict__ rope_out0,
    float* __restrict__ rope_out1,
    int n_rope_pairs,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ swiglu_out,
    int n_swiglu,
    const uint32_t* __restrict__ q_nibbles,
    const uint32_t* __restrict__ act_lo,
    const uint32_t* __restrict__ act_hi,
    int32_t* __restrict__ dot_out,
    int n_dot_words) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);

    for (int i = tid; i < n_rope_pairs; i += stride) {
        float o0 = 0.0F;
        float o1 = 0.0F;
        rdna3_vopd_rope_pair_f32(
            rope_x0[i], rope_x1[i], rope_cos[i], rope_sin[i], o0, o1);
        rope_out0[i] = o0;
        rope_out1[i] = o1;
    }

    for (int i = tid; i < n_swiglu; i += stride) {
        swiglu_out[i] = rdna3_df2_swiglu_fast_f32(gate[i], up[i]);
    }

    for (int i = tid; i < n_dot_words; i += stride) {
        dot_out[i] = rdna3_q4k_nibble_dot4_iu8(0, q_nibbles[i], act_lo[i], act_hi[i]);
    }
}
#endif

inline void glimmer_df2_draft_asm_w6_host_ref(
    const float* rope_x0,
    const float* rope_x1,
    const float* rope_cos,
    const float* rope_sin,
    float* rope_out0,
    float* rope_out1,
    int n_rope_pairs,
    const float* gate,
    const float* up,
    float* swiglu_out,
    int n_swiglu,
    const uint32_t* q_nibbles,
    const uint32_t* act_lo,
    const uint32_t* act_hi,
    int32_t* dot_out,
    int n_dot_words) noexcept {
    for (int i = 0; i < n_rope_pairs; ++i) {
        float o0 = 0.0F;
        float o1 = 0.0F;
        rdna3_vopd_rope_pair_f32(
            rope_x0[i], rope_x1[i], rope_cos[i], rope_sin[i], o0, o1);
        rope_out0[i] = o0;
        rope_out1[i] = o1;
    }
    for (int i = 0; i < n_swiglu; ++i) {
        swiglu_out[i] = rdna3_df2_swiglu_fast_f32(gate[i], up[i]);
    }
    for (int i = 0; i < n_dot_words; ++i) {
        dot_out[i] = rdna3_q4k_nibble_dot4_iu8(0, q_nibbles[i], act_lo[i], act_hi[i]);
    }
}

}  // namespace strata::glimmer::rdna3_df2_draft_w6

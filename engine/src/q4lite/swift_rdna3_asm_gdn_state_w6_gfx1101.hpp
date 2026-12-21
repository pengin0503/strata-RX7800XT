// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/q4lite/swift_rdna3_asm_gdn_state_w6_gfx1101.hpp
//
// Track 1 (Session 11 Part 20 — 10-Parallel Wave 6):
// Deep RDNA3 (gfx1101 / RX 7800 XT, ROCm 10.2, Wave32, 60 CUs) inline-ASM
// kernel fusion for Swift Q4Lite GDN (Gated DeltaNet) recurrent decode state
// update (D=128 default, 32-lane Wave32 per head row).
//
// Design:
//   - Aggressive default-ON switch: `STRATA_SWIFT_ASM_GDN_STATE_W6`
//     (default = 1 / ON; set to "0" to disable).
//   - Zero LDS (0 B), zero scratch (SCR = 0 B), target VGPR <= 64.
//   - All inline RDNA3 ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - Primitives:
//       1) `rdna3_gdn_decay_gate_f32`:
//          `v_exp_f32` (`exp2`) for softplus + exponential decay
//          `exp(-exp(A_log) * softplus(a + dt_bias))` with overflow clamp.
//       2) `rdna3_gdn_sigmoid_rcp_f32`:
//          `v_exp_f32` + `v_rcp_f32` for beta gate `sigmoid(x)`.
//       3) `rdna3_gdn_rank1_vopd_step`:
//          VOPD dual-issue (`v_dual_mul_f32` / `v_dual_fmac_f32`) updating
//          2 state columns per instruction (`S = decay * S + k * delta`) and
//          zero-LDS Wave32 DPP `v_add_f32_dpp` + `v_permlanex16_b32` +
//          `v_readlane_b32` readout (`kv_mem = S^T k`, `y = S^T q`).
//       4) `swift_gdn_state_asm_w6_kernel` (under `#ifdef __HIPCC__`) +
//          `swift_gdn_state_asm_w6_host_ref`.
//
// Constraints:
//   - No 8-bit integer dot4 opcode.
//   - No static scratch buffers or dynamic device allocations during capture.
//   - Zero edits to engine/include/strata/ or engine/src/mix/.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W6_GDN_HD __host__ __device__ __forceinline__
#define STRATA_W6_GDN_D  __device__ __forceinline__
#else
#define STRATA_W6_GDN_HD inline
#define STRATA_W6_GDN_D  inline
#endif

namespace strata::q4lite::swift_asm_gdn_state_w6 {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kDefaultHeadDim = 128;
inline constexpr int kMaxSupportedHeadDim = 128;
inline constexpr int kTargetMaxVgpr = 64;
inline constexpr std::size_t kLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;
inline constexpr int kGfx1101Cus = 60;
inline constexpr int kGfx1101Wgps = 30;

// Mathematical & overflow-clamp constants for base-2 transcendental ASM
inline constexpr float kLog2E = 1.4426950408889634f;       // 1 / ln(2)
inline constexpr float kLn2 = 0.6931471805599453f;         // ln(2)
inline constexpr float kExp2ClampMin = -126.0f;            // avoids denormal/underflow
inline constexpr float kExp2ClampMax = 126.0f;             // avoids +inf overflow
inline constexpr float kExpArgClampMin = -88.0f;           // exp(-88) ~ 6e-39
inline constexpr float kSoftplusLinearThresh = 20.0f;      // softplus(x) == x to ~2e-9
inline constexpr float kSigmoidSatBound = 88.0f;           // saturates cleanly to {0, 1}

// ============================================================================
// Aggressive Default-ON Runtime Switch: STRATA_SWIFT_ASM_GDN_STATE_W6
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_SWIFT_ASM_GDN_STATE_W6");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Low-Level gfx1101 Inline-ASM Transcendental Helpers
// ============================================================================

/// Clamped base-2 exponential: exp2(clamp(x, -126, 126)).
/// On gfx1101 device: emits hardware `v_exp_f32`.
STRATA_W6_GDN_HD float rdna3_exp2_f32(float x) noexcept {
    const float xc = (x < kExp2ClampMin) ? kExp2ClampMin
                   : (x > kExp2ClampMax) ? kExp2ClampMax
                                         : x;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float y = 0.0f;
    asm volatile("v_exp_f32 %0, %1" : "=v"(y) : "v"(xc));
    return y;
#else
    return std::exp2(xc);
#endif
}

/// Hardware reciprocal `1 / x`.
/// On gfx1101 device: emits hardware `v_rcp_f32`.
STRATA_W6_GDN_HD float rdna3_rcp_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float y = 0.0f;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return 1.0f / x;
#endif
}

// ============================================================================
// 1. GDN Decay Gate: exp(-exp(A_log) * softplus(a + dt_bias))
//    Uses `v_exp_f32` (exp2) for both softplus and outer exponential decay,
//    with overflow clamp so extreme inputs never produce NaN/Inf.
// ============================================================================
STRATA_W6_GDN_HD float rdna3_gdn_decay_gate_f32(
    float a_val, float dt_bias, float neg_exp_a_log) noexcept {
    const float z = a_val + dt_bias;
    float sp = 0.0f;
    if (z > kSoftplusLinearThresh) {
        sp = z;
    } else if (z < kExpArgClampMin) {
        sp = 0.0f;
    } else {
        const float e = rdna3_exp2_f32(z * kLog2E);
        sp = std::log1pf(e);
    }

    const float arg = neg_exp_a_log * sp;
    if (arg <= kExpArgClampMin) {
        return 0.0f;
    }
    if (arg >= 0.0f) {
        return rdna3_exp2_f32(arg * kLog2E);
    }
    return rdna3_exp2_f32(arg * kLog2E);
}

// ============================================================================
// 2. GDN Beta Gate: sigmoid(x) = rcp(1 + exp2(-x * log2(e)))
//    Uses `v_exp_f32` + `v_rcp_f32` with overflow/underflow saturation.
// ============================================================================
STRATA_W6_GDN_HD float rdna3_gdn_sigmoid_rcp_f32(float x) noexcept {
    if (x >= kSigmoidSatBound) return 1.0f;
    if (x <= -kSigmoidSatBound) return 0.0f;
    const float e = rdna3_exp2_f32(-x * kLog2E);
    return rdna3_rcp_f32(1.0f + e);
}

// ============================================================================
// 3. VOPD Dual-Issue Primitives (2 state columns per cycle on gfx1101)
// ============================================================================

/// Dual-issue multiply: out0 = a0 * b0; out1 = a1 * b1.
STRATA_W6_GDN_HD void rdna3_vopd_dual_mul_f32(
    float& out0, float a0, float b0,
    float& out1, float a1, float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile(
        "v_dual_mul_f32 %0, %2, %3 :: v_dual_mul_f32 %1, %4, %5"
        : "=v"(out0), "=v"(out1)
        : "v"(a0), "v"(b0), "v"(a1), "v"(b1));
#else
    out0 = a0 * b0;
    out1 = a1 * b1;
#endif
}

/// Dual-issue fused multiply-accumulate:
///   acc0 = fma(a0, b0, acc0); acc1 = fma(a1, b1, acc1).
STRATA_W6_GDN_HD void rdna3_vopd_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile(
        "v_dual_fmac_f32 %0, %2, %3 :: v_dual_fmac_f32 %1, %4, %5"
        : "+v"(acc0), "+v"(acc1)
        : "v"(a0), "v"(b0), "v"(a1), "v"(b1));
#else
    acc0 = std::fmaf(a0, b0, acc0);
    acc1 = std::fmaf(a1, b1, acc1);
#endif
}

// ============================================================================
// 4. Zero-LDS Wave32 DPP Butterfly Sum Reduction
//    Sequence:
//      - 4x `v_add_f32_dpp` (row_xmask:1, 2, 4, 8; bound_ctrl:1)
//      - `v_permlanex16_b32` (cross-half-wave offset 16) + `v_add_f32`
//      - `v_readlane_b32` (lane 0 -> uniform SGPR broadcast)
//    Uses 0 B LDS and 0 B scratch.
// ============================================================================
STRATA_W6_GDN_D float rdna3_wave32_dpp_sum_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float tmp = 0.0f;
    float sum = v;
    asm volatile(
        "v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_permlanex16_b32 %1, %0, %2, %3\n\t"
        "v_add_f32 %0, %0, %1"
        : "+v"(sum), "=v"(tmp)
        : "s"(0x76543210u), "s"(0xfedcba98u));
    float bcast = 0.0f;
    asm volatile("v_readlane_b32 %0, %1, 0" : "=s"(bcast) : "v"(sum));
    return bcast;
#else
    return v;
#endif
}

/// Host emulation of the exact 5-stage Wave32 butterfly reduction
/// (`row_xmask:1 -> 2 -> 4 -> 8 -> permlanex16`, lane 0 broadcast).
inline float rdna3_wave32_dpp_sum_host(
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

// ============================================================================
// 5. Fused Rank-1 State Update Step (2 Columns per VOPD Instruction Pair)
//    Updates:
//      s0 = decay * s0 + k * delta0
//      s1 = decay * s1 + k * delta1
//    Using `v_dual_mul_f32` followed by `v_dual_fmac_f32`.
// ============================================================================
STRATA_W6_GDN_HD void rdna3_gdn_rank1_vopd_step(
    float& s0, float& s1,
    float decay,
    float k_val,
    float delta0, float delta1) noexcept {
    float ds0 = 0.0f;
    float ds1 = 0.0f;
    rdna3_vopd_dual_mul_f32(ds0, s0, decay, ds1, s1, decay);
    rdna3_vopd_dual_fmac_f32(ds0, k_val, delta0, ds1, k_val, delta1);
    s0 = ds0;
    s1 = ds1;
}

// ============================================================================
// 6. Host Reference: Multi-Step GDN Recurrent Decode State Update & Readout
//    Mirrors `swift_gdn_state_asm_w6_kernel` exactly with 32-lane Wave32
//    DPP butterfly reductions (`kv_mem = S^T k`, `y = S^T q`) and VOPD
//    2-column rank-1 state updates.
//
//    State layout: state[head * D * D + r * D + c] (row-major [H, D, D]).
//    q, k, v, y:   [T, H, D] (or [H, D] per step).
//    a, dt_bias, neg_exp_a_log, b: [T, H] (dt_bias, neg_exp_a_log: [H]).
//    Supported head_dim D: multiples of 2 up to 128 (e.g. 32, 64, 128).
// ============================================================================
inline void swift_gdn_state_asm_w6_host_ref(
    float* state,                 // [num_heads, D, D] updated in-place
    const float* q,               // [num_steps, num_heads, D]
    const float* k,               // [num_steps, num_heads, D]
    const float* v,               // [num_steps, num_heads, D]
    const float* a_vals,          // [num_steps, num_heads]
    const float* b_vals,          // [num_steps, num_heads]
    const float* dt_bias,         // [num_heads]
    const float* neg_exp_a_log,   // [num_heads]
    float* y_out,                 // [num_steps, num_heads, D]
    int num_heads,
    int head_dim,
    int num_steps) noexcept {
    const int d = head_dim;
    const int rows_per_lane = (d + kWaveSize - 1) / kWaveSize;
    const std::size_t hd = static_cast<std::size_t>(d);

    for (int t = 0; t < num_steps; ++t) {
        const std::size_t step_h_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(num_heads);
        for (int h = 0; h < num_heads; ++h) {
            const std::size_t h_idx = step_h_off + static_cast<std::size_t>(h);
            const std::size_t vec_off = h_idx * hd;
            const float* qt = q + vec_off;
            const float* kt = k + vec_off;
            const float* vt = v + vec_off;
            float* yt = y_out + vec_off;
            float* sh = state + static_cast<std::size_t>(h) * hd * hd;

            const float decay = rdna3_gdn_decay_gate_f32(
                a_vals[h_idx], dt_bias[h], neg_exp_a_log[h]);
            const float beta = rdna3_gdn_sigmoid_rcp_f32(b_vals[h_idx]);

            // Process 2 state columns per VOPD instruction pair.
            for (int c = 0; c < d; c += 2) {
                // Phase 1: kv_mem[c..c+1] = (S^T k)[c..c+1] via Wave32 DPP reduction.
                std::array<float, kWaveSize> kv_lanes0{};
                std::array<float, kWaveSize> kv_lanes1{};
                for (int lane = 0; lane < kWaveSize; ++lane) {
                    float acc0 = 0.0f;
                    float acc1 = 0.0f;
                    for (int rb = 0; rb < rows_per_lane; ++rb) {
                        const int r = rb * kWaveSize + lane;
                        if (r < d) {
                            const float kr = kt[r];
                            const std::size_t row_off = static_cast<std::size_t>(r) * hd + static_cast<std::size_t>(c);
                            rdna3_vopd_dual_fmac_f32(acc0, sh[row_off], kr, acc1, sh[row_off + 1], kr);
                        }
                    }
                    kv_lanes0[static_cast<std::size_t>(lane)] = acc0;
                    kv_lanes1[static_cast<std::size_t>(lane)] = acc1;
                }
                const float kv0 = rdna3_wave32_dpp_sum_host(kv_lanes0);
                const float kv1 = rdna3_wave32_dpp_sum_host(kv_lanes1);

                // Phase 2: delta = beta * (v - decay * kv_mem)
                const float delta0 = beta * (vt[c] - decay * kv0);
                const float delta1 = beta * (vt[c + 1] - decay * kv1);

                // Phase 3: Rank-1 VOPD state update + readout y = S_new^T q.
                std::array<float, kWaveSize> y_lanes0{};
                std::array<float, kWaveSize> y_lanes1{};
                for (int lane = 0; lane < kWaveSize; ++lane) {
                    float o0 = 0.0f;
                    float o1 = 0.0f;
                    for (int rb = 0; rb < rows_per_lane; ++rb) {
                        const int r = rb * kWaveSize + lane;
                        if (r < d) {
                            const float kr = kt[r];
                            const float qr = qt[r];
                            const std::size_t row_off = static_cast<std::size_t>(r) * hd + static_cast<std::size_t>(c);
                            float s0 = sh[row_off];
                            float s1 = sh[row_off + 1];
                            rdna3_gdn_rank1_vopd_step(s0, s1, decay, kr, delta0, delta1);
                            sh[row_off] = s0;
                            sh[row_off + 1] = s1;
                            rdna3_vopd_dual_fmac_f32(o0, s0, qr, o1, s1, qr);
                        }
                    }
                    y_lanes0[static_cast<std::size_t>(lane)] = o0;
                    y_lanes1[static_cast<std::size_t>(lane)] = o1;
                }
                yt[c] = rdna3_wave32_dpp_sum_host(y_lanes0);
                yt[c + 1] = rdna3_wave32_dpp_sum_host(y_lanes1);
            }
        }
    }
}

// ============================================================================
// 7. gfx1101 Fused Wave32 Kernel (0 B LDS, SCR = 0 B, 2 columns per wave)
//    Launch config:
//      blockDim = (32, 1, 1)  [1 Wave32]
//      gridDim  = (D / 2, num_heads, 1)
// ============================================================================
#if defined(__HIPCC__)
__global__ __launch_bounds__(kWaveSize)
void swift_gdn_state_asm_w6_kernel(
    float* __restrict__ state,               // [num_heads, D, D]
    const float* __restrict__ q,             // [num_steps, num_heads, D]
    const float* __restrict__ k,             // [num_steps, num_heads, D]
    const float* __restrict__ v,             // [num_steps, num_heads, D]
    const float* __restrict__ a_vals,        // [num_steps, num_heads]
    const float* __restrict__ b_vals,        // [num_steps, num_heads]
    const float* __restrict__ dt_bias,       // [num_heads]
    const float* __restrict__ neg_exp_a_log, // [num_heads]
    float* __restrict__ y_out,               // [num_steps, num_heads, D]
    int num_heads,
    int head_dim,
    int num_steps) {
    const int lane = static_cast<int>(threadIdx.x);
    const int c = static_cast<int>(blockIdx.x) * 2;
    const int h = static_cast<int>(blockIdx.y);
    if (h >= num_heads || c + 1 >= head_dim) return;

    const std::size_t hd = static_cast<std::size_t>(head_dim);
    float* sh = state + static_cast<std::size_t>(h) * hd * hd;
    const float bias = dt_bias[h];
    const float neg_exp_a = neg_exp_a_log[h];

    // Hold up to 4 state column-pairs in registers (D <= 128, 32 lanes).
    constexpr int kMaxRowsPerLane = kMaxSupportedHeadDim / kWaveSize;
    float s0_reg[kMaxRowsPerLane];
    float s1_reg[kMaxRowsPerLane];

    #pragma unroll
    for (int rb = 0; rb < kMaxRowsPerLane; ++rb) {
        const int r = rb * kWaveSize + lane;
        if (r < head_dim) {
            const std::size_t off = static_cast<std::size_t>(r) * hd + static_cast<std::size_t>(c);
            s0_reg[rb] = sh[off];
            s1_reg[rb] = sh[off + 1];
        } else {
            s0_reg[rb] = 0.0f;
            s1_reg[rb] = 0.0f;
        }
    }

    for (int t = 0; t < num_steps; ++t) {
        const std::size_t h_idx =
            static_cast<std::size_t>(t) * static_cast<std::size_t>(num_heads) +
            static_cast<std::size_t>(h);
        const std::size_t vec_off = h_idx * hd;
        const float* qt = q + vec_off;
        const float* kt = k + vec_off;
        const float* vt = v + vec_off;
        float* yt = y_out + vec_off;

        const float decay = rdna3_gdn_decay_gate_f32(a_vals[h_idx], bias, neg_exp_a);
        const float beta = rdna3_gdn_sigmoid_rcp_f32(b_vals[h_idx]);

        float kv0_part = 0.0f;
        float kv1_part = 0.0f;
        #pragma unroll
        for (int rb = 0; rb < kMaxRowsPerLane; ++rb) {
            const int r = rb * kWaveSize + lane;
            if (r < head_dim) {
                const float kr = kt[r];
                rdna3_vopd_dual_fmac_f32(kv0_part, s0_reg[rb], kr, kv1_part, s1_reg[rb], kr);
            }
        }
        const float kv0 = rdna3_wave32_dpp_sum_f32(kv0_part);
        const float kv1 = rdna3_wave32_dpp_sum_f32(kv1_part);

        const float delta0 = beta * (vt[c] - decay * kv0);
        const float delta1 = beta * (vt[c + 1] - decay * kv1);

        float o0_part = 0.0f;
        float o1_part = 0.0f;
        #pragma unroll
        for (int rb = 0; rb < kMaxRowsPerLane; ++rb) {
            const int r = rb * kWaveSize + lane;
            if (r < head_dim) {
                const float kr = kt[r];
                const float qr = qt[r];
                rdna3_gdn_rank1_vopd_step(s0_reg[rb], s1_reg[rb], decay, kr, delta0, delta1);
                rdna3_vopd_dual_fmac_f32(o0_part, s0_reg[rb], qr, o1_part, s1_reg[rb], qr);
            }
        }
        const float y0 = rdna3_wave32_dpp_sum_f32(o0_part);
        const float y1 = rdna3_wave32_dpp_sum_f32(o1_part);
        if (lane == 0) {
            yt[c] = y0;
            yt[c + 1] = y1;
        }
    }

    #pragma unroll
    for (int rb = 0; rb < kMaxRowsPerLane; ++rb) {
        const int r = rb * kWaveSize + lane;
        if (r < head_dim) {
            const std::size_t off = static_cast<std::size_t>(r) * hd + static_cast<std::size_t>(c);
            sh[off] = s0_reg[rb];
            sh[off + 1] = s1_reg[rb];
        }
    }
}
#endif  // __HIPCC__

}  // namespace strata::q4lite::swift_asm_gdn_state_w6

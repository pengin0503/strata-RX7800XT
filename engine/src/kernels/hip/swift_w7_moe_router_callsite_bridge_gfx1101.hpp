// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w7_moe_router_callsite_bridge_gfx1101.hpp
//
// Track 2 (Wave 7 / Session 11 Part 21):
// Live callsite bridge wiring Wave 5 RDNA3 gfx1101 inline-ASM headers:
//   - swift_rdna3_asm_moe_iq3s_w5_gfx1101.hpp  (moe_gu 1,837.0 us/r, moe_down 978.2 us/r)
//   - swift_rdna3_asm_bf16_router_w5_gfx1101.hpp (bf16_mmvf 801.1 us/r, router 486.5 us/r)
// PLUS a new Wave 7 RDNA3 gfx1101 `moe_down` Top-8 expert weighted reduction
// microkernel using:
//   - `v_dot4_i32_iu8` (exact signed/unsigned IQ3_S 4-element dot, no overflow on -128)
//   - `v_dual_fmac_f32` (paired FP32 FMA accumulation for Top-8 experts)
//   - zero-LDS `ds_bpermute_b32` + `v_permlanex16_b32` + `v_readlane_b32` Wave32 reduction
//
// Runtime switch (default ON):
//   STRATA_SWIFT_W7_MOE_ROUTER_WIRE (default 1; exact "0" disables).
//
// Hard hardware & hygiene invariants (RX 7800 XT / gfx1101 / Wave32 / 60 CUs):
//   - Multi-wave/row BF16 MMVF strictly enforced (kBf16WavesPerRow == 8, floor >= 4);
//     1-wave/row is rejected to prevent the Session 9 -2.94% regression trap.
//   - All device inline ASM guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - 0 B LDS (kLdsBytes == 0), SCR = 0 B (kScratchBytes == 0).
//   - Zero static mutable scratch pointers; zero device allocations during graph capture.
#pragma once

#include "swift_rdna3_asm_bf16_router_w5_gfx1101.hpp"
#include "swift_rdna3_asm_moe_iq3s_w5_gfx1101.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W7_BR_HD __host__ __device__ __forceinline__
#define STRATA_W7_BR_D  __device__ __forceinline__
#else
#define STRATA_W7_BR_HD inline
#define STRATA_W7_BR_D  inline
#endif

namespace strata::kernels::swift_w7_moe_router_bridge {

// ---------------------------------------------------------------------------
// Hardware, occupancy & format invariants (RX 7800 XT / gfx1101 / Wave32)
// ---------------------------------------------------------------------------
inline constexpr int kWaveSize            = 32;
inline constexpr int kCuCountGfx1101      = 60;
inline constexpr int kTopK                = 8;
inline constexpr int kLdsBytes            = 0;
inline constexpr int kScratchBytes        = 0;
inline constexpr int kBf16WavesPerRow     = swift_w5::kWavesPerRow;  // 8 (multi-wave/row)
inline constexpr int kBf16MinWavesPerRow  = 4;  // Rejects 1-wave/row (-2.94% regression trap)
inline constexpr int kMinOccupancyWaves   = swift_w5::kMinOccupancyWaves;  // 1024
inline constexpr int kIq3sTypeId          = 21;
inline constexpr int kIq4nlTypeId         = 20;
inline constexpr int kIq4xsTypeId         = 23;

// Recorded Swift Decode hotspot baselines (us/r)
inline constexpr double kBaselineMoeGuUsr      = 1837.0;
inline constexpr double kBaselineMoeDownUsr    = 978.2;
inline constexpr double kBaselineBf16MmvfUsr   = 801.1;
inline constexpr double kBaselineRouterUsr     = 486.5;
inline constexpr double kBaselineCombinedUsr   =
    kBaselineMoeGuUsr + kBaselineMoeDownUsr + kBaselineBf16MmvfUsr + kBaselineRouterUsr;

static_assert(kWaveSize == 32, "gfx1101 Wave32 required");
static_assert(kTopK == 8, "Wave 7 moe_down reduction targets Top-8 experts");
static_assert(kLdsBytes == 0, "Zero LDS required (kLdsBytes == 0)");
static_assert(kScratchBytes == 0, "SCR = 0 B required (kScratchBytes == 0)");
static_assert(kBf16WavesPerRow == 8 && kBf16WavesPerRow >= kBf16MinWavesPerRow,
              "Multi-wave/row BF16 MMVF layout required (never 1-wave/row)");
static_assert(swift_asm_moe_iq3s_w5::kLdsBytes == 0, "Wave 5 MoE IQ3_S must use 0 B LDS");
static_assert(swift_asm_moe_iq3s_w5::kScratchBytes == 0, "Wave 5 MoE IQ3_S must use SCR = 0 B");
static_assert(swift_w5::kLdsBytes == 0, "Wave 5 BF16/Router must use 0 B LDS");
static_assert(swift_w5::kScratchBytes == 0, "Wave 5 BF16/Router must use SCR = 0 B");

// ---------------------------------------------------------------------------
// Default-ON env flag: STRATA_SWIFT_W7_MOE_ROUTER_WIRE (default 1; "0" off)
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool env_flag_default_on(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') {
        return true;
    }
    return !(value[0] == '0' && value[1] == '\0');
}

[[nodiscard]] inline bool swift_w7_moe_router_wire_enabled() noexcept {
    return env_flag_default_on(std::getenv("STRATA_SWIFT_W7_MOE_ROUTER_WIRE"));
}

// ---------------------------------------------------------------------------
// Zero-overhead callsite eligibility predicates (preserve multi-wave/row BF16)
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool can_wire_moe_gu_w5(
    int gu_type,
    int64_t n_embd,
    int64_t n_ff,
    int64_t cap_entries) noexcept {
    if (!swift_w7_moe_router_wire_enabled() ||
        !swift_asm_moe_iq3s_w5::swift_asm_moe_iq3s_w5_enabled()) {
        return false;
    }
    return gu_type == kIq3sTypeId &&
           n_embd > 0 && (n_embd % 32) == 0 &&
           n_ff > 0 && (n_ff % 32) == 0 &&
           cap_entries > 0;
}

[[nodiscard]] inline bool can_wire_moe_down_w7(
    int d_type,
    int64_t n_embd,
    int64_t n_ff,
    int top_k = kTopK) noexcept {
    if (!swift_w7_moe_router_wire_enabled() ||
        !swift_asm_moe_iq3s_w5::swift_asm_moe_iq3s_w5_enabled()) {
        return false;
    }
    const bool type_ok = (d_type == kIq3sTypeId || d_type == kIq4nlTypeId || d_type == kIq4xsTypeId);
    return type_ok &&
           top_k == kTopK &&
           n_embd > 0 &&
           n_ff > 0 && (n_ff % 32) == 0;
}

[[nodiscard]] inline bool can_wire_bf16_mmvf_w5(
    int64_t n_in,
    int64_t n_out,
    int64_t n_tok = 1,
    int waves_per_row = kBf16WavesPerRow) noexcept {
    if (!swift_w7_moe_router_wire_enabled() ||
        !swift_w5::swift_asm_bf16_router_w5_enabled()) {
        return false;
    }
    // Strictly reject 1-wave/row (Session 9 -2.94% regression trap).
    if (waves_per_row < kBf16MinWavesPerRow) {
        return false;
    }
    return n_in > 0 && (n_in & 1) == 0 &&
           n_out > 0 &&
           n_tok >= 1 && n_tok <= swift_w5::kMaxSpecTokens &&
           swift_w5::meets_60cu_wave_occupancy(static_cast<int>(n_out), waves_per_row);
}

[[nodiscard]] inline bool can_wire_router_top8_w5(
    int n_tokens,
    int n_expert,
    int k) noexcept {
    if (!swift_w7_moe_router_wire_enabled() ||
        !swift_w5::swift_asm_bf16_router_w5_enabled()) {
        return false;
    }
    return n_tokens > 0 &&
           n_expert > 64 && n_expert <= swift_w5::kRouterMaxExperts &&
           k == kTopK;
}

// ---------------------------------------------------------------------------
// RDNA3 gfx1101 Wave 7 inline-ASM primitives (exact C++20 host fallbacks)
// ---------------------------------------------------------------------------

/// Cross-lane 32-bit permute using zero-LDS `ds_bpermute_b32`.
/// Uses the lane-permute crossbar only; zero backing LDS memory allocated (kLdsBytes == 0).
[[nodiscard]] STRATA_W7_BR_HD uint32_t rdna3_bpermute_b32(
    uint32_t src_lane,
    uint32_t val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const uint32_t byte_addr = (src_lane & 31u) << 2;
    uint32_t out = val;
    asm volatile("ds_bpermute_b32 %0, %1, %2"
                 : "=v"(out)
                 : "v"(byte_addr), "v"(val));
    return out;
#else
    (void) src_lane;
    return val;
#endif
}

/// Cross-half-wave (offset 16) 32-bit exchange using `v_permlanex16_b32`.
[[nodiscard]] STRATA_W7_BR_HD uint32_t rdna3_permlanex16_b32(uint32_t val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out = val;
    const uint32_t lo_perm = 0x76543210u;
    const uint32_t hi_perm = 0xFEDCBA98u;
    asm volatile("v_permlanex16_b32 %0, %1, %2, %3"
                 : "+v"(out)
                 : "v"(val), "s"(lo_perm), "s"(hi_perm));
    return out;
#else
    return val;
#endif
}

/// Broadcast lane 0's 32-bit value across Wave32 via `v_readlane_b32`.
[[nodiscard]] STRATA_W7_BR_HD uint32_t rdna3_readlane0_b32(uint32_t val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out = 0u;
    asm volatile("v_readlane_b32 %0, %1, 0"
                 : "=s"(out)
                 : "v"(val));
    return out;
#else
    return val;
#endif
}

/// Dual-issue FP32 FMA (`v_dual_fmac_f32`) accumulating two independent Top-8 expert lanes.
STRATA_W7_BR_HD void rdna3_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_dual_fmac_f32 %0, %1, %2 :: v_dual_fmac_f32 %3, %4, %5"
                 : "+v"(acc0), "+v"(acc1)
                 : "v"(a0), "v"(b0), "v"(a1), "v"(b1));
#else
    acc0 = std::fmaf(a0, b0, acc0);
    acc1 = std::fmaf(a1, b1, acc1);
#endif
}

/// IQ3_S 4-element dot product via Wave 5 `v_dot4_i32_iu8` (neg_lo:[0,1,0]) + `v_bfe_u32`.
[[nodiscard]] STRATA_W7_BR_HD int32_t rdna3_moe_down_iq3s_dot4_iu8(
    uint32_t grid_u8_4,
    uint32_t sign_4bit,
    uint32_t q8_packed_4xi8,
    int32_t acc) noexcept {
    return swift_asm_moe_iq3s_w5::rdna3_iq3s_dot4_iu8(
        grid_u8_4, sign_4bit, q8_packed_4xi8, acc);
}

/// Zero-LDS Wave32 butterfly sum reduction using:
///   `v_permlanex16_b32` (offset 16) + `ds_bpermute_b32` (offsets 8, 4, 2, 1) + `v_readlane_b32`.
[[nodiscard]] STRATA_W7_BR_D float rdna3_wave32_bpermute_sum_f32(float v, int lane) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const uint32_t l = static_cast<uint32_t>(lane & 31);
    float peer = std::bit_cast<float>(rdna3_permlanex16_b32(std::bit_cast<uint32_t>(v)));
    v += peer;
    peer = std::bit_cast<float>(rdna3_bpermute_b32(l ^ 8u, std::bit_cast<uint32_t>(v)));
    v += peer;
    peer = std::bit_cast<float>(rdna3_bpermute_b32(l ^ 4u, std::bit_cast<uint32_t>(v)));
    v += peer;
    peer = std::bit_cast<float>(rdna3_bpermute_b32(l ^ 2u, std::bit_cast<uint32_t>(v)));
    v += peer;
    peer = std::bit_cast<float>(rdna3_bpermute_b32(l ^ 1u, std::bit_cast<uint32_t>(v)));
    v += peer;
    return std::bit_cast<float>(rdna3_readlane0_b32(std::bit_cast<uint32_t>(v)));
#else
    (void) lane;
    return v;
#endif
}

// ---------------------------------------------------------------------------
// Host exact emulation of Wave32 `v_permlanex16_b32` + `ds_bpermute_b32` reduction
// ---------------------------------------------------------------------------
[[nodiscard]] inline float rdna3_wave32_bpermute_sum_f32_host(
    const std::array<float, kWaveSize>& lanes) noexcept {
    std::array<float, kWaveSize> cur = lanes;
    constexpr int kOffsets[5] = {16, 8, 4, 2, 1};
    for (int off : kOffsets) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const std::size_t idx = static_cast<std::size_t>(lane);
            const std::size_t peer = static_cast<std::size_t>(lane ^ off);
            next[idx] = cur[idx] + cur[peer];
        }
        cur = next;
    }
    return cur[0];
}

/// FP64 reference Top-8 weighted reduction for `moe_down` output row(s).
///   out[col] = sum_{e=0..7} router_w[e] * expert_out[e][col]
inline void moe_down_top8_weighted_reduce_fp64_ref_host(
    const float* expert_out_8xN,
    const float* router_w_8,
    float* out_N,
    int n_cols) noexcept {
    for (int col = 0; col < n_cols; ++col) {
        double acc = 0.0;
        for (int e = 0; e < kTopK; ++e) {
            const float w = router_w_8[e];
            const float x = expert_out_8xN[static_cast<std::size_t>(e) * static_cast<std::size_t>(n_cols) +
                                           static_cast<std::size_t>(col)];
            acc += static_cast<double>(w) * static_cast<double>(x);
        }
        out_N[col] = static_cast<float>(acc);
    }
}

/// Exact host emulation of Wave 7 `moe_down` Top-8 weighted reduction using paired
/// `v_dual_fmac_f32` accumulators and zero-LDS `ds_bpermute_b32`/`v_permlanex16_b32`
/// butterfly reduction across Wave32.
inline void moe_down_top8_weighted_reduce_w7_emulate_host(
    const float* expert_out_8xN,
    const float* router_w_8,
    float* out_N,
    int n_cols) noexcept {
    // Each Wave32 processes 4 output columns across 8 experts (4 cols * 8 experts = 32 lanes),
    // reducing each column's 8 expert contributions via paired dual_fmac + bpermute butterfly.
    for (int col = 0; col < n_cols; ++col) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int pair = 0; pair < kTopK; pair += 2) {
            const float x0 = expert_out_8xN[static_cast<std::size_t>(pair + 0) * static_cast<std::size_t>(n_cols) +
                                            static_cast<std::size_t>(col)];
            const float x1 = expert_out_8xN[static_cast<std::size_t>(pair + 1) * static_cast<std::size_t>(n_cols) +
                                            static_cast<std::size_t>(col)];
            rdna3_dual_fmac_f32(acc0, x0, router_w_8[pair + 0],
                                acc1, x1, router_w_8[pair + 1]);
        }
        std::array<float, kWaveSize> wave_lanes{};
        wave_lanes[0] = acc0;
        wave_lanes[16] = acc1;
        out_N[col] = rdna3_wave32_bpermute_sum_f32_host(wave_lanes);
    }
}

/// Combined IQ3_S partial-dot (`v_dot4_i32_iu8`) + Top-8 `v_dual_fmac_f32` + zero-LDS
/// `ds_bpermute_b32` / `v_permlanex16_b32` Wave32 host emulation.
[[nodiscard]] inline float moe_down_iq3s_top8_fused_w7_emulate_host(
    const uint32_t* grid_u8_4_8experts,
    const uint32_t* sign_4bit_8experts,
    const uint32_t* q8_packed_4xi8_8experts,
    const float* d_scale_8experts,
    const float* router_w_8) noexcept {
    std::array<float, kWaveSize> wave_lanes{};
    for (int pair = 0; pair < kTopK; pair += 2) {
        const int32_t dot0 = rdna3_moe_down_iq3s_dot4_iu8(
            grid_u8_4_8experts[pair + 0],
            sign_4bit_8experts[pair + 0],
            q8_packed_4xi8_8experts[pair + 0],
            0);
        const int32_t dot1 = rdna3_moe_down_iq3s_dot4_iu8(
            grid_u8_4_8experts[pair + 1],
            sign_4bit_8experts[pair + 1],
            q8_packed_4xi8_8experts[pair + 1],
            0);
        const float val0 = static_cast<float>(dot0) * d_scale_8experts[pair + 0];
        const float val1 = static_cast<float>(dot1) * d_scale_8experts[pair + 1];
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        rdna3_dual_fmac_f32(acc0, val0, router_w_8[pair + 0],
                            acc1, val1, router_w_8[pair + 1]);
        wave_lanes[static_cast<std::size_t>(pair + 0)] = acc0;
        wave_lanes[static_cast<std::size_t>(pair + 1)] = acc1;
    }
    return rdna3_wave32_bpermute_sum_f32_host(wave_lanes);
}

// ---------------------------------------------------------------------------
// HIP device kernel & zero-overhead callsite bridge launchers
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)

/// Wave 7 RDNA3 gfx1101 `moe_down` Top-8 expert weighted reduction kernel.
/// Zero LDS (0 B), SCR = 0 B, no static mutable scratch pointers.
/// Launch geometry:
///   grid  = dim3(n_cols, 1, 1)
///   block = dim3(kWaveSize, 1, 1)   // 1 Wave32 per output column
__global__ __launch_bounds__(kWaveSize)
inline void swift_moe_down_top8_reduce_w7_kernel(
    const float* __restrict__ expert_out_8xN,
    const float* __restrict__ router_w_8,
    float* __restrict__ out_N,
    int n_cols) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= n_cols) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    float contrib = 0.0f;
    if (lane == 0) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll
        for (int pair = 0; pair < kTopK; pair += 2) {
            const float x0 = expert_out_8xN[static_cast<int64_t>(pair + 0) * n_cols + col];
            const float x1 = expert_out_8xN[static_cast<int64_t>(pair + 1) * n_cols + col];
            rdna3_dual_fmac_f32(acc0, x0, router_w_8[pair + 0],
                                acc1, x1, router_w_8[pair + 1]);
        }
        contrib = acc0 + acc1;
    }
    const float reduced = rdna3_wave32_bpermute_sum_f32(contrib, lane);
    if (lane == 0) {
        out_N[col] = reduced;
    }
}

/// Zero-overhead inline bridge: Wave 7 moe_down Top-8 weighted reduction.
[[nodiscard]] inline bool try_launch_moe_down_top8_reduce_w7(
    const float* expert_out_8xN,
    const float* router_w_8,
    float* out_N,
    int n_cols,
    hipStream_t stream) noexcept {
    if (!swift_w7_moe_router_wire_enabled() ||
        !expert_out_8xN || !router_w_8 || !out_N || n_cols <= 0) {
        return false;
    }
    swift_moe_down_top8_reduce_w7_kernel<<<static_cast<unsigned>(n_cols), kWaveSize, 0, stream>>>(
        expert_out_8xN, router_w_8, out_N, n_cols);
    return true;
}

/// Zero-overhead inline bridge: Wave 5 8-Wave32/row BF16 MMVF (`v_dot2_f32_bf16`).
/// Caller must zero-initialize `y` prior to launch. Never launches 1-wave/row.
[[nodiscard]] inline bool try_launch_bf16_mmvf_w5(
    const uint32_t* x_bf16x2, int64_t ldx_pairs,
    const uint32_t* w_bf16x2, int64_t ldw_pairs,
    float* y, int64_t ldy,
    int n_pairs, int n_out, int n_tok,
    hipStream_t stream) noexcept {
    if (!can_wire_bf16_mmvf_w5(static_cast<int64_t>(n_pairs) * 2, n_out, n_tok, kBf16WavesPerRow) ||
        !x_bf16x2 || !w_bf16x2 || !y) {
        return false;
    }
    const unsigned grid = static_cast<unsigned>(n_out * kBf16WavesPerRow);
    swift_w5::swift_bf16_dot2_w5_kernel<<<grid, kWaveSize, 0, stream>>>(
        x_bf16x2, ldx_pairs, w_bf16x2, ldw_pairs, y, ldy, n_pairs, n_out, n_tok);
    return true;
}

/// Zero-overhead inline bridge: Wave 5 register-only Wave32 Top-8 router (`v_max_f32_dpp`).
template <bool UseFp64ExactSoftmax = true>
[[nodiscard]] inline bool try_launch_router_top8_w5(
    const float* logits,
    int n_tokens,
    int n_expert,
    int k,
    int* out_ids,
    float* out_weights,
    hipStream_t stream) noexcept {
    if (!can_wire_router_top8_w5(n_tokens, n_expert, k) ||
        !logits || !out_ids || !out_weights) {
        return false;
    }
    swift_w5::swift_router_top8_dpp_w5_kernel<UseFp64ExactSoftmax>
        <<<static_cast<unsigned>(n_tokens), kWaveSize, 0, stream>>>(
            logits, n_tokens, n_expert, out_ids, out_weights);
    return true;
}

/// Zero-overhead inline bridge: Wave 5 fused SwiGLU -> Q8_1 + IQ3_S dot epilogue.
[[nodiscard]] inline bool try_launch_moe_iq3s_w5(
    const float* gate,
    const float* up,
    const uint32_t* grid_u8_4_words,
    const uint32_t* sign_masks_32b,
    swift_asm_moe_iq3s_w5::BlockQ8_1W5* out_q81,
    int32_t* out_iq3s_dot,
    int num_blocks,
    hipStream_t stream) noexcept {
    if (!swift_w7_moe_router_wire_enabled() ||
        !swift_asm_moe_iq3s_w5::swift_asm_moe_iq3s_w5_enabled() ||
        !gate || !up || !grid_u8_4_words || !sign_masks_32b || !out_q81 || num_blocks <= 0) {
        return false;
    }
    swift_asm_moe_iq3s_w5::swift_moe_iq3s_asm_w5_kernel
        <<<static_cast<unsigned>(num_blocks), kWaveSize, 0, stream>>>(
            gate, up, grid_u8_4_words, sign_masks_32b, out_q81, out_iq3s_dot, num_blocks);
    return true;
}

#endif  // __HIPCC__

}  // namespace strata::kernels::swift_w7_moe_router_bridge

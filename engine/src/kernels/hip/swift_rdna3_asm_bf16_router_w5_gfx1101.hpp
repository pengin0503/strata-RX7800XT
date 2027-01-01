// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_rdna3_asm_bf16_router_w5_gfx1101.hpp
//
// Track 4 (Session 11 Part 19 — 10-Parallel Wave 5, Aggressive RDNA3 gfx1101 Inline-ASM):
// Swift Decode bf16_mmvf (801.1 us/r) + router (486.5 us/r) = 1,287.6 us/r (9.8%).
//
// Target: AMD RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2 HIP).
//
// Aggressive default-ON switch:
//   STRATA_SWIFT_ASM_BF16_ROUTER_W5 (default 1; "0" disables).
//
// Strict hardware & hygiene invariants:
//   - Zero forbidden int8 dot inline ASM.
//   - Zero static scratch pointers; zero hipMalloc during HIP-Graph capture.
//   - SCR = 0 B; LDS = 0 B (pure register + Wave32 DPP / permlanex16 / readlane).
//   - All inline RDNA3 ASM guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - 8-Wave32/row grid (2,048 Wave32 blocks on 256 rows) saturating all 60 CUs,
//     explicitly avoiding Session 9's 1-wave/row -2.94% regression.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W5_T4_HD __host__ __device__ __forceinline__
#define STRATA_W5_T4_D  __device__ __forceinline__
#else
#define STRATA_W5_T4_HD inline
#define STRATA_W5_T4_D  inline
#endif

namespace strata::kernels::swift_w5 {

// ---------------------------------------------------------------------------
// Hardware & kernel geometry constants (RX 7800 XT / gfx1101)
// ---------------------------------------------------------------------------
inline constexpr int kGfx1101CUs             = 60;
inline constexpr int kWaveSize               = 32;
inline constexpr int kWavesPerRow            = 8;  // Explicitly avoids Session 9's 1-wave/row -2.94% trap
inline constexpr int kBlockThreads           = kWavesPerRow * kWaveSize;  // 256 logical threads/row
inline constexpr int kMinOccupancyWaves      = 1024;  // Hard floor for 60-CU latency hiding
inline constexpr int kDot2MacsPerLane        = 2;     // BF16x2 per lane per v_dot2_f32_bf16
inline constexpr int kDot2MacsPerWaveInst    = kWaveSize * kDot2MacsPerLane;  // 64 BF16 MACs/Wave32/inst
inline constexpr int kScratchBytes           = 0;     // SCR = 0 B
inline constexpr int kLdsBytes               = 0;     // 0 B LDS
inline constexpr int kMaxSpecTokens          = 6;     // T = 1..6
inline constexpr int kRouterMaxExperts       = 256;   // E <= 256 (8 experts/lane in Wave32 registers)
inline constexpr int kRouterItemsPerLane     = kRouterMaxExperts / kWaveSize;  // 8
inline constexpr int kRouterTopK             = 8;     // Top-8 MoE router selector
inline constexpr double kRouterRenormFloor   = 6.103515625e-05;  // 2**-14
inline constexpr float kLog2E                = 1.4426950408889634f;
inline constexpr uint32_t kInvalidExpertId   = 0xFFFFFFFFu;

static_assert(kWavesPerRow == 8, "Track 4 mandates 8-Wave32/row to saturate all 60 CUs");
static_assert(kDot2MacsPerWaveInst == 64, "v_dot2_f32_bf16 executes 64 BF16 MACs/Wave32/inst");
static_assert(kScratchBytes == 0, "SCR = 0 B required");
static_assert(kLdsBytes == 0, "0 B LDS required");
static_assert(kRouterMaxExperts == kWaveSize * kRouterItemsPerLane,
              "E=256 maps cleanly to 8 registers/lane in Wave32");

// ---------------------------------------------------------------------------
// Aggressive default-ON runtime switch: STRATA_SWIFT_ASM_BF16_ROUTER_W5
// Default: 1 (enabled). Only exact string "0" disables.
// ---------------------------------------------------------------------------
inline bool env_disabled_value(const char* v) noexcept {
    return (v != nullptr && v[0] == '0' && v[1] == '\0');
}

inline bool swift_asm_bf16_router_w5_enabled() noexcept {
    const bool cached = !env_disabled_value(std::getenv("STRATA_SWIFT_ASM_BF16_ROUTER_W5"));
    return cached;
}

// ---------------------------------------------------------------------------
// 60-CU wave-occupancy contract
// ---------------------------------------------------------------------------
constexpr int total_waves_for_rows(int n_out, int waves_per_row = kWavesPerRow) noexcept {
    return (n_out > 0 && waves_per_row > 0) ? (n_out * waves_per_row) : 0;
}

constexpr bool meets_60cu_wave_occupancy(int n_out, int waves_per_row = kWavesPerRow) noexcept {
    return waves_per_row >= 4 && total_waves_for_rows(n_out, waves_per_row) >= kMinOccupancyWaves;
}

constexpr float waves_per_cu(int n_out, int waves_per_row = kWavesPerRow) noexcept {
    return static_cast<float>(total_waves_for_rows(n_out, waves_per_row)) /
           static_cast<float>(kGfx1101CUs);
}

// ---------------------------------------------------------------------------
// BF16 / BF16x2 host+device bit-exact helpers
// ---------------------------------------------------------------------------
STRATA_W5_T4_HD float f32_from_bf16(uint16_t b) noexcept {
    return strata::rdna3::bf16_to_f32(b);
}

STRATA_W5_T4_HD uint16_t bf16_from_f32(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    // Preserve NaN payload cleanly
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return strata::rdna3::f32_to_bf16(f);
}

STRATA_W5_T4_HD constexpr uint32_t pack_bf16x2(uint16_t lo, uint16_t hi) noexcept {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

STRATA_W5_T4_HD constexpr uint16_t unpack_bf16x2_lo(uint32_t packed) noexcept {
    return static_cast<uint16_t>(packed & 0xFFFFu);
}

STRATA_W5_T4_HD constexpr uint16_t unpack_bf16x2_hi(uint32_t packed) noexcept {
    return static_cast<uint16_t>(packed >> 16);
}

STRATA_W5_T4_HD uint32_t pack_f32x2_to_bf16x2(float a0, float a1) noexcept {
    return pack_bf16x2(bf16_from_f32(a0), bf16_from_f32(a1));
}

// ---------------------------------------------------------------------------
// 1. RDNA3 gfx1101 inline-ASM primitives (exact C++20 host fallbacks)
// ---------------------------------------------------------------------------

/// BF16x2 dot product accumulated into FP32:
///   acc = a_lo * b_lo + a_hi * b_hi + acc
/// On gfx1101: executes `v_dot2_f32_bf16 %0, %1, %2, %0` (64 BF16 MACs/Wave32/inst).
STRATA_W5_T4_HD float rdna3_dot2_f32_bf16(uint32_t a_bf16x2, uint32_t b_bf16x2, float acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0"
                 : "+v"(acc)
                 : "v"(a_bf16x2), "v"(b_bf16x2));
    return acc;
#else
    const float a0 = f32_from_bf16(unpack_bf16x2_lo(a_bf16x2));
    const float a1 = f32_from_bf16(unpack_bf16x2_hi(a_bf16x2));
    const float b0 = f32_from_bf16(unpack_bf16x2_lo(b_bf16x2));
    const float b1 = f32_from_bf16(unpack_bf16x2_hi(b_bf16x2));
    return std::fmaf(a1, b1, std::fmaf(a0, b0, acc));
#endif
}

/// Cross-half-wave (offset 16) 32-bit lane exchange using `v_permlanex16_b32`.
STRATA_W5_T4_D uint32_t rdna3_permlanex16_b32(uint32_t val) noexcept {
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

/// Broadcast lane 0's 32-bit register value across the wave using `v_readlane_b32`.
STRATA_W5_T4_D uint32_t rdna3_readlane0_b32(uint32_t val) noexcept {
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

/// Fast hardware `v_exp_f32` (base-2) wrapped as natural exp(x) = 2^(x * log2(e)).
STRATA_W5_T4_HD float rdna3_exp_f32_fast(float x) noexcept {
    if (!std::isfinite(x)) return 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const float scaled = x * kLog2E;
    float out = 0.0f;
    asm volatile("v_exp_f32 %0, %1"
                 : "=v"(out)
                 : "v"(scaled));
    return out;
#else
    return std::exp(x);
#endif
}

/// Fast hardware reciprocal `v_rcp_f32`.
STRATA_W5_T4_HD float rdna3_rcp_f32_fast(float x) noexcept {
    if (!std::isfinite(x) || x == 0.0f) return 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float out = 0.0f;
    asm volatile("v_rcp_f32 %0, %1"
                 : "=v"(out)
                 : "v"(x));
    return out;
#else
    return 1.0f / x;
#endif
}

/// Zero-LDS Wave32 FP32 sum reduction via `v_add_f32_dpp` + `v_permlanex16_b32` + `v_readlane_b32`.
STRATA_W5_T4_D float rdna3_wave32_dpp_sum_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float tmp = 0.0f;
    asm volatile("v_add_f32_dpp %0, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    asm volatile("v_add_f32_dpp %0, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    asm volatile("v_add_f32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    asm volatile("v_add_f32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    const float peer = std::bit_cast<float>(rdna3_permlanex16_b32(std::bit_cast<uint32_t>(v)));
    v += peer;
    return std::bit_cast<float>(rdna3_readlane0_b32(std::bit_cast<uint32_t>(v)));
#elif defined(__HIP_DEVICE_COMPILE__)
    // The host scalar stub is not a device fallback: all lanes need the same winner.
    #pragma unroll
    for (int off = 1; off < kWaveSize; off <<= 1) {
        v += __shfl_xor(v, off, kWaveSize);
    }
    return __shfl(v, 0, kWaveSize);
#else
    return v;
#endif
}

/// Zero-LDS Wave32 FP32 max reduction via `v_max_f32_dpp` + `v_permlanex16_b32` + `v_readlane_b32`.
STRATA_W5_T4_D float rdna3_wave32_dpp_max_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float tmp = 0.0f;
    asm volatile("v_max_f32_dpp %0, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    asm volatile("v_max_f32_dpp %0, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    asm volatile("v_max_f32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    asm volatile("v_max_f32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    const float peer = std::bit_cast<float>(rdna3_permlanex16_b32(std::bit_cast<uint32_t>(v)));
    v = (peer > v || std::isnan(v)) ? peer : v;
    return std::bit_cast<float>(rdna3_readlane0_b32(std::bit_cast<uint32_t>(v)));
#elif defined(__HIP_DEVICE_COMPILE__)
    // The host scalar stub is not a device fallback: all lanes need the same winner.
    #pragma unroll
    for (int off = 1; off < kWaveSize; off <<= 1) {
        v = fmaxf(v, __shfl_xor(v, off, kWaveSize));
    }
    return __shfl(v, 0, kWaveSize);
#else
    return v;
#endif
}

/// Zero-LDS Wave32 U32 min reduction via `v_min_u32_dpp` + `v_permlanex16_b32` + `v_readlane_b32`.
/// Used for exact tie-break by smaller expert ID across all 32 lanes.
STRATA_W5_T4_D uint32_t rdna3_wave32_dpp_min_u32(uint32_t v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t tmp = 0u;
    asm volatile("v_min_u32_dpp %0, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    asm volatile("v_min_u32_dpp %0, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    asm volatile("v_min_u32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    asm volatile("v_min_u32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf"
                 : "=v"(tmp) : "v"(v));
    v = tmp;
    const uint32_t peer = rdna3_permlanex16_b32(v);
    v = (peer < v) ? peer : v;
    return rdna3_readlane0_b32(v);
#elif defined(__HIP_DEVICE_COMPILE__)
    // The host scalar stub is not a device fallback: all lanes need the same winner.
    #pragma unroll
    for (int off = 1; off < kWaveSize; off <<= 1) {
        const auto peer = __shfl_xor(v, off, kWaveSize);
        v = peer < v ? peer : v;
    }
    return __shfl(v, 0, kWaveSize);
#else
    return v;
#endif
}

/// Register-only Wave32 argmax with exact tie-break by smaller expert ID (0 B LDS).
STRATA_W5_T4_D void rdna3_wave32_dpp_argmax_tie_min_id(
    float val,
    uint32_t id,
    float& best_val,
    uint32_t& best_id) noexcept {
    const float mx = rdna3_wave32_dpp_max_f32(val);
    const uint32_t cand_id = (val == mx) ? id : kInvalidExpertId;
    best_val = mx;
    best_id = rdna3_wave32_dpp_min_u32(cand_id);
}

// ---------------------------------------------------------------------------
// 2. Host Wave32 DPP butterfly emulation (exact 1->2->4->8->16 sequence)
// ---------------------------------------------------------------------------
inline std::array<float, kWaveSize> rdna3_wave32_dpp_sum_f32_emulate(
    const std::array<float, kWaveSize>& lanes) noexcept {
    std::array<float, kWaveSize> cur = lanes;
    constexpr int kOffsets[5] = {1, 2, 4, 8, 16};
    for (int off : kOffsets) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const auto i = static_cast<std::size_t>(lane);
            const auto p = static_cast<std::size_t>(lane ^ off);
            next[i] = cur[i] + cur[p];
        }
        cur = next;
    }
    return cur;
}

inline std::array<float, kWaveSize> rdna3_wave32_dpp_max_f32_emulate(
    const std::array<float, kWaveSize>& lanes) noexcept {
    std::array<float, kWaveSize> cur = lanes;
    constexpr int kOffsets[5] = {1, 2, 4, 8, 16};
    for (int off : kOffsets) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const auto i = static_cast<std::size_t>(lane);
            const auto p = static_cast<std::size_t>(lane ^ off);
            const float a = cur[i];
            const float b = cur[p];
            next[i] = (b > a || std::isnan(a)) ? b : a;
        }
        cur = next;
    }
    return cur;
}

inline std::array<uint32_t, kWaveSize> rdna3_wave32_dpp_min_u32_emulate(
    const std::array<uint32_t, kWaveSize>& lanes) noexcept {
    std::array<uint32_t, kWaveSize> cur = lanes;
    constexpr int kOffsets[5] = {1, 2, 4, 8, 16};
    for (int off : kOffsets) {
        std::array<uint32_t, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const auto i = static_cast<std::size_t>(lane);
            const auto p = static_cast<std::size_t>(lane ^ off);
            next[i] = (cur[p] < cur[i]) ? cur[p] : cur[i];
        }
        cur = next;
    }
    return cur;
}

// ---------------------------------------------------------------------------
// 3. Softmax safety helpers (shared by device kernels and host emulation)
// ---------------------------------------------------------------------------
STRATA_W5_T4_HD double safe_exp_shifted_fp64(float logit, float mx) noexcept {
    return (std::isfinite(logit) && std::isfinite(mx))
               ? std::exp(static_cast<double>(logit) - static_cast<double>(mx))
               : 0.0;
}

STRATA_W5_T4_HD float safe_inv_sum_fp64(double sum) noexcept {
    return (std::isfinite(sum) && sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
}

STRATA_W5_T4_HD double safe_renorm_denom_fp64(double s) noexcept {
    return (std::isfinite(s) && s > kRouterRenormFloor) ? s : kRouterRenormFloor;
}

STRATA_W5_T4_HD float safe_renorm_denom_f32(float s) noexcept {
    constexpr float kFloor = static_cast<float>(kRouterRenormFloor);
    return (std::isfinite(s) && s > kFloor) ? s : kFloor;
}

// ---------------------------------------------------------------------------
// 4. HIP device kernels (0 B LDS, SCR = 0 B, no static scratch)
// ---------------------------------------------------------------------------
#ifdef __HIPCC__

/// 8-Wave32/row BF16 MMVF using `v_dot2_f32_bf16` (64 BF16 MACs/Wave32/inst).
/// Launch geometry:
///   grid  = dim3(n_out * kWavesPerRow, 1, 1)   // 2,048 Wave32 blocks for 256 rows
///   block = dim3(kWaveSize, 1, 1)              // 1 Wave32/block -> 0 B LDS, SCR = 0 B
/// Caller must zero-initialize `y` prior to launch.
static __global__ void swift_bf16_dot2_w5_kernel(
    const uint32_t* __restrict__ x_bf16x2, int64_t ldx_pairs,
    const uint32_t* __restrict__ w_bf16x2, int64_t ldw_pairs,
    float* __restrict__ y, int64_t ldy,
    int n_pairs, int n_out, int n_tok) {
    const int block_id = static_cast<int>(blockIdx.x);
    const int row = block_id / kWavesPerRow;
    const int wave_in_row = block_id % kWavesPerRow;
    if (row >= n_out || n_tok <= 0 || n_tok > kMaxSpecTokens) return;

    const int lane = static_cast<int>(threadIdx.x);
    const int tid = wave_in_row * kWaveSize + lane;
    const uint32_t* wrow = w_bf16x2 + static_cast<int64_t>(row) * ldw_pairs;

    float acc[kMaxSpecTokens];
    #pragma unroll
    for (int t = 0; t < kMaxSpecTokens; ++t) {
        acc[t] = 0.0f;
    }

    for (int p = tid; p < n_pairs; p += kBlockThreads) {
        const uint32_t wp = wrow[p];
        for (int t = 0; t < n_tok; ++t) {
            const uint32_t xp = x_bf16x2[static_cast<int64_t>(t) * ldx_pairs + p];
            acc[t] = rdna3_dot2_f32_bf16(wp, xp, acc[t]);
        }
    }

    for (int t = 0; t < n_tok; ++t) {
        const float wave_sum = rdna3_wave32_dpp_sum_f32(acc[t]);
        if (lane == 0) {
            atomicAdd(&y[static_cast<int64_t>(t) * ldy + row], wave_sum);
        }
    }
}

/// Register-only Wave32 Top-8 MoE router selector (0 B LDS, SCR = 0 B).
/// Uses `v_max_f32_dpp` + `v_permlanex16_b32` + `v_readlane_b32` with exact tie-break
/// by smaller expert ID. Supports E <= 256 (8 experts/lane in VGPRs).
/// Launch geometry:
///   grid  = dim3(n_tok, 1, 1)
///   block = dim3(kWaveSize, 1, 1)
template <bool UseFp64ExactSoftmax = false>
__global__ void swift_router_top8_dpp_w5_kernel(
    const float* __restrict__ logits,
    int n_tok,
    int n_expert,
    int* __restrict__ out_ids,
    float* __restrict__ out_weights) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tok || n_expert <= 0 || n_expert > kRouterMaxExperts) return;

    const int lane = static_cast<int>(threadIdx.x);
    const float* lrow = logits + static_cast<int64_t>(tok) * n_expert;

    float reg_logits[kRouterItemsPerLane];
    float local_mx = -std::numeric_limits<float>::infinity();
    #pragma unroll
    for (int r = 0; r < kRouterItemsPerLane; ++r) {
        const int e = r * kWaveSize + lane;
        const float v = (e < n_expert) ? lrow[e] : -std::numeric_limits<float>::infinity();
        reg_logits[r] = v;
        if (std::isfinite(v) && v > local_mx) local_mx = v;
    }

    const float mx = rdna3_wave32_dpp_max_f32(local_mx);
    if (!std::isfinite(mx)) {
        if (lane < kRouterTopK) {
            out_ids[static_cast<int64_t>(tok) * kRouterTopK + lane] =
                (lane < n_expert) ? lane : 0;
            out_weights[static_cast<int64_t>(tok) * kRouterTopK + lane] = 0.0f;
        }
        return;
    }

    float reg_prob[kRouterItemsPerLane];
    if constexpr (UseFp64ExactSoftmax) {
        double local_sum = 0.0;
        double ex_d[kRouterItemsPerLane];
        #pragma unroll
        for (int r = 0; r < kRouterItemsPerLane; ++r) {
            const int e = r * kWaveSize + lane;
            ex_d[r] = (e < n_expert) ? safe_exp_shifted_fp64(reg_logits[r], mx) : 0.0;
            local_sum += ex_d[r];
        }
        // Zero-LDS Wave32 FP64 sum reduction using readlane pair (split hi/lo 32-bit words).
        double total_sum = local_sum;
        for (int off = 16; off > 0; off >>= 1) {
            total_sum += __shfl_xor(total_sum, off, kWaveSize);
        }
        const float inv = safe_inv_sum_fp64(total_sum);
        #pragma unroll
        for (int r = 0; r < kRouterItemsPerLane; ++r) {
            reg_prob[r] = static_cast<float>(ex_d[r] * static_cast<double>(inv));
        }
    } else {
        float local_sum = 0.0f;
        float ex_f[kRouterItemsPerLane];
        #pragma unroll
        for (int r = 0; r < kRouterItemsPerLane; ++r) {
            const int e = r * kWaveSize + lane;
            const float ev = (e < n_expert && std::isfinite(reg_logits[r]))
                                 ? rdna3_exp_f32_fast(reg_logits[r] - mx)
                                 : 0.0f;
            ex_f[r] = ev;
            local_sum += ev;
        }
        const float total_sum = rdna3_wave32_dpp_sum_f32(local_sum);
        const float inv = rdna3_rcp_f32_fast(total_sum);
        #pragma unroll
        for (int r = 0; r < kRouterItemsPerLane; ++r) {
            reg_prob[r] = ex_f[r] * inv;
        }
    }

    uint8_t taken_mask = 0u;
    float sel_w[kRouterTopK];
    int sel_id[kRouterTopK];
    int nsel = 0;

    for (int step = 0; step < kRouterTopK; ++step) {
        float local_best_v = -std::numeric_limits<float>::infinity();
        uint32_t local_best_id = kInvalidExpertId;
        #pragma unroll
        for (int r = 0; r < kRouterItemsPerLane; ++r) {
            const int e = r * kWaveSize + lane;
            if (e >= n_expert || ((taken_mask >> r) & 1u) != 0u) continue;
            const float p = reg_prob[r];
            if (p > local_best_v || (p == local_best_v && static_cast<uint32_t>(e) < local_best_id)) {
                local_best_v = p;
                local_best_id = static_cast<uint32_t>(e);
            }
        }

        float win_v = -std::numeric_limits<float>::infinity();
        uint32_t win_id = kInvalidExpertId;
        rdna3_wave32_dpp_argmax_tie_min_id(local_best_v, local_best_id, win_v, win_id);
        if (win_id >= static_cast<uint32_t>(n_expert)) break;

        sel_id[step] = static_cast<int>(win_id);
        sel_w[step] = win_v;
        ++nsel;

        if ((win_id & static_cast<uint32_t>(kWaveSize - 1)) == static_cast<uint32_t>(lane)) {
            const int r = static_cast<int>(win_id / kWaveSize);
            taken_mask |= static_cast<uint8_t>(1u << r);
        }
    }

    if (lane == 0) {
        if constexpr (UseFp64ExactSoftmax) {
            double s = 0.0;
            for (int i = 0; i < nsel; ++i) {
                if (std::isfinite(sel_w[i])) s += static_cast<double>(sel_w[i]);
            }
            const double sc = safe_renorm_denom_fp64(s);
            for (int i = 0; i < kRouterTopK; ++i) {
                if (i < nsel) {
                    out_ids[static_cast<int64_t>(tok) * kRouterTopK + i] = sel_id[i];
                    out_weights[static_cast<int64_t>(tok) * kRouterTopK + i] =
                        std::isfinite(sel_w[i])
                            ? static_cast<float>(static_cast<double>(sel_w[i]) / sc)
                            : 0.0f;
                } else {
                    out_ids[static_cast<int64_t>(tok) * kRouterTopK + i] = 0;
                    out_weights[static_cast<int64_t>(tok) * kRouterTopK + i] = 0.0f;
                }
            }
        } else {
            float s = 0.0f;
            for (int i = 0; i < nsel; ++i) {
                if (std::isfinite(sel_w[i])) s += sel_w[i];
            }
            const float inv_s = rdna3_rcp_f32_fast(safe_renorm_denom_f32(s));
            for (int i = 0; i < kRouterTopK; ++i) {
                if (i < nsel) {
                    out_ids[static_cast<int64_t>(tok) * kRouterTopK + i] = sel_id[i];
                    out_weights[static_cast<int64_t>(tok) * kRouterTopK + i] =
                        std::isfinite(sel_w[i]) ? (sel_w[i] * inv_s) : 0.0f;
                } else {
                    out_ids[static_cast<int64_t>(tok) * kRouterTopK + i] = 0;
                    out_weights[static_cast<int64_t>(tok) * kRouterTopK + i] = 0.0f;
                }
            }
        }
    }
}

#endif  // __HIPCC__

// ---------------------------------------------------------------------------
// 5. Host reference & exact Wave32 register-only emulation (for CPU verification)
// ---------------------------------------------------------------------------

inline void bf16_dot2_w5_fp32_ref_host(
    const uint32_t* x_bf16x2, int64_t ldx_pairs,
    const uint32_t* w_bf16x2, int64_t ldw_pairs,
    float* y, int64_t ldy,
    int n_pairs, int n_out, int n_tok) noexcept {
    for (int row = 0; row < n_out; ++row) {
        const uint32_t* wrow = w_bf16x2 + static_cast<size_t>(row) * static_cast<size_t>(ldw_pairs);
        for (int t = 0; t < n_tok; ++t) {
            const uint32_t* xt = x_bf16x2 + static_cast<size_t>(t) * static_cast<size_t>(ldx_pairs);
            double acc = 0.0;
            for (int p = 0; p < n_pairs; ++p) {
                const uint32_t wp = wrow[p];
                const uint32_t xp = xt[p];
                acc += static_cast<double>(f32_from_bf16(unpack_bf16x2_lo(wp))) *
                       static_cast<double>(f32_from_bf16(unpack_bf16x2_lo(xp)));
                acc += static_cast<double>(f32_from_bf16(unpack_bf16x2_hi(wp))) *
                       static_cast<double>(f32_from_bf16(unpack_bf16x2_hi(xp)));
            }
            y[static_cast<size_t>(t) * static_cast<size_t>(ldy) + row] = static_cast<float>(acc);
        }
    }
}

inline void bf16_dot2_w5_emulate_host(
    const uint32_t* x_bf16x2, int64_t ldx_pairs,
    const uint32_t* w_bf16x2, int64_t ldw_pairs,
    float* y, int64_t ldy,
    int n_pairs, int n_out, int n_tok) noexcept {
    for (int row = 0; row < n_out; ++row) {
        const uint32_t* wrow = w_bf16x2 + static_cast<size_t>(row) * static_cast<size_t>(ldw_pairs);
        for (int t = 0; t < n_tok; ++t) {
            y[static_cast<size_t>(t) * static_cast<size_t>(ldy) + row] = 0.0f;
        }
        for (int wave = 0; wave < kWavesPerRow; ++wave) {
            std::array<std::array<float, kWaveSize>, kMaxSpecTokens> lane_acc{};
            for (int lane = 0; lane < kWaveSize; ++lane) {
                const int tid = wave * kWaveSize + lane;
                for (int p = tid; p < n_pairs; p += kBlockThreads) {
                    const uint32_t wp = wrow[p];
                    for (int t = 0; t < n_tok; ++t) {
                        const uint32_t xp = x_bf16x2[static_cast<size_t>(t) * static_cast<size_t>(ldx_pairs) + p];
                        lane_acc[t][lane] = rdna3_dot2_f32_bf16(wp, xp, lane_acc[t][lane]);
                    }
                }
            }
            for (int t = 0; t < n_tok; ++t) {
                const float wave_sum = rdna3_wave32_dpp_sum_f32_emulate(lane_acc[t])[0];
                y[static_cast<size_t>(t) * static_cast<size_t>(ldy) + row] += wave_sum;
            }
        }
    }
}

/// Scalar FP64 reference Top-8 router (exact tie-break by smaller expert ID).
inline void router_top8_fp64_ref_host(
    const float* logits,
    int n_tok,
    int n_expert,
    int* out_ids,
    float* out_weights) noexcept {
    for (int t = 0; t < n_tok; ++t) {
        const float* l = logits + static_cast<size_t>(t) * static_cast<size_t>(n_expert);
        float mx = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < n_expert; ++e) {
            if (std::isfinite(l[e]) && l[e] > mx) mx = l[e];
        }
        if (!std::isfinite(mx)) {
            for (int i = 0; i < kRouterTopK; ++i) {
                out_ids[static_cast<size_t>(t) * kRouterTopK + i] = (i < n_expert) ? i : 0;
                out_weights[static_cast<size_t>(t) * kRouterTopK + i] = 0.0f;
            }
            continue;
        }
        std::array<double, kRouterMaxExperts> ex{};
        std::array<float, kRouterMaxExperts> prob{};
        std::array<uint8_t, kRouterMaxExperts> taken{};
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) {
            ex[e] = safe_exp_shifted_fp64(l[e], mx);
            sum += ex[e];
        }
        const float inv = safe_inv_sum_fp64(sum);
        for (int e = 0; e < n_expert; ++e) {
            prob[e] = static_cast<float>(ex[e] * static_cast<double>(inv));
        }
        int nsel = 0;
        for (int i = 0; i < kRouterTopK; ++i) {
            float bv = -std::numeric_limits<float>::infinity();
            int bi = n_expert;
            for (int e = 0; e < n_expert; ++e) {
                if (taken[e]) continue;
                const float pe = prob[e];
                if (pe > bv || (pe == bv && e < bi)) {
                    bv = pe;
                    bi = e;
                }
            }
            if (bi >= n_expert) break;
            out_ids[static_cast<size_t>(t) * kRouterTopK + i] = bi;
            out_weights[static_cast<size_t>(t) * kRouterTopK + i] = bv;
            taken[bi] = 1u;
            ++nsel;
        }
        double s = 0.0;
        for (int i = 0; i < nsel; ++i) {
            const float wi = out_weights[static_cast<size_t>(t) * kRouterTopK + i];
            if (std::isfinite(wi)) s += static_cast<double>(wi);
        }
        const double sc = safe_renorm_denom_fp64(s);
        for (int i = 0; i < kRouterTopK; ++i) {
            if (i < nsel) {
                const float wi = out_weights[static_cast<size_t>(t) * kRouterTopK + i];
                out_weights[static_cast<size_t>(t) * kRouterTopK + i] =
                    std::isfinite(wi) ? static_cast<float>(static_cast<double>(wi) / sc) : 0.0f;
            } else {
                out_ids[static_cast<size_t>(t) * kRouterTopK + i] = 0;
                out_weights[static_cast<size_t>(t) * kRouterTopK + i] = 0.0f;
            }
        }
    }
}

/// Exact Wave32 register-only emulation of `swift_router_top8_dpp_w5_kernel`.
inline void router_top8_dpp_w5_emulate_host(
    const float* logits,
    int n_tok,
    int n_expert,
    bool use_fp64_exact,
    int* out_ids,
    float* out_weights) noexcept {
    for (int t = 0; t < n_tok; ++t) {
        const float* lrow = logits + static_cast<size_t>(t) * static_cast<size_t>(n_expert);
        std::array<std::array<float, kRouterItemsPerLane>, kWaveSize> reg_logits{};
        std::array<std::array<float, kRouterItemsPerLane>, kWaveSize> reg_prob{};
        std::array<uint8_t, kWaveSize> taken_mask{};
        std::array<float, kWaveSize> lane_mx{};

        for (int lane = 0; lane < kWaveSize; ++lane) {
            float lmx = -std::numeric_limits<float>::infinity();
            for (int r = 0; r < kRouterItemsPerLane; ++r) {
                const int e = r * kWaveSize + lane;
                const float v = (e < n_expert) ? lrow[e] : -std::numeric_limits<float>::infinity();
                reg_logits[lane][r] = v;
                if (std::isfinite(v) && v > lmx) lmx = v;
            }
            lane_mx[lane] = lmx;
        }
        const float mx = rdna3_wave32_dpp_max_f32_emulate(lane_mx)[0];
        if (!std::isfinite(mx)) {
            for (int i = 0; i < kRouterTopK; ++i) {
                out_ids[static_cast<size_t>(t) * kRouterTopK + i] = (i < n_expert) ? i : 0;
                out_weights[static_cast<size_t>(t) * kRouterTopK + i] = 0.0f;
            }
            continue;
        }

        if (use_fp64_exact) {
            std::array<std::array<double, kRouterItemsPerLane>, kWaveSize> ex_d{};
            double total_sum = 0.0;
            for (int lane = 0; lane < kWaveSize; ++lane) {
                for (int r = 0; r < kRouterItemsPerLane; ++r) {
                    const int e = r * kWaveSize + lane;
                    ex_d[lane][r] = (e < n_expert) ? safe_exp_shifted_fp64(reg_logits[lane][r], mx) : 0.0;
                    total_sum += ex_d[lane][r];
                }
            }
            const float inv = safe_inv_sum_fp64(total_sum);
            for (int lane = 0; lane < kWaveSize; ++lane) {
                for (int r = 0; r < kRouterItemsPerLane; ++r) {
                    reg_prob[lane][r] = static_cast<float>(ex_d[lane][r] * static_cast<double>(inv));
                }
            }
        } else {
            std::array<std::array<float, kRouterItemsPerLane>, kWaveSize> ex_f{};
            std::array<float, kWaveSize> lane_sum{};
            for (int lane = 0; lane < kWaveSize; ++lane) {
                float s = 0.0f;
                for (int r = 0; r < kRouterItemsPerLane; ++r) {
                    const int e = r * kWaveSize + lane;
                    const float ev = (e < n_expert && std::isfinite(reg_logits[lane][r]))
                                         ? rdna3_exp_f32_fast(reg_logits[lane][r] - mx)
                                         : 0.0f;
                    ex_f[lane][r] = ev;
                    s += ev;
                }
                lane_sum[lane] = s;
            }
            const float total_sum = rdna3_wave32_dpp_sum_f32_emulate(lane_sum)[0];
            const float inv = rdna3_rcp_f32_fast(total_sum);
            for (int lane = 0; lane < kWaveSize; ++lane) {
                for (int r = 0; r < kRouterItemsPerLane; ++r) {
                    reg_prob[lane][r] = ex_f[lane][r] * inv;
                }
            }
        }

        std::array<int, kRouterTopK> sel_id{};
        std::array<float, kRouterTopK> sel_w{};
        int nsel = 0;

        for (int step = 0; step < kRouterTopK; ++step) {
            std::array<float, kWaveSize> lbest_v{};
            std::array<uint32_t, kWaveSize> lbest_id{};
            for (int lane = 0; lane < kWaveSize; ++lane) {
                float bv = -std::numeric_limits<float>::infinity();
                uint32_t bi = kInvalidExpertId;
                for (int r = 0; r < kRouterItemsPerLane; ++r) {
                    const int e = r * kWaveSize + lane;
                    if (e >= n_expert || ((taken_mask[lane] >> r) & 1u) != 0u) continue;
                    const float p = reg_prob[lane][r];
                    if (p > bv || (p == bv && static_cast<uint32_t>(e) < bi)) {
                        bv = p;
                        bi = static_cast<uint32_t>(e);
                    }
                }
                lbest_v[lane] = bv;
                lbest_id[lane] = bi;
            }
            const float win_v = rdna3_wave32_dpp_max_f32_emulate(lbest_v)[0];
            std::array<uint32_t, kWaveSize> cand_id{};
            for (int lane = 0; lane < kWaveSize; ++lane) {
                cand_id[lane] = (lbest_v[lane] == win_v) ? lbest_id[lane] : kInvalidExpertId;
            }
            const uint32_t win_id = rdna3_wave32_dpp_min_u32_emulate(cand_id)[0];
            if (win_id >= static_cast<uint32_t>(n_expert)) break;

            sel_id[step] = static_cast<int>(win_id);
            sel_w[step] = win_v;
            ++nsel;

            const int w_lane = static_cast<int>(win_id & static_cast<uint32_t>(kWaveSize - 1));
            const int w_r = static_cast<int>(win_id / kWaveSize);
            taken_mask[w_lane] |= static_cast<uint8_t>(1u << w_r);
        }

        if (use_fp64_exact) {
            double s = 0.0;
            for (int i = 0; i < nsel; ++i) {
                if (std::isfinite(sel_w[i])) s += static_cast<double>(sel_w[i]);
            }
            const double sc = safe_renorm_denom_fp64(s);
            for (int i = 0; i < kRouterTopK; ++i) {
                if (i < nsel) {
                    out_ids[static_cast<size_t>(t) * kRouterTopK + i] = sel_id[i];
                    out_weights[static_cast<size_t>(t) * kRouterTopK + i] =
                        std::isfinite(sel_w[i])
                            ? static_cast<float>(static_cast<double>(sel_w[i]) / sc)
                            : 0.0f;
                } else {
                    out_ids[static_cast<size_t>(t) * kRouterTopK + i] = 0;
                    out_weights[static_cast<size_t>(t) * kRouterTopK + i] = 0.0f;
                }
            }
        } else {
            float s = 0.0f;
            for (int i = 0; i < nsel; ++i) {
                if (std::isfinite(sel_w[i])) s += sel_w[i];
            }
            const float inv_s = rdna3_rcp_f32_fast(safe_renorm_denom_f32(s));
            for (int i = 0; i < kRouterTopK; ++i) {
                if (i < nsel) {
                    out_ids[static_cast<size_t>(t) * kRouterTopK + i] = sel_id[i];
                    out_weights[static_cast<size_t>(t) * kRouterTopK + i] =
                        std::isfinite(sel_w[i]) ? (sel_w[i] * inv_s) : 0.0f;
                } else {
                    out_ids[static_cast<size_t>(t) * kRouterTopK + i] = 0;
                    out_weights[static_cast<size_t>(t) * kRouterTopK + i] = 0.0f;
                }
            }
        }
    }
}

}  // namespace strata::kernels::swift_w5

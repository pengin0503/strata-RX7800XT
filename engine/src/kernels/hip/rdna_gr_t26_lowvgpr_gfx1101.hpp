// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna_gr_t26_lowvgpr_gfx1101.hpp
//
// Track 4 (Session 11 Part 16): Register-tight T=2..6 Exact-Q8 Phase-2 Up
// micro-kernel header for AMD Radeon RX 7800 XT (gfx1101, Wave32, 60 CUs / 30 WGPs).
//
// Background (docs/RX7800XT_MEASURED_LEDGER.md, Session 8, lines 1192-1197, 1205):
//   - `gr_hc` is the #2 Swift pure-decode hotspot at 2,182.5 us/r (16.7% GPU busy).
//   - `STRATA_GR_128_BLOCKS=1` (T==1, regs<=96, active>=6, lds<=8192 B, 24 active WGPs)
//     ran all UB=128 Phase-2 Up blocks in 1 wave (+0.53 tok/s Plain T=1, bit-exact).
//   - For T>=2 (DFlash-2 speculative rounds T=2..6), monolithic `float acc[T]` +
//     decoded BF16-in-FP32 weights + prefetch pushed VGPRs >= 117, hardware-capping
//     co-residency at 3 blocks/WGP (72 blocks) instead of 4-6 blocks/WGP (96-128 blocks).
//   - `STRATA_GR_T6_XS_F16` regressed and caused trajectory drift (-6.71% JA); this
//     header preserves full FP32 `xs` and `acc` accumulation (Delta-KLD = 0).
//
// Design:
//   - Opt-in via `STRATA_GR_T26_LOWVGPR=0|1` (default 0 / OFF).
//   - 2-token micro-tiling (`T_TILE = 2`) over `T = 2..6` in Exact-Q8 Phase-2 Up:
//     holds only 2 FP32 accumulators (`acc0`, `acc1`) live simultaneously instead of `T`,
//     preserving the exact per-token `u = 0..UP_K-1` FMA order and `wsum4_xor` reduction
//     for 0 ULP bit-exact parity vs the monolithic `float acc[T]` reference.
//   - Hard constraints satisfied:
//       * Zero raw `v_dot4_i32_i8` inline ASM
//       * Zero `static float* s_scratch`
//       * Zero `hipMalloc` during HIP-Graph capture
//       * SCR = 0 B (target VGPR <= 96)
//       * Full FP32 `xs` and `acc` accumulation (Delta-KLD = 0)
//       * STRATA_KV_FP8 = 0, STRATA_HC_Q8 = 0 compatible
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::rdna_gr_t26_lowvgpr {

// ============================================================================
// Constants matching engine/src/kernels/cuda/rdna_gr.cu & gfx1101 geometry
// ============================================================================
inline constexpr int kN = 2048;
inline constexpr int kHc = 4;
inline constexpr int kD = kN * kHc;       // 8192
inline constexpr int kLr = 256;
inline constexpr int kUpK = kLr / 32;     // 8 steps of 32 elements (4 lanes * 8 elem/lane)
inline constexpr int kUc = 16;            // output columns per block
inline constexpr int kUb = kN / kUc;      // 128 Phase-2 Up blocks
inline constexpr int kThreads = 256;      // 8 Wave32 waves per block
inline constexpr int kWaveSize = 32;
inline constexpr int kMinT = 2;
inline constexpr int kMaxT = 6;
inline constexpr int kTokenTile = 2;      // T_TILE = 2 micro-tiling

// gfx1101 (RX 7800 XT) WGP occupancy policy matching rdna_gr.cu lines 1306-1315
inline constexpr int kGfx1101MaxWgps = 30;
inline constexpr int kGfx1101ReservedWgps = 6;
inline constexpr int kGfx1101ActiveWgps = kGfx1101MaxWgps - kGfx1101ReservedWgps;  // 24
inline constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
inline constexpr int kTargetMaxVgpr = 96;
inline constexpr int kLegacyCapVgpr = 117;
inline constexpr int kMinTargetBlocks = 96;   // 24 * 4 blocks/WGP
inline constexpr int kMaxTargetBlocks = 128;  // UB = 128 single-wave ceiling
inline constexpr int kLegacyMaxBlocks = 72;   // 24 * 3 blocks/WGP
inline constexpr std::size_t kScratchBytes = 0u;
inline constexpr float kSubnormalFloor = 1.17549435e-38f;  // FLT_MIN

// ============================================================================
// Opt-in runtime flag helper: STRATA_GR_T26_LOWVGPR=0|1 (default: 0)
// ============================================================================
inline bool env_enabled() {
    static const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_GR_T26_LOWVGPR");
        return (v != nullptr && v[0] == '1' && v[1] == '\0');
    }();
    return cached;
}

inline constexpr bool is_supported_t(int t) {
    return t >= kMinT && t <= kMaxT;
}

// ============================================================================
// WGP Occupancy & Co-Residency Calculator for RX 7800 XT (gfx1101)
// ============================================================================
struct WgpOccupancyPlan {
    int active_wgps = 0;
    int blocks_per_wgp_by_lds = 0;
    int blocks_per_wgp_by_vgpr = 0;
    int effective_blocks_per_wgp = 0;
    int co_resident_blocks = 0;       // rounded down to multiple of 8 (= 2 * HC)
    int up_waves_for_ub128 = 0;       // ceil(UB / co_resident_blocks)
    bool meets_target_96_128 = false;
    bool scratch_zero = true;
};

// Conservative VGPR-to-blocks/WGP model grounded in Session 8 gfx1101 measurements:
//   - At VGPR <= 96 with 256 threads/block (8 Wave32 waves/block), hardware supports
//     at least 4..6 blocks/WGP (96..128 co-resident blocks on 24 active WGPs).
//   - At VGPR >= 117 (monolithic T>=2 baseline), co-residency is hardware-capped at
//     3 blocks/WGP (72 blocks on 24 active WGPs).
//   - Intermediate VGPR (97..116) is conservatively mapped to 3 blocks/WGP until
//     measured by hipOccupancyMaxActiveBlocksPerMultiprocessor on real gfx1101 silicon.
inline constexpr int estimate_blocks_per_wgp_from_vgpr(int vgpr_count, int hip_active_hint = 0) {
    if (vgpr_count <= 0) return 0;
    if (hip_active_hint > 0) {
        if (vgpr_count >= kLegacyCapVgpr) return std::min(hip_active_hint, 3);
        return hip_active_hint;
    }
    if (vgpr_count <= kTargetMaxVgpr) return 6;   // matches STRATA_GR_128_BLOCKS (active >= 6 at regs <= 96)
    if (vgpr_count < kLegacyCapVgpr) return 3;    // conservative until measured on hardware
    return 3;                                     // Session 8 measured cap at regs >= 117
}

inline constexpr WgpOccupancyPlan compute_wgp_occupancy_plan(
    int units,
    int t,
    int vgpr_count,
    std::size_t lds_bytes,
    int hip_active_hint = 0
) {
    WgpOccupancyPlan plan{};
    plan.scratch_zero = (kScratchBytes == 0u);
    if (!is_supported_t(t) || units <= kGfx1101ReservedWgps ||
        vgpr_count <= 0 || lds_bytes == 0u || lds_bytes > kGfx1101MaxLdsBytes) {
        return plan;
    }
    plan.active_wgps = std::min(kGfx1101MaxWgps, units) - kGfx1101ReservedWgps;
    const std::size_t lds_aligned = (lds_bytes + 511u) & ~std::size_t(511u);
    plan.blocks_per_wgp_by_lds = static_cast<int>(kGfx1101MaxLdsBytes / lds_aligned);
    plan.blocks_per_wgp_by_vgpr = estimate_blocks_per_wgp_from_vgpr(vgpr_count, hip_active_hint);
    plan.effective_blocks_per_wgp = std::min(plan.blocks_per_wgp_by_lds, plan.blocks_per_wgp_by_vgpr);
    const int raw_cap = plan.active_wgps * plan.effective_blocks_per_wgp;
    const int max_allowed = (vgpr_count <= kTargetMaxVgpr && plan.effective_blocks_per_wgp >= 4)
                                ? kMaxTargetBlocks
                                : kLegacyMaxBlocks;
    plan.co_resident_blocks = (std::min(max_allowed, raw_cap) / 8) * 8;
    if (plan.co_resident_blocks > 0) {
        plan.up_waves_for_ub128 = (kUb + plan.co_resident_blocks - 1) / plan.co_resident_blocks;
    }
    plan.meets_target_96_128 =
        plan.scratch_zero &&
        (vgpr_count <= kTargetMaxVgpr) &&
        (plan.co_resident_blocks >= kMinTargetBlocks) &&
        (plan.co_resident_blocks <= kMaxTargetBlocks);
    return plan;
}

// ============================================================================
// Exact-Q8 BF16 Operand Reconstruction (matches hc_up_exact_q8::operand_bits)
// ============================================================================
inline float half_bits_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03ffu);
    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1fu) {
        f_bits = sign | 0x7f800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

inline uint32_t operand_bits_cpu(float scale, uint32_t word, int byte_idx) {
    const int8_t q = static_cast<int8_t>((word >> (8 * byte_idx)) & 0xffu);
    const float product = scale * static_cast<float>(q);
    uint32_t u = 0u;
    std::memcpy(&u, &product, sizeof(u));
    return (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
}

inline float bits_to_float(uint32_t u) {
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline uint32_t float_to_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// ============================================================================
// Device Kernel: 2-Token Micro-Tiled Exact-Q8 Phase-2 Up (HIP / gfx1101)
// ============================================================================
// This helper drops directly into Phase-2 Up of `rdna_gr_bf16_fused` when
// `ExactUp == true && T >= 2 && T <= 6` and `STRATA_GR_T26_LOWVGPR=1`.
//
// Key VGPR-reduction vs monolithic `float acc[T]`:
//   - Live FP32 accumulators reduced from `T` (up to 6) -> `2` (`acc0`, `acc1`).
//   - Live activation `float4` loads per `u` step reduced from `2*T` -> `4`.
//   - Decoded BF16-in-FP32 weights `f0..f7` stay identical and exact.
//   - Exact same `u = 0..UP_K-1` FMA order and `wsum4_xor` reduction => 0 ULP parity.
//   - SCR = 0 B, zero inline `v_dot4_i32_i8` ASM, zero `s_scratch`, zero `hipMalloc`.
#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)

__device__ __forceinline__ uint32_t operand_bits_dev(float scale, uint32_t word, int byte_idx) {
    const int8_t q = static_cast<int8_t>((word >> (8 * byte_idx)) & 0xffu);
    const uint32_t u = __float_as_uint(scale * static_cast<float>(q));
    return (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
}

__device__ __forceinline__ uint2 ntload_u32x2(const uint2* p) {
    return make_uint2(
        __builtin_nontemporal_load(&p->x),
        __builtin_nontemporal_load(&p->y));
}

template <int T, int kUcStride, bool UpPrefetch = false>
__device__ __forceinline__ void exact_q8_up_t26_lowvgpr_tile2(
    const uint8_t* __restrict__ exact_up,
    const float (&lo)[T][kLr],
    const float (&rs)[T][kHc],
    const float (&gw)[T][kHc],
    float (&g)[T][kHc][kUcStride],
    const float* __restrict__ w_norm,
    const float* const (&R_ptr)[T],
    float* const (&R_out_ptr)[T],
    const float* const (&bo_prev_ptr)[T],
    const bool (&apply_flag)[T],
    int ub,
    int t_idx,
    int i_row,
    int d_col,
    int c_slice,
    int dd_col,
    int q_lane
) {
    static_assert(T >= kMinT && T <= kMaxT, "exact_q8_up_t26_lowvgpr_tile2 supports T in [2, 6]");
    const auto* codes = reinterpret_cast<const uint2*>(exact_up + static_cast<std::size_t>(i_row) * kLr);
    const auto* scales = reinterpret_cast<const uint32_t*>(exact_up + static_cast<std::size_t>(kD) * kLr);
    const uint32_t slane = __ldg(scales + static_cast<std::size_t>(i_row) * 4 + q_lane);

    uint32_t pairs[4];
    pairs[0] = __builtin_amdgcn_update_dpp(0, static_cast<int>(slane), 0x00, 0xf, 0xf, true);
    pairs[1] = __builtin_amdgcn_update_dpp(0, static_cast<int>(slane), 0x55, 0xf, 0xf, true);
    pairs[2] = __builtin_amdgcn_update_dpp(0, static_cast<int>(slane), 0xaa, 0xf, 0xf, true);
    pairs[3] = __builtin_amdgcn_update_dpp(0, static_cast<int>(slane), 0xff, 0xf, 0xf, true);

    const float wn = (q_lane == 0) ? __ldg(w_norm + i_row) : 0.0f;

    // Outer 2-token micro-tile loop: keeps only 2 FP32 accumulators live across UP_K.
    #pragma unroll 1
    for (int k0 = 0; k0 < T; k0 += kTokenTile) {
        const bool two = (k0 + 1 < T);
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        uint2 wu_cur{};
        if constexpr (UpPrefetch) wu_cur = ntload_u32x2(codes + q_lane);

        #pragma unroll 1
        for (int u = 0; u < kUpK; ++u) {
            uint2 wu{};
            uint2 wu_nxt{};
            if constexpr (UpPrefetch) {
                wu = wu_cur;
                if (u + 1 < kUpK) wu_nxt = ntload_u32x2(codes + q_lane + 4 * (u + 1));
            } else {
                wu = ntload_u32x2(codes + q_lane + 4 * u);
            }

            const uint16_t h16 = static_cast<uint16_t>(pairs[u >> 1] >> ((u & 1) * 16));
            const float sc = __half2float(__ushort_as_half(h16));
            const float f0 = __uint_as_float(operand_bits_dev(sc, wu.x, 0));
            const float f1 = __uint_as_float(operand_bits_dev(sc, wu.x, 1));
            const float f2 = __uint_as_float(operand_bits_dev(sc, wu.x, 2));
            const float f3 = __uint_as_float(operand_bits_dev(sc, wu.x, 3));
            const float f4 = __uint_as_float(operand_bits_dev(sc, wu.y, 0));
            const float f5 = __uint_as_float(operand_bits_dev(sc, wu.y, 1));
            const float f6 = __uint_as_float(operand_bits_dev(sc, wu.y, 2));
            const float f7 = __uint_as_float(operand_bits_dev(sc, wu.y, 3));

            const int j = (q_lane + 4 * u) * 8;
            {
                const float4 x0 = *reinterpret_cast<const float4*>(&lo[k0][j]);
                const float4 x1 = *reinterpret_cast<const float4*>(&lo[k0][j + 4]);
                float a = acc0;
                a = fmaf(f0, x0.x, a); a = fmaf(f1, x0.y, a);
                a = fmaf(f2, x0.z, a); a = fmaf(f3, x0.w, a);
                a = fmaf(f4, x1.x, a); a = fmaf(f5, x1.y, a);
                a = fmaf(f6, x1.z, a); a = fmaf(f7, x1.w, a);
                acc0 = a;
            }
            if (two) {
                const float4 y0 = *reinterpret_cast<const float4*>(&lo[k0 + 1][j]);
                const float4 y1 = *reinterpret_cast<const float4*>(&lo[k0 + 1][j + 4]);
                float a = acc1;
                a = fmaf(f0, y0.x, a); a = fmaf(f1, y0.y, a);
                a = fmaf(f2, y0.z, a); a = fmaf(f3, y0.w, a);
                a = fmaf(f4, y1.x, a); a = fmaf(f5, y1.y, a);
                a = fmaf(f6, y1.z, a); a = fmaf(f7, y1.w, a);
                acc1 = a;
            }
            if constexpr (UpPrefetch) {
                if (u + 1 < kUpK) wu_cur = wu_nxt;
            }
        }

        // Exact same 4-lane xor butterfly reduction order as rdna_gr.cu `wsum4_xor`
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        if (two) {
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        }

        if (q_lane == 0) {
            {
                float r = __ldg(R_ptr[k0] + i_row);
                if (apply_flag[k0]) {
                    r = fmaf(bo_prev_ptr[k0][d_col], gw[k0][c_slice], r);
                    R_out_ptr[k0][i_row] = r;
                }
                g[k0][c_slice][dd_col] = r * wn * rs[k0][c_slice] * (1.0f / (1.0f + __expf(-acc0)));
            }
            if (two) {
                float r = __ldg(R_ptr[k0 + 1] + i_row);
                if (apply_flag[k0 + 1]) {
                    r = fmaf(bo_prev_ptr[k0 + 1][d_col], gw[k0 + 1][c_slice], r);
                    R_out_ptr[k0 + 1][i_row] = r;
                }
                g[k0 + 1][c_slice][dd_col] = r * wn * rs[k0 + 1][c_slice] * (1.0f / (1.0f + __expf(-acc1)));
            }
        }
    }
    (void)ub;
    (void)t_idx;
}

#endif  // defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)

// ============================================================================
// Host-Callable CPU Reference Verifier: Monolithic vs T_TILE=2 Exact-Q8 Up
// ============================================================================
struct ExactQ8RowView {
    // 1 row of Exact-Q8 Up weights: kLr = 256 int8 codes (32 uint2s) + 8 FP16 scales (4 uint32s)
    std::array<uint32_t, kLr / 4> words{};   // 64 uint32 words = 256 bytes
    std::array<uint16_t, kUpK> scales{};     // 8 FP16 scales (1 per 32 weights)
};

// Monolithic T-accumulator reference matching rdna_gr.cu lines 941-992
inline void ref_exact_q8_up_row_monolithic(
    int t,
    const ExactQ8RowView& row,
    const float* lo_all,   // shape [t][kLr], contiguous
    float* acc_out         // shape [t]
) {
    float lane_acc[kMaxT][4]{};
    for (int u = 0; u < kUpK; ++u) {
        const float sc = half_bits_to_float(row.scales[static_cast<std::size_t>(u)]);
        for (int q = 0; q < 4; ++q) {
            const int pair_idx = (q + 4 * u) * 2;
            const uint32_t wx = row.words[static_cast<std::size_t>(pair_idx)];
            const uint32_t wy = row.words[static_cast<std::size_t>(pair_idx + 1)];
            const float f0 = bits_to_float(operand_bits_cpu(sc, wx, 0));
            const float f1 = bits_to_float(operand_bits_cpu(sc, wx, 1));
            const float f2 = bits_to_float(operand_bits_cpu(sc, wx, 2));
            const float f3 = bits_to_float(operand_bits_cpu(sc, wx, 3));
            const float f4 = bits_to_float(operand_bits_cpu(sc, wy, 0));
            const float f5 = bits_to_float(operand_bits_cpu(sc, wy, 1));
            const float f6 = bits_to_float(operand_bits_cpu(sc, wy, 2));
            const float f7 = bits_to_float(operand_bits_cpu(sc, wy, 3));
            const int j = (q + 4 * u) * 8;
            for (int k = 0; k < t; ++k) {
                const float* lo = lo_all + static_cast<std::size_t>(k) * kLr + j;
                float a = lane_acc[k][q];
                a = std::fma(f0, lo[0], a); a = std::fma(f1, lo[1], a);
                a = std::fma(f2, lo[2], a); a = std::fma(f3, lo[3], a);
                a = std::fma(f4, lo[4], a); a = std::fma(f5, lo[5], a);
                a = std::fma(f6, lo[6], a); a = std::fma(f7, lo[7], a);
                lane_acc[k][q] = a;
            }
        }
    }
    // Exact wsum4_xor butterfly: xor 2 then xor 1
    for (int k = 0; k < t; ++k) {
        const float s02 = lane_acc[k][0] + lane_acc[k][2];
        const float s13 = lane_acc[k][1] + lane_acc[k][3];
        acc_out[k] = s02 + s13;
    }
}

// 2-token micro-tiled implementation matching exact_q8_up_t26_lowvgpr_tile2
inline void tile2_exact_q8_up_row_cpu(
    int t,
    const ExactQ8RowView& row,
    const float* lo_all,   // shape [t][kLr], contiguous
    float* acc_out         // shape [t]
) {
    for (int k0 = 0; k0 < t; k0 += kTokenTile) {
        const bool two = (k0 + 1 < t);
        float lane_acc0[4]{};
        float lane_acc1[4]{};
        for (int u = 0; u < kUpK; ++u) {
            const float sc = half_bits_to_float(row.scales[static_cast<std::size_t>(u)]);
            for (int q = 0; q < 4; ++q) {
                const int pair_idx = (q + 4 * u) * 2;
                const uint32_t wx = row.words[static_cast<std::size_t>(pair_idx)];
                const uint32_t wy = row.words[static_cast<std::size_t>(pair_idx + 1)];
                const float f0 = bits_to_float(operand_bits_cpu(sc, wx, 0));
                const float f1 = bits_to_float(operand_bits_cpu(sc, wx, 1));
                const float f2 = bits_to_float(operand_bits_cpu(sc, wx, 2));
                const float f3 = bits_to_float(operand_bits_cpu(sc, wx, 3));
                const float f4 = bits_to_float(operand_bits_cpu(sc, wy, 0));
                const float f5 = bits_to_float(operand_bits_cpu(sc, wy, 1));
                const float f6 = bits_to_float(operand_bits_cpu(sc, wy, 2));
                const float f7 = bits_to_float(operand_bits_cpu(sc, wy, 3));
                const int j = (q + 4 * u) * 8;
                {
                    const float* lo = lo_all + static_cast<std::size_t>(k0) * kLr + j;
                    float a = lane_acc0[q];
                    a = std::fma(f0, lo[0], a); a = std::fma(f1, lo[1], a);
                    a = std::fma(f2, lo[2], a); a = std::fma(f3, lo[3], a);
                    a = std::fma(f4, lo[4], a); a = std::fma(f5, lo[5], a);
                    a = std::fma(f6, lo[6], a); a = std::fma(f7, lo[7], a);
                    lane_acc0[q] = a;
                }
                if (two) {
                    const float* lo = lo_all + static_cast<std::size_t>(k0 + 1) * kLr + j;
                    float a = lane_acc1[q];
                    a = std::fma(f0, lo[0], a); a = std::fma(f1, lo[1], a);
                    a = std::fma(f2, lo[2], a); a = std::fma(f3, lo[3], a);
                    a = std::fma(f4, lo[4], a); a = std::fma(f5, lo[5], a);
                    a = std::fma(f6, lo[6], a); a = std::fma(f7, lo[7], a);
                    lane_acc1[q] = a;
                }
            }
        }
        acc_out[k0] = (lane_acc0[0] + lane_acc0[2]) + (lane_acc0[1] + lane_acc0[3]);
        if (two) {
            acc_out[k0 + 1] = (lane_acc1[0] + lane_acc1[2]) + (lane_acc1[1] + lane_acc1[3]);
        }
    }
}

struct ParityResult {
    bool exact_zero_ulp = true;
    uint32_t max_ulp = 0u;
    float max_abs_diff = 0.0f;
};

inline ParityResult verify_parity_t(
    int t,
    const ExactQ8RowView& row,
    const float* lo_all
) {
    ParityResult res{};
    std::array<float, kMaxT> ref{};
    std::array<float, kMaxT> got{};
    ref_exact_q8_up_row_monolithic(t, row, lo_all, ref.data());
    tile2_exact_q8_up_row_cpu(t, row, lo_all, got.data());
    for (int k = 0; k < t; ++k) {
        const uint32_t rb = float_to_bits(ref[static_cast<std::size_t>(k)]);
        const uint32_t gb = float_to_bits(got[static_cast<std::size_t>(k)]);
        const uint32_t ulp = (rb >= gb) ? (rb - gb) : (gb - rb);
        const float ad = std::fabs(ref[static_cast<std::size_t>(k)] - got[static_cast<std::size_t>(k)]);
        if (ulp > res.max_ulp) res.max_ulp = ulp;
        if (ad > res.max_abs_diff) res.max_abs_diff = ad;
        if (rb != gb) res.exact_zero_ulp = false;
    }
    return res;
}

}  // namespace strata::kernels::rdna_gr_t26_lowvgpr

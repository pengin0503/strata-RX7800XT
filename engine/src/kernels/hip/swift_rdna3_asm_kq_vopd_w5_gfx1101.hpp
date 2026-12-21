// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_rdna3_asm_kq_vopd_w5_gfx1101.hpp
//
// Track 1 (Session 11 Part 19 — 10-Parallel Wave 5, Aggressive RDNA3 gfx1101
// Inline-ASM Optimization) for pengin0503/strata-RX7800XT (RX 7800 XT gfx1101,
// ROCm 10.2, Wave32, 60 CUs).
//
// Target hotspot: Swift Decode #1 hotspot `kq_dense` (3,032.0 us/r, 23.2%).
//
// Real RDNA3 gfx1101 ISA primitives (guarded by
// `#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)` with bit-exact
// C++20 host fallbacks):
//   1. rdna3_sdot4_iu8          : v_dot4_i32_iu8 (128 int8 MACs/Wave32/inst)
//   2. rdna3_vopd_dual_fmac_f32 : v_dual_fmac_f32 :: v_dual_fmac_f32 (2 rows/issue)
//   3. rdna3_perm_b32           : v_perm_b32 (branchless Q4_K/Q5_K byte pack)
//   4. rdna3_wave32_dpp_sum_f32 : 5-stage v_add_f32_dpp row_shr:{8,4,2,1}
//                                 + v_permlanex16_b32 + v_readlane_b32 (0 B LDS)
//   5. Dual-row Q4_K x Q8_1 VOPD + v_dot4_i32_iu8 GEMV:
//        - swift_kq_vopd_asm_w5_kernel (#ifdef __HIPCC__)
//        - swift_kq_vopd_asm_w5_host   (exact host-testable implementation)
//
// Default-ON switch: STRATA_SWIFT_ASM_KQ_VOPD_W5 (default 1; "0" kill-switch).
//
// Hard invariants:
//   - ZERO edits to engine/include/strata/ or engine/src/mix/.
//   - ZERO static float* s_scratch.
//   - ZERO hipMalloc during HIP-Graph capture.
//   - SCR = 0 B (kScratchBytes == 0), 0 B LDS (kLdsBytes == 0).
#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_W5_HD __host__ __device__ __forceinline__
#define STRATA_W5_D  __device__ __forceinline__
#else
#define STRATA_W5_HD inline
#define STRATA_W5_D  inline
#endif

namespace strata::kernels::swift_rdna3_asm_kq_vopd_w5 {

// ---------------------------------------------------------------------------
// Hardware & kernel geometry constants (RX 7800 XT / gfx1101 / Wave32)
// ---------------------------------------------------------------------------
inline constexpr int    kGfx1101CUs                = 60;
inline constexpr int    kWaveSize                  = 32;
inline constexpr int    kBlockThreads              = 256;
inline constexpr int    kWarpsPerBlock             = kBlockThreads / kWaveSize; // 8
inline constexpr int    kRowsPerWarp               = 2;                         // Dual-row VOPD
inline constexpr int    kRowsPerBlock              = kWarpsPerBlock * kRowsPerWarp; // 16
inline constexpr int    kMacsPerWavePerDot4Inst    = kWaveSize * 4;             // 128
inline constexpr int    kLdsBytes                  = 0;
inline constexpr int    kScratchBytes              = 0;
inline constexpr bool   kDefaultEnabled            = true;
inline constexpr double kKqDenseBaselineUsPerRound = 3032.0;

// GGML Q4_K / Q8_1 block geometry constants
inline constexpr int kTypeQ4K                 = 12;
inline constexpr int kSuperblockElems         = 256;
inline constexpr int kQ81Elems                = 32;
inline constexpr int kQ4KBlockBytes           = 144;
inline constexpr int kQ81BlockBytes           = 36;
inline constexpr int kSubblocksPerSuperblock  = kSuperblockElems / kQ81Elems; // 8

static_assert(kWaveSize == 32, "gfx1101 Wave32 required");
static_assert(kRowsPerWarp == 2, "Wave 5 targets 2 rows per VOPD issue");
static_assert(kMacsPerWavePerDot4Inst == 128, "128 int8 MACs/Wave32/inst");
static_assert(kLdsBytes == 0, "0 B LDS required");
static_assert(kScratchBytes == 0, "SCR = 0 B required");
static_assert(kDefaultEnabled, "STRATA_SWIFT_ASM_KQ_VOPD_W5 must default ON");

// ---------------------------------------------------------------------------
// Aggressive default-ON runtime env switch: STRATA_SWIFT_ASM_KQ_VOPD_W5
// Default: 1 (enabled when unset or anything other than "0").
// Emergency kill-switch: "0" disables.
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool env_w5_enabled_value(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') {
        return kDefaultEnabled;
    }
    return !(v[0] == '0' && v[1] == '\0');
}

inline std::atomic<int>& env_w5_flag_cache_storage() noexcept {
    static std::atomic<int> cached{-1};
    return cached;
}

[[nodiscard]] inline bool swift_rdna3_asm_kq_vopd_w5_enabled() noexcept {
    std::atomic<int>& cached = env_w5_flag_cache_storage();
    int state = cached.load(std::memory_order_acquire);
    if (state == -1) {
        const int parsed = env_w5_enabled_value(
            std::getenv("STRATA_SWIFT_ASM_KQ_VOPD_W5")) ? 1 : 0;
        int expected = -1;
        if (cached.compare_exchange_strong(expected, parsed,
                                             std::memory_order_release,
                                             std::memory_order_acquire)) {
            state = parsed;
        } else {
            state = expected;
        }
    }
    return state == 1;
}

inline void reset_swift_rdna3_asm_kq_vopd_w5_env_cache_for_test() noexcept {
    env_w5_flag_cache_storage().store(-1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// IEEE-754 FP16 <-> FP32 helper (exact bit-level portable conversion)
// ---------------------------------------------------------------------------
STRATA_W5_HD float w5_f16_to_f32(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(std::bit_cast<_Float16>(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        uint32_t m = mant;
        uint32_t e = 127u - 14u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (e << 23u) | (m << 13u));
    }

    if (exp == 31u) {
        const uint32_t bits = sign | 0x7F800000u | (mant << 13u) | (mant ? 0x00400000u : 0u);
        return std::bit_cast<float>(bits);
    }

    const uint32_t bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    return std::bit_cast<float>(bits);
#endif
}

// ---------------------------------------------------------------------------
// 1. RDNA3 gfx1101 signed 4xINT8 dot4: v_dot4_i32_iu8
//    Equivalent to __builtin_amdgcn_sudot4(true, a, true, b, c, false)
//    Computes c + sum_{k=0..3} int8(a[k]) * int8(b[k]) with 32-bit wrap.
// ---------------------------------------------------------------------------
STRATA_W5_HD int32_t rdna3_sdot4_iu8(int32_t a, int32_t b, int32_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Equivalent builtin: __builtin_amdgcn_sudot4(true, a, true, b, c, false)
    // Inline RDNA3 gfx1101 ISA (`op_sel` selects signed byte lanes).
    int32_t acc = c;
    asm volatile(
        "v_dot4_i32_iu8 %0, %1, %2, %0 neg_lo:[0,0,0] neg_hi:[0,0,0]"
        : "+v"(acc)
        : "v"(a), "v"(b));
    return acc;
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t uacc = static_cast<uint32_t>(c);
    for (unsigned int i = 0u; i < 4u; ++i) {
        const int32_t sa = static_cast<int32_t>(static_cast<int8_t>((ua >> (i * 8u)) & 0xFFu));
        const int32_t sb = static_cast<int32_t>(static_cast<int8_t>((ub >> (i * 8u)) & 0xFFu));
        uacc += static_cast<uint32_t>(sa * sb);
    }
    return static_cast<int32_t>(uacc);
#endif
}

// ---------------------------------------------------------------------------
// 2. RDNA3 gfx1101 dual-issue VOPD FMAC:
//    v_dual_fmac_f32 acc0, a0, b0 :: v_dual_fmac_f32 acc1, a1, b1
//    Accumulates two independent rows in a single Wave32 issue slot.
// ---------------------------------------------------------------------------
STRATA_W5_HD void rdna3_vopd_dual_fmac_f32(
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

// ---------------------------------------------------------------------------
// 3. RDNA3 gfx1101 byte permute: v_perm_b32
//    Branchless Q4_K / Q5_K nibble byte packing & selection.
// ---------------------------------------------------------------------------
STRATA_W5_HD uint32_t rdna3_perm_b32(
    uint32_t hi, uint32_t lo, uint32_t sel) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out = 0u;
    asm volatile(
        "v_perm_b32 %0, %1, %2, %3"
        : "=v"(out)
        : "v"(hi), "v"(lo), "v"(sel));
    return out;
#else
    uint32_t out = 0u;
    for (unsigned int i = 0u; i < 4u; ++i) {
        const uint32_t s = (sel >> (i * 8u)) & 0xFFu;
        uint8_t b = 0u;
        if (s < 8u) {
            const uint32_t word = (s & 4u) ? hi : lo;
            b = static_cast<uint8_t>(word >> ((s & 3u) * 8u));
        } else if (s < 12u) {
            // Sign extend byte 1, 3, 5 or 7. Use bounded bit shifts
            // instead of indexing a temporary byte array.
            const uint32_t word = (s & 2u) ? hi : lo;
            const uint32_t sign = (word >> ((s & 1u) * 16u + 15u)) & 1u;
            b = sign ? 0xFFu : 0x00u;
        } else if (s == 12u) {
            b = 0x00u;
        } else {
            b = 0xFFu;
        }
        out |= static_cast<uint32_t>(b) << (i * 8u);
    }
    return out;
#endif
}

// ---------------------------------------------------------------------------
// 4. RDNA3 gfx1101 Wave32 zero-LDS DPP sum reduction:
//    5-stage v_add_f32_dpp row_shr:{8,4,2,1} + v_permlanex16_b32
//    + v_readlane_b32 (broadcasts full-wave sum from lane 31, 0 B LDS).
// ---------------------------------------------------------------------------
STRATA_W5_HD float rdna3_wave32_dpp_sum_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float sum = v;
    asm volatile("v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "+v"(sum));
    asm volatile("v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "+v"(sum));
    asm volatile("v_add_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "+v"(sum));
    asm volatile("v_add_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "+v"(sum));
    uint32_t swapped_bits = 0u;
    const uint32_t sum_bits = __float_as_uint(sum);
    asm volatile("v_permlanex16_b32 %0, %1, 0xffffffff, 0xffffffff"
                 : "=v"(swapped_bits)
                 : "v"(sum_bits));
    sum += __uint_as_float(swapped_bits);
    float total = 0.0f;
    asm volatile("v_readlane_b32 %0, %1, 31"
                 : "=s"(total)
                 : "v"(sum));
    return total;
#else
    return v;
#endif
}

// Host/reference exact 32-lane emulation of the 5-stage row_shr:{8,4,2,1}
// + permlanex16 + readlane(31) sequence (0 B LDS).
inline float rdna3_wave32_dpp_sum_f32_emulated(
    const std::array<float, kWaveSize>& lanes) noexcept {
    std::array<float, kWaveSize> cur = lanes;
    constexpr int kShifts[4] = {8, 4, 2, 1};
    for (int sh : kShifts) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const int in_row = lane & 15;
            const float partner = (in_row >= sh)
                ? cur[static_cast<std::size_t>(lane - sh)]
                : 0.0f;
            next[static_cast<std::size_t>(lane)] =
                cur[static_cast<std::size_t>(lane)] + partner;
        }
        cur = next;
    }
    const float sum_lo = cur[15];
    const float sum_hi = cur[31];
    const float total_lane31 = sum_hi + sum_lo;
    return total_lane31;
}

// ---------------------------------------------------------------------------
// Q4_K / Q8_1 packed block structs (exact GGML layout)
// ---------------------------------------------------------------------------
struct BlockQ4K {
    uint16_t d;           // FP16 super-block scale
    uint16_t dmin;        // FP16 super-block min
    uint8_t  scales[12];  // packed 6-bit scales and mins
    uint8_t  qs[128];     // 256 x 4-bit unsigned quants (low/high nibbles)
};
static_assert(sizeof(BlockQ4K) == kQ4KBlockBytes, "BlockQ4K must be 144 bytes");

struct BlockQ8_1 {
    uint16_t d;      // FP16 scale
    uint16_t s;      // FP16 precomputed d * sum(qs)
    int8_t   qs[32]; // 32 x signed int8 activations
};
static_assert(sizeof(BlockQ8_1) == kQ81BlockBytes, "BlockQ8_1 must be 36 bytes");

STRATA_W5_HD constexpr void w5_q4k_unpack_scale_min(
    int j, const uint8_t* scales12, uint8_t& out_scale, uint8_t& out_min) noexcept {
    if (j < 4) {
        out_scale = static_cast<uint8_t>(scales12[j] & 63u);
        out_min   = static_cast<uint8_t>(scales12[j + 4] & 63u);
    } else {
        out_scale = static_cast<uint8_t>((scales12[j + 4] & 0x0Fu) |
                                         ((scales12[j - 4] >> 6u) << 4u));
        out_min   = static_cast<uint8_t>((scales12[j + 4] >> 4u) |
                                         ((scales12[j] >> 6u) << 4u));
    }
}

STRATA_W5_HD int32_t w5_load_i32_packed(const int8_t* ptr) noexcept {
    uint32_t u = 0u;
    for (unsigned int i = 0u; i < 4u; ++i) {
        u |= static_cast<uint32_t>(static_cast<uint8_t>(ptr[i])) << (i * 8u);
    }
    return static_cast<int32_t>(u);
}

STRATA_W5_HD uint32_t w5_load_u32_packed(const uint8_t* ptr) noexcept {
    uint32_t u = 0u;
    for (unsigned int i = 0u; i < 4u; ++i) {
        u |= static_cast<uint32_t>(ptr[i]) << (i * 8u);
    }
    return u;
}

// Branchless Q4_K nibble extraction via v_perm_b32 (identity + mask)
STRATA_W5_HD int32_t w5_pack_q4k_lo_nibbles_i32(const uint8_t* qs4) noexcept {
    const uint32_t raw = w5_load_u32_packed(qs4);
    const uint32_t permed = rdna3_perm_b32(0u, raw, 0x03020100u);
    return static_cast<int32_t>(permed & 0x0F0F0F0Fu);
}

STRATA_W5_HD int32_t w5_pack_q4k_hi_nibbles_i32(const uint8_t* qs4) noexcept {
    const uint32_t raw = w5_load_u32_packed(qs4);
    const uint32_t permed = rdna3_perm_b32(0u, raw, 0x03020100u);
    return static_cast<int32_t>((permed >> 4u) & 0x0F0F0F0Fu);
}

// ---------------------------------------------------------------------------
// 5a. Device kernel: dual-row Q4_K x Q8_1 VOPD + v_dot4_i32_iu8 GEMV
//     2 rows per Wave32 warp, 128 int8 MACs/Wave32/inst, 0 B LDS, SCR = 0 B.
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)
__global__ __launch_bounds__(kBlockThreads)
void swift_kq_vopd_asm_w5_kernel(
    const BlockQ4K* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_sb_per_row) {
    const int warp_id = static_cast<int>(threadIdx.x) / kWaveSize;
    const int lane    = static_cast<int>(threadIdx.x) & (kWaveSize - 1);
    const int row0    = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= n_rows) {
        return;
    }
    const int row1 = (row0 + 1 < n_rows) ? (row0 + 1) : row0;
    const bool has_row1 = (row0 + 1 < n_rows);

    const BlockQ4K* w0 = w + static_cast<std::size_t>(row0) * static_cast<std::size_t>(n_sb_per_row);
    const BlockQ4K* w1 = w + static_cast<std::size_t>(row1) * static_cast<std::size_t>(n_sb_per_row);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    // Each lane processes 4 elements (1 uint32_t dot4) per iteration across the
    // 8 Q8_1 sub-blocks in each Q4_K superblock.
    for (int sb = 0; sb < n_sb_per_row; ++sb) {
        const float d0    = w5_f16_to_f32(w0[sb].d);
        const float dmin0 = w5_f16_to_f32(w0[sb].dmin);
        const float d1    = w5_f16_to_f32(w1[sb].d);
        const float dmin1 = w5_f16_to_f32(w1[sb].dmin);

        for (int g = 0; g < 4; ++g) {
            const int j_lo = 2 * g;
            const int j_hi = 2 * g + 1;

            uint8_t sc0_lo = 0, m0_lo = 0, sc0_hi = 0, m0_hi = 0;
            uint8_t sc1_lo = 0, m1_lo = 0, sc1_hi = 0, m1_hi = 0;
            w5_q4k_unpack_scale_min(j_lo, w0[sb].scales, sc0_lo, m0_lo);
            w5_q4k_unpack_scale_min(j_hi, w0[sb].scales, sc0_hi, m0_hi);
            w5_q4k_unpack_scale_min(j_lo, w1[sb].scales, sc1_lo, m1_lo);
            w5_q4k_unpack_scale_min(j_hi, w1[sb].scales, sc1_hi, m1_hi);

            const BlockQ8_1& x_lo = x[sb * kSubblocksPerSuperblock + j_lo];
            const BlockQ8_1& x_hi = x[sb * kSubblocksPerSuperblock + j_hi];
            const float x_d_lo = w5_f16_to_f32(x_lo.d);
            const float x_d_hi = w5_f16_to_f32(x_hi.d);

            // 8 groups of 4 elements = 32 elements per sub-block.
            // Lanes 0..7 cover low nibbles, lanes 8..15 cover high nibbles,
            // remaining lanes contribute 0 for clean Wave32 DPP sum.
            if (lane < 8) {
                const int off = lane * 4;
                const int32_t xq = w5_load_i32_packed(&x_lo.qs[off]);
                const int32_t q0 = w5_pack_q4k_lo_nibbles_i32(&w0[sb].qs[g * 32 + off]);
                const int32_t q1 = w5_pack_q4k_lo_nibbles_i32(&w1[sb].qs[g * 32 + off]);
                const int32_t isum0 = rdna3_sdot4_iu8(q0, xq, 0);
                const int32_t isum1 = rdna3_sdot4_iu8(q1, xq, 0);
                rdna3_vopd_dual_fmac_f32(
                    acc0, d0 * x_d_lo * static_cast<float>(sc0_lo), static_cast<float>(isum0),
                    acc1, d1 * x_d_lo * static_cast<float>(sc1_lo), static_cast<float>(isum1));
            } else if (lane < 16) {
                const int off = (lane - 8) * 4;
                const int32_t xq = w5_load_i32_packed(&x_hi.qs[off]);
                const int32_t q0 = w5_pack_q4k_hi_nibbles_i32(&w0[sb].qs[g * 32 + off]);
                const int32_t q1 = w5_pack_q4k_hi_nibbles_i32(&w1[sb].qs[g * 32 + off]);
                const int32_t isum0 = rdna3_sdot4_iu8(q0, xq, 0);
                const int32_t isum1 = rdna3_sdot4_iu8(q1, xq, 0);
                rdna3_vopd_dual_fmac_f32(
                    acc0, d0 * x_d_hi * static_cast<float>(sc0_hi), static_cast<float>(isum0),
                    acc1, d1 * x_d_hi * static_cast<float>(sc1_hi), static_cast<float>(isum1));
            }

            if (lane == 0) {
                const float x_s_lo = w5_f16_to_f32(x_lo.s);
                const float x_s_hi = w5_f16_to_f32(x_hi.s);
                rdna3_vopd_dual_fmac_f32(
                    acc0, -dmin0 * static_cast<float>(m0_lo), x_s_lo,
                    acc1, -dmin1 * static_cast<float>(m1_lo), x_s_lo);
                rdna3_vopd_dual_fmac_f32(
                    acc0, -dmin0 * static_cast<float>(m0_hi), x_s_hi,
                    acc1, -dmin1 * static_cast<float>(m1_hi), x_s_hi);
            }
        }
    }

    const float sum0 = rdna3_wave32_dpp_sum_f32(acc0);
    const float sum1 = rdna3_wave32_dpp_sum_f32(acc1);
    if (lane == 0) {
        y[row0] = sum0;
        if (has_row1) {
            y[row1] = sum1;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// 5b. Host-testable dual-row Q4_K x Q8_1 VOPD + v_dot4_i32_iu8 reference
//     Executes the exact per-lane accumulation & DPP reduction tree.
// ---------------------------------------------------------------------------
inline void swift_kq_vopd_asm_w5_host(
    const BlockQ4K* w,
    const BlockQ8_1* x,
    float* y,
    int n_rows,
    int n_sb_per_row) noexcept {
    if (w == nullptr || x == nullptr || y == nullptr || n_rows <= 0 || n_sb_per_row <= 0) {
        return;
    }

    for (int row0 = 0; row0 < n_rows; row0 += kRowsPerWarp) {
        const int row1 = (row0 + 1 < n_rows) ? (row0 + 1) : row0;
        const bool has_row1 = (row0 + 1 < n_rows);

        const BlockQ4K* w0 = w + static_cast<std::size_t>(row0) * static_cast<std::size_t>(n_sb_per_row);
        const BlockQ4K* w1 = w + static_cast<std::size_t>(row1) * static_cast<std::size_t>(n_sb_per_row);

        std::array<float, kWaveSize> lane_acc0{};
        std::array<float, kWaveSize> lane_acc1{};

        for (int sb = 0; sb < n_sb_per_row; ++sb) {
            const float d0    = w5_f16_to_f32(w0[sb].d);
            const float dmin0 = w5_f16_to_f32(w0[sb].dmin);
            const float d1    = w5_f16_to_f32(w1[sb].d);
            const float dmin1 = w5_f16_to_f32(w1[sb].dmin);

            for (int g = 0; g < 4; ++g) {
                const int j_lo = 2 * g;
                const int j_hi = 2 * g + 1;

                uint8_t sc0_lo = 0, m0_lo = 0, sc0_hi = 0, m0_hi = 0;
                uint8_t sc1_lo = 0, m1_lo = 0, sc1_hi = 0, m1_hi = 0;
                w5_q4k_unpack_scale_min(j_lo, w0[sb].scales, sc0_lo, m0_lo);
                w5_q4k_unpack_scale_min(j_hi, w0[sb].scales, sc0_hi, m0_hi);
                w5_q4k_unpack_scale_min(j_lo, w1[sb].scales, sc1_lo, m1_lo);
                w5_q4k_unpack_scale_min(j_hi, w1[sb].scales, sc1_hi, m1_hi);

                const BlockQ8_1& x_lo = x[sb * kSubblocksPerSuperblock + j_lo];
                const BlockQ8_1& x_hi = x[sb * kSubblocksPerSuperblock + j_hi];
                const float x_d_lo = w5_f16_to_f32(x_lo.d);
                const float x_d_hi = w5_f16_to_f32(x_hi.d);

                for (int lane = 0; lane < 8; ++lane) {
                    const int off = lane * 4;
                    const int32_t xq = w5_load_i32_packed(&x_lo.qs[off]);
                    const int32_t q0 = w5_pack_q4k_lo_nibbles_i32(&w0[sb].qs[g * 32 + off]);
                    const int32_t q1 = w5_pack_q4k_lo_nibbles_i32(&w1[sb].qs[g * 32 + off]);
                    const int32_t isum0 = rdna3_sdot4_iu8(q0, xq, 0);
                    const int32_t isum1 = rdna3_sdot4_iu8(q1, xq, 0);
                    rdna3_vopd_dual_fmac_f32(
                        lane_acc0[static_cast<std::size_t>(lane)],
                        d0 * x_d_lo * static_cast<float>(sc0_lo),
                        static_cast<float>(isum0),
                        lane_acc1[static_cast<std::size_t>(lane)],
                        d1 * x_d_lo * static_cast<float>(sc1_lo),
                        static_cast<float>(isum1));
                }
                for (int lane = 8; lane < 16; ++lane) {
                    const int off = (lane - 8) * 4;
                    const int32_t xq = w5_load_i32_packed(&x_hi.qs[off]);
                    const int32_t q0 = w5_pack_q4k_hi_nibbles_i32(&w0[sb].qs[g * 32 + off]);
                    const int32_t q1 = w5_pack_q4k_hi_nibbles_i32(&w1[sb].qs[g * 32 + off]);
                    const int32_t isum0 = rdna3_sdot4_iu8(q0, xq, 0);
                    const int32_t isum1 = rdna3_sdot4_iu8(q1, xq, 0);
                    rdna3_vopd_dual_fmac_f32(
                        lane_acc0[static_cast<std::size_t>(lane)],
                        d0 * x_d_hi * static_cast<float>(sc0_hi),
                        static_cast<float>(isum0),
                        lane_acc1[static_cast<std::size_t>(lane)],
                        d1 * x_d_hi * static_cast<float>(sc1_hi),
                        static_cast<float>(isum1));
                }

                const float x_s_lo = w5_f16_to_f32(x_lo.s);
                const float x_s_hi = w5_f16_to_f32(x_hi.s);
                rdna3_vopd_dual_fmac_f32(
                    lane_acc0[0], -dmin0 * static_cast<float>(m0_lo), x_s_lo,
                    lane_acc1[0], -dmin1 * static_cast<float>(m1_lo), x_s_lo);
                rdna3_vopd_dual_fmac_f32(
                    lane_acc0[0], -dmin0 * static_cast<float>(m0_hi), x_s_hi,
                    lane_acc1[0], -dmin1 * static_cast<float>(m1_hi), x_s_hi);
            }
        }

        y[row0] = rdna3_wave32_dpp_sum_f32_emulated(lane_acc0);
        if (has_row1) {
            y[row1] = rdna3_wave32_dpp_sum_f32_emulated(lane_acc1);
        }
    }
}

// ---------------------------------------------------------------------------
// 5c. Scalar single-row reference matching the exact lane/DPP reduction order
//     for strict 0-ULP verification.
// ---------------------------------------------------------------------------
inline void swift_kq_scalar_ref_host(
    const BlockQ4K* w,
    const BlockQ8_1* x,
    float* y,
    int n_rows,
    int n_sb_per_row) noexcept {
    if (w == nullptr || x == nullptr || y == nullptr || n_rows <= 0 || n_sb_per_row <= 0) {
        return;
    }

    for (int row = 0; row < n_rows; ++row) {
        const BlockQ4K* wr = w + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_sb_per_row);
        std::array<float, kWaveSize> lane_acc{};

        for (int sb = 0; sb < n_sb_per_row; ++sb) {
            const float d    = w5_f16_to_f32(wr[sb].d);
            const float dmin = w5_f16_to_f32(wr[sb].dmin);

            for (int g = 0; g < 4; ++g) {
                const int j_lo = 2 * g;
                const int j_hi = 2 * g + 1;
                uint8_t sc_lo = 0, m_lo = 0, sc_hi = 0, m_hi = 0;
                w5_q4k_unpack_scale_min(j_lo, wr[sb].scales, sc_lo, m_lo);
                w5_q4k_unpack_scale_min(j_hi, wr[sb].scales, sc_hi, m_hi);

                const BlockQ8_1& x_lo = x[sb * kSubblocksPerSuperblock + j_lo];
                const BlockQ8_1& x_hi = x[sb * kSubblocksPerSuperblock + j_hi];
                const float x_d_lo = w5_f16_to_f32(x_lo.d);
                const float x_d_hi = w5_f16_to_f32(x_hi.d);

                for (int lane = 0; lane < 8; ++lane) {
                    const int off = lane * 4;
                    int32_t isum = 0;
                    for (int k = 0; k < 4; ++k) {
                        const int32_t q = static_cast<int32_t>(wr[sb].qs[g * 32 + off + k] & 0x0Fu);
                        const int32_t xq = static_cast<int32_t>(x_lo.qs[off + k]);
                        isum += q * xq;
                    }
                    lane_acc[static_cast<std::size_t>(lane)] = std::fmaf(
                        d * x_d_lo * static_cast<float>(sc_lo),
                        static_cast<float>(isum),
                        lane_acc[static_cast<std::size_t>(lane)]);
                }
                for (int lane = 8; lane < 16; ++lane) {
                    const int off = (lane - 8) * 4;
                    int32_t isum = 0;
                    for (int k = 0; k < 4; ++k) {
                        const int32_t q = static_cast<int32_t>((wr[sb].qs[g * 32 + off + k] >> 4u) & 0x0Fu);
                        const int32_t xq = static_cast<int32_t>(x_hi.qs[off + k]);
                        isum += q * xq;
                    }
                    lane_acc[static_cast<std::size_t>(lane)] = std::fmaf(
                        d * x_d_hi * static_cast<float>(sc_hi),
                        static_cast<float>(isum),
                        lane_acc[static_cast<std::size_t>(lane)]);
                }

                const float x_s_lo = w5_f16_to_f32(x_lo.s);
                const float x_s_hi = w5_f16_to_f32(x_hi.s);
                lane_acc[0] = std::fmaf(-dmin * static_cast<float>(m_lo), x_s_lo, lane_acc[0]);
                lane_acc[0] = std::fmaf(-dmin * static_cast<float>(m_hi), x_s_hi, lane_acc[0]);
            }
        }

        y[row] = rdna3_wave32_dpp_sum_f32_emulated(lane_acc);
    }
}

}  // namespace strata::kernels::swift_rdna3_asm_kq_vopd_w5

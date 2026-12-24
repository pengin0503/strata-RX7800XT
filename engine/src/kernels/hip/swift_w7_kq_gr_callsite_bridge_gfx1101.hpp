// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w7_kq_gr_callsite_bridge_gfx1101.hpp
//
// Track 1 (Wave 7 / Session 11 Part 21):
// Live Callsite Bridge & 4-Row v_perm_b32 Interleaved RDNA3 (gfx1101) ASM
// Microkernel for Swift Decode hotspots:
//   - `kq_dense` (3,032.0 us/r): Q4_K (type 12) and Q6_K (type 14)
//   - `gr_hc`    (2,182.5 us/r): 4-row BF16 down-projection + Wave 5 HC mix
//
// Connects `engine/src/kernels/cuda/rdna_mmvq.cu` and `rdna_gr.cu` to:
//   - `swift_rdna3_asm_kq_vopd_w5_gfx1101.hpp`
//   - `swift_rdna3_asm_gr_hc_vopd_w5_gfx1101.hpp`
//
// Default-ON runtime switch: STRATA_SWIFT_W7_KQ_GR_WIRE
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - Emergency kill-switch: "0" -> disabled.
//
// Hard invariants:
//   - All device inline ASM guarded by
//     `#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)`
//     with exact C++20 host fallbacks.
//   - Uses `v_dot4_i32_iu8` (128 int8 MACs/Wave32/inst).
//   - SCR = 0 B (`kScratchBytes == 0`), 0 B LDS (`kLdsBytes == 0`).
//   - Zero dynamic device allocations and zero global mutable scratch buffers.
#pragma once

#include "swift_rdna3_asm_gr_hc_vopd_w5_gfx1101.hpp"
#include "swift_rdna3_asm_kq_vopd_w5_gfx1101.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W7_HD __host__ __device__ __forceinline__
#define STRATA_W7_D  __device__ __forceinline__
#else
#define STRATA_W7_HD inline
#define STRATA_W7_D  inline
#endif

namespace strata::kernels::swift_w7_kq_gr_bridge {

// ---------------------------------------------------------------------------
// Hardware & microkernel geometry constants (RX 7800 XT / gfx1101 / Wave32)
// ---------------------------------------------------------------------------
inline constexpr int    kGfx1101CUs             = 60;
inline constexpr int    kWaveSize               = 32;
inline constexpr int    kInterleaveRows         = 4;
inline constexpr int    kLanesPerRow            = kWaveSize / kInterleaveRows; // 8
inline constexpr int    kBlockThreads           = 256;
inline constexpr int    kWarpsPerBlock          = kBlockThreads / kWaveSize;   // 8
inline constexpr int    kRowsPerBlock           = kWarpsPerBlock * kInterleaveRows; // 32
inline constexpr int    kLdsBytes               = 0;
inline constexpr int    kScratchBytes           = 0;
inline constexpr bool   kDefaultEnabled         = true;
inline constexpr double kKqDenseBaselineUs      = 3032.0;
inline constexpr double kGrHcBaselineUs         = 2182.5;

// GGML block type IDs and byte sizes
inline constexpr int kTypeQ4K                   = 12;
inline constexpr int kTypeQ6K                   = 14;
inline constexpr int kSuperblockElems           = 256;
inline constexpr int kQ81Elems                  = 32;
inline constexpr int kQ4KBlockBytes             = 144;
inline constexpr int kQ6KBlockBytes             = 210;
inline constexpr int kQ81BlockBytes             = 36;
inline constexpr int kSubblocksPerSuperblock    = kSuperblockElems / kQ81Elems; // 8

static_assert(kWaveSize == 32, "gfx1101 requires Wave32");
static_assert(kInterleaveRows == 4, "Wave 7 interleaves 4 rows per wave");
static_assert(kInterleaveRows * kLanesPerRow == kWaveSize, "4-row wave partition must cover 32 lanes");
static_assert(kLdsBytes == 0, "0 B LDS required");
static_assert(kScratchBytes == 0, "SCR = 0 B required");
static_assert(kDefaultEnabled, "STRATA_SWIFT_W7_KQ_GR_WIRE must default ON");

// ---------------------------------------------------------------------------
// Default-ON env flag: STRATA_SWIFT_W7_KQ_GR_WIRE (default 1, "0" disables)
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool env_w7_enabled_value(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') {
        return kDefaultEnabled;
    }
    return !(v[0] == '0' && v[1] == '\0');
}

inline std::atomic<int>& env_w7_cache_storage() noexcept {
    static std::atomic<int> cached{-1};
    return cached;
}

[[nodiscard]] inline bool swift_w7_kq_gr_wire_enabled() noexcept {
    std::atomic<int>& cached = env_w7_cache_storage();
    int state = cached.load(std::memory_order_acquire);
    if (state == -1) {
        const int parsed = env_w7_enabled_value(
            std::getenv("STRATA_SWIFT_W7_KQ_GR_WIRE")) ? 1 : 0;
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

inline void reset_swift_w7_kq_gr_wire_env_cache_for_test() noexcept {
    env_w7_cache_storage().store(-1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// 4-Row Wave32 Lane Bijection Helpers
//   lane (0..31) <-> (row_slot in 0..3, sub_lane in 0..7)
//   Bijective across all 32 lanes: pack(row_slot(l), sub_lane(l)) == l.
// ---------------------------------------------------------------------------
struct LaneCoord4Row {
    int row_slot;
    int sub_lane;
};

STRATA_W7_HD constexpr LaneCoord4Row decode_4row_lane(int lane) noexcept {
    return LaneCoord4Row{
        (lane >> 3) & (kInterleaveRows - 1),
        lane & (kLanesPerRow - 1)
    };
}

STRATA_W7_HD constexpr int encode_4row_lane(int row_slot, int sub_lane) noexcept {
    return ((row_slot & (kInterleaveRows - 1)) << 3) | (sub_lane & (kLanesPerRow - 1));
}

STRATA_W7_HD constexpr bool verify_4row_lane_bijection_constexpr() noexcept {
    bool seen[kWaveSize]{};
    for (int lane = 0; lane < kWaveSize; ++lane) {
        const LaneCoord4Row c = decode_4row_lane(lane);
        if (c.row_slot < 0 || c.row_slot >= kInterleaveRows ||
            c.sub_lane < 0 || c.sub_lane >= kLanesPerRow) {
            return false;
        }
        const int rt = encode_4row_lane(c.row_slot, c.sub_lane);
        if (rt != lane || seen[rt]) {
            return false;
        }
        seen[rt] = true;
    }
    return true;
}
static_assert(verify_4row_lane_bijection_constexpr(), "4-row Wave32 lane bijection failed");

// ---------------------------------------------------------------------------
// Zero-overhead inline bridge eligibility predicates for rdna_mmvq / rdna_gr
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool w7_kq_bridge_eligible(
    int type, int n_in, int n_out, int ncols) noexcept {
    if (!swift_w7_kq_gr_wire_enabled()) {
        return false;
    }
    if (!swift_rdna3_asm_kq_vopd_w5::swift_rdna3_asm_kq_vopd_w5_enabled()) {
        return false;
    }
    if (type != kTypeQ4K && type != kTypeQ6K) {
        return false;
    }
    return n_in > 0 && (n_in % kSuperblockElems) == 0 &&
           n_out > 0 && ncols >= 1 && ncols <= 16;
}

[[nodiscard]] inline bool w7_gr_hc_bridge_eligible(
    int n_embd, int hc_streams, int lr, int n_tok) noexcept {
    if (!swift_w7_kq_gr_wire_enabled()) {
        return false;
    }
    if (!swift_asm_gr_hc_vopd_w5::env_enabled()) {
        return false;
    }
    return hc_streams == kInterleaveRows &&
           n_embd > 0 && (n_embd % kSuperblockElems) == 0 &&
           lr > 0 && (lr % kInterleaveRows) == 0 &&
           n_tok >= 1;
}

// ---------------------------------------------------------------------------
// RDNA3 gfx1101 Inline ASM Primitives (with exact C++20 host fallbacks)
// ---------------------------------------------------------------------------

// 1. Hardware prefetch barrier: s_waitcnt vmcnt(1)
STRATA_W7_D void rdna3_wait_vmcnt1() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
#endif
}

// 2. Hardware byte permute: v_perm_b32
STRATA_W7_HD uint32_t w7_perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) noexcept {
    return swift_rdna3_asm_kq_vopd_w5::rdna3_perm_b32(hi, lo, sel);
}

// 3. Hardware signed 4xINT8 dot4: v_dot4_i32_iu8
STRATA_W7_HD int32_t w7_sdot4_iu8(int32_t a, int32_t b, int32_t c) noexcept {
    return swift_rdna3_asm_kq_vopd_w5::rdna3_sdot4_iu8(a, b, c);
}

// 4. Hardware VOPD dual-issue FMAC: 2 rows per cycle
STRATA_W7_HD void w7_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
    swift_rdna3_asm_kq_vopd_w5::rdna3_vopd_dual_fmac_f32(acc0, a0, b0, acc1, a1, b1);
}

// 5. Branchless BF16x2 -> FP32x2 unpack via v_perm_b32
//    sel 0x01000c0c places bytes [1,0] into bits [31:16] and 0x00 into [15:0].
//    sel 0x03020c0c places bytes [3,2] into bits [31:16] and 0x00 into [15:0].
STRATA_W7_HD float w7_bf16_lo_to_f32(uint32_t packed_bf16x2) noexcept {
    const uint32_t bits = w7_perm_b32(0u, packed_bf16x2, 0x01000c0cu);
    return std::bit_cast<float>(bits);
}

STRATA_W7_HD float w7_bf16_hi_to_f32(uint32_t packed_bf16x2) noexcept {
    const uint32_t bits = w7_perm_b32(0u, packed_bf16x2, 0x03020c0cu);
    return std::bit_cast<float>(bits);
}

// 6. 4-row interleaved VOPD FMAC step (issues 2x v_dual_fmac_f32 pairs)
STRATA_W7_HD void w7_4row_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1,
    float& acc2, float a2, float b2,
    float& acc3, float a3, float b3) noexcept {
    w7_dual_fmac_f32(acc0, a0, b0, acc1, a1, b1);
    w7_dual_fmac_f32(acc2, a2, b2, acc3, a3, b3);
}

// ---------------------------------------------------------------------------
// Q6_K exact GGML block layout (210 bytes) + v_perm_b32 unpack
// ---------------------------------------------------------------------------
struct BlockQ6K {
    uint8_t  ql[128];    // lower 4 bits of 256 6-bit quants
    uint8_t  qh[64];     // upper 2 bits of 256 6-bit quants
    int8_t   scales[16]; // signed 8-bit sub-block scales (16 elems each)
    uint16_t d;          // FP16 super-block scale
};
static_assert(sizeof(BlockQ6K) == kQ6KBlockBytes, "BlockQ6K must be 210 bytes");

using BlockQ4K  = swift_rdna3_asm_kq_vopd_w5::BlockQ4K;
using BlockQ8_1 = swift_rdna3_asm_kq_vopd_w5::BlockQ8_1;

STRATA_W7_HD int32_t w7_unpack_q6k_4(
    uint32_t ql_w, uint32_t qh_w, int ql_shift, int qh_shift) noexcept {
    const uint32_t ql_p = w7_perm_b32(0u, ql_w, 0x03020100u);
    const uint32_t qh_p = w7_perm_b32(0u, qh_w, 0x03020100u);
    const uint32_t lo = (ql_p >> ql_shift) & 0x0F0F0F0Fu;
    const uint32_t hi = ((qh_p >> qh_shift) & 0x03030303u) << 4u;
    // Subtract 32 per byte in exact unsigned wrap arithmetic (matches rdna_mmvq.cu)
    return static_cast<int32_t>(((lo | hi) + 0x60606060u) ^ 0x80808080u);
}

STRATA_W7_HD uint32_t w7_load_u32(const uint8_t* p) noexcept {
    return swift_rdna3_asm_kq_vopd_w5::w5_load_u32_packed(p);
}

STRATA_W7_HD int32_t w7_load_i32(const int8_t* p) noexcept {
    return swift_rdna3_asm_kq_vopd_w5::w5_load_i32_packed(p);
}

STRATA_W7_HD float w7_f16_to_f32(uint16_t h) noexcept {
    return swift_rdna3_asm_kq_vopd_w5::w5_f16_to_f32(h);
}

// ---------------------------------------------------------------------------
// Host-testable 4-row interleaved Q4_K x Q8_1 microkernel (matches Wave 5/DPP)
// ---------------------------------------------------------------------------
inline void swift_w7_kq_q4k_4row_host(
    const BlockQ4K* w,
    const BlockQ8_1* x,
    float* y,
    int n_rows,
    int n_sb_per_row) noexcept {
    if (w == nullptr || x == nullptr || y == nullptr || n_rows <= 0 || n_sb_per_row <= 0) {
        return;
    }

    for (int row0 = 0; row0 < n_rows; row0 += kInterleaveRows) {
        const BlockQ4K* wr[kInterleaveRows];
        bool valid[kInterleaveRows];
        std::array<std::array<float, kWaveSize>, kInterleaveRows> acc{};
        for (int r = 0; r < kInterleaveRows; ++r) {
            const int row = row0 + r;
            valid[r] = (row < n_rows);
            const int clamped = valid[r] ? row : row0;
            wr[r] = w + static_cast<std::size_t>(clamped) * static_cast<std::size_t>(n_sb_per_row);
        }

        for (int sb = 0; sb < n_sb_per_row; ++sb) {
            float d[kInterleaveRows], dmin[kInterleaveRows];
            for (int r = 0; r < kInterleaveRows; ++r) {
                d[r]    = w7_f16_to_f32(wr[r][sb].d);
                dmin[r] = w7_f16_to_f32(wr[r][sb].dmin);
            }

            for (int g = 0; g < 4; ++g) {
                const int j_lo = 2 * g;
                const int j_hi = 2 * g + 1;
                uint8_t sc_lo[kInterleaveRows], m_lo[kInterleaveRows];
                uint8_t sc_hi[kInterleaveRows], m_hi[kInterleaveRows];
                for (int r = 0; r < kInterleaveRows; ++r) {
                    swift_rdna3_asm_kq_vopd_w5::w5_q4k_unpack_scale_min(
                        j_lo, wr[r][sb].scales, sc_lo[r], m_lo[r]);
                    swift_rdna3_asm_kq_vopd_w5::w5_q4k_unpack_scale_min(
                        j_hi, wr[r][sb].scales, sc_hi[r], m_hi[r]);
                }

                const BlockQ8_1& x_lo = x[sb * kSubblocksPerSuperblock + j_lo];
                const BlockQ8_1& x_hi = x[sb * kSubblocksPerSuperblock + j_hi];
                const float x_d_lo = w7_f16_to_f32(x_lo.d);
                const float x_d_hi = w7_f16_to_f32(x_hi.d);

                for (int lane = 0; lane < 8; ++lane) {
                    const int off = lane * 4;
                    const int32_t xq = w7_load_i32(&x_lo.qs[off]);
                    int32_t isum[kInterleaveRows];
                    for (int r = 0; r < kInterleaveRows; ++r) {
                        const int32_t q = swift_rdna3_asm_kq_vopd_w5::w5_pack_q4k_lo_nibbles_i32(
                            &wr[r][sb].qs[g * 32 + off]);
                        isum[r] = w7_sdot4_iu8(q, xq, 0);
                    }
                    const auto li = static_cast<std::size_t>(lane);
                    w7_4row_dual_fmac_f32(
                        acc[0][li], d[0] * x_d_lo * static_cast<float>(sc_lo[0]), static_cast<float>(isum[0]),
                        acc[1][li], d[1] * x_d_lo * static_cast<float>(sc_lo[1]), static_cast<float>(isum[1]),
                        acc[2][li], d[2] * x_d_lo * static_cast<float>(sc_lo[2]), static_cast<float>(isum[2]),
                        acc[3][li], d[3] * x_d_lo * static_cast<float>(sc_lo[3]), static_cast<float>(isum[3]));
                }
                for (int lane = 8; lane < 16; ++lane) {
                    const int off = (lane - 8) * 4;
                    const int32_t xq = w7_load_i32(&x_hi.qs[off]);
                    int32_t isum[kInterleaveRows];
                    for (int r = 0; r < kInterleaveRows; ++r) {
                        const int32_t q = swift_rdna3_asm_kq_vopd_w5::w5_pack_q4k_hi_nibbles_i32(
                            &wr[r][sb].qs[g * 32 + off]);
                        isum[r] = w7_sdot4_iu8(q, xq, 0);
                    }
                    const auto li = static_cast<std::size_t>(lane);
                    w7_4row_dual_fmac_f32(
                        acc[0][li], d[0] * x_d_hi * static_cast<float>(sc_hi[0]), static_cast<float>(isum[0]),
                        acc[1][li], d[1] * x_d_hi * static_cast<float>(sc_hi[1]), static_cast<float>(isum[1]),
                        acc[2][li], d[2] * x_d_hi * static_cast<float>(sc_hi[2]), static_cast<float>(isum[2]),
                        acc[3][li], d[3] * x_d_hi * static_cast<float>(sc_hi[3]), static_cast<float>(isum[3]));
                }

                const float x_s_lo = w7_f16_to_f32(x_lo.s);
                const float x_s_hi = w7_f16_to_f32(x_hi.s);
                w7_4row_dual_fmac_f32(
                    acc[0][0], -dmin[0] * static_cast<float>(m_lo[0]), x_s_lo,
                    acc[1][0], -dmin[1] * static_cast<float>(m_lo[1]), x_s_lo,
                    acc[2][0], -dmin[2] * static_cast<float>(m_lo[2]), x_s_lo,
                    acc[3][0], -dmin[3] * static_cast<float>(m_lo[3]), x_s_lo);
                w7_4row_dual_fmac_f32(
                    acc[0][0], -dmin[0] * static_cast<float>(m_hi[0]), x_s_hi,
                    acc[1][0], -dmin[1] * static_cast<float>(m_hi[1]), x_s_hi,
                    acc[2][0], -dmin[2] * static_cast<float>(m_hi[2]), x_s_hi,
                    acc[3][0], -dmin[3] * static_cast<float>(m_hi[3]), x_s_hi);
            }
        }

        for (int r = 0; r < kInterleaveRows; ++r) {
            if (valid[r]) {
                y[row0 + r] = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32_emulated(acc[r]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host-testable 4-row interleaved Q6_K x Q8_1 microkernel
// ---------------------------------------------------------------------------
inline void swift_w7_kq_q6k_4row_host(
    const BlockQ6K* w,
    const BlockQ8_1* x,
    float* y,
    int n_rows,
    int n_sb_per_row) noexcept {
    if (w == nullptr || x == nullptr || y == nullptr || n_rows <= 0 || n_sb_per_row <= 0) {
        return;
    }

    for (int row0 = 0; row0 < n_rows; row0 += kInterleaveRows) {
        const BlockQ6K* wr[kInterleaveRows];
        bool valid[kInterleaveRows];
        std::array<std::array<float, kWaveSize>, kInterleaveRows> acc{};
        for (int r = 0; r < kInterleaveRows; ++r) {
            const int row = row0 + r;
            valid[r] = (row < n_rows);
            const int clamped = valid[r] ? row : row0;
            wr[r] = w + static_cast<std::size_t>(clamped) * static_cast<std::size_t>(n_sb_per_row);
        }

        for (int sb = 0; sb < n_sb_per_row; ++sb) {
            float d[kInterleaveRows];
            for (int r = 0; r < kInterleaveRows; ++r) {
                d[r] = w7_f16_to_f32(wr[r][sb].d);
            }
            for (int lane = 0; lane < kWaveSize; ++lane) {
                const int n  = lane >> 4;
                const int qd = (lane >> 2) & 3;
                const int l  = (lane & 3) * 8;
                const int ql_off = n * 64 + (qd & 1) * 32 + l;
                const int qh_off = n * 32 + l;
                const int sc_off = n * 8 + (l >> 4) + 2 * qd;
                const int hs = 2 * qd;
                const int ns = (qd >= 2) ? 4 : 0;

                const BlockQ8_1& xb = x[sb * kSubblocksPerSuperblock + (n * 4 + qd)];
                const float xd = w7_f16_to_f32(xb.d);
                const int32_t xq0 = w7_load_i32(&xb.qs[l]);
                const int32_t xq1 = w7_load_i32(&xb.qs[l + 4]);

                float ds[kInterleaveRows];
                int32_t isum[kInterleaveRows];
                for (int r = 0; r < kInterleaveRows; ++r) {
                    const uint32_t l0 = w7_load_u32(&wr[r][sb].ql[ql_off]);
                    const uint32_t l1 = w7_load_u32(&wr[r][sb].ql[ql_off + 4]);
                    const uint32_t h0 = w7_load_u32(&wr[r][sb].qh[qh_off]);
                    const uint32_t h1 = w7_load_u32(&wr[r][sb].qh[qh_off + 4]);
                    const int32_t w0 = w7_unpack_q6k_4(l0, h0, ns, hs);
                    const int32_t w1 = w7_unpack_q6k_4(l1, h1, ns, hs);
                    const int32_t s = w7_sdot4_iu8(w1, xq1, w7_sdot4_iu8(w0, xq0, 0));
                    ds[r] = d[r] * static_cast<float>(wr[r][sb].scales[sc_off]) * xd;
                    isum[r] = s;
                }
                const auto li = static_cast<std::size_t>(lane);
                w7_4row_dual_fmac_f32(
                    acc[0][li], ds[0], static_cast<float>(isum[0]),
                    acc[1][li], ds[1], static_cast<float>(isum[1]),
                    acc[2][li], ds[2], static_cast<float>(isum[2]),
                    acc[3][li], ds[3], static_cast<float>(isum[3]));
            }
        }

        for (int r = 0; r < kInterleaveRows; ++r) {
            if (valid[r]) {
                y[row0 + r] = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32_emulated(acc[r]);
            }
        }
    }
}

// Scalar Q6_K reference for numerical parity verification
inline void swift_w7_kq_q6k_scalar_ref_host(
    const BlockQ6K* w,
    const BlockQ8_1* x,
    float* y,
    int n_rows,
    int n_sb_per_row) noexcept {
    if (w == nullptr || x == nullptr || y == nullptr || n_rows <= 0 || n_sb_per_row <= 0) {
        return;
    }

    for (int row = 0; row < n_rows; ++row) {
        const BlockQ6K* wr = w + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_sb_per_row);
        std::array<float, kWaveSize> acc{};
        for (int sb = 0; sb < n_sb_per_row; ++sb) {
            const float d = w7_f16_to_f32(wr[sb].d);
            for (int lane = 0; lane < kWaveSize; ++lane) {
                const int n  = lane >> 4;
                const int qd = (lane >> 2) & 3;
                const int l  = (lane & 3) * 8;
                const int ql_off = n * 64 + (qd & 1) * 32 + l;
                const int qh_off = n * 32 + l;
                const int sc_off = n * 8 + (l >> 4) + 2 * qd;
                const int hs = 2 * qd;
                const int ns = (qd >= 2) ? 4 : 0;

                const BlockQ8_1& xb = x[sb * kSubblocksPerSuperblock + (n * 4 + qd)];
                const float xd = w7_f16_to_f32(xb.d);
                int32_t s = 0;
                for (int k = 0; k < 8; ++k) {
                    const int32_t q_lo = static_cast<int32_t>((wr[sb].ql[ql_off + k] >> ns) & 0x0Fu);
                    const int32_t q_hi = static_cast<int32_t>(((wr[sb].qh[qh_off + k] >> hs) & 0x03u) << 4u);
                    const int32_t q = (q_lo | q_hi) - 32;
                    s += q * static_cast<int32_t>(xb.qs[l + k]);
                }
                const float ds = d * static_cast<float>(wr[sb].scales[sc_off]) * xd;
                acc[static_cast<std::size_t>(lane)] = std::fmaf(
                    ds, static_cast<float>(s), acc[static_cast<std::size_t>(lane)]);
            }
        }
        y[row] = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32_emulated(acc);
    }
}

// ---------------------------------------------------------------------------
// Host-testable 4-row interleaved gr_hc BF16 down-projection microkernel
// ---------------------------------------------------------------------------
inline void swift_w7_gr_hc_down_4row_host(
    const uint16_t* w_bf16, // [n_rows][dim] row-major BF16 weights
    const float* x,         // [dim] FP32 activations
    float* y,               // [n_rows] FP32 output
    int n_rows,
    int dim) noexcept {
    if (w_bf16 == nullptr || x == nullptr || y == nullptr || n_rows <= 0 || dim <= 0 || (dim & 1) != 0) {
        return;
    }

    for (int row0 = 0; row0 < n_rows; row0 += kInterleaveRows) {
        const uint16_t* wr[kInterleaveRows];
        bool valid[kInterleaveRows];
        std::array<std::array<float, kWaveSize>, kInterleaveRows> acc{};
        for (int r = 0; r < kInterleaveRows; ++r) {
            const int row = row0 + r;
            valid[r] = (row < n_rows);
            const int clamped = valid[r] ? row : row0;
            wr[r] = w_bf16 + static_cast<std::size_t>(clamped) * static_cast<std::size_t>(dim);
        }

        for (int i = 0; i < dim; i += 2 * kWaveSize) {
            for (int lane = 0; lane < kWaveSize; ++lane) {
                const int col = i + 2 * lane;
                if (col + 1 >= dim) {
                    continue;
                }
                const float x0 = x[col];
                const float x1 = x[col + 1];
                float w0[kInterleaveRows], w1[kInterleaveRows];
                for (int r = 0; r < kInterleaveRows; ++r) {
                    const uint32_t packed = static_cast<uint32_t>(wr[r][col]) |
                                            (static_cast<uint32_t>(wr[r][col + 1]) << 16u);
                    w0[r] = w7_bf16_lo_to_f32(packed);
                    w1[r] = w7_bf16_hi_to_f32(packed);
                }
                const auto li = static_cast<std::size_t>(lane);
                w7_4row_dual_fmac_f32(
                    acc[0][li], w0[0], x0,
                    acc[1][li], w0[1], x0,
                    acc[2][li], w0[2], x0,
                    acc[3][li], w0[3], x0);
                w7_4row_dual_fmac_f32(
                    acc[0][li], w1[0], x1,
                    acc[1][li], w1[1], x1,
                    acc[2][li], w1[2], x1,
                    acc[3][li], w1[3], x1);
            }
        }

        for (int r = 0; r < kInterleaveRows; ++r) {
            if (valid[r]) {
                y[row0 + r] = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32_emulated(acc[r]);
            }
        }
    }
}

inline void swift_w7_gr_hc_down_scalar_ref_host(
    const uint16_t* w_bf16,
    const float* x,
    float* y,
    int n_rows,
    int dim) noexcept {
    if (w_bf16 == nullptr || x == nullptr || y == nullptr || n_rows <= 0 || dim <= 0 || (dim & 1) != 0) {
        return;
    }

    for (int row = 0; row < n_rows; ++row) {
        const uint16_t* wr = w_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(dim);
        std::array<float, kWaveSize> acc{};
        for (int i = 0; i < dim; i += 2 * kWaveSize) {
            for (int lane = 0; lane < kWaveSize; ++lane) {
                const int col = i + 2 * lane;
                if (col + 1 >= dim) {
                    continue;
                }
                const float w0 = std::bit_cast<float>(static_cast<uint32_t>(wr[col]) << 16u);
                const float w1 = std::bit_cast<float>(static_cast<uint32_t>(wr[col + 1]) << 16u);
                const auto li = static_cast<std::size_t>(lane);
                acc[li] = std::fmaf(w0, x[col], acc[li]);
                acc[li] = std::fmaf(w1, x[col + 1], acc[li]);
            }
        }
        y[row] = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32_emulated(acc);
    }
}

// ---------------------------------------------------------------------------
// Device Kernels & Zero-Overhead Live Callsite Launch Wrappers (__HIPCC__)
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)

static __global__ __launch_bounds__(kBlockThreads)
void swift_w7_kq_q4k_4row_kernel(
    const BlockQ4K* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_sb_per_row) {
    const int warp_id = static_cast<int>(threadIdx.x) / kWaveSize;
    const int lane    = static_cast<int>(threadIdx.x) & (kWaveSize - 1);
    const int row0    = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * kInterleaveRows;
    if (row0 >= n_rows) {
        return;
    }

    const BlockQ4K* wr[kInterleaveRows];
    bool valid[kInterleaveRows];
    for (int r = 0; r < kInterleaveRows; ++r) {
        const int row = row0 + r;
        valid[r] = (row < n_rows);
        const int clamped = valid[r] ? row : row0;
        wr[r] = w + static_cast<std::size_t>(clamped) * static_cast<std::size_t>(n_sb_per_row);
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int sb = 0; sb < n_sb_per_row; ++sb) {
        float d[kInterleaveRows], dmin[kInterleaveRows];
        for (int r = 0; r < kInterleaveRows; ++r) {
            d[r]    = w7_f16_to_f32(wr[r][sb].d);
            dmin[r] = w7_f16_to_f32(wr[r][sb].dmin);
        }
        // Overlap next superblock prefetch with current compute
        if (sb + 1 < n_sb_per_row) {
            rdna3_wait_vmcnt1();
        }
        for (int g = 0; g < 4; ++g) {
            const int j_lo = 2 * g;
            const int j_hi = 2 * g + 1;
            uint8_t sc_lo[kInterleaveRows], m_lo[kInterleaveRows];
            uint8_t sc_hi[kInterleaveRows], m_hi[kInterleaveRows];
            for (int r = 0; r < kInterleaveRows; ++r) {
                swift_rdna3_asm_kq_vopd_w5::w5_q4k_unpack_scale_min(
                    j_lo, wr[r][sb].scales, sc_lo[r], m_lo[r]);
                swift_rdna3_asm_kq_vopd_w5::w5_q4k_unpack_scale_min(
                    j_hi, wr[r][sb].scales, sc_hi[r], m_hi[r]);
            }

            const BlockQ8_1& x_lo = x[sb * kSubblocksPerSuperblock + j_lo];
            const BlockQ8_1& x_hi = x[sb * kSubblocksPerSuperblock + j_hi];
            const float x_d_lo = w7_f16_to_f32(x_lo.d);
            const float x_d_hi = w7_f16_to_f32(x_hi.d);

            if (lane < 8) {
                const int off = lane * 4;
                const int32_t xq = w7_load_i32(&x_lo.qs[off]);
                int32_t isum[kInterleaveRows];
                for (int r = 0; r < kInterleaveRows; ++r) {
                    const int32_t q = swift_rdna3_asm_kq_vopd_w5::w5_pack_q4k_lo_nibbles_i32(
                        &wr[r][sb].qs[g * 32 + off]);
                    isum[r] = w7_sdot4_iu8(q, xq, 0);
                }
                w7_4row_dual_fmac_f32(
                    acc0, d[0] * x_d_lo * static_cast<float>(sc_lo[0]), static_cast<float>(isum[0]),
                    acc1, d[1] * x_d_lo * static_cast<float>(sc_lo[1]), static_cast<float>(isum[1]),
                    acc2, d[2] * x_d_lo * static_cast<float>(sc_lo[2]), static_cast<float>(isum[2]),
                    acc3, d[3] * x_d_lo * static_cast<float>(sc_lo[3]), static_cast<float>(isum[3]));
            } else if (lane < 16) {
                const int off = (lane - 8) * 4;
                const int32_t xq = w7_load_i32(&x_hi.qs[off]);
                int32_t isum[kInterleaveRows];
                for (int r = 0; r < kInterleaveRows; ++r) {
                    const int32_t q = swift_rdna3_asm_kq_vopd_w5::w5_pack_q4k_hi_nibbles_i32(
                        &wr[r][sb].qs[g * 32 + off]);
                    isum[r] = w7_sdot4_iu8(q, xq, 0);
                }
                w7_4row_dual_fmac_f32(
                    acc0, d[0] * x_d_hi * static_cast<float>(sc_hi[0]), static_cast<float>(isum[0]),
                    acc1, d[1] * x_d_hi * static_cast<float>(sc_hi[1]), static_cast<float>(isum[1]),
                    acc2, d[2] * x_d_hi * static_cast<float>(sc_hi[2]), static_cast<float>(isum[2]),
                    acc3, d[3] * x_d_hi * static_cast<float>(sc_hi[3]), static_cast<float>(isum[3]));
            }
            if (lane == 0) {
                const float x_s_lo = w7_f16_to_f32(x_lo.s);
                const float x_s_hi = w7_f16_to_f32(x_hi.s);
                w7_4row_dual_fmac_f32(
                    acc0, -dmin[0] * static_cast<float>(m_lo[0]), x_s_lo,
                    acc1, -dmin[1] * static_cast<float>(m_lo[1]), x_s_lo,
                    acc2, -dmin[2] * static_cast<float>(m_lo[2]), x_s_lo,
                    acc3, -dmin[3] * static_cast<float>(m_lo[3]), x_s_lo);
                w7_4row_dual_fmac_f32(
                    acc0, -dmin[0] * static_cast<float>(m_hi[0]), x_s_hi,
                    acc1, -dmin[1] * static_cast<float>(m_hi[1]), x_s_hi,
                    acc2, -dmin[2] * static_cast<float>(m_hi[2]), x_s_hi,
                    acc3, -dmin[3] * static_cast<float>(m_hi[3]), x_s_hi);
            }
        }
    }

    const float s0 = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32(acc0);
    const float s1 = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32(acc1);
    const float s2 = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32(acc2);
    const float s3 = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32(acc3);
    if (lane == 0) {
        if (valid[0]) y[row0 + 0] = s0;
        if (valid[1]) y[row0 + 1] = s1;
        if (valid[2]) y[row0 + 2] = s2;
        if (valid[3]) y[row0 + 3] = s3;
    }
}

static __global__ __launch_bounds__(kBlockThreads)
void swift_w7_gr_hc_down_4row_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int dim) {
    const int warp_id = static_cast<int>(threadIdx.x) / kWaveSize;
    const int lane    = static_cast<int>(threadIdx.x) & (kWaveSize - 1);
    const int row0    = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * kInterleaveRows;
    if (row0 >= n_rows) {
        return;
    }

    const uint16_t* wr[kInterleaveRows];
    bool valid[kInterleaveRows];
    for (int r = 0; r < kInterleaveRows; ++r) {
        const int row = row0 + r;
        valid[r] = (row < n_rows);
        const int clamped = valid[r] ? row : row0;
        wr[r] = w_bf16 + static_cast<std::size_t>(clamped) * static_cast<std::size_t>(dim);
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int i = 0; i < dim; i += 2 * kWaveSize) {
        const int col = i + 2 * lane;
        if (col + 1 >= dim) {
            continue;
        }
        const float x0 = x[col];
        const float x1 = x[col + 1];
        uint32_t pk[kInterleaveRows];
        for (int r = 0; r < kInterleaveRows; ++r) {
            pk[r] = static_cast<uint32_t>(wr[r][col]) |
                    (static_cast<uint32_t>(wr[r][col + 1]) << 16u);
        }
        if (i + 2 * kWaveSize < dim) {
            rdna3_wait_vmcnt1();
        }
        w7_4row_dual_fmac_f32(
            acc0, w7_bf16_lo_to_f32(pk[0]), x0,
            acc1, w7_bf16_lo_to_f32(pk[1]), x0,
            acc2, w7_bf16_lo_to_f32(pk[2]), x0,
            acc3, w7_bf16_lo_to_f32(pk[3]), x0);
        w7_4row_dual_fmac_f32(
            acc0, w7_bf16_hi_to_f32(pk[0]), x1,
            acc1, w7_bf16_hi_to_f32(pk[1]), x1,
            acc2, w7_bf16_hi_to_f32(pk[2]), x1,
            acc3, w7_bf16_hi_to_f32(pk[3]), x1);
    }

    const float s0 = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32(acc0);
    const float s1 = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32(acc1);
    const float s2 = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32(acc2);
    const float s3 = swift_rdna3_asm_kq_vopd_w5::rdna3_wave32_dpp_sum_f32(acc3);
    if (lane == 0) {
        if (valid[0]) y[row0 + 0] = s0;
        if (valid[1]) y[row0 + 1] = s1;
        if (valid[2]) y[row0 + 2] = s2;
        if (valid[3]) y[row0 + 3] = s3;
    }
}

inline bool try_launch_swift_w7_kq_q4k_4row(
    const void* w,
    const void* xq,
    float* y,
    int n_in,
    int n_out,
    int ncols,
    hipStream_t stream) noexcept {
    if (!w7_kq_bridge_eligible(kTypeQ4K, n_in, n_out, ncols) || ncols != 1 ||
        w == nullptr || xq == nullptr || y == nullptr) {
        return false;
    }
    const unsigned blocks = static_cast<unsigned>((n_out + kRowsPerBlock - 1) / kRowsPerBlock);
    swift_w7_kq_q4k_4row_kernel<<<blocks, kBlockThreads, 0, stream>>>(
        static_cast<const BlockQ4K*>(w),
        static_cast<const BlockQ8_1*>(xq),
        y, n_out, n_in / kSuperblockElems);
    return hipGetLastError() == hipSuccess;
}

inline bool try_launch_swift_w7_gr_hc_down_4row(
    const uint16_t* w_bf16,
    const float* x,
    float* y,
    int n_rows,
    int dim,
    int hc_streams,
    int n_tok,
    hipStream_t stream) noexcept {
    if (!w7_gr_hc_bridge_eligible(dim, hc_streams, n_rows, n_tok) || n_tok != 1 ||
        w_bf16 == nullptr || x == nullptr || y == nullptr) {
        return false;
    }
    const unsigned blocks = static_cast<unsigned>((n_rows + kRowsPerBlock - 1) / kRowsPerBlock);
    swift_w7_gr_hc_down_4row_kernel<<<blocks, kBlockThreads, 0, stream>>>(
        w_bf16, x, y, n_rows, dim);
    return hipGetLastError() == hipSuccess;
}

#endif  // __HIPCC__

}  // namespace strata::kernels::swift_w7_kq_gr_bridge

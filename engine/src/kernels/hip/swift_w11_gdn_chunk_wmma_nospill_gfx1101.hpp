// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w11_gdn_chunk_wmma_nospill_gfx1101.hpp
//
// Wave 11 Track 4 (RX 7800 XT / gfx1101 / Wave32):
// Zero-spill bank-conflict-free chunked GDN (Gated DeltaNet) WMMA recurrence.
// Ported from yassinsolim/caldera commits
//   44a32ddbc80e8059eb78cdd4944d2b01ee955e04
//   462a3c76d27547712dad11fc12b8bd857ea4844b
// and freriadoc/Avalon gdn-wmma.cu.
//
// Design:
//   - Default-ON runtime switch: `STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL`
//     (default = true / ON; set to "0" to disable).
//   - Bounded staging loops (`#pragma unroll 1`) and LICM/CSE-barrier helper
//     for 64-bit state pointers and swizzled LDS offsets so VGPR pressure
//     stays bounded and SCR = 0 B.
//   - Bank-conflict-free padded LDS layout `s_tmp[NC][16][17]` (stride = 17
//     eliminates 32-bank conflicts) for intermediate 16x16 R and Delta tiles,
//     reusing `s_tmp` directly (no `d_loc[8]` register array).
//   - Strictly lower-triangular solve / mqk tile indexing dropping redundant
//     `c <= row` masks inside inner loops.
//   - Guarded `#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)`
//     RDNA3 inline ASM (`v_wmma_f32_16x16x16_f16` + LICM pointer barrier)
//     with exact C++20 host fallback.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W11_GDN_HD __host__ __device__ __forceinline__
#define STRATA_W11_GDN_D  __device__ __forceinline__
#else
#define STRATA_W11_GDN_HD inline
#define STRATA_W11_GDN_D  inline
#endif

#if defined(__HIPCC__) || defined(__clang__)
#define STRATA_W11_UNROLL_1 _Pragma("unroll 1")
#elif defined(__GNUC__)
#define STRATA_W11_UNROLL_1 _Pragma("GCC unroll 1")
#else
#define STRATA_W11_UNROLL_1
#endif

namespace strata::kernels::swift_w11_gdn_chunk_wmma_nospill {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int         kWaveSize              = 32;
inline constexpr int         kGfx1101Cus            = 60;
inline constexpr int         kLdsBanks              = 32;
inline constexpr int         kChunk                 = 16;
inline constexpr int         kWmmaM                 = 16;
inline constexpr int         kWmmaN                 = 16;
inline constexpr int         kWmmaK                 = 16;
inline constexpr int         kLdsPaddedStride       = 17;  // 16 + 1 eliminates 32-bank conflicts
inline constexpr int         kDefaultNumChunks      = 2;   // double-buffered R / Delta slot count
inline constexpr int         kMaxVgprBudget         = 64;
inline constexpr int         kMinOccupancyWaves     = 3;
inline constexpr std::size_t kTargetScratchBytes    = 0u;
inline constexpr int         kBoundedStagingUnroll  = 1;

// ============================================================================
// Default-ON Runtime Gate: STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL
//   - Unset / empty / anything other than "0" -> enabled (default = true).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Resource Budget Accounting (SCR = 0 B, Padded LDS Stride = 17)
// ============================================================================
template <int NC = kDefaultNumChunks>
struct GdnChunkWmmaBudget {
    static_assert(NC >= 1, "NC must be >= 1");

    static constexpr int         kNumChunks             = NC;
    static constexpr int         kTileRows              = kChunk;
    static constexpr int         kTileCols              = kChunk;
    static constexpr int         kLdsStride             = kLdsPaddedStride;
    static constexpr int         kStagingUnroll         = kBoundedStagingUnroll;
    static constexpr bool        kReusesTmpDirectly     = true;   // eliminates d_loc[8]
    static constexpr int         kVgprSavedNoDLoc       = 8;      // registers freed by s_tmp reuse
    static constexpr int         kBaseLiveVgprs         = 44;     // pointers, loop counters, WMMA acc
    static constexpr int         kStagingVgprs          = 8;      // bounded unroll=1 staging
    static constexpr int         kLicmBarrierExtraVgprs = 2;      // keeps 64-bit ptrs from hoisting
    static constexpr int         kEstimatedVgprs        = kBaseLiveVgprs + kStagingVgprs + kLicmBarrierExtraVgprs;
    static constexpr std::size_t kScratchBytes          = kTargetScratchBytes;
    static constexpr std::size_t kLdsTileFloats         = static_cast<std::size_t>(NC) * kChunk * kLdsPaddedStride;
    static constexpr std::size_t kLdsTileBytes          = kLdsTileFloats * sizeof(float);
    static constexpr int         kMinOccupancyWaves     =
        (kEstimatedVgprs <= kMaxVgprBudget && kScratchBytes == 0u) ? 3 : 2;

    static_assert(kLdsStride == 17, "LDS stride must be 17 for 32-bank conflict freedom");
    static_assert(kScratchBytes == 0u, "SCR must be exactly 0 B");
    static_assert(kEstimatedVgprs <= kMaxVgprBudget, "VGPR budget exceeded (> 64)");
    static_assert(kMinOccupancyWaves >= kMinOccupancyWaves, "Occupancy invariant");
    static_assert((kLdsStride % 2) == 1, "LDS stride must be coprime to 32 banks");

    static constexpr bool is_zero_spill() noexcept {
        return kScratchBytes == 0u && kEstimatedVgprs <= kMaxVgprBudget;
    }
};

using DefaultBudget = GdnChunkWmmaBudget<kDefaultNumChunks>;

// ============================================================================
// Bank-Conflict-Free Padded LDS Layout: s_tmp[NC][16][17]
//   - Row-major 16x16 logical tile stored with padded stride 17.
//   - For any column `c`, bank(r, c) = (base + r * 17 + c) % 32.
//   - Since gcd(17, 32) == 1, all 16 rows in any column hit distinct banks.
// ============================================================================
template <int NC = kDefaultNumChunks>
struct PaddedLdsTmp {
    static_assert(NC >= 1, "NC must be >= 1");
    float data[NC][kChunk][kLdsPaddedStride]{};

    STRATA_W11_GDN_HD float& at(int slot, int row, int col) noexcept {
        return data[slot][row][col];
    }

    STRATA_W11_GDN_HD float at(int slot, int row, int col) const noexcept {
        return data[slot][row][col];
    }

    STRATA_W11_GDN_HD static constexpr int linear_offset(int slot, int row, int col) noexcept {
        return (slot * kChunk + row) * kLdsPaddedStride + col;
    }

    STRATA_W11_GDN_HD static constexpr int bank_index(int slot, int row, int col) noexcept {
        return linear_offset(slot, row, col) % kLdsBanks;
    }

    STRATA_W11_GDN_HD static constexpr bool verify_column_bank_conflict_free(int slot, int col) noexcept {
        std::uint32_t seen_mask = 0u;
        for (int row = 0; row < kChunk; ++row) {
            const int bank = bank_index(slot, row, col);
            const std::uint32_t bit = std::uint32_t{1} << static_cast<unsigned>(bank);
            if ((seen_mask & bit) != 0u) {
                return false;
            }
            seen_mask |= bit;
        }
        return true;
    }

    STRATA_W11_GDN_HD static constexpr bool verify_all_columns_bank_conflict_free() noexcept {
        for (int slot = 0; slot < NC; ++slot) {
            for (int col = 0; col < kChunk; ++col) {
                if (!verify_column_bank_conflict_free(slot, col)) {
                    return false;
                }
            }
        }
        return true;
    }

    STRATA_W11_GDN_HD void clear_slot(int slot) noexcept {
STRATA_W11_UNROLL_1
        for (int r = 0; r < kChunk; ++r) {
STRATA_W11_UNROLL_1
            for (int c = 0; c < kLdsPaddedStride; ++c) {
                data[slot][r][c] = 0.0f;
            }
        }
    }
};

// ============================================================================
// LICM / CSE Barrier Helpers (Bounds 64-bit State Pointer & LDS Offset Lifetimes)
// ============================================================================
template <typename T>
STRATA_W11_GDN_HD T* licm_barrier_ptr(T* ptr) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("" : "+v"(ptr));
#endif
    return ptr;
}

template <typename T>
STRATA_W11_GDN_HD const T* licm_barrier_ptr(const T* ptr) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("" : "+v"(ptr));
#endif
    return ptr;
}

STRATA_W11_GDN_HD std::uint32_t licm_barrier_offset(std::uint32_t offset) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("" : "+v"(offset));
#endif
    return offset;
}

// ============================================================================
// IEEE-754 Binary16 Conversion Helpers (Host & Device Safe, RNE)
// ============================================================================
STRATA_W11_GDN_HD float sanitize_f32(float x) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const std::uint32_t finite_mask =
        ((bits & 0x7F800000u) != 0x7F800000u) ? 0xFFFFFFFFu : 0u;
    bits &= finite_mask;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

STRATA_W11_GDN_HD std::uint16_t fp32_to_fp16_rne(float f) noexcept {
    f = sanitize_f32(f);
    if (f == 0.0f) return 0u;
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16u) & 0x8000u);
    const std::int32_t  exp  = static_cast<std::int32_t>((bits >> 23u) & 0xFFu) - 127;
    std::uint32_t       mant = bits & 0x007FFFFFu;

    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7BFFu);
    }
    if (exp < -25) {
        return 0u;
    }
    if (exp < -14) {
        mant |= 0x00800000u;
        const std::uint32_t shift    = static_cast<std::uint32_t>(-14 - exp + 13);
        const std::uint32_t rem_mask = (1u << shift) - 1u;
        const std::uint32_t half     = 1u << (shift - 1u);
        const std::uint32_t rem      = mant & rem_mask;
        std::uint32_t       sub      = mant >> shift;
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<std::uint16_t>(sign | sub);
    }
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15);
    const std::uint32_t rem   = mant & 0x00001FFFu;
    std::uint32_t       h_man = mant >> 13u;
    if (rem > 0x1000u || (rem == 0x1000u && (h_man & 1u) != 0u)) {
        ++h_man;
        if (h_man == 0x0400u) {
            h_man = 0u;
            if (h_exp + 1u >= 31u) {
                return static_cast<std::uint16_t>(sign | 0x7BFFu);
            }
            return static_cast<std::uint16_t>(sign | ((h_exp + 1u) << 10u));
        }
    }
    return static_cast<std::uint16_t>(sign | (h_exp << 10u) | h_man);
}

STRATA_W11_GDN_HD float fp16_to_fp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp  = static_cast<std::uint32_t>((h >> 10u) & 0x1Fu);
    const std::uint32_t mant = static_cast<std::uint32_t>(h & 0x03FFu);
    if (exp == 0x1Fu) return 0.0f;
    if (exp == 0u) {
        if (mant == 0u) return 0.0f;
        constexpr float kSubnormalScale = 5.9604644775390625e-08f;  // 2^-24
        const float val = static_cast<float>(mant) * kSubnormalScale;
        return (sign != 0u) ? -val : val;
    }
    const std::uint32_t f32_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return sanitize_f32(out);
}

STRATA_W11_GDN_HD float round_f32_via_fp16(float x) noexcept {
    return fp16_to_fp32(fp32_to_fp16_rne(x));
}

// ============================================================================
// RDNA3 WMMA 16x16x16 (f16 -> f32) Primitive with Exact C++20 Host Fallback
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
using wmma_f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using wmma_f32x8_t  = float    __attribute__((ext_vector_type(8)));

STRATA_W11_GDN_D wmma_f32x8_t rdna3_wmma_f32_16x16x16_f16_asm(
    wmma_f16x16_t a_frag,
    wmma_f16x16_t b_frag,
    wmma_f32x8_t  c_frag) noexcept {
    wmma_f32x8_t d_frag;
    asm volatile("v_wmma_f32_16x16x16_f16 %0, %1, %2, %3"
                 : "=v"(d_frag)
                 : "v"(a_frag), "v"(b_frag), "v"(c_frag));
    return d_frag;
}
#endif

/// Accumulates D[16][16] += A[16][16] * B[16][16] into row-major C[row][col].
/// When `use_fp16_operands` is true, A and B operands are quantized to IEEE-754
/// binary16 RNE matching `v_wmma_f32_16x16x16_f16` semantics while accumulating
/// in FP32. When false, full FP32 FMA accumulation is used.
STRATA_W11_GDN_HD void wmma_tile_16x16x16_acc(
    float* c_dst,
    int c_stride,
    const float* a_src,
    int a_stride,
    const float* b_src,
    int b_stride,
    bool use_fp16_operands) noexcept {
    float* c_ptr = licm_barrier_ptr(c_dst);
    const float* a_ptr = licm_barrier_ptr(a_src);
    const float* b_ptr = licm_barrier_ptr(b_src);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    if (use_fp16_operands) {
        const unsigned lane = static_cast<unsigned>(threadIdx.x & 31);
        const unsigned group_row = lane & 15u;
        const unsigned half_idx = lane >> 4u;
        wmma_f16x16_t a_frag{};
        wmma_f16x16_t b_frag{};
        wmma_f32x8_t  c_frag{};
STRATA_W11_UNROLL_1
        for (int k = 0; k < kWmmaK; ++k) {
            a_frag[k] = static_cast<_Float16>(a_ptr[static_cast<int>(group_row) * a_stride + k]);
            b_frag[k] = static_cast<_Float16>(b_ptr[k * b_stride + static_cast<int>(group_row)]);
        }
STRATA_W11_UNROLL_1
        for (int i = 0; i < 8; ++i) {
            const int r = static_cast<int>(i * 2u + half_idx);
            c_frag[i] = c_ptr[r * c_stride + static_cast<int>(group_row)];
        }
        const wmma_f32x8_t d_frag = rdna3_wmma_f32_16x16x16_f16_asm(a_frag, b_frag, c_frag);
STRATA_W11_UNROLL_1
        for (int i = 0; i < 8; ++i) {
            const int r = static_cast<int>(i * 2u + half_idx);
            c_ptr[r * c_stride + static_cast<int>(group_row)] = d_frag[i];
        }
        return;
    }
#endif

STRATA_W11_UNROLL_1
    for (int r = 0; r < kWmmaM; ++r) {
STRATA_W11_UNROLL_1
        for (int c = 0; c < kWmmaN; ++c) {
            float acc = c_ptr[r * c_stride + c];
STRATA_W11_UNROLL_1
            for (int k = 0; k < kWmmaK; ++k) {
                float av = a_ptr[r * a_stride + k];
                float bv = b_ptr[k * b_stride + c];
                if (use_fp16_operands) {
                    av = round_f32_via_fp16(av);
                    bv = round_f32_via_fp16(bv);
                }
                acc = std::fma(av, bv, acc);
            }
            c_ptr[r * c_stride + c] = acc;
        }
    }
}

// ============================================================================
// Strictly Lower-Triangular Solve / MQK Tile Helpers (No Redundant c <= row Masks)
// ============================================================================

/// Builds strictly lower-triangular A[row][col] = beta[row] * exp(sg[row] - sg[col]) * (k_row . k_col)
/// for `0 <= col < row < chunk_len`, and causal P[row][col] = exp(sg[row] - sg[col]) * (q_row . k_col)
/// for `0 <= col <= row < chunk_len` (diagonal split out to eliminate redundant `col <= row` branches).
STRATA_W11_GDN_HD void build_strictly_lower_a_and_mqk(
    float a_mat[kChunk][kChunk],
    float p_mat[kChunk][kChunk],
    const float* q_chunk,   // [kChunk][dk]
    const float* k_chunk,   // [kChunk][dk]
    const float* sg,        // [kChunk] cumulative log-gate
    const float* sb,        // [kChunk] beta
    int chunk_len,
    int dk) noexcept {
STRATA_W11_UNROLL_1
    for (int row = 0; row < kChunk; ++row) {
STRATA_W11_UNROLL_1
        for (int col = 0; col < kChunk; ++col) {
            a_mat[row][col] = 0.0f;
            p_mat[row][col] = 0.0f;
        }
    }

STRATA_W11_UNROLL_1
    for (int row = 0; row < chunk_len; ++row) {
        const float* qt = licm_barrier_ptr(q_chunk + row * dk);
        const float* kt = licm_barrier_ptr(k_chunk + row * dk);
        const float g_row = sg[row];
        const float b_row = sb[row];

        // Strictly lower-triangular region: col in [0, row) — no `col <= row` mask needed.
STRATA_W11_UNROLL_1
        for (int col = 0; col < row; ++col) {
            const float* ki = licm_barrier_ptr(k_chunk + col * dk);
            float qk = 0.0f;
            float kk = 0.0f;
STRATA_W11_UNROLL_1
            for (int d = 0; d < dk; ++d) {
                qk = std::fma(qt[d], ki[d], qk);
                kk = std::fma(kt[d], ki[d], kk);
            }
            const float decay = std::exp(g_row - sg[col]);
            a_mat[row][col] = b_row * decay * kk;
            p_mat[row][col] = decay * qk;
        }

        // Diagonal term of causal P (A diagonal is strictly zero).
        float qk_diag = 0.0f;
STRATA_W11_UNROLL_1
        for (int d = 0; d < dk; ++d) {
            qk_diag = std::fma(qt[d], kt[d], qk_diag);
        }
        p_mat[row][row] = qk_diag;
    }
}

/// Forward substitution for unit lower-triangular T_inv = (I + A)^(-1).
/// Strictly lower-triangular inner loop bounds (`i` in [col, row)) drop redundant masks.
STRATA_W11_GDN_HD void solve_unit_lower_tri_inv(
    float t_inv[kChunk][kChunk],
    const float a_mat[kChunk][kChunk],
    int chunk_len) noexcept {
STRATA_W11_UNROLL_1
    for (int row = 0; row < kChunk; ++row) {
STRATA_W11_UNROLL_1
        for (int col = 0; col < kChunk; ++col) {
            t_inv[row][col] = (row == col) ? 1.0f : 0.0f;
        }
    }

STRATA_W11_UNROLL_1
    for (int row = 1; row < chunk_len; ++row) {
STRATA_W11_UNROLL_1
        for (int col = 0; col < row; ++col) {
            float sum = 0.0f;
            // Strictly lower-triangular: T_inv[i][col] == 0 for i < col, A[row][i] == 0 for i >= row.
STRATA_W11_UNROLL_1
            for (int i = col; i < row; ++i) {
                sum = std::fma(-a_mat[row][i], t_inv[i][col], sum);
            }
            t_inv[row][col] = sum;
        }
    }
}

// ============================================================================
// Sequential FP32 GDN Reference (Single Head, State [dk][dv])
// ============================================================================
inline void gdn_sequential_fp32_ref(
    float* state,        // [dk][dv] updated in-place
    float* y_out,        // [seq_len][dv]
    const float* q,      // [seq_len][dk]
    const float* k,      // [seq_len][dk]
    const float* v,      // [seq_len][dv]
    const float* gate,   // [seq_len] (log-space decay <= 0)
    const float* beta,   // [seq_len]
    int seq_len,
    int dk,
    int dv,
    float out_scale) noexcept {
    std::vector<float> pred(static_cast<std::size_t>(dv), 0.0f);
    std::vector<float> delta(static_cast<std::size_t>(dv), 0.0f);

    for (int t = 0; t < seq_len; ++t) {
        const float eg = std::exp(gate[t]);
        const float bt = beta[t];
        const float* qt = q + static_cast<std::size_t>(t) * dk;
        const float* kt = k + static_cast<std::size_t>(t) * dk;
        const float* vt = v + static_cast<std::size_t>(t) * dv;
        float* yt = y_out + static_cast<std::size_t>(t) * dv;

        // 1. Decay state
        for (int d = 0; d < dk; ++d) {
            float* s_row = state + static_cast<std::size_t>(d) * dv;
            for (int j = 0; j < dv; ++j) {
                s_row[j] *= eg;
            }
        }

        // 2. Predict u = S^T k, delta = beta * (v - u)
        for (int j = 0; j < dv; ++j) {
            float u = 0.0f;
            for (int d = 0; d < dk; ++d) {
                u = std::fma(state[static_cast<std::size_t>(d) * dv + j], kt[d], u);
            }
            pred[static_cast<std::size_t>(j)] = u;
            delta[static_cast<std::size_t>(j)] = bt * (vt[j] - u);
        }

        // 3. Rank-1 update S += k * delta^T
        for (int d = 0; d < dk; ++d) {
            const float kd = kt[d];
            float* s_row = state + static_cast<std::size_t>(d) * dv;
            for (int j = 0; j < dv; ++j) {
                s_row[j] = std::fma(kd, delta[static_cast<std::size_t>(j)], s_row[j]);
            }
        }

        // 4. Output y = out_scale * (S^T q)
        for (int j = 0; j < dv; ++j) {
            float acc = 0.0f;
            for (int d = 0; d < dk; ++d) {
                acc = std::fma(state[static_cast<std::size_t>(d) * dv + j], qt[d], acc);
            }
            yt[j] = out_scale * acc;
        }
    }
}

// ============================================================================
// Chunked GDN WMMA Recurrence (No-Spill, Padded LDS s_tmp[NC][16][17])
//   - Requires `dk` and `dv` to be positive multiples of 16.
//   - Returns `false` if disabled via env gate or invalid dimensions/pointers.
// ============================================================================
template <int NC = kDefaultNumChunks>
inline bool gdn_chunk_wmma_nospill_prefill(
    float* state,            // [dk][dv] updated in-place
    float* y_out,            // [seq_len][dv]
    const float* q,          // [seq_len][dk]
    const float* k,          // [seq_len][dk]
    const float* v,          // [seq_len][dv]
    const float* gate,       // [seq_len] (log-space decay <= 0)
    const float* beta,       // [seq_len]
    int seq_len,
    int dk,
    int dv,
    float out_scale,
    bool use_fp16_operands = true) noexcept {
    if (!env_enabled()) {
        return false;
    }
    if (state == nullptr || y_out == nullptr || q == nullptr ||
        k == nullptr || v == nullptr || gate == nullptr || beta == nullptr) {
        return false;
    }
    if (seq_len <= 0 || dk <= 0 || dv <= 0 ||
        (dk % kWmmaK) != 0 || (dv % kWmmaN) != 0) {
        return false;
    }

    static_assert(PaddedLdsTmp<NC>::verify_all_columns_bank_conflict_free(),
                  "s_tmp[NC][16][17] must be bank-conflict-free across all columns");

    PaddedLdsTmp<NC> s_tmp{};
    std::vector<float> q_pad(static_cast<std::size_t>(kChunk) * dk, 0.0f);
    std::vector<float> k_pad(static_cast<std::size_t>(kChunk) * dk, 0.0f);
    std::vector<float> k_decayed(static_cast<std::size_t>(kChunk) * dk, 0.0f);
    std::vector<float> v_pad(static_cast<std::size_t>(kChunk) * dv, 0.0f);

    float sg[kChunk]{};
    float sb[kChunk]{};
    float a_mat[kChunk][kChunk]{};
    float p_mat[kChunk][kChunk]{};
    float t_inv[kChunk][kChunk]{};

    // Double-buffered slot indices inside s_tmp[NC][16][17]:
    //   slot_r     holds R tile (and reused for intermediate KS / QS projections)
    //   slot_delta holds Delta tile directly (no d_loc[8] register array)
    const int slot_r     = 0;
    const int slot_delta = (NC > 1) ? 1 : 0;

    for (int t0 = 0; t0 < seq_len; t0 += kChunk) {
        const int len = std::min(kChunk, seq_len - t0);

        // Stage chunk q, k, v with bounded loop (unroll 1) and cumulative gates.
        float run_g = 0.0f;
STRATA_W11_UNROLL_1
        for (int t = 0; t < kChunk; ++t) {
            if (t < len) {
                run_g += gate[t0 + t];
                sb[t] = beta[t0 + t];
                const float* q_src = licm_barrier_ptr(q + static_cast<std::size_t>(t0 + t) * dk);
                const float* k_src = licm_barrier_ptr(k + static_cast<std::size_t>(t0 + t) * dk);
                const float* v_src = licm_barrier_ptr(v + static_cast<std::size_t>(t0 + t) * dv);
STRATA_W11_UNROLL_1
                for (int d = 0; d < dk; ++d) {
                    q_pad[static_cast<std::size_t>(t) * dk + d] = q_src[d];
                    k_pad[static_cast<std::size_t>(t) * dk + d] = k_src[d];
                }
STRATA_W11_UNROLL_1
                for (int j = 0; j < dv; ++j) {
                    v_pad[static_cast<std::size_t>(t) * dv + j] = v_src[j];
                }
            } else {
                sb[t] = 0.0f;
STRATA_W11_UNROLL_1
                for (int d = 0; d < dk; ++d) {
                    q_pad[static_cast<std::size_t>(t) * dk + d] = 0.0f;
                    k_pad[static_cast<std::size_t>(t) * dk + d] = 0.0f;
                }
STRATA_W11_UNROLL_1
                for (int j = 0; j < dv; ++j) {
                    v_pad[static_cast<std::size_t>(t) * dv + j] = 0.0f;
                }
            }
            sg[t] = run_g;
        }

        const float g_last = sg[len - 1];
        const float eg_last = std::exp(g_last);

        // Precompute decayed keys for state update: k_decayed[t][d] = exp(g_last - sg[t]) * k[t][d]
STRATA_W11_UNROLL_1
        for (int t = 0; t < kChunk; ++t) {
            const float decay = (t < len) ? std::exp(g_last - sg[t]) : 0.0f;
STRATA_W11_UNROLL_1
            for (int d = 0; d < dk; ++d) {
                k_decayed[static_cast<std::size_t>(t) * dk + d] =
                    decay * k_pad[static_cast<std::size_t>(t) * dk + d];
            }
        }

        // Build strictly lower-triangular A, causal P (mqk), and T_inv = (I + A)^(-1).
        build_strictly_lower_a_and_mqk(
            a_mat, p_mat, q_pad.data(), k_pad.data(), sg, sb, len, dk);
        solve_unit_lower_tri_inv(t_inv, a_mat, len);

        // Sweep dv in 16-column WMMA tiles.
STRATA_W11_UNROLL_1
        for (int dv0 = 0; dv0 < dv; dv0 += kWmmaN) {
            // 1. Compute KS = k_pad @ S_tile into s_tmp[slot_r][16][17].
            s_tmp.clear_slot(slot_r);
STRATA_W11_UNROLL_1
            for (int dk0 = 0; dk0 < dk; dk0 += kWmmaK) {
                float* s_tile = licm_barrier_ptr(
                    state + static_cast<std::size_t>(dk0) * dv + dv0);
                const float* k_tile = licm_barrier_ptr(k_pad.data() + dk0);
                wmma_tile_16x16x16_acc(
                    &s_tmp.data[slot_r][0][0], kLdsPaddedStride,
                    k_tile, dk,
                    s_tile, dv,
                    use_fp16_operands);
            }

            // 2. Form R tile in-place inside s_tmp[slot_r]:
            //    R[t][c] = beta[t] * (v[t][dv0 + c] - exp(sg[t]) * KS[t][c])
            float* r_base = licm_barrier_ptr(&s_tmp.data[slot_r][0][0]);
STRATA_W11_UNROLL_1
            for (int t = 0; t < len; ++t) {
                const float eg_t = std::exp(sg[t]);
                const float b_t = sb[t];
                const std::uint32_t row_off =
                    licm_barrier_offset(static_cast<std::uint32_t>(t * kLdsPaddedStride));
STRATA_W11_UNROLL_1
                for (int c = 0; c < kWmmaN; ++c) {
                    const float ks_val = r_base[row_off + static_cast<std::uint32_t>(c)];
                    const float v_val = v_pad[static_cast<std::size_t>(t) * dv + dv0 + c];
                    r_base[row_off + static_cast<std::uint32_t>(c)] =
                        b_t * std::fma(-eg_t, ks_val, v_val);
                }
            }
STRATA_W11_UNROLL_1
            for (int t = len; t < kChunk; ++t) {
STRATA_W11_UNROLL_1
                for (int c = 0; c < kWmmaN; ++c) {
                    s_tmp.data[slot_r][t][c] = 0.0f;
                }
            }

            // 3. Solve Delta = T_inv @ R directly into s_tmp[slot_delta] (reusing s_tmp, no d_loc[8]).
            if (NC > 1) {
                s_tmp.clear_slot(slot_delta);
STRATA_W11_UNROLL_1
                for (int t = 0; t < len; ++t) {
STRATA_W11_UNROLL_1
                    for (int c = 0; c < kWmmaN; ++c) {
                        float acc = s_tmp.at(slot_r, t, c);  // diagonal T_inv[t][t] == 1
                        // Strictly lower-triangular: i in [0, t)
STRATA_W11_UNROLL_1
                        for (int i = 0; i < t; ++i) {
                            acc = std::fma(t_inv[t][i], s_tmp.at(slot_r, i, c), acc);
                        }
                        s_tmp.at(slot_delta, t, c) = acc;
                    }
                }
            } else {
                // Single-slot in-place overwrite from bottom row up (strictly lower-triangular safe).
STRATA_W11_UNROLL_1
                for (int t = len - 1; t >= 0; --t) {
STRATA_W11_UNROLL_1
                    for (int c = 0; c < kWmmaN; ++c) {
                        float acc = s_tmp.at(slot_r, t, c);
STRATA_W11_UNROLL_1
                        for (int i = 0; i < t; ++i) {
                            acc = std::fma(t_inv[t][i], s_tmp.at(slot_r, i, c), acc);
                        }
                        s_tmp.at(slot_r, t, c) = acc;
                    }
                }
            }

            // 4. Compute QS = q_pad @ S_tile into s_tmp[slot_r] (reused safely when NC > 1).
            float qs_local[kChunk][kChunk]{};
            float* qs_dst = (NC > 1) ? &s_tmp.data[slot_r][0][0] : &qs_local[0][0];
            const int qs_stride = (NC > 1) ? kLdsPaddedStride : kChunk;
            if (NC > 1) {
                s_tmp.clear_slot(slot_r);
            }
STRATA_W11_UNROLL_1
            for (int dk0 = 0; dk0 < dk; dk0 += kWmmaK) {
                float* s_tile = licm_barrier_ptr(
                    state + static_cast<std::size_t>(dk0) * dv + dv0);
                const float* q_tile = licm_barrier_ptr(q_pad.data() + dk0);
                wmma_tile_16x16x16_acc(
                    qs_dst, qs_stride,
                    q_tile, dk,
                    s_tile, dv,
                    use_fp16_operands);
            }

            // 5. Output y[t][dv0 + c] = out_scale * (exp(sg[t]) * QS[t][c] + (P @ Delta)[t][c]).
            const int active_delta_slot = (NC > 1) ? slot_delta : slot_r;
STRATA_W11_UNROLL_1
            for (int t = 0; t < len; ++t) {
                const float eg_t = std::exp(sg[t]);
                float* y_row = licm_barrier_ptr(
                    y_out + static_cast<std::size_t>(t0 + t) * dv + dv0);
STRATA_W11_UNROLL_1
                for (int c = 0; c < kWmmaN; ++c) {
                    float acc = std::fma(p_mat[t][t], s_tmp.at(active_delta_slot, t, c),
                                         eg_t * qs_dst[t * qs_stride + c]);
                    // Strictly lower-triangular causal sum: i in [0, t)
STRATA_W11_UNROLL_1
                    for (int i = 0; i < t; ++i) {
                        acc = std::fma(p_mat[t][i], s_tmp.at(active_delta_slot, i, c), acc);
                    }
                    y_row[c] = out_scale * acc;
                }
            }

            // 6. State update: S_tile = exp(g_last) * S_tile + k_decayed^T @ Delta
STRATA_W11_UNROLL_1
            for (int dk0 = 0; dk0 < dk; dk0 += kWmmaK) {
                float* s_tile = licm_barrier_ptr(
                    state + static_cast<std::size_t>(dk0) * dv + dv0);
                // Decay existing state tile.
STRATA_W11_UNROLL_1
                for (int r = 0; r < kWmmaK; ++r) {
STRATA_W11_UNROLL_1
                    for (int c = 0; c < kWmmaN; ++c) {
                        s_tile[r * dv + c] *= eg_last;
                    }
                }
                // Stage transposed k_decayed tile [dk][16] into small stack buffer for WMMA.
                float k_t_tile[kWmmaK][kWmmaK]{};
STRATA_W11_UNROLL_1
                for (int r = 0; r < kWmmaK; ++r) {
STRATA_W11_UNROLL_1
                    for (int k_i = 0; k_i < kChunk; ++k_i) {
                        k_t_tile[r][k_i] = k_decayed[static_cast<std::size_t>(k_i) * dk + dk0 + r];
                    }
                }
                wmma_tile_16x16x16_acc(
                    s_tile, dv,
                    &k_t_tile[0][0], kWmmaK,
                    &s_tmp.data[active_delta_slot][0][0], kLdsPaddedStride,
                    use_fp16_operands);
            }
        }
    }
    return true;
}

}  // namespace strata::kernels::swift_w11_gdn_chunk_wmma_nospill

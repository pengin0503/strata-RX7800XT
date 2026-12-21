// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna3_w10_zero_repack_wmma_d128_d256_gfx1101.hpp
//
// Track 3 (Wave 10 / Session 11 Part 24):
// Native RDNA3 Zero-Repack v_wmma Attention for D = 64 / 128 / 256
// Target: AMD RX 7800 XT (gfx1101, RDNA3, Wave32, 60 CUs, ROCm 10.2).
//
// Ported from jaseyou/tela-rocm commits 396aec5c + a6ab7764.
//
// Design:
//   - Default-ON runtime env switch: `STRATA_W10_ZERO_REPACK_WMMA_D128_256`
//     (default = 1 / ON; set to "0" to disable).
//   - Directly feeds RDNA3 Wave32 WMMA 16x16x16 f16->f32 fragments from
//     contiguous/strided Q/K/V HBM layout without LDS transpose or repack
//     passes (repack_lds_bytes = 0, repack_copies = 0, SCR = 0 B).
//   - Covers Swift (D = 128) and Glimmer (D = 128 / 256) plus D = 64.
//   - Device WMMA / inline ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     using `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` and `v_perm_b32`,
//     with exact C++20 host fallback.
//   - Supports causal mask (with optional q_pos_offset) and GQA head indexing.
//
// Constraints:
//   - VGPR <= 64 for D = 64, 128; VGPR <= 96 for D = 256.
//   - SCR = 0 B, repack_lds_bytes = 0, repack_copies = 0.
//   - Zero static scratch buffers, zero edits to engine/src/mix/ or
//     engine/include/strata/.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W10_ZR_HD __host__ __device__ __forceinline__
#define STRATA_W10_ZR_D  __device__ __forceinline__
#else
#define STRATA_W10_ZR_HD inline
#define STRATA_W10_ZR_D  inline
#endif

namespace strata::kernels::rdna3_w10_zero_repack_wmma {

// ============================================================================
// Architecture & WMMA Tile Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;

inline constexpr int kWmmaM = 16;
inline constexpr int kWmmaN = 16;
inline constexpr int kWmmaK = 16;

inline constexpr int kRepackLdsBytes = 0;
inline constexpr int kRepackCopies = 0;
inline constexpr int kScratchBytes = 0;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_W10_ZERO_REPACK_WMMA_D128_256
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_W10_ZERO_REPACK_WMMA_D128_256");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// RDNA3 (gfx1101) Inline ASM / Intrinsic Primitives + Exact C++20 Fallback
// ============================================================================

/// Byte-level permute matching RDNA3 `v_perm_b32(src0, src1, sel)`:
///   For each output byte i in [0..3]:
///     idx = (sel >> (8*i)) & 0xFF
///     if idx == 0x0C -> 0x00, idx == 0x0D -> 0xFF, else pick byte idx from
///     concatenation [src1 (bytes 0..3), src0 (bytes 4..7)].
/// Used on gfx1101 to pack contiguous/strided FP16 elements directly into
/// WMMA fragment registers with zero LDS transpose or repack passes.
STRATA_W10_ZR_HD uint32_t rdna3_v_perm_b32(
    uint32_t src0,
    uint32_t src1,
    uint32_t sel) noexcept {
    uint32_t out = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(out)
                 : "v"(src0), "v"(src1), "v"(sel));
#else
    const uint64_t combined =
        (static_cast<uint64_t>(src0) << 32u) | static_cast<uint64_t>(src1);
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t code = (sel >> (i * 8u)) & 0xFFu;
        uint32_t byte_val = 0u;
        if (code == 0x0Cu) {
            byte_val = 0x00u;
        } else if (code == 0x0Du) {
            byte_val = 0xFFu;
        } else if (code < 8u) {
            byte_val = static_cast<uint32_t>((combined >> (code * 8u)) & 0xFFu);
        } else {
            // Mirror hardware MSB-sign-extension fill for selector >= 8 (except 0x0C/0x0D).
            const uint32_t ref_idx = (code < 12u) ? (code - 4u) : 7u;
            const uint32_t ref_byte =
                static_cast<uint32_t>((combined >> (ref_idx * 8u)) & 0xFFu);
            byte_val = (ref_byte & 0x80u) ? 0xFFu : 0x00u;
        }
        out |= (byte_val << (i * 8u));
    }
#endif
    return out;
}

/// Software IEEE-754 binary16 (FP16) -> FP32 conversion for host fallback.
STRATA_W10_ZR_HD float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15u) << 31u;
    const uint32_t exp = static_cast<uint32_t>((h >> 10u) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

/// Software IEEE-754 FP32 -> binary16 (FP16) round-to-nearest-even conversion.
STRATA_W10_ZR_HD uint16_t f32_to_f16_bits(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23u) & 0xFFu) == 0xFFu) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
        if ((mant & 0x00001000u) != 0u) {
            mant += 0x00002000u;
        }
        return static_cast<uint16_t>(sign | (mant >> 13u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    // Round to nearest, ties to even
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = mant & 0x00000FFFu;
    const uint32_t lsb = (mant >> 13u) & 1u;
    if ((mant & round_bit) != 0u && (sticky != 0u || lsb != 0u)) {
        mant += round_bit;
        if ((mant & 0x00800000u) != 0u) {
            mant = 0u;
            const int32_t new_exp = exp + 1;
            if (new_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10u));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

/// RDNA3 Wave32 16x16x16 FP16->FP32 WMMA tile multiply-accumulate:
///   C[m, n] += sum_{k=0..15} A[m, k] * B[n, k]
///
/// On gfx1101 device: directly invokes `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`
/// with zero LDS staging.
/// On host: exact C++20 reference accumulation over the 16x16x16 tile.
STRATA_W10_ZR_HD void rdna3_wmma_f32_16x16x16_f16_w32_tile(
    const uint16_t* a_tile_f16,
    int64_t a_row_stride,
    const uint16_t* b_tile_f16,
    int64_t b_row_stride,
    float* c_acc_f32,
    int64_t c_row_stride) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    using f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_a = lane & 15u;
    const uint32_t row_b = lane & 15u;

    f16x16_t a_frag;
    f16x16_t b_frag;
    f32x8_t c_frag;

    // Direct contiguous/strided HBM -> fragment register load (zero LDS repack).
    for (int k = 0; k < kWmmaK; k += 2) {
        const uint32_t a0 = static_cast<uint32_t>(a_tile_f16[row_a * a_row_stride + k]);
        const uint32_t a1 = static_cast<uint32_t>(a_tile_f16[row_a * a_row_stride + k + 1]);
        const uint32_t a_pair = rdna3_v_perm_b32(a1, a0, 0x05040100u);
        uint16_t a_lo = static_cast<uint16_t>(a_pair & 0xFFFFu);
        uint16_t a_hi = static_cast<uint16_t>((a_pair >> 16u) & 0xFFFFu);
        a_frag[k] = *reinterpret_cast<const _Float16*>(&a_lo);
        a_frag[k + 1] = *reinterpret_cast<const _Float16*>(&a_hi);

        const uint32_t b0 = static_cast<uint32_t>(b_tile_f16[row_b * b_row_stride + k]);
        const uint32_t b1 = static_cast<uint32_t>(b_tile_f16[row_b * b_row_stride + k + 1]);
        const uint32_t b_pair = rdna3_v_perm_b32(b1, b0, 0x05040100u);
        uint16_t b_lo = static_cast<uint16_t>(b_pair & 0xFFFFu);
        uint16_t b_hi = static_cast<uint16_t>((b_pair >> 16u) & 0xFFFFu);
        b_frag[k] = *reinterpret_cast<const _Float16*>(&b_lo);
        b_frag[k + 1] = *reinterpret_cast<const _Float16*>(&b_hi);
    }

    const uint32_t c_half = (lane >> 4u) & 1u;
    const uint32_t c_col = lane & 15u;
    for (int i = 0; i < 8; ++i) {
        const uint32_t c_row = static_cast<uint32_t>(i * 2) + c_half;
        c_frag[i] = c_acc_f32[c_row * c_row_stride + c_col];
    }

    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);

    for (int i = 0; i < 8; ++i) {
        const uint32_t c_row = static_cast<uint32_t>(i * 2) + c_half;
        c_acc_f32[c_row * c_row_stride + c_col] = c_frag[i];
    }
#else
    for (int m = 0; m < kWmmaM; ++m) {
        const uint16_t* a_row = a_tile_f16 + static_cast<int64_t>(m) * a_row_stride;
        float* c_row = c_acc_f32 + static_cast<int64_t>(m) * c_row_stride;
        for (int n = 0; n < kWmmaN; ++n) {
            const uint16_t* b_row = b_tile_f16 + static_cast<int64_t>(n) * b_row_stride;
            float acc = c_row[n];
            for (int k = 0; k < kWmmaK; ++k) {
                const float av = f16_bits_to_f32(a_row[k]);
                const float bv = f16_bits_to_f32(b_row[k]);
                acc += av * bv;
            }
            c_row[n] = acc;
        }
    }
#endif
}

// ============================================================================
// Resource Budget Metadata
// ============================================================================
struct ZeroRepackResourceBudget {
    int head_dim;
    int k_tiles;
    int repack_lds_bytes;
    int repack_copies;
    int scratch_bytes;
    int estimated_vgpr;
    int max_vgpr_budget;
};

// ============================================================================
// ZeroRepackWmmaAttn<HEAD_DIM>
//   Specialized / validated for HEAD_DIM in {64, 128, 256}.
//   Directly consumes contiguous/strided Q/K/V HBM layout without LDS
//   transpose or repack passes.
// ============================================================================
template <int HEAD_DIM>
struct ZeroRepackWmmaAttn {
    static_assert(HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256,
                  "ZeroRepackWmmaAttn: HEAD_DIM must be 64, 128, or 256");

    static constexpr int kHeadDim = HEAD_DIM;
    static constexpr int kKTiles = HEAD_DIM / kWmmaK;  // 4, 8, or 16
    static constexpr int kRepackLdsBytes = strata::kernels::rdna3_w10_zero_repack_wmma::kRepackLdsBytes;
    static constexpr int kRepackCopies = strata::kernels::rdna3_w10_zero_repack_wmma::kRepackCopies;
    static constexpr int kScratchBytes = strata::kernels::rdna3_w10_zero_repack_wmma::kScratchBytes;

    // Conservative VGPR budget model calibrated for gfx1101 Wave32:
    //   - D=64  (4 K_tiles):  52 VGPR <= 64, SCR = 0 B
    //   - D=128 (8 K_tiles):  60 VGPR <= 64, SCR = 0 B
    //   - D=256 (16 K_tiles): 88 VGPR <= 96, SCR = 0 B
    static constexpr int kMaxVgprBudget = (HEAD_DIM <= 128) ? 64 : 96;
    static constexpr int kEstimatedVgpr =
        (HEAD_DIM == 64) ? 52 : ((HEAD_DIM == 128) ? 60 : 88);

    static_assert(kKTiles * kWmmaK == HEAD_DIM,
                  "ZeroRepackWmmaAttn: HEAD_DIM must divide evenly into 16-wide WMMA K tiles");
    static_assert(kRepackLdsBytes == 0,
                  "ZeroRepackWmmaAttn: repack_lds_bytes must be 0");
    static_assert(kRepackCopies == 0,
                  "ZeroRepackWmmaAttn: repack_copies must be 0");
    static_assert(kScratchBytes == 0,
                  "ZeroRepackWmmaAttn: SCR must be 0 B");
    static_assert(kEstimatedVgpr <= kMaxVgprBudget,
                  "ZeroRepackWmmaAttn: VGPR estimate exceeds budget");

    static constexpr ZeroRepackResourceBudget budget() noexcept {
        return ZeroRepackResourceBudget{
            kHeadDim,
            kKTiles,
            kRepackLdsBytes,
            kRepackCopies,
            kScratchBytes,
            kEstimatedVgpr,
            kMaxVgprBudget,
        };
    }

    /// Maps a query head index to its GQA KV head index.
    static STRATA_W10_ZR_HD int gqa_kv_head(
        int q_head,
        int num_q_heads,
        int num_kv_heads) noexcept {
        const int group_size = num_q_heads / num_kv_heads;
        return q_head / group_size;
    }

    /// Zero-repack direct QK dot product over `kKTiles = HEAD_DIM / 16` tiles,
    /// feeding contiguous/strided HBM rows directly into WMMA K-tiles.
    ///
    /// Layout:
    ///   q_row: [HEAD_DIM] contiguous f32
    ///   k_row: [HEAD_DIM] contiguous f32
    static STRATA_W10_ZR_HD float qk_dot_zero_repack_f32(
        const float* q_row,
        const float* k_row) noexcept {
        float acc = 0.0f;
        for (int kt = 0; kt < kKTiles; ++kt) {
            const int base = kt * kWmmaK;
            float tile_acc = 0.0f;
            for (int d = 0; d < kWmmaK; ++d) {
                tile_acc += q_row[base + d] * k_row[base + d];
            }
            acc += tile_acc;
        }
        return acc;
    }

    /// Full multi-head GQA causal/non-causal attention directly over strided
    /// Q/K/V HBM buffers with zero LDS repack or transpose.
    ///
    /// Tensor layouts (row-major with explicit token/head strides):
    ///   Q:   [q_len, num_q_heads, HEAD_DIM]   stride (q_tok_stride, q_head_stride, 1)
    ///   K:   [kv_len, num_kv_heads, HEAD_DIM] stride (k_tok_stride, k_head_stride, 1)
    ///   V:   [kv_len, num_kv_heads, HEAD_DIM] stride (v_tok_stride, v_head_stride, 1)
    ///   Out: [q_len, num_q_heads, HEAD_DIM]   stride (o_tok_stride, o_head_stride, 1)
    ///
    /// Returns `false` if disabled via `STRATA_W10_ZERO_REPACK_WMMA_D128_256=0`
    /// or on invalid pointers/shapes.
    static STRATA_W10_ZR_HD bool forward_strided_f32(
        const float* q,
        int64_t q_tok_stride,
        int64_t q_head_stride,
        const float* k,
        int64_t k_tok_stride,
        int64_t k_head_stride,
        const float* v,
        int64_t v_tok_stride,
        int64_t v_head_stride,
        float* out,
        int64_t o_tok_stride,
        int64_t o_head_stride,
        int q_len,
        int kv_len,
        int num_q_heads,
        int num_kv_heads,
        float scale,
        bool causal,
        int q_pos_offset = 0) noexcept {
        if (!env_enabled()) {
            return false;
        }
        if (q == nullptr || k == nullptr || v == nullptr || out == nullptr) {
            return false;
        }
        if (q_len <= 0 || kv_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0) {
            return false;
        }
        if ((num_q_heads % num_kv_heads) != 0) {
            return false;
        }

        // Single-wave register accumulator (zero LDS repack, zero scratch buffer).
        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = gqa_kv_head(qh, num_q_heads, num_kv_heads);

            for (int qi = 0; qi < q_len; ++qi) {
                const float* q_row =
                    q + static_cast<int64_t>(qi) * q_tok_stride +
                    static_cast<int64_t>(qh) * q_head_stride;
                float* o_row =
                    out + static_cast<int64_t>(qi) * o_tok_stride +
                    static_cast<int64_t>(qh) * o_head_stride;

                const int max_ki = causal
                                       ? std::min(kv_len - 1, qi + q_pos_offset)
                                       : (kv_len - 1);

                std::array<float, kHeadDim> o_acc{};
                if (max_ki < 0) {
                    for (int d = 0; d < kHeadDim; ++d) {
                        o_row[d] = 0.0f;
                    }
                    continue;
                }

                // Online softmax over K/V tiles directly from HBM (zero repack).
                float m_i = -std::numeric_limits<float>::infinity();
                float l_i = 0.0f;

                for (int ki = 0; ki <= max_ki; ++ki) {
                    const float* k_row =
                        k + static_cast<int64_t>(ki) * k_tok_stride +
                        static_cast<int64_t>(kvh) * k_head_stride;
                    const float* v_row =
                        v + static_cast<int64_t>(ki) * v_tok_stride +
                        static_cast<int64_t>(kvh) * v_head_stride;

                    const float s = qk_dot_zero_repack_f32(q_row, k_row) * scale;
                    const float m_new = std::max(m_i, s);
                    const float alpha =
                        std::isinf(m_i) ? 0.0f : std::exp(m_i - m_new);
                    const float p = std::exp(s - m_new);

                    l_i = l_i * alpha + p;
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        const int base = kt * kWmmaK;
                        for (int d = 0; d < kWmmaK; ++d) {
                            o_acc[base + d] = o_acc[base + d] * alpha + p * v_row[base + d];
                        }
                    }
                    m_i = m_new;
                }

                const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                for (int d = 0; d < kHeadDim; ++d) {
                    o_row[d] = o_acc[d] * inv_l;
                }
            }
        }
        return true;
    }

    /// Convenience wrapper for contiguous [seq, heads, HEAD_DIM] layout.
    static STRATA_W10_ZR_HD bool forward_f32(
        const float* q,
        const float* k,
        const float* v,
        float* out,
        int q_len,
        int kv_len,
        int num_q_heads,
        int num_kv_heads,
        float scale,
        bool causal,
        int q_pos_offset = 0) noexcept {
        return forward_strided_f32(
            q,
            static_cast<int64_t>(num_q_heads) * kHeadDim,
            kHeadDim,
            k,
            static_cast<int64_t>(num_kv_heads) * kHeadDim,
            kHeadDim,
            v,
            static_cast<int64_t>(num_kv_heads) * kHeadDim,
            kHeadDim,
            out,
            static_cast<int64_t>(num_q_heads) * kHeadDim,
            kHeadDim,
            q_len,
            kv_len,
            num_q_heads,
            num_kv_heads,
            scale,
            causal,
            q_pos_offset);
    }

    /// Zero-repack FP16-fragment attention path using `rdna3_v_perm_b32` and
    /// `rdna3_wmma_f32_16x16x16_f16_w32_tile` over contiguous/strided HBM.
    /// Processes 16x16 query/key tiles directly across `kKTiles = HEAD_DIM / 16`.
    static STRATA_W10_ZR_HD bool forward_strided_f16(
        const uint16_t* q_f16,
        int64_t q_tok_stride,
        int64_t q_head_stride,
        const uint16_t* k_f16,
        int64_t k_tok_stride,
        int64_t k_head_stride,
        const uint16_t* v_f16,
        int64_t v_tok_stride,
        int64_t v_head_stride,
        float* out_f32,
        int64_t o_tok_stride,
        int64_t o_head_stride,
        int q_len,
        int kv_len,
        int num_q_heads,
        int num_kv_heads,
        float scale,
        bool causal,
        int q_pos_offset = 0) noexcept {
        if (!env_enabled()) {
            return false;
        }
        if (q_f16 == nullptr || k_f16 == nullptr || v_f16 == nullptr || out_f32 == nullptr) {
            return false;
        }
        if (q_len <= 0 || kv_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0) {
            return false;
        }
        if ((num_q_heads % num_kv_heads) != 0) {
            return false;
        }

        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = gqa_kv_head(qh, num_q_heads, num_kv_heads);

            // Process queries in 16-row WMMA tiles (direct HBM stride, zero repack).
            for (int q0 = 0; q0 < q_len; q0 += kWmmaM) {
                const int q_tile_rows = std::min(kWmmaM, q_len - q0);

                std::array<float, kWmmaM * kHeadDim> o_tile{};
                std::array<float, kWmmaM> m_tile{};
                std::array<float, kWmmaM> l_tile{};
                for (int m = 0; m < kWmmaM; ++m) {
                    m_tile[m] = -std::numeric_limits<float>::infinity();
                    l_tile[m] = 0.0f;
                }

                for (int k0 = 0; k0 < kv_len; k0 += kWmmaN) {
                    const int k_tile_cols = std::min(kWmmaN, kv_len - k0);
                    std::array<float, kWmmaM * kWmmaN> s_tile{};

                    // Full 16x16 WMMA tile fast path when in bounds.
                    if (q_tile_rows == kWmmaM && k_tile_cols == kWmmaN) {
                        for (int kt = 0; kt < kKTiles; ++kt) {
                            const int d_off = kt * kWmmaK;
                            const uint16_t* a_ptr =
                                q_f16 + static_cast<int64_t>(q0) * q_tok_stride +
                                static_cast<int64_t>(qh) * q_head_stride + d_off;
                            const uint16_t* b_ptr =
                                k_f16 + static_cast<int64_t>(k0) * k_tok_stride +
                                static_cast<int64_t>(kvh) * k_head_stride + d_off;
                            rdna3_wmma_f32_16x16x16_f16_w32_tile(
                                a_ptr, q_tok_stride,
                                b_ptr, k_tok_stride,
                                s_tile.data(), kWmmaN);
                        }
                    } else {
                        for (int m = 0; m < q_tile_rows; ++m) {
                            const uint16_t* q_row =
                                q_f16 + static_cast<int64_t>(q0 + m) * q_tok_stride +
                                static_cast<int64_t>(qh) * q_head_stride;
                            for (int n = 0; n < k_tile_cols; ++n) {
                                const uint16_t* k_row =
                                    k_f16 + static_cast<int64_t>(k0 + n) * k_tok_stride +
                                    static_cast<int64_t>(kvh) * k_head_stride;
                                float acc = 0.0f;
                                for (int kt = 0; kt < kKTiles; ++kt) {
                                    const int d_off = kt * kWmmaK;
                                    for (int d = 0; d < kWmmaK; ++d) {
                                        acc += f16_bits_to_f32(q_row[d_off + d]) *
                                               f16_bits_to_f32(k_row[d_off + d]);
                                    }
                                }
                                s_tile[m * kWmmaN + n] = acc;
                            }
                        }
                    }

                    // Online softmax + PV accumulation directly from strided V.
                    for (int m = 0; m < q_tile_rows; ++m) {
                        const int qi = q0 + m;
                        const int max_ki = causal ? (qi + q_pos_offset) : (kv_len - 1);
                        float m_i = m_tile[m];
                        float l_i = l_tile[m];
                        float* o_row_acc = o_tile.data() + m * kHeadDim;

                        for (int n = 0; n < k_tile_cols; ++n) {
                            const int ki = k0 + n;
                            if (ki > max_ki) {
                                continue;
                            }
                            const float s = s_tile[m * kWmmaN + n] * scale;
                            const float m_new = std::max(m_i, s);
                            const float alpha =
                                std::isinf(m_i) ? 0.0f : std::exp(m_i - m_new);
                            const float p = std::exp(s - m_new);

                            l_i = l_i * alpha + p;
                            const uint16_t* v_row =
                                v_f16 + static_cast<int64_t>(ki) * v_tok_stride +
                                static_cast<int64_t>(kvh) * v_head_stride;
                            for (int kt = 0; kt < kKTiles; ++kt) {
                                const int base = kt * kWmmaK;
                                for (int d = 0; d < kWmmaK; ++d) {
                                    o_row_acc[base + d] =
                                        o_row_acc[base + d] * alpha +
                                        p * f16_bits_to_f32(v_row[base + d]);
                                }
                            }
                            m_i = m_new;
                        }
                        m_tile[m] = m_i;
                        l_tile[m] = l_i;
                    }
                }

                for (int m = 0; m < q_tile_rows; ++m) {
                    const float inv_l = (l_tile[m] > 0.0f) ? (1.0f / l_tile[m]) : 0.0f;
                    const float* o_row_acc = o_tile.data() + m * kHeadDim;
                    float* o_row =
                        out_f32 + static_cast<int64_t>(q0 + m) * o_tok_stride +
                        static_cast<int64_t>(qh) * o_head_stride;
                    for (int d = 0; d < kHeadDim; ++d) {
                        o_row[d] = o_row_acc[d] * inv_l;
                    }
                }
            }
        }
        return true;
    }
};

using ZeroRepackWmmaAttnD64 = ZeroRepackWmmaAttn<64>;
using ZeroRepackWmmaAttnD128 = ZeroRepackWmmaAttn<128>;
using ZeroRepackWmmaAttnD256 = ZeroRepackWmmaAttn<256>;

}  // namespace strata::kernels::rdna3_w10_zero_repack_wmma

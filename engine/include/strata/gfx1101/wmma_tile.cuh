// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: A
// @strata-lane: L8
//
// engine/include/strata/gfx1101/wmma_tile.cuh
// Canonical AMD RDNA3 (gfx1101 / Wave32) 16x16x16 WMMA tile indexing,
// FP32x8->FP16x8 packing, XOR bank-swizzle reuse, and dual-compile WMMA
// execution helpers (HIP GFX11 builtin + clean C++20 host scalar fallback).
#pragma once

#include <array>
#include <bit>
#include <cstdint>

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/quant_cvt.cuh"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

namespace strata::gfx1101::wmma {

// ============================================================================
// WMMA 16x16x16 Tile Constants & Input Dtype
// ============================================================================

inline constexpr int kWmmaM           = 16;
inline constexpr int kWmmaN           = 16;
inline constexpr int kWmmaK           = 16;
inline constexpr int kGfx11FragElems  = 16;
inline constexpr int kAccElemsPerLane = 8;
inline constexpr int kWaveSize        = strata::gfx1101::isa::kWaveSize;

enum class WmmaInputDtype : uint8_t {
    F16  = 0u,
    Bf16 = 1u,
};

// ============================================================================
// 1. Wave32 WMMA C/D Row & Column Mapping
// ============================================================================

/// Row index in the 16x16 WMMA C/D output tile for lane in [0..31] and
/// accumulator element `i` in [0..7].
///   - RDNA3 (gfx11): interleaved `2 * i + (lane >> 4)`
///   - RDNA4 (gfx12): contiguous  `(lane >> 4) * 8 + i`
STRATA_GFX1101_HD constexpr int wmma_d_row(int i, int lane) noexcept {
#if defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    return (lane >> 4) * 8 + i;
#else
    return static_cast<int>(ext_wave4::wmma_v1_acc_coord(static_cast<uint32_t>(lane), static_cast<uint32_t>(i)).m);
#endif
}

/// Column index in the 16x16 WMMA C/D output tile for lane in [0..31].
STRATA_GFX1101_HD constexpr int wmma_d_col(int lane) noexcept {
    return static_cast<int>(ext_wave4::wmma_v1_acc_coord(static_cast<uint32_t>(lane), 0u).n);
}

STRATA_GFX1101_HD constexpr uint32_t wmma_operand_nonk(uint32_t lane) noexcept {
    return ext_wave4::wmma_v1_operand_nonk(lane);
}

STRATA_GFX1101_HD constexpr uint32_t wmma_operand_k_dup_half(uint32_t lane) noexcept {
    return ext_wave4::wmma_v1_operand_k_dup_half(lane);
}

// ============================================================================
// 2. Accumulator Packing (FP32x8 -> FP16x8 RNE)
// ============================================================================

/// Converts 8 FP32 accumulator elements to 8 raw IEEE-754 FP16 bits (RNE).
STRATA_GFX1101_HD void pack_f32x8_to_f16x8(
    const float (&in)[8],
    uint16_t (&out)[8]) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int i = 0; i < 8; ++i) {
        out[i] = strata::gfx1101::cvt::f32_to_f16_rne(in[i]);
    }
}

/// Array-returning overload of `pack_f32x8_to_f16x8`.
STRATA_GFX1101_HD std::array<uint16_t, 8> pack_f32x8_to_f16x8(
    const std::array<float, 8>& in) noexcept {
    std::array<uint16_t, 8> out{};
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int i = 0; i < 8; ++i) {
        out[static_cast<std::size_t>(i)] =
            strata::gfx1101::cvt::f32_to_f16_rne(in[static_cast<std::size_t>(i)]);
    }
    return out;
}

// ============================================================================
// 3. Wave32 LDS XOR Bank-Swizzle (Reused from rdna3_wave32_primitives.hpp)
// ============================================================================

/// Self-inverse DWORD column XOR swizzle across 32 LDS banks (4 B/bank).
STRATA_GFX1101_HD constexpr uint32_t lds_swizzle_col_dw(
    uint32_t row,
    uint32_t col_dw,
    uint32_t bank_mask = strata::common::Gfx1101HardwareSpec::kLdsBanks - 1U) noexcept {
    return strata::common::lds_swizzle_col_dw(row, col_dw, bank_mask);
}

// ============================================================================
// 4. Wave32 16x16x16 WMMA Helper (GFX11 Builtin + Host Scalar Fallback)
// ============================================================================

/// Per-lane Wave32 16x16x16 WMMA step (`D = A * B + C`, FP32 accumulator):
///   - On GFX11 device (`__HIP_DEVICE_COMPILE__ && __GFX11__`): lowers directly
///     to `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` or
///     `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`.
///   - On host / non-GFX11 fallback: computes a clean scalar dot product of the
///     16-element A and B fragments and accumulates into `c_acc`.
template <WmmaInputDtype Dtype = WmmaInputDtype::F16>
STRATA_GFX1101_HD std::array<float, 8> wmma_f32_16x16x16(
    const std::array<uint16_t, 16>& a_frag,
    const std::array<uint16_t, 16>& b_frag,
    const std::array<float, 8>& c_acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    const f32x8_t c_vec = std::bit_cast<f32x8_t>(c_acc);
    if constexpr (Dtype == WmmaInputDtype::F16) {
        using f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
        const f16x16_t a_vec = std::bit_cast<f16x16_t>(a_frag);
        const f16x16_t b_vec = std::bit_cast<f16x16_t>(b_frag);
        const f32x8_t d_vec = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_vec, b_vec, c_vec);
        return std::bit_cast<std::array<float, 8>>(d_vec);
    } else {
        using bf16x16_t = short __attribute__((ext_vector_type(16)));
        const bf16x16_t a_vec = std::bit_cast<bf16x16_t>(a_frag);
        const bf16x16_t b_vec = std::bit_cast<bf16x16_t>(b_frag);
        const f32x8_t d_vec = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_vec, b_vec, c_vec);
        return std::bit_cast<std::array<float, 8>>(d_vec);
    }
#else
    std::array<float, 8> out = c_acc;
    for (std::size_t k = 0u; k < 16u; ++k) {
        float av = 0.0f;
        float bv = 0.0f;
        if constexpr (Dtype == WmmaInputDtype::F16) {
            av = strata::gfx1101::cvt::f16_to_f32(a_frag[k]);
            bv = strata::gfx1101::cvt::f16_to_f32(b_frag[k]);
        } else {
            av = strata::gfx1101::cvt::bf16_to_f32(a_frag[k]);
            bv = strata::gfx1101::cvt::bf16_to_f32(b_frag[k]);
        }
        const float prod = av * bv;
        for (std::size_t i = 0u; i < 8u; ++i) {
            out[i] += prod;
        }
    }
    return out;
#endif
}

/// Full 16x16x16 reference scalar GEMM (`C[m][n] += sum_k A[m][k] * B[k][n]`)
/// for host-side verification and unit tests of FP16 / BF16 WMMA tiles.
template <WmmaInputDtype Dtype = WmmaInputDtype::F16>
STRATA_GFX1101_HD void wmma_f32_16x16x16(
    const uint16_t (&a)[16][16],
    const uint16_t (&b)[16][16],
    float (&c)[16][16]) noexcept {
    for (int m = 0; m < kWmmaM; ++m) {
        for (int n = 0; n < kWmmaN; ++n) {
            float acc = c[m][n];
            for (int k = 0; k < kWmmaK; ++k) {
                const float av = (Dtype == WmmaInputDtype::F16)
                                     ? strata::gfx1101::cvt::f16_to_f32(a[m][k])
                                     : strata::gfx1101::cvt::bf16_to_f32(a[m][k]);
                const float bv = (Dtype == WmmaInputDtype::F16)
                                     ? strata::gfx1101::cvt::f16_to_f32(b[k][n])
                                     : strata::gfx1101::cvt::bf16_to_f32(b[k][n]);
                acc += av * bv;
            }
            c[m][n] = acc;
        }
    }
}

}  // namespace strata::gfx1101::wmma

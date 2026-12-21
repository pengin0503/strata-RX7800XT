// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// dest: engine/src/kernels/cpu/fwht_quant_avx2.hpp
//
// Portable runtime-dispatched AVX2 Fast Walsh-Hadamard Transform (FWHT-128) +
// symmetric INT8 activation quantization with bit-exact scalar fallback.
// Adapted from MistVVK/XeStrata commit 0f29d16ac1a6a1c0fbc31e19fb6039aa6f20359b
// (src/kernels/cpu/iqr_cpu.cpp). No FMA is used inside the FWHT butterfly so
// rounding stays bit-identical to the scalar add/sub/mul reference.

#pragma once

#include <cstdint>

namespace strata::kernels::cpu::track10 {

/// Returns true if the current host CPU supports AVX2 + FMA (and OS XSAVE for YMM).
bool cpu_avx2_ok() noexcept;

/// In-place unnormalized Sylvester-order FWHT over a block of size B (128, 256, or 512).
/// Scalar reference (no SIMD, no FMA).
void fwht_inplace_scalar(float* x, int B) noexcept;

/// Runtime-dispatched FWHT in-place (uses AVX2 when B in {128, 256, 512} and cpu_avx2_ok()).
void fwht_inplace(float* x, int B) noexcept;

/// Scalar reference for block-wise FWHT + INT8 symmetric quantization (group size 128).
/// Throws std::invalid_argument on invalid K/fwht_block, std::runtime_error on non-finite input/output.
void had_quant_act_v2_i8_scalar(const float* x, int64_t ldx, int M, int K, int fwht_block,
                                const float* smooth_inv, const uint8_t* sign_u8,
                                int8_t* q, float* s);

/// Runtime-dispatched FWHT + INT8 symmetric quantization (float32 input).
void had_quant_act_v2_i8(const float* x, int64_t ldx, int M, int K, int fwht_block,
                         const float* smooth_inv, const uint8_t* sign_u8,
                         int8_t* q, float* s);

/// Runtime-dispatched FWHT + INT8 symmetric quantization (bfloat16 input).
void had_quant_act_v2_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block,
                              const float* smooth_inv, const uint8_t* sign_u8,
                              int8_t* q, float* s);

/// Scalar reference for BF16 input (used by unit tests for parity verification).
void had_quant_act_v2_i8_bf16_scalar(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block,
                                     const float* smooth_inv, const uint8_t* sign_u8,
                                     int8_t* q, float* s);

#if (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
/// Explicit AVX2 entrypoints (callers must check cpu_avx2_ok() first).
void fwht_inplace_avx2_direct(float* x, int B) noexcept;
void had_quant_act_v2_i8_avx2_direct(const float* x, int64_t ldx, int M, int K, int fwht_block,
                                     const float* smooth_inv, const uint8_t* sign_u8,
                                     int8_t* q, float* s);
void had_quant_act_v2_i8_bf16_avx2_direct(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block,
                                          const float* smooth_inv, const uint8_t* sign_u8,
                                          int8_t* q, float* s);
#endif

}  // namespace strata::kernels::cpu::track10

// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: A
// @strata-lane: L8
//
// engine/src/kernels/hip/gfx1101_fused_swiglu_q8_quant.cuh
// Track 8: AMD RDNA3 (gfx1101 / RX 7800 XT / Wave32) Fused SwiGLU +
// Register DPP Absmax + Dynamic Q8_1 Activation Quantizer.
//
// Design guarantees:
//   - Zero LDS (__shared__ = 0 B), zero barriers (no s_barrier / __syncthreads),
//     SCR = 0 B per Wave32.
//   - Single-pass fusion: silu(gate) * up -> Wave32 DPP absmax (v_max_f32
//     butterfly across 32 lanes) -> dynamic Q8_1 (int8_t qs[32] + half2(d, s)
//     where s = fp16(d * sum(qs)) via Wave32 DPP int32 sum).
//   - Eliminates the intermediate FP16 global write/read between gate/up and
//     down_proj.
//   - Supports FP16 and BF16 gate/up inputs and any inter_dim % 32 == 0
//     (including Glimmer 19968 and Qwen4 MoE intermediate dimensions).
//   - Strict RDNA3 hygiene: ZERO __builtin_amdgcn_mov_dpp, ZERO v_dot4_i32_i8,
//     ZERO static float* s_scratch. Uses __builtin_amdgcn_update_dpp with
//     bound_ctrl and __builtin_amdgcn_permlanex16 for cross-half-wave (Off=16).
//   - Dual-compile: HIP device kernel under __HIPCC__ + exact C++20 Wave32
//     host emulation for parity testing without a GPU.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_SWIGLU_Q8_HD __host__ __device__ __forceinline__
#define STRATA_SWIGLU_Q8_D  __device__ __forceinline__
#else
#define STRATA_SWIGLU_Q8_HD inline
#define STRATA_SWIGLU_Q8_D  inline
#endif

// Optionally reuse canonical gfx1101 wave32 DPP primitives if available on
// the include path; never modifies engine/include/strata/.
#if __has_include("strata/gfx1101/wave32_dpp.cuh")
#include "strata/gfx1101/wave32_dpp.cuh"
#define STRATA_SWIGLU_Q8_HAS_CANONICAL_DPP 1
#else
#define STRATA_SWIGLU_Q8_HAS_CANONICAL_DPP 0
#endif

#if __has_include("strata/gfx1101/rdna3_external_kernels_adapt.hpp")
#include "strata/gfx1101/rdna3_external_kernels_adapt.hpp"
#endif

namespace strata::gfx1101::swiglu_q8 {

// ============================================================================
// Geometry & Format Constants
// ============================================================================
inline constexpr int         kWaveSize          = 32;
inline constexpr std::size_t kBlockSize         = 32u;
inline constexpr std::size_t kBlockBytes        = 36u;  // 2 (fp16 d) + 2 (fp16 s) + 32 (int8_t qs)
inline constexpr float       kFp16Max           = 65504.0f;
inline constexpr float       kInvQ8Max          = 1.0f / 127.0f;
inline constexpr std::size_t kGlimmerInterDim   = 19968u;
inline constexpr std::size_t kGlimmerBlocks     = kGlimmerInterDim / kBlockSize;  // 624
inline constexpr std::size_t kGlimmerQ8RowBytes = kGlimmerBlocks * kBlockBytes;   // 22464

enum class InputDType : uint8_t {
    FP16 = 0u,
    BF16 = 1u,
};

struct BlockQ8_1 {
    uint16_t d_bits;          // IEEE-754 binary16 scale
    uint16_t s_bits;          // IEEE-754 binary16 d * sum(qs)
    int8_t   qs[kBlockSize];  // symmetric INT8 quantized values in [-127, 127]
};
static_assert(sizeof(BlockQ8_1) == kBlockBytes, "BlockQ8_1 must be exactly 36 bytes");

[[nodiscard]] constexpr std::size_t q8_1_row_bytes(std::size_t inter_dim) noexcept {
    return (inter_dim / kBlockSize) * kBlockBytes;
}

// ============================================================================
// Align-Safe LE Helpers & Sanitizers / IEEE-754 Converters
// ============================================================================
[[nodiscard]] STRATA_SWIGLU_Q8_HD uint16_t read_le_u16(const uint8_t* p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

STRATA_SWIGLU_Q8_HD void write_le_u16(uint8_t* p, uint16_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

/// Branchless FP32 sanitization: maps NaN / +Inf / -Inf -> 0.0f.
[[nodiscard]] STRATA_SWIGLU_Q8_HD float sanitize_f32(float x) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t is_finite_mask =
        ((bits & 0x7F800000u) != 0x7F800000u) ? 0xFFFFFFFFu : 0u;
    bits &= is_finite_mask;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

/// IEEE-754 binary16 -> binary32 with NaN/Inf/-0.0/subnormal safety.
[[nodiscard]] STRATA_SWIGLU_Q8_HD float fp16_to_fp32_safe(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = static_cast<uint32_t>((h >> 10u) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);

    if (exp == 0x1Fu) {
        return 0.0f;
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return 0.0f;
        }
        // 2^-24 = 5.960464477539063e-08f (exact in binary32)
        constexpr float kSubnormalScale = 5.9604644775390625e-08f;
        const float val = static_cast<float>(mant) * kSubnormalScale;
        return (sign != 0u) ? -val : val;
    }
    const uint32_t f32_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return sanitize_f32(out);
}

/// IEEE-754 binary32 -> binary16 using round-to-nearest-even (RNE) with
/// NaN/Inf -> 0 and overflow clamped to +/- kFp16Max (0x7BFF / 0xFBFF).
[[nodiscard]] STRATA_SWIGLU_Q8_HD uint16_t fp32_to_fp16_rne_safe(float f) noexcept {
    f = sanitize_f32(f);
    if (f == 0.0f) {
        return 0u;
    }
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127;
    uint32_t       mant = bits & 0x007FFFFFu;

    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (exp < -25) {
        return 0u;
    }
    if (exp < -14) {
        mant |= 0x00800000u;
        const uint32_t shift    = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t half     = 1u << (shift - 1u);
        const uint32_t rem      = mant & rem_mask;
        uint32_t       sub      = mant >> shift;
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        if (sub == 0u) {
            return 0u;
        }
        if (sub >= 0x0400u) {
            return static_cast<uint16_t>(sign | 0x0400u);
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
    }

    const uint32_t rem   = mant & 0x1FFFu;
    uint32_t       hmant = mant >> 13u;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u) != 0u)) {
        ++hmant;
    }
    int32_t hexp = exp + 15;
    if (hmant >= 0x0400u) {
        hmant = 0u;
        ++hexp;
    }
    if (hexp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(hexp) << 10u) |
                                 static_cast<uint16_t>(hmant));
}

/// BF16 -> FP32 with NaN/Inf sanitization.
[[nodiscard]] STRATA_SWIGLU_Q8_HD float bf16_to_fp32_safe(uint16_t b) noexcept {
    const uint32_t f32_bits = static_cast<uint32_t>(b) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return sanitize_f32(out);
}

/// FP32 -> BF16 using RNE with NaN/Inf -> 0.
[[nodiscard]] STRATA_SWIGLU_Q8_HD uint16_t fp32_to_bf16_rne_safe(float f) noexcept {
    f = sanitize_f32(f);
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t lsb = (bits >> 16u) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16u);
}

template <InputDType Dtype>
[[nodiscard]] STRATA_SWIGLU_Q8_HD float load_input_to_f32(uint16_t raw) noexcept {
    if constexpr (Dtype == InputDType::FP16) {
        return fp16_to_fp32_safe(raw);
    } else {
        return bf16_to_fp32_safe(raw);
    }
}

// ============================================================================
// Overflow-Safe SiLU & SwiGLU Activation
// ============================================================================

/// Numerically stable SiLU(x) = x * sigmoid(x) for all finite FP32 inputs.
/// Avoids expf(-x) overflow when x is strongly negative.
[[nodiscard]] STRATA_SWIGLU_Q8_HD float silu_f32(float x) noexcept {
    x = sanitize_f32(x);
    if (x >= 0.0f) {
#if defined(__HIP_DEVICE_COMPILE__)
        const float e = expf(-x);
#else
        const float e = std::exp(-x);
#endif
        return sanitize_f32(x / (1.0f + e));
    }
    if (x < -88.0f) {
        return 0.0f;
    }
#if defined(__HIP_DEVICE_COMPILE__)
    const float e = expf(x);
#else
    const float e = std::exp(x);
#endif
    return sanitize_f32((x * e) / (1.0f + e));
}

[[nodiscard]] STRATA_SWIGLU_Q8_HD float swiglu_f32(float gate, float up) noexcept {
    return sanitize_f32(silu_f32(gate) * sanitize_f32(up));
}

[[nodiscard]] STRATA_SWIGLU_Q8_HD float swiglu_clamped_f32(float gate, float up, float limit) noexcept {
#if !defined(__HIP_DEVICE_COMPILE__) && __has_include("strata/gfx1101/rdna3_external_kernels_adapt.hpp")
    return sanitize_f32(strata::gfx1101::ext_kernels::clamped_swiglu_f32(
        sanitize_f32(gate), sanitize_f32(up), limit));
#else
    const float g_clamped = (gate > limit) ? limit : gate;
    const float u_clamped = (up < -limit) ? -limit : ((up > limit) ? limit : up);
    return sanitize_f32(silu_f32(g_clamped) * u_clamped);
#endif
}

// ============================================================================
// Zero-LDS Wave32 DPP Butterfly Primitives (Offset in {1, 2, 4, 8, 16})
// ============================================================================
namespace detail {

template <int Off, bool BoundCtrl = false>
STRATA_SWIGLU_Q8_HD uint32_t dpp_xor_b32(uint32_t v, uint32_t old_val = 0u) noexcept {
    static_assert(Off == 1 || Off == 2 || Off == 4 || Off == 8 || Off == 16,
                  "dpp_xor_b32<Off> requires Off in {1, 2, 4, 8, 16}");
#if STRATA_SWIGLU_Q8_HAS_CANONICAL_DPP
    return strata::gfx1101::wave32::dpp_xor_b32<Off, BoundCtrl>(v, old_val);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (Off == 16) {
        return __builtin_amdgcn_permlanex16(
            old_val, v, 0x76543210u, 0xfedcba98u, false, BoundCtrl);
    } else {
        // DPP16 row_xmask (0x160 | Off), row_mask=0xF, bank_mask=0xF.
        return static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
            static_cast<int>(old_val),
            static_cast<int>(v),
            0x160 | Off,
            0xF,
            0xF,
            BoundCtrl));
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    (void)old_val;
    return static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), Off, kWaveSize));
#else
    (void)old_val;
    return v;
#endif
}

template <int Off, bool BoundCtrl = false>
STRATA_SWIGLU_Q8_HD float dpp_xor_f32(float v, float old_val = 0.0f) noexcept {
    return std::bit_cast<float>(
        dpp_xor_b32<Off, BoundCtrl>(std::bit_cast<uint32_t>(v),
                                    std::bit_cast<uint32_t>(old_val)));
}

[[nodiscard]] STRATA_SWIGLU_Q8_HD int32_t round_to_q8_int(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const long r = lroundf(x);
#else
    const long r = std::lround(x);
#endif
    return static_cast<int32_t>((r < -127L) ? -127L : ((r > 127L) ? 127L : r));
}

}  // namespace detail

/// Zero-LDS Wave32 DPP absmax/max reduction via 5-stage butterfly
/// (row_xmask:1 -> 2 -> 4 -> 8 -> permlanex16) using v_max_f32 / fmaxf.
STRATA_SWIGLU_Q8_HD float wave32_dpp_max_f32(float v) noexcept {
#if STRATA_SWIGLU_Q8_HAS_CANONICAL_DPP && defined(__HIP_DEVICE_COMPILE__)
    return strata::gfx1101::wave32::reduce_max_f32<
        strata::gfx1101::wave32::ReduceOrder::Asc>(v);
#elif defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, detail::dpp_xor_f32<1>(v, v));
    v = fmaxf(v, detail::dpp_xor_f32<2>(v, v));
    v = fmaxf(v, detail::dpp_xor_f32<4>(v, v));
    v = fmaxf(v, detail::dpp_xor_f32<8>(v, v));
    v = fmaxf(v, detail::dpp_xor_f32<16>(v, v));
    return v;
#else
    return v;
#endif
}

/// Zero-LDS Wave32 DPP integer sum reduction via 5-stage butterfly
/// (row_xmask:1 -> 2 -> 4 -> 8 -> permlanex16).
STRATA_SWIGLU_Q8_HD int32_t wave32_dpp_sum_i32(int32_t v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    v += static_cast<int32_t>(detail::dpp_xor_b32<1, true>(static_cast<uint32_t>(v), 0u));
    v += static_cast<int32_t>(detail::dpp_xor_b32<2, true>(static_cast<uint32_t>(v), 0u));
    v += static_cast<int32_t>(detail::dpp_xor_b32<4, true>(static_cast<uint32_t>(v), 0u));
    v += static_cast<int32_t>(detail::dpp_xor_b32<8, true>(static_cast<uint32_t>(v), 0u));
    v += static_cast<int32_t>(detail::dpp_xor_b32<16, true>(static_cast<uint32_t>(v), 0u));
    return v;
#else
    return v;
#endif
}

/// Zero-LDS Wave32 DPP FP32 sum reduction via 5-stage butterfly.
STRATA_SWIGLU_Q8_HD float wave32_dpp_sum_f32(float v) noexcept {
#if STRATA_SWIGLU_Q8_HAS_CANONICAL_DPP && defined(__HIP_DEVICE_COMPILE__)
    return strata::gfx1101::wave32::reduce_sum_f32<
        kWaveSize, strata::gfx1101::wave32::ReduceOrder::Asc>(v);
#elif defined(__HIP_DEVICE_COMPILE__)
    v += detail::dpp_xor_f32<1, true>(v, 0.0f);
    v += detail::dpp_xor_f32<2, true>(v, 0.0f);
    v += detail::dpp_xor_f32<4, true>(v, 0.0f);
    v += detail::dpp_xor_f32<8, true>(v, 0.0f);
    v += detail::dpp_xor_f32<16, true>(v, 0.0f);
    return v;
#else
    return v;
#endif
}

/// Exact host emulation of the 5-stage Wave32 DPP max butterfly.
[[nodiscard]] inline std::array<float, kWaveSize> wave32_dpp_max_f32_emulated(
    const std::array<float, kWaveSize>& lanes) noexcept {
    std::array<float, kWaveSize> cur = lanes;
    constexpr int kOffsets[5] = {1, 2, 4, 8, 16};
    for (int off : kOffsets) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const std::size_t idx     = static_cast<std::size_t>(lane);
            const std::size_t partner = static_cast<std::size_t>(lane ^ off);
            next[idx] = (cur[partner] > cur[idx]) ? cur[partner] : cur[idx];
        }
        cur = next;
    }
    return cur;
}

/// Exact host emulation of the 5-stage Wave32 DPP int32 sum butterfly.
[[nodiscard]] inline std::array<int32_t, kWaveSize> wave32_dpp_sum_i32_emulated(
    const std::array<int32_t, kWaveSize>& lanes) noexcept {
    std::array<int32_t, kWaveSize> cur = lanes;
    constexpr int kOffsets[5] = {1, 2, 4, 8, 16};
    for (int off : kOffsets) {
        std::array<int32_t, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const std::size_t idx     = static_cast<std::size_t>(lane);
            const std::size_t partner = static_cast<std::size_t>(lane ^ off);
            next[idx] = cur[idx] + cur[partner];
        }
        cur = next;
    }
    return cur;
}

// ============================================================================
// Single-Pass Fused Wave32 Device Kernel (ZERO LDS, ZERO Barrier, SCR = 0 B)
// ============================================================================
#if defined(__HIPCC__)

/// One Wave32 processes one 32-element Q8_1 block per grid-stride iteration.
/// Layout:
///   gate, up: [rows, inter_dim] contiguous FP16 or BF16 (as uint16_t bits)
///   dst_q8_1: [rows, inter_dim / 32] contiguous 36-byte BlockQ8_1 records
///             where bytes [0..1] = fp16(d), [2..3] = fp16(d * sum(qs)),
///             [4..35] = int8_t qs[32].
template <InputDType Dtype>
__global__ void fused_swiglu_q8_1_wave32_kernel(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint8_t* __restrict__ dst_q8_1,
    std::size_t total_blocks) {
    const std::size_t global_lane =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t lane = threadIdx.x & 31u;
    const std::size_t wave_idx = global_lane >> 5u;
    const std::size_t total_waves =
        (static_cast<std::size_t>(gridDim.x) * blockDim.x) >> 5u;

    for (std::size_t blk = wave_idx; blk < total_blocks; blk += total_waves) {
        const std::size_t elem_idx = (blk << 5u) + lane;

        // 1. Load gate + up (FP16/BF16) and compute fused SwiGLU in VGPRs.
        const float g = load_input_to_f32<Dtype>(gate[elem_idx]);
        const float u = load_input_to_f32<Dtype>(up[elem_idx]);
        const float y = swiglu_f32(g, u);

        // 2. Wave32 zero-LDS DPP absmax reduction (v_max_f32 butterfly).
        const float amax = wave32_dpp_max_f32(fabsf(y));

        // 3. Dynamic Q8_1 scale (clamped to kFp16Max, RNE-rounded to FP16).
        const float    d_raw  = fminf(amax * kInvQ8Max, kFp16Max);
        const uint16_t d_bits = fp32_to_fp16_rne_safe(d_raw);
        const float    d_q    = fp16_to_fp32_safe(d_bits);
        const float    inv_d  = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;

        // 4. Quantize to symmetric INT8 [-127, 127].
        const int32_t q = detail::round_to_q8_int(y * inv_d);

        // 5. Wave32 zero-LDS DPP sum of quantized lanes for half2(d, s).
        const int32_t sum_qs = wave32_dpp_sum_i32(q);

        // 6. Store qs[lane] and (lane 0) half2(d, s) directly to Q8_1 block.
        uint8_t* dst_blk = dst_q8_1 + blk * kBlockBytes;
        dst_blk[4u + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
        if (lane == 0u) {
            const uint16_t s_bits =
                fp32_to_fp16_rne_safe(d_q * static_cast<float>(sum_qs));
            const uint32_t half2_ds =
                static_cast<uint32_t>(d_bits) | (static_cast<uint32_t>(s_bits) << 16u);
            std::memcpy(dst_blk, &half2_ds, sizeof(half2_ds));
        }
    }
}

/// Host launcher for the zero-LDS, zero-barrier Wave32 kernel.
template <InputDType Dtype>
inline hipError_t launch_fused_swiglu_q8_1_wave32(
    const uint16_t* gate,
    const uint16_t* up,
    uint8_t* dst_q8_1,
    std::size_t rows,
    std::size_t inter_dim,
    hipStream_t stream = nullptr) {
    if (rows == 0u || inter_dim == 0u || (inter_dim % kBlockSize) != 0u) {
        return hipErrorInvalidValue;
    }
    if (gate == nullptr || up == nullptr || dst_q8_1 == nullptr) {
        return hipErrorInvalidDevicePointer;
    }
    const std::size_t total_blocks = rows * (inter_dim / kBlockSize);
    constexpr unsigned int kWavesPerBlock = 4u;  // 128 threads = 4 independent Wave32s
    constexpr unsigned int kThreadsPerBlock = kWavesPerBlock * static_cast<unsigned int>(kWaveSize);
    const std::size_t grid_blocks = (total_blocks + kWavesPerBlock - 1u) / kWavesPerBlock;
    fused_swiglu_q8_1_wave32_kernel<Dtype><<<
        static_cast<unsigned int>(grid_blocks), kThreadsPerBlock, 0u, stream>>>(
        gate, up, dst_q8_1, total_blocks);
    return hipGetLastError();
}

#endif  // defined(__HIPCC__)

// ============================================================================
// Exact Host Wave32 Emulation Path (for C++20 Host Parity Verification)
// ============================================================================
template <InputDType Dtype>
[[nodiscard]] inline bool fused_swiglu_q8_1_host_wave32(
    std::span<const uint16_t> gate_bits,
    std::span<const uint16_t> up_bits,
    std::span<uint8_t> dst_bytes,
    std::size_t rows,
    std::size_t inter_dim) noexcept {
    if (rows == 0u || inter_dim == 0u || (inter_dim % kBlockSize) != 0u) {
        return false;
    }
    const std::size_t total_elems  = rows * inter_dim;
    const std::size_t total_blocks = total_elems / kBlockSize;
    if (gate_bits.size() < total_elems || up_bits.size() < total_elems ||
        dst_bytes.size() < total_blocks * kBlockBytes) {
        return false;
    }

    for (std::size_t blk = 0u; blk < total_blocks; ++blk) {
        const std::size_t base = blk * kBlockSize;

        std::array<float, kWaveSize> y_lanes{};
        std::array<float, kWaveSize> abs_lanes{};
        for (std::size_t lane = 0u; lane < kBlockSize; ++lane) {
            const float g = load_input_to_f32<Dtype>(gate_bits[base + lane]);
            const float u = load_input_to_f32<Dtype>(up_bits[base + lane]);
            const float y = swiglu_f32(g, u);
            y_lanes[lane]   = y;
            abs_lanes[lane] = std::fabs(y);
        }

        const auto amax_lanes = wave32_dpp_max_f32_emulated(abs_lanes);
        const float amax      = amax_lanes[0];
        const float d_raw     = std::min(amax * kInvQ8Max, kFp16Max);
        const uint16_t d_bits = fp32_to_fp16_rne_safe(d_raw);
        const float d_q       = fp16_to_fp32_safe(d_bits);
        const float inv_d     = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;

        std::array<int32_t, kWaveSize> q_lanes{};
        for (std::size_t lane = 0u; lane < kBlockSize; ++lane) {
            q_lanes[lane] = detail::round_to_q8_int(y_lanes[lane] * inv_d);
        }

        const auto sum_lanes  = wave32_dpp_sum_i32_emulated(q_lanes);
        const int32_t sum_qs  = sum_lanes[0];
        const uint16_t s_bits = fp32_to_fp16_rne_safe(d_q * static_cast<float>(sum_qs));

        uint8_t* dst_blk = dst_bytes.data() + blk * kBlockBytes;
        write_le_u16(dst_blk, d_bits);
        write_le_u16(dst_blk + 2u, s_bits);
        for (std::size_t lane = 0u; lane < kBlockSize; ++lane) {
            dst_blk[4u + lane] = static_cast<uint8_t>(static_cast<int8_t>(q_lanes[lane]));
        }
    }
    return true;
}

}  // namespace strata::gfx1101::swiglu_q8

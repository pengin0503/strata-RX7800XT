// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_moe_q81_parity_w4_gfx1101.hpp
//
// Track 2 (Session 11 Part 18 — 10-Parallel Wave 4, Swift Decode MoE):
// Opt-in RX 7800 XT (gfx1101 / Wave32 / 60 CUs) dual-mode Q8_1::ds.y parity
// epilogue and fused moe_gu -> q8_1 -> moe_down small-active-expert tile-ring
// descriptor & launch planner.
//
// Verified Q8_1::ds.y convention across the repository:
//   - iq_kernels_lds_fused.cuh:589 (native_gu_fused_n64_kernel) stores raw
//     activation sum(xi) via `if (lane == 0) y->ds = q8_1_ds(d, sum);`.
//   - iq_kernels_lds_fused.cuh:796 (native_gu_fused_kernel) stores raw
//     activation sum(xi) via `if (lane == 0) y->ds = q8_1_ds(d, sum);`.
//   - hip_unsloth_dp4a.cu:641 stores raw activation sum(xi) via
//     `if (lane == 0) y->ds = hip_q8_1_ds(d, sum);`.
//   - hip_unsloth_dp4a.cu:141 (HipSplitK45Base::apply_dsy) consumes
//     `__high2float(bi->ds)` directly as the min term sumf_m, while
//     HipSplitK45Base::apply (line 124) computes d8 * sum(qs) via dp4a.
//   - q8_1_finite.hpp:47 clamps both d and sum to kHalfMax (65504.0f) before
//     converting to IEEE-754 binary16.
//
// Targets:
//   - Close Part 17 Track 1's Q8_1::ds.y parity caveat via dual-mode epilogue:
//       * Q81SumMode::kRawXi    -> ds.y = q8_1_finite(sum(xi))     [bit-exact vs iq_kernels_lds_fused.cuh]
//       * Q81SumMode::kScaledQs -> ds.y = q8_1_finite(d * sum(qs)) [classic Q8_1, |sum(xi) - d*sum(qs)| <= 16.0*d]
//   - Wave32 register-only __shfl_xor reduction (0 B LDS, SCR = 0 B).
//   - Fused moe_gu -> q8_1 -> moe_down small-active-expert (K_active <= 8,
//     inter_dim <= 2048) tile-ring descriptor & launch planner eliminating
//     redundant intermediate HBM write-back.
//
// Guarded by STRATA_SWIFT_MOE_Q81_PARITY_W4=0|1 (default 0 / OFF).
//
// Hard invariants (RX 7800 XT / gfx1101):
//   - Zero raw v_dot4_i32_i8 inline ASM.
//   - Zero static float* s_scratch.
//   - Zero hipMalloc during HIP-Graph capture.
//   - 0 B extra LDS (kLdsBytes == 0), SCR = 0 B (kScratchBytes == 0).
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_W4_HD __host__ __device__ __forceinline__
#define STRATA_W4_D  __device__ __forceinline__
#else
#define STRATA_W4_HD inline
#define STRATA_W4_D  inline
#endif

namespace strata::kernels::swift_moe_q81_w4 {

// ---------------------------------------------------------------------------
// Hardware & format constants (RX 7800 XT / gfx1101 / Wave32 / 60 CUs)
// ---------------------------------------------------------------------------
inline constexpr int         kWaveSize              = 32;
inline constexpr int         kCuCountGfx1101        = 60;
inline constexpr std::size_t kQ81BlockSize          = 32u;
inline constexpr std::size_t kQ81BlockBytes         = 36u;   // half2 ds (4 B) + int8_t qs[32] (32 B)
inline constexpr float       kHalfMax               = 65504.0f;
inline constexpr double      kQ81SumBoundFactor     = 16.0;  // 32 * 0.5 * d for non-saturated rounding
inline constexpr int         kLdsBytes              = 0;
inline constexpr int         kScratchBytes          = 0;
inline constexpr int         kMaxActiveExpertsFused = 8;
inline constexpr int         kMaxFusedInterDim      = 2048;
inline constexpr int         kDefaultBlockThreads   = 256;   // 8 Wave32s per CTA
inline constexpr std::size_t kRingAlignBytes        = 128u;  // RDNA3 cacheline / MALL line alignment

static_assert(kWaveSize == 32, "gfx1101 Wave32 required");
static_assert(kQ81BlockSize == 32u, "Q8_1 block size must be 32");
static_assert(kQ81BlockBytes == 36u, "Q8_1 block size in bytes must be 36");
static_assert(kLdsBytes == 0, "Zero extra LDS required");
static_assert(kScratchBytes == 0, "SCR = 0 B required");
static_assert(kMaxActiveExpertsFused == 8, "Fused tile-ring max K_active is 8");
static_assert(kMaxFusedInterDim == 2048, "Fused tile-ring max inter_dim is 2048");

// ---------------------------------------------------------------------------
// Dual-mode Q8_1::ds.y convention selector
// ---------------------------------------------------------------------------
enum class Q81SumMode : uint8_t {
    // Raw activation sum(xi), clamped to [-65504, 65504] then RNE to FP16.
    // Matches iq_kernels_lds_fused.cuh (lines 589, 796) and hip_unsloth_dp4a.cu (line 641).
    kRawXi = 0,
    // Scaled quantized sum d * sum(qs), clamped to [-65504, 65504] then RNE to FP16.
    // Matches classic Q8_1 / Part 17 Track 1. For non-saturated blocks,
    // |sum(xi) - d * sum(qs)| <= 16.0 * d.
    kScaledQs = 1,
};

// 36-byte Q8_1 block matching `half2 ds` (little-endian: low=d, high=s) + `int8_t qs[32]`.
struct alignas(4) BlockQ8_1W4 {
    uint16_t d_bits;                 // IEEE-754 binary16 scale d = amax / 127.0f
    uint16_t s_bits;                 // IEEE-754 binary16 ds.y (raw sum(xi) or d * sum(qs))
    int8_t   qs[kQ81BlockSize];      // symmetric INT8 codes in [-127, 127]
};
static_assert(sizeof(BlockQ8_1W4) == kQ81BlockBytes, "BlockQ8_1W4 must be exactly 36 bytes");
static_assert(offsetof(BlockQ8_1W4, d_bits) == 0u, "d_bits must be at offset 0");
static_assert(offsetof(BlockQ8_1W4, s_bits) == 2u, "s_bits must be at offset 2");
static_assert(offsetof(BlockQ8_1W4, qs) == 4u, "qs must be at offset 4");

// ---------------------------------------------------------------------------
// Opt-in runtime env flag: STRATA_SWIFT_MOE_Q81_PARITY_W4=0|1 (default 0 / OFF)
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool env_enabled_value(const char* v) noexcept {
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

[[nodiscard]] inline bool swift_moe_q81_parity_w4_enabled() noexcept {
    return env_enabled_value(std::getenv("STRATA_SWIFT_MOE_Q81_PARITY_W4"));
}

// ---------------------------------------------------------------------------
// Portable IEEE-754 binary16 conversion (round-to-nearest-even)
// ---------------------------------------------------------------------------
[[nodiscard]] STRATA_W4_HD uint16_t f32_to_f16_bits(float v) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    const __half h = __float2half_rn(v);
    uint16_t bits = 0u;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;

    // NaN / Inf
    if (absx >= 0x7f800000u) {
        if (absx > 0x7f800000u) {
            return static_cast<uint16_t>(sign | 0x7e00u);  // canonical qNaN
        }
        return static_cast<uint16_t>(sign | 0x7c00u);      // +/- Inf
    }
    // Overflow to +/- Inf (half max finite is 65504.0f; threshold 65520.0f rounds to Inf)
    if (absx >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    // Subnormal or underflow to zero
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = (absx >> 23);
        const uint32_t mant = (absx & 0x007fffffu) | 0x00800000u;
        const uint32_t shift = 113u - exp;  // in [1, 24]
        const uint32_t base = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        uint32_t res = base;
        if (rem > half || (rem == half && (base & 1u) != 0u)) {
            res += 1u;
        }
        return static_cast<uint16_t>(sign | res);
    }
    // Normalized half with round-to-nearest-even
    const uint32_t exp = ((absx >> 23) - 127u + 15u);
    const uint32_t mant = (absx & 0x007fffffu);
    uint32_t res = (exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) {
        res += 1u;
    }
    return static_cast<uint16_t>(sign | res);
#endif
}

[[nodiscard]] STRATA_W4_HD float f16_bits_to_f32(uint16_t h) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    __half hv;
    __builtin_memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
#else
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        uint32_t m = mant;
        uint32_t e = 113u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03ffu;
        return std::bit_cast<float>(sign | (e << 23) | (m << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

// Matches engine/include/strata/kernels/q8_1_finite.hpp: finite clamp preserving NaN.
[[nodiscard]] STRATA_W4_HD float q8_1_finite_w4(float v) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v;
#else
    return std::fabs(v) > kHalfMax ? std::copysign(kHalfMax, v) : v;
#endif
}

// Matches engine/include/strata/kernels/q8_1_finite.hpp: q8_1_quant.
[[nodiscard]] STRATA_W4_HD int8_t q8_1_quant_w4(float xi, float d, float amax) noexcept {
    if (amax == 0.0f || !(d > 0.0f) || !std::isfinite(d)) {
        return static_cast<int8_t>(0);
    }
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    const float q = roundf(xi / d);
#else
    const float q = std::round(xi / d);
#endif
    if (!std::isfinite(q)) {
        return static_cast<int8_t>(0);
    }
    return static_cast<int8_t>(q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q));
}

// SwiGLU activation: silu(gate) * up = (gate / (1 + exp(-gate))) * up.
[[nodiscard]] STRATA_W4_HD float silu_mul_w4(float gate, float up) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    const float s = gate / (1.0f + __expf(-gate));
    return s * up;
#else
    const float s = gate / (1.0f + std::exp(-gate));
    return s * up;
#endif
}

// ---------------------------------------------------------------------------
// 1. Wave32 register-only dual-mode Q8_1::ds.y epilogue (0 B LDS, SCR = 0 B)
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)

STRATA_W4_D float wave32_shfl_xor_max_f32(float v) noexcept {
    v = fmaxf(v, __shfl_xor(v, 16, kWaveSize));
    v = fmaxf(v, __shfl_xor(v, 8,  kWaveSize));
    v = fmaxf(v, __shfl_xor(v, 4,  kWaveSize));
    v = fmaxf(v, __shfl_xor(v, 2,  kWaveSize));
    v = fmaxf(v, __shfl_xor(v, 1,  kWaveSize));
    return v;
}

STRATA_W4_D float wave32_shfl_xor_sum_f32(float v) noexcept {
    v += __shfl_xor(v, 16, kWaveSize);
    v += __shfl_xor(v, 8,  kWaveSize);
    v += __shfl_xor(v, 4,  kWaveSize);
    v += __shfl_xor(v, 2,  kWaveSize);
    v += __shfl_xor(v, 1,  kWaveSize);
    return v;
}

STRATA_W4_D int32_t wave32_shfl_xor_sum_i32(int32_t v) noexcept {
    v += __shfl_xor(v, 16, kWaveSize);
    v += __shfl_xor(v, 8,  kWaveSize);
    v += __shfl_xor(v, 4,  kWaveSize);
    v += __shfl_xor(v, 2,  kWaveSize);
    v += __shfl_xor(v, 1,  kWaveSize);
    return v;
}

// Register-only Wave32 dual-mode epilogue (0 B LDS, SCR = 0 B, 0 barriers).
// Each lane (0..31) supplies its own (gate, up) register values; outputs one 36 B Q8_1 block.
template <Q81SumMode Mode>
STRATA_W4_D void swiglu_q81_epilogue_w4_w32(
    float gate,
    float up,
    BlockQ8_1W4* __restrict__ out_block,
    int lane) noexcept {
    const float xi = silu_mul_w4(gate, up);
    const float amax = wave32_shfl_xor_max_f32(fabsf(xi));
    const float d = q8_1_finite_w4(amax / 127.0f);
    const int8_t q = q8_1_quant_w4(xi, d, amax);
    out_block->qs[lane] = q;

    if constexpr (Mode == Q81SumMode::kRawXi) {
        const float sum_xi = wave32_shfl_xor_sum_f32(xi);
        if (lane == 0) {
            out_block->d_bits = f32_to_f16_bits(d);
            out_block->s_bits = f32_to_f16_bits(q8_1_finite_w4(sum_xi));
        }
    } else {
        const int32_t qsum = wave32_shfl_xor_sum_i32(static_cast<int32_t>(q));
        if (lane == 0) {
            const float s = q8_1_finite_w4(static_cast<float>(qsum) * d);
            out_block->d_bits = f32_to_f16_bits(d);
            out_block->s_bits = f32_to_f16_bits(s);
        }
    }
}

template <Q81SumMode Mode>
__global__ __launch_bounds__(kDefaultBlockThreads) void swiglu_q81_epilogue_w4_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    BlockQ8_1W4* __restrict__ out_blocks,
    int n_blocks) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWaveSize - 1);
    const int warp = tid >> 5;
    const int blk = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;
    if (blk >= n_blocks) return;
    const std::size_t idx = static_cast<std::size_t>(blk) * kQ81BlockSize + static_cast<std::size_t>(lane);
    swiglu_q81_epilogue_w4_w32<Mode>(gate[idx], up[idx], out_blocks + blk, lane);
}

#endif  // defined(__HIPCC__)

// ---------------------------------------------------------------------------
// Host Wave32 butterfly emulation (exact reduction tree: offsets 16, 8, 4, 2, 1)
// ---------------------------------------------------------------------------
[[nodiscard]] inline float wave32_butterfly_max_f32_host(
    const std::array<float, kQ81BlockSize>& in) noexcept {
    std::array<float, kQ81BlockSize> cur = in;
    for (std::size_t off = 16u; off >= 1u; off >>= 1) {
        std::array<float, kQ81BlockSize> next{};
        for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
            next[lane] = std::fmax(cur[lane], cur[lane ^ off]);
        }
        cur = next;
    }
    return cur[0];
}

[[nodiscard]] inline float wave32_butterfly_sum_f32_host(
    const std::array<float, kQ81BlockSize>& in) noexcept {
    std::array<float, kQ81BlockSize> cur = in;
    for (std::size_t off = 16u; off >= 1u; off >>= 1) {
        std::array<float, kQ81BlockSize> next{};
        for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
            next[lane] = cur[lane] + cur[lane ^ off];
        }
        cur = next;
    }
    return cur[0];
}

[[nodiscard]] inline int32_t wave32_butterfly_sum_i32_host(
    const std::array<int32_t, kQ81BlockSize>& in) noexcept {
    std::array<int32_t, kQ81BlockSize> cur = in;
    for (std::size_t off = 16u; off >= 1u; off >>= 1) {
        std::array<int32_t, kQ81BlockSize> next{};
        for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
            next[lane] = cur[lane] + cur[lane ^ off];
        }
        cur = next;
    }
    return cur[0];
}

template <Q81SumMode Mode>
inline void quantize_q81_block_w4_host(
    const float* xi_in,
    BlockQ8_1W4* out_block) noexcept {
    std::array<float, kQ81BlockSize> xi{};
    std::array<float, kQ81BlockSize> amax_arr{};
    for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
        xi[lane] = xi_in[lane];
        amax_arr[lane] = std::fabs(xi[lane]);
    }
    const float amax = wave32_butterfly_max_f32_host(amax_arr);
    const float d = q8_1_finite_w4(amax / 127.0f);

    std::array<int32_t, kQ81BlockSize> qs_i32{};
    for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
        const int8_t q = q8_1_quant_w4(xi[lane], d, amax);
        out_block->qs[lane] = q;
        qs_i32[lane] = static_cast<int32_t>(q);
    }

    float s_f32 = 0.0f;
    if constexpr (Mode == Q81SumMode::kRawXi) {
        s_f32 = q8_1_finite_w4(wave32_butterfly_sum_f32_host(xi));
    } else {
        const int32_t qsum = wave32_butterfly_sum_i32_host(qs_i32);
        s_f32 = q8_1_finite_w4(static_cast<float>(qsum) * d);
    }
    out_block->d_bits = f32_to_f16_bits(d);
    out_block->s_bits = f32_to_f16_bits(s_f32);
}

template <Q81SumMode Mode>
inline void swiglu_q81_epilogue_w4_host(
    const float* gate,
    const float* up,
    BlockQ8_1W4* out_blocks,
    std::size_t n_blocks) noexcept {
    for (std::size_t blk = 0; blk < n_blocks; ++blk) {
        const std::size_t base = blk * kQ81BlockSize;
        std::array<float, kQ81BlockSize> xi{};
        for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
            xi[lane] = silu_mul_w4(gate[base + lane], up[base + lane]);
        }
        quantize_q81_block_w4_host<Mode>(xi.data(), out_blocks + blk);
    }
}

// Reference matching iq_kernels_lds_fused.cuh (lines 582-589, 789-796):
//   ds.y = q8_1_finite(wave32_reduce_sum_f32(xi))
inline void iq_kernels_lds_fused_ref_host(
    const float* xi_in,
    BlockQ8_1W4* out_block) noexcept {
    quantize_q81_block_w4_host<Q81SumMode::kRawXi>(xi_in, out_block);
}

// ---------------------------------------------------------------------------
// Error bound verification: |sum(xi) - d * sum(qs)| <= 16.0 * d (non-saturated)
// ---------------------------------------------------------------------------
struct Q81SumBoundCheck {
    double sum_xi;
    double scaled_qsum;
    double d_exact;
    double abs_diff;
    double bound_16d;
    bool   saturated;
    bool   within_bound;
};

[[nodiscard]] inline Q81SumBoundCheck verify_q81_sum_error_bound(
    const float* xi_in,
    const BlockQ8_1W4& blk_scaled) noexcept {
    double sum_xi = 0.0;
    double amax = 0.0;
    for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
        const double v = static_cast<double>(xi_in[lane]);
        sum_xi += v;
        const double av = std::fabs(v);
        if (av > amax) amax = av;
    }
    const double raw_d = amax / 127.0;
    const bool saturated = !std::isfinite(raw_d) || (raw_d > static_cast<double>(kHalfMax));
    const double d_exact = saturated ? static_cast<double>(kHalfMax) : raw_d;

    int32_t qsum = 0;
    for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
        qsum += static_cast<int32_t>(blk_scaled.qs[lane]);
    }
    const double scaled_qsum = d_exact * static_cast<double>(qsum);
    const double abs_diff = std::fabs(sum_xi - scaled_qsum);
    const double bound_16d = kQ81SumBoundFactor * d_exact;
    // Allow tiny FP64/FP32 rounding slack (1e-5 * max(1, bound_16d)) for non-saturated blocks.
    const double eps = 1e-5 * (bound_16d > 1.0 ? bound_16d : 1.0);
    const bool within_bound = (!saturated) && (abs_diff <= bound_16d + eps);
    return Q81SumBoundCheck{sum_xi, scaled_qsum, d_exact, abs_diff, bound_16d, saturated, within_bound};
}

// ---------------------------------------------------------------------------
// 2. Fused moe_gu -> q8_1 -> moe_down small-active-expert tile-ring planner
//    Eligible when K_active <= 8 and inter_dim <= 2048 (0 B extra LDS, SCR=0 B)
// ---------------------------------------------------------------------------
struct TileRingDescriptor {
    int         k_active;
    int         inter_dim;
    int         n_embd;
    int         q81_blocks_per_expert;
    std::size_t q81_bytes_per_expert;
    std::size_t ring_slot_stride_bytes;
    std::size_t total_ring_bytes;
    std::size_t eliminated_hbm_rw_bytes;
    int         tile_ring_slots;
    int         block_threads;
    int         grid_x;
    int         grid_y;
    int         extra_lds_bytes;
    int         scratch_bytes;
    Q81SumMode  sum_mode;
    bool        eligible;
    const char* reject_reason;
};

[[nodiscard]] inline std::size_t align_up_bytes(std::size_t v, std::size_t align) noexcept {
    if (align <= 1u) return v;
    const std::size_t rem = v % align;
    return rem == 0u ? v : (v + (align - rem));
}

// Plans a HIP-Graph-safe, zero-allocation fused moe_gu -> q8_1 -> moe_down tile ring.
// Zero hipMalloc, zero static scratch, zero extra LDS (kLdsBytes == 0).
[[nodiscard]] inline TileRingDescriptor plan_fused_tile_ring(
    int k_active,
    int inter_dim,
    int n_embd,
    Q81SumMode sum_mode = Q81SumMode::kRawXi) noexcept {
    TileRingDescriptor d{};
    d.k_active        = k_active;
    d.inter_dim       = inter_dim;
    d.n_embd          = n_embd;
    d.block_threads   = kDefaultBlockThreads;
    d.extra_lds_bytes = kLdsBytes;
    d.scratch_bytes   = kScratchBytes;
    d.sum_mode        = sum_mode;
    d.eligible        = false;
    d.reject_reason   = nullptr;

    if (k_active <= 0 || k_active > kMaxActiveExpertsFused) {
        d.reject_reason = "k_active out of fused range [1, 8]";
        return d;
    }
    if (inter_dim <= 0 || inter_dim > kMaxFusedInterDim || (inter_dim % static_cast<int>(kQ81BlockSize)) != 0) {
        d.reject_reason = "inter_dim must be a multiple of 32 in [32, 2048]";
        return d;
    }
    if (n_embd <= 0 || (n_embd & 3) != 0) {
        d.reject_reason = "n_embd must be a positive multiple of 4";
        return d;
    }

    const int blocks_per_exp = inter_dim / static_cast<int>(kQ81BlockSize);
    const std::size_t q81_bytes = static_cast<std::size_t>(blocks_per_exp) * kQ81BlockBytes;
    const std::size_t slot_stride = align_up_bytes(q81_bytes, kRingAlignBytes);
    const std::size_t total_ring = static_cast<std::size_t>(k_active) * slot_stride;

    // Redundant intermediate HBM traffic eliminated by fusing moe_gu -> q8_1 -> moe_down:
    //   1) Gate + Up FP32 write-back & re-read: 2 * k_active * inter_dim * 4 B * 2 (R+W)
    //   2) Standalone intermediate Q8_1 write-back & re-read: k_active * q81_bytes * 2 (R+W)
    const std::size_t gate_up_rw =
        2u * static_cast<std::size_t>(k_active) * static_cast<std::size_t>(inter_dim) * sizeof(float) * 2u;
    const std::size_t q81_rw = 2u * static_cast<std::size_t>(k_active) * q81_bytes;

    d.q81_blocks_per_expert   = blocks_per_exp;
    d.q81_bytes_per_expert    = q81_bytes;
    d.ring_slot_stride_bytes  = slot_stride;
    d.total_ring_bytes        = total_ring;
    d.eliminated_hbm_rw_bytes = gate_up_rw + q81_rw;
    d.tile_ring_slots         = k_active;

    // Launch geometry: 1 Wave32 per Q8_1 block along X, active experts along Y.
    // 256 threads/CTA = 8 Wave32s/CTA -> ceil(blocks_per_exp / 8) CTAs on X.
    constexpr int kWarpsPerCta = kDefaultBlockThreads / kWaveSize;
    d.grid_x = (blocks_per_exp + kWarpsPerCta - 1) / kWarpsPerCta;
    d.grid_y = k_active;
    d.eligible = true;
    return d;
}

[[nodiscard]] inline std::size_t ring_slot_offset_bytes(
    const TileRingDescriptor& desc,
    int slot) noexcept {
    if (!desc.eligible || slot < 0 || slot >= desc.tile_ring_slots) {
        return 0u;
    }
    return static_cast<std::size_t>(slot) * desc.ring_slot_stride_bytes;
}

}  // namespace strata::kernels::swift_moe_q81_w4

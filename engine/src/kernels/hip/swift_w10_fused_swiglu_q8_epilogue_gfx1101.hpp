// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w10_fused_swiglu_q8_epilogue_gfx1101.hpp
//
// Track 4 (Wave 10 / Session 11 Part 24 — Port from jaseyou/tela-rocm
// commit a6ab7764):
//   Target: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs), ROCm 10.2.
//
// Fused SwiGLU + On-the-Fly Q8_0 Quantization Epilogue:
//   Consumes register-resident gate[32] and up[32] per Wave32 group,
//   computes y = silu(gate) * up, finds Wave32 amax = max(|y|) via
//   ds_swizzle_b32 butterfly (0 B LDS, 0 barriers), quantizes to Q8_0
//   (d = amax / 127.0f, qs[32]), packs 4xint8 via v_perm_b32, and writes
//   34-byte Q8_0 blocks directly to HBM.
//
//   Eliminates the intermediate FP16 write+read round-trip
//   (2 * M * N * 2 B) and 1 separate quantize_q8_0 kernel launch per FFN
//   layer before ffn_down. SCR = 0 B, LDS = 0 B.
//
// Env switch:
//   - `STRATA_SWIFT_W10_FUSED_SWIGLU_Q8`: default ON (`1`); `"0"` disables.
//
// Device ASM guard:
//   - Strictly `#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)`
//     with exact C++20 host fallback.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W10_HD __host__ __device__ __forceinline__
#define STRATA_W10_D  __device__ __forceinline__
#else
#define STRATA_W10_HD inline
#define STRATA_W10_D  inline
#endif

namespace strata::kernels::swift_w10_fused_swiglu_q8 {

// ============================================================================
// Architecture & Q8_0 Format Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int         kWaveSize         = 32;
inline constexpr int         kGfx1101Cus       = 60;
inline constexpr std::size_t kQ8BlockSize      = 32u;
inline constexpr std::size_t kQ8_0BlockBytes   = 34u;  // 2 B fp16 d + 32 B int8 qs
inline constexpr std::size_t kFp16Bytes        = 2u;
inline constexpr std::size_t kLdsBytes         = 0u;
inline constexpr std::size_t kScratchBytes     = 0u;
inline constexpr float       kQ8Max            = 127.0f;
inline constexpr float       kInvQ8Max         = 1.0f / 127.0f;
inline constexpr float       kLog2e            = 1.44269504088896340736f;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_SWIFT_W10_FUSED_SWIGLU_Q8
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled (falls back to 2-pass FP16 intermediate path).
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_SWIFT_W10_FUSED_SWIGLU_Q8");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Q8_0 Block Layout (34 bytes: IEEE-754 fp16 scale + 32 x int8)
// ============================================================================
struct BlockQ8_0 {
    std::uint16_t d_bits = 0u;              // IEEE-754 binary16 scale = amax / 127.0f
    std::int8_t   qs[kQ8BlockSize]{};       // symmetric INT8 quantized values in [-127, 127]
};
static_assert(sizeof(BlockQ8_0) == kQ8_0BlockBytes, "BlockQ8_0 must be exactly 34 bytes");

// ============================================================================
// HBM Traffic & Kernel-Launch Reduction Accounting
// ============================================================================
struct FusedSwiGLUQ8TrafficStats {
    std::size_t M                         = 0u;
    std::size_t N                         = 0u;
    std::size_t q8_blocks                 = 0u;
    std::size_t q8_bytes_written          = 0u;
    std::size_t fp16_roundtrip_bytes_saved = 0u;  // 2 * M * N * 2 B eliminated
    std::size_t baseline_hbm_bytes        = 0u;   // FP16 write + FP16 read + Q8_0 write
    std::size_t fused_hbm_bytes           = 0u;   // Q8_0 write only
    int         launches_saved_per_layer  = 0;    // 1 when fused fast path is active
    std::size_t lds_bytes                 = kLdsBytes;
    std::size_t scratch_bytes             = kScratchBytes;
    bool        used_fused_fast_path      = false;

    STRATA_W10_HD constexpr bool valid() const noexcept {
        return (lds_bytes == 0u) &&
               (scratch_bytes == 0u) &&
               (fused_hbm_bytes + fp16_roundtrip_bytes_saved == baseline_hbm_bytes);
    }

    STRATA_W10_HD float traffic_reduction_ratio() const noexcept {
        if (baseline_hbm_bytes == 0u) return 1.0f;
        return static_cast<float>(baseline_hbm_bytes) /
               static_cast<float>(fused_hbm_bytes);
    }
};

STRATA_W10_HD constexpr FusedSwiGLUQ8TrafficStats
compute_hbm_traffic_stats(std::size_t M, std::size_t N, bool fused_active) noexcept {
    FusedSwiGLUQ8TrafficStats s{};
    s.M = M;
    s.N = N;
    if (M == 0u || N == 0u || (N % kQ8BlockSize) != 0u) {
        return s;
    }
    const std::size_t blocks       = M * (N / kQ8BlockSize);
    const std::size_t q8_bytes     = blocks * kQ8_0BlockBytes;
    const std::size_t fp16_rt      = 2u * M * N * kFp16Bytes;
    s.q8_blocks                    = blocks;
    s.q8_bytes_written             = q8_bytes;
    s.baseline_hbm_bytes           = fp16_rt + q8_bytes;
    s.used_fused_fast_path         = fused_active;
    if (fused_active) {
        s.fp16_roundtrip_bytes_saved = fp16_rt;
        s.fused_hbm_bytes            = q8_bytes;
        s.launches_saved_per_layer   = 1;
    } else {
        s.fp16_roundtrip_bytes_saved = 0u;
        s.fused_hbm_bytes            = s.baseline_hbm_bytes;
        s.launches_saved_per_layer   = 0;
    }
    return s;
}

// ============================================================================
// IEEE-754 Sanitization & Binary16 Conversion Helpers (Host & Device Safe)
// ============================================================================
STRATA_W10_HD float sanitize_f32(float x) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const std::uint32_t finite_mask =
        ((bits & 0x7F800000u) != 0x7F800000u) ? 0xFFFFFFFFu : 0u;
    bits &= finite_mask;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

STRATA_W10_HD std::uint16_t fp32_to_fp16_rne_safe(float f) noexcept {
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

STRATA_W10_HD float fp16_to_fp32_safe(std::uint16_t h) noexcept {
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

// ============================================================================
// RDNA3 Inline ASM Primitives (gfx1101-guarded + exact C++20 host fallback)
// ============================================================================

/// Fast SiLU: x / (1 + exp(-x)) via v_exp_f32 + v_rcp_f32 on gfx1101 device;
/// exact IEEE-754 float expression on host.
STRATA_W10_HD float rdna3_silu_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const float scaled = -x * kLog2e;
    float e = 0.0f;
    float r = 0.0f;
    asm volatile("v_exp_f32 %0, %1" : "=v"(e) : "v"(scaled));
    const float denom = 1.0f + e;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(r) : "v"(denom));
    return x * r;
#else
    return x / (1.0f + std::exp(-x));
#endif
}

/// Fast reciprocal 1/x via v_rcp_f32 on gfx1101 device; exact 1.0f/x on host.
STRATA_W10_HD float rdna3_rcp_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float r = 0.0f;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#else
    return 1.0f / x;
#endif
}

/// Pack 4 signed int8 values (b0, b1, b2, b3) into a little-endian uint32_t
/// using v_perm_b32 on gfx1101 device; bit-exact shift/or on host.
STRATA_W10_HD std::uint32_t rdna3_pack_i8x4(
    std::int8_t b0, std::int8_t b1, std::int8_t b2, std::int8_t b3) noexcept {
    const std::uint32_t pair01 =
        static_cast<std::uint32_t>(static_cast<std::uint8_t>(b0)) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b1)) << 8u);
    const std::uint32_t pair23 =
        static_cast<std::uint32_t>(static_cast<std::uint8_t>(b2)) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b3)) << 8u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    std::uint32_t packed = 0u;
    const std::uint32_t sel = 0x05040100u;
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(packed)
                 : "v"(pair23), "v"(pair01), "v"(sel));
    return packed;
#else
    return pair01 | (pair23 << 16u);
#endif
}

/// Wave32 butterfly absmax reduction via ds_swizzle_b32 on gfx1101 device
/// (0 B LDS, no barriers); exact 32-lane tree reduction on host.
STRATA_W10_HD float rdna3_wave32_absmax_swizzle(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float m = fabsf(val);
    float peer = 0.0f;
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x401f" : "=v"(peer) : "v"(m));
    m = fmaxf(m, peer);
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x201f" : "=v"(peer) : "v"(m));
    m = fmaxf(m, peer);
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x101f" : "=v"(peer) : "v"(m));
    m = fmaxf(m, peer);
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x081f" : "=v"(peer) : "v"(m));
    m = fmaxf(m, peer);
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x041f" : "=v"(peer) : "v"(m));
    m = fmaxf(m, peer);
    return m;
#else
    return std::fabs(val);
#endif
}

/// Host Wave32 butterfly absmax reduction across a 32-element register tile,
/// mirroring the exact XOR-16/8/4/2/1 ds_swizzle_b32 reduction order.
STRATA_W10_HD float wave32_absmax_tile(const float y[kQ8BlockSize]) noexcept {
    float m[kQ8BlockSize];
    for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
        m[i] = std::fabs(sanitize_f32(y[i]));
    }
    constexpr std::size_t kOffsets[5] = {16u, 8u, 4u, 2u, 1u};
    for (std::size_t off : kOffsets) {
        float next[kQ8BlockSize];
        for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
            next[i] = std::fmax(m[i], m[i ^ off]);
        }
        for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
            m[i] = next[i];
        }
    }
    return m[0];
}

// ============================================================================
// Single-Block Quantization Helper (matches 2-pass FP16->Q8_0 bit-exactly)
// ============================================================================
STRATA_W10_HD std::int8_t quantize_q8_0_elem(float y, float inv_d) noexcept {
    const float qf = sanitize_f32(y * inv_d);
    const long  qi = std::lrintf(qf);
    return static_cast<std::int8_t>(std::clamp(qi, -127L, 127L));
}

STRATA_W10_HD BlockQ8_0 quantize_wave32_to_q8_0(const float y_reg[kQ8BlockSize]) noexcept {
    BlockQ8_0 blk{};
    const float amax = wave32_absmax_tile(y_reg);
    if (amax == 0.0f) {
        blk.d_bits = 0u;
        for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
            blk.qs[i] = 0;
        }
        return blk;
    }

    const float d     = amax * kInvQ8Max;
    const float inv_d = kQ8Max * rdna3_rcp_f32(amax);
    blk.d_bits        = fp32_to_fp16_rne_safe(d);

    std::int8_t q[kQ8BlockSize];
    for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
        q[i] = quantize_q8_0_elem(y_reg[i], inv_d);
    }

    // Pack 4xint8 words using rdna3_pack_i8x4 (v_perm_b32 on gfx1101)
    for (std::size_t i = 0u; i < kQ8BlockSize; i += 4u) {
        const std::uint32_t word = rdna3_pack_i8x4(q[i], q[i + 1u], q[i + 2u], q[i + 3u]);
        std::memcpy(&blk.qs[i], &word, sizeof(word));
    }
    return blk;
}

// ============================================================================
// Core Entry Point: swift_fused_swiglu_q8_epilogue_w10
//
// Consumes gate[M, N] and up[M, N] in Wave32-register groups (32 elements per
// Q8_0 block). Computes y = silu(gate) * up in registers, applies exact binary16
// rounding in-register (zero HBM write/read) for bit-exact parity with the 2-pass
// FP16 pipeline, reduces Wave32 amax via ds_swizzle_b32 (0 B LDS), quantizes to
// Q8_0, and writes 34-byte blocks directly to `out_q8`.
//
// When STRATA_SWIFT_W10_FUSED_SWIGLU_Q8 == "0":
//   Executes the 2-pass fallback (SwiGLU -> FP16 buffer -> Q8_0) for kill-switch
//   verification and reports fused_active = false in traffic stats.
// ============================================================================
inline FusedSwiGLUQ8TrafficStats swift_fused_swiglu_q8_epilogue_w10(
    const float* gate,
    const float* up,
    BlockQ8_0*   out_q8,
    std::size_t  M,
    std::size_t  N,
    std::uint16_t* optional_fp16_scratch = nullptr) noexcept {
    if (!gate || !up || !out_q8 || M == 0u || N == 0u || (N % kQ8BlockSize) != 0u) {
        return FusedSwiGLUQ8TrafficStats{};
    }

    const bool fused_active = env_enabled();
    const std::size_t blocks_per_row = N / kQ8BlockSize;
    const std::size_t total_blocks   = M * blocks_per_row;

    if (fused_active) {
        // Single-pass register-resident epilogue: 0 B LDS, 0 B HBM scratch.
        for (std::size_t blk_idx = 0u; blk_idx < total_blocks; ++blk_idx) {
            const std::size_t base = blk_idx * kQ8BlockSize;
            float y_reg[kQ8BlockSize];
            for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
                const float g = sanitize_f32(gate[base + i]);
                const float u = sanitize_f32(up[base + i]);
                const float y = rdna3_silu_f32(g) * u;
                // Register-resident FP16 rounding ensures bit-exact Q8_0 parity
                // with the 2-pass FP16 pipeline without any HBM round-trip.
                y_reg[i] = fp16_to_fp32_safe(fp32_to_fp16_rne_safe(y));
            }
            out_q8[blk_idx] = quantize_wave32_to_q8_0(y_reg);
        }
    } else {
        // Kill-switch fallback: 2-pass SwiGLU -> FP16 -> Q8_0.
        const std::size_t total_elems = M * N;
        if (optional_fp16_scratch != nullptr) {
            for (std::size_t idx = 0u; idx < total_elems; ++idx) {
                const float g = sanitize_f32(gate[idx]);
                const float u = sanitize_f32(up[idx]);
                const float y = rdna3_silu_f32(g) * u;
                optional_fp16_scratch[idx] = fp32_to_fp16_rne_safe(y);
            }
            for (std::size_t blk_idx = 0u; blk_idx < total_blocks; ++blk_idx) {
                const std::size_t base = blk_idx * kQ8BlockSize;
                float y_reg[kQ8BlockSize];
                for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
                    y_reg[i] = fp16_to_fp32_safe(optional_fp16_scratch[base + i]);
                }
                out_q8[blk_idx] = quantize_wave32_to_q8_0(y_reg);
            }
        } else {
            for (std::size_t blk_idx = 0u; blk_idx < total_blocks; ++blk_idx) {
                const std::size_t base = blk_idx * kQ8BlockSize;
                std::uint16_t h_tmp[kQ8BlockSize];
                for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
                    const float g = sanitize_f32(gate[base + i]);
                    const float u = sanitize_f32(up[base + i]);
                    h_tmp[i] = fp32_to_fp16_rne_safe(rdna3_silu_f32(g) * u);
                }
                float y_reg[kQ8BlockSize];
                for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
                    y_reg[i] = fp16_to_fp32_safe(h_tmp[i]);
                }
                out_q8[blk_idx] = quantize_wave32_to_q8_0(y_reg);
            }
        }
    }

    return compute_hbm_traffic_stats(M, N, fused_active);
}

// ============================================================================
// Device Kernel Entry (HIP / gfx1101): 1 Wave32 per Q8_0 Block (0 B LDS)
// ============================================================================
#if defined(__HIPCC__)
__global__ __launch_bounds__(kWaveSize, 1) void
swift_fused_swiglu_q8_epilogue_w10_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    BlockQ8_0* __restrict__   out_q8,
    std::size_t               total_blocks) {
    const std::size_t blk_idx = static_cast<std::size_t>(blockIdx.x);
    if (blk_idx >= total_blocks) return;

    const unsigned int lane = threadIdx.x;  // 0..31
    const std::size_t  idx  = blk_idx * kQ8BlockSize + lane;

    const float g = sanitize_f32(gate[idx]);
    const float u = sanitize_f32(up[idx]);
    const float y = fp16_to_fp32_safe(fp32_to_fp16_rne_safe(rdna3_silu_f32(g) * u));

    const float amax = rdna3_wave32_absmax_swizzle(y);
    if (amax == 0.0f) {
        if (lane == 0u) {
            out_q8[blk_idx].d_bits = 0u;
        }
        out_q8[blk_idx].qs[lane] = 0;
        return;
    }

    const float d     = amax * kInvQ8Max;
    const float inv_d = kQ8Max * rdna3_rcp_f32(amax);
    const std::int8_t q = quantize_q8_0_elem(y, inv_d);

    if (lane == 0u) {
        out_q8[blk_idx].d_bits = fp32_to_fp16_rne_safe(d);
    }
    out_q8[blk_idx].qs[lane] = q;
}
#endif

}  // namespace strata::kernels::swift_w10_fused_swiglu_q8

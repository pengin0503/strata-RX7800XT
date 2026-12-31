// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_moe_decode_w3_gfx1101.hpp
//
// Track 1 (Session 11 Part 17 — Swift & Glimmer ONLY):
// Opt-in RX 7800 XT (gfx1101 / Wave32) fused MoE decode epilogues:
//   1. swiglu_q81_epilogue_w32:
//      Wave32 register-only fused silu(gate) * up -> Q8_1 (36 B block:
//      half2 ds(d, s) + int8_t qs[32], d = amax / 127.0f, s = sum(qs) * d)
//      using Wave32 __shfl_xor max/sum reductions (0 B LDS, SCR = 0 B).
//      Eliminates intermediate Gate/Up global store+load + separate quantize
//      launch across 40 MoE layers.
//   2. moe_down_vec4_scatter_w3_kernel:
//      cn = 1..6 register-cached float4 coalesced weighted-accumulate
//      epilogue for moe_down (0 B extra LDS, SCR = 0 B, exact FP32).
//
// Guarded by STRATA_SWIFT_MOE_DEC_W3=0|1 (default 0 / OFF).
//
// Hard invariants (RX 7800 XT / gfx1101):
//   - Zero raw v_dot4_i32_i8 inline ASM.
//   - Zero static float* s_scratch.
//   - Zero hipMalloc during HIP-Graph capture.
//   - 0 B extra LDS (kLdsBytes == 0), SCR = 0 B (kScratchBytes == 0).
//   - STRATA_KV_FP8=0, STRATA_HC_Q8=0 compatible.
//
// NOTE on Q8_1 ds.y (`s`) convention vs iq_kernels_lds_fused.cuh:
//   iq_kernels_lds_fused.cuh currently stores raw activation sum(xi) in ds.y
//   via q8_1_ds(d, sum). Per Wave 3 spec, swiglu_q81_epilogue_w32 computes
//   s = sum(qs) * d (matching classic Q8_1 s = d * sum(qs)). Do NOT splice
//   into consumers expecting raw sum(xi) without verifying ds.y convention.
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_W3_HD __host__ __device__ __forceinline__
#define STRATA_W3_D  __device__ __forceinline__
#else
#define STRATA_W3_HD inline
#define STRATA_W3_D  inline
#endif

namespace strata::kernels::swift_moe_w3 {

// ---------------------------------------------------------------------------
// Hardware & format constants (RX 7800 XT / gfx1101 / Wave32)
// ---------------------------------------------------------------------------
inline constexpr int         kWaveSize       = 32;
inline constexpr std::size_t kQ81BlockSize   = 32u;
inline constexpr std::size_t kQ81BlockBytes  = 36u;   // half2 ds (4 B) + int8_t qs[32] (32 B)
inline constexpr float       kHalfMax        = 65504.0f;
inline constexpr int         kLdsBytes       = 0;
inline constexpr int         kScratchBytes   = 0;
inline constexpr int         kMinCn          = 1;
inline constexpr int         kMaxCn          = 6;
inline constexpr int         kDefaultTopK    = 8;
inline constexpr int         kSwiftMoeLayers = 40;

static_assert(kWaveSize == 32, "gfx1101 Wave32 required");
static_assert(kQ81BlockSize == 32u, "Q8_1 block size must be 32");
static_assert(kQ81BlockBytes == 36u, "Q8_1 block size in bytes must be 36");
static_assert(kLdsBytes == 0, "Zero extra LDS required");
static_assert(kScratchBytes == 0, "SCR = 0 B required");

// 36-byte Q8_1 block matching `half2 ds` (little-endian: low=d, high=s) + `int8_t qs[32]`.
struct alignas(4) BlockQ8_1W3 {
    uint16_t d_bits;                 // IEEE-754 binary16 scale d = amax / 127.0f
    uint16_t s_bits;                 // IEEE-754 binary16 s = sum(qs) * d
    int8_t   qs[kQ81BlockSize];      // symmetric INT8 codes in [-127, 127]
};
static_assert(sizeof(BlockQ8_1W3) == kQ81BlockBytes, "BlockQ8_1W3 must be exactly 36 bytes");
static_assert(offsetof(BlockQ8_1W3, d_bits) == 0u, "d_bits must be at offset 0");
static_assert(offsetof(BlockQ8_1W3, s_bits) == 2u, "s_bits must be at offset 2");
static_assert(offsetof(BlockQ8_1W3, qs) == 4u, "qs must be at offset 4");

struct alignas(16) Float4W3 {
    float x;
    float y;
    float z;
    float w;
};
static_assert(sizeof(Float4W3) == 16u, "Float4W3 must be 16 bytes");

// ---------------------------------------------------------------------------
// Opt-in runtime env flag: STRATA_SWIFT_MOE_DEC_W3=0|1 (default 0 / OFF)
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool env_enabled_value(const char* v) noexcept {
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

[[nodiscard]] inline bool swift_moe_dec_w3_enabled() noexcept {
    const bool cached = env_enabled_value(std::getenv("STRATA_SWIFT_MOE_DEC_W3"));
    return cached;
}

// ---------------------------------------------------------------------------
// Portable IEEE-754 binary16 conversion (round-to-nearest-even)
// ---------------------------------------------------------------------------
[[nodiscard]] STRATA_W3_HD uint16_t f32_to_f16_bits(float v) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    const __half h = __float2half_rn(v);
    uint16_t bits = 0u;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    return strata::rdna3::f32_to_f16(v);
#endif
}

[[nodiscard]] STRATA_W3_HD float f16_bits_to_f32(uint16_t h) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    __half hv;
    __builtin_memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
#else
    return strata::rdna3::f16_to_f32(h);
#endif
}

// Matches engine/include/strata/kernels/q8_1_finite.hpp: finite clamp preserving NaN.
[[nodiscard]] STRATA_W3_HD float q8_1_finite_w3(float v) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v;
#else
    return std::fabs(v) > kHalfMax ? std::copysign(kHalfMax, v) : v;
#endif
}

// Matches engine/include/strata/kernels/q8_1_finite.hpp: q8_1_quant.
[[nodiscard]] STRATA_W3_HD int8_t q8_1_quant_w3(float xi, float d, float amax) noexcept {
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
[[nodiscard]] STRATA_W3_HD float silu_mul_w3(float gate, float up) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(gate) || !isfinite(up)) return 0.0f;
    const float cg = fmaxf(-80.0f, fminf(80.0f, gate));
    const float s = cg / (1.0f + __expf(-cg));
    return s * up;
#else
    if (!std::isfinite(gate) || !std::isfinite(up)) return 0.0f;
    const float cg = std::fmax(-80.0f, std::fmin(80.0f, gate));
    const float s = cg / (1.0f + std::exp(-cg));
    return s * up;
#endif
}

// ---------------------------------------------------------------------------
// 1. Wave32 register-only fused SwiGLU -> Q8_1 epilogue (0 B LDS, SCR = 0 B)
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)

STRATA_W3_D float wave32_shfl_xor_max_f32(float v) noexcept {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x168, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x164, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x162, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x161, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false)));
    return v;
}

STRATA_W3_D int32_t wave32_shfl_xor_sum_i32(int32_t v) noexcept {
    v += __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, true);
    v += __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
    return v;
}

// Register-only Wave32 epilogue helper for splicing directly into native_gu_fused_n64.
// Each lane (0..31) supplies its own (gate, up) register values; outputs one 36 B Q8_1 block.
// Zero LDS (__shared__ = 0 B), zero barriers, SCR = 0 B.
STRATA_W3_D void swiglu_q81_epilogue_w32(
    float gate,
    float up,
    BlockQ8_1W3* __restrict__ out_block,
    int lane) noexcept {
    const float xi = silu_mul_w3(gate, up);
    const float amax = wave32_shfl_xor_max_f32(fabsf(xi));
    const float d = q8_1_finite_w3(amax / 127.0f);
    const int8_t q = q8_1_quant_w3(xi, d, amax);
    const int32_t qsum = wave32_shfl_xor_sum_i32(static_cast<int32_t>(q));
    out_block->qs[lane] = q;
    if (lane == 0) {
        const float s = q8_1_finite_w3(static_cast<float>(qsum) * d);
        out_block->d_bits = f32_to_f16_bits(d);
        out_block->s_bits = f32_to_f16_bits(s);
    }
}

// Standalone Wave32-per-block kernel wrapper (1 warp = 1 Q8_1 block of 32 elements).
// Used for isolated microbenchmarking or when epilogue runs on pre-produced gate/up vectors.
static __global__ __launch_bounds__(256) void swiglu_q81_epilogue_w32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    BlockQ8_1W3* __restrict__ out_blocks,
    int n_blocks) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWaveSize - 1);
    const int warp = tid >> 5;
    const int blk = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;
    if (blk >= n_blocks) return;
    const std::size_t idx = static_cast<std::size_t>(blk) * kQ81BlockSize + static_cast<std::size_t>(lane);
    swiglu_q81_epilogue_w32(gate[idx], up[idx], out_blocks + blk, lane);
}

#endif  // defined(__HIPCC__)

// Host Wave32 butterfly emulation of swiglu_q81_epilogue_w32 (exact reduction tree).
inline void swiglu_q81_epilogue_w32_host(
    const float* gate,
    const float* up,
    BlockQ8_1W3* out_blocks,
    std::size_t n_blocks) noexcept {
    for (std::size_t blk = 0; blk < n_blocks; ++blk) {
        std::array<float, kQ81BlockSize> xi{};
        std::array<float, kQ81BlockSize> amax_arr{};
        const std::size_t base = blk * kQ81BlockSize;
        for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
            const float v = silu_mul_w3(gate[base + lane], up[base + lane]);
            xi[lane] = v;
            amax_arr[lane] = std::fabs(v);
        }
        // Wave32 __shfl_xor butterfly max reduction (offsets 16, 8, 4, 2, 1)
        for (std::size_t off = 16u; off >= 1u; off >>= 1) {
            std::array<float, kQ81BlockSize> next{};
            for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
                next[lane] = std::fmax(amax_arr[lane], amax_arr[lane ^ off]);
            }
            amax_arr = next;
        }
        const float amax = amax_arr[0];
        const float d = q8_1_finite_w3(amax / 127.0f);

        std::array<int32_t, kQ81BlockSize> qsum_arr{};
        BlockQ8_1W3& out = out_blocks[blk];
        for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
            const int8_t q = q8_1_quant_w3(xi[lane], d, amax);
            out.qs[lane] = q;
            qsum_arr[lane] = static_cast<int32_t>(q);
        }
        // Wave32 __shfl_xor butterfly int32 sum reduction (offsets 16, 8, 4, 2, 1)
        for (std::size_t off = 16u; off >= 1u; off >>= 1) {
            std::array<int32_t, kQ81BlockSize> next{};
            for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
                next[lane] = qsum_arr[lane] + qsum_arr[lane ^ off];
            }
            qsum_arr = next;
        }
        const float s = q8_1_finite_w3(static_cast<float>(qsum_arr[0]) * d);
        out.d_bits = f32_to_f16_bits(d);
        out.s_bits = f32_to_f16_bits(s);
    }
}

// Separate two-pass host reference (SwiGLU materialize -> Q8_1 quantize).
inline void swiglu_then_q81_separate_host(
    const float* gate,
    const float* up,
    float* tmp_h,
    BlockQ8_1W3* out_blocks,
    std::size_t n_blocks) noexcept {
    const std::size_t n_elems = n_blocks * kQ81BlockSize;
    for (std::size_t i = 0; i < n_elems; ++i) {
        tmp_h[i] = silu_mul_w3(gate[i], up[i]);
    }
    for (std::size_t blk = 0; blk < n_blocks; ++blk) {
        const std::size_t base = blk * kQ81BlockSize;
        float amax = 0.0f;
        for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
            amax = std::fmax(amax, std::fabs(tmp_h[base + lane]));
        }
        const float d = q8_1_finite_w3(amax / 127.0f);
        int32_t qsum = 0;
        BlockQ8_1W3& out = out_blocks[blk];
        for (std::size_t lane = 0; lane < kQ81BlockSize; ++lane) {
            const int8_t q = q8_1_quant_w3(tmp_h[base + lane], d, amax);
            out.qs[lane] = q;
            qsum += static_cast<int32_t>(q);
        }
        const float s = q8_1_finite_w3(static_cast<float>(qsum) * d);
        out.d_bits = f32_to_f16_bits(d);
        out.s_bits = f32_to_f16_bits(s);
    }
}

// ---------------------------------------------------------------------------
// 2. moe_down_vec4_scatter_w3_kernel: cn = 1..6 register-cached float4
//    coalesced weighted-accumulate epilogue (0 B extra LDS, SCR = 0 B, FP32)
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)

// Each thread handles one float4 (4 contiguous embedding elements) for one token.
// Caches up to CN=6 expert-slot float4 values in registers and accumulates with
// exact FP32 arithmetic in ascending slot order (0 B LDS, SCR = 0 B).
template <int CN>
__global__ __launch_bounds__(256) void moe_down_vec4_scatter_w3_kernel(
    const float* __restrict__ expert_out,    // [n_entries, n_embd]
    const int32_t* __restrict__ tok_slots,   // [n_tokens, top_k] -> entry index in expert_out
    const float* __restrict__ tok_weights,   // [n_tokens, top_k] -> routing weight
    float* __restrict__ token_out,           // [n_tokens, n_embd]
    int n_tokens,
    int top_k,
    int n_embd_vec4) {
    static_assert(CN >= kMinCn && CN <= kMaxCn, "CN must be in [1, 6]");
    const int vidx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int tok  = static_cast<int>(blockIdx.y);
    if (tok >= n_tokens || vidx >= n_embd_vec4) return;

    if (!expert_out || !tok_slots || !tok_weights || !token_out) return;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(expert_out) |
                              reinterpret_cast<uintptr_t>(token_out)) & 15u) == 0u);
    const float4* __restrict__ exp4 = aligned16 ? reinterpret_cast<const float4*>(expert_out) : nullptr;
    float4* __restrict__ out4       = aligned16 ? reinterpret_cast<float4*>(token_out) : nullptr;

    const int base_slot = tok * top_k;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int k0 = 0; k0 < top_k; k0 += CN) {
        const int rem = top_k - k0;
        const int chunk = (rem < CN) ? rem : CN;
        float4 reg_v[CN];
        float  reg_w[CN];
        #pragma unroll
        for (int j = 0; j < CN; ++j) {
            if (j < chunk) {
                const int slot = tok_slots[base_slot + k0 + j];
                if (slot >= 0) {
                    reg_w[j] = tok_weights[base_slot + k0 + j];
                    const std::size_t off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(n_embd_vec4) +
                                            static_cast<std::size_t>(vidx);
                    if (aligned16) {
                        reg_v[j] = exp4[off];
                    } else {
                        const float* p = expert_out + off * 4u;
                        reg_v[j] = make_float4(p[0], p[1], p[2], p[3]);
                    }
                } else {
                    reg_w[j] = 0.0f;
                    reg_v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
                reg_w[j] = 0.0f;
                reg_v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        #pragma unroll
        for (int j = 0; j < CN; ++j) {
            if (j < chunk) {
                acc.x += reg_w[j] * reg_v[j].x;
                acc.y += reg_w[j] * reg_v[j].y;
                acc.z += reg_w[j] * reg_v[j].z;
                acc.w += reg_w[j] * reg_v[j].w;
            }
        }
    }

    const std::size_t out_off = static_cast<std::size_t>(tok) * static_cast<std::size_t>(n_embd_vec4) + static_cast<std::size_t>(vidx);
    if (aligned16) {
        out4[out_off] = acc;
    } else {
        float* dst = token_out + out_off * 4u;
        dst[0] = acc.x; dst[1] = acc.y; dst[2] = acc.z; dst[3] = acc.w;
    }
}

inline void launch_moe_down_vec4_scatter_w3(
    hipStream_t stream,
    const float* expert_out,
    const int32_t* tok_slots,
    const float* tok_weights,
    float* token_out,
    int n_tokens,
    int top_k,
    int n_embd,
    int cn) {
    if (n_tokens <= 0 || top_k <= 0 || n_embd <= 0 || (n_embd & 3) != 0) return;
    const int n_embd_vec4 = n_embd >> 2;
    const dim3 block(256u, 1u, 1u);
    const dim3 grid(static_cast<unsigned>((n_embd_vec4 + 255) / 256), static_cast<unsigned>(n_tokens), 1u);
    const int cn_clamped = (cn < kMinCn) ? kMinCn : ((cn > kMaxCn) ? kMaxCn : cn);
    switch (cn_clamped) {
        case 1: moe_down_vec4_scatter_w3_kernel<1><<<grid, block, 0, stream>>>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd_vec4); break;
        case 2: moe_down_vec4_scatter_w3_kernel<2><<<grid, block, 0, stream>>>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd_vec4); break;
        case 3: moe_down_vec4_scatter_w3_kernel<3><<<grid, block, 0, stream>>>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd_vec4); break;
        case 4: moe_down_vec4_scatter_w3_kernel<4><<<grid, block, 0, stream>>>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd_vec4); break;
        case 5: moe_down_vec4_scatter_w3_kernel<5><<<grid, block, 0, stream>>>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd_vec4); break;
        case 6: moe_down_vec4_scatter_w3_kernel<6><<<grid, block, 0, stream>>>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd_vec4); break;
        default: break;
    }
}

#endif  // defined(__HIPCC__)

// Host emulation of moe_down_vec4_scatter_w3_kernel for cn in [1, 6].
template <int CN>
inline void moe_down_vec4_scatter_w3_host(
    const float* expert_out,
    const int32_t* tok_slots,
    const float* tok_weights,
    float* token_out,
    int n_tokens,
    int top_k,
    int n_embd) noexcept {
    static_assert(CN >= kMinCn && CN <= kMaxCn, "CN must be in [1, 6]");
    const int n_vec4 = n_embd / 4;
    for (int tok = 0; tok < n_tokens; ++tok) {
        const int base_slot = tok * top_k;
        float* out_row = token_out + static_cast<std::size_t>(tok) * static_cast<std::size_t>(n_embd);
        for (int v = 0; v < n_vec4; ++v) {
            Float4W3 acc{0.0f, 0.0f, 0.0f, 0.0f};
            for (int k0 = 0; k0 < top_k; k0 += CN) {
                const int rem = top_k - k0;
                const int chunk = (rem < CN) ? rem : CN;
                Float4W3 reg_v[CN]{};
                float    reg_w[CN]{};
                for (int j = 0; j < chunk; ++j) {
                    const int slot = tok_slots[base_slot + k0 + j];
                    if (slot < 0) continue;
                    const float* src = expert_out + static_cast<std::size_t>(slot) * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(v) * 4u;
                    reg_w[j] = tok_weights[base_slot + k0 + j];
                    reg_v[j] = Float4W3{src[0], src[1], src[2], src[3]};
                }
                for (int j = 0; j < chunk; ++j) {
                    // Force the same two rounding points as the scalar oracle.
                    // This is a host-only correctness fixture, not the GPU hot path.
                    const volatile float px = reg_w[j] * reg_v[j].x;
                    const volatile float py = reg_w[j] * reg_v[j].y;
                    const volatile float pz = reg_w[j] * reg_v[j].z;
                    const volatile float pw = reg_w[j] * reg_v[j].w;
                    acc.x += px;
                    acc.y += py;
                    acc.z += pz;
                    acc.w += pw;
                }
            }
            float* dst = out_row + static_cast<std::size_t>(v) * 4u;
            dst[0] = acc.x;
            dst[1] = acc.y;
            dst[2] = acc.z;
            dst[3] = acc.w;
        }
    }
}

// Runtime-cn dispatcher for host testing (cn in [1, 6]).
inline bool moe_down_vec4_scatter_w3_host_dispatch(
    const float* expert_out,
    const int32_t* tok_slots,
    const float* tok_weights,
    float* token_out,
    int n_tokens,
    int top_k,
    int n_embd,
    int cn) noexcept {
    if (!expert_out || !tok_slots || !tok_weights || !token_out ||
        n_tokens <= 0 || top_k <= 0 || n_embd <= 0 || (n_embd & 3) != 0) return false;
    switch (cn) {
        case 1: moe_down_vec4_scatter_w3_host<1>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd); return true;
        case 2: moe_down_vec4_scatter_w3_host<2>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd); return true;
        case 3: moe_down_vec4_scatter_w3_host<3>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd); return true;
        case 4: moe_down_vec4_scatter_w3_host<4>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd); return true;
        case 5: moe_down_vec4_scatter_w3_host<5>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd); return true;
        case 6: moe_down_vec4_scatter_w3_host<6>(expert_out, tok_slots, tok_weights, token_out, n_tokens, top_k, n_embd); return true;
        default: return false;
    }
}

// Scalar reference for moe_down weighted scatter-accumulate (exact FP32 order).
inline void moe_down_scalar_scatter_ref_host(
    const float* expert_out,
    const int32_t* tok_slots,
    const float* tok_weights,
    float* token_out,
    int n_tokens,
    int top_k,
    int n_embd) noexcept {
    for (int tok = 0; tok < n_tokens; ++tok) {
        const int base_slot = tok * top_k;
        float* out_row = token_out + static_cast<std::size_t>(tok) * static_cast<std::size_t>(n_embd);
        for (int i = 0; i < n_embd; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const int slot = tok_slots[base_slot + k];
                if (slot < 0) { acc += 0.0f; continue; }
                const float w = tok_weights[base_slot + k];
                const volatile float product = w * expert_out[static_cast<std::size_t>(slot) * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(i)];
                acc += product;
            }
            out_row[i] = acc;
        }
    }
}

}  // namespace strata::kernels::swift_moe_w3

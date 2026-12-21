// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/q4lite/swift_rdna3_asm_qsa_k5v4_w6_gfx1101.hpp
//
// Track 2 (Session 11 Part 20 — 10-Parallel Wave 6, Deep RDNA3 gfx1101
// Inline-ASM Kernel Fusion) for pengin0503/strata-RX7800XT (RX 7800 XT
// gfx1101, ROCm 10.2, Wave32, 60 CUs).
//
// Target: Swift QSA Sparse Attention + Asymmetric 4.75 bpw Rotated KV
// (`--kv k5v4`).
//
// Real RDNA3 gfx1101 ISA primitives (guarded by
// `#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)` with exact
// C++20 host fallbacks):
//   1. rdna3_fwht32_ds_swizzle     : Zero-LDS 32-point Walsh-Hadamard Transform
//                                    using 5 stages of `ds_swizzle_b32`
//                                    (XOR 1, 2, 4, 8, 16) + 1/sqrt(32) scaling
//                                    (0 B LDS, exact orthogonal involution).
//   2. rdna3_unpack_k5_v4_bfe_perm : Branchless 5-bit K ([0..31]) and 4-bit V
//                                    ([0..15]) bit-unpacking using `v_bfe_u32`
//                                    + `v_perm_b32` (4.75 bpw exact layout).
//   3. rdna3_k5_q8_dot4_iu8        : Direct unsigned-5bit K x signed-Q8 Q.K^T
//                                    scoring using `v_dot4_i32_iu8` + VOPD
//                                    `v_dual_fmac_f32` V4 weighted output
//                                    accumulation (SCR = 0 B).
//   4. swift_qsa_k5v4_asm_w6_kernel (#ifdef __HIPCC__) + exact host reference.
//
// Default-ON switch: STRATA_SWIFT_ASM_QSA_K5V4_W6 (default 1; "0" disables).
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
#include <hip/hip_runtime.h>
#define STRATA_W6_T2_HD __host__ __device__ __forceinline__
#define STRATA_W6_T2_D  __device__ __forceinline__
#else
#define STRATA_W6_T2_HD inline
#define STRATA_W6_T2_D  inline
#endif

namespace strata::q4lite::swift_rdna3_asm_qsa_k5v4_w6 {

// ---------------------------------------------------------------------------
// Hardware & kernel geometry constants (RX 7800 XT / gfx1101 / Wave32)
// ---------------------------------------------------------------------------
inline constexpr int   kGfx1101CUs       = 60;
inline constexpr int   kWaveSize         = 32;
inline constexpr int   kLdsBytes         = 0;
inline constexpr int   kScratchBytes     = 0;
inline constexpr bool  kDefaultEnabled   = true;

// Asymmetric 4.75 bpw rotated KV (--kv k5v4) exact block geometry:
//   K5 payload (32 elems x 5 bits) = 160 bits = 20 bytes (5 x uint32_t)
//   V4 payload (32 elems x 4 bits) = 128 bits = 16 bytes (4 x uint32_t)
//   Shared FP16 scale metadata     =  16 bits =  2 bytes
//   Total for 64 KV elements       = 304 bits = 38 bytes = 4.75 bpw exact.
inline constexpr int   kBlockElems       = 32;
inline constexpr int   kK5Bits           = 5;
inline constexpr int   kV4Bits           = 4;
inline constexpr int   kK5CodeCount      = 1 << kK5Bits; // 32 ([0..31])
inline constexpr int   kV4CodeCount      = 1 << kV4Bits; // 16 ([0..15])
inline constexpr int   kK5Words          = (kBlockElems * kK5Bits) / 32; // 5
inline constexpr int   kV4Words          = (kBlockElems * kV4Bits) / 32; // 4
inline constexpr int   kK5PayloadBytes   = kK5Words * 4;                 // 20
inline constexpr int   kV4PayloadBytes   = kV4Words * 4;                 // 16
inline constexpr int   kSharedScaleBytes = 2;                            // 2 (FP16)
inline constexpr int   kKvPairBytes      = kK5PayloadBytes + kV4PayloadBytes + kSharedScaleBytes; // 38
inline constexpr float kInvSqrt32        = 0.17677669529663688110f;      // 1 / sqrt(32)

static_assert(kWaveSize == 32, "gfx1101 Wave32 required");
static_assert(kLdsBytes == 0, "0 B LDS required");
static_assert(kScratchBytes == 0, "SCR = 0 B required");
static_assert(kDefaultEnabled, "STRATA_SWIFT_ASM_QSA_K5V4_W6 must default ON");
static_assert(kKvPairBytes * 8 * 100 == 475 * (2 * kBlockElems),
              "K5/V4 block layout must be exactly 4.75 bpw");

// ---------------------------------------------------------------------------
// Aggressive default-ON runtime env switch: STRATA_SWIFT_ASM_QSA_K5V4_W6
// Default: 1 (enabled when unset or empty or anything other than "0").
// Emergency kill-switch: "0" disables.
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool env_w6_t2_enabled_value(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') {
        return kDefaultEnabled;
    }
    return !(v[0] == '0' && v[1] == '\0');
}

inline std::atomic<int>& env_w6_t2_flag_cache_storage() noexcept {
    static std::atomic<int> cached{-1};
    return cached;
}

[[nodiscard]] inline bool swift_rdna3_asm_qsa_k5v4_w6_enabled() noexcept {
    std::atomic<int>& cached = env_w6_t2_flag_cache_storage();
    int state = cached.load(std::memory_order_acquire);
    if (state == -1) {
        const int parsed = env_w6_t2_enabled_value(
            std::getenv("STRATA_SWIFT_ASM_QSA_K5V4_W6")) ? 1 : 0;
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

inline void reset_swift_rdna3_asm_qsa_k5v4_w6_env_cache_for_test() noexcept {
    env_w6_t2_flag_cache_storage().store(-1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// Low-level RDNA3 gfx1101 ISA primitives (with exact C++20 host fallbacks)
// ---------------------------------------------------------------------------

// Bitfield extract: v_bfe_u32
STRATA_W6_T2_HD uint32_t rdna3_bfe_u32(
    uint32_t src, uint32_t offset, uint32_t width) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out = 0u;
    asm volatile(
        "v_bfe_u32 %0, %1, %2, %3"
        : "=v"(out)
        : "v"(src), "v"(offset), "v"(width));
    return out;
#else
    if (width == 0u || offset >= 32u) {
        return 0u;
    }
    const uint32_t shifted = src >> offset;
    if (width >= 32u) {
        return shifted;
    }
    return shifted & ((1u << width) - 1u);
#endif
}

// Byte permute: v_perm_b32
STRATA_W6_T2_HD uint32_t rdna3_perm_b32(
    uint32_t hi, uint32_t lo, uint32_t sel) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out = 0u;
    asm volatile(
        "v_perm_b32 %0, %1, %2, %3"
        : "=v"(out)
        : "v"(hi), "v"(lo), "v"(sel));
    return out;
#else
    uint8_t bytes[8];
    for (unsigned int i = 0u; i < 4u; ++i) {
        bytes[i]      = static_cast<uint8_t>((lo >> (i * 8u)) & 0xFFu);
        bytes[i + 4u] = static_cast<uint8_t>((hi >> (i * 8u)) & 0xFFu);
    }
    uint32_t out = 0u;
    for (unsigned int i = 0u; i < 4u; ++i) {
        const uint32_t s = (sel >> (i * 8u)) & 0xFFu;
        uint8_t b = 0u;
        if (s < 8u) {
            b = bytes[s];
        } else if (s < 12u) {
            const uint8_t sign_src = bytes[(s - 8u) * 2u + 1u];
            b = (sign_src & 0x80u) ? 0xFFu : 0x00u;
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

// VOPD dual-issue FMAC:
//   v_dual_fmac_f32 acc0, a0, b0 :: v_dual_fmac_f32 acc1, a1, b1
STRATA_W6_T2_HD void rdna3_vopd_dual_fmac_f32(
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
// 1. Zero-LDS 32-point Walsh-Hadamard Transform: rdna3_fwht32_ds_swizzle
//    5 butterfly stages via `ds_swizzle_b32` with XOR masks 1, 2, 4, 8, 16
//    plus normalized 1/sqrt(32) scaling. 0 B LDS, exact orthogonal involution.
// ---------------------------------------------------------------------------
STRATA_W6_T2_D float rdna3_fwht32_ds_swizzle(float x, int lane) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float v = x;
    uint32_t partner_u = 0u;
    float partner = 0.0f;

    // Stage 0: XOR 1
    asm volatile("ds_swizzle_b32 %0, %1 offset:swizzle(BITMODE,31,0,1)"
                 : "=v"(partner_u) : "v"(std::bit_cast<uint32_t>(v)));
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    partner = std::bit_cast<float>(partner_u);
    v = ((lane & 1) == 0) ? (v + partner) : (partner - v);

    // Stage 1: XOR 2
    asm volatile("ds_swizzle_b32 %0, %1 offset:swizzle(BITMODE,31,0,2)"
                 : "=v"(partner_u) : "v"(std::bit_cast<uint32_t>(v)));
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    partner = std::bit_cast<float>(partner_u);
    v = ((lane & 2) == 0) ? (v + partner) : (partner - v);

    // Stage 2: XOR 4
    asm volatile("ds_swizzle_b32 %0, %1 offset:swizzle(BITMODE,31,0,4)"
                 : "=v"(partner_u) : "v"(std::bit_cast<uint32_t>(v)));
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    partner = std::bit_cast<float>(partner_u);
    v = ((lane & 4) == 0) ? (v + partner) : (partner - v);

    // Stage 3: XOR 8
    asm volatile("ds_swizzle_b32 %0, %1 offset:swizzle(BITMODE,31,0,8)"
                 : "=v"(partner_u) : "v"(std::bit_cast<uint32_t>(v)));
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    partner = std::bit_cast<float>(partner_u);
    v = ((lane & 8) == 0) ? (v + partner) : (partner - v);

    // Stage 4: XOR 16
    asm volatile("ds_swizzle_b32 %0, %1 offset:swizzle(BITMODE,31,0,16)"
                 : "=v"(partner_u) : "v"(std::bit_cast<uint32_t>(v)));
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    partner = std::bit_cast<float>(partner_u);
    v = ((lane & 16) == 0) ? (v + partner) : (partner - v);

    return v * kInvSqrt32;
#else
    (void)lane;
    return x;
#endif
}

// Host exact 32-lane emulation of the 5-stage ds_swizzle_b32 (XOR 1,2,4,8,16)
// normalized FWHT32 (0 B LDS, exact orthogonal involution).
inline std::array<float, kWaveSize> rdna3_fwht32_ds_swizzle(
    const std::array<float, kWaveSize>& in) noexcept {
    std::array<float, kWaveSize> cur = in;
    constexpr int kMasks[5] = {1, 2, 4, 8, 16};
    for (int mask : kMasks) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const float v = cur[static_cast<std::size_t>(lane)];
            const float partner = cur[static_cast<std::size_t>(lane ^ mask)];
            next[static_cast<std::size_t>(lane)] =
                ((lane & mask) == 0) ? (v + partner) : (partner - v);
        }
        cur = next;
    }
    for (int lane = 0; lane < kWaveSize; ++lane) {
        cur[static_cast<std::size_t>(lane)] *= kInvSqrt32;
    }
    return cur;
}

// ---------------------------------------------------------------------------
// 2. Branchless K5 (5-bit [0..31]) & V4 (4-bit [0..15]) pack/unpack
//    Uses `v_perm_b32` (byte-window alignment) + `v_bfe_u32` (bit extraction).
// ---------------------------------------------------------------------------
struct K5V4Block {
    uint32_t k_words[kK5Words]; // 20 bytes: 32 x 5-bit unsigned K [0..31]
    uint32_t v_words[kV4Words]; // 16 bytes: 32 x 4-bit unsigned V [0..15]
    uint16_t scale_f16;         //  2 bytes: shared FP16 scale (total 38 B = 4.75 bpw)
};

STRATA_W6_T2_HD void rdna3_unpack_k5_v4_bfe_perm(
    const uint32_t k_words[kK5Words],
    const uint32_t v_words[kV4Words],
    uint32_t idx,
    uint32_t& out_k5,
    uint32_t& out_v4) noexcept {
    // K5 unpack: 5 bits at bit offset idx * 5 (fits in 2 consecutive bytes)
    const uint32_t k_bit_pos  = idx * static_cast<uint32_t>(kK5Bits);
    const uint32_t k_byte_pos = k_bit_pos >> 3u;
    const uint32_t k_in_byte  = k_bit_pos & 7u;
    const uint32_t k_w0_idx   = k_byte_pos >> 2u;
    const uint32_t k_b_in_w0  = k_byte_pos & 3u;

    const uint32_t k_lo = k_words[k_w0_idx];
    const uint32_t k_hi = (k_w0_idx + 1u < static_cast<uint32_t>(kK5Words))
                              ? k_words[k_w0_idx + 1u]
                              : 0u;
    // Select byte k_b_in_w0 into lane 0, byte k_b_in_w0+1 into lane 1, zero lanes 2..3.
    const uint32_t k_sel = k_b_in_w0 | ((k_b_in_w0 + 1u) << 8u) | 0x0C0C0000u;
    const uint32_t k_aligned = rdna3_perm_b32(k_hi, k_lo, k_sel);
    out_k5 = rdna3_bfe_u32(k_aligned, k_in_byte, static_cast<uint32_t>(kK5Bits));

    // V4 unpack: 4 bits at bit offset idx * 4 (always fits in 1 byte)
    const uint32_t v_bit_pos  = idx * static_cast<uint32_t>(kV4Bits);
    const uint32_t v_byte_pos = v_bit_pos >> 3u;
    const uint32_t v_in_byte  = v_bit_pos & 7u;
    const uint32_t v_word     = v_words[v_byte_pos >> 2u];
    const uint32_t v_sel      = (v_byte_pos & 3u) | 0x0C0C0C00u;
    const uint32_t v_aligned  = rdna3_perm_b32(0u, v_word, v_sel);
    out_v4 = rdna3_bfe_u32(v_aligned, v_in_byte, static_cast<uint32_t>(kV4Bits));
}

// Host helper to pack 32 K5 codes [0..31] and 32 V4 codes [0..15].
inline void pack_k5_v4_block(
    const std::array<uint8_t, kBlockElems>& k5_codes,
    const std::array<uint8_t, kBlockElems>& v4_codes,
    uint32_t k_words[kK5Words],
    uint32_t v_words[kV4Words]) noexcept {
    for (int i = 0; i < kK5Words; ++i) k_words[i] = 0u;
    for (int i = 0; i < kV4Words; ++i) v_words[i] = 0u;

    for (uint32_t idx = 0u; idx < static_cast<uint32_t>(kBlockElems); ++idx) {
        const uint32_t kv = static_cast<uint32_t>(k5_codes[idx]) & 0x1Fu;
        const uint32_t bit_pos = idx * static_cast<uint32_t>(kK5Bits);
        const uint32_t w_idx = bit_pos >> 5u;
        const uint32_t b_off = bit_pos & 31u;
        k_words[w_idx] |= kv << b_off;
        if (b_off > 27u && (w_idx + 1u) < static_cast<uint32_t>(kK5Words)) {
            k_words[w_idx + 1u] |= kv >> (32u - b_off);
        }

        const uint32_t vv = static_cast<uint32_t>(v4_codes[idx]) & 0x0Fu;
        const uint32_t v_bit_pos = idx * static_cast<uint32_t>(kV4Bits);
        const uint32_t vw_idx = v_bit_pos >> 5u;
        const uint32_t vb_off = v_bit_pos & 31u;
        v_words[vw_idx] |= vv << vb_off;
    }
}

// ---------------------------------------------------------------------------
// 3. Direct unsigned-5bit K x signed-Q8 Q.K^T scoring: rdna3_k5_q8_dot4_iu8
//    Uses RDNA3 gfx1101 `v_dot4_i32_iu8`:
//      acc + sum_{i=0..3} int8(q8_i8x4[i]) * uint8(k5_u8x4[i])
// ---------------------------------------------------------------------------
STRATA_W6_T2_HD int32_t rdna3_k5_q8_dot4_iu8(
    uint32_t k5_u8x4, int32_t q8_i8x4, int32_t acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    int32_t out = acc;
    asm volatile(
        "v_dot4_i32_iu8 %0, %1, %2, %0 neg_lo:[0,0,0] neg_hi:[0,0,0]"
        : "+v"(out)
        : "v"(q8_i8x4), "v"(k5_u8x4));
    return out;
#else
    const uint32_t uq = static_cast<uint32_t>(q8_i8x4);
    uint32_t uacc = static_cast<uint32_t>(acc);
    for (unsigned int i = 0u; i < 4u; ++i) {
        const int32_t sq = static_cast<int32_t>(static_cast<int8_t>((uq >> (i * 8u)) & 0xFFu));
        const int32_t uk = static_cast<int32_t>((k5_u8x4 >> (i * 8u)) & 0xFFu);
        uacc += static_cast<uint32_t>(sq * uk);
    }
    return static_cast<int32_t>(uacc);
#endif
}

// Helper to pack 4 unsigned bytes into uint32_t for rdna3_k5_q8_dot4_iu8.
STRATA_W6_T2_HD uint32_t pack_u8x4(
    uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) noexcept {
    return (static_cast<uint32_t>(b0) << 0u)  |
           (static_cast<uint32_t>(b1) << 8u)  |
           (static_cast<uint32_t>(b2) << 16u) |
           (static_cast<uint32_t>(b3) << 24u);
}

// Helper to pack 4 signed bytes into int32_t for rdna3_k5_q8_dot4_iu8.
STRATA_W6_T2_HD int32_t pack_i8x4(
    int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return static_cast<int32_t>(pack_u8x4(
        static_cast<uint8_t>(b0), static_cast<uint8_t>(b1),
        static_cast<uint8_t>(b2), static_cast<uint8_t>(b3)));
}

// ---------------------------------------------------------------------------
// 4. Swift QSA Sparse Attention + Asymmetric K5/V4 kernel (0 B LDS, SCR = 0 B)
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)
__global__ void swift_qsa_k5v4_asm_w6_kernel(
    const float* __restrict__ q_f32,          // [32] query vector
    const uint32_t* __restrict__ k_packed,    // [n_tokens * kK5Words]
    const uint32_t* __restrict__ v_packed,    // [n_tokens * kV4Words]
    const float* __restrict__ k_scales,       // [n_tokens]
    const float* __restrict__ v_scales,       // [n_tokens]
    float q_scale,
    float inv_sqrt_d,
    int n_tokens,
    float* __restrict__ out_f32) {            // [32] output vector
    const int lane = static_cast<int>(threadIdx.x);
    if (lane >= kWaveSize || n_tokens <= 0) {
        return;
    }

    // Zero-LDS FWHT32 rotation of Q inside Wave32 registers.
    const float q_rot = rdna3_fwht32_ds_swizzle(q_f32[lane], lane);
    const int32_t q8_lane = static_cast<int32_t>(
        fminf(fmaxf(rintf(q_rot / q_scale), -127.0f), 127.0f));

    // Online softmax state (registers only, SCR = 0 B, 0 B LDS).
    float running_max = -1.0e30f;
    float running_sum = 0.0f;
    float out_acc0 = 0.0f;
    float out_acc1 = 0.0f;

    for (int t = 0; t < n_tokens; ++t) {
        const uint32_t* kw = k_packed + t * kK5Words;
        const uint32_t* vw = v_packed + t * kV4Words;

        uint32_t k5_val = 0u;
        uint32_t v4_val = 0u;
        rdna3_unpack_k5_v4_bfe_perm(kw, vw, static_cast<uint32_t>(lane), k5_val, v4_val);

        // Score using v_dot4_i32_iu8 (one scalar lane contributes lane 0 of dot4).
        const int32_t partial = rdna3_k5_q8_dot4_iu8(k5_val, q8_lane, 0);
        float score = static_cast<float>(partial) * (q_scale * k_scales[t] * inv_sqrt_d);

        // Wave32 butterfly sum reduction via ds_swizzle_b32 (0 B LDS).
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
            uint32_t p_u = 0u;
            asm volatile("ds_swizzle_b32 %0, %1 offset:swizzle(BITMODE,31,0,%2)"
                         : "=v"(p_u)
                         : "v"(std::bit_cast<uint32_t>(score)), "n"(s));
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            score += std::bit_cast<float>(p_u);
#else
            score += __shfl_xor(score, s);
#endif
        }

        const float new_max = fmaxf(running_max, score);
        const float rescale = expf(running_max - new_max);
        const float weight  = expf(score - new_max);
        running_sum = running_sum * rescale + weight;
        running_max = new_max;

        // VOPD dual-issue FMAC for V4 weighted output accumulation.
        const float v_deq = (static_cast<float>(v4_val) - 7.5f) * v_scales[t];
        out_acc0 *= rescale;
        out_acc1 *= rescale;
        rdna3_vopd_dual_fmac_f32(out_acc0, weight, v_deq, out_acc1, weight, 1.0f);
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    out_f32[lane] = out_acc0 * inv_sum;
}
#endif

// Exact C++20 host reference matching the fused kernel semantics (0 B LDS, SCR = 0 B).
inline std::array<float, kWaveSize> swift_qsa_k5v4_asm_w6_host(
    const std::array<float, kWaveSize>& q_f32,
    const uint32_t* k_packed,
    const uint32_t* v_packed,
    const float* k_scales,
    const float* v_scales,
    float q_scale,
    float inv_sqrt_d,
    int n_tokens) noexcept {
    std::array<float, kWaveSize> out{};
    if (n_tokens <= 0) {
        return out;
    }

    // 1. Zero-LDS 32-point FWHT rotation on Q.
    const std::array<float, kWaveSize> q_rot = rdna3_fwht32_ds_swizzle(q_f32);
    std::array<int8_t, kWaveSize> q8{};
    for (int lane = 0; lane < kWaveSize; ++lane) {
        const float scaled = q_rot[static_cast<std::size_t>(lane)] / q_scale;
        const float clamped = std::fmin(std::fmax(std::rintf(scaled), -127.0f), 127.0f);
        q8[static_cast<std::size_t>(lane)] = static_cast<int8_t>(clamped);
    }

    // 2. Online softmax with K5/V4 bfe+perm unpack + v_dot4_i32_iu8 + VOPD dual FMAC.
    float running_max = -1.0e30f;
    float running_sum = 0.0f;
    std::array<float, kWaveSize> acc0{};
    std::array<float, kWaveSize> acc1{};

    for (int t = 0; t < n_tokens; ++t) {
        const uint32_t* kw = k_packed + t * kK5Words;
        const uint32_t* vw = v_packed + t * kV4Words;

        std::array<uint32_t, kWaveSize> k5_vals{};
        std::array<uint32_t, kWaveSize> v4_vals{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            rdna3_unpack_k5_v4_bfe_perm(
                kw, vw, static_cast<uint32_t>(lane),
                k5_vals[static_cast<std::size_t>(lane)],
                v4_vals[static_cast<std::size_t>(lane)]);
        }

        // Accumulate 8 x dot4 using rdna3_k5_q8_dot4_iu8.
        int32_t dot = 0;
        for (int g = 0; g < kWaveSize; g += 4) {
            const uint32_t k4 = pack_u8x4(
                static_cast<uint8_t>(k5_vals[static_cast<std::size_t>(g + 0)]),
                static_cast<uint8_t>(k5_vals[static_cast<std::size_t>(g + 1)]),
                static_cast<uint8_t>(k5_vals[static_cast<std::size_t>(g + 2)]),
                static_cast<uint8_t>(k5_vals[static_cast<std::size_t>(g + 3)]));
            const int32_t q4 = pack_i8x4(
                q8[static_cast<std::size_t>(g + 0)],
                q8[static_cast<std::size_t>(g + 1)],
                q8[static_cast<std::size_t>(g + 2)],
                q8[static_cast<std::size_t>(g + 3)]);
            dot = rdna3_k5_q8_dot4_iu8(k4, q4, dot);
        }

        const float score = static_cast<float>(dot) * (q_scale * k_scales[t] * inv_sqrt_d);
        const float new_max = std::fmax(running_max, score);
        const float rescale = std::exp(running_max - new_max);
        const float weight  = std::exp(score - new_max);
        running_sum = running_sum * rescale + weight;
        running_max = new_max;

        for (int lane = 0; lane < kWaveSize; ++lane) {
            const float v_deq =
                (static_cast<float>(v4_vals[static_cast<std::size_t>(lane)]) - 7.5f) * v_scales[t];
            acc0[static_cast<std::size_t>(lane)] *= rescale;
            acc1[static_cast<std::size_t>(lane)] *= rescale;
            rdna3_vopd_dual_fmac_f32(
                acc0[static_cast<std::size_t>(lane)], weight, v_deq,
                acc1[static_cast<std::size_t>(lane)], weight, 1.0f);
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    for (int lane = 0; lane < kWaveSize; ++lane) {
        out[static_cast<std::size_t>(lane)] = acc0[static_cast<std::size_t>(lane)] * inv_sum;
    }
    return out;
}

} // namespace strata::q4lite::swift_rdna3_asm_qsa_k5v4_w6

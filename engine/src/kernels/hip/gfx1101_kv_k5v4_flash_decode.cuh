// SPDX-FileCopyrightText: 2026 strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
//
// @strata-tier: S
// @strata-lane: L3 (Track 6)
// Destination: engine/src/kernels/hip/gfx1101_kv_k5v4_flash_decode.cuh
//
// RDNA3 (gfx1101, Wave32, ROCm 10.2) Flash-Decode GQA-16 Attention Kernel:
//   - On-the-fly signed Hadamard k5v4 dequantization (K 5-bit / V 4-bit, g=32)
//   - Sink-16 exact BF16 attention retention (pos < kv_sink_tokens)
//   - Wave32 DPP online softmax (m_new, l_new, o_acc rescaling)
//   - Split-KV log-sum-exp combine kernel + single inverse FWHT per query head
//
// Locked invariants:
//   - ZERO edits to engine/include/strata/
//   - ZERO CUDA / sm_86 modifications
//   - ZERO raw dot4 inline asm (ROCm#6126)
//   - ZERO static scratch globals (SCR = 0 B persistent extra)
//   - ZERO hipMalloc inside kernels or HIP-Graph capture
//   - LDS <= 8 KiB per workgroup (static_assert enforced)
//   - STRATA_KV_FP8 = 0
//
// Portable across host C++20 (unit tests) and AMD HIP Wave32 (gfx1101, ROCm 10.2).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "gfx1101_kv_k5v4_hadamard.cuh"

#ifndef STRATA_KV_FP8
#define STRATA_KV_FP8 0
#endif
static_assert(STRATA_KV_FP8 == 0,
              "Track 6 k5v4 Flash-Decode requires STRATA_KV_FP8 == 0");

#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_FD_HD  __host__ __device__ __forceinline__
#define STRATA_FD_DEV __device__ __forceinline__
#else
#define STRATA_FD_HD  inline
#endif

namespace strata::kernels::hip_k5v4::flash_decode {

// -----------------------------------------------------------------------------
// Compile-time Geometry & Hardware Budget Constants (gfx1101 Wave32)
// -----------------------------------------------------------------------------
inline constexpr int         kWaveSize          = 32;
inline constexpr int         kDefaultGqaRatio   = 16;   // GQA-16 (e.g. 32 Q : 2 KV or 64 Q : 4 KV)
inline constexpr int         kDefaultSinkTokens = kKvSinkMaxTokens;  // Sink-16 exact BF16
inline constexpr int         kDefaultWaves      = 4;    // 128 threads / block
inline constexpr std::size_t kMaxLdsBytes       = 8192u; // Hard 8 KiB LDS budget
inline constexpr float       kLog2E             = 1.44269504088896340736f;

template <int HeadDim, int WavesPerBlock = kDefaultWaves>
struct FlashDecodeLdsBudget {
    static_assert(k5v4_hd_ok(HeadDim), "HeadDim must be 64, 128, or 256");
    static_assert(WavesPerBlock >= 1 && WavesPerBlock <= 8,
                  "WavesPerBlock must be in [1, 8]");
    // Multi-wave split reduction buffers: m_s[W], l_s[W], o_s[W][HeadDim]
    static constexpr std::size_t kBytes =
        (WavesPerBlock <= 1)
            ? 0u
            : (static_cast<std::size_t>(WavesPerBlock) *
               static_cast<std::size_t>(HeadDim + 2) * sizeof(float));
    static_assert(kBytes <= kMaxLdsBytes,
                  "Flash-Decode LDS footprint exceeds 8 KiB budget");
};

// -----------------------------------------------------------------------------
// Shared Split-KV Partition & Parameter Structs
// -----------------------------------------------------------------------------
STRATA_FD_HD void split_kv_range(int64_t seq_len,
                                 int n_splits,
                                 int split_idx,
                                 int64_t& pos_begin,
                                 int64_t& pos_end) noexcept {
    if (seq_len <= 0 || n_splits <= 0 || split_idx < 0 || split_idx >= n_splits) {
        pos_begin = 0;
        pos_end   = 0;
        return;
    }
    const int64_t chunk = (seq_len + n_splits - 1) / n_splits;
    pos_begin = static_cast<int64_t>(split_idx) * chunk;
    pos_end   = pos_begin + chunk;
    if (pos_begin > seq_len) pos_begin = seq_len;
    if (pos_end > seq_len)   pos_end   = seq_len;
}

STRATA_FD_HD float neg_inf_f32() noexcept {
    uint32_t bits = 0xff800000u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

STRATA_FD_HD bool is_finite_f32(float x) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

struct FlashDecodeConfig {
    int   n_q_heads      = 16;
    int   n_kv_heads     = 1;
    int   head_dim       = 256;
    int64_t seq_len      = 0;
    int   n_splits       = 1;
    int   kv_sink_tokens = kDefaultSinkTokens;
    float sm_scale       = 0.0f;  // 0 => auto 1 / sqrt(head_dim)
};

STRATA_FD_HD float effective_sm_scale(const FlashDecodeConfig& cfg) noexcept {
    if (cfg.sm_scale > 0.0f) return cfg.sm_scale;
    return 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
}

// Persistent extra scratch bytes required by Flash-Decode kernels.
// Caller owns all split-KV partial buffers; zero hidden/static scratch.
STRATA_FD_HD constexpr std::size_t flash_decode_persistent_scratch_bytes() noexcept {
    return 0u;
}

// Workspace sizing helper for caller-allocated split-KV partial buffers.
STRATA_FD_HD constexpr std::size_t flash_decode_partial_o_elems(int n_q_heads,
                                                                int n_splits,
                                                                int head_dim) noexcept {
    return static_cast<std::size_t>(n_q_heads) *
           static_cast<std::size_t>(n_splits) *
           static_cast<std::size_t>(head_dim);
}

STRATA_FD_HD constexpr std::size_t flash_decode_partial_lse_elems(int n_q_heads,
                                                                  int n_splits) noexcept {
    return static_cast<std::size_t>(n_q_heads) *
           static_cast<std::size_t>(n_splits);
}

// -----------------------------------------------------------------------------
// AMD HIP Wave32 Device Kernels (gfx1101, ROCm 10.2)
// -----------------------------------------------------------------------------
#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32,
              "gfx1101_kv_k5v4_flash_decode.cuh requires Wave32");
#endif

// ---- Pure Wave32 DPP Butterfly Reductions (gfx1101) ----
template <int Off, bool ZeroOOB = false>
STRATA_FD_DEV int32_t dpp_xor_i32(int32_t v) noexcept {
    static_assert(Off == 1 || Off == 2 || Off == 4 || Off == 8 || Off == 16);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    if constexpr (ZeroOOB) {
        if constexpr (Off == 16) {
            return static_cast<int32_t>(
                __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xfedcba98u, false, true));
        } else {
            return __builtin_amdgcn_update_dpp(0, v, 0x160 | Off, 0xF, 0xF, true);
        }
    } else {
        if constexpr (Off == 16) {
            return static_cast<int32_t>(
                __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false));
        } else {
            return __builtin_amdgcn_update_dpp(v, v, 0x160 | Off, 0xF, 0xF, false);
        }
    }
#else
    return __shfl_xor_sync(0xffffffffull, v, Off, kWaveSize);
#endif
}

template <int Off, bool ZeroOOB = false>
STRATA_FD_DEV float dpp_xor_f32(float v) noexcept {
    return __builtin_bit_cast(float, dpp_xor_i32<Off, ZeroOOB>(__builtin_bit_cast(int32_t, v)));
}

STRATA_FD_DEV float wave32_dpp_sum_f32(float v) noexcept {
    v += dpp_xor_f32<16, true>(v);
    v += dpp_xor_f32<8, true>(v);
    v += dpp_xor_f32<4, true>(v);
    v += dpp_xor_f32<2, true>(v);
    v += dpp_xor_f32<1, true>(v);
    return v;
}

STRATA_FD_DEV float wave32_dpp_max_f32(float v) noexcept {
    v = fmaxf(v, dpp_xor_f32<16>(v));
    v = fmaxf(v, dpp_xor_f32<8>(v));
    v = fmaxf(v, dpp_xor_f32<4>(v));
    v = fmaxf(v, dpp_xor_f32<2>(v));
    v = fmaxf(v, dpp_xor_f32<1>(v));
    return v;
}

STRATA_FD_DEV float fast_exp2_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out = 0.0f;
    __asm__("v_exp_f32 %0, %1" : "=v"(out) : "v"(x));
    return out;
#else
    return exp2f(x);
#endif
}

// On-the-fly k5v4 V dequantization into registers (lane holds [lane*VPL .. +VPL)).
template <int HD>
STRATA_FD_DEV void k5v4_dequant_v_wave32(const K5v4Pools& pools,
                                         int64_t pos,
                                         int kvh,
                                         int n_kv_heads,
                                         int lane,
                                         float (&v_out)[HD / 32]) noexcept {
    constexpr int VPL = HD / 32;
    const int dd = lane * VPL;
    if (pools.v_sink != nullptr && kv_is_sink_pos(pos, pools.kv_sink_tokens)) {
        const uint16_t* sp = pools.v_sink + kv_sink_row_offset(pos, kvh, n_kv_heads, HD) + dd;
        #pragma unroll
        for (int k = 0; k < VPL; ++k) {
            v_out[k] = bf16_to_f32(sp[k]);
        }
        return;
    }
    const int64_t row = k5v4_pool_row(pools, pos, kvh, n_kv_heads);
    if (row < 0) {
        #pragma unroll
        for (int k = 0; k < VPL; ++k) v_out[k] = 0.0f;
        return;
    }
    const uint8_t* r = pools.v_k4 + row * k5v4_v_row_bytes(HD);
    const uint64_t hdr = *reinterpret_cast<const uint64_t*>(r + k5v4_hdr_offset(HD, true));
    const int mode = static_cast<int>((hdr >> 15) & 1u);
    const float s_vec = f16_bits_to_f32(static_cast<uint16_t>(hdr & 0x7FFFu));
    const uint32_t r_g = static_cast<uint32_t>((hdr >> (16 + 6 * (dd >> 5))) & 0x3Fu);
    const float s_g = s_vec * (static_cast<float>(r_g) * (1.0f / 63.0f));
    uint32_t packed_v = 0u;
    if constexpr (VPL == 8) {
        __builtin_memcpy(&packed_v, r + (dd >> 1), sizeof(uint32_t));
    }
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        const uint32_t u = (VPL == 8)
            ? ((packed_v >> (k * 4)) & 0x0Fu)
            : ((static_cast<uint32_t>(r[(dd + k) >> 1]) >> (((dd + k) & 1) * 4)) & 0x0Fu);
        v_out[k] = k5v4_level(4, mode, static_cast<int>(u)) * s_g;
    }
}

// -----------------------------------------------------------------------------
// Stage 1: Fused Split-KV Flash-Decode Kernel (k5v4 + Sink-16 + Wave32 DPP)
//   Grid:  (n_q_heads, n_splits)
//   Block: (WavesPerBlock * 32)
//   LDS:   0 B (WavesPerBlock==1) or WavesPerBlock*(HD+2)*4 B (<= 8 KiB)
//   Outputs (in rotated domain):
//     partial_o   [n_q_heads, n_splits, HD]  (normalized by split's l_split)
//     partial_lse [n_q_heads, n_splits]      (m_split + log(l_split), or -inf)
// -----------------------------------------------------------------------------
template <int HD, int WavesPerBlock = kDefaultWaves>
__global__ void __launch_bounds__(WavesPerBlock * 32, 4)
k5v4_flash_decode_stage1_kernel(K5v4Pools pools,
                                const float* __restrict__ q_unrot,   // [n_q_heads, HD]
                                float* __restrict__ partial_o,       // [n_q_heads, n_splits, HD]
                                float* __restrict__ partial_lse,     // [n_q_heads, n_splits]
                                int n_q_heads,
                                int n_kv_heads,
                                int64_t seq_len,
                                int n_splits,
                                float sm_scale) {
    static_assert(k5v4_hd_ok(HD), "HD must be 64, 128, or 256");
    using LdsCheck = FlashDecodeLdsBudget<HD, WavesPerBlock>;
    (void) sizeof(LdsCheck);

    constexpr int VPL = HD / 32;

    const int qh        = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int tid       = static_cast<int>(threadIdx.x);
    const int wave_id   = tid >> 5;
    const int lane      = tid & 31;

    if (qh >= n_q_heads || split_idx >= n_splits) return;
    const int gqa = n_q_heads / n_kv_heads;
    const int kvh = qh / gqa;

    int64_t pos_begin = 0;
    int64_t pos_end   = 0;
    split_kv_range(seq_len, n_splits, split_idx, pos_begin, pos_end);

    const std::size_t lse_idx =
        static_cast<std::size_t>(qh) * static_cast<std::size_t>(n_splits) +
        static_cast<std::size_t>(split_idx);
    float* out_o = partial_o + lse_idx * static_cast<std::size_t>(HD);

    if (pos_begin >= pos_end) {
        if (tid == 0) partial_lse[lse_idx] = neg_inf_f32();
        for (int d = tid; d < HD; d += WavesPerBlock * 32) {
            out_o[d] = 0.0f;
        }
        return;
    }

    // Load Q and rotate into Sylvester Hadamard domain once per wave (zero LDS).
    float q_rot[VPL];
    const float* q_src = q_unrot + static_cast<std::size_t>(qh) * HD + lane * VPL;
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        q_rot[k] = q_src[k];
    }
    fwht_signed_wave32_contig<HD>(q_rot, lane, false);

    // Online softmax running state per wave.
    float m_acc = neg_inf_f32();
    float l_acc = 0.0f;
    float o_acc[VPL];
    #pragma unroll
    for (int k = 0; k < VPL; ++k) o_acc[k] = 0.0f;

    // Strided loop over this split's KV positions (exact Sink-16 bypass + k5v4 dequant).
    for (int64_t pos = pos_begin + wave_id; pos < pos_end; pos += WavesPerBlock) {
        if (!kv_is_sink_pos(pos, pools.kv_sink_tokens) && k5v4_pool_row(pools, pos, kvh, n_kv_heads) < 0) continue;
        const float dot = k5v4_decode_qk_dot_wave32<HD>(q_rot, pools, pos, kvh, n_kv_heads, lane);
        const float score = dot * sm_scale;
        if (!isfinite(score)) continue;

        const float m_new = fmaxf(m_acc, score);
        const float alpha = (l_acc == 0.0f) ? 0.0f : fast_exp2_f32((m_acc - m_new) * kLog2E);
        const float p     = fast_exp2_f32((score - m_new) * kLog2E);
        l_acc = l_acc * alpha + p;
        m_acc = m_new;

        float v_rot[VPL];
        k5v4_dequant_v_wave32<HD>(pools, pos, kvh, n_kv_heads, lane, v_rot);
        #pragma unroll
        for (int k = 0; k < VPL; ++k) {
            o_acc[k] = fmaf(o_acc[k], alpha, p * v_rot[k]);
        }
    }

    if constexpr (WavesPerBlock == 1) {
        if (l_acc > 0.0f) {
            const float inv_l = 1.0f / l_acc;
            #pragma unroll
            for (int k = 0; k < VPL; ++k) {
                out_o[lane * VPL + k] = o_acc[k] * inv_l;
            }
            if (lane == 0) {
                partial_lse[lse_idx] = m_acc + logf(l_acc);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < VPL; ++k) out_o[lane * VPL + k] = 0.0f;
            if (lane == 0) partial_lse[lse_idx] = neg_inf_f32();
        }
    } else {
        // Multi-wave split reduction via <= 8 KiB LDS (4128 B @ HD=256, W=4).
        __shared__ __align__(16) float s_m[WavesPerBlock];
        __shared__ __align__(16) float s_l[WavesPerBlock];
        __shared__ __align__(16) float s_o[WavesPerBlock][HD];

        if (lane == 0) {
            s_m[wave_id] = m_acc;
            s_l[wave_id] = l_acc;
        }
        #pragma unroll
        for (int k = 0; k < VPL; ++k) {
            s_o[wave_id][lane * VPL + k] = o_acc[k];
        }
        __syncthreads();

        if (wave_id == 0) {
            float m_split = neg_inf_f32();
            #pragma unroll
            for (int w = 0; w < WavesPerBlock; ++w) {
                if (s_l[w] > 0.0f) m_split = fmaxf(m_split, s_m[w]);
            }
            float l_split = 0.0f;
            float o_split[VPL];
            #pragma unroll
            for (int k = 0; k < VPL; ++k) o_split[k] = 0.0f;

            #pragma unroll
            for (int w = 0; w < WavesPerBlock; ++w) {
                if (s_l[w] > 0.0f) {
                    const float scale = fast_exp2_f32((s_m[w] - m_split) * kLog2E);
                    l_split += s_l[w] * scale;
                    #pragma unroll
                    for (int k = 0; k < VPL; ++k) {
                        o_split[k] = fmaf(s_o[w][lane * VPL + k], scale, o_split[k]);
                    }
                }
            }
            if (l_split > 0.0f) {
                const float inv_l = 1.0f / l_split;
                #pragma unroll
                for (int k = 0; k < VPL; ++k) {
                    out_o[lane * VPL + k] = o_split[k] * inv_l;
                }
                if (lane == 0) {
                    partial_lse[lse_idx] = m_split + logf(l_split);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < VPL; ++k) out_o[lane * VPL + k] = 0.0f;
                if (lane == 0) partial_lse[lse_idx] = neg_inf_f32();
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 2: Split-KV Log-Sum-Exp Combine Kernel + Single Inverse FWHT
//   Grid:  (n_q_heads)
//   Block: (32) — 1 Wave32, 0 B LDS
// -----------------------------------------------------------------------------
template <int HD>
__global__ void __launch_bounds__(32, 8)
k5v4_flash_decode_combine_kernel(const float* __restrict__ partial_o,    // [n_q_heads, n_splits, HD]
                                 const float* __restrict__ partial_lse,  // [n_q_heads, n_splits]
                                 float* __restrict__ out,                // [n_q_heads, HD]
                                 int n_q_heads,
                                 int n_splits) {
    static_assert(k5v4_hd_ok(HD), "HD must be 64, 128, or 256");
    constexpr int VPL = HD / 32;

    const int qh   = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (qh >= n_q_heads) return;

    const std::size_t base_lse = static_cast<std::size_t>(qh) * static_cast<std::size_t>(n_splits);

    // Parallel Wave32 DPP max over all split LSEs.
    float local_max = neg_inf_f32();
    for (int s = lane; s < n_splits; s += 32) {
        local_max = fmaxf(local_max, partial_lse[base_lse + s]);
    }
    const float m_global = wave32_dpp_max_f32(local_max);

    float o_rot[VPL];
    #pragma unroll
    for (int k = 0; k < VPL; ++k) o_rot[k] = 0.0f;

    float l_global = 0.0f;
    if (is_finite_f32(m_global)) {
        for (int s = 0; s < n_splits; ++s) {
            const float lse_s = partial_lse[base_lse + s];
            if (!is_finite_f32(lse_s)) continue;
            const float w = fast_exp2_f32((lse_s - m_global) * kLog2E);
            l_global += w;
            const float* po = partial_o + (base_lse + s) * static_cast<std::size_t>(HD) + lane * VPL;
            #pragma unroll
            for (int k = 0; k < VPL; ++k) {
                o_rot[k] = fmaf(po[k], w, o_rot[k]);
            }
        }
        if (l_global > 0.0f) {
            const float inv_l = 1.0f / l_global;
            #pragma unroll
            for (int k = 0; k < VPL; ++k) o_rot[k] *= inv_l;
        }
    }

    // Single inverse signed FWHT returns output to unrotated model space.
    fwht_signed_wave32_contig<HD>(o_rot, lane, true);

    float* dst = out + static_cast<std::size_t>(qh) * HD + lane * VPL;
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        dst[k] = o_rot[k];
    }
}

#endif  // defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)

// -----------------------------------------------------------------------------
// Portable C++20 Host Reference / Parity Helpers (No HIP Runtime Required)
// -----------------------------------------------------------------------------
struct HostK5v4Cache {
    int n_kv_heads     = 1;
    int head_dim       = 256;
    int64_t seq_len    = 0;
    int kv_sink_tokens = kDefaultSinkTokens;
    std::vector<uint8_t>  k_k5;    // [seq_len * n_kv_heads * k5_row_bytes]
    std::vector<uint8_t>  v_k4;    // [seq_len * n_kv_heads * v4_row_bytes]
    std::vector<uint16_t> k_sink;  // [min(seq_len, kv_sink_tokens) * n_kv_heads * head_dim] BF16 (rotated)
    std::vector<uint16_t> v_sink;  // [min(seq_len, kv_sink_tokens) * n_kv_heads * head_dim] BF16 (rotated)
};

// Host encoder: rotates FP32 K/V [seq_len, n_kv_heads, HD] via FWHT-256,
// stores Sink-16 exact BF16 for pos < kv_sink_tokens, and quantizes all rows to k5v4.
inline HostK5v4Cache build_k5v4_cache_host(const float* k_unrot,
                                           const float* v_unrot,
                                           int64_t seq_len,
                                           int n_kv_heads,
                                           int head_dim,
                                           int kv_sink_tokens = kDefaultSinkTokens) {
    HostK5v4Cache cache{};
    cache.n_kv_heads     = n_kv_heads;
    cache.head_dim       = head_dim;
    cache.seq_len        = seq_len;
    cache.kv_sink_tokens = std::min(kv_sink_tokens, kKvSinkMaxTokens);

    const int k_rb = k5v4_k_row_bytes(head_dim);
    const int v_rb = k5v4_v_row_bytes(head_dim);
    const int64_t rows = seq_len * static_cast<int64_t>(n_kv_heads);
    cache.k_k5.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(k_rb), 0);
    cache.v_k4.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(v_rb), 0);

    const int64_t sink_len = std::min<int64_t>(seq_len, cache.kv_sink_tokens);
    if (sink_len > 0) {
        const std::size_t sink_elems =
            static_cast<std::size_t>(sink_len) * static_cast<std::size_t>(n_kv_heads) *
            static_cast<std::size_t>(head_dim);
        cache.k_sink.assign(sink_elems, 0);
        cache.v_sink.assign(sink_elems, 0);
    }

    float k_rot[256] = {};
    float v_rot[256] = {};
    for (int64_t pos = 0; pos < seq_len; ++pos) {
        for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
            const int64_t row = pos * n_kv_heads + kvh;
            const float* ks = k_unrot + row * head_dim;
            const float* vs = v_unrot + row * head_dim;
            if (k5v4_hd_ok(head_dim)) {
                fwht_encode_host(ks, k_rot, head_dim);
                fwht_encode_host(vs, v_rot, head_dim);
                quantize_k5v4_row_host_hd(k_rot, head_dim, false, cache.k_k5.data() + static_cast<std::size_t>(row) * k_rb);
                quantize_k5v4_row_host_hd(v_rot, head_dim, true, cache.v_k4.data() + static_cast<std::size_t>(row) * v_rb);
                if (kv_is_sink_pos(pos, cache.kv_sink_tokens)) {
                    store_sink_bf16_row_host(cache.k_sink.data(), pos, kvh, n_kv_heads, head_dim, k_rot);
                    store_sink_bf16_row_host(cache.v_sink.data(), pos, kvh, n_kv_heads, head_dim, v_rot);
                }
            }
        }
    }
    return cache;
}

// Host Stage 1 mirror: fused Sink-16 BF16 + k5v4 on-the-fly dequant + online softmax
// over [pos_begin, pos_end) for a single (qh, split_idx).
inline void k5v4_flash_decode_stage1_host(const HostK5v4Cache& cache,
                                          const float* q_unrot,  // [n_q_heads, HD]
                                          int n_q_heads,
                                          int qh,
                                          int split_idx,
                                          int n_splits,
                                          float sm_scale,
                                          float* partial_o_out,  // [HD]
                                          float& partial_lse_out) {
    const int hd = cache.head_dim;
    const int n_kv_heads = cache.n_kv_heads;
    const int gqa = n_q_heads / n_kv_heads;
    const int kvh = qh / gqa;
    const int k_rb = k5v4_k_row_bytes(hd);
    const int v_rb = k5v4_v_row_bytes(hd);

    int64_t pos_begin = 0;
    int64_t pos_end   = 0;
    split_kv_range(cache.seq_len, n_splits, split_idx, pos_begin, pos_end);

    if (pos_begin >= pos_end) {
        partial_lse_out = neg_inf_f32();
        std::fill(partial_o_out, partial_o_out + hd, 0.0f);
        return;
    }

    float q_rot[256] = {};
    float k_rot[256] = {};
    float v_rot[256] = {};
    float o_acc[256] = {};

    fwht_encode_host(q_unrot + static_cast<std::size_t>(qh) * hd, q_rot, hd);

    float m_acc = neg_inf_f32();
    float l_acc = 0.0f;

    for (int64_t pos = pos_begin; pos < pos_end; ++pos) {
        const int64_t row = pos * n_kv_heads + kvh;
        if (!cache.k_sink.empty() && kv_is_sink_pos(pos, cache.kv_sink_tokens)) {
            load_sink_bf16_row_host(cache.k_sink.data(), pos, kvh, n_kv_heads, hd, k_rot);
            load_sink_bf16_row_host(cache.v_sink.data(), pos, kvh, n_kv_heads, hd, v_rot);
        } else {
            dequantize_k5v4_row_host_hd(cache.k_k5.data() + static_cast<std::size_t>(row) * k_rb, hd, false, k_rot);
            dequantize_k5v4_row_host_hd(cache.v_k4.data() + static_cast<std::size_t>(row) * v_rb, hd, true, v_rot);
        }

        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) {
            dot = std::fma(q_rot[d], k_rot[d], dot);
        }
        const float score = dot * sm_scale;
        const float m_new = std::max(m_acc, score);
        const float alpha = (l_acc == 0.0f) ? 0.0f : std::exp2((m_acc - m_new) * kLog2E);
        const float p     = std::exp2((score - m_new) * kLog2E);
        l_acc = l_acc * alpha + p;
        m_acc = m_new;

        for (int d = 0; d < hd; ++d) {
            o_acc[d] = std::fma(o_acc[d], alpha, p * v_rot[d]);
        }
    }

    if (l_acc > 0.0f) {
        const float inv_l = 1.0f / l_acc;
        for (int d = 0; d < hd; ++d) {
            partial_o_out[d] = o_acc[d] * inv_l;
        }
        partial_lse_out = m_acc + std::log(l_acc);
    } else {
        std::fill(partial_o_out, partial_o_out + hd, 0.0f);
        partial_lse_out = neg_inf_f32();
    }
}

// Host Stage 2 mirror: split-KV LSE combine + single inverse FWHT-256.
inline void k5v4_flash_decode_combine_host(const float* partial_o,
                                           const float* partial_lse,
                                           int n_q_heads,
                                           int n_splits,
                                           int head_dim,
                                           float* out) {
    float o_rot[256] = {};
    float o_dec[256] = {};

    for (int qh = 0; qh < n_q_heads; ++qh) {
        const std::size_t base = static_cast<std::size_t>(qh) * static_cast<std::size_t>(n_splits);
        float m_global = neg_inf_f32();
        for (int s = 0; s < n_splits; ++s) {
            m_global = std::max(m_global, partial_lse[base + s]);
        }

        std::fill(o_rot, o_rot + head_dim, 0.0f);
        float l_global = 0.0f;
        if (is_finite_f32(m_global)) {
            for (int s = 0; s < n_splits; ++s) {
                const float lse_s = partial_lse[base + s];
                if (!is_finite_f32(lse_s)) continue;
                const float w = std::exp2((lse_s - m_global) * kLog2E);
                l_global += w;
                const float* po = partial_o + (base + s) * static_cast<std::size_t>(head_dim);
                for (int d = 0; d < head_dim; ++d) {
                    o_rot[d] = std::fma(po[d], w, o_rot[d]);
                }
            }
            if (l_global > 0.0f) {
                const float inv_l = 1.0f / l_global;
                for (int d = 0; d < head_dim; ++d) o_rot[d] *= inv_l;
            }
        }

        fwht_decode_host(o_rot, o_dec, head_dim);
        std::memcpy(out + static_cast<std::size_t>(qh) * head_dim,
                    o_dec,
                    static_cast<std::size_t>(head_dim) * sizeof(float));
    }
}

// End-to-end host wrapper for parity tests.
inline void k5v4_flash_decode_host(const HostK5v4Cache& cache,
                                   const float* q_unrot,
                                   const FlashDecodeConfig& cfg,
                                   float* out) {
    const float sm_scale = effective_sm_scale(cfg);
    std::vector<float> partial_o(
        flash_decode_partial_o_elems(cfg.n_q_heads, cfg.n_splits, cfg.head_dim), 0.0f);
    std::vector<float> partial_lse(
        flash_decode_partial_lse_elems(cfg.n_q_heads, cfg.n_splits), neg_inf_f32());

    for (int qh = 0; qh < cfg.n_q_heads; ++qh) {
        for (int s = 0; s < cfg.n_splits; ++s) {
            const std::size_t idx =
                static_cast<std::size_t>(qh) * static_cast<std::size_t>(cfg.n_splits) +
                static_cast<std::size_t>(s);
            k5v4_flash_decode_stage1_host(
                cache,
                q_unrot,
                cfg.n_q_heads,
                qh,
                s,
                cfg.n_splits,
                sm_scale,
                partial_o.data() + idx * static_cast<std::size_t>(cfg.head_dim),
                partial_lse[idx]);
        }
    }
    k5v4_flash_decode_combine_host(
        partial_o.data(), partial_lse.data(), cfg.n_q_heads, cfg.n_splits, cfg.head_dim, out);
}

// Naive full-sequence FP32 GQA attention reference (two-pass softmax, unrotated).
inline void naive_fp32_attention_host(const float* q_unrot,  // [n_q_heads, HD]
                                      const float* k_unrot,  // [seq_len, n_kv_heads, HD]
                                      const float* v_unrot,  // [seq_len, n_kv_heads, HD]
                                      const FlashDecodeConfig& cfg,
                                      float* out) {          // [n_q_heads, HD]
    const int hd = cfg.head_dim;
    const int gqa = cfg.n_q_heads / cfg.n_kv_heads;
    const float sm_scale = effective_sm_scale(cfg);
    std::vector<float> scores(static_cast<std::size_t>(cfg.seq_len), 0.0f);

    for (int qh = 0; qh < cfg.n_q_heads; ++qh) {
        const int kvh = qh / gqa;
        const float* q = q_unrot + static_cast<std::size_t>(qh) * hd;

        float max_s = neg_inf_f32();
        for (int64_t pos = 0; pos < cfg.seq_len; ++pos) {
            const float* k = k_unrot + (pos * cfg.n_kv_heads + kvh) * hd;
            float dot = 0.0f;
            for (int d = 0; d < hd; ++d) dot = std::fma(q[d], k[d], dot);
            const float sc = dot * sm_scale;
            scores[static_cast<std::size_t>(pos)] = sc;
            if (sc > max_s) max_s = sc;
        }

        float sum_exp = 0.0f;
        for (int64_t pos = 0; pos < cfg.seq_len; ++pos) {
            const float e = std::exp(scores[static_cast<std::size_t>(pos)] - max_s);
            scores[static_cast<std::size_t>(pos)] = e;
            sum_exp += e;
        }

        float* o = out + static_cast<std::size_t>(qh) * hd;
        std::fill(o, o + hd, 0.0f);
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (int64_t pos = 0; pos < cfg.seq_len; ++pos) {
            const float w = scores[static_cast<std::size_t>(pos)] * inv_sum;
            const float* v = v_unrot + (pos * cfg.n_kv_heads + kvh) * hd;
            for (int d = 0; d < hd; ++d) {
                o[d] = std::fma(w, v[d], o[d]);
            }
        }
    }
}

}  // namespace strata::kernels::hip_k5v4::flash_decode

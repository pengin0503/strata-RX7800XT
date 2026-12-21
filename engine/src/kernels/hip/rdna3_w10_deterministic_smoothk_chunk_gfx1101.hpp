// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna3_w10_deterministic_smoothk_chunk_gfx1101.hpp
//
// Track 8 (Wave 10 / Session 11 Part 24):
// Port from TwelveNights/SageAttention-rocm commits cce103fc + 200b7171:
//   Deterministic Chunked `seq_mean` / `seq_absmax` SmoothK +
//   Fused `sm_scale * log2(e)` Per-Block INT8 Q/K Quantizer.
//
// Design:
//   - Guarantees 100% bit-deterministic reduction order across Wave32 blocks
//     by computing fixed-size chunk partials (kChunkSize = 64) and folding them
//     in strict canonical ascending chunk order regardless of threadblock schedule.
//   - Fuses sm_scale * kLog2E directly into Q per-block dequant scale
//       d_q = (amax_q / 127.0f) * sm_scale * kLog2E
//     for native RDNA3 `v_exp_f32` base-2 softmax.
//   - Applies SmoothK centering (K - mean(K)) prior to INT8 K quantization.
//   - Zero-padded tail safe for arbitrary non-multiple sequence lengths.
//   - Default-ON env switch: STRATA_W10_DETERMINISTIC_SMOOTHK (default 1, "0" disables).
//   - Zero extra LDS (0 B) and zero scratch (SCR = 0 B).
//   - All device inline ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     using `v_rcp_f32`, `ds_swizzle_b32`, and `v_perm_b32`, with exact C++20 host fallback.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W10_DSK_HD __host__ __device__ __forceinline__
#define STRATA_W10_DSK_D  __device__ __forceinline__
#else
#define STRATA_W10_DSK_HD inline
#define STRATA_W10_DSK_D  inline
#endif

namespace strata::kernels::w10_deterministic_smoothk_chunk {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr int kChunkSize = 64;
inline constexpr int kDefaultBlockSize = 64;
inline constexpr float kInt8Max = 127.0f;
inline constexpr float kLog2E = 1.44269504088896340736f;
inline constexpr std::size_t kExtraLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_W10_DETERMINISTIC_SMOOTHK
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled (skips SmoothK centering & log2(e) scale fusion).
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_W10_DETERMINISTIC_SMOOTHK");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Tensor Layout (HND: [H, N, D], NHD: [N, H, D])
// ============================================================================
enum class TensorLayout : uint8_t {
    HND = 0,
    NHD = 1,
};

STRATA_W10_DSK_HD std::size_t tensor_offset(TensorLayout layout,
                                            int h, int n, int d,
                                            int num_heads, int seq_len, int head_dim) noexcept {
    if (layout == TensorLayout::HND) {
        return (static_cast<std::size_t>(h) * static_cast<std::size_t>(seq_len) +
                static_cast<std::size_t>(n)) * static_cast<std::size_t>(head_dim) +
               static_cast<std::size_t>(d);
    }
    return (static_cast<std::size_t>(n) * static_cast<std::size_t>(num_heads) +
            static_cast<std::size_t>(h)) * static_cast<std::size_t>(head_dim) +
           static_cast<std::size_t>(d);
}

// ============================================================================
// Device-Guarded RDNA3 Primitives (`v_rcp_f32`, `ds_swizzle_b32`, `v_perm_b32`)
// ============================================================================
STRATA_W10_DSK_HD float rdna3_rcp_f32(float x) noexcept {
    float out = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_rcp_f32 %0, %1" : "=v"(out) : "v"(x));
#else
    out = (x != 0.0f) ? (1.0f / x) : 0.0f;
#endif
    return out;
}

template <uint16_t XorMask>
STRATA_W10_DSK_HD uint32_t rdna3_ds_swizzle_xor_b32(uint32_t val) noexcept {
    static_assert(XorMask < 32u, "Wave32 XOR mask must be in [0, 31]");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // AMD GCN/RDNA3 ds_swizzle_b32 QDMode=0 bitfield:
    //   [15] = 1, [14:10] = xor_mask, [9:5] = or_mask (0), [4:0] = and_mask (0x1f)
    constexpr uint16_t kSwizzleOffset = static_cast<uint16_t>(0x8000u | (XorMask << 10) | 0x1fu);
    uint32_t out = 0u;
    asm volatile("ds_swizzle_b32 %0, %1 offset:%2"
                 : "=v"(out)
                 : "v"(val), "i"(kSwizzleOffset));
    return out;
#else
    return val;
#endif
}

// Exact AMD ISA `v_perm_b32 dst, src0, src1, sel` semantics:
// Concatenates {src0[31:0], src1[31:0]} as bytes 0..7 (src1 is low 4 bytes,
// src0 is high 4 bytes) and selects 4 output bytes using sel[7:0], sel[15:8],
// sel[23:16], sel[31:24]. Selector >= 8 yields 0x00 or 0xFF (MSB sign fill).
STRATA_W10_DSK_HD uint32_t rdna3_perm_b32(uint32_t src0, uint32_t src1, uint32_t sel) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out = 0u;
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(out)
                 : "v"(src0), "v"(src1), "v"(sel));
    return out;
#else
    uint8_t bytes[8] = {
        static_cast<uint8_t>((src1 >> 0) & 0xFFu),
        static_cast<uint8_t>((src1 >> 8) & 0xFFu),
        static_cast<uint8_t>((src1 >> 16) & 0xFFu),
        static_cast<uint8_t>((src1 >> 24) & 0xFFu),
        static_cast<uint8_t>((src0 >> 0) & 0xFFu),
        static_cast<uint8_t>((src0 >> 8) & 0xFFu),
        static_cast<uint8_t>((src0 >> 16) & 0xFFu),
        static_cast<uint8_t>((src0 >> 24) & 0xFFu),
    };
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (i * 8)) & 0xFFu;
        uint8_t b = 0u;
        if (s < 8u) {
            b = bytes[s];
        } else {
            const uint32_t idx = (s >= 0x0Cu) ? 7u : 3u;
            b = (bytes[idx] & 0x80u) ? 0xFFu : 0x00u;
        }
        out |= (static_cast<uint32_t>(b) << (i * 8));
    }
    return out;
#endif
}

STRATA_W10_DSK_HD uint32_t pack_i8x4_perm_w10(int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    const uint32_t lo = static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8);
    const uint32_t hi = static_cast<uint32_t>(static_cast<uint8_t>(b2)) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 8);
    // Selects byte 0, 1 from src1 (lo) and byte 4, 5 from src0 (hi)
    return rdna3_perm_b32(hi, lo, 0x05040100u);
}

STRATA_W10_DSK_HD int8_t clamp_round_i8(float v) noexcept {
    const float r = std::nearbyintf(v);
    if (r >= kInt8Max) return static_cast<int8_t>(127);
    if (r <= -kInt8Max) return static_cast<int8_t>(-127);
    return static_cast<int8_t>(static_cast<int>(r));
}

// ============================================================================
// Stage-1 / Stage-2 Deterministic Chunked seq_mean & seq_absmax (chunk = 64)
// ============================================================================
struct ChunkStatsW10 {
    std::vector<float> seq_mean;    // [num_heads * head_dim]
    std::vector<float> seq_absmax;  // [num_heads * head_dim]
    int num_heads = 0;
    int seq_len = 0;
    int head_dim = 0;
    int num_chunks = 0;
    int chunk_size = kChunkSize;
};

struct ChunkPartialW10 {
    std::vector<float> sum;     // [head_dim]
    std::vector<float> absmax;  // [head_dim]
    int valid_count = 0;
};

// Computes fixed-size chunk partials for a single head and folds them in strict
// ascending chunk index order (c = 0 .. num_chunks - 1), regardless of the order
// specified in `chunk_schedule`.
// If `chunk_schedule` is null, chunks are evaluated in natural order 0..num_chunks-1.
// Guarantee: identical bit-for-bit output for ANY permutation of `chunk_schedule`.
inline ChunkStatsW10 deterministic_chunked_seq_mean_absmax_w10(
    const float* x,
    int num_heads,
    int seq_len,
    int head_dim,
    TensorLayout layout,
    const int* chunk_schedule = nullptr,
    int chunk_size = kChunkSize) {
    ChunkStatsW10 out;
    out.num_heads = num_heads;
    out.seq_len = seq_len;
    out.head_dim = head_dim;
    out.chunk_size = (chunk_size > 0) ? chunk_size : kChunkSize;

    const std::size_t hd_count =
        (num_heads > 0 && head_dim > 0)
            ? static_cast<std::size_t>(num_heads) * static_cast<std::size_t>(head_dim)
            : 0u;
    out.seq_mean.assign(hd_count, 0.0f);
    out.seq_absmax.assign(hd_count, 0.0f);

    if (x == nullptr || num_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return out;
    }

    const int cs = out.chunk_size;
    const int num_chunks = (seq_len + cs - 1) / cs;
    out.num_chunks = num_chunks;

    const float inv_seq_len = rdna3_rcp_f32(static_cast<float>(seq_len));

    for (int h = 0; h < num_heads; ++h) {
        // Stage 1: Independent per-chunk reductions (may run in any threadblock order).
        std::vector<ChunkPartialW10> partials(static_cast<std::size_t>(num_chunks));
        for (int s = 0; s < num_chunks; ++s) {
            const int c = (chunk_schedule != nullptr) ? chunk_schedule[s] : s;
            const int n_start = c * cs;
            const int n_end = std::min(n_start + cs, seq_len);

            ChunkPartialW10& p = partials[static_cast<std::size_t>(c)];
            p.sum.assign(static_cast<std::size_t>(head_dim), 0.0f);
            p.absmax.assign(static_cast<std::size_t>(head_dim), 0.0f);
            p.valid_count = (n_end > n_start) ? (n_end - n_start) : 0;

            for (int n = n_start; n < n_end; ++n) {
                for (int d = 0; d < head_dim; ++d) {
                    const float v = x[tensor_offset(layout, h, n, d, num_heads, seq_len, head_dim)];
                    p.sum[static_cast<std::size_t>(d)] += v;
                    const float av = std::fabs(v);
                    if (av > p.absmax[static_cast<std::size_t>(d)]) {
                        p.absmax[static_cast<std::size_t>(d)] = av;
                    }
                }
            }
        }

        // Stage 2: Strict canonical ascending chunk fold (0, 1, ..., num_chunks - 1).
        const std::size_t h_base = static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
        for (int d = 0; d < head_dim; ++d) {
            float acc_sum = 0.0f;
            float acc_amax = 0.0f;
            for (int c = 0; c < num_chunks; ++c) {
                const ChunkPartialW10& p = partials[static_cast<std::size_t>(c)];
                acc_sum += p.sum[static_cast<std::size_t>(d)];
                if (p.absmax[static_cast<std::size_t>(d)] > acc_amax) {
                    acc_amax = p.absmax[static_cast<std::size_t>(d)];
                }
            }
            out.seq_mean[h_base + static_cast<std::size_t>(d)] = acc_sum * inv_seq_len;
            out.seq_absmax[h_base + static_cast<std::size_t>(d)] = acc_amax;
        }
    }

    return out;
}

// ============================================================================
// Fused sm_scale * log2(e) + SmoothK Per-Block INT8 Q/K Quantizer
// ============================================================================
struct QuantizedQKW10 {
    // Quantized tensors laid out as [num_heads, num_blocks * block_size, head_dim]
    // (zero-padded for n >= seq_len inside the tail block).
    std::vector<int8_t> q_i8;
    std::vector<int8_t> k_i8;
    // Per-block dequant scales [num_heads * num_blocks].
    // When fused_log2e_applied == true:
    //   d_q = (amax_q / 127.0f) * sm_scale * kLog2E
    //   d_k = (amax_k / 127.0f)
    // So dequant_q * dequant_k == (dot(q_i8, k_i8) * d_q * d_k) == Q @ K_centered^T * sm_scale * log2(e).
    std::vector<float> q_scale;
    std::vector<float> k_scale;
    // Deterministic SmoothK mean subtracted from K [num_heads * head_dim].
    std::vector<float> k_mean;
    int num_heads = 0;
    int seq_len = 0;
    int head_dim = 0;
    int block_size = kDefaultBlockSize;
    int num_blocks = 0;
    int padded_seq_len = 0;
    float sm_scale = 0.0f;
    bool smoothk_applied = false;
    bool fused_log2e_applied = false;
};

inline QuantizedQKW10 quantize_qk_int8_fused_log2e_w10(
    const float* q,
    const float* k,
    int num_heads,
    int seq_len,
    int head_dim,
    TensorLayout layout,
    float sm_scale_override,
    bool enabled_override,
    const int* chunk_schedule = nullptr,
    int block_size = kDefaultBlockSize) {
    QuantizedQKW10 out;
    out.num_heads = num_heads;
    out.seq_len = seq_len;
    out.head_dim = head_dim;
    out.block_size = (block_size > 0) ? block_size : kDefaultBlockSize;

    if (q == nullptr || k == nullptr || num_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return out;
    }

    const float sm_scale = (sm_scale_override > 0.0f)
                               ? sm_scale_override
                               : rdna3_rcp_f32(std::sqrt(static_cast<float>(head_dim)));
    out.sm_scale = sm_scale;
    out.smoothk_applied = enabled_override;
    out.fused_log2e_applied = enabled_override;

    const int bs = out.block_size;
    const int num_blocks = (seq_len + bs - 1) / bs;
    const int padded_seq_len = num_blocks * bs;
    out.num_blocks = num_blocks;
    out.padded_seq_len = padded_seq_len;

    const std::size_t total_elems = static_cast<std::size_t>(num_heads) *
                                    static_cast<std::size_t>(padded_seq_len) *
                                    static_cast<std::size_t>(head_dim);
    const std::size_t total_blocks = static_cast<std::size_t>(num_heads) *
                                     static_cast<std::size_t>(num_blocks);
    const std::size_t hd_count = static_cast<std::size_t>(num_heads) *
                                 static_cast<std::size_t>(head_dim);

    out.q_i8.assign(total_elems, static_cast<int8_t>(0));
    out.k_i8.assign(total_elems, static_cast<int8_t>(0));
    out.q_scale.assign(total_blocks, 0.0f);
    out.k_scale.assign(total_blocks, 0.0f);

    if (enabled_override) {
        const ChunkStatsW10 k_stats = deterministic_chunked_seq_mean_absmax_w10(
            k, num_heads, seq_len, head_dim, layout, chunk_schedule, kChunkSize);
        out.k_mean = k_stats.seq_mean;
    } else {
        out.k_mean.assign(hd_count, 0.0f);
    }

    const float q_scale_factor = enabled_override
                                     ? (sm_scale * kLog2E * rdna3_rcp_f32(kInt8Max))
                                     : rdna3_rcp_f32(kInt8Max);
    const float k_scale_factor = rdna3_rcp_f32(kInt8Max);

    for (int h = 0; h < num_heads; ++h) {
        const std::size_t h_mean_base =
            static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
        const std::size_t h_out_base = static_cast<std::size_t>(h) *
                                       static_cast<std::size_t>(padded_seq_len) *
                                       static_cast<std::size_t>(head_dim);

        for (int b = 0; b < num_blocks; ++b) {
            const int n_start = b * bs;
            const int n_end = std::min(n_start + bs, seq_len);

            // Per-block absmax over VALID rows only (tail rows n >= seq_len excluded).
            float amax_q = 0.0f;
            float amax_k = 0.0f;
            for (int n = n_start; n < n_end; ++n) {
                for (int d = 0; d < head_dim; ++d) {
                    const std::size_t off =
                        tensor_offset(layout, h, n, d, num_heads, seq_len, head_dim);
                    const float qv = q[off];
                    const float kv = k[off] - out.k_mean[h_mean_base + static_cast<std::size_t>(d)];
                    const float aqv = std::fabs(qv);
                    const float akv = std::fabs(kv);
                    if (aqv > amax_q) amax_q = aqv;
                    if (akv > amax_k) amax_k = akv;
                }
            }

            const std::size_t block_idx =
                static_cast<std::size_t>(h) * static_cast<std::size_t>(num_blocks) +
                static_cast<std::size_t>(b);

            const float dq = (amax_q > 0.0f) ? (amax_q * q_scale_factor) : 0.0f;
            const float dk = (amax_k > 0.0f) ? (amax_k * k_scale_factor) : 0.0f;
            out.q_scale[block_idx] = dq;
            out.k_scale[block_idx] = dk;

            const float inv_q = (amax_q > 0.0f) ? (kInt8Max * rdna3_rcp_f32(amax_q)) : 0.0f;
            const float inv_k = (amax_k > 0.0f) ? (kInt8Max * rdna3_rcp_f32(amax_k)) : 0.0f;

            for (int n = n_start; n < n_end; ++n) {
                const std::size_t row_out =
                    h_out_base + static_cast<std::size_t>(n) * static_cast<std::size_t>(head_dim);
                for (int d = 0; d < head_dim; ++d) {
                    const std::size_t off =
                        tensor_offset(layout, h, n, d, num_heads, seq_len, head_dim);
                    const float qv = q[off];
                    const float kv = k[off] - out.k_mean[h_mean_base + static_cast<std::size_t>(d)];
                    out.q_i8[row_out + static_cast<std::size_t>(d)] = clamp_round_i8(qv * inv_q);
                    out.k_i8[row_out + static_cast<std::size_t>(d)] = clamp_round_i8(kv * inv_k);
                }
            }
            // Tail rows n in [n_end, n_start + bs) remain zero-initialized.
        }
    }

    return out;
}

// Convenience overload honoring the runtime kill-switch STRATA_W10_DETERMINISTIC_SMOOTHK.
inline QuantizedQKW10 quantize_qk_int8_fused_log2e_w10(
    const float* q,
    const float* k,
    int num_heads,
    int seq_len,
    int head_dim,
    TensorLayout layout,
    float sm_scale_override = 0.0f) {
    return quantize_qk_int8_fused_log2e_w10(
        q, k, num_heads, seq_len, head_dim, layout, sm_scale_override, env_enabled(), nullptr,
        kDefaultBlockSize);
}

}  // namespace strata::kernels::w10_deterministic_smoothk_chunk

// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
//
// @strata-tier: S
// @strata-lane: L3 (Track 6)
// Destination: engine/src/kernels/hip/gfx1101_kv_k5v4_hadamard.cuh
//
// Asymmetric 4.75 bpw Rotated KV Cache (--kv k5v4: K 5-bit / V 4-bit, g=32 6-bit
// hierarchical scale, Adaptive 2-Mode MidRise/Gauss codebook, 304 B/head @ HD=256)
// + Dynamic Attention Sink-16 BF16 retention.
//
// Locked invariants:
//   - ZERO edits to engine/include/strata/
//   - ZERO CUDA / sm_86 modifications
//   - ZERO raw v_dot4_i32_i8 inline asm (ROCm#6126)
//   - ZERO static float* s_scratch
//   - ZERO hipMalloc during HIP-Graph capture (SCR = 0 B persistent extra)
//
// Portable across host C++20 (unit tests) and AMD HIP Wave32 (gfx1101, ROCm 10.2).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_K5V4_HD __host__ __device__ __forceinline__
#define STRATA_K5V4_DEV __device__ __forceinline__
#else
#define STRATA_K5V4_HD inline
#endif

namespace strata::kernels::hip_k5v4 {

// -----------------------------------------------------------------------------
// Constants & Exact XeStrata Compatibility Identifiers
// -----------------------------------------------------------------------------
inline constexpr int kK5v4MaxHeadDim     = 256;
inline constexpr int kK5v4GroupSize      = 32;
inline constexpr int kK5v4NumClipCands   = 4;
inline constexpr int kKvSinkDefaultTokens = 4;
inline constexpr int kKvSinkMaxTokens    = 16;

// Fixed 256-bit sign mask D (splitmix64 from "I4RKV124", XeStrata kv_i4r.hpp):
// bit d set flips sign of element d before forward FWHT and after inverse FWHT.
inline constexpr uint32_t kI4rSigns[8] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
};

// Odd-symmetric Lloyd-Max N(0,1) centroids over [-1, +1] (positive half ascending).
inline constexpr float kK5v4Gauss4[8] = {
    0.047238f, 0.142695f, 0.241299f, 0.345928f,
    0.460781f, 0.593020f, 0.757745f, 1.000000f,
};

inline constexpr float kK5v4Gauss5[16] = {
    0.020620f, 0.061919f, 0.103461f, 0.145485f,
    0.188293f, 0.232246f, 0.277705f, 0.325144f,
    0.375162f, 0.428574f, 0.486604f, 0.551019f,
    0.624686f, 0.712790f, 0.826532f, 1.000000f,
};

// Clipping candidates per mode (Mode 0: MidRise, Mode 1: Gauss).
inline constexpr float kK5v4MidRiseClips[kK5v4NumClipCands] = {1.00f, 0.96f, 0.92f, 0.88f};
inline constexpr float kK5v4GaussClips[kK5v4NumClipCands]   = {1.00f, 0.95f, 0.90f, 0.85f};

// -----------------------------------------------------------------------------
// Sizing & Alignment Helpers (8-byte aligned rows for uint64_t header loads)
// -----------------------------------------------------------------------------
STRATA_K5V4_HD constexpr bool k5v4_hd_ok(int head_dim) noexcept {
    return head_dim == 64 || head_dim == 128 || head_dim == 256;
}

STRATA_K5V4_HD constexpr int k5v4_k_row_bytes(int head_dim) noexcept {
    // Low nibbles (HD/2) + 1-bit MSB plane (HD/8) + 8-byte header => 168 B @ HD=256
    return head_dim / 2 + head_dim / 8 + 8;
}

STRATA_K5V4_HD constexpr int k5v4_v_row_bytes(int head_dim) noexcept {
    // Low nibbles (HD/2) + 8-byte header => 136 B @ HD=256
    return head_dim / 2 + 8;
}

STRATA_K5V4_HD constexpr int k5v4_hdr_offset(int head_dim, bool is_v) noexcept {
    return is_v ? (head_dim / 2) : (head_dim / 2 + head_dim / 8);
}

STRATA_K5V4_HD constexpr uint64_t k5v4_cell_bytes(int n_head_kv, int head_dim) noexcept {
    return static_cast<uint64_t>(n_head_kv) *
           static_cast<uint64_t>(k5v4_k_row_bytes(head_dim) + k5v4_v_row_bytes(head_dim));
}

// -----------------------------------------------------------------------------
// Attention Sink-16 BF16 Helpers
// -----------------------------------------------------------------------------
STRATA_K5V4_HD constexpr uint64_t kv_sink_plane_bytes(int64_t n_head_kv, int64_t head_dim, int n_sink) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0 || n_sink <= 0) return 0;
    const int capped = (n_sink > kKvSinkMaxTokens) ? kKvSinkMaxTokens : n_sink;
    return static_cast<uint64_t>(capped) * static_cast<uint64_t>(n_head_kv) *
           static_cast<uint64_t>(head_dim) * sizeof(uint16_t);
}

STRATA_K5V4_HD constexpr int64_t kv_sink_row_offset(int64_t pos, int64_t kv_head, int64_t n_head_kv,
                                                    int64_t head_dim) noexcept {
    return (pos * n_head_kv + kv_head) * head_dim;
}

STRATA_K5V4_HD constexpr bool kv_is_sink_pos(int64_t pos, int n_sink) noexcept {
    return pos >= 0 && pos < n_sink;
}

// -----------------------------------------------------------------------------
// IEEE-754 FP16 & BF16 Bit Conversion (portable host + device)
// -----------------------------------------------------------------------------
STRATA_K5V4_HD uint16_t f32_to_bf16_rn(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    // NaN preservation
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

STRATA_K5V4_HD float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

STRATA_K5V4_HD uint16_t f32_to_f16_bits(float f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const __half h = __float2half_rn(f);
    return *reinterpret_cast<const uint16_t*>(&h);
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round = (mant >> (shift - 1u)) & 1u;
        return static_cast<uint16_t>(sign | ((mant >> shift) + round));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7bffu); // clamp finite max 65504
    }
    const uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    uint32_t out = sign | (static_cast<uint32_t>(exp) << 10) | half_mant;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0u)) {
        out += 1u;
    }
    return static_cast<uint16_t>(out);
#endif
}

STRATA_K5V4_HD float f16_bits_to_f32(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const __half hh = *reinterpret_cast<const __half*>(&h);
    return __half2float(hh);
#else
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03ffu;
            out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

// -----------------------------------------------------------------------------
// 64-bit Hierarchical Header Pack / Unpack
//   bits [14:0]        : positive FP16 magnitude s_vec (& 0x7FFFu)
//   bit  [15]          : mode (0 = MidRise, 1 = Lloyd-Max Gauss)
//   bits [16+6*g..+5]  : 6-bit subgroup scale ratio r_g in [0, 63] for g in [0, NGRP)
// -----------------------------------------------------------------------------
struct K5v4Header {
    uint16_t s_vec_f16 = 0;
    uint8_t  mode      = 0;
    uint8_t  r_g[8]    = {0, 0, 0, 0, 0, 0, 0, 0};
};

STRATA_K5V4_HD uint64_t pack_k5v4_hdr(uint16_t s_vec_f16, uint8_t mode, const uint8_t r_g[8], int n_groups = 8) noexcept {
    uint64_t hdr = static_cast<uint64_t>(s_vec_f16 & 0x7FFFu) |
                   (static_cast<uint64_t>(mode & 1u) << 15);
    const int ng = (n_groups > 8) ? 8 : n_groups;
    for (int g = 0; g < ng; ++g) {
        hdr |= static_cast<uint64_t>(r_g[g] & 0x3Fu) << (16 + 6 * g);
    }
    return hdr;
}

STRATA_K5V4_HD K5v4Header unpack_k5v4_hdr(uint64_t hdr, int n_groups = 8) noexcept {
    K5v4Header out{};
    out.s_vec_f16 = static_cast<uint16_t>(hdr & 0x7FFFu);
    out.mode      = static_cast<uint8_t>((hdr >> 15) & 1u);
    const int ng  = (n_groups > 8) ? 8 : n_groups;
    for (int g = 0; g < ng; ++g) {
        out.r_g[g] = static_cast<uint8_t>((hdr >> (16 + 6 * g)) & 0x3Fu);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Adaptive 2-Mode Codebook Level & Nearest-Code Encoder
// -----------------------------------------------------------------------------
STRATA_K5V4_HD bool k5v4_sign_flip(int d) noexcept {
    return ((kI4rSigns[(d >> 5) & 7] >> (d & 31)) & 1u) != 0u;
}

STRATA_K5V4_HD float k5v4_level(int bits, int mode, int u) noexcept {
    if (mode == 0) {
        if (bits == 5) return (static_cast<float>(u) - 15.5f) * (1.0f / 15.5f);
        return (static_cast<float>(u) - 7.5f) * (1.0f / 7.5f);
    }
    if (bits == 5) {
        return (u < 16) ? -kK5v4Gauss5[15 - u] : kK5v4Gauss5[u - 16];
    }
    return (u < 8) ? -kK5v4Gauss4[7 - u] : kK5v4Gauss4[u - 8];
}

STRATA_K5V4_HD int k5v4_nearest_code(int bits, int mode, float z) noexcept {
    if (mode == 0) {
        const float kk  = (bits == 5) ? 15.5f : 7.5f;
        const float off = (bits == 5) ? 16.0f : 8.0f;
        const float hi  = (bits == 5) ? 31.0f : 15.0f;
        float v = z * kk + off;
        if (v < 0.0f) v = 0.0f;
        if (v > hi) v = hi;
        return static_cast<int>(v);
    }
    const float a = (z < 0.0f) ? -z : z;
    int lo = 0;
    if (bits == 5) {
        for (int st = 8; st >= 1; st >>= 1) {
            if (kK5v4Gauss5[lo + st] < a) lo += st;
        }
        int idx = lo;
        if (lo + 1 < 16) {
            const float d0 = (a > kK5v4Gauss5[lo]) ? (a - kK5v4Gauss5[lo]) : (kK5v4Gauss5[lo] - a);
            const float d1 = (a > kK5v4Gauss5[lo + 1]) ? (a - kK5v4Gauss5[lo + 1]) : (kK5v4Gauss5[lo + 1] - a);
            if (d1 < d0) idx = lo + 1;
        }
        return (z < 0.0f) ? (15 - idx) : (16 + idx);
    }
    for (int st = 4; st >= 1; st >>= 1) {
        if (kK5v4Gauss4[lo + st] < a) lo += st;
    }
    int idx = lo;
    if (lo + 1 < 8) {
        const float d0 = (a > kK5v4Gauss4[lo]) ? (a - kK5v4Gauss4[lo]) : (kK5v4Gauss4[lo] - a);
        const float d1 = (a > kK5v4Gauss4[lo + 1]) ? (a - kK5v4Gauss4[lo + 1]) : (kK5v4Gauss4[lo + 1] - a);
        if (d1 < d0) idx = lo + 1;
    }
    return (z < 0.0f) ? (7 - idx) : (8 + idx);
}

// -----------------------------------------------------------------------------
// Signed Sylvester Hadamard Transform (FWHT-256) - Host Reference
//   Forward: y = H D x / sqrt(256) = H D x / 16
//   Inverse: x = D H y / sqrt(256) = D H y / 16
// -----------------------------------------------------------------------------
inline void fwht_encode_host(const float* in, float* out, int hd) noexcept {
    if (!k5v4_hd_ok(hd)) return;
    const float inv_sqrt_hd = (hd == 256) ? 0.0625f : ((hd == 128) ? 0.08838834764831845f : 0.125f);
    for (int d = 0; d < hd; ++d) {
        out[d] = (k5v4_sign_flip(d) ? -in[d] : in[d]) * inv_sqrt_hd;
    }
    for (int len = 1; len < hd; len <<= 1) {
        for (int i = 0; i < hd; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float u = out[i + j];
                const float v = out[i + j + len];
                out[i + j]       = u + v;
                out[i + j + len] = u - v;
            }
        }
    }
}

inline void fwht_decode_host(const float* in, float* out, int hd) noexcept {
    if (!k5v4_hd_ok(hd)) return;
    const float inv_sqrt_hd = (hd == 256) ? 0.0625f : ((hd == 128) ? 0.08838834764831845f : 0.125f);
    for (int d = 0; d < hd; ++d) {
        out[d] = in[d] * inv_sqrt_hd;
    }
    for (int len = 1; len < hd; len <<= 1) {
        for (int i = 0; i < hd; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float u = out[i + j];
                const float v = out[i + j + len];
                out[i + j]       = u + v;
                out[i + j + len] = u - v;
            }
        }
    }
    for (int d = 0; d < hd; ++d) {
        if (k5v4_sign_flip(d)) out[d] = -out[d];
    }
}

inline void fwht256_encode_host(const float in[256], float out[256]) noexcept {
    fwht_encode_host(in, out, 256);
}

inline void fwht256_decode_host(const float in[256], float out[256]) noexcept {
    fwht_decode_host(in, out, 256);
}

// -----------------------------------------------------------------------------
// Host Row Quantize / Dequantize (K 5-bit = 168 B, V 4-bit = 136 B @ HD=256)
// -----------------------------------------------------------------------------
inline void quantize_k5v4_row_host_hd(const float* y, int hd, bool is_v, uint8_t* dst) noexcept {
    if (!k5v4_hd_ok(hd)) return;
    const int ngrp = hd / kK5v4GroupSize;
    const int cbits = is_v ? 4 : 5;
    const int row_bytes = is_v ? k5v4_v_row_bytes(hd) : k5v4_k_row_bytes(hd);
    const int hdr_off = k5v4_hdr_offset(hd, is_v);

    std::memset(dst, 0, static_cast<size_t>(row_bytes));
    float am_g[8] = {0};
    float am_vec = 0.0f;
    for (int g = 0; g < ngrp; ++g) {
        float m = 0.0f;
        for (int j = 0; j < kK5v4GroupSize; ++j) {
            const float a = std::fabs(y[g * kK5v4GroupSize + j]);
            if (a > m) m = a;
        }
        am_g[g] = m;
        if (m > am_vec) am_vec = m;
    }
    if (am_vec <= 0.0f) return;

    uint8_t r_g[8] = {0};
    for (int g = 0; g < ngrp; ++g) {
        if (am_g[g] <= 0.0f) {
            r_g[g] = 0;
        } else {
            const float rr = std::rint(63.0f * am_g[g] / am_vec);
            r_g[g] = static_cast<uint8_t>(std::min(63.0f, std::max(1.0f, rr)));
        }
    }

    int best_mode = 0;
    uint16_t best_sh = 0;
    float best_err = 0.0f;
    for (int mode = 0; mode < 2; ++mode) {
        const float* clips = (mode == 0) ? kK5v4MidRiseClips : kK5v4GaussClips;
        for (int cj = 0; cj < kK5v4NumClipCands; ++cj) {
            const uint16_t sh = f32_to_f16_bits(std::min(am_vec * clips[cj], 65504.0f)) & 0x7FFFu;
            const float s_vec = f16_bits_to_f32(sh);
            float err = 0.0f;
            for (int g = 0; g < ngrp; ++g) {
                const float s_g = s_vec * (static_cast<float>(r_g[g]) * (1.0f / 63.0f));
                const float inv = (s_g > 0.0f) ? (1.0f / s_g) : 0.0f;
                for (int j = 0; j < kK5v4GroupSize; ++j) {
                    const float yv = y[g * kK5v4GroupSize + j];
                    const int u = k5v4_nearest_code(cbits, mode, yv * inv);
                    const float q = k5v4_level(cbits, mode, u);
                    const float diff = std::fma(q, s_g, -yv);
                    err = std::fma(diff, diff, err);
                }
            }
            if ((mode == 0 && cj == 0) || err < best_err) {
                best_err = err;
                best_mode = mode;
                best_sh = sh;
            }
        }
    }

    const float s_vec = f16_bits_to_f32(best_sh);
    for (int d = 0; d < hd; ++d) {
        const int g = d >> 5;
        const float s_g = s_vec * (static_cast<float>(r_g[g]) * (1.0f / 63.0f));
        const float inv = (s_g > 0.0f) ? (1.0f / s_g) : 0.0f;
        const int u = k5v4_nearest_code(cbits, best_mode, y[d] * inv);
        dst[d >> 1] |= static_cast<uint8_t>((u & 0x0Fu) << ((d & 1) * 4));
        if (!is_v && (u & 0x10) != 0) {
            dst[hd / 2 + (d >> 3)] |= static_cast<uint8_t>(1u << (d & 7));
        }
    }
    const uint64_t hdr = pack_k5v4_hdr(best_sh, static_cast<uint8_t>(best_mode), r_g, ngrp);
    std::memcpy(dst + hdr_off, &hdr, sizeof(hdr));
}

inline void quantize_k5v4_row_host(const float y[256], bool is_v, uint8_t* dst) noexcept {
    quantize_k5v4_row_host_hd(y, 256, is_v, dst);
}

inline void dequantize_k5v4_row_host_hd(const uint8_t* src, int hd, bool is_v, float* out) noexcept {
    if (!k5v4_hd_ok(hd)) return;
    const int ngrp = hd / kK5v4GroupSize;
    const int cbits = is_v ? 4 : 5;
    uint64_t hdr_raw = 0;
    std::memcpy(&hdr_raw, src + k5v4_hdr_offset(hd, is_v), sizeof(hdr_raw));
    const K5v4Header hdr = unpack_k5v4_hdr(hdr_raw, ngrp);
    const float s_vec = f16_bits_to_f32(hdr.s_vec_f16);
    for (int d = 0; d < hd; ++d) {
        const int g = d >> 5;
        const float s_g = s_vec * (static_cast<float>(hdr.r_g[g]) * (1.0f / 63.0f));
        uint32_t u = (static_cast<uint32_t>(src[d >> 1]) >> ((d & 1) * 4)) & 0x0Fu;
        if (!is_v) {
            u |= ((static_cast<uint32_t>(src[hd / 2 + (d >> 3)]) >> (d & 7)) & 1u) << 4;
        }
        out[d] = k5v4_level(cbits, static_cast<int>(hdr.mode), static_cast<int>(u)) * s_g;
    }
}

inline void dequantize_k5v4_row_host(const uint8_t* src, bool is_v, float out[256]) noexcept {
    dequantize_k5v4_row_host_hd(src, 256, is_v, out);
}

// Convenience aliases matching Track 6 spec
inline void quantize_k5_host(const float y[256], uint8_t dst[168]) noexcept { quantize_k5v4_row_host(y, false, dst); }
inline void dequantize_k5_host(const uint8_t src[168], float out[256]) noexcept { dequantize_k5v4_row_host(src, false, out); }
inline void quantize_v4_host(const float y[256], uint8_t dst[136]) noexcept { quantize_k5v4_row_host(y, true, dst); }
inline void dequantize_v4_host(const uint8_t src[136], float out[256]) noexcept { dequantize_k5v4_row_host(src, true, out); }

// Sink-16 BF16 row store/load helpers
inline void store_sink_bf16_row_host(uint16_t* sink_plane, int64_t pos, int64_t kv_head,
                                     int64_t n_head_kv, int64_t head_dim, const float* rotated) noexcept {
    uint16_t* dst = sink_plane + kv_sink_row_offset(pos, kv_head, n_head_kv, head_dim);
    for (int64_t d = 0; d < head_dim; ++d) {
        dst[d] = f32_to_bf16_rn(rotated[d]);
    }
}

inline void load_sink_bf16_row_host(const uint16_t* sink_plane, int64_t pos, int64_t kv_head,
                                    int64_t n_head_kv, int64_t head_dim, float* out) noexcept {
    const uint16_t* src = sink_plane + kv_sink_row_offset(pos, kv_head, n_head_kv, head_dim);
    for (int64_t d = 0; d < head_dim; ++d) {
        out[d] = bf16_to_f32(src[d]);
    }
}

// -----------------------------------------------------------------------------
// AMD HIP Wave32 Kernels (gfx1101, ROCm 10.2)
//   - No raw v_dot4_i32_i8 asm
//   - No static float* s_scratch
//   - No hipMalloc (all buffers caller-owned & pre-allocated)
// -----------------------------------------------------------------------------
#if defined(__HIP_PLATFORM_AMD__)

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "gfx1101_kv_k5v4_hadamard.cuh requires Wave32");
#endif

struct K5v4Pools {
    uint8_t*       k_k5           = nullptr; // [rows, 168 B @ HD=256]
    uint8_t*       v_k4           = nullptr; // [rows, 136 B @ HD=256]
    uint16_t*      k_sink         = nullptr; // [kv_sink_tokens, n_kv_heads, HD] BF16 (rotated)
    uint16_t*      v_sink         = nullptr; // [kv_sink_tokens, n_kv_heads, HD] BF16 (rotated)
    const int32_t* page_table     = nullptr; // optional; nullptr => contiguous [pos][kv_head]
    int            page_size      = 4;
    int            kv_sink_tokens = kKvSinkDefaultTokens;
};

STRATA_K5V4_DEV int64_t k5v4_pool_row(const K5v4Pools& p, int64_t pos, int kvh, int n_kv_heads) noexcept {
    if (p.page_table == nullptr) {
        return pos * static_cast<int64_t>(n_kv_heads) + kvh;
    }
    if (p.page_size <= 0) return -1;
    const int64_t pg_idx = (p.page_size == 4) ? (pos >> 2) : (pos / p.page_size);
    const int64_t pg_off = (p.page_size == 4) ? (pos & 3)  : (pos % p.page_size);
    const int64_t page   = static_cast<int64_t>(__ldg(p.page_table + pg_idx));
    if (page < 0) return -1;
    return (page * n_kv_heads + kvh) * p.page_size + pg_off;
}

STRATA_K5V4_DEV float k5v4_wave_max(float v, int width = 32) noexcept {
    for (int offset = 1; offset < width; offset <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffull, v, offset);
        v = fmaxf(v, o);
    }
    return v;
}

STRATA_K5V4_DEV float k5v4_wave_sum(float v, int width = 32) noexcept {
    for (int offset = 1; offset < width; offset <<= 1) {
        v += __shfl_xor_sync(0xffffffffull, v, offset);
    }
    return v;
}

// Signed Sylvester Hadamard transform (Wave32, zero-LDS register butterflies).
// Lane `lane` holds contiguous elements [lane*VPL .. (lane+1)*VPL).
template <int HD>
STRATA_K5V4_DEV void fwht_signed_wave32_contig(float (&y)[HD / 32], int lane, bool inverse) noexcept {
    static_assert(HD == 64 || HD == 128 || HD == 256, "HD must be 64, 128, or 256");
    constexpr int VPL = HD / 32;
    constexpr float kInvSqrt = (HD == 64) ? 0.125f : (HD == 128) ? 0.08838834764831845f : 0.0625f;

    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        const float s = (!inverse && k5v4_sign_flip(lane * VPL + k)) ? -kInvSqrt : kInvSqrt;
        y[k] *= s;
    }
    // Local register butterflies inside each lane
    #pragma unroll
    for (int len = 1; len < VPL; len <<= 1) {
        #pragma unroll
        for (int i = 0; i < VPL; i += (len << 1)) {
            #pragma unroll
            for (int j = 0; j < len; ++j) {
                const float u = y[i + j];
                const float v = y[i + j + len];
                y[i + j]       = u + v;
                y[i + j + len] = u - v;
            }
        }
    }
    // Cross-lane Wave32 butterflies via __shfl_xor_sync
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const bool upper = (lane & offset) != 0;
        #pragma unroll
        for (int k = 0; k < VPL; ++k) {
            const float partner = __shfl_xor_sync(0xffffffffull, y[k], offset);
            y[k] = upper ? (partner - y[k]) : (y[k] + partner);
        }
    }
    if (inverse) {
        #pragma unroll
        for (int k = 0; k < VPL; ++k) {
            if (k5v4_sign_flip(lane * VPL + k)) y[k] = -y[k];
        }
    }
}

// Fused K5V4 append kernel: Grid (n_kv_heads, n_tokens, 2), Block 32 (1 Wave32), zero LDS.
// z=0 packs K (5-bit, 168 B @ HD=256), z=1 packs V (4-bit, 136 B @ HD=256).
// When pos < kv_sink_tokens and sink plane != nullptr, also writes exact rotated BF16 sink.
template <int HD, bool IS_V>
__global__ void __launch_bounds__(32, 8)
kv_append_k5v4_kernel(K5v4Pools pools,
                      const float* __restrict__ in_kv,   // [n_tokens, n_kv_heads, HD]
                      const int32_t* __restrict__ pos_arr,
                      int64_t pos0,
                      int n_tokens,
                      int n_kv_heads) {
    static_assert(HD == 64 || HD == 128 || HD == 256, "HD must be 64, 128, or 256");
    constexpr int VPL       = HD / 32;
    constexpr int LPG       = 32 / VPL;
    constexpr int NGRP      = HD / 32;
    constexpr int CBITS     = IS_V ? 4 : 5;
    constexpr int ROW_BYTES = IS_V ? k5v4_v_row_bytes(HD) : k5v4_k_row_bytes(HD);
    constexpr int HDR_OFF   = k5v4_hdr_offset(HD, IS_V);

    const int kvh  = static_cast<int>(blockIdx.x);
    const int tok  = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (tok >= n_tokens || kvh >= n_kv_heads) return;

    const int64_t pos = (pos_arr != nullptr) ? static_cast<int64_t>(__ldg(pos_arr + tok)) : (pos0 + tok);
    if (pos < 0) return;
    const int64_t row = k5v4_pool_row(pools, pos, kvh, n_kv_heads);
    if (row < 0) return;

    const float* src = in_kv + (static_cast<int64_t>(tok) * n_kv_heads + kvh) * HD + lane * VPL;
    float y[VPL];
    #pragma unroll
    for (int k = 0; k < VPL; ++k) y[k] = src[k];

    fwht_signed_wave32_contig<HD>(y, lane, false);

    // Optional BF16 Sink-16 write (rotated domain)
    uint16_t* sink_dst = IS_V ? pools.v_sink : pools.k_sink;
    if (sink_dst != nullptr && kv_is_sink_pos(pos, pools.kv_sink_tokens)) {
        const int64_t soff = kv_sink_row_offset(pos, kvh, n_kv_heads, HD) + lane * VPL;
        #pragma unroll
        for (int k = 0; k < VPL; ++k) sink_dst[soff + k] = f32_to_bf16_rn(y[k]);
    }

    float am_local = 0.0f;
    #pragma unroll
    for (int k = 0; k < VPL; ++k) am_local = fmaxf(am_local, fabsf(y[k]));
    const float am_g   = k5v4_wave_max(am_local, LPG);
    const float am_vec = k5v4_wave_max(am_g, 32);

    uint8_t* dst = (IS_V ? pools.v_k4 : pools.k_k5) + row * ROW_BYTES;
    if (am_vec <= 0.0f) {
        for (int i = lane; i < ROW_BYTES; i += 32) dst[i] = 0;
        return;
    }

    const int r_g = (am_g <= 0.0f) ? 0 : static_cast<int>(fminf(63.0f, fmaxf(1.0f, rintf(63.0f * am_g / am_vec))));

    int best_mode = 0;
    uint16_t best_sh = 0;
    float best_err = 0.0f;
    for (int mode = 0; mode < 2; ++mode) {
        #pragma unroll
        for (int cj = 0; cj < 4; ++cj) {
            const float c = (mode == 0) ? kK5v4MidRiseClips[cj] : kK5v4GaussClips[cj];
            const uint16_t sh = f32_to_f16_bits(fminf(am_vec * c, 65504.0f)) & 0x7FFFu;
            const float s_vec = f16_bits_to_f32(sh);
            const float s_g   = s_vec * (static_cast<float>(r_g) * (1.0f / 63.0f));
            const float inv   = (s_g > 0.0f) ? (1.0f / s_g) : 0.0f;
            float e = 0.0f;
            #pragma unroll
            for (int k = 0; k < VPL; ++k) {
                const float q = k5v4_level(CBITS, mode, k5v4_nearest_code(CBITS, mode, y[k] * inv));
                const float d = fmaf(q, s_g, -y[k]);
                e = fmaf(d, d, e);
            }
            e = k5v4_wave_sum(e, 32);
            if ((mode == 0 && cj == 0) || e < best_err) {
                best_err  = e;
                best_mode = mode;
                best_sh   = sh;
            }
        }
    }

    const float s_vec = f16_bits_to_f32(best_sh);
    const float s_g   = s_vec * (static_cast<float>(r_g) * (1.0f / 63.0f));
    const float inv   = (s_g > 0.0f) ? (1.0f / s_g) : 0.0f;
    uint32_t lo_pack = 0u;
    uint32_t msb_byte = 0u;
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        const uint32_t u = static_cast<uint32_t>(k5v4_nearest_code(CBITS, best_mode, y[k] * inv));
        lo_pack |= (u & 0x0Fu) << (4 * k);
        if constexpr (!IS_V) {
            msb_byte |= ((u >> 4) & 1u) << k;
        }
    }

    if constexpr (VPL == 8) {
        reinterpret_cast<uint32_t*>(dst)[lane] = lo_pack;
    } else if constexpr (VPL == 4) {
        reinterpret_cast<uint16_t*>(dst)[lane] = static_cast<uint16_t>(lo_pack);
    } else {
        dst[lane] = static_cast<uint8_t>(lo_pack);
    }

    if constexpr (!IS_V) {
        constexpr int LPB = 8 / VPL;
        msb_byte <<= (lane & (LPB - 1)) * VPL;
        #pragma unroll
        for (int o = 1; o < LPB; o <<= 1) {
            msb_byte |= __shfl_xor_sync(0xffffffffull, msb_byte, o);
        }
        if ((lane & (LPB - 1)) == 0) {
            dst[HD / 2 + (lane * VPL) / 8] = static_cast<uint8_t>(msb_byte);
        }
    }

    uint64_t hdr = static_cast<uint64_t>(best_sh & 0x7FFFu) | (static_cast<uint64_t>(best_mode) << 15);
    #pragma unroll
    for (int g = 0; g < NGRP; ++g) {
        const int rg_g = __shfl_sync(0xffffffffull, r_g, g * LPG);
        hdr |= static_cast<uint64_t>(rg_g & 0x3Fu) << (16 + 6 * g);
    }
    if (lane == 0) {
        *reinterpret_cast<uint64_t*>(dst + HDR_OFF) = hdr;
    }
}

// Decode dot product helper (one Wave32 computes dot(q_rot, k_row) with Sink-16 bypass).
template <int HD>
STRATA_K5V4_DEV float k5v4_decode_qk_dot_wave32(const float (&q_rot)[HD / 32], const K5v4Pools& pools,
                                                int64_t pos, int kvh, int n_kv_heads, int lane) noexcept {
    constexpr int VPL = HD / 32;
    float acc = 0.0f;
    if (pools.k_sink != nullptr && kv_is_sink_pos(pos, pools.kv_sink_tokens)) {
        const uint16_t* sp = pools.k_sink + kv_sink_row_offset(pos, kvh, n_kv_heads, HD) + lane * VPL;
        #pragma unroll
        for (int k = 0; k < VPL; ++k) {
            acc = fmaf(q_rot[k], bf16_to_f32(sp[k]), acc);
        }
        return k5v4_wave_sum(acc, 32);
    }
    const int64_t row = k5v4_pool_row(pools, pos, kvh, n_kv_heads);
    if (row < 0) return 0.0f;
    const uint8_t* r = pools.k_k5 + row * k5v4_k_row_bytes(HD);
    const uint64_t hdr = *reinterpret_cast<const uint64_t*>(r + k5v4_hdr_offset(HD, false));
    const int mode = static_cast<int>((hdr >> 15) & 1u);
    const float s_vec = f16_bits_to_f32(static_cast<uint16_t>(hdr & 0x7FFFu));
    const int dd = lane * VPL;
    const uint32_t r_g = static_cast<uint32_t>((hdr >> (16 + 6 * (dd >> 5))) & 0x3Fu);
    const float s_g = s_vec * (static_cast<float>(r_g) * (1.0f / 63.0f));
    uint32_t packed_lo = 0u;
    uint32_t msb_byte = 0u;
    if constexpr (VPL == 8) {
        __builtin_memcpy(&packed_lo, r + (dd >> 1), sizeof(uint32_t));
        msb_byte = static_cast<uint32_t>(r[HD / 2 + (dd >> 3)]);
    }
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        uint32_t u;
        if constexpr (VPL == 8) {
            u = ((packed_lo >> (k * 4)) & 0x0Fu) | (((msb_byte >> k) & 1u) << 4);
        } else {
            const int d = dd + k;
            u = (static_cast<uint32_t>(r[d >> 1]) >> ((d & 1) * 4)) & 0x0Fu;
            u |= ((static_cast<uint32_t>(r[HD / 2 + (d >> 3)]) >> (d & 7)) & 1u) << 4;
        }
        acc = fmaf(q_rot[k], k5v4_level(5, mode, static_cast<int>(u)) * s_g, acc);
    }
    return k5v4_wave_sum(acc, 32);
}

#endif  // __HIP_PLATFORM_AMD__

}  // namespace strata::kernels::hip_k5v4

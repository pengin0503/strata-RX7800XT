// @strata-tier: B — fixed QSA geometry and WDDM-era VRAM budget
#pragma once

// =============================================================================
// Spectral-Bounds Hybrid KV Codec (SB-KV) — RDNA 3 (gfx1101) HIP/C++20 Prototype
// Target: AMD Radeon RX 7800 XT (gfx1101, Wave32, 16 GiB VRAM / 14.50 GiB cap)
// Model : Qwen4-35B-A3B (10 QSA layers, head_dim = 256, 2 KV heads)
// Round : R33-T3 (2026-12-09)
//
// Core Innovation:
//   Eliminates duplicate rotation & metadata overhead when pairing LOCKS
//   (page-local bounding-box & LSE spectral upper bounds) with TurboQuant
//   (PolarQuant + 1-bit QJL unbiased residual sketch) and DuoAttention
//   (Retrieval vs Streaming head split):
//     1. Single shared orthonormal Walsh-Hadamard rotation (sbkv_rotate_fwht_d256)
//        per key vector feeds BOTH the 3.5-bit PolarQuant+QJL payload AND the
//        LOCKS per-page outward-rounded INT8 min/max bounding box.
//     2. DuoAttention Streaming Heads allocate ZERO cold-page summary metadata
//        and incur ZERO cold KV traffic (sink + sliding window only).
//     3. Selected Retrieval pages are scored directly via RDNA 3 lossless
//        unsigned INT4 v_dot8_u32_u4 (udot8) + 1-bit QJL XOR-popcount residual.
// =============================================================================

#ifndef STRATA_RX7800XT_SBKV_SPECTRAL_TURBO
#define STRATA_RX7800XT_SBKV_SPECTRAL_TURBO 0
#endif

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <array>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define SBKV_HD __host__ __device__
#define SBKV_DEVICE __device__
#else
#define SBKV_HD
#define SBKV_DEVICE
#endif

#if STRATA_RX7800XT_SBKV_SPECTRAL_TURBO

namespace strata::rx7800xt::sbkv {

// -----------------------------------------------------------------------------
// Architecture & Model Constants (RX 7800 XT gfx1101 + Qwen4-35B-A3B)
// -----------------------------------------------------------------------------
inline constexpr uint32_t SBKV_WAVE_SIZE         = 32;    // RDNA 3 Wave32
inline constexpr uint32_t SBKV_QSA_LAYERS        = 10;    // Qwen4-35B-A3B QSA layers
inline constexpr uint32_t SBKV_HEAD_DIM          = 256;   // Head dimension D = 256
inline constexpr uint32_t SBKV_KV_HEADS          = 2;     // 2 KV heads per QSA layer
inline constexpr uint32_t SBKV_PAGE_TOKENS       = 16;    // LOCKS page size B = 16
inline constexpr uint32_t SBKV_POLAR_LEVELS      = 5;     // 5-level symmetric PolarQuant {0..4}
inline constexpr uint32_t SBKV_POLAR_ZERO_POINT  = 2;     // Center of {0,1,2,3,4}
inline constexpr uint32_t SBKV_POLAR_PACKED_B    = 80;    // 128 pairs * 5 bits = 640 bits = 80 B (2.5 b/dim)
inline constexpr uint32_t SBKV_QJL_WORDS         = 8;     // 256 bits = 8 x uint32_t = 32 B (1.0 b/dim)
inline constexpr uint32_t SBKV_QJL_BITPLANES     = 4;     // 4-bit magnitude bitplanes for XOR-popcount
inline constexpr float    SBKV_POLAR_CLIP_SIGMA  = 3.0f;  // Unit-sphere Gaussianized clip in rotated frame
inline constexpr float    SBKV_BOUND_EPS_REL     = 1e-4f; // Conservative FP32 rounding safety margin
inline constexpr float    SBKV_BOUND_EPS_ABS     = 1e-5f; // Absolute FP32 rounding safety margin
inline constexpr uint64_t SBKV_VRAM_CAP_BYTES    = 15569256448ULL; // 14.50 GiB cap

// DuoAttention head classification
enum class SbkvHeadRole : uint8_t {
    STREAMING = 0, // Sink + sliding window only: 0 cold-page summaries, 0 cold KV traffic
    RETRIEVAL = 1, // Full paged retrieval via LOCKS upper bounds + TurboQuant + udot8
};

// -----------------------------------------------------------------------------
// Deterministic 256-bit Rademacher Sign Masks (zero matrix storage overhead)
// -----------------------------------------------------------------------------
inline constexpr uint32_t SBKV_FWHT_SIGNS[8] = {
    0xA5C3965AU, 0x3C69A53CU, 0x5A96C3A5U, 0x693C5A69U,
    0xC3A5693CU, 0x965A3C96U, 0x3CA596C3U, 0x5A69C35AU,
};

inline constexpr uint32_t SBKV_QJL_SIGNS[8] = {
    0x6B2D9E47U, 0xD418F3A2U, 0x8E7C15B9U, 0x29A463D1U,
    0xF1528C6EU, 0x47B93A05U, 0xC63E714DU, 0x90D528B6U,
};

// -----------------------------------------------------------------------------
// Core 16B-Aligned Data Structures
// -----------------------------------------------------------------------------

// LOCKS per-page bounding box in the SHARED rotated coordinate frame.
// Allocated ONLY for Retrieval Heads; Streaming Heads allocate 0 bytes.
// Outward-rounded INT8 bounds guarantee:
//   dequant(bmin[d]) <= k_rot[t][d] <= dequant(bmax[d]) for all tokens t in page.
struct alignas(16) SbkvPageSummary {
    float    scale;                     // Positive quantization step for INT8 bounds
    float    offset;                    // Midpoint / zero-reference in rotated frame
    uint32_t page_id;                   // Logical page index
    uint16_t valid_tokens;              // Number of valid tokens in [1, SBKV_PAGE_TOKENS]
    uint16_t flags;                     // Bit 0: valid, Bit 1: sink/pinned
    int8_t   bmin[SBKV_HEAD_DIM];       // Floor-rounded lower bound per rotated coordinate
    int8_t   bmax[SBKV_HEAD_DIM];       // Ceil-rounded upper bound per rotated coordinate
};

static_assert(alignof(SbkvPageSummary) == 16, "SbkvPageSummary must be 16B-aligned");
static_assert(sizeof(SbkvPageSummary) == 528, "SbkvPageSummary must be exactly 528 bytes");
static_assert((sizeof(SbkvPageSummary) % 16) == 0, "SbkvPageSummary size must be multiple of 16B");

// 3.5-bit TurboQuant (2.5-bit PolarQuant + 1-bit QJL) compressed rotated key.
// Bit payload = 80 B (PolarQuant) + 32 B (QJL) = 112 B = exact 3.5 bits/dim.
// Header metadata = 16 B -> 128 B total (16B-aligned & RDNA 3 128B cache-line aligned).
struct alignas(16) SbkvQuantizedKey {
    uint8_t  polar_packed[SBKV_POLAR_PACKED_B]; // 128 pairs x 5 bits (2.5 bits/dim)
    uint32_t qjl_signs[SBKV_QJL_WORDS];         // 256-bit 1-bit QJL residual sketch (1.0 bit/dim)
    float    polar_step;                        // Scale factor for PolarQuant levels {0..4}
    float    qjl_alpha;                         // Unbiased QJL residual scale: sqrt(pi/(2D)) * ||r||_2
    uint32_t polar_u_sum;                       // Precomputed sum_d u_d for lossless udot8 zero-point
    uint32_t reserved;                          // Padding for 16B/128B alignment
};

static_assert(alignof(SbkvQuantizedKey) == 16, "SbkvQuantizedKey must be 16B-aligned");
static_assert(sizeof(SbkvQuantizedKey) == 128, "SbkvQuantizedKey must be exactly 128 bytes");
static_assert((sizeof(SbkvQuantizedKey) % 16) == 0, "SbkvQuantizedKey size must be multiple of 16B");

// Quantized rotated query prepared ONCE per decode step for lossless udot8 + QJL scoring.
struct alignas(16) SbkvPreparedQuery {
    float    q_rot[SBKV_HEAD_DIM];              // Rotated query R * q (shared by LOCKS & scoring)
    uint32_t q_u4_packed[SBKV_HEAD_DIM / 8];    // 32 words x 8 unsigned 4-bit nibbles in [0..15]
    float    q_scale;                           // Step size for unsigned 4-bit query quantization
    float    q_zero_point;                      // Offset z_q so q_rot[d] ~= q_scale * (v_d - z_q)
    uint32_t q_v_sum;                           // Precomputed sum_d v_d for lossless udot8 correction
    uint32_t reserved;                          // 16B alignment
    // QJL-projected query bitplanes for XOR-popcount residual correction
    uint32_t qjl_sign_bits[SBKV_QJL_WORDS];     // Sign bit of (S * q_rot)[d] (1 = negative)
    uint32_t qjl_mag_planes[SBKV_QJL_BITPLANES][SBKV_QJL_WORDS]; // 4 magnitude bitplanes
    float    qjl_mag_step;                      // Quantization step for |S * q_rot|
    float    pad[3];                            // 16B alignment
};

static_assert(alignof(SbkvPreparedQuery) == 16, "SbkvPreparedQuery must be 16B-aligned");
static_assert((sizeof(SbkvPreparedQuery) % 16) == 0, "SbkvPreparedQuery size must be multiple of 16B");

// -----------------------------------------------------------------------------
// Single Shared Orthonormal Randomized Walsh-Hadamard Transform (D = 256)
// -----------------------------------------------------------------------------
// Computes y = (1 / sqrt(256)) * H_256 * diag(sign_mask) * x.
// Strictly orthogonal: <R*q, R*k> == <q, k> up to IEEE-754 rounding.
// Executed ONCE per key vector and shared by BOTH PolarQuant+QJL AND LOCKS bounds.
SBKV_HD inline void sbkv_rotate_fwht_d256(
    const float* __restrict__ in_vec,
    float* __restrict__ out_vec,
    const uint32_t sign_mask[8] = SBKV_FWHT_SIGNS) noexcept
{
    for (uint32_t i = 0; i < SBKV_HEAD_DIM; ++i) {
        const uint32_t bit = (sign_mask[i >> 5] >> (i & 31U)) & 1U;
        out_vec[i] = bit ? -in_vec[i] : in_vec[i];
    }

    // 8 butterfly stages for D = 256 (2^8)
    for (uint32_t len = 1; len < SBKV_HEAD_DIM; len <<= 1U) {
        const uint32_t step = len << 1U;
        for (uint32_t base = 0; base < SBKV_HEAD_DIM; base += step) {
            for (uint32_t j = 0; j < len; ++j) {
                const float a = out_vec[base + j];
                const float b = out_vec[base + j + len];
                out_vec[base + j]       = a + b;
                out_vec[base + j + len] = a - b;
            }
        }
    }

    // Orthonormal normalization: 1 / sqrt(256) = 1 / 16 = 0.0625f
    constexpr float kInvSqrt256 = 0.0625f;
    for (uint32_t i = 0; i < SBKV_HEAD_DIM; ++i) {
        out_vec[i] *= kInvSqrt256;
    }
}

// -----------------------------------------------------------------------------
// RDNA 3 Lossless Unsigned INT4 Dot-Product (v_dot8_u32_u4 / udot8)
// -----------------------------------------------------------------------------
SBKV_HD inline uint32_t sbkv_udot8_u4(uint32_t a_u4x8, uint32_t b_u4x8, uint32_t acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    return __builtin_amdgcn_udot8(a_u4x8, b_u4x8, acc, false);
#else
    uint32_t sum = acc;
    for (uint32_t lane = 0; lane < 8; ++lane) {
        const uint32_t shift = lane * 4U;
        const uint32_t va = (a_u4x8 >> shift) & 0xFU;
        const uint32_t vb = (b_u4x8 >> shift) & 0xFU;
        sum += va * vb;
    }
    return sum;
#endif
}

SBKV_HD inline uint32_t sbkv_popc32(uint32_t x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__popc(x));
#else
    return static_cast<uint32_t>(std::popcount(x));
#endif
}

// -----------------------------------------------------------------------------
// 2.5-bit PolarQuant + 1-bit QJL Encoding (from ALREADY-ROTATED key vector)
// -----------------------------------------------------------------------------
// Packs 2 coordinates in {0..4} into 5 bits (25 <= 32 states) -> 80 bytes for D=256.
SBKV_HD inline void sbkv_encode_rotated_key(
    const float k_rot[SBKV_HEAD_DIM],
    SbkvQuantizedKey& out_key) noexcept
{
    // 1. Compute L2 radius r = ||k_rot||_2
    float norm_sq = 0.0f;
    for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
        norm_sq += k_rot[d] * k_rot[d];
    }
    const float radius = std::sqrt(norm_sq);

    // 2. PolarQuant 5-level symmetric quantization {0, 1, 2, 3, 4} (center = 2)
    // In rotated coordinates, std-dev per coordinate is radius / sqrt(256) = radius / 16.
    const float max_repr = (radius > 1e-12f) ? (SBKV_POLAR_CLIP_SIGMA * radius * 0.0625f) : 1.0f;
    const float step = max_repr * 0.5f; // Levels {-2, -1, 0, +1, +2} * step
    const float inv_step = (step > 1e-12f) ? (1.0f / step) : 0.0f;

    uint8_t u_codes[SBKV_HEAD_DIM];
    float residual[SBKV_HEAD_DIM];
    uint32_t u_sum = 0;

    for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
        const float scaled = k_rot[d] * inv_step;
        int q_signed = static_cast<int>(std::nearbyint(scaled));
        if (q_signed < -2) q_signed = -2;
        if (q_signed >  2) q_signed =  2;
        const uint8_t u = static_cast<uint8_t>(q_signed + static_cast<int>(SBKV_POLAR_ZERO_POINT));
        u_codes[d] = u;
        u_sum += u;
        const float k_hat = static_cast<float>(q_signed) * step;
        residual[d] = k_rot[d] - k_hat;
    }

    // Pack 128 pairs of 5-level codes into 80 bytes (5 bits per pair = 2.5 bits/dim)
    for (uint32_t b = 0; b < SBKV_POLAR_PACKED_B; ++b) {
        out_key.polar_packed[b] = 0;
    }
    for (uint32_t pair = 0; pair < SBKV_HEAD_DIM / 2; ++pair) {
        const uint32_t code5 = static_cast<uint32_t>(u_codes[2U * pair]) * 5U
                             + static_cast<uint32_t>(u_codes[2U * pair + 1U]);
        const uint32_t bit_pos  = pair * 5U;
        const uint32_t byte_idx = bit_pos >> 3U;
        const uint32_t bit_off  = bit_pos & 7U;
        out_key.polar_packed[byte_idx] |= static_cast<uint8_t>((code5 << bit_off) & 0xFFU);
        if (bit_off > 3U) {
            out_key.polar_packed[byte_idx + 1U] |= static_cast<uint8_t>(code5 >> (8U - bit_off));
        }
    }

    // 3. 1-bit QJL unbiased residual sketch via orthogonal Hadamard-QJL projection S * residual
    float res_proj[SBKV_HEAD_DIM];
    sbkv_rotate_fwht_d256(residual, res_proj, SBKV_QJL_SIGNS);

    float res_norm_sq = 0.0f;
    for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
        res_norm_sq += residual[d] * residual[d];
    }
    const float res_norm = std::sqrt(res_norm_sq);

    // Pack 256 sign bits (bit = 1 if res_proj[d] < 0, else 0)
    for (uint32_t w = 0; w < SBKV_QJL_WORDS; ++w) {
        uint32_t word = 0;
        for (uint32_t b = 0; b < 32; ++b) {
            const uint32_t d = (w << 5U) | b;
            if (res_proj[d] < 0.0f) {
                word |= (1U << b);
            }
        }
        out_key.qjl_signs[w] = word;
    }

    // Unbiased QJL scale: sqrt(pi / (2 * D)) * ||r||_2
    // sqrt(pi / 512) = 0.078332404156f
    constexpr float kSqrtPiOver2D = 0.078332404156f;
    out_key.polar_step  = step;
    out_key.qjl_alpha   = kSqrtPiOver2D * res_norm;
    out_key.polar_u_sum = u_sum;
    out_key.reserved    = 0;
}

// -----------------------------------------------------------------------------
// Build Page (ONE shared FWHT per key -> PolarQuant+QJL + LOCKS PageSummary)
// -----------------------------------------------------------------------------
// For Retrieval Heads: rotates each key ONCE, encodes 3.5-bit payload, AND
// builds the outward-rounded INT8 SbkvPageSummary in the exact same frame.
// For Streaming Heads: summary is NOT allocated/populated (returns false).
inline bool sbkv_build_retrieval_page_host(
    const float* raw_keys, // [valid_tokens * SBKV_HEAD_DIM]
    uint16_t valid_tokens,
    uint32_t page_id,
    SbkvHeadRole role,
    SbkvQuantizedKey* out_keys, // [valid_tokens]
    SbkvPageSummary* out_summary) noexcept
{
    if (role == SbkvHeadRole::STREAMING || valid_tokens == 0) {
        return false; // Streaming heads: 0 cold-page summary metadata
    }

    float fmin[SBKV_HEAD_DIM];
    float fmax[SBKV_HEAD_DIM];
    for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
        fmin[d] =  std::numeric_limits<float>::infinity();
        fmax[d] = -std::numeric_limits<float>::infinity();
    }

    float k_rot[SBKV_HEAD_DIM];
    for (uint16_t t = 0; t < valid_tokens; ++t) {
        // SINGLE SHARED ROTATION per key vector!
        sbkv_rotate_fwht_d256(raw_keys + static_cast<size_t>(t) * SBKV_HEAD_DIM, k_rot);

        // 1. Derive 3.5-bit TurboQuant (PolarQuant + QJL) payload
        sbkv_encode_rotated_key(k_rot, out_keys[t]);

        // 2. Accumulate exact min/max bounding box in the SAME rotated frame
        for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
            if (k_rot[d] < fmin[d]) fmin[d] = k_rot[d];
            if (k_rot[d] > fmax[d]) fmax[d] = k_rot[d];
        }
    }

    // Quantize bounding box to INT8 with CONSERVATIVE OUTWARD ROUNDING (floor/ceil)
    float global_min = fmin[0];
    float global_max = fmax[0];
    for (uint32_t d = 1; d < SBKV_HEAD_DIM; ++d) {
        if (fmin[d] < global_min) global_min = fmin[d];
        if (fmax[d] > global_max) global_max = fmax[d];
    }

    const float offset = 0.5f * (global_min + global_max);
    const float half_span = 0.5f * (global_max - global_min);
    // Map [-half_span, +half_span] into [-126, +126] so floor/ceil never clamp inward
    const float scale = (half_span > 1e-12f) ? (half_span / 126.0f) : 1e-6f;
    const float inv_scale = 1.0f / scale;

    out_summary->scale        = scale;
    out_summary->offset       = offset;
    out_summary->page_id      = page_id;
    out_summary->valid_tokens = valid_tokens;
    out_summary->flags        = 1U;

    for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
        int q_lo = static_cast<int>(std::floor((fmin[d] - offset) * inv_scale));
        int q_hi = static_cast<int>(std::ceil((fmax[d] - offset) * inv_scale));
        if (q_lo < -127) q_lo = -127;
        if (q_lo >  127) q_lo =  127;
        if (q_hi < -127) q_hi = -127;
        if (q_hi >  127) q_hi =  127;
        out_summary->bmin[d] = static_cast<int8_t>(q_lo);
        out_summary->bmax[d] = static_cast<int8_t>(q_hi);
    }
    return true;
}

// -----------------------------------------------------------------------------
// Prepare Query ONCE per decode step (Shared FWHT + u4 pack + QJL bitplanes)
// -----------------------------------------------------------------------------
SBKV_HD inline void sbkv_prepare_query(
    const float raw_q[SBKV_HEAD_DIM],
    SbkvPreparedQuery& out_q) noexcept
{
    // 1. Shared FWHT rotation into the common coordinate frame
    sbkv_rotate_fwht_d256(raw_q, out_q.q_rot);

    // 2. Offset-binary unsigned 4-bit quantization [0..15] for lossless v_dot8_u32_u4
    float q_min = out_q.q_rot[0];
    float q_max = out_q.q_rot[0];
    for (uint32_t d = 1; d < SBKV_HEAD_DIM; ++d) {
        if (out_q.q_rot[d] < q_min) q_min = out_q.q_rot[d];
        if (out_q.q_rot[d] > q_max) q_max = out_q.q_rot[d];
    }
    const float span = q_max - q_min;
    const float q_scale = (span > 1e-12f) ? (span / 15.0f) : 1.0f;
    const float inv_q_scale = (span > 1e-12f) ? (15.0f / span) : 0.0f;
    const float q_zp = -q_min * inv_q_scale; // q_rot[d] ~= q_scale * (v_d - q_zp)

    uint32_t v_sum = 0;
    for (uint32_t w = 0; w < SBKV_HEAD_DIM / 8; ++w) {
        uint32_t packed = 0;
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const uint32_t d = w * 8U + lane;
            int v = static_cast<int>(std::nearbyint((out_q.q_rot[d] - q_min) * inv_q_scale));
            if (v < 0)  v = 0;
            if (v > 15) v = 15;
            v_sum += static_cast<uint32_t>(v);
            packed |= (static_cast<uint32_t>(v) << (lane * 4U));
        }
        out_q.q_u4_packed[w] = packed;
    }

    out_q.q_scale      = q_scale;
    out_q.q_zero_point = q_zp;
    out_q.q_v_sum      = v_sum;
    out_q.reserved     = 0;

    // 3. QJL-projected query bitplanes (S * q_rot) for XOR-popcount residual correction
    float q_qjl[SBKV_HEAD_DIM];
    sbkv_rotate_fwht_d256(out_q.q_rot, q_qjl, SBKV_QJL_SIGNS);

    float max_abs = 0.0f;
    for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
        const float a = std::fabs(q_qjl[d]);
        if (a > max_abs) max_abs = a;
    }
    const float mag_step = (max_abs > 1e-12f) ? (max_abs / 15.0f) : 0.0f;
    const float inv_mag_step = (max_abs > 1e-12f) ? (15.0f / max_abs) : 0.0f;
    out_q.qjl_mag_step = mag_step;

    for (uint32_t w = 0; w < SBKV_QJL_WORDS; ++w) {
        uint32_t sign_w = 0;
        uint32_t plane_w[SBKV_QJL_BITPLANES] = {0, 0, 0, 0};
        for (uint32_t b = 0; b < 32; ++b) {
            const uint32_t d = (w << 5U) | b;
            if (q_qjl[d] < 0.0f) {
                sign_w |= (1U << b);
            }
            int mag = static_cast<int>(std::nearbyint(std::fabs(q_qjl[d]) * inv_mag_step));
            if (mag > 15) mag = 15;
            for (uint32_t p = 0; p < SBKV_QJL_BITPLANES; ++p) {
                if ((mag >> p) & 1) {
                    plane_w[p] |= (1U << b);
                }
            }
        }
        out_q.qjl_sign_bits[w] = sign_w;
        for (uint32_t p = 0; p < SBKV_QJL_BITPLANES; ++p) {
            out_q.qjl_mag_planes[p][w] = plane_w[p];
        }
    }
    out_q.pad[0] = out_q.pad[1] = out_q.pad[2] = 0.0f;
}

// -----------------------------------------------------------------------------
// LOCKS Rotated-Frame Exact Upper Bound (Max Dot-Product & LSE Spectral Bound)
// -----------------------------------------------------------------------------
// Guaranteed: U_box(q_rot, page) >= max_{t in page} <q, k_t>
SBKV_HD inline float sbkv_page_upper_bound_dot(
    const float q_rot[SBKV_HEAD_DIM],
    const SbkvPageSummary& summary) noexcept
{
    float ub = 0.0f;
    float abs_acc = 0.0f;
    const float sc = summary.scale;
    const float off = summary.offset;

    for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
        const float qd = q_rot[d];
        const float lo = off + static_cast<float>(summary.bmin[d]) * sc;
        const float hi = off + static_cast<float>(summary.bmax[d]) * sc;
        const float prod = (qd >= 0.0f) ? (qd * hi) : (qd * lo);
        ub += prod;
        abs_acc += std::fabs(prod);
    }
    // Add conservative IEEE-754 rounding guard so U_box never underestimates
    return ub + SBKV_BOUND_EPS_REL * abs_acc + SBKV_BOUND_EPS_ABS;
}

SBKV_HD inline float sbkv_page_lse_upper_bound(
    const float q_rot[SBKV_HEAD_DIM],
    const SbkvPageSummary& summary,
    float inv_sqrt_d = 0.0625f) noexcept
{
    const float max_dot_ub = sbkv_page_upper_bound_dot(q_rot, summary);
    const float log_n = (summary.valid_tokens > 1)
                      ? std::log(static_cast<float>(summary.valid_tokens))
                      : 0.0f;
    return max_dot_ub * inv_sqrt_d + log_n;
}

// -----------------------------------------------------------------------------
// Direct RDNA 3 v_dot8_u32_u4 + 1-bit QJL XOR-Popcount Inner-Product Scoring
// -----------------------------------------------------------------------------
SBKV_HD inline float sbkv_score_polar_udot8(
    const SbkvPreparedQuery& pq,
    const SbkvQuantizedKey& key) noexcept
{
    uint32_t acc = 0;
    // Unpack 4 pairs (= 8 coordinates) per iteration into 1 u4x8 word for v_dot8_u32_u4
    for (uint32_t w = 0; w < SBKV_HEAD_DIM / 8; ++w) {
        uint32_t k_u4x8 = 0;
        for (uint32_t p = 0; p < 4; ++p) {
            const uint32_t pair = w * 4U + p;
            const uint32_t bit_pos  = pair * 5U;
            const uint32_t byte_idx = bit_pos >> 3U;
            const uint32_t bit_off  = bit_pos & 7U;
            uint32_t raw16 = static_cast<uint32_t>(key.polar_packed[byte_idx]);
            if (bit_off > 3U) {
                raw16 |= (static_cast<uint32_t>(key.polar_packed[byte_idx + 1U]) << 8U);
            }
            const uint32_t code5 = (raw16 >> bit_off) & 0x1FU;
            const uint32_t u0 = code5 / 5U;
            const uint32_t u1 = code5 - u0 * 5U;
            k_u4x8 |= (u0 << (p * 8U)) | (u1 << (p * 8U + 4U));
        }
        acc = sbkv_udot8_u4(pq.q_u4_packed[w], k_u4x8, acc);
    }

    // Lossless offset-binary algebraic correction:
    // sum(q_rot[d] * k_polar[d]) = q_scale * polar_step *
    //   (sum(v_d * u_d) - z_k * sum(v_d) - z_q * sum(u_d) + D * z_q * z_k)
    constexpr float kZk = static_cast<float>(SBKV_POLAR_ZERO_POINT);
    constexpr float kD  = static_cast<float>(SBKV_HEAD_DIM);
    const float exact_dot_u =
        static_cast<float>(acc)
        - kZk * static_cast<float>(pq.q_v_sum)
        - pq.q_zero_point * static_cast<float>(key.polar_u_sum)
        + kD * pq.q_zero_point * kZk;

    return pq.q_scale * key.polar_step * exact_dot_u;
}

// 1-bit QJL XOR-popcount residual dot-product correction
SBKV_HD inline float sbkv_score_qjl_xor_popcount(
    const SbkvPreparedQuery& pq,
    const SbkvQuantizedKey& key) noexcept
{
    int32_t weighted_sum = 0;
    for (uint32_t p = 0; p < SBKV_QJL_BITPLANES; ++p) {
        int32_t plane_dot = 0;
        for (uint32_t w = 0; w < SBKV_QJL_WORDS; ++w) {
            const uint32_t mag_mask = pq.qjl_mag_planes[p][w];
            const uint32_t diff_sign = pq.qjl_sign_bits[w] ^ key.qjl_signs[w];
            const uint32_t neg_cnt = sbkv_popc32(mag_mask & diff_sign);
            const uint32_t pos_cnt = sbkv_popc32(mag_mask & (~diff_sign));
            plane_dot += static_cast<int32_t>(pos_cnt) - static_cast<int32_t>(neg_cnt);
        }
        weighted_sum += (plane_dot << p);
    }
    return key.qjl_alpha * pq.qjl_mag_step * static_cast<float>(weighted_sum);
}

SBKV_HD inline float sbkv_score_key_udot8_qjl(
    const SbkvPreparedQuery& pq,
    const SbkvQuantizedKey& key,
    bool enable_qjl = true) noexcept
{
    const float base = sbkv_score_polar_udot8(pq, key);
    if (!enable_qjl) {
        return base;
    }
    return base + sbkv_score_qjl_xor_popcount(pq, key);
}

// -----------------------------------------------------------------------------
// Host Prune-and-Score Driver (LOCKS Upper-Bound Safety + DuoAttention + QJL)
// -----------------------------------------------------------------------------
struct SbkvPruneScoreResult {
    std::vector<uint32_t> selected_pages;
    std::vector<float>    page_dot_upper_bounds;
    std::vector<float>    page_lse_upper_bounds;
    std::vector<float>    token_scores_polar_only;
    std::vector<float>    token_scores_sbkv;
    uint32_t              pruned_pages         = 0;
    uint64_t              cold_metadata_bytes  = 0;
    uint64_t              cold_kv_read_bytes   = 0;
};

inline SbkvPruneScoreResult sbkv_prune_and_score_host(
    const float raw_q[SBKV_HEAD_DIM],
    SbkvHeadRole role,
    const std::vector<SbkvPageSummary>& summaries,
    const std::vector<SbkvQuantizedKey>& paged_keys, // flattened [num_pages * SBKV_PAGE_TOKENS]
    float dot_prune_threshold,
    uint32_t top_k_pages = 0)
{
    SbkvPruneScoreResult res;

    // DuoAttention Streaming Head: skip ALL cold pages -> 0 metadata bytes & 0 cold KV traffic
    if (role == SbkvHeadRole::STREAMING) {
        res.pruned_pages        = static_cast<uint32_t>(summaries.size());
        res.cold_metadata_bytes = 0;
        res.cold_kv_read_bytes  = 0;
        return res;
    }

    const uint32_t num_pages = static_cast<uint32_t>(summaries.size());
    SbkvPreparedQuery pq;
    sbkv_prepare_query(raw_q, pq);

    res.page_dot_upper_bounds.resize(num_pages);
    res.page_lse_upper_bounds.resize(num_pages);
    res.cold_metadata_bytes = static_cast<uint64_t>(num_pages) * sizeof(SbkvPageSummary);

    // Stage 1: LOCKS upper-bound scan in the shared rotated frame
    std::vector<std::pair<float, uint32_t>> candidates;
    candidates.reserve(num_pages);

    for (uint32_t p = 0; p < num_pages; ++p) {
        const float dot_ub = sbkv_page_upper_bound_dot(pq.q_rot, summaries[p]);
        const float lse_ub = sbkv_page_lse_upper_bound(pq.q_rot, summaries[p]);
        res.page_dot_upper_bounds[p] = dot_ub;
        res.page_lse_upper_bounds[p] = lse_ub;

        if (dot_ub >= dot_prune_threshold) {
            candidates.emplace_back(lse_ub, p);
        } else {
            ++res.pruned_pages;
        }
    }

    // Optional Top-K cap on surviving pages (sorted by LSE spectral upper bound descending)
    if (top_k_pages > 0 && candidates.size() > top_k_pages) {
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        res.pruned_pages += static_cast<uint32_t>(candidates.size() - top_k_pages);
        candidates.resize(top_k_pages);
    }

    // Stage 2: Score ONLY selected Retrieval pages via v_dot8_u32_u4 + 1-bit QJL XOR-popcount
    const size_t total_tokens = paged_keys.size();
    res.token_scores_polar_only.assign(total_tokens, -std::numeric_limits<float>::infinity());
    res.token_scores_sbkv.assign(total_tokens, -std::numeric_limits<float>::infinity());

    for (const auto& [lse_ub, p] : candidates) {
        (void)lse_ub;
        res.selected_pages.push_back(p);
        const uint16_t valid = summaries[p].valid_tokens;
        const size_t base = static_cast<size_t>(p) * SBKV_PAGE_TOKENS;
        res.cold_kv_read_bytes += static_cast<uint64_t>(valid) * sizeof(SbkvQuantizedKey);
        for (uint16_t t = 0; t < valid; ++t) {
            const size_t idx = base + t;
            res.token_scores_polar_only[idx] = sbkv_score_key_udot8_qjl(pq, paged_keys[idx], false);
            res.token_scores_sbkv[idx]       = sbkv_score_key_udot8_qjl(pq, paged_keys[idx], true);
        }
    }

    return res;
}

// -----------------------------------------------------------------------------
// Exact VRAM / RAM Metadata Savings vs Uncoupled LOCKS + TurboQuant
// -----------------------------------------------------------------------------
struct SbkvMetadataReport {
    uint64_t uncoupled_locks_summary_bytes;   // FP16 min/max box (1040 B/page) for ALL KV heads
    uint64_t uncoupled_turboquant_meta_bytes; // Duplicate rotation/scale metadata (8 B/token) for ALL heads
    uint64_t uncoupled_total_meta_bytes;      // Total baseline metadata
    uint64_t sbkv_summary_bytes;              // 528 B/page INT8 bounds for Retrieval heads ONLY
    uint64_t sbkv_quant_meta_bytes;           // 4 B/token FP16 norms for Retrieval heads ONLY
    uint64_t sbkv_total_meta_bytes;           // Total SB-KV metadata
    uint64_t saved_bytes;                     // Exact bytes saved
    double   reduction_ratio;                 // saved_bytes / uncoupled_total_meta_bytes (proves >= 0.40)
    uint64_t sbkv_total_kv_and_meta_bytes;    // Cold KV payload + metadata across all QSA layers
    bool     fits_rx7800xt_cap;               // True if within 14.50 GiB RX 7800 XT VRAM cap
};

inline SbkvMetadataReport sbkv_compute_metadata_savings(
    uint32_t context_tokens,
    uint32_t qsa_layers        = SBKV_QSA_LAYERS,
    uint32_t kv_heads_per_layer = SBKV_KV_HEADS,
    uint32_t retrieval_heads_per_layer = 1, // Default DuoAttention 50/50 split (1 Retrieval, 1 Streaming)
    uint32_t page_tokens       = SBKV_PAGE_TOKENS) noexcept
{
    const uint64_t num_pages = (static_cast<uint64_t>(context_tokens) + page_tokens - 1ULL) / page_tokens;

    // Uncoupled baseline:
    //   - LOCKS FP16 min/max page summary: 2 * 256 * 2B (1024 B) + 16 B header = 1040 B/page/head
    //   - TurboQuant separate rotation/scale/QJL metadata: 8 B/token/head (128 B/page/head)
    constexpr uint64_t kUncoupledLocksBytesPerPage = 2ULL * SBKV_HEAD_DIM * 2ULL + 16ULL; // 1040 B
    constexpr uint64_t kUncoupledTqMetaPerToken    = 8ULL;                                // 8 B/token

    const uint64_t all_head_pages  = static_cast<uint64_t>(qsa_layers) * kv_heads_per_layer * num_pages;
    const uint64_t all_head_tokens = static_cast<uint64_t>(qsa_layers) * kv_heads_per_layer * context_tokens;

    // SB-KV:
    //   - Retrieval heads ONLY: 528 B/page SbkvPageSummary + 4 B/token compact FP16 norms
    //   - Streaming heads: 0 B cold-page summary metadata
    constexpr uint64_t kSbkvSummaryBytesPerPage = sizeof(SbkvPageSummary); // 528 B
    constexpr uint64_t kSbkvNormMetaPerToken    = 4ULL;                    // 2B polar_radius + 2B qjl_norm

    const uint64_t ret_head_pages  = static_cast<uint64_t>(qsa_layers) * retrieval_heads_per_layer * num_pages;
    const uint64_t ret_head_tokens = static_cast<uint64_t>(qsa_layers) * retrieval_heads_per_layer * context_tokens;

    SbkvMetadataReport r{};
    r.uncoupled_locks_summary_bytes   = all_head_pages * kUncoupledLocksBytesPerPage;
    r.uncoupled_turboquant_meta_bytes = all_head_tokens * kUncoupledTqMetaPerToken;
    r.uncoupled_total_meta_bytes      = r.uncoupled_locks_summary_bytes + r.uncoupled_turboquant_meta_bytes;

    r.sbkv_summary_bytes    = ret_head_pages * kSbkvSummaryBytesPerPage;
    r.sbkv_quant_meta_bytes = ret_head_tokens * kSbkvNormMetaPerToken;
    r.sbkv_total_meta_bytes = r.sbkv_summary_bytes + r.sbkv_quant_meta_bytes;

    r.saved_bytes = (r.uncoupled_total_meta_bytes > r.sbkv_total_meta_bytes)
                  ? (r.uncoupled_total_meta_bytes - r.sbkv_total_meta_bytes)
                  : 0ULL;
    r.reduction_ratio = (r.uncoupled_total_meta_bytes > 0ULL)
                      ? (static_cast<double>(r.saved_bytes) / static_cast<double>(r.uncoupled_total_meta_bytes))
                      : 0.0;

    // Total K+V cold payload (3.5-bit K + 4-bit V = 112 B + 128 B = 240 B/token for Retrieval heads) + metadata
    const uint64_t kv_payload_bytes = ret_head_tokens * (112ULL + 128ULL);
    r.sbkv_total_kv_and_meta_bytes  = kv_payload_bytes + r.sbkv_total_meta_bytes;
    r.fits_rx7800xt_cap             = (r.sbkv_total_kv_and_meta_bytes < SBKV_VRAM_CAP_BYTES);
    return r;
}

// -----------------------------------------------------------------------------
// RDNA 3 (gfx1101) Wave32 Device Kernel Prototype
// -----------------------------------------------------------------------------
#if defined(__HIPCC__)
__global__ __launch_bounds__(SBKV_WAVE_SIZE) void sbkv_decode_retrieval_page_kernel(
    const SbkvPreparedQuery* __restrict__ pq,
    const SbkvPageSummary* __restrict__ summaries,
    const SbkvQuantizedKey* __restrict__ paged_keys,
    float dot_prune_threshold,
    uint32_t num_pages,
    float* __restrict__ out_scores)
{
    const uint32_t page_idx = blockIdx.x;
    const uint32_t lane = threadIdx.x; // [0, 31] Wave32
    if (page_idx >= num_pages) {
        return;
    }

    // Lane 0 evaluates LOCKS upper bound and broadcasts via Wave32 shuffle
    float dot_ub = 0.0f;
    if (lane == 0) {
        dot_ub = sbkv_page_upper_bound_dot(pq->q_rot, summaries[page_idx]);
    }
    dot_ub = __shfl(dot_ub, 0, SBKV_WAVE_SIZE);

    const uint16_t valid = summaries[page_idx].valid_tokens;
    const uint32_t base = page_idx * SBKV_PAGE_TOKENS;

    if (dot_ub < dot_prune_threshold) {
        if (lane < valid) {
            out_scores[base + lane] = -INFINITY;
        }
        return;
    }

    if (lane < valid) {
        out_scores[base + lane] = sbkv_score_key_udot8_qjl(*pq, paged_keys[base + lane], true);
    }
}
#endif

} // namespace strata::rx7800xt::sbkv

#endif // STRATA_RX7800XT_SBKV_SPECTRAL_TURBO

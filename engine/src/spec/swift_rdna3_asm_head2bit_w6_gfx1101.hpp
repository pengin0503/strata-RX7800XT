// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Track 3 (Session 11 Part 20 — Wave 6 Deep RDNA3 gfx1101 Inline-ASM Kernel Fusion):
//   Target: Swift DFlash-2 2-Bit Screened Head
//     (head_2bit 376.8 us/r + df2_head_q6k 432.2 us/r + wait_flag 264.1 us/r = 1,073.1 us/r)
//
//   Hardware target: RX 7800 XT (gfx1101, ROCm 10.2, Wave32, 60 CUs)
//   Default-ON gate: STRATA_SWIFT_ASM_HEAD2BIT_W6 (default 1; exact "0" disables)
//
//   Primitives:
//     1) rdna3_unpack_2bit_16x_u8 / rdna3_unpack_2bit_16x_dot4_iu8:
//        Unpacks 16 x 2-bit unsigned weights {0,1,2,3} from a single uint32_t
//        via v_bfe_u32 + v_perm_b32 into 4 packed uint32_t words (4x uint8) and
//        scores against Q8_1 signed int8 activations via 4x v_dot4_i32_iu8
//        (16 MACs per 32-bit weight load).
//     2) Register-only Wave32 Top-16 candidate screen (0 B LDS):
//        Uses v_max_f32_dpp + v_permlanex16_b32 + v_readlane_b32 with exact
//        deterministic tie-breaking by smaller token ID and ID deduplication.
//     3) Bounded exponential backoff wait-flag primitive:
//        Single-lane poll using __builtin_amdgcn_s_sleep (1 -> 2 -> 4 -> 8)
//        to eliminate L2/PCIe spin saturation while waiting on host flags.
//     4) swift_head2bit_screen_asm_w6_kernel (#ifdef __HIPCC__) + exact C++20
//        host reference implementation.
//
//   Strict resource constraints:
//     - Uses v_dot4_i32_iu8 (int8 x uint8 -> int32) only
//     - SCR = 0 B, LDS = 0 B, dynamic alloc = 0 B
//     - All inline RDNA3 ASM guarded with
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <hip/hip_runtime.h>
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_SWIFT_W6_INLINE __host__ __device__ __forceinline__
#else
#define STRATA_SWIFT_W6_INLINE inline
#endif

namespace strata::spec::swift_w6 {

// ============================================================================
// 1. Resource Contract & Aggressive Default-ON Feature Gate
// ============================================================================

inline constexpr int kWaveSize = 32;
inline constexpr int kNumCUs = 60;
inline constexpr int kTopKOut = 16;
inline constexpr int kMaxCandidates = 256;
inline constexpr int kMaxItemsPerLane = kMaxCandidates / kWaveSize;  // 8
inline constexpr int kMacsPerWeightWord = 16;  // 16 x 2-bit weights per uint32_t
inline constexpr int kDot4OpsPerWeightWord = 4;  // 4 x v_dot4_i32_iu8
inline constexpr int kScratchBytes = 0;
inline constexpr int kLdsBytes = 0;
inline constexpr int kDynamicAllocBytes = 0;
inline constexpr int32_t kInvalidTokenId = 0x7fffffff;

inline constexpr bool env_disabled_value(const char* env) noexcept {
    return env != nullptr && env[0] == '0' && env[1] == '\0';
}

/// Aggressive default-ON switch: STRATA_SWIFT_ASM_HEAD2BIT_W6 (default 1; exact "0" disables).
inline bool swift_asm_head2bit_w6_enabled() noexcept {
    const char* env = std::getenv("STRATA_SWIFT_ASM_HEAD2BIT_W6");
    return !env_disabled_value(env);
}

inline constexpr bool is_supported_screen_k(int k) noexcept {
    return k == 64 || k == 128 || k == 256;
}

// ============================================================================
// 2. Primitive 1: 16x 2-Bit Unpack (v_bfe_u32 + v_perm_b32) + 4x v_dot4_i32_iu8
// ============================================================================

/// Unpacks 16 2-bit unsigned weights {0,1,2,3} from a single uint32_t into
/// 4 packed uint32_t words (each holding 4 x uint8 weights in bytes 0..3).
/// Weight j (0..15) comes from bits [2*j+1 : 2*j] of packed_w.
STRATA_SWIFT_W6_INLINE void rdna3_unpack_2bit_16x_u8(
    uint32_t packed_w,
    uint32_t out_w_u8[4]) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t base_bit = g * 8u;
        uint32_t b0, b1, b2, b3;
        asm volatile("v_bfe_u32 %0, %1, %2, 2" : "=v"(b0) : "v"(packed_w), "i"(base_bit + 0u));
        asm volatile("v_bfe_u32 %0, %1, %2, 2" : "=v"(b1) : "v"(packed_w), "i"(base_bit + 2u));
        asm volatile("v_bfe_u32 %0, %1, %2, 2" : "=v"(b2) : "v"(packed_w), "i"(base_bit + 4u));
        asm volatile("v_bfe_u32 %0, %1, %2, 2" : "=v"(b3) : "v"(packed_w), "i"(base_bit + 6u));
        uint32_t p01, p23, wg;
        // v_perm_b32 D, S0, S1, sel: bytes 0..3 from S1, 4..7 from S0, >=0x0C -> 0.
        asm volatile("v_perm_b32 %0, %1, %2, 0x0c0c0400" : "=v"(p01) : "v"(b1), "v"(b0));
        asm volatile("v_perm_b32 %0, %1, %2, 0x0c0c0400" : "=v"(p23) : "v"(b3), "v"(b2));
        asm volatile("v_perm_b32 %0, %1, %2, 0x05040100" : "=v"(wg) : "v"(p23), "v"(p01));
        out_w_u8[g] = wg;
    }
#else
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t base_bit = g * 8u;
        const uint32_t b0 = (packed_w >> (base_bit + 0u)) & 0x3u;
        const uint32_t b1 = (packed_w >> (base_bit + 2u)) & 0x3u;
        const uint32_t b2 = (packed_w >> (base_bit + 4u)) & 0x3u;
        const uint32_t b3 = (packed_w >> (base_bit + 6u)) & 0x3u;
        out_w_u8[g] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
#endif
}

/// Computes acc + sum_{k=0..3} int8(src_i8x4[k]) * uint8(src_u8x4[k])
/// via RDNA3 gfx1101 v_dot4_i32_iu8 (4 MACs/inst).
STRATA_SWIFT_W6_INLINE int32_t rdna3_dot4_i32_iu8(
    uint32_t src_i8x4,
    uint32_t src_u8x4,
    int32_t acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_dot4_i32_iu8 %0, %1, %2, %0"
                 : "+v"(acc)
                 : "v"(src_i8x4), "v"(src_u8x4));
    return acc;
#else
    int32_t sum = acc;
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t shift = k * 8u;
        const int32_t a = static_cast<int32_t>(static_cast<int8_t>((src_i8x4 >> shift) & 0xFFu));
        const int32_t b = static_cast<int32_t>(static_cast<uint8_t>((src_u8x4 >> shift) & 0xFFu));
        sum += a * b;
    }
    return sum;
#endif
}

/// Unpacks 16 x 2-bit weights from a single uint32_t and accumulates 16 MACs
/// against 4 packed Q8_1 activation words (16 x int8) using 4x v_dot4_i32_iu8.
STRATA_SWIFT_W6_INLINE int32_t rdna3_unpack_2bit_16x_dot4_iu8(
    uint32_t packed_w,
    uint32_t act_i8x4_0,
    uint32_t act_i8x4_1,
    uint32_t act_i8x4_2,
    uint32_t act_i8x4_3,
    int32_t acc = 0) noexcept {
    uint32_t w_u8[4];
    rdna3_unpack_2bit_16x_u8(packed_w, w_u8);
    acc = rdna3_dot4_i32_iu8(act_i8x4_0, w_u8[0], acc);
    acc = rdna3_dot4_i32_iu8(act_i8x4_1, w_u8[1], acc);
    acc = rdna3_dot4_i32_iu8(act_i8x4_2, w_u8[2], acc);
    acc = rdna3_dot4_i32_iu8(act_i8x4_3, w_u8[3], acc);
    return acc;
}

STRATA_SWIFT_W6_INLINE int32_t rdna3_unpack_2bit_16x_dot4_iu8(
    uint32_t packed_w,
    const uint32_t act_i8x4[4],
    int32_t acc = 0) noexcept {
    return rdna3_unpack_2bit_16x_dot4_iu8(
        packed_w, act_i8x4[0], act_i8x4[1], act_i8x4[2], act_i8x4[3], acc);
}

/// Applies block scales and optional asymmetric zero-point correction for
/// 2-bit weights w_q in {0,1,2,3}:
///   sum_i ((w_q[i] - zero_w) * d_w) * (a_q[i] * d_act)
/// = d_w * d_act * (dot_i32 - zero_w * sum_act_i32)
STRATA_SWIFT_W6_INLINE float score_2bit_scaled_f32(
    int32_t dot_i32,
    float d_w,
    float d_act,
    float zero_w,
    int32_t sum_act_i32) noexcept {
    return (d_w * d_act) * (static_cast<float>(dot_i32) - zero_w * static_cast<float>(sum_act_i32));
}

/// Packs 4 signed int8 activations into one uint32_t (little-endian byte order).
STRATA_SWIFT_W6_INLINE constexpr uint32_t pack_4xi8(
    int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24u);
}

/// Packs 16 2-bit unsigned weights {0,1,2,3} into one uint32_t.
STRATA_SWIFT_W6_INLINE constexpr uint32_t pack_16x2bit(const uint8_t w[16]) noexcept {
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        out |= (static_cast<uint32_t>(w[i] & 0x3u) << (2u * i));
    }
    return out;
}

// ============================================================================
// 3. Primitive 2: Register-Only Wave32 Top-16 Candidate Screen (0 B LDS)
//    Uses v_max_f32_dpp + v_permlanex16_b32 + v_readlane_b32
//    Deterministic tie-break: smaller token ID wins; duplicate IDs removed.
// ============================================================================

namespace detail {

STRATA_SWIFT_W6_INLINE constexpr bool top16_better(
    float av, int32_t ai, float bv, int32_t bi) noexcept {
    return (av > bv) || (av == bv && ai < bi);
}

STRATA_SWIFT_W6_INLINE bool top16_is_valid(float s, int32_t id) noexcept {
    return (id >= 0) && !std::isnan(s) && !std::isinf(s);
}

}  // namespace detail

#if defined(__HIPCC__) || defined(__CUDACC__)

/// Wave32 register-only max reduction using v_max_f32_dpp + v_permlanex16_b32
/// + v_readlane_b32 (0 B LDS). Returns the identical wave max on every lane.
__device__ __forceinline__ float rdna3_wave32_max_f32_dpp(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float t;
    // Intra-row (16-lane) shift-right max tree: lane 15 holds row0 max, lane 31 holds row1 max.
    asm volatile("v_mov_b32_dpp %0, %1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "=v"(t) : "v"(v));
    asm volatile("v_max_f32_e32 %0, %0, %1" : "+v"(v) : "v"(t));
    asm volatile("v_mov_b32_dpp %0, %1 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "=v"(t) : "v"(v));
    asm volatile("v_max_f32_e32 %0, %0, %1" : "+v"(v) : "v"(t));
    asm volatile("v_mov_b32_dpp %0, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "=v"(t) : "v"(v));
    asm volatile("v_max_f32_e32 %0, %0, %1" : "+v"(v) : "v"(t));
    asm volatile("v_mov_b32_dpp %0, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "=v"(t) : "v"(v));
    asm volatile("v_max_f32_e32 %0, %0, %1" : "+v"(v) : "v"(t));

    // Exchange rows 0 and 1 across Wave32.
    uint32_t self_bits = __float_as_uint(v);
    uint32_t other_bits;
    asm volatile("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(other_bits) : "v"(self_bits));
    const float other = __uint_as_float(other_bits);
    asm volatile("v_max_f32_e32 %0, %0, %1" : "+v"(v) : "v"(other));

    // Broadcast wave max from lane 15 into SGPR via v_readlane_b32.
    uint32_t res_bits;
    asm volatile("v_readlane_b32 %0, %1, 15" : "=s"(res_bits) : "v"(__float_as_uint(v)));
    return __uint_as_float(res_bits);
#else
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o = __shfl_xor(v, offset, 32);
        if (o > v) v = o;
    }
    return v;
#endif
}

/// Wave32 register-only min_i32 reduction using DPP shift-right + v_permlanex16_b32
/// + v_readlane_b32 (0 B LDS). Used for exact deterministic smaller-ID tie-breaking.
__device__ __forceinline__ int32_t rdna3_wave32_min_i32_dpp(int32_t v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    int32_t t;
    asm volatile("v_mov_b32_dpp %0, %1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "=v"(t) : "v"(v));
    v = (t < v) ? t : v;
    asm volatile("v_mov_b32_dpp %0, %1 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "=v"(t) : "v"(v));
    v = (t < v) ? t : v;
    asm volatile("v_mov_b32_dpp %0, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "=v"(t) : "v"(v));
    v = (t < v) ? t : v;
    asm volatile("v_mov_b32_dpp %0, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "=v"(t) : "v"(v));
    v = (t < v) ? t : v;

    uint32_t other_bits;
    asm volatile("v_permlanex16_b32 %0, %1, 0, 0"
                 : "=v"(other_bits) : "v"(static_cast<uint32_t>(v)));
    const int32_t other = static_cast<int32_t>(other_bits);
    v = (other < v) ? other : v;

    uint32_t res_bits;
    asm volatile("v_readlane_b32 %0, %1, 15"
                 : "=s"(res_bits) : "v"(static_cast<uint32_t>(v)));
    return static_cast<int32_t>(res_bits);
#else
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int32_t o = __shfl_xor(v, offset, 32);
        if (o < v) v = o;
    }
    return v;
#endif
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

/// Exact C++20 host reference for single-pass Wave32 Top-16 candidate screen.
/// Supports top_k in {64, 128, 256}. Higher score wins; ties break deterministically
/// by smaller token ID; duplicate token IDs are deduplicated after winning.
inline bool swift_head2bit_topk16_screen_host(
    const float* top_scores,
    const int32_t* top_ids,
    int top_k,
    float out_val[kTopKOut],
    int32_t out_tok[kTopKOut]) noexcept {
    if (top_scores == nullptr || top_ids == nullptr || out_val == nullptr || out_tok == nullptr) {
        return false;
    }
    if (!is_supported_screen_k(top_k)) {
        return false;
    }

    float buf_v[kMaxCandidates];
    int32_t buf_i[kMaxCandidates];
    for (int idx = 0; idx < top_k; ++idx) {
        const float s = top_scores[idx];
        const int32_t id = top_ids[idx];
        if (detail::top16_is_valid(s, id)) {
            buf_v[idx] = s;
            buf_i[idx] = id;
        } else {
            buf_v[idx] = -std::numeric_limits<float>::infinity();
            buf_i[idx] = kInvalidTokenId;
        }
    }

    for (int k = 0; k < kTopKOut; ++k) {
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = kInvalidTokenId;
        for (int idx = 0; idx < top_k; ++idx) {
            if (buf_i[idx] != kInvalidTokenId &&
                detail::top16_better(buf_v[idx], buf_i[idx], bv, bi)) {
                bv = buf_v[idx];
                bi = buf_i[idx];
            }
        }
        out_val[k] = bv;
        out_tok[k] = (bi != kInvalidTokenId) ? bi : -1;
        if (bi != kInvalidTokenId) {
            for (int idx = 0; idx < top_k; ++idx) {
                if (buf_i[idx] == bi) {
                    buf_i[idx] = kInvalidTokenId;
                    buf_v[idx] = -std::numeric_limits<float>::infinity();
                }
            }
        }
    }
    return true;
}

// ============================================================================
// 4. Primitive 3: Bounded s_sleep Exponential Backoff Wait-Flag (1->2->4->8)
//    Single-lane poll eliminating L2/PCIe spin saturation.
// ============================================================================

struct WaitFlagBackoffW6 {
    static constexpr uint32_t kMinSleepUnits = 1u;
    static constexpr uint32_t kMaxSleepUnits = 8u;
    static constexpr uint32_t kMaxShift = 3u;  // 1u << 3u == 8u
    static constexpr int kScratchBytes = 0;
    static constexpr int kLdsBytes = 0;

    static constexpr uint32_t clamp_max(uint32_t max_units) noexcept {
        if (max_units < kMinSleepUnits) return kMinSleepUnits;
        if (max_units > kMaxSleepUnits) return kMaxSleepUnits;
        return max_units;
    }

    /// iter=0 -> 1, iter=1 -> 2, iter=2 -> 4, iter>=3 -> 8 (clamped to max_units).
    static constexpr uint32_t sleep_units_for_iter(
        uint32_t iter, uint32_t max_units = kMaxSleepUnits) noexcept {
        const uint32_t cap = clamp_max(max_units);
        const uint32_t shift = (iter < kMaxShift) ? iter : kMaxShift;
        const uint32_t units = 1u << shift;
        return (units < cap) ? units : cap;
    }

    /// Monotonic step: 1 -> 2 -> 4 -> 8 -> 8 -> ...
    static constexpr uint32_t next_sleep_units(
        uint32_t current, uint32_t max_units = kMaxSleepUnits) noexcept {
        const uint32_t cap = clamp_max(max_units);
        if (current < kMinSleepUnits) return kMinSleepUnits;
        if (current >= cap) return cap;
        const uint32_t doubled = current << 1u;
        return (doubled < cap) ? doubled : cap;
    }

    static constexpr bool is_valid_sleep_units(uint32_t units) noexcept {
        return units >= kMinSleepUnits && units <= kMaxSleepUnits;
    }
};

#if defined(__HIPCC__) || defined(__CUDACC__)

__device__ __forceinline__ void rdna3_s_sleep_bounded(uint32_t units) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    switch (units) {
        case 1u: __builtin_amdgcn_s_sleep(1); break;
        case 2u: __builtin_amdgcn_s_sleep(2); break;
        case 4u: __builtin_amdgcn_s_sleep(4); break;
        default: __builtin_amdgcn_s_sleep(8); break;
    }
#else
    (void)units;
#endif
}

/// Single-lane bounded exponential backoff flag poll (1 -> 2 -> 4 -> 8 cycles).
__device__ __forceinline__ void wait_flag_backoff_w6_poll(
    const volatile uint32_t* flag,
    uint32_t target_value,
    uint32_t max_sleep_units = WaitFlagBackoffW6::kMaxSleepUnits) noexcept {
    if (flag == nullptr) return;
    const uint32_t cap = WaitFlagBackoffW6::clamp_max(max_sleep_units);
    uint32_t sleep_units = WaitFlagBackoffW6::kMinSleepUnits;
    while (*flag < target_value) {
        rdna3_s_sleep_bounded(sleep_units);
        sleep_units = WaitFlagBackoffW6::next_sleep_units(sleep_units, cap);
    }
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

// ============================================================================
// 5. Fused Kernel: swift_head2bit_screen_asm_w6_kernel (#ifdef __HIPCC__)
//    + Exact Host Reference
// ============================================================================

#ifdef __HIPCC__

/// Fused Swift DFlash-2 2-bit screened head Top-16 kernel (Wave32, 0 B LDS, 0 B SCR).
/// Grid:  (m_slots)
/// Block: (32) — one Wave32 per slot.
/// Optionally polls a host-written completion flag on lane 0 with bounded s_sleep
/// backoff before scoring and selecting Top-16 candidates.
///
/// For each candidate c in [0, top_k), if w2bit_packed != nullptr and act_i8x4 != nullptr,
/// scores n_words_per_cand packed 32-bit weight words (16 x 2-bit weights each) against
/// Q8_1 activations using rdna3_unpack_2bit_16x_dot4_iu8; otherwise consumes pre_scores.
__global__ void __launch_bounds__(32, 1)
swift_head2bit_screen_asm_w6_kernel(
    const volatile uint32_t* __restrict__ ready_flag,
    uint32_t ready_value,
    const uint32_t* __restrict__ w2bit_packed,
    const uint32_t* __restrict__ act_i8x4,
    const float* __restrict__ d_w,
    const float* __restrict__ d_act,
    const float* __restrict__ zero_w,
    const int32_t* __restrict__ sum_act_i32,
    const float* __restrict__ pre_scores,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_tok,
    int top_k,
    int n_words_per_cand) {
    if (!is_supported_screen_k(top_k)) return;
    const int slot = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    if (ready_flag != nullptr) {
        if (lane == 0) {
            wait_flag_backoff_w6_poll(ready_flag, ready_value);
        }
        __syncwarp();
    }

    const int n_items = top_k / kWaveSize;
    const size_t slot_cand_base = static_cast<size_t>(slot) * static_cast<size_t>(top_k);
    const size_t slot_out_base = static_cast<size_t>(slot) * static_cast<size_t>(kTopKOut);

    float reg_v[kMaxItemsPerLane];
    int32_t reg_i[kMaxItemsPerLane];

    const bool use_2bit = (w2bit_packed != nullptr && act_i8x4 != nullptr && n_words_per_cand > 0);
    const size_t act_base = static_cast<size_t>(slot) * static_cast<size_t>(n_words_per_cand) * 4u;

    #pragma unroll
    for (int j = 0; j < kMaxItemsPerLane; ++j) {
        if (j < n_items) {
            const int idx = lane + j * kWaveSize;
            const size_t gidx = slot_cand_base + static_cast<size_t>(idx);
            const int32_t id = cand_ids[gidx];
            float s = -INFINITY;
            if (use_2bit) {
                int32_t dot = 0;
                const size_t w_base = gidx * static_cast<size_t>(n_words_per_cand);
                for (int w = 0; w < n_words_per_cand; ++w) {
                    const uint32_t pw = w2bit_packed[w_base + static_cast<size_t>(w)];
                    const size_t ab = act_base + static_cast<size_t>(w) * 4u;
                    dot = rdna3_unpack_2bit_16x_dot4_iu8(
                        pw, act_i8x4[ab + 0u], act_i8x4[ab + 1u],
                        act_i8x4[ab + 2u], act_i8x4[ab + 3u], dot);
                }
                const float dw = (d_w != nullptr) ? d_w[gidx] : 1.0f;
                const float da = (d_act != nullptr) ? d_act[slot] : 1.0f;
                const float zw = (zero_w != nullptr) ? zero_w[gidx] : 0.0f;
                const int32_t sa = (sum_act_i32 != nullptr) ? sum_act_i32[slot] : 0;
                s = score_2bit_scaled_f32(dot, dw, da, zw, sa);
            } else if (pre_scores != nullptr) {
                s = pre_scores[gidx];
            }
            const bool ok = (id >= 0) && !isnan(s) && !isinf(s);
            reg_v[j] = ok ? s : -INFINITY;
            reg_i[j] = ok ? id : kInvalidTokenId;
        } else {
            reg_v[j] = -INFINITY;
            reg_i[j] = kInvalidTokenId;
        }
    }

    // Register-only Wave32 Top-16 selection with deterministic smaller-ID tie-break.
    for (int k = 0; k < kTopKOut; ++k) {
        float bv = -INFINITY;
        int32_t bi = kInvalidTokenId;
        #pragma unroll
        for (int j = 0; j < kMaxItemsPerLane; ++j) {
            if (reg_i[j] != kInvalidTokenId && detail::top16_better(reg_v[j], reg_i[j], bv, bi)) {
                bv = reg_v[j];
                bi = reg_i[j];
            }
        }
        const float wave_max = rdna3_wave32_max_f32_dpp(bv);
        const int32_t tie_id = (bi != kInvalidTokenId && bv == wave_max) ? bi : kInvalidTokenId;
        const int32_t win_id = rdna3_wave32_min_i32_dpp(tie_id);

        if (lane == 0) {
            out_val[slot_out_base + static_cast<size_t>(k)] = wave_max;
            out_tok[slot_out_base + static_cast<size_t>(k)] = (win_id != kInvalidTokenId) ? win_id : -1;
        }
        if (win_id != kInvalidTokenId) {
            #pragma unroll
            for (int j = 0; j < kMaxItemsPerLane; ++j) {
                if (reg_i[j] == win_id) {
                    reg_i[j] = kInvalidTokenId;
                    reg_v[j] = -INFINITY;
                }
            }
        }
    }
}

#endif  // __HIPCC__

/// Exact C++20 host reference for the fused 2-bit screened head Top-16 kernel.
inline bool swift_head2bit_screen_host_ref(
    const uint32_t* w2bit_packed,
    const uint32_t* act_i8x4,
    const float* d_w,
    const float* d_act,
    const float* zero_w,
    const int32_t* sum_act_i32,
    const int32_t* cand_ids,
    float* out_val,
    int32_t* out_tok,
    int m_slots,
    int top_k,
    int n_words_per_cand) noexcept {
    if (w2bit_packed == nullptr || act_i8x4 == nullptr || cand_ids == nullptr ||
        out_val == nullptr || out_tok == nullptr) {
        return false;
    }
    if (m_slots <= 0 || n_words_per_cand <= 0 || !is_supported_screen_k(top_k)) {
        return false;
    }

    float scores[kMaxCandidates];
    for (int slot = 0; slot < m_slots; ++slot) {
        const size_t slot_cand_base = static_cast<size_t>(slot) * static_cast<size_t>(top_k);
        const size_t act_base = static_cast<size_t>(slot) * static_cast<size_t>(n_words_per_cand) * 4u;
        for (int idx = 0; idx < top_k; ++idx) {
            const size_t gidx = slot_cand_base + static_cast<size_t>(idx);
            const size_t w_base = gidx * static_cast<size_t>(n_words_per_cand);
            int32_t dot = 0;
            for (int w = 0; w < n_words_per_cand; ++w) {
                const uint32_t pw = w2bit_packed[w_base + static_cast<size_t>(w)];
                const size_t ab = act_base + static_cast<size_t>(w) * 4u;
                dot = rdna3_unpack_2bit_16x_dot4_iu8(
                    pw, act_i8x4[ab + 0u], act_i8x4[ab + 1u],
                    act_i8x4[ab + 2u], act_i8x4[ab + 3u], dot);
            }
            const float dw = (d_w != nullptr) ? d_w[gidx] : 1.0f;
            const float da = (d_act != nullptr) ? d_act[slot] : 1.0f;
            const float zw = (zero_w != nullptr) ? zero_w[gidx] : 0.0f;
            const int32_t sa = (sum_act_i32 != nullptr) ? sum_act_i32[slot] : 0;
            scores[idx] = score_2bit_scaled_f32(dot, dw, da, zw, sa);
        }
        const size_t out_base = static_cast<size_t>(slot) * static_cast<size_t>(kTopKOut);
        if (!swift_head2bit_topk16_screen_host(
                scores, cand_ids + slot_cand_base, top_k,
                out_val + out_base, out_tok + out_base)) {
            return false;
        }
    }
    return true;
}

}  // namespace strata::spec::swift_w6

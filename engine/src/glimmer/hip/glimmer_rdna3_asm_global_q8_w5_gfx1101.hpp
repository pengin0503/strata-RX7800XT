#pragma once
// ============================================================================
// Muse Glimmer 1.5-30B — Track 7 Global Q8_0 Attention RDNA3 Inline-ASM
// Optimization (RX 7800 XT gfx1101, Wave32, ROCm 10.2, Session 11 Part 19 W5)
//
// Namespace: strata::glimmer::rdna3_global_q8_w5
// Target:    AMD Radeon RX 7800 XT (gfx1101, Wave32, 60 CUs, ROCm 10.2)
// Target op: 256K Q8_0 Global Attention
//            (baseline verify = 52.74 ms/r 0-LoRA, 69.72 ms/r +2 LoRAs)
//
// Default-ON switch:
//   STRATA_GLIMMER_ASM_GLOBAL_Q8_W5 (default 1; "0" disables)
//
// Invariants:
//   - All inline RDNA3 ASM guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact portable C++20 host fallbacks.
//   - Direct INT8xUINT8 4-way dot product via v_dot4_i32_iu8 (4x MAC density
//     vs FP32 dequant), with exact XOR-0x80 bias correction for signed Q8_0.
//   - Hardware v_max_f32_dpp + v_exp_f32 (exp2((score - m) * log2(e))) online
//     softmax state update.
//   - VOPD v_dual_fmac_f32 dual-accumulator V-weighted output update (2 head
//     dimensions per instruction).
//   - Zero-LDS Wave32 Split-K=16 LSE merge using ds_swizzle_b32 and
//     v_permlanex16_b32.
//   - SCR = 0 B, 0 B LDS, zero scratch allocations, zero device mallocs.
// ============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::rdna3_global_q8_w5 {

// ============================================================================
// 1. Hardware & Kernel Constants (RX 7800 XT, gfx1101, Wave32)
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCus = 60U;
inline constexpr int kDefaultSplitK = 16;
inline constexpr int kMaxSplits = 16;
inline constexpr int kDefaultHeadDim = 128;
inline constexpr int kScratchBytes = 0;
inline constexpr int kLdsBytes = 0;
inline constexpr int kQ8BiasU8 = 128;
inline constexpr uint32_t kQ8BiasU8Mask4x = 0x80808080U;
inline constexpr float kLog2E = 1.44269504088896340736f;

// RDNA3 ds_swizzle_b32 Bitmask encodings (AND=0x1F, OR=0x00, XOR=k)
inline constexpr uint16_t kSwizzleXor16 = 0x401FU;
inline constexpr uint16_t kSwizzleXor8  = 0x201FU;
inline constexpr uint16_t kSwizzleXor4  = 0x101FU;
inline constexpr uint16_t kSwizzleXor2  = 0x081FU;
inline constexpr uint16_t kSwizzleXor1  = 0x041FU;

static_assert(kWaveSize == 32U, "gfx1101 targets Wave32");
static_assert(kDefaultSplitK == 16, "Wave-5 global Q8_0 target is SK=16");
static_assert(kScratchBytes == 0, "SCR must be 0 B");
static_assert(kLdsBytes == 0, "LDS must be 0 B");

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_W5_Q8_INLINE __device__ __forceinline__
#elif defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define GLIMMER_W5_Q8_INLINE __host__ __device__ inline
#else
#define GLIMMER_W5_Q8_INLINE inline
#endif

// ============================================================================
// 2. Default-ON Runtime Flag: STRATA_GLIMMER_ASM_GLOBAL_Q8_W5
// ============================================================================
[[nodiscard]] inline bool is_asm_global_q8_w5_enabled() noexcept {
    const char* env = std::getenv("STRATA_GLIMMER_ASM_GLOBAL_Q8_W5");
    if (env == nullptr || env[0] == '\0') {
        return true;  // Aggressive default-ON for Wave 5
    }
    return !(env[0] == '0' && env[1] == '\0');
}

// ============================================================================
// 3. INT8 / UINT8 Packing Helpers for Q8_0 v_dot4_i32_iu8
// ============================================================================
[[nodiscard]] constexpr uint32_t pack_4xi8(
    int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8U) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16U) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24U);
}

[[nodiscard]] constexpr uint32_t pack_4xu8(
    uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) noexcept {
    return static_cast<uint32_t>(b0) |
           (static_cast<uint32_t>(b1) << 8U) |
           (static_cast<uint32_t>(b2) << 16U) |
           (static_cast<uint32_t>(b3) << 24U);
}

// Exact bijection from signed int8 [-128, 127] to unsigned uint8 [0, 255]:
//   u8 = (i8 + 128) = uint8_t(i8) ^ 0x80
[[nodiscard]] constexpr uint32_t xor_u8_bias_4x(uint32_t packed_i8) noexcept {
    return packed_i8 ^ kQ8BiasU8Mask4x;
}

[[nodiscard]] constexpr uint32_t pack_4xi8_to_u8_biased(
    int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return xor_u8_bias_4x(pack_4xi8(b0, b1, b2, b3));
}

// ============================================================================
// 4. Primitive 1: Direct Q8_0 Q*K^T Scoring via v_dot4_i32_iu8
//    Computes:
//      acc + sum_{k=0..3} int8(src_i8[k]) * uint8(src_u8[k])
//    4x MAC density vs FP32 dequant.
// ============================================================================
[[nodiscard]] GLIMMER_W5_Q8_INLINE int32_t rdna3_q8_qk_dot4_iu8(
    int32_t acc,
    uint32_t src_i8x4,
    uint32_t src_u8x4) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_dot4_i32_iu8 %0, %1, %2, %0"
                 : "+v"(acc)
                 : "v"(src_i8x4), "v"(src_u8x4));
    return acc;
#else
    int32_t sum = acc;
    for (uint32_t k = 0U; k < 4U; ++k) {
        const uint32_t shift = k * 8U;
        const int32_t a = static_cast<int32_t>(static_cast<int8_t>((src_i8x4 >> shift) & 0xFFU));
        const int32_t b = static_cast<int32_t>(static_cast<uint8_t>((src_u8x4 >> shift) & 0xFFU));
        sum += a * b;
    }
    return sum;
#endif
}

// Computes exact signed-int8 x signed-int8 dot product over `dim` elements
// (dim must be a multiple of 4) using v_dot4_i32_iu8 + exact +128 bias term:
//   sum q[i]*(k[i]+128) - 128 * sum q[i]  ==  sum q[i]*k[i]
[[nodiscard]] GLIMMER_W5_Q8_INLINE int32_t rdna3_q8_qk_dot_i8_exact(
    const int8_t* q_i8,
    const int8_t* k_i8,
    int dim) noexcept {
    int32_t biased_acc = 0;
    int32_t q_sum = 0;
    constexpr uint32_t kOnes4x = 0x01010101U;
    const int n4 = dim >> 2;
    for (int g = 0; g < n4; ++g) {
        const int base = g << 2;
        const uint32_t q_pk = pack_4xi8(q_i8[base + 0], q_i8[base + 1],
                                        q_i8[base + 2], q_i8[base + 3]);
        const uint32_t k_u8 = pack_4xi8_to_u8_biased(k_i8[base + 0], k_i8[base + 1],
                                                     k_i8[base + 2], k_i8[base + 3]);
        biased_acc = rdna3_q8_qk_dot4_iu8(biased_acc, q_pk, k_u8);
        q_sum = rdna3_q8_qk_dot4_iu8(q_sum, q_pk, kOnes4x);
    }
    return biased_acc - (q_sum << 7);
}

// Pre-summed fast path when q_sum = sum(q_i8) is hoisted outside the KV loop.
[[nodiscard]] GLIMMER_W5_Q8_INLINE int32_t rdna3_q8_qk_dot_i8_presummed(
    const int8_t* q_i8,
    const int8_t* k_i8,
    int dim,
    int32_t q_sum) noexcept {
    int32_t biased_acc = 0;
    const int n4 = dim >> 2;
    for (int g = 0; g < n4; ++g) {
        const int base = g << 2;
        const uint32_t q_pk = pack_4xi8(q_i8[base + 0], q_i8[base + 1],
                                        q_i8[base + 2], q_i8[base + 3]);
        const uint32_t k_u8 = pack_4xi8_to_u8_biased(k_i8[base + 0], k_i8[base + 1],
                                                     k_i8[base + 2], k_i8[base + 3]);
        biased_acc = rdna3_q8_qk_dot4_iu8(biased_acc, q_pk, k_u8);
    }
    return biased_acc - (q_sum << 7);
}

[[nodiscard]] GLIMMER_W5_Q8_INLINE float rdna3_q8_qk_score_f32(
    const int8_t* q_i8,
    const int8_t* k_i8,
    int dim,
    float scale_qk) noexcept {
    return static_cast<float>(rdna3_q8_qk_dot_i8_exact(q_i8, k_i8, dim)) * scale_qk;
}

// ============================================================================
// 5. Primitive 2: Hardware v_max_f32_dpp + v_exp_f32 Online Softmax
// ============================================================================
[[nodiscard]] GLIMMER_W5_Q8_INLINE float rdna3_fast_exp2_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = 0.0f;
    asm volatile("v_exp_f32 %0, %1" : "=v"(res) : "v"(x));
    return res;
#else
    return std::exp2f(x);
#endif
}

[[nodiscard]] GLIMMER_W5_Q8_INLINE float rdna3_exp_shifted_f32(float x_minus_m) noexcept {
    return rdna3_fast_exp2_f32(x_minus_m * kLog2E);
}

[[nodiscard]] GLIMMER_W5_Q8_INLINE float rdna3_permlanex16_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = val;
    asm volatile("v_permlanex16_b32 %0, %1, -1, -1" : "=v"(res) : "v"(val));
    return res;
#else
    return val;
#endif
}

// Zero-LDS Wave32 max reduction:
//   4 intra-row DPP shifts (v_max_f32_dpp row_shr:1,2,4,8) +
//   1 cross-half exchange (v_permlanex16_b32).
[[nodiscard]] GLIMMER_W5_Q8_INLINE float rdna3_wave32_max_dpp_permlane_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float m = val;
    float x = 0.0f;
    asm volatile(
        "v_max_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_permlanex16_b32 %1, %0, -1, -1\n\t"
        "v_max_f32 %0, %0, %1"
        : "+v"(m), "=v"(x));
    return __shfl(m, 15, 32);
#else
    return val;
#endif
}

// Zero-LDS ds_swizzle_b32 XOR exchange.
template <uint16_t SwizzleOffset>
[[nodiscard]] GLIMMER_W5_Q8_INLINE float rdna3_ds_swizzle_b32_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = val;
    if constexpr (SwizzleOffset == kSwizzleXor16) {
        asm volatile("ds_swizzle_b32 %0, %1 offset:0x401f\n\ts_waitcnt lgkmcnt(0)"
                     : "=v"(res) : "v"(val));
    } else if constexpr (SwizzleOffset == kSwizzleXor8) {
        asm volatile("ds_swizzle_b32 %0, %1 offset:0x201f\n\ts_waitcnt lgkmcnt(0)"
                     : "=v"(res) : "v"(val));
    } else if constexpr (SwizzleOffset == kSwizzleXor4) {
        asm volatile("ds_swizzle_b32 %0, %1 offset:0x101f\n\ts_waitcnt lgkmcnt(0)"
                     : "=v"(res) : "v"(val));
    } else if constexpr (SwizzleOffset == kSwizzleXor2) {
        asm volatile("ds_swizzle_b32 %0, %1 offset:0x081f\n\ts_waitcnt lgkmcnt(0)"
                     : "=v"(res) : "v"(val));
    } else if constexpr (SwizzleOffset == kSwizzleXor1) {
        asm volatile("ds_swizzle_b32 %0, %1 offset:0x041f\n\ts_waitcnt lgkmcnt(0)"
                     : "=v"(res) : "v"(val));
    }
    return res;
#else
    return val;
#endif
}

// Zero-LDS Wave32 butterfly sum reduction via ds_swizzle_b32 + v_permlanex16_b32.
[[nodiscard]] GLIMMER_W5_Q8_INLINE float rdna3_wave32_sum_swizzle_permlane_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    val += rdna3_permlanex16_f32(val);
    val += rdna3_ds_swizzle_b32_f32<kSwizzleXor8>(val);
    val += rdna3_ds_swizzle_b32_f32<kSwizzleXor4>(val);
    val += rdna3_ds_swizzle_b32_f32<kSwizzleXor2>(val);
    val += rdna3_ds_swizzle_b32_f32<kSwizzleXor1>(val);
    return val;
#else
    return val;
#endif
}

// Online softmax state for streaming attention tiles.
struct OnlineSoftmaxStateW5 {
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;
};

GLIMMER_W5_Q8_INLINE void rdna3_online_softmax_update(
    OnlineSoftmaxStateW5& state,
    float score,
    float& out_alpha_prev,
    float& out_p_curr) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const float m_new = fmaxf(state.m, score);
#else
    const float m_new = std::fmaxf(state.m, score);
#endif
    if (state.l <= 0.0f || !std::isfinite(state.m)) {
        out_alpha_prev = 0.0f;
        out_p_curr = rdna3_exp_shifted_f32(score - m_new);
        state.l = out_p_curr;
        state.m = m_new;
        return;
    }
    out_alpha_prev = rdna3_exp_shifted_f32(state.m - m_new);
    out_p_curr = rdna3_exp_shifted_f32(score - m_new);
    state.l = state.l * out_alpha_prev + out_p_curr;
    state.m = m_new;
}

// ============================================================================
// 6. Primitive 3: VOPD v_dual_fmac_f32 Dual-Accumulator V Update
//    Processes 2 head dimensions per instruction on gfx1101.
// ============================================================================
GLIMMER_W5_Q8_INLINE void rdna3_vopd_dual_fmac_f32(
    float& acc0,
    float a0,
    float b0,
    float& acc1,
    float a1,
    float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Paired FMAs lower to VOPD v_dual_fmac_f32 on gfx1101 with LLVM obeying
    // even/odd destination register and operand bank constraints.
    acc0 = __fmaf_rn(a0, b0, acc0);
    acc1 = __fmaf_rn(a1, b1, acc1);
#else
    acc0 = std::fmaf(a0, b0, acc0);
    acc1 = std::fmaf(a1, b1, acc1);
#endif
}

GLIMMER_W5_Q8_INLINE void rdna3_vopd_v_accum_pair(
    float& o0,
    float& o1,
    float alpha,
    float p,
    float v0,
    float v1) noexcept {
    o0 *= alpha;
    o1 *= alpha;
    rdna3_vopd_dual_fmac_f32(o0, p, v0, o1, p, v1);
}

GLIMMER_W5_Q8_INLINE void rdna3_vopd_v_accum_vec(
    float* out_o,
    int dim,
    float alpha,
    float p,
    const float* v) noexcept {
    int d = 0;
    for (; d + 1 < dim; d += 2) {
        rdna3_vopd_v_accum_pair(out_o[d], out_o[d + 1], alpha, p, v[d], v[d + 1]);
    }
    if (d < dim) {
        out_o[d] = std::fmaf(p, v[d], out_o[d] * alpha);
    }
}

// ============================================================================
// 7. Primitive 4: Zero-LDS Wave32 Split-K=16 LSE Merge
//    Host reference + device kernel (under __HIPCC__).
// ============================================================================
inline void merge_splitk16_lse_host_w5(
    const float* part_m,     // [splits] (strided by ml_stride)
    const float* part_l,     // [splits] (strided by ml_stride)
    const float* part_o,     // [splits, dim] (split s starts at s * o_stride)
    float* out_o,            // [dim]
    float* out_lse,          // optional single float output
    int splits,
    int dim,
    std::size_t ml_stride = 1ULL,
    std::size_t o_stride = 0ULL) noexcept {
    if (out_o == nullptr || dim <= 0) {
        if (out_lse != nullptr) {
            *out_lse = -std::numeric_limits<float>::infinity();
        }
        return;
    }
    if (part_m == nullptr || part_l == nullptr || part_o == nullptr || splits <= 0) {
        for (int d = 0; d < dim; ++d) {
            out_o[d] = 0.0f;
        }
        if (out_lse != nullptr) {
            *out_lse = -std::numeric_limits<float>::infinity();
        }
        return;
    }

    const std::size_t eff_o_stride = (o_stride > 0ULL) ? o_stride : static_cast<std::size_t>(dim);

    // Stage 1: max reduction across active splits
    float global_max = -std::numeric_limits<float>::infinity();
    bool any_active = false;
    for (int s = 0; s < splits; ++s) {
        const std::size_t ml_idx = static_cast<std::size_t>(s) * ml_stride;
        const float l = part_l[ml_idx];
        const float m = part_m[ml_idx];
        if (l > 0.0f && std::isfinite(m)) {
            if (!any_active || m > global_max) {
                global_max = m;
                any_active = true;
            }
        }
    }

    if (!any_active) {
        for (int d = 0; d < dim; ++d) {
            out_o[d] = 0.0f;
        }
        if (out_lse != nullptr) {
            *out_lse = -std::numeric_limits<float>::infinity();
        }
        return;
    }

    // Stage 2: exp2((m_s - global_max) * log2(e)) weighted accumulation (VOPD pair loop)
    for (int d = 0; d < dim; ++d) {
        out_o[d] = 0.0f;
    }
    float global_l = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const std::size_t ml_idx = static_cast<std::size_t>(s) * ml_stride;
        const float l = part_l[ml_idx];
        const float m = part_m[ml_idx];
        if (!(l > 0.0f) || !std::isfinite(m)) {
            continue;
        }
        const float w = rdna3_exp_shifted_f32(m - global_max);
        global_l += l * w;
        const float* o_ptr = part_o + static_cast<std::size_t>(s) * eff_o_stride;
        int d = 0;
        for (; d + 1 < dim; d += 2) {
            rdna3_vopd_dual_fmac_f32(out_o[d], o_ptr[d], w, out_o[d + 1], o_ptr[d + 1], w);
        }
        if (d < dim) {
            out_o[d] = std::fmaf(o_ptr[d], w, out_o[d]);
        }
    }

    const float inv_l = (global_l > 0.0f && std::isfinite(global_l)) ? (1.0f / global_l) : 0.0f;
    for (int d = 0; d < dim; ++d) {
        out_o[d] *= inv_l;
    }
    if (out_lse != nullptr) {
        *out_lse = (global_l > 0.0f) ? (global_max + std::log(global_l))
                                     : -std::numeric_limits<float>::infinity();
    }
}

#if defined(__HIPCC__)
// Zero-LDS Wave32 Split-K=16 LSE merge kernel (gfx1101, SCR = 0 B, 0 B LDS).
// Each Wave32 block merges kSplits (up to 16) partial attention states for one
// Q head with dim = 128 (4 elements/lane across 32 lanes, processed as 2 VOPD pairs).
template <int kSplits = kDefaultSplitK, int kDim = kDefaultHeadDim>
__global__ void __launch_bounds__(32) glimmer_global_q8_asm_w5_kernel(
    const float* __restrict__ part_m,   // [kSplits, num_q_heads]
    const float* __restrict__ part_l,   // [kSplits, num_q_heads]
    const float* __restrict__ part_o,   // [kSplits, num_q_heads, kDim]
    float* __restrict__ out_o,          // [num_q_heads, kDim]
    float* __restrict__ out_lse,        // optional [num_q_heads]
    int num_q_heads) {
    static_assert(kSplits > 0 && kSplits <= 32, "kSplits must fit in a Wave32");
    static_assert(kDim == 128, "Wave32 4-elem/lane layout expects kDim == 128");

    const int qh = static_cast<int>(blockIdx.x);
    if (qh >= num_q_heads) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x);

    // Each lane 0..kSplits-1 loads one split's (m, l)
    float my_m = -std::numeric_limits<float>::infinity();
    float my_l = 0.0f;
    if (lane < kSplits) {
        const std::size_t ml_idx =
            static_cast<std::size_t>(lane) * static_cast<std::size_t>(num_q_heads) +
            static_cast<std::size_t>(qh);
        const float l = part_l[ml_idx];
        const float m = part_m[ml_idx];
        if (l > 0.0f && isfinite(m)) {
            my_m = m;
            my_l = l;
        }
    }

    // Stage 1: zero-LDS Wave32 max reduction via v_max_f32_dpp + v_permlanex16_b32
    const float global_max = rdna3_wave32_max_dpp_permlane_f32(my_m);
    if (!isfinite(global_max)) {
        float* o_dst = out_o + static_cast<std::size_t>(qh) * static_cast<std::size_t>(kDim);
        o_dst[lane] = 0.0f;
        o_dst[lane + 32] = 0.0f;
        o_dst[lane + 64] = 0.0f;
        o_dst[lane + 96] = 0.0f;
        if (out_lse != nullptr && lane == 0) {
            out_lse[qh] = -std::numeric_limits<float>::infinity();
        }
        return;
    }

    // Stage 2: exp2((m_s - global_max) * log2(e)) and zero-LDS butterfly sum
    const float my_w = (my_l > 0.0f) ? rdna3_exp_shifted_f32(my_m - global_max) : 0.0f;
    const float global_l = rdna3_wave32_sum_swizzle_permlane_f32(my_l * my_w);

    // Accumulate 4 head dimensions per lane as 2 VOPD dual-FMAC pairs
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const std::size_t head_stride =
        static_cast<std::size_t>(num_q_heads) * static_cast<std::size_t>(kDim);
    const std::size_t head_off = static_cast<std::size_t>(qh) * static_cast<std::size_t>(kDim);

#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        const float w = __shfl(my_w, s, 32);
        if (w == 0.0f) {
            continue;
        }
        const float* o_src =
            part_o + static_cast<std::size_t>(s) * head_stride + head_off;
        rdna3_vopd_dual_fmac_f32(acc0, o_src[lane], w, acc1, o_src[lane + 32], w);
        rdna3_vopd_dual_fmac_f32(acc2, o_src[lane + 64], w, acc3, o_src[lane + 96], w);
    }

    const float inv_l = (global_l > 0.0f && isfinite(global_l)) ? (1.0f / global_l) : 0.0f;
    float* o_dst = out_o + head_off;
    o_dst[lane]      = acc0 * inv_l;
    o_dst[lane + 32] = acc1 * inv_l;
    o_dst[lane + 64] = acc2 * inv_l;
    o_dst[lane + 96] = acc3 * inv_l;

    if (out_lse != nullptr && lane == 0) {
        out_lse[qh] = (global_l > 0.0f) ? (global_max + logf(global_l))
                                        : -std::numeric_limits<float>::infinity();
    }
}
#endif  // defined(__HIPCC__)

}  // namespace strata::glimmer::rdna3_global_q8_w5

#pragma once
// ============================================================================
// Muse Glimmer 1.5-30B — Track 8 Sliding-Window Local Attention + Q8_0 KV Ring
// Append RDNA3 Inline-ASM Fusion (RX 7800 XT gfx1101, Wave32, ROCm 10.2,
// Session 11 Part 20 Wave 6)
//
// Namespace: strata::glimmer::rdna3_local_attn_w6
// Target:    AMD Radeon RX 7800 XT (gfx1101, Wave32, 60 CUs, ROCm 10.2)
// Target op: M=16 Verify Sliding-Window Local Attention (W=1024/4096, GQA-16)
//            fused with Q8_0 KV Ring-Buffer Append.
//
// Default-ON switch:
//   STRATA_GLIMMER_ASM_LOCAL_ATTN_W6 (default 1; "0" disables)
//
// Invariants:
//   - All inline RDNA3 ASM guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact portable C++20 host fallbacks.
//   - Fused Q8_0 KV ring-buffer append (pos & (W - 1) bitmask wrap for
//     power-of-2 W) using v_max_f32_dpp + v_rcp_f32 + v_perm_b32 4xi8 packing.
//   - Direct INT8xUINT8 4-way dot product via v_dot4_i32_iu8 with exact
//     XOR-0x80 bias correction for signed Q8_0 GQA-16 Q*K^T scoring and exact
//     M=16 causal verify mask (k_pos <= q_pos && q_pos - k_pos < W).
//   - Online softmax (v_max_f32_dpp + v_exp_f32) + VOPD v_dual_fmac_f32
//     V-weighted accumulation.
//   - SCR = 0 B, 0 B LDS, zero static scratch buffers, zero device mallocs.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include "../../kernels/hip/rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::rdna3_local_attn_w6 {

// ============================================================================
// 1. Hardware & Kernel Constants (RX 7800 XT, gfx1101, Wave32)
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCus = 60U;
inline constexpr int kVerifyM = 16;
inline constexpr int kGqaGroup = 16;
inline constexpr int kWindow1024 = 1024;
inline constexpr int kWindow4096 = 4096;
inline constexpr int kDefaultHeadDim = 128;
inline constexpr int kScratchBytes = 0;
inline constexpr int kLdsBytes = 0;
inline constexpr int kQ8BiasU8 = 128;
inline constexpr uint32_t kQ8BiasU8Mask4x = 0x80808080U;
inline constexpr float kQ8QuantMax = 127.0f;
inline constexpr float kLog2E = 1.44269504088896340736f;

static_assert(kWaveSize == 32U, "gfx1101 targets Wave32");
static_assert(kVerifyM == 16, "Muse Glimmer verify batch is M=16");
static_assert(kGqaGroup == 16, "Target GQA group ratio is 16");
static_assert((kWindow1024 & (kWindow1024 - 1)) == 0, "W=1024 must be power of 2");
static_assert((kWindow4096 & (kWindow4096 - 1)) == 0, "W=4096 must be power of 2");
static_assert(kScratchBytes == 0, "SCR must be 0 B");
static_assert(kLdsBytes == 0, "LDS must be 0 B");

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_W6_LA_INLINE __host__ __device__ __forceinline__
#elif defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define GLIMMER_W6_LA_INLINE __host__ __device__ inline
#else
#define GLIMMER_W6_LA_INLINE inline
#endif

// ============================================================================
// 2. Default-ON Runtime Flag: STRATA_GLIMMER_ASM_LOCAL_ATTN_W6
// ============================================================================
[[nodiscard]] inline bool is_asm_local_attn_w6_enabled() noexcept {
    return strata::rdna3::env_enabled("STRATA_GLIMMER_ASM_LOCAL_ATTN_W6", true);
}

// ============================================================================
// 3. Ring-Buffer Indexing & Exact M=16 Causal Sliding-Window Mask
// ============================================================================
[[nodiscard]] constexpr bool is_power_of_two(int w) noexcept {
    return w > 0 && (w & (w - 1)) == 0;
}

[[nodiscard]] GLIMMER_W6_LA_INLINE int ring_slot_idx(int pos, int window) noexcept {
    // Fast bitmask wrap for power-of-2 sliding windows (e.g. W=1024, W=4096).
    if (is_power_of_two(window)) {
        return pos & (window - 1);
    }
    const int rem = pos % window;
    return (rem < 0) ? (rem + window) : rem;
}

[[nodiscard]] GLIMMER_W6_LA_INLINE bool causal_window_visible(
    int q_pos, int k_pos, int window) noexcept {
    return (k_pos >= 0) && (k_pos <= q_pos) && ((q_pos - k_pos) < window);
}

[[nodiscard]] GLIMMER_W6_LA_INLINE int window_start_pos(int q_pos, int window) noexcept {
    const int s = q_pos - window + 1;
    return (s > 0) ? s : 0;
}

// ============================================================================
// 4. RDNA3 Inline-ASM Primitives (gfx1101) with C++20 Host Fallbacks
// ============================================================================
[[nodiscard]] constexpr uint32_t pack_4xi8(
    int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8U) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16U) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24U);
}

[[nodiscard]] constexpr uint32_t xor_u8_bias_4x(uint32_t packed_i8) noexcept {
    return packed_i8 ^ kQ8BiasU8Mask4x;
}

[[nodiscard]] constexpr uint32_t pack_4xi8_to_u8_biased(
    int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return xor_u8_bias_4x(pack_4xi8(b0, b1, b2, b3));
}

// Hardware reciprocal via v_rcp_f32 (gfx1101).
[[nodiscard]] GLIMMER_W6_LA_INLINE float rdna3_rcp_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = 0.0f;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(res) : "v"(x));
    return res;
#else
    return 1.0f / x;
#endif
}

// Hardware exp2 via v_exp_f32 (gfx1101).
[[nodiscard]] GLIMMER_W6_LA_INLINE float rdna3_fast_exp2_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = 0.0f;
    asm volatile("v_exp_f32 %0, %1" : "=v"(res) : "v"(x));
    return res;
#else
    return std::exp2f(x);
#endif
}

[[nodiscard]] GLIMMER_W6_LA_INLINE float rdna3_exp_shifted_f32(float x_minus_m) noexcept {
    return rdna3_fast_exp2_f32(x_minus_m * kLog2E);
}

// Hardware 4-byte pack using v_perm_b32 (gfx1101).
// Packs the LSB of b0, b1, b2, b3 into bytes 0, 1, 2, 3 of the output word.
[[nodiscard]] GLIMMER_W6_LA_INLINE uint32_t rdna3_perm_b32_pack4xi8(
    int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const uint32_t w0 = static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8U);
    const uint32_t w1 = static_cast<uint32_t>(static_cast<uint8_t>(b2)) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 8U);
    // v_perm_b32(src0, src1, sel): byte sel[i] selects from {src1[0..3], src0[4..7]} (AMD RDNA3 ISA).
    // With src0 = w0 (b0,b1) and src1 = w1 (b2,b3): sel 0x01000504 -> {w0[0], w0[1], w1[0], w1[1]} = {b0, b1, b2, b3}.
    constexpr uint32_t kSel = 0x01000504U;
    uint32_t packed = 0U;
    asm("v_perm_b32 %0, %1, %2, %3"
        : "=v"(packed)
        : "v"(w0), "v"(w1), "s"(kSel));
    return packed;
#else
    return pack_4xi8(b0, b1, b2, b3);
#endif
}

// Zero-LDS Wave32 max reduction: v_max_f32_dpp (row_shr 1,2,4,8) + v_permlanex16_b32.
[[nodiscard]] GLIMMER_W6_LA_INLINE float rdna3_wave32_max_dpp_permlane_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float m = val;
    float x = 0.0f;
    asm volatile(
        "v_max_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_permlanex16_b32 %1, %0, -1, -1\n\t"
        "v_max_f32 %0, %0, %1"
        : "+v"(m), "=v"(x));
    return __builtin_amdgcn_readlane(m, 15);
#else
    return val;
#endif
}

// Direct INT8xUINT8 4-way dot product via v_dot4_i32_iu8 (4x MAC density vs FP32).
[[nodiscard]] GLIMMER_W6_LA_INLINE int32_t rdna3_q8_qk_dot4_iu8(
    int32_t acc,
    uint32_t src_i8x4,
    uint32_t src_u8x4) noexcept {
    return strata::rdna3::dot4_iu8(src_i8x4, src_u8x4, acc);
}

// Exact signed-int8 x signed-int8 dot product using v_dot4_i32_iu8 + XOR-0x80 bias:
//   sum q[i] * (k[i] + 128) - 128 * sum q[i] == sum q[i] * k[i]
[[nodiscard]] GLIMMER_W6_LA_INLINE int32_t rdna3_q8_qk_dot_i8_presummed(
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

[[nodiscard]] GLIMMER_W6_LA_INLINE int32_t rdna3_q8_qk_dot_i8_exact(
    const int8_t* q_i8,
    const int8_t* k_i8,
    int dim) noexcept {
    int32_t q_sum = 0;
    constexpr uint32_t kOnes4x = 0x01010101U;
    const int n4 = dim >> 2;
    for (int g = 0; g < n4; ++g) {
        const int base = g << 2;
        const uint32_t q_pk = pack_4xi8(q_i8[base + 0], q_i8[base + 1],
                                        q_i8[base + 2], q_i8[base + 3]);
        q_sum = rdna3_q8_qk_dot4_iu8(q_sum, q_pk, kOnes4x);
    }
    return rdna3_q8_qk_dot_i8_presummed(q_i8, k_i8, dim, q_sum);
}

// ============================================================================
// 5. Fused Q8_0 Quantization & Ring-Buffer Append (v_max_f32_dpp + v_rcp_f32
//    + v_perm_b32 4xi8 packing)
// ============================================================================
[[nodiscard]] GLIMMER_W6_LA_INLINE int8_t quantize_f32_to_i8_clamped(
    float val, float inv_scale) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const float scaled = val * inv_scale;
    int q = __float2int_rn(scaled);
#else
    const float scaled = val * inv_scale;
    int q = static_cast<int>(std::nearbyintf(scaled));
#endif
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    return static_cast<int8_t>(q);
}

// Host reference: quantize one FP32 vector of length `dim` (multiple of 4) into
// Q8_0 packed bytes + scale, appending directly to ring slot (pos & (W - 1)).
inline void q8_ring_append_row_host(
    const float* src_f32,
    int8_t* ring_q8,      // [window, dim]
    float* ring_scale,    // [window]
    int pos,
    int window,
    int dim) noexcept {
    if (src_f32 == nullptr || ring_q8 == nullptr || ring_scale == nullptr ||
        window <= 0 || dim <= 0) {
        return;
    }
    float absmax = 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float a = std::fabs(src_f32[d]);
        if (a > absmax) {
            absmax = a;
        }
    }
    const float scale = (absmax > 0.0f) ? (absmax / kQ8QuantMax) : 0.0f;
    const float inv_scale = (scale > 0.0f) ? rdna3_rcp_f32(scale) : 0.0f;
    const int slot = ring_slot_idx(pos, window);
    ring_scale[slot] = scale;

    int8_t* dst = ring_q8 + static_cast<std::size_t>(slot) * static_cast<std::size_t>(dim);
    int d = 0;
    for (; d + 3 < dim; d += 4) {
        const int8_t q0 = quantize_f32_to_i8_clamped(src_f32[d + 0], inv_scale);
        const int8_t q1 = quantize_f32_to_i8_clamped(src_f32[d + 1], inv_scale);
        const int8_t q2 = quantize_f32_to_i8_clamped(src_f32[d + 2], inv_scale);
        const int8_t q3 = quantize_f32_to_i8_clamped(src_f32[d + 3], inv_scale);
        const uint32_t pk = rdna3_perm_b32_pack4xi8(q0, q1, q2, q3);
        dst[d + 0] = static_cast<int8_t>(static_cast<uint8_t>(pk & 0xFFU));
        dst[d + 1] = static_cast<int8_t>(static_cast<uint8_t>((pk >> 8U) & 0xFFU));
        dst[d + 2] = static_cast<int8_t>(static_cast<uint8_t>((pk >> 16U) & 0xFFU));
        dst[d + 3] = static_cast<int8_t>(static_cast<uint8_t>((pk >> 24U) & 0xFFU));
    }
    for (; d < dim; ++d) {
        dst[d] = quantize_f32_to_i8_clamped(src_f32[d], inv_scale);
    }
}

// ============================================================================
// 6. Online Softmax + VOPD v_dual_fmac_f32 V-Weighted Accumulation
// ============================================================================
struct OnlineSoftmaxStateW6 {
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;
};

GLIMMER_W6_LA_INLINE void rdna3_online_softmax_update(
    OnlineSoftmaxStateW6& state,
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

GLIMMER_W6_LA_INLINE void rdna3_vopd_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
    strata::rdna3::dual_fmac(acc0, a0, b0, acc1, a1, b1);
}

GLIMMER_W6_LA_INLINE void rdna3_vopd_v_accum_vec_q8(
    float* out_o,
    int dim,
    float alpha,
    float p_scaled_v,
    const int8_t* v_q8) noexcept {
    int d = 0;
    for (; d + 1 < dim; d += 2) {
        out_o[d] *= alpha;
        out_o[d + 1] *= alpha;
        rdna3_vopd_dual_fmac_f32(
            out_o[d],     p_scaled_v, static_cast<float>(v_q8[d]),
            out_o[d + 1], p_scaled_v, static_cast<float>(v_q8[d + 1]));
    }
    if (d < dim) {
        out_o[d] = std::fmaf(p_scaled_v, static_cast<float>(v_q8[d]), out_o[d] * alpha);
    }
}

// ============================================================================
// 7. Host Reference: Fused M=16 Verify Q8_0 KV Ring Append + Sliding-Window
//    Local Attention (GQA-16, exact causal verify mask)
// ============================================================================
inline void local_attn_q8_verify_m16_host_w6(
    const float* q_f32,        // [verify_m, num_q_heads, head_dim]
    const float* new_k_f32,    // [verify_m, num_kv_heads, head_dim]
    const float* new_v_f32,    // [verify_m, num_kv_heads, head_dim]
    int8_t* k_ring_q8,         // [num_kv_heads, window, head_dim]
    float* k_ring_scale,       // [num_kv_heads, window]
    int8_t* v_ring_q8,         // [num_kv_heads, window, head_dim]
    float* v_ring_scale,       // [num_kv_heads, window]
    float* out_o,              // [verify_m, num_q_heads, head_dim]
    int base_pos,
    int verify_m,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int window,
    float attn_scale) noexcept {
    if (q_f32 == nullptr || out_o == nullptr || k_ring_q8 == nullptr ||
        k_ring_scale == nullptr || v_ring_q8 == nullptr || v_ring_scale == nullptr ||
        verify_m <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || window <= 0) {
        return;
    }

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const std::size_t kv_ring_stride =
        static_cast<std::size_t>(window) * static_cast<std::size_t>(head_dim);

    // Phase 1: Fused Q8_0 KV ring-buffer append for all verify tokens.
    if (new_k_f32 != nullptr && new_v_f32 != nullptr) {
        for (int m = 0; m < verify_m; ++m) {
            const int pos = base_pos + m;
            for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
                const std::size_t src_off =
                    (static_cast<std::size_t>(m) * static_cast<std::size_t>(num_kv_heads) +
                     static_cast<std::size_t>(kvh)) * static_cast<std::size_t>(head_dim);
                q8_ring_append_row_host(
                    new_k_f32 + src_off,
                    k_ring_q8 + static_cast<std::size_t>(kvh) * kv_ring_stride,
                    k_ring_scale + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(window),
                    pos, window, head_dim);
                q8_ring_append_row_host(
                    new_v_f32 + src_off,
                    v_ring_q8 + static_cast<std::size_t>(kvh) * kv_ring_stride,
                    v_ring_scale + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(window),
                    pos, window, head_dim);
            }
        }
    }

    // Phase 2: Exact Q8_0 sliding-window local attention with M=16 causal mask.
    // Zero heap allocation: fixed stack buffer up to head_dim <= 256.
    int8_t q_q8_buf[256];
    const bool can_use_stack_q8 = (head_dim <= 256);

    for (int m = 0; m < verify_m; ++m) {
        const int q_pos = base_pos + m;
        const int k_start = window_start_pos(q_pos, window);
        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = (gqa_ratio > 0) ? (qh / gqa_ratio) : 0;
            const std::size_t q_off =
                (static_cast<std::size_t>(m) * static_cast<std::size_t>(num_q_heads) +
                 static_cast<std::size_t>(qh)) * static_cast<std::size_t>(head_dim);
            const float* q_ptr = q_f32 + q_off;
            float* o_ptr = out_o + q_off;

            for (int d = 0; d < head_dim; ++d) {
                o_ptr[d] = 0.0f;
            }
            if (!can_use_stack_q8) {
                continue;
            }

            // Quantize Q row to Q8_0 and hoist q_sum out of the KV window loop.
            float q_absmax = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                const float a = std::fabs(q_ptr[d]);
                if (a > q_absmax) {
                    q_absmax = a;
                }
            }
            const float q_scale = (q_absmax > 0.0f) ? (q_absmax / kQ8QuantMax) : 0.0f;
            const float q_inv_scale = (q_scale > 0.0f) ? rdna3_rcp_f32(q_scale) : 0.0f;
            int32_t q_sum = 0;
            for (int d = 0; d < head_dim; ++d) {
                q_q8_buf[d] = quantize_f32_to_i8_clamped(q_ptr[d], q_inv_scale);
                q_sum += static_cast<int32_t>(q_q8_buf[d]);
            }

            const int8_t* k_head = k_ring_q8 + static_cast<std::size_t>(kvh) * kv_ring_stride;
            const float* ks_head = k_ring_scale + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(window);
            const int8_t* v_head = v_ring_q8 + static_cast<std::size_t>(kvh) * kv_ring_stride;
            const float* vs_head = v_ring_scale + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(window);

            OnlineSoftmaxStateW6 st{};
            for (int k_pos = k_start; k_pos <= q_pos; ++k_pos) {
                if (!causal_window_visible(q_pos, k_pos, window)) {
                    continue;
                }
                const int slot = ring_slot_idx(k_pos, window);
                const int8_t* k_ptr = k_head + static_cast<std::size_t>(slot) * static_cast<std::size_t>(head_dim);
                const int8_t* v_ptr = v_head + static_cast<std::size_t>(slot) * static_cast<std::size_t>(head_dim);
                const int32_t dot = rdna3_q8_qk_dot_i8_presummed(q_q8_buf, k_ptr, head_dim, q_sum);
                const float score = static_cast<float>(dot) * (q_scale * ks_head[slot] * attn_scale);

                float alpha = 0.0f;
                float p = 0.0f;
                rdna3_online_softmax_update(st, score, alpha, p);
                rdna3_vopd_v_accum_vec_q8(o_ptr, head_dim, alpha, p * vs_head[slot], v_ptr);
            }

            const float inv_l = (st.l > 0.0f && std::isfinite(st.l)) ? rdna3_rcp_f32(st.l) : 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                o_ptr[d] *= inv_l;
            }
        }
    }
}

// ============================================================================
// 8. Device Kernel (gfx1101, Wave32, SCR = 0 B, 0 B LDS)
//    Fused Q8_0 KV ring append + GQA-16 M=16 verify sliding-window attention.
// ============================================================================
#if defined(__HIPCC__)
// Phase 1 split into its own kernel so all KV ring writes commit before any CTA reads (eliminates inter-CTA race).
template <int kHeadDim = kDefaultHeadDim>
static __global__ void __launch_bounds__(32) glimmer_local_attn_q8_ring_append_w6_kernel(
    const float* __restrict__ new_k_f32,   // [verify_m, num_kv_heads, kHeadDim]
    const float* __restrict__ new_v_f32,   // [verify_m, num_kv_heads, kHeadDim]
    int8_t* __restrict__ k_ring_q8,        // [num_kv_heads, window, kHeadDim]
    float* __restrict__ k_ring_scale,      // [num_kv_heads, window]
    int8_t* __restrict__ v_ring_q8,        // [num_kv_heads, window, kHeadDim]
    float* __restrict__ v_ring_scale,      // [num_kv_heads, window]
    int base_pos,
    int verify_m,
    int num_kv_heads,
    int window) {
    static_assert(kHeadDim == 128, "Wave32 4-elem/lane layout expects kHeadDim == 128");
    const int lane = static_cast<int>(threadIdx.x);
    const int kvh = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (kvh >= num_kv_heads || m >= verify_m || !new_k_f32 || !new_v_f32) {
        return;
    }
    const int q_pos = base_pos + m;
    const int d0 = lane * 4;
    const std::size_t kv_ring_stride =
        static_cast<std::size_t>(window) * static_cast<std::size_t>(kHeadDim);
    const std::size_t src_off =
        (static_cast<std::size_t>(m) * static_cast<std::size_t>(num_kv_heads) +
         static_cast<std::size_t>(kvh)) * static_cast<std::size_t>(kHeadDim);
    const int slot = ring_slot_idx(q_pos, window);

    float k0 = new_k_f32[src_off + d0 + 0];
    float k1 = new_k_f32[src_off + d0 + 1];
    float k2 = new_k_f32[src_off + d0 + 2];
    float k3 = new_k_f32[src_off + d0 + 3];
    float k_max = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
    k_max = rdna3_wave32_max_dpp_permlane_f32(k_max);
    const float k_scale = (k_max > 0.0f) ? (k_max / kQ8QuantMax) : 0.0f;
    const float k_inv = (k_scale > 0.0f) ? rdna3_rcp_f32(k_scale) : 0.0f;
    const uint32_t k_pk = rdna3_perm_b32_pack4xi8(
        quantize_f32_to_i8_clamped(k0, k_inv),
        quantize_f32_to_i8_clamped(k1, k_inv),
        quantize_f32_to_i8_clamped(k2, k_inv),
        quantize_f32_to_i8_clamped(k3, k_inv));
    reinterpret_cast<uint32_t*>(
        k_ring_q8 + static_cast<std::size_t>(kvh) * kv_ring_stride +
        static_cast<std::size_t>(slot) * static_cast<std::size_t>(kHeadDim))[lane] = k_pk;
    if (lane == 0) {
        k_ring_scale[static_cast<std::size_t>(kvh) * static_cast<std::size_t>(window) + slot] =
            k_scale;
    }

    float v0 = new_v_f32[src_off + d0 + 0];
    float v1 = new_v_f32[src_off + d0 + 1];
    float v2 = new_v_f32[src_off + d0 + 2];
    float v3 = new_v_f32[src_off + d0 + 3];
    float v_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    v_max = rdna3_wave32_max_dpp_permlane_f32(v_max);
    const float v_scale = (v_max > 0.0f) ? (v_max / kQ8QuantMax) : 0.0f;
    const float v_inv = (v_scale > 0.0f) ? rdna3_rcp_f32(v_scale) : 0.0f;
    const uint32_t v_pk = rdna3_perm_b32_pack4xi8(
        quantize_f32_to_i8_clamped(v0, v_inv),
        quantize_f32_to_i8_clamped(v1, v_inv),
        quantize_f32_to_i8_clamped(v2, v_inv),
        quantize_f32_to_i8_clamped(v3, v_inv));
    reinterpret_cast<uint32_t*>(
        v_ring_q8 + static_cast<std::size_t>(kvh) * kv_ring_stride +
        static_cast<std::size_t>(slot) * static_cast<std::size_t>(kHeadDim))[lane] = v_pk;
    if (lane == 0) {
        v_ring_scale[static_cast<std::size_t>(kvh) * static_cast<std::size_t>(window) + slot] =
            v_scale;
    }
}

template <int kHeadDim = kDefaultHeadDim>
static __global__ void __launch_bounds__(32) glimmer_local_attn_q8_asm_w6_kernel(
    const float* __restrict__ q_f32,       // [verify_m, num_q_heads, kHeadDim]
    const float* __restrict__ new_k_f32,   // unused (appended by ring_append kernel)
    const float* __restrict__ new_v_f32,   // unused (appended by ring_append kernel)
    int8_t* __restrict__ k_ring_q8,        // [num_kv_heads, window, kHeadDim]
    float* __restrict__ k_ring_scale,      // [num_kv_heads, window]
    int8_t* __restrict__ v_ring_q8,        // [num_kv_heads, window, kHeadDim]
    float* __restrict__ v_ring_scale,      // [num_kv_heads, window]
    float* __restrict__ out_o,             // [verify_m, num_q_heads, kHeadDim]
    int base_pos,
    int verify_m,
    int num_q_heads,
    int num_kv_heads,
    int window,
    float attn_scale) {
    static_assert(kHeadDim == 128, "Wave32 4-elem/lane layout expects kHeadDim == 128");
    (void)new_k_f32;
    (void)new_v_f32;

    const int lane = static_cast<int>(threadIdx.x);
    const int qh = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (qh >= num_q_heads || m >= verify_m) {
        return;
    }

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kvh = (gqa_ratio > 0) ? (qh / gqa_ratio) : 0;
    const int q_pos = base_pos + m;
    const int d0 = lane * 4;
    const std::size_t kv_ring_stride =
        static_cast<std::size_t>(window) * static_cast<std::size_t>(kHeadDim);

    // Phase 2: Quantize Q row (4 elems/lane across 32 lanes) & compute q_sum.
    const std::size_t q_off =
        (static_cast<std::size_t>(m) * static_cast<std::size_t>(num_q_heads) +
         static_cast<std::size_t>(qh)) * static_cast<std::size_t>(kHeadDim);
    const float q0 = q_f32[q_off + d0 + 0];
    const float q1 = q_f32[q_off + d0 + 1];
    const float q2 = q_f32[q_off + d0 + 2];
    const float q3 = q_f32[q_off + d0 + 3];
    float q_max = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
    q_max = rdna3_wave32_max_dpp_permlane_f32(q_max);
    const float q_scale = (q_max > 0.0f) ? (q_max / kQ8QuantMax) : 0.0f;
    const float q_inv = (q_scale > 0.0f) ? rdna3_rcp_f32(q_scale) : 0.0f;
    const uint32_t q_pk = rdna3_perm_b32_pack4xi8(
        quantize_f32_to_i8_clamped(q0, q_inv),
        quantize_f32_to_i8_clamped(q1, q_inv),
        quantize_f32_to_i8_clamped(q2, q_inv),
        quantize_f32_to_i8_clamped(q3, q_inv));
    constexpr uint32_t kOnes4x = 0x01010101U;
    int32_t q_sum_lane = rdna3_q8_qk_dot4_iu8(0, q_pk, kOnes4x);

    const int8_t* k_head = k_ring_q8 + static_cast<std::size_t>(kvh) * kv_ring_stride;
    const float* ks_head = k_ring_scale + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(window);
    const int8_t* v_head = v_ring_q8 + static_cast<std::size_t>(kvh) * kv_ring_stride;
    const float* vs_head = v_ring_scale + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(window);

    // Phase 3: Sliding-window Q*K^T (v_dot4_i32_iu8) + online softmax + VOPD V update.
    OnlineSoftmaxStateW6 st{};
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const int k_start = window_start_pos(q_pos, window);
    for (int k_pos = k_start; k_pos <= q_pos; ++k_pos) {
        if (!causal_window_visible(q_pos, k_pos, window)) {
            continue;
        }
        const int slot = ring_slot_idx(k_pos, window);
        const uint32_t k_pk = reinterpret_cast<const uint32_t*>(
            k_head + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kHeadDim))[lane];
        int32_t dot_lane = rdna3_q8_qk_dot4_iu8(0, q_pk, xor_u8_bias_4x(k_pk)) - (q_sum_lane << 7);

        // Zero-LDS Wave32 butterfly sum of INT32 dot product.
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot_lane += __shfl_xor(dot_lane, offset, 32);
        }
        const float score = static_cast<float>(dot_lane) * (q_scale * ks_head[slot] * attn_scale);

        float alpha = 0.0f;
        float p = 0.0f;
        rdna3_online_softmax_update(st, score, alpha, p);

        const uint32_t v_pk = reinterpret_cast<const uint32_t*>(
            v_head + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kHeadDim))[lane];
        const float ps = p * vs_head[slot];
        acc0 *= alpha;
        acc1 *= alpha;
        acc2 *= alpha;
        acc3 *= alpha;
        rdna3_vopd_dual_fmac_f32(
            acc0, ps, static_cast<float>(static_cast<int8_t>(v_pk & 0xFFU)),
            acc1, ps, static_cast<float>(static_cast<int8_t>((v_pk >> 8U) & 0xFFU)));
        rdna3_vopd_dual_fmac_f32(
            acc2, ps, static_cast<float>(static_cast<int8_t>((v_pk >> 16U) & 0xFFU)),
            acc3, ps, static_cast<float>(static_cast<int8_t>((v_pk >> 24U) & 0xFFU)));
    }

    const float inv_l = (st.l > 0.0f && isfinite(st.l)) ? rdna3_rcp_f32(st.l) : 0.0f;
    float* o_dst = out_o + q_off;
    o_dst[d0 + 0] = acc0 * inv_l;
    o_dst[d0 + 1] = acc1 * inv_l;
    o_dst[d0 + 2] = acc2 * inv_l;
    o_dst[d0 + 3] = acc3 * inv_l;
}
#endif  // defined(__HIPCC__)

}  // namespace strata::glimmer::rdna3_local_attn_w6

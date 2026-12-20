#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace strata::glimmer::rdna3_p16 {

#if defined(__HIPCC__)
#define GLIMMER_P16_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_P16_HD inline
#endif

namespace detail {

// Exact 16-entry non-linear quantization table for IQ4_NL / IQ4_XS.
inline constexpr std::array<int32_t, 16> kIq4NlLut = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

GLIMMER_P16_HD float fast_tanh_gelu(float y) {
    // Hendrycks & Gimpel tanh approximation:
    // 0.5 * y * (1 + tanh(sqrt(2/pi) * (y + 0.044715 * y^3)))
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kCubicCoeff  = 0.044715f;
    const float y2 = y * y;
    const float y3 = y2 * y;
    const float inner = kSqrt2OverPi * (y + kCubicCoeff * y3);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Branchless, overflow-safe fast tanh on RDNA3 gfx1101 using v_exp_f32
    // and v_rcp_f32: tanh(z) = (1 - exp(-2z)) / (1 + exp(-2z)).
    // Clamp to [-10, 10] so exp2 never overflows.
    constexpr float kNegTwoLog2E = -2.8853900818f; // -2 * log2(e)
    float clamped = inner;
    if (clamped > 10.0f) clamped = 10.0f;
    if (clamped < -10.0f) clamped = -10.0f;
    const float arg = clamped * kNegTwoLog2E;
    float exp_val = 0.0f;
    float rcp_val = 0.0f;
    asm volatile(
        "v_exp_f32 %0, %1\n\t"
        : "=v"(exp_val)
        : "v"(arg));
    const float denom = 1.0f + exp_val;
    asm volatile(
        "v_rcp_f32 %0, %1\n\t"
        : "=v"(rcp_val)
        : "v"(denom));
    const float tanh_approx = (1.0f - exp_val) * rcp_val;
    return 0.5f * y * (1.0f + tanh_approx);
#else
    const float tanh_val = std::tanh(inner);
    return 0.5f * y * (1.0f + tanh_val);
#endif
}

GLIMMER_P16_HD float wave32_dpp_sum_all(float val) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Zero-LDS 5-stage Wave32 DPP reduction:
    //   Stages 1-4: row_shr:{1,2,4,8} accumulate each 16-lane row into lanes 15 and 31.
    //   Stage 5:    v_permlanex16_b32 (XOR 16) swaps lanes 15 <-> 31 and adds.
    //   Broadcast:  v_readlane_b32 lane 15 broadcasts the 32-lane sum to all lanes.
    float acc = val;
    asm volatile(
        "v_add_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        : "+v"(acc));
    float swapped = 0.0f;
    asm volatile(
        "v_permlanex16_b32 %0, %1, -1, -1\n\t"
        : "=v"(swapped)
        : "v"(acc));
    acc += swapped;
    float broadcast = 0.0f;
    asm volatile(
        "v_readlane_b32 s0, %1, 15\n\t"
        "v_mov_b32 %0, s0\n\t"
        : "=v"(broadcast)
        : "v"(acc)
        : "s0");
    return broadcast;
#else
    // Single-lane host fallback (identity; full 32-lane sim is in simulate_wave32_dpp_layernorm_gelu).
    return val;
#endif
}

// Host simulation of the exact 5-stage Wave32 DPP reduction:
// row_shr:{1,2,4,8} within each 16-lane row, then permlane16 XOR 16, then lane-15 broadcast.
inline std::array<float, 32> host_wave32_dpp_reduce_sum(const std::array<float, 32>& in) {
    std::array<float, 32> cur = in;
    constexpr std::array<uint32_t, 4> kShifts = {1u, 2u, 4u, 8u};
    for (uint32_t s : kShifts) {
        std::array<float, 32> next = cur;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t row_lane = lane & 15u;
            const float shifted = (row_lane >= s) ? cur[lane - s] : 0.0f;
            next[lane] = cur[lane] + shifted;
        }
        cur = next;
    }

    // Stage 5: permlane16 XOR 16 swaps row 0 <-> row 1 (lane 15 <-> lane 31).
    std::array<float, 32> combined{};
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        combined[lane] = cur[lane] + cur[lane ^ 16u];
    }

    // Broadcast lane 15 to all 32 lanes (matching v_readlane_b32 ..., 15).
    const float total = combined[15];
    std::array<float, 32> out{};
    out.fill(total);
    return out;
}

} // namespace detail

// 1. Extract 2-bit unsigned Q2_K quant in [0..3].
GLIMMER_P16_HD uint32_t rdna3_bfe_q2k_unpack_2bit(uint32_t qs_word, uint32_t bit_off) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out = 0u;
    asm volatile(
        "v_bfe_u32 %0, %1, %2, 2\n\t"
        : "=v"(out)
        : "v"(qs_word), "v"(bit_off));
    return out;
#else
    return (qs_word >> (bit_off & 31u)) & 0x3u;
#endif
}

// 2. Extract 2-bit low + 1-bit high Q3_K quant, returning signed value in [-4..3].
//    Formula: (low_2bit | (high_1bit << 2)) - 4  ==  low_2bit - (high_1bit ? 0 : 4).
GLIMMER_P16_HD int32_t rdna3_bfe_q3k_unpack_signed(
    uint32_t qs_word,
    uint32_t hmask_word,
    uint32_t qs_bit_off,
    uint32_t hmask_bit_off) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    asm volatile(
        "v_bfe_u32 %0, %2, %4, 2\n\t"
        "v_bfe_u32 %1, %3, %5, 1\n\t"
        : "=v"(lo), "=v"(hi)
        : "v"(qs_word), "v"(hmask_word), "v"(qs_bit_off), "v"(hmask_bit_off));
    return static_cast<int32_t>(lo | (hi << 2u)) - 4;
#else
    const uint32_t lo = (qs_word >> (qs_bit_off & 31u)) & 0x3u;
    const uint32_t hi = (hmask_word >> (hmask_bit_off & 31u)) & 0x1u;
    return static_cast<int32_t>(lo | (hi << 2u)) - 4;
#endif
}

// 3. Extract 4-bit unsigned IQ4_XS LUT index in [0..15].
GLIMMER_P16_HD uint32_t rdna3_bfe_iq4xs_unpack_idx(uint32_t qs_word, uint32_t nib_bit_off) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t out = 0u;
    asm volatile(
        "v_bfe_u32 %0, %1, %2, 4\n\t"
        : "=v"(out)
        : "v"(qs_word), "v"(nib_bit_off));
    return out;
#else
    return (qs_word >> (nib_bit_off & 31u)) & 0xFu;
#endif
}

// 4. Branchless lookup into the standard 16-entry IQ4_NL LUT:
//    {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
GLIMMER_P16_HD int32_t rdna3_iq4nl_lut_lookup(uint32_t idx) {
    const uint32_t k = idx & 0xFu;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Pack the 16 signed 8-bit entries into four 32-bit constants.
    // v_perm_b32 selects byte (k & 7) into lane byte 0; v_cndmask_b32 selects half;
    // v_bfe_i32 sign-extends bits [7:0] to int32_t.
    constexpr uint32_t kLo0 = 0xBFAD9881u; // -127, -104, -83, -65
    constexpr uint32_t kLo1 = 0xF6EADDCFu; //  -49,  -35, -22, -10
    constexpr uint32_t kHi0 = 0x26190D01u; //    1,   13,  25,  38
    constexpr uint32_t kHi1 = 0x71594535u; //   53,   69,  89, 113
    const uint32_t sel = k & 7u;
    uint32_t p_lo = 0u;
    uint32_t p_hi = 0u;
    int32_t out = 0;
    asm volatile(
        "v_perm_b32 %0, %3, %4, %7\n\t"
        "v_perm_b32 %1, %5, %6, %7\n\t"
        "v_cmp_le_u32_e32 vcc_lo, 8, %8\n\t"
        "v_cndmask_b32 %0, %0, %1, vcc_lo\n\t"
        "v_bfe_i32 %2, %0, 0, 8\n\t"
        : "=&v"(p_lo), "=&v"(p_hi), "=v"(out)
        : "v"(kLo1), "v"(kLo0), "v"(kHi1), "v"(kHi0), "v"(sel), "v"(k)
        : "vcc_lo");
    return out;
#else
    int32_t acc = 0;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t eq = static_cast<uint32_t>(k == i);
        const uint32_t mask = 0u - eq;
        acc |= static_cast<int32_t>(static_cast<uint32_t>(detail::kIq4NlLut[i]) & mask);
    }
    return acc;
#endif
}

// 5. Per-lane Zero-LDS 5-stage Wave32 DPP LayerNorm + fast tanh GELU.
GLIMMER_P16_HD float rdna3_wave32_dpp_layernorm_gelu_lane(
    float x,
    float weight,
    float bias,
    float eps) {
    const float sum_x = detail::wave32_dpp_sum_all(x);
    const float mu = sum_x * (1.0f / 32.0f);
    const float dx = x - mu;
    const float sum_sq = detail::wave32_dpp_sum_all(dx * dx);
    const float var = sum_sq * (1.0f / 32.0f);
    float inv_std = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const float var_eps = var + eps;
    asm volatile(
        "v_rsq_f32 %0, %1\n\t"
        : "=v"(inv_std)
        : "v"(var_eps));
#else
    inv_std = 1.0f / std::sqrt(var + eps);
#endif
    const float norm = dx * inv_std * weight + bias;
    return detail::fast_tanh_gelu(norm);
}

// 6. Host-callable 32-lane Wave32 DPP simulator matching the exact 5-stage
//    row_shr:{1,2,4,8} + permlane16 XOR 16 reduction topology.
inline std::array<float, 32> simulate_wave32_dpp_layernorm_gelu(
    const std::array<float, 32>& x,
    const std::array<float, 32>& w,
    const std::array<float, 32>& b,
    float eps) {
    const std::array<float, 32> sum_x = detail::host_wave32_dpp_reduce_sum(x);

    std::array<float, 32> dx{};
    std::array<float, 32> dx2{};
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const float mu = sum_x[lane] * (1.0f / 32.0f);
        const float d = x[lane] - mu;
        dx[lane] = d;
        dx2[lane] = d * d;
    }

    const std::array<float, 32> sum_sq = detail::host_wave32_dpp_reduce_sum(dx2);

    std::array<float, 32> out{};
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const float var = sum_sq[lane] * (1.0f / 32.0f);
        const float inv_std = 1.0f / std::sqrt(var + eps);
        const float norm = dx[lane] * inv_std * w[lane] + b[lane];
        out[lane] = detail::fast_tanh_gelu(norm);
    }
    return out;
}

#undef GLIMMER_P16_HD

} // namespace strata::glimmer::rdna3_p16

#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::glimmer::rdna3_p15 {

inline constexpr std::size_t kWave32Lanes = 32u;

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
#define GLIMMER_RDNA3_P15_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_RDNA3_P15_HD inline
#endif

// IEEE 754 binary16 <-> binary32 helpers (zero external dependencies, RNE rounding).
GLIMMER_RDNA3_P15_HD uint16_t unpack_f16x2_lo(uint32_t packed) noexcept {
    return static_cast<uint16_t>(packed & 0xFFFFu);
}

GLIMMER_RDNA3_P15_HD uint16_t unpack_f16x2_hi(uint32_t packed) noexcept {
    return static_cast<uint16_t>((packed >> 16) & 0xFFFFu);
}

GLIMMER_RDNA3_P15_HD uint32_t pack_f16x2(uint16_t lo, uint16_t hi) noexcept {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

GLIMMER_RDNA3_P15_HD float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Normalize subnormal binary16 value into binary32.
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            const uint32_t exp32 = static_cast<uint32_t>(e + 127) << 23;
            bits = sign | exp32 | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        // Infinity or NaN (preserve quiet NaN payload bit).
        bits = sign | 0x7F800000u | (mant != 0u ? (0x00400000u | (mant << 13)) : 0u);
    } else {
        const uint32_t exp32 = (exp + 112u) << 23;
        bits = sign | exp32 | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

GLIMMER_RDNA3_P15_HD uint16_t f32_to_f16(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        // NaN or Infinity.
        if (mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (exp <= 0) {
        if (exp < -10) {
            // Underflow to signed zero.
            return sign;
        }
        // Subnormal binary16 with round-to-nearest-even.
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky_mask = round_bit - 1u;
        uint32_t h_mant = mant >> shift;
        const bool round_up = ((mant & round_bit) != 0u) &&
                              (((mant & sticky_mask) != 0u) || ((h_mant & 1u) != 0u));
        if (round_up) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(h_mant));
    }

    if (exp >= 31) {
        // Overflow to signed infinity.
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Normal binary16 with round-to-nearest-even.
    uint32_t h_exp = static_cast<uint32_t>(exp);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(h_exp << 10) |
                                 static_cast<uint16_t>(h_mant));
}

// 1. Packed 2x FP16 FMA: dst[lo] = a[lo]*b[lo] + c[lo], dst[hi] = a[hi]*b[hi] + c[hi].
GLIMMER_RDNA3_P15_HD uint32_t rdna3_pk_fma_f16(uint32_t a, uint32_t b, uint32_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t dst = 0u;
    asm volatile("v_pk_fma_f16 %0, %1, %2, %3\n\t"
                 : "=v"(dst)
                 : "v"(a), "v"(b), "v"(c));
    return dst;
#else
    const float a_lo = f16_to_f32(unpack_f16x2_lo(a));
    const float a_hi = f16_to_f32(unpack_f16x2_hi(a));
    const float b_lo = f16_to_f32(unpack_f16x2_lo(b));
    const float b_hi = f16_to_f32(unpack_f16x2_hi(b));
    const float c_lo = f16_to_f32(unpack_f16x2_lo(c));
    const float c_hi = f16_to_f32(unpack_f16x2_hi(c));

    const uint16_t r_lo = f32_to_f16(std::fmaf(a_lo, b_lo, c_lo));
    const uint16_t r_hi = f32_to_f16(std::fmaf(a_hi, b_hi, c_hi));
    return pack_f16x2(r_lo, r_hi);
#endif
}

// 2. Q5_K bitfield extract: 4-bit low nibble + 1-bit high bit -> unsigned [0..31].
GLIMMER_RDNA3_P15_HD uint32_t rdna3_bfe_q5k_unpack_lane(uint32_t q_lo_byte_word,
                                                        uint32_t qh_word,
                                                        uint32_t bit_off_lo,
                                                        uint32_t bit_off_hi) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t lo4 = 0u;
    uint32_t hi1 = 0u;
    asm volatile("v_bfe_u32 %0, %2, %3, 4\n\t"
                 "v_bfe_u32 %1, %4, %5, 1\n\t"
                 : "=&v"(lo4), "=&v"(hi1)
                 : "v"(q_lo_byte_word), "v"(bit_off_lo),
                   "v"(qh_word), "v"(bit_off_hi));
    return lo4 | (hi1 << 4);
#else
    const uint32_t lo4 = (q_lo_byte_word >> (bit_off_lo & 31u)) & 0x0Fu;
    const uint32_t hi1 = (qh_word >> (bit_off_hi & 31u)) & 0x01u;
    return lo4 | (hi1 << 4);
#endif
}

// 3. Q6_K bitfield extract: 4-bit low nibble + 2-bit high -> signed [-32..31].
GLIMMER_RDNA3_P15_HD int32_t rdna3_bfe_q6k_unpack_lane(uint32_t ql_word,
                                                       uint32_t qh_word,
                                                       uint32_t ql_bit_off,
                                                       uint32_t qh_bit_off) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t lo4 = 0u;
    uint32_t hi2 = 0u;
    asm volatile("v_bfe_u32 %0, %2, %3, 4\n\t"
                 "v_bfe_u32 %1, %4, %5, 2\n\t"
                 : "=&v"(lo4), "=&v"(hi2)
                 : "v"(ql_word), "v"(ql_bit_off),
                   "v"(qh_word), "v"(qh_bit_off));
    return static_cast<int32_t>(lo4 | (hi2 << 4)) - 32;
#else
    const uint32_t lo4 = (ql_word >> (ql_bit_off & 31u)) & 0x0Fu;
    const uint32_t hi2 = (qh_word >> (qh_bit_off & 31u)) & 0x03u;
    return static_cast<int32_t>(lo4 | (hi2 << 4)) - 32;
#endif
}

// 4. Wave32 5-stage DPP softmax normalization (0 B LDS).
// Stages 1-4: row_shr:{1,2,4,8} within each 16-lane half-row.
// Stage 5: permlanex16 (XOR 16 across lanes 0..15 <-> 16..31) + readlane broadcast.
GLIMMER_RDNA3_P15_HD float rdna3_wave32_dpp_softmax_norm(float logit,
                                                         float& out_max,
                                                         float& out_inv_sum) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float m = logit;
    float tmp = 0.0f;
    uint32_t bcast = 0u;
    // 5-stage Wave32 DPP max reduction (0 B LDS).
    asm volatile(
        "v_max_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_permlanex16_b32 %1, %0, -1, -1\n\t"
        "v_max_f32 %0, %0, %1\n\t"
        "v_readlane_b32 %2, %0, 31\n\t"
        "v_mov_b32 %0, %2\n\t"
        : "+v"(m), "=&v"(tmp), "=&s"(bcast));
    out_max = m;

    constexpr float kLog2E = 1.44269504088896340736f;
    float e = 0.0f;
    const float scaled = (logit - out_max) * kLog2E;
    asm volatile("v_exp_f32 %0, %1" : "=v"(e) : "v"(scaled));
    if (!__builtin_isfinite(e)) e = 0.0f;

    float s = e;
    // 5-stage Wave32 DPP sum reduction (0 B LDS).
    asm volatile(
        "v_add_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_permlanex16_b32 %1, %0, -1, -1\n\t"
        "v_add_f32 %0, %0, %1\n\t"
        "v_readlane_b32 %2, %0, 31\n\t"
        "v_mov_b32 %0, %2\n\t"
        : "+v"(s), "=&v"(tmp), "=&s"(bcast));

    out_inv_sum = (s > 0.0f && __builtin_isfinite(s)) ? (1.0f / s) : 0.0f;
    return e * out_inv_sum;
#else
    // Single-lane scalar host fallback (no peer lanes in scalar execution).
    out_max = logit;
    out_inv_sum = 1.0f;
    return 1.0f;
#endif
}

// 5a. Host-callable 32-lane Wave32 simulator for packed 2x FP16 FMA.
inline std::array<uint32_t, kWave32Lanes> simulate_wave32_pk_fma_f16(
    const std::array<uint32_t, kWave32Lanes>& a,
    const std::array<uint32_t, kWave32Lanes>& b,
    const std::array<uint32_t, kWave32Lanes>& c) noexcept {
    std::array<uint32_t, kWave32Lanes> out{};
    for (std::size_t lane = 0u; lane < kWave32Lanes; ++lane) {
        out[lane] = rdna3_pk_fma_f16(a[lane], b[lane], c[lane]);
    }
    return out;
}

// 5b. Host-callable 32-lane Wave32 simulator for 5-stage DPP softmax normalization.
inline std::array<float, kWave32Lanes> simulate_wave32_dpp_softmax(
    const std::array<float, kWave32Lanes>& logits,
    float& out_max,
    float& out_inv_sum) noexcept {
    // 5-stage Wave32 DPP max reduction: row_shr:{1,2,4,8} + permlanex16 (XOR 16) + broadcast lane 31.
    std::array<float, kWave32Lanes> max_buf = logits;
    for (std::size_t shift : {1u, 2u, 4u, 8u}) {
        const std::array<float, kWave32Lanes> prev = max_buf;
        for (std::size_t lane = 0u; lane < kWave32Lanes; ++lane) {
            const std::size_t row_lane = lane & 15u;
            if (row_lane >= shift) {
                const float peer = prev[lane - shift];
                if (peer > max_buf[lane]) {
                    max_buf[lane] = peer;
                }
            }
        }
    }
    {
        const std::array<float, kWave32Lanes> prev = max_buf;
        for (std::size_t lane = 0u; lane < kWave32Lanes; ++lane) {
            const float peer = prev[lane ^ 16u];
            if (peer > max_buf[lane]) {
                max_buf[lane] = peer;
            }
        }
    }
    out_max = max_buf[31u];

    std::array<float, kWave32Lanes> exps{};
    for (std::size_t lane = 0u; lane < kWave32Lanes; ++lane) {
        const float raw = logits[lane];
        const float d = raw - out_max;
        const float e = (std::isfinite(raw) && std::isfinite(out_max) && std::isfinite(d))
                            ? std::exp(d)
                            : 0.0f;
        exps[lane] = std::isfinite(e) ? e : 0.0f;
    }

    // 5-stage Wave32 DPP sum reduction: row_shr:{1,2,4,8} + permlanex16 (XOR 16) + broadcast lane 31.
    std::array<float, kWave32Lanes> sum_buf = exps;
    for (std::size_t shift : {1u, 2u, 4u, 8u}) {
        const std::array<float, kWave32Lanes> prev = sum_buf;
        for (std::size_t lane = 0u; lane < kWave32Lanes; ++lane) {
            const std::size_t row_lane = lane & 15u;
            if (row_lane >= shift) {
                sum_buf[lane] += prev[lane - shift];
            }
        }
    }
    {
        const std::array<float, kWave32Lanes> prev = sum_buf;
        for (std::size_t lane = 0u; lane < kWave32Lanes; ++lane) {
            sum_buf[lane] += prev[lane ^ 16u];
        }
    }
    const float wave_sum = sum_buf[31u];
    out_inv_sum = (wave_sum > 0.0f && std::isfinite(wave_sum)) ? (1.0f / wave_sum) : 0.0f;

    std::array<float, kWave32Lanes> probs{};
    for (std::size_t lane = 0u; lane < kWave32Lanes; ++lane) {
        probs[lane] = exps[lane] * out_inv_sum;
    }
    return probs;
}

#undef GLIMMER_RDNA3_P15_HD

} // namespace strata::glimmer::rdna3_p15

#ifndef GLIMMER_RDNA3_P17_GQA16_QKNORM_ASM_GFX1101_HPP
#define GLIMMER_RDNA3_P17_GQA16_QKNORM_ASM_GFX1101_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::rdna3_p17 {

#if defined(__HIPCC__)
#define GLIMMER_P17_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_P17_HD inline
#endif

// Muse Glimmer 1.5 / IQ4_NL non-linear quantization codebook (16 entries).
inline constexpr std::array<int8_t, 16> kvalues_iq4nl = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Packed little-endian byte words for branchless RDNA3 v_perm_b32 LUT lookup.
inline constexpr uint32_t kIQ4NL_W0 = 0xBFAD9881U; // [-127, -104, -83, -65]
inline constexpr uint32_t kIQ4NL_W1 = 0xF6EADDCFU; // [ -49,  -35, -22, -10]
inline constexpr uint32_t kIQ4NL_W2 = 0x26190D01U; // [   1,   13,  25,  38]
inline constexpr uint32_t kIQ4NL_W3 = 0x71594535U; // [  53,   69,  89, 113]

inline constexpr float kLog2E = 1.44269504088896340736f;
inline constexpr float kSigmoidClamp = 20.0f;
inline constexpr uint32_t kWave32Lanes = 32U;
inline constexpr uint32_t kSwa4096Mask = 4095U;

// -----------------------------------------------------------------------------
// 1. Zero-LDS 5-stage Wave32 DPP reduction (row_shr:{8,4,2,1} + permlanex16
//    + readlane 15 broadcast).
// -----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_P17_HD float rdna3_wave32_dpp_sum_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float sum = val;
    float peer = 0.0f;
    uint32_t bcast = 0U;
    asm volatile(
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_permlanex16_b32 %1, %0, -1, -1\n\t"
        "v_add_f32 %0, %0, %1\n\t"
        "v_readlane_b32 %2, %0, 15\n\t"
        "v_mov_b32 %0, %2\n\t"
        : "+v"(sum), "=&v"(peer), "=&s"(bcast)
    );
    return sum;
#else
    return val;
#endif
}

// Host helper simulating the exact 5-stage Wave32 DPP reduction topology.
[[nodiscard]] inline std::array<float, 32>
simulate_wave32_dpp_sum_f32(const std::array<float, 32>& vals) noexcept {
    std::array<float, 32> cur = vals;
    std::array<float, 32> nxt{};

    // Stages 1..4: row_shr:{8,4,2,1} within each 16-lane row (bound_ctrl:1 => 0).
    for (uint32_t shift : {8U, 4U, 2U, 1U}) {
        for (uint32_t lane = 0U; lane < kWave32Lanes; ++lane) {
            const uint32_t row_base = lane & ~15U;
            const uint32_t row_lane = lane & 15U;
            const float partner = (row_lane >= shift)
                                      ? cur[row_base + (row_lane - shift)]
                                      : 0.0f;
            nxt[lane] = cur[lane] + partner;
        }
        cur = nxt;
    }

    // Stage 5: v_permlanex16_b32 swaps row 0 and row 1; add, then broadcast lane 15.
    std::array<float, 32> peer{};
    for (uint32_t lane = 0U; lane < kWave32Lanes; ++lane) {
        peer[lane] = cur[lane ^ 16U];
    }
    const float wave_sum = cur[15] + peer[15];
    std::array<float, 32> out{};
    out.fill(wave_sum);
    return out;
}

// -----------------------------------------------------------------------------
// 2. RDNA3 v_exp_f32 + v_rcp_f32 fused attn / (1.0f + expf(-gate)).
//    Clamps -gate to [-20, 20] to prevent overflow.
// -----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_P17_HD float rdna3_fast_sigmoid_mul_f32(float attn, float gate) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float neg_gate = -gate;
    float tmp = 0.0f;
    float out = 0.0f;
    const float neg_lim = -kSigmoidClamp;
    const float pos_lim = kSigmoidClamp;
    const float log2e = kLog2E;
    asm volatile(
        "v_max_f32 %0, %2, %4\n\t"
        "v_min_f32 %0, %0, %5\n\t"
        "v_mul_f32 %0, %0, %6\n\t"
        "v_exp_f32 %0, %0\n\t"
        "v_add_f32 %0, %0, 1.0\n\t"
        "v_rcp_f32 %0, %0\n\t"
        "v_mul_f32 %1, %3, %0\n\t"
        : "=&v"(tmp), "=&v"(out)
        : "v"(neg_gate), "v"(attn), "v"(neg_lim), "v"(pos_lim), "v"(log2e)
    );
    return out;
#else
    const float clamped = std::clamp(-gate, -kSigmoidClamp, kSigmoidClamp);
    const float denom = 1.0f + std::exp(clamped);
    return attn * (1.0f / denom);
#endif
}

// -----------------------------------------------------------------------------
// 3. Branchless SWA ring buffer slot indexing: pos & window_mask.
// -----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_P17_HD uint32_t rdna3_swa_ring_slot(uint32_t pos,
                                                  uint32_t window_mask) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t slot = 0U;
    asm volatile(
        "v_and_b32 %0, %1, %2\n\t"
        : "=v"(slot)
        : "v"(pos), "v"(window_mask)
    );
    return slot;
#else
    return pos & window_mask;
#endif
}

// -----------------------------------------------------------------------------
// 4. Branchless IQ4_NL nibble extract + v_perm_b32 / v_cndmask_b32 / v_bfe_i32
//    lookup into kvalues_iq4nl.
// -----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_P17_HD int32_t rdna3_bfe_iq4nl_lookup(uint32_t qs_word,
                                                    uint32_t nib_bit_off) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t idx = 0U;
    uint32_t sel = 0U;
    uint32_t lo = 0U;
    uint32_t hi = 0U;
    uint32_t mask = 0U;
    uint32_t byte_val = 0U;
    int32_t result = 0;
    asm volatile(
        "v_bfe_u32 %0, %7, %8, 4\n\t"
        "v_and_b32 %1, %0, 7\n\t"
        "v_perm_b32 %2, %10, %9, %1\n\t"
        "v_perm_b32 %3, %12, %11, %1\n\t"
        "v_cmp_ge_u32_e64 %4, %0, 8\n\t"
        "v_cndmask_b32_e64 %5, %2, %3, %4\n\t"
        "v_bfe_i32 %6, %5, 0, 8\n\t"
        : "=&v"(idx), "=&v"(sel), "=&v"(lo), "=&v"(hi),
          "=&s"(mask), "=&v"(byte_val), "=v"(result)
        : "v"(qs_word), "v"(nib_bit_off),
          "v"(kIQ4NL_W0), "v"(kIQ4NL_W1), "v"(kIQ4NL_W2), "v"(kIQ4NL_W3)
    );
    return result;
#else
    const uint32_t idx = (qs_word >> (nib_bit_off & 31U)) & 0xFU;
    return static_cast<int32_t>(kvalues_iq4nl[idx]);
#endif
}

// -----------------------------------------------------------------------------
// 5. Per-lane zero-LDS Wave32 QK-Norm for head_dim=128 (4 elements per lane).
// -----------------------------------------------------------------------------
GLIMMER_P17_HD void rdna3_wave32_dpp_qknorm_d128_lane(float& v0, float& v1,
                                              float& v2, float& v3,
                                              float w0, float w1,
                                              float w2, float w3,
                                              float eps) noexcept {
    const float local_ss = (v0 * v0) + (v1 * v1) + (v2 * v2) + (v3 * v3);
    const float total_ss = rdna3_wave32_dpp_sum_f32(local_ss);
    const float mean_sq_eps = total_ss * (1.0f / 128.0f) + eps;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float inv_rms = 0.0f;
    asm volatile(
        "v_rsq_f32 %0, %1\n\t"
        : "=v"(inv_rms)
        : "v"(mean_sq_eps)
    );
#else
    const float inv_rms = 1.0f / std::sqrt(mean_sq_eps);
#endif
    v0 = v0 * inv_rms * w0;
    v1 = v1 * inv_rms * w1;
    v2 = v2 * inv_rms * w2;
    v3 = v3 * inv_rms * w3;
}

// -----------------------------------------------------------------------------
// 6. Host 32-lane Wave32 simulators.
// -----------------------------------------------------------------------------
inline void simulate_wave32_dpp_qknorm_d128(std::array<float, 128>& qk,
                                            const std::array<float, 128>& weight,
                                            float eps) noexcept {
    std::array<float, 32> lane_ss{};
    for (uint32_t lane = 0U; lane < kWave32Lanes; ++lane) {
        const std::size_t base = static_cast<std::size_t>(lane) * 4U;
        const float v0 = qk[base + 0U];
        const float v1 = qk[base + 1U];
        const float v2 = qk[base + 2U];
        const float v3 = qk[base + 3U];
        lane_ss[lane] = (v0 * v0) + (v1 * v1) + (v2 * v2) + (v3 * v3);
    }

    const std::array<float, 32> reduced = simulate_wave32_dpp_sum_f32(lane_ss);

    for (uint32_t lane = 0U; lane < kWave32Lanes; ++lane) {
        const std::size_t base = static_cast<std::size_t>(lane) * 4U;
        const float inv_rms = 1.0f / std::sqrt(reduced[lane] * (1.0f / 128.0f) + eps);
        qk[base + 0U] = qk[base + 0U] * inv_rms * weight[base + 0U];
        qk[base + 1U] = qk[base + 1U] * inv_rms * weight[base + 1U];
        qk[base + 2U] = qk[base + 2U] * inv_rms * weight[base + 2U];
        qk[base + 3U] = qk[base + 3U] * inv_rms * weight[base + 3U];
    }
}

[[nodiscard]] inline std::array<float, 32>
simulate_wave32_gated_attn_sigmoid_mul(const std::array<float, 32>& attn,
                                       const std::array<float, 32>& gate) noexcept {
    std::array<float, 32> out{};
    for (uint32_t lane = 0U; lane < kWave32Lanes; ++lane) {
        out[lane] = rdna3_fast_sigmoid_mul_f32(attn[lane], gate[lane]);
    }
    return out;
}

#undef GLIMMER_P17_HD

} // namespace strata::glimmer::rdna3_p17

#endif // GLIMMER_RDNA3_P17_GQA16_QKNORM_ASM_GFX1101_HPP

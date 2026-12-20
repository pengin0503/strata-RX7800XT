#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && !defined(_WIN32)
extern "C" {
void glimmer_asm_turboquant_2bit_pack_d128_avx512(
    const float* src_f32, uint8_t* dst_32b, float* out_scale);

float glimmer_asm_turboquant_2bit_dot_d128_avx512(
    const float* q_f32, const uint8_t* k_packed_32b, float k_scale);

float glimmer_asm_kv_dequant_q8_dot_d128_avx512(
    const float* q_f32, const int8_t* k_q8, float k_scale);
}
#endif

namespace strata::glimmer::x86_asm512_p14 {

constexpr int kHeadDim = 128;
constexpr int kPacked2BitBytes = 32;

inline void turboquant_2bit_pack_d128_scalar(
    const float* src_f32, uint8_t* dst_32b, float* out_scale) noexcept {
    float absmax = 0.0f;
    for (int i = 0; i < kHeadDim; ++i) {
        const float a = std::fabs(src_f32[i]);
        if (a > absmax) {
            absmax = a;
        }
    }

    if (absmax <= 0.0f) {
        std::memset(dst_32b, 0, kPacked2BitBytes);
        *out_scale = 0.0f;
        return;
    }

    const float scale = absmax / 3.0f;
    *out_scale = scale;

    for (int k = 0; k < kPacked2BitBytes; ++k) {
        uint8_t byte = 0;
        for (int j = 0; j < 4; ++j) {
            const float v = src_f32[4 * k + j] / scale;
            uint8_t code = 3;
            if (v < -2.0f) {
                code = 0;
            } else if (v < 0.0f) {
                code = 1;
            } else if (v < 2.0f) {
                code = 2;
            }
            byte = static_cast<uint8_t>(byte | static_cast<uint8_t>(code << (2 * j)));
        }
        dst_32b[k] = byte;
    }
}

inline float turboquant_2bit_dot_d128_scalar(
    const float* q_f32, const uint8_t* k_packed_32b, float k_scale) noexcept {
    static constexpr float kCentroid[4] = {-3.0f, -1.0f, 1.0f, 3.0f};
    float acc = 0.0f;
    for (int k = 0; k < kPacked2BitBytes; ++k) {
        const uint8_t b = k_packed_32b[k];
        for (int j = 0; j < 4; ++j) {
            const uint8_t code = static_cast<uint8_t>((b >> (2 * j)) & 0x03u);
            acc += q_f32[4 * k + j] * kCentroid[code];
        }
    }
    return acc * k_scale;
}

inline float kv_dequant_q8_dot_d128_scalar(
    const float* q_f32, const int8_t* k_q8, float k_scale) noexcept {
    float acc = 0.0f;
    for (int i = 0; i < kHeadDim; ++i) {
        acc += q_f32[i] * static_cast<float>(k_q8[i]);
    }
    return acc * k_scale;
}

}  // namespace strata::glimmer::x86_asm512_p14

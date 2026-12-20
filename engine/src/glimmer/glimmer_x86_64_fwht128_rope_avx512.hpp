#pragma once

#include <cmath>
#include <cstddef>

#if defined(__x86_64__) && !defined(_WIN32)
extern "C" {
void glimmer_asm_fwht128_inplace_avx512(float* x);
void glimmer_asm_rope_neox_f32_avx512(float* qk,
                                      const float* cos_tbl,
                                      const float* sin_tbl,
                                      std::size_t half_dim);
void glimmer_asm_add_residual_rmsnorm_f32_avx512(float* hidden,
                                                 const float* residual,
                                                 const float* norm_w,
                                                 float* out_norm,
                                                 std::size_t n,
                                                 float eps,
                                                 float weight_offset);
}
#endif

namespace strata::glimmer::x86_asm512_p13 {

inline void fwht128_inplace_scalar(float* x) {
    constexpr std::size_t kN = 128;
    for (std::size_t step = 1; step < kN; step <<= 1) {
        for (std::size_t i = 0; i < kN; i += (step << 1)) {
            for (std::size_t j = 0; j < step; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    constexpr float kScale = 0.08838834764831844f;  // 1.0f / sqrtf(128.0f)
    for (std::size_t i = 0; i < kN; ++i) {
        x[i] *= kScale;
    }
}

inline void rope_neox_f32_scalar(float* qk,
                                 const float* cos_tbl,
                                 const float* sin_tbl,
                                 std::size_t half_dim) {
    for (std::size_t i = 0; i < half_dim; ++i) {
        const float x0 = qk[i];
        const float x1 = qk[half_dim + i];
        const float c = cos_tbl[i];
        const float s = sin_tbl[i];
        qk[i] = x0 * c - x1 * s;
        qk[half_dim + i] = x0 * s + x1 * c;
    }
}

inline void add_residual_rmsnorm_f32_scalar(float* hidden,
                                            const float* residual,
                                            const float* norm_w,
                                            float* out_norm,
                                            std::size_t n,
                                            float eps,
                                            float weight_offset) {
    if (n == 0) {
        return;
    }
    float sum_sq = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float h = hidden[i] + residual[i];
        hidden[i] = h;
        sum_sq += h * h;
    }
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
    for (std::size_t i = 0; i < n; ++i) {
        out_norm[i] = hidden[i] * inv_rms * (norm_w[i] + weight_offset);
    }
}

}  // namespace strata::glimmer::x86_asm512_p13

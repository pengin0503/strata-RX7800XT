#pragma once

#include <cstddef>

extern "C" {
void glimmer_asm_gqa4_scores_d128_avx512(const float* q4, const float* k_cache,
                                         float* scores4, size_t seq_len,
                                         float scale);

void glimmer_asm_gqa4_weighted_v_d128_avx512(const float* probs4,
                                             const float* v_cache,
                                             float* out4, size_t seq_len);
}

namespace strata::glimmer::x86_asm512_p17 {

inline constexpr size_t kHeadDim = 128;
inline constexpr size_t kGqaGroupQ = 4;

inline void gqa4_scores_d128_scalar(const float* q4, const float* k_cache,
                                    float* scores4, size_t seq_len,
                                    float scale) {
    for (size_t t = 0; t < seq_len; ++t) {
        const float* k = k_cache + t * kHeadDim;
        for (size_t h = 0; h < kGqaGroupQ; ++h) {
            const float* q = q4 + h * kHeadDim;
            float acc = 0.0f;
            for (size_t d = 0; d < kHeadDim; ++d) {
                acc += q[d] * k[d];
            }
            scores4[h * seq_len + t] = acc * scale;
        }
    }
}

inline void gqa4_weighted_v_d128_scalar(const float* probs4,
                                        const float* v_cache, float* out4,
                                        size_t seq_len) {
    for (size_t i = 0; i < kGqaGroupQ * kHeadDim; ++i) {
        out4[i] = 0.0f;
    }
    for (size_t t = 0; t < seq_len; ++t) {
        const float* v = v_cache + t * kHeadDim;
        for (size_t h = 0; h < kGqaGroupQ; ++h) {
            const float p = probs4[h * seq_len + t];
            float* o = out4 + h * kHeadDim;
            for (size_t d = 0; d < kHeadDim; ++d) {
                o[d] += p * v[d];
            }
        }
    }
}

}  // namespace strata::glimmer::x86_asm512_p17

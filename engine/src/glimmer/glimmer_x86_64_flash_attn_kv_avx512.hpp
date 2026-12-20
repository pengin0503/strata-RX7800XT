#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

extern "C" {
void glimmer_asm_attn_score_d128_avx512(const float* q, const float* k_cache,
                                        float* scores, size_t seq_len,
                                        float scale);

void glimmer_asm_attn_weighted_v_d128_avx512(const float* probs,
                                             const float* v_cache, float* out,
                                             size_t seq_len);

void glimmer_asm_kv_quant_q8_d128_avx512(const float* src_f32, int8_t* dst_q8,
                                         float* out_scale);
}

namespace strata::glimmer::x86_asm512_p13 {

inline constexpr size_t kHeadDim = 128;

inline void scalar_attn_score_d128(const float* q, const float* k_cache,
                                   float* scores, size_t seq_len, float scale) {
    for (size_t t = 0; t < seq_len; ++t) {
        const float* k = k_cache + t * kHeadDim;
        float acc = 0.0f;
        for (size_t d = 0; d < kHeadDim; ++d) {
            acc += q[d] * k[d];
        }
        scores[t] = acc * scale;
    }
}

inline void scalar_attn_weighted_v_d128(const float* probs,
                                        const float* v_cache, float* out,
                                        size_t seq_len) {
    for (size_t d = 0; d < kHeadDim; ++d) {
        out[d] = 0.0f;
    }
    for (size_t t = 0; t < seq_len; ++t) {
        const float p = probs[t];
        const float* v = v_cache + t * kHeadDim;
        for (size_t d = 0; d < kHeadDim; ++d) {
            out[d] += p * v[d];
        }
    }
}

inline void scalar_kv_quant_q8_d128(const float* src_f32, int8_t* dst_q8,
                                    float* out_scale) {
    float absmax = 0.0f;
    for (size_t d = 0; d < kHeadDim; ++d) {
        absmax = std::max(absmax, std::fabs(src_f32[d]));
    }
    const float scale = absmax / 127.0f;
    *out_scale = scale;
    const float inv_scale = (absmax > 0.0f) ? (127.0f / absmax) : 0.0f;
    for (size_t d = 0; d < kHeadDim; ++d) {
        const float v = std::nearbyint(src_f32[d] * inv_scale);
        const int32_t q = std::clamp(static_cast<int32_t>(v), -128, 127);
        dst_q8[d] = static_cast<int8_t>(q);
    }
}

}  // namespace strata::glimmer::x86_asm512_p13

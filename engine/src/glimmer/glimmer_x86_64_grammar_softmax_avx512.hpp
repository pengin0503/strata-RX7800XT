#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__x86_64__) && !defined(_WIN32)
extern "C" {
void glimmer_asm_apply_grammar_bitmask_avx512(float* logits,
                                              const uint64_t* bitmask,
                                              size_t vocab_size);

int32_t glimmer_asm_argmax_f32_avx512(const float* logits, size_t n);

void glimmer_asm_silu_mul_f32_avx512(const float* gate,
                                     const float* up,
                                     float* out,
                                     size_t n);
}
#endif

namespace strata::glimmer::x86_asm512 {

inline void apply_grammar_bitmask_scalar(float* logits,
                                         const uint64_t* bitmask,
                                         size_t vocab_size) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < vocab_size; ++i) {
        const uint64_t word = bitmask[i >> 6];
        const bool allowed = ((word >> (i & 63)) & 1ULL) != 0ULL;
        if (!allowed) {
            logits[i] = neg_inf;
        }
    }
}

inline int32_t argmax_f32_scalar(const float* logits, size_t n) {
    if (n == 0) {
        return -1;
    }
    float best_val = -std::numeric_limits<float>::infinity();
    int32_t best_idx = 0;
    bool has_finite = false;
    for (size_t i = 0; i < n; ++i) {
        if (std::isfinite(logits[i]) && (!has_finite || logits[i] > best_val)) {
            best_val = logits[i];
            best_idx = static_cast<int32_t>(i);
            has_finite = true;
        }
    }
    return best_idx;
}

inline void silu_mul_f32_scalar(const float* gate,
                                const float* up,
                                float* out,
                                size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float x = gate[i];
        const float sig = 1.0f / (1.0f + std::exp(-x));
        out[i] = (x * sig) * up[i];
    }
}

inline void apply_grammar_bitmask(float* logits,
                                  const uint64_t* bitmask,
                                  size_t vocab_size) {
#if defined(__x86_64__) && !defined(_WIN32)
    glimmer_asm_apply_grammar_bitmask_avx512(logits, bitmask, vocab_size);
#else
    apply_grammar_bitmask_scalar(logits, bitmask, vocab_size);
#endif
}

inline int32_t argmax_f32(const float* logits, size_t n) {
#if defined(__x86_64__) && !defined(_WIN32)
    return glimmer_asm_argmax_f32_avx512(logits, n);
#else
    return argmax_f32_scalar(logits, n);
#endif
}

inline void silu_mul_f32(const float* gate,
                         const float* up,
                         float* out,
                         size_t n) {
#if defined(__x86_64__) && !defined(_WIN32)
    glimmer_asm_silu_mul_f32_avx512(gate, up, out, n);
#else
    silu_mul_f32_scalar(gate, up, out, n);
#endif
}

}  // namespace strata::glimmer::x86_asm512

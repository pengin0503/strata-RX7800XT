#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {
void glimmer_asm_sgemm_6x16_avx512(
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float* C, size_t ldc,
    size_t K);

void glimmer_asm_gemv_f32_4row_avx512(
    const float* W, const float* x,
    float* y, size_t M, size_t K);
}

namespace strata::glimmer::x86_asm512_p14 {

inline void sgemm_6x16_scalar_ref(
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float* C, size_t ldc,
    size_t K) {
    for (size_t i = 0; i < 6; ++i) {
        for (size_t j = 0; j < 16; ++j) {
            float acc = C[i * ldc + j];
            for (size_t k = 0; k < K; ++k) {
                acc += A[i * lda + k] * B[k * ldb + j];
            }
            C[i * ldc + j] = acc;
        }
    }
}

inline void sgemm_scalar_ref(
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float* C, size_t ldc,
    size_t M, size_t N, size_t K) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float acc = C[i * ldc + j];
            for (size_t k = 0; k < K; ++k) {
                acc += A[i * lda + k] * B[k * ldb + j];
            }
            C[i * ldc + j] = acc;
        }
    }
}

inline void gemv_f32_scalar_ref(
    const float* W, const float* x,
    float* y, size_t M, size_t K) {
    for (size_t m = 0; m < M; ++m) {
        float acc = 0.0f;
        const float* row = W + m * K;
        for (size_t k = 0; k < K; ++k) {
            acc += row[k] * x[k];
        }
        y[m] = acc;
    }
}

inline void sgemm_tiled_avx512(
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float* C, size_t ldc,
    size_t M, size_t N, size_t K) {
    if (M == 0 || N == 0 || K == 0) {
        return;
    }

    size_t i = 0;
    for (; i + 6 <= M; i += 6) {
        size_t j = 0;
        for (; j + 16 <= N; j += 16) {
#if defined(GLIMMER_HAVE_X86_64_ASM)
            glimmer_asm_sgemm_6x16_avx512(
                A + i * lda, lda,
                B + j, ldb,
                C + i * ldc + j, ldc,
                K);
#else
            sgemm_6x16_scalar_ref(
                A + i * lda, lda,
                B + j, ldb,
                C + i * ldc + j, ldc,
                K);
#endif
        }
        // Remaining columns for this 6-row band
        for (size_t ii = i; ii < i + 6; ++ii) {
            for (size_t jj = j; jj < N; ++jj) {
                float acc = C[ii * ldc + jj];
                for (size_t k = 0; k < K; ++k) {
                    acc += A[ii * lda + k] * B[k * ldb + jj];
                }
                C[ii * ldc + jj] = acc;
            }
        }
    }

    // Remaining rows (< 6)
    for (; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float acc = C[i * ldc + j];
            for (size_t k = 0; k < K; ++k) {
                acc += A[i * lda + k] * B[k * ldb + j];
            }
            C[i * ldc + j] = acc;
        }
    }
}

} // namespace strata::glimmer::x86_asm512_p14

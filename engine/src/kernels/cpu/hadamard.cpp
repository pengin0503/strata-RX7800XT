// src/kernels/cpu/hadamard.cpp - see include/strata/kernels/cpu/hadamard.hpp.
#include "strata/kernels/cpu/hadamard.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

#if defined(__AVX512F__) || defined(__AVX2__) || \
    ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)))
#include <immintrin.h>
#endif

namespace strata::kernels::cpu {
namespace {

HadamardSpec g_spec;

// Scalar normalized fast Walsh-Hadamard transform (Sylvester order: (-1)^popcount(r & c) / sqrt(block)).
// Unrolled radix-4 first two stages for head_dim = 64, 128, 256 (exact add/sub/mul order).
inline void fwht_butterfly_block_scalar(float* v, int block, float scale, const float* signs) {
    if (block < 4) {
        if (signs) {
            for (int i = 0; i < block; ++i) v[i] *= signs[i];
        }
        for (int len = 1; len < block; len <<= 1) {
            for (int i = 0; i < block; i += len << 1) {
                float* a = v + i;
                float* b = a + len;
                for (int j = 0; j < len; ++j) {
                    const float x0 = a[j], x1 = b[j];
                    a[j] = x0 + x1;
                    b[j] = x0 - x1;
                }
            }
        }
        for (int i = 0; i < block; ++i) v[i] *= scale;
        return;
    }

    // Fused stages len = 1 and len = 2 per 4-float chunk (with optional signs fused into load).
    for (int i = 0; i < block; i += 4) {
        float x0 = v[i + 0];
        float x1 = v[i + 1];
        float x2 = v[i + 2];
        float x3 = v[i + 3];
        if (signs) {
            x0 *= signs[i + 0];
            x1 *= signs[i + 1];
            x2 *= signs[i + 2];
            x3 *= signs[i + 3];
        }
        const float a0 = x0 + x1;
        const float a1 = x0 - x1;
        const float a2 = x2 + x3;
        const float a3 = x2 - x3;
        if (block == 4) {
            v[i + 0] = (a0 + a2) * scale;
            v[i + 1] = (a1 + a3) * scale;
            v[i + 2] = (a0 - a2) * scale;
            v[i + 3] = (a1 - a3) * scale;
        } else {
            v[i + 0] = a0 + a2;
            v[i + 1] = a1 + a3;
            v[i + 2] = a0 - a2;
            v[i + 3] = a1 - a3;
        }
    }
    if (block == 4) return;

    for (int len = 4; len < block; len <<= 1) {
        const bool last = (len << 1) == block;
        for (int i = 0; i < block; i += len << 1) {
            float* a = v + i;
            float* b = a + len;
            if (last) {
                for (int j = 0; j < len; j += 4) {
                    const float a0 = a[j + 0], b0 = b[j + 0];
                    const float a1 = a[j + 1], b1 = b[j + 1];
                    const float a2 = a[j + 2], b2 = b[j + 2];
                    const float a3 = a[j + 3], b3 = b[j + 3];
                    a[j + 0] = (a0 + b0) * scale;
                    b[j + 0] = (a0 - b0) * scale;
                    a[j + 1] = (a1 + b1) * scale;
                    b[j + 1] = (a1 - b1) * scale;
                    a[j + 2] = (a2 + b2) * scale;
                    b[j + 2] = (a2 - b2) * scale;
                    a[j + 3] = (a3 + b3) * scale;
                    b[j + 3] = (a3 - b3) * scale;
                }
            } else {
                for (int j = 0; j < len; j += 4) {
                    const float a0 = a[j + 0], b0 = b[j + 0];
                    const float a1 = a[j + 1], b1 = b[j + 1];
                    const float a2 = a[j + 2], b2 = b[j + 2];
                    const float a3 = a[j + 3], b3 = b[j + 3];
                    a[j + 0] = a0 + b0;
                    b[j + 0] = a0 - b0;
                    a[j + 1] = a1 + b1;
                    b[j + 1] = a1 - b1;
                    a[j + 2] = a2 + b2;
                    b[j + 2] = a2 - b2;
                    a[j + 3] = a3 + b3;
                    b[j + 3] = a3 - b3;
                }
            }
        }
    }
}

#if defined(__AVX512F__) || \
    (!defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)))
// GCC <= 12 <avx512fintrin.h> implements _mm512_undefined_* as `__Y = __Y`, triggering -W(maybe-)uninitialized.
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#if !defined(__AVX512F__)
__attribute__((target("avx512f")))
#endif
static void fwht_butterfly_block_avx512(float* v, int block, float scale, const float* signs) {
    if (block < 16) {
        fwht_butterfly_block_scalar(v, block, scale, signs);
        return;
    }
    const __m512 vscale = _mm512_set1_ps(scale);

#define STRATA_LOAD_FWHT16(dst, off) do { \
        __m512 _x = _mm512_loadu_ps(v + (off)); \
        if (signs) _x = _mm512_mul_ps(_x, _mm512_loadu_ps(signs + (off))); \
        __m512 _sw = _mm512_permute_ps(_x, 0xB1); \
        _x = _mm512_mask_sub_ps(_mm512_add_ps(_x, _sw), 0xAAAAu, _sw, _x); \
        _sw = _mm512_permute_ps(_x, 0x4E); \
        _x = _mm512_mask_sub_ps(_mm512_add_ps(_x, _sw), 0xCCCCu, _sw, _x); \
        _sw = _mm512_shuffle_f32x4(_x, _x, 0xB1); \
        _x = _mm512_mask_sub_ps(_mm512_add_ps(_x, _sw), 0xF0F0u, _sw, _x); \
        _sw = _mm512_shuffle_f32x4(_x, _x, 0x4E); \
        (dst) = _mm512_mask_sub_ps(_mm512_add_ps(_x, _sw), 0xFF00u, _sw, _x); \
    } while (0)

    // Fully in-register fast path for head_dim = 64 (4 ZMM registers, zero intermediate spills).
    if (block == 64) {
        __m512 r0; STRATA_LOAD_FWHT16(r0, 0);
        __m512 r1; STRATA_LOAD_FWHT16(r1, 16);
        __m512 r2; STRATA_LOAD_FWHT16(r2, 32);
        __m512 r3; STRATA_LOAD_FWHT16(r3, 48);
        // Stage len = 16
        const __m512 t0 = _mm512_add_ps(r0, r1);
        const __m512 t1 = _mm512_sub_ps(r0, r1);
        const __m512 t2 = _mm512_add_ps(r2, r3);
        const __m512 t3 = _mm512_sub_ps(r2, r3);
        // Stage len = 32 + scale
        _mm512_storeu_ps(v + 0,  _mm512_mul_ps(_mm512_add_ps(t0, t2), vscale));
        _mm512_storeu_ps(v + 16, _mm512_mul_ps(_mm512_add_ps(t1, t3), vscale));
        _mm512_storeu_ps(v + 32, _mm512_mul_ps(_mm512_sub_ps(t0, t2), vscale));
        _mm512_storeu_ps(v + 48, _mm512_mul_ps(_mm512_sub_ps(t1, t3), vscale));
        return;
    }

    // Fully in-register fast path for head_dim = 128 (8 ZMM registers, zero intermediate spills).
    if (block == 128) {
        __m512 r0; STRATA_LOAD_FWHT16(r0, 0);
        __m512 r1; STRATA_LOAD_FWHT16(r1, 16);
        __m512 r2; STRATA_LOAD_FWHT16(r2, 32);
        __m512 r3; STRATA_LOAD_FWHT16(r3, 48);
        __m512 r4; STRATA_LOAD_FWHT16(r4, 64);
        __m512 r5; STRATA_LOAD_FWHT16(r5, 80);
        __m512 r6; STRATA_LOAD_FWHT16(r6, 96);
        __m512 r7; STRATA_LOAD_FWHT16(r7, 112);
        // Stage len = 16
        __m512 a0 = _mm512_add_ps(r0, r1), a1 = _mm512_sub_ps(r0, r1);
        __m512 a2 = _mm512_add_ps(r2, r3), a3 = _mm512_sub_ps(r2, r3);
        __m512 a4 = _mm512_add_ps(r4, r5), a5 = _mm512_sub_ps(r4, r5);
        __m512 a6 = _mm512_add_ps(r6, r7), a7 = _mm512_sub_ps(r6, r7);
        // Stage len = 32
        __m512 b0 = _mm512_add_ps(a0, a2), b2 = _mm512_sub_ps(a0, a2);
        __m512 b1 = _mm512_add_ps(a1, a3), b3 = _mm512_sub_ps(a1, a3);
        __m512 b4 = _mm512_add_ps(a4, a6), b6 = _mm512_sub_ps(a4, a6);
        __m512 b5 = _mm512_add_ps(a5, a7), b7 = _mm512_sub_ps(a5, a7);
        // Stage len = 64 + scale
        _mm512_storeu_ps(v + 0,   _mm512_mul_ps(_mm512_add_ps(b0, b4), vscale));
        _mm512_storeu_ps(v + 16,  _mm512_mul_ps(_mm512_add_ps(b1, b5), vscale));
        _mm512_storeu_ps(v + 32,  _mm512_mul_ps(_mm512_add_ps(b2, b6), vscale));
        _mm512_storeu_ps(v + 48,  _mm512_mul_ps(_mm512_add_ps(b3, b7), vscale));
        _mm512_storeu_ps(v + 64,  _mm512_mul_ps(_mm512_sub_ps(b0, b4), vscale));
        _mm512_storeu_ps(v + 80,  _mm512_mul_ps(_mm512_sub_ps(b1, b5), vscale));
        _mm512_storeu_ps(v + 96,  _mm512_mul_ps(_mm512_sub_ps(b2, b6), vscale));
        _mm512_storeu_ps(v + 112, _mm512_mul_ps(_mm512_sub_ps(b3, b7), vscale));
        return;
    }

    // Specialized in-register 128-wide halves + fused stage 128 for head_dim = 256.
    if (block == 256) {
        for (int half = 0; half < 256; half += 128) {
            __m512 r0; STRATA_LOAD_FWHT16(r0, half + 0);
            __m512 r1; STRATA_LOAD_FWHT16(r1, half + 16);
            __m512 r2; STRATA_LOAD_FWHT16(r2, half + 32);
            __m512 r3; STRATA_LOAD_FWHT16(r3, half + 48);
            __m512 r4; STRATA_LOAD_FWHT16(r4, half + 64);
            __m512 r5; STRATA_LOAD_FWHT16(r5, half + 80);
            __m512 r6; STRATA_LOAD_FWHT16(r6, half + 96);
            __m512 r7; STRATA_LOAD_FWHT16(r7, half + 112);
            __m512 a0 = _mm512_add_ps(r0, r1), a1 = _mm512_sub_ps(r0, r1);
            __m512 a2 = _mm512_add_ps(r2, r3), a3 = _mm512_sub_ps(r2, r3);
            __m512 a4 = _mm512_add_ps(r4, r5), a5 = _mm512_sub_ps(r4, r5);
            __m512 a6 = _mm512_add_ps(r6, r7), a7 = _mm512_sub_ps(r6, r7);
            __m512 b0 = _mm512_add_ps(a0, a2), b2 = _mm512_sub_ps(a0, a2);
            __m512 b1 = _mm512_add_ps(a1, a3), b3 = _mm512_sub_ps(a1, a3);
            __m512 b4 = _mm512_add_ps(a4, a6), b6 = _mm512_sub_ps(a4, a6);
            __m512 b5 = _mm512_add_ps(a5, a7), b7 = _mm512_sub_ps(a5, a7);
            _mm512_storeu_ps(v + half + 0,   _mm512_add_ps(b0, b4));
            _mm512_storeu_ps(v + half + 16,  _mm512_add_ps(b1, b5));
            _mm512_storeu_ps(v + half + 32,  _mm512_add_ps(b2, b6));
            _mm512_storeu_ps(v + half + 48,  _mm512_add_ps(b3, b7));
            _mm512_storeu_ps(v + half + 64,  _mm512_sub_ps(b0, b4));
            _mm512_storeu_ps(v + half + 80,  _mm512_sub_ps(b1, b5));
            _mm512_storeu_ps(v + half + 96,  _mm512_sub_ps(b2, b6));
            _mm512_storeu_ps(v + half + 112, _mm512_sub_ps(b3, b7));
        }
        for (int j = 0; j < 128; j += 16) {
            const __m512 x0 = _mm512_loadu_ps(v + j);
            const __m512 x1 = _mm512_loadu_ps(v + 128 + j);
            _mm512_storeu_ps(v + j,       _mm512_mul_ps(_mm512_add_ps(x0, x1), vscale));
            _mm512_storeu_ps(v + 128 + j, _mm512_mul_ps(_mm512_sub_ps(x0, x1), vscale));
        }
        return;
    }

    // Stages len = 1, 2, 4, 8 in-register per 16-float chunk (fuses optional signs multiply into first load).
    for (int i = 0; i < block; i += 16) {
        __m512 x; STRATA_LOAD_FWHT16(x, i);
        if (block == 16) x = _mm512_mul_ps(x, vscale);
        _mm512_storeu_ps(v + i, x);
    }
#undef STRATA_LOAD_FWHT16
    for (int len = 16; len < block; len <<= 1) {
        const bool last = (len << 1) == block;
        for (int i = 0; i < block; i += len << 1) {
            float* a = v + i;
            float* b = a + len;
            for (int j = 0; j < len; j += 16) {
                const __m512 x0 = _mm512_loadu_ps(a + j);
                const __m512 x1 = _mm512_loadu_ps(b + j);
                __m512 s = _mm512_add_ps(x0, x1);
                __m512 d = _mm512_sub_ps(x0, x1);
                if (last) {
                    s = _mm512_mul_ps(s, vscale);
                    d = _mm512_mul_ps(d, vscale);
                }
                _mm512_storeu_ps(a + j, s);
                _mm512_storeu_ps(b + j, d);
            }
        }
    }
}
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic pop
#endif
#endif

#if (defined(__AVX2__) && !defined(__AVX512F__)) || \
    (!defined(__AVX512F__) && !defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__)) && \
     (defined(__x86_64__) || defined(_M_X64)))
#if !defined(__AVX2__)
__attribute__((target("avx2")))
#endif
static void fwht_butterfly_block_avx2(float* v, int block, float scale, const float* signs) {
    if (block < 8) {
        fwht_butterfly_block_scalar(v, block, scale, signs);
        return;
    }
    const __m256 vscale = _mm256_set1_ps(scale);

#define STRATA_LOAD_FWHT8(dst, off) do { \
        __m256 _x = _mm256_loadu_ps(v + (off)); \
        if (signs) _x = _mm256_mul_ps(_x, _mm256_loadu_ps(signs + (off))); \
        __m256 _sw = _mm256_permute_ps(_x, 0xB1); \
        _x = _mm256_blend_ps(_mm256_add_ps(_x, _sw), _mm256_sub_ps(_sw, _x), 0xAA); \
        _sw = _mm256_permute_ps(_x, 0x4E); \
        _x = _mm256_blend_ps(_mm256_add_ps(_x, _sw), _mm256_sub_ps(_sw, _x), 0xCC); \
        _sw = _mm256_permute2f128_ps(_x, _x, 0x01); \
        (dst) = _mm256_blend_ps(_mm256_add_ps(_x, _sw), _mm256_sub_ps(_sw, _x), 0xF0); \
    } while (0)

    // Fully in-register fast path for head_dim = 64 (8 YMM registers, zero intermediate spills).
    if (block == 64) {
        __m256 r0; STRATA_LOAD_FWHT8(r0, 0);
        __m256 r1; STRATA_LOAD_FWHT8(r1, 8);
        __m256 r2; STRATA_LOAD_FWHT8(r2, 16);
        __m256 r3; STRATA_LOAD_FWHT8(r3, 24);
        __m256 r4; STRATA_LOAD_FWHT8(r4, 32);
        __m256 r5; STRATA_LOAD_FWHT8(r5, 40);
        __m256 r6; STRATA_LOAD_FWHT8(r6, 48);
        __m256 r7; STRATA_LOAD_FWHT8(r7, 56);
        // Stage len = 8
        __m256 a0 = _mm256_add_ps(r0, r1), a1 = _mm256_sub_ps(r0, r1);
        __m256 a2 = _mm256_add_ps(r2, r3), a3 = _mm256_sub_ps(r2, r3);
        __m256 a4 = _mm256_add_ps(r4, r5), a5 = _mm256_sub_ps(r4, r5);
        __m256 a6 = _mm256_add_ps(r6, r7), a7 = _mm256_sub_ps(r6, r7);
        // Stage len = 16
        __m256 b0 = _mm256_add_ps(a0, a2), b2 = _mm256_sub_ps(a0, a2);
        __m256 b1 = _mm256_add_ps(a1, a3), b3 = _mm256_sub_ps(a1, a3);
        __m256 b4 = _mm256_add_ps(a4, a6), b6 = _mm256_sub_ps(a4, a6);
        __m256 b5 = _mm256_add_ps(a5, a7), b7 = _mm256_sub_ps(a5, a7);
        // Stage len = 32 + scale
        _mm256_storeu_ps(v + 0,  _mm256_mul_ps(_mm256_add_ps(b0, b4), vscale));
        _mm256_storeu_ps(v + 8,  _mm256_mul_ps(_mm256_add_ps(b1, b5), vscale));
        _mm256_storeu_ps(v + 16, _mm256_mul_ps(_mm256_add_ps(b2, b6), vscale));
        _mm256_storeu_ps(v + 24, _mm256_mul_ps(_mm256_add_ps(b3, b7), vscale));
        _mm256_storeu_ps(v + 32, _mm256_mul_ps(_mm256_sub_ps(b0, b4), vscale));
        _mm256_storeu_ps(v + 40, _mm256_mul_ps(_mm256_sub_ps(b1, b5), vscale));
        _mm256_storeu_ps(v + 48, _mm256_mul_ps(_mm256_sub_ps(b2, b6), vscale));
        _mm256_storeu_ps(v + 56, _mm256_mul_ps(_mm256_sub_ps(b3, b7), vscale));
        return;
    }

    // Specialized 64-wide in-register sub-blocks for head_dim = 128 and 256.
    if (block == 128 || block == 256) {
        for (int base = 0; base < block; base += 64) {
            __m256 r0; STRATA_LOAD_FWHT8(r0, base + 0);
            __m256 r1; STRATA_LOAD_FWHT8(r1, base + 8);
            __m256 r2; STRATA_LOAD_FWHT8(r2, base + 16);
            __m256 r3; STRATA_LOAD_FWHT8(r3, base + 24);
            __m256 r4; STRATA_LOAD_FWHT8(r4, base + 32);
            __m256 r5; STRATA_LOAD_FWHT8(r5, base + 40);
            __m256 r6; STRATA_LOAD_FWHT8(r6, base + 48);
            __m256 r7; STRATA_LOAD_FWHT8(r7, base + 56);
            __m256 a0 = _mm256_add_ps(r0, r1), a1 = _mm256_sub_ps(r0, r1);
            __m256 a2 = _mm256_add_ps(r2, r3), a3 = _mm256_sub_ps(r2, r3);
            __m256 a4 = _mm256_add_ps(r4, r5), a5 = _mm256_sub_ps(r4, r5);
            __m256 a6 = _mm256_add_ps(r6, r7), a7 = _mm256_sub_ps(r6, r7);
            __m256 b0 = _mm256_add_ps(a0, a2), b2 = _mm256_sub_ps(a0, a2);
            __m256 b1 = _mm256_add_ps(a1, a3), b3 = _mm256_sub_ps(a1, a3);
            __m256 b4 = _mm256_add_ps(a4, a6), b6 = _mm256_sub_ps(a4, a6);
            __m256 b5 = _mm256_add_ps(a5, a7), b7 = _mm256_sub_ps(a5, a7);
            _mm256_storeu_ps(v + base + 0,  _mm256_add_ps(b0, b4));
            _mm256_storeu_ps(v + base + 8,  _mm256_add_ps(b1, b5));
            _mm256_storeu_ps(v + base + 16, _mm256_add_ps(b2, b6));
            _mm256_storeu_ps(v + base + 24, _mm256_add_ps(b3, b7));
            _mm256_storeu_ps(v + base + 32, _mm256_sub_ps(b0, b4));
            _mm256_storeu_ps(v + base + 40, _mm256_sub_ps(b1, b5));
            _mm256_storeu_ps(v + base + 48, _mm256_sub_ps(b2, b6));
            _mm256_storeu_ps(v + base + 56, _mm256_sub_ps(b3, b7));
        }
        if (block == 128) {
            for (int j = 0; j < 64; j += 8) {
                const __m256 x0 = _mm256_loadu_ps(v + j);
                const __m256 x1 = _mm256_loadu_ps(v + 64 + j);
                _mm256_storeu_ps(v + j,      _mm256_mul_ps(_mm256_add_ps(x0, x1), vscale));
                _mm256_storeu_ps(v + 64 + j, _mm256_mul_ps(_mm256_sub_ps(x0, x1), vscale));
            }
        } else {
            // Stage len = 64
            for (int i = 0; i < 256; i += 128) {
                for (int j = 0; j < 64; j += 8) {
                    const __m256 x0 = _mm256_loadu_ps(v + i + j);
                    const __m256 x1 = _mm256_loadu_ps(v + i + 64 + j);
                    _mm256_storeu_ps(v + i + j,      _mm256_add_ps(x0, x1));
                    _mm256_storeu_ps(v + i + 64 + j, _mm256_sub_ps(x0, x1));
                }
            }
            // Stage len = 128 + scale
            for (int j = 0; j < 128; j += 8) {
                const __m256 x0 = _mm256_loadu_ps(v + j);
                const __m256 x1 = _mm256_loadu_ps(v + 128 + j);
                _mm256_storeu_ps(v + j,       _mm256_mul_ps(_mm256_add_ps(x0, x1), vscale));
                _mm256_storeu_ps(v + 128 + j, _mm256_mul_ps(_mm256_sub_ps(x0, x1), vscale));
            }
        }
        return;
    }

    // Stages len = 1, 2, 4 in-register per 8-float chunk (fuses optional signs multiply into first load).
    for (int i = 0; i < block; i += 8) {
        __m256 x; STRATA_LOAD_FWHT8(x, i);
        if (block == 8) x = _mm256_mul_ps(x, vscale);
        _mm256_storeu_ps(v + i, x);
    }
#undef STRATA_LOAD_FWHT8
    for (int len = 8; len < block; len <<= 1) {
        const bool last = (len << 1) == block;
        for (int i = 0; i < block; i += len << 1) {
            float* a = v + i;
            float* b = a + len;
            for (int j = 0; j < len; j += 8) {
                const __m256 x0 = _mm256_loadu_ps(a + j);
                const __m256 x1 = _mm256_loadu_ps(b + j);
                __m256 s = _mm256_add_ps(x0, x1);
                __m256 d = _mm256_sub_ps(x0, x1);
                if (last) {
                    s = _mm256_mul_ps(s, vscale);
                    d = _mm256_mul_ps(d, vscale);
                }
                _mm256_storeu_ps(a + j, s);
                _mm256_storeu_ps(b + j, d);
            }
        }
    }
}
#endif

// In-place normalized fast Walsh-Hadamard transform (Sylvester order: (-1)^popcount(r & c) / sqrt(block)).
// Bit-exact across Zen 5 AVX-512F, AVX2, and scalar paths (exact add/sub/mul, no FMA).
inline void fwht_butterfly_block(float* v, int block, float scale, const float* signs) {
#if defined(__AVX512F__)
    fwht_butterfly_block_avx512(v, block, scale, signs);
#elif defined(__AVX2__)
    fwht_butterfly_block_avx2(v, block, scale, signs);
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    static const int isa = [] {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    if (isa == 2) {
        fwht_butterfly_block_avx512(v, block, scale, signs);
        return;
    }
    if (isa == 1) {
        fwht_butterfly_block_avx2(v, block, scale, signs);
        return;
    }
    fwht_butterfly_block_scalar(v, block, scale, signs);
#else
    fwht_butterfly_block_scalar(v, block, scale, signs);
#endif
}

}  // namespace

const HadamardSpec& hadamard_spec() { return g_spec; }
void hadamard_set(HadamardSpec h) { g_spec = std::move(h); }

const float* hadamard_signs(int width) {
    const auto it = g_spec.signs.find(width);
    return it == g_spec.signs.end() ? nullptr : it->second.data();
}

bool hadamard_parse(const std::string& path, int64_t n_layers, HadamardSpec& h, std::string& err) {
    if (n_layers < 0) { err = path + ": negative layer count"; return false; }
    std::ifstream in(path);
    if (!in) { err = "cannot read " + path; return false; }
    h = HadamardSpec{};
    h.roles.assign((size_t) n_layers, 0);
    std::vector<uint8_t> seen((size_t) n_layers, 0);
    std::string line;
    bool versioned = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            static const char tag[] = "# strata hadamard v";
            if (line.compare(0, sizeof tag - 1, tag) == 0) {
                if (std::atoi(line.c_str() + sizeof tag - 1) != 1) {
                    err = path + ": an unknown hadamard.txt version (this engine reads v1)";
                    return false;
                }
                versioned = true;
            }
            continue;
        }
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "block") {
            long long b = 0;
            if (!(ss >> b) || b < 2 || b > 4096 || (b & (b - 1)) != 0 || h.block) {
                err = path + ": a bad or repeated block line: " + line;
                return false;
            }
            h.block = (int) b;
        } else if (key == "signs") {
            long long w = 0;
            if (!(ss >> w) || w <= 0 || w > (1 << 20) || h.signs.count((int) w)) {
                err = path + ": a bad or repeated signs line";
                return false;
            }
            std::vector<float> v((size_t) w);
            for (auto& x : v) {
                int s = 0;
                if (!(ss >> s) || (s != 1 && s != -1)) { err = path + ": sign values must be +1 or -1"; return false; }
                x = (float) s;
            }
            std::string extra;
            if (ss >> extra) { err = path + ": a signs line longer than its width"; return false; }
            h.signs.emplace((int) w, std::move(v));
        } else if (key == "layer") {
            long long l = -1;
            int g = -1, u = -1, d = -1;
            if (!(ss >> l >> g >> u >> d) || l < 0 || l >= n_layers || ((g | u | d) & ~1) || seen[(size_t) l]) {
                err = path + ": a bad or repeated layer line: " + line;
                return false;
            }
            if (g != u) {   // gate and up read one activation: a transform for one of them only is not runnable
                err = path + ": layer " + std::to_string(l) + " folds only one of gate/up";
                return false;
            }
            seen[(size_t) l] = 1;
            h.roles[(size_t) l] = (uint8_t) (g | (u << 1) | (d << 2));
        } else {
            err = path + ": an unknown line: " + line;
            return false;
        }
    }
    if (!versioned || h.block == 0) { err = path + ": no version header or no block line"; return false; }
    for (const auto& [w, v] : h.signs) {
        (void) v;
        if (w % h.block) { err = path + ": sign width " + std::to_string(w) + " is not whole blocks"; return false; }
    }
    return true;
}

void hadamard_rotate(float* x, int n, int block, const float* signs) {
    if (!x || n <= 0 || block <= 0 || (block & (block - 1)) != 0 || (n % block) != 0) return;
    const float scale = 1.0f / std::sqrt((float) block);
    for (int b0 = 0; b0 < n; b0 += block) fwht_butterfly_block(x + b0, block, scale, signs ? signs + b0 : nullptr);
}

}  // namespace strata::kernels::cpu

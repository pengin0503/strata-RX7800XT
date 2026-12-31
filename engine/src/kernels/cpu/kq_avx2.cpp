// src/kernels/cpu/kq_avx2.cpp - Unsloth UD-Q4_K_XL's expert rows (Q4_K gate/up, Q5_1 and Q8_0 down) for several
// tokens at once, BIT-EXACT against ggml-cpu's own dot products.
#include "strata/kernels/cpu/kq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr int MAXT = 8;   // verify window tokens per group (kVerifyMaxT)

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    if ((u & 0x7C00u) == 0x7C00u) return 0.0f;  // Wave s11p36: guard FP16 NaN/Inf scale
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}

inline void half2_at(const void* block, float& f0, float& f1) {
    uint32_t u32;
    std::memcpy(&u32, block, 4);
    const uint16_t h0 = (uint16_t) (u32 & 0xFFFFu);
    const uint16_t h1 = (uint16_t) (u32 >> 16);
    const __m128 v = _mm_cvtph_ps(_mm_cvtsi32_si128((int) u32));
    f0 = ((h0 & 0x7C00u) == 0x7C00u) ? 0.0f : _mm_cvtss_f32(v);
    f1 = ((h1 & 0x7C00u) == 0x7C00u) ? 0.0f : _mm_cvtss_f32(_mm_movehdup_ps(v));
}

inline float bf16_to_f32(uint16_t h) {
    const uint32_t b = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

inline __m256 load_bf16x8(const uint16_t* p) {
    const __m256i h = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(h, 16));
}

// ---- ggml's helpers (ggml-cpu/arch/x86/quants.c, the AVX2 / non-VNNI forms), verbatim
inline float hsum_float_4(__m128 res) {
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline float hsum_float_8(const __m256 x) {
    return hsum_float_4(_mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x)));
}

inline __m256i bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101,
                                                0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}

inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    return _mm256_and_si256(_mm256_set1_epi8(0xF), bytes);
}

inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(ax, sy)));
}

alignas(64) const uint8_t k_shuffle[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};

inline __m256i get_scale_shuffle_k4(int i) { return _mm256_load_si256((const __m256i*) k_shuffle + i); }

inline void q4k_unpack_scales(const uint8_t* scales_in, __m128i& mins_out, __m256i& scales_out) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    uint32_t utmp[4];
    std::memcpy(utmp, scales_in, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    const __m256i ms = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
    mins_out = _mm256_extracti128_si256(ms, 1);
    const __m128i sc128 = _mm256_extracti128_si256(ms, 0);
    scales_out = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
}

// ---- Q4_K x Q8_K (ggml_vec_dot_q4_K_q8_K, __AVX2__)
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    alignas(64) __m256 acc[MAXT];
    alignas(64) __m128 acc_m[MAXT];
    for (int t = 0; t < nt; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch((const char*) &x[i + 2], _MM_HINT_T0);
            _mm_prefetch((const char*) &x[i + 2] + 64, _MM_HINT_T0);
            _mm_prefetch((const char*) &x[i + 2] + 128, _MM_HINT_T0);
        }
        float xd, xdmin; half2_at(&x[i], xd, xdmin);
        __m128i mins;
        __m256i scales;
        q4k_unpack_scales(x[i].scales, mins, scales);
        alignas(64) __m256i scale_l[4], scale_h[4], q4l[4], q4h[4];
        const uint8_t* q4 = x[i].qs;
        for (int j = 0; j < QK_K / 64; ++j) {
            scale_l[j] = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            scale_h[j] = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const __m256i q4bits = _mm256_loadu_si256((const __m256i*) q4);
            q4 += 32;
            q4l[j] = _mm256_and_si256(q4bits, m4);
            q4h[j] = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
        }
        for (int t = 0; t < nt; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const int8_t* q8 = y->qs;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < QK_K / 64; ++j) {
                const __m256i q8l = _mm256_loadu_si256((const __m256i*) q8);
                q8 += 32;
                const __m256i p16l = _mm256_madd_epi16(scale_l[j], _mm256_maddubs_epi16(q4l[j], q8l));
                const __m256i q8h = _mm256_loadu_si256((const __m256i*) q8);
                q8 += 32;
                const __m256i p16h = _mm256_madd_epi16(scale_h[j], _mm256_maddubs_epi16(q4h[j], q8h));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]) + hsum_float_4(acc_m[t]);
}


alignas(16) static constexpr uint8_t k_q6k_shuf[8][16] = {
    { 0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1},
    { 2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3},
    { 4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5},
    { 6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7},
    { 8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9},
    {10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11},
    {12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13},
    {14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15},
};

inline void q6k_unpack_half(const block_q6_K& bx, int j, __m128i sc8, __m256i* qout, __m256i* sout) {
    const __m256i m3 = _mm256_set1_epi8(3), m12 = _mm256_set1_epi8(12);
    const __m256i m48 = _mm256_set1_epi8(48), m192 = _mm256_set1_epi8(-64), m15 = _mm256_set1_epi8(15);
    const __m256i b1 = _mm256_loadu_si256((const __m256i*) (bx.ql + 64 * j));
    const __m256i b2 = _mm256_loadu_si256((const __m256i*) (bx.ql + 64 * j + 32));
    const __m256i bh = _mm256_loadu_si256((const __m256i*) (bx.qh + 32 * j));
    qout[0] = _mm256_or_si256(_mm256_and_si256(b1, m15), _mm256_slli_epi16(_mm256_and_si256(bh, m3), 4));
    qout[1] = _mm256_or_si256(_mm256_and_si256(b2, m15), _mm256_slli_epi16(_mm256_and_si256(bh, m12), 2));
    qout[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m15), _mm256_and_si256(bh, m48));
    qout[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m15), _mm256_srli_epi16(_mm256_and_si256(bh, m192), 2));
    for (int k = 0; k < 4; ++k) {
        const __m128i sh = _mm_load_si128((const __m128i*) k_q6k_shuf[4 * j + k]);
        sout[k] = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sc8, sh));
    }
}

// ---- Q6_K x Q8_K (ggml_vec_dot_q6_K_q8_K, __AVX2__)
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, int nt, float* res) {
    alignas(64) __m256 acc[MAXT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch((const char*) &x[i + 2], _MM_HINT_T0);
            _mm_prefetch((const char*) &x[i + 2] + 64, _MM_HINT_T0);
            _mm_prefetch((const char*) &x[i + 2] + 128, _MM_HINT_T0);
        }
        const float xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        alignas(64) __m256i q4v[8], scv[8];
        for (int j = 0; j < 2; ++j) q6k_unpack_half(x[i], j, scales, q4v + 4 * j, scv + 4 * j);
        for (int t = 0; t < nt; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            __m256i sumi0 = _mm256_setzero_si256(), sumi1 = _mm256_setzero_si256();
            for (int j = 0; j < 2; ++j) {
                const int8_t* q8 = y->qs + 128 * j;
                const __m256i p0 = _mm256_maddubs_epi16(q4v[4 * j + 0], _mm256_loadu_si256((const __m256i*) (q8 + 0)));
                const __m256i p1 = _mm256_maddubs_epi16(q4v[4 * j + 1], _mm256_loadu_si256((const __m256i*) (q8 + 32)));
                const __m256i p2 = _mm256_maddubs_epi16(q4v[4 * j + 2], _mm256_loadu_si256((const __m256i*) (q8 + 64)));
                const __m256i p3 = _mm256_maddubs_epi16(q4v[4 * j + 3], _mm256_loadu_si256((const __m256i*) (q8 + 96)));
                sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(_mm256_madd_epi16(scv[4 * j + 0], p0),
                                                                 _mm256_madd_epi16(scv[4 * j + 1], p1)));
                sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(_mm256_madd_epi16(scv[4 * j + 2], p2),
                                                                 _mm256_madd_epi16(scv[4 * j + 3], p3)));
            }
            const __m256i sumi = _mm256_sub_epi32(_mm256_add_epi32(sumi0, sumi1), q8sclsub);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(y->d * xd), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]);
}

// Wave s11p37: isolated nt==1 fast path avoids 1864 B -> ~456 B register-spill frame (bit-exact with q6k_dot_2row).
__attribute__((noinline)) static void q6k_dot_2row_nt1(const block_q6_K* x0, const block_q6_K* x1, int nb,
                                                       const block_q8_K* y0, float* res0, float* res1) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch((const char*) &x0[i + 2], _MM_HINT_T0);
            _mm_prefetch((const char*) &x0[i + 2] + 64, _MM_HINT_T0);
            _mm_prefetch((const char*) &x0[i + 2] + 128, _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2], _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2] + 64, _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2] + 128, _MM_HINT_T0);
            _mm_prefetch((const char*) (y0[i + 2].qs), _MM_HINT_T0);
            _mm_prefetch((const char*) (y0[i + 2].qs + 128), _MM_HINT_T0);
        }
        const float xd0 = h2f(x0[i].d), xd1 = h2f(x1[i].d);
        const __m128i sc0_8 = _mm_loadu_si128((const __m128i*) x0[i].scales);
        const __m128i sc1_8 = _mm_loadu_si128((const __m128i*) x1[i].scales);
        const __m256i sc0_16 = _mm256_cvtepi8_epi16(sc0_8);
        const __m256i sc1_16 = _mm256_cvtepi8_epi16(sc1_8);
        const block_q8_K* y = y0 + i;
        const float yd = y->d;
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
        const __m256i sub0 = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, sc0_16), 5);
        const __m256i sub1 = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, sc1_16), 5);
        __m256i a0_0 = _mm256_setzero_si256(), a0_1 = _mm256_setzero_si256();
        __m256i a1_0 = _mm256_setzero_si256(), a1_1 = _mm256_setzero_si256();
        for (int j = 0; j < 2; ++j) {
            alignas(32) __m256i q0[4], q1[4], s0v[4], s1v[4];
            q6k_unpack_half(x0[i], j, sc0_8, q0, s0v);
            q6k_unpack_half(x1[i], j, sc1_8, q1, s1v);
            const int8_t* q8 = y->qs + 128 * j;
            const __m256i yv0 = _mm256_loadu_si256((const __m256i*) (q8 + 0));
            const __m256i yv1 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
            const __m256i yv2 = _mm256_loadu_si256((const __m256i*) (q8 + 64));
            const __m256i yv3 = _mm256_loadu_si256((const __m256i*) (q8 + 96));
            a0_0 = _mm256_add_epi32(a0_0, _mm256_add_epi32(_mm256_madd_epi16(s0v[0], _mm256_maddubs_epi16(q0[0], yv0)),
                                                           _mm256_madd_epi16(s0v[1], _mm256_maddubs_epi16(q0[1], yv1))));
            a0_1 = _mm256_add_epi32(a0_1, _mm256_add_epi32(_mm256_madd_epi16(s0v[2], _mm256_maddubs_epi16(q0[2], yv2)),
                                                           _mm256_madd_epi16(s0v[3], _mm256_maddubs_epi16(q0[3], yv3))));
            a1_0 = _mm256_add_epi32(a1_0, _mm256_add_epi32(_mm256_madd_epi16(s1v[0], _mm256_maddubs_epi16(q1[0], yv0)),
                                                           _mm256_madd_epi16(s1v[1], _mm256_maddubs_epi16(q1[1], yv1))));
            a1_1 = _mm256_add_epi32(a1_1, _mm256_add_epi32(_mm256_madd_epi16(s1v[2], _mm256_maddubs_epi16(q1[2], yv2)),
                                                           _mm256_madd_epi16(s1v[3], _mm256_maddubs_epi16(q1[3], yv3))));
        }
        const __m256i sumi0 = _mm256_sub_epi32(_mm256_add_epi32(a0_0, a0_1), sub0);
        const __m256i sumi1 = _mm256_sub_epi32(_mm256_add_epi32(a1_0, a1_1), sub1);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd0), _mm256_cvtepi32_ps(sumi0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd1), _mm256_cvtepi32_ps(sumi1), acc1);
    }
    res0[0] = hsum_float_8(acc0);
    res1[0] = hsum_float_8(acc1);
}

void q6k_dot_2row(const block_q6_K* x0, const block_q6_K* x1, int nb, const void* const* act, int nt,
                  float* res0, float* res1) {
    if (nt == 1) {
        q6k_dot_2row_nt1(x0, x1, nb, (const block_q8_K*) act[0], res0, res1);
        return;
    }
    alignas(64) __m256 acc0[MAXT], acc1[MAXT];
    for (int t = 0; t < nt; ++t) acc0[t] = acc1[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch((const char*) &x0[i + 2], _MM_HINT_T0);
            _mm_prefetch((const char*) &x0[i + 2] + 64, _MM_HINT_T0);
            _mm_prefetch((const char*) &x0[i + 2] + 128, _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2], _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2] + 64, _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2] + 128, _MM_HINT_T0);
        }
        const float xd0 = h2f(x0[i].d), xd1 = h2f(x1[i].d);
        const __m128i sc0_8 = _mm_loadu_si128((const __m128i*) x0[i].scales);
        const __m128i sc1_8 = _mm_loadu_si128((const __m128i*) x1[i].scales);
        const __m256i sc0_16 = _mm256_cvtepi8_epi16(sc0_8);
        const __m256i sc1_16 = _mm256_cvtepi8_epi16(sc1_8);
        alignas(64) __m256i q0[8], q1[8], s0v[8], s1v[8];
        for (int j = 0; j < 2; ++j) {
            q6k_unpack_half(x0[i], j, sc0_8, q0 + 4 * j, s0v + 4 * j);
            q6k_unpack_half(x1[i], j, sc1_8, q1 + 4 * j, s1v + 4 * j);
        }
        for (int t = 0; t < nt; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            if (i + 1 < nb) {
                _mm_prefetch((const char*) ((y + 1)->qs), _MM_HINT_T0);
                _mm_prefetch((const char*) ((y + 1)->qs + 128), _MM_HINT_T0);
            }
            const float yd = y->d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i sub0 = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, sc0_16), 5);
            const __m256i sub1 = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, sc1_16), 5);
            __m256i a0_0 = _mm256_setzero_si256(), a0_1 = _mm256_setzero_si256();
            __m256i a1_0 = _mm256_setzero_si256(), a1_1 = _mm256_setzero_si256();
            for (int j = 0; j < 2; ++j) {
                const int8_t* q8 = y->qs + 128 * j;
                const __m256i y0 = _mm256_loadu_si256((const __m256i*) (q8 + 0));
                const __m256i y1 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                const __m256i y2 = _mm256_loadu_si256((const __m256i*) (q8 + 64));
                const __m256i y3 = _mm256_loadu_si256((const __m256i*) (q8 + 96));
                a0_0 = _mm256_add_epi32(a0_0, _mm256_add_epi32(_mm256_madd_epi16(s0v[4 * j + 0], _mm256_maddubs_epi16(q0[4 * j + 0], y0)),
                                                               _mm256_madd_epi16(s0v[4 * j + 1], _mm256_maddubs_epi16(q0[4 * j + 1], y1))));
                a0_1 = _mm256_add_epi32(a0_1, _mm256_add_epi32(_mm256_madd_epi16(s0v[4 * j + 2], _mm256_maddubs_epi16(q0[4 * j + 2], y2)),
                                                               _mm256_madd_epi16(s0v[4 * j + 3], _mm256_maddubs_epi16(q0[4 * j + 3], y3))));
                a1_0 = _mm256_add_epi32(a1_0, _mm256_add_epi32(_mm256_madd_epi16(s1v[4 * j + 0], _mm256_maddubs_epi16(q1[4 * j + 0], y0)),
                                                               _mm256_madd_epi16(s1v[4 * j + 1], _mm256_maddubs_epi16(q1[4 * j + 1], y1))));
                a1_1 = _mm256_add_epi32(a1_1, _mm256_add_epi32(_mm256_madd_epi16(s1v[4 * j + 2], _mm256_maddubs_epi16(q1[4 * j + 2], y2)),
                                                               _mm256_madd_epi16(s1v[4 * j + 3], _mm256_maddubs_epi16(q1[4 * j + 3], y3))));
            }
            const __m256i sumi0 = _mm256_sub_epi32(_mm256_add_epi32(a0_0, a0_1), sub0);
            const __m256i sumi1 = _mm256_sub_epi32(_mm256_add_epi32(a1_0, a1_1), sub1);
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd0), _mm256_cvtepi32_ps(sumi0), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd1), _mm256_cvtepi32_ps(sumi1), acc1[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        res0[t] = hsum_float_8(acc0[t]);
        res1[t] = hsum_float_8(acc1[t]);
    }
}

// ---- Q5_1 x Q8_1 (ggml_vec_dot_q5_1_q8_1, __AVX2__)
template <int NT>
struct Q51Dot {
    static void run(const block_q5_1* x, int nb, const void* const* act, float* res) {
        alignas(64) __m256 acc[NT];
        alignas(64) float summs[NT];
        for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
        for (int ib = 0; ib < nb; ++ib) {
            if (ib + 4 < nb) {
                _mm_prefetch((const char*) &x[ib + 4], _MM_HINT_T0);
                for (int t = 0; t < NT; ++t)
                    _mm_prefetch((const char*) ((const block_q8_1*) act[t] + ib + 4), _MM_HINT_T0);
            }
            float xdf, xm;
            half2_at(&x[ib], xdf, xm);
            const __m256 dx = _mm256_set1_ps(xdf);
            const __m256i bxhi = _mm256_and_si256(bytes_from_bits_32(x[ib].qh), _mm256_set1_epi8(0x10));
            const __m256i qx = _mm256_or_si256(bytes_from_nibbles_32(x[ib].qs), bxhi);
            for (int t = 0; t < NT; ++t) {
                const block_q8_1* y = (const block_q8_1*) act[t] + ib;
                float yd, ys;
                half2_at(y, yd, ys);
                summs[t] += xm * ys;
                const __m256 dy = _mm256_set1_ps(yd);
                const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
                acc[t] = _mm256_fmadd_ps(mul_sum_us8_pairs_float(qx, qy), _mm256_mul_ps(dx, dy), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
    }
};

// ---- Q8_0 x Q8_0 (ggml_vec_dot_q8_0_q8_0, __AVX2__; mul_sum_i8_pairs_float without AVX-VNNI-INT8)
template <int NT>
struct Q80Dot {
    static void run(const block_q8_0* x, int nb, const void* const* act, float* res) {
        alignas(64) __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            if (ib + 4 < nb) {
                _mm_prefetch((const char*) &x[ib + 4], _MM_HINT_T0);
                for (int t = 0; t < NT; ++t)
                    _mm_prefetch((const char*) ((const block_q8_0*) act[t] + ib + 4), _MM_HINT_T0);
            }
            const float xd = h2f(x[ib].d);
            const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            for (int t = 0; t < NT; ++t) {
                const block_q8_0* y = (const block_q8_0*) act[t] + ib;
                const __m256 d = _mm256_set1_ps(xd * h2f(y->d));
                const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
                acc[t] = _mm256_fmadd_ps(d, mul_sum_us8_pairs_float(ax, _mm256_sign_epi8(qy, qx)), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
    }
};

template <template <int> class DotFn, typename Block>
inline void dot_nt4(const Block* x, int nb, const void* const* act, int nt, float* res) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        switch (nt - t0 < 4 ? nt - t0 : 4) {
            case 1: DotFn<1>::run(x, nb, act + t0, res + t0); break;
            case 2: DotFn<2>::run(x, nb, act + t0, res + t0); break;
            case 3: DotFn<3>::run(x, nb, act + t0, res + t0); break;
            default: DotFn<4>::run(x, nb, act + t0, res + t0); break;
        }
    }
}

#include "kq_lowbit_avx2.inl"

bool lowbit_row_fits(int type, int n, size_t bytes) {
    if (type != 10 && type != 11) return true;
    return n % QK_K == 0 && size_t(n/QK_K) <= bytes / (type == 10 ? sizeof(block_q2_K) : sizeof(block_q3_K));
}

void dot_rows(int type, const uint8_t* row, int n, const void* const* act, int nt, float* res) {
    switch (type) {
        case 10: kq_lowbit_dot<false>(row, n / QK_K, act, nt, res); break;
        case 11: kq_lowbit_dot<true>(row, n / QK_K, act, nt, res); break;
        case 12: q4k_dot((const block_q4_K*) row, n / QK_K, act, nt, res); break;
        case 14: q6k_dot((const block_q6_K*) row, n / QK_K, act, nt, res); break;
        case 7: dot_nt4<Q51Dot>((const block_q5_1*) row, n / QK5_1, act, nt, res); break;
        case 8: dot_nt4<Q80Dot>((const block_q8_0*) row, n / QK8_0, act, nt, res); break;
        default: break;
    }
}

}  // namespace

namespace {
template <int M>
void bf16_rows_dot_tile(const uint16_t* w, int rows, int cols, const float* x0, float* out, int stride) {
    const float* x1 = M > 1 ? x0 + cols : x0;
    const float* x2 = M > 2 ? x1 + cols : x1;
    const float* x3 = M > 3 ? x2 + cols : x2;
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) cols;
        if (r + 1 < rows) _mm_prefetch((const char*) (wr + cols), _MM_HINT_T0);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(),
               a3 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256 wf = load_bf16x8(wr + c);
            a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + c), a0);
            if constexpr (M > 1) a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + c), a1);
            if constexpr (M > 2) a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + c), a2);
            if constexpr (M > 3) a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + c), a3);
        }
        float s0 = hsum_float_8(a0);
        float s1 = M > 1 ? hsum_float_8(a1) : 0.f;
        float s2 = M > 2 ? hsum_float_8(a2) : 0.f;
        float s3 = M > 3 ? hsum_float_8(a3) : 0.f;
        for (; c < cols; ++c) {
            const float f = bf16_to_f32(wr[c]);
            s0 += f * x0[c];
            if constexpr (M > 1) s1 += f * x1[c];
            if constexpr (M > 2) s2 += f * x2[c];
            if constexpr (M > 3) s3 += f * x3[c];
        }
        out[(size_t) 0 * (size_t) stride + (size_t) r] = s0;
        if constexpr (M > 1) out[(size_t) 1 * (size_t) stride + (size_t) r] = s1;
        if constexpr (M > 2) out[(size_t) 2 * (size_t) stride + (size_t) r] = s2;
        if constexpr (M > 3) out[(size_t) 3 * (size_t) stride + (size_t) r] = s3;
    }
}
}  // namespace

void bf16_rows_dot_multi_strided(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out, int stride) {
    if (!w || !x || !out || rows <= 0 || cols <= 0 || nt <= 0 || stride < rows) return;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int m = nt - t0 < 4 ? nt - t0 : 4;
        const float* x0 = x + (size_t) t0 * (size_t) cols;
        float* dest = out + (size_t) t0 * (size_t) stride;
        switch (m) {
            case 1: bf16_rows_dot_tile<1>(w, rows, cols, x0, dest, stride); break;
            case 2: bf16_rows_dot_tile<2>(w, rows, cols, x0, dest, stride); break;
            case 3: bf16_rows_dot_tile<3>(w, rows, cols, x0, dest, stride); break;
            default: bf16_rows_dot_tile<4>(w, rows, cols, x0, dest, stride); break;
        }
    }
}

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    bf16_rows_dot_multi_strided(w, rows, cols, x, nt, out, rows);
}

void bf16_rows_dot(const uint16_t* w, int rows, int cols, const float* x, float* out) {
    if (!w || !x || !out || rows <= 0 || cols <= 0) return;
    bf16_rows_dot_tile<1>(w, rows, cols, x, out, rows);
}

// Wave s11p37: isolated nt==1 fast path eliminates 2048 B -> ~168 B stack spill (bit-exact with q4k_dot_2row).
__attribute__((noinline)) static void q4k_dot_2row_nt1(const block_q4_K* x0, const block_q4_K* x1, int nb,
                                                       const block_q8_K* y0, float* res0, float* res1) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m128 acc_m0 = _mm_setzero_ps(), acc_m1 = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch((const char*) &x0[i + 2], _MM_HINT_T0);
            _mm_prefetch((const char*) &x0[i + 2] + 64, _MM_HINT_T0);
            _mm_prefetch((const char*) &x0[i + 2] + 128, _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2], _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2] + 64, _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2] + 128, _MM_HINT_T0);
            _mm_prefetch((const char*) (y0[i + 2].qs), _MM_HINT_T0);
            _mm_prefetch((const char*) (y0[i + 2].qs + 128), _MM_HINT_T0);
        }
        float xd0, xdmin0, xd1, xdmin1;
        half2_at(&x0[i], xd0, xdmin0);
        half2_at(&x1[i], xd1, xdmin1);
        __m128i mins0, mins1;
        __m256i scales0, scales1;
        q4k_unpack_scales(x0[i].scales, mins0, scales0);
        q4k_unpack_scales(x1[i].scales, mins1, scales1);
        const block_q8_K* y = y0 + i;
        const float yd = y->d;
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        acc_m0 = _mm_fmadd_ps(_mm_set1_ps(-yd * xdmin0), _mm_cvtepi32_ps(_mm_madd_epi16(mins0, q8s)), acc_m0);
        acc_m1 = _mm_fmadd_ps(_mm_set1_ps(-yd * xdmin1), _mm_cvtepi32_ps(_mm_madd_epi16(mins1, q8s)), acc_m1);
        __m256i sumi0 = _mm256_setzero_si256(), sumi1 = _mm256_setzero_si256();
        const int8_t* q8 = y->qs;
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i shuf_l = get_scale_shuffle_k4(2 * j + 0);
            const __m256i shuf_h = get_scale_shuffle_k4(2 * j + 1);
            const __m256i b0 = _mm256_loadu_si256((const __m256i*) (x0[i].qs + 32 * j));
            const __m256i b1 = _mm256_loadu_si256((const __m256i*) (x1[i].qs + 32 * j));
            const __m256i q8l = _mm256_loadu_si256((const __m256i*) q8);
            const __m256i q8h = _mm256_loadu_si256((const __m256i*) (q8 + 32));
            q8 += 64;
            const __m256i p16l0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales0, shuf_l), _mm256_maddubs_epi16(_mm256_and_si256(b0, m4), q8l));
            const __m256i p16h0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales0, shuf_h), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 4), m4), q8h));
            const __m256i p16l1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales1, shuf_l), _mm256_maddubs_epi16(_mm256_and_si256(b1, m4), q8l));
            const __m256i p16h1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales1, shuf_h), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m4), q8h));
            sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p16l0, p16h0));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p16l1, p16h1));
        }
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd0), _mm256_cvtepi32_ps(sumi0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd1), _mm256_cvtepi32_ps(sumi1), acc1);
    }
    res0[0] = hsum_float_8(acc0) + hsum_float_4(acc_m0);
    res1[0] = hsum_float_8(acc1) + hsum_float_4(acc_m1);
}

// 2-row Q4_K activation reuse in YMM registers: loads each Q8_K superblock (q8l/q8h + bsums) once for two rows,
// bit-exact with two independent q4k_dot calls.
void q4k_dot_2row(const block_q4_K* x0, const block_q4_K* x1, int nb, const void* const* act, int nt,
                  float* res0, float* res1) {
    if (nt == 1) {
        q4k_dot_2row_nt1(x0, x1, nb, (const block_q8_K*) act[0], res0, res1);
        return;
    }
    const __m256i m4 = _mm256_set1_epi8(0xF);
    alignas(64) __m256 acc0[MAXT], acc1[MAXT];
    alignas(64) __m128 acc_m0[MAXT], acc_m1[MAXT];
    for (int t = 0; t < nt; ++t) {
        acc0[t] = acc1[t] = _mm256_setzero_ps();
        acc_m0[t] = acc_m1[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch((const char*) &x0[i + 2], _MM_HINT_T0);
            _mm_prefetch((const char*) &x0[i + 2] + 64, _MM_HINT_T0);
            _mm_prefetch((const char*) &x0[i + 2] + 128, _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2], _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2] + 64, _MM_HINT_T0);
            _mm_prefetch((const char*) &x1[i + 2] + 128, _MM_HINT_T0);
        }
        float xd0, xdmin0, xd1, xdmin1;
        half2_at(&x0[i], xd0, xdmin0);
        half2_at(&x1[i], xd1, xdmin1);
        __m128i mins0, mins1;
        __m256i scales0, scales1;
        q4k_unpack_scales(x0[i].scales, mins0, scales0);
        q4k_unpack_scales(x1[i].scales, mins1, scales1);
        alignas(64) __m256i sl0[4], sh0[4], q4l0[4], q4h0[4];
        alignas(64) __m256i sl1[4], sh1[4], q4l1[4], q4h1[4];
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i shuf_l = get_scale_shuffle_k4(2 * j + 0);
            const __m256i shuf_h = get_scale_shuffle_k4(2 * j + 1);
            sl0[j] = _mm256_shuffle_epi8(scales0, shuf_l);
            sh0[j] = _mm256_shuffle_epi8(scales0, shuf_h);
            sl1[j] = _mm256_shuffle_epi8(scales1, shuf_l);
            sh1[j] = _mm256_shuffle_epi8(scales1, shuf_h);
            const __m256i b0 = _mm256_loadu_si256((const __m256i*) (x0[i].qs + 32 * j));
            const __m256i b1 = _mm256_loadu_si256((const __m256i*) (x1[i].qs + 32 * j));
            q4l0[j] = _mm256_and_si256(b0, m4);
            q4h0[j] = _mm256_and_si256(_mm256_srli_epi16(b0, 4), m4);
            q4l1[j] = _mm256_and_si256(b1, m4);
            q4h1[j] = _mm256_and_si256(_mm256_srli_epi16(b1, 4), m4);
        }
        for (int t = 0; t < nt; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            if (i + 1 < nb) {
                _mm_prefetch((const char*) ((y + 1)->qs), _MM_HINT_T0);
                _mm_prefetch((const char*) ((y + 1)->qs + 128), _MM_HINT_T0);
            }
            const float yd = y->d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            acc_m0[t] = _mm_fmadd_ps(_mm_set1_ps(-yd * xdmin0), _mm_cvtepi32_ps(_mm_madd_epi16(mins0, q8s)), acc_m0[t]);
            acc_m1[t] = _mm_fmadd_ps(_mm_set1_ps(-yd * xdmin1), _mm_cvtepi32_ps(_mm_madd_epi16(mins1, q8s)), acc_m1[t]);
            __m256i sumi0 = _mm256_setzero_si256(), sumi1 = _mm256_setzero_si256();
            const int8_t* q8 = y->qs;
            for (int j = 0; j < QK_K / 64; ++j) {
                const __m256i q8l = _mm256_loadu_si256((const __m256i*) q8);
                q8 += 32;
                const __m256i p16l0 = _mm256_madd_epi16(sl0[j], _mm256_maddubs_epi16(q4l0[j], q8l));
                const __m256i p16l1 = _mm256_madd_epi16(sl1[j], _mm256_maddubs_epi16(q4l1[j], q8l));
                const __m256i q8h = _mm256_loadu_si256((const __m256i*) q8);
                q8 += 32;
                const __m256i p16h0 = _mm256_madd_epi16(sh0[j], _mm256_maddubs_epi16(q4h0[j], q8h));
                const __m256i p16h1 = _mm256_madd_epi16(sh1[j], _mm256_maddubs_epi16(q4h1[j], q8h));
                sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p16l0, p16h0));
                sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p16l1, p16h1));
            }
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd0), _mm256_cvtepi32_ps(sumi0), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd1), _mm256_cvtepi32_ps(sumi1), acc1[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        res0[t] = hsum_float_8(acc0[t]) + hsum_float_4(acc_m0[t]);
        res1[t] = hsum_float_8(acc1[t]) + hsum_float_4(acc_m1[t]);
    }
}

void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (!blob || !act || !ff || n <= 0 || nt <= 0 || gu_row == 0 || !lowbit_row_fits(type,n,gu_row)) return;
    for (int t = 0; t < nt; ++t) if (!act[t] || !ff[t]) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        alignas(64) float g[MAXT], u[MAXT];
        for (int r = r0; r < r1; ++r) {
            if (type == 12) {
                q4k_dot_2row((const block_q4_K*) (blob + (size_t) r * gu_row),
                             (const block_q4_K*) (blob + up_off + (size_t) r * gu_row),
                             n / QK_K, act + t0, m, g, u);
            } else if (type == 14) {
                q6k_dot_2row((const block_q6_K*) (blob + (size_t) r * gu_row),
                             (const block_q6_K*) (blob + up_off + (size_t) r * gu_row),
                             n / QK_K, act + t0, m, g, u);
            } else {
                dot_rows(type, blob + (size_t) r * gu_row, n, act + t0, m, g);
                dot_rows(type, blob + up_off + (size_t) r * gu_row, n, act + t0, m, u);
            }
            // native_gu_rows' own SwiGLU expression: the same bits as the per-token ggml path
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (!w || !act || !out || n <= 0 || nt <= 0 || row_bytes == 0 || !lowbit_row_fits(type,n,row_bytes)) return;
    for (int t = 0; t < nt; ++t) if (!act[t] || !out[t]) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        int r = r0;
        if (type == 12) {
            alignas(64) float s0[MAXT], s1[MAXT];
            for (; r + 1 < r1; r += 2) {
                q4k_dot_2row((const block_q4_K*) (w + (size_t) r * row_bytes),
                             (const block_q4_K*) (w + (size_t) (r + 1) * row_bytes),
                             n / QK_K, act + t0, m, s0, s1);
                for (int t = 0; t < m; ++t) { out[t0 + t][r] = s0[t]; out[t0 + t][r + 1] = s1[t]; }
            }
        } else if (type == 14) {
            alignas(64) float s0[MAXT], s1[MAXT];
            for (; r + 1 < r1; r += 2) {
                q6k_dot_2row((const block_q6_K*) (w + (size_t) r * row_bytes),
                             (const block_q6_K*) (w + (size_t) (r + 1) * row_bytes),
                             n / QK_K, act + t0, m, s0, s1);
                for (int t = 0; t < m; ++t) { out[t0 + t][r] = s0[t]; out[t0 + t][r + 1] = s1[t]; }
            }
        }
        alignas(64) float s[MAXT];
        for (; r < r1; ++r) {
            dot_rows(type, w + (size_t) r * row_bytes, n, act + t0, m, s);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
        }
    }
}

}  // namespace strata::kernels::cpu

// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// dest: engine/src/kernels/cpu/fwht_quant_avx2.cpp

#include "fwht_quant_avx2.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <immintrin.h>
#endif

namespace strata::kernels::cpu::track10 {
namespace {

constexpr int kBlockK = 128;
constexpr float kInv127 = 1.0f / 127.0f;
constexpr uint32_t kExpMask = 0x7F800000u;

inline float bf16_to_f32_scalar(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline bool is_nonfinite_bits(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return (bits & kExpMask) == kExpMask;
}

inline int8_t quant_div_rne_scalar(float v, float sx) noexcept {
    // Matches _mm256_cvtps_epi32(_mm256_div_ps(v, sx)) round-to-nearest-even semantics.
    const float qf = std::nearbyint(v / sx);
    if (qf >= 127.0f) return 127;
    if (qf <= -127.0f) return -127;
    return static_cast<int8_t>(static_cast<int>(qf));
}

template <typename LoadFn>
void had_quant_act_v2_i8_scalar_impl(LoadFn load_fn, int M, int K, int fwht_block,
                                     const float* smooth_inv, const uint8_t* sign_u8,
                                     int8_t* q, float* s) {
    if (fwht_block != 0 && fwht_block != 128 && fwht_block != 256 && fwht_block != 512) {
        throw std::invalid_argument("had_quant_act_v2_i8: unsupported fwht_block");
    }
    if (K <= 0 || (K % kBlockK) != 0 || (fwht_block > 0 && (K % fwht_block) != 0)) {
        throw std::invalid_argument("had_quant_act_v2_i8: invalid K for fwht_block");
    }
    const int ngrp = K / kBlockK;

    if (fwht_block == 0) {
        float buf[kBlockK];
        for (int m = 0; m < M; ++m) {
            int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K);
            float* sr = s + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
            for (int g = 0; g < ngrp; ++g) {
                const int base = g * kBlockK;
                float amax = 0.0f;
                for (int i = 0; i < kBlockK; ++i) {
                    const float v = load_fn(m, base + i);
                    if (is_nonfinite_bits(v)) {
                        throw std::runtime_error("had_quant_act_v2_i8: non-finite input");
                    }
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                    buf[i] = v;
                }
                const float sx = amax * kInv127;
                if (sx == 0.0f) {
                    sr[g] = 0.0f;
                    std::memset(qr + base, 0, kBlockK);
                } else {
                    sr[g] = sx;
                    for (int i = 0; i < kBlockK; ++i) {
                        qr[base + i] = quant_div_rne_scalar(buf[i], sx);
                    }
                }
            }
        }
        return;
    }

    const float inv_sqrt_b = 1.0f / std::sqrt(static_cast<float>(fwht_block));
    const int nblk = K / fwht_block;
    const int grps_per_blk = fwht_block / kBlockK;
    float buf[512];
    for (int m = 0; m < M; ++m) {
        int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K);
        float* sr = s + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
        for (int blk = 0; blk < nblk; ++blk) {
            const int bbase = blk * fwht_block;
            for (int i = 0; i < fwht_block; ++i) {
                const int col = bbase + i;
                float v = load_fn(m, col);
                if (is_nonfinite_bits(v)) {
                    throw std::runtime_error("had_quant_act_v2_i8: non-finite input");
                }
                if (smooth_inv != nullptr) v *= smooth_inv[col];
                if (sign_u8 != nullptr && ((sign_u8[col >> 3] >> (col & 7)) & 1u) != 0u) {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &v, sizeof(bits));
                    bits ^= 0x80000000u;
                    std::memcpy(&v, &bits, sizeof(v));
                }
                buf[i] = v;
            }
            fwht_inplace_scalar(buf, fwht_block);
            for (int sg = 0; sg < grps_per_blk; ++sg) {
                const int g = blk * grps_per_blk + sg;
                const int off = sg * kBlockK;
                const int col0 = bbase + off;
                float amax = 0.0f;
                for (int i = 0; i < kBlockK; ++i) {
                    const float v = buf[off + i] * inv_sqrt_b;
                    if (is_nonfinite_bits(v)) {
                        throw std::runtime_error("had_quant_act_v2_i8: non-finite transform output");
                    }
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                    buf[off + i] = v;
                }
                const float sx = amax * kInv127;
                if (sx == 0.0f) {
                    sr[g] = 0.0f;
                    std::memset(qr + col0, 0, kBlockK);
                } else {
                    sr[g] = sx;
                    for (int i = 0; i < kBlockK; ++i) {
                        qr[col0 + i] = quant_div_rne_scalar(buf[off + i], sx);
                    }
                }
            }
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_T10_X86_SIMD 1
#define STRATA_T10_AVX2_FN __attribute__((target("avx2,fma")))
#elif defined(_MSC_VER) && defined(__AVX2__)
#define STRATA_T10_X86_SIMD 1
#define STRATA_T10_AVX2_FN
#else
#define STRATA_T10_X86_SIMD 0
#endif
#else
#define STRATA_T10_X86_SIMD 0
#endif

#if STRATA_T10_X86_SIMD

// Exact add/sub/mul FWHT-128 in 16 YMM registers (NO FMA).
STRATA_T10_AVX2_FN inline void fwht128_regs_avx2(__m256 v[16]) noexcept {
    // Stages 1, 2, 4 within each 8-float lane.
    for (int i = 0; i < 16; ++i) {
        __m256 x = v[i];
        __m256 sw = _mm256_permute_ps(x, 0xB1);
        x = _mm256_blend_ps(_mm256_add_ps(x, sw), _mm256_sub_ps(sw, x), 0xAA);
        sw = _mm256_permute_ps(x, 0x4E);
        x = _mm256_blend_ps(_mm256_add_ps(x, sw), _mm256_sub_ps(sw, x), 0xCC);
        sw = _mm256_permute2f128_ps(x, x, 0x01);
        v[i] = _mm256_blend_ps(_mm256_add_ps(x, sw), _mm256_sub_ps(sw, x), 0xF0);
    }
    // Stage 8
    for (int i = 0; i < 16; i += 2) {
        const __m256 a = v[i];
        const __m256 b = v[i + 1];
        v[i] = _mm256_add_ps(a, b);
        v[i + 1] = _mm256_sub_ps(a, b);
    }
    // Stage 16
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const __m256 a = v[i + j];
            const __m256 b = v[i + j + 2];
            v[i + j] = _mm256_add_ps(a, b);
            v[i + j + 2] = _mm256_sub_ps(a, b);
        }
    }
    // Stage 32
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const __m256 a = v[i + j];
            const __m256 b = v[i + j + 4];
            v[i + j] = _mm256_add_ps(a, b);
            v[i + j + 4] = _mm256_sub_ps(a, b);
        }
    }
    // Stage 64
    for (int j = 0; j < 8; ++j) {
        const __m256 a = v[j];
        const __m256 b = v[j + 8];
        v[j] = _mm256_add_ps(a, b);
        v[j + 8] = _mm256_sub_ps(a, b);
    }
}

STRATA_T10_AVX2_FN void fwht128_inplace_avx2(float* x) noexcept {
    __m256 v[16];
    for (int i = 0; i < 16; ++i) v[i] = _mm256_loadu_ps(x + static_cast<size_t>(i) * 8);
    fwht128_regs_avx2(v);
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(x + static_cast<size_t>(i) * 8, v[i]);
}

STRATA_T10_AVX2_FN void fwht_inplace_avx2(float* x, int B) noexcept {
    for (int base = 0; base < B; base += kBlockK) {
        fwht128_inplace_avx2(x + base);
    }
    for (int h = kBlockK; h < B; h <<= 1) {
        for (int i = 0; i < B; i += 2 * h) {
            for (int j = 0; j < h; j += 8) {
                const __m256 a = _mm256_loadu_ps(x + i + j);
                const __m256 b = _mm256_loadu_ps(x + i + j + h);
                _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(x + i + j + h, _mm256_sub_ps(a, b));
            }
        }
    }
}

STRATA_T10_AVX2_FN inline float hmax_ymm_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

STRATA_T10_AVX2_FN inline __m128i quant16_f32_div_to_i8_avx2(__m256 a, __m256 b, __m256 vsx) noexcept {
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    const __m256i qa = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_div_ps(a, vsx)), vmax), vmin);
    const __m256i qb = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_div_ps(b, vsx)), vmax), vmin);
    __m256i p16 = _mm256_packs_epi32(qa, qb);
    p16 = _mm256_permute4x64_epi64(p16, 0xD8);
    const __m256i p8 = _mm256_packs_epi16(p16, p16);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
}

template <bool BF16_IN>
STRATA_T10_AVX2_FN inline __m256 load8_f32_avx2(const void* xr, int col) noexcept {
    if constexpr (BF16_IN) {
        const auto* xp = static_cast<const uint16_t*>(xr) + col;
        return _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp))), 16));
    } else {
        return _mm256_loadu_ps(static_cast<const float*>(xr) + col);
    }
}

template <bool BF16_IN>
STRATA_T10_AVX2_FN void had_quant_act_v2_i8_avx2(const void* x, int64_t ldx, int M, int K, int fwht_block,
                                                 const float* smooth_inv, const uint8_t* sign_u8,
                                                 int8_t* q, float* s) {
    if (fwht_block != 0 && fwht_block != 128 && fwht_block != 256 && fwht_block != 512) {
        throw std::invalid_argument("had_quant_act_v2_i8: unsupported fwht_block");
    }
    if (K <= 0 || (K % kBlockK) != 0 || (fwht_block > 0 && (K % fwht_block) != 0)) {
        throw std::invalid_argument("had_quant_act_v2_i8: invalid K for fwht_block");
    }
    const int ngrp = K / kBlockK;
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vbits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const size_t row_bytes = static_cast<size_t>(ldx) * (BF16_IN ? sizeof(uint16_t) : sizeof(float));

    if (fwht_block == 0) {
        alignas(32) float buf[kBlockK];
        for (int m = 0; m < M; ++m) {
            const void* xr = static_cast<const uint8_t*>(x) + static_cast<size_t>(m) * row_bytes;
            int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K);
            float* sr = s + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
            for (int g = 0; g < ngrp; ++g) {
                const int base = g * kBlockK;
                __m256 am = _mm256_setzero_ps();
                __m256i nonfin = _mm256_setzero_si256();
                for (int i = 0; i < kBlockK; i += 8) {
                    const __m256 v = load8_f32_avx2<BF16_IN>(xr, base + i);
                    nonfin = _mm256_or_si256(
                        nonfin, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
                    am = _mm256_max_ps(am, _mm256_and_ps(v, abs_mask));
                    _mm256_store_ps(buf + i, v);
                }
                if (!_mm256_testz_si256(nonfin, nonfin)) {
                    throw std::runtime_error("had_quant_act_v2_i8: non-finite input");
                }
                const float sx = hmax_ymm_ps(am) * kInv127;
                if (sx == 0.0f) {
                    sr[g] = 0.0f;
                    std::memset(qr + base, 0, kBlockK);
                } else {
                    sr[g] = sx;
                    const __m256 vsx = _mm256_set1_ps(sx);
                    for (int i = 0; i < kBlockK; i += 16) {
                        _mm_storeu_si128(
                            reinterpret_cast<__m128i*>(qr + base + i),
                            quant16_f32_div_to_i8_avx2(_mm256_load_ps(buf + i), _mm256_load_ps(buf + i + 8), vsx));
                    }
                }
            }
        }
        return;
    }

    const float inv_sqrt_b = 1.0f / std::sqrt(static_cast<float>(fwht_block));
    const __m256 vinv_sqrt = _mm256_set1_ps(inv_sqrt_b);
    const int nblk = K / fwht_block;
    const int grps_per_blk = fwht_block / kBlockK;
    alignas(32) float buf[512];
    for (int m = 0; m < M; ++m) {
        const void* xr = static_cast<const uint8_t*>(x) + static_cast<size_t>(m) * row_bytes;
        int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K);
        float* sr = s + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
        for (int blk = 0; blk < nblk; ++blk) {
            const int bbase = blk * fwht_block;
            __m256i nonfin = _mm256_setzero_si256();
            for (int i = 0; i < fwht_block; i += 8) {
                const int col = bbase + i;
                __m256 v = load8_f32_avx2<BF16_IN>(xr, col);
                nonfin = _mm256_or_si256(
                    nonfin, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
                if (smooth_inv != nullptr) v = _mm256_mul_ps(v, _mm256_loadu_ps(smooth_inv + col));
                if (sign_u8 != nullptr) {
                    const uint8_t sb = sign_u8[col >> 3];
                    const __m256i sm = _mm256_slli_epi32(
                        _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>(sb)), vbits), vbits),
                        31);
                    v = _mm256_xor_ps(v, _mm256_castsi256_ps(sm));
                }
                _mm256_store_ps(buf + i, v);
            }
            if (!_mm256_testz_si256(nonfin, nonfin)) {
                throw std::runtime_error("had_quant_act_v2_i8: non-finite input");
            }
            fwht_inplace_avx2(buf, fwht_block);
            __m256i out_nonfin = _mm256_setzero_si256();
            for (int sg = 0; sg < grps_per_blk; ++sg) {
                const int g = blk * grps_per_blk + sg;
                const int off = sg * kBlockK;
                const int col0 = bbase + off;
                __m256 am = _mm256_setzero_ps();
                for (int i = 0; i < kBlockK; i += 8) {
                    const __m256 v = _mm256_mul_ps(_mm256_load_ps(buf + off + i), vinv_sqrt);
                    out_nonfin = _mm256_or_si256(
                        out_nonfin, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
                    am = _mm256_max_ps(am, _mm256_and_ps(v, abs_mask));
                    _mm256_store_ps(buf + off + i, v);
                }
                if (!_mm256_testz_si256(out_nonfin, out_nonfin)) {
                    throw std::runtime_error("had_quant_act_v2_i8: non-finite transform output");
                }
                const float sx = hmax_ymm_ps(am) * kInv127;
                if (sx == 0.0f) {
                    sr[g] = 0.0f;
                    std::memset(qr + col0, 0, kBlockK);
                } else {
                    sr[g] = sx;
                    const __m256 vsx = _mm256_set1_ps(sx);
                    for (int i = 0; i < kBlockK; i += 16) {
                        _mm_storeu_si128(
                            reinterpret_cast<__m128i*>(qr + col0 + i),
                            quant16_f32_div_to_i8_avx2(_mm256_load_ps(buf + off + i),
                                                       _mm256_load_ps(buf + off + i + 8), vsx));
                    }
                }
            }
        }
    }
}

#endif  // STRATA_T10_X86_SIMD

}  // namespace

bool cpu_avx2_ok() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
#elif defined(_MSC_VER)
    static const bool ok = []() -> bool {
        int info[4] = {0, 0, 0, 0};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuidex(info, 1, 0);
        const bool osxsave = (info[2] & (1 << 27)) != 0;
        const bool fma = (info[2] & (1 << 12)) != 0;
        if (!osxsave || !fma) return false;
        const unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6ull) != 0x6ull) return false;
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
    }();
    return ok;
#else
    return false;
#endif
#else
    return false;
#endif
}

void fwht_inplace_scalar(float* x, int B) noexcept {
    for (int h = 1; h < B; h <<= 1) {
        for (int i = 0; i < B; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
}

void fwht_inplace(float* x, int B) noexcept {
#if STRATA_T10_X86_SIMD
    if ((B == 128 || B == 256 || B == 512) && cpu_avx2_ok()) {
        fwht_inplace_avx2(x, B);
        return;
    }
#endif
    fwht_inplace_scalar(x, B);
}

void had_quant_act_v2_i8_scalar(const float* x, int64_t ldx, int M, int K, int fwht_block,
                                const float* smooth_inv, const uint8_t* sign_u8,
                                int8_t* q, float* s) {
    if (M <= 0) return;
    had_quant_act_v2_i8_scalar_impl(
        [x, ldx](int m, int col) noexcept -> float {
            return x[static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(col)];
        },
        M, K, fwht_block, smooth_inv, sign_u8, q, s);
}

void had_quant_act_v2_i8_bf16_scalar(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block,
                                     const float* smooth_inv, const uint8_t* sign_u8,
                                     int8_t* q, float* s) {
    if (M <= 0) return;
    had_quant_act_v2_i8_scalar_impl(
        [x, ldx](int m, int col) noexcept -> float {
            return bf16_to_f32_scalar(
                x[static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(col)]);
        },
        M, K, fwht_block, smooth_inv, sign_u8, q, s);
}

void had_quant_act_v2_i8(const float* x, int64_t ldx, int M, int K, int fwht_block,
                         const float* smooth_inv, const uint8_t* sign_u8,
                         int8_t* q, float* s) {
    if (M <= 0) return;
#if STRATA_T10_X86_SIMD
    if (cpu_avx2_ok()) {
        had_quant_act_v2_i8_avx2<false>(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s);
        return;
    }
#endif
    had_quant_act_v2_i8_scalar(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s);
}

void had_quant_act_v2_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block,
                              const float* smooth_inv, const uint8_t* sign_u8,
                              int8_t* q, float* s) {
    if (M <= 0) return;
#if STRATA_T10_X86_SIMD
    if (cpu_avx2_ok()) {
        had_quant_act_v2_i8_avx2<true>(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s);
        return;
    }
#endif
    had_quant_act_v2_i8_bf16_scalar(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s);
}

#if STRATA_T10_X86_SIMD
void fwht_inplace_avx2_direct(float* x, int B) noexcept {
    fwht_inplace_avx2(x, B);
}

void had_quant_act_v2_i8_avx2_direct(const float* x, int64_t ldx, int M, int K, int fwht_block,
                                     const float* smooth_inv, const uint8_t* sign_u8,
                                     int8_t* q, float* s) {
    if (M <= 0) return;
    had_quant_act_v2_i8_avx2<false>(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s);
}

void had_quant_act_v2_i8_bf16_avx2_direct(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block,
                                          const float* smooth_inv, const uint8_t* sign_u8,
                                          int8_t* q, float* s) {
    if (M <= 0) return;
    had_quant_act_v2_i8_avx2<true>(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s);
}
#endif

}  // namespace strata::kernels::cpu::track10

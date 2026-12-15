// src/kernels/cpu/kq_avx512.cpp - Unsloth UD-Q4_K_XL's expert rows (Q4_K gate/up, Q5_1 and Q8_0 down) for several tokens at
// once on AVX-512 VNNI, BIT-EXACT against the AVX2 contract's one-token dot (ggml-cpu's AVX2 branches, which the quant layer's
// Arith::Avx2 reproduces): the same rows kq_avx2.cpp gives, with the integer part of every block on vpdpbusd.
//
// What is the same as the AVX2 chain, token by token and block by block:
//   - the eight-lane float accumulator `acc` (fmadd of d * the block's eight integer lanes), ONE per token, blocks in order, and its
//     hsum last (ggml's hsum_float_8); for Q4_K the second, four-lane accumulator of the mins part and its hsum added last;
//   - the integer lane values.  They are exact integer sums (no saturation: a Q4_K pair of byte products is at most 15 * 128 * 2,
//     a Q5_1 pair 31 * 127 * 2, a Q8_0 pair 128 * 128 * 2 = 32768 - the same bound the AVX2 code's maddubs lives with), so any order of
//     adding them gives the same i32; here one vpdpbusd adds four consecutive byte products into a lane, exactly the four bytes
//     maddubs + madd add in ggml's AVX2 code, and Q4_K's per-32-value scale multiplies a lane's sum with vpdpwssd (the scale as the
//     low 16 bits of the i32, the high half zero, the lane's sum - at most 4 * 15 * 128 in magnitude - as its low 16 bits).
// What is different: the weights are decoded ONCE per row (a Q4_K block's nibbles and scales into 64-byte vectors, a Q5_1 block's
// five-bit values), not once per token, and the tokens of a tile run on them from the L1: ggml's dot decodes a block for every token.
//
// The caller checks cpu_avx512_ok() (F/BW/VL/DQ/VNNI/VBMI); native_expert.cpp checks the first use against the quant layer's dot.
#include "strata/kernels/cpu/kq_avx512.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/zen5_expert_fastpath.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>

namespace strata::kernels::cpu {
namespace {

constexpr int kTile = 6;     // tokens a tile of the row walk runs on the decoded row
constexpr int kMaxNbK = 16;  // Q4_K: blocks of 256 a decoded row may hold (n <= 4096); a longer row goes to the AVX2 kernel
constexpr int kMaxNb32 = 128;  // Q5_1 / Q8_0: blocks of 32 (n <= 4096)

// Opt-in Zen 5 prefetch & L2 tile blocking controls (default OFF -> Delta-KLD = 0).
// Evaluated dynamically once per top-level kernel call (never static-const cached) to honor runtime STRATA_* toggles.
// Wave 2 Lane 9: Zen 5 (Ryzen 7 9700X) AVX-512 DDR5 roofline prefetch & cache-line optimization.
// Default ON via lock-free std::atomic + std::strtol (zero static constructors, Delta-KLD = 0.0).
alignas(64) std::atomic<int> g_kq_zen5_roofline_opt{-1};
inline bool kq_zen5_roofline_opt_enabled() noexcept {
    const int cached = g_kq_zen5_roofline_opt.load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;
    const char* v = std::getenv("STRATA_ZEN5_ROOFLINE_OPT");
    int resolved = 1;
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end != v && *end == '\0') resolved = parsed != 0 ? 1 : 0;
    }
    g_kq_zen5_roofline_opt.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}

inline int kq_zen5_prefetch_mode() noexcept {
    if (strata::kernels::zen5_nta_prefetch_enabled()) return 1;
    if (strata::kernels::zen5_l2_tile_blocking_enabled()) return 2;
    return 0;
}
inline void kq_prefetch_opt(const void* p, int pf_mode) noexcept {
    if (pf_mode == 1) {
        strata::kernels::prefetch_nta(p);
    } else if (pf_mode == 2) {
        strata::kernels::prefetch_t0(p);
    }
}
inline void kq_prefetch_l2(const void* p) noexcept {
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T1);
}
inline void kq_prefetch_q8k_act(const block_q8_K* y_next, const block_q8_K* y_l2, bool roof) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(y_next->qs), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(y_next->qs + 128), _MM_HINT_T0);
    if (roof) {
        _mm_prefetch(reinterpret_cast<const char*>(y_next->qs + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(y_next->qs + 192), _MM_HINT_T0);
        if (y_l2 != nullptr) {
            kq_prefetch_l2(y_l2->qs);
            kq_prefetch_l2(y_l2->qs + 128);
        }
    }
}

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
// Convert two contiguous fp16 values in one F16C instruction (bit-exact with two half_at calls).
inline void half2_at(const void* block, float& f0, float& f1) {
    uint32_t u32;
    std::memcpy(&u32, block, 4);
    const __m128 v = _mm_cvtph_ps(_mm_cvtsi32_si128((int) u32));
    f0 = _mm_cvtss_f32(v);
    f1 = _mm_cvtss_f32(_mm_movehdup_ps(v));
}
// ggml's hsum_float_4 / hsum_float_8 (ggml-cpu/arch/x86/quants.c), verbatim
inline float hsum_float_4(__m128 res) {
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
inline float hsum_float_8(const __m256 x) {
    return hsum_float_4(_mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x)));
}

template <typename Fn>
inline void dispatch_tile(int k, Fn&& fn) {
    switch (k) {
        case 1: fn.template operator()<1>(); break;
        case 2: fn.template operator()<2>(); break;
        case 3: fn.template operator()<3>(); break;
        case 4: fn.template operator()<4>(); break;
        case 5: fn.template operator()<5>(); break;
        default: fn.template operator()<6>(); break;
    }
}
inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    return _mm256_and_si256(_mm256_set1_epi8(0xF), bytes);
}

// ---- Q4_K x Q8_K.  A decoded block: the four 64-byte weight vectors (low nibbles of 32 bytes | high nibbles of the same 32 bytes, so a
// vector lines up with 64 consecutive activation bytes), the four scale vectors (lanes 0-7 the scale of the low 32 values, lanes 8-15 the
// high 32's), the eight mins as i16, d and dmin.
struct alignas(64) Q4KExp {
    __m512i w[4];
    __m512i s[4];
    __m128i mins;
    float xd, xdmin;
};

inline void q4k_expand(const block_q4_K* x, int nb, Q4KExp* e, int pf_mode) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m512i m4_512 = _mm512_set1_epi8(0xF);
    const int m = pf_mode != 0 ? pf_mode : 2;
    const bool roof = kq_zen5_roofline_opt_enabled();
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const uint8_t* px = reinterpret_cast<const uint8_t*>(&x[i + 2]);
            kq_prefetch_opt(px, m);
            kq_prefetch_opt(px + 64, m);
            if (roof) kq_prefetch_opt(px + 128, m);
        }
        if (roof && pf_mode != 1 && i + 4 < nb) {
            const uint8_t* px_l2 = reinterpret_cast<const uint8_t*>(&x[i + 4]);
            kq_prefetch_l2(px_l2);
            kq_prefetch_l2(px_l2 + 64);
            kq_prefetch_l2(px_l2 + 128);
        }
        half2_at(&x[i], e[i].xd, e[i].xdmin);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        uint8_t sc[16];
        std::memcpy(sc, utmp, 16);
        e[i].mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
        for (int j = 0; j < 4; ++j) {
            e[i].s[j] = _mm512_mask_set1_epi32(_mm512_set1_epi32(sc[2 * j]), 0xFF00u, sc[2 * j + 1]);
            const __m256i q4bits = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));
            e[i].w[j] = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(q4bits), _mm256_srli_epi16(q4bits, 4), 1), m4_512);
        }
    }
}

template <int NT>
inline void q4k_tile(const Q4KExp* e, int nb, const void* const* act, const __m128i* q8s_all, float* res) {
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const Q4KExp& b = e[i];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            if (i + 1 < nb) {
                kq_prefetch_q8k_act(y + 1, (i + 2 < nb) ? (y + 2) : nullptr, kq_zen5_roofline_opt_enabled());
            }
            const float d = y->d * b.xd;
            const float dmin = -y->d * b.xdmin;
            const __m128i q8s = q8s_all[(size_t) t * (size_t) nb + (size_t) i];   // ggml's hadd of the 16 bsums, once a call (q8s_prep)
            const __m128i prod = _mm_madd_epi16(b.mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            __m512i s0 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_dpbusd_epi32(zero, b.w[0], y0));
            __m512i s1 = _mm512_dpwssd_epi32(zero, b.s[1], _mm512_dpbusd_epi32(zero, b.w[1], y1));
            s0 = _mm512_dpwssd_epi32(s0, b.s[2], _mm512_dpbusd_epi32(zero, b.w[2], y2));
            s1 = _mm512_dpwssd_epi32(s1, b.s[3], _mm512_dpbusd_epi32(zero, b.w[3], y3));
            const __m512i a16 = _mm512_add_epi32(s0, s1);
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(a16), _mm512_extracti64x4_epi64(a16, 1));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + hsum_float_4(acc_m[t]);
}

inline void q4k_tile_n(int k, const Q4KExp* e, int nb, const void* const* act, const __m128i* q8s, float* res) {
    dispatch_tile(k, [&]<int NT>() { q4k_tile<NT>(e, nb, act, q8s, res); });
}

// Zen 5 2-row Q4_K activation reuse: loads each 256B Q8_K superblock (y0..y3) and q8s once into ZMM/XMM registers
// and feeds two independent vpdpbusd/vpdpwssd/vfmadd231ps chains (bit-exact with two q4k_tile calls).
template <int NT>
inline void q4k_tile_2row(const Q4KExp* e0, const Q4KExp* e1, int nb, const void* const* act,
                          const __m128i* q8s_all, float* res0, float* res1) {
    __m256 acc0[NT], acc1[NT];
    __m128 acc_m0[NT], acc_m1[NT];
    for (int t = 0; t < NT; ++t) {
        acc0[t] = acc1[t] = _mm256_setzero_ps();
        acc_m0[t] = acc_m1[t] = _mm_setzero_ps();
    }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const Q4KExp& b0 = e0[i];
        const Q4KExp& b1 = e1[i];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            if (i + 1 < nb) {
                kq_prefetch_q8k_act(y + 1, (i + 2 < nb) ? (y + 2) : nullptr, kq_zen5_roofline_opt_enabled());
            }
            const float yd = y->d;
            const __m128i q8s = q8s_all[(size_t) t * (size_t) nb + (size_t) i];
            acc_m0[t] = _mm_fmadd_ps(_mm_set1_ps(-yd * b0.xdmin), _mm_cvtepi32_ps(_mm_madd_epi16(b0.mins, q8s)), acc_m0[t]);
            acc_m1[t] = _mm_fmadd_ps(_mm_set1_ps(-yd * b1.xdmin), _mm_cvtepi32_ps(_mm_madd_epi16(b1.mins, q8s)), acc_m1[t]);
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            __m512i a0_0 = _mm512_dpwssd_epi32(zero, b0.s[0], _mm512_dpbusd_epi32(zero, b0.w[0], y0));
            __m512i a1_0 = _mm512_dpwssd_epi32(zero, b1.s[0], _mm512_dpbusd_epi32(zero, b1.w[0], y0));
            __m512i a0_1 = _mm512_dpwssd_epi32(zero, b0.s[1], _mm512_dpbusd_epi32(zero, b0.w[1], y1));
            __m512i a1_1 = _mm512_dpwssd_epi32(zero, b1.s[1], _mm512_dpbusd_epi32(zero, b1.w[1], y1));
            a0_0 = _mm512_dpwssd_epi32(a0_0, b0.s[2], _mm512_dpbusd_epi32(zero, b0.w[2], y2));
            a1_0 = _mm512_dpwssd_epi32(a1_0, b1.s[2], _mm512_dpbusd_epi32(zero, b1.w[2], y2));
            a0_1 = _mm512_dpwssd_epi32(a0_1, b0.s[3], _mm512_dpbusd_epi32(zero, b0.w[3], y3));
            a1_1 = _mm512_dpwssd_epi32(a1_1, b1.s[3], _mm512_dpbusd_epi32(zero, b1.w[3], y3));
            const __m512i a0 = _mm512_add_epi32(a0_0, a0_1);
            const __m512i a1 = _mm512_add_epi32(a1_0, a1_1);
            const __m256i sumi0 = _mm256_add_epi32(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
            const __m256i sumi1 = _mm256_add_epi32(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * b0.xd), _mm256_cvtepi32_ps(sumi0), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * b1.xd), _mm256_cvtepi32_ps(sumi1), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = hsum_float_8(acc0[t]) + hsum_float_4(acc_m0[t]);
        res1[t] = hsum_float_8(acc1[t]) + hsum_float_4(acc_m1[t]);
    }
}

inline void q4k_tile_2row_n(int k, const Q4KExp* e0, const Q4KExp* e1, int nb, const void* const* act,
                            const __m128i* q8s, float* res0, float* res1) {
    dispatch_tile(k, [&]<int NT>() { q4k_tile_2row<NT>(e0, e1, nb, act, q8s, res0, res1); });
}


// ---- Q6_K x Q8_K (bit-exact with dot_q6_K_q8_K_zmm / dot_q6_K_q8_K_opt / ggml AVX2).
alignas(64) static constexpr uint16_t kQ6kScalePermW[4][32] = {
    { 0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,  2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3},
    { 4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,  6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7},
    { 8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9, 10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11},
    {12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13, 14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15},
};

struct alignas(64) Q6KExp {
    __m512i q[4];
    __m512i sc[4];
    __m256i sc16;
    float xd;
};

inline void q6k_expand(const block_q6_K* x, int nb, Q6KExp* e, int pf_mode) {
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m512i m48 = _mm512_set1_epi8(0x30);
    const __m512i sp0 = _mm512_load_si512((const void*) kQ6kScalePermW[0]);
    const __m512i sp1 = _mm512_load_si512((const void*) kQ6kScalePermW[1]);
    const __m512i sp2 = _mm512_load_si512((const void*) kQ6kScalePermW[2]);
    const __m512i sp3 = _mm512_load_si512((const void*) kQ6kScalePermW[3]);
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const int m = pf_mode != 0 ? pf_mode : 2;
            const uint8_t* px = reinterpret_cast<const uint8_t*>(&x[i + 2]);
            kq_prefetch_opt(px, m);
            kq_prefetch_opt(px + 64, m);
            kq_prefetch_opt(px + 128, m);
            kq_prefetch_opt(px + 192, m);
        }
        if (pf_mode != 1 && i + 4 < nb && kq_zen5_roofline_opt_enabled()) {
            const uint8_t* px_l2 = reinterpret_cast<const uint8_t*>(&x[i + 4]);
            kq_prefetch_l2(px_l2);
            kq_prefetch_l2(px_l2 + 64);
            kq_prefetch_l2(px_l2 + 128);
            kq_prefetch_l2(px_l2 + 192);
        }
        e[i].xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        const __m256i sc16 = _mm256_cvtepi8_epi16(scales);
        e[i].sc16 = sc16;
        const __m512i sc_zmm = _mm512_castsi256_si512(sc16);
        e[i].sc[0] = _mm512_permutexvar_epi16(sp0, sc_zmm);
        e[i].sc[1] = _mm512_permutexvar_epi16(sp1, sc_zmm);
        e[i].sc[2] = _mm512_permutexvar_epi16(sp2, sc_zmm);
        e[i].sc[3] = _mm512_permutexvar_epi16(sp3, sc_zmm);
        for (int j = 0; j < 2; ++j) {
            const __m512i ql = _mm512_loadu_si512((const void*) (x[i].ql + 64 * j));
            const __m256i qh = _mm256_loadu_si256((const __m256i*) (x[i].qh + 32 * j));
            const __m512i qh01 = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(qh, 4)), _mm256_slli_epi16(qh, 2), 1), m48);
            const __m512i qh23 = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(qh), _mm256_srli_epi16(qh, 2), 1), m48);
            e[i].q[2 * j + 0] = _mm512_ternarylogic_epi32(ql, m15, qh01, 0xEA);
            e[i].q[2 * j + 1] = _mm512_ternarylogic_epi32(_mm512_srli_epi16(ql, 4), m15, qh23, 0xEA);
        }
    }
}

template <int NT>
inline void q6k_tile(const Q6KExp* e, int nb, const void* const* act, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const Q6KExp& b = e[i];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            if (i + 1 < nb) {
                kq_prefetch_q8k_act(y + 1, (i + 2 < nb) ? (y + 2) : nullptr, kq_zen5_roofline_opt_enabled());
            }
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, b.sc16), 5);
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            __m512i s0 = _mm512_dpwssd_epi32(zero, b.sc[0], _mm512_maddubs_epi16(b.q[0], y0));
            __m512i s1 = _mm512_dpwssd_epi32(zero, b.sc[1], _mm512_maddubs_epi16(b.q[1], y1));
            s0 = _mm512_dpwssd_epi32(s0, b.sc[2], _mm512_maddubs_epi16(b.q[2], y2));
            s1 = _mm512_dpwssd_epi32(s1, b.sc[3], _mm512_maddubs_epi16(b.q[3], y3));
            const __m512i s = _mm512_add_epi32(s0, s1);
            const __m256i sumi = _mm256_sub_epi32(
                _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1)), q8sclsub);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(y->d * b.xd), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

inline void q6k_tile_n(int k, const Q6KExp* e, int nb, const void* const* act, float* res) {
    dispatch_tile(k, [&]<int NT>() { q6k_tile<NT>(e, nb, act, res); });
}

// Zen 5 2-row Q6_K activation reuse: loads each 256B Q8_K superblock (y0..y3 + bsums) once for two rows,
// bit-exact with two independent q6k_tile calls and dot_q6_K_q8_K_zmm.
template <int NT>
inline void q6k_tile_2row(const Q6KExp* e0, const Q6KExp* e1, int nb, const void* const* act,
                          float* res0, float* res1) {
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) acc0[t] = acc1[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const Q6KExp& b0 = e0[i];
        const Q6KExp& b1 = e1[i];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            if (i + 1 < nb) {
                kq_prefetch_q8k_act(y + 1, (i + 2 < nb) ? (y + 2) : nullptr, kq_zen5_roofline_opt_enabled());
            }
            const float yd = y->d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i sub0 = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, b0.sc16), 5);
            const __m256i sub1 = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, b1.sc16), 5);
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            __m512i a0_0 = _mm512_dpwssd_epi32(zero, b0.sc[0], _mm512_maddubs_epi16(b0.q[0], y0));
            __m512i a1_0 = _mm512_dpwssd_epi32(zero, b1.sc[0], _mm512_maddubs_epi16(b1.q[0], y0));
            __m512i a0_1 = _mm512_dpwssd_epi32(zero, b0.sc[1], _mm512_maddubs_epi16(b0.q[1], y1));
            __m512i a1_1 = _mm512_dpwssd_epi32(zero, b1.sc[1], _mm512_maddubs_epi16(b1.q[1], y1));
            a0_0 = _mm512_dpwssd_epi32(a0_0, b0.sc[2], _mm512_maddubs_epi16(b0.q[2], y2));
            a1_0 = _mm512_dpwssd_epi32(a1_0, b1.sc[2], _mm512_maddubs_epi16(b1.q[2], y2));
            a0_1 = _mm512_dpwssd_epi32(a0_1, b0.sc[3], _mm512_maddubs_epi16(b0.q[3], y3));
            a1_1 = _mm512_dpwssd_epi32(a1_1, b1.sc[3], _mm512_maddubs_epi16(b1.q[3], y3));
            const __m512i s0 = _mm512_add_epi32(a0_0, a0_1);
            const __m512i s1 = _mm512_add_epi32(a1_0, a1_1);
            const __m256i sumi0 = _mm256_sub_epi32(
                _mm256_add_epi32(_mm512_castsi512_si256(s0), _mm512_extracti64x4_epi64(s0, 1)), sub0);
            const __m256i sumi1 = _mm256_sub_epi32(
                _mm256_add_epi32(_mm512_castsi512_si256(s1), _mm512_extracti64x4_epi64(s1, 1)), sub1);
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * b0.xd), _mm256_cvtepi32_ps(sumi0), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * b1.xd), _mm256_cvtepi32_ps(sumi1), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = hsum_float_8(acc0[t]);
        res1[t] = hsum_float_8(acc1[t]);
    }
}

inline void q6k_tile_2row_n(int k, const Q6KExp* e0, const Q6KExp* e1, int nb, const void* const* act,
                            float* res0, float* res1) {
    dispatch_tile(k, [&]<int NT>() { q6k_tile_2row<NT>(e0, e1, nb, act, res0, res1); });
}

// ---- Q5_1 x Q8_1: ggml's AVX2 dot per token with the integer lanes from vpdpbusd (256-bit: a block's 32 values are one vector)
struct alignas(64) Q51Exp {
    __m256i qx;
    float dx, xm;
};

inline void q51_expand(const block_q5_1* x, int nb, Q51Exp* e, int pf_mode) {
    const int m = pf_mode != 0 ? pf_mode : 2;
    const bool roof = kq_zen5_roofline_opt_enabled();
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) kq_prefetch_opt(&x[ib + 4], m);
        if (roof && pf_mode != 1 && ib + 16 < nb) kq_prefetch_l2(&x[ib + 16]);
        half2_at(&x[ib], e[ib].dx, e[ib].xm);
        const __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        uint32_t qh32;
        std::memcpy(&qh32, x[ib].qh, sizeof(uint32_t));
        const __m256i bxhi = _mm256_maskz_set1_epi8((__mmask32) qh32, 0x10);
        e[ib].qx = _mm256_or_si256(qx, bxhi);
    }
}

template <int NT>
inline void q51_tile(const Q51Exp* e, int nb, const void* const* act, const float* yt, float* res) {
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        const float dx = e[ib].dx;
        const float xm = e[ib].xm;
        const __m256i qx = e[ib].qx;
        for (int t = 0; t < NT; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            if (ib + 4 < nb) _mm_prefetch((const char*) (y + 4), _MM_HINT_T0);
            const float* yv = yt + 2 * ((size_t) t * (size_t) nb + (size_t) ib);   // d and s of the activation block, converted once a call (q51_prep)
            summs[t] += xm * yv[1];
            const __m256 d = _mm256_set1_ps(dx * yv[0]);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, qx, qy));
            acc[t] = _mm256_fmadd_ps(q, d, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

inline void q51_tile_n(int k, const Q51Exp* e, int nb, const void* const* act, const float* yt, float* res) {
    dispatch_tile(k, [&]<int NT>() { q51_tile<NT>(e, nb, act, yt, res); });
}

template <int NT>
inline void q51_tile_2row(const Q51Exp* e0, const Q51Exp* e1, int nb, const void* const* act,
                          const float* yt, float* res0, float* res1) {
    __m256 acc0[NT], acc1[NT];
    float summs0[NT], summs1[NT];
    for (int t = 0; t < NT; ++t) {
        acc0[t] = acc1[t] = _mm256_setzero_ps();
        summs0[t] = summs1[t] = 0.0f;
    }
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        const float dx0 = e0[ib].dx, dx1 = e1[ib].dx;
        const float xm0 = e0[ib].xm, xm1 = e1[ib].xm;
        const __m256i qx0 = e0[ib].qx, qx1 = e1[ib].qx;
        for (int t = 0; t < NT; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            if (ib + 4 < nb) _mm_prefetch((const char*) (y + 4), _MM_HINT_T0);
            const float* yv = yt + 2 * ((size_t) t * (size_t) nb + (size_t) ib);
            summs0[t] += xm0 * yv[1];
            summs1[t] += xm1 * yv[1];
            const float dy = yv[0];
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q0 = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, qx0, qy));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, qx1, qy));
            acc0[t] = _mm256_fmadd_ps(q0, _mm256_set1_ps(dx0 * dy), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(q1, _mm256_set1_ps(dx1 * dy), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = hsum_float_8(acc0[t]) + summs0[t];
        res1[t] = hsum_float_8(acc1[t]) + summs1[t];
    }
}

inline void q51_tile_2row_n(int k, const Q51Exp* e0, const Q51Exp* e1, int nb, const void* const* act,
                            const float* yt, float* res0, float* res1) {
    dispatch_tile(k, [&]<int NT>() { q51_tile_2row<NT>(e0, e1, nb, act, yt, res0, res1); });
}

// ---- Q8_0 x Q8_0
struct alignas(64) Q80Exp {
    __m256i qx, ax;
    float xd;
};

inline void q80_expand(const block_q8_0* x, int nb, Q80Exp* e, int pf_mode) {
    const int m = pf_mode != 0 ? pf_mode : 2;
    const bool roof = kq_zen5_roofline_opt_enabled();
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) kq_prefetch_opt(&x[ib + 4], m);
        if (roof && pf_mode != 1 && ib + 16 < nb) kq_prefetch_l2(&x[ib + 16]);
        e[ib].xd = h2f(x[ib].d);
        e[ib].qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        e[ib].ax = _mm256_sign_epi8(e[ib].qx, e[ib].qx);
    }
}

template <int NT>
inline void q80_tile(const Q80Exp* e, int nb, const void* const* act, const float* yd, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = e[ib].xd;
        const __m256i qx = e[ib].qx, ax = e[ib].ax;
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            if (ib + 4 < nb) _mm_prefetch((const char*) (y + 4), _MM_HINT_T0);
            const __m256 d = _mm256_set1_ps(xd * yd[(size_t) t * (size_t) nb + (size_t) ib]);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, ax, sy));
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

inline void q80_tile_n(int k, const Q80Exp* e, int nb, const void* const* act, const float* yd, float* res) {
    dispatch_tile(k, [&]<int NT>() { q80_tile<NT>(e, nb, act, yd, res); });
}

template <int NT>
inline void q80_tile_2row(const Q80Exp* e0, const Q80Exp* e1, int nb, const void* const* act,
                          const float* yd, float* res0, float* res1) {
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) acc0[t] = acc1[t] = _mm256_setzero_ps();
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd0 = e0[ib].xd, xd1 = e1[ib].xd;
        const __m256i qx0 = e0[ib].qx, ax0 = e0[ib].ax;
        const __m256i qx1 = e1[ib].qx, ax1 = e1[ib].ax;
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            if (ib + 4 < nb) _mm_prefetch((const char*) (y + 4), _MM_HINT_T0);
            const float dy = yd[(size_t) t * (size_t) nb + (size_t) ib];
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q0 = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, ax0, _mm256_sign_epi8(qy, qx0)));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, ax1, _mm256_sign_epi8(qy, qx1)));
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd0 * dy), q0, acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd1 * dy), q1, acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = hsum_float_8(acc0[t]);
        res1[t] = hsum_float_8(acc1[t]);
    }
}

inline void q80_tile_2row_n(int k, const Q80Exp* e0, const Q80Exp* e1, int nb, const void* const* act,
                            const float* yd, float* res0, float* res1) {
    dispatch_tile(k, [&]<int NT>() { q80_tile_2row<NT>(e0, e1, nb, act, yd, res0, res1); });
}

// The part of a Q4_K token's mins term that does not depend on the row: ggml's hadd of a block's 16 bsums (eight 32-value sums), once a call for every token and block (q8s[t * nb + i]),
// not once a row.  A call of up to 8 tokens and 32 blocks keeps them on the stack.
struct AlignedScratch {
    void* data = nullptr;
    size_t cap_bytes = 0;
    AlignedScratch() = default;
    AlignedScratch(const AlignedScratch&) = delete;
    AlignedScratch& operator=(const AlignedScratch&) = delete;
    ~AlignedScratch() {
        if (data) ::operator delete(data, std::align_val_t{64});
    }
    void* get_bytes(size_t need_bytes) {
        if (need_bytes == 0) return data;
        if (need_bytes > cap_bytes) {
            if (data) {
                ::operator delete(data, std::align_val_t{64});
                data = nullptr;
                cap_bytes = 0;
            }
            data = ::operator new(need_bytes, std::align_val_t{64});
            cap_bytes = need_bytes;
        }
        return data;
    }
};

constexpr size_t kQ8sStack = 256;
inline void q8s_prep(const void* const* act, int nt, int nb, __m128i* q8s) {
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < nb; ++i) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            q8s[(size_t) t * (size_t) nb + (size_t) i] = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        }
}

// The same for the Q8_1 / Q8_0 activation blocks of the down rows: their fp16 scales (d, and s of Q8_1) as floats, once a call (the conversion is exact: any order gives the bits).
constexpr size_t kYStack = 1024;
inline void q51_prep(const void* const* act, int nt, int nb, float* yt) {
    for (int t = 0; t < nt; ++t)
        for (int ib = 0; ib < nb; ++ib) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            float* dst = yt + 2 * ((size_t) t * (size_t) nb + (size_t) ib);
            half2_at(y, dst[0], dst[1]);
        }
}
inline void q80_prep(const void* const* act, int nt, int nb, float* yd) {
    for (int t = 0; t < nt; ++t)
        for (int ib = 0; ib < nb; ++ib) yd[(size_t) t * (size_t) nb + (size_t) ib] = h2f(((const block_q8_0*) act[t] + ib)->d);
}

}  // namespace

// (kq512_supported is native_expert.cpp's, next to kq256_supported: an answer that is only a comparison must not come from a wide-ISA file, #795)

void kq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (!blob || !act || !ff || nt <= 0 || n <= 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    const int nb = n / QK_K;
    if ((type != 12 && type != 14) || nb <= 0 || nb > kMaxNbK) {
        kq256_gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
        return;
    }
    const int pf_mode = kq_zen5_prefetch_mode();
    if (type == 14) {
        Q6KExp eg[kMaxNbK], eu[kMaxNbK];
        for (int r = r0; r < r1; ++r) {
            if (r + 1 < r1) {
                const int m = pf_mode != 0 ? pf_mode : 2;
                kq_prefetch_opt(blob + (size_t) (r + 1) * gu_row, m);
                kq_prefetch_opt(blob + up_off + (size_t) (r + 1) * gu_row, m);
            }
            q6k_expand((const block_q6_K*) (blob + (size_t) r * gu_row), nb, eg, pf_mode);
            q6k_expand((const block_q6_K*) (blob + up_off + (size_t) r * gu_row), nb, eu, pf_mode);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                alignas(64) float g[kTile], u[kTile];
                q6k_tile_2row_n(k, eg, eu, nb, act + t0, g, u);
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        return;
    }
    Q4KExp eg[kMaxNbK], eu[kMaxNbK];
    alignas(64) __m128i q8s_stack[kQ8sStack];
    thread_local AlignedScratch q8s_tls;
    const size_t need = (size_t) nt * (size_t) nb;
    __m128i* q8s = need <= kQ8sStack ? q8s_stack : static_cast<__m128i*>(q8s_tls.get_bytes(need * sizeof(__m128i)));
    q8s_prep(act, nt, nb, q8s);
    for (int r = r0; r < r1; ++r) {
        if (r + 1 < r1) {
            const int m = pf_mode != 0 ? pf_mode : 2;
            kq_prefetch_opt(blob + (size_t) (r + 1) * gu_row, m);
            kq_prefetch_opt(blob + up_off + (size_t) (r + 1) * gu_row, m);
        }
        q4k_expand((const block_q4_K*) (blob + (size_t) r * gu_row), nb, eg, pf_mode);
        q4k_expand((const block_q4_K*) (blob + up_off + (size_t) r * gu_row), nb, eu, pf_mode);
        for (int t0 = 0; t0 < nt; t0 += kTile) {
            const int k = nt - t0 < kTile ? nt - t0 : kTile;
            float g[kTile], u[kTile];
            q4k_tile_2row_n(k, eg, eu, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, g, u);
            // native_gu_rows' own SwiGLU expression: the same bits as the per-token path
            for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

void kq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (!w || !act || !out || nt <= 0 || n <= 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    if (type == 14) {
        const int nb = n / QK_K;
        if (nb <= 0 || nb > kMaxNbK) { kq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1); return; }
        Q6KExp e0[kMaxNbK], e1[kMaxNbK];
        const int pf_mode = kq_zen5_prefetch_mode();
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            if (r + 2 < r1) {
                const int m = pf_mode != 0 ? pf_mode : 2;
                kq_prefetch_opt(w + (size_t) (r + 2) * row_bytes, m);
                if (r + 3 < r1) kq_prefetch_opt(w + (size_t) (r + 3) * row_bytes, m);
            }
            q6k_expand((const block_q6_K*) (w + (size_t) r * row_bytes), nb, e0, pf_mode);
            q6k_expand((const block_q6_K*) (w + (size_t) (r + 1) * row_bytes), nb, e1, pf_mode);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                alignas(64) float s0[kTile], s1[kTile];
                q6k_tile_2row_n(k, e0, e1, nb, act + t0, s0, s1);
                for (int t = 0; t < k; ++t) { out[t0 + t][r] = s0[t]; out[t0 + t][r + 1] = s1[t]; }
            }
        }
        for (; r < r1; ++r) {
            q6k_expand((const block_q6_K*) (w + (size_t) r * row_bytes), nb, e0, pf_mode);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                alignas(64) float s[kTile];
                q6k_tile_n(k, e0, nb, act + t0, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        return;
    }
    if (type == 12) {
        const int nb = n / QK_K;
        if (nb <= 0 || nb > kMaxNbK) { kq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1); return; }
        Q4KExp e0[kMaxNbK], e1[kMaxNbK];
        alignas(64) __m128i q8s_stack[kQ8sStack];
        thread_local AlignedScratch q8s_tls;
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : static_cast<__m128i*>(q8s_tls.get_bytes(need * sizeof(__m128i)));
        q8s_prep(act, nt, nb, q8s);
        const int pf_mode = kq_zen5_prefetch_mode();
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            if (r + 2 < r1) {
                const int m = pf_mode != 0 ? pf_mode : 2;
                kq_prefetch_opt(w + (size_t) (r + 2) * row_bytes, m);
                if (r + 3 < r1) kq_prefetch_opt(w + (size_t) (r + 3) * row_bytes, m);
            }
            q4k_expand((const block_q4_K*) (w + (size_t) r * row_bytes), nb, e0, pf_mode);
            q4k_expand((const block_q4_K*) (w + (size_t) (r + 1) * row_bytes), nb, e1, pf_mode);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                alignas(64) float s0[kTile], s1[kTile];
                q4k_tile_2row_n(k, e0, e1, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, s0, s1);
                for (int t = 0; t < k; ++t) { out[t0 + t][r] = s0[t]; out[t0 + t][r + 1] = s1[t]; }
            }
        }
        for (; r < r1; ++r) {
            q4k_expand((const block_q4_K*) (w + (size_t) r * row_bytes), nb, e0, pf_mode);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                alignas(64) float s[kTile];
                q4k_tile_n(k, e0, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        return;
    }
    const int nb = n / 32;
    if ((type != 7 && type != 8) || nb <= 0 || nb > kMaxNb32) {
        kq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
        return;
    }
    const int pf_mode = kq_zen5_prefetch_mode();
    if (type == 7) {
        Q51Exp e0[kMaxNb32], e1[kMaxNb32];
        alignas(64) float yt_stack[kYStack];
        thread_local AlignedScratch yt_tls;
        const size_t need = 2 * (size_t) nt * (size_t) nb;
        float* yt = need <= kYStack ? yt_stack : static_cast<float*>(yt_tls.get_bytes(need * sizeof(float)));
        q51_prep(act, nt, nb, yt);
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            if (r + 2 < r1) {
                const int m = pf_mode != 0 ? pf_mode : 2;
                kq_prefetch_opt(w + (size_t) (r + 2) * row_bytes, m);
                if (r + 3 < r1) kq_prefetch_opt(w + (size_t) (r + 3) * row_bytes, m);
            }
            q51_expand((const block_q5_1*) (w + (size_t) r * row_bytes), nb, e0, pf_mode);
            q51_expand((const block_q5_1*) (w + (size_t) (r + 1) * row_bytes), nb, e1, pf_mode);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                alignas(64) float s0[kTile], s1[kTile];
                q51_tile_2row_n(k, e0, e1, nb, act + t0, yt + 2 * (size_t) t0 * (size_t) nb, s0, s1);
                for (int t = 0; t < k; ++t) { out[t0 + t][r] = s0[t]; out[t0 + t][r + 1] = s1[t]; }
            }
        }
        for (; r < r1; ++r) {
            q51_expand((const block_q5_1*) (w + (size_t) r * row_bytes), nb, e0, pf_mode);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                alignas(64) float s[kTile];
                q51_tile_n(k, e0, nb, act + t0, yt + 2 * (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
    } else {
        Q80Exp e0[kMaxNb32], e1[kMaxNb32];
        alignas(64) float yd_stack[kYStack];
        thread_local AlignedScratch yd_tls;
        const size_t need = (size_t) nt * (size_t) nb;
        float* yd = need <= kYStack ? yd_stack : static_cast<float*>(yd_tls.get_bytes(need * sizeof(float)));
        q80_prep(act, nt, nb, yd);
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            if (r + 2 < r1) {
                const int m = pf_mode != 0 ? pf_mode : 2;
                kq_prefetch_opt(w + (size_t) (r + 2) * row_bytes, m);
                if (r + 3 < r1) kq_prefetch_opt(w + (size_t) (r + 3) * row_bytes, m);
            }
            q80_expand((const block_q8_0*) (w + (size_t) r * row_bytes), nb, e0, pf_mode);
            q80_expand((const block_q8_0*) (w + (size_t) (r + 1) * row_bytes), nb, e1, pf_mode);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                alignas(64) float s0[kTile], s1[kTile];
                q80_tile_2row_n(k, e0, e1, nb, act + t0, yd + (size_t) t0 * (size_t) nb, s0, s1);
                for (int t = 0; t < k; ++t) { out[t0 + t][r] = s0[t]; out[t0 + t][r + 1] = s1[t]; }
            }
        }
        for (; r < r1; ++r) {
            q80_expand((const block_q8_0*) (w + (size_t) r * row_bytes), nb, e0, pf_mode);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                alignas(64) float s[kTile];
                q80_tile_n(k, e0, nb, act + t0, yd + (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
    }
}

}  // namespace strata::kernels::cpu
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic pop
#endif

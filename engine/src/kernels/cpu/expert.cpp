// src/kernels/cpu/expert.cpp - P2.S3: the Q2_0 expert kernel, promoted from bench/micro/cpu_s2.cpp.
//
// The body is the validated kernel, moved rather than rewritten: it carries the P0.T2 parity result
// (rel 1.461e-06 against the ggml formula) and the three performance findings recorded in
// include/strata/kernels/cpu/expert.hpp.  Read that header first; it says why each piece is shaped this way.
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/zen5_expert_fastpath.hpp"

#include <immintrin.h>
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

/// fp16 -> fp32, written out rather than using `_cvtsh_ss`, because the F16C intrinsic's behaviour on
/// subnormals is the one place the two can differ and the scales in this artifact are small.
inline float h2f(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    const uint32_t sign = (uint32_t) (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// The x86 Q8_0 quantization and generic Q2_0 dot sequences are adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d,
// ggml/src/ggml-cpu/arch/x86/quants.c: quantize_row_q8_0 and
// ggml/src/ggml-cpu/quants.c: ggml_vec_dot_q2_0_q8_0_generic.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
void quantize_oracle_q8_0(const float* x, int n, ActQ& a) {
    a.nchunks = n > 0 ? std::min(n / QKA, MAXC) : 0;
    for (int chunk = 0; chunk < a.nchunks; ++chunk) {
        const float* xb = x + chunk * QKA;
        __m256 v0 = _mm256_loadu_ps(xb);
        __m256 v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16);
        __m256 v3 = _mm256_loadu_ps(xb + 24);
        const __m256 sign = _mm256_set1_ps(-0.0f);
        __m256 maximum = _mm256_andnot_ps(sign, v0);
        maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(sign, v1));
        maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(sign, v2));
        maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(sign, v3));
        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(maximum, 1), _mm256_castps256_ps128(maximum));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float amax = _mm_cvtss_f32(max4);
        const float d = amax / 127.0f;
        const uint16_t half_d = (uint16_t) _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(d), 0));
        const __m256 inverse = _mm256_set1_ps(amax != 0.0f ? 127.0f / amax : 0.0f);
        v0 = _mm256_round_ps(_mm256_mul_ps(v0, inverse), _MM_FROUND_TO_NEAREST_INT);
        v1 = _mm256_round_ps(_mm256_mul_ps(v1, inverse), _MM_FROUND_TO_NEAREST_INT);
        v2 = _mm256_round_ps(_mm256_mul_ps(v2, inverse), _MM_FROUND_TO_NEAREST_INT);
        v3 = _mm256_round_ps(_mm256_mul_ps(v3, inverse), _MM_FROUND_TO_NEAREST_INT);
        __m256i i0 = _mm256_packs_epi32(_mm256_cvtps_epi32(v0), _mm256_cvtps_epi32(v1));
        const __m256i i2 = _mm256_packs_epi32(_mm256_cvtps_epi32(v2), _mm256_cvtps_epi32(v3));
        i0 = _mm256_packs_epi16(i0, i2);
        i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        int8_t* q = a.q + chunk * QKA;
        _mm256_storeu_si256((__m256i*) q, i0);
        int32_t sum = 0;
        for (int j = 0; j < QKA; ++j) sum += q[j];
        a.scale[chunk] = h2f((const uint8_t*) &half_d);
        a.sum[chunk] = sum;
        a.hx[chunk] = a.scale[chunk] * float(sum);
    }
}

/// 2-bit unpack via VPMULTISHIFTQB.
///
/// ARGUMENT ORDER IS (control, data) AND WAS DETERMINED EMPIRICALLY (`bench/micro/probe_multishift.cpp`).
/// The Intel guide states (a=data, b=control); using that produced 43 of 64 wrong codes.  `plan.md`'s sketch
/// passes the shift pattern first, which is correct - so a "fix" that swapped it to match the guide was the
/// bug, not the fix.  Within each 64-bit lane, output byte i is `(u16 >> 2i) & 0xFF`, so AND 3 yields the
/// eight 2-bit codes in order.
///
/// The result is the 32 codes of ONE ACTIVATION CHUNK (4 qword lanes), which is the unit the Q8_1 scale is
/// defined on - not the 64-weight block.
inline __m256i unpack_q2_0(const uint8_t* codes) {
    const __m128i packed = _mm_loadl_epi64((const __m128i*) codes);   // 8 bytes -> 4 u16 in the low half
    const __m256i lanes = _mm256_cvtepu16_epi64(packed);              // 4 qwords, 8 codes each
    const __m256i ctrl = _mm256_set1_epi64x((long long) 0x0E0C0A0806040200ULL);
    return _mm256_and_si256(_mm256_multishift_epi64_epi8(ctrl, lanes), _mm256_set1_epi8(3));
}

/// 32 codes against 32 int8 activations. Codes 0 contribute nothing to `sum(c*xhat)`, so the zero lanes the
/// narrow load leaves behind are harmless.
inline __m256i block_dot(const uint8_t* codes, const int8_t* xq) {
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack_q2_0(codes),
                               _mm256_load_si256((const __m256i*) xq));
}

inline float hsum_ps(__m256 v) {
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_hadd_ps(_mm_hadd_ps(s, s), s));
}

// ================================ plan v0.3 P6: the row dot in 512-bit lanes ================================
//
// The 256-bit row dot below spent ~12 cycles per 64-weight block: two unpacks, two VNNI dots, two converts, two
// scalar scale products broadcast into two FMAs, an fp16 conversion and a scalar correction - compute-bound at
// ~39 GB/s while the machine streams 52.  Here a block is ONE unpack (16 code bytes -> 64 codes), ONE VNNI dot
// over 64 activations, ONE convert and ONE FMA whose per-chunk scales come from a permute of a vector of scale
// products built for eight blocks at a time; the weight-independent correction is one FMA per eight blocks.
// The sum order differs from the 256-bit kernel (last-bit differences); the verify window and plain decode both
// use this kernel, so speculative decode still reproduces plain decode exactly.
// Dynamic env check (no namespace-scope runtime constructor in AVX-512 TU; hoisted once per entry point).
inline bool use_zmm() noexcept {
    const char* v = std::getenv("STRATA_CPU_YMM");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '1' && v[1] == '\0') && std::strtol(v, nullptr, 10) == 0;
}

// Per-dispatch mutable snapshot (zero static env cache, zero AVX-512 static constructors).
// Evaluated once per public entry point and threaded through inner loops.
// Wave 2 Lane 9: Zen 5 (Ryzen 7 9700X) AVX-512 DDR5 roofline prefetch & cache-line optimization.
// Default ON via lock-free std::atomic + std::strtol (zero static constructors, Delta-KLD = 0.0).
alignas(64) std::atomic<int> g_expert_zen5_roofline_opt{-1};
inline bool expert_zen5_roofline_opt_enabled() noexcept {
    const int cached = g_expert_zen5_roofline_opt.load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;
    const char* v = std::getenv("STRATA_ZEN5_ROOFLINE_OPT");
    int resolved = 1;
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end != v && *end == '\0') resolved = parsed != 0 ? 1 : 0;
    }
    g_expert_zen5_roofline_opt.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}

struct alignas(64) ExpertDispatchCfg {
    bool zmm;
    int pf_mode;
    bool l2_tile;
    bool vbmi;
    bool roofline_opt;
};
inline ExpertDispatchCfg expert_dispatch_cfg() noexcept {
    const bool nta = strata::kernels::zen5_nta_prefetch_enabled();
    const bool l2_tile = strata::kernels::zen5_l2_tile_blocking_enabled();
    const bool roof = expert_zen5_roofline_opt_enabled();
    return ExpertDispatchCfg{
        use_zmm(),
        nta ? 1 : ((l2_tile || roof) ? 2 : 0),
        l2_tile,
        cpu_vbmi_ok(),
        roof,
    };
}
inline void zen5_prefetch_line(const void* p, int pf_mode) noexcept {
    if (pf_mode == 1) {
        strata::kernels::prefetch_nta(p);
    } else if (pf_mode == 2) {
        strata::kernels::prefetch_t0(p);
    }
}
inline void zen5_prefetch_l2_line(const void* p) noexcept {
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T1);
}

inline __m512i unpack64_q2_0_ms(const uint8_t* codes, const __m512i ctrl, const __m512i mask3) {
    const __m128i packed = _mm_loadu_si128((const __m128i*) codes);          // 8 u16 = 64 codes
    const __m512i lanes = _mm512_cvtepu16_epi64(packed);                    // 8 qwords, 8 codes each
    return _mm512_and_si512(_mm512_multishift_epi64_epi8(ctrl, lanes), mask3);
}

/// 2-bit unpack WITHOUT VPMULTISHIFTQB (the one VBMI op): byte for byte the multishift's result - output byte j
/// (code j) is (u16[j/8] >> 2*(j%8)) & 3 - for a CPU with AVX-512 VNNI (dpbusd) but no VBMI (Cascade Lake Xeon;
/// these used to fall back to the whole AVX-2 kernel).  Four vectors of 16 codes (the u16 pairs 2R and 2R+1), each
/// a VPERMW source-select + VPSRLVD bit-position shift + mask, truncated to bytes and concatenated in order.  ~8
/// more instructions per 64 codes: a part of the block's work.
template <int R>
inline __m128i unpack_round(const __m512i words, const __m512i shift, const __m512i three) {
    const __m256i src = _mm256_permutexvar_epi16(                        // code j/8's u16 for j = 16R..16R+15
        _mm256_setr_epi16((int16_t) (2 * R), (int16_t) (2 * R), (int16_t) (2 * R), (int16_t) (2 * R),
                          (int16_t) (2 * R), (int16_t) (2 * R), (int16_t) (2 * R), (int16_t) (2 * R),
                          (int16_t) (2 * R + 1), (int16_t) (2 * R + 1), (int16_t) (2 * R + 1),
                          (int16_t) (2 * R + 1), (int16_t) (2 * R + 1), (int16_t) (2 * R + 1),
                          (int16_t) (2 * R + 1), (int16_t) (2 * R + 1)),
        _mm512_castsi512_si256(words));                                  // the 16 source words
    const __m512i codes_d = _mm512_and_si512(                            // 16 codes, shifted their bit
        _mm512_srlv_epi32(_mm512_cvtepu16_epi32(src), shift), three);
    return _mm512_cvtepi32_epi8(codes_d);                                // 16 dwords -> 16 bytes (VL truncate)
}

inline __m512i unpack64_q2_0_sw(const uint8_t* codes) {
    const __m512i words = _mm512_inserti32x4(_mm512_setzero_si512(),      // 8 u16, the rest zero
                                            _mm_loadu_si128((const __m128i*) codes), 0);
    const __m512i shift = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i three = _mm512_set1_epi8(3);
    return _mm512_inserti32x4(
        _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_setzero_si512(),
                                                                 unpack_round<0>(words, shift, three), 0),
                                              unpack_round<1>(words, shift, three), 1),
                           unpack_round<2>(words, shift, three), 2),
        unpack_round<3>(words, shift, three), 3);
}

template <bool HasVbmi>
inline __m512i unpack64_q2_0_t(const uint8_t* codes, const __m512i ctrl, const __m512i mask3) {
    if constexpr (HasVbmi) {
        return unpack64_q2_0_ms(codes, ctrl, mask3);
    } else {
        (void) ctrl;
        (void) mask3;
        return unpack64_q2_0_sw(codes);
    }
}

/// STRATA_CPU_YMM=1 keeps the 256-bit rows (whose unpack keeps the multishift): a machine with VNNI but no VBMI
/// takes the zmm rows (the substitute unpack above), and anything older takes the AVX-2 kernel (expert_layout.cpp's
/// dispatch).  So one value answers "can this engine's 512-bit q2 path run at all".
// For blocks [b0, b0+nb) (nb <= 8): dd[2i+h] = d_{b0+i} (decoded once per 8 weight blocks, reused across all NT tokens).
inline __m512 decode_wscales8(const uint8_t* wscales, int b0, int nb, __mmask16 m16) {
    const __mmask8 m8 = nb >= 8 ? (__mmask8) 0xFF : (__mmask8) ((1u << nb) - 1u);
    const __m128i h = _mm_maskz_loadu_epi16(m8, wscales + 2 * b0);
    const __m512 d8 = _mm512_castps256_ps512(_mm256_cvtph_ps(h));
    const __m512i dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    return _mm512_maskz_mov_ps(m16, _mm512_permutexvar_ps(dup, d8));
}

template<int NT, bool HasVbmi>
inline void row_dot_multi_z_impl(const uint8_t* codes, const uint8_t* scales, const ActQ* const* a, int nblocks,
                                 float* res, int pf_mode) {
    __m512 acc[NT], corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_ps(); corr[t] = _mm512_setzero_ps(); }
    const __m512i base = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m512i two = _mm512_set1_epi32(2);
    const __m512i zero_i = _mm512_setzero_si512();
    const __m512i ctrl = _mm512_set1_epi64((long long) 0x0E0C0A0806040200ULL);
    const __m512i mask3 = _mm512_set1_epi8(3);
    for (int b0 = 0; b0 < nblocks; b0 += 8) {
        if (pf_mode != 0 && b0 + 16 < nblocks) {
            zen5_prefetch_line(codes + (size_t) (b0 + 16) * 16, pf_mode);
            if (b0 + 20 < nblocks) zen5_prefetch_line(codes + (size_t) (b0 + 16) * 16 + 64, pf_mode);
            zen5_prefetch_line(scales + (size_t) (b0 + 16) * 2, pf_mode);
        }
        if (pf_mode == 2 && b0 + 32 < nblocks) {
            zen5_prefetch_l2_line(codes + (size_t) (b0 + 32) * 16);
            if (b0 + 36 < nblocks) zen5_prefetch_l2_line(codes + (size_t) (b0 + 32) * 16 + 64);
            zen5_prefetch_l2_line(scales + (size_t) (b0 + 32) * 2);
        }
        const int nb = nblocks - b0 < 8 ? nblocks - b0 : 8;
        const __mmask16 m16 = nb >= 8 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << (2 * nb)) - 1u);
        const __m512 dd = decode_wscales8(scales, b0, nb, m16);
        __m512 p[NT];
        for (int t = 0; t < NT; ++t) {
            p[t] = _mm512_mul_ps(dd, _mm512_maskz_loadu_ps(m16, a[t]->scale + 2 * b0));
            corr[t] = _mm512_fmadd_ps(dd, _mm512_maskz_loadu_ps(m16, a[t]->hx + 2 * b0), corr[t]);
        }
        __m512i idx = base;
        for (int i = 0; i < nb; ++i) {
            const int b = b0 + i;
            const __m512i w = unpack64_q2_0_t<HasVbmi>(codes + (size_t) b * 16, ctrl, mask3);
            for (int t = 0; t < NT; ++t) {
                const __m512i dot = _mm512_dpbusd_epi32(zero_i, w,
                                                        _mm512_load_si512((const void*) (a[t]->q + b * QK)));
                acc[t] = _mm512_fmadd_ps(_mm512_permutexvar_ps(idx, p[t]), _mm512_cvtepi32_ps(dot), acc[t]);
            }
            idx = _mm512_add_epi32(idx, two);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(acc[t]) - _mm512_reduce_add_ps(corr[t]);
}

template<int NT>
inline void row_dot_multi_z(const uint8_t* codes, const uint8_t* scales, const ActQ* const* a, int nblocks,
                            float* res, const ExpertDispatchCfg& cfg) {
    if (cfg.vbmi) row_dot_multi_z_impl<NT, true>(codes, scales, a, nblocks, res, cfg.pf_mode);
    else row_dot_multi_z_impl<NT, false>(codes, scales, a, nblocks, res, cfg.pf_mode);
}

// VNNI's integer partial sums are exact. Remove the Q2_0 code offset BEFORE
// conversion to float, then follow the pinned generic CPU dot's two-chunk and
// per-64-block reduction. Its x86 type trait selects this generic reduction even
// in the AVX-512 oracle build. The legacy eight-lane FP32 reduction above has a
// different rounding order and remains the default.
inline int chunk_dot_oracle(const uint8_t* codes, const int8_t* q, int sum) {
    const __m256i lanes = block_dot(codes, q);
    const __m128i halves = _mm_add_epi32(_mm256_castsi256_si128(lanes), _mm256_extracti128_si256(lanes, 1));
    const __m128i pairs = _mm_hadd_epi32(halves, halves);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs)) - sum;
}

inline float row_dot_oracle(const uint8_t* codes, const uint8_t* scales, const ActQ& a, int nblocks) {
    float result = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        float block = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const int chunk = 2 * b + half;
            const int dot = chunk_dot_oracle(codes + b * 16 + half * 8, a.q + chunk * QKA, a.sum[chunk]);
            block += a.scale[chunk] * float(dot);
        }
        result += h2f(scales + 2 * b) * block;
    }
    return result;
}

/// `row_dot` for NT activations at once: the codes of each block are unpacked once, and each token's
/// accumulator sees exactly the operations `row_dot` would apply to it, in the same order.
template<int NT>
inline void row_dot_multi(const uint8_t* codes, const uint8_t* scales, const ActQ* const* a, int nblocks,
                          float* res, const ExpertDispatchCfg& cfg) {
    if (cfg.zmm) { row_dot_multi_z<NT>(codes, scales, a, nblocks, res, cfg); return; }
    __m256 acc[NT];
    float corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.f; }
    for (int b = 0; b < nblocks; ++b) {
        if (cfg.roofline_opt && b + 8 < nblocks) {
            _mm_prefetch(reinterpret_cast<const char*>(codes + (size_t) (b + 8) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(scales + (size_t) (b + 8) * 2), _MM_HINT_T0);
        }
        const float d = h2f(scales + 2 * b);
        const __m256i lo = unpack_q2_0(codes + (size_t) b * 16);
        const __m256i hi = unpack_q2_0(codes + (size_t) b * 16 + 8);
        for (int t = 0; t < NT; ++t) {
            const __m256 slo = _mm256_cvtepi32_ps(
                _mm256_dpbusd_epi32(_mm256_setzero_si256(), lo, _mm256_load_si256((const __m256i*) (a[t]->q + b * QK))));
            const __m256 shi = _mm256_cvtepi32_ps(
                _mm256_dpbusd_epi32(_mm256_setzero_si256(), hi,
                                    _mm256_load_si256((const __m256i*) (a[t]->q + b * QK + QKA))));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a[t]->scale[2 * b]), slo, acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a[t]->scale[2 * b + 1]), shi, acc[t]);
            corr[t] += d * (a[t]->hx[2 * b] + a[t]->hx[2 * b + 1]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_ps(acc[t]) - corr[t];
}

inline float row_dot(const uint8_t* codes, const uint8_t* scales, const ActQ& a, int nblocks,
                     const ExpertDispatchCfg& cfg) {
    const ActQ* ap = &a;
    float r = 0.f;
    row_dot_multi<1>(codes, scales, &ap, nblocks, &r, cfg);
    return r;
}

inline void act_quant_q8_1_fast(const float* x, int n, ActQ& a) {
    a.nchunks = std::min(n / QKA, MAXC);
    const __m512 half = _mm512_set1_ps(0.5f), mhalf = _mm512_set1_ps(-0.5f), zero = _mm512_setzero_ps();
    const __m512i lo = _mm512_set1_epi32(-127), hi = _mm512_set1_epi32(127);
    const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    for (int k = 0; k < a.nchunks; ++k) {
        const float* xb = x + k * QKA;
        if (k + 2 < a.nchunks) {
            _mm_prefetch(reinterpret_cast<const char*>(xb + 2 * QKA), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(xb + 2 * QKA + 16), _MM_HINT_T0);
        }
        const __m512 x0 = _mm512_loadu_ps(xb), x1 = _mm512_loadu_ps(xb + 16);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(x0, absmask), _mm512_and_ps(x1, absmask)));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512 t0 = _mm512_mul_ps(x0, vinv), t1 = _mm512_mul_ps(x1, vinv);
        const __m512 r0 = _mm512_add_ps(t0, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(t0, zero, _CMP_GE_OQ), mhalf, half));
        const __m512 r1 = _mm512_add_ps(t1, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(t1, zero, _CMP_GE_OQ), mhalf, half));
        __m512i v0 = _mm512_cvttps_epi32(r0), v1 = _mm512_cvttps_epi32(r1);
        v0 = _mm512_min_epi32(_mm512_max_epi32(v0, lo), hi);
        v1 = _mm512_min_epi32(_mm512_max_epi32(v1, lo), hi);
        _mm_storeu_si128((__m128i*) (a.q + k * QKA), _mm512_cvtepi32_epi8(v0));
        _mm_storeu_si128((__m128i*) (a.q + k * QKA + 16), _mm512_cvtepi32_epi8(v1));
        const int32_t sum = _mm512_reduce_add_epi32(_mm512_add_epi32(v0, v1));
        a.scale[k] = s;
        a.sum[k] = sum;
        a.hx[k] = s * (float) sum;
    }
}

template <typename Fn>
inline void dispatch_nt8(int n_tokens, Fn&& fn) {
    switch (n_tokens) {
        case 1: fn.template operator()<1>(); break;
        case 2: fn.template operator()<2>(); break;
        case 3: fn.template operator()<3>(); break;
        case 4: fn.template operator()<4>(); break;
        case 5: fn.template operator()<5>(); break;
        case 6: fn.template operator()<6>(); break;
        case 7: fn.template operator()<7>(); break;
        default: fn.template operator()<8>(); break;
    }
}

template<int NT>
void expert_multi(const uint8_t* blob, const ActQ* const* a1, float* const* out, ExpertScratchMulti& ws,
                  const ExpertDispatchCfg& cfg) {
    alignas(64) float g[NT], u[NT];
    for (int r = 0; r < FF; ++r) {
        if (cfg.pf_mode != 0 && r + 1 < FF) {
            zen5_prefetch_line(blob + O_GU_CODES + (size_t) (2 * (r + 1)) * ROW_GU, cfg.pf_mode);
            zen5_prefetch_line(blob + O_GU_SCALES + (size_t) (2 * (r + 1)) * SC_GU * 2, cfg.pf_mode);
        }
        row_dot_multi<NT>(blob + O_GU_CODES + (size_t) (2 * r) * ROW_GU,
                          blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2, a1, SC_GU, g, cfg);
        row_dot_multi<NT>(blob + O_GU_CODES + (size_t) (2 * r + 1) * ROW_GU,
                          blob + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2, a1, SC_GU, u, cfg);
        for (int t = 0; t < NT; ++t) ws.ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
    const ActQ* a2[NT];
    for (int t = 0; t < NT; ++t) {
        act_quant_q8_1_fast(ws.ff[t], FF, ws.a2[t]);
        a2[t] = &ws.a2[t];
    }
    alignas(64) float o[NT];
    for (int r = 0; r < H; ++r) {
        if (cfg.pf_mode != 0 && r + 1 < H) {
            zen5_prefetch_line(blob + O_D_CODES + (size_t) (r + 1) * ROW_D, cfg.pf_mode);
            zen5_prefetch_line(blob + O_D_SCALES + (size_t) (r + 1) * SC_D * 2, cfg.pf_mode);
        }
        row_dot_multi<NT>(blob + O_D_CODES + (size_t) r * ROW_D, blob + O_D_SCALES + (size_t) r * SC_D * 2, a2,
                          SC_D, o, cfg);
        for (int t = 0; t < NT; ++t) out[t][r] = o[t];
    }
}

void expert_oracle_q8_0(const uint8_t* blob, const ActQ& a1, float* out, ExpertScratch& ws) {
    for (int r = 0; r < FF; ++r) {
        const float g = row_dot_oracle(blob + O_GU_CODES + size_t(2 * r) * ROW_GU,
                                      blob + O_GU_SCALES + size_t(2 * r) * SC_GU * 2, a1, SC_GU);
        const float u = row_dot_oracle(blob + O_GU_CODES + size_t(2 * r + 1) * ROW_GU,
                                      blob + O_GU_SCALES + size_t(2 * r + 1) * SC_GU * 2, a1, SC_GU);
        ws.ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
    quantize_oracle_q8_0(ws.ff, FF, ws.a2);
    for (int r = 0; r < H; ++r)
        out[r] = row_dot_oracle(blob + O_D_CODES + size_t(r) * ROW_D,
                               blob + O_D_SCALES + size_t(r) * SC_D * 2, ws.a2, SC_D);
}


}  // namespace

// CpuFeatures::reason, cpu_features, cpu_require_expert_support and the oracle flag live in expert_layout.cpp: this
// file is compiled for AVX-512, and the code that finds out whether the CPU has AVX-512 must not be in it (#795).
void act_quant_q8_1(const float* x, int n, ActQ& a) {
    if (!x || n <= 0) {
        a.nchunks = 0;
        return;
    }
    if (expert_oracle_q8_0_enabled()) {
        quantize_oracle_q8_0(x, n, a);
        return;
    }
    // Plan v0.3 P6: AVX-512, the same operations per element as the scalar loop below (max of |x|, one multiply,
    // +-0.5 away from zero, truncation, clamp), so the result is bitwise the scalar one.
    act_quant_q8_1_fast(x, n, a);
}

void s2_expert_vnni(const uint8_t* blob, const float* x, float* out, ExpertScratch& ws) {
    if (!blob || !x || !out) return;
    act_quant_q8_1(x, H, ws.a1);
    s2_expert_vnni_q(blob, ws.a1, out, ws);
}

void s2_expert_vnni_q(const uint8_t* blob, const ActQ& a1, float* out, ExpertScratch& ws) {
    if (!blob || !out) return;
    if (expert_oracle_q8_0_enabled()) {
        expert_oracle_q8_0(blob, a1, out, ws);
        return;
    }
    const ExpertDispatchCfg cfg = expert_dispatch_cfg();
    for (int r = 0; r < FF; ++r) {
        if (cfg.pf_mode != 0 && r + 1 < FF) {
            zen5_prefetch_line(blob + O_GU_CODES + (size_t) (2 * (r + 1)) * ROW_GU, cfg.pf_mode);
            zen5_prefetch_line(blob + O_GU_SCALES + (size_t) (2 * (r + 1)) * SC_GU * 2, cfg.pf_mode);
        }
        const float g = row_dot(blob + O_GU_CODES + (size_t) (2 * r) * ROW_GU,
                                blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2, a1, SC_GU, cfg);
        const float u = row_dot(blob + O_GU_CODES + (size_t) (2 * r + 1) * ROW_GU,
                                blob + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2, a1, SC_GU, cfg);
        // SiLU on the GATE, multiplied by up - the same reading `docs/semantics.md` records for the shared
        // expert, and the one that is wrong the other way round in a way that still produces a number.
        ws.ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
    act_quant_q8_1_fast(ws.ff, FF, ws.a2);
    for (int r = 0; r < H; ++r) {
        if (cfg.pf_mode != 0 && r + 1 < H) {
            zen5_prefetch_line(blob + O_D_CODES + (size_t) (r + 1) * ROW_D, cfg.pf_mode);
            zen5_prefetch_line(blob + O_D_SCALES + (size_t) (r + 1) * SC_D * 2, cfg.pf_mode);
        }
        out[r] = row_dot(blob + O_D_CODES + (size_t) r * ROW_D,
                         blob + O_D_SCALES + (size_t) r * SC_D * 2, ws.a2, SC_D, cfg);
    }
}


void s2_expert_gu_rows(const uint8_t* blob, const ActQ& a1, float* ff, int r0, int r1) {
    if (!blob || !ff) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    const ExpertDispatchCfg cfg = expert_dispatch_cfg();
    const int step = cfg.l2_tile
                         ? strata::kernels::plan_zen5_l2_tile((size_t) (2 * ROW_GU + 4 * SC_GU), r1 - r0, 1, sizeof(ActQ)).tile_rows
                         : (r1 - r0);
    const int tile = step > 0 ? step : (r1 - r0);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        for (int r = rt; r < rt1; ++r) {
            if (cfg.pf_mode != 0 && r + 1 < rt1) {
                zen5_prefetch_line(blob + O_GU_CODES + (size_t) (2 * (r + 1)) * ROW_GU, cfg.pf_mode);
                zen5_prefetch_line(blob + O_GU_SCALES + (size_t) (2 * (r + 1)) * SC_GU * 2, cfg.pf_mode);
            }
            const float g = row_dot(blob + O_GU_CODES + (size_t) (2 * r) * ROW_GU,
                                    blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2, a1, SC_GU, cfg);
            const float u = row_dot(blob + O_GU_CODES + (size_t) (2 * r + 1) * ROW_GU,
                                    blob + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2, a1, SC_GU, cfg);
            ff[r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

void s2_expert_down_rows(const uint8_t* blob, const ActQ& a2, float* out, int r0, int r1) {
    if (!blob || !out) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    const ExpertDispatchCfg cfg = expert_dispatch_cfg();
    const int step = cfg.l2_tile
                         ? strata::kernels::plan_zen5_l2_tile((size_t) (ROW_D + 2 * SC_D), r1 - r0, 1, sizeof(ActQ)).tile_rows
                         : (r1 - r0);
    const int tile = step > 0 ? step : (r1 - r0);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        for (int r = rt; r < rt1; ++r) {
            if (cfg.pf_mode != 0 && r + 1 < rt1) {
                zen5_prefetch_line(blob + O_D_CODES + (size_t) (r + 1) * ROW_D, cfg.pf_mode);
                zen5_prefetch_line(blob + O_D_SCALES + (size_t) (r + 1) * SC_D * 2, cfg.pf_mode);
            }
            out[r] = row_dot(blob + O_D_CODES + (size_t) r * ROW_D, blob + O_D_SCALES + (size_t) r * SC_D * 2, a2, SC_D, cfg);
        }
    }
}

namespace {
template<int NT>
void gu_rows_multi(const uint8_t* blob, const ActQ* const* a1, float* const* ff, int r0, int r1,
                   const ExpertDispatchCfg& cfg) {
    alignas(64) float g[NT], u[NT];
    const int step = cfg.l2_tile
                         ? strata::kernels::plan_zen5_l2_tile((size_t) (2 * ROW_GU + 4 * SC_GU), r1 - r0, NT, sizeof(ActQ)).tile_rows
                         : (r1 - r0);
    const int tile = step > 0 ? step : (r1 - r0);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        for (int r = rt; r < rt1; ++r) {
            if (cfg.pf_mode != 0 && r + 1 < rt1) {
                zen5_prefetch_line(blob + O_GU_CODES + (size_t) (2 * (r + 1)) * ROW_GU, cfg.pf_mode);
                zen5_prefetch_line(blob + O_GU_SCALES + (size_t) (2 * (r + 1)) * SC_GU * 2, cfg.pf_mode);
            }
            row_dot_multi<NT>(blob + O_GU_CODES + (size_t) (2 * r) * ROW_GU,
                              blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2, a1, SC_GU, g, cfg);
            row_dot_multi<NT>(blob + O_GU_CODES + (size_t) (2 * r + 1) * ROW_GU,
                              blob + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2, a1, SC_GU, u, cfg);
            for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}
template<int NT>
void down_rows_multi(const uint8_t* blob, const ActQ* const* a2, float* const* out, int r0, int r1,
                     const ExpertDispatchCfg& cfg) {
    alignas(64) float o[NT];
    const int step = cfg.l2_tile
                         ? strata::kernels::plan_zen5_l2_tile((size_t) (ROW_D + 2 * SC_D), r1 - r0, NT, sizeof(ActQ)).tile_rows
                         : (r1 - r0);
    const int tile = step > 0 ? step : (r1 - r0);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        for (int r = rt; r < rt1; ++r) {
            if (cfg.pf_mode != 0 && r + 1 < rt1) {
                zen5_prefetch_line(blob + O_D_CODES + (size_t) (r + 1) * ROW_D, cfg.pf_mode);
                zen5_prefetch_line(blob + O_D_SCALES + (size_t) (r + 1) * SC_D * 2, cfg.pf_mode);
            }
            row_dot_multi<NT>(blob + O_D_CODES + (size_t) r * ROW_D, blob + O_D_SCALES + (size_t) r * SC_D * 2, a2,
                              SC_D, o, cfg);
            for (int t = 0; t < NT; ++t) out[t][r] = o[t];
        }
    }
}
}  // namespace

void s2_expert_gu_rows_multi(const uint8_t* blob, const ActQ* const* a1, int n_tokens, float* const* ff, int r0,
                             int r1) {
    if (!blob || !a1 || !ff || n_tokens <= 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    const ExpertDispatchCfg cfg = expert_dispatch_cfg();
    for (int t0 = 0; t0 < n_tokens; t0 += MAXT) {
        const int k = std::min(MAXT, n_tokens - t0);
        dispatch_nt8(k, [&]<int NT>() { gu_rows_multi<NT>(blob, a1 + t0, ff + t0, r0, r1, cfg); });
    }
}

void s2_expert_down_rows_multi(const uint8_t* blob, const ActQ* const* a2, int n_tokens, float* const* out, int r0,
                               int r1) {
    if (!blob || !a2 || !out || n_tokens <= 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    const ExpertDispatchCfg cfg = expert_dispatch_cfg();
    for (int t0 = 0; t0 < n_tokens; t0 += MAXT) {
        const int k = std::min(MAXT, n_tokens - t0);
        dispatch_nt8(k, [&]<int NT>() { down_rows_multi<NT>(blob, a2 + t0, out + t0, r0, r1, cfg); });
    }
}

// ================================ plan v0.3 P6: Q2_0 rows in the GGUF block layout ================================
//
// The IQ model files keep their down projections in Q2_0 GGUF blocks (fp16 d, then 16 code bytes: 18 bytes per
// 64 weights, interleaved), which ggml-cpu computes with a scalar loop on x86.  This is `row_dot_multi_z` with
// the block stride of the GGUF layout: the same unpack, the same VNNI dot, the same correction.
namespace {
template<int NT, bool HasVbmi>
inline void q2g_row_multi_impl(const uint8_t* row, const ActQ* const* a, int nblocks, float* res, int pf_mode) {
    __m512 acc[NT], corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_ps(); corr[t] = _mm512_setzero_ps(); }
    const __m512i base = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m512i two = _mm512_set1_epi32(2);
    const __m512i zero_i = _mm512_setzero_si512();
    const __m512i dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i ctrl = _mm512_set1_epi64((long long) 0x0E0C0A0806040200ULL);
    const __m512i mask3 = _mm512_set1_epi8(3);
    const size_t row_len = (size_t) nblocks * 18;
    for (int b0 = 0; b0 < nblocks; b0 += 8) {
        if (pf_mode != 0 && b0 + 16 < nblocks) {
            const size_t pfoff = (size_t) (b0 + 16) * 18;
            zen5_prefetch_line(row + pfoff, pf_mode);
            if (pfoff + 64 < row_len) zen5_prefetch_line(row + pfoff + 64, pf_mode);
            if (pfoff + 128 < row_len) zen5_prefetch_line(row + pfoff + 128, pf_mode);
        }
        if (pf_mode == 2 && b0 + 32 < nblocks) {
            const size_t pfoff_l2 = (size_t) (b0 + 32) * 18;
            zen5_prefetch_l2_line(row + pfoff_l2);
            if (pfoff_l2 + 64 < row_len) zen5_prefetch_l2_line(row + pfoff_l2 + 64);
            if (pfoff_l2 + 128 < row_len) zen5_prefetch_l2_line(row + pfoff_l2 + 128);
        }
        const int nb = nblocks - b0 < 8 ? nblocks - b0 : 8;
        const __mmask16 m16 = nb >= 8 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << (2 * nb)) - 1u);
        __m128i sc_v;
        if (nb == 8) {
            // Pack 8 fp16 scales in two 64-bit GPRs to avoid stack store-to-load forwarding stalls on Zen 5.
            const uint8_t* rb = row + (size_t) b0 * 18;
            uint16_t s0, s1, s2, s3, s4, s5, s6, s7;
            std::memcpy(&s0, rb + 0 * 18, 2);
            std::memcpy(&s1, rb + 1 * 18, 2);
            std::memcpy(&s2, rb + 2 * 18, 2);
            std::memcpy(&s3, rb + 3 * 18, 2);
            std::memcpy(&s4, rb + 4 * 18, 2);
            std::memcpy(&s5, rb + 5 * 18, 2);
            std::memcpy(&s6, rb + 6 * 18, 2);
            std::memcpy(&s7, rb + 7 * 18, 2);
            const uint64_t lo = (uint64_t) s0 | ((uint64_t) s1 << 16) | ((uint64_t) s2 << 32) | ((uint64_t) s3 << 48);
            const uint64_t hi = (uint64_t) s4 | ((uint64_t) s5 << 16) | ((uint64_t) s6 << 32) | ((uint64_t) s7 << 48);
            sc_v = _mm_set_epi64x((long long) hi, (long long) lo);
        } else {
            alignas(16) uint16_t sc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < nb; ++i) std::memcpy(&sc[i], row + (size_t) (b0 + i) * 18, 2);
            sc_v = _mm_load_si128((const __m128i*) sc);
        }
        const __m512 d8 = _mm512_castps256_ps512(_mm256_cvtph_ps(sc_v));
        const __m512 dd = _mm512_maskz_mov_ps(m16, _mm512_permutexvar_ps(dup, d8));
        __m512 p[NT];
        for (int t = 0; t < NT; ++t) {
            p[t] = _mm512_mul_ps(dd, _mm512_maskz_loadu_ps(m16, a[t]->scale + 2 * b0));
            corr[t] = _mm512_fmadd_ps(dd, _mm512_maskz_loadu_ps(m16, a[t]->hx + 2 * b0), corr[t]);
        }
        __m512i idx = base;
        for (int i = 0; i < nb; ++i) {
            const int b = b0 + i;
            const __m512i w = unpack64_q2_0_t<HasVbmi>(row + (size_t) b * 18 + 2, ctrl, mask3);
            for (int t = 0; t < NT; ++t) {
                const __m512i dot = _mm512_dpbusd_epi32(zero_i, w,
                                                        _mm512_load_si512((const void*) (a[t]->q + b * QK)));
                acc[t] = _mm512_fmadd_ps(_mm512_permutexvar_ps(idx, p[t]), _mm512_cvtepi32_ps(dot), acc[t]);
            }
            idx = _mm512_add_epi32(idx, two);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(acc[t]) - _mm512_reduce_add_ps(corr[t]);
}

template<int NT>
inline void q2g_row_multi(const uint8_t* row, const ActQ* const* a, int nblocks, float* res,
                          const ExpertDispatchCfg& cfg) {
    if (cfg.vbmi) q2g_row_multi_impl<NT, true>(row, a, nblocks, res, cfg.pf_mode);
    else q2g_row_multi_impl<NT, false>(row, a, nblocks, res, cfg.pf_mode);
}
template<int NT>
void q2g_rows(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, float* const* out, int r0, int r1,
              const ExpertDispatchCfg& cfg) {
    alignas(64) float res[NT];
    const int step = cfg.l2_tile
                         ? strata::kernels::plan_zen5_l2_tile(row_bytes, r1 - r0, NT, sizeof(ActQ)).tile_rows
                         : (r1 - r0);
    const int tile = step > 0 ? step : (r1 - r0);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        for (int r = rt; r < rt1; ++r) {
            if (cfg.pf_mode != 0 && r + 1 < rt1) {
                zen5_prefetch_line(w + (size_t) (r + 1) * row_bytes, cfg.pf_mode);
                if (row_bytes > 64) zen5_prefetch_line(w + (size_t) (r + 1) * row_bytes + 64, cfg.pf_mode);
            }
            q2g_row_multi<NT>(w + (size_t) r * row_bytes, a, nblocks, res, cfg);
            for (int t = 0; t < NT; ++t) out[t][r] = res[t];
        }
    }
}
}  // namespace

void q2_0_gguf_rows_multi(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                          float* const* out, int r0, int r1) {
    if (!w || !a || !out || nt <= 0 || nblocks <= 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    const ExpertDispatchCfg cfg = expert_dispatch_cfg();
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int k = std::min(MAXT, nt - t0);
        dispatch_nt8(k, [&]<int NT>() { q2g_rows<NT>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1, cfg); });
    }
}

void s2_expert_vnni_multi(const uint8_t* blob, const ActQ* const* a1, int n_tokens, float* const* out,
                          ExpertScratchMulti& ws) {
    if (!blob || !a1 || !out || n_tokens <= 0) return;
    if (expert_oracle_q8_0_enabled()) {
        for (int t = 0; t < n_tokens; ++t) expert_oracle_q8_0(blob, *a1[t], out[t], ws.single);
        return;
    }
    const ExpertDispatchCfg cfg = expert_dispatch_cfg();
    for (int t0 = 0; t0 < n_tokens; t0 += MAXT) {
        const int k = std::min(MAXT, n_tokens - t0);
        dispatch_nt8(k, [&]<int NT>() { expert_multi<NT>(blob, a1 + t0, out + t0, ws, cfg); });
    }
}

void s2_expert_scalar(const uint8_t* blob, const float* x_in, float* out, bool quant_acts) {
    // BOTH STAGES, which is what `quant_acts` promises and what `bench/micro/cpu_s2.cpp` does NOT do.
    //
    // The original's comment says the oracle "consume[s] the SAME INT8 activation values the VNNI path uses,
    // at both stages", but its code quantizes only the INTERMEDIATE - the gate/up projections still see raw
    // f32 `x`.  Feeding it an already-quantized input (which is what the engine does) makes the two coincide
    // and hides the discrepancy entirely; feeding it a raw f32 input makes the comparison one between two
    // DIFFERENT computations, and the gap measured here was 1.19e-02 - three times P2.S3's tolerance, and
    // read as a kernel bug when it was a fixture bug.
    if (!blob || !x_in || !out) return;
    alignas(64) float xq[H];
    const float* x = x_in;
    if (quant_acts) {
        ActQ a1;
        act_quant_q8_1(x_in, H, a1);
        for (int i = 0; i < H; ++i) xq[i] = a1.scale[i / QKA] * (float) a1.q[i];
        x = xq;
    }
    alignas(64) float ff[FF];
    for (int r = 0; r < FF; ++r) {
        const uint8_t* gc = blob + O_GU_CODES + (size_t) (2 * r) * ROW_GU;
        const uint8_t* gs = blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2;
        const uint8_t* uc = blob + O_GU_CODES + (size_t) (2 * r + 1) * ROW_GU;
        const uint8_t* us = blob + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2;
        float sg = 0.f, su = 0.f;
        for (int b = 0; b < SC_GU; ++b) {
            const float dg = h2f(gs + 2 * b), du = h2f(us + 2 * b);
            for (int j = 0; j < QK; ++j) {
                const int o = b * QK + j;
                sg += (float) (((gc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * dg * x[o];
                su += (float) (((uc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * du * x[o];
            }
        }
        ff[r] = (sg / (1.f + std::exp(-sg))) * su;
    }
    if (quant_acts) {
        // Replace the exact intermediate with the INT8 values the VNNI path actually sees, so the two differ
        // only by FP32 evaluation order.
        ActQ a2;
        act_quant_q8_1(ff, FF, a2);
        for (int i = 0; i < FF; ++i) ff[i] = a2.scale[i / QKA] * (float) a2.q[i];
    }
    for (int r = 0; r < H; ++r) {
        const uint8_t* dc = blob + O_D_CODES + (size_t) r * ROW_D;
        const uint8_t* ds = blob + O_D_SCALES + (size_t) r * SC_D * 2;
        float acc = 0.f;
        for (int b = 0; b < SC_D; ++b) {
            const float d = h2f(ds + 2 * b);
            for (int j = 0; j < QK; ++j)
                acc += (float) (((dc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * d * ff[b * QK + j];
        }
        out[r] = acc;
    }
}

bool q2_rows_512_ok() {
    return use_zmm() && cpu_vnni_ok();
}

}  // namespace strata::kernels::cpu
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic pop
#endif

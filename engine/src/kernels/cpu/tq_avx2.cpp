// src/kernels/cpu/tq_avx2.cpp - the trellis expert rows (TQ2_T / TQK6 / TQK7) on AVX2 + FMA (tq_cpu.hpp).
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), so nothing here can fault on an older CPU.
//
// Per 128-weight block: the 32 states in scalar code (tq_states.hpp: one 32-bit read, a shift and a mask each, used
// as table indices straight away), four 8-byte state-table rows per YMM register as scalar loads, then per token
// VPMADDWD against the unpacked int16 activations and a VPHADDD tree that leaves the four exact sub-block sums
// S[k] in one XMM, so the float part is the scalar kernel's, lane for lane.  The weights are decoded once per block
// for all the tokens of the group.
//
// Measured on Zen 5 (cycles per block, one token, AVX2): ~48 with this scheme; computing the states with byte
// shuffles instead (VPSHUFB / VPSRLVD per 8 states) and moving them to GPRs or through memory was slower (60-80),
// and ggml-cpu's AVX2 vec_dot for these types (agentionai llama.cpp, the same state table) takes about 2.3x as long.
#include "strata/kernels/cpu/tq_cpu.hpp"

#include "tq_states.hpp"

#include <immintrin.h>

#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu::tq_detail {
namespace {

// Exact pairwise float sum ((v[0] + v[1]) + (v[2] + v[3])) matching tq_rows_scalar bit-for-bit without stack spill.
static inline float hsum_tq4(__m128 v) {
    const __m128 p = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(_mm_add_ss(p, _mm_movehdup_ps(p)));
}

// Strict-aliasing-safe 64-bit / 32-bit loads from the int16_t state table (compiles to a single mov on x86-64).
static inline long long ld64_tab(const int16_t* table, uint32_t s) {
    long long v;
    std::memcpy(&v, table + (size_t) s * 4, sizeof(v));
    return v;
}
static inline int ld32_tab(const int16_t* table, uint32_t s) {
    int v;
    std::memcpy(&v, table + (size_t) s * 4, sizeof(v));
    return v;
}

// four state-table rows (8 bytes each) into one YMM: a load and three broadcast loads blended in.  Broadcast loads
// and VPBLENDD avoid the shuffle port that VPINSRQ / VINSERTI128 need (the two measure the same on Zen 5).
inline __m256i rows4(const int16_t* table, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    __m256i v = _mm256_castsi128_si256(_mm_loadl_epi64((const __m128i*) (table + (size_t) s0 * 4)));
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(ld64_tab(table, s1)), 0x0C);
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(ld64_tab(table, s2)), 0x30);
    return _mm256_blend_epi32(v, _mm256_set1_epi64x(ld64_tab(table, s3)), 0xC0);
}

template <typename Fn>
inline void dispatch_nt_tq(int nt, Fn&& fn) {
    for (int t0 = 0; t0 < nt; t0 += kTqMaxTokens) {
        const int k = nt - t0 < kTqMaxTokens ? nt - t0 : kTqMaxTokens;
        switch (k) {
            case 1: fn.template operator()<1>(t0); break;
            case 2: fn.template operator()<2>(t0); break;
            case 3: fn.template operator()<3>(t0); break;
            case 4: fn.template operator()<4>(t0); break;
            case 5: fn.template operator()<5>(t0); break;
            case 6: fn.template operator()<6>(t0); break;
            case 7: fn.template operator()<7>(t0); break;
            default: fn.template operator()<8>(t0); break;
        }
    }
}

template <int KB, int NT>
void rows_t_nt(const int16_t* table, const uint8_t* w, size_t row_bytes, int nb, const TqAct* const* a,
               float* const* out, int r0, int r1) {
    constexpr size_t bsz = 2 + 4 * KB;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        if (r + 1 < r1) _mm_prefetch((const char*) (x + row_bytes), _MM_HINT_T0);
        __m128 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (i + 8 < nb) _mm_prefetch((const char*) (x + (size_t) (i + 8) * bsz), _MM_HINT_T0);
            const uint8_t* blk = x + (size_t) i * bsz;
            const uint8_t* qs = blk + 2;
            const uint64_t wr = tq_wrap<KB>(qs);
            __m256i wv[8];   // wv[m] = weights 16m .. 16m+15 (states 4m .. 4m+3)
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
            for (int m = 0; m < 8; ++m)
                wv[m] = rows4(table, tq_state<KB>(qs, wr, 4 * m), tq_state<KB>(qs, wr, 4 * m + 1),
                              tq_state<KB>(qs, wr, 4 * m + 2), tq_state<KB>(qs, wr, 4 * m + 3));
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < NT; ++t) {
                const __m256i* q = (const __m256i*) (a[t]->q + 128 * i);
                const __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(wv[0], _mm256_load_si256(q + 0)),
                                                    _mm256_madd_epi16(wv[1], _mm256_load_si256(q + 1)));
                const __m256i p1 = _mm256_add_epi32(_mm256_madd_epi16(wv[2], _mm256_load_si256(q + 2)),
                                                    _mm256_madd_epi16(wv[3], _mm256_load_si256(q + 3)));
                const __m256i p2 = _mm256_add_epi32(_mm256_madd_epi16(wv[4], _mm256_load_si256(q + 4)),
                                                    _mm256_madd_epi16(wv[5], _mm256_load_si256(q + 5)));
                const __m256i p3 = _mm256_add_epi32(_mm256_madd_epi16(wv[6], _mm256_load_si256(q + 6)),
                                                    _mm256_madd_epi16(wv[7], _mm256_load_si256(q + 7)));
                // per 128-bit lane [p0, p1, p2, p3] partial sums, then the two lanes added: S[0..3], exact
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                const __m128 sc = _mm_mul_ps(dx, _mm_load_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), sc, acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            out[t][r] = hsum_tq4(acc[t]) * (1.0f / 8192.0f);
        }
    }
}

template <int KB>
void rows_t(const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
            int r1) {
    if (!table || !w || !a || !out || nt <= 0 || n < 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    const int nb = n / 128;
    if (nb == 0) {
        for (int r = r0; r < r1; ++r)
            for (int t = 0; t < nt; ++t) out[t][r] = 0.0f;
        return;
    }
    dispatch_nt_tq(nt, [&]<int NT>(int t0) {
        rows_t_nt<KB, NT>(table, w, row_bytes, nb, a + t0, out + t0, r0, r1);
    });
}

// TQP (147-149): 64 pair-steps per 128-value block.  A step's two weights are the FIRST pair of its state
// table row, so 8 states make one YMM of 16 int16 weights, and a 32-value group (16 steps) is two YMM of
// weights against two YMM of activations: VPMADDWD, one exact int32 sum per group, then the four group sums
// go into the same per-token __m128 the other kernels use, so the float part is the scalar kernel's.
inline __m256i pairs8(const int16_t* tab, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t s4,
                      uint32_t s5, uint32_t s6, uint32_t s7) {
    const __m128i a0 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*) (tab + 4 * s0)),
                                          _mm_loadl_epi64((const __m128i*) (tab + 4 * s1)));
    const __m128i a1 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*) (tab + 4 * s2)),
                                          _mm_loadl_epi64((const __m128i*) (tab + 4 * s3)));
    const __m128i a2 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*) (tab + 4 * s4)),
                                          _mm_loadl_epi64((const __m128i*) (tab + 4 * s5)));
    const __m128i a3 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*) (tab + 4 * s6)),
                                          _mm_loadl_epi64((const __m128i*) (tab + 4 * s7)));
    return _mm256_set_m128i(_mm_unpacklo_epi64(a2, a3), _mm_unpacklo_epi64(a0, a1));
}

template <int KB, int NT>
void rows_tqp_nt(const uint8_t* w, size_t row_bytes, int nb, const TqAct* const* a, float* const* out, int r0, int r1) {
    constexpr size_t bsz = 2 + 8 * KB;
    const int16_t* tab = tq_state_table();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        if (r + 1 < r1) _mm_prefetch((const char*) (x + row_bytes), _MM_HINT_T0);
        __m128 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) _mm_prefetch((const char*) (x + (size_t) (i + 6) * bsz), _MM_HINT_T0);
            const uint8_t* blk = x + (size_t) i * bsz;
            uint32_t st[64];
            tq_states_tqp<KB>(blk + 2, st);
            __m256i wv[8];   // wv[2g], wv[2g+1]: the weights of the 32-value group g
#if defined(__GNUC__)
#pragma GCC unroll 4
#endif
            for (int g = 0; g < 4; ++g) {
                const uint32_t* s = st + 16 * g;
                wv[2 * g] = pairs8(tab, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
                wv[2 * g + 1] = pairs8(tab, s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]);
            }
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < NT; ++t) {
                const __m256i* q = (const __m256i*) (a[t]->q + 128 * i);
                const __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(wv[0], _mm256_load_si256(q + 0)),
                                                    _mm256_madd_epi16(wv[1], _mm256_load_si256(q + 1)));
                const __m256i p1 = _mm256_add_epi32(_mm256_madd_epi16(wv[2], _mm256_load_si256(q + 2)),
                                                    _mm256_madd_epi16(wv[3], _mm256_load_si256(q + 3)));
                const __m256i p2 = _mm256_add_epi32(_mm256_madd_epi16(wv[4], _mm256_load_si256(q + 4)),
                                                    _mm256_madd_epi16(wv[5], _mm256_load_si256(q + 5)));
                const __m256i p3 = _mm256_add_epi32(_mm256_madd_epi16(wv[6], _mm256_load_si256(q + 6)),
                                                    _mm256_madd_epi16(wv[7], _mm256_load_si256(q + 7)));
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                const __m128 sc = _mm_mul_ps(dx, _mm_load_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), sc, acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            out[t][r] = hsum_tq4(acc[t]) * (1.0f / 8192.0f);
        }
    }
}

template <int KB>
void rows_tqp_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
                int r1) {
    if (!w || !a || !out || nt <= 0 || n < 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    const int nb = n / 128;
    if (nb == 0) {
        for (int r = r0; r < r1; ++r)
            for (int t = 0; t < nt; ++t) out[t][r] = 0.0f;
        return;
    }
    dispatch_nt_tq(nt, [&]<int NT>(int t0) {
        rows_tqp_nt<KB, NT>(w, row_bytes, nb, a + t0, out + t0, r0, r1);
    });
}

// The form of PR #5873 (STRATA_TQP_AVX2_FAST=1): the states from one 32-bit read each (tq_states_tqp_fast), the eight first-pairs of a
// vector loaded straight from the state table viewed as int32 (a row's first pair = its first int32), and one hadd tree for the four
// group sums, as rows_t.  Every value is the same exact int32 as above, so the output bytes are the same.
template <int KB, int NT>
void rows_tqp_fast_nt(const uint8_t* w, size_t row_bytes, int nb, const TqAct* const* a, float* const* out, int r0,
                      int r1) {
    constexpr size_t bsz = 2 + 8 * KB;
    const int16_t* tab = tq_state_table();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        if (r + 1 < r1) _mm_prefetch((const char*) (x + row_bytes), _MM_HINT_T0);
        __m128 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) _mm_prefetch((const char*) (x + (size_t) (i + 6) * bsz), _MM_HINT_T0);
            const uint8_t* blk = x + (size_t) i * bsz;
            uint32_t st[64];
            tq_states_tqp_fast<KB>(blk + 2, st);
            __m256i wv[8];   // wv[2g], wv[2g+1]: the weights of the 32-value group g
            for (int m = 0; m < 8; ++m) {
                const uint32_t* s = st + 8 * m;
                wv[m] = _mm256_setr_epi32(ld32_tab(tab, s[0]), ld32_tab(tab, s[1]), ld32_tab(tab, s[2]), ld32_tab(tab, s[3]),
                                          ld32_tab(tab, s[4]), ld32_tab(tab, s[5]), ld32_tab(tab, s[6]), ld32_tab(tab, s[7]));
            }
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < NT; ++t) {
                const __m256i* q = (const __m256i*) (a[t]->q + 128 * i);
                __m256i p[4];
                for (int g = 0; g < 4; ++g)
                    p[g] = _mm256_add_epi32(_mm256_madd_epi16(wv[2 * g], _mm256_load_si256(q + 2 * g)),
                                            _mm256_madd_epi16(wv[2 * g + 1], _mm256_load_si256(q + 2 * g + 1)));
                // one hadd tree for the four group sums (as rows_t): lane k = group k, exact int32
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                const __m128 sc = _mm_mul_ps(dx, _mm_load_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), sc, acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            out[t][r] = hsum_tq4(acc[t]) * (1.0f / 8192.0f);
        }
    }
}

template <int KB>
void rows_tqp_fast_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
                     int r1) {
    if (!w || !a || !out || nt <= 0 || n < 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    const int nb = n / 128;
    if (nb == 0) {
        for (int r = r0; r < r1; ++r)
            for (int t = 0; t < nt; ++t) out[t][r] = 0.0f;
        return;
    }
    dispatch_nt_tq(nt, [&]<int NT>(int t0) {
        rows_tqp_fast_nt<KB, NT>(w, row_bytes, nb, a + t0, out + t0, r0, r1);
    });
}

// #5873: off unless STRATA_TQP_AVX2_FAST=1 (checked once per dispatch, never static-cached).
bool tqp_fast_on() noexcept {
    const char* v = std::getenv("STRATA_TQP_AVX2_FAST");
    return v != nullptr && v[0] == '1';
}

}  // namespace

void tq_rows_avx2_tqp(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                      float* const* out, int r0, int r1) {
    if (tqp_fast_on()) {
        if (kb == 5) rows_tqp_fast_t<5>(w, row_bytes, n, a, nt, out, r0, r1);
        else if (kb == 6) rows_tqp_fast_t<6>(w, row_bytes, n, a, nt, out, r0, r1);
        else rows_tqp_fast_t<7>(w, row_bytes, n, a, nt, out, r0, r1);
        return;
    }
    if (kb == 5) rows_tqp_t<5>(w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) rows_tqp_t<6>(w, row_bytes, n, a, nt, out, r0, r1);
    else rows_tqp_t<7>(w, row_bytes, n, a, nt, out, r0, r1);
}

void tq_rows_avx2(int kb, const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                  float* const* out, int r0, int r1) {
    if (kb == 8) rows_t<8>(table, w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) rows_t<6>(table, w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 5) rows_t<5>(table, w, row_bytes, n, a, nt, out, r0, r1);   // experimental TQK5X
    else if (kb == 4) rows_t<4>(table, w, row_bytes, n, a, nt, out, r0, r1);   // experimental TQK4X
    else rows_t<7>(table, w, row_bytes, n, a, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu::tq_detail

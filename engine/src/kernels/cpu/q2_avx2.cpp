// src/kernels/cpu/q2_avx2.cpp - plan v0.3 P6: the Q2_0 expert rows and the activation quantizer for CPUs
// without AVX-512 (Intel Core 12th-14th gen and Core Ultra, AMD Zen 2/3).
//
// Compiled with AVX2 only, so nothing here can fault on those CPUs; the row kernel's AVX-VNNI copy (vpdpbusd, the
// same sums) is compiled under its own target attribute and called only where cpu_avxvnni_ok().  The arithmetic is
// the AVX-512 kernels': codes 0..3 against the int8 activation per 32-value chunk, times the weight scale and the
// chunk scale, minus the weight scale times the chunk's `hx` (the -1 code offset); the quantizer is the scalar rule,
// bit for bit.
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

// STRATA_AVXVNNI (CMake: the compiler has the AVX-VNNI intrinsics), as in iq_avx2.cpp
#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif
#if STRATA_AVXVNNI && (defined(__GNUC__) || defined(__clang__))
#define STRATA_AVXVNNI_FN __attribute__((target("avxvnni")))
#else
#define STRATA_AVXVNNI_FN
#endif
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_Q2_ZEN5_FN __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c")))
#else
#define STRATA_Q2_ZEN5_FN
#endif

namespace strata::kernels::cpu {
namespace {

inline float h2f(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

// 16 bytes of 2-bit codes (value i in byte i/4, bits 2*(i%4)) -> 64 codes in value order, two 32-byte vectors
inline void unpack64(const uint8_t* codes, __m256i& lo, __m256i& hi) {
    const __m128i b = _mm_loadu_si128((const __m128i*) codes);
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i c0 = _mm_and_si128(b, m3);
    const __m128i c1 = _mm_and_si128(_mm_srli_epi16(b, 2), m3);
    const __m128i c2 = _mm_and_si128(_mm_srli_epi16(b, 4), m3);
    const __m128i c3 = _mm_and_si128(_mm_srli_epi16(b, 6), m3);
    const __m128i a0 = _mm_unpacklo_epi8(c0, c1), a1 = _mm_unpacklo_epi8(c2, c3);   // bytes 0..7
    const __m128i b0 = _mm_unpackhi_epi8(c0, c1), b1 = _mm_unpackhi_epi8(c2, c3);   // bytes 8..15
    lo = _mm256_set_m128i(_mm_unpackhi_epi16(a0, a1), _mm_unpacklo_epi16(a0, a1));  // values 0..31
    hi = _mm256_set_m128i(_mm_unpackhi_epi16(b0, b1), _mm_unpacklo_epi16(b0, b1));  // values 32..63
}

// ---- the row kernel, twice: the AVX2 form and the AVX-VNNI one (q2_avx2_rows.inl)
namespace plain {
#define STRATA_ROWS_VNNI 0
#define STRATA_ROWS_FN
#include "q2_avx2_rows.inl"
}  // namespace plain
#if STRATA_AVXVNNI
namespace vnni {
#define STRATA_ROWS_VNNI 1
#define STRATA_ROWS_FN STRATA_AVXVNNI_FN
#include "q2_avx2_rows.inl"
}  // namespace vnni
#endif

// ================================ the "bit-plane" row dot (opt-in: STRATA_Q2_BITPLANE=1) ================================
//
// The kernel above spends, per 32-value chunk and token, a maddubs, a madd, a convert, a scalar d*scale product
// broadcast into an FMA, and a scalar correction FMA; plus a 14-op interleave to unpack 64 codes.  Here:
//
//   * NO INTERLEAVE.  Byte i of a block's 16 code bytes holds the codes of values 4i..4i+3, code k at bits 2k.
//     `(bytes >> 2k) & 3` is therefore "plane k": the codes of values 4i+k, i = 0..15, in byte order.  The
//     activation is permuted ONCE per token (act_quant_q8_1_avx2 -> ActQ::qp) into the same plane order, so
//     plane k meets its activations with no shuffle.  Two blocks share one ymm (one per 128-bit lane).
//   * THE FOUR PLANES ARE SUMMED IN int16, then ONE madd.  |pair| <= 2*3*127 = 762, four planes <= 3048: no
//     saturation.  After the madd, int32 lanes 0-1 of each 128-bit half are values 0..31 of the block (one
//     activation chunk) and lanes 2-3 values 32..63 (the next): the per-chunk scale is a precomputed per-token
//     lane pattern (ActQ::pscale), not a broadcast.
//   * THE -1 CODE OFFSET IS SUBTRACTED IN THE INTEGERS: each lane minus the exact sum of the activations it
//     paired with (ActQ::psum), so sum((c-1)q) is exact and the scalar correction chain is gone.
//   * ONE FMA per two blocks per token: acc += (d0 x4 | d1 x4) * (float(isum) * pscale).
//
// The integer part is exact; only the float summation order differs from the kernel above (last bits).  Every
// token's operations are the same whatever the group width, so a token's rows are bitwise the same alone or in a
// verify window.  It changes the last bits of a Q2_0 expert on AVX2-only CPUs, so it is OFF by default
// (STRATA_Q2_BITPLANE=1 turns it on; unset: the kernel above, exactly as before).
template <int NT>
inline void row_bp_acc(const uint8_t* row, const ActQ* const* a, int npairs, __m256* acc) {
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i didx = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    for (int p = 0; p < npairs; ++p) {
        const uint8_t* blk = row + (size_t) p * 36;
        if (p + 8 < npairs) _mm_prefetch((const char*) (blk + 288), _MM_HINT_T0);
        if (p + 16 < npairs) _mm_prefetch((const char*) (blk + 576), _MM_HINT_T1);
        uint16_t d0, d1;
        std::memcpy(&d0, blk, 2);
        std::memcpy(&d1, blk + 18, 2);
        const __m128 d01 = _mm_cvtph_ps(_mm_cvtsi32_si128((int) ((uint32_t) d0 | ((uint32_t) d1 << 16))));
        const __m256 dp = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(d01), didx);
        const __m256i c = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (blk + 2))),
                                                  _mm_loadu_si128((const __m128i*) (blk + 20)), 1);
        const __m256i c0 = _mm256_and_si256(c, m3);
        const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(c, 2), m3);
        const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(c, 4), m3);
        const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(c, 6), m3);
        for (int t = 0; t < NT; ++t) {
            const int8_t* q = a[t]->qp + (size_t) p * 128;
            if (p + 2 < npairs) _mm_prefetch((const char*) (q + 256), _MM_HINT_T0);
            __m256i s = _mm256_maddubs_epi16(c0, _mm256_load_si256((const __m256i*) q));
            s = _mm256_add_epi16(s, _mm256_maddubs_epi16(c1, _mm256_load_si256((const __m256i*) (q + 32))));
            s = _mm256_add_epi16(s, _mm256_maddubs_epi16(c2, _mm256_load_si256((const __m256i*) (q + 64))));
            s = _mm256_add_epi16(s, _mm256_maddubs_epi16(c3, _mm256_load_si256((const __m256i*) (q + 96))));
            const __m256i i32 = _mm256_sub_epi32(_mm256_madd_epi16(s, ones),
                                                 _mm256_load_si256((const __m256i*) (a[t]->psum + (size_t) p * 8)));
            const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(i32), _mm256_load_ps(a[t]->pscale + (size_t) p * 8));
            acc[t] = _mm256_fmadd_ps(dp, v, acc[t]);
        }
    }
}

#if defined(__GNUC__) || defined(__clang__)
// Zen 5 AVX-512VNNI bit-plane row accumulator: 4 fused vpdpbusd ops directly into int32 (exact same integer sum).
template <int NT> STRATA_Q2_ZEN5_FN
inline void row_bp_acc_zen5(const uint8_t* row, const ActQ* const* a, int npairs, __m256* acc) {
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i didx = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    for (int p = 0; p < npairs; ++p) {
        const uint8_t* blk = row + (size_t) p * 36;
        if (p + 8 < npairs) _mm_prefetch((const char*) (blk + 288), _MM_HINT_T0);
        if (p + 16 < npairs) _mm_prefetch((const char*) (blk + 576), _MM_HINT_T1);
        uint16_t d0, d1;
        std::memcpy(&d0, blk, 2);
        std::memcpy(&d1, blk + 18, 2);
        const __m128 d01 = _mm_cvtph_ps(_mm_cvtsi32_si128((int) ((uint32_t) d0 | ((uint32_t) d1 << 16))));
        const __m256 dp = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(d01), didx);
        const __m256i c = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (blk + 2))),
                                                  _mm_loadu_si128((const __m128i*) (blk + 20)), 1);
        const __m256i c0 = _mm256_and_si256(c, m3);
        const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(c, 2), m3);
        const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(c, 4), m3);
        const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(c, 6), m3);
        for (int t = 0; t < NT; ++t) {
            const int8_t* q = a[t]->qp + (size_t) p * 128;
            if (p + 2 < npairs) _mm_prefetch((const char*) (q + 256), _MM_HINT_T0);
            __m256i s0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), c0, _mm256_load_si256((const __m256i*) q));
            __m256i s1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), c1, _mm256_load_si256((const __m256i*) (q + 32)));
            s0 = _mm256_dpbusd_epi32(s0, c2, _mm256_load_si256((const __m256i*) (q + 64)));
            s1 = _mm256_dpbusd_epi32(s1, c3, _mm256_load_si256((const __m256i*) (q + 96)));
            const __m256i i32 = _mm256_sub_epi32(_mm256_add_epi32(s0, s1),
                                                 _mm256_load_si256((const __m256i*) (a[t]->psum + (size_t) p * 8)));
            const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(i32), _mm256_load_ps(a[t]->pscale + (size_t) p * 8));
            acc[t] = _mm256_fmadd_ps(dp, v, acc[t]);
        }
    }
}

// Zen 5 4-row fused bit-plane accumulator: loads each token's activations once per block-pair across 4 rows
// (exploiting AVX-512's 32 YMM registers; bit-exact per-row accumulation order).
template <int NT> STRATA_Q2_ZEN5_FN
inline void row4_bp_acc_zen5(const uint8_t* w, size_t row_bytes, const ActQ* const* a, int npairs, __m256 acc[4][NT]) {
    for (int k = 0; k < 4; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i didx = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    const uint8_t* r0 = w;
    const uint8_t* r1 = w + row_bytes;
    const uint8_t* r2 = w + 2 * row_bytes;
    const uint8_t* r3 = w + 3 * row_bytes;
    for (int p = 0; p < npairs; ++p) {
        const size_t off = (size_t) p * 36;
        const uint8_t* blks[4] = {r0 + off, r1 + off, r2 + off, r3 + off};
        if (p + 8 < npairs) {
            _mm_prefetch((const char*) (blks[0] + 288), _MM_HINT_T0);
            _mm_prefetch((const char*) (blks[1] + 288), _MM_HINT_T0);
            _mm_prefetch((const char*) (blks[2] + 288), _MM_HINT_T0);
            _mm_prefetch((const char*) (blks[3] + 288), _MM_HINT_T0);
        }
        __m256 dp[4];
        __m256i c0[4], c1[4], c2[4], c3[4];
        for (int k = 0; k < 4; ++k) {
            uint16_t d0, d1;
            std::memcpy(&d0, blks[k], 2);
            std::memcpy(&d1, blks[k] + 18, 2);
            const __m128 d01 = _mm_cvtph_ps(_mm_cvtsi32_si128((int) ((uint32_t) d0 | ((uint32_t) d1 << 16))));
            dp[k] = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(d01), didx);
            const __m256i c = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (blks[k] + 2))),
                _mm_loadu_si128((const __m128i*) (blks[k] + 20)), 1);
            c0[k] = _mm256_and_si256(c, m3);
            c1[k] = _mm256_and_si256(_mm256_srli_epi16(c, 2), m3);
            c2[k] = _mm256_and_si256(_mm256_srli_epi16(c, 4), m3);
            c3[k] = _mm256_and_si256(_mm256_srli_epi16(c, 6), m3);
        }
        for (int t = 0; t < NT; ++t) {
            const int8_t* q = a[t]->qp + (size_t) p * 128;
            if (p + 2 < npairs) _mm_prefetch((const char*) (q + 256), _MM_HINT_T0);
            const __m256i q0 = _mm256_load_si256((const __m256i*) q);
            const __m256i q1 = _mm256_load_si256((const __m256i*) (q + 32));
            const __m256i q2 = _mm256_load_si256((const __m256i*) (q + 64));
            const __m256i q3 = _mm256_load_si256((const __m256i*) (q + 96));
            const __m256i psum = _mm256_load_si256((const __m256i*) (a[t]->psum + (size_t) p * 8));
            const __m256 pscale = _mm256_load_ps(a[t]->pscale + (size_t) p * 8);
            for (int k = 0; k < 4; ++k) {
                __m256i s0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), c0[k], q0);
                __m256i s1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), c1[k], q1);
                s0 = _mm256_dpbusd_epi32(s0, c2[k], q2);
                s1 = _mm256_dpbusd_epi32(s1, c3[k], q3);
                const __m256i i32 = _mm256_sub_epi32(_mm256_add_epi32(s0, s1), psum);
                const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(i32), pscale);
                acc[k][t] = _mm256_fmadd_ps(dp[k], v, acc[k][t]);
            }
        }
    }
}

STRATA_Q2_ZEN5_FN inline float reduce1_zen5(__m256 v) {
    __m256 h = _mm256_hadd_ps(v, v);
    h = _mm256_hadd_ps(h, h);
    return _mm_cvtss_f32(_mm_add_ss(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1)));
}

STRATA_Q2_ZEN5_FN inline __m128 reduce4_zen5(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    return _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
}
#endif

// Every row is reduced with ONE tree, ((x0+x1)+(x2+x3)) + ((x4+x5)+(x6+x7)), whether alone or four at a time (the
// hadd form below computes exactly that per row), so a row's bits do not depend on how the rows were cut into tasks.
inline float reduce1(__m256 v) {
    __m256 h = _mm256_hadd_ps(v, v);
    h = _mm256_hadd_ps(h, h);
    return _mm_cvtss_f32(_mm_add_ss(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1)));
}
inline __m128 reduce4(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    return _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
}

template <int NT>
void rows_bp(const uint8_t* w, size_t row_bytes, int npairs, const ActQ* const* a, float* const* out, int r0, int r1) {
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        alignas(64) __m256 acc[4][NT];
        for (int k = 0; k < 4; ++k) row_bp_acc<NT>(w + (size_t) (r + k) * row_bytes, a, npairs, acc[k]);
        for (int t = 0; t < NT; ++t) _mm_storeu_ps(out[t] + r, reduce4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));
    }
    for (; r < r1; ++r) {
        alignas(64) __m256 acc[NT];
        row_bp_acc<NT>(w + (size_t) r * row_bytes, a, npairs, acc);
        for (int t = 0; t < NT; ++t) out[t][r] = reduce1(acc[t]);
    }
}

#if defined(__GNUC__) || defined(__clang__)
template <int NT> STRATA_Q2_ZEN5_FN
void rows_bp_zen5(const uint8_t* w, size_t row_bytes, int npairs, const ActQ* const* a, float* const* out, int r0, int r1) {
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        alignas(64) __m256 acc[4][NT];
        row4_bp_acc_zen5<NT>(w + (size_t) r * row_bytes, row_bytes, a, npairs, acc);
        for (int t = 0; t < NT; ++t) _mm_storeu_ps(out[t] + r, reduce4_zen5(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));
    }
    for (; r < r1; ++r) {
        alignas(64) __m256 acc[NT];
        row_bp_acc_zen5<NT>(w + (size_t) r * row_bytes, a, npairs, acc);
        for (int t = 0; t < NT; ++t) out[t][r] = reduce1_zen5(acc[t]);
    }
}
#endif

inline bool bitplane_env() noexcept {
    const char* e = std::getenv("STRATA_Q2_BITPLANE");
    return e != nullptr && e[0] == '1';
}

}  // namespace

bool q2_bitplane_enabled() { return bitplane_env(); }

void q2_0_gguf_rows_multi_avx2_v(bool vnni_rows, const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a,
                                 int nt, float* const* out, int r0, int r1) {
    if (!w || !a || !out || nt <= 0 || nblocks <= 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
#if STRATA_AVXVNNI
    if (vnni_rows) {
        vnni::rows_nt(w, row_bytes, nblocks, a, nt, out, r0, r1);
        return;
    }
#endif
    (void) vnni_rows;
    plain::rows_nt(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void q2_0_gguf_rows_multi_avx2_legacy(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                                      float* const* out, int r0, int r1) {
    q2_0_gguf_rows_multi_avx2_v(STRATA_AVXVNNI && cpu_avxvnni_ok(), w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void q2_0_gguf_rows_multi_avx2(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                               float* const* out, int r0, int r1) {
    if (!w || !a || !out || nt <= 0 || nblocks <= 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    bool bp = bitplane_env() && nblocks % 2 == 0;
    for (int t = 0; t < nt && bp; ++t) bp = a[t]->bp_pairs == nblocks / 2;
    if (!bp) {
        q2_0_gguf_rows_multi_avx2_legacy(w, row_bytes, nblocks, a, nt, out, r0, r1);
        return;
    }
    const int np = nblocks / 2;
#if defined(__GNUC__) || defined(__clang__)
    if (cpu_avx512_ok()) {
        for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            switch (k) {
                case 1: rows_bp_zen5<1>(w, row_bytes, np, a + t0, out + t0, r0, r1); break;
                case 2: rows_bp_zen5<2>(w, row_bytes, np, a + t0, out + t0, r0, r1); break;
                case 3: rows_bp_zen5<3>(w, row_bytes, np, a + t0, out + t0, r0, r1); break;
                default: rows_bp_zen5<4>(w, row_bytes, np, a + t0, out + t0, r0, r1); break;
            }
        }
        return;
    }
#endif
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        switch (k) {
            case 1: rows_bp<1>(w, row_bytes, np, a + t0, out + t0, r0, r1); break;
            case 2: rows_bp<2>(w, row_bytes, np, a + t0, out + t0, r0, r1); break;
            case 3: rows_bp<3>(w, row_bytes, np, a + t0, out + t0, r0, r1); break;
            default: rows_bp<4>(w, row_bytes, np, a + t0, out + t0, r0, r1); break;
        }
    }
}

namespace {
// ActQ::qp / psum / pscale from q and scale (see expert.hpp).  One 64-value block: four 16-byte groups, each
// shuffled to plane-major (4 bytes per plane), then a 4x4 dword transpose gives the four 16-byte planes.
void bitplane_image(ActQ& a) {
    if (a.nchunks <= 0 || a.nchunks % 4 != 0) { a.bp_pairs = 0; return; }
    const int nblk = a.nchunks / 2;
    const __m128i shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m128i bias = _mm_set1_epi8((char) 0x80);
    for (int b = 0; b < nblk; ++b) {
        const int8_t* q = a.q + b * 64;
        if (b + 4 < nblk) _mm_prefetch((const char*) (q + 256), _MM_HINT_T0);
        __m128i s[4];
        for (int g = 0; g < 4; ++g) {
            const __m128i v = _mm_loadu_si128((const __m128i*) (q + 16 * g));
            s[g] = _mm_shuffle_epi8(v, shuf);
            // sum of 16 signed bytes: sad of (q ^ 0x80) = sum(q + 128), two 8-byte halves
            const __m128i sad = _mm_sad_epu8(_mm_xor_si128(v, bias), _mm_setzero_si128());
            a.psum[(b >> 1) * 8 + (b & 1) * 4 + g] =
                _mm_cvtsi128_si32(sad) + _mm_extract_epi16(sad, 4) - 16 * 128;
        }
        const __m128i t0 = _mm_unpacklo_epi32(s[0], s[1]), t1 = _mm_unpacklo_epi32(s[2], s[3]);
        const __m128i t2 = _mm_unpackhi_epi32(s[0], s[1]), t3 = _mm_unpackhi_epi32(s[2], s[3]);
        int8_t* dst = a.qp + (b >> 1) * 128 + (b & 1) * 16;
        _mm_store_si128((__m128i*) (dst), _mm_unpacklo_epi64(t0, t1));
        _mm_store_si128((__m128i*) (dst + 32), _mm_unpackhi_epi64(t0, t1));
        _mm_store_si128((__m128i*) (dst + 64), _mm_unpacklo_epi64(t2, t3));
        _mm_store_si128((__m128i*) (dst + 96), _mm_unpackhi_epi64(t2, t3));
    }
    for (int c = 0; c < a.nchunks; ++c) {
        a.pscale[2 * c] = a.scale[c];
        a.pscale[2 * c + 1] = a.scale[c];
    }
    a.bp_pairs = nblk / 2;
}

#if defined(__GNUC__) || defined(__clang__)
// Zen 5 native 512-bit AVX-512 activation quantizer (bit-identical rounding & clamping to scalar/AVX2).
STRATA_Q2_ZEN5_FN void act_quant_q8_1_zen5(const float* x, ActQ& a) {
    const __m512i absmask = _mm512_set1_epi32(0x7fffffff);
    const __m512 half = _mm512_set1_ps(0.5f), mhalf = _mm512_set1_ps(-0.5f), zero = _mm512_setzero_ps();
    const __m512i lo = _mm512_set1_epi32(-127), hi = _mm512_set1_epi32(127);
    for (int k = 0; k < a.nchunks; ++k) {
        const float* xb = x + k * QKA;
        if (k + 2 < a.nchunks) _mm_prefetch((const char*) (xb + 2 * QKA), _MM_HINT_T0);
        const __m512 v0 = _mm512_loadu_ps(xb);
        const __m512 v1 = _mm512_loadu_ps(xb + 16);
        const __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), absmask));
        const __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), absmask));
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512 t0 = _mm512_mul_ps(v0, vinv);
        const __m512 t1 = _mm512_mul_ps(v1, vinv);
        const __m512 r0 = _mm512_add_ps(t0, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(t0, zero, _CMP_GE_OQ), mhalf, half));
        const __m512 r1 = _mm512_add_ps(t1, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(t1, zero, _CMP_GE_OQ), mhalf, half));
        const __m512i q0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvttps_epi32(r0), lo), hi);
        const __m512i q1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvttps_epi32(r1), lo), hi);
        _mm_storeu_si128((__m128i*) (a.q + k * QKA),      _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128((__m128i*) (a.q + k * QKA + 16), _mm512_cvtepi32_epi8(q1));
        const int32_t total = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
        a.scale[k] = s;
        a.sum[k] = total;
        a.hx[k] = s * (float) total;
    }
}
#endif
}  // namespace

void act_quant_q8_1_avx2(const float* x, int n, ActQ& a) {
    if (!x || n <= 0) {
        a.nchunks = 0;
        a.bp_pairs = 0;
        return;
    }
    a.nchunks = std::min(n / QKA, MAXC);
    const bool bp = bitplane_env();
#if defined(__GNUC__) || defined(__clang__)
    if (cpu_avx512_ok()) {
        act_quant_q8_1_zen5(x, a);
        if (bp) bitplane_image(a);
        else a.bp_pairs = 0;
        return;
    }
#endif
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 half = _mm256_set1_ps(0.5f), mhalf = _mm256_set1_ps(-0.5f), zero = _mm256_setzero_ps();
    const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int k = 0; k < a.nchunks; ++k) {
        const float* xb = x + k * QKA;
        if (k + 2 < a.nchunks) _mm_prefetch((const char*) (xb + 2 * QKA), _MM_HINT_T0);
        __m256 v[4];
        __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) {
            v[i] = _mm256_loadu_ps(xb + 8 * i);
            m = _mm256_max_ps(m, _mm256_and_ps(v[i], absmask));
        }
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        const float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        const __m256 vinv = _mm256_set1_ps(inv);
        __m256i qv[4];
        __m256i sum = _mm256_setzero_si256();
        for (int i = 0; i < 4; ++i) {
            const __m256 t = _mm256_mul_ps(v[i], vinv);
            const __m256 r = _mm256_add_ps(t, _mm256_blendv_ps(mhalf, half, _mm256_cmp_ps(t, zero, _CMP_GE_OQ)));
            __m256i q = _mm256_cvttps_epi32(r);
            q = _mm256_min_epi32(_mm256_max_epi32(q, lo), hi);
            sum = _mm256_add_epi32(sum, q);
            qv[i] = q;
        }
        const __m256i p16a = _mm256_packs_epi32(qv[0], qv[1]);
        const __m256i p16b = _mm256_packs_epi32(qv[2], qv[3]);
        const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
        _mm256_storeu_si256((__m256i*) (a.q + k * QKA), p8);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        const int32_t total = _mm_cvtsi128_si32(s4);
        a.scale[k] = s;
        a.sum[k] = total;
        a.hx[k] = s * (float) total;
    }
    if (bp) bitplane_image(a);   // the image costs a pass per token: only when its kernel will read it
    else a.bp_pairs = 0;
}

}  // namespace strata::kernels::cpu

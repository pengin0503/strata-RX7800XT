// src/q4lite/q4_moe_cpu.cpp - see q4_moe_cpu.hpp.  Build this file WITHOUT floating-point contraction beyond the explicit fmaf calls (the CMake does: -ffp-contract=off, /fp:precise).
// Optimized for AMD Ryzen 7 9700X (Zen 5: AVX-512, AVX-512 VNNI, F16C, FMA) with bit-identical IEEE-754 FMA accumulation order and zero per-token heap allocations.
#include "q4_moe_cpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::q4lite::cpu {

float half_to_float(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {
            exp = 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

const uint8_t* e8p_table() {
    alignas(64) static const std::array<uint8_t, 2048> t = [] {
        std::array<uint8_t, 2048> v{};
        build_e8p_codebook(v.data());
        return v;
    }();
    return t.data();
}

void sb_decode_raw(int code, const uint8_t* blk, int32_t q[256], float eff[4], const uint8_t* e8p) {
    const float D = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
    constexpr float kInv255 = 1.0f / 255.0f;
    for (int g = 0; g < 4; ++g) eff[g] = D * (static_cast<float>(blk[2 + g]) * kInv255);
    const uint8_t* pl = blk + 6;
    switch (code) {
    case 1:
        for (int i = 0; i < 256; ++i) {
            int b = pl[i / 5];
            for (int k = i % 5; k > 0; --k) b /= 3;
            q[i] = (b % 3) - 1;
        }
        break;
    case 2:
        for (int i = 0; i < 64; ++i) {
            const uint8_t v = pl[i];
            q[4 * i + 0] = v & 3;
            q[4 * i + 1] = (v >> 2) & 3;
            q[4 * i + 2] = (v >> 4) & 3;
            q[4 * i + 3] = (v >> 6) & 3;
        }
        break;
    case 3:
        for (int i = 0; i < 256; ++i) q[i] = ((pl[i >> 2] >> (2 * (i & 3))) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2);
        break;
    case 4: {
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m128i mask = _mm_set1_epi8(0x0F);
        for (int i = 0; i < 128; i += 16) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + i));
            const __m128i lo = _mm_and_si128(v, mask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
            const __m128i p0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i p1 = _mm_unpackhi_epi8(lo, hi);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(q + 2 * i), _mm512_cvtepu8_epi32(p0));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(q + 2 * i + 16), _mm512_cvtepu8_epi32(p1));
        }
#else
        for (int i = 0; i < 128; ++i) {
            const uint8_t v = pl[i];
            q[2 * i + 0] = v & 15;
            q[2 * i + 1] = v >> 4;
        }
#endif
        break;
    }
    case 5:
        for (int i = 0; i < 256; ++i) q[i] = ((i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15)) | (((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4);
        break;
    case 6:
        for (int i = 0; i < 256; ++i) q[i] = ((i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15)) | (((pl[128 + (i >> 2)] >> (2 * (i & 3))) & 3) << 4);
        break;
    case 7: {
        const uint8_t* tab = e8p ? e8p : e8p_table();
        for (int l = 0; l < 32; ++l) {
            const uint8_t* row_tab = tab + static_cast<size_t>(pl[2 * l]) * 8;
            const int sg = pl[2 * l + 1];
            int32_t* dst = q + 8 * l;
            for (int j = 0; j < 8; ++j) {
                const int m = row_tab[j];
                dst[j] = ((sg >> j) & 1) ? -m : m;
            }
        }
        break;
    }
    case 8: {
#if defined(__AVX512F__)
        for (int i = 0; i < 256; i += 16) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + i));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(q + i), _mm512_cvtepi8_epi32(v));
        }
#else
        for (int i = 0; i < 256; ++i) q[i] = static_cast<int8_t>(pl[i]);
#endif
        break;
    }
    default:
        std::memset(q, 0, 256 * sizeof(int32_t));
        break;
    }
}

void decode_row(int code, const uint8_t* row, int K, float* w, const uint8_t* e8p) {
    const int sbb = sb_bytes(code);
    const float half = sk_half(code);
    for (int sb = 0; sb < K / 256; ++sb) {
        alignas(64) int32_t q[256];
        float eff[4];
        sb_decode_raw(code, row + static_cast<size_t>(sb) * sbb, q, eff, e8p);
#if defined(__AVX512F__)
        const __m512 vhalf = _mm512_set1_ps(half);
        for (int g = 0; g < 4; ++g) {
            const __m512 veff = _mm512_set1_ps(eff[g]);
            for (int i = 0; i < 64; i += 16) {
                const __m512i qi = _mm512_load_si512(reinterpret_cast<const __m512i*>(q + g * 64 + i));
                const __m512 qf = _mm512_sub_ps(_mm512_cvtepi32_ps(qi), vhalf);
                _mm512_storeu_ps(w + sb * 256 + g * 64 + i, _mm512_mul_ps(qf, veff));
            }
        }
#else
        for (int i = 0; i < 256; ++i) w[sb * 256 + i] = (static_cast<float>(q[i]) - half) * eff[i >> 6];
#endif
    }
}

float dot_row(int code, const uint8_t* row, int K, const float* x, const uint8_t* e8p) {
    const int sbb = sb_bytes(code);
    const float half = sk_half(code);
    alignas(64) float lane[32] = {};
    const int n_sb = K / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        if (sb + 1 < n_sb) {
            __builtin_prefetch(row + static_cast<size_t>(sb + 1) * sbb, 0, 1);
            __builtin_prefetch(x + (sb + 1) * 256, 0, 1);
        }
        alignas(64) int32_t q[256];
        float eff[4];
        sb_decode_raw(code, row + static_cast<size_t>(sb) * sbb, q, eff, e8p);
        const float* xs = x + sb * 256;
        for (int l = 0; l < 32; ++l) {
            const int32_t* ql = q + 8 * l;
            const float* xl = xs + 8 * l;
            float s = 0.0f;
            for (int j = 0; j < 8; ++j) s = std::fmaf(static_cast<float>(ql[j]) - half, xl[j], s);
            lane[l] = std::fmaf(eff[l >> 3], s, lane[l]);
        }
    }
    for (int o = 16; o >= 1; o >>= 1)
        for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
    return lane[0];
}

float dot_row_q8(int code, const uint8_t* row, int K, const Q8Block* xq, const uint8_t* e8p) {
    const int sbb = sb_bytes(code);
    const float half = sk_half(code);
    const bool sgn = code_signed(code);
    alignas(64) float lane[32] = {};
    const int n_sb = K / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        if (sb + 1 < n_sb) {
            __builtin_prefetch(row + static_cast<size_t>(sb + 1) * sbb, 0, 1);
            __builtin_prefetch(xq + (sb + 1) * 4, 0, 1);
        }
        alignas(64) int32_t q[256];
        float eff[4];
        sb_decode_raw(code, row + static_cast<size_t>(sb) * sbb, q, eff, e8p);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m512i vzero = _mm512_setzero_si512();
        for (int g = 0; g < 4; ++g) {
            const Q8Block& xb = xq[sb * 4 + g];
            const int32_t* qg = q + g * 64;
            alignas(64) int32_t isum8[8];
            if (!sgn) {
                // Unsigned codes 2..6: q in [0..63] fits in uint8_t, xb.qs is int8_t -> single Zen 5 AVX-512 VNNI vpdpbusd.
                alignas(64) uint8_t wb[64];
                _mm_store_si128(reinterpret_cast<__m128i*>(wb + 0), _mm512_cvtepi32_epi8(_mm512_load_si512(reinterpret_cast<const __m512i*>(qg + 0))));
                _mm_store_si128(reinterpret_cast<__m128i*>(wb + 16), _mm512_cvtepi32_epi8(_mm512_load_si512(reinterpret_cast<const __m512i*>(qg + 16))));
                _mm_store_si128(reinterpret_cast<__m128i*>(wb + 32), _mm512_cvtepi32_epi8(_mm512_load_si512(reinterpret_cast<const __m512i*>(qg + 32))));
                _mm_store_si128(reinterpret_cast<__m128i*>(wb + 48), _mm512_cvtepi32_epi8(_mm512_load_si512(reinterpret_cast<const __m512i*>(qg + 48))));
                const __m512i vw = _mm512_load_si512(reinterpret_cast<const __m512i*>(wb));
                const __m512i vx = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xb.qs));
                const __m512i p16 = _mm512_dpbusd_epi32(vzero, vw, vx);
                alignas(64) int32_t p[16];
                _mm512_store_si512(reinterpret_cast<__m512i*>(p), p16);
                for (int k = 0; k < 8; ++k) isum8[k] = p[2 * k] + p[2 * k + 1];
            } else {
                // Signed codes 1, 7, 8: q in [-128..127], xb.qs in [-127..127] -> exact int16->int32 madd (zero overflow).
                alignas(64) int8_t wb[64];
                _mm_store_si128(reinterpret_cast<__m128i*>(wb + 0), _mm512_cvtepi32_epi8(_mm512_load_si512(reinterpret_cast<const __m512i*>(qg + 0))));
                _mm_store_si128(reinterpret_cast<__m128i*>(wb + 16), _mm512_cvtepi32_epi8(_mm512_load_si512(reinterpret_cast<const __m512i*>(qg + 16))));
                _mm_store_si128(reinterpret_cast<__m128i*>(wb + 32), _mm512_cvtepi32_epi8(_mm512_load_si512(reinterpret_cast<const __m512i*>(qg + 32))));
                _mm_store_si128(reinterpret_cast<__m128i*>(wb + 48), _mm512_cvtepi32_epi8(_mm512_load_si512(reinterpret_cast<const __m512i*>(qg + 48))));
                const __m512i w0 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(wb + 0)));
                const __m512i x0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0)));
                const __m512i w1 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(wb + 32)));
                const __m512i x1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32)));
                const __m512i m0 = _mm512_madd_epi16(w0, x0);
                const __m512i m1 = _mm512_madd_epi16(w1, x1);
                alignas(64) int32_t p0[16], p1[16];
                _mm512_store_si512(reinterpret_cast<__m512i*>(p0), m0);
                _mm512_store_si512(reinterpret_cast<__m512i*>(p1), m1);
                for (int k = 0; k < 4; ++k) {
                    isum8[k] = (p0[4 * k] + p0[4 * k + 1]) + (p0[4 * k + 2] + p0[4 * k + 3]);
                    isum8[4 + k] = (p1[4 * k] + p1[4 * k + 1]) + (p1[4 * k + 2] + p1[4 * k + 3]);
                }
            }
            const __m256 visum = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(isum8)));
            __m256 vlane = _mm256_load_ps(lane + g * 8);
            if (sgn) {
                const __m256 vsc = _mm256_set1_ps(eff[g] * xb.d);
                vlane = _mm256_fmadd_ps(vsc, visum, vlane);
            } else {
                const __m256 vxd = _mm256_set1_ps(xb.d);
                const __m256 vbias = _mm256_set1_ps(-((half * 0.125f) * xb.s));
                const __m256 vt = _mm256_fmadd_ps(vxd, visum, vbias);
                vlane = _mm256_fmadd_ps(_mm256_set1_ps(eff[g]), vt, vlane);
            }
            _mm256_store_ps(lane + g * 8, vlane);
        }
#else
        for (int l = 0; l < 32; ++l) {
            const int g = l >> 3;
            const Q8Block& xb = xq[sb * 4 + g];
            int32_t isum = 0;
            const int32_t* ql = q + 8 * l;
            const int8_t* xqs = xb.qs + (l & 7) * 8;
            for (int j = 0; j < 8; ++j) isum += ql[j] * static_cast<int32_t>(xqs[j]);
            if (sgn) {
                lane[l] = std::fmaf(eff[g] * xb.d, static_cast<float>(isum), lane[l]);
            } else {
                const float t = std::fmaf(xb.d, static_cast<float>(isum), -((half * 0.125f) * xb.s));
                lane[l] = std::fmaf(eff[g], t, lane[l]);
            }
        }
#endif
    }
    for (int o = 16; o >= 1; o >>= 1)
        for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
    return lane[0];
}

void quant_q8(const float* x, Q8Block* out, int K) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 vsign = _mm512_set1_ps(-0.0f);
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmax = _mm512_set1_epi32(127);
    for (int b = 0; b < K / 64; ++b) {
        const float* xb = x + b * 64;
        const __m512 v0 = _mm512_loadu_ps(xb + 0);
        const __m512 v1 = _mm512_loadu_ps(xb + 16);
        const __m512 v2 = _mm512_loadu_ps(xb + 32);
        const __m512 v3 = _mm512_loadu_ps(xb + 48);
        const __m512 m01 = _mm512_max_ps(_mm512_andnot_ps(vsign, v0), _mm512_andnot_ps(vsign, v1));
        const __m512 m23 = _mm512_max_ps(_mm512_andnot_ps(vsign, v2), _mm512_andnot_ps(vsign, v3));
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(m01, m23));
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512i q0 = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, _mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv))));
        const __m512i q1 = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, _mm512_cvtps_epi32(_mm512_mul_ps(v1, vinv))));
        const __m512i q2 = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, _mm512_cvtps_epi32(_mm512_mul_ps(v2, vinv))));
        const __m512i q3 = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, _mm512_cvtps_epi32(_mm512_mul_ps(v3, vinv))));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 0), _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm512_cvtepi32_epi8(q1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 32), _mm512_cvtepi32_epi8(q2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 48), _mm512_cvtepi32_epi8(q3));
        const __m512i qsum_v = _mm512_add_epi32(_mm512_add_epi32(q0, q1), _mm512_add_epi32(q2, q3));
        const int qsum = _mm512_reduce_add_epi32(qsum_v);
        out[b].d = d;
        out[b].s = d * static_cast<float>(qsum);
    }
#else
    for (int b = 0; b < K / 64; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) amax = std::fmax(amax, std::fabs(x[b * 64 + i]));
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int qsum = 0;
        for (int i = 0; i < 64; ++i) {
            int q = static_cast<int>(std::nearbyint(x[b * 64 + i] * inv));
            q = std::max(-127, std::min(127, q));
            out[b].qs[i] = static_cast<int8_t>(q);
            qsum += q;
        }
        out[b].d = d;
        out[b].s = d * static_cast<float>(qsum);
    }
#endif
}

void fwht128(const float* x, float* y, int K) {
    for (int b = 0; b < K / 128; ++b) {
        alignas(64) float v[128];
        std::memcpy(v, x + b * 128, 128 * sizeof(float));
        for (int h = 1; h < 16; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
#if defined(__AVX512F__)
        // Stages h = 16, 32, 64 and final scaling execute entirely in 8 Zen 5 ZMM registers (bit-identical order).
        __m512 r0 = _mm512_load_ps(v + 0), r1 = _mm512_load_ps(v + 16);
        __m512 r2 = _mm512_load_ps(v + 32), r3 = _mm512_load_ps(v + 48);
        __m512 r4 = _mm512_load_ps(v + 64), r5 = _mm512_load_ps(v + 80);
        __m512 r6 = _mm512_load_ps(v + 96), r7 = _mm512_load_ps(v + 112);
        auto bfly = [](__m512& a, __m512& c) {
            const __m512 t = _mm512_add_ps(a, c);
            c = _mm512_sub_ps(a, c);
            a = t;
        };
        // h = 16
        bfly(r0, r1); bfly(r2, r3); bfly(r4, r5); bfly(r6, r7);
        // h = 32
        bfly(r0, r2); bfly(r1, r3); bfly(r4, r6); bfly(r5, r7);
        // h = 64
        bfly(r0, r4); bfly(r1, r5); bfly(r2, r6); bfly(r3, r7);
        const __m512 vn = _mm512_set1_ps(kNorm128);
        float* yb = y + b * 128;
        _mm512_storeu_ps(yb + 0, _mm512_mul_ps(r0, vn));
        _mm512_storeu_ps(yb + 16, _mm512_mul_ps(r1, vn));
        _mm512_storeu_ps(yb + 32, _mm512_mul_ps(r2, vn));
        _mm512_storeu_ps(yb + 48, _mm512_mul_ps(r3, vn));
        _mm512_storeu_ps(yb + 64, _mm512_mul_ps(r4, vn));
        _mm512_storeu_ps(yb + 80, _mm512_mul_ps(r5, vn));
        _mm512_storeu_ps(yb + 96, _mm512_mul_ps(r6, vn));
        _mm512_storeu_ps(yb + 112, _mm512_mul_ps(r7, vn));
#else
        for (int h = 16; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
        for (int i = 0; i < 128; ++i) y[b * 128 + i] = v[i] * kNorm128;
#endif
    }
}

void expert_gu(const ExpertSlab& e, int D, int I, const float* x_rot, bool q8, float* gu, const uint8_t* e8p) {
    const int sbb = sb_bytes(e.gu_code);
    const uint8_t* W = e.body + 2 * I;
    const size_t row_stride = static_cast<size_t>(D / 256) * sbb;
    alignas(64) Q8Block xq_stack[128];   // zero heap alloc for D <= 8192
    Q8Block* xq_ptr = xq_stack;
    if (q8) {
        const size_t nb = static_cast<size_t>(D / 64);
        if (nb > 128) {
            static thread_local std::vector<Q8Block> xq_heap;
            xq_heap.resize(nb);
            xq_ptr = xq_heap.data();
        }
        quant_q8(x_rot, xq_ptr, D);
    }
    const int n_rows = 2 * I;
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * row_stride;
        if (r + 1 < n_rows) __builtin_prefetch(row + row_stride, 0, 1);
        gu[r] = q8 ? dot_row_q8(e.gu_code, row, D, xq_ptr, e8p) : dot_row(e.gu_code, row, D, x_rot, e8p);
    }
}

void expert_act(const ExpertSlab& e, int I, const float* gu, float lim, bool post_silu, float* act) {
    const int ps = post_silu ? 1 : 0;
    for (int i = 0; i < I; ++i) {
        const uint16_t h = static_cast<uint16_t>(e.body[2 * i] | (e.body[2 * i + 1] << 8));
        act[i] = q4_swiglu(gu[i], gu[I + i], lim, ps) / half_to_float(h);
    }
    fwht128(act, act, I);
}

void expert_dn(const ExpertSlab& e, int D, int I, const float* act, bool q8, float* ye, const uint8_t* e8p) {
    const int sbb = sb_bytes(e.dn_code);
    const uint8_t* W = e.body + e.dn_off;
    const size_t row_stride = static_cast<size_t>(I / 256) * sbb;
    alignas(64) Q8Block aq_stack[128];   // zero heap alloc for I <= 8192
    Q8Block* aq_ptr = aq_stack;
    if (q8) {
        const size_t nb = static_cast<size_t>(I / 64);
        if (nb > 128) {
            static thread_local std::vector<Q8Block> aq_heap;
            aq_heap.resize(nb);
            aq_ptr = aq_heap.data();
        }
        quant_q8(act, aq_ptr, I);
    }
    for (int r = 0; r < D; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * row_stride;
        if (r + 1 < D) __builtin_prefetch(row + row_stride, 0, 1);
        ye[r] = q8 ? dot_row_q8(e.dn_code, row, I, aq_ptr, e8p) : dot_row(e.dn_code, row, I, act, e8p);
    }
}

void expert_forward(const ExpertSlab& e, int D, int I, const float* x_rot, float lim, bool post_silu, bool q8, float* ye, const uint8_t* e8p) {
    alignas(64) float gu_stack[8192];
    alignas(64) float act_stack[4096];
    float* gu_ptr = gu_stack;
    float* act_ptr = act_stack;
    if (2 * I > 8192) {
        static thread_local std::vector<float> gu_heap;
        gu_heap.resize(static_cast<size_t>(2 * I));
        gu_ptr = gu_heap.data();
    }
    if (I > 4096) {
        static thread_local std::vector<float> act_heap;
        act_heap.resize(static_cast<size_t>(I));
        act_ptr = act_heap.data();
    }
    expert_gu(e, D, I, x_rot, q8, gu_ptr, e8p);
    expert_act(e, I, gu_ptr, lim, post_silu, act_ptr);
    expert_dn(e, D, I, act_ptr, q8, ye, e8p);
}

}  // namespace strata::q4lite::cpu

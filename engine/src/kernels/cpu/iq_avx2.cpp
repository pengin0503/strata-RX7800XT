// src/kernels/cpu/iq_avx2.cpp - the i-quant expert rows in 256-bit lanes, several tokens at once.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).  IQ1_M stays on ggml-cpu.
// This file is compiled for AVX2 and must not run anything before the engine's cpu_avx2_ok() check: no runtime
// initializer at namespace scope (#391, 016ea2e), the switches are read on first use.
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "ple_avx2_wired_bridge.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif
#if STRATA_AVXVNNI && (defined(__GNUC__) || defined(__clang__))
#define STRATA_AVXVNNI_FN __attribute__((target("avxvnni")))
#else
#define STRATA_AVXVNNI_FN
#endif
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_ZEN5_512_FN __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")))
#else
#define STRATA_ZEN5_512_FN
#endif

namespace strata::kernels::cpu {
namespace {

// 64-byte aligned grow-only thread-local scratch buffer (zero heap reallocations & zero re-zeroing in steady state).
template <typename T>
struct AlignedScratch {
    T* ptr = nullptr;
    size_t cap = 0;

    AlignedScratch() = default;
    AlignedScratch(const AlignedScratch&) = delete;
    AlignedScratch& operator=(const AlignedScratch&) = delete;
    ~AlignedScratch() {
        if (ptr) ::operator delete[](ptr, std::align_val_t{64});
    }
    T* ensure(size_t n) {
        if (n > cap) {
            if (n > std::numeric_limits<size_t>::max() - 63u) throw std::bad_alloc();
            const size_t new_cap = (n + 63u) & ~size_t(63u);
            if (new_cap > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::bad_alloc();
            T* new_ptr = static_cast<T*>(::operator new[](new_cap * sizeof(T), std::align_val_t{64}));
            if (ptr) ::operator delete[](ptr, std::align_val_t{64});
            ptr = new_ptr;
            cap = new_cap;
        }
        return ptr;
    }
};

inline float h2f(uint16_t h) {
    if ((h & 0x7C00u) == 0x7C00u) return 0.0f;
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// Shared bit-selector expansion: 32 sign bits already broadcast to bytes -> 32 bytes of -1 (bit set) / +1.
inline __m256i expand_sign_bits(__m256i bits) {
    const __m256i sel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel), _mm256_set1_epi8(1));
}

// 32 sign bits -> 32 bytes of -1 (bit set) / +1 using a single broadcast + 256-bit shuffle.
inline __m256i sgn_vec(uint32_t m) {
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                          2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    return expand_sign_bits(_mm256_shuffle_epi8(_mm256_set1_epi32((int) m), shuf));
}

inline __m256i sgn_vec_at(const uint8_t* p) { return sgn_vec(u32(p)); }

// The two 16-value scales of one 32-value half (IQ2_XS, IQ2_S): int16 lanes 0-7 = a, 8-15 = b.
inline __m256i sc16(int a, int b) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16((short) a)),
                                   _mm_set1_epi16((short) b), 1);
}
inline __m256i sc32(int s) { return _mm256_set1_epi16((short) s); }

// Compile-time tables (constexpr, 64-byte aligned for Zen 5 L1D cache lines; zero static constructors).
struct EvenSigns {
    uint64_t v[128];
    constexpr EvenSigns() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) r |= (uint64_t) (((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            v[i] = r;
        }
    }
};
alignas(64) static constexpr EvenSigns even_signs{};
static_assert(even_signs.v[0] == 0x0101010101010101ull && even_signs.v[1] == 0xFF010101010101FFull,
              "keven_signs_q2xs: byte k = 0xFF when bit k of ksigns_iq2xs[i] is set");

struct HiSpread {
    uint64_t iq3s[256];
    uint64_t iq2s[256];
    constexpr HiSpread() : iq3s{}, iq2s{} {
        for (int h = 0; h < 256; ++h) {
            uint64_t r3 = 0, r2 = 0;
            for (int k = 0; k < 8; ++k) r3 |= (uint64_t) ((h >> k) & 1) << (8 * k);
            for (int k = 0; k < 4; ++k) r2 |= (uint64_t) ((h >> (2 * k)) & 3) << (8 * k);
            iq3s[h] = r3;
            iq2s[h] = r2;
        }
    }
};
alignas(64) static constexpr HiSpread hi_spread{};
static_assert(hi_spread.iq3s[0x81] == 0x0100000000000001ull && hi_spread.iq2s[0xE4] == 0x0000000003020100ull,
              "hi_spread: one high-bit group per index byte");

struct ScaleVecs {
    int16_t s32[16][16];
    int16_t s16[256][16];
    constexpr ScaleVecs() : s32{}, s16{} {
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) s32[s][l] = (int16_t) (2 * s + 1);
        for (int b = 0; b < 256; ++b)
            for (int l = 0; l < 8; ++l) {
                s16[b][l] = (int16_t) (2 * (b & 15) + 1);
                s16[b][l + 8] = (int16_t) (2 * (b >> 4) + 1);
            }
    }
};
alignas(64) static constexpr ScaleVecs scale_vecs{};
static_assert(scale_vecs.s32[15][0] == 31 && scale_vecs.s16[0x2F][7] == 31 && scale_vecs.s16[0x2F][8] == 5,
              "scale_vecs: 2s+1, low nibble in lanes 0-7");

inline __m256i scale_vec(const int16_t* lanes) { return _mm256_load_si256((const __m256i*) lanes); }

inline __m256i even_signs_scalar4(uint32_t w) {
    return _mm256_set_epi64x((long long) even_signs.v[(w >> 21) & 127], (long long) even_signs.v[(w >> 14) & 127],
                             (long long) even_signs.v[(w >> 7) & 127], (long long) even_signs.v[w & 127]);
}

inline __m256i decode_iq4nl_32(__m128i values, __m128i bits, __m128i m4) {
    return _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits, m4))),
        _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)), 1);
}

inline void grid_indices(const uint8_t* q, uint64_t hi, uint16_t* sp) {
    _mm_storeu_si128((__m128i*) sp, _mm_unpacklo_epi8(_mm_cvtsi64_si128((long long) u64(q)),
                                                      _mm_cvtsi64_si128((long long) hi)));
}

inline float hsum8(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

int prefetch_distance() {
    static const int kCached = []() {
        const char* v = std::getenv("STRATA_IQ_PREFETCH");
        if (!v || !*v) return 2048;
        char* end = nullptr;
        const long d = std::strtol(v, &end, 10);
        if (end == v) return 2048;
        return d < 0 ? 0 : (d > 65536 ? 65536 : static_cast<int>(d));
    }();
    return kCached;
}

// Dual-level Zen 5 L1D (48 KiB) + L2 (1 MiB) software prefetch.
inline void rows_ahead(const uint8_t* blk, int pf) {
    if (pf <= 0) return;
    _mm_prefetch((const char*) blk + pf, _MM_HINT_T0);
    _mm_prefetch((const char*) blk + pf + 64, _MM_HINT_T0);
    _mm_prefetch((const char*) blk + pf * 2, _MM_HINT_T1);
    _mm_prefetch((const char*) blk + pf * 2 + 64, _MM_HINT_T1);
}

// ---- per format: one 32-value half (values 64*j + 32*half .. +31) -> grid magnitudes, sign vector, scales
template <int TY> struct Fmt32;

template <> struct Fmt32<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t w0 = u32(q), w1 = u32(q + 4);
        g = _mm256_set_epi64x((long long) iq2xxs_grid[w0 >> 24], (long long) iq2xxs_grid[(w0 >> 16) & 255],
                              (long long) iq2xxs_grid[(w0 >> 8) & 255], (long long) iq2xxs_grid[w0 & 255]);
        sgn = even_signs_scalar4(w1);
        sc = sc32(2 * (int) (w1 >> 28) + 1);
    }
};

template <> struct Fmt32<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        alignas(16) uint16_t v[8];
        std::memcpy(v, b + 2 + 16 * j, 16);
        const int o = 4 * half;
        g = _mm256_set_epi64x((long long) iq2xs_grid[v[o + 3] & 511], (long long) iq2xs_grid[v[o + 2] & 511],
                              (long long) iq2xs_grid[v[o + 1] & 511], (long long) iq2xs_grid[v[o] & 511]);
        uint32_t s = 0;
        for (int l = 0; l < 4; ++l) s |= (uint32_t) ksigns_iq2xs[v[o + l] >> 9] << (8 * l);
        sgn = sgn_vec(s);
        const uint8_t sb = b[66 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        alignas(16) uint16_t sp[8];
        grid_indices(b + 2 + 8 * j + 4 * half, hi_spread.iq2s[b[66 + 2 * j + half]], sp);
        g = _mm256_set_epi64x((long long) iq2s_grid[sp[3]], (long long) iq2s_grid[sp[2]],
                              (long long) iq2s_grid[sp[1]], (long long) iq2s_grid[sp[0]]);
        sgn = sgn_vec_at(b + 2 + 32 + 8 * j + 4 * half);
        sc = scale_vec(scale_vecs.s16[b[74 + 2 * j + half]]);
    }
};

template <> struct Fmt32<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_set_epi32((int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t w = u32(b + 2 + 64 + 8 * j + 4 * half);
        sgn = even_signs_scalar4(w);
        sc = sc32(2 * (int) (w >> 28) + 1);
    }
};

template <> struct Fmt32<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
        alignas(16) uint16_t sp[8];
        grid_indices(q, hi_spread.iq3s[h], sp);
        g = _mm256_set_epi32((int) iq3s_grid[sp[7]], (int) iq3s_grid[sp[6]], (int) iq3s_grid[sp[5]], (int) iq3s_grid[sp[4]],
                             (int) iq3s_grid[sp[3]], (int) iq3s_grid[sp[2]], (int) iq3s_grid[sp[1]], (int) iq3s_grid[sp[0]]);
        sgn = sgn_vec_at(b + 74 + 8 * j + 4 * half);
        const uint8_t s = b[106 + j];
        sc = scale_vec(scale_vecs.s32[half ? s >> 4 : s & 15]);
    }
};

// ---- the gathered decodes (STRATA_IQ256_GATHER): bit-identical to each format's Fmt32
inline __m256i sgn_half(const uint8_t* m8, int half) {
    const __m256i sb = _mm256_shuffle_epi8(
        _mm256_set1_epi64x((long long) u64(m8)),
        half ? _mm256_setr_epi8(4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7)
             : _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    return expand_sign_bits(sb);
}

inline __m256i even_signs4(uint32_t w) {
    const __m128i idx = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) w), _mm_setr_epi32(0, 7, 14, 21)),
                                      _mm_set1_epi32(127));
    return _mm256_i32gather_epi64((const long long*) even_signs.v, idx, 8);
}

template <> struct Fmt32<121> {   // IQ3_S gathered
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
        const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q));
        const __m256i hb = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32((int) h),
                                                              _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)),
                                            _mm256_set1_epi32(0x100));
        g = _mm256_i32gather_epi32((const int*) iq3s_grid, _mm256_or_si256(lo, hb), 4);
        sgn = sgn_half(b + 74 + 8 * j, half);
        const uint8_t s = b[106 + j];
        sc = sc32(half ? 2 * (s >> 4) + 1 : 2 * (s & 15) + 1);
    }
};

template <> struct Fmt32<118> {   // IQ3_XXS gathered
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_i32gather_epi32((const int*) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q)), 4);
        const uint32_t w = u32(b + 2 + 64 + 8 * j + 4 * half);
        sgn = even_signs4(w);
        sc = sc32(2 * (int) (w >> 28) + 1);
    }
};

template <> struct Fmt32<122> {   // IQ2_S gathered
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* qs = b + 2 + 8 * j + 4 * half;
        const uint32_t h = b[66 + 2 * j + half];
        const __m128i idx = _mm_or_si128(
            _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) u32(qs))),
            _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32((int) h), _mm_setr_epi32(8, 6, 4, 2)), _mm_set1_epi32(0x300)));
        g = _mm256_i32gather_epi64((const long long*) iq2s_grid, idx, 8);
        sgn = sgn_half(b + 2 + 32 + 8 * j, half);
        const uint8_t sb = b[74 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<23> {   // IQ4_XS: d, scales_h, scales_l[4], qs[128] - 136 B, 8 signed sub-scales
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const int H = 2 * j + half;
        const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl);
        const __m128i bits = _mm_loadu_si128((const __m128i*) (b + 8 + 16 * H));
        const __m256i q4 = decode_iq4nl_32(values, bits, _mm_set1_epi8(0x0f));
        g   = _mm256_sign_epi8(q4, q4);
        sgn = _mm256_sign_epi8(_mm256_set1_epi8(1), q4);
        const int ls = ((b[4 + (H >> 1)] >> (4 * (H & 1))) & 0xf) | (((u16(b + 2) >> (2 * H)) & 3) << 4);
        sc = _mm256_set1_epi16((short) (ls - 32));
    }
};

// ---- the row kernels, twice: the AVX2 forms and the AVX-VNNI ones (iq_avx2_rows.inl)
namespace plain {
#define STRATA_ROWS_VNNI 0
#define STRATA_ROWS_FN
#include "iq_avx2_rows.inl"
}  // namespace plain
#if STRATA_AVXVNNI
namespace vnni {
#define STRATA_ROWS_VNNI 1
#define STRATA_ROWS_FN STRATA_AVXVNNI_FN
#include "iq_avx2_rows.inl"
}  // namespace vnni
#endif

bool vnni_on() { return STRATA_AVXVNNI && cpu_avxvnni_ok(); }

#if defined(__GNUC__) || defined(__clang__)
// Zen 5 native 512-bit AVX-512 + BMI2 fast path for Q8_K quantization (bit-identical rounding to AVX2 path).
STRATA_ZEN5_512_FN void q8k_quant_zen5_avx512(const float* x, block_q8_K* y, int64_t nb) {
    const __m512i absm = _mm512_set1_epi32(0x7fffffff);
    const __m512 magic = _mm512_set1_ps(12582912.f);
    const __m512i mant = _mm512_set1_epi32(0x007fffff), off = _mm512_set1_epi32(0x00400000);
    const __m512i c127 = _mm512_set1_epi32(127);
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        if (i + 2 < nb) {
            _mm_prefetch((const char*) (x + QK_K * 2), _MM_HINT_T0);
            _mm_prefetch((const char*) (x + QK_K * 2 + 64), _MM_HINT_T0);
        }
        __m512 m0 = _mm512_setzero_ps(), m1 = _mm512_setzero_ps();
        for (int j = 0; j < QK_K; j += 32) {
            m0 = _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + j)), absm)), m0);
            m1 = _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + j + 16)), absm)), m1);
        }
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        if (!amax || !std::isfinite(amax)) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        float mx = 0.f;
        const __m512 va = _mm512_set1_ps(amax);
        for (int j = 0; j < QK_K; j += 16) {
            const __m512 ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + j)), absm));
            const __mmask16 msk = _mm512_cmp_ps_mask(ax, va, _CMP_EQ_OQ);
            if (msk) {
                mx = x[j + (int) __builtin_ctz((unsigned) msk)];
                break;
            }
        }
        if (mx == 0.f) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.f / mx;
        const __m512 vis = _mm512_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 32) {
            __m512 p0 = _mm512_mul_ps(vis, _mm512_loadu_ps(x + j));
            __m512 p1 = _mm512_mul_ps(vis, _mm512_loadu_ps(x + j + 16));
#if defined(__GNUC__) && !defined(__clang__)
            __asm__("" : "+v"(p0), "+v"(p1));
#endif
            const __m512 t0 = _mm512_add_ps(p0, magic);
            const __m512 t1 = _mm512_add_ps(p1, magic);
            __m512i v0 = _mm512_min_epi32(_mm512_sub_epi32(_mm512_and_si512(_mm512_castps_si512(t0), mant), off), c127);
            __m512i v1 = _mm512_min_epi32(_mm512_sub_epi32(_mm512_and_si512(_mm512_castps_si512(t1), mant), off), c127);
            v0 = _mm512_srai_epi32(_mm512_slli_epi32(v0, 24), 24);
            v1 = _mm512_srai_epi32(_mm512_slli_epi32(v1, 24), 24);
            y[i].bsums[j / 16]     = (int16_t) _mm512_reduce_add_epi32(v0);
            y[i].bsums[j / 16 + 1] = (int16_t) _mm512_reduce_add_epi32(v1);
            _mm_storeu_si128((__m128i*) (y[i].qs + j),      _mm512_cvtepi32_epi8(v0));
            _mm_storeu_si128((__m128i*) (y[i].qs + j + 16), _mm512_cvtepi32_epi8(v1));
        }
        y[i].d = 1.f / iscale;
    }
}
#endif

}  // namespace

void q8k_quant_avx2(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    block_q8_K* y = (block_q8_K*) vy;
    const int64_t nb = k / QK_K;
#if defined(__GNUC__) || defined(__clang__)
    if (cpu_avx512_ok()) {
        q8k_quant_zen5_avx512(x, y, nb);
        return;
    }
#endif
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff), off = _mm256_set1_epi32(0x00400000);
    const __m256i c127 = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        if (i + 2 < nb) _mm_prefetch((const char*) (x + QK_K * 2), _MM_HINT_T0);
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) m = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m);
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!amax || !std::isfinite(amax)) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        float mx = 0.f;
        const __m256 va = _mm256_set1_ps(amax);
        for (int j = 0; j < QK_K; j += 8) {
            const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ));
            if (msk) {
#if defined(__GNUC__) || defined(__clang__)
                mx = x[j + (int) __builtin_ctz((unsigned) msk)];
#else
                int b = 0;
                while (!((msk >> b) & 1)) ++b;
                mx = x[j + b];
#endif
                break;
            }
        }
        if (mx == 0.f) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.f / mx;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 32) {
            alignas(64) __m256i v[4];
            for (int q = 0; q < 4; ++q) {
                __m256 p = _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * q));
#if defined(__GNUC__) && !defined(__clang__)
                __asm__("" : "+x"(p));
#endif
                const __m256 t = _mm256_add_ps(p, magic);
                v[q] = _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(t), mant), off), c127);
                v[q] = _mm256_srai_epi32(_mm256_slli_epi32(v[q], 24), 24);
            }
            for (int q = 0; q < 2; ++q) {
                const __m256i s = _mm256_add_epi32(v[2 * q], v[2 * q + 1]);
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
                y[i].bsums[j / 16 + q] = (int16_t) _mm_cvtsi128_si32(s4);
            }
            const __m256i p16a = _mm256_packs_epi32(v[0], v[1]), p16b = _mm256_packs_epi32(v[2], v[3]);
            const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
            _mm256_storeu_si256((__m256i*) (y[i].qs + j), p8);
        }
        y[i].d = 1 / iscale;
    }
}

void iq256_gu_rows_exact_one(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                             const void* act, float* ff, int r0, int r1) {
    if (!blob || !act || !ff || n <= 0 || r0 < 0 || r0 >= r1) return;
    const auto* y = (const block_q8_K*) act;
    const bool g = (iq256_variant() & kIq256Gather) != 0;
#define STRATA_DISPATCH_EXACT_ONE(NS)                                                                    \
    do {                                                                                                 \
        switch (type) {                                                                                  \
            case 16: NS::gu_ggml_one<16>(blob, gu_row, up_off, n, y, ff, r0, r1); break;                 \
            case 17: NS::gu_ggml_one<17>(blob, gu_row, up_off, n, y, ff, r0, r1); break;                 \
            case 18: (g ? NS::gu_ggml_one<118> : NS::gu_ggml_one<18>)(blob, gu_row, up_off, n, y, ff, r0, r1); break;  \
            case 21: (g ? NS::gu_ggml_one<121> : NS::gu_ggml_one<21>)(blob, gu_row, up_off, n, y, ff, r0, r1); break;  \
            case 22: (g ? NS::gu_ggml_one<122> : NS::gu_ggml_one<22>)(blob, gu_row, up_off, n, y, ff, r0, r1); break;  \
            default: break;                                                                              \
        }                                                                                                \
    } while (0)
#if STRATA_AVXVNNI
    if (vnni_on()) { STRATA_DISPATCH_EXACT_ONE(vnni); return; }
#endif
    STRATA_DISPATCH_EXACT_ONE(plain);
#undef STRATA_DISPATCH_EXACT_ONE
}

int iq256_variant() noexcept {
    const int s = iq256_gather_setting();
    return ((s >= 0 ? s == 1 : cpu_gather_fast_here()) ? kIq256Gather : 0) | (vnni_on() ? kIq256Vnni : 0);
}

int iq256_variants() noexcept { return kIq256Gather | (vnni_on() ? kIq256Vnni : 0); }

void iq256_gu_rows_v(int variant, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                     const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (!blob || !act || !ff || n <= 0 || nt <= 0 || r0 < 0 || r0 >= r1) return;
    const bool g = (variant & kIq256Gather) != 0;
#if STRATA_AVXVNNI
    if (variant & kIq256Vnni) {
        if (g) vnni::gu_type<true>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1);
        else vnni::gu_type<false>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1);
        return;
    }
#endif
    if (g) plain::gu_type<true>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1);
    else plain::gu_type<false>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1);
}

void iq256_rows_v(int variant, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    if (!w || !act || !out || n <= 0 || nt <= 0 || r0 < 0 || r0 >= r1) return;
    const bool g = (variant & kIq256Gather) != 0;
#if STRATA_AVXVNNI
    if (variant & kIq256Vnni) {
        if (g) vnni::dot_type<true>(type, nt, w, row_bytes, n, act, out, r0, r1);
        else vnni::dot_type<false>(type, nt, w, row_bytes, n, act, out, r0, r1);
        return;
    }
#endif
    if (g) plain::dot_type<true>(type, nt, w, row_bytes, n, act, out, r0, r1);
    else plain::dot_type<false>(type, nt, w, row_bytes, n, act, out, r0, r1);
}

void iq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    iq256_gu_rows_v(iq256_variant(), type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void iq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    iq256_rows_v(iq256_variant(), type, w, row_bytes, n, act, nt, out, r0, r1);
}

bool iq256x_supported(int type) noexcept { return type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 29; }

void iq256x_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1) {
    if (!w || !act || !out || n <= 0 || nt <= 0 || r0 < 0 || r0 >= r1) return;
    const int variant = iq256_variant();
    const bool g = (variant & kIq256Gather) != 0;
#if STRATA_AVXVNNI
    if (variant & kIq256Vnni) {
        if (g) vnni::dot_type<true, true>(type, nt, w, row_bytes, n, act, out, r0, r1);
        else vnni::dot_type<false, true>(type, nt, w, row_bytes, n, act, out, r0, r1);
        return;
    }
#endif
    if (g) plain::dot_type<true, true>(type, nt, w, row_bytes, n, act, out, r0, r1);
    else plain::dot_type<false, true>(type, nt, w, row_bytes, n, act, out, r0, r1);
}

void iq4nl256_down_rows_v(int variant, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                          float* const* out, int r0, int r1) {
    if (!w || !hq || !out || n <= 0 || nt <= 0 || r0 < 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = nt - t0 < 8 ? nt - t0 : 8;
        alignas(64) const block_q8_0* y[8];
        for (int t = 0; t < m; ++t) y[t] = (const block_q8_0*) hq[t0 + t];
#if STRATA_AVXVNNI
        if (variant & kIq256Vnni) {
            vnni::iq4nl_nt(w, row_bytes, n, y, m, out + t0, r0, r1);
            continue;
        }
#endif
        (void) variant;
        plain::iq4nl_nt(w, row_bytes, n, y, m, out + t0, r0, r1);
    }
}

void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    iq4nl256_down_rows_v(vnni_on() ? kIq256Vnni : 0, w, row_bytes, n, hq, nt, out, r0, r1);
}

// Singleton-equivalent down accumulation; legacy/VNNI kernels above keep their order.
namespace {
namespace singleton_iq4nl {

inline float hsum(__m256 x) {
    __m128 s = _mm256_extractf128_ps(x, 1);
    s = _mm_add_ps(s, _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float tail_block(const block_iq4_nl& x, const block_q8_0& y) {
    int a = 0, b = 0;
    for (int j = 0; j < QK4_NL / 2; ++j) {
        a += kvalues_iq4nl[x.qs[j] & 15] * y.qs[j];
        b += kvalues_iq4nl[x.qs[j] >> 4] * y.qs[j + QK4_NL / 2];
    }
    return (h2f(y.d) * h2f(x.d)) * (float) (a + b);
}

#if defined(__GNUC__) || defined(__clang__)
// Zen 5 AVX-512VNNI fast path: single-uop EVEX vpdpbusd per block, exact even/odd FP32 accumulation order.
template <int NT> STRATA_ZEN5_512_FN
void rows_avx512(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, float* const* out, int r0, int r1) {
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl), mask = _mm_set1_epi8(15);
    const int nb = n / QK4_NL;
    const int pf = prefetch_distance();
    for (int r = r0; r < r1; ++r) {
        auto* x = (const block_iq4_nl*) (w + (size_t) r * row_bytes);
        if (r + 1 < r1) _mm_prefetch((const char*) (w + (size_t) (r + 1) * row_bytes), _MM_HINT_T1);
        alignas(64) __m256 even[NT], odd[NT];
        for (int t = 0; t < NT; ++t) {
            even[t] = _mm256_setzero_ps();
            odd[t] = _mm256_setzero_ps();
        }
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            rows_ahead((const uint8_t*) (x + ib), pf);
            const __m256i w0 = decode_iq4nl_32(values, _mm_loadu_si128((const __m128i*) x[ib].qs), mask);
            const __m256i w1 = decode_iq4nl_32(values, _mm_loadu_si128((const __m128i*) x[ib + 1].qs), mask);
            const __m256i a0 = _mm256_sign_epi8(w0, w0), a1 = _mm256_sign_epi8(w1, w1);
            const float d0 = h2f(x[ib].d), d1 = h2f(x[ib + 1].d);
            for (int t = 0; t < NT; ++t) {
                auto* y = (const block_q8_0*) hq[t];
                if (ib + 6 < nb) _mm_prefetch((const char*) &y[ib + 6], _MM_HINT_T0);
                const __m256i p0 = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), a0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) y[ib].qs), w0));
                const __m256i p1 = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), a1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) y[ib + 1].qs), w1));
                even[t] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(y[ib].d) * d0), _mm256_cvtepi32_ps(p0), even[t]);
                odd[t]  = _mm256_fmadd_ps(_mm256_set1_ps(h2f(y[ib + 1].d) * d1), _mm256_cvtepi32_ps(p1), odd[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            float s = hsum(_mm256_add_ps(even[t], odd[t]));
            if (ib < nb) s += tail_block(x[ib], ((const block_q8_0*) hq[t])[ib]);
            out[t][r] = s;
        }
    }
}
#endif

template <int NT>
void rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, float* const* out, int r0, int r1) {
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl), mask = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    const int nb = n / QK4_NL;
    const int pf = prefetch_distance();
    for (int r = r0; r < r1; ++r) {
        auto* x = (const block_iq4_nl*) (w + (size_t) r * row_bytes);
        if (r + 1 < r1) _mm_prefetch((const char*) (w + (size_t) (r + 1) * row_bytes), _MM_HINT_T1);
        alignas(64) __m256 even[NT], odd[NT];
        for (int t = 0; t < NT; ++t) {
            even[t] = _mm256_setzero_ps();
            odd[t] = _mm256_setzero_ps();
        }
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            rows_ahead((const uint8_t*) (x + ib), pf);
            const __m256i w0 = decode_iq4nl_32(values, _mm_loadu_si128((const __m128i*) x[ib].qs), mask);
            const __m256i w1 = decode_iq4nl_32(values, _mm_loadu_si128((const __m128i*) x[ib + 1].qs), mask);
            const __m256i a0 = _mm256_sign_epi8(w0, w0), a1 = _mm256_sign_epi8(w1, w1);
            const float d0 = h2f(x[ib].d), d1 = h2f(x[ib + 1].d);
            for (int t = 0; t < NT; ++t) {
                auto* y = (const block_q8_0*) hq[t];
                const __m256i p0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(a0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) y[ib].qs), w0)), ones);
                const __m256i p1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(a1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) y[ib + 1].qs), w1)),
                    ones);
                even[t] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(y[ib].d) * d0), _mm256_cvtepi32_ps(p0), even[t]);
                odd[t] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(y[ib + 1].d) * d1), _mm256_cvtepi32_ps(p1), odd[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            float s = hsum(_mm256_add_ps(even[t], odd[t]));
            if (ib < nb) s += tail_block(x[ib], ((const block_q8_0*) hq[t])[ib]);
            out[t][r] = s;
        }
    }
}

}  // namespace singleton_iq4nl
}  // namespace

void iq4nl_reference_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                          int r0, int r1) {
    if (!w || !hq || !out || n <= 0 || nt <= 0 || r0 < 0 || r0 >= r1) return;
#if defined(__GNUC__) || defined(__clang__)
    if (cpu_avx512_ok()) {
        for (int at = 0; at < nt; at += 4) {
            switch (nt - at < 4 ? nt - at : 4) {
                case 1: singleton_iq4nl::rows_avx512<1>(w, row_bytes, n, hq + at, out + at, r0, r1); break;
                case 2: singleton_iq4nl::rows_avx512<2>(w, row_bytes, n, hq + at, out + at, r0, r1); break;
                case 3: singleton_iq4nl::rows_avx512<3>(w, row_bytes, n, hq + at, out + at, r0, r1); break;
                default: singleton_iq4nl::rows_avx512<4>(w, row_bytes, n, hq + at, out + at, r0, r1); break;
            }
        }
        return;
    }
#endif
    for (int at = 0; at < nt; at += 4) {
        switch (nt - at < 4 ? nt - at : 4) {
            case 1: singleton_iq4nl::rows<1>(w, row_bytes, n, hq + at, out + at, r0, r1); break;
            case 2: singleton_iq4nl::rows<2>(w, row_bytes, n, hq + at, out + at, r0, r1); break;
            case 3: singleton_iq4nl::rows<3>(w, row_bytes, n, hq + at, out + at, r0, r1); break;
            default: singleton_iq4nl::rows<4>(w, row_bytes, n, hq + at, out + at, r0, r1); break;
        }
    }
}

// Runtime-dispatched cold-expert IQ4_NL x Q8_0 dot wired to ple_avx2_wired_bridge.hpp.
// Uses AVX2+FMA software-prefetched microkernel when compiled with __AVX2__ && __FMA__
// (and STRATA_PLE_AVX2_GATHER != "0"), otherwise exact scalar fallback.
bool ple_cold_expert_avx2_enabled() noexcept {
    return ple_bridge::kHaveAvx2Fma && ple_bridge::ple_avx2_gather_enabled();
}

const char* ple_cold_expert_backend_name() noexcept {
    return ple_cold_expert_avx2_enabled() ? ple_bridge::kActiveBackendName : "scalar-fallback";
}

float ple_cold_expert_dot_iq4nl_q8_0(const void* x, const void* y, size_t n_blocks) noexcept {
    return ple_bridge::cold_expert_dot_iq4nl_q8_0(
        static_cast<const ple_bridge::t9::block_iq4_nl_t*>(x),
        static_cast<const ple_bridge::t9::block_q8_0_t*>(y),
        n_blocks);
}

}  // namespace strata::kernels::cpu

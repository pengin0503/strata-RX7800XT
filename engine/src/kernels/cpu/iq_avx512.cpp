// src/kernels/cpu/iq_avx512.cpp - plan v0.3 P6: the i-quant expert rows in 512-bit lanes, several tokens at once.
//
// ggml-cpu's x86 dot products for these formats are AVX2 and single-token: every token re-decodes the weights
// and a sign is applied with five instructions per 32 values.  Here 64 values are decoded once (8 or 16 grid
// lookups, one 64-bit sign mask, one vector of scales) and every token applies them with a masked subtract, a
// `maddubs` and a `madd`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references): integer sums
// per block, times d_x * d_y * the format's constant - only the order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22).  IQ1_M stays on ggml-cpu (no shipped
// model has IQ1_M expert rows: the 'Coder IQ1_M' pack's gate/up are IQ2_S / IQ3_XXS / IQ3_S).
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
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
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>
#include <vector>

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// E-2: the IQ3 grids by one AVX-512 gather (the same words, the same results) - measured 3-5% SLOWER than the scalar
// lookups on a Ryzen 5 7600 (Zen 4 gathers are microcoded), so opt-in: STRATA_IQ_GATHER=1
// 0.2.5: DEFAULT on where gathers are fast (Intel server and HEDT cores with AVX-512: cpu_gather_fast), off on Zen 4 (microcoded);
// STRATA_IQ_GATHER=1 / 0 force it either way.  The same words are loaded, so the results are bit for bit the scalar decode's.
inline bool iq_gather_env() noexcept {
    const char* v = std::getenv("STRATA_IQ_GATHER");
    if (v != nullptr && v[0] != '\0') {
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        return std::atoi(v) != 0;
    }
    return cpu_gather_fast();
}
inline int iq_prefetch_env() noexcept {
    const char* v = std::getenv("STRATA_IQ_PREFETCH");
    if (v == nullptr || v[0] == '\0') return 2048;
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return 2048;
    return val < 0 ? 0 : (val > 65536 ? 65536 : (int) val);
}
struct IqRuntimeCfg {
    bool gather;
    int prefetch_ahead;
    bool zen5_nta_pf;
    bool zen5_l2_tile;
};
// Trivial constant-initialized TLS (zero namespace-scope runtime constructors in AVX-512 TU; #391 safe).
// Refreshed dynamically via std::getenv on every public entry point so runtime toggles take effect immediately.
inline thread_local IqRuntimeCfg tl_iq_cfg{false, 2048, false, false};
inline void iq_refresh_cfg() noexcept {
    tl_iq_cfg.gather = iq_gather_env();
    tl_iq_cfg.prefetch_ahead = iq_prefetch_env();
    tl_iq_cfg.zen5_nta_pf = strata::kernels::zen5_nta_prefetch_enabled();
    tl_iq_cfg.zen5_l2_tile = strata::kernels::zen5_l2_tile_blocking_enabled();
}
struct IqGatherProxy {
    operator bool() const noexcept { return tl_iq_cfg.gather; }
};
struct IqPrefetchProxy {
    operator int() const noexcept { return tl_iq_cfg.prefetch_ahead; }
};
struct IqZen5NtaProxy {
    operator bool() const noexcept { return tl_iq_cfg.zen5_nta_pf; }
};
struct IqZen5L2TileProxy {
    operator bool() const noexcept { return tl_iq_cfg.zen5_l2_tile; }
};
constexpr IqGatherProxy gather{};
// the grid lookups by one 64-bit gather of eight entries (IQ2_XXS / IQ2_XS / IQ2_S): `idx` = eight 32-bit indices
inline __m512i gather64(__m256i idx, const void* grid) { return _mm512_i32gather_epi64(idx, grid, 8); }
// 8x 64-bit table lookups assembled in vector registers (vbroadcastsd + vpblendd + vinserti64x4): avoids scalar GPR->ZMM packs when !gather
inline __m256i tab4_u64(const uint64_t* t, size_t a, size_t b, size_t c, size_t d) {
    double da, db, dc, dd;
    std::memcpy(&da, t + a, sizeof(da));
    std::memcpy(&db, t + b, sizeof(db));
    std::memcpy(&dc, t + c, sizeof(dc));
    std::memcpy(&dd, t + d, sizeof(dd));
    const __m256i va = _mm256_castpd_si256(_mm256_broadcast_sd(&da));
    const __m256i vb = _mm256_castpd_si256(_mm256_broadcast_sd(&db));
    const __m256i vc = _mm256_castpd_si256(_mm256_broadcast_sd(&dc));
    const __m256i vd = _mm256_castpd_si256(_mm256_broadcast_sd(&dd));
    return _mm256_blend_epi32(_mm256_blend_epi32(va, vb, 0x0C), _mm256_blend_epi32(vc, vd, 0xC0), 0xF0);
}
inline __m512i tab8_u64(const uint64_t* t, size_t i0, size_t i1, size_t i2, size_t i3,
                        size_t i4, size_t i5, size_t i6, size_t i7) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(tab4_u64(t, i0, i1, i2, i3)), tab4_u64(t, i4, i5, i6, i7), 1);
}
// 16x 32-bit table lookups assembled in vector registers (vmovss + vpunpckldq/lqdq + vinserti128/64x4):
// avoids 16 scalar GPR->ZMM packs in IQ3_XXS / IQ3_S when !gather (bit-exact with _mm512_set_epi32)
inline __m128i tab4_u32(const uint32_t* t, size_t a, size_t b, size_t c, size_t d) {
    float fa, fb, fc, fd;
    std::memcpy(&fa, t + a, sizeof(fa));
    std::memcpy(&fb, t + b, sizeof(fb));
    std::memcpy(&fc, t + c, sizeof(fc));
    std::memcpy(&fd, t + d, sizeof(fd));
    const __m128i va = _mm_castps_si128(_mm_load_ss(&fa));
    const __m128i vb = _mm_castps_si128(_mm_load_ss(&fb));
    const __m128i vc = _mm_castps_si128(_mm_load_ss(&fc));
    const __m128i vd = _mm_castps_si128(_mm_load_ss(&fd));
    return _mm_unpacklo_epi64(_mm_unpacklo_epi32(va, vb), _mm_unpacklo_epi32(vc, vd));
}
inline __m256i tab8_u32(const uint32_t* t, size_t i0, size_t i1, size_t i2, size_t i3,
                        size_t i4, size_t i5, size_t i6, size_t i7) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(tab4_u32(t, i0, i1, i2, i3)),
                                   tab4_u32(t, i4, i5, i6, i7), 1);
}
inline __m512i tab16_u32(const uint32_t* t, size_t i0, size_t i1, size_t i2, size_t i3,
                         size_t i4, size_t i5, size_t i6, size_t i7,
                         size_t i8, size_t i9, size_t i10, size_t i11,
                         size_t i12, size_t i13, size_t i14, size_t i15) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(tab8_u32(t, i0, i1, i2, i3, i4, i5, i6, i7)),
                              tab8_u32(t, i8, i9, i10, i11, i12, i13, i14, i15), 1);
}
// E-2: software prefetch distance in bytes (STRATA_IQ_PREFETCH; 0 = off): -2-3% gate/up time on IQ3_S decode
// (the rows are read at ~30 GB/s by 6 cores, near what DDR5 with 4 KB pages gives: the pool is memory-bound)
constexpr IqPrefetchProxy prefetch_ahead{};
// Opt-in Zen 5 cold-expert streaming controls (default OFF -> exact original _MM_HINT_T0 behavior, Delta-KLD = 0).
constexpr IqZen5NtaProxy zen5_nta_pf{};
constexpr IqZen5L2TileProxy zen5_l2_tile{};

inline void iq_prefetch_2lines(const uint8_t* addr) noexcept {
    if (zen5_nta_pf) {
        strata::kernels::prefetch_nta(addr);
        strata::kernels::prefetch_nta(addr + 64);
    } else {
        _mm_prefetch((const char*) addr, _MM_HINT_T0);
        _mm_prefetch((const char*) addr + 64, _MM_HINT_T0);
    }
}

inline void iq_prefetch_1line(const uint8_t* addr) noexcept {
    if (zen5_nta_pf) strata::kernels::prefetch_nta(addr);
    else _mm_prefetch((const char*) addr, _MM_HINT_T0);
}

inline int iq_tile_rows(size_t row_bytes, int nrows, int nt, size_t act_bytes) noexcept {
    if (!zen5_l2_tile || nrows <= 0) return nrows > 0 ? nrows : 1;
    const int step = strata::kernels::plan_zen5_l2_tile(row_bytes, nrows, nt, act_bytes).tile_rows;
    return step > 0 ? step : nrows;
}

// Zen 5 fast 2-scale broadcast: lanes 0-15 -> sa, 16-31 -> sb (2x vpbroadcastw, avoids vpermw + 64-bit pack)
inline __m512i scales2(int sa, int sb) {
    return _mm512_mask_set1_epi16(_mm512_set1_epi16((short) sa), 0xFFFF0000u, (short) sb);
}

// 64-byte aligned grow-only thread-local scratch buffer for Zen 5 512-bit aligned loads/stores.
template <typename T>
struct AlignedScratch512 {
    T* ptr = nullptr;
    size_t cap = 0;
    ~AlignedScratch512() {
        if (ptr) ::operator delete[](ptr, std::align_val_t{64});
    }
    T* ensure(size_t n) {
        if (n > cap) {
            const size_t new_cap = (n + 63u) & ~size_t(63u);
            if (ptr) ::operator delete[](ptr, std::align_val_t{64});
            ptr = static_cast<T*>(::operator new[](new_cap * sizeof(T), std::align_val_t{64}));
            cap = new_cap;
        }
        return ptr;
    }
};

// lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (int16 lanes of a maddubs result: two values each)
// Zen 5 fast 4-scale broadcast: two independent 256-bit masked broadcasts + vinserti64x4 (avoids vpermw + GPR pack)
inline __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m256i lo = _mm256_mask_set1_epi16(_mm256_set1_epi16((short) s0), 0xFF00u, (short) s1);
    const __m256i hi = _mm256_mask_set1_epi16(_mm256_set1_epi16((short) s2), 0xFF00u, (short) s3);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

// ---- per format: 64 values (chunk j of a 256-value block) -> grid magnitudes, sign mask, scales
template <int TY> struct Fmt;

template <> struct Fmt<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                   : tab8_u64(iq2xxs_grid, a0 & 255, (a0 >> 8) & 255, (a0 >> 16) & 255, a0 >> 24,
                              b0 & 255, (b0 >> 8) & 255, (b0 >> 16) & 255, b0 >> 24);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a1 & 127] | ((uint64_t) ksigns_iq2xs[(a1 >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a1 >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a1 >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[b1 & 127] << 32) | ((uint64_t) ksigns_iq2xs[(b1 >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(b1 >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(b1 >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales2(sa, sb);
    }
};

template <> struct Fmt<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                   : tab8_u64(iq2xs_grid, v[0] & 511, v[1] & 511, v[2] & 511, v[3] & 511,
                              v[4] & 511, v[5] & 511, v[6] & 511, v[7] & 511);
        uint64_t s = 0;
        for (int l = 0; l < 8; ++l) s |= (uint64_t) ksigns_iq2xs[v[l] >> 9] << (8 * l);
        m = _cvtu64_mask64(s);
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* qs = b + 2 + 8 * j;
        const uint8_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // the 10-bit indices: the byte plus two high bits from qh (h0 for lanes 0-3, h1 for 4-7), one 64-bit gather
            const __m256i hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1),
                                                                   _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2)), _mm256_set1_epi32(0x300));
            g = gather64(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) qs)), hi), iq2s_grid);
        } else
        g = tab8_u64(iq2s_grid, qs[0] | ((h0 << 8) & 0x300), qs[1] | ((h0 << 6) & 0x300),
                     qs[2] | ((h0 << 4) & 0x300), qs[3] | ((h0 << 2) & 0x300),
                     qs[4] | ((h1 << 8) & 0x300), qs[5] | ((h1 << 6) & 0x300),
                     qs[6] | ((h1 << 4) & 0x300), qs[7] | ((h1 << 2) & 0x300));
        m = _cvtu64_mask64(u64(b + 2 + 32 + 8 * j));
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        // E-2: one gather of the 16 grid words, or vector-register assembly when !gather
        g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                   : tab16_u32(iq3xxs_grid, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7],
                               q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a & 127] | ((uint64_t) ksigns_iq2xs[(a >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[c & 127] << 32) | ((uint64_t) ksigns_iq2xs[(c >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(c >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(c >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales2(sa, sb);
    }
};

template <> struct Fmt<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // E-2: the 9-bit indices (the high bit from qh under a mask), one gather
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q));
            idx = _mm512_mask_add_epi32(idx, (__mmask16) (h0 | (h1 << 8)), idx, _mm512_set1_epi32(256));
            g = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
        } else {
#define G3(k, h, kk) (size_t) (q[k] | (((h >> kk) & 1) << 8))
        g = tab16_u32(iq3s_grid, G3(0, h0, 0), G3(1, h0, 1), G3(2, h0, 2), G3(3, h0, 3),
                      G3(4, h0, 4), G3(5, h0, 5), G3(6, h0, 6), G3(7, h0, 7),
                      G3(8, h1, 0), G3(9, h1, 1), G3(10, h1, 2), G3(11, h1, 3),
                      G3(12, h1, 4), G3(13, h1, 5), G3(14, h1, 6), G3(15, h1, 7));
#undef G3
        }
        m = _cvtu64_mask64(u64(b + 74 + 8 * j));
        const uint8_t s = b[106 + j];
        const int sa = 2 * (s & 15) + 1, sb = 2 * (s >> 4) + 1;
        sc = scales2(sa, sb);
    }
};

// IQ4_XS (23): d, scales_h (u16), scales_l[4], qs[128].  Chunk j = the 64 values of two 32-value sub-blocks (2j, 2j+1): the
// table lookup of the nibbles is one vpshufb in 512-bit lanes (kvalues_iq4nl broadcast to every lane), laid out as ggml's AVX2 dot lays
// out its two 256-bit halves (low nibbles of 16 bytes, then the high nibbles), so the integer lanes line up with that dot's.
// The decode of the nibble planes follows the layout of PR #5243 (bsorensen110); only this format's part is taken.
template <> struct Fmt<23> {
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const __m256i b01 = _mm256_loadu_si256((const __m256i*) (b + 8 + 32 * j));
        const __m256i m4 = _mm256_set1_epi8(0x0f);
        const __m256i lo = _mm256_and_si256(b01, m4);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(b01, 4), m4);
        const __m256i n0 = _mm256_permute2x128_si256(lo, hi, 0x20);
        const __m256i n1 = _mm256_permute2x128_si256(lo, hi, 0x31);
        const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
        const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
        const __m512i q4 = _mm512_shuffle_epi8(lut, nib);
        g = _mm512_abs_epi8(q4);
        m = _mm512_movepi8_mask(q4);
        const uint8_t sl = b[4 + j];
        const uint16_t sh = (uint16_t) (u16(b + 2) >> (4 * j));
        const int ls0 = ((sl & 0x0f) | ((sh << 4) & 0x30)) - 32;
        const int ls1 = ((sl >> 4) | ((sh << 2) & 0x30)) - 32;
        sc = scales2(ls0, ls1);
    }
};

template <bool Singleton> struct RowAccumulator;
template <> struct RowAccumulator<false> { using Type = __m512; };
template <> struct RowAccumulator<true> { using Type = __m256; };

template <int TY, int NT, bool Singleton = false, typename Dec = Fmt<TY>>
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    // Decode weights once for the group; select the accumulation order at compile time.
    using Acc = typename RowAccumulator<Singleton>::Type;
    Acc accf[NT];
    for (int t = 0; t < NT; ++t) {
        if constexpr (Singleton) accf[t] = _mm256_setzero_ps();
        else accf[t] = _mm512_setzero_ps();
    }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Dec::bytes;
        // E-2: the weight rows stream from DRAM (4 KB pages when large pages are refused): ask for the bytes a few
        // blocks ahead (the next row's start included) before the decode needs them
        if (prefetch_ahead > 0) {
            iq_prefetch_2lines(blk + (size_t) prefetch_ahead);
        }
        if (i + 1 < nblocks) {
            for (int t = 0; t < NT; ++t) _mm_prefetch((const char*) (y[t][i + 1].qs), _MM_HINT_T0);
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            Dec::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        if constexpr (Singleton) {
            const float dx = h2f(u16(blk));
            for (int t = 0; t < NT; ++t) {
                // Preserve ggml AVX2's eight integer lanes BEFORE floating conversion.
                const __m256i folded = _mm256_add_epi32(_mm512_castsi512_si256(acci[t]),
                                                       _mm512_extracti64x4_epi64(acci[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d),
                                         _mm256_cvtepi32_ps(folded), accf[t]);
            }
        } else {
            const float dx = h2f(u16(blk)) * Dec::K;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm512_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), _mm512_cvtepi32_ps(acci[t]), accf[t]);
        }
    }
    if constexpr (Singleton) {
        for (int t = 0; t < NT; ++t) {
            __m128 sum = _mm256_extractf128_ps(accf[t], 1);
            sum = _mm_add_ps(sum, _mm256_castps256_ps128(accf[t]));
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
            res[t] = Dec::K * _mm_cvtss_f32(sum);
        }
    } else {
        for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(accf[t]);
    }
}

template <int TY, int NT, bool Singleton = false, typename Dec = Fmt<TY>>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float g[NT], u[NT];
    const int tile = iq_tile_rows(gu_row * 2u, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K));
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        for (int r = rt; r < rt1; ++r) {
            if (zen5_l2_tile && r + 1 < rt1) {
                iq_prefetch_2lines(blob + (size_t) (r + 1) * gu_row);
                iq_prefetch_2lines(blob + up_off + (size_t) (r + 1) * gu_row);
            }
            row_dot<TY, NT, Singleton, Dec>(blob + (size_t) r * gu_row, nb, y, g);
            row_dot<TY, NT, Singleton, Dec>(blob + up_off + (size_t) r * gu_row, nb, y, u);
            for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

template <int TY, int NT, typename Dec = Fmt<TY>>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    const int nb = n / QK_K;
    const int tile = iq_tile_rows(row_bytes, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K));
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        for (int r = rt; r < rt1; ++r) {
            if (zen5_l2_tile && r + 1 < rt1) {
                iq_prefetch_2lines(w + (size_t) (r + 1) * row_bytes);
            }
            row_dot<TY, NT, false, Dec>(w + (size_t) r * row_bytes, nb, y, res);
            for (int t = 0; t < NT; ++t) out[t][r] = res[t];
        }
    }
}

template <int TY, bool Singleton = false, typename Dec = Fmt<TY>>
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    switch (nt) {
        case 1: gu_rows<TY, 1, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<TY, 4, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<TY, 5, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<TY, 6, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<TY, 7, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 8: gu_rows<TY, 8, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: for (int t0 = 0; t0 < nt; t0 += 8) {
            const int k = nt - t0 < 8 ? nt - t0 : 8;
            gu_rows_nt<TY, Singleton, Dec>(k, blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
        } break;
    }
}

template <int TY, typename Dec = Fmt<TY>>
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    if (nt <= 0 || r0 >= r1) return;
    switch (nt) {
        case 1: dot_rows<TY, 1, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows<TY, 2, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows<TY, 3, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows<TY, 4, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        default: for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            dot_rows_nt<TY, Dec>(k, w, row_bytes, n, act + t0, out + t0, r0, r1);
        }
    }
}


// The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from a 7-bit index whose 8th bit is the parity of the other seven (ksigns_iq2xs[i] =
// i | parity(i) << 7).  The table needs a load and a few shifts and ors a group of eight values; popcount does it for all eight groups
// of 64 values in one vector: measured on Zen 5, one-token IQ2_XXS rows 33 -> 45-50 GB/s (16 threads, DRAM-sized), cache-resident 16.8 -> 13.4 ns a block.
// (AVX512_VPOPCNTDQ + VL: Zen 4, Zen 5, Ice Lake and later; iq512x_supported() asks for it.)
inline __mmask64 sign_mask_from_idx(__m256i si) {
    const __m256i par = _mm256_slli_epi32(_mm256_and_si256(_mm256_popcnt_epi32(si), _mm256_set1_epi32(1)), 7);
    return _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(_mm256_or_si256(si, par))));
}
inline __m256i sign_idx_xxs(uint32_t lo4, uint32_t hi4) {   // four 7-bit fields of each of two words -> eight dwords
    const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int) lo4)), _mm_set1_epi32((int) hi4), 1);
    return _mm256_and_si256(_mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127));
}

template <int TY> struct FmtX : Fmt<TY> {};
template <> struct FmtX<16> : Fmt<16> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                   : tab8_u64(iq2xxs_grid, a0 & 255, (a0 >> 8) & 255, (a0 >> 16) & 255, a0 >> 24,
                              b0 & 255, (b0 >> 8) & 255, (b0 >> 16) & 255, b0 >> 24);
        m = sign_mask_from_idx(sign_idx_xxs(a1, b1));
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales2(sa, sb);
    }
};
template <> struct FmtX<17> : Fmt<17> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                   : tab8_u64(iq2xs_grid, v[0] & 511, v[1] & 511, v[2] & 511, v[3] & 511,
                              v[4] & 511, v[5] & 511, v[6] & 511, v[7] & 511);
        m = sign_mask_from_idx(_mm256_srli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), 9));
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};
template <> struct FmtX<18> : Fmt<18> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                   : tab16_u32(iq3xxs_grid, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7],
                               q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        m = sign_mask_from_idx(sign_idx_xxs(a, c));
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales2(sa, sb);
    }
};

// ---- the DeepSeek CPU lane's exact rows (iq512x_rows): the same 64-value decode, but summed as ggml's AVX2 dots sum, so a
// token's row is ggml-cpu's vec_dot bit for bit at any number of tokens: the integer sums of a block fold to ggml's eight lanes
// (low half = the even 32-value chunk, high half = the odd one), the block scale is f16(d) * y.d, eight float lanes accumulate
// across blocks, and K * ggml's hsum comes last.  vpdpwssd is the madd and the add in one.
inline __m256i fold256(__m512i a) { return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)); }

inline float hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int TY, int NT>
inline void row_dot_x(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * FmtX<TY>::bytes;
        if (prefetch_ahead > 0) {
            iq_prefetch_2lines(blk + (size_t) prefetch_ahead);
        }
        if (i + 1 < nblocks) {
            for (int t = 0; t < NT; ++t) _mm_prefetch((const char*) (y[t][i + 1].qs), _MM_HINT_T0);
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            FmtX<TY>::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16(blk));
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(acci[t])), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = FmtX<TY>::K * hsum8_ggml(accf[t]);
}

template <int TY, int NT>
inline void row_dot_x2(const uint8_t* row0, const uint8_t* row1, int nblocks, const block_q8_K* const* y,
                       float* res0, float* res1) {
    __m256 accf0[NT], accf1[NT];
    for (int t = 0; t < NT; ++t) { accf0[t] = _mm256_setzero_ps(); accf1[t] = _mm256_setzero_ps(); }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk0 = row0 + (size_t) i * FmtX<TY>::bytes;
        const uint8_t* blk1 = row1 + (size_t) i * FmtX<TY>::bytes;
        if (prefetch_ahead > 0) {
            iq_prefetch_1line(blk0 + (size_t) prefetch_ahead);
            iq_prefetch_1line(blk1 + (size_t) prefetch_ahead);
        }
        if (i + 1 < nblocks) {
            for (int t = 0; t < NT; ++t) _mm_prefetch((const char*) (y[t][i + 1].qs), _MM_HINT_T0);
        }
        __m512i acci0[NT], acci1[NT];
        for (int t = 0; t < NT; ++t) { acci0[t] = _mm512_setzero_si512(); acci1[t] = _mm512_setzero_si512(); }
        for (int j = 0; j < 4; ++j) {
            __m512i g0, sc0, g1, sc1;
            __mmask64 m0, m1;
            FmtX<TY>::decode(blk0, j, g0, m0, sc0);
            FmtX<TY>::decode(blk1, j, g1, m1, sc1);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys0 = _mm512_mask_sub_epi8(yv, m0, zero, yv);
                const __m512i ys1 = _mm512_mask_sub_epi8(yv, m1, zero, yv);
                acci0[t] = _mm512_dpwssd_epi32(acci0[t], _mm512_maddubs_epi16(g0, ys0), sc0);
                acci1[t] = _mm512_dpwssd_epi32(acci1[t], _mm512_maddubs_epi16(g1, ys1), sc1);
            }
        }
        const float dx0 = h2f(u16(blk0)), dx1 = h2f(u16(blk1));
        for (int t = 0; t < NT; ++t) {
            const float dy = y[t][i].d;
            accf0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * dy), _mm256_cvtepi32_ps(fold256(acci0[t])), accf0[t]);
            accf1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * dy), _mm256_cvtepi32_ps(fold256(acci1[t])), accf1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = FmtX<TY>::K * hsum8_ggml(accf0[t]);
        res1[t] = FmtX<TY>::K * hsum8_ggml(accf1[t]);
    }
}

// Zen 5 4-row activation reuse for NT == 1: loads each 64B Q8_K activation slice once into a ZMM register
// and feeds four independent vpdpwssd/vfmadd231ps chains (bit-exact with row_dot_x and ggml AVX2).
template <int TY>
inline void row_dot_x4(const uint8_t* row0, const uint8_t* row1, const uint8_t* row2, const uint8_t* row3,
                       int nblocks, const block_q8_K* y0, float& res0, float& res1, float& res2, float& res3) {
    __m256 accf0 = _mm256_setzero_ps(), accf1 = _mm256_setzero_ps();
    __m256 accf2 = _mm256_setzero_ps(), accf3 = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    const int pf = prefetch_ahead;
    for (int i = 0; i < nblocks; ++i) {
        const size_t boff = (size_t) i * FmtX<TY>::bytes;
        const uint8_t* blk0 = row0 + boff;
        const uint8_t* blk1 = row1 + boff;
        const uint8_t* blk2 = row2 + boff;
        const uint8_t* blk3 = row3 + boff;
        if (pf > 0) {
            iq_prefetch_1line(blk0 + (size_t) pf);
            iq_prefetch_1line(blk1 + (size_t) pf);
            iq_prefetch_1line(blk2 + (size_t) pf);
            iq_prefetch_1line(blk3 + (size_t) pf);
        }
        if (i + 1 < nblocks) {
            _mm_prefetch((const char*) (y0[i + 1].qs), _MM_HINT_T0);
            _mm_prefetch((const char*) (y0[i + 1].qs + 128), _MM_HINT_T0);
        }
        __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        for (int j = 0; j < 4; ++j) {
            __m512i g0, sc0, g1, sc1, g2, sc2, g3, sc3;
            __mmask64 m0, m1, m2, m3;
            FmtX<TY>::decode(blk0, j, g0, m0, sc0);
            FmtX<TY>::decode(blk1, j, g1, m1, sc1);
            FmtX<TY>::decode(blk2, j, g2, m2, sc2);
            FmtX<TY>::decode(blk3, j, g3, m3, sc3);
            const __m512i yv = _mm512_loadu_si512((const void*) (y0[i].qs + 64 * j));
            a0 = _mm512_dpwssd_epi32(a0, _mm512_maddubs_epi16(g0, _mm512_mask_sub_epi8(yv, m0, zero, yv)), sc0);
            a1 = _mm512_dpwssd_epi32(a1, _mm512_maddubs_epi16(g1, _mm512_mask_sub_epi8(yv, m1, zero, yv)), sc1);
            a2 = _mm512_dpwssd_epi32(a2, _mm512_maddubs_epi16(g2, _mm512_mask_sub_epi8(yv, m2, zero, yv)), sc2);
            a3 = _mm512_dpwssd_epi32(a3, _mm512_maddubs_epi16(g3, _mm512_mask_sub_epi8(yv, m3, zero, yv)), sc3);
        }
        const float dy = y0[i].d;
        accf0 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(u16(blk0)) * dy), _mm256_cvtepi32_ps(fold256(a0)), accf0);
        accf1 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(u16(blk1)) * dy), _mm256_cvtepi32_ps(fold256(a1)), accf1);
        accf2 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(u16(blk2)) * dy), _mm256_cvtepi32_ps(fold256(a2)), accf2);
        accf3 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(u16(blk3)) * dy), _mm256_cvtepi32_ps(fold256(a3)), accf3);
    }
    res0 = FmtX<TY>::K * hsum8_ggml(accf0);
    res1 = FmtX<TY>::K * hsum8_ggml(accf1);
    res2 = FmtX<TY>::K * hsum8_ggml(accf2);
    res3 = FmtX<TY>::K * hsum8_ggml(accf3);
}

template <int TY, int NT>
void dot_rows_x(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const int tile = iq_tile_rows(row_bytes, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K));
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        int r = rt;
        if constexpr (NT == 1) {
            for (; r + 3 < rt1; r += 4) {
                if (zen5_l2_tile && r + 4 < rt1) {
                    iq_prefetch_2lines(w + (size_t) (r + 4) * row_bytes);
                }
                row_dot_x4<TY>(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes,
                               w + (size_t) (r + 2) * row_bytes, w + (size_t) (r + 3) * row_bytes,
                               nb, y[0], out[0][r], out[0][r + 1], out[0][r + 2], out[0][r + 3]);
            }
        }
        if constexpr (NT <= 2) {
            float res0[NT], res1[NT];
            for (; r + 1 < rt1; r += 2) {
                if (zen5_l2_tile && r + 2 < rt1) {
                    iq_prefetch_2lines(w + (size_t) (r + 2) * row_bytes);
                }
                row_dot_x2<TY, NT>(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes, nb, y, res0, res1);
                for (int t = 0; t < NT; ++t) { out[t][r] = res0[t]; out[t][r + 1] = res1[t]; }
            }
        }
        float res[NT];
        for (; r < rt1; ++r) {
            if (zen5_l2_tile && r + 1 < rt1) {
                iq_prefetch_2lines(w + (size_t) (r + 1) * row_bytes);
            }
            row_dot_x<TY, NT>(w + (size_t) r * row_bytes, nb, y, res);
            for (int t = 0; t < NT; ++t) out[t][r] = res[t];
        }
    }
}

// many tokens an expert (the prompt): signed int8 weights decoded once per block, activations as u8 (q8 + 128, once a call),
// sum(w * q) = sum(w * (q + 128)) - 128 * sum(w) with the second sum once a weight block; tokens in tiles of 16 and rows in
// groups of 8 so the tile's slice of a block and the group's accumulators stay in L1 (the AVX2 form's layout)
template <int TY>
void dot_rows_wide(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int T, float* const* out, int r0, int r1) {
    if (T <= 0 || r0 >= r1 || n < 0) return;
    constexpr int kTile = 16, kRows = 8;
    const int nb = n / QK_K;
    const size_t u_stride = (size_t) nb * 256u;
    static thread_local AlignedScratch512<uint8_t> ubuf;
    alignas(64) float accb[kRows * kTile * 8];
    uint8_t* uptr = u_stride > 0 ? ubuf.ensure((size_t) (T < kTile ? T : kTile) * u_stride) : nullptr;
    const __m512i zero = _mm512_setzero_si512(), one8 = _mm512_set1_epi8(1), flip = _mm512_set1_epi8((char) 0x80);
    for (int t0 = 0; t0 < T; t0 += kTile) {
        const int tt = T - t0 < kTile ? T - t0 : kTile;
        const block_q8_K* y[kTile];
        for (int t = 0; t < tt; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            uint8_t* u = uptr + (size_t) t * u_stride;
            for (int i = 0; i < nb; ++i)
                for (int j = 0; j < 4; ++j)
                    _mm512_store_si512((void*) (u + (size_t) i * 256 + 64 * j),
                                       _mm512_xor_si512(_mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j)), flip));
        }
        for (int rg = r0; rg < r1; rg += kRows) {
            const int rr = r1 - rg < kRows ? r1 - rg : kRows;
            for (int k = 0; k < rr * tt; ++k) _mm256_store_ps(&accb[(size_t) k * 8], _mm256_setzero_ps());
            for (int i = 0; i < nb; ++i)
                for (int q = 0; q < rr; ++q) {
                    const uint8_t* blk = w + (size_t) (rg + q) * row_bytes + (size_t) i * FmtX<TY>::bytes;
                    if (prefetch_ahead > 0) {
                        iq_prefetch_2lines(blk + (size_t) prefetch_ahead);
                    }
                    __m512i w8[4], sc[4];
                    __m512i corr = zero;
                    for (int j = 0; j < 4; ++j) {
                        __m512i g, s;
                        __mmask64 m;
                        FmtX<TY>::decode(blk, j, g, m, s);
                        w8[j] = _mm512_mask_sub_epi8(g, m, zero, g);
                        sc[j] = s;
                        corr = _mm512_dpwssd_epi32(corr, _mm512_maddubs_epi16(one8, w8[j]), s);
                    }
                    const __m256i corr128 = _mm256_slli_epi32(fold256(corr), 7);
                    const float dx = h2f(u16(blk));
                    float* accq = &accb[(size_t) q * tt * 8];
                    for (int t = 0; t < tt; ++t) {
                        const uint8_t* u = uptr + (size_t) t * u_stride + (size_t) i * 256;
                        if (t + 1 < tt) _mm_prefetch((const char*) (u + u_stride), _MM_HINT_T0);
                        __m512i a = zero;
                        for (int j = 0; j < 4; ++j)
                            a = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(_mm512_load_si512((const void*) (u + 64 * j)), w8[j]), sc[j]);
                        const __m256i s = _mm256_sub_epi32(fold256(a), corr128);
                        float* ap = accq + (size_t) t * 8;
                        _mm256_store_ps(ap, _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(s), _mm256_load_ps(ap)));
                    }
                }
            for (int q = 0; q < rr; ++q)
                for (int t = 0; t < tt; ++t)
                    out[t0 + t][rg + q] = FmtX<TY>::K * hsum8_ggml(_mm256_load_ps(&accb[((size_t) q * tt + t) * 8]));
        }
    }
}

template <int TY>
void dot_rows_x_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    switch (nt) {
        case 1: dot_rows_x<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows_x<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows_x<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows_x<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: dot_rows_x<TY, 5>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: dot_rows_x<TY, 6>(w, row_bytes, n, act, out, r0, r1); break;
        default: dot_rows_wide<TY>(w, row_bytes, n, act, nt, out, r0, r1); break;
    }
}


#include "iq_avx512_iq1_q50.inl"

}  // namespace

static bool has_vpopcnt() {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, 7, 0);
        return ((r[2] >> 14) & 1) != 0;   // AVX512_VPOPCNTDQ
#else
        unsigned a, b, c, d;
        __cpuid_count(7, 0, a, b, c, d);
        return ((c >> 14) & 1u) != 0;
#endif
    }();
    return ok;
}

void iq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (!blob || !act || !ff || nt <= 0 || r0 >= r1 || n < 0) return;
    iq_refresh_cfg();
    const bool vp = has_vpopcnt();
    switch (type) {
        case 16: vp ? gu_rows_nt<16, false, FmtX<16>>(nt, blob, gu_row, up_off, n, act, ff, r0, r1)
                    : gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: vp ? gu_rows_nt<17, false, FmtX<17>>(nt, blob, gu_row, up_off, n, act, ff, r0, r1)
                    : gu_rows_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: vp ? gu_rows_nt<18, false, FmtX<18>>(nt, blob, gu_row, up_off, n, act, ff, r0, r1)
                    : gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

// The linked ggml AVX2 singleton order, for the formats validated against its production dot.
void iq512_reference_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                             const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (!blob || !act || !ff || nt <= 0 || r0 >= r1 || n < 0) return;
    iq_refresh_cfg();
    const bool vp = has_vpopcnt();
    switch (type) {
        case 18: vp ? gu_rows_nt<18, true, FmtX<18>>(nt, blob, gu_row, up_off, n, act, ff, r0, r1)
                    : gu_rows_nt<18, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 23: gu_rows_nt<23, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (!w || !act || !out || nt <= 0 || r0 >= r1 || n < 0) return;
    iq_refresh_cfg();
    const bool vp = has_vpopcnt();
    switch (type) {
        case 16: vp ? dot_rows_nt<16, FmtX<16>>(nt, w, row_bytes, n, act, out, r0, r1)
                    : dot_rows_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: vp ? dot_rows_nt<17, FmtX<17>>(nt, w, row_bytes, n, act, out, r0, r1)
                    : dot_rows_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: vp ? dot_rows_nt<18, FmtX<18>>(nt, w, row_bytes, n, act, out, r0, r1)
                    : dot_rows_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

bool iq512_gather_on() noexcept { return iq_gather_env(); }

bool iq512x_supported(int type) noexcept {
    if (type == 19 || type == 29) return cpu_vnni_ok();
    return has_vpopcnt() && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22);
}

void iq512x_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1) {
    if (!w || !act || !out || nt <= 0 || r0 >= r1 || n < 0) return;
    iq_refresh_cfg();
    switch (type) {
        case 16: dot_rows_x_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_x_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_x_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 19: rows_1s_nt(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_x_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_x_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23: dot_rows_x_nt<23>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 29: rows_m_nt(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

// ---- gate + up in ONE pass over the activations (the idea of PR 5243's row_gu_dot, bsorensen110): the weights of the two rows are decoded side by
// side and each token's 64 activation bytes are loaded once and applied to both.  The sums are ggml's AVX2 dot's (the integer lanes folded to eight,
// f16 scale times y.d, eight float lanes, its hsum, K last), so a token's gate and up are ggml-cpu's vec_dot bit for bit at any token count: the
// same bits as the one-token path of native_expert.cpp (which runs ggml's dot), and the 2+ token rows differ from the 16-lane i-quant rows by
// rounding only.  The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from VPOPCNTDQ (FmtX).
namespace {

template <int TY, int NT>
void gu_fused(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    const int tile = iq_tile_rows(gu_row * 2u, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K));
    const int pf = prefetch_ahead;
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        int r = rt;
        if constexpr (NT <= 2) {
            // 2-row fused gate+up (4 weight rows sharing each 64B ZMM activation load) for Zen 5 dual-FMA/VNNI.
            for (; r + 1 < rt1; r += 2) {
                if (zen5_l2_tile && r + 2 < rt1) {
                    iq_prefetch_2lines(blob + (size_t) (r + 2) * gu_row);
                    iq_prefetch_2lines(blob + up_off + (size_t) (r + 2) * gu_row);
                }
                const uint8_t* gr0 = blob + (size_t) r * gu_row;
                const uint8_t* gr1 = gr0 + gu_row;
                const uint8_t* ur0 = blob + up_off + (size_t) r * gu_row;
                const uint8_t* ur1 = ur0 + gu_row;
                __m256 ag0[NT], au0[NT], ag1[NT], au1[NT];
                for (int t = 0; t < NT; ++t) ag0[t] = au0[t] = ag1[t] = au1[t] = _mm256_setzero_ps();
                for (int i = 0; i < nb; ++i) {
                    const size_t boff = (size_t) i * FmtX<TY>::bytes;
                    const uint8_t* gb0 = gr0 + boff;
                    const uint8_t* gb1 = gr1 + boff;
                    const uint8_t* ub0 = ur0 + boff;
                    const uint8_t* ub1 = ur1 + boff;
                    if (pf > 0) {
                        iq_prefetch_1line(gb0 + (size_t) pf);
                        iq_prefetch_1line(gb1 + (size_t) pf);
                        iq_prefetch_1line(ub0 + (size_t) pf);
                        iq_prefetch_1line(ub1 + (size_t) pf);
                    }
                    if (i + 1 < nb) {
                        for (int t = 0; t < NT; ++t) {
                            _mm_prefetch((const char*) (y[t][i + 1].qs), _MM_HINT_T0);
                            _mm_prefetch((const char*) (y[t][i + 1].qs + 128), _MM_HINT_T0);
                        }
                    }
                    __m512i ig0[NT], iu0[NT], ig1[NT], iu1[NT];
                    for (int t = 0; t < NT; ++t) ig0[t] = iu0[t] = ig1[t] = iu1[t] = zero;
                    for (int j = 0; j < 4; ++j) {
                        __m512i gg0, gs0, ug0, us0, gg1, gs1, ug1, us1;
                        __mmask64 gm0, um0, gm1, um1;
                        FmtX<TY>::decode(gb0, j, gg0, gm0, gs0);
                        FmtX<TY>::decode(ub0, j, ug0, um0, us0);
                        FmtX<TY>::decode(gb1, j, gg1, gm1, gs1);
                        FmtX<TY>::decode(ub1, j, ug1, um1, us1);
                        for (int t = 0; t < NT; ++t) {
                            const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                            ig0[t] = _mm512_dpwssd_epi32(ig0[t], _mm512_maddubs_epi16(gg0, _mm512_mask_sub_epi8(yv, gm0, zero, yv)), gs0);
                            iu0[t] = _mm512_dpwssd_epi32(iu0[t], _mm512_maddubs_epi16(ug0, _mm512_mask_sub_epi8(yv, um0, zero, yv)), us0);
                            ig1[t] = _mm512_dpwssd_epi32(ig1[t], _mm512_maddubs_epi16(gg1, _mm512_mask_sub_epi8(yv, gm1, zero, yv)), gs1);
                            iu1[t] = _mm512_dpwssd_epi32(iu1[t], _mm512_maddubs_epi16(ug1, _mm512_mask_sub_epi8(yv, um1, zero, yv)), us1);
                        }
                    }
                    const float dg0 = h2f(u16(gb0)), du0 = h2f(u16(ub0));
                    const float dg1 = h2f(u16(gb1)), du1 = h2f(u16(ub1));
                    for (int t = 0; t < NT; ++t) {
                        const float yd = y[t][i].d;
                        ag0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg0 * yd), _mm256_cvtepi32_ps(fold256(ig0[t])), ag0[t]);
                        au0[t] = _mm256_fmadd_ps(_mm256_set1_ps(du0 * yd), _mm256_cvtepi32_ps(fold256(iu0[t])), au0[t]);
                        ag1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg1 * yd), _mm256_cvtepi32_ps(fold256(ig1[t])), ag1[t]);
                        au1[t] = _mm256_fmadd_ps(_mm256_set1_ps(du1 * yd), _mm256_cvtepi32_ps(fold256(iu1[t])), au1[t]);
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    const float g0 = FmtX<TY>::K * hsum8_ggml(ag0[t]), u0 = FmtX<TY>::K * hsum8_ggml(au0[t]);
                    const float g1 = FmtX<TY>::K * hsum8_ggml(ag1[t]), u1 = FmtX<TY>::K * hsum8_ggml(au1[t]);
                    ff[t][r] = (g0 / (1.f + std::exp(-g0))) * u0;
                    ff[t][r + 1] = (g1 / (1.f + std::exp(-g1))) * u1;
                }
            }
        }
        for (; r < rt1; ++r) {
            if (zen5_l2_tile && r + 1 < rt1) {
                iq_prefetch_2lines(blob + (size_t) (r + 1) * gu_row);
                iq_prefetch_2lines(blob + up_off + (size_t) (r + 1) * gu_row);
            }
        const uint8_t* gr = blob + (size_t) r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
        __m256 ag[NT], au[NT];
        for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* gb = gr + (size_t) i * FmtX<TY>::bytes;
            const uint8_t* ub = ur + (size_t) i * FmtX<TY>::bytes;
            if (prefetch_ahead > 0) {
                iq_prefetch_2lines(gb + (size_t) prefetch_ahead);
                iq_prefetch_2lines(ub + (size_t) prefetch_ahead);
            }
            if (i + 1 < nb) {
                for (int t = 0; t < NT; ++t) _mm_prefetch((const char*) (y[t][i + 1].qs), _MM_HINT_T0);
            }
            __m512i ig[NT], iu[NT];
            for (int t = 0; t < NT; ++t) ig[t] = iu[t] = zero;
            for (int j = 0; j < 4; ++j) {
                __m512i gg, gs, ug, us;
                __mmask64 gm, um;
                FmtX<TY>::decode(gb, j, gg, gm, gs);
                FmtX<TY>::decode(ub, j, ug, um, us);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ig[t] = _mm512_dpwssd_epi32(ig[t], _mm512_maddubs_epi16(gg, _mm512_mask_sub_epi8(yv, gm, zero, yv)), gs);
                    iu[t] = _mm512_dpwssd_epi32(iu[t], _mm512_maddubs_epi16(ug, _mm512_mask_sub_epi8(yv, um, zero, yv)), us);
                }
            }
            const float dg = h2f(u16(gb)), du = h2f(u16(ub));
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][i].d;
                ag[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg * yd), _mm256_cvtepi32_ps(fold256(ig[t])), ag[t]);
                au[t] = _mm256_fmadd_ps(_mm256_set1_ps(du * yd), _mm256_cvtepi32_ps(fold256(iu[t])), au[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float g = FmtX<TY>::K * hsum8_ggml(ag[t]), u = FmtX<TY>::K * hsum8_ggml(au[t]);
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
        }
    }
}

template <int TY>
void gu_fused_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    switch (nt) {
        case 1: gu_fused<TY, 1>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_fused<TY, 2>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_fused<TY, 3>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_fused<TY, 4>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_fused<TY, 5>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_fused<TY, 6>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 6) {
                const int k = nt - t0 < 6 ? nt - t0 : 6;
                gu_fused_nt<TY>(k, blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
            }
    }
}

}  // namespace

bool iq512f_supported(int type) noexcept {
    if (type == 19 || type == 29) return cpu_vnni_ok();
    return has_vpopcnt() && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22);
}

void iq512_fused_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                         float* const* ff, int r0, int r1) {
    if (!blob || !act || !ff || nt <= 0 || r0 >= r1 || n < 0) return;
    iq_refresh_cfg();
    switch (type) {
        case 16: gu_fused_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_fused_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_fused_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 19: gu_fused_1s_nt(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_fused_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_fused_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 29: gu_fused_1m_nt(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}


void q50_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    if (!w || !hq || !out || nt <= 0 || r0 >= r1 || n < 0) return;
    iq_refresh_cfg();
    qd_rows_nt(nt, w, row_bytes, n, hq, out, r0, r1);
}

}  // namespace strata::kernels::cpu
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic pop
#endif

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

#include <atomic>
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
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        return (end != v && *end == '\0') ? (parsed != 0) : cpu_gather_fast();
    }
    return cpu_gather_fast();
}
// Wave 2 Lane 9: Zen 5 (Ryzen 7 9700X) AVX-512 DDR5 roofline prefetch & cache-line optimization.
// Default ON via lock-free std::atomic + std::strtol (zero static constructors, Delta-KLD = 0.0).
alignas(64) std::atomic<int> g_iq_zen5_roofline_opt{-1};
inline bool iq_zen5_roofline_opt_enabled() noexcept {
    const int cached = g_iq_zen5_roofline_opt.load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;
    const char* v = std::getenv("STRATA_ZEN5_ROOFLINE_OPT");
    int resolved = 1;
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end != v && *end == '\0') resolved = parsed != 0 ? 1 : 0;
    }
    g_iq_zen5_roofline_opt.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}
inline int iq_prefetch_env() noexcept {
    const char* v = std::getenv("STRATA_IQ_PREFETCH");
    if (v == nullptr || v[0] == '\0') return 2048;
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return 2048;
    return val < 0 ? 0 : (val > 65536 ? 65536 : (int) val);
}
struct alignas(64) IqRuntimeCfg {
    bool gather;
    int prefetch_ahead;
    bool zen5_nta_pf;
    bool zen5_l2_tile;
    bool zen5_roofline_opt;
};
// Trivial constant-initialized atomics + TLS (zero namespace-scope runtime constructors in AVX-512 TU; #391 safe).
// Refreshes once per batch epoch when inside NativeEnvBatchScope, or on every standalone call when epoch == 0.
alignas(64) std::atomic<uint64_t> g_iq_batch_epoch{0};
alignas(64) std::atomic<uint64_t> g_iq_batch_seq{0};
alignas(64) IqRuntimeCfg g_iq_batch_cfg{false, 2048, false, false, true};
inline thread_local IqRuntimeCfg tl_iq_cfg{false, 2048, false, false, true};
inline thread_local uint64_t tl_iq_epoch{0};

inline void iq_refresh_cfg_uncached(IqRuntimeCfg& dst) noexcept {
    dst.gather = iq_gather_env();
    dst.prefetch_ahead = iq_prefetch_env();
    dst.zen5_nta_pf = strata::kernels::zen5_nta_prefetch_enabled();
    dst.zen5_l2_tile = strata::kernels::zen5_l2_tile_blocking_enabled();
    dst.zen5_roofline_opt = iq_zen5_roofline_opt_enabled();
}
inline void iq_refresh_cfg() noexcept {
    const uint64_t ep = g_iq_batch_epoch.load(std::memory_order_acquire);
    if (ep != 0) {
        if (tl_iq_epoch != ep) {
            for (int tries = 0; tries < 4; ++tries) {
                const uint64_t s1 = g_iq_batch_seq.load(std::memory_order_acquire);
                if (s1 & 1ull) continue;
                const IqRuntimeCfg snap = g_iq_batch_cfg;
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint64_t s2 = g_iq_batch_seq.load(std::memory_order_relaxed);
                if (s1 == s2 && g_iq_batch_epoch.load(std::memory_order_acquire) == ep) {
                    tl_iq_cfg = snap;
                    tl_iq_epoch = ep;
                    return;
                }
            }
            iq_refresh_cfg_uncached(tl_iq_cfg);
            tl_iq_epoch = 0;
        }
        return;
    }
    tl_iq_epoch = 0;
    iq_refresh_cfg_uncached(tl_iq_cfg);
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
// R28 (Zen 5 AVX-512): Pack 2x uint32_t LUT loads in 64-bit GPRs before crossing to YMM/ZMM (cuts shuffle uops 3x).
inline __m256i tab8_u32(const uint32_t* t, size_t i0, size_t i1, size_t i2, size_t i3,
                        size_t i4, size_t i5, size_t i6, size_t i7) {
    const uint64_t p0 = (uint64_t) t[i0] | ((uint64_t) t[i1] << 32);
    const uint64_t p1 = (uint64_t) t[i2] | ((uint64_t) t[i3] << 32);
    const uint64_t p2 = (uint64_t) t[i4] | ((uint64_t) t[i5] << 32);
    const uint64_t p3 = (uint64_t) t[i6] | ((uint64_t) t[i7] << 32);
    return _mm256_set_epi64x((long long) p3, (long long) p2, (long long) p1, (long long) p0);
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

inline void iq_prefetch_2lines(const uint8_t* addr, bool nta) noexcept {
    if (nta) {
        strata::kernels::prefetch_nta(addr);
        strata::kernels::prefetch_nta(addr + 64);
    } else {
        _mm_prefetch((const char*) addr, _MM_HINT_T0);
        _mm_prefetch((const char*) addr + 64, _MM_HINT_T0);
    }
}
inline void iq_prefetch_2lines(const uint8_t* addr) noexcept {
    iq_prefetch_2lines(addr, tl_iq_cfg.zen5_nta_pf);
}

inline void iq_prefetch_1line(const uint8_t* addr, bool nta) noexcept {
    if (nta) strata::kernels::prefetch_nta(addr);
    else _mm_prefetch((const char*) addr, _MM_HINT_T0);
}
inline void iq_prefetch_1line(const uint8_t* addr) noexcept {
    iq_prefetch_1line(addr, tl_iq_cfg.zen5_nta_pf);
}

// Zen 5 two-tier L1/L2 DDR5 roofline prefetch: stage upcoming cache lines into 1 MiB private L2 (_MM_HINT_T1)
// at +2048B beyond the L1 distance so DDR5 row-miss latency (~80 ns) is hidden without thrashing 48 KiB L1D.
inline constexpr size_t kZen5IqL2ExtraBytes = 2048u;
inline void iq_prefetch_l2_2lines(const uint8_t* addr) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(addr), _MM_HINT_T1);
    _mm_prefetch(reinterpret_cast<const char*>(addr + 64), _MM_HINT_T1);
}
inline void iq_prefetch_l2_1line(const uint8_t* addr) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(addr), _MM_HINT_T1);
}
inline void iq_prefetch_q8k_block(const int8_t* qs, bool roofline_opt) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(qs), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(qs + 128), _MM_HINT_T0);
    if (roofline_opt) {
        _mm_prefetch(reinterpret_cast<const char*>(qs + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(qs + 192), _MM_HINT_T0);
    }
}

inline int iq_tile_rows(size_t row_bytes, int nrows, int nt, size_t act_bytes, bool l2_tile) noexcept {
    if (!l2_tile || nrows <= 0) return nrows > 0 ? nrows : 1;
    const int step = strata::kernels::plan_zen5_l2_tile(row_bytes, nrows, nt, act_bytes).tile_rows;
    return step > 0 ? step : nrows;
}
inline int iq_tile_rows(size_t row_bytes, int nrows, int nt, size_t act_bytes) noexcept {
    return iq_tile_rows(row_bytes, nrows, nt, act_bytes, tl_iq_cfg.zen5_l2_tile);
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
            T* next = static_cast<T*>(::operator new[](new_cap * sizeof(T), std::align_val_t{64}));
            if (ptr) ::operator delete[](ptr, std::align_val_t{64});
            ptr = next;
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

// The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from a 7-bit index whose 8th bit is the parity of the other seven (ksigns_iq2xs[i] =
// i | parity(i) << 7).  When AVX512_VPOPCNTDQ + VL is available (VP=true), popcount computes all eight masks in one vector.
inline __mmask64 sign_mask_from_idx(__m256i si) {
    const __m256i par = _mm256_slli_epi32(_mm256_and_si256(_mm256_popcnt_epi32(si), _mm256_set1_epi32(1)), 7);
    return _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(_mm256_or_si256(si, par))));
}
inline __m256i sign_idx_xxs(uint32_t lo4, uint32_t hi4) {   // four 7-bit fields of each of two words -> eight dwords
    const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int) lo4)), _mm_set1_epi32((int) hi4), 1);
    return _mm256_and_si256(_mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127));
}
inline __mmask64 sign_mask_xxs_tbl(uint32_t lo4, uint32_t hi4) {
    const uint64_t s = (uint64_t) ksigns_iq2xs[lo4 & 127] | ((uint64_t) ksigns_iq2xs[(lo4 >> 7) & 127] << 8) |
                       ((uint64_t) ksigns_iq2xs[(lo4 >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(lo4 >> 21) & 127] << 24) |
                       ((uint64_t) ksigns_iq2xs[hi4 & 127] << 32) | ((uint64_t) ksigns_iq2xs[(hi4 >> 7) & 127] << 40) |
                       ((uint64_t) ksigns_iq2xs[(hi4 >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(hi4 >> 21) & 127] << 56);
    return _cvtu64_mask64(s);
}

inline __m256i fold256(__m512i a) { return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)); }

inline float hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// ---- per format: 64 values (chunk j of a 256-value block) -> grid magnitudes, sign mask, scales
template <int TY, bool VP = false> struct Fmt;
template <int TY> using FmtX = Fmt<TY, true>;

template <bool VP> struct Fmt<16, VP> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc, bool use_gather) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = use_gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                       : tab8_u64(iq2xxs_grid, a0 & 255, (a0 >> 8) & 255, (a0 >> 16) & 255, a0 >> 24,
                                  b0 & 255, (b0 >> 8) & 255, (b0 >> 16) & 255, b0 >> 24);
        if constexpr (VP) m = sign_mask_from_idx(sign_idx_xxs(a1, b1));
        else m = sign_mask_xxs_tbl(a1, b1);
        sc = scales2(2 * (int) (a1 >> 28) + 1, 2 * (int) (b1 >> 28) + 1);
    }
};

template <bool VP> struct Fmt<17, VP> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc, bool use_gather) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        if constexpr (VP) {
            const __m256i q32 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q));
            g = use_gather ? gather64(_mm256_and_si256(q32, _mm256_set1_epi32(511)), iq2xs_grid)
                           : tab8_u64(iq2xs_grid, v[0] & 511, v[1] & 511, v[2] & 511, v[3] & 511,
                                      v[4] & 511, v[5] & 511, v[6] & 511, v[7] & 511);
            m = sign_mask_from_idx(_mm256_srli_epi32(q32, 9));
        } else {
            g = use_gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                           : tab8_u64(iq2xs_grid, v[0] & 511, v[1] & 511, v[2] & 511, v[3] & 511,
                                      v[4] & 511, v[5] & 511, v[6] & 511, v[7] & 511);
            uint64_t s = 0;
            for (int l = 0; l < 8; ++l) s |= (uint64_t) ksigns_iq2xs[v[l] >> 9] << (8 * l);
            m = _cvtu64_mask64(s);
        }
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <bool VP> struct Fmt<22, VP> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc, bool use_gather) {
        const uint8_t* qs = b + 2 + 8 * j;
        const uint8_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (use_gather) {
            const __m256i hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1),
                                                                   _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2)), _mm256_set1_epi32(0x300));
            g = gather64(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) qs)), hi), iq2s_grid);
        } else {
            g = tab8_u64(iq2s_grid, qs[0] | ((h0 << 8) & 0x300), qs[1] | ((h0 << 6) & 0x300),
                         qs[2] | ((h0 << 4) & 0x300), qs[3] | ((h0 << 2) & 0x300),
                         qs[4] | ((h1 << 8) & 0x300), qs[5] | ((h1 << 6) & 0x300),
                         qs[6] | ((h1 << 4) & 0x300), qs[7] | ((h1 << 2) & 0x300));
        }
        m = _cvtu64_mask64(u64(b + 2 + 32 + 8 * j));
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <bool VP> struct Fmt<18, VP> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc, bool use_gather) {
        const uint8_t* q = b + 2 + 16 * j;
        g = use_gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                       : tab16_u32(iq3xxs_grid, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7],
                                   q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        if constexpr (VP) m = sign_mask_from_idx(sign_idx_xxs(a, c));
        else m = sign_mask_xxs_tbl(a, c);
        sc = scales2(2 * (int) (a >> 28) + 1, 2 * (int) (c >> 28) + 1);
    }
};

template <bool VP> struct Fmt<21, VP> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc, bool use_gather) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (use_gather) {
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q));
            idx = _mm512_mask_add_epi32(idx, (__mmask16) (h0 | (h1 << 8)), idx, _mm512_set1_epi32(256));
            g = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
        } else {
#if defined(__BMI2__)
            const uint64_t hi0 = _pdep_u64(h0, 0x0101010101010101ULL);
            const uint64_t hi1 = _pdep_u64(h1, 0x0101010101010101ULL);
            const __m128i qv = _mm_loadu_si128((const __m128i*) q);
            const __m128i hv = _mm_set_epi64x((long long) hi1, (long long) hi0);
            alignas(32) uint16_t idx[16];
            _mm_store_si128((__m128i*) idx,       _mm_unpacklo_epi8(qv, hv));
            _mm_store_si128((__m128i*) (idx + 8), _mm_unpackhi_epi8(qv, hv));
            g = tab16_u32(iq3s_grid, idx[0], idx[1], idx[2], idx[3], idx[4], idx[5], idx[6], idx[7],
                          idx[8], idx[9], idx[10], idx[11], idx[12], idx[13], idx[14], idx[15]);
#else
#define G3(k, h, kk) (size_t) (q[k] | (((h >> kk) & 1) << 8))
            g = tab16_u32(iq3s_grid, G3(0, h0, 0), G3(1, h0, 1), G3(2, h0, 2), G3(3, h0, 3),
                          G3(4, h0, 4), G3(5, h0, 5), G3(6, h0, 6), G3(7, h0, 7),
                          G3(8, h1, 0), G3(9, h1, 1), G3(10, h1, 2), G3(11, h1, 3),
                          G3(12, h1, 4), G3(13, h1, 5), G3(14, h1, 6), G3(15, h1, 7));
#undef G3
#endif
        }
        m = _cvtu64_mask64(u64(b + 74 + 8 * j));
        const uint8_t s = b[106 + j];
        sc = scales2(2 * (s & 15) + 1, 2 * (s >> 4) + 1);
    }
};

// IQ4_XS (23): d, scales_h (u16), scales_l[4], qs[128].
template <bool VP> struct Fmt<23, VP> {
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc, bool /*use_gather*/) {
        // Zen 5 512-bit nibble unpack: [p0, p1, p0>>4, p1>>4] -> shufi64x2(0xD8) -> [p0, p0>>4, p1, p1>>4] & 0x0f
        const __m256i b01 = _mm256_loadu_si256((const __m256i*) (b + 8 + 32 * j));
        const __m512i lh = _mm512_inserti64x4(_mm512_castsi256_si512(b01), _mm256_srli_epi16(b01, 4), 1);
        const __m512i nib = _mm512_and_si512(_mm512_shuffle_i64x2(lh, lh, 0xD8), _mm512_set1_epi8(0x0f));
        const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
        const __m512i q4 = _mm512_shuffle_epi8(lut, nib);
        g = _mm512_abs_epi8(q4);
        m = _mm512_movepi8_mask(q4);
        const uint8_t sl = b[4 + j];
        const uint16_t sh = (uint16_t) (u16(b + 2) >> (4 * j));
        sc = scales2(((sl & 0x0f) | ((sh << 4) & 0x30)) - 32, ((sl >> 4) | ((sh << 2) & 0x30)) - 32);
    }
};

template <bool Singleton> struct IqAccVec { using type = __m512; };
template <> struct IqAccVec<true> { using type = __m256; };

template <int TY, int NT, bool Singleton = false, typename Dec = Fmt<TY>>
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res,
                    const IqRuntimeCfg& cfg) {
    // Decode weights once for the group; select the accumulation order at compile time.
    using Acc = typename IqAccVec<Singleton>::type;
    Acc accf[NT];
    for (int t = 0; t < NT; ++t) {
        if constexpr (Singleton) accf[t] = _mm256_setzero_ps();
        else accf[t] = _mm512_setzero_ps();
    }
    const __m512i zero = _mm512_setzero_si512();
    const int pf = cfg.prefetch_ahead;
    const bool nta = cfg.zen5_nta_pf;
    const bool use_gather = cfg.gather;
    const bool roof = cfg.zen5_roofline_opt;
    const size_t pf_l2 = (size_t) pf + kZen5IqL2ExtraBytes;
    const size_t row_len = (size_t) nblocks * Dec::bytes;
    for (int i = 0; i < nblocks; ++i) {
        const size_t boff = (size_t) i * Dec::bytes;
        const uint8_t* blk = row + boff;
        if (pf > 0 && boff + (size_t) pf + 64 < row_len) {
            iq_prefetch_2lines(blk + (size_t) pf, nta);
        } else if (pf > 0 && boff + (size_t) pf < row_len) {
            iq_prefetch_1line(blk + (size_t) pf, nta);
        }
        if (roof && !nta && pf > 0 && boff + pf_l2 + 64 < row_len) {
            iq_prefetch_l2_2lines(blk + pf_l2);
        }
        if (i + 1 < nblocks) {
            for (int t = 0; t < NT; ++t) {
                iq_prefetch_q8k_block(y[t][i + 1].qs, roof);
            }
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = zero;
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            Dec::decode(blk, j, g, m, sc, use_gather);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        if constexpr (Singleton) {
            const float dx = h2f(u16(blk));
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(acci[t])), accf[t]);
        } else {
            const float dx = h2f(u16(blk)) * Dec::K;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm512_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), _mm512_cvtepi32_ps(acci[t]), accf[t]);
        }
    }
    if constexpr (Singleton) {
        for (int t = 0; t < NT; ++t) res[t] = Dec::K * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(accf[t]);
    }
}

template <int TY, int NT, bool Singleton = false, typename Dec = Fmt<TY>>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    const IqRuntimeCfg cfg = tl_iq_cfg;
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    alignas(64) float g[NT], u[NT];
    const int tile = iq_tile_rows(gu_row * 2u, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K), cfg.zen5_l2_tile);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        for (int r = rt; r < rt1; ++r) {
            if (r + 1 < rt1) {
                if (cfg.zen5_l2_tile) {
                    iq_prefetch_2lines(blob + (size_t) (r + 1) * gu_row, cfg.zen5_nta_pf);
                    iq_prefetch_2lines(blob + up_off + (size_t) (r + 1) * gu_row, cfg.zen5_nta_pf);
                } else if (cfg.zen5_roofline_opt) {
                    iq_prefetch_l2_2lines(blob + (size_t) (r + 1) * gu_row);
                    iq_prefetch_l2_2lines(blob + up_off + (size_t) (r + 1) * gu_row);
                }
            }
            row_dot<TY, NT, Singleton, Dec>(blob + (size_t) r * gu_row, nb, y, g, cfg);
            row_dot<TY, NT, Singleton, Dec>(blob + up_off + (size_t) r * gu_row, nb, y, u, cfg);
            for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

template <int TY, int NT, typename Dec = Fmt<TY>>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const IqRuntimeCfg cfg = tl_iq_cfg;
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    alignas(64) float res[NT];
    const int nb = n / QK_K;
    const int tile = iq_tile_rows(row_bytes, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K), cfg.zen5_l2_tile);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        for (int r = rt; r < rt1; ++r) {
            if (r + 1 < rt1) {
                if (cfg.zen5_l2_tile) iq_prefetch_2lines(w + (size_t) (r + 1) * row_bytes, cfg.zen5_nta_pf);
                else if (cfg.zen5_roofline_opt) iq_prefetch_l2_2lines(w + (size_t) (r + 1) * row_bytes);
            }
            row_dot<TY, NT, false, Dec>(w + (size_t) r * row_bytes, nb, y, res, cfg);
            for (int t = 0; t < NT; ++t) out[t][r] = res[t];
        }
    }
}

template <int TY, bool Singleton = false, typename Dec = Fmt<TY>>
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        switch (nt - t0 < 8 ? nt - t0 : 8) {
            case 1: gu_rows<TY, 1, Singleton, Dec>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 2: gu_rows<TY, 2, Singleton, Dec>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 3: gu_rows<TY, 3, Singleton, Dec>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 4: gu_rows<TY, 4, Singleton, Dec>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 5: gu_rows<TY, 5, Singleton, Dec>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 6: gu_rows<TY, 6, Singleton, Dec>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 7: gu_rows<TY, 7, Singleton, Dec>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            default: gu_rows<TY, 8, Singleton, Dec>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
        }
    }
}

template <int TY, typename Dec = Fmt<TY>>
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        switch (nt - t0 < 4 ? nt - t0 : 4) {
            case 1: dot_rows<TY, 1, Dec>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: dot_rows<TY, 2, Dec>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 3: dot_rows<TY, 3, Dec>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            default: dot_rows<TY, 4, Dec>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
        }
    }
}

template <int TY, int NT>
inline void row_dot_x2(const uint8_t* row0, const uint8_t* row1, int nblocks, const block_q8_K* const* y,
                       float* res0, float* res1, const IqRuntimeCfg& cfg) {
    __m256 accf0[NT], accf1[NT];
    for (int t = 0; t < NT; ++t) { accf0[t] = _mm256_setzero_ps(); accf1[t] = _mm256_setzero_ps(); }
    const __m512i zero = _mm512_setzero_si512();
    const int pf = cfg.prefetch_ahead;
    const bool nta = cfg.zen5_nta_pf;
    const bool use_gather = cfg.gather;
    const bool roof = cfg.zen5_roofline_opt;
    const size_t pf_l2 = (size_t) pf + kZen5IqL2ExtraBytes;
    const size_t row_len = (size_t) nblocks * FmtX<TY>::bytes;
    for (int i = 0; i < nblocks; ++i) {
        const size_t boff = (size_t) i * FmtX<TY>::bytes;
        const uint8_t* blk0 = row0 + boff;
        const uint8_t* blk1 = row1 + boff;
        if (pf > 0 && boff + (size_t) pf < row_len) {
            iq_prefetch_1line(blk0 + (size_t) pf, nta);
            iq_prefetch_1line(blk1 + (size_t) pf, nta);
        }
        if (roof && !nta && pf > 0 && boff + pf_l2 < row_len) {
            iq_prefetch_l2_1line(blk0 + pf_l2);
            iq_prefetch_l2_1line(blk1 + pf_l2);
        }
        if (i + 1 < nblocks) {
            for (int t = 0; t < NT; ++t) {
                iq_prefetch_q8k_block(y[t][i + 1].qs, roof);
            }
        }
        __m512i acci0[NT], acci1[NT];
        for (int t = 0; t < NT; ++t) { acci0[t] = zero; acci1[t] = zero; }
        for (int j = 0; j < 4; ++j) {
            __m512i g0, sc0, g1, sc1;
            __mmask64 m0, m1;
            FmtX<TY>::decode(blk0, j, g0, m0, sc0, use_gather);
            FmtX<TY>::decode(blk1, j, g1, m1, sc1, use_gather);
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

// Zen 5 4-row activation reuse (NT <= 2): loads each 64B Q8_K activation slice once into a ZMM register
// and feeds four independent vpdpwssd/vfmadd231ps chains (bit-exact with row_dot<Singleton=true> and ggml AVX2).
template <int TY, int NT = 1>
inline void row_dot_x4(const uint8_t* row0, const uint8_t* row1, const uint8_t* row2, const uint8_t* row3,
                       int nblocks, const block_q8_K* const* y, float* res0, float* res1, float* res2, float* res3,
                       const IqRuntimeCfg& cfg) {
    __m256 accf0[NT], accf1[NT], accf2[NT], accf3[NT];
    for (int t = 0; t < NT; ++t) accf0[t] = accf1[t] = accf2[t] = accf3[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    const int pf = cfg.prefetch_ahead;
    const bool nta = cfg.zen5_nta_pf;
    const bool use_gather = cfg.gather;
    const bool roof = cfg.zen5_roofline_opt;
    const size_t pf_l2 = (size_t) pf + kZen5IqL2ExtraBytes;
    const size_t row_len = (size_t) nblocks * FmtX<TY>::bytes;
    for (int i = 0; i < nblocks; ++i) {
        const size_t boff = (size_t) i * FmtX<TY>::bytes;
        const uint8_t* blk0 = row0 + boff;
        const uint8_t* blk1 = row1 + boff;
        const uint8_t* blk2 = row2 + boff;
        const uint8_t* blk3 = row3 + boff;
        if (pf > 0 && boff + (size_t) pf < row_len) {
            iq_prefetch_1line(blk0 + (size_t) pf, nta);
            iq_prefetch_1line(blk1 + (size_t) pf, nta);
            iq_prefetch_1line(blk2 + (size_t) pf, nta);
            iq_prefetch_1line(blk3 + (size_t) pf, nta);
        }
        if (roof && !nta && pf > 0 && boff + pf_l2 < row_len) {
            iq_prefetch_l2_1line(blk0 + pf_l2);
            iq_prefetch_l2_1line(blk1 + pf_l2);
            iq_prefetch_l2_1line(blk2 + pf_l2);
            iq_prefetch_l2_1line(blk3 + pf_l2);
        }
        if (i + 1 < nblocks) {
            for (int t = 0; t < NT; ++t) {
                iq_prefetch_q8k_block(y[t][i + 1].qs, roof);
            }
        }
        __m512i a0[NT], a1[NT], a2[NT], a3[NT];
        for (int t = 0; t < NT; ++t) a0[t] = a1[t] = a2[t] = a3[t] = zero;
        for (int j = 0; j < 4; ++j) {
            // Load yv[t] once and decode one row at a time to avoid ZMM register spills across 4 rows.
            __m512i yv[NT];
            for (int t = 0; t < NT; ++t) yv[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
            __m512i g, sc;
            __mmask64 m;
            FmtX<TY>::decode(blk0, j, g, m, sc, use_gather);
            for (int t = 0; t < NT; ++t) a0[t] = _mm512_dpwssd_epi32(a0[t], _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv[t], m, zero, yv[t])), sc);
            FmtX<TY>::decode(blk1, j, g, m, sc, use_gather);
            for (int t = 0; t < NT; ++t) a1[t] = _mm512_dpwssd_epi32(a1[t], _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv[t], m, zero, yv[t])), sc);
            FmtX<TY>::decode(blk2, j, g, m, sc, use_gather);
            for (int t = 0; t < NT; ++t) a2[t] = _mm512_dpwssd_epi32(a2[t], _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv[t], m, zero, yv[t])), sc);
            FmtX<TY>::decode(blk3, j, g, m, sc, use_gather);
            for (int t = 0; t < NT; ++t) a3[t] = _mm512_dpwssd_epi32(a3[t], _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv[t], m, zero, yv[t])), sc);
        }
        const float d0 = h2f(u16(blk0)), d1 = h2f(u16(blk1)), d2 = h2f(u16(blk2)), d3 = h2f(u16(blk3));
        for (int t = 0; t < NT; ++t) {
            const float dy = y[t][i].d;
            accf0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy), _mm256_cvtepi32_ps(fold256(a0[t])), accf0[t]);
            accf1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy), _mm256_cvtepi32_ps(fold256(a1[t])), accf1[t]);
            accf2[t] = _mm256_fmadd_ps(_mm256_set1_ps(d2 * dy), _mm256_cvtepi32_ps(fold256(a2[t])), accf2[t]);
            accf3[t] = _mm256_fmadd_ps(_mm256_set1_ps(d3 * dy), _mm256_cvtepi32_ps(fold256(a3[t])), accf3[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = FmtX<TY>::K * hsum8_ggml(accf0[t]);
        res1[t] = FmtX<TY>::K * hsum8_ggml(accf1[t]);
        res2[t] = FmtX<TY>::K * hsum8_ggml(accf2[t]);
        res3[t] = FmtX<TY>::K * hsum8_ggml(accf3[t]);
    }
}

template <int TY, int NT>
void dot_rows_x(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const IqRuntimeCfg cfg = tl_iq_cfg;
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const int tile = iq_tile_rows(row_bytes, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K), cfg.zen5_l2_tile);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        int r = rt;
        if constexpr (NT == 1) {
            for (; r + 3 < rt1; r += 4) {
                if (cfg.zen5_l2_tile && r + 4 < rt1) iq_prefetch_2lines(w + (size_t) (r + 4) * row_bytes, cfg.zen5_nta_pf);
                row_dot_x4<TY, 1>(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes,
                                  w + (size_t) (r + 2) * row_bytes, w + (size_t) (r + 3) * row_bytes,
                                  nb, y, &out[0][r], &out[0][r + 1], &out[0][r + 2], &out[0][r + 3], cfg);
            }
        }
        if constexpr (NT <= 2) {
            float res0[NT], res1[NT];
            for (; r + 1 < rt1; r += 2) {
                if (cfg.zen5_l2_tile && r + 2 < rt1) iq_prefetch_2lines(w + (size_t) (r + 2) * row_bytes, cfg.zen5_nta_pf);
                row_dot_x2<TY, NT>(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes, nb, y, res0, res1, cfg);
                for (int t = 0; t < NT; ++t) { out[t][r] = res0[t]; out[t][r + 1] = res1[t]; }
            }
        }
        float res[NT];
        for (; r < rt1; ++r) {
            if (cfg.zen5_l2_tile && r + 1 < rt1) iq_prefetch_2lines(w + (size_t) (r + 1) * row_bytes, cfg.zen5_nta_pf);
            row_dot<TY, NT, true, FmtX<TY>>(w + (size_t) r * row_bytes, nb, y, res, cfg);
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
    const IqRuntimeCfg cfg = tl_iq_cfg;
    const int pf = cfg.prefetch_ahead;
    const bool nta = cfg.zen5_nta_pf;
    const bool use_gather = cfg.gather;
    const bool roof = cfg.zen5_roofline_opt;
    const size_t pf_l2 = (size_t) pf + kZen5IqL2ExtraBytes;
    constexpr int kTile = 16, kRows = 8;
    const int nb = n / QK_K;
    const size_t row_len = (size_t) nb * FmtX<TY>::bytes;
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
                    const size_t boff = (size_t) i * FmtX<TY>::bytes;
                    const uint8_t* blk = w + (size_t) (rg + q) * row_bytes + boff;
                    if (pf > 0 && boff + (size_t) pf + 64 < row_len) {
                        iq_prefetch_2lines(blk + (size_t) pf, nta);
                    }
                    if (roof && !nta && pf > 0 && boff + pf_l2 + 64 < row_len) {
                        iq_prefetch_l2_2lines(blk + pf_l2);
                    }
                    __m512i w8[4], sc[4];
                    __m512i corr = zero;
                    for (int j = 0; j < 4; ++j) {
                        __m512i g, s;
                        __mmask64 m;
                        FmtX<TY>::decode(blk, j, g, m, s, use_gather);
                        w8[j] = _mm512_mask_sub_epi8(g, m, zero, g);
                        sc[j] = s;
                        corr = _mm512_dpwssd_epi32(corr, _mm512_maddubs_epi16(one8, w8[j]), s);
                    }
                    const __m256i corr128 = _mm256_slli_epi32(fold256(corr), 7);
                    const float dx = h2f(u16(blk));
                    float* accq = &accb[(size_t) q * tt * 8];
                    for (int t = 0; t < tt; ++t) {
                        const uint8_t* u = uptr + (size_t) t * u_stride + (size_t) i * 256;
                        if (t + 1 < tt) {
                            _mm_prefetch((const char*) (u + u_stride), _MM_HINT_T0);
                            if (roof) {
                                _mm_prefetch((const char*) (u + u_stride + 64), _MM_HINT_T0);
                                _mm_prefetch((const char*) (u + u_stride + 128), _MM_HINT_T0);
                                _mm_prefetch((const char*) (u + u_stride + 192), _MM_HINT_T0);
                            }
                        }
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
    const IqRuntimeCfg cfg = tl_iq_cfg;
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const int tile = iq_tile_rows(gu_row * 2u, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K), cfg.zen5_l2_tile);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        int r = rt;
        if constexpr (NT <= 2) {
            alignas(64) float g0[NT], u0[NT], g1[NT], u1[NT];
            for (; r + 1 < rt1; r += 2) {
                if (cfg.zen5_l2_tile && r + 2 < rt1) {
                    iq_prefetch_2lines(blob + (size_t) (r + 2) * gu_row, cfg.zen5_nta_pf);
                    iq_prefetch_2lines(blob + up_off + (size_t) (r + 2) * gu_row, cfg.zen5_nta_pf);
                }
                const uint8_t* gr0 = blob + (size_t) r * gu_row;
                const uint8_t* ur0 = blob + up_off + (size_t) r * gu_row;
                row_dot_x4<TY, NT>(gr0, ur0, gr0 + gu_row, ur0 + gu_row, nb, y, g0, u0, g1, u1, cfg);
                for (int t = 0; t < NT; ++t) {
                    ff[t][r] = (g0[t] / (1.f + std::exp(-g0[t]))) * u0[t];
                    ff[t][r + 1] = (g1[t] / (1.f + std::exp(-g1[t]))) * u1[t];
                }
            }
        }
        float g[NT], u[NT];
        for (; r < rt1; ++r) {
            if (cfg.zen5_l2_tile && r + 1 < rt1) {
                iq_prefetch_2lines(blob + (size_t) (r + 1) * gu_row, cfg.zen5_nta_pf);
                iq_prefetch_2lines(blob + up_off + (size_t) (r + 1) * gu_row, cfg.zen5_nta_pf);
            }
            row_dot_x2<TY, NT>(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, nb, y, g, u, cfg);
            for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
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

void iq512_env_batch_begin(uint64_t epoch) noexcept {
    g_iq_batch_seq.fetch_add(1, std::memory_order_release);
    iq_refresh_cfg_uncached(g_iq_batch_cfg);
    g_iq_batch_seq.fetch_add(1, std::memory_order_release);
    g_iq_batch_epoch.store(epoch, std::memory_order_release);
}

void iq512_env_batch_end() noexcept {
    g_iq_batch_epoch.store(0, std::memory_order_release);
}

}  // namespace strata::kernels::cpu
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic pop
#endif

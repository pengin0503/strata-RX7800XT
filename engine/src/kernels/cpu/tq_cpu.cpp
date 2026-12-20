// src/kernels/cpu/tq_cpu.cpp - see include/strata/kernels/cpu/tq_cpu.hpp: the state table, the scalar reference
// kernel, the activation unpacking and the run-time ISA choice.  Compiled for the baseline x86-64 (no AVX) or with
// target SIMD flags (AVX2 / AVX-512BW + F16C for vectorized unpack_act); the AVX2 / AVX-512 row kernels are in their
// own translation units.
#include "strata/kernels/cpu/tq_cpu.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include "tq_states.hpp"
#include "tq_computed.hpp"
#include "ggml-common-tq.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>

#if defined(__x86_64__) || defined(_M_X64) || defined(__AVX512F__) || defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif

// The AVX2 / AVX-512 units (tq_avx2.cpp, tq_avx512.cpp) exist on x86-64 builds only; anything else (arm64: the Metal build)
// runs the scalar kernel.
#if defined(__x86_64__) || defined(_M_X64)
#define STRATA_TQ_X86 1
#endif

#if defined(__F16C__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__)))
#define STRATA_TQ_F16C 1
#endif

namespace strata::kernels::cpu {
namespace {

alignas(64) int16_t g_table[(tq_detail::kTqStateMask + 1) * 4];
alignas(64) int16_t g_table_c[(tq_detail::kTqStateMask + 1) * 4];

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
        if (n == 0) return ptr;
        if (n > cap) {
            if (n > std::numeric_limits<size_t>::max() - 63u) throw std::bad_alloc();
            const size_t new_cap = (n + 63u) & ~size_t(63u);
            if (new_cap > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::bad_alloc();
            if (ptr) {
                ::operator delete[](ptr, std::align_val_t{64});
                ptr = nullptr;
                cap = 0;
            }
            ptr = static_cast<T*>(::operator new[](new_cap * sizeof(T), std::align_val_t{64}));
            cap = new_cap;
        }
        return ptr;
    }
};

void fill_table() {
    for (uint32_t s = 0; s <= tq_detail::kTqStateMask; ++s) {
        const uint32_t x = s * 0x9e3779b1u;
        const uint32_t pts[2] = {x >> 21, (x >> 10) & 2047u};   // the hash's two codebook points
        for (int h = 0; h < 2; ++h)
            for (int j = 0; j < 2; ++j) {
                // fp16 * 2^13 is exact in float; round half away from zero, as the fork's ggml-cpu table does
                const float v = tq_detail::tq_half_to_float(tq_lut_f16[2 * pts[h] + j]) * 8192.0f;
                g_table[4 * s + 2 * h + j] = (int16_t) (v < 0.0f ? v - 0.5f : v + 0.5f);
            }
    }
}

void fill_table_computed() {
    for (uint32_t s = 0; s <= tq_detail::kTqStateMask; ++s) tq_detail::comp_state4(s, g_table_c + 4 * s);
}

int env_isa_cap() {
    const char* e = std::getenv("STRATA_TQ_ISA");
    if (e == nullptr || *e == 0) return 2;
    if (std::strcmp(e, "scalar") == 0) return 0;
    if (std::strcmp(e, "avx2") == 0) return 1;
    return 2;
}

template <int KB>
void rows_scalar_t(const int16_t* tab, const uint8_t* w, size_t row_bytes, int n, const tq_detail::TqAct* const* a, int nt,
                   float* const* out, int r0, int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 4 * KB;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
#if defined(STRATA_TQ_X86)
        if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(w + (size_t) (r + 1) * row_bytes), _MM_HINT_T1);
#endif
        alignas(64) float acc[kTqMaxTokens][4] = {};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
#if defined(STRATA_TQ_X86)
            if (i + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(blk + 4 * bsz), _MM_HINT_T0);
#endif
            const float dx = tq_detail::tq_half_to_float(tq_detail::tq_ld16(blk));
            uint32_t st[32];
            tq_detail::tq_states<KB>(blk + 2, st);
            for (int t = 0; t < nt; ++t) {
                const int16_t* q = a[t]->q + 128 * i;
                for (int k = 0; k < 4; ++k) {
                    int32_t s = 0;
                    for (int j = 0; j < 8; ++j) {
                        const int16_t* wv = tab + 4 * st[8 * k + j];
                        const int16_t* qv = q + 32 * k + 4 * j;
                        s += wv[0] * qv[0] + wv[1] * qv[1] + wv[2] * qv[2] + wv[3] * qv[3];
                    }
                    const float sc = dx * a[t]->d[4 * i + k];
                    acc[t][k] = std::fma((float) s, sc, acc[t][k]);
                }
            }
        }
        for (int t = 0; t < nt; ++t)
            out[t][r] = ((acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3])) * (1.0f / 8192.0f);
    }
}

// TQP (Gyro-L): 64 pair-trellis steps of 2 weights; a 32-value group is 16 steps.  The table row holds the
// TQ2_T state's two pairs; TQP uses the first pair only (weight 2t+j = lut[2*hyb(2*s)+j]).
template <int KB>
void rows_scalar_tqp_t(const uint8_t* w, size_t row_bytes, int n, const tq_detail::TqAct* const* a, int nt,
                       float* const* out, int r0, int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 8 * KB;
    const int16_t* tab = tq_state_table();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
#if defined(STRATA_TQ_X86)
        if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(w + (size_t) (r + 1) * row_bytes), _MM_HINT_T1);
#endif
        alignas(64) float acc[kTqMaxTokens][4] = {};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
#if defined(STRATA_TQ_X86)
            if (i + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(blk + 4 * bsz), _MM_HINT_T0);
#endif
            const float dx = tq_detail::tq_half_to_float(tq_detail::tq_ld16(blk));
            uint32_t st[64];
            tq_detail::tq_states_tqp<KB>(blk + 2, st);
            for (int t = 0; t < nt; ++t) {
                const int16_t* q = a[t]->q + 128 * i;
                for (int k = 0; k < 4; ++k) {
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) {   // step 16k+j: two weights
                        const int16_t* wv = tab + 4 * st[16 * k + j];
                        const int16_t* qv = q + 32 * k + 2 * j;
                        s += wv[0] * qv[0] + wv[1] * qv[1];
                    }
                    const float sc = dx * a[t]->d[4 * i + k];
                    acc[t][k] = std::fma((float) s, sc, acc[t][k]);
                }
            }
        }
        for (int t = 0; t < nt; ++t)
            out[t][r] = ((acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3])) * (1.0f / 8192.0f);
    }
}

}  // namespace

const int16_t* tq_state_table() {
    static std::once_flag once;
    std::call_once(once, fill_table);
    return g_table;
}

const int16_t* tq_state_table_computed() {
    static std::once_flag once;
    std::call_once(once, fill_table_computed);
    return g_table_c;
}

const int16_t* tq_state_table_for(int t) { return (t == kTqTypeK5X || t == kTqTypeK4X) ? tq_state_table_computed() : tq_state_table(); }

bool tq_supported(int t) noexcept {
    return t == 144 || t == 145 || t == 146 || t == 147 || t == 148 || t == 149 ||
           t == kTqTypeK5X || t == kTqTypeK4X || t == kTqTypeK5T || t == kTqTypeK4T;
}

int tq_kbits(int t) noexcept {
    if (t == 148) return 6;                                   // TQP6
    if (t == 144) return 8;
    if (t == 146 || t == 149) return 7;
    if (t == 145) return 6;
    if (t == 147 || t == kTqTypeK5X || t == kTqTypeK5T) return 5;
    if (t == kTqTypeK4X || t == kTqTypeK4T) return 4;
    return 0;
}

bool tq_isa_ok(TqIsa isa) {
#if defined(STRATA_TQ_X86)
    switch (isa) {
        case TqIsa::avx512: return cpu_avx512_ok();
        case TqIsa::avx2: return cpu_avx2_ok();
        default: return true;
    }
#else
    return isa == TqIsa::scalar;   // arm64 (the Metal build): the AVX units are not compiled, the scalar kernel runs
#endif
}

TqIsa tq_isa() {
    const int cap = env_isa_cap();
    if (cap >= 2 && tq_isa_ok(TqIsa::avx512)) return TqIsa::avx512;
    if (cap >= 1 && tq_isa_ok(TqIsa::avx2)) return TqIsa::avx2;
    return TqIsa::scalar;
}

bool tq_kernels_enabled() {
    if (const char* e = std::getenv("STRATA_NO_TQ_KERNELS"); e != nullptr && e[0] != '\0') {
        char* end = nullptr;
        if (std::strtol(e, &end, 10) != 0 && end != e) return false;
    }
    // Every CPU runs them: the scalar kernel (baseline x86-64) where there is no AVX2.  A ggml built from upstream
    // has no vec_dot for the trellis types to fall back to, so a CPU without AVX2 must not be sent there.
    return true;
}

const char* tq_isa_name(TqIsa isa) {
    return isa == TqIsa::avx512 ? "avx512" : isa == TqIsa::avx2 ? "avx2" : "scalar";
}

namespace tq_detail {

namespace {

inline float unpack_f16_scale(uint16_t h) {
#if defined(STRATA_TQ_F16C)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return tq_half_to_float(h);
#endif
}

inline void unpack_q8_block32(const uint8_t* qs, int16_t* dst) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
    _mm512_storeu_si512(dst, _mm512_cvtepi8_epi16(q8));
#elif defined(__AVX2__)
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_cvtepi8_epi16(lo));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), _mm256_cvtepi8_epi16(hi));
#else
    const int8_t* q = reinterpret_cast<const int8_t*>(qs);
    for (int j = 0; j < 32; ++j) dst[j] = q[j];
#endif
}

#if defined(STRATA_TQ_X86) && (defined(__GNUC__) || defined(__clang__))
// Zen 5 AVX-512BW + F16C runtime-dispatched unpack_act: 8 Q8_0 blocks per iteration (single vcvtph2ps + 8x 512-bit widen).
__attribute__((target("avx512f,avx512bw,avx512vl,f16c")))
void unpack_act_zen5_avx512(const uint8_t* p, int nb, TqAct& a) {
    int b = 0;
    for (; b + 8 <= nb; b += 8, p += 272) {
        if (b + 16 <= nb) {
            _mm_prefetch(reinterpret_cast<const char*>(p + 272), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p + 336), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p + 400), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p + 464), _MM_HINT_T0);
        }
        const __m128i h8 = _mm_setr_epi16(
            static_cast<short>(tq_ld16(p)),
            static_cast<short>(tq_ld16(p + 34)),
            static_cast<short>(tq_ld16(p + 68)),
            static_cast<short>(tq_ld16(p + 102)),
            static_cast<short>(tq_ld16(p + 136)),
            static_cast<short>(tq_ld16(p + 170)),
            static_cast<short>(tq_ld16(p + 204)),
            static_cast<short>(tq_ld16(p + 238)));
        _mm256_storeu_ps(a.d + b, _mm256_cvtph_ps(h8));
        int16_t* dst = a.q + 32 * b;
        _mm512_storeu_si512(dst,       _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2))));
        _mm512_storeu_si512(dst + 32,  _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 36))));
        _mm512_storeu_si512(dst + 64,  _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 70))));
        _mm512_storeu_si512(dst + 96,  _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 104))));
        _mm512_storeu_si512(dst + 128, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 138))));
        _mm512_storeu_si512(dst + 160, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 172))));
        _mm512_storeu_si512(dst + 192, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 206))));
        _mm512_storeu_si512(dst + 224, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 240))));
    }
    for (; b < nb; ++b, p += 34) {
        a.d[b] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(tq_ld16(p)))));
        _mm512_storeu_si512(a.q + 32 * b, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2))));
    }
}

__attribute__((target("avx2,f16c")))
void unpack_act_avx2(const uint8_t* p, int nb, TqAct& a) {
    int b = 0;
    for (; b + 4 <= nb; b += 4, p += 136) {
        if (b + 8 <= nb) {
            _mm_prefetch(reinterpret_cast<const char*>(p + 136), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p + 200), _MM_HINT_T0);
        }
        const __m128i h4 = _mm_setr_epi16(
            static_cast<short>(tq_ld16(p)),
            static_cast<short>(tq_ld16(p + 34)),
            static_cast<short>(tq_ld16(p + 68)),
            static_cast<short>(tq_ld16(p + 102)),
            0, 0, 0, 0);
        _mm_storeu_ps(a.d + b, _mm_cvtph_ps(h4));
        for (int k = 0; k < 4; ++k) {
            const uint8_t* qs = p + 34 * k + 2;
            int16_t* dst = a.q + 32 * (b + k);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),      _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16))));
        }
    }
    for (; b < nb; ++b, p += 34) {
        a.d[b] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(tq_ld16(p)))));
        const uint8_t* qs = p + 2;
        int16_t* dst = a.q + 32 * b;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),      _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16))));
    }
}
#endif

}  // namespace

void unpack_act(const void* q8_0, int n, TqAct& a) {
    const int nb = n / 32;
    if (q8_0 == nullptr || nb <= 0 || nb > kTqMaxN / 32) return;
    const uint8_t* p = static_cast<const uint8_t*>(q8_0);
#if defined(STRATA_TQ_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_avx512_ok()) {
        unpack_act_zen5_avx512(p, nb, a);
        return;
    }
    if (cpu_avx2_ok()) {
        unpack_act_avx2(p, nb, a);
        return;
    }
#endif
    int b = 0;
#if defined(STRATA_TQ_F16C)
    // Process 4 Q8_0 blocks per iteration: single F16C vcvtph2ps for 4 fp16 scales + 4x SIMD int8->int16 widening.
    for (; b + 4 <= nb; b += 4, p += 136) {
        const __m128i h4 = _mm_setr_epi16(
            static_cast<short>(tq_ld16(p)),
            static_cast<short>(tq_ld16(p + 34)),
            static_cast<short>(tq_ld16(p + 68)),
            static_cast<short>(tq_ld16(p + 102)),
            0, 0, 0, 0);
        _mm_storeu_ps(a.d + b, _mm_cvtph_ps(h4));
        unpack_q8_block32(p + 2, a.q + 32 * b);
        unpack_q8_block32(p + 36, a.q + 32 * (b + 1));
        unpack_q8_block32(p + 70, a.q + 32 * (b + 2));
        unpack_q8_block32(p + 104, a.q + 32 * (b + 3));
    }
#endif
    for (; b < nb; ++b, p += 34) {   // block_q8_0: fp16 d, 32 x int8
        a.d[b] = unpack_f16_scale(tq_ld16(p));
        unpack_q8_block32(p + 2, a.q + 32 * b);
    }
}

void tq_rows_scalar(int kb, const int16_t* tab, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                    float* const* out, int r0, int r1) {
    if (kb == 8) rows_scalar_t<8>(tab, w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) rows_scalar_t<6>(tab, w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 5) rows_scalar_t<5>(tab, w, row_bytes, n, a, nt, out, r0, r1);   // experimental TQK5X / TQK5T
    else if (kb == 4) rows_scalar_t<4>(tab, w, row_bytes, n, a, nt, out, r0, r1);   // experimental TQK4X / TQK4T
    else rows_scalar_t<7>(tab, w, row_bytes, n, a, nt, out, r0, r1);
}

void tq_rows_scalar_tqp(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                        float* const* out, int r0, int r1) {
    if (kb == 5) rows_scalar_tqp_t<5>(w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) rows_scalar_tqp_t<6>(w, row_bytes, n, a, nt, out, r0, r1);
    else rows_scalar_tqp_t<7>(w, row_bytes, n, a, nt, out, r0, r1);
}

}  // namespace tq_detail

namespace {

// the activations of one call, unpacked once for all its rows (64-byte aligned for Zen 5 L1D cache lines)
struct alignas(64) ActSet {
    tq_detail::TqAct act[kTqMaxTokens];
    const tq_detail::TqAct* ptr[kTqMaxTokens];
};

ActSet& unpack_all(const void* const* act, int n, int nt) {
    thread_local std::unique_ptr<ActSet> set;
    if (!set) set.reset(new ActSet);
    for (int t = 0; t < nt; ++t) {
        tq_detail::unpack_act(act[t], n, set->act[t]);
        set->ptr[t] = &set->act[t];
    }
    return *set;
}

void rows_on(TqIsa isa, int kb, const int16_t* tab, const uint8_t* w, size_t row_bytes, int n,
             const tq_detail::TqAct* const* a, int nt, float* const* out, int r0, int r1) {
    switch (isa) {
#if defined(STRATA_TQ_X86)
        case TqIsa::avx512: tq_detail::tq_rows_avx512(kb, tab, w, row_bytes, n, a, nt, out, r0, r1); break;
        case TqIsa::avx2: tq_detail::tq_rows_avx2(kb, tab, w, row_bytes, n, a, nt, out, r0, r1); break;
#endif
        default: tq_detail::tq_rows_scalar(kb, tab, w, row_bytes, n, a, nt, out, r0, r1); break;
    }
}

// The pair layout (types 147-149): AVX2 and AVX-512 both take the AVX2 pair kernel; scalar, and any build without the
// x86 units (arm64: the Metal build), the scalar one.
void rows_pair_on(TqIsa isa, int kb, const uint8_t* w, size_t row_bytes, int n, const tq_detail::TqAct* const* a, int nt,
                  float* const* out, int r0, int r1) {
#if defined(STRATA_TQ_X86)
    if (isa != TqIsa::scalar) {
        tq_detail::tq_rows_avx2_tqp(kb, w, row_bytes, n, a, nt, out, r0, r1);
        return;
    }
#else
    (void) isa;
#endif
    tq_detail::tq_rows_scalar_tqp(kb, w, row_bytes, n, a, nt, out, r0, r1);
}

}  // namespace

void tq_rows(TqIsa isa, int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
             float* const* out, int r0, int r1) {
    if (!tq_isa_ok(isa)) std::abort();   // a caller bug: asked for an ISA this CPU does not have
    if (!w || !act || !out || nt <= 0 || r0 < 0 || r0 >= r1 || n <= 0 || n > kTqMaxN) return;
    if (!tq_supported(ggml_type)) return;
    const int16_t* tab = tq_state_table_for(ggml_type);
    const int kb = tq_kbits(ggml_type);
    const bool pair = ggml_type >= 147 && ggml_type <= 149;   // Gyro-L pair trellis: the AVX2 pair kernel (scalar is the reference)
    for (int t0 = 0; t0 < nt; t0 += kTqMaxTokens) {
        const int k = std::min(kTqMaxTokens, nt - t0);
        const ActSet& s = unpack_all(act + t0, n, k);
        if (pair) {
            rows_pair_on(isa, kb, w, row_bytes, n, s.ptr, k, out + t0, r0, r1);
        } else {
            rows_on(isa, kb, tab, w, row_bytes, n, s.ptr, k, out + t0, r0, r1);
        }
    }
}

void tq_gu_rows(TqIsa isa, int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (!tq_isa_ok(isa)) std::abort();
    if (!blob || !act || !ff || nt <= 0 || r0 < 0 || r0 >= r1 || n <= 0 || n > kTqMaxN) return;
    if (!tq_supported(ggml_type)) return;
    const int16_t* tab = tq_state_table_for(ggml_type);
    static thread_local AlignedScratch<float> gbuf, ubuf;
    const size_t nr = static_cast<size_t>(r1);   // row r of token t at [t * r1 + r]
    const int kb = tq_kbits(ggml_type);
    const bool pair = ggml_type >= 147 && ggml_type <= 149;   // Gyro-L pair trellis: its own kernels
    for (int t0 = 0; t0 < nt; t0 += kTqMaxTokens) {
        const int k = std::min(kTqMaxTokens, nt - t0);
        const ActSet& s = unpack_all(act + t0, n, k);
        float* gdata = gbuf.ensure(nr * static_cast<size_t>(k));
        float* udata = ubuf.ensure(nr * static_cast<size_t>(k));
        float* gp[kTqMaxTokens];
        float* up[kTqMaxTokens];
        for (int t = 0; t < k; ++t) {
            gp[t] = gdata + static_cast<size_t>(t) * nr;
            up[t] = udata + static_cast<size_t>(t) * nr;
        }
        auto rows = [&](const uint8_t* w, float* const* o) {
            if (pair) rows_pair_on(isa, kb, w, gu_row, n, s.ptr, k, o, r0, r1);
            else rows_on(isa, kb, tab, w, gu_row, n, s.ptr, k, o, r0, r1);
        };
        rows(blob, gp);
        rows(blob + up_off, up);
        for (int t = 0; t < k; ++t) {
            const float* gt = gp[t];
            const float* ut = up[t];
            float* ft = ff[t0 + t];
            for (int r = r0; r < r1; ++r) {
#if defined(STRATA_TQ_X86)
                if ((r & 15) == 0 && r + 16 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(gt + r + 16), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(ut + r + 16), _MM_HINT_T0);
                }
#endif
                const float g = gt[r], u = ut[r];
                ft[r] = (g / (1.f + std::exp(-g))) * u;   // native_gu_rows' SwiGLU expression
            }
        }
    }
}

}  // namespace strata::kernels::cpu

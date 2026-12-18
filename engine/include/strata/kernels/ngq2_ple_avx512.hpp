#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE__)
#include <xmmintrin.h>
#endif

// GCC 12's <avx512fintrin.h> internally uses `_mm512_undefined_*()` in unmasked
// AVX-512 intrinsics, triggering spurious -Wmaybe-uninitialized under -O2 -Wall -Werror.
#if defined(__AVX512F__) && defined(__GNUC__) && !defined(__clang__)
#define NGQ2_PLE_AVX512_DIAG_PUSH \
  _Pragma("GCC diagnostic push")  \
  _Pragma("GCC diagnostic ignored \"-Wmaybe-uninitialized\"")
#define NGQ2_PLE_AVX512_DIAG_POP _Pragma("GCC diagnostic pop")
#else
#define NGQ2_PLE_AVX512_DIAG_PUSH
#define NGQ2_PLE_AVX512_DIAG_POP
#endif

namespace strata {
namespace kernels {
namespace ngq2_ple {

// Opt-in runtime toggle (default OFF)
inline bool ngq2_ple_avx512_enabled() {
    const char* env = std::getenv("STRATA_NGQ2_PLE_AVX512");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

// Verified NGQ2 / Conditional Program 2-bit QTIP Bitshift Trellis constants (arXiv:2610.21810)
constexpr int kTrellisStateBits = 16;   // L = 16 (65,536 states)
constexpr int kBitsPerValue     = 2;    // K = 2
constexpr int kValuesPerStep    = 2;    // V = 2 (kV = 4 bits = 1 nibble/step)
constexpr int kTlutBits         = 9;    // Q = 9 (512 x 2 fp32 = 4 KB, fits Zen 5 48 KB L1D)
constexpr int kTlutEntries      = 512;

// Exact Qwen4-35B-A3B PLE (d=2048) vs Qwen3.8-Flash-Next PLE (d=160) storage math
constexpr int    kQwen4PleDim       = 2048;
constexpr int    kQwen4RowBytes     = kQwen4PleDim / 4;  // 512 B = 8 x 64 B cache lines
constexpr double kQwen4Ngq2Bpp      = 2.0 + (16.0 / kQwen4PleDim);  // 2.0078125 bpp -> 5.14 GB total
constexpr int    kFlashNextPleDim   = 160;
constexpr int    kFlashNextRowBytes = kFlashNextPleDim / 4;  // 40 B/row

// Non-temporal streaming prefetch lead distance: 2 Zen 5 cache lines (128 B)
// Prevents cold DDR5-5600 PLE rows from thrashing the 32 MiB L3 cache.
constexpr std::size_t kNtaPrefetchAheadBytes = 128u;

inline void prefetch_nta_safe(const uint8_t* base,
                              std::size_t current_offset,
                              std::size_t total_bytes) noexcept {
    if (!base) return;
    if (current_offset >= total_bytes) return;
    const std::size_t remaining = total_bytes - current_offset;
    if (remaining <= kNtaPrefetchAheadBytes) return;
    const uint8_t* target = base + current_offset + kNtaPrefetchAheadBytes;
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE__)
    _mm_prefetch(reinterpret_cast<const char*>(target), _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(target, 0, 0);
#else
    (void)target;
#endif
}

// Convert IEEE-754 bf16 (uint16_t) to fp32
inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Exact QTIP quantlut_sym hash: h = s * (s + 1), idx = (h >> 6) & 0x1FF, sign0 = bit 15
inline void decode_state_scalar(
    uint16_t state,
    const float (*tlut)[2],
    float gain,
    float& out0,
    float& out1) {
    const uint32_t s = static_cast<uint32_t>(state);
    const uint32_t h = (s + 1u) * s;
    const uint32_t idx = (h >> 6) & 0x1FFu;
    const float sflp = ((h >> 15) & 1u) ? -1.0f : 1.0f;
    out0 = tlut[idx][0] * sflp * gain;
    out1 = tlut[idx][1] * gain;
}

// Extract 16-bit tail-biting sliding-window trellis state for step `t` (0 <= t < n_bytes * 2)
// High nibble first: byte b stores symbol 2b in [7:4] and 2b+1 in [3:0].
inline uint16_t extract_tail_biting_state(const uint8_t* sym, int n_bytes, int step) {
    if (!sym || n_bytes <= 0) return 0u;
    const int b = step >> 1;
    const int b0 = b % n_bytes;
    const int b1 = (b + 1) % n_bytes;
    if ((step & 1) == 0) {
        return static_cast<uint16_t>((static_cast<uint16_t>(sym[b0]) << 8) |
                                      static_cast<uint16_t>(sym[b1]));
    }
    const int b2 = (b + 2) % n_bytes;
    const uint32_t w = (static_cast<uint32_t>(sym[b0]) << 16)
                     | (static_cast<uint32_t>(sym[b1]) << 8)
                     | static_cast<uint32_t>(sym[b2]);
    return static_cast<uint16_t>((w >> 4) & 0xFFFFu);
}

// Portable 64-nibble (32-byte) 4-bit LUT unpack reference (low nibble first per byte).
inline void unpack_64_nibbles_lut_scalar(
    const uint8_t* __restrict packed32,
    const int8_t* __restrict lut16,
    int8_t* __restrict out64) noexcept {
    for (std::size_t i = 0; i < 32u; ++i) {
        const uint8_t byte = packed32[i];
        out64[2u * i]      = lut16[byte & 0x0Fu];
        out64[2u * i + 1u] = lut16[byte >> 4u];
    }
}

// Portable bit-exact reference decoder for any even dimension d (160, 2048, etc.)
inline void decode_ngq2_row_scalar(
    const uint8_t* __restrict sym,
    int dim,
    uint16_t gain_bf16,
    const float (*tlut)[2],
    float* __restrict out_fp32) {
    if (!sym || !tlut || !out_fp32 || dim < 4) return;
    const int n_bytes = dim / 4;
    const int n_steps = dim / 2;
    const float gain = bf16_to_fp32(gain_bf16);
    for (int t = 0; t < n_steps; ++t) {
        const uint16_t s = extract_tail_biting_state(sym, n_bytes, t);
        decode_state_scalar(s, tlut, gain, out_fp32[2 * t], out_fp32[2 * t + 1]);
    }
}

// Portable deterministic scalar dot product between a decoded NGQ2 PLE row and activations.
inline float dot_ngq2_row_scalar(
    const uint8_t* __restrict sym,
    int dim,
    uint16_t gain_bf16,
    const float (*tlut)[2],
    const float* __restrict act) noexcept {
    if (!sym || !tlut || !act || dim <= 0 || (dim % 4) != 0) return 0.0f;
    const int n_bytes = dim / 4;
    const int n_steps = dim / 2;
    const float gain = bf16_to_fp32(gain_bf16);
    if (!std::isfinite(gain) || gain == 0.0f) return 0.0f;
    double total = 0.0;
    for (int t = 0; t < n_steps; ++t) {
        const uint16_t s = extract_tail_biting_state(sym, n_bytes, t);
        float w0 = 0.0f;
        float w1 = 0.0f;
        decode_state_scalar(s, tlut, gain, w0, w1);
        const float a0 = std::isfinite(act[2 * t]) ? act[2 * t] : 0.0f;
        const float a1 = std::isfinite(act[2 * t + 1]) ? act[2 * t + 1] : 0.0f;
        total += static_cast<double>(w0) * static_cast<double>(a0);
        total += static_cast<double>(w1) * static_cast<double>(a1);
    }
    const float out = static_cast<float>(total);
    return std::isfinite(out) ? out : 0.0f;
}

#if defined(__AVX512F__) && defined(__AVX512VBMI__)
NGQ2_PLE_AVX512_DIAG_PUSH

// Zen 5 AVX-512 VBMI 4-bit nibble LUT unpack:
// Unpacks 64 x 4-bit nibbles from 32 packed bytes using 2 `_mm512_permutexvar_epi8` instructions.
inline __m512i unpack_64_nibbles_lut_vbmi(const uint8_t* __restrict packed32,
                                          __m512i lut64) noexcept {
    const __m256i r256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed32));
    const __m512i raw_zmm = _mm512_castsi256_si512(r256);

    alignas(64) static constexpr uint8_t kDup32To64Idx[64] = {
         0,  0,  1,  1,  2,  2,  3,  3,  4,  4,  5,  5,  6,  6,  7,  7,
         8,  8,  9,  9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15,
        16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23,
        24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31
    };
    const __m512i dup = _mm512_maskz_permutexvar_epi8(0xFFFFFFFFFFFFFFFFULL, _mm512_load_si512(kDup32To64Idx), raw_zmm);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i lo = _mm512_and_si512(dup, mask0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(dup, 4), mask0f);
    const __m512i nib64 = _mm512_mask_mov_epi8(lo, 0xAAAAAAAAAAAAAAAAULL, hi);
    return _mm512_maskz_permutexvar_epi8(0xFFFFFFFFFFFFFFFFULL, nib64, lut64);
}

// Decodes 16 trellis steps (32 fp32 weights) into two 512-bit ZMM registers.
inline void decode_16_steps_to_zmm_avx512(
    const uint8_t* __restrict window10,
    const float (* __restrict tlut)[2],
    __m512 vgain,
    __m512& out_v0,
    __m512& out_v1) noexcept {
    alignas(64) uint8_t raw_buf[64] = {};
    std::memcpy(raw_buf, window10, 10);
    __m512i raw = _mm512_load_si512(raw_buf);

    // Per 32-bit lane: even step k -> {k+1, k, 0, 0} >> 0; odd step k -> {k+2, k+1, k, 0} >> 4
    alignas(64) static constexpr uint8_t kPermIdx[64] = {
        1, 0, 0, 0,  2, 1, 0, 0,
        2, 1, 0, 0,  3, 2, 1, 0,
        3, 2, 0, 0,  4, 3, 2, 0,
        4, 3, 0, 0,  5, 4, 3, 0,
        5, 4, 0, 0,  6, 5, 4, 0,
        6, 5, 0, 0,  7, 6, 5, 0,
        7, 6, 0, 0,  8, 7, 6, 0,
        8, 7, 0, 0,  9, 8, 7, 0
    };
    const __m512i perm_idx = _mm512_load_si512(kPermIdx);
    const __mmask64 lane_mask = 0x7373737373737373ULL;
    const __m512i vshift = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);
    __m512i w = _mm512_maskz_permutexvar_epi8(lane_mask, perm_idx, raw);
    __m512i s = _mm512_and_epi32(_mm512_srlv_epi32(w, vshift), _mm512_set1_epi32(0xFFFF));

    // HYB hash: h = s * (s + 1)
    __m512i h = _mm512_add_epi32(_mm512_mullo_epi32(s, s), s);
    __m512i vidx = _mm512_and_epi32(_mm512_srli_epi32(h, 6), _mm512_set1_epi32(511));
    __m512i vsgn = _mm512_and_epi32(_mm512_slli_epi32(h, 16), _mm512_set1_epi32(static_cast<int>(0x80000000u)));

    alignas(64) uint32_t idx[16];
    alignas(64) uint64_t tmp[16];
    _mm512_store_si512(idx, vidx);
    static_assert(sizeof(tlut[0]) == sizeof(uint64_t), "tlut entry must be 8 bytes");
    for (int i = 0; i < 16; ++i) {
        std::memcpy(&tmp[i], tlut[idx[i]], sizeof(uint64_t));
    }

    const __m512i zero = _mm512_setzero_si512();
    const __m512i lo_perm = _mm512_setr_epi32(0, 16, 1, 16, 2, 16, 3, 16, 4, 16, 5, 16, 6, 16, 7, 16);
    const __m512i hi_perm = _mm512_setr_epi32(8, 16, 9, 16, 10, 16, 11, 16, 12, 16, 13, 16, 14, 16, 15, 16);
    __m512i sgn0 = _mm512_permutex2var_epi32(vsgn, lo_perm, zero);
    __m512i sgn1 = _mm512_permutex2var_epi32(vsgn, hi_perm, zero);

    __m512i p0 = _mm512_xor_si512(_mm512_load_si512(&tmp[0]), sgn0);
    __m512i p1 = _mm512_xor_si512(_mm512_load_si512(&tmp[8]), sgn1);
    out_v0 = _mm512_mul_ps(_mm512_castsi512_ps(p0), vgain);
    out_v1 = _mm512_mul_ps(_mm512_castsi512_ps(p1), vgain);
}

// Zen 5 (Ryzen 7 9700X) AVX-512 VBMI fast-path:
// Uses _mm512_maskz_permutexvar_epi8 + unrolled scalar 64-bit L1D loads (avoids 64-uop VPGATHERDD).
inline void decode_16_steps_avx512(
    const uint8_t* __restrict window10,
    const float (* __restrict tlut)[2],
    __m512 vgain,
    float* __restrict out_fp32) {
    __m512 v0 = _mm512_setzero_ps();
    __m512 v1 = _mm512_setzero_ps();
    decode_16_steps_to_zmm_avx512(window10, tlut, vgain, v0, v1);
    _mm512_storeu_ps(out_fp32 + 0,  v0);
    _mm512_storeu_ps(out_fp32 + 16, v1);
}

// Fused Zen 5 AVX-512 VBMI NGQ2 PLE decode + 4-accumulator FMA dot product + NTA prefetch.
// Unrolls 2 chunks (64 floats = 4 x 16-wide ZMM) across 4 independent _mm512_fmadd_ps accumulators
// to hide Zen 5's 4-cycle FMA latency while streaming cold DDR5-5600 rows via _MM_HINT_NTA.
inline float dot_ngq2_row_avx512_vbmi(
    const uint8_t* __restrict sym,
    int dim,
    uint16_t gain_bf16,
    const float (*tlut)[2],
    const float* __restrict act) noexcept {
    if (!sym || !tlut || !act || dim <= 0 || (dim % 32) != 0) {
        return dot_ngq2_row_scalar(sym, dim, gain_bf16, tlut, act);
    }
    const float gain = bf16_to_fp32(gain_bf16);
    if (!std::isfinite(gain) || gain == 0.0f) return 0.0f;

    const int n_bytes = dim / 4;
    const int n_chunks = dim / 32;  // 8 bytes -> 16 steps -> 32 floats
    const std::size_t total_bytes = static_cast<std::size_t>(n_bytes);
    const __m512 vgain = _mm512_set1_ps(gain);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 inf_vec = _mm512_set1_ps(std::numeric_limits<float>::infinity());

    auto load_fin = [&](const float* ptr) noexcept -> __m512 {
        const __m512 v = _mm512_loadu_ps(ptr);
        const __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
        const __mmask16 m = _mm512_cmp_ps_mask(av, inf_vec, _CMP_LT_OQ);
        return _mm512_maskz_mov_ps(m, v);
    };

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    int c = 0;
    // Main 4-accumulator loop: 2 chunks (64 floats = 16 bytes) per iteration
    for (; c + 2 <= n_chunks - 1; c += 2) {
        prefetch_nta_safe(sym, static_cast<std::size_t>(c) * 8u, total_bytes);
        __m512 w0 = _mm512_setzero_ps();
        __m512 w1 = _mm512_setzero_ps();
        __m512 w2 = _mm512_setzero_ps();
        __m512 w3 = _mm512_setzero_ps();
        decode_16_steps_to_zmm_avx512(sym + c * 8,       tlut, vgain, w0, w1);
        decode_16_steps_to_zmm_avx512(sym + (c + 1) * 8, tlut, vgain, w2, w3);

        const float* a = act + c * 32;
        acc0 = _mm512_fmadd_ps(w0, load_fin(a + 0),  acc0);
        acc1 = _mm512_fmadd_ps(w1, load_fin(a + 16), acc1);
        acc2 = _mm512_fmadd_ps(w2, load_fin(a + 32), acc2);
        acc3 = _mm512_fmadd_ps(w3, load_fin(a + 48), acc3);
    }

    for (; c < n_chunks - 1; ++c) {
        prefetch_nta_safe(sym, static_cast<std::size_t>(c) * 8u, total_bytes);
        __m512 w0 = _mm512_setzero_ps();
        __m512 w1 = _mm512_setzero_ps();
        decode_16_steps_to_zmm_avx512(sym + c * 8, tlut, vgain, w0, w1);
        const float* a = act + c * 32;
        acc0 = _mm512_fmadd_ps(w0, load_fin(a + 0),  acc0);
        acc1 = _mm512_fmadd_ps(w1, load_fin(a + 16), acc1);
    }

    // Tail-biting final chunk
    uint8_t wrap10[10];
    std::memcpy(wrap10, sym + (n_bytes - 8), 8);
    wrap10[8] = sym[0];
    wrap10[9] = sym[1];
    __m512 wt0 = _mm512_setzero_ps();
    __m512 wt1 = _mm512_setzero_ps();
    decode_16_steps_to_zmm_avx512(wrap10, tlut, vgain, wt0, wt1);
    const float* a_tail = act + (n_chunks - 1) * 32;
    acc2 = _mm512_fmadd_ps(wt0, load_fin(a_tail + 0),  acc2);
    acc3 = _mm512_fmadd_ps(wt1, load_fin(a_tail + 16), acc3);

    // Deterministic binary-tree reduction across the 4 independent FMA accumulators
    const __m512 sum01 = _mm512_add_ps(acc0, acc1);
    const __m512 sum23 = _mm512_add_ps(acc2, acc3);
    const float out = _mm512_reduce_add_ps(_mm512_add_ps(sum01, sum23));
    return std::isfinite(out) ? out : 0.0f;
}

NGQ2_PLE_AVX512_DIAG_POP
#elif defined(__AVX512F__)
NGQ2_PLE_AVX512_DIAG_PUSH

// AVX-512F (non-VBMI) 4-accumulator FMA + NTA prefetch fallback for dot_ngq2_row.
inline float dot_ngq2_row_avx512f(
    const uint8_t* __restrict sym,
    int dim,
    uint16_t gain_bf16,
    const float (*tlut)[2],
    const float* __restrict act) noexcept {
    if (!sym || !tlut || !act || dim <= 0 || (dim % 64) != 0) {
        return dot_ngq2_row_scalar(sym, dim, gain_bf16, tlut, act);
    }
    const float gain = bf16_to_fp32(gain_bf16);
    if (!std::isfinite(gain) || gain == 0.0f) return 0.0f;

    const int n_bytes = dim / 4;
    const std::size_t total_bytes = static_cast<std::size_t>(n_bytes);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 inf_vec = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    auto load_fin = [&](const float* ptr) noexcept -> __m512 {
        const __m512 v = _mm512_loadu_ps(ptr);
        const __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
        const __mmask16 m = _mm512_cmp_ps_mask(av, inf_vec, _CMP_LT_OQ);
        return _mm512_maskz_mov_ps(m, v);
    };

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    alignas(64) float tile[64];
    const int n_steps = dim / 2;
    for (int t = 0; t < n_steps; t += 32) {
        prefetch_nta_safe(sym, static_cast<std::size_t>(t >> 1), total_bytes);
        for (int j = 0; j < 32; ++j) {
            const uint16_t s = extract_tail_biting_state(sym, n_bytes, t + j);
            decode_state_scalar(s, tlut, gain, tile[2 * j], tile[2 * j + 1]);
        }
        const float* a = act + 2 * t;
        acc0 = _mm512_fmadd_ps(_mm512_load_ps(tile + 0),  load_fin(a + 0),  acc0);
        acc1 = _mm512_fmadd_ps(_mm512_load_ps(tile + 16), load_fin(a + 16), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_load_ps(tile + 32), load_fin(a + 32), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_load_ps(tile + 48), load_fin(a + 48), acc3);
    }
    const __m512 sum01 = _mm512_add_ps(acc0, acc1);
    const __m512 sum23 = _mm512_add_ps(acc2, acc3);
    const float out = _mm512_reduce_add_ps(_mm512_add_ps(sum01, sum23));
    return std::isfinite(out) ? out : 0.0f;
}

NGQ2_PLE_AVX512_DIAG_POP
#endif

// Dispatch entry point: unpacks 64 x 4-bit nibbles via VBMI LUT on Zen 5, else scalar.
inline void unpack_64_nibbles_lut(
    const uint8_t* __restrict packed32,
    const int8_t* __restrict lut16,
    int8_t* __restrict out64) noexcept {
#if defined(__AVX512F__) && defined(__AVX512VBMI__)
    NGQ2_PLE_AVX512_DIAG_PUSH
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut16));
    const __m512i v = unpack_64_nibbles_lut_vbmi(packed32, _mm512_castsi128_si512(lut128));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(out64), v);
    NGQ2_PLE_AVX512_DIAG_POP
#else
    unpack_64_nibbles_lut_scalar(packed32, lut16, out64);
#endif
}

// Dispatch entry point: uses Zen 5 AVX-512 VBMI + NTA prefetch when compiled with -mavx512vbmi, else scalar
inline void decode_ngq2_row(
    const uint8_t* __restrict sym,
    int dim,
    uint16_t gain_bf16,
    const float (*tlut)[2],
    float* __restrict out_fp32) {
    if (!sym || !tlut || !out_fp32 || dim <= 0) return;
#if defined(__AVX512F__) && defined(__AVX512VBMI__)
    if ((dim % 32) == 0) {
        const int n_bytes = dim / 4;
        const int n_chunks = dim / 32;  // 8 bytes -> 16 steps -> 32 floats
        const std::size_t total_bytes = static_cast<std::size_t>(n_bytes);
        const __m512 vgain = _mm512_set1_ps(bf16_to_fp32(gain_bf16));
        for (int c = 0; c < n_chunks - 1; ++c) {
            prefetch_nta_safe(sym, static_cast<std::size_t>(c) * 8u, total_bytes);
            decode_16_steps_avx512(sym + c * 8, tlut, vgain, out_fp32 + c * 32);
        }
        uint8_t wrap10[10];
        std::memcpy(wrap10, sym + (n_bytes - 8), 8);
        wrap10[8] = sym[0];
        wrap10[9] = sym[1];
        decode_16_steps_avx512(wrap10, tlut, vgain, out_fp32 + (n_chunks - 1) * 32);
        return;
    }
#endif
    decode_ngq2_row_scalar(sym, dim, gain_bf16, tlut, out_fp32);
}

// Dispatch entry point: fused NGQ2 PLE decode + dot product (Zen 5 VBMI + 4-acc FMA + NTA -> AVX-512F -> Scalar).
inline float dot_ngq2_row(
    const uint8_t* __restrict sym,
    int dim,
    uint16_t gain_bf16,
    const float (*tlut)[2],
    const float* __restrict act) noexcept {
#if defined(__AVX512F__) && defined(__AVX512VBMI__)
    return dot_ngq2_row_avx512_vbmi(sym, dim, gain_bf16, tlut, act);
#elif defined(__AVX512F__)
    return dot_ngq2_row_avx512f(sym, dim, gain_bf16, tlut, act);
#else
    return dot_ngq2_row_scalar(sym, dim, gain_bf16, tlut, act);
#endif
}

}  // namespace ngq2_ple
}  // namespace kernels
}  // namespace strata

#undef NGQ2_PLE_AVX512_DIAG_PUSH
#undef NGQ2_PLE_AVX512_DIAG_POP

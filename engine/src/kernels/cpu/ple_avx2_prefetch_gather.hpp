// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// dest: engine/src/kernels/cpu/ple_avx2_prefetch_gather.hpp
//
// Track 9: Host x86_64 AVX2+FMA software-prefetched PLE gather/dequant and
// cold-expert IQ4_NL x Q8_0 dot-product microkernels for the 16 GiB RX 7800 XT
// host tier, with bit-exact scalar fallbacks.
//
// Constraints:
//   - No edits to engine/include/strata/
//   - Pure x86_64 AVX2+FMA + scalar fallback (zero RDNA/HIP intrinsics)
//   - Zero global mutable scratch pointers (fully re-entrant / thread-safe)

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__FMA__)
#define STRATA_T9_HAVE_AVX2_FMA 1
#include <immintrin.h>
#else
#define STRATA_T9_HAVE_AVX2_FMA 0
#endif

namespace strata::kernels::cpu::track9 {

/// Elements per Q4_0 / IQ4_NL / Q8_0 quantization block.
constexpr int kBlockElems = 32;

/// Lookahead software prefetch distance (rows for PLE gather, blocks for dot).
constexpr int kPrefetchDist = 4;

/// Non-linear 4-bit codebook for IQ4_NL (verbatim from ggml-common.h / dequant.hpp).
alignas(16) inline constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

/// 18-byte Q4_0 block layout (ggml compatible).
struct block_q4_0_t {
    uint16_t d;       // IEEE-754 binary16 scale
    uint8_t qs[16];   // low nibble = elem j, high nibble = elem j + 16, offset by -8
};
static_assert(sizeof(block_q4_0_t) == 18, "block_q4_0_t must be 18 bytes");

/// 18-byte IQ4_NL block layout (ggml compatible).
struct block_iq4_nl_t {
    uint16_t d;       // IEEE-754 binary16 scale
    uint8_t qs[16];   // low nibble = elem j, high nibble = elem j + 16, indexed via kvalues_iq4nl
};
static_assert(sizeof(block_iq4_nl_t) == 18, "block_iq4_nl_t must be 18 bytes");

/// 34-byte Q8_0 block layout (ggml compatible).
struct block_q8_0_t {
    uint16_t d;       // IEEE-754 binary16 scale
    int8_t qs[32];    // signed 8-bit quantized activations
};
static_assert(sizeof(block_q8_0_t) == 34, "block_q8_0_t must be 34 bytes");

/// Portable IEEE-754 binary16 -> binary32 conversion (no F16C requirement).
inline float fp16_to_fp32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal binary16 -> normalized binary32.
            uint32_t m = mant;
            uint32_t e = 113;  // 127 - 14
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

/// Scalar reference: gather sparse token rows from per_layer_token_embd (Q4_0 or IQ4_NL)
/// and accumulate scaled FP32 embeddings into `out[0..dim-1]`.
///
/// @tparam IsIQ4NL   false for Q4_0 (nibble - 8), true for IQ4_NL (kvalues_iq4nl LUT).
/// @param embd_table Pointer to contiguous quantized embedding rows.
/// @param row_bytes  Byte stride between consecutive token rows in `embd_table`.
/// @param token_ids  Array of `num_tokens` sparse row indices to gather.
/// @param num_tokens Number of token rows to gather and accumulate.
/// @param dim        Embedding dimension (must be a multiple of 32).
/// @param row_scales Optional per-token FP32 scale multipliers (nullptr => 1.0f).
/// @param out        FP32 accumulator buffer of length `dim` (caller initializes/zeros).
template <bool IsIQ4NL>
inline void ple_gather_dequant_scalar_impl(const uint8_t* embd_table,
                                           size_t row_bytes,
                                           const int32_t* token_ids,
                                           size_t num_tokens,
                                           size_t dim,
                                           const float* row_scales,
                                           float* out) noexcept {
    if (embd_table == nullptr || token_ids == nullptr || out == nullptr ||
        num_tokens == 0 || dim == 0) {
        return;
    }

    const size_t n_blocks = dim / kBlockElems;
    constexpr size_t kBlockBytes = 18;

    for (size_t t = 0; t < num_tokens; ++t) {
        const float rscale = (row_scales != nullptr) ? row_scales[t] : 1.0f;
        const uint8_t* row = embd_table + static_cast<size_t>(token_ids[t]) * row_bytes;

        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + b * kBlockBytes;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, sizeof(d_bits));
            const float scale = fp16_to_fp32_scalar(d_bits) * rscale;
            const uint8_t* qs = blk + 2;
            float* dst = out + b * kBlockElems;

            for (int j = 0; j < 16; ++j) {
                const uint8_t qbyte = qs[j];
                if constexpr (IsIQ4NL) {
                    dst[j]      += scale * static_cast<float>(kvalues_iq4nl[qbyte & 0x0Fu]);
                    dst[j + 16] += scale * static_cast<float>(kvalues_iq4nl[qbyte >> 4]);
                } else {
                    const int lo = static_cast<int>(qbyte & 0x0Fu) - 8;
                    const int hi = static_cast<int>(qbyte >> 4) - 8;
                    dst[j]      += scale * static_cast<float>(lo);
                    dst[j + 16] += scale * static_cast<float>(hi);
                }
            }
        }
    }
}

/// Scalar reference for Q4_0 PLE gather/dequant accumulation.
inline void ple_gather_dequant_q4_0_scalar(const uint8_t* embd_table,
                                           size_t row_bytes,
                                           const int32_t* token_ids,
                                           size_t num_tokens,
                                           size_t dim,
                                           const float* row_scales,
                                           float* out) noexcept {
    ple_gather_dequant_scalar_impl<false>(embd_table, row_bytes, token_ids,
                                          num_tokens, dim, row_scales, out);
}

/// Scalar reference for IQ4_NL PLE gather/dequant accumulation.
inline void ple_gather_dequant_iq4_nl_scalar(const uint8_t* embd_table,
                                             size_t row_bytes,
                                             const int32_t* token_ids,
                                             size_t num_tokens,
                                             size_t dim,
                                             const float* row_scales,
                                             float* out) noexcept {
    ple_gather_dequant_scalar_impl<true>(embd_table, row_bytes, token_ids,
                                         num_tokens, dim, row_scales, out);
}

/// Scalar reference: IQ4_NL x Q8_0 dot product over `n_blocks` (32 elements per block).
inline float cold_expert_dot_iq4nl_q8_0_scalar(const block_iq4_nl_t* x,
                                               const block_q8_0_t* y,
                                               size_t n_blocks) noexcept {
    if (x == nullptr || y == nullptr || n_blocks == 0) {
        return 0.0f;
    }

    float sum = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        int sumi_lo = 0;
        int sumi_hi = 0;
        const uint8_t* xq = x[b].qs;
        const int8_t* yq = y[b].qs;
        for (int j = 0; j < 16; ++j) {
            sumi_lo += static_cast<int>(kvalues_iq4nl[xq[j] & 0x0Fu]) * static_cast<int>(yq[j]);
            sumi_hi += static_cast<int>(kvalues_iq4nl[xq[j] >> 4]) * static_cast<int>(yq[j + 16]);
        }
        const float d = fp16_to_fp32_scalar(x[b].d) * fp16_to_fp32_scalar(y[b].d);
        sum += d * static_cast<float>(sumi_lo + sumi_hi);
    }
    return sum;
}

#if STRATA_T9_HAVE_AVX2_FMA

/// Horizontal sum of 8 packed FP32 lanes in a YMM register.
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/// Software-prefetched AVX2+FMA PLE gather/dequant accumulation (`PF_DIST = 4`).
/// Prefetches upcoming sparse embedding rows into L1 (`_MM_HINT_T0`) and
/// accumulates scaled FP32 dequantized blocks into `out[0..dim-1]`.
template <bool IsIQ4NL, int PF_DIST = kPrefetchDist>
inline void ple_gather_dequant_avx2_impl(const uint8_t* embd_table,
                                         size_t row_bytes,
                                         const int32_t* token_ids,
                                         size_t num_tokens,
                                         size_t dim,
                                         const float* row_scales,
                                         float* out) noexcept {
    if (embd_table == nullptr || token_ids == nullptr || out == nullptr ||
        num_tokens == 0 || dim == 0) {
        return;
    }

    const size_t n_blocks = dim / kBlockElems;
    constexpr size_t kBlockBytes = 18;

    const __m256i mask_0f_256 = _mm256_set1_epi8(0x0F);
    const __m256i bias_8_256  = _mm256_set1_epi8(8);
    const __m256i lut_256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));

    // Prime software prefetch pipeline for the first PF_DIST rows.
    const size_t prime_count = (num_tokens < static_cast<size_t>(PF_DIST))
                                   ? num_tokens
                                   : static_cast<size_t>(PF_DIST);
    for (size_t p = 0; p < prime_count; ++p) {
        const char* pf_row = reinterpret_cast<const char*>(
            embd_table + static_cast<size_t>(token_ids[p]) * row_bytes);
        _mm_prefetch(pf_row, _MM_HINT_T0);
        if (row_bytes > 64) {
            _mm_prefetch(pf_row + 64, _MM_HINT_T0);
        }
    }

    for (size_t t = 0; t < num_tokens; ++t) {
        // Issue lookahead L1 prefetch for row (t + PF_DIST).
        if (t + static_cast<size_t>(PF_DIST) < num_tokens) {
            const char* pf_row = reinterpret_cast<const char*>(
                embd_table + static_cast<size_t>(token_ids[t + static_cast<size_t>(PF_DIST)]) * row_bytes);
            _mm_prefetch(pf_row, _MM_HINT_T0);
            if (row_bytes > 64) {
                _mm_prefetch(pf_row + 64, _MM_HINT_T0);
            }
        }

        const float rscale = (row_scales != nullptr) ? row_scales[t] : 1.0f;
        const uint8_t* row = embd_table + static_cast<size_t>(token_ids[t]) * row_bytes;

        for (size_t b = 0; b < n_blocks; ++b) {
            // Prefetch ahead within wide embedding rows.
            if (b + static_cast<size_t>(PF_DIST) < n_blocks) {
                _mm_prefetch(reinterpret_cast<const char*>(row + (b + static_cast<size_t>(PF_DIST)) * kBlockBytes),
                             _MM_HINT_T0);
            }

            const uint8_t* blk = row + b * kBlockBytes;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, sizeof(d_bits));
            const __m256 vscale = _mm256_set1_ps(fp16_to_fp32_scalar(d_bits) * rscale);

            const __m128i qbytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m256i q_pair = _mm256_set_m128i(_mm_srli_epi16(qbytes, 4), qbytes);
            const __m256i nibs   = _mm256_and_si256(q_pair, mask_0f_256);

            __m256i w8;
            if constexpr (IsIQ4NL) {
                w8 = _mm256_shuffle_epi8(lut_256, nibs);
            } else {
                w8 = _mm256_sub_epi8(nibs, bias_8_256);
            }

            // Extract 4 x 8 signed int8 elements -> int32 -> fp32, then FMA into out.
            const __m128i lo16 = _mm256_castsi256_si128(w8);
            const __m128i hi16 = _mm256_extracti128_si256(w8, 1);

            float* dst = out + b * kBlockElems;
            const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16));
            const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8)));
            const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16));
            const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8)));

            _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(vscale, f0, _mm256_loadu_ps(dst +  0)));
            _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(vscale, f1, _mm256_loadu_ps(dst +  8)));
            _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(vscale, f2, _mm256_loadu_ps(dst + 16)));
            _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(vscale, f3, _mm256_loadu_ps(dst + 24)));
        }
    }
}

/// Software-prefetched AVX2+FMA Q4_0 PLE gather/dequant accumulation (`PF_DIST = 4`).
template <int PF_DIST = kPrefetchDist>
inline void ple_gather_dequant_q4_0_avx2(const uint8_t* embd_table,
                                         size_t row_bytes,
                                         const int32_t* token_ids,
                                         size_t num_tokens,
                                         size_t dim,
                                         const float* row_scales,
                                         float* out) noexcept {
    ple_gather_dequant_avx2_impl<false, PF_DIST>(embd_table, row_bytes, token_ids,
                                                 num_tokens, dim, row_scales, out);
}

/// Software-prefetched AVX2+FMA IQ4_NL PLE gather/dequant accumulation (`PF_DIST = 4`).
template <int PF_DIST = kPrefetchDist>
inline void ple_gather_dequant_iq4_nl_avx2(const uint8_t* embd_table,
                                           size_t row_bytes,
                                           const int32_t* token_ids,
                                           size_t num_tokens,
                                           size_t dim,
                                           const float* row_scales,
                                           float* out) noexcept {
    ple_gather_dequant_avx2_impl<true, PF_DIST>(embd_table, row_bytes, token_ids,
                                                num_tokens, dim, row_scales, out);
}

/// Fast AVX2+FMA IQ4_NL x Q8_0 dot product for host-offloaded cold MoE experts.
/// Uses `_mm256_shuffle_epi8` 16-entry LUT (`kvalues_iq4nl`),
/// `_mm256_maddubs_epi16`, `_mm256_madd_epi16`, `_mm256_fmadd_ps`, and L1
/// lookahead prefetching (`_MM_HINT_T0`).
template <int PF_DIST = kPrefetchDist>
inline float cold_expert_dot_iq4nl_q8_0_avx2(const block_iq4_nl_t* x,
                                             const block_q8_0_t* y,
                                             size_t n_blocks) noexcept {
    if (x == nullptr || y == nullptr || n_blocks == 0) {
        return 0.0f;
    }

    const __m256i lut_256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i ones_16 = _mm256_set1_epi16(1);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    size_t b = 0;
    for (; b + 1 < n_blocks; b += 2) {
        if (b + static_cast<size_t>(PF_DIST) < n_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(x + b + static_cast<size_t>(PF_DIST)), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + b + static_cast<size_t>(PF_DIST)), _MM_HINT_T0);
        }

        // Block b
        const __m128i qx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[b].qs));
        const __m256i n0  = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(qx0, 4), qx0), mask_0f);
        const __m256i w0  = _mm256_shuffle_epi8(lut_256, n0);
        const __m256i a0  = _mm256_sign_epi8(w0, w0);  // |w0| in [0, 127]
        const __m256i y0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs));
        const __m256i sy0 = _mm256_sign_epi8(y0, w0);  // sign-flipped y0
        const __m256i p0  = _mm256_madd_epi16(_mm256_maddubs_epi16(a0, sy0), ones_16);
        const float d0    = fp16_to_fp32_scalar(x[b].d) * fp16_to_fp32_scalar(y[b].d);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);

        // Block b + 1
        const __m128i qx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[b + 1].qs));
        const __m256i n1  = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(qx1, 4), qx1), mask_0f);
        const __m256i w1  = _mm256_shuffle_epi8(lut_256, n1);
        const __m256i a1  = _mm256_sign_epi8(w1, w1);
        const __m256i y1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b + 1].qs));
        const __m256i sy1 = _mm256_sign_epi8(y1, w1);
        const __m256i p1  = _mm256_madd_epi16(_mm256_maddubs_epi16(a1, sy1), ones_16);
        const float d1    = fp16_to_fp32_scalar(x[b + 1].d) * fp16_to_fp32_scalar(y[b + 1].d);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
    }

    float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));

    // Odd tail block.
    if (b < n_blocks) {
        sum += cold_expert_dot_iq4nl_q8_0_scalar(x + b, y + b, 1);
    }
    return sum;
}

#else  // !STRATA_T9_HAVE_AVX2_FMA (scalar fallback)

template <int PF_DIST = kPrefetchDist>
inline void ple_gather_dequant_q4_0_avx2(const uint8_t* embd_table,
                                         size_t row_bytes,
                                         const int32_t* token_ids,
                                         size_t num_tokens,
                                         size_t dim,
                                         const float* row_scales,
                                         float* out) noexcept {
    (void)PF_DIST;
    ple_gather_dequant_q4_0_scalar(embd_table, row_bytes, token_ids,
                                   num_tokens, dim, row_scales, out);
}

template <int PF_DIST = kPrefetchDist>
inline void ple_gather_dequant_iq4_nl_avx2(const uint8_t* embd_table,
                                           size_t row_bytes,
                                           const int32_t* token_ids,
                                           size_t num_tokens,
                                           size_t dim,
                                           const float* row_scales,
                                           float* out) noexcept {
    (void)PF_DIST;
    ple_gather_dequant_iq4_nl_scalar(embd_table, row_bytes, token_ids,
                                     num_tokens, dim, row_scales, out);
}

template <int PF_DIST = kPrefetchDist>
inline float cold_expert_dot_iq4nl_q8_0_avx2(const block_iq4_nl_t* x,
                                             const block_q8_0_t* y,
                                             size_t n_blocks) noexcept {
    (void)PF_DIST;
    return cold_expert_dot_iq4nl_q8_0_scalar(x, y, n_blocks);
}

#endif  // STRATA_T9_HAVE_AVX2_FMA

}  // namespace strata::kernels::cpu::track9

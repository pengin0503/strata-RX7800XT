// Adapted from Niko1221/Strata v0.2.48 (0ad1f3d2), kq_dots_avx2.cpp,
// Copyright (c) 2026 Niko1221 and the Strata contributors. SPDX-License-Identifier: MIT
// Grouped Q2_K/Q3_K weights × Q8_K. Preserve the AVX2 singleton's reduction order.
// Byte-based loads also handle valid Q3_K rows with non-word-aligned strides.
template<bool Q3, int NT>
inline void kq_lowbit_tile(const uint8_t* row, int nb, const void* const* act, float* out) {
    constexpr size_t B = Q3 ? sizeof(block_q3_K) : sizeof(block_q2_K);
    static_assert(sizeof(block_q2_K) == 84 && sizeof(block_q3_K) == 110 && sizeof(block_q8_K) == 292);
    const auto load256 = [](const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); };
    const auto half_at = [](const void* p) {
        uint16_t h; std::memcpy(&h, p, 2);
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
    };
    __m256 acc[NT] {};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* x = row + size_t(i) * B;
        const float d = half_at(x + (Q3 ? 108 : 80));
        __m256i sums[NT] {};
        const __m256i mask3 = _mm256_set1_epi8(3);
        const __m128i mask4 = _mm_set1_epi8(15);
        __m128i scales;
        float dy[NT];
        const uint8_t* y[NT];
        for (int t = 0; t < NT; ++t) {
            y[t] = static_cast<const uint8_t*>(act[t]) + size_t(i) * sizeof(block_q8_K);
            std::memcpy(&dy[t], y[t], sizeof(float));
        }
        if constexpr (Q3) {
            uint32_t s[3]; std::memcpy(s, x + 96, sizeof s);
            constexpr uint32_t low = 0x0f0f0f0f, high = 0x03030303;
            scales = _mm_sub_epi8(_mm_set_epi32(
                ((s[1] >> 4) & low) | (((s[2] >> 6) & high) << 4),
                ((s[0] >> 4) & low) | (((s[2] >> 4) & high) << 4),
                (s[1] & low) | (((s[2] >> 2) & high) << 4),
                (s[0] & low) | ((s[2] & high) << 4)), _mm_set1_epi8(32));
        } else {
            const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
            scales = _mm_and_si128(packed, mask4);
            const __m256i mins = _mm256_cvtepi8_epi16(_mm_and_si128(_mm_srli_epi16(packed,4), mask4));
            const float dm = half_at(x+82);
            for (int t = 0; t < NT; ++t) {
                const auto prod = _mm256_madd_epi16(mins, load256(y[t]+260));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(-dy[t]*dm), _mm256_cvtepi32_ps(prod), acc[t]);
            }
        }
        alignas(32) int16_t sc[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(sc), _mm256_cvtepi8_epi16(scales));
        const auto hmask = Q3 ? load256(x) : _mm256_setzero_si256();
        for (int j = 0; j < 2; ++j) {
            const auto bits = load256(x + (Q3 ? 32 : 16) + 32*j);
            for (int k = 0; k < 4; ++k) {
                const int b = 4*j+k;
                const auto lo = _mm256_and_si256(_mm256_srli_epi16(bits, 2*k), mask3);
                const auto scv = _mm256_set_m128i(_mm_set1_epi16(sc[2*b+1]), _mm_set1_epi16(sc[2*b]));
                // 4 when this byte has a zero high mask bit, else 0.
                const auto hi = _mm256_and_si256(_mm256_cmpeq_epi8(
                    _mm256_and_si256(hmask, _mm256_set1_epi8(static_cast<char>(1u<<b))),
                    _mm256_setzero_si256()), _mm256_set1_epi8(4));
                for (int t = 0; t < NT; ++t) {
                    const auto q8 = load256(y[t] + 4 + 32*b);
                    auto pairs = _mm256_maddubs_epi16(lo, q8);
                    if constexpr (Q3) pairs = _mm256_sub_epi16(pairs, _mm256_maddubs_epi16(hi,q8));
                    sums[t] = _mm256_add_epi32(sums[t], _mm256_madd_epi16(pairs, scv));
                }
            }
        }
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dy[t]*d), _mm256_cvtepi32_ps(sums[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum_float_8(acc[t]);
}
template<bool Q3>
inline void kq_lowbit_dot(const uint8_t* row, int nb, const void* const* act, int nt, float* out) {
    for (int t = 0; t < nt; t += 4) {
        switch (std::min(4, nt-t)) {
        case 1: kq_lowbit_tile<Q3,1>(row, nb, act+t, out+t); break;
        case 2: kq_lowbit_tile<Q3,2>(row, nb, act+t, out+t); break;
        case 3: kq_lowbit_tile<Q3,3>(row, nb, act+t, out+t); break;
        default:kq_lowbit_tile<Q3,4>(row, nb, act+t, out+t); break;
        }
    }
}

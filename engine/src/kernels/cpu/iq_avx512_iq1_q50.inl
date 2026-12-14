// src/kernels/cpu/iq_avx512_iq1_q50.inl - IQ1_S, IQ1_M, and 512-bit Q5_0 kernels (included by iq_avx512.cpp)
// ---- IQ1_S (19) & IQ1_M (29), AVX-512 VNNI (F/BW/VL/DQ/VNNI + BMI2, no VBMI/BITALG), 1..6 tokens:
// ggml's AVX2 dot bit for bit.  Because iq1s_grid bytes are in {-1, 0, +1} and sub-block scales are in {1..15},
// |g| * sc fits in u8 (0..15) so each 64-value step uses one maskz_mov + one vpdpbusd instead of abs + maddubs + dpwssd.
inline int hsum_i32_8(__m256i v) {
    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

// Zen 5 512-bit bit-exact packing helpers: pair two independent 256-bit row/component accumulators into one ZMM
// so _mm512_cvtepi32_ps + _mm512_fmadd_ps execute lane-for-lane identically to two 256-bit FMAs (Delta-KLD = 0.0).
inline __m512i pack_fold512(__m512i a, __m512i b) noexcept {
    return _mm512_inserti64x4(_mm512_castsi256_si512(fold256(a)), fold256(b), 1);
}

inline __m512 pack_f32x8(float a, float b) noexcept {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(a)), _mm256_set1_ps(b), 1);
}

template <int NT, int J>
inline void iq1s_step(const uint8_t* qs, const uint8_t* qh_bytes, __m512i ls8, __m512i zero,
                      const __m512i* yvs, __m512i* acc) {
    const uint32_t q0 = u32(qs + 8 * J), q1 = u32(qs + 8 * J + 4), h01 = u32(qh_bytes + 4 * J);
    const uint64_t p0 = _pdep_u64(q0, 0x00ff00ff00ff00ffULL) | _pdep_u64(h01 & 0xffffu, 0x0700070007000700ULL);
    const uint64_t p1 = _pdep_u64(q1, 0x00ff00ff00ff00ffULL) | _pdep_u64(h01 >> 16, 0x0700070007000700ULL);
    const __m512i g = tab8_u64(iq1s_grid, p0 & 0x7ff, (p0 >> 16) & 0x7ff, (p0 >> 32) & 0x7ff, (p0 >> 48) & 0x7ff,
                               p1 & 0x7ff, (p1 >> 16) & 0x7ff, (p1 >> 32) & 0x7ff, (p1 >> 48) & 0x7ff);
    const __mmask64 nz = _mm512_test_epi8_mask(g, g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i ag_ls = _mm512_maskz_mov_epi8(nz, ls8);
    for (int t = 0; t < NT; ++t) {
        const __m512i ys = _mm512_mask_sub_epi8(yvs[t], gn, zero, yvs[t]);
        acc[t] = _mm512_dpbusd_epi32(acc[t], ag_ls, ys);
    }
}

template <int NT>
void rows_1s(const uint8_t* w, size_t rb, int n, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    const IqRuntimeCfg cfg = tl_iq_cfg;
    const int pf = cfg.prefetch_ahead;
    const bool nta = cfg.zen5_nta_pf;
    const bool l2_tile = cfg.zen5_l2_tile;
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    const __m128i c_mask7 = _mm_set1_epi16(7), c_one16 = _mm_set1_epi16(1);
    const __m256i c_dup = _mm256_setr_epi16(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i c_s0 = _mm512_set_epi64(0x0202020202020202ll, 0x0202020202020202ll, 0x0202020202020202ll, 0x0202020202020202ll,
                                          0x0000000000000000ll, 0x0000000000000000ll, 0x0000000000000000ll, 0x0000000000000000ll);
    const __m512i c_s1 = _mm512_set_epi64(0x0606060606060606ll, 0x0606060606060606ll, 0x0606060606060606ll, 0x0606060606060606ll,
                                          0x0404040404040404ll, 0x0404040404040404ll, 0x0404040404040404ll, 0x0404040404040404ll);
    const __m512i c_s2 = _mm512_set_epi64(0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all,
                                          0x0808080808080808ll, 0x0808080808080808ll, 0x0808080808080808ll, 0x0808080808080808ll);
    const __m512i c_s3 = _mm512_set_epi64(0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell,
                                          0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll);
    const int tile = iq_tile_rows(rb, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K), l2_tile);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        int r = rt;
        // Zen 5 4-row unrolled path (NT <= 2): dual 512-bit FMA chains + quad 512-bit VNNI chains + 4x activation reuse.
        if constexpr (NT <= 2) {
            for (; r + 3 < rt1; r += 4) {
                if (l2_tile && r + 4 < rt1) iq_prefetch_2lines(w + (size_t) (r + 4) * rb, nta);
                const uint8_t* row0 = w + (size_t) r * rb;
                const uint8_t* row1 = row0 + rb;
                const uint8_t* row2 = row1 + rb;
                const uint8_t* row3 = row2 + rb;
                __m512 accf01[NT], accf23[NT];
                float acc10[NT], acc11[NT], acc12[NT], acc13[NT];
                for (int t = 0; t < NT; ++t) {
                    accf01[t] = accf23[t] = _mm512_setzero_ps();
                    acc10[t] = acc11[t] = acc12[t] = acc13[t] = 0.0f;
                }
                for (int i = 0; i < nb; ++i) {
                    const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_s);
                    const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_s);
                    const uint8_t* b2 = row2 + (size_t) i * sizeof(block_iq1_s);
                    const uint8_t* b3 = row3 + (size_t) i * sizeof(block_iq1_s);
                    if (pf > 0) {
                        iq_prefetch_1line(b0 + (size_t) pf, nta);
                        iq_prefetch_1line(b1 + (size_t) pf, nta);
                        iq_prefetch_1line(b2 + (size_t) pf, nta);
                        iq_prefetch_1line(b3 + (size_t) pf, nta);
                    }
                    const __m128i qh0 = _mm_loadu_si128((const __m128i*) (b0 + 34));
                    const __m128i qh1 = _mm_loadu_si128((const __m128i*) (b1 + 34));
                    const __m128i qh2 = _mm_loadu_si128((const __m128i*) (b2 + 34));
                    const __m128i qh3 = _mm_loadu_si128((const __m128i*) (b3 + 34));
                    const __m128i ls0 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 12), c_mask7), 1), c_one16);
                    const __m128i ls1 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh1, 12), c_mask7), 1), c_one16);
                    const __m128i ls2 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh2, 12), c_mask7), 1), c_one16);
                    const __m128i ls3 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh3, 12), c_mask7), 1), c_one16);
                    const __m256i sl0 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls0, _mm_or_si128(qh0, c_one16))));
                    const __m256i sl1 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls1, _mm_or_si128(qh1, c_one16))));
                    const __m256i sl2 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls2, _mm_or_si128(qh2, c_one16))));
                    const __m256i sl3 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls3, _mm_or_si128(qh3, c_one16))));
                    const __m512i lsb0 = _mm512_broadcast_i32x4(ls0);
                    const __m512i lsb1 = _mm512_broadcast_i32x4(ls1);
                    const __m512i lsb2 = _mm512_broadcast_i32x4(ls2);
                    const __m512i lsb3 = _mm512_broadcast_i32x4(ls3);
                    __m512i a0[NT], a1[NT], a2[NT], a3[NT];
                    for (int t = 0; t < NT; ++t) a0[t] = a1[t] = a2[t] = a3[t] = zero;
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                        iq1s_step<NT, 0>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s0), zero, yvs, a0);
                        iq1s_step<NT, 0>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s0), zero, yvs, a1);
                        iq1s_step<NT, 0>(b2 + 2, b2 + 34, _mm512_shuffle_epi8(lsb2, c_s0), zero, yvs, a2);
                        iq1s_step<NT, 0>(b3 + 2, b3 + 34, _mm512_shuffle_epi8(lsb3, c_s0), zero, yvs, a3);
                    }
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                        iq1s_step<NT, 1>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s1), zero, yvs, a0);
                        iq1s_step<NT, 1>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s1), zero, yvs, a1);
                        iq1s_step<NT, 1>(b2 + 2, b2 + 34, _mm512_shuffle_epi8(lsb2, c_s1), zero, yvs, a2);
                        iq1s_step<NT, 1>(b3 + 2, b3 + 34, _mm512_shuffle_epi8(lsb3, c_s1), zero, yvs, a3);
                    }
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                        iq1s_step<NT, 2>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s2), zero, yvs, a0);
                        iq1s_step<NT, 2>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s2), zero, yvs, a1);
                        iq1s_step<NT, 2>(b2 + 2, b2 + 34, _mm512_shuffle_epi8(lsb2, c_s2), zero, yvs, a2);
                        iq1s_step<NT, 2>(b3 + 2, b3 + 34, _mm512_shuffle_epi8(lsb3, c_s2), zero, yvs, a3);
                    }
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                        iq1s_step<NT, 3>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s3), zero, yvs, a0);
                        iq1s_step<NT, 3>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s3), zero, yvs, a1);
                        iq1s_step<NT, 3>(b2 + 2, b2 + 34, _mm512_shuffle_epi8(lsb2, c_s3), zero, yvs, a2);
                        iq1s_step<NT, 3>(b3 + 2, b3 + 34, _mm512_shuffle_epi8(lsb3, c_s3), zero, yvs, a3);
                    }
                    const float dx0 = h2f(u16(b0)), dx1 = h2f(u16(b1));
                    const float dx2 = h2f(u16(b2)), dx3 = h2f(u16(b3));
                    for (int t = 0; t < NT; ++t) {
                        const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                        const float yd = y[t][i].d;
                        const float d0 = yd * dx0, d1 = yd * dx1, d2 = yd * dx2, d3 = yd * dx3;
                        accf01[t] = _mm512_fmadd_ps(pack_f32x8(d0, d1), _mm512_cvtepi32_ps(pack_fold512(a0[t], a1[t])), accf01[t]);
                        accf23[t] = _mm512_fmadd_ps(pack_f32x8(d2, d3), _mm512_cvtepi32_ps(pack_fold512(a2[t], a3[t])), accf23[t]);
                        acc10[t] += d0 * (float) hsum_i32_8(_mm256_madd_epi16(bs, sl0));
                        acc11[t] += d1 * (float) hsum_i32_8(_mm256_madd_epi16(bs, sl1));
                        acc12[t] += d2 * (float) hsum_i32_8(_mm256_madd_epi16(bs, sl2));
                        acc13[t] += d3 * (float) hsum_i32_8(_mm256_madd_epi16(bs, sl3));
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    out[t][r]     = hsum8_ggml(_mm512_castps512_ps256(accf01[t])) + IQ1S_DELTA * acc10[t];
                    out[t][r + 1] = hsum8_ggml(_mm512_extractf32x8_ps(accf01[t], 1)) + IQ1S_DELTA * acc11[t];
                    out[t][r + 2] = hsum8_ggml(_mm512_castps512_ps256(accf23[t])) + IQ1S_DELTA * acc12[t];
                    out[t][r + 3] = hsum8_ggml(_mm512_extractf32x8_ps(accf23[t], 1)) + IQ1S_DELTA * acc13[t];
                }
            }
        }
        if constexpr (NT <= 3) {
            for (; r + 1 < rt1; r += 2) {
                if (l2_tile && r + 2 < rt1) iq_prefetch_2lines(w + (size_t) (r + 2) * rb, nta);
                const uint8_t* row0 = w + (size_t) r * rb;
                const uint8_t* row1 = row0 + rb;
                __m512 accf01[NT];
                float acc10[NT], acc11[NT];
                for (int t = 0; t < NT; ++t) {
                    accf01[t] = _mm512_setzero_ps();
                    acc10[t] = acc11[t] = 0.0f;
                }
                for (int i = 0; i < nb; ++i) {
                    const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_s);
                    const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_s);
                    if (pf > 0) {
                        iq_prefetch_1line(b0 + (size_t) pf, nta);
                        iq_prefetch_1line(b1 + (size_t) pf, nta);
                    }
                    const __m128i qh0 = _mm_loadu_si128((const __m128i*) (b0 + 34));
                    const __m128i qh1 = _mm_loadu_si128((const __m128i*) (b1 + 34));
                    const __m128i ls0 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 12), c_mask7), 1), c_one16);
                    const __m128i ls1 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh1, 12), c_mask7), 1), c_one16);
                    const __m256i sl0 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls0, _mm_or_si128(qh0, c_one16))));
                    const __m256i sl1 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls1, _mm_or_si128(qh1, c_one16))));
                    const __m512i lsb0 = _mm512_broadcast_i32x4(ls0);
                    const __m512i lsb1 = _mm512_broadcast_i32x4(ls1);
                    __m512i a0[NT], a1[NT];
                    for (int t = 0; t < NT; ++t) a0[t] = a1[t] = zero;
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                        iq1s_step<NT, 0>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s0), zero, yvs, a0);
                        iq1s_step<NT, 0>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s0), zero, yvs, a1);
                    }
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                        iq1s_step<NT, 1>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s1), zero, yvs, a0);
                        iq1s_step<NT, 1>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s1), zero, yvs, a1);
                    }
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                        iq1s_step<NT, 2>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s2), zero, yvs, a0);
                        iq1s_step<NT, 2>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s2), zero, yvs, a1);
                    }
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                        iq1s_step<NT, 3>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s3), zero, yvs, a0);
                        iq1s_step<NT, 3>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s3), zero, yvs, a1);
                    }
                    const float dx0 = h2f(u16(b0)), dx1 = h2f(u16(b1));
                    for (int t = 0; t < NT; ++t) {
                        const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                        const float d0 = y[t][i].d * dx0, d1 = y[t][i].d * dx1;
                        accf01[t] = _mm512_fmadd_ps(pack_f32x8(d0, d1), _mm512_cvtepi32_ps(pack_fold512(a0[t], a1[t])), accf01[t]);
                        acc10[t] += d0 * (float) hsum_i32_8(_mm256_madd_epi16(bs, sl0));
                        acc11[t] += d1 * (float) hsum_i32_8(_mm256_madd_epi16(bs, sl1));
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    out[t][r]     = hsum8_ggml(_mm512_castps512_ps256(accf01[t])) + IQ1S_DELTA * acc10[t];
                    out[t][r + 1] = hsum8_ggml(_mm512_extractf32x8_ps(accf01[t], 1)) + IQ1S_DELTA * acc11[t];
                }
            }
        }
        for (; r < rt1; ++r) {
            if (l2_tile && r + 1 < rt1) iq_prefetch_2lines(w + (size_t) (r + 1) * rb, nta);
            const uint8_t* row = w + (size_t) r * rb;
            __m256 accf[NT];
            float acc1[NT];
            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_setzero_ps();
                acc1[t] = 0.0f;
            }
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b = row + (size_t) i * sizeof(block_iq1_s);
                if (pf > 0) iq_prefetch_1line(b + (size_t) pf, nta);
                const __m128i qh = _mm_loadu_si128((const __m128i*) (b + 34));
                const __m128i ls = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 12), c_mask7), 1), c_one16);
                const __m256i sl = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls, _mm_or_si128(qh, c_one16))));
                const __m512i lsb = _mm512_broadcast_i32x4(ls);
                __m512i a[NT];
                for (int t = 0; t < NT; ++t) a[t] = zero;
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                    iq1s_step<NT, 0>(b + 2, b + 34, _mm512_shuffle_epi8(lsb, c_s0), zero, yvs, a);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                    iq1s_step<NT, 1>(b + 2, b + 34, _mm512_shuffle_epi8(lsb, c_s1), zero, yvs, a);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                    iq1s_step<NT, 2>(b + 2, b + 34, _mm512_shuffle_epi8(lsb, c_s2), zero, yvs, a);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                    iq1s_step<NT, 3>(b + 2, b + 34, _mm512_shuffle_epi8(lsb, c_s3), zero, yvs, a);
                }
                const float dx = h2f(u16(b));
                for (int t = 0; t < NT; ++t) {
                    const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                    const float d = y[t][i].d * dx;
                    accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold256(a[t])), accf[t]);
                    acc1[t] += d * (float) hsum_i32_8(_mm256_madd_epi16(bs, sl));
                }
            }
            for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(accf[t]) + IQ1S_DELTA * acc1[t];
        }
    }
}

void rows_1s_nt(int nt, const uint8_t* w, size_t rb, int n, const void* const* act, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1 || n <= 0 || !w || !act || !out) return;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        float* o[6];
        for (int t = 0; t < k; ++t) { y[t] = (const block_q8_K*) act[t0 + t]; o[t] = out[t0 + t]; }
        switch (k) {
            case 1: rows_1s<1>(w, rb, n, y, o, r0, r1); break;
            case 2: rows_1s<2>(w, rb, n, y, o, r0, r1); break;
            case 3: rows_1s<3>(w, rb, n, y, o, r0, r1); break;
            case 4: rows_1s<4>(w, rb, n, y, o, r0, r1); break;
            case 5: rows_1s<5>(w, rb, n, y, o, r0, r1); break;
            default: rows_1s<6>(w, rb, n, y, o, r0, r1); break;
        }
    }
}

template <int NT>
void gu_fused_1s(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const block_q8_K* const* y,
                 float* const* ff, int r0, int r1) {
    const IqRuntimeCfg cfg = tl_iq_cfg;
    const int pf = cfg.prefetch_ahead;
    const bool nta = cfg.zen5_nta_pf;
    const bool l2_tile = cfg.zen5_l2_tile;
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    const __m128i c_mask7 = _mm_set1_epi16(7), c_one16 = _mm_set1_epi16(1);
    const __m256i c_dup = _mm256_setr_epi16(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i c_s0 = _mm512_set_epi64(0x0202020202020202ll, 0x0202020202020202ll, 0x0202020202020202ll, 0x0202020202020202ll,
                                          0x0000000000000000ll, 0x0000000000000000ll, 0x0000000000000000ll, 0x0000000000000000ll);
    const __m512i c_s1 = _mm512_set_epi64(0x0606060606060606ll, 0x0606060606060606ll, 0x0606060606060606ll, 0x0606060606060606ll,
                                          0x0404040404040404ll, 0x0404040404040404ll, 0x0404040404040404ll, 0x0404040404040404ll);
    const __m512i c_s2 = _mm512_set_epi64(0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all,
                                          0x0808080808080808ll, 0x0808080808080808ll, 0x0808080808080808ll, 0x0808080808080808ll);
    const __m512i c_s3 = _mm512_set_epi64(0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell,
                                          0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll);
    const int tile = iq_tile_rows(gu_row * 2u, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K), l2_tile);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        int r = rt;
        // Zen 5 2-row fused Gate/Up path (NT <= 2): dual 512-bit FMA accumulators (g0|u0, g1|u1) + quad VNNI chains.
        if constexpr (NT <= 2) {
            for (; r + 1 < rt1; r += 2) {
                if (l2_tile && r + 2 < rt1) {
                    iq_prefetch_2lines(blob + (size_t) (r + 2) * gu_row, nta);
                    iq_prefetch_2lines(blob + up_off + (size_t) (r + 2) * gu_row, nta);
                }
                const uint8_t* gr0 = blob + (size_t) r * gu_row;
                const uint8_t* gr1 = gr0 + gu_row;
                const uint8_t* ur0 = blob + up_off + (size_t) r * gu_row;
                const uint8_t* ur1 = ur0 + gu_row;
                __m512 accf_gu0[NT], accf_gu1[NT];
                float acc1g0[NT], acc1u0[NT], acc1g1[NT], acc1u1[NT];
                for (int t = 0; t < NT; ++t) {
                    accf_gu0[t] = accf_gu1[t] = _mm512_setzero_ps();
                    acc1g0[t] = acc1u0[t] = acc1g1[t] = acc1u1[t] = 0.0f;
                }
                for (int i = 0; i < nb; ++i) {
                    const uint8_t* bg0 = gr0 + (size_t) i * sizeof(block_iq1_s);
                    const uint8_t* bu0 = ur0 + (size_t) i * sizeof(block_iq1_s);
                    const uint8_t* bg1 = gr1 + (size_t) i * sizeof(block_iq1_s);
                    const uint8_t* bu1 = ur1 + (size_t) i * sizeof(block_iq1_s);
                    if (pf > 0) {
                        iq_prefetch_1line(bg0 + (size_t) pf, nta);
                        iq_prefetch_1line(bu0 + (size_t) pf, nta);
                        iq_prefetch_1line(bg1 + (size_t) pf, nta);
                        iq_prefetch_1line(bu1 + (size_t) pf, nta);
                    }
                    const __m128i qhg0 = _mm_loadu_si128((const __m128i*) (bg0 + 34));
                    const __m128i qhu0 = _mm_loadu_si128((const __m128i*) (bu0 + 34));
                    const __m128i qhg1 = _mm_loadu_si128((const __m128i*) (bg1 + 34));
                    const __m128i qhu1 = _mm_loadu_si128((const __m128i*) (bu1 + 34));
                    const __m128i lsg0 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhg0, 12), c_mask7), 1), c_one16);
                    const __m128i lsu0 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhu0, 12), c_mask7), 1), c_one16);
                    const __m128i lsg1 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhg1, 12), c_mask7), 1), c_one16);
                    const __m128i lsu1 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhu1, 12), c_mask7), 1), c_one16);
                    const __m256i slg0 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsg0, _mm_or_si128(qhg0, c_one16))));
                    const __m256i slu0 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsu0, _mm_or_si128(qhu0, c_one16))));
                    const __m256i slg1 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsg1, _mm_or_si128(qhg1, c_one16))));
                    const __m256i slu1 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsu1, _mm_or_si128(qhu1, c_one16))));
                    const __m512i lsbg0 = _mm512_broadcast_i32x4(lsg0);
                    const __m512i lsbu0 = _mm512_broadcast_i32x4(lsu0);
                    const __m512i lsbg1 = _mm512_broadcast_i32x4(lsg1);
                    const __m512i lsbu1 = _mm512_broadcast_i32x4(lsu1);
                    __m512i ag0[NT], au0[NT], ag1[NT], au1[NT];
                    for (int t = 0; t < NT; ++t) ag0[t] = au0[t] = ag1[t] = au1[t] = zero;
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                        iq1s_step<NT, 0>(bg0 + 2, bg0 + 34, _mm512_shuffle_epi8(lsbg0, c_s0), zero, yvs, ag0);
                        iq1s_step<NT, 0>(bu0 + 2, bu0 + 34, _mm512_shuffle_epi8(lsbu0, c_s0), zero, yvs, au0);
                        iq1s_step<NT, 0>(bg1 + 2, bg1 + 34, _mm512_shuffle_epi8(lsbg1, c_s0), zero, yvs, ag1);
                        iq1s_step<NT, 0>(bu1 + 2, bu1 + 34, _mm512_shuffle_epi8(lsbu1, c_s0), zero, yvs, au1);
                    }
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                        iq1s_step<NT, 1>(bg0 + 2, bg0 + 34, _mm512_shuffle_epi8(lsbg0, c_s1), zero, yvs, ag0);
                        iq1s_step<NT, 1>(bu0 + 2, bu0 + 34, _mm512_shuffle_epi8(lsbu0, c_s1), zero, yvs, au0);
                        iq1s_step<NT, 1>(bg1 + 2, bg1 + 34, _mm512_shuffle_epi8(lsbg1, c_s1), zero, yvs, ag1);
                        iq1s_step<NT, 1>(bu1 + 2, bu1 + 34, _mm512_shuffle_epi8(lsbu1, c_s1), zero, yvs, au1);
                    }
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                        iq1s_step<NT, 2>(bg0 + 2, bg0 + 34, _mm512_shuffle_epi8(lsbg0, c_s2), zero, yvs, ag0);
                        iq1s_step<NT, 2>(bu0 + 2, bu0 + 34, _mm512_shuffle_epi8(lsbu0, c_s2), zero, yvs, au0);
                        iq1s_step<NT, 2>(bg1 + 2, bg1 + 34, _mm512_shuffle_epi8(lsbg1, c_s2), zero, yvs, ag1);
                        iq1s_step<NT, 2>(bu1 + 2, bu1 + 34, _mm512_shuffle_epi8(lsbu1, c_s2), zero, yvs, au1);
                    }
                    {
                        __m512i yvs[NT];
                        for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                        iq1s_step<NT, 3>(bg0 + 2, bg0 + 34, _mm512_shuffle_epi8(lsbg0, c_s3), zero, yvs, ag0);
                        iq1s_step<NT, 3>(bu0 + 2, bu0 + 34, _mm512_shuffle_epi8(lsbu0, c_s3), zero, yvs, au0);
                        iq1s_step<NT, 3>(bg1 + 2, bg1 + 34, _mm512_shuffle_epi8(lsbg1, c_s3), zero, yvs, ag1);
                        iq1s_step<NT, 3>(bu1 + 2, bu1 + 34, _mm512_shuffle_epi8(lsbu1, c_s3), zero, yvs, au1);
                    }
                    const float dxg0 = h2f(u16(bg0)), dxu0 = h2f(u16(bu0));
                    const float dxg1 = h2f(u16(bg1)), dxu1 = h2f(u16(bu1));
                    for (int t = 0; t < NT; ++t) {
                        const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                        const float yd = y[t][i].d;
                        const float dg0 = yd * dxg0, du0 = yd * dxu0;
                        const float dg1 = yd * dxg1, du1 = yd * dxu1;
                        accf_gu0[t] = _mm512_fmadd_ps(pack_f32x8(dg0, du0), _mm512_cvtepi32_ps(pack_fold512(ag0[t], au0[t])), accf_gu0[t]);
                        accf_gu1[t] = _mm512_fmadd_ps(pack_f32x8(dg1, du1), _mm512_cvtepi32_ps(pack_fold512(ag1[t], au1[t])), accf_gu1[t]);
                        acc1g0[t] += dg0 * (float) hsum_i32_8(_mm256_madd_epi16(bs, slg0));
                        acc1u0[t] += du0 * (float) hsum_i32_8(_mm256_madd_epi16(bs, slu0));
                        acc1g1[t] += dg1 * (float) hsum_i32_8(_mm256_madd_epi16(bs, slg1));
                        acc1u1[t] += du1 * (float) hsum_i32_8(_mm256_madd_epi16(bs, slu1));
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    const float g0 = hsum8_ggml(_mm512_castps512_ps256(accf_gu0[t])) + IQ1S_DELTA * acc1g0[t];
                    const float u0 = hsum8_ggml(_mm512_extractf32x8_ps(accf_gu0[t], 1)) + IQ1S_DELTA * acc1u0[t];
                    const float g1 = hsum8_ggml(_mm512_castps512_ps256(accf_gu1[t])) + IQ1S_DELTA * acc1g1[t];
                    const float u1 = hsum8_ggml(_mm512_extractf32x8_ps(accf_gu1[t], 1)) + IQ1S_DELTA * acc1u1[t];
                    ff[t][r]     = (g0 / (1.f + std::exp(-g0))) * u0;
                    ff[t][r + 1] = (g1 / (1.f + std::exp(-g1))) * u1;
                }
            }
        }
        for (; r < rt1; ++r) {
            if (l2_tile && r + 1 < rt1) {
                iq_prefetch_2lines(blob + (size_t) (r + 1) * gu_row, nta);
                iq_prefetch_2lines(blob + up_off + (size_t) (r + 1) * gu_row, nta);
            }
            const uint8_t* gr = blob + (size_t) r * gu_row;
            const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
            __m512 accf_gu[NT];
            float acc1g[NT], acc1u[NT];
            for (int t = 0; t < NT; ++t) {
                accf_gu[t] = _mm512_setzero_ps();
                acc1g[t] = acc1u[t] = 0.0f;
            }
            for (int i = 0; i < nb; ++i) {
                const uint8_t* bg = gr + (size_t) i * sizeof(block_iq1_s);
                const uint8_t* bu = ur + (size_t) i * sizeof(block_iq1_s);
                if (pf > 0) {
                    iq_prefetch_1line(bg + (size_t) pf, nta);
                    iq_prefetch_1line(bu + (size_t) pf, nta);
                }
                const __m128i qhg = _mm_loadu_si128((const __m128i*) (bg + 34));
                const __m128i qhu = _mm_loadu_si128((const __m128i*) (bu + 34));
                const __m128i lsg = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhg, 12), c_mask7), 1), c_one16);
                const __m128i lsu = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhu, 12), c_mask7), 1), c_one16);
                const __m256i slg = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsg, _mm_or_si128(qhg, c_one16))));
                const __m256i slu = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsu, _mm_or_si128(qhu, c_one16))));
                const __m512i lsbg = _mm512_broadcast_i32x4(lsg);
                const __m512i lsbu = _mm512_broadcast_i32x4(lsu);
                __m512i ag[NT], au[NT];
                for (int t = 0; t < NT; ++t) ag[t] = au[t] = zero;
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                    iq1s_step<NT, 0>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsbg, c_s0), zero, yvs, ag);
                    iq1s_step<NT, 0>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsbu, c_s0), zero, yvs, au);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                    iq1s_step<NT, 1>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsbg, c_s1), zero, yvs, ag);
                    iq1s_step<NT, 1>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsbu, c_s1), zero, yvs, au);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                    iq1s_step<NT, 2>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsbg, c_s2), zero, yvs, ag);
                    iq1s_step<NT, 2>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsbu, c_s2), zero, yvs, au);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                    iq1s_step<NT, 3>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsbg, c_s3), zero, yvs, ag);
                    iq1s_step<NT, 3>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsbu, c_s3), zero, yvs, au);
                }
                const float dxg = h2f(u16(bg)), dxu = h2f(u16(bu));
                for (int t = 0; t < NT; ++t) {
                    const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                    const float dg = y[t][i].d * dxg, du = y[t][i].d * dxu;
                    accf_gu[t] = _mm512_fmadd_ps(pack_f32x8(dg, du), _mm512_cvtepi32_ps(pack_fold512(ag[t], au[t])), accf_gu[t]);
                    acc1g[t] += dg * (float) hsum_i32_8(_mm256_madd_epi16(bs, slg));
                    acc1u[t] += du * (float) hsum_i32_8(_mm256_madd_epi16(bs, slu));
                }
            }
            for (int t = 0; t < NT; ++t) {
                const float g = hsum8_ggml(_mm512_castps512_ps256(accf_gu[t])) + IQ1S_DELTA * acc1g[t];
                const float u = hsum8_ggml(_mm512_extractf32x8_ps(accf_gu[t], 1)) + IQ1S_DELTA * acc1u[t];
                ff[t][r] = (g / (1.f + std::exp(-g))) * u;
            }
        }
    }
}

void gu_fused_1s_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                    float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1 || n <= 0 || !blob || !act || !ff) return;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        float* f[6];
        for (int t = 0; t < k; ++t) { y[t] = (const block_q8_K*) act[t0 + t]; f[t] = ff[t0 + t]; }
        switch (k) {
            case 1: gu_fused_1s<1>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 2: gu_fused_1s<2>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 3: gu_fused_1s<3>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 4: gu_fused_1s<4>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 5: gu_fused_1s<5>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            default: gu_fused_1s<6>(blob, gu_row, up_off, n, y, f, r0, r1); break;
        }
    }
}

inline uint16_t iq1m_extract_d16(uint64_t sw) noexcept {
#if defined(__BMI2__) || (defined(_MSC_VER) && defined(_M_X64))
    return (uint16_t) _pext_u64(sw, 0xF000F000F000F000ULL);
#else
    return (uint16_t) (((sw >> 12) & 0x000f) | ((sw >> 24) & 0x00f0) |
                       ((sw >> 36) & 0x0f00) | ((sw >> 48) & 0xf000));
#endif
}

// ---- IQ1_M (29), AVX-512 VNNI, 1..6 tokens: in-register pair sums (no thread_local scratch pass),
// maskz_mov + single vpdpbusd for the grid dot, 2-row unrolled down and fused gate/up with 512-bit FMA packing.
template <int NT>
inline void iq1m_step(const uint8_t* b, int j, __m512i sc512, __m512i sc_idx, __m512i zero,
                      const __m512i* yvs, const __m512i* ypair, __m512i* acc, __m512i* accd) {
    const uint32_t q0 = u32(b + 8 * j), q1 = u32(b + 8 * j + 4), h32 = u32(b + 32 + 4 * j);
    const uint64_t p0 = _pdep_u64(q0, 0x00ff00ff00ff00ffULL) | _pdep_u64(h32 & 0x7777u, 0x0f000f000f000f00ULL);
    const uint64_t p1 = _pdep_u64(q1, 0x00ff00ff00ff00ffULL) | _pdep_u64((h32 >> 16) & 0x7777u, 0x0f000f000f000f00ULL);
    const __m512i g = tab8_u64(iq1s_grid, p0 & 0x7ff, (p0 >> 16) & 0x7ff, (p0 >> 32) & 0x7ff, (p0 >> 48) & 0x7ff,
                               p1 & 0x7ff, (p1 >> 16) & 0x7ff, (p1 >> 32) & 0x7ff, (p1 >> 48) & 0x7ff);
    const __m512i sc16 = _mm512_permutexvar_epi16(sc_idx, sc512);
    const __m512i sc8 = _mm512_or_si512(sc16, _mm512_slli_epi16(sc16, 8));
    const __mmask32 dneg = (__mmask32) (_pdep_u32(_pext_u32(h32, 0x88888888u), 0x11111111u) * 15u);
    const __m512i ssc = _mm512_mask_sub_epi16(sc16, dneg, zero, sc16);
    const __mmask64 nz = _mm512_test_epi8_mask(g, g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i ag_sc = _mm512_maskz_mov_epi8(nz, sc8);
    for (int t = 0; t < NT; ++t) {
        const __m512i ys = _mm512_mask_sub_epi8(yvs[t], gn, zero, yvs[t]);
        acc[t] = _mm512_dpbusd_epi32(acc[t], ag_sc, ys);
        accd[t] = _mm512_dpwssd_epi32(accd[t], ypair[t], ssc);
    }
}

template <int NT>
void rows_m(const uint8_t* w, size_t rb, int n, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    const IqRuntimeCfg cfg = tl_iq_cfg;
    const int pf = cfg.prefetch_ahead;
    const bool nta = cfg.zen5_nta_pf;
    const bool l2_tile = cfg.zen5_l2_tile;
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512(), one8 = _mm512_set1_epi8(1);
    const __m256i c_shifts = _mm256_setr_epi64x(0, 3, 6, 9);
    const __m256i c_mask7 = _mm256_set1_epi16(7), c_one16 = _mm256_set1_epi16(1);
    const __m512i c_idx0 = _mm512_set_epi16(12, 12, 12, 12, 12, 12, 12, 12, 8, 8, 8, 8, 8, 8, 8, 8,
                                            4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i c_idx[4] = {
        c_idx0, _mm512_add_epi16(c_idx0, _mm512_set1_epi16(1)),
        _mm512_add_epi16(c_idx0, _mm512_set1_epi16(2)), _mm512_add_epi16(c_idx0, _mm512_set1_epi16(3))
    };
    const int tile = iq_tile_rows(rb, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K), l2_tile);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        int r = rt;
        if constexpr (NT <= 3) {
            for (; r + 1 < rt1; r += 2) {
                if (l2_tile && r + 2 < rt1) iq_prefetch_2lines(w + (size_t) (r + 2) * rb, nta);
                const uint8_t* row0 = w + (size_t) r * rb;
                const uint8_t* row1 = row0 + rb;
                // Dual 512-bit FMA chains: low 256 = grid dot, high 256 = delta dot (share identical scale per row).
                __m512 a0fd[NT], a1fd[NT];
                for (int t = 0; t < NT; ++t) a0fd[t] = a1fd[t] = _mm512_setzero_ps();
                for (int i = 0; i < nb; ++i) {
                    const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_m);
                    const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_m);
                    if (pf > 0) {
                        iq_prefetch_1line(b0 + (size_t) pf, nta);
                        iq_prefetch_1line(b1 + (size_t) pf, nta);
                    }
                    const uint64_t sw0 = u64(b0 + 48), sw1 = u64(b1 + 48);
                    const uint16_t d0h = iq1m_extract_d16(sw0);
                    const uint16_t d1h = iq1m_extract_d16(sw1);
                    __m256i sc0 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw0), c_shifts), c_mask7);
                    sc0 = _mm256_add_epi16(_mm256_add_epi16(sc0, sc0), c_one16);
                    __m256i sc1 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw1), c_shifts), c_mask7);
                    sc1 = _mm256_add_epi16(_mm256_add_epi16(sc1, sc1), c_one16);
                    const __m512i sc0_512 = _mm512_castsi256_si512(sc0), sc1_512 = _mm512_castsi256_si512(sc1);
                    __m512i s0[NT], sd0[NT], s1[NT], sd1[NT];
                    for (int t = 0; t < NT; ++t) s0[t] = sd0[t] = s1[t] = sd1[t] = zero;
                    for (int j = 0; j < 4; ++j) {
                        __m512i yvs[NT], ypair[NT];
                        for (int t = 0; t < NT; ++t) {
                            yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                            ypair[t] = _mm512_maddubs_epi16(one8, yvs[t]);
                        }
                        iq1m_step<NT>(b0, j, sc0_512, c_idx[j], zero, yvs, ypair, s0, sd0);
                        iq1m_step<NT>(b1, j, sc1_512, c_idx[j], zero, yvs, ypair, s1, sd1);
                    }
                    const float dx0 = h2f(d0h), dx1 = h2f(d1h);
                    for (int t = 0; t < NT; ++t) {
                        const __m512 d0 = _mm512_set1_ps(y[t][i].d * dx0), d1 = _mm512_set1_ps(y[t][i].d * dx1);
                        a0fd[t] = _mm512_fmadd_ps(d0, _mm512_cvtepi32_ps(pack_fold512(s0[t], sd0[t])), a0fd[t]);
                        a1fd[t] = _mm512_fmadd_ps(d1, _mm512_cvtepi32_ps(pack_fold512(s1[t], sd1[t])), a1fd[t]);
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    out[t][r]     = hsum8_ggml(_mm512_castps512_ps256(a0fd[t])) + IQ1M_DELTA * hsum8_ggml(_mm512_extractf32x8_ps(a0fd[t], 1));
                    out[t][r + 1] = hsum8_ggml(_mm512_castps512_ps256(a1fd[t])) + IQ1M_DELTA * hsum8_ggml(_mm512_extractf32x8_ps(a1fd[t], 1));
                }
            }
        }
        for (; r < rt1; ++r) {
            if (l2_tile && r + 1 < rt1) iq_prefetch_2lines(w + (size_t) (r + 1) * rb, nta);
            const uint8_t* row = w + (size_t) r * rb;
            __m512 afd[NT];
            for (int t = 0; t < NT; ++t) afd[t] = _mm512_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = row + (size_t) i * sizeof(block_iq1_m);
                if (pf > 0) iq_prefetch_1line(blk + (size_t) pf, nta);
                const uint64_t sw = u64(blk + 48);
                const uint16_t d16 = iq1m_extract_d16(sw);
                __m256i sc = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw), c_shifts), c_mask7);
                sc = _mm256_add_epi16(_mm256_add_epi16(sc, sc), c_one16);
                const __m512i sctab = _mm512_castsi256_si512(sc);
                __m512i s1[NT], s2[NT];
                for (int t = 0; t < NT; ++t) s1[t] = s2[t] = zero;
                for (int j = 0; j < 4; ++j) {
                    __m512i yvs[NT], ypair[NT];
                    for (int t = 0; t < NT; ++t) {
                        yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                        ypair[t] = _mm512_maddubs_epi16(one8, yvs[t]);
                    }
                    iq1m_step<NT>(blk, j, sctab, c_idx[j], zero, yvs, ypair, s1, s2);
                }
                const float dx = h2f(d16);
                for (int t = 0; t < NT; ++t) {
                    const __m512 d = _mm512_set1_ps(y[t][i].d * dx);
                    afd[t] = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(pack_fold512(s1[t], s2[t])), afd[t]);
                }
            }
            for (int t = 0; t < NT; ++t)
                out[t][r] = hsum8_ggml(_mm512_castps512_ps256(afd[t])) + IQ1M_DELTA * hsum8_ggml(_mm512_extractf32x8_ps(afd[t], 1));
        }
    }
}

void rows_m_nt(int nt, const uint8_t* w, size_t rb, int n, const void* const* act, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1 || n <= 0 || !w || !act || !out) return;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        float* o[6];
        for (int t = 0; t < k; ++t) { y[t] = (const block_q8_K*) act[t0 + t]; o[t] = out[t0 + t]; }
        switch (k) {
            case 1: rows_m<1>(w, rb, n, y, o, r0, r1); break;
            case 2: rows_m<2>(w, rb, n, y, o, r0, r1); break;
            case 3: rows_m<3>(w, rb, n, y, o, r0, r1); break;
            case 4: rows_m<4>(w, rb, n, y, o, r0, r1); break;
            case 5: rows_m<5>(w, rb, n, y, o, r0, r1); break;
            default: rows_m<6>(w, rb, n, y, o, r0, r1); break;
        }
    }
}

template <int NT>
void gu_fused_1m(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const block_q8_K* const* y,
                 float* const* ff, int r0, int r1) {
    const IqRuntimeCfg cfg = tl_iq_cfg;
    const int pf = cfg.prefetch_ahead;
    const bool nta = cfg.zen5_nta_pf;
    const bool l2_tile = cfg.zen5_l2_tile;
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512(), one8 = _mm512_set1_epi8(1);
    const __m256i c_shifts = _mm256_setr_epi64x(0, 3, 6, 9);
    const __m256i c_mask7 = _mm256_set1_epi16(7), c_one16 = _mm256_set1_epi16(1);
    const __m512i c_idx0 = _mm512_set_epi16(12, 12, 12, 12, 12, 12, 12, 12, 8, 8, 8, 8, 8, 8, 8, 8,
                                            4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i c_idx[4] = {
        c_idx0, _mm512_add_epi16(c_idx0, _mm512_set1_epi16(1)),
        _mm512_add_epi16(c_idx0, _mm512_set1_epi16(2)), _mm512_add_epi16(c_idx0, _mm512_set1_epi16(3))
    };
    const int tile = iq_tile_rows(gu_row * 2u, r1 - r0, NT, (size_t) nb * sizeof(block_q8_K), l2_tile);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        for (int r = rt; r < rt1; ++r) {
            if (l2_tile && r + 1 < rt1) {
                iq_prefetch_2lines(blob + (size_t) (r + 1) * gu_row, nta);
                iq_prefetch_2lines(blob + up_off + (size_t) (r + 1) * gu_row, nta);
            }
            const uint8_t* gr = blob + (size_t) r * gu_row;
            const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
            // Dual 512-bit FMA accumulators (gate f|d and up f|d) saturating Zen 5's dual 512-bit FMA pipes.
            __m512 agfd[NT], aufd[NT];
            for (int t = 0; t < NT; ++t) agfd[t] = aufd[t] = _mm512_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const uint8_t* bg = gr + (size_t) i * sizeof(block_iq1_m);
                const uint8_t* bu = ur + (size_t) i * sizeof(block_iq1_m);
                if (pf > 0) {
                    iq_prefetch_1line(bg + (size_t) pf, nta);
                    iq_prefetch_1line(bu + (size_t) pf, nta);
                }
                const uint64_t swg = u64(bg + 48), swu = u64(bu + 48);
                const uint16_t dgh = iq1m_extract_d16(swg);
                const uint16_t duh = iq1m_extract_d16(swu);
                __m256i scg = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) swg), c_shifts), c_mask7);
                scg = _mm256_add_epi16(_mm256_add_epi16(scg, scg), c_one16);
                __m256i scu = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) swu), c_shifts), c_mask7);
                scu = _mm256_add_epi16(_mm256_add_epi16(scu, scu), c_one16);
                const __m512i scg_512 = _mm512_castsi256_si512(scg), scu_512 = _mm512_castsi256_si512(scu);
                __m512i sg[NT], sdg[NT], su[NT], sdu[NT];
                for (int t = 0; t < NT; ++t) sg[t] = sdg[t] = su[t] = sdu[t] = zero;
                for (int j = 0; j < 4; ++j) {
                    __m512i yvs[NT], ypair[NT];
                    for (int t = 0; t < NT; ++t) {
                        yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                        ypair[t] = _mm512_maddubs_epi16(one8, yvs[t]);
                    }
                    iq1m_step<NT>(bg, j, scg_512, c_idx[j], zero, yvs, ypair, sg, sdg);
                    iq1m_step<NT>(bu, j, scu_512, c_idx[j], zero, yvs, ypair, su, sdu);
                }
                const float dxg = h2f(dgh), dxu = h2f(duh);
                for (int t = 0; t < NT; ++t) {
                    const __m512 dg = _mm512_set1_ps(y[t][i].d * dxg), du = _mm512_set1_ps(y[t][i].d * dxu);
                    agfd[t] = _mm512_fmadd_ps(dg, _mm512_cvtepi32_ps(pack_fold512(sg[t], sdg[t])), agfd[t]);
                    aufd[t] = _mm512_fmadd_ps(du, _mm512_cvtepi32_ps(pack_fold512(su[t], sdu[t])), aufd[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                const float g = hsum8_ggml(_mm512_castps512_ps256(agfd[t])) + IQ1M_DELTA * hsum8_ggml(_mm512_extractf32x8_ps(agfd[t], 1));
                const float u = hsum8_ggml(_mm512_castps512_ps256(aufd[t])) + IQ1M_DELTA * hsum8_ggml(_mm512_extractf32x8_ps(aufd[t], 1));
                ff[t][r] = (g / (1.f + std::exp(-g))) * u;
            }
        }
    }
}

void gu_fused_1m_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                    float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1 || n <= 0 || !blob || !act || !ff) return;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        float* f[6];
        for (int t = 0; t < k; ++t) { y[t] = (const block_q8_K*) act[t0 + t]; f[t] = ff[t0 + t]; }
        switch (k) {
            case 1: gu_fused_1m<1>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 2: gu_fused_1m<2>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 3: gu_fused_1m<3>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 4: gu_fused_1m<4>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 5: gu_fused_1m<5>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            default: gu_fused_1m<6>(blob, gu_row, up_off, n, y, f, r0, r1); break;
        }
    }
}


// ---- Q5_0 (6) down rows in 512-bit lanes: two 32-value blocks decoded natively in one 512-bit ZMM per pair,
// preserving ggml-cpu's exact AVX2 sequential FMA accumulation order (bit-identical, Delta-KLD = 0.0).
inline __m512i pair_q8_0(const block_q8_0* a, const block_q8_0* b) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) a->qs)),
                              _mm256_loadu_si256((const __m256i*) b->qs), 1);
}

// 32 signed weights of a single Q5_0 block (odd-block tail)
inline __m256i q50_weights(const block_q5_0* x) {
    const __m128i bits = _mm_loadu_si128((const __m128i*) x->qs);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(bits, m4)),
                                                _mm_and_si128(_mm_srli_epi16(bits, 4), m4), 1);
    uint32_t qh;
    std::memcpy(&qh, x->qh, 4);
    return _mm256_mask_sub_epi8(nib, (__mmask32) ~qh, nib, _mm256_set1_epi8(16));
}

// 64 signed weights of two consecutive Q5_0 blocks in one native 512-bit ZMM
inline __m512i q50_weights_pair(const block_q5_0* b0, const block_q5_0* b1) {
    const __m256i p0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) b0->qs));
    const __m256i p1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) b1->qs));
    const __m512i raw = _mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1);
    const __m512i nib = _mm512_and_si512(_mm512_mask_srli_epi16(raw, 0xFF00FF00u, raw, 4), _mm512_set1_epi8(0x0f));
    uint32_t qh0, qh1;
    std::memcpy(&qh0, b0->qh, 4);
    std::memcpy(&qh1, b1->qh, 4);
    const uint64_t qh01 = (uint64_t) qh0 | ((uint64_t) qh1 << 32);
    return _mm512_mask_sub_epi8(nib, _cvtu64_mask64(~qh01), nib, _mm512_set1_epi8(16));
}

template <int NT>
void qd_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out, int r0, int r1) {
    constexpr size_t kBlk = sizeof(block_q5_0);
    const IqRuntimeCfg cfg = tl_iq_cfg;
    const int pf = cfg.prefetch_ahead;
    const bool nta = cfg.zen5_nta_pf;
    const bool l2_tile = cfg.zen5_l2_tile;
    const int nb = n / 32;
    const __m512i zero = _mm512_setzero_si512();
    const int tile = iq_tile_rows(row_bytes, r1 - r0, NT, (size_t) nb * sizeof(block_q8_0), l2_tile);
    for (int rt = r0; rt < r1; rt += tile) {
        const int rt1 = rt + tile < r1 ? rt + tile : r1;
        int r = rt;
        // Zen 5 4-row unrolled path (NT <= 2): dual 512-bit FMA chains (acc01, acc23) + quad VNNI + 4x activation reuse.
        if constexpr (NT <= 2) {
            for (; r + 3 < rt1; r += 4) {
                if (l2_tile && r + 4 < rt1) iq_prefetch_2lines(w + (size_t) (r + 4) * row_bytes, nta);
                const uint8_t* row0 = w + (size_t) r * row_bytes;
                const uint8_t* row1 = row0 + row_bytes;
                const uint8_t* row2 = row1 + row_bytes;
                const uint8_t* row3 = row2 + row_bytes;
                __m512 acc01[NT], acc23[NT];
                for (int t = 0; t < NT; ++t) acc01[t] = acc23[t] = _mm512_setzero_ps();
                int ib = 0;
                for (; ib + 1 < nb; ib += 2) {
                    const uint8_t* b00 = row0 + (size_t) ib * kBlk;
                    const uint8_t* b10 = row1 + (size_t) ib * kBlk;
                    const uint8_t* b20 = row2 + (size_t) ib * kBlk;
                    const uint8_t* b30 = row3 + (size_t) ib * kBlk;
                    if (pf > 0) {
                        iq_prefetch_1line(b00 + (size_t) pf, nta);
                        iq_prefetch_1line(b10 + (size_t) pf, nta);
                        iq_prefetch_1line(b20 + (size_t) pf, nta);
                        iq_prefetch_1line(b30 + (size_t) pf, nta);
                    }
                    const auto* x00 = (const block_q5_0*) b00;
                    const auto* x01 = (const block_q5_0*) (b00 + kBlk);
                    const auto* x10 = (const block_q5_0*) b10;
                    const auto* x11 = (const block_q5_0*) (b10 + kBlk);
                    const auto* x20 = (const block_q5_0*) b20;
                    const auto* x21 = (const block_q5_0*) (b20 + kBlk);
                    const auto* x30 = (const block_q5_0*) b30;
                    const auto* x31 = (const block_q5_0*) (b30 + kBlk);
                    const __m512i wq0 = q50_weights_pair(x00, x01);
                    const __m512i wq1 = q50_weights_pair(x10, x11);
                    const __m512i wq2 = q50_weights_pair(x20, x21);
                    const __m512i wq3 = q50_weights_pair(x30, x31);
                    const __m512 vd01_0 = pack_f32x8(h2f(x00->d), h2f(x10->d));
                    const __m512 vd01_1 = pack_f32x8(h2f(x01->d), h2f(x11->d));
                    const __m512 vd23_0 = pack_f32x8(h2f(x20->d), h2f(x30->d));
                    const __m512 vd23_1 = pack_f32x8(h2f(x21->d), h2f(x31->d));
                    const __m512i aw0 = _mm512_abs_epi8(wq0);
                    const __mmask64 neg0 = _mm512_movepi8_mask(wq0);
                    const __m512i aw1 = _mm512_abs_epi8(wq1);
                    const __mmask64 neg1 = _mm512_movepi8_mask(wq1);
                    const __m512i aw2 = _mm512_abs_epi8(wq2);
                    const __mmask64 neg2 = _mm512_movepi8_mask(wq2);
                    const __m512i aw3 = _mm512_abs_epi8(wq3);
                    const __mmask64 neg3 = _mm512_movepi8_mask(wq3);
                    for (int t = 0; t < NT; ++t) {
                        const __m512i yv = pair_q8_0(&y[t][ib], &y[t][ib + 1]);
                        const __m512 vyd0 = _mm512_set1_ps(h2f(y[t][ib].d));
                        const __m512 vyd1 = _mm512_set1_ps(h2f(y[t][ib + 1].d));
                        const __m512i p0 = _mm512_dpbusd_epi32(zero, aw0, _mm512_mask_sub_epi8(yv, neg0, zero, yv));
                        const __m512i p1 = _mm512_dpbusd_epi32(zero, aw1, _mm512_mask_sub_epi8(yv, neg1, zero, yv));
                        const __m512i p2 = _mm512_dpbusd_epi32(zero, aw2, _mm512_mask_sub_epi8(yv, neg2, zero, yv));
                        const __m512i p3 = _mm512_dpbusd_epi32(zero, aw3, _mm512_mask_sub_epi8(yv, neg3, zero, yv));
                        const __m512 pf01_0 = _mm512_cvtepi32_ps(_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_castsi512_si256(p0)), _mm512_castsi512_si256(p1), 1));
                        const __m512 pf23_0 = _mm512_cvtepi32_ps(_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_castsi512_si256(p2)), _mm512_castsi512_si256(p3), 1));
                        const __m512 pf01_1 = _mm512_cvtepi32_ps(_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_extracti64x4_epi64(p0, 1)), _mm512_extracti64x4_epi64(p1, 1), 1));
                        const __m512 pf23_1 = _mm512_cvtepi32_ps(_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_extracti64x4_epi64(p2, 1)), _mm512_extracti64x4_epi64(p3, 1), 1));
                        acc01[t] = _mm512_fmadd_ps(_mm512_mul_ps(vd01_0, vyd0), pf01_0, acc01[t]);
                        acc23[t] = _mm512_fmadd_ps(_mm512_mul_ps(vd23_0, vyd0), pf23_0, acc23[t]);
                        acc01[t] = _mm512_fmadd_ps(_mm512_mul_ps(vd01_1, vyd1), pf01_1, acc01[t]);
                        acc23[t] = _mm512_fmadd_ps(_mm512_mul_ps(vd23_1, vyd1), pf23_1, acc23[t]);
                    }
                }
                if (ib < nb) {
                    const uint8_t* b00 = row0 + (size_t) ib * kBlk;
                    const uint8_t* b10 = row1 + (size_t) ib * kBlk;
                    const uint8_t* b20 = row2 + (size_t) ib * kBlk;
                    const uint8_t* b30 = row3 + (size_t) ib * kBlk;
                    const __m256i wq0 = q50_weights((const block_q5_0*) b00);
                    const __m256i wq1 = q50_weights((const block_q5_0*) b10);
                    const __m256i wq2 = q50_weights((const block_q5_0*) b20);
                    const __m256i wq3 = q50_weights((const block_q5_0*) b30);
                    const __m512 vd01 = pack_f32x8(h2f(((const block_q5_0*) b00)->d), h2f(((const block_q5_0*) b10)->d));
                    const __m512 vd23 = pack_f32x8(h2f(((const block_q5_0*) b20)->d), h2f(((const block_q5_0*) b30)->d));
                    const __m256i aw0 = _mm256_abs_epi8(wq0);
                    const __m256i aw1 = _mm256_abs_epi8(wq1);
                    const __m256i aw2 = _mm256_abs_epi8(wq2);
                    const __m256i aw3 = _mm256_abs_epi8(wq3);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                        const __m512 vyd0 = _mm512_set1_ps(h2f(y[t][ib].d));
                        const __m256i p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw0, _mm256_sign_epi8(yv, wq0));
                        const __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw1, _mm256_sign_epi8(yv, wq1));
                        const __m256i p2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw2, _mm256_sign_epi8(yv, wq2));
                        const __m256i p3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw3, _mm256_sign_epi8(yv, wq3));
                        acc01[t] = _mm512_fmadd_ps(_mm512_mul_ps(vd01, vyd0), _mm512_cvtepi32_ps(_mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1)), acc01[t]);
                        acc23[t] = _mm512_fmadd_ps(_mm512_mul_ps(vd23, vyd0), _mm512_cvtepi32_ps(_mm512_inserti64x4(_mm512_castsi256_si512(p2), p3, 1)), acc23[t]);
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    out[t][r]     = hsum8_ggml(_mm512_castps512_ps256(acc01[t]));
                    out[t][r + 1] = hsum8_ggml(_mm512_extractf32x8_ps(acc01[t], 1));
                    out[t][r + 2] = hsum8_ggml(_mm512_castps512_ps256(acc23[t]));
                    out[t][r + 3] = hsum8_ggml(_mm512_extractf32x8_ps(acc23[t], 1));
                }
            }
        }
        if constexpr (NT <= 3) {
            for (; r + 1 < rt1; r += 2) {
                if (l2_tile && r + 2 < rt1) iq_prefetch_2lines(w + (size_t) (r + 2) * row_bytes, nta);
                const uint8_t* row0 = w + (size_t) r * row_bytes;
                const uint8_t* row1 = row0 + row_bytes;
                __m512 acc01[NT];
                for (int t = 0; t < NT; ++t) acc01[t] = _mm512_setzero_ps();
                int ib = 0;
                for (; ib + 1 < nb; ib += 2) {
                    const uint8_t* b00 = row0 + (size_t) ib * kBlk;
                    const uint8_t* b10 = row1 + (size_t) ib * kBlk;
                    if (pf > 0) {
                        iq_prefetch_2lines(b00 + (size_t) pf, nta);
                        iq_prefetch_2lines(b10 + (size_t) pf, nta);
                    }
                    const auto* x00 = (const block_q5_0*) b00;
                    const auto* x01 = (const block_q5_0*) (b00 + kBlk);
                    const auto* x10 = (const block_q5_0*) b10;
                    const auto* x11 = (const block_q5_0*) (b10 + kBlk);
                    const __m512i wq0 = q50_weights_pair(x00, x01);
                    const __m512i wq1 = q50_weights_pair(x10, x11);
                    const __m512 vd01_0 = pack_f32x8(h2f(x00->d), h2f(x10->d));
                    const __m512 vd01_1 = pack_f32x8(h2f(x01->d), h2f(x11->d));
                    const __m512i aw0 = _mm512_abs_epi8(wq0);
                    const __mmask64 neg0 = _mm512_movepi8_mask(wq0);
                    const __m512i aw1 = _mm512_abs_epi8(wq1);
                    const __mmask64 neg1 = _mm512_movepi8_mask(wq1);
                    for (int t = 0; t < NT; ++t) {
                        const __m512i yv = pair_q8_0(&y[t][ib], &y[t][ib + 1]);
                        const __m512 vyd0 = _mm512_set1_ps(h2f(y[t][ib].d));
                        const __m512 vyd1 = _mm512_set1_ps(h2f(y[t][ib + 1].d));
                        const __m512i p0 = _mm512_dpbusd_epi32(zero, aw0, _mm512_mask_sub_epi8(yv, neg0, zero, yv));
                        const __m512i p1 = _mm512_dpbusd_epi32(zero, aw1, _mm512_mask_sub_epi8(yv, neg1, zero, yv));
                        const __m512 pf01_0 = _mm512_cvtepi32_ps(_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_castsi512_si256(p0)), _mm512_castsi512_si256(p1), 1));
                        const __m512 pf01_1 = _mm512_cvtepi32_ps(_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_extracti64x4_epi64(p0, 1)), _mm512_extracti64x4_epi64(p1, 1), 1));
                        acc01[t] = _mm512_fmadd_ps(_mm512_mul_ps(vd01_0, vyd0), pf01_0, acc01[t]);
                        acc01[t] = _mm512_fmadd_ps(_mm512_mul_ps(vd01_1, vyd1), pf01_1, acc01[t]);
                    }
                }
                if (ib < nb) {
                    const uint8_t* b00 = row0 + (size_t) ib * kBlk;
                    const uint8_t* b10 = row1 + (size_t) ib * kBlk;
                    const __m256i wq0 = q50_weights((const block_q5_0*) b00);
                    const __m256i wq1 = q50_weights((const block_q5_0*) b10);
                    const __m512 vd01 = pack_f32x8(h2f(((const block_q5_0*) b00)->d), h2f(((const block_q5_0*) b10)->d));
                    const __m256i aw0 = _mm256_abs_epi8(wq0);
                    const __m256i aw1 = _mm256_abs_epi8(wq1);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                        const __m512 vyd0 = _mm512_set1_ps(h2f(y[t][ib].d));
                        const __m256i p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw0, _mm256_sign_epi8(yv, wq0));
                        const __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw1, _mm256_sign_epi8(yv, wq1));
                        acc01[t] = _mm512_fmadd_ps(_mm512_mul_ps(vd01, vyd0), _mm512_cvtepi32_ps(_mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1)), acc01[t]);
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    out[t][r]     = hsum8_ggml(_mm512_castps512_ps256(acc01[t]));
                    out[t][r + 1] = hsum8_ggml(_mm512_extractf32x8_ps(acc01[t], 1));
                }
            }
        }
        for (; r < rt1; ++r) {
            if (l2_tile && r + 1 < rt1) iq_prefetch_2lines(w + (size_t) (r + 1) * row_bytes, nta);
            const uint8_t* row = w + (size_t) r * row_bytes;
            __m256 acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
            int ib = 0;
            for (; ib + 1 < nb; ib += 2) {
                const uint8_t* b0 = row + (size_t) ib * kBlk;
                if (pf > 0) iq_prefetch_2lines(b0 + (size_t) pf, nta);
                const auto* x0 = (const block_q5_0*) b0;
                const auto* x1 = (const block_q5_0*) (b0 + kBlk);
                const __m512i wq = q50_weights_pair(x0, x1);
                const float d0 = h2f(x0->d), d1 = h2f(x1->d);
                const __m512i aw = _mm512_abs_epi8(wq);
                const __mmask64 neg = _mm512_movepi8_mask(wq);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = pair_q8_0(&y[t][ib], &y[t][ib + 1]);
                    const __m512i p = _mm512_dpbusd_epi32(zero, aw, _mm512_mask_sub_epi8(yv, neg, zero, yv));
                    const __m512 pf16 = _mm512_cvtepi32_ps(p);
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), _mm512_castps512_ps256(pf16), acc[t]);
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * h2f(y[t][ib + 1].d)), _mm512_extractf32x8_ps(pf16, 1), acc[t]);
                }
            }
            if (ib < nb) {
                const uint8_t* b0 = row + (size_t) ib * kBlk;
                const __m256i wq = q50_weights((const block_q5_0*) b0);
                const float d0 = h2f(((const block_q5_0*) b0)->d);
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                    const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_abs_epi8(wq), _mm256_sign_epi8(yv, wq));
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), _mm256_cvtepi32_ps(p), acc[t]);
                }
            }
            for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(acc[t]);
        }
    }
}

void qd_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1 || n <= 0 || !w || !hq || !out) return;
    if (nt > 4) {
        for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            qd_rows_nt(k, w, row_bytes, n, hq + t0, out + t0, r0, r1);
        }
        return;
    }
    const block_q8_0* y[4];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_0*) hq[t];
    switch (nt) {
        case 1: qd_rows<1>(w, row_bytes, n, y, out, r0, r1); break;
        case 2: qd_rows<2>(w, row_bytes, n, y, out, r0, r1); break;
        case 3: qd_rows<3>(w, row_bytes, n, y, out, r0, r1); break;
        default: qd_rows<4>(w, row_bytes, n, y, out, r0, r1); break;
    }
}

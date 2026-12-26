#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX512F__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

// src/kernels/ngram_dequant.inl - Zen 5 AVX-512F/F16C/AVX2 PLE row dequantizers and format table.
// Included directly by engine/src/kernels/ngram.cpp inside `namespace strata::kernels`.

namespace {
alignas(16) const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline float ple_f32_from_f16(uint16_t h) noexcept {
#if defined(__F16C__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return f32_from_f16(h);
#endif
}

inline void ple_prefetch_l1(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#else
    (void) p;
#endif
}
}  // namespace

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out160) {
    ple_prefetch_l1(row + 64);
#if defined(__AVX512F__) && defined(__AVX2__)
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kIq4Nl)));
    const __m256i mask256 = _mm256_set1_epi8(0x0F);
#elif defined(__AVX2__)
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kIq4Nl)));
    const __m256i mask256 = _mm256_set1_epi8(0x0F);
#elif defined(__AVX__)
    const __m128i table = _mm_load_si128(reinterpret_cast<const __m128i*>(kIq4Nl));
    const __m128i mask = _mm_set1_epi8(15);
#endif
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = ple_f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j (low nibble) and j+16 (high nibble), matching scalar multiply order.
#if defined(__AVX512F__) && defined(__AVX2__)
        const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i hi_codes = _mm_srli_epi16(codes, 4);
        const __m256i idx = _mm256_and_si256(
            _mm256_inserti128_si256(_mm256_castsi128_si256(codes), hi_codes, 1), mask256);
        const __m256i vals = _mm256_shuffle_epi8(lut256, idx);
        const __m512 scale = _mm512_set1_ps(d);
        const __m128i lo_i8 = _mm256_castsi256_si128(vals);
        const __m128i hi_i8 = _mm256_extracti128_si256(vals, 1);
        float* dst = out160 + b * 32;
        _mm512_storeu_ps(dst, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8))));
        _mm512_storeu_ps(dst + 16, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8))));
#elif defined(__AVX2__)
        const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i hi_codes = _mm_srli_epi16(codes, 4);
        const __m256i idx = _mm256_and_si256(
            _mm256_inserti128_si256(_mm256_castsi128_si256(codes), hi_codes, 1), mask256);
        const __m256i vals = _mm256_shuffle_epi8(lut256, idx);
        const __m256 scale = _mm256_set1_ps(d);
        const __m128i lo_i8 = _mm256_castsi256_si128(vals);
        const __m128i hi_i8 = _mm256_extracti128_si256(vals, 1);
        float* dst = out160 + b * 32;
        _mm256_storeu_ps(dst, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8))));
        _mm256_storeu_ps(dst + 8, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)))));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8))));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)))));
#elif defined(__AVX__)
        const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(codes, mask));
        __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(codes, 4), mask));
        const __m128 scale = _mm_set1_ps(d);
        for (int j = 0; j < 16; j += 4) {
            _mm_storeu_ps(out160 + b * 32 + j,
                          _mm_mul_ps(scale, _mm_cvtepi32_ps(_mm_cvtepi8_epi32(lo))));
            _mm_storeu_ps(out160 + b * 32 + j + 16,
                          _mm_mul_ps(scale, _mm_cvtepi32_ps(_mm_cvtepi8_epi32(hi))));
            lo = _mm_srli_si128(lo, 4);
            hi = _mm_srli_si128(hi, 4);
        }
#else
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out160[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
#endif
    }
}

namespace {
struct alignas(64) Fp8Table {
    float v[256];
    Fp8Table() {
        for (int x = 0; x < 256; ++x) {
            const int s = x >> 7, e = (x >> 3) & 15, m = x & 7;
            float f;
            if (e == 15 && m == 7) f = 0.0f;                     // NaN in e4m3fn; never in a real table, read as 0
            else if (e == 0) f = std::ldexp((float) m / 8.0f, -6);
            else f = std::ldexp(1.0f + (float) m / 8.0f, e - 7);
            v[x] = s ? -f : f;
        }
    }
};
const Fp8Table kFp8;
}  // namespace

void fp8_e4m3_dequant_row(const uint8_t* row, float scale, float* out160) {
    ple_prefetch_l1(row + 64);
    ple_prefetch_l1(row + 128);
#if defined(__AVX512F__)
    static_assert(PLE_HEAD_DIM % 16 == 0, "PLE_HEAD_DIM must be a multiple of 16");
    const __m512 vscale = _mm512_set1_ps(scale);
    for (int j = 0; j < PLE_HEAD_DIM; j += 16) {
        const __m128i u8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j));
        const __m512i idx = _mm512_cvtepu8_epi32(u8);
        const __m512 vals = _mm512_i32gather_ps(idx, kFp8.v, 4);
        _mm512_storeu_ps(out160 + j, _mm512_mul_ps(vals, vscale));
    }
#elif defined(__AVX2__)
    static_assert(PLE_HEAD_DIM % 8 == 0, "PLE_HEAD_DIM must be a multiple of 8");
    const __m256 vscale = _mm256_set1_ps(scale);
    for (int j = 0; j < PLE_HEAD_DIM; j += 8) {
        const __m128i u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + j));
        const __m256i idx = _mm256_cvtepu8_epi32(u8);
        const __m256 vals = _mm256_i32gather_ps(kFp8.v, idx, 4);
        _mm256_storeu_ps(out160 + j, _mm256_mul_ps(vals, vscale));
    }
#else
    for (int j = 0; j < PLE_HEAD_DIM; ++j) out160[j] = kFp8.v[row[j]] * scale;
#endif
}

void bf16_dequant_row(const uint8_t* row, float* out160) {
    // bfloat16 IS the top 16 bits of a float32, so widening is exact for every value, normal or not - no rounding,
    // no clamp, no scale.
#if defined(__AVX512F__)
    static_assert(PLE_HEAD_DIM % 32 == 0, "PLE_HEAD_DIM must be a multiple of 32");
    ple_prefetch_l1(row + 128);
    ple_prefetch_l1(row + 256);
    for (int j = 0; j < PLE_HEAD_DIM; j += 32) {
        const __m256i u16_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 2 * j));
        const __m256i u16_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 2 * j + 32));
        const __m512i u32_0 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16_0), 16);
        const __m512i u32_1 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16_1), 16);
        _mm512_storeu_ps(out160 + j, _mm512_castsi512_ps(u32_0));
        _mm512_storeu_ps(out160 + j + 16, _mm512_castsi512_ps(u32_1));
    }
#elif defined(__AVX2__)
    static_assert(PLE_HEAD_DIM % 8 == 0, "PLE_HEAD_DIM must be a multiple of 8");
    for (int j = 0; j < PLE_HEAD_DIM; j += 8) {
        const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 2 * j));
        const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
        _mm256_storeu_ps(out160 + j, _mm256_castsi256_ps(u32));
    }
#else
    for (int j = 0; j < PLE_HEAD_DIM; ++j) {
        const uint32_t bits = (uint32_t) row[2 * j] | ((uint32_t) row[2 * j + 1] << 8);
        const uint32_t wide = bits << 16;
        float v;
        std::memcpy(&v, &wide, sizeof v);
        out160[j] = v;
    }
#endif
}

// NVIDIA's FP4-Local table: a row of 160 values is 80 bytes of E2M1 codes (element 2i in the low nibble, 2i+1 in the
// high one) followed by 10 E4M3 block scales (one per 16 values, sign bit always 0); one F32 scales the whole table.
// value = e2m1(code) * e4m3(block scale) * table scale, exactly what vLLM's nvfp4 PLE lookup computes.
void nvfp4_row_dequant(const uint8_t* row, float scale, float* out160) {
    ple_prefetch_l1(row + 64);
#if defined(__AVX512F__)
    static_assert(PLE_HEAD_DIM % 16 == 0, "PLE_HEAD_DIM must be a multiple of 16");
    alignas(64) static const float kE2M1_16[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const __m512 lut = _mm512_load_ps(kE2M1_16);
    const __m512 vtable_scale = _mm512_set1_ps(scale);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const uint8_t* scales = row + (PLE_HEAD_DIM / 2);
    for (int b = 0; b < PLE_HEAD_DIM / 16; ++b) {
        const __m128i bytes8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + b * 8));
        const __m128i lo = _mm_and_si128(bytes8, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes8, 4), mask0f);
        const __m128i interleaved = _mm_unpacklo_epi8(lo, hi);
        const __m512i codes16 = _mm512_cvtepu8_epi32(interleaved);
        const __m512 vals = _mm512_permutexvar_ps(codes16, lut);
        const __m512 vs = _mm512_set1_ps(kFp8.v[scales[b]]);
        // Preserve exact scalar multiply association: ((code & 8 ? -v : v) * s) * scale
        _mm512_storeu_ps(out160 + b * 16, _mm512_mul_ps(_mm512_mul_ps(vals, vs), vtable_scale));
    }
#else
    static const float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int j = 0; j < PLE_HEAD_DIM; ++j) {
        const uint8_t byte = row[j >> 1];
        const uint8_t code = (j & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 15);
        const float v = kE2M1[code & 7];
        const float s = kFp8.v[row[PLE_HEAD_DIM / 2 + (j >> 4)]];
        out160[j] = ((code & 8) ? -v : v) * s * scale;
    }
#endif
}

// ---------------------------------------------------------------------------------------------------
// THE FORMAT TABLE (see PleFormatInfo). One entry per table type; the block formats decode 5 blocks of 32.
namespace {
template <void (*Block)(const uint8_t*, float*), int BlockBytes>
void dequant_blocks(const uint8_t* row, float /*scale*/, float* out160) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) Block(row + (size_t) b * BlockBytes, out160 + b * 32);
}
void dequant_iq4_nl(const uint8_t* row, float, float* out160) { iq4nl_dequant_row(row, out160); }
void dequant_fp8(const uint8_t* row, float scale, float* out160) { fp8_e4m3_dequant_row(row, scale, out160); }
void dequant_bf16(const uint8_t* row, float, float* out160) { bf16_dequant_row(row, out160); }
void dequant_nvfp4(const uint8_t* row, float scale, float* out160) { nvfp4_row_dequant(row, scale, out160); }

void dequant_q4_0_row(const uint8_t* row, float /*scale*/, float* out160) {
#if defined(__AVX512F__)
    ple_prefetch_l1(row + 64);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bias8 = _mm512_set1_epi32(8);
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const __m512 vd = _mm512_set1_ps(ple_f32_from_f16(dbits));
        const __m128i q_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m512i q32 = _mm512_cvtepu8_epi32(q_bytes);
        const __m512i lo = _mm512_sub_epi32(_mm512_and_si512(q32, mask0f), bias8);
        const __m512i hi = _mm512_sub_epi32(_mm512_srli_epi32(q32, 4), bias8);
        float* dst = out160 + b * 32;
        _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_cvtepi32_ps(lo), vd));
        _mm512_storeu_ps(dst + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(hi), vd));
    }
#else
    dequant_blocks<strata::dequantize_q4_0, 18>(row, 1.0f, out160);
#endif
}

void dequant_q5_0_row(const uint8_t* row, float /*scale*/, float* out160) {
#if defined(__AVX512F__)
    ple_prefetch_l1(row + 64);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bit4 = _mm512_set1_epi32(16);
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 22;
        uint16_t dbits;
        uint32_t h;
        std::memcpy(&dbits, blk, 2);
        std::memcpy(&h, blk + 2, 4);
        const __m512 vd = _mm512_set1_ps(ple_f32_from_f16(dbits));
        const __m128i q_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
        const __m512i q32 = _mm512_cvtepu8_epi32(q_bytes);
        const __m512i lo4 = _mm512_and_si512(q32, mask0f);
        const __m512i hi4 = _mm512_srli_epi32(q32, 4);
        const __m512i x_lo = _mm512_sub_epi32(_mm512_mask_or_epi32(lo4, static_cast<__mmask16>(h & 0xFFFFu), lo4, bit4), bit4);
        const __m512i x_hi = _mm512_sub_epi32(_mm512_mask_or_epi32(hi4, static_cast<__mmask16>(h >> 16), hi4, bit4), bit4);
        float* dst = out160 + b * 32;
        _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_cvtepi32_ps(x_lo), vd));
        _mm512_storeu_ps(dst + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(x_hi), vd));
    }
#else
    dequant_blocks<strata::dequantize_q5_0, 22>(row, 1.0f, out160);
#endif
}

void dequant_q8_0_row(const uint8_t* row, float /*scale*/, float* out160) {
#if defined(__AVX512F__)
    ple_prefetch_l1(row + 64);
    ple_prefetch_l1(row + 128);
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 34;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const __m512 vd = _mm512_set1_ps(ple_f32_from_f16(dbits));
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
        float* dst = out160 + b * 32;
        _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vd));
        _mm512_storeu_ps(dst + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vd));
    }
#else
    dequant_blocks<strata::dequantize_q8_0, 34>(row, 1.0f, out160);
#endif
}

// Wave 22 (default ON on AVX2/AVX-512F; override via STRATA_PLE_Q5_1_SIMD=0, bit-exact): AVX-512F / AVX2 Q5_1 PLE dequant.
void q5_1_dequant_row_simd(const uint8_t* row, float* out160) {
    ple_prefetch_l1(row + 64);
#if defined(__AVX512F__)
    const __m512i mask_nibble = _mm512_set1_epi32(0x0F);
    const __m512i bit4 = _mm512_set1_epi32(16);
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 24;
        uint16_t dbits, mbits;
        uint32_t h;
        std::memcpy(&dbits, blk, 2);
        std::memcpy(&mbits, blk + 2, 2);
        std::memcpy(&h, blk + 4, 4);
        const __m512 vd = _mm512_set1_ps(ple_f32_from_f16(dbits));
        const __m512 vm = _mm512_set1_ps(ple_f32_from_f16(mbits));
        const __m128i q_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
        const __m512i q32 = _mm512_cvtepu8_epi32(q_bytes);
        const __m512i lo4 = _mm512_and_si512(q32, mask_nibble);
        const __m512i hi4 = _mm512_srli_epi32(q32, 4);
        const __m512i x_lo = _mm512_mask_or_epi32(lo4, static_cast<__mmask16>(h & 0xFFFFu), lo4, bit4);
        const __m512i x_hi = _mm512_mask_or_epi32(hi4, static_cast<__mmask16>(h >> 16), hi4, bit4);
        float* dst = out160 + b * 32;
        _mm512_storeu_ps(dst, _mm512_fmadd_ps(_mm512_cvtepi32_ps(x_lo), vd, vm));
        _mm512_storeu_ps(dst + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(x_hi), vd, vm));
    }
#elif defined(__AVX2__)
    const __m256i mask_nibble = _mm256_set1_epi32(0x0F);
    const __m256i bit_pos = _mm256_setr_epi32(1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 1 << 6, 1 << 7);
    const __m256i bit4 = _mm256_set1_epi32(16);
    const __m256i zero = _mm256_setzero_si256();
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 24;
        uint16_t dbits, mbits;
        uint32_t h;
        std::memcpy(&dbits, blk, 2);
        std::memcpy(&mbits, blk + 2, 2);
        std::memcpy(&h, blk + 4, 4);
        const __m256 vd = _mm256_set1_ps(ple_f32_from_f16(dbits));
        const __m256 vm = _mm256_set1_ps(ple_f32_from_f16(mbits));
        const __m128i q_lo8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
        const __m128i q_hi8 = _mm_srli_si128(q_lo8, 8);
        const __m256i q0 = _mm256_cvtepu8_epi32(q_lo8);
        const __m256i q1 = _mm256_cvtepu8_epi32(q_hi8);
        auto emit8 = [&](const __m256i nib, uint32_t hb, float* dst) {
            const __m256i eq0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>(hb)), bit_pos), zero);
            const __m256i x = _mm256_or_si256(nib, _mm256_andnot_si256(eq0, bit4));
            _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(x), vd), vm));
        };
        float* dst = out160 + b * 32;
        emit8(_mm256_and_si256(q0, mask_nibble), h & 0xFFu, dst);
        emit8(_mm256_and_si256(q1, mask_nibble), (h >> 8) & 0xFFu, dst + 8);
        emit8(_mm256_srli_epi32(q0, 4), (h >> 16) & 0xFFu, dst + 16);
        emit8(_mm256_srli_epi32(q1, 4), (h >> 24) & 0xFFu, dst + 24);
    }
#else
    dequant_blocks<strata::dequantize_q5_1, 24>(row, 1.0f, out160);
#endif
}

void dequant_q5_1(const uint8_t* row, float scale, float* out160) {
    static const bool kSimdOn = []() noexcept {
        if (const char* v = std::getenv("STRATA_PLE_Q5_1_SIMD"); v != nullptr && v[0] != '\0') {
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            return (end != v && parsed != 0);
        }
#if defined(__AVX512F__) || defined(__AVX2__)
        return true;
#else
        return false;
#endif
    }();
    if (kSimdOn && scale == 1.0f) {
        q5_1_dequant_row_simd(row, out160);
        return;
    }
    dequant_blocks<strata::dequantize_q5_1, 24>(row, scale, out160);
    if (scale != 1.0f) {
        for (int j = 0; j < PLE_HEAD_DIM; ++j) out160[j] *= scale;
    }
}

const PleFormatInfo kPleFormats[] = {
    {PleFormat::IQ4_NL, "IQ4_NL", "IQ4_NL", PLE_ROW_BYTES, false, dequant_iq4_nl},
    {PleFormat::Q5_0, "Q5_0", "Q5_0", (PLE_HEAD_DIM / 32) * 22, false, dequant_q5_0_row},
    {PleFormat::F8_E4M3, "F8_E4M3", "I8", PLE_ROW_BYTES_FP8, true, dequant_fp8},
    // Ordinary GGUFs ship the table in other types: Unsloth's UD-Q6_K_XL and Swift-1.5 Q4_K_L as Q8_0, a Q5_K_M finetune as Q5_1
    {PleFormat::Q5_1, "Q5_1", "Q5_1", PLE_ROW_BYTES_Q5_1, false, dequant_q5_1},
    {PleFormat::Q8_0, "Q8_0", "Q8_0", PLE_ROW_BYTES_Q8_0, false, dequant_q8_0_row},
    // Q4_0 (plain llama-quantize Q4_0 files, #599): 90-byte rows like IQ4_NL (18-byte blocks), a linear 4-bit grid
    {PleFormat::Q4_0, "Q4_0", "Q4_0", PLE_ROW_BYTES, false, dequant_q4_0_row},
    // BF16 (#586): the checkpoint's own table at full precision, 320-byte rows; self-describing, so no scale and no
    // metadata to trust (tools/ple_fp8_pack.py writes the FP8 form of the same table)
    {PleFormat::BF16, "BF16", "BF16", PLE_ROW_BYTES_BF16, false, dequant_bf16},
    // NVFP4 x16 (NVIDIA's Qwen3.8-Flash-Next-FP4-Local, tools/nvfp4_local_pack.py ple): 90-byte rows, I8 bytes marked
    // strata.ple.format = nvfp4x16 with strata.ple.scale. The tensor is [90, rows]: ne0 is the row's byte count.
    {PleFormat::NVFP4, "NVFP4", "I8", PLE_ROW_BYTES_NVFP4, true, dequant_nvfp4},
};
constexpr int kPleFormatCount = (int) (sizeof kPleFormats / sizeof kPleFormats[0]);
}  // namespace

#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX512F__)
#pragma GCC diagnostic pop
#endif

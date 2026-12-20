// engine/src/ngram/zen5_avx512_table_lookup.hpp
// @strata-tier: A
// @strata-lane: L7
//
// Lane 7 (Tier A): Zen 5 AVX-512 Universal RAM Table / PLE-Engram DMA Pipeline
// Target: AMD Ryzen 7 9700X (Zen 5, full-width 512-bit AVX-512F/BW/VL/VBMI, 32 GB DDR5-5600)
//         + AMD Radeon RX 7800 XT (PAL_DISABLE_SDMA=1 -> CP-DMA 16 GB/s, Windows 11 Large Pages, strict 0-SSD)
//
// Reusable across Qwen4 PLE (16 heads x 160 dim, IQ4_NL/Q4_0/Q5_0/Q5_1/Q8_0/F8_E4M3/BF16),
// DeepSeek Engram / Hy4-Flash Engram (per-row f32 scale + int8/fp8 payload, arbitrary head count & dim),
// and any future RAM-resident conditional-memory table.
//
// Opt-in runtime toggle (default OFF):
//   STRATA_ZEN5_AVX512_TABLE=1           Enable AVX-512 direct-from-RAM gather + dequant pipeline
//   STRATA_ZEN5_TABLE_LARGE_PAGES=1      Try 2 MiB MEM_LARGE_PAGES (Win11) / MADV_HUGEPAGE (Linux) with safe fallback
//   STRATA_ZEN5_TABLE_PREFETCH_AHEAD=16  Software prefetch lookahead in rows (clamped 1..64, default 16)
//
// Numerical invariant: 0-ULP bit-exact IEEE-754 FP32 parity against scalar reference (Delta-KLD == 0.0).
// Specifically: Q5_1 uses separate multiply + add (no FMA contraction), FP16->FP32 matches IEEE-754
// bit-for-bit, and OOB rows zero-fill identically to PleTable / PleReader.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  if defined(_MSC_VER)
#    include <intrin.h>
#  endif
#elif defined(__linux__)
#  include <sys/mman.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  define STRATA_ZEN5_X86 1
#  include <immintrin.h>
#  if !defined(_MSC_VER)
#    include <cpuid.h>
#  endif
#else
#  define STRATA_ZEN5_X86 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define STRATA_ZEN5_AVX512_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,f16c")))
#  define STRATA_ZEN5_NOINLINE __attribute__((noinline))
#else
#  define STRATA_ZEN5_AVX512_TARGET
#  define STRATA_ZEN5_NOINLINE
#endif

namespace strata::ngram::zen5 {

// -----------------------------------------------------------------------------
// 1. Runtime Opt-in Env Flags (Default OFF) & CPUID AVX-512 Feature Detection
// -----------------------------------------------------------------------------

inline bool env_is_one(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline size_t env_prefetch_ahead(size_t dflt = 16u) noexcept {
    const char* v = std::getenv("STRATA_ZEN5_TABLE_PREFETCH_AHEAD");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return dflt;
    errno = 0;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || n == 0u) return dflt;
    return static_cast<size_t>((std::min<unsigned long long>)(n, 64ull));
}

inline bool zen5_avx512_table_env_enabled() noexcept {
    return env_is_one("STRATA_ZEN5_AVX512_TABLE");
}

inline bool zen5_large_pages_env_enabled() noexcept {
    return env_is_one("STRATA_ZEN5_TABLE_LARGE_PAGES");
}

struct CpuAvx512Caps {
    bool osxsave     = false;
    bool avx512f     = false;
    bool avx512bw    = false;
    bool avx512vl    = false;
    bool avx512vbmi  = false;
    bool avx512vbmi2 = false;
    bool avx512vnni  = false;
    bool bmi2        = false;
    bool f16c        = false;
    bool ready() const noexcept { return osxsave && avx512f && avx512bw && avx512vl && f16c; }
};

inline CpuAvx512Caps detect_cpu_avx512_caps() noexcept {
    CpuAvx512Caps caps{};
#if STRATA_ZEN5_X86
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
#  if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    const uint32_t max_leaf = static_cast<uint32_t>(info[0]);
    if (max_leaf < 7u) return caps;
    __cpuid(info, 1);
    ecx = static_cast<uint32_t>(info[2]);
    const bool has_osxsave = (ecx & (1u << 27)) != 0u;
    const bool has_f16c    = (ecx & (1u << 29)) != 0u;
    if (!has_osxsave) return caps;
    const uint64_t xcr0 = _xgetbv(0);
    // XCR0 bits: [1]=XMM, [2]=YMM, [5]=opmask, [6]=ZMM_Hi256, [7]=Hi16_ZMM
    const bool os_zmm = (xcr0 & 0xE6ull) == 0xE6ull;
    if (!os_zmm) return caps;
    __cpuidex(info, 7, 0);
    ebx = static_cast<uint32_t>(info[1]);
    ecx = static_cast<uint32_t>(info[2]);
#  else
    const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
    if (max_leaf < 7u) return caps;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool has_osxsave = (ecx & (1u << 27)) != 0u;
    const bool has_f16c    = (ecx & (1u << 29)) != 0u;
    if (!has_osxsave) return caps;
    uint32_t xlo = 0, xhi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    const uint64_t xcr0 = (static_cast<uint64_t>(xhi) << 32) | xlo;
    const bool os_zmm = (xcr0 & 0xE6ull) == 0xE6ull;
    if (!os_zmm) return caps;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
#  endif
    caps.osxsave     = true;
    caps.f16c        = has_f16c;
    caps.bmi2        = (ebx & (1u << 8))  != 0u;
    caps.avx512f     = (ebx & (1u << 16)) != 0u;
    caps.avx512bw    = (ebx & (1u << 30)) != 0u;
    caps.avx512vl    = (ebx & (1u << 31)) != 0u;
    caps.avx512vbmi  = (ecx & (1u << 1))  != 0u;
    caps.avx512vbmi2 = (ecx & (1u << 6))  != 0u;
    caps.avx512vnni  = (ecx & (1u << 11)) != 0u;
#endif
    return caps;
}

inline bool cpu_supports_zen5_avx512() noexcept {
    static const bool supported = detect_cpu_avx512_caps().ready();
    return supported;
}

inline bool zen5_avx512_pipeline_active() noexcept {
    return zen5_avx512_table_env_enabled() && cpu_supports_zen5_avx512();
}

// -----------------------------------------------------------------------------
// 2. Universal Table Format Descriptor (PLE, Engram, Future Conditional Memory)
// -----------------------------------------------------------------------------

enum class TableFormat : uint8_t {
    IQ4_NL        = 0,  // 18 B / 32 elems (split-half nibbles, ggml kvalues_iq4nl)
    Q4_0          = 1,  // 18 B / 32 elems (split-half nibbles, (q - 8) * d)
    Q5_0          = 2,  // 22 B / 32 elems (fp16 d + 4 B qh + 16 B qs, (x - 16) * d)
    Q5_1          = 3,  // 24 B / 32 elems (fp16 d + fp16 m + 4 B qh + 16 B qs, x * d + m)
    Q8_0          = 4,  // 34 B / 32 elems (fp16 d + 32 x int8)
    F8_E4M3       = 5,  // 1 B / elem * table_scale (e4m3fn)
    ENGRAM_I8_F32 = 6,  // 4 B f32 row scale + dim x int8 (Hy4-Flash / DeepSeek Engram style)
    BF16          = 7   // 2 B / elem (u16 << 16)
};

struct TableDesc {
    const uint8_t* base        = nullptr;  // RAM-resident table base (strict 0-SSD)
    uint64_t       n_rows      = 0;        // total valid rows in table
    uint32_t       row_dim     = 160;      // elements per row (160 for Qwen4 PLE, 96 for Hy4 Engram, etc.)
    uint32_t       row_bytes   = 90;       // stride in bytes between consecutive rows
    TableFormat    format      = TableFormat::IQ4_NL;
    float          table_scale = 1.0f;     // used by F8_E4M3 (and optional post-scale for others if != 1.0f)
};

inline constexpr uint64_t min_row_bytes_for_format(TableFormat fmt, uint32_t dim) noexcept {
    switch (fmt) {
        case TableFormat::IQ4_NL:        return static_cast<uint64_t>(dim / 32u) * 18u;
        case TableFormat::Q4_0:          return static_cast<uint64_t>(dim / 32u) * 18u;
        case TableFormat::Q5_0:          return static_cast<uint64_t>(dim / 32u) * 22u;
        case TableFormat::Q5_1:          return static_cast<uint64_t>(dim / 32u) * 24u;
        case TableFormat::Q8_0:          return static_cast<uint64_t>(dim / 32u) * 34u;
        case TableFormat::F8_E4M3:       return static_cast<uint64_t>(dim);
        case TableFormat::ENGRAM_I8_F32: return static_cast<uint64_t>(dim) + 4u;
        case TableFormat::BF16:          return static_cast<uint64_t>(dim) * 2u;
    }
    return 0u;
}

// Exact ggml IQ4_NL codebook (matches strata::kvalues_iq4nl / kIq4Nl verbatim).
alignas(64) inline constexpr int8_t kIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Exact IEEE-754 FP16 -> FP32 (matches strata::fp16_to_fp32 bit-for-bit, including subnormals & signed zero).
inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0u) {
        if (man == 0u) {
            f = sign << 31;
        } else {
            exp = 127u - 15u + 1u;
            while ((man & 0x400u) == 0u) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        f = (sign << 31) | 0x7F800000u | (man ? ((man << 13) | 0x00400000u) : 0u);
    } else {
        f = (sign << 31) | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t load_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float load_f32_le(const uint8_t* p) noexcept {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline const std::array<float, 256>& fp8_e4m3_lut() noexcept {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> t{};
        for (int x = 0; x < 256; ++x) {
            const int s = x >> 7;
            const int e = (x >> 3) & 15;
            const int m = x & 7;
            float f = 0.0f;
            if (e == 15 && m == 7) {
                f = 0.0f;  // e4m3fn NaN guard (matches strata::kernels::kFp8)
            } else if (e == 0) {
                f = std::ldexp(static_cast<float>(m) / 8.0f, -6);
            } else {
                f = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
            }
            t[static_cast<size_t>(x)] = s ? -f : f;
        }
        return t;
    }();
    return lut;
}

// -----------------------------------------------------------------------------
// 3. Portable Scalar Reference Decoders (Ground Truth for Delta-KLD == 0.0)
// -----------------------------------------------------------------------------

inline void dequant_row_scalar(const uint8_t* row, uint32_t dim, TableFormat fmt, float table_scale, float* out) noexcept {
    if (row == nullptr || out == nullptr || dim == 0u) return;
    switch (fmt) {
        case TableFormat::IQ4_NL: {
            const uint32_t nb = dim / 32u;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                const float d = fp16_bits_to_f32(load_u16_le(blk));
                const uint8_t* qs = blk + 2;
                float* dst = out + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    dst[j]       = d * static_cast<float>(kIq4NlLut[qs[j] & 0x0Fu]);
                    dst[j + 16u] = d * static_cast<float>(kIq4NlLut[qs[j] >> 4]);
                }
            }
            break;
        }
        case TableFormat::Q4_0: {
            const uint32_t nb = dim / 32u;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                const float d = fp16_bits_to_f32(load_u16_le(blk));
                const uint8_t* qs = blk + 2;
                float* dst = out + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    dst[j]       = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
                    dst[j + 16u] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
                }
            }
            break;
        }
        case TableFormat::Q5_0: {
            const uint32_t nb = dim / 32u;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * 22u;
                const float d = fp16_bits_to_f32(load_u16_le(blk));
                const uint32_t h = load_u32_le(blk + 2);
                const uint8_t* qs = blk + 6;
                float* dst = out + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((h >> j) & 1u) << 4);
                    const int x1 = static_cast<int>(qs[j] >> 4)    | static_cast<int>(((h >> (j + 16u)) & 1u) << 4);
                    dst[j]       = static_cast<float>(x0 - 16) * d;
                    dst[j + 16u] = static_cast<float>(x1 - 16) * d;
                }
            }
            break;
        }
        case TableFormat::Q5_1: {
            const uint32_t nb = dim / 32u;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * 24u;
                const float d = fp16_bits_to_f32(load_u16_le(blk));
                const float m = fp16_bits_to_f32(load_u16_le(blk + 2));
                const uint32_t h = load_u32_le(blk + 4);
                const uint8_t* qs = blk + 8;
                float* dst = out + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((h >> j) & 1u) << 4);
                    const int x1 = static_cast<int>(qs[j] >> 4)    | static_cast<int>(((h >> (j + 16u)) & 1u) << 4);
                    dst[j]       = static_cast<float>(x0) * d + m;
                    dst[j + 16u] = static_cast<float>(x1) * d + m;
                }
            }
            break;
        }
        case TableFormat::Q8_0: {
            const uint32_t nb = dim / 32u;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * 34u;
                const float d = fp16_bits_to_f32(load_u16_le(blk));
                const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float* dst = out + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0; j < 32u; ++j) {
                    dst[j] = static_cast<float>(qs[j]) * d;
                }
            }
            break;
        }
        case TableFormat::F8_E4M3: {
            const auto& lut = fp8_e4m3_lut();
            for (uint32_t j = 0; j < dim; ++j) {
                out[j] = lut[row[j]] * table_scale;
            }
            break;
        }
        case TableFormat::ENGRAM_I8_F32: {
            const float s = load_f32_le(row);
            const auto* q = reinterpret_cast<const int8_t*>(row + 4);
            for (uint32_t j = 0; j < dim; ++j) {
                out[j] = static_cast<float>(q[j]) * s;
            }
            break;
        }
        case TableFormat::BF16: {
            for (uint32_t j = 0; j < dim; ++j) {
                const uint32_t wide = static_cast<uint32_t>(load_u16_le(row + static_cast<size_t>(j) * 2u)) << 16;
                std::memcpy(out + j, &wide, sizeof(float));
            }
            break;
        }
    }
    if (fmt == TableFormat::IQ4_NL || fmt == TableFormat::Q4_0 || fmt == TableFormat::Q5_0 ||
        fmt == TableFormat::Q5_1 || fmt == TableFormat::Q8_0) {
        const uint32_t done = (dim / 32u) * 32u;
        for (uint32_t j = done; j < dim; ++j) out[j] = 0.0f;
    }
    if (fmt != TableFormat::F8_E4M3 && fmt != TableFormat::ENGRAM_I8_F32 && table_scale != 1.0f) {
        for (uint32_t j = 0; j < dim; ++j) out[j] *= table_scale;
    }
}

// -----------------------------------------------------------------------------
// 4. Zen 5 AVX-512 Bit-Exact Row Decoders (Runtime-Guarded)
// -----------------------------------------------------------------------------

#if STRATA_ZEN5_X86
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

// Hardware F16C single-instruction FP16->FP32 (VCVTPH2PS): IEEE-754 bit-exact parity with fp16_bits_to_f32.
STRATA_ZEN5_AVX512_TARGET
inline float fp16_bits_to_f32_f16c(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

STRATA_ZEN5_AVX512_TARGET
inline void dequant_row_iq4nl_avx512(const uint8_t* __restrict row, uint32_t dim, float* __restrict out) noexcept {
    const __m128i lut128   = _mm_load_si128(reinterpret_cast<const __m128i*>(kIq4NlLut));
    const __m128i mask_nib = _mm_set1_epi8(0x0F);
    const uint32_t nb = dim / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 18u;
        const __m512 vd = _mm512_set1_ps(fp16_bits_to_f32_f16c(load_u16_le(blk)));
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i lo_idx = _mm_and_si128(qs, mask_nib);
        const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(qs, 4), mask_nib);
        // PSHUFB maps 16 x 4-bit indices -> 16 x int8 codebook values in 1 cycle on Zen 5
        const __m128i lo_i8 = _mm_shuffle_epi8(lut128, lo_idx);
        const __m128i hi_i8 = _mm_shuffle_epi8(lut128, hi_idx);
        const __m512 lo_f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
        const __m512 hi_f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
        float* dst = out + static_cast<size_t>(b) * 32u;
        _mm512_storeu_ps(dst,      _mm512_mul_ps(vd, lo_f));
        _mm512_storeu_ps(dst + 16, _mm512_mul_ps(vd, hi_f));
    }
}

STRATA_ZEN5_AVX512_TARGET
inline void dequant_row_q4_0_avx512(const uint8_t* __restrict row, uint32_t dim, float* __restrict out) noexcept {
    const __m512i mask_nib = _mm512_set1_epi32(0x0F);
    const __m512i eight    = _mm512_set1_epi32(8);
    const uint32_t nb = dim / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 18u;
        const __m512 vd = _mm512_set1_ps(fp16_bits_to_f32_f16c(load_u16_le(blk)));
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m512i q32 = _mm512_cvtepu8_epi32(qs);
        const __m512i lo = _mm512_sub_epi32(_mm512_and_si512(q32, mask_nib), eight);
        const __m512i hi = _mm512_sub_epi32(_mm512_srli_epi32(q32, 4), eight);
        float* dst = out + static_cast<size_t>(b) * 32u;
        _mm512_storeu_ps(dst,      _mm512_mul_ps(_mm512_cvtepi32_ps(lo), vd));
        _mm512_storeu_ps(dst + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(hi), vd));
    }
}

STRATA_ZEN5_AVX512_TARGET
inline void dequant_row_q5_0_avx512(const uint8_t* __restrict row, uint32_t dim, float* __restrict out) noexcept {
    const __m512i mask_nib = _mm512_set1_epi32(0x0F);
    const __m512i bit4     = _mm512_set1_epi32(16);
    const uint32_t nb = dim / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 22u;
        const __m512 vd = _mm512_set1_ps(fp16_bits_to_f32_f16c(load_u16_le(blk)));
        const uint32_t h = load_u32_le(blk + 2);
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
        const __m512i q32 = _mm512_cvtepu8_epi32(qs);
        const __m512i lo4 = _mm512_and_si512(q32, mask_nib);
        const __m512i hi4 = _mm512_srli_epi32(q32, 4);
        const __m512i xlo = _mm512_mask_sub_epi32(lo4, static_cast<__mmask16>(~(h & 0xFFFFu)), lo4, bit4);
        const __m512i xhi = _mm512_mask_sub_epi32(hi4, static_cast<__mmask16>(~(h >> 16)),      hi4, bit4);
        float* dst = out + static_cast<size_t>(b) * 32u;
        _mm512_storeu_ps(dst,      _mm512_mul_ps(_mm512_cvtepi32_ps(xlo), vd));
        _mm512_storeu_ps(dst + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(xhi), vd));
    }
}

STRATA_ZEN5_AVX512_TARGET
inline void dequant_row_q5_1_avx512(const uint8_t* __restrict row, uint32_t dim, float* __restrict out) noexcept {
    const __m512i mask_nib = _mm512_set1_epi32(0x0F);
    const __m512i bit4     = _mm512_set1_epi32(16);
    const uint32_t nb = dim / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 24u;
        const __m512 vd = _mm512_set1_ps(fp16_bits_to_f32_f16c(load_u16_le(blk)));
        const __m512 vm = _mm512_set1_ps(fp16_bits_to_f32_f16c(load_u16_le(blk + 2)));
        const uint32_t h = load_u32_le(blk + 4);
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
        const __m512i q32 = _mm512_cvtepu8_epi32(qs);
        const __m512i lo4 = _mm512_and_si512(q32, mask_nib);
        const __m512i hi4 = _mm512_srli_epi32(q32, 4);
        const __m512i xlo = _mm512_mask_or_epi32(lo4, static_cast<__mmask16>(h & 0xFFFFu), lo4, bit4);
        const __m512i xhi = _mm512_mask_or_epi32(hi4, static_cast<__mmask16>(h >> 16),      hi4, bit4);
        float* dst = out + static_cast<size_t>(b) * 32u;
        // Separate mul + add (NO FMA) to preserve 0-ULP bit-exact parity with scalar `x * d + m`.
        _mm512_storeu_ps(dst,      _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(xlo), vd), vm));
        _mm512_storeu_ps(dst + 16, _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(xhi), vd), vm));
    }
}

STRATA_ZEN5_AVX512_TARGET
inline void dequant_row_q8_0_avx512(const uint8_t* __restrict row, uint32_t dim, float* __restrict out) noexcept {
    const uint32_t nb = dim / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 34u;
        const __m512 vd = _mm512_set1_ps(fp16_bits_to_f32_f16c(load_u16_le(blk)));
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
        const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        float* dst = out + static_cast<size_t>(b) * 32u;
        _mm512_storeu_ps(dst,      _mm512_mul_ps(f0, vd));
        _mm512_storeu_ps(dst + 16, _mm512_mul_ps(f1, vd));
    }
}

STRATA_ZEN5_AVX512_TARGET
inline void dequant_row_engram_i8_avx512(const uint8_t* __restrict row, uint32_t dim, float* __restrict out) noexcept {
    const float s = load_f32_le(row);
    const __m512 vs = _mm512_set1_ps(s);
    const uint8_t* q = row + 4;
    uint32_t j = 0;
    const uint32_t vec_end = dim & ~15u;
    for (; j < vec_end; j += 16u) {
        const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + j));
        const __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q16));
        _mm512_storeu_ps(out + j, _mm512_mul_ps(f, vs));
    }
    const uint32_t rem = dim - j;
    if (rem > 0u) {
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        const __m128i q16 = _mm_maskz_loadu_epi8(mask, q + j);
        const __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q16));
        _mm512_mask_storeu_ps(out + j, mask, _mm512_mul_ps(f, vs));
    }
}

STRATA_ZEN5_AVX512_TARGET
inline void dequant_row_bf16_avx512(const uint8_t* __restrict row, uint32_t dim, float* __restrict out) noexcept {
    uint32_t j = 0;
    const uint32_t vec_end = dim & ~15u;
    for (; j < vec_end; j += 16u) {
        const __m256i bf = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + static_cast<size_t>(j) * 2u));
        const __m512i f32_bits = _mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16);
        _mm512_storeu_ps(out + j, _mm512_castsi512_ps(f32_bits));
    }
    const uint32_t rem = dim - j;
    if (rem > 0u) {
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        const __m256i bf = _mm256_maskz_loadu_epi16(mask, row + static_cast<size_t>(j) * 2u);
        const __m512i f32_bits = _mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16);
        _mm512_mask_storeu_ps(out + j, mask, _mm512_castsi512_ps(f32_bits));
    }
}

// Pure-AVX-512 branchless FP8 E4M3FN -> FP32 (0-ULP bit-exact parity with fp8_e4m3_lut, zero LUT/stack spill).
STRATA_ZEN5_AVX512_TARGET
inline __m512 fp8_e4m3_x16_to_f32_avx512(__m128i raw16) noexcept {
    const __m512i v    = _mm512_cvtepu8_epi32(raw16);
    const __m512i sign = _mm512_slli_epi32(_mm512_and_si512(v, _mm512_set1_epi32(0x80)), 24);
    const __m512i mag  = _mm512_and_si512(v, _mm512_set1_epi32(0x7F));
    // Normal (e in 1..15, not NaN): FP32 exp = (e - 7) + 127 = e + 120, man = m << 20.
    const __m512i norm = _mm512_slli_epi32(_mm512_add_epi32(mag, _mm512_set1_epi32(120 << 3)), 20);
    const __mmask16 is_sub = _mm512_cmplt_epu32_mask(mag, _mm512_set1_epi32(8));
    const __mmask16 is_nan = _mm512_cmpeq_epi32_mask(mag, _mm512_set1_epi32(0x7F));
    // Subnormal / zero (e == 0 -> mag in 0..7): exact mag * 2^-9.
    const __m512i sub_bits = _mm512_castps_si512(
        _mm512_mul_ps(_mm512_cvtepi32_ps(mag), _mm512_set1_ps(1.0f / 512.0f)));
    __m512i res = _mm512_mask_blend_epi32(is_sub, norm, sub_bits);
    res = _mm512_maskz_mov_epi32(static_cast<__mmask16>(~is_nan), res);
    return _mm512_castsi512_ps(_mm512_or_si512(res, sign));
}

STRATA_ZEN5_AVX512_TARGET
inline void dequant_row_f8_e4m3_avx512(const uint8_t* __restrict row, uint32_t dim, float scale, float* __restrict out) noexcept {
    const __m512 vs = _mm512_set1_ps(scale);
    uint32_t j = 0;
    const uint32_t vec_end = dim & ~15u;
    for (; j < vec_end; j += 16u) {
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j));
        _mm512_storeu_ps(out + j, _mm512_mul_ps(fp8_e4m3_x16_to_f32_avx512(raw16), vs));
    }
    const uint32_t rem = dim - j;
    if (rem > 0u) {
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        const __m128i raw16 = _mm_maskz_loadu_epi8(mask, row + j);
        _mm512_mask_storeu_ps(out + j, mask, _mm512_mul_ps(fp8_e4m3_x16_to_f32_avx512(raw16), vs));
    }
}

STRATA_ZEN5_AVX512_TARGET
inline void scale_row_avx512(float* __restrict out, uint32_t dim, float scale) noexcept {
    const __m512 vs = _mm512_set1_ps(scale);
    uint32_t j = 0;
    const uint32_t vec_end = dim & ~15u;
    for (; j < vec_end; j += 16u) {
        _mm512_storeu_ps(out + j, _mm512_mul_ps(_mm512_loadu_ps(out + j), vs));
    }
    const uint32_t rem = dim - j;
    if (rem > 0u) {
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        const __m512 v = _mm512_maskz_loadu_ps(mask, out + j);
        _mm512_mask_storeu_ps(out + j, mask, _mm512_mul_ps(v, vs));
    }
}

STRATA_ZEN5_AVX512_TARGET
inline void dequant_row_avx512(const uint8_t* __restrict row, uint32_t dim, TableFormat fmt, float table_scale, float* __restrict out) noexcept {
    if (row == nullptr || out == nullptr || dim == 0u) return;
    switch (fmt) {
        case TableFormat::IQ4_NL:        dequant_row_iq4nl_avx512(row, dim, out); break;
        case TableFormat::Q4_0:          dequant_row_q4_0_avx512(row, dim, out); break;
        case TableFormat::Q5_0:          dequant_row_q5_0_avx512(row, dim, out); break;
        case TableFormat::Q5_1:          dequant_row_q5_1_avx512(row, dim, out); break;
        case TableFormat::Q8_0:          dequant_row_q8_0_avx512(row, dim, out); break;
        case TableFormat::F8_E4M3:       dequant_row_f8_e4m3_avx512(row, dim, table_scale, out); return;
        case TableFormat::ENGRAM_I8_F32: dequant_row_engram_i8_avx512(row, dim, out); return;
        case TableFormat::BF16:          dequant_row_bf16_avx512(row, dim, out); break;
    }
    if (fmt == TableFormat::IQ4_NL || fmt == TableFormat::Q4_0 || fmt == TableFormat::Q5_0 ||
        fmt == TableFormat::Q5_1 || fmt == TableFormat::Q8_0) {
        const uint32_t done = (dim / 32u) * 32u;
        for (uint32_t j = done; j < dim; ++j) out[j] = 0.0f;
    }
    if (table_scale != 1.0f) {
        scale_row_avx512(out, dim, table_scale);
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC diagnostic pop
#endif
#endif  // STRATA_ZEN5_X86

// -----------------------------------------------------------------------------
// 5. Software Prefetch + Direct-from-RAM Gather/Dequant (Zero Intermediate Copy)
// -----------------------------------------------------------------------------

template <auto Hint>
inline void prefetch_row_hint(const uint8_t* ptr, uint32_t row_bytes) noexcept {
#if STRATA_ZEN5_X86
    if (ptr == nullptr || row_bytes == 0u) return;
    const size_t rb = static_cast<size_t>(row_bytes);
    for (size_t off = 0; off < rb; off += 64u) {
        _mm_prefetch(reinterpret_cast<const char*>(ptr + off), Hint);
    }
    _mm_prefetch(reinterpret_cast<const char*>(ptr + rb - 1u), Hint);
#else
    (void)ptr; (void)row_bytes;
#endif
}

inline void prefetch_row_t0(const uint8_t* ptr, uint32_t row_bytes) noexcept {
#if STRATA_ZEN5_X86
    prefetch_row_hint<_MM_HINT_T0>(ptr, row_bytes);
#else
    (void)ptr; (void)row_bytes;
#endif
}

inline void prefetch_row_t1(const uint8_t* ptr, uint32_t row_bytes) noexcept {
#if STRATA_ZEN5_X86
    prefetch_row_hint<_MM_HINT_T1>(ptr, row_bytes);
#else
    (void)ptr; (void)row_bytes;
#endif
}

#if STRATA_ZEN5_X86
// Single-entry AVX-512 batch loop: switches on TableFormat ONCE per batch and inlines
// every dequant_row_*_avx512 kernel inside the same target("avx512...") region.
template <TableFormat Fmt, typename RowIndexT>
STRATA_ZEN5_AVX512_TARGET
inline void gather_dequant_ram_table_avx512_fmt(
    const uint8_t* __restrict base,
    uint64_t table_rows,
    uint32_t dim,
    uint32_t rb,
    float scale,
    const RowIndexT* __restrict row_ids,
    size_t n_rows,
    float* __restrict out_f32,
    size_t ahead) noexcept {
    if (base == nullptr || row_ids == nullptr || out_f32 == nullptr ||
        n_rows == 0u || dim == 0u || rb == 0u) return;
    const size_t row_f32_bytes = static_cast<size_t>(dim) * sizeof(float);
    const size_t ahead_l2 = ahead * 2u;
    const size_t l1_end = (ahead > 0u && n_rows > ahead) ? (n_rows - ahead) : 0u;
    const size_t l2_end = (ahead > 0u && n_rows > ahead_l2) ? (n_rows - ahead_l2) : 0u;
    const bool apply_post_scale = (Fmt != TableFormat::F8_E4M3 && Fmt != TableFormat::ENGRAM_I8_F32 && scale != 1.0f);
    for (size_t i = 0; i < n_rows; ++i) {
        if (i < l1_end) {
            const uint64_t next_rid = static_cast<uint64_t>(row_ids[i + ahead]);
            if (next_rid < table_rows) {
                prefetch_row_t0(base + next_rid * static_cast<uint64_t>(rb), rb);
            }
        }
        if (i < l2_end) {
            const uint64_t far_rid = static_cast<uint64_t>(row_ids[i + ahead_l2]);
            if (far_rid < table_rows) {
                prefetch_row_t1(base + far_rid * static_cast<uint64_t>(rb), rb);
            }
        }
        float* const dst = out_f32 + i * static_cast<size_t>(dim);
        const uint64_t rid = static_cast<uint64_t>(row_ids[i]);
        if (rid >= table_rows) {
            std::memset(dst, 0, row_f32_bytes);
            continue;
        }
        const uint8_t* const src = base + rid * static_cast<uint64_t>(rb);
        if constexpr (Fmt == TableFormat::IQ4_NL)             dequant_row_iq4nl_avx512(src, dim, dst);
        else if constexpr (Fmt == TableFormat::Q4_0)          dequant_row_q4_0_avx512(src, dim, dst);
        else if constexpr (Fmt == TableFormat::Q5_0)          dequant_row_q5_0_avx512(src, dim, dst);
        else if constexpr (Fmt == TableFormat::Q5_1)          dequant_row_q5_1_avx512(src, dim, dst);
        else if constexpr (Fmt == TableFormat::Q8_0)          dequant_row_q8_0_avx512(src, dim, dst);
        else if constexpr (Fmt == TableFormat::F8_E4M3)       dequant_row_f8_e4m3_avx512(src, dim, scale, dst);
        else if constexpr (Fmt == TableFormat::ENGRAM_I8_F32) dequant_row_engram_i8_avx512(src, dim, dst);
        else if constexpr (Fmt == TableFormat::BF16)          dequant_row_bf16_avx512(src, dim, dst);
        if (apply_post_scale) {
            scale_row_avx512(dst, dim, scale);
        }
    }
}

template <typename RowIndexT>
STRATA_ZEN5_AVX512_TARGET
inline void gather_dequant_ram_table_avx512(
    const uint8_t* __restrict base,
    uint64_t table_rows,
    uint32_t dim,
    uint32_t rb,
    TableFormat fmt,
    float scale,
    const RowIndexT* __restrict row_ids,
    size_t n_rows,
    float* __restrict out_f32,
    size_t ahead) noexcept {
    switch (fmt) {
        case TableFormat::IQ4_NL:        gather_dequant_ram_table_avx512_fmt<TableFormat::IQ4_NL>(base, table_rows, dim, rb, scale, row_ids, n_rows, out_f32, ahead); break;
        case TableFormat::Q4_0:          gather_dequant_ram_table_avx512_fmt<TableFormat::Q4_0>(base, table_rows, dim, rb, scale, row_ids, n_rows, out_f32, ahead); break;
        case TableFormat::Q5_0:          gather_dequant_ram_table_avx512_fmt<TableFormat::Q5_0>(base, table_rows, dim, rb, scale, row_ids, n_rows, out_f32, ahead); break;
        case TableFormat::Q5_1:          gather_dequant_ram_table_avx512_fmt<TableFormat::Q5_1>(base, table_rows, dim, rb, scale, row_ids, n_rows, out_f32, ahead); break;
        case TableFormat::Q8_0:          gather_dequant_ram_table_avx512_fmt<TableFormat::Q8_0>(base, table_rows, dim, rb, scale, row_ids, n_rows, out_f32, ahead); break;
        case TableFormat::F8_E4M3:       gather_dequant_ram_table_avx512_fmt<TableFormat::F8_E4M3>(base, table_rows, dim, rb, scale, row_ids, n_rows, out_f32, ahead); break;
        case TableFormat::ENGRAM_I8_F32: gather_dequant_ram_table_avx512_fmt<TableFormat::ENGRAM_I8_F32>(base, table_rows, dim, rb, scale, row_ids, n_rows, out_f32, ahead); break;
        case TableFormat::BF16:          gather_dequant_ram_table_avx512_fmt<TableFormat::BF16>(base, table_rows, dim, rb, scale, row_ids, n_rows, out_f32, ahead); break;
    }
}
#endif

/// Universal gather + dequant directly from a RAM-resident table into `out_f32`
/// (e.g., a 64-byte-aligned pinned staging buffer for RX 7800 XT CP-DMA).
/// Supports uint32_t (Qwen4 PLE) or uint64_t (DeepSeek / Hy4 Engram) row indices.
template <typename RowIndexT>
inline void gather_dequant_ram_table(
    const TableDesc& desc,
    const RowIndexT* __restrict row_ids,
    size_t n_rows,
    float* __restrict out_f32,
    bool force_scalar = false,
    size_t prefetch_ahead = 16u) noexcept {
    static_assert(std::is_unsigned_v<RowIndexT>, "RowIndexT must be unsigned (uint32_t or uint64_t)");
    if (n_rows == 0u || out_f32 == nullptr || desc.row_dim == 0u) return;

    const uint8_t* const base = desc.base;
    const uint64_t table_rows = desc.n_rows;
    const uint32_t dim = desc.row_dim;
    const uint32_t rb = desc.row_bytes;
    const TableFormat fmt = desc.format;
    const float scale = desc.table_scale;

    if (static_cast<size_t>(dim) > (std::numeric_limits<size_t>::max)() / sizeof(float)) return;
    const size_t row_f32_bytes = static_cast<size_t>(dim) * sizeof(float);
    if (n_rows > (std::numeric_limits<size_t>::max)() / row_f32_bytes) return;

    if (base == nullptr || row_ids == nullptr || table_rows == 0u || rb == 0u) {
        std::memset(out_f32, 0, n_rows * row_f32_bytes);
        return;
    }
    const uint64_t min_rb = min_row_bytes_for_format(fmt, dim);
    if (static_cast<uint64_t>(rb) < min_rb ||
        table_rows > static_cast<uint64_t>((std::numeric_limits<size_t>::max)() / static_cast<size_t>(rb))) {
        std::memset(out_f32, 0, n_rows * row_f32_bytes);
        return;
    }

    const size_t ahead = (prefetch_ahead > 0u) ? (std::min<size_t>)(prefetch_ahead, 64u) : 0u;
    // Stage 1: Fire upfront random-DRAM prefetches into Zen 5 LFBs in parallel.
    // For single-token PLE (n_rows == 16, ahead == 16), all 16 random cache lines overlap simultaneously.
    const size_t pre_init = (std::min)(n_rows, ahead);
    for (size_t i = 0; i < pre_init; ++i) {
        const uint64_t rid = static_cast<uint64_t>(row_ids[i]);
        if (rid < table_rows) {
            prefetch_row_t0(base + rid * static_cast<uint64_t>(rb), rb);
        }
    }

#if STRATA_ZEN5_X86
    const bool use_avx512 = !force_scalar && cpu_supports_zen5_avx512() &&
                            ((fmt == TableFormat::F8_E4M3 || fmt == TableFormat::ENGRAM_I8_F32 || fmt == TableFormat::BF16) ||
                             (dim % 32u == 0u));
#else
    (void)force_scalar;
    const bool use_avx512 = false;
#endif

#if STRATA_ZEN5_X86
    if (use_avx512) {
        gather_dequant_ram_table_avx512(base, table_rows, dim, rb, fmt, scale, row_ids, n_rows, out_f32, ahead);
        return;
    }
#endif
    const size_t ahead_l2 = ahead * 2u;
    const size_t l1_end = (ahead > 0u && n_rows > ahead) ? (n_rows - ahead) : 0u;
    const size_t l2_end = (ahead > 0u && n_rows > ahead_l2) ? (n_rows - ahead_l2) : 0u;
    for (size_t i = 0; i < n_rows; ++i) {
        if (i < l1_end) {
            const uint64_t next_rid = static_cast<uint64_t>(row_ids[i + ahead]);
            if (next_rid < table_rows) {
                prefetch_row_t0(base + next_rid * static_cast<uint64_t>(rb), rb);
            }
        }
        if (i < l2_end) {
            const uint64_t far_rid = static_cast<uint64_t>(row_ids[i + ahead_l2]);
            if (far_rid < table_rows) {
                prefetch_row_t1(base + far_rid * static_cast<uint64_t>(rb), rb);
            }
        }
        float* const dst = out_f32 + i * static_cast<size_t>(dim);
        const uint64_t rid = static_cast<uint64_t>(row_ids[i]);
        if (rid >= table_rows) {
            std::memset(dst, 0, row_f32_bytes);
            continue;
        }
        const uint8_t* const src = base + rid * static_cast<uint64_t>(rb);
        dequant_row_scalar(src, dim, fmt, scale, dst);
    }
}

// -----------------------------------------------------------------------------
// 6. Windows 11 Large Pages / Linux THP Non-Pinned RAM Table Allocator (0-SSD)
// -----------------------------------------------------------------------------

class LargePageTableBuffer {
public:
    LargePageTableBuffer() = default;
    ~LargePageTableBuffer() { release(); }
    LargePageTableBuffer(const LargePageTableBuffer&) = delete;
    LargePageTableBuffer& operator=(const LargePageTableBuffer&) = delete;

    bool allocate(size_t bytes, bool try_large_pages = true) noexcept {
        release();
        if (bytes == 0u) return false;
#if defined(_WIN32)
        if (try_large_pages) {
            const SIZE_T min_lp = GetLargePageMinimum();
            if (min_lp > 0u && bytes <= (std::numeric_limits<SIZE_T>::max)() - (min_lp - 1u)) {
                const SIZE_T rounded = ((static_cast<SIZE_T>(bytes) + min_lp - 1u) / min_lp) * min_lp;
                void* p = VirtualAlloc(nullptr, rounded, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
                if (p != nullptr) {
                    data_ = static_cast<uint8_t*>(p);
                    alloc_bytes_ = static_cast<size_t>(rounded);
                    logical_bytes_ = bytes;
                    large_pages_ = true;
                    return true;
                }
            }
        }
        // Fallback: non-pinned VirtualAlloc (no VirtualLock -> avoids ERROR_WORKING_SET_QUOTA 1453 on 32 GB hosts)
        void* p = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (p == nullptr) return false;
        data_ = static_cast<uint8_t*>(p);
        alloc_bytes_ = bytes;
        logical_bytes_ = bytes;
        large_pages_ = false;
        return true;
#elif defined(__linux__)
        constexpr size_t kAlign = 2ull << 20;
        const bool can_round = try_large_pages && (bytes <= (std::numeric_limits<size_t>::max)() - (kAlign - 1u));
        const size_t rounded = can_round ? (((bytes + kAlign - 1u) / kAlign) * kAlign) : bytes;
        void* p = nullptr;
        if (!can_round || posix_memalign(&p, kAlign, rounded) != 0 || p == nullptr) {
            p = std::malloc(bytes);
            if (p == nullptr) return false;
            data_ = static_cast<uint8_t*>(p);
            alloc_bytes_ = bytes;
            logical_bytes_ = bytes;
            large_pages_ = false;
            return true;
        }
        data_ = static_cast<uint8_t*>(p);
        alloc_bytes_ = rounded;
        logical_bytes_ = bytes;
#  ifdef MADV_HUGEPAGE
        large_pages_ = try_large_pages && (::madvise(data_, rounded, MADV_HUGEPAGE) == 0);
#  else
        (void)try_large_pages;
        large_pages_ = false;
#  endif
#  ifdef MADV_RANDOM
        (void) ::madvise(data_, rounded, MADV_RANDOM);
#  endif
        return true;
#else
        (void)try_large_pages;
        void* p = std::malloc(bytes);
        if (p == nullptr) return false;
        data_ = static_cast<uint8_t*>(p);
        alloc_bytes_ = bytes;
        logical_bytes_ = bytes;
        large_pages_ = false;
        return true;
#endif
    }

    void release() noexcept {
        if (data_ == nullptr) return;
#if defined(_WIN32)
        VirtualFree(data_, 0, MEM_RELEASE);
#else
        std::free(data_);
#endif
        data_ = nullptr;
        alloc_bytes_ = 0;
        logical_bytes_ = 0;
        large_pages_ = false;
    }

    uint8_t* data() noexcept { return data_; }
    const uint8_t* data() const noexcept { return data_; }
    size_t size_bytes() const noexcept { return logical_bytes_; }
    size_t alloc_bytes() const noexcept { return alloc_bytes_; }
    bool using_large_pages() const noexcept { return large_pages_; }

private:
    uint8_t* data_ = nullptr;
    size_t   alloc_bytes_ = 0;
    size_t   logical_bytes_ = 0;
    bool     large_pages_ = false;
};

// -----------------------------------------------------------------------------
// 7. Double-Buffered Pinned Staging Ring for RX 7800 XT CP-DMA Overlap
//    (PAL_DISABLE_SDMA=1 -> CP-DMA 16 GB/s; zero pageable bounce-copy stall)
// -----------------------------------------------------------------------------

struct PinnedMemoryOps {
    void* (*alloc_pinned)(size_t bytes) noexcept = nullptr;  // e.g. hipHostMalloc(..., hipHostMallocWriteCombined)
    void  (*free_pinned)(void* ptr) noexcept     = nullptr;  // e.g. hipHostFree
    bool  (*memcpy_h2d_async)(void* dst_dev, const void* src_host, size_t bytes, void* stream) noexcept = nullptr;
};

template <size_t kSlots = 2>
class PinnedCpDmaRing {
public:
    static_assert(kSlots >= 1u && kSlots <= 8u, "kSlots must be in [1, 8]");

    PinnedCpDmaRing() = default;
    ~PinnedCpDmaRing() { destroy(); }
    PinnedCpDmaRing(const PinnedCpDmaRing&) = delete;
    PinnedCpDmaRing& operator=(const PinnedCpDmaRing&) = delete;

    bool init(size_t max_floats_per_slot, PinnedMemoryOps ops = {}) noexcept {
        destroy();
        if (max_floats_per_slot == 0u) return false;
        if (max_floats_per_slot > (std::numeric_limits<size_t>::max)() / sizeof(float)) return false;
        ops_ = ops;
        const size_t raw_bytes = max_floats_per_slot * sizeof(float);
#if defined(__linux__)
        constexpr size_t kSlotAlign = 4096u;  // 4 KiB page-aligned for Linux KFD/ROCm CP-DMA
#else
        constexpr size_t kSlotAlign = 64u;
#endif
        if (raw_bytes > (std::numeric_limits<size_t>::max)() - (kSlotAlign - 1u)) return false;
        const size_t aligned_bytes = ((raw_bytes + kSlotAlign - 1u) / kSlotAlign) * kSlotAlign;
        slot_floats_ = max_floats_per_slot;
        const bool can_pin = (ops_.alloc_pinned != nullptr && ops_.free_pinned != nullptr);
        bool all_pinned = can_pin;
        for (size_t s = 0; s < kSlots; ++s) {
            void* p = nullptr;
            bool pinned_this = false;
            if (can_pin) {
                p = ops_.alloc_pinned(aligned_bytes);
                pinned_this = (p != nullptr);
            }
            if (p == nullptr) {
#if defined(_WIN32)
                p = _aligned_malloc(aligned_bytes, kSlotAlign);
#else
                if (posix_memalign(&p, kSlotAlign, aligned_bytes) != 0) p = nullptr;
#endif
                pinned_this = false;
                all_pinned = false;
            }
            if (p == nullptr) {
                destroy();
                return false;
            }
            slots_[s] = static_cast<float*>(p);
            slot_pinned_[s] = pinned_this;
        }
        is_pinned_ = all_pinned;
        cursor_ = 0;
        return true;
    }

    void destroy() noexcept {
        for (size_t s = 0; s < kSlots; ++s) {
            if (slots_[s] == nullptr) continue;
            if (slot_pinned_[s] && ops_.free_pinned != nullptr) {
                ops_.free_pinned(slots_[s]);
            } else {
#if defined(_WIN32)
                _aligned_free(slots_[s]);
#else
                std::free(slots_[s]);
#endif
            }
            slots_[s] = nullptr;
            slot_pinned_[s] = false;
        }
        ops_ = {};
        slot_floats_ = 0;
        cursor_ = 0;
        is_pinned_ = false;
    }

    float* acquire_slot() noexcept {
        float* p = slots_[cursor_];
        cursor_ = (cursor_ + 1u) % kSlots;
        return p;
    }

    /// Gather + AVX-512 dequant directly into the next pinned staging slot and enqueue async CP-DMA H2D.
    template <typename RowIndexT>
    bool gather_dequant_and_upload_async(
        const TableDesc& desc,
        const RowIndexT* __restrict row_ids,
        size_t n_rows,
        void* dst_dev,
        void* stream,
        bool force_scalar = false,
        size_t prefetch_ahead = 16u) noexcept {
        if (desc.row_dim == 0u || n_rows == 0u) return false;
        if (n_rows > (std::numeric_limits<size_t>::max)() / static_cast<size_t>(desc.row_dim)) return false;
        const size_t total_floats = n_rows * static_cast<size_t>(desc.row_dim);
        if (total_floats == 0u || total_floats > slot_floats_) return false;
        float* const staging = acquire_slot();
        if (staging == nullptr) return false;
        gather_dequant_ram_table(desc, row_ids, n_rows, staging, force_scalar, prefetch_ahead);
        if (ops_.memcpy_h2d_async != nullptr && dst_dev != nullptr) {
            return ops_.memcpy_h2d_async(dst_dev, staging, total_floats * sizeof(float), stream);
        }
        return true;
    }

    size_t capacity_floats() const noexcept { return slot_floats_; }
    bool is_pinned() const noexcept { return is_pinned_; }

private:
    std::array<float*, kSlots> slots_{};
    std::array<bool, kSlots> slot_pinned_{};
    PinnedMemoryOps ops_{};
    size_t slot_floats_ = 0;
    size_t cursor_ = 0;
    bool   is_pinned_ = false;
};

// -----------------------------------------------------------------------------
// 8. Bit-Exact 0-ULP Numerical Parity Self-Check (Delta-KLD == 0.0)
// -----------------------------------------------------------------------------

struct ParityResult {
    bool     bit_exact     = true;
    uint32_t max_ulp_diff  = 0;
    float    max_abs_diff  = 0.0f;
    size_t   first_bad_idx = 0;
    size_t   n_checked     = 0;
};

inline uint32_t float_ulp_distance(float a, float b) noexcept {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    if (ua == ub) return 0u;
    const auto to_ordered = [](uint32_t u) noexcept -> uint32_t {
        return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    };
    const uint32_t oa = to_ordered(ua);
    const uint32_t ob = to_ordered(ub);
    return (oa > ob) ? (oa - ob) : (ob - oa);
}

inline ParityResult compare_bit_exact(const float* ref, const float* test, size_t n) noexcept {
    ParityResult r{};
    if (n == 0u) return r;
    if (ref == nullptr || test == nullptr) {
        r.bit_exact = false;
        return r;
    }
    r.n_checked = n;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ur = 0, ut = 0;
        std::memcpy(&ur, ref + i, sizeof(ur));
        std::memcpy(&ut, test + i, sizeof(ut));
        if (ur != ut) {
            if (r.bit_exact) r.first_bad_idx = i;
            r.bit_exact = false;
            const uint32_t ulp = float_ulp_distance(ref[i], test[i]);
            if (ulp > r.max_ulp_diff) r.max_ulp_diff = ulp;
            const float ad = std::fabs(ref[i] - test[i]);
            if (ad > r.max_abs_diff) r.max_abs_diff = ad;
        }
    }
    return r;
}

}  // namespace strata::ngram::zen5

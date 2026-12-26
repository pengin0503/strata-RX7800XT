#pragma once
// Shared RX 7800 XT (gfx1101 / RDNA3 / Wave32 / 60 CUs) host+device helpers.
// Consolidates env-toggle parsing, FP16/BF16 host conversions, and guarded
// RDNA3 inline-ASM primitives across Wave 3-11 headers without changing any
// public namespace or behavioral contract.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#define STRATA_RDNA3_HD __host__ __device__
#else
#define STRATA_RDNA3_HD
#endif

namespace strata::rdna3 {

inline constexpr int kGfx1101WaveSize = 32;
inline constexpr int kGfx1101CuCount = 60;
inline constexpr int kGfx1101ScratchBytes = 0;

// Parse boolean environment string with explicit default.
// "0", "false", "FALSE", "no", "NO", "off", "OFF" -> false;
// "1", "true", "TRUE", "yes", "YES", "on", "ON" -> true; otherwise default_val.
inline bool parse_env_bool(const char* v, bool default_val = true) noexcept {
    if (!v || !*v) return default_val;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "no") == 0 ||
        std::strcmp(v, "NO") == 0 || std::strcmp(v, "off") == 0 ||
        std::strcmp(v, "OFF") == 0) {
        return false;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
        std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 ||
        std::strcmp(v, "YES") == 0 || std::strcmp(v, "on") == 0 ||
        std::strcmp(v, "ON") == 0) {
        return true;
    }
    return default_val;
}

inline bool env_enabled(const char* name, bool default_val = true) noexcept {
    if (!name) return default_val;
    return parse_env_bool(std::getenv(name), default_val);
}

inline int env_int(const char* name, int default_val, int min_val, int max_val) noexcept {
    if (!name) return default_val;
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char* end = nullptr;
    long parsed = std::strtol(v, &end, 10);
    if (end == v) return default_val;
    if (parsed < static_cast<long>(min_val)) return min_val;
    if (parsed > static_cast<long>(max_val)) return max_val;
    return static_cast<int>(parsed);
}

STRATA_RDNA3_HD inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

STRATA_RDNA3_HD inline uint16_t f32_to_f16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t rounded = mant + 0x00001000u;
    int32_t e = exp;
    if (rounded & 0x00800000u) {
        rounded = 0;
        ++e;
        if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (rounded >> 13));
}

STRATA_RDNA3_HD inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

STRATA_RDNA3_HD inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);  // Preserve quiet NaN (Wave s11p39).
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// Guarded RDNA3 gfx1101 inline-ASM primitives (NEVER v_dot4_i32_i8).
STRATA_RDNA3_HD inline uint32_t perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t dst = 0;
    asm("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(dst) : "v"(hi), "v"(lo), "v"(sel));
    return dst;
#else
    // ISA byte selectors 8..11 sign-extend bytes 1,3,5,7 respectively.
    // Use a bounded packed-word shift rather than a dynamic byte-array index.
    const uint64_t bytes = (static_cast<uint64_t>(hi) << 32u) | lo;
    const auto pick_byte = [&](uint32_t idx) -> uint32_t {
        if (idx < 8u) return static_cast<uint32_t>((bytes >> (idx * 8u)) & 0xffu);
        if (idx < 12u) {
            const unsigned shift = ((idx - 8u) * 2u + 1u) * 8u + 7u;
            return ((bytes >> shift) & 1u) ? 0xffu : 0u;
        }
        return idx == 12u ? 0u : 0xffu;
    };
    uint32_t out = 0;
    for (uint32_t i = 0; i < 4u; ++i) {
        out |= (pick_byte((sel >> (i * 8u)) & 0xFFu) << (i * 8u));
    }
    return out;
#endif
}

STRATA_RDNA3_HD inline uint32_t bfe_u32(uint32_t src, uint32_t offset, uint32_t width) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t dst = 0;
    asm("v_bfe_u32 %0, %1, %2, %3"
                 : "=v"(dst) : "v"(src), "v"(offset), "v"(width));
    return dst;
#else
    if (width == 0u || offset >= 32u) return 0u;
    const uint32_t w = (width >= 32u) ? 32u : width;
    const uint32_t mask = (w == 32u) ? 0xFFFFFFFFu : ((1u << w) - 1u);
    return (src >> offset) & mask;
#endif
}

STRATA_RDNA3_HD inline int32_t dot4_iu8(uint32_t a_i8x4, uint32_t b_u8x4, int32_t acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    return __builtin_amdgcn_sudot4(
        true, static_cast<int32_t>(a_i8x4),
        false, static_cast<int32_t>(b_u8x4),
        acc, false);
#else
    // The unclamped hardware accumulator wraps modulo 2^32. Unsigned
    // accumulation models this even at INT32_MAX/MIN without C++ signed UB.
    uint32_t sum = static_cast<uint32_t>(acc);
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((a_i8x4 >> (i * 8)) & 0xffu);
        const uint8_t ub = static_cast<uint8_t>((b_u8x4 >> (i * 8)) & 0xffu);
        sum += static_cast<uint32_t>(static_cast<int32_t>(sa) * static_cast<int32_t>(ub));
    }
    int32_t result;
    std::memcpy(&result, &sum, sizeof(result));
    return result;
#endif
}

STRATA_RDNA3_HD inline void dual_fmac(float& acc0, float a0, float b0,
                      float& acc1, float a1, float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    acc0 = __fmaf_rn(a0, b0, acc0);
    acc1 = __fmaf_rn(a1, b1, acc1);
#else
    acc0 = std::fmaf(a0, b0, acc0);
    acc1 = std::fmaf(a1, b1, acc1);
#endif
}

STRATA_RDNA3_HD inline void dual_fmac_fma(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
    dual_fmac(acc0, a0, b0, acc1, a1, b1);
}

STRATA_RDNA3_HD inline void lds_only_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
#endif
}

STRATA_RDNA3_HD inline void gl0_inv() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("buffer_gl0_inv" ::: "memory");
#endif
}

STRATA_RDNA3_HD inline void sleep_wave() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("s_sleep 1" ::: "memory");
#endif
}

}  // namespace strata::rdna3

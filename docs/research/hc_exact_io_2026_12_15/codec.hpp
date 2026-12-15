// Research example. No connection to the inference loader or runtime.
#pragma once
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include <cstdint>

#if defined(__HIPCC__)
#define HC_HD __host__ __device__
#else
#define HC_HD
#endif

namespace hc_exact {

// Q8_0 as a provenance-preserving source lattice, NOT a new quantization.
// The canonical BF16 view must have been expanded from these exact codes
// with the same rule. Only finite binary16 scales are eligible.
HC_HD inline bool finite_scale(uint16_t d) { return (d & 0x7c00u) != 0x7c00u; }

HC_HD inline uint16_t lattice_bf16(float d, int q) {
    // d is binary16→FP32; the exact product of 11+8 bits fits binary32.
    return strata::kernels::bf16_from_f32(d * float(q));
}

// Equivalent finite fast member for the lattice ABI. Validate *every*
// scale at load-time; do not use this routine on arbitrary nonfinite F32.
HC_HD inline uint16_t lattice_finite_bf16(float d, int q) {
    const float p = d * float(q);
    uint32_t u;
    __builtin_memcpy(&u, &p, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// An exact FP16 view has *no* byte saving. This predicate is for testing
// mixed-FMA input layout eligibility, not a policy on model weights.
HC_HD inline bool exact_fp16(uint16_t bf) {
    const unsigned mag = bf & 0x7fffu;
    if (!mag) return true;  // both signed zeros
    const unsigned e = mag >> 7;
    if (e >= 110 && e <= 142) return true;
    if (e < 103 || e > 109) return false;
    // In this range, FP16 has a fixed step 2^-24. The BF16 significand
    // (128+mant) times 2^(e-134) must be an exact multiple of that step.
    return (mag & ((1u << (110 - e)) - 1u)) == 0;
}

// F12 handles arbitrary BF16 blocks without needing the original Q8
// source. 1 byte for sign/mantissa + 4 bits of rebased exponent. For 32
// values there are four 12-byte chunks and a separate one-byte origin.
// Code 0 is reserved for (+/-) zero; all nonzero exponents have codes 1..15.
struct Chunk {
    uint32_t sm[2];  // sign/mantissa bytes, little endian in the numeric words
    uint32_t exp;    // eight 4-bit codes
};
static_assert(sizeof(Chunk) == 12 && alignof(Chunk) == 4);

inline bool pack32(const uint16_t* src, Chunk* dst, uint8_t& origin) {
    unsigned mn = 255, mx = 0;
    for (int i = 0; i < 32; ++i) {
        const unsigned h = src[i], e = (h >> 7) & 255u;
        if (e == 255 || (e == 0 && (h & 127))) return false;
        if (e != 0) {
            if (e < mn) mn = e;
            if (e > mx) mx = e;
        }
    }
    if (mx && mx - mn >= 15) return false;
    // Validation precedes any writes. A caller can safely keep the whole
    // tensor raw if any block fails, without maintaining a second device copy.
    origin = mx ? uint8_t(mn - 1) : uint8_t(0);
    for (int j = 0; j < 4; ++j) {
        Chunk c{};
        for (int k = 0; k < 8; ++k) {
            const unsigned h = src[8*j+k], e = (h >> 7) & 255u;
            const unsigned sm = (h & 127u) | ((h >> 8) & 128u);
            c.sm[k >> 2] |= sm << (8 * (k & 3));
            c.exp |= (e ? e - origin : 0u) << (4 * k);
        }
        dst[j] = c;
    }
    return true;
}

HC_HD inline uint16_t unpack8(Chunk c, int k, unsigned origin) {
    const unsigned sm = (c.sm[k >> 2] >> (8 * (k & 3))) & 255u;
    const unsigned exp = (c.exp >> (4 * k)) & 15u;
    return uint16_t(((sm & 128u) << 8) | ((exp ? exp + origin : 0u) << 7) | (sm & 127u));
}

} // namespace hc_exact
#undef HC_HD

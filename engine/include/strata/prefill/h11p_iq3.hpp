#pragma once

#include <cstdint>
#include <cstring>

namespace strata::prefill {

#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
uint16_t h11p_iq3_d_at(const uint8_t* bp, int k_stage, uint32_t previous) {
    // Each 256-value block supplies four consecutive 64-value K
    // stages. The raw register retains d in its low 16 bits even
    // for IQ3_S, whose extra unit metadata lives in the high bits.
    if (k_stage & 3) return uint16_t(previous);
    uint16_t d;
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    __builtin_memcpy(&d, bp, sizeof(d));
#else
    std::memcpy(&d, bp, sizeof(d));
#endif
    return d;
}

// GGUF IQ3 blocks are only two-byte aligned, including alternate 98/110-byte
// blocks. Read exactly one 32-value unit (0 <= ib < 8), never the surrounding
// aligned window: the final sign word of IQ3_XXS ends at the end of the blob.
// AMD Clang's typedef alignment applies to the load itself, not just the
// pointer. No assertion of natural 4/8-byte alignment and no aliasing promises.
template<bool IQ3S, int NW>
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void h11p_iq3_wide_unit_d(const uint8_t* bp, int ib, uint16_t d, uint32_t (&w)[NW]) {
    static_assert(NW >= 4);
    const uint8_t* q = bp + 2 + 8 * ib;
    const uint8_t* signs = bp + (IQ3S ? 74 : 66) + 4 * ib;
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    typedef uint64_t U64 __attribute__((aligned(2), may_alias));
    typedef uint32_t U32 __attribute__((aligned(2), may_alias));
    static_assert(alignof(U64) == 2 && alignof(U32) == 2);
    const uint64_t qs = __builtin_nontemporal_load(reinterpret_cast<const U64*>(q));
    w[2] = __builtin_nontemporal_load(reinterpret_cast<const U32*>(signs));
#else
    uint64_t qs;
    std::memcpy(&qs, q, sizeof(qs));
    std::memcpy(&w[2], signs, sizeof(w[2]));
#endif
    w[0] = uint32_t(qs);
    w[1] = uint32_t(qs >> 32);
    w[3] = d;
    if constexpr (IQ3S)
        w[3] |= (uint32_t(bp[66 + ib]) << 16) |
                (uint32_t((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
}

template<bool IQ3S, int NW>
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void h11p_iq3_wide_unit(const uint8_t* bp, int ib, uint32_t (&w)[NW]) {
    h11p_iq3_wide_unit_d<IQ3S>(bp, ib, h11p_iq3_d_at(bp, 0, 0), w);
}

}  // namespace strata::prefill

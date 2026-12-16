// Lossless alternate view of an already validated Swift BF16 HC Up matrix.
// This is NOT the S23 Q8 arithmetic: the operand is rounded before each FMA.
#pragma once

#include "strata/kernels/fused_gr.hpp"
#include <cstring>

namespace strata::kernels::hc_up_exact_q8 {

// Strip the alternate view from all ordinary launch packets. The old Q8
// reader must never see this planar buffer as a sequence of 34-byte blocks.
inline const uint8_t* peel(FusedGrArgs& a, int rows) {
    if (!a.up_exact_q8) return nullptr;
    const auto* p = a.q8_up;
    a.up_exact_q8 = false;
    a.q8_up = nullptr;
    return rows == 1 && p && !(reinterpret_cast<uintptr_t>(p) & 15u) &&
           a.w_up && !a.up_fp16 && !a.q8_down && !a.q8_inject && !a.s_down && !a.s_up ? p : nullptr;
}

inline constexpr bool eligible(bool gfx1101, int n, int hc, int lr, bool stream, bool fine, bool pair) {
    return gfx1101 && n == 2048 && hc == 4 && lr == 256 && !stream && !fine && !pair;
}

// Every admitted finite half scale times a signed byte is exact in FP32
// (at most 18 significant bits). Round at the same boundary as iq_pack.
// Return the BF16 operand in the upper half, ready for the FP32 FMA.
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
uint32_t operand_bits(float scale, uint32_t word, int byte) {
    const float product = scale * float(int8_t(word >> (8 * byte)));
    uint32_t u;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&u, &product, sizeof(u));
#else
    std::memcpy(&u, &product, sizeof(u));
#endif
    return (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
}

}  // namespace strata::kernels::hc_up_exact_q8

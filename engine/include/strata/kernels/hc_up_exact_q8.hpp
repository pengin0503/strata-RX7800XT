// Lossless alternate view of an already validated Swift BF16 HC Up matrix.
// This is NOT the S23 Q8 arithmetic: the operand is rounded before each FMA.
#pragma once

#include "strata/kernels/fused_gr.hpp"
#include <algorithm>
#include <cstring>

namespace strata::kernels::hc_up_exact_q8 {

// The Session 5 grid is an upper bound, not a guaranteed occupancy.
// Some HIP stacks report CUs rather than WGPs; never multiply 60 by
// per-WGP LDS capacity. Reserve six WGPs and round down to full slices.
inline constexpr int compact_blocks(int units, int active, size_t lds) {
    if (units <= 6 || active < 1 || lds == 0 || lds > 65536) return 0;
    const int by_lds = int(65536 / ((lds + 511u) & ~size_t(511)));
    const int cap = (std::min(30, units) - 6) * std::min(active, by_lds);
    return std::min(72, cap) / 8 * 8;
}

inline constexpr bool compact_rows(int rows) { return rows >= 1 && rows <= kFusedGrMaxT; }

// Strip the alternate view from all ordinary launch packets. The old Q8
// reader must never see this planar buffer as a sequence of 34-byte blocks.
inline const uint8_t* peel(FusedGrArgs& a, int rows) {
    if (!a.up_exact_q8) return nullptr;
    const auto* p = a.q8_up;
    a.up_exact_q8 = false;
    a.q8_up = nullptr;
    // A compact read has no canonical Up address to fall back to. It
    // must still have the aligned BF16 Down reader required by RDNA.
    const bool valid_down = a.w_down && !(reinterpret_cast<uintptr_t>(a.w_down) & 15u);
    return (a.w_up ? rows == 1 : compact_rows(rows)) && p && !(reinterpret_cast<uintptr_t>(p) & 15u) &&
           (a.w_up || valid_down) && !a.up_fp16 && !a.q8_down && !a.q8_inject && !a.s_down && !a.s_up ? p : nullptr;
}

inline constexpr bool eligible(bool gfx1101, int n, int hc, int lr, bool stream, bool fine, bool pair) {
    return gfx1101 && n == 2048 && hc == 4 && lr == 256 && !stream && !fine && !pair;
}

// The compact reader deliberately admits only the baseline Down. A mirror
// can keep its independent Down-pair experiment, or use canonical fallback.
struct Reader {
    bool stream = false, fine = false, up_pair = false, down_pair = false;
    constexpr bool accepts(bool gfx1101, int n, int hc, int lr, bool compact) const {
        return eligible(gfx1101, n, hc, lr, stream, fine, up_pair || (compact && down_pair));
    }
};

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

// Two contiguous little-endian BF16 outputs; first is 0 or 2.
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
uint32_t bf16_pair(float scale, uint32_t word, int first) {
    return (operand_bits(scale, word, first) >> 16) | operand_bits(scale, word, first + 1);
}

}  // namespace strata::kernels::hc_up_exact_q8

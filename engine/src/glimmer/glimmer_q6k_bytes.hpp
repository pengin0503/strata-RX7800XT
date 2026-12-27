#pragma once

#include <cstdint>

namespace strata::glimmer {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_Q6K_HD __host__ __device__ __forceinline__
#else
#define STRATA_Q6K_HD inline
#endif

// Tile-8 and Tile-16 both supply four adjacent bytes per lane.
STRATA_Q6K_HD constexpr uint32_t unpack_q6k_bytes(
    uint32_t ql, uint32_t qh, unsigned lo_shift, unsigned hi_shift) noexcept {
    const uint32_t low = (ql >> lo_shift) & 0x0f0f0f0fu;
    const uint32_t high = (qh >> hi_shift) & 0x03030303u;
    // Adding 96 to each unsigned code (0..63) cannot carry into
    // another byte. Flipping bit 7 then centers each code at -32..31.
    return ((low | (high << 4)) + 0x60606060u) ^ 0x80808080u;
}

#undef STRATA_Q6K_HD
} // namespace strata::glimmer

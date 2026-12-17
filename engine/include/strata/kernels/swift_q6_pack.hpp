#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_SWIFT_PACK_HD __host__ __device__
#else
#define STRATA_SWIFT_PACK_HD
#endif

namespace strata::kernels::swift_q6_pack {

inline constexpr int width = 2048;
inline constexpr int vocab = 248320;
inline constexpr int blocks = width / 256;
inline constexpr int row_bytes = blocks * 210;
inline constexpr int qh_byte = blocks * 128;
inline constexpr int scale_byte = qh_byte + blocks * 64;
inline constexpr int d_byte = scale_byte + blocks * 16;
static_assert(d_byte + blocks * 2 == row_bytes && row_bytes % 16 == 0);

constexpr bool shape(int n_in, int n_out) { return n_in == width && n_out == vocab; }

// The row-local image is ql | qh | signed scales | d. In packed order,
// return the raw halfword: odd source blocks begin at a 2-byte boundary.
STRATA_SWIFT_PACK_HD constexpr int raw_half(int i) {
    constexpr int h = qh_byte / 2, sc = scale_byte / 2, d = d_byte / 2;
    if (i < h) return 105 * (i / 64) + i % 64;
    if (i < sc) return 105 * ((i - h) / 32) + 64 + (i - h) % 32;
    if (i < d) return 105 * ((i - sc) / 8) + 96 + (i - sc) % 8;
    return 105 * (i - d) + 104;
}

template<class HalfAt>
STRATA_SWIFT_PACK_HD inline uint32_t pack_word(int word, HalfAt half) {
    const int i = word * 2;
    return uint32_t(half(raw_half(i))) | (uint32_t(half(raw_half(i + 1))) << 16);
}

}  // namespace strata::kernels::swift_q6_pack
#undef STRATA_SWIFT_PACK_HD

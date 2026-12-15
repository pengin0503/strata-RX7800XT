// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace strata::kernels::q6_head_dpp {

// One Wave32/row; four 8-lane groups cover two passes through the 8 GGUF blocks.
inline constexpr int kIn = 2048;
inline constexpr int kMinRows = 65536;
inline constexpr int kBlockBytes = 210;
static_assert((8 * kBlockBytes) % 4 == 0);

#if defined(__HIPCC__)
#define STRATA_Q6_HEAD_HD __host__ __device__
#else
#define STRATA_Q6_HEAD_HD
#endif

inline constexpr bool shape_ok(int n_in, int n_out, int ncols) {
    return n_in == kIn && n_out >= kMinRows && ncols == 1;
}
STRATA_Q6_HEAD_HD inline constexpr int superblock(int lane, int pass) { return (lane >> 3) + 4 * pass; }
STRATA_Q6_HEAD_HD inline constexpr bool half_aligned(int sb) { return (sb & 1) != 0; }
STRATA_Q6_HEAD_HD inline constexpr int aligned_block(int sb) { return (kBlockBytes * sb) & ~3; }
STRATA_Q6_HEAD_HD inline constexpr int ql_offset(int lane) { return (lane & 7) * 16; }
STRATA_Q6_HEAD_HD inline constexpr bool pair_hi(int lane) { return (lane & 2) != 0; }
STRATA_Q6_HEAD_HD inline constexpr int qh_pair_offset(int lane) {
    return 128 + (lane & 4) * 8 + (lane & 1) * 16 + (lane & 2) * 4;
}
STRATA_Q6_HEAD_HD inline uint32_t align_word(uint32_t lo, uint32_t hi, bool shift) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __funnelshift_r(lo, hi, shift ? 16 : 0);
#else
    return shift ? (lo >> 16) | (hi << 16) : lo;
#endif
}
#undef STRATA_Q6_HEAD_HD

constexpr int pack_selector(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7) {
    return a0 | (a1 << 3) | (a2 << 6) | (a3 << 9) | (a4 << 12) | (a5 << 15) | (a6 << 18) | (a7 << 21);
}
inline constexpr int kPair = pack_selector(2, 3, 0, 1, 6, 7, 4, 5);
inline constexpr int kAhead = pack_selector(1, 2, 3, 4, 5, 6, 7, 0);
inline constexpr int kFirst = pack_selector(0, 0, 0, 0, 0, 0, 0, 0);
constexpr int selector_lane(int selector, int lane8) { return (selector >> (3 * lane8)) & 7; }

}  // namespace strata::kernels::q6_head_dpp

namespace strata::kernels {
// Exact alternate fetch in the native (unchanged GGUF rows) Q6 W32 head. The
// caller owns NT/option selection. Returns false before launching on an
// incompatible GPU, shape or alignment.
bool rdna_q6_head_dpp_mmvq(const void* weights, const void* xq, float* logits,
                          int n_in, int n_out, int ncols, void* stream);
}  // namespace strata::kernels

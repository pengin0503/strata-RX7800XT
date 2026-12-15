// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
#pragma once

namespace strata::kernels::hc_up_pair {

inline constexpr int kColumns = 32;
inline constexpr int kThreads = kColumns * 4 * 4;

inline constexpr bool eligible(bool requested, bool gfx1101, int rows, int n, int hc, int lr,
                               bool stream, bool fine) {
    return requested && gfx1101 && rows >= 1 && rows <= 3 && n == 2048 && hc == 4 && lr == 256 && !stream && !fine;
}

inline constexpr bool separate_pack(bool pack, bool counter, bool paired) {
    return pack && !counter && !paired;
}

#if defined(__HIPCC__)
#define STRATA_HC_UP_HD __host__ __device__
#else
#define STRATA_HC_UP_HD
#endif

STRATA_HC_UP_HD inline constexpr int row(int thread, int block, int cols, int n) {
    const int rr = thread / 4;
    return (rr / cols) * n + block * cols + rr % cols;
}

template<bool Vec4>
STRATA_HC_UP_HD inline constexpr int sum_offset(int step) {
    // The aligned gfx1101 MMVQ quantizer first sums float4 pairs;
    // its remaining XOR distances (4,2,1) count groups of four.
    if constexpr (Vec4) return step < 2 ? 1 << step : 16 >> (step - 2);
    return 16 >> step;
}

#undef STRATA_HC_UP_HD
}  // namespace strata::kernels::hc_up_pair

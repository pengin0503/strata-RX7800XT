// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
#pragma once

namespace strata::kernels::hc_down_pair {

inline constexpr int kBaseThreads = 256;
inline constexpr int kWave = 32;
inline constexpr int kPairThreads = 2 * kBaseThreads;

#if defined(__HIPCC__)
#define STRATA_HC_PAIR_HD __host__ __device__
#else
#define STRATA_HC_PAIR_HD
#endif

STRATA_HC_PAIR_HD inline constexpr int wave_count(bool pair) {
    return (pair ? kPairThreads : kBaseThreads) / kWave;
}

// New wave groups share the original staging lanes; changing their summation
// or increasing the reduction width would change the normalization arithmetic.
STRATA_HC_PAIR_HD inline constexpr bool stage_lane(bool pair, int thread) {
    return !pair || thread < kBaseThreads;
}

STRATA_HC_PAIR_HD inline constexpr int first_row(int group, int wave, int rows_per_wave, int waves) {
    return (group * waves + wave) * rows_per_wave;
}

#undef STRATA_HC_PAIR_HD

inline constexpr int group_count(int rows, int rows_per_wave, int waves) {
    const int tile = rows_per_wave * waves;
    return (rows + tile - 1) / tile;
}

inline constexpr bool can_pair(bool requested, bool gfx1101, int T, int n, int hc, int lr, int rows_per_wave) {
    return requested && gfx1101 && T == 1 && n == 2048 && hc == 4 && lr == 256 && rows_per_wave == 2;
}

}  // namespace strata::kernels::hc_down_pair

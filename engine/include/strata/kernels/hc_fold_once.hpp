// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "strata/kernels/hc_up_exact_q8.hpp"
#include <cmath>
#include <cstdint>

namespace strata::kernels::hc_fold_once {

// Select by full verifier window, never by the width of a split group.
// Neither switch admits final head, draft network, stage split, batch or Prefill.
inline bool requested(const char* single, const char* multi, int rows, bool batch,
                      int64_t begin, int64_t end, int64_t layers) {
    const char* flag = rows == 1 ? single : multi;
    return rows >= 1 && rows <= 3 && flag && flag[0] == '1' && !flag[1] && !batch &&
           begin == 0 && end == 40 && layers == 40;
}

inline constexpr bool permitted(hc_up_exact_q8::Reader reader, bool gfx1101, bool fp16, bool scaled,
                                int n, int hc, int lr) {
    // Use the strictest existing policy even with canonical BF16 Up.
    return !fp16 && !scaled && reader.accepts(gfx1101, n, hc, lr, true);
}

// A launch check is not a timing or parity result. Require each half in
// each layer exactly once per group within one record_window. In particular
// a split T=3 window needs both its two-row and its one-row dispatches.
struct Receipt {
    uint64_t seen[2][2]{};
    bool invalid = false;
    void record(int64_t layer, int half, int group = 0) {
        if (layer < 0 || layer >= 40 || half < 0 || half > 1 || group < 0 || group > 1) {
            invalid = true;
            return;
        }
        const uint64_t bit = uint64_t{1} << layer;
        if (seen[group][half] & bit) invalid = true;
        seen[group][half] |= bit;
    }
    bool complete(int groups = 1) const {
        constexpr uint64_t all = (uint64_t{1} << 40) - 1;
        const uint64_t second = groups == 2 ? all : 0;
        return !invalid && (groups == 1 || groups == 2) && seen[0][0] == all && seen[0][1] == all &&
               seen[1][0] == second && seen[1][1] == second;
    }
};

// Swift: store four injection gates per row AFTER all rows' sums of squares.
// Producer CTAs may run in any order; never borrow another row's input.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr int gate_index(int rows, int row, int channel) {
    return 8 * rows + 4 * row + channel;
}

template<int Stride>
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
float reduce(const float* p, const float* rs) {
    float s = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int c = 0; c < 4; ++c)
        s = fmaf(rs[c], p[2*c*Stride] + p[(2*c+1)*Stride], s);
    return s;
}

}  // namespace strata::kernels::hc_fold_once

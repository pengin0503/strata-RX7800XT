// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "strata/kernels/hc_up_exact_q8.hpp"
#include <cmath>
#include <cstdint>

namespace strata::kernels::hc_fold_once {

// The full verifier window, NOT an internal slice that happens to have
// one row. No MTP, final head, split stage, batch or prefill call opts in.
inline bool requested(const char* flag, int rows, bool batch, int64_t begin, int64_t end, int64_t layers) {
    return flag && flag[0] == '1' && !flag[1] && rows == 1 && !batch &&
           begin == 0 && end == 40 && layers == 40;
}

inline constexpr bool permitted(hc_up_exact_q8::Reader reader, bool gfx1101, bool fp16, bool scaled,
                                int n, int hc, int lr) {
    // Use the strictest existing policy even with canonical BF16 Up.
    return !fp16 && !scaled && reader.accepts(gfx1101, n, hc, lr, true);
}

// A launch check is not a timing or parity result. Require each half in
// each layer exactly once within one record_window; a partial graph or
// extra passes of a subset must not count as a complete 80-read trial.
struct Receipt {
    uint64_t seen[2]{};
    bool invalid = false;
    void record(int64_t layer, int half) {
        if (layer < 0 || layer >= 40 || half < 0 || half > 1) { invalid = true; return; }
        const uint64_t bit = uint64_t{1} << layer;
        if (seen[half] & bit) invalid = true;
        seen[half] |= bit;
    }
    bool complete() const {
        constexpr uint64_t all = (uint64_t{1} << 40) - 1;
        return !invalid && seen[0] == all && seen[1] == all;
    }
};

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

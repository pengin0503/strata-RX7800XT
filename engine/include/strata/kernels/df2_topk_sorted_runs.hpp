#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "strata/kernels/df2_topk_lane.hpp"
#include <cstdint>
#include <climits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_DF2_RUN_HD __host__ __device__ __forceinline__
#else
#define STRATA_DF2_RUN_HD inline
#endif

namespace strata::kernels {
// One cursor per sorted run. Only the global winning run advances.
// A negative index marks an exhausted/invalid run in existing partial top-k.
struct Df2RunHead {
    int cursor = 0;
    Df2LaneWinner value{};
    STRATA_DF2_RUN_HD void load(const float* scores, const int32_t* ids, int width) {
        value = {};
        if (cursor < width && ids[cursor] >= 0)
            value.offer(scores[cursor], ids[cursor]);
    }
    STRATA_DF2_RUN_HD void advance(const float* scores, const int32_t* ids, int width) {
        ++cursor;
        load(scores, ids, width);
    }
    STRATA_DF2_RUN_HD bool valid() const {
        return value.index != INT_MAX;
    }
};
} // namespace strata::kernels

#undef STRATA_DF2_RUN_HD

#pragma once

#include <cmath>
#include <cstdint>

namespace strata::glimmer::draft_topk {

#if defined(__HIPCC__)
#define DF2_TOPK_INLINE __device__ __forceinline__
#else
#define DF2_TOPK_INLINE inline
#endif

struct Candidate {
    float value;
    int32_t index;
};

DF2_TOPK_INLINE bool better(Candidate a, Candidate b) {
    if (a.index < 0 || std::isnan(a.value)) return false;
    if (b.index < 0 || std::isnan(b.value)) return true;
    return a.value > b.value || (a.value == b.value && a.index < b.index);
}

struct MergeLane {
    Candidate items[4];

    DF2_TOPK_INLINE Candidate best() const {
        Candidate result{-INFINITY, -1};
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (int i = 0; i < 4; ++i) {
            if (better(items[i], result)) result = items[i];
        }
        return result;
    }

    // Pass 1 emits each valid ID at most once across disjoint partitions.
    DF2_TOPK_INLINE void remove(int32_t index) {
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (int i = 0; i < 4; ++i) {
            if (items[i].index == index) items[i].index = -1;
        }
    }
};

#undef DF2_TOPK_INLINE
} // namespace strata::glimmer::draft_topk

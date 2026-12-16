#pragma once

#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_DF2_INLINE __host__ __device__ __forceinline__
#else
#define STRATA_DF2_INLINE inline
#endif

namespace strata::kernels {

struct Df2LaneWinner {
    float score = -std::numeric_limits<float>::infinity();
    int index = std::numeric_limits<int>::max();

    STRATA_DF2_INLINE void offer(float v, int i) {
        if (v > score || (v == score && i < index)) {
            score = v;
            index = i;
        }
    }
};

// A part workgroup partitions candidates by their low eight index bits.
// Its previous winner remains valid until this stripe loses an entry.
STRATA_DF2_INLINE Df2LaneWinner df2_scan_lane(const float* v, int entries, int lane) {
    Df2LaneWinner best;
    for (int i = lane; i < entries; i += 256) best.offer(v[i], i);
    return best;
}

}  // namespace strata::kernels

#undef STRATA_DF2_INLINE

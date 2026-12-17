#pragma once
#include <cmath>

namespace strata::kernels {
inline constexpr int kQsaMergeOwnerMinChunks = 32;

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
bool qsa_merge_owner_active(int chunks) {
    return chunks >= kQsaMergeOwnerMinChunks;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
float qsa_merge_owner_fold(float lsum, const float* lengths, const float* weights, int n) {
    // This is a left fold in chronological chunk order, never a parallel
    // reduction. Negative-weight entries do not consume their partials.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
    for (int i = 0; i < n; ++i) {
        const float w = weights[i];
        if (w >= 0.0f) lsum = fmaf(lengths[i], w, lsum);
    }
    return lsum;
}
}  // namespace strata::kernels

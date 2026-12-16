#pragma once

namespace strata::prefill {

// WMMA places even/odd cells in opposite half-waves. Send only
// tile 1's evens and tile 0's odds to their peer. Both half-waves
// now own both components, low for tile 0 and high for tile 1.
struct H11pPair { float even, odd; };
template<class Exchange>
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
H11pPair h11p_fold_pair(float a, float b, int hi, Exchange exchange) {
    const float peer = exchange(hi ? a : b);
    return {hi ? peer : a, hi ? b : peer};
}

// Given one lane's first 32 values, stage its slice of a 64-value K
// step. v is an aligned eight-half word in the device path.
template<class Word>
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void h11p_copy_b_stage(Word* out, const Word* in, int stage) {
#if defined(__HIPCC__)
#pragma unroll
#endif
    for (int v = 0; v < 4; ++v) out[v] = in[8 * stage + v];
}

#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr bool h11p_b_live(int row, int rows) { return row < rows; }

// Fill only the inactive columns of B with neutral data. In WMMA
// independent B columns produce independent output rows; the padding
// entries never contribute to any output row that will be stored.
template<class Word>
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void h11p_copy_b_live(Word* out, const Word* in, int stage, bool live) {
    if (live) {
        h11p_copy_b_stage(out, in, stage);
    } else {
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (int i = 0; i < 4; ++i) out[i] = Word{};
    }
}

}  // namespace strata::prefill

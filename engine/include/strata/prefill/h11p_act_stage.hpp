#pragma once

namespace strata::prefill {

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

}  // namespace strata::prefill

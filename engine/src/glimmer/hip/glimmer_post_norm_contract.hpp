#pragma once
#include <cstdint>
#include <cstddef>
#include <cmath>

namespace strata::glimmer::df2_hip {
// Explicit policy: rounding for a packed consumer must not depend on
// whether a materialized F16 tensor has a live reader. Legacy mode still
// supports the measured paths whose quantizer consumes F32 when no F16
// destination was supplied.
template<bool ForceHalf, typename Round, typename Expand>
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#else
inline
#endif
float postnorm_i8_input(float y,uint16_t* out,Round round,Expand expand) {
    if(ForceHalf || out) {
        const auto h=round(y);
        if(out)*out=h;
        return expand(h);
    }
    return y;
}
// I8 projection scales are block-major across rows, regardless of
// whether their producer first materializes an F16 activation.
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#endif
constexpr size_t packed_activation_scale_index(int block,int rows,int row) {
    return static_cast<size_t>(block)*rows+row;
}
// Preserve the existing glimmer_silu_mul_exp2 arithmetic and cutoff.
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#else
inline
#endif
float packed_silu_value(float g,float up) {
    constexpr float log2e=1.44269504088896340736f;
    const float silu=(g< -88.0f)?0.0f:((g>88.0f)?g:g/(1.0f+exp2f(-g*log2e)));
    return silu*up;
}
} // namespace strata::glimmer::df2_hip

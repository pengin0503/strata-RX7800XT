#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>
#include "glimmer_kv_slot.hpp"

#if defined(__HIPCC__) || defined(__HIP__)
#define STRATA_ROPE_HD __host__ __device__ __forceinline__
#else
#define STRATA_ROPE_HD inline
#endif
namespace strata::glimmer::rope_phase {
// Every row of a linear prompt/decode chunk uses the same base position
// and arithmetic regardless of how many Q/K heads later consume it.
STRATA_ROPE_HD constexpr int32_t linear_position(int32_t base,uint32_t row) {
    const int64_t p=static_cast<int64_t>(base)+row;
    return base<0||p>INT32_MAX?-1:static_cast<int32_t>(p);
}
STRATA_ROPE_HD constexpr size_t phase_index(uint32_t row,int32_t pair) {
    return static_cast<size_t>(row)*64+pair;
}
STRATA_ROPE_HD float phase_angle(float theta,int32_t pos,int32_t pair) {
    const float freq=exp2f(theta*static_cast<float>(pair));
    return static_cast<float>(pos)*freq;
}
// Same slot map as original scalar and batched linear QK norm.
// Global compressed storage uses the existing negative-capacity sentinel.
STRATA_ROPE_HD constexpr int32_t linear_kv_slot(int32_t pos,int32_t cap,bool swa) {
    if(pos<0||(swa&&cap<=0))return -1;
    if(!swa)return glimmer_global_store_slot(pos,cap);
    const bool pow2=(cap&(cap-1))==0;
    return pow2?pos&(cap-1):pos%cap;
}
struct Pair { float first,second; };
STRATA_ROPE_HD Pair rotate(float y0,float y1,float s,float c) {
    return {y0*c-y1*s,y1*c+y0*s};
}
} // namespace strata::glimmer::rope_phase
#undef STRATA_ROPE_HD

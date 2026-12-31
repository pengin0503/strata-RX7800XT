#pragma once
#include <cstddef>
#include <cmath>
#include <cstdint>

namespace strata::glimmer::df2_hip::shared_row {

// Keep the original absolute ownership and ascending reduction order.
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#endif
constexpr int32_t first_owned_split(int32_t begin, int32_t id, int32_t count) noexcept {
    const int32_t rem = begin % count;
    return begin + (id >= rem ? id - rem : id + count - rem);
}

// The combine kernel checks the denominator before reading either the
// maximum or the output vector. All threads of a workgroup return together.
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#endif
constexpr bool publish_empty_split(int last, float* weights, int base, int rows,
                                   int head, int lane, int count, int id) noexcept {
    // A split owns id, id + count, ... . Reject the empty upper range
    // before doing any division. A wrapped window keeps its usual loop.
    if (id <= last) return false;
    if (lane < rows) {
        const size_t index = (static_cast<size_t>(base + lane) * 32 + head) * count + id;
        weights[index] = 0.0f;
    }
    return true;
}

// Linear, single-query decode uses exactly the same absolute 64-key owners.
// Clip a tile before the hot loop rather than repeat visibility branches for
// every valid key. No rotation, split count or reduction order is changed.
struct SingleRowSpan {
    int lo{},hi{},first{},last{-1};
    bool valid{};
#if defined(__HIPCC__) || defined(__HIP__)
    __host__ __device__ __forceinline__
#endif
    constexpr bool active() const noexcept { return valid && first<=last; }
};
struct SingleRowTile { int begin{}, end{}; };
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#endif
constexpr SingleRowSpan single_row_span(int pos,int swa,int window,int capacity,int splits,int id) {
    if(capacity<=0 || splits<=0 || id<0 || id>=splits || (swa && (window<=0 || window>capacity || pos==INT32_MAX)))return {};
    int hi=pos<0?0:pos;
    if(!swa && hi>=capacity)hi=capacity-1;
    const int lo=swa && hi>=window?hi-window+1:0;
    return {lo,hi,first_owned_split(lo/64,id,splits),hi/64,true};
}
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#endif
constexpr SingleRowTile single_row_tile(SingleRowSpan p,int start) {
    const int begin=start<p.lo?p.lo:start;
    const int end=static_cast<int64_t>(start)+16>static_cast<int64_t>(p.hi)+1?p.hi+1:start+16;
    return {begin,end};
}
// A split's softmax scale factors depend only on its statistics, never
// the output dimension. Four contiguous components can share them rather
// than recompute the same exponential chain in four waves. Preserve each
// component's exact ascending operation order and empty split handling.
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#else
inline
#endif
float merge_ordered_partial4(const float* o,const float* pm,const float* pl,
        int splits,int stride,float (&acc)[4]) {
    constexpr float log2e=1.44269504088896340736f;
    float m=-1e30f,l=0.0f;
    for(int d=0;d<4;d++)acc[d]=0.0f;
    for(int s=0;s<splits;s++){
        const float ls=pl[s];
        if(ls==0.0f)continue;
        const float ms=pm[s],mn=fmaxf(m,ms);
        const float a0e=(m-mn)*log2e,a1e=(ms-mn)*log2e;
        const float a0=(l==0.0f||a0e< -126.9f)?0.0f:exp2f(a0e);
        const float a1=a1e< -126.9f?0.0f:exp2f(a1e);
#if defined(__HIPCC__) || defined(__HIP__)
#pragma unroll
#endif
        for(int d=0;d<4;d++)acc[d]=acc[d]*a0+o[static_cast<size_t>(s)*stride+d]*a1;
        l=l*a0+ls*a1;m=mn;
    }
    return l;
}
// Four contiguous components per lane; eight adjacent lanes cover
// exactly one 32-element packed activation group.
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#else
inline
#endif
float packed_absmax4(const float* v) {
    return fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3])));
}
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#endif
constexpr size_t packed_scale_index(int qh,int lane,int row,int rows) {
    return (static_cast<size_t>(qh)*4+lane/8)*rows+row;
}
} // namespace strata::glimmer::df2_hip::shared_row

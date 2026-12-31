#pragma once
#include <cstddef>
#include <cstdint>
namespace strata::kernels {
// Whole 256-value Q2_K blocks, no scale approximation and no repacking.
// Each group's two 16-value halves have independent scale/min.
template<class HalfLoad,class Store>
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__
#else
inline
#endif
void dense_q2_k_group(const uint8_t* row,int group,HalfLoad half,Store store) {
    const auto* b=row+std::size_t(group/8)*84;
    const int g=group%8, shift=2*(g%4);
    const float d=half(b+80), minimum=half(b+82);
    const auto* q=b+16+32*(g/4);
    const float d0=d*(b[2*g]&15), m0=minimum*(b[2*g]>>4);
    const float d1=d*(b[2*g+1]&15), m1=minimum*(b[2*g+1]>>4);
    for (int j=0;j<16;++j) {
        store(j,d0*((q[j]>>shift)&3)-m0);
        store(j+16,d1*((q[j+16]>>shift)&3)-m1);
    }
}
}

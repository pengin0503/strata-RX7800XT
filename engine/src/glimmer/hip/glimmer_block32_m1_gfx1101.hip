// Opt-in scalar-row WMMA: exact block32 weights and F16 activation,
// direct live A fragment replaces padded LDS and workgroup barriers.
#include "glimmer_block32_tile16_projection.cuh"
#include <type_traits>
namespace strata::glimmer::hip_common {
extern "C" __global__ __launch_bounds__(128)
void glimmer_q8_tile16_m1_direct_kernel(const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,float* __restrict__ Y,int M,int N,int K,
    float output_mult,float softcap) {
  constexpr int kRows=16;
  constexpr bool kQ4=false;
  constexpr bool kDirectM1=true;
#include "glimmer_block32_tile16_projection.inl"
}
extern "C" __global__ __launch_bounds__(128)
void glimmer_q4_0_tile16_m1_direct_kernel(const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,float* __restrict__ Y,int M,int N,int K,
    float output_mult,float softcap) {
  constexpr int kRows=16;
  constexpr bool kQ4=true;
  constexpr bool kDirectM1=true;
#include "glimmer_block32_tile16_projection.inl"
}
} // namespace strata::glimmer::hip_common

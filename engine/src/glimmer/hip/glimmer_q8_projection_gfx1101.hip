// Separate opt-in Q8 KFD code object; common body retains old WMMA order.
#include "glimmer_block32_tile16_projection.cuh"
#include <type_traits>
namespace strata::glimmer::hip_common {
extern "C" __global__ __launch_bounds__(128)
void glimmer_q8_tile16_m32_kernel(const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,float* __restrict__ Y,int M,int N,int K,
    float output_mult,float softcap) {
  constexpr int kRows=32;
  constexpr auto kWire=strata::quant::Type::Q8_0;
  constexpr bool kDirectM1=false;
#include "glimmer_block32_tile16_projection.inl"
}
} // namespace strata::glimmer::hip_common

// Native KFD optional nonlinear/affine block32 Tile16 projections.
#include "glimmer_block32_tile16_projection.cuh"
#include <type_traits>
namespace strata::glimmer::hip_common {
extern "C" __global__ __launch_bounds__(16)
void glimmer_repack_iq4_nl_tile16_kernel(const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,int N,int nb) {
  using Layout=strata::gfx1101::Tile16IQ4NL;
#include "glimmer_block32_nibble_repack.inl"
}
extern "C" __global__ __launch_bounds__(128)
void glimmer_iq4_nl_tile16_m16_kernel(const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,float* __restrict__ Y,int M,int N,int K,
    float output_mult,float softcap) {
  constexpr int kRows=16;
  constexpr auto kWire=strata::quant::Type::IQ4_NL;
  constexpr bool kDirectM1=false;
#include "glimmer_block32_tile16_projection.inl"
}
extern "C" __global__ __launch_bounds__(128)
void glimmer_iq4_nl_tile16_m32_kernel(const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,float* __restrict__ Y,int M,int N,int K,
    float output_mult,float softcap) {
  constexpr int kRows=32;
  constexpr auto kWire=strata::quant::Type::IQ4_NL;
  constexpr bool kDirectM1=false;
#include "glimmer_block32_tile16_projection.inl"
}
extern "C" __global__ __launch_bounds__(128)
void glimmer_iq4_nl_tile16_m1_direct_kernel(const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,float* __restrict__ Y,int M,int N,int K,
    float output_mult,float softcap) {
  constexpr int kRows=16;
  constexpr auto kWire=strata::quant::Type::IQ4_NL;
  constexpr bool kDirectM1=true;
#include "glimmer_block32_tile16_projection.inl"
}
} // namespace strata::glimmer::hip_common

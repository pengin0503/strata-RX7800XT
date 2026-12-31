// Native KFD Q4_0 (symmetric nibble-8) Tile16 repack and FP16 WMMA.
// No raw GGUF layout is passed to a Tile16 projection.
#include "glimmer_block32_tile16_projection.cuh"
#include <type_traits>
namespace strata::glimmer::hip_common {
extern "C" __global__ __launch_bounds__(16)
void glimmer_repack_q4_0_tile16_kernel(const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,int N,int nb) {
  using Layout=strata::gfx1101::Tile16Q4_0;
#include "glimmer_block32_nibble_repack.inl"
}
extern "C" __global__ __launch_bounds__(128)
void glimmer_q4_0_tile16_m16_kernel(const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,float* __restrict__ Y,int M,int N,int K,
    float output_mult,float softcap) {
  constexpr int kRows=16;
  constexpr auto kWire=strata::quant::Type::Q4_0;
  constexpr bool kDirectM1=false;
#include "glimmer_block32_tile16_projection.inl"
}
extern "C" __global__ __launch_bounds__(128)
void glimmer_q4_0_tile16_m32_kernel(const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,float* __restrict__ Y,int M,int N,int K,
    float output_mult,float softcap) {
  constexpr int kRows=32;
  constexpr auto kWire=strata::quant::Type::Q4_0;
  constexpr bool kDirectM1=false;
#include "glimmer_block32_tile16_projection.inl"
}
} // namespace strata::glimmer::hip_common

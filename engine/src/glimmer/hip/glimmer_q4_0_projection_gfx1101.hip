// Native KFD Q4_0 (symmetric nibble-8) Tile16 repack and FP16 WMMA.
// No raw GGUF layout is passed to a Tile16 projection.
#include "glimmer_block32_tile16_projection.cuh"
#include <type_traits>
namespace strata::glimmer::hip_common {
extern "C" __global__ __launch_bounds__(16)
void glimmer_repack_q4_0_tile16_kernel(const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,int N,int nb) {
  using Layout=strata::gfx1101::Tile16Q4_0;
  const int grp=blockIdx.x,kb=blockIdx.y,lane16=threadIdx.x,row=grp*16+lane16;
  if(!src||!dst||row>=N||kb>=nb||lane16>=16)return;
  const uint8_t* in=src+(size_t(row)*nb+kb)*Layout::raw_superblock_bytes;
  uint8_t* out=dst+(size_t(grp)*nb+kb)*Layout::supertile_bytes;
#pragma unroll
  for(int s=0;s<8;++s) {
    const uint8_t* b=in+size_t(s)*Layout::raw_block_bytes;
    uint8_t* tile=out+size_t(s)*Layout::subtile_bytes;
    uint16_t d;__builtin_memcpy(&d,b,2);reinterpret_cast<uint16_t*>(tile)[lane16]=d;
    uint4 q;__builtin_memcpy(&q,b+2,16);
    reinterpret_cast<uint4*>(tile+Layout::scale_plane_bytes)[lane16]=q;
  }
}
extern "C" __global__ __launch_bounds__(128)
void glimmer_q4_0_tile16_m16_kernel(const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,float* __restrict__ Y,int M,int N,int K,
    float output_mult,float softcap) {
  constexpr int kRows=16;
  constexpr bool kQ4=true;
  constexpr bool kDirectM1=false;
#include "glimmer_block32_tile16_projection.inl"
}
extern "C" __global__ __launch_bounds__(128)
void glimmer_q4_0_tile16_m32_kernel(const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,float* __restrict__ Y,int M,int N,int K,
    float output_mult,float softcap) {
  constexpr int kRows=32;
  constexpr bool kQ4=true;
  constexpr bool kDirectM1=false;
#include "glimmer_block32_tile16_projection.inl"
}
} // namespace strata::glimmer::hip_common

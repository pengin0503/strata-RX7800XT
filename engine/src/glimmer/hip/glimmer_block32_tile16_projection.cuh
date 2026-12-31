#pragma once
// Native KFD 32-element block FP16 WMMA fragment helpers.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include "glimmer_device_common.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/common/gfx1101_tile16_block32.hpp"

namespace strata::glimmer::hip_common {
using Q8Frag=gfx_half16_t;
using Acc=float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ Q8Frag exchange_q8_frag(Q8Frag v) {
  union {Q8Frag h;uint32_t u[8];} src,dst;
  src.h=v;
#pragma unroll
  for(int j=0;j<8;++j)dst.u[j]=strata::gfx1101::wave32::dpp_xor_b32<16>(src.u[j],src.u[j]);
  return dst.h;
}
// Same half16 fragment as load_half16_lds, but only the one real M1
// activation row is read. Other WMMA A rows receive the original zero pad.
__device__ __forceinline__ Q8Frag load_block32_m1_a(
    const uint16_t* src,bool live) {
    union {Q8Frag h;uint4 u[2];} frag;
    if(live){
        const uint4* p=reinterpret_cast<const uint4*>(src);
        frag.u[0]=p[0];frag.u[1]=p[1];
    }else{
        frag.u[0]={0u,0u,0u,0u};frag.u[1]={0u,0u,0u,0u};
    }
    return frag.h;
}
} // namespace strata::glimmer::hip_common

#pragma once
// Native KFD 32-element block FP16 WMMA fragment helpers.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include "glimmer_device_common.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/common/gfx1101_tile16_block32.hpp"
#include "strata/quant/iq4nl_codebook.h"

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
// IQ4_NL four signed bytes from four nibble indices. Codebook words are
// compile-time packed from the canonical generated table. RDNA3 v_perm
// needs only three lookups, not four dynamically indexed memory loads.
constexpr uint32_t iq4nl_word(uint32_t group) noexcept {
    constexpr int8_t codes[]={STRATA_IQ4NL_CODEBOOK_VALUES};
    uint32_t result=0;
    for(uint32_t i=0;i<4;++i)result|=uint32_t(uint8_t(codes[group*4+i]))<<(8*i);
    return result;
}
static_assert(iq4nl_word(0)==0xBFAD9881u&&iq4nl_word(1)==0xF6EADDCFu&&
              iq4nl_word(2)==0x26190D01u&&iq4nl_word(3)==0x71594535u);
__device__ __forceinline__ uint32_t iq4nl_lookup_four(uint32_t nibbles) {
    constexpr uint32_t c0=iq4nl_word(0),c1=iq4nl_word(1),
                       c2=iq4nl_word(2),c3=iq4nl_word(3);
    const uint32_t index=nibbles&0x07070707u;
    const uint32_t lo=__builtin_amdgcn_perm(c1,c0,index);
    const uint32_t hi=__builtin_amdgcn_perm(c3,c2,index);
    return __builtin_amdgcn_perm(hi,lo,0x03020100u|((nibbles&0x08080808u)>>1));
}
} // namespace strata::glimmer::hip_common

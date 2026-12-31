// Optional native KFD same-codec block32 gate/up operator. Separate module
// preserves all default projection code objects. Each accumulator follows
// exactly the standalone WMMA order; the epilogue matches separate F16 SiLU.
#include "glimmer_block32_tile16_projection.cuh"
namespace strata::glimmer::hip_common {
template<strata::quant::Type kWire>
__device__ __forceinline__ Q8Frag block32_gu_frag(const uint8_t* sub,int lane,int lane16,int hi) {
  using Layout=strata::gfx1101::Tile16Block32<kWire>;
  constexpr bool kQ4=kWire!=strata::quant::Type::Q8_0;
#include "glimmer_block32_dequant_frag.inl"
  return b0;
}
template<strata::quant::Type Wire,int BM,bool Direct>
__device__ __forceinline__ void block32_gu(const uint8_t* Wg,const uint8_t* Wu,
    const uint16_t* X,uint16_t* Y,int M,int N,int K) {
  using Layout=strata::gfx1101::Tile16Block32<Wire>;
  if(!Wg||!Wu||!X||!Y||M<=0||N<=0||N%16||K<=0||K%256||blockIdx.z!=0u)return;
  if constexpr(Direct)if(M!=1||blockIdx.y!=0u)return;
  __shared__ _Float16 s_X[BM][264];
  const int tid=threadIdx.x,wave=tid>>5,lane=tid&31,lane16=lane&15,hi=lane>>4;
  const int grp=blockIdx.x*4+wave,n_row=grp*16+lane16,m_base=blockIdx.y*BM;
  const int nb=K/256;
  Acc gate[BM/16]{},up[BM/16]{};
  for(int kb=0;kb<nb;++kb) {
    const int k_base=kb*256;
    if constexpr(!Direct) {
      for(int idx=tid;idx<BM*32;idx+=128) {
        const int mr=idx>>5,kc=(idx&31)<<3,gm=m_base+mr;
        uint4 v={0u,0u,0u,0u};
        if(gm<M)v=*reinterpret_cast<const uint4*>(X+size_t(gm)*K+k_base+kc);
        *reinterpret_cast<uint4*>(&s_X[mr][kc])=v;
      }
      __syncthreads();
    }
    if(grp*16<N) {
      const size_t base=(size_t(grp)*nb+kb)*Layout::supertile_bytes;
#pragma unroll 1
      for(int s=0;s<8;++s) {
        const size_t off=base+size_t(s)*Layout::subtile_bytes;
        const auto bg=block32_gu_frag<Wire>(Wg+off,lane,lane16,hi);
        const auto bg1=exchange_q8_frag(bg);
        const auto bu=block32_gu_frag<Wire>(Wu+off,lane,lane16,hi);
        const auto bu1=exchange_q8_frag(bu);
        const int k0=hi?16:0,k1=hi?0:16;
#pragma unroll
        for(int mt=0;mt<BM/16;++mt) {
          Q8Frag a0,a1;
          if constexpr(Direct) {
            const uint16_t* a=X+k_base+s*32;
            a0=load_block32_m1_a(a+k0,lane16==0);
            a1=load_block32_m1_a(a+k1,lane16==0);
          } else {
            const _Float16* a=s_X[mt*16+lane16]+s*32;
            a0=load_half16_lds(a+k0);
            a1=load_half16_lds(a+k1);
          }
          gate[mt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,bg,gate[mt]);
          up[mt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,bu,up[mt]);
          gate[mt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,bg1,gate[mt]);
          up[mt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,bu1,up[mt]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    if constexpr(!Direct)__syncthreads();
  }
  if(n_row<N) {
#pragma unroll
    for(int mt=0;mt<BM/16;++mt) {
#pragma unroll
      for(int vg=0;vg<8;++vg) {
        const int gm=m_base+mt*16+vg*2+hi;
        if(gm<M) {
          // Do not sanitize nonfinite accumulators. The legacy standalone
          // silu_mul_batched_f16_kernel preserves these IEEE outcomes.
          const float g=gate[mt][vg];
          const float silu=(g<-88.f)?0.f:((g>88.f)?g:g/(1.f+exp2f(-g*1.44269504088896340736f)));
          Y[size_t(gm)*N+n_row]=__half_as_ushort(__float2half(silu*up[mt][vg]));
        }
      }
    }
  }
}
#define BLOCK32_GU(NAME,WIRE,SUFFIX,BM,DIRECT) \
extern "C" __global__ __launch_bounds__(128) \
void glimmer_##NAME##_gu_##SUFFIX##_kernel(const uint8_t* __restrict__ gate, \
    const uint8_t* __restrict__ up,const uint16_t* __restrict__ x,uint16_t* __restrict__ out, \
    int m,int n,int k,uint32_t) {block32_gu<strata::quant::Type::WIRE,BM,DIRECT>(gate,up,x,out,m,n,k);}
#define BLOCK32_GU_SET(NAME,WIRE) \
    BLOCK32_GU(NAME,WIRE,m16,16,false) \
    BLOCK32_GU(NAME,WIRE,m32,32,false) \
    BLOCK32_GU(NAME,WIRE,m1_direct,16,true)
BLOCK32_GU_SET(q8,Q8_0)
BLOCK32_GU_SET(q4_0,Q4_0)
BLOCK32_GU_SET(iq4_nl,IQ4_NL)
BLOCK32_GU_SET(q4_1,Q4_1)
#undef BLOCK32_GU_SET
#undef BLOCK32_GU
} // namespace strata::glimmer::hip_common

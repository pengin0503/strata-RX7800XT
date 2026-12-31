// Shared entry body: kRows=16/32, kQ4 selects exact wire layout at compile time.
  constexpr int BM=kRows,STRIDE=264;
  using Layout=std::conditional_t<kQ4,strata::gfx1101::Tile16Q4_0,strata::gfx1101::Tile16Q8>;
  __shared__ _Float16 s_X[BM][STRIDE];
  const int tid=threadIdx.x,wave=tid>>5,lane=tid&31,lane16=lane&15,hi=lane>>4;
  const int grp=blockIdx.x*4+wave,n_row=grp*16+lane16,m_base=blockIdx.y*BM;
  if(!W||!X||!Y||M<=0||N<=0||K<=0||K%256)return;
  if constexpr(kDirectM1)if(M!=1||blockIdx.y!=0u||gridDim.z!=1u)return;
  const int nb=K/256,sk=blockIdx.z,split=gridDim.z;
  const int kb_beg=(int64_t(nb)*sk)/split,kb_end=(int64_t(nb)*(sk+1))/split;
  const uint8_t* w_grp=(grp*16<N)?W+size_t(grp)*nb*Layout::supertile_bytes:nullptr;
  Acc acc[BM/16]{};
  for(int kb=kb_beg;kb<kb_end;++kb) {
    const int k_base=kb*256;
    if constexpr(!kDirectM1) {
    for(int idx=tid;idx<BM*32;idx+=128) {
      const int mr=idx>>5,kc=(idx&31)<<3,gm=m_base+mr;
      uint4 v={0u,0u,0u,0u};
      if(gm<M)v=*reinterpret_cast<const uint4*>(X+size_t(gm)*K+k_base+kc);
      *reinterpret_cast<uint4*>(&s_X[mr][kc])=v;
    }
    __syncthreads();
    }
    if(w_grp) {
      const uint8_t* super=w_grp+size_t(kb)*Layout::supertile_bytes;
#pragma unroll 1
      for(int s=0;s<8;++s) {
        const uint8_t* sub=super+size_t(s)*Layout::subtile_bytes;
        const float raw=__half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(sub)[lane16]));
        const float d=isfinite(raw)?raw:0.f;
        const uint4 q16=reinterpret_cast<const uint4*>(sub+Layout::scale_plane_bytes)[kQ4?lane16:lane];
        const uint32_t words[4]={q16.x,q16.y,q16.z,q16.w};
        Q8Frag b0;
#pragma unroll
        for(int j=0;j<4;++j) {
#pragma unroll
          for(int i=0;i<4;++i) {
            if constexpr(kQ4) {
              const int code=static_cast<int>((words[j]>>(i*8+hi*4))&15u)-8;
              b0[j*4+i]=static_cast<_Float16>(d*float(code));
            } else {
              b0[j*4+i]=static_cast<_Float16>(d*float(static_cast<int8_t>(words[j]>>(i*8))));
            }
          }
        }
        const Q8Frag b1=exchange_q8_frag(b0);
        const int k0=hi?16:0,k1=hi?0:16;
#pragma unroll
        for(int mt=0;mt<BM/16;++mt) {
          if constexpr(kDirectM1) {
            const uint16_t* a=X+k_base+s*32;
            const auto a0=load_block32_m1_a(a+k0,lane16==0);
            acc[mt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,b0,acc[mt]);
            const auto a1=load_block32_m1_a(a+k1,lane16==0);
            acc[mt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,b1,acc[mt]);
          } else {
            const _Float16* a=s_X[mt*16+lane16]+s*32;
            acc[mt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(a+k0),b0,acc[mt]);
            acc[mt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(a+k1),b1,acc[mt]);
          }
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    if constexpr(!kDirectM1)__syncthreads();
  }
  if(n_row<N) {
#pragma unroll
    for(int mt=0;mt<BM/16;++mt) {
#pragma unroll
      for(int vg=0;vg<8;++vg) {
        const int gm=m_base+mt*16+vg*2+hi;
        if(gm<M) {
          float v=acc[mt][vg]*output_mult;
          if(isfinite(softcap)&&softcap>0.f) {
            const float z=v/softcap,az=fabsf(z),t=exp2f(-2.8853900817779268f*az);
            v=softcap*((az<0.004f)?z:copysignf((1.f-t)/(1.f+t),z));
          }
          Y[(size_t(sk)*M+gm)*N+n_row]=v;
        }
      }
    }
  }

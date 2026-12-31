// Shared exact dequantized FP16 WMMA fragment. Requires sub/lane/lane16/hi/kWire/kQ4/Layout.
        const float raw=__half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(sub)[lane16]));
        const float d=isfinite(raw)?raw:0.f;
        float mn=0.f;
        if constexpr(Layout::affine) {
          const float raw_min=__half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(sub+Layout::min_plane_offset)[lane16]));
          mn=isfinite(raw_min)?raw_min:0.f;
        }
        const uint4 q16=reinterpret_cast<const uint4*>(sub+Layout::scale_plane_bytes)[kQ4?lane16:lane];
        const uint32_t words[4]={q16.x,q16.y,q16.z,q16.w};
        Q8Frag b0;
#pragma unroll
        for(int j=0;j<4;++j) {
          if constexpr(kWire==strata::quant::Type::IQ4_NL) {
            const uint32_t codes=iq4nl_lookup_four(words[j]>>(hi*4));
#pragma unroll
            for(int i=0;i<4;++i)b0[j*4+i]=static_cast<_Float16>(d*float(static_cast<int8_t>(codes>>(8*i))));
          } else {
#pragma unroll
            for(int i=0;i<4;++i) {
              if constexpr(kWire==strata::quant::Type::Q4_1) {
                const int code=static_cast<int>((words[j]>>(i*8+hi*4))&15u);
                b0[j*4+i]=static_cast<_Float16>(d*float(code)+mn);
              } else if constexpr(kQ4) {
                const int code=static_cast<int>((words[j]>>(i*8+hi*4))&15u)-8;
                b0[j*4+i]=static_cast<_Float16>(d*float(code));
              } else {
                b0[j*4+i]=static_cast<_Float16>(d*float(static_cast<int8_t>(words[j]>>(i*8))));
              }
            }
          }
        }

// Included inside the quant decoder TU: use its scalar oracles and exact wire layouts.
// Q5_0/1 carry one fifth-bit bitmap per block, unlike Q5_K's eight
// high planes reused by 32 channels. Expand that bitmap before widening.
template<bool Affine>
__attribute__((target("avx2")))
void decode_legacy_q5(const void* src,float* dst,int64_t n) {
    using B=std::conditional_t<Affine,block_q5_1,block_q5_0>;
    const auto* p=static_cast<const uint8_t*>(src);
    const auto select=_mm_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1);
    const auto bits=_mm_setr_epi8(1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128);
    for(int64_t i=0;i<n;i+=32,p+=sizeof(B)) {
        const auto h=load_half_bits(p); const auto m=Affine?load_half_bits(p+2):0;
        if(nonfinite_half(h)||nonfinite_half(m)) [[unlikely]] {
            B local; std::memcpy(&local,p,sizeof(B));
            if constexpr(Affine) dequant_q5_1(&local,dst+i,32); else dequant_q5_0(&local,dst+i,32);
            continue;
        }
        const float d=fp16_to_fp32(h),bias=fp16_to_fp32(m);
        const auto packed=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+offsetof(B,qs)));
        for(int half=0;half<2;++half) {
            auto hi=_mm_shuffle_epi8(_mm_cvtsi32_si128(load_half_bits(p+offsetof(B,qh)+2*half)),select);
            hi=_mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hi,bits),bits),_mm_set1_epi8(16));
            const auto lo=_mm_and_si128(half ? _mm_srli_epi16(packed,4):packed,_mm_set1_epi8(15));
            const auto val=_mm_or_si128(lo,hi);
            if constexpr(Affine) {
                const auto scale=_mm256_set1_ps(d), off=_mm256_set1_ps(bias);
                _mm256_storeu_ps(dst+i+16*half,_mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(val)),scale),off));
                _mm256_storeu_ps(dst+i+16*half+8,_mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(val,8))),scale),off));
            } else store_scaled16(_mm_sub_epi8(val,_mm_set1_epi8(16)),_mm256_set1_ps(d),dst+i+half*16);
        }
    }
}

template<bool High>
__attribute__((target("avx2")))
void decode_k45(const void* src,float* dst,int64_t n) {
    using B=std::conditional_t<High,block_q5_K,block_q4_K>;
    const auto* p=static_cast<const uint8_t*>(src);
    for(int64_t i=0;i<n;i+=QK_K,p+=sizeof(B)) {
        const auto h=load_half_bits(p), mh=load_half_bits(p+2);
        if(nonfinite_half(h)||nonfinite_half(mh)) [[unlikely]] {
            B local; std::memcpy(&local,p,sizeof(B));
            if constexpr(High) dequant_q5_K(&local,dst+i,QK_K); else dequant_q4_K(&local,dst+i,QK_K);
            continue;
        }
        const float d=fp16_to_fp32(h), m=fp16_to_fp32(mh);
        for(int group=0;group<8;++group) {
            uint8_t sc,off;
            get_scale_min_k4(group,p+offsetof(B,scales),&sc,&off);
            for(int k=0;k<32;k+=16) {
                const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+offsetof(B,qs)+(group/2)*32+k));
                auto val=_mm_and_si128(group%2 ? _mm_srli_epi16(raw,4):raw,_mm_set1_epi8(15));
                if constexpr(High) {
                    const auto mask=_mm_set1_epi8(static_cast<char>(1u<<group));
                    const auto plane=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+offsetof(B,qh)+k));
                    val=_mm_or_si128(val,_mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(plane,mask),mask),_mm_set1_epi8(16)));
                }
                store_affine16(val,d*sc,m*off,dst+i+group*32+k);
            }
        }
    }
}

__attribute__((target("avx2")))
void decode_sign_bitmap(const void* src,float* dst,int64_t n) {
    const auto* p=static_cast<const uint8_t*>(src);
    const __m256i shifts=_mm256_setr_epi32(31,30,29,28,27,26,25,24);
    for(int64_t i=0;i<n;i+=QK1_0,p+=sizeof(block_q1_0)) {
        const auto d=_mm256_castps_si256(_mm256_set1_ps(fp16_to_fp32(load_half_bits(p))));
        for(int k=0;k<16;++k) {
            const auto v=_mm256_set1_epi32(~p[offsetof(block_q1_0,qs)+k]);
            const auto flip=_mm256_and_si256(_mm256_sllv_epi32(v,shifts),_mm256_set1_epi32(INT32_MIN));
            _mm256_storeu_ps(dst+i+8*k,_mm256_castsi256_ps(_mm256_xor_si256(d,flip)));
        }
    }
}

__attribute__((target("avx2")))
void decode_ternary_plane(const void* src,float* dst,int64_t n) {
    const auto* p=static_cast<const uint8_t*>(src);
    for(int64_t i=0;i<n;i+=QK_K,p+=sizeof(block_tq2_0)) {
        const uint16_t h=load_half_bits(p+offsetof(block_tq2_0,d));
        if(nonfinite_half(h)) [[unlikely]] {
            block_tq2_0 local; std::memcpy(&local,p,sizeof(local)); dequant_tq2_0(&local,dst+i,QK_K); continue;
        }
        const auto scale=_mm256_set1_ps(fp16_to_fp32(h));
        for(int chunk=0;chunk<2;++chunk) for(int k=0;k<32;k+=16) {
            const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+offsetof(block_tq2_0,qs)+32*chunk+k));
            for(int plane=0;plane<4;++plane)
                store_scaled16(_mm_sub_epi8(kquant_plane16(raw,2*plane),_mm_set1_epi8(1)),scale,dst+i+128*chunk+32*plane+k);
        }
    }
}

// Reconstruct IQ1's 11-bit lattice index and add the signed grid delta
// before scaling, just as the scalar oracle does. Load exactly eight
// codebook bytes, never a 16-byte read past its last record.
template<bool Mixed>
__attribute__((target("avx2")))
void decode_iq1_grid(const void* src,float* dst,int64_t n) {
    using B=std::conditional_t<Mixed,block_iq1_m,block_iq1_s>;
    const auto* p=static_cast<const uint8_t*>(src);
    for (int64_t i=0;i<n;i+=QK_K,p+=sizeof(B)) {
        uint16_t scales[4]{},h;
        if constexpr(Mixed) {
            std::memcpy(scales,p+offsetof(B,scales),sizeof(scales));
            h=(scales[0]>>12)|((scales[1]>>8)&0xf0)|((scales[2]>>4)&0xf00)|(scales[3]&0xf000);
        } else h=load_half_bits(p+offsetof(B,d));
        const float raw_scale=fp16_to_fp32(h); // retain the scalar half conversion, including FP exceptions
        const float d=std::isfinite(raw_scale) ? raw_scale : 0.f;
        for (int sub=0;sub<8;++sub) {
            const uint16_t high=load_half_bits(p+offsetof(B,qh)+sub*2);
            for(int l=0;l<4;++l) {
                int sc,top; bool neg;
                if constexpr(Mixed) {
                    sc=(scales[sub/2]>>(6*(sub%2)+3*(l/2)))&7;
                    const unsigned nibble=high>>(4*l);
                    top=nibble&7; neg=(nibble&8)!=0;
                } else {
                    sc=(high>>12)&7; top=(high>>(3*l))&7; neg=(high&0x8000)!=0;
                }
                const unsigned idx=p[offsetof(B,qs)+4*sub+l]|(top<<8);
                const auto grid=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq1s_grid+idx));
                const auto vals=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(grid));
                const auto q=_mm256_add_ps(vals,_mm256_set1_ps(neg ? -IQ1S_DELTA : IQ1S_DELTA));
                _mm256_storeu_ps(dst+i+32*sub+8*l,_mm256_mul_ps(q,_mm256_set1_ps(d*(2*sc+1))));
            }
        }
    }
}

// TQ1 stores consecutive base-3 digits across 32 or 16 bytes. Tripling
// modulo 256 advances one plane; the fixed point high digit changes at
// 86 and 171, making packed-byte comparisons exact for all 256 codes.
__attribute__((target("avx2")))
void decode_trit_planes(const void* src,float* dst,int64_t n) {
    const auto* p=static_cast<const uint8_t*>(src);
    for(int64_t i=0;i<n;i+=QK_K,p+=sizeof(block_tq1_0)) {
        const auto h=load_half_bits(p+offsetof(block_tq1_0,d));
        if(nonfinite_half(h)) [[unlikely]] {
            block_tq1_0 local; std::memcpy(&local,p,sizeof(local)); dequant_tq1_0(&local,dst+i,QK_K); continue;
        }
        const auto d=fp16_to_fp32(h);
        const auto scale=_mm256_set1_ps(d);
        for (int lane=0;lane<48;lane+=16) {
            auto digits=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+offsetof(block_tq1_0,qs)+lane));
            for(int plane=0;plane<5;++plane) {
                const auto x=_mm_xor_si128(digits,_mm_set1_epi8(-128));
                const auto neg=_mm_cmpgt_epi8(_mm_set1_epi8(86-128),x);
                const auto pos=_mm_cmpgt_epi8(x,_mm_set1_epi8(170-128));
                const int off=lane<32 ? 32*plane+lane : 160+16*plane;
                store_scaled16(_mm_sub_epi8(neg,pos),scale,dst+i+off);
                digits=_mm_add_epi8(digits,_mm_add_epi8(digits,digits));
            }
        }
        expand_trit_planes<4,4>(p+offsetof(block_tq1_0,qh),dst+i+240,d);
    }
}

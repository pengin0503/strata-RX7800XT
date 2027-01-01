// Model-free board parity for the SM86 terminal RMS and absolute-position RoPE.
// Exit 77 is an explicit skip, not a successful board receipt.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/df2_sm86_live_work.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Buf {
    size_t n; T* p{};
    explicit Buf(size_t n_):n(n_){check(cudaMallocManaged(&p,n*sizeof(T)));}
    ~Buf(){cudaFree(p);}
    Buf(const Buf&)=delete; Buf& operator=(const Buf&)=delete;
};
void require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
template<class T> void equal(const Buf<T>& a,const Buf<T>& b){
    require(a.n==b.n && std::memcmp(a.p,b.p,a.n*sizeof(T))==0,"bitwise parity mismatch");
}
void rope() {
    using namespace strata::kernels;
    Buf<double> inv(64); for(int i=0;i<64;++i)inv.p[i]=std::pow(1e-6,i/64.);
    for(int len: {1,7,8,63,64})for(int pos: {0,262144,1048576,INT32_MAX-len}){
        Buf<int32_t> p0(len),p1(len);Buf<float>a(size_t(len)*128),b(a.n);
        df2_iota_pos(p0.p,pos,len,nullptr);df2_rope_table_inv(p0.p,len,inv.p,a.p,nullptr);
        df2_iota_rope_sm86(p1.p,pos,len,inv.p,b.p,nullptr);check(cudaDeviceSynchronize());
        equal(p0,p1);equal(a,b);
    }
}
void rms(int H,int rows,bool planar) {
    using namespace strata::kernels;
    const int group=16, width=4*(H/group);
    Buf<float> x(8*H),d(8*width),base(2*H),h0(x.n),h1(x.n),g(H),f0(x.n),f1(x.n),s0(x.n/32),s1(s0.n);
    Buf<int8_t> q0(x.n),q1(x.n);
    for(size_t i=0;i<x.n;++i){x.p[i]=float(int(i%47)-23)/16; h0.p[i]=h1.p[i]=float(int(i%83)-41)/32;}
    std::vector<float> initial(h1.p,h1.p+h1.n);
    for(size_t i=0;i<base.n;++i) base.p[i]=float(int(i%7)-3)/16;
    for(size_t i=0;i<d.n;++i)d.p[i]=float(int(i%13)-6)/64;
    for(int i=0;i<H;++i)g.p[i]=.5f+float(i%31)/32;
    std::fill_n(f0.p,f0.n,-141.f);std::fill_n(f1.p,f1.n,-141.f);
    std::fill_n(s0.p,s0.n,-414.f);std::fill_n(s1.p,s1.n,-414.f);
    std::fill_n(q0.p,q0.n,-44);std::fill_n(q1.p,q1.n,-44);
    df2_conv_rms_quant(x.p,d.p,width,base.p,h0.p,g.p,f0.p,rows,H,group,1.e-6f,q0.p,s0.p,nullptr,1);
    df2_final_rms_sm86(x.p,d.p,width,base.p,h1.p,g.p,f1.p,rows,H,group,1.e-6f,
                       planar?q1.p:nullptr,planar?s1.p:nullptr,nullptr);
    check(cudaDeviceSynchronize());equal(f0,f1);
    require(!std::memcmp(h1.p,initial.data(),h1.n*sizeof(float)),"terminal residual unexpectedly written");
    if(planar){equal(q0,q1);equal(s0,s1);}
}
void wide_topk() {
    using namespace strata::kernels;
    constexpr int n=262169, rows=2;
    Buf<float> x(size_t(n)*rows),values(rows*16);
    Buf<int32_t> map(n),ids(rows*16);Buf<uint32_t> scratch(rows*64*16*2);
    std::vector<int> good[rows];
    for(int i=0;i<n;++i) {
        map.p[i]=n-i-1;
        for(int r=0;r<rows;++r) {
            float v=float((i*17+r)%1111);
            if(i%131==0)v=-INFINITY;
            if(i%233==r)v=NAN;
            if(i%6745==55+r)v=INFINITY;
            x.p[size_t(r)*n+i]=v;if(v>-INFINITY)good[r].push_back(i);
        }
    }
    df2_topk_sm86(x.p,n,map.p,rows,scratch.p,values.p,ids.p,nullptr,true,true,true);
    check(cudaDeviceSynchronize());
    for(int r=0;r<rows;++r){
        auto cmp=[&](int a,int b){float x0=x.p[size_t(r)*n+a],x1=x.p[size_t(r)*n+b];
            return x0>x1 || (x0==x1 && a<b);};
        std::partial_sort(good[r].begin(),good[r].begin()+16,good[r].end(),cmp);
        for(int k=0;k<16;++k){const int i=good[r][k];require(ids.p[r*16+k]==map.p[i] &&
            values.p[r*16+k]==x.p[size_t(r)*n+i],"wide top-16 remap/tie mismatch");}
    }
}
void selector() {
    using namespace strata::kernels;
    constexpr int rows=7,vocab=29,rank=256,blocks=vocab*rank/32;
    Buf<float> hp(rows*rank),unary(rows*16),p0(rows),p1(rows);
    Buf<int32_t> tok(rows*16),a(1),t0(rows),t1(rows);
    Buf<uint16_t> bf(vocab*rank),q4(blocks*9); a.p[0]=5;
    for(int b=0;b<blocks;++b) {
        auto* wire=reinterpret_cast<uint8_t*>(q4.p+b*9);
        wire[0]=0;wire[1]=0x3c; // unit FP16 scale
        for(int j=0;j<16;++j) {
            int lo=(3*j+7*b)%16,hi=(11*j+3*b)%16;
            wire[2+j]=uint8_t(lo+(hi<<4));
            for(int k:{0,1}){float v=float((k?hi:lo)-8);uint32_t bits;std::memcpy(&bits,&v,4);
                bf.p[b*32+j+k*16]=uint16_t(bits>>16);}
        }
    }
    for(size_t i=0;i<hp.n;++i)hp.p[i]=float(int(i%13)-6)/128;
    for(size_t i=0;i<tok.n;++i){tok.p[i]=(i*17)%vocab;unary.p[i]=float(i%31)/16;}
    df2_select(hp.p,unary.p,tok.p,bf.p,bf.p,rank,rows,a.p,t0.p,p0.p,nullptr,false);
    for(bool pq:{false,true})for(bool sq:{false,true}){
        df2_select_sm86(hp.p,unary.p,tok.p,pq?q4.p:bf.p,sq?q4.p:bf.p,rank,rows,a.p,t1.p,p1.p,nullptr,pq,sq);
        check(cudaDeviceSynchronize());equal(t0,t1);equal(p0,p1);
    }
}
void attention(int nh,int nkv,int window,int pos,bool tc) {
    using namespace strata::kernels;
    constexpr int slots=2064;
    Buf<float> q(8u*nh*128),k(8u*nkv*128),v(k.n),kr(size_t(slots)*nkv*128),vr(kr.n);
    Buf<float> p0(df2_part_elems(nh,window,true,false)),p1(df2_part_elems(nh,window,true,true));
    Buf<int8_t> x0(q.n),x1(q.n); Buf<float> d0(q.n/32),d1(d0.n);Buf<int32_t> anchor(1);
    anchor.p[0]=pos;
    for(size_t i=0;i<q.n;++i)q.p[i]=float(int(i%19)-9)/32;
    for(size_t i=0;i<k.n;++i){k.p[i]=float(int(i%61)-30)/32;v.p[i]=float(int(i%55)-27)/32;}
    for(size_t i=0;i<kr.n;++i){kr.p[i]=float(int(i%89)-44)/32;vr.p[i]=float(int(i%97)-48)/32;}
    df2_attention_sm86(q.p,kr.p,vr.p,k.p,v.p,anchor.p,slots,window,p0.p,x0.p,d0.p,nullptr,nullptr,nullptr,nh,nkv,false,8,true,tc,false);
    df2_attention_sm86(q.p,kr.p,vr.p,k.p,v.p,anchor.p,slots,window,p1.p,x1.p,d1.p,nullptr,nullptr,nullptr,nh,nkv,false,8,true,tc,true);
    check(cudaDeviceSynchronize());equal(x0,x1);equal(d0,d1);
}

}
int main() {
    int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess || !n){std::puts("SKIP: no CUDA board");return 77;}
    int dev=-1;for(int i=0;i<n;++i){cudaDeviceProp p{};if(cudaGetDeviceProperties(&p,i)==cudaSuccess&&p.major==8&&p.minor==6){dev=i;break;}}
    if(dev<0){std::puts("SKIP: no SM86 device");return 77;}
    try {check(cudaSetDevice(dev));rope();selector();wide_topk();for(int h:{2048,2560})for(int r:{1,4,7})for(bool p:{false,true})rms(h,r,p);
        for(bool tc:{false,true})for(int w:{64,128,1024,2048}){attention(16,2,w,262144,tc);attention(12,3,w,0,tc);}}
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
    std::puts("SM86 RoPE, selector, attention, terminal residual and planar parity: PASS");
}

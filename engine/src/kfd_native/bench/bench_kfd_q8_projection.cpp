// Real-board Q8_0 Tile16 admission and M32 parity: no model download needed.
#include "kfd_driver.hpp"
#include "kfd_hsaco_registry.hpp"
#include "kfd_sdma_pipeline.hpp"
#include "ffn_quant_contract.hpp"
#include "strata/common/gfx1101_projection.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

using namespace strata::kfd;
using Args=strata::gfx1101::GemmWmmaQ4kArgs;
struct alignas(8) Repack {uint64_t src,dst;int32_t N,nb;};

int main(int argc,char** argv) {
    if(argc!=2){std::cerr<<"usage: bench_kfd_q8_projection <hsaco-dir>\n";return 2;}
    auto d=KfdDriver::open();if(!d){std::cerr<<d.error().message<<"\n";return 1;}auto& drv=**d;
    HsacoRegistry reg;
    const auto dir=std::filesystem::path(argv[1]);
    if(!reg.load_file(drv,(dir/"glimmer_dflash2_gfx1101.gfx1101.hsaco").string())||
       !reg.load_file(drv,(dir/"glimmer_q8_projection_gfx1101.gfx1101.hsaco").string()))return 1;
    const auto *rp=reg.find("29repack_q8_0_tile16_soa_kernel"),
               *m16=reg.find("df2_gemm_wmma_q8_0_tile16_kernel"),
               *m32=reg.find("glimmer_q8_tile16_m32_kernel");
    const auto valid=[](const elf::ResolvedKernel* k,size_t bytes){
        return k&&k->wave32&&!k->private_segment_fixed_size&&!k->kernarg_preload&&
            k->group_segment_fixed_size<=32768&&k->kernarg_size==bytes;
    };
    if(!valid(rp,sizeof(Repack))||!valid(m16,sizeof(Args)+sizeof(elf::Cov5ImplicitArgs))||
       !valid(m32,sizeof(Args)+sizeof(elf::Cov5ImplicitArgs)))return 1;
    constexpr int N=80,K=1024,MaxM=512,MaxS=4;
    constexpr auto weight_bytes=ffn_quant::matrix_bytes(ffn_quant::kGgmlQ8_0,N,K);
    auto raw=drv.alloc_buffer(MemoryDomain::VramData,weight_bytes,true);
    auto tiled=drv.alloc_buffer(MemoryDomain::VramData,weight_bytes,false);
    auto x=drv.alloc_buffer(MemoryDomain::VramData,uint64_t(MaxM)*K*2,true);
    auto out=drv.alloc_buffer(MemoryDomain::VramData,uint64_t(MaxS)*MaxM*N*4,true);
    auto ref=drv.alloc_buffer(MemoryDomain::VramData,uint64_t(MaxS)*MaxM*N*4,true);
    auto ibb=drv.alloc_buffer(MemoryDomain::GttCoherent,65536,true,abi::kGpuPageSize,true);
    auto gtt=drv.alloc_buffer(MemoryDomain::GttCoherent,4096,true);
    auto cq=drv.create_compute_queue();
    KernargArena arena;
    if(!raw||!tiled||!x||!out||!ref||!ibb||!gtt||!cq||!arena.init(drv,1ull<<20))return 1;
    auto ring=cq->as_compute_ring();
    auto* fence=static_cast<uint32_t*>(gtt->host_ptr);*fence=0;uint32_t seq=0;
    auto run=[&](pm4::StaticIB& ib){
        ib.emit_intra_chain_barrier();ib.finalize();
        ring.submit_ib_step(ib,gtt->gpu_va,++seq,false);
        return spin_wait_gtt_seq(fence,seq,200'000'000u);
    };
    auto fresh=[&](){
        arena.reset();pm4::StaticIB ib{static_cast<uint32_t*>(ibb->host_ptr),ibb->gpu_va,0,16384};
        ib.emit_intra_chain_barrier();return ib;
    };
    auto* w=static_cast<uint8_t*>(raw->host_ptr);
    auto* a=static_cast<uint16_t*>(x->host_ptr);
    // Dyadic values make the CPU dot exactly representable in FP32. Include
    // signed extremes and nonfinite scales, which the existing kernel maps to zero.
    for(int n=0;n<N;++n)for(int b=0;b<K/32;++b){
        auto* block=w+(size_t(n)*(K/32)+b)*34;
        const uint16_t scale=(n+b)%31==0?0x7e00:((n+b)%2?0x3400:0xb000);
        std::memcpy(block,&scale,2);
        for(int j=0;j<32;++j)block[2+j]=static_cast<uint8_t>((n*19+b*31+j*11)&255);
    }
    for(int m=0;m<MaxM;++m)for(int k=0;k<K;++k)
        a[size_t(m)*K+k]=std::bit_cast<uint16_t>(static_cast<_Float16>(static_cast<float>((m*11+k*5)%9-4)*0.125f));
    flush_cpu_vram_writes(w);flush_cpu_vram_writes(a);
    {auto ib=fresh();if(!HsacoRegistry::emit_kernel(ib,arena,drv,*rp,N/16,K/256,1,16,1,1,
        Repack{raw->gpu_va,tiled->gpu_va,N,K/256})||!run(ib))return 1;}
    uint64_t compared=0;
    for(int m:{1,8,16,17,31,32,64,128,512})for(int s:{1,2,4}){
        if(m>64&&s>1)continue;
        auto ib=fresh();
        if(!HsacoRegistry::emit_kernel(ib,arena,drv,*m32,(N+63)/64,(m+31)/32,s,128,1,1,
            Args{tiled->gpu_va,x->gpu_va,out->gpu_va,m,N,K,1.f,0.f})||!run(ib))return 1;
        auto* result=static_cast<const float*>(out->host_ptr);
        for(int base=0;base<m;base+=16){
            const int rows=std::min(16,m-base);
            auto r=fresh();
            if(!HsacoRegistry::emit_kernel(r,arena,drv,*m16,(N+63)/64,1,s,128,1,1,
                Args{tiled->gpu_va,x->gpu_va+size_t(base)*K*2,ref->gpu_va,rows,N,K,1.f,0.f})||!run(r))return 1;
            const auto* old=static_cast<const float*>(ref->host_ptr);
            for(int sk=0;sk<s;++sk)for(int rr=0;rr<rows;++rr)for(int n=0;n<N;++n){
                float expected=0.f;
                for(int k=(K/256*sk/s)*256;k<(K/256*(sk+1)/s)*256;++k){
                    const auto* block=w+(size_t(n)*(K/32)+k/32)*34;
                    uint16_t bits;std::memcpy(&bits,block,2);
                    const float scale=static_cast<float>(std::bit_cast<_Float16>(bits));
                    const float weight=std::isfinite(scale)?scale*static_cast<int8_t>(block[2+k%32]):0.f;
                    expected+=weight*static_cast<float>(std::bit_cast<_Float16>(a[size_t(base+rr)*K+k]));
                }
                const auto y=result[(size_t(sk)*m+base+rr)*N+n];
                const auto prev=old[(size_t(sk)*rows+rr)*N+n];
                if(std::bit_cast<uint32_t>(y)!=std::bit_cast<uint32_t>(prev)||y!=expected){
                    std::cerr<<"[FAIL] M="<<m<<" S="<<s<<" row="<<base+rr<<" N="<<n
                             <<" old="<<prev<<" new="<<y<<" cpu="<<expected<<"\n";return 1;
                }++compared;
            }
        }
        std::cout<<"[PASS] M="<<m<<" S="<<s<<"\n";
    }
    std::cout<<"Q8 Tile16 M32 parity PASS, "<<compared<<" GPU/CPU and bitwise M16 comparisons\n";
    arena.destroy(drv);reg.destroy(drv);
    for(auto* b:{&*raw,&*tiled,&*x,&*out,&*ref,&*ibb,&*gtt})drv.free_buffer(*b);
    return 0;
}

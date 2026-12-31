// Real-board block32 (Q8_0/Q4_0) Tile16 admission and M32 parity: no model download needed.
#include "kfd_driver.hpp"
#include "kfd_hsaco_registry.hpp"
#include "kfd_sdma_pipeline.hpp"
#include "ffn_quant_contract.hpp"
#include "q8_projection_fixture_ref.hpp"
#include "strata/common/gfx1101_projection.hpp"
#include "strata/common/gfx1101_tile16_block32.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

using namespace strata::kfd;
using Args=strata::gfx1101::GemmWmmaQ4kArgs;
struct alignas(8) Repack {uint64_t src,dst;int32_t N,nb;};

int main(int argc,char** argv) {
    bool q4=false,direct=false;
    if(argc<2){std::cerr<<"usage: bench_kfd_q8_projection <hsaco-dir> [--q4_0] [--m1-direct]\n";return 2;}
    for(int i=2;i<argc;++i){
        const std::string_view arg=argv[i];
        if(arg=="--q4_0"&&!q4)q4=true;
        else if(arg=="--m1-direct"&&!direct)direct=true;
        else {std::cerr<<"unknown or repeated fixture option\n";return 2;}
    }
    auto d=KfdDriver::open();if(!d){std::cerr<<d.error().message<<"\n";return 1;}auto& drv=**d;
    HsacoRegistry reg;
    const auto dir=std::filesystem::path(argv[1]);
    if(q4) {
        if(!reg.load_file(drv,(dir/"glimmer_q4_0_projection_gfx1101.gfx1101.hsaco").string()))return 1;
    } else if(!reg.load_file(drv,(dir/"glimmer_dflash2_gfx1101.gfx1101.hsaco").string())||
       !reg.load_file(drv,(dir/"glimmer_q8_projection_gfx1101.gfx1101.hsaco").string()))return 1;
    const auto *rp=reg.find(q4?"glimmer_repack_q4_0_tile16_kernel":"29repack_q8_0_tile16_soa_kernel"),
               *m16=reg.find(q4?"glimmer_q4_0_tile16_m16_kernel":"df2_gemm_wmma_q8_0_tile16_kernel"),
               *m32=reg.find(q4?"glimmer_q4_0_tile16_m32_kernel":"glimmer_q8_tile16_m32_kernel");
    const elf::ResolvedKernel* m1=nullptr;
    if(direct){
        if(!reg.load_file(drv,(dir/"glimmer_block32_m1_gfx1101.gfx1101.hsaco").string()))return 1;
        m1=reg.find(q4?"glimmer_q4_0_tile16_m1_direct_kernel":"glimmer_q8_tile16_m1_direct_kernel");
    }
    const auto valid=[](const elf::ResolvedKernel* k,size_t bytes){
        return k&&k->wave32&&!k->private_segment_fixed_size&&!k->kernarg_preload&&
            k->group_segment_fixed_size<=32768&&k->kernarg_size==bytes;
    };
    if(!valid(rp,sizeof(Repack))||!valid(m16,sizeof(Args)+sizeof(elf::Cov5ImplicitArgs))||
       !valid(m32,sizeof(Args)+sizeof(elf::Cov5ImplicitArgs)))return 1;
    if(direct&&(!valid(m1,sizeof(Args)+sizeof(elf::Cov5ImplicitArgs))||m1->group_segment_fixed_size!=0u))return 1;
    constexpr int N=fixture::q8_n,K=fixture::q8_k,MaxM=fixture::q8_max_m,MaxS=4;
    using strata::gfx1101::Tile16Q4_0;
    using strata::gfx1101::Tile16Q8;
    const uint32_t wire=q4?ffn_quant::kGgmlQ4_0:ffn_quant::kGgmlQ8_0;
    const auto weight_bytes=ffn_quant::matrix_bytes(wire,N,K);
    const auto raw_block=q4?Tile16Q4_0::raw_block_bytes:Tile16Q8::raw_block_bytes;
    const auto super=q4?Tile16Q4_0::supertile_bytes:Tile16Q8::supertile_bytes;
    const auto sub=q4?Tile16Q4_0::subtile_bytes:Tile16Q8::subtile_bytes;
    auto raw=drv.alloc_buffer(MemoryDomain::VramData,weight_bytes,true);
    auto tiled=drv.alloc_buffer(MemoryDomain::VramData,weight_bytes,true);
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
        auto* block=w+(size_t(n)*(K/32)+b)*raw_block;
        const uint16_t scale=(n+b)%31==0?0x7e00:((n+b)%2?0x3400:0xb000);
        std::memcpy(block,&scale,2);
        if(q4) {
            for(int j=0;j<16;++j)block[2+j]=static_cast<uint8_t>(
                ((n*19+b*31+j*11)&15)|(((n*23+b*5+j*7)&15)<<4));
        } else {
            for(int j=0;j<32;++j)block[2+j]=static_cast<uint8_t>((n*19+b*31+j*11)&255);
        }
    }
    for(int m=0;m<MaxM;++m)for(int k=0;k<K;++k)
        a[size_t(m)*K+k]=std::bit_cast<uint16_t>(static_cast<_Float16>(static_cast<float>((m*11+k*5)%9-4)*0.125f));
    const auto expected=fixture::Block32ProjectionReference::build(w,a,q4);
    if(!expected){std::cerr<<"[FAIL] invalid synthetic CPU reference inputs\n";return 1;}
    flush_cpu_vram_writes(w);flush_cpu_vram_writes(a);
    {auto ib=fresh();if(!HsacoRegistry::emit_kernel(ib,arena,drv,*rp,N/16,K/256,1,16,1,1,
        Repack{raw->gpu_va,tiled->gpu_va,N,K/256})||!run(ib))return 1;}
    const auto* packed=static_cast<const uint8_t*>(tiled->host_ptr);
    // Independently check every scale/code byte in the actual GPU repack.
    for(int n=0;n<N;++n)for(int b=0;b<K/32;++b){
        const auto* block=w+(size_t(n)*(K/32)+b)*raw_block;
        const auto* tile=packed+(size_t(n/16)*(K/256)+b/8)*super+size_t(b%8)*sub;
        const int lane=n%16;
        if(std::memcmp(block,tile+2*lane,2)||
           std::memcmp(block+2,tile+32+16*lane,16)||
           (!q4&&std::memcmp(block+18,tile+32+16*(lane+16),16))){
            std::cerr<<"[FAIL] repack wire byte mismatch n="<<n<<" block="<<b<<"\n";return 1;
        }
    }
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
                const float cpu=expected->at(base+rr,n,s,sk);
                const auto y=result[(size_t(sk)*m+base+rr)*N+n];
                const auto prev=old[(size_t(sk)*rows+rr)*N+n];
                if(std::bit_cast<uint32_t>(y)!=std::bit_cast<uint32_t>(prev)||y!=cpu){
                    std::cerr<<"[FAIL] M="<<m<<" S="<<s<<" row="<<base+rr<<" N="<<n
                             <<" old="<<prev<<" new="<<y<<" cpu="<<cpu<<"\n";return 1;
                }++compared;
            }
        }
        std::cout<<"[PASS] M="<<m<<" S="<<s<<"\n";
    }
    if(direct){
        using namespace strata::gfx1101;
        const auto plan=row_projection(wire,WeightLayout::Tile16,N,K,1,NativeBlock32Caps{!q4,q4});
        if(!plan)return 1;
        unsigned selected_count=0,compared_count=0;
        for(int row:{0,1,7,16,63,127,255,511}){
            const uint64_t x_va=x->gpu_va+size_t(row)*K*2;
            const auto* chosen=select_block32_direct_m1(*plan,1,true,m16,m1,tiled->gpu_va,x_va,out->gpu_va);
            const auto* base=select_block32_direct_m1(*plan,1,false,m16,m1,tiled->gpu_va,x_va,ref->gpu_va);
            if(chosen!=m1||base!=m16){std::cerr<<"[FAIL] M1 direct was not selected\n";return 1;}
            auto* result=static_cast<float*>(out->host_ptr);
            auto* old=static_cast<float*>(ref->host_ptr);
            // A missing/partial dispatch must not match stale results from
            // the full M sweep, even when testing the same row again.
            std::fill_n(result,N,std::numeric_limits<float>::quiet_NaN());
            std::fill_n(old,N,std::numeric_limits<float>::quiet_NaN());
            flush_cpu_vram_writes(result);flush_cpu_vram_writes(old);
            auto ib=fresh();
            if(!HsacoRegistry::emit_kernel(ib,arena,drv,*base,plan->gx,plan->gy,1,plan->threads,1,1,
                   Args{tiled->gpu_va,x_va,ref->gpu_va,1,N,K,1.f,0.f})||!run(ib))return 1;
            auto ib2=fresh();
            if(!HsacoRegistry::emit_kernel(ib2,arena,drv,*chosen,plan->gx,plan->gy,1,plan->threads,1,1,
                   Args{tiled->gpu_va,x_va,out->gpu_va,1,N,K,1.f,0.f})||!run(ib2))return 1;
            ++selected_count;
            for(int n=0;n<N;++n){
                const float cpu=expected->at(row,n,1,0);
                if(std::bit_cast<uint32_t>(result[n])!=std::bit_cast<uint32_t>(old[n])||result[n]!=cpu){
                    std::cerr<<"[FAIL] M1 direct mismatch row="<<row<<" N="<<n<<"\n";return 1;
                }
                ++compared_count;
            }
        }
        std::cout<<"[STRATA FIXTURE] kfd-block32-m1-direct-v1 format="<<(q4?"Q4_0":"Q8_0")
                 <<" selected="<<selected_count<<" compared="<<compared_count<<"\n";
    }
    std::cout<<"[STRATA FIXTURE] kfd-block32-v2 format="<<(q4?"Q4_0":"Q8_0")
             <<" gpu_id="<<drv.topology().gpu_id<<" render_minor="<<drv.topology().drm_render_minor
             <<" repack_bytes="<<weight_bytes<<"\n";
    std::cout<<(q4?"Q4_0":"Q8_0")<<" Tile16 M32 parity PASS, "<<compared<<" GPU/CPU and bitwise M16 comparisons\n";
    arena.destroy(drv);reg.destroy(drv);
    for(auto* b:{&*raw,&*tiled,&*x,&*out,&*ref,&*ibb,&*gtt})drv.free_buffer(*b);
    return 0;
}

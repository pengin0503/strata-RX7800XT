// Real-board block32 (Q8_0/Q4_0/IQ4_NL/Q4_1) Tile16 admission and M32 parity: no model download needed.
#include "kfd_driver.hpp"
#include "kfd_hsaco_registry.hpp"
#include "kfd_sdma_pipeline.hpp"
#include "ffn_quant_contract.hpp"
#include "kfd_model_contract.hpp"
#include "q8_projection_fixture_ref.hpp"
#include "strata/common/gfx1101_projection.hpp"
#include "strata/common/gfx1101_tile16_block32.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <charconv>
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
struct alignas(8) SiluF16 {uint64_t gate,up,out_f32,out_f16;int32_t total;};
static_assert(sizeof(SiluF16)==40);

int main(int argc,char** argv) {
    using fixture::Block32Format;
    Block32Format fmt=Block32Format::Q8_0;
    bool fmt_set=false,direct=false,fused_gu=false,diagnose=false;
    int signed_zero=-1;
    if(argc<2){std::cerr<<"usage: bench_kfd_q8_projection <hsaco-dir> [--q4_0|--iq4-nl|--q4-1] [--m1-direct] [--fused-gu] [--diagnose] [--signed-zero K]\n";return 2;}
    for(int i=2;i<argc;++i){
        const std::string_view arg=argv[i];
        if(arg=="--m1-direct"&&!direct)direct=true;
        else if(arg=="--diagnose"&&!diagnose)diagnose=true;
        else if(arg=="--signed-zero"&&signed_zero<0&&i+1<argc){
            std::string_view val=argv[++i];
            const auto [end,ec]=std::from_chars(val.data(),val.data()+val.size(),signed_zero);
            if(ec!=std::errc{}||end!=val.data()+val.size()||signed_zero<0||signed_zero>=fixture::q8_k){
                std::cerr<<"signed-zero position must be 0 (all +0) or 1..K-1\n";return 2;
            }
        }
        else if(arg=="--fused-gu"&&!fused_gu)fused_gu=true;
        else if(!fmt_set&&(arg=="--q4_0"||arg=="--iq4-nl"||arg=="--q4-1")){
            fmt=arg=="--q4_0"?Block32Format::Q4_0:arg=="--iq4-nl"?Block32Format::IQ4_NL:Block32Format::Q4_1;
            fmt_set=true;
        }else{std::cerr<<"unknown or repeated fixture option\n";return 2;}
    }
    const bool q8=fmt==Block32Format::Q8_0,q4=fmt==Block32Format::Q4_0;
    const bool iq4=fmt==Block32Format::IQ4_NL,q41=fmt==Block32Format::Q4_1;
    if(signed_zero>=0&&!q4){std::cerr<<"signed-zero fixture requires Q4_0\n";return 2;}
    auto d=KfdDriver::open();if(!d){std::cerr<<d.error().message<<"\n";return 1;}auto& drv=**d;
    HsacoRegistry reg;
    const auto dir=std::filesystem::path(argv[1]);
    const char* module=q8?"glimmer_q8_projection_gfx1101.gfx1101.hsaco":
        q4?"glimmer_q4_0_projection_gfx1101.gfx1101.hsaco":
        iq4?"glimmer_iq4_nl_projection_gfx1101.gfx1101.hsaco":"glimmer_q4_1_projection_gfx1101.gfx1101.hsaco";
    if(((q8||fused_gu)&&!reg.load_file(drv,(dir/"glimmer_dflash2_gfx1101.gfx1101.hsaco").string()))||
       !reg.load_file(drv,(dir/module).string()))return 1;
    if(direct&&(q8||q4)&&!reg.load_file(drv,(dir/"glimmer_block32_m1_gfx1101.gfx1101.hsaco").string()))return 1;
    if(fused_gu&&!reg.load_file(drv,(dir/"glimmer_block32_gu_gfx1101.gfx1101.hsaco").string()))return 1;
    // Resolve only after all module loads; no handle may outlive registry growth.
    const auto *rp=reg.find(q8?"29repack_q8_0_tile16_soa_kernel":
        q4?"glimmer_repack_q4_0_tile16_kernel":iq4?"glimmer_repack_iq4_nl_tile16_kernel":"glimmer_repack_q4_1_tile16_kernel"),
        *m16=reg.find(q8?"df2_gemm_wmma_q8_0_tile16_kernel":
        q4?"glimmer_q4_0_tile16_m16_kernel":iq4?"glimmer_iq4_nl_tile16_m16_kernel":"glimmer_q4_1_tile16_m16_kernel"),
        *m32=reg.find(q8?"glimmer_q8_tile16_m32_kernel":
        q4?"glimmer_q4_0_tile16_m32_kernel":iq4?"glimmer_iq4_nl_tile16_m32_kernel":"glimmer_q4_1_tile16_m32_kernel");
    const elf::ResolvedKernel* m1=nullptr;
    if(direct){
        m1=reg.find(q8?"glimmer_q8_tile16_m1_direct_kernel":
        q4?"glimmer_q4_0_tile16_m1_direct_kernel":iq4?"glimmer_iq4_nl_tile16_m1_direct_kernel":"glimmer_q4_1_tile16_m1_direct_kernel");
    }
    Block32GuKernels<const elf::ResolvedKernel*> gu{};
    const elf::ResolvedKernel* silu=nullptr;
    if(fused_gu){
        const std::string prefix=std::string("glimmer_")+(q8?"q8":q4?"q4_0":iq4?"iq4_nl":"q4_1")+"_gu_";
        gu={reg.find(prefix+"m16_kernel"),reg.find(prefix+"m32_kernel"),reg.find(prefix+"m1_direct_kernel")};
        silu=reg.find("27silu_mul_batched_f16_kernelEPKfS4_PfPti.kd");
    }
    const auto valid=[](const elf::ResolvedKernel* k,size_t bytes){
        return k&&k->wave32&&!k->private_segment_fixed_size&&!k->kernarg_preload&&
            k->group_segment_fixed_size<=32768&&k->kernarg_size==bytes;
    };
    if(!valid(rp,sizeof(Repack))||!valid(m16,sizeof(Args)+sizeof(elf::Cov5ImplicitArgs))||
       !valid(m32,sizeof(Args)+sizeof(elf::Cov5ImplicitArgs)))return 1;
    if(direct&&(!valid(m1,sizeof(Args)+sizeof(elf::Cov5ImplicitArgs))||m1->group_segment_fixed_size!=0u))return 1;
    if(fused_gu&&(!valid(gu.m16,sizeof(Block32GuArgs))||gu.m16->group_segment_fixed_size!=8448u||
       !valid(gu.m32,sizeof(Block32GuArgs))||gu.m32->group_segment_fixed_size!=16896u||
       (direct&&(!valid(gu.m1,sizeof(Block32GuArgs))||gu.m1->group_segment_fixed_size!=0u))||
       !valid(silu,sizeof(SiluF16)+sizeof(elf::Cov5ImplicitArgs))))return 1;
    constexpr int N=fixture::q8_n,K=fixture::q8_k,MaxM=fixture::q8_max_m,MaxS=4;
    const uint32_t wire=static_cast<uint32_t>(fmt);
    const auto weight_bytes=ffn_quant::matrix_bytes(wire,N,K);
    const auto raw_block=fixture::raw_bytes(fmt);
    const auto raw_header=fixture::scale_bytes(fmt);
    // Independently derived Tile16 geometry, not the production pack codec.
    const size_t sub=16*raw_block,super=8*sub,code_base=16*raw_header;
    if(weight_bytes!=size_t(N)*(K/32)*raw_block)return 1;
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
        return ring.submit_ib_step(ib,gtt->gpu_va,++seq,false)&&spin_wait_gtt_seq(fence,seq,200'000'000u);
    };
    auto fresh=[&](){
        arena.reset();pm4::StaticIB ib{static_cast<uint32_t*>(ibb->host_ptr),ibb->gpu_va,0,16384};
        ib.emit_intra_chain_barrier();return ib;
    };
    auto* w=static_cast<uint8_t*>(raw->host_ptr);
    auto* a=static_cast<uint16_t*>(x->host_ptr);
    if(signed_zero>=0)fixture::signed_zero_q4_inputs(w,a,signed_zero);
    else fixture::fill_fixture_inputs(w,a,fmt);
    const auto expected=fixture::Block32ProjectionReference::build(w,a,fmt);
    if(!expected){std::cerr<<"[FAIL] invalid synthetic CPU reference inputs\n";return 1;}
    flush_cpu_vram_writes(w);flush_cpu_vram_writes(a);
    {auto ib=fresh();if(!HsacoRegistry::emit_kernel(ib,arena,drv,*rp,N/16,K/256,1,16,1,1,
        Repack{raw->gpu_va,tiled->gpu_va,N,K/256})||!run(ib))return 1;}
    auto repack_matches=[&](const uint8_t* raw_bytes,const uint8_t* packed){
    // Independently check every scale/code byte in the actual GPU repack.
    for(int n=0;n<N;++n)for(int b=0;b<K/32;++b){
        const auto* block=raw_bytes+(size_t(n)*(K/32)+b)*raw_block;
        const auto* tile=packed+(size_t(n/16)*(K/256)+b/8)*super+size_t(b%8)*sub;
        const int lane=n%16;
        if(std::memcmp(block,tile+2*lane,2)||
           (q41&&std::memcmp(block+2,tile+32+2*lane,2))||
           std::memcmp(block+raw_header,tile+code_base+16*lane,16)||
           (q8&&std::memcmp(block+18,tile+code_base+16*(lane+16),16))){
            std::cerr<<"[FAIL] repack wire byte mismatch n="<<n<<" block="<<b<<"\n";return false;
        }
    }
    return true;
    };
    if(!repack_matches(w,static_cast<const uint8_t*>(tiled->host_ptr)))return 1;
    bool numerical_failure=false;
    auto record=[&](const char* family,int m,int splits,const fixture::ProjectionDiff& diff){
        if(!diff.passed())numerical_failure=true;
        if(diagnose||!diff.passed()){
            const auto& f=diff.first;
            std::cerr<<"[BLOCK32 NUMERIC] family="<<family<<" M="<<m<<" S="<<splits
                <<" format="<<fixture::format_name(fmt)<<" signed_zero="<<signed_zero
                <<" compared="<<diff.compared<<" old_new_bits="<<diff.bit_diff
                <<" old_cpu="<<diff.old_cpu<<" new_cpu="<<diff.new_cpu<<" nonfinite="<<diff.nonfinite
                <<" sentinel="<<diff.unwritten<<" new_max_abs="<<diff.max_abs<<" new_relative_l2=";
            if(diff.r2>0)std::cerr<<std::sqrt(diff.e2/diff.r2);else std::cerr<<"undefined";
            if(f.row>=0)std::cerr<<" first="<<f.split<<":"<<f.row<<":"<<f.col<<" bits(old,new,cpu)="
                <<std::hex<<f.old<<","<<f.fresh<<","<<f.cpu<<std::dec;
            std::cerr<<"\n";
        }
        return diff.passed()||diagnose;
    };
    uint64_t compared=0;
    for(int m:{1,8,16,17,31,32,64,128,512})for(int s:{1,2,4}){
        if(m>64&&s>1)continue;
        fixture::ProjectionDiff diff;
        auto* result=static_cast<float*>(out->host_ptr);
        std::fill_n(result,size_t(s)*m*N,std::bit_cast<float>(fixture::new_poison));
        flush_cpu_vram_writes(result);
        auto ib=fresh();
        if(!HsacoRegistry::emit_kernel(ib,arena,drv,*m32,(N+63)/64,(m+31)/32,s,128,1,1,
            Args{tiled->gpu_va,x->gpu_va,out->gpu_va,m,N,K,1.f,0.f})||!run(ib))return 1;
        for(int base=0;base<m;base+=16){
            const int rows=std::min(16,m-base);
            auto* old=static_cast<float*>(ref->host_ptr);
            std::fill_n(old,size_t(s)*rows*N,std::bit_cast<float>(fixture::old_poison));
            flush_cpu_vram_writes(old);
            auto r=fresh();
            if(!HsacoRegistry::emit_kernel(r,arena,drv,*m16,(N+63)/64,1,s,128,1,1,
                Args{tiled->gpu_va,x->gpu_va+size_t(base)*K*2,ref->gpu_va,rows,N,K,1.f,0.f})||!run(r))return 1;
            for(int sk=0;sk<s;++sk)for(int rr=0;rr<rows;++rr)for(int n=0;n<N;++n){
                const float cpu=expected->at(base+rr,n,s,sk);
                const auto y=result[(size_t(sk)*m+base+rr)*N+n];
                const auto prev=old[(size_t(sk)*rows+rr)*N+n];
                if(diagnose && signed_zero>=0 && m==1 && s==1)
                    std::cerr<<"[BLOCK32 SIGN] flip="<<signed_zero<<" col="<<n<<" bits(old,new,cpu)="
                        <<std::hex<<std::bit_cast<uint32_t>(prev)<<","<<std::bit_cast<uint32_t>(y)
                        <<","<<std::bit_cast<uint32_t>(cpu)<<std::dec<<"\n";
                diff.add(prev,y,cpu,base+rr,n,sk);
                ++compared;
            }
        }
        if(!record("M16/M32",m,s,diff))return 1;
        if(diff.passed())std::cout<<"[PASS] M="<<m<<" S="<<s<<"\n";
    }
    if(direct){
        using namespace strata::gfx1101;
        const auto plan=row_projection(wire,WeightLayout::Tile16,N,K,1,NativeBlock32Caps{q8,q4,iq4,q41});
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
            std::fill_n(result,N,std::bit_cast<float>(fixture::new_poison));
            std::fill_n(old,N,std::bit_cast<float>(fixture::old_poison));
            flush_cpu_vram_writes(result);flush_cpu_vram_writes(old);
            auto ib=fresh();
            if(!HsacoRegistry::emit_kernel(ib,arena,drv,*base,plan->gx,plan->gy,1,plan->threads,1,1,
                   Args{tiled->gpu_va,x_va,ref->gpu_va,1,N,K,1.f,0.f})||!run(ib))return 1;
            auto ib2=fresh();
            if(!HsacoRegistry::emit_kernel(ib2,arena,drv,*chosen,plan->gx,plan->gy,1,plan->threads,1,1,
                   Args{tiled->gpu_va,x_va,out->gpu_va,1,N,K,1.f,0.f})||!run(ib2))return 1;
            ++selected_count;fixture::ProjectionDiff diff;
            for(int n=0;n<N;++n){
                const float cpu=expected->at(row,n,1,0);
                diff.add(old[n],result[n],cpu,row,n,0);
                ++compared_count;
            }
            if(!record("M16/M1",1,1,diff))return 1;
        }
        if(!numerical_failure)std::cout<<"[STRATA FIXTURE] kfd-block32-m1-direct-v1 format="<<fixture::format_name(fmt)
                 <<" selected="<<selected_count<<" compared="<<compared_count<<"\n";
    }
    if(fused_gu){
        using namespace strata::gfx1101;
        const NativeBlock32Caps caps{q8,q4,iq4,q41};
        auto raw_up=drv.alloc_buffer(MemoryDomain::VramData,weight_bytes,true);
        auto tile_up=drv.alloc_buffer(MemoryDomain::VramData,weight_bytes,true);
        auto separate=drv.alloc_buffer(MemoryDomain::VramData,size_t(MaxM)*N*2,true);
        auto fused=drv.alloc_buffer(MemoryDomain::VramData,size_t(MaxM)*N*2,true);
        if(!raw_up||!tile_up||!separate||!fused)return 1;
        auto* uw=static_cast<uint8_t*>(raw_up->host_ptr);
        // Different projection weights, including independent scale/min
        // patterns, while retaining the exact dyadic fixture bounds.
        const size_t row_bytes=size_t(K/32)*raw_block;
        for(int n=0;n<N;++n)std::memcpy(uw+size_t(n)*row_bytes,w+size_t((n+17)%N)*row_bytes,row_bytes);
        flush_cpu_vram_writes(uw);
        {auto ib=fresh();if(!HsacoRegistry::emit_kernel(ib,arena,drv,*rp,N/16,K/256,1,16,1,1,
            Repack{raw_up->gpu_va,tile_up->gpu_va,N,K/256})||!run(ib))return 1;}
        if(!repack_matches(uw,static_cast<const uint8_t*>(tile_up->host_ptr)))return 1;
        const auto up_cpu=fixture::Block32ProjectionReference::build(uw,a,fmt);
        if(!up_cpu)return 1;
        unsigned selected_count=0,compared_count=0;
        auto check_gu=[&](int m,int row,bool direct_mode)->bool{
            const auto* base_kernel=direct_mode?m1:m<=16?m16:m32;
            const auto* want=direct_mode?gu.m1:m<=16?gu.m16:gu.m32;
            const auto x_va=x->gpu_va+size_t(row)*K*2;
            const auto plan=block32_gu_plan(true,caps,wire,wire,uint32_t(m),N,K,true,direct_mode,gu,
                {x_va,x->size-size_t(row)*K*2},{fused->gpu_va,fused->size},tiled->gpu_va,tile_up->gpu_va);
            if(!plan||plan->kernel!=want)return false;
            if(block32_gu_plan(false,caps,wire,wire,uint32_t(m),N,K,true,direct_mode,gu,
                {x_va,x->size-size_t(row)*K*2},{fused->gpu_va,fused->size},tiled->gpu_va,tile_up->gpu_va))return false;
            auto* g=static_cast<float*>(out->host_ptr);
            auto* u=static_cast<float*>(ref->host_ptr);
            auto* old=static_cast<uint16_t*>(separate->host_ptr);
            auto* got=static_cast<uint16_t*>(fused->host_ptr);
            const size_t count=size_t(m)*N;
            std::fill_n(g,count,std::numeric_limits<float>::quiet_NaN());
            std::fill_n(u,count,std::numeric_limits<float>::quiet_NaN());
            std::fill_n(old,count,uint16_t(0x7e00));std::fill_n(got,count,uint16_t(0x7e00));
            flush_cpu_vram_writes(g);flush_cpu_vram_writes(u);
            flush_cpu_vram_writes(old);flush_cpu_vram_writes(got);
            // Same standalone M16/M32/direct-M1 pair and actual legacy SiLU
            // used by production, with explicit barriers between producers/readers.
            auto ib=fresh();
            if(!HsacoRegistry::emit_kernel(ib,arena,drv,*base_kernel,plan->gx,plan->gy,1,128,1,1,
                Args{tiled->gpu_va,x_va,out->gpu_va,m,N,K,1.f,0.f})||
               !HsacoRegistry::emit_kernel(ib,arena,drv,*base_kernel,plan->gx,plan->gy,1,128,1,1,
                Args{tile_up->gpu_va,x_va,ref->gpu_va,m,N,K,1.f,0.f}))return false;
            ib.emit_intra_chain_barrier();
            if(!HsacoRegistry::emit_kernel(ib,arena,drv,*silu,uint32_t((count+255)/256),1,1,256,1,1,
                SiluF16{out->gpu_va,ref->gpu_va,0ull,separate->gpu_va,int32_t(count)})||!run(ib))return false;
            auto candidate=fresh();
            if(!HsacoRegistry::emit_kernel(candidate,arena,drv,*plan->kernel,plan->gx,plan->gy,1,128,1,1,
                Block32GuArgs{tiled->gpu_va,tile_up->gpu_va,x_va,fused->gpu_va,m,N,K})||!run(candidate))return false;
            ++selected_count;
            uint64_t proj_fail=0,fused_fail=0,nonfinite=0;
            for(int r=0;r<m;++r)for(int n=0;n<N;++n){
                const size_t at=size_t(r)*N+n;
                proj_fail+=g[at]!=expected->at(row+r,n,1,0)||u[at]!=up_cpu->at(row+r,n,1,0);
                fused_fail+=old[at]!=got[at];
                nonfinite+=((got[at]&0x7fffu)>=0x7c00u||(old[at]&0x7fffu)>=0x7c00u);
                ++compared_count;
            }
            if(proj_fail||fused_fail||nonfinite)numerical_failure=true;
            if(diagnose||proj_fail||fused_fail||nonfinite)std::cerr<<"[BLOCK32 GU NUMERIC] M="<<m
                <<" row="<<row<<" direct="<<direct_mode<<" compared="<<count
                <<" standalone_cpu="<<proj_fail<<" old_new_bits="<<fused_fail<<" nonfinite="<<nonfinite<<"\n";
            return diagnose||!(proj_fail||fused_fail||nonfinite);
        };
        for(int m:{1,8,16,32,64,128,256,384,512})
            if(!check_gu(m,0,false)){std::cerr<<"[FAIL] fused GU M="<<m<<"\n";return 1;}
        if(direct)for(int row:{0,1,7,16,63,127,255,511})
            if(!check_gu(1,row,true)){std::cerr<<"[FAIL] fused GU M1 direct row="<<row<<"\n";return 1;}
        if(!numerical_failure)std::cout<<"[STRATA FIXTURE] kfd-block32-fused-gu-v1 format="<<fixture::format_name(fmt)
                 <<" selected="<<selected_count<<" compared="<<compared_count<<" repack_up_bytes="<<weight_bytes<<"\n";
        for(auto* b:{&*raw_up,&*tile_up,&*separate,&*fused})drv.free_buffer(*b);
    }
    if(numerical_failure){
        std::cerr<<"[BLOCK32 NUMERIC FAILED] completed requested dispatches; not a passing receipt\n";
        return 1;
    }
    std::cout<<"[STRATA FIXTURE] kfd-block32-v2 format="<<fixture::format_name(fmt)
             <<" gpu_id="<<drv.topology().gpu_id<<" render_minor="<<drv.topology().drm_render_minor
             <<" repack_bytes="<<weight_bytes<<"\n";
    std::cout<<fixture::format_name(fmt)<<" Tile16 M32 parity PASS, "<<compared<<" GPU/CPU and bitwise M16 comparisons\n";
    arena.destroy(drv);reg.destroy(drv);
    for(auto* b:{&*raw,&*tiled,&*x,&*out,&*ref,&*ibb,&*gtt})drv.free_buffer(*b);
    return 0;
}

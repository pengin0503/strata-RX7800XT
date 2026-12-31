#include "kfd_driver.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
using namespace strata::kfd;
int main(){
    int errors=0;
    auto check=[&](bool b,const char* name){if(!b){std::fprintf(stderr,"FAIL %s\n",name);++errors;}};
    abi::GpuTopology t{};
    check(abi::compute_gfx1101_cwsr(t).total_alloc_size==0x1b81000ull,"measured CWSR geometry");
    auto bad=t;bad.simd_count=0;
    check(abi::compute_gfx1101_cwsr(bad).total_alloc_size==0,"zero CUs rejected");
    bad=t;bad.simd_count=121;
    check(abi::compute_gfx1101_cwsr(bad).total_alloc_size==0,"nonintegral CU geometry");
    bad=t;bad.simd_per_cu=0;
    check(abi::compute_gfx1101_cwsr(bad).total_alloc_size==0,"zero SIMDs per CU");
    bad=t;bad.max_waves_per_simd=UINT32_MAX;
    check(abi::compute_gfx1101_cwsr(bad).total_alloc_size==0,"wave count and debug area overflow");
    bad=t;bad.simd_count=UINT32_MAX-1;
    check(abi::compute_gfx1101_cwsr(bad).total_alloc_size==0,"CWSR uint32 field overflow");
    bad=t;bad.num_xcc=2;
    check(abi::compute_gfx1101_cwsr(bad).total_alloc_size==0,"unsupported multi-XCC gfx1101 geometry");

    namespace fs=std::filesystem;
    char pattern[]="/tmp/strata-kfd-topology-XXXXXX";
    if(!::mkdtemp(pattern))return 2;
    const fs::path path(pattern),node=path/"nodes/7",drm=path/"drm";
    fs::create_directories(node);fs::create_directories(drm);
    std::ofstream(node/"gpu_id")<<"123\n";
    const std::string good="gfx_target_version 110001\ndrm_render_minor 129\nsimd_count 120\nsimd_per_cu 2\nmax_waves_per_simd 16\n";
    auto parse=[&](const std::string& properties){
        {std::ofstream out(node/"properties");out<<properties;}
        return discover_gfx1101_topology((path/"nodes").string(),drm.string());
    };
    auto r=parse(good);
    check(r&&r->node_index==7&&r->drm_render_minor==129&&r->cu_count()==60,"valid sysfs records and node identity");
    check(!parse("gfx_target_version 110001\n"),"cannot accept invented missing geometry");
    check(!parse("gfx_target_version 4295077297\ndrm_render_minor 129\nsimd_count 120\nsimd_per_cu 2\nmax_waves_per_simd 16\n"),"gfx target cannot truncate to 110001");
    check(!parse(good+"simd_count 121\n"),"conflicting duplicate topology field");
    check(!parse(good+"max_waves_per_simd nonsense\n"),"invalid known numeric field after target");
    check(parse(good+"unknown_new_property string_value\n").has_value(),"unknown future property does not break parser");
    check(!parse(good+"num_xcc 2\n"),"unsupported XCC geometry not admitted");
    check(parse(good+"num_xcc 0\n").has_value(),"legacy zero-XCC sysfs sentinel remains single-XCC");
    const auto iproot=drm/"renderD129/device/ip_discovery/die/0";
    auto ip=[&](const char* name,uint32_t major,uint32_t minor,uint32_t revision){
        const auto p=iproot/name/"0";fs::create_directories(p);
        std::ofstream(p/"major")<<major;
        std::ofstream(p/"minor")<<minor;
        std::ofstream(p/"revision")<<revision;
    };
    ip("GC",11,0,1);ip("SDMA0",6,0,1);
    r=parse(good);
    check(r&&r->requires_rsrc1_priv_workaround(),"reported valid GC IP selects workaround");
    ip("GC",12,0,1);
    check(!parse(good),"wrong reported GC IP not admitted");
    ip("GC",11,0,4);ip("SDMA0",7,0,0);
    check(!parse(good),"wrong reported SDMA IP not admitted");
    ip("SDMA0",6,0,0);
    fs::remove(iproot/"GC/0/revision");
    check(!parse(good),"partial reported IP revision must not silently change PRIV");
    fs::remove_all(path);

    GpuVaArena arena;
    check(!arena.reserve(0),"zero capacity rejected");
    check(!arena.reserve(GpuVaArena::kVramSlabBytes+1),"oversized physical cap rejected");
    check(bool(arena.reserve(1ull<<20)),"valid VA arena");
    check(!arena.alloc_va(static_cast<MemoryDomain>(255),4096),"unknown memory domain");
    auto a=arena.alloc_va(MemoryDomain::VramData,4096);
    check(a&&arena.vram_used_bytes()==4096,"valid allocation");
    arena.release_vram_accounting(8192);
    check(arena.vram_used_bytes()==4096,"oversized debit must not erase another allocation's charge");
    arena.release_vram_accounting(4096);
    check(arena.vram_used_bytes()==0,"valid retirement charge");
    return errors?1:0;
}

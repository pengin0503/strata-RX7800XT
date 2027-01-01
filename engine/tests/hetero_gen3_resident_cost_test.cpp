// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "strata/core/hetero_link_cost.hpp"
#include "strata/core/hetero_zerobubble_balancer.hpp"
#include "strata/core/pcie_dual_gpu_kv_pipeline_planner.hpp"
#include "strata/core/pcie_share_rule.hpp"
#include "../src/kfd_native/hetero_lm_partition.hpp"
#include "../src/kfd_native/kfd_hetero_codec_kv_estimate.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace strata::core;
using namespace strata::kfd::hetero;
constexpr uint64_t MiB=1ull<<20,GiB=1ull<<30;
bool near(double a,double b) { return std::abs(a-b)<=1e-9*std::max(1.,std::max(std::abs(a),std::abs(b))); }
void test_layer_join_and_leases() {
    HeteroExecutionShape s{4096,52,64};
    s.transfer=HeteroTransferProfile::gen3x4();s.transfer.relay_fence_us=5;
    NativeFfnLayerCosts mix{},uniform{};
    for(unsigned l=0;l<52;++l){
        const auto w=l<39?18:14;
        mix.add(w,w,w,4096,19968);uniform.add(12,13,14,4096,19968);
    }
    const uint64_t bytes=6279856128ull;
    assert(mix.complete(s,bytes));
    const double one_wire=4096.*5.125/3190.+5;
    double best_old=1e99,best_new=best_old;unsigned old_k=0,new_k=0;
    for(unsigned k=1;k<=74;++k){
        const auto join=[&](double unit){return std::max((78-k)*unit/624000.,k*unit/360000.+one_wire);};
        const double ref=39*join(4096*3*98)+13*join(4096*3*210);
        const double actual=mix.ar_seconds(k,s)*1e6;
        assert(std::abs(ref-actual)<1e-6);
        assert(std::abs(uniform.ar_seconds(k,s)*1e6-52*join(4096*(144+176+210)))<1e-6);
        const double old=GenericLmPartition::ffn_seconds(k,78,bytes/78,s)*1e6;
        if(old<best_old){best_old=old;old_k=k;}
        if(actual<best_new){best_new=actual;new_k=k;}
    }
    assert(old_k==27 && new_k==26 && std::abs(best_new-6709.248)<1e-6);
    auto missing=mix; missing.add(999,13,14,4096,19968);
    assert(!missing.complete(s,bytes));
    const auto f=s.ffn_wire_cost(512,320,512,true);
    assert(f.valid&&f.amd_d2h_bytes==122683392&&f.amd_h2d_bytes==218103808);
    assert(f.nv_h2d_bytes==76677120&&f.nv_d2h_bytes==136314880&&f.nv_d2h_calls==260&&f.layer_fences==52);
    const auto narrow=s.ffn_wire_cost(512,64,1,true);
    assert(narrow.nv_d2h_calls==52&&narrow.amd_h2d_bytes==52*4096*2);
    assert(s.lm_wire_cost(33).valid&&!s.lm_job_wire_cost(512,33).valid);
    assert(s.lm_job_wire_cost(512,32).valid);
    auto lm=s.lm_job_wire_cost(512,1);
    assert(lm.valid&&lm.amd_d2h_bytes==512*4096*2&&lm.nv_h2d_bytes==8192&&lm.nv_d2h_bytes==8);
    NativeLmResources b{8450*MiB,6200*MiB,15872*MiB,11300*MiB,128*MiB,202048*3360ull};
    for(bool joint:{false,true})for(bool dflash:{false,true}) {
        auto d=native_lm_decision(19968,26,dflash,true,s,b,202048,131328,true,10*MiB,true,32768,joint);
        assert(d.amd_rows==32768&&d.nv_rows==169280&&d.ffn.enabled&&!d.legacy_geometry);
        assert(d.lm_pin==14024960&&d.lm_cuda==602335232);
        assert(!native_lm_decision(19968,26,dflash,true,s,b,202048,131328,true,10*MiB,true,32769,joint).ffn.enabled);
        auto low=b;low.lm_pin_free=1;
        assert(!native_lm_decision(19968,26,dflash,true,s,low,202048,131328,true,10*MiB,true,32768,joint).ffn.enabled);
        auto h=native_lm_decision(19968,26,dflash,true,s,b,202048,131328,true,10*MiB,true,0,joint);
        assert(h.amd_rows==131328&&h.legacy_geometry);
    }
    for(unsigned blocks:{4u,5u,6u,7u,8u,78u}) {
        assert(max_split_blocks(blocks,UINT32_MAX)==blocks-4);
        assert(max_split_blocks(blocks,1)==std::min(1u,blocks-4));
        for(unsigned k=1;k<blocks;++k){
            const int width=int(blocks)*256;
            const auto phys=strata::kfd::ffn_plan::split_ffn(12,13,14,4096,width,width-int(k)*256);
            assert(phys);
            const auto ff=(phys->amd.bytes+phys->cuda.bytes)*52;
            auto p=HeteroSplitPlan::compute(width,k,false,ff,0,15872*MiB,11300*MiB,true,s);
            assert(p.enabled==(k<=blocks-4&&phys->amd.bytes*52+192*MiB<=15872*MiB && phys->cuda.bytes*52+s.cuda_reserve(k*256)<=11300*MiB));
        }
    }
    // Four PIPE/BORROW combinations plus a device loan just below a slot.
    for(bool pipe:{false,true})for(bool borrow:{false,true}){
        auto a=s;a.borrow_lm_stage=borrow;a.lm_upload_pipe=pipe;a.max_role_bytes_per_block=mix.largest_role;
        for(unsigned k:{1u,4u,26u}) {
            const auto l=CudaLmUploadLayout::make(70720,3360,pipe);
            const auto got=a.lm_lease(l,k);
            const uint64_t dev=std::min(kCudaUploadSlotBytes,k*mix.largest_role);
            assert(got.pin_borrowed==(borrow&&l.host_bytes()<=2*kCudaUploadSlotBytes));
            assert(got.device_borrowed==(borrow&&l.device_bytes()<=dev));
            const auto pin=uint64_t(kCudaLmMaxRows)*(2u*s.hidden+8u)+(got.pin_borrowed?0:l.host_bytes());
            assert(a.lm_host_bytes(70720,3360,k)==pin);
            assert(a.lm_device_extra_bytes(70720,3360,k)==cuda_lm_live_device_bytes(s.hidden,70720)+(got.device_borrowed?0:l.device_bytes()));
        }
    }
}

void test_layer_cut_controls() {
    const auto t=DualGpuKvPipeTopology::rx7800xt_plus_rtx3060_oculink_gen3x4();
    DualGpuKvPipeWorkload w{};w.num_layers=2;w.weight_bytes_per_layer=100*MiB;w.kv_bytes_per_layer_per_token=1024;
    w.hidden_dim=4096;w.context_tokens=4096;w.return_bytes_per_mb=MiB;
    auto p=DualGpuKvPipePlanner::plan(t,w,false);
    assert(p.naive_50_50_feasible&&near(p.effective_speedup,p.naive_50_50_speedup)&&std::abs(p.pipeline_total_ms-.808960)<1e-6);
    w.num_layers=11;
    for(auto rows:{1u,17u,65u,131u,3073u})for(auto max_m:{1u,2u,4u,17u,64u}){
        w.batch_tokens=rows;w.max_micro_batches=max_m;
        for(auto back:{uint64_t(0),8*MiB}){
            w.return_bytes_per_mb=back;
            auto got=DualGpuKvPipePlanner::plan(t,w,false);
            assert(got.status==DualGpuKvPipeStatus::PlannedDualGpu);
            double best=1e99,naive=0;uint32_t min_m=0;
            const double b=double(104*MiB);
            auto ref=[&](unsigned cut,unsigned m){
                double e0=0,ex=0,e1=0;
                for(unsigned j=0;j<m;++j){
                    const unsigned n=rows/m+(j<rows%m);
                    e0+=b/624e6*cut*n/rows;
                    ex=std::max(e0,ex)+(double(n)*8192./3.19e6);
                    e1=std::max(e1,ex)+b/360e6*(11-cut)*n/rows;
                }
                return e1+m*(back/3.19e6);
            };
            for(unsigned m=1;m<=std::min(max_m,rows);++m)for(unsigned cut=1;cut<11;++cut){
                const auto ms=ref(cut,m);
                if(ms<best){best=ms;min_m=m;naive=ref(5,m);}
            }
            assert(min_m&&near(got.pipeline_total_ms,best));
            assert(near(got.naive_50_50_speedup,got.baseline_gpu0_ms/naive));
        }
    }
    auto tight=t;tight.gpu1.vram_bytes=tight.gpu1.vram_headroom_bytes+110*MiB;
    w.max_micro_batches=1;w.batch_tokens=1;w.return_bytes_per_mb=0;
    p=DualGpuKvPipePlanner::plan(tight,w,false);
    assert(p.status==DualGpuKvPipeStatus::PlannedDualGpu&&!p.naive_50_50_feasible&&p.naive_50_50_speedup==0);
}

void test_trim_plan_index() {
    auto slow=[](int m,int n,int b,bool tail){
        CudaRelayChunkPlan f(m,b,tail);
        if(!f.valid()||n<=0||n>=m||f.count()<3)return m;
        int j=0;
        while(j<f.count()&&f.chunk(j).offset+f.chunk(j).rows<n)++j;
        if(j<1||j>=f.count()-1)return m;
        auto c=f.chunk(j);
        int t=c.offset+c.rows;
        CudaRelayChunkPlan p(t,b,tail);
        if(!p.valid()||p.count()!=j+1)return m;
        for(int i=0;i<p.count();++i)if(p.chunk(i).offset!=f.chunk(i).offset||p.chunk(i).rows!=f.chunk(i).rows)return m;
        return t;
    };
    for(int b:{7,64,128,256})for(bool tail:{false,true})for(int m=1;m<=1027;m+=7)
        for(int n=0;n<=m+1;n+=3)assert(trimmed_prefill_relay_rows(m,n,b,tail)==slow(m,n,b,tail));
    static_assert(trimmed_prefill_relay_rows(INT32_MAX,INT32_MAX-511,128,true)==2147483136);
}

void test_joint_physical_placement() {
    constexpr unsigned H=4096, B=78;
    HeteroExecutionShape s{H,52,64};
    s.transfer=HeteroTransferProfile::gen3x4();
    s.transfer.relay_fence_us=5;
    NativeFfnLayerCosts mix{};
    for(int l=0;l<52;++l) { auto q=l<39?18:14;mix.add(q,q,q,H,B*256); }
    constexpr uint64_t unit=(39*98ull+13*210ull)*3*H, bytes=unit*B, row=3360;
    assert(mix.complete(s,bytes));
    s.max_role_bytes_per_block=mix.largest_role;
    unsigned found_split=0,found_unsplit=0,found_none=0;
    for(int vocab:{4096,8192})for(uint64_t ac:{4600*MiB,5200*MiB,5800*MiB})
    for(uint64_t nc:{2300*MiB,2760*MiB})for(uint64_t pc:{uint64_t(300)<<10,4*MiB,32*MiB})
    for(bool pipe:{false,true})for(bool borrow:{false,true}){
        s.lm_upload_pipe=pipe;s.borrow_lm_stage=borrow;
        NativeLmResources b{bytes,300*MiB,ac,nc,pc,vocab*row};
        const auto got=native_lm_decision(B*256,0,false,true,s,b,vocab,0,false,0,true,0,true,&mix);
        double best=1e99;int best_k=0, best_a=0;
        for(unsigned k=1;k<=B-4;++k)for(int a=128;a<=vocab;a+=128) {
            const unsigned n=vocab-a;
            const uint64_t nr=k*unit+s.cuda_reserve(k*256);
            const uint64_t ar=(B-k)*unit+b.amd_without_lm+192*MiB+a*row;
            if(ar>ac||nr>nc)continue;
            const uint64_t nominal=std::min<uint64_t>(n,4096)*row;
            const uint64_t slot=pipe?std::min(nominal,4*MiB)/(row*8)*(row*8):nominal;
            const uint64_t pin=slot*(pipe&&n*row>slot?2:1);
            const uint64_t live_pin=32*(2*H+8);
            const uint64_t loan_cap=std::min<uint64_t>(4*MiB,k*uint64_t(H)*210);
            if(n && (live_pin+(borrow&&pin<=8*MiB?0:pin)>pc ||
                     n*row+std::max<uint64_t>(32*MiB,cuda_lm_live_device_bytes(H,n)+(borrow&&slot<=loan_cap?0:slot))>nc-nr))continue;
            auto layer=[&](uint64_t u){return std::max((B-k)*double(u)/624e9,k*double(u)/360e9+(H*5.125/3.19e9+5e-6));};
            const double lm=n?std::max(a*row/624e9,n*row/360e9+(2.*H+8)/3.19e9+5e-6):a*row/624e9;
            const double time=39*layer(H*3*98)+13*layer(H*3*210)+lm;
            if(time<best){best=time;best_k=k;best_a=a;}
        }
        assert(got.ffn.enabled==bool(best_k));
        if(best_k){assert(got.ffn.split_blocks==unsigned(best_k)&&got.amd_rows==best_a);
            (got.nv_rows?found_split:found_unsplit)++;
        }else found_none++;
    }
    assert(found_split&&found_unsplit&&found_none);
}

int main() {
    test_joint_physical_placement();
    test_trim_plan_index();
    test_layer_join_and_leases();test_layer_cut_controls();
    assert(near(kPcieGen3x4NominalGBps,3.93846153846));
    constexpr HeteroExecutionShape legacy{4096,52,64};
    auto shape=legacy;
    shape.transfer=HeteroTransferProfile::gen3x4();
    for(unsigned rows:{1u,16u,32u,64u,65u,512u,8192u}) {
        for(bool f16:{false,true}) {
            auto cv=shape.wire_cost(rows,f16);
            assert(cv.valid);
            const uint64_t n=uint64_t(rows)*52*4096;
            assert(cv.nv_h2d_bytes==n+n/8 && cv.amd_d2h_bytes==cv.nv_h2d_bytes);
            assert(cv.nv_d2h_bytes==n*(f16?2:4) && cv.amd_h2d_bytes==cv.nv_d2h_bytes);
            assert(cv.nv_h2d_calls==uint64_t(shape.cuda_chunks(rows))*52 && cv.nv_d2h_calls==cv.nv_h2d_calls);
            assert(cv.layer_fences==52);
            assert(near(cv.ms(shape.transfer),legacy.relay_ms(rows,f16)));
        }
    }
    shape.transfer.nv_h2d_gbs=3.38;
    shape.transfer.nv_d2h_gbs=3.19;
    shape.transfer.amd_d2h_gbs=12;
    shape.transfer.amd_h2d_gbs=11;
    shape.transfer.nv_h2d_us=2;
    shape.transfer.nv_d2h_us=3;
    shape.transfer.relay_fence_us=1;
    auto cv=shape.wire_cost(65,true);
    double known=cv.nv_h2d_bytes/3.38e6+cv.nv_d2h_bytes/3.19e6+cv.amd_d2h_bytes/12e6+cv.amd_h2d_bytes/11e6+
        (cv.nv_h2d_calls*2+cv.nv_d2h_calls*3+cv.layer_fences)*.001;
    assert(near(cv.ms(shape.transfer),known));
    auto lm=shape.lm_wire_cost(32);
    assert(lm.nv_h2d_bytes==32*4096*2 && lm.nv_d2h_bytes==32*8 && lm.amd_h2d_bytes==0);
    // Explicit 78-block measured baseline unchanged for both light and heavy
    // quantized FFN resident geometry, unconstrained capacity.
    for(uint64_t per:{108*MiB,152*MiB}) {
      auto a=HeteroSplitPlan::compute(19968,0,false,per*78,0,16*GiB,12*GiB,true,legacy);
      assert(a.enabled && a.split_blocks==(per==108*MiB?26u:20u));
      auto q=HeteroSplitPlan::compute(19968,0,false,per*78,0,16*GiB,12*GiB,true,shape);
      assert(q.enabled);
      for(uint32_t k=1;k<75;++k) {
        const auto exact=HeteroSplitPlan::compute(19968,k,false,per*78,2*GiB,16*GiB,12*GiB,true,shape);
        const bool fits=(78-k)*per+2*GiB+192*MiB<=16*GiB &&
                        k*per+shape.cuda_reserve(k*256)<=12*GiB;
        assert(exact.enabled==fits);
      }
    }
    auto invalid=shape;
    invalid.transfer.nv_h2d_gbs=std::numeric_limits<double>::quiet_NaN();
    assert(!invalid.profile_usable()&&near(invalid.relay_ms(1,false),legacy.relay_ms(1,false)));
    assert(actual_fp16_glob_kv_bytes(UINT32_MAX,UINT32_MAX)==UINT64_MAX);
    assert(legacy_est_glob_kv_bytes(1,false,UINT32_MAX,UINT32_MAX)==UINT64_MAX);
    assert(actual_fp16_glob_kv_bytes(131072,1024)==uint64_t{13}*2*131072*1024*2);
    // LM partition search parity against independent exhaustive geometry/cost
    // oracle on varying quantization sizes, shapes, profiles and budgets.
    for(uint32_t hidden:{1024u,2048u,4096u})
    for(uint64_t row:{840ull,1024ull,1680ull})
    for(uint64_t ac:{1280*MiB,1536*MiB})
    for(uint64_t nc:{512*MiB,768*MiB}) {
      auto s=shape;s.hidden=hidden;s.layers=28;
      int inter=16*256,vocab=32768;
      uint64_t ff=128*MiB,base=512*MiB;uint32_t ref=HeteroSplitPlan::compute(inter,0,false,ff,0,UINT64_MAX,UINT64_MAX,true,s).split_blocks;
      auto got=GenericLmPartition::compute(inter,0,0,ff,base,ac,nc,32*MiB,vocab,row,true,s,{});
      bool found=false;uint32_t best_k=0;double best=0;
      for(uint32_t k=1;k<=12;++k)for(int a=128;a<=vocab-32;a+=128) {
        const int n=vocab-a;
        const auto res=GenericLmPartition::reserve_nv(s,n,row);
        if(res>nc||s.lm_host_bytes(n,row)>32*MiB)continue;
        if(!HeteroSplitPlan::compute(inter,k,false,ff,base+uint64_t(a)*row,ac,nc-res,true,s).enabled)continue;
        const auto cost=GenericLmPartition::split_seconds(a,n,row,s);
        if(!found||GenericLmPartition::distance(k,ref)<GenericLmPartition::distance(best_k,ref)||
           (GenericLmPartition::distance(k,ref)==GenericLmPartition::distance(best_k,ref)&&cost<best)) {
           found=true;best_k=k;best=cost;
        }
      }
      assert(got.ffn.enabled==found);
      if(found){assert(got.ffn.split_blocks==best_k);assert(near(got.estimated_seconds,best));}
    }
    // Explicit budgets: 16 GiB AMD, 12 GiB NVIDIA, 32 GiB RAM (actual
    // caller-provided free space subtracts KV/scratch/other processes).
    auto cfg=HeteroBalancerConfig::dual_gpu_zen5_oculink_gen3x4();
    cfg.amd.vram_or_ram_bytes=16*GiB;cfg.nvidia.vram_or_ram_bytes=12*GiB;cfg.cpu.vram_or_ram_bytes=32*GiB;
    cfg.amd.live_reserved_bytes=2*GiB;cfg.nvidia.live_reserved_bytes=1*GiB;cfg.cpu.live_reserved_bytes=24*GiB;
    cfg.amd.resident_bytes_per_unit=GiB;cfg.nvidia.resident_bytes_per_unit=GiB;cfg.cpu.resident_bytes_per_unit=GiB;
    HeteroZeroBubbleBalancer bal(cfg);
    auto fit=bal.plan_hetero_step(32,4096,4096);
    assert(fit.valid && fit.amd_work_units<=14 && fit.nvidia_work_units<=11 && fit.cpu_work_units<=8);
    assert(!bal.plan_hetero_step(34,4096,4096).valid);
    assert(fit.amd_only_est_us==0);
    assert(near(fit.nvidia_pcie_est_us,fit.nvidia_work_units*8192./3190.));
    cfg.resident_gpu_first=true;
    HeteroZeroBubbleBalancer resident(cfg);
    auto warm=resident.plan_hetero_step(24,65536,65536);
    assert(warm.valid && warm.cpu_work_units==0 && warm.amd_work_units+warm.nvidia_work_units==24);
    auto cold=resident.plan_hetero_step(26,65536,65536);
    assert(cold.valid && cold.cpu_work_units==1 && cold.amd_work_units==14 && cold.nvidia_work_units==11);
    // Exact miss assignment parity vs exhaustive search including an
    // uneconomical cold PCIe path where zero transfers is correct.
    for(uint32_t jobs=1;jobs<40;++jobs)for(uint64_t bytes:{uint64_t{4},uint64_t{1024},uint64_t{65536},1*MiB})
    for(double bw:{3.19,3.38,24.})for(double lat:{0.,2.,30.}) {
      double pool=18.,ceil=.95;
      auto plan=strata::pcie_share_for_jobs(bw,pool,jobs,bytes,ceil,true,lat);
      assert(plan.valid && plan.link_jobs+plan.host_jobs==jobs);
      double best=std::numeric_limits<double>::infinity();
      for(uint32_t n=0;n<=uint32_t(ceil*jobs);++n)
          best=std::min(best,std::max(n*(bytes/(bw*1e3)+lat),(jobs-n)*bytes/(strata::pcie_pool_k(pool,true)*pool*1e3)));
      assert(near(plan.predicted_us,best));
    }
    assert(strata::pcie_share_for_jobs(3.19,40,1,128,1,true,30).link_jobs==0);
    assert(strata::pcie_share_for_fast(INFINITY,1,.95,true,true)==.10);
    auto topo=DualGpuKvPipeTopology::rx7800xt_plus_rtx3060_oculink_gen3x4();
    DualGpuKvPipeWorkload w{};
    w.num_layers=48;w.weight_bytes_per_layer=360*MiB;w.kv_bytes_per_layer_per_token=16384;
    w.hidden_dim=5120;w.batch_tokens=65;w.context_tokens=4096;w.return_bytes_per_mb=8;
    w.extra_kv_xfer_bytes_per_mb=128;
    for(uint32_t ctx:{4096u,8192u,16384u}) {
        w.context_tokens=ctx;
        auto p=DualGpuKvPipePlanner::plan(topo,w,false);
        if(p.status!=DualGpuKvPipeStatus::PlannedDualGpu)continue;
        assert(p.directional_profile&&p.amd_leg_unmeasured);
        assert(p.nv_h2d_bytes==65*5120*2+p.micro_batch_count*128);
        assert(p.nv_d2h_bytes==p.micro_batch_count*8);
        assert(p.amd_d2h_bytes==p.nv_h2d_bytes&&p.amd_h2d_bytes==p.nv_d2h_bytes);
        assert(p.host_handoffs==p.micro_batch_count);
        assert(p.gpu0_vram_used_bytes+topo.gpu0.vram_headroom_bytes<=topo.gpu0.vram_bytes);
        assert(p.gpu1_vram_used_bytes+topo.gpu1.vram_headroom_bytes<=topo.gpu1.vram_bytes);
    }
    w.context_tokens=4096;
    topo.host_pinned_cap_bytes=1*MiB;topo.host_other_live_pinned_bytes=1*MiB;
    assert(DualGpuKvPipePlanner::plan(topo,w,false).status==DualGpuKvPipeStatus::HostBounceCapExceeded);
    std::cout<<"Gen3 relay/placement tests passed\n";
}

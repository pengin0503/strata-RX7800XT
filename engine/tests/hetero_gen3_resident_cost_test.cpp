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
int main() {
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

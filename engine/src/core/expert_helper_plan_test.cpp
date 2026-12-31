#include "strata/core/expert_helper_plan.hpp"
#include "strata/core/helper_read_dedup.hpp"
#include "strata/core/expert_cache_lfu_state.hpp"
#include <cassert>
#include <iostream>
#include <random>
using namespace strata::core;
int main() {
    std::mt19937 rng(42);
    for(int trial=0;trial<100;++trial) {
        constexpr int L=36,E=512;
        std::vector<std::pair<int32_t,int32_t>> ranked;
        std::vector<uint8_t> claimed(L*E),primary(L*E),picked(L*E);
        for(size_t i=0;i<claimed.size();++i){claimed[i]=rng()%7==0;primary[i]=rng()%5==0;}
        for(int i=0;i<5000;++i)ranked.push_back({int(rng()%(L+2))-1,int(rng()%(E+2))-1});
        const uint64_t budget=100000+(rng()%100000);const int max_slots=5+rng()%500;
        const bool native=trial%2==0,limited=trial%3!=0;
        std::vector<std::pair<int32_t,int32_t>> want;
        std::vector<int64_t> sizes;uint64_t sum=0;
        auto bytes=[](int l){return 1500+l*207;};
        for(auto p:ranked) {
           if(p.first<0||p.first>=L||p.second<0||p.second>=E)continue;
           size_t idx=size_t(p.first)*E+p.second;
           if(claimed[idx]||primary[idx]||picked[idx])continue;
           uint64_t b=native?uint64_t((bytes(p.first)+255)&~255):4096;
           if(limited&&sum+b>budget)continue;
           want.push_back(p);if(native)sizes.push_back(bytes(p.first));
           picked[idx]=1;sum+=b;
           if(want.size()==size_t(max_slots))break;
        }
        size_t lookups=0;
        auto got=select_helper_experts(ranked,L,E,max_slots,budget,limited,native,4096,&claimed,
          [&](int l,int e){return primary[l*E+e]!=0;},
          [&](int l){++lookups;return bytes(l);});
        assert(got.experts==want&&got.native_sizes==sizes&&got.bytes==sum&&lookups<=L);
    }
    for(size_t helpers:{1u,2u,8u}) {
      std::vector<int32_t> l(10000),e(10000);std::vector<uint8_t*> d(10000);
      uint8_t tmp=1;
      for(size_t i=0;i<l.size();++i){l[i]=int(i%36);e[i]=int(i%512);d[i]=i%5?&tmp:nullptr;}
      std::vector<HelperReadBatch> b;
      auto owner=[&](int32_t l,int32_t e){return l%7==0?helpers:size_t(e)%helpers;};
      assert(group_helper_reads(l.data(),e.data(),d.data(),l.size(),helpers,owner,b));
      for(size_t k=0;k<helpers;++k) {
         size_t j=0;
         for(size_t i=0;i<l.size();++i)if(d[i]&&owner(l[i],e[i])==k) {
            assert(b[k].original[j]==i&&b[k].layers[j]==l[i]&&b[k].experts[j]==e[i]&&b[k].dst[j]==d[i]);++j;
         }
         assert(j==b[k].original.size());
      }
      std::fill(d.begin(),d.end(),nullptr);
      assert(!group_helper_reads(l.data(),e.data(),d.data(),l.size(),helpers,owner,b));
      for(auto& x:b)assert(x.original.empty());
    }
    {
      constexpr size_t n=96, unique=12, blob=64*1024;
      std::vector<uint8_t> source(unique*blob), output(n*blob,0xa5);
      for(size_t i=0;i<source.size();++i)source[i]=(uint8_t)((i*31+(i>>8))%251);
      std::vector<HelperReadSpan> spans(n);
      std::vector<uint8_t> hit(n,0);
      HelperReadDedup plan;
      for(size_t i=0;i<n;++i)spans[i]={source.data()+((i*5)%unique)*blob,output.data()+i*blob,blob};
      assert(plan.prepare(spans));
      size_t copies=0;
      for(size_t i=0;i<n;++i)if(plan.first[i]==i){
          const auto& s=spans[i];std::memcpy(s.dest,s.source,s.bytes);hit[i]=1;++copies;
      }
      plan.land(spans,hit.data());assert(copies==unique);
      for(size_t i=0;i<n;++i)assert(hit[i]&&std::memcmp(spans[i].dest,spans[i].source,blob)==0);
      std::fill(hit.begin(),hit.end(),0);
      std::fill(output.begin(),output.end(),0xa5);
      // Simulate failure on the third submitted source. Only successful
      // source receipts can publish their duplicates after the fence.
      size_t completed=0;
      for(size_t i=0;i<n;++i)if(plan.first[i]==i && completed<2){
          std::memcpy(spans[i].dest,spans[i].source,blob);hit[i]=1;++completed;
      }
      plan.land(spans,hit.data());
      size_t landed=0;
      for(size_t i=0;i<n;++i){
          if(hit[i]){assert(std::memcmp(spans[i].dest,spans[i].source,blob)==0);++landed;}
          else assert(spans[i].dest[0]==0xa5);
      }
      assert(landed==16);
      spans[7].dest=spans[6].dest+1;
      assert(!plan.prepare(spans)); // overlap retains original ordered DMA
      assert(helper_active_reduce_bytes(1,8)==64&&helper_active_reduce_bytes(16,8)==1024);
      assert(helper_active_reduce_bytes(SIZE_MAX,8)==0);
      std::cout<<"helper duplicate D2H: "<<n<<" -> "<<copies<<" blobs ("<<n*blob
               <<" -> "<<copies*blob<<" bytes), partial success exact; active 1/16-row reduce metadata 1024 -> 64 B\n";
    }
    LfuGuardState st;st.reset(4,8,4);
    std::vector<int32_t> residents(32,-1);residents[2]=0;residents[16]=1;
    st.backfill_from_residency(residents,4);
    assert(st.slot_owner[0]==2&&st.slot_owner[1]==16);
    st.remember_slot(2,17); // admission while LFU policy temporarily off
    assert(st.slot_owner[2]==17&&st.freq[17]==1);
    st.record_hit(18,2); // replacement has changed the resident
    assert(st.slot_owner[2]==18);
    st.remember_slot(3,size_t(INT32_MAX)+3);
    assert(st.slot_owner[3]==size_t(INT32_MAX)+3);
    st.backfill_from_residency(residents,2);
    assert(st.slot_owner[2]==LfuGuardState::no_owner&&st.slot_owner[3]==LfuGuardState::no_owner);
    std::cout<<"expert helper rank/transport/LFU tests passed\n";
}

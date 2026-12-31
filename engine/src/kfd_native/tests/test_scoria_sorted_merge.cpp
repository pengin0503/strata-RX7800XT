#include "../../glimmer/hip/glimmer_df2_topk.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace strata::glimmer::draft_topk;
int main() {
    std::mt19937 rng(1700);
    uint64_t rounds=0, read_bound=0;
    for(int count:{0,1,12,16,64,128,1024}) for(int run=0;run<256;run++){
        std::array<float,1024> v;
        std::array<int32_t,1024> ids;
        std::vector<Candidate> oracle;
        for(int i=0;i<1024;i++){
            const int id=(i*317)%1024;
            const float score=(run%3==0 && i%17==0)?INFINITY:
                run%3==1 && i%13==0?0.f:float(int(rng()%29)-14);
            if(i<count && (run%5!=1 || i%5!=0)){
                v[i]=score;ids[i]=id;oracle.push_back({v[i],ids[i]});
            }else{v[i]=-INFINITY;ids[i]=-1;}
        }
        std::sort(oracle.begin(),oracle.end(),[](auto a,auto b){return better(a,b);});
        for(int part=0;part<64;part++){
            std::array<Candidate,16> a{};
            for(int i=0;i<16;i++)a[i]={v[16*part+i],ids[16*part+i]};
            std::stable_sort(a.begin(),a.end(),[](auto x,auto y){return better(x,y);});
            for(int i=0;i<16;i++){v[16*part+i]=a[i].value;ids[16*part+i]=a[i].index;}
        }
        // Instrument exactly the same cursor logic as the wave kernel.
        std::array<SortedHeadPair<16>,32> lanes;
        uint32_t reads=0;
        auto load=[&](uint32_t part,uint32_t rank){++reads;return Candidate{v.at(part*16+rank),ids.at(part*16+rank)};};
        for(uint32_t lane=0;lane<32;lane++)lanes[lane].initialize(lane,load);
        for(unsigned rank=0;rank<16;rank++){
            Candidate winner{-INFINITY,-1};
            for(auto& lane:lanes)if(better(lane.best(),winner))winner=lane.best();
            const auto ref=rank<oracle.size()?oracle[rank]:Candidate{-INFINITY,-1};
            assert(winner.index==ref.index && winner.value==ref.value);
            if(rank!=15)for(auto& lane:lanes)lane.advance(winner,load);
        }
        assert(reads<=79);
        read_bound=std::max(read_bound,uint64_t(reads));++rounds;
    }
    std::printf("sorted merge %llu full rows; max %llu candidate reads versus 1024\n",
        (unsigned long long)rounds,(unsigned long long)read_bound);
}

// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "../relay_owner_phase.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <random>
using namespace strata::kfd::cuda_ffn;

int main() {
    // Compare independently computed snapshots against random owner changes;
    // non-owning views never acquire or retire an allocation.
    std::mt19937 rng(20270101);
    RelayOwnerCounter c;
    std::array<RelayOwnerSlot,128> slots{};
    std::array<uint64_t,slots.size()> reference{};
    uint64_t live=0,peak=0,inc=0,dec=0;
    for(int i=0;i<100000;++i){
        const auto idx=rng()%slots.size();
        if(reference[idx]){
            live-=reference[idx];dec+=reference[idx];reference[idx]=0;
            c.retired(slots[idx]);
        }else{
            const uint64_t n=1+(rng()%700000);
            reference[idx]=n;live+=n;inc+=n;
            peak=std::max(peak,live);
            c.acquired(slots[idx],n);
        }
        if(i%73==0){
            const auto r=c.finish();
            assert(r.known && r.live==live && r.peak==peak && r.acquired==inc && r.retired==dec);
            peak=live;inc=dec=0;
        }
    }
    RelayOwnerCounter retry;
    RelayOwnerSlot s{};
    int backing=0;int* p=&backing;
    retry.acquired(s,32);assert(retry.finish().peak==32);
    for(int i=0;i<2;++i){
        assert(retire_relay_owner(p,s,retry,[](int*){return 1;})==1 && p==&backing);
        const auto unknown=retry.finish();
        assert(!unknown.known && unknown.live==32 && unknown.retired==0);
    }
    assert(retire_relay_owner(p,s,retry,[](int*){return 0;})==0 && !p);
    assert(!retry.finish().known); // the beginning of this phase was uncertain
    assert(retry.finish().known && retry.finish().live==0);
    assert(retire_relay_owner(p,s,retry,[](int*){assert(false);return 1;})==0);
    RelayOwnerCounter bad;
    bad.acquired(s,UINT64_MAX);
    RelayOwnerSlot extra{};bad.acquired(extra,1);
    assert(!bad.finish().known); // no wrapped success receipt
}

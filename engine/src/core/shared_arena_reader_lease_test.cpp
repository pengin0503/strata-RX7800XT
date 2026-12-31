#include "strata/core/shared_arena_reader_lease.hpp"
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
using namespace strata::core;
int main() {
    int checks=0;
    auto check=[&](bool ok,const char* why){++checks;if(!ok){std::fprintf(stderr,"FAIL: %s\n",why);std::exit(1);}};
    using R=SharedArenaReaderLease::Result;
    std::atomic<uint64_t> state{0};
    auto alive=[](uint64_t pid){return pid==17 || pid==19;};
    uint64_t old=0;
    {
        SharedArenaReaderLease a(&state,17),same_pid(&state,17),other(&state,19);
        check(a.try_claim(alive,old)==R::acquired && old==0,"first owner");
        check(same_pid.try_claim(alive,old)==R::waiting && old==17,"same PID is not a second leader");
        check(other.try_claim(alive,old)==R::waiting,"other live PID waits");
    }
    check(state.load()==0,"failed/abandoned load releases claim");
    state.store(99); // dead PID left partial payload
    {
        SharedArenaReaderLease a(&state,17);
        check(a.try_claim(alive,old)==R::acquired && old==99,"dead process reclaimed");
        check(a.publish(),"publish only by winner");
    }
    check(state.load()==SharedArenaReaderLease::filled,"published state survives destruction");
    SharedArenaReaderLease reader(&state,19);
    check(reader.try_claim(alive,old)==R::ready,"filled replica skips read");
    check(!reader.publish(),"replica cannot publish");
    // Real parallel same-PID acquisition: hold the winner while every
    // contender attempts claiming, and prove only one load starts.
    state.store(0);
    std::atomic<int> ready{0},winners{0},waiting{0};
    std::vector<std::thread> threads;
    constexpr int n=16;
    for(int i=0;i<n;++i) threads.emplace_back([&] {
        SharedArenaReaderLease l(&state,17);
        uint64_t previous=0;
        const auto r=l.try_claim(alive,previous);
        if(r==R::acquired) ++winners;
        if(r==R::waiting) ++waiting;
        ++ready;
        while(ready.load()!=n) std::this_thread::yield();
        if(r==R::acquired && !l.publish()) std::abort();
    });
    for(auto& t:threads)t.join();
    check(winners==1 && waiting==n-1,"one reader across parallel threads");
    check(state.load()==SharedArenaReaderLease::filled,"one publication");
    std::printf("shared_arena_reader_lease_test: %d checks\n",checks);
}

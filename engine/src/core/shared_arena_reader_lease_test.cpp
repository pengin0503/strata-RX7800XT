#include "strata/core/shared_arena_reader_lease.hpp"
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <chrono>
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <new>
#endif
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
#if defined(__linux__) && defined(SYS_futex) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if constexpr(std::atomic<uint64_t>::is_always_lock_free && sizeof(std::atomic<uint64_t>)==8) {
        // Genuine separate-process waiter, not FUTEX_PRIVATE. A publication
        // and a failed owner must both wake a follower promptly; the
        // follower still verifies the 64-bit state with acquire semantics.
        struct Shared {
            std::atomic<uint64_t> state{0};
            uint64_t payload=0;
            uint64_t published_ns=0, observed_ns=0;
        };
        auto now=[](){return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();};
        void* mem=mmap(nullptr,sizeof(Shared),PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
        check(mem!=MAP_FAILED,"shared waiter fixture");
        auto* sh=new(mem) Shared;
        for(bool abandon:{false,true}) {
            sh->state.store(0);sh->payload=0;sh->published_ns=sh->observed_ns=0;
            SharedArenaReaderLease owner(&sh->state,17);
            check(owner.try_claim(alive,old)==R::acquired,"parent owns shared claim");
            int pipefd[2];
            check(pipe(pipefd)==0,"shared waiter pipe");
            const pid_t child=fork();
            check(child>=0,"fork shared waiter");
            if(child==0) {
                close(pipefd[0]);
                SharedArenaReaderLease follower(&sh->state,19);
                uint64_t prev=0;
                if(follower.try_claim(alive,prev)!=R::waiting || prev!=17) _exit(10);
                const char ready='y';
                if(write(pipefd[1],&ready,1)!=1) _exit(11);
                const auto wait=follower.wait_for_change(prev,std::chrono::seconds(2));
                // A genuine futex timeout after the parent's publication
                // indicates the wake was lost. Portable fallback remains
                // legal on kernels/sandboxes that do not support futex.
                if(wait==SharedArenaReaderLease::WaitOutcome::timeout) _exit(14);
                const auto result=follower.try_claim(alive,prev);
                sh->observed_ns=now();
                if(abandon) {
                    if(result!=R::acquired || !follower.publish()) _exit(12);
                } else if(result!=R::ready || sh->payload!=0x12345678u) _exit(13);
                _exit(0);
            }
            close(pipefd[1]);
            char ready=0;
            check(read(pipefd[0],&ready,1)==1 && ready=='y',"child is awaiting parent");
            close(pipefd[0]);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            sh->payload=0x12345678u;sh->published_ns=now();
            if(abandon) owner.relinquish();
            else check(owner.publish(),"parent release publication");
            int status=0;
            check(waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==0,
                  "cross-process follower observes publication/relinquishment");
            check(sh->state.load()==SharedArenaReaderLease::filled,"shared readiness remains published");
            check(sh->observed_ns>=sh->published_ns,"shared monotonic clock");
            const double ms=double(sh->observed_ns-sh->published_ns)/1e6;
            std::printf("shared arena %s wake %.3f ms\n",abandon?"abandon":"publish",ms);
            // Seccomp may block futex; that valid portable fallback would
            // wait for the 5s deadline. The local timing reports the actual
            // platform behavior; no fragile real-time threshold in CI.
        }
        sh->~Shared();
        munmap(mem,sizeof(Shared));
    }
#endif
    std::printf("shared_arena_reader_lease_test: %d checks\n",checks);
}

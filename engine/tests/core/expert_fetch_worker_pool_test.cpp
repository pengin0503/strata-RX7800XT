#include "strata/core/expert_fetch_worker_pool.hpp"
#include "strata/core/expert_aio_receipt.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <new>

static thread_local long fail_after=-1;
void* operator new(size_t n){if(fail_after==0){fail_after=-1;throw std::bad_alloc();}if(fail_after>0)--fail_after;if(void*p=std::malloc(n?n:1))return p;throw std::bad_alloc();}
void operator delete(void*p)noexcept{std::free(p);}
void operator delete(void*p,size_t)noexcept{std::free(p);}
static int checks=0;
static void check(bool v,const char* why){++checks;if(!v){std::fprintf(stderr,"FAIL: %s\n",why);std::exit(1);}}
int main(){
    using strata::core::FetchWorkerPool;
    using namespace std::chrono_literals;
    // Exercise actual owner-directory, callable and batch allocation failures.
    // A false receipt may safely run the caller's synchronous fallback once.
    for(long fail=0;fail<12;++fail){
        FetchWorkerPool pool;
        int owner=0;std::atomic<int> runs{0};std::array<int,64> cap{};cap[61]=1;
        // warm the worker but leave the asynchronous-owner directory unallocated
        auto warm=pool.submit(1,[]{});check(bool(warm),"warm worker");pool.wait_and_recycle(warm);
        auto work=[cap,&runs]{runs+=cap[61];};
        fail_after=fail;
        bool started=pool.start_async(&owner,1,work);
        fail_after=-1;
        if(started)check(pool.wait_async(&owner),"published owner has a completion receipt");
        else {check(!pool.wait_async(&owner) && runs.load()==0,"failed submit did not orphan any worker");work();}
        check(runs.load()==1 && !pool.wait_async(&owner),"one exact fill after allocation failure or success");
    }
    {
        FetchWorkerPool pool;int owner=0;std::promise<void> entered,done;auto ready=done.get_future();
        check(pool.start_async(&owner,1,[&]{entered.set_value();ready.wait();}),"start blocked owner");entered.get_future().wait();
        std::promise<void> wait1_started,wait2_started;
        auto first=std::async(std::launch::async,[&]{wait1_started.set_value();return pool.wait_async(&owner);});wait1_started.get_future().wait();
        auto second=std::async(std::launch::async,[&]{wait2_started.set_value();return pool.wait_async(&owner);});wait2_started.get_future().wait();
        check(first.wait_for(25ms)==std::future_status::timeout && second.wait_for(25ms)==std::future_status::timeout,"both waiters retain in-flight owner receipt");
        check(!pool.start_async(&owner,1,[]{std::abort();}),"duplicate owner cannot replace active receipt");
        done.set_value();check(first.get() && second.get(),"both waiters see positive completion");
        check(!pool.wait_async(&owner),"owner retired exactly once");
        check(pool.start_async(&owner,1,[]{})&&pool.wait_async(&owner),"owner may be used again after completion");
    }
    {
        FetchWorkerPool pool;std::atomic<int> total{0};
        for(int i=0;i<512;++i){auto b=pool.submit(3,[&]{++total;});check(bool(b),"reuse batch");pool.wait_and_recycle(b);}
        check(total==1536,"each queued work item executes exactly once");
    }
    {
        using namespace strata::core;
        uint64_t ctx=17;int calls=0,err=EINTR;
        check(retire_expert_aio_context(ctx,[&](uint64_t id){check(id==17,"context identity preserved on retry");return ++calls<3?-1L:0L;},[&]{return err;}) && !ctx && calls==3,"EINTR retries before positive destruction");
        ctx=19;err=EIO;calls=0;
        check(!retire_expert_aio_context(ctx,[&](uint64_t){++calls;return -1L;},[&]{return err;}) && ctx==19 && calls==1,"failed destruction preserves outstanding context identity");
        ExpertAioWaveReceipt<4> wave(256,3);
        check(!wave.accept(255,1,1,8,0,8) && !wave.accept(259,1,1,8,0,8),"foreign wave completion rejected");
        check(!wave.accept(256,2,1,8,0,8) && !wave.accept(256,1,1,9,0,8) && !wave.accept(256,1,1,8,1,8),"foreign object/extent/result rejected");
        check(wave.accept(258,3,3,8,0,8)&&!wave.accept(258,3,3,8,0,8)&&!wave.complete(),"out-of-order receipt accepted once");
        check(wave.accept(256,1,1,-EIO,0,8)&&wave.accept(257,2,2,4,0,8)&&wave.complete(),"negative result and short read still prove exact per-request completion");
    }
    std::printf("expert fetch worker pool: %d checks passed\n",checks);
}

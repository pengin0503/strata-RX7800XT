#include "strata/core/stage_directory.hpp"
#include "strata/core/expert_io_queue.hpp"
#include <unordered_set>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>
#include <memory>
#include <random>
#include <chrono>
using namespace strata::core;
static size_t allocs=0;
static bool reject_alloc=false;
template<class T> struct CountingAllocator {
    using value_type=T;
    CountingAllocator()=default;
    template<class U> CountingAllocator(const CountingAllocator<U>&) {}
    T* allocate(size_t n) {
        if(reject_alloc) throw std::bad_alloc();
        ++allocs;
        return std::allocator<T>{}.allocate(n);
    }
    void deallocate(T* p,size_t n){std::allocator<T>{}.deallocate(p,n);}
    template<class U> bool operator==(const CountingAllocator<U>&)const{return true;}
    template<class U> bool operator!=(const CountingAllocator<U>&)const{return false;}
};
int main() {
    int checks=0;
    auto check=[&](bool ok,const char* why){++checks;if(!ok){std::fprintf(stderr,"FAIL: %s\n",why);std::exit(1);}};
    size_t cap=0,growth=0,old_growth=0,old_cap=0;
    for(size_t n=1;n<=257;++n){
        if(n>cap){cap=stage_directory_capacity(cap,n);++growth;}
        if(n>old_cap){old_cap=n==1?64:n;++old_growth;}
        check(cap>=n,"capacity sufficient");
    }
    check(growth==4 && old_growth==194,"geometric growth for a real-sized directory");
    using Map=std::unordered_map<int64_t,size_t,std::hash<int64_t>,std::equal_to<int64_t>,
        CountingAllocator<std::pair<const int64_t,size_t>>>;
    Map map;
    map.reserve(512);
    constexpr size_t n=257;
    std::vector<int64_t> keys(n);
    for(size_t i=0;i<n;++i){keys[i]=int64_t(i);map.emplace(keys[i],i);}
    const size_t base=allocs;
    reject_alloc=true; // eviction must remain possible when allocation is refused
    for(int64_t i=0;i<10000;++i){
        const size_t slot=size_t(i)%n;
        const auto key=100000+i;
        check(rekey_stage_directory(map,keys[slot],key,slot),"hot rekey does not allocate");
        check(map.count(keys[slot])==0 && map.at(key)==slot && map.size()==n,"exact directory mapping");
        keys[slot]=key;
    }
    check(allocs==base,"no node allocation across 10K evictions");
    check(!rekey_stage_directory(map,keys[0],keys[1],0) && map.at(keys[0])==0,"duplicate key leaves victim intact");
    check(!rekey_stage_directory(map,keys[0],int64_t(999999),1) && map.at(keys[0])==0,"wrong slot refused before extraction");
    check(!rekey_stage_directory(map,int64_t(-1),int64_t(999999),n) && map.size()==n,"failed new insert leaves map intact");
    reject_alloc=false;
    check(rekey_stage_directory(map,int64_t(-1),int64_t(999999),n) && map.at(999999)==n,"new slot inserts after recovery");
    // Same victim, including pending slots, layer age boundaries,
    // sequence age boundaries, new allocation and recency hits.
    std::mt19937_64 rng(0x71B);
    StageAgeOrder order;
    std::vector<char> busy;
    std::vector<uint64_t> ep,used;
    uint64_t seq=0,epoch=0;
    auto scan=[&](uint64_t e,uint64_t q) {
        size_t v=busy.size(); uint64_t oldest=UINT64_MAX;
        for(size_t i=0;i<busy.size();++i)
            if(!busy[i] && used[i]<oldest && ((e>=ep[i] && e-ep[i]>=3) ||
                     (q>=used[i] && q-used[i]>=256))) { v=i;oldest=used[i]; }
        return v;
    };
    order.reserve(1024);busy.reserve(1024);ep.reserve(1024);used.reserve(1024);
    size_t misses=0;
    for(size_t iter=0;iter<100000;++iter) {
        ++seq;
        if(rng()%11==0)++epoch;
        if(!busy.empty() && rng()%5==0)busy[rng()%busy.size()]=0;
        size_t v=order.victim(busy.data(),ep.data(),used.data(),epoch,seq,3,256);
        check(v==scan(epoch,seq),"recency directory exact victim");
        if(!busy.empty() && rng()%3==0) v=rng()%busy.size();
        else ++misses;
        if(v==busy.size()){
            order.append();busy.push_back(0);ep.push_back(0);used.push_back(0);
        }
        used[v]=seq; ep[v]=epoch; order.touch(v,seq,epoch);
        busy[v]=rng()%5==0;
    }
    check(misses>50000,"mixed hits and misses exercised");
    // Force rollover/nonmonotonic sequence, and verify old numeric ordering.
    used[0]=0;ep[0]=0;order.touch(0,0,0);
    for(int i=0;i<20;++i)
        check(order.victim(busy.data(),ep.data(),used.data(),epoch,seq,3,256)==scan(epoch,seq),
              "rollover fallback exact");
    order.clear();
    busy.clear();ep.clear();used.clear();
    constexpr size_t slots=512;
    order.reserve(slots);
    for(size_t i=0;i<slots;++i){order.append();busy.push_back(0);ep.push_back(i/8);used.push_back(i+1);order.touch(i,i+1,i/8);}
    const auto before=std::chrono::steady_clock::now();
    size_t a_sum=0,b_sum=0;
    // Read different busy patterns: old scan and new order choose same slot.
    for(size_t i=0;i<1000000;++i){busy[i%slots]=1;a_sum+=scan(100,1000);busy[i%slots]=0;}
    const auto middle=std::chrono::steady_clock::now();
    for(size_t i=0;i<1000000;++i){busy[i%slots]=1;b_sum+=order.victim(busy.data(),ep.data(),used.data(),100,1000,3,256);busy[i%slots]=0;}
    const auto after=std::chrono::steady_clock::now();
    check(a_sum==b_sum,"victim benchmark checksum exact");
    std::printf("stage scan -> recency directory, 512 slots, 1M misses %.3f -> %.3f ms (checksum %zu)\n",
                std::chrono::duration<double,std::milli>(middle-before).count(),
                std::chrono::duration<double,std::milli>(after-middle).count(),a_sum);
    // A real allocation failure during advisory-key insertion or job
    // publication cannot permanently hide the expert from the scheduler.
    using Set=std::unordered_set<int64_t,std::hash<int64_t>,std::equal_to<int64_t>,CountingAllocator<int64_t>>;
    Set io_keys;
    std::vector<int> io_jobs;
    reject_alloc=true;
    check(!append_unique_io_job(io_keys,io_jobs,int64_t(7),7) && io_keys.empty() && io_jobs.empty(),"failed key allocation doesn't enqueue");
    reject_alloc=false;
    struct RejectQueue {
        void push_back(int) {throw std::bad_alloc();}
    } reject_jobs;
    check(!append_unique_io_job(io_keys,reject_jobs,int64_t(7),7) && io_keys.empty(),"job allocation rollback");
    check(append_unique_io_job(io_keys,io_jobs,int64_t(7),7) && !append_unique_io_job(io_keys,io_jobs,int64_t(7),8) && io_jobs.size()==1,"dedup retry exact");
    check(bounded_io_budget(INFINITY,16ull<<20)==UINT64_MAX && bounded_io_budget(NAN,16ull<<20)==(16ull<<20) && bounded_io_budget(32.5*1048576,16ull<<20)==34078720,"finite/clamped budget");
    check(scheduling_confidence(NAN)<0 && scheduling_confidence(INFINITY)<0 && scheduling_confidence(0.7f)==0.7f,"nonfinite prediction cannot win");
    std::printf("stage_directory_test: %d checks, capacity growth %zu -> %zu, 10000 node allocations -> 0\n",checks,old_growth,growth);
}

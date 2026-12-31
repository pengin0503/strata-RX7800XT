#include "strata/core/stage_directory.hpp"
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>
#include <memory>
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
    std::printf("stage_directory_test: %d checks, capacity growth %zu -> %zu, 10000 node allocations -> 0\n",checks,old_growth,growth);
}

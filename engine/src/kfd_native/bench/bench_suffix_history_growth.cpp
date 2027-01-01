// Optional host fixture. Compile with -DCHECK_FAILURE for allocator fault injection.
// This measures only per-request suffix-index allocation/reset, not GPU speed.
#include "kfd_df2_wave_bc.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
static size_t bytes{};
static int fail_after=-1;
void* operator new(size_t n) {
 if(fail_after==0){fail_after=-1;throw std::bad_alloc{};}
 if(fail_after>0)--fail_after;
 if(void* p=malloc(n?n:1)){bytes+=n;return p;}throw std::bad_alloc{};
}
void operator delete(void* p) noexcept {free(p);}
void operator delete(void* p,size_t) noexcept {free(p);}
int main(){
 using strata::kfd::OnlineSuffixIndex;
 std::vector<int32_t> short_ids(32), big(4096);
 for(size_t i=0;i<32;++i)short_ids[i]=int(i%7);
 for(size_t i=0;i<4096;++i)big[i]=int(i%7);
 OnlineSuffixIndex idx;bytes=0;
 idx.prepare_prompt(short_ids,1u<<20,0);
 auto base=bytes;
 auto t=std::chrono::steady_clock::now();
 uint64_t checksum=0;
 for(int i=0;i<2000;++i){
   idx.prepare_prompt(short_ids,1u<<20,0); auto m=idx.find({});
   checksum+=m.block[1]+m.recency_dist;
 }
 printf("32-token 1M requested capacity: %zu new bytes, 2000 resets %.3f ms sum=%llu\n",base,
 std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count(),(unsigned long long)checksum);
 {
   std::vector<int32_t> long_ids(262144);
   for(size_t i=0;i<long_ids.size();++i)long_ids[i]=int32_t(i%257);
   OnlineSuffixIndex edited; edited.prepare_prompt(long_ids,long_ids.size()+128,0);
   size_t reused=0;uint64_t chk=0;const auto start=std::chrono::steady_clock::now();
   for(int i=0;i<200;++i) {
     long_ids[long_ids.size()-8]=i%2 ? 2345 : 2346;
     reused+=edited.prepare_prompt(long_ids,long_ids.size()+128,long_ids.size());
     const auto m=edited.find({});chk+=uint64_t(m.block[1])+m.recency_dist+m.match_len;
   }
   printf("256K late edit: reused=%zu, 200 requests %.3f ms, sum=%llu\n",reused,
    std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),
    (unsigned long long)chk);
 }
#ifdef CHECK_FAILURE
 for(int f=0;f<3;++f) {
    OnlineSuffixIndex fresh; fresh.prepare_prompt(short_ids,1024,0); const auto before=fresh.find({});
    bool threw=false; fail_after=f;
    try{fresh.append_tokens(big);}catch(const std::bad_alloc&){threw=true;}
    fail_after=-1; assert(threw);
    auto after=fresh.find({});
    assert(after.found==before.found && after.match_len==before.match_len && after.recency_dist==before.recency_dist);
    fresh.append_tokens(big); OnlineSuffixIndex cmp; cmp.append_tokens(short_ids);cmp.append_tokens(big);
    auto x=fresh.find({}),y=cmp.find({});assert(x.match_len==y.match_len&&x.common_len==y.common_len&&std::equal(x.block,x.block+16,y.block));
 }
#endif
}

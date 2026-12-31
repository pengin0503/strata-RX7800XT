#include "../../glimmer/hip/glimmer_shared_row_split.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace strata::glimmer::df2_hip::shared_row;
int main(){
 uint64_t routes=0,keys=0;
 for(int pos:{-1,0,1,15,16,63,64,127,2047,2048,2049,32767,32768,131071,131072,262143,1048575})
 for(int cap:{127,2048,3001,32768,262144,1048576})
 for(int window:{1,31,64,1024,2048})
 for(int mode:{0,1})
 for(int ns:{16,64}) {
   if(mode&&cap<window)continue;
   const int base=std::max(0,mode?pos:std::min(pos,cap-1));
   const int lo=mode?std::max(0,base-window+1):0;
   const int hi=base;
   for(int split=0;split<ns;split++){
      const auto plan=single_row_span(pos,mode,window,cap,ns,split);
      assert(plan.valid && plan.lo==lo && plan.hi==hi);
      std::vector<std::pair<int,int>> expect,actual;
      for(int s=split;s<=hi/64;s+=ns)for(int t=0;t<4;t++){
         const int b=std::max(lo,64*s+16*t),e=std::min(hi+1,64*s+16*(t+1));
         if(b<e)expect.emplace_back(b,e);
      }
      for(int s=plan.first;s<=plan.last;s+=ns)for(int t=0;t<4;t++){
        const auto r=single_row_tile(plan,64*s+16*t);
        if(r.begin<r.end){actual.emplace_back(r.begin,r.end);keys+=r.end-r.begin;}
      }
      assert(expect==actual && plan.active()==!expect.empty());
      ++routes;
   }
 }
 assert(!single_row_span(0,1,16,8,16,0).valid);
 assert(!single_row_span(INT32_MAX,1,16,16,16,0).valid);
 assert(!single_row_span(0,0,16,0,16,0).valid);
 assert(!single_row_span(0,0,16,16,0,0).valid);
 assert(!single_row_span(0,0,16,16,16,16).valid);
 std::printf("shared-row M1: %llu split schedules, %llu visible key visits exact\n",
  (unsigned long long)routes,(unsigned long long)keys);
}

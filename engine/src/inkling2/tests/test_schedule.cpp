#include "../ink_schedule.hpp"
#include <cstdio>
#include <random>
#include <numeric>
#define CHECK(x) do { if(!(x)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;} } while(0)
int main() {
    using ink2::schedule::prefill;
    size_t cursor=0;
    std::array<int,4> caps{100,100,100,100};
    for(int i=0;i<8;++i) {
        auto take=prefill(caps,1,false,false,cursor);
        CHECK(take[i%4]==1 && std::accumulate(take.begin(),take.end(),0)==1);
    }
    caps={1,100,0,10};
    CHECK((prefill(caps,12,false,false,cursor)==std::array<int,4>{1,4,0,4}));
    CHECK((prefill(caps,12,true,false,cursor)==std::array<int,4>{1,0,0,0}));
    std::mt19937 rng(934);
    for(int i=0;i<50000;++i) {
        std::array<int,64> c{};
        for(int& v:c) v=int(rng()%280);
        int budget=int(rng()%13000);
        auto t=prefill(c,budget,false,true,cursor);
        int sum=0;
        for(size_t j=0;j<c.size();++j) {CHECK(t[j]>=0 && t[j]<=c[j]);sum+=t[j];}
        CHECK(sum==std::min(budget,std::accumulate(c.begin(),c.end(),0)));
    }
}

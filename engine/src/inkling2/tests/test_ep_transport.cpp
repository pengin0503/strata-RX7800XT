#include "../ink_ep_transport.hpp"
#include <cstdio>
#include <utility>
#include <vector>

#define CHECK(x) do { if(!(x)) { std::fprintf(stderr,"line %d failed: %s\n",__LINE__,#x); return 1; } } while(false)
int main() {
    using namespace ink2::ep_transport;
    int d[2] = {};
    CHECK(select_devices(2,3,0,{2,0},d) && d[0]==2 && d[1]==0);
    CHECK(select_devices(1,3,1,{},d) && d[0]==1 && d[1]==1);
    CHECK(select_devices(2,3,2,{},d) && d[0]==2 && d[1]==0);
    CHECK(!select_devices(2,1,0,{},d));
    CHECK(!select_devices(3,3,0,{},d));
    CHECK(!select_devices(1,2,3,{},d));
    CHECK(!select_devices(2,3,0,{1,1},d));
    CHECK(!select_devices(2,3,0,{0},d));
    struct J {int eid,m;};
    std::vector<std::vector<std::pair<int,float>>> routing{{{0,.25f}},{{0,.75f}},{{1,.5f}}};
    std::vector<J> jobs{{0,1},{1,1}};
    CHECK(single_input(jobs,routing,2));
    CHECK(!single_input(jobs,routing,1));
    jobs[1].eid=2; CHECK(!single_input(jobs,routing,2));
    jobs[1]={1,2}; CHECK(!single_input(jobs,routing,2));
}

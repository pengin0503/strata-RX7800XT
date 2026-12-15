#include "strata/ngram/ple_keepalive.hpp"
#include <cassert>
#include <cstdio>
using strata::ngram::PleKeepaliveActivity;
int main() {
    PleKeepaliveActivity a;
    constexpr double period=100000, window=60000000;
    assert(a.due(100,0,period,window,false,false)<0);
    assert(!a.issue(100,period,window,true));
    assert(a.due(100,0,period,window,false,true)<0); // entirely cached session
    assert(a.due(100,0,period,window,false,false)==period);
    a.demand(100);
    assert(a.due(100,100,period,window,false,true)==100+period);
    for(int s=1;s<=120;++s) {
        const double now=100+s*1000000.0;
        assert(!a.issue(now,period,window,true));
        assert((a.due(now,now-period,period,window,false,true)>=0)==(s<=60));
        assert(a.due(now,now-period,period,window,false,false)==now);
    }
    // The first real miss rearms via the existing queue notification.
    a.demand(120000100);
    assert(a.due(120000100,120000100,period,window,false,true)==120100100);
    assert(a.due(120000100,120000100,0,window,false,true)<0);
    assert(a.due(120000100,120000100,period,window,true,true)<0);
    a.clear();
    assert(a.due(120000100,120000100,period,window,false,true)<0);
    assert(a.issue(120000100,period,window,false));
    assert(!a.issue(120000101,period,window,false));
    std::puts("PASS: cache-only activity never rearms demand-only keepalive; baseline, expiry, real demand and reset");
}

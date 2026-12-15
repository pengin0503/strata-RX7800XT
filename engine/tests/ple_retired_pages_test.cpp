#include "strata/ngram/ple_retired_pages.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
using strata::ngram::PleRetiredPages;
int main() {
    constexpr size_t P=4096;
    PleRetiredPages c;
    std::array<uint8_t,2*P> a{}, b{};
    for(size_t i=0;i<a.size();++i) { a[i]=uint8_t(i%251); b[i]=uint8_t((i+37)%251); }
    std::array<uint8_t,P> out{};
    constexpr uint64_t off=1ull<<40;
    assert(!c.copy_row(off+12,136,out.data()));
    c.publish(off,a.data(),2*P);
    assert(c.copy_row(off+12,136,out.data()) && !memcmp(out.data(),a.data()+12,136));
    assert(c.copy_row(off+P-30,136,out.data()) && !memcmp(out.data(),a.data()+P-30,136));
    c.forget(off,a.data());
    out.fill(0xab);
    assert(!c.copy_row(off+P-30,136,out.data()) && out[0]==0xab);
    c.publish(off,a.data(),P+10);
    assert(c.copy_row(off+P-136,136,out.data()));
    assert(!c.copy_row(off+P-30,136,out.data()));
    c.publish(off+P,b.data(),P);
    assert(c.copy_row(off+P-30,136,out.data()));
    assert(!memcmp(out.data(),a.data()+P-30,30) && !memcmp(out.data()+30,b.data(),106));
    c.publish(off,b.data(),P);
    c.forget(off,a.data()); // old slot must not erase a replacement
    assert(c.copy_row(off+12,136,out.data()) && !memcmp(out.data(),b.data()+12,136));
    c.clear();
    assert(!c.copy_row(off+12,136,out.data()));
    assert(!c.copy_row(UINT64_MAX-10,136,out.data()));
    assert(!c.copy_row(off,0,out.data()));
    assert(!c.copy_row(off,P+1,out.data()));
    // A short direct extent can contain one complete *interior* page.
    // Its data pointer is shifted relative to the aligned slot start, and
    // forgetting that slot must remove this entry before the slab is reused.
    c.publish(off + 512, a.data(), P + 128);
    assert(!c.copy_row(off + P, 136, out.data()));
    c.publish(off + 512, a.data(), 2 * P - 512);
    assert(!c.copy_row(off + 600, 136, out.data()));
    assert(c.copy_row(off + P + 12, 136, out.data()) && !memcmp(out.data(), a.data() + P - 512 + 12, 136));
    c.forget(off + 512, a.data());
    assert(!c.copy_row(off + P + 12, 136, out.data()));
    // Collisions must never return the wrong offset, even when data pointers match.
    c.publish(off,a.data(),P);
    for(unsigned i=1;i<1024;++i) c.publish(off+uint64_t(i)*P,b.data(),P);
    if(c.copy_row(off,136,out.data())) assert(!memcmp(out.data(),a.data(),136));
    c.clear();
    std::puts("PASS: retired slab reuse, straddles, short reads, replacement, collision and invalidation");
}

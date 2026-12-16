#include "strata/ngram/ple_stream_gather.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include <atomic>
#include <thread>
struct Reader {
    struct Ticket { unsigned id; };
    struct Job { const uint32_t* keys; size_t n; uint8_t* raw; };
    size_t rb; unsigned issued=0, collected=0, fail=0;
    std::map<unsigned,Job> pending;
    size_t peak=0;
    Ticket issue(const uint32_t* keys,size_t n,uint8_t* raw) {
        for(auto const& p:pending) assert(p.second.raw!=raw);
        pending.emplace(++issued,Job{keys,n,raw}); peak=std::max(peak,pending.size()); return {issued};
    }
    bool collect(Ticket t,std::string& err) {
        auto j=pending.at(t.id); pending.erase(t.id); ++collected;
        if(t.id==fail){err="read failure";return false;}
        for(size_t i=0;i<j.n;++i) for(size_t k=0;k<rb;++k) j.raw[i*rb+k]=uint8_t(j.keys[i]+k);
        return true;
    }
};
struct DecodePool {
    unsigned available, used=0;
    unsigned size() const { return available; }
    template<class Fn> void run(unsigned threads, Fn&& fn) {
        used=threads;
        std::vector<std::thread> workers;
        for(unsigned i=1;i<threads;++i) workers.emplace_back([&,i]{fn(i);});
        fn(0);
        for(auto& w:workers) w.join();
    }
};
static void parallel_decode() {
    for(unsigned workers:{1u,2u,3u,8u}) for(size_t n:{0u,255u,511u,512u,2048u,2049u,8191u}) {
        DecodePool pool{workers};
        std::vector<std::atomic<unsigned>> seen(n);
        for(auto& v:seen) v.store(0);
        std::vector<uint32_t> out(n);
        strata::ngram::parallel_ple_decode(pool,n,[&](size_t lo,size_t hi){
            assert(lo<=hi&&hi<=n);
            for(size_t i=lo;i<hi;++i){ assert(seen[i].fetch_add(1)==0); out[i]=uint32_t(i*17); }
        });
        const size_t want=std::min<size_t>(workers,n/256);
        assert(pool.used==(want>1?want:0));
        for(size_t i=0;i<n;++i){assert(seen[i].load()==1);assert(out[i]==uint32_t(i*17));}
    }
}
static void mmap_hint_windows() {
    for (size_t page : {4096u, 16384u, 65536u}) for (size_t rb : {72u, 90u, 136u, 170u, 320u}) {
        for (size_t length : {1u, 16u, 255u, 4096u, 4097u, 8192u}) {
            std::vector<uint32_t> rows(length);
            constexpr uint32_t limit = 22000;
            const uintptr_t base = page*16 + page-35; // row zero straddles two pages
            std::vector<bool> want(2000), have(2000);
            size_t valid = 0, calls = 0;
            for (size_t i=0; i<length; ++i) {
                const uint32_t id = i%19 == 1 ? limit : (i%23 == 0 ? 0 : uint32_t((i*2731u)%limit));
                rows[i] = id;
                if (id >= limit) continue;
                ++valid;
                const auto start = base + id*rb;
                for (size_t j=start/page; j<=(start+rb-1)/page; ++j) want.at(j)=true;
            }
            const auto before = rows;
            const auto ok = strata::ngram::ple_page_hints(base, rb, limit, rows.data(), rows.size(), page,
                [&](uintptr_t p, size_t n) {
                    assert(p%page == 0 && n && p+n <= base+limit*rb);
                    for (size_t j=p/page; j<=(p+n-1)/page; ++j) have.at(j)=true;
                    ++calls;
                    return true;
                });
            assert(ok && want == have && rows == before && calls <= valid);
        }
    }
    std::vector<uint32_t> repeats(4096, 0);
    size_t runs=0;
    assert(strata::ngram::ple_page_hints(4096, 136, 5, repeats.data(), repeats.size(), 4096,
           [&](uintptr_t, size_t){++runs; return true;}) && runs==1);
    repeats[0]=1;
    assert(!strata::ngram::ple_page_hints(4096, 136, 5, repeats.data(), 16, 4096,
            [](uintptr_t, size_t){return false;}));
    strata::ngram::PleHintReceipt<64> ticket;
    ticket.record(repeats.data(),16);
    ticket.record(repeats.data()+16,32);
    assert(ticket.consume(repeats.data(),48));
    assert(!ticket.consume(repeats.data(),48));
    ticket.record(repeats.data(),48);
    ++repeats[25];
    assert(!ticket.consume(repeats.data(),48));
    ticket.record(repeats.data(),48);
    ticket.record(repeats.data(),32);
    assert(!ticket.consume(repeats.data(),48));
    ticket.record(repeats.data(),65);
    assert(!ticket.consume(repeats.data(),65));
}

int main(){
    mmap_hint_windows();
    parallel_decode();
    constexpr size_t chunk=16;
    for(size_t rb:{90u,136u,170u,320u}) for(size_t n:{1u,16u,17u,32u,33u,83u}) {
        std::vector<uint32_t> keys(n); for(size_t i=0;i<n;++i) keys[i]=i*13;
        for(unsigned fail=0;fail<=(n+chunk-1)/chunk;++fail){
            Reader r{rb,0,0,fail,{},0}; std::string err; size_t decoded=0;
            std::vector<uint8_t> out(n*rb,0);
            bool ok=strata::ngram::stream_ple_gather(r,keys.data(),n,rb,chunk,[&](size_t at,size_t count,const uint8_t* raw){
                assert(at==decoded); assert(count<=chunk); assert(r.pending.size()==(at+count<n?1u:0u));
                std::copy_n(raw,count*rb,out.data()+at*rb); decoded+=count;
            },err);
            assert(ok==(fail==0)); assert(r.pending.empty()); assert(r.issued==r.collected);
            assert(decoded==(fail?std::min(n,size_t(fail-1)*chunk):n));
            for(size_t i=0;i<decoded;++i) for(size_t k=0;k<rb;++k) assert(out[i*rb+k]==uint8_t(keys[i]+k));
        }
    }
    std::vector<uint32_t> keys(33); Reader r{136,0,0,0,{},0}; std::string err;
    try {strata::ngram::stream_ple_gather(r,keys.data(),keys.size(),136,chunk,[](size_t,size_t,const uint8_t*){throw 1;},err); assert(false);} catch(int){assert(r.pending.empty()&&r.issued==r.collected);}
    std::puts("PASS: streamed PLE chunk order, byte parity, outstanding read, failure and exception drain");
}

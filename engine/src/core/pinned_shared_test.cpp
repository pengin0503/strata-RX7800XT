// Linux selftest for the optional MAP_SHARED backing of PinnedArena.
#include "strata/core/pinned.hpp"
#include "arena_range_plan.hpp"
#include <sys/mman.h>
#include <cerrno>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <chrono>
#include <atomic>
#include <thread>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>

#include <unistd.h>

int main() {
    char path[] = "/tmp/strata-shared-arena-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) {
        std::perror("mkstemp");
        return 2;
    }
    close(fd);

    int fail = 0;
    const uint64_t bytes = 64u << 10;
    const uint64_t pack_hash = 0x0123456789abcdefull;
    const std::vector<uint64_t> no_bounds;
    {
        strata::core::PinnedArena first(bytes, no_bounds, 0, path, pack_hash);
        if (!first.valid()) {
            std::fprintf(stderr, "first shared arena failed: %s\n", first.note.c_str());
            fail = 1;
        } else {
            first.data()[123] = 0x5a;

            strata::core::PinnedArena second(bytes, no_bounds, 0, path, pack_hash);
            if (!second.valid()) {
                std::fprintf(stderr, "second shared arena failed: %s\n", second.note.c_str());
                fail = 1;
            } else if (second.data()[123] != 0x5a) {
                std::fprintf(stderr, "shared mapping did not expose the same bytes\n");
                fail = 1;
            }

            strata::core::PinnedArena wrong_pack(bytes, no_bounds, 0, path, pack_hash + 1);
            if (wrong_pack.valid() || wrong_pack.note.find("pack hash") == std::string::npos) {
                std::fprintf(stderr, "pack mismatch was not refused: %s\n", wrong_pack.note.c_str());
                fail = 1;
            }

            strata::core::PinnedArena wrong_size(bytes * 2, no_bounds, 0, path, pack_hash);
            if (wrong_size.valid() || wrong_size.note.find("expected") == std::string::npos) {
                std::fprintf(stderr, "size mismatch was not refused: %s\n", wrong_size.note.c_str());
                fail = 1;
            }
        }
    }

    // These new concurrency fixtures exercise only the mapping contract;
    // retain the original single/duplicate arena test's registration policy.
    setenv("STRATA_ARENA_PIN_GIB","none",1);
    setenv("STRATA_ARENA_LOCK","0",1);
    {
        // Linux accepts non-page-sized model payloads; ownership and munmap
        // still use the complete aligned mapping, not the logical payload.
        setenv("STRATA_NO_LARGEPAGES","1",1);
        const size_t page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
        void* addr=nullptr;
        {
            strata::core::PinnedArena odd(page+1);
            if (!odd.valid() || odd.mapping_bytes!=2*page || odd.shared_state!=nullptr) return 1;
            addr=odd.data(); odd.data()[page]=17;
        }
        unsigned char residency[2]{};
        if (mincore(addr,2*page,residency)==0 || errno!=ENOMEM) return 1;
        uint64_t out=0;
        if (!strata::core::arena_detail::rounded_extent(2097153,2097152,out) || out!=4194304 ||
            strata::core::arena_detail::rounded_extent(UINT64_MAX,4096,out)) return 1;
    }
    {
        bool capped=false;
        using namespace strata::core::arena_detail;
        const std::vector<std::pair<uint64_t,uint64_t>> req={{4,4},{12,4},{0,20},{20,4}};
        if (select_pin_ranges(req,24,20,4,capped)!=std::map<uint64_t,uint64_t>{{0,20}} || !capped) return 1;
        // Compare strided containment with every expert as a slow oracle.
        for(uint64_t b=1;b<=10;++b) for(uint64_t stride=b;stride<=13;++stride)
            for(uint64_t lo=0;lo<60;++lo) for(uint64_t hi=lo;hi<=70;++hi) {
                bool any=false;
                for(unsigned e=0;e<5;++e) any|=4+e*stride>=lo && 4+e*stride+b<=hi;
                if (any!=contains_expert(lo,hi,4,stride,5,b)) return 1;
            }
    }
    {
        char pack[]="/tmp/strata-ranged-reader-XXXXXX";
        const int f=mkstemp(pack); if(f<0) return 2;
        uint8_t raw[63], dest[128];
        for(size_t i=0;i<sizeof raw;++i) raw[i]=static_cast<uint8_t>(1+i);
        if(write(f,raw,sizeof raw)!=sizeof raw) return 2;
        close(f);
        const strata::core::PadMap map{{56,0},{7,8},{7,13},128};
        std::fill(std::begin(dest),std::end(dest),0x99);
        auto st=strata::core::load_experts_ranges(pack,dest,{0,28},{28,35},2,8u<<20,nullptr,&map);
        if(!st.ok || !st.pad_staging_observed || st.pad_staging_peak_bytes!=35 || st.bytes!=63 || st.layer_checksums.size()!=2 ||
            st.layer_checksums[0]!=strata::core::fnv1a64(raw,28) ||
            st.layer_checksums[1]!=strata::core::fnv1a64(raw+28,35)) return 1;
        for(unsigned i=0;i<28;++i) if(dest[56+i]!=raw[i]) return 1;
        for(unsigned i=0;i<35;++i) if(dest[(i/8)*13+i%8]!=raw[28+i]) return 1;
        for(unsigned i: {8u,9u,10u,11u,12u,55u,84u}) if(dest[i]!=0x99) return 1;
        auto direct=map;direct.stride=direct.blob;
        st=strata::core::load_experts_ranges(pack,dest,{0,28},{28,35},2,8u<<20,nullptr,&direct);
        if (!st.ok || !st.pad_staging_observed || st.pad_staging_peak_bytes!=0 ||
            st.layer_checksums[0]!=strata::core::fnv1a64(raw,28) || st.layer_checksums[1]!=strata::core::fnv1a64(raw+28,35)) return 1;
        auto truncated=map;truncated.total=83;
        std::fill(std::begin(dest),std::end(dest),0x99);
        st=strata::core::load_experts_ranges(pack,dest,{0,28},{28,35},2,17,nullptr,&truncated);
        if(st.ok || !std::all_of(std::begin(dest),std::end(dest),[](uint8_t b){return b==0x99;})) return 1;
        unlink(pack);
    }
    // Simulate a creator that died after sizing the file, before publishing
    // its header. With an exclusive FD lock this is immediate, not a ten
    // second speculative wait, and the old pack-mismatch check still holds.
    {
        char abandoned[]="/tmp/strata-abandoned-arena-XXXXXX";
        const int f=mkstemp(abandoned);
        if(f<0 || ftruncate(f,(off_t)bytes+4096)!=0) return 2;
        close(f);
        const auto begin=std::chrono::steady_clock::now();
        strata::core::PinnedArena recovered(bytes,no_bounds,0,abandoned,pack_hash);
        if(!recovered.valid() || std::chrono::steady_clock::now()-begin>std::chrono::seconds(3)) {
            std::fprintf(stderr,"empty-header recovery failed or polled too long: %s\n",recovered.note.c_str());
            fail=1;
        }
        unlink(abandoned);
    }
    {
        char locked[]="/tmp/strata-locked-arena-XXXXXX";
        int f=mkstemp(locked);
        if(f<0 || flock(f,LOCK_EX)!=0) return 2;
        std::atomic<bool> started{false},finished{false},valid{false};
        std::thread waiter([&] {
            started=true;
            strata::core::PinnedArena arena(bytes,no_bounds,0,locked,pack_hash);
            valid=arena.valid();
            finished=true;
        });
        while(!started.load()) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if(finished.load()) { std::fprintf(stderr,"shared initializer ignored another FD's lock\n"); fail=1; }
        flock(f,LOCK_UN);close(f);
        waiter.join();
        if(!valid.load()) { std::fprintf(stderr,"shared initializer failed after lock released\n"); fail=1; }
        unlink(locked);
    }
    {
        char racing[]="/tmp/strata-racing-arena-XXXXXX";
        int f=mkstemp(racing); if(f<0) return 2; close(f);
        constexpr int attempts=8;
        std::atomic<int> ready{0},winners{0},refused{0};
        std::vector<std::thread> contenders;
        for(int i=0;i<attempts;++i) contenders.emplace_back([&,i]{
            ++ready;
            while(ready.load()!=attempts) std::this_thread::yield();
            strata::core::PinnedArena arena(bytes,no_bounds,0,racing,pack_hash+1+i);
            if(arena.valid()) ++winners;
            else if(arena.note.find("pack hash")!=std::string::npos) ++refused;
        });
        for(auto& t:contenders)t.join();
        if(winners!=1 || refused!=attempts-1) { std::fprintf(stderr,"same-size different packs raced\n"); fail=1; }
        unlink(racing);
    }
    if (unlink(path) != 0) {
        std::perror("unlink");
        fail = 1;
    }
    std::printf("pinned_shared_test: %s\n", fail ? "FAILED" : "OK");
    return fail;
}

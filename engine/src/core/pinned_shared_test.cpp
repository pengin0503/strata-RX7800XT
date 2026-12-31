// Linux selftest for the optional MAP_SHARED backing of PinnedArena.
#include "strata/core/pinned.hpp"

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

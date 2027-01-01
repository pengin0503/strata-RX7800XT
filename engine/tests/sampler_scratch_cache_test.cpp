// Run the production scratch allocator against counted host mutex/device stubs.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
namespace {
struct int2 { int x, y; };
constexpr int kSplitMaxRows = 64, kSplitMaxBlocks = 64, kSelMax = 64;
constexpr int cudaSuccess = 0;
thread_local int current = 0;
std::vector<std::unique_ptr<int2[]>> memory;
std::atomic<int> locks{0}, allocations{0}, queries{0};
size_t max_entries = SIZE_MAX;
struct CountingMutex {
    std::mutex mu;
    void lock() { ++locks; mu.lock(); }
    void unlock() { mu.unlock(); }
};

int cudaGetDevice(int* d) { ++queries; *d = current; return current < 0; }
int cudaGetLastError() { return 0; }
int cudaMalloc(int2** dst, size_t bytes) {
    ++allocations;
    if (bytes / sizeof(int2) > max_entries) return 1;
    memory.emplace_back(new int2[bytes / sizeof(int2)]);
    *dst = memory.back().get();
    return 0;
}

#include "../src/kernels/cuda/sampler_scratch_cache.inl"

int2* lookup(void* s, size_t n) { return split_scratch<CountingMutex>(s, n); }
}

int main() {
    int streams[8]{};
    int2* original[4]{};
    for (int i = 0; i < 4096; ++i) {
        current = (i >> 1) & 1;
        int2* p = lookup((i & 1) ? streams : nullptr, 64);
        CHECK(p);
        if (i < 4) original[i] = p;
        CHECK(p == original[i % 4]);
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < i; ++j) CHECK(original[i] != original[j]);
    std::printf("4096 alternating sampler lookups: %d locks, %d allocations, %d device checks\n",
                locks.load(), allocations.load(), queries.load());
    CHECK(locks == 4 && allocations == 4 && queries == 4096);
    const int hot_locks = locks.load(), hot_allocations = allocations.load();
    current = 0;
    CHECK(split_scratch<CountingMutex>(nullptr, 64, false) == original[0]);
    CHECK(!split_scratch<CountingMutex>(nullptr, 65, false)); // growth would allocate
    CHECK(!split_scratch<CountingMutex>(streams + 7, 64, false)); // cold
    current = 7;
    CHECK(!split_scratch<CountingMutex>(nullptr, 64, false)); // other device
    CHECK(locks == hot_locks && allocations == hot_allocations);

    current = -1;
    CHECK(!lookup(nullptr, 64));
    current = 0;

    // Keep the old buffer alive for in-flight work, then force exact-size
    // retry and sticky allocation failure without hiding smaller requests.
    original[0][63] = {7, 9};
    max_entries = 96;
    int2* larger = lookup(nullptr, 96);
    CHECK(larger && larger != original[0] && allocations == 6);
    CHECK(original[0][63].x == 7 && original[0][63].y == 9);
    CHECK(!lookup(nullptr, 120) && allocations == 8);
    CHECK(!lookup(nullptr, 122) && allocations == 8);
    CHECK(lookup(nullptr, 96) == larger);
    max_entries = SIZE_MAX;
    for (int i = 0; i < 8; ++i) CHECK(lookup(streams + i, 64));
    CHECK(lookup(nullptr, 96) == larger && lookup(streams, 64) == original[1]);

    // A new thread warms from the same backing pool, not new device memory.
    const int before = allocations.load();
    std::thread a([&] {
        for (int i = 0; i < 1000; ++i) CHECK(lookup(nullptr, 96) == larger);
    });
    std::thread b([&] {
        current = 1;
        for (int i = 0; i < 1000; ++i) CHECK(lookup(streams, 64) == original[3]);
    });
    a.join();
    b.join();
    CHECK(allocations == before);
    // Another worker grows the key while this thread keeps a smaller view.
    int2* grown = nullptr;
    current = 1;
    CHECK(lookup(nullptr, 64) == original[2]);
    std::thread c([&] { current = 1; grown = lookup(nullptr, 256); });
    c.join();
    CHECK(grown && grown != original[2]);
    original[2][63] = {3, 9};
    CHECK(lookup(nullptr, 64)[63].x == 3);
    CHECK(lookup(nullptr, 256) == grown && allocations == before + 1);
    const int cold_before = allocations.load();
    max_entries=1;
    CHECK(!lookup(streams+7,4096));
    CHECK(allocations==cold_before+1); // exact-size failure must not issue an identical allocation
    std::puts("sampler scratch: device/stream keys, growth, OOM, eviction and worker reuse passed");
}

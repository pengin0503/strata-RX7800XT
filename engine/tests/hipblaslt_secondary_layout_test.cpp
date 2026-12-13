// SPDX-License-Identifier: MIT
// Hardware-free accounting for the M-dependent B/C pair within one LRU bucket.
#include "strata/core/hipblaslt_algo_cache.hpp"

#include <cstdlib>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL at line %d: %s\n", __LINE__, #expr); \
    std::abort(); \
} } while (false)

int main() {
    using namespace strata::core;
    using Pair = HipblasLtSecondaryLayouts<int*>;
    HipblasLtAlgoCache<Pair> cache;
    auto key = make_hipblaslt_shape_key(64, 128, 256);
    CHECK(key == make_hipblaslt_shape_key(63, 128, 256));
    cache.put(key, {});
    int created = 0, destroyed = 0, calls = 0;
    auto destroy = [&](int* h) { ++destroyed; delete h; };
    auto run = [&](int m, bool capture = false, bool fail_c = false, bool fail_launch = false) {
        bool ok = false;
        const bool found = cache.with_hit(key, [&](Pair& pair) {
            ok = pair.run(m, capture, [&](int*& b, int*& c) {
                b = new int(m);
                ++created;
                if (fail_c) return false;
                c = new int(-m);
                ++created;
                return true;
            }, [&](int* b, int* c) {
                CHECK(*b == m && *c == -m);
                ++calls;
                return !fail_launch;
            }, destroy);
        });
        CHECK(found);
        return ok;
    };
    CHECK(!run(63, false, true));
    CHECK(created == 1 && destroyed == 1 && calls == 0);
    CHECK(!run(63, false, false, true));
    CHECK(created == 3 && destroyed == 3);
    CHECK(run(62, true)); // capture must not populate the slot
    CHECK(created == 5 && destroyed == 5);
    for (int i = 0; i < 1000; ++i) CHECK(run(63));
    CHECK(created == 7 && destroyed == 5);
    CHECK(run(63, true));
    CHECK(!run(63, false, false, true));
    CHECK(created == 7 && destroyed == 5);
    CHECK(run(61)); // another M must not replace in-flight layouts
    CHECK(run(63));
    CHECK(created == 9 && destroyed == 7);
    auto evict = [&](const auto&, Pair& pair) { pair.clear(destroy); };
    cache.set_capacity(kHipblasLtAlgoCacheMinCap, evict);
    for (int n = 1; n <= static_cast<int>(kHipblasLtAlgoCacheMinCap); ++n)
        cache.put(make_hipblaslt_shape_key(64, n, 256), {}, evict);
    CHECK(cache.stats().evictions == 1 && destroyed == created);
    cache.put(key, {}, evict);
    CHECK(run(63));
    cache.clear(evict);
    CHECK(created == destroyed);
    // Dynamic shrink: each evicted plan releases just its own secondary pair.
    const int before = destroyed;
    cache.set_capacity(32, evict);
    for (int n = 1; n <= 32; ++n) {
        key = make_hipblaslt_shape_key(64, n, 256);
        cache.put(key, {}, evict);
        CHECK(run(63));
    }
    cache.set_capacity(16, evict);
    CHECK(cache.size() == 16 && destroyed == before + 32);
    cache.set_capacity(16, evict);
    CHECK(run(63)); // the MRU pair survives, with no new allocations
    CHECK(created == before + 64 && destroyed == before + 32);
    cache.clear(evict);
    CHECK(created == destroyed);
    std::puts("PASS: 1000 repeated secondary M calls, 2 layout creates, 0 hot-path destroys; all handles released");
}

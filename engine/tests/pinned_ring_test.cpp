// Exercise the production PinnedRing against deferred transfers on independent mock streams.
#include "strata/core/pinned_ring.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #c); std::abort(); } } while (0)
using strata::core::PinnedRing;
using namespace ring_mock;

namespace {
void option(bool on) {
#ifdef _WIN32
    _putenv_s("STRATA_PINNED_RING_READY_SLOT", on ? "1" : "0");
    _putenv_s("STRATA_TEST_PAGEABLE", "0");
#else
    setenv("STRATA_PINNED_RING_READY_SLOT", on ? "1" : "0", 1);
    setenv("STRATA_TEST_PAGEABLE", "0", 1);
#endif
}
void failed_event_wait() {
    option(false);
    Stream stream;
    PinnedRing ring;
    unsigned char src = 7, dst = 0;
    CHECK(ring.h2d(&dst, &src, 1, &stream) == 0);
    for (int i = 0; i < 3; ++i) {
        unsigned char* p = static_cast<unsigned char*>(ring.acquire(1));
        CHECK(p);
        *p = 8;
        CHECK(ring.submit(&dst, p, 1, &stream) == 0);
    }
    fail_event_wait = true;
    // All slots still own in-flight DMA. Repeated failed waits cannot clear that fact.
    for (int i = 0; i < 8; ++i) CHECK(ring.acquire(1) == nullptr);
    CHECK(!ring.reserve(128 * 1024));
    ring.release();
    CHECK(live.size() == 4);
    fail_event_wait = false;
    ring.release();
    CHECK(live.empty() && stream.queue.empty());
}
void failed_stream_wait(bool download) {
    option(false);
    Stream stream;
    PinnedRing ring;
    unsigned char src = 19, dst = 0;
    fail_record = true;
    fail_stream_wait = true;
    CHECK((download ? ring.d2h_sync(&dst, &src, 1, &stream)
                    : ring.h2d(&dst, &src, 1, &stream)) != 0);
    CHECK(live.size() == 1 && stream.queue.size() == 1);
    ring.release();
    CHECK(live.size() == 1 && stream.queue.size() == 1);
    fail_record = fail_stream_wait = false;
    ring.release();
    CHECK(live.empty() && stream.queue.empty());
    if (!download) CHECK(dst == src);
}
void stream_lifetime() {
    option(false);
    PinnedRing ring;
    unsigned char src = 29, dst = 0;
    {
        Stream stream;
        fail_record = fail_stream_wait = true;
        CHECK(ring.h2d(&dst, &src, 1, &stream) != 0);
        // The owner eventually drains and destroys the original stream.
        finish(stream, stream.submitted);
    }
    fail_record = fail_stream_wait = false;
    ring.release();
    CHECK(live.empty() && dst == 29);
}
void owner_release() {
    option(false);
    Stream stream;
    PinnedRing ring;
    unsigned char src = 3, dst = 0;
    CHECK(ring.h2d(&dst, &src, 1, &stream) == 0);
    current = 1;
    ring.release();
    CHECK(current == 1 && live.empty() && dst == 3);
    current = 0;
}
int ready_case(bool enabled) {
    option(enabled);
    PinnedRing ring;
    std::array<Stream, 5> streams{};
    std::array<unsigned char, 5> dst{};
    for (int i = 0; i < 4; ++i) {
        unsigned char src = static_cast<unsigned char>(i + 1);
        CHECK(ring.h2d(&dst[i], &src, 1, &streams[i]) == 0);
    }
    // The next round-robin slot is busy, but slot 2 has completed.
    finish(streams[2], streams[2].submitted);
    const int before = waits, alloc_before = allocations;
    unsigned char src = 9;
    CHECK(ring.h2d(&dst[4], &src, 1, &streams[4]) == 0);
    CHECK(allocations == alloc_before);
    CHECK(cudaGetLastError() == cudaSuccess);
    const int blocked_waits = waits - before;
    ring.release();
    CHECK(live.empty());
    CHECK((dst == std::array<unsigned char, 5>{1, 2, 3, 4, 9}));
    return blocked_waits;
}
void capacity_case(bool enabled) {
    option(enabled);
    PinnedRing ring;
    Stream stream;
    unsigned char src = 1, dst = 0;
    CHECK(ring.reserve(1));
    // Grow just one slot; after its transfer finishes, a later large request
    // can reuse it instead of allocating a second large buffer.
    auto* p = static_cast<unsigned char*>(ring.acquire(128 * 1024));
    CHECK(p);
    *p = src;
    CHECK(ring.submit(&dst, p, 1, &stream) == 0);
    finish(stream, stream.submitted);
    const int before = allocations;
    p = static_cast<unsigned char*>(ring.acquire(128 * 1024));
    CHECK(p);
    *p = 2;
    CHECK(ring.submit(&dst, p, 1, &stream) == 0);
    CHECK(allocations - before == (enabled ? 0 : 1));
    ring.release();
    CHECK(dst == 2 && live.empty());
}
}
int main() {
    failed_event_wait();
    failed_stream_wait(false);
    failed_stream_wait(true);
    stream_lifetime();
    owner_release();
    CHECK(ready_case(false) == 1);
    CHECK(ready_case(true) == 0);
    capacity_case(false);
    capacity_case(true);
    std::puts("pinned ring: deferred DMA failure safety, owner release, ready-slot reuse passed");
}

// Read real PleReader tickets over an in-memory, fixed-depth DirectFile.
// Stand-alone Linux probe only. Link with --wrap=_Znwm (see README.md).
#include "strata/ngram/ple_reader.hpp"
#include <cassert>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr uint32_t rb = 136, base = 192, depth = 64;
constexpr uint32_t rows = 160001536;
bool timing = false;
uint8_t pattern(uint64_t p) { return (uint8_t) ((p / 4096 + p) % 251); }
}

static size_t calls, requested;
extern "C" void* __real__Znwm(size_t);
extern "C" void* __wrap__Znwm(size_t n) {
    ++calls;
    requested += n;
    return __real__Znwm(n);
}

namespace strata::platform {
struct DirectFile::Impl { bool active = false; int pending = 0; Completion queue[depth]; };
DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { delete impl_; }
bool DirectFile::open(const std::string&, std::string&) { impl_->active = true; return true; }
void DirectFile::close() { impl_->active = false; }
bool DirectFile::is_open() const { return impl_->active; }
uint64_t DirectFile::size() const { return 64000000000ull; }
uint32_t DirectFile::sector_alignment() const { return 4096; }
uint32_t DirectFile::enable_subpage_reads() { return 0; }
int DirectFile::submit_batch(const ReadReq* r, int n, std::string&) {
    for (int i = 0; i < n; ++i) {
        assert(impl_->pending < (int) depth);
        if (!timing) {
            auto* p = static_cast<uint8_t*>(r[i].buffer);
            for (unsigned j = 0; j < r[i].length; ++j) p[j] = pattern(r[i].offset + j);
        }
        impl_->queue[impl_->pending++] = {r[i].tag, r[i].length, true};
    }
    return n;
}
int DirectFile::wait(Completion* out, int cap, int) {
    int n = 0;
    while (n < cap && impl_->pending) out[n++] = impl_->queue[--impl_->pending];
    return n;
}
void DirectFile::wake() {}
void* DirectFile::alloc_aligned(size_t sz) {
    void* p = std::aligned_alloc(4096, sz);
    if (p) std::memset(p, 0, sz);
    return p;
}
void DirectFile::free_aligned(void* p) { std::free(p); }
double now_us() { return 1.0; }
}

static void check(size_t n, bool shared, bool pair) {
    setenv("STRATA_PLE_PAIR_PAGES", pair ? "1" : "0", 1);
    std::vector<uint32_t> ids(n);
    std::vector<uint8_t> out(n * rb);
    for (unsigned i = 0; i < n; ++i)
        ids[i] = shared ? (i == 0 ? rows : (i * 17) % 113) : (n - i) * 113;
    std::string err;
    strata::ngram::PleReader reader;
    assert(reader.open("memory", base, rows, depth, 0, err, false, rb));
    calls = requested = 0;
    auto ticket = reader.issue(ids.data(), n, out.data());
    const size_t cold_calls = calls, cold_bytes = requested;
    assert(reader.collect(ticket, err));
    auto stats = reader.snapshot();
    assert(stats.requests == n && stats.reads && (shared ? stats.dedup_rows > 0 : stats.reads == n));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < rb; ++j)
            assert(out[i * rb + j] == (ids[i] == rows ? 0 : pattern(base + (uint64_t) ids[i] * rb + j)));
    // CPU time of warm issue() including a clock read, not collect() or I/O.
    timing = true;
    constexpr int reps = 2000;
    double us = 0;
    for (int i = 0; i < reps; ++i) {
        timespec t0{}, t1{};
        assert(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t0) == 0);
        ticket = reader.issue(ids.data(), n, out.data());
        assert(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t1) == 0);
        us += (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) * 1e-3;
        assert(reader.collect(ticket, err));
    }
    timing = false;
    std::printf("n=%zu shared=%d pair=%d reads=%llu alloc=%zu bytes=%zu issue_us=%.3f\n",
                n, shared, pair, (unsigned long long) stats.reads, cold_calls, cold_bytes, us / reps);
}

int main() {
    unsetenv("STRATA_PLE_RAM_NOPIN");
    unsetenv("STRATA_PLE_CP2_PATH");
    unsetenv("STRATA_STRICT_ZERO_SSD");
    for (size_t n : {64, 65, 80, 128, 192, 256, 257}) {
        check(n, false, false);
        check(n, true, false);
        check(n, true, true);
    }
    std::puts("ple_verify_window_probe: PASS");
}

// CPU-only: mock submissions and zero-filled I/O slots; no output or SSD timings.
#include "strata/ngram/ple_reader.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <random>
#include <string>
#include <vector>
#include <chrono>

namespace {
constexpr unsigned kDepth = 256, kRow = 136, kOffset = 192;
size_t news, allocated;
bool track_malloc;
}

namespace strata::platform {
struct DirectFile::Impl {
    bool opened = false;
    std::array<Completion, kDepth> pending;
    int count = 0;
};
DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { delete impl_; }
bool DirectFile::open(const std::string&, std::string&) { impl_->opened = true; return true; }
void DirectFile::close() { impl_->opened = false; }
bool DirectFile::is_open() const { return impl_->opened; }
uint64_t DirectFile::size() const { return 64000000000ull; }
uint32_t DirectFile::sector_alignment() const { return 4096; }
int DirectFile::submit_batch(const ReadReq* req, int count, std::string& err) {
    if (impl_->count + count > (int)kDepth) { err = "mock depth exceeded"; return 0; }
    for (int i = 0; i < count; ++i)
        impl_->pending[impl_->count++] = {req[i].tag, req[i].length, true};
    return count;
}
int DirectFile::wait(Completion* out, int max, int) {
    int n = 0;
    while (n < max && impl_->count) out[n++] = impl_->pending[--impl_->count];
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
}  // namespace strata::platform


extern "C" void* __real__Znwm(size_t);
extern "C" void* __wrap__Znwm(size_t n) {
    if (track_malloc) { ++news; allocated += n; }
    return __real__Znwm(n);
}

int main(int argc, char** argv) {
    const bool short_run = argc == 2 && std::strcmp(argv[1], "--short") == 0;
    const bool hints = argc == 2 && std::strcmp(argv[1], "--lookahead") == 0;
    if (argc > 1 && !short_run && !hints) return 1;
    puts("tokens,pattern,arm,chunk,issue_ms,total_ms,reads,bytes,cache_hits,compact_plans,new_calls,new_bytes,hint_hits");
    using Clock = std::chrono::steady_clock;
    constexpr uint32_t nr = 160001536;
    std::mt19937 rng(72);
    for (const size_t tokens : {8192u, 32768u, 1048576u}) {
        if ((short_run && tokens == 1048576) || (hints && tokens != 32768)) continue;
        const size_t chunk_n = std::min<size_t>(32768, tokens);
        std::vector<uint32_t> chunk(chunk_n*16);
        std::vector<uint8_t> out(chunk_n*16*kRow);
        for (int shaping : {0,1,2,3}) {
            // 0 uniform; 1 fixed 2185-token motif with frequent short
            // repeats mixed with unique tails; 2 all hot 1024 rows; 3 near-clustered.
            std::vector<uint32_t> hot(2185u*16u);
            for (auto& r : hot) r = rng() % nr;
            const std::vector<int> layouts = hints ? std::vector<int>{3,7,7,3} : std::vector<int>{0,1,2,3,3,2,1,0};
            for (auto layout : layouts) {
                bool pairs = layout & 1;
                bool compact = layout & 2;
                setenv("STRATA_PLE_COMPACT_PLAN", compact ? "1" : "0", 1);
                setenv("STRATA_PLE_LOOKAHEAD", layout & 4 ? "1" : "0", 1);
                setenv("STRATA_PLE_PAIR_PAGES", pairs ? "1" : "0", 1);
                setenv("STRATA_PLE_INDEXED_JOB_ORDER", "1", 1);
                setenv("STRATA_PLE_LAZY_ROW_CACHE", "1", 1);
                std::string err;
                strata::ngram::PleReader reader;
                if (!reader.open("mock", kOffset, nr, 256, 1u<<20, err, false, kRow)) return 2;
                std::mt19937 in(11);
                const size_t steps = hints ? 8 : tokens == chunk_n ? 2 : tokens/chunk_n;
                auto fill = [&](std::vector<uint32_t>& dest, size_t step) {
                    for (size_t i = 0; i < dest.size(); ++i) {
                        if (shaping == 0) dest[i] = in() % nr;
                        if (shaping == 1) dest[i] = (i % 21 > 3)
                            ? hot[(i + step*dest.size()) % hot.size()] : in() % nr;
                        if (shaping == 2) dest[i] = hot[i % 1024];
                        if (shaping == 3) dest[i] = in() % std::min<size_t>(nr, 4*dest.size());
                    }
                };
                std::vector<uint32_t> next(hints ? chunk.size() : 0);
                if (hints) fill(chunk, 0);
                for (size_t step = 0; step < steps; ++step) {
                    if (!hints) fill(chunk, step);
                    if (hints && step + 1 < steps) fill(next, step + 1);
                    reader.reset_stats();
                    news = allocated = 0;
                    track_malloc = true;
                    const auto t0 = Clock::now();
                    const bool prepare = hints && (layout & 4) && step + 1 < steps;
                    auto t = reader.issue(chunk.data(), chunk.size(), out.data(), prepare ? next.data() : nullptr,
                                          prepare ? next.size() : 0, hints && (layout & 4) && step > 0);
                    const auto t1 = Clock::now();
                    if (!reader.collect(t, err)) { puts(err.c_str()); return 3; }
                    auto t2 = Clock::now();
                    track_malloc = false;
                    auto st = reader.snapshot();
                    printf("%zu,%d,%d,%zu,%.3f,%.3f,%llu,%llu,%llu,%llu,%zu,%zu,%llu\n",tokens,shaping,layout,step,
                        std::chrono::duration<double,std::milli>(t1-t0).count(),std::chrono::duration<double,std::milli>(t2-t0).count(),
                        (unsigned long long) st.reads, (unsigned long long) st.bytes,
                        (unsigned long long) st.cache_hits, (unsigned long long) st.compact_plans, news, allocated,
                        (unsigned long long)st.lookahead_hits);
                    if (hints) chunk.swap(next);
                }
            }
        }
    }
}

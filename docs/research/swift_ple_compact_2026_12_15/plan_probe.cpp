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
unsigned mock_subpage = 0;
using ProbeClock = std::chrono::steady_clock;
ProbeClock::time_point first_submit{};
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
uint32_t DirectFile::enable_subpage_reads() { return mock_subpage; }
int DirectFile::submit_batch(const ReadReq* req, int count, std::string& err) {
    if (impl_->count + count > (int)kDepth) { err = "mock depth exceeded"; return 0; }
    if (first_submit == ProbeClock::time_point{}) first_submit = ProbeClock::now();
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

// Optimistic lower bound for gap-free reads with at most K whole pages
// per I/O. A straddling row may constrain grouping beyond this bound.
static int page_bound() {
    constexpr uint32_t rows = 160001536;
    puts("tokens,pages,aligned_bytes,min_reads_2p,min_reads_4p,min_reads_16p,contiguous_runs");
    for (const unsigned tokens : {8192u, 32768u}) {
        std::mt19937 rng(11);
        std::vector<uint32_t> pages;
        for (size_t i = 0; i < tokens * 16u; ++i) {
            const uint64_t at = kOffset + (rng() % rows) * (uint64_t)kRow;
            pages.push_back((uint32_t)(at / 4096));
            if ((at + kRow - 1) / 4096 != pages.back())
                pages.push_back((uint32_t)((at + kRow - 1) / 4096));
        }
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        size_t p2 = 0, p4 = 0, p16 = 0, runs = 0;
        for (size_t i = 0; i < pages.size();) {
            size_t j = i + 1;
            while (j < pages.size() && pages[j] == pages[j-1] + 1) ++j;
            const size_t n = j - i;
            p2 += (n + 1) / 2;
            p4 += (n + 3) / 4;
            p16 += (n + 15) / 16;
            ++runs;
            i = j;
        }
        printf("%u,%zu,%zu,%zu,%zu,%zu,%zu\n", tokens, pages.size(), pages.size() * 4096, p2, p4, p16, runs);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--page-bound") == 0) return page_bound();
    const bool short_run = argc == 2 && std::strcmp(argv[1], "--short") == 0;
    const bool hints = argc == 2 && std::strcmp(argv[1], "--lookahead") == 0;
    const bool subpage = argc == 2 && std::strcmp(argv[1], "--subpage") == 0;
    const bool lazy = argc == 2 && std::strcmp(argv[1], "--lazy") == 0;
    const bool dense = argc == 2 && std::strcmp(argv[1], "--dense") == 0;
    if (argc > 1 && !short_run && !hints && !subpage && !lazy && !dense) return 1;
    puts("tokens,pattern,arm,chunk,issue_ms,total_ms,reads,bytes,cache_hits,compact_plans,new_calls,new_bytes,hint_hits,subpage_plans,request_bytes_trimmed,streamed_plans,first_submit_ms,dense_elided,dense_gap_bytes,dense_extra_cells_peak");
    using Clock = std::chrono::steady_clock;
    constexpr uint32_t nr = 160001536;
    std::mt19937 rng(72);
    unsetenv("STRATA_PLE_RETIRED_PAGES");
    for (const size_t tokens : {8192u, 32768u, 1048576u}) {
        if (((short_run || subpage || dense) && tokens == 1048576) || (hints && tokens != 32768)) continue;
        const size_t chunk_n = std::min<size_t>(32768, tokens);
        std::vector<uint32_t> chunk(chunk_n*16);
        std::vector<uint8_t> out(chunk_n*16*kRow);
        for (int shaping : {0,1,2,3}) {
            // 0 uniform; 1 fixed 2185-token motif with frequent short
            // repeats mixed with unique tails; 2 all hot 1024 rows; 3 near-clustered.
            std::vector<uint32_t> hot(2185u*16u);
            for (auto& r : hot) r = rng() % nr;
            const std::vector<int> layouts = hints ? std::vector<int>{3,7,7,3}
                : subpage ? std::vector<int>{3,11,11,3}
                : lazy ? std::vector<int>{3,19,19,3}
                : dense ? std::vector<int>{19,51,51,19} : std::vector<int>{0,1,2,3,3,2,1,0};
            for (auto layout : layouts) {
                bool pairs = layout & 1;
                bool compact = layout & 2;
                setenv("STRATA_PLE_COMPACT_PLAN", compact ? "1" : "0", 1);
                setenv("STRATA_PLE_LOOKAHEAD", layout & 4 ? "1" : "0", 1);
                setenv("STRATA_PLE_SUBPAGE_READ", layout & 8 ? "1" : "0", 1);
                setenv("STRATA_PLE_LAZY_COMPACT", layout & 16 ? "1" : "0", 1);
                setenv("STRATA_PLE_DENSE_READ", layout & 32 ? "1" : "0", 1);
                mock_subpage = (layout & 8) ? 512 : 0;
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
                    first_submit = ProbeClock::time_point{};
                    const auto t0 = Clock::now();
                    const bool prepare = hints && (layout & 4) && step + 1 < steps;
                    auto t = reader.issue(chunk.data(), chunk.size(), out.data(), prepare ? next.data() : nullptr,
                                          prepare ? next.size() : 0, hints && (layout & 4) && step > 0);
                    const auto t1 = Clock::now();
                    if (!reader.collect(t, err)) { puts(err.c_str()); return 3; }
                    auto t2 = Clock::now();
                    track_malloc = false;
                    auto st = reader.snapshot();
                    printf("%zu,%d,%d,%zu,%.3f,%.3f,%llu,%llu,%llu,%llu,%zu,%zu,%llu,%llu,%llu,%llu,%.3f,%llu,%llu,%u\n",tokens,shaping,layout,step,
                        std::chrono::duration<double,std::milli>(t1-t0).count(),std::chrono::duration<double,std::milli>(t2-t0).count(),
                        (unsigned long long) st.reads, (unsigned long long) st.bytes,
                        (unsigned long long) st.cache_hits, (unsigned long long) st.compact_plans, news, allocated,
                        (unsigned long long)st.lookahead_hits,(unsigned long long)st.subpage_plans,
                        (unsigned long long)st.subpage_bytes_trimmed,
                        (unsigned long long)st.compact_streamed_plans,
                        first_submit == ProbeClock::time_point{} ? 0.0 :
                            std::chrono::duration<double,std::milli>(first_submit-t0).count(),
                        (unsigned long long)st.dense_reads_elided,(unsigned long long)st.dense_gap_bytes,
                        st.dense_extra_cells_peak);
                    if (hints) chunk.swap(next);
                }
            }
        }
    }
}

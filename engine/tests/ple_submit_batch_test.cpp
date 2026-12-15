// Deterministic mock of the DirectFile boundary: count submissions, not SSD timings.
// Test both the caller and worker loops with the same Swift Q8_0 row geometry.
#include "strata/ngram/ple_reader.hpp"
#include "strata/ngram/ple_prefetch_slots.hpp"
#include "strata/ngram/ple_stream_gather.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr unsigned kDepth = 256, kRow = 136, kOffset = 192;
constexpr unsigned kCount = kDepth * 16 + 13;  // final submit is short, not padded
enum class Mode { Normal, Delayed, ReadFailure, SubmitFailure };
Mode mode;
unsigned calls, accepted, peak, max_batch;
std::vector<uint64_t> submission_order;
bool track_order;
std::atomic<uint64_t> clock_us{1};
uint8_t pattern(uint64_t address) { return static_cast<uint8_t>((address / 4096 + address) % 251); }
}

namespace strata::platform {
struct DirectFile::Impl {
    bool opened = false;
    std::deque<Completion> pending;
};
DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { delete impl_; }
bool DirectFile::open(const std::string&, std::string&) { impl_->opened = true; return true; }
void DirectFile::close() { impl_->opened = false; }
bool DirectFile::is_open() const { return impl_->opened; }
uint64_t DirectFile::size() const { return 64000000000ull; }
uint32_t DirectFile::sector_alignment() const { return 4096; }
int DirectFile::submit_batch(const ReadReq* req, int count, std::string& err) {
    ++calls;
    max_batch = std::max(max_batch, static_cast<unsigned>(count));
    if (mode == Mode::SubmitFailure && accepted == kDepth) {
        err = "mock partial batch";
        count /= 2;
    }
    for (int i = 0; i < count; ++i) {
        const auto& r = req[i];
        if (track_order) submission_order.push_back(r.offset);
        auto* p = static_cast<uint8_t*>(r.buffer);
        for (unsigned j = 0; j < r.length; ++j) p[j] = pattern(r.offset + j);
        const bool ok = mode != Mode::ReadFailure || accepted != 16;
        impl_->pending.push_back({r.tag, r.length, ok});
        ++accepted;
    }
    peak = std::max(peak, static_cast<unsigned>(impl_->pending.size()));
    return count;
}
int DirectFile::wait(Completion* out, int max, int) {
    const int n = std::min(max, static_cast<int>(impl_->pending.size()));
    for (int i = n; i-- > 0;) {   // out of submission order
        out[i] = impl_->pending.front();
        impl_->pending.pop_front();
    }
    // All currently outstanding slots complete before their common delay expires.
    if (!n) clock_us.fetch_add(100);
    return n;
}
void DirectFile::wake() {}
void* DirectFile::alloc_aligned(size_t sz) { return std::aligned_alloc(4096, sz); }
void DirectFile::free_aligned(void* p) { std::free(p); }
double now_us() { return static_cast<double>(clock_us.load()); }
}  // namespace strata::platform

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s (%s)\n", __LINE__, #expr, err.c_str()); return 1; } } while (0)

int main() {
    unsetenv("STRATA_PLE_RETIRED_PAGES");
    unsetenv("STRATA_PLE_RAM_NOPIN");
    unsetenv("STRATA_PLE_CP2_PATH");
    unsetenv("STRATA_PLE_PAIR_PAGES");
    unsetenv("STRATA_PLE_INDEXED_JOB_ORDER");
    unsetenv("STRATA_STRICT_ZERO_SSD");
    std::vector<uint32_t> rows(kCount);
    for (unsigned i = 0; i < kCount; ++i) rows[i] = (kCount - i) * 113;  // disjoint pages, some straddling
    for (bool wide : {false, true}) {
        if (wide) setenv("STRATA_PLE_WIDE_SUBMIT", "1", 1);
        else unsetenv("STRATA_PLE_WIDE_SUBMIT");
        for (bool worker : {false, true}) {
            for (auto m : {Mode::Normal, Mode::Delayed, Mode::ReadFailure, Mode::SubmitFailure}) {
                mode = m;
                calls = accepted = peak = max_batch = 0;
                std::string err;
                strata::ngram::PleReader reader;
                CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, worker, kRow));
                if (m == Mode::Delayed) reader.set_injected_delay_us(100);
                std::vector<uint8_t> out(kCount * kRow);
                auto ticket = reader.issue(rows.data(), rows.size(), out.data());
                bool ok = reader.collect(ticket, err);
                auto stats = reader.snapshot();
                reader.close();
                std::printf("wide=%d worker=%d mode=%d reads=%u submit_batch=%u peak=%u max_batch=%u\n",
                            wide, worker, static_cast<int>(m), accepted, calls, peak, max_batch);
                CHECK(peak <= kDepth && stats.reads == accepted);
                CHECK(max_batch == (wide ? 128u : 32u));
                if (m == Mode::ReadFailure || m == Mode::SubmitFailure) {
                    CHECK(!ok && !err.empty());
                    // Normal reaping returns at most 64 slots; a partial wide
                    // refill therefore accepts 32 of those, versus 16 of 32.
                    CHECK(accepted == (m == Mode::ReadFailure ? kDepth : kDepth + (wide ? 32 : 16)));
                    continue;
                }
                CHECK(ok && accepted == kCount && stats.requests == kCount);
                for (unsigned i = 0; i < kCount; ++i)
                    for (unsigned j = 0; j < kRow; ++j)
                        CHECK(out[i * kRow + j] == pattern(kOffset + rows[i] * kRow + j));
                if (!wide) CHECK(calls == (kCount + 31) / 32);
                else if (m == Mode::Normal) CHECK(calls == 63);
                else CHECK(calls <= 63 && calls >= (kCount + 127) / 128);
                CHECK(stats.late_injected == (m == Mode::Delayed ? kCount : 0));
            }
        }
    }
    unsetenv("STRATA_PLE_WIDE_SUBMIT");
    // Distinct pages, straddlers and duplicates on both sides of the
    // 4096-index cutoff. Two simultaneous tickets force an append after a
    // partially drained queue (depth 1). Repeat after drain to exercise reuse.
    mode = Mode::Normal;
    track_order = true;
    std::mt19937 rng(87);
    for (bool indexed : {false, true}) for (bool pair : {false, true}) {
        setenv("STRATA_PLE_INDEXED_JOB_ORDER", indexed ? "1" : "0", 1);
        setenv("STRATA_PLE_PAIR_PAGES", pair ? "1" : "0", 1);
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, 1, 0, err, false, kRow));
        for (unsigned count : {8193u, 65u, 4096u, 4097u, 8193u}) {
            std::vector<uint32_t> keys;
            std::vector<uint64_t> expected;
            for (unsigned i = 0; i < count; ++i) {
                // Each pair shares a page above the 32-bit offset range.
                const uint32_t row = 64000000 + i * 512 + (i % 2 ? 27 : 0);
                keys.push_back(row);
                keys.push_back(row + 1);
                expected.push_back((kOffset + uint64_t(row) * kRow) / 4096 * 4096);
            }
            std::shuffle(keys.begin(), keys.end(), rng);
            submission_order.clear();
            std::vector<uint8_t> a(keys.size() * kRow), b(a.size());
            auto first = reader.issue(keys.data(), keys.size(), a.data());
            auto next = reader.issue(keys.data(), keys.size(), b.data());
            CHECK(reader.collect(next, err) && reader.collect(first, err));
            CHECK(a == b && submission_order.size() == count * 2);
            CHECK(std::equal(expected.begin(), expected.end(), submission_order.begin()));
            CHECK(std::equal(expected.begin(), expected.end(), submission_order.begin() + count));
            for (size_t i = 0; i < keys.size(); ++i)
                for (unsigned j = 0; j < kRow; ++j)
                    CHECK(a[i * kRow + j] == pattern(kOffset + uint64_t(keys[i]) * kRow + j));
        }
    }
    // Also exercise the top row bit and the final representable row. The
    // EMPTY value belongs to the index, never to the byte-sort keys.
    setenv("STRATA_PLE_INDEXED_JOB_ORDER", "1", 1);
    unsetenv("STRATA_PLE_PAIR_PAGES");
    {
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 1ull << 32, 8, 0, err, true, 8));
        std::vector<uint32_t> keys(8192);
        for (unsigned i = 0; i < keys.size(); ++i) keys[i] = UINT32_MAX - (i << 19);
        std::vector<uint8_t> data(8 * keys.size());
        submission_order.clear();
        CHECK(reader.collect(reader.issue(keys.data(), keys.size(), data.data()), err));
        reader.close();
        CHECK(submission_order.size() == keys.size() &&
              std::is_sorted(submission_order.begin(), submission_order.end()));
        for (size_t i = 0; i < keys.size(); ++i)
            for (unsigned j = 0; j < 8; ++j)
                CHECK(data[8 * i + j] == pattern(kOffset + uint64_t(keys[i]) * 8 + j));
    }
    track_order = false;
    unsetenv("STRATA_PLE_INDEXED_JOB_ORDER");
    unsetenv("STRATA_PLE_PAIR_PAGES");
    // Real PleReader planning against the same mocked DirectFile boundary:
    // multiple token keys in one page are deduplicated before I/O submission.
    for (bool grouped : {false, true}) {
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, false, kRow));
        using Slots = strata::ngram::PlePrefetchSlots<16,16,320,strata::ngram::PleReader::Ticket>;
        Slots slots;
        uint32_t keys[4 * 16];
        for (unsigned i = 0; i < 4 * 16; ++i) keys[i] = (i % 4) + (i / 16) * 4;
        if (grouped) CHECK(slots.append(reader, keys, 4, kRow));
        else for (unsigned t = 0; t < 4; ++t) CHECK(slots.append(reader, keys + t * 16, 1, kRow));
        CHECK(slots.size() == 4);
        for (unsigned t : {3u, 1u, 0u, 2u}) {
            CHECK(slots.collect(reader, t, err));
            for (unsigned h = 0; h < 16; ++h)
                for (unsigned j = 0; j < kRow; ++j)
                    CHECK(slots.raw(t, kRow)[h * kRow + j] == pattern(kOffset + keys[t * 16 + h] * kRow + j));
        }
        CHECK(accepted == (grouped ? 1u : 4u));
        slots.clear();
        reader.close();
    }
    // Partial speculation: two earlier keys, then a changed window
    // including a duplicate new key. New pages can be outstanding before
    // any previous ticket is collected, without a second raw buffer.
    for (bool extend : {false, true}) {
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, false, kRow));
        using Slots = strata::ngram::PlePrefetchSlots<16,16,320,strata::ngram::PleReader::Ticket>;
        Slots slots;
        uint32_t old[32], want[64];
        std::fill_n(old, 16, 0u);
        std::fill_n(old + 16, 16, 100u);
        std::fill_n(want, 16, 100u);
        std::fill_n(want + 16, 16, 200u);
        std::fill_n(want + 32, 16, 300u);
        std::fill_n(want + 48, 16, 200u);
        CHECK(slots.append(reader, old, 2, kRow));
        size_t matched[16];
        bool used[16] = {};
        CHECK(slots.match_window(reader, want, 4, kRow, extend, matched, used) == (extend ? 0u : 3u));
        CHECK(accepted == (extend ? 4u : 2u));
        CHECK(peak == (extend ? 4u : 2u));
        CHECK(slots.size() == (extend ? 4u : 2u));
        for (size_t i = 0; i < slots.size(); ++i) CHECK(slots.collect(reader, i, err));
        std::vector<uint8_t> miss_raw(3 * 16 * kRow);
        if (!extend) {
            auto ticket = reader.issue(want + 16, 48, miss_raw.data());
            CHECK(reader.collect(ticket, err));
        }
        for (size_t t = 0; t < 4; ++t) {
            const uint8_t* raw = matched[t] < slots.size() ? slots.raw(matched[t], kRow)
                : miss_raw.data() + (t - 1) * 16 * kRow;
            for (size_t h = 0; h < 16; ++h)
                for (size_t j = 0; j < kRow; ++j)
                    CHECK(raw[h * kRow + j] == pattern(kOffset + want[t * 16 + h] * kRow + j));
        }
        CHECK(accepted == 4);
        CHECK(reader.snapshot().requests == (extend ? 64u : 80u));
        slots.clear();
        reader.close();
    }
    // Retired slots, deliberately just one so replacement must invalidate
    // both old pages before submission. No separate row cache.
    for (bool reuse : {false, true}) for (bool worker : {false, true}) {
        if (reuse) setenv("STRATA_PLE_RETIRED_PAGES", "1", 1);
        else unsetenv("STRATA_PLE_RETIRED_PAGES");
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, 1, 0, err, worker, kRow));
        for (uint32_t row : {0u, 1u, 28u, 29u, 0u, 100u, 1u}) {
            uint8_t raw[kRow];
            auto ticket = reader.issue(&row, 1, raw);
            CHECK(reader.collect(ticket, err));
            for (unsigned j = 0; j < kRow; ++j)
                CHECK(raw[j] == pattern(kOffset + row * kRow + j));
        }
        auto stats = reader.snapshot();
        CHECK(accepted == (reuse ? 4u : 7u));
        CHECK(stats.bytes == (reuse ? 5u : 8u) * 4096u);
        CHECK(stats.retired_page_hits == (reuse ? 3u : 0u));
        // Large planner must also reuse the completed slot.
        uint32_t same[65];
        std::fill_n(same, 65, 2u);
        uint8_t many[65 * kRow];
        CHECK(reader.collect(reader.issue(same, 65, many), err));
        for (unsigned i = 0; i < 65 * kRow; ++i)
            CHECK(many[i] == pattern(kOffset + 2u * kRow + i % kRow));
        CHECK(accepted == (reuse ? 4u : 8u));
        // Closing and reopening the same object must not keep any old index.
        reader.close();
        CHECK(reader.open("mock", kOffset, 160001536, 1, 0, err, worker, kRow));
        uint8_t raw[kRow];
        uint32_t row = 2;
        const auto before = accepted;
        CHECK(reader.collect(reader.issue(&row, 1, raw), err));
        CHECK(accepted == before + 1);
        reader.close();
    }
    unsetenv("STRATA_PLE_RETIRED_PAGES");
    // Real reader against mocked DirectFile, bounded chunks with a short tail.
    for (bool indexed : {false, true}) for (bool worker : {false, true}) {
        if (indexed) setenv("STRATA_PLE_INDEXED_JOB_ORDER", "1", 1);
        else unsetenv("STRATA_PLE_INDEXED_JOB_ORDER");
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, worker, kRow));
        std::vector<uint8_t> actual(kCount * kRow);
        CHECK(strata::ngram::stream_ple_gather(reader, rows.data(), rows.size(), kRow, 1024,
            [&](size_t at, size_t n, const uint8_t* raw) {
                std::memcpy(actual.data() + at * kRow, raw, n * kRow);
            }, err));
        CHECK(reader.snapshot().requests == kCount);
        for (size_t i = 0; i < kCount; ++i)
            for (size_t j = 0; j < kRow; ++j)
                CHECK(actual[i * kRow + j] == pattern(kOffset + rows[i] * kRow + j));
        reader.close();
    }
    unsetenv("STRATA_PLE_INDEXED_JOB_ORDER");
}

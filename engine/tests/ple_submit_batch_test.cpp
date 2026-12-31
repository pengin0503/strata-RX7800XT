// Deterministic mock of the DirectFile boundary: count submissions, not SSD timings.
// Test both the caller and worker loops with the same Swift Q8_0 row geometry.
#include "strata/ngram/ple_reader.hpp"
#include "strata/ngram/ple_prefetch_slots.hpp"
#include "strata/ngram/ple_stream_gather.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <new>
#include <random>
#include <string>
#include <vector>

// Test-only, complete unaligned replacement family: do not mix the
// malloc-backed injected allocator with ASan's nothrow new/delete.
namespace alloc_fault {
thread_local bool next = false;
}
[[gnu::noinline]] void* operator new(size_t n) {
    if (alloc_fault::next) {
        alloc_fault::next = false;
        throw std::bad_alloc();
    }
    if (void* ptr = std::malloc(n ? n : 1)) return ptr;
    throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* ptr) noexcept { std::free(ptr); }
[[gnu::noinline]] void operator delete(void* ptr, size_t) noexcept { std::free(ptr); }
[[gnu::noinline]] void* operator new(size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new(n); } catch (...) { return nullptr; }
}
[[gnu::noinline]] void operator delete(void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }
[[gnu::noinline]] void* operator new[](size_t n) { return ::operator new(n); }
[[gnu::noinline]] void operator delete[](void* ptr) noexcept { std::free(ptr); }
[[gnu::noinline]] void operator delete[](void* ptr, size_t) noexcept { std::free(ptr); }
[[gnu::noinline]] void* operator new[](size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new(n); } catch (...) { return nullptr; }
}
[[gnu::noinline]] void operator delete[](void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }

namespace {
constexpr unsigned kDepth = 256, kRow = 136, kOffset = 192;
constexpr unsigned kCount = kDepth * 16 + 13;  // final submit is short, not padded
enum class Mode { Normal, Delayed, ReadFailure, SubmitFailure, ShortRead, ShortHint, SharedShort, SharedReadFailure, DensePartial, DenseLastShort };
Mode mode;
unsigned calls, accepted, peak, max_batch;
unsigned mock_subpage = 0;
std::vector<uint64_t> submission_order;
bool track_order;
std::atomic<bool> hold_reads{false};
std::atomic<unsigned> ready_reads{0};
thread_local bool throw_at_wake = false, throw_at_submit = false;
bool verify_slot_leases = false;
unsigned observed_wide = 0, observed_32k = 0;
std::atomic<uint64_t> clock_us{1};
thread_local uint64_t clock_samples = 0;
uint8_t pattern(uint64_t address) { return static_cast<uint8_t>((address / 4096 + address) % 251); }

// Defined independently of the row oracle checked below. Fill the same
// periodic page bytes in blocks so ASan still checks every scatter without
// spending CI time on millions of scalar modulo operations in the fake SSD.
void fill_page_pattern(uint8_t* dst, uint64_t at, unsigned bytes) {
    static constexpr auto sequence = [] {
        std::array<uint8_t, 502> a{};
        for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<uint8_t>(i % 251);
        return a;
    }();
    while (bytes) {
        const unsigned page_bytes = std::min(bytes, (unsigned)(4096 - at % 4096));
        const uint8_t* p = sequence.data() + pattern(at);
        for (unsigned i = 0; i < page_bytes; i += 251u)
            std::memcpy(dst + i, p, std::min(251u, page_bytes - i));
        bytes -= page_bytes;
        dst += page_bytes;
        at += page_bytes;
    }
}
}

namespace strata::platform {
struct DirectFile::Impl {
    bool opened = false;
    std::deque<Completion> pending;
    std::vector<ReadReq> leases;
};
DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { delete impl_; }
bool DirectFile::open(const std::string&, std::string&) { impl_->opened = true; return true; }
void DirectFile::close() { impl_->opened = false; impl_->pending.clear(); impl_->leases.clear(); }
bool DirectFile::is_open() const { return impl_->opened; }
uint64_t DirectFile::size() const { return 64000000000ull; }
uint32_t DirectFile::sector_alignment() const { return 4096; }
uint32_t DirectFile::enable_subpage_reads() { return mock_subpage; }
int DirectFile::submit_batch(const ReadReq* req, int count, std::string& err) {
    if (throw_at_submit) { throw_at_submit = false; throw std::bad_alloc(); }
    ++calls;
    max_batch = std::max(max_batch, static_cast<unsigned>(count));
    if (mode == Mode::SubmitFailure && accepted == kDepth) {
        err = "mock partial batch";
        count /= 2;
    }
    if (mode == Mode::DensePartial && std::any_of(req, req + count,
        [](const ReadReq& r) { return r.length > 8192; })) {
        err = "mock dense partial batch";
        count /= 2;
    }
    for (int i = 0; i < count; ++i) {
        const auto& r = req[i];
        if (verify_slot_leases) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(r.buffer), hi = lo + r.length;
            for (const ReadReq& q : impl_->leases) {
                const uintptr_t a = reinterpret_cast<uintptr_t>(q.buffer), b = a + q.length;
                if (lo < b && a < hi) std::abort();  // DMA ranges may never alias
            }
            impl_->leases.push_back(r);
            if (r.length > 8192) ++observed_wide;
            if (r.length == 32768) ++observed_32k;
        }
        if (track_order) submission_order.push_back(r.offset);
        auto* p = static_cast<uint8_t*>(r.buffer);
        fill_page_pattern(p, r.offset, r.length);
        const bool ok = !(mode == Mode::ReadFailure && accepted == 16) &&
                        !(mode == Mode::SharedReadFailure && accepted == 0);
        const unsigned bytes = accepted == 0 && mode == Mode::ShortRead ? 4096 :
                               accepted == 0 && mode == Mode::ShortHint ? kOffset + kRow :
                               accepted == 0 && mode == Mode::SharedShort ? 512 :
                               mode == Mode::DenseLastShort && r.offset == 0 && r.length == 32768
                                   ? kOffset + ((7u * 4096 + 768 - kOffset) / kRow + 1) * kRow - 1
                                   : r.length;
        impl_->pending.push_back({r.tag, bytes, ok});
        ++accepted;
    }
    peak = std::max(peak, static_cast<unsigned>(impl_->pending.size()));
    if (hold_reads.load()) ready_reads.fetch_add((unsigned)count);
    return count;
}
int DirectFile::wait(Completion* out, int max, int) {
    if (hold_reads.load()) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        return 0;
    }
    const int n = std::min(max, static_cast<int>(impl_->pending.size()));
    for (int i = n; i-- > 0;) {   // out of submission order
        out[i] = impl_->pending.front();
        impl_->pending.pop_front();
        if (verify_slot_leases) {
            auto& leases = impl_->leases;
            const auto it = std::find_if(leases.begin(), leases.end(),
                [&](const ReadReq& r) { return r.tag == out[i].tag; });
            if (it == leases.end()) std::abort();
            *it = leases.back();
            leases.pop_back();
        }
    }
    // All currently outstanding slots complete before their common delay expires.
    if (!n) clock_us.fetch_add(100);
    return n;
}
void DirectFile::wake() { if (throw_at_wake) { throw_at_wake = false; throw std::bad_alloc(); } }
void* DirectFile::alloc_aligned(size_t sz) { return std::aligned_alloc(4096, sz); }
void DirectFile::free_aligned(void* p) { std::free(p); }
double now_us() { ++clock_samples; return static_cast<double>(clock_us.load()); }
}  // namespace strata::platform

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s (%s)\n", __LINE__, #expr, err.c_str()); return 1; } } while (0)

int main() {
    unsetenv("STRATA_PLE_RETIRED_PAGES");
    unsetenv("STRATA_PLE_RAM_NOPIN");
    unsetenv("STRATA_PLE_CP2_PATH");
    unsetenv("STRATA_PLE_PAIR_PAGES");
    // Open each A/B independently. The tracker must observe the real DirectFile
    // read count / planner, not merely two different environment snapshots.
    struct ReadControls { const char* pair; const char* compact; };
    const ReadControls modes[] = {{nullptr, nullptr}, {"0", "0"}, {"0", "1"}, {"1", "0"}, {"1", "1"}};
    for (const auto& setting : modes) {
        if (setting.pair) setenv("STRATA_PLE_PAIR_PAGES", setting.pair, 1);
        else unsetenv("STRATA_PLE_PAIR_PAGES");
        if (setting.compact) setenv("STRATA_PLE_COMPACT_PLAN", setting.compact, 1);
        else unsetenv("STRATA_PLE_COMPACT_PLAN");
        std::string err;
        strata::ngram::PleReader reader;
        mode = Mode::Normal;
        CHECK(reader.open("mock", kOffset, 550000, kDepth, 0, err, false, kRow));
        std::vector<uint32_t> ids{0, 30}; // distinct adjacent pages, no straddling row
        auto check = [&] {
            std::vector<uint8_t> bytes(ids.size() * kRow);
            if (!reader.collect(reader.issue(ids.data(), ids.size(), bytes.data()), err)) return false;
            for (size_t i = 0; i < ids.size(); ++i)
                for (size_t j = 0; j < kRow; ++j)
                    if (bytes[i*kRow+j] != pattern(kOffset + uint64_t(ids[i])*kRow+j)) return false;
            return true;
        };
        CHECK(check());
        CHECK(reader.snapshot().reads == (setting.pair && *setting.pair == '0' ? 2u : 1u));
        ids.resize(4096, 0);
        CHECK(check());
        CHECK(reader.snapshot().compact_plans == (setting.compact && *setting.compact == '0' ? 0u : 1u));
    }
    unsetenv("STRATA_PLE_PAIR_PAGES");
    unsetenv("STRATA_PLE_COMPACT_PLAN");

    unsetenv("STRATA_PLE_INDEXED_JOB_ORDER");
    unsetenv("STRATA_STRICT_ZERO_SSD");
    {
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("synthetic", kOffset, 1024, 1, 8, err, false, kRow));
        reader.set_keepalive(1, 30); // caller mode can never arm SSD keepalive
        const uint32_t id = 7;
        std::array<uint8_t, kRow> out{};
        CHECK(reader.collect(reader.issue(&id, 1, out.data()), err));
        clock_samples = 0;
        const auto warm = reader.issue(&id, 1, out.data());
        CHECK(clock_samples == 0);
        CHECK(reader.collect(warm, err));
        CHECK(reader.stats().reads == 1 && reader.stats().cache_hits == 1);
        for (size_t i = 0; i < out.size(); ++i) CHECK(out[i] == pattern(kOffset + id * kRow + i));
    }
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
    // A partial completion may cover the first (inline) row but not
    // all later scatter uses. Compare only after validating the whole
    // demanded extent; reject it without writing any caller row.
    for (bool worker : {false, true}) {
        std::string err;
        strata::ngram::PleReader reader;
        mode = Mode::ShortHint;  // exactly kOffset + kRow bytes; not the whole page
        calls = accepted = peak = max_batch = 0;
        CHECK(reader.open("mock", kOffset, 160001536, 1, 0, err, worker, kRow));
        const uint32_t row = 0;
        uint8_t valid[kRow];
        CHECK(reader.collect(reader.issue(&row, 1, valid), err));
        CHECK(accepted == 1 && reader.snapshot().bytes == kOffset + kRow);
        for (unsigned j = 0; j < kRow; ++j) CHECK(valid[j] == pattern(kOffset + j));
        reader.close();

        calls = accepted = peak = max_batch = 0;
        CHECK(reader.open("mock", kOffset, 160001536, 1, 0, err, worker, kRow));
        const uint32_t mixed[]{0, 2, 1};
        uint8_t aborted[sizeof(mixed) / sizeof(row) * kRow];
        std::fill_n(aborted, sizeof(aborted), 0xde);
        CHECK(!reader.collect(reader.issue(mixed, 3, aborted), err));
        CHECK(err.find("short read") != std::string::npos);
        CHECK(accepted == 1 && reader.snapshot().bytes == kOffset + kRow);
        CHECK(std::all_of(std::begin(aborted), std::end(aborted), [](uint8_t v) { return v == 0xde; }));
        reader.close();
    }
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
    // Three occupied slots, one new slot. Requests sharing 15 of
    // 16 IDs are still distinct; a rejected extension must not publish
    // any tentative slot mapping or read anything new.
    {
        std::string err;
        strata::ngram::PleReader reader;
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, false, kRow));
        using Slots = strata::ngram::PlePrefetchSlots<16,4,320,strata::ngram::PleReader::Ticket>;
        Slots slots;
        uint32_t old[3*16]{}, want[4*16]{};
        for (unsigned t = 0; t < 3; ++t) old[t*16+15] = 100*(t+1);
        CHECK(slots.append(reader, old, 3, kRow));
        for (unsigned t = 0; t < 4; ++t) want[t*16+15] = 200 + t*100;
        size_t matched[4];
        bool used[4]{};
        const unsigned before = accepted;
        CHECK(slots.match_window(reader, want, 4, kRow, true, matched, used) == 2);
        CHECK(slots.size() == 3 && accepted == before);
        CHECK(matched[0] == 1 && matched[1] == 2 && matched[2] == 3 && matched[3] == 3);
        CHECK(!used[0] && used[1] && used[2]);
        want[3*16+15] = want[2*16+15];
        CHECK(slots.match_window(reader, want, 4, kRow, true, matched, used) == 0);
        CHECK(slots.size() == 4 && matched[2] == 3 && matched[3] == 3 && used[3] && !used[0]);
        CHECK(reader.snapshot().requests == 4u * 16);
        for (size_t i = slots.size(); i-- > 0;) CHECK(slots.collect(reader, i, err));
        for (size_t i = 0; i < 4; ++i) {
            for (size_t j = 0; j < 16 * kRow; ++j)
                CHECK(slots.raw(matched[i], kRow)[j] == pattern(kOffset + uint64_t(want[i*16+j/kRow])*kRow + j%kRow));
        }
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
    // Cold long gather: one row straddles pages 0 and 1; page 1 must
    // not be read again. Preserve request order, including repeated rows,
    // and bound the compact buffer to just one live ticket.
    for (bool worker : {false, true}) {
        setenv("STRATA_PLE_COMPACT_PLAN", "1", 1);
        for (auto m : {Mode::Normal, Mode::ReadFailure, Mode::SubmitFailure, Mode::ShortRead}) {
            mode = m;
            calls = accepted = peak = max_batch = 0;
            std::string err;
            strata::ngram::PleReader reader;
            CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, worker, kRow));
            std::vector<uint32_t> want(8192);
            for (size_t i = 0; i < want.size(); ++i) {
                const uint64_t page = (i % 1024) * 8 + (i % 2);
                // Part of the first group straddles; another starts in its
                // tail page, and other groups are far enough not to merge.
                want[i] = i % 1024 < 4 ? (i % 2 ? 29u : 28u)
                    : (uint32_t)((page * 4096 + 256 - kOffset) / kRow);
            }
            std::mt19937 rng(27);
            std::shuffle(want.begin(), want.end(), rng);
            want.back() = 160001536;  // OOB remains a zero row.
            std::vector<uint8_t> raw(want.size() * kRow, 0xcd);
            auto long_ticket = reader.issue(want.data(), want.size(), raw.data());
            if (mode == Mode::Normal) {
                const uint32_t probe = 160001535;
                std::vector<uint32_t> overlap(4096, probe);
                std::vector<uint8_t> second(overlap.size() * kRow);
                auto other = reader.issue(overlap.data(), overlap.size(), second.data());
                CHECK(reader.collect(other, err));
                CHECK(reader.collect(long_ticket, err));
                for (size_t j = 0; j < second.size(); ++j)
                    CHECK(second[j] == pattern(kOffset + (uint64_t) probe * kRow + j % kRow));
                const auto stats = reader.snapshot();
                CHECK(stats.requests == want.size() + overlap.size());
                CHECK(stats.compact_plans == 1);
                CHECK(stats.reads == 1022);
                for (size_t i = 0; i < want.size(); ++i)
                    for (size_t j = 0; j < kRow; ++j)
                        CHECK(raw[i * kRow + j] == (want[i] == 160001536 ? 0
                            : pattern(kOffset + (uint64_t) want[i] * kRow + j)));
            } else {
                CHECK(!reader.collect(long_ticket, err));
                CHECK(!err.empty());
                if (mode == Mode::ShortRead) CHECK(err.find("short read") != std::string::npos);
            }
            reader.close();
        }
        unsetenv("STRATA_PLE_COMPACT_PLAN");
    }
    {
        // Over-budget plans and all-resident requests don't allocate the
        // compact ticket. Use 1-byte rows to keep this boundary test small.
        setenv("STRATA_PLE_COMPACT_PLAN", "1", 1);
        setenv("STRATA_PLE_RETIRED_PAGES", "1", 1);
        std::string err;
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", 0, 128, kDepth, 0, err, false, 1));
        std::vector<uint32_t> ids((1u << 20) + 1, 128u);
        std::vector<uint8_t> raw(ids.size(), 0xcd);
        ids.back() = 30;
        CHECK(reader.collect(reader.issue(ids.data(), ids.size(), raw.data()), err));
        CHECK(raw.back() == pattern(30));
        CHECK(std::all_of(raw.begin(), raw.end() - 1, [](uint8_t x) { return x == 0; }));
        CHECK(reader.snapshot().compact_plans == 0 && accepted == 1);
        std::fill_n(ids.begin(), 8192, 80u);
        CHECK(reader.collect(reader.issue(ids.data(), 8192, raw.data()), err));
        CHECK(reader.snapshot().compact_plans == 0 && accepted == 1);
        CHECK(reader.snapshot().retired_page_hits == 8192);
        CHECK(std::all_of(raw.begin(), raw.begin() + 8192, [](uint8_t x) { return x == pattern(80); }));
        reader.close();
        unsetenv("STRATA_PLE_COMPACT_PLAN");
        unsetenv("STRATA_PLE_RETIRED_PAGES");
    }
    for (bool worker : {false, true}) {
        setenv("STRATA_PLE_COMPACT_PLAN", "1", 1);
        setenv("STRATA_PLE_LOOKAHEAD", "1", 1);
        setenv("STRATA_PLE_LAZY_COMPACT", "1", 1);
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 550000, kDepth, 1u << 20, err, worker, kRow));
        constexpr size_t distinct = 4096;
        std::vector<uint32_t> current(1u << 18), next(distinct);
        for (size_t i = 0; i < distinct; ++i) {
            const uint32_t first = (i * 4 * 4096 + 256 - kOffset) / kRow;
            next[i] = first + 1;
            for (size_t k = i; k < current.size(); k += distinct) current[k] = first;
        }
        std::reverse(next.begin(), next.end());
        const auto original_next = next;
        std::vector<uint8_t> now(current.size() * kRow), later(next.size() * kRow);
        const auto t = reader.issue(current.data(), current.size(), now.data(), next.data(), next.size());
        CHECK(reader.collect(t, err));
        CHECK(accepted == distinct);
        CHECK(reader.snapshot().compact_streamed_plans == 0); // active next-row staging retains eager planning
        CHECK(reader.collect(reader.issue(next.data(), next.size(), later.data(), nullptr, 0, true), err));
        CHECK(accepted == distinct);
        CHECK(reader.snapshot().lookahead_hits == distinct);
        for (size_t i = 0; i < next.size(); ++i)
            for (size_t j = 0; j < kRow; ++j)
                CHECK(later[i * kRow + j] == pattern(kOffset + (uint64_t) next[i] * kRow + j));
        // Hints are one-shot and separate from the permanent row cache.
        CHECK(reader.collect(reader.issue(next.data(), next.size(), later.data()), err));
        CHECK(accepted == 2 * distinct);
        reader.close();
        CHECK(reader.open("mock", kOffset, 550000, kDepth, 0, err, worker, kRow));
        CHECK(reader.collect(reader.issue(next.data(), next.size(), later.data()), err));
        CHECK(accepted == 3 * distinct && reader.snapshot().lookahead_hits == 0);
        // Prime every scratch slot with a *different* ID. Reuse the
        // allocation and return the first optional row short: no old
        // bytes can leak across the two generations.
        auto other = next;
        for (auto& row : other) ++row;
        CHECK(reader.collect(reader.issue(current.data(), current.size(), now.data(), other.data(), other.size()), err));
        CHECK(reader.collect(reader.issue(other.data(), other.size(), later.data(), nullptr, 0, true), err));
        CHECK(reader.snapshot().lookahead_hits == distinct);
        accepted = 0;
        mode = Mode::ShortHint;
        CHECK(reader.collect(reader.issue(current.data(), current.size(), now.data(), next.data(), next.size()), err));
        CHECK(reader.collect(reader.issue(next.data(), next.size(), later.data(), nullptr, 0, true), err));
        CHECK(accepted == distinct + 1 && reader.snapshot().lookahead_hits == 2 * distinct - 1);
        for (size_t j = 0; j < kRow; ++j)
            CHECK(later[(distinct - 1) * kRow + j] == pattern(kOffset + (uint64_t)next.back() * kRow + j));
        // Enough candidates before deduplication but too few after it:
        // no rejected key may survive as a pending hint.
        std::fill(other.begin(), other.end(), next.back());
        CHECK(reader.collect(reader.issue(current.data(), current.size(), now.data(), other.data(), other.size()), err));
        CHECK(reader.collect(reader.issue(next.data(), next.size(), later.data(), nullptr, 0, true), err));
        CHECK(accepted == 3 * distinct + 1 && reader.snapshot().lookahead_hits == 2 * distinct - 1);
        reader.close();

        // A partial optional row is not a foreground read failure. Then
        // replace another anticipated key (plus OOB): exact IDs, not the
        // same ordinal in the next request, determine a reusable row.
        mode = Mode::ShortHint;
        calls = accepted = peak = max_batch = 0;
        CHECK(reader.open("mock", kOffset, 550000, kDepth, 0, err, worker, kRow));
        CHECK(reader.collect(reader.issue(current.data(), current.size(), now.data(), next.data(), next.size()), err));
        next[0] = 530000;
        next[1] = 550000;
        CHECK(reader.collect(reader.issue(next.data(), next.size(), later.data(), nullptr, 0, true), err));
        CHECK(accepted == distinct + 2 && reader.snapshot().lookahead_hits == distinct - 3);
        for (size_t i = 0; i < next.size(); ++i)
            for (size_t j = 0; j < kRow; ++j)
                CHECK(later[i * kRow + j] ==
                      (next[i] >= 550000 ? 0 : pattern(kOffset + (uint64_t)next[i] * kRow + j)));
        reader.close();

        // A request that does not accept hints may belong to a fresh
        // prompt, even if IDs happen to repeat. Accepting on a later
        // request cannot revive expired state. Also exercise cancellation
        // when a compact job carries both jobs' fan-out ranges.
        next = original_next;
        calls = accepted = peak = max_batch = 0;
        mode = Mode::Normal;
        CHECK(reader.open("mock", kOffset, 550000, kDepth, 0, err, worker, kRow));
        CHECK(reader.collect(reader.issue(current.data(), current.size(), now.data(), next.data(), next.size()), err));
        CHECK(reader.collect(reader.issue(next.data(), next.size(), later.data()), err));
        CHECK(accepted == 2 * distinct && reader.snapshot().lookahead_hits == 0);
        CHECK(reader.collect(reader.issue(next.data(), next.size(), later.data(), nullptr, 0, true), err));
        CHECK(accepted == 3 * distinct && reader.snapshot().lookahead_hits == 0);
        reader.close();
        mode = Mode::SubmitFailure;
        calls = accepted = peak = max_batch = 0;
        CHECK(reader.open("mock", kOffset, 550000, kDepth, 0, err, worker, kRow));
        CHECK(!reader.collect(reader.issue(current.data(), current.size(), now.data(), next.data(), next.size()), err));
        CHECK(!reader.collect(reader.issue(next.data(), next.size(), later.data(), nullptr, 0, true), err));
        CHECK(reader.snapshot().lookahead_hits == 0);
        reader.close();
        unsetenv("STRATA_PLE_LOOKAHEAD");
        unsetenv("STRATA_PLE_LAZY_COMPACT");
        unsetenv("STRATA_PLE_COMPACT_PLAN");
    }
    // A 512-byte capable file uses only the entire required sector
    // interval. Preserve page grouping, QD, request order and payload.
    std::vector<uint32_t> compact_rows(4096, 160001536);
    compact_rows[0] = 28; // byte 4000, crosses a 4 KiB boundary
    compact_rows[1] = 29; // covered by the same demand extent
    compact_rows[2] = 170; // unrelated page
    compact_rows[3] = 2; // forms the head of the first extent
    compact_rows[4] = 170; // fan-out
    for (bool worker : {false, true}) for (unsigned align : {0u, 512u, 1024u, 2048u, 4096u}) {
        setenv("STRATA_PLE_COMPACT_PLAN", "1", 1);
        setenv("STRATA_PLE_SUBPAGE_READ", "1", 1);
        setenv("STRATA_PLE_PAIR_PAGES", "1", 1);
        mock_subpage = align;
        bool narrow = align && align < 4096;
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, worker, kRow));
        std::vector<uint8_t> exact(compact_rows.size() * kRow, 0xcd);
        CHECK(reader.collect(reader.issue(compact_rows.data(), compact_rows.size(), exact.data()), err));
        const auto stats = reader.snapshot();
        const auto span = [align](uint64_t a, uint64_t b) {
            return ((b + (uint64_t)align - 1) / align - a / align) * align;
        };
        CHECK(stats.reads == 2);
        const uint64_t reduced = narrow ? span(464, 4272) + span(23312, 23448) : 12288;
        CHECK(stats.bytes == reduced);
        for (size_t i = 0; i < compact_rows.size(); ++i)
            for (size_t j = 0; j < kRow; ++j)
                CHECK(exact[i*kRow + j] == (compact_rows[i] == 160001536 ? 0 :
                      pattern(kOffset + (uint64_t)compact_rows[i] * kRow + j)));
        const uint32_t short_row = 170;
        uint8_t short_raw[kRow];
        const uint64_t before = reader.snapshot().bytes;
        CHECK(reader.collect(reader.issue(&short_row, 1, short_raw), err));
        CHECK(reader.snapshot().bytes - before == 4096);   // decode stays on the old path
        reader.close();
        if (align == 512) {
            mode = Mode::ShortRead;  // loses the last 176 bytes of first demand
            calls = accepted = peak = max_batch = 0;
            CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, worker, kRow));
            CHECK(!reader.collect(reader.issue(compact_rows.data(), compact_rows.size(), exact.data()), err));
            CHECK(err.find("short read") != std::string::npos);
            reader.close();
        }
        unsetenv("STRATA_PLE_COMPACT_PLAN");
        unsetenv("STRATA_PLE_SUBPAGE_READ");
        unsetenv("STRATA_PLE_PAIR_PAGES");
        mock_subpage = 0;
    }
    // The long ticket materializes no whole Job queue. Later callers
    // still stay behind the unsubmitted early ticket, including failures.
    for (bool worker : {false, true}) for (auto m : {Mode::Normal, Mode::ReadFailure, Mode::SubmitFailure}) {
        setenv("STRATA_PLE_COMPACT_PLAN", "1", 1);
        setenv("STRATA_PLE_LAZY_COMPACT", "1", 1);
        const bool narrow = worker && m == Mode::Normal;
        if (narrow) {
            mock_subpage = 512;
            setenv("STRATA_PLE_SUBPAGE_READ", "1", 1);
        }
        mode = m;
        calls = accepted = peak = max_batch = 0;
        submission_order.clear();
        track_order = true;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, worker, kRow));
        std::vector<uint8_t> actual(kCount * kRow, 0xcc);
        const auto t = reader.issue(rows.data(), rows.size(), actual.data());
        uint8_t tiny[kRow];
        const uint32_t early_page = 0;
        const auto other = reader.issue(&early_page, 1, tiny);
        if (m == Mode::Normal) {
            CHECK(reader.collect(other, err));
            CHECK(reader.collect(t, err));
            CHECK(accepted == kCount + 1);
            CHECK(std::is_sorted(submission_order.begin(), submission_order.end() - 1));
            CHECK(submission_order.back() == 0);
            CHECK(reader.snapshot().compact_streamed_plans == 1);
            CHECK((reader.snapshot().subpage_plans > 0) == narrow);
            for (size_t i = 0; i < kCount; ++i)
                for (size_t j = 0; j < kRow; ++j)
                    CHECK(actual[i * kRow + j] == pattern(kOffset + rows[i] * kRow + j));
            for (size_t j = 0; j < kRow; ++j) CHECK(tiny[j] == pattern(kOffset + j));
        } else {
            CHECK(!reader.collect(other, err));
            CHECK(!reader.collect(t, err));
            CHECK(!err.empty());
        }
        reader.close();
        // Closing with a partly emitted batch must drain the submitted
        // slots and must not reuse its cursor or ticket at reopen.
        mode = Mode::Normal;
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, worker, kRow));
        const auto stale = reader.issue(rows.data(), rows.size(), actual.data());
        reader.close();
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, worker, kRow));
        CHECK(!reader.collect(stale, err));
        CHECK(reader.collect(reader.issue(&early_page, 1, tiny), err));
        CHECK(reader.snapshot().compact_streamed_plans == 0);
        reader.close();
        track_order = false;
        mock_subpage = 0;
        unsetenv("STRATA_PLE_SUBPAGE_READ");
        unsetenv("STRATA_PLE_COMPACT_PLAN");
        unsetenv("STRATA_PLE_LAZY_COMPACT");
    }
    // Keep predominantly hot work on the eager path even with enough
    // misses to fill many I/O batches.
    {
        setenv("STRATA_PLE_COMPACT_PLAN", "1", 1);
        setenv("STRATA_PLE_LAZY_COMPACT", "1", 1);
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, 64, 8192, err, false, kRow));
        const uint32_t hot = 0;
        uint8_t raw[kRow];
        CHECK(reader.collect(reader.issue(&hot, 1, raw), err));
        std::vector<uint32_t> ids(16384, hot);
        std::copy_n(rows.begin(), 4096, ids.begin() + 12288);
        std::vector<uint8_t> out(ids.size() * kRow);
        CHECK(reader.collect(reader.issue(ids.data(), ids.size(), out.data()), err));
        const auto stats = reader.snapshot();
        CHECK(stats.cache_hits == 12288 && stats.reads == 4097);
        CHECK(stats.compact_plans == 1 && stats.compact_streamed_plans == 0);
        reader.close();
        unsetenv("STRATA_PLE_LAZY_COMPACT");
        unsetenv("STRATA_PLE_COMPACT_PLAN");
    }
    // A later ticket can consume an already submitted page, even when the
    // row was not part of the original ticket. Hold completions until both
    // requests are queued so this is not a timing-sensitive cache test.
    for (bool worker : {false, true}) for (bool share : {false, true}) {
        setenv("STRATA_PLE_JOIN_INFLIGHT", share ? "1" : "0", 1);
        setenv("STRATA_PLE_PAIR_PAGES", "1", 1);
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, worker, kRow));
        const uint32_t owner[] = {28, 1000};
        const uint32_t next[] = {29, 28, 1, 9000};
        std::vector<uint8_t> first(2 * kRow, 0xcd), later(4 * kRow, 0xcd);
        ready_reads.store(0);
        hold_reads.store(true);
        const auto a = reader.issue(owner, 2, first.data());
        for (unsigned k = 0; ready_reads.load() < 2 && k < 1000; ++k)
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        if (ready_reads.load() < 2) { hold_reads.store(false); CHECK(false); }
        const auto b = reader.issue(next, 4, later.data());
        hold_reads.store(false);
        CHECK(reader.collect(b, err));
        CHECK(reader.collect(a, err));
        CHECK(accepted == (share ? 3u : 4u));
        for (size_t i = 0; i < later.size(); ++i)
            CHECK(later[i] == pattern(kOffset + (uint64_t)next[i/kRow] * kRow + i%kRow));
        reader.close();
        unsetenv("STRATA_PLE_JOIN_INFLIGHT");
        unsetenv("STRATA_PLE_PAIR_PAGES");
    }
    // Same production partial-prefetch slots: the older and changed
    // window have different row IDs but one of their physical pages agrees.
    for (bool share : {false, true}) {
        setenv("STRATA_PLE_JOIN_INFLIGHT", share ? "1" : "0", 1);
        setenv("STRATA_PLE_RETIRED_PAGES", "1", 1);
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 1u << 20, err, false, kRow));
        using Slots = strata::ngram::PlePrefetchSlots<16,16,320,strata::ngram::PleReader::Ticket>;
        Slots slots;
        uint32_t old[32], want[64];
        std::fill_n(old, 16, 0u);
        std::fill_n(old + 16, 16, 100u);
        std::fill_n(want, 16, 100u);      // exact whole-window reuse already possible
        std::fill_n(want + 16, 16, 1u);   // different row, same unfinished page as old[0]
        std::fill_n(want + 32, 16, 200u);
        std::fill_n(want + 48, 16, 1u);
        CHECK(slots.append(reader, old, 2, kRow));
        size_t matched[16];
        bool used[16] = {};
        CHECK(slots.match_window(reader, want, 4, kRow, true, matched, used) == 0);
        CHECK(accepted == (share ? 3u : 4u));
        for (size_t i = slots.size(); i-- > 0;) CHECK(slots.collect(reader, i, err));
        CHECK(reader.snapshot().joined_rows == (share ? 16u : 0u));
        for (size_t t = 0; t < 4; ++t)
            for (size_t j = 0; j < 16 * kRow; ++j)
                CHECK(slots.raw(matched[t], kRow)[j] == pattern(kOffset + (uint64_t)want[16*t + j/kRow] * kRow + j%kRow));
        slots.clear();
        reader.close();
        unsetenv("STRATA_PLE_JOIN_INFLIGHT");
        unsetenv("STRATA_PLE_RETIRED_PAGES");
    }
    {
        // 1-deep reader has only eight dependency records. The ninth
        // row queues a normal read, with no dropped writes or waiter.
        setenv("STRATA_PLE_JOIN_INFLIGHT", "1", 1);
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, 1, 0, err, false, kRow));
        uint32_t base_row = 1;
        uint8_t owner[kRow];
        const auto a = reader.issue(&base_row, 1, owner);
        uint32_t kids[9] = {2,3,4,5,6,7,8,9,10};
        uint8_t raw[9*kRow];
        const auto b = reader.issue(kids, 9, raw);
        CHECK(reader.collect(b, err));
        CHECK(reader.collect(a, err));
        CHECK(accepted == 2 && reader.snapshot().joined_rows == 8);
        for (size_t j = 0; j < sizeof(raw); ++j)
            CHECK(raw[j] == pattern(kOffset + (uint64_t)kids[j/kRow] * kRow + j%kRow));

        // Reuse the same slab for a different page; the old offset must
        // not join it. Also do not join a row crossing an extent tail.
        base_row = 100;
        const auto far = reader.issue(&base_row, 1, owner);
        const uint32_t near = 1, straddle = 28;
        const auto c = reader.issue(&near, 1, raw);
        const auto d = reader.issue(&straddle, 1, raw+kRow);
        CHECK(reader.collect(d, err));
        CHECK(reader.collect(c, err));
        CHECK(reader.collect(far, err));
        CHECK(accepted == 5 && reader.snapshot().joined_rows == 8);
        for (size_t j = 0; j < kRow; ++j) {
            CHECK(raw[j] == pattern(kOffset + near*kRow + j));
            CHECK(raw[kRow+j] == pattern(kOffset + straddle*kRow + j));
        }
        reader.close();

        for (auto fault : {Mode::SharedShort, Mode::SharedReadFailure}) {
            mode = fault;
            calls = accepted = peak = max_batch = 0;
            CHECK(reader.open("mock", kOffset, 160001536, 1, 0, err, false, kRow));
            base_row = 1;
            const uint32_t late = 2;
            const auto lead = reader.issue(&base_row, 1, owner);
            std::fill_n(raw, kRow, 0x91);
            const auto dependent = reader.issue(&late, 1, raw);
            CHECK(!reader.collect(dependent, err));  // must not release the destination early
            CHECK(err.find(fault == Mode::SharedShort ? "short read" : "read failed") != std::string::npos);
            CHECK(!reader.collect(lead, err));
            CHECK(accepted == 1 && reader.snapshot().joined_rows == 1);
            CHECK(std::all_of(raw, raw+kRow, [](uint8_t x) { return x == 0x91; }));
            reader.close();
        }
        mode = Mode::Normal;
        CHECK(reader.open("mock", kOffset, 160001536, 1, 0, err, false, kRow));
        CHECK(reader.collect(reader.issue(&base_row, 1, owner), err));
        CHECK(reader.snapshot().joined_rows == 0);
        reader.close();
        unsetenv("STRATA_PLE_JOIN_INFLIGHT");
    }
    {
        // A late owner's read can be outstanding when a separate partial
        // submit fails. Cancel the unsent jobs, but not that dependent
        // use's obligation, even when its collector is called first.
        setenv("STRATA_PLE_JOIN_INFLIGHT", "1", 1);
        mode = Mode::SubmitFailure;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, kDepth, 0, err, false, kRow));
        std::vector<uint32_t> owners(kDepth);
        for (size_t i = 0; i < owners.size(); ++i)
            owners[i] = (uint32_t)((4 * i * 4096 + 1024 - kOffset) / kRow);
        std::vector<uint8_t> raw(owners.size() * kRow);
        const auto a = reader.issue(owners.data(), owners.size(), raw.data());
        CHECK(accepted == kDepth);
        const uint32_t kids[] = {owners.back() + 1, 800000, 801000};
        uint8_t dep[3*kRow];
        std::fill_n(dep, sizeof dep, 0xcc);
        const auto b = reader.issue(kids, 3, dep);
        CHECK(!reader.collect(b, err));
        CHECK(err.find("partial batch") != std::string::npos);
        CHECK(accepted == kDepth + 1 && reader.snapshot().joined_rows == 1);
        for (size_t j = 0; j < kRow; ++j)
            CHECK(dep[j] == pattern(kOffset + (uint64_t)kids[0] * kRow + j));
        CHECK(!reader.collect(a, err));
        reader.close();
        unsetenv("STRATA_PLE_JOIN_INFLIGHT");
    }
    for (size_t owner_count : {1u, 80u, 256u}) {
        // Force a real allocator failure after a row would join an old
        // read and one independent job was built, but before the second
        // independent job's fan-out is allocated. No issued ticket
        // should retain the aborted request's buffer on return to caller.
        setenv("STRATA_PLE_JOIN_INFLIGHT", "1", 1);
        unsetenv("STRATA_PLE_INDEXED_JOB_ORDER");
        unsetenv("STRATA_PLE_PAIR_PAGES");
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, 64, 0, err, false, kRow));
        uint32_t owner[256];
        std::fill_n(owner, owner_count, 1u);
        uint8_t src[256*kRow];
        const auto first = reader.issue(owner, owner_count, src); // sort+queue swap, not queue_page
        uint32_t bad[4] = {2,200,900,901};
        uint8_t dead[4*kRow];
        std::fill_n(dead, sizeof dead, 0xad);
        bool thrown = false;
        alloc_fault::next = true;
        try { (void)reader.issue(bad, 4, dead); }
        catch (const std::bad_alloc&) { thrown = true; }
        alloc_fault::next = false;
        CHECK(thrown);
        uint32_t fresh = 3;
        uint8_t good[kRow];
        const auto again = reader.issue(&fresh, 1, good);
        CHECK(reader.collect(again, err));
        CHECK(reader.collect(first, err));
        CHECK(std::all_of(dead, dead+sizeof dead, [](uint8_t x) { return x == 0xad; }));
        CHECK(reader.snapshot().joined_rows == 1 && accepted == 1);
        for (size_t j=0; j<kRow; ++j) CHECK(good[j] == pattern(kOffset+fresh*kRow+j));
        reader.close();
        unsetenv("STRATA_PLE_JOIN_INFLIGHT");
    }
    // Final notification and caller-mode submission are also potentially
    // allocating backend operations. Their exceptions cannot publish a
    // borrowed pointer for a request whose ticket will not be returned.
    for (bool join : {true, false}) for (bool worker : {false, true}) {
        setenv("STRATA_PLE_JOIN_INFLIGHT", join ? "1" : "0", 1);
        mode = Mode::Normal;
        calls = accepted = peak = max_batch = 0;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160001536, 64, 0, err, worker, kRow));
        const uint32_t old = 0;
        uint8_t src[kRow], bad_raw[2*kRow];
        ready_reads.store(0);
        hold_reads.store(worker);
        const auto a = reader.issue(&old, 1, src);
        if (worker) {
            for (unsigned k=0; ready_reads.load()<1 && k<1000; ++k)
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            if (ready_reads.load()<1) { hold_reads.store(false); CHECK(false); }
        }
        const uint32_t bad[] = {1, 801000};
        std::fill_n(bad_raw, sizeof bad_raw, 0xaf);
        bool thrown = false;
        throw_at_wake = worker;
        throw_at_submit = !worker;
        try { (void)reader.issue(bad, 2, bad_raw); }
        catch (const std::bad_alloc&) { thrown = true; }
        hold_reads.store(false);
        throw_at_wake = throw_at_submit = false;
        CHECK(thrown);
        if (worker) {
            CHECK(reader.collect(a, err));
            CHECK(reader.snapshot().joined_rows == 0 && accepted == 1);
        } else {
            CHECK(!reader.is_open() && !reader.collect(a, err));
        }
        CHECK(std::all_of(bad_raw, bad_raw + sizeof bad_raw, [](uint8_t x) { return x == 0xaf; }));
        reader.close();
        unsetenv("STRATA_PLE_JOIN_INFLIGHT");
    }
    // A demand stream separated by two unrequested 4 KiB pages. Pure
    // adjacency pairing cannot help, but a budgeted densifier can issue
    // fewer extents without exceeding the original aligned slab.
    for (bool worker : {false, true}) {
        verify_slot_leases = true;
        constexpr size_t distinct = 512, count = 4096, depth = 64;
        std::vector<uint32_t> demand(count);
        for (size_t i = 0; i < count; ++i)
            demand[i] = (uint32_t)((3 * (i % distinct) * 4096 + 768 - kOffset) / kRow);
        std::reverse(demand.begin(), demand.end());
        setenv("STRATA_PLE_COMPACT_PLAN", "1", 1);
        setenv("STRATA_PLE_LAZY_COMPACT", "1", 1);
        setenv("STRATA_PLE_PAIR_PAGES", "1", 1);
        for (bool dense : {false, true}) {
            setenv("STRATA_PLE_DENSE_READ", dense ? "1" : "0", 1);
            for (auto fault : {Mode::Normal, Mode::DensePartial}) {
                if (!dense && fault != Mode::Normal) continue;
                calls = accepted = peak = max_batch = observed_wide = 0;
                mode = fault;
                std::string err;
                strata::ngram::PleReader reader;
                CHECK(reader.open("mock", kOffset, 160003086, depth, 0, err, worker, kRow));
                std::vector<uint8_t> exact(count * kRow, 0xdc);
                const auto ticket = reader.issue(demand.data(), count, exact.data());
                const bool ok = reader.collect(ticket, err);
                const auto stat = reader.snapshot();
                if (fault != Mode::Normal) {
                    CHECK(!ok && err.find("partial") != std::string::npos);
                } else {
                    CHECK(ok);
                    CHECK(dense ? stat.reads < distinct && observed_wide > 0 : stat.reads == distinct);
                    CHECK(stat.bytes <= distinct * 4096 * 5 / 4 && peak <= depth);
                    CHECK(stat.dense_reads_elided == distinct - stat.reads);
                    CHECK(stat.dense_gap_bytes <= distinct * 4096 / 4 && stat.dense_extra_cells_peak <= depth / 8);
                    for (size_t i=0; i<count; ++i)
                        for (size_t j=0; j<kRow; ++j)
                            CHECK(exact[i*kRow+j] == pattern(kOffset + (uint64_t)demand[i]*kRow + j));
                }
                reader.close();
                // Even when the caller doesn't collect, every accepted
                // composite lease must be drained and all cells reset.
                CHECK(reader.open("mock", kOffset, 160003086, depth, 0, err, worker, kRow));
                mode = Mode::Normal;
                const auto stale = reader.issue(demand.data(), count, exact.data());
                reader.close();
                CHECK(reader.open("mock", kOffset, 160003086, depth, 0, err, worker, kRow));
                CHECK(!reader.collect(stale, err));
                CHECK(reader.collect(reader.issue(demand.data(), 1, exact.data()), err));
                CHECK(reader.snapshot().reads == 1 && reader.snapshot().bytes == 4096);
                reader.close();
            }
        }
        verify_slot_leases = false;
        unsetenv("STRATA_PLE_DENSE_READ");
        unsetenv("STRATA_PLE_COMPACT_PLAN");
        unsetenv("STRATA_PLE_LAZY_COMPACT");
        unsetenv("STRATA_PLE_PAIR_PAGES");
    }
    // Force a full four-cell 32 KiB request, not merely a 12 or 16
    // KiB request. The optional later page makes partial submit accept
    // exactly the giant first extent and reject the rest.
    for (bool worker : {false, true}) for (auto fault : {Mode::Normal, Mode::DenseLastShort, Mode::DensePartial}) {
        setenv("STRATA_PLE_COMPACT_PLAN", "1", 1);
        setenv("STRATA_PLE_LAZY_COMPACT", "1", 1);
        setenv("STRATA_PLE_PAIR_PAGES", "1", 1);
        setenv("STRATA_PLE_DENSE_READ", "1", 1);
        verify_slot_leases = true;
        calls = accepted = peak = max_batch = observed_wide = observed_32k = 0;
        mode = fault;
        const size_t extra = fault == Mode::DensePartial;
        std::vector<uint32_t> ids(4096 + extra);
        for (size_t i=0; i<4096; ++i)
            ids[i] = (uint32_t)((7 - i%8)*4096 + 768 - kOffset) / kRow;
        if (extra) ids.back() = (12*4096 + 768 - kOffset) / kRow;
        std::vector<uint8_t> out(ids.size()*kRow, 0xa9);
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160003086, 64, 0, err, worker, kRow));
        const auto t = reader.issue(ids.data(), ids.size(), out.data());
        CHECK(reader.collect(t, err) == (fault == Mode::Normal));
        CHECK(accepted == 1 && observed_32k == 1 && reader.snapshot().dense_extra_cells_peak == 3);
        if (fault == Mode::DenseLastShort) {
            CHECK(err.find("short read") != std::string::npos);
            CHECK(std::all_of(out.begin(), out.end(), [](uint8_t x) { return x == 0xa9; }));
        } else {
            CHECK(reader.snapshot().bytes == 32768);
            for (size_t i=0; i<4096; ++i)
                for (size_t j=0; j<kRow; ++j)
                    CHECK(out[i*kRow+j] == pattern(kOffset + (uint64_t)ids[i]*kRow+j));
            if (extra) CHECK(std::all_of(out.end()-kRow, out.end(), [](uint8_t x) { return x == 0xa9; }));
        }
        reader.close();
        mode = Mode::Normal;
        CHECK(reader.open("mock", kOffset, 160003086, 64, 0, err, worker, kRow));
        CHECK(reader.collect(reader.issue(ids.data(), 1, out.data()), err));
        CHECK(reader.snapshot().bytes == 4096 && reader.snapshot().dense_extra_cells_peak == 0);
        reader.close();
        verify_slot_leases = false;
        unsetenv("STRATA_PLE_DENSE_READ");
        unsetenv("STRATA_PLE_COMPACT_PLAN");
        unsetenv("STRATA_PLE_LAZY_COMPACT");
        unsetenv("STRATA_PLE_PAIR_PAGES");
    }
    // A joined one-cell old producer and an unrelated four-cell
    // extent must be simultaneously accepted without overlapping their
    // slabs or accidentally copying the joined row from the newer read.
    for (bool worker : {false,true}) {
        setenv("STRATA_PLE_JOIN_INFLIGHT", "1", 1);
        setenv("STRATA_PLE_COMPACT_PLAN", "1", 1);
        setenv("STRATA_PLE_LAZY_COMPACT", "1", 1);
        setenv("STRATA_PLE_PAIR_PAGES", "1", 1);
        setenv("STRATA_PLE_DENSE_READ", "1", 1);
        verify_slot_leases = true;
        calls = accepted = peak = max_batch = observed_wide = observed_32k = 0;
        mode = Mode::Normal;
        constexpr size_t n = 4096;
        std::vector<uint32_t> ids(n);
        for (size_t i=0; i<n; ++i) ids[i] = (uint32_t)((7-i%8)*4096 + 768 - kOffset)/kRow;
        std::vector<uint8_t> raw(n*kRow, 0xdc);
        uint8_t parent[kRow], child[kRow];
        const uint32_t old = (20*4096+768-kOffset)/kRow, related = old+1;
        std::string err;
        strata::ngram::PleReader reader;
        CHECK(reader.open("mock", kOffset, 160003086, 64, 0, err, worker, kRow));
        ready_reads.store(0);
        hold_reads.store(true);
        const auto a=reader.issue(&old,1,parent);
        for (unsigned k=0; ready_reads.load()<1 && k<1000; ++k)
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        if (ready_reads.load()<1) { hold_reads.store(false); CHECK(false); }
        const auto b=reader.issue(&related,1,child);
        const auto c=reader.issue(ids.data(),ids.size(),raw.data());
        for (unsigned k=0; ready_reads.load()<2 && k<1000; ++k)
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        hold_reads.store(false);
        CHECK(ready_reads.load()==2);
        CHECK(reader.collect(b,err) && reader.collect(c,err) && reader.collect(a,err));
        const auto stat=reader.snapshot();
        CHECK(accepted==2 && observed_32k==1 && peak==2);
        CHECK(stat.joined_rows==1 && stat.dense_extra_cells_peak==3);
        for (size_t j=0; j<kRow; ++j) {
            CHECK(parent[j]==pattern(kOffset + old*kRow+j));
            CHECK(child[j]==pattern(kOffset + related*kRow+j));
        }
        for (size_t i=0; i<n; ++i)
            for (size_t j=0; j<kRow; ++j)
                CHECK(raw[i*kRow+j]==pattern(kOffset + (uint64_t)ids[i]*kRow+j));
        reader.close();
        verify_slot_leases = false;
        unsetenv("STRATA_PLE_DENSE_READ");
        unsetenv("STRATA_PLE_COMPACT_PLAN");
        unsetenv("STRATA_PLE_LAZY_COMPACT");
        unsetenv("STRATA_PLE_PAIR_PAGES");
        unsetenv("STRATA_PLE_JOIN_INFLIGHT");
    }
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

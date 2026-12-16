// Host oracle for the residency batches used by the prompt path.
#include "strata/prefill/paged_kv.hpp"
#include "strata/kernels/qsa_page_candidates.hpp"
#include "strata/kernels/qsa_identity_pages.hpp"
#include "strata/kernels/qsa_merge_owner.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

using strata::prefill::PagedKvSpan;
using strata::prefill::paged_kv_span;
using strata::prefill::paged_kv_append_span;
using strata::prefill::paged_kv_supported;
using namespace strata::kernels;

static void check(bool ok, int line) {
    if (!ok) { std::fprintf(stderr, "paged KV invariant failed at %d\n", line); std::exit(1); }
}
#define CHECK(x) check((x), __LINE__)

// Input has the strict selector's layout: whole 4-cell blocks, at most
// one truncated complete block, and a possibly selected incomplete tail.
static void check_candidates(const std::vector<int32_t>& ids, uint64_t& reads, uint64_t& rows) {
    std::vector<int> pages, expected;
    for (int c : ids)
        if (expected.empty() || expected.back() != c / 4) expected.push_back(c / 4);
    uint64_t nread = 0;
    for (int at = 0; at < (int) ids.size(); at += 4) {
        const int end = std::min(at + 4, (int) ids.size());
        qsa_page_candidates(end - at, [&](int i) {
            CHECK(i >= 0 && at + i < end);
            ++nread;
            return ids[at + i];
        }, [&](int page) { pages.push_back(page); });
    }
    // Same strict producer, independent stock attention row mapping.
    // The mapping is deliberately non-identity and has resident misses.
    for (int at = 0; at < int(ids.size()); at += 32) {
        const auto map = [](int b) { return b % 7 ? (b * 127) % 131072 : -1; };
        const int live = std::min(int(ids.size()) - at, 32);
        int visits = 0;
        int32_t page[32]{};
        for (int t = 0; t < live; ++t) {
            const int c = ids[at + t];
            // Same endpoint reconstruction as WMMA. In particular an
            // incomplete block can split one quad and shift all later ones.
            const int base = t & ~3, last = std::min(base + 3, live - 1);
            CHECK(qsa_page_quad_cell(t - base, last - base, ids[at + base], ids[at + last]) == c);
            if (qsa_page_lane_owner(t, c) == t) { page[t] = map(c >> 2); ++visits; }
        }
        CHECK(visits == int(std::count_if(ids.begin() + at, ids.begin() + at + live,
                                        [](int c) { return (c & 3) == 0; })) + int(bool(ids[at] & 3)));
        for (int t = 0; t < live; ++t) {
            const int c = ids[at + t], other = page[qsa_page_lane_owner(t, c)];
            CHECK(other == map(c >> 2));
        }
    }
    CHECK(pages == expected);
    CHECK(nread == (ids.size() / 4) * 2 + std::min(ids.size() % 4, size_t(2)));
    reads += nread;
    ++rows;
}

// Unlike block-prefix reconstruction, staging must work for any selection
// order. Exercise every possible tail and poison all out-of-range reads.
static void staged_row_checks() {
    // The Q-max pass fills an otherwise idle V tile. Compare the exact
    // FP32 image, not rounded elements: every address must be written
    // once and both halves of the WMMA wave must recover the same query.
    uint32_t tile[4][8][64]{};
    for (int t = 0; t < 128; ++t)
        for (int i = t; i < 8 * 256; i += 128) {
            const int group = i / 64 % 4, head = i / 256;
            const int slot = qsa_staged_q_slot(head, i % 64);
            CHECK(slot >= 0 && slot < 64 && tile[group][head][slot] == 0);
            tile[group][head][slot] = 1u + uint32_t(i);
        }
    for (int t = 0; t < 128; ++t) {
        const int head = t % 16, group = t / 32;
        if (head >= 8) continue;
        for (int i = 0; i < 64; ++i)
            CHECK(tile[group][head][qsa_staged_q_slot(head, i)] == 1u + uint32_t(head * 256 + group * 64 + i));
    }
    std::mt19937 rng(46072);
    std::vector<int32_t> pages(4096), ids(2051);
    for (auto& p : pages) p = int(rng() % 4096);
    for (size_t i = 0; i < pages.size(); i += 13) pages[i] = -1;
    pages[1] = INT32_MAX;  // row offsets must not wrap to 32 bits
    for (auto& id : ids) id = int(rng() % (4 * pages.size()));
    ids[0] = 7; ids[1] = -1; ids[2] = 0; ids[32] = ids[31];
    for (int n = 0; n <= int(ids.size()); ++n) {
        for (int h = 0; h < 2; ++h) {
            int lookups = 0, maps = 0, expected_maps = 0;
            for (int pos = 0; pos < ((n + 31) & ~31); ++pos) {
                const auto row = qsa_staged_row4(pos, n, h,
                    [&](int i) { CHECK(i >= 0 && i < n); ++lookups; return ids[i]; },
                    [&](int b) { CHECK(b >= 0 && b < int(pages.size())); ++maps; return pages[b]; });
                const int cell = pos < n ? ids[pos] : -1;
                expected_maps += cell >= 0;
                const int pg = cell < 0 ? -1 : pages[cell / 4];
                const int64_t expected = pg < 0 ? -1 : (int64_t(pg) * 2 + h) * 4 + cell % 4;
                CHECK(row == expected);
            }
            CHECK(lookups == n && maps == expected_maps);
        }
    }
}

static void page_candidate_checks() {
    CHECK(qsa_dense_page_count(2051, 2051) == 513);
    CHECK(qsa_dense_page_count(2051, 2052) == 0);
    CHECK(qsa_dense_page_count(0, 0) == 0);
    CHECK(qsa_dense_page_count(2048, 2048) == 512);
    uint64_t reads = 0, rows = 0;
    // The first partial complete block changes alignment for the rest
    // of the row. Page starts crossing subsequent 4-cell segments survive.
    check_candidates({0,1,2,3, 8, 12,13,14,15, 16,17,18,19, 24}, reads, rows);
    check_candidates({0,1,2,3, 8,9,10,11, 24,25,26}, reads, rows);
    for (int partial = -1; partial < 24; ++partial)
        for (int keep = 1; keep <= 4; ++keep)
            for (int tail = 0; tail < 4; ++tail) {
                std::vector<int32_t> ids;
                for (int j = 0; j < 24; ++j)
                    for (int x = 0; x < (j == partial ? keep : 4); ++x)
                        ids.push_back((3*j + 1) * 4 + x);
                for (int x = 0; x < tail; ++x) ids.push_back(100 * 4 + x);
                check_candidates(ids, reads, rows);
            }
    // An incomplete final page and the preceding cut can both land
    // in the last quad. Include one-cell tails and high logical offsets.
    for (int keep = 1; keep <= 4; ++keep) {
        for (int tail = 0; tail < 4; ++tail) {
            std::vector<int32_t> ids;
            for (int i = 0; i < keep; ++i) ids.push_back(1048568 + i);
            for (int i = 0; i < tail; ++i) ids.push_back(1048572 + i);
            check_candidates(ids, reads, rows);
        }
    }
    std::mt19937 rng(1259001);
    for (int it = 0; it < 2000; ++it) {
        int32_t b = int(rng() % 13);
        const int n_blocks = 512 + int(rng() % 2);
        const int cut = int(rng() % n_blocks);
        const int keep = 1 + int(rng() % 4), tail = int(rng() % 4);
        std::vector<int32_t> ids;
        for (int i = 0; i < n_blocks; ++i) {
            for (int x = 0; x < (i == cut ? keep : 4); ++x) ids.push_back(b * 4 + x);
            b += 1 + int(rng() % 63);
        }
        for (int x = 0; x < tail; ++x) ids.push_back(b * 4 + x);
        check_candidates(ids, reads, rows);
    }
    std::printf("%llu exact ID-to-page rows, %llu endpoint reads\n",
                (unsigned long long) rows, (unsigned long long) reads);
}

static void joint_plan_checks() {
    constexpr int slots = 4096, cap = 2051, page = 4;
    int32_t steps[96 * kStepCount] = {};
    const auto setup = [&](int first_live) {
        for (int i = 0; i < 96; ++i) {
            const int n = first_live + i;
            auto* s = steps + i * kStepCount;
            s[kStepPos] = n - 1; s[kStepNKv] = n; s[kStepNBid] = n / page; s[kStepWidth] = std::min(n, cap);
        }
    };
    setup(8192);
    CHECK(paged_kv_span(steps, 96, slots, cap, page).rows == 7);
    const PagedKvSpan within = paged_kv_span(steps, 96, slots, cap, page, true);
    CHECK(within.rows == 32 && within.resolve_first == 0 && within.resolve_rows == 32);
    setup(16372);
    CHECK(paged_kv_span(steps, 96, slots, cap, page, true).rows == 13);
    CHECK(paged_kv_span(steps + 13 * kStepCount, 83, slots, cap, page, true).rows == 7);
    setup(16382);
    CHECK(paged_kv_span(steps, 96, slots, cap, page, true).rows == 7);
    setup(10000);
    steps[9 * kStepCount + kStepWidth] = 0;
    CHECK(paged_kv_span(steps, 96, slots, cap, page, true).rows == 9);
    for (const int first : {1, 8193}) {
        constexpr int n = 8192;
        std::vector<int32_t> chunk(n * kStepCount);
        for (int i = 0; i < n; ++i) {
            const int live = first + i;
            auto* row = chunk.data() + i * kStepCount;
            row[kStepPos] = live - 1; row[kStepNKv] = live;
            row[kStepNBid] = live / 4; row[kStepWidth] = std::min(live, cap);
        }
        auto calls = [&](bool strict) {
            int count = 0;
            for (int64_t at = 0; at < n; ++count) {
                const auto span = paged_kv_span(chunk.data() + at * kStepCount, n - at, 2048, cap, page, strict);
                CHECK(span.rows > 0);
                at += span.rows;
            }
            return count;
        };
        CHECK(calls(false) == (first == 1 ? 2048 : 2731));
        CHECK(calls(true) == (first == 1 ? 193 : 2731));
    }

}

int main() {
    // The scalar merge owner must retain the chronological FP32 FMA
    // chain even across the last partial tile and poisoned masked chunks.
    {
        CHECK(!qsa_merge_owner_active(31) && qsa_merge_owner_active(32));
        const float poison = std::numeric_limits<float>::quiet_NaN();
        std::mt19937 random(42482);
        for (int count : {1, 31, 32, 33, 63, 64, 65, 127, 512}) {
            for (int trial = 0; trial < 128; ++trial) {
                std::vector<float> l(count), w(count);
                float ref = 0.0f, got = 0.0f;
                for (int c = 0; c < count; ++c) {
                    const float a = float(random() % 8192) / 8192.f;
                    w[c] = c % 13 == 0 ? -1.0f : float(random() % 16384) / 16384.f;
                    l[c] = w[c] < 0 ? poison : (c % 5 == 0 ? a * 16777216.f : a);
                    if (w[c] >= 0.0f) ref = std::fma(l[c], w[c], ref);
                }
                for (int at = 0; at < count; at += 64)
                    got = qsa_merge_owner_fold(got, l.data()+at, w.data()+at, std::min(count-at, 64));
                CHECK(std::memcmp(&ref, &got, sizeof(float)) == 0);
            }
        }
    }

    {
        // Identity is an explicit property of the staged image, never of a
        // normal resident/remapped table. Include 1M and 64-bit row offsets.
        int32_t identity[5]{0,1,2,3,4}, remap[5]{4,3,2,1,0};
        const QsaIdentityPages proof{identity, 5};
        CHECK(proof.covers(identity, 4, 2, 16, 20));
        CHECK(!proof.covers(remap, 4, 2, 16, 20));
        CHECK(!proof.covers(identity, 8, 2, 16, 20));
        CHECK(!proof.covers(identity, 4, 2, 16, 21));
        CHECK(!proof.covers(identity, 4, 2, -1, 20));
        CHECK(!proof.covers(identity, 4, 1, 16, 20));
        CHECK(!QsaIdentityPages{}.covers(identity, 4, 2, 16, 20));
        for (int64_t pages : std::vector<int64_t>{5, 262144, INT32_MAX}) {
            for (int64_t cell : std::vector<int64_t>{-1, 0, 3, 4, (pages-1)*4, pages*4-1, pages*4}) {
                for (int h : {0, 1}) {
                    int64_t want = -1;
                    if (cell >= 0 && cell / 4 < pages) want = (cell / 4 * 2 + h) * 4 + cell % 4;
                    CHECK(qsa_identity_row(cell, h, pages) == want);
                }
            }
        }
    }

    {
        using strata::prefill::paged_kv_contiguous_span;
        uint64_t compared = 0;
        for (int64_t slots : {1024, 1025, 1027, 2048, 4096, 8192, 20000})
            for (int64_t cap : {1, 4, 19, 2051, 4092})
                for (int64_t pos : {int64_t(0), cap - 1, cap, cap + 1, slots * 4 - 33, slots * 4 - 31,
                                     slots * 4 - 1, slots * 4, slots * 4 + 1, int64_t(1 << 20) - 258, INT32_MAX - int64_t(258)})
                    for (int rows : {1, 31, 32, 33, 257}) {
                        std::vector<int32_t> steps(size_t(rows) * kStepCount, 0);
                        for (int i = 0; i < rows; ++i) {
                            const int64_t live = pos + i + 1;
                            steps[i*kStepCount+kStepNKv] = int32_t(live);
                            steps[i*kStepCount+kStepWidth] = int32_t(std::min(live, cap));
                        }
                        for (bool causal : {false, true}) for (int64_t i = 0; i < rows;) {
                            auto control = paged_kv_span(steps.data()+i*kStepCount, rows-i, slots, cap, 4, causal);
                            auto next = paged_kv_contiguous_span(pos+i, rows-i, slots, cap, 4, causal);
                            CHECK(control.rows == next.rows && control.resolve_first == next.resolve_first &&
                                  control.resolve_rows == next.resolve_rows);
                            CHECK(next.rows > 0);
                            ++compared;
                            i += next.rows;
                        }
                    }
        CHECK(!paged_kv_contiguous_span(-1, 64, 1024, 2051, 4, true).rows);
        CHECK(!paged_kv_contiguous_span(INT64_MAX, 64, 1024, 2051, 4, false).rows);
        CHECK(!paged_kv_contiguous_span(INT32_MAX - 1, 2, 1024, 2051, 4, false).rows);
        std::printf("%llu contiguous paged-KV spans equal generic planner\n", (unsigned long long) compared);
    }
    {
        CHECK(!kv_epoch_needs_clear(0) && kv_epoch_successor(0) == 1);
        CHECK(!kv_epoch_needs_clear(INT32_MAX - 1) && kv_epoch_successor(INT32_MAX - 1) == INT32_MAX);
        CHECK(kv_epoch_needs_clear(INT32_MAX) && kv_epoch_successor(INT32_MAX) == 1);
        CHECK(kv_epoch_needs_clear(INT32_MIN) && kv_epoch_successor(INT32_MIN) == 1);
        CHECK(kv_epoch_needs_clear(-1) && kv_epoch_successor(-1) == 1);
    }
    // Simulate a short resolve group declining the experimental WMMA
    // route at a dense span boundary. Rebuild exactly one deferred prefix,
    // but never materialize dense IDs solely for a later sparse fallback.
    using strata::prefill::qsa_prefill_wave_requested;
    for (int mode : {-1, 0, 1, 2})
        for (int rows : {0, 255, 256, 8192, 65535, 65536})
            for (bool old : {false, true})
                CHECK(qsa_prefill_wave_requested(mode, rows, old) ==
                      ((mode == 0 || mode == 1) && rows >= 256 && rows <= 65535 && !old));
    using strata::prefill::paged_wave_restore_dense;
    CHECK(paged_wave_restore_dense(2048, 0, 2051, false));
    CHECK(paged_wave_restore_dense(2048, 2047, 1, false));
    CHECK(!paged_wave_restore_dense(2048, 2048, 3, false));
    CHECK(!paged_wave_restore_dense(2048, 0, 2051, true));
    CHECK(!paged_wave_restore_dense(0, 0, 2051, false));
    CHECK(!paged_wave_restore_dense(2048, 0, 0, false));
    CHECK(!paged_wave_restore_dense(2048, -1, 2051, false));
    staged_row_checks();
    page_candidate_checks();
    joint_plan_checks();
    CHECK(paged_kv_supported(1024, 2051, 4, 4));
    CHECK(!paged_kv_supported(1023, 2051, 4, 4));
    CHECK(!paged_kv_supported(4096, 2051, 2, 4));
    CHECK(!paged_kv_supported(4096, 0, 4, 4));
    CHECK(!paged_kv_supported(1024, 4097, 4, 4));
    CHECK(!paged_kv_supported(INT64_MAX, 2051, 4, 4));
    CHECK(paged_kv_span(nullptr, 7, 1024, 2051, 4).rows == 0);

    std::mt19937 rng(231749);
    uint64_t cases = 0;
    for (int64_t slots : {1024, 1025, 1026, 1027, 2048, 4096}) {
        for (int begin : {0, 2044, 2048, 2050, 2051, 32765, 262142, 1048319}) {
            for (int total : {1, 2, 3, 7, 31, 32, 33, 257}) {
                std::vector<int32_t> steps(size_t(total) * kStepCount);
                std::vector<std::set<int32_t>> actual(static_cast<size_t>(total));
                constexpr int cap = 2051, page = 4;
                for (int i = 0; i < total; ++i) {
                    const int n = begin + i + 1, blocks = n / page, tail = n % page;
                    const int width = std::min(cap, n);
                    auto* s = steps.data() + i * kStepCount;
                    s[kStepPos] = n - 1; s[kStepNKv] = n; s[kStepNBid] = blocks; s[kStepWidth] = width;
                    const int kept = (width - tail + page - 1) / page;  // include a partially selected boundary block
                    for (int j = 0; j < kept; ++j)
                        actual[i].insert(i < 8 ? (i * 523 + j) % blocks : int(rng() % blocks));
                    while ((int) actual[i].size() < kept) actual[i].insert(int(rng() % blocks));
                    if (tail) actual[i].insert(blocks);
                    // The exact dense selector uses all complete blocks and the tail.
                    if (width == n) {
                        actual[i].clear();
                        for (int j = 0; j < blocks + (tail != 0); ++j) actual[i].insert(j);
                    }
                }
                for (const bool strict : {false, true}) {
                    for (int64_t at = 0; at < total;) {
                        const PagedKvSpan p = paged_kv_span(steps.data() + at * kStepCount, total - at, slots, cap, page, strict);
                        CHECK(p.rows > 0 && p.rows <= total - at);
                        CHECK(p.resolve_first >= 0 && p.resolve_rows > 0 && p.resolve_first + p.resolve_rows <= p.rows);
                        std::set<int32_t> held;
                        for (int64_t j = p.resolve_first; j < p.resolve_first + p.resolve_rows; ++j)
                            held.insert(actual[at + j].begin(), actual[at + j].end());
                        CHECK(held.size() <= (uint64_t) slots);
                        for (int64_t j = 0; j < p.rows; ++j)
                            CHECK(std::includes(held.begin(), held.end(), actual[at + j].begin(), actual[at + j].end()));
                        if (begin == 0) CHECK(p.rows == total && p.resolve_rows == 1 && p.resolve_first == total - 1);
                        if (begin >= 32765 && slots == 1024) CHECK(p.rows == 1);
                        at += p.rows;
                        ++cases;
                    }
                }
            }
        }
    }
    for (int64_t pos : {0, 1, 2, 3, 4093, 1048319}) {
        for (int64_t t = 1; t <= 257; ++t) {
            const auto a = paged_kv_append_span(pos, t, 4);
            CHECK(a.left >= 0 && a.body >= 0 && a.right >= 0);
            CHECK(a.left + a.body + a.right == t);
            CHECK(a.left < 4 && a.right < 4);
            CHECK(a.body % 4 == 0 && (a.body == 0 || (pos + a.left) % 4 == 0));
            CHECK(a.body / 4 <= t / 4);
            // Only fully new pages may use DMA. Untouched adjacent cells in
            // old partial pages (including on continuation) remain intact.
            for (int64_t i = 0; i < t; ++i) {
                const int64_t start = (pos + i) / 4 * 4;
                const bool fully_new = start >= pos && start + 4 <= pos + t;
                CHECK(fully_new == (i >= a.left && i < a.left + a.body));
            }
        }
    }
    int32_t discontinuous[] = {0, 1, 0, 1, 8, 9, 2, 9};
    CHECK(paged_kv_span(discontinuous, 2, 1024, 2051, 4).rows == 1);
    int32_t invalid[kStepCount] = {0, 1, 0, 0};
    CHECK(paged_kv_span(invalid, 1, 1024, 2051, 4).rows == 0);
    std::printf("%llu capacity and coverage checks\n", (unsigned long long) cases);
}

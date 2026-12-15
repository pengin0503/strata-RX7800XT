// Host oracle for the residency batches used by the prompt path.
#include "strata/prefill/paged_kv.hpp"

#include <algorithm>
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

int main() {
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
                for (int64_t at = 0; at < total;) {
                    const PagedKvSpan p = paged_kv_span(steps.data() + at * kStepCount, total - at, slots, cap, page);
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

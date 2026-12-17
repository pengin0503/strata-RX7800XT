#include "strata/kernels/kv_hot_window.hpp"
#include "strata/core/kv_ring_verify_spans.hpp"

#include <climits>
#include <cstdio>
#include <vector>
#include <random>

using namespace strata::kernels;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    CHECK(!kv_hot_config(nullptr, "32").enabled());
    CHECK(!kv_hot_config("0", nullptr).enabled());
    for (auto s : {"", "-1", "+2", "1x", "2147483648", " 1", "12 "}) {
        CHECK(!kv_hot_config(s, nullptr).enabled());
        CHECK(!kv_hot_config("8192", s).enabled());
    }
    const auto cfg = kv_hot_config("8192", nullptr);
    CHECK(cfg.enabled() && cfg.recent == 8192 && cfg.sink == 16);
    CHECK(kv_hot_config("16384", "0").sink == 0);
    CHECK(kv_hot_config("2147483647", "2147483647").recent == INT_MAX);

    // Cell-wise oracle, including overlapping sink/recent, rejected tail, partial last and first pages.
    for (int page : {1, 3, 4, 8}) for (int live = 0; live <= 48; ++live)
    for (int sink : {0, 1, 8, 33, INT_MAX}) for (int recent : {0, 1, 4, 17, INT_MAX}) {
        const auto w = kv_hot_window({recent, sink}, live, page);
        for (int b = -1; b <= 50; ++b) {
            bool expected = false;
            for (int i = page * b; i < page * (b + 1); ++i)
                if (recent > 0 && i >= 0 && i < live && (i < sink || i >= live - recent)) expected = true;
            CHECK(w.protect(b, 0, 20) == expected);
            CHECK(w.protect(b, 39, 20) == expected);
            CHECK(!w.protect(b, 40, 20));
        }
    }
    CHECK(!kv_hot_window(cfg, -1, 4).protect(0, 0, 4));
    CHECK(!kv_hot_window(cfg, 42, 0).protect(0, 0, 4));
    CHECK(kv_hot_window(cfg, INT_MAX, 4).protect(INT_MAX / 4, 0, 4));
    CHECK(!kv_hot_window(cfg, INT_MAX, 4).protect(INT_MAX / 4 + 1, 0, 4));

    // Walk the actual 1024-lane CLOCK chunk boundaries. Even if EVERY slot is hot, the final pass
    // must admit precisely n different victims, not an undersized suffix from rounding to whole CTAs.
    for (int n : {1024, 1025, 1366, 2047, 2048, 4097, 4828}) {
        for (int hand : {0, 13, n - 1}) {
            const auto w = kv_hot_window({4 * n, 16}, 4 * n, 4);
            std::vector<int> seen(n);
            for (int scanned = 0; scanned < 3 * n; scanned += 1024)
                for (int lane = 0; lane < 1024 && scanned + lane < 3 * n; ++lane) {
                    const int offset = scanned + lane;
                    const int slot = (hand + offset) % n;
                    if (!w.protect(slot, offset, n)) ++seen[slot];
                }
            for (int count : seen) CHECK(count == 1);
        }
    }
    std::mt19937 rng(0x52443431u);
    for (int slots : {1024, 1025, 1366, 2047, 2048, 4097, 4828, 16385, 262144})
        for (int trial = 0; trial < 20000; ++trial) {
            const int hand = int(rng() % unsigned(slots));
            const int offset = int(rng() % 1025);
            CHECK(kv_clock_advance(hand, offset, slots) == (hand + offset) % slots);
            CHECK(kv_clock_advance(slots - 1, 1024, slots) == (slots + 1023) % slots);
        }
    for (int64_t slots : {1, 2, 7, 16, 127, 257, 513, 4096})
        for (int step = 0; step < 1000; ++step) {
            const int64_t end = step == 999 ? INT64_MAX : int64_t(rng() % 524288u);
            int64_t expected = end > slots ? end - slots : 0, runs = 0;
            CHECK(strata::core::kv_ring_verify_spans(end, slots, [&](int64_t logical, int64_t physical, int64_t count) {
                if (logical != expected || count < 1 || count > slots - physical || count > end - logical)
                    return false;
                for (int64_t i = 0; i < count; ++i)
                    if ((logical + i) % slots != physical + i) return false;
                expected += count;
                ++runs;
                return true;
            }));
            CHECK(expected == end && runs <= 2);
        }
    CHECK(!strata::core::kv_ring_verify_spans(20, 7, [](int64_t, int64_t, int64_t) { return false; }));
    CHECK(!strata::core::kv_ring_verify_spans(20, 0, [](int64_t, int64_t, int64_t) { return true; }));
    return 0;
}

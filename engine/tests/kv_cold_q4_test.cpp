#include "strata/kernels/kv_cold_q4.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::kernels;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    for (int i = -127; i <= 127; ++i) {
        const int lo = kv_q4_nibble(i);
        CHECK(lo >= 0 && lo <= 14);
        CHECK(std::abs(kv_q4_expand(lo) - i) <= 9);
        CHECK(kv_q4_nibble(kv_q4_expand(lo)) == lo);
        CHECK(kv_q4_expand(lo) == -kv_q4_expand(kv_q4_nibble(-i)));
        for (int j = -127; j <= 127; ++j) {
            const uint8_t b = kv_q4_pair(lo, kv_q4_nibble(j));
            CHECK(kv_q4_expand(b & 15) == kv_q4_expand(lo));
            CHECK(kv_q4_expand(b >> 4) == kv_q4_expand(kv_q4_nibble(j)));
        }
    }
    CHECK(kv_q4_expand(15) == 0);   // reserved code
    CHECK(!kv_cold_span(0, {8, 8}).active());
    CHECK(!kv_cold_span(4096, {}).active());
    CHECK(!kv_cold_span(35, {16, 17}).active());
    CHECK(!kv_cold_span(4096, {1, -1}).active());
    constexpr uint64_t page = 2048;   // 4 * 2 * 256 per K or V
    const auto large = kv_cold_span(262144, {8192, 16});
    CHECK(large.begin == 4 * page && large.end == (262144 - 8192) / 4 * page);
    CHECK(large.saved_per_pool() * 2 == (262144 - 8192 - 16) * 512ULL);
    CHECK(large.offset(1ULL << 34) == (1ULL << 34) - large.saved_per_pool());

    // Cover both boundaries at every possible alignment. Compare every compressed byte's two
    // source indices and ensure a partial final page is never counted towards cold savings.
    for (int live = 12; live < 20; ++live) for (int sink = 0; sink < 5; ++sink)
    for (int recent = 1; recent <= 5; ++recent) {
        const auto c = kv_cold_span(live, {recent, sink});
        const uint64_t size = 6 * page;
        std::vector<uint8_t> packed(size - c.saved_per_pool());
        uint64_t cursor = 0;
        for (uint64_t i = 0; i < size; i += 2) {
            const int p0 = int(i / page) * 4;
            const bool cold = p0 >= sink && p0 + 4 <= live - recent;
            CHECK(c.contains(i) == cold && c.contains(i+1) == cold);
            CHECK(c.offset(i) == cursor && c.offset(i+1) == cursor + !cold);
            const int8_t a = int(i % 255) - 127, b = int((i+1) % 255) - 127;
            if (cold) packed.at(cursor++) = kv_q4_pair(kv_q4_nibble(a), kv_q4_nibble(b));
            else { packed.at(cursor++) = uint8_t(a); packed.at(cursor++) = uint8_t(b); }
        }
        CHECK(cursor == packed.size());
        for (uint64_t i = 0; i < size; ++i) {
            const auto b = packed.at(c.offset(i));
            const int got = c.contains(i) ? kv_q4_expand(i & 1 ? b >> 4 : b & 15) : int(int8_t(b));
            CHECK(std::abs(got - (int(i % 255) - 127)) <= (c.contains(i) ? 9 : 0));
        }
    }
    return 0;
}

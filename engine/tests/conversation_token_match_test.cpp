// Exact token-prefix matching across signed token widths and unaligned slices.
#include "strata/core/conversation_token_match.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #c); std::abort(); } } while (0)
using strata::core::token_prefix_length;
using strata::core::token_prefix_equal;

template<class Token>
void check(const int32_t* a, const Token* b, size_t n) {
    size_t expected = 0;
    while (expected < n && int64_t(a[expected]) == int64_t(b[expected])) ++expected;
    CHECK(token_prefix_length(a, b, n) == expected);
    CHECK(token_prefix_equal(a, b, n) == (expected == n));
}
int main() {
    CHECK(token_prefix_length(static_cast<const int32_t*>(nullptr), static_cast<const int64_t*>(nullptr), 0) == 0);
    CHECK(token_prefix_equal(static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), 0));
    std::mt19937 rng(921);
    for (size_t n : {0, 1, 7, 8, 9, 31, 32, 33, 39, 40, 41, 63, 64, 65, 255, 256, 257, 511, 512, 513, 32768, 196608}) {
        std::vector<int32_t> a(n + 3);
        for (auto& id : a) id = int32_t(rng());
        std::vector<int32_t> b(a);
        std::vector<int64_t> wide(a.begin(), a.end());
        check(a.data() + 1, b.data() + 1, n);
        check(a.data() + 1, wide.data() + 1, n);
        for (size_t p : {size_t(0), size_t(7), size_t(8), size_t(31), size_t(32), size_t(39), size_t(40), size_t(255), size_t(256), n / 2, n ? n - 1 : 0}) {
            if (p >= n) continue;
            b[p + 1] ^= 1;
            wide[p + 1] += int64_t{1} << 32; // identical low 32 bits must never match
            check(a.data() + 1, b.data() + 1, n);
            check(a.data() + 1, wide.data() + 1, n);
            b[p + 1] = a[p + 1];
            wide[p + 1] = a[p + 1];
        }
    }
    const int32_t extreme[] = {INT32_MIN, INT32_MAX, -1, 0, 1};
    const int64_t equal[] = {INT32_MIN, INT32_MAX, -1, 0, 1};
    check(extreme, equal, 5);
    const int64_t unequal[] = {INT32_MIN, INT32_MAX, INT64_MAX, 0, 1};
    check(extreme, unequal, 5);
    const std::vector<int32_t> proxy_ids{1, 0, 1, 2};
    const std::vector<bool> proxy{true, false, true, false};
    CHECK(token_prefix_length(proxy_ids, proxy, 4) == 3);
    CHECK(token_prefix_equal(proxy_ids, proxy, 3));
    CHECK(!token_prefix_equal(proxy_ids, proxy, 4));
    const std::vector<int64_t> wide_ids{1, 0, 1, (int64_t{1} << 32) + 2};
    CHECK(token_prefix_length(proxy_ids, wide_ids, 4) == 3);
    CHECK(!token_prefix_equal(proxy_ids, wide_ids, 4));
    std::puts("conversation token matching: exact widths, mismatch positions and long slices passed");
}

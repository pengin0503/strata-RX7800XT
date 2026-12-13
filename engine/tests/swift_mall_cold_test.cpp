#include "strata/kernels/swift_mall_cold.hpp"

#include <cstdio>

using namespace strata::kernels::swift_mall;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s\n", #x); return 1; } } while (0)

int main() {
    CHECK(!enabled(nullptr, "1"));
    CHECK(!enabled("2", nullptr));
    CHECK(!enabled("2", "1abc"));
    CHECK(!enabled("1", "1"));
    CHECK(enabled("2", "1"));
    CHECK(window(3, 1, false, false, false, true, false));
    CHECK(!window(1, 1, false, false, false, true, false));
    CHECK(!window(3, 2, false, false, false, true, false));
    CHECK(!window(3, 1, true, false, false, true, false));
    CHECK(!window(3, 1, false, true, false, true, false));
    CHECK(!window(3, 1, false, false, true, true, false));
    CHECK(!window(3, 1, false, false, false, false, false));
    CHECK(!window(3, 1, false, false, false, true, true));

    CHECK(decide(23, 24, 1, 2) == touched);
    CHECK(decide(0, 24, 0, 1) == touched);
    CHECK(decide(24, 24, 0, 1) == resident);
    CHECK(decide(23, 24, 2, 2) == ready);
    CHECK(decide(23, 24, 0xffffffffu, 2) == ready);
    CHECK(decide(-1, 24, 0, 2) == invalid);
    CHECK(decide(25, 24, 0, 2) == invalid);
    CHECK(decide(0, 0, 0, 2) == invalid);
    CHECK(decide(0, 24, 0, 0) == invalid);
    // No 4-byte read may reach beyond the supplied range. A CTA owns 128 lanes.
    CHECK(!has_word(0, 3));
    CHECK(has_word(0, 4));
    CHECK(!has_word(1, 131));
    CHECK(has_word(1, 132));
    CHECK(!has_word(128, 16387));
    CHECK(has_word(128, 16388));
    return 0;
}

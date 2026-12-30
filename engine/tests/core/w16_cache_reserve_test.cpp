// tests/core/w16_cache_reserve_test.cpp - X30 (#10833): W16 cache reserve decision, no GPU.
#include "strata/prefill/w16_cache_reserve.hpp"

#include <cstdio>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
using strata::prefill::w16_cache_add_decision;
constexpr int64_t MIB = 1ll << 20;
}

int main() {
    std::printf("w16_cache_reserve_test\n");
    {
        const auto d = w16_cache_add_decision(false, 8192 * MIB, 512 * MIB, 4096 * MIB, 2048 * MIB);
        check(!d.allow_add && d.effective_reserve_bytes == 4096 * MIB, "disabled cache never adds; floor still max reserve");
    }
    {
        // W16-specific reserve dominates (the existing behavior when no explicit device reserve is given).
        const auto d = w16_cache_add_decision(true, 4096 * MIB, 512 * MIB, 1024 * MIB, 2048 * MIB);
        check(d.allow_add && d.effective_reserve_bytes == 2048 * MIB, "W16 reserve dominates and leaves room");
    }
    {
        // Device reserve dominates (X30: honor the target GPU's effective reserve).
        const auto d = w16_cache_add_decision(true, 6144 * MIB, 512 * MIB, 4096 * MIB, 2048 * MIB);
        check(d.allow_add && d.effective_reserve_bytes == 4096 * MIB, "device reserve dominates and leaves room");
        const auto d2 = w16_cache_add_decision(true, 4608 * MIB, 512 * MIB, 4096 * MIB, 2048 * MIB);
        check(!d2.allow_add && d2.effective_reserve_bytes == 4096 * MIB,
              "device reserve floor blocks an addition that the W16 floor would allow");
    }
    {
        // Boundary +/-1 byte around the effective reserve after adding the weight.
        const int64_t floor = 4096 * MIB, weight = 512 * MIB;
        const auto eq = w16_cache_add_decision(true, floor + weight, weight, floor, 2048 * MIB);
        const auto over = w16_cache_add_decision(true, floor + weight + 1, weight, floor, 2048 * MIB);
        check(!eq.allow_add && over.allow_add, "exactly at the floor is skipped; one byte above is allowed");
    }
    {
        const auto d = w16_cache_add_decision(true, 100, 100, 0, 0);
        check(!d.allow_add && d.effective_reserve_bytes == 0, "zero free after add is skipped");
        const auto neg = w16_cache_add_decision(true, -1, 100, -4096, -8);
        check(!neg.allow_add && neg.effective_reserve_bytes == 0, "negative inputs clamp to zero and refuse");
    }
    std::printf(g_fail ? "w16_cache_reserve_test: %d FAILED\n" : "w16_cache_reserve_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

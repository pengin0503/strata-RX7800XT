// X22 (upstream v0.2.45 #9281): offline CPU test for dedicated-prefill exact recalculation.
// Build: g++ -std=c++23 -O2 -Wall -Wextra -Werror -Iengine/include
//   engine/tests/core/dedicated_prefill_recalc_test.cpp -o /tmp/x22_test
#include "strata/prefill/dedicated_prefill_recalc.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

using strata::prefill::DedicatedPrefillRecalcInput;
using strata::prefill::DedicatedPrefillRecalcResult;
using strata::prefill::kDedicatedPrefillMarginMib;
using strata::prefill::kDedicatedPrefillMinChunk;
using strata::prefill::kMibBytes;
using strata::prefill::owned_exact_prefill_mib;
using strata::prefill::recalc_dedicated_prefill;

static void check(bool cond, const char* what) {
    if (!cond) { std::fprintf(stderr, "FAIL: %s\n", what); std::abort(); }
}

int main() {
    // Pricing: ceil(bytes / MiB) + 64.
    check(owned_exact_prefill_mib(1) == 1 + kDedicatedPrefillMarginMib, "1 byte rounds up to 1 MiB");
    check(owned_exact_prefill_mib(kMibBytes) == 1 + kDedicatedPrefillMarginMib, "exact MiB");
    check(owned_exact_prefill_mib(kMibBytes + 1) == 2 + kDedicatedPrefillMarginMib, "one byte over MiB");
    check(owned_exact_prefill_mib(0) == 0 && owned_exact_prefill_mib(-5) == 0, "invalid exact size");
    check(owned_exact_prefill_mib(std::numeric_limits<int64_t>::max()) ==
              ((std::numeric_limits<int64_t>::max)() - 1) / kMibBytes + 1 + kDedicatedPrefillMarginMib,
          "max exact size does not overflow");
    check(strata::prefill::sat_add_i64((std::numeric_limits<int64_t>::max)() - 1, 100) ==
              (std::numeric_limits<int64_t>::max)(), "sat_add saturates");
    check(strata::prefill::sat_sub_i64((std::numeric_limits<int64_t>::min)() + 1, 100) ==
              (std::numeric_limits<int64_t>::min)(), "sat_sub saturates");

    // Baseline: 16 GiB free, 1024 MiB explicit reserve, 200 MiB MTP/pipeline,
    // 4 MiB blob, 100 slots minimum, 64 MiB late allocations.
    auto base = [] {
        DedicatedPrefillRecalcInput in;
        in.auto_expert_cache = true;
        in.dedicated_prefill = true;
        in.auto_chunk = true;
        in.chunk = 8192;
        in.free_bytes = 16384LL * kMibBytes;
        in.base_reserve_bytes = (1024 + 200) * kMibBytes;
        in.estimate_prefill_mib = 5600;
        in.blob_bytes = 4LL * kMibBytes;
        in.min_slots = 100;
        in.late_bytes = 64LL * kMibBytes;
        return in;
    };

    // Path 1: estimate already yields enough slots: no recalc and no exact query.
    {
        auto in = base();
        in.free_bytes = 40000LL * kMibBytes;
        int calls = 0;
        auto r = recalc_dedicated_prefill(in, [&](int64_t) -> int64_t { ++calls; return 1; });
        check(!r.eligible && !r.applied && calls == 0, "estimate_ok never calls exact");
        check(r.slots >= in.min_slots && r.prefill_mib == in.estimate_prefill_mib, "estimate_ok keeps estimate");
    }

    // Path 2: same chunk, exact owned bytes lower than the estimate -> success.
    {
        auto in = base();
        in.free_bytes = 5000LL * kMibBytes;  // estimate gives 0 slots
        int calls = 0;
        auto r = recalc_dedicated_prefill(in, [&](int64_t c) -> int64_t {
            ++calls;
            check(c == 8192, "path 2 keeps chunk");
            return 1750LL * kMibBytes;  // 1750 + 64 = 1814 MiB
        });
        check(r.eligible && r.applied && calls == 1, "path 2 exact_ok");
        check(r.chunk == 8192 && r.prefill_mib == 1814 && r.slots >= in.min_slots, "path 2 result");
        check(r.reason == std::string("exact_ok"), "path 2 reason");
    }

    // Path 3: auto chunk halves until exact fits.
    {
        auto in = base();
        in.free_bytes = 3600LL * kMibBytes;
        int calls = 0;
        auto r = recalc_dedicated_prefill(in, [&](int64_t c) -> int64_t {
            ++calls;
            return (c == 8192 ? 2000 : 900) * kMibBytes;  // 2064 MiB fails, 964 MiB fits
        });
        check(r.applied && calls == 2 && r.chunk == 4096 && r.prefill_mib == 964,
              "path 3 halved auto chunk");
        check(r.reason == std::string("exact_ok_after_halve"), "path 3 reason");
    }

    // Path 4: halving reaches the 256 floor and still fails: no throw, no applied.
    {
        auto in = base();
        in.free_bytes = 1000LL * kMibBytes;
        int calls = 0;
        int64_t last = 0;
        auto r = recalc_dedicated_prefill(in, [&](int64_t c) -> int64_t {
            ++calls;
            last = c;
            return 500LL * kMibBytes;
        });
        check(!r.applied && r.eligible && last == kDedicatedPrefillMinChunk, "path 4 stops at 256");
        check(calls == 6, "path 4 attempt count 8192/4096/2048/1024/512/256");
        check(r.chunk == in.chunk && r.prefill_mib == in.estimate_prefill_mib, "path 4 discards trial");
    }

    // Path 5: manual chunk (Swift's fixed 8192) is tried once, never halved.
    {
        auto in = base();
        in.auto_chunk = false;
        in.free_bytes = 3600LL * kMibBytes;
        int calls = 0;
        auto r = recalc_dedicated_prefill(in, [&](int64_t c) -> int64_t {
            ++calls;
            check(c == 8192, "manual chunk not halved");
            return 2000LL * kMibBytes;
        });
        check(!r.applied && calls == 1 && r.reason == std::string("still_short"), "path 5 one attempt");
    }

    // Path 6: explicit reserve is honored; estimate stays unchanged when no gain.
    {
        auto in = base();
        in.exact_reserve_given = true;
        in.free_bytes = 3600LL * kMibBytes;
        auto r = recalc_dedicated_prefill(in, [&](int64_t c) -> int64_t {
            return (c == 8192 ? 6000 : 5600) * kMibBytes;  // never below estimate
        });
        check(!r.applied && r.reason == std::string("no_gain") && r.slots == 0, "path 6 no gain");
        check(in.base_reserve_bytes == (1024 + 200) * kMibBytes, "explicit reserve untouched");
    }

    // Disabled paths and invalid exact results.
    {
        auto in = base();
        in.auto_expert_cache = false;
        auto r = recalc_dedicated_prefill(in, [](int64_t) -> int64_t { std::abort(); });
        check(!r.eligible && !r.applied && r.reason == std::string("disabled"), "not auto cache");
        in.auto_expert_cache = true;
        in.dedicated_prefill = false;
        r = recalc_dedicated_prefill(in, [](int64_t) -> int64_t { std::abort(); });
        check(!r.eligible && r.reason == std::string("disabled"), "borrowed prefill not eligible");
        in.dedicated_prefill = true;
        in.free_bytes = 5000LL * kMibBytes;
        r = recalc_dedicated_prefill(in, [](int64_t) -> int64_t { return -1; });
        check(r.eligible && !r.applied && r.reason == std::string("exact_unavailable"), "unknown exact bytes");
    }

    // Saturating arithmetic on huge inputs.
    {
        auto in = base();
        in.free_bytes = std::numeric_limits<int64_t>::max();
        in.base_reserve_bytes = std::numeric_limits<int64_t>::max();
        check(strata::prefill::dedicated_prefill_slots(in, 0) == 0, "saturated reserve leaves 0 slots");
        check(strata::prefill::mib_to_bytes_i64(std::numeric_limits<int64_t>::max()) ==
                  std::numeric_limits<int64_t>::max(), "mib_to_bytes saturates");
    }

    std::puts("X22 dedicated_prefill_recalc_test: ALL PASS");
    return 0;
}

// X23 (upstream request-start reserve shortfall): offline CPU test.
// Build: g++ -std=c++23 -O2 -Iengine/include engine/tests/core/vram_reserve_shortfall_test.cpp -o /tmp/x23_test
#include "strata/core/vram_reserve_shortfall.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using strata::core::ExpertSlotAudit;
using strata::core::ReserveShortfallWatch;

static void check(bool cond, const char* what) {
    if (!cond) { std::fprintf(stderr, "FAIL: %s\n", what); std::abort(); }
}

int main() {
    // Design sequence: reserve 1,024; free 1,024 -> 1,023 -> 896 -> 895.
    // Notices only at 1,023 (first below) and 895 (128 MiB below the previous note).
    {
        ReserveShortfallWatch w;
        auto n = w.observe(1024, 1024);
        check(!n.due && !w.armed(), "at the reserve is not a shortfall");
        n = w.observe(1023, 1024);
        check(n.due && n.first_below && !n.step_down && n.shortfall_mib == 1, "first below 1023");
        n = w.observe(896, 1024);
        check(!n.due, "896 is only 127 MiB below 1023");
        n = w.observe(895, 1024);
        check(n.due && !n.first_below && n.step_down && n.shortfall_mib == 129, "step down at 895");
        n = w.observe(894, 1024);
        check(!n.due, "no duplicate note for 1 MiB");
        n = w.observe(767, 1024);
        check(n.due && n.step_down && n.shortfall_mib == 257, "next 128 MiB step");
    }
    // No explicit reserve, unknown free, or invalid reserve: silent and unarmed.
    {
        ReserveShortfallWatch w;
        for (const auto& [free, reserve] : {std::pair<int64_t, int64_t>{800, 0}, {800, -1}, {-1, 1024}, {0, 1024}}) {
            // free 0 with reserve 1024 is a real shortfall; handled separately below
            if (free == 0) continue;
            check(!w.observe(free, reserve).due && !w.armed(), "no explicit reserve / unknown free");
        }
        check(w.observe(0, 1024).due, "zero free is a shortfall when explicitly reserved");
    }
    // Reset on reload clears the history: the same free value is a fresh first-below note.
    {
        ReserveShortfallWatch w;
        check(w.observe(900, 1000).first_below, "first below");
        check(!w.observe(880, 1000).due, "small drop silent");
        w.reset();
        check(!w.armed() && w.last_notified_mib() == 0, "reset clears state");
        const auto n = w.observe(880, 1000);
        check(n.due && n.first_below && !n.step_down && n.shortfall_mib == 120, "fresh first below after reset");
    }
    // Per-device watches: the second GPU's free memory never suppresses the first GPU's shortfall.
    {
        ReserveShortfallWatch amd, nv;
        check(amd.observe(900, 1024).due, "AMD shortfall");
        check(!nv.observe(15000, 1024).due, "3060 with room");
        check(amd.armed() && !nv.armed(), "independent watches");
        check(amd.observe(772, 1024).step_down, "AMD still steps down");
    }
    // Startup slot audit keeps unknown counts distinct from zero shortfall.
    {
        ExpertSlotAudit unknown;
        check(unknown.missing_slots() == -1, "unknown planned/actual is not zero missing");
        check(unknown.describe().find("planned_slots=unknown") != std::string::npos &&
              unknown.describe().find("missing_slots=unknown") != std::string::npos, "unknown audit text");
        ExpertSlotAudit known{0, 256, 240, 512, 1024, true};
        check(known.missing_slots() == 16, "16 slots missing");
        check(known.describe().find("missing_slots=16") != std::string::npos &&
              known.describe().find("late_priced=1") != std::string::npos, "known audit text");
        ExpertSlotAudit fine{1, 128, 128, 256, 512, false};
        check(fine.missing_slots() == 0, "no slots missing");
    }
    std::fprintf(stderr, "vram_reserve_shortfall_test: ALL PASS\n");
    return 0;
}

// X10 (upstream workspace_plan.hpp): offline CPU test for prefill workspace
// placement, lifetime and overflow checks.
// Build: g++ -std=c++23 -O2 -Wall -Wextra -Werror -Iengine/include
//   engine/tests/core/workspace_plan_guard_test.cpp -o /tmp/x10_test
#include "strata/prefill/workspace_plan_guard.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

using strata::prefill::CheckedTake;
using strata::prefill::PlanCheck;
using strata::prefill::WorkspaceOwner;
using strata::prefill::WorkspaceRegion;
using strata::prefill::checked_take_bytes;
using strata::prefill::kWorkspaceAlignBytes;
using strata::prefill::kWorkspaceGranuleBytes;
using strata::prefill::validate_workspace_plan;
using strata::prefill::workspace_plan_guard_enabled;

static void check(bool cond, const char* what) {
    if (!cond) { std::fprintf(stderr, "FAIL: %s\n", what); std::abort(); }
}

int main() {
    constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();

    // Checked take: 256 B alignment, 2 MiB granule for count-only estimates.
    {
        const auto a = checked_take_bytes(1, 1, 0, 1 << 20, 0);
        check(a.ok && a.bytes == kWorkspaceAlignBytes && a.next_used == kWorkspaceAlignBytes, "256 B alignment");
        const auto b = checked_take_bytes(1, 1, 0, kWorkspaceGranuleBytes, kWorkspaceGranuleBytes);
        check(b.ok && b.rounded == kWorkspaceGranuleBytes, "2 MiB granule rounds up");
        const auto c = checked_take_bytes(0, 8, 4096, 8192, kWorkspaceGranuleBytes);
        check(c.ok && c.bytes == 0 && c.next_used == 4096, "zero count is a no-op");
        const auto d = checked_take_bytes(kMax, 2, 0, kMax, 0);
        check(!d.ok && d.failed_bytes == kMax, "count * elem overflow");
        const auto e = checked_take_bytes(1, 16, kMax - 8, kMax, 0);
        check(!e.ok, "used + bytes overflow");
        const auto f = checked_take_bytes(1, 4096, 0, 1024, 0);
        check(!f.ok, "exceeds cap");
        const auto g = checked_take_bytes(1, 1, 0, 1, kWorkspaceGranuleBytes);
        check(!g.ok, "granule rounds past cap");
    }

    // Valid simultaneous GDN / QSA / PLE / MoE plan with 2 MiB rounding.
    {
        WorkspaceRegion p[] = {
            {WorkspaceOwner::Gdn, "gdn", 0, 1, 0, 1, false, false, -1},
            {WorkspaceOwner::Qsa, "qsa", kWorkspaceGranuleBytes, 3, 0, 1, false, false, -1},
            {WorkspaceOwner::Ple, "ple", 2 * kWorkspaceGranuleBytes, 5, 0, 1, false, false, -1},
            {WorkspaceOwner::Moe, "moe", 3 * kWorkspaceGranuleBytes, 7, 0, 1, false, false, -1},
        };
        const auto r = validate_workspace_plan(p, 4, 4 * kWorkspaceGranuleBytes);
        check(r.ok && r.rounded_total == 4 * kWorkspaceGranuleBytes, "valid disjoint plan");
    }

    // Zero length, bad lifetime, overflow / capacity.
    {
        WorkspaceRegion z[] = {{WorkspaceOwner::Gdn, "empty", 0, 0, 0, 1, false, false, -1}};
        check(!validate_workspace_plan(z, 1, 1 << 20).ok &&
              std::strcmp(validate_workspace_plan(z, 1, 1 << 20).reason, "zero_length") == 0, "zero length rejected");
        WorkspaceRegion badlife[] = {{WorkspaceOwner::Gdn, "g", 0, 1, 2, 1, false, false, -1}};
        check(!validate_workspace_plan(badlife, 1, 1 << 20).ok, "bad lifetime rejected");
        WorkspaceRegion over[] = {{WorkspaceOwner::Moe, "m", kMax - 16, 64, 0, 0, false, false, -1}};
        check(!validate_workspace_plan(over, 1, kMax).ok, "offset + size overflow rejected");
        WorkspaceRegion cap[] = {{WorkspaceOwner::Qsa, "q", kWorkspaceGranuleBytes, 1, 0, 0, false, false, -1}};
        check(!validate_workspace_plan(cap, 1, kWorkspaceGranuleBytes).ok, "granule past capacity rejected");
    }

    // Non-shareable overlap and forbidden shared owner pairs.
    {
        WorkspaceRegion ns[] = {
            {WorkspaceOwner::Gdn, "g", 0, 1 << 20, 0, 1, false, false, -1},
            {WorkspaceOwner::Gdn, "g2", 512, 1 << 20, 0, 1, false, false, -1},
        };
        check(!validate_workspace_plan(ns, 2, 8 << 20).ok, "non-shareable overlap rejected");
        const WorkspaceOwner forbidden[][2] = {
            {WorkspaceOwner::Gdn, WorkspaceOwner::Qsa},
            {WorkspaceOwner::Qsa, WorkspaceOwner::Moe},
            {WorkspaceOwner::Ple, WorkspaceOwner::Moe},
        };
        for (const auto& pair : forbidden) {
            WorkspaceRegion p[] = {
                {pair[0], "a", 0, 1 << 20, 0, 1, true, false, -1},
                {pair[1], "b", 0, 1 << 20, 0, 1, true, false, -1},
            };
            const auto r = validate_workspace_plan(p, 2, 8 << 20);
            check(!r.ok && std::strcmp(r.reason, "forbidden_shared_owners") == 0, "forbidden pair rejected");
        }
        // Shareable compatible owners with disjoint lifetimes can reuse the same bytes.
        WorkspaceRegion reuse[] = {
            {WorkspaceOwner::Gdn, "g", 0, 1 << 20, 0, 0, true, false, -1},
            {WorkspaceOwner::Moe, "m", 0, 1 << 20, 1, 1, true, false, -1},
        };
        check(validate_workspace_plan(reuse, 2, 8 << 20).ok, "disjoint shareable reuse allowed");
    }

    // Async PLE transfer: next chunk may not overlap before the completion event.
    {
        WorkspaceRegion early[] = {
            {WorkspaceOwner::Ple, "ple", 0, 1 << 20, 0, 1, true, true, 1},
            {WorkspaceOwner::Moe, "next", 0, 1 << 20, 1, 1, true, false, -1},
        };
        const auto r = validate_workspace_plan(early, 2, 8 << 20);
        check(!r.ok && std::strcmp(r.reason, "ple_completion_event") == 0, "PLE overlap before completion rejected");
        WorkspaceRegion late[] = {
            {WorkspaceOwner::Ple, "ple", 0, 1 << 20, 0, 1, true, true, 1},
            {WorkspaceOwner::Moe, "next", 0, 1 << 20, 2, 2, true, false, -1},
        };
        check(validate_workspace_plan(late, 2, 8 << 20).ok, "PLE reuse after completion allowed");
        WorkspaceRegion bad_event[] = {
            {WorkspaceOwner::Ple, "ple", 0, 1 << 20, 0, 2, true, true, 1},
        };
        check(!validate_workspace_plan(bad_event, 1, 8 << 20).ok, "completion before lifetime end rejected");
    }

    check(!workspace_plan_guard_enabled(), "guard default OFF");
    std::puts("X10 workspace_plan_guard_test: ALL PASS");
    return 0;
}

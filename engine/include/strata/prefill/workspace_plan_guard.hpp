// X10 (upstream v0.2.45 workspace_plan.hpp): CPU-side placement, lifetime and
// overflow guard for the prefill GDN / QSA / PLE / MoE workspaces.  Pure policy,
// default OFF via STRATA_PF_WORKSPACE_GUARD=1; no GPU, no deletions.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::prefill {

constexpr uint64_t kWorkspaceAlignBytes = 256;
constexpr uint64_t kWorkspaceGranuleBytes = 2ULL << 20;  // cudaMalloc's 2 MiB page granule

/** Function-local once read: opt-in guard, zero behavior change when unset. */
inline bool workspace_plan_guard_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_PF_WORKSPACE_GUARD");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

enum class WorkspaceOwner : std::uint8_t { Gdn, Qsa, Ple, Moe, Other };

struct WorkspaceRegion {
    WorkspaceOwner owner = WorkspaceOwner::Other;
    const char* name = "";
    uint64_t offset = 0;
    uint64_t size = 0;
    int start_stage = 0;        // first chunk/stage that reads or writes the region
    int end_stage = 0;          // last chunk/stage that still needs it
    bool shareable = false;     // eligible for reuse with disjoint lifetimes / compatible owners
    bool ple_transfer = false;  // an async PLE transfer owns this region until completion_stage
    int completion_stage = -1;  // completion event stage; -1 when no async transfer
};

struct CheckedTake {
    bool ok = false;
    uint64_t bytes = 0;         // aligned bytes
    uint64_t rounded = 0;       // granule-rounded bytes (0 when granule == 0)
    uint64_t next_used = 0;
    uint64_t failed_bytes = 0;
};

/** Checked count * sizeof(T), 256 B alignment, optional 2 MiB granule, cap and add overflow. */
inline CheckedTake checked_take_bytes(uint64_t count, uint64_t elem_size, uint64_t used,
                                      uint64_t cap, uint64_t granule,
                                      uint64_t align = kWorkspaceAlignBytes) noexcept {
    CheckedTake out;
    constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
    const uint64_t align_mask = align > 0 ? align - 1 : 0;
    if (count == 0 || elem_size == 0) {
        out.ok = true;
        out.next_used = used;
        return out;
    }
    if (align > 1 && (align & align_mask) != 0) { out.failed_bytes = kMax; return out; }
    const uint64_t limit = kMax - align_mask;
    if (count > limit / elem_size) { out.failed_bytes = kMax; return out; }
    uint64_t bytes = count * elem_size;
    if (align > 1) bytes = (bytes + align_mask) & ~align_mask;
    uint64_t rounded = bytes;
    if (granule > 0) {
        const uint64_t gmask = granule - 1;
        if (bytes > kMax - gmask) { out.failed_bytes = bytes; return out; }
        rounded = ((bytes + gmask) / granule) * granule;
    }
    if (used > kMax - rounded || rounded > cap || used > cap - rounded) {
        out.failed_bytes = rounded;
        return out;
    }
    out.ok = true;
    out.bytes = bytes;
    out.rounded = rounded;
    out.next_used = used + rounded;
    return out;
}

struct PlanCheck {
    bool ok = true;
    const char* reason = "ok";
    std::size_t index = 0;
    std::size_t other = 0;
    uint64_t rounded_total = 0;
};

inline bool regions_overlap(const WorkspaceRegion& a, uint64_t a_end,
                            const WorkspaceRegion& b, uint64_t b_end) noexcept {
    return a.offset < b_end && b.offset < a_end &&
           a.start_stage <= b.end_stage && b.start_stage <= a.end_stage;
}

inline bool forbidden_shared_owners(WorkspaceOwner a, WorkspaceOwner b) noexcept {
    if (a == b) return false;
    const auto pair = [](WorkspaceOwner x, WorkspaceOwner y) {
        return (x == WorkspaceOwner::Gdn && y == WorkspaceOwner::Qsa) ||
               (x == WorkspaceOwner::Qsa && y == WorkspaceOwner::Moe) ||
               (x == WorkspaceOwner::Ple && y == WorkspaceOwner::Moe);
    };
    return pair(a, b) || pair(b, a);
}

/**
 * Validate offsets, sizes, 2 MiB rounding, lifetimes and sharing of a workspace
 * plan.  Rejects zero-length regions, overflow, out-of-capacity placements,
 * forbidden same-lifetime owner pairs, and any overlap with an async PLE
 * transfer before its completion event.
 */
inline PlanCheck validate_workspace_plan(const WorkspaceRegion* regions, std::size_t count,
                                         uint64_t capacity,
                                         uint64_t granule = kWorkspaceGranuleBytes) noexcept {
    PlanCheck out;
    constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
    if (regions == nullptr && count > 0) { out.ok = false; out.reason = "null_plan"; return out; }
    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = regions[i];
        if (r.size == 0) { out.ok = false; out.reason = "zero_length"; out.index = i; return out; }
        if (r.start_stage > r.end_stage) { out.ok = false; out.reason = "bad_lifetime"; out.index = i; return out; }
        if (r.ple_transfer && r.completion_stage < r.end_stage) {
            out.ok = false; out.reason = "ple_event_before_end"; out.index = i; return out;
        }
        const auto chk = checked_take_bytes(r.size, 1, r.offset, capacity, granule, 1);
        if (!chk.ok || chk.next_used > capacity) {
            out.ok = false; out.reason = "overflow_or_capacity"; out.index = i; return out;
        }
        const uint64_t end = chk.next_used;
        if (end > kMax || r.offset >= end) { out.ok = false; out.reason = "bad_range"; out.index = i; return out; }
        if (chk.rounded > kMax - out.rounded_total) {
            out.ok = false; out.reason = "total_overflow"; out.index = i; return out;
        }
        out.rounded_total += chk.rounded;
        for (std::size_t j = 0; j < i; ++j) {
            const auto& q = regions[j];
            const auto qc = checked_take_bytes(q.size, 1, q.offset, capacity, granule, 1);
            const uint64_t q_end = qc.next_used;
            if (!regions_overlap(r, end, q, q_end)) continue;
            const bool ple_pending = (r.ple_transfer && r.completion_stage >= q.start_stage) ||
                                     (q.ple_transfer && q.completion_stage >= r.start_stage);
            if (ple_pending) {
                out.ok = false; out.reason = "ple_completion_event"; out.index = i; out.other = j; return out;
            }
            if (!r.shareable || !q.shareable) {
                out.ok = false; out.reason = "overlap_not_shareable"; out.index = i; out.other = j; return out;
            }
            if (forbidden_shared_owners(r.owner, q.owner)) {
                out.ok = false; out.reason = "forbidden_shared_owners"; out.index = i; out.other = j; return out;
            }
        }
    }
    return out;
}

}  // namespace strata::prefill

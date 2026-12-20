// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/vision_loan.hpp
//
// Pure host-only C++17 planning, state machine, VRAM loan accounting, and
// RX 7800 XT (16 GiB VRAM, gfx1101) budget guards for Dynamic Vision Loan.
//
// Ported from XeStrata (commits 639d812, 48dc8b7, a257b0f) and adapted for
// AMD Radeon RX 7800 XT (gfx1101) with strict 0-SSD refill invariant,
// 512 MiB safety margin, and opt-in default-OFF activation.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

#ifndef STRATA_CORE_ADD_SAT_U64_DEFINED
#define STRATA_CORE_ADD_SAT_U64_DEFINED
inline constexpr uint64_t add_sat_u64(uint64_t a, uint64_t b) noexcept {
    const uint64_t max_u64 = (std::numeric_limits<uint64_t>::max)();
    return (b > max_u64 - a) ? max_u64 : (a + b);
}
#endif

// ============================================================================
// RX 7800 XT (16 GiB VRAM, gfx1101) Budget Constants & Helpers
// ============================================================================

inline constexpr uint64_t kVisionLoanMiB = 1024ULL * 1024ULL;

/// Physical VRAM and OS-specific safe caps for AMD Radeon RX 7800 XT (gfx1101).
inline constexpr uint64_t kRx7800XtPhysicalVramMiB = 16384ULL;    // 16.00 GiB physical GDDR6
inline constexpr uint64_t kRx7800XtLinuxHeadlessCapMiB = 15872ULL; // 15.50 GiB Linux ROCm headless
inline constexpr uint64_t kRx7800XtLinuxDisplayCapMiB = 15360ULL;  // 15.00 GiB Linux ROCm display
inline constexpr uint64_t kRx7800XtWin11WddmCapMiB = 14848ULL;     // 14.50 GiB Windows 11 WDDM Safe HIP Cap

/// Mandatory 512 MiB safety margin reserved below the active profile cap.
inline constexpr uint64_t kRx7800XtVisionLoanSafetyMarginMiB = 512ULL;

/// Opt-in environment variable (default OFF: only exact "1" enables).
inline constexpr const char* kVisionLoanEnvVar = "STRATA_DYNAMIC_VISION_LOAN";

enum class Rx7800XtVramProfile : uint8_t {
    Win11Wddm = 0,     // 14848 MiB cap
    LinuxDisplay = 1,  // 15360 MiB cap
    LinuxHeadless = 2, // 15872 MiB cap
};

/// Returns the profile's raw VRAM cap in MiB (14848 / 15360 / 15872).
inline constexpr uint64_t rx7800xt_profile_cap_mib(Rx7800XtVramProfile profile) noexcept {
    switch (profile) {
        case Rx7800XtVramProfile::Win11Wddm:
            return kRx7800XtWin11WddmCapMiB;
        case Rx7800XtVramProfile::LinuxDisplay:
            return kRx7800XtLinuxDisplayCapMiB;
        case Rx7800XtVramProfile::LinuxHeadless:
            return kRx7800XtLinuxHeadlessCapMiB;
    }
    return kRx7800XtWin11WddmCapMiB;
}

/// Returns the effective usable VRAM ceiling in MiB after subtracting `safety_margin_mib` (default 512 MiB).
inline constexpr uint64_t rx7800xt_effective_budget_mib(
    Rx7800XtVramProfile profile,
    uint64_t safety_margin_mib = kRx7800XtVisionLoanSafetyMarginMiB) noexcept {
    const uint64_t cap = rx7800xt_profile_cap_mib(profile);
    return (safety_margin_mib >= cap) ? 0ULL : (cap - safety_margin_mib);
}

/// Returns the effective usable VRAM ceiling in bytes after subtracting `safety_margin_mib` (default 512 MiB).
inline constexpr uint64_t rx7800xt_effective_budget_bytes(
    Rx7800XtVramProfile profile,
    uint64_t safety_margin_mib = kRx7800XtVisionLoanSafetyMarginMiB) noexcept {
    return rx7800xt_effective_budget_mib(profile, safety_margin_mib) * kVisionLoanMiB;
}

/// Overflow-safe check that `resident_vram_bytes + extra_alloc_bytes` stays within the RX 7800 XT effective budget.
inline constexpr bool rx7800xt_vram_within_budget(
    Rx7800XtVramProfile profile,
    uint64_t resident_vram_bytes,
    uint64_t extra_alloc_bytes = 0ULL,
    uint64_t safety_margin_mib = kRx7800XtVisionLoanSafetyMarginMiB) noexcept {
    const uint64_t ceiling = rx7800xt_effective_budget_bytes(profile, safety_margin_mib);
    if (resident_vram_bytes > ceiling) return false;
    return extra_alloc_bytes <= (ceiling - resident_vram_bytes);
}

/// Strict opt-in environment flag check (default OFF: ONLY exact "1" enables).
inline bool vision_loan_enabled_from_env(const char* env_name = kVisionLoanEnvVar) noexcept {
    if (env_name == nullptr || env_name[0] == '\0') return false;
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv(env_name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

// ============================================================================
// XeStrata Core Pure Planning & 0-SSD Safety Floor Primitives
// ============================================================================

/// Lowest cache slot in `[0, live)` from which every slot `[floor, live)` is either empty or holds an expert with a
/// RAM copy (`in_ram[i] != 0`) so refill restores it from RAM without SSD reads or data loss.
/// Only rows `[row0, row1)` of `slot_of` and `in_ram` are inspected (for layer splits where each card owns a slice of
/// layers and its own cache slot numbering).  An empty `in_ram` means every expert is RAM-backed (floor = 0).
inline int64_t image_lend_floor_rows(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram,
                                     int64_t live, size_t row0, size_t row1) {
    int64_t floor = 0;
    if (live <= 0 || in_ram.empty()) return floor;
    const size_t end = (std::min)(row1, slot_of.size());
    for (size_t i = row0; i < end; ++i) {
        const int64_t s = slot_of[i];
        if (s < 0 || s >= live) continue;
        if (i >= in_ram.size() || in_ram[i] == 0) floor = (std::max<int64_t>)(floor, s + 1);
    }
    return (std::min)(floor, live);
}

/// Whole-table form of `image_lend_floor_rows`.
inline int64_t image_lend_floor(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram,
                                int64_t live) {
    return image_lend_floor_rows(slot_of, in_ram, live, 0, slot_of.size());
}

/// Verifies the 0-SSD invariant for borrowing `[first_slot, live)` across rows `[row0, row1)`:
/// every occupied slot in `[first_slot, live)` must have a RAM copy (`in_ram[i] != 0`).
inline bool verify_zero_ssd_loan_range(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram,
                                       int64_t live, int64_t first_slot, size_t row0, size_t row1) {
    if (live <= 0 || first_slot < 0 || first_slot >= live) return false;
    return first_slot >= image_lend_floor_rows(slot_of, in_ram, live, row0, row1);
}

/// Whole-table form of `verify_zero_ssd_loan_range`.
inline bool verify_zero_ssd_loan_range(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram,
                                       int64_t live, int64_t first_slot) {
    return verify_zero_ssd_loan_range(slot_of, in_ram, live, first_slot, 0, slot_of.size());
}

/// Placement of one contiguous tensor/chunk block inside a list of borrowed device spans.
struct ArenaBlockPlacement {
    size_t span_index = 0;
    uint64_t offset = 0;
};

/// Packs `block_sizes` (in order, each rounded up to `align` bytes) into `spans` (each `(ptr, bytes)`) without
/// splitting any block across a piece boundary.  Returns false if any block cannot fit in any span.
inline bool pack_arena_blocks(const std::vector<std::pair<uint8_t*, uint64_t>>& spans,
                              const std::vector<uint64_t>& block_sizes,
                              std::vector<ArenaBlockPlacement>& placements, uint64_t align = 256) {
    placements.clear();
    placements.reserve(block_sizes.size());
    if (align == 0) align = 1;
    auto round_up = [align](uint64_t v) -> uint64_t {
        if (v == 0) return 0;
        const uint64_t rem = v % align;
        if (rem == 0) return v;
        const uint64_t add = align - rem;
        if (v > (std::numeric_limits<uint64_t>::max)() - add) return (std::numeric_limits<uint64_t>::max)();
        return v + add;
    };
    std::vector<uint64_t> cursors(spans.size(), 0);
    for (const uint64_t raw_bytes : block_sizes) {
        if (raw_bytes == 0) {
            placements.push_back({0, 0});
            continue;
        }
        const uint64_t need = round_up(raw_bytes);
        if (need == (std::numeric_limits<uint64_t>::max)() && raw_bytes != need) {
            placements.clear();
            return false;
        }
        bool placed = false;
        for (size_t s = 0; s < spans.size(); ++s) {
            if (spans[s].first == nullptr) continue;
            const uint64_t at = round_up(cursors[s]);
            if (at <= spans[s].second && need <= spans[s].second - at) {
                placements.push_back({s, at});
                cursors[s] = at + need;
                placed = true;
                break;
            }
        }
        if (!placed) {
            placements.clear();
            return false;
        }
    }
    return true;
}

/// Finds the highest `first_slot` in `[lend_floor, live_slots)` (borrowing the minimum tail slots) whose device spans
/// from `collect_spans(first_slot, spans)` can pack every block in `block_sizes`.
/// Returns `-1` (leaving `out_spans` empty) when even `[lend_floor, live_slots)` cannot fit all blocks.
template <class CollectSpans>
inline int64_t plan_vision_loan_slots(int64_t live_slots, int64_t lend_floor, CollectSpans&& collect_spans,
                                      const std::vector<uint64_t>& block_sizes,
                                      std::vector<std::pair<uint8_t*, uint64_t>>& out_spans, uint64_t align = 256) {
    out_spans.clear();
    if (live_slots <= 0 || lend_floor < 0 || lend_floor >= live_slots || block_sizes.empty()) return -1;
    std::vector<std::pair<uint8_t*, uint64_t>> spans;
    std::vector<ArenaBlockPlacement> placements;
    // Verify the full lendable range [lend_floor, live_slots) first so failure is O(1).
    collect_spans(lend_floor, spans);
    if (!pack_arena_blocks(spans, block_sizes, placements, align)) return -1;

    // Monotonic binary search: smaller first_slot exposes monotonically more (or equal) span bytes.
    int64_t lo = lend_floor;
    int64_t hi = live_slots - 1;
    int64_t best = lend_floor;
    out_spans = std::move(spans);
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (mid == best) {
            lo = mid + 1;
            continue;
        }
        std::vector<std::pair<uint8_t*, uint64_t>> cand;
        collect_spans(mid, cand);
        if (pack_arena_blocks(cand, block_sizes, placements, align)) {
            best = mid;
            out_spans = std::move(cand);
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

// ============================================================================
// Dynamic Vision Loan State Machine & VRAM Loan Accounting
// ============================================================================

enum class VisionLoanState : uint8_t {
    Idle = 0,       // 0 VRAM held by vision encoder
    Borrowed = 1,   // Tail ExpertCache slots temporarily lent to vision encoder
    Reclaiming = 2, // Restoring evicted RAM-backed experts back into VRAM tail slots
};

enum class VisionLoanRejectReason : uint8_t {
    None = 0,
    DisabledOptInOff = 1,
    AlreadyActive = 2,
    VramBudgetExceeded = 3,
    ZeroSsdFloorRefused = 4,
    NoRoomInTailSpans = 5,
    InvalidRequest = 6,
};

struct VisionLoanConfig {
    bool enabled = false;  // Opt-in default OFF
    bool require_zero_ssd = true;
    Rx7800XtVramProfile profile = Rx7800XtVramProfile::Win11Wddm;
    uint64_t safety_margin_mib = kRx7800XtVisionLoanSafetyMarginMiB;
    uint64_t block_align = 256;
};

struct VisionLoanAccounting {
    uint64_t active_borrowed_bytes = 0;  // Must be 0 whenever state == Idle
    uint64_t peak_borrowed_bytes = 0;
    uint64_t active_packed_bytes = 0;
    uint64_t total_borrows = 0;
    uint64_t total_reclaims = 0;
    uint64_t total_rejects = 0;
    uint64_t total_ssd_reads = 0;        // Must remain 0 under 0-SSD invariant
    int64_t active_first_slot = -1;
    int64_t active_lent_slots = 0;
};

struct VisionLoanDecision {
    bool granted = false;
    VisionLoanRejectReason reject_reason = VisionLoanRejectReason::None;
    int64_t first_slot = -1;
    int64_t lent_slots = 0;
    uint64_t borrowed_span_bytes = 0;
    uint64_t packed_block_bytes = 0;
    std::vector<std::pair<uint8_t*, uint64_t>> spans;
    std::vector<ArenaBlockPlacement> placements;
};

/// Host-side state machine and VRAM loan accountant for Dynamic Vision Loan.
/// Enforces opt-in default-OFF, RX 7800 XT 16 GiB cap minus 512 MiB safety margin,
/// zero extra GPU allocation during vision borrow, and strict 0-SSD RAM-only refill.
class DynamicVisionLoanManager {
public:
    explicit DynamicVisionLoanManager(VisionLoanConfig config = {}) : config_(config) {}

    const VisionLoanConfig& config() const noexcept { return config_; }
    VisionLoanState state() const noexcept { return state_; }
    const VisionLoanAccounting& accounting() const noexcept { return acct_; }
    bool is_idle() const noexcept { return state_ == VisionLoanState::Idle; }
    bool is_borrowed() const noexcept { return state_ == VisionLoanState::Borrowed; }
    bool is_reclaiming() const noexcept { return state_ == VisionLoanState::Reclaiming; }

    /// Effective RX 7800 XT VRAM ceiling in bytes (profile cap - safety margin).
    uint64_t effective_vram_ceiling_bytes() const noexcept {
        return rx7800xt_effective_budget_bytes(config_.profile, config_.safety_margin_mib);
    }

    /// Attempts to transition `Idle -> Borrowed` by borrowing the minimum tail slots in `[floor, live_slots)`.
    /// `resident_vram_bytes` is the engine's current resident VRAM footprint (including ExpertCache).
    /// `extra_alloc_bytes` should be 0 for zero-allocation Dynamic Vision Loan.
    template <class CollectSpans>
    VisionLoanDecision request_loan(const std::vector<int32_t>& slot_of,
                                    const std::vector<uint8_t>& in_ram,
                                    int64_t live_slots,
                                    uint64_t resident_vram_bytes,
                                    const std::vector<uint64_t>& block_sizes,
                                    CollectSpans&& collect_spans,
                                    uint64_t extra_alloc_bytes = 0ULL,
                                    size_t row0 = 0,
                                    size_t row1 = (std::numeric_limits<size_t>::max)()) {
        VisionLoanDecision out;
        if (!config_.enabled) {
            out.reject_reason = VisionLoanRejectReason::DisabledOptInOff;
            ++acct_.total_rejects;
            return out;
        }
        if (state_ != VisionLoanState::Idle) {
            out.reject_reason = VisionLoanRejectReason::AlreadyActive;
            ++acct_.total_rejects;
            return out;
        }
        if (live_slots <= 0 || block_sizes.empty()) {
            out.reject_reason = VisionLoanRejectReason::InvalidRequest;
            ++acct_.total_rejects;
            return out;
        }
        if (!rx7800xt_vram_within_budget(config_.profile, resident_vram_bytes, extra_alloc_bytes,
                                         config_.safety_margin_mib)) {
            out.reject_reason = VisionLoanRejectReason::VramBudgetExceeded;
            ++acct_.total_rejects;
            return out;
        }

        const size_t eff_row1 = (std::min)(row1, slot_of.size());
        const int64_t lend_floor =
            config_.require_zero_ssd ? image_lend_floor_rows(slot_of, in_ram, live_slots, row0, eff_row1) : 0;
        if (lend_floor >= live_slots) {
            out.reject_reason = VisionLoanRejectReason::ZeroSsdFloorRefused;
            ++acct_.total_rejects;
            return out;
        }

        std::vector<std::pair<uint8_t*, uint64_t>> chosen_spans;
        const int64_t first = plan_vision_loan_slots(live_slots, lend_floor, collect_spans, block_sizes,
                                                     chosen_spans, config_.block_align);
        if (first < 0 || chosen_spans.empty()) {
            out.reject_reason = VisionLoanRejectReason::NoRoomInTailSpans;
            ++acct_.total_rejects;
            return out;
        }

        std::vector<ArenaBlockPlacement> placements;
        if (!pack_arena_blocks(chosen_spans, block_sizes, placements, config_.block_align)) {
            out.reject_reason = VisionLoanRejectReason::NoRoomInTailSpans;
            ++acct_.total_rejects;
            return out;
        }

        uint64_t span_bytes = 0;
        for (const auto& sp : chosen_spans) {
            if (sp.first == nullptr) continue;
            if (sp.second > (std::numeric_limits<uint64_t>::max)() - span_bytes) {
                out.reject_reason = VisionLoanRejectReason::VramBudgetExceeded;
                ++acct_.total_rejects;
                return out;
            }
            span_bytes += sp.second;
        }

        // Borrowed spans are a sub-range of the engine's resident ExpertCache, so they cannot exceed the budget.
        if (span_bytes > effective_vram_ceiling_bytes()) {
            out.reject_reason = VisionLoanRejectReason::VramBudgetExceeded;
            ++acct_.total_rejects;
            return out;
        }

        const uint64_t align = (config_.block_align == 0) ? 1ULL : config_.block_align;
        uint64_t packed_bytes = 0;
        for (uint64_t b : block_sizes) {
            if (b == 0) continue;
            const uint64_t rem = b % align;
            const uint64_t aligned = (rem == 0) ? b : add_sat_u64(b, align - rem);
            packed_bytes = add_sat_u64(packed_bytes, aligned);
        }

        state_ = VisionLoanState::Borrowed;
        acct_.active_borrowed_bytes = span_bytes;
        acct_.active_packed_bytes = packed_bytes;
        acct_.peak_borrowed_bytes = (std::max)(acct_.peak_borrowed_bytes, span_bytes);
        acct_.active_first_slot = first;
        acct_.active_lent_slots = live_slots - first;
        ++acct_.total_borrows;

        out.granted = true;
        out.reject_reason = VisionLoanRejectReason::None;
        out.first_slot = first;
        out.lent_slots = live_slots - first;
        out.borrowed_span_bytes = span_bytes;
        out.packed_block_bytes = packed_bytes;
        out.spans = std::move(chosen_spans);
        out.placements = std::move(placements);
        return out;
    }

    /// Transitions `Borrowed -> Reclaiming` before restoring RAM-backed experts into the lent tail slots.
    bool begin_reclaim() noexcept {
        if (state_ != VisionLoanState::Borrowed) return false;
        state_ = VisionLoanState::Reclaiming;
        return true;
    }

    /// Transitions `Reclaiming -> Idle` (or directly `Borrowed -> Idle` via `reclaim()`),
    /// returning active borrowed bytes to 0 and recording any SSD reads (must be 0 under 0-SSD invariant).
    bool finish_reclaim(uint64_t ssd_reads_observed = 0ULL) noexcept {
        if (state_ != VisionLoanState::Reclaiming) return false;
        acct_.total_ssd_reads = add_sat_u64(acct_.total_ssd_reads, ssd_reads_observed);
        acct_.active_borrowed_bytes = 0;
        acct_.active_packed_bytes = 0;
        acct_.active_first_slot = -1;
        acct_.active_lent_slots = 0;
        ++acct_.total_reclaims;
        state_ = VisionLoanState::Idle;
        return !config_.require_zero_ssd || (ssd_reads_observed == 0ULL);
    }

    /// Convenience one-step reclaim (`Borrowed -> Reclaiming -> Idle`).
    bool reclaim(uint64_t ssd_reads_observed = 0ULL) noexcept {
        if (!begin_reclaim()) return false;
        return finish_reclaim(ssd_reads_observed);
    }

private:
    VisionLoanConfig config_;
    VisionLoanState state_ = VisionLoanState::Idle;
    VisionLoanAccounting acct_;
};

}  // namespace strata::core

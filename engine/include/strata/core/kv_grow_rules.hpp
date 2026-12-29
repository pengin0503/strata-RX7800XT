// include/strata/core/kv_grow_rules.hpp - the elastic K/V (--kv-grow) once the expert cache is known.
//
// When --kv-grow is accepted at session init, every QSA pool lives in its own VMM range with physical memory for its
// first cells only (16,384 by default; layer.cpp). From then on a request may only run once its cells are mapped, so the
// K/V must be able to grow for the whole run. It grows in two ways: the expert cache gives it the chunks of slots just
// below the prompt path's loan (the experts there are given up), and when that pre-loan band reaches `floor`, it can
// retreat the prompt loan boundary upward into the tail loan region (leaving at least `min_loan_slots` for a minimum
// prompt chunk and keeping at least `floor` total mapped expert slots) before falling back to new VRAM.
// The cache can give slots only with a VMM range of its own, a residency table, an expert source to compute the given-up
// experts from, and at least one donatable slot (below `top` above `floor`, or above `top` up to `top_cap`); without one
// of those the K/V still grows, from new VRAM alone. (Before, the whole elastic K/V was switched off in that case while
// its pools stayed at their first cells, and a longer prompt wrote past them: an illegal memory access.)
#pragma once
#ifndef STRATA_CORE_KV_GROW_RULES_HPP
#define STRATA_CORE_KV_GROW_RULES_HPP

#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <cstddef>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <cstdlib>
#include <vector>

namespace strata::core {

struct KvGrowStart {
    bool on = false;          ///< the K/V grows before a request that needs more cells (the pools are elastic)
    bool from_cache = false;  ///< ... and the expert cache gives it slots; false: new VRAM only, the cache stays whole
};

struct KvGrowBand {
    int64_t lo = 0;   ///< new lower unmapped boundary (<= old lo)
    int64_t top = 0;  ///< new upper unmapped boundary (>= old top)
};

struct KvTrimRemap {
    int64_t top_lo = 0, top_hi = 0;      ///< [top_lo, top_hi) chunks to map first (restoring [top_init, top))
    int64_t front_lo = 0, front_hi = 0;  ///< [front_lo, front_hi) chunks to map second (restoring [lo, min(top, top_init)))
};

/// Upper bound on `kvg.top` when elastic K/V retreats the prompt loan boundary after `[floor, lo)` is exhausted.
/// Preserves at least `min_loan_slots` mapped tail slots for the prompt path and keeps total mapped cache slots
/// `lo_after_front + (slots - top) >= floor` (honoring `STRATA_KV_GROW_FLOOR`). Never lowers `top_init` or exceeds
/// `slots`. When `can_retreat` is false (no prompt loan or non-relayoutable `--prefill-head-alias`), returns `top_init`.
inline int64_t kv_grow_top_cap(int64_t slots, int64_t top_init, int64_t lo_after_front, int64_t floor,
                               int64_t min_loan_slots, bool can_retreat) {
    if (!can_retreat || slots <= 0) return top_init;
    const int64_t keep_loan = std::max<int64_t>(0, min_loan_slots);
    const int64_t lo_clamped = std::max<int64_t>(0, lo_after_front);
    const int64_t keep_floor = (floor > lo_clamped) ? (floor - lo_clamped) : 0;
    const int64_t tail_keep = std::max<int64_t>(keep_loan, keep_floor);
    return std::min<int64_t>(slots, std::max<int64_t>(top_init, slots - tail_keep));
}

/// `pools_elastic`: the session's pools were made elastic at init (qsa_kv_elastic()). `cache_vmm`: the expert cache
/// is one VMM range; `residency`: a residency table on the device and the host; `source`: an expert source; `top`: the
/// slot the K/V takes room below first (the startup prompt loan starts there); `floor`: the slots the cache always
/// keeps; `top_cap`: optional upper bound for retreating `top` into the prompt loan tail (< 0 defaults to `top`).
inline KvGrowStart kv_grow_start(bool pools_elastic, bool cache_vmm, bool residency, bool source, int64_t top,
                                 int64_t floor, int64_t top_cap = -1) {
    const int64_t eff_top_cap = top_cap < 0 ? top : std::max<int64_t>(top, top_cap);
    KvGrowStart s;
    s.on = pools_elastic;
    s.from_cache = pools_elastic && cache_vmm && residency && source && (top > floor || eff_top_cap > top);
    return s;
}

/// #11426: on HIP, the minimum expert-cache floor guarding elastic K/V growth (>= 25% of the initial slots, at
/// least 128, never above the lendable `top`; STRATA_KV_GROW_FLOOR still overrides in generate.cpp).
inline int64_t kv_grow_hip_floor(int64_t slots, int64_t top) {
    if (slots <= 0) return 128;
    const int64_t cap = top > 0 ? top : slots;
    return std::min<int64_t>(cap, std::max<int64_t>(128, slots / 4));
}

/// #11426: how many VMM chunks elastic K/V growth still needs from the expert cache after counting free device
/// memory above the reserve (at least 960 MiB or `reserve_mib`) plus one granule of headroom. Fresh memory is
/// used first so a full expert cache never loses hot slots while free VRAM is available.
inline int64_t kv_grow_need_from_cache(int64_t need, uint64_t free_bytes, int64_t reserve_mib, uint64_t granule) {
    if (need <= 0) return 0;
    if (granule == 0) return need;
    constexpr uint64_t kMiB = 1048576ull;
    const uint64_t reserve = static_cast<uint64_t>(std::max<int64_t>(0, reserve_mib));
    const uint64_t keep_mib = std::max<uint64_t>(reserve, 960ull);
    const uint64_t keep = keep_mib > ((std::numeric_limits<uint64_t>::max)() - granule) / kMiB
                              ? (std::numeric_limits<uint64_t>::max)()
                              : keep_mib * kMiB + granule;
    if (free_bytes <= keep) return need;
    const uint64_t fresh = (free_bytes - keep) / granule;
    if (fresh >= static_cast<uint64_t>(need)) return 0;
    return need - static_cast<int64_t>(fresh);
}

/// The cells one grow maps for a request that needs `cells`: whole steps of `step` cells, at most the context.
inline int64_t kv_grow_target(int64_t cells, int64_t step, int64_t max_context) {
    if (max_context <= 0 || cells <= 0) return 0;
    if (step <= 0) return std::min<int64_t>(max_context, cells);
    const int64_t q = (cells - 1) / step;
    if (q >= max_context / step) return max_context;
    return std::min<int64_t>(max_context, (q + 1) * step);
}

/// Whether `kvg_trim` should move a tail slot's current occupant back into a reclaimed front slot (`m.src`):
/// only when the tail slot is strictly larger than the front slot (`dst_room > src_room`, avoiding wasted D2D
/// copies on uniform-layer models and preventing capacity downgrades across repeated grow/trim cycles) and the
/// current occupant's blob fits inside the reclaimed front slot. (Ported from upstream #8212.)
inline bool kv_trim_should_undo_move(uint64_t src_room, uint64_t dst_room, uint64_t occupant_blob_bytes) {
    return dst_room > src_room && occupant_blob_bytes > 0 && occupant_blob_bytes <= src_room;
}

/// Candidate resident in the loan tail for `kvg_ensure` relocation (ported from upstream #8399).
struct KvColdCandidate {
    float heat = 0.0f;
    int32_t expert = -1;
    int32_t slot = -1;
    uint64_t slot_room = 0;
};

/// Pick the coldest candidate in `cold` (sorted hottest-first, so `cold[n - 1]` is coldest) that is strictly colder
/// than `moving_heat` and has `slot_room >= need_bytes`. Scanning past smaller-layer tail slots avoids head-of-line
/// blocking on heterogeneous packs where a single small `cold.back()` cork would otherwise evict hotter large-layer
/// experts directly to RAM. Breaks exact-heat ties toward the tightest fitting slot. Returns `-1` if none fits.
inline int64_t kv_ensure_pick_cold_victim(const KvColdCandidate* cold, size_t n, float moving_heat,
                                          uint64_t need_bytes) {
    if (cold == nullptr || n == 0 || need_bytes == 0) return -1;
    int64_t best = -1;
    for (size_t k = n; k-- > 0;) {
        if (!(cold[k].heat < moving_heat)) break;   // sorted hottest-first; NaN-safe
        if (best >= 0 && cold[k].heat > cold[(size_t) best].heat) break;
        if (cold[k].slot_room >= need_bytes) {
            if (best < 0 || cold[k].slot_room < cold[(size_t) best].slot_room) best = (int64_t) k;
        }
    }
    return best;
}

/// During growth the device is quiescent: only the lower edge of the
/// donation band moves, and mappings stay fixed until after relocation.
/// Probe each newly covered whole chunk once, including previously vacant
/// slots and holes; never count either shared boundary chunk.
template <typename Offset, typename Mapped>
inline int64_t kv_grow_donation_lo(int64_t lo, int64_t top, int64_t floor, int64_t missing, uint64_t gran,
                                   Offset offset, Mapped mapped) {
    if (!gran || missing <= 0 || lo <= floor) return lo;
    uint64_t c = offset(top) / gran;
    while (lo > floor) {
        const uint64_t begin = offset(lo);
        const uint64_t first = begin / gran + (begin % gran != 0);
        while (c > first)
            if (mapped(--c) && --missing == 0) return lo;
        --lo;
    }
    return lo;
}

/// Reclaim only a contiguous prefix of completely mapped slots. A mixed
/// layout can put many consecutive slots in the same physical chunk.
template <typename Offset, typename Mapped>
inline int64_t kv_trim_reclaim_end(int64_t lo, int64_t top, uint64_t gran, Offset offset, Mapped mapped) {
    if (!gran || lo >= top) return lo;
    uint64_t c = offset(lo) / gran;
    while (lo < top) {
        const uint64_t end = offset(lo + 1);
        const uint64_t past = end / gran + (end % gran != 0);
        while (c < past)
            if (!mapped(c++)) return lo;
        ++lo;
    }
    return lo;
}

/// Plans the contiguous unmapped slot band `[lo, top)` for one `kvg_ensure` growth step:
/// 1. Lowers `lo` toward `floor` first so short/medium growth leaves the startup prompt loan region untouched.
/// 2. Only when `[floor, lo)` is exhausted and `spare_chunks + freeable_chunks(lo, top) < need_chunks`, advances
///    `top` up to `kv_grow_top_cap(slots, top, lo, floor, min_loan_slots, can_retreat)`.
/// 3. Tightens `top` then `lo` back to the narrowest band achieving the same `freeable_chunks`, avoiding vacating
///    unaligned boundary slots (or shrinking the prompt loan) for zero additional freed VMM chunks.
template <typename FreeableFn>
inline KvGrowBand kv_grow_plan_band(int64_t lo, int64_t top, int64_t slots, int64_t floor, int64_t min_loan_slots,
                                    bool can_retreat, int64_t need_chunks, int64_t spare_chunks,
                                    FreeableFn&& freeable_chunks) {
    KvGrowBand b{lo, top};
    const int64_t missing = (need_chunks > spare_chunks) ? (need_chunks - spare_chunks) : 0;
    while (freeable_chunks(b.lo, b.top) < missing && b.lo > floor) --b.lo;
    const int64_t top_cap = kv_grow_top_cap(slots, top, b.lo, floor, min_loan_slots, can_retreat);
    while (freeable_chunks(b.lo, b.top) < missing && b.top < top_cap) ++b.top;
    const int64_t gained = freeable_chunks(b.lo, b.top);
    while (b.top > top && freeable_chunks(b.lo, b.top - 1) == gained) --b.top;
    while (b.lo < lo && freeable_chunks(b.lo + 1, b.top) == gained) ++b.lo;
    return b;
}

/// Lowest cache slot a prompt loan may start at while elastic K/V holds unmapped VMM chunks in `[kv_lo, kv_top)`.
inline int64_t kv_lend_min_first(int64_t lend_keep, bool kv_active_on_cache, int64_t kv_lo, int64_t kv_top) {
    if (kv_active_on_cache && kv_lo < kv_top) return std::max<int64_t>(lend_keep, kv_top);
    return lend_keep;
}

/// Largest 256-token-aligned chunk `<= want` (down to `min_chunk`) whose prompt loan fits inside `avail_slots`
/// (`1 <= slots_for(c) <= avail_slots`). Scans linearly on the 256-token grid because ring sizing around
/// `g_ring_small_max` (#2090) makes `slots_for(c)` non-monotonic. Returns 0 when no chunk fits.
template <typename SlotsFn>
inline int64_t kv_lend_fit_chunk(int64_t want, int64_t avail_slots, SlotsFn&& slots_for, int64_t min_chunk = 256) {
    if (want <= 0 || avail_slots <= 0) return 0;
    const int64_t k0 = slots_for(want);
    if (k0 > 0 && k0 <= avail_slots) return want;
    constexpr int64_t kStep = 256;
    const int64_t floor_c = std::max<int64_t>(1, min_chunk);
    for (int64_t c = ((want - 1) / kStep) * kStep; c >= floor_c; c -= kStep) {
        const int64_t k = slots_for(c);
        if (k > 0 && k <= avail_slots) return c;
    }
    if (floor_c % kStep != 0 && floor_c < want) {
        const int64_t k = slots_for(floor_c);
        if (k > 0 && k <= avail_slots) return floor_c;
    }
    return 0;
}

/// Plans two-phase chunk remapping for `kvg_trim` given `spare_chunks` freed VMM chunks inside `[c0, c1)`:
/// Phase 1 maps from `c1 - 1` downward toward `max(c0, c_init)` so any retreated prompt-loan tail recovers first;
/// Phase 2 maps any leftover spare chunks from `c0` upward toward `max(c0, c_init)` (or `c1` when `!top_retreated`).
template <typename MappedFn>
inline KvTrimRemap kv_grow_trim_plan(int64_t c0, int64_t c1, int64_t c_init, bool top_retreated, int64_t spare_chunks,
                                     MappedFn&& is_mapped) {
    KvTrimRemap out;
    if (c1 <= c0 || spare_chunks <= 0) return out;
    int64_t rem = spare_chunks;
    const int64_t split = top_retreated ? std::min<int64_t>(c1, std::max<int64_t>(c0, c_init)) : c1;
    if (top_retreated && split < c1 && rem > 0) {
        int64_t cbegin = c1;
        for (int64_t c = c1 - 1; c >= split && rem > 0; --c) {
            if (!is_mapped(c)) {
                cbegin = c;
                --rem;
            }
        }
        if (cbegin < c1) {
            out.top_lo = cbegin;
            out.top_hi = c1;
        }
    }
    if (rem > 0 && c0 < split) {
        int64_t cend = c0;
        for (int64_t c = c0; c < split && rem > 0; ++c) {
            if (!is_mapped(c)) {
                cend = c + 1;
                --rem;
            }
        }
        if (cend > c0) {
            out.front_lo = c0;
            out.front_hi = cend;
        }
    }
    return out;
}

/// Advances `lo` upward and retreats `top` downward across newly mapped slots after `kvg_trim` chunk remapping.
/// Guarantees `lo <= top`, never lets `lo` cross `top_init`, and never lets `top` cross `max(top_init, lo)`,
/// preventing band inversion and duplicate slot refills when sub-granularity (< 2 MiB) slots share an unaligned
/// left boundary chunk that remained mapped across a partial trim.
template <typename SlotMappedFn>
inline KvGrowBand kv_grow_trim_bounds(int64_t lo, int64_t top, int64_t top_init, SlotMappedFn&& slot_mapped) {
    KvGrowBand b{lo, top};
    while (b.top > top_init && b.top > b.lo && slot_mapped(b.top - 1)) --b.top;
    const int64_t lo_cap = std::min<int64_t>(b.top, top_init);
    while (b.lo < lo_cap && slot_mapped(b.lo)) ++b.lo;
    return b;
}

// ---- Opt-in default-OFF elastic K/V planning rules (PR #8212 + issue #1128, ΔKLD = 0.0 when off) ----

/// Parses an integer opt-in environment variable string: unset, empty, or "0" is OFF (false); non-zero is ON.
inline bool kv_grow_parse_env_flag(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || errno == ERANGE) return false;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    return *end == '\0' && parsed != 0;
}

/// Opt-in gate for PR #8212 heterogeneous `kvg_trim` refill + elastic adaptive tier arming (default OFF).
inline bool kv_grow_refill_hetero_enabled() {
    return kv_grow_parse_env_flag(strata::common::default_env_lookup("STRATA_KV_GROW_REFILL_HETERO"));
}

/// Opt-in gate for issue #1128 parked-conversation K/V hold during `kvg_trim` (default OFF).
inline bool kv_grow_hold_enabled() {
    return kv_grow_parse_env_flag(strata::common::default_env_lookup("STRATA_KV_GROW_HOLD"));
}

struct KvGrowOptInConfig {
    bool refill_hetero = false;  ///< STRATA_KV_GROW_REFILL_HETERO=1 (PR #8212): default OFF (ΔKLD = 0.0)
    bool hold = false;           ///< STRATA_KV_GROW_HOLD=1 (issue #1128): default OFF (ΔKLD = 0.0)
};

inline KvGrowOptInConfig kv_grow_opt_in_from_env() {
    return {kv_grow_refill_hetero_enabled(), kv_grow_hold_enabled()};
}

struct KvTrimTargetDecision {
    int64_t want_cells = 0;    ///< effective cell demand after optional STRATA_KV_GROW_HOLD
    int64_t target_cells = 0;  ///< step-aligned target K/V cells
    bool should_trim = false;  ///< true iff current_cells >= target_cells + 2 * step && kv_lo < kv_top
};

/// Plans the target cell count and trim eligibility for `kvg_trim` (issue #1128, commit 56ae98d).
/// When `hold_enabled` is false (default OFF), ignores `longest_parked_tokens` and trims to `req_cells` alone.
/// When `hold_enabled` is true (`STRATA_KV_GROW_HOLD=1`) and `longest_parked_tokens > 0`, holds at least
/// `longest_parked_tokens + max(0, hold_pad)` cells so interleaved short requests do not shrink the K/V and
/// force full re-reads or expert thrashing when the parked long conversation resumes.
/// Only triggers a trim when `current_cells >= target_cells + 2 * step` and `kv_lo < kv_top`.
inline KvTrimTargetDecision kv_grow_trim_target(int64_t req_cells, int64_t current_cells, int64_t step,
                                                int64_t kv_lo, int64_t kv_top, bool hold_enabled,
                                                int64_t longest_parked_tokens = 0, int64_t hold_pad = 256,
                                                int64_t max_context = 0) {
    KvTrimTargetDecision d;
    if (step <= 0) {
        d.target_cells = current_cells;
        return d;
    }
    const int64_t base = std::max<int64_t>(0, req_cells);
    const int64_t pad = std::max<int64_t>(0, hold_pad);
    constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    const int64_t hold_cells = (hold_enabled && longest_parked_tokens > 0)
        ? ((longest_parked_tokens > kMaxI64 - pad) ? kMaxI64 : (longest_parked_tokens + pad))
        : 0;
    d.want_cells = std::max<int64_t>(base, hold_cells);
    int64_t target = step;
    if (d.want_cells > 0) {
        const int64_t q = (d.want_cells - 1) / step;
        target = (q >= kMaxI64 / step) ? kMaxI64 : ((q + 1) * step);
        if (target < step) target = step;
    }
    if (max_context > 0) target = std::min<int64_t>(max_context, target);
    d.target_cells = target;
    d.should_trim = (current_cells >= target && step <= kMaxI64 / 2 && (current_cells - target) >= 2 * step) && (kv_lo < kv_top);
    return d;
}

/// Recorded `kvg_ensure` expert relocation from a front slot into a tail slot (upstream PR #8212).
struct KvGrowMove {
    int32_t expert = -1;  ///< expert index moved from `src` to `dst`
    int32_t src = -1;     ///< original front slot in `[kvg.lo, kvg.top)`
    int32_t dst = -1;     ///< destination tail slot `>= kvg.top`
};

/// Planned H2D refill assignment in `kvg_trim` (upstream PR #8212).
struct KvTrimRefillAssign {
    int32_t expert = -1;  ///< non-resident profile expert to copy H2D
    int32_t slot = -1;    ///< target slot (reclaimed front/tail slot or reopened larger tail slot)
};

/// Complete move-undo (D2D) and profile refill (H2D) plan for one `kvg_trim` step (upstream PR #8212).
struct KvTrimRefillPlan {
    std::vector<KvGrowMove> undo_moves;     ///< D2D restores: copy live occupant `expert` from `dst` -> `src`
    std::vector<KvGrowMove> kept_moves;     ///< remaining un-reclaimed moves retained for subsequent trims
    std::vector<int32_t> refill_slots;      ///< slots scheduled for H2D refill (ascending room when hetero ON)
    std::vector<KvTrimRefillAssign> fills;  ///< ordered H2D refill assignments (`expert` -> `slot`)
};

struct KvAllBlobsAvailable {
    constexpr bool operator()(int32_t) const { return true; }
};

/// Plans move-undo (D2D) and profile refill (H2D) for `kvg_trim` (upstream PR #8212).
/// - When `hetero_enabled` is false (default OFF, `STRATA_KV_GROW_REFILL_HETERO=0`): preserves exact legacy
///   behavior (`undo_moves` empty, `kept_moves` unchanged, raw slot-index order with monotonic `profile` cursor).
/// - When `hetero_enabled` is true (`STRATA_KV_GROW_REFILL_HETERO=1`):
///   1. Reverse-scans `moves`; for any move whose `src` is in `[lo0, lo1)`, inspects the live occupant of `dst`
///      (handling both untouched `kvg_ensure` moves and adaptive-tier same-layer replacements) via
///      `kv_trim_should_undo_move(...)`. Strictly larger tail slots (`dst_room > src_room`) whose occupant fits
///      `src_room` are restored D2D to `src`, reopening `dst` for larger evicted upper-layer experts.
///   2. Collects unused reclaimed front slots in `[lo0, lo1)`, optional retreated tail slots in `[top1, top0)`,
///      and reopened `undo_moves[i].dst` slots, then stable-sorts them by ascending `slot_room(s)`.
///   3. Matches each slot against `profile` using a `queued` bitmap (instead of a monotonic `pi` cursor),
///      eliminating head-of-line refill stalls on heterogeneous-layer GGUFs.
template <typename SlotRoomFn, typename BlobBytesFn, typename AvailableFn = KvAllBlobsAvailable>
inline KvTrimRefillPlan kv_trim_plan_refill(int64_t lo0, int64_t lo1, int64_t kv_top, int64_t total_slots,
                                            const std::vector<KvGrowMove>& moves,
                                            const std::vector<int32_t>& host_res,
                                            const std::vector<int32_t>& profile,
                                            SlotRoomFn&& slot_room,
                                            BlobBytesFn&& expert_blob_bytes,
                                            bool hetero_enabled,
                                            int64_t top1 = 0,
                                            int64_t top0 = 0,
                                            AvailableFn available = {}) {
    KvTrimRefillPlan plan;
    if (total_slots <= 0) {
        plan.kept_moves = moves;
        return plan;
    }
    const int64_t f0 = std::clamp<int64_t>(lo0, 0, total_slots);
    const int64_t f1 = std::min<int64_t>(total_slots, std::max<int64_t>(f0, lo1));
    const int64_t t1 = std::clamp<int64_t>(top1, f1, total_slots);
    const int64_t t0 = std::min<int64_t>(total_slots, std::max<int64_t>(t1, top0));

    if (f0 == f1 && t0 == t1) {
        plan.kept_moves = moves;
        return plan;
    }

    if (!hetero_enabled) {
        plan.kept_moves = moves;
        plan.refill_slots.reserve((size_t) ((f1 - f0) + (t0 - t1)));
        for (int64_t s = f0; s < f1; ++s) plan.refill_slots.push_back((int32_t) s);
        for (int64_t s = t1; s < t0; ++s) plan.refill_slots.push_back((int32_t) s);
        size_t pi = 0;
        for (const int32_t s : plan.refill_slots) {
            if (pi == profile.size()) break;
            const uint64_t room = slot_room(s);
            for (; pi < profile.size(); ++pi) {
                const int32_t exp = profile[pi];
                if (exp < 0 || (size_t) exp >= host_res.size() || host_res[(size_t) exp] >= 0) continue;
                const uint64_t bytes = expert_blob_bytes(exp);
                if (bytes == 0 || bytes > room || !available(exp)) continue;
                plan.fills.push_back({exp, s});
                ++pi;
                break;
            }
        }
        return plan;
    }

    std::vector<int32_t> slot_owner;
    if (!moves.empty()) {
        slot_owner.assign((size_t) total_slots, -1);
        for (size_t i = 0; i < host_res.size(); ++i) {
            const int32_t sl = host_res[i];
            if (sl >= 0 && (int64_t) sl < total_slots) slot_owner[(size_t) sl] = (int32_t) i;
        }
    }

    std::vector<uint8_t> src_taken((size_t) (f1 - f0), 0);
    std::vector<uint8_t> dst_freed((size_t) total_slots, 0);
    plan.kept_moves.reserve(moves.size());
    for (size_t k = moves.size(); k-- > 0;) {
        const KvGrowMove& m = moves[k];
        if (m.src >= f0 && m.src < f1) {
            if (!src_taken[(size_t) (m.src - f0)] && m.dst >= 0 && m.dst >= kv_top && m.dst < total_slots &&
                !dst_freed[(size_t) m.dst]) {
                const int32_t cur = slot_owner[(size_t) m.dst];
                if (cur >= 0) {
                    const uint64_t src_room = slot_room(m.src);
                    const uint64_t dst_room = slot_room(m.dst);
                    const uint64_t cur_bytes = expert_blob_bytes(cur);
                    if (kv_trim_should_undo_move(src_room, dst_room, cur_bytes)) {
                        src_taken[(size_t) (m.src - f0)] = 1;
                        dst_freed[(size_t) m.dst] = 1;
                        plan.undo_moves.push_back({cur, m.src, m.dst});
                    }
                }
            }
        } else {
            plan.kept_moves.push_back(m);
        }
    }
    std::reverse(plan.kept_moves.begin(), plan.kept_moves.end());

    plan.refill_slots.reserve((size_t) ((f1 - f0) + (t0 - t1)) + plan.undo_moves.size());
    for (int64_t s = f0; s < f1; ++s) {
        if (!src_taken[(size_t) (s - f0)]) plan.refill_slots.push_back((int32_t) s);
    }
    for (int64_t s = t1; s < t0; ++s) {
        if (!dst_freed[(size_t) s]) plan.refill_slots.push_back((int32_t) s);
    }
    for (const KvGrowMove& m : plan.undo_moves) {
        plan.refill_slots.push_back(m.dst);
    }
    std::stable_sort(plan.refill_slots.begin(), plan.refill_slots.end(), [&](int32_t a, int32_t b) {
        return slot_room(a) < slot_room(b);
    });

    // Within one room size rejected entries cannot start fitting and
    // queued entries cannot become eligible. Restart only at a capacity
    // change: larger rooms can admit earlier skipped profile entries.
    if (profile.empty() || plan.refill_slots.empty()) return plan;
    std::vector<uint8_t> queued(host_res.size(), 0);
    uint64_t last_room = 0;
    size_t pi = 0;
    for (const int32_t s : plan.refill_slots) {
        const uint64_t room = slot_room(s);
        if (room != last_room) { last_room = room; pi = 0; }
        while (pi < profile.size()) {
            const int32_t exp = profile[pi++];
            if (exp < 0 || (size_t) exp >= host_res.size() || host_res[(size_t) exp] >= 0 ||
                queued[(size_t) exp]) continue;
            const uint64_t bytes = expert_blob_bytes(exp);
            if (bytes == 0 || bytes > room) continue;
            // A missing source is ineligible for this entire refill, just
            // as if it had been filtered out of the profile beforehand.
            queued[(size_t) exp] = 1;
            if (!available(exp)) continue;
            plan.fills.push_back({exp, s});
            break;
        }
    }
    return plan;
}

/// Whether elastic eviction (`--kv-grow` from cache or `--vram-elastic` segmented cache) should arm the adaptive
/// tier (`usage`, `STRATA_ADAPT_FETCH`), `pcie_auto`, and `--expert-profile-save` even when startup fit 100% in VRAM
/// (upstream PR #8212). When `hetero_enabled` is false (default OFF), returns `!all_experts_resident`.
inline bool kv_grow_may_evict_experts(bool all_experts_resident, bool kv_grow_on, bool kv_grow_from_cache,
                                      bool xcache_segmented, bool hetero_enabled) {
    if (!hetero_enabled) return !all_experts_resident;
    return !all_experts_resident || (kv_grow_on && kv_grow_from_cache) || xcache_segmented;
}

/// Cheap live check for 100% expert residency in `host_res` (`r >= 0` for all entries; empty table is trivially
/// resident). Used by PR #8212 to keep 0% adaptive/PcieAuto/asw overhead during short-context 100%-resident decode.
inline bool kv_grow_all_resident_now(const int32_t* host_res, size_t n) {
    if (host_res == nullptr || n == 0) return true;
    for (size_t i = 0; i < n; ++i) {
        if (host_res[i] < 0) return false;
    }
    return true;
}

/// Whether an armed adaptive tier / `pcie_auto` / `asw` tick should execute on the current window (upstream PR #8212).
/// When `hetero_enabled` is true, gates on `!all_resident_now` so short-context 100%-resident serving pays 0%
/// overhead while post-64K evictions engage adaptation automatically. When false (default OFF), returns `armed`.
inline bool kv_grow_should_run_adapt(bool armed, bool all_resident_now, bool hetero_enabled) {
    if (!armed) return false;
    return hetero_enabled ? !all_resident_now : true;
}

/// Guards `--expert-profile-save` under elastic adaptive arming (upstream PR #8212): short-context-only sessions
/// with 100% live residency and zero recorded heat/usage must not overwrite an existing profile file.
inline bool kv_grow_should_save_profile(bool heat_armed, bool all_resident_now, bool any_heat,
                                        bool hetero_enabled) {
    if (!heat_armed) return false;
    if (!hetero_enabled) return true;
    return !(all_resident_now && !any_heat);
}

}  // namespace strata::core

#endif  // STRATA_CORE_KV_GROW_RULES_HPP

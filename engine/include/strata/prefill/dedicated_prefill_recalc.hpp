// X22 (upstream v0.2.45 #9281): exact dedicated-prefill pricing before the
// "expert-cache auto cannot start" decision.  Pure CPU policy, default OFF via
// STRATA_PF_DEDICATED_RECALC=1; no GPU, no side effects, no deletions.
#pragma once

#include <cstdint>
#include <limits>

namespace strata::prefill {

constexpr int64_t kDedicatedPrefillMarginMib = 64;
constexpr int64_t kDedicatedPrefillMinChunk = 256;
constexpr int64_t kMibBytes = 1LL << 20;

inline int64_t sat_add_i64(int64_t a, int64_t b) noexcept {
    constexpr int64_t kMax = (std::numeric_limits<int64_t>::max)();
    constexpr int64_t kMin = (std::numeric_limits<int64_t>::min)();
    if (b > 0 && a > kMax - b) return kMax;
    if (b < 0 && a < kMin - b) return kMin;
    return a + b;
}

inline int64_t sat_sub_i64(int64_t a, int64_t b) noexcept {
    constexpr int64_t kMax = (std::numeric_limits<int64_t>::max)();
    constexpr int64_t kMin = (std::numeric_limits<int64_t>::min)();
    if (b > 0 && a < kMin + b) return kMin;
    if (b < 0 && a > kMax + b) return kMax;
    return a - b;
}

inline int64_t mib_to_bytes_i64(int64_t mib) noexcept {
    if (mib <= 0) return 0;
    if (mib > ((std::numeric_limits<int64_t>::max)() >> 20)) return (std::numeric_limits<int64_t>::max)();
    return mib << 20;
}

/** ceil(bytes / MiB) + 64 MiB margin, saturating.  A zero/negative exact size is invalid. */
inline int64_t owned_exact_prefill_mib(int64_t bytes) noexcept {
    if (bytes <= 0) return 0;
    const int64_t mib = (bytes - 1) / kMibBytes + 1;
    return sat_add_i64(mib, kDedicatedPrefillMarginMib);
}

struct DedicatedPrefillRecalcInput {
    bool auto_expert_cache = false;   // o.expert_cache < 0
    bool dedicated_prefill = false;   // o.prefill_chunk > 0 && !pf_borrow
    bool auto_chunk = false;          // the chunk came from auto; only auto chunks may be halved
    bool exact_reserve_given = false; // o.vram_reserve_given: honored, never lowered
    int64_t chunk = 0;
    int64_t free_bytes = 0;
    int64_t base_reserve_bytes = 0;   // reserve excluding the prefill estimate (vram_reserve + mtp_bind + pipe_first)
    int64_t estimate_prefill_mib = 0; // owned_prefill_mib()
    int64_t blob_bytes = 0;
    int64_t min_slots = 1;
    int64_t late_bytes = 0;
};

struct DedicatedPrefillRecalcResult {
    bool eligible = false;   // the recalc path was entered (estimate was short)
    bool applied = false;    // a candidate succeeded: use chunk / prefill_mib / slots
    int64_t chunk = 0;
    int64_t prefill_mib = 0;
    int64_t slots = 0;
    int attempts = 0;
    const char* reason = "disabled";
};

inline int64_t dedicated_prefill_slots(const DedicatedPrefillRecalcInput& in, int64_t prefill_mib) noexcept {
    int64_t avail = sat_sub_i64(in.free_bytes, in.late_bytes);
    avail = sat_sub_i64(avail, in.base_reserve_bytes);
    avail = sat_sub_i64(avail, mib_to_bytes_i64(prefill_mib));
    if (avail <= 0 || in.blob_bytes <= 0) return 0;
    return avail / in.blob_bytes;
}

/**
 * Recompute the dedicated prefill buffer price from the actual owned bytes up to
 * `chunk`: ceil(bytes_needed_owned / MiB) + 64, keeping the same model/source,
 * MTP, pipeline and explicit reserve.  Only a successful candidate changes the
 * effective chunk / prefill price; halving is limited to auto chunks (floor 256)
 * and a manual chunk (including Swift's fixed 8192) is tried exactly once.
 * When no candidate fits, `applied` stays false so the caller keeps its existing
 * shortfall handling.
 */
template <class ExactOwnedBytes>
inline DedicatedPrefillRecalcResult recalc_dedicated_prefill(
    const DedicatedPrefillRecalcInput& in, ExactOwnedBytes&& exact_owned_bytes) noexcept {
    DedicatedPrefillRecalcResult out;
    out.chunk = in.chunk;
    out.prefill_mib = in.estimate_prefill_mib;
    out.slots = dedicated_prefill_slots(in, in.estimate_prefill_mib);
    if (!in.auto_expert_cache || !in.dedicated_prefill || in.chunk <= 0 ||
        in.free_bytes <= 0 || in.blob_bytes <= 0 || in.min_slots < 1 ||
        in.estimate_prefill_mib <= 0) {
        out.reason = "disabled";
        return out;
    }
    if (out.slots >= in.min_slots) {
        out.reason = "estimate_ok";
        return out;
    }
    out.eligible = true;
    out.reason = "still_short";
    int64_t chunk = in.chunk;
    for (;;) {
        const int64_t exact = exact_owned_bytes(chunk);
        if (exact <= 0) { out.reason = "exact_unavailable"; break; }
        const int64_t exact_mib = owned_exact_prefill_mib(exact);
        // No candidate at this chunk can beat an estimate that already failed.
        if (exact_mib >= in.estimate_prefill_mib) { out.reason = "no_gain"; break; }
        const int64_t slots = dedicated_prefill_slots(in, exact_mib);
        ++out.attempts;
        if (slots >= in.min_slots) {
            out.applied = true;
            out.chunk = chunk;
            out.prefill_mib = exact_mib;
            out.slots = slots;
            out.reason = out.attempts > 1 ? "exact_ok_after_halve" : "exact_ok";
            return out;
        }
        if (!in.auto_chunk || chunk <= kDedicatedPrefillMinChunk) break;
        const int64_t half = chunk / 2;
        const int64_t next = half < kDedicatedPrefillMinChunk ? kDedicatedPrefillMinChunk : half;
        if (next >= chunk) break;
        chunk = next;
    }
    out.chunk = in.chunk;
    out.prefill_mib = in.estimate_prefill_mib;
    out.slots = dedicated_prefill_slots(in, in.estimate_prefill_mib);
    return out;
}

}  // namespace strata::prefill

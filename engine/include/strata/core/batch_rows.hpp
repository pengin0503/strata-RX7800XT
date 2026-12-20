#pragma once
// The row layout of a batch window (Verifier::stage_batch), as pure logic so a CPU test can pin it down.
//
// A batch window carries S rows, each a token of one slot.  A slot owns one row (plain --batch) or a contiguous group
// of rows at consecutive positions (--batch-mtp: the slot's current token and its MTP proposal; a layer split's every
// stage sees the same layout).  The rows travel between the stages of a layer split in hand-off buffers of
// `handoff_rows` rows, the window's group starting at row `hbase`.

#include <algorithm>
#include <cstdint>
#include <limits>

namespace strata::core {

// Exact membership for the common low IDs. High IDs need only compare
// against previous rows, never allocate a bitset sized to all loaded slots.
inline bool batch_slot_seen(const int* rows, int t, uint64_t& seen) {
    if (!rows || t < 0) return false;
    const unsigned slot = static_cast<unsigned>(rows[t]);
    if (slot < 64) {
        const uint64_t bit = uint64_t{1} << slot;
        if (seen & bit) return true;
        seen |= bit;
        return false;
    }
    for (int i = 0; i < t; ++i) if (rows[i] == rows[t]) return true;
    return false;
}

inline bool one_row_per_slot(const int* rows, int S) {
    uint64_t seen = 0;
    for (int t = 0; t < S; ++t) if (batch_slot_seen(rows, t, seen)) return false;
    return S >= 1;
}

// Borrowed only by a synchronous run_slot_rows call. A prompt not yet
// at the reply boundary has an empty tail, as does an unpenalised slot.
struct SlotPenaltyTail {
    const int32_t* data = nullptr;
    int64_t count = 0;
};
inline SlotPenaltyTail slot_penalty_tail(const int32_t* ids, int64_t n, int64_t reply, int limit) {
    if (!ids || n <= 0 || limit <= 0 || reply >= n) return {};
    const int64_t from = std::max<int64_t>({0, reply, n - limit});
    return {ids + from, n - from};
}

/// nullptr when the layout is valid, else why not.  `rows[t]` is row t's slot, `pos[t]` its position.  `n_slots`: the
/// slots the verifier holds; `max_t`: its window capacity; `via_handoff`: the stage hands its rows on or takes them from
/// another stage (a layer split), so [hbase, hbase + S) must fit the `handoff_rows` rows of the hand-off buffers.
inline const char* batch_rows_error(const int* rows, int S, const int64_t* pos, int n_slots, int max_t, int hbase,
                                    bool via_handoff, int handoff_rows) {
    if (!rows || !pos || S < 1 || S > max_t || hbase < 0 ||
        (via_handoff && (handoff_rows < S || hbase > handoff_rows - S)))
        return "verify: batch rows out of range (init_slots)";
    uint64_t seen = 0;
    for (int t = 0; t < S; ++t) {
        if (rows[t] < 0 || rows[t] >= n_slots) return "verify: a batch row's slot is out of range";
        if ((t == 0 || rows[t - 1] != rows[t]) && batch_slot_seen(rows, t, seen))
            return "verify: a slot's proposed rows must be contiguous";
        if (t > 0 && rows[t] == rows[t - 1] &&
            (pos[t - 1] == std::numeric_limits<int64_t>::max() || pos[t] != pos[t - 1] + 1))
            return "verify: proposed rows must have consecutive positions";
    }
    return nullptr;
}

}  // namespace strata::core

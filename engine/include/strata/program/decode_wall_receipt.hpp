#pragma once

#include <cstdint>
#include <optional>

namespace strata::program {

struct NativeDecodeWallReceipt {
    int64_t committed;
    int64_t rounds;
    int64_t wall_us;
    int64_t final_drain_us;
};

// The engine can accept more rows than it emits near EOS or max_new.
// Count the actual output delta, not verify rows or accepted drafts.
inline std::optional<NativeDecodeWallReceipt> native_decode_wall_receipt(
    int64_t emitted_before, int64_t emitted_after, int64_t rounds, int64_t wall_us, int64_t final_drain_us) {
    if (emitted_before < 0 || emitted_after <= emitted_before || rounds <= 0 ||
        wall_us <= 0 || final_drain_us < 0 || final_drain_us > wall_us) return std::nullopt;
    const int64_t committed = emitted_after - emitted_before;
    if (rounds > committed) return std::nullopt;
    return NativeDecodeWallReceipt{committed, rounds, wall_us, final_drain_us};
}

} // namespace strata::program

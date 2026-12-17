#pragma once

#include "strata/mixed_split/shared_region.hpp"

namespace strata::mixed_split {

// Native Swift's protocol still carries the same slot table. The synchronous
// prefill RPC consumes slot 2 only; slot 5 exists for a second in-flight
// prompt, not for the verification ready words in slots 1 and 4.
inline std::vector<size_t> front_handoff_slots(size_t window_bytes, size_t prompt_bytes, bool serial_prefill) {
    std::vector<size_t> sizes{window_bytes, 64, prompt_bytes, window_bytes, 64};
    if (!serial_prefill) sizes.push_back(prompt_bytes);
    return sizes;
}

inline bool front_handoff_matches(const SharedRegion& r, size_t window_bytes, size_t prompt_bytes) {
    const size_t n = r.slots();
    return (n == 5 || n == 6) &&
           r.slot_bytes(0) == window_bytes && r.slot_bytes(1) >= sizeof(uint32_t) &&
           r.slot_bytes(2) == prompt_bytes &&
           r.slot_bytes(3) == window_bytes && r.slot_bytes(4) >= sizeof(uint32_t) &&
           (n == 5 || r.slot_bytes(5) == prompt_bytes);
}

} // namespace strata::mixed_split

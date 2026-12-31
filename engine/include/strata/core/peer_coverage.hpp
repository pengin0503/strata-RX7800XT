#pragma once
#include <cstdint>

namespace strata::core {
// Capacity does not imply that a ranked fill placed every logical expert.
// Called at startup, before peer discovery or any pinned/device allocations.
template<class SlotOf>
bool primary_covers_experts(int64_t layers, int64_t experts, int64_t slots, SlotOf slot_of) {
    if (layers <= 0 || experts <= 0 || slots <= 0 || slots / layers < experts) return false;
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < experts; ++e) {
            const int64_t slot = slot_of(l, e);
            if (slot < 0 || slot >= slots) return false;
        }
    return true;
}
}  // namespace strata::core

// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <cstddef>

namespace strata::spec {

// Zero denotes an empty bucket. All indexed n-grams end at a positive
// position. Keep the probe bounded even for a full, fixed-capacity table.
template<class Position, class Matches>
inline Position* probe_position(Position* table, size_t mask, size_t hash, Matches matches) noexcept {
    for (size_t i = hash & mask, probes = 0; probes <= mask; i = (i + 1) & mask, ++probes) {
        auto& head = table[i];
        if (!head || matches(head)) return &head;
    }
    return nullptr;
}

}  // namespace strata::spec

#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

// Call only in a window with at least one CPU job, after peer/remote ownership is final.
// Exactly -1 consumes an activation (including a cold job that lands in a later pass).
// -2 is a zeroed tail, and all nonnegative routes are handled outside the CPU pool.
inline bool expert_activation_needed(const int32_t* row, int64_t k, bool dump, bool remote_opt) {
    if (!dump) return std::find(row, row + k, -1) != row + k;
    // Research dumps historically recorded every row except fully offloaded rows
    // under --remote-expert-opt. Retain that sample population, including skipped tails.
    return !remote_opt || std::any_of(row, row + k, [](int32_t v) { return v < 0; });
}

}  // namespace strata::core

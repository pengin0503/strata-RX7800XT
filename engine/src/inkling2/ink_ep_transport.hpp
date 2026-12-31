#pragma once
#include <cstddef>
#include <vector>

namespace ink2::ep_transport {
// This implementation has two physical resident arenas; do not silently
// change a requested CUDA ordinal or the count when one is not visible.
inline bool select_devices(int count, int visible, int primary, const std::vector<int>& ids, int (&out)[2]) {
    if (count < 1 || count > 2 || count > visible ||
        (!ids.empty() && ids.size() != static_cast<size_t>(count))) return false;
    out[0] = ids.empty() ? primary : ids[0];
    out[1] = count == 2 ? (ids.empty() ? (out[0] == 0 ? 1 : 0) : ids[1]) : out[0];
    return out[0] >= 0 && out[0] < visible && out[1] >= 0 && out[1] < visible &&
           (count == 1 || out[0] != out[1]);
}

// Reusing x is exact only if each resident expert processes one and the
// same original token; no comparisons of embeddings or approximate hashes.
template <class Jobs, class Routing>
bool single_input(const Jobs& jobs, const Routing& routing, size_t slots) {
    if (jobs.size() < 2 || jobs.size() > slots) return false;
    int token = routing[jobs[0].eid][0].first;
    for (const auto& job : jobs) {
        if (job.m != 1 || routing[job.eid][0].first != token) return false;
    }
    return true;
}
} // namespace ink2::ep_transport

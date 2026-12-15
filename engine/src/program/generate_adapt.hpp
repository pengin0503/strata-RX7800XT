#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::program::adapt {

// The PLE table opens before the expert arena. Price the still-pending
// allocation identically for automatic RAM and explicit packed placement.
template<class Layout>
uint64_t expert_arena_bytes(const Layout& layout) {
    if (layout.n_expert <= 0) return 0;
    const auto n = (uint64_t) layout.n_expert;
    uint64_t total = 0;
    for (int64_t l = 0; l < layout.n_layers; ++l) {
        const uint64_t bytes = layout.blob_bytes(l);
        if (bytes > (UINT64_MAX - total) / n) return UINT64_MAX;
        total += bytes * n;
    }
    return total;
}

// PleTable itself withholds up to another 2 GiB for CP2. Leave at least
// 6 GiB here (8 GiB combined for Swift), or a larger explicit RAM floor.
inline uint64_t cp2_room(uint64_t available, uint64_t arena, uint64_t keep) {
    const uint64_t reserve = std::max<uint64_t>(6ull << 30, keep);
    if (!arena || arena >= available || reserve >= available - arena) return 0;
    return available - arena - reserve;
}

// A poll can be early. An error from a blocking wait is never an early poll.
enum class Landing { ready, pending, failed };
inline Landing landing(int result, int success, int not_ready, bool wait) {
    if (result == success) return Landing::ready;
    return !wait && result == not_ready ? Landing::pending : Landing::failed;
}

// The caller must stop on false: a failed full-table upload may have reached
// only some devices. Never recycle source storage or clear the list on error.
template<class Upload, class Commit>
bool finish_pending(Landing state, std::vector<std::pair<int32_t, int32_t>>& pending,
                    std::vector<int32_t>& resident, Upload upload, Commit commit) {
    if (state != Landing::ready) return state == Landing::pending;
    if (pending.empty()) return true;
    for (const auto& [i, slot] : pending) resident[(size_t) i] = slot;
    if (!upload()) return false;
    commit();
    pending.clear();
    return true;
}

// Single shot has already reserved the entire generation's K/V and refilled
// the prompt loan. Unlike serve, its cache cannot shrink at a later request.
inline bool track_cli(int every, int limit, int64_t slots, const std::vector<int32_t>& resident) {
    return every > 0 && limit > 0 && slots > 0 &&
           std::any_of(resident.begin(), resident.end(), [](int32_t slot) { return slot < 0; });
}

// Private to a single adaptation worker. Keep capacity over rounds, retaining
// the same ordering and tie behaviour in all three copies of the old ranking.
struct Swap { float gain; int32_t layer, in, out; };
struct Ranking {
    std::vector<Swap> swaps;
    void clear() { swaps.clear(); }
    void begin_layer() { cand.clear(); vict.clear(); }
    void candidate(float usage, int32_t expert) { cand.emplace_back(usage, expert); }
    void victim(float usage, int32_t expert) { vict.emplace_back(usage, expert); }
    void end_layer(int32_t layer, float min_gain) {
        if (cand.empty() || vict.empty()) return;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t n = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) n, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < n; ++i) {
            if (cand[i].first < vict[i].first + min_gain) break;
            swaps.push_back({cand[i].first - vict[i].first, layer, cand[i].second, vict[i].second});
        }
    }
    void sort() {
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    }
private:
    std::vector<std::pair<float, int32_t>> cand, vict;
};

} // namespace strata::program::adapt

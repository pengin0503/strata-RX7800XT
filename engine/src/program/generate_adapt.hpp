#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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
    const uint64_t reserve = (std::max<uint64_t>)(6ull << 30, keep);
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

// A prompt scratch loan can have no resident experts in the affected
// region. Its left-hand neighbour still needs the boundary scrub.
template<class Part>
bool has_loan(const Part& p) { return p.lent_chunk > 0 || !p.lent.empty(); }

// Do not release source buffers or commit any residency change on partial
// success. Even a failed submit may have already queued work on that card.
template<class Parts, class Issue, class Wait, class Commit>
bool drain_loans(Parts& parts, bool serial, Issue issue, Wait wait, Commit commit) {
    bool ok = true;
    size_t issued_end = 0;
    for (auto& p : parts) {
        ++issued_end;
        if (!has_loan(p)) continue;
        ok = issue(p);
        if (serial && !wait(p)) ok = false;
        if (!ok) break;
    }
    if (!serial) {
        size_t i = 0;
        for (auto& p : parts) {
            if (i++ == issued_end) break;
            if (has_loan(p) && !wait(p)) ok = false;
        }
    }
    if (ok) for (auto& p : parts) if (has_loan(p)) commit(p);
    return ok;
}

// Administrative VRAM grow, outside the decode loop. Stage decisions in
// isolation, including alternative expert picks, and preserve the original
// evictions for a retry. The driver holds resident.data(): never swap it.
enum class RefillStep { placed, defer, failed };
enum class RefillStatus { ready, retry, failed };
template<class Issue, class Wait>
RefillStatus refill_evicted(std::vector<int32_t>& resident,
                            std::vector<std::pair<int32_t, int32_t>>& evicted,
                            Issue issue, Wait wait) {
    if (evicted.empty()) return RefillStatus::ready;
    auto staged = resident;
    std::vector<std::pair<int32_t, int32_t>> keep;
    keep.reserve(evicted.size());
    for (const auto& [i, slot] : evicted) {
        const auto step = issue(staged, i, slot);
        if (step == RefillStep::failed)
            return wait() ? RefillStatus::retry : RefillStatus::failed;
        if (step == RefillStep::defer) keep.emplace_back(i, slot);
    }
    if (!wait()) return RefillStatus::failed;
    std::copy(staged.begin(), staged.end(), resident.begin());
    evicted.swap(keep);
    return RefillStatus::ready;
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
    void reserve(size_t max_experts, size_t max_swaps = 0) {
        if (max_experts > cand.capacity()) cand.reserve(max_experts);
        if (max_experts > vict.capacity()) vict.reserve(max_experts);
        if (max_swaps > swaps.capacity()) swaps.reserve(max_swaps);
    }
    void clear() noexcept { swaps.clear(); }
    void begin_layer() noexcept {
        cand.clear();
        vict.clear();
        max_cand_ = -std::numeric_limits<float>::infinity();
        min_vict_ = std::numeric_limits<float>::infinity();
    }
    void candidate(float usage, int32_t expert) {
        if (!std::isfinite(usage)) return;
        if (usage > max_cand_) max_cand_ = usage;
        cand.emplace_back(usage, expert);
    }
    void victim(float usage, int32_t expert) {
        if (!std::isfinite(usage)) return;
        if (usage < min_vict_) min_vict_ = usage;
        vict.emplace_back(usage, expert);
    }
    void end_layer(int32_t layer, float min_gain) {
        if (!std::isfinite(min_gain) || cand.empty() || vict.empty() || !(max_cand_ >= min_vict_ + min_gain)) return;
        const size_t n = (std::min)(cand.size(), vict.size());
        if (n < cand.size()) {
            std::partial_sort(cand.begin(), cand.begin() + (ptrdiff_t) n, cand.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
        } else {
            std::sort(cand.begin(), cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) n, vict.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < n; ++i) {
            if (!(cand[i].first >= vict[i].first + min_gain)) break;
            swaps.push_back({cand[i].first - vict[i].first, layer, cand[i].second, vict[i].second});
        }
    }
    void sort() {
        if (swaps.size() > 1) {
            std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        }
    }
    void sort_top(size_t cap) {
        if (cap == 0) {
            swaps.clear();
            return;
        }
        if (swaps.size() <= cap) {
            sort();
            return;
        }
        std::partial_sort(swaps.begin(), swaps.begin() + (ptrdiff_t) cap, swaps.end(),
                          [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        swaps.resize(cap);
    }
private:
    std::vector<std::pair<float, int32_t>> cand, vict;
    float max_cand_ = -std::numeric_limits<float>::infinity();
    float min_vict_ = std::numeric_limits<float>::infinity();
};

} // namespace strata::program::adapt

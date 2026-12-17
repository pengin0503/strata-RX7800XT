#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels::cpu::detail {

inline constexpr int kPrefetchMaxPicks = 16;

// One publisher: the final acq_rel arrival sees all workers' logit
// writes, and readers acquire the count before reading the chosen blobs.
// The caller resets only after every worker has parked.
struct L3PrefetchPublication {
    std::atomic<int> arrived{0};
    std::atomic<int> count{-1};
    std::array<const uint8_t*, kPrefetchMaxPicks> blobs;

    void reset() {
        arrived.store(0, std::memory_order_relaxed);
        count.store(-1, std::memory_order_relaxed);
    }
    bool arrive_last(int workers) {
        return arrived.fetch_add(1, std::memory_order_acq_rel) == workers - 1;
    }
    void publish(int n) { count.store(n, std::memory_order_release); }
    int ready() const { return count.load(std::memory_order_acquire); }
};

inline int l3_prefetch_picks(const float* logits, const int32_t* res, int experts, int tokens,
                             int k, int top, int32_t* order, int32_t* votes, int* picks) {
    k = std::min(k, experts);
    std::memset(votes, 0, (size_t) experts * sizeof(int32_t));
    for (int t = 0; t < tokens; ++t) {
        const float* lt = logits + (size_t) t * (size_t) experts;
        for (int e = 0; e < experts; ++e) order[e] = e;
        std::partial_sort(order, order + k, order + experts, [&](int32_t a, int32_t b) {
            const float la = lt[a], lb = lt[b];
            const bool a_nan = std::isnan(la), b_nan = std::isnan(lb);
            if (a_nan != b_nan) return !a_nan;
            if (a_nan) return a < b;
            return la > lb || (la == lb && a < b);
        });
        for (int r = 0; r < k; ++r) {
            const int32_t e = order[r];
            if (res[e] < 0) votes[e] += k - r;
        }
    }
    // In the usual sparse case only a few experts received any votes.
    // Reuse the index scratch and keep the legacy lower-ID tie break.
    int candidates = 0;
    for (int e = 0; e < experts; ++e)
        if (votes[e] > 0) order[candidates++] = e;
    const int take = std::min({top, kPrefetchMaxPicks, candidates});
    if (take == 0) return 0;
    std::partial_sort(order, order + take, order + candidates, [&](int32_t a, int32_t b) {
        return votes[a] > votes[b] || (votes[a] == votes[b] && a < b);
    });
    for (int p = 0; p < take; ++p) picks[p] = order[p];
    return take;
}

}  // namespace strata::kernels::cpu::detail

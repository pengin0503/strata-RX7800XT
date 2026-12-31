// X28 (upstream v0.2.45/46 #11529): bounded O(N) top-k logprob selection for k <= 20.
// The logprobs=K path used to fill and partial_sort a vocab-sized index vector on every
// emitted token (~970 KiB of ID writes for a 248,320-token vocabulary).  Keep the
// legacy order whenever a row has non-finite values or any tie inside/at the top-k
// boundary, so rank compatibility is preserved without a behavioural change.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program::logprobs {

inline constexpr int kMaxBoundedK = 20;

enum class SelectStatus { Bounded, Fallback };

// Fill out_id / out_val with the k largest finite logits in descending order.
// Returns Fallback (leaving out_id / out_val empty) when the bounded algorithm
// cannot guarantee the exact legacy choice: k > 20, a non-finite row value, or
// a tie among the selected values or at the k-th / (k+1)-th boundary.
template<class T>
SelectStatus select_top_bounded(const std::vector<T>& row, int k,
                                std::vector<int32_t>& out_id, std::vector<T>& out_val) {
    out_id.clear();
    out_val.clear();
    if (k <= 0 || row.empty()) return SelectStatus::Bounded;
    if (k > kMaxBoundedK) return SelectStatus::Fallback;
    const int kk = std::min<int>(k, static_cast<int>(row.size()));
    T topv[kMaxBoundedK];
    int32_t topi[kMaxBoundedK];
    int m = 0;
    bool outside_tie = false;
    for (std::size_t v = 0; v < row.size(); ++v) {
        const T f = row[v];
        if (!std::isfinite(static_cast<double>(f))) return SelectStatus::Fallback;
        if (m == kk && !(f > topv[m - 1])) {
            // A value equal to the k-th largest is a boundary tie; anything
            // strictly smaller can never change the selected set.
            if (f == topv[m - 1]) outside_tie = true;
            continue;
        }
        const bool full = m == kk;
        const T old_cut = full ? topv[m-1] : T{};
        int j = full ? m - 1 : m++;
        for (; j > 0 && f > topv[j - 1]; --j) {
            topv[j] = topv[j - 1];
            topi[j] = topi[j - 1];
        }
        topv[j] = f;
        topi[j] = static_cast<int32_t>(v);
        // Only ties at the *final* cutoff matter. A discarded kth element
        // equals the new cutoff iff the cutoff did not rise.
        if (full) outside_tie = (old_cut == topv[m-1]);
    }
    bool tie = outside_tie;
    for(int j=1;j<m;++j) if(topv[j-1]==topv[j]) tie=true;
    if (tie) {
        out_id.clear();
        out_val.clear();
        return SelectStatus::Fallback;
    }
    out_id.assign(topi, topi + m);
    out_val.assign(topv, topv + m);
    return SelectStatus::Bounded;
}

}  // namespace strata::program::logprobs

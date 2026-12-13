#pragma once

#include "strata/kernels/window_limits.hpp"

#include <algorithm>

namespace strata::core {

// Exact legacy lexicographic order, including the final doorbell bit before
// the length tie-break. A graph captures the slot identities, not just S.
// Stage checks the window before capture; an invalid deferred lookup must
// only miss, never truncate to an existing key. {} is the "keep none"
// sentinel used by single-window eviction and is never captured.
class BatchGraphKey {
public:
    BatchGraphKey() = default;
    BatchGraphKey(const int* rows, int n, int hbase, bool ar_off) {
        if (!rows || n <= 0 || n > strata::kernels::kWindowMaxT) return;
        values_[0] = hbase;
        std::copy_n(rows, n, values_ + 1);
        values_[n + 1] = ar_off ? 1 : 0;
        size_ = n + 2;
    }

    bool operator==(const BatchGraphKey& rhs) const {
        return size_ == rhs.size_ && std::equal(values_, values_ + size_, rhs.values_);
    }
    bool operator<(const BatchGraphKey& rhs) const {
        return std::lexicographical_compare(values_, values_ + size_, rhs.values_, rhs.values_ + rhs.size_);
    }

private:
    int size_ = 0;
    int values_[strata::kernels::kWindowMaxT + 2] = {};
};

}  // namespace strata::core

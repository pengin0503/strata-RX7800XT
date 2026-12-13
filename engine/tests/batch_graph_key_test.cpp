#include "strata/core/batch_graph_key.hpp"

#include <climits>
#include <iostream>
#include <map>
#include <random>
#include <type_traits>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; return 1; } } while (0)

int main() {
    using strata::core::BatchGraphKey;
    using strata::kernels::kWindowMaxT;
    static_assert(std::is_trivially_copyable_v<BatchGraphKey>);
    static_assert(sizeof(BatchGraphKey) <= sizeof(int) * (kWindowMaxT + 3));
    int slots[kWindowMaxT] = {};
    const BatchGraphKey empty;  // instantiate_evicting on a single-request window
    CHECK(empty == BatchGraphKey(nullptr, 1, 0, false));
    CHECK(empty == BatchGraphKey(slots, 0, 0, false));
    CHECK(empty == BatchGraphKey(slots, kWindowMaxT + 1, 0, false));
    CHECK(empty < BatchGraphKey(slots, 1, 0, false));
    CHECK(BatchGraphKey(slots, 1, 0, true) < BatchGraphKey(slots, 1, 1, false));
    CHECK(BatchGraphKey(slots, 2, 0, false) < BatchGraphKey(slots, 1, 0, true));
    CHECK(BatchGraphKey(slots, 1, 0, false) < BatchGraphKey(slots, 1, 0, true));
    std::map<std::vector<int>, int> legacy;
    std::map<BatchGraphKey, int> current;
    std::mt19937 rng(746);
    for (int run = 0; run < 20000; ++run) {
        const int n = 1 + rng() % kWindowMaxT;
        const int base = (rng() % 4) * kWindowMaxT;
        const bool off = rng() % 2;
        for (int j = 0; j < n; ++j) slots[j] = (run % 17 == 0) ? INT_MAX : int(rng() % 64);
        std::vector<int> old{base};
        old.insert(old.end(), slots, slots + n);
        old.push_back(off);
        const BatchGraphKey key(slots, n, base, off);
        legacy[old] = run;
        current[key] = run;
        slots[n - 1] ^= 32;
        CHECK(!(key == BatchGraphKey(slots, n, base, off)));
        CHECK(current.find(key)->second == run);
    }
    CHECK(legacy.size() == current.size());
    auto it = current.begin();
    for (const auto& pair : legacy) {
        CHECK(it != current.end() && pair.second == it->second);
        ++it;
    }
    CHECK(it == current.end());
}

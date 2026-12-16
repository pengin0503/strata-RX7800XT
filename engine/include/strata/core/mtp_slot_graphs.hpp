#pragma once

#include <array>
#include <cstdint>
#include <map>

namespace strata::core {

// A catch-up list is an ordered subset of the accepted slots, not an
// independent permutation. Its mask plus the full ordered pointer list
// recover all graph bindings. Never use a pointer hash as the key.
template<class Exec>
class MtpSlotGraphs {
    struct Entry { Exec exec; uint64_t used; };
public:
    static constexpr int kMax = 8;
    using Key = std::array<uintptr_t, 1 + kMax>;

    template<class State>
    static Key key(State* const* states, int n, unsigned catchup_mask, bool omit) {
        Key k{};
        k[0] = (uintptr_t(n) << 9) | (uintptr_t(omit) << 8) | catchup_mask;
        for (int i = 0; i < n; ++i) k[1 + i] = reinterpret_cast<uintptr_t>(states[i]);
        return k;
    }

    // Keep ownership and recency in one node. On a miss retire before
    // capture, so even transient graph residency stays bounded.
    template<class Retire>
    Exec find_or_evict(const Key& k, Retire retire) {
        auto it = graphs_.find(k);
        if (it != graphs_.end()) {
            it->second.used = ++tick_;
            return it->second.exec;
        }
        if (graphs_.size() >= 64) {
            auto victim = graphs_.begin();
            for (auto u = graphs_.begin(); u != graphs_.end(); ++u)
                if (u->second.used < victim->second.used) victim = u;
            retire(victim->second.exec);
            graphs_.erase(victim);
        }
        return Exec{};
    }

    void insert(const Key& k, Exec exec) { graphs_.emplace(k, Entry{exec, ++tick_}); }

    template<class Retire>
    void clear(Retire retire) {
        for (auto& kv : graphs_) retire(kv.second.exec);
        graphs_.clear();
        tick_ = 0;
    }
private:
    std::map<Key, Entry> graphs_;
    uint64_t tick_ = 0;
};

}  // namespace strata::core

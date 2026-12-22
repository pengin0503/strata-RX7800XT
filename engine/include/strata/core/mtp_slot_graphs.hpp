#pragma once

#include <array>
#include <cstdint>
#include <map>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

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
        if (n < 0 || n > kMax || (n > 0 && states == nullptr)) return k;
        const uintptr_t safe_mask = uintptr_t(catchup_mask) & ((uintptr_t(1) << kMax) - 1u);
        k[0] = (uintptr_t(n) << 9) | (uintptr_t(omit) << 8) | safe_mask;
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
            Exec old = victim->second.exec;
            graphs_.erase(victim);
            retire(old);
        }
        return Exec{};
    }

    bool insert(const Key& k, Exec exec) {
        return graphs_.emplace(k, Entry{exec, ++tick_}).second;
    }

    template<class Retire>
    void insert(const Key& k, Exec exec, Retire retire) {
        auto [it, ok] = graphs_.emplace(k, Entry{exec, ++tick_});
        if (!ok) retire(exec);
    }

    template<class Retire>
    void clear(Retire retire) {
        decltype(graphs_) doomed;
        doomed.swap(graphs_);
        tick_ = 0;
        cycle_meta_gate_ = {};
        for (auto& kv : doomed) retire(kv.second.exec);
    }

    // Wave s11p76: Draft-extend cycle metadata dedup gate & shift barrier check.
    [[nodiscard]] bool should_stage_cycle_metadata(uint64_t cycle_id) const noexcept {
        return cycle_meta_gate_.should_stage(cycle_id);
    }

    void mark_cycle_metadata_staged(uint64_t cycle_id) noexcept {
        cycle_meta_gate_.mark_staged(cycle_id);
    }

    [[nodiscard]] static constexpr bool shift_requires_wg_barrier(
        uint32_t seq_len,
        uint32_t wave_size = ::strata::gfx1101::ext_wave5::kWaveSize) noexcept {
        return ::strata::gfx1101::ext_wave5::in_place_shift_requires_wg_barrier(seq_len, wave_size);
    }
private:
    std::map<Key, Entry> graphs_;
    uint64_t tick_ = 0;
    ::strata::gfx1101::ext_wave5::DraftExtendCycleMetadataGate cycle_meta_gate_{};
};

}  // namespace strata::core

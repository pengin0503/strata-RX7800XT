#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
namespace strata::core {
struct LfuGuardState {
    static constexpr size_t no_owner=std::numeric_limits<size_t>::max();
    static constexpr uint8_t kMaxFreq = 255u;
    static constexpr uint8_t kMinAdmitFreq = 2u;          // require >= 2 sightings before evicting a resident slot
    static constexpr uint32_t kVictimProbeCount = 8u;     // O(1) bounded clock-LFU probe (no linear scan)
    static constexpr uint64_t kRecentProtectTicks = 16u;  // protect slots touched in the active top-K token

    int64_t n_layers = 0;
    int64_t n_expert = 0;
    int64_t n_slots = 0;
    uint64_t tick = 0;
    uint64_t decay_window = 1024u;
    uint64_t next_decay_tick = 1024u;
    uint64_t blocked_cold_evictions = 0;
    uint64_t guarded_evictions = 0;
    uint64_t decay_epochs = 0;

    std::vector<uint8_t> freq;          // [n_layers * n_expert] saturating access frequency
    std::vector<size_t> slot_owner;    // [n_slots] O(1) reverse map: slot -> flat expert index or no_owner
    std::vector<uint64_t> slot_tick;    // [n_slots] last access tick for active-token protection
    std::vector<int32_t> layer_hand;    // [n_layers] bounded clock-LFU cursor per layer
    int32_t global_hand = 0;            // bounded clock-LFU cursor for global admission

    void reset(int64_t nl, int64_t ne, int64_t ns) {
        n_layers = nl;
        n_expert = ne;
        n_slots = ns;
        tick = 0;
        decay_window = std::max<uint64_t>(4096u, static_cast<uint64_t>(ns > 0 ? ns : 1) * 32u);
        next_decay_tick = decay_window;
        blocked_cold_evictions = 0;
        guarded_evictions = 0;
        decay_epochs = 0;
        const bool mul_ok = nl > 0 && ne > 0 &&
                            static_cast<uint64_t>(nl) <= (std::numeric_limits<size_t>::max)() / static_cast<uint64_t>(ne);
        const size_t n_total = mul_ok ? static_cast<size_t>(nl) * static_cast<size_t>(ne) : 0u;
        freq.assign(n_total, 0u);
        slot_owner.assign(ns > 0 ? (size_t) ns : 0u, no_owner);
        slot_tick.assign(ns > 0 ? (size_t) ns : 0u, 0u);
        layer_hand.assign(nl > 0 ? (size_t) nl : 0u, 0);
        global_hand = 0;
    }

    void backfill_from_residency(const std::vector<int32_t>& residency, int64_t live_slots) noexcept {
        std::fill(slot_owner.begin(),slot_owner.end(),no_owner);
        const size_t cap = std::min<size_t>(slot_owner.size(), live_slots > 0 ? (size_t) live_slots : 0u);
        for (size_t at = 0; at < residency.size(); ++at) {
            const int32_t s = residency[at];
            if (s >= 0 && (size_t) s < cap) {
                slot_owner[(size_t) s] = at;
                if (at < freq.size() && freq[at] == 0u) freq[at] = 1u;
            }
        }
    }

    void maybe_decay() noexcept {
        ++tick;
        if (tick < next_decay_tick) return;
        next_decay_tick = tick + decay_window;
        ++decay_epochs;
        for (uint8_t& f : freq) f >>= 1;
    }

    uint8_t bump_freq(size_t at) noexcept {
        if (at >= freq.size()) return 0u;
        if (freq[at] < kMaxFreq) ++freq[at];
        return freq[at];
    }

    void record_hit(size_t at, int32_t slot) noexcept {
        maybe_decay();
        bump_freq(at);
        if (slot >= 0 && (size_t) slot < slot_tick.size()) {
            slot_tick[(size_t) slot] = tick;
            slot_owner[(size_t) slot]=at;
        }
    }

    void remember_slot(int32_t slot,size_t at) noexcept {
        if(at<freq.size()&&freq[at]==0)freq[at]=1;
        bind_slot(slot,at);
    }
    void bind_slot(int32_t slot, size_t at) noexcept {
        if (slot >= 0 && (size_t) slot < slot_owner.size()) {
            slot_owner[(size_t) slot] = at;
            slot_tick[(size_t) slot] = tick;
        }
    }

    // O(k) bounded clock-LFU victim selection in [range_lo, range_hi).
    // Never linearly scans the full slot arena; never evicts hot-pinned (freq >= pin_min),
    // warmer/equal, or active-token slots.
    int32_t pick_eviction_victim(int64_t layer, int64_t range_lo, int64_t range_hi,
                                 uint8_t candidate_freq, uint32_t pin_min,
                                 bool require_same_layer) noexcept {
        if (range_lo < 0 || range_hi <= range_lo || range_hi > n_slots ||
            range_hi > static_cast<int64_t>(slot_owner.size())) return -1;
        const int64_t span = range_hi - range_lo;
        int32_t& hand = (layer >= 0 && (size_t) layer < layer_hand.size())
                            ? layer_hand[(size_t) layer]
                            : global_hand;
        if (hand < range_lo || hand >= range_hi) hand = static_cast<int32_t>(range_lo);

        const uint32_t probes = static_cast<uint32_t>(std::min<int64_t>(span, kVictimProbeCount));
        int32_t best_slot = -1;
        uint8_t best_freq = kMaxFreq;
        uint64_t best_tick = (std::numeric_limits<uint64_t>::max)();

        for (uint32_t p = 0; p < probes; ++p) {
            const int32_t s = hand;
            hand = (hand + 1 < range_hi) ? (hand + 1) : static_cast<int32_t>(range_lo);
            const size_t owner = slot_owner[(size_t) s];
            if (owner == no_owner || owner >= freq.size()) {
                return s;  // unowned slot
            }
            if (require_same_layer && n_expert > 0 && (owner / size_t(n_expert)) != size_t(layer)) {
                continue;  // heterogeneous sized slots: never evict across layers
            }
            if (tick >= slot_tick[(size_t) s] && (tick - slot_tick[(size_t) s]) < kRecentProtectTicks) {
                continue;  // active-token protection
            }
            const uint8_t ofreq = freq[(size_t) owner];
            if (ofreq >= pin_min) {
                continue;  // hot-expert pin guard
            }
            if (candidate_freq <= ofreq) {
                continue;  // cold/equal candidate cannot evict warmer resident
            }
            if (best_slot < 0 || ofreq < best_freq || (ofreq == best_freq && slot_tick[(size_t) s] < best_tick)) {
                best_slot = s;
                best_freq = ofreq;
                best_tick = slot_tick[(size_t) s];
            }
        }
        if (best_slot < 0) {
            ++blocked_cold_evictions;
        } else {
            ++guarded_evictions;
        }
        return best_slot;
    }
};

} // namespace strata::core

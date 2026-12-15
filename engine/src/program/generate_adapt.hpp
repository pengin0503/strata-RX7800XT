#pragma once

#include "strata/spec/controller.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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

// Scale the adaptive expert tier cadence cleanly with effective accepted_tok/round so
// higher speculative acceptance keeps expert residency fresh per committed token
// without triggering excessive swap storms.
inline int effective_adapt_interval(int base_every, double accepted_tok_per_round) noexcept {
    if (base_every <= 1) return std::max(1, base_every);
    if (!std::isfinite(accepted_tok_per_round) || accepted_tok_per_round <= 1.0) return base_every;
    const double clamped = std::clamp(accepted_tok_per_round, 1.0, 4.0);
    const int scaled = static_cast<int>(std::llround(static_cast<double>(base_every) / clamped));
    return std::clamp(scaled, 1, base_every);
}

// Lock-free adaptive speculation bridge connecting `strata::spec::SpecDepthCostController`
// with generate.cpp's decode loop and adaptive expert tier.
class AdaptiveSpecBridge {
public:
    AdaptiveSpecBridge() noexcept = default;

    void configure(int max_spec, double base_round_ms = 8.0, double per_draft_ms = 1.6) noexcept {
        const int clamped = std::clamp(max_spec, 1, strata::spec::SpecDepthCostController::kMaxSpec);
        strata::spec::SpecDepthCostController::Config cfg{};
        cfg.max_spec = clamped;
        if (std::isfinite(base_round_ms) && base_round_ms > 0.1) cfg.base_round_ms = base_round_ms;
        if (std::isfinite(per_draft_ms) && per_draft_ms > 0.05) cfg.per_draft_ms = per_draft_ms;
        controller_ = strata::spec::SpecDepthCostController(cfg);
        controller_.reset(clamped);
        max_spec_ = clamped;
        current_k_.store(clamped, std::memory_order_relaxed);
        rounds_.store(0, std::memory_order_relaxed);
        committed_tokens_.store(0, std::memory_order_relaxed);
        switches_.store(0, std::memory_order_relaxed);
    }

    bool enabled() const noexcept {
        return strata::spec::spec_adaptive_cost_enabled();
    }

    /// Observe one completed verify round and select next draft depth k in [1, max_spec].
    /// Target distribution & rejection sampling are untouched (Delta-KLD = 0.0).
    int observe_and_select(int proposed_k,
                           int accepted_drafts,
                           double round_ms,
                           double mtp_top1_conf = -1.0,
                           double suffix_hit_conf = -1.0) noexcept {
        const int k_prop = std::clamp(proposed_k, 1, max_spec_);
        const int acc = std::clamp(accepted_drafts, 0, k_prop);
        rounds_.fetch_add(1, std::memory_order_relaxed);
        committed_tokens_.fetch_add(static_cast<int64_t>(acc + 1), std::memory_order_relaxed);

        if (!enabled()) {
            current_k_.store(max_spec_, std::memory_order_relaxed);
            return max_spec_;
        }

        strata::spec::SpecDepthCostController::Observation obs{};
        obs.proposed_k = k_prop;
        obs.accepted_tokens = acc;
        obs.round_ms = round_ms;
        obs.mtp_top1_conf = mtp_top1_conf;
        obs.suffix_hit_conf = suffix_hit_conf;
        controller_.observe(obs);

        const auto dec = controller_.choose_depth(max_spec_);
        if (dec.switched) switches_.fetch_add(1, std::memory_order_relaxed);
        current_k_.store(dec.k, std::memory_order_relaxed);
        return dec.k;
    }

    int current_k() const noexcept { return current_k_.load(std::memory_order_relaxed); }
    int max_spec() const noexcept { return max_spec_; }
    int64_t rounds() const noexcept { return rounds_.load(std::memory_order_relaxed); }
    int64_t committed_tokens() const noexcept { return committed_tokens_.load(std::memory_order_relaxed); }
    int64_t switches() const noexcept { return switches_.load(std::memory_order_relaxed); }

    double effective_accepted_per_round() const noexcept {
        const int64_t r = rounds();
        return r > 0 ? static_cast<double>(committed_tokens()) / static_cast<double>(r) : 0.0;
    }

    int adapt_interval(int base_every) const noexcept {
        return effective_adapt_interval(base_every, effective_accepted_per_round());
    }

private:
    strata::spec::SpecDepthCostController controller_{};
    int max_spec_ = 4;
    std::atomic<int> current_k_{4};
    std::atomic<int64_t> rounds_{0};
    std::atomic<int64_t> committed_tokens_{0};
    std::atomic<int64_t> switches_{0};
};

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

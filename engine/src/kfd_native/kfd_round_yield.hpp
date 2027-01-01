// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::kfd {

// Request-local Tree32 policy: choose *branch fanout*, not physical verify
// rows. Greedy target traversal and the recorded M=32 IB are unchanged.
// Alternate both arms at startup; occasional probes and a bounded history
// let a long decode recover when its acceptance/cost regime changes.
class TreeRoundYield {
public:
    struct Arm {
        uint64_t rounds{}, tokens{};
        double wall_ms{};
    };
    [[nodiscard]] unsigned fanout() const noexcept {
        const auto a=total_[0].rounds,b=total_[1].rounds;
        if (a<4 || b<4) return a<=b ? 4u : 2u;
        if ((a+b)%16u==0u) return incumbent_==0 ? 2u : 4u;
        return incumbent_==0 ? 4u : 2u;
    }
    // Call only for complete, unforced, uncensored neural rounds. Observe
    // end-to-end compute wall time before network/detokenizer callbacks.
    void observe(unsigned selected, uint32_t committed, double ms) noexcept {
        if ((selected!=4 && selected!=2) || !committed || !std::isfinite(ms) || ms<=0) return;
        const size_t i=selected==4 ? 0u : 1u;
        auto& t=total_[i]; ++t.rounds; t.tokens+=committed; t.wall_ms+=ms;
        auto& h=hist_[i]; h.rows[h.next]={committed,ms}; h.next=(h.next+1)%h.rows.size();
        if(t.rounds<4 || total_[1-i].rounds<4)return;
        // Sum the small fixed windows rather than repeatedly subtracting an
        // evicted latency from a long-lived floating accumulator.
        if(rate(1-incumbent_)>1.05*rate(incumbent_))incumbent_=1-incumbent_;
    }
    [[nodiscard]] const Arm& totals(unsigned selected) const noexcept {
        return total_[selected==4 ? 0u : 1u];
    }
private:
    struct Sample { uint32_t tokens{}; double ms{}; };
    struct History {
        std::array<Sample,8> rows{};
        size_t next{};
    };
    [[nodiscard]] double rate(size_t i) const noexcept {
        uint64_t tokens=0;
        double ms=0;
        for (const auto& s : hist_[i].rows) {tokens+=s.tokens;ms+=s.ms;}
        return ms>0 ? static_cast<double>(tokens)/ms : 0.0;
    }
    std::array<Arm,2> total_{};
    std::array<History,2> hist_{};
    size_t incumbent_{};
};
} // namespace strata::kfd

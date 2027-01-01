// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <span>
#include <vector>

namespace strata::kfd::bench {
inline void write_ids(std::ostream& out, std::span<const int32_t> ids) {
    out << '[';
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out << ',';
        out << ids[i];
    }
    out << ']';
}

// Per 1024 *generated* IDs, including the first prediction. Completed rounds
// and their wall interval go to the completion bin only; emitted IDs go to
// their physical bin. This is not the sum of (overlapping) GPU stage timers.
struct Bin {
    uint64_t emitted{}, first{}, ordinary{}, forced{}, accepted{}, correction{};
    uint64_t rounds{}, proposed{}, verified{}, crossing_rounds{};
    double round_wall_ms{};
};
class RoundTrace {
    static constexpr uint64_t Width = 1024;
    uint64_t position_{};
    std::vector<Bin> bins_;
    using Counter = uint64_t Bin::*;
    void add(uint32_t n, Counter member) {
        while (n) {
            if (position_ % Width == 0) bins_.emplace_back();
            uint32_t live = std::min(n, static_cast<uint32_t>(Width - position_ % Width));
            bins_.back().*member += live;
            bins_.back().emitted += live;
            position_ += live;
            n -= live;
        }
    }
public:
    void first() { add(1,&Bin::first); }
    void forced() { add(1,&Bin::forced); }
    void ordinary() { add(1,&Bin::ordinary); }
    void round(uint32_t proposed, uint32_t verified, uint32_t accepted, uint32_t correction,
               uint32_t forced, double wall_ms) {
        const auto start = position_/Width;
        add(accepted,&Bin::accepted);
        add(correction,&Bin::correction);
        add(forced,&Bin::forced);
        auto& bin = bins_.back();
        ++bin.rounds;
        bin.proposed += proposed; bin.verified += verified;
        bin.crossing_rounds += (position_-1)/Width != start;
        bin.round_wall_ms += wall_ms;
    }
    [[nodiscard]] std::span<const Bin> bins() const { return bins_; }
};
inline void write_bins(std::ostream& out, std::span<const Bin> bins) {
    const auto precision=out.precision();
    out << '[' << std::setprecision(9);
    for(size_t i=0;i<bins.size();++i) {
        const auto& b=bins[i];
        if(i) out << ',';
        out << "{\"emitted\":" << b.emitted << ",\"first\":" << b.first
            << ",\"ordinary\":" << b.ordinary << ",\"forced\":" << b.forced
            << ",\"accepted\":" << b.accepted << ",\"correction\":" << b.correction
            << ",\"rounds\":" << b.rounds << ",\"proposed\":" << b.proposed
            << ",\"verified\":" << b.verified << ",\"crossing_rounds\":" << b.crossing_rounds
            << ",\"round_wall_ms\":" << b.round_wall_ms << '}';
    }
    out << ']';
    out.precision(precision);
}
} // namespace strata::kfd::bench

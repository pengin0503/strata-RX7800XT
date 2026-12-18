// Citron's conditional acceptance / expected yield idea, with a measured
// local cost table instead of moving the RX 7900 XTX Q4 seed to gfx1101.
#pragma once

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace strata::spec {

class Df2CalibratedPrefix {
public:
    static constexpr int kMaxWidth = 8;

    // Costs include draft, verify and commit; width includes the anchor.
    // Reject partial or ill-formed input rather than estimating unseen costs.
    bool load_costs(std::string_view table) {
        std::array<double, kMaxWidth> costs{};
        int n = 0;
        if (table.empty()) return false;
        for (;;) {
            const auto sep = table.find(',');
            const auto cell = table.substr(0, sep);
            if (n == kMaxWidth || cell.empty()) return false;
            double value = 0;
            const char* end = cell.data() + cell.size();
            const auto parsed = std::from_chars(cell.data(), end, value);
            if (parsed.ec != std::errc{} || parsed.ptr != end ||
                !std::isfinite(value) || value < 0.001 || value > 10000.0) return false;
            costs[n++] = value;
            if (sep == table.npos) break;
            table.remove_prefix(sep + 1);
        }
        if (n < 2) return false;
        *this = {};
        costs_ = costs;
        n_costs_ = n;
        return true;
    }

    int widths() const noexcept { return n_costs_; }
    uint64_t rounds() const noexcept { return rounds_; }

    int choose(int baseline, const float* confidence) const noexcept {
        if (!usable(baseline, confidence) || rounds_ < 12 || (completed_ & 15u) == 15u) return baseline;
        std::array<double, kMaxWidth> rate{};
        double survival = 1.0, expected = 1.0;
        rate[0] = 1.0 / costs_[0];
        for (int i = 1; i < baseline; ++i) {
            survival *= probability(confidence[i - 1]);
            expected += survival;
            rate[i] = expected / costs_[i];
        }
        int best = baseline;
        for (int width = 1; width < baseline; ++width)
            if (rate[width - 1] > rate[best - 1]) best = width;
        // Smaller windows are justified only by a nontrivial predicted gain.
        return rate[best - 1] > 1.03 * rate[baseline - 1] ? best : baseline;
    }

    // After the first rejected proposal, the rest of the draft follows a
    // different history. It supplies neither hits nor misses to calibration.
    void observe(int width, int accepted, const float* confidence) noexcept {
        if (accepted < 0 || accepted >= width || n_costs_ < 2) return;
        // Width one measures no proposal. Count it only for the periodic
        // baseline probe so changes in acceptance can still be detected.
        if (width == 1) { ++completed_; return; }
        if (!usable(width, confidence)) return;
        ++completed_;
        for (auto& v : hits_) v *= 0.97;
        for (auto& v : seen_) v *= 0.97;
        for (int i = 0; i < width - 1 && i <= accepted; ++i) {
            const int bin = bucket(confidence[i]);
            seen_[bin] += 1.0;
            hits_[bin] += i < accepted;
        }
        ++rounds_;
    }

    double probability(float p) const noexcept {
        if (!valid(p)) return 0.0;
        const int bin = bucket(p);
        return seen_[bin] != 0.0 ? (hits_[bin] + 6.0 * p) / (seen_[bin] + 6.0) : p;
    }

private:
    static bool valid(float p) noexcept { return p >= 0.0f && p <= 1.0f; }
    static int bucket(float p) noexcept { return p < 1.0f ? int(p * 8.0f) : 7; }
    bool usable(int width, const float* p) const noexcept {
        if (width < 2 || width > n_costs_ || !p) return false;
        for (int i = 0; i < width - 1; ++i) if (!valid(p[i])) return false;
        return true;
    }
    std::array<double, kMaxWidth> costs_{}, hits_{}, seen_{};
    int n_costs_ = 0;
    uint64_t rounds_ = 0, completed_ = 0;
};

} // namespace strata::spec

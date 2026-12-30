// Design-origin X24 (upstream v0.2.45/46 speculative_controller.hpp):
// choose the linear DFlash2 verification width by effective throughput
//   argmax_T [ E(T) - R * C(T) ]
// where E(T) is the expected number of committed tokens for width T, R is the
// recent measured effective rate (committed tok/ms), and C(T) is the measured
// end-to-end round cost (draft start -> verify -> commit) in milliseconds.
//
// Default-OFF opt-in: construction takes the enabled flag; when disabled,
// choose() always returns the baseline while observe() still records the
// unchosen widths' predictions for offline A/B analysis.  Swift's width cap is
// 6; uncalibrated, non-finite, out-of-range or tied states keep the baseline.
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace strata::spec {

class Df2EffectiveWidth {
public:
    static constexpr int kMaxWidth = 6;
    static constexpr int kBuckets = 8;
    static constexpr uint64_t kMinObserveRounds = 12;

    explicit Df2EffectiveWidth(bool enabled = false) noexcept : enabled_(enabled) {}

    /// Measured cost in milliseconds for widths 1..n (comma-separated).
    /// Partial or ill-formed tables are refused; costs must be finite and > 0.
    bool load_costs(std::string_view table) noexcept {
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
        costs_ = costs;
        n_costs_ = n;
        return true;
    }

    bool enabled() const noexcept { return enabled_ && n_costs_ >= 2; }
    uint64_t rounds() const noexcept { return rounds_; }
    double effective_rate() const noexcept { return rate_; }
    int widths() const noexcept { return n_costs_; }

    /// Return the width maximising E(T) - R * C(T) within the allowed common
    /// range [1, min(baseline, n_costs_, kMaxWidth)].  Before calibration, on
    /// non-finite inputs, or on a tie, the baseline is kept unchanged.
    int choose(int baseline, const float* confidence) const noexcept {
        if (!enabled() || !usable(baseline, confidence) || rounds_ < kMinObserveRounds ||
            !(rate_ > 0.0) || !std::isfinite(rate_))
            return baseline;
        const int max_t = std::min(baseline, std::min(n_costs_, kMaxWidth));
        double best_score = expected_committed(baseline, confidence) -
                            rate_ * costs_[static_cast<size_t>(baseline - 1)];
        if (!std::isfinite(best_score)) return baseline;
        int best = baseline;
        for (int t = 1; t <= max_t; ++t) {
            const double e = expected_committed(t, confidence);
            const double score = e - rate_ * costs_[static_cast<size_t>(t - 1)];
            // Strict improvement over the baseline only: ties (and noise-level
            // differences) keep the currently selected width.
            if (std::isfinite(score) && score > best_score + 1e-9) {
                best_score = score;
                best = t;
            }
        }
        return best;
    }

    /// Update the confidence calibration and the recent effective rate from a
    /// completed round.  Only the prefix up to the first rejected proposal is
    /// credited; after the first rejection the remaining drafts follow a
    /// different history and supply neither hits nor misses.
    void observe(int width, int accepted, const float* confidence, double round_ms) noexcept {
        if (n_costs_ < 2 || width < 1 || width > kMaxWidth || accepted < 0 || accepted >= width)
            return;
        if (!std::isfinite(round_ms) || round_ms <= 0.0) return;
        const double sample = static_cast<double>(accepted + 1) / round_ms;
        if (std::isfinite(sample) && sample > 0.0)
            rate_ = rate_ <= 0.0 ? sample : (0.8 * rate_ + 0.2 * sample);
        if (width < 2 || width > kMaxWidth || !valid_confidence(width, confidence)) return;
        ++rounds_;
        for (auto& v : hits_) v *= 0.97;
        for (auto& v : seen_) v *= 0.97;
        for (int i = 0; i < width - 1 && i <= accepted; ++i) {
            const int bin = bucket(confidence[i]);
            seen_[bin] += 1.0;
            hits_[bin] += (i < accepted) ? 1.0 : 0.0;
        }
    }

    double probability(float p) const noexcept {
        if (!valid(p)) return 0.0;
        const int bin = bucket(p);
        return seen_[bin] != 0.0 ? (hits_[bin] + 6.0 * static_cast<double>(p)) / (seen_[bin] + 6.0)
                                 : static_cast<double>(p);
    }

    double expected_committed(int width, const float* confidence) const noexcept {
        double e = 1.0, survival = 1.0;
        for (int i = 1; i < width; ++i) {
            survival *= probability(confidence[i - 1]);
            e += survival;
        }
        return e;
    }

private:
    static bool valid(float p) noexcept { return p >= 0.0f && p <= 1.0f; }
    static int bucket(float p) noexcept {
        if (!valid(p)) return 0;
        const int b = p < 1.0f ? static_cast<int>(p * static_cast<float>(kBuckets)) : kBuckets - 1;
        return b < 0 ? 0 : (b >= kBuckets ? kBuckets - 1 : b);
    }
    static bool valid_confidence(int width, const float* p) noexcept {
        if (p == nullptr || width < 2) return false;
        for (int i = 0; i < width - 1; ++i) if (!valid(p[i])) return false;
        return true;
    }
    bool usable(int width, const float* p) const noexcept {
        return width <= n_costs_ && width <= kMaxWidth && valid_confidence(width, p);
    }

    bool enabled_ = false;
    int n_costs_ = 0;
    std::array<double, kMaxWidth> costs_{};
    std::array<double, kBuckets> hits_{}, seen_{};
    uint64_t rounds_ = 0;
    double rate_ = 0.0;
};

}  // namespace strata::spec

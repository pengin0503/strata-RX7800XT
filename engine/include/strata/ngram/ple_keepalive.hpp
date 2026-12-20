#pragma once
#include <cmath>
namespace strata::ngram {
// All timestamps use the same monotonic microsecond clock. Caller serializes
// activity and decisions with the existing reader mutex.
class PleKeepaliveActivity {
public:
    bool issue(double now, double period, double window, bool demand_only) noexcept {
        if (!std::isfinite(now) || now < 0.0) return false;
        const bool rearm = !demand_only && std::isfinite(period) && period > 0.0 &&
                           (!(last_issue_ > 0.0) || !(now - last_issue_ <= window));
        last_issue_ = now;
        return rearm;
    }
    void demand(double now) noexcept {
        if (std::isfinite(now) && now >= 0.0) last_demand_ = now;
    }
    double due(double now, double last_read, double period, double window,
               bool error, bool demand_only) const noexcept {
        const double last = demand_only ? last_demand_ : last_issue_;
        if (!(period > 0.0) || !std::isfinite(period) || !std::isfinite(last_read) ||
            error || !(last > 0.0) || !(now - last <= window)) return -1;
        return last_read + period;
    }
    void clear() noexcept { last_issue_ = last_demand_ = 0; }
private:
    double last_issue_ = 0, last_demand_ = 0;
};
} // namespace strata::ngram

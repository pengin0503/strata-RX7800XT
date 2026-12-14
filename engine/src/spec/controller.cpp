// src/spec/controller.cpp - see include/strata/spec/controller.hpp.
#include "strata/spec/controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace strata::spec {
namespace {

constexpr double kMinStepMs = 1e-6;

inline double sanitize_nonneg(double v, double fallback = 0.0) noexcept {
    return (std::isfinite(v) && v >= 0.0) ? v : fallback;
}

inline double sanitize_unit(double v, double fallback = 0.0) noexcept {
    return std::isfinite(v) ? std::clamp(v, 0.0, 1.0) : fallback;
}

// Opt-in (default OFF): STRATA_SPEC_EWMA_FAST_THROTTLE=1 applies 2x asymmetric EWMA decay on
// rejections so hard prompts throttle draft depth down faster without hurting steady-state recovery.
bool ewma_fast_throttle_enabled() noexcept {
    const char* e = std::getenv("STRATA_SPEC_EWMA_FAST_THROTTLE");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

}  // namespace

double CostModel::step_ms(int k, bool mtp) const {
    const int k_eff = std::clamp(k, 0, K_MAX);
    const int n = k_eff + 1;   // guaranteed in [1, K_MAX + 1]
    const double dense = sanitize_nonneg(dense_ms) * sanitize_nonneg(dense_ratio[static_cast<size_t>(n - 1)]);
    // CPU misses: distinct experts grow as U(n); each extra token routed to a missed expert adds a fraction of a
    // read. Tokens per distinct expert = n / U(n)-ratio (U measured in units of one token's 10 experts).
    const double raw_u = distinct_ratio[static_cast<size_t>(n - 1)];
    const double u = std::isfinite(raw_u) ? std::max(kMinStepMs, raw_u) : 1.0;
    const double uses_per_expert = std::max(1.0, static_cast<double>(n) / u);
    const double hr = sanitize_unit(hit_rate, 0.0);
    const double extra = sanitize_nonneg(extra_use_cost);
    const double cpu = (1.0 - hr) * sanitize_nonneg(cpu_all_miss_ms) * u * (1.0 + extra * (uses_per_expert - 1.0));
    const double draft = static_cast<double>(k_eff) * sanitize_nonneg(mtp ? mtp_draft_ms : lookup_draft_ms);
    const double total = dense + cpu + sanitize_nonneg(sync_ms) + draft;
    // Overflow means prohibitively expensive, not a near-free winning window.
    if (!std::isfinite(total)) return (std::numeric_limits<double>::max)();
    return std::max(total, kMinStepMs);
}

Controller::Controller(CostModel cost, double min_gain, double ema)
    : cost_(cost),
      min_gain_((std::isfinite(min_gain) && min_gain >= 0.0) ? min_gain : 0.0),
      ema_((std::isfinite(ema) && ema > 0.0) ? std::clamp(ema, 1e-4, 1.0) : 0.05) {
    // Priors: MTP per-position acceptance from flyweight's measurement on this model (0.86 per draft); lookup by
    // match length from the offline replay (2026-09-23-suffix-lookup). Both are then learned per session.
    mtp_p_.fill(0.86);
    lookup_q_ = {0.35, 0.6, 0.8, 0.92};
}

double Controller::expected(const double* p, int k, bool same) {
    if (p == nullptr || k <= 0) return 1.0;
    const int k_eff = std::clamp(k, 0, K_MAX);
    double e = 1.0, run = 1.0;                                // the verify pass always commits one token
    for (int i = 0; i < k_eff; ++i) {
        const double raw = same ? p[0] : p[i];
        const double pi = sanitize_unit(raw, 0.0);
        run *= pi;
        e += run;
    }
    return std::isfinite(e) ? e : 1.0;
}

Choice Controller::choose(int lookup_available, int lookup_match, bool mtp_ready) const {
    Choice best;
    const double base_ms = cost_.step_ms(0, false);
    const double baseline = (std::isfinite(base_ms) && base_ms > 0.0) ? (1.0 / base_ms) : 0.0;
    best.tokens_per_ms = baseline;
    auto consider = [&](Source s, int k, double e) noexcept {
        if (!std::isfinite(e) || e <= 0.0) return;
        const double dt = cost_.step_ms(k, s == Source::Mtp);
        if (!std::isfinite(dt) || dt <= 0.0) return;
        const double rate = e / dt;
        if (std::isfinite(rate) && rate > best.tokens_per_ms) best = Choice{s, k, e, rate};
    };

    const int lk = std::clamp(lookup_available, 0, K_MAX);
    if (lk > 0) {
        const double q = sanitize_unit(lookup_q_[static_cast<size_t>(bucket(lookup_match))], 0.0);
        double e = 1.0, run = 1.0;
        for (int k = 1; k <= lk; ++k) {
            run *= q;
            e += run;
            consider(Source::Lookup, k, e);
        }
    }
    if (mtp_ready) {
        double e = 1.0, run = 1.0;
        for (int k = 1; k <= K_MAX; ++k) {
            const double pi = sanitize_unit(mtp_p_[static_cast<size_t>(k - 1)], 0.0);
            run *= pi;
            e += run;
            consider(Source::Mtp, k, e);
        }
    }
    if (best.source != Source::None && best.tokens_per_ms < baseline * (1.0 + min_gain_)) {
        Choice none;
        none.tokens_per_ms = baseline;
        return none;
    }
    return best;
}

void Controller::observe(const Choice& c, int accepted, int lookup_match) {
    if ((c.source != Source::Mtp && c.source != Source::Lookup) || c.k <= 0) return;
    const int k_eff = std::min(c.k, K_MAX);
    accepted = std::clamp(accepted, 0, k_eff);
    const bool fast_throttle = ewma_fast_throttle_enabled();
    const double alpha_reject = fast_throttle ? std::min(1.0, ema_ * 2.0) : ema_;
    // Positions 0..accepted-1 were accepted given their prefix; position `accepted` (if drafted) was rejected.
    const int seen = std::min(k_eff, accepted + 1);
    if (c.source == Source::Mtp) {
        for (int i = 0; i < seen; ++i) {
            const double hit = i < accepted ? 1.0 : 0.0;
            const double alpha = (hit == 0.0) ? alpha_reject : ema_;
            const double prev = sanitize_unit(mtp_p_[static_cast<size_t>(i)], 0.0);
            mtp_p_[static_cast<size_t>(i)] = sanitize_unit(prev + alpha * (hit - prev), 0.0);
        }
        // When a prefix rejects early on a hard prompt, deeper positions were never reached; gently pull any
        // stale over-optimistic deeper priors down toward the rejected position's updated rate to prevent
        // negative-speedup thrashing back to wide windows.
        if (accepted < k_eff) {
            const double anchor = sanitize_unit(mtp_p_[static_cast<size_t>(accepted)], 0.0);
            const double tail_alpha = fast_throttle ? std::min(1.0, ema_ * 1.5) : ema_;
            for (int i = accepted + 1; i < K_MAX; ++i) {
                const double prev = sanitize_unit(mtp_p_[static_cast<size_t>(i)], 0.0);
                if (prev > anchor) {
                    mtp_p_[static_cast<size_t>(i)] = sanitize_unit(prev + tail_alpha * (anchor - prev), 0.0);
                }
            }
        } else if (k_eff < K_MAX) {
            // Everything drafted was accepted: the positions beyond the window were never tested, so without this they
            // keep their prior forever and the window can never grow. Pull them toward the deepest observed rate.
            const double deepest = sanitize_unit(mtp_p_[static_cast<size_t>(k_eff - 1)], 0.0);
            for (int i = k_eff; i < K_MAX; ++i) {
                const double prev = sanitize_unit(mtp_p_[static_cast<size_t>(i)], 0.0);
                mtp_p_[static_cast<size_t>(i)] = sanitize_unit(prev + ema_ * (deepest - prev), 0.0);
            }
        }
    } else {
        const size_t b = static_cast<size_t>(bucket(lookup_match));
        double q = sanitize_unit(lookup_q_[b], 0.0);
        for (int i = 0; i < seen; ++i) {
            const double hit = i < accepted ? 1.0 : 0.0;
            const double alpha = (hit == 0.0) ? alpha_reject : ema_;
            q = sanitize_unit(q + alpha * (hit - q), 0.0);
        }
        lookup_q_[b] = q;
    }
}

}  // namespace strata::spec

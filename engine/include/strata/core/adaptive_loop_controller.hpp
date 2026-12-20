// engine/include/strata/core/adaptive_loop_controller.hpp
// Opt-in (default OFF) Phase-Aware & Entropy/Margin-Gated Adaptive Depth Controller
// for Titus `alesha-v3` (T_t in {1, 2, 3}) across Qwen4-35B-A3B (40L) and Qwen4-Flash (48L).
//
// Env vars (all default-OFF; OFF guarantees byte-identical T=1 or fixed-T behavior):
//   STRATA_ALESHA_V3_ADAPTIVE=1      Enable dynamic per-token pass selection T_t in {1..max_passes}
//   STRATA_ALESHA_V3_THINK_ONLY=1    Use T=max_passes inside <think>, auto-drop to T=1 outside <think>
//   STRATA_ALESHA_V3_ENTROPY_T2=1.2  Shannon entropy (nats) threshold to escalate T=1 -> T=2
//   STRATA_ALESHA_V3_ENTROPY_T3=2.2  Shannon entropy (nats) threshold to escalate T=2 -> T=3
//   STRATA_ALESHA_V3_MARGIN_T3=0.6   Top1-Top2 logit margin below which to escalate to T=3
//   STRATA_ALESHA_V3_HOLD_TOKENS=4   Minimum tokens to hold an escalated depth (anti-thrash hysteresis)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::core {

struct AdaptiveLoopConfig {
    bool enabled = false;
    bool think_only = false;
    int max_passes = 3;
    float entropy_t2 = 1.20f;   // nats (~3.3 effective choices)
    float entropy_t3 = 2.20f;   // nats (~9.0 effective choices)
    float margin_t3 = 0.60f;    // top1 - top2 logit margin below this triggers T=3
    int hold_tokens = 4;        // hysteresis hold window after escalation
};

inline AdaptiveLoopConfig adaptive_loop_config_from_env(int configured_max_passes = 3) noexcept {
    AdaptiveLoopConfig cfg{};
    cfg.max_passes = std::max(1, std::min(configured_max_passes, 3));
    if (const char* v = std::getenv("STRATA_ALESHA_V3_ADAPTIVE"); v && v[0] == '1') {
        cfg.enabled = true;
    }
    if (const char* v = std::getenv("STRATA_ALESHA_V3_THINK_ONLY"); v && v[0] == '1') {
        cfg.think_only = true;
        cfg.enabled = true;
        cfg.entropy_t2 = 0.0f;
    }
    if (const char* v = std::getenv("STRATA_ALESHA_V3_ENTROPY_T2"); v && v[0] != '\0') {
        char* end = nullptr;
        errno = 0;
        const float x = std::strtof(v, &end);
        if (end != v && *end == '\0' && errno == 0 && std::isfinite(x) && x >= 0.0f) cfg.entropy_t2 = x;
    }
    if (const char* v = std::getenv("STRATA_ALESHA_V3_ENTROPY_T3"); v && v[0] != '\0') {
        char* end = nullptr;
        errno = 0;
        const float x = std::strtof(v, &end);
        if (end != v && *end == '\0' && errno == 0 && std::isfinite(x) && x > cfg.entropy_t2) cfg.entropy_t3 = x;
    }
    if (cfg.entropy_t3 <= cfg.entropy_t2) cfg.entropy_t3 = cfg.entropy_t2 + 1.0f;
    if (const char* v = std::getenv("STRATA_ALESHA_V3_MARGIN_T3"); v && v[0] != '\0') {
        char* end = nullptr;
        errno = 0;
        const float x = std::strtof(v, &end);
        if (end != v && *end == '\0' && errno == 0 && std::isfinite(x) && x >= 0.0f) cfg.margin_t3 = x;
    }
    if (const char* v = std::getenv("STRATA_ALESHA_V3_HOLD_TOKENS"); v && v[0] != '\0') {
        char* end = nullptr;
        errno = 0;
        const long h = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && errno == 0 && h >= 0 && h <= 64) cfg.hold_tokens = static_cast<int>(h);
    }
    return cfg;
}

struct TokenUncertainty {
    float entropy_nats = 0.0f;
    float top1_top2_margin = 1e9f;
    float residual_rel_delta = 0.0f;  // optional ||h_pass0 - h_in|| / ||h_in||
};

/// Compute exact top-K truncated Shannon entropy (nats) and Top1-Top2 logit margin in O(K).
inline TokenUncertainty compute_topk_uncertainty(const float* topk_logits, size_t k) noexcept {
    TokenUncertainty u{};
    if (!topk_logits || k == 0) return u;
    float mx1 = -std::numeric_limits<float>::infinity();
    float mx2 = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < k; ++i) {
        const float v = topk_logits[i];
        if (!std::isfinite(v)) {
            u.entropy_nats = std::numeric_limits<float>::quiet_NaN();
            u.top1_top2_margin = 0.0f;
            return u;
        }
        if (v > mx1) {
            mx2 = mx1;
            mx1 = v;
        } else if (v > mx2) {
            mx2 = v;
        }
    }
    u.top1_top2_margin = (k >= 2 && std::isfinite(mx2)) ? (mx1 - mx2) : 1e9f;
    float sum_e = 0.0f;
    for (size_t i = 0; i < k; ++i) sum_e += std::exp(topk_logits[i] - mx1);
    if (!std::isfinite(sum_e) || sum_e <= 0.0f) return u;
    float h = 0.0f;
    const float inv = 1.0f / sum_e;
    for (size_t i = 0; i < k; ++i) {
        const float p = std::exp(topk_logits[i] - mx1) * inv;
        if (p > 1e-12f) h -= p * std::log(p);
    }
    u.entropy_nats = h;
    return u;
}

struct AdaptiveLoopStats {
    uint64_t t1_tokens = 0;
    uint64_t t2_tokens = 0;
    uint64_t t3_tokens = 0;

    double average_passes() const noexcept {
        const uint64_t tot = t1_tokens + t2_tokens + t3_tokens;
        if (tot == 0) return 1.0;
        return (static_cast<double>(t1_tokens) + 2.0 * static_cast<double>(t2_tokens) +
                3.0 * static_cast<double>(t3_tokens)) / static_cast<double>(tot);
    }
};

class AdaptiveLoopController {
public:
    explicit AdaptiveLoopController(AdaptiveLoopConfig cfg = {}) noexcept : cfg_(cfg) {
        cfg_.max_passes = std::max(1, std::min(cfg_.max_passes, 3));
    }

    /// Select number of alesha-v3 passes T_t in [1..cfg_.max_passes] for the next token.
    /// When cfg_.enabled == false, always returns fixed_passes unchanged (strict default-OFF).
    int select_passes(int fixed_passes, bool in_think_block, const TokenUncertainty& prev_u) noexcept {
        if (!cfg_.enabled) {
            record_(fixed_passes);
            return fixed_passes;
        }
        if (cfg_.think_only && !in_think_block) {
            held_passes_ = 1;
            hold_remaining_ = 0;
            record_(1);
            return 1;
        }

        int desired = 1;
        if (cfg_.think_only && in_think_block && cfg_.entropy_t2 <= 0.0f) {
            desired = cfg_.max_passes;
        } else {
            if (prev_u.entropy_nats >= cfg_.entropy_t3 || prev_u.top1_top2_margin <= cfg_.margin_t3) {
                desired = std::min(3, cfg_.max_passes);
            } else if (prev_u.entropy_nats >= cfg_.entropy_t2) {
                desired = std::min(2, cfg_.max_passes);
            } else {
                desired = 1;
            }
        }

        if (desired > held_passes_) {
            held_passes_ = desired;
            hold_remaining_ = cfg_.hold_tokens;
        } else if (desired == held_passes_ && held_passes_ > 1) {
            hold_remaining_ = cfg_.hold_tokens;
        } else if (hold_remaining_ > 0) {
            --hold_remaining_;
            desired = held_passes_;
        } else {
            held_passes_ = desired;
        }

        record_(desired);
        return desired;
    }

    const AdaptiveLoopStats& stats() const noexcept { return stats_; }
    void reset() noexcept {
        held_passes_ = 1;
        hold_remaining_ = 0;
        stats_ = {};
    }

private:
    void record_(int t) noexcept {
        if (t <= 1) ++stats_.t1_tokens;
        else if (t == 2) ++stats_.t2_tokens;
        else ++stats_.t3_tokens;
    }

    AdaptiveLoopConfig cfg_{};
    int held_passes_ = 1;
    int hold_remaining_ = 0;
    AdaptiveLoopStats stats_{};
};

}  // namespace strata::core

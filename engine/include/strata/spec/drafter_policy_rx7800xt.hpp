// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata / Strata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
//
// engine/include/strata/spec/drafter_policy_rx7800xt.hpp
//
// Self-contained C++17 header-only implementation of XeStrata's online
// statistical-separated block draft window calibration & drafter arbitration
// (ported from XeStrata commits 97ec779 & f6828f7, plus drafter_policy.hpp/.cpp),
// tailored for AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM).
//
// Key RX 7800 XT invariants enforced by this header:
//   1. Default OFF opt-in guard (`enabled = false` by default; env
//      `STRATA_ONLINE_DRAFTER_POLICY` requires exact `"1"`).
//   2. Hard Linear-Only invariant for 30-layer GDN (61.4 MiB recurrent state):
//      `VerifyTopology::TreeVerify` is unconditionally rejected.
//   3. Complete statistical separation between MTP (`dq_*`, `dq_*_d_`, `mtp_tok_`)
//      and parallel block drafters (`df2_dq_*`, `df2_dq_*_d_`, `df2_tok_`) with
//      per-depth empirical-Bayes shrinkage calibration.
//   4. `cost_steps_` EWMA step tracking + weighted PAVA monotonic projection for
//      both `cost_ms(t)` and `block_cost_ms(t)` without cross-bias across 0-step
//      (Copy), 1-step (parallel block), and (t-1)-step (MTP) drafters.
//   5. Global maximization of `E(t) / block_cost_ms(t)` with 1.5% hysteresis
//      anchored around cold-start `df2_window(probs, max_t, fallback_conf)`.

#ifndef STRATA_SPEC_DRAFTER_POLICY_RX7800XT_HPP
#define STRATA_SPEC_DRAFTER_POLICY_RX7800XT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>

namespace strata::spec::rx7800xt {

// ============================================================================
// 1. Hardware, Guard & Calibration Constants
// ============================================================================

inline constexpr const char* kGpuName = "RX 7800 XT";
inline constexpr const char* kGpuArch = "gfx1101";
inline constexpr int kGdnRecurrentLayers = 30;
inline constexpr double kGdnRecurrentStateMiB = 61.4;
inline constexpr bool kAllowTreeVerifyForGdn = false;

inline constexpr const char* kOnlineDrafterPolicyEnvVar = "STRATA_ONLINE_DRAFTER_POLICY";
inline constexpr const char* kSwiftTaskDraftVocabEnvVar = "STRATA_SWIFT_TASK_DRAFT_VOCAB";
inline constexpr const char* kSwiftSamHybridEnvVar = "STRATA_SWIFT_SAM_HYBRID";

inline constexpr double kBlockHysteresisFactor = 1.015;  // 1.5% hysteresis around df2_window anchor

// ============================================================================
// 2. Enumerations, Opt-In Guard & Linear-Only Invariant
// ============================================================================

enum class VerifyTopology : std::uint8_t {
    LinearChain = 0,  ///< Linear chain / block verification (required for 30-layer GDN)
    TreeVerify = 1,   ///< Speculative tree verification (FORBIDDEN on 30-layer GDN)
};

enum class PolicyStatus : std::uint8_t {
    Ok = 0,
    RejectedDisabledByDefault = 1,
    RejectedTreeVerifyOnGdn = 2,
    RejectedInvalidInput = 3,
};

using EnvLookupFn = const char* (*)(const char*);

inline const char* default_env_lookup(const char* name) noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    return name != nullptr ? std::getenv(name) : nullptr;
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
}

/// Strict opt-in parser: returns true ONLY when the env var equals exact "1".
inline bool is_online_policy_env_enabled(EnvLookupFn lookup = default_env_lookup) noexcept {
    if (lookup == nullptr) return false;
    const char* v = lookup(kOnlineDrafterPolicyEnvVar);
    return v != nullptr && std::strcmp(v, "1") == 0;
}

namespace detail {
inline bool ascii_ieq(const char* s, const char* lower_target) noexcept {
    if (s == nullptr || lower_target == nullptr) return false;
    while (*s != '\0' && *lower_target != '\0') {
        unsigned char c = static_cast<unsigned char>(*s);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        if (static_cast<char>(c) != *lower_target) return false;
        ++s;
        ++lower_target;
    }
    return *s == '\0' && *lower_target == '\0';
}
}  // namespace detail

/// Dynamic opt-in parser for `STRATA_SWIFT_TASK_DRAFT_VOCAB` (never static-const cached, never presence-only).
inline bool is_swift_task_draft_vocab_env_enabled(EnvLookupFn lookup = default_env_lookup) noexcept {
    if (lookup == nullptr) return false;
    const char* v = lookup(kSwiftTaskDraftVocabEnvVar);
    if (v == nullptr || v[0] == '\0') return false;
    return detail::ascii_ieq(v, "1") || detail::ascii_ieq(v, "auto") || detail::ascii_ieq(v, "on") ||
           detail::ascii_ieq(v, "true") || detail::ascii_ieq(v, "ja") || detail::ascii_ieq(v, "japanese") ||
           detail::ascii_ieq(v, "code") || detail::ascii_ieq(v, "ja_code") || detail::ascii_ieq(v, "ja-code") ||
           detail::ascii_ieq(v, "jacode") || detail::ascii_ieq(v, "general") || detail::ascii_ieq(v, "en");
}

/// Dynamic opt-in parser for `STRATA_SWIFT_SAM_HYBRID` (never static-const cached, never presence-only).
inline bool is_swift_sam_hybrid_env_enabled(EnvLookupFn lookup = default_env_lookup) noexcept {
    if (lookup == nullptr) return false;
    const char* v = lookup(kSwiftSamHybridEnvVar);
    if (v == nullptr || v[0] == '\0') return false;
    return detail::ascii_ieq(v, "1") || detail::ascii_ieq(v, "on") || detail::ascii_ieq(v, "true");
}

/// Hard Linear-Only invariant for 30-layer GDN: unconditionally rejects Tree-Verify.
inline PolicyStatus validate_linear_only_topology(VerifyTopology topology,
                                                  int gdn_layers = kGdnRecurrentLayers) noexcept {
    if (gdn_layers < 0) return PolicyStatus::RejectedInvalidInput;
    if (topology == VerifyTopology::TreeVerify) {
        if (!kAllowTreeVerifyForGdn || gdn_layers > 0) {
            return PolicyStatus::RejectedTreeVerifyOnGdn;
        }
    }
    return PolicyStatus::Ok;
}

// ============================================================================
// 3. Cold-Start Static Block Window Helper (`df2_window` / `df2_default_conf`)
// ============================================================================

/// Cold-start DFlash2 / BDraft2 window: 1 + the drafts whose selector-probability
/// product stays at or above `conf` (up to `cap`).
/// `conf <= 0`: full `cap`. Non-finite or out-of-range probabilities are clamped to [0, 1].
inline int df2_window(const float* probs, int cap, double conf) noexcept {
    if (cap <= 1) return 1;
    if (!(conf > 0.0) || probs == nullptr) return cap;
    int t = 1;
    double chain = 1.0;
    while (t < cap) {
        const double raw_p = static_cast<double>(probs[t - 1]);
        const double p = std::isfinite(raw_p) ? std::clamp(raw_p, 0.0, 1.0) : 0.0;
        chain *= p;
        if (chain < conf) break;
        ++t;
    }
    return t;
}

/// Slot-aware cold-start confidence threshold (XeStrata window_rule.hpp).
inline double df2_default_conf(long long slots) noexcept {
    if (slots >= 12000) return 0.35;
    if (slots >= 7500) return 0.50;
    if (slots >= 3000) return 0.70;
    return 0.80;
}

// ============================================================================
// 4. Weighted Pool Adjacent Violators Algorithm (PAVA)
// ============================================================================

/// Exact weighted L2 projection onto monotone non-decreasing sequences.
inline void pava_nondecreasing(const double* val, const double* wt, int n, double* out) noexcept {
    if (n <= 0 || val == nullptr || wt == nullptr || out == nullptr) return;
    constexpr int kStackCap = 32;
    const int lim = (std::min)(n, kStackCap);
    double blk_v[kStackCap] = {};
    double blk_w[kStackCap] = {};
    int blk_c[kStackCap] = {};
    int nb = 0;
    for (int i = lim; i < n; ++i) {
        out[i] = std::isfinite(val[i]) ? val[i] : 0.0;
    }
    for (int i = 0; i < lim; ++i) {
        double v = std::isfinite(val[i]) ? val[i] : 0.0;
        double w = (std::isfinite(wt[i]) && wt[i] > 0.0) ? wt[i] : 1.0;
        int c = 1;
        while (nb > 0 && blk_v[nb - 1] > v) {
            const double nw = blk_w[nb - 1] + w;
            v = (blk_v[nb - 1] * blk_w[nb - 1] + v * w) / nw;
            w = nw;
            c += blk_c[nb - 1];
            --nb;
        }
        blk_v[nb] = v;
        blk_w[nb] = w;
        blk_c[nb] = c;
        ++nb;
    }
    int pos = 0;
    for (int b = 0; b < nb; ++b) {
        for (int j = 0; j < blk_c[b]; ++j) {
            out[pos++] = blk_v[b];
        }
    }
}

// ============================================================================
// 5. Online Statistical-Separated Block Draft Window Policy (RX 7800 XT)
// ============================================================================

struct OnlinePolicyConfig {
    bool enabled = false;  ///< Default OFF opt-in guard
    int max_t = 8;         ///< Default verify window cap (1..kMaxT)
    double margin = 0.03;  ///< Lookup-vs-neural margin
    VerifyTopology topology = VerifyTopology::LinearChain;
    int gdn_recurrent_layers = kGdnRecurrentLayers;
    bool cost_aware_always = false;  ///< true = always cost-aware, false = auto (ctx >= 6144)
    bool cost_aware_off = false;     ///< true = disable cost-aware fast-init / outlier guard
};

struct BlockWindowResult {
    PolicyStatus status = PolicyStatus::Ok;
    int window = 1;
    int fallback_window = 1;
    bool used_online_calibration = false;
};

struct SamHybridResult {
    PolicyStatus status = PolicyStatus::Ok;
    bool bypass_neural = false;
    int window = 1;
    double sam_rate = 0.0;
    double neural_rate = 0.0;
};

class OnlineDraftPolicy {
public:
    static constexpr int kMaxT = 16;
    static constexpr int kCopyMaxRows = 64;
    static constexpr int kCtxBuckets = 3;  // [0, 6K), [6K, 24K), [24K, +inf)
    static constexpr int kCostBucket = 1;
    static constexpr int kBuckets = 4;     // lookup match-length buckets
    static constexpr int kProbes = 3;
    static constexpr int kExplorePeriod = 250;

    static constexpr double kCostAlpha = 0.1;
    static constexpr double kTokAlpha = 0.05;
    static constexpr double kDecay = 0.97;
    static constexpr double kPriorN = 4.0;
    static constexpr double kDraftPrior = 0.70;
    static constexpr double kDf2DraftPrior = 0.76;
    static constexpr double kDf2PriorMeanP = 0.82;
    static constexpr double kDf2WarmRounds = 8.0;
    static constexpr double kMonoBlendPriorN = 6.0;
    static constexpr double kBlockBlendPriorN = 2.0;
    static constexpr double kDepthPriorN = 3.0;
    static constexpr double kMonoHuberFloorMs = 0.25;
    static constexpr double kMonoHuberRel = 0.35;

    struct MonoCycleModel {
        double t_base = 0.0;
        double t_draft = 0.0;
        double t_verify = 0.0;
        double n = 0.0;
    };

    struct SeparatedStatsSnapshot {
        double dq_ok = 0.0;
        double dq_p = 0.0;
        double dq_n = 0.0;
        double df2_dq_ok = 0.0;
        double df2_dq_p = 0.0;
        double df2_dq_n = 0.0;
        double df2_rounds = 0.0;
        double rounds = 0.0;
    };

    explicit OnlineDraftPolicy(OnlinePolicyConfig cfg = OnlinePolicyConfig{}) noexcept
        : cfg_(cfg),
          max_t_(std::clamp(cfg.max_t, 1, kMaxT)),
          margin_((std::isfinite(cfg.margin) && cfg.margin >= 0.0) ? cfg.margin : 0.0) {
        if (cfg_.cost_aware_off) {
            mode_ = Mode::kOff;
        } else if (cfg_.cost_aware_always) {
            mode_ = Mode::kOn;
        } else {
            mode_ = Mode::kAuto;
        }
    }

    static OnlineDraftPolicy from_env(OnlinePolicyConfig base_cfg = OnlinePolicyConfig{},
                                      EnvLookupFn lookup = default_env_lookup) noexcept {
        base_cfg.enabled = is_online_policy_env_enabled(lookup);
        return OnlineDraftPolicy(base_cfg);
    }

    bool enabled() const noexcept { return cfg_.enabled; }
    void set_enabled(bool on) noexcept { cfg_.enabled = on; }
    VerifyTopology topology() const noexcept { return cfg_.topology; }
    int max_t() const noexcept { return max_t_; }
    int context_bucket() const noexcept { return bk_; }
    double rounds() const noexcept { return rounds_; }
    double df2_rounds() const noexcept { return df2_rounds_; }
    MonoCycleModel mono_model() const noexcept { return mono_[static_cast<std::size_t>(bk_)]; }

    /// Validate that both opt-in guard and Linear-Only GDN invariant hold.
    PolicyStatus check_ready(VerifyTopology req_topology) const noexcept {
        const PolicyStatus topo_status =
            validate_linear_only_topology(req_topology, cfg_.gdn_recurrent_layers);
        if (topo_status != PolicyStatus::Ok) return topo_status;
        const PolicyStatus cfg_topo_status =
            validate_linear_only_topology(cfg_.topology, cfg_.gdn_recurrent_layers);
        if (cfg_topo_status != PolicyStatus::Ok) return cfg_topo_status;
        if (!cfg_.enabled) return PolicyStatus::RejectedDisabledByDefault;
        return PolicyStatus::Ok;
    }

    PolicyStatus check_ready() const noexcept { return check_ready(cfg_.topology); }

    /// Monotone sub-linear verify scaling feature phi(B): phi(1) = 0, phi(2) = 1.
    static double verify_phi(int verify_rows) noexcept {
        static constexpr double kPhiLut[kMaxT + 1] = {
            0.0,
            0.0,
            1.0,
            1.8025009252216604,
            2.5442106516410505,
            3.2490095854249419,
            3.9275751511588215,
            4.585942053541797,
            5.2279729761982372,
            5.8563427837825017,
            6.4730078399237794,
            7.0794578438413787,
            7.6768628595491561,
            8.2661647945220107,
            8.8481372252475854,
            9.4234261266311599,
            9.9925785346989837,
        };
        if (verify_rows <= 1) return 0.0;
        if (verify_rows <= kMaxT) return kPhiLut[static_cast<std::size_t>(verify_rows)];
        return std::pow(static_cast<double>(verify_rows - 1), 0.85);
    }

    static int ctx_bucket(std::int64_t pos) noexcept {
        return pos < 6144 ? 0 : (pos < 24576 ? 1 : 2);
    }

    static int match_bucket(int match) noexcept {
        return match < 6 ? 0 : (match < 12 ? 1 : (match < 24 ? 2 : 3));
    }

    static double prior_tokens(int t) noexcept {
        return 1.0 + kDraftPrior * static_cast<double>((std::max)(1, t) - 1);
    }

    bool cost_aware() const noexcept {
        return mode_ == Mode::kOn || (mode_ == Mode::kAuto && ctx_bucket(pos_) >= kCostBucket);
    }

    void set_context(std::int64_t pos) noexcept {
        pos_ = pos;
        const int b = cost_aware() ? ctx_bucket(pos) : 0;
        if (b == bk_) return;
        bk_ = b;
        fill_bucket(b);
    }

    /// Fixed cost table for repeatable runs or deterministic tests.
    void set_fixed_costs(const double* ms, int n, int bucket = 0) noexcept {
        if (bucket < 0 || bucket >= kCtxBuckets) return;
        fixed_ = true;
        for (int t = 1; t <= kMaxT; ++t) {
            const bool in = (ms != nullptr && t <= n && std::isfinite(ms[t - 1]) && ms[t - 1] > 0.0);
            cost_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)] =
                in ? ms[t - 1] : 0.0;
            cost_n_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)] =
                in ? 1e6 : 0.0;
            cost_steps_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)] =
                in ? static_cast<double>(t - 1) : 0.0;
        }
    }

    // ------------------------------------------------------------------------
    // Separated MTP vs Parallel Block Drafter Calibration (`dq_*` vs `df2_dq_*`)
    // ------------------------------------------------------------------------

    /// MTP global calibrated acceptance probability.
    double mtp_draft_q(float p) const noexcept {
        return mtp_calib_.global_q(p, kDraftPrior, kDraftPrior);
    }

    /// MTP per-depth calibrated acceptance probability (empirical-Bayes shrinkage to MTP global).
    double mtp_draft_q_at(float p, int depth) const noexcept {
        return mtp_calib_.q_at(p, depth, kDraftPrior, kDraftPrior);
    }

    /// Parallel block drafter (`DFlash2`/`BDraft2`/`DSpark`/`DFly2`) per-depth calibrated
    /// conditional acceptance probability (strictly separated from MTP's calibration).
    double df2_draft_q_at(float p, int depth) const noexcept {
        return df2_calib_.q_at(p, depth, kDf2DraftPrior, kDf2PriorMeanP);
    }

    /// Observe MTP draft verification outcomes (updates ONLY MTP calibration).
    PolicyStatus observe_mtp_drafts(const float* probs, int t, int accepted,
                                    VerifyTopology req_topology = VerifyTopology::LinearChain) noexcept {
        const PolicyStatus st = check_ready(req_topology);
        if (st != PolicyStatus::Ok) return st;
        if (probs == nullptr || t <= 1) return PolicyStatus::RejectedInvalidInput;
        mtp_calib_.observe(probs, t, accepted);
        return PolicyStatus::Ok;
    }

    /// Observe parallel block drafter verification outcomes (updates ONLY DF2 calibration).
    PolicyStatus observe_df2_drafts(const float* probs, int t, int accepted,
                                    VerifyTopology req_topology = VerifyTopology::LinearChain) noexcept {
        const PolicyStatus st = check_ready(req_topology);
        if (st != PolicyStatus::Ok) return st;
        if (probs == nullptr || t <= 1) return PolicyStatus::RejectedInvalidInput;
        df2_rounds_ += 1.0;
        df2_calib_.observe(probs, t, accepted);
        return PolicyStatus::Ok;
    }

    // ------------------------------------------------------------------------
    // Step-Normalized Cost Tracking (`cost_steps_`) & PAVA Monotonic Projection
    // ------------------------------------------------------------------------

    /// Observe a verify round with explicit `draft_steps`:
    ///   - `0` for Copy / lookup (no neural draft passes)
    ///   - `1` for parallel 1-pass block drafter (`DFlash2` / `BDraft2` / `DSpark` / `DFly2`)
    ///   - `t - 1` (or `< 0` default) for sequential MTP drafter.
    PolicyStatus observe(bool lookup, int t, int accepted, int match, double round_ms,
                         int draft_steps = -1,
                         VerifyTopology req_topology = VerifyTopology::LinearChain) noexcept {
        const PolicyStatus st = check_ready(req_topology);
        if (st != PolicyStatus::Ok) return st;
        t = std::clamp(t, 1, kMaxT);
        const int acc = std::clamp(accepted, 0, t - 1);
        const int d_steps = draft_steps >= 0 ? draft_steps : (t - 1);
        if (std::isfinite(round_ms) && round_ms > 0.0) {
            add_cost(t, round_ms, d_steps);
            update_mono_model(bk_, t, d_steps, round_ms);
        }
        rounds_ += 1.0;
        if (lookup) {
            const int b = match_bucket(match);
            ok_[static_cast<std::size_t>(b)] =
                kDecay * ok_[static_cast<std::size_t>(b)] + static_cast<double>(acc);
            bad_[static_cast<std::size_t>(b)] =
                kDecay * bad_[static_cast<std::size_t>(b)] + (acc < t - 1 ? 1.0 : 0.0);
        } else if (draft_steps == 1) {
            const double got = static_cast<double>(acc) + 1.0;
            df2_tok_[static_cast<std::size_t>(t)] =
                df2_n_[static_cast<std::size_t>(t)] > 0.0
                    ? (1.0 - kTokAlpha) * df2_tok_[static_cast<std::size_t>(t)] + kTokAlpha * got
                    : got;
            df2_n_[static_cast<std::size_t>(t)] += 1.0;
        } else if (d_steps != 0) {
            const double got = static_cast<double>(acc) + 1.0;
            mtp_tok_[static_cast<std::size_t>(t)] =
                mtp_n_[static_cast<std::size_t>(t)] > 0.0
                    ? (1.0 - kTokAlpha) * mtp_tok_[static_cast<std::size_t>(t)] + kTokAlpha * got
                    : got;
            mtp_n_[static_cast<std::size_t>(t)] += 1.0;
        }
        return PolicyStatus::Ok;
    }

    double expected_neural_tokens(int t) const noexcept {
        t = std::clamp(t, 1, kMaxT);
        if (mtp_n_[static_cast<std::size_t>(t)] > 0.0) {
            return mtp_tok_[static_cast<std::size_t>(t)];
        }
        return prior_tokens(t);
    }

    double expected_block_tokens(int t) const noexcept {
        t = std::clamp(t, 1, kMaxT);
        if (df2_n_[static_cast<std::size_t>(t)] > 0.0) {
            return df2_tok_[static_cast<std::size_t>(t)];
        }
        return 1.0 + kDf2DraftPrior * static_cast<double>(t - 1);
    }

    /// Monotone-blended round cost (ms) for an MTP window of `t` rows (`t - 1` draft steps).
    double cost_ms(int t) const noexcept {
        t = std::clamp(t, 1, kMaxT);
        const std::size_t b = static_cast<std::size_t>(bk_);
        const std::size_t ti = static_cast<std::size_t>(t);
        if (!fixed_ && mono_policy_ && mono_[b].n > 0.0 && mono_cost_[b][ti] > 0.0) {
            return mono_cost_[b][ti];
        }
        if (cost_n_[b][ti] > 0.0) return cost_[b][ti];
        for (int u = t - 1; u >= 1; --u) {
            if (cost_n_[b][static_cast<std::size_t>(u)] > 0.0) {
                return cost_[b][static_cast<std::size_t>(u)] * kShape[ti] /
                       kShape[static_cast<std::size_t>(u)];
            }
        }
        double num = 0.0, den = 0.0;
        for (int u = 1; u <= kMaxT; ++u) {
            const std::size_t ui = static_cast<std::size_t>(u);
            if (cost_n_[b][ui] > 0.0) {
                const double w = (std::min)(cost_n_[b][ui], 20.0);
                num += w * cost_[b][ui] * kShape[ti] / kShape[ui];
                den += w;
            }
        }
        return den > 0.0 ? num / den : kShape[ti];
    }

    /// Monotone-blended round cost (ms) for a 1-pass parallel block drafter (`draft_steps = 1`).
    double block_cost_ms(int t) const noexcept {
        t = std::clamp(t, 1, kMaxT);
        double c[kMaxT] = {};
        compute_block_costs(t, c);
        return c[t - 1];
    }

    /// EWMA neural draft step count tracked at width `t` in the active context bucket.
    double tracked_cost_steps(int t) const noexcept {
        t = std::clamp(t, 1, kMaxT);
        return cost_steps_[static_cast<std::size_t>(bk_)][static_cast<std::size_t>(t)];
    }

    // ------------------------------------------------------------------------
    // Global E(t) / block_cost_ms(t) Maximization with 1.5% Hysteresis
    // ------------------------------------------------------------------------

    /// Checked block window selector enforcing default-OFF opt-in and Linear-Only GDN guard.
    BlockWindowResult select_block_window(
        const float* probs, int max_t, double fallback_conf,
        VerifyTopology req_topology = VerifyTopology::LinearChain) const noexcept {
        BlockWindowResult res;
        const int clamped_max_t = std::clamp(max_t, 1, kMaxT);
        const int fb_t = (clamped_max_t <= 1 || probs == nullptr)
                             ? 1
                             : std::clamp(df2_window(probs, clamped_max_t, fallback_conf), 1,
                                          clamped_max_t);
        res.fallback_window = fb_t;
        res.window = fb_t;

        const PolicyStatus st = check_ready(req_topology);
        if (st != PolicyStatus::Ok) {
            res.status = st;
            if (st != PolicyStatus::RejectedDisabledByDefault) res.window = 1;
            return res;
        }
        if (clamped_max_t <= 1 || probs == nullptr) {
            res.status = PolicyStatus::Ok;
            res.window = 1;
            return res;
        }

        const bool has_costs =
            fixed_ || (mono_policy_ && mono_[static_cast<std::size_t>(bk_)].n >= 4.0);
        if (df2_rounds_ < kDf2WarmRounds || !has_costs) {
            res.status = PolicyStatus::Ok;
            res.window = fb_t;
            res.used_online_calibration = false;
            return res;
        }

        double c[kMaxT] = {};
        compute_block_costs(clamped_max_t, c);

        int cap_t = clamped_max_t;
        if (!fixed_ && fallback_conf >= 0.65 && clamped_max_t >= 2) {
            const int ref_t = (std::min)(clamped_max_t, 4);
            const double per_row_rel = (c[ref_t - 1] - c[0]) /
                                       (static_cast<double>(ref_t - 1) * (std::max)(1e-3, c[0]));
            if (per_row_rel >= 0.09) cap_t = (std::min)(cap_t, fb_t);
        }

        double e_arr[kMaxT] = {};
        double h_arr[kMaxT] = {};
        e_arr[0] = 1.0;
        h_arr[0] = 1.0;
        int reach_t = 1;
        for (int t = 2; t <= cap_t; ++t) {
            const double q = df2_draft_q_at(probs[t - 2], t - 2);
            if (q <= 0.0) break;
            e_arr[t - 1] = e_arr[t - 2] + h_arr[t - 2] * q;
            h_arr[t - 1] = h_arr[t - 2] * q;
            reach_t = t;
        }

        const int anchor_t = (std::min)(fb_t, reach_t);
        int best_t = anchor_t;
        double best_rate = (e_arr[anchor_t - 1] / c[anchor_t - 1]) * kBlockHysteresisFactor;
        for (int t = 1; t <= reach_t; ++t) {
            const double rate = e_arr[t - 1] / c[t - 1];
            if (rate > best_rate) {
                best_rate = rate;
                best_t = t;
            }
        }
        if (!fixed_ && best_t < cap_t && explore_probe()) {
            const double q_next = df2_draft_q_at(probs[best_t - 1], best_t - 1);
            if (q_next > 0.0) ++best_t;
        }
        res.status = PolicyStatus::Ok;
        res.window = best_t;
        res.used_online_calibration = true;
        return res;
    }

    /// Convenience wrapper returning the chosen linear block window width (1..max_t).
    int block_window(const float* probs, int max_t, double fallback_conf) const noexcept {
        return select_block_window(probs, max_t, fallback_conf, cfg_.topology).window;
    }

    /// Estimated round cost (ms) for a 0-step SAM / Copy verify window (`draft_steps = 0`).
    double copy_cost_ms(int t) const noexcept {
        t = std::clamp(t, 1, kMaxT);
        const std::size_t b = static_cast<std::size_t>(bk_);
        const MonoCycleModel& m = mono_[b];
        if (!fixed_ && mono_policy_ && m.n > 0.0) {
            return (std::max)(1e-3, m.t_base + verify_phi(t) * m.t_verify);
        }
        return cost_ms(t);
    }

    /// Lookup/SAM acceptance rate estimate by match-length bucket.
    double lookup_rate(int match) const noexcept {
        static constexpr double kPriorLookupQ[kBuckets] = {0.75, 0.88, 0.93, 0.96};
        const std::size_t b = static_cast<std::size_t>(match_bucket(match));
        const double prior_ok = kPriorN * kPriorLookupQ[b];
        const double prior_bad = kPriorN * (1.0 - kPriorLookupQ[b]);
        return (ok_[b] + prior_ok) / (ok_[b] + bad_[b] + prior_ok + prior_bad);
    }

    /// Roadmap #11: RX 7800 XT SAM/Suffix hybrid arbitration (0-step copy vs neural MTP/DF2).
    /// Enforces both default-OFF opt-in and hard Linear-Only GDN invariant (`TreeVerify` rejected).
    SamHybridResult select_sam_hybrid_window(
        int neural_t, int sam_k, int sam_match, bool is_dflash2 = false,
        VerifyTopology req_topology = VerifyTopology::LinearChain) const noexcept {
        SamHybridResult res;
        res.window = std::clamp(neural_t, 1, max_t_);
        const PolicyStatus st = check_ready(req_topology);
        if (st != PolicyStatus::Ok) {
            res.status = st;
            if (st == PolicyStatus::RejectedTreeVerifyOnGdn) res.window = 1;
            return res;
        }
        const int skip_min = is_dflash2 ? 6 : 4;
        if (sam_k < 2 || sam_match < skip_min) return res;

        const double c_neural = is_dflash2 ? block_cost_ms(res.window) : cost_ms(res.window);
        const double e_neural = is_dflash2 ? expected_block_tokens(res.window) : expected_neural_tokens(res.window);
        res.neural_rate = c_neural > 0.0 ? (e_neural / c_neural) : 0.0;

        const double q = lookup_rate(sam_match);
        const int cap_k = (std::min)(sam_k, max_t_ - 1);
        double e = 1.0, qi = 1.0, best_rate = 0.0;
        int best_t = res.window;
        for (int k = 1; k <= cap_k; ++k) {
            qi *= q;
            e += qi;
            const double ck = copy_cost_ms(k + 1);
            const double rate = ck > 0.0 ? (e / ck) : 0.0;
            if (std::isfinite(rate) && rate > best_rate) {
                best_rate = rate;
                best_t = k + 1;
            }
        }
        res.sam_rate = best_rate;
        if (best_rate > res.neural_rate * (1.0 + margin_)) {
            res.bypass_neural = true;
            res.window = best_t;
        }
        return res;
    }

    SeparatedStatsSnapshot stats_snapshot() const noexcept {
        return SeparatedStatsSnapshot{
            mtp_calib_.ok, mtp_calib_.p, mtp_calib_.n,
            df2_calib_.ok, df2_calib_.p, df2_calib_.n, df2_rounds_, rounds_,
        };
    }

private:
    enum class Mode : std::uint8_t { kOff, kOn, kAuto };

    static constexpr double kShape[kMaxT + 1] = {
        0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6,
        3.95, 4.3, 4.65, 5.0, 5.35, 5.7, 6.05, 6.4};

    bool explore_probe() const noexcept {
        if (fixed_ || rounds_ < static_cast<double>(kExplorePeriod)) return false;
        return (static_cast<std::uint64_t>(rounds_) % static_cast<std::uint64_t>(kExplorePeriod)) ==
               0u;
    }

    void fill_bucket(int b) noexcept {
        const std::size_t bi = static_cast<std::size_t>(b);
        bool any = false;
        for (int t = 1; t <= kMaxT && !any; ++t) {
            any = cost_n_[bi][static_cast<std::size_t>(t)] > 0.0;
        }
        if (any) return;
        for (int d = 1; d < kCtxBuckets; ++d) {
            const int candidates[2] = {b - d, b + d};
            for (int o : candidates) {
                if (o < 0 || o >= kCtxBuckets) continue;
                const std::size_t oi = static_cast<std::size_t>(o);
                bool has = false;
                for (int t = 1; t <= kMaxT && !has; ++t) {
                    has = cost_n_[oi][static_cast<std::size_t>(t)] > 0.0;
                }
                if (!has) continue;
                for (int t = 1; t <= kMaxT; ++t) {
                    const std::size_t ti = static_cast<std::size_t>(t);
                    cost_[bi][ti] = cost_[oi][ti];
                    cost_steps_[bi][ti] = cost_steps_[oi][ti];
                    cost_n_[bi][ti] = fixed_ ? cost_n_[oi][ti] : (std::min)(cost_n_[oi][ti], 1.0);
                    mono_cost_[bi][ti] = mono_cost_[oi][ti];
                }
                mono_[bi] = mono_[oi];
                if (!fixed_) mono_[bi].n = (std::min)(mono_[oi].n, 1.0);
                return;
            }
        }
    }

    void add_cost(int t, double round_ms, int draft_steps) noexcept {
        if (fixed_) return;
        const std::size_t b = static_cast<std::size_t>(bk_);
        const std::size_t ti = static_cast<std::size_t>(t);
        const double ds = static_cast<double>((std::max)(0, draft_steps));
        double w = 1.0;
        double sample_ms = round_ms;
        if (cost_aware() && cost_n_[b][ti] >= kProbes && cost_[b][ti] > 0.0 &&
            (round_ms / cost_[b][ti]) > 3.0) {
            w = 0.1;
        } else if (draft_steps == 1 && mode_ != Mode::kOff) {
            const MonoCycleModel& m = mono_[b];
            if (cost_n_[b][ti] >= 2.0 && cost_[b][ti] > 0.0 && (round_ms / cost_[b][ti]) > 2.5) {
                w = 0.1;
            } else if (cost_n_[b][ti] <= 0.0 && m.n >= 2.0) {
                const double pred = m.t_base + m.t_draft + verify_phi(t) * m.t_verify;
                if (pred > 0.0 && std::isfinite(pred) && (round_ms / pred) > 2.5) {
                    // First-use HIPGraph capture spike on a newly visited block width:
                    // clamp initial seed near prediction to avoid poisoning the width.
                    sample_ms = 1.35 * pred;
                    w = 0.25;
                }
            }
        }
        const bool fast_init = cost_aware() || (draft_steps == 1 && mode_ != Mode::kOff);
        const double alpha =
            fast_init ? (std::max)(kCostAlpha * w, w / (cost_n_[b][ti] + w)) : kCostAlpha;
        const bool has = cost_n_[b][ti] > 0.0;
        cost_[b][ti] = has ? (1.0 - alpha) * cost_[b][ti] + alpha * sample_ms : sample_ms;
        cost_steps_[b][ti] = has ? (1.0 - alpha) * cost_steps_[b][ti] + alpha * ds : ds;
        cost_n_[b][ti] += w;
    }

    void update_mono_model(int b, int verify_rows, int draft_steps, double round_ms) noexcept {
        if (!mono_policy_ || fixed_ || !(round_ms > 0.0) || !std::isfinite(round_ms)) return;
        const int B = std::clamp(verify_rows, 1, kCopyMaxRows);
        const int d = (std::max)(0, draft_steps);
        const double phi = verify_phi(B);
        MonoCycleModel& m = mono_[static_cast<std::size_t>(b)];
        if (m.n <= 0.0) {
            const bool parallel_or_copy = (d <= 1 && B >= 2);
            const double shape =
                parallel_or_copy
                    ? (1.0 + 0.12 * static_cast<double>(d) + 0.09 * phi)
                    : (B <= kMaxT ? kShape[static_cast<std::size_t>(B)]
                                  : (kShape[kMaxT] + 0.35 * static_cast<double>(B - kMaxT)));
            m.t_base = (std::max)(1e-3, round_ms / (std::max)(1.0, shape));
            const double rem = (std::max)(0.0, round_ms - m.t_base);
            const double denom = phi + 0.25 * static_cast<double>(d);
            if (denom > 0.0) {
                m.t_verify = rem / denom;
                m.t_draft = 0.25 * m.t_verify;
            } else {
                m.t_verify = 0.15 * m.t_base;
                m.t_draft = 0.0;
            }
            m.n = 1.0;
        } else {
            const double dd = static_cast<double>(d);
            const double pred = m.t_base + dd * m.t_draft + phi * m.t_verify;
            const double res = round_ms - pred;
            const double delta =
                (std::max)(kMonoHuberFloorMs, kMonoHuberRel * (std::max)(1e-3, pred));
            const double clipped = std::clamp(res, -delta, delta);
            const double norm2 = 1.0 + dd * dd + phi * phi;
            const double eta = (std::max)(0.06, 1.0 / (m.n + 2.0));
            const double step = eta * clipped / norm2;
            m.t_base = (std::max)(1e-3, m.t_base + step);
            m.t_draft = (std::max)(0.0, m.t_draft + step * dd);
            m.t_verify = (std::max)(0.0, m.t_verify + step * phi);
            m.n += 1.0;
        }
        rebuild_mono_table(b);
    }

    void rebuild_mono_table(int b) noexcept {
        const std::size_t bi = static_cast<std::size_t>(b);
        const MonoCycleModel& m = mono_[bi];
        if (m.n <= 0.0) return;
        double raw[kMaxT] = {};
        double wt[kMaxT] = {};
        for (int t = 1; t <= kMaxT; ++t) {
            const std::size_t ti = static_cast<std::size_t>(t);
            const double target_steps = static_cast<double>(t - 1);
            const double param = m.t_base + target_steps * m.t_draft + verify_phi(t) * m.t_verify;
            const double nt = cost_n_[bi][ti];
            const double cw =
                (nt > 0.0 && cost_[bi][ti] > 0.0) ? (nt / (nt + kMonoBlendPriorN)) : 0.0;
            const double emp = (std::max)(
                1e-3, cost_[bi][ti] + (target_steps - cost_steps_[bi][ti]) * m.t_draft);
            raw[t - 1] = cw > 0.0 ? ((1.0 - cw) * param + cw * emp) : param;
            wt[t - 1] = nt + kMonoBlendPriorN;
        }
        double mono_out[kMaxT] = {};
        pava_nondecreasing(raw, wt, kMaxT, mono_out);
        for (int t = 1; t <= kMaxT; ++t) {
            mono_cost_[bi][static_cast<std::size_t>(t)] = (std::max)(1e-3, mono_out[t - 1]);
        }
    }

    void compute_block_costs(int max_t, double* out_ms) const noexcept {
        const int n = std::clamp(max_t, 1, kMaxT);
        const std::size_t b = static_cast<std::size_t>(bk_);
        const MonoCycleModel& m = mono_[b];
        if (fixed_ || !mono_policy_ || m.n <= 0.0) {
            for (int t = 1; t <= n; ++t) {
                out_ms[t - 1] = cost_ms(t);
                if (t > 1) out_ms[t - 1] = (std::max)(out_ms[t - 1], out_ms[t - 2]);
            }
            return;
        }
        const double base_1 = (std::max)(1e-3, m.t_base + m.t_draft);
        const bool steep_verify = (m.t_verify / base_1) >= 0.14;
        double param_arr[kMaxT] = {};
        double raw[kMaxT] = {};
        double wt[kMaxT] = {};
        int first_seen = -1;
        int last_seen = -1;
        for (int t = 1; t <= n; ++t) {
            const std::size_t ti = static_cast<std::size_t>(t);
            const double param = base_1 + verify_phi(t) * m.t_verify;
            param_arr[t - 1] = param;
            const double nt = cost_n_[b][ti];
            const bool has_emp = nt > 0.0 && cost_[b][ti] > 0.0;
            const double cw = has_emp ? (nt / (nt + kBlockBlendPriorN)) : 0.0;
            const double emp =
                (std::max)(1e-3, cost_[b][ti] + (1.0 - cost_steps_[b][ti]) * m.t_draft);
            if (has_emp) {
                raw[t - 1] = (1.0 - cw) * param + cw * emp;
                if (first_seen < 0) first_seen = t - 1;
                last_seen = t - 1;
            } else if (last_seen >= 0) {
                const double param_step = param - param_arr[last_seen];
                const double linear_step =
                    (steep_verify && last_seen >= 1)
                        ? ((std::max)(0.0, (raw[last_seen] - raw[first_seen]) /
                                             static_cast<double>(
                                                 (std::max)(1, last_seen - first_seen))) *
                           static_cast<double>(t - 1 - last_seen))
                        : 0.0;
                raw[t - 1] = (std::max)(1e-3, raw[last_seen] + (std::max)(param_step, linear_step));
            } else {
                raw[t - 1] = param;
            }
            wt[t - 1] = nt + kBlockBlendPriorN;
        }
        if (first_seen > 0) {
            for (int i = 0; i < first_seen; ++i) {
                raw[i] = (std::max)(1e-3, raw[first_seen] - (param_arr[first_seen] - param_arr[i]));
            }
        }
        double mono_out[kMaxT] = {};
        pava_nondecreasing(raw, wt, n, mono_out);
        for (int t = 1; t <= n; ++t) {
            out_ms[t - 1] = (std::max)(1e-3, mono_out[t - 1]);
        }
    }

    OnlinePolicyConfig cfg_{};
    int max_t_ = 8;
    double margin_ = 0.03;
    Mode mode_ = Mode::kAuto;
    std::int64_t pos_ = 0;
    int bk_ = 0;
    bool mono_policy_ = true;
    bool fixed_ = false;
    double rounds_ = 0.0;

    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> cost_{};
    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> cost_n_{};
    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> cost_steps_{};
    struct DraftCalib {
        double ok = 0.0;
        double p = 0.0;
        double n = 0.0;
        std::array<double, kMaxT> ok_d{};
        std::array<double, kMaxT> p_d{};
        std::array<double, kMaxT> n_d{};

        double global_q(float raw_p, double prior_ok_rate, double prior_mean_p) const noexcept {
            const double pd = std::isfinite(raw_p) ? std::clamp(static_cast<double>(raw_p), 0.0, 1.0) : 0.0;
            const double calib = (ok + kPriorN * prior_ok_rate) / (p + kPriorN * prior_mean_p);
            return std::clamp(pd * calib, 0.0, 1.0);
        }
        double q_at(float raw_p, int depth, double prior_ok_rate, double prior_mean_p) const noexcept {
            const double pd = std::isfinite(raw_p) ? std::clamp(static_cast<double>(raw_p), 0.0, 1.0) : 0.0;
            const double global_calib = (ok + kPriorN * prior_ok_rate) / (p + kPriorN * prior_mean_p);
            double calib = global_calib;
            if (depth >= 0 && depth < kMaxT && n_d[static_cast<std::size_t>(depth)] > 0.0) {
                const double prior_p = kDepthPriorN * prior_mean_p;
                const auto di = static_cast<std::size_t>(depth);
                calib = (ok_d[di] + prior_p * global_calib) / (p_d[di] + prior_p);
            }
            return std::clamp(pd * calib, 0.0, 1.0);
        }
        void observe(const float* probs, int t, int accepted) noexcept {
            const int acc = (std::max)(0, accepted);
            ok *= kDecay;
            p *= kDecay;
            n *= kDecay;
            const int max_d = (std::min)(t - 1, kMaxT);
            for (int d = 0; d < max_d && d <= acc; ++d) {
                const double raw_p = static_cast<double>(probs[d]);
                const double pd = std::isfinite(raw_p) ? std::clamp(raw_p, 0.0, 1.0) : 0.0;
                const double hit = d < acc ? 1.0 : 0.0;
                const auto di = static_cast<std::size_t>(d);
                n += 1.0;
                p += pd;
                ok += hit;
                ok_d[di] = ok_d[di] * kDecay + hit;
                p_d[di] = p_d[di] * kDecay + pd;
                n_d[di] = n_d[di] * kDecay + 1.0;
            }
        }
    };

    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> mono_cost_{};
    std::array<MonoCycleModel, kCtxBuckets> mono_{};

    std::array<double, kMaxT + 1> mtp_tok_{};
    std::array<double, kMaxT + 1> mtp_n_{};
    std::array<double, kMaxT + 1> df2_tok_{};
    std::array<double, kMaxT + 1> df2_n_{};
    std::array<double, kBuckets> ok_{};
    std::array<double, kBuckets> bad_{};

    DraftCalib mtp_calib_{};
    DraftCalib df2_calib_{};
    double df2_rounds_ = 0.0;
};

// ============================================================================
// 6. Request-Level Drafter Bandit & Intra-Request Switch (from drafter_policy)
// ============================================================================

/// Request-level MTP vs DFlash2/block-drafter bandit keyed by (prompt kind, depth bucket).
class RequestDrafterBandit {
public:
    enum Arm { First = 0, Second = 1, Mtp = First, Df2 = Second };
    static constexpr int kArms = 2;
    static constexpr int kDepthBuckets = 4;  // [0,2K) [2K,8K) [8K,32K) [32K,...)
    static constexpr int kMinTokens = 48;
    static constexpr std::size_t kMaxCells = 1024u;

    explicit RequestDrafterBandit(bool enabled = false, double second_margin = 0.99,
                                  int min_tokens = kMinTokens) noexcept
        : enabled_(enabled),
          second_margin_((std::isfinite(second_margin) && second_margin > 0.0) ? second_margin : 0.99),
          min_tokens_((std::max)(1, min_tokens)) {}

    bool enabled() const noexcept { return enabled_; }
    void set_enabled(bool on) noexcept { enabled_ = on; }

    static std::uint64_t kind_of(const std::int64_t* ids, std::int64_t n) noexcept {
        std::uint64_t key = 14695981039346656037ull;
        if (ids == nullptr || n <= 1) return key;
        const std::int64_t lim = (std::min<std::int64_t>)(n, 33);
        for (std::int64_t i = 1; i < lim; ++i) {
            key = (key ^ static_cast<std::uint64_t>(ids[i])) * 1099511628211ull;
        }
        return key;
    }

    static int depth_bucket(std::int64_t pos) noexcept {
        if (pos < 2048) return 0;
        if (pos < 8192) return 1;
        if (pos < 32768) return 2;
        return 3;
    }

    Arm choose(std::uint64_t kind, std::int64_t pos, bool second_avail,
               VerifyTopology topology = VerifyTopology::LinearChain) {
        if (!enabled_ || !second_avail || topology == VerifyTopology::TreeVerify) {
            return First;
        }
        auto it = cells_.find(kind);
        if (it == cells_.end()) {
            if (cells_.size() >= kMaxCells) return prior_;
            it = cells_.emplace(kind, Cell{}).first;
        }
        Cell& c = it->second;
        Bucket& b = c.b[static_cast<std::size_t>(depth_bucket(pos))];
        const Arm first_explore = prior_;
        const Arm second_explore = prior_ == First ? Second : First;
        if (b.n[first_explore] < 2) return first_explore;
        if (b.n[second_explore] < 2) return second_explore;
        const double t0 = b.tps[Mtp];
        const double t1 = b.tps[Df2];
        const bool df_better = t1 >= second_margin_ * t0;
        const int every = (t0 > 0.0 && std::fabs(t1 / t0 - 1.0) < 0.04) ? 6 : 12;
        const std::int64_t r = b.reqs++;
        const bool explore = (r % every) == (every - 1);
        if (explore) return df_better ? Mtp : Df2;
        return df_better ? Df2 : Mtp;
    }

    void observe(std::uint64_t kind, std::int64_t pos, Arm arm, std::int64_t committed,
                 double decode_ms, VerifyTopology topology = VerifyTopology::LinearChain) {
        if (!enabled_ || topology == VerifyTopology::TreeVerify) return;
        if (committed < min_tokens_ || !std::isfinite(decode_ms) || decode_ms <= 0.0 ||
            static_cast<int>(arm) < 0 || static_cast<int>(arm) >= kArms) {
            return;
        }
        const double speed = static_cast<double>(committed) / (decode_ms / 1000.0);
        if (!std::isfinite(speed) || speed <= 0.0) return;
        auto it = cells_.find(kind);
        if (it == cells_.end()) {
            if (cells_.size() >= kMaxCells) return;
            it = cells_.emplace(kind, Cell{}).first;
        }
        Cell& c = it->second;
        ++c.reqs;
        Bucket& b = c.b[static_cast<std::size_t>(depth_bucket(pos))];
        double& cur = b.tps[arm];
        cur = b.n[arm] == 0 ? speed : 0.7 * cur + 0.3 * speed;
        ++b.n[arm];
    }

    double tps(std::uint64_t kind, std::int64_t pos, Arm arm) const noexcept {
        if (static_cast<int>(arm) < 0 || static_cast<int>(arm) >= kArms) return 0.0;
        auto it = cells_.find(kind);
        if (it == cells_.end()) return 0.0;
        return it->second.b[static_cast<std::size_t>(depth_bucket(pos))].tps[arm];
    }

    std::int64_t requests(std::uint64_t kind) const noexcept {
        auto it = cells_.find(kind);
        return it == cells_.end() ? 0 : it->second.reqs;
    }

private:
    struct Bucket {
        double tps[kArms] = {0.0, 0.0};
        int n[kArms] = {0, 0};
        std::int64_t reqs = 0;
    };
    struct Cell {
        Bucket b[kDepthBuckets];
        std::int64_t reqs = 0;
    };
    bool enabled_ = false;
    double second_margin_ = 0.99;
    int min_tokens_ = kMinTokens;
    Arm prior_ = First;
    std::map<std::uint64_t, Cell> cells_;
};

/// Intra-request DFlash2 <-> MTP switcher with exponential backoff re-probing.
class IntraRequestHybridSwitch {
public:
    static constexpr int kBaseGap = 8;
    static constexpr int kMaxGap = 32;
    static constexpr double kDefaultMinAcc = 2.0;

    struct Stats {
        std::int64_t switches_to_mtp = 0;
        std::int64_t switches_to_df2 = 0;
        std::int64_t reprobes = 0;
    };

    explicit IntraRequestHybridSwitch(bool enabled = false) noexcept : enabled_(enabled) {}

    bool enabled() const noexcept { return enabled_; }
    void set_enabled(bool on) noexcept { enabled_ = on; }

    void reset(bool start_df2, bool is_moe, double min_acc = -1.0) noexcept {
        is_moe_ = is_moe;
        using_df2_ = start_df2;
        probing_ = false;
        min_acc_ = (std::isfinite(min_acc) && min_acc > 0.0) ? std::clamp(min_acc, 0.25, 7.0)
                                                             : kDefaultMinAcc;
        dfl_ema_ = start_df2 ? (std::max)(min_acc_ + 1.0, 3.0) : min_acc_ * 0.75;
        warmup_ = start_df2 ? 2 : 0;
        gap_ = kBaseGap;
        mtp_steps_ = 0;
    }

    bool pick_df2() noexcept {
        if (!enabled_) return using_df2_;
        if (using_df2_) return true;
        if (mtp_steps_ >= gap_) {
            probing_ = true;
            mtp_steps_ = 0;
            return true;
        }
        return false;
    }

    void observe_df2(int accepted) noexcept {
        if (!enabled_) return;
        const double acc = static_cast<double>((std::max)(0, accepted));
        dfl_ema_ = 0.75 * dfl_ema_ + 0.25 * acc;
        if (probing_) {
            probing_ = false;
            ++stats_.reprobes;
            if (acc >= min_acc_ || dfl_ema_ >= min_acc_) {
                using_df2_ = true;
                gap_ = kBaseGap;
                warmup_ = 1;
                ++stats_.switches_to_df2;
            } else {
                using_df2_ = false;
                gap_ = is_moe_ ? kBaseGap : (std::min)(kMaxGap, gap_ * 2);
            }
            return;
        }
        if (warmup_ > 0) {
            --warmup_;
            return;
        }
        if (using_df2_ && dfl_ema_ < min_acc_) {
            using_df2_ = false;
            gap_ = kBaseGap;
            mtp_steps_ = 0;
            ++stats_.switches_to_mtp;
        }
    }

    void observe_mtp() noexcept {
        if (!enabled_) return;
        ++mtp_steps_;
    }

    bool using_df2() const noexcept { return using_df2_; }
    bool probing() const noexcept { return probing_; }
    double ema() const noexcept { return dfl_ema_; }
    int gap() const noexcept { return gap_; }
    const Stats& stats() const noexcept { return stats_; }

private:
    bool enabled_ = false;
    bool is_moe_ = false;
    bool using_df2_ = true;
    bool probing_ = false;
    double min_acc_ = kDefaultMinAcc;
    double dfl_ema_ = 3.0;
    int warmup_ = 2;
    int gap_ = kBaseGap;
    int mtp_steps_ = 0;
    Stats stats_{};
};

}  // namespace strata::spec::rx7800xt

#endif  // STRATA_SPEC_DRAFTER_POLICY_RX7800XT_HPP

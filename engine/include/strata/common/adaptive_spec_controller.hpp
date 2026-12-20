// include/strata/common/adaptive_spec_controller.hpp
//
// Pure C++17 header-only unified speculative decoding controller across:
//   - Qwen4 MTP (including Swift Qwen4 Heretic IQ3_XXS + MTP Q4 + 95K JA/Code)
//   - Gemma4 4L G-MTP
//   - MiniCPM5 5L DSpark
//
// Features:
//   1. Opt-in default-OFF environment guards (dynamic std::getenv, never cached):
//      - STRATA_RX7800XT_ADAPTIVE_SPEC (master switch)
//      - STRATA_SWIFT_DYN_SPEC_DEPTH (Swift cost-aware dynamic depth K in 1..6)
//      - Aliases: STRATA_MINICPM5_DSPARK, STRATA_GEMMA4_MTP_OPT,
//                 STRATA_ADAPTIVE_DRAFT_WIDTH, STRATA_PHASE_AWARE_SAMPLING
//   2. AdaptiveDraftWidthController:
//      - Short-output guard (max_new_tokens <= 16 -> draft_n = 0, bypasses drafter)
//      - EMA acceptance tracker (al_ema = 0.85 * ema + 0.15 * accepted)
//      - Hybrid RAM-spill step-down (MiniCPM5 7 -> 5/4, Gemma4 26B 3 -> 2, Qwen4 3 -> 2)
//   3. PhaseAwareTempController:
//      - Shared <think>...</think> and <|channel>thought...<channel| state machine
//      - think_temp = 0.9, answer_temp = 0.6
//      - bound_accepted() clamping speculative verify windows on phase transitions
//   4. verify_speculative_lossless():
//      - Lossless greedy & stochastic rejection-sampling verifier (Delta-KLD = 0.0 invariant)
//      - Hardened against NaN/Inf probabilities, negative weights, and invalid temperature
//   5. SwiftDynamicSpecDepthController:
//      - Cost-aware dynamic speculative depth K (1..6) combining unbiased geometric EWMA
//        acceptance rate, measured round verification cost (including partial-residency
//        miss overhead), and draft-head entropy/confidence with anti-oscillation hysteresis.
#ifndef STRATA_COMMON_ADAPTIVE_SPEC_CONTROLLER_HPP
#define STRATA_COMMON_ADAPTIVE_SPEC_CONTROLLER_HPP

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace strata::common {

// -----------------------------------------------------------------------------
// 1. Opt-in default-OFF environment guards
// -----------------------------------------------------------------------------

namespace detail {

inline bool parse_truthy_cstr(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    if (v[1] == '\0') {
        return v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' || v[0] == 'T';
    }
    auto lower_eq = [](const char* s, const char* target) noexcept -> bool {
        while (*s != '\0' && *target != '\0') {
            if (static_cast<char>(std::tolower(static_cast<unsigned char>(*s))) != *target) return false;
            ++s;
            ++target;
        }
        return *s == '\0' && *target == '\0';
    };
    return lower_eq(v, "on") || lower_eq(v, "true") || lower_eq(v, "yes");
}

inline bool env_is_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

inline bool env_is_truthy(const char* name) noexcept {
    return parse_truthy_cstr(std::getenv(name));
}

inline int env_int_clamped(const char* name, int fallback, int lo, int hi) noexcept {
    if (lo > hi) std::swap(lo, hi);
    const int clamped_fb = std::clamp(fallback, lo, hi);
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return clamped_fb;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' ||
        parsed < static_cast<long long>(std::numeric_limits<int>::min()) ||
        parsed > static_cast<long long>(std::numeric_limits<int>::max())) {
        return clamped_fb;
    }
    return std::clamp(static_cast<int>(parsed), lo, hi);
}

inline double env_double_clamped(const char* name, double fallback, double lo, double hi) noexcept {
    if (lo > hi) std::swap(lo, hi);
    const double clamped_fb = std::isfinite(fallback) ? std::clamp(fallback, lo, hi) : lo;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return clamped_fb;
    char* end = nullptr;
    const double parsed = std::strtod(v, &end);
    if (end == v || *end != '\0' || !std::isfinite(parsed)) {
        return clamped_fb;
    }
    return std::clamp(parsed, lo, hi);
}

inline double sanitize_prob(double p) noexcept {
    return (std::isfinite(p) && p > 0.0) ? p : 0.0;
}

inline double sanitize_unit_draw(double u) noexcept {
    return std::isfinite(u) ? std::clamp(u, 0.0, 1.0 - 1e-15) : 0.0;
}

}  // namespace detail

inline constexpr const char* kEnvAdaptiveSpec = "STRATA_RX7800XT_ADAPTIVE_SPEC";
inline constexpr const char* kEnvMiniCpm5DSpark = "STRATA_MINICPM5_DSPARK";
inline constexpr const char* kEnvGemma4MtpOpt = "STRATA_GEMMA4_MTP_OPT";
inline constexpr const char* kEnvAdaptiveDraftWidth = "STRATA_ADAPTIVE_DRAFT_WIDTH";
inline constexpr const char* kEnvPhaseAwareSampling = "STRATA_PHASE_AWARE_SAMPLING";
inline constexpr const char* kEnvSwiftDynSpecDepth = "STRATA_SWIFT_DYN_SPEC_DEPTH";
inline constexpr const char* kEnvSwiftDynSpecMinK = "STRATA_SWIFT_DYN_SPEC_MIN_K";
inline constexpr const char* kEnvSwiftDynSpecMaxK = "STRATA_SWIFT_DYN_SPEC_MAX_K";
inline constexpr const char* kEnvSwiftDynSpecHysteresis = "STRATA_SWIFT_DYN_SPEC_HYSTERESIS";
inline constexpr const char* kEnvSwiftDynSpecCooldown = "STRATA_SWIFT_DYN_SPEC_COOLDOWN";

struct AdaptiveSpecEnvConfig {
    bool master_enabled = false;
    bool minicpm5_dspark = false;
    bool gemma4_mtp_opt = false;
    bool adaptive_draft_width = false;
    bool phase_aware_sampling = false;
    bool swift_dyn_spec_depth = false;

    bool any_enabled() const noexcept {
        return master_enabled || minicpm5_dspark || gemma4_mtp_opt ||
               adaptive_draft_width || phase_aware_sampling || swift_dyn_spec_depth;
    }
};

/// Reads opt-in default-OFF environment guards dynamically (never cached).
inline AdaptiveSpecEnvConfig read_adaptive_spec_env() noexcept {
    AdaptiveSpecEnvConfig cfg;
    const bool master = detail::env_is_truthy(kEnvAdaptiveSpec);
    const bool dspark = detail::env_is_truthy(kEnvMiniCpm5DSpark);
    const bool gemma4 = detail::env_is_truthy(kEnvGemma4MtpOpt);

    cfg.master_enabled = master;
    cfg.minicpm5_dspark = dspark;
    cfg.gemma4_mtp_opt = gemma4;

    // Sub-feature guards default OFF; when unset they follow master/model aliases.
    if (detail::env_is_set(kEnvAdaptiveDraftWidth)) {
        cfg.adaptive_draft_width = detail::env_is_truthy(kEnvAdaptiveDraftWidth);
    } else {
        cfg.adaptive_draft_width = master || dspark || gemma4;
    }

    if (detail::env_is_set(kEnvPhaseAwareSampling)) {
        cfg.phase_aware_sampling = detail::env_is_truthy(kEnvPhaseAwareSampling);
    } else {
        cfg.phase_aware_sampling = master;
    }

    cfg.swift_dyn_spec_depth = detail::env_is_truthy(kEnvSwiftDynSpecDepth);

    return cfg;
}

inline bool is_adaptive_spec_enabled() noexcept {
    return read_adaptive_spec_env().any_enabled();
}

inline bool is_adaptive_draft_width_enabled() noexcept {
    return read_adaptive_spec_env().adaptive_draft_width;
}

inline bool is_phase_aware_sampling_enabled() noexcept {
    return read_adaptive_spec_env().phase_aware_sampling;
}

inline bool is_swift_dyn_spec_depth_enabled() noexcept {
    return detail::env_is_truthy(kEnvSwiftDynSpecDepth);
}

// -----------------------------------------------------------------------------
// 2. AdaptiveDraftWidthController
// -----------------------------------------------------------------------------

enum class SpecModelFamily {
    Qwen4Mtp,
    Gemma4GMtp,
    MiniCpm5DSpark,
    Custom
};

struct AdaptiveDraftConfig {
    SpecModelFamily family = SpecModelFamily::Qwen4Mtp;
    int min_n = 1;
    int max_n = 3;
    int initial_n = 3;

    // Hybrid RAM-spill step-down caps.
    int spill_max_n = 2;
    int severe_spill_max_n = 2;

    // Short-output guard: max_new_tokens <= short_output_guard_tokens -> draft_n = 0.
    int short_output_guard_tokens = 16;

    // EMA acceptance tracker: al_ema = (1 - ema_alpha) * al_ema + ema_alpha * accepted.
    double ema_retain = 0.85;
    double ema_alpha = 0.15;

    // Step-up / step-down thresholds expressed as fraction of current draft width.
    double step_up_ratio = 0.80;
    double step_down_ratio = 0.45;

    // Hysteresis: consecutive observations required before widening/shrinking.
    int step_up_patience = 2;
    int step_down_patience = 1;

    static AdaptiveDraftConfig for_family(SpecModelFamily fam) noexcept {
        AdaptiveDraftConfig c;
        c.family = fam;
        switch (fam) {
            case SpecModelFamily::MiniCpm5DSpark:
                c.min_n = 1;
                c.max_n = 7;
                c.initial_n = 7;
                c.spill_max_n = 5;
                c.severe_spill_max_n = 4;
                break;
            case SpecModelFamily::Gemma4GMtp:
                c.min_n = 1;
                c.max_n = 3;
                c.initial_n = 3;
                c.spill_max_n = 2;
                c.severe_spill_max_n = 2;
                break;
            case SpecModelFamily::Qwen4Mtp:
            case SpecModelFamily::Custom:
            default:
                c.min_n = 1;
                c.max_n = 3;
                c.initial_n = 3;
                c.spill_max_n = 2;
                c.severe_spill_max_n = 2;
                break;
        }
        return c;
    }
};

class AdaptiveDraftWidthController {
public:
    explicit AdaptiveDraftWidthController(AdaptiveDraftConfig cfg = {}) noexcept
        : cfg_(sanitize(cfg)) {
        reset();
    }

    static AdaptiveDraftWidthController for_family(SpecModelFamily fam) noexcept {
        return AdaptiveDraftWidthController(AdaptiveDraftConfig::for_family(fam));
    }

    void reset() noexcept {
        current_n_ = std::clamp(cfg_.initial_n, cfg_.min_n, effective_max_n());
        al_ema_ = static_cast<double>(current_n_) * 0.65;
        up_streak_ = 0;
        down_streak_ = 0;
        observations_ = 0;
    }

    /// Enables or clears hybrid RAM-spill step-down (e.g. MiniCPM5 7->5/4, Gemma4/Qwen4 3->2).
    void set_ram_spill(bool active, bool severe = false) noexcept {
        ram_spill_active_ = active;
        ram_spill_severe_ = active && severe;
        current_n_ = std::clamp(current_n_, cfg_.min_n, effective_max_n());
    }

    bool ram_spill_active() const noexcept { return ram_spill_active_; }
    bool ram_spill_severe() const noexcept { return ram_spill_severe_; }

    int effective_max_n() const noexcept {
        if (!ram_spill_active_) return cfg_.max_n;
        const int cap = ram_spill_severe_ ? cfg_.severe_spill_max_n : cfg_.spill_max_n;
        return std::clamp(cap, cfg_.min_n, cfg_.max_n);
    }

    /// Selects draft width for the next step.
    /// Short-output guard: if max_new_tokens <= 16, returns 0 (bypasses drafter).
    int select_draft_width(int max_new_tokens, int remaining_tokens = -1) const noexcept {
        if (max_new_tokens <= cfg_.short_output_guard_tokens) {
            return 0;
        }
        int n = std::clamp(current_n_, cfg_.min_n, effective_max_n());
        if (remaining_tokens >= 0) {
            if (remaining_tokens <= 1) return 0;
            n = (std::min)(n, remaining_tokens - 1);
        }
        return n;
    }

    /// Updates EMA acceptance tracker:
    ///   al_ema = 0.85 * ema + 0.15 * accepted
    /// and adjusts draft width within [min_n, effective_max_n()].
    void observe(int accepted, int drafted = -1) noexcept {
        const int clamped_accepted = (std::max)(0, accepted);
        const int ref_drafted = (drafted > 0) ? drafted : (std::max)(1, current_n_);
        const int bounded_accepted = (std::min)(clamped_accepted, ref_drafted);

        al_ema_ = cfg_.ema_retain * al_ema_ + cfg_.ema_alpha * static_cast<double>(bounded_accepted);
        if (!std::isfinite(al_ema_) || al_ema_ < 0.0) {
            al_ema_ = 0.0;
        }
        ++observations_;

        const int max_allowed = effective_max_n();
        const double up_thresh = static_cast<double>(current_n_) * cfg_.step_up_ratio;
        const double down_thresh = static_cast<double>(current_n_) * cfg_.step_down_ratio;

        if (al_ema_ >= up_thresh && current_n_ < max_allowed) {
            ++up_streak_;
            down_streak_ = 0;
            if (up_streak_ >= cfg_.step_up_patience) {
                current_n_ = (std::min)(max_allowed, current_n_ + 1);
                up_streak_ = 0;
            }
        } else if (al_ema_ < down_thresh && current_n_ > cfg_.min_n) {
            ++down_streak_;
            up_streak_ = 0;
            if (down_streak_ >= cfg_.step_down_patience) {
                current_n_ = (std::max)(cfg_.min_n, current_n_ - 1);
                down_streak_ = 0;
            }
        } else {
            up_streak_ = 0;
            down_streak_ = 0;
        }
    }

    int current_width() const noexcept { return current_n_; }
    double al_ema() const noexcept { return al_ema_; }
    uint64_t observations() const noexcept { return observations_; }
    const AdaptiveDraftConfig& config() const noexcept { return cfg_; }

private:
    static AdaptiveDraftConfig sanitize(AdaptiveDraftConfig cfg) noexcept {
        if (cfg.min_n < 0) cfg.min_n = 0;
        if (cfg.max_n < cfg.min_n) cfg.max_n = cfg.min_n;
        if (cfg.initial_n < cfg.min_n) cfg.initial_n = cfg.min_n;
        if (cfg.initial_n > cfg.max_n) cfg.initial_n = cfg.max_n;
        if (cfg.spill_max_n < cfg.min_n) cfg.spill_max_n = cfg.min_n;
        if (cfg.spill_max_n > cfg.max_n) cfg.spill_max_n = cfg.max_n;
        if (cfg.severe_spill_max_n < cfg.min_n) cfg.severe_spill_max_n = cfg.min_n;
        if (cfg.severe_spill_max_n > cfg.spill_max_n) cfg.severe_spill_max_n = cfg.spill_max_n;
        if (cfg.short_output_guard_tokens < 0) cfg.short_output_guard_tokens = 0;
        if (!std::isfinite(cfg.ema_alpha) || cfg.ema_alpha <= 0.0 || cfg.ema_alpha > 1.0) {
            cfg.ema_alpha = 0.15;
        }
        cfg.ema_retain = 1.0 - cfg.ema_alpha;
        if (!std::isfinite(cfg.step_up_ratio) || cfg.step_up_ratio <= 0.0 || cfg.step_up_ratio > 1.0) {
            cfg.step_up_ratio = 0.80;
        }
        if (!std::isfinite(cfg.step_down_ratio) || cfg.step_down_ratio < 0.0 || cfg.step_down_ratio > 1.0) {
            cfg.step_down_ratio = 0.45;
        }
        if (cfg.step_down_ratio > cfg.step_up_ratio) {
            cfg.step_down_ratio = cfg.step_up_ratio;
        }
        if (cfg.step_up_patience < 1) cfg.step_up_patience = 1;
        if (cfg.step_down_patience < 1) cfg.step_down_patience = 1;
        return cfg;
    }

    AdaptiveDraftConfig cfg_;
    int current_n_ = 3;
    double al_ema_ = 0.0;
    int up_streak_ = 0;
    int down_streak_ = 0;
    uint64_t observations_ = 0;
    bool ram_spill_active_ = false;
    bool ram_spill_severe_ = false;
};

// -----------------------------------------------------------------------------
// 3. PhaseAwareTempController
// -----------------------------------------------------------------------------

enum class DecodePhase {
    Answer,
    Think
};

struct PhaseTempConfig {
    double think_temp = 0.9;
    double answer_temp = 0.6;
    bool start_in_think = false;
};

/// Shared <think>...</think> and <|channel>thought...<channel| state machine
/// with speculative verify window clamping across phase boundaries.
class PhaseAwareTempController {
public:
    static constexpr std::string_view kThinkOpenTag = "<think>";
    static constexpr std::string_view kThinkCloseTag = "</think>";
    static constexpr std::string_view kChannelOpenTag = "<|channel>thought";
    static constexpr std::string_view kChannelCloseTag = "<channel|";

    explicit PhaseAwareTempController(PhaseTempConfig cfg = {}) noexcept
        : cfg_(sanitize_temp_cfg(cfg)),
          phase_(cfg.start_in_think ? DecodePhase::Think : DecodePhase::Answer) {}

    void reset(bool start_in_think = false) noexcept {
        phase_ = start_in_think ? DecodePhase::Think : DecodePhase::Answer;
        tail_buf_.clear();
        transition_count_ = 0;
    }

    void set_transition_token_ids(std::vector<int32_t> think_open_ids,
                                  std::vector<int32_t> think_close_ids) {
        think_open_ids_ = std::move(think_open_ids);
        think_close_ids_ = std::move(think_close_ids);
    }

    DecodePhase phase() const noexcept { return phase_; }

    double current_temp() const noexcept {
        return (phase_ == DecodePhase::Think) ? cfg_.think_temp : cfg_.answer_temp;
    }

    uint64_t transition_count() const noexcept { return transition_count_; }

    /// Advances the state machine by one committed token ID (when token IDs are registered).
    /// Returns true if a phase transition occurred.
    bool on_token_id(int32_t token_id) noexcept {
        if (phase_ == DecodePhase::Answer && contains_id(think_open_ids_, token_id)) {
            phase_ = DecodePhase::Think;
            tail_buf_.clear();
            ++transition_count_;
            return true;
        }
        if (phase_ == DecodePhase::Think && contains_id(think_close_ids_, token_id)) {
            phase_ = DecodePhase::Answer;
            tail_buf_.clear();
            ++transition_count_;
            return true;
        }
        return false;
    }

    /// Advances the state machine by a streamed text piece (handles tags split across tokens).
    /// Returns true if one or more phase transitions occurred within `piece`.
    bool on_text(std::string_view piece) {
        return advance_text(piece, phase_, tail_buf_, &transition_count_);
    }

    /// Clamps speculative verify acceptance when a phase transition occurs inside the draft window.
    /// Allows acceptance up to and including the transition token (index + 1), rejecting any
    /// subsequent tokens that were drafted under the previous phase's temperature.
    int bound_accepted(int proposed_accepted, bool phase_transition_occurred,
                       int transition_index) const noexcept {
        const int clamped = (std::max)(0, proposed_accepted);
        if (!phase_transition_occurred || transition_index < 0) return clamped;
        if (transition_index == (std::numeric_limits<int>::max)()) return clamped;
        return (std::min)(clamped, transition_index + 1);
    }

    /// Token-ID overload: inspects `draft_tokens[0 .. proposed_accepted - 1]` without mutating state
    /// and clamps accepted count at the first phase transition token (inclusive).
    int bound_accepted(int proposed_accepted, const std::vector<int32_t>& draft_tokens) const noexcept {
        const std::size_t max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
        const int sz = static_cast<int>(std::min(draft_tokens.size(), max_int));
        const int limit = (std::min)(std::max(0, proposed_accepted), sz);
        DecodePhase sim_phase = phase_;
        for (int i = 0; i < limit; ++i) {
            const int32_t tid = draft_tokens[static_cast<std::size_t>(i)];
            if (sim_phase == DecodePhase::Answer && contains_id(think_open_ids_, tid)) {
                return i + 1;
            }
            if (sim_phase == DecodePhase::Think && contains_id(think_close_ids_, tid)) {
                return i + 1;
            }
        }
        return limit;
    }

    /// Text-piece overload: simulates tag matching over `draft_pieces[0 .. proposed_accepted - 1]`
    /// without mutating state and clamps accepted count at the first phase transition (inclusive).
    int bound_accepted(int proposed_accepted,
                       const std::vector<std::string_view>& draft_pieces) const {
        const std::size_t max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
        const int sz = static_cast<int>(std::min(draft_pieces.size(), max_int));
        const int limit = (std::min)(std::max(0, proposed_accepted), sz);
        DecodePhase sim_phase = phase_;
        std::string sim_tail = tail_buf_;
        for (int i = 0; i < limit; ++i) {
            if (advance_text(draft_pieces[static_cast<std::size_t>(i)], sim_phase, sim_tail, nullptr)) {
                return i + 1;
            }
        }
        return limit;
    }

private:
    static bool advance_text(std::string_view piece, DecodePhase& phase,
                             std::string& tail_buf, uint64_t* transitions) {
        if (piece.empty()) return false;
        const DecodePhase start_phase = phase;
        tail_buf.append(piece.data(), piece.size());

        bool changed = false;
        std::size_t cursor = 0;
        while (cursor < tail_buf.size()) {
            const std::string_view rem(tail_buf.data() + cursor, tail_buf.size() - cursor);
            const bool in_answer = (phase == DecodePhase::Answer);
            const std::string_view t1 = in_answer ? kThinkOpenTag : kThinkCloseTag;
            const std::string_view t2 = in_answer ? kChannelOpenTag : kChannelCloseTag;
            const std::size_t p1 = rem.find(t1);
            const std::size_t p2 = rem.find(t2);
            if (p1 == std::string_view::npos && p2 == std::string_view::npos) break;
            if (p2 == std::string_view::npos || (p1 != std::string_view::npos && p1 <= p2)) {
                cursor += p1 + t1.size();
            } else {
                cursor += p2 + t2.size();
            }
            phase = in_answer ? DecodePhase::Think : DecodePhase::Answer;
            if (transitions != nullptr) ++(*transitions);
            changed = true;
        }

        if (cursor > 0) tail_buf.erase(0, cursor);
        constexpr std::size_t kMaxTagPrefix = kChannelOpenTag.size() - 1;
        if (tail_buf.size() > kMaxTagPrefix) {
            tail_buf.erase(0, tail_buf.size() - kMaxTagPrefix);
        }
        return changed || (phase != start_phase);
    }
    static PhaseTempConfig sanitize_temp_cfg(PhaseTempConfig cfg) noexcept {
        if (!std::isfinite(cfg.think_temp) || cfg.think_temp < 0.0) cfg.think_temp = 0.9;
        if (!std::isfinite(cfg.answer_temp) || cfg.answer_temp < 0.0) cfg.answer_temp = 0.6;
        return cfg;
    }

    static bool contains_id(const std::vector<int32_t>& ids, int32_t target) noexcept {
        return std::find(ids.begin(), ids.end(), target) != ids.end();
    }

    PhaseTempConfig cfg_;
    DecodePhase phase_ = DecodePhase::Answer;
    std::string tail_buf_;
    std::vector<int32_t> think_open_ids_;
    std::vector<int32_t> think_close_ids_;
    uint64_t transition_count_ = 0;
};

// -----------------------------------------------------------------------------
// 4. verify_speculative_lossless() — Delta-KLD = 0.0 invariant
// -----------------------------------------------------------------------------

struct SpecVerifyStep {
    int32_t draft_token = -1;
    /// Target probability distribution p(x) over vocab [0, vocab_size).
    std::vector<double> target_probs;
    /// Drafter probability distribution q(x) over vocab [0, vocab_size).
    /// If empty, treated as a point-mass delta distribution at `draft_token` (q(draft) = 1.0).
    std::vector<double> draft_probs;
};

struct SpecVerifyResult {
    int accepted_count = 0;          ///< Number of draft tokens accepted [0..k].
    bool all_accepted = false;       ///< True if all k drafts were accepted.
    int32_t correction_token = -1;   ///< Residual/target token on reject, or bonus token if all_accepted.
    bool has_bonus_token = false;    ///< True if bonus_probs was provided and all_accepted.
    std::vector<int32_t> emitted_tokens;  ///< Accepted drafts + correction/bonus token.
};

namespace detail {

inline int32_t argmax_prob(const std::vector<double>& probs) noexcept {
    if (probs.empty()) return -1;
    std::size_t best_idx = 0;
    double best_val = -1.0;
    bool found = false;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        const double p = probs[i];
        if (!std::isfinite(p) || p < 0.0) continue;
        if (!found || p > best_val) {
            best_val = p;
            best_idx = i;
            found = true;
        }
    }
    return static_cast<int32_t>(best_idx);
}

inline int32_t sample_categorical(const std::vector<double>& probs, double u) noexcept {
    if (probs.empty()) return -1;
    double sum = 0.0;
    for (double p : probs) {
        if (std::isfinite(p) && p > 0.0) sum += p;
    }
    if (!std::isfinite(sum) || sum <= 0.0) return 0;

    const double target = sanitize_unit_draw(u) * sum;
    double cum = 0.0;
    int32_t last_positive = 0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (std::isfinite(probs[i]) && probs[i] > 0.0) {
            last_positive = static_cast<int32_t>(i);
            cum += probs[i];
            if (target < cum) return last_positive;
        }
    }
    return last_positive;
}

inline int32_t sample_residual(const std::vector<double>& p,
                               const std::vector<double>& q,
                               int32_t point_mass_token,
                               double u) noexcept {
    if (p.empty()) return -1;
    const bool q_is_point_mass = q.empty();
    double sum = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const double p_i = sanitize_prob(p[i]);
        const double q_i = q_is_point_mass
                               ? (static_cast<int32_t>(i) == point_mass_token ? 1.0 : 0.0)
                               : (i < q.size() ? sanitize_prob(q[i]) : 0.0);
        const double diff = p_i - q_i;
        if (diff > 0.0) sum += diff;
    }
    if (!std::isfinite(sum) || sum <= 0.0) {
        return sample_categorical(p, u);
    }

    const double target = sanitize_unit_draw(u) * sum;
    double cum = 0.0;
    int32_t last_positive = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const double p_i = sanitize_prob(p[i]);
        const double q_i = q_is_point_mass
                               ? (static_cast<int32_t>(i) == point_mass_token ? 1.0 : 0.0)
                               : (i < q.size() ? sanitize_prob(q[i]) : 0.0);
        const double diff = p_i - q_i;
        if (diff > 0.0) {
            last_positive = static_cast<int32_t>(i);
            cum += diff;
            if (target < cum) return last_positive;
        }
    }
    return last_positive;
}

}  // namespace detail

/// Converts raw logits into normalized probabilities using temperature `temp` (> 0).
/// Hardened against NaN, +Inf, -Inf logits and invalid temperatures.
inline std::vector<double> logits_to_probs(const std::vector<float>& logits, double temp = 1.0) {
    std::vector<double> probs(logits.size(), 0.0);
    if (logits.empty()) return probs;
    const double raw_inv_t = (std::isfinite(temp) && temp > 0.0) ? (1.0 / temp) : 1.0;
    const double inv_t = std::isfinite(raw_inv_t) ? raw_inv_t : (std::numeric_limits<double>::max)();

    std::size_t pos_inf_count = 0;
    double max_val = -std::numeric_limits<double>::infinity();
    bool has_finite = false;
    auto is_pos_overflow = [inv_t](float x) noexcept -> bool {
        if (std::isnan(x)) return false;
        if (std::isinf(x)) return x > 0.0f;
        const double v = static_cast<double>(x) * inv_t;
        return !std::isfinite(v) && v > 0.0;
    };

    for (float x : logits) {
        if (std::isnan(x)) continue;
        if (is_pos_overflow(x)) {
            ++pos_inf_count;
            continue;
        }
        if (std::isinf(x)) continue;
        const double v = static_cast<double>(x) * inv_t;
        if (std::isfinite(v)) {
            if (!has_finite || v > max_val) {
                max_val = v;
                has_finite = true;
            }
        }
    }

    if (pos_inf_count > 0) {
        const double w = 1.0 / static_cast<double>(pos_inf_count);
        for (std::size_t i = 0; i < logits.size(); ++i) {
            if (is_pos_overflow(logits[i])) probs[i] = w;
        }
        return probs;
    }

    if (!has_finite) {
        const double w = 1.0 / static_cast<double>(logits.size());
        std::fill(probs.begin(), probs.end(), w);
        return probs;
    }

    double sum = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) continue;
        const double scaled = static_cast<double>(logits[i]) * inv_t - max_val;
        const double e = std::isfinite(scaled) ? std::exp(scaled) : 0.0;
        probs[i] = e;
        sum += e;
    }
    if (std::isfinite(sum) && sum > 0.0) {
        const double inv_sum = 1.0 / sum;
        for (double& p : probs) p *= inv_sum;
    }
    return probs;
}

/// Lossless greedy & stochastic rejection-sampling verifier (Leviathan et al. / Chen et al.).
/// Guarantees Delta-KLD = 0.0 against the target distribution.
///
/// - When `greedy` is true (or `!std::isfinite(temperature) || temperature <= 0.0`): exact-match against argmax(target_probs).
/// - When `greedy` is false: accepts draft d with probability min(1, p(d) / q(d)); on reject,
///   samples replacement from norm(max(0, p - q)). If all drafts are accepted and `bonus_probs`
///   is non-empty, samples the bonus token from `bonus_probs`.
/// - `uniform_draws`: optional deterministic U[0,1) draws (consumed in order: accept_0, [resid_0],
///   accept_1, ..., [bonus]). Any missing draws fall back to `rng`.
inline SpecVerifyResult verify_speculative_lossless(
    const std::vector<SpecVerifyStep>& steps,
    const std::vector<double>& bonus_probs,
    bool greedy,
    double temperature = 1.0,
    const std::vector<double>* uniform_draws = nullptr,
    std::mt19937_64* rng = nullptr) {
    SpecVerifyResult res;
    const bool use_greedy = greedy || !std::isfinite(temperature) || (temperature <= 0.0);

    std::mt19937_64 fallback_rng(0x5EED57A7AULL);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::size_t draw_idx = 0;

    auto next_u = [&]() noexcept -> double {
        if (uniform_draws != nullptr && draw_idx < uniform_draws->size()) {
            return detail::sanitize_unit_draw((*uniform_draws)[draw_idx++]);
        }
        return dist(rng != nullptr ? *rng : fallback_rng);
    };

    for (std::size_t i = 0; i < steps.size(); ++i) {
        const SpecVerifyStep& step = steps[i];
        if (step.target_probs.empty() || step.draft_token < 0 ||
            static_cast<std::size_t>(step.draft_token) >= step.target_probs.size()) {
            break;
        }

        if (use_greedy) {
            const int32_t target_tok = detail::argmax_prob(step.target_probs);
            if (step.draft_token == target_tok) {
                ++res.accepted_count;
                res.emitted_tokens.push_back(step.draft_token);
            } else {
                res.correction_token = target_tok;
                res.emitted_tokens.push_back(target_tok);
                return res;
            }
        } else {
            const std::size_t d_idx = static_cast<std::size_t>(step.draft_token);
            const double p_d = detail::sanitize_prob(step.target_probs[d_idx]);
            double q_d = 1.0;
            if (!step.draft_probs.empty()) {
                q_d = (d_idx < step.draft_probs.size()) ? detail::sanitize_prob(step.draft_probs[d_idx]) : 0.0;
            }

            const double alpha = (q_d > 0.0) ? (std::min)(1.0, p_d / q_d) : (p_d > 0.0 ? 1.0 : 0.0);
            const double u_acc = next_u();
            if (u_acc < alpha) {
                ++res.accepted_count;
                res.emitted_tokens.push_back(step.draft_token);
            } else {
                const double u_res = next_u();
                const int32_t repl = detail::sample_residual(
                    step.target_probs, step.draft_probs, step.draft_token, u_res);
                res.correction_token = repl;
                res.emitted_tokens.push_back(repl);
                return res;
            }
        }
    }

    res.all_accepted = (static_cast<std::size_t>(res.accepted_count) == steps.size());
    if (res.all_accepted && !bonus_probs.empty()) {
        res.has_bonus_token = true;
        if (use_greedy) {
            res.correction_token = detail::argmax_prob(bonus_probs);
        } else {
            res.correction_token = detail::sample_categorical(bonus_probs, next_u());
        }
        res.emitted_tokens.push_back(res.correction_token);
    }

    return res;
}

// -----------------------------------------------------------------------------
// 5. SwiftDynamicSpecDepthController — Cost-aware dynamic K (1..6)
// -----------------------------------------------------------------------------

inline constexpr int kSwiftDynSpecMinK = 1;
inline constexpr int kSwiftDynSpecMaxK = 6;

struct SwiftDynSpecConfig {
    int min_k = kSwiftDynSpecMinK;
    int max_k = kSwiftDynSpecMaxK;
    int initial_k = 3;

    // Unbiased geometric EWMA acceptance rate parameters.
    double accept_ema_alpha = 0.18;
    double initial_accept_prob = 0.65;

    // Measured round cost EWMA parameters (microseconds).
    // Defaults calibrated for RX 7800 XT (gfx1101, ~94-96% partial residency)
    // running Swift Qwen4 Heretic IQ3_XXS + MTP Q4 + 95K JA/Code draft vocab.
    double cost_ema_alpha = 0.20;
    double verify_base_us = 4800.0;
    double draft_per_tok_us = 350.0;
    double verify_per_tok_us = 280.0;
    double residency_miss_us = 400.0;
    double residency_miss_depth_scale = 0.15;
    double min_round_cost_us = 1.0;

    // Draft-head entropy / confidence blending weight when entropy metrics are supplied.
    double entropy_blend_weight = 0.25;

    // Anti-oscillation hysteresis.
    double hysteresis_margin = 0.03;   // >= 3% relative tok/us gain required to switch K
    int step_up_cooldown = 3;          // min rounds after a switch before stepping K up
    int step_down_cooldown = 2;        // min rounds after a switch before stepping K down
    int step_up_patience = 3;          // consecutive rounds favoring higher K
    int step_down_patience = 2;        // consecutive rounds favoring lower K
    double emergency_drop_p = 0.30;    // immediate fast step-down if p_eff falls below this
    double emergency_gain_ratio = 0.15;

    /// Dynamically reads STRATA_SWIFT_DYN_SPEC_* overrides from environment (never cached).
    static SwiftDynSpecConfig from_env() noexcept {
        return from_env(SwiftDynSpecConfig{});
    }

    static SwiftDynSpecConfig from_env(SwiftDynSpecConfig base) noexcept {
        base.min_k = detail::env_int_clamped(
            kEnvSwiftDynSpecMinK, base.min_k, kSwiftDynSpecMinK, kSwiftDynSpecMaxK);
        base.max_k = detail::env_int_clamped(
            kEnvSwiftDynSpecMaxK, base.max_k, base.min_k, kSwiftDynSpecMaxK);
        base.hysteresis_margin = detail::env_double_clamped(
            kEnvSwiftDynSpecHysteresis, base.hysteresis_margin, 0.0, 0.50);
        const int cd = detail::env_int_clamped(
            kEnvSwiftDynSpecCooldown, base.step_up_cooldown, 0, 32);
        base.step_up_cooldown = cd;
        base.step_down_cooldown = (std::min)(base.step_down_cooldown, cd);
        return base;
    }
};

struct SwiftDynSpecDecision {
    int selected_k = 3;
    int unconstrained_best_k = 3;
    double ewma_accept_rate = 0.65;
    double effective_accept_prob = 0.65;
    double expected_tokens_per_round = 1.0;
    double predicted_round_cost_us = 5890.0;
    double predicted_tokens_per_us = 0.0;
    double residency_miss_us = 400.0;
    bool switched = false;
    bool env_enabled = false;
};

/// Cost-aware dynamic speculative depth controller (K in 1..6).
/// Adjusts ONLY draft depth K; target verification distribution is untouched (KLD = 0).
class SwiftDynamicSpecDepthController {
public:
    explicit SwiftDynamicSpecDepthController(SwiftDynSpecConfig cfg = {}) noexcept
        : cfg_(sanitize(cfg)) {
        reset();
    }

    static SwiftDynamicSpecDepthController from_env(SwiftDynSpecConfig base = {}) noexcept {
        return SwiftDynamicSpecDepthController(SwiftDynSpecConfig::from_env(base));
    }

    void reset() noexcept {
        current_k_ = std::clamp(cfg_.initial_k, cfg_.min_k, cfg_.max_k);
        // Seed unbiased geometric EWMA accumulators with prior strength = 4.0 trials.
        const double prior_trials = 4.0;
        acc_ewma_ = cfg_.initial_accept_prob * prior_trials;
        trials_ewma_ = prior_trials;
        ewma_p_ = cfg_.initial_accept_prob;

        verify_base_us_ = cfg_.verify_base_us;
        draft_per_tok_us_ = cfg_.draft_per_tok_us;
        verify_per_tok_us_ = cfg_.verify_per_tok_us;
        residency_miss_us_ = cfg_.residency_miss_us;

        rounds_ = 0;
        rounds_since_switch_ = 0;
        up_streak_ = 0;
        down_streak_ = 0;
        switch_count_ = 0;

        last_decision_ = evaluate_decision(ewma_p_, false);
    }

    /// Expected emitted tokens per round (accepted drafts + 1 correction/bonus token)
    /// under geometric acceptance probability `p_eff` and depth `k`.
    static double expected_tokens_for_k(int k, double p_eff) noexcept {
        const int kc = std::clamp(k, 0, kSwiftDynSpecMaxK);
        const double p = std::isfinite(p_eff) ? std::clamp(p_eff, 0.0, 1.0) : 0.0;
        double acc = 1.0;
        double term = 1.0;
        for (int i = 0; i < kc; ++i) {
            term *= p;
            acc += term;
        }
        return acc;
    }

    /// Predicts total round latency (us) for candidate depth `k`, including
    /// base verify cost, per-token draft + verify cost, and partial-residency miss overhead.
    /// Always strictly positive (>= cfg_.min_round_cost_us).
    double predict_round_cost_us(int k) const noexcept {
        const int kc = std::clamp(k, 0, kSwiftDynSpecMaxK);
        const double base = std::isfinite(verify_base_us_) && verify_base_us_ > 0.0
                                ? verify_base_us_
                                : cfg_.verify_base_us;
        const double draft = std::isfinite(draft_per_tok_us_) && draft_per_tok_us_ >= 0.0
                                 ? draft_per_tok_us_
                                 : cfg_.draft_per_tok_us;
        const double vpt = std::isfinite(verify_per_tok_us_) && verify_per_tok_us_ >= 0.0
                               ? verify_per_tok_us_
                               : cfg_.verify_per_tok_us;
        const double miss = std::isfinite(residency_miss_us_) && residency_miss_us_ >= 0.0
                                ? residency_miss_us_
                                : 0.0;
        const double miss_term = miss * (1.0 + cfg_.residency_miss_depth_scale * static_cast<double>(kc));
        const double total = base + static_cast<double>(kc) * (draft + vpt) + miss_term;
        if (!std::isfinite(total) || total < cfg_.min_round_cost_us) {
            return cfg_.min_round_cost_us;
        }
        return total;
    }

    /// Records a completed verification round and updates K with anti-oscillation hysteresis.
    ///
    /// - `drafted_k`: number of drafts proposed in this round (<= 0 is ignored safely).
    /// - `accepted`: number of drafts accepted (clamped to `[0, drafted_k]`).
    /// - `measured_verify_us`: measured total verification round latency (<= 0 or non-finite ignored).
    /// - `measured_draft_us`: measured total draft latency for `drafted_k` tokens (< 0 or non-finite ignored).
    /// - `measured_residency_miss_us`: measured partial-residency miss overhead (< 0 or non-finite ignored).
    /// - `draft_norm_entropy`: optional normalized draft-head entropy in `[0, 1]` (< 0 or non-finite ignored).
    /// - `draft_top1_prob`: optional draft-head top-1 probability in `[0, 1]` (< 0 or non-finite ignored).
    SwiftDynSpecDecision observe_round(int drafted_k,
                                       int accepted,
                                       double measured_verify_us = -1.0,
                                       double measured_draft_us = -1.0,
                                       double measured_residency_miss_us = -1.0,
                                       double draft_norm_entropy = -1.0,
                                       double draft_top1_prob = -1.0) noexcept {
        if (drafted_k <= 0) {
            last_decision_ = evaluate_decision(ewma_p_, false);
            return last_decision_;
        }

        const int k_used = std::clamp(drafted_k, 1, kSwiftDynSpecMaxK);
        const int a_clamped = std::clamp(accepted, 0, k_used);
        const int trials = (std::min)(a_clamped + 1, k_used);

        // Unbiased geometric acceptance EWMA.
        const double alpha = cfg_.accept_ema_alpha;
        acc_ewma_ = (1.0 - alpha) * acc_ewma_ + alpha * static_cast<double>(a_clamped);
        trials_ewma_ = (1.0 - alpha) * trials_ewma_ + alpha * static_cast<double>(trials);
        if (std::isfinite(acc_ewma_) && std::isfinite(trials_ewma_) && trials_ewma_ > 1e-9) {
            ewma_p_ = std::clamp(acc_ewma_ / trials_ewma_, 0.02, 0.99);
        }

        // Update measured cost EWMA (zero-cost and NaN/Inf guarded).
        const double ca = cfg_.cost_ema_alpha;
        if (std::isfinite(measured_residency_miss_us) && measured_residency_miss_us >= 0.0) {
            const double next = (1.0 - ca) * residency_miss_us_ + ca * measured_residency_miss_us;
            if (std::isfinite(next) && next >= 0.0) residency_miss_us_ = next;
        }
        if (std::isfinite(measured_draft_us) && measured_draft_us > 0.0) {
            const double per_tok_draft = measured_draft_us / static_cast<double>(k_used);
            if (std::isfinite(per_tok_draft) && per_tok_draft > 0.0) {
                const double next = (1.0 - ca) * draft_per_tok_us_ + ca * per_tok_draft;
                if (std::isfinite(next) && next >= 0.0) draft_per_tok_us_ = next;
            }
        }
        if (std::isfinite(measured_verify_us) && measured_verify_us > 0.0) {
            // Decompose measured verify time into base cost by subtracting estimated marginal token & miss cost.
            const double miss_est = residency_miss_us_ *
                                    (1.0 + cfg_.residency_miss_depth_scale * static_cast<double>(k_used));
            const double marginal_est = static_cast<double>(k_used) * verify_per_tok_us_;
            const double implied_base = (std::max)(cfg_.min_round_cost_us,
                                                 measured_verify_us - marginal_est - miss_est);
            const double next = (1.0 - ca) * verify_base_us_ + ca * implied_base;
            if (std::isfinite(next) && next >= cfg_.min_round_cost_us) verify_base_us_ = next;
        }

        // Blend draft-head entropy / confidence when supplied and finite.
        double p_eff = ewma_p_;
        const bool has_ent = std::isfinite(draft_norm_entropy) && draft_norm_entropy >= 0.0;
        const bool has_top1 = std::isfinite(draft_top1_prob) && draft_top1_prob >= 0.0;
        if (has_ent || has_top1) {
            const double ent_c = has_ent ? std::clamp(1.0 - draft_norm_entropy, 0.0, 1.0) : ewma_p_;
            const double top1_c = has_top1 ? std::clamp(draft_top1_prob, 0.0, 1.0) : ent_c;
            const double p_conf = std::clamp(
                (has_ent && has_top1) ? (0.60 * ent_c + 0.40 * top1_c)
                                      : (has_ent ? ent_c : top1_c),
                0.02, 0.99);
            const double w = cfg_.entropy_blend_weight;
            p_eff = std::clamp((1.0 - w) * ewma_p_ + w * p_conf, 0.02, 0.99);
        }

        ++rounds_;
        if (rounds_since_switch_ < 1000000) ++rounds_since_switch_;

        // Find unconstrained optimal depth K* in [min_k, max_k] incrementally (zero std::pow).
        int best_k = cfg_.min_k;
        double best_score = -1.0;
        double cur_score = -1.0;
        double e_k = 1.0;
        double p_pow = 1.0;
        for (int k = 1; k <= cfg_.max_k; ++k) {
            p_pow *= p_eff;
            e_k += p_pow;
            if (k < cfg_.min_k) continue;
            const double score = e_k / predict_round_cost_us(k);
            if (k == current_k_) cur_score = score;
            if (std::isfinite(score) && score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        if (cur_score < 0.0) {
            cur_score = expected_tokens_for_k(current_k_, p_eff) / predict_round_cost_us(current_k_);
        }
        const double rel_gain = (cur_score > 0.0 && std::isfinite(cur_score))
                                    ? ((best_score - cur_score) / cur_score)
                                    : 0.0;

        bool switched = false;
        if (best_k > current_k_ && rel_gain >= cfg_.hysteresis_margin) {
            if (up_streak_ < 1000000) ++up_streak_;
            down_streak_ = 0;
            if (rounds_since_switch_ >= cfg_.step_up_cooldown &&
                up_streak_ >= cfg_.step_up_patience) {
                current_k_ = (std::min)(cfg_.max_k, current_k_ + 1);
                rounds_since_switch_ = 0;
                up_streak_ = 0;
                ++switch_count_;
                switched = true;
            }
        } else if (best_k < current_k_ && rel_gain >= cfg_.hysteresis_margin) {
            if (down_streak_ < 1000000) ++down_streak_;
            up_streak_ = 0;
            const bool emergency = (p_eff < cfg_.emergency_drop_p) &&
                                   (rel_gain >= cfg_.emergency_gain_ratio) &&
                                   (current_k_ - best_k >= 2);
            if (emergency) {
                current_k_ = (std::max)(cfg_.min_k, current_k_ - 2);
                rounds_since_switch_ = 0;
                down_streak_ = 0;
                ++switch_count_;
                switched = true;
            } else if (rounds_since_switch_ >= cfg_.step_down_cooldown &&
                       down_streak_ >= cfg_.step_down_patience) {
                current_k_ = (std::max)(cfg_.min_k, current_k_ - 1);
                rounds_since_switch_ = 0;
                down_streak_ = 0;
                ++switch_count_;
                switched = true;
            }
        } else {
            up_streak_ = 0;
            down_streak_ = 0;
        }

        last_decision_ = evaluate_decision(p_eff, switched);
        last_decision_.unconstrained_best_k = best_k;
        return last_decision_;
    }

    /// Returns the active speculative depth K in [min_k, max_k] (or bounded by remaining_tokens - 1).
    int select_k(int remaining_tokens = -1) const noexcept {
        int k = std::clamp(current_k_, cfg_.min_k, cfg_.max_k);
        if (remaining_tokens >= 0) {
            if (remaining_tokens <= 1) return 0;
            k = (std::min)(k, remaining_tokens - 1);
        }
        return k;
    }

    /// Env-gated selector: checks STRATA_SWIFT_DYN_SPEC_DEPTH dynamically via std::getenv.
    /// When disabled, returns fallback_k (clamped to [min_k, max_k] and remaining_tokens).
    int select_k_gated(int fallback_k, int remaining_tokens = -1) const noexcept {
        int k = is_swift_dyn_spec_depth_enabled()
                    ? std::clamp(current_k_, cfg_.min_k, cfg_.max_k)
                    : std::clamp(fallback_k, cfg_.min_k, cfg_.max_k);
        if (remaining_tokens >= 0) {
            if (remaining_tokens <= 1) return 0;
            k = (std::min)(k, remaining_tokens - 1);
        }
        return k;
    }

    int current_k() const noexcept { return current_k_; }
    double ewma_accept_rate() const noexcept { return ewma_p_; }
    double verify_base_us() const noexcept { return verify_base_us_; }
    double draft_per_tok_us() const noexcept { return draft_per_tok_us_; }
    double residency_miss_us() const noexcept { return residency_miss_us_; }
    uint64_t rounds() const noexcept { return rounds_; }
    uint64_t switch_count() const noexcept { return switch_count_; }
    const SwiftDynSpecConfig& config() const noexcept { return cfg_; }
    const SwiftDynSpecDecision& last_decision() const noexcept { return last_decision_; }

private:
    SwiftDynSpecDecision evaluate_decision(double p_eff, bool switched) const noexcept {
        SwiftDynSpecDecision d;
        d.selected_k = current_k_;
        d.unconstrained_best_k = current_k_;
        d.ewma_accept_rate = ewma_p_;
        d.effective_accept_prob = p_eff;
        d.expected_tokens_per_round = expected_tokens_for_k(current_k_, p_eff);
        d.predicted_round_cost_us = predict_round_cost_us(current_k_);
        d.predicted_tokens_per_us = d.expected_tokens_per_round / d.predicted_round_cost_us;
        d.residency_miss_us = residency_miss_us_;
        d.switched = switched;
        d.env_enabled = is_swift_dyn_spec_depth_enabled();
        return d;
    }

    static SwiftDynSpecConfig sanitize(SwiftDynSpecConfig cfg) noexcept {
        cfg.min_k = std::clamp(cfg.min_k, kSwiftDynSpecMinK, kSwiftDynSpecMaxK);
        cfg.max_k = std::clamp(cfg.max_k, cfg.min_k, kSwiftDynSpecMaxK);
        cfg.initial_k = std::clamp(cfg.initial_k, cfg.min_k, cfg.max_k);

        auto pos_or = [](double v, double fb) noexcept {
            return (std::isfinite(v) && v > 0.0) ? v : fb;
        };
        auto nonneg_or = [](double v, double fb) noexcept {
            return (std::isfinite(v) && v >= 0.0) ? v : fb;
        };

        cfg.accept_ema_alpha = std::isfinite(cfg.accept_ema_alpha)
                                   ? std::clamp(cfg.accept_ema_alpha, 0.01, 1.0)
                                   : 0.18;
        cfg.initial_accept_prob = std::isfinite(cfg.initial_accept_prob)
                                      ? std::clamp(cfg.initial_accept_prob, 0.02, 0.99)
                                      : 0.65;
        cfg.cost_ema_alpha = std::isfinite(cfg.cost_ema_alpha)
                                 ? std::clamp(cfg.cost_ema_alpha, 0.01, 1.0)
                                 : 0.20;
        cfg.min_round_cost_us = (std::max)(1e-6, pos_or(cfg.min_round_cost_us, 1.0));
        cfg.verify_base_us = pos_or(cfg.verify_base_us, 4800.0);
        cfg.draft_per_tok_us = nonneg_or(cfg.draft_per_tok_us, 350.0);
        cfg.verify_per_tok_us = nonneg_or(cfg.verify_per_tok_us, 280.0);
        cfg.residency_miss_us = nonneg_or(cfg.residency_miss_us, 400.0);
        cfg.residency_miss_depth_scale = nonneg_or(cfg.residency_miss_depth_scale, 0.15);
        cfg.entropy_blend_weight = std::isfinite(cfg.entropy_blend_weight)
                                       ? std::clamp(cfg.entropy_blend_weight, 0.0, 0.75)
                                       : 0.25;
        cfg.hysteresis_margin = std::isfinite(cfg.hysteresis_margin)
                                    ? std::clamp(cfg.hysteresis_margin, 0.0, 0.50)
                                    : 0.03;
        cfg.step_up_cooldown = std::clamp(cfg.step_up_cooldown, 0, 64);
        cfg.step_down_cooldown = std::clamp(cfg.step_down_cooldown, 0, 64);
        cfg.step_up_patience = std::clamp(cfg.step_up_patience, 1, 32);
        cfg.step_down_patience = std::clamp(cfg.step_down_patience, 1, 32);
        cfg.emergency_drop_p = std::isfinite(cfg.emergency_drop_p)
                                   ? std::clamp(cfg.emergency_drop_p, 0.02, 0.90)
                                   : 0.30;
        cfg.emergency_gain_ratio = std::isfinite(cfg.emergency_gain_ratio)
                                       ? std::clamp(cfg.emergency_gain_ratio, 0.01, 1.0)
                                       : 0.15;
        return cfg;
    }

    SwiftDynSpecConfig cfg_;
    int current_k_ = 3;
    double acc_ewma_ = 0.0;
    double trials_ewma_ = 4.0;
    double ewma_p_ = 0.65;
    double verify_base_us_ = 4800.0;
    double draft_per_tok_us_ = 350.0;
    double verify_per_tok_us_ = 280.0;
    double residency_miss_us_ = 400.0;
    uint64_t rounds_ = 0;
    int rounds_since_switch_ = 0;
    int up_streak_ = 0;
    int down_streak_ = 0;
    uint64_t switch_count_ = 0;
    SwiftDynSpecDecision last_decision_{};
};

}  // namespace strata::common

#endif  // STRATA_COMMON_ADAPTIVE_SPEC_CONTROLLER_HPP

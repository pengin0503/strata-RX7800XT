#pragma once
#ifndef STRATA_CORE_PHASE_SAMPLING_HPP
#define STRATA_CORE_PHASE_SAMPLING_HPP
// engine/include/strata/core/phase_sampling.hpp
//
// Phase F: Model-Format-Agnostic Phase-Aware Sampling (GGUF `strata.exe` + `.strata` `strata-q4-lite.exe`).
// Inspired by SmallTide's reasoning temperature schedule: raise temperature while inside `<think>...</think>`
// (e.g., 0.9) to prevent thinking loops and stagnation, then lower temperature after `</think>` (e.g., 0.6)
// for crisp, error-free final answers.
//
// Wired to `strata/common/adaptive_spec_controller.hpp` so env guards, `PhaseAwareTempController`,
// and `verify_speculative_lossless` helpers share a single source of truth in `strata::common`.
// Strictly opt-in (default OFF -> Delta-KLD = 0.0 when disabled).
// Header-only C++17, no device types, safe for both engines and CPU unit tests.

#include "strata/common/adaptive_spec_controller.hpp"

#include <cerrno>
#include <cmath>
#include <limits>
#include <type_traits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <utility>
#include <vector>

namespace strata::core {

// Bridged/delegated helpers from `strata::common` (`adaptive_spec_controller.hpp`).
using strata::common::is_phase_aware_sampling_enabled;
using strata::common::DecodePhase;
using strata::common::PhaseTempConfig;
using strata::common::PhaseAwareTempController;
using strata::common::SpecVerifyStep;
using strata::common::SpecVerifyResult;
using strata::common::logits_to_probs;
using strata::common::verify_speculative_lossless;

inline constexpr int32_t kQwen4ThinkStartId = 248068;  ///< `<think>` token ID in Qwen4-35B-A3B
inline constexpr int32_t kQwen4ThinkEndId   = 248069;  ///< `</think>` token ID in Qwen4-35B-A3B

namespace phase_sampling_detail {

inline bool parse_nonneg_float_strict(const char* s, float& out) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s, &end);
    if (end == s || errno == ERANGE) return false;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0' || !std::isfinite(v) || v < 0.0 || std::signbit(v)) return false;
    const float f = static_cast<float>(v);
    if (!std::isfinite(f) || (v > 0.0 && f == 0.0f)) return false;
    out = f;
    return true;
}

template <typename IntT>
inline bool token_to_i64(IntT raw, int64_t& out) noexcept {
    if constexpr (std::is_unsigned_v<IntT>) {
        if (raw > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) return false;
    }
    out = static_cast<int64_t>(raw);
    return true;
}

}  // namespace phase_sampling_detail

/// Phase-aware sampling state machine shared by `strata.exe` and `strata-q4-lite.exe`.
struct PhaseSamplingState {
    bool enabled = false;                      ///< Strictly opt-in, default OFF (Delta-KLD = 0.0)
    bool in_think = false;                     ///< True while currently inside `<think>...</think>`
    int32_t think_start_id = kQwen4ThinkStartId;
    int32_t think_end_id   = kQwen4ThinkEndId;
    float think_temp  = -1.0f;                 ///< >= 0.0f when configured (e.g. 0.9f)
    float answer_temp = -1.0f;                 ///< >= 0.0f when configured (e.g. 0.6f)
    uint64_t transitions = 0;                  ///< Count of think <-> answer phase flips

    /// Read opt-in env defaults via `strata::common::is_phase_aware_sampling_enabled()`:
    ///   - STRATA_PHASE_AWARE_SAMPLING=1 (or master STRATA_RX7800XT_ADAPTIVE_SPEC=1 unless
    ///     STRATA_PHASE_AWARE_SAMPLING=0) enables with defaults (think=0.9, answer=0.6) unless overridden.
    ///   - Explicit STRATA_THINK_TEMP / STRATA_ANSWER_TEMP override temperatures (and enable only when
    ///     phase-aware sampling is enabled, preventing accidental KLD drift on temp=0 runs).
    static PhaseSamplingState from_env() noexcept {
        PhaseSamplingState st;
        if (!is_phase_aware_sampling_enabled()) {
            return st;
        }
        const PhaseTempConfig defaults{};
        st.enabled = true;
        st.think_temp = static_cast<float>(defaults.think_temp);
        st.answer_temp = static_cast<float>(defaults.answer_temp);
        float parsed = -1.0f;
        if (phase_sampling_detail::parse_nonneg_float_strict(std::getenv("STRATA_THINK_TEMP"), parsed)) {
            st.think_temp = parsed;
        }
        if (phase_sampling_detail::parse_nonneg_float_strict(std::getenv("STRATA_ANSWER_TEMP"), parsed)) {
            st.answer_temp = parsed;
        }
        return st;
    }

    /// Construct from explicit CLI / per-request parameters (negative = unset).
    static PhaseSamplingState from_params(float req_think_temp,
                                          float req_answer_temp,
                                          float base_temp,
                                          int32_t start_id = kQwen4ThinkStartId,
                                          int32_t end_id = kQwen4ThinkEndId) noexcept {
        PhaseSamplingState st;
        st.think_start_id = start_id;
        st.think_end_id = end_id;
        const bool has_think = std::isfinite(req_think_temp) && req_think_temp >= 0.0f;
        const bool has_answer = std::isfinite(req_answer_temp) && req_answer_temp >= 0.0f;
        if (!has_think && !has_answer) return st;
        st.enabled = true;
        const float safe_base = (std::isfinite(base_temp) && base_temp >= 0.0f) ? base_temp : 0.0f;
        st.think_temp = has_think ? req_think_temp : safe_base;
        st.answer_temp = has_answer ? req_answer_temp : safe_base;
        return st;
    }

    /// Build a `strata::common::PhaseAwareTempController` initialized from this state.
    PhaseAwareTempController to_controller(float fallback_temp = 0.6f) const {
        PhaseTempConfig cfg;
        const float safe_fb = (std::isfinite(fallback_temp) && fallback_temp >= 0.0f) ? fallback_temp : 0.6f;
        cfg.think_temp = static_cast<double>((std::isfinite(think_temp) && think_temp >= 0.0f) ? think_temp : safe_fb);
        cfg.answer_temp = static_cast<double>((std::isfinite(answer_temp) && answer_temp >= 0.0f) ? answer_temp : safe_fb);
        cfg.start_in_think = in_think;
        PhaseAwareTempController ctrl(cfg);
        std::vector<int32_t> open_ids;
        std::vector<int32_t> close_ids;
        if (think_start_id >= 0) open_ids.push_back(think_start_id);
        if (think_end_id >= 0) close_ids.push_back(think_end_id);
        ctrl.set_transition_token_ids(std::move(open_ids), std::move(close_ids));
        return ctrl;
    }

    /// Derive initial `in_think` from the LAST occurrence of `think_start_id` vs `think_end_id` in the prompt.
    /// Correctly handles multi-turn chat templates containing earlier `<think>...</think>` blocks and
    /// non-thinking prompts ending with `<think>\n\n</think>\n\n`.
    template <typename IntT>
    void init_from_prompt(const IntT* prompt_ids, std::size_t n) noexcept {
        in_think = false;
        transitions = 0;
        if (!prompt_ids || n == 0) return;
        for (std::size_t i = n; i-- > 0;) {
            int64_t tok = 0;
            if (!phase_sampling_detail::token_to_i64(prompt_ids[i], tok)) continue;
            if (think_start_id >= 0 && tok == static_cast<int64_t>(think_start_id)) {
                in_think = true;
                return;
            }
            if (think_end_id >= 0 && tok == static_cast<int64_t>(think_end_id)) {
                in_think = false;
                return;
            }
        }
    }

    template <typename IntT>
    void init_from_prompt(const std::vector<IntT>& prompt_ids) noexcept {
        init_from_prompt(prompt_ids.data(), prompt_ids.size());
    }

    /// Effective temperature for the current phase; returns `fallback_temp` unchanged when disabled.
    float effective_temp(float fallback_temp) const noexcept {
        if (!enabled) return fallback_temp;
        if (in_think) return (std::isfinite(think_temp) && think_temp >= 0.0f) ? think_temp : fallback_temp;
        return (std::isfinite(answer_temp) && answer_temp >= 0.0f) ? answer_temp : fallback_temp;
    }

    /// True if either phase requires stochastic (non-greedy) sampling.
    bool may_sample_stochastic(float base_temp) const noexcept {
        if (std::isfinite(base_temp) && base_temp > 0.0f) return true;
        if (!enabled) return false;
        return (std::isfinite(think_temp) && think_temp > 0.0f) ||
               (std::isfinite(answer_temp) && answer_temp > 0.0f);
    }

    /// Advance phase state on a single emitted/accepted token; returns true iff phase flipped.
    bool observe_token(int64_t tok) noexcept {
        if (!enabled) return false;
        const bool prev = in_think;
        if (!in_think && think_start_id >= 0 && tok == static_cast<int64_t>(think_start_id)) {
            in_think = true;
        } else if (in_think && think_end_id >= 0 && tok == static_cast<int64_t>(think_end_id)) {
            in_think = false;
        }
        if (in_think != prev) {
            ++transitions;
            return true;
        }
        return false;
    }

    /// Exact speculative verify-window boundary: if a verify window emits a phase-flipping token at
    /// index `i < count`, clamp accepted count to `i + 1` via `PhaseAwareTempController::bound_accepted()`
    /// so tokens after `</think>` are never sampled under the stale thinking temperature.
    template <typename IntT>
    int bound_accepted(int count, const IntT* outputs) const noexcept {
        if (!enabled || !outputs || count <= 0) return count;
        for (int i = 0; i < count; ++i) {
            int64_t tok = 0;
            if (!phase_sampling_detail::token_to_i64(outputs[i], tok)) continue;
            if ((!in_think && think_start_id >= 0 && tok == static_cast<int64_t>(think_start_id)) ||
                ( in_think && think_end_id   >= 0 && tok == static_cast<int64_t>(think_end_id))) {
                return PhaseAwareTempController{}.bound_accepted(count, true, i);
            }
        }
        return count;
    }
};

/// Lightweight sliding-window N-gram loop detector for reasoning/thinking trace telemetry.
struct ThinkingLoopDetector {
    std::size_t ngram_len = 12;
    std::size_t repeat_threshold = 4;
    std::size_t window_tokens = 512;
    std::deque<int32_t> recent;
    bool loop_detected = false;

    void reset() noexcept {
        recent.clear();
        loop_detected = false;
    }

    /// Push one generated token; returns true once an `ngram_len`-token cycle repeats >= `repeat_threshold` times
    /// within the last `window_tokens` tokens.
    bool push(int32_t tok) {
        recent.push_back(tok);
        if (recent.size() > window_tokens) recent.pop_front();
        if (loop_detected || ngram_len == 0) {
            return loop_detected;
        }
        if (repeat_threshold <= 1) {
            if (recent.size() >= ngram_len) {
                loop_detected = true;
                return true;
            }
            return false;
        }
        if (recent.size() / ngram_len < repeat_threshold) {
            return false;
        }
        const std::size_t n = recent.size();
        const std::size_t tail = n - ngram_len;
        std::size_t hits = 1;
        for (std::size_t i = 0; i + ngram_len <= tail; ++i) {
            bool match = true;
            for (std::size_t k = 0; k < ngram_len; ++k) {
                if (recent[i + k] != recent[tail + k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                ++hits;
                if (hits >= repeat_threshold) {
                    loop_detected = true;
                    return true;
                }
            }
        }
        return false;
    }
};

}  // namespace strata::core

#endif  // STRATA_CORE_PHASE_SAMPLING_HPP

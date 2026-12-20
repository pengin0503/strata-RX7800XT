// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/program/phase_sampling.hpp
// Self-contained C++17 header-only 3-phase token state machine (Thinking / Answer / Tool + Grammar clamp)
// and verify-window boundary cutoff with separated bonus-row SamplerParams, ported from MistVVK/XeStrata
// (commit e188886) for strata-RX7800XT.
//
// Invariants:
// - Strictly opt-in: default PhaseSampling is inactive and edt=false -> returns base SamplerParams unchanged.
// - 3-phase auto profile:
//     Thinking:     0.9 * T_base, presence_penalty preserved, EDT off.
//     Answer:       Min-P 0.05 + fixed-reference EDT [0.30, 0.80], K_ref = 8.0, presence_penalty = 0.
//     Tool/Grammar: min(0.25 * T_base, T), EDT off.
// - Verify boundary truncation: T = i + 1 on special token boundary (e.g. </think>) with separated bonus-row params.
// - Zero Intel SYCL / Xe dependencies; pure standard C++17.
#pragma once

#include "strata/kernels/sampler_edt_host.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>
#include <utility>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::program {

enum class SamplingPhase : uint8_t {
    Answer = 0,
    Think = 1,
    Tool = 2,
};

/// Parses a comma-separated list of non-negative token IDs (e.g. "248068,248069"; "" clears `out`).
inline bool parse_phase_ids_csv(const char* v, std::vector<int32_t>& out) {
    out.clear();
    if (v == nullptr || *v == '\0') return true;
    for (const char* q = v; *q != '\0';) {
        char* qe = nullptr;
        errno = 0;
        const long id = std::strtol(q, &qe, 10);
        if (qe == q || errno == ERANGE || id < 0 || id > INT32_MAX || (*qe != ',' && *qe != '\0')) {
            out.clear();
            return false;
        }
        if (*qe == ',' && qe[1] == '\0') {
            out.clear();
            return false;
        }
        const int32_t tok = static_cast<int32_t>(id);
        if (std::find(out.begin(), out.end(), tok) == out.end()) {
            out.push_back(tok);
        }
        q = (*qe == ',') ? (qe + 1) : qe;
    }
    return true;
}

struct PhaseSampling {
    float think_temperature = -1.0f;       ///< >= 0: temperature in SamplingPhase::Think (< 0: inherit base)
    float think_top_p = -1.0f;             ///< > 0: top_p in SamplingPhase::Think (<= 0: inherit base)
    float think_penalty_present = -1.0f;   ///< >= 0: presence penalty in SamplingPhase::Think (< 0: inherit base)
    float tool_temperature = -1.0f;        ///< >= 0: temperature in Tool or grammar_active (< 0: 0.25 * base)
    std::vector<int32_t> phase_think_ids;
    std::vector<int32_t> phase_ans_ids;
    std::vector<int32_t> phase_tool_ids;
    std::vector<int32_t> phase_end_ids;

    bool has_triggers() const noexcept {
        return !phase_think_ids.empty() || !phase_ans_ids.empty() ||
               !phase_tool_ids.empty() || !phase_end_ids.empty();
    }

    bool has_overrides() const noexcept {
        return think_temperature >= 0.0f || think_top_p > 0.0f ||
               think_penalty_present >= 0.0f || tool_temperature >= 0.0f;
    }

    bool active() const noexcept { return has_triggers() || has_overrides(); }
};

/// Opt-in 3-phase auto sampling bundle (base Answer params + PhaseSampling overrides/triggers).
struct AutoPhaseProfile {
    strata::kernels::EdtSamplerParams answer_base{};
    PhaseSampling phase{};
};

/// Builds the calibrated XeStrata 3-phase auto sampling profile (explicitly opt-in):
/// - Answer:       min_p = 0.05, fixed-reference EDT [0.30, 0.80], K_ref = 8.0, presence_penalty = 0.0
/// - Thinking:     0.9 * T_base, presence_penalty preserved (with penalty_last_n >= 64 if > 0)
/// - Tool/Grammar: min(0.25 * T_base, T)
inline AutoPhaseProfile make_auto_phase_profile(
    const strata::kernels::EdtSamplerParams& base,
    float think_presence_penalty = -1.0f,
    std::vector<int32_t> think_ids = {},
    std::vector<int32_t> ans_ids = {},
    std::vector<int32_t> tool_ids = {},
    std::vector<int32_t> end_ids = {}) {
    AutoPhaseProfile prof{};
    prof.answer_base = base;
    if (base.greedy || !std::isfinite(base.temperature) || base.temperature <= 0.0f) {
        return prof;
    }

    // Answer phase defaults: Min-P 0.05 + fixed-reference EDT [0.30, 0.80], K_ref = 8.0, presence_penalty = 0.
    prof.answer_base.min_p = 0.05f;
    prof.answer_base.edt = true;
    prof.answer_base.edt_min = 0.30f;
    prof.answer_base.edt_max = 0.80f;
    prof.answer_base.edt_kref = 8.0f;
    prof.answer_base.penalty_present = 0.0f;

    // Thinking phase: 0.9 * T_base, preserve presence_penalty (explicit arg or base.penalty_present).
    prof.phase.think_temperature = 0.9f * base.temperature;
    const float preserved_pres = (think_presence_penalty >= 0.0f) ? think_presence_penalty : base.penalty_present;
    if (preserved_pres > 0.0f) {
        prof.phase.think_penalty_present = preserved_pres;
        if (prof.answer_base.penalty_last_n <= 0) {
            prof.answer_base.penalty_last_n = 64;
        }
    }

    // Tool / Grammar phase: min(0.25 * T_base, T).
    prof.phase.tool_temperature = 0.25f * base.temperature;

    prof.phase.phase_think_ids = std::move(think_ids);
    prof.phase.phase_ans_ids = std::move(ans_ids);
    prof.phase.phase_tool_ids = std::move(tool_ids);
    prof.phase.phase_end_ids = std::move(end_ids);
    return prof;
}

inline bool phase_id_in(const std::vector<int32_t>& ids, int32_t tok) noexcept {
    return std::find(ids.begin(), ids.end(), tok) != ids.end();
}

inline SamplingPhase step_phase(const PhaseSampling& ps, SamplingPhase cur, int32_t tok) noexcept {
    if (!ps.has_triggers()) return cur;
    if (phase_id_in(ps.phase_think_ids, tok)) return SamplingPhase::Think;
    if (phase_id_in(ps.phase_ans_ids, tok)) return SamplingPhase::Answer;
    if (phase_id_in(ps.phase_tool_ids, tok)) return SamplingPhase::Tool;
    if (phase_id_in(ps.phase_end_ids, tok)) return SamplingPhase::Answer;
    return cur;
}

template <typename Tok>
inline SamplingPhase phase_after_tokens(const PhaseSampling& ps, const Tok* tokens, size_t n,
                                        SamplingPhase init = SamplingPhase::Answer) noexcept {
    if (!ps.has_triggers() || tokens == nullptr) return init;
    SamplingPhase p = init;
    for (size_t i = 0; i < n; ++i) {
        if constexpr (std::is_signed_v<Tok>) {
            if (tokens[i] < 0 || tokens[i] > static_cast<Tok>((std::numeric_limits<int32_t>::max)())) continue;
        } else {
            if (tokens[i] > static_cast<Tok>((std::numeric_limits<int32_t>::max)())) continue;
        }
        p = step_phase(ps, p, static_cast<int32_t>(tokens[i]));
    }
    return p;
}

/// Largest penalty window needed across all reachable phases of a request so history buffers are always staged
/// before entering a penalised phase (such as Think-only presence_penalty).
inline int max_phase_penalty_last_n(const strata::kernels::EdtSamplerParams& base,
                                    const PhaseSampling& ps) noexcept {
    if (base.greedy || !std::isfinite(base.temperature) || base.temperature <= 0.0f) return 0;
    const bool base_pen = base.penalty_repeat != 1.0f || base.penalty_freq != 0.0f || base.penalty_present != 0.0f;
    int max_n = (base_pen && base.penalty_last_n > 0) ? base.penalty_last_n : 0;
    if (ps.think_penalty_present > 0.0f) {
        const int think_n = base.penalty_last_n > 0 ? base.penalty_last_n : 64;
        max_n = (std::max)(max_n, think_n);
    }
    return max_n;
}

/// Effective EdtSamplerParams for `phase` and `grammar_active`.
/// Greedy requests and requests with neither phase configuration nor EDT return `base` unchanged so
/// default-OFF runs remain bit-identical to exact baseline.
inline strata::kernels::EdtSamplerParams resolve_phase_sampling(
    const strata::kernels::EdtSamplerParams& base,
    const PhaseSampling& ps,
    SamplingPhase phase,
    bool grammar_active,
    int staged_hist_n = -1) noexcept {
    if (base.greedy || !std::isfinite(base.temperature) || base.temperature <= 0.0f || (!ps.active() && !base.edt)) {
        return base;
    }
    strata::kernels::EdtSamplerParams sp = base;
    if (grammar_active || (ps.active() && phase == SamplingPhase::Tool)) {
        const float target = ps.tool_temperature >= 0.0f ? ps.tool_temperature : (0.25f * base.temperature);
        sp.temperature = (std::min)(target, base.temperature);
        sp.greedy = sp.temperature <= 0.0f;
        sp.edt = false;
    } else if (ps.active() && phase == SamplingPhase::Think) {
        if (ps.think_temperature >= 0.0f) {
            sp.temperature = ps.think_temperature;
            sp.greedy = sp.temperature <= 0.0f;
        }
        if (ps.think_top_p > 0.0f) {
            sp.top_p = ps.think_top_p;
        }
        if (ps.think_penalty_present >= 0.0f) {
            sp.penalty_present = ps.think_penalty_present;
            if (sp.penalty_present > 0.0f && sp.penalty_last_n <= 0) {
                sp.penalty_last_n = 64;
            }
        }
        sp.edt = false;
    }
    const bool has_pen = sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f;
    if (!has_pen || staged_hist_n == 0 || sp.greedy) {
        sp.penalty_last_n = 0;
    } else {
        if (sp.penalty_last_n < 0) sp.penalty_last_n = 0;
        if (staged_hist_n > 0 && sp.penalty_last_n > staged_hist_n) {
            sp.penalty_last_n = staged_hist_n;
        }
    }
    return sp;
}

inline bool same_phase_sampling(const strata::kernels::EdtSamplerParams& a,
                                const strata::kernels::EdtSamplerParams& b) noexcept {
    return a.greedy == b.greedy && a.temperature == b.temperature && a.top_p == b.top_p && a.top_k == b.top_k &&
           a.min_p == b.min_p && a.penalty_last_n == b.penalty_last_n && a.penalty_repeat == b.penalty_repeat &&
           a.penalty_freq == b.penalty_freq && a.penalty_present == b.penalty_present && a.edt == b.edt &&
           a.edt_min == b.edt_min && a.edt_max == b.edt_max && a.edt_kref == b.edt_kref;
}

struct WindowPhaseCut {
    int T = 1;
    bool split_bonus = false;
    SamplingPhase bonus_phase = SamplingPhase::Answer;
};

/// Truncates a speculative verify window [0..T) (`window[0]` already reflected in `cur_phase`,
/// `window[1..T-1]` proposed drafts) at the first draft `i` (`1 <= i < T`) that transitions out of
/// `cur_phase`: keeps draft `i` in the acceptance check (`T = i + 1`) so rejection sampling is
/// unconditioned, and flags row `i` (the bonus token after `window[i]`) to sample under `bonus_phase`.
inline WindowPhaseCut cut_window_at_phase(const PhaseSampling& ps, SamplingPhase cur_phase,
                                          const int32_t* window, int T) noexcept {
    WindowPhaseCut res{T, false, cur_phase};
    if (!ps.active() || !ps.has_triggers() || window == nullptr || T <= 1) {
        return res;
    }
    for (int i = 1; i < T; ++i) {
        const SamplingPhase next_p = step_phase(ps, cur_phase, window[i]);
        if (next_p != cur_phase) {
            res.T = i + 1;
            res.split_bonus = true;
            res.bonus_phase = next_p;
            return res;
        }
    }
    return res;
}

/// Separated verify-window sampling plan: rows [0..cut.T-2] use `main_params` (pre-boundary phase),
/// and bonus row `cut.T-1` uses `bonus_params` (post-boundary phase when `cut.split_bonus` is true).
struct VerifyWindowSamplingPlan {
    WindowPhaseCut cut{};
    strata::kernels::EdtSamplerParams main_params{};
    strata::kernels::EdtSamplerParams bonus_params{};
    bool bonus_differs = false;

    /// Expands per-row EdtSamplerParams for `sample_token_rows_host` with per-row counters
    /// `base_counter + row` and optional per-row grammar bitmasks (`main_allowed`, `bonus_allowed`).
    std::vector<strata::kernels::EdtSamplerParams> build_row_params(
        const uint32_t* main_allowed = nullptr,
        const uint32_t* bonus_allowed = nullptr,
        size_t mask_words_per_row = 0) const {
        const int rows = (std::max)(cut.T, 0);
        std::vector<strata::kernels::EdtSamplerParams> out;
        out.reserve(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            const bool is_bonus = (r == rows - 1) && cut.split_bonus;
            strata::kernels::EdtSamplerParams rp = is_bonus ? bonus_params : main_params;
            rp.counter = main_params.counter + static_cast<uint64_t>(r);
            if (is_bonus && bonus_allowed != nullptr) {
                rp.allowed = bonus_allowed;
            } else if (main_allowed != nullptr) {
                rp.allowed = main_allowed + static_cast<size_t>(r) * mask_words_per_row;
            }
            out.push_back(rp);
        }
        return out;
    }
};

/// Computes the truncated verify window and separated main vs. bonus SamplerParams in one step.
inline VerifyWindowSamplingPlan plan_verify_window_sampling(
    const strata::kernels::EdtSamplerParams& base,
    const PhaseSampling& ps,
    SamplingPhase cur_phase,
    const int32_t* window,
    int T,
    bool cur_grammar_active,
    bool bonus_grammar_active,
    int staged_hist_n = -1) noexcept {
    VerifyWindowSamplingPlan plan{};
    plan.cut = cut_window_at_phase(ps, cur_phase, window, T);
    plan.main_params = resolve_phase_sampling(base, ps, cur_phase, cur_grammar_active, staged_hist_n);
    const SamplingPhase b_phase = plan.cut.split_bonus ? plan.cut.bonus_phase : cur_phase;
    plan.bonus_params = resolve_phase_sampling(base, ps, b_phase, bonus_grammar_active, staged_hist_n);
    plan.bonus_differs = plan.cut.split_bonus && !same_phase_sampling(plan.main_params, plan.bonus_params);
    return plan;
}

}  // namespace strata::program

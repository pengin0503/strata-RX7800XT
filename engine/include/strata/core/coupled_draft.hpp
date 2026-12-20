// include/strata/core/coupled_draft.hpp - COUPLED DRAFT SAMPLING (STRATA_SPEC_COUPLED=1, off by default).
//
// Under sampling the verify window samples row t of a window at position pos0 as Philox(seed, pos0 + t) over the
// sampler chain (penalties -> top_k -> top_p -> min_p -> temperature -> inverse-CDF pick; verify.cpp run(),
// sampler.cu), and a draft is kept only when it EQUALS that row's pick.  The output is therefore a function of the
// seed alone, whatever the drafts are: drafts only decide how many tokens a window yields.
//
// The MTP draft layer used to propose its ARGMAX.  In coupled mode it SAMPLES instead, with the target's own chain
// (the request's top_k / top_p / min_p / temperature and penalties over the same history) and the SAME uniform the
// target will draw for the row that verifies the draft.  When the draft's distribution is close to the target's,
// the two inverse-CDF picks from one uniform agree far more often than an argmax agrees with a sample; the target's
// pick - and so the text - does not change, because verification is still exact-match against the target's sample.
//
// STRATA_SPEC_GUMBEL=1 (opt-in) replaces the inverse-CDF pick on BOTH sides with a Gumbel-max pick: argmax p_i / E_i,
// E_i ~ Exp(1) keyed by (seed, counter, token id) (sampler.cu `gumbel_exp`).  A token then gets the same noise in the
// draft's and the target's draw whichever other tokens survived either cut, so they agree on the tokens they share;
// with one uniform over two probability-sorted lists, a one-token difference in the lists shifts every later pick.
//
// THE COUNTER ARITHMETIC (all positions are sequence indices; a window's row t holds the token at pos0 + t and its
// pick is the token at pos0 + t + 1, drawn with counter pos0 + t):
//   * MTP cell c pairs the main model's residual at position c with the token at c + 1 and predicts the token at
//     c + 2 (mtp.hpp).
//   * After a window at p with a drafts accepted, the next window starts at p' = p + a + 1 (its row 0 is the token
//     the window picked at row a).  Chain step j (j = 0 ..) runs at cell p + a + j and predicts the token at
//     p + a + j + 2 = p' + j + 1: row j + 1 of the next window, VERIFIED BY ROW j's pick, counter p' + j.
//   * So a draft made at cell c is verified with counter c + 1 - whatever the window size T, the accepted count, a
//     suffix-drafter window in between (its drafts are then simply not used), or `draft_first` (cell p - 1, a = 0 for
//     a window at p).  The kernel reads c from the step record the host already stages for the cell (device memory,
//     so the captured graphs replay with each round's own counter), and the seed and chain from a device copy of the
//     request's SamplerParams, refreshed at the start of every round graph.
//
// THE PENALTY HISTORY.  The verify row j of the next window counts penalties over penalty_rows(consumed', window')
// row j: the last h of (consumed', x', drafts 0 .. j-1), where consumed' is what the session holds after the commit
// and x' the window's pick at row a.  The drafter keeps a device RING of kCoupledHistCap + max_t slots: the host
// stages the base (the last h of consumed' + x', -1 padded in front) in [cap - h, cap) before the round, and draft j
// writes its token to cap + j - so draft j's window is [cap + j - h, cap + j), exactly the row the target will use.
#pragma once

#include "strata/kernels/sampler.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_COUPLED_HD __host__ __device__
#else
#define STRATA_COUPLED_HD
#endif

namespace strata::core {

/// The longest penalty window the coupled drafter mirrors (serve's kPenaltyWindowCap).
inline constexpr int kCoupledHistCap = 4096;

/// Homogeneous-scope upper bound for deterministic Gumbel-Max speculative sampling coupling (shelf 25938e73).
inline constexpr int kSpecSamplingCouplingMaxTopK = 64;

namespace detail {
inline std::atomic<int>& coupled_draft_override() noexcept {
    static std::atomic<int> state{-1};  // -1 = unset (read env dynamically), 0 = off, 1 = on
    return state;
}

inline bool coupled_env_truthy(const char* name) noexcept {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return false;
    if (e[1] == '\0') {
        return e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T';
    }
    auto lower_eq = [](const char* s, const char* target) noexcept -> bool {
        while (*s != '\0' && *target != '\0') {
            if (static_cast<char>(std::tolower(static_cast<unsigned char>(*s))) != *target) return false;
            ++s;
            ++target;
        }
        return *s == '\0' && *target == '\0';
    };
    return lower_eq(e, "true") || lower_eq(e, "on") || lower_eq(e, "yes");
}

STRATA_COUPLED_HD inline bool is_finite_positive_f32(float v) noexcept {
    return (v == v) && (v > 0.0f) && (v <= 3.402823466e+38f);
}
}  // namespace detail

inline bool coupled_draft_env_raw() noexcept {
    return detail::coupled_env_truthy("STRATA_SPEC_COUPLED");
}

/// STRATA_SPEC_PROB=1: probabilistic draft acceptance (core/spec_prob.hpp).  It runs on the coupled drafter's
/// machinery (the chain's sampling over the draft head, the penalty ring), so it switches that setup on too.
inline bool spec_prob_env() noexcept {
    return detail::coupled_env_truthy("STRATA_SPEC_PROB");
}

/// STRATA_SPEC_GUMBEL=1: Gumbel-max coupled draw (read dynamically, never presence-only).
inline bool coupled_gumbel_env() noexcept {
    return detail::coupled_env_truthy("STRATA_SPEC_GUMBEL");
}

/// STRATA_SPEC_SAMPLING_COUPLING=1: opt-in homogeneous-scope deterministic Gumbel-Max speculative sampling coupling
/// (default OFF; parsed dynamically via std::strtol with no static cache).
inline bool spec_sampling_coupling_env() noexcept {
    const char* e = std::getenv("STRATA_SPEC_SAMPLING_COUPLING");
    if (e == nullptr || e[0] == '\0') return false;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return (end != e && *end == '\0' && v == 1L);
}

/// STRATA_SWIFT_DYN_SPEC_DEPTH=1: Swift dynamic speculative depth K (1..6) toggle (read dynamically).
inline bool swift_dyn_spec_depth_env() noexcept {
    return detail::coupled_env_truthy("STRATA_SWIFT_DYN_SPEC_DEPTH");
}

/// Whether coupled draft sampling is enabled (via STRATA_SPEC_COUPLED=1 or --coupled-draft CLI flag), or the
/// probabilistic mode that needs the same buffers and graphs (read dynamically).
inline bool coupled_draft_env() noexcept {
    const int ov = detail::coupled_draft_override().load(std::memory_order_relaxed);
    const bool coupled = (ov >= 0) ? (ov != 0) : coupled_draft_env_raw();
    return coupled || spec_prob_env();
}

inline void set_coupled_draft(bool on) noexcept {
    detail::coupled_draft_override().store(on ? 1 : 0, std::memory_order_relaxed);
}

inline void reset_coupled_draft_override() noexcept {
    detail::coupled_draft_override().store(-1, std::memory_order_relaxed);
}

/// Homogeneous-scope policy classifier for deterministic Gumbel-Max speculative sampling coupling (shelf 25938e73).
enum class SpecSamplingCouplingMode : uint8_t {
    Off = 0,
    GumbelMax = 1,
};

struct SpecSamplingCouplingPolicy {
    SpecSamplingCouplingMode mode = SpecSamplingCouplingMode::Off;
    bool eligible = false;
    int uniform_top_k = 0;

    STRATA_COUPLED_HD constexpr bool active() const noexcept {
        return eligible && mode == SpecSamplingCouplingMode::GumbelMax;
    }
};

/// Device/host predicate for homogeneous-scope Gumbel-Max coupling eligibility independent of env var:
/// eligible iff stochastic (finite temp > 0), 1 <= top_k <= 64, and no DRY/DFA/penalty distortion.
STRATA_COUPLED_HD inline bool spec_sampling_coupling_eligible_core(int top_k, float temp,
                                                                   bool has_penalties) noexcept {
    if (has_penalties) return false;
    if (!detail::is_finite_positive_f32(temp)) return false;
    return top_k >= 1 && top_k <= kSpecSamplingCouplingMaxTopK;
}

/// Host predicate combining opt-in env gate (STRATA_SPEC_SAMPLING_COUPLING=1) and scope eligibility.
inline bool spec_sampling_coupling_eligible(int top_k, float temp, bool has_penalties) noexcept {
    return spec_sampling_coupling_env() && spec_sampling_coupling_eligible_core(top_k, temp, has_penalties);
}

/// Classify a single request under STRATA_SPEC_SAMPLING_COUPLING.
inline SpecSamplingCouplingPolicy classify_spec_sampling_coupling(int top_k, float temp,
                                                                  bool has_penalties) noexcept {
    SpecSamplingCouplingPolicy pol{};
    if (!spec_sampling_coupling_env()) return pol;
    pol.mode = SpecSamplingCouplingMode::GumbelMax;
    if (spec_sampling_coupling_eligible_core(top_k, temp, has_penalties)) {
        pol.eligible = true;
        pol.uniform_top_k = top_k;
    }
    return pol;
}

/// Classify a homogeneous batch: all slots must be stochastic, penalty-free, and share the same top_k in [1, 64].
inline SpecSamplingCouplingPolicy classify_spec_sampling_coupling_batch(const int* top_ks, const float* temps,
                                                                        const bool* has_penalties,
                                                                        int count) noexcept {
    SpecSamplingCouplingPolicy pol{};
    if (!spec_sampling_coupling_env() || count <= 0 || top_ks == nullptr || temps == nullptr) return pol;
    pol.mode = SpecSamplingCouplingMode::GumbelMax;
    const int k0 = top_ks[0];
    for (int i = 0; i < count; ++i) {
        const bool pen = (has_penalties != nullptr) ? has_penalties[i] : false;
        if (!spec_sampling_coupling_eligible_core(top_ks[i], temps[i], pen) || top_ks[i] != k0) {
            return pol;
        }
    }
    pol.eligible = true;
    pol.uniform_top_k = k0;
    return pol;
}

/// Returns true if SamplerParams applies any repeat/freq/presence penalty or logit_bias distortion.
STRATA_COUPLED_HD inline bool sampler_params_has_penalties(const strata::kernels::SamplerParams& p) noexcept {
    const bool pen_window =
        (p.penalty_last_n > 0) &&
        (p.penalty_repeat != 1.0f || p.penalty_freq != 0.0f || p.penalty_present != 0.0f);
    return pen_window || (p.logit_bias != nullptr);
}

/// Host helper: true iff STRATA_SPEC_SAMPLING_COUPLING=1 and `p` is within the homogeneous coupling scope.
inline bool spec_sampling_coupling_active(const strata::kernels::SamplerParams& p) noexcept {
    if (p.greedy) return false;
    return spec_sampling_coupling_eligible(p.top_k, p.temperature, sampler_params_has_penalties(p));
}

/// Deterministic 4-tuple Gumbel-Max noise key derivation: (seed, sample_index + step, attempt, token_id).
/// For attempt == 0, bit-exact with sampler.cu's `gumbel_exp(seed, counter, token)` and compatible with the
/// R45 Wave32 parallel Gumbel-Max butterfly reduction.
STRATA_COUPLED_HD inline uint64_t gumbel_coupling_key(uint64_t seed, uint64_t sample_index, uint64_t step,
                                                      uint32_t attempt, uint32_t token_id) noexcept {
    const uint64_t counter = sample_index + step;
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(attempt) * 0xBF58476D1CE4E5B9ull) ^
                 (static_cast<uint64_t>(token_id) * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
}

/// Open-interval 53-bit uniform U in (0, 1) from (seed, sample_index + step, 0, token_id).
STRATA_COUPLED_HD inline double gumbel_coupling_uniform(uint64_t seed, uint64_t sample_index, uint64_t step,
                                                        uint32_t token_id) noexcept {
    const uint64_t z = gumbel_coupling_key(seed, sample_index, step, 0u, token_id);
    return static_cast<double>((z >> 11u) | 1ull) * (1.0 / 9007199254740992.0);
}

/// Exponential E ~ Exp(1) = -log(U) keyed by (seed, sample_index + step, 0, token_id).
/// For any categorical distribution p, argmax_i (p_i / E_i) is exact-unbiased (Delta-KLD = 0.0).
STRATA_COUPLED_HD inline double gumbel_coupling_exp(uint64_t seed, uint64_t sample_index, uint64_t step,
                                                    uint32_t token_id) noexcept {
    const double u = gumbel_coupling_uniform(seed, sample_index, step, token_id);
#if defined(__CUDACC__) || defined(__HIPCC__)
    return -::log(u);
#else
    return -std::log(u);
#endif
}

/// The MTP cell of chain step j after a window at `p` with `a` drafts accepted (draft() runs step j there).
STRATA_COUPLED_HD inline int64_t coupled_draft_cell(int64_t p, int a, int j) noexcept { return p + a + j; }

/// The Philox counter the verify window will draw for the row that checks the draft made at MTP cell `cell`.
STRATA_COUPLED_HD inline uint64_t coupled_draft_counter(int64_t cell) noexcept {
    return cell < -1 ? 0ull : static_cast<uint64_t>(cell) + 1ull;
}

/// The penalty window the draft layer and the target use: min(penalty_last_n, cap), 0 when penalties are off.
STRATA_COUPLED_HD inline int coupled_hist_len(int penalty_last_n, int cap) noexcept {
    if (penalty_last_n <= 0 || cap <= 0) return 0;
    return penalty_last_n < cap ? penalty_last_n : cap;
}

/// Where draft j's penalty window starts in the ring (base in [cap - h, cap), draft i at cap + i).
STRATA_COUPLED_HD inline int coupled_hist_start(int cap, int j, int h) noexcept { return (cap - h) + j; }

/// Bounds check for draft j's penalty window inside a ring of size `cap + max_drafts`.
STRATA_COUPLED_HD constexpr bool coupled_hist_valid(int cap, int j, int h, int max_drafts) noexcept {
    if (cap <= 0 || j < 0 || h < 0 || max_drafts < 0 || h > cap || j >= max_drafts) return false;
    const int64_t s = static_cast<int64_t>(cap) - h + j;
    return s >= 0 && s + h <= static_cast<int64_t>(cap) + max_drafts;
}

/// The ring's base on the host: the last `h` tokens of (tail[0..n_tail), next), -1 padded in front, into
/// out[0..h) - row 0 of `penalty_rows` for the one-token window [next].
inline void coupled_hist_base(const int32_t* tail, int64_t n_tail, int32_t next, int h, int32_t* out) {
    if (h <= 0 || out == nullptr) return;
    const int64_t safe_tail = n_tail > 0 && tail != nullptr ? n_tail : 0;
    strata::kernels::penalty_rows(tail, safe_tail, &next, 1, h, out);
}

}  // namespace strata::core

// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
// engine/include/strata/kernels/sampler_edt_host.hpp
// Self-contained C++17 header-only host sampler chain with Fixed-Reference
// Entropy Dynamic Temperature (EDT) ported from MistVVK/XeStrata (e188886)
// for strata-RX7800XT.
//
// Chain order (preserving Strata / llama.cpp parity):
//   logit_bias & allowed mask -> penalties -> top_k -> top_p -> min_p ->
//   [optional fixed-reference EDT] -> temperature -> Gumbel-max or Philox draw.
//
// Invariants:
// - Strictly opt-in: `edt = false` by default -> bit-identical to baseline.
// - Zero Intel SYCL / Xe dependencies; pure standard C++17.
#pragma once

#include "strata/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace strata::kernels {

/// Maximum surviving candidates evaluated for Gumbel-max noise draws (matches XeStrata kGumbelK).
inline constexpr int kGumbelK = 20;

/// Maximum top_k candidate buffer width for host sampling (matches XeStrata KMAX).
inline constexpr int kSamplerHostKMax = 64;

/// Extended host SamplerParams adding optional grammar bitmask and Fixed-Reference EDT controls.
/// Inherits all baseline strata::kernels::SamplerParams fields and defaults unchanged.
struct EdtSamplerParams : SamplerParams {
    /// Optional host bitmask: one row of (n_vocab + 31) / 32 words per token row.
    /// A token whose bit is 0 is banned (-inf) before penalties and filters.
    const uint32_t* allowed = nullptr;

    /// Fixed-Reference Entropy Dynamic Temperature (EDT):
    /// After top_k -> top_p -> min_p, computes Shannon entropy H of surviving finite candidates,
    /// alpha = clamp(H / ln(K_ref), 0, 1), and T_eff = edt_min + (edt_max - edt_min) * alpha.
    /// Strictly opt-in (default OFF) so non-EDT runs remain bit-identical to exact baseline.
    bool edt = false;
    float edt_min = 0.30f;
    float edt_max = 0.80f;
    float edt_kref = 8.0f;

    EdtSamplerParams() = default;
    explicit EdtSamplerParams(const SamplerParams& base) noexcept : SamplerParams(base) {}
};

/// Diagnostic / intermediate values produced by Fixed-Reference EDT.
struct EdtResult {
    double entropy = 0.0;              ///< Shannon entropy H (nats) over surviving finite candidates
    double alpha = 0.0;                ///< Normalized entropy clamp(H / ln(K_ref), 0, 1)
    float effective_temperature = 1.0f;///< T_eff = max(edt_min + (edt_max - edt_min) * alpha, 1e-6)
    float inv_temperature = 1.0f;      ///< 1.0f / effective_temperature
    int n_finite = 0;                  ///< Count of finite surviving candidates in [0..n_keep)
};

namespace detail {

inline void philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                             uint32_t k0, uint32_t k1) noexcept {
    const uint32_t hi0 = static_cast<uint32_t>((static_cast<uint64_t>(0x9E3779B9u) * c0) >> 32);
    const uint32_t hi1 = static_cast<uint32_t>((static_cast<uint64_t>(0xBB67AE85u) * c2) >> 32);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
}

inline float philox_uniform(uint64_t seed, uint64_t counter) noexcept {
    uint32_t c0 = static_cast<uint32_t>(counter);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = static_cast<uint32_t>(seed);
    uint32_t c3 = static_cast<uint32_t>(seed >> 32);
    for (int i = 0; i < 10; ++i) {
        philox4x32_round(c0, c1, c2, c3, static_cast<uint32_t>(i), 0u);
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);  // 24 bits: uniform in [0, 1), never 1.0
}

inline uint64_t kh_mix(uint64_t z) noexcept {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline double gumbel_noise(uint64_t seed, uint64_t counter, uint32_t token) noexcept {
    const uint64_t h = kh_mix(kh_mix(kh_mix(seed) ^ counter) ^
                              (static_cast<uint64_t>(token) * 0xD6E8FEB86659FD93ull));
    const double u = static_cast<double>((h >> 11) | 1ull) * (1.0 / 9007199254740992.0);  // (0, 1)
    return -std::log(-std::log(u));
}

inline float apply_penalties_host(float logit, int count, const SamplerParams& p) noexcept {
    if (count <= 0) return logit;
    if (logit <= 0.0f) {
        logit *= p.penalty_repeat;
    } else {
        logit /= p.penalty_repeat;
    }
    logit -= static_cast<float>(count) * p.penalty_freq +
             (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

}  // namespace detail

/// Computes Fixed-Reference Entropy Dynamic Temperature (EDT) from surviving post-(top_k -> top_p -> min_p)
/// logits in `sel_logit[0..n_keep)`.
///
/// Formula:
///   H     = -sum_{i finite} p_i * ln(p_i), where p_i = softmax(sel_logit_i)
///   K_ref = max(edt_kref, 1.000001)
///   alpha = clamp(H / ln(K_ref), 0.0, 1.0)
///   T_eff = max(edt_min + (edt_max - edt_min) * alpha, 1e-6)
inline EdtResult compute_fixed_reference_edt(const float* sel_logit, int n_keep,
                                             float edt_min, float edt_max,
                                             float edt_kref) noexcept {
    using D = double;
    EdtResult res{};
    int n_fin = 0;
    D z_max = 0.0;
    if (sel_logit != nullptr && n_keep > 0) {
        for (int i = 0; i < n_keep; ++i) {
            const float raw = sel_logit[i];
            if (std::isfinite(raw)) {
                const D z = static_cast<D>(raw);
                z_max = (n_fin == 0) ? z : std::fmax(z_max, z);
                ++n_fin;
            }
        }
    }
    res.n_finite = n_fin;
    D entropy = 0.0;
    D alpha = 0.0;
    if (n_fin >= 2) {
        D sum_w = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            const float raw = sel_logit[i];
            if (std::isfinite(raw)) {
                sum_w += std::exp(static_cast<D>(raw) - z_max);
            }
        }
        if (sum_w > 0.0) {
            const D inv_sum = 1.0 / sum_w;
            for (int i = 0; i < n_keep; ++i) {
                const float raw = sel_logit[i];
                if (std::isfinite(raw)) {
                    const D p_i = std::exp(static_cast<D>(raw) - z_max) * inv_sum;
                    if (p_i > 0.0) {
                        entropy -= p_i * std::log(p_i);
                    }
                }
            }
            const D kref = std::fmax(static_cast<D>(edt_kref), 1.000001);
            alpha = std::clamp(entropy / std::log(kref), 0.0, 1.0);
        }
    }
    const float lo = std::isfinite(edt_min) ? edt_min : 0.30f;
    const float hi = std::isfinite(edt_max) ? edt_max : 0.80f;
    const float raw_t = static_cast<float>(static_cast<D>(lo) + (static_cast<D>(hi) - static_cast<D>(lo)) * alpha);
    const float eff_t = std::fmax(raw_t, 1.0e-6f);
    res.entropy = entropy;
    res.alpha = alpha;
    res.effective_temperature = eff_t;
    res.inv_temperature = 1.0f / eff_t;
    return res;
}

/// Applies top_p -> min_p -> [optional EDT] -> temperature -> Gumbel-max / Philox selection on a pre-sorted
/// top-k candidate list `sel_ids[0..k)` / `sel_logit[0..k)`.
/// `row_offset` is added to `pp.counter` (pass 0 when `pp.counter` is already per-row).
inline int pick_from_list_host(const int* sel_ids, const float* sel_logit, int k,
                               const EdtSamplerParams& pp, int row_offset,
                               EdtResult* out_edt = nullptr) noexcept {
    using D = double;
    if (sel_ids == nullptr || sel_logit == nullptr || k <= 0) {
        return 0;
    }

    float inv_t = pp.temperature > 0.0f ? 1.0f / pp.temperature : 0.0f;
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) {
        mx = std::fmax(mx, sel_logit[i]);
    }

    // If the top surviving candidate is non-finite (+inf or -inf/NaN), handle cleanly without NaN propagation.
    if (!std::isfinite(mx)) {
        if (out_edt != nullptr && pp.edt && pp.temperature > 0.0f && !pp.greedy) {
            *out_edt = compute_fixed_reference_edt(sel_logit, 1, pp.edt_min, pp.edt_max, pp.edt_kref);
        }
        return sel_ids[0];
    }

    if (pp.top_p < 1.0f) {
        D sum = 0.0;
        for (int i = 0; i < k; ++i) {
            sum += std::exp(static_cast<D>(sel_logit[i]) - static_cast<D>(mx));
        }
        D cum = 0.0;
        int cut = k;
        if (sum > 0.0) {
            for (int i = 0; i < k; ++i) {
                cum += std::exp(static_cast<D>(sel_logit[i]) - static_cast<D>(mx)) / sum;
                if (cum >= static_cast<D>(pp.top_p)) {
                    cut = i + 1;
                    break;
                }
            }
        }
        if (cut < pp.min_keep) {
            cut = pp.min_keep < k ? pp.min_keep : k;
        }
        n_keep = cut;
    }

    if (pp.min_p > 0.0f) {
        const float thresh = sel_logit[0] + std::log(pp.min_p);
        for (int i = 0; i < n_keep; ++i) {
            if (sel_logit[i] < thresh) {
                n_keep = i;
                break;
            }
        }
    }
    n_keep = (std::max)(n_keep, 1);  // First entry is never cut (its own logit is the threshold base).

    if (pp.edt && pp.temperature > 0.0f && !pp.greedy) {
        const EdtResult edt_res = compute_fixed_reference_edt(sel_logit, n_keep,
                                                              pp.edt_min, pp.edt_max, pp.edt_kref);
        inv_t = edt_res.inv_temperature;
        if (out_edt != nullptr) {
            *out_edt = edt_res;
        }
    } else if (out_edt != nullptr) {
        EdtResult base_res{};
        base_res.effective_temperature = pp.temperature;
        base_res.inv_temperature = inv_t;
        out_edt->entropy = base_res.entropy;
        out_edt->alpha = base_res.alpha;
        out_edt->effective_temperature = base_res.effective_temperature;
        out_edt->inv_temperature = base_res.inv_temperature;
        out_edt->n_finite = n_keep;
    }

    // Gumbel pick draws over the top kGumbelK survivors only (matching XeStrata kernel).
    const int nb = (pp.gumbel && n_keep > kGumbelK) ? kGumbelK : n_keep;
    auto scaled = [&](int i) noexcept { return sel_logit[i] * inv_t; };
    float smx = scaled(0);
    for (int i = 1; i < nb; ++i) {
        smx = std::fmax(smx, scaled(i));
    }

    D sum = 0.0;
    if (!pp.gumbel) {
        for (int i = 0; i < nb; ++i) {
            sum += std::exp(static_cast<D>(scaled(i)) - static_cast<D>(smx));
        }
    }

    int pick = sel_ids[nb - 1];
    const uint64_t draw_counter = pp.counter + static_cast<uint64_t>(row_offset);
    if (pp.gumbel) {
        D best = -std::numeric_limits<D>::infinity();
        for (int i = 0; i < nb; ++i) {
            const D g = static_cast<D>(scaled(i)) - static_cast<D>(smx) +
                        detail::gumbel_noise(pp.seed, draw_counter, static_cast<uint32_t>(sel_ids[i]));
            if (g > best) {
                best = g;
                pick = sel_ids[i];
            }
        }
    } else {
        const float u = detail::philox_uniform(pp.seed, draw_counter);
        D cum = 0.0;
        for (int i = 0; i < nb; ++i) {
            cum += std::exp(static_cast<D>(scaled(i)) - static_cast<D>(smx)) / sum;
            if (static_cast<D>(u) < cum) {
                pick = sel_ids[i];
                break;
            }
        }
    }
    return pick;
}

namespace detail {

inline int sample_single_row_host(const float* row_logits, int n_vocab,
                                  const int* row_history, int history_len,
                                  const uint32_t* row_mask,
                                  const EdtSamplerParams& p, int row_offset,
                                  std::vector<float>& score,
                                  std::vector<int>& cand,
                                  EdtResult* out_edt) {
    constexpr float kNone = -std::numeric_limits<float>::infinity();
    const bool greedy = p.greedy || p.temperature <= 0.0f;

    std::unordered_map<int, int> counts;
    if (row_history != nullptr && history_len > 0 && p.penalty_last_n > 0) {
        const int hlen = (std::max)(0, (std::min)(p.penalty_last_n, history_len));
        const int* h = row_history + (history_len - hlen);
        for (int i = 0; i < hlen; ++i) {
            if (h[i] >= 0 && h[i] < n_vocab) {
                ++counts[h[i]];
            }
        }
    }

    score.resize(static_cast<size_t>(n_vocab));
    for (int v = 0; v < n_vocab; ++v) {
        float s = (row_mask != nullptr && !((row_mask[v >> 5] >> (v & 31)) & 1u))
                      ? kNone
                      : (p.logit_bias != nullptr ? row_logits[v] + p.logit_bias[v] : row_logits[v]);
        if (!counts.empty()) {
            if (const auto it = counts.find(v); it != counts.end()) {
                s = apply_penalties_host(s, it->second, p);
            }
        }
        score[static_cast<size_t>(v)] = s;
    }

    // Argmax order: higher score wins, lowest id breaks ties, NaN and -inf never win.
    auto better = [&](int a, int b) noexcept {
        const float sa = score[static_cast<size_t>(a)];
        const float sb = score[static_cast<size_t>(b)];
        return sa > sb || (sa == sb && a < b);
    };

    if (greedy) {
        int best = -1;
        for (int v = 0; v < n_vocab; ++v) {
            if (score[static_cast<size_t>(v)] > kNone && (best < 0 || better(v, best))) {
                best = v;
            }
        }
        if (out_edt != nullptr) {
            *out_edt = EdtResult{0.0, 0.0, 0.0f, 0.0f, best >= 0 ? 1 : 0};
        }
        return best >= 0 ? best : 0;
    }

    const int k = (std::min)(n_vocab, (p.top_k > 0 && p.top_k < kSamplerHostKMax) ? p.top_k : kSamplerHostKMax);
    cand.clear();
    if (cand.capacity() < static_cast<size_t>(n_vocab)) {
        cand.reserve(static_cast<size_t>(n_vocab));
    }
    for (int v = 0; v < n_vocab; ++v) {
        if (score[static_cast<size_t>(v)] > kNone) {
            cand.push_back(v);
        }
    }

    const size_t take = (std::min)(cand.size(), static_cast<size_t>(k));
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(take), cand.end(), better);

    int sel_ids[kSamplerHostKMax] = {};
    float sel_logit[kSamplerHostKMax] = {};
    for (int i = 0; i < k; ++i) {
        const bool real = static_cast<size_t>(i) < take;
        sel_ids[i] = real ? cand[static_cast<size_t>(i)] : 0;
        sel_logit[i] = real ? score[static_cast<size_t>(cand[static_cast<size_t>(i)])] : kNone;
    }
    return pick_from_list_host(sel_ids, sel_logit, k, p, row_offset, out_edt);
}

}  // namespace detail

/// Host-side sampler with shared `EdtSamplerParams` across all `n_tokens` rows:
/// `logits` (n_tokens x n_vocab), `history` (n_tokens x history_len, or null),
/// `p.logit_bias` and `p.allowed` host arrays; writes one token id per row into `out`.
inline void sample_tokens_host(const float* logits, int n_tokens, int n_vocab,
                               const int* history, int history_len,
                               const EdtSamplerParams& p, int* out,
                               EdtResult* out_edt = nullptr) {
    if (logits == nullptr || out == nullptr || n_tokens <= 0 || n_vocab <= 0) {
        return;
    }
    const size_t words = static_cast<size_t>(n_vocab + 31) / 32;
    std::vector<float> score;
    std::vector<int> cand;
    for (int t = 0; t < n_tokens; ++t) {
        const float* row_logits = logits + static_cast<size_t>(t) * static_cast<size_t>(n_vocab);
        const int* row_hist = (history != nullptr && history_len > 0)
                                  ? (history + static_cast<size_t>(t) * static_cast<size_t>(history_len))
                                  : nullptr;
        const uint32_t* row_mask = (p.allowed != nullptr) ? (p.allowed + static_cast<size_t>(t) * words) : nullptr;
        out[t] = detail::sample_single_row_host(row_logits, n_vocab, row_hist, history_len, row_mask, p, t,
                                                score, cand, out_edt != nullptr ? (out_edt + t) : nullptr);
    }
}

/// Overload accepting baseline `SamplerParams` directly (always runs with `edt = false`, bit-identical).
inline void sample_tokens_host(const float* logits, int n_tokens, int n_vocab,
                               const int* history, int history_len,
                               const SamplerParams& p, int* out) {
    sample_tokens_host(logits, n_tokens, n_vocab, history, history_len, EdtSamplerParams(p), out, nullptr);
}

/// Per-row host sampler for verify-window boundary separation (e.g. rows 0..T-2 under pre-boundary phase
/// and bonus row T-1 under post-boundary phase).
/// Each `params[t]` carries its own `counter` (not offset by `t`) and its own `allowed` pointer (for row `t`).
/// A negative `params[t].penalty_last_n` skips row `t` and leaves `out[t]` unchanged (matching XeStrata).
inline void sample_token_rows_host(const float* logits, int n_tokens, int n_vocab,
                                   const int* history, int history_len,
                                   const EdtSamplerParams* params, int* out,
                                   EdtResult* out_edt = nullptr) {
    if (logits == nullptr || params == nullptr || out == nullptr || n_tokens <= 0 || n_vocab <= 0) {
        return;
    }
    std::vector<float> score;
    std::vector<int> cand;
    for (int t = 0; t < n_tokens; ++t) {
        const EdtSamplerParams& rp = params[t];
        if (rp.penalty_last_n < 0) {
            continue;
        }
        const float* row_logits = logits + static_cast<size_t>(t) * static_cast<size_t>(n_vocab);
        const int* row_hist = (history != nullptr && history_len > 0)
                                  ? (history + static_cast<size_t>(t) * static_cast<size_t>(history_len))
                                  : nullptr;
        out[t] = detail::sample_single_row_host(row_logits, n_vocab, row_hist, history_len, rp.allowed, rp, 0,
                                                score, cand, out_edt != nullptr ? (out_edt + t) : nullptr);
    }
}

}  // namespace strata::kernels

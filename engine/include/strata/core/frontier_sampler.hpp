// engine/include/strata/core/frontier_sampler.hpp
// PR #15 Package G3 + PR #19 W2-04: Frontier Zero-VRAM Sampler Pack (EES + EDT + CCD/EAACD)
// Header-only C++17, zero external dependencies, zero VRAM, zero per-token heap allocations.
//
// Strictly opt-in (all default OFF -> branchless 0-op bit-exact passthrough, delta-KLD = 0):
//   1. EES (Entropy Equilibrium Sampling, EMNLP 2026):
//        STRATA_SAMPLER_EES=1          (default: off)
//        STRATA_SAMPLER_EES_TOP_M=256  (default: 256; O(V) L1-resident min-heap partial selection)
//   2. EDT (Entropy-Based Dynamic Temperature, arXiv:2403.14541):
//        STRATA_SAMPLER_EDT=1          (default: off)
//        STRATA_SAMPLER_EDT_T0=0.6     (default: 0.6)
//        STRATA_SAMPLER_EDT_N=0.8      (default: 0.8, 0 < N < 1)
//        STRATA_SAMPLER_EDT_THETA=1.0  (default: 1.0)
//        STRATA_SAMPLER_EDT_T_MIN=0.05 (default: 0.05)
//        STRATA_SAMPLER_EDT_T_MAX=2.0  (default: 2.0)
//   3. CCD / EAACD (Confidence-Driven / MoE Expert-Aware Contrastive Decoding,
//                   arXiv:2602.18232 & arXiv:2607.20426):
//        STRATA_SAMPLER_CCD=1             (default: off)
//        STRATA_SAMPLER_CCD_ALPHA=0.3     (default: 0.3)
//        STRATA_SAMPLER_CCD_CONF_THRESH=0.70 (default: 0.70)
//        STRATA_SAMPLER_CCD_BETA=0.1      (default: 0.1, plausibility mask)
//
// Strictly no `ink_*` modifications. Win11 MSVC/Clang-CL + GCC/Clang portable.
#pragma once
#ifndef STRATA_CORE_FRONTIER_SAMPLER_HPP
#define STRATA_CORE_FRONTIER_SAMPLER_HPP

#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::core {

// -----------------------------------------------------------------------------
// Default constants
// -----------------------------------------------------------------------------
constexpr size_t kDefaultEesTopM = 256;
constexpr size_t kMaxEesTopM = 16384;

constexpr float kDefaultEdtT0 = 0.6f;
constexpr float kDefaultEdtN = 0.8f;
constexpr float kDefaultEdtTheta = 1.0f;
constexpr float kDefaultEdtTMin = 0.05f;
constexpr float kDefaultEdtTMax = 2.0f;
constexpr double kEdtEntropyFloor = 1e-4;

constexpr float kDefaultCcdAlpha = 0.3f;
constexpr float kDefaultCcdConfThresh = 0.70f;
constexpr float kDefaultCcdBeta = 0.1f;

// -----------------------------------------------------------------------------
// Configuration & env parsing (strictly opt-in, all default OFF)
// -----------------------------------------------------------------------------
struct FrontierSamplerConfig {
    // (1) EES
    bool ees_enabled = false;
    size_t ees_top_m = kDefaultEesTopM;

    // (2) EDT
    bool edt_enabled = false;
    float edt_t0 = kDefaultEdtT0;
    float edt_n = kDefaultEdtN;
    float edt_theta = kDefaultEdtTheta;
    float edt_t_min = kDefaultEdtTMin;
    float edt_t_max = kDefaultEdtTMax;

    // (3) CCD / EAACD
    bool ccd_enabled = false;
    float ccd_alpha = kDefaultCcdAlpha;
    float ccd_conf_thresh = kDefaultCcdConfThresh;
    float ccd_beta = kDefaultCcdBeta;

    // Branchless bitwise flag check for zero-overhead OFF fast-path.
    bool any_enabled() const noexcept {
        return (static_cast<unsigned>(ees_enabled) |
                static_cast<unsigned>(edt_enabled) |
                static_cast<unsigned>(ccd_enabled)) != 0u;
    }
};

namespace detail {

inline bool env_trailing_ok(const char* end, const char* start) noexcept {
    if (end == start || end == nullptr) return false;
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)) != 0) ++end;
    return *end == '\0';
}

inline bool parse_env_flag_1(const char* env_name, const char* override_val = nullptr) noexcept {
    return strata::common::is_exact_one(
        (override_val != nullptr) ? override_val : strata::common::default_env_lookup(env_name));
}

inline float parse_env_float(const char* env_name,
                             float default_val,
                             float min_val,
                             float max_val,
                             const char* override_val = nullptr) noexcept {
    const char* env = (override_val != nullptr) ? override_val : strata::common::default_env_lookup(env_name);
    if (env == nullptr || *env == '\0') return default_val;
    char* end = nullptr;
    const float parsed = std::strtof(env, &end);
    if (!env_trailing_ok(end, env) || !std::isfinite(parsed) || parsed < min_val || parsed > max_val) {
        return default_val;
    }
    return parsed;
}

inline size_t parse_env_size(const char* env_name,
                             size_t default_val,
                             size_t min_val,
                             size_t max_val,
                             const char* override_val = nullptr) noexcept {
    const char* env = (override_val != nullptr) ? override_val : strata::common::default_env_lookup(env_name);
    if (env == nullptr || *env == '\0') return default_val;
    while (*env != '\0' && std::isspace(static_cast<unsigned char>(*env)) != 0) ++env;
    if (*env == '-' || *env == '\0') return default_val;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (!env_trailing_ok(end, env) || parsed < min_val || parsed > max_val) {
        return default_val;
    }
    return static_cast<size_t>(parsed);
}

struct CandidateLogit {
    float logit;
    uint32_t id;
};

inline bool heap_better_candidate(const CandidateLogit& a, const CandidateLogit& b) noexcept {
    return (a.logit > b.logit) || (a.logit == b.logit && a.id < b.id);
}

inline void sift_down_min_heap(CandidateLogit* heap, size_t n, size_t pos) noexcept {
    const CandidateLogit item = heap[pos];
    const size_t half = n >> 1;
    while (pos < half) {
        size_t worst = (pos << 1) + 1;
        const size_t right = worst + 1;
        if (right < n && heap_better_candidate(heap[worst], heap[right])) {
            worst = right;
        }
        if (!heap_better_candidate(item, heap[worst])) break;
        heap[pos] = heap[worst];
        pos = worst;
    }
    heap[pos] = item;
}

inline void heap_replace_min(CandidateLogit* heap, size_t m, float& min_val, float v, size_t idx) noexcept {
    if (v > min_val && std::isfinite(v)) {
        heap[0] = {v, static_cast<uint32_t>(idx)};
        sift_down_min_heap(heap, m, 0);
        min_val = heap[0].logit;
    }
}

inline size_t finalize_top_m_descending(CandidateLogit* data, size_t count) noexcept {
    std::sort(data, data + count, heap_better_candidate);
    size_t active_m = 0;
    while (active_m < count && std::isfinite(data[active_m].logit)) {
        ++active_m;
    }
    return active_m;
}

// O(V) zero-allocation partial selection of top-M finite logits using an L1-resident min-heap
// with 4-wide unrolled threshold scan, followed by descending sort of the M selected entries.
// Non-finite inputs (NaN, +inf, -inf) are safely excluded without poisoning active_m.
inline size_t select_top_m_descending(const float* logits,
                                      size_t vocab_size,
                                      size_t top_m,
                                      std::vector<CandidateLogit>& out) {
    if (logits == nullptr || vocab_size == 0 || top_m == 0) {
        out.clear();
        return 0;
    }
    const size_t m = std::min(vocab_size, top_m);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    out.resize(m);
    CandidateLogit* heap = out.data();

    for (size_t i = 0; i < m; ++i) {
        const float v = logits[i];
        heap[i] = {std::isfinite(v) ? v : neg_inf, static_cast<uint32_t>(i)};
    }
    for (size_t i = m >> 1; i > 0; --i) {
        sift_down_min_heap(heap, m, i - 1);
    }

    float min_val = heap[0].logit;
    size_t i = m;
    for (; i + 4 <= vocab_size; i += 4) {
        const float v0 = logits[i];
        const float v1 = logits[i + 1];
        const float v2 = logits[i + 2];
        const float v3 = logits[i + 3];
        if ((static_cast<unsigned>(v0 > min_val) | static_cast<unsigned>(v1 > min_val) |
             static_cast<unsigned>(v2 > min_val) | static_cast<unsigned>(v3 > min_val)) != 0u) {
            heap_replace_min(heap, m, min_val, v0, i);
            heap_replace_min(heap, m, min_val, v1, i + 1);
            heap_replace_min(heap, m, min_val, v2, i + 2);
            heap_replace_min(heap, m, min_val, v3, i + 3);
        }
    }
    for (; i < vocab_size; ++i) {
        const float v = logits[i];
        if (v > min_val) heap_replace_min(heap, m, min_val, v, i);
    }
    return finalize_top_m_descending(heap, m);
}

// Compute softmax probabilities (in double precision) and Shannon entropy H (nats)
// over the sorted finite top-M candidates. Returns top-1 probability p_top1.
inline double compute_top_m_probs_and_entropy(const CandidateLogit* sorted_top_m,
                                              size_t active_m,
                                              std::vector<double>& probs_out,
                                              double& entropy_out) {
    probs_out.resize(active_m);
    if (active_m == 0) {
        entropy_out = 0.0;
        return 0.0;
    }
    const double max_l = static_cast<double>(sorted_top_m[0].logit);
    double sum_exp = 0.0;
    for (size_t i = 0; i < active_m; ++i) {
        const double e = std::exp(static_cast<double>(sorted_top_m[i].logit) - max_l);
        probs_out[i] = e;
        sum_exp += e;
    }
    if (sum_exp <= 0.0 || !std::isfinite(sum_exp)) {
        std::fill_n(probs_out.data(), active_m, 0.0);
        entropy_out = 0.0;
        return 0.0;
    }
    const double inv_sum = 1.0 / sum_exp;
    double h = 0.0;
    for (size_t i = 0; i < active_m; ++i) {
        const double p = probs_out[i] * inv_sum;
        probs_out[i] = p;
        if (p > 0.0) h -= p * std::log(p);
    }
    entropy_out = (h > 0.0) ? h : 0.0;
    return probs_out[0];
}

// EES first-crossing cutoff on sorted descending probabilities probs[0..active_m-1].
// Finds first k in [2, active_m] where P_k > H_bar_k = H_k / ln(k), and returns
// preceding prefix size k* = k - 1 (minimum 1). If no crossing, returns active_m.
inline size_t compute_ees_cutoff_from_probs(const double* probs, size_t active_m) noexcept {
    if (active_m <= 1) return active_m;
    constexpr double kCrossingEps = 1e-7;
    double p_cum = probs[0];
    double s_cum = (probs[0] > 0.0) ? (-probs[0] * std::log(probs[0])) : 0.0;

    for (size_t k = 2; k <= active_m; ++k) {
        const double p_i = probs[k - 1];
        p_cum += p_i;
        if (p_i > 0.0) s_cum -= p_i * std::log(p_i);
        double h_k = 0.0;
        if (p_cum > 0.0) {
            h_k = s_cum / p_cum + std::log(p_cum);
            if (h_k < 0.0) h_k = 0.0;
        }
        const double h_bar_k = h_k / std::log(static_cast<double>(k));
        if (p_cum > h_bar_k + kCrossingEps) return k - 1;
    }
    return active_m;
}

inline void mask_outside_top_k(float* logits,
                               size_t vocab_size,
                               const CandidateLogit* top_m,
                               size_t k_star) noexcept {
    std::fill_n(logits, vocab_size, -std::numeric_limits<float>::infinity());
    for (size_t i = 0; i < k_star; ++i) {
        logits[top_m[i].id] = top_m[i].logit;
    }
}

inline void scale_finite_logits(float* logits, size_t vocab_size, float inv_t) noexcept {
    for (size_t i = 0; i < vocab_size; ++i) {
        if (std::isfinite(logits[i])) logits[i] *= inv_t;
    }
}

// Shared plausibility-masked CCD contrastive pass. When `rebuild_top_m != nullptr`,
// maintains the top-M min-heap of post-CCD finite logits in-flight to eliminate a
// second full-vocab scan when EDT or EES follows in the composed pipeline.
// When `skip_writeback == true` (fused CCD -> EES), skips writing 248K `upper_logits`
// entries because EES immediately overwrites the full array via `mask_outside_top_k`.
inline size_t apply_ccd_contrastive_pass(float* upper_logits,
                                         const float* lower_logits,
                                         size_t vocab_size,
                                         float max_logit,
                                         float alpha,
                                         float beta,
                                         std::vector<CandidateLogit>* rebuild_top_m,
                                         size_t top_m_cap,
                                         size_t* active_m_out,
                                         bool skip_writeback = false) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float safe_alpha = (std::isfinite(alpha) && alpha >= 0.0f) ? alpha : 0.0f;
    const float plaus_logit_thresh =
        (std::isfinite(max_logit) && beta > 0.0f && std::isfinite(beta))
            ? (max_logit + std::log(beta))
            : neg_inf;
    const float one_plus_alpha = 1.0f + safe_alpha;

    const bool track_heap = (rebuild_top_m != nullptr && top_m_cap > 0);
    const size_t cap = track_heap ? std::min(vocab_size, top_m_cap) : 0;
    size_t heap_size = 0;
    float heap_min = neg_inf;
    CandidateLogit* heap = nullptr;
    if (track_heap) {
        rebuild_top_m->resize(cap);
        heap = rebuild_top_m->data();
    }

    size_t plausible_count = 0;
    auto handle_plausible = [&](size_t idx, float lu) noexcept {
        if (!std::isfinite(lu)) {
            if (!skip_writeback) upper_logits[idx] = neg_inf;
            return;
        }
        (void) one_plus_alpha;
        const float ll = lower_logits[idx];
        const double l_lo = std::isfinite(ll) ? static_cast<double>(ll) : static_cast<double>(lu);
        const float adj = static_cast<float>(
            static_cast<double>(lu) + static_cast<double>(safe_alpha) * (static_cast<double>(lu) - l_lo));
        const float safe_adj = std::isfinite(adj) ? adj : neg_inf;
        if (!skip_writeback) upper_logits[idx] = safe_adj;
        ++plausible_count;
        if (track_heap && std::isfinite(safe_adj)) {
            if (heap_size < cap) {
                heap[heap_size++] = {safe_adj, static_cast<uint32_t>(idx)};
                if (heap_size == cap) {
                    for (size_t k = cap >> 1; k > 0; --k) sift_down_min_heap(heap, cap, k - 1);
                    heap_min = heap[0].logit;
                }
            } else if (safe_adj > heap_min) {
                heap[0] = {safe_adj, static_cast<uint32_t>(idx)};
                sift_down_min_heap(heap, cap, 0);
                heap_min = heap[0].logit;
            }
        }
    };

    if (skip_writeback && std::isfinite(plaus_logit_thresh)) {
        size_t i = 0;
        for (; i + 4 <= vocab_size; i += 4) {
            const float v0 = upper_logits[i];
            const float v1 = upper_logits[i + 1];
            const float v2 = upper_logits[i + 2];
            const float v3 = upper_logits[i + 3];
            if ((static_cast<unsigned>(v0 >= plaus_logit_thresh) |
                 static_cast<unsigned>(v1 >= plaus_logit_thresh) |
                 static_cast<unsigned>(v2 >= plaus_logit_thresh) |
                 static_cast<unsigned>(v3 >= plaus_logit_thresh)) != 0u) {
                if (v0 >= plaus_logit_thresh) handle_plausible(i, v0);
                if (v1 >= plaus_logit_thresh) handle_plausible(i + 1, v1);
                if (v2 >= plaus_logit_thresh) handle_plausible(i + 2, v2);
                if (v3 >= plaus_logit_thresh) handle_plausible(i + 3, v3);
            }
        }
        for (; i < vocab_size; ++i) {
            const float lu = upper_logits[i];
            if (lu >= plaus_logit_thresh) handle_plausible(i, lu);
        }
    } else {
        for (size_t i = 0; i < vocab_size; ++i) {
            const float lu = upper_logits[i];
            if (lu >= plaus_logit_thresh) {
                handle_plausible(i, lu);
            } else if (!skip_writeback) {
                upper_logits[i] = neg_inf;
            }
        }
    }

    if (track_heap) {
        rebuild_top_m->resize(heap_size);
        const size_t active = finalize_top_m_descending(heap, heap_size);
        if (active_m_out) *active_m_out = active;
    }
    return plausible_count;
}

}  // namespace detail

inline FrontierSamplerConfig frontier_sampler_config_from_env() noexcept {
    FrontierSamplerConfig cfg;
    cfg.ees_enabled = detail::parse_env_flag_1("STRATA_SAMPLER_EES");
    cfg.ees_top_m = detail::parse_env_size("STRATA_SAMPLER_EES_TOP_M", kDefaultEesTopM, 2, kMaxEesTopM);

    cfg.edt_enabled = detail::parse_env_flag_1("STRATA_SAMPLER_EDT");
    cfg.edt_t0 = detail::parse_env_float("STRATA_SAMPLER_EDT_T0", kDefaultEdtT0, 1e-3f, 10.0f);
    cfg.edt_n = detail::parse_env_float("STRATA_SAMPLER_EDT_N", kDefaultEdtN, 1e-4f, 0.9999f);
    cfg.edt_theta = detail::parse_env_float("STRATA_SAMPLER_EDT_THETA", kDefaultEdtTheta, 0.0f, 20.0f);
    cfg.edt_t_min = detail::parse_env_float("STRATA_SAMPLER_EDT_T_MIN", kDefaultEdtTMin, 1e-3f, 5.0f);
    cfg.edt_t_max = detail::parse_env_float(
        "STRATA_SAMPLER_EDT_T_MAX", std::max(kDefaultEdtTMax, cfg.edt_t_min), cfg.edt_t_min, 10.0f);

    cfg.ccd_enabled = detail::parse_env_flag_1("STRATA_SAMPLER_CCD");
    cfg.ccd_alpha = detail::parse_env_float("STRATA_SAMPLER_CCD_ALPHA", kDefaultCcdAlpha, 0.0f, 5.0f);
    cfg.ccd_conf_thresh = detail::parse_env_float("STRATA_SAMPLER_CCD_CONF_THRESH", kDefaultCcdConfThresh, 0.0f, 1.0f);
    cfg.ccd_beta = detail::parse_env_float("STRATA_SAMPLER_CCD_BETA", kDefaultCcdBeta, 0.0f, 1.0f);
    return cfg;
}

// -----------------------------------------------------------------------------
// Reusable scratch buffer (zero per-token heap allocations after warm-up)
// -----------------------------------------------------------------------------
struct FrontierSamplerScratch {
    std::vector<detail::CandidateLogit> top_m;
    std::vector<double> probs;

    void reserve(size_t m = kDefaultEesTopM) {
        top_m.reserve(m);
        probs.reserve(m);
    }
};

// -----------------------------------------------------------------------------
// Diagnostics / telemetry result
// -----------------------------------------------------------------------------
struct FrontierSamplerResult {
    bool passthrough = true;

    // CCD diagnostics
    bool ccd_applied = false;
    float ccd_top1_prob = 0.0f;
    size_t ccd_plausible_count = 0;

    // EDT diagnostics
    bool edt_applied = false;
    float edt_entropy = 0.0f;
    float edt_t_eff = 1.0f;

    // EES diagnostics
    bool ees_applied = false;
    size_t ees_k_star = 0;
    size_t ees_top_m_used = 0;
};

// -----------------------------------------------------------------------------
// Primitive 1: EES (Entropy Equilibrium Sampling, EMNLP 2026)
// -----------------------------------------------------------------------------
inline size_t apply_ees(float* logits,
                        size_t vocab_size,
                        size_t top_m,
                        FrontierSamplerScratch& scratch) {
    if (logits == nullptr || vocab_size == 0 || top_m == 0) return 0;
    const size_t effective_m = std::min(vocab_size, top_m);
    const size_t active_m = detail::select_top_m_descending(logits, vocab_size, effective_m, scratch.top_m);
    if (active_m <= 1) {
        if (active_m == 1 && vocab_size > 1) {
            detail::mask_outside_top_k(logits, vocab_size, scratch.top_m.data(), 1);
        }
        return active_m;
    }

    double entropy = 0.0;
    detail::compute_top_m_probs_and_entropy(scratch.top_m.data(), active_m, scratch.probs, entropy);
    const size_t k_star = detail::compute_ees_cutoff_from_probs(scratch.probs.data(), active_m);

    if (k_star < vocab_size) {
        detail::mask_outside_top_k(logits, vocab_size, scratch.top_m.data(), k_star);
    }
    return k_star;
}

// -----------------------------------------------------------------------------
// Primitive 2: EDT (Entropy-Based Dynamic Temperature, arXiv:2403.14541)
// -----------------------------------------------------------------------------
inline float compute_edt_temperature(double entropy,
                                     float t0 = kDefaultEdtT0,
                                     float n_base = kDefaultEdtN,
                                     float theta = kDefaultEdtTheta,
                                     float t_min = kDefaultEdtTMin,
                                     float t_max = kDefaultEdtTMax) noexcept {
    const float s_min = std::isfinite(t_min) ? t_min : kDefaultEdtTMin;
    const float s_max = std::isfinite(t_max) ? t_max : kDefaultEdtTMax;
    const float lo = std::min(s_min, s_max);
    const float hi = std::max(s_min, s_max);
    if (!std::isfinite(t0) || !std::isfinite(n_base) || !std::isfinite(theta)) return lo;
    const double h_safe = (std::isfinite(entropy) && entropy > kEdtEntropyFloor) ? entropy : kEdtEntropyFloor;
    const double n_safe = std::clamp(static_cast<double>(n_base), 1e-6, 1.0 - 1e-6);
    const double raw = static_cast<double>(t0) * std::pow(n_safe, static_cast<double>(theta) / h_safe);
    if (!std::isfinite(raw)) return lo;
    return std::clamp(static_cast<float>(raw), lo, hi);
}

inline float apply_edt(float* logits,
                       size_t vocab_size,
                       const FrontierSamplerConfig& cfg,
                       FrontierSamplerScratch& scratch,
                       float* entropy_out = nullptr) {
    if (logits == nullptr || vocab_size == 0) {
        if (entropy_out) *entropy_out = 0.0f;
        return 1.0f;
    }
    const size_t top_m = std::max<size_t>(cfg.ees_top_m, 2);
    const size_t active_m = detail::select_top_m_descending(logits, vocab_size, top_m, scratch.top_m);
    double entropy = 0.0;
    detail::compute_top_m_probs_and_entropy(scratch.top_m.data(), active_m, scratch.probs, entropy);
    if (entropy_out) *entropy_out = static_cast<float>(entropy);

    const float t_eff = compute_edt_temperature(
        entropy, cfg.edt_t0, cfg.edt_n, cfg.edt_theta, cfg.edt_t_min, cfg.edt_t_max);
    const float raw_inv = (t_eff > 0.0f && std::isfinite(t_eff)) ? (1.0f / t_eff) : 1.0f;
    const float inv_t = std::isfinite(raw_inv) ? raw_inv : 1.0f;
    detail::scale_finite_logits(logits, vocab_size, inv_t);
    return t_eff;
}

// -----------------------------------------------------------------------------
// Primitive 3: CCD / EAACD (Confidence-Driven / Expert-Aware Contrastive Decoding)
// -----------------------------------------------------------------------------
inline bool apply_ccd(float* upper_logits,
                      const float* lower_logits,
                      size_t vocab_size,
                      const FrontierSamplerConfig& cfg,
                      FrontierSamplerScratch& scratch,
                      float* top1_prob_out = nullptr,
                      size_t* plausible_count_out = nullptr) {
    if (plausible_count_out) *plausible_count_out = 0;
    if (top1_prob_out) *top1_prob_out = 0.0f;
    if (upper_logits == nullptr || lower_logits == nullptr || vocab_size == 0) return false;

    const size_t top_m = std::max<size_t>(cfg.ees_top_m, 2);
    const size_t active_m = detail::select_top_m_descending(upper_logits, vocab_size, top_m, scratch.top_m);
    if (active_m == 0) return false;

    double entropy = 0.0;
    const double p_top1 = detail::compute_top_m_probs_and_entropy(
        scratch.top_m.data(), active_m, scratch.probs, entropy);
    if (top1_prob_out) *top1_prob_out = static_cast<float>(p_top1);
    if (p_top1 >= static_cast<double>(cfg.ccd_conf_thresh)) return false;

    const size_t plausible_count = detail::apply_ccd_contrastive_pass(
        upper_logits, lower_logits, vocab_size, scratch.top_m[0].logit,
        cfg.ccd_alpha, cfg.ccd_beta, nullptr, 0, nullptr);
    if (plausible_count_out) *plausible_count_out = plausible_count;
    return true;
}

// -----------------------------------------------------------------------------
// Composed Zero-VRAM Frontier Sampler Pipeline: CCD -> EDT -> EES
// -----------------------------------------------------------------------------
// Guarantees:
//   - All default OFF (!cfg.any_enabled()): branchless 0-op bit-exact passthrough (dKLD=0).
//   - Fuses post-CCD top-M heap rebuild and EDT temperature scaling to eliminate redundant
//     full-V passes over 248K logits.
inline FrontierSamplerResult apply_frontier_sampler(float* logits,
                                                    size_t vocab_size,
                                                    const FrontierSamplerConfig& cfg,
                                                    FrontierSamplerScratch& scratch,
                                                    const float* lower_logits = nullptr) {
    FrontierSamplerResult res;
    const bool eff_ccd = cfg.ccd_enabled && (lower_logits != nullptr);
    if (!(eff_ccd || cfg.edt_enabled || cfg.ees_enabled) || logits == nullptr || vocab_size == 0) {
        return res;
    }
    res.passthrough = false;

    const size_t top_m = std::max<size_t>(cfg.ees_top_m, 2);
    bool top_m_valid = false;
    size_t active_m = 0;
    double cached_entropy = 0.0;
    double cached_p_top1 = 0.0;

    auto ensure_top_m_and_stats = [&]() {
        if (!top_m_valid) {
            active_m = detail::select_top_m_descending(logits, vocab_size, top_m, scratch.top_m);
            cached_p_top1 = detail::compute_top_m_probs_and_entropy(
                scratch.top_m.data(), active_m, scratch.probs, cached_entropy);
            top_m_valid = true;
        }
    };

    // Stage 1: CCD / EAACD (optional, confidence-gated, fused top-M rebuild)
    if (cfg.ccd_enabled && lower_logits != nullptr) {
        ensure_top_m_and_stats();
        res.ccd_top1_prob = static_cast<float>(cached_p_top1);
        if (active_m > 0 && cached_p_top1 < static_cast<double>(cfg.ccd_conf_thresh)) {
            const bool need_followup = cfg.edt_enabled || cfg.ees_enabled;
            const float max_logit = scratch.top_m[0].logit;
            res.ccd_plausible_count = detail::apply_ccd_contrastive_pass(
                logits, lower_logits, vocab_size, max_logit, cfg.ccd_alpha, cfg.ccd_beta,
                need_followup ? &scratch.top_m : nullptr, top_m, &active_m,
                /*skip_writeback=*/cfg.ees_enabled);
            res.ccd_applied = true;
            if (need_followup) {
                cached_p_top1 = detail::compute_top_m_probs_and_entropy(
                    scratch.top_m.data(), active_m, scratch.probs, cached_entropy);
                top_m_valid = true;
            } else {
                top_m_valid = false;
            }
        }
    }

    // Stage 2: EDT (optional, entropy-based dynamic temperature)
    if (cfg.edt_enabled) {
        ensure_top_m_and_stats();
        res.edt_entropy = static_cast<float>(cached_entropy);
        const float t_eff = compute_edt_temperature(
            cached_entropy, cfg.edt_t0, cfg.edt_n, cfg.edt_theta, cfg.edt_t_min, cfg.edt_t_max);
        res.edt_t_eff = t_eff;
        res.edt_applied = true;

        const float raw_inv = (t_eff > 0.0f && std::isfinite(t_eff)) ? (1.0f / t_eff) : 1.0f;
        const float inv_t = std::isfinite(raw_inv) ? raw_inv : 1.0f;
        if (cfg.ees_enabled) {
            for (size_t i = 0; i < active_m; ++i) {
                const float scaled = scratch.top_m[i].logit * inv_t;
                scratch.top_m[i].logit = std::isfinite(scaled) ? scaled : -std::numeric_limits<float>::infinity();
            }
            cached_p_top1 = detail::compute_top_m_probs_and_entropy(
                scratch.top_m.data(), active_m, scratch.probs, cached_entropy);
        } else {
            detail::scale_finite_logits(logits, vocab_size, inv_t);
        }
    }

    // Stage 3: EES (optional, parameter-free first-crossing prefix cutoff)
    if (cfg.ees_enabled) {
        ensure_top_m_and_stats();
        res.ees_applied = true;
        res.ees_top_m_used = active_m;
        const size_t k_star = detail::compute_ees_cutoff_from_probs(scratch.probs.data(), active_m);
        res.ees_k_star = k_star;
        if (active_m > 0) {
            detail::mask_outside_top_k(logits, vocab_size, scratch.top_m.data(), k_star);
        } else if (res.ccd_applied) {
            std::fill_n(logits, vocab_size, -std::numeric_limits<float>::infinity());
        }
    }

    return res;
}

}  // namespace strata::core

#endif  // STRATA_CORE_FRONTIER_SAMPLER_HPP

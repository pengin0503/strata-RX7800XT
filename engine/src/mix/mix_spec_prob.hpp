#pragma once

// Wave 18 (Muse #8 SPEC_PROB): Probabilistic speculative rejection sampling adapter
// for strata-mix. Bridges STRATA_SPEC_PROB / STRATA_SPEC_MIN_TEMP / STRATA_SPEC_PROB_DT /
// STRATA_SPEC_PROB_GATE onto LosslessSampler's exact Leviathan/Chen rejection verifier.
// Wave 19: Zero-allocation hot path using pointer-based compute_candidates, sparse-clear
// scratch buffers, and in-place history push/pop rollback.

#include "mix_lossless_sampler.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace strata {
namespace mix {

struct SpecProbConfig {
    bool enabled = false;        // STRATA_SPEC_PROB=1 (default OFF)
    float min_temp = 0.05f;      // STRATA_SPEC_MIN_TEMP (below -> greedy)
    float draft_temp = 0.0f;     // STRATA_SPEC_PROB_DT (<=0 -> match target temperature)
    float accept_gate = 0.0f;    // STRATA_SPEC_PROB_GATE (0 -> off; >0 -> auto-disable below rate)
    int gate_min_rounds = 8;     // minimum rounds before gate can trip

    static SpecProbConfig from_env() {
        SpecProbConfig c;
        if (const char* v = std::getenv("STRATA_SPEC_PROB")) {
            c.enabled = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("STRATA_SPEC_MIN_TEMP")) {
            char* end = nullptr;
            const float f = std::strtof(v, &end);
            if (end != v && std::isfinite(f) && f >= 0.0f) c.min_temp = f;
        }
        if (const char* v = std::getenv("STRATA_SPEC_PROB_DT")) {
            char* end = nullptr;
            const float f = std::strtof(v, &end);
            if (end != v && std::isfinite(f) && f >= 0.0f) c.draft_temp = f;
        }
        if (const char* v = std::getenv("STRATA_SPEC_PROB_GATE")) {
            char* end = nullptr;
            const float f = std::strtof(v, &end);
            if (end != v && std::isfinite(f) && f >= 0.0f && f <= 1.0f) c.accept_gate = f;
        }
        return c;
    }

    bool active_for(const SamplerConfig& sampler) const noexcept {
        return enabled && sampler.temperature >= min_temp && sampler.top_k != 1;
    }

    float effective_draft_temp(const SamplerConfig& sampler) const noexcept {
        return (draft_temp > 0.0f) ? draft_temp : sampler.temperature;
    }
};

struct SpecProbGate {
    long rounds = 0;
    long drafted = 0;
    long accepted = 0;
    bool tripped = false;

    void record(int k_drafted, int k_accepted, const SpecProbConfig& cfg) noexcept {
        ++rounds;
        drafted += std::max(0, k_drafted);
        accepted += std::max(0, k_accepted);
        if (!tripped && cfg.accept_gate > 0.0f && rounds >= cfg.gate_min_rounds && drafted > 0) {
            const float rate = static_cast<float>(accepted) / static_cast<float>(drafted);
            if (rate < cfg.accept_gate) tripped = true;
        }
    }

    float accept_rate() const noexcept {
        return drafted > 0 ? static_cast<float>(accepted) / static_cast<float>(drafted) : 0.0f;
    }
};

// Reusable scratch buffers for zero-allocation SPEC_PROB drafting & verification.
struct SpecProbScratch {
    std::vector<std::vector<float>> draft_q;
    std::vector<std::vector<int32_t>> draft_q_touched;
    std::vector<std::vector<float>> target_p;
    std::vector<std::vector<int32_t>> target_p_touched;
    std::vector<TokenCandidate> cands;
    std::vector<int32_t> sorted_touched;
    std::vector<double> sparse_residual;
    int vocab = 0;

    void init(int full_vocab, int max_k = 4) {
        if (full_vocab <= 0 || max_k <= 0) return;
        vocab = full_vocab;
        draft_q.resize(static_cast<size_t>(max_k));
        draft_q_touched.resize(static_cast<size_t>(max_k));
        for (int i = 0; i < max_k; ++i) {
            draft_q[static_cast<size_t>(i)].assign(static_cast<size_t>(full_vocab), 0.0f);
            draft_q_touched[static_cast<size_t>(i)].clear();
            draft_q_touched[static_cast<size_t>(i)].reserve(256);
        }
        target_p.resize(static_cast<size_t>(max_k + 1));
        target_p_touched.resize(static_cast<size_t>(max_k + 1));
        for (int i = 0; i <= max_k; ++i) {
            target_p[static_cast<size_t>(i)].assign(static_cast<size_t>(full_vocab), 0.0f);
            target_p_touched[static_cast<size_t>(i)].clear();
            target_p_touched[static_cast<size_t>(i)].reserve(256);
        }
        cands.reserve(256);
        sorted_touched.reserve(256);
        sparse_residual.reserve(256);
    }

    void ensure_target_rows(int n_rows, int full_vocab) {
        if (n_rows <= 0 || full_vocab <= 0) return;
        if (static_cast<int>(target_p.size()) < n_rows) {
            const size_t old_sz = target_p.size();
            target_p.resize(static_cast<size_t>(n_rows));
            target_p_touched.resize(static_cast<size_t>(n_rows));
            for (size_t i = old_sz; i < static_cast<size_t>(n_rows); ++i) {
                target_p[i].assign(static_cast<size_t>(full_vocab), 0.0f);
                target_p_touched[i].reserve(256);
            }
        }
        for (int i = 0; i < n_rows; ++i) {
            auto& row = target_p[static_cast<size_t>(i)];
            auto& touched = target_p_touched[static_cast<size_t>(i)];
            if (row.size() != static_cast<size_t>(full_vocab)) {
                row.assign(static_cast<size_t>(full_vocab), 0.0f);
                touched.clear();
            }
        }
        vocab = full_vocab;
    }
};

// Sample a draft token d ~ q_T from MTP logits (full vocab or FR-Spec subset)
// and populate full-vocab dense distribution out_q[full_vocab] for exact rejection sampling.
// Sparse-clears only previously touched indices when out_q is already sized to full_vocab.
template <typename Rng>
inline int32_t sample_spec_prob_draft(
    const float* draft_logits,
    int draft_rows,
    const int32_t* frspec_ids,
    int full_vocab,
    float draft_temp,
    Rng& rng,
    std::vector<float>& out_q,
    std::vector<int32_t>& touched_ids) {
    if (full_vocab <= 0) {
        out_q.clear();
        touched_ids.clear();
        return 0;
    }
    if (out_q.size() != static_cast<size_t>(full_vocab)) {
        out_q.assign(static_cast<size_t>(full_vocab), 0.0f);
        touched_ids.clear();
    } else {
        for (int32_t id : touched_ids) {
            if (id >= 0 && id < full_vocab) {
                out_q[static_cast<size_t>(id)] = 0.0f;
            }
        }
        touched_ids.clear();
    }
    if (!draft_logits || draft_rows <= 0) return 0;

    SamplerConfig dcfg;
    dcfg.temperature = (std::isfinite(draft_temp) && draft_temp > 1e-4f) ? draft_temp : 1e-4f;
    dcfg.top_k = std::min(draft_rows, 256);
    dcfg.top_p = 1.0f;
    dcfg.min_p = 0.0f;
    dcfg.repeat_penalty = 1.0f;
    dcfg.dry_multiplier = 0.0f;

    static const std::vector<int32_t> kEmptyHist{};
    thread_local std::vector<TokenCandidate> cands;
    LosslessSampler::compute_candidates_into(
        draft_logits, static_cast<size_t>(draft_rows), kEmptyHist, dcfg, cands);
    if (cands.empty()) return 0;

    for (const auto& c : cands) {
        if (c.id < 0 || c.id >= draft_rows) continue;
        const int32_t full_id = frspec_ids ? frspec_ids[c.id] : c.id;
        if (full_id >= 0 && full_id < full_vocab) {
            out_q[static_cast<size_t>(full_id)] += c.prob;
            touched_ids.push_back(full_id);
        }
    }
    const int32_t local_tok = LosslessSampler::sample_from_candidates(cands, rng);
    if (frspec_ids && local_tok >= 0 && local_tok < draft_rows) {
        return frspec_ids[local_tok];
    }
    return (local_tok >= 0 && local_tok < full_vocab) ? local_tok : 0;
}

// Backward-compatible overload without explicit touched-index tracking.
template <typename Rng>
inline int32_t sample_spec_prob_draft(
    const float* draft_logits,
    int draft_rows,
    const int32_t* frspec_ids,
    int full_vocab,
    float draft_temp,
    Rng& rng,
    std::vector<float>& out_q) {
    out_q.assign(static_cast<size_t>(std::max(0, full_vocab)), 0.0f);
    if (!draft_logits || draft_rows <= 0 || full_vocab <= 0) return 0;

    SamplerConfig dcfg;
    dcfg.temperature = (std::isfinite(draft_temp) && draft_temp > 1e-4f) ? draft_temp : 1e-4f;
    dcfg.top_k = std::min(draft_rows, 256);
    dcfg.top_p = 1.0f;
    dcfg.min_p = 0.0f;
    dcfg.repeat_penalty = 1.0f;
    dcfg.dry_multiplier = 0.0f;

    static const std::vector<int32_t> kEmptyHist{};
    thread_local std::vector<TokenCandidate> cands;
    LosslessSampler::compute_candidates_into(
        draft_logits, static_cast<size_t>(draft_rows), kEmptyHist, dcfg, cands);
    if (cands.empty()) return 0;

    for (const auto& c : cands) {
        if (c.id < 0 || c.id >= draft_rows) continue;
        const int32_t full_id = frspec_ids ? frspec_ids[c.id] : c.id;
        if (full_id >= 0 && full_id < full_vocab) {
            out_q[static_cast<size_t>(full_id)] += c.prob;
        }
    }
    const int32_t local_tok = LosslessSampler::sample_from_candidates(cands, rng);
    if (frspec_ids && local_tok >= 0 && local_tok < draft_rows) {
        return frspec_ids[local_tok];
    }
    return (local_tok >= 0 && local_tok < full_vocab) ? local_tok : 0;
}

namespace detail {

// Exact Leviathan/Chen rejection loop on pre-sized dense row tables (bit-for-bit identical
// to LosslessSampler::speculative_verify_probs without requiring draft_q.size() == K).
template <typename Rng>
inline SpeculativeResult verify_dense_rows_exact(
    const int32_t* draft_ids,
    int K,
    const std::vector<std::vector<float>>& draft_q_rows,
    const std::vector<std::vector<float>>& target_p_rows,
    Rng& rng) {
    if (K < 0) {
        throw std::invalid_argument("K must be >= 0");
    }
    if (K > 0 && draft_ids == nullptr) {
        throw std::invalid_argument("draft_ids must not be null when K > 0");
    }
    const size_t ku = static_cast<size_t>(K);
    if (draft_q_rows.size() < ku) {
        throw std::invalid_argument("draft_probs.size() must be >= K");
    }
    if (target_p_rows.size() < ku + 1) {
        throw std::invalid_argument("target_probs.size() must be >= K + 1");
    }

    SpeculativeResult result;
    result.tokens.reserve(ku + 1);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    for (size_t i = 0; i < ku; ++i) {
        const int32_t x_i = draft_ids[i];
        const auto& q_i = draft_q_rows[i];
        const auto& p_i = target_p_rows[i];
        if (q_i.size() != p_i.size() || q_i.empty()) {
            throw std::invalid_argument("Mismatched or empty vocab size in speculative verification");
        }
        if (x_i < 0 || static_cast<size_t>(x_i) >= q_i.size()) {
            throw std::out_of_range("Draft token index out of range");
        }

        const float raw_px = p_i[static_cast<size_t>(x_i)];
        const float raw_qx = q_i[static_cast<size_t>(x_i)];
        const double px = (std::isfinite(raw_px) && raw_px > 0.0f) ? static_cast<double>(raw_px) : 0.0;
        const double qx = (std::isfinite(raw_qx) && raw_qx > 0.0f) ? static_cast<double>(raw_qx) : 0.0;

        double accept_prob = 0.0;
        if (qx <= 0.0) {
            accept_prob = (px > 0.0) ? 1.0 : 0.0;
        } else {
            accept_prob = std::min(1.0, px / qx);
        }

        const double u = uni(rng);
        if (u < accept_prob) {
            result.tokens.push_back(x_i);
            ++result.num_accepted;
        } else {
            const int32_t resampled = LosslessSampler::sample_residual(p_i, q_i, rng);
            result.tokens.push_back(resampled);
            result.all_accepted = false;
            result.rejected_index = static_cast<int>(i);
            return result;
        }
    }

    const int32_t bonus = LosslessSampler::sample_categorical(target_p_rows[ku], rng);
    result.tokens.push_back(bonus);
    result.all_accepted = true;
    result.rejected_index = -1;
    return result;
}

// Sparse bit-exact Leviathan/Chen rejection loop using sorted non-zero target_p_touched
// indices (<=256 entries vs 248K vocab scan) with identical ascending-ID IEEE-754 order.
template <typename Rng>
inline int32_t sample_categorical_sparse_exact(
    const std::vector<float>& probs,
    const std::vector<int32_t>& touched,
    std::vector<int32_t>& sorted_ids,
    Rng& rng) {
    if (touched.empty()) {
        return LosslessSampler::sample_categorical(probs, rng);
    }
    sorted_ids.assign(touched.begin(), touched.end());
    std::sort(sorted_ids.begin(), sorted_ids.end());
    sorted_ids.erase(std::unique(sorted_ids.begin(), sorted_ids.end()), sorted_ids.end());
    double total = 0.0;
    for (int32_t id : sorted_ids) {
        if (id < 0 || static_cast<size_t>(id) >= probs.size()) continue;
        const float p = probs[static_cast<size_t>(id)];
        if (std::isfinite(p) && p > 0.0f) {
            total += static_cast<double>(p);
        }
    }
    if (total <= 0.0 || !std::isfinite(total)) {
        return LosslessSampler::sample_categorical(probs, rng);
    }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double target = uni(rng) * total;
    double cumsum = 0.0;
    int32_t last_positive = -1;
    for (int32_t id : sorted_ids) {
        if (id < 0 || static_cast<size_t>(id) >= probs.size()) continue;
        const float p = probs[static_cast<size_t>(id)];
        if (std::isfinite(p) && p > 0.0f) {
            last_positive = id;
            cumsum += static_cast<double>(p);
            if (target < cumsum) {
                return id;
            }
        }
    }
    return last_positive >= 0 ? last_positive : LosslessSampler::sample_categorical(probs, rng);
}

template <typename Rng>
inline int32_t sample_residual_sparse_exact(
    const std::vector<float>& target_p,
    const std::vector<float>& draft_q,
    const std::vector<int32_t>& target_touched,
    std::vector<int32_t>& sorted_ids,
    std::vector<double>& sparse_res,
    Rng& rng) {
    if (target_touched.empty()) {
        return LosslessSampler::sample_residual(target_p, draft_q, rng);
    }
    sorted_ids.assign(target_touched.begin(), target_touched.end());
    std::sort(sorted_ids.begin(), sorted_ids.end());
    sorted_ids.erase(std::unique(sorted_ids.begin(), sorted_ids.end()), sorted_ids.end());
    sparse_res.resize(sorted_ids.size());
    double sum = 0.0;
    for (size_t k = 0; k < sorted_ids.size(); ++k) {
        const int32_t raw_id = sorted_ids[k];
        if (raw_id < 0 || static_cast<size_t>(raw_id) >= target_p.size() ||
            static_cast<size_t>(raw_id) >= draft_q.size()) {
            sparse_res[k] = 0.0;
            continue;
        }
        const size_t idx = static_cast<size_t>(raw_id);
        const double tp = (std::isfinite(target_p[idx]) && target_p[idx] > 0.0f)
                              ? static_cast<double>(target_p[idx])
                              : 0.0;
        const double dq = (std::isfinite(draft_q[idx]) && draft_q[idx] > 0.0f)
                              ? static_cast<double>(draft_q[idx])
                              : 0.0;
        const double diff = tp - dq;
        if (diff > 0.0) {
            sparse_res[k] = diff;
            sum += diff;
        } else {
            sparse_res[k] = 0.0;
        }
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        return sample_categorical_sparse_exact(target_p, target_touched, sorted_ids, rng);
    }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double u = uni(rng) * sum;
    double cumsum = 0.0;
    int32_t last_positive = -1;
    for (size_t k = 0; k < sorted_ids.size(); ++k) {
        if (sparse_res[k] > 0.0) {
            last_positive = sorted_ids[k];
            cumsum += sparse_res[k];
            if (u < cumsum) {
                return sorted_ids[k];
            }
        }
    }
    return last_positive >= 0 ? last_positive
                              : sample_categorical_sparse_exact(target_p, target_touched, sorted_ids, rng);
}

template <typename Rng>
inline SpeculativeResult verify_sparse_rows_exact(
    const int32_t* draft_ids,
    int K,
    const std::vector<std::vector<float>>& draft_q_rows,
    const std::vector<std::vector<float>>& target_p_rows,
    const std::vector<std::vector<int32_t>>& target_p_touched,
    std::vector<int32_t>& sorted_ids,
    std::vector<double>& sparse_res,
    Rng& rng) {
    if (K < 0) {
        throw std::invalid_argument("K must be >= 0");
    }
    if (K > 0 && draft_ids == nullptr) {
        throw std::invalid_argument("draft_ids must not be null when K > 0");
    }
    const size_t ku = static_cast<size_t>(K);
    if (draft_q_rows.size() < ku) {
        throw std::invalid_argument("draft_probs.size() must be >= K");
    }
    if (target_p_rows.size() < ku + 1) {
        throw std::invalid_argument("target_probs.size() must be >= K + 1");
    }
    if (target_p_touched.size() < ku + 1) {
        throw std::invalid_argument("target_p_touched.size() must be >= K + 1");
    }

    SpeculativeResult result;
    result.tokens.reserve(ku + 1);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    for (size_t i = 0; i < ku; ++i) {
        const int32_t x_i = draft_ids[i];
        const auto& q_i = draft_q_rows[i];
        const auto& p_i = target_p_rows[i];
        if (q_i.size() != p_i.size() || q_i.empty()) {
            throw std::invalid_argument("Mismatched or empty vocab size in speculative verification");
        }
        if (x_i < 0 || static_cast<size_t>(x_i) >= q_i.size()) {
            throw std::out_of_range("Draft token index out of range");
        }

        const float raw_px = p_i[static_cast<size_t>(x_i)];
        const float raw_qx = q_i[static_cast<size_t>(x_i)];
        const double px = (std::isfinite(raw_px) && raw_px > 0.0f) ? static_cast<double>(raw_px) : 0.0;
        const double qx = (std::isfinite(raw_qx) && raw_qx > 0.0f) ? static_cast<double>(raw_qx) : 0.0;

        double accept_prob = 0.0;
        if (qx <= 0.0) {
            accept_prob = (px > 0.0) ? 1.0 : 0.0;
        } else {
            accept_prob = std::min(1.0, px / qx);
        }

        const double u = uni(rng);
        if (u < accept_prob) {
            result.tokens.push_back(x_i);
            ++result.num_accepted;
        } else {
            const int32_t resampled = sample_residual_sparse_exact(
                p_i, q_i, target_p_touched[i], sorted_ids, sparse_res, rng);
            result.tokens.push_back(resampled);
            result.all_accepted = false;
            result.rejected_index = static_cast<int>(i);
            return result;
        }
    }

    const int32_t bonus = sample_categorical_sparse_exact(
        target_p_rows[ku], target_p_touched[ku], sorted_ids, rng);
    result.tokens.push_back(bonus);
    result.all_accepted = true;
    result.rejected_index = -1;
    return result;
}

}  // namespace detail

namespace detail {

// Lazily compute target_p[row_idx] on demand inside the Leviathan/Chen rejection loop:
// bit-for-bit identical RNG draws & outputs, while skipping wasted full-vocab scans
// for all positions strictly after the first rejected draft token.
template <typename Rng>
inline SpeculativeResult verify_lazy_exact(
    const int32_t* draft_ids,
    int K,
    const std::vector<std::vector<float>>& draft_q_rows,
    SpecProbScratch& scratch,
    const float* target_logits_flat,
    int full_vocab,
    std::vector<int32_t>& mutable_history,
    const SamplerConfig& target_cfg,
    Rng& rng) {
    if (K < 0 || K > INT_MAX - 1 || full_vocab <= 0 || target_logits_flat == nullptr ||
        (K > 0 && draft_ids == nullptr)) {
        throw std::invalid_argument("invalid arguments to verify_spec_prob_round");
    }
    const size_t ku = static_cast<size_t>(K);
    if (draft_q_rows.size() < ku) {
        throw std::invalid_argument("draft_probs.size() must be >= K");
    }
    for (size_t i = 0; i < ku; ++i) {
        if (draft_q_rows[i].size() != static_cast<size_t>(full_vocab)) {
            throw std::invalid_argument("Mismatched or empty vocab size in speculative verification");
        }
        if (draft_ids[i] < 0 || draft_ids[i] >= full_vocab) {
            throw std::out_of_range("Draft token index out of range");
        }
    }

    const int N = K + 1;
    scratch.ensure_target_rows(N, full_vocab);
    const size_t base_hist_len = mutable_history.size();
    mutable_history.reserve(base_hist_len + ku);
    struct HistoryGuard {
        std::vector<int32_t>& h;
        size_t n;
        ~HistoryGuard() { h.resize(n); }
    } hist_guard{mutable_history, base_hist_len};

    auto populate_target_row = [&](size_t idx) {
        auto& dense = scratch.target_p[idx];
        auto& touched = scratch.target_p_touched[idx];
        for (int32_t id : touched) {
            if (id >= 0 && id < full_vocab) {
                dense[static_cast<size_t>(id)] = 0.0f;
            }
        }
        touched.clear();
        const float* row = target_logits_flat + idx * static_cast<size_t>(full_vocab);
        LosslessSampler::compute_candidates_into(
            row, static_cast<size_t>(full_vocab), mutable_history, target_cfg, scratch.cands);
        for (const auto& c : scratch.cands) {
            if (c.id >= 0 && c.id < full_vocab) {
                dense[static_cast<size_t>(c.id)] = c.prob;
                touched.push_back(c.id);
            }
        }
    };

    SpeculativeResult result;
    result.tokens.reserve(ku + 1);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    for (size_t i = 0; i < ku; ++i) {
        populate_target_row(i);
        const int32_t x_i = draft_ids[i];
        const auto& q_i = draft_q_rows[i];
        const auto& p_i = scratch.target_p[i];

        const float raw_px = p_i[static_cast<size_t>(x_i)];
        const float raw_qx = q_i[static_cast<size_t>(x_i)];
        const double px = (std::isfinite(raw_px) && raw_px > 0.0f) ? static_cast<double>(raw_px) : 0.0;
        const double qx = (std::isfinite(raw_qx) && raw_qx > 0.0f) ? static_cast<double>(raw_qx) : 0.0;

        const double accept_prob = (qx <= 0.0) ? ((px > 0.0) ? 1.0 : 0.0) : std::min(1.0, px / qx);
        const double u = uni(rng);
        if (u < accept_prob) {
            result.tokens.push_back(x_i);
            ++result.num_accepted;
            mutable_history.push_back(x_i);
        } else {
            const int32_t resampled = sample_residual_sparse_exact(
                p_i, q_i, scratch.target_p_touched[i], scratch.sorted_touched, scratch.sparse_residual, rng);
            result.tokens.push_back(resampled);
            result.all_accepted = false;
            result.rejected_index = static_cast<int>(i);
            return result;
        }
    }

    populate_target_row(ku);
    const int32_t bonus = sample_categorical_sparse_exact(
        scratch.target_p[ku], scratch.target_p_touched[ku], scratch.sorted_touched, rng);
    result.tokens.push_back(bonus);
    result.all_accepted = true;
    result.rejected_index = -1;
    return result;
}

}  // namespace detail

// Zero-allocation exact Leviathan/Chen probabilistic verification using reusable SpecProbScratch
// and in-place push/pop rollback on mutable_history (no per-round history or dense-row allocs).
template <typename Rng>
inline SpeculativeResult verify_spec_prob_round(
    const int32_t* draft_ids,
    int K,
    SpecProbScratch& scratch,
    const float* target_logits_flat,
    int full_vocab,
    std::vector<int32_t>& mutable_history,
    const SamplerConfig& target_cfg,
    Rng& rng) {
    return detail::verify_lazy_exact(
        draft_ids, K, scratch.draft_q, scratch, target_logits_flat, full_vocab,
        mutable_history, target_cfg, rng);
}

// Backward-compatible exact Leviathan/Chen probabilistic verification on flat target_logits[N * full_vocab]
// where N = K + 1 (K draft tokens + 1 bonus position). Uses thread_local scratch to avoid per-round allocs.
template <typename Rng>
inline SpeculativeResult verify_spec_prob_round(
    const int32_t* draft_ids,
    int K,
    const std::vector<std::vector<float>>& draft_q_rows,
    const float* target_logits_flat,
    int full_vocab,
    const std::vector<int32_t>& base_history,
    const SamplerConfig& target_cfg,
    Rng& rng) {
    thread_local SpecProbScratch tl_scratch;
    thread_local std::vector<int32_t> tl_history;
    tl_history.assign(base_history.begin(), base_history.end());
    return detail::verify_lazy_exact(
        draft_ids, K, draft_q_rows, tl_scratch, target_logits_flat, full_vocab,
        tl_history, target_cfg, rng);
}

}  // namespace mix
}  // namespace strata

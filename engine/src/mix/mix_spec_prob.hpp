#pragma once

// Probabilistic speculative rejection sampling adapter for strata-mix.
// Bridges STRATA_SPEC_PROB / STRATA_SPEC_MIN_TEMP / STRATA_SPEC_PROB_DT /
// STRATA_SPEC_PROB_GATE onto LosslessSampler's exact Leviathan/Chen verifier
// with zero-allocation scratch buffers and in-place history push/pop rollback.

#include "mix_lossless_sampler.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strata {
namespace mix {

struct SpecProbConfig {
    bool enabled = false;        // STRATA_SPEC_PROB=1 (default OFF)
    float min_temp = 0.05f;      // STRATA_SPEC_MIN_TEMP (below -> greedy)
    float draft_temp = 0.0f;     // STRATA_SPEC_PROB_DT (<=0 -> match target temperature)
    float accept_gate = 0.0f;    // STRATA_SPEC_PROB_GATE (0 -> off; >0 -> auto-disable below rate)
    int gate_min_rounds = 8;     // minimum rounds before gate can trip

    static bool parse_opt_in_bool(const char* v) noexcept {
        if (v == nullptr) return false;
        while (*v != '\0' && std::isspace(static_cast<unsigned char>(*v))) ++v;
        if (*v == '\0') return false;
        std::string_view sv(v);
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
        if (sv.empty()) return false;
        if (sv == "1" || sv == "true" || sv == "TRUE" || sv == "yes" || sv == "YES" || sv == "on" || sv == "ON") {
            return true;
        }
        if (sv == "0" || sv == "false" || sv == "FALSE" || sv == "no" || sv == "NO" || sv == "off" || sv == "OFF") {
            return false;
        }
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || errno == ERANGE) return false;
        while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
        return (*end == '\0') && (parsed != 0);
    }

    static SpecProbConfig from_env() {
        SpecProbConfig c;
        if (const char* v = std::getenv("STRATA_SPEC_PROB")) c.enabled = parse_opt_in_bool(v);
        auto parse_f = [](const char* name, float& dst, float hi) {
            if (const char* v = std::getenv(name)) {
                char* end = nullptr;
                const float f = std::strtof(v, &end);
                if (end != v && std::isfinite(f) && f >= 0.0f && f <= hi) dst = f;
            }
        };
        parse_f("STRATA_SPEC_MIN_TEMP", c.min_temp, 1e30f);
        parse_f("STRATA_SPEC_PROB_DT", c.draft_temp, 1e30f);
        parse_f("STRATA_SPEC_PROB_GATE", c.accept_gate, 1.0f);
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
            if (accept_rate() < cfg.accept_gate) tripped = true;
        }
    }

    float accept_rate() const noexcept {
        return drafted > 0 ? static_cast<float>(accepted) / static_cast<float>(drafted) : 0.0f;
    }
};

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
        auto init_rows = [full_vocab](auto& rows, auto& touched, int count) {
            rows.resize(static_cast<size_t>(count));
            touched.resize(static_cast<size_t>(count));
            for (int i = 0; i < count; ++i) {
                rows[static_cast<size_t>(i)].assign(static_cast<size_t>(full_vocab), 0.0f);
                touched[static_cast<size_t>(i)].clear();
                touched[static_cast<size_t>(i)].reserve(256);
            }
        };
        init_rows(draft_q, draft_q_touched, max_k);
        init_rows(target_p, target_p_touched, max_k + 1);
        cands.reserve(256);
        sorted_touched.reserve(256);
        sparse_residual.reserve(256);
    }

    void ensure_target_rows(int n_rows, int full_vocab) {
        if (n_rows <= 0 || full_vocab <= 0) return;
        const size_t need = static_cast<size_t>(n_rows);
        if (target_p.size() < need) {
            const size_t old_sz = target_p.size();
            target_p.resize(need);
            target_p_touched.resize(need);
            for (size_t i = old_sz; i < need; ++i) {
                target_p[i].assign(static_cast<size_t>(full_vocab), 0.0f);
                target_p_touched[i].reserve(256);
            }
        }
        for (size_t i = 0; i < need; ++i) {
            if (target_p[i].size() != static_cast<size_t>(full_vocab)) {
                target_p[i].assign(static_cast<size_t>(full_vocab), 0.0f);
                target_p_touched[i].clear();
            }
        }
        vocab = full_vocab;
    }
};

namespace detail {

inline double pos_prob(float p) noexcept {
    return (std::isfinite(p) && p > 0.0f) ? static_cast<double>(p) : 0.0;
}

inline void prepare_sorted_ids(const std::vector<int32_t>& touched,
                               std::vector<int32_t>& sorted_ids) {
    sorted_ids.assign(touched.begin(), touched.end());
    std::sort(sorted_ids.begin(), sorted_ids.end());
    sorted_ids.erase(std::unique(sorted_ids.begin(), sorted_ids.end()), sorted_ids.end());
}

template <typename Rng>
inline int32_t sample_spec_prob_draft_impl(
    const float* draft_logits,
    int draft_rows,
    const int32_t* frspec_ids,
    int full_vocab,
    float draft_temp,
    Rng& rng,
    std::vector<float>& out_q,
    std::vector<int32_t>* touched_ids) {
    if (full_vocab <= 0) {
        out_q.clear();
        if (touched_ids) touched_ids->clear();
        return 0;
    }
    if (!touched_ids || out_q.size() != static_cast<size_t>(full_vocab)) {
        out_q.assign(static_cast<size_t>(full_vocab), 0.0f);
        if (touched_ids) touched_ids->clear();
    } else {
        for (int32_t id : *touched_ids) {
            if (id >= 0 && id < full_vocab) out_q[static_cast<size_t>(id)] = 0.0f;
        }
        touched_ids->clear();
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

    if (touched_ids && touched_ids->capacity() < cands.size()) {
        touched_ids->reserve(cands.size());
    }
    for (const auto& c : cands) {
        if (c.id < 0 || c.id >= draft_rows) continue;
        const int32_t full_id = frspec_ids ? frspec_ids[c.id] : c.id;
        if (full_id >= 0 && full_id < full_vocab && c.prob > 0.0f) {
            const size_t fidx = static_cast<size_t>(full_id);
            if (touched_ids && out_q[fidx] == 0.0f) touched_ids->push_back(full_id);
            out_q[fidx] += c.prob;
        }
    }
    const int32_t local_tok = LosslessSampler::sample_from_candidates(cands, rng);
    if (frspec_ids && local_tok >= 0 && local_tok < draft_rows) {
        const int32_t gid = frspec_ids[local_tok];
        return (gid >= 0 && gid < full_vocab) ? gid : 0;
    }
    return (local_tok >= 0 && local_tok < full_vocab) ? local_tok : 0;
}

template <typename Rng>
inline int32_t sample_categorical_from_sorted_ids(
    const std::vector<float>& probs,
    const std::vector<int32_t>& sorted_ids,
    Rng& rng) {
    double total = 0.0;
    for (int32_t id : sorted_ids) {
        if (id >= 0 && static_cast<size_t>(id) < probs.size()) {
            total += pos_prob(probs[static_cast<size_t>(id)]);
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
        const double p = pos_prob(probs[static_cast<size_t>(id)]);
        if (p > 0.0) {
            last_positive = id;
            cumsum += p;
            if (target < cumsum) return id;
        }
    }
    return last_positive >= 0 ? last_positive : LosslessSampler::sample_categorical(probs, rng);
}

template <typename Rng>
inline int32_t sample_categorical_sparse_exact(
    const std::vector<float>& probs,
    const std::vector<int32_t>& touched,
    std::vector<int32_t>& sorted_ids,
    Rng& rng) {
    if (touched.empty()) return LosslessSampler::sample_categorical(probs, rng);
    prepare_sorted_ids(touched, sorted_ids);
    return sample_categorical_from_sorted_ids(probs, sorted_ids, rng);
}

template <typename Rng>
inline int32_t sample_residual_sparse_exact(
    const std::vector<float>& target_p,
    const std::vector<float>& draft_q,
    const std::vector<int32_t>& target_touched,
    std::vector<int32_t>& sorted_ids,
    std::vector<double>& sparse_res,
    Rng& rng) {
    if (target_touched.empty()) return LosslessSampler::sample_residual(target_p, draft_q, rng);
    prepare_sorted_ids(target_touched, sorted_ids);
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
        const double diff = pos_prob(target_p[idx]) - pos_prob(draft_q[idx]);
        if (diff > 0.0) {
            sparse_res[k] = diff;
            sum += diff;
        } else {
            sparse_res[k] = 0.0;
        }
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        return sample_categorical_from_sorted_ids(target_p, sorted_ids, rng);
    }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double u = uni(rng) * sum;
    double cumsum = 0.0;
    int32_t last_positive = -1;
    for (size_t k = 0; k < sorted_ids.size(); ++k) {
        if (sparse_res[k] > 0.0) {
            last_positive = sorted_ids[k];
            cumsum += sparse_res[k];
            if (u < cumsum) return sorted_ids[k];
        }
    }
    return last_positive >= 0 ? last_positive
                              : sample_categorical_from_sorted_ids(target_p, sorted_ids, rng);
}

// Sample directly from L1-resident sparse candidates sorted by ascending token id,
// eliminating dense O(vocab) scatter/clear cache misses while preserving bit-for-bit
// identical RNG draws & outputs.
template <typename Rng>
inline int32_t sample_categorical_candidates_exact(
    std::vector<TokenCandidate>& cands,
    int full_vocab,
    Rng& rng) {
    std::sort(cands.begin(), cands.end(),
              [](const TokenCandidate& a, const TokenCandidate& b) noexcept { return a.id < b.id; });
    double total = 0.0;
    for (const auto& c : cands) {
        if (c.id >= 0 && c.id < full_vocab) total += pos_prob(c.prob);
    }
    if (total <= 0.0 || !std::isfinite(total)) {
        throw std::invalid_argument("probs must have positive finite total mass");
    }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double target = uni(rng) * total;
    double cumsum = 0.0;
    int32_t last_positive = 0;
    for (const auto& c : cands) {
        if (c.id < 0 || c.id >= full_vocab) continue;
        const double p = pos_prob(c.prob);
        if (p > 0.0) {
            last_positive = c.id;
            cumsum += p;
            if (target < cumsum) return c.id;
        }
    }
    return last_positive;
}

template <typename Rng>
inline int32_t sample_residual_candidates_exact(
    std::vector<TokenCandidate>& cands,
    const std::vector<float>& draft_q,
    int full_vocab,
    std::vector<double>& sparse_res,
    Rng& rng) {
    std::sort(cands.begin(), cands.end(),
              [](const TokenCandidate& a, const TokenCandidate& b) noexcept { return a.id < b.id; });
    sparse_res.resize(cands.size());
    double sum = 0.0;
    for (size_t k = 0; k < cands.size(); ++k) {
        const int32_t raw_id = cands[k].id;
        if (raw_id < 0 || raw_id >= full_vocab || static_cast<size_t>(raw_id) >= draft_q.size()) {
            sparse_res[k] = 0.0;
            continue;
        }
        const double diff = pos_prob(cands[k].prob) - pos_prob(draft_q[static_cast<size_t>(raw_id)]);
        if (diff > 0.0) {
            sparse_res[k] = diff;
            sum += diff;
        } else {
            sparse_res[k] = 0.0;
        }
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        return sample_categorical_candidates_exact(cands, full_vocab, rng);
    }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double u = uni(rng) * sum;
    double cumsum = 0.0;
    int32_t last_positive = -1;
    for (size_t k = 0; k < cands.size(); ++k) {
        if (sparse_res[k] > 0.0) {
            last_positive = cands[k].id;
            cumsum += sparse_res[k];
            if (u < cumsum) return cands[k].id;
        }
    }
    return last_positive >= 0 ? last_positive
                              : sample_categorical_candidates_exact(cands, full_vocab, rng);
}

// Lazily compute target candidates on demand inside the Leviathan/Chen rejection loop:
// bit-for-bit identical RNG draws & outputs, zero dense target_p scatter/clear traffic.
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

    const size_t base_hist_len = mutable_history.size();
    if (ku > 0) mutable_history.reserve(base_hist_len + ku);
    struct HistoryGuard {
        std::vector<int32_t>& h;
        size_t n;
        ~HistoryGuard() { h.resize(n); }
    } hist_guard{mutable_history, base_hist_len};

    auto compute_target_cands = [&](size_t idx) {
        const float* row = target_logits_flat + idx * static_cast<size_t>(full_vocab);
        LosslessSampler::compute_candidates_into(
            row, static_cast<size_t>(full_vocab), mutable_history, target_cfg, scratch.cands);
    };

    SpeculativeResult result;
    result.tokens.reserve(ku + 1);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    for (size_t i = 0; i < ku; ++i) {
        compute_target_cands(i);
        const int32_t x_i = draft_ids[i];
        const auto& q_i = draft_q_rows[i];
        double px = 0.0;
        for (const auto& c : scratch.cands) {
            if (c.id == x_i) {
                px = pos_prob(c.prob);
                break;
            }
        }
        const double qx = pos_prob(q_i[static_cast<size_t>(x_i)]);
        const double accept_prob = (qx <= 0.0) ? ((px > 0.0) ? 1.0 : 0.0) : std::min(1.0, px / qx);
        if (uni(rng) < accept_prob) {
            result.tokens.push_back(x_i);
            ++result.num_accepted;
            mutable_history.push_back(x_i);
        } else {
            const int32_t resampled = sample_residual_candidates_exact(
                scratch.cands, q_i, full_vocab, scratch.sparse_residual, rng);
            result.tokens.push_back(resampled);
            result.all_accepted = false;
            result.rejected_index = static_cast<int>(i);
            return result;
        }
    }

    compute_target_cands(ku);
    const int32_t bonus = sample_categorical_candidates_exact(scratch.cands, full_vocab, rng);
    result.tokens.push_back(bonus);
    result.all_accepted = true;
    result.rejected_index = -1;
    return result;
}

}  // namespace detail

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
    return detail::sample_spec_prob_draft_impl(
        draft_logits, draft_rows, frspec_ids, full_vocab, draft_temp, rng, out_q, &touched_ids);
}

template <typename Rng>
inline int32_t sample_spec_prob_draft(
    const float* draft_logits,
    int draft_rows,
    const int32_t* frspec_ids,
    int full_vocab,
    float draft_temp,
    Rng& rng,
    std::vector<float>& out_q) {
    return detail::sample_spec_prob_draft_impl(
        draft_logits, draft_rows, frspec_ids, full_vocab, draft_temp, rng, out_q, nullptr);
}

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

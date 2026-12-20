#pragma once
#ifndef STRATA_CORE_ADVANCED_SAMPLER_PIPELINE_HPP
#define STRATA_CORE_ADVANCED_SAMPLER_PIPELINE_HPP
// llama.cpp / FlashInfer Advanced Sampling Pipeline (DRY + Top-N-sigma + Min-P + XTC).
// Dynamic env toggle: STRATA_ADV_SAMPLER (default OFF; never cached).

#include "sota_common_primitives.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strata::core {

inline bool advanced_sampler_enabled() noexcept {
    return sota_common::env_flag_enabled("STRATA_ADV_SAMPLER");
}

class DeterministicRng {
public:
    explicit DeterministicRng(uint64_t seed = 0x9E3779B97F4A7C15ULL) noexcept { reseed(seed); }

    void reseed(uint64_t seed) noexcept {
        uint64_t z = seed;
        for (size_t i = 0; i < 4; ++i) s_[i] = splitmix64_next(z);
        if ((s_[0] | s_[1] | s_[2] | s_[3]) == 0ULL) s_[0] = 0x9E3779B97F4A7C15ULL;
    }

    uint64_t next_u64() noexcept {
        const uint64_t result = std::rotl(s_[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = std::rotl(s_[3], 45);
        return result;
    }

    double next_uniform_double() noexcept {
        return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
    }

    float next_uniform_float() noexcept {
        return static_cast<float>(next_u64() >> 40) * 0x1.0p-24f;
    }

private:
    static uint64_t splitmix64_next(uint64_t& state) noexcept {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    std::array<uint64_t, 4> s_{};
};

struct AdvancedSamplerConfig {
    float temperature = 1.0f;
    float dry_multiplier = 0.0f;
    float dry_base = 1.75f;
    int32_t dry_allowed_length = 2;
    int32_t dry_penalty_last_n = 256;
    std::vector<int32_t> dry_sequence_breakers{};
    float top_nsigma = -1.0f;
    float min_p = 0.0f;
    size_t min_keep = 1;
    float xtc_probability = 0.0f;
    float xtc_threshold = 0.1f;
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    bool gate_by_env = false;
};

struct SamplingStats {
    size_t vocab_size = 0;
    size_t sanitized_nonfinite = 0;
    size_t dry_penalized_tokens = 0;
    size_t top_nsigma_removed = 0;
    size_t min_p_kept = 0;
    size_t xtc_removed = 0;
    bool xtc_triggered = false;
    bool greedy_fast_path = false;
    bool env_bypassed = false;
    float top_nsigma_mean = 0.0f;
    float top_nsigma_stddev = 0.0f;
    float top_nsigma_cutoff = -std::numeric_limits<float>::infinity();
};

struct AdvancedSamplerScratch {
    struct Candidate {
        int32_t token_id = 0;
        float prob = 0.0f;
    };

    std::vector<float> logits;
    std::vector<Candidate> candidates;
    std::vector<int32_t> dry_max_match;
    std::vector<int32_t> dry_touched;
    std::vector<int32_t> sorted_breakers;

    void reserve(size_t vocab_size, size_t max_breakers = 64) {
        logits.reserve(vocab_size);
        candidates.reserve(vocab_size);
        dry_max_match.reserve(vocab_size);
        if (dry_max_match.size() < vocab_size) dry_max_match.resize(vocab_size, 0);
        dry_touched.reserve(std::min<size_t>(vocab_size, 1024));
        sorted_breakers.reserve(max_breakers);
    }
};

class AdvancedSamplerPipeline {
public:
    explicit AdvancedSamplerPipeline(AdvancedSamplerConfig config = {},
                                     size_t reserve_vocab = 0)
        : config_(std::move(config)), rng_(config_.seed) {
        sync_breakers();
        if (reserve_vocab > 0) reserve(reserve_vocab);
    }

    void reserve(size_t vocab_size) {
        scratch_.reserve(vocab_size, std::max<size_t>(config_.dry_sequence_breakers.size(), 64));
    }

    void set_config(AdvancedSamplerConfig config) {
        const uint64_t new_seed = config.seed;
        config_ = std::move(config);
        rng_.reseed(new_seed);
        sync_breakers();
    }

    const AdvancedSamplerConfig& config() const noexcept { return config_; }

    void reseed(uint64_t seed) noexcept {
        config_.seed = seed;
        rng_.reseed(seed);
    }

    const AdvancedSamplerScratch& scratch() const noexcept { return scratch_; }

    int32_t apply_and_sample(std::span<const float> raw_logits,
                             std::span<const int32_t> history = {},
                             SamplingStats* stats = nullptr) {
        return apply_and_sample_impl(raw_logits, history, stats, config_.gate_by_env);
    }

    int32_t apply_and_sample_env_gated(std::span<const float> raw_logits,
                                       std::span<const int32_t> history = {},
                                       SamplingStats* stats = nullptr) {
        return apply_and_sample_impl(raw_logits, history, stats, true);
    }

private:
    int32_t apply_and_sample_impl(std::span<const float> raw_logits,
                                  std::span<const int32_t> history,
                                  SamplingStats* stats,
                                  bool gate_by_env) {
        SamplingStats local_stats{};
        const size_t vocab_size = raw_logits.size();
        local_stats.vocab_size = vocab_size;
        if (vocab_size == 0) {
            if (stats != nullptr) *stats = local_stats;
            return -1;
        }

        ensure_scratch_size(vocab_size);

        size_t finite_count = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = raw_logits[i];
            if (std::isfinite(v)) {
                scratch_.logits[i] = v;
                ++finite_count;
            } else {
                scratch_.logits[i] = -std::numeric_limits<float>::infinity();
                ++local_stats.sanitized_nonfinite;
            }
        }

        const bool is_greedy = std::isnan(config_.temperature) || (config_.temperature <= 0.0f);
        if (finite_count == 0) {
            local_stats.greedy_fast_path = is_greedy;
            if (stats != nullptr) *stats = local_stats;
            return 0;
        }

        const bool adv_active = !gate_by_env || advanced_sampler_enabled();
        local_stats.env_bypassed = !adv_active;

        if (adv_active && std::isfinite(config_.dry_multiplier) && config_.dry_multiplier > 0.0f &&
            config_.dry_penalty_last_n != 0 && !history.empty()) {
            local_stats.dry_penalized_tokens = apply_dry(vocab_size, history);
        }

        if (is_greedy) {
            local_stats.greedy_fast_path = true;
            const int32_t best = select_argmax(vocab_size);
            if (stats != nullptr) *stats = local_stats;
            return best;
        }

        if (adv_active && std::isfinite(config_.top_nsigma) && config_.top_nsigma >= 0.0f) {
            apply_top_nsigma(vocab_size, local_stats);
        }

        build_sorted_softmax(vocab_size, config_.temperature);
        if (scratch_.candidates.empty()) {
            if (stats != nullptr) *stats = local_stats;
            return select_argmax(vocab_size);
        }

        if (adv_active && config_.min_p > 0.0f) apply_min_p();
        local_stats.min_p_kept = scratch_.candidates.size();

        if (adv_active && config_.xtc_probability > 0.0f) apply_xtc(local_stats);

        const int32_t sampled = sample_categorical();
        if (stats != nullptr) *stats = local_stats;
        return sampled;
    }

    void ensure_scratch_size(size_t vocab_size) {
        scratch_.logits.resize(vocab_size);
        if (scratch_.dry_max_match.size() < vocab_size) scratch_.dry_max_match.resize(vocab_size, 0);
        if (scratch_.candidates.capacity() < vocab_size) scratch_.candidates.reserve(vocab_size);
    }

    void sync_breakers() {
        scratch_.sorted_breakers.assign(config_.dry_sequence_breakers.begin(),
                                        config_.dry_sequence_breakers.end());
        std::sort(scratch_.sorted_breakers.begin(), scratch_.sorted_breakers.end());
        scratch_.sorted_breakers.erase(
            std::unique(scratch_.sorted_breakers.begin(), scratch_.sorted_breakers.end()),
            scratch_.sorted_breakers.end());
    }

    bool is_sequence_breaker(int32_t token_id) const noexcept {
        const auto& b = scratch_.sorted_breakers;
        return !b.empty() && std::binary_search(b.begin(), b.end(), token_id);
    }

    size_t apply_dry(size_t vocab_size, std::span<const int32_t> history) noexcept {
        const int32_t allowed_len = std::max<int32_t>(1, config_.dry_allowed_length);
        const size_t hist_len = history.size();
        const size_t win_start =
            (config_.dry_penalty_last_n < 0 ||
             static_cast<size_t>(config_.dry_penalty_last_n) >= hist_len)
                ? 0
                : (hist_len - static_cast<size_t>(config_.dry_penalty_last_n));

        const size_t last_idx = hist_len - 1;
        const int32_t last_token = history[last_idx];
        if (is_sequence_breaker(last_token)) return 0;

        scratch_.dry_touched.clear();
        for (size_t i = win_start; i < last_idx; ++i) {
            if (history[i] != last_token) continue;
            const int32_t next_tok = history[i + 1];
            if (next_tok < 0 || static_cast<size_t>(next_tok) >= vocab_size ||
                is_sequence_breaker(next_tok)) {
                continue;
            }
            int32_t match_len = 1;
            while (i >= win_start + static_cast<size_t>(match_len) &&
                   last_idx >= win_start + static_cast<size_t>(match_len)) {
                const int32_t cur_tok = history[last_idx - static_cast<size_t>(match_len)];
                const int32_t prev_tok = history[i - static_cast<size_t>(match_len)];
                if (is_sequence_breaker(cur_tok) || prev_tok != cur_tok) break;
                ++match_len;
            }
            if (match_len >= allowed_len) {
                const size_t tok_idx = static_cast<size_t>(next_tok);
                if (scratch_.dry_max_match[tok_idx] == 0) scratch_.dry_touched.push_back(next_tok);
                if (match_len > scratch_.dry_max_match[tok_idx]) scratch_.dry_max_match[tok_idx] = match_len;
            }
        }

        size_t penalized = 0;
        const double base = (config_.dry_base > 0.0f && std::isfinite(config_.dry_base))
                                ? static_cast<double>(config_.dry_base)
                                : 1.0;
        const double mult = static_cast<double>(config_.dry_multiplier);

        for (const int32_t tok : scratch_.dry_touched) {
            const size_t idx = static_cast<size_t>(tok);
            const int32_t max_len = scratch_.dry_max_match[idx];
            scratch_.dry_max_match[idx] = 0;
            if (std::isfinite(scratch_.logits[idx]) && max_len >= allowed_len) {
                const double penalty = mult * std::pow(base, static_cast<double>(max_len - allowed_len));
                scratch_.logits[idx] = std::isfinite(penalty)
                                           ? (scratch_.logits[idx] - static_cast<float>(penalty))
                                           : -std::numeric_limits<float>::infinity();
                ++penalized;
            }
        }
        scratch_.dry_touched.clear();
        return penalized;
    }

    int32_t select_argmax(size_t vocab_size) const noexcept {
        int32_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < vocab_size; ++i) {
            if (scratch_.logits[i] > best_val) {
                best_val = scratch_.logits[i];
                best_id = static_cast<int32_t>(i);
            }
        }
        return best_id;
    }

    void apply_top_nsigma(size_t vocab_size, SamplingStats& stats) noexcept {
        double sum = 0.0;
        double max_logit = -std::numeric_limits<double>::infinity();
        size_t n = 0;
        int32_t max_id = -1;

        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = scratch_.logits[i];
            if (std::isfinite(v)) {
                const double dv = static_cast<double>(v);
                sum += dv;
                if (dv > max_logit) {
                    max_logit = dv;
                    max_id = static_cast<int32_t>(i);
                }
                ++n;
            }
        }
        if (n == 0 || max_id < 0) return;

        const double mean = sum / static_cast<double>(n);
        double sq_dev_sum = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = scratch_.logits[i];
            if (std::isfinite(v)) {
                const double d = static_cast<double>(v) - mean;
                sq_dev_sum += d * d;
            }
        }

        const double stddev = std::sqrt(sq_dev_sum / static_cast<double>(n));
        const double cutoff = max_logit - static_cast<double>(config_.top_nsigma) * stddev;
        stats.top_nsigma_mean = static_cast<float>(mean);
        stats.top_nsigma_stddev = static_cast<float>(stddev);
        stats.top_nsigma_cutoff = static_cast<float>(cutoff);

        size_t removed = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = scratch_.logits[i];
            if (std::isfinite(v) && static_cast<int32_t>(i) != max_id && static_cast<double>(v) < cutoff) {
                scratch_.logits[i] = -std::numeric_limits<float>::infinity();
                ++removed;
            }
        }
        stats.top_nsigma_removed = removed;
    }

    void build_sorted_softmax(size_t vocab_size, float temperature) noexcept {
        scratch_.candidates.clear();
        const double inv_temp = 1.0 / static_cast<double>(temperature);
        double max_scaled = -std::numeric_limits<double>::infinity();

        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = scratch_.logits[i];
            if (std::isfinite(v)) {
                const double s = static_cast<double>(v) * inv_temp;
                if (s > max_scaled) max_scaled = s;
            }
        }
        if (!std::isfinite(max_scaled)) return;

        double sum_exp = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = scratch_.logits[i];
            if (std::isfinite(v)) {
                const double w = std::exp(static_cast<double>(v) * inv_temp - max_scaled);
                const float wf = static_cast<float>(w);
                if (wf > 0.0f && std::isfinite(wf)) {
                    scratch_.candidates.push_back({static_cast<int32_t>(i), wf});
                    sum_exp += static_cast<double>(wf);
                }
            }
        }
        if (scratch_.candidates.empty()) return;

        if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
            const double inv_sum = 1.0 / sum_exp;
            for (auto& c : scratch_.candidates) c.prob = static_cast<float>(static_cast<double>(c.prob) * inv_sum);
        } else {
            const float uniform = 1.0f / static_cast<float>(scratch_.candidates.size());
            for (auto& c : scratch_.candidates) c.prob = uniform;
        }

        std::sort(scratch_.candidates.begin(), scratch_.candidates.end(),
                  [](const AdvancedSamplerScratch::Candidate& a,
                     const AdvancedSamplerScratch::Candidate& b) noexcept {
                      return (a.prob != b.prob) ? (a.prob > b.prob) : (a.token_id < b.token_id);
                  });
    }

    void renormalize_candidates() noexcept {
        double sum = 0.0;
        for (const auto& c : scratch_.candidates) sum += static_cast<double>(c.prob);
        if (sum > 0.0 && std::isfinite(sum)) {
            const double inv = 1.0 / sum;
            for (auto& c : scratch_.candidates) c.prob = static_cast<float>(static_cast<double>(c.prob) * inv);
        } else if (!scratch_.candidates.empty()) {
            const float uniform = 1.0f / static_cast<float>(scratch_.candidates.size());
            for (auto& c : scratch_.candidates) c.prob = uniform;
        }
    }

    void apply_min_p() noexcept {
        const size_t n = scratch_.candidates.size();
        if (n <= 1) return;
        const size_t min_keep = std::max<size_t>(1, std::min<size_t>(config_.min_keep, n));
        const float floor_prob = config_.min_p * scratch_.candidates[0].prob;
        size_t keep = min_keep;
        while (keep < n && scratch_.candidates[keep].prob >= floor_prob) ++keep;
        if (keep < n) {
            scratch_.candidates.resize(keep);
            renormalize_candidates();
        }
    }

    void apply_xtc(SamplingStats& stats) noexcept {
        const size_t n = scratch_.candidates.size();
        if (n <= 1 || !std::isfinite(config_.xtc_threshold) || config_.xtc_threshold < 0.0f ||
            rng_.next_uniform_float() >= config_.xtc_probability) return;

        size_t drop_count = 0;
        while (drop_count + 1 < n && scratch_.candidates[drop_count].prob > config_.xtc_threshold) {
            ++drop_count;
        }
        if (drop_count > 0) {
            stats.xtc_triggered = true;
            scratch_.candidates.erase(scratch_.candidates.begin(),
                                      scratch_.candidates.begin() + static_cast<std::ptrdiff_t>(drop_count));
            stats.xtc_removed = drop_count;
            renormalize_candidates();
        }
    }

    int32_t sample_categorical() noexcept {
        const size_t n = scratch_.candidates.size();
        if (n == 1) return scratch_.candidates[0].token_id;
        const double u = rng_.next_uniform_double();
        double cdf = 0.0;
        for (size_t i = 0; i < n; ++i) {
            cdf += static_cast<double>(scratch_.candidates[i].prob);
            if (u < cdf) return scratch_.candidates[i].token_id;
        }
        return scratch_.candidates.back().token_id;
    }

    AdvancedSamplerConfig config_{};
    DeterministicRng rng_;
    AdvancedSamplerScratch scratch_{};
};

}  // namespace strata::core

#endif  // STRATA_CORE_ADVANCED_SAMPLER_PIPELINE_HPP

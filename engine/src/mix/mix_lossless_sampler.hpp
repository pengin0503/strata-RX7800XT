#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata {
namespace mix {

struct TokenCandidate {
    int32_t id = -1;
    float logit = 0.0f;
    float prob = 0.0f;
};

struct SamplerConfig {
    float temperature = 0.6f;
    int top_k = 256;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;
    float dry_multiplier = 0.0f;
    float dry_base = 1.75f;
    int dry_allowed_length = 2;
    int dry_penalty_last_n = 256;
    std::vector<int32_t> dry_sequence_breakers{};

    static SamplerConfig make_preset(float temp, int k, float tp, float mp, float rep) {
        SamplerConfig cfg;
        cfg.temperature = temp;
        cfg.top_k = k;
        cfg.top_p = tp;
        cfg.min_p = mp;
        cfg.repeat_penalty = rep;
        cfg.dry_multiplier = 0.0f;
        return cfg;
    }

    static SamplerConfig exact_greedy()    { return make_preset(0.0f, 1,   1.0f,  0.0f,  1.0f);  }
    static SamplerConfig code_json()       { return make_preset(0.2f, 256, 1.0f,  0.05f, 1.0f);  }
    static SamplerConfig ja_chat()         { return make_preset(0.6f, 256, 1.0f,  0.05f, 1.05f); }
    static SamplerConfig think_reasoning() { return make_preset(0.6f, 256, 0.95f, 0.03f, 1.0f);  }
};

namespace presets {
inline SamplerConfig exact_greedy()    { return SamplerConfig::exact_greedy(); }
inline SamplerConfig code_json()       { return SamplerConfig::code_json(); }
inline SamplerConfig ja_chat()         { return SamplerConfig::ja_chat(); }
inline SamplerConfig think_reasoning() { return SamplerConfig::think_reasoning(); }
}  // namespace presets

struct SpeculativeResult {
    std::vector<int32_t> tokens{};
    int num_accepted = 0;
    bool all_accepted = false;
    int rejected_index = -1;
};

namespace detail {

inline unsigned ctz32(unsigned mask) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, mask);
    return static_cast<unsigned>(idx);
#else
    return static_cast<unsigned>(__builtin_ctz(mask));
#endif
}

inline double pow_int_clamped(double base, int exp, double max_val) noexcept {
    if (exp <= 0) return 1.0;
    double result = 1.0;
    double cur = base;
    unsigned e = static_cast<unsigned>(exp);
    while (e > 0u) {
        if (e & 1u) {
            result *= cur;
            if (!std::isfinite(result) || result > max_val) return max_val;
        }
        e >>= 1u;
        if (e > 0u) {
            cur *= cur;
            if (!std::isfinite(cur) || cur > max_val) cur = max_val;
        }
    }
    return result;
}

}  // namespace detail

class LosslessSampler {
    static inline double pos_prob(float p) noexcept {
        return (std::isfinite(p) && p > 0.0f) ? static_cast<double>(p) : 0.0;
    }

public:
    static void apply_repeat_penalty(
        std::vector<float>& logits,
        const std::vector<int32_t>& history,
        float repeat_penalty,
        int repeat_last_n = 64) {
        if (logits.empty() || history.empty() || !std::isfinite(repeat_penalty) ||
            repeat_penalty <= 0.0f || repeat_penalty == 1.0f) {
            return;
        }
        const size_t vocab_size = logits.size();
        const size_t start = (repeat_last_n > 0 && history.size() > static_cast<size_t>(repeat_last_n))
                                 ? (history.size() - static_cast<size_t>(repeat_last_n))
                                 : 0;
        // One bit per token keeps scratch independent of the history length.
        // A dense reset costs only 19 KiB for a 152K vocabulary.
        thread_local std::vector<uint64_t> seen;
        seen.assign(1 + (vocab_size - 1) / 64, 0);
        for (size_t i = start; i < history.size(); ++i) {
            const size_t id = static_cast<size_t>(history[i]);
            if (id >= vocab_size) continue;
            auto& word = seen[id / 64];
            const uint64_t bit = uint64_t{1} << (id % 64);
            if (word & bit) continue;
            word |= bit;
            float& score = logits[id];
            if (!std::isfinite(score)) continue;
            score = (score > 0.0f) ? (score / repeat_penalty) : (score * repeat_penalty);
        }
    }

    static void apply_dry_penalty(
        std::vector<float>& logits,
        const std::vector<int32_t>& history,
        float dry_multiplier,
        float dry_base = 1.75f,
        int dry_allowed_length = 2,
        int dry_penalty_last_n = 256,
        const std::vector<int32_t>& sequence_breakers = {}) {
        if (logits.empty() || !std::isfinite(dry_multiplier) || dry_multiplier <= 0.0f ||
            !std::isfinite(dry_base) || dry_base <= 0.0f || history.size() < 2) {
            return;
        }
        const int eff_allowed = std::max(1, dry_allowed_length);
        static constexpr size_t kMaxDryWindow = 4096;
        const size_t eff_window = (dry_penalty_last_n > 0)
                                      ? std::min(static_cast<size_t>(dry_penalty_last_n), kMaxDryWindow)
                                      : kMaxDryWindow;
        const size_t vocab_size = logits.size();
        const size_t window_start = (history.size() > eff_window) ? (history.size() - eff_window) : 0;
        const size_t end_idx = history.size() - 1;
        const int32_t last_token = history[end_idx];

        static constexpr size_t kSmallBreakerLimit = 32;
        const size_t n_breakers = sequence_breakers.size();
        const int32_t* breaker_ptr = sequence_breakers.data();
        thread_local std::vector<int32_t> tl_sorted_breakers;
        bool use_sorted_breakers = false;
        if (n_breakers > kSmallBreakerLimit) {
            tl_sorted_breakers.assign(sequence_breakers.begin(), sequence_breakers.end());
            std::sort(tl_sorted_breakers.begin(), tl_sorted_breakers.end());
            tl_sorted_breakers.erase(std::unique(tl_sorted_breakers.begin(), tl_sorted_breakers.end()),
                                     tl_sorted_breakers.end());
            use_sorted_breakers = true;
        }
        auto is_breaker = [&](int32_t tok) -> bool {
            if (n_breakers == 0) return false;
            if (!use_sorted_breakers) {
                for (size_t i = 0; i < n_breakers; ++i) {
                    if (breaker_ptr[i] == tok) return true;
                }
                return false;
            }
            return std::binary_search(tl_sorted_breakers.begin(), tl_sorted_breakers.end(), tok);
        };
        if (is_breaker(last_token)) return;

        static constexpr size_t kSmallMatchCap = 32;
        std::pair<int32_t, int> small_matches[kSmallMatchCap];
        size_t small_count = 0;
        thread_local std::vector<std::pair<int32_t, int>> tl_overflow_matches;
        bool use_overflow = false;
        auto record_match = [&](int32_t tok, int mlen) {
            if (!use_overflow) {
                for (size_t i = 0; i < small_count; ++i) {
                    if (small_matches[i].first == tok) {
                        if (mlen > small_matches[i].second) small_matches[i].second = mlen;
                        return;
                    }
                }
                if (small_count < kSmallMatchCap) {
                    small_matches[small_count++] = {tok, mlen};
                    return;
                }
                tl_overflow_matches.assign(small_matches, small_matches + small_count);
                use_overflow = true;
            }
            for (auto& kv : tl_overflow_matches) {
                if (kv.first == tok) {
                    if (mlen > kv.second) kv.second = mlen;
                    return;
                }
            }
            tl_overflow_matches.emplace_back(tok, mlen);
        };

        for (size_t idx = window_start; idx < end_idx; ++idx) {
            if (history[idx] != last_token) continue;
            const int32_t next_tok = history[idx + 1];
            if (next_tok < 0 || static_cast<size_t>(next_tok) >= vocab_size || is_breaker(next_tok)) {
                continue;
            }
            int match_len = 1;
            size_t back_a = idx, back_b = end_idx;
            while (back_a > window_start && back_b > window_start) {
                --back_a;
                --back_b;
                if (history[back_a] != history[back_b] || is_breaker(history[back_a])) break;
                ++match_len;
            }
            if (match_len >= eff_allowed) record_match(next_tok, match_len);
        }

        constexpr double kMaxPenalty = 1e30;
        const auto* match_ptr = use_overflow ? tl_overflow_matches.data() : small_matches;
        const size_t match_count = use_overflow ? tl_overflow_matches.size() : small_count;
        const double mult = static_cast<double>(dry_multiplier);
        const double base_d = static_cast<double>(dry_base);
        for (size_t i = 0; i < match_count; ++i) {
            const int32_t tid = match_ptr[i].first;
            const int exponent = match_ptr[i].second - eff_allowed;
            const double raw_penalty = mult * detail::pow_int_clamped(base_d, exponent, kMaxPenalty);
            const float penalty = (!std::isfinite(raw_penalty) || raw_penalty > kMaxPenalty)
                                      ? static_cast<float>(kMaxPenalty)
                                      : static_cast<float>(raw_penalty);
            float& score = logits[static_cast<size_t>(tid)];
            if (std::isfinite(score)) score -= penalty;
        }
    }

    static void compute_candidates_into(
        const float* raw_logits_data,
        size_t vocab_size,
        const std::vector<int32_t>& history,
        const SamplerConfig& config,
        std::vector<TokenCandidate>& candidates) {
        candidates.clear();
        if (!raw_logits_data || vocab_size == 0) {
            throw std::invalid_argument("raw_logits must not be empty");
        }

        const bool need_repeat =
            !history.empty() && std::isfinite(config.repeat_penalty) &&
            config.repeat_penalty > 0.0f && config.repeat_penalty != 1.0f;
        const bool need_dry =
            history.size() >= 2 && std::isfinite(config.dry_multiplier) &&
            config.dry_multiplier > 0.0f && std::isfinite(config.dry_base) &&
            config.dry_base > 0.0f;

        thread_local std::vector<float> logits_copy;
        const float* logits_ptr = raw_logits_data;
        if (need_repeat || need_dry) {
            logits_copy.assign(raw_logits_data, raw_logits_data + vocab_size);
            if (need_repeat) {
                apply_repeat_penalty(logits_copy, history, config.repeat_penalty, config.repeat_last_n);
            }
            if (need_dry) {
                apply_dry_penalty(logits_copy, history, config.dry_multiplier, config.dry_base,
                                  config.dry_allowed_length, config.dry_penalty_last_n,
                                  config.dry_sequence_breakers);
            }
            logits_ptr = logits_copy.data();
        }

        const float kNegInf = -std::numeric_limits<float>::infinity();
        auto clean_logit = [kNegInf](float v) noexcept -> float {
            return std::isnan(v) ? kNegInf : v;
        };

        if (std::isnan(config.temperature) || config.temperature <= 0.0f) {
            int32_t best_id = 0;
            float best_logit = clean_logit(logits_ptr[0]);
            size_t i = 1;
#if defined(__AVX512F__)
            __m512 vbest = _mm512_set1_ps(best_logit);
            for (; i + 16 <= vocab_size; i += 16) {
                const __m512 v = _mm512_loadu_ps(logits_ptr + i);
                unsigned m = static_cast<unsigned>(_mm512_cmp_ps_mask(v, vbest, _CMP_GT_OQ));
                if (m != 0u) {
                    do {
                        const unsigned bit = detail::ctz32(m);
                        m &= m - 1u;
                        const float val = logits_ptr[i + bit];
                        if (val > best_logit) { best_logit = val; best_id = static_cast<int32_t>(i + bit); }
                    } while (m != 0u);
                    vbest = _mm512_set1_ps(best_logit);
                }
            }
#elif defined(__AVX2__)
            __m256 vbest = _mm256_set1_ps(best_logit);
            for (; i + 8 <= vocab_size; i += 8) {
                const __m256 v = _mm256_loadu_ps(logits_ptr + i);
                unsigned m = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, vbest, _CMP_GT_OQ)));
                if (m != 0u) {
                    do {
                        const unsigned bit = detail::ctz32(m);
                        m &= m - 1u;
                        const float val = logits_ptr[i + bit];
                        if (val > best_logit) { best_logit = val; best_id = static_cast<int32_t>(i + bit); }
                    } while (m != 0u);
                    vbest = _mm256_set1_ps(best_logit);
                }
            }
#endif
            for (; i < vocab_size; ++i) {
                const float v = logits_ptr[i];
                if (v > best_logit) { best_logit = v; best_id = static_cast<int32_t>(i); }
            }
            candidates.push_back(TokenCandidate{best_id, best_logit, 1.0f});
            return;
        }

        auto cmp_desc = [](const TokenCandidate& a, const TokenCandidate& b) noexcept {
            return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
        };

        if (config.top_k > 0 && static_cast<size_t>(config.top_k) < vocab_size &&
            static_cast<size_t>(config.top_k) <= 512u && vocab_size > static_cast<size_t>(config.top_k) * 2u) {
            const size_t k = static_cast<size_t>(config.top_k);
            candidates.reserve(k);
            for (size_t i = 0; i < k; ++i) {
                candidates.push_back(TokenCandidate{static_cast<int32_t>(i), clean_logit(logits_ptr[i]), 0.0f});
            }
            std::make_heap(candidates.begin(), candidates.end(), cmp_desc);
            auto push_candidate = [&](size_t idx, float val) {
                if (val > candidates.front().logit) {
                    std::pop_heap(candidates.begin(), candidates.end(), cmp_desc);
                    candidates.back() = TokenCandidate{static_cast<int32_t>(idx), val, 0.0f};
                    std::push_heap(candidates.begin(), candidates.end(), cmp_desc);
                }
            };
            size_t i = k;
#if defined(__AVX512F__)
            __m512 vthresh = _mm512_set1_ps(candidates.front().logit);
            for (; i + 16 <= vocab_size; i += 16) {
                const __m512 v = _mm512_loadu_ps(logits_ptr + i);
                unsigned m = static_cast<unsigned>(_mm512_cmp_ps_mask(v, vthresh, _CMP_GT_OQ));
                if (m != 0u) {
                    do {
                        const unsigned bit = detail::ctz32(m);
                        m &= m - 1u;
                        push_candidate(i + bit, logits_ptr[i + bit]);
                    } while (m != 0u);
                    vthresh = _mm512_set1_ps(candidates.front().logit);
                }
            }
#elif defined(__AVX2__)
            __m256 vthresh = _mm256_set1_ps(candidates.front().logit);
            for (; i + 8 <= vocab_size; i += 8) {
                const __m256 v = _mm256_loadu_ps(logits_ptr + i);
                unsigned m = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, vthresh, _CMP_GT_OQ)));
                if (m != 0u) {
                    do {
                        const unsigned bit = detail::ctz32(m);
                        m &= m - 1u;
                        push_candidate(i + bit, logits_ptr[i + bit]);
                    } while (m != 0u);
                    vthresh = _mm256_set1_ps(candidates.front().logit);
                }
            }
#endif
            for (; i < vocab_size; ++i) push_candidate(i, logits_ptr[i]);
            std::sort_heap(candidates.begin(), candidates.end(), cmp_desc);
        } else {
            candidates.reserve(vocab_size);
            for (size_t i = 0; i < vocab_size; ++i) {
                candidates.push_back(TokenCandidate{static_cast<int32_t>(i), clean_logit(logits_ptr[i]), 0.0f});
            }
            if (config.top_k > 0 && static_cast<size_t>(config.top_k) < candidates.size()) {
                const size_t k = static_cast<size_t>(config.top_k);
                std::nth_element(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(k),
                                 candidates.end(), cmp_desc);
                candidates.resize(k);
            }
            std::sort(candidates.begin(), candidates.end(), cmp_desc);
        }

        const double max_logit = static_cast<double>(candidates[0].logit);
        thread_local std::vector<double> probs_d;
        probs_d.assign(candidates.size(), 0.0);

        auto assign_uniform_prefix = [&](size_t count) {
            const double inv = 1.0 / static_cast<double>(count);
            for (size_t i = 0; i < count; ++i) probs_d[i] = inv;
        };

        if (std::isinf(max_logit) && max_logit > 0.0) {
            size_t cnt = 0;
            while (cnt < candidates.size() && std::isinf(candidates[cnt].logit) && candidates[cnt].logit > 0.0f) {
                ++cnt;
            }
            assign_uniform_prefix(cnt);
        } else if (!std::isfinite(max_logit)) {
            assign_uniform_prefix(candidates.size());
        } else {
            const double inv_temp = 1.0 / static_cast<double>(config.temperature);
            if (!std::isfinite(inv_temp)) {
                size_t cnt = 0;
                while (cnt < candidates.size() && static_cast<double>(candidates[cnt].logit) == max_logit) {
                    ++cnt;
                }
                assign_uniform_prefix(cnt);
            } else {
                double sum_exp = 0.0;
                for (size_t i = 0; i < candidates.size(); ++i) {
                    const double val = std::isfinite(candidates[i].logit)
                                           ? std::exp((static_cast<double>(candidates[i].logit) - max_logit) * inv_temp)
                                           : 0.0;
                    probs_d[i] = val;
                    sum_exp += val;
                }
                if (sum_exp <= 0.0 || !std::isfinite(sum_exp)) {
                    candidates.resize(1);
                    candidates[0].prob = 1.0f;
                    return;
                }
                for (double& p : probs_d) p /= sum_exp;
            }
        }

        auto truncate_and_renorm = [&](size_t keep) {
            if (keep >= candidates.size()) return;
            candidates.resize(keep);
            probs_d.resize(keep);
            double norm = 0.0;
            for (double p : probs_d) norm += p;
            if (norm > 0.0 && std::isfinite(norm)) {
                for (double& p : probs_d) p /= norm;
            } else {
                candidates.resize(1);
                probs_d.assign(1, 1.0);
            }
        };

        if (std::isfinite(config.min_p) && config.min_p > 0.0f) {
            const double threshold = probs_d[0] * static_cast<double>(config.min_p);
            size_t keep = 1;
            while (keep < candidates.size() && probs_d[keep] >= threshold) ++keep;
            truncate_and_renorm(keep);
        }

        if (std::isfinite(config.top_p) && config.top_p > 0.0f && config.top_p < 1.0f) {
            double cumsum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < candidates.size(); ++i) {
                cumsum += probs_d[i];
                keep = i + 1;
                if (cumsum >= static_cast<double>(config.top_p)) break;
            }
            truncate_and_renorm(keep);
        }

        for (size_t i = 0; i < candidates.size(); ++i) {
            candidates[i].prob = static_cast<float>(probs_d[i]);
        }
    }

    static std::vector<TokenCandidate> compute_candidates(
        const float* raw_logits_data, size_t vocab_size,
        const std::vector<int32_t>& history, const SamplerConfig& config) {
        std::vector<TokenCandidate> candidates;
        compute_candidates_into(raw_logits_data, vocab_size, history, config, candidates);
        return candidates;
    }

    static std::vector<TokenCandidate> compute_candidates(
        const std::vector<float>& raw_logits,
        const std::vector<int32_t>& history, const SamplerConfig& config) {
        return compute_candidates(raw_logits.data(), raw_logits.size(), history, config);
    }

    static std::vector<float> compute_dense_probs(
        const std::vector<float>& raw_logits,
        const std::vector<int32_t>& history, const SamplerConfig& config) {
        std::vector<float> dense(raw_logits.size(), 0.0f);
        thread_local std::vector<TokenCandidate> tl_candidates;
        compute_candidates_into(raw_logits.data(), raw_logits.size(), history, config, tl_candidates);
        for (const auto& c : tl_candidates) dense[static_cast<size_t>(c.id)] = c.prob;
        return dense;
    }

    template <typename Rng>
    static int32_t sample_from_candidates(const std::vector<TokenCandidate>& candidates, Rng& rng) {
        if (candidates.empty()) throw std::invalid_argument("candidates must not be empty");
        if (candidates.size() == 1) return candidates[0].id;
        double total = 0.0;
        for (const auto& c : candidates) total += pos_prob(c.prob);
        if (total <= 0.0 || !std::isfinite(total)) return candidates[0].id;
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const double target = uni(rng) * total;
        double cumsum = 0.0;
        int32_t last_positive = candidates[0].id;
        for (const auto& c : candidates) {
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
    static int32_t sample_categorical(const std::vector<float>& probs, Rng& rng) {
        if (probs.empty()) throw std::invalid_argument("probs must not be empty");
        double total = 0.0;
        for (float p : probs) total += pos_prob(p);
        if (total <= 0.0 || !std::isfinite(total)) {
            throw std::invalid_argument("probs must have positive finite total mass");
        }
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const double target = uni(rng) * total;
        double cumsum = 0.0;
        int32_t last_positive = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            const double p = pos_prob(probs[i]);
            if (p > 0.0) {
                last_positive = static_cast<int32_t>(i);
                cumsum += p;
                if (target < cumsum) return static_cast<int32_t>(i);
            }
        }
        return last_positive;
    }

    template <typename Rng>
    static int32_t sample(
        const std::vector<float>& raw_logits, const std::vector<int32_t>& history,
        const SamplerConfig& config, Rng& rng) {
        thread_local std::vector<TokenCandidate> tl_candidates;
        compute_candidates_into(raw_logits.data(), raw_logits.size(), history, config, tl_candidates);
        return sample_from_candidates(tl_candidates, rng);
    }

    template <typename Rng>
    static int32_t sample_residual(
        const std::vector<float>& target_p, const std::vector<float>& draft_q, Rng& rng) {
        if (target_p.size() != draft_q.size() || target_p.empty()) {
            throw std::invalid_argument("target_p and draft_q must have equal non-zero size");
        }
        const size_t n = target_p.size();
        const float* tp_ptr = target_p.data();
        const float* dq_ptr = draft_q.data();
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double diff = pos_prob(tp_ptr[i]) - pos_prob(dq_ptr[i]);
            if (diff > 0.0) sum += diff;
        }
        if (sum <= 0.0 || !std::isfinite(sum)) return sample_categorical(target_p, rng);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const double u = uni(rng) * sum;
        double cumsum = 0.0;
        int32_t last_positive = 0;
        for (size_t i = 0; i < n; ++i) {
            const double diff = pos_prob(tp_ptr[i]) - pos_prob(dq_ptr[i]);
            if (diff > 0.0) {
                last_positive = static_cast<int32_t>(i);
                cumsum += diff;
                if (u < cumsum) return static_cast<int32_t>(i);
            }
        }
        return last_positive;
    }

    template <typename Rng>
    static SpeculativeResult speculative_verify_probs(
        const std::vector<int32_t>& draft_tokens,
        const std::vector<std::vector<float>>& draft_probs,
        const std::vector<std::vector<float>>& target_probs,
        Rng& rng) {
        const size_t K = draft_tokens.size();
        if (draft_probs.size() != K) throw std::invalid_argument("draft_probs.size() must equal draft_tokens.size()");
        if (target_probs.size() != K + 1) throw std::invalid_argument("target_probs.size() must equal draft_tokens.size() + 1");

        SpeculativeResult result;
        result.tokens.reserve(K + 1);
        std::uniform_real_distribution<double> uni(0.0, 1.0);

        for (size_t i = 0; i < K; ++i) {
            const int32_t x_i = draft_tokens[i];
            const auto& q_i = draft_probs[i];
            const auto& p_i = target_probs[i];
            if (q_i.size() != p_i.size() || q_i.empty()) {
                throw std::invalid_argument("Mismatched or empty vocab size in speculative verification");
            }
            if (x_i < 0 || static_cast<size_t>(x_i) >= q_i.size()) {
                throw std::out_of_range("Draft token index out of range");
            }
            const double px = pos_prob(p_i[static_cast<size_t>(x_i)]);
            const double qx = pos_prob(q_i[static_cast<size_t>(x_i)]);
            const double accept_prob = (qx <= 0.0) ? ((px > 0.0) ? 1.0 : 0.0) : std::min(1.0, px / qx);
            if (uni(rng) < accept_prob) {
                result.tokens.push_back(x_i);
                ++result.num_accepted;
            } else {
                result.tokens.push_back(sample_residual(p_i, q_i, rng));
                result.all_accepted = false;
                result.rejected_index = static_cast<int>(i);
                return result;
            }
        }

        result.tokens.push_back(sample_categorical(target_probs[K], rng));
        result.all_accepted = true;
        result.rejected_index = -1;
        return result;
    }

    template <typename Rng>
    static SpeculativeResult speculative_verify_logits(
        const std::vector<int32_t>& draft_tokens,
        const std::vector<std::vector<float>>& draft_logits,
        const std::vector<std::vector<float>>& target_logits,
        const std::vector<int32_t>& base_history,
        const SamplerConfig& config,
        Rng& rng) {
        const size_t K = draft_tokens.size();
        if (draft_logits.size() != K) throw std::invalid_argument("draft_logits.size() must equal draft_tokens.size()");
        if (target_logits.size() != K + 1) throw std::invalid_argument("target_logits.size() must equal draft_tokens.size() + 1");

        std::vector<std::vector<float>> draft_probs(K);
        std::vector<std::vector<float>> target_probs(K + 1);
        std::vector<int32_t> running_history = base_history;
        running_history.reserve(base_history.size() + K);
        for (size_t i = 0; i < K; ++i) {
            draft_probs[i] = compute_dense_probs(draft_logits[i], running_history, config);
            target_probs[i] = compute_dense_probs(target_logits[i], running_history, config);
            running_history.push_back(draft_tokens[i]);
        }
        target_probs[K] = compute_dense_probs(target_logits[K], running_history, config);
        return speculative_verify_probs(draft_tokens, draft_probs, target_probs, rng);
    }
};

}  // namespace mix
}  // namespace strata

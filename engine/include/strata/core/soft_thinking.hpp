// engine/include/strata/core/soft_thinking.hpp
// PR #15 Package G2: Soft Thinking — Continuous Concept Space Reasoning inside <think>
// Refactored in PR #19 Wave 3 (W3-07) to reuse strata_opt_common.hpp (ΔKLD=0 when OFF).
#pragma once

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::core {

enum class SoftStepMode : uint8_t {
    Discrete = 0,
    Soft = 1,
};

enum class EmbedDType : uint8_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
};

struct SoftThinkingConfig {
    bool enabled = false;                 // STRATA_SOFT_THINKING=1 (default OFF)
    size_t top_k = 8;                     // STRATA_SOFT_THINKING_TOPK (default 8)
    float min_p = 0.05f;                  // STRATA_SOFT_THINKING_MIN_P (default 0.05)
    float cold_stop_entropy = 0.15f;      // STRATA_SOFT_THINKING_COLD_STOP_ENTROPY (default 0.15 nats)
    size_t max_steps = 0;                 // STRATA_SOFT_THINKING_MAX_STEPS (default 0 = unlimited)
    float one_hot_eps = 1e-6f;            // Snap to discrete when p_top1 >= 1 - one_hot_eps
    int32_t think_start_token_id = -1;    // Token ID for <think>
    int32_t think_end_token_id = -1;      // Token ID for </think>
};

struct SoftStepResult {
    SoftStepMode mode = SoftStepMode::Discrete;
    int32_t token_id = -1;
    float entropy = 0.0f;
    float top1_prob = 1.0f;
    size_t active_k = 1;
    bool cold_stop_triggered = false;
};

struct SoftThinkingStats {
    uint64_t total_steps = 0;
    uint64_t soft_steps = 0;
    uint64_t discrete_steps = 0;
    uint64_t cold_stop_snaps = 0;
    uint64_t max_steps_snaps = 0;
};

namespace detail {

inline float bits_to_f32(uint32_t bits) noexcept {
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return bits_to_f32(sign);
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0) {
            m <<= 1;
            --e;
        }
        return bits_to_f32(sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x03FFu) << 13));
    }
    if (exp == 31) return bits_to_f32(sign | 0x7F800000u | (mant << 13));
    return bits_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline float bf16_to_f32(uint16_t b) noexcept {
    return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_fp16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (static_cast<uint16_t>(mant >> 13) | 1u) : 0u));
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp >= -14) {
        const uint32_t h_mant = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        uint32_t res = (static_cast<uint32_t>(exp + 15) << 10) | h_mant;
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    if (exp >= -24) {
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        uint32_t h_mant = full_mant >> shift;
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t rem = full_mant & ((1u << shift) - 1u);
        if (rem > half_bit || (rem == half_bit && (h_mant & 1u))) ++h_mant;
        return static_cast<uint16_t>(sign | h_mant);
    }
    if (exp == -25 && mant > 0u) return static_cast<uint16_t>(sign | 1u);
    return sign;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

}  // namespace detail

/// Load SoftThinkingConfig from environment via strata_opt_common (default OFF -> ΔKLD=0).
inline SoftThinkingConfig load_soft_thinking_config_from_env() noexcept {
    SoftThinkingConfig cfg;
    cfg.enabled = env_flag_enabled("STRATA_SOFT_THINKING");
    cfg.top_k = static_cast<size_t>(std::clamp(env_int("STRATA_SOFT_THINKING_TOPK", 8), 1, 256));
    cfg.min_p = static_cast<float>(std::clamp(env_double("STRATA_SOFT_THINKING_MIN_P", 0.05), 0.0, 1.0));
    cfg.cold_stop_entropy = static_cast<float>(
        std::clamp(env_double("STRATA_SOFT_THINKING_COLD_STOP_ENTROPY", 0.15), 0.0, 20.0));
    cfg.max_steps = static_cast<size_t>(std::clamp(env_int("STRATA_SOFT_THINKING_MAX_STEPS", 0), 0, 1000000));
    return cfg;
}

class SoftThinkingEngine {
public:
    struct Candidate {
        int32_t token_id = -1;
        float value = 0.0f;
    };

    SoftThinkingEngine() { configure(load_soft_thinking_config_from_env()); }
    explicit SoftThinkingEngine(const SoftThinkingConfig& cfg) { configure(cfg); }

    void configure(const SoftThinkingConfig& cfg) {
        cfg_ = cfg;
        if (cfg_.top_k == 0) cfg_.top_k = 1;
        cfg_.min_p = std::isfinite(cfg_.min_p) ? std::clamp(cfg_.min_p, 0.0f, 1.0f) : 0.05f;
        cfg_.cold_stop_entropy =
            std::isfinite(cfg_.cold_stop_entropy) ? std::clamp(cfg_.cold_stop_entropy, 0.0f, 20.0f) : 0.15f;
        cfg_.one_hot_eps =
            std::isfinite(cfg_.one_hot_eps) ? std::clamp(cfg_.one_hot_eps, 0.0f, 1.0f) : 1e-6f;
        scratch_.resize(cfg_.top_k);
        reset_sequence();
    }

    void set_think_tokens(int32_t think_start_id, int32_t think_end_id) noexcept {
        cfg_.think_start_token_id = think_start_id;
        cfg_.think_end_token_id = think_end_id;
    }

    void reset_sequence() noexcept {
        in_think_ = false;
        soft_steps_in_block_ = 0;
        stats_ = SoftThinkingStats{};
    }

    const SoftThinkingConfig& config() const noexcept { return cfg_; }
    const SoftThinkingStats& stats() const noexcept { return stats_; }
    bool enabled() const noexcept { return cfg_.enabled; }
    bool in_think_block() const noexcept { return in_think_; }
    size_t soft_steps_in_block() const noexcept { return soft_steps_in_block_; }

    void observe_token(int32_t token_id) noexcept {
        if (token_id < 0) return;
        if (cfg_.think_start_token_id >= 0 && token_id == cfg_.think_start_token_id) {
            in_think_ = true;
            soft_steps_in_block_ = 0;
        } else if (cfg_.think_end_token_id >= 0 && token_id == cfg_.think_end_token_id) {
            in_think_ = false;
        }
    }

    bool should_bypass_spec_decode() const noexcept {
        return cfg_.enabled && in_think_ &&
               (cfg_.max_steps == 0 || soft_steps_in_block_ < cfg_.max_steps);
    }

    static void mix_embeddings(const Candidate* cands, size_t k,
                               const void* emb_table, EmbedDType dtype,
                               size_t n_embd, float* out_emb) noexcept {
        if (!cands || k == 0 || n_embd == 0 || !emb_table || !out_emb) return;
        switch (dtype) {
            case EmbedDType::FP32:
                mix_table<float>(cands, k, emb_table, n_embd, out_emb, [](float v) noexcept { return v; });
                break;
            case EmbedDType::FP16:
                mix_table<uint16_t>(cands, k, emb_table, n_embd, out_emb, detail::fp16_to_f32);
                break;
            case EmbedDType::BF16:
                mix_table<uint16_t>(cands, k, emb_table, n_embd, out_emb, detail::bf16_to_f32);
                break;
        }
    }

    SoftStepResult step_from_topk_probs(const int32_t* token_ids, const float* probs, size_t count,
                                        const void* emb_table, EmbedDType dtype, size_t n_embd,
                                        float* out_emb, int32_t sampled_token = -1) noexcept {
        ++stats_.total_steps;
        const int32_t fallback_id = (sampled_token >= 0) ? sampled_token
                                                         : ((count > 0 && token_ids) ? token_ids[0] : -1);
        if (!cfg_.enabled || !in_think_) return make_discrete(fallback_id);
        if (cfg_.max_steps > 0 && soft_steps_in_block_ >= cfg_.max_steps) {
            return make_discrete(fallback_id, /*max_snap=*/true);
        }
        if (!token_ids || !probs || count == 0) return make_discrete(sampled_token);

        const size_t cap = scratch_.size();
        size_t n = 0;
        for (size_t i = 0; i < count; ++i) {
            if (std::isfinite(probs[i]) && probs[i] > 0.0f && token_ids[i] >= 0) {
                insert_topk(n, cap, token_ids[i], probs[i]);
            }
        }
        if (n == 0) return make_discrete(sampled_token);
        return finalize_from_sorted_probs(n, emb_table, dtype, n_embd, out_emb, sampled_token);
    }

    SoftStepResult step_from_logits(const float* logits, size_t vocab_size, float temperature,
                                    const void* emb_table, EmbedDType dtype, size_t n_embd,
                                    float* out_emb, int32_t sampled_token = -1) noexcept {
        ++stats_.total_steps;
        if (!cfg_.enabled || !in_think_) {
            return make_discrete((sampled_token >= 0) ? sampled_token : argmax_logit(logits, vocab_size));
        }
        if (cfg_.max_steps > 0 && soft_steps_in_block_ >= cfg_.max_steps) {
            return make_discrete((sampled_token >= 0) ? sampled_token : argmax_logit(logits, vocab_size),
                                 /*max_snap=*/true);
        }
        if (!logits || vocab_size == 0) return make_discrete(sampled_token);

        const size_t safe_vocab =
            (std::min)(vocab_size, static_cast<size_t>((std::numeric_limits<int32_t>::max)()));
        const size_t cap = scratch_.size();
        size_t n = 0;
        for (size_t i = 0; i < safe_vocab; ++i) {
            if (std::isfinite(logits[i])) {
                insert_topk(n, cap, static_cast<int32_t>(i), logits[i]);
            }
        }
        if (n == 0) {
            return make_discrete((sampled_token >= 0) ? sampled_token : argmax_logit(logits, vocab_size));
        }

        const float inv_temp = (std::isfinite(temperature) && temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;
        const float max_l = scratch_[0].value;
        float sum_exp = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float e = std::exp((scratch_[i].value - max_l) * inv_temp);
            scratch_[i].value = e;
            sum_exp += e;
        }
        if (sum_exp <= 0.0f || !std::isfinite(sum_exp)) {
            return make_discrete((sampled_token >= 0) ? sampled_token : scratch_[0].token_id);
        }
        const float inv_sum = 1.0f / sum_exp;
        for (size_t i = 0; i < n; ++i) scratch_[i].value *= inv_sum;

        return finalize_from_sorted_probs(n, emb_table, dtype, n_embd, out_emb, sampled_token);
    }

private:
    template <typename ElemT, typename ToFloat>
    static void mix_table(const Candidate* cands, size_t k, const void* emb_table,
                          size_t n_embd, float* out_emb, ToFloat to_f32) noexcept {
        const auto* table = static_cast<const ElemT*>(emb_table);
        std::fill_n(out_emb, n_embd, 0.0f);
        for (size_t i = 0; i < k; ++i) {
            if (cands[i].token_id < 0) continue;
            const float w = cands[i].value;
            const ElemT* row = table + static_cast<size_t>(cands[i].token_id) * n_embd;
            for (size_t d = 0; d < n_embd; ++d) out_emb[d] += w * to_f32(row[d]);
        }
    }

    void insert_topk(size_t& n, size_t cap, int32_t tid, float val) noexcept {
        if (cap == 0 || !std::isfinite(val)) return;
        size_t pos = 0;
        if (n < cap) {
            pos = n++;
        } else if (val > scratch_[cap - 1].value) {
            pos = cap - 1;
        } else {
            return;
        }
        while (pos > 0 && scratch_[pos - 1].value < val) {
            scratch_[pos] = scratch_[pos - 1];
            --pos;
        }
        scratch_[pos] = Candidate{tid, val};
    }

    SoftStepResult make_discrete(int32_t tid, bool max_snap = false) noexcept {
        ++stats_.discrete_steps;
        if (max_snap) ++stats_.max_steps_snaps;
        SoftStepResult res;
        res.mode = SoftStepMode::Discrete;
        res.token_id = tid;
        return res;
    }

    static int32_t argmax_logit(const float* logits, size_t vocab_size) noexcept {
        if (!logits || vocab_size == 0) return -1;
        const size_t safe_vocab =
            (std::min)(vocab_size, static_cast<size_t>((std::numeric_limits<int32_t>::max)()));
        size_t best = 0;
        float best_val = 0.0f;
        bool found = false;
        for (size_t i = 0; i < safe_vocab; ++i) {
            if (std::isfinite(logits[i]) && (!found || logits[i] > best_val)) {
                best_val = logits[i];
                best = i;
                found = true;
            }
        }
        return static_cast<int32_t>(best);
    }

    SoftStepResult finalize_from_sorted_probs(size_t n, const void* emb_table, EmbedDType dtype,
                                              size_t n_embd, float* out_emb,
                                              int32_t sampled_token) noexcept {
        SoftStepResult res;
        const int32_t top1_id = scratch_[0].token_id;
        const float p_max = scratch_[0].value;
        if (!std::isfinite(p_max) || p_max <= 0.0f) {
            ++stats_.discrete_steps;
            ++stats_.cold_stop_snaps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = (sampled_token >= 0) ? sampled_token : top1_id;
            res.active_k = 1;
            res.cold_stop_triggered = true;
            return res;
        }
        const float p_thresh = cfg_.min_p * p_max;

        size_t kept = 1;
        float p_sum = p_max;
        for (size_t i = 1; i < n && std::isfinite(scratch_[i].value) && scratch_[i].value >= p_thresh; ++i) {
            p_sum += scratch_[i].value;
            ++kept;
        }

        if (!std::isfinite(p_sum) || p_sum <= 0.0f) {
            ++stats_.discrete_steps;
            ++stats_.cold_stop_snaps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = (sampled_token >= 0) ? sampled_token : top1_id;
            res.active_k = 1;
            res.cold_stop_triggered = true;
            return res;
        }

        const float inv_sum = 1.0f / p_sum;
        float entropy = 0.0f;
        bool weights_finite = std::isfinite(inv_sum);
        for (size_t i = 0; i < kept; ++i) {
            const float p = scratch_[i].value * inv_sum;
            scratch_[i].value = p;
            if (!std::isfinite(p)) {
                weights_finite = false;
                break;
            }
            if (p > 1e-12f) entropy -= p * std::log(p);
        }

        res.entropy = std::isfinite(entropy) ? entropy : 0.0f;
        res.top1_prob = std::isfinite(scratch_[0].value) ? scratch_[0].value : 1.0f;

        if (!emb_table || !out_emb || n_embd == 0 ||
            !weights_finite || !std::isfinite(entropy) || kept <= 1 ||
            res.top1_prob >= (1.0f - cfg_.one_hot_eps) || entropy < cfg_.cold_stop_entropy) {
            ++stats_.discrete_steps;
            ++stats_.cold_stop_snaps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = (sampled_token >= 0) ? sampled_token : top1_id;
            res.active_k = 1;
            res.cold_stop_triggered = true;
            return res;
        }

        mix_embeddings(scratch_.data(), kept, emb_table, dtype, n_embd, out_emb);
        ++soft_steps_in_block_;
        ++stats_.soft_steps;
        res.mode = SoftStepMode::Soft;
        res.token_id = top1_id;
        res.active_k = kept;
        res.cold_stop_triggered = false;
        return res;
    }

    SoftThinkingConfig cfg_{};
    std::vector<Candidate> scratch_{};
    bool in_think_ = false;
    size_t soft_steps_in_block_ = 0;
    SoftThinkingStats stats_{};
};

}  // namespace strata::core

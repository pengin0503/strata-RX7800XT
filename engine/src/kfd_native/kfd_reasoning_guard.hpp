#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strata::kfd {

// Track #9: MuseReasoningGuard (StopToAnswer reserve=384 + Repeat-8-gram)
// Pure C++23 host-side FSM: 0 B VRAM, 0 us GPU overhead.
// Default ON for --chat / desktop chat; inert on raw fixed-length prompts (14/14 parity preserved).
struct MuseReasoningGuardConfig {
    bool enabled = false;
    bool tool_enabled = false;
    // The native chat template starts a direct reply. A generated
    // "assistant to=self" header can still open a thinking channel.
    bool start_in_thinking = false;
    int32_t max_tokens = 2048;
    int32_t reserve_tokens = 384;
    int32_t min_think_steps = 128;
    float min_t_ratio = 0.25f;
    int32_t repeat_trigger = 4;
};

enum class ReasoningGuardTrigger : uint8_t {
    None = 0,
    HardCap = 1,
    Repeat8Gram = 2,
};

enum class ReasoningChannelState : uint8_t {
    Outside = 0,
    HeaderStart = 1,
    HeaderAssistant = 2,
    HeaderSpaceTo = 3,
    HeaderToSelf = 4,
    HeaderToUser = 5,
    Thinking = 6,
    Answered = 7,
};

struct SpeculativeGuardDecision {
    int32_t commit_k = 0;
    ReasoningGuardTrigger trigger = ReasoningGuardTrigger::None;
    bool triggered = false;
};

class MuseReasoningGuard {
public:
    // Exact Muse-Glimmer-1.5 special / channel token IDs.
    static constexpr int32_t kTokEom       = 200007;
    static constexpr int32_t kTokEot       = 200008;
    static constexpr int32_t kTokStart     = 200022;
    static constexpr int32_t kTokMessage   = 200023;
    static constexpr int32_t kTokAssistant = 140680;
    static constexpr int32_t kTokSpaceTo   = 328;
    static constexpr int32_t kTokEqSelf    = 19669;
    static constexpr int32_t kTokEqUser    = 76976;

    static constexpr std::array<int32_t, 6> kNormalBridge = {
        kTokEom, kTokStart, kTokAssistant, kTokSpaceTo, kTokEqUser, kTokMessage
    };
    static constexpr std::array<int32_t, 4> kToolBridge = {
        kTokEom, kTokStart, kTokAssistant, kTokSpaceTo
    };

    static constexpr size_t kRingSize = 128;
    static constexpr size_t kNgramLen = 8;
    static constexpr size_t kHashWindow = kRingSize - kNgramLen + 1; // 121 8-grams

    explicit constexpr MuseReasoningGuard(MuseReasoningGuardConfig cfg = {}) noexcept
        : cfg_(cfg),
          effective_reserve_(compute_effective_reserve(cfg.max_tokens, cfg.reserve_tokens)),
          hard_cap_(compute_hard_cap(cfg.max_tokens, effective_reserve_)),
          state_(cfg.start_in_thinking ? ReasoningChannelState::Thinking : ReasoningChannelState::Outside) {}

    [[nodiscard]] static constexpr int32_t compute_effective_reserve(
        int32_t max_tokens, int32_t requested_reserve = 384) noexcept {
        if (max_tokens <= 0) return 0;
        const int32_t safe_req = requested_reserve > 0 ? requested_reserve : 0;
        const int32_t quarter = max_tokens / 4;
        const int32_t floor_reserve = quarter > 32 ? quarter : 32;
        const int32_t capped = safe_req < floor_reserve ? safe_req : floor_reserve;
        const int32_t max_allowed = max_tokens > 1 ? (max_tokens - 1) : 0;
        return capped < max_allowed ? capped : max_allowed;
    }

    [[nodiscard]] static constexpr int32_t compute_hard_cap(
        int32_t max_tokens, int32_t effective_reserve) noexcept {
        if (max_tokens <= 0) return 0;
        const int32_t pct85 = static_cast<int32_t>((static_cast<int64_t>(max_tokens) * 85) / 100);
        const int32_t by_reserve = max_tokens > effective_reserve ? (max_tokens - effective_reserve) : 0;
        return pct85 < by_reserve ? pct85 : by_reserve;
    }

    [[nodiscard]] constexpr bool enabled() const noexcept { return cfg_.enabled; }
    [[nodiscard]] constexpr int32_t effective_reserve() const noexcept { return effective_reserve_; }
    [[nodiscard]] constexpr int32_t hard_cap() const noexcept { return hard_cap_; }
    [[nodiscard]] constexpr ReasoningChannelState state() const noexcept { return state_; }
    [[nodiscard]] constexpr ReasoningGuardTrigger last_trigger() const noexcept { return last_trigger_; }
    [[nodiscard]] constexpr int32_t total_generated() const noexcept { return total_generated_; }
    [[nodiscard]] constexpr int32_t think_steps() const noexcept { return think_steps_; }
    [[nodiscard]] constexpr bool has_forced_tokens() const noexcept { return forced_head_ < forced_len_; }
    [[nodiscard]] constexpr bool ban_eq_self_next_step() const noexcept { return ban_eq_self_next_; }

    [[nodiscard]] constexpr int32_t pop_forced_token() noexcept {
        if (forced_head_ >= forced_len_) return -1;
        const int32_t tok = forced_queue_[forced_head_++];
        if (forced_head_ == forced_len_) {
            forced_head_ = 0;
            forced_len_ = 0;
            if (cfg_.tool_enabled) {
                ban_eq_self_next_ = true;
            }
            state_ = ReasoningChannelState::Answered;
        }
        return tok;
    }

    // The last generated ID is the next input, one position ahead of KV.
    // Consume that input exactly once before replacing it with a forced ID.
    template<class Commit>
    [[nodiscard]] constexpr bool advance_forced(int32_t& pending, Commit&& commit) {
        if (!has_forced_tokens() || !commit(pending)) return false;
        pending = pop_forced_token();
        return true;
    }

    // Ingest a single committed token. Returns the trigger reason if StopToAnswer fired on this token.
    constexpr ReasoningGuardTrigger ingest_token(int32_t tok) noexcept {
        if (!cfg_.enabled) return ReasoningGuardTrigger::None;

        ++total_generated_;
        advance_channel_fsm(tok);

        if (triggered_ || state_ != ReasoningChannelState::Thinking) {
            return ReasoningGuardTrigger::None;
        }

        ++think_steps_;
        // Never emit a partial header or a header with no room for an answer.
        const auto bridge = cfg_.tool_enabled ? kToolBridge.size() : kNormalBridge.size();
        if (cfg_.max_tokens - total_generated_ <= static_cast<int32_t>(bridge)) {
            return ReasoningGuardTrigger::None;
        }

        if (total_generated_ >= hard_cap_) {
            arm_bridge(ReasoningGuardTrigger::HardCap);
            return ReasoningGuardTrigger::HardCap;
        }

        const bool past_min_ratio =
            static_cast<float>(total_generated_) >= cfg_.min_t_ratio * static_cast<float>(cfg_.max_tokens);
        const bool eligible=think_steps_>=cfg_.min_think_steps && past_min_ratio;
        // Before eligibility, retain the exact hash history without searching
        // it. Counts outside [1,window] can never depend on the history.
        int32_t ngram_hits=0;
        if(cfg_.repeat_trigger>0 && cfg_.repeat_trigger<=int32_t(kHashWindow))
            ngram_hits=push_think_token_and_count_8gram(tok,eligible);
        if (eligible && ngram_hits >= cfg_.repeat_trigger) {
            arm_bridge(ReasoningGuardTrigger::Repeat8Gram);
            return ReasoningGuardTrigger::Repeat8Gram;
        }

        return ReasoningGuardTrigger::None;
    }

    // Speculative decode integration (Adversarial Catch C4):
    // Evaluate acc_toks[0..k-1] token-by-token BEFORE KV compaction.
    // If triggered at index i*, returns commit_k = i* + 1 <= k so KV compacts cleanly before bridge injection.
    [[nodiscard]] constexpr SpeculativeGuardDecision evaluate_speculative_batch(
        std::span<const int32_t> acc_toks) noexcept {
        SpeculativeGuardDecision dec{};
        dec.commit_k = static_cast<int32_t>(acc_toks.size());
        if (!cfg_.enabled || acc_toks.empty()) {
            return dec;
        }
        for (size_t i = 0; i < acc_toks.size(); ++i) {
            const ReasoningGuardTrigger trig = ingest_token(acc_toks[i]);
            if (trig != ReasoningGuardTrigger::None) {
                dec.commit_k = static_cast<int32_t>(i + 1);
                dec.trigger = trig;
                dec.triggered = true;
                return dec;
            }
        }
        return dec;
    }

    // Consume the tool bridge's one-prediction ban before committing KV.
    // Descendants of a redirected root were conditioned on the wrong ID.
    [[nodiscard]] constexpr std::span<const int32_t> accept_predictions(
        std::span<const int32_t> predictions) noexcept {
        if (!cfg_.enabled || predictions.empty()) return predictions;
        if (ban_eq_self_next_) {
            ban_eq_self_next_ = false;
            if (predictions.front() == kTokEqSelf) predictions = {&kTokEqUser, 1};
        }
        const auto decision = evaluate_speculative_batch(predictions);
        return predictions.first(static_cast<size_t>(decision.commit_k));
    }

private:
    static constexpr uint64_t hash_8gram(const std::array<int32_t, kRingSize>& ring, size_t end_pos) noexcept {
        uint64_t h = 14695981039346656037ull;
        for (size_t k = 0; k < kNgramLen; ++k) {
            const size_t idx = (end_pos + kRingSize - kNgramLen + k) % kRingSize;
            const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(ring[idx]));
            h ^= v;
            h *= 1099511628211ull;
        }
        return h;
    }

    constexpr int32_t push_think_token_and_count_8gram(int32_t tok,bool count) noexcept {
        ring_[ring_pos_] = tok;
        ring_pos_ = (ring_pos_ + 1) % kRingSize;
        if (ring_count_ < kRingSize) ++ring_count_;
        if (ring_count_ < kNgramLen) return 0;

        const uint64_t h = hash_8gram(ring_, ring_pos_);
        hash_ring_[hash_pos_] = h;
        hash_pos_ = (hash_pos_ + 1) % kHashWindow;
        if (hash_count_ < kHashWindow) ++hash_count_;

        if(!count || hash_count_<static_cast<size_t>(cfg_.repeat_trigger))return 0;
        int32_t hits = 0;
        for (size_t i = 0; i < hash_count_; ++i) {
            if (hash_ring_[i] == h) ++hits;
        }
        return hits;
    }

    constexpr void advance_channel_fsm(int32_t tok) noexcept {
        if (tok == kTokEom || tok == kTokEot) {
            state_ = ReasoningChannelState::Outside;
            return;
        }
        if (tok == kTokStart) {
            state_ = ReasoningChannelState::HeaderStart;
            return;
        }
        switch (state_) {
            case ReasoningChannelState::HeaderStart:
                state_ = (tok == kTokAssistant) ? ReasoningChannelState::HeaderAssistant : ReasoningChannelState::Outside;
                break;
            case ReasoningChannelState::HeaderAssistant:
                state_ = (tok == kTokSpaceTo) ? ReasoningChannelState::HeaderSpaceTo : ReasoningChannelState::Outside;
                break;
            case ReasoningChannelState::HeaderSpaceTo:
                if (tok == kTokEqSelf) state_ = ReasoningChannelState::HeaderToSelf;
                else if (tok == kTokEqUser) state_ = ReasoningChannelState::HeaderToUser;
                else state_ = ReasoningChannelState::Outside;
                break;
            case ReasoningChannelState::HeaderToSelf:
                state_ = (tok == kTokMessage) ? ReasoningChannelState::Thinking : ReasoningChannelState::Outside;
                break;
            case ReasoningChannelState::HeaderToUser:
                state_ = (tok == kTokMessage) ? ReasoningChannelState::Answered : ReasoningChannelState::Outside;
                break;
            case ReasoningChannelState::Outside:
            case ReasoningChannelState::Thinking:
            case ReasoningChannelState::Answered:
                break;
        }
    }

    constexpr void arm_bridge(ReasoningGuardTrigger trig) noexcept {
        triggered_ = true;
        last_trigger_ = trig;
        forced_head_ = 0;
        if (cfg_.tool_enabled) {
            forced_len_ = kToolBridge.size();
            for (size_t i = 0; i < kToolBridge.size(); ++i) forced_queue_[i] = kToolBridge[i];
        } else {
            forced_len_ = kNormalBridge.size();
            for (size_t i = 0; i < kNormalBridge.size(); ++i) forced_queue_[i] = kNormalBridge[i];
        }
    }

    MuseReasoningGuardConfig cfg_{};
    int32_t effective_reserve_ = 0;
    int32_t hard_cap_ = 0;
    ReasoningChannelState state_ = ReasoningChannelState::Outside;
    ReasoningGuardTrigger last_trigger_ = ReasoningGuardTrigger::None;
    bool triggered_ = false;
    bool ban_eq_self_next_ = false;
    int32_t total_generated_ = 0;
    int32_t think_steps_ = 0;

    std::array<int32_t, 6> forced_queue_{};
    size_t forced_head_ = 0;
    size_t forced_len_ = 0;

    std::array<int32_t, kRingSize> ring_{};
    size_t ring_pos_ = 0;
    size_t ring_count_ = 0;

    std::array<uint64_t, kHashWindow> hash_ring_{};
    size_t hash_pos_ = 0;
    size_t hash_count_ = 0;
};

} // namespace strata::kfd

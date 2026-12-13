#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace strata::mix {

// ============================================================================
// (a) ThinkLoopGuard: <think> loop & budget guard
// ============================================================================

enum class ThinkState : uint8_t {
    Outside = 0,
    Thinking = 1,
    ClosingInjected = 2,
    Closed = 3
};

enum class ThinkTriggerReason : uint8_t {
    None = 0,
    LoopDetected = 1,
    BudgetExceeded = 2
};

struct ThinkLoopGuardConfig {
    int32_t think_start_token = -1;
    int32_t think_end_token = -1;
    size_t think_budget = 2048;
    size_t window_size = 128;
    size_t min_ngram = 12;
    size_t max_ngram = 24;
    size_t min_consecutive_repeats = 3;
    std::string close_sequence = "\n</think>\n";
};

struct ThinkStepResult {
    bool should_inject_close = false;
    ThinkTriggerReason reason = ThinkTriggerReason::None;
    size_t detected_ngram_len = 0;
    size_t think_tokens = 0;
    std::string_view injection_text{};
};

class ThinkLoopGuard {
public:
    static constexpr size_t kBudgetExtendStep = 512;

    explicit ThinkLoopGuard(ThinkLoopGuardConfig cfg = {})
        : cfg_(std::move(cfg)),
          think_budget_(cfg_.think_budget),
          ring_(cfg_.window_size > 0 ? cfg_.window_size : 128, 0) {}

    void reset() noexcept {
        state_ = ThinkState::Outside;
        last_trigger_ = ThinkTriggerReason::None;
        think_tokens_ = 0;
        think_budget_ = cfg_.think_budget;
        ring_head_ = 0;
        ring_count_ = 0;
        injected_once_ = false;
    }

    // Explicitly enter <think> tracking (for callers that parse tags outside token IDs).
    void begin_think() noexcept {
        state_ = ThinkState::Thinking;
        last_trigger_ = ThinkTriggerReason::None;
        think_tokens_ = 0;
        ring_head_ = 0;
        ring_count_ = 0;
        injected_once_ = false;
    }

    // Explicitly mark natural </think> completion.
    void end_think() noexcept {
        state_ = ThinkState::Closed;
    }

    // Extend active think budget by +512 tokens.
    size_t extend_budget_plus_512() noexcept {
        return extend_budget_add(kBudgetExtendStep);
    }

    // Extend active think budget by an arbitrary delta (with overflow clamp).
    size_t extend_budget_add(size_t delta) noexcept {
        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        if (delta > kMax - think_budget_) {
            think_budget_ = kMax;
        } else {
            think_budget_ += delta;
        }
        return think_budget_;
    }

    // Double active think budget (2x extension, with overflow clamp).
    size_t extend_budget_2x() noexcept {
        constexpr size_t kHalfMax = std::numeric_limits<size_t>::max() / 2;
        if (think_budget_ > kHalfMax) {
            think_budget_ = std::numeric_limits<size_t>::max();
        } else {
            think_budget_ *= 2;
        }
        return think_budget_;
    }

    // Observe the next generated token ID. Pure state-machine update: does not
    // mutate or corrupt GDN/QSA recurrent/attention state. Emits a single clean
    // "\n</think>\n" injection signal at most once per <think> block.
    ThinkStepResult observe_token(int32_t token_id) noexcept {
        ThinkStepResult res{};
        res.think_tokens = think_tokens_;

        if (state_ == ThinkState::Outside) {
            if (cfg_.think_start_token >= 0 && token_id == cfg_.think_start_token) {
                begin_think();
            }
            return res;
        }

        if (state_ == ThinkState::ClosingInjected || state_ == ThinkState::Closed) {
            // Guarantee single injection only (never double-inject).
            return res;
        }

        // state_ == ThinkState::Thinking
        if (cfg_.think_end_token >= 0 && token_id == cfg_.think_end_token) {
            state_ = ThinkState::Closed;
            return res;
        }

        push_ring(token_id);
        ++think_tokens_;
        res.think_tokens = think_tokens_;

        const size_t loop_n = detect_consecutive_ngram_loop();
        if (loop_n > 0) {
            return trigger_close(ThinkTriggerReason::LoopDetected, loop_n);
        }

        if (think_tokens_ >= think_budget_) {
            return trigger_close(ThinkTriggerReason::BudgetExceeded, 0);
        }

        return res;
    }

    ThinkState state() const noexcept { return state_; }
    ThinkTriggerReason last_trigger() const noexcept { return last_trigger_; }
    size_t think_tokens() const noexcept { return think_tokens_; }
    size_t think_budget() const noexcept { return think_budget_; }
    bool has_injected_close() const noexcept { return injected_once_; }
    const std::string& close_sequence() const noexcept { return cfg_.close_sequence; }

private:
    void push_ring(int32_t token_id) noexcept {
        const size_t cap = ring_.size();
        if (cap == 0) {
            return;
        }
        ring_[ring_head_] = token_id;
        ++ring_head_;
        if (ring_head_ == cap) {
            ring_head_ = 0;
        }
        if (ring_count_ < cap) {
            ++ring_count_;
        }
    }

    // offset == 0 is the most recently pushed token; offset == ring_count_ - 1 is oldest.
    int32_t ring_from_back(size_t offset) const noexcept {
        const size_t cap = ring_.size();
        if (cap == 0) {
            return 0;
        }
        const size_t off = (offset < cap) ? offset : (offset % cap);
        const size_t idx = (ring_head_ > off) ? (ring_head_ - 1u - off)
                                              : (ring_head_ + cap - 1u - off);
        return ring_[idx];
    }

    size_t detect_consecutive_ngram_loop() const noexcept {
        const size_t repeats = cfg_.min_consecutive_repeats;
        if (repeats < 2 || cfg_.min_ngram == 0 || cfg_.min_ngram > cfg_.max_ngram) {
            return 0;
        }

        const size_t max_possible_n = ring_count_ / repeats;
        if (cfg_.min_ngram > max_possible_n) {
            return 0;
        }
        const size_t upper_n = std::min(cfg_.max_ngram, max_possible_n);
        for (size_t n = cfg_.min_ngram; n <= upper_n; ++n) {
            bool matched = true;
            for (size_t r = 1; r < repeats && matched; ++r) {
                const size_t base_offset = r * n;
                for (size_t i = 0; i < n; ++i) {
                    if (ring_from_back(i) != ring_from_back(base_offset + i)) {
                        matched = false;
                        break;
                    }
                }
            }
            if (matched) {
                return n;
            }
        }
        return 0;
    }

    ThinkStepResult trigger_close(ThinkTriggerReason reason, size_t ngram_len) noexcept {
        ThinkStepResult res{};
        res.think_tokens = think_tokens_;
        if (injected_once_) {
            state_ = ThinkState::ClosingInjected;
            return res;
        }
        injected_once_ = true;
        state_ = ThinkState::ClosingInjected;
        last_trigger_ = reason;
        res.should_inject_close = true;
        res.reason = reason;
        res.detected_ngram_len = ngram_len;
        res.injection_text = cfg_.close_sequence;
        return res;
    }

    ThinkLoopGuardConfig cfg_;
    size_t think_budget_ = 2048;
    std::vector<int32_t> ring_;
    size_t ring_head_ = 0;
    size_t ring_count_ = 0;
    size_t think_tokens_ = 0;
    ThinkState state_ = ThinkState::Outside;
    ThinkTriggerReason last_trigger_ = ThinkTriggerReason::None;
    bool injected_once_ = false;
};

// ============================================================================
// (b) LoraAutoLangGate: --lora-auto-lang UTF-8 Japanese detector
// ============================================================================

struct LoraAutoLangConfig {
    float ja_scale = 1.0f;
    float bypass_scale = 0.0f;
    bool enabled = true;
};

struct LangScanResult {
    bool has_hiragana = false;
    bool has_katakana = false;
    bool has_cjk = false;
    size_t ja_char_count = 0;
    float scale = 0.0f;

    bool is_japanese() const noexcept { return ja_char_count > 0; }
};

class LoraAutoLangGate {
public:
    explicit LoraAutoLangGate(LoraAutoLangConfig cfg = {}) noexcept : cfg_(cfg) {
        if (!std::isfinite(cfg_.ja_scale)) {
            cfg_.ja_scale = 1.0f;
        }
        if (!std::isfinite(cfg_.bypass_scale)) {
            cfg_.bypass_scale = 0.0f;
        }
    }

    static constexpr bool is_hiragana(uint32_t cp) noexcept {
        return cp >= 0x3040u && cp <= 0x309Fu;
    }

    static constexpr bool is_katakana(uint32_t cp) noexcept {
        return cp >= 0x30A0u && cp <= 0x30FFu;
    }

    static constexpr bool is_cjk_unified(uint32_t cp) noexcept {
        return cp >= 0x4E00u && cp <= 0x9FFFu;
    }

    static constexpr bool is_japanese_codepoint(uint32_t cp) noexcept {
        return is_hiragana(cp) || is_katakana(cp) || is_cjk_unified(cp);
    }

    // Fast path: returns ja_scale on first Japanese codepoint, bypass_scale (0.0) otherwise.
    float compute_scale(std::string_view prompt) const noexcept {
        if (!cfg_.enabled) {
            return cfg_.ja_scale;
        }
        size_t i = 0;
        const size_t n = prompt.size();
        while (i < n) {
            while (i < n && static_cast<uint8_t>(prompt[i]) < 0x80u) {
                ++i;
            }
            if (i >= n) {
                break;
            }
            const uint32_t cp = decode_utf8_next(prompt, i);
            if (is_japanese_codepoint(cp)) {
                return cfg_.ja_scale;
            }
        }
        return cfg_.bypass_scale;
    }

    bool should_bypass(std::string_view prompt) const noexcept {
        return compute_scale(prompt) == 0.0f;
    }

    // Full diagnostic scan over the prompt.
    LangScanResult analyze(std::string_view prompt) const noexcept {
        LangScanResult out{};
        size_t i = 0;
        const size_t n = prompt.size();
        while (i < n) {
            while (i < n && static_cast<uint8_t>(prompt[i]) < 0x80u) {
                ++i;
            }
            if (i >= n) {
                break;
            }
            const uint32_t cp = decode_utf8_next(prompt, i);
            if (is_hiragana(cp)) {
                out.has_hiragana = true;
                ++out.ja_char_count;
            } else if (is_katakana(cp)) {
                out.has_katakana = true;
                ++out.ja_char_count;
            } else if (is_cjk_unified(cp)) {
                out.has_cjk = true;
                ++out.ja_char_count;
            }
        }
        if (!cfg_.enabled) {
            out.scale = cfg_.ja_scale;
        } else {
            out.scale = (out.ja_char_count > 0) ? cfg_.ja_scale : cfg_.bypass_scale;
        }
        return out;
    }

    const LoraAutoLangConfig& config() const noexcept { return cfg_; }

private:
    static uint32_t decode_utf8_next(std::string_view s, size_t& i) noexcept {
        const size_t n = s.size();
        if (i >= n) {
            return 0xFFFDu;
        }
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            ++i;
            return b0;
        }
        if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1 < n) {
                const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                if ((b1 & 0xC0u) == 0x80u) {
                    const uint32_t cp =
                        (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                        static_cast<uint32_t>(b1 & 0x3Fu);
                    if (cp >= 0x80u) {
                        i += 2;
                        return cp;
                    }
                }
            }
            ++i;
            return 0xFFFDu;
        }
        if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2 < n) {
                const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
                if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                    const uint32_t cp =
                        (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                        (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                        static_cast<uint32_t>(b2 & 0x3Fu);
                    if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                        i += 3;
                        return cp;
                    }
                }
            }
            ++i;
            return 0xFFFDu;
        }
        if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3 < n) {
                const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
                const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
                if ((b1 & 0xC0u) == 0x80u &&
                    (b2 & 0xC0u) == 0x80u &&
                    (b3 & 0xC0u) == 0x80u) {
                    const uint32_t cp =
                        (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                        (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                        (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                        static_cast<uint32_t>(b3 & 0x3Fu);
                    if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                        i += 4;
                        return cp;
                    }
                }
            }
            ++i;
            return 0xFFFDu;
        }
        ++i;
        return 0xFFFDu;
    }

    LoraAutoLangConfig cfg_;
};

// ============================================================================
// (c) JsonGrammarMask: Lightweight Top-256 structural JSON state-machine mask
// ============================================================================

enum class JsonExpect : uint8_t {
    RootOpen = 0,         // Expecting '{' (when root_object_only == true)
    Value = 1,            // Expecting any JSON value
    ObjectKeyOrClose = 2, // After '{': expecting '"' or '}'
    ObjectKey = 3,        // After ',': expecting '"'
    ObjectColon = 4,      // After key string: expecting ':'
    ObjectCommaOrClose = 5, // After value in object: expecting ',' or '}'
    ArrayValueOrClose = 6,  // After '[': expecting value or ']'
    ArrayCommaOrClose = 7,  // After value in array: expecting ',' or ']'
    InKeyString = 8,
    InKeyEscape = 9,
    InValueString = 10,
    InValueEscape = 11,
    InNumber = 12,
    InLiteral = 13,
    Done = 14
};

class JsonGrammarMask {
public:
    static constexpr size_t kMaxTopK = 256;
    static constexpr uint8_t kMaxNestingDepth = 64;

    explicit JsonGrammarMask(bool root_object_only = true) noexcept
        : root_object_only_(root_object_only) {
        reset();
    }

    void reset() noexcept {
        state_ = ParserState{};
        state_.expect = root_object_only_ ? JsonExpect::RootOpen : JsonExpect::Value;
    }

    // Returns true if appending token_str preserves valid JSON syntax.
    bool is_token_allowed(std::string_view token_str) const noexcept {
        if (token_str.empty()) {
            return false;
        }
        ParserState probe = state_;
        return advance_state(probe, token_str);
    }

    // Commits token_str to the state machine; returns false and leaves state
    // untouched if invalid.
    bool advance(std::string_view token_str) noexcept {
        if (token_str.empty()) {
            return false;
        }
        ParserState next = state_;
        if (!advance_state(next, token_str)) {
            return false;
        }
        state_ = next;
        return true;
    }

    // Computes a 0/1 mask over up to Top-256 candidate token strings.
    size_t compute_mask(const std::string_view* candidates,
                        uint8_t* allowed_mask,
                        size_t count) const noexcept {
        if (candidates == nullptr || allowed_mask == nullptr || count == 0) {
            return 0;
        }
        const size_t limit = std::min(count, kMaxTopK);
        size_t allowed = 0;
        for (size_t i = 0; i < limit; ++i) {
            const bool ok = is_token_allowed(candidates[i]);
            allowed_mask[i] = ok ? 1u : 0u;
            if (ok) {
                ++allowed;
            }
        }
        for (size_t i = limit; i < count; ++i) {
            allowed_mask[i] = 0u;
        }
        return allowed;
    }

    // Masks logits in-place for up to Top-256 candidate tokens.
    size_t mask_top_k(const std::string_view* candidates,
                      float* logits,
                      size_t count,
                      float neg_inf = -std::numeric_limits<float>::infinity()) const noexcept {
        if (candidates == nullptr || logits == nullptr || count == 0) {
            return 0;
        }
        const float mask_val = (std::isnan(neg_inf) || (std::isinf(neg_inf) && neg_inf > 0.0f))
                                   ? -std::numeric_limits<float>::infinity()
                                   : neg_inf;
        const size_t limit = std::min(count, kMaxTopK);
        size_t allowed = 0;
        for (size_t i = 0; i < limit; ++i) {
            if (is_token_allowed(candidates[i])) {
                if (std::isnan(logits[i])) {
                    logits[i] = mask_val;
                } else {
                    ++allowed;
                }
            } else {
                logits[i] = mask_val;
            }
        }
        for (size_t i = limit; i < count; ++i) {
            logits[i] = mask_val;
        }
        return allowed;
    }

    size_t mask_top_k(const std::vector<std::string_view>& candidates,
                      std::vector<float>& logits,
                      float neg_inf = -std::numeric_limits<float>::infinity()) const noexcept {
        const float mask_val = (std::isnan(neg_inf) || (std::isinf(neg_inf) && neg_inf > 0.0f))
                                   ? -std::numeric_limits<float>::infinity()
                                   : neg_inf;
        const size_t n = std::min(candidates.size(), logits.size());
        const size_t allowed = mask_top_k(candidates.data(), logits.data(), n, mask_val);
        for (size_t i = n; i < logits.size(); ++i) {
            logits[i] = mask_val;
        }
        return allowed;
    }

    bool is_complete() const noexcept {
        if (state_.expect == JsonExpect::Done) {
            return true;
        }
        if (state_.expect == JsonExpect::InNumber && state_.depth == 0 &&
            is_valid_number_end(state_.num_phase)) {
            return true;
        }
        return false;
    }

    JsonExpect expected_state() const noexcept { return state_.expect; }
    uint8_t nesting_depth() const noexcept { return state_.depth; }

private:
    enum class ContainerKind : uint8_t {
        Object = 0,
        Array = 1
    };

    enum class NumPhase : uint8_t {
        AfterMinus = 0,
        LeadingZero = 1,
        IntDigits = 2,
        AfterDot = 3,
        FracDigits = 4,
        AfterExp = 5,
        AfterExpSign = 6,
        ExpDigits = 7
    };

    struct ParserState {
        uint64_t stack_bits = 0;    // 1 bit per nesting level (0=Object, 1=Array); 16B total vs 72B
        uint8_t depth = 0;
        JsonExpect expect = JsonExpect::RootOpen;
        NumPhase num_phase = NumPhase::IntDigits;
        uint8_t lit_kind = 0;       // 0 = true, 1 = false, 2 = null
        uint8_t lit_pos = 0;
        uint8_t u_hex_remaining = 0;

        ContainerKind top_kind() const noexcept {
            if (depth == 0 || depth > kMaxNestingDepth) {
                return ContainerKind::Object;
            }
            return ((stack_bits >> (depth - 1u)) & 1ULL) ? ContainerKind::Array : ContainerKind::Object;
        }
        void push_kind(ContainerKind k) noexcept {
            if (depth >= kMaxNestingDepth) {
                return;
            }
            const uint64_t mask = 1ULL << depth;
            if (k == ContainerKind::Array) stack_bits |= mask;
            else stack_bits &= ~mask;
            ++depth;
        }
    };

    static constexpr bool is_ws(char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    static constexpr bool is_digit(char c) noexcept {
        return c >= '0' && c <= '9';
    }

    static constexpr bool is_hex(char c) noexcept {
        return (c >= '0' && c <= '9') ||
               (c >= 'a' && c <= 'f') ||
               (c >= 'A' && c <= 'F');
    }

    static constexpr bool is_valid_number_end(NumPhase p) noexcept {
        return p == NumPhase::LeadingZero ||
               p == NumPhase::IntDigits ||
               p == NumPhase::FracDigits ||
               p == NumPhase::ExpDigits;
    }

    static void transition_after_value(ParserState& st) noexcept {
        if (st.depth == 0) {
            st.expect = JsonExpect::Done;
        } else if (st.top_kind() == ContainerKind::Object) {
            st.expect = JsonExpect::ObjectCommaOrClose;
        } else {
            st.expect = JsonExpect::ArrayCommaOrClose;
        }
    }

    static bool start_value(ParserState& st, char c) noexcept {
        if (c == '{') {
            if (st.depth >= kMaxNestingDepth) {
                return false;
            }
            st.push_kind(ContainerKind::Object);
            st.expect = JsonExpect::ObjectKeyOrClose;
            return true;
        }
        if (c == '[') {
            if (st.depth >= kMaxNestingDepth) {
                return false;
            }
            st.push_kind(ContainerKind::Array);
            st.expect = JsonExpect::ArrayValueOrClose;
            return true;
        }
        if (c == '"') {
            st.expect = JsonExpect::InValueString;
            st.u_hex_remaining = 0;
            return true;
        }
        if (c == '-') {
            st.expect = JsonExpect::InNumber;
            st.num_phase = NumPhase::AfterMinus;
            return true;
        }
        if (c == '0') {
            st.expect = JsonExpect::InNumber;
            st.num_phase = NumPhase::LeadingZero;
            return true;
        }
        if (c >= '1' && c <= '9') {
            st.expect = JsonExpect::InNumber;
            st.num_phase = NumPhase::IntDigits;
            return true;
        }
        if (c == 't') {
            st.expect = JsonExpect::InLiteral;
            st.lit_kind = 0;
            st.lit_pos = 1;
            return true;
        }
        if (c == 'f') {
            st.expect = JsonExpect::InLiteral;
            st.lit_kind = 1;
            st.lit_pos = 1;
            return true;
        }
        if (c == 'n') {
            st.expect = JsonExpect::InLiteral;
            st.lit_kind = 2;
            st.lit_pos = 1;
            return true;
        }
        return false;
    }

    static bool advance_char(ParserState& st, char c) noexcept {
        switch (st.expect) {
            case JsonExpect::RootOpen:
                if (is_ws(c)) {
                    return true;
                }
                if (c == '{') {
                    if (st.depth >= kMaxNestingDepth) {
                        return false;
                    }
                    st.push_kind(ContainerKind::Object);
                    st.expect = JsonExpect::ObjectKeyOrClose;
                    return true;
                }
                return false;

            case JsonExpect::Value:
                if (is_ws(c)) {
                    return true;
                }
                return start_value(st, c);

            case JsonExpect::ObjectKeyOrClose:
                if (is_ws(c)) {
                    return true;
                }
                if (c == '}') {
                    if (st.depth == 0 || st.top_kind() != ContainerKind::Object) {
                        return false;
                    }
                    --st.depth;
                    transition_after_value(st);
                    return true;
                }
                if (c == '"') {
                    st.expect = JsonExpect::InKeyString;
                    st.u_hex_remaining = 0;
                    return true;
                }
                return false;

            case JsonExpect::ObjectKey:
                if (is_ws(c)) {
                    return true;
                }
                if (c == '"') {
                    st.expect = JsonExpect::InKeyString;
                    st.u_hex_remaining = 0;
                    return true;
                }
                return false;

            case JsonExpect::ObjectColon:
                if (is_ws(c)) {
                    return true;
                }
                if (c == ':') {
                    st.expect = JsonExpect::Value;
                    return true;
                }
                return false;

            case JsonExpect::ObjectCommaOrClose:
                if (is_ws(c)) {
                    return true;
                }
                if (c == ',') {
                    st.expect = JsonExpect::ObjectKey;
                    return true;
                }
                if (c == '}') {
                    if (st.depth == 0 || st.top_kind() != ContainerKind::Object) {
                        return false;
                    }
                    --st.depth;
                    transition_after_value(st);
                    return true;
                }
                return false;

            case JsonExpect::ArrayValueOrClose:
                if (is_ws(c)) {
                    return true;
                }
                if (c == ']') {
                    if (st.depth == 0 || st.top_kind() != ContainerKind::Array) {
                        return false;
                    }
                    --st.depth;
                    transition_after_value(st);
                    return true;
                }
                return start_value(st, c);

            case JsonExpect::ArrayCommaOrClose:
                if (is_ws(c)) {
                    return true;
                }
                if (c == ',') {
                    st.expect = JsonExpect::Value;
                    return true;
                }
                if (c == ']') {
                    if (st.depth == 0 || st.top_kind() != ContainerKind::Array) {
                        return false;
                    }
                    --st.depth;
                    transition_after_value(st);
                    return true;
                }
                return false;

            case JsonExpect::InKeyString:
            case JsonExpect::InValueString: {
                if (st.u_hex_remaining > 0) {
                    if (!is_hex(c)) {
                        return false;
                    }
                    --st.u_hex_remaining;
                    return true;
                }
                const uint8_t uc = static_cast<uint8_t>(c);
                if (uc < 0x20u) {
                    return false;
                }
                if (c == '\\') {
                    st.expect = (st.expect == JsonExpect::InKeyString)
                                    ? JsonExpect::InKeyEscape
                                    : JsonExpect::InValueEscape;
                    return true;
                }
                if (c == '"') {
                    if (st.expect == JsonExpect::InKeyString) {
                        st.expect = JsonExpect::ObjectColon;
                    } else {
                        transition_after_value(st);
                    }
                    return true;
                }
                return true;
            }

            case JsonExpect::InKeyEscape:
            case JsonExpect::InValueEscape: {
                const bool valid_esc =
                    c == '"' || c == '\\' || c == '/' ||
                    c == 'b' || c == 'f' || c == 'n' ||
                    c == 'r' || c == 't' || c == 'u';
                if (!valid_esc) {
                    return false;
                }
                st.u_hex_remaining = (c == 'u') ? 4u : 0u;
                st.expect = (st.expect == JsonExpect::InKeyEscape)
                                ? JsonExpect::InKeyString
                                : JsonExpect::InValueString;
                return true;
            }

            case JsonExpect::InNumber:
                switch (st.num_phase) {
                    case NumPhase::AfterMinus:
                        if (c == '0') {
                            st.num_phase = NumPhase::LeadingZero;
                            return true;
                        }
                        if (c >= '1' && c <= '9') {
                            st.num_phase = NumPhase::IntDigits;
                            return true;
                        }
                        return false;

                    case NumPhase::LeadingZero:
                        if (c == '.') {
                            st.num_phase = NumPhase::AfterDot;
                            return true;
                        }
                        if (c == 'e' || c == 'E') {
                            st.num_phase = NumPhase::AfterExp;
                            return true;
                        }
                        if (is_ws(c) || c == ',' || c == '}' || c == ']') {
                            transition_after_value(st);
                            return advance_char(st, c);
                        }
                        return false;

                    case NumPhase::IntDigits:
                        if (is_digit(c)) {
                            return true;
                        }
                        if (c == '.') {
                            st.num_phase = NumPhase::AfterDot;
                            return true;
                        }
                        if (c == 'e' || c == 'E') {
                            st.num_phase = NumPhase::AfterExp;
                            return true;
                        }
                        if (is_ws(c) || c == ',' || c == '}' || c == ']') {
                            transition_after_value(st);
                            return advance_char(st, c);
                        }
                        return false;

                    case NumPhase::AfterDot:
                        if (is_digit(c)) {
                            st.num_phase = NumPhase::FracDigits;
                            return true;
                        }
                        return false;

                    case NumPhase::FracDigits:
                        if (is_digit(c)) {
                            return true;
                        }
                        if (c == 'e' || c == 'E') {
                            st.num_phase = NumPhase::AfterExp;
                            return true;
                        }
                        if (is_ws(c) || c == ',' || c == '}' || c == ']') {
                            transition_after_value(st);
                            return advance_char(st, c);
                        }
                        return false;

                    case NumPhase::AfterExp:
                        if (c == '+' || c == '-') {
                            st.num_phase = NumPhase::AfterExpSign;
                            return true;
                        }
                        if (is_digit(c)) {
                            st.num_phase = NumPhase::ExpDigits;
                            return true;
                        }
                        return false;

                    case NumPhase::AfterExpSign:
                        if (is_digit(c)) {
                            st.num_phase = NumPhase::ExpDigits;
                            return true;
                        }
                        return false;

                    case NumPhase::ExpDigits:
                        if (is_digit(c)) {
                            return true;
                        }
                        if (is_ws(c) || c == ',' || c == '}' || c == ']') {
                            transition_after_value(st);
                            return advance_char(st, c);
                        }
                        return false;
                }
                return false;

            case JsonExpect::InLiteral: {
                static constexpr const char* kLiterals[3] = {"true", "false", "null"};
                static constexpr uint8_t kLengths[3] = {4, 5, 4};
                if (st.lit_kind >= 3u) {
                    return false;
                }
                const char* target = kLiterals[st.lit_kind];
                const uint8_t len = kLengths[st.lit_kind];
                if (st.lit_pos < len && c == target[st.lit_pos]) {
                    ++st.lit_pos;
                    if (st.lit_pos == len) {
                        transition_after_value(st);
                    }
                    return true;
                }
                return false;
            }

            case JsonExpect::Done:
                return is_ws(c);
        }
        return false;
    }

    static bool advance_state(ParserState& st, std::string_view token_str) noexcept {
        for (char c : token_str) {
            if (!advance_char(st, c)) {
                return false;
            }
        }
        return true;
    }

    bool root_object_only_ = true;
    ParserState state_{};
};

}  // namespace strata::mix

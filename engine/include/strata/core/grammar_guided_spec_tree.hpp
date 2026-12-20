#pragma once
// Grammar-Guided Speculative Tree Pruner: XGrammar pre-expansion bitmasking,
// SGLang Jump-Forward macro-edges, EAGLE-3 confidence beam, and Lookahead injection.
// Dynamic env toggle STRATA_GRAMMAR_SPEC_TREE (default OFF; exact "1" enables).

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvGrammarSpecTree = "STRATA_GRAMMAR_SPEC_TREE";

inline constexpr std::size_t kGrammarSpecMaxTreeNodes = 64u;
inline constexpr std::size_t kGrammarSpecDefaultMaxNodes = 16u;
inline constexpr std::size_t kGrammarSpecDefaultMaxDepth = 5u;
inline constexpr std::size_t kGrammarSpecDefaultTopBPerLevel = 4u;
inline constexpr std::size_t kGrammarSpecDefaultMaxJumpLen = 16u;
inline constexpr float kGrammarSpecDefaultMinCumProb = 0.01f;

using GrammarStateId = std::uint32_t;
inline constexpr GrammarStateId kInvalidGrammarState =
    std::numeric_limits<GrammarStateId>::max();

inline bool grammar_spec_tree_enabled() noexcept {
    return env_flag_enabled(kEnvGrammarSpecTree);
}

struct GrammarMaskApplyResult {
    bool applied = false;
    bool fallback_all_zero = false;
    std::size_t effective_vocab = 0u;
    std::size_t allowed_count = 0u;
    std::size_t masked_count = 0u;
    std::size_t non_finite_sanitized = 0u;
};

class GrammarBitmask {
public:
    GrammarBitmask() noexcept = default;

    explicit GrammarBitmask(std::size_t vocab_size, bool initial_value = false)
        : vocab_size_(vocab_size),
          words_(words_for_vocab(vocab_size), initial_value ? 0xFFFFFFFFu : 0u) {
        if (initial_value) mask_trailing_bits();
    }

    static constexpr std::size_t words_for_vocab(std::size_t vocab_size) noexcept {
        return (vocab_size / 32u) + ((vocab_size % 32u) != 0u ? 1u : 0u);
    }

    std::size_t vocab_size() const noexcept { return vocab_size_; }
    std::size_t num_words() const noexcept { return words_.size(); }
    bool empty() const noexcept { return vocab_size_ == 0u; }
    const std::vector<std::uint32_t>& words() const noexcept { return words_; }

    void set(std::size_t token_id) noexcept { if (token_id < vocab_size_) words_[token_id >> 5u] |= (1u << (token_id & 31u)); }
    void clear(std::size_t token_id) noexcept { if (token_id < vocab_size_) words_[token_id >> 5u] &= ~(1u << (token_id & 31u)); }
    bool test(std::size_t token_id) const noexcept { return token_id < vocab_size_ && ((words_[token_id >> 5u] >> (token_id & 31u)) & 1u) != 0u; }

    void clear_all() noexcept { std::fill(words_.begin(), words_.end(), 0u); }

    void set_all() noexcept {
        std::fill(words_.begin(), words_.end(), 0xFFFFFFFFu);
        mask_trailing_bits();
    }

    std::size_t popcount() const noexcept { return popcount_prefix(vocab_size_); }

    std::size_t popcount_prefix(std::size_t limit) const noexcept {
        const std::size_t n = std::min(limit, vocab_size_), full = n >> 5u, rem = n & 31u;
        std::size_t count = 0u;
        for (std::size_t wi = 0u; wi < full; ++wi) count += static_cast<std::size_t>(std::popcount(words_[wi]));
        if (rem != 0u) count += static_cast<std::size_t>(std::popcount(words_[full] & ((1u << rem) - 1u)));
        return count;
    }

    bool any() const noexcept { return std::any_of(words_.begin(), words_.end(), [](std::uint32_t w) noexcept { return w != 0u; }); }

    template <typename Fn>
    void for_each_set_bit(std::size_t limit, Fn&& fn) const {
        const std::size_t n = std::min(limit, vocab_size_);
        for (std::size_t wi = 0u; wi < words_.size(); ++wi) {
            const std::size_t base = wi << 5u;
            if (base >= n) break;
            std::uint32_t w = words_[wi];
            const std::size_t rem = n - base;
            if (rem < 32u) w &= ((std::uint32_t{1u} << rem) - 1u);
            while (w != 0u) {
                fn(base + static_cast<std::size_t>(std::countr_zero(w)));
                w &= (w - 1u);
            }
        }
    }

    std::int32_t single_allowed_token() const noexcept {
        std::int32_t found = -1;
        for (std::size_t wi = 0u; wi < words_.size(); ++wi) {
            const std::uint32_t w = words_[wi];
            if (w == 0u) continue;
            if (found != -1 || std::popcount(w) != 1) return -1;
            const std::size_t tok = (wi << 5u) | static_cast<std::size_t>(std::countr_zero(w));
            if (tok >= vocab_size_ || tok > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                return -1;
            }
            found = static_cast<std::int32_t>(tok);
        }
        return found;
    }

    std::int32_t first_allowed_token(std::size_t limit) const noexcept {
        const std::size_t n = std::min(limit, vocab_size_);
        for (std::size_t wi = 0u; wi < words_.size() && (wi << 5u) < n; ++wi) {
            const std::size_t base = wi << 5u, rem = n - base;
            const std::uint32_t w = words_[wi] & (rem < 32u ? ((std::uint32_t{1u} << rem) - 1u) : 0xFFFFFFFFu);
            if (w != 0u) {
                const std::size_t tok = base + static_cast<std::size_t>(std::countr_zero(w));
                return tok <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())
                           ? static_cast<std::int32_t>(tok) : -1;
            }
        }
        return -1;
    }

    GrammarMaskApplyResult apply_to_logits(float* logits, std::size_t n) const noexcept {
        GrammarMaskApplyResult res{};
        if (logits == nullptr || n == 0u || vocab_size_ == 0u) {
            res.fallback_all_zero = true;
            return res;
        }
        const std::size_t eff = std::min(n, vocab_size_);
        res.effective_vocab = eff;
        res.allowed_count = popcount_prefix(eff);
        if (res.allowed_count == 0u) {
            res.fallback_all_zero = true;
            return res;
        }

        const float neg_inf = -std::numeric_limits<float>::infinity();
        std::size_t masked = 0u, sanitized = 0u;
        for (std::size_t wi = 0u; wi < words_.size() && (wi << 5u) < eff; ++wi) {
            const std::size_t base = wi << 5u, span = std::min<std::size_t>(32u, eff - base), end = base + span;
            const std::uint32_t full_mask = (span == 32u) ? 0xFFFFFFFFu : ((1u << span) - 1u);
            const std::uint32_t w = words_[wi] & full_mask;
            if (w == 0u) {
                std::fill(logits + base, logits + end, neg_inf);
                masked += span;
            } else if (w == full_mask) {
                for (std::size_t i = base; i < end; ++i) if (std::isnan(logits[i])) { logits[i] = neg_inf; ++sanitized; }
            } else {
                for (std::size_t i = base; i < end; ++i) {
                    if (((w >> (i - base)) & 1u) == 0u) { logits[i] = neg_inf; ++masked; }
                    else if (std::isnan(logits[i])) { logits[i] = neg_inf; ++sanitized; }
                }
            }
        }
        if (eff < n) { std::fill(logits + eff, logits + n, neg_inf); masked += (n - eff); }

        res.applied = true;
        res.masked_count = masked;
        res.non_finite_sanitized = sanitized;
        return res;
    }

private:
    void mask_trailing_bits() noexcept {
        const std::size_t rem = vocab_size_ & 31u;
        if (rem != 0u && !words_.empty()) words_.back() &= (std::uint32_t{1u} << rem) - 1u;
    }

    std::size_t vocab_size_ = 0u;
    std::vector<std::uint32_t> words_;
};

struct JumpForwardChain {
    std::vector<std::int32_t> tokens;
    std::vector<GrammarStateId> states;
    GrammarStateId end_state = kInvalidGrammarState;
    bool hit_cycle = false;
    bool truncated_by_max_len = false;

    std::size_t length() const noexcept { return tokens.size(); }
    bool empty() const noexcept { return tokens.empty(); }
};

struct GrammarSequenceValidation {
    bool valid = false;
    GrammarStateId end_state = kInvalidGrammarState;
    std::size_t valid_prefix_len = 0u;
};

class GrammarFSM {
public:
    GrammarFSM() noexcept = default;
    explicit GrammarFSM(std::size_t vocab_size) : vocab_size_(vocab_size) {}

    std::size_t vocab_size() const noexcept { return vocab_size_; }
    std::size_t num_states() const noexcept { return states_.size(); }

    GrammarStateId add_state(bool accepting = false) {
        if (states_.size() >= kInvalidGrammarState) return kInvalidGrammarState;
        const auto id = static_cast<GrammarStateId>(states_.size());
        states_.push_back(State{GrammarBitmask(vocab_size_, false), {}, accepting});
        return id;
    }

    void set_accepting(GrammarStateId state, bool accepting) {
        if (state < states_.size()) states_[state].accepting = accepting;
    }

    bool is_valid_state(GrammarStateId state) const noexcept { return state < states_.size(); }
    bool is_accepting(GrammarStateId state) const noexcept { return state < states_.size() && states_[state].accepting; }

    bool add_transition(GrammarStateId from_state, std::int32_t token_id, GrammarStateId to_state) {
        if (from_state >= states_.size() || to_state >= states_.size() ||
            token_id < 0 || static_cast<std::size_t>(token_id) >= vocab_size_) {
            return false;
        }
        states_[from_state].bitmask.set(static_cast<std::size_t>(token_id));
        states_[from_state].transitions[token_id] = to_state;
        return true;
    }

    const GrammarBitmask* bitmask_for_state(GrammarStateId state) const noexcept {
        return (state < states_.size()) ? &states_[state].bitmask : nullptr;
    }

    bool is_token_allowed(GrammarStateId state, std::int32_t token_id) const noexcept {
        return state < states_.size() && token_id >= 0 &&
               states_[state].bitmask.test(static_cast<std::size_t>(token_id));
    }

    GrammarStateId transition(GrammarStateId state, std::int32_t token_id) const noexcept {
        if (state >= states_.size()) return kInvalidGrammarState;
        const auto& trans = states_[state].transitions;
        const auto it = trans.find(token_id);
        return (it != trans.end()) ? it->second : kInvalidGrammarState;
    }

    std::optional<std::pair<std::int32_t, GrammarStateId>>
    single_forced_transition(GrammarStateId state, bool stop_at_accepting = true) const noexcept {
        if (state >= states_.size()) return std::nullopt;
        const State& st = states_[state];
        if (stop_at_accepting && st.accepting) return std::nullopt;
        const std::int32_t tok = st.bitmask.single_allowed_token();
        if (tok < 0) return std::nullopt;
        const auto it = st.transitions.find(tok);
        return (it != st.transitions.end()) ? std::optional{std::make_pair(tok, it->second)} : std::nullopt;
    }

    JumpForwardChain extract_jump_forward_chain(GrammarStateId start_state,
                                                std::size_t max_jump_len,
                                                bool stop_at_accepting = true) const {
        JumpForwardChain chain{};
        chain.end_state = start_state;
        if (!is_valid_state(start_state) || max_jump_len == 0u) return chain;

        GrammarStateId cur = start_state;
        while (chain.tokens.size() < max_jump_len) {
            const auto forced = single_forced_transition(cur, stop_at_accepting);
            if (!forced.has_value()) break;
            if (forced->second == start_state ||
                std::find(chain.states.begin(), chain.states.end(), forced->second) != chain.states.end()) {
                chain.hit_cycle = true;
                break;
            }
            chain.tokens.push_back(forced->first);
            chain.states.push_back(forced->second);
            cur = forced->second;
            chain.end_state = cur;
        }
        if (chain.tokens.size() == max_jump_len && !chain.hit_cycle &&
            single_forced_transition(cur, stop_at_accepting).has_value()) {
            chain.truncated_by_max_len = true;
        }
        return chain;
    }

    GrammarSequenceValidation validate_sequence(GrammarStateId start_state,
                                                const std::vector<std::int32_t>& tokens) const noexcept {
        GrammarSequenceValidation out{};
        out.end_state = start_state;
        if (!is_valid_state(start_state)) return out;
        GrammarStateId cur = start_state;
        for (std::size_t i = 0u; i < tokens.size(); ++i) {
            const GrammarStateId next = is_token_allowed(cur, tokens[i]) ? transition(cur, tokens[i])
                                                                         : kInvalidGrammarState;
            if (next == kInvalidGrammarState) {
                out.valid_prefix_len = i;
                out.end_state = cur;
                return out;
            }
            cur = next;
        }
        out.valid = true;
        out.valid_prefix_len = tokens.size();
        out.end_state = cur;
        return out;
    }

private:
    struct State {
        GrammarBitmask bitmask;
        std::unordered_map<std::int32_t, GrammarStateId> transitions;
        bool accepting = false;
    };

    std::size_t vocab_size_ = 0u;
    std::vector<State> states_;
};

class GrammarLookaheadPool {
public:
    explicit GrammarLookaheadPool(std::size_t max_ngrams_per_token = 8u, std::size_t max_keys = 1024u)
        : max_ngrams_per_token_(std::max<std::size_t>(1u, max_ngrams_per_token)),
          max_keys_(std::max<std::size_t>(1u, max_keys)) {}

    void insert_ngram(const std::vector<std::int32_t>& ngram) {
        if (ngram.size() < 2u) return;
        insert_continuation(ngram[0], std::vector<std::int32_t>(ngram.begin() + 1, ngram.end()));
    }

    void insert_continuation(std::int32_t lead_token, std::vector<std::int32_t> continuation) {
        if (continuation.empty()) return;
        auto it = buckets_.find(lead_token);
        if (it == buckets_.end()) {
            if (buckets_.size() >= max_keys_ && !key_lru_.empty()) {
                buckets_.erase(key_lru_.back());
                key_lru_.pop_back();
            }
            key_lru_.push_front(lead_token);
            Bucket b{key_lru_.begin(), {}};
            b.continuations.push_front(std::move(continuation));
            buckets_.emplace(lead_token, std::move(b));
            return;
        }
        key_lru_.splice(key_lru_.begin(), key_lru_, it->second.key_lru_it);
        auto& list = it->second.continuations;
        for (auto cit = list.begin(); cit != list.end(); ++cit) {
            if (*cit == continuation) {
                list.splice(list.begin(), list, cit);
                return;
            }
        }
        list.push_front(std::move(continuation));
        if (list.size() > max_ngrams_per_token_) list.pop_back();
    }

    std::vector<std::vector<std::int32_t>> query(std::int32_t lead_token, std::size_t max_results) const {
        std::vector<std::vector<std::int32_t>> out;
        if (max_results == 0u) return out;
        const auto it = buckets_.find(lead_token);
        if (it == buckets_.end()) return out;
        out.reserve(std::min(max_results, it->second.continuations.size()));
        for (const auto& cont : it->second.continuations) {
            out.push_back(cont);
            if (out.size() >= max_results) break;
        }
        return out;
    }

    std::size_t num_keys() const noexcept { return buckets_.size(); }
    void clear() noexcept { buckets_.clear(); key_lru_.clear(); }

private:
    struct Bucket {
        std::list<std::int32_t>::iterator key_lru_it;
        std::list<std::vector<std::int32_t>> continuations;
    };

    std::size_t max_ngrams_per_token_ = 8u;
    std::size_t max_keys_ = 1024u;
    std::list<std::int32_t> key_lru_;
    std::unordered_map<std::int32_t, Bucket> buckets_;
};

enum class GrammarSpecNodeSource : std::uint8_t {
    Root = 0u,
    DraftBeam = 1u,
    LookaheadInjected = 2u,
};

struct GrammarSpecTreeConfig {
    std::size_t max_depth = kGrammarSpecDefaultMaxDepth;
    std::size_t max_nodes = kGrammarSpecDefaultMaxNodes;
    std::size_t top_b_per_level = kGrammarSpecDefaultTopBPerLevel;
    std::size_t max_jump_len = kGrammarSpecDefaultMaxJumpLen;
    float min_cum_prob = kGrammarSpecDefaultMinCumProb;
    bool enable_jump_forward = true;
    bool enable_lookahead_injection = true;
    bool stop_jump_at_accepting = true;
    std::size_t max_lookahead_candidates = 8u;
};

struct GrammarSpecTreeNode {
    std::int32_t token_id = -1;
    std::vector<std::int32_t> jump_tokens;
    std::int32_t parent_idx = -1;
    std::uint32_t depth = 0u;
    std::int32_t start_token_offset = 0;
    GrammarStateId entry_grammar_state = kInvalidGrammarState;
    GrammarStateId grammar_state = kInvalidGrammarState;
    float token_log_prob = 0.0f;
    float cum_log_prob = 0.0f;
    float cum_prob = 1.0f;
    std::uint64_t ancestor_mask = 0ULL;
    GrammarSpecNodeSource source = GrammarSpecNodeSource::Root;

    std::size_t macro_token_count() const noexcept {
        return (parent_idx < 0) ? 0u : (1u + jump_tokens.size());
    }

    std::int32_t end_token_offset() const noexcept {
        return (parent_idx < 0)
                   ? 0
                   : static_cast<std::int32_t>(start_token_offset + static_cast<std::int32_t>(jump_tokens.size()));
    }
};

struct GrammarSpecTreeStats {
    std::size_t draft_candidates_evaluated = 0u;
    std::size_t draft_candidates_masked_by_grammar = 0u;
    std::size_t pruned_low_confidence = 0u;
    std::size_t pruned_level_beam = 0u;
    std::size_t pruned_node_budget = 0u;
    std::size_t jump_forward_edges_created = 0u;
    std::size_t jump_forward_tokens_compressed = 0u;
    std::size_t jump_forward_cycles_detected = 0u;
    std::size_t lookahead_candidates_tested = 0u;
    std::size_t lookahead_candidates_rejected_grammar = 0u;
    std::size_t lookahead_candidates_injected = 0u;
    std::size_t lookahead_nodes_added = 0u;
    std::size_t all_masked_fallbacks = 0u;
    std::size_t non_finite_logits_sanitized = 0u;
    std::uint32_t max_reached_depth = 0u;
};

struct GrammarSpecTree {
    std::vector<GrammarSpecTreeNode> nodes;
    std::vector<std::vector<std::int32_t>> children;
    GrammarSpecTreeStats stats{};

    std::size_t num_nodes() const noexcept { return nodes.size(); }
    bool empty() const noexcept { return nodes.empty(); }

    bool can_attend(std::size_t query_node, std::size_t key_node) const noexcept {
        return query_node < nodes.size() && key_node < nodes.size() &&
               key_node < kGrammarSpecMaxTreeNodes &&
               ((nodes[query_node].ancestor_mask >> key_node) & 1ULL) != 0ULL;
    }

    void append_path_tokens(std::size_t node_idx, std::vector<std::int32_t>& out) const {
        if (node_idx >= nodes.size()) return;
        std::array<std::size_t, kGrammarSpecMaxTreeNodes> chain{};
        std::size_t chain_len = 0u;
        std::int32_t cur = static_cast<std::int32_t>(node_idx);
        const std::size_t limit = std::min(nodes.size(), kGrammarSpecMaxTreeNodes);
        while (cur > 0 && static_cast<std::size_t>(cur) < nodes.size() && chain_len < limit) {
            chain[chain_len++] = static_cast<std::size_t>(cur);
            cur = nodes[static_cast<std::size_t>(cur)].parent_idx;
        }
        for (std::size_t i = chain_len; i > 0u; --i) {
            const auto& node = nodes[chain[i - 1u]];
            out.push_back(node.token_id);
            out.insert(out.end(), node.jump_tokens.begin(), node.jump_tokens.end());
        }
    }

    std::vector<std::int32_t> path_tokens(std::size_t node_idx) const {
        std::vector<std::int32_t> out;
        append_path_tokens(node_idx, out);
        return out;
    }

    std::vector<std::uint8_t> build_dense_mask() const {
        const std::size_t n = nodes.size();
        if (n == 0u || n > kGrammarSpecMaxTreeNodes) return {};
        std::vector<std::uint8_t> mask(n * n, 0u);
        for (std::size_t i = 0u; i < n; ++i) {
            const std::uint64_t bits = nodes[i].ancestor_mask;
            for (std::size_t j = 0u; j < n; ++j) mask[i * n + j] = static_cast<std::uint8_t>((bits >> j) & 1ULL);
        }
        return mask;
    }
};

struct MaskedGreedyResult {
    std::int32_t token_id = -1;
    bool fallback_all_zero = false;
    std::size_t non_finite_sanitized = 0u;
};

inline MaskedGreedyResult masked_greedy_argmax(const std::vector<float>& logits,
                                               const GrammarBitmask* mask) noexcept {
    MaskedGreedyResult res{};
    const std::size_t n = logits.size();
    if (n == 0u) {
        res.fallback_all_zero = true;
        return res;
    }
    const bool use_mask = (mask != nullptr && !mask->empty() && mask->popcount_prefix(n) > 0u);
    if (mask != nullptr && !use_mask) res.fallback_all_zero = true;

    const std::size_t max_i32 = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    const std::size_t limit = std::min(use_mask ? std::min(n, mask->vocab_size()) : n, max_i32);
    std::int32_t best_tok = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    bool have_best = false;

    auto visit = [&](std::size_t i) noexcept {
        const float v = logits[i];
        if (std::isnan(v)) { ++res.non_finite_sanitized; return; }
        if (!have_best || v > best_val) {
            best_val = v;
            best_tok = static_cast<std::int32_t>(i);
            have_best = true;
        }
    };

    if (use_mask) {
        mask->for_each_set_bit(limit, visit);
    } else {
        for (std::size_t i = 0u; i < limit; ++i) visit(i);
    }

    if (!have_best) best_tok = use_mask ? mask->first_allowed_token(limit) : 0;
    res.token_id = best_tok;
    return res;
}

class GrammarGuidedSpecTreeBuilder {
public:
    using DraftLogitsFn = std::function<std::vector<float>(const std::vector<std::int32_t>& prefix)>;

    explicit GrammarGuidedSpecTreeBuilder(GrammarSpecTreeConfig config = {})
        : config_(sanitize_config(config)) {}

    const GrammarSpecTreeConfig& config() const noexcept { return config_; }

    GrammarSpecTree build(std::int32_t root_token,
                          GrammarStateId root_state,
                          const GrammarFSM& fsm,
                          const std::vector<std::int32_t>& base_prefix,
                          const DraftLogitsFn& draft_logits_fn,
                          const GrammarLookaheadPool* lookahead_pool = nullptr) const {
        GrammarSpecTree tree{};
        if (!fsm.is_valid_state(root_state)) return tree;

        const std::size_t max_nodes = config_.max_nodes;
        tree.nodes.reserve(max_nodes);
        tree.children.reserve(max_nodes);

        GrammarSpecTreeNode root{};
        root.token_id = root_token;
        root.entry_grammar_state = root.grammar_state = root_state;
        root.ancestor_mask = 1ULL;
        tree.nodes.push_back(std::move(root));
        tree.children.emplace_back();

        if (max_nodes <= 1u || config_.max_depth == 0u) return tree;

        struct PendingCandidate {
            std::size_t parent_idx; std::int32_t token_id; GrammarStateId entry_state;
            float token_log_prob, cum_log_prob, cum_prob;
        };
        struct LegalLogit { std::int32_t token_id; GrammarStateId next_state; float logit; bool is_pos_inf; };

        std::vector<std::int32_t> full_prefix = base_prefix;
        std::vector<std::size_t> frontier = {0u};
        std::vector<PendingCandidate> level_candidates;
        std::vector<LegalLogit> legal;

        for (std::uint32_t depth = 1u;
             depth <= config_.max_depth && !frontier.empty() && tree.nodes.size() < max_nodes;
             ++depth) {
            level_candidates.clear();

            for (const std::size_t parent_idx : frontier) {
                const GrammarSpecTreeNode& parent = tree.nodes[parent_idx];
                const GrammarStateId p_state = parent.grammar_state;
                const GrammarBitmask* mask = fsm.bitmask_for_state(p_state);
                if (mask == nullptr || !draft_logits_fn) continue;

                full_prefix.resize(base_prefix.size());
                tree.append_path_tokens(parent_idx, full_prefix);

                const std::vector<float> logits = draft_logits_fn(full_prefix);
                if (logits.empty()) continue;

                const std::size_t eff = std::min(logits.size(), mask->vocab_size());
                const std::size_t allowed = mask->popcount_prefix(eff);
                if (allowed == 0u) {
                    ++tree.stats.all_masked_fallbacks;
                    continue;
                }
                tree.stats.draft_candidates_evaluated += eff;
                tree.stats.draft_candidates_masked_by_grammar += (eff - allowed);

                legal.clear();
                legal.reserve(allowed);
                float max_finite = -std::numeric_limits<float>::infinity();
                std::size_t pos_inf_count = 0u;

                mask->for_each_set_bit(eff, [&](std::size_t tok) {
                    float v = logits[tok];
                    if (std::isnan(v)) {
                        ++tree.stats.non_finite_logits_sanitized;
                        v = -std::numeric_limits<float>::infinity();
                    }
                    const auto tok_i32 = static_cast<std::int32_t>(tok);
                    const GrammarStateId next_st = fsm.transition(p_state, tok_i32);
                    if (next_st == kInvalidGrammarState) return;
                    if (std::isinf(v) && v > 0.0f) {
                        ++tree.stats.non_finite_logits_sanitized;
                        ++pos_inf_count;
                        legal.push_back({tok_i32, next_st, v, true});
                    } else {
                        if (std::isfinite(v) && v > max_finite) max_finite = v;
                        legal.push_back({tok_i32, next_st, v, false});
                    }
                });
                if (legal.empty()) continue;

                double sum_exp = 0.0;
                const bool have_finite = std::isfinite(max_finite);
                if (pos_inf_count == 0u && have_finite) {
                    for (const auto& item : legal) {
                        if (std::isfinite(item.logit)) {
                            sum_exp += std::exp(static_cast<double>(item.logit) - static_cast<double>(max_finite));
                        }
                    }
                }
                const double log_z = (pos_inf_count == 0u && have_finite && sum_exp > 0.0)
                                         ? (static_cast<double>(max_finite) + std::log(sum_exp))
                                         : 0.0;

                const std::size_t per_parent_keep = std::min(legal.size(), config_.top_b_per_level);
                std::partial_sort(legal.begin(), legal.begin() + static_cast<std::ptrdiff_t>(per_parent_keep),
                                  legal.end(), [](const LegalLogit& a, const LegalLogit& b) noexcept {
                                      if (a.is_pos_inf != b.is_pos_inf) return a.is_pos_inf;
                                      return (a.logit != b.logit) ? (a.logit > b.logit) : (a.token_id < b.token_id);
                                  });

                for (std::size_t k = 0u; k < per_parent_keep; ++k) {
                    const auto& item = legal[k];
                    float lp = -std::numeric_limits<float>::infinity();
                    if (pos_inf_count > 0u) {
                        if (item.is_pos_inf) lp = static_cast<float>(-std::log(static_cast<double>(pos_inf_count)));
                    } else if (have_finite) {
                        if (std::isfinite(item.logit)) {
                            lp = std::min(0.0f, static_cast<float>(static_cast<double>(item.logit) - log_z));
                        }
                    } else {
                        lp = static_cast<float>(-std::log(static_cast<double>(legal.size())));
                    }

                    const float cum_lp = parent.cum_log_prob + lp;
                    const float cum_p = std::isfinite(cum_lp) ? static_cast<float>(std::exp(static_cast<double>(cum_lp))) : 0.0f;
                    if (cum_p < config_.min_cum_prob && legal.size() > 1u) {
                        ++tree.stats.pruned_low_confidence;
                        continue;
                    }
                    level_candidates.push_back(PendingCandidate{
                        parent_idx, item.token_id, item.next_state, lp, cum_lp, cum_p});
                }
            }

            if (level_candidates.empty()) break;

            const std::size_t beam_cap = std::min(level_candidates.size(), config_.top_b_per_level);
            std::partial_sort(level_candidates.begin(),
                              level_candidates.begin() + static_cast<std::ptrdiff_t>(beam_cap),
                              level_candidates.end(), [](const PendingCandidate& a, const PendingCandidate& b) noexcept {
                                  if (a.cum_log_prob != b.cum_log_prob) return a.cum_log_prob > b.cum_log_prob;
                                  return (a.parent_idx != b.parent_idx) ? (a.parent_idx < b.parent_idx) : (a.token_id < b.token_id);
                              });
            tree.stats.pruned_level_beam += (level_candidates.size() - beam_cap);

            frontier.clear();
            for (std::size_t i = 0u; i < beam_cap; ++i) {
                if (tree.nodes.size() >= max_nodes) {
                    tree.stats.pruned_node_budget += (beam_cap - i);
                    break;
                }
                const auto& c = level_candidates[i];
                frontier.push_back(append_node_with_jump_forward(
                    tree, fsm, c.parent_idx, c.token_id, c.entry_state,
                    c.token_log_prob, c.cum_log_prob, c.cum_prob, GrammarSpecNodeSource::DraftBeam));
            }
        }

        if (config_.enable_lookahead_injection && lookahead_pool != nullptr && tree.nodes.size() < max_nodes) {
            inject_lookahead_candidates(tree, fsm, *lookahead_pool, max_nodes);
        }
        return tree;
    }

private:
    static GrammarSpecTreeConfig sanitize_config(GrammarSpecTreeConfig cfg) noexcept {
        cfg.max_nodes = std::clamp<std::size_t>(cfg.max_nodes, 1u, kGrammarSpecMaxTreeNodes);
        cfg.top_b_per_level = std::max<std::size_t>(1u, cfg.top_b_per_level);
        cfg.min_cum_prob = sota_common::clamp_finite_f32(cfg.min_cum_prob, 0.0f, 1.0f, 0.0f);
        return cfg;
    }

    std::size_t append_node_with_jump_forward(GrammarSpecTree& tree,
                                              const GrammarFSM& fsm,
                                              std::size_t parent_idx,
                                              std::int32_t token_id,
                                              GrammarStateId entry_state,
                                              float token_log_prob,
                                              float cum_log_prob,
                                              float cum_prob,
                                              GrammarSpecNodeSource source) const {
        const std::size_t new_idx = tree.nodes.size();
        const GrammarSpecTreeNode& parent = tree.nodes[parent_idx];

        GrammarSpecTreeNode node{token_id, {}, static_cast<std::int32_t>(parent_idx),
                                 parent.depth + 1u, parent.end_token_offset() + 1,
                                 entry_state, entry_state, token_log_prob, cum_log_prob, cum_prob,
                                 parent.ancestor_mask | (1ULL << new_idx), source};

        if (config_.enable_jump_forward && config_.max_jump_len > 0u) {
            JumpForwardChain chain = fsm.extract_jump_forward_chain(
                entry_state, config_.max_jump_len, config_.stop_jump_at_accepting);
            if (chain.hit_cycle) ++tree.stats.jump_forward_cycles_detected;
            if (!chain.empty()) {
                tree.stats.jump_forward_tokens_compressed += chain.tokens.size();
                node.jump_tokens = std::move(chain.tokens);
                node.grammar_state = chain.end_state;
                ++tree.stats.jump_forward_edges_created;
            }
        }
        if (node.depth > tree.stats.max_reached_depth) tree.stats.max_reached_depth = node.depth;

        tree.nodes.push_back(std::move(node));
        tree.children.emplace_back();
        tree.children[parent_idx].push_back(static_cast<std::int32_t>(new_idx));
        return new_idx;
    }

    static std::int32_t find_child(const GrammarSpecTree& tree, std::size_t parent_idx, std::int32_t token_id) noexcept {
        for (const std::int32_t c_idx : tree.children[parent_idx]) {
            if (tree.nodes[static_cast<std::size_t>(c_idx)].token_id == token_id) return c_idx;
        }
        return -1;
    }

    void inject_lookahead_candidates(GrammarSpecTree& tree,
                                     const GrammarFSM& fsm,
                                     const GrammarLookaheadPool& pool,
                                     std::size_t max_nodes) const {
        const std::int32_t root_token = tree.nodes[0].token_id;
        const GrammarStateId root_state = tree.nodes[0].grammar_state;
        const auto candidates = pool.query(root_token, config_.max_lookahead_candidates);

        auto advance_jump = [](const std::vector<std::int32_t>& cont,
                               const std::vector<std::int32_t>& jtoks,
                               std::size_t& pos) noexcept {
            for (const std::int32_t jt : jtoks) {
                if (pos >= cont.size() || cont[pos] != jt) return false;
                ++pos;
            }
            return true;
        };

        for (const auto& cont : candidates) {
            if (tree.nodes.size() >= max_nodes) break;
            ++tree.stats.lookahead_candidates_tested;

            if (!fsm.validate_sequence(root_state, cont).valid) {
                ++tree.stats.lookahead_candidates_rejected_grammar;
                continue;
            }

            std::size_t cur_node = 0u, pos = 0u;
            bool added_any = false;

            while (pos < cont.size() && tree.nodes.size() < max_nodes) {
                const std::int32_t tok = cont[pos];
                const GrammarStateId cur_state = tree.nodes[cur_node].grammar_state;
                if (!fsm.is_token_allowed(cur_state, tok)) break;

                const std::int32_t existing = find_child(tree, cur_node, tok);
                if (existing >= 0) {
                    ++pos;
                    if (!advance_jump(cont, tree.nodes[static_cast<std::size_t>(existing)].jump_tokens, pos)) break;
                    cur_node = static_cast<std::size_t>(existing);
                    continue;
                }
                if (tree.nodes[cur_node].depth >= config_.max_depth) break;
                const GrammarStateId next_st = fsm.transition(cur_state, tok);
                if (next_st == kInvalidGrammarState) break;

                const std::size_t new_idx = append_node_with_jump_forward(
                    tree, fsm, cur_node, tok, next_st, 0.0f,
                    tree.nodes[cur_node].cum_log_prob, tree.nodes[cur_node].cum_prob,
                    GrammarSpecNodeSource::LookaheadInjected);
                ++tree.stats.lookahead_nodes_added;
                added_any = true;
                ++pos;
                if (!advance_jump(cont, tree.nodes[new_idx].jump_tokens, pos)) break;
                cur_node = new_idx;
            }
            if (added_any) ++tree.stats.lookahead_candidates_injected;
        }
    }

    GrammarSpecTreeConfig config_;
};

struct ConstrainedTreeVerifyResult {
    std::vector<std::int32_t> accepted_tokens;
    std::vector<std::size_t> accepted_node_path;
    GrammarStateId final_grammar_state = kInvalidGrammarState;
    std::size_t draft_tokens_accepted = 0u;
    std::size_t jump_forward_tokens_accepted = 0u;
    bool has_bonus_token = false;
    std::size_t all_masked_fallbacks = 0u;
    std::size_t non_finite_logits_sanitized = 0u;
};

inline ConstrainedTreeVerifyResult verify_constrained_tree_greedy(
    const GrammarSpecTree& tree,
    const GrammarFSM& fsm,
    GrammarStateId root_state,
    const std::vector<std::vector<float>>& node_target_logits) {
    ConstrainedTreeVerifyResult result{};
    result.final_grammar_state = root_state;
    if (tree.empty() || !fsm.is_valid_state(root_state) ||
        tree.children.size() < tree.num_nodes() || node_target_logits.size() < tree.num_nodes()) {
        return result;
    }

    std::size_t cur_node = 0u, steps = 0u;
    GrammarStateId cur_state = root_state;
    result.accepted_node_path.push_back(0u);

    while (cur_node < tree.num_nodes() && steps < tree.num_nodes()) {
        ++steps;
        const MaskedGreedyResult greedy =
            masked_greedy_argmax(node_target_logits[cur_node], fsm.bitmask_for_state(cur_state));
        if (greedy.fallback_all_zero) ++result.all_masked_fallbacks;
        result.non_finite_logits_sanitized += greedy.non_finite_sanitized;
        if (greedy.token_id < 0) break;

        std::int32_t matched_child = -1;
        for (const std::int32_t c_idx : tree.children[cur_node]) {
            if (c_idx >= 0 && static_cast<std::size_t>(c_idx) < tree.num_nodes() &&
                tree.nodes[static_cast<std::size_t>(c_idx)].token_id == greedy.token_id) {
                matched_child = c_idx;
                break;
            }
        }
        if (matched_child < 0) {
            result.accepted_tokens.push_back(greedy.token_id);
            result.has_bonus_token = true;
            const GrammarStateId next_st = fsm.transition(cur_state, greedy.token_id);
            if (next_st != kInvalidGrammarState) cur_state = next_st;
            break;
        }

        const auto& child = tree.nodes[static_cast<std::size_t>(matched_child)];
        result.accepted_tokens.push_back(child.token_id);
        ++result.draft_tokens_accepted;
        result.accepted_node_path.push_back(static_cast<std::size_t>(matched_child));

        const GrammarStateId after_primary = fsm.transition(cur_state, child.token_id);
        if (after_primary == kInvalidGrammarState) break;
        cur_state = after_primary;

        bool jump_ok = true;
        for (const std::int32_t jt : child.jump_tokens) {
            const auto forced = fsm.single_forced_transition(cur_state, false);
            if (!forced.has_value() || forced->first != jt) { jump_ok = false; break; }
            result.accepted_tokens.push_back(jt);
            ++result.jump_forward_tokens_accepted;
            cur_state = forced->second;
        }
        if (!jump_ok) break;
        cur_node = static_cast<std::size_t>(matched_child);
    }

    result.final_grammar_state = cur_state;
    return result;
}

inline ConstrainedTreeVerifyResult verify_constrained_tree_greedy(
    const GrammarSpecTree& tree,
    const GrammarFSM& fsm,
    GrammarStateId root_state,
    const std::vector<std::int32_t>& base_prefix,
    const std::function<std::vector<float>(const std::vector<std::int32_t>&)>& target_logits_fn) {
    if (tree.empty() || !target_logits_fn || !fsm.is_valid_state(root_state) ||
        tree.children.size() < tree.num_nodes()) {
        ConstrainedTreeVerifyResult empty_res{};
        empty_res.final_grammar_state = root_state;
        return empty_res;
    }
    std::vector<std::vector<float>> node_logits;
    node_logits.reserve(tree.num_nodes());
    std::vector<std::int32_t> full_prefix = base_prefix;
    for (std::size_t i = 0u; i < tree.num_nodes(); ++i) {
        full_prefix.resize(base_prefix.size());
        tree.append_path_tokens(i, full_prefix);
        node_logits.push_back(target_logits_fn(full_prefix));
    }
    return verify_constrained_tree_greedy(tree, fsm, root_state, node_logits);
}

inline std::vector<std::int32_t> autoregressive_constrained_greedy_decode(
    const GrammarFSM& fsm,
    GrammarStateId start_state,
    const std::vector<std::int32_t>& base_prefix,
    std::size_t num_steps,
    const std::function<std::vector<float>(const std::vector<std::int32_t>&)>& target_logits_fn) {
    std::vector<std::int32_t> generated;
    if (!fsm.is_valid_state(start_state) || !target_logits_fn || num_steps == 0u) return generated;
    std::vector<std::int32_t> prefix = base_prefix;
    GrammarStateId cur_state = start_state;

    for (std::size_t step = 0u; step < num_steps; ++step) {
        const MaskedGreedyResult greedy =
            masked_greedy_argmax(target_logits_fn(prefix), fsm.bitmask_for_state(cur_state));
        if (greedy.token_id < 0) break;
        generated.push_back(greedy.token_id);
        prefix.push_back(greedy.token_id);
        const GrammarStateId next_st = fsm.transition(cur_state, greedy.token_id);
        if (next_st == kInvalidGrammarState) break;
        cur_state = next_st;
    }
    return generated;
}

}  // namespace strata::core

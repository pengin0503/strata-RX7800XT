#pragma once
// Hardware-free C++23 Wave B (Dynamic 48K Shortlist + Fused Top-2 / INT8 ABI)
// and Wave C (Hybrid HistoryCopy + Neural Draft Arbitrator) types.
// Zero <linux/kfd_ioctl.h>, zero HIP, zero ROCr dependencies.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strata::kfd {

// ============================================================================
// Wave B: Dynamic 48K Shortlist (32K Fixed + 16K Dynamic) & Fused Top-2 / INT8 ABI
// ============================================================================
struct alignas(64) Df2ShortlistTable {
    static constexpr int32_t  kFixedRows   = 32768; // 512 x 64-row tiles
    static constexpr int32_t  kDynRows     = 16384; // 256 x 64-row tiles
    static constexpr int32_t  kTotalRows   = kFixedRows + kDynRows; // 49,152 (768 tiles)
    static constexpr int32_t  kNumTiles64  = kTotalRows / 64;       // 768
    static constexpr uint16_t kInvalidSlot = 0xFFFFu;

    int32_t  vocab_size{0};
    int32_t  fixed_end{0};
    int32_t  static_dyn_end{0};
    int32_t  total_rows{0};

    std::array<int32_t, kTotalRows> slot_to_tok{};
    std::vector<uint64_t> seen_bits;
    std::vector<uint16_t> tok_to_slot;
    std::vector<int32_t>  prompt_dirty_slots;

    void init(int32_t V) {
        vocab_size = V;
        seen_bits.assign(static_cast<size_t>((V + 63) / 64), 0ull);
        tok_to_slot.assign(static_cast<size_t>(V), kInvalidSlot);
        prompt_dirty_slots.clear();
        prompt_dirty_slots.reserve(kDynRows);
        fixed_end = 0;
        static_dyn_end = 0;
        total_rows = 0;
    }

    [[nodiscard]] inline bool insert_unique(int32_t tok_id, bool is_prompt = false) noexcept {
        if (tok_id < 0 || tok_id >= vocab_size) return false;
        if (total_rows >= kTotalRows) return false;
        const uint64_t mask = 1ull << (tok_id & 63);
        uint64_t& word = seen_bits[static_cast<size_t>(tok_id >> 6)];
        if (word & mask) return false;
        word |= mask;
        const int32_t slot = total_rows++;
        slot_to_tok[static_cast<size_t>(slot)] = tok_id;
        tok_to_slot[static_cast<size_t>(tok_id)] = static_cast<uint16_t>(slot);
        if (is_prompt) prompt_dirty_slots.push_back(slot);
        return true;
    }

    [[nodiscard]] inline uint16_t find_slot(int32_t tok_id) const noexcept {
        if (tok_id < 0 || tok_id >= vocab_size) return kInvalidSlot;
        return tok_to_slot[static_cast<size_t>(tok_id)];
    }

    void reset_prompt_tokens() noexcept {
        for (int32_t slot : prompt_dirty_slots) {
            const int32_t tok = slot_to_tok[static_cast<size_t>(slot)];
            seen_bits[static_cast<size_t>(tok >> 6)] &= ~(1ull << (tok & 63));
            tok_to_slot[static_cast<size_t>(tok)] = kInvalidSlot;
        }
        prompt_dirty_slots.clear();
        total_rows = static_dyn_end;
    }

    void build_base(std::span<const int32_t> atem_ids = {},
                    std::span<const int32_t> jp_code_ids = {}) {
        const int32_t lim = std::min(kFixedRows, vocab_size);
        for (int32_t id = 0; id < lim; ++id) (void)insert_unique(id, false);
        fixed_end = total_rows;
        // Mandatory ATEM / chat-control tokens for Muse-Glimmer-1.5
        (void)insert_unique(76976, false);
        (void)insert_unique(140680, false);
        for (int32_t id = 200000; id <= 200031; ++id) (void)insert_unique(id, false);
        for (int32_t id : atem_ids)    (void)insert_unique(id, false);
        for (int32_t id : jp_code_ids) (void)insert_unique(id, false);
        static_dyn_end = total_rows;
    }

    void apply_prompt(std::span<const int32_t> prompt_ids) {
        reset_prompt_tokens();
        for (int32_t id : prompt_ids) (void)insert_unique(id, true);
    }
};

struct alignas(8) Df2Q6kTop2ShortlistArgs {
    uint64_t d_w_q6k_rep16;
    uint64_t d_x_f16;
    uint64_t d_slot_to_tok;
    uint64_t d_part_val;
    uint64_t d_part_idx;
    int32_t  M_slots;
    int32_t  V_shortlist;
    int32_t  K;
    int32_t  num_tiles;
    float    output_mult;
    int32_t  use_remap;
};
static_assert(sizeof(Df2Q6kTop2ShortlistArgs) == 64);

struct alignas(8) Df2Top2MergeArgs {
    uint64_t d_part_val;
    uint64_t d_part_idx;
    uint64_t d_top_val;
    uint64_t d_top_idx;
    int32_t  M_slots;
    int32_t  num_tiles;
    int32_t  out_k_stride;
    int32_t  pad0;
};
static_assert(sizeof(Df2Top2MergeArgs) == 48);

struct alignas(8) Df2ConvS0Vec4I8Args {
    uint64_t d_x_f32;
    uint64_t d_dyn_f32;
    uint64_t d_base_f32;
    uint64_t d_out_f16;
    uint64_t d_out_q8;
    uint64_t d_out_scale;
    int32_t  M;
    int32_t  H;
};
static_assert(sizeof(Df2ConvS0Vec4I8Args) == 56);

struct alignas(8) Df2ConvS1ResRmsNormI8Args {
    uint64_t d_x_f32;
    uint64_t d_dyn_f32;
    uint64_t d_base_f32;
    uint64_t d_res_f32;
    uint64_t d_w_next;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    uint64_t d_out_q8;
    uint64_t d_out_scale;
    int32_t  M;
    int32_t  H;
    float    eps;
    int32_t  pad0;
};
static_assert(sizeof(Df2ConvS1ResRmsNormI8Args) == 88);

struct alignas(8) Df2GemmWmmaQ4kI8Args {
    uint64_t d_w_q4k_rep16;
    uint64_t d_xq8;
    uint64_t d_xscale;
    uint64_t d_y_f32;
    int32_t  M;
    int32_t  N;
    int32_t  K;
    float    output_mult;
};
static_assert(sizeof(Df2GemmWmmaQ4kI8Args) == 48);

struct alignas(8) Df2GemmWmmaQ4kQkvI8Args {
    uint64_t d_wq, d_wk, d_wv;
    uint64_t d_xq8, d_xscale;
    uint64_t d_yq, d_yk, d_yv;
    int32_t  M, Nq, Nk, Nv, K;
    int32_t  pad0;
};
static_assert(sizeof(Df2GemmWmmaQ4kQkvI8Args) == 88);

struct alignas(8) Df2GemmWmmaQ4kFusedGuSiluI8Args {
    uint64_t d_w_gate, d_w_up;
    uint64_t d_xq8, d_xscale;
    uint64_t d_out_q8;
    uint64_t d_out_scale;
    uint64_t d_out_f16;
    int32_t  M, N, K;
    int32_t  pad0;
};
static_assert(sizeof(Df2GemmWmmaQ4kFusedGuSiluI8Args) == 72);

// ============================================================================
// Wave C: Hybrid HistoryCopy + Neural Draft Arbitrator (Zero Input-Name Branching)
// ============================================================================
enum class DraftMode : uint8_t {
    NeuralOnly  = 0,
    CopyOnly    = 1,
    HybridMerge = 2,
};

struct HistoryMatch {
    bool     found{false};
    uint32_t match_len{0};
    uint32_t avail_len{0};
    uint32_t common_len{0};
    uint32_t recency_dist{0};
    int32_t  block[16]{};

    // The sixteenth token is a bonus prediction beyond our proposal.
    [[nodiscard]] uint32_t confirmed_by(std::span<const int32_t> committed) const noexcept {
        const size_t n = std::min<size_t>(committed.size(), 15);
        return n >= 4 && n <= common_len && std::equal(committed.begin(), committed.begin() + n, block + 1)
            ? recency_dist : 0u;
    }
};

struct ArbitratorConfig {
    uint32_t min_match_len{4u};
    uint32_t max_match_len{32u};
    uint32_t max_copy_horizon{15u};
    int32_t  mask_token_id{201818};
    float    ema_alpha{0.20f};
    float    miscopy_penalty_tok{1.25f};
    uint32_t base_cooldown_rounds{2u};
    uint32_t max_cooldown_rounds{8u};
    uint32_t strong_copy_match_len{6u};
    float    min_agreement_rate{0.60f};
    float    ev_margin_for_skip{0.05f};
};

struct ArbitratorDecision {
    DraftMode    mode{DraftMode::NeuralOnly};
    HistoryMatch match{};
    uint32_t     graft_len{0};
    float        score{0.20f};
    float        decay{0.70f};
    float        est_copy_tok_per_ms{0.0f};
    float        est_neural_tok_per_ms{0.0f};
    bool         used_cooldown{false};
};

struct RoundOutcome {
    DraftMode mode{DraftMode::NeuralOnly};
    uint32_t  match_len{0};
    int32_t   accepted_len{1};
    uint32_t  confirmed_distance{0};
    int32_t   first_target_tok{0};
    int32_t   copy_next_tok{-1};
    int32_t   neural_next_tok{-1};
    double    draft_ms{0.0};
    double    verify_ms{0.0};
    double    commit_ms{0.0};
    bool      branch_hit{false};
};

struct ArbitratorStats {
    uint64_t total_rounds{0};
    uint64_t copy_only_rounds{0};
    uint64_t hybrid_rounds{0};
    uint64_t neural_only_rounds{0};
    uint64_t miscopy_rounds{0};
    uint64_t hybrid_copy_wins{0};
    uint64_t next_tok_agree_cnt{0};
    uint64_t next_tok_agree_total{0};
    uint64_t copy_hit_target_cnt{0};
    uint64_t copy_hit_target_total{0};
    uint64_t sum_match_len{0};
    uint64_t match_events{0};
    double   est_saved_draft_ms{0.0};
    float    ema_neural_accept{3.0f};
    float    ema_copy_accept{3.0f};
    float    ema_draft_ms{5.0f};
    float    ema_verify_ms{44.0f};
    float    ema_commit_ms{0.5f};
    uint32_t consec_miscopies{0};
    uint32_t cooldown_remaining{0};
};

// One link per committed token. Store one-based end positions so zero is
// an empty bucket and the match's successor starts at exactly 'end'.
class OnlineSuffixIndex {
    struct Entry { int32_t token; uint32_t prev; };
    std::vector<Entry> entries_;
    std::vector<uint32_t> heads_;

public:
    explicit OnlineSuffixIndex(size_t capacity = 0)
        : heads_(std::bit_ceil(std::clamp<size_t>(capacity, 1024, 65536))) {
        entries_.reserve(capacity);
    }

    void append(int32_t token) {
        entries_.push_back({token, 0});
        const auto n = static_cast<uint32_t>(entries_.size());
        if (n < 4u) return;
        uint32_t key = 0;
        for (uint32_t i = n - 4; i < n; ++i)
            key = (key ^ static_cast<uint32_t>(entries_[i].token)) * 16777619u;
        auto& head = heads_[(key ^ (key >> 16)) & (heads_.size() - 1u)];
        entries_.back().prev = head;
        head = n;
    }

    [[nodiscard]] HistoryMatch find(const ArbitratorConfig& cfg, uint32_t preferred = 0) const noexcept {
        HistoryMatch best{};
        const auto n = static_cast<uint32_t>(entries_.size());
        if (n < 5) return best;
        const uint32_t min_len = std::max(4u, cfg.min_match_len);
        // Recheck the last verified continuation even if a repeated phrase
        // has pushed it out of the bounded chain. Prefer it on equal length.
        auto consider = [&](uint32_t end) {
            uint32_t len = 0;
            while (len < std::min(end, cfg.max_match_len) &&
                   entries_[end - 1 - len].token == entries_[n - 1 - len].token) ++len;
            if (len < min_len || len < best.match_len) return;
            const uint32_t available = std::min({15u, cfg.max_copy_horizon, n - end});
            if (len > best.match_len) {
                best.match_len = len;
                best.recency_dist = n - end;
                best.avail_len = best.common_len = available;
            } else {
                // Even when a preferred distance wins a tie, do not speculate
                // past the first conflicting or unobserved successor.
                const uint32_t limit = std::min(best.common_len, available);
                uint32_t shared = 0;
                while (shared < limit && entries_[end + shared].token ==
                       entries_[n - best.recency_dist + shared].token) ++shared;
                best.common_len = shared;
            }
        };
        if (preferred && preferred < n) consider(n - preferred);
        uint32_t end = entries_.back().prev;
        // Identical boilerplate may hide a much longer match several hundred
        // records back. Cap traversal independent of the total context.
        constexpr unsigned kChainLimit = 512;
        for (unsigned hop = 0; end && hop < kChainLimit; ++hop) {
            consider(end);
            if (!best.common_len && best.match_len == cfg.max_match_len) break;
            end = entries_[end - 1].prev;
        }
        if (best.match_len == 0) return best;
        best.found = true;
        if (end) best.common_len = 0;
        best.block[0] = entries_.back().token;
        for (uint32_t i = 0; i < 15; ++i)
            best.block[i + 1] = i < best.avail_len
                ? entries_[n - best.recency_dist + i].token : cfg.mask_token_id;
        return best;
    }
};

class HybridDraftArbitrator {
public:
    explicit HybridDraftArbitrator(ArbitratorConfig cfg = {}) noexcept : cfg_(cfg) {}

    [[nodiscard]] ArbitratorDecision decide(const OnlineSuffixIndex& history) const noexcept {
        ArbitratorDecision dec{};
        dec.match = history.find(cfg_, confirmed_distance_);
        if (!dec.match.common_len) return dec;
        const bool strong = dec.match.match_len >= cfg_.strong_copy_match_len;
        const bool confirmed = dec.match.recency_dist == confirmed_distance_;
        dec.graft_len = dec.match.common_len;
        if (strong) {
            dec.score = 0.55f;
            dec.decay = 0.90f;
        }
        const float t_vc = std::max(0.1f, stats_.ema_verify_ms + stats_.ema_commit_ms);
        const float pen = (stats_.consec_miscopies > 0u)
            ? (cfg_.miscopy_penalty_tok * static_cast<float>(stats_.consec_miscopies))
            : 0.0f;
        dec.est_copy_tok_per_ms = std::max(1.0f, stats_.ema_copy_accept - pen) / t_vc;
        dec.est_neural_tok_per_ms = std::max(1.0f, stats_.ema_neural_accept) / (stats_.ema_draft_ms + t_vc);

        if (stats_.cooldown_remaining > 0u) {
            dec.used_cooldown = true;
            if (strong) dec.mode = DraftMode::HybridMerge;
            return dec;
        }

        const float agree_rate = (stats_.next_tok_agree_total > 0u)
            ? (static_cast<float>(stats_.next_tok_agree_cnt) / static_cast<float>(stats_.next_tok_agree_total))
            : 1.0f;

        // A winning graft supplies stronger local evidence than aggregate
        // draft agreement. Require a full block of matching history before
        // trusting it over the neural estimate, and always respect cooldown.
        const bool continuing = confirmed && dec.match.match_len >= 16u && dec.graft_len == 15u;
        const bool efficient = agree_rate >= cfg_.min_agreement_rate &&
            dec.est_copy_tok_per_ms >= dec.est_neural_tok_per_ms * (1.0f + cfg_.ev_margin_for_skip);
        if (strong && dec.graft_len == 15u &&
            (continuing || efficient)) {
            dec.mode = DraftMode::CopyOnly;
        } else {
            dec.mode = DraftMode::HybridMerge;
            // Protect productive neural paths. Where progress is low, a
            // resolved match can compete for depth without bypassing draft.
            if (dec.match.match_len >= 5u && (confirmed || stats_.ema_neural_accept <= 3.0f)) {
                dec.score = 0.75f;
                dec.decay = 0.95f;
            } else if (!strong) {
                dec.graft_len = std::min(dec.graft_len, dec.match.match_len);
            }
        }
        return dec;
    }

    [[nodiscard]] bool observe_agreement(const HistoryMatch& match, int32_t neural_next_tok) noexcept {
        if (!match.found || match.avail_len == 0u || neural_next_tok < 0) return false;
        ++stats_.next_tok_agree_total;
        const bool ok = (match.block[1] == neural_next_tok);
        if (ok) ++stats_.next_tok_agree_cnt;
        return ok;
    }

    void record_outcome(const RoundOutcome& out, bool followed_copy_branch = false) noexcept {
        const float a = cfg_.ema_alpha;
        confirmed_distance_ = out.confirmed_distance;
        ++stats_.total_rounds;
        if (out.match_len > 0u) {
            stats_.sum_match_len += out.match_len;
            ++stats_.match_events;
        }
        if (out.copy_next_tok >= 0) {
            ++stats_.copy_hit_target_total;
            if (out.copy_next_tok == out.first_target_tok) ++stats_.copy_hit_target_cnt;
        }
        if (out.verify_ms > 0.0) {
            stats_.ema_verify_ms += a * (static_cast<float>(out.verify_ms) - stats_.ema_verify_ms);
        }
        if (out.commit_ms > 0.0) {
            stats_.ema_commit_ms += a * (static_cast<float>(out.commit_ms) - stats_.ema_commit_ms);
        }

        if (out.mode == DraftMode::CopyOnly) {
            ++stats_.copy_only_rounds;
            stats_.est_saved_draft_ms += static_cast<double>(stats_.ema_draft_ms);
            stats_.ema_copy_accept += a * (static_cast<float>(out.accepted_len) - stats_.ema_copy_accept);
            if (out.accepted_len <= 1) {
                ++stats_.miscopy_rounds;
                ++stats_.consec_miscopies;
                const uint32_t shift = std::min(stats_.consec_miscopies - 1u, 2u);
                stats_.cooldown_remaining = std::min(cfg_.max_cooldown_rounds, cfg_.base_cooldown_rounds << shift);
                stats_.ema_copy_accept = std::max(1.0f, stats_.ema_copy_accept - cfg_.miscopy_penalty_tok);
            } else if (out.accepted_len >= 3) {
                stats_.consec_miscopies = 0u;
            }
        } else {
            if (out.mode == DraftMode::HybridMerge) {
                ++stats_.hybrid_rounds;
                if (followed_copy_branch) ++stats_.hybrid_copy_wins;
            } else {
                ++stats_.neural_only_rounds;
            }
            if (out.draft_ms > 0.0) {
                stats_.ema_draft_ms += a * (static_cast<float>(out.draft_ms) - stats_.ema_draft_ms);
            }
            stats_.ema_neural_accept += 0.125f * (static_cast<float>(out.accepted_len) - stats_.ema_neural_accept);
            if (stats_.cooldown_remaining > 0u) --stats_.cooldown_remaining;
        }
    }

    [[nodiscard]] const ArbitratorStats& stats() const noexcept { return stats_; }
    [[nodiscard]] float neural_accept_ema() const noexcept { return stats_.ema_neural_accept; }

private:
    ArbitratorConfig cfg_{};
    ArbitratorStats  stats_{};
    uint32_t confirmed_distance_{};
};

} // namespace strata::kfd

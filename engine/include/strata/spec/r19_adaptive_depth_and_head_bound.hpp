#pragma once
// R19 9-Pillar Core Primitives for RX 7800 XT (gfx1101)
//
// Zero static std::getenv, zero raw atoi(getenv), zero external dependencies.
// All new GPU/runtime paths remain default-OFF opt-in controlled by explicit
// configuration structs and verified by dispatch receipts.
//
// Contents:
//   1. ExactBlockNormHeadPruner (Track A, Delta-KLD = 0.0, Pillars #4 + #7)
//      Mathematically exact Cauchy-Schwarz block-level upper-bound pruning for
//      greedy argmax over the 248,320-row Target Output Head (417.18 MiB Q6_K).
//   2. RooflineAdaptiveSpecController (Track B opt-in, Pillars #4 + #8)
//      Online EWMA acceptance tracker + RX 7800 XT Roofline B(T)/E[commits(T)]
//      cost minimizer for dynamic speculative width T in {1, 2, 3, 4, 6}.
//   3. CrossRowExpertDedupPlanner (Track A, Pillars #1 + #7 + #8)
//      Exact cross-row routed MoE expert deduplication & async DMA batch
//      schedule planner for speculative windows T >= 2.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::spec::r19 {

// ============================================================================
// 1. Track A (Exact, Delta-KLD = 0.0): Exact Block-Norm Head Pruner
// ============================================================================
// For a normalized/unnormalized hidden state x (dim K) and vocabulary weight
// rows w_i (dim K), Cauchy-Schwarz guarantees:
//     dot(w_i, x) <= ||w_i||_2 * ||x||_2
// Partitioning V = 248,320 rows into blocks of B = 256 rows gives only 970
// FP32 block max-norms (3,880 bytes total — fits effortlessly in L0/L1/MALL).
// If block_max_norm[b] * (||x||_2 * safety_ulps) < current_best_logit, NO row
// in block b can possibly beat current_best_logit (even with FP32 rounding
// slack), so skipping block b produces the EXACT SAME greedy argmax token ID.
struct ExactHeadPruneStats {
    uint64_t blocks_total = 0;
    uint64_t blocks_evaluated = 0;
    uint64_t blocks_pruned = 0;
    int32_t winner_id = -1;
    float winner_logit = -std::numeric_limits<float>::infinity();
};

class ExactBlockNormHeadPruner {
public:
    static constexpr int32_t kDefaultBlockSize = 256;
    // Conservative FP32 rounding headroom so numerical ulp differences never
    // falsely prune a tied or near-tied winning block.
    static constexpr float kSafetyFactor = 1.0001f;

    ExactBlockNormHeadPruner() = default;

    void build_from_row_norms(const std::vector<float>& row_l2_norms,
                              int32_t block_size = kDefaultBlockSize) {
        block_size_ = (std::max)(int32_t{1}, block_size);
        if (row_l2_norms.size() > static_cast<size_t>((std::numeric_limits<int32_t>::max)())) {
            vocab_size_ = 0;
            block_max_norms_.clear();
            return;
        }
        vocab_size_ = static_cast<int32_t>(row_l2_norms.size());
        const int32_t num_blocks = (vocab_size_ == 0) ? 0 : ((vocab_size_ - 1) / block_size_ + 1);
        block_max_norms_.assign(static_cast<size_t>(num_blocks), 0.0f);
        for (int32_t b = 0; b < num_blocks; ++b) {
            const int32_t start = b * block_size_;
            const int32_t end = start + (std::min)(vocab_size_ - start, block_size_);
            float mx = 0.0f;
            for (int32_t i = start; i < end; ++i) {
                const float n = row_l2_norms[static_cast<size_t>(i)];
                if (!std::isfinite(n) || n < 0.0f) {
                    mx = std::numeric_limits<float>::infinity();
                    break;
                }
                if (n > mx) mx = n;
            }
            block_max_norms_[static_cast<size_t>(b)] = mx;
        }
    }

    // Exact greedy argmax over all vocab rows using an optional warm-start
    // candidate list (e.g., MTP draft IDs or previous top tokens) to raise
    // current_best_logit immediately before scanning remaining blocks.
    template <typename DotFn>
    ExactHeadPruneStats exact_greedy_argmax(
        float x_l2_norm,
        const std::vector<int32_t>& warm_candidates,
        DotFn&& eval_row_dot) const {
        ExactHeadPruneStats stats{};
        const int32_t num_blocks = static_cast<int32_t>(block_max_norms_.size());
        stats.blocks_total = static_cast<uint64_t>(num_blocks);

        // If ||x||_2 is non-finite, disable pruning to preserve exact fallback.
        const bool can_prune = std::isfinite(x_l2_norm) && x_l2_norm >= 0.0f;
        const float scaled_x_norm = can_prune ? (x_l2_norm * kSafetyFactor)
                                              : std::numeric_limits<float>::infinity();

        float best_val = -std::numeric_limits<float>::infinity();
        int32_t best_id = -1;

        // 1. Evaluate warm-start candidates first to tighten the lower bound.
        for (int32_t cid : warm_candidates) {
            if (cid < 0 || cid >= vocab_size_) continue;
            const float v = eval_row_dot(cid);
            if (std::isfinite(v) && (v > best_val || (v == best_val && (best_id < 0 || cid < best_id)))) {
                best_val = v;
                best_id = cid;
            }
        }

        // 2. Scan blocks; prune provably-dominated blocks.
        for (int32_t b = 0; b < num_blocks; ++b) {
            const float b_norm = block_max_norms_[static_cast<size_t>(b)];
            if (can_prune && best_id >= 0 && std::isfinite(b_norm)) {
                const float upper_bound = b_norm * scaled_x_norm;
                if (upper_bound < best_val) {
                    ++stats.blocks_pruned;
                    continue;
                }
            }
            ++stats.blocks_evaluated;
            const int32_t start = b * block_size_;
            const int32_t end = start + (std::min)(vocab_size_ - start, block_size_);
            for (int32_t i = start; i < end; ++i) {
                const float v = eval_row_dot(i);
                if (std::isfinite(v) && (v > best_val || (v == best_val && (best_id < 0 || i < best_id)))) {
                    best_val = v;
                    best_id = i;
                }
            }
        }

        stats.winner_id = best_id;
        stats.winner_logit = best_val;
        return stats;
    }

    int32_t num_blocks() const { return static_cast<int32_t>(block_max_norms_.size()); }
    size_t metadata_bytes() const { return block_max_norms_.size() * sizeof(float); }

private:
    int32_t vocab_size_ = 0;
    int32_t block_size_ = kDefaultBlockSize;
    std::vector<float> block_max_norms_;
};

// ============================================================================
// 2. Track B (Opt-in Algorithm Co-Design): Roofline Adaptive Spec Controller
// ============================================================================
struct AdaptiveSpecConfig {
    bool enabled = false;  // Default OFF (opt-in experimental arm)
    double common_bytes = 1845469184.0;          // Post-HC Q8 common projections
    double routed_single_row_bytes = 378404864.0; // 40L x top-8 routed experts
    double draft_step_bytes = 160144320.0;        // 95,324-vocab Q6_K draft head
    double ewma_decay = 0.20;
    double switch_hysteresis = 0.03;  // Require >=3% modeled savings to switch T
    int32_t min_rounds_between_switches = 4;
};

class RooflineAdaptiveSpecController {
public:
    static constexpr std::array<int32_t, 5> kCandidateWidths = {1, 2, 3, 4, 6};

    explicit RooflineAdaptiveSpecController(const AdaptiveSpecConfig& cfg = {})
        : cfg_(cfg), current_t_(3), ewma_alpha_(0.60), rounds_since_switch_(0) {
        cfg_.ewma_decay = std::isfinite(cfg_.ewma_decay) ? std::clamp(cfg_.ewma_decay, 0.0, 1.0) : 0.15;
        cfg_.switch_hysteresis =
            std::isfinite(cfg_.switch_hysteresis) ? std::clamp(cfg_.switch_hysteresis, 0.0, 0.99) : 0.02;
    }

    double modeled_bytes_per_commit(int32_t width_t, double alpha) const {
        const int32_t w = (std::max)(int32_t{1}, width_t);
        const double unique_mult = 32.0 * (1.0 - std::pow(31.0 / 32.0, static_cast<double>(w)));
        const double target_b = cfg_.common_bytes + cfg_.routed_single_row_bytes * unique_mult;
        const double draft_b = static_cast<double>(w - 1) * cfg_.draft_step_bytes;
        const double a = std::isfinite(alpha) ? std::clamp(alpha, 0.0, 0.9999) : 0.0;
        const double commits = (std::abs(1.0 - a) < 1e-9)
                                   ? static_cast<double>(w)
                                   : (1.0 - std::pow(a, static_cast<double>(w))) / (1.0 - a);
        return (target_b + draft_b) / (std::max)(1.0, commits);
    }

    int32_t recommend_width() const {
        if (!cfg_.enabled) return 3;
        return current_t_;
    }

    // Update EWMA acceptance rate from a completed speculative round:
    // proposed_drafts = T - 1, accepted_drafts in [0, proposed_drafts].
    void observe_round(int32_t proposed_drafts, int32_t accepted_drafts) {
        if (!cfg_.enabled) return;
        if (proposed_drafts > 0) {
            const int32_t accepted = std::clamp(accepted_drafts, 0, proposed_drafts);
            const int32_t tested = (std::min)(accepted + 1, proposed_drafts);
            const double round_alpha = static_cast<double>(accepted) / static_cast<double>(tested);
            ewma_alpha_ = (1.0 - cfg_.ewma_decay) * ewma_alpha_ + cfg_.ewma_decay * round_alpha;
        }
        ++rounds_since_switch_;
        if (rounds_since_switch_ < cfg_.min_rounds_between_switches) return;

        const double cur_cost = modeled_bytes_per_commit(current_t_, ewma_alpha_);
        int32_t best_t = current_t_;
        double best_cost = cur_cost;
        for (int32_t t : kCandidateWidths) {
            const double cost = modeled_bytes_per_commit(t, ewma_alpha_);
            if (cost < best_cost) {
                best_cost = cost;
                best_t = t;
            }
        }
        if (best_t != current_t_ && best_cost <= cur_cost * (1.0 - cfg_.switch_hysteresis)) {
            current_t_ = best_t;
            rounds_since_switch_ = 0;
        }
    }

    double ewma_alpha() const { return ewma_alpha_; }

private:
    AdaptiveSpecConfig cfg_;
    int32_t current_t_;
    double ewma_alpha_;
    int32_t rounds_since_switch_;
};

// ============================================================================
// 3. Track A (Exact, Pillars #1 + #7 + #8): Cross-Row MoE Expert Dedup Planner
// ============================================================================
struct ExpertDedupPlan {
    // Unique expert IDs sorted ascending (for coalesced async DMA & MALL reuse)
    std::vector<int32_t> unique_experts;
    // For each (row * top_k + k), index into unique_experts
    std::vector<int32_t> row_slot_to_unique_idx;
    int32_t total_raw_slots = 0;
    int32_t unique_count = 0;
    double dedup_savings_ratio = 0.0;
};

class CrossRowExpertDedupPlanner {
public:
    static ExpertDedupPlan build_plan(const std::vector<int32_t>& routed_ids,
                                      int32_t num_rows,
                                      int32_t top_k) {
        ExpertDedupPlan plan{};
        if (num_rows <= 0 || top_k <= 0) {
            return plan;
        }
        const size_t n = static_cast<size_t>(num_rows);
        const size_t k = static_cast<size_t>(top_k);
        if (n > routed_ids.size() / k || n > static_cast<size_t>((std::numeric_limits<int32_t>::max)()) / k) {
            return plan;
        }
        const int32_t total = static_cast<int32_t>(n * k);
        plan.total_raw_slots = total;

        plan.unique_experts.assign(routed_ids.begin(), routed_ids.begin() + total);
        std::sort(plan.unique_experts.begin(), plan.unique_experts.end());
        plan.unique_experts.erase(
            std::unique(plan.unique_experts.begin(), plan.unique_experts.end()),
            plan.unique_experts.end());
        plan.unique_count = static_cast<int32_t>(plan.unique_experts.size());

        plan.row_slot_to_unique_idx.resize(static_cast<size_t>(total));
        for (int32_t i = 0; i < total; ++i) {
            const auto it = std::lower_bound(
                plan.unique_experts.begin(), plan.unique_experts.end(), routed_ids[static_cast<size_t>(i)]);
            plan.row_slot_to_unique_idx[static_cast<size_t>(i)] =
                static_cast<int32_t>(it - plan.unique_experts.begin());
        }
        plan.dedup_savings_ratio = 1.0 - (static_cast<double>(plan.unique_count) / static_cast<double>(total));
        return plan;
    }
};

}  // namespace strata::spec::r19

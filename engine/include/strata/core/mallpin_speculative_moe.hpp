// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// MallPin-MoE: Infinity-Cache-Pinned Speculative MoE Co-Activation Router.
// Dynamic env toggle STRATA_MALLPIN_SPEC_MOE (default OFF).
#pragma once

#include "sota_common_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::core {

#ifndef STRATA_CORE_KRX7800XT_MALL_TOTAL_BYTES_DEFINED
#define STRATA_CORE_KRX7800XT_MALL_TOTAL_BYTES_DEFINED
inline constexpr uint64_t kRx7800XtMallTotalBytes    = sota_common::kRx7800XtMallBytes;
#endif
inline constexpr uint64_t kDefaultMallPinBudgetBytes = sota_common::kRx7800XtMallSafePinBytes;
inline constexpr uint64_t kDefaultMoeExpertBytes     = 6ULL * 1024ULL * 1024ULL;

inline uint64_t mallpin_saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    return sota_common::saturating_add_u64(a, b);
}

inline bool mallpin_spec_moe_enabled() noexcept {
    return sota_common::env_flag_enabled("STRATA_MALLPIN_SPEC_MOE");
}

enum class MallPinExecTarget : uint8_t {
    Rx7800XtMallPinned = 0,
    Rx7800XtDirectVram = 1,
    Rtx3060Sm86Spill   = 2,
    Zen5Avx512Spill    = 3,
};

struct SpeculativeDraftNode {
    uint32_t node_id = 0U;
    int32_t parent_id = -1;
    uint32_t depth = 0U;
    std::vector<uint32_t> expert_ids;
    std::vector<float> expert_weights;
};

struct MallPinConfig {
    uint64_t mall_pin_budget_bytes       = kDefaultMallPinBudgetBytes;
    uint64_t default_expert_bytes        = kDefaultMoeExpertBytes;
    bool enable_rtx3060_spillover        = false;
    bool enable_zen5_cpu_spillover       = false;
    uint64_t rtx3060_spill_budget_bytes  = 256ULL * 1024ULL * 1024ULL;
    uint64_t zen5_cpu_spill_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    uint32_t cold_tail_max_freq          = 1U;
    bool prefer_rtx3060_over_zen5        = true;
    bool respect_tree_depth_tiebreak     = true;
};

struct MallPinSpillAssignment {
    uint32_t expert_id       = 0U;
    uint32_t node_id         = 0U;
    uint64_t expert_bytes    = 0ULL;
    MallPinExecTarget target = MallPinExecTarget::Rx7800XtMallPinned;
};

struct MallPinMicroBatch {
    uint32_t microbatch_index = 0U;
    std::vector<uint32_t> node_ids;
    std::vector<uint32_t> mall_pinned_experts;
    std::vector<uint32_t> direct_vram_experts;
    uint64_t mall_pinned_bytes  = 0ULL;
    uint64_t direct_vram_bytes  = 0ULL;
    uint64_t expert_invocations = 0ULL;
    uint64_t unique_vram_loads  = 0ULL;
    double mean_jaccard_overlap = 0.0;
};

struct MallPinPlanStats {
    uint64_t total_nodes                  = 0ULL;
    uint64_t total_expert_invocations     = 0ULL;
    uint64_t unique_vram_loads            = 0ULL;
    uint64_t naive_vram_load_bytes        = 0ULL;
    uint64_t rx7800xt_vram_load_bytes     = 0ULL;
    uint64_t rtx3060_spill_bytes          = 0ULL;
    uint64_t zen5_cpu_spill_bytes         = 0ULL;
    uint64_t total_vram_load_bytes        = 0ULL;
    uint64_t saved_vram_bandwidth_bytes   = 0ULL;
    uint64_t saved_total_bandwidth_bytes  = 0ULL;
    uint64_t max_microbatch_mall_bytes    = 0ULL;
    uint64_t oversized_fallback_count     = 0ULL;
    uint64_t rtx3060_spilled_experts      = 0ULL;
    uint64_t zen5_spilled_experts         = 0ULL;
    uint64_t duplicate_expert_ids_removed = 0ULL;
    double mall_weight_reuse_ratio        = 0.0;
    double rx7800xt_invocation_ratio      = 0.0;
};

struct MallPinExecutionPlan {
    std::vector<MallPinMicroBatch> micro_batches;
    std::vector<MallPinSpillAssignment> cold_tail_spills;
    std::unordered_map<uint32_t, MallPinExecTarget> expert_target_map;
    MallPinPlanStats stats{};
};

class MallPinSpeculativeMoePlanner {
public:
    explicit MallPinSpeculativeMoePlanner(MallPinConfig config = {}) noexcept : config_(config) {}

    [[nodiscard]] const MallPinConfig& config() const noexcept { return config_; }
    void set_config(const MallPinConfig& config) noexcept { config_ = config; }

    [[nodiscard]] MallPinExecutionPlan plan(const std::vector<SpeculativeDraftNode>& nodes) const {
        static const std::unordered_map<uint32_t, uint64_t> kEmptyOverrides;
        return plan(nodes, kEmptyOverrides);
    }

    [[nodiscard]] MallPinExecutionPlan plan(
        const std::vector<SpeculativeDraftNode>& nodes,
        const std::unordered_map<uint32_t, uint64_t>& expert_size_overrides) const {
        using sota_common::saturating_add_u64;
        MallPinExecutionPlan result{};
        result.stats.total_nodes = static_cast<uint64_t>(nodes.size());
        if (nodes.empty()) return result;

        auto size_of = [&](uint32_t eid) -> uint64_t {
            const auto it = expert_size_overrides.find(eid);
            return (it != expert_size_overrides.end()) ? it->second : config_.default_expert_bytes;
        };

        struct CleanNode {
            uint32_t node_id = 0U, depth = 0U;
            std::vector<uint32_t> unique_experts, mall_candidates, direct_fallbacks;
        };
        std::vector<CleanNode> clean_nodes;
        clean_nodes.reserve(nodes.size());
        std::unordered_map<uint32_t, uint32_t> expert_freq, expert_last_node;
        std::unordered_map<uint32_t, float> expert_max_weight;

        for (const auto& node : nodes) {
            CleanNode cn{node.node_id, node.depth, {}, {}, {}};
            std::unordered_set<uint32_t> seen;
            seen.reserve(node.expert_ids.size());
            for (size_t idx = 0; idx < node.expert_ids.size(); ++idx) {
                const uint32_t eid = node.expert_ids[idx];
                if (!seen.insert(eid).second) { ++result.stats.duplicate_expert_ids_removed; continue; }
                cn.unique_experts.push_back(eid);
                ++expert_freq[eid];
                expert_last_node[eid] = node.node_id;

                float w = 0.0f;
                if (idx < node.expert_weights.size()) {
                    const float raw_w = sota_common::sanitize_finite_f32(node.expert_weights[idx], 0.0f);
                    if (raw_w > 0.0f) w = raw_w;
                }
                auto wit = expert_max_weight.find(eid);
                if (wit == expert_max_weight.end() || w > wit->second) expert_max_weight[eid] = w;

                result.stats.total_expert_invocations = saturating_add_u64(result.stats.total_expert_invocations, 1ULL);
                result.stats.naive_vram_load_bytes = saturating_add_u64(result.stats.naive_vram_load_bytes, size_of(eid));
            }
            std::sort(cn.unique_experts.begin(), cn.unique_experts.end());
            clean_nodes.push_back(std::move(cn));
        }

        uint64_t total_unique_mall_bytes = 0ULL;
        std::unordered_set<uint32_t> oversized_experts;
        bool total_mall_saturated = false;
        for (const auto& [eid, freq] : expert_freq) {
            (void)freq;
            const uint64_t ebytes = size_of(eid);
            if (ebytes > config_.mall_pin_budget_bytes) {
                oversized_experts.insert(eid);
                result.expert_target_map[eid] = MallPinExecTarget::Rx7800XtDirectVram;
            } else {
                if (total_unique_mall_bytes > (std::numeric_limits<uint64_t>::max)() - ebytes) {
                    total_mall_saturated = true;
                }
                total_unique_mall_bytes = saturating_add_u64(total_unique_mall_bytes, ebytes);
            }
        }

        // Heterogeneous cold-tail spillover
        std::unordered_set<uint32_t> spilled_experts;
        if ((config_.enable_rtx3060_spillover || config_.enable_zen5_cpu_spillover) &&
            total_unique_mall_bytes > config_.mall_pin_budget_bytes) {
            struct ColdCandidate { uint32_t eid; uint32_t freq; uint64_t bytes; float weight; };
            std::vector<ColdCandidate> cold;
            for (const auto& [eid, freq] : expert_freq) {
                const uint64_t ebytes = size_of(eid);
                if (ebytes > 0ULL && freq <= config_.cold_tail_max_freq && !oversized_experts.count(eid)) {
                    cold.push_back({eid, freq, ebytes, expert_max_weight[eid]});
                }
            }
            std::sort(cold.begin(), cold.end(), [](const ColdCandidate& a, const ColdCandidate& b) {
                if (a.freq != b.freq) return a.freq < b.freq;
                if (a.bytes != b.bytes) return a.bytes > b.bytes;
                if (a.weight != b.weight) return a.weight < b.weight;
                return a.eid < b.eid;
            });

            uint64_t rem_mall = total_unique_mall_bytes, rtx_used = 0ULL, zen_used = 0ULL;
            auto try_rtx = [&](uint64_t b) {
                if (!config_.enable_rtx3060_spillover || b > config_.rtx3060_spill_budget_bytes ||
                    rtx_used > config_.rtx3060_spill_budget_bytes - b) return false;
                rtx_used += b; return true;
            };
            auto try_zen = [&](uint64_t b) {
                if (!config_.enable_zen5_cpu_spillover || b > config_.zen5_cpu_spill_budget_bytes ||
                    zen_used > config_.zen5_cpu_spill_budget_bytes - b) return false;
                zen_used += b; return true;
            };

            for (const auto& c : cold) {
                if (!total_mall_saturated && rem_mall <= config_.mall_pin_budget_bytes) break;
                MallPinExecTarget chosen = MallPinExecTarget::Rx7800XtMallPinned;
                bool assigned = false;
                if (config_.prefer_rtx3060_over_zen5) {
                    if (try_rtx(c.bytes)) { chosen = MallPinExecTarget::Rtx3060Sm86Spill; assigned = true; }
                    else if (try_zen(c.bytes)) { chosen = MallPinExecTarget::Zen5Avx512Spill; assigned = true; }
                } else {
                    if (try_zen(c.bytes)) { chosen = MallPinExecTarget::Zen5Avx512Spill; assigned = true; }
                    else if (try_rtx(c.bytes)) { chosen = MallPinExecTarget::Rtx3060Sm86Spill; assigned = true; }
                }
                if (!assigned) continue;

                spilled_experts.insert(c.eid);
                result.expert_target_map[c.eid] = chosen;
                result.cold_tail_spills.push_back({c.eid, expert_last_node[c.eid], c.bytes, chosen});
                if (chosen == MallPinExecTarget::Rtx3060Sm86Spill) {
                    ++result.stats.rtx3060_spilled_experts;
                    result.stats.rtx3060_spill_bytes = saturating_add_u64(result.stats.rtx3060_spill_bytes, c.bytes);
                } else {
                    ++result.stats.zen5_spilled_experts;
                    result.stats.zen5_cpu_spill_bytes = saturating_add_u64(result.stats.zen5_cpu_spill_bytes, c.bytes);
                }
                result.stats.unique_vram_loads = saturating_add_u64(result.stats.unique_vram_loads, 1ULL);
                if (!total_mall_saturated) {
                    rem_mall = (rem_mall >= c.bytes) ? (rem_mall - c.bytes) : 0ULL;
                }
            }
        }

        for (auto& cn : clean_nodes) {
            for (uint32_t eid : cn.unique_experts) {
                if (spilled_experts.count(eid)) continue;
                if (oversized_experts.count(eid)) {
                    cn.direct_fallbacks.push_back(eid);
                } else {
                    cn.mall_candidates.push_back(eid);
                    result.expert_target_map.try_emplace(eid, MallPinExecTarget::Rx7800XtMallPinned);
                }
            }
        }

        // Jaccard co-activation clustering & MALL-bounded micro-batching
        std::vector<uint8_t> scheduled(clean_nodes.size(), 0U);
        size_t remaining_count = clean_nodes.size();

        auto compute_jaccard = [](const std::unordered_set<uint32_t>& ws,
                                  const std::vector<uint32_t>& ex, size_t& out_inter) -> double {
            if (ws.empty() && ex.empty()) { out_inter = 0U; return 1.0; }
            size_t inter = 0U;
            for (uint32_t eid : ex) if (ws.count(eid)) ++inter;
            out_inter = inter;
            const size_t uni = ws.size() + ex.size() - inter;
            return (uni > 0U) ? (static_cast<double>(inter) / static_cast<double>(uni)) : 0.0;
        };
        auto compute_delta = [&](const std::unordered_set<uint32_t>& ws, const std::vector<uint32_t>& ex) {
            uint64_t d = 0ULL;
            for (uint32_t eid : ex) if (!ws.count(eid)) d = saturating_add_u64(d, size_of(eid));
            return d;
        };

        std::unordered_set<uint32_t> ever_mall_pinned, ever_direct_vram;
        uint32_t batch_idx = 0U;
        while (remaining_count > 0U) {
            size_t seed_idx = clean_nodes.size();
            uint64_t best_hotness = 0ULL;
            for (size_t i = 0; i < clean_nodes.size(); ++i) {
                if (scheduled[i]) continue;
                uint64_t hotness = 0ULL;
                for (uint32_t eid : clean_nodes[i].mall_candidates) {
                    hotness = saturating_add_u64(hotness, static_cast<uint64_t>(expert_freq[eid]));
                }
                bool better = (seed_idx == clean_nodes.size());
                if (!better) {
                    if (hotness != best_hotness) better = hotness > best_hotness;
                    else if (config_.respect_tree_depth_tiebreak && clean_nodes[i].depth != clean_nodes[seed_idx].depth)
                        better = clean_nodes[i].depth < clean_nodes[seed_idx].depth;
                    else better = clean_nodes[i].node_id < clean_nodes[seed_idx].node_id;
                }
                if (better) { seed_idx = i; best_hotness = hotness; }
            }

            MallPinMicroBatch batch{};
            batch.microbatch_index = batch_idx++;
            std::unordered_set<uint32_t> working_set, batch_direct_set;
            uint64_t working_bytes = 0ULL;

            auto admit_node = [&](size_t idx) {
                scheduled[idx] = 1U;
                --remaining_count;
                const auto& cn = clean_nodes[idx];
                batch.node_ids.push_back(cn.node_id);

                for (uint32_t eid : cn.direct_fallbacks) {
                    batch_direct_set.insert(eid);
                    batch.direct_vram_bytes = saturating_add_u64(batch.direct_vram_bytes, size_of(eid));
                    batch.expert_invocations = saturating_add_u64(batch.expert_invocations, 1ULL);
                    batch.unique_vram_loads = saturating_add_u64(batch.unique_vram_loads, 1ULL);
                    ++result.stats.oversized_fallback_count;
                }

                std::vector<uint32_t> ordered = cn.mall_candidates;
                std::sort(ordered.begin(), ordered.end(), [&](uint32_t a, uint32_t b) {
                    return (expert_freq[a] != expert_freq[b]) ? (expert_freq[a] > expert_freq[b]) : (a < b);
                });
                for (uint32_t eid : ordered) {
                    batch.expert_invocations = saturating_add_u64(batch.expert_invocations, 1ULL);
                    if (working_set.count(eid)) continue;
                    const uint64_t ebytes = size_of(eid);
                    if (ebytes <= config_.mall_pin_budget_bytes && working_bytes <= config_.mall_pin_budget_bytes - ebytes) {
                        working_set.insert(eid);
                        working_bytes += ebytes;
                    } else {
                        batch_direct_set.insert(eid);
                        batch.direct_vram_bytes = saturating_add_u64(batch.direct_vram_bytes, ebytes);
                        batch.unique_vram_loads = saturating_add_u64(batch.unique_vram_loads, 1ULL);
                        ++result.stats.oversized_fallback_count;
                    }
                }
            };

            admit_node(seed_idx);

            double jaccard_sum = 0.0;
            uint64_t jaccard_count = 0ULL;
            while (remaining_count > 0U) {
                size_t best_idx = clean_nodes.size(), best_inter = 0U;
                double best_jaccard = -1.0;
                uint64_t best_delta = (std::numeric_limits<uint64_t>::max)();

                for (size_t i = 0; i < clean_nodes.size(); ++i) {
                    if (scheduled[i]) continue;
                    const uint64_t delta = compute_delta(working_set, clean_nodes[i].mall_candidates);
                    if (delta > config_.mall_pin_budget_bytes || working_bytes > config_.mall_pin_budget_bytes - delta) continue;
                    size_t inter = 0U;
                    const double jac = compute_jaccard(working_set, clean_nodes[i].mall_candidates, inter);
                    bool better = (best_idx == clean_nodes.size());
                    if (!better) {
                        if (jac != best_jaccard) better = jac > best_jaccard;
                        else if (delta != best_delta) better = delta < best_delta;
                        else if (inter != best_inter) better = inter > best_inter;
                        else if (config_.respect_tree_depth_tiebreak && clean_nodes[i].depth != clean_nodes[best_idx].depth)
                            better = clean_nodes[i].depth < clean_nodes[best_idx].depth;
                        else better = clean_nodes[i].node_id < clean_nodes[best_idx].node_id;
                    }
                    if (better) { best_idx = i; best_jaccard = jac; best_delta = delta; best_inter = inter; }
                }
                if (best_idx == clean_nodes.size()) break;
                jaccard_sum += best_jaccard;
                ++jaccard_count;
                admit_node(best_idx);
            }

            ever_mall_pinned.insert(working_set.begin(), working_set.end());
            ever_direct_vram.insert(batch_direct_set.begin(), batch_direct_set.end());
            batch.mall_pinned_experts.assign(working_set.begin(), working_set.end());
            std::sort(batch.mall_pinned_experts.begin(), batch.mall_pinned_experts.end());
            batch.direct_vram_experts.assign(batch_direct_set.begin(), batch_direct_set.end());
            std::sort(batch.direct_vram_experts.begin(), batch.direct_vram_experts.end());
            batch.mall_pinned_bytes = working_bytes;
            batch.unique_vram_loads = saturating_add_u64(batch.unique_vram_loads, static_cast<uint64_t>(batch.mall_pinned_experts.size()));
            batch.mean_jaccard_overlap = (jaccard_count > 0ULL) ? (jaccard_sum / static_cast<double>(jaccard_count)) : 1.0;

            result.stats.rx7800xt_vram_load_bytes = saturating_add_u64(
                result.stats.rx7800xt_vram_load_bytes, saturating_add_u64(batch.mall_pinned_bytes, batch.direct_vram_bytes));
            result.stats.unique_vram_loads = saturating_add_u64(result.stats.unique_vram_loads, batch.unique_vram_loads);
            result.stats.max_microbatch_mall_bytes = (std::max)(result.stats.max_microbatch_mall_bytes, batch.mall_pinned_bytes);
            result.micro_batches.push_back(std::move(batch));
        }

        for (uint32_t eid : ever_direct_vram) {
            if (!ever_mall_pinned.count(eid)) result.expert_target_map[eid] = MallPinExecTarget::Rx7800XtDirectVram;
        }

        result.stats.total_vram_load_bytes = saturating_add_u64(
            result.stats.rx7800xt_vram_load_bytes,
            saturating_add_u64(result.stats.rtx3060_spill_bytes, result.stats.zen5_cpu_spill_bytes));
        result.stats.saved_vram_bandwidth_bytes =
            (result.stats.naive_vram_load_bytes > result.stats.rx7800xt_vram_load_bytes)
                ? (result.stats.naive_vram_load_bytes - result.stats.rx7800xt_vram_load_bytes) : 0ULL;
        result.stats.saved_total_bandwidth_bytes =
            (result.stats.naive_vram_load_bytes > result.stats.total_vram_load_bytes)
                ? (result.stats.naive_vram_load_bytes - result.stats.total_vram_load_bytes) : 0ULL;
        if (result.stats.unique_vram_loads > 0ULL) {
            result.stats.mall_weight_reuse_ratio =
                static_cast<double>(result.stats.total_expert_invocations) / static_cast<double>(result.stats.unique_vram_loads);
        }
        if (result.stats.total_expert_invocations > 0ULL) {
            uint64_t rx_inv = 0ULL;
            for (const auto& mb : result.micro_batches) rx_inv = saturating_add_u64(rx_inv, mb.expert_invocations);
            result.stats.rx7800xt_invocation_ratio =
                static_cast<double>(rx_inv) / static_cast<double>(result.stats.total_expert_invocations);
        }
        return result;
    }

private:
    MallPinConfig config_{};
};

}  // namespace strata::core

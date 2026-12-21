// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Unified Speculative Decoding Dispatch Header (Track 2 — Strata 0.2.36 + Swift/RDNA3).
//
// Aggregates all 3 Strata 0.2.36 speculative optimization headers:
//   - strata_0236_dual_suffix_drafter.hpp (DualOrderSuffixDrafter n=3 + LONG_ORDER=8 + propose_after)
//   - strata_0236_partial_mtp_budget.hpp  (plan_partial_mtp_for_vram, select_prior_sorted_hot_experts,
//                                          PingPongGraphDepthPlan depth 1..7)
//   - strata_0236_spec_policy.hpp         (ConfidenceCalibrator8Bin, RenewalRewardDraftGate,
//                                          should_skip_spec_rollback, spec_allow_cpu_experts)
//
// Together with all 4 active engine/src/spec/ headers (collision-free):
//   - hybrid_ngram_ctrl.hpp
//   - shared_ngram8_cache.hpp
//   - swift_df2_overlap_w3_gfx1101.hpp
//   - swift_rdna3_asm_head2bit_w6_gfx1101.hpp
//
// Header-only C++20; zero edits to engine/include/strata/ or engine/src/mix/.
#pragma once

#include <cstdint>
#include <string>

// --- Strata 0.2.36 speculative decoding optimization headers ---
#include "strata_0236_dual_suffix_drafter.hpp"
#include "strata_0236_partial_mtp_budget.hpp"
#include "strata_0236_spec_policy.hpp"

// --- Active engine/src/spec/ headers ---
#include "hybrid_ngram_ctrl.hpp"
#include "shared_ngram8_cache.hpp"
#include "swift_df2_overlap_w3_gfx1101.hpp"
#include "swift_rdna3_asm_head2bit_w6_gfx1101.hpp"

namespace strata::spec::unified_dispatch {

enum SpecModuleBit : uint32_t {
    kDualSuffixDrafter     = 0,
    kPartialMtpBudget      = 1,
    kSpec0236Policy        = 2,
    kHybridNgramCtrl       = 3,
    kSharedNgram8Cache     = 4,
    kSwiftDf2OverlapW3     = 5,
    kSwiftHead2BitAsmW6    = 6,
};

inline constexpr uint32_t kSpecModuleCount = 7u;
inline constexpr uint32_t kStrata0236Mask =
    (1u << kDualSuffixDrafter) |
    (1u << kPartialMtpBudget) |
    (1u << kSpec0236Policy);
inline constexpr uint32_t kAllSpecModulesMask = (1u << kSpecModuleCount) - 1u;

/// Bitmask of currently wired/active speculative modules.
/// The 3 Strata 0.2.36 modules are always compiled-in and available;
/// the remaining 4 reflect their runtime environment gates.
inline uint32_t active_module_mask() noexcept {
    uint32_t mask = kStrata0236Mask;
    if (HybridNgramControl::enabled()) {
        mask |= (1u << kHybridNgramCtrl);
    }
    if (SharedNgram8Cache::enabled()) {
        mask |= (1u << kSharedNgram8Cache);
    }
    if (swift_df2_overlap_w3_enabled()) {
        mask |= (1u << kSwiftDf2OverlapW3);
    }
    if (swift_w6::swift_asm_head2bit_w6_enabled()) {
        mask |= (1u << kSwiftHead2BitAsmW6);
    }
    return mask;
}

/// Human-readable one-line summary of the unified speculative dispatch state.
inline std::string dispatch_summary() {
    const uint32_t mask = active_module_mask();
    std::string out = "swift_spec_unified_dispatch active=0x";
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back(kHex[(mask >> 4) & 0xfu]);
    out.push_back(kHex[mask & 0xfu]);
    out += " (0.2.36=dual_suffix+partial_mtp+spec_policy";
    if (mask & (1u << kHybridNgramCtrl)) out += ",hybrid_ngram";
    if (mask & (1u << kSharedNgram8Cache)) out += ",shared_ngram8";
    if (mask & (1u << kSwiftDf2OverlapW3)) out += ",df2_overlap_w3";
    if (mask & (1u << kSwiftHead2BitAsmW6)) out += ",head2bit_w6";
    out += ")";
    return out;
}

/// Unified runtime context combining the 3 Strata 0.2.36 speculative components.
struct Spec0236Context {
    DualOrderSuffixDrafter dual_suffix;
    ConfidenceCalibrator8Bin calibrator;
    RenewalRewardDraftGate gate;
    PartialMtpConfig mtp_budget{};
    PingPongGraphDepthPlan graph_plan{};

    /// Initialize Partial-MTP VRAM budget and ping-pong hipGraph depth plan.
    void init_for_vram(uint64_t total_vram_bytes,
                       uint32_t requested_depth,
                       bool use_anchor_reuse = false,
                       uint32_t total_mtp_experts = kDefaultTotalMtpExperts,
                       uint64_t bytes_per_expert = kDefaultMtpExpertBytes) noexcept {
        mtp_budget = plan_partial_mtp_for_vram(total_vram_bytes, total_mtp_experts, bytes_per_expert);
        graph_plan = PingPongGraphDepthPlan::build(requested_depth, use_anchor_reuse);
    }

    /// Evaluate adaptive CPU-expert speculative policy using STRATA_SPEC_CPU override if set.
    static bool allow_cpu_experts(float gpu_expert_coverage,
                                  bool cpu_experts_active,
                                  int env_override = spec_cpu_env_override()) noexcept {
        return spec_allow_cpu_experts(gpu_expert_coverage, cpu_experts_active, env_override);
    }

    /// Skip redundant KV/recurrent-state rollback on full-accept rounds.
    static constexpr bool should_skip_rollback(uint32_t accepted_draft_tokens,
                                               uint32_t proposed_draft_tokens) noexcept {
        return should_skip_spec_rollback(accepted_draft_tokens, proposed_draft_tokens);
    }
};

}  // namespace strata::spec::unified_dispatch

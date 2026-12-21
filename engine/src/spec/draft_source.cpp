// src/spec/draft_source.cpp - see include/strata/spec/draft_source.hpp.
// Zen 5 optimized: zero per-call heap allocations (256-entry L1D stack scratch + monotonic thread_local fallback).
#include "strata/spec/draft_source.hpp"
#include "strata/spec/sam_drafter.hpp"
#include "swift_spec_unified_dispatch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

namespace strata::spec {

std::vector<std::unique_ptr<DraftSource>>& extra_draft_sources() {
    static std::vector<std::unique_ptr<DraftSource>> sources;
    return sources;
}

int propose_from_sources(DraftSource& own, const int32_t* tail, int n_tail, int n_pending, int max_k, int min_match,
                         int32_t* out, int* match, int* source) {
    if (match) *match = 0;
    if (source) *source = -1;
    if (max_k <= 0 || !out) [[unlikely]] return 0;

    const int safe_tail = (tail && n_tail > 0) ? n_tail : 0;
    const int safe_pending = std::clamp(n_pending, 0, safe_tail);
    const int32_t* const safe_tail_ptr = safe_tail > 0 ? tail : nullptr;

    const int eff_min_match = (std::max)(min_match, 1);
    int best = 0;
    int best_match = 0;
    int best_source = -1;

    // Fast path: write `own` directly into `out` (zero scratch allocation and zero copy).
    {
        int m = 0;
        const int k = own.propose(safe_tail_ptr, safe_tail, safe_pending, max_k, out, &m);
        if (k > 0 && m >= eff_min_match && m > best_match) {
            best = (std::min)(k, max_k);
            best_match = m;
            best_source = 0;
        }
    }

    auto& extras = extra_draft_sources();
    if (!extras.empty()) [[unlikely]] {
        constexpr int kStackCap = 256;
        int32_t stack_buf[kStackCap];
        int32_t* scratch = stack_buf;
        if (max_k > kStackCap) [[unlikely]] {
            thread_local std::vector<int32_t> tls_scratch;
            if (tls_scratch.size() < static_cast<size_t>(max_k)) {
                tls_scratch.resize(static_cast<size_t>(max_k));
            }
            scratch = tls_scratch.data();
        }
        int index = 1;
        for (auto& s : extras) {
            if (!s) continue;
            int m = 0;
            const int k = s->propose(safe_tail_ptr, safe_tail, safe_pending, max_k, scratch, &m);
            const int cur_idx = index++;
            if (k <= 0 || m < eff_min_match || m <= best_match) continue;
            best = (std::min)(k, max_k);
            if (best > 0) std::memcpy(out, scratch, static_cast<size_t>(best) * sizeof(int32_t));
            best_match = m;
            best_source = cur_idx;
        }
    }

    if (match) *match = best_match;
    if (source) *source = best_source;
    return best;
}

int propose_hybrid_from_sources(DraftSource& own, const int32_t* tail, int n_tail, int n_pending, int max_k,
                                int min_match, int32_t* out, int* match, int* source, bool* bypass_mtp,
                                bool is_dflash2) {
    int local_match = 0;
    const int k = propose_from_sources(own, tail, n_tail, n_pending, max_k, min_match, out, &local_match, source);
    if (match) *match = local_match;
    if (bypass_mtp) {
        // Fast path: avoid per-step std::getenv inside evaluate_sam_hybrid when proposal cannot bypass MTP.
        if (k < 2 || local_match < (std::max)(1, min_match)) {
            *bypass_mtp = false;
        } else {
            // Wave s11p37: evaluate SAM hybrid first; only scan active_module_mask() when bypass && is_dflash2.
            const auto decision = evaluate_sam_hybrid(local_match, k, min_match, is_dflash2);
            bool bypass = (decision.mode == HybridDraftMode::BypassMtp);
            if (bypass && is_dflash2) {
                const uint32_t active_mask = unified_dispatch::active_module_mask();
                const bool policy_active = (active_mask & (1u << unified_dispatch::kSpec0236Policy)) != 0u;
                const bool df2_overlap = (active_mask & (1u << unified_dispatch::kSwiftDf2OverlapW3)) != 0u;
                if (policy_active && df2_overlap) {
                    const bool full_span = unified_dispatch::Spec0236Context::should_skip_rollback(
                        static_cast<uint32_t>(k), static_cast<uint32_t>(max_k));
                    bypass = full_span || (local_match >= static_cast<int>(DualOrderSuffixDrafter::kLongOrder));
                }
            }
            *bypass_mtp = bypass;
        }
    }
    return k;
}

}  // namespace strata::spec

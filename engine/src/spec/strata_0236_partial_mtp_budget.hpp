// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Track 5: Strata 0.2.36 Fast Partial-MTP Hot-64 + 2-Bit Proxy Head Budgeter
// and Ping-Pong hipGraph Depth 1..7 Planner for strata-RX7800XT (Linux RX 7800 XT 16 GB).
//
// Upstream references (Niko1221/Strata):
//   - Commit 3f5560e1cfdced571d88902453067c1e22a56c13
//     ("ncx: unlock full-MTP depth 1-6, fused cluster wide_step, K=12288 dp4a, and adaptive CPU-expert spec2")
//   - Commit 8e70a5f43a27f52d05d3a77422efcca82c47c939
//     ("control: enable Fast Partial-MTP (0.35 GiB) and default DMTP-5 drafting across verified classes")
//
// Destination: engine/src/spec/strata_0236_partial_mtp_budget.hpp
// Locked constraints: header-only C++20; zero edits to engine/include/strata/.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace strata::spec {

inline constexpr uint64_t kBytesPerMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kBytesPerGiB = 1024ULL * 1024ULL * 1024ULL;

/// Upstream Strata 0.2.36 `default_mtp_hot_experts` threshold: >= 22 GiB uses all-512 experts;
/// < 22 GiB (e.g., RX 7800 XT 16 GiB) uses Fast Partial-MTP Hot-64.
inline constexpr uint64_t kFullMtpVramThresholdBytes = 22ULL * kBytesPerGiB;
inline constexpr uint32_t kDefaultTotalMtpExperts = 512u;
inline constexpr uint32_t kDefaultHotExperts = 64u;
inline constexpr uint32_t kFullMtpTopK = 10u;
inline constexpr uint32_t kPartialMtpTopK = 6u;

/// Upstream Strata 0.2.36 2-bit unshrunk proxy draft head geometry (ncx_main.cu / ncx_dmtp.inc):
///   PROXY_BASE = 32768, PROXY_CTX = 512, PROXY_ROWS = 33280, PROXY_TILES = 1040 (33280 / 32)
///   proxy_bytes = PROXY_TILES * 48 * 32 * 20 (~30.47 MiB)
inline constexpr uint32_t kProxyBaseRows = 32768u;
inline constexpr uint32_t kProxyCtxRows = 512u;
inline constexpr uint32_t kProxyPromptRows = 384u;
inline constexpr uint32_t kProxyTotalRows = kProxyBaseRows + kProxyCtxRows;
inline constexpr uint32_t kProxyTiles = kProxyTotalRows / 32u;
inline constexpr uint64_t kProxyTileBytes = 48ULL * 32ULL * 20ULL;
inline constexpr uint64_t kProxyHeadBytes = static_cast<uint64_t>(kProxyTiles) * kProxyTileBytes;

/// Upstream comment (ncx_main.cu): Hot-64 expert footprint ~204 MiB -> 3.1875 MiB per expert.
inline constexpr uint64_t kDefaultMtpExpertBytes = (204ULL * kBytesPerMiB) / kDefaultHotExperts;

/// Upstream control/engine plan holds (ncx_main.cu: 0.36 GiB / 1.07 GiB; control hold: 0.35 GiB).
inline constexpr double kPartialMtpPlanGiB = 0.36;
inline constexpr double kFullMtpPlanGiB = 1.07;
inline constexpr double kPartialMtpControlHoldGiB = 0.35;

/// Planned Fast Partial-MTP vs Full-MTP budget and 2-bit proxy draft head geometry.
struct PartialMtpConfig {
    bool use_partial_mtp = false;
    uint32_t total_mtp_experts = kDefaultTotalMtpExperts;
    uint32_t hot_experts = kDefaultTotalMtpExperts;
    uint32_t topk = kFullMtpTopK;

    uint32_t proxy_base_rows = kProxyBaseRows;
    uint32_t proxy_ctx_rows = kProxyCtxRows;
    uint32_t proxy_total_rows = kProxyTotalRows;
    uint32_t proxy_tiles = kProxyTiles;
    uint64_t proxy_head_bytes = kProxyHeadBytes;

    uint64_t bytes_per_expert = kDefaultMtpExpertBytes;
    uint64_t full_mtp_expert_bytes = 0;
    uint64_t selected_mtp_expert_bytes = 0;
    uint64_t saved_bytes_vs_full_mtp = 0;

    double mtp_budget_gib = kFullMtpPlanGiB;
    double control_hold_gib = kPartialMtpControlHoldGiB;
};

/// Compute the Strata 0.2.36 Partial-MTP budget for a given device VRAM capacity.
///   - `total_vram_bytes >= 22 GiB` -> Full MTP (`total_mtp_experts`, top-10, 0 bytes saved)
///   - `total_vram_bytes <  22 GiB` -> Fast Partial-MTP (`min(64, total_mtp_experts)`, top-6,
///                                     `32K+512` 2-bit proxy head, exact saved bytes reported)
constexpr PartialMtpConfig plan_partial_mtp_for_vram(
    uint64_t total_vram_bytes,
    uint32_t total_mtp_experts = kDefaultTotalMtpExperts,
    uint64_t bytes_per_expert = kDefaultMtpExpertBytes) noexcept {
    PartialMtpConfig cfg{};
    cfg.total_mtp_experts = total_mtp_experts;
    cfg.bytes_per_expert = bytes_per_expert;
    cfg.full_mtp_expert_bytes = static_cast<uint64_t>(total_mtp_experts) * bytes_per_expert;

    const bool full_mode = (total_vram_bytes >= kFullMtpVramThresholdBytes);
    cfg.use_partial_mtp = !full_mode;

    if (full_mode) {
        cfg.hot_experts = total_mtp_experts;
        cfg.topk = kFullMtpTopK;
        cfg.mtp_budget_gib = kFullMtpPlanGiB;
    } else {
        cfg.hot_experts = std::min(kDefaultHotExperts, total_mtp_experts);
        cfg.topk = kPartialMtpTopK;
        cfg.mtp_budget_gib = kPartialMtpPlanGiB;
    }

    cfg.selected_mtp_expert_bytes = static_cast<uint64_t>(cfg.hot_experts) * bytes_per_expert;
    cfg.saved_bytes_vs_full_mtp = (cfg.full_mtp_expert_bytes >= cfg.selected_mtp_expert_bytes)
                                      ? (cfg.full_mtp_expert_bytes - cfg.selected_mtp_expert_bytes)
                                      : 0ULL;
    return cfg;
}

/// Deterministic top-`hot_k` prior-sorted expert selection with lowest-ID tie-break.
/// NaN frequencies are deterministically ordered after all finite values.
/// Writes up to `min(num_experts, hot_k)` expert IDs into `out_ids` and returns the count written.
inline uint32_t select_prior_sorted_hot_experts(
    const float* prior_freq,
    uint32_t num_experts,
    uint32_t hot_k,
    uint32_t* out_ids) {
    if (prior_freq == nullptr || out_ids == nullptr || num_experts == 0u || hot_k == 0u) {
        return 0u;
    }
    const uint32_t k = std::min(num_experts, hot_k);

    auto prior_better = [prior_freq](uint32_t a, uint32_t b) noexcept {
        const float fa = prior_freq[a];
        const float fb = prior_freq[b];
        const bool na = std::isnan(fa);
        const bool nb = std::isnan(fb);
        if (na != nb) {
            return !na;  // finite frequencies always rank ahead of NaN
        }
        if (!na && fa != fb) {
            return fa > fb;  // higher prior frequency first
        }
        return a < b;  // lowest expert ID tie-break
    };

    // The caller already owns k rows. Keep the worst selected expert at
    // the heap root; every discarded row costs just one comparison.
    std::iota(out_ids, out_ids+k, 0u);
    if (k == num_experts) {
        std::sort(out_ids, out_ids+k, prior_better);
        return k;
    }
    if (k == 1) {
        uint32_t best = 0;
        for (uint32_t i=1; i<num_experts; ++i) if (prior_better(i,best)) best=i;
        out_ids[0] = best;
        return k;
    }
    std::make_heap(out_ids, out_ids+k, prior_better);
    for (uint32_t i=k; i<num_experts; ++i) {
        if (!prior_better(i,out_ids[0])) continue;
        std::pop_heap(out_ids, out_ids+k, prior_better);
        out_ids[k-1] = i;
        std::push_heap(out_ids, out_ids+k, prior_better);
    }
    std::sort_heap(out_ids, out_ids+k, prior_better);
    return k;
}

/// Graph slot identifiers matching upstream `Engine::mtp_draft_step` (ncx_dmtp.inc).
enum class HipGraphSlot : uint8_t {
    Step0 = 0,    // pass 1 from (tok, h_prev) -> buf 0 (out)
    Reuse = 1,    // pass 1 reusing anchor -> buf 0 (out)
    ChainAB = 2,  // even chained depth 2,4,6: buf 0 (out) -> buf 1 (out_b)
    ChainBA = 3,  // odd chained depth 3,5,7:  buf 1 (out_b) -> buf 0 (out)
};

/// One step in a ping-pong hipGraph capture plan for speculative depth d in [1..7].
struct PingPongStep {
    uint32_t depth = 1u;              // 1-based speculative depth in [1..7]
    uint32_t step_kind = 0u;          // upstream step_kind (0, 1, or 2..7)
    uint8_t in_buffer = 0u;           // ping-pong buffer index read (0 or 1; 0 for h_prev/anchor)
    uint8_t out_buffer = 0u;          // ping-pong buffer index written (0 or 1)
    bool reads_h_prev = false;        // true iff step 1 reads trunk hidden state instead of ping-pong slot
    bool reuse_anchor = false;        // true iff step 1 reuses precomputed anchor
    HipGraphSlot graph_slot = HipGraphSlot::Step0;
};

/// Plans ping-pong hipGraph capture slots for speculative depth `d in [1..7]`.
/// Strictly 2 alternating buffers (`kNumBuffers == 2`) and 0 dynamic `hipMalloc` during capture.
struct PingPongGraphDepthPlan {
    static constexpr uint32_t kMinDepth = 1u;
    static constexpr uint32_t kMaxDepth = 7u;
    static constexpr uint32_t kNumBuffers = 2u;
    static constexpr uint32_t kDynamicAllocationsDuringCapture = 0u;

    uint32_t max_depth = kMinDepth;
    uint32_t num_buffers = kNumBuffers;
    uint32_t dynamic_hip_malloc_during_capture = kDynamicAllocationsDuringCapture;
    uint32_t step_count = 0u;
    std::array<PingPongStep, kMaxDepth> steps{};

    /// Build a deterministic ping-pong hipGraph plan for `requested_depth` (clamped to [1..7]).
    static constexpr PingPongGraphDepthPlan build(uint32_t requested_depth, bool use_anchor_reuse = false) noexcept {
        PingPongGraphDepthPlan plan{};
        const uint32_t d_max = std::clamp(requested_depth, kMinDepth, kMaxDepth);
        plan.max_depth = d_max;
        plan.num_buffers = kNumBuffers;
        plan.dynamic_hip_malloc_during_capture = kDynamicAllocationsDuringCapture;
        plan.step_count = d_max;

        // Depth 1: writes to buffer 0 (`m.out`) using either g_step0 or g_reuse.
        plan.steps[0] = PingPongStep{
            /*depth=*/1u,
            /*step_kind=*/use_anchor_reuse ? 1u : 0u,
            /*in_buffer=*/0u,
            /*out_buffer=*/0u,
            /*reads_h_prev=*/!use_anchor_reuse,
            /*reuse_anchor=*/use_anchor_reuse,
            /*graph_slot=*/use_anchor_reuse ? HipGraphSlot::Reuse : HipGraphSlot::Step0,
        };

        // Depths 2..7: alternate buffer 0 -> 1 (g_chain_ab, even step_kind) and 1 -> 0 (g_chain_ba, odd step_kind).
        for (uint32_t d = 2u; d <= d_max; ++d) {
            const uint32_t step_kind = d;  // upstream: loop d=1..max_d-1 calls step_kind = d + 1 => 2..7
            const bool is_ab = ((step_kind & 1u) == 0u);
            plan.steps[d - 1u] = PingPongStep{
                /*depth=*/d,
                /*step_kind=*/step_kind,
                /*in_buffer=*/is_ab ? uint8_t{0u} : uint8_t{1u},
                /*out_buffer=*/is_ab ? uint8_t{1u} : uint8_t{0u},
                /*reads_h_prev=*/false,
                /*reuse_anchor=*/false,
                /*graph_slot=*/is_ab ? HipGraphSlot::ChainAB : HipGraphSlot::ChainBA,
            };
        }
        return plan;
    }

    /// True iff plan satisfies all invariants: depth in [1..7], 2 buffers, 0 dynamic allocs,
    /// and strict alternating parity (in_buffer != out_buffer) for every chained step d >= 2.
    constexpr bool is_valid() const noexcept {
        if (max_depth < kMinDepth || max_depth > kMaxDepth) return false;
        if (step_count != max_depth) return false;
        if (num_buffers != kNumBuffers) return false;
        if (dynamic_hip_malloc_during_capture != 0u) return false;
        for (uint32_t i = 0u; i < step_count; ++i) {
            const PingPongStep& s = steps[i];
            if (s.depth != i + 1u) return false;
            if (s.in_buffer >= kNumBuffers || s.out_buffer >= kNumBuffers) return false;
            if (s.depth >= 2u) {
                if (s.in_buffer == s.out_buffer) return false;
                if (s.out_buffer != steps[i - 1u].out_buffer) {
                    // chained step writes opposite buffer to previous step
                } else {
                    return false;
                }
            }
        }
        return true;
    }
};

}  // namespace strata::spec

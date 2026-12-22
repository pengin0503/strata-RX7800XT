// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/paged_kv_defrag_compactor.hpp
//
// Wave 9 SOTA Import #1 (100% Model-Agnostic & Future-Proof):
// Online Paged-KV block defragmentation & physical-page compaction planner
// for long multi-turn sessions on 16 GiB RX 7800 XT (gfx1101), 12 GiB RTX 3060
// (sm_86), and dual-GPU 28 GiB setups.
//
// Invariants: STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS, fail-closed on
// sota_common::runtime_invariants_violated(), dynamic STRATA_PAGED_KV_DEFRAG
// (default OFF, never cached), unique PagedKvDefrag* symbol prefix.
#pragma once

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/external_runtime_sched_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace strata::core {

inline constexpr bool kPagedKvDefragZeroSsdPass = true;
inline constexpr std::uint32_t kPagedKvDefragInvalidBlockId = (std::numeric_limits<std::uint32_t>::max)();
inline constexpr std::uint64_t kPagedKvDefragInvalidSeqId = (std::numeric_limits<std::uint64_t>::max)();
inline constexpr std::uint32_t kPagedKvDefragDefaultMaxMovesPerStep = 8u;
inline constexpr float kPagedKvDefragDefaultTriggerRatio = 0.20f;

// Dynamic runtime env toggle (default OFF, NEVER static-const cached, fail-closed).
inline bool paged_kv_defrag_enabled() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return false;
#else
    return !sota_common::runtime_invariants_violated() &&
           sota_common::env_flag_enabled("STRATA_PAGED_KV_DEFRAG");
#endif
}

inline bool paged_kv_defrag_dynamic_demotion_enabled() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return false;
#else
    return !sota_common::runtime_invariants_violated() &&
           sota_common::env_flag_enabled("STRATA_KV_DYNAMIC_DEMOTION");
#endif
}

enum class PagedKvDefragStatus : std::uint8_t {
    Ok = 0, Disabled = 1, InvariantViolated = 2, InvalidConfig = 3,
    UnsupportedKvDtype = 4, DiskSpillForbidden = 5, InvalidBlockMap = 6,
    NoCompactionNeeded = 7, ApplyConflict = 8,
};

enum class PagedKvDefragTier : std::uint8_t { PrimaryGpu = 0, SecondaryGpu = 1, PinnedRam = 2 };
enum class PagedKvDefragGpuTarget : std::uint8_t { Rx7800XtGfx1101 = 0, Rtx3060Sm86 = 1, DualGpu28GiB = 2, GenericGpu = 3 };
enum class PagedKvDefragAttentionKind : std::uint8_t { Mha = 0, Gqa = 1, Mqa = 2, Mla = 3, Hybrid = 4 };
enum class PagedKvDefragKvDtype : std::uint8_t {
    Fp16 = 0, Bf16 = 1, Q8_0 = 2, Q4_0 = 3, Q4_K = 4,
    Fp8E4M3 = 5, Fp8E5M2 = 6,  // Rejected: STRATA_KV_FP8=0
};

inline constexpr bool paged_kv_defrag_is_fp8_dtype(PagedKvDefragKvDtype d) noexcept {
    return d == PagedKvDefragKvDtype::Fp8E4M3 || d == PagedKvDefragKvDtype::Fp8E5M2;
}

inline constexpr bool paged_kv_defrag_valid_tier(PagedKvDefragTier t) noexcept {
    return t == PagedKvDefragTier::PrimaryGpu ||
           t == PagedKvDefragTier::SecondaryGpu ||
           t == PagedKvDefragTier::PinnedRam;
}

inline constexpr bool paged_kv_defrag_valid_gpu_target(PagedKvDefragGpuTarget t) noexcept {
    return t == PagedKvDefragGpuTarget::Rx7800XtGfx1101 ||
           t == PagedKvDefragGpuTarget::Rtx3060Sm86 ||
           t == PagedKvDefragGpuTarget::DualGpu28GiB ||
           t == PagedKvDefragGpuTarget::GenericGpu;
}

inline constexpr bool paged_kv_defrag_valid_attention_kind(PagedKvDefragAttentionKind k) noexcept {
    return k == PagedKvDefragAttentionKind::Mha ||
           k == PagedKvDefragAttentionKind::Gqa ||
           k == PagedKvDefragAttentionKind::Mqa ||
           k == PagedKvDefragAttentionKind::Mla ||
           k == PagedKvDefragAttentionKind::Hybrid;
}

inline constexpr bool paged_kv_defrag_valid_supported_kv_dtype(PagedKvDefragKvDtype d) noexcept {
    return d == PagedKvDefragKvDtype::Fp16 ||
           d == PagedKvDefragKvDtype::Bf16 ||
           d == PagedKvDefragKvDtype::Q8_0 ||
           d == PagedKvDefragKvDtype::Q4_0 ||
           d == PagedKvDefragKvDtype::Q4_K;
}

inline constexpr std::uint64_t paged_kv_defrag_mall_safe_pin_cap(
    PagedKvDefragGpuTarget target, PagedKvDefragTier tier) noexcept {
    if (target == PagedKvDefragGpuTarget::Rx7800XtGfx1101) return sota_common::kRx7800XtMallSafePinBytes;
    if (target == PagedKvDefragGpuTarget::DualGpu28GiB) {
        return (tier == PagedKvDefragTier::SecondaryGpu)
                   ? sota_common::kRtx3060L2SafePinBytes
                   : sota_common::kRx7800XtMallSafePinBytes;
    }
    return sota_common::kRtx3060L2SafePinBytes;
}

inline constexpr std::uint64_t paged_kv_defrag_vram_capacity_bytes(
    PagedKvDefragGpuTarget target) noexcept {
    switch (target) {
        case PagedKvDefragGpuTarget::Rx7800XtGfx1101: return sota_common::kRx7800XtVramBytes;
        case PagedKvDefragGpuTarget::Rtx3060Sm86: return sota_common::kRtx3060VramBytes;
        case PagedKvDefragGpuTarget::DualGpu28GiB:
            return sota_common::kRx7800XtVramBytes + sota_common::kRtx3060VramBytes;
        case PagedKvDefragGpuTarget::GenericGpu: return sota_common::kRtx3060VramBytes;
    }
    return sota_common::kRtx3060VramBytes;
}

struct PagedKvDefragBlockDesc {
    std::uint32_t physical_block_id = kPagedKvDefragInvalidBlockId;
    std::uint64_t sequence_id = kPagedKvDefragInvalidSeqId;
    std::uint32_t logical_block_idx = 0u;
    std::uint32_t ref_count = 0u;  // 0 = free hole, >0 = live (>1 = shared prefix/CoW)
    PagedKvDefragTier tier = PagedKvDefragTier::PrimaryGpu;
    bool pinned_in_mall = false;
    bool locked = false;  // In-flight DMA or active decode step; do not relocate
    std::uint64_t last_access_step = 0u;
    bool protected_sink_or_needle = false;  // Never demote sink / needle / local-window blocks
    float attention_score_ema = 0.0f;

    bool is_live() const noexcept { return ref_count > 0u; }
    bool is_free() const noexcept { return ref_count == 0u; }
};

struct PagedKvDefragHoleSpan {
    std::uint32_t start_block = 0u;
    std::uint32_t length = 0u;
    PagedKvDefragTier tier = PagedKvDefragTier::PrimaryGpu;
};

struct PagedKvDefragConfig {
    PagedKvDefragGpuTarget gpu_target = PagedKvDefragGpuTarget::Rx7800XtGfx1101;
    PagedKvDefragAttentionKind attention_kind = PagedKvDefragAttentionKind::Gqa;
    PagedKvDefragKvDtype kv_dtype = PagedKvDefragKvDtype::Bf16;
    std::uint32_t num_layers = 32u, num_kv_heads = 8u, head_dim = 128u, tokens_per_block = 16u;
    std::uint64_t block_bytes_override = 0u;
    std::uint32_t max_moves_per_step = kPagedKvDefragDefaultMaxMovesPerStep;
    std::uint64_t max_copy_bytes_per_step = 0u;  // 0 = auto-cap to MALL/L2 safe pin cap
    float trigger_fragmentation_ratio = kPagedKvDefragDefaultTriggerRatio;
    float mall_pin_budget_fraction = 1.0f;
    bool preserve_mall_pinned_blocks = true;
    bool allow_disk_spill = false;  // Must remain false (0-SSD PASS)
    bool respect_env_toggle = true;
};

struct PagedKvDefragMetrics {
    std::uint32_t total_blocks = 0u, live_blocks = 0u, free_blocks = 0u;
    std::uint32_t locked_blocks = 0u, shared_blocks = 0u;
    std::uint32_t hole_span_count = 0u, internal_hole_blocks = 0u;
    std::uint32_t largest_free_span = 0u, high_water_mark = 0u;
    float external_fragmentation_ratio = 0.0f, free_scatter_ratio = 0.0f;
    std::uint64_t live_bytes = 0u, mall_pinned_bytes = 0u, mall_safe_pin_cap_bytes = 0u;
    bool mall_pin_cap_exceeded = false;
};

struct PagedKvDefragMove {
    std::uint32_t src_block_id = kPagedKvDefragInvalidBlockId;
    std::uint32_t dst_block_id = kPagedKvDefragInvalidBlockId;
    std::uint64_t sequence_id = kPagedKvDefragInvalidSeqId;
    std::uint32_t logical_block_idx = 0u, ref_count = 0u;
    PagedKvDefragTier tier = PagedKvDefragTier::PrimaryGpu;
    std::uint64_t copy_bytes = 0u;
    bool updates_shared_refs = false;
};

struct PagedKvDefragPlan {
    PagedKvDefragStatus status = PagedKvDefragStatus::Disabled;
    PagedKvDefragMetrics before{}, projected_after{};
    std::vector<PagedKvDefragHoleSpan> holes{};
    std::vector<PagedKvDefragMove> moves{};
    std::uint64_t total_copy_bytes = 0u;
    std::uint64_t effective_copy_budget_bytes = 0u, effective_mall_pin_cap_bytes = 0u;
    std::uint64_t slab_rounded_block_bytes = 0u;
    gfx1101::ext_wave4::TransferChunkPlan transfer_plan{};
    std::uint32_t tail_blocks_reclaimed = 0u;
    bool bounded_by_step_limit = false, bounded_by_copy_budget = false;
};

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

class PagedKvDefragCompactor {
  public:
    static bool compute_block_bytes(
        const PagedKvDefragConfig& cfg, std::uint64_t& out_bytes) noexcept {
        out_bytes = 0u;
        if (!paged_kv_defrag_valid_supported_kv_dtype(cfg.kv_dtype) ||
            !paged_kv_defrag_valid_attention_kind(cfg.attention_kind) ||
            !paged_kv_defrag_valid_gpu_target(cfg.gpu_target)) {
            return false;
        }
        if (cfg.block_bytes_override > 0u) {
            out_bytes = cfg.block_bytes_override;
            return true;
        }
        if (cfg.num_layers == 0u || cfg.num_kv_heads == 0u ||
            cfg.head_dim == 0u || cfg.tokens_per_block == 0u) return false;

        // MLA caches a single compressed latent tensor per layer; others cache K + V.
        const std::uint64_t kv_factor = (cfg.attention_kind == PagedKvDefragAttentionKind::Mla) ? 1ULL : 2ULL;
        std::uint64_t elems = 0u;
        if (!sota_common::checked_mul_u64(cfg.num_layers, cfg.num_kv_heads, elems)) return false;
        if (!sota_common::checked_mul_u64(elems, cfg.head_dim, elems)) return false;
        if (!sota_common::checked_mul_u64(elems, cfg.tokens_per_block, elems)) return false;
        if (!sota_common::checked_mul_u64(elems, kv_factor, elems)) return false;

        std::uint64_t bytes = 0u;
        switch (cfg.kv_dtype) {
            case PagedKvDefragKvDtype::Fp16:
            case PagedKvDefragKvDtype::Bf16:
                if (!sota_common::checked_mul_u64(elems, 2ULL, bytes)) return false;
                break;
            case PagedKvDefragKvDtype::Q8_0: {
                std::uint64_t extra = (elems / 32ULL) + ((elems % 32ULL) != 0ULL ? 1ULL : 0ULL);
                if (!sota_common::checked_mul_u64(extra, 2ULL, extra) ||
                    !sota_common::checked_add_u64(elems, extra, bytes)) return false;
                break;
            }
            case PagedKvDefragKvDtype::Q4_0:
            case PagedKvDefragKvDtype::Q4_K: {
                std::uint64_t extra = (elems / 32ULL) + ((elems % 32ULL) != 0ULL ? 1ULL : 0ULL);
                const std::uint64_t half_elems = (elems / 2ULL) + (elems & 1ULL);
                if (!sota_common::checked_mul_u64(extra, 2ULL, extra) ||
                    !sota_common::checked_add_u64(half_elems, extra, bytes)) return false;
                break;
            }
            default:
                return false;
        }
        if (bytes == 0u) return false;
        out_bytes = bytes;
        return true;
    }

    static PagedKvDefragStatus validate_config(const PagedKvDefragConfig& cfg) noexcept {
        if (sota_common::runtime_invariants_violated()) return PagedKvDefragStatus::InvariantViolated;
        if (cfg.allow_disk_spill || !kPagedKvDefragZeroSsdPass) return PagedKvDefragStatus::DiskSpillForbidden;
        if (paged_kv_defrag_is_fp8_dtype(cfg.kv_dtype) ||
            !paged_kv_defrag_valid_supported_kv_dtype(cfg.kv_dtype)) {
            return PagedKvDefragStatus::UnsupportedKvDtype;
        }
        if (!paged_kv_defrag_valid_gpu_target(cfg.gpu_target) ||
            !paged_kv_defrag_valid_attention_kind(cfg.attention_kind) ||
            cfg.max_moves_per_step == 0u) {
            return PagedKvDefragStatus::InvalidConfig;
        }
        std::uint64_t block_bytes = 0u;
        return compute_block_bytes(cfg, block_bytes) ? PagedKvDefragStatus::Ok
                                                     : PagedKvDefragStatus::InvalidConfig;
    }

    static PagedKvDefragStatus analyze_tier(
        const PagedKvDefragConfig& cfg,
        const std::vector<PagedKvDefragBlockDesc>& blocks,
        PagedKvDefragTier tier,
        PagedKvDefragMetrics& out_metrics,
        std::vector<PagedKvDefragHoleSpan>& out_holes) noexcept {
        try {
        out_metrics = PagedKvDefragMetrics{};
        out_holes.clear();

        if (!paged_kv_defrag_valid_tier(tier)) return PagedKvDefragStatus::InvalidConfig;
        if (const auto st = validate_config(cfg); st != PagedKvDefragStatus::Ok) return st;
        std::uint64_t block_bytes = 0u;
        if (!compute_block_bytes(cfg, block_bytes)) return PagedKvDefragStatus::InvalidConfig;

        std::vector<const PagedKvDefragBlockDesc*> tier_blocks;
        tier_blocks.reserve(blocks.size());
        for (const auto& b : blocks) {
            if (b.tier != tier) continue;
            if (b.physical_block_id == kPagedKvDefragInvalidBlockId) return PagedKvDefragStatus::InvalidBlockMap;
            tier_blocks.push_back(&b);
        }
        std::sort(tier_blocks.begin(), tier_blocks.end(),
                  [](const auto* a, const auto* b) { return a->physical_block_id < b->physical_block_id; });
        for (std::size_t i = 1; i < tier_blocks.size(); ++i) {
            if (tier_blocks[i]->physical_block_id == tier_blocks[i - 1]->physical_block_id) {
                return PagedKvDefragStatus::InvalidBlockMap;
            }
        }

        out_metrics.total_blocks = static_cast<std::uint32_t>(tier_blocks.size());
        const float mall_frac = sota_common::clamp_finite_f32(cfg.mall_pin_budget_fraction, 0.05f, 1.0f, 1.0f);
        const std::uint64_t raw_cap = paged_kv_defrag_mall_safe_pin_cap(cfg.gpu_target, tier);
        out_metrics.mall_safe_pin_cap_bytes =
            static_cast<std::uint64_t>(static_cast<double>(raw_cap) * static_cast<double>(mall_frac));

        std::uint32_t max_live_id = 0u, mall_pinned_count = 0u;
        bool has_live = false;
        for (const auto* b : tier_blocks) {
            if (b->is_live()) {
                ++out_metrics.live_blocks;
                if (b->locked) ++out_metrics.locked_blocks;
                if (b->ref_count > 1u) ++out_metrics.shared_blocks;
                if (b->pinned_in_mall) ++mall_pinned_count;
                if (!has_live || b->physical_block_id > max_live_id) {
                    max_live_id = b->physical_block_id;
                    has_live = true;
                }
            } else {
                ++out_metrics.free_blocks;
            }
        }

        out_metrics.high_water_mark = has_live ? (max_live_id + 1u) : 0u;
        out_metrics.live_bytes = sota_common::saturating_mul_u64(out_metrics.live_blocks, block_bytes);
        out_metrics.mall_pinned_bytes = sota_common::saturating_mul_u64(mall_pinned_count, block_bytes);
        out_metrics.mall_pin_cap_exceeded = out_metrics.mall_pinned_bytes > out_metrics.mall_safe_pin_cap_bytes;

        bool in_hole = false;
        std::uint32_t span_start = 0u, span_len = 0u, prev_id = 0u;
        auto flush_span = [&]() {
            out_holes.push_back(PagedKvDefragHoleSpan{span_start, span_len, tier});
            if (span_len > out_metrics.largest_free_span) out_metrics.largest_free_span = span_len;
        };
        for (const auto* b : tier_blocks) {
            if (b->is_free()) {
                if (has_live && b->physical_block_id < max_live_id) ++out_metrics.internal_hole_blocks;
                if (!in_hole) {
                    in_hole = true;
                    span_start = b->physical_block_id;
                    span_len = 1u;
                } else if (b->physical_block_id == prev_id + 1u) {
                    ++span_len;
                } else {
                    flush_span();
                    span_start = b->physical_block_id;
                    span_len = 1u;
                }
                prev_id = b->physical_block_id;
            } else if (in_hole) {
                flush_span();
                in_hole = false;
                span_len = 0u;
            }
        }
        if (in_hole) flush_span();
        out_metrics.hole_span_count = static_cast<std::uint32_t>(out_holes.size());

        if (out_metrics.high_water_mark > 0u) {
            out_metrics.external_fragmentation_ratio = sota_common::clamp_finite_f32(
                static_cast<float>(out_metrics.internal_hole_blocks) /
                    static_cast<float>(out_metrics.high_water_mark),
                0.0f, 1.0f, 0.0f);
        }
        if (out_metrics.free_blocks > 0u) {
            out_metrics.free_scatter_ratio = sota_common::clamp_finite_f32(
                1.0f - (static_cast<float>(out_metrics.largest_free_span) /
                        static_cast<float>(out_metrics.free_blocks)),
                0.0f, 1.0f, 0.0f);
        }
        return PagedKvDefragStatus::Ok;
        } catch (...) {
            out_metrics = PagedKvDefragMetrics{};
            out_holes.clear();
            return PagedKvDefragStatus::InvalidConfig;
        }
    }

    static PagedKvDefragPlan plan_compaction(
        const PagedKvDefragConfig& cfg,
        const std::vector<PagedKvDefragBlockDesc>& blocks,
        PagedKvDefragTier tier = PagedKvDefragTier::PrimaryGpu) noexcept {
        PagedKvDefragPlan plan{};
        try {
        if (sota_common::runtime_invariants_violated()) {
            plan.status = PagedKvDefragStatus::InvariantViolated;
            return plan;
        }
        if (cfg.respect_env_toggle && !paged_kv_defrag_enabled()) {
            plan.status = PagedKvDefragStatus::Disabled;
            return plan;
        }
        if (const auto st = analyze_tier(cfg, blocks, tier, plan.before, plan.holes);
            st != PagedKvDefragStatus::Ok) {
            plan.status = st;
            return plan;
        }
        std::uint64_t block_bytes = 0u;
        if (!compute_block_bytes(cfg, block_bytes)) {
            plan.status = PagedKvDefragStatus::InvalidConfig;
            return plan;
        }
        const std::uint32_t slab_bin = gfx1101::ext_wave4::small_float_bin_round_up(block_bytes);
        plan.slab_rounded_block_bytes = gfx1101::ext_wave4::small_float_bin_to_size(slab_bin);

        plan.effective_mall_pin_cap_bytes = plan.before.mall_safe_pin_cap_bytes;
        plan.effective_copy_budget_bytes =
            (cfg.max_copy_bytes_per_step > 0u)
                ? (std::min)(cfg.max_copy_bytes_per_step, plan.effective_mall_pin_cap_bytes)
                : plan.effective_mall_pin_cap_bytes;
        plan.projected_after = plan.before;

        const float trigger = sota_common::clamp_finite_f32(
            cfg.trigger_fragmentation_ratio, 0.0f, 1.0f, kPagedKvDefragDefaultTriggerRatio);
        if (plan.before.internal_hole_blocks == 0u || plan.before.external_fragmentation_ratio < trigger) {
            plan.status = PagedKvDefragStatus::NoCompactionNeeded;
            return plan;
        }

        // Wave s11p72: Modal shift skip-gate (llama.cpp-style 10% threshold) avoids low-ROI PCIe/VRAM churn.
        {
            std::vector<int> live_phys_ids;
            live_phys_ids.reserve(plan.before.live_blocks);
            for (const auto& b : blocks) {
                if (b.tier == tier && !b.is_free()) {
                    live_phys_ids.push_back(static_cast<int>(b.physical_block_id));
                }
            }
            const int modal_shift = ext_sched::compute_modal_defrag_shift(
                live_phys_ids, static_cast<int>(blocks.size()));
            if (modal_shift == 0 && plan.before.external_fragmentation_ratio < 0.25f) {
                plan.status = PagedKvDefragStatus::NoCompactionNeeded;
                return plan;
            }
        }

        std::vector<std::size_t> free_idx, live_idx;
        free_idx.reserve(plan.before.free_blocks);
        live_idx.reserve(plan.before.live_blocks);
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            if (blocks[i].tier != tier) continue;
            if (blocks[i].is_free()) {
                if (!blocks[i].locked) free_idx.push_back(i);
            } else if (!blocks[i].locked && !(cfg.preserve_mall_pinned_blocks && blocks[i].pinned_in_mall)) {
                live_idx.push_back(i);
            }
        }
        std::sort(free_idx.begin(), free_idx.end(),
                  [&](std::size_t a, std::size_t b) { return blocks[a].physical_block_id < blocks[b].physical_block_id; });
        std::sort(live_idx.begin(), live_idx.end(),
                  [&](std::size_t a, std::size_t b) { return blocks[a].physical_block_id > blocks[b].physical_block_id; });

        std::vector<PagedKvDefragBlockDesc> sim = blocks;
        for (std::size_t fi = 0u, li = 0u; fi < free_idx.size() && li < live_idx.size(); ++fi, ++li) {
            const auto& dst = sim[free_idx[fi]];
            const auto& src = sim[live_idx[li]];
            if (dst.physical_block_id >= src.physical_block_id) break;
            if (plan.moves.size() >= cfg.max_moves_per_step) { plan.bounded_by_step_limit = true; break; }
            std::uint64_t next_bytes = 0u;
            if (!sota_common::checked_add_u64(plan.total_copy_bytes, block_bytes, next_bytes) ||
                next_bytes > plan.effective_copy_budget_bytes) {
                plan.bounded_by_copy_budget = true;
                break;
            }
            plan.moves.push_back(PagedKvDefragMove{
                src.physical_block_id, dst.physical_block_id, src.sequence_id,
                src.logical_block_idx, src.ref_count, tier, block_bytes, src.ref_count > 1u});
            plan.total_copy_bytes = next_bytes;
            relocate_slot(sim[live_idx[li]], sim[free_idx[fi]]);
        }

        if (plan.moves.empty()) {
            plan.status = PagedKvDefragStatus::NoCompactionNeeded;
            return plan;
        }
        std::vector<PagedKvDefragHoleSpan> after_holes;
        const PagedKvDefragStatus after_st = analyze_tier(cfg, sim, tier, plan.projected_after, after_holes);
        if (after_st != PagedKvDefragStatus::Ok) {
            plan.status = after_st;
            return plan;
        }
        if (plan.before.high_water_mark > plan.projected_after.high_water_mark) {
            plan.tail_blocks_reclaimed = plan.before.high_water_mark - plan.projected_after.high_water_mark;
        }
        plan.transfer_plan = gfx1101::ext_wave4::plan_transfer_chunks(plan.total_copy_bytes);
        plan.status = PagedKvDefragStatus::Ok;
        return plan;
        } catch (...) {
            PagedKvDefragPlan err{};
            err.status = PagedKvDefragStatus::InvalidConfig;
            return err;
        }
    }

    static PagedKvDefragStatus apply_plan(
        const PagedKvDefragPlan& plan, std::vector<PagedKvDefragBlockDesc>& blocks) noexcept {
        try {
        if (sota_common::runtime_invariants_violated()) return PagedKvDefragStatus::InvariantViolated;
        if (plan.status != PagedKvDefragStatus::Ok || plan.moves.empty()) {
            return PagedKvDefragStatus::NoCompactionNeeded;
        }
        auto key_of = [](PagedKvDefragTier t, std::uint32_t id) noexcept -> std::uint64_t {
            return (static_cast<std::uint64_t>(t) << 32) | static_cast<std::uint64_t>(id);
        };
        std::unordered_map<std::uint64_t, std::size_t> key_to_idx;
        key_to_idx.reserve(blocks.size());
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            if (!paged_kv_defrag_valid_tier(blocks[i].tier) ||
                blocks[i].physical_block_id == kPagedKvDefragInvalidBlockId) {
                return PagedKvDefragStatus::InvalidBlockMap;
            }
            if (!key_to_idx.emplace(key_of(blocks[i].tier, blocks[i].physical_block_id), i).second) {
                return PagedKvDefragStatus::InvalidBlockMap;
            }
        }
        std::unordered_map<std::uint64_t, bool> touched;
        touched.reserve(plan.moves.size() * 2u);
        for (const auto& m : plan.moves) {
            if (!paged_kv_defrag_valid_tier(m.tier) ||
                m.src_block_id == kPagedKvDefragInvalidBlockId ||
                m.dst_block_id == kPagedKvDefragInvalidBlockId ||
                m.src_block_id == m.dst_block_id) {
                return PagedKvDefragStatus::ApplyConflict;
            }
            const std::uint64_t skey = key_of(m.tier, m.src_block_id);
            const std::uint64_t dkey = key_of(m.tier, m.dst_block_id);
            if (!touched.emplace(skey, true).second || !touched.emplace(dkey, true).second) {
                return PagedKvDefragStatus::ApplyConflict;
            }
            auto sit = key_to_idx.find(skey);
            auto dit = key_to_idx.find(dkey);
            if (sit == key_to_idx.end() || dit == key_to_idx.end()) return PagedKvDefragStatus::ApplyConflict;
            const auto& src = blocks[sit->second];
            const auto& dst = blocks[dit->second];
            if (!src.is_live() || src.locked || !dst.is_free() || dst.locked ||
                src.sequence_id != m.sequence_id || src.logical_block_idx != m.logical_block_idx ||
                (m.ref_count > 0u && src.ref_count != m.ref_count)) {
                return PagedKvDefragStatus::ApplyConflict;
            }
        }
        for (const auto& m : plan.moves) {
            relocate_slot(blocks[key_to_idx[key_of(m.tier, m.src_block_id)]],
                          blocks[key_to_idx[key_of(m.tier, m.dst_block_id)]]);
        }
        return PagedKvDefragStatus::Ok;
        } catch (...) {
            return PagedKvDefragStatus::ApplyConflict;
        }
    }

    /// Selects unpinned, unlocked, non-MALL-pinned, non-sink/needle live blocks ordered by
    /// lowest attention EMA score (tie-break oldest last_access_step) for zero-leak demotion
    /// from GPU VRAM to PinnedRam (0-SSD PASS).
    static std::vector<std::uint32_t> select_cold_demotion_candidates(
        const PagedKvDefragConfig& cfg,
        const std::vector<PagedKvDefragBlockDesc>& blocks,
        PagedKvDefragTier source_tier,
        std::uint32_t max_candidates,
        float needle_score_floor = 4.0f) {
        std::vector<std::uint32_t> out;
        if (max_candidates == 0u || source_tier == PagedKvDefragTier::PinnedRam) return out;
        if (validate_config(cfg) != PagedKvDefragStatus::Ok) return out;

        struct Cand {
            std::uint32_t bid;
            float ema;
            float keep_score;
            std::uint64_t step;
        };
        if (std::isnan(needle_score_floor)) return out;
        std::vector<Cand> cands;
        cands.reserve(blocks.size());
        for (const auto& b : blocks) {
            if (b.tier != source_tier || !b.is_live() || b.locked || b.ref_count > 1u) continue;
            if (b.protected_sink_or_needle) continue;
            if (cfg.preserve_mall_pinned_blocks && b.pinned_in_mall) continue;
            if (!std::isfinite(b.attention_score_ema)) continue;
            const float ema = b.attention_score_ema;
            if (ema >= needle_score_floor) continue;
            const auto w4_tier = (b.tier == PagedKvDefragTier::PinnedRam)
                                     ? gfx1101::ext_wave4::KvTierKind::kPinnedRam
                                     : gfx1101::ext_wave4::KvTierKind::kVram;
            const float keep = gfx1101::ext_wave4::prefix_eviction_keep_score(w4_tier, ema);
            cands.push_back(Cand{b.physical_block_id, ema, keep, b.last_access_step});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) noexcept {
            if (a.keep_score != b.keep_score) return a.keep_score < b.keep_score;
            if (a.ema != b.ema) return a.ema < b.ema;
            if (a.step != b.step) return a.step < b.step;
            return a.bid > b.bid;
        });
        const std::size_t take = std::min<std::size_t>(max_candidates, cands.size());
        out.reserve(take);
        for (std::size_t i = 0; i < take; ++i) out.push_back(cands[i].bid);
        return out;
    }

  private:
    static void relocate_slot(PagedKvDefragBlockDesc& src, PagedKvDefragBlockDesc& dst) noexcept {
        dst.sequence_id = src.sequence_id;
        dst.logical_block_idx = src.logical_block_idx;
        dst.ref_count = src.ref_count;
        dst.pinned_in_mall = src.pinned_in_mall;
        dst.last_access_step = src.last_access_step;
        dst.protected_sink_or_needle = src.protected_sink_or_needle;
        dst.attention_score_ema = src.attention_score_ema;
        src.sequence_id = kPagedKvDefragInvalidSeqId;
        src.logical_block_idx = 0u;
        src.ref_count = 0u;
        src.pinned_in_mall = false;
        src.last_access_step = 0u;
        src.protected_sink_or_needle = false;
        src.attention_score_ema = 0.0f;
    }
};

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

}  // namespace strata::core

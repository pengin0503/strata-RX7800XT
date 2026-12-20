// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Duo-Turbo-Quest: 4-tier adaptive KV cascade (StreamingRing / HotQ8 / WarmTurbo3Bit / ColdQuestPinnedRam).
// Dynamic env toggle STRATA_DUO_TURBO_QUEST (default OFF); enforces STRATA_KV_FP8 == 0 and 0-SSD PASS.
#pragma once

#include "sota_common_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kDuoTurboQuestEnvVar    = "STRATA_DUO_TURBO_QUEST";
inline constexpr const char* kDuoTurboQuestFp8EnvVar = "STRATA_KV_FP8";

inline constexpr uint64_t kDtqGiB                   = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDtqRx7800XtVramBytes     = sota_common::kRx7800XtVramBytes;
inline constexpr uint64_t kDtqRtx3060VramBytes      = sota_common::kRtx3060VramBytes;
inline constexpr uint64_t kDtqDualGpuVramBytes      = kDtqRx7800XtVramBytes + kDtqRtx3060VramBytes;
inline constexpr uint64_t kDtqDefaultPinnedRamBytes = sota_common::kHostPinnedSafeCapBytes;
inline constexpr uint64_t kDtqMaxContextTokens      = 1048576ULL;
inline constexpr uint32_t kDtqMaxTotalHeads         = 1U << 20;
inline constexpr uint32_t kDtqMaxHeadDim            = 4096U;

namespace duo_turbo_quest_detail {

inline uint64_t ceil_div_u64(uint64_t num, uint64_t den) noexcept {
    if (den == 0ULL || num == 0ULL) return 0ULL;
    const uint64_t q = num / den;
    return (num % den > 0ULL) ? sota_common::saturating_add_u64(q, 1ULL) : q;
}

inline bool is_finite_span(std::span<const float> v) noexcept {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

inline double clamp_unit_finite(double v, double fallback) noexcept {
    return std::clamp(sota_common::sanitize_finite_f64(v, fallback), 0.0, 1.0);
}

inline uint64_t scale_u64(uint64_t val, double ratio, bool round_up) noexcept {
    if (val == 0ULL || !std::isfinite(ratio) || ratio <= 0.0) return 0ULL;
    if (ratio >= 1.0) return val;
    constexpr double kTwoTo64 = 18446744073709551616.0;
    const double raw = static_cast<double>(val) * ratio;
    const double scaled = round_up ? std::ceil(raw) : std::floor(raw);
    if (!std::isfinite(scaled) || scaled <= 0.0) return 0ULL;
    if (scaled >= kTwoTo64) return val;
    const uint64_t out = static_cast<uint64_t>(scaled);
    return (out > val) ? val : out;
}

}  // namespace duo_turbo_quest_detail

enum class CascadeTier : uint8_t {
    StreamingRingVram  = 0,
    HotQ8Vram          = 1,
    WarmTurbo3BitGpu   = 2,
    ColdQuestPinnedRam = 3,
};

enum class CascadeDeviceTarget : uint8_t {
    PrimaryVramRx7800Xt      = 0,
    SecondaryVramRtx3060Sm86 = 1,
    PinnedDdr5Ram            = 2,
    EvictedStreaming         = 3,
};

enum class CascadeHeadRole : uint8_t {
    Retrieval = 0,
    Streaming = 1,
};

enum class CascadeKvPrecision : uint8_t {
    RopeFp16Q8_0          = 0,
    Turbo3BitVQ8K         = 1,
    ArchivalTurbo3BitVQ8K = 2,
    StreamingRingQ8       = 3,
    Fp8E4M3_Forbidden     = 254,
    Fp8E5M2_Forbidden     = 255,
};

// Returns true iff STRATA_KV_FP8 is unset/blank or explicitly 0/false/off/no (fail-closed, single getenv).
inline bool duo_turbo_quest_fp8_env_clean() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return true;
#else
    const char* raw = std::getenv(kDuoTurboQuestFp8EnvVar);
    if (raw == nullptr || raw[0] == '\0') return true;
    std::string_view sv(raw);
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    if (sv.empty()) return true;
    return sv == "0" || sota_common::ascii_iequals(sv, "false") ||
           sota_common::ascii_iequals(sv, "off") || sota_common::ascii_iequals(sv, "no");
#endif
}

inline constexpr bool is_forbidden_fp8_precision(CascadeKvPrecision precision) noexcept {
    return precision == CascadeKvPrecision::Fp8E4M3_Forbidden ||
           precision == CascadeKvPrecision::Fp8E5M2_Forbidden;
}

inline bool duo_turbo_quest_validate_no_fp8(
    CascadeKvPrecision precision = CascadeKvPrecision::Turbo3BitVQ8K) noexcept {
    return !is_forbidden_fp8_precision(precision) && duo_turbo_quest_fp8_env_clean();
}

inline bool duo_turbo_quest_enabled() noexcept {
    return duo_turbo_quest_fp8_env_clean() &&
           !sota_common::runtime_invariants_violated() &&
           sota_common::env_flag_enabled(kDuoTurboQuestEnvVar);
}

inline constexpr uint64_t dtq_bytes_per_token_fp16(uint32_t head_dim) noexcept {
    return static_cast<uint64_t>(head_dim) * 4ULL;
}

inline constexpr uint64_t dtq_bytes_per_token_hot_q8(uint32_t head_dim, uint32_t rope_dim) noexcept {
    if (head_dim == 0U) return 0ULL;
    const uint32_t eff_rope = (rope_dim > head_dim) ? head_dim : rope_dim;
    const uint32_t q8_k_dim = head_dim - eff_rope;
    const uint64_t k_bytes = static_cast<uint64_t>(eff_rope) * 2ULL +
                             static_cast<uint64_t>(q8_k_dim) + (q8_k_dim > 0U ? 4ULL : 0ULL);
    return k_bytes + static_cast<uint64_t>(head_dim) + 4ULL;
}

inline constexpr uint64_t dtq_bytes_per_token_warm_turbo3(uint32_t head_dim) noexcept {
    if (head_dim == 0U) return 0ULL;
    const uint64_t k_bytes = static_cast<uint64_t>(head_dim) + 4ULL;
    const uint64_t v_packed = (static_cast<uint64_t>(head_dim) * 3ULL + 7ULL) / 8ULL;
    const uint64_t v_groups = (static_cast<uint64_t>(head_dim) + 63ULL) / 64ULL;
    return k_bytes + v_packed + v_groups * 4ULL;
}

inline constexpr uint64_t dtq_quest_meta_bytes_per_page(uint32_t head_dim) noexcept {
    return static_cast<uint64_t>(head_dim) * 4ULL;
}

struct CascadeModelGeometry {
    uint32_t num_layers                    = 32U;
    uint32_t num_kv_heads                  = 8U;
    uint32_t head_dim                      = 128U;
    uint32_t rope_dim                      = 32U;
    uint32_t page_size                     = 64U;
    double retrieval_head_ratio            = 0.25;
    uint32_t min_retrieval_heads_per_layer = 1U;
};

struct CascadeBudgetRequest {
    uint64_t context_len                   = kDtqMaxContextTokens;
    CascadeModelGeometry geometry{};
    uint64_t primary_vram_bytes            = kDtqRx7800XtVramBytes;
    uint64_t secondary_vram_bytes          = 0ULL;
    uint64_t pinned_ram_bytes              = kDtqDefaultPinnedRamBytes;
    uint64_t reserved_primary_vram_bytes   = 10ULL * kDtqGiB;
    uint64_t reserved_secondary_vram_bytes = 0ULL;
    uint32_t sink_pages                    = 2U;
    uint32_t recent_pages                  = 16U;
    uint32_t hot_importance_pages          = 32U;
    double warm_gpu_fill_ratio             = 0.90;
    double quest_active_warm_ratio         = 0.25;
    double quest_active_cold_ratio         = 0.04;
    CascadeKvPrecision requested_precision = CascadeKvPrecision::Turbo3BitVQ8K;
};

struct CascadeBudgetPlan {
    bool valid            = false;
    bool fp8_rejected     = false;
    bool fits_without_ssd = false;
    bool dual_gpu_active  = false;

    uint32_t total_heads     = 0U;
    uint32_t retrieval_heads = 0U;
    uint32_t streaming_heads = 0U;

    uint64_t total_pages_per_head = 0ULL;

    uint64_t tier0_streaming_pages_per_head      = 0ULL;
    uint64_t tier1_hot_pages_per_head            = 0ULL;
    uint64_t tier2_warm_primary_pages_per_head   = 0ULL;
    uint64_t tier2_warm_secondary_pages_per_head = 0ULL;
    uint64_t tier2_warm_total_pages_per_head     = 0ULL;
    uint64_t tier3_cold_ram_pages_per_head       = 0ULL;
    uint64_t unplaced_overflow_pages_per_head    = 0ULL;

    uint64_t tier0_total_pages           = 0ULL;
    uint64_t tier1_total_pages           = 0ULL;
    uint64_t tier2_primary_total_pages   = 0ULL;
    uint64_t tier2_secondary_total_pages = 0ULL;
    uint64_t tier3_total_pages           = 0ULL;

    uint64_t primary_vram_kv_bytes      = 0ULL;
    uint64_t primary_vram_total_bytes   = 0ULL;
    uint64_t secondary_vram_kv_bytes    = 0ULL;
    uint64_t secondary_vram_total_bytes = 0ULL;
    uint64_t pinned_ram_kv_bytes        = 0ULL;
    uint64_t quest_index_bytes          = 0ULL;
    uint64_t total_kv_bytes             = 0ULL;
    uint64_t baseline_fp16_kv_bytes     = 0ULL;
    uint64_t ssd_spill_bytes            = 0ULL;

    uint64_t baseline_fp16_decode_bytes   = 0ULL;
    uint64_t cascade_decode_bytes         = 0ULL;
    double decode_bandwidth_reduction_pct = 0.0;
    double kv_memory_compression_ratio    = 0.0;
};

inline CascadeBudgetPlan solve_cascade_budget(const CascadeBudgetRequest& req) noexcept {
    using namespace duo_turbo_quest_detail;
    using sota_common::saturating_add_u64;
    using sota_common::saturating_mul_u64;

    CascadeBudgetPlan plan{};
    if (!duo_turbo_quest_validate_no_fp8(req.requested_precision)) {
        plan.fp8_rejected = true;
        return plan;
    }

    const auto& g = req.geometry;
    if (g.num_layers == 0U || g.num_kv_heads == 0U || g.head_dim == 0U ||
        g.head_dim > kDtqMaxHeadDim || g.page_size == 0U ||
        !std::isfinite(g.retrieval_head_ratio) || !std::isfinite(req.warm_gpu_fill_ratio) ||
        !std::isfinite(req.quest_active_warm_ratio) || !std::isfinite(req.quest_active_cold_ratio)) {
        return plan;
    }

    const uint64_t total_heads_u64 =
        saturating_mul_u64(static_cast<uint64_t>(g.num_layers), static_cast<uint64_t>(g.num_kv_heads));
    if (total_heads_u64 == 0ULL || total_heads_u64 > static_cast<uint64_t>(kDtqMaxTotalHeads)) {
        return plan;
    }

    plan.valid = true;
    plan.total_heads = static_cast<uint32_t>(total_heads_u64);

    const double clamped_ret_ratio = clamp_unit_finite(g.retrieval_head_ratio, 0.25);
    const uint32_t min_per_layer = std::min<uint32_t>(g.min_retrieval_heads_per_layer, g.num_kv_heads);
    const uint64_t min_ret_total =
        saturating_mul_u64(static_cast<uint64_t>(g.num_layers), static_cast<uint64_t>(min_per_layer));
    uint64_t target_ret = static_cast<uint64_t>(
        std::ceil(static_cast<double>(plan.total_heads) * clamped_ret_ratio));
    target_ret = std::clamp(target_ret, min_ret_total, total_heads_u64);
    plan.retrieval_heads = static_cast<uint32_t>(target_ret);
    plan.streaming_heads = plan.total_heads - plan.retrieval_heads;

    if (req.context_len == 0ULL) {
        plan.fits_without_ssd = (req.reserved_primary_vram_bytes <= req.primary_vram_bytes) &&
                                (req.reserved_secondary_vram_bytes <= req.secondary_vram_bytes);
        plan.primary_vram_total_bytes = req.reserved_primary_vram_bytes;
        plan.secondary_vram_total_bytes = req.reserved_secondary_vram_bytes;
        plan.dual_gpu_active = (req.secondary_vram_bytes > req.reserved_secondary_vram_bytes);
        return plan;
    }

    const uint64_t total_pages = ceil_div_u64(req.context_len, static_cast<uint64_t>(g.page_size));
    plan.total_pages_per_head = total_pages;

    const uint64_t ps = static_cast<uint64_t>(g.page_size);
    const uint64_t page_fp16 = saturating_mul_u64(ps, dtq_bytes_per_token_fp16(g.head_dim));
    const uint64_t page_hot  = saturating_mul_u64(ps, dtq_bytes_per_token_hot_q8(g.head_dim, g.rope_dim));
    const uint64_t page_warm = saturating_mul_u64(ps, dtq_bytes_per_token_warm_turbo3(g.head_dim));
    const uint64_t page_meta = dtq_quest_meta_bytes_per_page(g.head_dim);
    const uint64_t page_cold = saturating_add_u64(page_warm, page_meta);

    plan.baseline_fp16_kv_bytes = saturating_mul_u64(
        saturating_mul_u64(static_cast<uint64_t>(plan.total_heads), total_pages), page_fp16);
    plan.baseline_fp16_decode_bytes = plan.baseline_fp16_kv_bytes;

    uint64_t rem_primary = (req.primary_vram_bytes > req.reserved_primary_vram_bytes)
                               ? (req.primary_vram_bytes - req.reserved_primary_vram_bytes)
                               : 0ULL;
    uint64_t rem_secondary = (req.secondary_vram_bytes > req.reserved_secondary_vram_bytes)
                                 ? (req.secondary_vram_bytes - req.reserved_secondary_vram_bytes)
                                 : 0ULL;
    plan.dual_gpu_active = (rem_secondary > 0ULL);
    uint64_t rem_ram = req.pinned_ram_bytes;

    // Tier 0: StreamingRingVram
    const uint64_t stream_window_pages =
        std::min<uint64_t>(total_pages, saturating_add_u64(req.sink_pages, req.recent_pages));
    uint64_t tier0_unplaced_bytes = 0ULL;
    if (plan.streaming_heads > 0U && stream_window_pages > 0ULL) {
        const uint64_t per_page_stream =
            saturating_mul_u64(static_cast<uint64_t>(plan.streaming_heads), page_hot);
        const uint64_t placed = std::min<uint64_t>(
            stream_window_pages, (per_page_stream > 0ULL) ? (rem_primary / per_page_stream) : 0ULL);
        plan.tier0_streaming_pages_per_head = placed;
        plan.tier0_total_pages = saturating_mul_u64(static_cast<uint64_t>(plan.streaming_heads), placed);
        const uint64_t bytes = saturating_mul_u64(placed, per_page_stream);
        rem_primary -= bytes;
        plan.primary_vram_kv_bytes = saturating_add_u64(plan.primary_vram_kv_bytes, bytes);
        if (placed < stream_window_pages) {
            tier0_unplaced_bytes = saturating_mul_u64(stream_window_pages - placed, per_page_stream);
        }
    }

    // Tiers 1..3 for Retrieval heads
    if (plan.retrieval_heads > 0U) {
        const uint64_t ret_heads = static_cast<uint64_t>(plan.retrieval_heads);
        const uint64_t hot_target = std::min<uint64_t>(
            total_pages,
            saturating_add_u64(saturating_add_u64(req.sink_pages, req.recent_pages),
                               req.hot_importance_pages));

        const uint64_t hot_step = saturating_mul_u64(ret_heads, page_hot);
        const uint64_t placed_hot = std::min<uint64_t>(hot_target, (hot_step > 0ULL) ? (rem_primary / hot_step) : 0ULL);
        plan.tier1_hot_pages_per_head = placed_hot;
        plan.tier1_total_pages = saturating_mul_u64(ret_heads, placed_hot);
        const uint64_t tier1_bytes = saturating_mul_u64(placed_hot, hot_step);
        rem_primary -= tier1_bytes;
        plan.primary_vram_kv_bytes = saturating_add_u64(plan.primary_vram_kv_bytes, tier1_bytes);

        uint64_t rem_ret = total_pages - placed_hot;
        const double warm_fill = clamp_unit_finite(req.warm_gpu_fill_ratio, 0.90);
        const uint64_t warm_step = saturating_mul_u64(ret_heads, page_warm);

        auto place_warm = [&](uint64_t& rem_vram, uint64_t& out_per_head,
                              uint64_t& out_total, uint64_t& out_vram_kv) noexcept {
            if (rem_ret == 0ULL || rem_vram == 0ULL || warm_step == 0ULL) return;
            const uint64_t placed = std::min(rem_ret, scale_u64(rem_vram, warm_fill, false) / warm_step);
            out_per_head = placed;
            out_total = saturating_mul_u64(ret_heads, placed);
            const uint64_t bytes = saturating_mul_u64(placed, warm_step);
            rem_vram -= bytes;
            out_vram_kv = saturating_add_u64(out_vram_kv, bytes);
            rem_ret -= placed;
        };

        place_warm(rem_primary, plan.tier2_warm_primary_pages_per_head,
                   plan.tier2_primary_total_pages, plan.primary_vram_kv_bytes);
        place_warm(rem_secondary, plan.tier2_warm_secondary_pages_per_head,
                   plan.tier2_secondary_total_pages, plan.secondary_vram_kv_bytes);

        plan.tier2_warm_total_pages_per_head = saturating_add_u64(
            plan.tier2_warm_primary_pages_per_head, plan.tier2_warm_secondary_pages_per_head);

        if (rem_ret > 0ULL && page_cold > 0ULL) {
            const uint64_t cold_step = saturating_mul_u64(ret_heads, page_cold);
            const uint64_t placed = std::min<uint64_t>(rem_ret, (cold_step > 0ULL) ? (rem_ram / cold_step) : 0ULL);
            plan.tier3_cold_ram_pages_per_head = placed;
            plan.tier3_total_pages = saturating_mul_u64(ret_heads, placed);
            const uint64_t bytes = saturating_mul_u64(placed, cold_step);
            rem_ram -= bytes;
            plan.pinned_ram_kv_bytes = saturating_add_u64(plan.pinned_ram_kv_bytes, bytes);
            plan.quest_index_bytes = saturating_mul_u64(plan.tier3_total_pages, page_meta);
            rem_ret -= placed;
        }

        plan.unplaced_overflow_pages_per_head = rem_ret;
        if (rem_ret > 0ULL) {
            plan.ssd_spill_bytes = saturating_add_u64(
                plan.ssd_spill_bytes,
                saturating_mul_u64(saturating_mul_u64(ret_heads, rem_ret), page_cold));
        }
    }

    if (tier0_unplaced_bytes > 0ULL) {
        plan.ssd_spill_bytes = saturating_add_u64(plan.ssd_spill_bytes, tier0_unplaced_bytes);
    }

    plan.primary_vram_total_bytes =
        saturating_add_u64(req.reserved_primary_vram_bytes, plan.primary_vram_kv_bytes);
    plan.secondary_vram_total_bytes =
        saturating_add_u64(req.reserved_secondary_vram_bytes, plan.secondary_vram_kv_bytes);
    plan.total_kv_bytes = saturating_add_u64(
        saturating_add_u64(plan.primary_vram_kv_bytes, plan.secondary_vram_kv_bytes),
        plan.pinned_ram_kv_bytes);

    plan.fits_without_ssd =
        (plan.ssd_spill_bytes == 0ULL) &&
        (plan.unplaced_overflow_pages_per_head == 0ULL) &&
        (plan.primary_vram_total_bytes <= req.primary_vram_bytes) &&
        (plan.secondary_vram_total_bytes <= req.secondary_vram_bytes) &&
        (plan.pinned_ram_kv_bytes <= req.pinned_ram_bytes);

    if (plan.total_kv_bytes > 0ULL && plan.baseline_fp16_kv_bytes > 0ULL) {
        plan.kv_memory_compression_ratio =
            static_cast<double>(plan.baseline_fp16_kv_bytes) / static_cast<double>(plan.total_kv_bytes);
    }

    const double active_warm = clamp_unit_finite(req.quest_active_warm_ratio, 0.25);
    const double active_cold = clamp_unit_finite(req.quest_active_cold_ratio, 0.04);
    const uint64_t bw_tier0 = saturating_mul_u64(plan.tier0_total_pages, page_hot);
    const uint64_t bw_tier1 = saturating_mul_u64(plan.tier1_total_pages, page_hot);
    const uint64_t tier2_all = saturating_add_u64(plan.tier2_primary_total_pages, plan.tier2_secondary_total_pages);
    const uint64_t bw_tier2 = scale_u64(saturating_mul_u64(tier2_all, page_warm), active_warm, true);
    const uint64_t bw_tier3 = saturating_add_u64(
        plan.quest_index_bytes,
        scale_u64(saturating_mul_u64(plan.tier3_total_pages, page_warm), active_cold, true));

    plan.cascade_decode_bytes = saturating_add_u64(
        saturating_add_u64(bw_tier0, bw_tier1), saturating_add_u64(bw_tier2, bw_tier3));

    if (plan.baseline_fp16_decode_bytes > 0ULL && plan.cascade_decode_bytes < plan.baseline_fp16_decode_bytes) {
        plan.decode_bandwidth_reduction_pct =
            (static_cast<double>(plan.baseline_fp16_decode_bytes - plan.cascade_decode_bytes) /
             static_cast<double>(plan.baseline_fp16_decode_bytes)) * 100.0;
    }
    return plan;
}

struct CascadePageDescriptor {
    uint32_t page_id             = 0U;
    CascadeTier tier             = CascadeTier::HotQ8Vram;
    CascadeDeviceTarget device   = CascadeDeviceTarget::PrimaryVramRx7800Xt;
    CascadeKvPrecision precision = CascadeKvPrecision::RopeFp16Q8_0;
    double importance_score      = 0.0;
    uint32_t token_count         = 0U;
    bool has_quest_bounds        = false;
};

struct QuestPromotedPage {
    uint32_t page_id        = 0U;
    double quest_score      = 0.0;
    uint64_t transfer_bytes = 0ULL;
};

struct QuestPromotionResult {
    bool valid                  = false;
    bool fp8_rejected           = false;
    double adaptive_threshold   = 0.0;
    uint32_t cold_pages_scanned = 0U;
    uint64_t total_gather_bytes = 0ULL;
    std::vector<QuestPromotedPage> promoted_pages;
};

class DuoTurboQuestCascade {
 public:
    explicit DuoTurboQuestCascade(const CascadeBudgetRequest& req = CascadeBudgetRequest{}) {
        configure(req);
    }

    bool configure(const CascadeBudgetRequest& req) {
        valid_ = false;
        fp8_rejected_ = false;
        heads_.clear();

        const CascadeBudgetPlan plan = solve_cascade_budget(req);
        if (!plan.valid) {
            fp8_rejected_ = plan.fp8_rejected;
            return false;
        }

        req_ = req;
        plan_ = plan;
        heads_.resize(plan_.total_heads);

        const uint32_t base_ret = plan_.retrieval_heads / req_.geometry.num_layers;
        const uint32_t extra_ret = plan_.retrieval_heads % req_.geometry.num_layers;
        for (uint32_t l = 0U; l < req_.geometry.num_layers; ++l) {
            const uint32_t layer_ret = base_ret + ((l < extra_ret) ? 1U : 0U);
            for (uint32_t h = 0U; h < req_.geometry.num_kv_heads; ++h) {
                auto& hs = heads_[head_index(l, h)];
                hs.role = (h < layer_ret) ? CascadeHeadRole::Retrieval : CascadeHeadRole::Streaming;
                hs.gate_score = (h < layer_ret) ? 1.0 : 0.0;
            }
        }
        valid_ = true;
        return true;
    }

    bool valid() const noexcept { return valid_; }
    bool fp8_rejected() const noexcept { return fp8_rejected_; }
    const CascadeBudgetPlan& budget_plan() const noexcept { return plan_; }
    const CascadeBudgetRequest& request() const noexcept { return req_; }

    bool set_head_role(uint32_t layer, uint32_t head, CascadeHeadRole role,
                       double gate_score = 1.0) noexcept {
        if (!valid_ || !in_bounds_head(layer, head) || !std::isfinite(gate_score)) return false;
        auto& hs = heads_[head_index(layer, head)];
        hs.role = role;
        hs.gate_score = duo_turbo_quest_detail::clamp_unit_finite(gate_score, 0.0);
        return true;
    }

    CascadeHeadRole head_role(uint32_t layer, uint32_t head) const noexcept {
        if (!valid_ || !in_bounds_head(layer, head)) return CascadeHeadRole::Streaming;
        return heads_[head_index(layer, head)].role;
    }

    bool upsert_page(uint32_t layer, uint32_t head, uint32_t page_id, double importance_score,
                     uint32_t token_count = 0U) {
        if (!valid_ || !in_bounds_head(layer, head) || !std::isfinite(importance_score)) return false;
        auto& pg = find_or_create_page(heads_[head_index(layer, head)], page_id);
        pg.desc.importance_score = importance_score;
        pg.desc.token_count = (token_count > 0U) ? std::min(token_count, req_.geometry.page_size)
                                                 : req_.geometry.page_size;
        return true;
    }

    bool append_key_to_page(uint32_t layer, uint32_t head, uint32_t page_id,
                            std::span<const float> key_vec) {
        if (!valid_ || !in_bounds_head(layer, head)) return false;
        const uint32_t d = req_.geometry.head_dim;
        if (key_vec.size() != static_cast<std::size_t>(d) ||
            !duo_turbo_quest_detail::is_finite_span(key_vec)) {
            return false;
        }
        auto& pg = find_or_create_page(heads_[head_index(layer, head)], page_id);
        if (!pg.desc.has_quest_bounds) {
            pg.k_min.assign(key_vec.begin(), key_vec.end());
            pg.k_max.assign(key_vec.begin(), key_vec.end());
            pg.desc.has_quest_bounds = true;
            if (pg.desc.token_count == 0U) pg.desc.token_count = 1U;
        } else {
            for (uint32_t i = 0U; i < d; ++i) {
                if (key_vec[i] < pg.k_min[i]) pg.k_min[i] = key_vec[i];
                if (key_vec[i] > pg.k_max[i]) pg.k_max[i] = key_vec[i];
            }
            if (pg.desc.token_count < req_.geometry.page_size) ++pg.desc.token_count;
        }
        return true;
    }

    bool classify_head_pages(uint32_t layer, uint32_t head) {
        if (!duo_turbo_quest_validate_no_fp8(req_.requested_precision) ||
            !valid_ || !in_bounds_head(layer, head)) {
            return false;
        }
        auto& hs = heads_[head_index(layer, head)];
        if (hs.pages.empty()) return true;

        uint32_t max_page_id = 0U;
        for (const auto& pg : hs.pages) {
            if (pg.desc.page_id > max_page_id) max_page_id = pg.desc.page_id;
        }
        const uint64_t sink_end = static_cast<uint64_t>(req_.sink_pages);
        const uint64_t max_plus_1 = static_cast<uint64_t>(max_page_id) + 1ULL;
        const uint64_t recent_start = (max_plus_1 > static_cast<uint64_t>(req_.recent_pages))
                                          ? (max_plus_1 - static_cast<uint64_t>(req_.recent_pages))
                                          : 0ULL;

        if (hs.role == CascadeHeadRole::Streaming) {
            for (auto& pg : hs.pages) {
                const uint64_t pid = static_cast<uint64_t>(pg.desc.page_id);
                const bool in_ring = (pid < sink_end) || (pid >= recent_start);
                pg.desc.tier = CascadeTier::StreamingRingVram;
                pg.desc.precision = CascadeKvPrecision::StreamingRingQ8;
                pg.desc.device = in_ring ? CascadeDeviceTarget::PrimaryVramRx7800Xt
                                         : CascadeDeviceTarget::EvictedStreaming;
            }
            return true;
        }

        middle_scratch_.clear();
        if (middle_scratch_.capacity() < hs.pages.size()) {
            middle_scratch_.reserve(hs.pages.size());
        }
        uint64_t pinned_count = 0ULL;

        for (std::size_t idx = 0U; idx < hs.pages.size(); ++idx) {
            auto& pg = hs.pages[idx];
            const uint64_t pid = static_cast<uint64_t>(pg.desc.page_id);
            if ((pid < sink_end) || (pid >= recent_start)) {
                ++pinned_count;
                pg.desc.tier = CascadeTier::HotQ8Vram;
                pg.desc.device = CascadeDeviceTarget::PrimaryVramRx7800Xt;
                pg.desc.precision = CascadeKvPrecision::RopeFp16Q8_0;
            } else {
                middle_scratch_.push_back(idx);
            }
        }

        std::sort(middle_scratch_.begin(), middle_scratch_.end(),
                  [&](std::size_t a, std::size_t b) {
                      const double sa = hs.pages[a].desc.importance_score;
                      const double sb = hs.pages[b].desc.importance_score;
                      return (sa != sb) ? (sa > sb) : (hs.pages[a].desc.page_id > hs.pages[b].desc.page_id);
                  });

        const uint64_t hot_mid_cap =
            (plan_.tier1_hot_pages_per_head > pinned_count)
                ? std::min<uint64_t>(req_.hot_importance_pages, plan_.tier1_hot_pages_per_head - pinned_count)
                : 0ULL;
        const uint64_t warm_pri_end =
            sota_common::saturating_add_u64(hot_mid_cap, plan_.tier2_warm_primary_pages_per_head);
        const uint64_t warm_sec_end =
            sota_common::saturating_add_u64(warm_pri_end, plan_.tier2_warm_secondary_pages_per_head);

        for (std::size_t rank = 0U; rank < middle_scratch_.size(); ++rank) {
            auto& pg = hs.pages[middle_scratch_[rank]];
            const uint64_t r = static_cast<uint64_t>(rank);
            if (r < hot_mid_cap) {
                pg.desc.tier = CascadeTier::HotQ8Vram;
                pg.desc.device = CascadeDeviceTarget::PrimaryVramRx7800Xt;
                pg.desc.precision = CascadeKvPrecision::RopeFp16Q8_0;
            } else if (r < warm_pri_end) {
                pg.desc.tier = CascadeTier::WarmTurbo3BitGpu;
                pg.desc.device = CascadeDeviceTarget::PrimaryVramRx7800Xt;
                pg.desc.precision = CascadeKvPrecision::Turbo3BitVQ8K;
            } else if (r < warm_sec_end) {
                pg.desc.tier = CascadeTier::WarmTurbo3BitGpu;
                pg.desc.device = CascadeDeviceTarget::SecondaryVramRtx3060Sm86;
                pg.desc.precision = CascadeKvPrecision::Turbo3BitVQ8K;
            } else {
                pg.desc.tier = CascadeTier::ColdQuestPinnedRam;
                pg.desc.device = CascadeDeviceTarget::PinnedDdr5Ram;
                pg.desc.precision = CascadeKvPrecision::ArchivalTurbo3BitVQ8K;
            }
        }
        return true;
    }

    bool get_page_descriptor(uint32_t layer, uint32_t head, uint32_t page_id,
                             CascadePageDescriptor& out) const noexcept {
        if (!valid_ || !in_bounds_head(layer, head)) return false;
        for (const auto& pg : heads_[head_index(layer, head)].pages) {
            if (pg.desc.page_id == page_id) {
                out = pg.desc;
                return true;
            }
        }
        return false;
    }

    static double compute_quest_upper_bound(std::span<const float> query,
                                            std::span<const float> k_min,
                                            std::span<const float> k_max) noexcept {
        if (query.empty() || query.size() != k_min.size() || query.size() != k_max.size()) {
            return -std::numeric_limits<double>::infinity();
        }
        double acc = 0.0;
        for (std::size_t i = 0U; i < query.size(); ++i) {
            const float q = query[i], lo = k_min[i], hi = k_max[i];
            if (!std::isfinite(q) || !std::isfinite(lo) || !std::isfinite(hi)) {
                return -std::numeric_limits<double>::infinity();
            }
            const double p_lo = static_cast<double>(q) * static_cast<double>(lo);
            const double p_hi = static_cast<double>(q) * static_cast<double>(hi);
            acc += (p_lo > p_hi) ? p_lo : p_hi;
        }
        return std::isfinite(acc) ? acc : -std::numeric_limits<double>::infinity();
    }

    QuestPromotionResult select_and_promote_cold_pages(
        uint32_t layer, uint32_t head, std::span<const float> query,
        double adaptive_threshold, uint32_t max_promote_pages = 32U) const {
        QuestPromotionResult res{};
        if (!duo_turbo_quest_validate_no_fp8(req_.requested_precision)) {
            res.fp8_rejected = true;
            return res;
        }
        if (!valid_ || !in_bounds_head(layer, head) || !std::isfinite(adaptive_threshold) ||
            query.size() != static_cast<std::size_t>(req_.geometry.head_dim) ||
            !duo_turbo_quest_detail::is_finite_span(query)) {
            return res;
        }

        res.valid = true;
        res.adaptive_threshold = adaptive_threshold;
        const auto& hs = heads_[head_index(layer, head)];
        if (hs.role == CascadeHeadRole::Streaming || max_promote_pages == 0U) return res;

        const uint64_t bpt_warm = dtq_bytes_per_token_warm_turbo3(req_.geometry.head_dim);
        res.promoted_pages.reserve(std::min<std::size_t>(hs.pages.size(), static_cast<std::size_t>(max_promote_pages)));
        for (const auto& pg : hs.pages) {
            if (pg.desc.tier != CascadeTier::ColdQuestPinnedRam || !pg.desc.has_quest_bounds) continue;
            ++res.cold_pages_scanned;
            const double score = compute_quest_upper_bound(query, pg.k_min, pg.k_max);
            if (std::isfinite(score) && score >= adaptive_threshold) {
                const uint64_t xfer = sota_common::saturating_mul_u64(
                    static_cast<uint64_t>(pg.desc.token_count), bpt_warm);
                res.promoted_pages.push_back(QuestPromotedPage{pg.desc.page_id, score, xfer});
            }
        }

        auto cmp = [](const QuestPromotedPage& a, const QuestPromotedPage& b) noexcept {
            return (a.quest_score != b.quest_score) ? (a.quest_score > b.quest_score)
                                                    : (a.page_id < b.page_id);
        };
        const std::size_t k = static_cast<std::size_t>(max_promote_pages);
        if (res.promoted_pages.size() > k) {
            std::partial_sort(res.promoted_pages.begin(), res.promoted_pages.begin() + static_cast<std::ptrdiff_t>(k),
                              res.promoted_pages.end(), cmp);
            res.promoted_pages.resize(k);
        } else {
            std::sort(res.promoted_pages.begin(), res.promoted_pages.end(), cmp);
        }
        for (const auto& c : res.promoted_pages) {
            res.total_gather_bytes = sota_common::saturating_add_u64(res.total_gather_bytes, c.transfer_bytes);
        }
        return res;
    }

 private:
    struct PageRecord {
        CascadePageDescriptor desc{};
        std::vector<float> k_min;
        std::vector<float> k_max;
    };

    struct HeadState {
        CascadeHeadRole role = CascadeHeadRole::Streaming;
        double gate_score    = 0.0;
        std::vector<PageRecord> pages;
    };

    bool in_bounds_head(uint32_t layer, uint32_t head) const noexcept {
        return layer < req_.geometry.num_layers && head < req_.geometry.num_kv_heads;
    }

    std::size_t head_index(uint32_t layer, uint32_t head) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(req_.geometry.num_kv_heads) +
               static_cast<std::size_t>(head);
    }

    static PageRecord& find_or_create_page(HeadState& hs, uint32_t page_id) {
        for (auto& pg : hs.pages) {
            if (pg.desc.page_id == page_id) return pg;
        }
        PageRecord rec{};
        rec.desc.page_id = page_id;
        hs.pages.push_back(std::move(rec));
        return hs.pages.back();
    }

    CascadeBudgetRequest req_{};
    CascadeBudgetPlan plan_{};
    std::vector<HeadState> heads_;
    std::vector<std::size_t> middle_scratch_;
    bool valid_        = false;
    bool fp8_rejected_ = false;
};

}  // namespace strata::core

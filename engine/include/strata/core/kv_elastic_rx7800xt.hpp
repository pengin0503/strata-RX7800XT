// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/kv_elastic_rx7800xt.hpp
//
// 3-Tier Elastic Context Auto-Growth Planner for RX 7800 XT (Dual-OS).
// Ported and adapted from XeStrata (xe0.2.23-3 @ 4fab388, commit 7c483f4):
//   - include/strata/core/kv_elastic.hpp
//   - include/strata/core/kv_grow_hold.hpp
//   - include/strata/core/context_fit.hpp
//
// Guarantees:
//   1. Strict opt-in default OFF (`opt_in_enabled = false`).
//   2. Strict 0-SSD invariant (`allow_ssd_spill = false`, rejected on `mix-s`).
//   3. Initial 16K cell start with in-place grow/shrink step planning up to
//      the RX 7800 XT OS safe ceiling (256K on Ubuntu Display/Headless, OOM-safe
//      clamped on Windows 11 WDDM).
//   4. 3-Tier backend routing:
//      - Tier 1 (2 MiB VMM): VMM KV pool <-> ExpertCache fast remap (Ubuntu ROCm)
//      - Tier 2 (64 KiB VMM): VMM KV pool + pieced ExpertCache (TLB thrash avoidance)
//      - Tier 3 (Non-VMM fallback): release-before-alloc (1.00x peak) + graph epoch bump (WDDM)
//   5. Grow-hold guard (Auto follows VMM large pages; ForceOn / ForceOff overrides).
#pragma once

#include "strata/core/context_fit_rx7800xt.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace strata::core {

constexpr int64_t kRx7800XtDefaultInitialCells = 16384;   // 16K cells
constexpr int64_t kRx7800XtDefaultMaxCells     = 262144;  // 256K cells
constexpr int64_t kRx7800XtDefaultStepCells    = 16384;   // 16K grow/shrink step
constexpr int64_t kRx7800XtDefaultFitStepCells = 1024;    // 1K context_that_fits alignment
constexpr uint64_t kRx7800XtVmm2MiBGranularity = 2ULL * kRx7800XtMiB;
constexpr uint64_t kRx7800XtVmm64KiBGranularity = 64ULL * kRx7800XtKiB;

/// 3-Tier elastic KV memory management strategy (XeStrata commit 7c483f4).
enum class ElasticTier : uint8_t {
    Disabled            = 0,  ///< Strict opt-in default OFF
    Tier1Vmm2MiB        = 1,  ///< 2 MiB VMM KV pool <-> VMM ExpertCache fast remap
    Tier2Vmm64KiBPieced = 2,  ///< 64 KiB VMM KV pool + 256-384 MiB pieced USM ExpertCache
    Tier3NonVmmRealloc  = 3,  ///< Non-VMM fallback: release-before-alloc (1.00x peak) + graph epoch bump
};

/// Grow-hold policy ported from XeStrata `kv_grow_hold.hpp`.
enum class KvGrowHoldMode : uint8_t {
    Auto     = 0,  ///< Hold when VMM maps large (>= 2 MiB) pages, release on small (64 KiB) pages
    ForceOff = 1,  ///< Never hold parked conversation cells
    ForceOn  = 2,  ///< Always hold parked conversation cells
};

/// Parse `KV_GROW_HOLD` style environment value ("0", "1", "auto", nullptr).
inline bool kv_grow_hold_from_env_str(const char* v, bool vmm_large_pages) noexcept {
    if (v != nullptr && v[0] != '\0' && v[0] != 'a' && v[0] != 'A') {
        if (std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0) return true;
        if (std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0) return false;
        return std::strtol(v, nullptr, 10) != 0;
    }
    return vmm_large_pages;
}

inline bool resolve_kv_grow_hold(KvGrowHoldMode mode,
                                 bool vmm_large_pages,
                                 const char* env_override = nullptr) noexcept {
    if (env_override != nullptr && env_override[0] != '\0') {
        return kv_grow_hold_from_env_str(env_override, vmm_large_pages);
    }
    switch (mode) {
        case KvGrowHoldMode::ForceOff: return false;
        case KvGrowHoldMode::ForceOn:  return true;
        case KvGrowHoldMode::Auto:     return vmm_large_pages;
    }
    return false;
}

/// Ported from XeStrata `kv_elastic.hpp`: round `cells` up to next multiple of `step` (at least `step`).
inline int64_t kv_elastic_target(int64_t cells, int64_t step) noexcept {
    if (step <= 0) return (std::max<int64_t>)(0, cells);
    if (cells <= 0) return step;
    const int64_t blocks = (cells - 1) / step + 1;
    const int64_t max_i64 = (std::numeric_limits<int64_t>::max)();
    if (blocks > max_i64 / step) return (max_i64 / step) * step;
    return (std::max<int64_t>)(step, blocks * step);
}

/// Ported from XeStrata `kv_elastic.hpp`: number of VMM chunks covering `bytes` at `granularity_bytes`.
inline int64_t kv_elastic_chunks(uint64_t bytes,
                                 uint64_t granularity_bytes = kRx7800XtVmm2MiBGranularity) noexcept {
    if (bytes == 0 || granularity_bytes == 0) return 0;
    const uint64_t chunks = (bytes - 1ULL) / granularity_bytes + 1ULL;
    const uint64_t max_i64 = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
    return static_cast<int64_t>((std::min)(chunks, max_i64));
}

/// Self-contained virtual chunk mapper modeling XeStrata `VmmRange` + `kv_elastic_{need,map,unmap}`.
class ElasticChunkRange {
public:
    ElasticChunkRange() = default;
    ElasticChunkRange(int64_t total_chunks, uint64_t granularity_bytes)
        : granularity_bytes_(granularity_bytes > 0 ? granularity_bytes : kRx7800XtVmm2MiBGranularity),
          mapped_(static_cast<size_t>(std::max<int64_t>(0, total_chunks)), 0u) {}

    int64_t chunks() const noexcept { return static_cast<int64_t>(mapped_.size()); }
    uint64_t granularity_bytes() const noexcept { return granularity_bytes_; }

    bool mapped(int64_t idx) const noexcept {
        if (idx < 0 || idx >= chunks()) return false;
        return mapped_[static_cast<size_t>(idx)] != 0u;
    }

    int64_t mapped_count() const noexcept {
        int64_t n = 0;
        for (uint8_t v : mapped_) n += (v != 0u ? 1 : 0);
        return n;
    }

    uint64_t mapped_bytes() const noexcept {
        return static_cast<uint64_t>(mapped_count()) * granularity_bytes_;
    }

    int64_t need(int64_t lo, int64_t hi) const noexcept {
        const int64_t clamped_lo = (std::max<int64_t>)(0, lo);
        const int64_t clamped_hi = (std::min<int64_t>)(hi, chunks());
        int64_t n = 0;
        for (int64_t c = clamped_lo; c < clamped_hi; ++c) {
            if (!mapped(c)) ++n;
        }
        return n;
    }

    template <class Take>
    bool map_range(int64_t lo, int64_t hi, const Take& take) {
        const int64_t clamped_lo = (std::max<int64_t>)(0, lo);
        const int64_t clamped_hi = (std::min<int64_t>)(hi, chunks());
        std::vector<int64_t> fresh;
        for (int64_t c = clamped_lo; c < clamped_hi; ++c) {
            if (!mapped(c)) fresh.push_back(c);
        }
        if (fresh.empty()) return true;
        if (!take(static_cast<int64_t>(fresh.size()))) return false;
        for (int64_t c : fresh) {
            mapped_[static_cast<size_t>(c)] = 1u;
        }
        return true;
    }

    template <class Give>
    int64_t unmap_range(int64_t lo, int64_t hi, const Give& give) {
        const int64_t clamped_lo = (std::max<int64_t>)(0, lo);
        const int64_t clamped_hi = (std::min<int64_t>)(hi, chunks());
        int64_t n = 0;
        for (int64_t c = clamped_lo; c < clamped_hi; ++c) {
            if (mapped(c)) {
                mapped_[static_cast<size_t>(c)] = 0u;
                ++n;
            }
        }
        if (n > 0) give(n);
        return n;
    }

private:
    uint64_t granularity_bytes_ = kRx7800XtVmm2MiBGranularity;
    std::vector<uint8_t> mapped_;
};

/// Configuration for the RX 7800 XT 3-Tier Elastic Context Auto-Growth Planner.
/// Note: `opt_in_enabled` is STRICTLY false by default and `allow_ssd_spill` is STRICTLY false.
struct ElasticContextConfig {
    bool              opt_in_enabled          = false;  ///< Strict opt-in default OFF
    bool              allow_ssd_spill         = false;  ///< Strict 0-SSD default
    bool              enforce_zero_ssd_mix_s  = true;   ///< Never spill KV to SSD on mix-s
    Rx7800XtOsProfile os_profile              = Rx7800XtOsProfile::Ubuntu2404Display;
    int64_t           initial_cells           = kRx7800XtDefaultInitialCells;
    int64_t           max_context_cells       = kRx7800XtDefaultMaxCells;
    int64_t           step_cells              = kRx7800XtDefaultStepCells;
    int64_t           fit_step_cells          = kRx7800XtDefaultFitStepCells;
    uint64_t          vmm_granularity_bytes   = kRx7800XtVmm2MiBGranularity;
    bool              vmm_supported           = true;
    bool              vmm_large_pages         = true;
    KvGrowHoldMode    grow_hold_mode          = KvGrowHoldMode::Auto;
    uint32_t          grow_hold_cooldown_reqs = 0;      ///< Optional cooldown before releasing unparked hold
    uint64_t          observed_free_vram_bytes = (std::numeric_limits<uint64_t>::max)();
    KvFootprintModel  footprint               = KvFootprintModel::qwen4_35b_a3b_mix_s_k8v4();
    const char*       grow_hold_env_override  = nullptr;

    static ElasticContextConfig for_os_profile(Rx7800XtOsProfile profile,
                                               bool opt_in = false) noexcept {
        ElasticContextConfig cfg;
        cfg.opt_in_enabled = opt_in;
        cfg.os_profile = profile;
        const Rx7800XtVramCeiling ceil = rx7800xt_vram_ceiling(profile);
        cfg.vmm_supported = ceil.vmm_2mb_preferred;
        cfg.vmm_large_pages = ceil.vmm_2mb_preferred;
        cfg.vmm_granularity_bytes = ceil.vmm_2mb_preferred
                                        ? kRx7800XtVmm2MiBGranularity
                                        : kRx7800XtVmm64KiBGranularity;
        return cfg;
    }
};

inline ElasticTier select_elastic_tier(const ElasticContextConfig& cfg) noexcept {
    if (!cfg.opt_in_enabled) return ElasticTier::Disabled;
    if (!cfg.vmm_supported || cfg.os_profile == Rx7800XtOsProfile::Windows11Wddm) {
        return ElasticTier::Tier3NonVmmRealloc;
    }
    if (cfg.vmm_large_pages && cfg.vmm_granularity_bytes >= kRx7800XtVmm2MiBGranularity) {
        return ElasticTier::Tier1Vmm2MiB;
    }
    return ElasticTier::Tier2Vmm64KiBPieced;
}

enum class ElasticAction : uint8_t {
    DisabledOptInOff = 0,
    NoOp             = 1,
    GrowInPlace      = 2,
    ShrinkInPlace    = 3,
    HeldByGrowHold   = 4,
    ClampedAtCeiling = 5,
    RejectedZeroSsd  = 6,
};

struct ElasticStepPlan {
    ElasticAction action               = ElasticAction::DisabledOptInOff;
    ElasticTier   tier                 = ElasticTier::Disabled;
    int64_t       prev_cells           = 0;
    int64_t       requested_cells      = 0;
    int64_t       planned_cells        = 0;
    int64_t       ceiling_cells        = 0;
    int64_t       delta_chunks         = 0;
    uint64_t      prev_kv_bytes        = 0;
    uint64_t      planned_kv_bytes     = 0;
    uint64_t      total_vram_bytes     = 0;
    uint64_t      safe_ceiling_bytes   = 0;
    uint64_t      graph_epoch          = 0;
    bool          release_before_alloc = false;
    bool          clamped              = false;
    bool          oom_safe             = true;
    bool          zero_ssd_preserved   = true;
    bool          grow_hold_active     = false;
    std::string   reason;
};

/// 3-Tier Elastic Context Auto-Growth Planner for RX 7800 XT.
class ElasticContextPlanner {
public:
    explicit ElasticContextPlanner(const ElasticContextConfig& cfg)
        : cfg_(cfg),
          ceiling_(rx7800xt_vram_ceiling(cfg.os_profile)),
          tier_(select_elastic_tier(cfg)),
          fit_(plan_context_fit_rx7800xt(cfg.os_profile,
                                         cfg.max_context_cells,
                                         cfg.footprint,
                                         cfg.observed_free_vram_bytes,
                                         cfg.fit_step_cells)) {
        ceiling_cells_ = fit_.cells;
        if (!cfg_.opt_in_enabled) {
            // Strict opt-in default OFF: allocate/plan nothing elastically.
            current_cells_ = 0;
            high_water_cells_ = 0;
            return;
        }
        if (cfg_.allow_ssd_spill && cfg_.enforce_zero_ssd_mix_s) {
            current_cells_ = 0;
            high_water_cells_ = 0;
            return;
        }

        const int64_t start = (std::min)(std::max<int64_t>(cfg_.fit_step_cells, cfg_.initial_cells),
                                       ceiling_cells_);
        // Align start down to fit_step_cells so it never exceeds ceiling_cells_.
        const int64_t aligned_start =
            (cfg_.fit_step_cells > 0 && start > 0)
                ? (start / cfg_.fit_step_cells) * cfg_.fit_step_cells
                : 0;
        current_cells_ = aligned_start;
        initial_effective_cells_ = aligned_start;
        high_water_cells_ = aligned_start;

        const uint64_t max_kv_bytes = cfg_.footprint.kv_bytes(ceiling_cells_);
        const int64_t total_chunks = kv_elastic_chunks(max_kv_bytes, cfg_.vmm_granularity_bytes);
        chunk_range_ = ElasticChunkRange(total_chunks, cfg_.vmm_granularity_bytes);

        const int64_t init_chunks =
            kv_elastic_chunks(cfg_.footprint.kv_bytes(current_cells_), cfg_.vmm_granularity_bytes);
        chunk_range_.map_range(0, init_chunks, [](int64_t) { return true; });
    }

    bool is_enabled() const noexcept {
        return cfg_.opt_in_enabled && !(cfg_.allow_ssd_spill && cfg_.enforce_zero_ssd_mix_s);
    }

    ElasticTier active_tier() const noexcept { return tier_; }
    const Rx7800XtVramCeiling& vram_ceiling() const noexcept { return ceiling_; }
    const ContextFitRx7800Xt& fit_summary() const noexcept { return fit_; }
    int64_t current_cells() const noexcept { return current_cells_; }
    int64_t initial_effective_cells() const noexcept { return initial_effective_cells_; }
    int64_t ceiling_cells() const noexcept { return ceiling_cells_; }
    int64_t high_water_cells() const noexcept { return high_water_cells_; }
    uint64_t graph_epoch() const noexcept { return graph_epoch_; }
    int64_t mapped_chunks() const noexcept { return chunk_range_.mapped_count(); }
    int64_t total_virtual_chunks() const noexcept { return chunk_range_.chunks(); }
    uint64_t expert_cache_returned_chunks() const noexcept { return returned_chunks_total_; }

    bool grow_hold_enabled() const noexcept {
        const bool large_pages = (tier_ == ElasticTier::Tier1Vmm2MiB) && cfg_.vmm_large_pages;
        return resolve_kv_grow_hold(cfg_.grow_hold_mode, large_pages, cfg_.grow_hold_env_override);
    }

    /// Plans and commits an in-place grow, shrink, grow-hold, or OOM-safe clamp transition
    /// for a request requiring `needed_cells` context cells.
    ElasticStepPlan plan_for_request(int64_t needed_cells,
                                     bool parked_conversation_waiting = false) {
        ElasticStepPlan plan;
        plan.tier = tier_;
        plan.prev_cells = current_cells_;
        plan.requested_cells = needed_cells;
        plan.ceiling_cells = ceiling_cells_;
        plan.prev_kv_bytes = cfg_.footprint.kv_bytes(current_cells_);
        plan.safe_ceiling_bytes = ceiling_.safe_ceiling_bytes();
        plan.graph_epoch = graph_epoch_;
        plan.zero_ssd_preserved = true;

        // 1. Strict opt-in default OFF guard.
        if (!cfg_.opt_in_enabled) {
            plan.action = ElasticAction::DisabledOptInOff;
            plan.planned_cells = current_cells_;
            plan.planned_kv_bytes = plan.prev_kv_bytes;
            plan.total_vram_bytes = add_sat_u64(cfg_.footprint.fixed_overhead_bytes(), plan.planned_kv_bytes);
            plan.oom_safe = (plan.total_vram_bytes <= plan.safe_ceiling_bytes);
            plan.reason = "elastic context auto-growth is opt-in (default OFF)";
            return plan;
        }

        // 2. Strict 0-SSD invariant guard for mix-s.
        if (cfg_.allow_ssd_spill && cfg_.enforce_zero_ssd_mix_s) {
            plan.action = ElasticAction::RejectedZeroSsd;
            plan.planned_cells = 0;
            plan.planned_kv_bytes = 0;
            plan.total_vram_bytes = cfg_.footprint.fixed_overhead_bytes();
            plan.oom_safe = (plan.total_vram_bytes <= plan.safe_ceiling_bytes);
            plan.reason = "0-SSD invariant violated: KV SSD spill is forbidden on mix-s";
            return plan;
        }

        // 3. Zero headroom edge case.
        if (ceiling_cells_ <= 0) {
            plan.action = ElasticAction::ClampedAtCeiling;
            plan.planned_cells = 0;
            plan.planned_kv_bytes = 0;
            plan.total_vram_bytes = cfg_.footprint.fixed_overhead_bytes();
            plan.clamped = (needed_cells > 0);
            plan.oom_safe = (plan.total_vram_bytes <= plan.safe_ceiling_bytes);
            plan.reason = "safe VRAM ceiling leaves zero KV headroom";
            return plan;
        }

        // 4. Compute quantized target cell count, floored at initial 16K and clamped at OS ceiling.
        const int64_t step = (std::max<int64_t>)(cfg_.fit_step_cells, cfg_.step_cells);
        int64_t target = kv_elastic_target(std::max<int64_t>(needed_cells, initial_effective_cells_), step);
        bool clamped = false;
        if (target > ceiling_cells_) {
            target = ceiling_cells_;
            clamped = true;
        }
        if (needed_cells > ceiling_cells_) {
            clamped = true;
        }

        // Verify strict OOM safety at target (defensive double-check against safe_ceiling_bytes).
        while (target > 0 && cfg_.footprint.total_vram_bytes(target) > plan.safe_ceiling_bytes) {
            target = (std::max<int64_t>)(0, target - (std::max<int64_t>)(1, cfg_.fit_step_cells));
            clamped = true;
        }

        // 5. Grow path.
        if (target > current_cells_) {
            const int64_t prev_chunks =
                kv_elastic_chunks(cfg_.footprint.kv_bytes(current_cells_), cfg_.vmm_granularity_bytes);
            const int64_t next_chunks =
                kv_elastic_chunks(cfg_.footprint.kv_bytes(target), cfg_.vmm_granularity_bytes);
            const int64_t delta = (std::max<int64_t>)(0, next_chunks - prev_chunks);

            if (tier_ == ElasticTier::Tier1Vmm2MiB || tier_ == ElasticTier::Tier2Vmm64KiBPieced) {
                chunk_range_.map_range(prev_chunks, next_chunks, [](int64_t) { return true; });
            } else {
                // Tier 3 non-VMM fallback: release old buffer before allocating new (1.00x peak).
                plan.release_before_alloc = true;
                chunk_range_.unmap_range(0, chunk_range_.chunks(), [](int64_t) {});
                chunk_range_.map_range(0, next_chunks, [](int64_t) { return true; });
            }

            current_cells_ = target;
            high_water_cells_ = (std::max)(high_water_cells_, current_cells_);
            cooldown_remaining_ = cfg_.grow_hold_cooldown_reqs;
            ++graph_epoch_;

            plan.action = clamped ? ElasticAction::ClampedAtCeiling : ElasticAction::GrowInPlace;
            plan.planned_cells = current_cells_;
            plan.delta_chunks = delta;
            plan.planned_kv_bytes = cfg_.footprint.kv_bytes(current_cells_);
            plan.total_vram_bytes = cfg_.footprint.total_vram_bytes(current_cells_);
            plan.graph_epoch = graph_epoch_;
            plan.clamped = clamped;
            plan.oom_safe = (plan.total_vram_bytes <= plan.safe_ceiling_bytes);
            plan.reason = clamped ? "grew in-place and clamped to RX 7800 XT OS safe ceiling"
                                  : "grew KV cells in-place within RX 7800 XT OS safe ceiling";
            return plan;
        }

        // 6. Shrink path (subject to grow-hold guard).
        if (target < current_cells_) {
            const bool hold_policy = grow_hold_enabled();
            const bool hold_by_parked = hold_policy && parked_conversation_waiting;
            const bool hold_by_cooldown = hold_policy && (cooldown_remaining_ > 0);
            if (hold_by_parked || hold_by_cooldown) {
                if (!parked_conversation_waiting && cooldown_remaining_ > 0) {
                    --cooldown_remaining_;
                }
                plan.action = ElasticAction::HeldByGrowHold;
                plan.planned_cells = current_cells_;
                plan.delta_chunks = 0;
                plan.planned_kv_bytes = plan.prev_kv_bytes;
                plan.total_vram_bytes = cfg_.footprint.total_vram_bytes(current_cells_);
                plan.grow_hold_active = true;
                plan.clamped = clamped;
                plan.oom_safe = (plan.total_vram_bytes <= plan.safe_ceiling_bytes);
                plan.reason = parked_conversation_waiting
                                  ? "grow-hold retained parked conversation KV cells"
                                  : "grow-hold cooldown retained KV cells";
                return plan;
            }

            const int64_t prev_chunks =
                kv_elastic_chunks(cfg_.footprint.kv_bytes(current_cells_), cfg_.vmm_granularity_bytes);
            const int64_t next_chunks =
                kv_elastic_chunks(cfg_.footprint.kv_bytes(target), cfg_.vmm_granularity_bytes);
            int64_t released = 0;
            if (tier_ == ElasticTier::Tier1Vmm2MiB || tier_ == ElasticTier::Tier2Vmm64KiBPieced) {
                released = chunk_range_.unmap_range(
                    next_chunks, prev_chunks,
                    [this](int64_t n) { returned_chunks_total_ += static_cast<uint64_t>(n); });
            } else {
                plan.release_before_alloc = true;
                const int64_t old_mapped = chunk_range_.mapped_count();
                chunk_range_.unmap_range(0, chunk_range_.chunks(), [](int64_t) {});
                chunk_range_.map_range(0, next_chunks, [](int64_t) { return true; });
                released = (std::max<int64_t>)(0, old_mapped - next_chunks);
                returned_chunks_total_ += static_cast<uint64_t>(released);
            }

            current_cells_ = target;
            ++graph_epoch_;

            plan.action = ElasticAction::ShrinkInPlace;
            plan.planned_cells = current_cells_;
            plan.delta_chunks = -released;
            plan.planned_kv_bytes = cfg_.footprint.kv_bytes(current_cells_);
            plan.total_vram_bytes = cfg_.footprint.total_vram_bytes(current_cells_);
            plan.graph_epoch = graph_epoch_;
            plan.clamped = clamped;
            plan.oom_safe = (plan.total_vram_bytes <= plan.safe_ceiling_bytes);
            plan.reason = "shrunk KV cells in-place and returned chunks to expert cache";
            return plan;
        }

        // 7. Unchanged cell count (either steady state or already clamped at OS ceiling).
        plan.action = clamped ? ElasticAction::ClampedAtCeiling : ElasticAction::NoOp;
        plan.planned_cells = current_cells_;
        plan.delta_chunks = 0;
        plan.planned_kv_bytes = plan.prev_kv_bytes;
        plan.total_vram_bytes = cfg_.footprint.total_vram_bytes(current_cells_);
        plan.clamped = clamped;
        plan.oom_safe = (plan.total_vram_bytes <= plan.safe_ceiling_bytes);
        plan.reason = clamped ? "already at RX 7800 XT OS safe ceiling (OOM-safe clamp)"
                              : "current KV allocation satisfies request";
        return plan;
    }

    /// Explicitly shrinks back to the initial 16K cell floor (e.g. when parked conversation closes),
    /// bypassing grow-hold cooldown.
    ElasticStepPlan force_shrink_to_initial() {
        cooldown_remaining_ = 0;
        const KvGrowHoldMode saved_mode = cfg_.grow_hold_mode;
        const char* saved_env = cfg_.grow_hold_env_override;
        cfg_.grow_hold_mode = KvGrowHoldMode::ForceOff;
        cfg_.grow_hold_env_override = nullptr;
        ElasticStepPlan plan = plan_for_request(initial_effective_cells_, false);
        cfg_.grow_hold_mode = saved_mode;
        cfg_.grow_hold_env_override = saved_env;
        return plan;
    }

private:
    ElasticContextConfig cfg_;
    Rx7800XtVramCeiling  ceiling_;
    ElasticTier          tier_ = ElasticTier::Disabled;
    ContextFitRx7800Xt   fit_;
    ElasticChunkRange    chunk_range_;
    int64_t              initial_effective_cells_ = 0;
    int64_t              current_cells_ = 0;
    int64_t              ceiling_cells_ = 0;
    int64_t              high_water_cells_ = 0;
    uint32_t             cooldown_remaining_ = 0;
    uint64_t             graph_epoch_ = 0;
    uint64_t             returned_chunks_total_ = 0;
};

}  // namespace strata::core

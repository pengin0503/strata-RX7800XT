// include/strata/core/mira_hot_stage_cache.hpp
// Wave AA (AA-10):
//   1. Mira HOT + STAGE probationary expert cache (STRATA_MIRA_HOT_STAGE=1, arXiv:2609.38090)
//   2. Per-layer heterogeneous slot sizing (STRATA_EXPERT_CACHE_PER_LAYER=1, Niko1221/Strata#8415)
//   3. Linux amdgpu sysfs VRAM accounting (STRATA_SYSFS_VRAM_ACCOUNTING=1, vLLM#70422)
//
// All feature flags default OFF (Delta-KLD = 0.0). Pure C++17, host-testable without GPU headers.
#pragma once
#ifndef STRATA_CORE_MIRA_HOT_STAGE_CACHE_HPP
#define STRATA_CORE_MIRA_HOT_STAGE_CACHE_HPP

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "strata/common/moe_hotset_and_trustkl.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/core/sota_common_primitives.hpp"

namespace strata::core {

namespace detail {

inline bool parse_u64_strict(const char* v, bool allow_trailing_ws, uint64_t& out) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(v, &end, 10);
    if (errno == ERANGE || end == v) return false;
    if (allow_trailing_ws) {
        while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    }
    if (*end != '\0') return false;
    out = static_cast<uint64_t>(val);
    return true;
}

inline bool parse_env_double(const char* name, double lo, double hi, bool lo_inclusive, double& out) noexcept {
    const char* v = strata::common::default_env_lookup(name);
    if (v == nullptr || v[0] == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const double val = std::strtod(v, &end);
    if (errno == ERANGE || end == v || *end != '\0' || !std::isfinite(val)) return false;
    if ((lo_inclusive ? (val < lo) : (val <= lo)) || val > hi) return false;
    out = val;
    return true;
}

inline bool parse_env_u64(const char* name, uint64_t lo, uint64_t hi, uint64_t& out) noexcept {
    uint64_t val = 0;
    if (!parse_u64_strict(strata::common::default_env_lookup(name), false, val) || val < lo || val > hi) {
        return false;
    }
    out = val;
    return true;
}

}  // namespace detail

// =============================================================================
// 1. Mira HOT + STAGE Probationary Expert Cache (STRATA_MIRA_HOT_STAGE=1)
// =============================================================================

inline bool mira_hot_stage_env_enabled() noexcept {
    return strata::common::moe_env_flag_enabled("STRATA_MIRA_HOT_STAGE");
}

struct MiraHotStageConfig {
    bool enabled = false;
    double hot_ratio = 0.85;            // Protected HOT partition fraction (default 85%, STAGE = 15%)
    uint32_t promote_threshold = 2;     // Persistent hits in STAGE required before STAGE -> HOT promotion (>= 2)
    double decay_factor = 0.90;         // Sliding-window exponential frequency decay factor
    uint64_t decay_window_steps = 64;   // Access interval between frequency decay passes
};

inline MiraHotStageConfig mira_hot_stage_config_from_env() noexcept {
    MiraHotStageConfig cfg;
    cfg.enabled = mira_hot_stage_env_enabled();
    detail::parse_env_double("STRATA_MIRA_HOT_RATIO", 0.50, 0.98, true, cfg.hot_ratio);
    uint64_t promote = 0;
    if (detail::parse_env_u64("STRATA_MIRA_PROMOTE_THRESHOLD", 2ULL, 1024ULL, promote)) {
        cfg.promote_threshold = static_cast<uint32_t>(promote);
    }
    detail::parse_env_double("STRATA_MIRA_DECAY_FACTOR", 0.0, 1.0, false, cfg.decay_factor);
    detail::parse_env_u64("STRATA_MIRA_DECAY_WINDOW", 1ULL, 1048576ULL, cfg.decay_window_steps);
    return cfg;
}

enum class MiraPartition : uint8_t {
    kNone = 0,
    kStage = 1,
    kHot = 2,
};

struct MiraAccessOutcome {
    MiraPartition partition = MiraPartition::kNone;
    int32_t slot = -1;
    int32_t evicted_layer = -1;
    int32_t evicted_expert = -1;
    bool hit = false;
    bool promoted = false;
    bool admitted_to_stage = false;
};

struct MiraCacheStats {
    uint64_t accesses = 0;
    uint64_t hot_hits = 0;
    uint64_t stage_hits = 0;
    uint64_t misses = 0;
    uint64_t stage_admissions = 0;
    uint64_t promotions = 0;
    uint64_t stage_evictions = 0;
    uint64_t hot_evictions = 0;
    uint64_t decay_epochs = 0;
};

/// Host-testable Mira HOT + STAGE probationary expert residency controller.
/// Slots [0, hot_cap_) belong to the protected HOT partition; slots [hot_cap_, total_cap_)
/// belong to the probationary STAGE partition. Cold misses enter STAGE only and promote
/// to HOT after reaching `promote_threshold` (>= 2) persistent hits, preventing one-off
/// cold experts from thrashing the protected HOT working set on 16 GiB VRAM.
class MiraHotStageCache {
public:
    bool init(int64_t n_layers, int64_t n_experts, int32_t total_slots,
              const MiraHotStageConfig& cfg = {}) {
        reset();
        if (n_layers <= 0 || n_experts <= 0 || total_slots <= 0) return false;
        if (static_cast<uint64_t>(n_layers) >
            (std::numeric_limits<size_t>::max)() / static_cast<uint64_t>(n_experts)) {
            return false;
        }
        cfg_ = cfg;
        if (cfg_.hot_ratio < 0.50 || cfg_.hot_ratio > 0.98 || !std::isfinite(cfg_.hot_ratio)) {
            cfg_.hot_ratio = 0.85;
        }
        if (cfg_.promote_threshold < 2) {
            cfg_.promote_threshold = 2;
        }
        if (cfg_.decay_factor <= 0.0 || cfg_.decay_factor > 1.0 || !std::isfinite(cfg_.decay_factor)) {
            cfg_.decay_factor = 0.90;
        }
        if (cfg_.decay_window_steps == 0) {
            cfg_.decay_window_steps = 64;
        }

        int32_t hot_cap = 1;
        int32_t stage_cap = 0;
        if (total_slots > 1) {
            int32_t hot = static_cast<int32_t>(std::floor(static_cast<double>(total_slots) * cfg_.hot_ratio));
            if (hot < 1) hot = 1;
            if (hot >= total_slots) hot = total_slots - 1;
            hot_cap = hot;
            stage_cap = total_slots - hot_cap;
        }

        const size_t total_experts = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
        std::vector<SlotEntry> new_slots(static_cast<size_t>(total_slots), SlotEntry{});
        for (int32_t i = 0; i < total_slots; ++i) {
            new_slots[static_cast<size_t>(i)].partition =
                (i < hot_cap) ? MiraPartition::kHot : MiraPartition::kStage;
        }
        std::vector<int32_t> new_residency(total_experts, -1);

        n_layers_ = n_layers;
        n_experts_ = n_experts;
        total_cap_ = total_slots;
        hot_cap_ = hot_cap;
        stage_cap_ = stage_cap;
        slots_.swap(new_slots);
        residency_.swap(new_residency);
        return true;
    }

    void reset() {
        n_layers_ = 0;
        n_experts_ = 0;
        total_cap_ = 0;
        hot_cap_ = 0;
        stage_cap_ = 0;
        hot_used_ = 0;
        stage_used_ = 0;
        step_ = 0;
        slots_.clear();
        residency_.clear();
        stats_ = MiraCacheStats{};
    }

    int32_t total_capacity() const noexcept { return total_cap_; }
    int32_t hot_capacity() const noexcept { return hot_cap_; }
    int32_t stage_capacity() const noexcept { return stage_cap_; }
    int32_t hot_used() const noexcept { return hot_used_; }
    int32_t stage_used() const noexcept { return stage_used_; }
    const MiraCacheStats& stats() const noexcept { return stats_; }
    const MiraHotStageConfig& config() const noexcept { return cfg_; }

    int32_t slot_of(int32_t layer, int32_t expert) const noexcept {
        if (!valid_key(layer, expert)) return -1;
        return residency_[key_index(layer, expert)];
    }

    MiraPartition partition_of(int32_t layer, int32_t expert) const noexcept {
        const int32_t s = slot_of(layer, expert);
        if (s < 0 || s >= total_cap_) return MiraPartition::kNone;
        return slots_[static_cast<size_t>(s)].partition;
    }

    MiraAccessOutcome access(int32_t layer, int32_t expert) noexcept {
        MiraAccessOutcome out;
        if (!valid_key(layer, expert) || total_cap_ <= 0) return out;

        ++step_;
        ++stats_.accesses;
        if (cfg_.decay_window_steps > 0 && (step_ % cfg_.decay_window_steps) == 0) {
            apply_decay();
        }

        const size_t kidx = key_index(layer, expert);
        const int32_t existing = residency_[kidx];
        if (existing >= 0) {
            SlotEntry& e = slots_[static_cast<size_t>(existing)];
            e.decayed_freq += 1.0;
            e.last_step = step_;
            out.hit = true;

            if (e.partition == MiraPartition::kHot) {
                ++stats_.hot_hits;
                out.partition = MiraPartition::kHot;
                out.slot = existing;
                return out;
            }

            // Hit in probationary STAGE partition
            ++stats_.stage_hits;
            ++e.stage_hits;
            if (e.stage_hits >= cfg_.promote_threshold && hot_cap_ > 0) {
                const int32_t hot_slot = select_target_slot(0, hot_cap_, /*is_hot=*/true, out);
                const double freq_copy = e.decayed_freq;
                const uint32_t hits_copy = e.stage_hits;

                // Vacate STAGE slot
                e.occupied = false;
                e.layer = -1;
                e.expert = -1;
                e.decayed_freq = 0.0;
                e.stage_hits = 0;
                e.last_step = 0;
                if (stage_used_ > 0) --stage_used_;

                // Occupy HOT slot
                SlotEntry& h = slots_[static_cast<size_t>(hot_slot)];
                if (!h.occupied) ++hot_used_;
                h.occupied = true;
                h.partition = MiraPartition::kHot;
                h.layer = layer;
                h.expert = expert;
                h.decayed_freq = freq_copy;
                h.stage_hits = hits_copy;
                h.last_step = step_;

                residency_[kidx] = hot_slot;
                ++stats_.promotions;
                out.partition = MiraPartition::kHot;
                out.slot = hot_slot;
                out.promoted = true;
                return out;
            }

            out.partition = MiraPartition::kStage;
            out.slot = existing;
            return out;
        }

        // Cache miss: admit into probationary STAGE partition (or HOT only if total_cap_ == 1)
        ++stats_.misses;
        const bool use_stage = (stage_cap_ > 0);
        const int32_t lo = use_stage ? hot_cap_ : 0;
        const int32_t hi = use_stage ? total_cap_ : hot_cap_;
        const int32_t dst_slot = select_target_slot(lo, hi, /*is_hot=*/!use_stage, out);

        SlotEntry& dst = slots_[static_cast<size_t>(dst_slot)];
        if (!dst.occupied) {
            if (use_stage) ++stage_used_;
            else ++hot_used_;
        }
        dst.occupied = true;
        dst.partition = use_stage ? MiraPartition::kStage : MiraPartition::kHot;
        dst.layer = layer;
        dst.expert = expert;
        dst.decayed_freq = 1.0;
        dst.stage_hits = 1;
        dst.last_step = step_;

        residency_[kidx] = dst_slot;
        if (use_stage) {
            ++stats_.stage_admissions;
            out.admitted_to_stage = true;
        }
        out.partition = dst.partition;
        out.slot = dst_slot;
        return out;
    }

private:
    struct SlotEntry {
        bool occupied = false;
        MiraPartition partition = MiraPartition::kNone;
        int32_t layer = -1;
        int32_t expert = -1;
        double decayed_freq = 0.0;
        uint32_t stage_hits = 0;
        uint64_t last_step = 0;
    };

    bool valid_key(int32_t layer, int32_t expert) const noexcept {
        return layer >= 0 && static_cast<int64_t>(layer) < n_layers_ &&
               expert >= 0 && static_cast<int64_t>(expert) < n_experts_;
    }

    size_t key_index(int32_t layer, int32_t expert) const noexcept {
        return static_cast<size_t>(static_cast<int64_t>(layer) * n_experts_ + static_cast<int64_t>(expert));
    }

    void apply_decay() noexcept {
        for (SlotEntry& s : slots_) {
            if (s.occupied) s.decayed_freq *= cfg_.decay_factor;
        }
        ++stats_.decay_epochs;
    }

    int32_t select_target_slot(int32_t lo, int32_t hi, bool is_hot, MiraAccessOutcome& out) noexcept {
        const bool has_free = is_hot ? (hot_used_ < hot_cap_) : (stage_used_ < stage_cap_);
        if (has_free) {
            for (int32_t i = lo; i < hi; ++i) {
                if (!slots_[static_cast<size_t>(i)].occupied) return i;
            }
        }
        // Evict lowest decayed_freq (tie-break by oldest last_step, then lowest slot index)
        int32_t victim = lo;
        for (int32_t i = lo + 1; i < hi; ++i) {
            const SlotEntry& cand = slots_[static_cast<size_t>(i)];
            const SlotEntry& best = slots_[static_cast<size_t>(victim)];
            if (cand.decayed_freq < best.decayed_freq ||
                (cand.decayed_freq == best.decayed_freq && cand.last_step < best.last_step)) {
                victim = i;
            }
        }
        SlotEntry& v = slots_[static_cast<size_t>(victim)];
        if (v.occupied && valid_key(v.layer, v.expert)) {
            residency_[key_index(v.layer, v.expert)] = -1;
            out.evicted_layer = v.layer;
            out.evicted_expert = v.expert;
            if (is_hot) ++stats_.hot_evictions;
            else ++stats_.stage_evictions;
        }
        return victim;
    }

    MiraHotStageConfig cfg_{};
    int64_t n_layers_ = 0;
    int64_t n_experts_ = 0;
    int32_t total_cap_ = 0;
    int32_t hot_cap_ = 0;
    int32_t stage_cap_ = 0;
    int32_t hot_used_ = 0;
    int32_t stage_used_ = 0;
    uint64_t step_ = 0;
    std::vector<SlotEntry> slots_;
    std::vector<int32_t> residency_;
    MiraCacheStats stats_{};
};

// =============================================================================
// 2. Per-Layer Heterogeneous Slot Sizing (STRATA_EXPERT_CACHE_PER_LAYER=1, #8415)
// =============================================================================

inline bool expert_cache_per_layer_env_enabled() noexcept {
    return strata::common::moe_env_flag_enabled("STRATA_EXPERT_CACHE_PER_LAYER");
}

inline uint64_t align_slot_bytes_up(uint64_t bytes, uint64_t align_bytes = 256ULL) noexcept {
    if (align_bytes <= 1ULL) return bytes;
    const uint64_t rem = bytes % align_bytes;
    if (rem == 0ULL) return bytes;
    return sota_common::saturating_add_u64(bytes, align_bytes - rem);
}

struct PerLayerHeterogeneousBudget {
    int64_t n_layers = 0;
    int64_t total_slots = 0;
    uint64_t exact_bytes = 0;         // Sum of aligned per-layer / per-slot bytes
    uint64_t uniform_max_bytes = 0;   // Worst-case max_slot_stride * total_slots
    uint64_t saved_bytes = 0;         // Recovered VRAM (uniform_max_bytes - exact_bytes)
    uint64_t min_slot_bytes = 0;
    uint64_t max_slot_bytes = 0;
    std::vector<uint64_t> layer_bytes;

    double saved_mib() const noexcept {
        return static_cast<double>(saved_bytes) / (1024.0 * 1024.0);
    }

    double saved_gib() const noexcept {
        return static_cast<double>(saved_bytes) / (1024.0 * 1024.0 * 1024.0);
    }

    double savings_pct() const noexcept {
        if (uniform_max_bytes == 0ULL) return 0.0;
        return 100.0 * static_cast<double>(saved_bytes) / static_cast<double>(uniform_max_bytes);
    }
};

namespace detail {

inline void finalize_budget(PerLayerHeterogeneousBudget& b,
                            uint64_t max_stride,
                            uint64_t min_raw,
                            uint64_t max_raw) noexcept {
    if (b.total_slots > 0) {
        b.min_slot_bytes = (min_raw == (std::numeric_limits<uint64_t>::max)()) ? 0ULL : min_raw;
        b.max_slot_bytes = max_raw;
        b.uniform_max_bytes = sota_common::saturating_mul_u64(max_stride, static_cast<uint64_t>(b.total_slots));
        b.saved_bytes = (b.uniform_max_bytes >= b.exact_bytes)
                            ? (b.uniform_max_bytes - b.exact_bytes)
                            : 0ULL;
    }
}

}  // namespace detail

/// Computes exact per-layer byte footprint vs uniform max-layer sizing for non-uniform
/// quantizations (e.g., GSQ-RCO-IQ3_XXS where early/late layers differ in bits-per-weight).
inline PerLayerHeterogeneousBudget compute_per_layer_heterogeneous_budget(
    const std::vector<int64_t>& layer_expert_bytes,
    const std::vector<int64_t>& layer_slot_counts,
    uint64_t align_bytes = 256ULL,
    uint64_t guard_bytes = 0ULL) {
    PerLayerHeterogeneousBudget b;
    const size_t n = (std::min)(layer_expert_bytes.size(), layer_slot_counts.size());
    b.n_layers = static_cast<int64_t>(n);
    b.layer_bytes.assign(n, 0ULL);

    uint64_t max_stride = 0ULL;
    uint64_t min_raw = (std::numeric_limits<uint64_t>::max)();
    uint64_t max_raw = 0ULL;

    for (size_t l = 0; l < n; ++l) {
        if (layer_expert_bytes[l] <= 0 || layer_slot_counts[l] <= 0) continue;
        const uint64_t raw = static_cast<uint64_t>(layer_expert_bytes[l]);
        const uint64_t stride = align_slot_bytes_up(sota_common::saturating_add_u64(raw, guard_bytes), align_bytes);
        const uint64_t slots = static_cast<uint64_t>(layer_slot_counts[l]);
        const uint64_t lbytes = sota_common::saturating_mul_u64(stride, slots);
        b.layer_bytes[l] = lbytes;
        b.exact_bytes = sota_common::saturating_add_u64(b.exact_bytes, lbytes);
        const int64_t max_i64 = (std::numeric_limits<int64_t>::max)();
        const int64_t add_slots = (slots > static_cast<uint64_t>(max_i64)) ? max_i64 : static_cast<int64_t>(slots);
        b.total_slots = (b.total_slots > max_i64 - add_slots) ? max_i64 : (b.total_slots + add_slots);
        if (stride > max_stride) max_stride = stride;
        if (raw < min_raw) min_raw = raw;
        if (raw > max_raw) max_raw = raw;
    }

    detail::finalize_budget(b, max_stride, min_raw, max_raw);
    return b;
}

/// Computes exact vs uniform worst-case footprint directly from a flat `slot_bytes` vector
/// (as passed to `ExpertCache::open_sized`).
inline PerLayerHeterogeneousBudget compute_heterogeneous_slot_budget(
    const std::vector<int64_t>& slot_bytes,
    int64_t n_layers,
    uint64_t align_bytes = 256ULL,
    uint64_t guard_bytes = 0ULL) {
    PerLayerHeterogeneousBudget b;
    b.n_layers = n_layers > 0 ? n_layers : 0;
    if (slot_bytes.empty()) return b;

    uint64_t max_stride = 0ULL;
    uint64_t min_raw = (std::numeric_limits<uint64_t>::max)();
    uint64_t max_raw = 0ULL;

    for (const int64_t sb : slot_bytes) {
        if (sb <= 0) continue;
        const uint64_t raw = static_cast<uint64_t>(sb);
        const uint64_t stride = align_slot_bytes_up(sota_common::saturating_add_u64(raw, guard_bytes), align_bytes);
        b.exact_bytes = sota_common::saturating_add_u64(b.exact_bytes, stride);
        ++b.total_slots;
        if (stride > max_stride) max_stride = stride;
        if (raw < min_raw) min_raw = raw;
        if (raw > max_raw) max_raw = raw;
    }

    detail::finalize_budget(b, max_stride, min_raw, max_raw);
    return b;
}

/// Plans balanced per-layer slot counts that fit within `vram_budget_bytes` using exact
/// per-layer expert byte sizes instead of `max_layer_bytes * n_layers`.
inline std::vector<int64_t> plan_per_layer_slots_for_budget(
    const std::vector<int64_t>& layer_expert_bytes,
    int64_t n_experts_per_layer,
    uint64_t vram_budget_bytes,
    uint64_t align_bytes = 256ULL,
    uint64_t guard_bytes = 0ULL) {
    const size_t n = layer_expert_bytes.size();
    std::vector<int64_t> counts(n, 0);
    if (n == 0 || n_experts_per_layer <= 0 || vram_budget_bytes == 0ULL) return counts;

    std::vector<uint64_t> strides(n, 0ULL);
    uint64_t round_cost = 0ULL;
    for (size_t l = 0; l < n; ++l) {
        if (layer_expert_bytes[l] <= 0) return counts;
        strides[l] = align_slot_bytes_up(
            sota_common::saturating_add_u64(static_cast<uint64_t>(layer_expert_bytes[l]), guard_bytes), align_bytes);
        round_cost = sota_common::saturating_add_u64(round_cost, strides[l]);
    }
    if (round_cost == 0ULL) return counts;

    const uint64_t full_rounds = (std::min)(
        static_cast<uint64_t>(n_experts_per_layer), vram_budget_bytes / round_cost);
    uint64_t remaining = vram_budget_bytes - full_rounds * round_cost;
    for (size_t l = 0; l < n; ++l) {
        counts[l] = static_cast<int64_t>(full_rounds);
    }

    // Distribute remaining VRAM one slot per layer while respecting `n_experts_per_layer`
    bool progressed = true;
    while (progressed) {
        progressed = false;
        for (size_t l = 0; l < n; ++l) {
            if (counts[l] < n_experts_per_layer && remaining >= strides[l]) {
                ++counts[l];
                remaining -= strides[l];
                progressed = true;
            }
        }
    }
    return counts;
}

// =============================================================================
// 3. Linux amdgpu Sysfs VRAM Reader (STRATA_SYSFS_VRAM_ACCOUNTING=1, vLLM#70422)
// =============================================================================

inline bool sysfs_vram_accounting_env_enabled() noexcept {
    return strata::common::moe_env_flag_enabled("STRATA_SYSFS_VRAM_ACCOUNTING");
}

/// Minimum VRAM size (8 GiB) used to identify a discrete GPU and skip Ryzen iGPU carveouts.
constexpr uint64_t kSysfsDiscreteGpuMinTotalBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;

struct SysfsVramInfo {
    bool ok = false;
    uint64_t used_bytes = 0;
    uint64_t total_bytes = 0;
    int card_index = -1;

    uint64_t free_bytes() const noexcept {
        return (ok && total_bytes >= used_bytes) ? (total_bytes - used_bytes) : 0ULL;
    }
};

namespace detail {

inline bool read_sysfs_u64_file(const std::string& path, uint64_t& out) noexcept {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (f == nullptr) return false;
    char buf[64] = {};
    const bool got = (std::fgets(buf, static_cast<int>(sizeof(buf)), f) != nullptr);
    std::fclose(f);
    return got && parse_u64_strict(buf, true, out);
}

}  // namespace detail

/// Reads `/sys/class/drm/card*/device/mem_info_vram_used` and `mem_info_vram_total`,
/// selecting the discrete GPU with `total_bytes >= min_dgpu_total_bytes` (default 8 GiB,
/// skipping Ryzen iGPU). Avoids HIP graph 2 MiB rounding inflation in `hipMemGetInfo`.
inline SysfsVramInfo query_linux_amdgpu_sysfs_vram(
    const char* drm_root = "/sys/class/drm",
    uint64_t min_dgpu_total_bytes = kSysfsDiscreteGpuMinTotalBytes) noexcept {
    SysfsVramInfo best;
    if (drm_root == nullptr || drm_root[0] == '\0') return best;
    try {
        const std::string root(drm_root);
        for (int card = 0; card < 16; ++card) {
            const std::string base = root + "/card" + std::to_string(card) + "/device/";
            uint64_t total = 0;
            uint64_t used = 0;
            if (!detail::read_sysfs_u64_file(base + "mem_info_vram_total", total)) continue;
            if (total < min_dgpu_total_bytes) continue;   // Skip Ryzen iGPU / small carveouts
            if (!detail::read_sysfs_u64_file(base + "mem_info_vram_used", used)) continue;
            if (used > total) used = total;

            if (!best.ok || total > best.total_bytes) {
                best.ok = true;
                best.used_bytes = used;
                best.total_bytes = total;
                best.card_index = card;
            }
        }
    } catch (...) {
        return SysfsVramInfo{};
    }
    return best;
}

}  // namespace strata::core

#endif  // STRATA_CORE_MIRA_HOT_STAGE_CACHE_HPP

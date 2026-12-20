// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/context_fit_rx7800xt.hpp
//
// RX 7800 XT Dual-OS VRAM-safe context fit & prefill budget planner.
// Ported and adapted from XeStrata (xe0.2.23-3 @ 4fab388, commit 7c483f4):
//   - include/strata/core/context_fit.hpp
//   - include/strata/core/vram_budget.hpp
//
// Enforces RX 7800 XT 16 GiB Dual-OS VRAM caps & safe ceilings (512 MiB margin):
//   - ubuntu_2404_display  : 15360 MiB cap / 14848 MiB safe ceiling
//   - ubuntu_2404_headless : 15872 MiB cap / 15360 MiB safe ceiling
//   - windows_11_wddm      : 14848 MiB cap / 14336 MiB safe ceiling
//
// Supports Qwen4-35B-A3B mix-s k8v4 KV footprint (7.68 MiB / 1K tokens,
// 12.437 GiB base resident footprint) with strict 0-SSD invariant.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace strata::core {

constexpr uint64_t kRx7800XtKiB = 1024ULL;
constexpr uint64_t kRx7800XtMiB = 1024ULL * 1024ULL;
constexpr uint64_t kRx7800XtGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kRx7800XtSafetyMarginMiB = 512ULL;
constexpr uint64_t kRx7800XtSafetyMarginBytes = kRx7800XtSafetyMarginMiB * kRx7800XtMiB;

// Qwen4-35B-A3B mix-s base resident footprint: 12.437 GiB (exact integer ceiling in bytes).
// 12.437 * 1,073,741,824 = 13,354,127,065.088 -> 13,354,127,066 bytes (~12,735.488 MiB).
constexpr uint64_t kQwen4MixSBaseResidentMilliGiB = 12437ULL;
constexpr uint64_t kQwen4MixSBaseResidentBytes =
    (kQwen4MixSBaseResidentMilliGiB * kRx7800XtGiB + 999ULL) / 1000ULL;

// Qwen4-35B-A3B mix-s k8v4 KV footprint: 7.68 MiB per 1K (1024) tokens.
// Represented exactly as rational numerator/denominator bytes per 1K tokens:
//   768 * 1,048,576 / 100 = 8,053,063.68 bytes per 1024 tokens.
constexpr uint64_t kQwen4MixSK8V4CentiMiBPer1K = 768ULL;
constexpr uint64_t kQwen4MixSK8V4BytesPer1KNum = kQwen4MixSK8V4CentiMiBPer1K * kRx7800XtMiB;
constexpr uint64_t kQwen4MixSK8V4BytesPer1KDen = 100ULL;

enum class Rx7800XtOsProfile : uint8_t {
    Ubuntu2404Display  = 0,
    Ubuntu2404Headless = 1,
    Windows11Wddm      = 2,
};

struct Rx7800XtVramCeiling {
    Rx7800XtOsProfile profile;
    const char* name;
    uint64_t vram_cap_mib;
    uint64_t safety_margin_mib;
    uint64_t safe_ceiling_mib;
    bool vmm_2mb_preferred;

    constexpr uint64_t vram_cap_bytes() const noexcept {
        const uint64_t max_mib = (std::numeric_limits<uint64_t>::max)() / kRx7800XtMiB;
        return vram_cap_mib > max_mib ? (std::numeric_limits<uint64_t>::max)() : vram_cap_mib * kRx7800XtMiB;
    }
    constexpr uint64_t safety_margin_bytes() const noexcept {
        const uint64_t max_mib = (std::numeric_limits<uint64_t>::max)() / kRx7800XtMiB;
        return safety_margin_mib > max_mib ? (std::numeric_limits<uint64_t>::max)() : safety_margin_mib * kRx7800XtMiB;
    }
    constexpr uint64_t safe_ceiling_bytes() const noexcept {
        const uint64_t max_mib = (std::numeric_limits<uint64_t>::max)() / kRx7800XtMiB;
        return safe_ceiling_mib > max_mib ? (std::numeric_limits<uint64_t>::max)() : safe_ceiling_mib * kRx7800XtMiB;
    }
};

inline constexpr Rx7800XtVramCeiling rx7800xt_vram_ceiling(Rx7800XtOsProfile profile) noexcept {
    switch (profile) {
        case Rx7800XtOsProfile::Ubuntu2404Display:
            return Rx7800XtVramCeiling{
                Rx7800XtOsProfile::Ubuntu2404Display,
                "ubuntu_2404_display",
                15360ULL,
                kRx7800XtSafetyMarginMiB,
                14848ULL,
                true,
            };
        case Rx7800XtOsProfile::Ubuntu2404Headless:
            return Rx7800XtVramCeiling{
                Rx7800XtOsProfile::Ubuntu2404Headless,
                "ubuntu_2404_headless",
                15872ULL,
                kRx7800XtSafetyMarginMiB,
                15360ULL,
                true,
            };
        case Rx7800XtOsProfile::Windows11Wddm:
            return Rx7800XtVramCeiling{
                Rx7800XtOsProfile::Windows11Wddm,
                "windows_11_wddm",
                14848ULL,
                kRx7800XtSafetyMarginMiB,
                14336ULL,
                false,
            };
    }
    // Defensive fallback: strictest ceiling (Windows 11 WDDM).
    return Rx7800XtVramCeiling{
        Rx7800XtOsProfile::Windows11Wddm,
        "windows_11_wddm",
        14848ULL,
        kRx7800XtSafetyMarginMiB,
        14336ULL,
        false,
    };
}

inline bool parse_rx7800xt_os_profile(const char* name, Rx7800XtOsProfile& out) noexcept {
    if (name == nullptr) return false;
    if (std::strcmp(name, "ubuntu_2404_display") == 0) {
        out = Rx7800XtOsProfile::Ubuntu2404Display;
        return true;
    }
    if (std::strcmp(name, "ubuntu_2404_headless") == 0) {
        out = Rx7800XtOsProfile::Ubuntu2404Headless;
        return true;
    }
    if (std::strcmp(name, "windows_11_wddm") == 0) {
        out = Rx7800XtOsProfile::Windows11Wddm;
        return true;
    }
    return false;
}

#ifndef STRATA_CORE_ADD_SAT_U64_DEFINED
#define STRATA_CORE_ADD_SAT_U64_DEFINED
inline constexpr uint64_t add_sat_u64(uint64_t a, uint64_t b) noexcept {
    const uint64_t max_u64 = (std::numeric_limits<uint64_t>::max)();
    return (b > max_u64 - a) ? max_u64 : (a + b);
}
#endif

/// Rational ceiling helper computing ceil(cells * bytes_per_1k_num / (1024 * bytes_per_1k_den))
/// without floating-point drift or 64-bit overflow for contexts up to millions of tokens.
inline uint64_t kv_bytes_for_cells_rational(int64_t cells,
                                            uint64_t bytes_per_1k_num,
                                            uint64_t bytes_per_1k_den) noexcept {
    if (cells <= 0) return 0;
    const uint64_t max_u64 = (std::numeric_limits<uint64_t>::max)();
    if (bytes_per_1k_den == 0) return max_u64;
    if (bytes_per_1k_num == 0) return 0;
    const uint64_t ucells = static_cast<uint64_t>(cells);
    if (bytes_per_1k_den > max_u64 / 1024ULL) return max_u64;
    const uint64_t denom = 1024ULL * bytes_per_1k_den;
    // Decompose ucells into full 1K blocks + remainder to keep products well inside uint64_t.
    const uint64_t full_1k = ucells / 1024ULL;
    const uint64_t rem_tok = ucells % 1024ULL;
    if (full_1k > max_u64 / bytes_per_1k_num) return max_u64;
    const uint64_t whole_num = full_1k * bytes_per_1k_num;
    const uint64_t whole_bytes = whole_num / bytes_per_1k_den;
    const uint64_t whole_rem = whole_num % bytes_per_1k_den;
    if (whole_rem > max_u64 / 1024ULL || rem_tok > max_u64 / bytes_per_1k_num) return max_u64;
    const uint64_t rem_part_a = whole_rem * 1024ULL;
    const uint64_t rem_part_b = rem_tok * bytes_per_1k_num;
    if (rem_part_b > max_u64 - rem_part_a) return max_u64;
    const uint64_t total_rem_num = rem_part_a + rem_part_b;
    const uint64_t extra_bytes = (total_rem_num == 0ULL) ? 0ULL : ((total_rem_num - 1ULL) / denom + 1ULL);
    return add_sat_u64(whole_bytes, extra_bytes);
}

/// Memory footprint specification for context fit and elastic planning.
struct KvFootprintModel {
    uint64_t base_resident_bytes = kQwen4MixSBaseResidentBytes;
    uint64_t prefill_scratch_reserve_bytes = 0;
    uint64_t fixed_session_bytes = 0;
    uint64_t kv_bytes_per_1k_num = kQwen4MixSK8V4BytesPer1KNum;
    uint64_t kv_bytes_per_1k_den = kQwen4MixSK8V4BytesPer1KDen;
    bool zero_ssd_strict = true;

    uint64_t fixed_overhead_bytes() const noexcept {
        return add_sat_u64(add_sat_u64(base_resident_bytes, prefill_scratch_reserve_bytes),
                           fixed_session_bytes);
    }

    uint64_t kv_bytes(int64_t cells) const noexcept {
        return kv_bytes_for_cells_rational(cells, kv_bytes_per_1k_num, kv_bytes_per_1k_den);
    }

    uint64_t total_vram_bytes(int64_t cells) const noexcept {
        return add_sat_u64(fixed_overhead_bytes(), kv_bytes(cells));
    }

    static constexpr KvFootprintModel qwen4_35b_a3b_mix_s_k8v4(
        uint64_t prefill_scratch_reserve_bytes = 0,
        uint64_t fixed_session_bytes = 0) noexcept {
        return KvFootprintModel{
            kQwen4MixSBaseResidentBytes,
            prefill_scratch_reserve_bytes,
            fixed_session_bytes,
            kQwen4MixSK8V4BytesPer1KNum,
            kQwen4MixSK8V4BytesPer1KDen,
            true,
        };
    }
};

/// Result of context_that_fits_rx7800xt / plan_context_fit_rx7800xt.
/// Preserves the XeStrata ContextFit contract (`cells`, `need`, `room`) while adding
/// RX 7800 XT safe-ceiling telemetry.
struct ContextFitRx7800Xt {
    int64_t  cells              = 0;     ///< Largest context (multiple of `step`) fitting `room`; 0 if not even `step`
    uint64_t need               = 0;     ///< Bytes requested for `max_cells`
    uint64_t room               = 0;     ///< Available KV headroom bytes within safe ceiling
    uint64_t vram_cap_bytes     = 0;     ///< OS profile VRAM cap
    uint64_t safe_ceiling_bytes = 0;     ///< OS profile safe ceiling (cap - 512 MiB)
    uint64_t total_at_fit_bytes = 0;     ///< Fixed overhead + KV bytes at `cells`
    bool     clamped            = false; ///< True if `cells < aligned(max_cells)`
    bool     oom_safe           = true;  ///< True iff `total_at_fit_bytes <= safe_ceiling_bytes`
};

/// Exact binary-search context fit ported from XeStrata `include/strata/core/context_fit.hpp`.
/// Finds the largest context (multiple of `step` tokens) whose `bytes(cells)` fits `room`,
/// assuming `bytes` is monotone non-decreasing in `cells`.
template <class Bytes>
ContextFitRx7800Xt context_that_fits_rx7800xt(int64_t max_cells,
                                              uint64_t room,
                                              Bytes&& bytes,
                                              int64_t step = 1024) {
    auto safe_u64 = [](auto v) noexcept -> uint64_t {
        using V = std::decay_t<decltype(v)>;
        const uint64_t max_u64 = (std::numeric_limits<uint64_t>::max)();
        if constexpr (std::is_floating_point_v<V>) {
            if (!std::isfinite(v) || v < 0) return max_u64;
            if (static_cast<long double>(v) >= static_cast<long double>(max_u64)) return max_u64;
            return static_cast<uint64_t>(v);
        } else if constexpr (std::is_signed_v<V>) {
            return v < 0 ? max_u64 : static_cast<uint64_t>(v);
        } else {
            return static_cast<uint64_t>(v);
        }
    };
    ContextFitRx7800Xt out;
    out.room = room;
    out.need = max_cells > 0 ? safe_u64(bytes(max_cells)) : 0ULL;
    if (max_cells <= 0 || step <= 0 || max_cells < step ||
        safe_u64(bytes(step)) > room) {
        out.clamped = (max_cells > 0);
        return out;
    }
    int64_t lo = 1;
    int64_t hi = max_cells / step;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (safe_u64(bytes(mid * step)) <= room) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    out.cells = lo * step;
    out.clamped = (out.cells < (max_cells / step) * step) || (out.cells < max_cells);
    return out;
}

/// Plans the largest OOM-safe context for an RX 7800 XT OS profile and footprint model.
/// If `observed_free_vram_bytes != UINT64_MAX`, it represents live post-model-load free VRAM
/// (the effective KV headroom is bounded by both the OS safe ceiling and `observed_free_vram_bytes`
/// minus the 512 MiB safety margin).
inline ContextFitRx7800Xt plan_context_fit_rx7800xt(
    Rx7800XtOsProfile os_profile,
    int64_t requested_max_cells,
    const KvFootprintModel& model = KvFootprintModel::qwen4_35b_a3b_mix_s_k8v4(),
    uint64_t observed_free_vram_bytes = (std::numeric_limits<uint64_t>::max)(),
    int64_t step = 1024) noexcept {
    const Rx7800XtVramCeiling ceiling = rx7800xt_vram_ceiling(os_profile);
    const uint64_t fixed = model.fixed_overhead_bytes();
    const uint64_t ceiling_bytes = ceiling.safe_ceiling_bytes();

    uint64_t static_room = (ceiling_bytes > fixed) ? (ceiling_bytes - fixed) : 0ULL;
    uint64_t effective_room = static_room;

    if (observed_free_vram_bytes != (std::numeric_limits<uint64_t>::max)()) {
        const uint64_t live_room =
            (observed_free_vram_bytes > ceiling.safety_margin_bytes())
                ? (observed_free_vram_bytes - ceiling.safety_margin_bytes())
                : 0ULL;
        effective_room = (std::min)(effective_room, live_room);
    }

    ContextFitRx7800Xt fit = context_that_fits_rx7800xt(
        requested_max_cells,
        effective_room,
        [&model](int64_t c) noexcept { return model.kv_bytes(c); },
        step);

    fit.vram_cap_bytes = ceiling.vram_cap_bytes();
    fit.safe_ceiling_bytes = ceiling_bytes;
    fit.total_at_fit_bytes = add_sat_u64(fixed, model.kv_bytes(fit.cells));
    fit.oom_safe = (fit.total_at_fit_bytes <= ceiling_bytes);
    return fit;
}

/// Lightweight self-contained prefill VRAM budget tracker adapted from XeStrata `vram_budget.hpp`.
/// Enforces per-slot accounting against the RX 7800 XT OS safe ceiling with non-fatal optional
/// slot reclamation in ascending priority order (AuxScratch -> KvStageDoubleBuf -> SplitKWorkspace -> GemmScratch).
enum class Rx7800XtBudgetSlot : uint8_t {
    GemmScratch      = 0,
    SplitKWorkspace  = 1,
    KvStageDoubleBuf = 2,
    AuxScratch       = 3,
    Count            = 4,
};

class Rx7800XtVramBudget {
public:
    explicit Rx7800XtVramBudget(Rx7800XtOsProfile profile,
                                uint64_t base_resident_bytes = kQwen4MixSBaseResidentBytes) noexcept
        : ceiling_(rx7800xt_vram_ceiling(profile)),
          base_resident_bytes_(base_resident_bytes) {}

    const Rx7800XtVramCeiling& ceiling() const noexcept { return ceiling_; }
    uint64_t safe_ceiling_bytes() const noexcept { return ceiling_.safe_ceiling_bytes(); }
    uint64_t base_resident_bytes() const noexcept { return base_resident_bytes_; }
    uint64_t kv_reserved_bytes() const noexcept { return kv_reserved_bytes_; }

    uint64_t scratch_reserved_bytes() const noexcept {
        uint64_t sum = 0;
        for (uint64_t b : slots_) sum = add_sat_u64(sum, b);
        return sum;
    }

    uint64_t total_used_bytes() const noexcept {
        return add_sat_u64(add_sat_u64(base_resident_bytes_, kv_reserved_bytes_),
                           scratch_reserved_bytes());
    }

    uint64_t remaining_safe_bytes() const noexcept {
        const uint64_t used = total_used_bytes();
        const uint64_t limit = ceiling_.safe_ceiling_bytes();
        return (limit > used) ? (limit - used) : 0ULL;
    }

    bool set_kv_reserved_bytes(uint64_t bytes) noexcept {
        const uint64_t projected = add_sat_u64(add_sat_u64(base_resident_bytes_, bytes),
                                               scratch_reserved_bytes());
        if (projected > ceiling_.safe_ceiling_bytes()) return false;
        kv_reserved_bytes_ = bytes;
        return true;
    }

    bool reserve_slot(Rx7800XtBudgetSlot slot, uint64_t bytes) noexcept {
        const size_t idx = static_cast<size_t>(slot);
        if (idx >= slots_.size()) return false;
        uint64_t other_scratch = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i != idx) other_scratch = add_sat_u64(other_scratch, slots_[i]);
        }
        const uint64_t projected = add_sat_u64(
            add_sat_u64(add_sat_u64(base_resident_bytes_, kv_reserved_bytes_), other_scratch),
            bytes);
        if (projected > ceiling_.safe_ceiling_bytes()) return false;
        slots_[idx] = bytes;
        return true;
    }

    void release_slot(Rx7800XtBudgetSlot slot) noexcept {
        const size_t idx = static_cast<size_t>(slot);
        if (idx < slots_.size()) slots_[idx] = 0;
    }

    /// Reclaims optional scratch slots in ascending priority order:
    /// AuxScratch -> KvStageDoubleBuf -> SplitKWorkspace -> GemmScratch.
    uint64_t reclaim_optional(uint64_t need_bytes) noexcept {
        static constexpr Rx7800XtBudgetSlot kOrder[4] = {
            Rx7800XtBudgetSlot::AuxScratch,
            Rx7800XtBudgetSlot::KvStageDoubleBuf,
            Rx7800XtBudgetSlot::SplitKWorkspace,
            Rx7800XtBudgetSlot::GemmScratch,
        };
        uint64_t freed = 0;
        for (Rx7800XtBudgetSlot s : kOrder) {
            if (freed >= need_bytes) break;
            const size_t idx = static_cast<size_t>(s);
            if (slots_[idx] > 0) {
                freed = add_sat_u64(freed, slots_[idx]);
                slots_[idx] = 0;
            }
        }
        return freed;
    }

private:
    Rx7800XtVramCeiling ceiling_;
    uint64_t base_resident_bytes_ = 0;
    uint64_t kv_reserved_bytes_ = 0;
    std::array<uint64_t, static_cast<size_t>(Rx7800XtBudgetSlot::Count)> slots_{};
};

}  // namespace strata::core

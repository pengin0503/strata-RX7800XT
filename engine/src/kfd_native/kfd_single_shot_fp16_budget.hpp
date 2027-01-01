#pragma once
// Experimental Glimmer port 36 (default OFF): derive the single-shot FP16 Global KV
// upper bound from the slab bytes of the compression codec actually selected.
//
// Design: docs/research/RX7800XT_GLIMMER_PORTS_36_47.md#p36
// Gates:  docs/research/RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md#gates
// Host-only planner math. GPU speed and quality are NOT MEASURED; keep the
// STRATA_KFD_ROTG4_FP16_BUDGET opt-in OFF by default.

#include "kfd_global_kv_2bit.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::kfd::kv2bit {

// One FP16 Global KV row across all 13 Global NoPE layers (K and V, 2 heads x 128 dim).
inline constexpr uint64_t kGlobalFp16RowBytes =
    uint64_t{OskarKivi2BitConfig::kNumGlobalLayers} * 2ull *
    OskarKivi2BitConfig::kKvWidth * sizeof(uint16_t); // 13,312

[[nodiscard]] constexpr uint64_t codec_slab_bytes(uint32_t ctx, bool use_rotg4) noexcept {
    return use_rotg4 ? RotG4KvLayout::bytes_for(ctx)
                     : GlobalKvPool2BitLayout::bytes_for(ctx);
}

// Storage only, after the codec and FP16 policy have already been selected.
// A server/batch must retain capacity for its next (unknown) prompt.
[[nodiscard]] constexpr uint32_t cold_layout_rows(uint32_t ctx, size_t live,
        bool single, bool enabled) noexcept {
    return enabled && single && live && live<=ctx ? static_cast<uint32_t>(live) : ctx;
}

// Same headless/global-slab budget as GlobalKv2BitSlabSpec, parameterized by the
// driver's actual VRAM cap (which already accounts for display residency).
[[nodiscard]] constexpr bool fits_headless_global_slab_budget(
    uint64_t slab_bytes, uint64_t vram_cap_bytes) noexcept {
    constexpr uint64_t kFixed   = uint64_t{OskarKivi2BitConfig::kFixedSubtotalMiB} << 20;
    constexpr uint64_t kSlabCap = uint64_t{OskarKivi2BitConfig::kGlobalKvCapMiB} << 20;
    return slab_bytes != 0ull && slab_bytes <= kSlabCap &&
           (kFixed + slab_bytes) <= vram_cap_bytes;
}

struct SingleShotFp16Budget {
    uint32_t fp16_limit{};
    uint64_t slab_bytes{};
    bool used_rotg4_budget{false};
    bool rejected_budget{false};
};

// Returns the fp16_limit fed to bounded_fp16_rows(). With opt_in OFF (default),
// or outside a single-shot run, the legacy GlobalKvPool2BitLayout::fp16_capacity
// is returned bit-identically. With opt_in ON and RotG4 selected, the budget comes
// from RotG4KvLayout::bytes_for(ctx) only if it fits the actual VRAM cap.
[[nodiscard]] constexpr SingleShotFp16Budget single_shot_fp16_budget(
    uint32_t ctx, bool kv_2bit, bool use_rotg4, bool opt_in, bool single_shot,
    uint64_t vram_cap_bytes = uint64_t{OskarKivi2BitConfig::kHeadlessVramMiB} << 20) noexcept {
    const uint64_t legacy_slab = kv_2bit ? GlobalKvPool2BitLayout::bytes_for(ctx) : 0ull;
    const uint32_t legacy_limit = kv_2bit
        ? GlobalKvPool2BitLayout::fp16_capacity(ctx)
        : ctx;
    if (!kv_2bit || !opt_in || !single_shot || !use_rotg4) {
        return {legacy_limit, legacy_slab, false, false};
    }
    const uint64_t slab = RotG4KvLayout::bytes_for(ctx);
    if (!fits_headless_global_slab_budget(slab, vram_cap_bytes)) {
        return {legacy_limit, slab, false, true};
    }
    const uint32_t rotg4_fp16_rows = static_cast<uint32_t>(
        std::min<uint64_t>(ctx, slab / kGlobalFp16RowBytes));
    return {std::max(legacy_limit, rotg4_fp16_rows), slab, true, false};
}

} // namespace strata::kfd::kv2bit

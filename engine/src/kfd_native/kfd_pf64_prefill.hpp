#pragma once
// KFD Native PF64/PF128 High-Throughput Prefill Planner & Dispatch Contract (gfx1101)
// Path A (Default, KL=0): exact int32 dot-product IQ3 Pack=8 scaled across Rows in {8, 16, 32, 64}.
// Path B (Experimental, gated --prefill64/--prefill128): FP16 WMMA PF64/PF128 until KL=0 isolated.

#include <algorithm>
#include <bit>
#include <cstdint>

namespace strata::kfd {

enum class PrefillPathMode : uint8_t {
    ScalarM1        = 0, // --prefill1 reference
    ExactIq3Pack8   = 1, // Default KL=0 (Rows in {8, 16, 32, 64}, Pack=8)
    WmmaPf64Gated   = 2, // Experimental --prefill64 (requires KL gate verification)
    WmmaPf128Gated  = 3, // Experimental --prefill128 (requires KL gate verification)
};

struct Pf64PrefillConfig {
    PrefillPathMode mode{PrefillPathMode::ExactIq3Pack8};
    int32_t         max_prefill_m{64};     // 16, 32, 64, or 128
    int32_t         iq3_pack_rows{8};      // Pack=8 proven optimal on gfx1101 (Pack=16 regressed -3.6%)
    int32_t         swa_window{2048};
    bool            tree_mode{true};
    bool            batch_rmsnorm_qknorm_gqa{true}; // eliminates 3*rows*52 per-row PM4 dispatches
};

// SWA slack required when a single prefill block writes `max_tile` rows before row 0 reads.
[[nodiscard]] constexpr int32_t prompt_kv_capacity_for_tile(
    int32_t window, int32_t context, int32_t max_tile) noexcept {
    return window + ((context > window) ? max_tile : 0);
}

// Replay starts back at the end of the prompt. Retain its oldest visible
// position through the last possible speculative store of the reference run.
[[nodiscard]] constexpr int32_t verify_replay_capacity(
    int32_t capacity, int32_t window, int32_t prompt, int32_t live_bound) noexcept {
    const int32_t first = std::max(0, prompt - window + 1);
    return std::max(capacity, live_bound - first);
}

// The separate 128-row WMMA projections halve repeated weight tile reads
// versus fused 64-row Gate+Up. Small and narrow grids still favor fusion.
[[nodiscard]] constexpr bool use_wide_ffn_projection(uint32_t rows, int32_t width) noexcept {
    return rows >= 256 && rows % 128 == 0 && width >= 16384;
}

// Only the 8/16-row tails can be padded. Do not build or select a wider
// stream than a full prompt can use. The non-WMMA row kernels stop at 64.
[[nodiscard]] constexpr int32_t effective_prefill_tile(
    int32_t requested, int32_t prompt_bound, bool has_wmma, bool batched_positions = true) noexcept {
    if (!batched_positions) return 16; // GttControlSlot::prompt_states only covers the short tiles.
    const auto bound = std::min({requested, prompt_bound, has_wmma ? 512 : 64});
    return static_cast<int32_t>(std::bit_floor(static_cast<uint32_t>(std::max(16, bound))));
}

// Include the padded tail without exceeding the allocated context. The live
// bound already includes the speculative stores of linear DFlash-2.
[[nodiscard]] constexpr int32_t bounded_fp16_rows(uint64_t live, uint32_t capacity) noexcept {
    return static_cast<int32_t>(std::min<uint64_t>((live + 15u) & ~uint64_t{15}, capacity));
}

struct PrefillScratchRows {
    uint64_t activation, norm, quant, attention, projection, verify;
};

// The row kernels materialize an FP32 norm and attention output. Wide WMMA
// writes FP16 directly, except for compressed attention and the INT8 post-norm
// fallback. Split-K projections need up to four partials per verify row.
[[nodiscard]] constexpr PrefillScratchRows prefill_scratch_rows(
    uint32_t tile, uint32_t verify, bool wmma, bool fp16_post_norm, bool compressed) noexcept {
    const uint32_t row = wmma ? std::min(tile, 32u) : tile;
    return {
        .activation = std::max(tile, verify),
        .norm = row,
        .quant = std::max(fp16_post_norm ? row : tile, verify),
        .attention = compressed ? tile : row,
        .projection = std::max(tile, 4u * verify),
        .verify = verify,
    };
}

struct FfnScratchBytes {
    uint64_t gate, up;
};

[[nodiscard]] constexpr FfnScratchBytes ffn_scratch_bytes(
    uint64_t rows, uint32_t width, bool all_wide_fused) noexcept {
    const uint64_t separate = (all_wide_fused ? std::min<uint64_t>(64, rows) : rows) * width * sizeof(float);
    const uint64_t fused = rows * width * sizeof(uint16_t);
    return {std::max(fused, separate), separate};
}

// Snap live tail rows to the smallest pre-built StaticIB width in {8, 16, 32, 64, 128, 256, 512}.
[[nodiscard]] constexpr int32_t pf64_tile_width(int32_t live, int32_t max_prefill_m = 64) noexcept {
    if (live <= 8 || max_prefill_m <= 8) return 8;
    if (live <= 16 || max_prefill_m <= 16) return 16;
    if (live <= 32 || max_prefill_m <= 32) return 32;
    if (live <= 64 || max_prefill_m <= 64) return 64;
    if (live <= 128 || max_prefill_m <= 128) return 128;
    if (live <= 256 || max_prefill_m <= 256) return 256;
    return 512;
}

// Multi-tier tail selector for {512, 256, 128, 64, 32, 16, 8, 1} KFD StaticIB dispatch.
[[nodiscard]] constexpr int32_t select_pf64_prefill_rows(
    int32_t remaining, int32_t capacity, int32_t max_prefill_m, bool tree) noexcept {
    if (max_prefill_m >= 512 && remaining >= 512 && capacity >= 512) return 512;
    if (max_prefill_m >= 256 && remaining >= 256 && capacity >= 256) return 256;
    if (max_prefill_m >= 128 && remaining >= 128 && capacity >= 128) return 128;
    if (max_prefill_m >= 64 && remaining >= 64 && capacity >= 64) return 64;
    if (max_prefill_m >= 32 && remaining >= 32 && capacity >= 32) return 32;
    if (max_prefill_m >= 16 && remaining >= 16 && capacity >= 16) return 16;
    if (tree && remaining >= 4 && remaining <= max_prefill_m &&
        capacity >= pf64_tile_width(remaining, max_prefill_m)) {
        return remaining; // dispatched via 8-row or 16-row staged tail IB
    }
    return 1;
}

// Exact IQ3 group count for Path A (Pack=8) without exceeding VGPR budget.
[[nodiscard]] constexpr uint32_t pf64_iq3_groups(int32_t rows, int32_t pack = 8) noexcept {
    if (rows <= 0 || pack <= 0) return 0u;
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t p = static_cast<uint64_t>(pack);
    return static_cast<uint32_t>((r + p - 1ull) / p);
}

// StaticIB & activation VRAM budget estimator for PF64/PF128 scaling.
struct Pf64BufferBudget {
    uint64_t activation_bytes{0};
    uint64_t swa_slack_bytes{0};
    uint64_t ib_pool_bytes{0};
    uint64_t total_extra_bytes{0};
};

[[nodiscard]] constexpr Pf64BufferBudget estimate_pf64_budget(
    int32_t max_prefill_m, int32_t num_swa_layers = 39, int32_t kv_width = 256) noexcept {
    if (max_prefill_m <= 0 || num_swa_layers < 0 || kv_width < 0) return Pf64BufferBudget{};
    // Baseline M=16 activation scratch is ~28 MiB; scales linearly with max_prefill_m.
    const uint64_t act_bytes = (static_cast<uint64_t>(max_prefill_m) * (28ull << 20)) / 16ull;
    // SWA slack across 39 SWA layers (K + V, FP16)
    const uint64_t slack_bytes =
        static_cast<uint64_t>(num_swa_layers) * 2ull *
        static_cast<uint64_t>(max_prefill_m) * static_cast<uint64_t>(kv_width) * 2ull;
    // Dedicated ib_prefill pool (2 MiB VRAM = 4 x 512 KiB slices for 64/32/16/8 IBs)
    const uint64_t ib_bytes = (max_prefill_m > 16) ? (2ull << 20) : (1ull << 20);
    return Pf64BufferBudget{
        .activation_bytes = act_bytes,
        .swa_slack_bytes = slack_bytes,
        .ib_pool_bytes = ib_bytes,
        .total_extra_bytes = act_bytes + slack_bytes + ib_bytes,
    };
}

} // namespace strata::kfd

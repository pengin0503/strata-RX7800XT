// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "mix_ttm_cgroup_guard.hpp"

namespace strata::mix {

inline constexpr uint64_t kVramGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kVramMiB = 1024ULL * 1024ULL;

// Minimum free VRAM headroom preserved during HIP prefill (ROCm 10.2 / gfx1101)
// so hipBLASLt workspace probes and GDN scratch never trigger hipErrorOutOfMemory.
constexpr uint64_t kPrefillHipHeadroomMarginBytes = 256ULL * kVramMiB;

// Upper bound for HIP single-allocation contiguous probe, mirroring XeStrata 178807df:
//   clamp(total_vram_bytes / 4, 1 GiB, 4 GiB)
// On 16 GiB RX 7800 XT (gfx1101), returns exactly 4 GiB.
constexpr uint64_t hip_max_alloc_probe_cap(uint64_t total_vram_bytes) noexcept {
    constexpr uint64_t kMinProbe = 1ULL * kVramGiB;
    constexpr uint64_t kMaxProbe = 4ULL * kVramGiB;
    const uint64_t quarter = total_vram_bytes / 4ULL;
    const uint64_t floored = quarter > kMinProbe ? quarter : kMinProbe;
    return floored < kMaxProbe ? floored : kMaxProbe;
}

// Compute usable prefill budget on HIP after enforcing the >= 256 MiB headroom margin.
// Saturates at 0 if free_bytes <= kPrefillHipHeadroomMarginBytes (no unsigned underflow).
constexpr uint64_t prefill_hip_budget_bytes(uint64_t free_bytes, uint64_t cap_bytes) noexcept {
    if (free_bytes <= kPrefillHipHeadroomMarginBytes) return 0ULL;
    const uint64_t usable = free_bytes - kPrefillHipHeadroomMarginBytes;
    return usable < cap_bytes ? usable : cap_bytes;
}

// Overflow-safe half-open interval disjointness checker ensuring p_rctr
// [rctr_off, rctr_off + rctr_bytes) never overlaps any aliased scratch range
// [scratch_off, scratch_off + scratch_bytes) on an in-order stream.
struct PrefillRctrDisjointCheck {
    uint64_t rctr_off = 0;
    uint64_t rctr_bytes = 0;

    static constexpr bool valid_range(uint64_t off, uint64_t bytes) noexcept {
        return off <= (std::numeric_limits<uint64_t>::max() - bytes);
    }

    constexpr bool disjoint_from(uint64_t scratch_off, uint64_t scratch_bytes) const noexcept {
        if (!valid_range(rctr_off, rctr_bytes) || !valid_range(scratch_off, scratch_bytes)) {
            return false;
        }
        if (rctr_bytes == 0ULL || scratch_bytes == 0ULL) return true;
        const uint64_t rctr_end = rctr_off + rctr_bytes;
        const uint64_t scratch_end = scratch_off + scratch_bytes;
        return rctr_end <= scratch_off || scratch_end <= rctr_off;
    }

    constexpr bool disjoint_from_all(const uint64_t* offs, const uint64_t* sizes, size_t count) const noexcept {
        if (count == 0) return valid_range(rctr_off, rctr_bytes);
        if (!offs || !sizes) return false;
        for (size_t i = 0; i < count; ++i) {
            if (!disjoint_from(offs[i], sizes[i])) return false;
        }
        return true;
    }
};

// Immediate post-prefill GPU workspace release policy for tight 16 GiB VRAM budgets:
// release immediately if the workspace is non-empty and either exceeds retain_cap
// or keeping it would leave free VRAM below the 256 MiB HIP headroom margin.
constexpr bool should_release_prefill_ws_immediately(
    uint64_t ws_bytes, uint64_t free_after_bytes, uint64_t retain_cap) noexcept {
    if (ws_bytes == 0ULL) return false;
    if (ws_bytes > retain_cap) return true;
    return free_after_bytes < kPrefillHipHeadroomMarginBytes;
}

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B 16 GiB RX 7800 XT (gfx1101) Recipe Guards
// Adapted from operational findings in ouroborosofficial/qwen4-35b-16gb-recipe:
//   - RDNA3 Hadamard k5v4 KV (~5.94 MiB/1K = 6080 B/tok) replaces Blackwell nvfp4
//     while preserving the STRATA_KV_FP8=0 invariant.
//   - Depth-aware concurrency cap prevents deep multi-slot KV from starving
//     hot MoE expert cache (e.g., 8 slots shallow -> 4 slots at 64K -> 1 at 256K).
//   - Cumulative resident KV session guard prevents stale deep prefix-cache
//     sessions from wedging subsequent requests on 16 GiB cards.
// Formally verified in proofs/lean/Qwen4RecipeRx7800xt.lean.
// ---------------------------------------------------------------------------

enum class KvFormatKind : uint8_t {
    Fp16 = 0,
    Int8 = 1,
    K8V4 = 2,
    K5V4 = 3,
};

constexpr uint64_t kQwen4ProdContextCapTokens = 262144ULL;

// Bytes per token across all attention layers for Qwen4-35B-A3B on RX 7800 XT.
// Note: FP8 and NVFP4 are intentionally omitted (STRATA_KV_FP8=0 / no gfx1101 FP4).
constexpr uint64_t kv_bytes_per_token_qwen4_35b(KvFormatKind fmt) noexcept {
    switch (fmt) {
        case KvFormatKind::K5V4: return 6080ULL;   // ~5.94 MiB / 1K tokens (Hadamard K5/V4)
        case KvFormatKind::K8V4: return 7552ULL;   // ~7.38 MiB / 1K tokens
        case KvFormatKind::Int8: return 11800ULL;  // ~11.52 MiB / 1K tokens
        case KvFormatKind::Fp16: return 23600ULL;  // ~23.05 MiB / 1K tokens
    }
    return 11800ULL;
}

// Compute the safe concurrent slot ceiling so active KV never starves hot MoE experts.
// Guarantees: when min_expert_cache_bytes < pool_bytes and per_slot_bytes <= kv_budget,
//   recommended_slots * (ctx_per_slot * kv_bpt) + min_expert_cache_bytes <= pool_bytes.
constexpr uint32_t recommend_max_running_slots(
    uint64_t ctx_per_slot,
    uint64_t kv_bpt,
    uint64_t vram_kv_and_expert_pool_bytes,
    uint64_t min_expert_cache_bytes,
    uint32_t configured_max_running) noexcept {
    if (configured_max_running == 0U) return 0U;
    if (vram_kv_and_expert_pool_bytes <= min_expert_cache_bytes) return 1U;
    if (ctx_per_slot == 0ULL || kv_bpt == 0ULL) return configured_max_running;

    const uint64_t kv_budget = vram_kv_and_expert_pool_bytes - min_expert_cache_bytes;
    if (ctx_per_slot > (std::numeric_limits<uint64_t>::max() / kv_bpt)) {
        return 1U;
    }
    const uint64_t per_slot_bytes = ctx_per_slot * kv_bpt;
    const uint64_t fit = kv_budget / per_slot_bytes;
    if (fit == 0ULL) return 1U;
    return fit < static_cast<uint64_t>(configured_max_running)
               ? static_cast<uint32_t>(fit)
               : configured_max_running;
}

struct DepthAwareConcurrencyGuard {
    uint64_t pool_bytes = 8ULL * kVramGiB;             // Shared elastic-KV + hot-expert VRAM pool
    uint64_t min_expert_cache_bytes = 6ULL * kVramGiB; // Minimum hot MoE expert residency floor
    uint32_t configured_max_running = 8U;
    KvFormatKind kv_format = KvFormatKind::K5V4;

    constexpr uint32_t max_slots_for_depth(uint64_t ctx_per_slot) const noexcept {
        return recommend_max_running_slots(
            ctx_per_slot,
            kv_bytes_per_token_qwen4_35b(kv_format),
            pool_bytes,
            min_expert_cache_bytes,
            configured_max_running);
    }
};

// Overflow-safe deficit calculation for cumulative resident KV sessions.
// Returns the minimum number of resident tokens that must be evicted before admitting
// `incoming_tokens` so `(current_resident_tokens - evicted) + incoming_tokens <= cap_tokens`.
constexpr uint64_t eviction_deficit_tokens(
    uint64_t current_resident_tokens,
    uint64_t incoming_tokens,
    uint64_t cap_tokens) noexcept {
    if (incoming_tokens >= cap_tokens) return current_resident_tokens;
    const uint64_t headroom = cap_tokens - incoming_tokens;
    if (current_resident_tokens <= headroom) return 0ULL;
    return current_resident_tokens - headroom;
}

struct CumulativeKvSessionGuard {
    uint64_t max_cumulative_resident_tokens = kQwen4ProdContextCapTokens;

    constexpr uint64_t deficit_for(
        uint64_t current_resident_tokens, uint64_t incoming_tokens) const noexcept {
        return eviction_deficit_tokens(
            current_resident_tokens, incoming_tokens, max_cumulative_resident_tokens);
    }

    constexpr bool needs_eviction(
        uint64_t current_resident_tokens, uint64_t incoming_tokens) const noexcept {
        return deficit_for(current_resident_tokens, incoming_tokens) > 0ULL;
    }
};

// ---------------------------------------------------------------------------
// Strata 0.2.36 Host-Pinned RAM / TTM / cgroup / WDDM Helper Hooks
// Wires mix_ttm_cgroup_guard.hpp into the mix VRAM guard surface while
// preserving all existing APIs above unchanged.
// ---------------------------------------------------------------------------

struct HostPinnedRamBudgetGuard {
    uint64_t ttm_pages_limit_bytes = 0ULL;
    uint64_t os_reserve_bytes = kDefaultOsReserveBytes;
    bool is_windows_wddm = false;

    constexpr uint64_t safe_budget_bytes(
        uint64_t avail_ram_bytes, uint64_t requested_bytes) const noexcept {
        return compute_safe_pinned_ram_budget_bytes(
            avail_ram_bytes, ttm_pages_limit_bytes, requested_bytes, os_reserve_bytes);
    }

    constexpr bool should_flush_slab(size_t slabs_queued) const noexcept {
        return should_flush_wddm_seeding_batch(slabs_queued, is_windows_wddm);
    }
};

}  // namespace strata::mix

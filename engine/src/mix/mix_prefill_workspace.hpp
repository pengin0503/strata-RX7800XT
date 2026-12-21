// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
#pragma once

#include <cstddef>

namespace strata::mix {

constexpr size_t align_up_64(size_t x) noexcept { return (x + 63u) & ~size_t(63u); }
constexpr size_t align_up_256(size_t x) noexcept { return (x + 255u) & ~size_t(255u); }

// Snapshot once per prefill request, not per process. The dynamic chunk size
// still uses the conservative, unpruned budget so the selected shape is stable.
struct PrefillWorkspace {
    bool compact;
    bool fused;
    bool combine;
    bool gpu_router;
    bool layer_lora;

    constexpr bool rotation() const noexcept { return !compact || !fused; }
    // Even with fusion, a layer adapter can require the original FP32 shared
    // activations or gathered inputs. Do not base allocation on current scales.
    constexpr bool lora_or_unfused() const noexcept { return !compact || !fused || layer_lora; }
    constexpr bool slots() const noexcept { return !compact || combine; }
    constexpr bool scatter() const noexcept { return !compact || !combine; }
    constexpr bool host_plan() const noexcept { return !compact || !gpu_router; }
    // When layer_lora == true, apply_moe_down_lora reads p_gu AFTER down-proj writes p_dn_out,
    // so p_dn_out MUST NOT alias p_gu. Safe to union only when !layer_lora.
    constexpr bool can_union_dn_gu() const noexcept { return !layer_lora; }

    constexpr bool operator==(const PrefillWorkspace& o) const noexcept {
        return compact == o.compact && fused == o.fused && combine == o.combine &&
               gpu_router == o.gpu_router && layer_lora == o.layer_lora;
    }
    constexpr bool operator!=(const PrefillWorkspace& o) const noexcept { return !(*this == o); }

    // True when a workspace allocated for *this contains every optional buffer required by req.
    constexpr bool covers(const PrefillWorkspace& req) const noexcept {
        return (!req.rotation() || rotation()) &&
               (!req.lora_or_unfused() || lora_or_unfused()) &&
               (!req.slots() || slots()) &&
               (!req.scatter() || scatter()) &&
               (!req.host_plan() || host_plan()) &&
               (!req.layer_lora || layer_lora) &&
               (!req.gpu_router || gpu_router);
    }
};

// Model-agnostic & quant-agnostic workspace reuse and zero-fill policy for 16 GiB VRAM budgets.
struct PrefillWorkspaceReusePolicy {
    // Bound retained GPU/host prefill arenas so multi-turn short/medium prefills skip
    // hipMalloc/hipHostMalloc while large chunks release VRAM back to decode/KV headroom.
    static constexpr size_t kDefaultGpuRetainCapBytes = 128ULL * 1024ULL * 1024ULL;
    static constexpr size_t kDefaultHostRetainCapBytes = 128ULL * 1024ULL * 1024ULL;

    static constexpr bool can_reuse_capacity(size_t current_cap, size_t required_bytes) noexcept {
        return current_cap > 0 && current_cap >= required_bytes;
    }

    static constexpr bool should_retain_after_prefill(
        size_t arena_bytes, size_t retain_cap_bytes, bool reuse_enabled) noexcept {
        return reuse_enabled && arena_bytes > 0 && arena_bytes <= retain_cap_bytes;
    }

    // Only router_fused() reads/writes p_rctr (and self-resets each token's counter to 0).
    // Returns 0 when every chunk in [total_n, cmax] takes the WMMA or FP32 SGEMM router path.
    static constexpr size_t rctr_elems_needed(
        int total_n, int cmax, bool use_wmma_router, bool use_fp32_sgemm_router) noexcept {
        if (total_n <= 0 || cmax <= 0) return 0;
        const int eff_cmax = (total_n < cmax) ? total_n : cmax;
        const int tail_n = total_n % eff_cmax;
        const int min_chunk_n = (tail_n > 0) ? tail_n : eff_cmax;
        const int threshold = use_fp32_sgemm_router ? 16 : (use_wmma_router ? 64 : (eff_cmax + 1));
        if (min_chunk_n >= threshold) return 0;
        if (eff_cmax < threshold) return static_cast<size_t>(eff_cmax);
        return (tail_n > 0 && tail_n < threshold) ? static_cast<size_t>(tail_n) : 0;
    }

    static constexpr bool needs_rctr_zero(
        size_t required_elems, bool reused_same_ptr, size_t prev_zeroed_elems) noexcept {
        return required_elems > 0 && (!reused_same_ptr || required_elems > prev_zeroed_elems);
    }
};

}  // namespace strata::mix

// engine/include/strata/core/qwen4_flash_tier_planner.hpp
// Qwen4-Flash (Qwen3.8-Flash-Next: 125B main + 51B N-gram PLE + 4B MTP, 6B active,
// 48L = 36 GDN + 12 QSA, 512 experts, 10 routed + 1 shared, n_embd=2560, n_ff=640)
// 3-Tier Memory & Streaming Planner for RX 7800 XT (14.50 GiB Safe HIP Cap) +
// 32 GB DDR5-5600 + NVMe SSD.
//
// Bridges Strata's unwired primitives:
//   - mira_tier_policy.hpp   (95% HOT + 5% STAGE VRAM expert slots)
//   - ngq2_ple_avx512.hpp    (2.0-bit Trellis PLE compression for 51B N-gram table)
//   - router_lookahead_v2.hpp (cross-layer Top-K prefetch for 512-expert routing)
//
// Strictly header-only, zero-alloc, opt-in planning helper (PR #11 Wave 1).
#pragma once

#include "strata/core/mira_tier_policy.hpp"
#include "strata/kernels/ngq2_ple_avx512.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::core {

struct Qwen4FlashGeometry {
    int n_layers = 48;            // 36 GDN + 12 QSA
    int n_gdn_layers = 36;
    int n_qsa_layers = 12;
    int n_embd = 2560;
    int n_ff_expert = 640;
    int n_experts = 512;
    int n_routed_active = 10;
    int n_shared_experts = 1;
    uint64_t main_params = 125000000000ULL;
    uint64_t ple_params  = 51000000000ULL;
    uint64_t mtp_params  = 4000000000ULL;
};

struct HostMemoryProfile {
    double vram_safe_cap_gib = 14.50;   // RX 7800 XT (16 GB) Safe HIP Cap (WDDM/ROCm headroom)
    double host_ram_total_gib = 32.0;   // Stock 32 GB DDR5-5600
    double host_ram_os_reserve_gib = 8.0;
    double nvme_read_gbps = 5.0;        // PCIe Gen4 NVMe sustained random-block read estimate
};

struct Qwen4FlashTierPlan {
    // Resident VRAM breakdown (GiB)
    double vram_non_expert_gib = 0.0;   // Dense/GDN/QSA/norms/shared experts/KV/workspace
    double vram_kv_and_gdn_gib = 0.0;   // 36 GDN states + 12 QSA KV (Octave-Q4/Q8)
    double vram_expert_budget_gib = 0.0;
    uint32_t vram_expert_slots_total = 0;
    uint32_t vram_expert_slots_hot = 0;
    uint32_t vram_expert_slots_stage = 0;

    // 51B N-gram PLE footprint (GiB)
    double ple_bf16_gib = 0.0;
    double ple_ngq2_gib = 0.0;          // 2.008 bpp NGQ2/CP2 compressed PLE
    bool ple_fits_host_ram = false;

    // Main 125B routed experts footprint (GiB)
    double routed_experts_total_gib = 0.0;
    double host_ram_expert_cache_gib = 0.0;
    double nvme_cold_spill_gib = 0.0;
    bool requires_nvme_tier = false;

    // Per-token active transfer estimate (when expert misses VRAM)
    double expert_size_mib = 0.0;
    int lookahead_prefetch_experts = 10;
};

/// Compute an exact 3-tier execution plan for Qwen4-Flash (125B-A6B + 51B PLE)
/// given a target weight quantization (default 4.25 bpw IQ4/Q4_K_M) and context length.
inline Qwen4FlashTierPlan plan_qwen4_flash_3tier(
    const HostMemoryProfile& hw = {},
    double routed_bpw = 4.25,
    int ctx_tokens = 32768,
    bool octave_kv_q4 = true,
    const MiraTierConfig& mira_cfg = {true, 0.95f}) noexcept {
    constexpr Qwen4FlashGeometry g{};
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;

    Qwen4FlashTierPlan p{};
    if (!std::isfinite(routed_bpw) || routed_bpw <= 0.0 ||
        !std::isfinite(hw.vram_safe_cap_gib) || hw.vram_safe_cap_gib < 0.0 ||
        !std::isfinite(hw.host_ram_total_gib) || hw.host_ram_total_gib < 0.0 ||
        !std::isfinite(hw.host_ram_os_reserve_gib) || hw.host_ram_os_reserve_gib < 0.0) {
        return p;
    }

    // Single routed SwiGLU expert: 3 * n_embd * n_ff_expert parameters
    const double params_per_expert = 3.0 * static_cast<double>(g.n_embd) * static_cast<double>(g.n_ff_expert);
    const double bytes_per_expert = params_per_expert * (routed_bpw / 8.0);
    if (!std::isfinite(bytes_per_expert) || bytes_per_expert <= 0.0) {
        return p;
    }
    p.expert_size_mib = bytes_per_expert / kMiB;

    const double total_routed_experts = static_cast<double>(g.n_layers) * static_cast<double>(g.n_experts);
    p.routed_experts_total_gib = (total_routed_experts * bytes_per_expert) / kGiB;

    // Resident non-routed VRAM: dense attention/GDN projections, norms, shared experts, output head (~3.6 GiB @ Q6/Q8)
    // plus HIP scratchpad/workspace (~0.9 GiB)
    const double resident_core_gib = 4.50;

    // KV + GDN recurrent state:
    // 36 GDN layers * 32 heads * 128 * 128 * 2B (fp16) ~= 0.036 GiB
    // 12 QSA layers * 2 KV heads * 256 dim * 2 (K+V) * ctx * bytes_per_elem
    const double kv_bytes_per_elem = octave_kv_q4 ? 0.5625 : 1.0625;  // Q4_0 vs Q8_0
    const double qsa_kv_bytes = static_cast<double>(g.n_qsa_layers) * 2.0 * 256.0 * 2.0 *
                                static_cast<double>((std::max)(0, ctx_tokens)) * kv_bytes_per_elem;
    const double gdn_state_bytes = static_cast<double>(g.n_gdn_layers) * 32.0 * 128.0 * 128.0 * 2.0;
    p.vram_kv_and_gdn_gib = (qsa_kv_bytes + gdn_state_bytes) / kGiB;
    p.vram_non_expert_gib = resident_core_gib + p.vram_kv_and_gdn_gib;

    // Remaining VRAM for MIRA 2-tier (HOT + STAGE) routed expert cache
    p.vram_expert_budget_gib = (std::max)(0.0, hw.vram_safe_cap_gib - p.vram_non_expert_gib);
    const double raw_slots = (p.vram_expert_budget_gib * kGiB) / bytes_per_expert;
    p.vram_expert_slots_total = (!std::isfinite(raw_slots) || raw_slots <= 0.0)
        ? 0u
        : static_cast<uint32_t>((std::min)(raw_slots, static_cast<double>((std::numeric_limits<uint32_t>::max)())));
    const MiraSlotSplit split = mira_compute_split(p.vram_expert_slots_total, mira_cfg);
    p.vram_expert_slots_hot = split.hot_slots;
    p.vram_expert_slots_stage = split.stage_slots;

    // 51B N-gram PLE table: BF16 (~95.0 GiB) vs NGQ2 2-bit (~11.92 GiB)
    p.ple_bf16_gib = (static_cast<double>(g.ple_params) * 2.0) / kGiB;
    p.ple_ngq2_gib = (static_cast<double>(g.ple_params) * (strata::kernels::ngq2_ple::kQwen4Ngq2Bpp / 8.0)) / kGiB;

    const double usable_ram_gib = (std::max)(0.0, hw.host_ram_total_gib - hw.host_ram_os_reserve_gib);
    p.ple_fits_host_ram = (p.ple_ngq2_gib <= usable_ram_gib * 0.60);

    // Remaining host RAM after pinning/caching compressed PLE (if kept in RAM)
    const double ram_after_ple = p.ple_fits_host_ram ? (usable_ram_gib - p.ple_ngq2_gib) : usable_ram_gib;
    p.host_ram_expert_cache_gib = (std::max)(0.0, ram_after_ple);

    const double in_memory_experts_gib = p.vram_expert_budget_gib + p.host_ram_expert_cache_gib;
    p.nvme_cold_spill_gib = (std::max)(0.0, p.routed_experts_total_gib - in_memory_experts_gib);
    p.requires_nvme_tier = (p.nvme_cold_spill_gib > 0.01);
    p.lookahead_prefetch_experts = g.n_routed_active;
    return p;
}

}  // namespace strata::core

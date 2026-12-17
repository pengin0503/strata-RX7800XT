// src/q4lite/q4_tier.hpp - which routed experts live in VRAM when the card cannot hold all of them (16 GiB RX 7800 XT / 12 GB fit).
//
// The expert slabs of Section 4 are addressed through the slab_ptrs table (one pointer per (layer, expert)); a pointer may point into the VRAM pool or into pinned host memory
// that the kernels read in place over PCIe.  expert_hot_order() ranks the (layer, expert) pairs hottest first from the file's own profile; GpuModel::load_experts()
// (q4_tier.cu) fills the VRAM pool with the best ones that fit the budget and puts the rest into pinned host memory (or optional read-only SSD).
#pragma once

#include "strata/q4lite/q4_file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

// Inputs for computing the effective VRAM expert pool budget on single-GPU cards (e.g., RX 7800 XT 16 GiB).
struct TierBudgetConfig {
    uint64_t total_expert_bytes = 0;    // total bytes across all routed expert slabs (Section 4)
    uint64_t requested_budget = ~0ull;  // caller-provided VRAM budget (or ~0ull for auto)
    double vram_frac = -1.0;            // >= 0: requested fraction of total_expert_bytes
    uint64_t free_vram_bytes = 0;       // current free device VRAM
    uint64_t total_vram_bytes = 0;      // total device VRAM
    uint64_t safe_cap_mib = 0;          // STRATA_HIP_SAFE_CAP_MIB / STRATA_SAFE_HIP_CAP_MIB / STRATA_VRAM_CAP_MIB
    uint64_t headroom_mib = 0;          // optional STRATA_Q4_VRAM_HEADROOM_MIB reserve
    uint64_t table_overhead_bytes = 0;  // VRAM required by d_experts + slab_tab_ metadata tables
    bool integrated = false;            // unified-memory / iGPU flag
};

// Summary of a deterministic tier placement (tier 0 = VRAM, tier 1 = pinned host RAM, tier 2 = read-only SSD).
struct TierPlacementSummary {
    uint64_t vram_bytes = 0;
    uint64_t host_bytes = 0;
    uint64_t ssd_bytes = 0;
    uint64_t max_ssd_slab_bytes = 0;
    int vram_count = 0;
    int host_count = 0;
    int ssd_count = 0;
};

// Lightweight telemetry counters for eliminated redundant tier migrations / copies.
struct TierTransferStats {
    uint64_t redundant_load_skips = 0;
    uint64_t redundant_load_bytes_saved = 0;
    uint64_t redundant_stage_layer_skips = 0;
    uint64_t redundant_slab_tab_updates_skipped = 0;
    uint64_t direct_host_window_reads = 0;
};

// The (layer, expert) pairs k = il * n_exp + eid, hottest first.  Source: Section 1 `sq.expert_profile_strp` (activation counts) when it parses, else `sq.rank_map`
// (per layer: the experts in rank order, ranks interleaved over layers), else expert id order.  `how` says which one was used.
bool expert_hot_order(const Q4File& f, std::vector<uint32_t>& order, std::string& how);

// Compute the effective VRAM budget for routed experts: enforces safe_cap_mib even when vram_frac >= 0,
// accounts for device metadata table overhead (d_experts + slab_tab_), and preserves single-GPU 16 GiB headroom.
uint64_t compute_effective_vram_budget(const TierBudgetConfig& cfg) noexcept;

// Deterministically assign each expert slab k in [0, n) to tier 0 (VRAM), tier 1 (pinned RAM), or tier 2 (RO-SSD),
// tail-packing smaller hot slabs into remaining VRAM and pinned-RAM headroom to minimize fragmentation/slack.
TierPlacementSummary plan_expert_tiers(const std::vector<uint64_t>& slab_bytes,
                                       const std::vector<uint32_t>& order,
                                       uint64_t vram_budget,
                                       uint64_t pinned_ram_cap,
                                       bool allow_ro_ssd,
                                       std::vector<uint8_t>& out_tier);

// Free device memory in bytes as the budget code should see it (q4_tier.cu).  Discrete cards: cudaMemGetInfo.  Integrated GPUs (cudaDevAttrIntegrated, GB10 / Strix / Apple-style
// unified memory) share the system RAM and cudaMemGetInfo counts the page cache as used: there it is /proc/meminfo MemAvailable minus 6 GiB for the OS (Linux).
// total_bytes / integrated may be null.
uint64_t q4_free_device_bytes(int device, uint64_t* total_bytes = nullptr, bool* integrated = nullptr);

// Snapshot of redundant transfer/migration skips recorded by q4_tier.cu.
TierTransferStats q4_tier_transfer_stats() noexcept;

// text for --info: what the profile / rank map blobs of the file look like (first bytes, sizes)
std::string describe_profile(const Q4File& f);

}  // namespace strata::q4lite

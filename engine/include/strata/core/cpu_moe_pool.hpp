// include/strata/core/cpu_moe_pool.hpp - Universal Concurrent CPU-Miss MoE Policy & Online Calibrator.
//
// Applies concurrent VRAM-hit + CPU-miss (+ optional PCIe-DMA) execution universally across ALL GPUs
// and ALL backends (CUDA, HIP, SYCL) whenever effective VRAM expert residency drops below 100% --
// whether on 8-16 GB cards at C1 OR on 24-32 GB cards (RTX 5090 / 4090 / 3090 / R9700 / Arc Pro B70)
// under high concurrency (C8 / C16 / C32), long context (512K-1M), or large quants (UD-Q8_K_XL / Ultra).
//
// Invariants:
//   - Zero overhead when 100% resident (pool_frac >= cpu_on_pool_frac): stays completely dormant
//     (0 worker threads launched, 0 latency added).
//   - Driven by effective runtime pool_frac + measured pinned H2D link bandwidth (link_gbs) +
//     online self-calibration against PCIe DMA copy (never slows down a fast PCIe 5.0 link when DMA wins).
//   - Explicit user override via STRATA_CPU_EXPERTS=auto|0|N (or --cpu-experts) and --pcie-frac always wins.
//   - Pure host C++20 (zero GPU headers): compiles identically in CUDA, HIP, SYCL, and CPU unit tests.
#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

namespace strata::core {

enum class CpuExpertsMode : int {
    Auto  = 0,  ///< Dynamic activation from runtime pool_frac + measured link_gbs + online self-calibration
    Off   = 1,  ///< STRATA_CPU_EXPERTS=0|off: prefer 100% GPU PCIe DMA for pinned misses; keep CPU pool dormant
    Fixed = 2,  ///< STRATA_CPU_EXPERTS=N (N >= 1): force concurrent CPU-miss execution with N worker threads
};

struct CpuExpertsConfig {
    CpuExpertsMode mode = CpuExpertsMode::Auto;
    int forced_threads = 0;   ///< > 0 only when mode == CpuExpertsMode::Fixed
};

/// Parses STRATA_CPU_EXPERTS (or --cpu-experts):
///   nullptr / "" / "auto" -> Auto
///   "0" / "off" / "false" / "no" -> Off
///   positive integer N -> Fixed(N) (clamped to [1, 256])
/// Any unrecognized text falls back safely to Auto.
CpuExpertsConfig parse_cpu_experts_env(const char* env) noexcept;

/// Caps default auto CPU-miss worker count on >16-core multi-CCX/NUMA servers to avoid
/// barrier/futex latency spikes on narrow decode misses. Returns 0 when detected_workers <= max_auto_workers
/// (meaning keep ExpertPool's native default untouched), or max_auto_workers when capping applies.
int default_auto_cpu_miss_workers(int detected_workers, int max_auto_workers = 16) noexcept;

/// Thresholds governing universal dynamic CPU-miss activation and online calibration.
struct CpuMoePolicyThresholds {
    double cpu_on_pool_frac = 0.99;   ///< Dormant when pool_frac >= this; active whenever any spill occurs
    double cpu_off_link_gbs = 10.0;   ///< Links >= this (GB/s; PCIe 3.0/4.0/5.0) may switch to pure DMA when CPU pool loses
    double fast_link_ratio  = 0.80;   ///< On very fast links (>= 20 GB/s), jump to pcie_frac=1.0 when link >= ratio * R_cpu and misses fit staging
    double share_ceiling    = 0.95;   ///< Upper clamp for hybrid CPU+PCIe share before DMA-only jump
    double share_floor      = 0.10;   ///< Lower clamp for non-zero hybrid PCIe share
    int    batch_dma_max_rows = 4;    ///< Never drop CPU workers (pcie_frac=1.0) on wide batches where misses exceed staging_cap
};

struct CpuMoeActivationInput {
    CpuExpertsConfig cfg{};
    double pool_frac           = 1.0;   ///< live_gpu_slots / total_expert_pairs in [0.0, 1.0]
    double link_gbs            = 0.0;   ///< measured pinned H2D link speed (GB/s; <= 0 if unprobed)
    int    cpu_workers         = 0;     ///< participating CPU threads (pool workers + host if host_works)
    int    batch_slots         = 0;     ///< configured --batch slots (0/1 = single-slot, >= 2 = concurrent batch)
    int    staging_cap         = 16;    ///< max PCIe blobs GPU staging buffer holds per layer
    bool   discrete_gpu        = true;  ///< false on integrated UMA APUs
    bool   defaults_026        = false; ///< STRATA_DEFAULTS=026 rollback switch
    bool   pcie_explicit       = false; ///< user explicitly passed --pcie-frac
    double explicit_pcie_frac  = -1.0;  ///< user's --pcie-frac value when pcie_explicit == true
    bool   deterministic       = false; ///< --deterministic / STRATA_DETERMINISTIC=1
    bool   pcie_capable        = true;  ///< false when host experts are not PCIe-DMA-accessible (e.g. SYCL xe without --stream-experts)
    bool   user_device_hits    = false; ///< true ONLY when user explicitly set STRATA_VERIFY_DEVICE_HITS
    bool   auto_device_hits    = false; ///< true when per-arch defaults auto-injected STRATA_VERIFY_DEVICE_HITS=1
    bool   pcie_frac_old       = false; ///< STRATA_PCIE_FRAC_DEFAULT=old
    bool   k_rule_on           = true;  ///< pcie_k_rule_default(...)
    bool   hip_build           = false;
    bool   sycl_build          = false;
    double fallback_pcie_frac  = 0.55;  ///< existing probed/base share when link_gbs <= 0 or rollback
    CpuMoePolicyThresholds thr{};
};

struct CpuMoeActivationPlan {
    bool   dormant               = true;  ///< true when pool_frac >= cpu_on_pool_frac (0 threads launched, 0 overhead)
    bool   cpu_miss_enabled      = false; ///< true when concurrent CPU-miss execution is active
    bool   self_calibrate        = false; ///< true when CpuMoeMissPool calibrates CPU-miss vs PCIe-DMA online
    bool   override_auto_devhits = false; ///< true when spill on >16 GiB card yields auto-injected DEVICE_HITS to hybrid CPU+PCIe
    double initial_pcie_frac     = 0.0;   ///< initial PCIe share [0.0 .. 1.0] (0.0 = 100% CPU, 1.0 = 100% GPU PCIe DMA)
    int    worker_override       = 0;     ///< > 0 when STRATA_CPU_EXPERTS=N overrides worker count
    const char* reason           = "resident";
};

/// Pure deterministic planner (zero GPU state; directly unit-tested).
CpuMoeActivationPlan plan_cpu_moe_activation(const CpuMoeActivationInput& in) noexcept;

/// Universal online self-calibrator for concurrent CPU-miss vs PCIe-DMA miss splitting.
/// Works identically for single-token decode (C1), speculative DFlash2/MTP verify windows,
/// and concurrent batched decode (C8 / C16 / C32) across CUDA, HIP, and SYCL.
class CpuMoeMissPool {
public:
    void configure(const CpuMoeActivationPlan& plan, double link_gbs, double avg_blob_bytes,
                   int batch_slots, int staging_cap, bool discrete_gpu, bool defaults_026,
                   bool k_rule_on, bool force_cpu_on,
                   const CpuMoePolicyThresholds& thr = {}) noexcept;

    bool   dormant()           const noexcept { return dormant_; }
    bool   cpu_miss_enabled()  const noexcept { return cpu_miss_enabled_; }
    bool   calibrating()       const noexcept { return calib_on_; }
    double link_gbs()          const noexcept { return link_gbs_; }
    double current_pcie_frac() const noexcept { return cur_pcie_frac_; }
    int    current_pcie_num()  const noexcept;
    int    updates()           const noexcept { return updates_; }

    void mark(double ms_run, int64_t jobs) noexcept;

    /// Call after each decode or batch window (C1, DFlash2/MTP verify, or C8/C16/C32 batch).
    /// Returns updated pcie_frac in [0.0, 1.0] when the split should change, or -1.0 when unchanged.
    /// `out_dma_won` is set true when self-calibration determined pure PCIe DMA beats CPU-miss on a fast link.
    double on_window(double ms_run, int64_t jobs, double cur_frac,
                     double* out_tc_us, double* out_cpu_gbs,
                     bool* out_dma_won = nullptr,
                     int active_batch_rows = 1) noexcept;

    void force_share(double pcie_frac) noexcept;
    void stop_calibration() noexcept { calib_on_ = false; }

    // Wave s11p74: KTransformers hot-expert residency mask & Zen 5 2-slot cold-expert ring
    void rebuild_hot_expert_mask(const std::vector<float>& scores_row_major,
                                 uint32_t num_layers,
                                 uint32_t num_experts,
                                 uint32_t global_budget,
                                 uint32_t per_layer_floor = 0u) {
        hot_expert_mask_ = ::strata::gfx1101::ext_wave3::build_hot_expert_mask(
            scores_row_major, num_layers, num_experts, global_budget, per_layer_floor);
    }
    [[nodiscard]] bool is_hot_expert(uint32_t expert_id) const noexcept {
        return expert_id < hot_expert_mask_.size() && hot_expert_mask_[expert_id] != 0u;
    }
    [[nodiscard]] const std::vector<uint8_t>& hot_expert_mask() const noexcept {
        return hot_expert_mask_;
    }
    [[nodiscard]] ::strata::gfx1101::ext_wave3::ColdExpertRingSlot& cold_ring_slot(uint32_t idx) noexcept {
        return cold_ring_[idx & 1u];
    }
    [[nodiscard]] const ::strata::gfx1101::ext_wave3::ColdExpertRingSlot& cold_ring_slot(uint32_t idx) const noexcept {
        return cold_ring_[idx & 1u];
    }

    // Wave s11p75 (Wave 4 Track 7): Zen 5 VPDPBUSD-only & TL2 L1D-fit default-ON helpers.
    [[nodiscard]] static constexpr int32_t unbias_vpdpbusd_i32(
        int32_t raw_dpbusd_sum, int32_t qy_sum, int32_t bias = 127) noexcept {
        return ::strata::gfx1101::ext_wave4::vpdpbusd_unbias_i32(raw_dpbusd_sum, qy_sum, bias);
    }
    [[nodiscard]] static constexpr uint32_t vpdpbusd_accumulators_per_col(uint32_t nrc_y) noexcept {
        return ::strata::gfx1101::ext_wave4::zen5_vpdpbusd_accumulators_per_col(nrc_y);
    }
    [[nodiscard]] static constexpr uint32_t kquant_x_step(bool is_repacked_kquant) noexcept {
        return ::strata::gfx1101::ext_wave4::zen5_x_step(is_repacked_kquant);
    }
    [[nodiscard]] static constexpr ::strata::gfx1101::ext_wave4::Tl2Split tl2_split(
        uint32_t k, uint32_t bk) noexcept {
        return ::strata::gfx1101::ext_wave4::compute_tl2_split(k, bk);
    }
    [[nodiscard]] static constexpr size_t tl2_tile_bytes(
        uint32_t bm, uint32_t bk, uint32_t batch = 1u) noexcept {
        return ::strata::gfx1101::ext_wave4::tl2_tile_working_set_bytes(bm, bk, batch);
    }
    [[nodiscard]] static constexpr bool tl2_fits_l1d(
        uint32_t bm, uint32_t bk, uint32_t batch = 1u,
        size_t reserve_bytes = 8u * 1024u) noexcept {
        return ::strata::gfx1101::ext_wave4::fits_zen5_l1d(bm, bk, batch, reserve_bytes);
    }
    [[nodiscard]] static constexpr size_t tl2_workspace_bytes(
        size_t k, size_t batch, size_t elem_size = sizeof(float)) noexcept {
        return ::strata::gfx1101::ext_wave4::tl2_workspace_bytes(k, batch, elem_size);
    }

private:
    bool   dormant_          = true;
    bool   cpu_miss_enabled_ = false;
    bool   calib_on_         = false;
    bool   discrete_         = true;
    bool   defaults_026_     = false;
    bool   k_rule_on_        = true;
    bool   force_cpu_on_     = false;
    int    batch_slots_      = 0;
    int    staging_cap_      = 16;
    double link_gbs_         = 0.0;
    double blob_bytes_       = 0.0;
    double cur_pcie_frac_    = 0.0;
    CpuMoePolicyThresholds thr_{};

    double  mark_ms_   = 0.0;
    int64_t mark_jobs_ = 0;
    double  acc_ms_    = 0.0;
    int64_t acc_jobs_  = 0;
    int64_t acc_rows_  = 0;
    int     acc_win_   = 0;
    int     updates_   = 0;
    // A10 (#11311): require 2 consecutive slow readings before switching to pure DMA, and periodically
    // re-probe the CPU share so transient RAM pressure never disables CPU-miss workers permanently.
    int     slow_dma_streak_   = 0;
    bool    dma_reprobe_wait_  = false;
    bool    dma_reprobe_trial_ = false;
    int     reprobe_countdown_ = 0;
    int     reprobe_interval_  = 256;
    double  prev_hybrid_frac_  = 0.55;

    std::vector<uint8_t> hot_expert_mask_{};
    std::array<::strata::gfx1101::ext_wave3::ColdExpertRingSlot, 2> cold_ring_{};
    static_assert(!::strata::gfx1101::ext_wave3::ColdExpertRingSlot::kUseVpdpbssd,
                  "Zen 5 cold-expert ring must not require VPDPBSSD");
    static_assert(alignof(::strata::gfx1101::ext_wave3::ColdExpertRingSlot) == 64u,
                  "ColdExpertRingSlot must be 64-byte cacheline aligned");
    static_assert(::strata::gfx1101::ext_wave4::kZen5HasVpdpbusd &&
                      !::strata::gfx1101::ext_wave4::kZen5HasVpdpbssd,
                  "Zen 5 must use VPDPBUSD only (NO VPDPBSSD)");
    static_assert(::strata::gfx1101::ext_wave4::kZen5L1dBytes == 48u * 1024u,
                  "Zen 5 L1D invariant must be 48 KiB");
};

}  // namespace strata::core

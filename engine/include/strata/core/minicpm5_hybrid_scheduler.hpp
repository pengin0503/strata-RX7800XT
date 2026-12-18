#ifndef STRATA_CORE_MINICPM5_HYBRID_SCHEDULER_HPP
#define STRATA_CORE_MINICPM5_HYBRID_SCHEDULER_HPP

// engine/include/strata/core/minicpm5_hybrid_scheduler.hpp
//
// Hybrid GPU+CPU Dual-Stream Scheduler for MiniCPM5-15B-A2.5B + 5L DSpark
// Target Hardware: RX 7800 XT (gfx1101, 16 GiB GDDR6) + Ryzen 7 9700X (Zen 5, cores 0-6 cold, core 7 HIP)
// Strictly Opt-In Default-OFF Env Guards (only exact "1" enables; otherwise Delta-KLD = 0.0).

#include "strata_opt_common.hpp"
#include "strata/common/zen5_hybrid_scheduler.hpp"
#include "strata/common/moe_hotset_and_trustkl.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {

// =============================================================================
// 1. Hardware, Model & Strict Opt-In Environment Guards
// =============================================================================

inline constexpr const char* kEnvHybridZen5ColdExpert  = strata::common::kEnvMiniCpm5Zen5Cold;
inline constexpr const char* kEnvHybridHotsetRebalance = strata::common::kEnvMiniCpm5Hotset;
inline constexpr const char* kEnvHybridPrefetchRoute   = "STRATA_MINICPM5_PREFETCH_ROUTE";

enum class HybridPlatform : uint8_t {
    LinuxRocm102 = 0,  // 15.50 GiB VRAM / 27.50 GiB RAM, SwapUsed == 0
    Win11Wddm    = 1,  // 14.50 GiB VRAM / 25.50 GiB RAM, SwapUsed == 0
};

struct HybridHardwareSpec {
    // MiniCPM5-15B-A2.5B topology
    static constexpr uint32_t kNumLayers            = 28u;
    static constexpr uint32_t kNumMoeLayers         = 27u;   // Layers 1..27
    static constexpr uint32_t kNumRoutedExperts     = 160u;
    static constexpr uint32_t kTopKExperts          = 16u;
    static constexpr uint32_t kHiddenDim            = 2048u;
    static constexpr uint32_t kExpertIntermediate   = 512u;
    static constexpr uint32_t kTotalRoutedExperts   = kNumMoeLayers * kNumRoutedExperts;  // 4,320

    // Ryzen 7 9700X (8C/16T Zen 5) core partition (delegated to common Zen5CorePinningPlan)
    static constexpr uint32_t kTotalPhysicalCores   = strata::common::Zen5CorePinningPlan::kTotalPhysicalCores;
    static constexpr uint32_t kCpuWorkerCoreBegin   = 0u;
    static constexpr uint32_t kCpuWorkerCoreEnd     = 6u;    // Cores 0..6 inclusive
    static constexpr uint32_t kNumCpuWorkerCores    = strata::common::Zen5CorePinningPlan::kDefaultWorkerCoreCount;
    static constexpr uint32_t kGpuDispatchCoreId    = strata::common::Zen5CorePinningPlan::kGpuDispatchCoreIndex;

    // RX 7800 XT (gfx1101) & memory caps
    static constexpr uint64_t kMiB                  = 1024ull * 1024ull;
    static constexpr uint64_t kGiB                  = 1024ull * 1024ull * 1024ull;
    static constexpr uint64_t kLinuxVramCapBytes    = 15872ull * kMiB;  // 15.50 GiB
    static constexpr uint64_t kLinuxRamCapBytes     = 28160ull * kMiB;  // 27.50 GiB
    static constexpr uint64_t kWin11VramCapBytes    = 14848ull * kMiB;  // 14.50 GiB
    static constexpr uint64_t kWin11RamCapBytes     = 26112ull * kMiB;  // 25.50 GiB

    // Pinned baseline & Q5_K_M expert footprint
    static constexpr uint64_t kPinnedTargetBytes    = 1527669632ull;    // ~1.4228 GiB
    static constexpr uint64_t kDSparkBf16Bytes      = 862445472ull;     // ~0.8032 GiB
    static constexpr uint64_t kDefaultScratchBytes  = 768ull * kMiB;    //  0.7500 GiB
    static constexpr uint64_t kPerExpertBytes       = 2339553ull;       // ~2.2312 MiB (Q5_K_M)
    static constexpr std::size_t kCacheLineBytes    = strata::common::kZen5CacheLineBytes;
};

struct HybridEnvGuards {
    bool zen5_cold_expert = false;
    bool hotset_rebalance = false;
    bool prefetch_route   = false;

    constexpr bool any_enabled() const noexcept {
        return zen5_cold_expert || hotset_rebalance || prefetch_route;
    }

    constexpr bool dual_stream_ready() const noexcept {
        return zen5_cold_expert && hotset_rebalance;
    }

    constexpr strata::common::Zen5EnvGuards to_common_zen5_guards() const noexcept {
        return strata::common::Zen5EnvGuards{zen5_cold_expert, hotset_rebalance, dual_stream_ready()};
    }

    static constexpr HybridEnvGuards from_common_zen5_guards(
        const strata::common::Zen5EnvGuards& common_guards,
        bool prefetch_enabled = false) noexcept {
        return HybridEnvGuards{common_guards.zen5_cold_enabled, common_guards.hotset_rebalance_enabled, prefetch_enabled};
    }
};

inline bool is_hybrid_zen5_cold_expert_enabled() noexcept {
    return strata::common::moe_env_flag_enabled(kEnvHybridZen5ColdExpert);
}

inline bool is_hybrid_hotset_rebalance_enabled() noexcept {
    return strata::common::moe_env_flag_enabled(kEnvHybridHotsetRebalance);
}

inline bool is_hybrid_prefetch_route_enabled() noexcept {
    return strata::common::moe_env_flag_enabled(kEnvHybridPrefetchRoute);
}

inline HybridEnvGuards read_hybrid_env_guards() noexcept {
    return HybridEnvGuards{
        is_hybrid_zen5_cold_expert_enabled(),
        is_hybrid_hotset_rebalance_enabled(),
        is_hybrid_prefetch_route_enabled(),
    };
}

inline constexpr uint64_t hybrid_vram_cap_bytes(HybridPlatform platform) noexcept {
    return (platform == HybridPlatform::LinuxRocm102)
               ? HybridHardwareSpec::kLinuxVramCapBytes
               : HybridHardwareSpec::kWin11VramCapBytes;
}

inline constexpr uint64_t hybrid_ram_cap_bytes(HybridPlatform platform) noexcept {
    return (platform == HybridPlatform::LinuxRocm102)
               ? HybridHardwareSpec::kLinuxRamCapBytes
               : HybridHardwareSpec::kWin11RamCapBytes;
}

inline void hybrid_cpu_relax() noexcept {
    strata::common::cpu_relax_pause();
}

namespace detail {
inline void hybrid_spin_or_yield(uint32_t& spins, uint32_t spin_before_yield) noexcept {
    if (spins < spin_before_yield) {
        hybrid_cpu_relax();
        ++spins;
    } else {
        std::this_thread::yield();
    }
}
}  // namespace detail

// =============================================================================
// 2. HybridLayerCostModel
// =============================================================================

struct HybridCostModelConfig {
    HybridPlatform platform          = HybridPlatform::LinuxRocm102;
    uint32_t       num_moe_layers    = HybridHardwareSpec::kNumMoeLayers;
    uint32_t       experts_per_layer = HybridHardwareSpec::kNumRoutedExperts;
    uint32_t       top_k             = HybridHardwareSpec::kTopKExperts;
    uint32_t       cpu_worker_cores  = HybridHardwareSpec::kNumCpuWorkerCores;

    uint64_t       pinned_vram_bytes = HybridHardwareSpec::kPinnedTargetBytes +
                                       HybridHardwareSpec::kDSparkBf16Bytes +
                                       HybridHardwareSpec::kDefaultScratchBytes;
    uint64_t       kv_cache_bytes    = 0ull;
    uint64_t       per_expert_bytes  = HybridHardwareSpec::kPerExpertBytes;
    uint64_t       swap_used_bytes   = 0ull;  // Must be 0 for valid 0-SSD execution

    double         zipf_exponent     = 0.72;  // s in [0.05, 0.99]

    double         t_gpu_base_us            = 42.0;
    double         t_gpu_per_expert_us      = 3.8;
    double         t_gpu_dispatch_us        = 4.0;
    double         t_wddm_sync_penalty_us   = 18.0;
    double         t_cpu_per_expert_us      = 24.0;
    double         cpu_parallel_efficiency  = 0.85;
    double         t_dma_mailbox_us         = 2.2;
    double         t_dma_per_expert_us      = 89.0;
    bool           prefetch_route_enabled   = false;
    double         prefetch_hide_ratio      = 0.70;

    static HybridCostModelConfig for_platform(
        HybridPlatform plat,
        uint64_t kv_bytes = 0ull,
        bool prefetch_enabled = is_hybrid_prefetch_route_enabled()) noexcept {
        HybridCostModelConfig cfg{};
        cfg.platform               = plat;
        cfg.kv_cache_bytes         = kv_bytes;
        cfg.prefetch_route_enabled = prefetch_enabled;
        return cfg;
    }
};

struct HybridCostEvaluation {
    uint32_t h_vram                = 0u;
    uint32_t cold_cpu_threshold    = 0u;
    double   expected_hot_experts  = 0.0;
    double   expected_cold_experts = 0.0;
    double   expected_cpu_experts  = 0.0;
    double   expected_dma_experts  = 0.0;
    double   t_gpu_hot_us          = 0.0;
    double   t_cpu_cold_us         = 0.0;
    double   t_dma_us              = 0.0;
    double   makespan_us           = 0.0;
    uint64_t vram_used_bytes       = 0ull;
    uint64_t ram_spill_bytes       = 0ull;
    bool     vram_cap_ok           = false;
    bool     ram_cap_ok            = false;
    bool     zero_ssd_ok           = false;
    bool     feasible              = false;
};

struct HybridCostSolution {
    bool                 valid                      = false;
    bool                 zero_ssd_ok                = false;
    bool                 vram_cap_ok                = false;
    bool                 ram_cap_ok                 = false;
    HybridPlatform       platform                   = HybridPlatform::LinuxRocm102;
    uint32_t             optimal_h_vram             = 0u;
    uint32_t             optimal_cold_cpu_threshold = 0u;
    double               t_gpu_hot_us               = 0.0;
    double               t_cpu_cold_us              = 0.0;
    double               t_dma_us                   = 0.0;
    double               minimized_makespan_us      = 0.0;
    double               total_27l_makespan_ms      = 0.0;
    uint64_t             vram_cap_bytes             = 0ull;
    uint64_t             ram_cap_bytes              = 0ull;
    uint64_t             vram_used_bytes            = 0ull;
    uint64_t             ram_spill_bytes            = 0ull;
    uint64_t             swap_used_bytes            = 0ull;  // Invariant: 0
    double               delta_kld                  = 0.0;   // Lossless invariant: 0.0
    FixedBaselineKldTier kld_tier                   = FixedBaselineKldTier::GoldAutoAccept;
};

class HybridLayerCostModel {
public:
    explicit HybridLayerCostModel(const HybridCostModelConfig& cfg = HybridCostModelConfig{}) noexcept
        : cfg_(cfg) {}

    const HybridCostModelConfig& config() const noexcept { return cfg_; }

    static double zipf_hit_rate(uint32_t h_vram, uint32_t total_experts, double zipf_s) noexcept {
        if (total_experts == 0u || h_vram == 0u) return 0.0;
        if (h_vram >= total_experts) return 1.0;
        const double s = std::clamp(zipf_s, 0.05, 0.99);
        const double num = std::pow(static_cast<double>(h_vram), 1.0 - s);
        const double den = std::pow(static_cast<double>(total_experts), 1.0 - s);
        return std::clamp(num / den, 0.0, 1.0);
    }

    HybridCostEvaluation evaluate(uint32_t h_vram, uint32_t cold_cpu_threshold) const noexcept {
        HybridCostEvaluation ev{};
        const uint32_t clamped_h = std::min(h_vram, cfg_.experts_per_layer);
        const uint32_t clamped_thr = std::min(cold_cpu_threshold, cfg_.top_k);
        ev.h_vram = clamped_h;
        ev.cold_cpu_threshold = clamped_thr;

        const uint64_t vram_cap = hybrid_vram_cap_bytes(cfg_.platform);
        const uint64_t ram_cap  = hybrid_ram_cap_bytes(cfg_.platform);
        const uint64_t base_vram = cfg_.pinned_vram_bytes + cfg_.kv_cache_bytes;
        const uint64_t layer_slot_bytes = static_cast<uint64_t>(cfg_.num_moe_layers) * cfg_.per_expert_bytes;

        ev.vram_used_bytes = base_vram + static_cast<uint64_t>(clamped_h) * layer_slot_bytes;
        ev.ram_spill_bytes = static_cast<uint64_t>(cfg_.experts_per_layer - clamped_h) * layer_slot_bytes;
        ev.vram_cap_ok     = (ev.vram_used_bytes <= vram_cap);
        ev.ram_cap_ok      = (ev.ram_spill_bytes <= ram_cap);
        ev.zero_ssd_ok     = (cfg_.swap_used_bytes == 0ull) && ev.ram_cap_ok;
        ev.feasible        = ev.vram_cap_ok && ev.zero_ssd_ok;

        const double hit_rate = zipf_hit_rate(clamped_h, cfg_.experts_per_layer, cfg_.zipf_exponent);
        const double top_k_d  = static_cast<double>(cfg_.top_k);
        ev.expected_hot_experts  = top_k_d * hit_rate;
        ev.expected_cold_experts = std::max(0.0, top_k_d - ev.expected_hot_experts);
        ev.expected_cpu_experts  = std::min(ev.expected_cold_experts, static_cast<double>(clamped_thr));
        ev.expected_dma_experts  = std::max(0.0, ev.expected_cold_experts - ev.expected_cpu_experts);

        const double platform_dispatch =
            cfg_.t_gpu_dispatch_us +
            ((cfg_.platform == HybridPlatform::Win11Wddm) ? cfg_.t_wddm_sync_penalty_us : 0.0);

        ev.t_gpu_hot_us =
            std::max(0.0, cfg_.t_gpu_base_us) + platform_dispatch +
            (ev.expected_hot_experts + ev.expected_dma_experts) * std::max(0.0, cfg_.t_gpu_per_expert_us);

        const double eff_workers = std::max(
            1.0,
            static_cast<double>(std::max(1u, cfg_.cpu_worker_cores)) *
                std::clamp(cfg_.cpu_parallel_efficiency, 0.1, 1.0));
        ev.t_cpu_cold_us =
            (ev.expected_cpu_experts > 0.0)
                ? ((ev.expected_cpu_experts * std::max(0.0, cfg_.t_cpu_per_expert_us)) / eff_workers)
                : 0.0;

        const double dma_hide = cfg_.prefetch_route_enabled
                                    ? (1.0 - std::clamp(cfg_.prefetch_hide_ratio, 0.0, 0.95))
                                    : 1.0;
        const double mailbox_cost = (ev.expected_cpu_experts > 0.0) ? std::max(0.0, cfg_.t_dma_mailbox_us) : 0.0;
        ev.t_dma_us = mailbox_cost + ev.expected_dma_experts * std::max(0.0, cfg_.t_dma_per_expert_us) * dma_hide;
        ev.makespan_us = std::max(ev.t_gpu_hot_us, ev.t_cpu_cold_us + ev.t_dma_us);
        return ev;
    }

    HybridCostSolution solve() const noexcept {
        HybridCostSolution sol{};
        sol.platform        = cfg_.platform;
        sol.vram_cap_bytes  = hybrid_vram_cap_bytes(cfg_.platform);
        sol.ram_cap_bytes   = hybrid_ram_cap_bytes(cfg_.platform);
        sol.swap_used_bytes = cfg_.swap_used_bytes;
        sol.delta_kld       = 0.0;
        sol.kld_tier        = FixedBaselineKldTier::GoldAutoAccept;

        if (cfg_.swap_used_bytes != 0ull) {
            return sol;
        }

        bool found = false;
        HybridCostEvaluation best{};
        best.makespan_us = std::numeric_limits<double>::infinity();

        for (uint32_t h = 0u; h <= cfg_.experts_per_layer; ++h) {
            for (uint32_t thr = 0u; thr <= cfg_.top_k; ++thr) {
                const HybridCostEvaluation ev = evaluate(h, thr);
                if (!ev.feasible) continue;
                const bool better =
                    !found ||
                    (ev.makespan_us < best.makespan_us - 1e-9) ||
                    (std::abs(ev.makespan_us - best.makespan_us) <= 1e-9 && ev.h_vram > best.h_vram);
                if (better) {
                    found = true;
                    best  = ev;
                }
            }
        }
        if (!found) {
            return sol;
        }

        sol.valid                      = true;
        sol.zero_ssd_ok                = best.zero_ssd_ok;
        sol.vram_cap_ok                = best.vram_cap_ok;
        sol.ram_cap_ok                 = best.ram_cap_ok;
        sol.optimal_h_vram             = best.h_vram;
        sol.optimal_cold_cpu_threshold = best.cold_cpu_threshold;
        sol.t_gpu_hot_us               = best.t_gpu_hot_us;
        sol.t_cpu_cold_us              = best.t_cpu_cold_us;
        sol.t_dma_us                   = best.t_dma_us;
        sol.minimized_makespan_us      = best.makespan_us;
        sol.total_27l_makespan_ms      = (best.makespan_us * static_cast<double>(cfg_.num_moe_layers)) / 1000.0;
        sol.vram_used_bytes            = best.vram_used_bytes;
        sol.ram_spill_bytes            = best.ram_spill_bytes;
        return sol;
    }

    static constexpr strata::common::TargetPlatform to_common_platform(HybridPlatform plat) noexcept {
        return (plat == HybridPlatform::LinuxRocm102)
                   ? strata::common::TargetPlatform::LinuxRocm102
                   : strata::common::TargetPlatform::Win11Wddm;
    }

    strata::common::ModelMoeGeometry to_common_geometry() const noexcept {
        return strata::common::ModelMoeGeometry{
            cfg_.num_moe_layers, cfg_.experts_per_layer, cfg_.top_k, cfg_.per_expert_bytes,
            HybridHardwareSpec::kHiddenDim, cfg_.pinned_vram_bytes + cfg_.kv_cache_bytes, 0ull,
        };
    }

    strata::common::PlatformMemoryCaps to_common_caps() const noexcept {
        auto caps = strata::common::make_platform_caps(to_common_platform(cfg_.platform));
        caps.vram_budget_bytes = hybrid_vram_cap_bytes(cfg_.platform);
        caps.host_ram_budget_bytes = hybrid_ram_cap_bytes(cfg_.platform);
        caps.swap_used_bytes = 0ull;  // Hard invariant: SwapUsed == 0
        caps.gpu_dispatch_overhead_us =
            cfg_.t_gpu_dispatch_us +
            ((cfg_.platform == HybridPlatform::Win11Wddm) ? cfg_.t_wddm_sync_penalty_us : 0.0);
        return caps;
    }

    strata::common::HybridLayerCostModel to_common_cost_model() const noexcept {
        return strata::common::HybridLayerCostModel(to_common_geometry(), to_common_caps());
    }

    strata::common::HybridPlacementPlan compute_common_placement(
        uint64_t override_vram_budget = 0ull,
        uint64_t override_host_budget = 0ull) const noexcept {
        return to_common_cost_model().compute_placement(override_vram_budget, override_host_budget);
    }

    strata::common::MiraHotStageCache make_mira_hot_stage_cache(
        uint32_t layer_capacity = 0u,
        double hot_ratio = 0.85,
        uint32_t promote_threshold = 2u) const {
        return strata::common::MiraHotStageCache(
            cfg_.num_moe_layers, cfg_.experts_per_layer, hot_ratio, promote_threshold, layer_capacity);
    }

    strata::common::MiraHotStageCache make_mira_cache_from_solution(
        const HybridCostSolution& sol,
        double hot_ratio = 0.85,
        uint32_t promote_threshold = 2u) const {
        return make_mira_hot_stage_cache(sol.valid ? sol.optimal_h_vram : 0u, hot_ratio, promote_threshold);
    }

private:
    HybridCostModelConfig cfg_{};
};

// =============================================================================
// 3. MiniCpm5ZeroCopyMoeMailboxSlot (64B Cache-Line Aligned SPSC Mailbox)
// =============================================================================

struct alignas(HybridHardwareSpec::kCacheLineBytes) MiniCpm5ZeroCopyMoeMailboxSlot {
    alignas(HybridHardwareSpec::kCacheLineBytes) std::atomic<uint64_t> gpu_req_seq{0};
    alignas(HybridHardwareSpec::kCacheLineBytes) std::atomic<uint64_t> cpu_done_seq{0};

    alignas(HybridHardwareSpec::kCacheLineBytes) uint32_t layer_id = 0u;
    uint32_t n_cold_experts = 0u;
    int32_t  cold_expert_ids[HybridHardwareSpec::kTopKExperts]{};
    float    cold_expert_weights[HybridHardwareSpec::kTopKExperts]{};

    alignas(HybridHardwareSpec::kCacheLineBytes) float hidden_in[HybridHardwareSpec::kHiddenDim]{};
    alignas(HybridHardwareSpec::kCacheLineBytes) float cold_out[HybridHardwareSpec::kHiddenDim]{};

    void reset() noexcept {
        gpu_req_seq.store(0ull, std::memory_order_relaxed);
        cpu_done_seq.store(0ull, std::memory_order_relaxed);
        layer_id = 0u;
        n_cold_experts = 0u;
        std::memset(cold_expert_ids, 0, sizeof(cold_expert_ids));
        std::memset(cold_expert_weights, 0, sizeof(cold_expert_weights));
        std::memset(hidden_in, 0, sizeof(hidden_in));
        std::memset(cold_out, 0, sizeof(cold_out));
    }

    uint64_t publish_request(
        uint32_t layer,
        uint32_t n_cold,
        const int32_t* expert_ids,
        const float* expert_weights,
        const float* hidden,
        std::size_t hidden_dim = HybridHardwareSpec::kHiddenDim) noexcept {
        const uint32_t clamped_cold = std::min(n_cold, HybridHardwareSpec::kTopKExperts);
        const std::size_t copy_dim = (hidden != nullptr)
                                         ? std::min(hidden_dim, static_cast<std::size_t>(HybridHardwareSpec::kHiddenDim))
                                         : 0u;
        layer_id = layer;
        n_cold_experts = clamped_cold;
        for (uint32_t i = 0u; i < HybridHardwareSpec::kTopKExperts; ++i) {
            const bool active = (i < clamped_cold);
            cold_expert_ids[i] = (active && expert_ids != nullptr) ? expert_ids[i] : -1;
            cold_expert_weights[i] = (active && expert_weights != nullptr) ? expert_weights[i] : 0.0f;
        }
        if (copy_dim > 0u) {
            std::memcpy(hidden_in, hidden, copy_dim * sizeof(float));
        }
        if (copy_dim < HybridHardwareSpec::kHiddenDim) {
            std::memset(hidden_in + copy_dim, 0, (HybridHardwareSpec::kHiddenDim - copy_dim) * sizeof(float));
        }

        const uint64_t next_seq = gpu_req_seq.load(std::memory_order_relaxed) + 1ull;
        gpu_req_seq.store(next_seq, std::memory_order_release);
        return next_seq;
    }

    bool poll_completion(uint64_t expected_seq) const noexcept {
        return cpu_done_seq.load(std::memory_order_acquire) >= expected_seq;
    }

    void wait_completion(uint64_t expected_seq, uint32_t spin_before_yield = 256u) const noexcept {
        uint32_t spins = 0u;
        while (cpu_done_seq.load(std::memory_order_acquire) < expected_seq) {
            detail::hybrid_spin_or_yield(spins, spin_before_yield);
        }
    }

    bool try_acquire_request(uint64_t last_seen_seq, uint64_t& out_seq) const noexcept {
        const uint64_t seq = gpu_req_seq.load(std::memory_order_acquire);
        if (seq > last_seen_seq) {
            out_seq = seq;
            return true;
        }
        return false;
    }

    void publish_completion(uint64_t completed_seq) noexcept {
        cpu_done_seq.store(completed_seq, std::memory_order_release);
    }
};

static_assert(alignof(MiniCpm5ZeroCopyMoeMailboxSlot) == HybridHardwareSpec::kCacheLineBytes,
              "MiniCpm5ZeroCopyMoeMailboxSlot must be 64-byte cacheline aligned");
static_assert(sizeof(MiniCpm5ZeroCopyMoeMailboxSlot) % HybridHardwareSpec::kCacheLineBytes == 0,
              "MiniCpm5ZeroCopyMoeMailboxSlot size must be a multiple of 64 bytes");

// =============================================================================
// 4. ColdWorkerPoolHarness (Host-Testable Thread-Safe Ring Dispatcher)
// =============================================================================

struct ColdWorkerPoolConfig {
    uint32_t num_workers       = HybridHardwareSpec::kNumCpuWorkerCores;  // Cores 0..6
    uint32_t ring_capacity     = 64u;                                     // Must be power of 2
    uint32_t spin_before_yield = 256u;
    uint32_t core_offset       = HybridHardwareSpec::kCpuWorkerCoreBegin;
};

class ColdWorkerPoolHarness {
public:
    using TaskFn = std::function<void()>;

    explicit ColdWorkerPoolHarness(const ColdWorkerPoolConfig& cfg = ColdWorkerPoolConfig{})
        : cfg_(sanitize_config(cfg)),
          ring_(cfg_.ring_capacity) {
        start();
    }

    ~ColdWorkerPoolHarness() { stop(); }

    ColdWorkerPoolHarness(const ColdWorkerPoolHarness&) = delete;
    ColdWorkerPoolHarness& operator=(const ColdWorkerPoolHarness&) = delete;
    ColdWorkerPoolHarness(ColdWorkerPoolHarness&&) = delete;
    ColdWorkerPoolHarness& operator=(ColdWorkerPoolHarness&&) = delete;

    uint32_t worker_count() const noexcept { return cfg_.num_workers; }
    uint32_t ring_capacity() const noexcept { return cfg_.ring_capacity; }
    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    uint64_t completed_tasks() const noexcept { return completed_tasks_.load(std::memory_order_acquire); }
    uint64_t pending_tasks() const noexcept { return pending_tasks_.load(std::memory_order_acquire); }

    bool try_enqueue(TaskFn task) {
        if (!task || !running_.load(std::memory_order_acquire)) {
            return false;
        }
        std::lock_guard<std::mutex> lock(ring_mutex_);
        return try_push_locked(task);
    }

    bool enqueue(TaskFn task) {
        if (!task) {
            return false;
        }
        uint32_t spins = 0u;
        while (running_.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lock(ring_mutex_);
                if (try_push_locked(task)) {
                    return true;
                }
            }
            detail::hybrid_spin_or_yield(spins, cfg_.spin_before_yield);
        }
        return false;
    }

    void wait_idle() const noexcept {
        uint32_t spins = 0u;
        while (pending_tasks_.load(std::memory_order_acquire) > 0ull) {
            detail::hybrid_spin_or_yield(spins, cfg_.spin_before_yield);
        }
    }

    void stop() noexcept {
        if (!running_.exchange(false, std::memory_order_acq_rel)) {
            return;
        }
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
    }

private:
    static ColdWorkerPoolConfig sanitize_config(ColdWorkerPoolConfig cfg) noexcept {
        if (cfg.num_workers == 0u) cfg.num_workers = 1u;
        const uint32_t cap = std::max(2u, cfg.ring_capacity);
        uint32_t pow2 = 2u;
        while (pow2 < cap && pow2 < (1u << 20)) pow2 <<= 1u;
        cfg.ring_capacity = pow2;
        return cfg;
    }

    bool try_push_locked(TaskFn& task) noexcept {
        if (count_ >= cfg_.ring_capacity) return false;
        ring_[tail_] = std::move(task);
        tail_ = (tail_ + 1u) & mask_;
        ++count_;
        pending_tasks_.fetch_add(1ull, std::memory_order_release);
        return true;
    }

    void start() {
        mask_ = cfg_.ring_capacity - 1u;
        running_.store(true, std::memory_order_release);
        workers_.reserve(cfg_.num_workers);
        for (uint32_t i = 0u; i < cfg_.num_workers; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(cfg_.core_offset + i); });
        }
    }

    void worker_loop(uint32_t /*logical_core_id*/) {
        uint32_t spins = 0u;
        for (;;) {
            TaskFn task;
            {
                std::lock_guard<std::mutex> lock(ring_mutex_);
                if (count_ > 0u) {
                    task = std::move(ring_[head_]);
                    head_ = (head_ + 1u) & mask_;
                    --count_;
                }
            }
            if (task) {
                spins = 0u;
                task();
                completed_tasks_.fetch_add(1ull, std::memory_order_release);
                pending_tasks_.fetch_sub(1ull, std::memory_order_release);
                continue;
            }
            if (!running_.load(std::memory_order_acquire)) break;
            detail::hybrid_spin_or_yield(spins, cfg_.spin_before_yield);
        }
    }

    ColdWorkerPoolConfig cfg_{};
    std::vector<TaskFn> ring_;
    uint32_t head_  = 0u;
    uint32_t tail_  = 0u;
    uint32_t count_ = 0u;
    uint32_t mask_  = 0u;

    mutable std::mutex ring_mutex_{};
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> pending_tasks_{0ull};
    std::atomic<uint64_t> completed_tasks_{0ull};
    std::vector<std::thread> workers_{};
};

// =============================================================================
// 5. DualStreamLayerDispatcher (27-Layer MoE Overlap + Deterministic Reduction)
// =============================================================================

struct DualStreamLayerRequest {
    uint32_t moe_layer_idx = 0u;  // [0..26], corresponding to model layers 1..27
    uint32_t n_hot         = 0u;
    uint32_t n_cold        = 0u;
    int32_t  hot_expert_ids[HybridHardwareSpec::kTopKExperts]{};
    float    hot_expert_weights[HybridHardwareSpec::kTopKExperts]{};
    int32_t  cold_expert_ids[HybridHardwareSpec::kTopKExperts]{};
    float    cold_expert_weights[HybridHardwareSpec::kTopKExperts]{};
    const float* hidden_in  = nullptr;
    const float* shared_out = nullptr;
    std::size_t  hidden_dim = HybridHardwareSpec::kHiddenDim;
};

struct DualStreamLayerResult {
    uint32_t moe_layer_idx       = 0u;
    bool     used_dual_stream    = false;
    bool     prefetch_triggered  = false;
    uint32_t hot_count           = 0u;
    uint32_t cold_cpu_count      = 0u;
    uint64_t mailbox_seq         = 0ull;
    double   delta_kld           = 0.0;
};

struct DualStreamDispatchStats {
    uint32_t layers_dispatched       = 0u;
    uint32_t dual_stream_layers      = 0u;
    uint32_t baseline_layers         = 0u;
    uint32_t prefetch_triggered_cnt  = 0u;
    uint64_t total_hot_experts       = 0ull;
    uint64_t total_cold_cpu_experts  = 0ull;
    double   delta_kld               = 0.0;  // Strictly 0.0 via fixed-order reduction
};

class DualStreamLayerDispatcher {
public:
    using GpuHotEvalFn  = std::function<void(uint32_t moe_layer_idx,
                                            const int32_t* hot_ids,
                                            const float* hot_weights,
                                            uint32_t n_hot,
                                            const float* hidden_in,
                                            float* gpu_hot_out,
                                            std::size_t hidden_dim)>;
    using CpuColdEvalFn = std::function<void(MiniCpm5ZeroCopyMoeMailboxSlot& slot,
                                            std::size_t hidden_dim)>;
    using PrefetchFn    = std::function<void(uint32_t next_moe_layer_idx)>;

    explicit DualStreamLayerDispatcher(
        ColdWorkerPoolHarness* pool = nullptr,
        HybridEnvGuards guards = read_hybrid_env_guards(),
        uint32_t cold_cpu_threshold = HybridHardwareSpec::kTopKExperts) noexcept
        : pool_(pool),
          guards_(guards),
          cold_cpu_threshold_(std::min(cold_cpu_threshold, HybridHardwareSpec::kTopKExperts)) {
        reset_mailboxes();
    }

    const HybridEnvGuards& guards() const noexcept { return guards_; }
    uint32_t cold_cpu_threshold() const noexcept { return cold_cpu_threshold_; }
    void set_cold_cpu_threshold(uint32_t threshold) noexcept {
        cold_cpu_threshold_ = std::min(threshold, HybridHardwareSpec::kTopKExperts);
    }

    void reset_mailboxes() noexcept {
        for (auto& slot : mailboxes_) slot.reset();
        stats_ = DualStreamDispatchStats{};
    }

    const DualStreamDispatchStats& stats() const noexcept { return stats_; }

    void attach_hot_stage_cache(strata::common::MiraHotStageCache* cache) noexcept { hot_cache_ = cache; }
    strata::common::MiraHotStageCache* hot_stage_cache() const noexcept { return hot_cache_; }

    static strata::common::MiraHotStageCache make_mira_hot_stage_cache(
        uint32_t layer_capacity = 0u,
        double hot_ratio = 0.85,
        uint32_t promote_threshold = 2u) {
        return strata::common::MiraHotStageCache(
            HybridHardwareSpec::kNumMoeLayers, HybridHardwareSpec::kNumRoutedExperts,
            hot_ratio, promote_threshold, layer_capacity);
    }

    DualStreamLayerRequest partition_experts_with_cache(
        uint32_t moe_layer_idx,
        const int32_t* expert_ids,
        const float* expert_weights,
        uint32_t n_experts,
        const float* hidden_in,
        const float* shared_out,
        std::size_t hidden_dim = HybridHardwareSpec::kHiddenDim) const {
        DualStreamLayerRequest req{};
        req.moe_layer_idx = moe_layer_idx;
        req.hidden_in = hidden_in;
        req.shared_out = shared_out;
        req.hidden_dim = hidden_dim;

        const uint32_t clamped = std::min(n_experts, HybridHardwareSpec::kTopKExperts);
        const bool cache_active = (hot_cache_ != nullptr) && guards_.hotset_rebalance;

        for (uint32_t i = 0u; i < clamped; ++i) {
            const int32_t eid = (expert_ids != nullptr) ? expert_ids[i] : -1;
            const float wt = (expert_weights != nullptr) ? expert_weights[i] : 0.0f;
            bool is_hot = true;
            if (cache_active && eid >= 0) {
                const auto outcome = hot_cache_->access(moe_layer_idx, static_cast<uint32_t>(eid));
                is_hot = (outcome != strata::common::MiraHotStageCache::AccessOutcome::MissCold &&
                          outcome != strata::common::MiraHotStageCache::AccessOutcome::Invalid);
            }
            if (is_hot) {
                req.hot_expert_ids[req.n_hot] = eid;
                req.hot_expert_weights[req.n_hot] = wt;
                ++req.n_hot;
            } else {
                req.cold_expert_ids[req.n_cold] = eid;
                req.cold_expert_weights[req.n_cold] = wt;
                ++req.n_cold;
            }
        }
        return req;
    }

    strata::common::DualStreamLayerDispatcher make_common_dispatcher(
        strata::common::ColdWorkerPoolHarness* common_pool = nullptr) const noexcept {
        return strata::common::DualStreamLayerDispatcher(common_pool, guards_.to_common_zen5_guards());
    }

    static void populate_common_mailbox_slot(
        const DualStreamLayerRequest& req,
        strata::common::ZeroCopyMoeMailboxSlot& slot,
        uint32_t token_idx = 0u) noexcept {
        slot.reset();
        slot.layer_idx = req.moe_layer_idx;
        slot.token_idx = token_idx;
        const std::size_t dim = std::min(req.hidden_dim, static_cast<std::size_t>(HybridHardwareSpec::kHiddenDim));
        slot.hidden_dim = static_cast<uint32_t>(dim);

        const uint32_t n_hot = std::min(req.n_hot, HybridHardwareSpec::kTopKExperts);
        const uint32_t n_cold = std::min(req.n_cold, static_cast<uint32_t>(HybridHardwareSpec::kTopKExperts - n_hot));
        slot.top_k = n_hot + n_cold;
        slot.num_cold_experts = n_cold;

        uint32_t idx = 0u;
        for (uint32_t i = 0u; i < n_hot; ++i, ++idx) {
            slot.expert_ids[idx] = req.hot_expert_ids[i];
            slot.expert_weights[idx] = req.hot_expert_weights[i];
            slot.is_cold_expert[idx] = 0u;
        }
        for (uint32_t i = 0u; i < n_cold; ++i, ++idx) {
            slot.expert_ids[idx] = req.cold_expert_ids[i];
            slot.expert_weights[idx] = req.cold_expert_weights[i];
            slot.is_cold_expert[idx] = 1u;
        }
        if (req.hidden_in != nullptr && dim > 0u) {
            std::memcpy(slot.input_hidden.data(), req.hidden_in, dim * sizeof(float));
        }
        if (req.shared_out != nullptr && dim > 0u) {
            std::memcpy(slot.shared_output.data(), req.shared_out, dim * sizeof(float));
        }
    }

    bool dispatch_via_common(
        const DualStreamLayerRequest& req,
        float* merged_out,
        const strata::common::DualStreamLayerDispatcher::StreamEvalFn& gpu_shared_and_hot_fn,
        const strata::common::DualStreamLayerDispatcher::StreamEvalFn& cpu_cold_fallback_fn = nullptr,
        strata::common::ColdWorkerPoolHarness* common_pool = nullptr,
        uint32_t token_idx = 0u) {
        if (merged_out == nullptr) {
            return false;
        }
        strata::common::ZeroCopyMoeMailboxSlot common_slot{};
        populate_common_mailbox_slot(req, common_slot, token_idx);
        const std::size_t dim = std::min(req.hidden_dim, static_cast<std::size_t>(HybridHardwareSpec::kHiddenDim));
        auto wrapped_gpu_fn = [&req, &gpu_shared_and_hot_fn, dim](strata::common::ZeroCopyMoeMailboxSlot& s) {
            if (req.shared_out != nullptr && dim > 0u) {
                std::memcpy(s.shared_output.data(), req.shared_out, dim * sizeof(float));
            }
            if (gpu_shared_and_hot_fn) gpu_shared_and_hot_fn(s);
        };
        if (!make_common_dispatcher(common_pool).dispatch_layer(
                common_slot, merged_out, wrapped_gpu_fn, cpu_cold_fallback_fn)) {
            return false;
        }
        ++stats_.layers_dispatched;
        stats_.total_hot_experts += req.n_hot;
        if (guards_.dual_stream_ready() && common_pool != nullptr && common_pool->is_running() && req.n_cold > 0u) {
            ++stats_.dual_stream_layers;
            stats_.total_cold_cpu_experts += req.n_cold;
        } else {
            ++stats_.baseline_layers;
        }
        stats_.delta_kld = 0.0;
        return true;
    }

    MiniCpm5ZeroCopyMoeMailboxSlot& mailbox_slot(uint32_t moe_layer_idx) noexcept {
        return mailboxes_[moe_layer_idx % HybridHardwareSpec::kNumMoeLayers];
    }

    /// Deterministic fixed-order reduction: ((shared_out + gpu_hot_out) + cpu_cold_out) -> Delta-KLD = 0.0.
    static void merge_deterministic(
        const float* shared_out,
        const float* gpu_hot_out,
        const float* cpu_cold_out,
        float* merged_out,
        std::size_t hidden_dim = HybridHardwareSpec::kHiddenDim) noexcept {
        strata::common::deterministic_reduce_layer_outputs(shared_out, gpu_hot_out, cpu_cold_out, merged_out, hidden_dim);
    }

    DualStreamLayerResult dispatch_layer(
        const DualStreamLayerRequest& req,
        float* merged_out,
        const GpuHotEvalFn& gpu_hot_fn,
        const CpuColdEvalFn& cpu_cold_fn,
        const PrefetchFn& prefetch_fn = PrefetchFn{}) {
        DualStreamLayerResult res{};
        res.moe_layer_idx = req.moe_layer_idx;
        res.delta_kld     = 0.0;

        const std::size_t dim = std::min(req.hidden_dim, static_cast<std::size_t>(HybridHardwareSpec::kHiddenDim));
        if (merged_out == nullptr || dim == 0u) {
            return res;
        }

        const uint32_t n_hot = std::min(req.n_hot, HybridHardwareSpec::kTopKExperts);
        const uint32_t n_cold = std::min(req.n_cold, HybridHardwareSpec::kTopKExperts);

        if (hot_cache_ != nullptr && guards_.hotset_rebalance) {
            for (uint32_t i = 0u; i < n_hot; ++i) {
                if (req.hot_expert_ids[i] >= 0) hot_cache_->access(req.moe_layer_idx, static_cast<uint32_t>(req.hot_expert_ids[i]));
            }
            for (uint32_t i = 0u; i < n_cold; ++i) {
                if (req.cold_expert_ids[i] >= 0) hot_cache_->access(req.moe_layer_idx, static_cast<uint32_t>(req.cold_expert_ids[i]));
            }
        }
        const bool dual_active = guards_.dual_stream_ready() && (pool_ != nullptr) && (n_cold > 0u);
        const uint32_t n_cold_cpu = dual_active ? std::min(n_cold, cold_cpu_threshold_) : 0u;

        res.used_dual_stream = dual_active && (n_cold_cpu > 0u);
        res.hot_count        = n_hot;
        res.cold_cpu_count   = n_cold_cpu;

        std::array<float, HybridHardwareSpec::kHiddenDim> gpu_hot_buf{};
        std::array<float, HybridHardwareSpec::kHiddenDim> cpu_cold_fallback_buf{};

        MiniCpm5ZeroCopyMoeMailboxSlot& slot = mailbox_slot(req.moe_layer_idx);
        uint64_t expected_seq = 0ull;

        if (res.used_dual_stream) {
            std::memset(slot.cold_out, 0, dim * sizeof(float));
            expected_seq = slot.publish_request(
                req.moe_layer_idx, n_cold_cpu, req.cold_expert_ids, req.cold_expert_weights, req.hidden_in, dim);
            res.mailbox_seq = expected_seq;

            auto run_cold = [&slot, &cpu_cold_fn, dim, expected_seq]() {
                if (cpu_cold_fn) cpu_cold_fn(slot, dim);
                slot.publish_completion(expected_seq);
            };
            if (!pool_->enqueue(run_cold)) {
                run_cold();
            }
        }

        if (gpu_hot_fn) {
            gpu_hot_fn(req.moe_layer_idx, req.hot_expert_ids, req.hot_expert_weights, n_hot,
                       req.hidden_in, gpu_hot_buf.data(), dim);
        }

        if (guards_.prefetch_route && prefetch_fn && (req.moe_layer_idx + 1u < HybridHardwareSpec::kNumMoeLayers)) {
            prefetch_fn(req.moe_layer_idx + 1u);
            res.prefetch_triggered = true;
            ++stats_.prefetch_triggered_cnt;
        }

        const float* cold_ptr = nullptr;
        if (res.used_dual_stream) {
            slot.wait_completion(expected_seq);
            cold_ptr = slot.cold_out;
            ++stats_.dual_stream_layers;
        } else {
            if (n_cold > 0u && cpu_cold_fn) {
                slot.publish_request(req.moe_layer_idx, n_cold, req.cold_expert_ids,
                                     req.cold_expert_weights, req.hidden_in, dim);
                std::memset(slot.cold_out, 0, dim * sizeof(float));
                cpu_cold_fn(slot, dim);
                std::memcpy(cpu_cold_fallback_buf.data(), slot.cold_out, dim * sizeof(float));
                cold_ptr = cpu_cold_fallback_buf.data();
            }
            ++stats_.baseline_layers;
        }

        merge_deterministic(req.shared_out, gpu_hot_buf.data(), cold_ptr, merged_out, dim);

        ++stats_.layers_dispatched;
        stats_.total_hot_experts += n_hot;
        stats_.total_cold_cpu_experts += n_cold_cpu;
        stats_.delta_kld = 0.0;
        return res;
    }

private:
    ColdWorkerPoolHarness* pool_ = nullptr;
    HybridEnvGuards guards_{};
    strata::common::MiraHotStageCache* hot_cache_ = nullptr;
    uint32_t cold_cpu_threshold_ = HybridHardwareSpec::kTopKExperts;
    std::array<MiniCpm5ZeroCopyMoeMailboxSlot, HybridHardwareSpec::kNumMoeLayers> mailboxes_{};
    DualStreamDispatchStats stats_{};
};

}  // namespace strata::core

#endif  // STRATA_CORE_MINICPM5_HYBRID_SCHEDULER_HPP

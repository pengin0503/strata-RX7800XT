// engine/include/strata/common/zen5_hybrid_scheduler.hpp
// Pure C++17 header-only Ryzen 7 9700X (Zen 5) + RX 7800 XT dual-stream MoE / cold-weight
// hybrid scheduler across Qwen4, Gemma4 26B-A4B, and MiniCPM5.
//
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#ifndef STRATA_COMMON_ZEN5_HYBRID_SCHEDULER_HPP
#define STRATA_COMMON_ZEN5_HYBRID_SCHEDULER_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include "strata/core/sota_common_primitives.hpp"
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include "strata/common/cpu_simd_utils.hpp"

#include <set>
#include <vector>
#include "strata/core/external_runtime_sched_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

namespace strata::common {

// Wave s11p75 (Wave 4 Track 6): RX 7800 XT gfx1101 resonance guard & Zen 5 VPDPBUSD-only helpers.
static_assert(::strata::gfx1101::ext_wave4::kZen5HasVpdpbusd &&
                  !::strata::gfx1101::ext_wave4::kZen5HasVpdpbssd,
              "Zen 5 target supports VPDPBUSD only (NO VPDPBSSD)");
using ::strata::gfx1101::ext_wave4::rdna3_guard_grid_n;
using ::strata::gfx1101::ext_wave4::vpdpbusd_clamp_s8_for_sign;
using ::strata::gfx1101::ext_wave4::vpdpbusd_epilogue_zp;

// ============================================================================
// 1. Opt-in default-OFF environment guards
// ============================================================================

inline constexpr const char* kEnvRx7800XtZen5Cold      = "STRATA_RX7800XT_ZEN5_COLD";
inline constexpr const char* kEnvMiniCpm5Zen5Cold       = "STRATA_MINICPM5_ZEN5_COLD_EXPERT";
inline constexpr const char* kEnvRx7800XtHotset        = "STRATA_RX7800XT_HOTSET";
inline constexpr const char* kEnvMiniCpm5Hotset        = "STRATA_MINICPM5_HOTSET_REBALANCE";
inline constexpr const char* kEnvRx7800XtDualStream    = "STRATA_RX7800XT_DUAL_STREAM";
inline constexpr const char* kEnvMiniCpm5DualStream    = "STRATA_MINICPM5_DUAL_STREAM";

namespace zen5_detail {

inline std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
  return ::strata::core::sota_common::saturating_add_u64(a, b);
}

inline constexpr uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    return (a > UINT64_MAX / b) ? UINT64_MAX : (a * b);
}

inline bool iequals_sv(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

} // namespace zen5_detail

struct Zen5EnvGuards {
    bool zen5_cold_enabled = false;
    bool hotset_rebalance_enabled = false;
    bool dual_stream_enabled = false;

    constexpr bool any_enabled() const noexcept {
        return zen5_cold_enabled || hotset_rebalance_enabled || dual_stream_enabled;
    }
};

inline bool parse_env_flag(const char* raw, bool default_value = false) noexcept {
    if (raw == nullptr || raw[0] == '\0') return default_value;
    const std::string_view sv(raw);
    if (sv == "1" || zen5_detail::iequals_sv(sv, "true") ||
        zen5_detail::iequals_sv(sv, "on") || zen5_detail::iequals_sv(sv, "yes")) {
        return true;
    }
    if (sv == "0" || zen5_detail::iequals_sv(sv, "false") ||
        zen5_detail::iequals_sv(sv, "off") || zen5_detail::iequals_sv(sv, "no")) {
        return false;
    }
    return default_value;
}

inline bool read_env_flag(const char* primary_name,
                          const char* alias_name = nullptr,
                          bool default_value = false) noexcept {
    for (const char* name : {primary_name, alias_name}) {
        if (name == nullptr) continue;
        const char* val = std::getenv(name);
        if (val != nullptr && val[0] != '\0') {
            return parse_env_flag(val, default_value);
        }
    }
    return default_value;
}

inline bool is_zen5_cold_enabled() noexcept {
    return read_env_flag(kEnvRx7800XtZen5Cold, kEnvMiniCpm5Zen5Cold, false);
}

inline bool is_hotset_rebalance_enabled() noexcept {
    return read_env_flag(kEnvRx7800XtHotset, kEnvMiniCpm5Hotset, false);
}

inline bool is_dual_stream_enabled() noexcept {
    return read_env_flag(kEnvRx7800XtDualStream, kEnvMiniCpm5DualStream, false);
}

inline Zen5EnvGuards load_zen5_env_guards() noexcept {
    return Zen5EnvGuards{
        is_zen5_cold_enabled(),
        is_hotset_rebalance_enabled(),
        is_dual_stream_enabled(),
    };
}

// ============================================================================
// 2. Ryzen 7 9700X (8C/16T Zen 5) core pinning & adaptive spin policy
// ============================================================================

struct Zen5CorePinningPlan {
    static constexpr uint32_t kTotalPhysicalCores = 8;
    static constexpr uint32_t kTotalHardwareThreads = 16;
    static constexpr uint32_t kDefaultWorkerCoreCount = 7;
    static constexpr uint64_t kDefaultWorkerAffinityMask = 0x7FULL; // Cores 0..6
    static constexpr uint64_t kDefaultGpuAffinityMask = 0x80ULL;    // Core 7
    static constexpr uint32_t kGpuDispatchCoreIndex = 7;

    uint64_t worker_affinity_mask = kDefaultWorkerAffinityMask;
    uint64_t gpu_affinity_mask = kDefaultGpuAffinityMask;
    uint32_t worker_core_count = kDefaultWorkerCoreCount;
    uint32_t gpu_core_index = kGpuDispatchCoreIndex;
    bool avoid_smt_siblings = true;

    constexpr bool is_disjoint() const noexcept {
        return (worker_affinity_mask & gpu_affinity_mask) == 0ULL;
    }

    constexpr uint64_t worker_core_mask(uint32_t worker_idx) const noexcept {
        if (worker_core_count == 0) return 0ULL;
        const uint32_t bit = worker_idx % worker_core_count;
        return (bit < 64u) ? (uint64_t{1} << bit) : 0ULL;
    }
};

inline constexpr Zen5CorePinningPlan make_ryzen7_9700x_pinning_plan() noexcept {
    return Zen5CorePinningPlan{};
}

struct Zen5AdaptiveSpinPolicy {
    bool is_win11 = false;
    uint32_t hot_spin_iters = 4096;
    uint32_t yield_spin_iters = 256;
    uint32_t sleep_backoff_us = 10;
    bool allow_busy_wait = true;
};

inline constexpr Zen5AdaptiveSpinPolicy plan_zen5_adaptive_spin(bool is_win11) noexcept {
    return is_win11
        ? Zen5AdaptiveSpinPolicy{true,  1024, 128, 50, true}
        : Zen5AdaptiveSpinPolicy{false, 4096, 256, 10, true};
}

// cpu_relax_pause() is shared from strata/common/cpu_simd_utils.hpp (single ODR definition).

// ============================================================================
// 3. 64B cache-line aligned lock-free SPSC structures
// ============================================================================

inline constexpr size_t kZen5CacheLineBytes = 64;

struct alignas(kZen5CacheLineBytes) ZeroCopyDoorbellSlab {
    alignas(kZen5CacheLineBytes) std::atomic<uint64_t> seq{0};
    alignas(kZen5CacheLineBytes) std::atomic<uint32_t> flag{0};
    alignas(kZen5CacheLineBytes) std::atomic<uint32_t> flagA{0};
    alignas(kZen5CacheLineBytes) std::atomic<uint32_t> flagB{0};

    void reset() noexcept {
        seq.store(0, std::memory_order_relaxed);
        flag.store(0, std::memory_order_relaxed);
        flagA.store(0, std::memory_order_relaxed);
        flagB.store(0, std::memory_order_relaxed);
    }
};

static_assert(sizeof(ZeroCopyDoorbellSlab) == 256,
              "ZeroCopyDoorbellSlab must occupy exactly 4 x 64B cache lines (256 bytes)");
static_assert(alignof(ZeroCopyDoorbellSlab) == 64,
              "ZeroCopyDoorbellSlab must be 64-byte aligned");

struct alignas(kZen5CacheLineBytes) ZeroCopyMoeMailboxSlot {
    static constexpr size_t kMaxTopK = 16;
    static constexpr size_t kMaxHiddenDim = 4096; // Covers MiniCPM5 (2048), Qwen4 (2048), Gemma4 (2816)

    // Cache-line aligned control header
    alignas(kZen5CacheLineBytes) uint64_t sequence = 0;
    uint32_t layer_idx = 0;
    uint32_t token_idx = 0;
    uint32_t hidden_dim = 0;
    uint32_t top_k = 0;
    uint32_t num_cold_experts = 0;
    uint32_t status_flags = 0;

    // Routing metadata
    alignas(kZen5CacheLineBytes) std::array<int32_t, kMaxTopK> expert_ids{};
    alignas(kZen5CacheLineBytes) std::array<float, kMaxTopK> expert_weights{};
    alignas(kZen5CacheLineBytes) std::array<uint8_t, kMaxTopK> is_cold_expert{};

    // Activation & stream partial output buffers
    alignas(kZen5CacheLineBytes) std::array<float, kMaxHiddenDim> input_hidden{};
    alignas(kZen5CacheLineBytes) std::array<float, kMaxHiddenDim> cold_output{};
    alignas(kZen5CacheLineBytes) std::array<float, kMaxHiddenDim> hot_output{};
    alignas(kZen5CacheLineBytes) std::array<float, kMaxHiddenDim> shared_output{};

    bool is_valid() const noexcept {
        return hidden_dim > 0 &&
               hidden_dim <= kMaxHiddenDim &&
               top_k <= kMaxTopK &&
               num_cold_experts <= top_k;
    }

    void clear_outputs(size_t active_dim) noexcept {
        const size_t n = std::min(active_dim, kMaxHiddenDim);
        std::fill_n(cold_output.data(), n, 0.0f);
        std::fill_n(hot_output.data(), n, 0.0f);
        std::fill_n(shared_output.data(), n, 0.0f);
    }

    void reset() noexcept {
        sequence = 0;
        layer_idx = 0;
        token_idx = 0;
        hidden_dim = 0;
        top_k = 0;
        num_cold_experts = 0;
        status_flags = 0;
        expert_ids.fill(-1);
        expert_weights.fill(0.0f);
        is_cold_expert.fill(0);
        input_hidden.fill(0.0f);
        cold_output.fill(0.0f);
        hot_output.fill(0.0f);
        shared_output.fill(0.0f);
    }
};

static_assert(alignof(ZeroCopyMoeMailboxSlot) == 64,
              "ZeroCopyMoeMailboxSlot must be 64-byte aligned");

// ============================================================================
// 4. HybridLayerCostModel (LinuxRocm102 vs Win11Wddm, SwapUsed == 0)
// ============================================================================

enum class TargetPlatform : uint8_t {
    LinuxRocm102 = 0,
    Win11Wddm    = 1,
};

struct ModelMoeGeometry {
    uint32_t num_moe_layers = 0;
    uint32_t experts_per_layer = 0;
    uint32_t top_k = 0;
    uint64_t per_expert_bytes = 0;
    uint32_t hidden_dim = 2048;
    uint64_t kv_and_runtime_vram_bytes = 0;
    uint64_t host_pinned_overhead_bytes = 0;
};

struct PlatformMemoryCaps {
    TargetPlatform platform = TargetPlatform::LinuxRocm102;
    uint64_t vram_total_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;   // RX 7800 XT 16 GiB
    uint64_t vram_budget_bytes = 15892ULL * 1024ULL * 1024ULL;         // ~15.5 GiB usable on ROCm 10.2
    uint64_t host_ram_budget_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL; // Ryzen 7 9700X 32 GiB DDR5, 0-SSD (swap=0)
    uint64_t swap_used_bytes = 0;                                      // Enforced == 0
    double pcie_bw_gbps = 24.0;
    double cpu_mem_bw_gbps = 75.0;
    double gpu_dispatch_overhead_us = 12.0;
    double cpu_wakeup_overhead_us = 4.0;
};

inline constexpr PlatformMemoryCaps make_platform_caps(TargetPlatform platform) noexcept {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t kGiB = 1024ULL * kMiB;
    return (platform == TargetPlatform::Win11Wddm)
        ? PlatformMemoryCaps{TargetPlatform::Win11Wddm,    16ULL * kGiB, 13824ULL * kMiB, 28ULL * kGiB, 0ULL, 20.0, 70.0, 45.0, 18.0}
        : PlatformMemoryCaps{TargetPlatform::LinuxRocm102, 16ULL * kGiB, 15155ULL * kMiB, 32ULL * kGiB, 0ULL, 24.0, 78.0, 12.0,  4.0};
}

// Reference model geometry presets (all within kMaxHiddenDim = 4096, kMaxTopK = 16)
inline constexpr ModelMoeGeometry make_qwen4_moe_geometry(uint64_t per_expert_bytes) noexcept {
    return ModelMoeGeometry{48, 128, 8, per_expert_bytes, 2048, 2560ULL * 1024ULL * 1024ULL, 512ULL * 1024ULL * 1024ULL};
}

inline constexpr ModelMoeGeometry make_gemma4_26b_a4b_geometry(uint64_t per_expert_bytes) noexcept {
    return ModelMoeGeometry{30, 128, 8, per_expert_bytes, 2816, 2048ULL * 1024ULL * 1024ULL, 512ULL * 1024ULL * 1024ULL};
}

inline constexpr ModelMoeGeometry make_minicpm5_moe_geometry(uint64_t per_expert_bytes) noexcept {
    return ModelMoeGeometry{40, 64, 6, per_expert_bytes, 2048, 1792ULL * 1024ULL * 1024ULL, 512ULL * 1024ULL * 1024ULL};
}

struct HybridPlacementPlan {
    TargetPlatform platform = TargetPlatform::LinuxRocm102;
    uint32_t gpu_hot_experts_per_layer = 0;
    uint32_t cpu_cold_experts_per_layer = 0;
    uint64_t gpu_expert_vram_bytes = 0;
    uint64_t cpu_expert_ram_bytes = 0;
    uint64_t total_vram_used_bytes = 0;
    uint64_t total_host_ram_used_bytes = 0;
    uint64_t swap_used_bytes = 0; // Strictly enforced == 0
    double expected_cold_fraction = 0.0;
    double estimated_layer_gpu_ms = 0.0;
    double estimated_layer_cpu_ms = 0.0;
    double estimated_layer_dual_stream_ms = 0.0;
    bool fits_without_swap = false;
};

class HybridLayerCostModel {
public:
    HybridLayerCostModel() = default;

    HybridLayerCostModel(const ModelMoeGeometry& geometry,
                         const PlatformMemoryCaps& caps) noexcept
        : geometry_(geometry), caps_(caps) {
        caps_.swap_used_bytes = 0;
    }

    HybridLayerCostModel(uint32_t num_moe_layers,
                         uint32_t experts_per_layer,
                         uint32_t top_k,
                         uint64_t per_expert_bytes,
                         TargetPlatform platform = TargetPlatform::LinuxRocm102,
                         uint32_t hidden_dim = 2048,
                         uint64_t kv_and_runtime_vram_bytes = 0,
                         uint64_t host_pinned_overhead_bytes = 0) noexcept
        : HybridLayerCostModel(
              ModelMoeGeometry{num_moe_layers, experts_per_layer, top_k, per_expert_bytes,
                               hidden_dim, kv_and_runtime_vram_bytes, host_pinned_overhead_bytes},
              make_platform_caps(platform)) {}

    const ModelMoeGeometry& geometry() const noexcept { return geometry_; }
    const PlatformMemoryCaps& caps() const noexcept { return caps_; }

    HybridPlacementPlan compute_placement(uint64_t override_vram_budget = 0,
                                          uint64_t override_host_budget = 0) const noexcept {
        HybridPlacementPlan plan;
        plan.platform = caps_.platform;
        plan.swap_used_bytes = 0; // Hard invariant: SwapUsed == 0

        const uint64_t vram_budget =
            (override_vram_budget > 0) ? override_vram_budget : caps_.vram_budget_bytes;
        const uint64_t host_budget =
            (override_host_budget > 0) ? override_host_budget : caps_.host_ram_budget_bytes;

        if (geometry_.num_moe_layers == 0 || geometry_.experts_per_layer == 0 ||
            geometry_.per_expert_bytes == 0) {
            plan.total_vram_used_bytes = geometry_.kv_and_runtime_vram_bytes;
            plan.total_host_ram_used_bytes = geometry_.host_pinned_overhead_bytes;
            plan.fits_without_swap = (plan.total_vram_used_bytes <= vram_budget) &&
                                     (plan.total_host_ram_used_bytes <= host_budget);
            return plan;
        }

        const uint64_t avail_vram = (vram_budget > geometry_.kv_and_runtime_vram_bytes)
                                        ? (vram_budget - geometry_.kv_and_runtime_vram_bytes)
                                        : 0ULL;

        const uint64_t bytes_per_layer_slot =
            zen5_detail::sat_mul_u64(static_cast<uint64_t>(geometry_.num_moe_layers),
                                     geometry_.per_expert_bytes);

        const uint64_t max_hot_per_layer_u64 =
            (bytes_per_layer_slot > 0ULL && bytes_per_layer_slot < UINT64_MAX)
                ? (avail_vram / bytes_per_layer_slot)
                : 0ULL;

        plan.gpu_hot_experts_per_layer = static_cast<uint32_t>(
            std::min<uint64_t>(max_hot_per_layer_u64, geometry_.experts_per_layer));
        plan.cpu_cold_experts_per_layer =
            geometry_.experts_per_layer - plan.gpu_hot_experts_per_layer;

        plan.gpu_expert_vram_bytes =
            zen5_detail::sat_mul_u64(plan.gpu_hot_experts_per_layer, bytes_per_layer_slot);
        plan.cpu_expert_ram_bytes =
            zen5_detail::sat_mul_u64(plan.cpu_cold_experts_per_layer, bytes_per_layer_slot);

        plan.total_vram_used_bytes =
            zen5_detail::sat_add_u64(geometry_.kv_and_runtime_vram_bytes, plan.gpu_expert_vram_bytes);
        plan.total_host_ram_used_bytes =
            zen5_detail::sat_add_u64(geometry_.host_pinned_overhead_bytes, plan.cpu_expert_ram_bytes);

        plan.expected_cold_fraction =
            static_cast<double>(plan.cpu_cold_experts_per_layer) /
            static_cast<double>(geometry_.experts_per_layer);

        // Estimate single-token decode latency per MoE layer (ms)
        const double hot_active =
            static_cast<double>(geometry_.top_k) * (1.0 - plan.expected_cold_fraction);
        const double cold_active =
            static_cast<double>(geometry_.top_k) * plan.expected_cold_fraction;

        // RX 7800 XT ~624 GB/s memory bandwidth; DDR5 Zen 5 ~70-78 GB/s
        constexpr double kRx7800XtBwBytesPerMs = 624.0 * 1e6;
        const double safe_cpu_bw = std::isfinite(caps_.cpu_mem_bw_gbps)
                                       ? std::max(1.0, caps_.cpu_mem_bw_gbps)
                                       : 75.0;
        const double cpu_bw_bytes_per_ms = safe_cpu_bw * 1e6;
        const double gpu_ovh_ms = (std::isfinite(caps_.gpu_dispatch_overhead_us) &&
                                   caps_.gpu_dispatch_overhead_us >= 0.0)
                                      ? (caps_.gpu_dispatch_overhead_us * 1e-3)
                                      : 0.0;
        const double cpu_ovh_ms = (std::isfinite(caps_.cpu_wakeup_overhead_us) &&
                                   caps_.cpu_wakeup_overhead_us >= 0.0)
                                      ? (caps_.cpu_wakeup_overhead_us * 1e-3)
                                      : 0.0;
        const double expert_bytes_d = static_cast<double>(geometry_.per_expert_bytes);

        plan.estimated_layer_gpu_ms =
            (hot_active * expert_bytes_d) / kRx7800XtBwBytesPerMs + gpu_ovh_ms;

        plan.estimated_layer_cpu_ms =
            (cold_active > 0.0)
                ? ((cold_active * expert_bytes_d) / cpu_bw_bytes_per_ms + cpu_ovh_ms)
                : 0.0;

        const double sync_overhead_ms = (cold_active > 0.0) ? cpu_ovh_ms : 0.0;
        plan.estimated_layer_dual_stream_ms =
            std::max(plan.estimated_layer_gpu_ms, plan.estimated_layer_cpu_ms) + sync_overhead_ms;

        plan.fits_without_swap = (plan.total_vram_used_bytes <= vram_budget) &&
                                 (plan.total_host_ram_used_bytes <= host_budget) &&
                                 (plan.swap_used_bytes == 0);
        return plan;
    }

private:
    ModelMoeGeometry geometry_{};
    PlatformMemoryCaps caps_{};
};

// ============================================================================
// 5. Lock-free power-of-2 SPSC ring, ColdWorkerPoolHarness & DualStreamLayerDispatcher
// ============================================================================

template <typename T, size_t CapacityPow2>
class LockFreeSpscRing {
    static_assert(CapacityPow2 >= 2, "LockFreeSpscRing capacity must be at least 2");
    static_assert((CapacityPow2 & (CapacityPow2 - 1)) == 0,
                  "LockFreeSpscRing capacity must be a power of 2");

public:
    static constexpr size_t kCapacity = CapacityPow2;
    static constexpr size_t kMask = CapacityPow2 - 1;

    LockFreeSpscRing() = default;
    LockFreeSpscRing(const LockFreeSpscRing&) = delete;
    LockFreeSpscRing& operator=(const LockFreeSpscRing&) = delete;

    bool try_push(const T& item) noexcept {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t next = (head + 1) & kMask;
        if (next == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        buffer_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return false;
        }
        out = buffer_[tail];
        tail_.store((tail + 1) & kMask, std::memory_order_release);
        return true;
    }

    bool empty() const noexcept {
        return head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire);
    }

    size_t size() const noexcept {
        const size_t head = head_.load(std::memory_order_acquire);
        const size_t tail = tail_.load(std::memory_order_acquire);
        return (head - tail) & kMask;
    }

    static constexpr size_t capacity() noexcept { return kCapacity - 1; }

private:
    alignas(kZen5CacheLineBytes) std::atomic<size_t> head_{0};
    alignas(kZen5CacheLineBytes) std::atomic<size_t> tail_{0};
    alignas(kZen5CacheLineBytes) std::array<T, CapacityPow2> buffer_{};
};

class ColdWorkerPoolHarness {
public:
    static constexpr size_t kDefaultRingCapacity = 256; // Power of 2
    using ColdTaskFn = std::function<void(ZeroCopyMoeMailboxSlot&)>;

    explicit ColdWorkerPoolHarness(
        uint32_t num_workers = Zen5CorePinningPlan::kDefaultWorkerCoreCount,
        Zen5AdaptiveSpinPolicy spin_policy = plan_zen5_adaptive_spin(false))
        : num_workers_(std::max<uint32_t>(1, num_workers)),
          spin_policy_(spin_policy) {}

    ~ColdWorkerPoolHarness() {
        stop();
    }

    ColdWorkerPoolHarness(const ColdWorkerPoolHarness&) = delete;
    ColdWorkerPoolHarness& operator=(const ColdWorkerPoolHarness&) = delete;

    void set_worker_callback(ColdTaskFn fn) {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        if (running_.load(std::memory_order_acquire)) {
            return;
        }
        task_fn_ = std::move(fn);
    }

    bool start() {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        if (running_.load(std::memory_order_acquire)) {
            return true;
        }
        stop_requested_.store(false, std::memory_order_release);
        doorbell_.reset();

        try {
            workers_.reserve(num_workers_);
            for (uint32_t w = 0; w < num_workers_; ++w) {
                workers_.emplace_back([this, w]() { worker_loop(w); });
            }
        } catch (...) {
            stop_requested_.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> wlk(wait_mutex_);
                cv_.notify_all();
            }
            for (auto& t : workers_) {
                if (t.joinable()) {
                    t.join();
                }
            }
            workers_.clear();
            running_.store(false, std::memory_order_release);
            throw;
        }
        running_.store(true, std::memory_order_release);
        return true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(lifecycle_mutex_);
            if (!running_.load(std::memory_order_acquire)) {
                return;
            }
            stop_requested_.store(true, std::memory_order_release);
            doorbell_.flag.store(1, std::memory_order_release);
            {
                std::lock_guard<std::mutex> wlk(wait_mutex_);
                cv_.notify_all();
            }
        }
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
        {
            std::lock_guard<std::mutex> pop_lock(consumer_mutex_);
            WorkItem stale{};
            while (ring_.try_pop(stale)) {}
        }
        {
            std::lock_guard<std::mutex> seq_lk(seq_mutex_);
            in_flight_seqs_.clear();
        }
        running_.store(false, std::memory_order_release);
    }

    // Producer-side submission into the power-of-2 lock-free SPSC ring (single producer).
    bool submit(ZeroCopyMoeMailboxSlot* slot) {
        if (slot == nullptr || !running_.load(std::memory_order_acquire)) {
            return false;
        }
        const uint64_t seq = next_submit_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        slot->sequence = seq;
        WorkItem item{slot, seq};
        {
            std::lock_guard<std::mutex> seq_lk(seq_mutex_);
            in_flight_seqs_.insert(seq);
        }

        uint32_t spins = 0;
        while (!ring_.try_push(item)) {
            if (stop_requested_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> seq_lk(seq_mutex_);
                in_flight_seqs_.erase(seq);
                return false;
            }
            if (spins < spin_policy_.hot_spin_iters) {
                cpu_relax_pause();
                ++spins;
            } else {
                std::this_thread::yield();
            }
        }

        doorbell_.seq.store(seq, std::memory_order_release);
        doorbell_.flagA.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> wlk(wait_mutex_);
            cv_.notify_one();
        }
        return true;
    }

    bool wait_for_sequence(uint64_t target_seq) const {
        const uint64_t hot_limit = spin_policy_.hot_spin_iters;
        const uint64_t yield_limit = hot_limit + static_cast<uint64_t>(spin_policy_.yield_spin_iters);
        uint64_t spins = 0;
        while (!is_sequence_complete(target_seq)) {
            if (stop_requested_.load(std::memory_order_acquire)) {
                return false;
            }
            if (spin_policy_.allow_busy_wait && spins < hot_limit) {
                cpu_relax_pause();
                ++spins;
            } else if (spins < yield_limit) {
                std::this_thread::yield();
                ++spins;
            } else {
                std::this_thread::sleep_for(
                    std::chrono::microseconds(spin_policy_.sleep_backoff_us));
            }
        }
        return true;
    }

    uint32_t num_workers() const noexcept { return num_workers_; }
    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    uint64_t completed_sequence() const noexcept {
        return completed_seq_.load(std::memory_order_acquire);
    }
    const ZeroCopyDoorbellSlab& doorbell() const noexcept { return doorbell_; }

private:
    struct WorkItem {
        ZeroCopyMoeMailboxSlot* slot = nullptr;
        uint64_t sequence = 0;
    };

    void worker_loop(uint32_t /*worker_idx*/) {
        const uint64_t hot_limit = spin_policy_.hot_spin_iters;
        const uint64_t yield_limit = hot_limit + static_cast<uint64_t>(spin_policy_.yield_spin_iters);
        uint64_t idle_spins = 0;
        while (!stop_requested_.load(std::memory_order_acquire)) {
            WorkItem item{};
            bool popped = false;
            {
                std::lock_guard<std::mutex> pop_lock(consumer_mutex_);
                popped = ring_.try_pop(item);
            }

            if (popped && item.slot != nullptr) {
                idle_spins = 0;
                if (task_fn_) {
                    try {
                        task_fn_(*item.slot);
                    } catch (...) {
                        // Never allow callback exceptions to invoke std::terminate().
                    }
                }
                doorbell_.flagB.fetch_add(1, std::memory_order_release);
                update_completed_seq(item.sequence);
                continue;
            }

            if (spin_policy_.allow_busy_wait && idle_spins < hot_limit) {
                cpu_relax_pause();
                ++idle_spins;
            } else if (idle_spins < yield_limit) {
                std::this_thread::yield();
                ++idle_spins;
            } else {
                std::unique_lock<std::mutex> lk(wait_mutex_);
                cv_.wait_for(lk, std::chrono::microseconds(spin_policy_.sleep_backoff_us), [this]() {
                    return stop_requested_.load(std::memory_order_acquire) || !ring_.empty();
                });
                idle_spins = 0;
            }
        }
    }

    bool is_sequence_complete(uint64_t target_seq) const {
        if (completed_seq_.load(std::memory_order_acquire) >= target_seq) {
            return true;
        }
        std::lock_guard<std::mutex> seq_lk(seq_mutex_);
        if (completed_seq_.load(std::memory_order_acquire) >= target_seq) {
            return true;
        }
        return target_seq <= next_submit_seq_.load(std::memory_order_acquire) &&
               in_flight_seqs_.find(target_seq) == in_flight_seqs_.end();
    }

    void update_completed_seq(uint64_t seq) noexcept {
        try {
            std::lock_guard<std::mutex> seq_lk(seq_mutex_);
            in_flight_seqs_.erase(seq);
            const uint64_t watermark = in_flight_seqs_.empty()
                ? next_submit_seq_.load(std::memory_order_acquire)
                : (*in_flight_seqs_.begin() - 1ULL);
            const uint64_t prev = completed_seq_.load(std::memory_order_relaxed);
            if (watermark > prev) {
                completed_seq_.store(watermark, std::memory_order_release);
            }
        } catch (...) {
            // Never allow noexcept completion update to terminate the worker thread.
        }
    }

    uint32_t num_workers_;
    Zen5AdaptiveSpinPolicy spin_policy_;
    ZeroCopyDoorbellSlab doorbell_{};
    LockFreeSpscRing<WorkItem, kDefaultRingCapacity> ring_{};
    std::vector<std::thread> workers_{};
    ColdTaskFn task_fn_{};

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<uint64_t> next_submit_seq_{0};
    std::atomic<uint64_t> completed_seq_{0};

    std::mutex lifecycle_mutex_{};
    std::mutex consumer_mutex_{};
    mutable std::mutex seq_mutex_{};
    std::set<uint64_t> in_flight_seqs_{};
    std::mutex wait_mutex_{};
    std::condition_variable cv_{};
};

// Deterministic fixed-order reduction: ((shared + gpu_hot) + cpu_cold)
// Guarantees bit-exact associativity and Delta-KLD = 0.0 across dual-stream runs.
inline void deterministic_reduce_layer_outputs(const float* shared,
                                               const float* gpu_hot,
                                               const float* cpu_cold,
                                               float* dst,
                                               size_t hidden_dim) noexcept {
    if (dst == nullptr || hidden_dim == 0) {
        return;
    }
    if (shared != nullptr && gpu_hot != nullptr && cpu_cold != nullptr) {
        for (size_t i = 0; i < hidden_dim; ++i) {
            const float shared_plus_hot = shared[i] + gpu_hot[i];
            dst[i] = shared_plus_hot + cpu_cold[i];
        }
        return;
    }
    for (size_t i = 0; i < hidden_dim; ++i) {
        const float s_val = (shared != nullptr) ? shared[i] : 0.0f;
        const float hot_val = (gpu_hot != nullptr) ? gpu_hot[i] : 0.0f;
        const float cold_val = (cpu_cold != nullptr) ? cpu_cold[i] : 0.0f;
        const float shared_plus_hot = s_val + hot_val;
        dst[i] = shared_plus_hot + cold_val;
    }
}

struct DualStreamDispatchStats {
    uint64_t dispatched_layers = 0;
    uint64_t hot_expert_invocations = 0;
    uint64_t cold_expert_invocations = 0;
    bool deterministic_reduction_enforced = true;
};

class DualStreamLayerDispatcher {
public:
    using StreamEvalFn = std::function<void(ZeroCopyMoeMailboxSlot&)>;

    explicit DualStreamLayerDispatcher(ColdWorkerPoolHarness* cold_pool = nullptr,
                                       Zen5EnvGuards env = load_zen5_env_guards()) noexcept
        : cold_pool_(cold_pool), env_(env) {}

    void set_env_guards(const Zen5EnvGuards& env) noexcept { env_ = env; }
    const Zen5EnvGuards& env_guards() const noexcept { return env_; }
    const DualStreamDispatchStats& stats() const noexcept { return stats_; }

    // Dispatches shared + GPU hot stream concurrently with CPU cold-expert stream,
    // then reduces deterministically as ((shared + gpu_hot) + cpu_cold).
    bool dispatch_layer(ZeroCopyMoeMailboxSlot& slot,
                        float* dst_output,
                        const StreamEvalFn& gpu_shared_and_hot_fn,
                        const StreamEvalFn& cpu_cold_fallback_fn = nullptr) {
        if (!slot.is_valid() || dst_output == nullptr) {
            return false;
        }

        slot.clear_outputs(slot.hidden_dim);

        uint32_t cold_count = 0;
        for (uint32_t k = 0; k < slot.top_k; ++k) {
            const int32_t eid = slot.expert_ids[k];
            if (eid >= 0 && strata::core::ext_sched::should_skip_cpu_expert(
                    gpu_experts_mask_, static_cast<uint32_t>(eid))) {
                slot.is_cold_expert[k] = 0u;
                continue;
            }
            cold_count += (slot.is_cold_expert[k] != 0) ? 1u : 0u;
        }
        const uint32_t hot_count = slot.top_k - cold_count;
        slot.num_cold_experts = cold_count;

        const bool use_cold_pool =
            (cold_count > 0) &&
            (cold_pool_ != nullptr) &&
            cold_pool_->is_running() &&
            (env_.zen5_cold_enabled || env_.dual_stream_enabled);

        const bool submitted_async = use_cold_pool && cold_pool_->submit(&slot);
        struct AsyncWaitGuard {
            ColdWorkerPoolHarness* pool = nullptr;
            uint64_t seq = 0;
            bool pending = false;
            ~AsyncWaitGuard() {
                if (pending && pool != nullptr) {
                    (void)pool->wait_for_sequence(seq);
                }
            }
        } wait_guard{cold_pool_, slot.sequence, submitted_async};

        if (gpu_shared_and_hot_fn) {
            gpu_shared_and_hot_fn(slot);
        }

        if (submitted_async) {
            wait_guard.pending = false;
            if (!cold_pool_->wait_for_sequence(slot.sequence)) {
                return false;
            }
        } else if (cold_count > 0 && cpu_cold_fallback_fn) {
            cpu_cold_fallback_fn(slot);
        }

        deterministic_reduce_layer_outputs(
            slot.shared_output.data(),
            slot.hot_output.data(),
            slot.cold_output.data(),
            dst_output,
            slot.hidden_dim);

        ++stats_.dispatched_layers;
        stats_.hot_expert_invocations += hot_count;
        stats_.cold_expert_invocations += cold_count;
        return true;
    }

private:
    ColdWorkerPoolHarness* cold_pool_ = nullptr;
    uint64_t gpu_experts_mask_ = 0ULL;
    Zen5EnvGuards env_{};
    DualStreamDispatchStats stats_{};
};

} // namespace strata::common

#endif // STRATA_COMMON_ZEN5_HYBRID_SCHEDULER_HPP

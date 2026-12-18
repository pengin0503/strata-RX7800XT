#ifndef STRATA_KERNELS_MINICPM5_ZEN5_COLD_EXPERT_HPP
#define STRATA_KERNELS_MINICPM5_ZEN5_COLD_EXPERT_HPP

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B Zen 5 AVX-512 Cold Expert Fastpath
//                 & Lock-Free Zero-Copy MoE Mailbox
// File: engine/include/strata/kernels/minicpm5_zen5_cold_expert.hpp
// Standard: C++17 (GCC / Clang / MSVC warning-clean)
//
// Wired to strata::common (rx7800xt_env_guard.hpp, zen5_hybrid_scheduler.hpp).
// Strictly opt-in default-OFF environment guard (Delta-KLD = 0.0 when unset):
//   - STRATA_MINICPM5_ZEN5_COLD_EXPERT=1
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  include <immintrin.h>
#endif

#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/common/zen5_hybrid_scheduler.hpp"

namespace strata {
namespace kernels {
namespace minicpm5_zen5 {

// ----------------------------------------------------------------------------
// 1. Model, Hardware & AVX-512 16-Wide Tile Contracts
// ----------------------------------------------------------------------------

struct MiniCpm5ColdSpec {
    static constexpr uint32_t    kNumLayers          = 28u;
    static constexpr uint32_t    kMoeFirstLayer      = 1u;
    static constexpr uint32_t    kMoeLastLayer       = 27u;
    static constexpr uint32_t    kNumMoeLayers       = 27u;
    static constexpr std::size_t kHiddenDim          = 2048u;  // n_embd
    static constexpr std::size_t kExpertFfDim        = 512u;   // n_ff_exp
    static constexpr std::size_t kNumRoutedExperts   = 160u;
    static constexpr std::size_t kTopKExperts        = 16u;
    static constexpr std::size_t kNumSharedExperts   = 1u;
    static constexpr float       kRoutedScaleFactor  = 3.66f;
    static constexpr uint64_t    kParamsPerExpert    =
        3ull * static_cast<uint64_t>(kHiddenDim) * static_cast<uint64_t>(kExpertFfDim);

    static constexpr bool is_moe_layer(uint32_t layer_idx) noexcept {
        return layer_idx >= kMoeFirstLayer && layer_idx <= kMoeLastLayer;
    }
};

struct Ryzen7_9700XSpec {
    static constexpr std::size_t kCacheLineBytes      = strata::common::kZen5CacheLineBytes;
    static constexpr uint32_t    kPhysicalCores       = strata::common::Zen5CorePinningPlan::kTotalPhysicalCores;
    static constexpr uint32_t    kLogicalThreads      = strata::common::Zen5CorePinningPlan::kTotalHardwareThreads;
    static constexpr uint32_t    kColdWorkerCoreStart = 0u;
    static constexpr uint32_t    kColdWorkerCoreEnd   = 6u;
    static constexpr uint32_t    kColdWorkerCount     = strata::common::Zen5CorePinningPlan::kDefaultWorkerCoreCount;
    static constexpr uint32_t    kGpuHipDispatchCore  = strata::common::Zen5CorePinningPlan::kGpuDispatchCoreIndex;
    static constexpr uint64_t    kColdWorkerCoreMask  = strata::common::Zen5CorePinningPlan::kDefaultWorkerAffinityMask;
    static constexpr uint64_t    kGpuDispatchCoreMask = strata::common::Zen5CorePinningPlan::kDefaultGpuAffinityMask;
};

// AVX-512 16-wide FP32 tile contract (512-bit ZMM = 16 floats = 64 B = 1 cache line).
struct Avx512TileContract {
    static constexpr std::size_t kSimdWidthBytes    = strata::common::kZen5CacheLineBytes;
    static constexpr std::size_t kSimdLanesF32      = 16u;
    static constexpr std::size_t kHiddenDim         = MiniCpm5ColdSpec::kHiddenDim;    // 2048
    static constexpr std::size_t kExpertFfDim       = MiniCpm5ColdSpec::kExpertFfDim;  // 512
    static constexpr std::size_t kHiddenSimdTiles   = kHiddenDim / kSimdLanesF32;      // 128
    static constexpr std::size_t kExpertFfSimdTiles = kExpertFfDim / kSimdLanesF32;    // 32
    static constexpr std::size_t kExpertFfTailElems = kExpertFfDim % kSimdLanesF32;    // 0
    static constexpr std::size_t kHiddenTailElems   = kHiddenDim % kSimdLanesF32;      // 0
    static constexpr bool        kTailFree          =
        (kExpertFfTailElems == 0u) && (kHiddenTailElems == 0u);
};

static_assert(Avx512TileContract::kExpertFfSimdTiles == 32u && Avx512TileContract::kTailFree,
              "MiniCPM5 n_embd=2048 and n_ff_exp=512 must be AVX-512 tail-free.");

template <typename T>
struct alignas(Ryzen7_9700XSpec::kCacheLineBytes) CacheLinePadded {
    T value{};

    constexpr CacheLinePadded() noexcept = default;
    constexpr explicit CacheLinePadded(const T& v) noexcept : value(v) {}
};

// ----------------------------------------------------------------------------
// 2. Strictly Opt-In Environment Guard (Delegated to strata::common)
// ----------------------------------------------------------------------------

inline constexpr const char* kEnvColdExpertFastpath = strata::common::kEnvMiniCpm5Zen5Cold;
inline constexpr const char* kEnvResidentPin        = "STRATA_RESIDENT_PIN";
inline constexpr const char* kEnvStrictZeroSsd      = "STRATA_STRICT_ZERO_SSD";

inline bool is_zen5_cold_expert_enabled() noexcept {
    return strata::common::eval_opt_in_alias_chain(
        strata::common::env_aliases::kZen5ColdExpert);
}

// ----------------------------------------------------------------------------
// 3. Ryzen 7 9700X Core Pinning & Adaptive Spin (Delegated to strata::common)
// ----------------------------------------------------------------------------

struct Zen5CorePinPlan {
    uint32_t physical_cores        = Ryzen7_9700XSpec::kPhysicalCores;
    uint32_t worker_core_start     = Ryzen7_9700XSpec::kColdWorkerCoreStart;
    uint32_t worker_core_end       = Ryzen7_9700XSpec::kColdWorkerCoreEnd;
    uint32_t worker_count          = Ryzen7_9700XSpec::kColdWorkerCount;
    uint32_t gpu_hip_dispatch_core = Ryzen7_9700XSpec::kGpuHipDispatchCore;
    uint64_t worker_affinity_mask  = Ryzen7_9700XSpec::kColdWorkerCoreMask;
    uint64_t gpu_affinity_mask     = Ryzen7_9700XSpec::kGpuDispatchCoreMask;
    bool     avoid_smt_siblings    = true;
};

inline constexpr Zen5CorePinPlan plan_ryzen7_9700x_core_pinning() noexcept {
    const auto common_plan = strata::common::make_ryzen7_9700x_pinning_plan();
    Zen5CorePinPlan plan{};
    plan.physical_cores        = strata::common::Zen5CorePinningPlan::kTotalPhysicalCores;
    plan.worker_core_start     = 0u;
    plan.worker_core_end       = common_plan.worker_core_count > 0u ? (common_plan.worker_core_count - 1u) : 0u;
    plan.worker_count          = common_plan.worker_core_count;
    plan.gpu_hip_dispatch_core = common_plan.gpu_core_index;
    plan.worker_affinity_mask  = common_plan.worker_affinity_mask;
    plan.gpu_affinity_mask     = common_plan.gpu_affinity_mask;
    plan.avoid_smt_siblings    = common_plan.avoid_smt_siblings;
    return plan;
}

struct Zen5SpinConfig {
    uint32_t hot_spin_iters   = 4096u;
    uint32_t warm_pause_burst = 4u;
    uint32_t yield_after_us   = 4000u;
    uint32_t sleep_after_us   = 20000u;
};

inline constexpr Zen5SpinConfig plan_zen5_adaptive_spin(bool is_windows) noexcept {
    const auto common_spin = strata::common::plan_zen5_adaptive_spin(is_windows);
    Zen5SpinConfig cfg{};
    cfg.hot_spin_iters   = common_spin.hot_spin_iters;
    cfg.warm_pause_burst = 4u;
    cfg.yield_after_us   = common_spin.is_win11 ? 2000u : 4000u;
    cfg.sleep_after_us   = 20000u;
    return cfg;
}

inline void cpu_relax() noexcept {
    strata::common::cpu_relax_pause();
}

inline void prefetch_nta(const void* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 0);
#else
    (void)p;
#endif
}

// ----------------------------------------------------------------------------
// 4. 64 B Cache-Line Aligned Lock-Free Zero-Copy MoE Mailbox (Top-16 Cold Subset)
// ----------------------------------------------------------------------------

// 4x64 B cache-line-isolated POD GPU <-> CPU doorbell slab (WDDM / KFD coherent mapped).
struct alignas(Ryzen7_9700XSpec::kCacheLineBytes) ZeroCopyDoorbellSlab {
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) uint32_t seq;
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) uint32_t flag;
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) uint32_t flagA;
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) uint32_t flagB;
};

static_assert(sizeof(ZeroCopyDoorbellSlab) == sizeof(strata::common::ZeroCopyDoorbellSlab),
              "ZeroCopyDoorbellSlab must match strata::common::ZeroCopyDoorbellSlab 4x64B footprint.");

// Lock-free SPSC mailbox slot for dispatching a cold RAM-resident subset of MiniCPM5's
// top-16 routed experts from core 7 (GPU HIP dispatch) to Zen 5 worker cores 0..6.
struct alignas(Ryzen7_9700XSpec::kCacheLineBytes) MiniCpm5ZeroCopyMoeMailboxSlot {
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) std::atomic<uint64_t> gpu_req_seq{0u};
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) std::atomic<uint64_t> cpu_done_seq{0u};

    alignas(Ryzen7_9700XSpec::kCacheLineBytes) uint32_t layer_id = 0u;
    uint32_t n_cold_experts = 0u;
    uint32_t worker_core_mask = static_cast<uint32_t>(Ryzen7_9700XSpec::kColdWorkerCoreMask);
    uint32_t reserved_flags = 0u;

    alignas(Ryzen7_9700XSpec::kCacheLineBytes) int32_t cold_expert_ids[MiniCpm5ColdSpec::kTopKExperts]{};
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) float   cold_expert_weights[MiniCpm5ColdSpec::kTopKExperts]{};

    alignas(Ryzen7_9700XSpec::kCacheLineBytes) float hidden_in[MiniCpm5ColdSpec::kHiddenDim]{};
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) float cold_out[MiniCpm5ColdSpec::kHiddenDim]{};

    void reset() noexcept {
        gpu_req_seq.store(0u, std::memory_order_relaxed);
        cpu_done_seq.store(0u, std::memory_order_relaxed);
        layer_id = 0u;
        n_cold_experts = 0u;
        worker_core_mask = static_cast<uint32_t>(Ryzen7_9700XSpec::kColdWorkerCoreMask);
        reserved_flags = 0u;
        for (std::size_t i = 0u; i < MiniCpm5ColdSpec::kTopKExperts; ++i) {
            cold_expert_ids[i] = -1;
            cold_expert_weights[i] = 0.0f;
        }
        std::memset(hidden_in, 0, sizeof(hidden_in));
        std::memset(cold_out, 0, sizeof(cold_out));
    }

    uint64_t publish_request(
        uint32_t layer,
        uint32_t n_cold,
        const int32_t* expert_ids,
        const float* expert_weights,
        const float* hidden,
        std::size_t hidden_dim = MiniCpm5ColdSpec::kHiddenDim) noexcept {
        const uint32_t clamped_cold =
            std::min<uint32_t>(n_cold, static_cast<uint32_t>(MiniCpm5ColdSpec::kTopKExperts));
        const std::size_t copy_dim =
            (hidden != nullptr) ? std::min<std::size_t>(hidden_dim, MiniCpm5ColdSpec::kHiddenDim) : 0u;

        layer_id = layer;
        n_cold_experts = clamped_cold;
        for (uint32_t i = 0u; i < clamped_cold; ++i) {
            cold_expert_ids[i] = (expert_ids != nullptr) ? expert_ids[i] : -1;
            cold_expert_weights[i] = (expert_weights != nullptr) ? expert_weights[i] : 0.0f;
        }
        for (uint32_t i = clamped_cold; i < static_cast<uint32_t>(MiniCpm5ColdSpec::kTopKExperts); ++i) {
            cold_expert_ids[i] = -1;
            cold_expert_weights[i] = 0.0f;
        }
        if (copy_dim > 0u) {
            std::memcpy(hidden_in, hidden, copy_dim * sizeof(float));
        }
        if (copy_dim < MiniCpm5ColdSpec::kHiddenDim) {
            std::memset(hidden_in + copy_dim, 0,
                        (MiniCpm5ColdSpec::kHiddenDim - copy_dim) * sizeof(float));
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
            spin_or_yield(spins, spin_before_yield);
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

    uint64_t wait_request(uint64_t last_seen_seq, uint32_t spin_before_yield = 256u) const noexcept {
        uint32_t spins = 0u;
        for (;;) {
            const uint64_t seq = gpu_req_seq.load(std::memory_order_acquire);
            if (seq > last_seen_seq) {
                return seq;
            }
            spin_or_yield(spins, spin_before_yield);
        }
    }

    void publish_completion(uint64_t completed_seq) noexcept {
        cpu_done_seq.store(completed_seq, std::memory_order_release);
    }

private:
    static void spin_or_yield(uint32_t& spins, uint32_t spin_before_yield) noexcept {
        if (spins < spin_before_yield) {
            cpu_relax();
            ++spins;
        } else {
            std::this_thread::yield();
        }
    }
};

static_assert(alignof(MiniCpm5ZeroCopyMoeMailboxSlot) == Ryzen7_9700XSpec::kCacheLineBytes,
              "MiniCpm5ZeroCopyMoeMailboxSlot must be 64-byte cache-line aligned.");
static_assert(sizeof(MiniCpm5ZeroCopyMoeMailboxSlot) % Ryzen7_9700XSpec::kCacheLineBytes == 0u,
              "MiniCpm5ZeroCopyMoeMailboxSlot size must be a multiple of 64 bytes.");

// ----------------------------------------------------------------------------
// 5. Reference SiLU-GLU Expert Evaluator (2048 -> 512 -> 2048) & AVX-512 Tiles
// ----------------------------------------------------------------------------

namespace detail {

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float silu_f32(float x) noexcept {
    return x * sigmoid_f32(x);
}

inline float dot_f32_avx512_tiled(
    const float* a,
    const float* b,
    std::size_t  n_elems) noexcept {
#if defined(__AVX512F__)
    __m512 vsum = _mm512_setzero_ps();
    std::size_t i = 0u;
    for (; i + Avx512TileContract::kSimdLanesF32 <= n_elems;
         i += Avx512TileContract::kSimdLanesF32) {
        const __m512 va = _mm512_loadu_ps(a + i);
        const __m512 vb = _mm512_loadu_ps(b + i);
        vsum = _mm512_fmadd_ps(va, vb, vsum);
    }
    float sum = _mm512_reduce_add_ps(vsum);
    for (; i < n_elems; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float sum = 0.0f;
    for (std::size_t i = 0u; i < n_elems; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

}  // namespace detail

inline bool eval_expert_silu_glu_f32(
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    const float* x,
    float*       out,
    float        scale = 1.0f,
    bool         accumulate = false,
    bool         use_nta_prefetch = true) noexcept {
    if (w_gate == nullptr || w_up == nullptr || w_down == nullptr ||
        x == nullptr || out == nullptr) {
        return false;
    }

    constexpr std::size_t D     = MiniCpm5ColdSpec::kHiddenDim;             // 2048
    constexpr std::size_t FF    = MiniCpm5ColdSpec::kExpertFfDim;           // 512
    constexpr std::size_t W     = Avx512TileContract::kSimdLanesF32;        // 16
    constexpr std::size_t TILES = Avx512TileContract::kExpertFfSimdTiles;   // 32

    alignas(Ryzen7_9700XSpec::kCacheLineBytes) std::array<float, FF> hidden_ff{};

    for (std::size_t tile = 0u; tile < TILES; ++tile) {
        const std::size_t base_j = tile * W;
        if (use_nta_prefetch && (tile + 1u < TILES)) {
            const std::size_t next_j = (tile + 1u) * W;
            prefetch_nta(w_gate + next_j * D);
            prefetch_nta(w_up + next_j * D);
        }
        for (std::size_t lane = 0u; lane < W; ++lane) {
            const std::size_t j = base_j + lane;
            const float g = detail::dot_f32_avx512_tiled(w_gate + j * D, x, D);
            const float u = detail::dot_f32_avx512_tiled(w_up + j * D, x, D);
            hidden_ff[j] = detail::silu_f32(g) * u;
        }
    }

    for (std::size_t d = 0u; d < D; ++d) {
        if (use_nta_prefetch && (d + 2u < D)) {
            prefetch_nta(w_down + (d + 2u) * FF);
        }
        const float y = scale * detail::dot_f32_avx512_tiled(w_down + d * FF, hidden_ff.data(), FF);
        out[d] = accumulate ? (out[d] + y) : y;
    }
    return true;
}

struct ColdExpertF32Ptrs {
    const float* w_gate = nullptr;  // [512, 2048]
    const float* w_up   = nullptr;  // [512, 2048]
    const float* w_down = nullptr;  // [2048, 512]
};

inline bool eval_mailbox_cold_experts_f32(
    MiniCpm5ZeroCopyMoeMailboxSlot& slot,
    const ColdExpertF32Ptrs*        expert_table,
    std::size_t                     expert_table_size,
    bool                            use_nta_prefetch = true) noexcept {
    std::memset(slot.cold_out, 0, sizeof(slot.cold_out));
    const uint32_t n_cold =
        std::min<uint32_t>(slot.n_cold_experts, static_cast<uint32_t>(MiniCpm5ColdSpec::kTopKExperts));
    if (n_cold == 0u) {
        return true;
    }
    if (expert_table == nullptr || expert_table_size == 0u) {
        return false;
    }
    for (uint32_t i = 0u; i < n_cold; ++i) {
        const int32_t eid = slot.cold_expert_ids[i];
        if (eid < 0 || static_cast<std::size_t>(eid) >= expert_table_size) {
            return false;
        }
        const ColdExpertF32Ptrs& ep = expert_table[static_cast<std::size_t>(eid)];
        if (!eval_expert_silu_glu_f32(
                ep.w_gate, ep.w_up, ep.w_down,
                slot.hidden_in, slot.cold_out,
                slot.cold_expert_weights[i],
                /*accumulate=*/true,
                use_nta_prefetch)) {
            return false;
        }
    }
    return true;
}

}  // namespace minicpm5_zen5
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_MINICPM5_ZEN5_COLD_EXPERT_HPP

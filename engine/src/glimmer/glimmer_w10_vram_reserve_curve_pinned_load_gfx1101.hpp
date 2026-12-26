#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Track 7 (Wave 10 / Session 11 Part 24)
// OS-Agnostic VRAM Safety Reserve Curve + Pinned-Memory Parallel Weight Loader
// Plan for AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs, ROCm 10.2)
//
// Ported from jaseyou/tela-rocm commits:
//   - da108990 (#423): clamp(raw / 16, 128 MiB, 512 MiB) OS-agnostic VRAM
//     safety curve (avoids double-counting desktop VRAM floor that knocks
//     layers out of 16 GB VRAM and breaks HIP-Graph residency).
//   - 953d5189: pinned-memory parallel weight loader plan across 2..8 threads
//     in 64 MiB staging chunks with zero-overcommit host-RAM pin guardrail.
//
// Environment switch (default-ON):
//   STRATA_GLIMMER_W10_VRAM_CURVE_PINLOAD=1 (default) -> enabled
//   STRATA_GLIMMER_W10_VRAM_CURVE_PINLOAD=0           -> disabled (legacy floor,
//                                                        single-thread load)
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>

namespace strata::glimmer::w10_vram_pinload {

inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

inline constexpr const char* kEnvVramCurvePinLoad = "STRATA_GLIMMER_W10_VRAM_CURVE_PINLOAD";

// Curve parameters from tela-rocm da108990 (#423)
inline constexpr uint64_t kVramReserveMinMiB = 128ULL;
inline constexpr uint64_t kVramReserveMaxMiB = 512ULL;
inline constexpr uint64_t kVramReserveDivisor = 16ULL;

// Legacy static double-counted floor (MiB) replaced by the curve
inline constexpr uint64_t kLegacyStaticFloorMiB = 1280ULL;

// Reference RX 7800 XT 16 GiB geometry
inline constexpr uint64_t kRx7800XtTotalVramMiB = 16384ULL;
inline constexpr uint64_t kRx7800XtTypicalLiveFreeMiB = 15000ULL;

// Pinned-memory parallel weight loader constants from tela-rocm 953d5189
inline constexpr uint64_t kPinnedChunkBytes = 64ULL * kMiB;
inline constexpr uint32_t kMinLoaderThreads = 2U;
inline constexpr uint32_t kMaxLoaderThreads = 8U;
inline constexpr double kHostRamPinMaxFraction = 0.75;

// Default-ON kill-switch: returns true unless STRATA_GLIMMER_W10_VRAM_CURVE_PINLOAD == "0".
[[nodiscard]] inline bool env_w10_vram_curve_pinload_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* val = std::getenv(kEnvVramCurvePinLoad);
    if (val == nullptr || val[0] == '\0') {
      return true;
    }
    return !(val[0] == '0' && val[1] == '\0');
  }();
  return enabled;
}

// ============================================================================
// (a) OS-Agnostic VRAM Safety Reserve Curve
//     reserve_mib = clamp(live_free_mib / 16, 128 MiB, 512 MiB)
// ============================================================================

[[nodiscard]] constexpr uint64_t compute_vram_safety_reserve_mib_w10(
    uint64_t live_free_mib) noexcept {
  return std::clamp(live_free_mib / kVramReserveDivisor,
                    kVramReserveMinMiB,
                    kVramReserveMaxMiB);
}

[[nodiscard]] constexpr uint64_t effective_vram_safety_reserve_mib_w10(
    uint64_t live_free_mib,
    bool enabled) noexcept {
  if (!enabled) {
    return kLegacyStaticFloorMiB;
  }
  return compute_vram_safety_reserve_mib_w10(live_free_mib);
}

struct VramBudgetReport {
  uint64_t live_free_mib = 0ULL;
  uint64_t curve_reserve_mib = 0ULL;
  uint64_t legacy_reserve_mib = kLegacyStaticFloorMiB;
  uint64_t effective_reserve_mib = 0ULL;
  uint64_t recovered_mib = 0ULL;
  uint64_t usable_vram_mib = 0ULL;
  uint64_t legacy_usable_vram_mib = 0ULL;
  uint64_t model_required_mib = 0ULL;
  bool full_resident_hip_graph = false;
  bool legacy_full_resident_hip_graph = false;
  bool curve_enabled = true;
};

[[nodiscard]] constexpr VramBudgetReport evaluate_vram_budget_w10(
    uint64_t live_free_mib,
    uint64_t model_required_mib,
    bool enabled = true) noexcept {
  VramBudgetReport r{};
  r.live_free_mib = live_free_mib;
  r.curve_reserve_mib = compute_vram_safety_reserve_mib_w10(live_free_mib);
  r.legacy_reserve_mib = kLegacyStaticFloorMiB;
  r.effective_reserve_mib = effective_vram_safety_reserve_mib_w10(live_free_mib, enabled);
  r.recovered_mib = (r.legacy_reserve_mib > r.effective_reserve_mib)
                        ? (r.legacy_reserve_mib - r.effective_reserve_mib)
                        : 0ULL;
  r.usable_vram_mib = (live_free_mib > r.effective_reserve_mib)
                          ? (live_free_mib - r.effective_reserve_mib)
                          : 0ULL;
  r.legacy_usable_vram_mib = (live_free_mib > r.legacy_reserve_mib)
                                 ? (live_free_mib - r.legacy_reserve_mib)
                                 : 0ULL;
  r.model_required_mib = model_required_mib;
  r.full_resident_hip_graph = (r.usable_vram_mib >= model_required_mib);
  r.legacy_full_resident_hip_graph = (r.legacy_usable_vram_mib >= model_required_mib);
  r.curve_enabled = enabled;
  return r;
}

// ============================================================================
// (b) Pinned-Memory Parallel Weight Loader Plan
//     Partitions GGUF tensor shards across n_threads (2..8) into 64 MiB pinned
//     host staging chunks with zero-overcommit host-RAM pin guardrail:
//       pinned_bytes <= host_free_bytes * 0.75
// ============================================================================

[[nodiscard]] constexpr uint64_t compute_host_pin_limit_bytes(
    uint64_t host_free_bytes) noexcept {
  // Exact 3/4 integer math avoids floating-point rounding above 0.75.
  return (host_free_bytes / 4ULL) * 3ULL + ((host_free_bytes % 4ULL) * 3ULL) / 4ULL;
}

[[nodiscard]] constexpr bool check_pinned_ram_guardrail(
    uint64_t pinned_bytes,
    uint64_t host_free_bytes) noexcept {
  return pinned_bytes <= compute_host_pin_limit_bytes(host_free_bytes);
}

struct GgufShardDesc {
  uint32_t shard_index = 0U;
  uint64_t size_bytes = 0ULL;
  uint64_t file_offset_bytes = 0ULL;
};

struct PinnedStagingChunk {
  uint32_t thread_id = 0U;
  uint32_t shard_index = 0U;
  uint64_t shard_offset_bytes = 0ULL;
  uint64_t length_bytes = 0ULL;
  uint64_t staging_slot_index = 0ULL;
};

enum class PinPlanStatus : uint8_t {
  kOk = 0,
  kRejectedLowHostRam = 1,
  kRejectedInvalidChunkSize = 2,
  kRejectedOverflow = 3,
  kFallbackDisabled = 4,
};

[[nodiscard]] constexpr std::string_view to_string(PinPlanStatus status) noexcept {
  switch (status) {
    case PinPlanStatus::kOk:                       return "kOk";
    case PinPlanStatus::kRejectedLowHostRam:       return "kRejectedLowHostRam";
    case PinPlanStatus::kRejectedInvalidChunkSize: return "kRejectedInvalidChunkSize";
    case PinPlanStatus::kRejectedOverflow:         return "kRejectedOverflow";
    case PinPlanStatus::kFallbackDisabled:         return "kFallbackDisabled";
  }
  return "unknown";
}

struct PinnedParallelWeightLoaderPlan {
  PinPlanStatus status = PinPlanStatus::kOk;
  bool approved = false;
  bool enabled = true;
  uint32_t requested_threads = 0U;
  uint32_t effective_threads = 0U;
  uint64_t chunk_bytes = kPinnedChunkBytes;
  uint64_t host_free_bytes = 0ULL;
  uint64_t max_allowed_pinned_bytes = 0ULL;
  uint64_t pinned_bytes = 0ULL;
  uint64_t total_shard_bytes = 0ULL;
  std::vector<PinnedStagingChunk> chunks;
  std::vector<uint64_t> thread_assigned_bytes;

  [[nodiscard]] static PinnedParallelWeightLoaderPlan build(
      const std::vector<GgufShardDesc>& shards,
      uint32_t n_threads,
      uint64_t host_free_bytes,
      uint64_t staging_chunk_bytes = kPinnedChunkBytes,
      bool feature_enabled = env_w10_vram_curve_pinload_enabled()) {
    PinnedParallelWeightLoaderPlan plan{};
    plan.enabled = feature_enabled;
    plan.requested_threads = n_threads;
    plan.chunk_bytes = staging_chunk_bytes;
    plan.host_free_bytes = host_free_bytes;
    plan.max_allowed_pinned_bytes = compute_host_pin_limit_bytes(host_free_bytes);

    if (staging_chunk_bytes == 0ULL) {
      plan.status = PinPlanStatus::kRejectedInvalidChunkSize;
      plan.approved = false;
      return plan;
    }

    // Sum total shard bytes with overflow protection.
    uint64_t total_bytes = 0ULL;
    for (const auto& s : shards) {
      if (s.size_bytes > std::numeric_limits<uint64_t>::max() - total_bytes) {
        plan.status = PinPlanStatus::kRejectedOverflow;
        plan.approved = false;
        return plan;
      }
      total_bytes += s.size_bytes;
    }
    plan.total_shard_bytes = total_bytes;

    // Kill-switch path: fall back to single-thread non-pinned plan.
    if (!feature_enabled) {
      plan.effective_threads = 1U;
      plan.pinned_bytes = 0ULL;
      plan.status = PinPlanStatus::kFallbackDisabled;
      plan.approved = false;
      plan.thread_assigned_bytes.assign(1U, 0ULL);
      uint64_t slot = 0ULL;
      for (const auto& s : shards) {
        uint64_t offset = 0ULL;
        while (offset < s.size_bytes) {
          const uint64_t len = std::min(staging_chunk_bytes, s.size_bytes - offset);
          plan.chunks.push_back(PinnedStagingChunk{
              /*thread_id=*/0U,
              s.shard_index,
              s.file_offset_bytes + offset,
              len,
              slot++,
          });
          plan.thread_assigned_bytes[0] += len;
          offset += len;
        }
      }
      return plan;
    }

    // Clamp thread count to [2, 8] per tela-rocm 953d5189.
    const uint32_t eff_threads =
        std::clamp(n_threads, kMinLoaderThreads, kMaxLoaderThreads);
    plan.effective_threads = eff_threads;

    // Compute pinned staging ring bytes: 1 staging chunk per loader thread,
    // capped by total shard bytes when the model is tiny.
    if (static_cast<uint64_t>(eff_threads) >
        std::numeric_limits<uint64_t>::max() / staging_chunk_bytes) {
      plan.status = PinPlanStatus::kRejectedOverflow;
      plan.approved = false;
      return plan;
    }
    const uint64_t ring_bytes =
        static_cast<uint64_t>(eff_threads) * staging_chunk_bytes;
    plan.pinned_bytes = (total_bytes > 0ULL) ? std::min(ring_bytes, total_bytes) : ring_bytes;

    // Zero-overcommit host-RAM pin guardrail: pinned_bytes <= host_free_bytes * 0.75
    if (!check_pinned_ram_guardrail(plan.pinned_bytes, host_free_bytes)) {
      plan.status = PinPlanStatus::kRejectedLowHostRam;
      plan.approved = false;
      return plan;
    }

    // Partition shards into <= staging_chunk_bytes chunks and assign to the
    // least-loaded thread (tie-break by lowest thread_id) for balanced PCIe
    // Gen4 x16 cold-load throughput.
    plan.thread_assigned_bytes.assign(eff_threads, 0ULL);
    for (const auto& s : shards) {
      uint64_t offset = 0ULL;
      while (offset < s.size_bytes) {
        const uint64_t len = std::min(staging_chunk_bytes, s.size_bytes - offset);

        uint32_t best_tid = 0U;
        uint64_t best_load = plan.thread_assigned_bytes[0];
        for (uint32_t tid = 1U; tid < eff_threads; ++tid) {
          if (plan.thread_assigned_bytes[tid] < best_load) {
            best_load = plan.thread_assigned_bytes[tid];
            best_tid = tid;
          }
        }

        plan.chunks.push_back(PinnedStagingChunk{
            best_tid,
            s.shard_index,
            s.file_offset_bytes + offset,
            len,
            static_cast<uint64_t>(best_tid),
        });
        plan.thread_assigned_bytes[best_tid] += len;
        offset += len;
      }
    }

    plan.status = PinPlanStatus::kOk;
    plan.approved = true;
    return plan;
  }

  [[nodiscard]] uint64_t sum_chunk_bytes() const noexcept {
    uint64_t sum = 0ULL;
    for (const auto& c : chunks) {
      sum += c.length_bytes;
    }
    return sum;
  }

  [[nodiscard]] uint64_t max_thread_bytes() const noexcept {
    uint64_t mx = 0ULL;
    for (uint64_t b : thread_assigned_bytes) {
      mx = std::max(mx, b);
    }
    return mx;
  }

  [[nodiscard]] uint64_t min_thread_bytes() const noexcept {
    if (thread_assigned_bytes.empty()) return 0ULL;
    uint64_t mn = thread_assigned_bytes[0];
    for (uint64_t b : thread_assigned_bytes) {
      mn = std::min(mn, b);
    }
    return mn;
  }
};

}  // namespace strata::glimmer::w10_vram_pinload

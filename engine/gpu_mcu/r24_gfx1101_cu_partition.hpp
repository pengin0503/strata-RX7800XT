#pragma once

// ============================================================================
// Strata RX 7800 XT (gfx1101 / RDNA3) - R24 GPU-MCU CU/WGP Partitioning
// Clean-room C++20 header-only implementation (Lane 01, Phase 1)
//
// Target: AMD Radeon RX 7800 XT (gfx1101, 30 WGP / 60 CU, 4 SIMD/WGP,
//         Wave32, 1,536 VGPR/SIMD @ gran 24, 64 KiB/CTA LDS, 128 KiB/WGP LDS)
//
// Hard Invariants:
//   - alignas(16) on all runtime structs
//   - ZERO `static const ... std::getenv`
//   - ZERO raw `atoi(getenv(...))`
//   - ZERO DPP `bound_ctrl=false`
//   - Default-OFF opt-in
// ============================================================================

#include "../include/strata/common/rdna3_wave32_primitives.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#if __has_include(<hsa/hsa.h>) && __has_include(<hsa/hsa_ext_amd.h>)
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#define STRATA_R24_HAS_HSA_EXT_AMD 1
#else
#define STRATA_R24_HAS_HSA_EXT_AMD 0
#endif
#else
#define STRATA_R24_HAS_HSA_EXT_AMD 0
#endif

namespace strata::r24::gpu_mcu {

// ----------------------------------------------------------------------------
// 1. gfx1101 (RDNA3 / RX 7800 XT) Hardware Constants
// ----------------------------------------------------------------------------
using Gfx1101 = strata::common::Gfx1101HardwareSpec;
inline constexpr uint32_t kRequiredWgps          = Gfx1101::kNumWgps;
inline constexpr uint32_t kCusPerWgp             = Gfx1101::kCusPerWgp;
inline constexpr uint32_t kTotalCus              = Gfx1101::kNumCus;
inline constexpr uint32_t kSimdsPerWgp           = Gfx1101::kSimdsPerCu * kCusPerWgp;
inline constexpr uint32_t kWaveSize              = Gfx1101::kWaveSize;
inline constexpr uint32_t kMaxWavesPerSimd       = Gfx1101::kMaxWavesPerSimd;
inline constexpr uint32_t kMaxWavesPerWgp        = kSimdsPerWgp * kMaxWavesPerSimd;  // 64
inline constexpr uint32_t kVgprsPerSimd          = 1536u;
inline constexpr uint32_t kVgprAllocGranularity  = 24u;
inline constexpr uint32_t kMaxCtaLdsBytes        = 65536u;   // 64 KiB RDNA3 per-CTA cap
inline constexpr uint32_t kWgpLdsBytes           = 131072u;  // 128 KiB per-WGP total LDS
inline constexpr uint32_t kLdsAllocGranularity   = 1024u;
inline constexpr uint32_t kMaxThreadsPerBlock    = 1024u;
inline constexpr uint32_t kMaxCtasPerWgp         = 32u;      // 16 workgroups/CU * 2 CU/WGP
inline constexpr uint32_t kStrictCoopCtaTarget   = kRequiredWgps * kSimdsPerWgp;     // 30 WGP * 4 SIMD/WGP

// Existing lane spellings share the same geometry, including mixed-header builds.
inline constexpr uint32_t kGfx1101WgpCount = kRequiredWgps;
inline constexpr uint32_t kGfx1101CuCount = kTotalCus;
inline constexpr uint32_t kGfx1101WaveSize = kWaveSize;

inline constexpr uint32_t kHipWgpMaskWords       = 1u;       // 30 bits fit in 1 uint32_t
inline constexpr uint32_t kAqlCuMaskWords        = 2u;       // 60 bits fit in 2 uint32_t

inline constexpr uint32_t kAllWgpMask            = (1u << kRequiredWgps) - 1u;         // 0x3FFFFFFFu
inline constexpr uint32_t kControlWgpMask        = 0x00000001u;                        // WGP 0 (bit 0)
inline constexpr uint32_t kExclusiveWorkerWgpMask = kAllWgpMask & ~kControlWgpMask;    // WGP 1..29 (0x3FFFFFFEu)
inline constexpr uint32_t kSharedWorkerWgpMask   = kAllWgpMask;                        // WGP 0..29 (0x3FFFFFFFu)

inline constexpr uint64_t kAllCuMask             = (uint64_t{1} << kTotalCus) - 1ull;  // 0x0FFFFFFFFFFFFFFFull
inline constexpr uint64_t kControlCuMask         = 0x0000000000000003ull;              // CU 0..1 (WGP 0)
inline constexpr uint64_t kExclusiveWorkerCuMask = kAllCuMask & ~kControlCuMask;       // CU 2..59 (WGP 1..29)
inline constexpr uint64_t kSharedWorkerCuMask    = kAllCuMask;                         // CU 0..59 (WGP 0..29)

static_assert(kRequiredWgps * kCusPerWgp == kTotalCus, "gfx1101 must have 60 CUs across 30 WGPs");
static_assert(kMaxCtaLdsBytes * 2u == kWgpLdsBytes, "gfx1101 WGP LDS must be 2x per-CTA cap");
static_assert((kVgprsPerSimd % kVgprAllocGranularity) == 0u, "VGPR count must be divisible by granularity");
static_assert((kControlWgpMask & kExclusiveWorkerWgpMask) == 0u, "Exclusive WGP masks must be disjoint");
static_assert((kControlCuMask & kExclusiveWorkerCuMask) == 0ull, "Exclusive CU masks must be disjoint");
static_assert((kControlWgpMask & kSharedWorkerWgpMask) == kControlWgpMask, "Shared WGP mask must include control");
static_assert((kControlCuMask & kSharedWorkerCuMask) == kControlCuMask, "Shared CU mask must include control");

// ----------------------------------------------------------------------------
// 2. Status Codes & Enums
// ----------------------------------------------------------------------------
enum class ValidationStatus : uint32_t {
  Ok = 0,
  DisabledByDefault,
  UnsupportedArch,
  InvalidWgpCount,
  InvalidCuCount,
  InvalidWaveSize,
  InvalidLdsCapacity,
  InvalidVgprCapacity,
  UnpairedAqlCuMask,
  OutOfRangeMaskBits,
  DisjointnessViolation,
  InclusionViolation,
  EmptyMask,
  ReadbackMismatch,
  CtaLdsCapExceeded,
  WgpLdsCapExceeded,
  InvalidKernelSpec,
  InsufficientCoopCapacity,
  BackendApiError
};

enum class WorkloadClass : uint32_t {
  BatchDecode = 0,
  StrictCoop120 = 1
};

enum class FallbackDecision : uint32_t {
  UseSharedWgp0 = 0,
  FallbackToExclusive29Wgp = 1,
  UseExclusive29Wgp = 2,
  RefuseLaunch = 3
};

// ----------------------------------------------------------------------------
// 3. Runtime Structs (Hard Invariant: alignas(16) on all runtime structs)
// ----------------------------------------------------------------------------
struct alignas(16) DeviceProps {
  uint32_t wgp_count = 0u;
  uint32_t cu_count = 0u;
  uint32_t wave_size = 0u;
  uint32_t lds_per_block_bytes = 0u;
  uint32_t lds_per_wgp_bytes = 0u;
  uint32_t vgprs_per_simd = 0u;
  uint32_t simds_per_wgp = 0u;
  uint32_t reserved = 0u;
  std::array<char, 32> gcn_arch_name{};

  void set_arch_name(std::string_view name) noexcept {
    gcn_arch_name.fill('\0');
    const std::size_t n = std::min(name.size(), gcn_arch_name.size() - 1u);
    for (std::size_t i = 0; i < n; ++i) {
      gcn_arch_name[i] = name[i];
    }
  }

  [[nodiscard]] std::string_view arch_name_view() const noexcept {
    std::size_t len = 0;
    while (len < gcn_arch_name.size() && gcn_arch_name[len] != '\0') {
      ++len;
    }
    return std::string_view(gcn_arch_name.data(), len);
  }
};

struct alignas(16) PartitionConfig {
  bool enable_gpu_mcu = false;   // Default-OFF opt-in
  bool shared_wgp = false;       // false = Exclusive 1-WGP isolation; true = Shared WGP 0
  uint16_t reserved_pad = 0u;
  uint32_t required_coop_ctas = kStrictCoopCtaTarget;
  WorkloadClass workload = WorkloadClass::BatchDecode;
  uint32_t reserved_tail = 0u;
};

struct alignas(16) PartitionMasks {
  uint32_t hip_control_wgp_mask = 0u;
  uint32_t hip_worker_wgp_mask = 0u;
  uint64_t aql_control_cu_mask = 0ull;
  uint64_t aql_worker_cu_mask = 0ull;
  uint32_t control_wgp_count = 0u;
  uint32_t worker_wgp_count = 0u;
  bool shared_wgp = false;
  uint8_t reserved[7]{};
};

struct alignas(16) KernelResourceSpec {
  uint32_t threads_per_block = kWaveSize;
  uint32_t vgprs_per_thread = kVgprAllocGranularity;
  uint32_t lds_bytes_per_block = 0u;
  uint32_t reserved = 0u;
};

struct alignas(16) SharedWgpCapacityReport {
  uint32_t exclusive_blocks_per_wgp = 0u;
  uint32_t shared_blocks_wgp0 = 0u;
  uint32_t total_exclusive_capacity = 0u;  // 29 * exclusive_blocks_per_wgp
  uint32_t total_coop_capacity = 0u;       // 29 * exclusive_blocks_per_wgp + 1 * shared_blocks_wgp0
  uint32_t worker_lds_alloc_bytes = 0u;
  uint32_t control_lds_alloc_bytes = 0u;
  uint32_t wgp0_total_lds_bytes = 0u;      // control_lds + shared_blocks_wgp0 * worker_lds <= 128 KiB
  uint32_t required_coop_ctas = 0u;
  ValidationStatus status = ValidationStatus::Ok;
  FallbackDecision decision = FallbackDecision::RefuseLaunch;
  bool cta_lds_cap_ok = false;
  bool wgp_lds_cap_ok = false;
  uint8_t reserved[6]{};
};

struct alignas(16) CuMaskReadbackResult {
  uint32_t requested_wgp_mask = 0u;
  uint32_t readback_wgp_mask = 0u;
  uint32_t extra_words_or = 0u;
  ValidationStatus status = ValidationStatus::Ok;
};

struct alignas(16) PartitionRuntimeState {
  PartitionConfig config{};
  PartitionMasks masks{};
  SharedWgpCapacityReport capacity{};
  ValidationStatus status = ValidationStatus::DisabledByDefault;
  uint32_t reserved[3]{};
};

static_assert(alignof(DeviceProps) == 16u);
static_assert(alignof(PartitionConfig) == 16u);
static_assert(alignof(PartitionMasks) == 16u);
static_assert(alignof(KernelResourceSpec) == 16u);
static_assert(alignof(SharedWgpCapacityReport) == 16u);
static_assert(alignof(CuMaskReadbackResult) == 16u);
static_assert(alignof(PartitionRuntimeState) == 16u);

// ----------------------------------------------------------------------------
// 4. Math & Rounding Helpers
// ----------------------------------------------------------------------------
[[nodiscard]] constexpr uint32_t ceil_div_u32(uint32_t num, uint32_t den) noexcept {
  return (den == 0u) ? 0u : ((num + den - 1u) / den);
}

[[nodiscard]] constexpr uint32_t round_up_u32(uint32_t val, uint32_t gran) noexcept {
  if (val == 0u || gran == 0u) {
    return val;
  }
  return ceil_div_u32(val, gran) * gran;
}

[[nodiscard]] constexpr uint32_t popcount_u32(uint32_t v) noexcept {
  uint32_t c = 0u;
  while (v != 0u) {
    v &= (v - 1u);
    ++c;
  }
  return c;
}

[[nodiscard]] constexpr uint32_t popcount_u64(uint64_t v) noexcept {
  uint32_t c = 0u;
  while (v != 0ull) {
    v &= (v - 1ull);
    ++c;
  }
  return c;
}

// ----------------------------------------------------------------------------
// 5. Strict Opt-In Flag Parser (Default-OFF, NO static getenv, NO atoi)
// ----------------------------------------------------------------------------
[[nodiscard]] inline bool parse_opt_in_bool(std::string_view raw) noexcept {
  while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.front()))) {
    raw.remove_prefix(1);
  }
  while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) {
    raw.remove_suffix(1);
  }
  if (raw.empty()) {
    return false;
  }
  if (raw == "1" || raw == "true" || raw == "TRUE" || raw == "True" ||
      raw == "on" || raw == "ON" || raw == "yes" || raw == "YES") {
    return true;
  }
  return false;
}

[[nodiscard]] inline uint32_t parse_opt_in_u32(std::string_view raw, uint32_t fallback) noexcept {
  while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.front()))) {
    raw.remove_prefix(1);
  }
  while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) {
    raw.remove_suffix(1);
  }
  if (raw.empty()) {
    return fallback;
  }
  uint32_t parsed = 0u;
  const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), parsed);
  if (ec != std::errc{} || ptr != raw.data() + raw.size()) {
    return fallback;
  }
  return parsed;
}

// Dynamic (non-cached) environment query; defaults to OFF (false).
// Never stores getenv result in a function-local or namespace static.
[[nodiscard]] inline PartitionConfig read_partition_config_from_env() noexcept {
  PartitionConfig cfg{};  // Default-OFF: enable_gpu_mcu=false, shared_wgp=false
  if (const char* en = std::getenv("STRATA_R24_GPU_MCU_ENABLE"); en != nullptr) {
    cfg.enable_gpu_mcu = parse_opt_in_bool(en);
  }
  if (const char* sh = std::getenv("STRATA_R24_GPU_MCU_SHARED_WGP"); sh != nullptr) {
    cfg.shared_wgp = parse_opt_in_bool(sh);
  }
  if (const char* ct = std::getenv("STRATA_R24_GPU_MCU_COOP_CTAS"); ct != nullptr) {
    cfg.required_coop_ctas = parse_opt_in_u32(ct, kStrictCoopCtaTarget);
  }
  return cfg;
}

// ----------------------------------------------------------------------------
// 6. WGP <-> AQL CU Mask Conversions & Strict Validators
// ----------------------------------------------------------------------------

// Verifies that every enabled WGP enables BOTH adjacent CUs (2*w and 2*w+1),
// and that no out-of-range bits (>= 60) are set.
[[nodiscard]] constexpr bool aql_cu_mask_is_wgp_paired(uint64_t cu_mask) noexcept {
  if ((cu_mask & ~kAllCuMask) != 0ull) {
    return false;
  }
  // Check adjacent bit pairs (even bit == odd bit) across all 30 WGPs.
  constexpr uint64_t kEvenCuBits = 0x0555555555555555ull;  // bits 0, 2, 4, ..., 58
  const uint64_t even_bits = cu_mask & kEvenCuBits;
  const uint64_t odd_bits_shifted = (cu_mask >> 1u) & kEvenCuBits;
  return even_bits == odd_bits_shifted;
}

[[nodiscard]] constexpr uint64_t wgp_mask_to_aql_cu_mask(uint32_t wgp_mask) noexcept {
  uint64_t cu_mask = 0ull;
  for (uint32_t w = 0u; w < kRequiredWgps; ++w) {
    if (((wgp_mask >> w) & 1u) != 0u) {
      cu_mask |= (uint64_t{0x3u} << (2u * w));
    }
  }
  return cu_mask;
}

[[nodiscard]] constexpr std::optional<uint32_t> aql_cu_mask_to_wgp_mask(uint64_t cu_mask) noexcept {
  if (!aql_cu_mask_is_wgp_paired(cu_mask)) {
    return std::nullopt;
  }
  uint32_t wgp_mask = 0u;
  for (uint32_t w = 0u; w < kRequiredWgps; ++w) {
    if (((cu_mask >> (2u * w)) & 1ull) != 0ull) {
      wgp_mask |= (1u << w);
    }
  }
  return wgp_mask;
}

[[nodiscard]] constexpr std::array<uint32_t, kAqlCuMaskWords> split_aql_cu_mask_u32(
    uint64_t cu_mask) noexcept {
  return {
      static_cast<uint32_t>(cu_mask & 0xFFFFFFFFull),
      static_cast<uint32_t>((cu_mask >> 32u) & 0xFFFFFFFFull),
  };
}

[[nodiscard]] constexpr uint64_t join_aql_cu_mask_u32(
    std::array<uint32_t, kAqlCuMaskWords> words) noexcept {
  return static_cast<uint64_t>(words[0]) | (static_cast<uint64_t>(words[1]) << 32u);
}

// Validates a candidate gfx1101 device property snapshot.
[[nodiscard]] inline ValidationStatus validate_gfx1101_device(const DeviceProps& props) noexcept {
  const std::string_view arch = props.arch_name_view();
  if (!arch.empty()) {
    if (arch.size() < 7u || arch.substr(0, 7) != "gfx1101") {
      return ValidationStatus::UnsupportedArch;
    }
  }
  if (props.wgp_count != kRequiredWgps) {
    return ValidationStatus::InvalidWgpCount;
  }
  if (props.cu_count != 0u && props.cu_count != kTotalCus) {
    return ValidationStatus::InvalidCuCount;
  }
  if (props.wave_size != kWaveSize) {
    return ValidationStatus::InvalidWaveSize;
  }
  if (props.lds_per_block_bytes != 0u && props.lds_per_block_bytes != kMaxCtaLdsBytes) {
    return ValidationStatus::InvalidLdsCapacity;
  }
  if (props.lds_per_wgp_bytes != 0u && props.lds_per_wgp_bytes != kWgpLdsBytes) {
    return ValidationStatus::InvalidLdsCapacity;
  }
  if (props.vgprs_per_simd != 0u && props.vgprs_per_simd != kVgprsPerSimd) {
    return ValidationStatus::InvalidVgprCapacity;
  }
  if (props.simds_per_wgp != 0u && props.simds_per_wgp != kSimdsPerWgp) {
    return ValidationStatus::InvalidVgprCapacity;
  }
  return ValidationStatus::Ok;
}

[[nodiscard]] inline DeviceProps make_canonical_gfx1101_props() noexcept {
  DeviceProps p{};
  p.wgp_count = kRequiredWgps;
  p.cu_count = kTotalCus;
  p.wave_size = kWaveSize;
  p.lds_per_block_bytes = kMaxCtaLdsBytes;
  p.lds_per_wgp_bytes = kWgpLdsBytes;
  p.vgprs_per_simd = kVgprsPerSimd;
  p.simds_per_wgp = kSimdsPerWgp;
  p.set_arch_name("gfx1101");
  return p;
}

// Builds and validates the two supported partition modes:
//   shared_wgp=false: Control = WGP 0 (CU 0..1), Worker = WGP 1..29 (CU 2..59)
//   shared_wgp=true:  Control = WGP 0 (CU 0..1), Worker = WGP 0..29 (CU 0..59)
[[nodiscard]] constexpr ValidationStatus validate_partition_masks(const PartitionMasks& m) noexcept {
  if (m.hip_control_wgp_mask == 0u || m.hip_worker_wgp_mask == 0u ||
      m.aql_control_cu_mask == 0ull || m.aql_worker_cu_mask == 0ull) {
    return ValidationStatus::EmptyMask;
  }
  if ((m.hip_control_wgp_mask & ~kAllWgpMask) != 0u ||
      (m.hip_worker_wgp_mask & ~kAllWgpMask) != 0u) {
    return ValidationStatus::OutOfRangeMaskBits;
  }
  if (!aql_cu_mask_is_wgp_paired(m.aql_control_cu_mask) ||
      !aql_cu_mask_is_wgp_paired(m.aql_worker_cu_mask)) {
    return ValidationStatus::UnpairedAqlCuMask;
  }
  if (wgp_mask_to_aql_cu_mask(m.hip_control_wgp_mask) != m.aql_control_cu_mask ||
      wgp_mask_to_aql_cu_mask(m.hip_worker_wgp_mask) != m.aql_worker_cu_mask) {
    return ValidationStatus::ReadbackMismatch;
  }

  if (!m.shared_wgp) {
    // Exclusive 1-WGP isolation: strict disjointness (control & worker == 0)
    if ((m.hip_control_wgp_mask & m.hip_worker_wgp_mask) != 0u ||
        (m.aql_control_cu_mask & m.aql_worker_cu_mask) != 0ull) {
      return ValidationStatus::DisjointnessViolation;
    }
  } else {
    // Shared WGP 0: strict inclusion ((control & worker) == control)
    if ((m.hip_control_wgp_mask & m.hip_worker_wgp_mask) != m.hip_control_wgp_mask ||
        (m.aql_control_cu_mask & m.aql_worker_cu_mask) != m.aql_control_cu_mask) {
      return ValidationStatus::InclusionViolation;
    }
  }
  return ValidationStatus::Ok;
}

[[nodiscard]] constexpr PartitionMasks build_partition_masks(bool shared_wgp) noexcept {
  PartitionMasks m{};
  m.shared_wgp = shared_wgp;
  m.hip_control_wgp_mask = kControlWgpMask;
  m.aql_control_cu_mask = kControlCuMask;
  m.control_wgp_count = 1u;

  if (!shared_wgp) {
    m.hip_worker_wgp_mask = kExclusiveWorkerWgpMask;
    m.aql_worker_cu_mask = kExclusiveWorkerCuMask;
    m.worker_wgp_count = kRequiredWgps - 1u;  // 29 WGPs (58 CUs)
  } else {
    m.hip_worker_wgp_mask = kSharedWorkerWgpMask;
    m.aql_worker_cu_mask = kSharedWorkerCuMask;
    m.worker_wgp_count = kRequiredWgps;       // 30 WGPs (60 CUs)
  }
  return m;
}

// HIP CU mask readback verification (exact match + zero extra words)
[[nodiscard]] inline CuMaskReadbackResult verify_hip_cu_mask_readback(
    uint32_t requested_wgp_mask,
    std::span<const uint32_t> readback_words) noexcept {
  CuMaskReadbackResult res{};
  res.requested_wgp_mask = requested_wgp_mask;

  if ((requested_wgp_mask & ~kAllWgpMask) != 0u) {
    res.status = ValidationStatus::OutOfRangeMaskBits;
    return res;
  }
  if (readback_words.empty()) {
    res.status = ValidationStatus::ReadbackMismatch;
    return res;
  }

  res.readback_wgp_mask = readback_words[0];
  uint32_t extra = 0u;
  for (std::size_t i = 1; i < readback_words.size(); ++i) {
    extra |= readback_words[i];
  }
  res.extra_words_or = extra;

  if (res.readback_wgp_mask != requested_wgp_mask || extra != 0u) {
    res.status = ValidationStatus::ReadbackMismatch;
    return res;
  }
  res.status = ValidationStatus::Ok;
  return res;
}

// ----------------------------------------------------------------------------
// 7. Conservative Shared-WGP Deadlock-Free Occupancy Gate
// ----------------------------------------------------------------------------
[[nodiscard]] constexpr KernelResourceSpec default_control_kernel_spec() noexcept {
  KernelResourceSpec ctrl{};
  ctrl.threads_per_block = kWaveSize;           // 1 Wave32 control loop
  ctrl.vgprs_per_thread = 48u;                  // 2x granularity (48 VGPRs)
  ctrl.lds_bytes_per_block = 4096u;             // 4 KiB command/mailbox scratch
  return ctrl;
}

[[nodiscard]] constexpr SharedWgpCapacityReport compute_shared_wgp_capacity(
    const KernelResourceSpec& worker_spec,
    const KernelResourceSpec& control_spec = default_control_kernel_spec(),
    WorkloadClass workload = WorkloadClass::BatchDecode,
    uint32_t required_coop_ctas = kStrictCoopCtaTarget) noexcept {
  SharedWgpCapacityReport rep{};
  rep.required_coop_ctas = required_coop_ctas;

  // Validate basic thread counts
  if (worker_spec.threads_per_block == 0u || worker_spec.threads_per_block > kMaxThreadsPerBlock ||
      control_spec.threads_per_block == 0u || control_spec.threads_per_block > kMaxThreadsPerBlock) {
    rep.status = ValidationStatus::InvalidKernelSpec;
    rep.decision = FallbackDecision::RefuseLaunch;
    return rep;
  }

  // Enforce RDNA3 64 KiB per-CTA LDS cap before rounding
  if (worker_spec.lds_bytes_per_block > kMaxCtaLdsBytes ||
      control_spec.lds_bytes_per_block > kMaxCtaLdsBytes) {
    rep.cta_lds_cap_ok = false;
    rep.wgp_lds_cap_ok = false;
    rep.status = ValidationStatus::CtaLdsCapExceeded;
    rep.decision = FallbackDecision::RefuseLaunch;
    return rep;
  }

  const uint32_t worker_lds_alloc = round_up_u32(worker_spec.lds_bytes_per_block, kLdsAllocGranularity);
  const uint32_t control_lds_alloc = round_up_u32(control_spec.lds_bytes_per_block, kLdsAllocGranularity);
  rep.worker_lds_alloc_bytes = worker_lds_alloc;
  rep.control_lds_alloc_bytes = control_lds_alloc;

  // Post-rounding cap check
  if (worker_lds_alloc > kMaxCtaLdsBytes || control_lds_alloc > kMaxCtaLdsBytes) {
    rep.cta_lds_cap_ok = false;
    rep.wgp_lds_cap_ok = false;
    rep.status = ValidationStatus::CtaLdsCapExceeded;
    rep.decision = FallbackDecision::RefuseLaunch;
    return rep;
  }
  rep.cta_lds_cap_ok = true;

  // Wave & VGPR allocation (granularity 24 on gfx1101)
  const uint32_t worker_waves = ceil_div_u32(worker_spec.threads_per_block, kWaveSize);
  const uint32_t control_waves = ceil_div_u32(control_spec.threads_per_block, kWaveSize);

  const uint32_t worker_vgpr_req = (worker_spec.vgprs_per_thread == 0u) ? kVgprAllocGranularity : worker_spec.vgprs_per_thread;
  const uint32_t control_vgpr_req = (control_spec.vgprs_per_thread == 0u) ? kVgprAllocGranularity : control_spec.vgprs_per_thread;

  const uint32_t worker_vgprs_alloc = round_up_u32(worker_vgpr_req, kVgprAllocGranularity);
  const uint32_t control_vgprs_alloc = round_up_u32(control_vgpr_req, kVgprAllocGranularity);

  if (worker_vgprs_alloc > kVgprsPerSimd || control_vgprs_alloc > kVgprsPerSimd) {
    rep.status = ValidationStatus::InvalidKernelSpec;
    rep.decision = FallbackDecision::RefuseLaunch;
    return rep;
  }

  // --- Exclusive WGP (WGPs 1..29) capacity ---
  const uint32_t excl_vgpr_waves_per_simd = std::min(kMaxWavesPerSimd, kVgprsPerSimd / worker_vgprs_alloc);
  const uint32_t excl_wgp_wave_slots = kSimdsPerWgp * excl_vgpr_waves_per_simd;
  const uint32_t excl_blocks_by_waves = excl_wgp_wave_slots / worker_waves;
  const uint32_t excl_blocks_by_lds =
      (worker_lds_alloc == 0u) ? kMaxCtasPerWgp : (kWgpLdsBytes / worker_lds_alloc);

  const uint32_t exclusive_blocks = std::min({excl_blocks_by_waves, excl_blocks_by_lds, kMaxCtasPerWgp});
  rep.exclusive_blocks_per_wgp = exclusive_blocks;
  rep.total_exclusive_capacity = (kRequiredWgps - 1u) * exclusive_blocks;

  if (exclusive_blocks == 0u) {
    rep.wgp_lds_cap_ok = (control_lds_alloc <= kWgpLdsBytes);
    rep.status = ValidationStatus::InvalidKernelSpec;
    rep.decision = FallbackDecision::RefuseLaunch;
    return rep;
  }

  // --- Shared WGP 0 capacity (conservative deadlock-free reservation) ---
  // Conservatively reserve the control CTA's worst-case per-SIMD wave and VGPR
  // footprint on EVERY SIMD of WGP 0 so no wave-placement skew can stall/deadlock.
  const uint32_t ctrl_waves_per_simd = ceil_div_u32(control_waves, kSimdsPerWgp);
  const uint32_t ctrl_vgprs_per_simd = ctrl_waves_per_simd * control_vgprs_alloc;

  uint32_t shared_blocks = 0u;
  if (ctrl_waves_per_simd < kMaxWavesPerSimd &&
      ctrl_vgprs_per_simd < kVgprsPerSimd &&
      control_lds_alloc <= kWgpLdsBytes) {
    const uint32_t rem_wave_slots_per_simd = kMaxWavesPerSimd - ctrl_waves_per_simd;
    const uint32_t rem_vgprs_per_simd = kVgprsPerSimd - ctrl_vgprs_per_simd;
    const uint32_t shared_vgpr_waves_per_simd =
        std::min(rem_wave_slots_per_simd, rem_vgprs_per_simd / worker_vgprs_alloc);
    const uint32_t shared_wgp0_wave_slots = kSimdsPerWgp * shared_vgpr_waves_per_simd;
    const uint32_t shared_blocks_by_waves = shared_wgp0_wave_slots / worker_waves;

    const uint32_t rem_lds_wgp0 = kWgpLdsBytes - control_lds_alloc;
    const uint32_t shared_blocks_by_lds =
        (worker_lds_alloc == 0u) ? (kMaxCtasPerWgp - 1u) : (rem_lds_wgp0 / worker_lds_alloc);

    shared_blocks = std::min({shared_blocks_by_waves, shared_blocks_by_lds, kMaxCtasPerWgp - 1u});
  }

  rep.shared_blocks_wgp0 = shared_blocks;
  rep.wgp0_total_lds_bytes = control_lds_alloc + shared_blocks * worker_lds_alloc;
  rep.wgp_lds_cap_ok = (rep.wgp0_total_lds_bytes <= kWgpLdsBytes);
  rep.total_coop_capacity = (kRequiredWgps - 1u) * exclusive_blocks + shared_blocks;

  if (!rep.wgp_lds_cap_ok) {
    rep.status = ValidationStatus::WgpLdsCapExceeded;
    rep.decision = FallbackDecision::RefuseLaunch;
    return rep;
  }

  // Automatic fallback / refusal policy
  if (workload == WorkloadClass::StrictCoop120) {
    if (rep.total_coop_capacity >= required_coop_ctas && shared_blocks > 0u) {
      rep.status = ValidationStatus::Ok;
      rep.decision = FallbackDecision::UseSharedWgp0;
    } else if (rep.total_exclusive_capacity >= required_coop_ctas) {
      rep.status = ValidationStatus::Ok;
      rep.decision = FallbackDecision::FallbackToExclusive29Wgp;
    } else {
      rep.status = ValidationStatus::InsufficientCoopCapacity;
      rep.decision = FallbackDecision::RefuseLaunch;
    }
  } else {
    // BatchDecode: prefer shared WGP 0 only when WGP 0 can safely host >= 1 worker CTA;
    // otherwise automatically fall back to exclusive 29 WGP isolation.
    if (shared_blocks > 0u) {
      rep.status = ValidationStatus::Ok;
      rep.decision = FallbackDecision::UseSharedWgp0;
    } else {
      rep.status = ValidationStatus::Ok;
      rep.decision = FallbackDecision::FallbackToExclusive29Wgp;
    }
  }

  return rep;
}

// ----------------------------------------------------------------------------
// 8. End-to-End Planner (CPU-Testable)
// ----------------------------------------------------------------------------
[[nodiscard]] inline PartitionRuntimeState plan_partition(
    const DeviceProps& device,
    const PartitionConfig& config,
    const KernelResourceSpec& worker_spec,
    const KernelResourceSpec& control_spec = default_control_kernel_spec()) noexcept {
  PartitionRuntimeState state{};
  state.config = config;

  if (!config.enable_gpu_mcu) {
    state.status = ValidationStatus::DisabledByDefault;
    return state;
  }

  const ValidationStatus dev_status = validate_gfx1101_device(device);
  if (dev_status != ValidationStatus::Ok) {
    state.status = dev_status;
    return state;
  }

  state.capacity = compute_shared_wgp_capacity(
      worker_spec, control_spec, config.workload, config.required_coop_ctas);

  if (!config.shared_wgp) {
    // Caller requested Exclusive 1-WGP isolation explicitly.
    if (state.capacity.exclusive_blocks_per_wgp == 0u) {
      state.status = state.capacity.status;
      state.capacity.decision = FallbackDecision::RefuseLaunch;
      return state;
    }
    if (config.workload == WorkloadClass::StrictCoop120 &&
        state.capacity.total_exclusive_capacity < config.required_coop_ctas) {
      state.status = ValidationStatus::InsufficientCoopCapacity;
      state.capacity.decision = FallbackDecision::RefuseLaunch;
      return state;
    }
    state.capacity.decision = FallbackDecision::UseExclusive29Wgp;
    state.masks = build_partition_masks(false);
    state.status = validate_partition_masks(state.masks);
    return state;
  }

  // Caller requested Shared WGP 0.
  if (state.capacity.decision == FallbackDecision::RefuseLaunch) {
    state.status = state.capacity.status;
    return state;
  }

  const bool effective_shared = (state.capacity.decision == FallbackDecision::UseSharedWgp0);
  state.masks = build_partition_masks(effective_shared);
  state.status = validate_partition_masks(state.masks);
  return state;
}

// ----------------------------------------------------------------------------
// 9. HIP & HSA Runtime Hooks (__HIPCC__ real path + CPU-testable mock adapter)
// ----------------------------------------------------------------------------
template <typename Backend>
[[nodiscard]] inline ValidationStatus create_and_verify_stream_with_backend(
    Backend& backend,
    uint32_t requested_wgp_mask,
    typename Backend::StreamHandle* out_stream,
    CuMaskReadbackResult* out_readback = nullptr) noexcept {
  if (out_stream == nullptr) {
    return ValidationStatus::BackendApiError;
  }
  if (requested_wgp_mask == 0u) {
    return ValidationStatus::EmptyMask;
  }
  if ((requested_wgp_mask & ~kAllWgpMask) != 0u) {
    return ValidationStatus::OutOfRangeMaskBits;
  }

  std::array<uint32_t, kHipWgpMaskWords> req_words = {requested_wgp_mask};
  if (!backend.create_stream_with_cu_mask(out_stream, kHipWgpMaskWords, req_words.data())) {
    return ValidationStatus::BackendApiError;
  }

  std::array<uint32_t, kHipWgpMaskWords> readback_words = {0u};
  if (!backend.get_stream_cu_mask(*out_stream, kHipWgpMaskWords, readback_words.data())) {
    backend.destroy_stream(*out_stream);
    return ValidationStatus::BackendApiError;
  }

  const CuMaskReadbackResult rb = verify_hip_cu_mask_readback(requested_wgp_mask, readback_words);
  if (out_readback != nullptr) {
    *out_readback = rb;
  }
  if (rb.status != ValidationStatus::Ok) {
    backend.destroy_stream(*out_stream);
    return rb.status;
  }
  return ValidationStatus::Ok;
}

template <typename Backend>
[[nodiscard]] inline ValidationStatus apply_aql_cu_mask_with_backend(
    Backend& backend,
    typename Backend::QueueHandle queue,
    uint64_t aql_cu_mask) noexcept {
  if (aql_cu_mask == 0ull) {
    return ValidationStatus::EmptyMask;
  }
  if (!aql_cu_mask_is_wgp_paired(aql_cu_mask)) {
    return ValidationStatus::UnpairedAqlCuMask;
  }
  const auto words = split_aql_cu_mask_u32(aql_cu_mask);
  if (!backend.set_queue_cu_mask(queue, kAqlCuMaskWords, words.data())) {
    return ValidationStatus::BackendApiError;
  }
  return ValidationStatus::Ok;
}

#ifdef __HIPCC__

struct alignas(16) HipRuntimeBackend {
  using StreamHandle = hipStream_t;
#if STRATA_R24_HAS_HSA_EXT_AMD
  using QueueHandle = hsa_queue_t*;
#else
  using QueueHandle = void*;
#endif

  [[nodiscard]] bool create_stream_with_cu_mask(
      StreamHandle* stream, uint32_t cu_mask_size, const uint32_t* cu_mask) const noexcept {
    return hipExtStreamCreateWithCUMask(stream, cu_mask_size, cu_mask) == hipSuccess;
  }

  [[nodiscard]] bool get_stream_cu_mask(
      StreamHandle stream, uint32_t cu_mask_size, uint32_t* cu_mask) const noexcept {
    return hipExtStreamGetCUMask(stream, cu_mask_size, cu_mask) == hipSuccess;
  }

  void destroy_stream(StreamHandle stream) const noexcept {
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  [[nodiscard]] bool set_queue_cu_mask(
      QueueHandle queue, uint32_t num_cu_mask_count, const uint32_t* cu_mask) const noexcept {
#if STRATA_R24_HAS_HSA_EXT_AMD
    if (queue == nullptr) {
      return false;
    }
    return hsa_amd_queue_cu_set_mask(queue, num_cu_mask_count, cu_mask) == HSA_STATUS_SUCCESS;
#else
    (void)queue;
    (void)num_cu_mask_count;
    (void)cu_mask;
    return false;
#endif
  }
};

[[nodiscard]] inline ValidationStatus query_hip_device_props(
    int device_id, DeviceProps* out_props) noexcept {
  if (out_props == nullptr) {
    return ValidationStatus::BackendApiError;
  }
  hipDeviceProp_t raw{};
  if (hipGetDeviceProperties(&raw, device_id) != hipSuccess) {
    return ValidationStatus::BackendApiError;
  }
  DeviceProps p{};
  p.wgp_count = static_cast<uint32_t>(raw.multiProcessorCount);
  p.cu_count = p.wgp_count * kCusPerWgp;
  p.wave_size = static_cast<uint32_t>(raw.warpSize);
  p.lds_per_block_bytes = static_cast<uint32_t>(raw.sharedMemPerBlock);
  p.lds_per_wgp_bytes = kWgpLdsBytes;
  p.vgprs_per_simd = kVgprsPerSimd;
  p.simds_per_wgp = kSimdsPerWgp;
  p.set_arch_name(raw.gcnArchName);
  *out_props = p;
  return validate_gfx1101_device(p);
}

#endif  // __HIPCC__

}  // namespace strata::r24::gpu_mcu

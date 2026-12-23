#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Unified RX 7800 XT (gfx1101) 64 MiB MALL Residency,
// WDDM Anti-Sawtooth VRAM Pacing & Thermal Sustain Runtime Guard
//
// Directly reuses Strata common/core guards without modifying engine/include/strata/:
//   - strata/common/rx7800xt_env_guard.hpp
//   - strata/common/rx7800xt_os_mem_guard.hpp
//   - strata/common/rx7800xt_kv_tiered_pager.hpp
//   - strata/common/rdna3_wave32_primitives.hpp
//   - strata/core/wddm_anti_sawtooth.hpp
//   - strata/core/thermal_sustain_governor.hpp
//
// Exact 64 MiB (67,108,864 B) Infinity Cache working-set budget:
//   [0] ControlVectorPinned :  1.50 MiB (refusal-direction 1.36 MB, always hot)
//   [1] ActiveLoraPingPong  :  8.00 MiB (2 x 4.00 MiB ping-pong layer prefetch)
//   [2] GlobalKvSinkPinned  :  4.50 MiB (Global KV attention-sink pages)
//   [3] SwaKvHotWindow      : 40.00 MiB (SWA 2048-tok hot window ring)
//   [4] DFlash2Scratch      :  8.00 MiB (DFlash-2 draft/verify active scratch)
//   [5] SafetyGuardband     :  2.00 MiB (hardware/driver guardband)
//   Total                   = 64.00 MiB (67,108,864 B exact, 256-B aligned)
// ============================================================================

#include "glimmer_config.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/common/rx7800xt_kv_tiered_pager.hpp"
#include "strata/common/rx7800xt_os_mem_guard.hpp"
#include "strata/core/thermal_sustain_governor.hpp"
#include "strata/core/wddm_anti_sawtooth.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace strata::glimmer::guard {

struct TargetSwaLayout {
  uint32_t batched;
  uint32_t ar;
};

// Retain the historical output baseline until old-target divergence is adjudicated.
[[nodiscard]] constexpr TargetSwaLayout target_swa_layout(uint32_t window, bool bulk) noexcept {
  if (!bulk) return {window + DFlash2Config::kBlockSize, window};
  const auto capacity = GlimmerConfig::target_swa_capacity(window);
  return {capacity, capacity};
}

// All quantities are bytes. Charge the full scratch estimate, even on reuse.
[[nodiscard]] constexpr bool can_keep_draft(uint64_t total, uint64_t free, uint64_t cap,
                                            uint64_t reserve, uint64_t scratch) noexcept {
  if (!total || free > total || scratch > free) return false;
  const uint64_t remaining = free - scratch;
  return remaining >= reserve && total - remaining <= cap;
}

inline constexpr uint64_t kMallTotalBytes =
    strata::common::Gfx1101HardwareSpec::kMallBytes;  // 64 MiB = 67,108,864 B
inline constexpr uint64_t kMallCacheLineBytes = 256ULL;
inline constexpr uint64_t kMinSafetyGuardbandBytes = 2ULL * strata::common::kMiB;

inline constexpr double kVramBandwidthGBs = 624.0;
inline constexpr double kMallBandwidthGBs = 2700.0;

inline constexpr uint64_t kRefusalControlVecDecBytes = 1360000ULL;  // 1.36 MB
inline constexpr uint64_t kRefusalControlVecBinBytes = 1426064ULL;  // 1.36 MiB
inline constexpr uint64_t kLoraSlotBytes = 4ULL * strata::common::kMiB;

// Exact 64 MiB partition constants
inline constexpr uint64_t kBudgetControlVecBytes = 1572864ULL;    //  1.50 MiB
inline constexpr uint64_t kBudgetLoraPingPongBytes = 8388608ULL;  //  8.00 MiB (2 x 4 MiB)
inline constexpr uint64_t kBudgetGlobalSinkBytes = 4718592ULL;    //  4.50 MiB
inline constexpr uint64_t kBudgetSwaWindowBytes = 41943040ULL;    // 40.00 MiB
inline constexpr uint64_t kBudgetDFlash2Bytes = 8388608ULL;       //  8.00 MiB
inline constexpr uint64_t kBudgetGuardbandBytes = 2097152ULL;     //  2.00 MiB

static_assert(kBudgetControlVecBytes + kBudgetLoraPingPongBytes +
                  kBudgetGlobalSinkBytes + kBudgetSwaWindowBytes +
                  kBudgetDFlash2Bytes + kBudgetGuardbandBytes ==
              kMallTotalBytes);

// Cross-header WDDM & thermal invariants
static_assert(static_cast<uint64_t>(strata::core::kWddmAntiSawtoothDefaultReserveMib) ==
                  strata::common::kWddmDefaultReserveMib,
              "WDDM anti-sawtooth default reserve (768 MiB) must match across core/common");
static_assert(strata::core::kWddmAntiSawtoothMinReserveMib > 0 &&
                  strata::core::kWddmAntiSawtoothDefaultReserveMib >=
                      strata::core::kWddmAntiSawtoothMinReserveMib &&
                  strata::core::kWddmAntiSawtoothDefaultReserveMib <=
                      strata::core::kWddmAntiSawtoothMaxReserveMib,
              "WDDM anti-sawtooth reserve bounds must be monotonic");
static_assert(strata::common::kWddmDefaultCeilingMib > strata::common::kWddmDefaultReserveMib,
              "WDDM VRAM ceiling must exceed default anti-sawtooth reserve");
static_assert(strata::common::kLinuxRocmVramCapMib > strata::common::kWddmDefaultCeilingMib,
              "Linux ROCm VRAM cap (15.50 GiB) must remain > WDDM cap (14.50 GiB)");
static_assert(STRATA_KV_FP8 == 0 && STRATA_HC_Q8 == 0,
              "Strata hard invariants STRATA_KV_FP8=0 and STRATA_HC_Q8=0 must hold");
static_assert(static_cast<uint8_t>(strata::core::ThermalBand::Nominal) <
                  static_cast<uint8_t>(strata::core::ThermalBand::WarmPreThrottle) &&
              static_cast<uint8_t>(strata::core::ThermalBand::WarmPreThrottle) <
                  static_cast<uint8_t>(strata::core::ThermalBand::HotSustainedCap) &&
              static_cast<uint8_t>(strata::core::ThermalBand::HotSustainedCap) <
                  static_cast<uint8_t>(strata::core::ThermalBand::EmergencyProtect),
              "ThermalBand enum ordering must be strictly monotonic");

[[nodiscard]] constexpr uint64_t align_up_256(uint64_t bytes) noexcept {
  const uint64_t rem = bytes % kMallCacheLineBytes;
  if (rem == 0ULL) return bytes;
  const uint64_t add = kMallCacheLineBytes - rem;
  if (bytes > std::numeric_limits<uint64_t>::max() - add) {
    return (std::numeric_limits<uint64_t>::max() / kMallCacheLineBytes) *
           kMallCacheLineBytes;
  }
  return bytes + add;
}

[[nodiscard]] constexpr uint64_t align_down_256(uint64_t bytes) noexcept {
  return (bytes / kMallCacheLineBytes) * kMallCacheLineBytes;
}

[[nodiscard]] constexpr bool is_aligned_256(uint64_t bytes) noexcept {
  return (bytes % kMallCacheLineBytes) == 0ULL;
}

// Opt-in Glimmer env flags (strict exact-"1" default-OFF via rx7800xt_env_guard.hpp)
namespace env_aliases {
inline constexpr std::array<const char*, 2> kGlimmerMallGuard = {
    "STRATA_GLIMMER_MALL_GUARD",
    "STRATA_RX7800XT_NT_MALL",
};
inline constexpr std::array<const char*, 2> kGlimmerLoraPrefetch = {
    "STRATA_GLIMMER_LORA_PREFETCH",
    "STRATA_RX7800XT_DUAL_STREAM",
};
inline constexpr std::array<const char*, 1> kGlimmerControlVecPin = {
    "STRATA_GLIMMER_CV_PIN",
};
inline constexpr std::array<const char*, 1> kGlimmerDFlash2Scratch = {
    "STRATA_GLIMMER_DFLASH2_SCRATCH",
};
inline constexpr std::array<const char*, 1> kGlimmerWddmAntiSawtooth = {
    "STRATA_WDDM_ANTI_SAWTOOTH",
};
inline constexpr std::array<const char*, 1> kGlimmerThermalSustainGov = {
    "STRATA_THERMAL_SUSTAIN_GOV",
};
}  // namespace env_aliases

struct GlimmerEnvFlags {
  strata::common::Rx7800XtEnvFlags base{};
  bool mall_guard = false;
  bool lora_prefetch = false;
  bool control_vec_pin = false;
  bool dflash2_scratch = false;
  bool wddm_anti_sawtooth = false;
  bool thermal_sustain_gov = false;

  [[nodiscard]] constexpr bool any_glimmer_enabled() const noexcept {
    return mall_guard || lora_prefetch || control_vec_pin || dflash2_scratch ||
           wddm_anti_sawtooth || thermal_sustain_gov;
  }
};

[[nodiscard]] inline GlimmerEnvFlags parse_glimmer_env_flags(
    strata::common::EnvLookupFn lookup = strata::common::default_env_lookup) noexcept {
  GlimmerEnvFlags f{};
  f.base = strata::common::parse_rx7800xt_env_flags(lookup);
  f.mall_guard = strata::common::eval_opt_in_alias_chain(env_aliases::kGlimmerMallGuard, lookup);
  f.lora_prefetch = strata::common::eval_opt_in_alias_chain(env_aliases::kGlimmerLoraPrefetch, lookup);
  f.control_vec_pin = strata::common::eval_opt_in_alias_chain(env_aliases::kGlimmerControlVecPin, lookup);
  f.dflash2_scratch = strata::common::eval_opt_in_alias_chain(env_aliases::kGlimmerDFlash2Scratch, lookup);
  f.wddm_anti_sawtooth =
      strata::common::eval_opt_in_alias_chain(env_aliases::kGlimmerWddmAntiSawtooth, lookup);
  f.thermal_sustain_gov =
      strata::common::eval_opt_in_alias_chain(env_aliases::kGlimmerThermalSustainGov, lookup);
  return f;
}

enum class GlimmerMallRegion : uint8_t {
  kControlVectorPinned = 0,
  kActiveLoraPingPong = 1,
  kGlobalKvSinkPinned = 2,
  kSwaKvHotWindow = 3,
  kDFlash2Scratch = 4,
  kSafetyGuardband = 5,
  kCount = 6,
};

struct MallRegionLayout {
  GlimmerMallRegion kind = GlimmerMallRegion::kControlVectorPinned;
  uint64_t offset_b = 0ULL;
  uint64_t capacity_b = 0ULL;
  uint64_t used_b = 0ULL;
  bool evictable = false;
};

struct GlimmerMallConfig {
  uint64_t total_mall_b = kMallTotalBytes;
  uint64_t control_vec_b = kBudgetControlVecBytes;
  uint64_t lora_slot_b = kLoraSlotBytes;
  uint64_t global_sink_b = kBudgetGlobalSinkBytes;
  uint64_t dflash2_b = kBudgetDFlash2Bytes;
  uint64_t guardband_b = kBudgetGuardbandBytes;
};

struct BandwidthEstimate {
  double hit_rate = 0.0;
  double effective_gbs = kVramBandwidthGBs;
  double boost_x = 1.0;
};

// Host-planner-owned (single-threaded) 64 MiB Infinity Cache partition manager.
class GlimmerMall64MiBManager {
 public:
  constexpr explicit GlimmerMall64MiBManager(GlimmerMallConfig cfg = {}) noexcept {
    configure(cfg);
  }

  constexpr void configure(const GlimmerMallConfig& cfg) noexcept {
    const uint64_t total = std::max(
        kMinSafetyGuardbandBytes,
        align_down_256(std::min(cfg.total_mall_b, kMallTotalBytes)));

    uint64_t rem = total;
    const auto take = [&](uint64_t req) constexpr noexcept {
      const uint64_t aligned = align_up_256(req);
      const uint64_t grant = std::min(aligned, rem);
      rem -= grant;
      return grant;
    };

    const uint64_t guard = take(std::max(cfg.guardband_b, kMinSafetyGuardbandBytes));
    const uint64_t cv = take(cfg.control_vec_b);
    const uint64_t lora_req =
        (cfg.lora_slot_b > kMallTotalBytes / 2ULL) ? kMallTotalBytes : (cfg.lora_slot_b * 2ULL);
    const uint64_t raw_lora = take(lora_req);
    const uint64_t lora_slot = align_down_256(raw_lora / 2ULL);
    const uint64_t lora = lora_slot * 2ULL;
    rem += (raw_lora - lora);
    const uint64_t sink = take(cfg.global_sink_b);
    const uint64_t df2 = take(cfg.dflash2_b);
    const uint64_t swa = align_down_256(rem);

    uint64_t off = 0ULL;
    const auto set_r = [&](GlimmerMallRegion k, uint64_t cap, uint64_t used, bool evict) constexpr noexcept {
      regions_[static_cast<std::size_t>(k)] = MallRegionLayout{k, off, cap, used, evict};
      off += cap;
    };

    set_r(GlimmerMallRegion::kControlVectorPinned, cv, 0ULL, false);
    set_r(GlimmerMallRegion::kActiveLoraPingPong, lora, 0ULL, false);
    set_r(GlimmerMallRegion::kGlobalKvSinkPinned, sink, 0ULL, false);
    set_r(GlimmerMallRegion::kSwaKvHotWindow, swa, 0ULL, true);
    set_r(GlimmerMallRegion::kDFlash2Scratch, df2, 0ULL, true);
    set_r(GlimmerMallRegion::kSafetyGuardband, guard, guard, false);

    lora_slot_bytes_ = lora_slot;
    lora_layer_in_slot_ = {-1, -1};
    active_lora_slot_ = 0U;
  }

  [[nodiscard]] bool pin_control_vector(uint64_t raw_bytes) noexcept {
    const uint64_t aligned = align_up_256(raw_bytes);
    if (aligned > regions_[0].capacity_b) return false;
    regions_[0].used_b = aligned;
    return true;
  }

  [[nodiscard]] uint64_t prefetch_lora_layer(uint32_t layer_id, uint64_t matrix_bytes) noexcept {
    if (layer_id >= GlimmerConfig::kNumLayers) return std::numeric_limits<uint64_t>::max();
    const uint64_t aligned = align_up_256(matrix_bytes);
    if (aligned > lora_slot_bytes_) return std::numeric_limits<uint64_t>::max();

    for (uint8_t s = 0; s < 2U; ++s) {
      if (lora_layer_in_slot_[s] == static_cast<int32_t>(layer_id)) {
        return regions_[1].offset_b + static_cast<uint64_t>(s) * lora_slot_bytes_;
      }
    }
    const uint8_t dst = static_cast<uint8_t>(active_lora_slot_ ^ 1U);
    lora_layer_in_slot_[dst] = static_cast<int32_t>(layer_id);
    const uint64_t active_slots =
        static_cast<uint64_t>((lora_layer_in_slot_[0] >= 0 ? 1 : 0) +
                              (lora_layer_in_slot_[1] >= 0 ? 1 : 0));
    regions_[1].used_b = std::min(regions_[1].capacity_b, active_slots * lora_slot_bytes_);
    return regions_[1].offset_b + static_cast<uint64_t>(dst) * lora_slot_bytes_;
  }

  [[nodiscard]] bool advance_active_lora_layer(uint32_t layer_id) noexcept {
    for (uint8_t s = 0; s < 2U; ++s) {
      if (lora_layer_in_slot_[s] == static_cast<int32_t>(layer_id)) {
        active_lora_slot_ = s;
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool set_global_sink_used(uint64_t bytes) noexcept {
    const uint64_t aligned = align_up_256(bytes);
    if (aligned > regions_[2].capacity_b) return false;
    regions_[2].used_b = aligned;
    return true;
  }

  [[nodiscard]] bool set_swa_window_used(uint64_t bytes) noexcept {
    const uint64_t aligned = align_up_256(bytes);
    if (aligned > regions_[3].capacity_b) return false;
    regions_[3].used_b = aligned;
    return true;
  }

  [[nodiscard]] bool reserve_dflash2_scratch(uint64_t bytes) noexcept {
    const uint64_t aligned = align_up_256(bytes);
    if (aligned > regions_[4].capacity_b) return false;
    regions_[4].used_b = aligned;
    return true;
  }

  [[nodiscard]] constexpr const MallRegionLayout& region(GlimmerMallRegion k) const noexcept {
    return regions_[static_cast<std::size_t>(k)];
  }

  [[nodiscard]] constexpr bool verify_invariants() const noexcept {
    if (regions_[5].capacity_b < kMinSafetyGuardbandBytes) return false;
    if (regions_[5].used_b < kMinSafetyGuardbandBytes) return false;
    uint64_t off = 0ULL;
    uint64_t used_sum = 0ULL;
    for (const auto& r : regions_) {
      if (!is_aligned_256(r.offset_b) || !is_aligned_256(r.capacity_b)) return false;
      if (r.offset_b != off || r.used_b > r.capacity_b) return false;
      if (r.capacity_b > kMallTotalBytes - off) return false;
      if (r.used_b > kMallTotalBytes - used_sum) return false;
      off += r.capacity_b;
      used_sum += r.used_b;
    }
    return off <= kMallTotalBytes && used_sum <= kMallTotalBytes;
  }

  [[nodiscard]] static BandwidthEstimate estimate_bw_boost(double hit_rate) noexcept {
    const double h = std::isfinite(hit_rate) ? std::clamp(hit_rate, 0.0, 1.0) : 0.0;
    const double inv = (h / kMallBandwidthGBs) + ((1.0 - h) / kVramBandwidthGBs);
    const double eff = (inv > 0.0) ? (1.0 / inv) : kVramBandwidthGBs;
    return BandwidthEstimate{h, eff, eff / kVramBandwidthGBs};
  }

 private:
  std::array<MallRegionLayout, static_cast<std::size_t>(GlimmerMallRegion::kCount)> regions_{};
  uint64_t lora_slot_bytes_ = kLoraSlotBytes;
  std::array<int32_t, 2> lora_layer_in_slot_{-1, -1};
  uint8_t active_lora_slot_ = 0U;
};

// ---------------------------------------------------------------------------
// Unified WDDM Anti-Sawtooth VRAM Pacer + Thermal Sustain Governor
// - Strictly gates WDDM VRAM pacing to (PlatformKind::Win11Wddm && env.wddm_anti_sawtooth)
//   so Linux ROCm headless/desktop modes incur zero pacing interference.
// - ThermalSustainGovernor (RX 7800 XT + Ryzen 7 9700X single-GPU config) works
//   identically on Linux ROCm and Windows 11 when STRATA_THERMAL_SUSTAIN_GOV=1.
// ---------------------------------------------------------------------------
struct GlimmerPacingDecision {
  bool wddm_pacing_active = false;
  bool allow_vram_alloc = true;
  bool suppress_regrow = false;
  bool disable_hip_graph = false;
  uint64_t effective_reserve_mib = 0ULL;
  uint64_t effective_dxgi_free_bytes = 0ULL;
  strata::core::ThermalSustainAction thermal{};
};

class GlimmerRuntimePacer {
 public:
  explicit GlimmerRuntimePacer(
      strata::common::PlatformKind platform = strata::common::detect_host_platform(),
      uint64_t ceiling_mib = strata::common::kWddmDefaultCeilingMib,
      bool reserve_given = false,
      int cur_reserve_mib = 0,
      const strata::core::ThermalSustainConfig& thermal_cfg =
          strata::core::make_rx7800xt_single_gpu_config(),
      strata::common::EnvLookupFn env_lookup = strata::common::default_env_lookup) noexcept
      : platform_(platform),
        env_(parse_glimmer_env_flags(env_lookup)),
        wddm_active_(platform_ == strata::common::PlatformKind::Win11Wddm &&
                     env_.wddm_anti_sawtooth),
        reserve_mib_(wddm_active_
                         ? static_cast<uint64_t>(std::max(
                               0, strata::core::wddm_anti_sawtooth_reserve_mib(
                                      reserve_given, cur_reserve_mib,
                                      env_lookup
                                          ? env_lookup("STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB")
                                          : nullptr)))
                         : 0ULL),
        vram_guard_(ceiling_mib, reserve_mib_, reserve_mib_),
        dxgi_hold_(),
        thermal_gov_(thermal_cfg) {}

  [[nodiscard]] bool is_wddm_pacing_active() const noexcept { return wddm_active_; }
  [[nodiscard]] uint64_t effective_reserve_mib() const noexcept { return reserve_mib_; }

  [[nodiscard]] bool should_disable_hip_graph() const noexcept {
    // Never force-disable HIP graphs on Linux ROCm headless/desktop.
    if (platform_ != strata::common::PlatformKind::Win11Wddm) return false;
    return wddm_active_ || strata::common::is_hip_graph_explicitly_disabled();
  }

  void on_vram_free(uint64_t freed_bytes) noexcept {
    if (!wddm_active_ || freed_bytes == 0ULL) return;
    vram_guard_.on_free(freed_bytes);
    dxgi_hold_.on_free(freed_bytes);
    strata::core::WddmDxgiReclaimTracker::instance().on_free(freed_bytes);
  }

  [[nodiscard]] GlimmerPacingDecision evaluate_alloc(
      uint64_t requested_bytes,
      uint64_t dxgi_budget_bytes,
      uint64_t dxgi_usage_bytes,
      uint64_t dxgi_total_bytes,
      const strata::core::SystemThermalTelemetry& tel) noexcept {
    GlimmerPacingDecision d{};
    d.wddm_pacing_active = wddm_active_;
    d.disable_hip_graph = should_disable_hip_graph();
    d.effective_reserve_mib = reserve_mib_;
    d.thermal = env_.thermal_sustain_gov ? thermal_gov_.update(tel)
                                         : thermal_gov_.make_passthrough_action();

    if (!wddm_active_) {
      d.allow_vram_alloc = true;
      d.suppress_regrow = false;
      d.effective_dxgi_free_bytes = (dxgi_budget_bytes > dxgi_usage_bytes)
                                        ? (dxgi_budget_bytes - dxgi_usage_bytes)
                                        : 0ULL;
      return d;
    }

    const uint64_t free_b = strata::core::WddmDxgiReclaimTracker::instance()
                                .observe_dxgi_free(dxgi_budget_bytes, dxgi_usage_bytes,
                                                   dxgi_total_bytes);
    dxgi_hold_.observe_dxgi_free(free_b);
    d.effective_dxgi_free_bytes = free_b;
    d.suppress_regrow = dxgi_hold_.should_suppress_regrow(requested_bytes);
    if (d.suppress_regrow) {
      d.allow_vram_alloc = false;
      return d;
    }
    if (requested_bytes > free_b || !vram_guard_.try_acquire(requested_bytes)) {
      d.allow_vram_alloc = false;
      return d;
    }
    dxgi_hold_.on_alloc(requested_bytes);
    strata::core::WddmDxgiReclaimTracker::instance().on_alloc(requested_bytes);
    d.allow_vram_alloc = true;
    return d;
  }

  void reset() noexcept {
    vram_guard_.reset();
    dxgi_hold_.reset();
    thermal_gov_.reset();
  }

 private:
  strata::common::PlatformKind platform_;
  GlimmerEnvFlags env_;
  bool wddm_active_;
  uint64_t reserve_mib_;
  strata::common::WddmAntiSawtoothGuard vram_guard_;
  strata::common::WddmDxgiReclaimTracker dxgi_hold_;
  strata::core::ThermalSustainGovernor thermal_gov_;
};

struct GlimmerRuntimeAuditInput {
  strata::common::PlatformKind platform = strata::common::detect_host_platform();
  uint64_t vram_mib = 0ULL;
  uint64_t ram_mib = 0ULL;
  uint64_t swap_used_mib = 0ULL;
  std::string_view weight_quant = {};
  bool mmproj_offloaded_to_gpu = false;
  bool has_vram_margin_report = false;
  uint64_t vram_margin_after_mmproj_mib = 0ULL;
  uint64_t safety_floor_mib = 768ULL;
  strata::common::EnvLookupFn env_lookup = strata::common::default_env_lookup;
};

struct GlimmerRuntimeAuditResult {
  strata::common::SafetyAuditResult base{};
  strata::common::Rx7800XtOsBudgetProfile os_profile{};
  bool mall_invariants_ok = true;
  bool ok = true;
  bool wddm_anti_sawtooth_active = false;
  uint64_t effective_wddm_reserve_mib = 0ULL;

  explicit operator bool() const noexcept { return ok; }
};

[[nodiscard]] inline GlimmerRuntimeAuditResult audit_glimmer_runtime(
    const GlimmerRuntimeAuditInput& in,
    const GlimmerMall64MiBManager& mall) {
  GlimmerRuntimeAuditResult out{};
  out.base = strata::common::audit_rx7800xt_safety(strata::common::SafetyAuditInput{
      in.platform, in.vram_mib, in.ram_mib, in.swap_used_mib, in.weight_quant, in.env_lookup});

  const auto os_plat = (in.platform == strata::common::PlatformKind::Win11Wddm)
                           ? strata::common::OsMemPlatform::WindowsWddm
                           : strata::common::OsMemPlatform::LinuxRocm;
  out.os_profile = strata::common::build_os_budget_profile(
      strata::common::TargetModelFamily::Unknown, os_plat);

  const auto flags = parse_glimmer_env_flags(in.env_lookup);
  out.wddm_anti_sawtooth_active =
      (in.platform == strata::common::PlatformKind::Win11Wddm) && flags.wddm_anti_sawtooth;
  if (out.wddm_anti_sawtooth_active) {
    const char* res_env = in.env_lookup ? in.env_lookup("STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB")
                                        : nullptr;
    out.effective_wddm_reserve_mib = static_cast<uint64_t>(
        std::max(0, strata::core::wddm_anti_sawtooth_reserve_mib(false, 0, res_env)));
  }

  if (in.mmproj_offloaded_to_gpu) {
    const uint64_t required_floor =
        (in.platform == strata::common::PlatformKind::Win11Wddm)
            ? std::max<uint64_t>(in.safety_floor_mib, 1024ULL)
            : in.safety_floor_mib;
    const bool margin_verified =
        in.has_vram_margin_report && (in.vram_margin_after_mmproj_mib >= required_floor);
    if (!margin_verified) {
      out.base.violations.emplace_back(
          "Muse Glimmer mmproj (1.55 GiB) GPU offload requires verified VRAM margin >= safety floor "
          "(use --vision auto or --no-mmproj-offload)");
    }
  }

  out.mall_invariants_ok = mall.verify_invariants();
  if (!out.mall_invariants_ok) {
    out.base.violations.emplace_back("64 MiB MALL residency invariants violated");
  }

  out.base.ok = out.base.violations.empty();
  out.ok = out.base.ok;
  return out;
}

// Custom ModelKvConstraintPolicy allowing F16 (SWA), Q8_0 (32K Global), and Q4_0 (64K-128K Global).
[[nodiscard]] constexpr strata::common::ModelKvConstraintPolicy make_glimmer_kv_policy() noexcept {
  return strata::common::ModelKvConstraintPolicy{
      strata::common::ModelFamilyKind::Custom,
      GlimmerConfig::kNumGlobalLayers,
      GlimmerConfig::kNumKvHeads,
      GlimmerConfig::kHeadDim,
      0U,
      GlimmerConfig::kSwaWindow,
      /*allow_f16_kv=*/true,
      /*allow_q8_kv=*/true,
      /*allow_q4_kv=*/true,
      /*allow_k8v4_kv=*/true,  // Wave s11p64: K8V4 AoS global KV allowed
      /*allow_octave_polar_3_0=*/false,
      /*allow_octave_polar_3_5=*/false,
      /*allow_hierarchical_semigroup=*/false,
      strata::common::KvPrecision::Q8_0,
      strata::common::KvPrecision::Q4_0,
  };
}


// These projection types have Tile16 kernels but no built-in raw
// projection in the AR path. The optional GSQ backend handles raw weights.
[[nodiscard]] constexpr bool needs_mixed_projection_backend(uint32_t qt) noexcept {
  return qt == 21U || qt == 13U || qt == 14U;
}

[[nodiscard]] constexpr bool use_batched_prefill(
    bool packed, bool enabled, bool draft, size_t tokens) noexcept {
  return packed || (enabled && (draft || tokens >= 8));
}

// ============================================================================
// Wave s11p41: IQ3_XXS INT8-WMMA Verify Policy & Single-Line Flip Switch
// ============================================================================
// Keep kDefaultEnableIq3I8Wmma = false until full RX 7800 XT KLD + Needle 3/3
// quality gate passes (tools/rx7800xt_glimmer_i8_quality_gate.py). Flipping
// this single constant to true promotes IQ3_XXS INT8-WMMA verify to default-ON
// without changing any call site or env override semantics.
inline constexpr bool kDefaultEnableIq3I8Wmma = false;
inline constexpr const char* kIq3I8WmmaEnvVar = "STRATA_GLIMMER_IQ3_I8_WMMA";

enum class Iq3I8WmmaMode : uint8_t {
  kOff = 0,
  kOn = 1,
  kAuto = 2,
};

[[nodiscard]] constexpr const char* iq3_i8_wmma_mode_name(Iq3I8WmmaMode m) noexcept {
  switch (m) {
    case Iq3I8WmmaMode::kOff:  return "off";
    case Iq3I8WmmaMode::kOn:   return "on";
    case Iq3I8WmmaMode::kAuto: return "auto";
  }
  return "off";
}

[[nodiscard]] inline Iq3I8WmmaMode parse_iq3_i8_wmma_mode(
    const char* env_val,
    bool default_enabled = kDefaultEnableIq3I8Wmma) noexcept {
  if (env_val == nullptr || env_val[0] == '\0') {
    return default_enabled ? Iq3I8WmmaMode::kAuto : Iq3I8WmmaMode::kOff;
  }
  std::string_view sv(env_val);
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
  if (sv.empty()) {
    return default_enabled ? Iq3I8WmmaMode::kAuto : Iq3I8WmmaMode::kOff;
  }
  auto eq_ci = [&](std::string_view lit) noexcept {
    if (sv.size() != lit.size()) return false;
    for (size_t i = 0; i < sv.size(); ++i) {
      char c = sv[i];
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
      if (c != lit[i]) return false;
    }
    return true;
  };
  if (sv == "0" || eq_ci("off") || eq_ci("false") || eq_ci("no") || eq_ci("disable")) {
    return Iq3I8WmmaMode::kOff;
  }
  if (sv == "1" || eq_ci("on") || eq_ci("true") || eq_ci("yes") || eq_ci("enable")) {
    return Iq3I8WmmaMode::kOn;
  }
  if (eq_ci("auto")) {
    return Iq3I8WmmaMode::kAuto;
  }
  return default_enabled ? Iq3I8WmmaMode::kAuto : Iq3I8WmmaMode::kOff;
}

// The mixed kernel consumes tiled weights and emits one scale per 32 features.
[[nodiscard]] constexpr bool can_fuse_mixed_iq3_gu(
    bool enabled, bool mixed_i8_ready, bool has_gu_lora,
    uint32_t gate, uint32_t up, uint32_t down, int m, int n, int k) noexcept {
  return enabled && mixed_i8_ready && !has_gu_lora &&
         gate == 18U && up == 21U && down == 21U &&
         m > 0 && m <= 16 && n > 0 && n % 32 == 0 && k > 0 && k % 256 == 0;
}

struct Iq3I8WmmaRuntimeContext {
  bool repacked16 = false;
  bool use_sudot4_m16 = false;
  bool i8_buffers_ready = false;
  bool is_verify_batch = false;  // (logits_all || !compute_last_logit)
  int batch_m = 0;
};

struct Iq3I8WmmaPolicy {
  Iq3I8WmmaMode mode = Iq3I8WmmaMode::kOff;
  bool default_enabled = kDefaultEnableIq3I8Wmma;
  bool requested = false;
  bool active = false;
  const char* reason = "disabled_by_default";
};

[[nodiscard]] inline Iq3I8WmmaPolicy resolve_iq3_i8_wmma_policy(
    Iq3I8WmmaMode mode,
    const Iq3I8WmmaRuntimeContext& ctx,
    bool default_enabled = kDefaultEnableIq3I8Wmma) noexcept {
  Iq3I8WmmaPolicy p{};
  p.mode = mode;
  p.default_enabled = default_enabled;
  p.requested = (mode == Iq3I8WmmaMode::kOn) ||
                (mode == Iq3I8WmmaMode::kAuto && default_enabled);
  if (mode == Iq3I8WmmaMode::kOff) {
    p.active = false;
    p.reason = default_enabled ? "explicit_env_off" : "disabled_by_default";
    return p;
  }
  if (mode == Iq3I8WmmaMode::kAuto && !default_enabled) {
    p.active = false;
    p.reason = "auto_default_off";
    return p;
  }
  if (ctx.use_sudot4_m16) {
    p.active = false;
    p.reason = "superseded_by_sudot4_m16";
    return p;
  }
  if (!ctx.repacked16) {
    p.active = false;
    p.reason = "requires_repacked16";
    return p;
  }
  if (!ctx.i8_buffers_ready) {
    p.active = false;
    p.reason = "i8_buffers_not_ready";
    return p;
  }
  if (ctx.batch_m <= 0 || ctx.batch_m > 16) {
    p.active = false;
    p.reason = "batch_m_out_of_range";
    return p;
  }
  if (!ctx.is_verify_batch) {
    p.active = false;
    p.reason = "not_verify_batch";
    return p;
  }
  p.active = true;
  p.reason = (mode == Iq3I8WmmaMode::kOn) ? "active_explicit_on" : "active_auto_default";
  return p;
}

}  // namespace strata::glimmer::guard

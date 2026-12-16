#pragma once

#include "../include/strata/common/rdna3_wave32_primitives.hpp"

#include <array>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::gpu_mcu {

// Hardware constants for AMD Radeon RX 7800 XT (gfx1101, RDNA3)
inline constexpr std::uint32_t kRx7800XtTotalWgp = strata::common::Gfx1101HardwareSpec::kNumWgps;
inline constexpr std::uint32_t kRx7800XtExclusiveWorkerWgp = kRx7800XtTotalWgp - 1U;
inline constexpr std::uint32_t kRx7800XtDefaultSafeCapMib = 15872U;
inline constexpr std::uint32_t kRx7800XtMinSafeCapMib = 256U;
inline constexpr std::uint32_t kMaxBurstCount = 64U;

inline constexpr std::size_t kGpuMcuFlagCount = 13U;
inline constexpr std::size_t kTotalRegistryFlagCount = 14U;  // 13 MCU flags + STRATA_ALLOW_TRACK_B

inline constexpr std::string_view kAbbaReceiptSchema = "r22.abba.receipt.v1";
inline constexpr std::string_view kTargetGpuName = "AMD Radeon RX 7800 XT (gfx1101)";

enum class FlagTrack : std::uint8_t {
  kDisabled = 0,
  kTrackA = 1,
  kTrackB = 2,
  kTrackGate = 3,
};

enum class DoorbellMode : std::uint8_t {
  kOff = 0,
  kMmio = 1,
  kPoll = 2,
  kHybrid = 3,
};

enum class ViolationCode : std::uint8_t {
  kNone = 0,
  kInvalidValue = 1,
  kMasterEnableRequired = 2,
  kTrackBGateRequired = 3,
  kTop2TreeConstrainedConflict = 4,
  kSafeCapClamped = 5,
  kBurstClamped = 6,
};

struct FlagSpec {
  std::string_view env_name;
  FlagTrack track;
  std::string_view default_value;
  std::string_view description;
};

inline constexpr std::array<FlagSpec, kTotalRegistryFlagCount> kFlagRegistry = {{
    {"STRATA_ALLOW_TRACK_B", FlagTrack::kTrackGate, "0",
     "Explicit opt-in gate required for any Track B GPU-MCU feature"},
    {"STRATA_GPU_MCU_ENABLE", FlagTrack::kTrackA, "0",
     "Master enable for R24 GPU-MCU persistent dispatch engine"},
    {"STRATA_GPU_MCU_SHARED_WGP", FlagTrack::kTrackA, "0",
     "Co-schedule MCU on WGP0 to retain all 30 WGP for compute/decode"},
    {"STRATA_GPU_MCU_DOORBELL_MODE", FlagTrack::kTrackA, "off",
     "Host-to-GPU doorbell transport mode (off|mmio|poll|hybrid)"},
    {"STRATA_GPU_MCU_BURST", FlagTrack::kTrackA, "0",
     "Token burst count per MCU dispatch (0=off, clamped to [0, 64])"},
    {"STRATA_GPU_MCU_DYNAMIC_MOE", FlagTrack::kTrackA, "0",
     "Dynamic MoE expert compaction to eliminate wasted CTAs"},
    {"STRATA_GPU_MCU_CONSTRAINED_SAMPLING", FlagTrack::kTrackA, "0",
     "On-device grammar/constrained sampling mask enforcement"},
    {"STRATA_GPU_MCU_SPEC_LOOP", FlagTrack::kTrackB, "0",
     "On-device speculative decode loop (Track B opt-in required)"},
    {"STRATA_GPU_MCU_DYN_K", FlagTrack::kTrackB, "0",
     "Adaptive speculative draft length K controller (Track B opt-in required)"},
    {"STRATA_GPU_MCU_SHADOW_NGRAM", FlagTrack::kTrackB, "0",
     "On-device shadow n-gram speculative proposer (Track B opt-in required)"},
    {"STRATA_GPU_MCU_TOP2_TREE", FlagTrack::kTrackB, "0",
     "Top-2 speculative verification tree (Track B; incompatible with CONSTRAINED_SAMPLING)"},
    {"STRATA_GPU_MCU_MONITOR", FlagTrack::kTrackA, "0",
     "Device-side telemetry ring-buffer monitor"},
    {"STRATA_GPU_MCU_STEERING", FlagTrack::kTrackB, "0",
     "Dynamic activation/logit steering hook (Track B opt-in required)"},
    {"STRATA_GPU_MCU_SAFE_CAP_MIB", FlagTrack::kTrackA, "0",
     "VRAM safe cap override in MiB (0=inherit 15872 MiB, clamped to [256, 15872])"},
}};

// 16-byte aligned POD-compatible runtime configuration suitable for HIP kernel argument mirroring.
struct alignas(16) GpuMcuRuntimeFlags {
  // 16 bytes: scalar integers
  std::uint32_t burst = 0U;
  std::uint32_t safe_cap_mib = 0U;
  std::uint32_t effective_safe_cap_mib = kRx7800XtDefaultSafeCapMib;
  std::uint32_t effective_wgp_count = kRx7800XtTotalWgp;

  // 16 bytes: packed flags & enums (all default-OFF)
  std::uint8_t allow_track_b = 0U;
  std::uint8_t enable = 0U;
  std::uint8_t shared_wgp = 0U;
  std::uint8_t doorbell_mode = static_cast<std::uint8_t>(DoorbellMode::kOff);

  std::uint8_t dynamic_moe = 0U;
  std::uint8_t constrained_sampling = 0U;
  std::uint8_t spec_loop = 0U;
  std::uint8_t dyn_k = 0U;

  std::uint8_t shadow_ngram = 0U;
  std::uint8_t top2_tree = 0U;
  std::uint8_t monitor = 0U;
  std::uint8_t steering = 0U;

  std::uint8_t active_track = static_cast<std::uint8_t>(FlagTrack::kDisabled);
  std::uint8_t valid = 1U;
  std::uint8_t reserved_pad0 = 0U;
  std::uint8_t reserved_pad1 = 0U;

  [[nodiscard]] constexpr DoorbellMode doorbell() const noexcept {
    return static_cast<DoorbellMode>(doorbell_mode);
  }

  [[nodiscard]] constexpr FlagTrack track() const noexcept {
    return static_cast<FlagTrack>(active_track);
  }

  [[nodiscard]] constexpr bool is_valid() const noexcept {
    return valid != 0U;
  }

  [[nodiscard]] constexpr bool any_track_b_enabled() const noexcept {
    return (spec_loop != 0U) || (dyn_k != 0U) || (shadow_ngram != 0U) ||
           (top2_tree != 0U) || (steering != 0U);
  }
};

static_assert(alignof(GpuMcuRuntimeFlags) == 16U,
              "GpuMcuRuntimeFlags must be 16-byte aligned for HIP/RDNA3 ABI safety");
static_assert(sizeof(GpuMcuRuntimeFlags) % 16U == 0U,
              "GpuMcuRuntimeFlags size must be a multiple of 16 bytes");

struct FlagViolation {
  ViolationCode code = ViolationCode::kNone;
  std::string flag;
  std::string message;
};

struct GpuMcuFlagLoadResult {
  GpuMcuRuntimeFlags flags{};
  std::vector<FlagViolation> violations{};

  [[nodiscard]] bool is_valid() const noexcept {
    return flags.is_valid() && violations.empty();
  }
};

struct AbbaReceiptContext {
  std::string receipt_id = "r24-gpu-mcu-unset";
  std::string scenario = "unspecified";
  std::string commit_sha = "unknown";
  std::string timestamp_utc = "";
};

namespace detail {

[[nodiscard]] inline std::string_view trim_ascii(std::string_view sv) noexcept {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front())) != 0) {
    sv.remove_prefix(1U);
  }
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back())) != 0) {
    sv.remove_suffix(1U);
  }
  return sv;
}

[[nodiscard]] inline std::string to_lower_ascii(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char ch : sv) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return out;
}

// Dynamic std::getenv wrapper (NEVER cached in static variables).
[[nodiscard]] inline bool read_env_dynamic(const char* name, std::string_view& out) noexcept {
  const char* raw = std::getenv(name);
  if (raw == nullptr) {
    return false;
  }
  out = trim_ascii(std::string_view(raw));
  return !out.empty();
}

[[nodiscard]] inline bool parse_bool_strict(std::string_view raw, bool& out_val) {
  const std::string lower = to_lower_ascii(raw);
  if (lower == "1" || lower == "true" || lower == "on" || lower == "yes") {
    out_val = true;
    return true;
  }
  if (lower == "0" || lower == "false" || lower == "off" || lower == "no") {
    out_val = false;
    return true;
  }
  return false;
}

[[nodiscard]] inline bool parse_u32_strict(std::string_view raw, std::uint32_t& out_val) noexcept {
  if (raw.empty() || raw.front() == '-' || raw.front() == '+') {
    return false;
  }
  std::uint32_t parsed = 0U;
  const char* begin = raw.data();
  const char* end = raw.data() + raw.size();
  const auto [ptr, ec] = std::from_chars(begin, end, parsed, 10);
  if (ec != std::errc{} || ptr != end) {
    return false;
  }
  out_val = parsed;
  return true;
}

[[nodiscard]] inline bool parse_doorbell_mode(std::string_view raw, DoorbellMode& out_mode) {
  const std::string lower = to_lower_ascii(raw);
  if (lower == "0" || lower == "off" || lower == "none" || lower == "false") {
    out_mode = DoorbellMode::kOff;
    return true;
  }
  if (lower == "1" || lower == "mmio") {
    out_mode = DoorbellMode::kMmio;
    return true;
  }
  if (lower == "2" || lower == "poll") {
    out_mode = DoorbellMode::kPoll;
    return true;
  }
  if (lower == "3" || lower == "hybrid") {
    out_mode = DoorbellMode::kHybrid;
    return true;
  }
  return false;
}

inline std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8U);
  for (char ch : s) {
    const auto uch = static_cast<unsigned char>(ch);
    switch (ch) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (uch < 0x20U) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(uch >> 4U) & 0x0FU]);
          out.push_back(kHex[uch & 0x0FU]);
        } else {
          out.push_back(ch);
        }
        break;
    }
  }
  return out;
}

}  // namespace detail

[[nodiscard]] inline constexpr std::string_view to_string(DoorbellMode mode) noexcept {
  switch (mode) {
    case DoorbellMode::kOff:
      return "off";
    case DoorbellMode::kMmio:
      return "mmio";
    case DoorbellMode::kPoll:
      return "poll";
    case DoorbellMode::kHybrid:
      return "hybrid";
  }
  return "off";
}

[[nodiscard]] inline constexpr std::string_view to_string(FlagTrack track) noexcept {
  switch (track) {
    case FlagTrack::kDisabled:
      return "disabled";
    case FlagTrack::kTrackA:
      return "track_a";
    case FlagTrack::kTrackB:
      return "track_b";
    case FlagTrack::kTrackGate:
      return "track_gate";
  }
  return "disabled";
}

[[nodiscard]] inline constexpr std::string_view to_string(ViolationCode code) noexcept {
  switch (code) {
    case ViolationCode::kNone:
      return "none";
    case ViolationCode::kInvalidValue:
      return "invalid_value";
    case ViolationCode::kMasterEnableRequired:
      return "master_enable_required";
    case ViolationCode::kTrackBGateRequired:
      return "track_b_gate_required";
    case ViolationCode::kTop2TreeConstrainedConflict:
      return "top2_tree_constrained_conflict";
    case ViolationCode::kSafeCapClamped:
      return "safe_cap_clamped";
    case ViolationCode::kBurstClamped:
      return "burst_clamped";
  }
  return "unknown";
}

// Dynamically reads all R24 GPU-MCU environment variables on every invocation.
// Enforces fail-closed Track A/B separation and mutual-exclusion invariants.
[[nodiscard]] inline GpuMcuFlagLoadResult load_runtime_flags_from_env() {
  GpuMcuFlagLoadResult result{};
  auto& f = result.flags;

  auto record_violation = [&](ViolationCode code, std::string_view flag_name,
                              std::string msg) {
    f.valid = 0U;
    result.violations.push_back(FlagViolation{code, std::string(flag_name), std::move(msg)});
  };

  auto load_bool = [&](const char* env_name, std::uint8_t& dest) {
    std::string_view raw;
    if (!detail::read_env_dynamic(env_name, raw)) {
      dest = 0U;
      return;
    }
    bool parsed = false;
    if (!detail::parse_bool_strict(raw, parsed)) {
      dest = 0U;
      record_violation(ViolationCode::kInvalidValue, env_name,
                       "Invalid boolean value '" + std::string(raw) + "'; defaulted OFF");
      return;
    }
    dest = parsed ? 1U : 0U;
  };

  // 1. Dynamic env reads (all default OFF)
  load_bool("STRATA_ALLOW_TRACK_B", f.allow_track_b);
  load_bool("STRATA_GPU_MCU_ENABLE", f.enable);
  load_bool("STRATA_GPU_MCU_SHARED_WGP", f.shared_wgp);
  load_bool("STRATA_GPU_MCU_DYNAMIC_MOE", f.dynamic_moe);
  load_bool("STRATA_GPU_MCU_CONSTRAINED_SAMPLING", f.constrained_sampling);
  load_bool("STRATA_GPU_MCU_SPEC_LOOP", f.spec_loop);
  load_bool("STRATA_GPU_MCU_DYN_K", f.dyn_k);
  load_bool("STRATA_GPU_MCU_SHADOW_NGRAM", f.shadow_ngram);
  load_bool("STRATA_GPU_MCU_TOP2_TREE", f.top2_tree);
  load_bool("STRATA_GPU_MCU_MONITOR", f.monitor);
  load_bool("STRATA_GPU_MCU_STEERING", f.steering);

  // Doorbell mode
  {
    std::string_view raw;
    if (detail::read_env_dynamic("STRATA_GPU_MCU_DOORBELL_MODE", raw)) {
      DoorbellMode parsed = DoorbellMode::kOff;
      if (!detail::parse_doorbell_mode(raw, parsed)) {
        f.doorbell_mode = static_cast<std::uint8_t>(DoorbellMode::kOff);
        record_violation(ViolationCode::kInvalidValue, "STRATA_GPU_MCU_DOORBELL_MODE",
                         "Invalid doorbell mode '" + std::string(raw) + "'; defaulted off");
      } else {
        f.doorbell_mode = static_cast<std::uint8_t>(parsed);
      }
    }
  }

  // Burst count
  {
    std::string_view raw;
    if (detail::read_env_dynamic("STRATA_GPU_MCU_BURST", raw)) {
      std::uint32_t parsed = 0U;
      if (!detail::parse_u32_strict(raw, parsed)) {
        f.burst = 0U;
        record_violation(ViolationCode::kInvalidValue, "STRATA_GPU_MCU_BURST",
                         "Invalid uint32 burst value '" + std::string(raw) + "'; defaulted 0");
      } else if (parsed > kMaxBurstCount) {
        f.burst = kMaxBurstCount;
        record_violation(ViolationCode::kBurstClamped, "STRATA_GPU_MCU_BURST",
                         "Burst clamped to maximum " + std::to_string(kMaxBurstCount));
      } else {
        f.burst = parsed;
      }
    }
  }

  // Safe VRAM cap MiB
  {
    std::string_view raw;
    if (detail::read_env_dynamic("STRATA_GPU_MCU_SAFE_CAP_MIB", raw)) {
      std::uint32_t parsed = 0U;
      if (!detail::parse_u32_strict(raw, parsed)) {
        f.safe_cap_mib = 0U;
        record_violation(ViolationCode::kInvalidValue, "STRATA_GPU_MCU_SAFE_CAP_MIB",
                         "Invalid uint32 safe cap '" + std::string(raw) + "'; defaulted 0");
      } else if (parsed == 0U) {
        f.safe_cap_mib = 0U;
      } else if (parsed < kRx7800XtMinSafeCapMib) {
        f.safe_cap_mib = kRx7800XtMinSafeCapMib;
        record_violation(ViolationCode::kSafeCapClamped, "STRATA_GPU_MCU_SAFE_CAP_MIB",
                         "Safe cap raised to minimum " + std::to_string(kRx7800XtMinSafeCapMib) +
                             " MiB");
      } else if (parsed > kRx7800XtDefaultSafeCapMib) {
        f.safe_cap_mib = kRx7800XtDefaultSafeCapMib;
        record_violation(ViolationCode::kSafeCapClamped, "STRATA_GPU_MCU_SAFE_CAP_MIB",
                         "Safe cap clamped to RX 7800 XT 0-SSD limit " +
                             std::to_string(kRx7800XtDefaultSafeCapMib) + " MiB");
      } else {
        f.safe_cap_mib = parsed;
      }
    }
    f.effective_safe_cap_mib =
        (f.safe_cap_mib == 0U) ? kRx7800XtDefaultSafeCapMib : f.safe_cap_mib;
  }

  // 2. Strict Track B opt-in enforcement (fail-closed)
  if (f.allow_track_b == 0U) {
    auto enforce_track_b = [&](std::uint8_t& flag_ref, std::string_view flag_name) {
      if (flag_ref != 0U) {
        flag_ref = 0U;
        record_violation(ViolationCode::kTrackBGateRequired, flag_name,
                         std::string(flag_name) +
                             " requires explicit Track B opt-in (STRATA_ALLOW_TRACK_B=1)");
      }
    };
    enforce_track_b(f.spec_loop, "STRATA_GPU_MCU_SPEC_LOOP");
    enforce_track_b(f.dyn_k, "STRATA_GPU_MCU_DYN_K");
    enforce_track_b(f.shadow_ngram, "STRATA_GPU_MCU_SHADOW_NGRAM");
    enforce_track_b(f.top2_tree, "STRATA_GPU_MCU_TOP2_TREE");
    enforce_track_b(f.steering, "STRATA_GPU_MCU_STEERING");
  }

  // 3. Mutual exclusion: TOP2_TREE cannot combine with CONSTRAINED_SAMPLING
  if (f.top2_tree != 0U && f.constrained_sampling != 0U) {
    f.top2_tree = 0U;
    record_violation(ViolationCode::kTop2TreeConstrainedConflict, "STRATA_GPU_MCU_TOP2_TREE",
                     "STRATA_GPU_MCU_TOP2_TREE cannot combine with "
                     "STRATA_GPU_MCU_CONSTRAINED_SAMPLING; forced TOP2_TREE=0");
  }

  // 4. Master enable gate: when STRATA_GPU_MCU_ENABLE=0, fail-closed all active MCU sub-flags
  if (f.enable == 0U) {
    auto enforce_master_bool = [&](std::uint8_t& flag_ref, std::string_view flag_name) {
      if (flag_ref != 0U) {
        flag_ref = 0U;
        record_violation(ViolationCode::kMasterEnableRequired, flag_name,
                         std::string(flag_name) +
                             " ignored because STRATA_GPU_MCU_ENABLE is OFF");
      }
    };
    enforce_master_bool(f.shared_wgp, "STRATA_GPU_MCU_SHARED_WGP");
    enforce_master_bool(f.dynamic_moe, "STRATA_GPU_MCU_DYNAMIC_MOE");
    enforce_master_bool(f.constrained_sampling, "STRATA_GPU_MCU_CONSTRAINED_SAMPLING");
    enforce_master_bool(f.spec_loop, "STRATA_GPU_MCU_SPEC_LOOP");
    enforce_master_bool(f.dyn_k, "STRATA_GPU_MCU_DYN_K");
    enforce_master_bool(f.shadow_ngram, "STRATA_GPU_MCU_SHADOW_NGRAM");
    enforce_master_bool(f.top2_tree, "STRATA_GPU_MCU_TOP2_TREE");
    enforce_master_bool(f.monitor, "STRATA_GPU_MCU_MONITOR");
    enforce_master_bool(f.steering, "STRATA_GPU_MCU_STEERING");

    if (f.doorbell() != DoorbellMode::kOff) {
      f.doorbell_mode = static_cast<std::uint8_t>(DoorbellMode::kOff);
      record_violation(ViolationCode::kMasterEnableRequired, "STRATA_GPU_MCU_DOORBELL_MODE",
                       "STRATA_GPU_MCU_DOORBELL_MODE ignored because STRATA_GPU_MCU_ENABLE is OFF");
    }
    if (f.burst != 0U) {
      f.burst = 0U;
      record_violation(ViolationCode::kMasterEnableRequired, "STRATA_GPU_MCU_BURST",
                       "STRATA_GPU_MCU_BURST ignored because STRATA_GPU_MCU_ENABLE is OFF");
    }
  }

  // 5. Derive effective track & WGP count
  if (f.enable == 0U) {
    f.active_track = static_cast<std::uint8_t>(FlagTrack::kDisabled);
    f.effective_wgp_count = kRx7800XtTotalWgp;
  } else {
    f.active_track = static_cast<std::uint8_t>(
        f.any_track_b_enabled() ? FlagTrack::kTrackB : FlagTrack::kTrackA);
    f.effective_wgp_count =
        (f.shared_wgp != 0U) ? kRx7800XtTotalWgp : kRx7800XtExclusiveWorkerWgp;
  }

  return result;
}

// Serializes runtime flag state into an r22.abba.receipt.v1-compatible JSON receipt.
[[nodiscard]] inline std::string serialize_abba_receipt_json(
    const GpuMcuFlagLoadResult& result, const AbbaReceiptContext& ctx = {}) {
  const auto& f = result.flags;
  std::ostringstream oss;

  auto bool_str = [](std::uint8_t v) -> const char* { return (v != 0U) ? "true" : "false"; };

  oss << "{";
  oss << "\"schema\":\"" << detail::json_escape(kAbbaReceiptSchema) << "\",";
  oss << "\"receipt_id\":\"" << detail::json_escape(ctx.receipt_id) << "\",";
  oss << "\"lane\":\"lane_10_r24_gpu_mcu_master\",";
  oss << "\"target_gpu\":\"" << detail::json_escape(kTargetGpuName) << "\",";
  oss << "\"scenario\":\"" << detail::json_escape(ctx.scenario) << "\",";
  oss << "\"commit_sha\":\"" << detail::json_escape(ctx.commit_sha) << "\",";
  oss << "\"timestamp_utc\":\"" << detail::json_escape(ctx.timestamp_utc) << "\",";
  oss << "\"track\":\"" << to_string(f.track()) << "\",";
  oss << "\"allow_track_b\":" << bool_str(f.allow_track_b) << ",";
  oss << "\"valid\":" << (result.is_valid() ? "true" : "false") << ",";
  oss << "\"delta_kld_invariant\":\""
      << ((f.track() == FlagTrack::kTrackB) ? "track_b_opt_in" : "0.0_required") << "\",";
  oss << "\"effective_wgp_count\":" << f.effective_wgp_count << ",";
  oss << "\"effective_safe_cap_mib\":" << f.effective_safe_cap_mib << ",";
  oss << "\"struct_align_bytes\":" << alignof(GpuMcuRuntimeFlags) << ",";
  oss << "\"struct_size_bytes\":" << sizeof(GpuMcuRuntimeFlags) << ",";
  oss << "\"flags\":{";
  oss << "\"STRATA_ALLOW_TRACK_B\":" << bool_str(f.allow_track_b) << ",";
  oss << "\"STRATA_GPU_MCU_ENABLE\":" << bool_str(f.enable) << ",";
  oss << "\"STRATA_GPU_MCU_SHARED_WGP\":" << bool_str(f.shared_wgp) << ",";
  oss << "\"STRATA_GPU_MCU_DOORBELL_MODE\":\"" << to_string(f.doorbell()) << "\",";
  oss << "\"STRATA_GPU_MCU_BURST\":" << f.burst << ",";
  oss << "\"STRATA_GPU_MCU_DYNAMIC_MOE\":" << bool_str(f.dynamic_moe) << ",";
  oss << "\"STRATA_GPU_MCU_CONSTRAINED_SAMPLING\":" << bool_str(f.constrained_sampling) << ",";
  oss << "\"STRATA_GPU_MCU_SPEC_LOOP\":" << bool_str(f.spec_loop) << ",";
  oss << "\"STRATA_GPU_MCU_DYN_K\":" << bool_str(f.dyn_k) << ",";
  oss << "\"STRATA_GPU_MCU_SHADOW_NGRAM\":" << bool_str(f.shadow_ngram) << ",";
  oss << "\"STRATA_GPU_MCU_TOP2_TREE\":" << bool_str(f.top2_tree) << ",";
  oss << "\"STRATA_GPU_MCU_MONITOR\":" << bool_str(f.monitor) << ",";
  oss << "\"STRATA_GPU_MCU_STEERING\":" << bool_str(f.steering) << ",";
  oss << "\"STRATA_GPU_MCU_SAFE_CAP_MIB\":" << f.safe_cap_mib;
  oss << "},";
  oss << "\"violations\":[";
  for (std::size_t i = 0U; i < result.violations.size(); ++i) {
    if (i > 0U) {
      oss << ",";
    }
    const auto& v = result.violations[i];
    oss << "{\"code\":\"" << to_string(v.code) << "\",";
    oss << "\"flag\":\"" << detail::json_escape(v.flag) << "\",";
    oss << "\"message\":\"" << detail::json_escape(v.message) << "\"}";
  }
  oss << "]";
  oss << "}";
  return oss.str();
}

}  // namespace strata::gpu_mcu

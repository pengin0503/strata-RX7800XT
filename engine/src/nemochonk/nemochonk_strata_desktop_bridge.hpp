#pragma once

#include "nemochonk_config.hpp"

#include "nemochonk_quant_codec.hpp"
#include "nemochonk_serve.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::nemochonk {

// ============================================================================
// Strata Desktop Worker Contract Constants (`strata-nemochonk`)
// ============================================================================

inline constexpr std::string_view kDesktopServiceName = "strata";
inline constexpr std::string_view kDesktopArch = "nemochonk_95b";
inline constexpr std::string_view kDesktopFamily = "nemochonk-nano-95b";
inline constexpr std::string_view kDesktopComponent = "strata-nemochonk";
inline constexpr std::string_view kDesktopComponentExe = "component:strata-nemochonk";
inline constexpr std::string_view kDesktopShape = "nemochonk";
inline constexpr uint32_t kDesktopManifestSchemaVersion = 1;

// Launch-flag numeric bounds
inline constexpr uint32_t kDesktopMinParallel = 1;
inline constexpr uint32_t kDesktopMaxParallel = 64;
inline constexpr uint32_t kDesktopMinThreads = 1;
inline constexpr uint32_t kDesktopMaxThreads = 256;
inline constexpr uint32_t kDesktopDefaultMaxContext = 131072;
inline constexpr uint32_t kDesktopDefaultParallel = 1;
inline constexpr uint32_t kDesktopDefaultThreads = 8;

// RX 7800 XT 0-SSD hard safety bounds (GiB = 1024^3 bytes)
inline constexpr double kBytesPerGib = 1024.0 * 1024.0 * 1024.0;
inline constexpr double kRx7800XtVramTotalGib = 16.0;
inline constexpr double kRx7800XtSafeVramCapGib = 14.45; // trunk + DSA KV + vram-experts-gb <= 14.45 GiB
inline constexpr double kRx7800XtSafeRamCapGib = 28.0;   // ram-experts-gb <= 28.0 GiB
inline constexpr double kDesktopDefaultVramExpertsGib = 2.5;
inline constexpr double kDesktopDefaultRamExpertsGib = 26.0;
inline constexpr double kDesktopMaxAcceptedInputVramGb = 1024.0;
inline constexpr double kDesktopMaxAcceptedInputRamGb = 4096.0;

enum class DesktopDraftMode : uint8_t {
  Off = 0,
  Mtp = 1,
};

enum class DesktopEffort : uint8_t {
  Low = 0,
  Medium = 1,
  High = 2,
  Max = 3,
};

inline std::string_view desktop_draft_mode_name(DesktopDraftMode mode) noexcept {
  switch (mode) {
    case DesktopDraftMode::Off: return "off";
    case DesktopDraftMode::Mtp: return "mtp";
  }
  return "off";
}

inline bool parse_desktop_draft_mode(std::string_view s, DesktopDraftMode& out) {
  const std::string low = ascii_lower(s);
  if (low == "mtp") {
    out = DesktopDraftMode::Mtp;
    return true;
  }
  if (low == "off") {
    out = DesktopDraftMode::Off;
    return true;
  }
  return false;
}

inline std::string_view desktop_effort_name(DesktopEffort effort) noexcept {
  switch (effort) {
    case DesktopEffort::Low: return "low";
    case DesktopEffort::Medium: return "medium";
    case DesktopEffort::High: return "high";
    case DesktopEffort::Max: return "max";
  }
  return "low";
}

inline bool parse_desktop_effort(std::string_view s, DesktopEffort& out) {
  const std::string low = ascii_lower(s);
  if (low == "low") {
    out = DesktopEffort::Low;
    return true;
  }
  if (low == "medium") {
    out = DesktopEffort::Medium;
    return true;
  }
  if (low == "high") {
    out = DesktopEffort::High;
    return true;
  }
  if (low == "max") {
    out = DesktopEffort::Max;
    return true;
  }
  return false;
}

// Maps 4-level Strata Desktop effort into NemoChonk core ReasoningEffort (Low/High/Max).
inline ReasoningEffort to_core_reasoning_effort(DesktopEffort effort) noexcept {
  switch (effort) {
    case DesktopEffort::Low: return ReasoningEffort::Low;
    case DesktopEffort::Medium: return ReasoningEffort::High;
    case DesktopEffort::High: return ReasoningEffort::High;
    case DesktopEffort::Max: return ReasoningEffort::Max;
  }
  return ReasoningEffort::Low;
}

// Mirrors app/host/server/inkling.mjs worker-identity predicates for strata-nemochonk.
inline bool is_nemochonk_family(std::string_view family) noexcept {
  return family == kDesktopFamily;
}

inline bool is_nemochonk_arch(std::string_view arch) noexcept {
  return arch == kDesktopArch;
}

inline bool is_nemochonk_exe(std::string_view exe) {
  if (exe == kDesktopComponentExe || exe == kDesktopComponent) {
    return true;
  }
  // Match trailing path segment `strata-nemochonk` or `strata-nemochonk.exe` (case-insensitive).
  const size_t sep = exe.find_last_of("/\\:");
  const std::string_view base = (sep == std::string_view::npos) ? exe : exe.substr(sep + 1);
  const std::string low = ascii_lower(base);
  return low == "strata-nemochonk" || low == "strata-nemochonk.exe";
}

// ============================================================================
// RX 7800 XT 0-SSD Safety Bounds & Clamping
// ============================================================================

struct ZeroSsdSafetyBounds {
  double vram_total_cap_gib = kRx7800XtSafeVramCapGib; // 14.45 GiB
  double ram_experts_cap_gib = kRx7800XtSafeRamCapGib; // 28.0 GiB
  std::string trunk_codec = "IQ3_M";
  bool fp8_dsa_kv = true;
};

struct ZeroSsdSafetyReport {
  bool safe = true;
  bool vram_experts_clamped = false;
  bool ram_experts_clamped = false;
  bool context_clamped = false;
  double vram_cap_gib = kRx7800XtSafeVramCapGib;
  double ram_cap_gib = kRx7800XtSafeRamCapGib;
  double trunk_gib = 0.0;
  double dsa_kv_gib = 0.0;
  double requested_vram_experts_gib = 0.0;
  double effective_vram_experts_gib = 0.0;
  double total_vram_gib = 0.0;
  double requested_ram_experts_gib = 0.0;
  double effective_ram_experts_gib = 0.0;
  uint32_t requested_max_context = kDesktopDefaultMaxContext;
  uint32_t effective_max_context = kDesktopDefaultMaxContext;
  std::vector<std::string> warnings;
};

struct StrataDesktopLaunchConfig {
  std::string host = std::string(kDefaultServeHost);
  uint16_t port = kDefaultServePort;
  std::string model = std::string(kModelName);
  uint32_t max_context = kDesktopDefaultMaxContext;
  double vram_experts_gb = kDesktopDefaultVramExpertsGib;
  double ram_experts_gb = kDesktopDefaultRamExpertsGib;
  uint32_t parallel = kDesktopDefaultParallel;
  DesktopDraftMode draft = DesktopDraftMode::Mtp;
  DesktopEffort effort = DesktopEffort::Low;
  uint32_t threads = kDesktopDefaultThreads;

  // Enforced 0-SSD safety state & diagnostics
  ZeroSsdSafetyReport safety{};
};

struct DesktopLaunchParseResult {
  bool ok = false;
  std::string error;
  StrataDesktopLaunchConfig config{};
  std::vector<std::string> warnings;
};

inline double compute_trunk_gib(const QuantCodecRegistry& registry,
                                std::string_view trunk_codec) {
  const std::string_view effective_codec = trunk_codec.empty() ? std::string_view("IQ3_M") : trunk_codec;
  const auto spec = registry.find(effective_codec);
  if (!spec.has_value()) {
    return std::numeric_limits<double>::infinity();
  }
  bool overflow = false;
  const uint64_t bytes = packed_weight_bytes(kTrunkAndSharedParams, *spec, &overflow);
  if (overflow) {
    return std::numeric_limits<double>::infinity();
  }
  return static_cast<double>(bytes) / kBytesPerGib;
}

inline double compute_dsa_kv_gib(uint32_t max_context, bool fp8_dsa_kv = true) noexcept {
  const uint64_t bytes_per_tok =
      fp8_dsa_kv ? kDsaFp8KvBytesPerToken : (kDsaFp8KvBytesPerToken * 2ULL);
  const uint64_t total_bytes = static_cast<uint64_t>(max_context) * bytes_per_tok;
  return static_cast<double>(total_bytes) / kBytesPerGib;
}

inline bool is_valid_host_token(std::string_view host) noexcept {
  if (host.empty() || host.size() > 253U) return false;
  const bool bracketed = (host.front() == '[' || host.back() == ']');
  if (bracketed) {
    if (host.size() < 3U || host.front() != '[' || host.back() != ']') return false;
    host = host.substr(1U, host.size() - 2U);
  }
  for (unsigned char c : host) {
    if (c <= 0x20U || c >= 0x7FU) return false;
    const bool ok =
        (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
        c == '.' || c == '-' || c == ':';
    if (!ok) return false;
  }
  return true;
}

inline bool is_valid_model_arg(std::string_view model) noexcept {
  if (model.empty()) return false;
  for (unsigned char c : model) {
    if (c == '\0' || c < 0x20U || c == 0x7FU) return false;
  }
  return true;
}

// Enforces RX 7800 XT 0-SSD VRAM & RAM bounds in place, clamping unsafe values and emitting warnings.
inline ZeroSsdSafetyReport enforce_zero_ssd_safety(
    StrataDesktopLaunchConfig& cfg,
    const ZeroSsdSafetyBounds& bounds = ZeroSsdSafetyBounds{},
    const QuantCodecRegistry& registry = QuantCodecRegistry{}) {
  ZeroSsdSafetyReport rep{};
  rep.vram_cap_gib = bounds.vram_total_cap_gib;
  rep.ram_cap_gib = bounds.ram_experts_cap_gib;
  rep.trunk_gib = compute_trunk_gib(registry, bounds.trunk_codec);
  rep.requested_max_context = cfg.max_context;
  rep.effective_max_context = cfg.max_context;
  rep.requested_vram_experts_gib = cfg.vram_experts_gb;
  rep.effective_vram_experts_gib = cfg.vram_experts_gb;
  rep.requested_ram_experts_gib = cfg.ram_experts_gb;
  rep.effective_ram_experts_gib = cfg.ram_experts_gb;

  rep.dsa_kv_gib = compute_dsa_kv_gib(cfg.max_context, bounds.fp8_dsa_kv);

  if (!std::isfinite(rep.trunk_gib)) {
    rep.safe = false;
    rep.total_vram_gib = std::numeric_limits<double>::infinity();
    rep.warnings.push_back(
        "Unknown or unmeasurable trunk codec '" + bounds.trunk_codec +
        "' — failing closed for RX 7800 XT 0-SSD safety.");
    cfg.safety = rep;
    return rep;
  }

  // If trunk + DSA KV alone exceed the 14.45 GiB VRAM cap, clamp context first so 0-SSD holds.
  if (rep.trunk_gib + rep.dsa_kv_gib > bounds.vram_total_cap_gib) {
    const double avail_kv_gib = std::max(0.0, bounds.vram_total_cap_gib - rep.trunk_gib);
    const uint64_t bytes_per_tok =
        bounds.fp8_dsa_kv ? kDsaFp8KvBytesPerToken : (kDsaFp8KvBytesPerToken * 2ULL);
    const double max_tokens_d = std::floor((avail_kv_gib * kBytesPerGib) /
                                           static_cast<double>(bytes_per_tok));
    const uint32_t clamped_ctx = (max_tokens_d >= 1.0)
                                     ? static_cast<uint32_t>(std::min<double>(
                                           max_tokens_d,
                                           static_cast<double>(kMaxPositionEmbeddings)))
                                     : 1U;
    if (clamped_ctx < cfg.max_context) {
      rep.context_clamped = true;
      rep.effective_max_context = clamped_ctx;
      cfg.max_context = clamped_ctx;
      rep.dsa_kv_gib = compute_dsa_kv_gib(cfg.max_context, bounds.fp8_dsa_kv);
      rep.warnings.push_back(
          "Clamped --max-context from " + std::to_string(rep.requested_max_context) +
          " to " + std::to_string(rep.effective_max_context) +
          " tokens so trunk (" + format_fixed_double(rep.trunk_gib, 2) +
          " GiB) + DSA KV fits within the " + format_fixed_double(bounds.vram_total_cap_gib, 2) +
          " GiB RX 7800 XT 0-SSD VRAM cap.");
    }
  }

  // Clamp negative or non-finite expert budgets to 0.0 GiB before upper-bound checks.
  if (!std::isfinite(cfg.vram_experts_gb) || cfg.vram_experts_gb < 0.0) {
    rep.vram_experts_clamped = true;
    rep.effective_vram_experts_gib = 0.0;
    cfg.vram_experts_gb = 0.0;
    rep.warnings.push_back("Clamped invalid negative/non-finite --vram-experts-gb to 0.00 GiB.");
  }
  if (!std::isfinite(cfg.ram_experts_gb) || cfg.ram_experts_gb < 0.0) {
    rep.ram_experts_clamped = true;
    rep.effective_ram_experts_gib = 0.0;
    cfg.ram_experts_gb = 0.0;
    rep.warnings.push_back("Clamped invalid negative/non-finite --ram-experts-gb to 0.00 GiB.");
  }

  // Clamp vram-experts-gb so vram-experts-gb + trunk + DSA KV <= 14.45 GiB.
  const double max_vram_experts_gib =
      rep.context_clamped
          ? 0.0
          : std::max(0.0, bounds.vram_total_cap_gib - rep.trunk_gib - rep.dsa_kv_gib);
  if (cfg.vram_experts_gb > max_vram_experts_gib) {
    rep.vram_experts_clamped = true;
    rep.effective_vram_experts_gib = max_vram_experts_gib;
    cfg.vram_experts_gb = max_vram_experts_gib;
    rep.warnings.push_back(
        "Clamped --vram-experts-gb from " + format_fixed_double(rep.requested_vram_experts_gib, 2) +
        " GiB to " + format_fixed_double(rep.effective_vram_experts_gib, 2) +
        " GiB to keep trunk (" + format_fixed_double(rep.trunk_gib, 2) +
        " GiB) + DSA KV (" + format_fixed_double(rep.dsa_kv_gib, 2) +
        " GiB) + experts <= " + format_fixed_double(bounds.vram_total_cap_gib, 2) + " GiB.");
  }

  // Clamp ram-experts-gb <= 28.0 GiB.
  if (cfg.ram_experts_gb > bounds.ram_experts_cap_gib) {
    rep.ram_experts_clamped = true;
    rep.effective_ram_experts_gib = bounds.ram_experts_cap_gib;
    cfg.ram_experts_gb = bounds.ram_experts_cap_gib;
    rep.warnings.push_back(
        "Clamped --ram-experts-gb from " + format_fixed_double(rep.requested_ram_experts_gib, 2) +
        " GiB to " + format_fixed_double(rep.effective_ram_experts_gib, 2) +
        " GiB to stay within the 0-SSD DDR5 RAM safety cap.");
  }

  rep.total_vram_gib = rep.trunk_gib + rep.dsa_kv_gib + rep.effective_vram_experts_gib;
  rep.safe = (rep.total_vram_gib <= bounds.vram_total_cap_gib + 1e-6) &&
             (rep.effective_ram_experts_gib <= bounds.ram_experts_cap_gib + 1e-6);
  cfg.safety = rep;
  return rep;
}

// ============================================================================
// Strict Launch-Argument Parser (Zero atoi, Zero getenv)
// ============================================================================

inline DesktopLaunchParseResult parse_strata_desktop_args(
    const std::vector<std::string_view>& args,
    const ZeroSsdSafetyBounds& bounds = ZeroSsdSafetyBounds{},
    const QuantCodecRegistry& registry = QuantCodecRegistry{}) {
  DesktopLaunchParseResult res{};
  StrataDesktopLaunchConfig cfg{};

  for (size_t i = 0; i < args.size(); ++i) {
    const std::string_view raw_arg = args[i];
    if (raw_arg.empty()) {
      res.error = "empty argument is not allowed";
      return res;
    }
    if (raw_arg.find('\0') != std::string_view::npos) {
      res.error = "NUL byte rejected in launch argument";
      return res;
    }

    // Support both `--flag value` and `--flag=value`.
    std::string_view flag = raw_arg;
    std::string_view value{};
    bool has_inline_value = false;
    const size_t eq_pos = raw_arg.find('=');
    if (eq_pos != std::string_view::npos) {
      flag = raw_arg.substr(0, eq_pos);
      value = raw_arg.substr(eq_pos + 1);
      has_inline_value = true;
    }

    auto consume_value = [&](std::string_view flag_name, std::string_view& out_val) -> bool {
      if (has_inline_value) {
        if (value.empty()) {
          res.error = "missing value for " + std::string(flag_name);
          return false;
        }
        out_val = value;
        return true;
      }
      if (i + 1 >= args.size()) {
        res.error = "missing value for " + std::string(flag_name);
        return false;
      }
      const std::string_view next_val = args[++i];
      if (next_val.empty()) {
        res.error = "empty value for " + std::string(flag_name);
        return false;
      }
      if (next_val.find('\0') != std::string_view::npos) {
        res.error = "NUL byte rejected in value for " + std::string(flag_name);
        return false;
      }
      out_val = next_val;
      return true;
    };

    if (flag == "--host") {
      std::string_view v;
      if (!consume_value(flag, v)) return res;
      if (!is_valid_host_token(v)) {
        res.error = "invalid --host value: " + std::string(v);
        return res;
      }
      cfg.host = std::string(v);
    } else if (flag == "--port") {
      std::string_view v;
      if (!consume_value(flag, v)) return res;
      uint64_t port = 0;
      if (!parse_u64_strict_range(v, 1ULL, 65535ULL, port)) {
        res.error = "--port must be an integer in [1, 65535]";
        return res;
      }
      cfg.port = static_cast<uint16_t>(port);
    } else if (flag == "--model") {
      std::string_view v;
      if (!consume_value(flag, v)) return res;
      if (!is_valid_model_arg(v)) {
        res.error = "invalid --model value";
        return res;
      }
      cfg.model = std::string(v);
    } else if (flag == "--max-context") {
      std::string_view v;
      if (!consume_value(flag, v)) return res;
      uint64_t ctx = 0;
      if (!parse_u64_strict_range(v, 1ULL, static_cast<uint64_t>(kMaxPositionEmbeddings), ctx)) {
        res.error = "--max-context must be an integer in [1, 1048576]";
        return res;
      }
      cfg.max_context = static_cast<uint32_t>(ctx);
    } else if (flag == "--vram-experts-gb") {
      std::string_view v;
      if (!consume_value(flag, v)) return res;
      double gb = 0.0;
      if (!parse_f64_strict_range(v, 0.0, kDesktopMaxAcceptedInputVramGb, gb)) {
        res.error = "--vram-experts-gb must be a finite non-negative number in [0.0, 1024.0]";
        return res;
      }
      cfg.vram_experts_gb = gb;
    } else if (flag == "--ram-experts-gb") {
      std::string_view v;
      if (!consume_value(flag, v)) return res;
      double gb = 0.0;
      if (!parse_f64_strict_range(v, 0.0, kDesktopMaxAcceptedInputRamGb, gb)) {
        res.error = "--ram-experts-gb must be a finite non-negative number in [0.0, 4096.0]";
        return res;
      }
      cfg.ram_experts_gb = gb;
    } else if (flag == "--parallel") {
      std::string_view v;
      if (!consume_value(flag, v)) return res;
      uint64_t par = 0;
      if (!parse_u64_strict_range(v,
                                  static_cast<uint64_t>(kDesktopMinParallel),
                                  static_cast<uint64_t>(kDesktopMaxParallel),
                                  par)) {
        res.error = "--parallel must be an integer in [1, 64]";
        return res;
      }
      cfg.parallel = static_cast<uint32_t>(par);
    } else if (flag == "--draft") {
      std::string_view v;
      if (!consume_value(flag, v)) return res;
      DesktopDraftMode mode = DesktopDraftMode::Off;
      if (!parse_desktop_draft_mode(v, mode)) {
        res.error = "--draft must be one of: mtp, off";
        return res;
      }
      cfg.draft = mode;
    } else if (flag == "--effort") {
      std::string_view v;
      if (!consume_value(flag, v)) return res;
      DesktopEffort eff = DesktopEffort::Low;
      if (!parse_desktop_effort(v, eff)) {
        res.error = "--effort must be one of: low, medium, high, max";
        return res;
      }
      cfg.effort = eff;
    } else if (flag == "--threads") {
      std::string_view v;
      if (!consume_value(flag, v)) return res;
      uint64_t th = 0;
      if (!parse_u64_strict_range(v,
                                  static_cast<uint64_t>(kDesktopMinThreads),
                                  static_cast<uint64_t>(kDesktopMaxThreads),
                                  th)) {
        res.error = "--threads must be an integer in [1, 256]";
        return res;
      }
      cfg.threads = static_cast<uint32_t>(th);
    } else {
      res.error = "unknown launch flag: " + std::string(flag);
      return res;
    }
  }

  const ZeroSsdSafetyReport safety = enforce_zero_ssd_safety(cfg, bounds, registry);
  res.warnings = safety.warnings;
  res.config = std::move(cfg);
  if (!safety.safe) {
    res.ok = false;
    res.error = safety.warnings.empty()
                    ? "0-SSD VRAM/RAM safety bounds violated"
                    : safety.warnings.back();
    return res;
  }
  res.ok = true;
  return res;
}

inline DesktopLaunchParseResult parse_strata_desktop_args(
    int argc,
    const char* const* argv,
    const ZeroSsdSafetyBounds& bounds = ZeroSsdSafetyBounds{},
    const QuantCodecRegistry& registry = QuantCodecRegistry{}) {
  std::vector<std::string_view> views;
  if (argc > 1 && argv != nullptr) {
    views.reserve(static_cast<size_t>(argc - 1));
    for (int i = 1; i < argc; ++i) {
      views.emplace_back(argv[i] ? std::string_view(argv[i]) : std::string_view{});
    }
  }
  return parse_strata_desktop_args(views, bounds, registry);
}

inline std::vector<std::string> build_normalized_launch_args(const StrataDesktopLaunchConfig& cfg) {
  std::vector<std::string> out;
  out.reserve(20);
  out.emplace_back("--host");
  out.push_back(cfg.host);
  out.emplace_back("--port");
  out.push_back(std::to_string(cfg.port));
  out.emplace_back("--model");
  out.push_back(cfg.model);
  out.emplace_back("--max-context");
  out.push_back(std::to_string(cfg.max_context));
  out.emplace_back("--vram-experts-gb");
  out.push_back(format_fixed_double(cfg.vram_experts_gb, 2));
  out.emplace_back("--ram-experts-gb");
  out.push_back(format_fixed_double(cfg.ram_experts_gb, 2));
  out.emplace_back("--parallel");
  out.push_back(std::to_string(cfg.parallel));
  out.emplace_back("--draft");
  out.emplace_back(desktop_draft_mode_name(cfg.draft));
  out.emplace_back("--effort");
  out.emplace_back(desktop_effort_name(cfg.effort));
  out.emplace_back("--threads");
  out.push_back(std::to_string(cfg.threads));
  return out;
}

// Adapts validated Strata Desktop launch config into core NemoChonk ServerConfig.
inline ServerConfig to_server_config(const StrataDesktopLaunchConfig& cfg,
                                     const QuantCodecRegistry& registry = QuantCodecRegistry{}) {
  ServerConfig srv{};
  srv.host = cfg.host;
  srv.port = cfg.port;
  srv.model_id = cfg.model;
  srv.model_path = cfg.model;
  srv.quant_plan.context_tokens = cfg.max_context;
  srv.default_sampling.effort = to_core_reasoning_effort(cfg.effort);
  srv.mtp_max = (cfg.draft == DesktopDraftMode::Mtp) ? 2U : 0U;
  srv.parallel = cfg.parallel;
  srv.threads = cfg.threads;
  const double vram_cap_gib =
      (cfg.safety.vram_cap_gib > 0.0 && std::isfinite(cfg.safety.vram_cap_gib))
          ? cfg.safety.vram_cap_gib
          : kRx7800XtSafeVramCapGib;
  const double ram_cap_gib =
      (cfg.safety.ram_cap_gib > 0.0 && std::isfinite(cfg.safety.ram_cap_gib))
          ? std::min(cfg.ram_experts_gb, cfg.safety.ram_cap_gib)
          : cfg.ram_experts_gb;
  auto gib_to_bytes_safe = [](double gib) noexcept -> uint64_t {
    if (!std::isfinite(gib) || gib <= 0.0) return 0ULL;
    const double max_gib = static_cast<double>(std::numeric_limits<uint64_t>::max()) / kBytesPerGib;
    if (gib >= max_gib) return std::numeric_limits<uint64_t>::max();
    return static_cast<uint64_t>(gib * kBytesPerGib);
  };
  srv.budget.vram_budget_bytes = gib_to_bytes_safe(vram_cap_gib);
  srv.budget.ram_budget_bytes = gib_to_bytes_safe(ram_cap_gib);

  // Estimate hot experts per layer from effective vram_experts_gb using hot_expert_codec.
  auto hot_spec = registry.find(srv.quant_plan.hot_expert_codec);
  if (hot_spec.has_value()) {
    const uint64_t params_per_slot = kRoutedExpertParams / kMoeNumRoutedExperts;
    const uint64_t bytes_per_slot = packed_weight_bytes(params_per_slot, *hot_spec);
    if (bytes_per_slot > 0) {
      const double budget_bytes = std::max(0.0, cfg.vram_experts_gb) * kBytesPerGib;
      const uint64_t slots = static_cast<uint64_t>(
          std::floor(budget_bytes / static_cast<double>(bytes_per_slot)));
      srv.quant_plan.hot_experts_per_layer =
          static_cast<uint32_t>(std::min<uint64_t>(slots, static_cast<uint64_t>(kMoeNumRoutedExperts)));
    }
  }
  return srv;
}

// ============================================================================
// Strata Desktop `/v1/status` Payload & Sidecar Registration Manifest JSON
// ============================================================================

struct DesktopGpuInfo {
  std::string name = "AMD Radeon RX 7800 XT";
  std::string backend = "rocm";
  double vram_total_gib = kRx7800XtVramTotalGib;
  double vram_budget_gib = kRx7800XtSafeVramCapGib;
  double vram_used_gib = 0.0;
};

struct StrataDesktopStatusSnapshot {
  StrataDesktopLaunchConfig config{};
  bool loaded = true;
  uint32_t active_context_tokens = 0;
  std::string backend = "rocm";
  std::vector<std::string> backends = {"rocm", "cpu"};
  std::vector<DesktopGpuInfo> gpus{};
};

inline std::string format_string_json_array(const std::vector<std::string>& items) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) oss << ",";
    oss << json_string(items[i]);
  }
  oss << "]";
  return oss.str();
}

// Generates a Strata Desktop compatible `/v1/status` JSON payload matching
// `app/host/server/inference.mjs` (`probeStrata`: service=="strata", model, context.native,
// loaded, dialects, backend, backends, gpus).
inline std::string generate_strata_desktop_status_json(const StrataDesktopStatusSnapshot& snap) {
  const auto& cfg = snap.config;
  const auto& safe = cfg.safety;

  std::vector<DesktopGpuInfo> gpus = snap.gpus;
  if (gpus.empty() && snap.backend == "rocm") {
    DesktopGpuInfo rx7800xt{};
    rx7800xt.vram_budget_gib = safe.vram_cap_gib;
    rx7800xt.vram_used_gib = safe.total_vram_gib;
    gpus.push_back(std::move(rx7800xt));
  }

  std::ostringstream oss;
  oss << "{"
      << "\"service\":" << json_string(kDesktopServiceName) << ","
      << "\"status\":" << json_string(snap.loaded ? "ok" : "loading") << ","
      << "\"loaded\":" << (snap.loaded ? "true" : "false") << ","
      << "\"model\":" << json_string(cfg.model) << ","
      << "\"arch\":" << json_string(kDesktopArch) << ","
      << "\"family\":" << json_string(kDesktopFamily) << ","
      << "\"component\":" << json_string(kDesktopComponent) << ","
      << "\"version\":" << json_string(kEngineVersion) << ","
      << "\"context\":{"
      << "\"native\":" << cfg.max_context << ","
      << "\"max\":" << kMaxPositionEmbeddings << ","
      << "\"used\":" << snap.active_context_tokens
      << "},"
      << "\"dialects\":[\"openai\"],"
      << "\"backend\":" << json_string(snap.backend) << ","
      << "\"backends\":" << format_string_json_array(snap.backends) << ","
      << "\"gpus\":[";
  for (size_t i = 0; i < gpus.size(); ++i) {
    if (i > 0) oss << ",";
    oss << "{"
        << "\"name\":" << json_string(gpus[i].name) << ","
        << "\"backend\":" << json_string(gpus[i].backend) << ","
        << "\"vram_total_gib\":" << format_fixed_double(gpus[i].vram_total_gib, 2) << ","
        << "\"vram_budget_gib\":" << format_fixed_double(gpus[i].vram_budget_gib, 2) << ","
        << "\"vram_used_gib\":" << format_fixed_double(gpus[i].vram_used_gib, 2)
        << "}";
  }
  oss << "],"
      << "\"runtime\":{"
      << "\"host\":" << json_string(cfg.host) << ","
      << "\"port\":" << cfg.port << ","
      << "\"parallel\":" << cfg.parallel << ","
      << "\"threads\":" << cfg.threads << ","
      << "\"draft\":" << json_string(desktop_draft_mode_name(cfg.draft)) << ","
      << "\"effort\":" << json_string(desktop_effort_name(cfg.effort))
      << "},"
      << "\"zero_ssd\":{"
      << "\"safe\":" << (safe.safe ? "true" : "false") << ","
      << "\"vram_cap_gib\":" << format_fixed_double(safe.vram_cap_gib, 2) << ","
      << "\"ram_cap_gib\":" << format_fixed_double(safe.ram_cap_gib, 2) << ","
      << "\"trunk_gib\":" << format_fixed_double(safe.trunk_gib, 3) << ","
      << "\"dsa_kv_gib\":" << format_fixed_double(safe.dsa_kv_gib, 3) << ","
      << "\"vram_experts_gib\":" << format_fixed_double(safe.effective_vram_experts_gib, 3) << ","
      << "\"vram_total_gib\":" << format_fixed_double(safe.total_vram_gib, 3) << ","
      << "\"ram_experts_gib\":" << format_fixed_double(safe.effective_ram_experts_gib, 3) << ","
      << "\"clamped\":"
      << ((safe.vram_experts_clamped || safe.ram_experts_clamped || safe.context_clamped) ? "true" : "false")
      << "},"
      << "\"warnings\":" << format_warnings_json_array(safe.warnings)
      << "}";
  return oss.str();
}

// Generates a sidecar registration manifest JSON (`component:strata-nemochonk`)
// for Strata Desktop shape-engine discovery and health-checking.
inline std::string generate_sidecar_registration_manifest_json(
    const StrataDesktopLaunchConfig& cfg,
    std::string_view backend = "rocm",
    const std::vector<std::string>& backends = {"rocm", "cpu"}) {
  const std::vector<std::string> normalized_args = build_normalized_launch_args(cfg);
  const bool needs_brackets =
      cfg.host.find(':') != std::string::npos &&
      !(cfg.host.size() >= 2U && cfg.host.front() == '[' && cfg.host.back() == ']');
  const std::string host_url = needs_brackets ? ("[" + cfg.host + "]") : cfg.host;
  const std::string base_url =
      "http://" + host_url + ":" + std::to_string(cfg.port) + "/v1";

  std::ostringstream oss;
  oss << "{"
      << "\"schema_version\":" << kDesktopManifestSchemaVersion << ","
      << "\"service\":" << json_string(kDesktopServiceName) << ","
      << "\"component\":" << json_string(kDesktopComponent) << ","
      << "\"exe\":" << json_string(kDesktopComponentExe) << ","
      << "\"binary\":" << json_string(kDesktopComponent) << ","
      << "\"shape\":" << json_string(kDesktopShape) << ","
      << "\"arch\":" << json_string(kDesktopArch) << ","
      << "\"family\":" << json_string(kDesktopFamily) << ","
      << "\"model\":" << json_string(cfg.model) << ","
      << "\"version\":" << json_string(kEngineVersion) << ","
      << "\"usable\":true,"
      << "\"backend\":" << json_string(backend) << ","
      << "\"backends\":" << format_string_json_array(backends) << ","
      << "\"dialects\":[\"openai\"],"
      << "\"endpoints\":{"
      << "\"base_url\":" << json_string(base_url) << ","
      << "\"status\":\"/v1/status\","
      << "\"models\":\"/v1/models\","
      << "\"chat_completions\":\"/v1/chat/completions\","
      << "\"health\":\"/health\""
      << "},"
      << "\"capabilities\":{"
      << "\"reasoning_effort\":[\"low\",\"medium\",\"high\",\"max\"],"
      << "\"draft_modes\":[\"mtp\",\"off\"],"
      << "\"parallel_min\":" << kDesktopMinParallel << ","
      << "\"parallel_max\":" << kDesktopMaxParallel << ","
      << "\"max_context\":" << kMaxPositionEmbeddings << ","
      << "\"zero_ssd\":true"
      << "},"
      << "\"safety_bounds\":{"
      << "\"vram_total_cap_gib\":" << format_fixed_double(cfg.safety.vram_cap_gib, 2) << ","
      << "\"ram_experts_cap_gib\":" << format_fixed_double(cfg.safety.ram_cap_gib, 2)
      << "},"
      << "\"args\":" << format_string_json_array(normalized_args) << ","
      << "\"warnings\":" << format_warnings_json_array(cfg.safety.warnings)
      << "}";
  return oss.str();
}

// Handles `GET /v1/status` for Strata Desktop worker discovery/health probes.
inline HttpResponse handle_desktop_status_request(const HttpRequest& req,
                                                  const StrataDesktopStatusSnapshot& snap) {
  if (req.path != "/v1/status") {
    return make_json_error_response(404, "Not Found");
  }
  if (req.method != "GET") {
    return make_json_error_response(405, "Method Not Allowed: use GET /v1/status");
  }
  HttpResponse resp{};
  resp.status_code = 200;
  resp.status_text = "OK";
  resp.content_type = "application/json";
  resp.body = generate_strata_desktop_status_json(snap);
  return resp;
}

} // namespace strata::nemochonk

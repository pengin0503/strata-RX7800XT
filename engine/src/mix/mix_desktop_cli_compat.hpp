// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/mix/mix_desktop_cli_compat.hpp
// Header-only C++20 compatibility parser for Desktop App preset CLI flags
// emitted by app/host/src/lib/mixServeDesktopBridge.mjs (Track 4).

#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace strata::mix_cli {

inline constexpr uint64_t kMaxConversationCacheMib = 8192ULL;
inline constexpr uint64_t kVisionCpuAutoThresholdBytes = 22ULL * 1024ULL * 1024ULL * 1024ULL;  // 22 GiB

struct DesktopCliOptConfig {
    // "auto" | "cpu" | "gpu" (default "auto" -> resolves to "cpu" when discrete VRAM < 22 GiB).
    std::string vision_mode = "auto";
    // Conversation prefix cache budget in MiB (default 0, clamped safely to [0, 8192]).
    uint64_t conversation_cache_mib = 0;
    // "auto" | "none" | "dflash2" | "hybrid-dmtp" | "dmtp5-partial".
    std::string drafter_mode = "auto";
    // Speculative CPU expert offload: -1 = auto, 0 = off, 1 = on.
    int spec_cpu_experts = -1;
};

inline bool is_valid_vision_mode(std::string_view v) noexcept {
    return v == "auto" || v == "cpu" || v == "gpu";
}

inline bool is_valid_drafter_mode(std::string_view v) noexcept {
    return v == "auto" || v == "none" || v == "dflash2" ||
           v == "hybrid-dmtp" || v == "dmtp5-partial";
}

inline uint64_t clamp_conversation_cache_mib(uint64_t mib) noexcept {
    return std::min<uint64_t>(mib, kMaxConversationCacheMib);
}

namespace detail {

inline bool parse_strict_u64(const char* raw, uint64_t& out) noexcept {
    if (!raw || raw[0] == '\0' || raw[0] == '-' || raw[0] == '+' ||
        raw[0] == ' ' || raw[0] == '\t') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(val);
    return true;
}

inline bool require_next_arg(int i, int argc, const char* const* argv,
                             std::string_view flag, const char*& out_val,
                             std::string& err) {
    if (i + 1 >= argc || argv[i + 1] == nullptr) {
        err = "missing value for " + std::string(flag);
        return false;
    }
    out_val = argv[i + 1];
    return true;
}

}  // namespace detail

// Attempts to parse a single Desktop App compatibility CLI flag at argv[i].
// Returns:
//   1  if the flag was recognized and consumed (i is advanced past its value)
//   0  if argv[i] is not a desktop-compat flag (i and cfg untouched)
//  -1  if the flag was recognized but its value is missing or invalid (err set)
inline int try_parse_desktop_cli_flag(int& i, int argc, const char* const* argv,
                                      DesktopCliOptConfig& cfg, std::string& err) {
    if (!argv || i < 0 || i >= argc || argv[i] == nullptr) {
        return 0;
    }
    const std::string_view arg(argv[i]);

    if (arg == "--vision-mode") {
        const char* val = nullptr;
        if (!detail::require_next_arg(i, argc, argv, arg, val, err)) return -1;
        const std::string_view sv(val);
        if (!is_valid_vision_mode(sv)) {
            err = "invalid --vision-mode '" + std::string(sv) +
                  "' (expected: auto, cpu, gpu)";
            return -1;
        }
        cfg.vision_mode.assign(sv);
        ++i;
        err.clear();
        return 1;
    }

    if (arg == "--conversation-cache-mib") {
        const char* val = nullptr;
        if (!detail::require_next_arg(i, argc, argv, arg, val, err)) return -1;
        uint64_t parsed = 0;
        if (!detail::parse_strict_u64(val, parsed)) {
            err = "invalid --conversation-cache-mib '" + std::string(val) +
                  "' (expected unsigned integer MiB, clamped to [0, 8192])";
            return -1;
        }
        cfg.conversation_cache_mib = clamp_conversation_cache_mib(parsed);
        ++i;
        err.clear();
        return 1;
    }

    if (arg == "--drafter") {
        const char* val = nullptr;
        if (!detail::require_next_arg(i, argc, argv, arg, val, err)) return -1;
        const std::string_view sv(val);
        if (!is_valid_drafter_mode(sv)) {
            err = "invalid --drafter '" + std::string(sv) +
                  "' (expected: auto, none, dflash2, hybrid-dmtp, dmtp5-partial)";
            return -1;
        }
        cfg.drafter_mode.assign(sv);
        ++i;
        err.clear();
        return 1;
    }

    if (arg == "--spec-cpu") {
        const char* val = nullptr;
        if (!detail::require_next_arg(i, argc, argv, arg, val, err)) return -1;
        const std::string_view sv(val);
        if (sv == "0") {
            cfg.spec_cpu_experts = 0;
        } else if (sv == "1") {
            cfg.spec_cpu_experts = 1;
        } else {
            err = "invalid --spec-cpu '" + std::string(sv) + "' (expected: 0 or 1)";
            return -1;
        }
        ++i;
        err.clear();
        return 1;
    }

    return 0;
}

// Resolves effective vision execution device from config and discrete VRAM size.
// When vision_mode is "auto" and discrete VRAM < 22 GiB (e.g., RX 7800 XT 16 GB),
// resolves to "cpu" to preserve VRAM for hot MoE experts and long-context KV.
inline std::string_view resolve_effective_vision_mode(const DesktopCliOptConfig& cfg,
                                                      uint64_t vram_bytes) noexcept {
    if (cfg.vision_mode == "cpu") return "cpu";
    if (cfg.vision_mode == "gpu") return "gpu";
    // "auto" (and defensive fallback for unvalidated callers)
    return (vram_bytes < kVisionCpuAutoThresholdBytes) ? std::string_view("cpu")
                                                       : std::string_view("gpu");
}

}  // namespace strata::mix_cli

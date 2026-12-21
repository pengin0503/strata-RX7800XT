// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

namespace strata::mix {

// ---------------------------------------------------------------------------
// Strata 0.2.36 Port (commit cc50e591 & #10343):
//   - Linux AMDGPU/TTM 85% pinned-RAM cap from /sys/module/ttm/parameters/pages_limit
//   - cgroup v1 / v2 reclaimable page-cache parsing from memory.stat
//   - Safe pinned-RAM budget clamping (<= avail - reserve, <= 85% TTM cap)
//   - Windows WDDM 64-slab seeding batch flush guard against TDR
// Formally verified in proofs/lean/Strata0236TtmVramGuard.lean.
// ---------------------------------------------------------------------------

inline constexpr uint64_t kTtmDefaultPageSizeBytes = 4096ULL;
inline constexpr uint64_t kTtmMaxPagesSanity = (1ULL << 48);
inline constexpr uint64_t kTtmPinnedCapPercent = 85ULL;
inline constexpr uint64_t kCgroupMaxLimitSanity = (1ULL << 60);
inline constexpr uint64_t kDefaultOsReserveBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr size_t kWddmSeedingFlushBatchSlabs = 64U;
inline constexpr const char* kTtmPagesLimitSysfsPath = "/sys/module/ttm/parameters/pages_limit";

namespace detail {

constexpr bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

constexpr std::string_view trim_ascii_whitespace(std::string_view sv) noexcept {
    while (!sv.empty() && is_ascii_space(sv.front())) sv.remove_prefix(1);
    while (!sv.empty() && is_ascii_space(sv.back())) sv.remove_suffix(1);
    return sv;
}

constexpr bool parse_strict_u64(std::string_view sv, uint64_t& out) noexcept {
    sv = trim_ascii_whitespace(sv);
    if (sv.empty()) return false;
    uint64_t acc = 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (acc > (kMax - d) / 10ULL) return false;
        acc = acc * 10ULL + d;
    }
    out = acc;
    return true;
}

template <typename KeyPredicate>
constexpr uint64_t parse_memory_stat_max_key(
    std::string_view memory_stat_text, KeyPredicate&& match_key) noexcept {
    uint64_t max_val = 0;
    size_t pos = 0;
    const size_t n = memory_stat_text.size();
    while (pos < n) {
        size_t line_end = memory_stat_text.find('\n', pos);
        if (line_end == std::string_view::npos) line_end = n;
        std::string_view line = trim_ascii_whitespace(memory_stat_text.substr(pos, line_end - pos));
        pos = (line_end < n) ? (line_end + 1) : n;

        if (line.empty()) continue;
        size_t sep = 0;
        while (sep < line.size() && !is_ascii_space(line[sep])) ++sep;
        if (sep == 0 || sep >= line.size()) continue;

        const std::string_view key = line.substr(0, sep);
        if (!match_key(key)) continue;

        std::string_view val_sv = trim_ascii_whitespace(line.substr(sep));
        // Stop at the first token boundary if extra columns appear on the line.
        size_t val_end = 0;
        while (val_end < val_sv.size() && !is_ascii_space(val_sv[val_end])) ++val_end;
        if (val_end != val_sv.size()) continue;

        uint64_t v = 0;
        if (parse_strict_u64(val_sv, v) && v > max_val) {
            max_val = v;
        }
    }
    return max_val;
}

}  // namespace detail

// Overflow-safe exact 85% integer calculation: floor(limit_bytes * 85 / 100).
// Matches `ttm_cap_85` in proofs/lean/Strata0236TtmVramGuard.lean.
constexpr uint64_t ttm_cap_85_bytes(uint64_t ttm_limit_bytes) noexcept {
    const uint64_t q = ttm_limit_bytes / 100ULL;
    const uint64_t r = ttm_limit_bytes % 100ULL;
    return q * kTtmPinnedCapPercent + (r * kTtmPinnedCapPercent) / 100ULL;
}

// Parse `/sys/module/ttm/parameters/pages_limit` text into total TTM bytes.
// Rejects 0, values >= 2^48 (matching Strata 0.2.36 cc50e591), malformed text,
// and page_size multiplications that would overflow uint64_t.
constexpr uint64_t parse_ttm_pages_limit_bytes(
    std::string_view sysfs_text,
    uint64_t page_size = kTtmDefaultPageSizeBytes) noexcept {
    if (page_size == 0ULL) return 0ULL;
    uint64_t pages = 0ULL;
    if (!detail::parse_strict_u64(sysfs_text, pages)) return 0ULL;
    if (pages == 0ULL || pages >= kTtmMaxPagesSanity) return 0ULL;
    if (pages > std::numeric_limits<uint64_t>::max() / page_size) return 0ULL;
    return pages * page_size;
}

// Read Linux AMDGPU/TTM pages_limit from sysfs and return the 85% pinned-RAM cap
// in bytes (0 if unavailable or invalid).
inline uint64_t read_amdgpu_ttm_pinned_cap_bytes(
    const char* sysfs_path = kTtmPagesLimitSysfsPath,
    uint64_t page_size = kTtmDefaultPageSizeBytes) noexcept {
    if (!sysfs_path) return 0ULL;
    std::ifstream f(sysfs_path);
    if (!f.is_open()) return 0ULL;
    std::string text;
    std::getline(f, text);
    const uint64_t limit_bytes = parse_ttm_pages_limit_bytes(text, page_size);
    return ttm_cap_85_bytes(limit_bytes);
}

// Parse cgroup v2 `memory.stat` to determine reclaimable file page cache bytes.
// Matches Strata 0.2.36 cc50e591: max(inactive_file, file).
constexpr uint64_t parse_cgroup_v2_reclaimable_bytes(
    std::string_view memory_stat_text) noexcept {
    return detail::parse_memory_stat_max_key(
        memory_stat_text,
        [](std::string_view key) noexcept {
            return key == "inactive_file" || key == "file";
        });
}

// Parse cgroup v1 `memory.stat` to determine reclaimable file page cache bytes.
// Matches Strata 0.2.36 cc50e591: max(total_cache, cache, total_inactive_file, inactive_file).
constexpr uint64_t parse_cgroup_v1_reclaimable_bytes(
    std::string_view memory_stat_text) noexcept {
    return detail::parse_memory_stat_max_key(
        memory_stat_text,
        [](std::string_view key) noexcept {
            return key == "total_cache" || key == "cache" ||
                   key == "total_inactive_file" || key == "inactive_file";
        });
}

// Compute effective available bytes within a cgroup after subtracting reclaimable
// file page cache from current usage. Saturates at 0 without underflow.
constexpr uint64_t cgroup_effective_available_bytes(
    uint64_t limit_bytes,
    uint64_t current_bytes,
    uint64_t reclaimable_bytes) noexcept {
    if (limit_bytes == 0ULL || limit_bytes >= kCgroupMaxLimitSanity) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t eff_used =
        current_bytes > reclaimable_bytes ? (current_bytes - reclaimable_bytes) : 0ULL;
    return limit_bytes > eff_used ? (limit_bytes - eff_used) : 0ULL;
}

// Compute safe host-pinned RAM budget enforcing:
//   - OS headroom reserve (`avail_ram_bytes - os_reserve_bytes`, saturating at 0)
//   - Requested cap (`requested_bytes`)
//   - Linux AMDGPU/TTM 85% cap when `ttm_pages_limit_bytes > 0`
// Matches `computeSafePinnedRamBudget` in proofs/lean/Strata0236TtmVramGuard.lean.
constexpr uint64_t compute_safe_pinned_ram_budget_bytes(
    uint64_t avail_ram_bytes,
    uint64_t ttm_pages_limit_bytes,
    uint64_t requested_bytes,
    uint64_t os_reserve_bytes = kDefaultOsReserveBytes) noexcept {
    if (avail_ram_bytes <= os_reserve_bytes) return 0ULL;
    const uint64_t usable_ram = avail_ram_bytes - os_reserve_bytes;
    uint64_t budget = requested_bytes < usable_ram ? requested_bytes : usable_ram;
    if (ttm_pages_limit_bytes > 0ULL) {
        const uint64_t ttm_cap = ttm_cap_85_bytes(ttm_pages_limit_bytes);
        if (budget > ttm_cap) budget = ttm_cap;
    }
    return budget;
}

// Windows WDDM seeding batch flush guard (Strata 0.2.36 #10343):
// returns true every 64 queued slabs on Windows WDDM to prevent TDR /
// `unspecified launch failure`. Always false on non-WDDM platforms and at 0.
constexpr bool should_flush_wddm_seeding_batch(
    size_t slabs_queued,
    bool is_windows_wddm) noexcept {
    return is_windows_wddm && slabs_queued > 0U &&
           (slabs_queued % kWddmSeedingFlushBatchSlabs) == 0U;
}

}  // namespace strata::mix

// Swift T4-6: wait-sensitive 128B MALL prefetch, separate from the unconditional =2 experiment.
// Enforces <= 52 MiB safe cap for RX 7800 XT (64 MiB Infinity Cache) and overflow-safe addressing.
#pragma once
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__HIPCC__)
#define STRATA_MALL_HD __host__ __device__
#else
#define STRATA_MALL_HD
#endif

namespace strata::kernels::swift_mall {
inline constexpr unsigned kCacheLineShift = 7u;
inline constexpr unsigned long long kCacheLineBytes = 1ull << kCacheLineShift;  // 128B MALL line
inline constexpr unsigned long long kWordBytes = 4ull;
inline constexpr unsigned long long kSafeCapMiB = 52ull;
inline constexpr unsigned long long kSafeCapBytes = kSafeCapMiB << 20;          // 54,525,952 B
inline constexpr unsigned long long kSafeCapLines = kSafeCapBytes >> kCacheLineShift;

inline bool enabled(const char* mode, const char* opt) noexcept {
    return mode != nullptr && opt != nullptr
        && std::strcmp(mode, "2") == 0 && std::strcmp(opt, "1") == 0;
}

constexpr bool window(int tokens, int groups, bool batch, bool profiling, bool all_resident,
                      bool device_hits, bool pruned) noexcept {
    return tokens > 1 && groups == 1 && !batch && !profiling && !all_resident && device_hits && !pruned;
}

// Count participating CTAs, not captures, windows or cache hits. No line ownership => no count.
enum Decision : unsigned { touched, resident, ready, invalid, count };

STRATA_MALL_HD constexpr Decision decide(int entries, int capacity, uint32_t done, uint32_t ring) noexcept {
    if (entries < 0 || entries > capacity || capacity <= 0 || ring == 0u) return invalid;
    if (entries == capacity) return resident;
    return done >= ring ? ready : touched;
}

STRATA_MALL_HD constexpr bool has_word(unsigned long long line, unsigned long long bytes) noexcept {
    return bytes >= kWordBytes && line <= ((bytes - kWordBytes) >> kCacheLineShift);
}

STRATA_MALL_HD constexpr unsigned long long clamp_bytes(
        unsigned long long requested_bytes,
        unsigned long long cap_bytes = kSafeCapBytes) noexcept {
    const unsigned long long effective_cap = cap_bytes < kSafeCapBytes ? cap_bytes : kSafeCapBytes;
    return requested_bytes < effective_cap ? requested_bytes : effective_cap;
}

// Overflow-safe budget accounting across multiple prefetch ranges within <= 52 MiB.
STRATA_MALL_HD constexpr unsigned long long clamped_remaining_bytes(
        unsigned long long accumulated_bytes,
        unsigned long long range_bytes,
        unsigned long long cap_bytes = kSafeCapBytes) noexcept {
    const unsigned long long effective_cap = cap_bytes < kSafeCapBytes ? cap_bytes : kSafeCapBytes;
    if (accumulated_bytes >= effective_cap) return 0ull;
    const unsigned long long remaining = effective_cap - accumulated_bytes;
    return range_bytes < remaining ? range_bytes : remaining;
}

STRATA_MALL_HD constexpr bool has_word_capped(
        unsigned long long line,
        unsigned long long bytes,
        unsigned long long cap_bytes = kSafeCapBytes) noexcept {
    return has_word(line, clamp_bytes(bytes, cap_bytes));
}

// Overflow-safe byte offset for a 128B cache line touch (guaranteed out_offset + 4 <= bytes).
STRATA_MALL_HD constexpr bool line_offset(
        unsigned long long line,
        unsigned long long bytes,
        unsigned long long& out_offset) noexcept {
    if (!has_word(line, bytes)) return false;
    out_offset = line << kCacheLineShift;
    return true;
}

// Cap-enforced byte offset for a 128B cache line touch within <= 52 MiB MALL safe ceiling.
STRATA_MALL_HD constexpr bool line_offset_capped(
        unsigned long long line,
        unsigned long long bytes,
        unsigned long long& out_offset,
        unsigned long long cap_bytes = kSafeCapBytes) noexcept {
    return line_offset(line, clamp_bytes(bytes, cap_bytes), out_offset);
}

// Number of 128B lines containing a complete 4-byte word within [0, bytes). Overflow-safe at ULLONG_MAX.
STRATA_MALL_HD constexpr unsigned long long line_count(unsigned long long bytes) noexcept {
    return bytes < kWordBytes ? 0ull : ((bytes - kWordBytes) >> kCacheLineShift) + 1ull;
}

// Cap-enforced line count bounded by <= 52 MiB MALL safe ceiling.
STRATA_MALL_HD constexpr unsigned long long line_count_capped(
        unsigned long long bytes,
        unsigned long long cap_bytes = kSafeCapBytes) noexcept {
    return line_count(clamp_bytes(bytes, cap_bytes));
}

// Overflow-safe stride step for CTA line loops.
STRATA_MALL_HD constexpr bool next_line(
        unsigned long long line,
        unsigned long long stride,
        unsigned long long& out_next) noexcept {
    if (stride == 0ull || line > (std::numeric_limits<unsigned long long>::max)() - stride) return false;
    out_next = line + stride;
    return true;
}

// Parse STRATA_L2_PF_MIB strictly without static state: invalid/unset -> kSafeCapMiB (52), valid -> [1, 52].
constexpr unsigned long long cap_mib_from_env(const char* env_mib) noexcept {
    if (env_mib == nullptr || env_mib[0] == '\0') return kSafeCapMiB;
    unsigned long long acc = 0ull;
    for (const char* p = env_mib; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return kSafeCapMiB;
        const unsigned long long digit = static_cast<unsigned long long>(*p - '0');
        if (acc <= kSafeCapMiB) acc = acc * 10ull + digit;
    }
    if (acc == 0ull || acc > kSafeCapMiB) return kSafeCapMiB;
    return acc;
}

// Stateless byte cap parsed from STRATA_L2_PF_MIB, always within [1 MiB, 52 MiB].
constexpr unsigned long long cap_bytes_from_env(const char* env_mib) noexcept {
    return cap_mib_from_env(env_mib) << 20;
}
}  // namespace strata::kernels::swift_mall
#undef STRATA_MALL_HD

#include "strata/kernels/swift_mall_cold.hpp"

#include <cstdio>
#include <limits>

using namespace strata::kernels::swift_mall;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s\n", #x); return 1; } } while (0)

// Compile-time invariants for RX 7800 XT (gfx1101) 64 MiB MALL <= 52 MiB safe cap & 128B lines.
static_assert(kCacheLineShift == 7u);
static_assert(kCacheLineBytes == 128ull);
static_assert(kWordBytes == 4ull);
static_assert(kSafeCapMiB == 52ull);
static_assert(kSafeCapBytes == 52ull * 1024ull * 1024ull);
static_assert(kSafeCapLines == kSafeCapBytes / kCacheLineBytes);
static_assert(window(3, 1, false, false, false, true, false));
static_assert(!window(1, 1, false, false, false, true, false));
static_assert(decide(23, 24, 1, 2) == touched);
static_assert(decide(24, 24, 0, 1) == resident);
static_assert(decide(23, 24, 2, 2) == ready);
static_assert(decide(-1, 24, 0, 2) == invalid);
static_assert(clamp_bytes(100ull << 20) == kSafeCapBytes);
static_assert(clamped_remaining_bytes(kSafeCapBytes - 1024ull, 4096ull) == 1024ull);
static_assert(line_count_capped(100ull << 20) == kSafeCapLines);
static_assert(line_count_capped(100ull << 20, 3ull) == 0ull);
static_assert(cap_mib_from_env(nullptr) == 52ull);
static_assert(cap_mib_from_env("32") == 32ull);
static_assert(cap_mib_from_env("64") == 52ull);
static_assert(cap_mib_from_env("0") == 52ull);
static_assert(cap_bytes_from_env("32") == (32ull << 20));
static_assert(cap_bytes_from_env("999") == kSafeCapBytes);

int main() {
    constexpr auto kMaxU64 = (std::numeric_limits<unsigned long long>::max)();
    constexpr auto kMaxU32 = (std::numeric_limits<uint32_t>::max)();
    constexpr auto kMinInt = (std::numeric_limits<int>::min)();
    constexpr auto kMaxInt = (std::numeric_limits<int>::max)();

    // Env activation semantics (must be exact "2" and "1").
    CHECK(!enabled(nullptr, "1"));
    CHECK(!enabled("2", nullptr));
    CHECK(!enabled("2", "1abc"));
    CHECK(!enabled("2abc", "1"));
    CHECK(!enabled("1", "1"));
    CHECK(!enabled("0", "1"));
    CHECK(!enabled("2", "0"));
    CHECK(!enabled("", ""));
    CHECK(enabled("2", "1"));

    // Window eligibility invariants.
    CHECK(window(3, 1, false, false, false, true, false));
    CHECK(window(2, 1, false, false, false, true, false));
    CHECK(!window(0, 1, false, false, false, true, false));
    CHECK(!window(-1, 1, false, false, false, true, false));
    CHECK(!window(1, 1, false, false, false, true, false));
    CHECK(!window(3, 0, false, false, false, true, false));
    CHECK(!window(3, 2, false, false, false, true, false));
    CHECK(!window(3, 1, true, false, false, true, false));
    CHECK(!window(3, 1, false, true, false, true, false));
    CHECK(!window(3, 1, false, false, true, true, false));
    CHECK(!window(3, 1, false, false, false, false, false));
    CHECK(!window(3, 1, false, false, false, true, true));

    // Replay-conditioned CTA decision matrix (including boundary integers).
    CHECK(decide(23, 24, 1, 2) == touched);
    CHECK(decide(0, 24, 0, 1) == touched);
    CHECK(decide(24, 24, 0, 1) == resident);
    CHECK(decide(24, 24, kMaxU32, kMaxU32) == resident);
    CHECK(decide(23, 24, 2, 2) == ready);
    CHECK(decide(23, 24, kMaxU32, 2) == ready);
    CHECK(decide(23, 24, kMaxU32 - 1u, kMaxU32) == touched);
    CHECK(decide(23, 24, kMaxU32, kMaxU32) == ready);
    CHECK(decide(-1, 24, 0, 2) == invalid);
    CHECK(decide(kMinInt, 24, 0, 2) == invalid);
    CHECK(decide(25, 24, 0, 2) == invalid);
    CHECK(decide(kMaxInt, 24, 0, 2) == invalid);
    CHECK(decide(0, 0, 0, 2) == invalid);
    CHECK(decide(0, -1, 0, 2) == invalid);
    CHECK(decide(0, kMinInt, 0, 2) == invalid);
    CHECK(decide(0, 24, 0, 0) == invalid);

    // 4-byte word bounds on 128B cache lines (no out-of-bounds read, no overflow).
    CHECK(!has_word(0, 0));
    CHECK(!has_word(0, 3));
    CHECK(has_word(0, 4));
    CHECK(!has_word(1, 131));
    CHECK(has_word(1, 132));
    CHECK(!has_word(128, 16387));
    CHECK(has_word(128, 16388));
    CHECK(!has_word(kMaxU64, kMaxU64));
    CHECK(has_word((kMaxU64 - kWordBytes) >> kCacheLineShift, kMaxU64));
    CHECK(!has_word(((kMaxU64 - kWordBytes) >> kCacheLineShift) + 1ull, kMaxU64));

    // <= 52 MiB MALL safe cap clamping and overflow-safe budget accounting.
    CHECK(clamp_bytes(0ull) == 0ull);
    CHECK(clamp_bytes(16ull << 20) == (16ull << 20));
    CHECK(clamp_bytes(kSafeCapBytes) == kSafeCapBytes);
    CHECK(clamp_bytes(kSafeCapBytes + 1ull) == kSafeCapBytes);
    CHECK(clamp_bytes(64ull << 20) == kSafeCapBytes);
    CHECK(clamp_bytes(kMaxU64) == kSafeCapBytes);
    CHECK(clamp_bytes(40ull << 20, 32ull << 20) == (32ull << 20));
    CHECK(clamp_bytes(64ull << 20, 128ull << 20) == kSafeCapBytes);

    CHECK(clamped_remaining_bytes(0ull, 20ull << 20) == (20ull << 20));
    CHECK(clamped_remaining_bytes(40ull << 20, 20ull << 20) == (12ull << 20));
    CHECK(clamped_remaining_bytes(kSafeCapBytes, 1024ull) == 0ull);
    CHECK(clamped_remaining_bytes(kMaxU64, kMaxU64) == 0ull);
    CHECK(clamped_remaining_bytes(1024ull, kMaxU64) == kSafeCapBytes - 1024ull);
    CHECK(clamped_remaining_bytes(0ull, 64ull << 20, 128ull << 20) == kSafeCapBytes);

    // has_word_capped enforces both 4-byte tail and <= 52 MiB ceiling.
    CHECK(has_word_capped(kSafeCapLines - 1ull, kSafeCapBytes));
    CHECK(!has_word_capped(kSafeCapLines, kSafeCapBytes));
    CHECK(!has_word_capped(kSafeCapLines, 64ull << 20));
    CHECK(!has_word_capped(kSafeCapLines, kMaxU64));

    // Overflow-safe line_offset, line_offset_capped, line_count, line_count_capped, and next_line.
    unsigned long long offset = 999ull;
    CHECK(!line_offset(0ull, 3ull, offset));
    CHECK(offset == 999ull);
    CHECK(line_offset(0ull, 4ull, offset) && offset == 0ull);
    CHECK(line_offset(128ull, 16388ull, offset) && offset == 16384ull);
    CHECK(!line_offset(128ull, 16387ull, offset));
    CHECK(!line_offset(kMaxU64, kMaxU64, offset));

    offset = 777ull;
    CHECK(line_offset_capped(kSafeCapLines - 1ull, 64ull << 20, offset)
          && offset == (kSafeCapLines - 1ull) * kCacheLineBytes);
    offset = 777ull;
    CHECK(!line_offset_capped(kSafeCapLines, 64ull << 20, offset));
    CHECK(offset == 777ull);
    CHECK(!line_offset_capped(kSafeCapLines, kMaxU64, offset, kMaxU64));
    CHECK(!line_offset_capped(0ull, 64ull << 20, offset, 3ull));
    CHECK(line_offset_capped(0ull, 64ull << 20, offset, 4ull) && offset == 0ull);

    CHECK(line_count(0ull) == 0ull);
    CHECK(line_count(3ull) == 0ull);
    CHECK(line_count(4ull) == 1ull);
    CHECK(line_count(131ull) == 1ull);
    CHECK(line_count(132ull) == 2ull);
    CHECK(line_count(kSafeCapBytes) == kSafeCapLines);
    CHECK(line_count(kMaxU64) == ((kMaxU64 - kWordBytes) >> kCacheLineShift) + 1ull);

    CHECK(line_count_capped(0ull) == 0ull);
    CHECK(line_count_capped(3ull) == 0ull);
    CHECK(line_count_capped(4ull) == 1ull);
    CHECK(line_count_capped(64ull << 20) == kSafeCapLines);
    CHECK(line_count_capped(kMaxU64, kMaxU64) == kSafeCapLines);
    CHECK(line_count_capped(64ull << 20, 16ull << 20) == ((16ull << 20) >> kCacheLineShift));

    unsigned long long next = 0ull;
    CHECK(next_line(0ull, 1024ull, next) && next == 1024ull);
    CHECK(!next_line(0ull, 0ull, next));
    CHECK(!next_line(kMaxU64, 1ull, next));
    CHECK(!next_line(kMaxU64 - 5ull, 6ull, next));
    CHECK(next_line(kMaxU64 - 5ull, 5ull, next) && next == kMaxU64);

    // Stateless STRATA_L2_PF_MIB parsing.
    CHECK(cap_mib_from_env(nullptr) == 52ull);
    CHECK(cap_mib_from_env("") == 52ull);
    CHECK(cap_mib_from_env("0") == 52ull);
    CHECK(cap_mib_from_env("-10") == 52ull);
    CHECK(cap_mib_from_env("+32") == 52ull);
    CHECK(cap_mib_from_env("1") == 1ull);
    CHECK(cap_mib_from_env("000032") == 32ull);
    CHECK(cap_mib_from_env("48") == 48ull);
    CHECK(cap_mib_from_env("52") == 52ull);
    CHECK(cap_mib_from_env("53") == 52ull);
    CHECK(cap_mib_from_env("999999999999999999999999") == 52ull);
    CHECK(cap_mib_from_env("32abc") == 52ull);
    CHECK(cap_mib_from_env(" 32") == 52ull);
    CHECK(cap_bytes_from_env(nullptr) == kSafeCapBytes);
    CHECK(cap_bytes_from_env("40") == (40ull << 20));
    CHECK(cap_bytes_from_env("64") == kSafeCapBytes);

    return 0;
}

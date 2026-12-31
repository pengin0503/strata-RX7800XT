#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Native RDNA3/SM86 FFN wire formats. This is not an architecture allowlist.
// Only add a format once repack AND projection kernels implement its exact ABI.
#include "strata/artifact/gguf_block_geometry.hpp"

#include <cstdint>
#include <limits>

namespace strata::kfd::ffn_quant {

inline constexpr uint32_t kBlockElements = 256;
inline constexpr uint32_t kGgmlQ4K = static_cast<uint32_t>(quant::Type::Q4_K);
inline constexpr uint32_t kGgmlQ5K = static_cast<uint32_t>(quant::Type::Q5_K);
inline constexpr uint32_t kGgmlQ6K = static_cast<uint32_t>(quant::Type::Q6_K);
inline constexpr uint32_t kGgmlIq3Xxs = static_cast<uint32_t>(quant::Type::IQ3_XXS);
inline constexpr uint32_t kGgmlIq3S = static_cast<uint32_t>(quant::Type::IQ3_S);
enum class Family : uint8_t { none, iq3, q45, q6 };
struct Format {
    Family family{};
    uint16_t bytes{};
    constexpr bool uses_i8() const noexcept { return family == Family::iq3; }
    constexpr bool uses_fp16() const noexcept { return family == Family::q45 || family == Family::q6; }
};

[[nodiscard]] constexpr Format format(uint32_t type) noexcept {
    Family family{};
    switch (type) {
        case kGgmlIq3Xxs: case kGgmlIq3S: family = Family::iq3; break;
        case kGgmlQ4K: case kGgmlQ5K: family = Family::q45; break;
        case kGgmlQ6K: family = Family::q6; break;
        default: return {};
    }
    int elems = 0, bytes = 0;
    if (!strata::block_geometry(type, elems, bytes) ||
        elems != static_cast<int>(kBlockElements) || bytes <= 0 ||
        bytes > std::numeric_limits<uint16_t>::max()) return {};
    return {family, static_cast<uint16_t>(bytes)};
}

// Both devices' existing tile repackers implement these wire byte contracts.
static_assert(kGgmlQ4K == 12 && format(kGgmlQ4K).bytes == 144);
static_assert(kGgmlQ5K == 13 && format(kGgmlQ5K).bytes == 176);
static_assert(kGgmlQ6K == 14 && format(kGgmlQ6K).bytes == 210);
static_assert(kGgmlIq3Xxs == 18 && format(kGgmlIq3Xxs).bytes == 98);
static_assert(kGgmlIq3S == 21 && format(kGgmlIq3S).bytes == 110);
static_assert(!format(static_cast<uint32_t>(quant::Type::Q8_0)).bytes);

// Exact whole-superblock storage; zero denotes unsupported, invalid or overflowing.
[[nodiscard]] constexpr uint64_t matrix_bytes(uint32_t type, uint64_t rows, uint64_t cols) noexcept {
    const auto b = format(type).bytes;
    if (!b || !cols || cols % kBlockElements) return 0;
    const auto blocks = cols / kBlockElements;
    // The largest currently supported block is smaller than kBlockElements.
    if (blocks > std::numeric_limits<uint64_t>::max() / b) return 0;
    const auto stride = blocks * b;
    return rows <= std::numeric_limits<uint64_t>::max() / stride ? rows * stride : 0;
}

} // namespace strata::kfd::ffn_quant

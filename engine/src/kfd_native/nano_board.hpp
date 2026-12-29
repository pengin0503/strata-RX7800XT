// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "kfd_driver.hpp"
#include "nano_range.hpp"

#include <array>
#include <cmath>
#include <istream>

namespace strata::kfd::nano {

using Input = std::array<uint16_t, 768>;
using Hidden = std::array<float, 4096>;
using Output = std::array<float, 768>;

inline std::vector<uint8_t> read_slice(std::istream& model, Range r) {
    // At most one F32 projection. Never allocate the full 512-expert bank.
    if (!r.bytes || r.bytes > 768 * 4096 * sizeof(float) ||
        r.offset > uint64_t(std::numeric_limits<std::streamoff>::max()) - r.bytes)
        throw std::runtime_error("Invalid expert read range");
    std::vector<uint8_t> data(r.bytes);
    model.seekg(static_cast<std::streamoff>(r.offset));
    if (!model.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(r.bytes)))
        throw std::runtime_error("Short GGUF expert read at " + std::to_string(r.offset));
    return data;
}

inline void check_fence(const volatile uint32_t* word, uint32_t generation, uint32_t spins) {
    if (!generation || !spin_wait_gtt_seq(word, generation, spins))
        throw std::runtime_error("KFD expert dispatch timed out or invalid generation");
    if (__atomic_load_n(word, __ATOMIC_ACQUIRE) != generation)
        throw std::runtime_error("Unexpected KFD completion generation");
}

struct Comparison {
    size_t errors{};
    float max_abs{};
};

inline Comparison compare(const Output& expected, const Output& actual) {
    Comparison diff;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float delta = std::abs(expected[i] - actual[i]);
        if (!std::isfinite(delta) || delta > 1e-5f + 1e-4f * std::abs(expected[i]))
            ++diff.errors;
        diff.max_abs = std::isfinite(delta) ? std::max(diff.max_abs, delta)
                                            : std::numeric_limits<float>::infinity();
    }
    return diff;
}

} // namespace strata::kfd::nano

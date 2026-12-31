#pragma once
// SPDX-License-Identifier: MIT
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::core {
// Existing byte payload: metadata, anchor and the live tap rows.
struct Df2RelayPacket {
    size_t anchor_offset{}, taps_offset{}, row_bytes{}, capacity{};
    static constexpr Df2RelayPacket compute(size_t hidden, size_t taps, size_t max_rows) noexcept {
        constexpr auto max = std::numeric_limits<size_t>::max();
        constexpr size_t meta = 32*sizeof(int32_t);
        if (!hidden || hidden%4 || !taps || !max_rows || hidden>(max-meta)/sizeof(float)) return {};
        const size_t anchor=hidden*sizeof(float);
        if (taps>max/anchor) return {};
        const size_t row=anchor*taps, taps_offset=meta+anchor;
        if (max_rows>(max-taps_offset)/row) return {};
        return {meta,taps_offset,row,taps_offset+max_rows*row};
    }
    [[nodiscard]] constexpr size_t live_bytes(size_t rows) const noexcept {
        if (!row_bytes || !rows || rows>(capacity-taps_offset)/row_bytes) return 0;
        return taps_offset+rows*row_bytes;
    }
};
} // namespace strata::core

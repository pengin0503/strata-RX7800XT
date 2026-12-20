#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace strata::core {

namespace detail {

// Row ranges are bounded by the plan capacity. Most model geometries have
// power-of-two route width; ordinary T1 does not need a division at all.
struct ExpertPlanToken {
    int64_t width;
    int shift;
    bool single;
    ExpertPlanToken(std::int64_t k, std::int64_t entries)
        : width(k),
          shift((k > 0 && k <= std::numeric_limits<std::int32_t>::max() &&
                 std::has_single_bit(static_cast<std::uint64_t>(k)))
                    ? std::countr_zero(static_cast<std::uint64_t>(k))
                    : -1),
          single(k > 0 && k == entries) {}
    std::int32_t operator()(std::int32_t row) const {
        if (single) return 0;
        if (width <= 0) return 0;
        return (shift >= 0 && shift < 32 && row >= 0) ? (row >> shift) : static_cast<std::int32_t>(row / width);
    }
};

inline int emit_resident_expert_rows(int32_t first, const int16_t* next, const ExpertPlanToken& token,
                                     int32_t* kind, int32_t* dst, int32_t* tok, int entries) {
    for (int32_t row = first; row >= 0; row = next[row]) {
        kind[row] = 0;
        dst[entries] = row;
        tok[entries++] = token(row);
    }
    return entries;
}

}  // namespace detail
}  // namespace strata::core

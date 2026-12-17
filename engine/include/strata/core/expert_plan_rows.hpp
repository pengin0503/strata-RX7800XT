#pragma once

#include <bit>
#include <cstdint>

namespace strata::core {

namespace detail {

// Row ranges are bounded by the plan capacity. Most model geometries have
// power-of-two route width; ordinary T1 does not need a division at all.
struct ExpertPlanToken {
    int64_t width;
    int shift;
    bool single;
    ExpertPlanToken(int64_t k, int64_t entries)
        : width(k), shift(std::has_single_bit(uint64_t(k)) ? std::countr_zero(uint64_t(k)) : -1),
          single(k == entries) {}
    int32_t operator()(int32_t row) const {
        if (single) return 0;
        return shift >= 0 ? row >> shift : int32_t(row / width);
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

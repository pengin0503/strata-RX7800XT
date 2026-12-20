#pragma once
#include "strata/kernels/elementwise.hpp"
#include <cstdint>
namespace strata::core {
// The three original ranges are disjoint, with the same producer/consumer
// stream. Keep the old float4 alignment contract and preserve the old path
// for unsupported shapes. The caller owns all publication/wait ordering.
inline void copy_split_handoff(const strata::kernels::MappedCopy (&ranges)[3], void* stream, bool multi) {
    using namespace strata::kernels;
    if (multi) {
        for (const auto& c : ranges)
            multi = multi && c.dst != nullptr && c.src != nullptr &&
                    c.words > 0 && (c.words & 3) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(c.dst) & 15u) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(c.src) & 15u) == 0;
    }
    if (multi) copy_from_mapped_multi(ranges, 3, stream);
    else for (const auto& c : ranges)
        copy_from_mapped(static_cast<float*>(c.dst), static_cast<const float*>(c.src), c.words, stream);
}
}

#pragma once

#include <limits>

namespace strata::mix::bit_ops {

// The MIX and Swift host targets still compile as C++17. Preserve the
// C++20 countr_zero contract (including zero) without raising that baseline.
inline unsigned ctz32(unsigned mask) noexcept {
    static_assert(std::numeric_limits<unsigned>::digits == 32);
    if (mask == 0u) return 32u;
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_ctz(mask));
#else
    unsigned count = 0;
    while ((mask & 1u) == 0u) { ++count; mask >>= 1u; }
    return count;
#endif
}

}  // namespace strata::mix::bit_ops

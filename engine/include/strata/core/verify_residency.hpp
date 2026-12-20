#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace strata::core {
namespace detail {

// Keep the previous signed-min scan as the portable fallback. The residency
// mirror contains slot IDs (including zero) or negative "not here" markers.
inline bool any_nonresident_portable(const int32_t* r, size_t count) noexcept {
    if (r == nullptr || count == 0) return false;
    int32_t lo = 0;
    for (size_t i = 0; i < count; ++i) lo = (std::min)(lo, r[i]);
    return lo < 0;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) inline bool any_nonresident_avx2(const int32_t* r, size_t count) noexcept {
    // OR signs from the live row block; stop without touching the rest of
    // a temporarily nonresident stage. No load extends past its range.
    for (; count >= 32; r += 32, count -= 32) {
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(r));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(r + 8));
        const auto c = _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(r + 16));
        const auto d = _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(r + 24));
        const auto bits = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
        if (_mm256_movemask_ps(_mm256_castsi256_ps(bits))) return true;
    }
    return any_nonresident_portable(r, count);
}
#endif
}  // namespace detail

inline bool verify_any_nonresident(const int32_t* r, size_t count) noexcept {
    if (r == nullptr || count == 0) return false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (count >= 32 && __builtin_cpu_supports("avx2")) return detail::any_nonresident_avx2(r, count);
#endif
    return detail::any_nonresident_portable(r, count);
}

}  // namespace strata::core

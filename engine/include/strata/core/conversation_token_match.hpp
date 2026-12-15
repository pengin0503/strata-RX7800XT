#pragma once
// Exact comparison of contiguous token IDs, independent of model vocabulary.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace strata::core {

// Return the exact first mismatching index, or n. Test a short scalar head
// first to avoid paying for a whole block on unrelated prompts. For long
// shared prompts, compare bounded blocks; the mixed-width reduction is
// vectorizable without narrowing int64_t IDs or assuming SIMD support.
template<class Token>
inline size_t token_prefix_length(const int32_t* a, const Token* b, size_t n) {
    size_t i = 0;
    if constexpr (std::is_same_v<Token, int32_t> || std::is_same_v<Token, int64_t>) {
        const size_t head = std::min(n, size_t{8});
        while (i < head && int64_t(a[i]) == int64_t(b[i])) ++i;
        if (i != head) return i;
        if constexpr (std::is_same_v<Token, int32_t>) {
            constexpr size_t block = 256;
            while (n - i >= block && std::memcmp(a + i, b + i, block * sizeof(int32_t)) == 0)
                i += block;
        } else {
            constexpr size_t block = 32;
            while (n - i >= block) {
                uint64_t diff = 0;
                for (size_t j = 0; j < block; ++j)
                    diff |= uint64_t(int64_t(a[i + j])) ^ uint64_t(b[i + j]);
                if (diff != 0) break;
                i += block;
            }
        }
    }
    while (i < n && int64_t(a[i]) == int64_t(b[i])) ++i;
    return i;
}

template<class Token>
inline bool token_prefix_equal(const int32_t* a, const Token* b, size_t n) {
    if (n == 0) return true;
    if constexpr (std::is_same_v<Token, int32_t>) {
        return std::memcmp(a, b, n * sizeof(int32_t)) == 0;
    } else if constexpr (std::is_same_v<Token, int64_t>) {
        return token_prefix_length(a, b, n) == n;
    } else {
        // Preserve std::equal's original semantics for other caller types.
        return std::equal(a, a + n, b);
    }
}

// Vector overloads preserve the earlier generic comparison semantics, even
// for proxy element types such as vector<bool> (which has no data()).
template<class Token>
inline size_t token_prefix_length(const std::vector<int32_t>& a, const std::vector<Token>& b, size_t n) {
    if constexpr (std::is_same_v<Token, int32_t> || std::is_same_v<Token, int64_t>) {
        return token_prefix_length(a.data(), b.data(), n);
    } else {
        size_t i = 0;
        while (i < n && int64_t(a[i]) == int64_t(b[i])) ++i;
        return i;
    }
}

template<class Token>
inline bool token_prefix_equal(const std::vector<int32_t>& a, const std::vector<Token>& b, size_t n) {
    if constexpr (std::is_same_v<Token, int32_t> || std::is_same_v<Token, int64_t>) {
        return token_prefix_equal(a.data(), b.data(), n);
    } else {
        return std::equal(a.begin(), a.begin() + n, b.begin());
    }
}

} // namespace strata::core

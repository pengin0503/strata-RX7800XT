#pragma once
// Exact comparison of contiguous token IDs, independent of model vocabulary.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace strata::core {

template<class Token>
inline constexpr bool token_equal(int32_t a, const Token& b) noexcept {
    if constexpr (std::is_integral_v<Token> && !std::is_same_v<Token, bool>) {
        if constexpr (std::is_signed_v<Token>) {
            return static_cast<int64_t>(a) == static_cast<int64_t>(b);
        } else {
            return a >= 0 && static_cast<uint64_t>(a) == static_cast<uint64_t>(b);
        }
    } else {
        return a == b;
    }
}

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
    while (i < n && token_equal(a[i], b[i])) ++i;
    return i;
}

template<class Token>
inline bool token_prefix_equal(const int32_t* a, const Token* b, size_t n) {
    if (n == 0) return true;
    if constexpr (std::is_same_v<Token, int32_t>) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(int32_t)) return false;
        return std::memcmp(a, b, n * sizeof(int32_t)) == 0;
    } else if constexpr (std::is_same_v<Token, int64_t>) {
        return token_prefix_length(a, b, n) == n;
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (!token_equal(a[i], b[i])) return false;
        }
        return true;
    }
}

// Vector overloads preserve the earlier generic comparison semantics, even
// for proxy element types such as vector<bool> (which has no data()).
template<class Token>
inline size_t token_prefix_length(const std::vector<int32_t>& a, const std::vector<Token>& b, size_t n) {
    const size_t limit = std::min({n, a.size(), b.size()});
    if constexpr (std::is_same_v<Token, int32_t> || std::is_same_v<Token, int64_t>) {
        return token_prefix_length(a.data(), b.data(), limit);
    } else {
        size_t i = 0;
        while (i < limit && token_equal(a[i], b[i])) ++i;
        return i;
    }
}

template<class Token>
inline bool token_prefix_equal(const std::vector<int32_t>& a, const std::vector<Token>& b, size_t n) {
    if (n > a.size() || n > b.size()) return false;
    if constexpr (std::is_same_v<Token, int32_t> || std::is_same_v<Token, int64_t>) {
        return token_prefix_equal(a.data(), b.data(), n);
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (!token_equal(a[i], b[i])) return false;
        }
        return true;
    }
}

} // namespace strata::core

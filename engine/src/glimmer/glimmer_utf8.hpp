#pragma once

#include <bit>
#include <cstddef>
#include <emmintrin.h>
#include <string_view>

namespace strata::glimmer::detail {

// Validate complete RFC 3629 text. Only read full SIMD blocks within the view.
[[nodiscard, gnu::always_inline]] inline bool valid_utf8(std::string_view s) noexcept {
  size_t i = 0;
  while (i < s.size()) {
    if (s.size() - i >= 16) {
      const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.data() + i));
      const auto mask = static_cast<unsigned>(_mm_movemask_epi8(bytes));
      if (!mask) {
        i += 16;
        continue;
      }
      i += std::countr_zero(mask);
    }
    unsigned char c = s[i];
    if (c < 0x80) {
      ++i;
      continue;
    }
    do {
      if (c < 0xc2 || c > 0xf4) return false;
      const size_t n = c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
      if (s.size() - i < n) return false;
      const unsigned char second = s[i + 1];
      if ((second & 0xc0) != 0x80 ||
          (c == 0xe0 && second < 0xa0) || (c == 0xed && second >= 0xa0) ||
          (c == 0xf0 && second < 0x90) || (c == 0xf4 && second >= 0x90)) return false;
      if (n >= 3 && (s[i + 2] & 0xc0) != 0x80) return false;
      if (n == 4 && (s[i + 3] & 0xc0) != 0x80) return false;
      i += n;
      if (i == s.size()) return true;
      c = s[i];
    } while (c >= 0x80);
  }
  return true;
}

}  // namespace strata::glimmer::detail

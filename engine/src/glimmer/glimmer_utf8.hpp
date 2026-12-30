#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <emmintrin.h>
#include <string_view>

namespace strata::glimmer::detail {

// Validate complete RFC 3629 text. Only read full SIMD blocks within the view.
[[nodiscard, gnu::always_inline]] inline bool valid_utf8_reference(std::string_view s) noexcept {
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

[[nodiscard]] inline bool simd_utf8_enabled(const char* setting) noexcept {
  return setting != nullptr && std::string_view(setting) == "1";
}

[[nodiscard, gnu::always_inline]] inline __m128i utf8_gt_u8(
    __m128i a, __m128i b, __m128i sign) noexcept {
  return _mm_cmpgt_epi8(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign));
}

[[nodiscard, gnu::always_inline]] inline __m128i utf8_range_u8(
    __m128i v, uint8_t lo, uint8_t hi, __m128i sign) noexcept {
  const __m128i lo_m1 = _mm_set1_epi8(static_cast<char>(static_cast<uint8_t>(lo - 1U)));
  const __m128i hi_v = _mm_set1_epi8(static_cast<char>(hi));
  const __m128i ge = utf8_gt_u8(v, lo_m1, sign);
  const __m128i gt_hi = utf8_gt_u8(v, hi_v, sign);
  return _mm_andnot_si128(gt_hi, ge);
}

[[nodiscard, gnu::always_inline]] inline uint32_t utf8_movemask16(__m128i v) noexcept {
  return static_cast<uint32_t>(_mm_movemask_epi8(v)) & 0xFFFFu;
}

// Vectorized RFC 3629 validation. A 16-byte block computes continuation and
// lead bitmasks, requires the continuation mask to exactly equal the bytes
// required by the current and preceding blocks' leads, and checks the special
// second-byte bounds for E0/ED/F0/F4. A short scalar tail finishes the string.
[[nodiscard]] inline bool valid_utf8_simd(std::string_view s) noexcept {
  const size_t n = s.size();
  if (n < 17U) return valid_utf8_reference(s);
  const __m128i sign = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i c_e0 = _mm_set1_epi8(static_cast<char>(0xE0));
  const __m128i c_ed = _mm_set1_epi8(static_cast<char>(0xED));
  const __m128i c_f0 = _mm_set1_epi8(static_cast<char>(0xF0));
  const __m128i c_f4 = _mm_set1_epi8(static_cast<char>(0xF4));
  const __m128i c_9f = _mm_set1_epi8(static_cast<char>(0x9F));
  const __m128i c_8f = _mm_set1_epi8(static_cast<char>(0x8F));
  size_t i = 0;
  uint32_t carry = 0;
  while (i + 17U <= n) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.data() + i));
    const uint32_t non_ascii = utf8_movemask16(v);
    if (non_ascii == 0U && carry == 0U) {
      i += 16U;
      continue;
    }
    const __m128i vnext =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.data() + i + 1U));
    const uint32_t lead2 = utf8_movemask16(utf8_range_u8(v, 0xC2, 0xDF, sign));
    const uint32_t lead3 = utf8_movemask16(utf8_range_u8(v, 0xE0, 0xEF, sign));
    const uint32_t lead4 = utf8_movemask16(utf8_range_u8(v, 0xF0, 0xF4, sign));
    const uint32_t cont = utf8_movemask16(utf8_range_u8(v, 0x80, 0xBF, sign));
    if ((lead2 | lead3 | lead4 | cont) != non_ascii) return false;
    const uint32_t m_e0 = utf8_movemask16(_mm_cmpeq_epi8(v, c_e0));
    const uint32_t m_ed = utf8_movemask16(_mm_cmpeq_epi8(v, c_ed));
    const uint32_t m_f0 = utf8_movemask16(_mm_cmpeq_epi8(v, c_f0));
    const uint32_t m_f4 = utf8_movemask16(_mm_cmpeq_epi8(v, c_f4));
    if (m_e0) {
      const uint32_t gt = utf8_movemask16(utf8_gt_u8(vnext, c_9f, sign));
      if ((m_e0 & ~gt) != 0U) return false;
    }
    if (m_ed) {
      const uint32_t gt = utf8_movemask16(utf8_gt_u8(vnext, c_9f, sign));
      if ((m_ed & gt) != 0U) return false;
    }
    if (m_f0) {
      const uint32_t gt = utf8_movemask16(utf8_gt_u8(vnext, c_8f, sign));
      if ((m_f0 & ~gt) != 0U) return false;
    }
    if (m_f4) {
      const uint32_t gt = utf8_movemask16(utf8_gt_u8(vnext, c_8f, sign));
      if ((m_f4 & gt) != 0U) return false;
    }
    const uint32_t req = (lead2 << 1U) | (lead3 << 1U) | (lead3 << 2U) |
                         (lead4 << 1U) | (lead4 << 2U) | (lead4 << 3U);
    if (cont != ((req & 0xFFFFu) | carry)) return false;
    carry = (req >> 16U) & 0x7U;
    i += 16U;
  }
  if (carry) {
    size_t skip = 0;
    for (unsigned b = 0; b < 3U; ++b) {
      if ((carry >> b) & 1U) {
        if (i + b >= n) return false;
        const unsigned char c = static_cast<unsigned char>(s[i + b]);
        if ((c & 0xC0U) != 0x80U) return false;
        skip = b + 1U;
      }
    }
    if (carry != ((1U << skip) - 1U)) return false;
    i += skip;
  }
  return valid_utf8_reference(s.substr(i));
}

// Default-OFF opt-in (STRATA_KFD_FAST_UTF8=1) selects the block validator.
[[nodiscard]] inline bool valid_utf8(std::string_view s, bool use_simd = false) noexcept {
  return use_simd ? valid_utf8_simd(s) : valid_utf8_reference(s);
}

}  // namespace strata::glimmer::detail

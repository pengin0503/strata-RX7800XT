#ifndef STRATA_COMMON_SAFETENSORS_CORE_HPP
#define STRATA_COMMON_SAFETENSORS_CORE_HPP

// engine/include/strata/common/safetensors_core.hpp
// Shared Safetensors shard-path safety validation, primitive dtype sizing,
// and overflow-checked tensor byte-length calculation.
//
// Pure C++17/20 header-only; zero GPU/CUDA/HIP dependencies.

#include "checked_io.hpp"

#include <cstddef>
#include <algorithm>
#include <type_traits>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace strata::common {

// ============================================================================
// Shard Filename Path-Traversal Guard
// ============================================================================

inline bool is_windows_reserved_device_name(std::string_view comp) noexcept {
  const std::size_t dot = comp.find('.');
  const std::string_view stem = (dot == std::string_view::npos) ? comp : comp.substr(0U, dot);
  if (stem.size() == 3U) {
    auto eq3 = [&](char a, char b, char c) noexcept {
      auto lower = [](char ch) noexcept {
        return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A')) : ch;
      };
      return lower(stem[0]) == a && lower(stem[1]) == b && lower(stem[2]) == c;
    };
    return eq3('c', 'o', 'n') || eq3('p', 'r', 'n') || eq3('a', 'u', 'x') || eq3('n', 'u', 'l');
  }
  if (stem.size() == 4U) {
    auto lower = [](char ch) noexcept {
      return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A')) : ch;
    };
    const char d = stem[3];
    if (d < '1' || d > '9') return false;
    const bool is_com = lower(stem[0]) == 'c' && lower(stem[1]) == 'o' && lower(stem[2]) == 'm';
    const bool is_lpt = lower(stem[0]) == 'l' && lower(stem[1]) == 'p' && lower(stem[2]) == 't';
    return is_com || is_lpt;
  }
  return false;
}

inline bool is_safe_shard_filename(std::string_view name) noexcept {
  constexpr std::size_t kMaxShardFilenameBytes = 4096U;
  if (name.empty() || name.size() > kMaxShardFilenameBytes) return false;
  if (name.front() == '/' || name.front() == '\\') return false;
  for (char ch : name) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c < 0x20U || c == 0x7FU || ch == '\\' || ch == ':') return false;
  }

  // Reject empty, ".", "..", trailing dot/space, and Windows reserved device components.
  std::size_t pos = 0U;
  while (pos <= name.size()) {
    const std::size_t slash = name.find('/', pos);
    const std::string_view comp =
        (slash == std::string_view::npos)
            ? name.substr(pos)
            : name.substr(pos, slash - pos);
    if (comp.empty() || comp == "." || comp == "..") return false;
    if (comp.back() == '.' || comp.back() == ' ') return false;
    if (is_windows_reserved_device_name(comp)) return false;
    if (slash == std::string_view::npos) break;
    pos = slash + 1U;
  }
  return true;
}

// ============================================================================
// Primitive Safetensors Dtype Sizing & Exact Byte-Length Calculation
// ============================================================================

inline constexpr std::optional<uint64_t> safetensors_dtype_element_bytes(
    std::string_view dtype) noexcept {
  if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" ||
      dtype == "F8_E4M3" || dtype == "F8_E5M2" || dtype == "F8_E8M0") {
    return 1ULL;
  }
  if (dtype == "U16" || dtype == "I16" || dtype == "F16" || dtype == "BF16") {
    return 2ULL;
  }
  if (dtype == "U32" || dtype == "I32" || dtype == "F32") {
    return 4ULL;
  }
  if (dtype == "U64" || dtype == "I64" || dtype == "F64" || dtype == "C64") {
    return 8ULL;
  }
  return std::nullopt;
}

template<class Dim>
inline bool compute_exact_safetensors_byte_length(
    std::string_view dtype,
    const std::vector<Dim>& shape,
    uint64_t& out_bytes) noexcept {
  constexpr std::size_t kMaxTensorRank = 128U;
  out_bytes = 0ULL;
  if (shape.size() > kMaxTensorRank) {
    return false;
  }
  const auto elem_bytes = safetensors_dtype_element_bytes(dtype);
  if (!elem_bytes.has_value()) {
    return false;
  }

  // A zero extent makes an empty tensor independent of the order of
  // dimensions. Signed callers must still reject negative dimensions.
  bool empty = false;
  for (Dim dim : shape) {
    if constexpr (std::is_signed_v<Dim>) { if (dim < 0) return false; }
    empty |= dim == 0;
  }
  if (empty) return true;
  uint64_t elems = 1ULL;
  for (Dim dim : shape) {
    if (!checked_mul_u64(elems, static_cast<uint64_t>(dim), elems)) {
      out_bytes = 0ULL;
      return false;
    }
  }

  if (!checked_mul_u64(elems, *elem_bytes, out_bytes)) {
    out_bytes = 0ULL;
    return false;
  }
  return true;
}

inline bool compute_exact_safetensors_byte_length(std::string_view dtype,
    const std::vector<uint64_t>& shape,uint64_t& out_bytes) noexcept {
  return compute_exact_safetensors_byte_length<uint64_t>(dtype,shape,out_bytes);
}

}  // namespace strata::common

#endif  // STRATA_COMMON_SAFETENSORS_CORE_HPP

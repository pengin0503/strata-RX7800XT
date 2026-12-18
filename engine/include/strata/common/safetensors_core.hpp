#ifndef STRATA_COMMON_SAFETENSORS_CORE_HPP
#define STRATA_COMMON_SAFETENSORS_CORE_HPP

// engine/include/strata/common/safetensors_core.hpp
// Shared Safetensors shard-path safety validation, primitive dtype sizing,
// and overflow-checked tensor byte-length calculation.
//
// Pure C++17/20 header-only; zero GPU/CUDA/HIP dependencies.

#include "strata/common/checked_io.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace strata::common {

// ============================================================================
// Shard Filename Path-Traversal Guard
// ============================================================================

inline bool is_safe_shard_filename(std::string_view name) noexcept {
  if (name.empty()) return false;
  if (name.front() == '/' || name.front() == '\\') return false;
  for (char ch : name) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c < 0x20U || c == 0x7FU || ch == '\\' || ch == ':') return false;
  }

  // Reject any empty, ".", or ".." path component to prevent directory traversal.
  std::size_t pos = 0U;
  while (pos <= name.size()) {
    const std::size_t slash = name.find('/', pos);
    const std::string_view comp =
        (slash == std::string_view::npos)
            ? name.substr(pos)
            : name.substr(pos, slash - pos);
    if (comp.empty() || comp == "." || comp == "..") return false;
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

inline bool compute_exact_safetensors_byte_length(
    std::string_view dtype,
    const std::vector<uint64_t>& shape,
    uint64_t& out_bytes) noexcept {
  out_bytes = 0ULL;
  const auto elem_bytes = safetensors_dtype_element_bytes(dtype);
  if (!elem_bytes.has_value()) {
    return false;
  }

  uint64_t elems = 1ULL;
  for (uint64_t dim : shape) {
    if (!checked_mul_u64(elems, dim, elems)) {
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

}  // namespace strata::common

#endif  // STRATA_COMMON_SAFETENSORS_CORE_HPP

#ifndef STRATA_COMMON_GGUF_WIRE_HPP
#define STRATA_COMMON_GGUF_WIRE_HPP

// engine/include/strata/common/gguf_wire.hpp
// Shared GGUF v2/v3 wire-format constants, value types, bounded binary cursor,
// header reader, string reader, and value/array skipper.
//
// Pure C++17/20 header-only; zero GPU/CUDA/HIP dependencies.

#if defined(__has_include)
#if __has_include("strata/common/checked_io.hpp")
#include "strata/common/checked_io.hpp"
#else
#include "checked_io.hpp"
#endif
#else
#include "checked_io.hpp"
#endif

#include <array>
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#if !defined(_WIN32)
#include <sys/types.h>
#endif

namespace strata::common {

// ============================================================================
// GGUF v2/v3 Wire Constants & Value Types
// ============================================================================

inline constexpr uint32_t kGgufMagic = 0x46554747U;  // "GGUF" little-endian
inline constexpr uint32_t kGgufMinSupportedVersion = 2U;
inline constexpr uint32_t kGgufMaxSupportedVersion = 3U;
inline constexpr uint64_t kGgufDefaultAlignment = 32ULL;
inline constexpr uint64_t kGgufMaxAlignment = 1ULL << 20U;  // 1 MiB power-of-2 cap
inline constexpr uint32_t kGgufMaxTensorDims = 8U;
inline constexpr uint32_t kGgufMaxArrayDepth = 8U;

enum class GgufValueType : uint32_t {
  Uint8 = 0,
  Int8 = 1,
  Uint16 = 2,
  Int16 = 3,
  Uint32 = 4,
  Int32 = 5,
  Float32 = 6,
  Bool = 7,
  String = 8,
  Array = 9,
  Uint64 = 10,
  Int64 = 11,
  Float64 = 12,
};

inline constexpr bool is_valid_gguf_value_type(uint32_t raw) noexcept {
  return raw <= static_cast<uint32_t>(GgufValueType::Float64);
}

inline constexpr uint64_t gguf_fixed_scalar_bytes(uint32_t vtype) noexcept {
  switch (vtype) {
    case 0U:
    case 1U:
    case 7U:
      return 1ULL;
    case 2U:
    case 3U:
      return 2ULL;
    case 4U:
    case 5U:
    case 6U:
      return 4ULL;
    case 10U:
    case 11U:
    case 12U:
      return 8ULL;
    default:
      return 0ULL;
  }
}

inline constexpr uint64_t gguf_fixed_scalar_bytes(GgufValueType t) noexcept {
  return gguf_fixed_scalar_bytes(static_cast<uint32_t>(t));
}

inline constexpr uint64_t min_bytes_for_gguf_value_type(GgufValueType t) noexcept {
  switch (t) {
    case GgufValueType::Uint8:
    case GgufValueType::Int8:
    case GgufValueType::Bool:
      return 1ULL;
    case GgufValueType::Uint16:
    case GgufValueType::Int16:
      return 2ULL;
    case GgufValueType::Uint32:
    case GgufValueType::Int32:
    case GgufValueType::Float32:
      return 4ULL;
    case GgufValueType::Uint64:
    case GgufValueType::Int64:
    case GgufValueType::Float64:
    case GgufValueType::String:  // minimum 8-byte length prefix
      return 8ULL;
    case GgufValueType::Array:   // minimum 4-byte elem_type + 8-byte count
      return 12ULL;
  }
  return 0ULL;
}

struct GgufHeader {
  uint32_t magic = 0U;
  uint32_t version = 0U;
  uint64_t tensor_count = 0ULL;
  uint64_t kv_count = 0ULL;
};

struct GgufCursorLimits {
  uint64_t max_string_bytes = 4ULL * 1024ULL * 1024ULL;
  uint64_t max_array_elements = 1000000ULL;
  uint64_t max_total_kv_bytes = 64ULL * 1024ULL * 1024ULL;
  uint32_t max_array_depth = kGgufMaxArrayDepth;
};

// ============================================================================
// Bounded Binary GGUF Stream Cursor (Overflow- and EOF-Checked)
// ============================================================================

class GgufCursor {
 public:
  GgufCursor(std::FILE* file,
             uint64_t file_size,
             const GgufCursorLimits& limits = GgufCursorLimits{}) noexcept
      : file_(file), file_size_(file_size), limits_(limits) {}

  // Memory-backed cursor over an already mapped/owned GGUF byte range.
  GgufCursor(const uint8_t* data,
             uint64_t file_size,
             const GgufCursorLimits& limits = GgufCursorLimits{}) noexcept
      : memory_(data), file_size_(file_size), limits_(limits) {}

  uint64_t pos() const noexcept { return pos_; }
  uint64_t file_size() const noexcept { return file_size_; }
  uint64_t remaining() const noexcept { return file_size_ - pos_; }
  const GgufCursorLimits& limits() const noexcept { return limits_; }
  bool is_memory() const noexcept { return memory_ != nullptr; }

  // Default-OFF optimization: skip short file ranges by reading from the
  // stdio buffer instead of issuing an lseek per range. Output bytes and
  // bounds checks are identical to the direct-seek path.
  void set_buffered_skip(bool enabled) noexcept { buffered_skip_ = enabled; }

  // Default-OFF optimization: read file-backed metadata through one reusable
  // buffer instead of one stdio fread per scalar/string. Callers must enable
  // this before the first read and must not share the FILE* until the cursor
  // is discarded. Output bytes, logical position and errors match the
  // unbuffered path.
  void set_buffered_read(bool enabled) noexcept {
    if (buffered_read_ == enabled || pos_ != 0ULL) return;
    buffered_read_ = enabled;
    read_buf_len_ = 0U;
    read_buf_start_ = 0ULL;
  }

  bool charge_kv_bytes(uint64_t n, std::string* err = nullptr) {
    uint64_t next = 0ULL;
    if (!checked_add_u64(kv_bytes_used_, n, next) || next > limits_.max_total_kv_bytes) {
      if (err) *err = "GGUF metadata total size exceeds safety limit";
      return false;
    }
    kv_bytes_used_ = next;
    return true;
  }

  bool read_bytes(void* dst, size_t n, std::string* err = nullptr) {
    const uint64_t n64 = static_cast<uint64_t>(n);
    if (n64 > remaining()) {
      if (err) *err = "unexpected EOF while reading GGUF binary stream";
      return false;
    }
    if (n > 0U) {
      if (!dst || (!memory_ && !file_)) {
        if (err) *err = "null buffer or GGUF file handle";
        return false;
      }
      if (memory_) {
        std::memcpy(dst, memory_ + pos_, n);
        pos_ += n64;
        return true;
      }
      if (buffered_read_) {
        size_t done = 0U;
        auto* out = static_cast<uint8_t*>(dst);
        while (done < n) {
          if (read_buf_len_ > 0U && pos_ >= read_buf_start_ &&
              pos_ < read_buf_start_ + read_buf_len_) {
            const size_t off = static_cast<size_t>(pos_ - read_buf_start_);
            const size_t avail = read_buf_len_ - off;
            const size_t need = n - done;
            const size_t take = avail < need ? avail : need;
            std::memcpy(out + done, read_buf_.data() + off, take);
            pos_ += take;
            done += take;
            if (done == n) return true;
          }
          // A bulk array/string larger than our cache should be read into
          // its destination directly. The file is already positioned at pos_
          // after the cached prefix (if any) was consumed.
          if (n - done >= kReadBufferBytes) {
            read_buf_len_ = 0U;
            read_buf_start_ = 0ULL;
            const int saved_errno = errno;
            errno = 0;
            const size_t got = std::fread(out + done, 1U, n - done, file_);
            const int read_errno = errno;
            errno = saved_errno;
            pos_ += got;
            if (got == n - done) return true;
            if (err) {
              if (std::feof(file_)) {
                *err = "unexpected EOF while reading GGUF file";
              } else if (std::ferror(file_)) {
                *err = "I/O error while reading GGUF file (errno=" +
                       std::to_string(read_errno) + ")";
              } else {
                *err = "short read from GGUF file";
              }
            }
            return false;
          }
          const uint64_t left = file_size_ - pos_;
          if (left == 0ULL) {
            if (err) *err = "unexpected EOF while reading GGUF file";
            return false;
          }
          const size_t chunk = static_cast<size_t>(
              left < kReadBufferBytes ? left : kReadBufferBytes);
          const int saved_errno = errno;
          errno = 0;
          read_buf_len_ = 0U;
          read_buf_start_ = pos_;
          const size_t got = std::fread(read_buf_.data(), 1U, chunk, file_);
          const int read_errno = errno;
          errno = saved_errno;
          if (got == 0U) {
            if (err) {
              if (std::feof(file_)) {
                *err = "unexpected EOF while reading GGUF file";
              } else if (std::ferror(file_)) {
                *err = "I/O error while reading GGUF file (errno=" +
                       std::to_string(read_errno) + ")";
              } else {
                *err = "short read from GGUF file";
              }
            }
            return false;
          }
          read_buf_len_ = got;
          if (got < n - done) {
            std::memcpy(out + done, read_buf_.data(), got);
            pos_ += got;
            read_buf_len_ = 0U;
            read_buf_start_ = 0ULL;
            if (err) {
              if (std::feof(file_)) {
                *err = "unexpected EOF while reading GGUF file";
              } else if (std::ferror(file_)) {
                *err = "I/O error while reading GGUF file (errno=" +
                       std::to_string(read_errno) + ")";
              } else {
                *err = "short read from GGUF file";
              }
            }
            return false;
          }
        }
        return true;
      }
      const int saved_errno = errno;
      errno = 0;
      const size_t got = std::fread(dst, 1U, n, file_);
      const int read_errno = errno;
      errno = saved_errno;
      if (got != n) {
        pos_ += static_cast<uint64_t>(got);
        if (err) {
          if (std::feof(file_)) {
            *err = "unexpected EOF while reading GGUF file";
          } else if (std::ferror(file_)) {
            *err = "I/O error while reading GGUF file (errno=" +
                   std::to_string(read_errno) + ")";
          } else {
            *err = "short read from GGUF file";
          }
        }
        return false;
      }
    }
    pos_ += n64;
    return true;
  }

  bool skip_bytes(uint64_t n, std::string* err = nullptr) {
    if (n > remaining()) {
      if (err) *err = "unexpected EOF while skipping GGUF binary stream";
      return false;
    }
    if (n == 0ULL) return true;
    if (memory_) {
      pos_ += n;
      return true;
    }
    if (!file_) {
      if (err) *err = "null GGUF file handle";
      return false;
    }
    if (buffered_read_) {
      if (read_buf_len_ > 0U && pos_ >= read_buf_start_ &&
          pos_ < read_buf_start_ + read_buf_len_) {
        const uint64_t avail = read_buf_start_ + read_buf_len_ - pos_;
        if (n <= avail) {
          pos_ += n;
          return true;
        }
        pos_ += avail;
        n -= avail;
        read_buf_len_ = 0U;
        read_buf_start_ = 0ULL;
        if (n == 0ULL) return true;
      } else {
        read_buf_len_ = 0U;
        read_buf_start_ = 0ULL;
      }
    }
    if (buffered_skip_ && n <= kBufferedSkipMaxBytes) {
      uint8_t scratch[4096];
      uint64_t left = n;
      while (left > 0ULL) {
        const size_t chunk = static_cast<size_t>(
            left < static_cast<uint64_t>(sizeof(scratch))
                ? left : static_cast<uint64_t>(sizeof(scratch)));
        const int saved_errno = errno;
        errno = 0;
        const size_t got = std::fread(scratch, 1U, chunk, file_);
        const int read_errno = errno;
        errno = saved_errno;
        pos_ += static_cast<uint64_t>(got);
        if (got != chunk) {
          if (err) {
            if (std::feof(file_)) {
              *err = "unexpected EOF while skipping GGUF file";
            } else if (std::ferror(file_)) {
              *err = "I/O error while skipping GGUF file (errno=" +
                     std::to_string(read_errno) + ")";
            } else {
              *err = "short read while skipping GGUF file";
            }
          }
          return false;
        }
        left -= static_cast<uint64_t>(chunk);
      }
      return true;
    }
    const int saved_errno = errno;
    errno = 0;
#if defined(_WIN32)
    if (n > static_cast<uint64_t>(std::numeric_limits<long long>::max())) {
      errno = saved_errno;
      if (err) *err = "GGUF skip offset exceeds long long range";
      return false;
    }
    const int seek_rc = _fseeki64(file_, static_cast<long long>(n), SEEK_CUR);
#else
    if (n > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
      errno = saved_errno;
      if (err) *err = "GGUF skip offset exceeds off_t range";
      return false;
    }
    const int seek_rc = ::fseeko(file_, static_cast<off_t>(n), SEEK_CUR);
#endif
    const int seek_errno = errno;
    errno = saved_errno;
    if (seek_rc != 0) {
      if (err) {
        *err = "failed to seek forward in GGUF file (errno=" +
               std::to_string(seek_errno) + ")";
      }
      return false;
    }
    pos_ += n;
    return true;
  }

  bool read_u8(uint8_t& out, std::string* err = nullptr) {
    return read_bytes(&out, 1U, err);
  }

  bool read_i8(int8_t& out, std::string* err = nullptr) {
    uint8_t raw = 0U;
    if (!read_u8(raw, err)) return false;
    out = static_cast<int8_t>(raw);
    return true;
  }

  bool read_u16(uint16_t& out, std::string* err = nullptr) {
    std::array<uint8_t, 2> b{};
    if (!read_bytes(b.data(), b.size(), err)) return false;
    out = static_cast<uint16_t>(
        static_cast<unsigned>(b[0]) | (static_cast<unsigned>(b[1]) << 8U));
    return true;
  }

  bool read_i16(int16_t& out, std::string* err = nullptr) {
    uint16_t raw = 0U;
    if (!read_u16(raw, err)) return false;
    out = static_cast<int16_t>(raw);
    return true;
  }

  bool read_u32(uint32_t& out, std::string* err = nullptr) {
    std::array<uint8_t, 4> b{};
    if (!read_bytes(b.data(), b.size(), err)) return false;
    out = static_cast<uint32_t>(b[0]) |
          (static_cast<uint32_t>(b[1]) << 8U) |
          (static_cast<uint32_t>(b[2]) << 16U) |
          (static_cast<uint32_t>(b[3]) << 24U);
    return true;
  }

  bool read_i32(int32_t& out, std::string* err = nullptr) {
    uint32_t raw = 0U;
    if (!read_u32(raw, err)) return false;
    out = static_cast<int32_t>(raw);
    return true;
  }

  bool read_u64(uint64_t& out, std::string* err = nullptr) {
    std::array<uint8_t, 8> b{};
    if (!read_bytes(b.data(), b.size(), err)) return false;
    uint64_t v = 0ULL;
    for (size_t i = 0U; i < 8U; ++i) {
      v |= (static_cast<uint64_t>(b[i]) << (8U * i));
    }
    out = v;
    return true;
  }

  bool read_i64(int64_t& out, std::string* err = nullptr) {
    uint64_t raw = 0ULL;
    if (!read_u64(raw, err)) return false;
    out = static_cast<int64_t>(raw);
    return true;
  }

  // GGUF scalar arrays are tightly packed little-endian. Read the validated
  // range in one cursor operation instead of calling read_u32/u64 per value.
  // The caller supplies an existing typed destination; no extra temporary or
  // allocation, no per-value conversion on little-endian hosts.
  template<class T>
  bool read_le_integral_array(T* out,size_t count,std::string* err=nullptr) {
    static_assert(std::is_integral<T>::value && !std::is_same<T,bool>::value &&
                  (sizeof(T)==1 || sizeof(T)==2 || sizeof(T)==4 || sizeof(T)==8),
                  "integer wire element required");
    if(count > (std::numeric_limits<size_t>::max)()/sizeof(T)) {
      if(err) *err="GGUF integer array size overflow";
      return false;
    }
    if(!read_bytes(out,count*sizeof(T),err)) return false;
    const uint16_t one=1;
    if(sizeof(T)>1 && *reinterpret_cast<const unsigned char*>(&one)!=1) {
      // Endianness conversion in place, including signed integer bit images.
      for(size_t i=0;i<count;++i) {
        auto* b=reinterpret_cast<unsigned char*>(out+i);
        std::reverse(b,b+sizeof(T));
      }
    }
    return true;
  }

  bool read_f32(float& out, std::string* err = nullptr) {
    uint32_t bits = 0U;
    if (!read_u32(bits, err)) return false;
    std::memcpy(&out, &bits, sizeof(float));
    return true;
  }

  bool read_f64(double& out, std::string* err = nullptr) {
    uint64_t bits = 0ULL;
    if (!read_u64(bits, err)) return false;
    std::memcpy(&out, &bits, sizeof(double));
    return true;
  }

  bool read_bool(bool& out, std::string* err = nullptr) {
    uint8_t raw = 0U;
    if (!read_u8(raw, err)) return false;
    if (raw > 1U) {
      if (err) *err = "invalid GGUF bool byte (expected 0 or 1)";
      return false;
    }
    out = (raw == 1U);
    return true;
  }

  bool read_header(GgufHeader& out, std::string* err = nullptr) {
    out = GgufHeader{};
    if (remaining() < 24ULL) {
      if (err) *err = "GGUF file too small (< 24-byte header)";
      return false;
    }
    if (!read_u32(out.magic, err)) return false;
    if (out.magic != kGgufMagic) {
      if (err) *err = "invalid GGUF magic (expected 'GGUF')";
      return false;
    }
    if (!read_u32(out.version, err)) return false;
    if (out.version < kGgufMinSupportedVersion ||
        out.version > kGgufMaxSupportedVersion) {
      if (err) *err = "unsupported GGUF version (expected v2 or v3)";
      return false;
    }
    if (!read_u64(out.tensor_count, err) || !read_u64(out.kv_count, err)) {
      return false;
    }
    return true;
  }

  bool read_string(std::string& out,
                   bool charge_kv_budget = true,
                   std::string* err = nullptr) {
    return read_string_bounded(out, limits_.max_string_bytes, charge_kv_budget, err);
  }

  // Apply the tighter field-specific bound before reading any payload,
  // charging its metadata budget, or reserving a string allocation.
  bool read_string_bounded(std::string& out,
                           uint64_t field_max_bytes,
                           bool charge_kv_budget = true,
                           std::string* err = nullptr) {
    uint64_t len = 0ULL;
    if (!read_u64(len, err)) return false;
    if (len > limits_.max_string_bytes) {
      if (err) *err = "GGUF string length exceeds safety bound";
      return false;
    }
    if (len > field_max_bytes) {
      if (err) *err = "GGUF string element exceeds field-specific byte cap";
      return false;
    }
    if (len > remaining()) {
      if (err) *err = "GGUF string length exceeds remaining file bytes";
      return false;
    }
    if (len > static_cast<uint64_t>(out.max_size())) {
      if (err) *err = "GGUF string length exceeds output string capacity";
      return false;
    }
    const uint64_t prev_kv_bytes_used = kv_bytes_used_;
    if (charge_kv_budget) {
      uint64_t billed_bytes = 0ULL;
      if (!checked_add_u64(len, 8ULL, billed_bytes) || !charge_kv_bytes(billed_bytes, err)) {
        if (err && err->empty()) *err = "GGUF string budget size overflow";
        return false;
      }
    }
    if (memory_) {
      // Already-bounded bytes in an immutable mapping/span: construct the
      // owned string directly instead of zero-filling and copying.
      out.assign(reinterpret_cast<const char*>(memory_ + pos_), static_cast<size_t>(len));
      pos_ += len;
      return true;
    }
    out.assign(static_cast<size_t>(len), '\0');
    if (len > 0ULL && !read_bytes(out.data(), static_cast<size_t>(len), err)) {
      kv_bytes_used_ = prev_kv_bytes_used;
      out.clear();
      return false;
    }
    return true;
  }

  bool read_array_header(uint32_t& elem_type, uint64_t& count,
                         std::string* err = nullptr) {
    if (!read_u32(elem_type, err) || !read_u64(count, err)) return false;
    if (!is_valid_gguf_value_type(elem_type)) {
      if (err) *err = "unknown GGUF array element value type";
      return false;
    }
    if (count > limits_.max_array_elements) {
      if (err) *err = "GGUF array element count exceeds safety bound";
      return false;
    }
    return true;
  }

  bool skip_array_elements(uint32_t elem_type, uint64_t count,
                           uint32_t depth = 0U,
                           std::string* err = nullptr) {
    if (!is_valid_gguf_value_type(elem_type)) {
      if (err) *err = "unknown GGUF array element value type";
      return false;
    }
    if (count > limits_.max_array_elements) {
      if (err) *err = "GGUF array element count exceeds safety bound";
      return false;
    }
    if (depth >= limits_.max_array_depth ||
        (count && limits_.max_array_depth - depth <= 1U)) {
      if (err) *err = "GGUF array nesting depth exceeds safety limit";
      return false;
    }
    if (elem_type == static_cast<uint32_t>(GgufValueType::Bool)) {
      return skip_checked_bools(count, err);
    }
    if (const uint64_t fixed_elem = gguf_fixed_scalar_bytes(elem_type);
        fixed_elem > 0ULL) {
      uint64_t skip_n = 0ULL;
      if (!checked_mul_u64(count, fixed_elem, skip_n)) {
        if (err) *err = "GGUF array payload byte size overflow";
        return false;
      }
      return skip_bytes(skip_n, err);
    }
    const uint64_t min_elem_bytes =
        min_bytes_for_gguf_value_type(static_cast<GgufValueType>(elem_type));
    uint64_t min_total_bytes = 0ULL;
    if (!checked_mul_u64(count, min_elem_bytes, min_total_bytes) ||
        min_total_bytes > remaining()) {
      if (err) *err = "GGUF array payload exceeds remaining file bytes";
      return false;
    }
    for (uint64_t i = 0ULL; i < count; ++i) {
      if (!skip_value(elem_type, depth + 1U, err)) return false;
    }
    return true;
  }

  bool skip_value(uint32_t vtype,
                  uint32_t depth = 0U,
                  std::string* err = nullptr) {
    if (depth >= limits_.max_array_depth) {
      if (err) *err = "GGUF array nesting depth exceeds safety limit";
      return false;
    }
    if (vtype == static_cast<uint32_t>(GgufValueType::Bool)) {
      return skip_checked_bools(1U, err);
    }
    if (const uint64_t fixed = gguf_fixed_scalar_bytes(vtype); fixed > 0ULL) {
      return skip_bytes(fixed, err);
    }
    if (vtype == static_cast<uint32_t>(GgufValueType::String)) {
      uint64_t len = 0ULL;
      if (!read_u64(len, err)) return false;
      if (len > limits_.max_string_bytes) {
        if (err) *err = "GGUF string length exceeds safety bound";
        return false;
      }
      return skip_bytes(len, err);
    }
    if (vtype == static_cast<uint32_t>(GgufValueType::Array)) {
      uint32_t elem_type = 0U;
      uint64_t count = 0ULL;
      if (!read_array_header(elem_type, count, err)) return false;
      return skip_array_elements(elem_type, count, depth, err);
    }
    if (err) *err = "unknown GGUF value type";
    return false;
  }

 private:
  bool skip_checked_bools(uint64_t count, std::string* err) {
    if (count > remaining()) {
      if (err) *err = "GGUF BOOL payload exceeds remaining file bytes";
      return false;
    }
    // BOOL is the only fixed-width wire scalar with invalid bit patterns.
    // Validate unknown/skipped metadata too, without one fread per element.
    auto valid = [](const uint8_t* data, size_t len) {
      for (size_t i = 0; i < len; ++i) {
        if (data[i] > 1U) return false;
      }
      return true;
    };
    if (!count) return true;
    uint8_t scratch[4096];
    while (count) {
      const size_t chunk = static_cast<size_t>(count < sizeof(scratch) ? count : sizeof(scratch));
      const uint8_t* data = scratch;
      if (memory_) {
        data = memory_ + pos_;
        pos_ += chunk;
      } else if (!read_bytes(scratch, chunk, err)) {
        return false;
      }
      if (!valid(data, chunk)) {
        if (err) *err = "invalid GGUF BOOL encoding";
        return false;
      }
      count -= chunk;
    }
    return true;
  }

  static constexpr uint64_t kBufferedSkipMaxBytes = 64ULL * 1024ULL;
  static constexpr size_t kReadBufferBytes = 16U * 1024U;
  std::FILE* file_ = nullptr;
  const uint8_t* memory_ = nullptr;
  uint64_t file_size_ = 0ULL;
  uint64_t pos_ = 0ULL;
  uint64_t kv_bytes_used_ = 0ULL;
  GgufCursorLimits limits_{};
  bool buffered_skip_ = false;
  bool buffered_read_ = false;
  std::array<uint8_t, kReadBufferBytes> read_buf_{};
  size_t read_buf_len_ = 0U;
  uint64_t read_buf_start_ = 0ULL;
};

}  // namespace strata::common

#endif  // STRATA_COMMON_GGUF_WIRE_HPP

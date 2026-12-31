#ifndef STRATA_COMMON_CHECKED_IO_HPP
#define STRATA_COMMON_CHECKED_IO_HPP

// engine/include/strata/common/checked_io.hpp
// Shared overflow-checked integer arithmetic, read-only RAII file descriptor
// (O_RDONLY | O_CLOEXEC, EINTR/short-read safe pread), and bounded binary
// stream cursor for GGUF, Safetensors, and weight loaders.
//
// Pure C++17/20 header-only; zero GPU/CUDA/HIP dependencies.

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::common {

// ============================================================================
// Overflow-Checked Unsigned Arithmetic & Alignment
// ============================================================================

inline constexpr bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    out = 0ULL;
    return false;
  }
  out = a + b;
  return true;
}

inline constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) {
    out = 0ULL;
    return false;
  }
  out = a * b;
  return true;
}

inline constexpr bool is_power_of_two_u64(uint64_t v) noexcept {
  return v != 0ULL && (v & (v - 1ULL)) == 0ULL;
}

inline constexpr bool align_up_u64_checked(uint64_t value,
                                           uint64_t alignment,
                                           uint64_t& out) noexcept {
  if (alignment == 0ULL) {
    out = 0ULL;
    return false;
  }
  if (alignment == 1ULL) {
    out = value;
    return true;
  }
  const uint64_t rem = value % alignment;
  if (rem == 0ULL) {
    out = value;
    return true;
  }
  const uint64_t pad = alignment - rem;
  return checked_add_u64(value, pad, out);
}

// ============================================================================
// Read-Only RAII File Descriptor (O_RDONLY | O_CLOEXEC, EINTR-Safe pread)
// ============================================================================

// Read the complete range from an already-authorized/open file descriptor.
// Unlike seek+read this is independent of the shared file position, so
// immutable parsed weight readers can safely serve concurrent requests.
inline bool pread_exact_fd(int fd, void* dst, size_t len, uint64_t offset) noexcept {
#if !defined(_WIN32)
  if (fd < 0) return false;
  if (len == 0U) return true;
  if (dst == nullptr) return false;

  constexpr uint64_t kMaxOff =
      static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  const uint64_t len64 = static_cast<uint64_t>(len);
  if (offset > kMaxOff || len64 > kMaxOff - offset) return false;

  auto* out = static_cast<unsigned char*>(dst);
  size_t done = 0U;
  constexpr size_t kMaxPreadChunk = 0x7ffff000U;
  while (done < len) {
    const off_t cur_off =
        static_cast<off_t>(offset + static_cast<uint64_t>(done));
    const size_t chunk = (len - done > kMaxPreadChunk) ? kMaxPreadChunk : (len - done);
    const ssize_t n = ::pread(fd, out + done, chunk, cur_off);
    if (n > 0) {
      done += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
#else
  (void)fd;
  (void)dst;
  (void)len;
  (void)offset;
  return false;
#endif
}

class RoFileDescriptor {
 public:
  RoFileDescriptor() noexcept = default;

  explicit RoFileDescriptor(const std::string& path) noexcept {
    (void)open(path);
  }

  ~RoFileDescriptor() noexcept {
    close();
  }

  RoFileDescriptor(const RoFileDescriptor&) = delete;
  RoFileDescriptor& operator=(const RoFileDescriptor&) = delete;

  RoFileDescriptor(RoFileDescriptor&& other) noexcept
      : fd_(std::exchange(other.fd_, -1)) {}

  RoFileDescriptor& operator=(RoFileDescriptor&& other) noexcept {
    if (this != &other) {
      close();
      fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
  }

  bool open(const std::string& path) noexcept {
    close();
#if !defined(_WIN32)
    if (path.empty() || path.find('\0') != std::string::npos) {
      errno = EINVAL;
      return false;
    }
    int flags = O_RDONLY;
#if defined(O_NONBLOCK)
    flags |= O_NONBLOCK;
#endif
#if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
#endif
    int new_fd = -1;
    do {
      new_fd = ::open(path.c_str(), flags);
    } while (new_fd < 0 && errno == EINTR);
    if (new_fd < 0) return false;
    struct stat st{};
    if (::fstat(new_fd,&st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
      (void)::close(new_fd);
      errno = EINVAL;
      return false;
    }
    fd_ = new_fd;
    return true;
#else
    (void)path;
    return false;
#endif
  }

  void close() noexcept {
#if !defined(_WIN32)
    if (fd_ >= 0) {
      const int saved_errno = errno;
      (void)::close(fd_);
      fd_ = -1;
      errno = saved_errno;
    }
#endif
  }

  bool valid() const noexcept { return fd_ >= 0; }
  int fd() const noexcept { return fd_; }
  int release() noexcept { return std::exchange(fd_, -1); }

  void advise_sequential() const noexcept {
#if !defined(_WIN32) && defined(POSIX_FADV_SEQUENTIAL)
    if (fd_ >= 0) {
      (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
#endif
  }

  bool file_size(uint64_t& out_size) const noexcept {
    out_size = 0ULL;
#if !defined(_WIN32)
    if (fd_ < 0) return false;
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
    out_size = static_cast<uint64_t>(st.st_size);
    return true;
#else
    return false;
#endif
  }

  bool pread_exact(void* dst, size_t len, uint64_t offset) const noexcept {
    return pread_exact_fd(fd_, dst, len, offset);
  }

 private:
  int fd_ = -1;
};

// ============================================================================
// Bounds-Checked Sequential Binary File Cursor (Backed by pread_exact)
// ============================================================================

class BoundedFileCursor {
 public:
  BoundedFileCursor(const RoFileDescriptor& file, uint64_t file_size) noexcept
      : file_(file), file_size_(file_size) {}

  uint64_t pos() const noexcept { return pos_; }
  uint64_t file_size() const noexcept { return file_size_; }
  uint64_t remaining() const noexcept { return file_size_ - pos_; }

  bool seek(uint64_t new_pos, std::string* err = nullptr) {
    if (new_pos > file_size_) {
      if (err) *err = "seek offset exceeds file size";
      return false;
    }
    pos_ = new_pos;
    return true;
  }

  bool skip(uint64_t n, std::string* err = nullptr) {
    if (n > remaining()) {
      if (err) *err = "skip exceeds remaining file bytes";
      return false;
    }
    pos_ += n;
    return true;
  }

  bool read_bytes(void* dst, size_t n, std::string* err = nullptr) {
    const uint64_t n64 = static_cast<uint64_t>(n);
    if (n64 > remaining()) {
      if (err) *err = "unexpected EOF while reading binary stream";
      return false;
    }
    if (n > 0U && dst == nullptr) {
      if (err) *err = "null destination buffer while reading binary stream";
      return false;
    }
    if (n > 0U && !file_.pread_exact(dst, n, pos_)) {
      if (err) *err = "short read from binary file";
      return false;
    }
    pos_ += n64;
    return true;
  }

  bool read_u8(uint8_t& out, std::string* err = nullptr) {
    return read_bytes(&out, 1U, err);
  }

  bool read_i8(int8_t& out, std::string* err = nullptr) {
    uint8_t raw = 0U;
    if (!read_u8(raw, err)) return false;
    std::memcpy(&out, &raw, sizeof(out));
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
    std::memcpy(&out, &raw, sizeof(out));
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
    std::memcpy(&out, &raw, sizeof(out));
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
    std::memcpy(&out, &raw, sizeof(out));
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
      if (err) *err = "invalid bool byte (expected 0 or 1)";
      return false;
    }
    out = (raw == 1U);
    return true;
  }

 private:
  const RoFileDescriptor& file_;
  uint64_t file_size_ = 0ULL;
  uint64_t pos_ = 0ULL;
};

}  // namespace strata::common

#endif  // STRATA_COMMON_CHECKED_IO_HPP

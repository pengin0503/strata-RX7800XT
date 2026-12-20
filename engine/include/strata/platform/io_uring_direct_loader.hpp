// engine/include/strata/platform/io_uring_direct_loader.hpp
// Phase 9 (Item 1): Zero-Dependency Linux io_uring + O_DIRECT + IORING_REGISTER_BUFFERS
// Async GGUF Loader for NemoChonk-Nano-95B and Qwen4.
//
// Directly targets <linux/io_uring.h> + <sys/syscall.h> + <sys/mman.h> with zero
// external library dependency (no liburing required).
//
// Guarantees:
//  - Opens model files with O_RDONLY | O_DIRECT to bypass the OS page cache; if the
//    underlying filesystem rejects O_DIRECT (e.g. tmpfs in CI), falls back cleanly to
//    O_RDONLY + posix_fadvise(..., POSIX_FADV_DONTNEED) after every read.
//  - Initializes a Linux io_uring instance via SYS_io_uring_setup + mmap of SQ/CQ/SQE
//    rings + IORING_REGISTER_BUFFERS over 4 KiB-aligned posix_memalign staging buffers.
//  - If io_uring_setup is blocked (ENOSYS / EPERM / EACCES in sandboxed containers),
//    transparently falls back to batched pread + POSIX_FADV_DONTNEED with the exact
//    same submit_read_batch API and page-cache-bypass behavior.
//  - Handles arbitrary unaligned offsets and lengths by internally rounding to 4 KiB
//    boundaries, chunking oversized reads across registered buffers, and copying the
//    exact requested slices to caller destinations.
//  - Full RAII teardown: unregisters buffers, unmaps rings, frees staging memory, and
//    closes all file descriptors with zero leaks.

#pragma once

#include <limits>
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/io_uring.h>
#endif

namespace strata::platform {

inline constexpr size_t kDirectAlignment = 4096U;

enum class IoBackend : uint8_t {
  kNone = 0,
  kIoUring = 1,
  kPreadFallback = 2,
};

inline const char* io_backend_name(IoBackend backend) noexcept {
  switch (backend) {
    case IoBackend::kIoUring:
      return "io_uring";
    case IoBackend::kPreadFallback:
      return "pread_fallback";
    case IoBackend::kNone:
    default:
      return "none";
  }
}

struct ReadRequest {
  uint64_t offset = 0;
  void* dst = nullptr;
  size_t length = 0;
};

struct IoUringConfig {
  uint32_t queue_depth = 32U;
  uint32_t staging_buffer_count = 16U;
  size_t staging_buffer_bytes = 64U * 1024U;
  bool force_pread_fallback = false;
};

struct IoUringStats {
  IoBackend backend_used = IoBackend::kNone;
  bool o_direct_active = false;
  uint32_t registered_buffers = 0U;
  uint64_t bytes_read = 0U;
  uint64_t batches_submitted = 0U;
  uint64_t page_cache_dropped_bytes = 0U;
};

class IoUringDirectLoader {
 public:
  explicit IoUringDirectLoader(IoUringConfig cfg = {}) noexcept : cfg_(sanitize_config(cfg)) {}

  ~IoUringDirectLoader() noexcept { close(); }

  IoUringDirectLoader(const IoUringDirectLoader&) = delete;
  IoUringDirectLoader& operator=(const IoUringDirectLoader&) = delete;

  IoUringDirectLoader(IoUringDirectLoader&& other) noexcept { move_from(std::move(other)); }

  IoUringDirectLoader& operator=(IoUringDirectLoader&& other) noexcept {
    if (this != &other) {
      close();
      move_from(std::move(other));
    }
    return *this;
  }

  /// Open a file for direct / page-cache-bypassed batched reads.
  bool open(const std::string& path, std::string* err = nullptr) {
    close();

    if (path.empty()) {
      set_error(err, "IoUringDirectLoader::open: empty file path");
      return false;
    }

    int fd = -1;
    bool direct_ok = false;

#ifdef O_DIRECT
    fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd >= 0) {
      direct_ok = true;
    } else if (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM) {
      fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      direct_ok = false;
    }
#else
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    direct_ok = false;
#endif

    if (fd < 0) {
      set_error(err, "IoUringDirectLoader::open: failed to open '" + path + "': " +
                         std::strerror(errno));
      return false;
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      const int saved_errno = errno;
      ::close(fd);
      set_error(err, "IoUringDirectLoader::open: fstat failed: " +
                         std::string(std::strerror(saved_errno)));
      return false;
    }

    if (!S_ISREG(st.st_mode)) {
      ::close(fd);
      set_error(err, "IoUringDirectLoader::open: path is not a regular file");
      return false;
    }

    fd_ = fd;
    path_ = path;
    ring_poisoned_ = false;
    file_size_ = st.st_size > 0 ? static_cast<uint64_t>(st.st_size) : 0ULL;
    stats_ = IoUringStats{};
    stats_.o_direct_active = direct_ok;

    if (!allocate_staging_buffers(err)) {
      close();
      return false;
    }

    if (!cfg_.force_pread_fallback && init_io_uring()) {
      stats_.backend_used = IoBackend::kIoUring;
    } else {
      stats_.backend_used = IoBackend::kPreadFallback;
    }

    return true;
  }

  /// Close file descriptor, tear down io_uring rings, unregister and free buffers.
  void close() noexcept {
    teardown_io_uring();
    free_staging_buffers();

    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    path_.clear();
    ring_poisoned_ = false;
    file_size_ = 0ULL;
  }

  [[nodiscard]] bool is_open() const noexcept { return fd_ >= 0; }
  [[nodiscard]] uint64_t file_size() const noexcept { return file_size_; }
  [[nodiscard]] const IoUringStats& stats() const noexcept { return stats_; }
  [[nodiscard]] IoBackend backend() const noexcept { return stats_.backend_used; }
  [[nodiscard]] bool o_direct_active() const noexcept { return stats_.o_direct_active; }

  /// Submit a batch of arbitrary-offset, arbitrary-length reads and wait for completion.
  bool submit_read_batch(const std::vector<ReadRequest>& reqs, std::string* err = nullptr) {
    if (fd_ < 0) {
      set_error(err, "IoUringDirectLoader::submit_read_batch: loader is not open");
      return false;
    }
    if (reqs.empty()) {
      return true;
    }

    std::vector<AlignedChunk> chunks;
    chunks.reserve(reqs.size());

    for (size_t i = 0; i < reqs.size(); ++i) {
      const ReadRequest& req = reqs[i];
      if (req.length == 0U) {
        continue;
      }
      if (req.dst == nullptr) {
        set_error(err, "IoUringDirectLoader::submit_read_batch: null destination buffer");
        return false;
      }
      if (req.offset > file_size_ || req.length > (file_size_ - req.offset)) {
        set_error(err, "IoUringDirectLoader::submit_read_batch: read extends past end of file");
        return false;
      }

      uint64_t cur_off = req.offset;
      size_t remaining = req.length;
      auto* dst_bytes = static_cast<uint8_t*>(req.dst);

      while (remaining > 0U) {
        const uint64_t aligned_off = align_down(cur_off, kDirectAlignment);
        const size_t head_pad = static_cast<size_t>(cur_off - aligned_off);
        const size_t max_payload = cfg_.staging_buffer_bytes - head_pad;
        const size_t take = (std::min)(remaining, max_payload);
        const size_t aligned_len = align_up(head_pad + take, kDirectAlignment);

        chunks.push_back(AlignedChunk{
            aligned_off,
            aligned_len,
            head_pad,
            take,
            dst_bytes,
        });

        cur_off += take;
        dst_bytes += take;
        remaining -= take;
      }
    }

    if (chunks.empty()) {
      ++stats_.batches_submitted;
      return true;
    }

    bool ok = false;
    if (stats_.backend_used == IoBackend::kIoUring) {
      ok = execute_chunks_io_uring(chunks, err);
    } else {
      ok = execute_chunks_pread(chunks, err);
    }

    if (ok) {
      ++stats_.batches_submitted;
    }
    return ok;
  }

 private:
  struct AlignedChunk {
    uint64_t aligned_off = 0U;
    size_t aligned_len = 0U;
    size_t head_pad = 0U;
    size_t copy_len = 0U;
    uint8_t* dst = nullptr;
  };

  static constexpr uint64_t align_down(uint64_t value, size_t alignment) noexcept {
    const uint64_t mask = static_cast<uint64_t>(alignment - 1U);
    return value & ~mask;
  }

  static constexpr size_t align_up(size_t value, size_t alignment) noexcept {
    const size_t mask = alignment - 1U;
    return (value + mask) & ~mask;
  }

  static IoUringConfig sanitize_config(IoUringConfig cfg) noexcept {
    if (cfg.queue_depth < 2U) {
      cfg.queue_depth = 2U;
    }
    if (cfg.queue_depth > 1024U) {
      cfg.queue_depth = 1024U;
    }
    // Round queue_depth up to a power of two for io_uring ring masks.
    uint32_t qd = 1U;
    while (qd < cfg.queue_depth) {
      qd <<= 1U;
    }
    cfg.queue_depth = qd;

    if (cfg.staging_buffer_count == 0U) {
      cfg.staging_buffer_count = 1U;
    }
    if (cfg.staging_buffer_count > cfg.queue_depth) {
      cfg.staging_buffer_count = cfg.queue_depth;
    }
    constexpr size_t kMaxStagingBufferBytes = static_cast<size_t>(1ULL << 30);
    if (cfg.staging_buffer_bytes < kDirectAlignment) {
      cfg.staging_buffer_bytes = kDirectAlignment;
    }
    if (cfg.staging_buffer_bytes > kMaxStagingBufferBytes) {
      cfg.staging_buffer_bytes = kMaxStagingBufferBytes;
    }
    cfg.staging_buffer_bytes = align_up(cfg.staging_buffer_bytes, kDirectAlignment);
    return cfg;
  }

  static void set_error(std::string* err, const std::string& msg) {
    if (err != nullptr) {
      *err = msg;
    }
  }

  bool allocate_staging_buffers(std::string* err) {
    staging_buffers_.reserve(cfg_.staging_buffer_count);
    for (uint32_t i = 0; i < cfg_.staging_buffer_count; ++i) {
      void* ptr = nullptr;
      const int rc = ::posix_memalign(&ptr, kDirectAlignment, cfg_.staging_buffer_bytes);
      if (rc != 0 || ptr == nullptr) {
        set_error(err, "IoUringDirectLoader: posix_memalign failed for staging buffer");
        return false;
      }
      staging_buffers_.push_back(ptr);
    }
    return true;
  }

  void free_staging_buffers() noexcept {
    for (void* ptr : staging_buffers_) {
      if (ptr != nullptr) {
        ::free(ptr);
      }
    }
    staging_buffers_.clear();
  }

  void drop_page_cache(uint64_t aligned_off, size_t aligned_len) noexcept {
    if (stats_.o_direct_active || fd_ < 0 || aligned_len == 0U) {
      return;
    }
#if defined(POSIX_FADV_DONTNEED)
    const int rc = ::posix_fadvise(fd_, static_cast<off_t>(aligned_off),
                                   static_cast<off_t>(aligned_len), POSIX_FADV_DONTNEED);
    if (rc == 0) {
      stats_.page_cache_dropped_bytes += static_cast<uint64_t>(aligned_len);
    }
#else
    (void)aligned_off;
    (void)aligned_len;
#endif
  }

#ifdef __linux__
#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif
#ifndef __NR_io_uring_register
#define __NR_io_uring_register 427
#endif

  static int sys_io_uring_setup(uint32_t entries, struct io_uring_params* params) noexcept {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, params));
  }

  static int sys_io_uring_enter(int ring_fd, uint32_t to_submit, uint32_t min_complete,
                                uint32_t flags) noexcept {
    return static_cast<int>(::syscall(__NR_io_uring_enter, ring_fd, to_submit, min_complete, flags,
                                      nullptr, static_cast<size_t>(0)));
  }

  static int sys_io_uring_register(int ring_fd, unsigned int opcode, const void* arg,
                                   unsigned int nr_args) noexcept {
    return static_cast<int>(::syscall(__NR_io_uring_register, ring_fd, opcode, arg, nr_args));
  }

  bool init_io_uring() noexcept {
    struct io_uring_params params {};
    const int ring_fd = sys_io_uring_setup(cfg_.queue_depth, &params);
    if (ring_fd < 0) {
      // ENOSYS / EPERM / EACCES / ENOMEM -> transparent fallback to pread.
      return false;
    }

    size_t sring_sz =
        static_cast<size_t>(params.sq_off.array) +
        static_cast<size_t>(params.sq_entries) * sizeof(uint32_t);
    size_t cring_sz =
        static_cast<size_t>(params.cq_off.cqes) +
        static_cast<size_t>(params.cq_entries) * sizeof(struct io_uring_cqe);

    const bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0U;
    if (single_mmap) {
      if (cring_sz > sring_sz) {
        sring_sz = cring_sz;
      }
      cring_sz = sring_sz;
    }

    void* sq_ptr = ::mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                          ring_fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
      ::close(ring_fd);
      return false;
    }

    void* cq_ptr = nullptr;
    if (single_mmap) {
      cq_ptr = sq_ptr;
    } else {
      cq_ptr = ::mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd,
                      IORING_OFF_CQ_RING);
      if (cq_ptr == MAP_FAILED) {
        ::munmap(sq_ptr, sring_sz);
        ::close(ring_fd);
        return false;
      }
    }

    const size_t sqes_sz =
        static_cast<size_t>(params.sq_entries) * sizeof(struct io_uring_sqe);
    void* sqes_ptr = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                            ring_fd, IORING_OFF_SQES);
    if (sqes_ptr == MAP_FAILED) {
      if (!single_mmap) {
        ::munmap(cq_ptr, cring_sz);
      }
      ::munmap(sq_ptr, sring_sz);
      ::close(ring_fd);
      return false;
    }

    ring_fd_ = ring_fd;
    single_mmap_ = single_mmap;
    sq_ring_ptr_ = sq_ptr;
    sq_ring_bytes_ = sring_sz;
    cq_ring_ptr_ = cq_ptr;
    cq_ring_bytes_ = cring_sz;
    sqes_ = static_cast<struct io_uring_sqe*>(sqes_ptr);
    sqes_bytes_ = sqes_sz;

    auto* sq_base = static_cast<uint8_t*>(sq_ptr);
    sq_head_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.head);
    sq_tail_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.tail);
    sq_ring_mask_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_mask);
    sq_ring_entries_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_entries);
    sq_array_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.array);

    auto* cq_base = static_cast<uint8_t*>(cq_ptr);
    cq_head_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.head);
    cq_tail_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.tail);
    cq_ring_mask_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_mask);
    cqes_ = reinterpret_cast<struct io_uring_cqe*>(cq_base + params.cq_off.cqes);

    // Register 4 KiB-aligned staging buffers with the kernel for zero-copy fixed reads.
    try {
      std::vector<struct iovec> iovs(staging_buffers_.size());
      for (size_t i = 0; i < staging_buffers_.size(); ++i) {
        iovs[i].iov_base = staging_buffers_[i];
        iovs[i].iov_len = cfg_.staging_buffer_bytes;
      }

      const int reg_rc = sys_io_uring_register(ring_fd_, IORING_REGISTER_BUFFERS, iovs.data(),
                                               static_cast<unsigned int>(iovs.size()));
      if (reg_rc == 0) {
        buffers_registered_ = true;
        stats_.registered_buffers = static_cast<uint32_t>(iovs.size());
      } else {
        // If RLIMIT_MEMLOCK prevents fixed buffer registration, io_uring still works
        // via IORING_OP_READ into the same 4 KiB-aligned staging buffers.
        buffers_registered_ = false;
        stats_.registered_buffers = 0U;
      }
    } catch (const std::bad_alloc&) {
      buffers_registered_ = false;
      stats_.registered_buffers = 0U;
    }

    return true;
  }

  void teardown_io_uring() noexcept {
    if (ring_fd_ >= 0 && buffers_registered_) {
      (void)sys_io_uring_register(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0U);
      buffers_registered_ = false;
    }
    if (sqes_ != nullptr) {
      ::munmap(sqes_, sqes_bytes_);
      sqes_ = nullptr;
      sqes_bytes_ = 0U;
    }
    if (cq_ring_ptr_ != nullptr && !single_mmap_) {
      ::munmap(cq_ring_ptr_, cq_ring_bytes_);
    }
    cq_ring_ptr_ = nullptr;
    cq_ring_bytes_ = 0U;

    if (sq_ring_ptr_ != nullptr) {
      ::munmap(sq_ring_ptr_, sq_ring_bytes_);
      sq_ring_ptr_ = nullptr;
      sq_ring_bytes_ = 0U;
    }
    single_mmap_ = false;

    sq_head_ = nullptr;
    sq_tail_ = nullptr;
    sq_ring_mask_ = nullptr;
    sq_ring_entries_ = nullptr;
    sq_array_ = nullptr;
    cq_head_ = nullptr;
    cq_tail_ = nullptr;
    cq_ring_mask_ = nullptr;
    cqes_ = nullptr;

    if (ring_fd_ >= 0) {
      ::close(ring_fd_);
      ring_fd_ = -1;
    }
  }

  bool execute_chunks_io_uring(const std::vector<AlignedChunk>& chunks, std::string* err) {
    if (ring_poisoned_ || ring_fd_ < 0 || sqes_ == nullptr || cqes_ == nullptr) {
      return execute_chunks_pread(chunks, err);
    }
    const size_t max_in_flight =
        (std::min)(staging_buffers_.size(), static_cast<size_t>(*sq_ring_entries_));
    const uint32_t sq_mask = *sq_ring_mask_;
    const uint32_t cq_mask = *cq_ring_mask_;

    size_t cursor = 0U;
    while (cursor < chunks.size()) {
      const size_t wave_count = (std::min)(max_in_flight, chunks.size() - cursor);

      uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
      for (size_t slot = 0; slot < wave_count; ++slot) {
        const AlignedChunk& chunk = chunks[cursor + slot];
        const uint32_t sq_idx = tail & sq_mask;
        struct io_uring_sqe& sqe = sqes_[sq_idx];
        std::memset(&sqe, 0, sizeof(sqe));

        sqe.opcode = static_cast<__u8>(buffers_registered_ ? IORING_OP_READ_FIXED : IORING_OP_READ);
        sqe.fd = fd_;
        sqe.off = chunk.aligned_off;
        sqe.addr = reinterpret_cast<uintptr_t>(staging_buffers_[slot]);
        sqe.len = static_cast<__u32>(chunk.aligned_len);
        if (buffers_registered_) {
          sqe.buf_index = static_cast<__u16>(slot);
        }
        sqe.user_data = static_cast<__u64>(slot);

        sq_array_[sq_idx] = sq_idx;
        ++tail;
      }
      __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

      const uint32_t target_sq_tail = tail;
      size_t completed = 0U;
      int first_error = 0;
      std::vector<int32_t> slot_results(wave_count, 0);

      while (completed < wave_count) {
        const uint32_t cur_sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        const uint32_t pending_submit = target_sq_tail - cur_sq_head;
        const uint32_t need = static_cast<uint32_t>(wave_count - completed);
        const int enter_rc =
            sys_io_uring_enter(ring_fd_, pending_submit, need, IORING_ENTER_GETEVENTS);
        if (enter_rc < 0) {
          if (errno == EINTR) {
            continue;
          }
          const int saved_errno = errno;
          // Poison and tear down the ring immediately so the kernel cancels/drains any
          // in-flight DMA before staging_buffers_ can ever be reused or freed.
          (void)saved_errno;
          ring_poisoned_ = true;
          teardown_io_uring();
          stats_.backend_used = IoBackend::kPreadFallback;
          return execute_chunks_pread(chunks, err);
        }

        uint32_t head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
        const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        while (head != ctail) {
          const struct io_uring_cqe& cqe = cqes_[head & cq_mask];
          const size_t slot = static_cast<size_t>(cqe.user_data);
          if (slot < wave_count) {
            slot_results[slot] = cqe.res;
            if (cqe.res < 0 && first_error == 0) {
              first_error = (cqe.res == (std::numeric_limits<int32_t>::min)())
                                ? EIO
                                : -cqe.res;
            }
            ++completed;
          }
          ++head;
        }
        __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
      }

      if (first_error != 0) {
        set_error(err, "IoUringDirectLoader: io_uring read CQE error: " +
                           std::string(std::strerror(first_error)));
        return false;
      }

      for (size_t slot = 0; slot < wave_count; ++slot) {
        const AlignedChunk& chunk = chunks[cursor + slot];
        const size_t got = static_cast<size_t>(slot_results[slot]);
        const size_t required = chunk.head_pad + chunk.copy_len;
        if (got < required) {
          // Handle rare short read by finishing the tail via pread into staging buffer.
          if (!finish_short_read_pread(chunk, slot, got, err)) {
            return false;
          }
        }

        const auto* src_bytes = static_cast<const uint8_t*>(staging_buffers_[slot]);
        std::memcpy(chunk.dst, src_bytes + chunk.head_pad, chunk.copy_len);
        stats_.bytes_read += static_cast<uint64_t>(chunk.copy_len);
        drop_page_cache(chunk.aligned_off, chunk.aligned_len);
      }

      cursor += wave_count;
    }

    return true;
  }
#else
  bool init_io_uring() noexcept { return false; }
  void teardown_io_uring() noexcept {}
  bool execute_chunks_io_uring(const std::vector<AlignedChunk>& chunks, std::string* err) {
    return execute_chunks_pread(chunks, err);
  }
#endif

  bool finish_short_read_pread(const AlignedChunk& chunk, size_t slot, size_t already_read,
                               std::string* err) {
    auto* buf = static_cast<uint8_t*>(staging_buffers_[slot]);
    const size_t required = chunk.head_pad + chunk.copy_len;
    size_t total = already_read;
    int read_fd = fd_;
    int fallback_fd = -1;
    bool using_direct = stats_.o_direct_active;

    if (using_direct) {
      // O_DIRECT requires buffer, offset, and length to be 4 KiB-aligned.
      total &= ~(kDirectAlignment - 1U);
    }

    auto close_fallback = [&]() noexcept {
      if (fallback_fd >= 0) {
        ::close(fallback_fd);
        fallback_fd = -1;
      }
    };

    while (total < required) {
      const size_t prev_total = total;
      const size_t to_read = chunk.aligned_len - total;
      const ssize_t n =
          ::pread(read_fd, buf + total, to_read, static_cast<off_t>(chunk.aligned_off + total));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        if (using_direct && errno == EINVAL && !path_.empty() && fallback_fd < 0) {
          fallback_fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
          if (fallback_fd >= 0) {
            read_fd = fallback_fd;
            using_direct = false;
            continue;
          }
        }
        const int saved_errno = errno;
        close_fallback();
        set_error(err, "IoUringDirectLoader: pread failed: " +
                           std::string(std::strerror(saved_errno)));
        return false;
      }
      if (n == 0) {
        close_fallback();
        set_error(err, "IoUringDirectLoader: unexpected EOF during read");
        return false;
      }
      total += static_cast<size_t>(n);
      if (total < required && using_direct && (total & (kDirectAlignment - 1U)) != 0U) {
        const size_t aligned_total = total & ~(kDirectAlignment - 1U);
        if (aligned_total > prev_total) {
          total = aligned_total;
        } else if (!path_.empty() && fallback_fd < 0) {
          fallback_fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
          if (fallback_fd >= 0) {
            read_fd = fallback_fd;
            using_direct = false;
          }
        }
      }
    }
    close_fallback();
    return true;
  }

  bool execute_chunks_pread(const std::vector<AlignedChunk>& chunks, std::string* err) {
    for (const AlignedChunk& chunk : chunks) {
      if (!finish_short_read_pread(chunk, 0U, 0U, err)) {
        return false;
      }
      const auto* src_bytes = static_cast<const uint8_t*>(staging_buffers_[0]);
      std::memcpy(chunk.dst, src_bytes + chunk.head_pad, chunk.copy_len);
      stats_.bytes_read += static_cast<uint64_t>(chunk.copy_len);
      drop_page_cache(chunk.aligned_off, chunk.aligned_len);
    }
    return true;
  }

  void move_from(IoUringDirectLoader&& other) noexcept {
    cfg_ = other.cfg_;
    fd_ = std::exchange(other.fd_, -1);
    path_ = std::move(other.path_);
    ring_poisoned_ = std::exchange(other.ring_poisoned_, false);
    file_size_ = std::exchange(other.file_size_, 0ULL);
    stats_ = std::exchange(other.stats_, IoUringStats{});
    staging_buffers_ = std::move(other.staging_buffers_);

#ifdef __linux__
    ring_fd_ = std::exchange(other.ring_fd_, -1);
    single_mmap_ = std::exchange(other.single_mmap_, false);
    buffers_registered_ = std::exchange(other.buffers_registered_, false);
    sq_ring_ptr_ = std::exchange(other.sq_ring_ptr_, nullptr);
    sq_ring_bytes_ = std::exchange(other.sq_ring_bytes_, 0U);
    cq_ring_ptr_ = std::exchange(other.cq_ring_ptr_, nullptr);
    cq_ring_bytes_ = std::exchange(other.cq_ring_bytes_, 0U);
    sqes_ = std::exchange(other.sqes_, nullptr);
    sqes_bytes_ = std::exchange(other.sqes_bytes_, 0U);

    sq_head_ = std::exchange(other.sq_head_, nullptr);
    sq_tail_ = std::exchange(other.sq_tail_, nullptr);
    sq_ring_mask_ = std::exchange(other.sq_ring_mask_, nullptr);
    sq_ring_entries_ = std::exchange(other.sq_ring_entries_, nullptr);
    sq_array_ = std::exchange(other.sq_array_, nullptr);
    cq_head_ = std::exchange(other.cq_head_, nullptr);
    cq_tail_ = std::exchange(other.cq_tail_, nullptr);
    cq_ring_mask_ = std::exchange(other.cq_ring_mask_, nullptr);
    cqes_ = std::exchange(other.cqes_, nullptr);
#endif
  }

  IoUringConfig cfg_{};
  int fd_ = -1;
  std::string path_;
  bool ring_poisoned_ = false;
  uint64_t file_size_ = 0ULL;
  IoUringStats stats_{};
  std::vector<void*> staging_buffers_;

#ifdef __linux__
  int ring_fd_ = -1;
  bool single_mmap_ = false;
  bool buffers_registered_ = false;
  void* sq_ring_ptr_ = nullptr;
  size_t sq_ring_bytes_ = 0U;
  void* cq_ring_ptr_ = nullptr;
  size_t cq_ring_bytes_ = 0U;
  struct io_uring_sqe* sqes_ = nullptr;
  size_t sqes_bytes_ = 0U;

  uint32_t* sq_head_ = nullptr;
  uint32_t* sq_tail_ = nullptr;
  uint32_t* sq_ring_mask_ = nullptr;
  uint32_t* sq_ring_entries_ = nullptr;
  uint32_t* sq_array_ = nullptr;
  uint32_t* cq_head_ = nullptr;
  uint32_t* cq_tail_ = nullptr;
  uint32_t* cq_ring_mask_ = nullptr;
  struct io_uring_cqe* cqes_ = nullptr;
#endif
};

}  // namespace strata::platform

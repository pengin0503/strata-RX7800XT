#pragma once

#include "nemochonk_gguf_reader.hpp"
#include "nemochonk_pinned_staging_ring.hpp"
#if __has_include("strata/platform/direct_file.hpp")
#include "strata/platform/direct_file.hpp"
#else
#include "../../include/strata/platform/direct_file.hpp"
#endif

#if defined(__has_include)
#if __has_include("strata/platform/io_uring_direct_loader.hpp")
#include "strata/platform/io_uring_direct_loader.hpp"
#define STRATA_NEMOCHONK_HAS_IO_URING_DIRECT_LOADER 1
#elif __has_include("../../include/strata/platform/io_uring_direct_loader.hpp")
#include "../../include/strata/platform/io_uring_direct_loader.hpp"
#define STRATA_NEMOCHONK_HAS_IO_URING_DIRECT_LOADER 1
#endif
#endif

#ifndef STRATA_NEMOCHONK_HAS_IO_URING_DIRECT_LOADER
#define STRATA_NEMOCHONK_HAS_IO_URING_DIRECT_LOADER 0
#endif

#include <optional>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#endif

namespace strata::nemochonk {

// ============================================================================
// Zero-Copy / O_DIRECT GGUF & Safetensors Streaming Loader Bridge
// Reuses Strata's DirectFile alignment contract (4096-byte sector alignment,
// STATX_DIOALIGN probing, O_DIRECT unbuffered reads with automatic pread
// fallback on tmpfs/non-O_DIRECT filesystems, and POSIX_FADV_DONTNEED
// page-cache hygiene) and optionally dispatches multi-tensor shard batches
// through strata::platform::IoUringDirectLoader (with IORING_REGISTER_BUFFERS)
// to enforce 0-SSD-swap discipline on a 32 GiB RAM host.
// ============================================================================

inline constexpr uint32_t kDirectBridgeDefaultAlignment =
    strata::platform::DirectFile::alignment();  // 4096 bytes

inline constexpr uint64_t kDirectBridgeDefaultRamCapBytes =
    16ULL * 1024ULL * 1024ULL;  // 16 MiB default in-flight I/O RAM cap

inline constexpr uint64_t kDirectBridgeDefaultChunkBytes =
    2ULL * 1024ULL * 1024ULL;  // 2 MiB default I/O window

struct DirectBridgeConfig {
  uint64_t configured_ram_cap_bytes = kDirectBridgeDefaultRamCapBytes;
  uint64_t io_chunk_bytes = kDirectBridgeDefaultChunkBytes;
  bool prefer_o_direct = true;
  bool evict_page_cache = true;
  bool prefer_io_uring = true;
  uint32_t io_uring_queue_depth = 64U;
  uint32_t io_uring_registered_buffers = 8U;
};

struct DirectIoStats {
  uint64_t total_bytes_read = 0;            // Logical payload bytes delivered
  uint64_t physical_bytes_read = 0;         // Sector-aligned physical bytes read from fd
  uint64_t o_direct_hit_bytes = 0;          // Physical bytes read via O_DIRECT
  uint64_t o_direct_hit_ops = 0;            // Number of O_DIRECT read operations
  uint64_t pread_fallback_bytes = 0;        // Physical bytes read via buffered pread fallback
  uint64_t pread_fallback_ops = 0;          // Number of buffered pread fallback operations
  uint64_t page_cache_evictions = 0;        // Number of POSIX_FADV_DONTNEED calls issued
  uint64_t page_cache_evicted_bytes = 0;    // Bytes covered by POSIX_FADV_DONTNEED calls
  uint64_t unaligned_head_tail_slices = 0;  // Unaligned head/tail slices extracted without full copy
  uint64_t zero_copy_direct_reads = 0;      // Aligned reads directly into caller buffer
  uint64_t staging_chunks_streamed = 0;     // Chunks streamed into PinnedStagingRing
  uint64_t current_inflight_ram_bytes = 0;  // Currently allocated/active I/O RAM bytes
  uint64_t max_inflight_ram_bytes = 0;      // High-water mark (strictly <= configured_ram_cap_bytes)
  uint64_t configured_ram_cap_bytes = 0;    // Active configured RAM cap
  bool io_uring_enabled = false;            // True when IoUringDirectLoader is active for this file
  uint32_t registered_buffers_count = 0;    // Active IORING_REGISTER_BUFFERS fixed buffer count
  uint64_t async_batch_calls = 0;           // Number of read_tensors_batch_zero_copy() calls
  uint64_t async_batch_tensors_read = 0;    // Total tensor items completed across batch calls
  uint64_t io_uring_batch_ops = 0;          // Batch read operations dispatched via IoUringDirectLoader
  uint64_t io_uring_bytes_read = 0;         // Physical bytes read via IoUringDirectLoader
};

// Format-agnostic tensor slice descriptor for both GGUF and Safetensors streaming.
struct DirectTensorSlice {
  uint64_t file_offset = 0;
  uint64_t byte_size = 0;
  uint32_t expert_id = 0;
};

// Single tensor read descriptor in a multi-tensor async batch plan.
struct AsyncBatchReadItem {
  uint64_t file_offset = 0;
  uint64_t byte_size = 0;
  void* dst = nullptr;
  uint32_t expert_id = 0;
  uint64_t user_tag = 0;
  std::optional<uint32_t> gguf_shard{}; // raw ranges are relative to the already selected file
};

// Multi-tensor GGUF / Safetensors shard read plan for zero-copy batched dispatch.
struct AsyncBatchReadPlan {
  std::vector<AsyncBatchReadItem> items;
  bool require_4k_alignment = false;  // If true, reject items not aligned to sector_alignment()
  bool bypass_page_cache = true;      // Enforce O_DIRECT / IORING_REGISTER_BUFFERS / DONTNEED hygiene

  void clear() noexcept { items.clear(); }
  bool empty() const noexcept { return items.empty(); }
  size_t size() const noexcept { return items.size(); }
  void reserve(size_t count) { items.reserve(count); }

  void add_range(uint64_t file_offset,
                 uint64_t byte_size,
                 void* dst,
                 uint32_t expert_id = 0U,
                 uint64_t user_tag = 0ULL) {
    AsyncBatchReadItem item{};
    item.file_offset = file_offset;
    item.byte_size = byte_size;
    item.dst = dst;
    item.expert_id = expert_id;
    item.user_tag = user_tag;
    items.push_back(item);
  }

  void add_gguf_tensor(const GgufParsedTensor& tensor,
                       void* dst,
                       uint32_t expert_id = 0U,
                       uint64_t user_tag = 0ULL) {
    add_range(tensor.absolute_offset, tensor.byte_size, dst, expert_id, user_tag);
    items.back().gguf_shard = tensor.shard_index;
  }

  void add_tensor_slice(const DirectTensorSlice& slice,
                        void* dst,
                        uint64_t user_tag = 0ULL) {
    add_range(slice.file_offset, slice.byte_size, dst, slice.expert_id, user_tag);
  }
};

// Telemetry summary for a single read_tensors_batch_zero_copy() execution.
struct AsyncBatchReadResult {
  size_t tensors_completed = 0;
  uint64_t total_logical_bytes = 0;
  uint64_t total_physical_bytes = 0;
  size_t zero_copy_aligned_items = 0;
  size_t unaligned_sliced_items = 0;
  bool used_io_uring = false;
  uint32_t registered_buffers_used = 0;
};

class DirectFileZeroCopyBridge {
 public:
  explicit DirectFileZeroCopyBridge(const DirectBridgeConfig& cfg = DirectBridgeConfig{}) noexcept
      : cfg_(cfg) {
    stats_.configured_ram_cap_bytes = cfg_.configured_ram_cap_bytes;
  }

  ~DirectFileZeroCopyBridge() noexcept { close(); }

  DirectFileZeroCopyBridge(const DirectFileZeroCopyBridge&) = delete;
  DirectFileZeroCopyBridge& operator=(const DirectFileZeroCopyBridge&) = delete;
  DirectFileZeroCopyBridge(DirectFileZeroCopyBridge&&) = delete;
  DirectFileZeroCopyBridge& operator=(DirectFileZeroCopyBridge&&) = delete;

  static constexpr uint32_t base_alignment() noexcept {
    return strata::platform::DirectFile::alignment();
  }

  static constexpr bool has_io_uring_direct_loader_support() noexcept {
    return STRATA_NEMOCHONK_HAS_IO_URING_DIRECT_LOADER != 0;
  }

  // Opens a GGUF or Safetensors weight file with O_DIRECT (falling back
  // transparently to buffered pread on tmpfs or filesystems without O_DIRECT)
  // and activates IoUringDirectLoader when available and enabled.
  bool open(const std::string& path, std::string* err = nullptr, uint32_t gguf_shard = 0U) {
    close();
    if (path.empty()) {
      set_err(err, "DirectFileZeroCopyBridge: empty path");
      return false;
    }

#if defined(_WIN32)
    set_err(err, "DirectFileZeroCopyBridge: POSIX/Linux build required");
    return false;
#else
    int opened_fd = -1;
    bool direct_active = false;

#if defined(O_DIRECT)
    if (cfg_.prefer_o_direct) {
      opened_fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
      if (opened_fd >= 0) {
        direct_active = true;
      } else {
        const int open_errno = errno;
        if (!is_o_direct_unsupported_errno(open_errno)) {
          set_err(err, "DirectFileZeroCopyBridge: cannot open " + path + " (" +
                           std::strerror(open_errno) + ")");
          return false;
        }
      }
    }
#endif

    if (opened_fd < 0) {
      opened_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      if (opened_fd < 0) {
        set_err(err, "DirectFileZeroCopyBridge: cannot open " + path + " (" +
                         std::strerror(errno) + ")");
        return false;
      }
      direct_active = false;
    }

    struct stat st{};
    if (::fstat(opened_fd, &st) != 0 || st.st_size < 0) {
      const int saved = errno;
      ::close(opened_fd);
      set_err(err, "DirectFileZeroCopyBridge: cannot stat " + path + " (" +
                       std::strerror(saved) + ")");
      return false;
    }

    uint32_t detected_align = base_alignment();
#if defined(__linux__) && defined(STATX_DIOALIGN)
    struct statx stx{};
    unsigned statx_mask = STATX_DIOALIGN;
#if defined(STATX_DIO_READ_ALIGN)
    statx_mask |= STATX_DIO_READ_ALIGN;
#endif
    int rc = ::statx(opened_fd, "", AT_EMPTY_PATH, statx_mask, &stx);
    if (rc != 0 && statx_mask != STATX_DIOALIGN) {
      rc = ::statx(opened_fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx);
    }
    if (rc == 0 && (stx.stx_mask & STATX_DIOALIGN) != 0U) {
      detected_align = strata::platform::round_up_sector_alignment(
          stx.stx_dio_offset_align, stx.stx_dio_mem_align);
    }
#endif

    if (cfg_.configured_ram_cap_bytes < static_cast<uint64_t>(detected_align)) {
      ::close(opened_fd);
      set_err(err, "DirectFileZeroCopyBridge: configured_ram_cap_bytes (" +
                       std::to_string(cfg_.configured_ram_cap_bytes) +
                       ") is smaller than sector alignment (" +
                       std::to_string(detected_align) + ")");
      return false;
    }

    const uint64_t requested_window =
        (cfg_.io_chunk_bytes == 0ULL)
            ? cfg_.configured_ram_cap_bytes
            : std::min(cfg_.io_chunk_bytes, cfg_.configured_ram_cap_bytes);
    const uint64_t align_u64 = static_cast<uint64_t>(detected_align);
    uint64_t aligned_window = (requested_window / align_u64) * align_u64;
    if (aligned_window < align_u64) {
      aligned_window = align_u64;
    }
    if (aligned_window > cfg_.configured_ram_cap_bytes ||
        aligned_window > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      ::close(opened_fd);
      set_err(err, "DirectFileZeroCopyBridge: invalid I/O window size for RAM cap");
      return false;
    }

#if defined(__linux__)
    (void)::posix_fadvise(opened_fd, 0, 0, POSIX_FADV_RANDOM);
#endif

    fd_ = opened_fd;
    path_ = path;
    gguf_shard_ = gguf_shard;
    file_size_ = static_cast<uint64_t>(st.st_size);
    file_dev_ = st.st_dev;
    file_ino_ = st.st_ino;
    has_file_identity_ = true;
    sector_align_ = detected_align;
    io_window_bytes_ = static_cast<size_t>(aligned_window);
    using_o_direct_ = direct_active;
    stats_.configured_ram_cap_bytes = cfg_.configured_ram_cap_bytes;

    io_uring_attempted_ = false;
    return true;
#endif
  }

  void close() noexcept {
    shutdown_io_uring_loader();
    release_bounce_buffer();
#if !defined(_WIN32)
    if (fd_ >= 0) {
#if defined(__linux__)
      if (cfg_.evict_page_cache) {
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        ++stats_.page_cache_evictions;
      }
#endif
      ::close(fd_);
      fd_ = -1;
    }
#endif
    path_.clear();
    file_size_ = 0;
    sector_align_ = base_alignment();
    io_window_bytes_ = 0;
    using_o_direct_ = false;
  }

  bool is_open() const noexcept { return fd_ >= 0; }
  bool is_using_o_direct() const noexcept { return using_o_direct_; }
  bool is_io_uring_enabled() const noexcept { return stats_.io_uring_enabled; }
  uint32_t registered_buffers_count() const noexcept { return stats_.registered_buffers_count; }
  uint64_t file_size() const noexcept { return file_size_; }
  uint32_t sector_alignment() const noexcept { return sector_align_; }
  size_t io_window_bytes() const noexcept { return io_window_bytes_; }
  uint64_t configured_ram_cap_bytes() const noexcept { return cfg_.configured_ram_cap_bytes; }
  const std::string& path() const noexcept { return path_; }
  const DirectIoStats& stats() const noexcept { return stats_; }

  void reset_stats() noexcept {
    const uint64_t cur_ram = stats_.current_inflight_ram_bytes;
    const bool uring_on = stats_.io_uring_enabled;
    const uint32_t reg_bufs = stats_.registered_buffers_count;
    stats_ = DirectIoStats{};
    stats_.configured_ram_cap_bytes = cfg_.configured_ram_cap_bytes;
    stats_.current_inflight_ram_bytes = cur_ram;
    stats_.max_inflight_ram_bytes = cur_ram;
    stats_.io_uring_enabled = uring_on;
    stats_.registered_buffers_count = reg_bufs;
  }

  // Explicitly evicts [offset, offset + length) from the OS page cache.
  void evict_page_cache(uint64_t offset, uint64_t length) noexcept {
#if defined(__linux__)
    if (fd_ < 0 || !cfg_.evict_page_cache) return;
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (offset > max_off) return;
    const uint64_t clamped_len = std::min(length, max_off - offset);
    (void)::posix_fadvise(fd_, static_cast<off_t>(offset), static_cast<off_t>(clamped_len),
                          POSIX_FADV_DONTNEED);
    ++stats_.page_cache_evictions;
    stats_.page_cache_evicted_bytes += clamped_len;
#else
    (void)offset;
    (void)length;
#endif
  }

  // Dispatches multi-tensor GGUF/Safetensors shard reads through
  // strata::platform::IoUringDirectLoader (when available and enabled) with
  // 4 KiB O_DIRECT alignment and IORING_REGISTER_BUFFERS page-cache bypass,
  // falling back cleanly to the DirectFile O_DIRECT / pread path otherwise.
  bool read_tensors_batch_zero_copy(const AsyncBatchReadPlan& plan,
                                    AsyncBatchReadResult* out_result = nullptr,
                                    std::string* err = nullptr) {
    if (out_result != nullptr) {
      *out_result = AsyncBatchReadResult{};
    }
    if (!is_open()) {
      set_err(err, "DirectFileZeroCopyBridge: file is not open");
      return false;
    }

    const uint64_t align_u64 = static_cast<uint64_t>(sector_align_);
    const uint64_t max_size_t = static_cast<uint64_t>(std::numeric_limits<size_t>::max());

    // Validate all batch items up front so partial corrupt writes are avoided.
    for (size_t i = 0; i < plan.items.size(); ++i) {
      const AsyncBatchReadItem& item = plan.items[i];
      if (item.gguf_shard && *item.gguf_shard != gguf_shard_) {
        set_err(err, "DirectFileZeroCopyBridge: GGUF tensor belongs to another shard"); return false;
      }
      if (item.byte_size == 0ULL) continue;
      if (item.dst == nullptr) {
        set_err(err, "DirectFileZeroCopyBridge: null destination buffer in batch item " +
                         std::to_string(i));
        return false;
      }
      if (item.byte_size > max_size_t) {
        set_err(err, "DirectFileZeroCopyBridge: batch item " + std::to_string(i) +
                         " exceeds addressable size_t");
        return false;
      }
      if (!validate_range(item.file_offset, item.byte_size, err)) {
        return false;
      }
      if (plan.require_4k_alignment) {
        const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(item.dst);
        const bool aligned = ((item.file_offset % align_u64) == 0ULL) &&
                             ((item.byte_size % align_u64) == 0ULL) &&
                             ((dst_addr % static_cast<uintptr_t>(sector_align_)) == 0U);
        if (!aligned) {
          set_err(err, "DirectFileZeroCopyBridge: batch item " + std::to_string(i) +
                           " violates 4 KiB O_DIRECT alignment requirement");
          return false;
        }
      }
    }

    ++stats_.async_batch_calls;

    if (plan.items.empty()) {
      if (out_result != nullptr) {
        out_result->used_io_uring = stats_.io_uring_enabled;
        out_result->registered_buffers_used = stats_.registered_buffers_count;
      }
      return true;
    }

    const uint64_t phys_before = stats_.physical_bytes_read;
    AsyncBatchReadResult local_res{};
    local_res.registered_buffers_used = stats_.registered_buffers_count;

#if STRATA_NEMOCHONK_HAS_IO_URING_DIRECT_LOADER
    if (!io_uring_attempted_) {
      io_uring_attempted_ = true;
      try_activate_io_uring_loader(path_);
    }
    if (stats_.io_uring_enabled && io_uring_loader_ != nullptr) {
      if (dispatch_batch_via_io_uring(plan, local_res, err)) {
        local_res.total_physical_bytes = stats_.physical_bytes_read - phys_before;
        local_res.used_io_uring = true;
        local_res.registered_buffers_used = stats_.registered_buffers_count;
        stats_.async_batch_tensors_read += static_cast<uint64_t>(local_res.tensors_completed);
        if (out_result != nullptr) {
          *out_result = local_res;
        }
        return true;
      }
      // If io_uring submission failed due to runtime/kernel constraints, fall
      // through cleanly to the DirectFile O_DIRECT / pread path below.
      if (err != nullptr) err->clear();
      local_res = AsyncBatchReadResult{};
    }
#endif

    // DirectFile O_DIRECT / pread fallback path (also handles mixed aligned +
    // unaligned tensor slices transparently within configured_ram_cap_bytes).
    for (const AsyncBatchReadItem& item : plan.items) {
      if (item.byte_size == 0ULL) {
        ++local_res.tensors_completed;
        continue;
      }

      const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(item.dst);
      const bool fully_aligned = ((item.file_offset % align_u64) == 0ULL) &&
                                 ((item.byte_size % align_u64) == 0ULL) &&
                                 ((dst_addr % static_cast<uintptr_t>(sector_align_)) == 0U);

      if (!read_range(item.file_offset, item.dst, static_cast<size_t>(item.byte_size), err)) {
        return false;
      }

      if (fully_aligned) {
        ++local_res.zero_copy_aligned_items;
      } else {
        ++local_res.unaligned_sliced_items;
      }
      ++local_res.tensors_completed;
      local_res.total_logical_bytes += item.byte_size;
    }

    local_res.total_physical_bytes = stats_.physical_bytes_read - phys_before;
    local_res.used_io_uring = false;
    local_res.registered_buffers_used = stats_.registered_buffers_count;
    stats_.async_batch_tensors_read += static_cast<uint64_t>(local_res.tensors_completed);

    if (out_result != nullptr) {
      *out_result = local_res;
    }
    return true;
  }

  // Reads an arbitrary [offset, offset + length) byte range into dst.
  // - If offset, length, and dst are all sector-aligned, reads directly into dst
  //   in <= configured_ram_cap_bytes chunks with ZERO bounce-buffer copy.
  // - Otherwise reads aligned sectors into the bounded bounce buffer and slices
  //   unaligned head/middle/tail bytes transparently without full-tensor copies.
  bool read_range(uint64_t offset, void* dst, size_t length, std::string* err = nullptr) {
    if (!is_open()) {
      set_err(err, "DirectFileZeroCopyBridge: file is not open");
      return false;
    }
    if (length == 0U) return true;
    if (dst == nullptr) {
      set_err(err, "DirectFileZeroCopyBridge: null destination buffer");
      return false;
    }
    if (!validate_range(offset, static_cast<uint64_t>(length), err)) {
      return false;
    }

    const uint64_t align_u64 = static_cast<uint64_t>(sector_align_);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
    const bool fully_aligned = ((offset % align_u64) == 0ULL) &&
                               ((static_cast<uint64_t>(length) % align_u64) == 0ULL) &&
                               ((dst_addr % static_cast<uintptr_t>(sector_align_)) == 0U);

    // A buffered descriptor does not need any sector-aligned bounce
    // memory. Use the caller destination and exact requested bytes.
    if (fully_aligned || !using_o_direct_) {
      uint8_t* out_ptr = static_cast<uint8_t*>(dst);
      size_t done = 0;
      while (done < length) {
        const size_t step = std::min(length - done, io_window_bytes_);
        size_t got = 0;
        if (!read_aligned_physical(offset + static_cast<uint64_t>(done), out_ptr + done, step, got,
                                   err)) {
          return false;
        }
        if (got < step) {
          set_err(err, "DirectFileZeroCopyBridge: unexpected short aligned read");
          return false;
        }
        ++stats_.zero_copy_direct_reads;
        stats_.total_bytes_read += static_cast<uint64_t>(got);
        done += got;
      }
      return true;
    }

    uint8_t* out_ptr = static_cast<uint8_t*>(dst);
    return stream_range(
        offset, static_cast<uint64_t>(length),
        [out_ptr](const uint8_t* chunk_data, size_t chunk_len, uint64_t rel_offset) -> bool {
          std::memcpy(out_ptr + static_cast<size_t>(rel_offset), chunk_data, chunk_len);
          return true;
        },
        err);
  }

  // Streams [offset, offset + length) in sector-aligned windows bounded by
  // configured_ram_cap_bytes, invoking visitor(const uint8_t* data, size_t len, uint64_t rel_off)
  // on each sliced chunk with zero full-tensor host allocation.
  template <typename ChunkVisitor>
  bool stream_range(uint64_t offset,
                    uint64_t length,
                    ChunkVisitor&& visitor,
                    std::string* err = nullptr) {
    if (!is_open()) {
      set_err(err, "DirectFileZeroCopyBridge: file is not open");
      return false;
    }
    if (length == 0ULL) return true;
    if (!validate_range(offset, length, err)) {
      return false;
    }
    if (!ensure_bounce_buffer(err)) {
      return false;
    }

    const uint64_t align_u64 = static_cast<uint64_t>(sector_align_);
    const uint64_t req_end = offset + length;
    const uint64_t aligned_start = (offset / align_u64) * align_u64;
    uint64_t aligned_end = 0ULL;
    if (!align_up_checked(req_end, align_u64, aligned_end)) {
      set_err(err, "DirectFileZeroCopyBridge: aligned_end overflow");
      return false;
    }

    if (aligned_start < offset) {
      ++stats_.unaligned_head_tail_slices;
    }
    if (aligned_end > req_end) {
      ++stats_.unaligned_head_tail_slices;
    }

    uint64_t cur_aligned = aligned_start;
    uint64_t delivered = 0ULL;

    while (delivered < length) {
      const uint64_t remaining_aligned = aligned_end - cur_aligned;
      const uint64_t active_window =
          (bounce_buf_bytes_ > 0U) ? static_cast<uint64_t>(bounce_buf_bytes_)
                                   : static_cast<uint64_t>(io_window_bytes_);
      const size_t read_len = static_cast<size_t>(std::min<uint64_t>(remaining_aligned, active_window));

      size_t got = 0;
      if (!read_aligned_physical(cur_aligned, bounce_buf_, read_len, got, err)) {
        return false;
      }
      if (got == 0U) {
        set_err(err, "DirectFileZeroCopyBridge: unexpected EOF during streaming read");
        return false;
      }

      const uint64_t win_valid_end = cur_aligned + static_cast<uint64_t>(got);
      const uint64_t slice_begin_abs = std::max(cur_aligned, offset);
      const uint64_t slice_end_abs = std::min(win_valid_end, req_end);

      if (slice_end_abs <= slice_begin_abs) {
        cur_aligned += static_cast<uint64_t>(got);
        continue;
      }

      const size_t slice_offset_in_buf = static_cast<size_t>(slice_begin_abs - cur_aligned);
      const size_t slice_len = static_cast<size_t>(slice_end_abs - slice_begin_abs);
      const uint64_t rel_offset = slice_begin_abs - offset;

      stats_.total_bytes_read += static_cast<uint64_t>(slice_len);

      if (!visitor(bounce_buf_ + slice_offset_in_buf, slice_len, rel_offset)) {
        set_err(err, "DirectFileZeroCopyBridge: chunk visitor aborted stream");
        return false;
      }

      delivered += static_cast<uint64_t>(slice_len);
      cur_aligned += static_cast<uint64_t>(got);
    }

    return true;
  }

  // Streams [file_offset, file_offset + byte_size) directly into PinnedStagingRing slots,
  // slicing unaligned head/tail bytes transparently and respecting both configured_ram_cap_bytes
  // and ring.slot_capacity_bytes() so no oversized synchronous fallbacks occur.
  bool stream_to_staging_ring(uint64_t file_offset,
                              uint64_t byte_size,
                              void* dst_device,
                              PinnedStagingRing& ring,
                              uint32_t expert_id = 0U,
                              bool defer_copies = true,
                              bool drain_after = true,
                              SwapRoundResult* aggregate_result = nullptr,
                              std::string* err = nullptr) {
    if (aggregate_result != nullptr) {
      *aggregate_result = SwapRoundResult{};
    }
    if (!is_open()) {
      set_err(err, "DirectFileZeroCopyBridge: file is not open");
      return false;
    }
    if (byte_size == 0ULL) return true;
    if (dst_device == nullptr) {
      set_err(err, "DirectFileZeroCopyBridge: null dst_device for staging stream");
      return false;
    }
    const size_t slot_cap = ring.slot_capacity_bytes();
    if (slot_cap == 0U) {
      set_err(err, "DirectFileZeroCopyBridge: PinnedStagingRing slot_capacity_bytes is 0");
      return false;
    }

    uint8_t* dst_base = static_cast<uint8_t*>(dst_device);
    std::array<SwapTransferRequest, kStagingSlotsPerBank> batch{};

    const bool ok = stream_range(
        file_offset, byte_size,
        [&](const uint8_t* chunk_data, size_t chunk_len, uint64_t rel_offset) -> bool {
          size_t pos = 0;
          while (pos < chunk_len) {
            size_t batch_count = 0;
            while (pos < chunk_len && batch_count < kStagingSlotsPerBank) {
              const size_t sub_len = std::min(chunk_len - pos, slot_cap);
              SwapTransferRequest req{};
              req.dst_device = dst_base + static_cast<size_t>(rel_offset) + pos;
              req.src_host = chunk_data + pos;
              req.src_offset = file_offset + rel_offset + static_cast<uint64_t>(pos);
              req.bytes = sub_len;
              req.expert_id = expert_id;
              req.use_offset_check = false;
              batch[batch_count++] = req;
              pos += sub_len;
              ++stats_.staging_chunks_streamed;
            }
            const SwapRoundResult r =
                ring.execute_swap_round(batch.data(), batch_count, defer_copies);
            if (aggregate_result != nullptr) {
              accumulate_round_result(*aggregate_result, r);
            }
          }
          return true;
        },
        err);

    if (ok && drain_after) {
      ring.drain_banks();
    }
    return ok;
  }

  // Convenience helper for streaming a parsed GGUF tensor directly into PinnedStagingRing.
  bool stream_gguf_tensor(const GgufParsedTensor& tensor,
                          void* dst_device,
                          PinnedStagingRing& ring,
                          uint32_t expert_id = 0U,
                          bool defer_copies = true,
                          bool drain_after = true,
                          SwapRoundResult* aggregate_result = nullptr,
                          std::string* err = nullptr) {
    if (tensor.shard_index != gguf_shard_) {
      set_err(err, "DirectFileZeroCopyBridge: GGUF tensor belongs to another shard"); return false;
    }
    return stream_to_staging_ring(tensor.absolute_offset, tensor.byte_size, dst_device, ring,
                                  expert_id, defer_copies, drain_after, aggregate_result, err);
  }

  // Convenience helper for streaming a format-agnostic (GGUF or Safetensors) tensor slice.
  bool stream_tensor_slice(const DirectTensorSlice& slice,
                           void* dst_device,
                           PinnedStagingRing& ring,
                           bool defer_copies = true,
                           bool drain_after = true,
                           SwapRoundResult* aggregate_result = nullptr,
                           std::string* err = nullptr) {
    return stream_to_staging_ring(slice.file_offset, slice.byte_size, dst_device, ring,
                                  slice.expert_id, defer_copies, drain_after, aggregate_result,
                                  err);
  }

  // Releases the internal aligned bounce buffer while keeping the file open.
  void release_bounce_buffer() noexcept {
    if (bounce_buf_ != nullptr) {
      std::free(bounce_buf_);
      bounce_buf_ = nullptr;
      if (stats_.current_inflight_ram_bytes >= bounce_buf_bytes_) {
        stats_.current_inflight_ram_bytes -= bounce_buf_bytes_;
      } else {
        stats_.current_inflight_ram_bytes = 0;
      }
      bounce_buf_bytes_ = 0;
    }
  }

 private:
  static void set_err(std::string* err, std::string msg) {
    if (err != nullptr) *err = std::move(msg);
  }

  static bool is_o_direct_unsupported_errno(int e) noexcept {
    return e == EINVAL || e == EOPNOTSUPP || e == ENOTSUP || e == ENOSYS || e == EPERM;
  }

  static bool align_up_checked(uint64_t v, uint64_t align, uint64_t& out) noexcept {
    if (align == 0ULL) return false;
    const uint64_t rem = v % align;
    if (rem == 0ULL) {
      out = v;
      return true;
    }
    const uint64_t pad = align - rem;
    if (v > std::numeric_limits<uint64_t>::max() - pad) {
      return false;
    }
    out = v + pad;
    return true;
  }

  static void accumulate_round_result(SwapRoundResult& acc, const SwapRoundResult& r) noexcept {
    acc.total_requests += r.total_requests;
    acc.direct_pinned_dma += r.direct_pinned_dma;
    acc.staged_pinned_dma += r.staged_pinned_dma;
    acc.sync_fallback_copies += r.sync_fallback_copies;
    acc.oversized_fallbacks += r.oversized_fallbacks;
    acc.alloc_fail_fallbacks += r.alloc_fail_fallbacks;
    acc.drain_sync_copies += r.drain_sync_copies;
    acc.deferred_enqueued += r.deferred_enqueued;
    acc.invalid_skipped += r.invalid_skipped;
    acc.bank_flips += r.bank_flips;
    acc.bank_waits += r.bank_waits;
    acc.any_evict_pageable = acc.any_evict_pageable || r.any_evict_pageable;
    acc.staging_allocated_this_round =
        acc.staging_allocated_this_round || r.staging_allocated_this_round;
  }

  // IoUringDirectLoader lifecycle & batched dispatch wiring.
  // Automatically activates when strata/platform/io_uring_direct_loader.hpp is
  // present and the host kernel supports io_uring; falls back cleanly to the
  // existing DirectFile O_DIRECT / pread path otherwise.
  void try_activate_io_uring_loader(const std::string& path) noexcept {
    stats_.io_uring_enabled = false;
    stats_.registered_buffers_count = 0U;
#if STRATA_NEMOCHONK_HAS_IO_URING_DIRECT_LOADER
    if (!cfg_.prefer_io_uring) return;

    const uint64_t align_u64 = static_cast<uint64_t>(sector_align_);
    const uint64_t max_bufs_by_ram = std::max<uint64_t>(1ULL, cfg_.configured_ram_cap_bytes / align_u64);
    const uint32_t req_qd = std::max<uint32_t>(2U, cfg_.io_uring_queue_depth);
    const uint32_t req_bufs = std::max<uint32_t>(1U, cfg_.io_uring_registered_buffers);
    const uint32_t bounded_bufs = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(std::min(req_bufs, req_qd)), max_bufs_by_ram));

    // Charge registered buffers within remaining configured_ram_cap_bytes, leaving room for a bounce window.
    if (stats_.current_inflight_ram_bytes >= cfg_.configured_ram_cap_bytes) return;
    const uint64_t rem_cap = cfg_.configured_ram_cap_bytes - stats_.current_inflight_ram_bytes;
    const uint64_t reserve_bounce = (bounce_buf_ == nullptr) ? align_u64 : 0ULL;
    if (rem_cap < reserve_bounce + align_u64) return;
    const uint64_t uring_budget = (bounce_buf_ == nullptr) ? (rem_cap / 2ULL) : rem_cap;
    const uint32_t max_uring_bufs = static_cast<uint32_t>(
        std::max<uint64_t>(1ULL, uring_budget / align_u64));
    const uint32_t eff_bufs = std::min(bounded_bufs, max_uring_bufs);
    uint64_t per_buf_bytes = uring_budget / static_cast<uint64_t>(eff_bufs);
    per_buf_bytes = std::min<uint64_t>(per_buf_bytes, static_cast<uint64_t>(io_window_bytes_));
    per_buf_bytes = (per_buf_bytes / align_u64) * align_u64;
    if (per_buf_bytes < align_u64) {
      per_buf_bytes = align_u64;
    }

    per_buf_bytes = std::min<uint64_t>(per_buf_bytes, 1ULL << 30U);
    strata::platform::IoUringConfig uring_cfg{};
    uring_cfg.queue_depth = req_qd;
    uring_cfg.staging_buffer_count = eff_bufs;
    uring_cfg.staging_buffer_bytes = static_cast<size_t>(per_buf_bytes);
    uring_cfg.force_pread_fallback = false;

    auto loader = std::make_unique<strata::platform::IoUringDirectLoader>(uring_cfg);
    std::string io_err;
    if (!loader->open(path, &io_err)) {
      return;
    }
    if (loader->backend() != strata::platform::IoBackend::kIoUring) {
      loader->close();
      return;
    }

    const uint64_t reg_bytes =
        static_cast<uint64_t>(loader->stats().registered_buffers) * per_buf_bytes;
    io_uring_registered_ram_bytes_ = reg_bytes;
    stats_.current_inflight_ram_bytes += reg_bytes;
    if (stats_.current_inflight_ram_bytes > stats_.max_inflight_ram_bytes) {
      stats_.max_inflight_ram_bytes = stats_.current_inflight_ram_bytes;
    }
    stats_.io_uring_enabled = true;
    stats_.registered_buffers_count = loader->stats().registered_buffers;
    io_uring_loader_ = std::move(loader);
#else
    (void)path;
#endif
  }

  void shutdown_io_uring_loader() noexcept {
#if STRATA_NEMOCHONK_HAS_IO_URING_DIRECT_LOADER
    if (io_uring_loader_ != nullptr) {
      io_uring_loader_->close();
      io_uring_loader_.reset();
    }
#endif
    if (stats_.current_inflight_ram_bytes >= io_uring_registered_ram_bytes_) {
      stats_.current_inflight_ram_bytes -= io_uring_registered_ram_bytes_;
    } else {
      stats_.current_inflight_ram_bytes = 0ULL;
    }
    io_uring_registered_ram_bytes_ = 0ULL;
    io_uring_attempted_ = false;
    stats_.io_uring_enabled = false;
    stats_.registered_buffers_count = 0U;
  }

#if STRATA_NEMOCHONK_HAS_IO_URING_DIRECT_LOADER
  bool dispatch_batch_via_io_uring(const AsyncBatchReadPlan& plan,
                                   AsyncBatchReadResult& res,
                                   std::string* err) {
    const uint64_t align_u64 = static_cast<uint64_t>(sector_align_);
    std::vector<strata::platform::ReadRequest> reqs;
    reqs.reserve(plan.items.size());

    uint64_t expected_physical = 0ULL;
    uint64_t expected_logical = 0ULL;
    size_t aligned_items = 0U;
    size_t unaligned_items = 0U;

    for (const AsyncBatchReadItem& item : plan.items) {
      if (item.byte_size == 0ULL) {
        ++res.tensors_completed;
        continue;
      }

      const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(item.dst);
      const bool fully_aligned = ((item.file_offset % align_u64) == 0ULL) &&
                                 ((item.byte_size % align_u64) == 0ULL) &&
                                 ((dst_addr % static_cast<uintptr_t>(sector_align_)) == 0U);
      if (fully_aligned) {
        ++aligned_items;
      } else {
        ++unaligned_items;
      }

      const uint64_t aligned_start = (item.file_offset / align_u64) * align_u64;
      uint64_t aligned_end = 0ULL;
      if (!align_up_checked(item.file_offset + item.byte_size, align_u64, aligned_end)) {
        set_err(err, "DirectFileZeroCopyBridge: io_uring aligned_end overflow");
        return false;
      }
      expected_physical += (aligned_end - aligned_start);
      expected_logical += item.byte_size;

      strata::platform::ReadRequest req{};
      req.offset = item.file_offset;
      req.dst = item.dst;
      req.length = static_cast<size_t>(item.byte_size);
      reqs.push_back(req);
    }

    if (reqs.empty()) {
      return true;
    }

    const strata::platform::IoUringStats before = io_uring_loader_->stats();
    if (!io_uring_loader_->submit_read_batch(reqs, err)) {
      return false;
    }
    const strata::platform::IoUringStats after = io_uring_loader_->stats();

    const uint64_t logical_delta =
        (after.bytes_read >= before.bytes_read) ? (after.bytes_read - before.bytes_read) : expected_logical;
    const uint64_t dropped_delta = (after.page_cache_dropped_bytes >= before.page_cache_dropped_bytes)
                                       ? (after.page_cache_dropped_bytes - before.page_cache_dropped_bytes)
                                       : 0ULL;

    stats_.total_bytes_read += logical_delta;
    stats_.physical_bytes_read += expected_physical;
    stats_.io_uring_bytes_read += expected_physical;
    ++stats_.io_uring_batch_ops;

    if (io_uring_loader_->o_direct_active()) {
      stats_.o_direct_hit_bytes += expected_physical;
      stats_.o_direct_hit_ops += static_cast<uint64_t>(reqs.size());
    } else {
      stats_.pread_fallback_bytes += expected_physical;
      stats_.pread_fallback_ops += static_cast<uint64_t>(reqs.size());
    }

    stats_.zero_copy_direct_reads += static_cast<uint64_t>(aligned_items);
    stats_.unaligned_head_tail_slices += static_cast<uint64_t>(unaligned_items);
    stats_.registered_buffers_count = after.registered_buffers;

    if (dropped_delta > 0ULL) {
      stats_.page_cache_evictions += static_cast<uint64_t>(reqs.size());
      stats_.page_cache_evicted_bytes += dropped_delta;
    } else if (cfg_.evict_page_cache && plan.bypass_page_cache) {
      for (const strata::platform::ReadRequest& r : reqs) {
        const uint64_t aligned_start = (r.offset / align_u64) * align_u64;
        uint64_t aligned_end = 0ULL;
        if (!align_up_checked(r.offset + static_cast<uint64_t>(r.length), align_u64, aligned_end)) {
          continue;
        }
        evict_page_cache(aligned_start, aligned_end - aligned_start);
      }
    }

    res.tensors_completed += reqs.size();
    res.total_logical_bytes += logical_delta;
    res.zero_copy_aligned_items += aligned_items;
    res.unaligned_sliced_items += unaligned_items;
    return true;
  }
#endif

  bool validate_range(uint64_t offset, uint64_t length, std::string* err) const {
    if (length > std::numeric_limits<uint64_t>::max() - offset) {
      set_err(err, "DirectFileZeroCopyBridge: offset + length overflow");
      return false;
    }
    const uint64_t end = offset + length;
    if (end > file_size_) {
      set_err(err, "DirectFileZeroCopyBridge: read range exceeds file size");
      return false;
    }
#if !defined(_WIN32)
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (offset > max_off || end > max_off) {
      set_err(err, "DirectFileZeroCopyBridge: read range exceeds off_t limit");
      return false;
    }
#endif
    return true;
  }

  bool ensure_bounce_buffer(std::string* err) {
    if (bounce_buf_ != nullptr) return true;
    if (io_window_bytes_ == 0U ||
        stats_.current_inflight_ram_bytes > cfg_.configured_ram_cap_bytes) {
      set_err(err, "DirectFileZeroCopyBridge: bounce buffer exceeds configured RAM cap");
      return false;
    }
    const uint64_t avail = cfg_.configured_ram_cap_bytes - stats_.current_inflight_ram_bytes;
    const uint64_t align_u64 = static_cast<uint64_t>(sector_align_);
    const uint64_t clamped = (std::min<uint64_t>(io_window_bytes_, avail) / align_u64) * align_u64;
    if (clamped < align_u64) {
      set_err(err, "DirectFileZeroCopyBridge: bounce buffer exceeds configured RAM cap");
      return false;
    }
    const size_t alloc_bytes = static_cast<size_t>(clamped);

    void* ptr = alloc_aligned_slab(alloc_bytes, sector_align_);
    if (ptr == nullptr) {
      set_err(err, "DirectFileZeroCopyBridge: failed to allocate aligned I/O bounce buffer");
      return false;
    }
    bounce_buf_ = static_cast<uint8_t*>(ptr);
    bounce_buf_bytes_ = alloc_bytes;
    stats_.current_inflight_ram_bytes += static_cast<uint64_t>(bounce_buf_bytes_);
    if (stats_.current_inflight_ram_bytes > stats_.max_inflight_ram_bytes) {
      stats_.max_inflight_ram_bytes = stats_.current_inflight_ram_bytes;
    }
    return true;
  }

  static void* alloc_aligned_slab(size_t bytes, uint32_t sector_align) noexcept {
    if (bytes == 0U) return nullptr;
#if defined(_WIN32)
    (void)sector_align;
    return nullptr;
#elif defined(__linux__)
    constexpr size_t kHuge = 2ULL << 20U;
    const size_t min_align = std::max<size_t>(static_cast<size_t>(sector_align), sizeof(void*));
    const size_t req_align = (bytes >= kHuge) ? std::max(kHuge, min_align) : min_align;
    void* p = nullptr;
    if (::posix_memalign(&p, req_align, bytes) != 0) {
      if (req_align > min_align && ::posix_memalign(&p, min_align, bytes) == 0) {
        return p;
      }
      return nullptr;
    }
#ifdef MADV_HUGEPAGE
    if (bytes >= kHuge) {
      (void)::madvise(p, bytes, MADV_HUGEPAGE);
    }
#endif
    return p;
#else
    const size_t min_align = std::max<size_t>(static_cast<size_t>(sector_align), sizeof(void*));
    void* p = nullptr;
    return (::posix_memalign(&p, min_align, bytes) == 0) ? p : nullptr;
#endif
  }

  bool fallback_reopen_without_o_direct(std::string* err) {
#if defined(_WIN32)
    set_err(err, "DirectFileZeroCopyBridge: POSIX/Linux build required");
    return false;
#else
    const int new_fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (new_fd < 0) {
      set_err(err, "DirectFileZeroCopyBridge: fallback open failed (" +
                       std::string(std::strerror(errno)) + ")");
      return false;
    }
    struct stat new_st{};
    if (::fstat(new_fd, &new_st) != 0 ||
        (has_file_identity_ &&
         (new_st.st_dev != file_dev_ || new_st.st_ino != file_ino_ ||
          static_cast<uint64_t>(new_st.st_size) != file_size_))) {
      ::close(new_fd);
      set_err(err, "DirectFileZeroCopyBridge: file identity changed during fallback reopen");
      return false;
    }
    if (fd_ >= 0) {
      ::close(fd_);
    }
    fd_ = new_fd;
    using_o_direct_ = false;
#if defined(__linux__)
    (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
    return true;
#endif
  }

  bool read_aligned_physical(uint64_t aligned_offset,
                             void* aligned_dst,
                             size_t aligned_length,
                             size_t& out_bytes_read,
                             std::string* err) {
    out_bytes_read = 0U;
#if defined(_WIN32)
    (void)aligned_offset;
    (void)aligned_dst;
    (void)aligned_length;
    set_err(err, "DirectFileZeroCopyBridge: POSIX/Linux build required");
    return false;
#else
    if (aligned_length == 0U) return true;

    for (int attempt = 0; attempt < 2; ++attempt) {
      size_t total = 0U;
      bool fallback_needed = false;

      while (total < aligned_length) {
        const size_t rem = aligned_length - total;
        ssize_t got = -1;
        do {
          got = ::pread(fd_, static_cast<uint8_t*>(aligned_dst) + total, rem,
                        static_cast<off_t>(aligned_offset + static_cast<uint64_t>(total)));
        } while (got < 0 && errno == EINTR);

        if (got < 0) {
          const int read_errno = errno;
          if (using_o_direct_ && attempt == 0 && is_o_direct_unsupported_errno(read_errno)) {
            fallback_needed = true;
            break;
          }
          set_err(err, "DirectFileZeroCopyBridge: pread failed at offset " +
                           std::to_string(aligned_offset + static_cast<uint64_t>(total)) + " (" +
                           std::strerror(read_errno) + ")");
          return false;
        }
        if (got == 0) break;  // EOF

        const size_t got_sz = static_cast<size_t>(got);
        total += (got_sz > rem) ? rem : got_sz;

        // Never issue an unaligned follow-up O_DIRECT pread after hitting EOF/partial sector.
        if (aligned_offset + static_cast<uint64_t>(total) >= file_size_ ||
            (using_o_direct_ && (total % static_cast<size_t>(sector_align_)) != 0U)) {
          break;
        }
      }

      if (fallback_needed) {
        if (!fallback_reopen_without_o_direct(err)) {
          return false;
        }
        continue;
      }

      out_bytes_read = total;
      stats_.physical_bytes_read += static_cast<uint64_t>(total);
      if (using_o_direct_) {
        stats_.o_direct_hit_bytes += static_cast<uint64_t>(total);
        ++stats_.o_direct_hit_ops;
      } else {
        stats_.pread_fallback_bytes += static_cast<uint64_t>(total);
        ++stats_.pread_fallback_ops;
      }

      if (cfg_.evict_page_cache && total > 0U) {
        evict_page_cache(aligned_offset, static_cast<uint64_t>(aligned_length));
      }
      return true;
    }

    set_err(err, "DirectFileZeroCopyBridge: exhausted O_DIRECT fallback retries");
    return false;
#endif
  }

  DirectBridgeConfig cfg_{};
  int fd_ = -1;
  std::string path_;
  uint32_t gguf_shard_ = 0U;
  uint64_t file_size_ = 0;
  uint64_t io_uring_registered_ram_bytes_ = 0;
  bool io_uring_attempted_ = false;
#if !defined(_WIN32)
  dev_t file_dev_{};
  ino_t file_ino_{};
  bool has_file_identity_ = false;
#endif
  uint32_t sector_align_ = kDirectBridgeDefaultAlignment;
  size_t io_window_bytes_ = 0;
  bool using_o_direct_ = false;

  uint8_t* bounce_buf_ = nullptr;
  size_t bounce_buf_bytes_ = 0;

#if STRATA_NEMOCHONK_HAS_IO_URING_DIRECT_LOADER
  std::unique_ptr<strata::platform::IoUringDirectLoader> io_uring_loader_;
#endif

  DirectIoStats stats_{};
};

}  // namespace strata::nemochonk

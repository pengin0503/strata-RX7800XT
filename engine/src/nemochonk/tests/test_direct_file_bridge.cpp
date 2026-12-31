#include "nemochonk_test_util.hpp"
#include "nemochonk_direct_file_bridge.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

using strata::nemochonk::AsyncBatchReadItem;
using strata::nemochonk::AsyncBatchReadPlan;
using strata::nemochonk::AsyncBatchReadResult;
using strata::nemochonk::DirectBridgeConfig;
using strata::nemochonk::DirectFileZeroCopyBridge;
using strata::nemochonk::DirectIoStats;
using strata::nemochonk::DirectTensorSlice;
using strata::nemochonk::GgufParsedTensor;
using strata::nemochonk::PinnedStagingBackendOps;
using strata::nemochonk::PinnedStagingConfig;
using strata::nemochonk::PinnedStagingRing;
using strata::nemochonk::StagingEventHandle;
using strata::nemochonk::SwapRoundResult;
using strata::nemochonk::kStagingBankCount;

// Deterministic non-repeating byte pattern so any offset/slicing bug is caught immediately.
uint8_t pattern_byte(uint64_t idx) noexcept {
  uint64_t x = idx ^ 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31U);
  return static_cast<uint8_t>(x & 0xFFULL);
}

struct ScopedTempFile {
  std::string path;

  explicit ScopedTempFile(std::string p) : path(std::move(p)) {}
  ~ScopedTempFile() {
    if (!path.empty()) {
      (void)::unlink(path.c_str());
    }
  }

  ScopedTempFile(const ScopedTempFile&) = delete;
  ScopedTempFile& operator=(const ScopedTempFile&) = delete;
};

struct ScopedAlignedBuffer {
  void* ptr = nullptr;
  size_t size = 0;

  ScopedAlignedBuffer(size_t align, size_t bytes) : size(bytes) {
    CHECK(::posix_memalign(&ptr, align, bytes) == 0);
    CHECK(ptr != nullptr);
    std::memset(ptr, 0, bytes);
  }
  ~ScopedAlignedBuffer() { std::free(ptr); }

  uint8_t* bytes() noexcept { return static_cast<uint8_t*>(ptr); }
  const uint8_t* bytes() const noexcept { return static_cast<const uint8_t*>(ptr); }

  ScopedAlignedBuffer(const ScopedAlignedBuffer&) = delete;
  ScopedAlignedBuffer& operator=(const ScopedAlignedBuffer&) = delete;
};

void write_pattern_file(const std::string& path, size_t total_bytes) {
  std::vector<uint8_t> data(total_bytes);
  for (size_t i = 0; i < total_bytes; ++i) {
    data[i] = pattern_byte(static_cast<uint64_t>(i));
  }
  std::FILE* fp = std::fopen(path.c_str(), "wb");
  CHECK(fp != nullptr);
  const size_t written = std::fwrite(data.data(), 1U, data.size(), fp);
  CHECK(written == data.size());
  const int rc = std::fclose(fp);
  CHECK(rc == 0);
}

void verify_pattern(const uint8_t* buf, size_t len, uint64_t file_offset) {
  for (size_t i = 0; i < len; ++i) {
    const uint8_t expected = pattern_byte(file_offset + static_cast<uint64_t>(i));
    CHECK(buf[i] == expected);
  }
}

struct MockDeferredDmaBackend {
  struct PendingCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
  };

  uint32_t alloc_calls = 0;
  uint32_t free_calls = 0;
  uint32_t async_staged_calls = 0;
  uint32_t sync_event_calls = 0;
  std::array<std::vector<PendingCopy>, kStagingBankCount> pending{};

  static void* alloc_pinned(void* ctx, size_t bytes) {
    auto* self = static_cast<MockDeferredDmaBackend*>(ctx);
    ++self->alloc_calls;
    return ::operator new(bytes, std::align_val_t{64}, std::nothrow);
  }

  static void free_pinned(void* ctx, void* ptr, size_t /*bytes*/) {
    auto* self = static_cast<MockDeferredDmaBackend*>(ctx);
    ++self->free_calls;
    ::operator delete(ptr, std::align_val_t{64});
  }

  static bool submit_async_h2d(void* ctx,
                               void* dst,
                               const void* src,
                               size_t bytes,
                               uint32_t bank_idx,
                               bool is_staged) {
    auto* self = static_cast<MockDeferredDmaBackend*>(ctx);
    if (is_staged) {
      ++self->async_staged_calls;
      CHECK(bank_idx < kStagingBankCount);
      // Defer copy until sync_bank_event to verify bank-flip safety.
      self->pending[bank_idx].push_back(PendingCopy{dst, src, bytes});
      return true;
    }
    std::memcpy(dst, src, bytes);
    return true;
  }

  static bool copy_sync_h2d(void* /*ctx*/, void* dst, const void* src, size_t bytes) {
    std::memcpy(dst, src, bytes);
    return true;
  }

  static bool record_bank_event(void* /*ctx*/, uint32_t /*bank_idx*/, StagingEventHandle& ev) {
    ++ev.id;
    ev.recorded = true;
    ev.completed = false;
    return true;
  }

  static bool sync_bank_event(void* ctx, uint32_t bank_idx, StagingEventHandle& ev) {
    auto* self = static_cast<MockDeferredDmaBackend*>(ctx);
    ++self->sync_event_calls;
    CHECK(bank_idx < kStagingBankCount);
    for (const PendingCopy& c : self->pending[bank_idx]) {
      std::memcpy(c.dst, c.src, c.bytes);
    }
    self->pending[bank_idx].clear();
    ev.completed = true;
    return true;
  }

  static void destroy_bank_event(void* /*ctx*/, uint32_t /*bank_idx*/, StagingEventHandle& ev) {
    ev = StagingEventHandle{};
  }

  PinnedStagingBackendOps make_ops() {
    PinnedStagingBackendOps ops{};
    ops.user_ctx = this;
    ops.alloc_pinned = &MockDeferredDmaBackend::alloc_pinned;
    ops.free_pinned = &MockDeferredDmaBackend::free_pinned;
    ops.submit_async_h2d = &MockDeferredDmaBackend::submit_async_h2d;
    ops.copy_sync_h2d = &MockDeferredDmaBackend::copy_sync_h2d;
    ops.record_bank_event = &MockDeferredDmaBackend::record_bank_event;
    ops.sync_bank_event = &MockDeferredDmaBackend::sync_bank_event;
    ops.destroy_bank_event = &MockDeferredDmaBackend::destroy_bank_event;
    return ops;
  }
};

void test_aligned_4k_reads_and_stats(const std::string& aligned_path) {
  DirectBridgeConfig cfg{};
  cfg.configured_ram_cap_bytes = 64ULL * 1024ULL;
  cfg.io_chunk_bytes = 16ULL * 1024ULL;
  cfg.prefer_o_direct = true;
  cfg.evict_page_cache = true;

  DirectFileZeroCopyBridge bridge(cfg);
  std::string err;
  CHECK(bridge.open(aligned_path, &err));
  CHECK(bridge.is_open());
  CHECK(bridge.sector_alignment() >= 4096U);
  CHECK(bridge.io_window_bytes() <= cfg.configured_ram_cap_bytes);

  const uint32_t align = bridge.sector_alignment();
  const size_t read_len = static_cast<size_t>(align) * 4U;  // 16 KiB (or 4x sector)
  void* aligned_buf = nullptr;
  CHECK(::posix_memalign(&aligned_buf, align, read_len) == 0);
  CHECK(aligned_buf != nullptr);

  // Aligned read at offset 4096 (or 1x sector) should take the zero-copy direct path.
  const uint64_t offset = static_cast<uint64_t>(align);
  CHECK(bridge.read_range(offset, aligned_buf, read_len, &err));
  verify_pattern(static_cast<const uint8_t*>(aligned_buf), read_len, offset);

  const DirectIoStats& st = bridge.stats();
  CHECK(st.total_bytes_read == static_cast<uint64_t>(read_len));
  CHECK(st.physical_bytes_read == static_cast<uint64_t>(read_len));
  CHECK(st.o_direct_hit_bytes + st.pread_fallback_bytes == st.physical_bytes_read);
  CHECK(st.zero_copy_direct_reads >= 1U);
  CHECK(st.page_cache_evictions >= 1U);
  CHECK(st.max_inflight_ram_bytes <= cfg.configured_ram_cap_bytes);

  std::free(aligned_buf);
  bridge.close();
  CHECK(!bridge.is_open());
}

void test_unaligned_head_middle_tail_slicing(const std::string& unaligned_path,
                                             size_t unaligned_file_size) {
  DirectBridgeConfig cfg{};
  cfg.configured_ram_cap_bytes = 16ULL * 1024ULL;
  cfg.io_chunk_bytes = 8ULL * 1024ULL;
  cfg.prefer_o_direct = true;
  cfg.evict_page_cache = true;

  DirectFileZeroCopyBridge bridge(cfg);
  std::string err;
  CHECK(bridge.open(unaligned_path, &err));
  CHECK(bridge.file_size() == static_cast<uint64_t>(unaligned_file_size));

  // Case A: Arbitrary unaligned head + multiple aligned middle sectors + unaligned tail.
  {
    const uint64_t off = 37ULL;
    const size_t len = 25000U;
    std::vector<uint8_t> out(len, 0U);
    CHECK(bridge.read_range(off, out.data(), out.size(), &err));
    verify_pattern(out.data(), out.size(), off);
  }

  // Case B: Small slice wholly inside a single sector (offset 4099, length 17).
  {
    const uint64_t off = 4099ULL;
    const size_t len = 17U;
    std::vector<uint8_t> out(len, 0U);
    CHECK(bridge.read_range(off, out.data(), out.size(), &err));
    verify_pattern(out.data(), out.size(), off);
  }

  // Case C: Slice reaching the exact unaligned EOF of the non-4K-multiple file.
  {
    const uint64_t off = static_cast<uint64_t>(unaligned_file_size) - 5137ULL;
    const size_t len = 5137U;
    std::vector<uint8_t> out(len, 0U);
    CHECK(bridge.read_range(off, out.data(), out.size(), &err));
    verify_pattern(out.data(), out.size(), off);
  }

  // Case D: Full unaligned file read from 0 to unaligned_file_size.
  {
    std::vector<uint8_t> out(unaligned_file_size, 0U);
    CHECK(bridge.read_range(0ULL, out.data(), out.size(), &err));
    verify_pattern(out.data(), out.size(), 0ULL);
  }

  const DirectIoStats& st = bridge.stats();
  CHECK(st.unaligned_head_tail_slices >= 4U || st.pread_fallback_bytes > 0ULL);
  CHECK(st.o_direct_hit_bytes + st.pread_fallback_bytes == st.physical_bytes_read);
  CHECK(st.page_cache_evictions >= 4U);
  CHECK(st.max_inflight_ram_bytes == static_cast<uint64_t>(bridge.io_window_bytes()) || st.max_inflight_ram_bytes == 0ULL);
  CHECK(st.max_inflight_ram_bytes <= cfg.configured_ram_cap_bytes);
}

void test_stream_into_pinned_staging_ring(const std::string& unaligned_path,
                                          size_t unaligned_file_size) {
  DirectBridgeConfig cfg{};
  cfg.configured_ram_cap_bytes = 16ULL * 1024ULL;
  cfg.io_chunk_bytes = 16ULL * 1024ULL;
  cfg.prefer_o_direct = true;
  cfg.evict_page_cache = true;

  DirectFileZeroCopyBridge bridge(cfg);
  std::string err;
  CHECK(bridge.open(unaligned_path, &err));

  MockDeferredDmaBackend dma;
  PinnedStagingConfig ring_cfg{};
  ring_cfg.slot_capacity_bytes = 4096U;  // Force multiple slots and bank flips per tensor.
  PinnedStagingRing ring(ring_cfg, dma.make_ops());

  // 1. Stream an unaligned GgufParsedTensor descriptor across multiple banks.
  GgufParsedTensor gguf_tensor{};
  gguf_tensor.name = "blk.60.ffn_gate_exps.weight";
  gguf_tensor.absolute_offset = 123ULL;
  gguf_tensor.byte_size = 45000ULL;

  std::vector<uint8_t> device_buf_a(static_cast<size_t>(gguf_tensor.byte_size), 0U);
  SwapRoundResult res_a{};
  CHECK(bridge.stream_gguf_tensor(gguf_tensor, device_buf_a.data(), ring,
                                   /*expert_id=*/7U,
                                   /*defer_copies=*/true,
                                   /*drain_after=*/true, &res_a, &err));
  verify_pattern(device_buf_a.data(), device_buf_a.size(), gguf_tensor.absolute_offset);
  CHECK(res_a.staged_pinned_dma >= 11U);
  CHECK(res_a.oversized_fallbacks == 0U);
  CHECK(res_a.sync_fallback_copies == 0U);
  CHECK(res_a.bank_flips >= 2U);
  CHECK(dma.async_staged_calls == res_a.staged_pinned_dma);
  CHECK(dma.sync_event_calls >= 1U);

  // 2. Stream a Safetensors/generic DirectTensorSlice reaching the unaligned EOF.
  DirectTensorSlice slice{};
  slice.file_offset = static_cast<uint64_t>(unaligned_file_size) - 19001ULL;
  slice.byte_size = 19001ULL;
  slice.expert_id = 42U;

  std::vector<uint8_t> device_buf_b(static_cast<size_t>(slice.byte_size), 0U);
  SwapRoundResult res_b{};
  CHECK(bridge.stream_tensor_slice(slice, device_buf_b.data(), ring,
                                    /*defer_copies=*/true,
                                    /*drain_after=*/true, &res_b, &err));
  verify_pattern(device_buf_b.data(), device_buf_b.size(), slice.file_offset);
  CHECK(res_b.staged_pinned_dma >= 5U);
  CHECK(res_b.oversized_fallbacks == 0U);

  const DirectIoStats& st = bridge.stats();
  CHECK(st.total_bytes_read == gguf_tensor.byte_size + slice.byte_size);
  CHECK(st.staging_chunks_streamed ==
         static_cast<uint64_t>(res_a.staged_pinned_dma + res_b.staged_pinned_dma));
  CHECK(st.max_inflight_ram_bytes <= cfg.configured_ram_cap_bytes);

  ring.release();
  CHECK(dma.alloc_calls == 1U);
  CHECK(dma.free_calls == 1U);
}

void test_pread_fallback_and_ram_cap_enforcement(const std::string& aligned_path) {
  // 1. Reject RAM cap smaller than sector alignment.
  {
    DirectBridgeConfig bad_cfg{};
    bad_cfg.configured_ram_cap_bytes = 2048ULL;
    DirectFileZeroCopyBridge bridge(bad_cfg);
    std::string err;
    CHECK(!bridge.open(aligned_path, &err));
    CHECK(!err.empty());
  }

  // 2. Force pread fallback with tight 8 KiB RAM cap while requesting a 64 KiB io_chunk_bytes.
  {
    DirectBridgeConfig cfg{};
    cfg.configured_ram_cap_bytes = 8192ULL;
    cfg.io_chunk_bytes = 65536ULL;  // Must be clamped down to 8192ULL!
    cfg.prefer_o_direct = false;
    cfg.evict_page_cache = true;

    DirectFileZeroCopyBridge bridge(cfg);
    std::string err;
    CHECK(bridge.open(aligned_path, &err));
    CHECK(!bridge.is_using_o_direct());
    CHECK(bridge.io_window_bytes() == 8192U);

    const uint64_t off = 555ULL;
    const size_t len = 30000U;
    std::vector<uint8_t> out(len, 0U);
    CHECK(bridge.read_range(off, out.data(), out.size(), &err));
    verify_pattern(out.data(), out.size(), off);

    const DirectIoStats& st = bridge.stats();
    CHECK(st.o_direct_hit_bytes == 0ULL);
    CHECK(st.o_direct_hit_ops == 0ULL);
    CHECK(st.pread_fallback_bytes == static_cast<uint64_t>(len));
    CHECK(st.pread_fallback_ops >= 4ULL);
    CHECK(st.page_cache_evictions >= 4ULL);
    CHECK(st.max_inflight_ram_bytes == 0ULL);
    CHECK(st.max_inflight_ram_bytes <= cfg.configured_ram_cap_bytes);
    CHECK(st.configured_ram_cap_bytes == cfg.configured_ram_cap_bytes);

    bridge.release_bounce_buffer();
    CHECK(bridge.stats().current_inflight_ram_bytes == 0ULL);
    CHECK(bridge.stats().max_inflight_ram_bytes == 0ULL);

    // 3. Bounds & error checks.
    CHECK(!bridge.read_range(bridge.file_size(), out.data(), 1U, &err));
    CHECK(!bridge.read_range(std::numeric_limits<uint64_t>::max() - 10ULL, out.data(), 64U, &err));
    CHECK(!bridge.read_range(0ULL, nullptr, 16U, &err));
  }
}

void test_async_batch_zero_copy_aligned_reads(const std::string& aligned_path,
                                              bool prefer_io_uring) {
  DirectBridgeConfig cfg{};
  cfg.configured_ram_cap_bytes = 64ULL * 1024ULL;
  cfg.io_chunk_bytes = 16ULL * 1024ULL;
  cfg.prefer_o_direct = true;
  cfg.evict_page_cache = true;
  cfg.prefer_io_uring = prefer_io_uring;
  cfg.io_uring_queue_depth = 32U;
  cfg.io_uring_registered_buffers = 8U;

  DirectFileZeroCopyBridge bridge(cfg);
  std::string err;
  CHECK(bridge.open(aligned_path, &err));
  if (!prefer_io_uring) {
    CHECK(!bridge.is_io_uring_enabled());
    CHECK(bridge.registered_buffers_count() == 0U);
  }

  const size_t align = static_cast<size_t>(bridge.sector_alignment());
  ScopedAlignedBuffer buf0(align, align * 2U);  // 8 KiB
  ScopedAlignedBuffer buf1(align, align * 5U);  // 20 KiB (crosses 16 KiB io_chunk_bytes)
  ScopedAlignedBuffer buf2(align, align * 1U);  // 4 KiB
  ScopedAlignedBuffer buf3(align, align * 3U);  // 12 KiB

  GgufParsedTensor t0{};
  t0.name = "blk.0.ffn_gate_exps.weight";
  t0.absolute_offset = 0ULL;
  t0.byte_size = static_cast<uint64_t>(buf0.size);

  DirectTensorSlice s1{};
  s1.file_offset = static_cast<uint64_t>(align * 3U);
  s1.byte_size = static_cast<uint64_t>(buf1.size);
  s1.expert_id = 3U;

  const uint64_t off2 = static_cast<uint64_t>(align * 10U);
  const uint64_t off3 = static_cast<uint64_t>(align * 24U);

  AsyncBatchReadPlan plan{};
  plan.require_4k_alignment = true;
  plan.bypass_page_cache = true;
  plan.reserve(4U);
  { // A valid absolute offset does not make a tensor from another shard readable here.
    AsyncBatchReadPlan invalid{}; auto other = t0; other.shard_index = 1U;
    invalid.add_gguf_tensor(t0, buf0.ptr); invalid.add_gguf_tensor(other, buf1.ptr);
    AsyncBatchReadResult failed{}; CHECK(!bridge.read_tensors_batch_zero_copy(invalid, &failed, &err));
    CHECK(failed.tensors_completed == 0 && err.find("another shard") != std::string::npos);
  }
  plan.add_gguf_tensor(t0, buf0.ptr, /*expert_id=*/0U, /*user_tag=*/100ULL);
  plan.add_tensor_slice(s1, buf1.ptr, /*user_tag=*/101ULL);
  plan.add_range(off2, static_cast<uint64_t>(buf2.size), buf2.ptr, /*expert_id=*/5U,
                 /*user_tag=*/102ULL);
  plan.add_range(off3, static_cast<uint64_t>(buf3.size), buf3.ptr, /*expert_id=*/9U,
                 /*user_tag=*/103ULL);
  CHECK(plan.size() == 4U);
  CHECK(!plan.empty());

  AsyncBatchReadResult res{};
  CHECK(bridge.read_tensors_batch_zero_copy(plan, &res, &err));

  verify_pattern(buf0.bytes(), buf0.size, t0.absolute_offset);
  verify_pattern(buf1.bytes(), buf1.size, s1.file_offset);
  verify_pattern(buf2.bytes(), buf2.size, off2);
  verify_pattern(buf3.bytes(), buf3.size, off3);

  const uint64_t expected_bytes = static_cast<uint64_t>(buf0.size + buf1.size + buf2.size +
                                                        buf3.size);
  CHECK(res.tensors_completed == 4U);
  CHECK(res.total_logical_bytes == expected_bytes);
  CHECK(res.total_physical_bytes == expected_bytes);
  CHECK(res.zero_copy_aligned_items == 4U);
  CHECK(res.unaligned_sliced_items == 0U);
  CHECK(res.used_io_uring == bridge.is_io_uring_enabled());
  CHECK(res.registered_buffers_used == bridge.registered_buffers_count());

  const DirectIoStats& st = bridge.stats();
  CHECK(st.io_uring_enabled == bridge.is_io_uring_enabled());
  CHECK(st.registered_buffers_count == bridge.registered_buffers_count());
  CHECK(st.async_batch_calls == 1ULL);
  CHECK(st.async_batch_tensors_read == 4ULL);
  CHECK(st.total_bytes_read == expected_bytes);
  CHECK(st.physical_bytes_read == expected_bytes);
  CHECK(st.o_direct_hit_bytes + st.pread_fallback_bytes == st.physical_bytes_read);
  CHECK(st.zero_copy_direct_reads >= 4ULL);
  CHECK(st.page_cache_evictions >= 4ULL);
  CHECK(st.max_inflight_ram_bytes <= cfg.configured_ram_cap_bytes);

  if (st.io_uring_enabled) {
    CHECK(st.io_uring_batch_ops == 1ULL);
    CHECK(st.io_uring_bytes_read == expected_bytes);
  } else {
    CHECK(st.registered_buffers_count == 0U);
    CHECK(st.io_uring_batch_ops == 0ULL);
    CHECK(st.io_uring_bytes_read == 0ULL);
  }

  // reset_stats() clears counters while preserving live io_uring telemetry fields.
  const bool uring_before_reset = st.io_uring_enabled;
  const uint32_t reg_before_reset = st.registered_buffers_count;
  bridge.reset_stats();
  CHECK(bridge.stats().async_batch_calls == 0ULL);
  CHECK(bridge.stats().async_batch_tensors_read == 0ULL);
  CHECK(bridge.stats().io_uring_enabled == uring_before_reset);
  CHECK(bridge.stats().registered_buffers_count == reg_before_reset);

  bridge.close();
  CHECK(!bridge.is_io_uring_enabled());
  CHECK(bridge.registered_buffers_count() == 0U);
}

void test_async_batch_mixed_and_unaligned_reads(const std::string& unaligned_path,
                                                size_t unaligned_file_size) {
  DirectBridgeConfig cfg{};
  cfg.configured_ram_cap_bytes = 16ULL * 1024ULL;
  cfg.io_chunk_bytes = 8ULL * 1024ULL;
  cfg.prefer_o_direct = true;
  cfg.evict_page_cache = true;
  cfg.prefer_io_uring = true;

  DirectFileZeroCopyBridge bridge(cfg);
  std::string err;
  CHECK(bridge.open(unaligned_path, &err));

  const size_t align = static_cast<size_t>(bridge.sector_alignment());
  ScopedAlignedBuffer aligned_buf(align, align * 2U);  // 8 KiB aligned
  std::vector<uint8_t> unaligned_a(12345U, 0U);
  std::vector<uint8_t> unaligned_eof(4321U, 0U);

  const uint64_t off_aligned = static_cast<uint64_t>(align * 2U);
  const uint64_t off_unaligned_a = 177ULL;
  const uint64_t off_eof = static_cast<uint64_t>(unaligned_file_size - unaligned_eof.size());

  AsyncBatchReadPlan plan{};
  plan.require_4k_alignment = false;
  plan.bypass_page_cache = true;
  plan.add_range(off_aligned, static_cast<uint64_t>(aligned_buf.size), aligned_buf.ptr, 1U, 10ULL);
  plan.add_range(off_unaligned_a, static_cast<uint64_t>(unaligned_a.size()), unaligned_a.data(), 2U,
                 11ULL);
  plan.add_range(0ULL, 0ULL, nullptr, 3U, 12ULL);  // Zero-byte no-op item is valid.
  plan.add_range(off_eof, static_cast<uint64_t>(unaligned_eof.size()), unaligned_eof.data(), 4U,
                 13ULL);

  AsyncBatchReadResult res{};
  CHECK(bridge.read_tensors_batch_zero_copy(plan, &res, &err));

  verify_pattern(aligned_buf.bytes(), aligned_buf.size, off_aligned);
  verify_pattern(unaligned_a.data(), unaligned_a.size(), off_unaligned_a);
  verify_pattern(unaligned_eof.data(), unaligned_eof.size(), off_eof);

  const uint64_t expected_logical =
      static_cast<uint64_t>(aligned_buf.size + unaligned_a.size() + unaligned_eof.size());
  CHECK(res.tensors_completed == 4U);
  CHECK(res.total_logical_bytes == expected_logical);
  CHECK(res.total_physical_bytes >= expected_logical);
  CHECK(res.zero_copy_aligned_items == 1U);
  CHECK(res.unaligned_sliced_items == 2U);
  CHECK(bridge.stats().async_batch_calls == 1ULL);
  CHECK(bridge.stats().async_batch_tensors_read == 4ULL);
  CHECK(bridge.stats().max_inflight_ram_bytes <= cfg.configured_ram_cap_bytes);
}

void test_async_batch_validation_and_error_paths(const std::string& aligned_path) {
  DirectBridgeConfig cfg{};
  cfg.configured_ram_cap_bytes = 32ULL * 1024ULL;
  cfg.io_chunk_bytes = 8ULL * 1024ULL;
  cfg.prefer_o_direct = true;
  cfg.prefer_io_uring = true;

  DirectFileZeroCopyBridge bridge(cfg);
  std::string err;

  // 1. Batch read on closed bridge must fail.
  {
    AsyncBatchReadPlan empty_plan{};
    CHECK(!bridge.read_tensors_batch_zero_copy(empty_plan, nullptr, &err));
    CHECK(!err.empty());
  }

  CHECK(bridge.open(aligned_path, &err));

  // 2. Empty plan succeeds cleanly and increments async_batch_calls.
  {
    AsyncBatchReadPlan empty_plan{};
    AsyncBatchReadResult res{};
    CHECK(bridge.read_tensors_batch_zero_copy(empty_plan, &res, &err));
    CHECK(res.tensors_completed == 0U);
    CHECK(res.total_logical_bytes == 0ULL);
    CHECK(bridge.stats().async_batch_calls == 1ULL);
  }

  // 3. Reject unaligned offset when require_4k_alignment is true.
  {
    const size_t align = static_cast<size_t>(bridge.sector_alignment());
    ScopedAlignedBuffer buf(align, align);
    AsyncBatchReadPlan bad_align{};
    bad_align.require_4k_alignment = true;
    bad_align.add_range(128ULL, static_cast<uint64_t>(buf.size), buf.ptr);
    err.clear();
    CHECK(!bridge.read_tensors_batch_zero_copy(bad_align, nullptr, &err));
    CHECK(!err.empty());
  }

  // 4. Reject out-of-bounds item without corrupting earlier items.
  {
    std::vector<uint8_t> buf(4096U, 0xAAU);
    AsyncBatchReadPlan bad_oob{};
    bad_oob.add_range(0ULL, 4096ULL, buf.data());
    bad_oob.add_range(bridge.file_size() - 1024ULL, 4096ULL, buf.data());
    err.clear();
    CHECK(!bridge.read_tensors_batch_zero_copy(bad_oob, nullptr, &err));
    CHECK(!err.empty());
    // Up-front validation prevents partial writes to item 0.
    CHECK(buf[0] == 0xAAU);
  }

  // 5. Reject null destination for non-zero byte_size.
  {
    AsyncBatchReadPlan bad_null{};
    bad_null.add_range(0ULL, 4096ULL, nullptr);
    err.clear();
    CHECK(!bridge.read_tensors_batch_zero_copy(bad_null, nullptr, &err));
    CHECK(!err.empty());
  }
}

}  // namespace

int main() {
  const long pid = static_cast<long>(::getpid());
  const std::string aligned_path =
      "/tmp/nemochonk_direct_bridge_aligned_" + std::to_string(pid) + ".bin";
  const std::string unaligned_path =
      "/tmp/nemochonk_direct_bridge_unaligned_" + std::to_string(pid) + ".bin";

  ScopedTempFile aligned_guard(aligned_path);
  ScopedTempFile unaligned_guard(unaligned_path);

  constexpr size_t kAlignedFileBytes = 128U * 1024U;   // 128 KiB (exact 4 KiB multiple)
  constexpr size_t kUnalignedFileBytes = 100003U;      // Non-4 KiB multiple (prime length)

  write_pattern_file(aligned_path, kAlignedFileBytes);
  write_pattern_file(unaligned_path, kUnalignedFileBytes);

  test_aligned_4k_reads_and_stats(aligned_path);
  test_unaligned_head_middle_tail_slicing(unaligned_path, kUnalignedFileBytes);
  test_stream_into_pinned_staging_ring(unaligned_path, kUnalignedFileBytes);
  test_pread_fallback_and_ram_cap_enforcement(aligned_path);
  test_async_batch_zero_copy_aligned_reads(aligned_path, /*prefer_io_uring=*/true);
  test_async_batch_zero_copy_aligned_reads(aligned_path, /*prefer_io_uring=*/false);
  test_async_batch_mixed_and_unaligned_reads(unaligned_path, kUnalignedFileBytes);
  test_async_batch_validation_and_error_paths(aligned_path);

  std::printf("PASS: test_direct_file_bridge (all checks passed, io_uring_header=%d)\n",
              DirectFileZeroCopyBridge::has_io_uring_direct_loader_support() ? 1 : 0);
  return (strata::nemochonk::test_util::g_failures == 0) ? 0 : 1;
}

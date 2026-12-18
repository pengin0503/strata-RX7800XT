#include "nemochonk_pinned_staging_ring.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {

using strata::nemochonk::PinnedStagingBackendOps;
using strata::nemochonk::PinnedStagingConfig;
using strata::nemochonk::PinnedStagingRing;
using strata::nemochonk::StagingEventHandle;
using strata::nemochonk::SwapRoundResult;
using strata::nemochonk::SwapTransferRequest;
using strata::nemochonk::kStagingBankCount;
using strata::nemochonk::kStagingSlotsPerBank;
using strata::nemochonk::kStagingTotalSlots;

struct MockDmaBackend {
  bool fail_alloc = false;
  bool fail_async_submit = false;
  bool defer_staged_copy_until_sync = true;

  uint32_t alloc_calls = 0;
  uint32_t free_calls = 0;
  int32_t live_allocs = 0;
  size_t last_alloc_bytes = 0;

  uint32_t async_direct_calls = 0;
  uint32_t async_staged_calls = 0;
  uint32_t sync_copy_calls = 0;

  uint32_t record_event_calls = 0;
  uint32_t sync_event_calls = 0;
  uint32_t destroy_event_calls = 0;

  std::array<uint32_t, kStagingBankCount> staged_per_bank{0, 0};

  struct PendingCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
  };
  std::array<std::vector<PendingCopy>, kStagingBankCount> pending_bank_copies{};

  static void* alloc_pinned(void* ctx, size_t bytes) {
    auto* self = static_cast<MockDmaBackend*>(ctx);
    ++self->alloc_calls;
    self->last_alloc_bytes = bytes;
    if (self->fail_alloc) return nullptr;
    void* p = ::operator new(bytes, std::align_val_t{64}, std::nothrow);
    if (p != nullptr) {
      ++self->live_allocs;
    }
    return p;
  }

  static void free_pinned(void* ctx, void* ptr, size_t /*bytes*/) {
    auto* self = static_cast<MockDmaBackend*>(ctx);
    ++self->free_calls;
    if (ptr != nullptr) {
      --self->live_allocs;
      ::operator delete(ptr, std::align_val_t{64});
    }
  }

  static bool submit_async_h2d(void* ctx,
                               void* dst,
                               const void* src,
                               size_t bytes,
                               uint32_t bank_idx,
                               bool is_staged) {
    auto* self = static_cast<MockDmaBackend*>(ctx);
    if (self->fail_async_submit) return false;
    if (is_staged) {
      ++self->async_staged_calls;
      assert(bank_idx < kStagingBankCount);
      ++self->staged_per_bank[bank_idx];
      if (self->defer_staged_copy_until_sync) {
        // Defer the DMA read from the pinned staging slot until sync_bank_event fires.
        // This verifies that the ring never overwrites an in-flight bank before syncing it!
        self->pending_bank_copies[bank_idx].push_back(PendingCopy{dst, src, bytes});
        return true;
      }
    } else {
      ++self->async_direct_calls;
    }
    std::memcpy(dst, src, bytes);
    return true;
  }

  static bool copy_sync_h2d(void* ctx, void* dst, const void* src, size_t bytes) {
    auto* self = static_cast<MockDmaBackend*>(ctx);
    ++self->sync_copy_calls;
    std::memcpy(dst, src, bytes);
    return true;
  }

  static bool record_bank_event(void* ctx, uint32_t /*bank_idx*/, StagingEventHandle& ev) {
    auto* self = static_cast<MockDmaBackend*>(ctx);
    ++self->record_event_calls;
    ++ev.id;
    ev.recorded = true;
    ev.completed = false;
    return true;
  }

  static bool sync_bank_event(void* ctx, uint32_t bank_idx, StagingEventHandle& ev) {
    auto* self = static_cast<MockDmaBackend*>(ctx);
    ++self->sync_event_calls;
    assert(bank_idx < kStagingBankCount);
    for (const auto& c : self->pending_bank_copies[bank_idx]) {
      std::memcpy(c.dst, c.src, c.bytes);
    }
    self->pending_bank_copies[bank_idx].clear();
    ev.completed = true;
    return true;
  }

  static void destroy_bank_event(void* ctx, uint32_t /*bank_idx*/, StagingEventHandle& ev) {
    auto* self = static_cast<MockDmaBackend*>(ctx);
    ++self->destroy_event_calls;
    ev = StagingEventHandle{};
  }

  PinnedStagingBackendOps make_ops() noexcept {
    PinnedStagingBackendOps ops{};
    ops.user_ctx = this;
    ops.alloc_pinned = &MockDmaBackend::alloc_pinned;
    ops.free_pinned = &MockDmaBackend::free_pinned;
    ops.submit_async_h2d = &MockDmaBackend::submit_async_h2d;
    ops.copy_sync_h2d = &MockDmaBackend::copy_sync_h2d;
    ops.record_bank_event = &MockDmaBackend::record_bank_event;
    ops.sync_bank_event = &MockDmaBackend::sync_bank_event;
    ops.destroy_bank_event = &MockDmaBackend::destroy_bank_event;
    return ops;
  }
};

void fill_pattern(std::vector<uint8_t>& buf, uint32_t seed) {
  for (size_t i = 0; i < buf.size(); ++i) {
    buf[i] = static_cast<uint8_t>((seed * 31U + static_cast<uint32_t>(i) * 17U + 7U) & 0xFFU);
  }
}

void test_o1_pinned_extent_checks() {
  PinnedStagingRing ring{};

  // Empty table rejects everything.
  assert(!ring.offset_pinned(0, 64));
  assert(!ring.offset_pinned(0, 0));

  // Register disjoint extents and an adjacent extent in reverse order to test coalescing.
  assert(ring.register_pinned_offset_extent(4096ULL, 4096ULL));  // [4096, 8192)
  assert(ring.register_pinned_offset_extent(0ULL, 4096ULL));     // [0, 4096) -> coalesces to [0, 8192)
  assert(ring.offset_extent_count() == 1U);

  assert(ring.register_pinned_offset_extent(16384ULL, 4096ULL));  // [16384, 20480)
  assert(ring.offset_extent_count() == 2U);

  // Inside & exact boundary checks.
  assert(ring.offset_pinned(0ULL, 8192ULL));
  assert(ring.offset_pinned(2048ULL, 4096ULL));  // spans across original 4096 boundary!
  assert(ring.offset_pinned(16384ULL, 4096ULL));
  assert(ring.offset_pinned(17000ULL, 1000ULL));

  // Partially outside & gap checks.
  assert(!ring.offset_pinned(4096ULL, 4097ULL));    // 1 byte past end of [0, 8192)
  assert(!ring.offset_pinned(8192ULL, 64ULL));      // in gap [8192, 16384)
  assert(!ring.offset_pinned(16383ULL, 2ULL));      // starts 1 byte before [16384, 20480)
  assert(!ring.offset_pinned(16384ULL, 4097ULL));   // ends 1 byte past [16384, 20480)
  assert(!ring.offset_pinned(std::numeric_limits<uint64_t>::max() - 8ULL, 16ULL));  // overflow

  // Bridge the gap with an adjacent extent -> all 3 coalesce into [0, 20480).
  assert(ring.register_pinned_offset_extent(8192ULL, 8192ULL));
  assert(ring.offset_extent_count() == 1U);
  assert(ring.offset_pinned(0ULL, 20480ULL));
  assert(ring.offset_pinned(7000ULL, 11000ULL));

  // Spare pointer extent checks (inside, partially outside, adjacent).
  std::vector<uint8_t> slab(16384U, 0U);
  const uint8_t* base = slab.data();

  assert(!ring.spare_pinned(nullptr, 64U));
  assert(!ring.spare_pinned(base, 0U));
  assert(!ring.spare_pinned(base, 64U));

  // Register two adjacent slices [0, 4096) and [4096, 8192), plus a disjoint slice [12288, 16384).
  assert(ring.register_pinned_spare_extent(base, 4096U));
  assert(ring.register_pinned_spare_extent(base + 4096U, 4096U));
  assert(ring.spare_extent_count() == 1U);
  assert(ring.register_pinned_spare_extent(base + 12288U, 4096U));
  assert(ring.spare_extent_count() == 2U);

  assert(ring.spare_pinned(base, 8192U));
  assert(ring.spare_pinned(base + 3000U, 2000U));  // crosses adjacent boundary
  assert(ring.spare_pinned(base + 12288U, 4096U));

  assert(!ring.spare_pinned(base + 4096U, 4097U));   // 1 byte past [0, 8192)
  assert(!ring.spare_pinned(base + 8192U, 4096U));   // inside unpinned gap
  assert(!ring.spare_pinned(base + 12287U, 100U));   // starts 1 byte before [12288, 16384)
  assert(!ring.spare_pinned(base + 12288U, 4097U));  // ends 1 byte past [12288, 16384)

  std::printf("[PASS] test_o1_pinned_extent_checks\n");
}

void test_all_pinned_round_zero_staging() {
  constexpr size_t kSlotBytes = 1024U;
  constexpr size_t kNumExperts = 12U;

  MockDmaBackend mock{};
  PinnedStagingConfig cfg{};
  cfg.slot_capacity_bytes = kSlotBytes;

  PinnedStagingRing ring(cfg, mock.make_ops());

  std::vector<uint8_t> pinned_host_pool(kNumExperts * kSlotBytes);
  std::vector<uint8_t> device_dst_pool(kNumExperts * kSlotBytes, 0U);
  fill_pattern(pinned_host_pool, 42U);

  // Register first half via offset extents and second half via spare pointer extents.
  assert(ring.register_pinned_offset_extent(0ULL, (kNumExperts / 2U) * kSlotBytes));
  assert(ring.register_pinned_spare_extent(
      pinned_host_pool.data() + (kNumExperts / 2U) * kSlotBytes,
      (kNumExperts / 2U) * kSlotBytes));

  std::vector<SwapTransferRequest> reqs(kNumExperts);
  for (size_t i = 0; i < kNumExperts; ++i) {
    reqs[i].dst_device = device_dst_pool.data() + i * kSlotBytes;
    reqs[i].src_host = pinned_host_pool.data() + i * kSlotBytes;
    reqs[i].src_offset = static_cast<uint64_t>(i * kSlotBytes);
    reqs[i].bytes = kSlotBytes;
    reqs[i].expert_id = static_cast<uint32_t>(i);
    reqs[i].use_offset_check = (i < kNumExperts / 2U);
  }

  const SwapRoundResult res = ring.execute_swap_round(reqs.data(), reqs.size(), true);

  assert(!res.any_evict_pageable);
  assert(!res.staging_allocated_this_round);
  assert(!ring.is_staging_allocated());
  assert(ring.staging_bytes_allocated() == 0U);
  assert(mock.alloc_calls == 0U);
  assert(res.direct_pinned_dma == kNumExperts);
  assert(res.staged_pinned_dma == 0U);
  assert(res.sync_fallback_copies == 0U);
  assert(res.deferred_enqueued == kNumExperts);
  assert(mock.async_direct_calls == kNumExperts);
  assert(mock.async_staged_calls == 0U);
  assert(mock.sync_copy_calls == 0U);
  assert(std::memcmp(device_dst_pool.data(), pinned_host_pool.data(), pinned_host_pool.size()) == 0);

  std::printf("[PASS] test_all_pinned_round_zero_staging\n");
}

void test_mixed_and_pageable_64_swaps_bank_reuse() {
  constexpr size_t kSlotBytes = 512U;
  constexpr size_t kPageableSwaps = 64U;
  constexpr size_t kPinnedSwaps = 4U;

  MockDmaBackend mock{};
  mock.defer_staged_copy_until_sync = true;

  PinnedStagingConfig cfg{};
  cfg.slot_capacity_bytes = kSlotBytes;

  {
    PinnedStagingRing ring(cfg, mock.make_ops());

    std::vector<uint8_t> pinned_src(kPinnedSwaps * kSlotBytes);
    std::vector<uint8_t> pinned_dst(kPinnedSwaps * kSlotBytes, 0U);
    fill_pattern(pinned_src, 101U);
    assert(ring.register_pinned_spare_extent(pinned_src.data(), pinned_src.size()));

    std::vector<std::vector<uint8_t>> pageable_srcs(kPageableSwaps, std::vector<uint8_t>(kSlotBytes));
    std::vector<std::vector<uint8_t>> pageable_dsts(kPageableSwaps, std::vector<uint8_t>(kSlotBytes, 0U));
    for (size_t i = 0; i < kPageableSwaps; ++i) {
      fill_pattern(pageable_srcs[i], static_cast<uint32_t>(200U + i));
    }

    // Build a mixed round containing 4 pinned + 64 pageable transfers (4 full 16-slot banks).
    std::vector<SwapTransferRequest> reqs;
    reqs.reserve(kPinnedSwaps + kPageableSwaps);
    for (size_t i = 0; i < kPageableSwaps; ++i) {
      if (i < kPinnedSwaps) {
        SwapTransferRequest preq{};
        preq.dst_device = pinned_dst.data() + i * kSlotBytes;
        preq.src_host = pinned_src.data() + i * kSlotBytes;
        preq.bytes = kSlotBytes;
        preq.expert_id = static_cast<uint32_t>(1000U + i);
        reqs.push_back(preq);
      }
      SwapTransferRequest qreq{};
      qreq.dst_device = pageable_dsts[i].data();
      qreq.src_host = pageable_srcs[i].data();
      qreq.bytes = kSlotBytes;
      qreq.expert_id = static_cast<uint32_t>(i);
      reqs.push_back(qreq);
    }

    const SwapRoundResult res = ring.execute_swap_round(reqs.data(), reqs.size(), true);

    assert(res.any_evict_pageable);
    assert(res.staging_allocated_this_round);
    assert(ring.is_staging_allocated());
    assert(ring.staging_bytes_allocated() == static_cast<size_t>(kStagingTotalSlots) * kSlotBytes);
    assert(mock.alloc_calls == 1U);
    assert(mock.live_allocs == 1);

    // 4 pinned direct + 64 pageable staged = 68 deferred async H2D transfers.
    assert(res.direct_pinned_dma == kPinnedSwaps);
    assert(res.staged_pinned_dma == kPageableSwaps);
    assert(res.sync_fallback_copies == 0U);
    assert(res.deferred_enqueued == kPinnedSwaps + kPageableSwaps);
    assert(mock.async_direct_calls == kPinnedSwaps);
    assert(mock.async_staged_calls == kPageableSwaps);
    assert(mock.sync_copy_calls == 0U);

    // 64 pageable swaps across 2 banks x 16 slots -> 4 bank flips, 2 bank waits for reuse.
    assert(res.bank_flips == 4U);
    assert(res.bank_waits == 2U);
    assert(mock.staged_per_bank[0] == 32U);
    assert(mock.staged_per_bank[1] == 32U);
    assert(mock.record_event_calls == 4U);
    assert(mock.sync_event_calls == 2U);

    // Drain remaining in-flight banks (banks 0 and 1 from the last 32 swaps) to complete copies.
    ring.drain_banks();
    assert(mock.sync_event_calls == 4U);
    assert(!ring.bank_busy(0));
    assert(!ring.bank_busy(1));

    // Verify bit-exact payload integrity for all 4 pinned and all 64 pageable expert swaps.
    assert(std::memcmp(pinned_dst.data(), pinned_src.data(), pinned_src.size()) == 0);
    for (size_t i = 0; i < kPageableSwaps; ++i) {
      assert(std::memcmp(pageable_dsts[i].data(), pageable_srcs[i].data(), kSlotBytes) == 0);
    }
  }

  // RAII shutdown must release the staging ring and destroy bank events cleanly.
  assert(mock.free_calls == 1U);
  assert(mock.live_allocs == 0);
  assert(mock.destroy_event_calls == kStagingBankCount);

  std::printf("[PASS] test_mixed_and_pageable_64_swaps_bank_reuse\n");
}

void test_alloc_failure_oversized_and_drain_fallbacks() {
  constexpr size_t kSlotBytes = 256U;

  // 1. Allocation failure fallback: pageable transfers fall back to sync and are excluded from deferred queue.
  {
    MockDmaBackend mock{};
    mock.fail_alloc = true;

    PinnedStagingConfig cfg{};
    cfg.slot_capacity_bytes = kSlotBytes;
    PinnedStagingRing ring(cfg, mock.make_ops());

    std::vector<uint8_t> src0(kSlotBytes), dst0(kSlotBytes, 0U);
    std::vector<uint8_t> src1(kSlotBytes), dst1(kSlotBytes, 0U);
    fill_pattern(src0, 11U);
    fill_pattern(src1, 22U);

    std::array<SwapTransferRequest, 2> reqs{{
        SwapTransferRequest{dst0.data(), src0.data(), 0ULL, kSlotBytes, 0U, false},
        SwapTransferRequest{dst1.data(), src1.data(), 0ULL, kSlotBytes, 1U, false},
    }};

    const SwapRoundResult res = ring.execute_swap_round(reqs.data(), reqs.size(), true);

    assert(res.any_evict_pageable);
    assert(!res.staging_allocated_this_round);
    assert(!ring.is_staging_allocated());
    assert(ring.staging_bytes_allocated() == 0U);
    assert(mock.alloc_calls == 1U);
    assert(res.staged_pinned_dma == 0U);
    assert(res.deferred_enqueued == 0U);
    assert(res.sync_fallback_copies == 2U);
    assert(res.alloc_fail_fallbacks == 2U);
    assert(mock.sync_copy_calls == 2U);
    assert(std::memcmp(dst0.data(), src0.data(), kSlotBytes) == 0);
    assert(std::memcmp(dst1.data(), src1.data(), kSlotBytes) == 0);
  }

  // 2. Oversized payload rejection: oversized pageable payload falls back to sync and is excluded
  //    from deferred queue, while normal-sized pageable payload still stages asynchronously.
  {
    MockDmaBackend mock{};
    mock.defer_staged_copy_until_sync = true;

    PinnedStagingConfig cfg{};
    cfg.slot_capacity_bytes = kSlotBytes;
    PinnedStagingRing ring(cfg, mock.make_ops());

    std::vector<uint8_t> big_src(kSlotBytes + 128U), big_dst(kSlotBytes + 128U, 0U);
    std::vector<uint8_t> ok_src(kSlotBytes), ok_dst(kSlotBytes, 0U);
    fill_pattern(big_src, 33U);
    fill_pattern(ok_src, 44U);

    std::array<SwapTransferRequest, 2> reqs{{
        SwapTransferRequest{big_dst.data(), big_src.data(), 0ULL, big_src.size(), 10U, false},
        SwapTransferRequest{ok_dst.data(), ok_src.data(), 0ULL, ok_src.size(), 11U, false},
    }};

    const SwapRoundResult res = ring.execute_swap_round(reqs.data(), reqs.size(), true);

    assert(res.any_evict_pageable);
    assert(ring.is_staging_allocated());
    assert(res.oversized_fallbacks == 1U);
    assert(res.sync_fallback_copies == 1U);
    assert(res.staged_pinned_dma == 1U);
    assert(res.deferred_enqueued == 1U);  // oversized transfer excluded from deferred queue!
    assert(mock.sync_copy_calls == 1U);
    assert(mock.async_staged_calls == 1U);
    assert(std::memcmp(big_dst.data(), big_src.data(), big_src.size()) == 0);

    // 3. defer_copies == false (drain path): drains previous in-flight bank AND copies new
    //    requests synchronously on the calling thread without enqueueing deferred transfers.
    std::vector<uint8_t> drain_src(kSlotBytes), drain_dst(kSlotBytes, 0U);
    fill_pattern(drain_src, 55U);
    SwapTransferRequest drain_req{drain_dst.data(), drain_src.data(), 0ULL, kSlotBytes, 12U, false};

    const SwapRoundResult drain_res = ring.execute_swap_round(&drain_req, 1U, false);

    assert(drain_res.drain_sync_copies == 1U);
    assert(drain_res.sync_fallback_copies == 1U);
    assert(drain_res.deferred_enqueued == 0U);
    assert(drain_res.staged_pinned_dma == 0U);
    assert(drain_res.direct_pinned_dma == 0U);
    assert(!ring.bank_busy(0));
    assert(!ring.bank_busy(1));
    assert(std::memcmp(ok_dst.data(), ok_src.data(), ok_src.size()) == 0);
    assert(std::memcmp(drain_dst.data(), drain_src.data(), drain_src.size()) == 0);
  }

  // 4. defer_copies == false on a fresh ring allocates ZERO staging buffers.
  {
    MockDmaBackend mock{};
    PinnedStagingConfig cfg{};
    cfg.slot_capacity_bytes = kSlotBytes;
    PinnedStagingRing ring(cfg, mock.make_ops());

    std::vector<uint8_t> src(kSlotBytes), dst(kSlotBytes, 0U);
    fill_pattern(src, 66U);
    SwapTransferRequest req{dst.data(), src.data(), 0ULL, kSlotBytes, 20U, false};

    const SwapRoundResult res = ring.execute_swap_round(&req, 1U, false);
    assert(!ring.is_staging_allocated());
    assert(mock.alloc_calls == 0U);
    assert(res.drain_sync_copies == 1U);
    assert(res.deferred_enqueued == 0U);
    assert(std::memcmp(dst.data(), src.data(), kSlotBytes) == 0);
  }

  std::printf("[PASS] test_alloc_failure_oversized_and_drain_fallbacks\n");
}

}  // namespace

int main() {
  test_o1_pinned_extent_checks();
  test_all_pinned_round_zero_staging();
  test_mixed_and_pageable_64_swaps_bank_reuse();
  test_alloc_failure_oversized_and_drain_fallbacks();
  std::printf("ALL PINNED STAGING RING TESTS PASSED\n");
  return 0;
}

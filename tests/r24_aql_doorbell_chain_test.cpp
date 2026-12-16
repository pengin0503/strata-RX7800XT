// SPDX-License-Identifier: Apache-2.0
// Host deterministic verification suite for R24 GPU-MCU Lane 02:
// AQL two-phase publication, ring wraparound, UINT64_MAX/UINT32_MAX boundary
// wraparound, 2-lane chain counter synchronization, Doorbell coalescing savings,
// and McuChainRec checksum corruption rejection.

#include "engine/gpu_mcu/r24_aql_doorbell_chain.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

using namespace strata::r24::gpu_mcu;

namespace {

int g_tests_run    = 0;
int g_tests_passed = 0;
int g_tests_failed = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);     \
      return false;                                                              \
    }                                                                            \
  } while (0)

void run_test(const char* name, bool (*fn)()) {
  ++g_tests_run;
  if (fn()) {
    ++g_tests_passed;
    std::printf("[PASS] %s\n", name);
  } else {
    ++g_tests_failed;
    std::printf("[FAIL] %s\n", name);
  }
}

// ----------------------------------------------------------------------------
// Test 1: AQL Packet Layout & Two-Phase Publication
// ----------------------------------------------------------------------------
bool test_aql_two_phase_publication() {
  alignas(64) AqlDispatchPacket slot{};
  std::memset(&slot, 0xCC, sizeof(slot));

  const auto pkt = RetainedPacket<>::make_dispatch(
      0xDEADBEEFCAFE0000ULL,  // kernel_object
      0x00007F0012340000ULL,  // kernarg_address
      1920u, 1u, 1u,          // grid (60 CU * 32 Wave32)
      32u, 1u, 1u,            // workgroup (Wave32)
      1u,                     // 1D setup
      true,                   // barrier bit
      FenceScope::System,     // acquire
      FenceScope::Agent,      // release
      64u,                    // private_segment_size
      4096u,                  // group_segment_size
      0xCAFEBABE12345678ULL   // completion_signal
  );

  pkt.publish_to_slot(&slot);

  const uint16_t expected_hdr =
      make_aql_header(kAqlPacketTypeKernelDispatch, true, FenceScope::System, FenceScope::Agent);
  const uint16_t expected_setup = make_aql_setup(1u);

  CHECK(slot.dw0 == make_aql_dw0(expected_hdr, expected_setup));
  CHECK(slot.header() == expected_hdr);
  CHECK(slot.setup() == expected_setup);
  CHECK(slot.workgroup_size_x == 32u);
  CHECK(slot.workgroup_size_y == 1u);
  CHECK(slot.workgroup_size_z == 1u);
  CHECK(slot.grid_size_x == 1920u);
  CHECK(slot.private_segment_size == 64u);
  CHECK(slot.group_segment_size == 4096u);
  CHECK(slot.kernel_object == 0xDEADBEEFCAFE0000ULL);
  CHECK(slot.kernarg_address == 0x00007F0012340000ULL);
  CHECK(slot.completion_signal == 0xCAFEBABE12345678ULL);
  return true;
}

// ----------------------------------------------------------------------------
// Test 2: Kernarg Slot Layout Contract (<= 384 B payload, stride >= 416 B)
// ----------------------------------------------------------------------------
bool test_kernarg_slot_layout_contract() {
  // Valid boundary: 336B explicit -> hidden @ 336..360 -> launch_meta @ 368..384 (<= 384).
  constexpr auto max_valid = KernargSlotLayout::compute(336u, 416u);
  static_assert(max_valid.hidden_offset == 336u);
  static_assert(max_valid.launch_meta_offset == 368u);
  static_assert(max_valid.payload_end == 384u);
  static_assert(max_valid.is_valid());

  // Unaligned explicit (13B) -> hidden @ 16..40 -> launch_meta @ 48..64.
  constexpr auto small_layout = KernargSlotLayout::compute(13u, 416u);
  static_assert(small_layout.hidden_offset == 16u);
  static_assert(small_layout.launch_meta_offset == 48u);
  static_assert(small_layout.payload_end == 64u);
  static_assert(small_layout.is_valid());

  // Overflow: 345B explicit -> hidden @ 352..376 -> launch_meta @ 384..400 (> 384).
  constexpr auto overflow_layout = KernargSlotLayout::compute(345u, 416u);
  static_assert(!overflow_layout.is_valid());

  // Stride clamping to >= 416B and 16B alignment.
  constexpr auto clamped = KernargSlotLayout::compute(64u, 256u);
  static_assert(clamped.slot_stride == 416u);
  static_assert(clamped.is_valid());

  CHECK(max_valid.is_valid());
  CHECK(small_layout.is_valid());
  CHECK(!overflow_layout.is_valid());
  CHECK(clamped.slot_stride == kMinKernargSlotStride);
  return true;
}

// ----------------------------------------------------------------------------
// Test 3: Ring Buffer Wraparound & Cached Read Index Refresh / Spin Limit
// ----------------------------------------------------------------------------
bool test_ring_wraparound_and_spin_limit() {
  constexpr uint32_t kCap = 16u;
  alignas(64) std::array<AqlDispatchPacket, kCap> ring{};
  // Start near UINT64_MAX to stress 64-bit write_index / read_index wraparound simultaneously.
  const uint64_t kStartIdx = std::numeric_limits<uint64_t>::max() - 5u;
  uint64_t write_idx = kStartIdx;
  uint64_t read_idx  = kStartIdx;
  uint64_t doorbell  = 0u;

  AqlDoorbellQueue queue;
  CHECK(queue.init(ring.data(), kCap, &write_idx, &read_idx, &doorbell,
                   DoorbellMode::PerPacket, 1u, 32u));

  const auto base_pkt = RetainedPacket<>::make_dispatch(0x1000ULL, 0x2000ULL, 64u);

  // Fill all 16 slots across the UINT64_MAX -> 0 boundary.
  for (uint32_t i = 0u; i < kCap; ++i) {
    uint64_t out_idx = 0u;
    CHECK(queue.submit(base_pkt.with_kernarg(0x2000ULL + i * kMinKernargSlotStride), &out_idx));
    CHECK(out_idx == static_cast<uint64_t>(kStartIdx + i));
    CHECK(doorbell == out_idx);
  }
  CHECK(write_idx == static_cast<uint64_t>(kStartIdx + kCap));
  CHECK(queue.metrics().read_index_refreshes == 0u);  // Cached read_index sufficed for full ring.

  // Queue is now full: next submit must spin 32 times and fail cleanly.
  primitives::reset_host_sleep_counter();
  CHECK(!queue.submit(base_pkt));
  CHECK(queue.metrics().reserve_timeouts == 1u);
  CHECK(queue.metrics().spin_iterations == 32u);
  CHECK(primitives::get_host_sleep_counter() == 32u);

  // Advance consumer read_index by 8 slots across wraparound; cached_read_index should refresh.
  primitives::atomic_store_release_u64(&read_idx, static_cast<uint64_t>(kStartIdx + 8u));
  for (uint32_t i = 0u; i < 8u; ++i) {
    uint64_t out_idx = 0u;
    CHECK(queue.submit(base_pkt.with_grid(128u + i), &out_idx));
    CHECK(out_idx == static_cast<uint64_t>(kStartIdx + kCap + i));
    CHECK(ring[out_idx & (kCap - 1u)].grid_size_x == 128u + i);
  }
  CHECK(queue.cached_read_index() == static_cast<uint64_t>(kStartIdx + 8u));
  CHECK(queue.metrics().packets_published == 24u);
  return true;
}

// ----------------------------------------------------------------------------
// Test 4: UINT64_MAX & UINT32_MAX Boundary Wraparound Arithmetic
// ----------------------------------------------------------------------------
bool test_wraparound_arithmetic_boundaries() {
  constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();
  constexpr uint32_t kU32Max = std::numeric_limits<uint32_t>::max();

  // 1. 64-bit Chain Counter pending check: ((completed - target) >> 63u) != 0
  CHECK(is_chain_pending(0u, 1u));
  CHECK(!is_chain_pending(1u, 1u));
  CHECK(!is_chain_pending(2u, 1u));
  // Across UINT64_MAX -> 0
  CHECK(is_chain_pending(kU64Max, 0u));
  CHECK(is_chain_pending(kU64Max - 5u, 4u));
  CHECK(!is_chain_pending(0u, kU64Max));
  CHECK(!is_chain_pending(4u, kU64Max - 5u));
  CHECK(!is_chain_pending(kU64Max, kU64Max));

  // 2. 32-bit Host-FSM Epoch wraparound skipping 0 (domain 1..UINT32_MAX)
  CHECK(!is_valid_host_fsm_epoch(0u));
  CHECK(is_valid_host_fsm_epoch(1u));
  CHECK(is_valid_host_fsm_epoch(kU32Max));
  CHECK(next_host_fsm_epoch(kU32Max - 1u) == kU32Max);
  CHECK(next_host_fsm_epoch(kU32Max) == 1u);  // Skips 0!
  CHECK(next_host_fsm_epoch(1u) == 2u);
  CHECK(advance_host_fsm_epoch(kU32Max - 2u, 5u) == 3u);  // UINT32_MAX-2 -> -1 -> MAX -> 1 -> 2 -> 3
  CHECK(host_fsm_epoch_pending(kU32Max, 1u));
  CHECK(host_fsm_epoch_pending(kU32Max - 10u, 5u));
  CHECK(!host_fsm_epoch_pending(1u, kU32Max));
  CHECK(!host_fsm_epoch_pending(1u, 1u));
  CHECK(host_fsm_epoch_pending(0u, 1u));

  // 3. 32-bit & 64-bit barrier epoch half-space comparisons
  CHECK(barrier_epoch_lt_u32(kU32Max, 0u));
  CHECK(barrier_epoch_ge_u32(0u, kU32Max));
  CHECK(barrier_epoch_lt_u32(kU32Max - 100u, 50u));
  CHECK(!barrier_epoch_lt_u32(50u, kU32Max - 100u));
  CHECK(barrier_epoch_ge_u32(42u, 42u));

  CHECK(barrier_epoch_lt_u64(kU64Max, 0u));
  CHECK(barrier_epoch_ge_u64(0u, kU64Max));
  CHECK(barrier_epoch_lt_u64(kU64Max - 1000u, 500u));
  CHECK(!barrier_epoch_lt_u64(500u, kU64Max - 1000u));
  CHECK(barrier_epoch_ge_u64(99u, 99u));

  return true;
}

// ----------------------------------------------------------------------------
// Test 5: 2-Lane Chain Counter Synchronization (Independent Lane 0 & Lane 1)
// ----------------------------------------------------------------------------
bool test_dual_lane_chain_synchronization() {
  DualLaneChainBank bank;
  // Initialize Lane 0 near wraparound and Lane 1 at 100 to verify independence.
  const uint64_t lane0_start = std::numeric_limits<uint64_t>::max() - 2u;
  const uint64_t lane1_start = 100u;
  bank.reset(lane0_start, lane1_start);

  alignas(64) std::array<uint8_t, kMinKernargSlotStride * 2u> kernarg_pool{};
  uint8_t* slot0 = kernarg_pool.data();
  uint8_t* slot1 = kernarg_pool.data() + kMinKernargSlotStride;

  const uint64_t lane0_target = static_cast<uint64_t>(lane0_start + 5u);  // Wraps past UINT64_MAX to 2
  const uint64_t lane1_target = lane1_start + 3u;

  const auto rec0 = McuChainRec::make(lane0_target, reinterpret_cast<uintptr_t>(bank.lane_ptr(ChainLane::Lane0)));
  const auto rec1 = McuChainRec::make(lane1_target, reinterpret_cast<uintptr_t>(bank.lane_ptr(ChainLane::Lane1)));

  CHECK(write_chain_rec_to_slot(slot0, kMinKernargSlotStride, rec0));
  CHECK(write_chain_rec_to_slot(slot1, kMinKernargSlotStride, rec1));

  // Initially both lanes are pending.
  CHECK(is_chain_pending(bank.load_completed(ChainLane::Lane0), lane0_target));
  CHECK(is_chain_pending(bank.load_completed(ChainLane::Lane1), lane1_target));

  // Complete Lane 1 first on a worker thread; Lane 0 must remain pending.
  std::thread t1([&]() {
    const auto st = DualLaneChainBank::execute_epilogue_from_slot(slot1, kMinKernargSlotStride);
    if (st != ChainRecStatus::Ok) {
      std::abort();
    }
  });
  t1.join();

  CHECK(bank.wait_until_reached(ChainLane::Lane1, lane1_target, 100u));
  CHECK(is_chain_pending(bank.load_completed(ChainLane::Lane0), lane0_target));

  // Test the spin bound before publication; host s_sleep counts ticks but
  // does not actually deschedule this thread to let the producer run.
  uint32_t spins = 0u;
  CHECK(!bank.wait_until_reached(ChainLane::Lane0, lane0_target, 32u, &spins));
  CHECK(spins == 32u);

  // Complete Lane 0 concurrently across wrap. Yield between bounded polls,
  // including on single-core CI workers. Always join before CHECK can return.
  ChainRecStatus status{};
  std::thread t0([&]() {
    status = DualLaneChainBank::execute_epilogue_from_slot(slot0, kMinKernargSlotStride);
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool reached = false;
  do {
    reached = bank.wait_until_reached(ChainLane::Lane0, lane0_target, 32u);
    if (reached) break;
    std::this_thread::yield();
  } while (std::chrono::steady_clock::now() < deadline);
  t0.join();
  CHECK(status == ChainRecStatus::Ok);
  CHECK(reached);

  CHECK(bank.load_completed(ChainLane::Lane0) == 2u);
  CHECK(bank.load_completed(ChainLane::Lane1) == 103u);
  return true;
}

// ----------------------------------------------------------------------------
// Test 6: Hardware Doorbell Coalescing Savings (per_packet vs coalesce vs first_only)
// ----------------------------------------------------------------------------
bool test_doorbell_coalescing_savings() {
  constexpr uint32_t kCap        = 64u;
  constexpr uint32_t kNumPackets = 37u;  // Non-multiple of 8 to test tail flush!
  constexpr uint32_t kBatch      = 8u;

  alignas(64) std::array<AqlDispatchPacket, kCap> ring{};
  const auto pkt = RetainedPacket<>::make_dispatch(0x4000ULL, 0x8000ULL, 32u);

  // Mode A: per_packet -> 37 doorbell rings.
  uint64_t w_a = 0u, r_a = 0u, db_a = 0u;
  AqlDoorbellQueue q_per;
  CHECK(q_per.init(ring.data(), kCap, &w_a, &r_a, &db_a, DoorbellMode::PerPacket, 1u, 16u));
  for (uint32_t i = 0u; i < kNumPackets; ++i) {
    CHECK(q_per.submit(pkt));
  }
  CHECK(!q_per.flush_doorbell());
  CHECK(q_per.metrics().doorbell_rings == kNumPackets);
  CHECK(q_per.metrics().doorbell_suppressed == 0u);
  CHECK(db_a == kNumPackets - 1u);

  // Mode B: coalesce (batch=8) -> floor(37/8)=4 rings + 1 tail flush = 5 rings (86.5% reduction).
  uint64_t w_b = 0u, r_b = 0u, db_b = 0u;
  AqlDoorbellQueue q_coal;
  CHECK(q_coal.init(ring.data(), kCap, &w_b, &r_b, &db_b, DoorbellMode::Coalesce, kBatch, 16u));
  for (uint32_t i = 0u; i < kNumPackets; ++i) {
    CHECK(q_coal.submit(pkt));
  }
  CHECK(q_coal.metrics().doorbell_rings == 4u);
  CHECK(q_coal.pending_unrung() == 5u);
  CHECK(q_coal.flush_doorbell());
  CHECK(q_coal.metrics().doorbell_rings == 5u);
  CHECK(q_coal.metrics().doorbell_suppressed == 33u);
  CHECK(db_b == kNumPackets - 1u);

  // Mode C: first_only -> 1 doorbell ring for the entire burst (97.3% reduction).
  uint64_t w_c = 0u, r_c = 0u, db_c = 0u;
  AqlDoorbellQueue q_first;
  CHECK(q_first.init(ring.data(), kCap, &w_c, &r_c, &db_c, DoorbellMode::FirstOnly, 1u, 16u));
  for (uint32_t i = 0u; i < kNumPackets; ++i) {
    CHECK(q_first.submit(pkt));
  }
  CHECK(q_first.metrics().doorbell_rings == 1u);
  CHECK(q_first.metrics().doorbell_suppressed == kNumPackets - 1u);
  CHECK(db_c == 0u);  // Only packet 0 rang the doorbell.

  std::printf("  [METRIC] Doorbell rings (N=%u): per_packet=%llu, coalesce(8)+flush=%llu (%.1f%% saved), first_only=%llu (%.1f%% saved)\n",
              kNumPackets,
              static_cast<unsigned long long>(q_per.metrics().doorbell_rings),
              static_cast<unsigned long long>(q_coal.metrics().doorbell_rings),
              100.0 * (1.0 - static_cast<double>(q_coal.metrics().doorbell_rings) / kNumPackets),
              static_cast<unsigned long long>(q_first.metrics().doorbell_rings),
              100.0 * (1.0 - static_cast<double>(q_first.metrics().doorbell_rings) / kNumPackets));
  return true;
}

// ----------------------------------------------------------------------------
// Test 7: McuChainRec Checksum, Magic, and Pointer Corruption Rejection
// ----------------------------------------------------------------------------
bool test_checksum_corruption_rejection() {
  DualLaneChainBank bank;
  bank.reset(0u, 0u);

  alignas(64) std::array<uint8_t, kMinKernargSlotStride> slot{};
  const uint64_t ctr_addr = reinterpret_cast<uintptr_t>(bank.lane_ptr(ChainLane::Lane0));
  const auto valid_rec = McuChainRec::make(42u, ctr_addr);
  CHECK(write_chain_rec_to_slot(slot.data(), kMinKernargSlotStride, valid_rec));

  // 1. Corrupt 1 bit in xor_checksum -> must reject with BadChecksum and NOT update counter.
  slot[kMcuChainRecOffset + 24u] ^= 0x01u;
  CHECK(DualLaneChainBank::execute_epilogue_from_slot(slot.data(), kMinKernargSlotStride) ==
        ChainRecStatus::BadChecksum);
  CHECK(bank.load_completed(ChainLane::Lane0) == 0u);

  // Restore valid record.
  CHECK(write_chain_rec_to_slot(slot.data(), kMinKernargSlotStride, valid_rec));

  // 2. Corrupt 1 bit in target -> must reject with BadChecksum.
  slot[kMcuChainRecOffset + 8u] ^= 0x80u;
  CHECK(DualLaneChainBank::execute_epilogue_from_slot(slot.data(), kMinKernargSlotStride) ==
        ChainRecStatus::BadChecksum);
  CHECK(bank.load_completed(ChainLane::Lane0) == 0u);

  // Restore valid record.
  CHECK(write_chain_rec_to_slot(slot.data(), kMinKernargSlotStride, valid_rec));

  // 3. Corrupt magic -> must reject with BadMagic.
  slot[kMcuChainRecOffset + 0u] ^= 0xFFu;
  CHECK(DualLaneChainBank::execute_epilogue_from_slot(slot.data(), kMinKernargSlotStride) ==
        ChainRecStatus::BadMagic);
  CHECK(bank.load_completed(ChainLane::Lane0) == 0u);

  // 4. Null counter pointer -> write rejected, and raw slot with null ptr rejected.
  const auto null_ptr_rec = McuChainRec::make(99u, 0u);
  CHECK(null_ptr_rec.validate() == ChainRecStatus::NullCounterPtr);
  CHECK(!write_chain_rec_to_slot(slot.data(), kMinKernargSlotStride, null_ptr_rec));
  std::memcpy(slot.data() + kMcuChainRecOffset, &null_ptr_rec, sizeof(McuChainRec));
  CHECK(DualLaneChainBank::execute_epilogue_from_slot(slot.data(), kMinKernargSlotStride) ==
        ChainRecStatus::NullCounterPtr);

  // 5. Undersized stride -> rejected with NullSlot.
  McuChainRec out{};
  CHECK(read_chain_rec_from_slot(slot.data(), 384u, out) == ChainRecStatus::NullSlot);

  // 6. Re-write valid record -> succeeds and publishes 42.
  CHECK(write_chain_rec_to_slot(slot.data(), kMinKernargSlotStride, valid_rec));
  CHECK(DualLaneChainBank::execute_epilogue_from_slot(slot.data(), kMinKernargSlotStride) ==
        ChainRecStatus::Ok);
  CHECK(bank.load_completed(ChainLane::Lane0) == 42u);
  return true;
}

}  // namespace

int main() {
  run_test("aql_two_phase_publication", test_aql_two_phase_publication);
  run_test("kernarg_slot_layout_contract", test_kernarg_slot_layout_contract);
  run_test("ring_wraparound_and_spin_limit", test_ring_wraparound_and_spin_limit);
  run_test("wraparound_arithmetic_boundaries", test_wraparound_arithmetic_boundaries);
  run_test("dual_lane_chain_synchronization", test_dual_lane_chain_synchronization);
  run_test("doorbell_coalescing_savings", test_doorbell_coalescing_savings);
  run_test("checksum_corruption_rejection", test_checksum_corruption_rejection);

  std::printf("SUMMARY: %d/%d tests passed (%d failed)\n",
              g_tests_passed, g_tests_run, g_tests_failed);
  return (g_tests_failed == 0) ? 0 : 1;
}

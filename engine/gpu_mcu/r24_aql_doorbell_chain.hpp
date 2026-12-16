// SPDX-License-Identifier: Apache-2.0
// R24 GPU-MCU Lane 02: AQL Packet Publication, Hardware Doorbell Controller,
// Kernarg Slot Layout Contract, Dual-Lane Chain Counter, and Wraparound-Safe
// Epoch Arithmetic for AMD Radeon RX 7800 XT (gfx1101, RDNA3, Wave32, ROCm 10.2).
//
// Hard Invariants:
// - Clean-room C++20 header-only implementation.
// - Strict alignas(16) / alignas(64) on all packet, kernarg, and chain records.
// - ZERO static const ... std::getenv, ZERO raw atoi(getenv), ZERO DPP bound_ctrl=false.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__HIPCC__)
#define STRATA_R24_HD __host__ __device__
#define STRATA_R24_DEV __device__
#else
#define STRATA_R24_HD
#define STRATA_R24_DEV
#endif

namespace strata::r24::gpu_mcu {

// ============================================================================
// Constants & Contract Parameters
// ============================================================================

inline constexpr uint16_t kAqlPacketTypeInvalid        = 1u;
inline constexpr uint16_t kAqlPacketTypeKernelDispatch = 2u;
inline constexpr uint16_t kAqlPacketTypeBarrierAnd     = 3u;
inline constexpr uint16_t kAqlPacketTypeAgentDispatch  = 4u;
inline constexpr uint16_t kAqlPacketTypeBarrierOr      = 5u;

// Phase-1 invalid header dword (type = INVALID (1), setup = 0).
inline constexpr uint32_t kAqlInvalidDw0 = 1u;

// Kernarg slot layout contract:
//   [0, 384)   : explicit args + 8B-aligned 24B hidden args + 16B-aligned 16B launch meta
//   [384, 416) : trailing 32B McuChainRec
inline constexpr uint32_t kHiddenKernargAlign   = 8u;
inline constexpr uint32_t kHiddenKernargSize    = 24u;
inline constexpr uint32_t kLaunchMetaAlign      = 16u;
inline constexpr uint32_t kLaunchMetaSize       = 16u;
inline constexpr uint32_t kKernargPayloadLimit  = 384u;
inline constexpr uint32_t kMcuChainRecOffset    = 384u;
inline constexpr uint32_t kMcuChainRecSize      = 32u;
inline constexpr uint32_t kMinKernargSlotStride = 416u;

// ASCII "STRACHN1"
inline constexpr uint64_t kMcuChainRecMagic = 0x5354524143484E31ULL;

inline constexpr uint32_t kNumChainLanes        = 2u;
inline constexpr uint32_t kDefaultCoalesceBatch = 8u;
inline constexpr uint32_t kDefaultMaxSpins      = 65536u;

// ============================================================================
// Enums
// ============================================================================

enum class FenceScope : uint16_t {
  None   = 0u,
  Agent  = 1u,
  System = 2u,
};

enum class DoorbellMode : uint8_t {
  PerPacket = 0u,
  Coalesce  = 1u,
  FirstOnly = 2u,
};

enum class ChainLane : uint8_t {
  Lane0 = 0u,
  Lane1 = 1u,
};

enum class ChainRecStatus : uint8_t {
  Ok             = 0u,
  NullSlot       = 1u,
  BadMagic       = 2u,
  NullCounterPtr = 3u,
  BadChecksum    = 4u,
};

// ============================================================================
// gfx1101 Device Primitives & Deterministic CPU Host Equivalents
// ============================================================================

namespace primitives {

#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)

STRATA_R24_DEV inline void atomic_store_relaxed_u32(uint32_t* ptr, uint32_t val) noexcept {
  __scoped_atomic_store_n(ptr, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

STRATA_R24_DEV inline void atomic_store_release_u32(uint32_t* ptr, uint32_t val) noexcept {
  __scoped_atomic_store_n(ptr, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

STRATA_R24_DEV inline uint32_t atomic_load_relaxed_u32(const uint32_t* ptr) noexcept {
  return __scoped_atomic_load_n(const_cast<uint32_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

STRATA_R24_DEV inline uint32_t atomic_load_acquire_u32(const uint32_t* ptr) noexcept {
  return __scoped_atomic_load_n(const_cast<uint32_t*>(ptr), __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}

STRATA_R24_DEV inline void atomic_store_relaxed_u64(uint64_t* ptr, uint64_t val) noexcept {
  __scoped_atomic_store_n(ptr, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

STRATA_R24_DEV inline void atomic_store_release_u64(uint64_t* ptr, uint64_t val) noexcept {
  __scoped_atomic_store_n(ptr, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

STRATA_R24_DEV inline uint64_t atomic_load_relaxed_u64(const uint64_t* ptr) noexcept {
  return __scoped_atomic_load_n(const_cast<uint64_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

STRATA_R24_DEV inline uint64_t atomic_load_acquire_u64(const uint64_t* ptr) noexcept {
  return __scoped_atomic_load_n(const_cast<uint64_t*>(ptr), __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}

STRATA_R24_DEV inline void s_sleep(uint32_t ticks) noexcept {
  // gfx1101 s_sleep takes a compile-time immediate [0..127] (64 cycles per unit).
  if (ticks == 0u) {
    __builtin_amdgcn_s_sleep(0);
  } else if (ticks == 1u) {
    __builtin_amdgcn_s_sleep(1);
  } else if (ticks <= 4u) {
    __builtin_amdgcn_s_sleep(4);
  } else {
    __builtin_amdgcn_s_sleep(16);
  }
}

STRATA_R24_DEV inline void wait_vmcnt_lgkmcnt() noexcept {
  asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
}

STRATA_R24_DEV inline void invalidate_gl0() noexcept {
  asm volatile("buffer_gl0_inv" ::: "memory");
}

#else  // Deterministic CPU host implementation

inline std::atomic<uint64_t>& host_sleep_counter() noexcept {
  static std::atomic<uint64_t> counter{0u};
  return counter;
}

inline void reset_host_sleep_counter() noexcept {
  host_sleep_counter().store(0u, std::memory_order_relaxed);
}

inline uint64_t get_host_sleep_counter() noexcept {
  return host_sleep_counter().load(std::memory_order_relaxed);
}

STRATA_R24_HD inline void atomic_store_relaxed_u32(uint32_t* ptr, uint32_t val) noexcept {
  std::atomic_ref<uint32_t>(*ptr).store(val, std::memory_order_relaxed);
}

STRATA_R24_HD inline void atomic_store_release_u32(uint32_t* ptr, uint32_t val) noexcept {
  std::atomic_ref<uint32_t>(*ptr).store(val, std::memory_order_release);
}

STRATA_R24_HD inline uint32_t atomic_load_relaxed_u32(const uint32_t* ptr) noexcept {
  return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(ptr)).load(std::memory_order_relaxed);
}

STRATA_R24_HD inline uint32_t atomic_load_acquire_u32(const uint32_t* ptr) noexcept {
  return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(ptr)).load(std::memory_order_acquire);
}

STRATA_R24_HD inline void atomic_store_relaxed_u64(uint64_t* ptr, uint64_t val) noexcept {
  std::atomic_ref<uint64_t>(*ptr).store(val, std::memory_order_relaxed);
}

STRATA_R24_HD inline void atomic_store_release_u64(uint64_t* ptr, uint64_t val) noexcept {
  std::atomic_ref<uint64_t>(*ptr).store(val, std::memory_order_release);
}

STRATA_R24_HD inline uint64_t atomic_load_relaxed_u64(const uint64_t* ptr) noexcept {
  return std::atomic_ref<uint64_t>(*const_cast<uint64_t*>(ptr)).load(std::memory_order_relaxed);
}

STRATA_R24_HD inline uint64_t atomic_load_acquire_u64(const uint64_t* ptr) noexcept {
  return std::atomic_ref<uint64_t>(*const_cast<uint64_t*>(ptr)).load(std::memory_order_acquire);
}

STRATA_R24_HD inline void s_sleep(uint32_t ticks) noexcept {
  host_sleep_counter().fetch_add(ticks == 0u ? 1u : ticks, std::memory_order_relaxed);
}

STRATA_R24_HD inline void wait_vmcnt_lgkmcnt() noexcept {
  std::atomic_thread_fence(std::memory_order_acq_rel);
}

STRATA_R24_HD inline void invalidate_gl0() noexcept {
  std::atomic_thread_fence(std::memory_order_acquire);
}

#endif

}  // namespace primitives

// ============================================================================
// Wraparound-Safe Counter & Epoch Arithmetic
// ============================================================================

// 1. 64-bit Chain Counter pending check:
//    Returns true iff completed is strictly behind target in modular 2^64 space
//    (half-space window < 2^63).
STRATA_R24_HD constexpr bool is_chain_pending(uint64_t completed, uint64_t target) noexcept {
  return ((completed - target) >> 63u) != 0u;
}

// 2. 32-bit Host-FSM Epoch wraparound skipping 0 (valid domain: [1..UINT32_MAX]).
STRATA_R24_HD constexpr bool is_valid_host_fsm_epoch(uint32_t epoch) noexcept {
  return epoch != 0u;
}

STRATA_R24_HD constexpr uint32_t next_host_fsm_epoch(uint32_t epoch) noexcept {
  const uint32_t candidate = epoch + 1u;
  return (candidate == 0u) ? 1u : candidate;
}

STRATA_R24_HD constexpr uint32_t advance_host_fsm_epoch(uint32_t epoch, uint32_t steps) noexcept {
  // Normalize 0 to 1 so callers always land in [1..UINT32_MAX].
  const uint64_t base = (epoch == 0u) ? 0ULL : static_cast<uint64_t>(epoch - 1u);
  constexpr uint64_t kMod = 0xFFFFFFFFULL;  // 2^32 - 1 valid non-zero states
  return static_cast<uint32_t>((base + static_cast<uint64_t>(steps)) % kMod) + 1u;
}

// Signed half-space comparison for non-zero 32-bit Host-FSM epochs (domain [1..UINT32_MAX]).
// Returns true iff observed is strictly behind target along the non-zero cycle.
STRATA_R24_HD constexpr bool host_fsm_epoch_pending(uint32_t observed, uint32_t target) noexcept {
  if (observed == target) {
    return false;
  }
  if (observed == 0u) {
    return true;
  }
  if (target == 0u) {
    return false;
  }
  constexpr uint64_t kMod  = 0xFFFFFFFFULL;
  constexpr uint64_t kHalf = kMod / 2ULL;  // 0x7FFFFFFF
  const uint64_t o = static_cast<uint64_t>(observed - 1u);
  const uint64_t t = static_cast<uint64_t>(target - 1u);
  const uint64_t forward_dist = (t >= o) ? (t - o) : (kMod - (o - t));
  return forward_dist > 0ULL && forward_dist <= kHalf;
}

// 3. 32-bit & 64-bit barrier epoch half-space comparisons.
STRATA_R24_HD constexpr bool barrier_epoch_lt_u32(uint32_t a, uint32_t b) noexcept {
  return ((a - b) >> 31u) != 0u;
}

STRATA_R24_HD constexpr bool barrier_epoch_ge_u32(uint32_t a, uint32_t b) noexcept {
  return !barrier_epoch_lt_u32(a, b);
}

STRATA_R24_HD constexpr bool barrier_epoch_lt_u64(uint64_t a, uint64_t b) noexcept {
  return ((a - b) >> 63u) != 0u;
}

STRATA_R24_HD constexpr bool barrier_epoch_ge_u64(uint64_t a, uint64_t b) noexcept {
  return !barrier_epoch_lt_u64(a, b);
}

// ============================================================================
// Alignment Helpers
// ============================================================================

STRATA_R24_HD constexpr uint32_t align_up_u32(uint32_t value, uint32_t alignment) noexcept {
  return (value + (alignment - 1u)) & ~(alignment - 1u);
}

STRATA_R24_HD constexpr bool is_power_of_two_u32(uint32_t value) noexcept {
  return value != 0u && (value & (value - 1u)) == 0u;
}

// ============================================================================
// 64-byte AQL Kernel Dispatch Packet & RetainedPacket Template
// ============================================================================

STRATA_R24_HD constexpr uint16_t make_aql_header(uint16_t packet_type,
                                                 bool barrier,
                                                 FenceScope acquire_scope,
                                                 FenceScope release_scope) noexcept {
  return static_cast<uint16_t>(
      (packet_type & 0xFFu) |
      (barrier ? (1u << 8u) : 0u) |
      ((static_cast<uint16_t>(acquire_scope) & 0x3u) << 9u) |
      ((static_cast<uint16_t>(release_scope) & 0x3u) << 11u));
}

STRATA_R24_HD constexpr uint16_t make_aql_setup(uint16_t dimensions) noexcept {
  return static_cast<uint16_t>(dimensions & 0x3u);
}

STRATA_R24_HD constexpr uint32_t make_aql_dw0(uint16_t header, uint16_t setup) noexcept {
  return (static_cast<uint32_t>(setup) << 16u) | static_cast<uint32_t>(header);
}

STRATA_R24_HD constexpr uint16_t aql_dw0_header(uint32_t dw0) noexcept {
  return static_cast<uint16_t>(dw0 & 0xFFFFu);
}

STRATA_R24_HD constexpr uint16_t aql_dw0_setup(uint32_t dw0) noexcept {
  return static_cast<uint16_t>((dw0 >> 16u) & 0xFFFFu);
}

struct alignas(64) AqlDispatchPacket {
  uint32_t dw0;                   // [0..3]   header (lo16) | setup (hi16)
  uint16_t workgroup_size_x;      // [4..5]
  uint16_t workgroup_size_y;      // [6..7]
  uint16_t workgroup_size_z;      // [8..9]
  uint16_t reserved0;             // [10..11]
  uint32_t grid_size_x;           // [12..15]
  uint32_t grid_size_y;           // [16..19]
  uint32_t grid_size_z;           // [20..23]
  uint32_t private_segment_size;  // [24..27]
  uint32_t group_segment_size;    // [28..31]
  uint64_t kernel_object;         // [32..39]
  uint64_t kernarg_address;       // [40..47]
  uint64_t reserved2;             // [48..55]
  uint64_t completion_signal;     // [56..63]

  STRATA_R24_HD constexpr uint16_t header() const noexcept { return aql_dw0_header(dw0); }
  STRATA_R24_HD constexpr uint16_t setup() const noexcept { return aql_dw0_setup(dw0); }
};

static_assert(sizeof(AqlDispatchPacket) == 64, "AqlDispatchPacket must be exactly 64 bytes");
static_assert(alignof(AqlDispatchPacket) == 64, "AqlDispatchPacket must be 64-byte aligned");
static_assert(std::is_standard_layout_v<AqlDispatchPacket>, "AqlDispatchPacket must be standard layout");
static_assert(std::is_trivially_copyable_v<AqlDispatchPacket>, "AqlDispatchPacket must be trivially copyable");
static_assert(offsetof(AqlDispatchPacket, dw0) == 0);
static_assert(offsetof(AqlDispatchPacket, workgroup_size_x) == 4);
static_assert(offsetof(AqlDispatchPacket, grid_size_x) == 12);
static_assert(offsetof(AqlDispatchPacket, private_segment_size) == 24);
static_assert(offsetof(AqlDispatchPacket, group_segment_size) == 28);
static_assert(offsetof(AqlDispatchPacket, kernel_object) == 32);
static_assert(offsetof(AqlDispatchPacket, kernarg_address) == 40);
static_assert(offsetof(AqlDispatchPacket, completion_signal) == 56);

// The FSM and dynamic MoE rewriter edit this local image, never the queue
// slot itself. Keep separate header/setup fields and 16-byte LDS alignment.
// 64-byte HSA AQL kernel dispatch / barrier-AND packet template retained in LDS
struct alignas(16) AqlKernelDispatchPacket {
  std::uint16_t header{0u};
  std::uint16_t setup{0u};
  std::uint16_t workgroup_size_x{0u};
  std::uint16_t workgroup_size_y{0u};
  std::uint16_t workgroup_size_z{0u};
  std::uint16_t reserved0{0u};
  std::uint32_t grid_size_x{0u};
  std::uint32_t grid_size_y{0u};
  std::uint32_t grid_size_z{0u};
  std::uint32_t private_segment_size{0u};
  std::uint32_t group_segment_size{0u};
  std::uint64_t kernel_object{0u};
  std::uint64_t kernarg_address{0u};
  std::uint64_t reserved2{0u};
  std::uint64_t completion_signal{0u};
};
static_assert(sizeof(AqlKernelDispatchPacket) == 64u, "AqlKernelDispatchPacket must match 64-byte HSA AQL packet");

static_assert(alignof(AqlKernelDispatchPacket) == 16);
static_assert(offsetof(AqlKernelDispatchPacket, kernel_object) == offsetof(AqlDispatchPacket, kernel_object));
static_assert(offsetof(AqlKernelDispatchPacket, kernarg_address) == offsetof(AqlDispatchPacket, kernarg_address));
static_assert(offsetof(AqlKernelDispatchPacket, completion_signal) == offsetof(AqlDispatchPacket, completion_signal));

// RetainedPacket<KernargTag>: Pre-validated AQL dispatch template for fast
// repeated GPU-MCU launches with minimal per-dispatch mutation.
template <typename KernargTag = void>
struct alignas(64) RetainedPacket {
  uint32_t final_dw0            = 0u;
  uint16_t workgroup_size_x     = 32u;  // Wave32 default for gfx1101
  uint16_t workgroup_size_y     = 1u;
  uint16_t workgroup_size_z     = 1u;
  uint16_t reserved0            = 0u;
  uint32_t grid_size_x          = 32u;
  uint32_t grid_size_y          = 1u;
  uint32_t grid_size_z          = 1u;
  uint32_t private_segment_size = 0u;
  uint32_t group_segment_size   = 0u;
  uint64_t kernel_object        = 0u;
  uint64_t kernarg_address      = 0u;
  uint64_t reserved2            = 0u;
  uint64_t completion_signal    = 0u;

  STRATA_R24_HD static constexpr RetainedPacket make_dispatch(
      uint64_t kernel_obj,
      uint64_t kernarg_addr,
      uint32_t grid_x,
      uint32_t grid_y = 1u,
      uint32_t grid_z = 1u,
      uint16_t wg_x = 32u,
      uint16_t wg_y = 1u,
      uint16_t wg_z = 1u,
      uint16_t dims = 1u,
      bool barrier = false,
      FenceScope acq = FenceScope::Agent,
      FenceScope rel = FenceScope::Agent,
      uint32_t private_seg = 0u,
      uint32_t group_seg = 0u,
      uint64_t comp_signal = 0u) noexcept {
    RetainedPacket pkt{};
    pkt.final_dw0 = make_aql_dw0(
        make_aql_header(kAqlPacketTypeKernelDispatch, barrier, acq, rel),
        make_aql_setup(dims));
    pkt.workgroup_size_x     = wg_x;
    pkt.workgroup_size_y     = wg_y;
    pkt.workgroup_size_z     = wg_z;
    pkt.reserved0            = 0u;
    pkt.grid_size_x          = grid_x;
    pkt.grid_size_y          = grid_y;
    pkt.grid_size_z          = grid_z;
    pkt.private_segment_size = private_seg;
    pkt.group_segment_size   = group_seg;
    pkt.kernel_object        = kernel_obj;
    pkt.kernarg_address      = kernarg_addr;
    pkt.reserved2            = 0u;
    pkt.completion_signal    = comp_signal;
    return pkt;
  }

  STRATA_R24_HD constexpr RetainedPacket with_kernarg(uint64_t kernarg_addr) const noexcept {
    RetainedPacket copy = *this;
    copy.kernarg_address = kernarg_addr;
    return copy;
  }

  STRATA_R24_HD constexpr RetainedPacket with_grid(uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u) const noexcept {
    RetainedPacket copy = *this;
    copy.grid_size_x = gx;
    copy.grid_size_y = gy;
    copy.grid_size_z = gz;
    return copy;
  }

  STRATA_R24_HD constexpr RetainedPacket with_signal(uint64_t signal) const noexcept {
    RetainedPacket copy = *this;
    copy.completion_signal = signal;
    return copy;
  }

  // Two-phase AQL packet publication into a reserved ring slot:
  //   Phase 1: Write kAqlInvalidDw0 (1u) relaxed to dw0.
  //   Phase 2: Populate offsets 4..63.
  //   Phase 3: Publish final_dw0 with release semantics.
  STRATA_R24_HD void publish_to_slot(AqlDispatchPacket* slot) const noexcept {
    // Phase 1: Invalidate packet header relaxed before mutating body.
    primitives::atomic_store_relaxed_u32(&slot->dw0, kAqlInvalidDw0);

    // Phase 2: Populate payload bytes 4..63.
    slot->workgroup_size_x     = workgroup_size_x;
    slot->workgroup_size_y     = workgroup_size_y;
    slot->workgroup_size_z     = workgroup_size_z;
    slot->reserved0            = reserved0;
    slot->grid_size_x          = grid_size_x;
    slot->grid_size_y          = grid_size_y;
    slot->grid_size_z          = grid_size_z;
    slot->private_segment_size = private_segment_size;
    slot->group_segment_size   = group_segment_size;
    slot->kernel_object        = kernel_object;
    slot->kernarg_address      = kernarg_address;
    slot->reserved2            = reserved2;
    slot->completion_signal    = completion_signal;

    // Phase 3: Commit final dw0 (header + setup) with release semantics.
    primitives::atomic_store_release_u32(&slot->dw0, final_dw0);
  }
};

static_assert(sizeof(RetainedPacket<>) == 64, "RetainedPacket must be 64 bytes");
static_assert(alignof(RetainedPacket<>) == 64, "RetainedPacket must be 64-byte aligned");

// ============================================================================
// Kernarg Slot Layout Contract & McuChainRec
// ============================================================================

struct alignas(8) HiddenKernargBlock {
  uint64_t offset_x = 0u;
  uint64_t offset_y = 0u;
  uint64_t offset_z = 0u;
};
static_assert(sizeof(HiddenKernargBlock) == kHiddenKernargSize);
static_assert(alignof(HiddenKernargBlock) == kHiddenKernargAlign);

struct alignas(16) LaunchMetaBlock {
  uint32_t dispatch_id = 0u;
  uint32_t host_epoch  = 1u;
  uint32_t lane_id     = 0u;
  uint32_t flags       = 0u;
};
static_assert(sizeof(LaunchMetaBlock) == kLaunchMetaSize);
static_assert(alignof(LaunchMetaBlock) == kLaunchMetaAlign);

struct alignas(16) McuChainRec {
  uint64_t magic        = kMcuChainRecMagic;
  uint64_t target       = 0u;
  uint64_t ctr_ptr      = 0u;
  uint64_t xor_checksum = 0u;

  STRATA_R24_HD static constexpr uint64_t compute_checksum(uint64_t m,
                                                           uint64_t tgt,
                                                           uint64_t ptr) noexcept {
    return m ^ tgt ^ ptr;
  }

  STRATA_R24_HD static constexpr McuChainRec make(uint64_t target_val,
                                                  uint64_t counter_ptr) noexcept {
    McuChainRec rec{};
    rec.magic        = kMcuChainRecMagic;
    rec.target       = target_val;
    rec.ctr_ptr      = counter_ptr;
    rec.xor_checksum = compute_checksum(rec.magic, rec.target, rec.ctr_ptr);
    return rec;
  }

  STRATA_R24_HD constexpr ChainRecStatus validate() const noexcept {
    if (magic != kMcuChainRecMagic) {
      return ChainRecStatus::BadMagic;
    }
    if (ctr_ptr == 0u) {
      return ChainRecStatus::NullCounterPtr;
    }
    if (xor_checksum != compute_checksum(magic, target, ctr_ptr)) {
      return ChainRecStatus::BadChecksum;
    }
    return ChainRecStatus::Ok;
  }
};

static_assert(sizeof(McuChainRec) == kMcuChainRecSize, "McuChainRec must be 32 bytes");
static_assert(alignof(McuChainRec) == 16, "McuChainRec must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<McuChainRec>);

struct KernargSlotLayout {
  uint32_t explicit_size      = 0u;
  uint32_t hidden_offset      = 0u;
  uint32_t launch_meta_offset = 0u;
  uint32_t payload_end        = 0u;
  uint32_t chain_rec_offset   = kMcuChainRecOffset;
  uint32_t slot_stride        = kMinKernargSlotStride;

  STRATA_R24_HD static constexpr KernargSlotLayout compute(
      uint32_t explicit_bytes,
      uint32_t requested_stride = kMinKernargSlotStride) noexcept {
    KernargSlotLayout layout{};
    layout.explicit_size      = explicit_bytes;
    layout.hidden_offset      = align_up_u32(explicit_bytes, kHiddenKernargAlign);
    layout.launch_meta_offset = align_up_u32(layout.hidden_offset + kHiddenKernargSize, kLaunchMetaAlign);
    layout.payload_end        = layout.launch_meta_offset + kLaunchMetaSize;
    layout.chain_rec_offset   = kMcuChainRecOffset;
    layout.slot_stride        = (requested_stride < kMinKernargSlotStride)
                                    ? kMinKernargSlotStride
                                    : align_up_u32(requested_stride, 16u);
    return layout;
  }

  STRATA_R24_HD constexpr bool is_valid() const noexcept {
    return (payload_end <= kKernargPayloadLimit) &&
           (hidden_offset % kHiddenKernargAlign == 0u) &&
           (launch_meta_offset % kLaunchMetaAlign == 0u) &&
           (chain_rec_offset == kMcuChainRecOffset) &&
           (slot_stride >= kMinKernargSlotStride) &&
           (slot_stride % 16u == 0u);
  }
};

// Write/read McuChainRec into the trailing [384, 416) bytes of a kernarg slot.
STRATA_R24_HD inline bool write_chain_rec_to_slot(uint8_t* kernarg_slot,
                                                  uint32_t slot_stride,
                                                  const McuChainRec& rec) noexcept {
  if (kernarg_slot == nullptr || slot_stride < kMinKernargSlotStride) {
    return false;
  }
  if (rec.validate() != ChainRecStatus::Ok) {
    return false;
  }
  std::memcpy(kernarg_slot + kMcuChainRecOffset, &rec, sizeof(McuChainRec));
  return true;
}

STRATA_R24_HD inline ChainRecStatus read_chain_rec_from_slot(const uint8_t* kernarg_slot,
                                                             uint32_t slot_stride,
                                                             McuChainRec& out_rec) noexcept {
  if (kernarg_slot == nullptr || slot_stride < kMinKernargSlotStride) {
    return ChainRecStatus::NullSlot;
  }
  std::memcpy(&out_rec, kernarg_slot + kMcuChainRecOffset, sizeof(McuChainRec));
  return out_rec.validate();
}

// ============================================================================
// Dual-Lane Chain Counter Synchronization (Lane 0 / Lane 1)
// ============================================================================

struct alignas(64) ChainCounterSlot {
  uint64_t completed = 0u;
  uint64_t reserved[7] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};
};
static_assert(sizeof(ChainCounterSlot) == 64);
static_assert(alignof(ChainCounterSlot) == 64);

struct alignas(64) DualLaneChainBank {
  ChainCounterSlot lanes[kNumChainLanes]{};

  STRATA_R24_HD uint64_t* lane_ptr(ChainLane lane) noexcept {
    const uint32_t idx = static_cast<uint32_t>(lane) & 1u;
    return &lanes[idx].completed;
  }

  STRATA_R24_HD const uint64_t* lane_ptr(ChainLane lane) const noexcept {
    const uint32_t idx = static_cast<uint32_t>(lane) & 1u;
    return &lanes[idx].completed;
  }

  STRATA_R24_HD void reset(uint64_t lane0_initial = 0u, uint64_t lane1_initial = 0u) noexcept {
    primitives::atomic_store_release_u64(&lanes[0].completed, lane0_initial);
    primitives::atomic_store_release_u64(&lanes[1].completed, lane1_initial);
  }

  STRATA_R24_HD uint64_t load_completed(ChainLane lane) const noexcept {
    return primitives::atomic_load_acquire_u64(lane_ptr(lane));
  }

  STRATA_R24_HD void publish_completed(ChainLane lane, uint64_t value) noexcept {
    primitives::wait_vmcnt_lgkmcnt();
    primitives::atomic_store_release_u64(lane_ptr(lane), value);
  }

  // Device/MCU epilogue helper: validates McuChainRec from kernarg slot and
  // publishes rec.target to the counter pointed to by rec.ctr_ptr.
  STRATA_R24_HD static ChainRecStatus execute_epilogue_from_slot(const uint8_t* kernarg_slot,
                                                                 uint32_t slot_stride) noexcept {
    McuChainRec rec{};
    const ChainRecStatus status = read_chain_rec_from_slot(kernarg_slot, slot_stride, rec);
    if (status != ChainRecStatus::Ok) {
      return status;
    }
    auto* ctr = reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(rec.ctr_ptr));
    primitives::wait_vmcnt_lgkmcnt();
    primitives::atomic_store_release_u64(ctr, rec.target);
    return ChainRecStatus::Ok;
  }

  // Wait until the given lane reaches target (wraparound-safe), bounded by max_spins.
  STRATA_R24_HD bool wait_until_reached(ChainLane lane,
                                        uint64_t target,
                                        uint32_t max_spins = kDefaultMaxSpins,
                                        uint32_t* out_spins = nullptr) const noexcept {
    const uint64_t* ptr = lane_ptr(lane);
    uint32_t spins = 0u;
    while (true) {
      primitives::invalidate_gl0();
      const uint64_t completed = primitives::atomic_load_acquire_u64(ptr);
      if (!is_chain_pending(completed, target)) {
        if (out_spins != nullptr) {
          *out_spins = spins;
        }
        return true;
      }
      if (spins >= max_spins) {
        if (out_spins != nullptr) {
          *out_spins = spins;
        }
        return false;
      }
      primitives::s_sleep(1u);
      ++spins;
    }
  }
};

// ============================================================================
// Hardware Doorbell Controller & AQL Ring Queue
// ============================================================================

struct alignas(16) DoorbellMetrics {
  uint64_t packets_published    = 0u;
  uint64_t doorbell_rings       = 0u;
  uint64_t doorbell_suppressed  = 0u;
  uint64_t read_index_refreshes = 0u;
  uint64_t spin_iterations      = 0u;
  uint64_t reserve_timeouts     = 0u;
};

struct ReserveResult {
  bool     ok               = false;
  uint64_t base_write_index = 0u;
  uint32_t spins_used       = 0u;
};

class alignas(64) AqlDoorbellQueue {
 public:
  AqlDoorbellQueue() noexcept = default;

  STRATA_R24_HD bool init(AqlDispatchPacket* ring_base,
                          uint32_t ring_capacity,
                          uint64_t* write_index_ptr,
                          const uint64_t* read_index_ptr,
                          uint64_t* doorbell_ptr,
                          DoorbellMode mode = DoorbellMode::Coalesce,
                          uint32_t coalesce_batch = kDefaultCoalesceBatch,
                          uint32_t max_spins = kDefaultMaxSpins) noexcept {
    if (ring_base == nullptr || write_index_ptr == nullptr ||
        read_index_ptr == nullptr || doorbell_ptr == nullptr ||
        !is_power_of_two_u32(ring_capacity)) {
      return false;
    }
    ring_base_           = ring_base;
    ring_capacity_       = ring_capacity;
    ring_mask_           = static_cast<uint64_t>(ring_capacity - 1u);
    write_index_ptr_     = write_index_ptr;
    read_index_ptr_      = read_index_ptr;
    doorbell_ptr_        = doorbell_ptr;
    mode_                = mode;
    coalesce_batch_      = (coalesce_batch == 0u) ? 1u : coalesce_batch;
    max_spins_           = max_spins;
    cached_read_index_   = primitives::atomic_load_acquire_u64(read_index_ptr_);
    pending_unrung_      = 0u;
    first_bell_rung_     = false;
    last_published_idx_  = 0u;
    has_published_any_   = false;
    metrics_             = DoorbellMetrics{};
    return true;
  }

  STRATA_R24_HD void set_doorbell_mode(DoorbellMode mode,
                                       uint32_t coalesce_batch = kDefaultCoalesceBatch) noexcept {
    mode_           = mode;
    coalesce_batch_ = (coalesce_batch == 0u) ? 1u : coalesce_batch;
    pending_unrung_ = 0u;
    first_bell_rung_ = false;
  }

  STRATA_R24_HD void reset_first_only_state() noexcept {
    first_bell_rung_ = false;
  }

  // Reserve `count` contiguous slots in the AQL ring using cached_read_index
  // and bounded spin-waiting on read_index.
  STRATA_R24_HD ReserveResult reserve_slots(uint32_t count) noexcept {
    ReserveResult res{};
    if (count == 0u || count > ring_capacity_) {
      return res;
    }

    const uint64_t cur_write = primitives::atomic_load_relaxed_u64(write_index_ptr_);
    uint32_t spins = 0u;

    while (true) {
      // Unsigned modular subtraction handles 64-bit wraparound cleanly.
      const uint64_t in_flight = cur_write - cached_read_index_;
      if (in_flight + static_cast<uint64_t>(count) <= static_cast<uint64_t>(ring_capacity_)) {
        res.ok               = true;
        res.base_write_index = cur_write;
        res.spins_used       = spins;
        return res;
      }

      // Refresh cached_read_index from hardware/consumer read_index.
      primitives::invalidate_gl0();
      cached_read_index_ = primitives::atomic_load_acquire_u64(read_index_ptr_);
      ++metrics_.read_index_refreshes;

      const uint64_t refreshed_in_flight = cur_write - cached_read_index_;
      if (refreshed_in_flight + static_cast<uint64_t>(count) <= static_cast<uint64_t>(ring_capacity_)) {
        res.ok               = true;
        res.base_write_index = cur_write;
        res.spins_used       = spins;
        return res;
      }

      if (spins >= max_spins_) {
        ++metrics_.reserve_timeouts;
        res.ok         = false;
        res.spins_used = spins;
        return res;
      }

      primitives::s_sleep(1u);
      ++spins;
      ++metrics_.spin_iterations;
    }
  }

  // Reserve 1 slot, execute two-phase publication, advance write_index,
  // and ring the hardware doorbell according to the active DoorbellMode.
  template <typename KernargTag>
  STRATA_R24_HD bool submit(const RetainedPacket<KernargTag>& pkt,
                            uint64_t* out_packet_index = nullptr) noexcept {
    const ReserveResult res = reserve_slots(1u);
    if (!res.ok) {
      return false;
    }

    const uint64_t pkt_idx = res.base_write_index;
    AqlDispatchPacket* slot = &ring_base_[pkt_idx & ring_mask_];

    // Two-phase publication:
    //   1. dw0 = kAqlInvalidDw0 (relaxed)
    //   2. payload bytes 4..63
    //   3. dw0 = final_dw0 (release)
    pkt.publish_to_slot(slot);

    // Advance ring write_index with release semantics.
    primitives::atomic_store_release_u64(write_index_ptr_, pkt_idx + 1u);

    last_published_idx_ = pkt_idx;
    has_published_any_  = true;
    ++metrics_.packets_published;

    if (out_packet_index != nullptr) {
      *out_packet_index = pkt_idx;
    }

    apply_doorbell_policy(pkt_idx);
    return true;
  }

  // Flush any coalesced, un-rung packets to the hardware doorbell.
  STRATA_R24_HD bool flush_doorbell() noexcept {
    if (!has_published_any_ || pending_unrung_ == 0u) {
      return false;
    }
    ring_hardware_doorbell(last_published_idx_);
    pending_unrung_ = 0u;
    return true;
  }

  STRATA_R24_HD uint64_t cached_read_index() const noexcept { return cached_read_index_; }
  STRATA_R24_HD uint32_t ring_capacity() const noexcept { return ring_capacity_; }
  STRATA_R24_HD uint32_t pending_unrung() const noexcept { return pending_unrung_; }
  STRATA_R24_HD DoorbellMode mode() const noexcept { return mode_; }
  STRATA_R24_HD const DoorbellMetrics& metrics() const noexcept { return metrics_; }

 private:
  STRATA_R24_HD void ring_hardware_doorbell(uint64_t packet_index) noexcept {
    primitives::wait_vmcnt_lgkmcnt();
    primitives::atomic_store_release_u64(doorbell_ptr_, packet_index);
    ++metrics_.doorbell_rings;
  }

  STRATA_R24_HD void apply_doorbell_policy(uint64_t pkt_idx) noexcept {
    switch (mode_) {
      case DoorbellMode::PerPacket:
        ring_hardware_doorbell(pkt_idx);
        pending_unrung_ = 0u;
        break;

      case DoorbellMode::Coalesce:
        ++pending_unrung_;
        if (pending_unrung_ >= coalesce_batch_) {
          ring_hardware_doorbell(pkt_idx);
          pending_unrung_ = 0u;
        } else {
          ++metrics_.doorbell_suppressed;
        }
        break;

      case DoorbellMode::FirstOnly:
        if (!first_bell_rung_) {
          ring_hardware_doorbell(pkt_idx);
          first_bell_rung_ = true;
          pending_unrung_  = 0u;
        } else {
          ++pending_unrung_;
          ++metrics_.doorbell_suppressed;
        }
        break;
    }
  }

  AqlDispatchPacket* ring_base_          = nullptr;
  uint64_t*          write_index_ptr_    = nullptr;
  const uint64_t*    read_index_ptr_     = nullptr;
  uint64_t*          doorbell_ptr_       = nullptr;
  uint64_t           ring_mask_          = 0u;
  uint64_t           cached_read_index_  = 0u;
  uint64_t           last_published_idx_ = 0u;
  uint32_t           ring_capacity_      = 0u;
  uint32_t           coalesce_batch_     = kDefaultCoalesceBatch;
  uint32_t           max_spins_          = kDefaultMaxSpins;
  uint32_t           pending_unrung_     = 0u;
  DoorbellMode       mode_               = DoorbellMode::Coalesce;
  bool               first_bell_rung_    = false;
  bool               has_published_any_  = false;
  DoorbellMetrics    metrics_{};
};

}  // namespace strata::r24::gpu_mcu

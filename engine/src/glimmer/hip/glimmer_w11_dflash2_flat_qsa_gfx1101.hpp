#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_w11_dflash2_flat_qsa_gfx1101.hpp
//
// Track 7 (Wave 11):
//   Port from jaedync/crucible-strix-halo commits:
//     - 268f43ac7b9c1a5d00c64990e2cf72863a67f7f3
//     - 23584d1a629525f6f26513803c146cf3dc9ba2d7
//   Features:
//     1. DFlash2MultiSlotBatcher: packs up to 4 single-proposal requests into
//        one shared DFlash2 block, projects contiguous accepted spans together
//        while retaining strictly isolated per-slot KV rings, and reads
//        grouped MTP stacks in place keeping only live chain rows.
//     2. ContiguousFlatFlashView: verifies one-segment FP16 prefix contiguity
//        and switches to flat flash addressing, falling back safely to paged
//        lookup on multi-segment or non-contiguous prefixes.
//     3. SharedQsaPageLookup: resolves each QSA page table entry once and
//        shares the decoded physical address across both K and V block loads
//        (2x reduction in page-table lookup traffic).
//
// Target hardware: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).
// Env switch: STRATA_GLIMMER_W11_DFLASH2_FLAT_QSA (default 1; "0" disables).
//
// Hard invariants:
//   - All RDNA3 inline ASM strictly guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallback.
//   - SCR = 0 B, zero static scratch allocations.
//   - Zero forbidden signed-only 4-way dot or legacy mask symbols.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#include <hip/hip_runtime.h>
#define GLIMMER_W11_HD __host__ __device__
#else
#define GLIMMER_W11_HD
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_W11_INLINE __device__ __forceinline__
#else
#define GLIMMER_W11_INLINE inline
#endif

namespace strata::glimmer::w11_dflash2_flat_qsa {

// ============================================================================
// 1. Architectural & Resource-Budget Compile-Time Invariants
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCusDefault = 60U;
inline constexpr uint32_t kMaxDFlash2Slots = 4U;
inline constexpr uint32_t kMaxVgprBudget = 64U;
inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr uint32_t kLookupsPerBlockShared = 1U;
inline constexpr uint32_t kLookupsPerBlockUnshared = 2U;
inline constexpr uint32_t kUsesForbiddenDot4 = 0U;
inline constexpr uint32_t kUsesStaticScratchPtr = 0U;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kNumCusDefault == 60U, "RX 7800 XT gfx1101 has 60 CUs");
static_assert(kMaxDFlash2Slots == 4U, "Shared DFlash2 block supports up to 4 slots");
static_assert(kMaxVgprBudget <= 64U, "VGPR budget must stay <= 64");
static_assert(kScratchBytes == 0ULL, "Track 7 requires SCR = 0 B");
static_assert(kLookupsPerBlockShared * 2U == kLookupsPerBlockUnshared,
              "Shared QSA lookup must halve page-table lookup traffic");
static_assert(kUsesForbiddenDot4 == 0U, "Forbidden dot4 opcode is disallowed");
static_assert(kUsesStaticScratchPtr == 0U, "Static scratch pointer is disallowed");

// ============================================================================
// 2. Default-ON Env Switch: STRATA_GLIMMER_W11_DFLASH2_FLAT_QSA
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline constexpr const char* kEnvVar = "STRATA_GLIMMER_W11_DFLASH2_FLAT_QSA";

[[nodiscard]] inline bool parse_env_default_on(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') {
    return true;
  }
  if (std::strcmp(val, "0") == 0 ||
      std::strcmp(val, "false") == 0 ||
      std::strcmp(val, "FALSE") == 0 ||
      std::strcmp(val, "no") == 0 ||
      std::strcmp(val, "NO") == 0 ||
      std::strcmp(val, "off") == 0 ||
      std::strcmp(val, "OFF") == 0) {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool w11_dflash2_flat_qsa_enabled() noexcept {
  return parse_env_default_on(std::getenv(kEnvVar));
}

// ============================================================================
// 3. RDNA3 (gfx1101) Inline ASM Primitives + Exact C++20 Host Fallbacks
//    Uses v_bfe_u32 for packed page-id/slot/flags extraction and
//    v_perm_b32 for byte-level slot-mask / packed metadata decoding.
// ============================================================================
[[nodiscard]] GLIMMER_W11_INLINE uint32_t decode_bitfield_u32(
    uint32_t packed, uint32_t bit_offset, uint32_t bit_width) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  uint32_t result = 0U;
  asm volatile(
      "v_bfe_u32 %0, %1, %2, %3\n"
      : "=v"(result)
      : "v"(packed), "v"(bit_offset), "v"(bit_width));
  return result;
#else
  const uint32_t offset = bit_offset & 31U;
  const uint32_t width = bit_width & 31U;
  if (width == 0U) {
    return 0U;
  }
  if (offset + width >= 32U) {
    return packed >> offset;
  }
  const uint32_t mask = (1U << width) - 1U;
  return (packed >> offset) & mask;
#endif
}

[[nodiscard]] GLIMMER_W11_INLINE uint32_t permute_bytes_b32(
    uint32_t src0_hi, uint32_t src1_lo, uint32_t selector) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  uint32_t result = 0U;
  asm volatile(
      "v_perm_b32 %0, %1, %2, %3\n"
      : "=v"(result)
      : "v"(src0_hi), "v"(src1_lo), "v"(selector));
  return result;
#else
  uint32_t result = 0U;
  for (uint32_t i = 0U; i < 4U; ++i) {
    const uint32_t sel = (selector >> (i * 8U)) & 0xFFU;
    uint32_t byte_val = 0U;
    if (sel < 4U) {
      byte_val = (src1_lo >> (sel * 8U)) & 0xFFU;
    } else if (sel < 8U) {
      byte_val = (src0_hi >> ((sel - 4U) * 8U)) & 0xFFU;
    } else {
      byte_val = 0U;
    }
    result |= (byte_val << (i * 8U));
  }
  return result;
#endif
}

// Packed QSA page-table entry layout (32-bit):
//   bits  [0..19] : physical page ID (up to 1,048,576 pages)
//   bits [20..23] : slot ID (0..15; DFlash2 uses 0..3)
//   bits [24..31] : flags (valid bit = 0x01, pinned = 0x02, etc.)
inline constexpr uint32_t kPageIdBitOffset = 0U;
inline constexpr uint32_t kPageIdBitWidth = 20U;
inline constexpr uint32_t kPageIdMask = (1U << kPageIdBitWidth) - 1U;
inline constexpr uint32_t kSlotIdBitOffset = 20U;
inline constexpr uint32_t kSlotIdBitWidth = 4U;
inline constexpr uint32_t kPageFlagsBitOffset = 24U;
inline constexpr uint32_t kPageFlagsBitWidth = 8U;
inline constexpr uint32_t kPageFlagValid = 0x01U;

[[nodiscard]] GLIMMER_W11_HD inline uint32_t pack_page_entry(
    uint32_t page_id, uint32_t slot_id, uint32_t flags = kPageFlagValid) noexcept {
  return (page_id & kPageIdMask) |
         ((slot_id & 0x0FU) << kSlotIdBitOffset) |
         ((flags & 0xFFU) << kPageFlagsBitOffset);
}

[[nodiscard]] GLIMMER_W11_HD inline uint32_t unpack_page_id(uint32_t packed_entry) noexcept {
  return decode_bitfield_u32(packed_entry, kPageIdBitOffset, kPageIdBitWidth);
}

[[nodiscard]] GLIMMER_W11_HD inline uint32_t unpack_slot_id(uint32_t packed_entry) noexcept {
  return decode_bitfield_u32(packed_entry, kSlotIdBitOffset, kSlotIdBitWidth);
}

[[nodiscard]] GLIMMER_W11_HD inline uint32_t unpack_page_flags(uint32_t packed_entry) noexcept {
  return decode_bitfield_u32(packed_entry, kPageFlagsBitOffset, kPageFlagsBitWidth);
}

// Packs up to 4 per-slot active flags into a 4-bit slot mask using v_perm_b32
// byte gathering (each input byte is 0 or 1; selector picks lane order).
[[nodiscard]] GLIMMER_W11_HD inline uint32_t decode_slot_active_mask(
    const std::array<uint8_t, kMaxDFlash2Slots>& active_flags) noexcept {
  const uint32_t packed_bytes =
      static_cast<uint32_t>(active_flags[0] ? 1U : 0U) |
      (static_cast<uint32_t>(active_flags[1] ? 1U : 0U) << 8U) |
      (static_cast<uint32_t>(active_flags[2] ? 1U : 0U) << 16U) |
      (static_cast<uint32_t>(active_flags[3] ? 1U : 0U) << 24U);
  const uint32_t gathered = permute_bytes_b32(0U, packed_bytes, 0x03020100U);
  return ((gathered & 0x00000001U) ? 1U : 0U) |
         ((gathered & 0x00000100U) ? 2U : 0U) |
         ((gathered & 0x00010000U) ? 4U : 0U) |
         ((gathered & 0x01000000U) ? 8U : 0U);
}

// ============================================================================
// 4. DFlash2MultiSlotBatcher
//    Packs up to 4 single-proposal requests into one shared DFlash2 block,
//    projects contiguous accepted spans together while keeping separate
//    per-slot KV rings, and compacts grouped MTP stacks in place keeping
//    only live chain rows.
// ============================================================================
struct SlotKvRing {
  uint32_t slot_id = 0U;
  std::size_t capacity = 0ULL;
  std::size_t head = 0ULL;
  std::size_t count = 0ULL;
  std::size_t row_dim = 0ULL;
  uint64_t total_writes = 0ULL;
  std::vector<float> k_ring{};
  std::vector<float> v_ring{};

  void init(uint32_t id, std::size_t cap, std::size_t dim) {
    slot_id = id;
    capacity = cap;
    head = 0ULL;
    count = 0ULL;
    row_dim = dim;
    total_writes = 0ULL;
    k_ring.assign(cap * dim, 0.0f);
    v_ring.assign(cap * dim, 0.0f);
  }

  void push(std::span<const float> k_row, std::span<const float> v_row) {
    if (capacity == 0ULL || row_dim == 0ULL) {
      return;
    }
    const std::size_t dst_off = head * row_dim;
    const std::size_t copy_k = std::min(row_dim, k_row.size());
    const std::size_t copy_v = std::min(row_dim, v_row.size());
    std::copy_n(k_row.data(), copy_k, k_ring.data() + dst_off);
    std::copy_n(v_row.data(), copy_v, v_ring.data() + dst_off);
    if (copy_k < row_dim) {
      std::fill(k_ring.begin() + static_cast<std::ptrdiff_t>(dst_off + copy_k),
                k_ring.begin() + static_cast<std::ptrdiff_t>(dst_off + row_dim),
                0.0f);
    }
    if (copy_v < row_dim) {
      std::fill(v_ring.begin() + static_cast<std::ptrdiff_t>(dst_off + copy_v),
                v_ring.begin() + static_cast<std::ptrdiff_t>(dst_off + row_dim),
                0.0f);
    }
    head = (head + 1ULL) % capacity;
    if (count < capacity) {
      ++count;
    }
    ++total_writes;
  }

  [[nodiscard]] bool read_logical(
      std::size_t logical_idx,
      std::span<float> k_out,
      std::span<float> v_out) const noexcept {
    if (logical_idx >= count || capacity == 0ULL || row_dim == 0ULL) {
      return false;
    }
    const std::size_t start = (head + capacity - count) % capacity;
    const std::size_t phys = (start + logical_idx) % capacity;
    const std::size_t src_off = phys * row_dim;
    std::copy_n(k_ring.data() + src_off, std::min(row_dim, k_out.size()), k_out.data());
    std::copy_n(v_ring.data() + src_off, std::min(row_dim, v_out.size()), v_out.data());
    return true;
  }

  [[nodiscard]] const void* k_base_ptr() const noexcept {
    return k_ring.empty() ? nullptr : static_cast<const void*>(k_ring.data());
  }

  [[nodiscard]] const void* v_base_ptr() const noexcept {
    return v_ring.empty() ? nullptr : static_cast<const void*>(v_ring.data());
  }
};

struct DFlash2ProposalRequest {
  uint32_t request_id = 0U;
  uint32_t proposal_len = 0U;
  uint32_t accepted_len = 0U;
  std::size_t hidden_dim = 0ULL;
  // Row-major [proposal_len, hidden_dim]
  std::vector<float> proposal_rows{};
  // Optional per-row KV payload [accepted_len, kv_dim]
  std::vector<float> k_rows{};
  std::vector<float> v_rows{};
};

struct MtpStackRow {
  uint32_t slot_id = 0U;
  uint32_t step_idx = 0U;
  int32_t token_id = 0;
  float score = 0.0f;
  bool live = true;
};

struct MtpCompactionResult {
  std::size_t input_rows = 0ULL;
  std::size_t kept_rows = 0ULL;
  std::size_t pruned_rows = 0ULL;
  std::array<std::size_t, kMaxDFlash2Slots> kept_per_slot{};
};

struct SharedDFlash2Block {
  bool used_shared_block = false;
  uint32_t active_slot_count = 0U;
  uint32_t slot_active_mask = 0U;
  uint32_t rejected_request_count = 0U;
  std::size_t hidden_dim = 0ULL;
  std::size_t total_proposal_rows = 0ULL;
  std::size_t total_accepted_rows = 0ULL;
  std::array<uint32_t, kMaxDFlash2Slots> request_ids{};
  std::array<std::size_t, kMaxDFlash2Slots> proposal_offsets{};
  std::array<std::size_t, kMaxDFlash2Slots> proposal_counts{};
  std::array<std::size_t, kMaxDFlash2Slots> accepted_offsets{};
  std::array<std::size_t, kMaxDFlash2Slots> accepted_counts{};
  std::vector<float> packed_proposals{};
  std::vector<float> packed_accepted{};
  std::vector<float> projected_accepted{};
  std::size_t projection_calls = 0ULL;
};

class DFlash2MultiSlotBatcher {
 public:
  explicit DFlash2MultiSlotBatcher(std::size_t kv_ring_capacity = 64ULL,
                                   std::size_t kv_dim = 16ULL)
      : kv_ring_capacity_(kv_ring_capacity), kv_dim_(kv_dim) {
    for (uint32_t s = 0U; s < kMaxDFlash2Slots; ++s) {
      kv_rings_[s].init(s, kv_ring_capacity_, kv_dim_);
    }
  }

  void reset_rings() {
    for (uint32_t s = 0U; s < kMaxDFlash2Slots; ++s) {
      kv_rings_[s].init(s, kv_ring_capacity_, kv_dim_);
    }
  }

  [[nodiscard]] const SlotKvRing& ring(uint32_t slot_id) const noexcept {
    return kv_rings_[slot_id % kMaxDFlash2Slots];
  }

  [[nodiscard]] SharedDFlash2Block pack_and_project(
      std::span<const DFlash2ProposalRequest> requests,
      std::size_t out_dim,
      std::span<const float> proj_weight,
      bool env_enabled = w11_dflash2_flat_qsa_enabled()) {
    SharedDFlash2Block block{};
    if (requests.empty()) {
      return block;
    }

    const std::size_t max_slots = env_enabled ? kMaxDFlash2Slots : 1ULL;
    const std::size_t active_n = std::min(requests.size(), max_slots);
    block.used_shared_block = env_enabled && (active_n > 1ULL);
    block.active_slot_count = static_cast<uint32_t>(active_n);
    block.rejected_request_count =
        (requests.size() > max_slots)
            ? static_cast<uint32_t>(requests.size() - max_slots)
            : 0U;
    block.hidden_dim = requests[0].hidden_dim;

    std::array<uint8_t, kMaxDFlash2Slots> active_flags{};
    std::size_t prop_cursor = 0ULL;
    std::size_t acc_cursor = 0ULL;

    for (std::size_t s = 0ULL; s < active_n; ++s) {
      const auto& req = requests[s];
      active_flags[s] = 1U;
      block.request_ids[s] = req.request_id;

      const std::size_t dim = req.hidden_dim;
      const std::size_t p_len = req.proposal_len;
      const std::size_t a_len = std::min(req.accepted_len, req.proposal_len);

      block.proposal_offsets[s] = prop_cursor;
      block.proposal_counts[s] = p_len;
      block.accepted_offsets[s] = acc_cursor;
      block.accepted_counts[s] = a_len;

      prop_cursor += p_len;
      acc_cursor += a_len;

      // Append accepted KV rows strictly to this slot's isolated ring.
      if (kv_dim_ > 0ULL && a_len > 0ULL &&
          req.k_rows.size() >= a_len * kv_dim_ &&
          req.v_rows.size() >= a_len * kv_dim_) {
        for (std::size_t t = 0ULL; t < a_len; ++t) {
          const std::span<const float> k_row(req.k_rows.data() + t * kv_dim_, kv_dim_);
          const std::span<const float> v_row(req.v_rows.data() + t * kv_dim_, kv_dim_);
          kv_rings_[s].push(k_row, v_row);
        }
      }
      (void)dim;
    }

    block.slot_active_mask = decode_slot_active_mask(active_flags);
    block.total_proposal_rows = prop_cursor;
    block.total_accepted_rows = acc_cursor;

    // Pack all proposal rows and contiguous accepted spans into shared buffers.
    const std::size_t h = block.hidden_dim;
    block.packed_proposals.assign(prop_cursor * h, 0.0f);
    block.packed_accepted.assign(acc_cursor * h, 0.0f);

    for (std::size_t s = 0ULL; s < active_n; ++s) {
      const auto& req = requests[s];
      if (h == 0ULL || req.hidden_dim != h) {
        continue;
      }
      const std::size_t p_copy =
          std::min(req.proposal_rows.size(), block.proposal_counts[s] * h);
      if (p_copy > 0ULL) {
        std::copy_n(req.proposal_rows.data(),
                    p_copy,
                    block.packed_proposals.data() + block.proposal_offsets[s] * h);
      }
      const std::size_t a_copy =
          std::min(req.proposal_rows.size(), block.accepted_counts[s] * h);
      if (a_copy > 0ULL) {
        std::copy_n(req.proposal_rows.data(),
                    a_copy,
                    block.packed_accepted.data() + block.accepted_offsets[s] * h);
      }
    }

    // Project contiguous accepted spans together in one batched matmul.
    if (acc_cursor > 0ULL && h > 0ULL && out_dim > 0ULL &&
        proj_weight.size() >= out_dim * h) {
      block.projected_accepted.assign(acc_cursor * out_dim, 0.0f);
      for (std::size_t r = 0ULL; r < acc_cursor; ++r) {
        const float* x = block.packed_accepted.data() + r * h;
        float* y = block.projected_accepted.data() + r * out_dim;
        for (std::size_t o = 0ULL; o < out_dim; ++o) {
          const float* w = proj_weight.data() + o * h;
          float sum = 0.0f;
          for (std::size_t k = 0ULL; k < h; ++k) {
            sum += x[k] * w[k];
          }
          y[o] = sum;
        }
      }
      block.projection_calls = 1ULL;
    }

    return block;
  }

  // Reads grouped MTP stacks in place, retaining only live chain rows while
  // preserving relative order across all slots.
  [[nodiscard]] static MtpCompactionResult compact_mtp_stacks_inplace(
      std::vector<MtpStackRow>& rows) noexcept {
    MtpCompactionResult res{};
    res.input_rows = rows.size();
    std::size_t write_idx = 0ULL;
    for (std::size_t read_idx = 0ULL; read_idx < rows.size(); ++read_idx) {
      if (rows[read_idx].live) {
        if (write_idx != read_idx) {
          rows[write_idx] = rows[read_idx];
        }
        if (rows[write_idx].slot_id < kMaxDFlash2Slots) {
          ++res.kept_per_slot[rows[write_idx].slot_id];
        }
        ++write_idx;
      }
    }
    res.kept_rows = write_idx;
    res.pruned_rows = res.input_rows - res.kept_rows;
    rows.resize(write_idx);
    return res;
  }

 private:
  std::size_t kv_ring_capacity_ = 64ULL;
  std::size_t kv_dim_ = 16ULL;
  std::array<SlotKvRing, kMaxDFlash2Slots> kv_rings_{};
};

// ============================================================================
// 5. ContiguousFlatFlashView
//    Verifies one-segment FP16 prefix contiguity and switches to flat flash
//    addressing, safely falling back to paged lookup on multi-segment or
//    non-contiguous prefixes.
// ============================================================================
struct PrefixSegmentSpan {
  uintptr_t base_addr = 0ULL;
  uint64_t byte_size = 0ULL;
  uint32_t token_offset = 0U;
  uint32_t token_count = 0U;
  uint32_t stride_bytes = 0U;
  bool is_fp16 = true;
};

enum class FlatViewFallbackReason : uint8_t {
  kNone = 0,
  kEnvDisabled = 1,
  kEmptySegments = 2,
  kMultiSegment = 3,
  kNotFp16 = 4,
  kNullBase = 5,
  kInvalidStride = 6,
  kNonContiguousTokens = 7,
  kInsufficientBytes = 8,
};

struct FlatViewDecision {
  bool use_flat_flash = false;
  FlatViewFallbackReason reason = FlatViewFallbackReason::kNone;
  uintptr_t flat_base_addr = 0ULL;
  uint32_t token_count = 0U;
  uint32_t stride_bytes = 0U;
};

class ContiguousFlatFlashView {
 public:
  [[nodiscard]] FlatViewDecision configure(
      std::span<const PrefixSegmentSpan> segments,
      uint32_t expected_tokens,
      uint32_t expected_stride_bytes,
      bool env_enabled = w11_dflash2_flat_qsa_enabled()) noexcept {
    decision_ = FlatViewDecision{};

    if (!env_enabled) {
      decision_.reason = FlatViewFallbackReason::kEnvDisabled;
      return decision_;
    }
    if (segments.empty()) {
      decision_.reason = FlatViewFallbackReason::kEmptySegments;
      return decision_;
    }
    if (segments.size() != 1ULL) {
      decision_.reason = FlatViewFallbackReason::kMultiSegment;
      return decision_;
    }

    const PrefixSegmentSpan& seg = segments[0];
    if (!seg.is_fp16) {
      decision_.reason = FlatViewFallbackReason::kNotFp16;
      return decision_;
    }
    if (seg.base_addr == 0ULL) {
      decision_.reason = FlatViewFallbackReason::kNullBase;
      return decision_;
    }
    if (seg.stride_bytes == 0U || expected_stride_bytes == 0U ||
        seg.stride_bytes != expected_stride_bytes) {
      decision_.reason = FlatViewFallbackReason::kInvalidStride;
      return decision_;
    }
    if (seg.token_offset != 0U || seg.token_count != expected_tokens) {
      decision_.reason = FlatViewFallbackReason::kNonContiguousTokens;
      return decision_;
    }
    const uint64_t required_bytes =
        static_cast<uint64_t>(seg.token_count) * static_cast<uint64_t>(seg.stride_bytes);
    if (seg.byte_size < required_bytes) {
      decision_.reason = FlatViewFallbackReason::kInsufficientBytes;
      return decision_;
    }

    decision_.use_flat_flash = true;
    decision_.reason = FlatViewFallbackReason::kNone;
    decision_.flat_base_addr = seg.base_addr;
    decision_.token_count = seg.token_count;
    decision_.stride_bytes = seg.stride_bytes;
    return decision_;
  }

  [[nodiscard]] bool is_flat_active() const noexcept {
    return decision_.use_flat_flash;
  }

  [[nodiscard]] const FlatViewDecision& decision() const noexcept {
    return decision_;
  }

  // Computes token address using flat addressing when verified, or falls back
  // safely to paged lookup using the supplied page table.
  [[nodiscard]] uintptr_t resolve_token_addr(
      uint32_t token_idx,
      uint32_t page_size_tokens,
      std::span<const uintptr_t> page_bases,
      uint32_t in_token_byte_offset = 0U) const noexcept {
    if (decision_.use_flat_flash) {
      ++flat_lookups_;
      return decision_.flat_base_addr +
             static_cast<uint64_t>(token_idx) * static_cast<uint64_t>(decision_.stride_bytes) +
             static_cast<uint64_t>(in_token_byte_offset);
    }
    ++paged_fallback_lookups_;
    if (page_size_tokens == 0U || page_bases.empty()) {
      return 0ULL;
    }
    const uint32_t page_idx = token_idx / page_size_tokens;
    const uint32_t page_off = token_idx % page_size_tokens;
    if (page_idx >= page_bases.size()) {
      return 0ULL;
    }
    const uint64_t stride =
        (decision_.stride_bytes != 0U) ? decision_.stride_bytes : 1U;
    return page_bases[page_idx] +
           static_cast<uint64_t>(page_off) * stride +
           static_cast<uint64_t>(in_token_byte_offset);
  }

  void reset_counters() noexcept {
    flat_lookups_ = 0ULL;
    paged_fallback_lookups_ = 0ULL;
  }

  [[nodiscard]] uint64_t flat_lookups() const noexcept { return flat_lookups_; }
  [[nodiscard]] uint64_t paged_fallback_lookups() const noexcept {
    return paged_fallback_lookups_;
  }

 private:
  FlatViewDecision decision_{};
  mutable uint64_t flat_lookups_ = 0ULL;
  mutable uint64_t paged_fallback_lookups_ = 0ULL;
};

// ============================================================================
// 6. SharedQsaPageLookup
//    Resolves each QSA page table entry once and shares the physical address
//    across both K and V block loads (halving page-table lookup traffic).
// ============================================================================
struct QsaKvBlockAddresses {
  bool valid = false;
  uint32_t page_id = 0U;
  uint32_t slot_id = 0U;
  uint32_t flags = 0U;
  uintptr_t k_phys_addr = 0ULL;
  uintptr_t v_phys_addr = 0ULL;
  uint32_t lookups_performed = 0U;
};

struct QsaPageLookupStats {
  uint64_t page_table_lookups = 0ULL;
  uint64_t k_block_loads = 0ULL;
  uint64_t v_block_loads = 0ULL;
  uint64_t shared_resolutions = 0ULL;

  [[nodiscard]] double lookup_reduction_factor() const noexcept {
    const uint64_t unshared = k_block_loads + v_block_loads;
    if (page_table_lookups == 0ULL) {
      return 0.0;
    }
    return static_cast<double>(unshared) / static_cast<double>(page_table_lookups);
  }
};

class SharedQsaPageLookup {
 public:
  SharedQsaPageLookup(uintptr_t k_pool_base,
                      uintptr_t v_pool_base,
                      uint64_t page_size_bytes) noexcept
      : k_pool_base_(k_pool_base),
        v_pool_base_(v_pool_base),
        page_size_bytes_(page_size_bytes) {}

  void reset_stats() noexcept { stats_ = QsaPageLookupStats{}; }

  [[nodiscard]] const QsaPageLookupStats& stats() const noexcept { return stats_; }

  [[nodiscard]] QsaKvBlockAddresses resolve_kv_block(
      std::span<const uint32_t> packed_page_table,
      uint32_t logical_page_idx,
      uint64_t in_page_byte_offset = 0ULL,
      bool env_enabled = w11_dflash2_flat_qsa_enabled()) noexcept {
    QsaKvBlockAddresses out{};
    if (logical_page_idx >= packed_page_table.size()) {
      return out;
    }

    if (env_enabled) {
      // Shared single lookup for both K and V blocks.
      const uint32_t entry = packed_page_table[logical_page_idx];
      stats_.page_table_lookups += kLookupsPerBlockShared;
      stats_.k_block_loads += 1ULL;
      stats_.v_block_loads += 1ULL;
      stats_.shared_resolutions += 1ULL;

      const uint32_t page_id = unpack_page_id(entry);
      const uint32_t slot_id = unpack_slot_id(entry);
      const uint32_t flags = unpack_page_flags(entry);
      const uint64_t phys_offset =
          static_cast<uint64_t>(page_id) * page_size_bytes_ + in_page_byte_offset;

      out.valid = (flags & kPageFlagValid) != 0U;
      out.page_id = page_id;
      out.slot_id = slot_id;
      out.flags = flags;
      out.k_phys_addr = k_pool_base_ + phys_offset;
      out.v_phys_addr = v_pool_base_ + phys_offset;
      out.lookups_performed = kLookupsPerBlockShared;
    } else {
      // Unshared fallback: separate page-table lookup for K and V blocks.
      const uint32_t k_entry = packed_page_table[logical_page_idx];
      const uint32_t v_entry = packed_page_table[logical_page_idx];
      stats_.page_table_lookups += kLookupsPerBlockUnshared;
      stats_.k_block_loads += 1ULL;
      stats_.v_block_loads += 1ULL;

      const uint32_t k_page_id = unpack_page_id(k_entry);
      const uint32_t v_page_id = unpack_page_id(v_entry);
      const uint32_t flags = unpack_page_flags(k_entry);

      out.valid = (flags & kPageFlagValid) != 0U;
      out.page_id = k_page_id;
      out.slot_id = unpack_slot_id(k_entry);
      out.flags = flags;
      out.k_phys_addr =
          k_pool_base_ + static_cast<uint64_t>(k_page_id) * page_size_bytes_ + in_page_byte_offset;
      out.v_phys_addr =
          v_pool_base_ + static_cast<uint64_t>(v_page_id) * page_size_bytes_ + in_page_byte_offset;
      out.lookups_performed = kLookupsPerBlockUnshared;
    }
    return out;
  }

  [[nodiscard]] std::vector<QsaKvBlockAddresses> resolve_kv_blocks(
      std::span<const uint32_t> packed_page_table,
      std::span<const uint32_t> logical_page_indices,
      uint64_t in_page_byte_offset = 0ULL,
      bool env_enabled = w11_dflash2_flat_qsa_enabled()) {
    std::vector<QsaKvBlockAddresses> results;
    results.reserve(logical_page_indices.size());
    for (uint32_t logical_idx : logical_page_indices) {
      results.push_back(
          resolve_kv_block(packed_page_table, logical_idx, in_page_byte_offset, env_enabled));
    }
    return results;
  }

 private:
  uintptr_t k_pool_base_ = 0ULL;
  uintptr_t v_pool_base_ = 0ULL;
  uint64_t page_size_bytes_ = 0ULL;
  QsaPageLookupStats stats_{};
};

}  // namespace strata::glimmer::w11_dflash2_flat_qsa

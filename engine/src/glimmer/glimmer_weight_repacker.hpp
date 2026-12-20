#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Phase 6: Load-Time Wave32 uint4 SoA Weight Repacker
//
// In-memory, lossless, bit-exact repacking of GGUF quantized weight tensors
// (Magnitude-IQ3_XXS, Q3_K, IQ3_S) for AMD RDNA3 / RX 7800 XT (gfx1101)
// Wave32 execution with 128-bit (uint4 / buffer_load_dwordx4) coalescing.
//
// ZERO modification to disk GGUF files: reads directly from a read-only
// MappedGgufFile / LoadedTensorView span and emits a 128-byte-aligned SoA
// buffer in host or device-staging memory.
//
// SoA Plane Layout (every plane starts on a 128-byte boundary):
//   [0] RepackedTensorHeader (128 B, fixed magic/version/geometry/offsets)
//   [1] d_plane         : FP16 super-block scales, [group][blk][lane] (2 B)
//   [2] sub_scale_plane : sub-block scales/aux
//         - IQ3_XXS : ss (32 B = 2 x uint4 stripes), [group][blk][stripe][lane]
//         - Q3_K    : scales (12 B = 3 x uint32 stripes), [group][blk][stripe][lane]
//         - IQ3_S   : scales (4 B = 1 x uint32), [group][blk][lane]
//   [3] aux_plane       : high-bits / sign / hmask payloads
//         - IQ3_XXS : empty (0 B)
//         - Q3_K    : hmask (32 B = 2 x uint4 stripes), [group][blk][stripe][lane]
//         - IQ3_S   : signs (32 B = 2 x uint4 stripes) then qh (8 B = uint2)
//   [4] qs_plane        : 64 B quant indices = 4 x uint4 stripes,
//                         [group][blk][stripe_0..3][lane_0..31][16 B]
//
// Tail rows when n_rows % 32 != 0 are zero-padded in the final Wave32 group;
// unpack writes back strictly n_rows original rows for bit-exact round-trip.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_mckp_quant_dispatch.hpp"
#include "glimmer_weight_loader.hpp"

#include "strata/common/checked_io.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace strata::glimmer::repack {

// ============================================================================
// Architecture & Format Constants (gfx1101 / RDNA3 Wave32)
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint64_t kPlaneAlignBytes = 128ULL;
inline constexpr uint64_t kUint4Bytes = 16ULL;
inline constexpr uint64_t kGddr6SectorBytes = 32ULL;

inline constexpr uint32_t kRepackMagic = 0x57333252U;  // 'R23W' LE
inline constexpr uint16_t kRepackVersion = 1U;

// Exact GGUF block byte layouts matching strata/quant/strata-quant-common.h:
//   block_iq3_xxs (98 B / 256): d[2] + qs[64] + ss[32]
//   block_q3_K   (110 B / 256): hmask[32] + qs[64] + scales[12] + d[2]
//   block_iq3_s  (110 B / 256): d[2] + qs[64] + qh[8] + signs[32] + scales[4]
inline constexpr size_t kIq3XxsBlockBytes = 98U;
inline constexpr size_t kQ3KBlockBytes = 110U;
inline constexpr size_t kIq3SBlockBytes = 110U;
inline constexpr size_t kSuperBlockElems = 256U;

inline constexpr size_t kQsBytesPerBlock = 64U;
inline constexpr size_t kQsStripesPerBlock = kQsBytesPerBlock / kUint4Bytes;  // 4

inline constexpr size_t kIq3XxsSsBytes = 32U;
inline constexpr size_t kIq3XxsSsStripes = kIq3XxsSsBytes / kUint4Bytes;  // 2

inline constexpr size_t kQ3KHmaskBytes = 32U;
inline constexpr size_t kQ3KHmaskStripes = kQ3KHmaskBytes / kUint4Bytes;  // 2
inline constexpr size_t kQ3KScalesBytes = 12U;
inline constexpr size_t kQ3KScaleStripes = 3U;  // 3 x uint32_t

inline constexpr size_t kIq3SSignsBytes = 32U;
inline constexpr size_t kIq3SSignsStripes = kIq3SSignsBytes / kUint4Bytes;  // 2
inline constexpr size_t kIq3SQhBytes = 8U;
inline constexpr size_t kIq3SScalesBytes = 4U;

static_assert(sizeof(block_iq3_xxs) == kIq3XxsBlockBytes);
static_assert(sizeof(block_q3_K) == kQ3KBlockBytes);
static_assert(sizeof(block_iq3_s) == kIq3SBlockBytes);

// ============================================================================
// Checked Arithmetic Helpers
// ============================================================================
[[nodiscard]] constexpr bool is_repackable_type(mckp::GgmlType type) noexcept {
  return type == mckp::GgmlType::kIQ3_XXS ||
         type == mckp::GgmlType::kQ3_K ||
         type == mckp::GgmlType::kIQ3_S;
}

[[nodiscard]] constexpr bool checked_align_up(uint64_t value,
                                              uint64_t align,
                                              uint64_t& out) noexcept {
  if (align == 0ULL) {
    out = value;
    return true;
  }
  const uint64_t rem = value % align;
  if (rem == 0ULL) {
    out = value;
    return true;
  }
  const uint64_t pad = align - rem;
  return strata::common::checked_add_u64(value, pad, out);
}

[[nodiscard]] constexpr bool checked_mul3_u64(uint64_t a,
                                              uint64_t b,
                                              uint64_t c,
                                              uint64_t& out) noexcept {
  uint64_t tmp = 0ULL;
  return strata::common::checked_mul_u64(a, b, tmp) &&
         strata::common::checked_mul_u64(tmp, c, out);
}

[[nodiscard]] constexpr bool checked_mul4_u64(uint64_t a,
                                              uint64_t b,
                                              uint64_t c,
                                              uint64_t d,
                                              uint64_t& out) noexcept {
  uint64_t tmp = 0ULL;
  return checked_mul3_u64(a, b, c, tmp) &&
         strata::common::checked_mul_u64(tmp, d, out);
}

// ============================================================================
// 128-Byte Aligned SoA Tensor Header (Wire-Stable In-Memory Descriptor)
// ============================================================================
struct alignas(128) RepackedTensorHeader {
  uint32_t magic = kRepackMagic;
  uint16_t version = kRepackVersion;
  uint16_t wave_size = static_cast<uint16_t>(kWaveSize);
  int32_t ggml_type = 0;
  uint32_t plane_align = static_cast<uint32_t>(kPlaneAlignBytes);

  uint64_t n_rows = 0ULL;           // Original output rows (N)
  uint64_t n_cols = 0ULL;           // Inner dimension (K, multiple of 256)
  uint64_t blocks_per_row = 0ULL;   // K / 256
  uint64_t num_wave_groups = 0ULL;  // ceil(n_rows / 32)
  uint64_t padded_rows = 0ULL;      // num_wave_groups * 32

  uint64_t d_offset = 0ULL;          // FP16 super-block scale plane (128 B aligned)
  uint64_t sub_scale_offset = 0ULL;  // Sub-block scale / ss plane (128 B aligned)
  uint64_t aux_offset = 0ULL;        // hmask (Q3_K) or signs+qh (IQ3_S) plane
  uint64_t qs_offset = 0ULL;         // 16-B uint4 striped qs plane (128 B aligned)
  uint64_t qh_sub_offset = 0ULL;     // IQ3_S qh sub-plane offset relative to base
  uint64_t total_bytes = 0ULL;       // Total repacked buffer bytes (128 B aligned)

  uint64_t reserved[2] = {0ULL, 0ULL};
};

static_assert(sizeof(RepackedTensorHeader) == 128U,
              "RepackedTensorHeader must be exactly 128 bytes for gfx1101 alignment");
static_assert(alignof(RepackedTensorHeader) == 128U);

// ============================================================================
// Wave32RepackLayout — Deterministic Geometry & Plane Offset Calculator
// ============================================================================
struct Wave32RepackLayout {
  mckp::GgmlType type = mckp::GgmlType::kIQ3_XXS;
  uint64_t n_rows = 0ULL;
  uint64_t n_cols = 0ULL;
  uint64_t blocks_per_row = 0ULL;
  uint64_t num_wave_groups = 0ULL;
  uint64_t padded_rows = 0ULL;
  uint64_t raw_row_bytes = 0ULL;
  uint64_t raw_total_bytes = 0ULL;

  // Byte offsets from buffer start (all 128-byte aligned)
  uint64_t d_offset = 0ULL;
  uint64_t d_bytes = 0ULL;
  uint64_t sub_scale_offset = 0ULL;
  uint64_t sub_scale_bytes = 0ULL;
  uint64_t aux_offset = 0ULL;
  uint64_t aux_bytes = 0ULL;
  uint64_t qh_sub_offset = 0ULL;  // Relative to buffer start (non-zero for IQ3_S)
  uint64_t qh_bytes = 0ULL;
  uint64_t qs_offset = 0ULL;
  uint64_t qs_bytes = 0ULL;
  uint64_t total_bytes = 0ULL;

  [[nodiscard]] bool valid() const noexcept {
    return is_repackable_type(type) &&
           n_rows > 0ULL &&
           n_cols > 0ULL &&
           (n_cols % kSuperBlockElems) == 0ULL &&
           total_bytes >= sizeof(RepackedTensorHeader);
  }

  [[nodiscard]] static bool compute(mckp::GgmlType t,
                                    uint64_t rows,
                                    uint64_t cols,
                                    Wave32RepackLayout& out,
                                    std::string* err = nullptr) noexcept {
    out = Wave32RepackLayout{};
    if (!is_repackable_type(t)) {
      if (err) *err = "unsupported quant type for Wave32 repack";
      return false;
    }
    if (rows == 0ULL || cols == 0ULL) {
      if (err) *err = "tensor dimensions must be non-zero";
      return false;
    }
    if ((cols % kSuperBlockElems) != 0ULL) {
      if (err) *err = "n_cols must be a positive multiple of 256";
      return false;
    }

    const uint64_t bpr = cols / kSuperBlockElems;
    uint64_t groups_num = 0ULL;
    if (!strata::common::checked_add_u64(rows, kWaveSize - 1ULL, groups_num)) {
      if (err) *err = "wave group count overflow";
      return false;
    }
    const uint64_t num_groups = groups_num / kWaveSize;
    uint64_t pad_rows = 0ULL;
    if (!strata::common::checked_mul_u64(num_groups, kWaveSize, pad_rows)) {
      if (err) *err = "padded row count overflow";
      return false;
    }

    const auto spec = mckp::quant_spec(t);
    uint64_t rb = 0ULL;
    uint64_t raw_tot = 0ULL;
    if (!strata::common::checked_mul_u64(bpr, spec.block_bytes, rb) ||
        !strata::common::checked_mul_u64(rows, rb, raw_tot)) {
      if (err) *err = "raw tensor byte size overflow";
      return false;
    }

    uint64_t gb = 0ULL;  // total (group, blk) pairs
    if (!strata::common::checked_mul_u64(num_groups, bpr, gb)) {
      if (err) *err = "group-block count overflow";
      return false;
    }

    uint64_t cursor = sizeof(RepackedTensorHeader);

    // [1] FP16 super-block scale plane (2 B / lane)
    uint64_t d_off = 0ULL;
    uint64_t d_sz = 0ULL;
    if (!checked_align_up(cursor, kPlaneAlignBytes, d_off) ||
        !checked_mul_u64_wrap_check(gb, kWaveSize * sizeof(uint16_t), d_sz) ||
        !strata::common::checked_add_u64(d_off, d_sz, cursor)) {
      if (err) *err = "d_plane size overflow";
      return false;
    }

    // [2] Sub-block scales plane
    uint64_t sub_off = 0ULL;
    uint64_t sub_sz = 0ULL;
    uint64_t sub_bytes_per_blk = 0ULL;
    if (t == mckp::GgmlType::kIQ3_XXS) {
      sub_bytes_per_blk = kIq3XxsSsBytes;
    } else if (t == mckp::GgmlType::kQ3_K) {
      sub_bytes_per_blk = kQ3KScalesBytes;
    } else {
      sub_bytes_per_blk = kIq3SScalesBytes;
    }
    if (!checked_align_up(cursor, kPlaneAlignBytes, sub_off) ||
        !checked_mul3_u64(gb, kWaveSize, sub_bytes_per_blk, sub_sz) ||
        !strata::common::checked_add_u64(sub_off, sub_sz, cursor)) {
      if (err) *err = "sub_scale_plane size overflow";
      return false;
    }

    // [3] Aux plane (hmask for Q3_K, signs+qh for IQ3_S, empty for IQ3_XXS)
    uint64_t aux_off = 0ULL;
    uint64_t aux_sz = 0ULL;
    uint64_t qh_off = 0ULL;
    uint64_t qh_sz = 0ULL;
    if (!checked_align_up(cursor, kPlaneAlignBytes, aux_off)) {
      if (err) *err = "aux_plane align overflow";
      return false;
    }
    if (t == mckp::GgmlType::kQ3_K) {
      if (!checked_mul3_u64(gb, kWaveSize, kQ3KHmaskBytes, aux_sz) ||
          !strata::common::checked_add_u64(aux_off, aux_sz, cursor)) {
        if (err) *err = "Q3_K hmask plane overflow";
        return false;
      }
    } else if (t == mckp::GgmlType::kIQ3_S) {
      uint64_t signs_sz = 0ULL;
      if (!checked_mul3_u64(gb, kWaveSize, kIq3SSignsBytes, signs_sz) ||
          !strata::common::checked_add_u64(aux_off, signs_sz, cursor) ||
          !checked_align_up(cursor, kPlaneAlignBytes, qh_off) ||
          !checked_mul3_u64(gb, kWaveSize, kIq3SQhBytes, qh_sz) ||
          !strata::common::checked_add_u64(qh_off, qh_sz, cursor)) {
        if (err) *err = "IQ3_S aux plane overflow";
        return false;
      }
      aux_sz = cursor - aux_off;
    } else {
      cursor = aux_off;
    }

    // [4] 16-B uint4 striped qs plane (64 B = 4 x 16 B per block)
    uint64_t qs_off = 0ULL;
    uint64_t qs_sz = 0ULL;
    uint64_t total_sz = 0ULL;
    if (!checked_align_up(cursor, kPlaneAlignBytes, qs_off) ||
        !checked_mul3_u64(gb, kWaveSize, kQsBytesPerBlock, qs_sz) ||
        !strata::common::checked_add_u64(qs_off, qs_sz, cursor) ||
        !checked_align_up(cursor, kPlaneAlignBytes, total_sz)) {
      if (err) *err = "qs_plane size overflow";
      return false;
    }

    // Ensure total fits in host size_t
    if (total_sz > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      if (err) *err = "repacked buffer size exceeds size_t";
      return false;
    }

    out.type = t;
    out.n_rows = rows;
    out.n_cols = cols;
    out.blocks_per_row = bpr;
    out.num_wave_groups = num_groups;
    out.padded_rows = pad_rows;
    out.raw_row_bytes = rb;
    out.raw_total_bytes = raw_tot;
    out.d_offset = d_off;
    out.d_bytes = d_sz;
    out.sub_scale_offset = sub_off;
    out.sub_scale_bytes = sub_sz;
    out.aux_offset = aux_off;
    out.aux_bytes = aux_sz;
    out.qh_sub_offset = qh_off;
    out.qh_bytes = qh_sz;
    out.qs_offset = qs_off;
    out.qs_bytes = qs_sz;
    out.total_bytes = total_sz;
    return true;
  }

  [[nodiscard]] RepackedTensorHeader to_header() const noexcept {
    RepackedTensorHeader h{};
    h.magic = kRepackMagic;
    h.version = kRepackVersion;
    h.wave_size = static_cast<uint16_t>(kWaveSize);
    h.ggml_type = static_cast<int32_t>(type);
    h.plane_align = static_cast<uint32_t>(kPlaneAlignBytes);
    h.n_rows = n_rows;
    h.n_cols = n_cols;
    h.blocks_per_row = blocks_per_row;
    h.num_wave_groups = num_wave_groups;
    h.padded_rows = padded_rows;
    h.d_offset = d_offset;
    h.sub_scale_offset = sub_scale_offset;
    h.aux_offset = aux_offset;
    h.qs_offset = qs_offset;
    h.qh_sub_offset = qh_sub_offset;
    h.total_bytes = total_bytes;
    return h;
  }

  [[nodiscard]] bool matches_header(const RepackedTensorHeader& h) const noexcept {
    return h.magic == kRepackMagic &&
           h.version == kRepackVersion &&
           h.wave_size == kWaveSize &&
           h.ggml_type == static_cast<int32_t>(type) &&
           h.plane_align == kPlaneAlignBytes &&
           h.n_rows == n_rows &&
           h.n_cols == n_cols &&
           h.blocks_per_row == blocks_per_row &&
           h.num_wave_groups == num_wave_groups &&
           h.padded_rows == padded_rows &&
           h.d_offset == d_offset &&
           h.sub_scale_offset == sub_scale_offset &&
           h.aux_offset == aux_offset &&
           h.qs_offset == qs_offset &&
           h.qh_sub_offset == qh_sub_offset &&
           h.total_bytes == total_bytes;
  }

 private:
  [[nodiscard]] static constexpr bool checked_mul_u64_wrap_check(uint64_t a,
                                                                 uint64_t b,
                                                                 uint64_t& out) noexcept {
    return strata::common::checked_mul_u64(a, b, out);
  }
};

// ============================================================================
// Internal Header & Indexing Helpers
// ============================================================================
namespace detail {

[[nodiscard]] inline bool validate_packed_buffer(std::span<const uint8_t> packed,
                                                 mckp::GgmlType expected_type,
                                                 uint64_t expected_rows,
                                                 uint64_t expected_cols,
                                                 Wave32RepackLayout& out_layout,
                                                 std::string* err) noexcept {
  if (packed.size() < sizeof(RepackedTensorHeader)) {
    if (err) *err = "repacked buffer smaller than header";
    return false;
  }
  RepackedTensorHeader hdr{};
  std::memcpy(&hdr, packed.data(), sizeof(hdr));
  if (hdr.magic != kRepackMagic || hdr.version != kRepackVersion) {
    if (err) *err = "invalid repacked tensor header magic/version";
    return false;
  }
  if (!Wave32RepackLayout::compute(expected_type, expected_rows, expected_cols,
                                   out_layout, err)) {
    return false;
  }
  if (!out_layout.matches_header(hdr)) {
    if (err) *err = "repacked tensor header mismatch with requested layout";
    return false;
  }
  if (packed.size() < static_cast<size_t>(out_layout.total_bytes)) {
    if (err) *err = "repacked buffer truncated";
    return false;
  }
  return true;
}

[[nodiscard]] inline size_t d_elem_offset(const Wave32RepackLayout& lay,
                                          size_t gb_idx,
                                          size_t lane) noexcept {
  return static_cast<size_t>(lay.d_offset) +
         (gb_idx * kWaveSize + lane) * sizeof(uint16_t);
}

[[nodiscard]] inline size_t stripe_offset(uint64_t plane_base,
                                          size_t gb_idx,
                                          size_t n_stripes,
                                          size_t stripe_idx,
                                          size_t stripe_bytes,
                                          size_t lane) noexcept {
  return static_cast<size_t>(plane_base) +
         ((gb_idx * n_stripes + stripe_idx) * kWaveSize + lane) * stripe_bytes;
}

}  // namespace detail

// ============================================================================
// 1. IQ3_XXS (98 B / 256) <-> Wave32 uint4 SoA
//    Block layout: d[2] (0..1), q3[64] (2..65), ss[32] (66..97)
// ============================================================================
[[nodiscard]] inline bool repack_iq3_xxs_to_wave32(std::span<const uint8_t> src,
                                                   uint64_t n_rows,
                                                   uint64_t n_cols,
                                                   std::vector<uint8_t>& dst,
                                                   Wave32RepackLayout* out_layout = nullptr,
                                                   std::string* err = nullptr) {
  Wave32RepackLayout lay{};
  if (!Wave32RepackLayout::compute(mckp::GgmlType::kIQ3_XXS, n_rows, n_cols, lay, err)) {
    return false;
  }
  if (src.size() < static_cast<size_t>(lay.raw_total_bytes)) {
    if (err) *err = "IQ3_XXS source buffer truncated";
    return false;
  }

  dst.assign(static_cast<size_t>(lay.total_bytes), 0U);
  const RepackedTensorHeader hdr = lay.to_header();
  std::memcpy(dst.data(), &hdr, sizeof(hdr));

  const size_t bpr = static_cast<size_t>(lay.blocks_per_row);
  const size_t groups = static_cast<size_t>(lay.num_wave_groups);
  const size_t rows = static_cast<size_t>(n_rows);
  const size_t rb = static_cast<size_t>(lay.raw_row_bytes);

  for (size_t g = 0; g < groups; ++g) {
    const size_t row_base = g * kWaveSize;
    for (size_t b = 0; b < bpr; ++b) {
      const size_t gb = g * bpr + b;
      for (size_t lane = 0; lane < kWaveSize; ++lane) {
        const size_t row = row_base + lane;
        if (row >= rows) break;  // Zero-padded tail already initialized
        const uint8_t* blk = src.data() + row * rb + b * kIq3XxsBlockBytes;

        // d (2 B)
        std::memcpy(dst.data() + detail::d_elem_offset(lay, gb, lane), blk, 2U);

        // q3 (64 B = 4 x 16 B uint4 stripes)
        for (size_t s = 0; s < kQsStripesPerBlock; ++s) {
          std::memcpy(dst.data() + detail::stripe_offset(lay.qs_offset, gb,
                                                         kQsStripesPerBlock, s,
                                                         kUint4Bytes, lane),
                      blk + 2U + s * kUint4Bytes, kUint4Bytes);
        }

        // ss (32 B = 2 x 16 B uint4 stripes)
        for (size_t s = 0; s < kIq3XxsSsStripes; ++s) {
          std::memcpy(dst.data() + detail::stripe_offset(lay.sub_scale_offset, gb,
                                                         kIq3XxsSsStripes, s,
                                                         kUint4Bytes, lane),
                      blk + 66U + s * kUint4Bytes, kUint4Bytes);
        }
      }
    }
  }

  if (out_layout) *out_layout = lay;
  return true;
}

[[nodiscard]] inline bool unpack_wave32_to_iq3_xxs(std::span<const uint8_t> packed,
                                                   uint64_t n_rows,
                                                   uint64_t n_cols,
                                                   std::vector<uint8_t>& dst,
                                                   std::string* err = nullptr) {
  Wave32RepackLayout lay{};
  if (!detail::validate_packed_buffer(packed, mckp::GgmlType::kIQ3_XXS,
                                      n_rows, n_cols, lay, err)) {
    return false;
  }

  dst.assign(static_cast<size_t>(lay.raw_total_bytes), 0U);
  const size_t bpr = static_cast<size_t>(lay.blocks_per_row);
  const size_t groups = static_cast<size_t>(lay.num_wave_groups);
  const size_t rows = static_cast<size_t>(n_rows);
  const size_t rb = static_cast<size_t>(lay.raw_row_bytes);

  for (size_t g = 0; g < groups; ++g) {
    const size_t row_base = g * kWaveSize;
    for (size_t b = 0; b < bpr; ++b) {
      const size_t gb = g * bpr + b;
      for (size_t lane = 0; lane < kWaveSize; ++lane) {
        const size_t row = row_base + lane;
        if (row >= rows) break;
        uint8_t* blk = dst.data() + row * rb + b * kIq3XxsBlockBytes;

        std::memcpy(blk, packed.data() + detail::d_elem_offset(lay, gb, lane), 2U);
        for (size_t s = 0; s < kQsStripesPerBlock; ++s) {
          std::memcpy(blk + 2U + s * kUint4Bytes,
                      packed.data() + detail::stripe_offset(lay.qs_offset, gb,
                                                            kQsStripesPerBlock, s,
                                                            kUint4Bytes, lane),
                      kUint4Bytes);
        }
        for (size_t s = 0; s < kIq3XxsSsStripes; ++s) {
          std::memcpy(blk + 66U + s * kUint4Bytes,
                      packed.data() + detail::stripe_offset(lay.sub_scale_offset, gb,
                                                            kIq3XxsSsStripes, s,
                                                            kUint4Bytes, lane),
                      kUint4Bytes);
        }
      }
    }
  }
  return true;
}

// ============================================================================
// 2. Q3_K (110 B / 256) <-> Wave32 uint4 SoA
//    Block layout: hmask[32] (0..31), qs[64] (32..95), scales[12] (96..107), d[2] (108..109)
// ============================================================================
[[nodiscard]] inline bool repack_q3_k_to_wave32(std::span<const uint8_t> src,
                                                uint64_t n_rows,
                                                uint64_t n_cols,
                                                std::vector<uint8_t>& dst,
                                                Wave32RepackLayout* out_layout = nullptr,
                                                std::string* err = nullptr) {
  Wave32RepackLayout lay{};
  if (!Wave32RepackLayout::compute(mckp::GgmlType::kQ3_K, n_rows, n_cols, lay, err)) {
    return false;
  }
  if (src.size() < static_cast<size_t>(lay.raw_total_bytes)) {
    if (err) *err = "Q3_K source buffer truncated";
    return false;
  }

  dst.assign(static_cast<size_t>(lay.total_bytes), 0U);
  const RepackedTensorHeader hdr = lay.to_header();
  std::memcpy(dst.data(), &hdr, sizeof(hdr));

  const size_t bpr = static_cast<size_t>(lay.blocks_per_row);
  const size_t groups = static_cast<size_t>(lay.num_wave_groups);
  const size_t rows = static_cast<size_t>(n_rows);
  const size_t rb = static_cast<size_t>(lay.raw_row_bytes);

  for (size_t g = 0; g < groups; ++g) {
    const size_t row_base = g * kWaveSize;
    for (size_t b = 0; b < bpr; ++b) {
      const size_t gb = g * bpr + b;
      for (size_t lane = 0; lane < kWaveSize; ++lane) {
        const size_t row = row_base + lane;
        if (row >= rows) break;
        const uint8_t* blk = src.data() + row * rb + b * kQ3KBlockBytes;

        // d (2 B)
        std::memcpy(dst.data() + detail::d_elem_offset(lay, gb, lane), blk + 108U, 2U);

        // hmask (32 B = 2 x 16 B uint4 stripes)
        for (size_t s = 0; s < kQ3KHmaskStripes; ++s) {
          std::memcpy(dst.data() + detail::stripe_offset(lay.aux_offset, gb,
                                                         kQ3KHmaskStripes, s,
                                                         kUint4Bytes, lane),
                      blk + s * kUint4Bytes, kUint4Bytes);
        }

        // qs (64 B = 4 x 16 B uint4 stripes)
        for (size_t s = 0; s < kQsStripesPerBlock; ++s) {
          std::memcpy(dst.data() + detail::stripe_offset(lay.qs_offset, gb,
                                                         kQsStripesPerBlock, s,
                                                         kUint4Bytes, lane),
                      blk + 32U + s * kUint4Bytes, kUint4Bytes);
        }

        // scales (12 B = 3 x 4 B uint32 stripes)
        for (size_t s = 0; s < kQ3KScaleStripes; ++s) {
          std::memcpy(dst.data() + detail::stripe_offset(lay.sub_scale_offset, gb,
                                                         kQ3KScaleStripes, s,
                                                         sizeof(uint32_t), lane),
                      blk + 96U + s * sizeof(uint32_t), sizeof(uint32_t));
        }
      }
    }
  }

  if (out_layout) *out_layout = lay;
  return true;
}

[[nodiscard]] inline bool unpack_wave32_to_q3_k(std::span<const uint8_t> packed,
                                                uint64_t n_rows,
                                                uint64_t n_cols,
                                                std::vector<uint8_t>& dst,
                                                std::string* err = nullptr) {
  Wave32RepackLayout lay{};
  if (!detail::validate_packed_buffer(packed, mckp::GgmlType::kQ3_K,
                                      n_rows, n_cols, lay, err)) {
    return false;
  }

  dst.assign(static_cast<size_t>(lay.raw_total_bytes), 0U);
  const size_t bpr = static_cast<size_t>(lay.blocks_per_row);
  const size_t groups = static_cast<size_t>(lay.num_wave_groups);
  const size_t rows = static_cast<size_t>(n_rows);
  const size_t rb = static_cast<size_t>(lay.raw_row_bytes);

  for (size_t g = 0; g < groups; ++g) {
    const size_t row_base = g * kWaveSize;
    for (size_t b = 0; b < bpr; ++b) {
      const size_t gb = g * bpr + b;
      for (size_t lane = 0; lane < kWaveSize; ++lane) {
        const size_t row = row_base + lane;
        if (row >= rows) break;
        uint8_t* blk = dst.data() + row * rb + b * kQ3KBlockBytes;

        std::memcpy(blk + 108U, packed.data() + detail::d_elem_offset(lay, gb, lane), 2U);
        for (size_t s = 0; s < kQ3KHmaskStripes; ++s) {
          std::memcpy(blk + s * kUint4Bytes,
                      packed.data() + detail::stripe_offset(lay.aux_offset, gb,
                                                            kQ3KHmaskStripes, s,
                                                            kUint4Bytes, lane),
                      kUint4Bytes);
        }
        for (size_t s = 0; s < kQsStripesPerBlock; ++s) {
          std::memcpy(blk + 32U + s * kUint4Bytes,
                      packed.data() + detail::stripe_offset(lay.qs_offset, gb,
                                                            kQsStripesPerBlock, s,
                                                            kUint4Bytes, lane),
                      kUint4Bytes);
        }
        for (size_t s = 0; s < kQ3KScaleStripes; ++s) {
          std::memcpy(blk + 96U + s * sizeof(uint32_t),
                      packed.data() + detail::stripe_offset(lay.sub_scale_offset, gb,
                                                            kQ3KScaleStripes, s,
                                                            sizeof(uint32_t), lane),
                      sizeof(uint32_t));
        }
      }
    }
  }
  return true;
}

// ============================================================================
// 3. IQ3_S (110 B / 256) <-> Wave32 uint4 SoA
//    Block layout: d[2] (0..1), qs[64] (2..65), qh[8] (66..73), signs[32] (74..105), scales[4] (106..109)
// ============================================================================
[[nodiscard]] inline bool repack_iq3_s_to_wave32(std::span<const uint8_t> src,
                                                 uint64_t n_rows,
                                                 uint64_t n_cols,
                                                 std::vector<uint8_t>& dst,
                                                 Wave32RepackLayout* out_layout = nullptr,
                                                 std::string* err = nullptr) {
  Wave32RepackLayout lay{};
  if (!Wave32RepackLayout::compute(mckp::GgmlType::kIQ3_S, n_rows, n_cols, lay, err)) {
    return false;
  }
  if (src.size() < static_cast<size_t>(lay.raw_total_bytes)) {
    if (err) *err = "IQ3_S source buffer truncated";
    return false;
  }

  dst.assign(static_cast<size_t>(lay.total_bytes), 0U);
  const RepackedTensorHeader hdr = lay.to_header();
  std::memcpy(dst.data(), &hdr, sizeof(hdr));

  const size_t bpr = static_cast<size_t>(lay.blocks_per_row);
  const size_t groups = static_cast<size_t>(lay.num_wave_groups);
  const size_t rows = static_cast<size_t>(n_rows);
  const size_t rb = static_cast<size_t>(lay.raw_row_bytes);

  for (size_t g = 0; g < groups; ++g) {
    const size_t row_base = g * kWaveSize;
    for (size_t b = 0; b < bpr; ++b) {
      const size_t gb = g * bpr + b;
      for (size_t lane = 0; lane < kWaveSize; ++lane) {
        const size_t row = row_base + lane;
        if (row >= rows) break;
        const uint8_t* blk = src.data() + row * rb + b * kIq3SBlockBytes;

        // d (2 B)
        std::memcpy(dst.data() + detail::d_elem_offset(lay, gb, lane), blk, 2U);

        // qs (64 B = 4 x 16 B uint4 stripes)
        for (size_t s = 0; s < kQsStripesPerBlock; ++s) {
          std::memcpy(dst.data() + detail::stripe_offset(lay.qs_offset, gb,
                                                         kQsStripesPerBlock, s,
                                                         kUint4Bytes, lane),
                      blk + 2U + s * kUint4Bytes, kUint4Bytes);
        }

        // signs (32 B = 2 x 16 B uint4 stripes)
        for (size_t s = 0; s < kIq3SSignsStripes; ++s) {
          std::memcpy(dst.data() + detail::stripe_offset(lay.aux_offset, gb,
                                                         kIq3SSignsStripes, s,
                                                         kUint4Bytes, lane),
                      blk + 74U + s * kUint4Bytes, kUint4Bytes);
        }

        // qh (8 B = 1 x uint2 per lane)
        std::memcpy(dst.data() + detail::stripe_offset(lay.qh_sub_offset, gb,
                                                       1U, 0U, kIq3SQhBytes, lane),
                    blk + 66U, kIq3SQhBytes);

        // scales (4 B = 1 x uint32 per lane)
        std::memcpy(dst.data() + detail::stripe_offset(lay.sub_scale_offset, gb,
                                                       1U, 0U, kIq3SScalesBytes, lane),
                    blk + 106U, kIq3SScalesBytes);
      }
    }
  }

  if (out_layout) *out_layout = lay;
  return true;
}

[[nodiscard]] inline bool unpack_wave32_to_iq3_s(std::span<const uint8_t> packed,
                                                 uint64_t n_rows,
                                                 uint64_t n_cols,
                                                 std::vector<uint8_t>& dst,
                                                 std::string* err = nullptr) {
  Wave32RepackLayout lay{};
  if (!detail::validate_packed_buffer(packed, mckp::GgmlType::kIQ3_S,
                                      n_rows, n_cols, lay, err)) {
    return false;
  }

  dst.assign(static_cast<size_t>(lay.raw_total_bytes), 0U);
  const size_t bpr = static_cast<size_t>(lay.blocks_per_row);
  const size_t groups = static_cast<size_t>(lay.num_wave_groups);
  const size_t rows = static_cast<size_t>(n_rows);
  const size_t rb = static_cast<size_t>(lay.raw_row_bytes);

  for (size_t g = 0; g < groups; ++g) {
    const size_t row_base = g * kWaveSize;
    for (size_t b = 0; b < bpr; ++b) {
      const size_t gb = g * bpr + b;
      for (size_t lane = 0; lane < kWaveSize; ++lane) {
        const size_t row = row_base + lane;
        if (row >= rows) break;
        uint8_t* blk = dst.data() + row * rb + b * kIq3SBlockBytes;

        std::memcpy(blk, packed.data() + detail::d_elem_offset(lay, gb, lane), 2U);
        for (size_t s = 0; s < kQsStripesPerBlock; ++s) {
          std::memcpy(blk + 2U + s * kUint4Bytes,
                      packed.data() + detail::stripe_offset(lay.qs_offset, gb,
                                                            kQsStripesPerBlock, s,
                                                            kUint4Bytes, lane),
                      kUint4Bytes);
        }
        for (size_t s = 0; s < kIq3SSignsStripes; ++s) {
          std::memcpy(blk + 74U + s * kUint4Bytes,
                      packed.data() + detail::stripe_offset(lay.aux_offset, gb,
                                                            kIq3SSignsStripes, s,
                                                            kUint4Bytes, lane),
                      kUint4Bytes);
        }
        std::memcpy(blk + 66U,
                    packed.data() + detail::stripe_offset(lay.qh_sub_offset, gb,
                                                          1U, 0U, kIq3SQhBytes, lane),
                    kIq3SQhBytes);
        std::memcpy(blk + 106U,
                    packed.data() + detail::stripe_offset(lay.sub_scale_offset, gb,
                                                          1U, 0U, kIq3SScalesBytes, lane),
                    kIq3SScalesBytes);
      }
    }
  }
  return true;
}

// ============================================================================
// Generic LoadedTensorView Convenience Wrapper (Zero Disk Mutation)
// ============================================================================
[[nodiscard]] inline bool repack_tensor_to_wave32(const loader::LoadedTensorView& view,
                                                  std::vector<uint8_t>& dst,
                                                  Wave32RepackLayout* out_layout = nullptr,
                                                  std::string* err = nullptr) {
  if (view.host_ptr == nullptr || view.dims.size() != 2U) {
    if (err) *err = "repack_tensor_to_wave32 expects a non-null 2D tensor view";
    return false;
  }
  const uint64_t n_cols = view.dims[0];
  const uint64_t n_rows = view.dims[1];
  const auto src = view.payload();
  switch (view.ggml_type) {
    case mckp::GgmlType::kIQ3_XXS:
      return repack_iq3_xxs_to_wave32(src, n_rows, n_cols, dst, out_layout, err);
    case mckp::GgmlType::kQ3_K:
      return repack_q3_k_to_wave32(src, n_rows, n_cols, dst, out_layout, err);
    case mckp::GgmlType::kIQ3_S:
      return repack_iq3_s_to_wave32(src, n_rows, n_cols, dst, out_layout, err);
    default:
      if (err) *err = "unsupported ggml_type for Wave32 repack";
      return false;
  }
}

// ============================================================================
// Coalescing Gain Model & RepackPlan (gfx1101 GDDR6 32-Byte Sector Model)
// ============================================================================
struct CoalescingEstimate {
  mckp::GgmlType type = mckp::GgmlType::kIQ3_XXS;
  uint64_t n_rows = 0ULL;
  uint64_t n_cols = 0ULL;
  uint64_t raw_bytes = 0ULL;
  uint64_t repacked_bytes = 0ULL;
  double padding_overhead_pct = 0.0;

  // Per-super-block Wave32 (32 lanes x 1 block) GDDR6 32-B sector analysis
  uint64_t useful_bytes_per_wave_blk = 0ULL;
  uint64_t aos_sectors_per_wave_blk = 0ULL;
  uint64_t soa_sectors_per_wave_blk = 0ULL;
  double aos_sector_efficiency = 0.0;  // useful / (aos_sectors * 32)
  double soa_sector_efficiency = 0.0;  // useful / (soa_sectors * 32)
  double sector_reduction_factor = 0.0;
};

[[nodiscard]] inline bool estimate_coalescing_gain(mckp::GgmlType type,
                                                   uint64_t n_rows,
                                                   uint64_t n_cols,
                                                   CoalescingEstimate& out,
                                                   std::string* err = nullptr) noexcept {
  out = CoalescingEstimate{};
  Wave32RepackLayout lay{};
  if (!Wave32RepackLayout::compute(type, n_rows, n_cols, lay, err)) {
    return false;
  }

  const auto spec = mckp::quant_spec(type);
  const uint64_t useful = static_cast<uint64_t>(spec.block_bytes) * kWaveSize;

  // Number of Wave32 typed loads per 256-element super-block.
  // In AoS, each lane's row is separated by raw_row_bytes (>= 392 B for K>=1024),
  // so every lane hits a distinct 32-B GDDR6 sector per load instruction.
  // In SoA, all 32 lanes hit contiguous 128-B-aligned memory.
  uint64_t num_loads = 0ULL;
  if (type == mckp::GgmlType::kIQ3_XXS) {
    // 1x d (2B) + 4x qs (16B) + 2x ss (16B) = 7 loads
    num_loads = 1ULL + 4ULL + 2ULL;
  } else if (type == mckp::GgmlType::kQ3_K) {
    // 1x d (2B) + 2x hmask (16B) + 4x qs (16B) + 3x scales (4B) = 10 loads
    num_loads = 1ULL + 2ULL + 4ULL + 3ULL;
  } else {
    // IQ3_S: 1x d (2B) + 4x qs (16B) + 2x signs (16B) + 1x qh (8B) + 1x scales (4B) = 9 loads
    num_loads = 1ULL + 4ULL + 2ULL + 1ULL + 1ULL;
  }

  // Lower-bound AoS sectors: 1 distinct 32-B sector per lane per load when row_stride >= 32 B.
  const uint64_t aos_sectors = (lay.raw_row_bytes >= kGddr6SectorBytes)
                                   ? (num_loads * kWaveSize)
                                   : ((useful + kGddr6SectorBytes - 1ULL) / kGddr6SectorBytes);
  // SoA sectors: exact ceil(useful / 32) because every plane is contiguous & 128-B aligned.
  const uint64_t soa_sectors = (useful + kGddr6SectorBytes - 1ULL) / kGddr6SectorBytes;

  out.type = type;
  out.n_rows = n_rows;
  out.n_cols = n_cols;
  out.raw_bytes = lay.raw_total_bytes;
  out.repacked_bytes = lay.total_bytes;
  out.padding_overhead_pct =
      (lay.raw_total_bytes > 0ULL)
          ? (100.0 * static_cast<double>(lay.total_bytes - lay.raw_total_bytes) /
             static_cast<double>(lay.raw_total_bytes))
          : 0.0;
  out.useful_bytes_per_wave_blk = useful;
  out.aos_sectors_per_wave_blk = aos_sectors;
  out.soa_sectors_per_wave_blk = soa_sectors;
  out.aos_sector_efficiency =
      static_cast<double>(useful) / static_cast<double>(aos_sectors * kGddr6SectorBytes);
  out.soa_sector_efficiency =
      static_cast<double>(useful) / static_cast<double>(soa_sectors * kGddr6SectorBytes);
  out.sector_reduction_factor =
      static_cast<double>(aos_sectors) / static_cast<double>(soa_sectors);
  return true;
}

struct RepackPlanEntry {
  std::string name;
  mckp::GgmlType type = mckp::GgmlType::kIQ3_XXS;
  uint64_t n_rows = 0ULL;
  uint64_t n_cols = 0ULL;
  CoalescingEstimate estimate{};
};

struct RepackPlan {
  std::vector<RepackPlanEntry> entries;
  uint64_t total_raw_bytes = 0ULL;
  uint64_t total_repacked_bytes = 0ULL;

  [[nodiscard]] bool add_tensor(std::string name,
                                mckp::GgmlType type,
                                uint64_t n_rows,
                                uint64_t n_cols,
                                std::string* err = nullptr) {
    CoalescingEstimate est{};
    if (!estimate_coalescing_gain(type, n_rows, n_cols, est, err)) {
      return false;
    }
    uint64_t next_raw = 0ULL;
    uint64_t next_rep = 0ULL;
    if (!strata::common::checked_add_u64(total_raw_bytes, est.raw_bytes, next_raw) ||
        !strata::common::checked_add_u64(total_repacked_bytes, est.repacked_bytes, next_rep)) {
      if (err) *err = "RepackPlan total byte overflow";
      return false;
    }
    total_raw_bytes = next_raw;
    total_repacked_bytes = next_rep;
    entries.push_back(RepackPlanEntry{std::move(name), type, n_rows, n_cols, est});
    return true;
  }

  // Builds a representative per-layer plan using Glimmer 1.5 30B dimensions:
  //   hidden = 6656, q_dim = 4096, kv_dim = 1024, ffn_inter = 19968
  [[nodiscard]] static bool build_glimmer_1_5_layer_plan(mckp::GgmlType trunk_type,
                                                         RepackPlan& out,
                                                         std::string* err = nullptr) {
    out = RepackPlan{};
    constexpr uint64_t kHidden = GlimmerConfig::kHiddenSize;             // 6656
    constexpr uint64_t kQDim = GlimmerConfig::kQDim;                     // 4096
    constexpr uint64_t kKvDim = GlimmerConfig::kKvDim;                   // 1024
    constexpr uint64_t kInter = GlimmerConfig::kIntermediateSize;        // 19968

    return out.add_tensor("attn_q.weight", trunk_type, kQDim, kHidden, err) &&
           out.add_tensor("attn_k.weight", trunk_type, kKvDim, kHidden, err) &&
           out.add_tensor("attn_v.weight", trunk_type, kKvDim, kHidden, err) &&
           out.add_tensor("attn_output.weight", trunk_type, kHidden, kQDim, err) &&
           out.add_tensor("ffn_gate.weight", trunk_type, kInter, kHidden, err) &&
           out.add_tensor("ffn_up.weight", trunk_type, kInter, kHidden, err) &&
           out.add_tensor("ffn_down.weight", trunk_type, kHidden, kInter, err);
  }
};

}  // namespace strata::glimmer::repack

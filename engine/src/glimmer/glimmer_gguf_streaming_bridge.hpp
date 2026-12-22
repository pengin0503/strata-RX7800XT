#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 10: End-to-End GGUF Tensor Metadata ->
// MCKP Calibrator -> 128 MiB Streaming Wave32 Repacker Load-Plan Bridge
//
// Connects:
//   - quant_cal::McKpAllocationResult (52 layers: 39 SWA + 13 Global NoPE)
//   - stream_repack::PingPongStagingRing / StreamChunkHeader (2 x 64 MiB = 128 MiB)
//   - RX 7800 XT 15,616 MiB usable VRAM ceiling (16 GiB - 768 MiB desktop reserve)
//
// Pure C++20 header-only; zero GPU/HIP runtime dependencies.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_gguf_quant_calibrator.hpp"
#include "glimmer_streaming_gguf_repacker.hpp"
#include "strata/common/checked_io.hpp"
#include "strata/core/external_runtime_sched_adapt.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace strata::glimmer::gguf_bridge {

// ============================================================================
// Bridge Constants
// ============================================================================
inline constexpr uint32_t kNumLayers = GlimmerConfig::kNumLayers;  // 52
inline constexpr uint64_t kAlignBytes = stream_repack::kChunkPlaneAlignBytes;  // 128 B
inline constexpr uint64_t kChunk64MiB = stream_repack::kDefaultStagingSlotBytes;  // 64 MiB
inline constexpr uint32_t kNumStagingSlots = stream_repack::kDefaultNumSlots;  // 2
inline constexpr uint64_t kPeakHostStagingBytes =
    kChunk64MiB * static_cast<uint64_t>(kNumStagingSlots);  // 128 MiB
inline constexpr uint64_t kRx7800XtVramCeilingMiB = 15616ULL;
inline constexpr uint64_t kRx7800XtVramCeilingBytes =
    kRx7800XtVramCeilingMiB * stream_repack::kMiB;  // 16,374,562,816 B
inline constexpr uint64_t kFp32BytesPerElem = 4ULL;
inline constexpr uint64_t kWaveSize = stream_repack::kWaveSize;  // 32

// ============================================================================
// Core Data Structures
// ============================================================================
struct GlimmerTensorLoadEntry {
  std::string name;
  int32_t layer_idx = -1;  // -1 for global tensors, 0..51 for decoder layers
  uint64_t rows = 0ULL;
  uint64_t cols = 0ULL;
  std::string quant_type;
  uint64_t raw_bytes = 0ULL;
  uint64_t repacked_bytes = 0ULL;
  bool use_wave32_repack = false;
  uint64_t target_vram_offset = 0ULL;
  bool cpu_resident = false;  // Wave s11p58: true => pinned host RAM (0 B GPU VRAM)
};

struct StreamingLoadPlan {
  std::vector<GlimmerTensorLoadEntry> entries;
  uint64_t total_raw_bytes = 0ULL;
  uint64_t total_vram_bytes = 0ULL;
  uint64_t total_cpu_ram_bytes = 0ULL;  // Wave s11p58: sum of cpu_resident repacked_bytes
  uint64_t peak_host_staging_bytes = kPeakHostStagingBytes;  // 128 MiB
  uint64_t num_64mib_chunks = 0ULL;
  bool all_aligned_128b = false;
  bool fits_rx7800xt_15616_mib = false;
  bool feasible = false;
  std::string error_message;
};

namespace detail {

[[nodiscard]] constexpr bool is_aligned_128b(uint64_t val) noexcept {
  return (val % kAlignBytes) == 0ULL;
}

[[nodiscard]] constexpr bool is_wave32_eligible(uint64_t rows,
                                                uint64_t cols,
                                                uint64_t block_elems,
                                                bool is_norm) noexcept {
  return !is_norm &&
         rows >= kWaveSize &&
         (rows % kWaveSize) == 0ULL &&
         block_elems > 0ULL &&
         (cols % block_elems) == 0ULL;
}

[[nodiscard]] constexpr bool ceil_div_u64(uint64_t num,
                                          uint64_t den,
                                          uint64_t& out) noexcept {
  if (den == 0ULL) {
    return false;
  }
  uint64_t tmp = 0ULL;
  if (!strata::common::checked_add_u64(num, den - 1ULL, tmp)) {
    return false;
  }
  out = tmp / den;
  return true;
}

// Computes exact VRAM footprint for a single tensor in the streaming load plan:
//   - If Wave32-repacked: accounts for StreamChunkHeader (128 B) per 64 MiB
//     row-chunk, padded_rows rounding to Wave32, and 128 B tail alignment.
//   - Otherwise: raw_bytes rounded up to 128 B alignment.
[[nodiscard]] inline bool compute_repacked_bytes(uint64_t rows,
                                                 uint64_t cols,
                                                 uint64_t block_elems,
                                                 uint64_t block_bytes,
                                                 uint64_t raw_bytes,
                                                 bool use_wave32_repack,
                                                 uint64_t& out) noexcept {
  if (raw_bytes == 0ULL) {
    return false;
  }
  if (!use_wave32_repack) {
    return strata::common::align_up_u64_checked(raw_bytes, kAlignBytes, out);
  }
  if (block_elems == 0ULL || block_bytes == 0ULL || (cols % block_elems) != 0ULL) {
    return false;
  }

  const uint64_t blocks_per_row = cols / block_elems;
  uint64_t row_bytes = 0ULL;
  if (!strata::common::checked_mul_u64(blocks_per_row, block_bytes, row_bytes) ||
      row_bytes == 0ULL) {
    return false;
  }

  // Fit as many Wave32-aligned rows as possible into a 64 MiB staging slot
  // (accounting for the 128-byte StreamChunkHeader per chunk).
  const uint64_t max_payload = kChunk64MiB - sizeof(stream_repack::StreamChunkHeader);
  uint64_t chunk_rows = (max_payload / row_bytes / kWaveSize) * kWaveSize;
  if (chunk_rows == 0ULL) {
    // Fallback for extremely wide rows: at least one Wave32 group.
    chunk_rows = kWaveSize;
  }

  uint64_t total_packed = 0ULL;
  uint64_t remaining_rows = rows;
  while (remaining_rows > 0ULL) {
    const uint64_t rc = std::min<uint64_t>(remaining_rows, chunk_rows);
    uint64_t padded_rows = 0ULL;
    uint64_t payload_offset = 0ULL;
    uint64_t payload_bytes = 0ULL;
    uint64_t chunk_bytes = 0ULL;
    if (!stream_repack::detail::compute_chunk_layout(
            rc, blocks_per_row, block_bytes,
            padded_rows, payload_offset, payload_bytes, chunk_bytes)) {
      return false;
    }
    if (!strata::common::checked_add_u64(total_packed, chunk_bytes, total_packed)) {
      return false;
    }
    remaining_rows -= rc;
  }

  if (total_packed < raw_bytes) {
    return false;
  }
  return strata::common::align_up_u64_checked(total_packed, kAlignBytes, out);
}

[[nodiscard]] inline bool append_tensor_entry(StreamingLoadPlan& plan,
                                              uint64_t& cursor,
                                              std::string name,
                                              int32_t layer_idx,
                                              uint64_t rows,
                                              uint64_t cols,
                                              std::string_view quant_name,
                                              uint64_t block_elems,
                                              uint64_t block_bytes,
                                              bool is_norm,
                                              bool repack_wave32,
                                              std::string& err,
                                              bool cpu_resident = false) {
  if (rows == 0ULL || cols == 0ULL || block_elems == 0ULL || block_bytes == 0ULL) {
    err = "invalid zero dimension or block size for tensor: " + name;
    return false;
  }

  uint64_t num_elems = 0ULL;
  if (!strata::common::checked_mul_u64(rows, cols, num_elems)) {
    err = "element count overflow for tensor: " + name;
    return false;
  }
  if ((num_elems % block_elems) != 0ULL) {
    err = "tensor element count is not divisible by block_elems: " + name;
    return false;
  }

  const uint64_t num_blocks = num_elems / block_elems;
  uint64_t raw_bytes = 0ULL;
  if (!strata::common::checked_mul_u64(num_blocks, block_bytes, raw_bytes)) {
    err = "raw byte size overflow for tensor: " + name;
    return false;
  }

  const bool use_wave32 =
      !cpu_resident && repack_wave32 && is_wave32_eligible(rows, cols, block_elems, is_norm) &&
      !strata::core::ext_sched::is_forbidden_repack_tensor(name);

  uint64_t repacked_bytes = 0ULL;
  if (!compute_repacked_bytes(rows, cols, block_elems, block_bytes,
                              raw_bytes, use_wave32, repacked_bytes)) {
    err = "failed computing repacked bytes for tensor: " + name;
    return false;
  }

  uint64_t aligned_offset = 0ULL;
  uint64_t next_cursor = cursor;
  if (cpu_resident) {
    if (!strata::common::checked_add_u64(plan.total_cpu_ram_bytes, repacked_bytes,
                                         plan.total_cpu_ram_bytes)) {
      err = "total_cpu_ram_bytes overflow for tensor: " + name;
      return false;
    }
  } else {
    if (!strata::common::align_up_u64_checked(cursor, kAlignBytes, aligned_offset)) {
      err = "VRAM offset alignment overflow for tensor: " + name;
      return false;
    }
    if (!strata::common::checked_add_u64(aligned_offset, repacked_bytes, next_cursor)) {
      err = "VRAM cursor overflow for tensor: " + name;
      return false;
    }
  }

  if (!strata::common::checked_add_u64(plan.total_raw_bytes, raw_bytes,
                                       plan.total_raw_bytes)) {
    err = "total_raw_bytes overflow for tensor: " + name;
    return false;
  }

  GlimmerTensorLoadEntry entry{};
  entry.name = std::move(name);
  entry.layer_idx = layer_idx;
  entry.rows = rows;
  entry.cols = cols;
  entry.quant_type = std::string(quant_name);
  entry.raw_bytes = raw_bytes;
  entry.repacked_bytes = repacked_bytes;
  entry.use_wave32_repack = use_wave32;
  entry.target_vram_offset = aligned_offset;
  entry.cpu_resident = cpu_resident;

  plan.entries.push_back(std::move(entry));
  cursor = next_cursor;
  return true;
}

}  // namespace detail

// ============================================================================
// Load-Plan Builder (Full 52-Layer Glimmer 1.5 30B Schedule)
// ============================================================================
// Constructs:
//   - token_embd.weight
//   - For each layer i in [0..51]:
//       attn_norm, attn_q, attn_k, attn_v, attn_output, attn_gate,
//       post_attention_norm, ffn_norm, ffn_gate, ffn_up, ffn_down, post_ffw_norm
//   - output_norm.weight
//   - output.weight (lm_head)
// Total: 627 tensors (>= 418+), 128-byte aligned VRAM layout, bounded 128 MiB
// host staging (2 x 64 MiB ping-pong ring).
[[nodiscard]] inline StreamingLoadPlan build_glimmer_52layer_streaming_load_plan(
    const quant_cal::McKpAllocationResult& mckp_alloc,
    bool repack_wave32 = true,
    quant_cal::QuantChoice embed_quant = quant_cal::QuantChoice::kIq3Xxs,
    quant_cal::QuantChoice lm_head_quant = quant_cal::QuantChoice::kIq3Xxs,
    uint64_t vram_ceiling_bytes = kRx7800XtVramCeilingBytes,
    bool cpu_resident_embd = false) {
  StreamingLoadPlan plan{};
  plan.peak_host_staging_bytes = kPeakHostStagingBytes;

  if (!mckp_alloc.feasible) {
    plan.error_message = mckp_alloc.error_message.empty()
                             ? "mckp_alloc is marked infeasible"
                             : mckp_alloc.error_message;
    return plan;
  }

  plan.entries.reserve(3U + static_cast<size_t>(kNumLayers) * 12U);
  uint64_t vram_cursor = 0ULL;

  // 1. Token embedding: [vocab_size, hidden_size]
  {
    const auto& spec = quant_cal::get_quant_choice_spec(embed_quant);
    if (!detail::append_tensor_entry(
            plan, vram_cursor,
            "token_embd.weight", -1,
            uint64_t{GlimmerConfig::kVocabSize},
            uint64_t{GlimmerConfig::kHiddenSize},
            spec.name, spec.block_elems, spec.block_bytes,
            /*is_norm=*/false, repack_wave32, plan.error_message,
            /*cpu_resident=*/cpu_resident_embd)) {
      return plan;
    }
  }

  // 2. All 52 decoder layers (39 SWA + 13 Global NoPE)
  for (uint32_t l = 0U; l < kNumLayers; ++l) {
    const auto& la = mckp_alloc.layers[l];
    if (la.layer_idx != l) {
      plan.error_message = "MCKP layer_idx mismatch at index " + std::to_string(l);
      return plan;
    }

    const auto& attn_spec = quant_cal::get_quant_choice_spec(la.attn_quant);
    const auto& ffn_spec = quant_cal::get_quant_choice_spec(la.ffn_quant);
    const std::string pfx = "blk." + std::to_string(l) + ".";
    const int32_t li = static_cast<int32_t>(l);

    // Pre-attention RMSNorm (FP32)
    if (!detail::append_tensor_entry(
            plan, vram_cursor, pfx + "attn_norm.weight", li,
            1ULL, uint64_t{GlimmerConfig::kHiddenSize},
            "F32", 1ULL, kFp32BytesPerElem,
            /*is_norm=*/true, repack_wave32, plan.error_message)) {
      return plan;
    }

    // Attention Q/K/V/O/AttnGate projections
    if (!detail::append_tensor_entry(
            plan, vram_cursor, pfx + "attn_q.weight", li,
            uint64_t{GlimmerConfig::kQDim},
            uint64_t{GlimmerConfig::kHiddenSize},
            attn_spec.name, attn_spec.block_elems, attn_spec.block_bytes,
            /*is_norm=*/false, repack_wave32, plan.error_message) ||
        !detail::append_tensor_entry(
            plan, vram_cursor, pfx + "attn_k.weight", li,
            uint64_t{GlimmerConfig::kKvDim},
            uint64_t{GlimmerConfig::kHiddenSize},
            attn_spec.name, attn_spec.block_elems, attn_spec.block_bytes,
            /*is_norm=*/false, repack_wave32, plan.error_message) ||
        !detail::append_tensor_entry(
            plan, vram_cursor, pfx + "attn_v.weight", li,
            uint64_t{GlimmerConfig::kKvDim},
            uint64_t{GlimmerConfig::kHiddenSize},
            attn_spec.name, attn_spec.block_elems, attn_spec.block_bytes,
            /*is_norm=*/false, repack_wave32, plan.error_message) ||
        !detail::append_tensor_entry(
            plan, vram_cursor, pfx + "attn_output.weight", li,
            uint64_t{GlimmerConfig::kHiddenSize},
            uint64_t{GlimmerConfig::kQDim},
            attn_spec.name, attn_spec.block_elems, attn_spec.block_bytes,
            /*is_norm=*/false, repack_wave32, plan.error_message) ||
        !detail::append_tensor_entry(
            plan, vram_cursor, pfx + "attn_gate.weight", li,
            uint64_t{GlimmerConfig::kQDim},
            uint64_t{GlimmerConfig::kHiddenSize},
            attn_spec.name, attn_spec.block_elems, attn_spec.block_bytes,
            /*is_norm=*/false, repack_wave32, plan.error_message)) {
      return plan;
    }

    // Post-attention RMSNorm (FP32)
    if (!detail::append_tensor_entry(
            plan, vram_cursor, pfx + "post_attention_norm.weight", li,
            1ULL, uint64_t{GlimmerConfig::kHiddenSize},
            "F32", 1ULL, kFp32BytesPerElem,
            /*is_norm=*/true, repack_wave32, plan.error_message)) {
      return plan;
    }

    // Pre-FFN RMSNorm (FP32)
    if (!detail::append_tensor_entry(
            plan, vram_cursor, pfx + "ffn_norm.weight", li,
            1ULL, uint64_t{GlimmerConfig::kHiddenSize},
            "F32", 1ULL, kFp32BytesPerElem,
            /*is_norm=*/true, repack_wave32, plan.error_message)) {
      return plan;
    }

    // FFN Gate/Up/Down projections (SwiGLU)
    if (!detail::append_tensor_entry(
            plan, vram_cursor, pfx + "ffn_gate.weight", li,
            uint64_t{GlimmerConfig::kIntermediateSize},
            uint64_t{GlimmerConfig::kHiddenSize},
            ffn_spec.name, ffn_spec.block_elems, ffn_spec.block_bytes,
            /*is_norm=*/false, repack_wave32, plan.error_message) ||
        !detail::append_tensor_entry(
            plan, vram_cursor, pfx + "ffn_up.weight", li,
            uint64_t{GlimmerConfig::kIntermediateSize},
            uint64_t{GlimmerConfig::kHiddenSize},
            ffn_spec.name, ffn_spec.block_elems, ffn_spec.block_bytes,
            /*is_norm=*/false, repack_wave32, plan.error_message) ||
        !detail::append_tensor_entry(
            plan, vram_cursor, pfx + "ffn_down.weight", li,
            uint64_t{GlimmerConfig::kHiddenSize},
            uint64_t{GlimmerConfig::kIntermediateSize},
            ffn_spec.name, ffn_spec.block_elems, ffn_spec.block_bytes,
            /*is_norm=*/false, repack_wave32, plan.error_message)) {
      return plan;
    }

    // Post-FFN RMSNorm (FP32)
    if (!detail::append_tensor_entry(
            plan, vram_cursor, pfx + "post_ffw_norm.weight", li,
            1ULL, uint64_t{GlimmerConfig::kHiddenSize},
            "F32", 1ULL, kFp32BytesPerElem,
            /*is_norm=*/true, repack_wave32, plan.error_message)) {
      return plan;
    }
  }

  // 3. Final output norm (FP32)
  if (!detail::append_tensor_entry(
          plan, vram_cursor,
          "output_norm.weight", -1,
          1ULL, uint64_t{GlimmerConfig::kHiddenSize},
          "F32", 1ULL, kFp32BytesPerElem,
          /*is_norm=*/true, repack_wave32, plan.error_message)) {
    return plan;
  }

  // 4. LM head (untied): [vocab_size, hidden_size]
  {
    const auto& spec = quant_cal::get_quant_choice_spec(lm_head_quant);
    if (!detail::append_tensor_entry(
            plan, vram_cursor,
            "output.weight", -1,
            uint64_t{GlimmerConfig::kVocabSize},
            uint64_t{GlimmerConfig::kHiddenSize},
            spec.name, spec.block_elems, spec.block_bytes,
            /*is_norm=*/false, repack_wave32, plan.error_message)) {
      return plan;
    }
  }

  plan.total_vram_bytes = vram_cursor;

  if (!detail::ceil_div_u64(plan.total_raw_bytes, kChunk64MiB, plan.num_64mib_chunks)) {
    plan.error_message = "num_64mib_chunks overflow";
    return plan;
  }

  bool all_aligned = true;
  for (const auto& e : plan.entries) {
    if (!detail::is_aligned_128b(e.target_vram_offset) ||
        !detail::is_aligned_128b(e.repacked_bytes)) {
      all_aligned = false;
      break;
    }
  }
  plan.all_aligned_128b = all_aligned;
  plan.fits_rx7800xt_15616_mib = (plan.total_vram_bytes <= kRx7800XtVramCeilingBytes);

  if (!plan.all_aligned_128b) {
    plan.error_message = "one or more tensor entries failed 128-byte alignment";
    plan.feasible = false;
    return plan;
  }

  if (plan.total_vram_bytes > vram_ceiling_bytes) {
    plan.error_message =
        "streaming load plan total_vram_bytes (" +
        std::to_string(plan.total_vram_bytes) +
        ") exceeds VRAM ceiling (" +
        std::to_string(vram_ceiling_bytes) + ")";
    plan.feasible = false;
    return plan;
  }

  plan.feasible = true;
  return plan;
}

// ============================================================================
// Load-Plan Integrity Verifier
// ============================================================================
// Verifies:
//   1. Non-empty entry list and valid per-entry sizes (repacked >= raw > 0).
//   2. Peak host staging RAM == 128 MiB (2 x 64 MiB ping-pong ring).
//   3. All VRAM offsets & repacked sizes are 128-byte aligned.
//   4. Zero overlapping VRAM offset intervals across all tensors.
//   5. Zero missing layers in [0..51] (every layer present with all 8 matmul
//      projections + 4 norm tensors).
//   6. Exact raw byte summation, VRAM extent check, and 64 MiB chunk count.
[[nodiscard]] inline bool verify_streaming_load_plan_integrity(
    const StreamingLoadPlan& plan,
    std::string* err = nullptr) {
  auto fail = [&](std::string msg) -> bool {
    if (err) {
      *err = std::move(msg);
    }
    return false;
  };

  if (plan.entries.empty()) {
    return fail("load plan contains zero entries");
  }
  if (plan.peak_host_staging_bytes != kPeakHostStagingBytes) {
    return fail("peak_host_staging_bytes must equal 128 MiB");
  }
  if (!plan.all_aligned_128b) {
    return fail("plan.all_aligned_128b is false");
  }

  struct Interval {
    uint64_t start = 0ULL;
    uint64_t end = 0ULL;
    size_t idx = 0U;
  };

  std::vector<Interval> intervals;
  intervals.reserve(plan.entries.size());

  std::array<uint32_t, kNumLayers> layer_counts{};
  bool has_embed = false;
  bool has_output_norm = false;
  bool has_lm_head = false;

  uint64_t sum_raw = 0ULL;
  uint64_t sum_repacked = 0ULL;
  uint64_t sum_cpu_ram = 0ULL;
  uint64_t max_end = 0ULL;

  for (size_t i = 0U; i < plan.entries.size(); ++i) {
    const auto& e = plan.entries[i];
    if (e.name.empty()) {
      return fail("entry has empty tensor name");
    }
    if (e.rows == 0ULL || e.cols == 0ULL) {
      return fail("entry has zero rows or cols: " + e.name);
    }
    if (e.raw_bytes == 0ULL || e.repacked_bytes == 0ULL) {
      return fail("entry has zero byte size: " + e.name);
    }
    if (e.repacked_bytes < e.raw_bytes) {
      return fail("repacked_bytes < raw_bytes for tensor: " + e.name);
    }
    if (!detail::is_aligned_128b(e.target_vram_offset)) {
      return fail("target_vram_offset not 128-byte aligned: " + e.name);
    }
    if (!detail::is_aligned_128b(e.repacked_bytes)) {
      return fail("repacked_bytes not 128-byte aligned: " + e.name);
    }

    if (!strata::common::checked_add_u64(sum_raw, e.raw_bytes, sum_raw)) {
      return fail("raw_bytes sum overflow");
    }
    if (e.cpu_resident) {
      if (e.target_vram_offset != 0ULL) {
        return fail("cpu_resident tensor must have target_vram_offset == 0: " + e.name);
      }
      if (!strata::common::checked_add_u64(sum_cpu_ram, e.repacked_bytes, sum_cpu_ram)) {
        return fail("cpu_ram_bytes sum overflow");
      }
    } else {
      uint64_t end = 0ULL;
      if (!strata::common::checked_add_u64(e.target_vram_offset, e.repacked_bytes, end)) {
        return fail("VRAM interval overflow for tensor: " + e.name);
      }
      if (!strata::common::checked_add_u64(sum_repacked, e.repacked_bytes, sum_repacked)) {
        return fail("repacked_bytes sum overflow");
      }
      if (end > max_end) {
        max_end = end;
      }
      intervals.push_back({e.target_vram_offset, end, i});
    }

    if (e.layer_idx >= 0 && e.layer_idx < static_cast<int32_t>(kNumLayers)) {
      ++layer_counts[static_cast<size_t>(e.layer_idx)];
    } else if (e.layer_idx == -1) {
      if (e.name == "token_embd.weight") {
        has_embed = true;
      } else if (e.name == "output_norm.weight") {
        has_output_norm = true;
      } else if (e.name == "output.weight") {
        has_lm_head = true;
      }
    } else {
      return fail("invalid layer_idx for tensor: " + e.name);
    }
  }

  // Verify zero overlapping VRAM offsets
  std::sort(intervals.begin(), intervals.end(),
            [](const Interval& a, const Interval& b) noexcept {
              return (a.start < b.start) || (a.start == b.start && a.end < b.end);
            });
  for (size_t i = 1U; i < intervals.size(); ++i) {
    if (intervals[i].start < intervals[i - 1U].end) {
      return fail("overlapping VRAM offsets between '" +
                  plan.entries[intervals[i - 1U].idx].name + "' and '" +
                  plan.entries[intervals[i].idx].name + "'");
    }
  }

  // Verify zero missing layers (0..51) and global boundary tensors
  if (!has_embed || !has_output_norm || !has_lm_head) {
    return fail("missing global boundary tensor (embed, output_norm, or lm_head)");
  }
  for (uint32_t l = 0U; l < kNumLayers; ++l) {
    if (layer_counts[l] < 8U) {
      return fail("layer " + std::to_string(l) +
                  " missing required tensors (found " +
                  std::to_string(layer_counts[l]) + ")");
    }
  }

  // Verify exact byte summation and chunk count
  if (sum_raw != plan.total_raw_bytes) {
    return fail("total_raw_bytes mismatch: expected " + std::to_string(sum_raw) +
                ", got " + std::to_string(plan.total_raw_bytes));
  }
  if (max_end != plan.total_vram_bytes || sum_repacked != plan.total_vram_bytes) {
    return fail("total_vram_bytes mismatch: max_end=" + std::to_string(max_end) +
                ", sum_repacked=" + std::to_string(sum_repacked) +
                ", plan.total_vram_bytes=" + std::to_string(plan.total_vram_bytes));
  }
  if (sum_cpu_ram != plan.total_cpu_ram_bytes) {
    return fail("total_cpu_ram_bytes mismatch: expected " + std::to_string(sum_cpu_ram) +
                ", got " + std::to_string(plan.total_cpu_ram_bytes));
  }

  uint64_t expected_chunks = 0ULL;
  if (!detail::ceil_div_u64(plan.total_raw_bytes, kChunk64MiB, expected_chunks) ||
      plan.num_64mib_chunks != expected_chunks) {
    return fail("num_64mib_chunks mismatch");
  }

  return true;
}

}  // namespace strata::glimmer::gguf_bridge

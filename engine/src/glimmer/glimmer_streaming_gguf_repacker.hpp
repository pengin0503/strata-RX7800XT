#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Phase 9: Double-Buffered Streaming GGUF -> Wave32
// SoA Weight Repacker & Overlapped H2D Pipeline
//
// Target platform: AMD Radeon RX 7800 XT (gfx1101, 16 GiB GDDR6, PCIe 4.0 x16)
//                  + Zen5 CPU + Gen4 NVMe SSD
// Workload:        Meta Muse Glimmer 1.5 30B (~11.3 GiB IQ3_XXS)
//
// Design:
//   - Bounded double-buffered host staging ring (2 x 64 MiB = 128 MiB peak RAM)
//   - Strict ping-pong ownership invariants:
//       * slot_dma(step) != slot_cpu(step)
//       * zero overlapping writes / DMA-before-ready hazards
//       * peak host staging RAM == staging_slot_bytes * num_slots (128 MiB)
//   - Chunked Wave32 AoS -> SoA repacker supporting arbitrary block_bytes
//     (e.g. 98 B for IQ3_XXS, 110 B for Q3_K / IQ3_S) with tail zero-padding
//     and bit-exact roundtrip verification (repack -> unpack == raw_bytes).
//   - 3-stage overlapped cold-start pipeline model comparing:
//       * Naive sequential: SSD -> RAM -> Repack -> PCIe
//       * Overlapped streaming: pipelined max(SSD, Repack, PCIe) per chunk
//
// Pure C++20 header-only; zero GPU/HIP runtime dependencies.
// ============================================================================

#include "strata/common/checked_io.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::glimmer::stream_repack {

// ============================================================================
// Architecture & Format Constants
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultStagingSlotBytes = 64ULL * kMiB;  // 64 MiB
inline constexpr uint32_t kDefaultNumSlots = 2U;
inline constexpr uint32_t kDefaultCpuThreads = 8U;
inline constexpr uint64_t kChunkPlaneAlignBytes = 128ULL;

inline constexpr uint32_t kStreamChunkMagic = 0x39505347U;  // 'GSP9' LE
inline constexpr uint16_t kStreamChunkVersion = 1U;

// Exact GGUF IQ3_XXS / Q3_K / IQ3_S block sizes (for convenience / tests)
inline constexpr size_t kIq3XxsBlockBytes = 98U;
inline constexpr size_t kQ3KBlockBytes = 110U;
inline constexpr size_t kIq3SBlockBytes = 110U;

// Glimmer 1.5 30B approximate IQ3_XXS footprint (~11.3 GiB)
inline constexpr uint64_t kGlimmer30bIq3XxsBytes =
    static_cast<uint64_t>(11.3 * static_cast<double>(kGiB));

// ============================================================================
// 1. StreamingRepackConfig
// ============================================================================
struct StreamingRepackConfig {
  uint64_t staging_slot_bytes = kDefaultStagingSlotBytes;  // 64 MiB
  uint32_t num_slots = kDefaultNumSlots;                   // 2 (ping-pong)
  uint32_t num_cpu_threads = kDefaultCpuThreads;           // Zen5 worker threads
  double pcie_bw_gbs = 26.0;                               // Effective H2D GB/s
  double ssd_bw_gbs = 6.5;                                 // NVMe sequential GB/s
  double cpu_repack_bw_gbs = 32.0;                         // Multi-thread repack GB/s

  [[nodiscard]] constexpr bool peak_staging_bytes(uint64_t& out) const noexcept {
    return strata::common::checked_mul_u64(
        staging_slot_bytes, static_cast<uint64_t>(num_slots), out);
  }

  [[nodiscard]] constexpr bool valid() const noexcept {
    uint64_t total = 0ULL;
    return staging_slot_bytes > 0ULL &&
           num_slots >= 2U &&
           num_cpu_threads >= 1U &&
           pcie_bw_gbs > 0.0 &&
           ssd_bw_gbs > 0.0 &&
           cpu_repack_bw_gbs > 0.0 &&
           peak_staging_bytes(total);
  }
};

// ============================================================================
// 2. PingPongStagingRing — Strict Double-Buffer Invariant Enforcement
// ============================================================================
enum class SlotState : uint8_t {
  kIdle = 0U,
  kCpuWriting = 1U,
  kReadyForDma = 2U,
  kDmaInFlight = 3U
};

struct SlotTelemetry {
  SlotState state = SlotState::kIdle;
  uint64_t active_step = 0ULL;
  uint64_t active_bytes = 0ULL;
  uint64_t total_cpu_writes = 0ULL;
  uint64_t total_dma_reads = 0ULL;
};

class PingPongStagingRing {
 public:
  explicit PingPongStagingRing(const StreamingRepackConfig& cfg = {},
                               bool allocate_backing = false)
      : cfg_(cfg), allocate_backing_(allocate_backing) {
    uint64_t peak = 0ULL;
    valid_ = cfg_.valid() && cfg_.peak_staging_bytes(peak);
    if (!valid_) {
      return;
    }
    peak_host_staging_bytes_ = peak;
    slots_.resize(static_cast<size_t>(cfg_.num_slots));
    if (allocate_backing_) {
      buffers_.resize(static_cast<size_t>(cfg_.num_slots));
      for (auto& buf : buffers_) {
        buf.assign(static_cast<size_t>(cfg_.staging_slot_bytes), 0U);
      }
    }
  }

  [[nodiscard]] bool valid() const noexcept { return valid_; }
  [[nodiscard]] const StreamingRepackConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] uint32_t num_slots() const noexcept { return cfg_.num_slots; }
  [[nodiscard]] uint64_t slot_capacity_bytes() const noexcept {
    return cfg_.staging_slot_bytes;
  }
  [[nodiscard]] uint64_t peak_host_staging_bytes() const noexcept {
    return peak_host_staging_bytes_;
  }
  [[nodiscard]] bool has_backing_buffers() const noexcept {
    return allocate_backing_ && buffers_.size() == slots_.size();
  }

  // Deterministic ping-pong slot mapping:
  //   At pipeline step `step`:
  //     - CPU repacks chunk `step` into slot_cpu(step)
  //     - DMA transfers chunk `step - 1` from slot_dma(step)
  //   Invariant guaranteed for all num_slots >= 2:
  //     slot_dma(step) != slot_cpu(step)
  [[nodiscard]] uint32_t slot_cpu(uint64_t step) const noexcept {
    if (cfg_.num_slots == 0U) return 0U;
    return static_cast<uint32_t>(step % static_cast<uint64_t>(cfg_.num_slots));
  }

  [[nodiscard]] uint32_t slot_dma(uint64_t step) const noexcept {
    if (cfg_.num_slots == 0U) return 0U;
    return static_cast<uint32_t>(
        (step + static_cast<uint64_t>(cfg_.num_slots) - 1ULL) %
        static_cast<uint64_t>(cfg_.num_slots));
  }

  [[nodiscard]] bool check_step_invariant(uint64_t step) const noexcept {
    return valid_ && (slot_dma(step) != slot_cpu(step));
  }

  [[nodiscard]] SlotState slot_state(uint32_t slot) const noexcept {
    if (slot >= slots_.size()) return SlotState::kIdle;
    return slots_[static_cast<size_t>(slot)].state;
  }

  [[nodiscard]] uint64_t overlap_violations() const noexcept {
    return overlap_violations_;
  }
  [[nodiscard]] uint64_t completed_cpu_ops() const noexcept {
    return completed_cpu_ops_;
  }
  [[nodiscard]] uint64_t completed_dma_ops() const noexcept {
    return completed_dma_ops_;
  }
  [[nodiscard]] uint64_t cpu_bytes_written() const noexcept {
    return cpu_bytes_written_;
  }
  [[nodiscard]] uint64_t dma_bytes_read() const noexcept {
    return dma_bytes_read_;
  }
  [[nodiscard]] uint64_t max_active_bytes() const noexcept {
    return max_active_bytes_;
  }

  // Optional writable/readable backing buffer access (when allocate_backing == true)
  [[nodiscard]] std::span<uint8_t> mutable_slot_span(uint32_t slot) noexcept {
    if (!has_backing_buffers() || slot >= buffers_.size()) return {};
    return std::span<uint8_t>(buffers_[static_cast<size_t>(slot)]);
  }

  [[nodiscard]] std::span<const uint8_t> slot_span(uint32_t slot) const noexcept {
    if (!has_backing_buffers() || slot >= buffers_.size()) return {};
    return std::span<const uint8_t>(buffers_[static_cast<size_t>(slot)]);
  }

  // Strict state-machine transitions enforcing zero overlapping writes/reads
  [[nodiscard]] bool begin_cpu_write(uint64_t step,
                                     uint64_t bytes,
                                     std::string* err = nullptr) noexcept {
    if (!valid_) {
      if (err) *err = "PingPongStagingRing is invalid";
      return false;
    }
    if (bytes > cfg_.staging_slot_bytes) {
      ++overlap_violations_;
      if (err) *err = "chunk bytes exceed staging_slot_bytes";
      return false;
    }
    const uint32_t s = slot_cpu(step);
    auto& st = slots_[static_cast<size_t>(s)];
    if (st.state != SlotState::kIdle) {
      ++overlap_violations_;
      if (err) *err = "overlapping CPU write rejected: slot not Idle";
      return false;
    }
    // Verify no other slot is concurrently held by CPU
    for (uint32_t i = 0U; i < cfg_.num_slots; ++i) {
      if (i != s && slots_[static_cast<size_t>(i)].state == SlotState::kCpuWriting) {
        ++overlap_violations_;
        if (err) *err = "double concurrent CPU write rejected";
        return false;
      }
    }
    st.state = SlotState::kCpuWriting;
    st.active_step = step;
    st.active_bytes = bytes;
    update_active_waterline();
    return true;
  }

  [[nodiscard]] bool end_cpu_write(uint64_t step,
                                   std::string* err = nullptr) noexcept {
    if (!valid_) {
      if (err) *err = "PingPongStagingRing is invalid";
      return false;
    }
    const uint32_t s = slot_cpu(step);
    auto& st = slots_[static_cast<size_t>(s)];
    if (st.state != SlotState::kCpuWriting || st.active_step != step) {
      ++overlap_violations_;
      if (err) *err = "end_cpu_write state mismatch";
      return false;
    }
    st.state = SlotState::kReadyForDma;
    ++st.total_cpu_writes;
    ++completed_cpu_ops_;
    cpu_bytes_written_ += st.active_bytes;
    return true;
  }

  [[nodiscard]] bool begin_dma_read(uint64_t step,
                                    std::string* err = nullptr) noexcept {
    if (!valid_) {
      if (err) *err = "PingPongStagingRing is invalid";
      return false;
    }
    if (!check_step_invariant(step)) {
      ++overlap_violations_;
      if (err) *err = "ping-pong invariant violated: slot_dma == slot_cpu";
      return false;
    }
    const uint32_t s = slot_dma(step);
    auto& st = slots_[static_cast<size_t>(s)];
    if (st.state != SlotState::kReadyForDma) {
      ++overlap_violations_;
      if (err) *err = "DMA read rejected: slot not ReadyForDma";
      return false;
    }
    // Enforce zero overlap with the slot currently assigned to CPU
    if (slots_[static_cast<size_t>(slot_cpu(step))].state == SlotState::kCpuWriting &&
        s == slot_cpu(step)) {
      ++overlap_violations_;
      if (err) *err = "overlapping CPU write and DMA read on same slot";
      return false;
    }
    st.state = SlotState::kDmaInFlight;
    update_active_waterline();
    return true;
  }

  [[nodiscard]] bool end_dma_read(uint64_t step,
                                  std::string* err = nullptr) noexcept {
    if (!valid_) {
      if (err) *err = "PingPongStagingRing is invalid";
      return false;
    }
    const uint32_t s = slot_dma(step);
    auto& st = slots_[static_cast<size_t>(s)];
    if (st.state != SlotState::kDmaInFlight) {
      ++overlap_violations_;
      if (err) *err = "end_dma_read state mismatch";
      return false;
    }
    dma_bytes_read_ += st.active_bytes;
    ++st.total_dma_reads;
    ++completed_dma_ops_;
    st.state = SlotState::kIdle;
    st.active_bytes = 0ULL;
    return true;
  }

  void reset_telemetry() noexcept {
    for (auto& st : slots_) {
      st = SlotTelemetry{};
    }
    overlap_violations_ = 0ULL;
    completed_cpu_ops_ = 0ULL;
    completed_dma_ops_ = 0ULL;
    cpu_bytes_written_ = 0ULL;
    dma_bytes_read_ = 0ULL;
    max_active_bytes_ = 0ULL;
  }

 private:
  void update_active_waterline() noexcept {
    uint64_t active = 0ULL;
    for (const auto& st : slots_) {
      if (st.state != SlotState::kIdle) {
        active += st.active_bytes;
      }
    }
    if (active > max_active_bytes_) {
      max_active_bytes_ = active;
    }
  }

  StreamingRepackConfig cfg_{};
  bool allocate_backing_ = false;
  bool valid_ = false;
  uint64_t peak_host_staging_bytes_ = 0ULL;
  std::vector<SlotTelemetry> slots_;
  std::vector<std::vector<uint8_t>> buffers_;

  uint64_t overlap_violations_ = 0ULL;
  uint64_t completed_cpu_ops_ = 0ULL;
  uint64_t completed_dma_ops_ = 0ULL;
  uint64_t cpu_bytes_written_ = 0ULL;
  uint64_t dma_bytes_read_ = 0ULL;
  uint64_t max_active_bytes_ = 0ULL;
};

// ============================================================================
// 3. Chunked Wave32 AoS -> SoA Repacker & Bit-Exact Roundtrip Verification
// ============================================================================
struct alignas(128) StreamChunkHeader {
  uint32_t magic = kStreamChunkMagic;
  uint16_t version = kStreamChunkVersion;
  uint16_t wave_size = static_cast<uint16_t>(kWaveSize);
  uint64_t row_start = 0ULL;
  uint64_t row_count = 0ULL;         // Actual rows in this chunk
  uint64_t padded_rows = 0ULL;       // ceil(row_count / 32) * 32
  uint64_t blocks_per_row = 0ULL;
  uint64_t block_bytes = 0ULL;
  uint64_t payload_offset = 0ULL;    // Relative to chunk start (128 B aligned)
  uint64_t payload_bytes = 0ULL;     // padded_rows * blocks_per_row * block_bytes
  uint64_t total_chunk_bytes = 0ULL; // payload_offset + payload_bytes (128 B aligned)
  uint64_t reserved[7] = {};
};

static_assert(sizeof(StreamChunkHeader) == 128U,
              "StreamChunkHeader must be exactly 128 bytes");

struct StreamRepackStats {
  uint64_t n_rows = 0ULL;
  uint64_t blocks_per_row = 0ULL;
  uint64_t block_bytes = 0ULL;
  uint64_t chunk_rows = 0ULL;
  uint64_t num_chunks = 0ULL;
  uint64_t raw_bytes = 0ULL;
  uint64_t packed_bytes = 0ULL;
  uint64_t peak_chunk_packed_bytes = 0ULL;
  uint64_t zero_padded_tail_rows = 0ULL;
  uint64_t dma_steps_executed = 0ULL;
  uint64_t overlap_violations = 0ULL;
  bool roundtrip_exact = false;
};

namespace detail {

[[nodiscard]] constexpr bool compute_chunk_layout(uint64_t row_count,
                                                  uint64_t blocks_per_row,
                                                  uint64_t block_bytes,
                                                  uint64_t& padded_rows,
                                                  uint64_t& payload_offset,
                                                  uint64_t& payload_bytes,
                                                  uint64_t& total_chunk_bytes) noexcept {
  if (row_count == 0ULL || blocks_per_row == 0ULL || block_bytes == 0ULL) {
    return false;
  }
  uint64_t tmp = 0ULL;
  if (!strata::common::checked_add_u64(row_count, kWaveSize - 1ULL, tmp)) {
    return false;
  }
  const uint64_t groups = tmp / kWaveSize;
  if (!strata::common::checked_mul_u64(groups, kWaveSize, padded_rows)) {
    return false;
  }
  if (!strata::common::align_up_u64_checked(
          sizeof(StreamChunkHeader), kChunkPlaneAlignBytes, payload_offset)) {
    return false;
  }
  uint64_t row_bytes_padded = 0ULL;
  if (!strata::common::checked_mul_u64(blocks_per_row, block_bytes, row_bytes_padded) ||
      !strata::common::checked_mul_u64(padded_rows, row_bytes_padded, payload_bytes)) {
    return false;
  }
  uint64_t raw_end = 0ULL;
  return strata::common::checked_add_u64(payload_offset, payload_bytes, raw_end) &&
         strata::common::align_up_u64_checked(raw_end, kChunkPlaneAlignBytes, total_chunk_bytes);
}

}  // namespace detail

// Repacks a 2D row-major quantized tensor (`n_rows x blocks_per_row` blocks of
// `block_bytes` bytes each) into a sequence of self-describing, 128-byte-aligned
// Wave32 SoA chunks, exercising a PingPongStagingRing to enforce double-buffer
// invariants across every chunk step.
//
// SoA layout per Wave32 group `g` and super-block column `b`:
//   payload[((g * blocks_per_row + b) * block_bytes + byte_idx) * 32 + lane]
// All 32 lanes for any field byte are contiguous (coalesced Wave32 load).
[[nodiscard]] inline bool stream_repack_tensor_chunks(
    std::span<const uint8_t> raw_bytes,
    size_t block_bytes,
    size_t chunk_rows,
    size_t blocks_per_row,
    std::vector<uint8_t>& packed_out,
    StreamRepackStats* out_stats = nullptr,
    PingPongStagingRing* ring = nullptr,
    std::string* err = nullptr) {
  packed_out.clear();
  if (out_stats) *out_stats = StreamRepackStats{};

  if (block_bytes == 0U || blocks_per_row == 0U || chunk_rows == 0U) {
    if (err) *err = "block_bytes, blocks_per_row, and chunk_rows must be non-zero";
    return false;
  }
  if (raw_bytes.empty()) {
    if (err) *err = "raw_bytes must be non-empty";
    return false;
  }

  uint64_t row_bytes_u64 = 0ULL;
  if (!strata::common::checked_mul_u64(
          static_cast<uint64_t>(blocks_per_row),
          static_cast<uint64_t>(block_bytes),
          row_bytes_u64)) {
    if (err) *err = "row byte size overflow";
    return false;
  }
  if (static_cast<uint64_t>(raw_bytes.size()) % row_bytes_u64 != 0ULL) {
    if (err) *err = "raw_bytes size is not a multiple of blocks_per_row * block_bytes";
    return false;
  }

  const uint64_t n_rows = static_cast<uint64_t>(raw_bytes.size()) / row_bytes_u64;
  const size_t row_bytes = static_cast<size_t>(row_bytes_u64);

  // Use caller ring if provided, otherwise create a local double-buffer ring
  // sized to cover at least one chunk.
  uint64_t max_padded = 0ULL;
  uint64_t max_payload_off = 0ULL;
  uint64_t max_payload_bytes = 0ULL;
  uint64_t max_chunk_bytes = 0ULL;
  const uint64_t first_chunk_rows = std::min<uint64_t>(
      n_rows, static_cast<uint64_t>(chunk_rows));
  if (!detail::compute_chunk_layout(first_chunk_rows,
                                    static_cast<uint64_t>(blocks_per_row),
                                    static_cast<uint64_t>(block_bytes),
                                    max_padded,
                                    max_payload_off,
                                    max_payload_bytes,
                                    max_chunk_bytes)) {
    if (err) *err = "chunk layout overflow";
    return false;
  }

  StreamingRepackConfig local_cfg{};
  local_cfg.staging_slot_bytes = std::max<uint64_t>(max_chunk_bytes, kDefaultStagingSlotBytes);
  PingPongStagingRing local_ring(local_cfg, /*allocate_backing=*/false);
  PingPongStagingRing& active_ring = (ring != nullptr) ? *ring : local_ring;
  if (!active_ring.valid()) {
    if (err) *err = "staging ring is invalid";
    return false;
  }
  if (max_chunk_bytes > active_ring.slot_capacity_bytes()) {
    if (err) *err = "chunk packed size exceeds staging ring slot capacity";
    return false;
  }

  // Pre-compute exact total packed size
  uint64_t total_packed = 0ULL;
  uint64_t num_chunks = 0ULL;
  uint64_t total_tail_pad = 0ULL;
  for (uint64_t r0 = 0ULL; r0 < n_rows; r0 += static_cast<uint64_t>(chunk_rows)) {
    const uint64_t rc = std::min<uint64_t>(
        static_cast<uint64_t>(chunk_rows), n_rows - r0);
    uint64_t pad_r = 0ULL;
    uint64_t p_off = 0ULL;
    uint64_t p_bytes = 0ULL;
    uint64_t tot_c = 0ULL;
    if (!detail::compute_chunk_layout(rc,
                                      static_cast<uint64_t>(blocks_per_row),
                                      static_cast<uint64_t>(block_bytes),
                                      pad_r, p_off, p_bytes, tot_c)) {
      if (err) *err = "chunk layout overflow during sizing pass";
      return false;
    }
    if (!strata::common::checked_add_u64(total_packed, tot_c, total_packed)) {
      if (err) *err = "total packed size overflow";
      return false;
    }
    total_tail_pad += (pad_r - rc);
    ++num_chunks;
  }

  packed_out.assign(static_cast<size_t>(total_packed), 0U);

  uint64_t out_cursor = 0ULL;
  uint64_t step = 0ULL;
  uint64_t peak_chunk = 0ULL;
  uint64_t dma_steps = 0ULL;
  const uint64_t bpr_u64 = static_cast<uint64_t>(blocks_per_row);
  const uint64_t bb_u64 = static_cast<uint64_t>(block_bytes);

  for (uint64_t r0 = 0ULL; r0 < n_rows; r0 += static_cast<uint64_t>(chunk_rows)) {
    const uint64_t rc = std::min<uint64_t>(
        static_cast<uint64_t>(chunk_rows), n_rows - r0);
    uint64_t pad_r = 0ULL;
    uint64_t p_off = 0ULL;
    uint64_t p_bytes = 0ULL;
    uint64_t tot_c = 0ULL;
    if (!detail::compute_chunk_layout(rc, bpr_u64, bb_u64, pad_r, p_off, p_bytes, tot_c)) {
      if (err) *err = "chunk layout overflow during repack";
      return false;
    }

    // Begin CPU write into slot_cpu(step)
    if (!active_ring.begin_cpu_write(step, tot_c, err)) {
      return false;
    }
    // Overlapped DMA drains previous step from slot_dma(step) != slot_cpu(step)
    if (step > 0ULL) {
      if (!active_ring.begin_dma_read(step, err)) {
        return false;
      }
      if (!active_ring.end_dma_read(step, err)) {
        return false;
      }
      ++dma_steps;
    }

    StreamChunkHeader hdr{};
    hdr.row_start = r0;
    hdr.row_count = rc;
    hdr.padded_rows = pad_r;
    hdr.blocks_per_row = bpr_u64;
    hdr.block_bytes = bb_u64;
    hdr.payload_offset = p_off;
    hdr.payload_bytes = p_bytes;
    hdr.total_chunk_bytes = tot_c;
    std::memcpy(packed_out.data() + static_cast<size_t>(out_cursor), &hdr, sizeof(hdr));

    uint8_t* payload = packed_out.data() + static_cast<size_t>(out_cursor + p_off);
    const size_t num_groups = static_cast<size_t>(pad_r / kWaveSize);
    for (size_t g = 0U; g < num_groups; ++g) {
      const uint64_t g_row_base = r0 + static_cast<uint64_t>(g) * kWaveSize;
      for (size_t b = 0U; b < blocks_per_row; ++b) {
        const size_t gb_base = (g * blocks_per_row + b) * block_bytes * kWaveSize;
        for (size_t lane = 0U; lane < kWaveSize; ++lane) {
          const uint64_t row = g_row_base + static_cast<uint64_t>(lane);
          if (row >= r0 + rc) {
            break;  // Tail lanes remain zero-padded
          }
          const uint8_t* src_blk =
              raw_bytes.data() + static_cast<size_t>(row) * row_bytes + b * block_bytes;
          for (size_t byte_idx = 0U; byte_idx < block_bytes; ++byte_idx) {
            payload[gb_base + byte_idx * kWaveSize + lane] = src_blk[byte_idx];
          }
        }
      }
    }

    if (!active_ring.end_cpu_write(step, err)) {
      return false;
    }

    peak_chunk = std::max(peak_chunk, tot_c);
    out_cursor += tot_c;
    ++step;
  }

  // Drain final chunk via DMA step epilogue
  if (step > 0ULL) {
    if (!active_ring.begin_dma_read(step, err) ||
        !active_ring.end_dma_read(step, err)) {
      return false;
    }
    ++dma_steps;
  }

  if (out_stats) {
    out_stats->n_rows = n_rows;
    out_stats->blocks_per_row = bpr_u64;
    out_stats->block_bytes = bb_u64;
    out_stats->chunk_rows = static_cast<uint64_t>(chunk_rows);
    out_stats->num_chunks = num_chunks;
    out_stats->raw_bytes = static_cast<uint64_t>(raw_bytes.size());
    out_stats->packed_bytes = total_packed;
    out_stats->peak_chunk_packed_bytes = peak_chunk;
    out_stats->zero_padded_tail_rows = total_tail_pad;
    out_stats->dma_steps_executed = dma_steps;
    out_stats->overlap_violations = active_ring.overlap_violations();
  }
  return true;
}

// Unpacks a stream of Wave32 SoA chunks back into raw row-major AoS bytes.
[[nodiscard]] inline bool unpack_wave32_chunks_to_raw(
    std::span<const uint8_t> packed,
    std::vector<uint8_t>& raw_out,
    std::string* err = nullptr) {
  raw_out.clear();
  if (packed.size() < sizeof(StreamChunkHeader)) {
    if (err) *err = "packed buffer smaller than StreamChunkHeader";
    return false;
  }

  // First pass: validate headers & determine total output row count
  size_t cursor = 0U;
  uint64_t total_rows = 0ULL;
  uint64_t ref_bpr = 0ULL;
  uint64_t ref_bb = 0ULL;

  while (cursor < packed.size()) {
    if (packed.size() - cursor < sizeof(StreamChunkHeader)) {
      if (err) *err = "truncated StreamChunkHeader in chunk stream";
      return false;
    }
    StreamChunkHeader hdr{};
    std::memcpy(&hdr, packed.data() + cursor, sizeof(hdr));
    if (hdr.magic != kStreamChunkMagic || hdr.version != kStreamChunkVersion ||
        hdr.wave_size != kWaveSize) {
      if (err) *err = "invalid StreamChunkHeader magic/version/wave_size";
      return false;
    }
    uint64_t exp_pad = 0ULL;
    uint64_t exp_off = 0ULL;
    uint64_t exp_pbytes = 0ULL;
    uint64_t exp_tot = 0ULL;
    if (!detail::compute_chunk_layout(hdr.row_count, hdr.blocks_per_row, hdr.block_bytes,
                                      exp_pad, exp_off, exp_pbytes, exp_tot)) {
      if (err) *err = "invalid chunk geometry";
      return false;
    }
    if (hdr.padded_rows != exp_pad || hdr.payload_offset != exp_off ||
        hdr.payload_bytes != exp_pbytes || hdr.total_chunk_bytes != exp_tot) {
      if (err) *err = "StreamChunkHeader layout fields mismatch";
      return false;
    }
    if (hdr.total_chunk_bytes > static_cast<uint64_t>(packed.size() - cursor)) {
      if (err) *err = "chunk payload extends past packed buffer end";
      return false;
    }
    if (cursor == 0U) {
      ref_bpr = hdr.blocks_per_row;
      ref_bb = hdr.block_bytes;
    } else if (hdr.blocks_per_row != ref_bpr || hdr.block_bytes != ref_bb) {
      if (err) *err = "inconsistent blocks_per_row/block_bytes across chunks";
      return false;
    }
    if (hdr.row_start != total_rows) {
      if (err) *err = "non-contiguous row_start across chunks";
      return false;
    }
    if (!strata::common::checked_add_u64(total_rows, hdr.row_count, total_rows)) {
      if (err) *err = "total_rows overflow";
      return false;
    }
    cursor += static_cast<size_t>(hdr.total_chunk_bytes);
  }

  uint64_t row_bytes_u64 = 0ULL;
  uint64_t raw_total_u64 = 0ULL;
  if (!strata::common::checked_mul_u64(ref_bpr, ref_bb, row_bytes_u64) ||
      !strata::common::checked_mul_u64(total_rows, row_bytes_u64, raw_total_u64)) {
    if (err) *err = "raw output size overflow";
    return false;
  }

  raw_out.assign(static_cast<size_t>(raw_total_u64), 0U);
  const size_t bpr = static_cast<size_t>(ref_bpr);
  const size_t bb = static_cast<size_t>(ref_bb);
  const size_t row_bytes = static_cast<size_t>(row_bytes_u64);

  // Second pass: scatter Wave32 SoA -> AoS rows
  cursor = 0U;
  while (cursor < packed.size()) {
    StreamChunkHeader hdr{};
    std::memcpy(&hdr, packed.data() + cursor, sizeof(hdr));
    const uint8_t* payload = packed.data() + cursor + static_cast<size_t>(hdr.payload_offset);
    const size_t num_groups = static_cast<size_t>(hdr.padded_rows / kWaveSize);
    for (size_t g = 0U; g < num_groups; ++g) {
      const uint64_t g_row_base = hdr.row_start + static_cast<uint64_t>(g) * kWaveSize;
      for (size_t b = 0U; b < bpr; ++b) {
        const size_t gb_base = (g * bpr + b) * bb * kWaveSize;
        for (size_t lane = 0U; lane < kWaveSize; ++lane) {
          const uint64_t row = g_row_base + static_cast<uint64_t>(lane);
          if (row >= hdr.row_start + hdr.row_count) {
            break;
          }
          uint8_t* dst_blk = raw_out.data() + static_cast<size_t>(row) * row_bytes + b * bb;
          for (size_t byte_idx = 0U; byte_idx < bb; ++byte_idx) {
            dst_blk[byte_idx] = payload[gb_base + byte_idx * kWaveSize + lane];
          }
        }
      }
    }
    cursor += static_cast<size_t>(hdr.total_chunk_bytes);
  }
  return true;
}

[[nodiscard]] inline bool verify_stream_repack_roundtrip(
    std::span<const uint8_t> raw_bytes,
    size_t block_bytes,
    size_t chunk_rows,
    size_t blocks_per_row,
    StreamRepackStats* out_stats = nullptr,
    std::string* err = nullptr) {
  std::vector<uint8_t> packed;
  StreamRepackStats stats{};
  if (!stream_repack_tensor_chunks(
          raw_bytes, block_bytes, chunk_rows, blocks_per_row, packed, &stats, nullptr, err)) {
    return false;
  }
  std::vector<uint8_t> unpacked;
  if (!unpack_wave32_chunks_to_raw(packed, unpacked, err)) {
    return false;
  }
  const bool exact = (unpacked.size() == raw_bytes.size()) &&
                     (std::memcmp(unpacked.data(), raw_bytes.data(), raw_bytes.size()) == 0);
  stats.roundtrip_exact = exact;
  if (out_stats) *out_stats = stats;
  if (!exact && err) {
    *err = "bit-exact roundtrip verification failed";
  }
  return exact;
}

// ============================================================================
// 4. Cold-Start Pipeline Simulation (Naive Sequential vs Overlapped Streaming)
// ============================================================================
struct ColdStartPipelineReport {
  uint64_t total_model_bytes = 0ULL;
  uint64_t staging_slot_bytes = 0ULL;
  uint32_t num_slots = 0U;
  uint64_t num_chunks = 0ULL;

  // Naive sequential: SSD -> full RAM buffer -> CPU repack buffer -> PCIe H2D
  double naive_ssd_sec = 0.0;
  double naive_repack_sec = 0.0;
  double naive_pcie_sec = 0.0;
  double naive_total_sec = 0.0;
  uint64_t naive_peak_host_ram_bytes = 0ULL;  // Raw GGUF + Repacked SoA (2x model)

  // Overlapped double-buffered streaming: max(SSD, Repack, PCIe) per chunk
  double streaming_steady_chunk_ms = 0.0;
  double streaming_pipeline_fill_drain_sec = 0.0;
  double streaming_total_sec = 0.0;
  double streaming_ideal_bound_sec = 0.0;     // model_bytes / min(SSD, Repack, PCIe)
  uint64_t streaming_peak_host_ram_bytes = 0ULL;  // num_slots * staging_slot_bytes

  double speedup_vs_naive = 0.0;
  double host_ram_reduction_factor = 0.0;
  std::string_view bottleneck_stage = "SSD";
  bool valid = false;
};

[[nodiscard]] inline ColdStartPipelineReport simulate_30b_cold_start_pipeline(
    uint64_t total_model_bytes,
    const StreamingRepackConfig& cfg = {}) noexcept {
  ColdStartPipelineReport rep{};
  if (total_model_bytes == 0ULL || !cfg.valid()) {
    return rep;
  }

  uint64_t peak_staging = 0ULL;
  if (!cfg.peak_staging_bytes(peak_staging)) {
    return rep;
  }

  const double model_gb = static_cast<double>(total_model_bytes) / 1.0e9;
  rep.total_model_bytes = total_model_bytes;
  rep.staging_slot_bytes = cfg.staging_slot_bytes;
  rep.num_slots = cfg.num_slots;
  rep.num_chunks =
      (total_model_bytes + cfg.staging_slot_bytes - 1ULL) / cfg.staging_slot_bytes;

  // Naive sequential cold-start (no chunking, no overlap)
  rep.naive_ssd_sec = model_gb / cfg.ssd_bw_gbs;
  rep.naive_repack_sec = model_gb / cfg.cpu_repack_bw_gbs;
  rep.naive_pcie_sec = model_gb / cfg.pcie_bw_gbs;
  rep.naive_total_sec = rep.naive_ssd_sec + rep.naive_repack_sec + rep.naive_pcie_sec;

  uint64_t naive_ram = 0ULL;
  if (!strata::common::checked_mul_u64(total_model_bytes, 2ULL, naive_ram)) {
    return rep;
  }
  rep.naive_peak_host_ram_bytes = naive_ram;

  // Identify bottleneck stage
  const double min_bw = std::min({cfg.ssd_bw_gbs, cfg.cpu_repack_bw_gbs, cfg.pcie_bw_gbs});
  if (cfg.ssd_bw_gbs <= cfg.cpu_repack_bw_gbs && cfg.ssd_bw_gbs <= cfg.pcie_bw_gbs) {
    rep.bottleneck_stage = "SSD";
  } else if (cfg.pcie_bw_gbs <= cfg.cpu_repack_bw_gbs && cfg.pcie_bw_gbs <= cfg.ssd_bw_gbs) {
    rep.bottleneck_stage = "PCIe";
  } else {
    rep.bottleneck_stage = "Repack";
  }

  // Exact 3-stage pipeline simulation with double-buffered staging slot reuse
  // Each slot s is freed when PCIe finishes reading the previous chunk mapped to s.
  std::array<double, 2> fixed_slot_free = {0.0, 0.0};
  std::vector<double> slot_free_dyn;
  double* slot_free = fixed_slot_free.data();
  if (cfg.num_slots > 2U) {
    slot_free_dyn.assign(static_cast<size_t>(cfg.num_slots), 0.0);
    slot_free = slot_free_dyn.data();
  }

  double ssd_free = 0.0;
  double repack_free = 0.0;
  double pcie_free = 0.0;

  for (uint64_t i = 0ULL; i < rep.num_chunks; ++i) {
    const uint64_t offset = i * cfg.staging_slot_bytes;
    const uint64_t chunk_bytes = std::min(cfg.staging_slot_bytes, total_model_bytes - offset);
    const double chunk_gb = static_cast<double>(chunk_bytes) / 1.0e9;
    const size_t slot = static_cast<size_t>(i % static_cast<uint64_t>(cfg.num_slots));

    const double t_ssd = chunk_gb / cfg.ssd_bw_gbs;
    const double t_repack = chunk_gb / cfg.cpu_repack_bw_gbs;
    const double t_pcie = chunk_gb / cfg.pcie_bw_gbs;

    // Stage 1: SSD read starts once SSD & target staging slot are both free
    const double ssd_start = std::max(ssd_free, slot_free[slot]);
    const double ssd_done = ssd_start + t_ssd;
    ssd_free = ssd_done;

    // Stage 2: CPU repack starts once SSD read finishes & CPU pool is free
    const double repack_start = std::max(ssd_done, repack_free);
    const double repack_done = repack_start + t_repack;
    repack_free = repack_done;

    // Stage 3: PCIe H2D DMA starts once repack finishes & PCIe engine is free
    const double pcie_start = std::max(repack_done, pcie_free);
    const double pcie_done = pcie_start + t_pcie;
    pcie_free = pcie_done;

    // Staging slot becomes reusable immediately after PCIe completes reading it
    slot_free[slot] = pcie_done;
  }

  const double full_chunk_gb = static_cast<double>(cfg.staging_slot_bytes) / 1.0e9;
  rep.streaming_steady_chunk_ms =
      1000.0 * (full_chunk_gb / min_bw);
  rep.streaming_ideal_bound_sec = model_gb / min_bw;
  rep.streaming_total_sec = pcie_free;
  rep.streaming_pipeline_fill_drain_sec =
      std::max(0.0, rep.streaming_total_sec - rep.streaming_ideal_bound_sec);
  rep.streaming_peak_host_ram_bytes = peak_staging;
  rep.speedup_vs_naive =
      (rep.streaming_total_sec > 0.0) ? (rep.naive_total_sec / rep.streaming_total_sec) : 0.0;
  rep.host_ram_reduction_factor =
      (rep.streaming_peak_host_ram_bytes > 0ULL)
          ? (static_cast<double>(rep.naive_peak_host_ram_bytes) /
             static_cast<double>(rep.streaming_peak_host_ram_bytes))
          : 0.0;
  rep.valid = true;
  return rep;
}

}  // namespace strata::glimmer::stream_repack

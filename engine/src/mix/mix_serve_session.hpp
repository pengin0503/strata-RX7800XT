#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::mix {

/// Default architectural parameters for 30-layer GDN FP32 recurrent state.
inline constexpr std::size_t kMiB = 1024ULL * 1024ULL;
inline constexpr std::size_t kDefaultGdnLayers = 30;
/// 61.4 MiB per turn (exact floor of 61.4 * 1024 * 1024 = 64,382,566 bytes).
inline constexpr std::size_t kDefaultGdnTurnBytes = 64382566ULL;
/// Default ring capacity: 10 turns = 614 MiB RAM budget.
inline constexpr std::size_t kDefaultCheckpointRingTurns = 10;
inline constexpr std::size_t kDefaultCheckpointRingRamBytes = 614ULL * kMiB;

/// Default startup slab coalescing parameters (40 transformer/hybrid layers).
inline constexpr std::uint32_t kDefaultMaxLayers = 40;
inline constexpr std::size_t kDefaultSlabAlignment = 256;

/// Immutable snapshot of the 30-layer GDN FP32 recurrent state at a turn boundary.
struct GdnTurnCheckpoint {
  std::uint64_t turn_id = 0;
  std::size_t token_pos = 0;
  std::vector<std::uint8_t> state_bytes;
};

/// Manages per-turn RAM snapshots of the 30-layer GDN FP32 recurrent state.
/// Enforces both a turn-count cap and a strict RAM byte budget via oldest-entry eviction.
class GdnTurnCheckpointRing {
 public:
  explicit GdnTurnCheckpointRing(
      std::size_t max_turns = kDefaultCheckpointRingTurns,
      std::size_t max_ram_bytes = kDefaultCheckpointRingRamBytes)
      : max_turns_(max_turns), max_ram_bytes_(max_ram_bytes) {}

  /// Saves a turn checkpoint into the ring.
  /// Returns false if the snapshot alone exceeds max_ram_bytes or max_turns == 0.
  bool save_turn(std::uint64_t turn_id,
                 std::size_t token_pos,
                 std::vector<std::uint8_t> bytes) {
    if (max_turns_ == 0 || bytes.size() > max_ram_bytes_) {
      return false;
    }

    // If updating an existing turn_id, remove the prior entry first so RAM stays exact.
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->turn_id == turn_id) {
        current_ram_bytes_ -= it->state_bytes.size();
        entries_.erase(it);
        break;
      }
    }

    // Evict oldest entries until both turn count and RAM budget are satisfied.
    while (!entries_.empty() &&
           (entries_.size() >= max_turns_ ||
            bytes.size() > max_ram_bytes_ - current_ram_bytes_)) {
      current_ram_bytes_ -= entries_.front().state_bytes.size();
      entries_.pop_front();
      ++evicted_count_;
    }

    current_ram_bytes_ += bytes.size();
    entries_.push_back(GdnTurnCheckpoint{turn_id, token_pos, std::move(bytes)});
    return true;
  }

  /// Copies a GDN state span into the ring, recycling an evicted/replaced buffer
  /// when available to avoid 61.4 MiB mmap/munmap page-fault churn per turn.
  bool save_turn_from_span(std::uint64_t turn_id,
                           std::size_t token_pos,
                           const std::uint8_t* data,
                           std::size_t size) {
    if (max_turns_ == 0 || size > max_ram_bytes_ || (size > 0 && data == nullptr)) {
      return false;
    }

    auto aliases_vec = [&](const std::vector<std::uint8_t>& v) noexcept {
      if (size == 0 || v.empty()) return false;
      const auto a = reinterpret_cast<std::uintptr_t>(data);
      const auto b = reinterpret_cast<std::uintptr_t>(v.data());
      return a >= b && a < b + v.size();
    };
    bool input_aliased = false;
    for (const auto& e : entries_) {
      if (aliases_vec(e.state_bytes)) {
        input_aliased = true;
        break;
      }
    }
    std::vector<std::uint8_t> aliased_copy;
    if (input_aliased) {
      aliased_copy.assign(data, data + size);
      data = aliased_copy.data();
    }

    std::vector<std::uint8_t> recycled;
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->turn_id == turn_id) {
        current_ram_bytes_ -= it->state_bytes.size();
        recycled = std::move(it->state_bytes);
        entries_.erase(it);
        break;
      }
    }

    while (!entries_.empty() &&
           (entries_.size() >= max_turns_ ||
            size > max_ram_bytes_ - current_ram_bytes_)) {
      current_ram_bytes_ -= entries_.front().state_bytes.size();
      if (recycled.capacity() < size && entries_.front().state_bytes.capacity() > recycled.capacity()) {
        recycled = std::move(entries_.front().state_bytes);
      }
      entries_.pop_front();
      ++evicted_count_;
    }

    if (size > 0) {
      recycled.assign(data, data + size);
    } else {
      recycled.clear();
    }
    current_ram_bytes_ += size;
    entries_.push_back(GdnTurnCheckpoint{turn_id, token_pos, std::move(recycled)});
    return true;
  }

  /// Finds the checkpoint with the largest token_pos <= common_prefix_len.
  /// Ties are broken in favor of the most recently saved checkpoint.
  /// Returns nullptr if no eligible checkpoint exists.
  const GdnTurnCheckpoint* find_best_rollback(
      std::size_t common_prefix_len) const noexcept {
    const GdnTurnCheckpoint* best = nullptr;
    for (const auto& entry : entries_) {
      if (entry.token_pos <= common_prefix_len) {
        if (best == nullptr || entry.token_pos >= best->token_pos) {
          best = &entry;
        }
      }
    }
    return best;
  }

  /// Finds a checkpoint by exact turn_id, or nullptr if not present.
  const GdnTurnCheckpoint* find_by_turn_id(
      std::uint64_t turn_id) const noexcept {
    for (const auto& entry : entries_) {
      if (entry.turn_id == turn_id) {
        return &entry;
      }
    }
    return nullptr;
  }

  void clear() noexcept {
    entries_.clear();
    current_ram_bytes_ = 0;
  }

  std::size_t size() const noexcept { return entries_.size(); }
  bool empty() const noexcept { return entries_.empty(); }
  std::size_t current_ram_bytes() const noexcept { return current_ram_bytes_; }
  std::size_t max_ram_bytes() const noexcept { return max_ram_bytes_; }
  std::size_t max_turns() const noexcept { return max_turns_; }
  std::size_t evicted_count() const noexcept { return evicted_count_; }

  const std::deque<GdnTurnCheckpoint>& entries() const noexcept {
    return entries_;
  }

 private:
  std::size_t max_turns_;
  std::size_t max_ram_bytes_;
  std::size_t current_ram_bytes_ = 0;
  std::size_t evicted_count_ = 0;
  std::deque<GdnTurnCheckpoint> entries_;
};

/// Action decided by StrictResumePlanner for a new request against a cached session.
enum class ResumeAction {
  /// Session has no cached tokens yet; run full prefill from token 0.
  ColdPrefill,
  /// New request is an exact prefix extension (or exact match) of cached tokens.
  /// Live recurrent/KV state at resume_token_pos is reused directly (RESUME n).
  ResumeLive,
  /// Request diverged from live cached tokens, but a matching GDN turn checkpoint
  /// was found at token_pos <= common_prefix_len; restore checkpoint and prefill delta.
  RollbackAndResume,
  /// Request diverged and no eligible GDN checkpoint exists; strict RESUME n rejects
  /// live state reuse and requires a clean reset + full prefill from token 0.
  ResetFullPrefill
};

/// Detailed execution plan returned by StrictResumePlanner::plan().
struct ResumePlan {
  ResumeAction action = ResumeAction::ColdPrefill;
  std::size_t cached_len = 0;
  std::size_t request_len = 0;
  std::size_t common_prefix_len = 0;
  std::size_t resume_token_pos = 0;
  std::size_t tokens_to_prefill = 0;
  bool strict_divergence_rejected = false;
  const GdnTurnCheckpoint* rollback_checkpoint = nullptr;
};

/// Computes exact longest common token prefix and enforces strict `RESUME n`:
/// live recurrent state may only be reused on exact prefix extension (common_prefix == cached_len).
/// Any divergence requires either a matching GDN turn checkpoint rollback or a full reset.
class StrictResumePlanner {
 public:
  using TokenId = std::int32_t;

  static std::size_t longest_common_prefix(
      const TokenId* cached_tokens,
      std::size_t cached_len,
      const TokenId* request_tokens,
      std::size_t request_len) noexcept {
    if (cached_tokens == nullptr || request_tokens == nullptr) {
      return 0;
    }
    const std::size_t limit = std::min(cached_len, request_len);
    std::size_t i = 0;
    while (i < limit && cached_tokens[i] == request_tokens[i]) {
      ++i;
    }
    return i;
  }

  static std::size_t longest_common_prefix(
      const std::vector<TokenId>& cached_tokens,
      const std::vector<TokenId>& request_tokens) noexcept {
    return longest_common_prefix(cached_tokens.data(), cached_tokens.size(),
                                 request_tokens.data(), request_tokens.size());
  }

  static ResumePlan plan(
      const TokenId* cached_tokens,
      std::size_t cached_len,
      const TokenId* request_tokens,
      std::size_t request_len,
      const GdnTurnCheckpointRing* checkpoints = nullptr) noexcept {
    ResumePlan result;
    result.cached_len = cached_len;
    result.request_len = request_len;
    result.common_prefix_len = longest_common_prefix(
        cached_tokens, cached_len, request_tokens, request_len);

    if (cached_len == 0) {
      result.action = ResumeAction::ColdPrefill;
      result.resume_token_pos = 0;
      result.tokens_to_prefill = request_len;
      return result;
    }

    // Strict RESUME n: exact prefix extension (or exact match) allows live reuse.
    if (result.common_prefix_len == cached_len) {
      result.action = ResumeAction::ResumeLive;
      result.resume_token_pos = cached_len;
      result.tokens_to_prefill = request_len - cached_len;
      return result;
    }

    // Divergence detected (edit, regenerate, or truncation).
    // Live GDN recurrent state cannot be rewound in-place; check turn checkpoints.
    if (checkpoints != nullptr) {
      const GdnTurnCheckpoint* ckpt =
          checkpoints->find_best_rollback(result.common_prefix_len);
      if (ckpt != nullptr) {
        result.action = ResumeAction::RollbackAndResume;
        result.resume_token_pos = ckpt->token_pos;
        result.tokens_to_prefill = request_len - ckpt->token_pos;
        result.rollback_checkpoint = ckpt;
        return result;
      }
    }

    // Strict RESUME n rejects live state reuse when no matching checkpoint exists.
    result.action = ResumeAction::ResetFullPrefill;
    result.resume_token_pos = 0;
    result.tokens_to_prefill = request_len;
    result.strict_divergence_rejected = true;
    return result;
  }

  static ResumePlan plan(
      const std::vector<TokenId>& cached_tokens,
      const std::vector<TokenId>& request_tokens,
      const GdnTurnCheckpointRing* checkpoints = nullptr) noexcept {
    return plan(cached_tokens.data(), cached_tokens.size(),
                request_tokens.data(), request_tokens.size(), checkpoints);
  }
};

/// Persistent `--serve` session tying together cached token history,
/// StrictResumePlanner, and GdnTurnCheckpointRing.
class MixServeSession {
 public:
  using TokenId = StrictResumePlanner::TokenId;

  explicit MixServeSession(
      std::size_t max_checkpoint_turns = kDefaultCheckpointRingTurns,
      std::size_t max_checkpoint_ram_bytes = kDefaultCheckpointRingRamBytes)
      : checkpoints_(max_checkpoint_turns, max_checkpoint_ram_bytes) {}

  ResumePlan plan_request(
      const TokenId* request_tokens,
      std::size_t request_len) const noexcept {
    return StrictResumePlanner::plan(cached_tokens_.data(), cached_tokens_.size(),
                                     request_tokens, request_len, &checkpoints_);
  }

  ResumePlan plan_request(
      const std::vector<TokenId>& request_tokens) const noexcept {
    return plan_request(request_tokens.data(), request_tokens.size());
  }

  void reserve_tokens(std::size_t capacity) { cached_tokens_.reserve(capacity); }

  void append_cached_token(TokenId token) { cached_tokens_.push_back(token); }

  /// Commits the completed turn's token history and saves its GDN checkpoint.
  bool commit_turn(std::uint64_t turn_id,
                   std::vector<TokenId> new_cached_tokens,
                   std::vector<std::uint8_t> gdn_state_bytes) {
    const std::size_t token_pos = new_cached_tokens.size();
    cached_tokens_ = std::move(new_cached_tokens);
    return checkpoints_.save_turn(turn_id, token_pos,
                                  std::move(gdn_state_bytes));
  }

  void reset() noexcept {
    cached_tokens_.clear();
    checkpoints_.clear();
  }

  const std::vector<TokenId>& cached_tokens() const noexcept {
    return cached_tokens_;
  }
  const GdnTurnCheckpointRing& checkpoints() const noexcept {
    return checkpoints_;
  }
  GdnTurnCheckpointRing& checkpoints() noexcept { return checkpoints_; }

 private:
  std::vector<TokenId> cached_tokens_;
  GdnTurnCheckpointRing checkpoints_;
};

/// Input descriptor for a single tensor scheduled for startup H2D upload.
struct TensorUploadDesc {
  std::uint64_t tensor_id = 0;
  std::uint32_t layer_index = 0;
  std::size_t size_bytes = 0;
  const std::uint8_t* host_ptr = nullptr;
};

/// Placed tensor metadata inside a coalesced layer slab.
struct PlacedTensor {
  std::uint64_t tensor_id = 0;
  std::uint32_t layer_index = 0;
  std::size_t slab_index = 0;
  std::size_t offset_bytes = 0;
  std::size_t size_bytes = 0;
};

/// Contiguous aligned slab descriptor for a single layer's startup upload.
struct CoalescedSlab {
  std::uint32_t layer_index = 0;
  std::size_t total_bytes = 0;
  std::vector<PlacedTensor> tensors;
  /// Populated when coalesce(..., /*pack_buffers=*/true) is called with non-null host_ptr.
  std::vector<std::uint8_t> host_slab_buffer;
};

/// Output summary of StartupSlabCoalescer::coalesce().
struct CoalesceResult {
  std::vector<CoalescedSlab> slabs;
  std::vector<PlacedTensor> placements;
  std::size_t input_copy_calls = 0;
  std::size_t coalesced_copy_calls = 0;
  std::size_t total_payload_bytes = 0;
  std::size_t total_slab_bytes = 0;
  double reduction_factor = 0.0;
};

/// Groups per-tensor startup uploads by layer index (0..max_layers-1, default 0..39)
/// into <= max_layers contiguous aligned slab descriptors with per-tensor offsets.
class StartupSlabCoalescer {
 public:
  explicit StartupSlabCoalescer(
      std::uint32_t max_layers = kDefaultMaxLayers,
      std::size_t alignment_bytes = kDefaultSlabAlignment)
      : max_layers_(max_layers), alignment_bytes_(alignment_bytes) {
    if (max_layers_ == 0) {
      throw std::invalid_argument("max_layers must be > 0");
    }
    if (alignment_bytes_ == 0 ||
        (alignment_bytes_ & (alignment_bytes_ - 1)) != 0) {
      throw std::invalid_argument("alignment_bytes must be a power of two");
    }
  }

  CoalesceResult coalesce(const std::vector<TensorUploadDesc>& uploads,
                          bool pack_buffers = false) const {
    if (uploads.empty()) {
      return CoalesceResult{};
    }
    std::vector<std::size_t> layer_counts(max_layers_, 0);
    for (std::size_t i = 0; i < uploads.size(); ++i) {
      if (uploads[i].layer_index >= max_layers_) {
        throw std::out_of_range("tensor layer_index exceeds max_layers");
      }
      ++layer_counts[uploads[i].layer_index];
    }

    std::vector<std::size_t> layer_offsets(static_cast<std::size_t>(max_layers_) + 1u, 0);
    std::size_t non_empty_layers = 0;
    for (std::uint32_t layer = 0; layer < max_layers_; ++layer) {
      layer_offsets[layer + 1u] = layer_offsets[layer] + layer_counts[layer];
      if (layer_counts[layer] > 0) {
        ++non_empty_layers;
      }
    }

    std::vector<std::size_t> write_pos(
        layer_offsets.begin(),
        layer_offsets.begin() + static_cast<std::ptrdiff_t>(max_layers_));
    std::vector<std::size_t> flat_indices(uploads.size());
    for (std::size_t i = 0; i < uploads.size(); ++i) {
      flat_indices[write_pos[uploads[i].layer_index]++] = i;
    }

    CoalesceResult result;
    result.input_copy_calls = uploads.size();
    result.placements.resize(uploads.size());
    result.slabs.reserve(non_empty_layers);

    for (std::uint32_t layer = 0; layer < max_layers_; ++layer) {
      const std::size_t begin_idx = layer_offsets[layer];
      const std::size_t end_idx = layer_offsets[layer + 1u];
      const std::size_t layer_n = end_idx - begin_idx;
      if (layer_n == 0) {
        continue;
      }

      const std::size_t slab_idx = result.slabs.size();
      CoalescedSlab slab;
      slab.layer_index = layer;
      slab.tensors.reserve(layer_n);

      std::size_t cursor = 0;
      for (std::size_t p = begin_idx; p < end_idx; ++p) {
        const std::size_t upload_idx = flat_indices[p];
        const TensorUploadDesc& desc = uploads[upload_idx];
        const std::size_t aligned_offset = align_up(cursor, alignment_bytes_);

        PlacedTensor placed;
        placed.tensor_id = desc.tensor_id;
        placed.layer_index = layer;
        placed.slab_index = slab_idx;
        placed.offset_bytes = aligned_offset;
        placed.size_bytes = desc.size_bytes;

        if (desc.size_bytes > std::numeric_limits<std::size_t>::max() - aligned_offset) {
          throw std::overflow_error("slab cursor overflow");
        }
        if (desc.size_bytes > std::numeric_limits<std::size_t>::max() - result.total_payload_bytes) {
          throw std::overflow_error("total_payload_bytes overflow");
        }

        slab.tensors.push_back(placed);
        result.placements[upload_idx] = placed;
        result.total_payload_bytes += desc.size_bytes;

        cursor = aligned_offset + desc.size_bytes;
      }

      slab.total_bytes = align_up(cursor, alignment_bytes_);
      if (slab.total_bytes > std::numeric_limits<std::size_t>::max() - result.total_slab_bytes) {
        throw std::overflow_error("total_slab_bytes overflow");
      }
      result.total_slab_bytes += slab.total_bytes;

      if (pack_buffers && slab.total_bytes > 0) {
        slab.host_slab_buffer.assign(slab.total_bytes, 0);
        for (std::size_t j = 0; j < layer_n; ++j) {
          const TensorUploadDesc& desc = uploads[flat_indices[begin_idx + j]];
          const PlacedTensor& placed = slab.tensors[j];
          if (desc.host_ptr != nullptr && desc.size_bytes > 0) {
            std::memcpy(slab.host_slab_buffer.data() + placed.offset_bytes,
                        desc.host_ptr, desc.size_bytes);
          }
        }
      }

      result.slabs.push_back(std::move(slab));
    }

    result.coalesced_copy_calls = result.slabs.size();
    if (result.coalesced_copy_calls > 0) {
      result.reduction_factor =
          static_cast<double>(result.input_copy_calls) /
          static_cast<double>(result.coalesced_copy_calls);
    }
    return result;
  }

  std::uint32_t max_layers() const noexcept { return max_layers_; }
  std::size_t alignment_bytes() const noexcept { return alignment_bytes_; }

 private:
  static std::size_t align_up(std::size_t value,
                              std::size_t alignment) {
    const std::size_t mask = alignment - 1;
    if (value > std::numeric_limits<std::size_t>::max() - mask) {
      throw std::overflow_error("align_up overflow");
    }
    return (value + mask) & ~mask;
  }

  std::uint32_t max_layers_;
  std::size_t alignment_bytes_;
};

}  // namespace strata::mix

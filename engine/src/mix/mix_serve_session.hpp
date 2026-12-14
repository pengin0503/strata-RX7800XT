#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::mix {

inline constexpr std::size_t kMiB = 1024ULL * 1024ULL;
inline constexpr std::size_t kDefaultGdnLayers = 30;
inline constexpr std::size_t kDefaultGdnTurnBytes = 64382566ULL;  // floor(61.4 MiB)
inline constexpr std::size_t kDefaultCheckpointRingTurns = 10;
inline constexpr std::size_t kDefaultCheckpointRingRamBytes = 614ULL * kMiB;
inline constexpr std::uint32_t kDefaultMaxLayers = 40;
inline constexpr std::size_t kDefaultSlabAlignment = 256;

struct GdnTurnCheckpoint {
  std::uint64_t turn_id = 0;
  std::size_t token_pos = 0;
  std::vector<std::uint8_t> state_bytes;
};

/// Thread-safe per-turn RAM ring for 30-layer GDN FP32 recurrent state snapshots.
class GdnTurnCheckpointRing {
 public:
  explicit GdnTurnCheckpointRing(
      std::size_t max_turns = kDefaultCheckpointRingTurns,
      std::size_t max_ram_bytes = kDefaultCheckpointRingRamBytes)
      : max_turns_(max_turns), max_ram_bytes_(max_ram_bytes) {}

  bool save_turn(std::uint64_t turn_id,
                 std::size_t token_pos,
                 std::vector<std::uint8_t> bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    if (max_turns_ == 0 || bytes.size() > max_ram_bytes_) return false;
    evict_for_locked(turn_id, bytes.size(), nullptr);
    current_ram_bytes_ += bytes.size();
    entries_.push_back(GdnTurnCheckpoint{turn_id, token_pos, std::move(bytes)});
    return true;
  }

  /// Copies a GDN state span into the ring, recycling an evicted/replaced buffer when available.
  bool save_turn_from_span(std::uint64_t turn_id,
                           std::size_t token_pos,
                           const std::uint8_t* data,
                           std::size_t size) {
    std::lock_guard<std::mutex> lock(mu_);
    if (max_turns_ == 0 || size > max_ram_bytes_ || (size > 0 && data == nullptr)) return false;

    std::vector<std::uint8_t> aliased_copy;
    if (size > 0) {
      const auto a = reinterpret_cast<std::uintptr_t>(data);
      for (const auto& e : entries_) {
        const auto b = reinterpret_cast<std::uintptr_t>(e.state_bytes.data());
        if (!e.state_bytes.empty() && a >= b && a < b + e.state_bytes.size()) {
          aliased_copy.assign(data, data + size);
          data = aliased_copy.data();
          break;
        }
      }
    }

    std::vector<std::uint8_t> recycled;
    evict_for_locked(turn_id, size, &recycled);
    if (size > 0) recycled.assign(data, data + size);
    else recycled.clear();
    current_ram_bytes_ += size;
    entries_.push_back(GdnTurnCheckpoint{turn_id, token_pos, std::move(recycled)});
    return true;
  }

  const GdnTurnCheckpoint* find_best_rollback(std::size_t common_prefix_len) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    const GdnTurnCheckpoint* best = nullptr;
    for (const auto& entry : entries_) {
      if (entry.token_pos <= common_prefix_len &&
          (best == nullptr || entry.token_pos >= best->token_pos)) {
        best = &entry;
      }
    }
    return best;
  }

  const GdnTurnCheckpoint* find_by_turn_id(std::uint64_t turn_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& entry : entries_) {
      if (entry.turn_id == turn_id) return &entry;
    }
    return nullptr;
  }

  void clear() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    entries_.clear();
    current_ram_bytes_ = 0;
  }

  std::size_t size() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.size();
  }
  bool empty() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.empty();
  }
  std::size_t current_ram_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return current_ram_bytes_;
  }
  std::size_t max_ram_bytes() const noexcept { return max_ram_bytes_; }
  std::size_t max_turns() const noexcept { return max_turns_; }
  std::size_t evicted_count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return evicted_count_;
  }
  const std::deque<GdnTurnCheckpoint>& entries() const noexcept { return entries_; }

 private:
  void evict_for_locked(std::uint64_t turn_id,
                        std::size_t need_bytes,
                        std::vector<std::uint8_t>* recycled) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->turn_id == turn_id) {
        current_ram_bytes_ -= it->state_bytes.size();
        if (recycled) *recycled = std::move(it->state_bytes);
        entries_.erase(it);
        break;
      }
    }
    while (!entries_.empty() &&
           (entries_.size() >= max_turns_ ||
            need_bytes > max_ram_bytes_ - current_ram_bytes_)) {
      current_ram_bytes_ -= entries_.front().state_bytes.size();
      if (recycled && recycled->capacity() < need_bytes &&
          entries_.front().state_bytes.capacity() > recycled->capacity()) {
        *recycled = std::move(entries_.front().state_bytes);
      }
      entries_.pop_front();
      ++evicted_count_;
    }
  }

  mutable std::mutex mu_;
  std::size_t max_turns_;
  std::size_t max_ram_bytes_;
  std::size_t current_ram_bytes_ = 0;
  std::size_t evicted_count_ = 0;
  std::deque<GdnTurnCheckpoint> entries_;
};

enum class ResumeAction {
  ColdPrefill,
  ResumeLive,
  RollbackAndResume,
  ResetFullPrefill
};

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

/// Computes exact longest common token prefix and enforces strict `RESUME n`.
class StrictResumePlanner {
 public:
  using TokenId = std::int32_t;

  static std::size_t longest_common_prefix(
      const TokenId* cached_tokens, std::size_t cached_len,
      const TokenId* request_tokens, std::size_t request_len) noexcept {
    if (cached_tokens == nullptr || request_tokens == nullptr) return 0;
    const std::size_t limit = std::min(cached_len, request_len);
    std::size_t i = 0;
    while (i < limit && cached_tokens[i] == request_tokens[i]) ++i;
    return i;
  }

  static std::size_t longest_common_prefix(
      const std::vector<TokenId>& cached_tokens,
      const std::vector<TokenId>& request_tokens) noexcept {
    return longest_common_prefix(cached_tokens.data(), cached_tokens.size(),
                                 request_tokens.data(), request_tokens.size());
  }

  static ResumePlan plan(
      const TokenId* cached_tokens, std::size_t cached_len,
      const TokenId* request_tokens, std::size_t request_len,
      const GdnTurnCheckpointRing* checkpoints = nullptr) noexcept {
    ResumePlan result;
    result.cached_len = cached_len;
    result.request_len = request_len;
    result.common_prefix_len = longest_common_prefix(
        cached_tokens, cached_len, request_tokens, request_len);

    if (cached_len == 0) {
      result.action = ResumeAction::ColdPrefill;
      result.tokens_to_prefill = request_len;
      return result;
    }
    if (result.common_prefix_len == cached_len) {
      result.action = ResumeAction::ResumeLive;
      result.resume_token_pos = cached_len;
      result.tokens_to_prefill = request_len - cached_len;
      return result;
    }
    if (checkpoints != nullptr) {
      if (const GdnTurnCheckpoint* ckpt =
              checkpoints->find_best_rollback(result.common_prefix_len)) {
        result.action = ResumeAction::RollbackAndResume;
        result.resume_token_pos = ckpt->token_pos;
        result.tokens_to_prefill = request_len - ckpt->token_pos;
        result.rollback_checkpoint = ckpt;
        return result;
      }
    }
    result.action = ResumeAction::ResetFullPrefill;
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

/// Thread-safe persistent `--serve` session tying together cached tokens and checkpoints.
class MixServeSession {
 public:
  using TokenId = StrictResumePlanner::TokenId;

  explicit MixServeSession(
      std::size_t max_checkpoint_turns = kDefaultCheckpointRingTurns,
      std::size_t max_checkpoint_ram_bytes = kDefaultCheckpointRingRamBytes)
      : checkpoints_(max_checkpoint_turns, max_checkpoint_ram_bytes) {}

  ResumePlan plan_request(const TokenId* request_tokens,
                          std::size_t request_len) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return StrictResumePlanner::plan(cached_tokens_.data(), cached_tokens_.size(),
                                     request_tokens, request_len, &checkpoints_);
  }

  ResumePlan plan_request(const std::vector<TokenId>& request_tokens) const noexcept {
    return plan_request(request_tokens.data(), request_tokens.size());
  }

  void reserve_tokens(std::size_t capacity) {
    std::lock_guard<std::mutex> lock(mu_);
    cached_tokens_.reserve(capacity);
  }

  void append_cached_token(TokenId token) {
    std::lock_guard<std::mutex> lock(mu_);
    cached_tokens_.push_back(token);
  }

  bool commit_turn(std::uint64_t turn_id,
                   std::vector<TokenId> new_cached_tokens,
                   std::vector<std::uint8_t> gdn_state_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t token_pos = new_cached_tokens.size();
    cached_tokens_ = std::move(new_cached_tokens);
    return checkpoints_.save_turn(turn_id, token_pos, std::move(gdn_state_bytes));
  }

  void reset() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    cached_tokens_.clear();
    checkpoints_.clear();
  }

  const std::vector<TokenId>& cached_tokens() const noexcept { return cached_tokens_; }
  const GdnTurnCheckpointRing& checkpoints() const noexcept { return checkpoints_; }
  GdnTurnCheckpointRing& checkpoints() noexcept { return checkpoints_; }

 private:
  mutable std::mutex mu_;
  std::vector<TokenId> cached_tokens_;
  GdnTurnCheckpointRing checkpoints_;
};

struct TensorUploadDesc {
  std::uint64_t tensor_id = 0;
  std::uint32_t layer_index = 0;
  std::size_t size_bytes = 0;
  const std::uint8_t* host_ptr = nullptr;
};

struct PlacedTensor {
  std::uint64_t tensor_id = 0;
  std::uint32_t layer_index = 0;
  std::size_t slab_index = 0;
  std::size_t offset_bytes = 0;
  std::size_t size_bytes = 0;
};

struct CoalescedSlab {
  std::uint32_t layer_index = 0;
  std::size_t total_bytes = 0;
  std::vector<PlacedTensor> tensors;
  std::vector<std::uint8_t> host_slab_buffer;
};

struct CoalesceResult {
  std::vector<CoalescedSlab> slabs;
  std::vector<PlacedTensor> placements;
  std::size_t input_copy_calls = 0;
  std::size_t coalesced_copy_calls = 0;
  std::size_t total_payload_bytes = 0;
  std::size_t total_slab_bytes = 0;
  double reduction_factor = 0.0;
};

/// Groups per-tensor startup uploads by layer index into contiguous aligned slabs.
class StartupSlabCoalescer {
 public:
  explicit StartupSlabCoalescer(
      std::uint32_t max_layers = kDefaultMaxLayers,
      std::size_t alignment_bytes = kDefaultSlabAlignment)
      : max_layers_(max_layers), alignment_bytes_(alignment_bytes) {
    if (max_layers_ == 0) throw std::invalid_argument("max_layers must be > 0");
    if (alignment_bytes_ == 0 || (alignment_bytes_ & (alignment_bytes_ - 1)) != 0) {
      throw std::invalid_argument("alignment_bytes must be a power of two");
    }
  }

  CoalesceResult coalesce(const std::vector<TensorUploadDesc>& uploads,
                          bool pack_buffers = false) const {
    if (uploads.empty()) return CoalesceResult{};
    std::vector<std::size_t> layer_counts(max_layers_, 0);
    for (const auto& u : uploads) {
      if (u.layer_index >= max_layers_) throw std::out_of_range("tensor layer_index exceeds max_layers");
      ++layer_counts[u.layer_index];
    }

    std::vector<std::size_t> layer_offsets(static_cast<std::size_t>(max_layers_) + 1u, 0);
    std::size_t non_empty_layers = 0;
    for (std::uint32_t layer = 0; layer < max_layers_; ++layer) {
      layer_offsets[layer + 1u] = layer_offsets[layer] + layer_counts[layer];
      if (layer_counts[layer] > 0) ++non_empty_layers;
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
    constexpr auto kMaxSz = std::numeric_limits<std::size_t>::max();

    for (std::uint32_t layer = 0; layer < max_layers_; ++layer) {
      const std::size_t begin_idx = layer_offsets[layer];
      const std::size_t end_idx = layer_offsets[layer + 1u];
      const std::size_t layer_n = end_idx - begin_idx;
      if (layer_n == 0) continue;

      const std::size_t slab_idx = result.slabs.size();
      CoalescedSlab slab;
      slab.layer_index = layer;
      slab.tensors.reserve(layer_n);

      std::size_t cursor = 0;
      for (std::size_t p = begin_idx; p < end_idx; ++p) {
        const std::size_t upload_idx = flat_indices[p];
        const TensorUploadDesc& desc = uploads[upload_idx];
        const std::size_t aligned_offset = align_up(cursor, alignment_bytes_);
        if (desc.size_bytes > kMaxSz - aligned_offset) throw std::overflow_error("slab cursor overflow");
        if (desc.size_bytes > kMaxSz - result.total_payload_bytes) {
          throw std::overflow_error("total_payload_bytes overflow");
        }
        const PlacedTensor placed{desc.tensor_id, layer, slab_idx, aligned_offset, desc.size_bytes};
        slab.tensors.push_back(placed);
        result.placements[upload_idx] = placed;
        result.total_payload_bytes += desc.size_bytes;
        cursor = aligned_offset + desc.size_bytes;
      }

      slab.total_bytes = align_up(cursor, alignment_bytes_);
      if (slab.total_bytes > kMaxSz - result.total_slab_bytes) {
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
  static std::size_t align_up(std::size_t value, std::size_t alignment) {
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

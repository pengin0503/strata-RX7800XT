#pragma once

#include "mix_vram_guard.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::mix {

inline constexpr std::size_t kMiB = 1024ULL * 1024ULL;
inline constexpr std::size_t kDefaultGdnLayers = 30;
inline constexpr std::size_t kDefaultGdnTurnBytes = 64382566ULL;  // floor(61.4 MiB)
inline constexpr std::size_t kDefaultCheckpointRingTurns = 10;
inline constexpr std::size_t kDefaultCheckpointRingRamBytes = 614ULL * kMiB;
inline constexpr std::uint32_t kDefaultMaxLayers = 40;
inline constexpr std::size_t kDefaultSlabAlignment = 256;

namespace serve_detail {

inline unsigned ctz32(unsigned mask) noexcept {
#if defined(_MSC_VER)
  unsigned long idx = 0;
  _BitScanForward(&idx, mask);
  return static_cast<unsigned>(idx);
#else
  return static_cast<unsigned>(__builtin_ctz(mask));
#endif
}

}  // namespace serve_detail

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
      const auto a_end = (size <= std::numeric_limits<std::uintptr_t>::max() - a)
                             ? (a + size)
                             : std::numeric_limits<std::uintptr_t>::max();
      for (const auto& e : entries_) {
        if (e.state_bytes.empty()) continue;
        const auto b = reinterpret_cast<std::uintptr_t>(e.state_bytes.data());
        const auto b_sz = e.state_bytes.size();
        const auto b_end = (b_sz <= std::numeric_limits<std::uintptr_t>::max() - b)
                               ? (b + b_sz)
                               : std::numeric_limits<std::uintptr_t>::max();
        if (a < b_end && b < a_end) {
          aliased_copy.resize(size);
          std::memcpy(aliased_copy.data(), data, size);
          data = aliased_copy.data();
          break;
        }
      }
    }

    std::vector<std::uint8_t> recycled;
    evict_for_locked(turn_id, size, &recycled);
    if (size > 0) {
      recycled.resize(size);
      std::memcpy(recycled.data(), data, size);
    } else {
      recycled.clear();
    }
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
#if defined(__AVX512F__)
    for (; i + 16 <= limit; i += 16) {
      const __m512i a = _mm512_loadu_si512(reinterpret_cast<const void*>(cached_tokens + i));
      const __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(request_tokens + i));
      const unsigned diff = static_cast<unsigned>(_mm512_cmpneq_epi32_mask(a, b));
      if (diff != 0u) return i + serve_detail::ctz32(diff);
    }
#elif defined(__AVX2__)
    for (; i + 8 <= limit; i += 8) {
      const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cached_tokens + i));
      const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(request_tokens + i));
      const unsigned eq_mask = static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi32(a, b)));
      if (eq_mask != 0xFFFFFFFFu) {
        return i + (serve_detail::ctz32(~eq_mask) >> 2);
      }
    }
#endif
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
    if (cached_tokens == nullptr) cached_len = 0;
    if (request_tokens == nullptr) request_len = 0;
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

/// Pre-reserved reusable token/protocol/JSON/SSE scratch buffers for zero-reallocation serving loops.
class ServeBufferPool {
 public:
  explicit ServeBufferPool(std::size_t initial_token_cap = 4096,
                           std::size_t initial_line_cap = 4096) {
    token_ids_.reserve(initial_token_cap);
    line_buf_.reserve(initial_line_cap);
  }

  /// Parses comma-separated base-10 non-negative token IDs (< max_vocab_id) into reusable `token_ids_`.
  bool parse_csv_token_ids(std::string_view csv, std::int32_t max_vocab_id = 248320) {
    token_ids_.clear();
    if (csv.empty() || max_vocab_id <= 0) return false;
    const std::size_t est_tokens =
        1u + static_cast<std::size_t>(std::count(csv.begin(), csv.end(), ','));
    if (token_ids_.capacity() < est_tokens) token_ids_.reserve(est_tokens);
    std::size_t pos = 0;
    const std::size_t n = csv.size();
    while (pos < n) {
      const std::size_t comma = csv.find(',', pos);
      const std::size_t end = (comma == std::string_view::npos) ? n : comma;
      if (end > pos) {
        std::int32_t val = 0;
        const char* first = csv.data() + pos;
        const char* last = csv.data() + end;
        const auto [ptr, ec] = std::from_chars(first, last, val, 10);
        if (ec != std::errc{} || ptr != last || val < 0 || val >= max_vocab_id) {
          token_ids_.clear();
          return false;
        }
        token_ids_.push_back(val);
      }
      if (comma == std::string_view::npos) break;
      pos = comma + 1;
    }
    return !token_ids_.empty();
  }

  /// Formats a single `"T <token_id>\n"` protocol line into reusable `line_buf_`.
  std::string_view format_token_line(std::int32_t token_id) {
    line_buf_.clear();
    append_token_line(token_id);
    return line_buf_;
  }

  /// Appends `"T <token_id>\n"` to `line_buf_` (for batching accepted speculative tokens).
  void append_token_line(std::int32_t token_id) {
    line_buf_.append("T ", 2);
    append_i32(line_buf_, token_id);
    line_buf_.push_back('\n');
  }

  /// Appends a batch of `"T <token_id>\n"` lines with a single upfront reserve.
  void append_token_lines(const std::int32_t* tokens, std::size_t count) {
    if (tokens == nullptr || count == 0) return;
    if (count <= (std::numeric_limits<std::size_t>::max() - line_buf_.size()) / 12u) {
      const std::size_t need = line_buf_.size() + count * 12u;
      if (line_buf_.capacity() < need) line_buf_.reserve(need);
    }
    for (std::size_t i = 0; i < count; ++i) {
      append_token_line(tokens[i]);
    }
  }

  /// Formats an SSE JSON data frame into reusable `line_buf_` with zero intermediate allocations.
  std::string_view format_sse_token_json(std::int32_t token_id,
                                         std::string_view text_piece,
                                         bool finished = false,
                                         std::string_view finish_reason = {}) {
    line_buf_.clear();
    const std::size_t extra = text_piece.size() + (finished ? finish_reason.size() : 0u);
    if (extra <= std::numeric_limits<std::size_t>::max() - 80u) {
      const std::size_t need = 80u + extra;
      if (line_buf_.capacity() < need) line_buf_.reserve(need);
    }
    line_buf_.append("data: {\"token_id\":");
    append_i32(line_buf_, token_id);
    line_buf_.append(",\"text\":\"");
    append_json_escaped(line_buf_, text_piece);
    line_buf_.append("\",\"finished\":");
    line_buf_.append(finished ? "true" : "false");
    if (finished && !finish_reason.empty()) {
      line_buf_.append(",\"finish_reason\":\"");
      append_json_escaped(line_buf_, finish_reason);
      line_buf_.push_back('"');
    }
    line_buf_.append("}\n\n");
    return line_buf_;
  }

  static void append_i32(std::string& dst, std::int32_t val) {
    char tmp[16];
    const auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), val, 10);
    if (ec == std::errc{}) {
      dst.append(tmp, static_cast<std::size_t>(ptr - tmp));
    }
  }

  static void append_json_escaped(std::string& dst, std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    if (!s.empty() && s.size() <= std::numeric_limits<std::size_t>::max() - dst.size()) {
      const std::size_t min_cap = dst.size() + s.size();
      if (dst.capacity() < min_cap) dst.reserve(min_cap);
    }
    std::size_t span_start = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
      const unsigned char c = static_cast<unsigned char>(s[i]);
      if (c >= 0x20u && c != '"' && c != '\\') continue;
      if (i > span_start) {
        dst.append(s.data() + span_start, i - span_start);
      }
      switch (c) {
        case '"':  dst.append("\\\"", 2); break;
        case '\\': dst.append("\\\\", 2); break;
        case '\b': dst.append("\\b", 2);  break;
        case '\f': dst.append("\\f", 2);  break;
        case '\n': dst.append("\\n", 2);  break;
        case '\r': dst.append("\\r", 2);  break;
        case '\t': dst.append("\\t", 2);  break;
        default: {
          char ubuf[6] = {'\\', 'u', '0', '0', kHex[(c >> 4) & 0xFu], kHex[c & 0xFu]};
          dst.append(ubuf, 6);
          break;
        }
      }
      span_start = i + 1;
    }
    if (span_start < s.size()) {
      dst.append(s.data() + span_start, s.size() - span_start);
    }
  }

  void clear_line() noexcept { line_buf_.clear(); }
  std::vector<std::int32_t>& token_ids() noexcept { return token_ids_; }
  const std::vector<std::int32_t>& token_ids() const noexcept { return token_ids_; }
  std::string& line_buf() noexcept { return line_buf_; }
  const std::string& line_buf() const noexcept { return line_buf_; }

 private:
  std::vector<std::int32_t> token_ids_;
  std::string line_buf_;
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

  void append_cached_tokens(const TokenId* tokens, std::size_t count) {
    if (tokens == nullptr || count == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (count > cached_tokens_.max_size() - cached_tokens_.size()) {
      throw std::length_error("cached_tokens_ capacity overflow");
    }
    const std::size_t need = cached_tokens_.size() + count;
    if (cached_tokens_.capacity() < need) cached_tokens_.reserve(need);
    cached_tokens_.insert(cached_tokens_.end(), tokens, tokens + count);
  }

  bool commit_turn(std::uint64_t turn_id,
                   std::vector<TokenId> new_cached_tokens,
                   std::vector<std::uint8_t> gdn_state_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t token_pos = new_cached_tokens.size();
    cached_tokens_ = std::move(new_cached_tokens);
    return checkpoints_.save_turn(turn_id, token_pos, std::move(gdn_state_bytes));
  }

  /// Reuses `cached_tokens_` capacity and checkpoint ring buffer without per-turn vector allocs.
  bool commit_turn_from_span(std::uint64_t turn_id,
                             const TokenId* new_tokens,
                             std::size_t new_token_len,
                             const std::uint8_t* gdn_state_data,
                             std::size_t gdn_state_size) {
    if (new_token_len > 0 && new_tokens == nullptr) return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (new_token_len > 0) {
      const auto* cur_data = cached_tokens_.data();
      const std::size_t cur_size = cached_tokens_.size();
      const auto src_addr = reinterpret_cast<std::uintptr_t>(new_tokens);
      const auto cur_addr = reinterpret_cast<std::uintptr_t>(cur_data);
      const std::size_t cur_bytes = cur_size * sizeof(TokenId);
      const bool aliases_inside =
          (cur_data != nullptr && cur_size > 0 &&
           src_addr >= cur_addr && src_addr < cur_addr + cur_bytes);
      if (aliases_inside) {
        if (new_tokens != cur_data) {
          std::memmove(cached_tokens_.data(), new_tokens, new_token_len * sizeof(TokenId));
        }
        cached_tokens_.resize(new_token_len);
      } else {
        cached_tokens_.resize(new_token_len);
        std::memcpy(cached_tokens_.data(), new_tokens, new_token_len * sizeof(TokenId));
      }
    } else {
      cached_tokens_.clear();
    }
    return checkpoints_.save_turn_from_span(
        turn_id, cached_tokens_.size(), gdn_state_data, gdn_state_size);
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
    static constexpr std::size_t kStackLayers = 64u;
    std::array<std::size_t, kStackLayers> counts_stack{};
    std::array<std::size_t, kStackLayers + 1u> offsets_stack{};
    std::array<std::size_t, kStackLayers> write_stack{};
    std::vector<std::size_t> counts_heap;
    std::vector<std::size_t> offsets_heap;
    std::vector<std::size_t> write_heap;
    std::size_t* layer_counts = counts_stack.data();
    std::size_t* layer_offsets = offsets_stack.data();
    std::size_t* write_pos = write_stack.data();
    if (max_layers_ > kStackLayers) {
      counts_heap.assign(max_layers_, 0u);
      offsets_heap.assign(static_cast<std::size_t>(max_layers_) + 1u, 0u);
      write_heap.resize(max_layers_);
      layer_counts = counts_heap.data();
      layer_offsets = offsets_heap.data();
      write_pos = write_heap.data();
    }

    for (const auto& u : uploads) {
      if (u.layer_index >= max_layers_) throw std::out_of_range("tensor layer_index exceeds max_layers");
      ++layer_counts[u.layer_index];
    }

    std::size_t non_empty_layers = 0;
    for (std::uint32_t layer = 0; layer < max_layers_; ++layer) {
      layer_offsets[layer + 1u] = layer_offsets[layer] + layer_counts[layer];
      write_pos[layer] = layer_offsets[layer];
      if (layer_counts[layer] > 0) ++non_empty_layers;
    }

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


/// Thread-safe LRU tracker for cumulative resident KV tokens across active and
/// prefix-cached sessions on 16 GiB RX 7800 XT serving. Prevents stale deep
/// sessions from accumulating past the 16 GiB cap and wedging new prompts.
class ServeCumulativeKvLedger {
 public:
  explicit ServeCumulativeKvLedger(
      std::uint64_t cap_tokens = kQwen4ProdContextCapTokens) noexcept
      : guard_{cap_tokens} {}

  /// Records or updates `session_id` with `resident_tokens`, proactively
  /// evicting the stalest other sessions until cumulative resident tokens fit
  /// within `cap_tokens`. Returns evicted session IDs in eviction order.
  std::vector<std::uint64_t> admit_or_update(
      std::uint64_t session_id, std::uint64_t resident_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::uint64_t> evicted;

    // Remove existing entry for session_id first (if any) so we recompute cleanly.
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->session_id == session_id) {
        total_tokens_ -= it->tokens;
        entries_.erase(it);
        break;
      }
    }

    const std::uint64_t deficit = guard_.deficit_for(total_tokens_, resident_tokens);
    std::uint64_t freed = 0;
    while (freed < deficit && !entries_.empty()) {
      const auto oldest = entries_.front();
      entries_.erase(entries_.begin());
      total_tokens_ -= oldest.tokens;
      freed += oldest.tokens;
      evicted.push_back(oldest.session_id);
      ++evicted_sessions_;
    }

    if (resident_tokens > 0) {
      entries_.push_back(Entry{session_id, resident_tokens});
      total_tokens_ += resident_tokens;
    }
    return evicted;
  }

  void remove(std::uint64_t session_id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->session_id == session_id) {
        total_tokens_ -= it->tokens;
        entries_.erase(it);
        break;
      }
    }
  }

  std::uint64_t total_resident_tokens() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_tokens_;
  }

  std::size_t session_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
  }

  std::size_t evicted_sessions() const {
    std::lock_guard<std::mutex> lk(mu_);
    return evicted_sessions_;
  }

  std::uint64_t cap_tokens() const noexcept {
    return guard_.max_cumulative_resident_tokens;
  }

 private:
  struct Entry {
    std::uint64_t session_id = 0;
    std::uint64_t tokens = 0;
  };

  CumulativeKvSessionGuard guard_;
  mutable std::mutex mu_;
  std::vector<Entry> entries_;
  std::uint64_t total_tokens_ = 0;
  std::size_t evicted_sessions_ = 0;
};

}  // namespace strata::mix

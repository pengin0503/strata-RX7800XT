#pragma once

#include "glimmer_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer::paged_attn {

// ============================================================================
// Meta Muse Glimmer 1.5 30B Global NoPE PagedAttention v2 Constants
// ============================================================================
inline constexpr uint32_t kNumGlobalLayers = GlimmerConfig::kNumGlobalLayers;  // 13
inline constexpr uint32_t kPageTokens = 64;
inline constexpr uint32_t kDefaultMaxPages = 2048;
inline constexpr uint32_t kHeadDim = GlimmerConfig::kHeadDim;                  // 128
inline constexpr uint32_t kNumQHeads = GlimmerConfig::kNumQHeads;              // 32
inline constexpr uint32_t kNumKvHeads = GlimmerConfig::kNumKvHeads;            // 2
inline constexpr uint32_t kGqaGroupSize = GlimmerConfig::kGqaGroupSize;        // 16
inline constexpr float kDefaultAttnScale = GlimmerConfig::kAttnScale;          // 3.87 / sqrt(128)
inline constexpr uint32_t kInvalidPageId = std::numeric_limits<uint32_t>::max();

static_assert(kNumGlobalLayers == 13);
static_assert(kPageTokens == 64);
static_assert(kDefaultMaxPages == 2048);
static_assert(kHeadDim == 128);
static_assert(kNumQHeads == 32);
static_assert(kNumKvHeads == 2);
static_assert(kGqaGroupSize == 16);

[[nodiscard]] constexpr uint32_t pages_for_tokens(uint32_t num_tokens,
                                                  uint32_t page_tokens = kPageTokens) noexcept {
  if (num_tokens == 0 || page_tokens == 0) {
    return 0;
  }
  return (num_tokens - 1U) / page_tokens + 1U;
}

[[nodiscard]] inline float stable_sigmoid(float x) noexcept {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

// ============================================================================
// PagedKvBlockTable: Physical Block-Table Manager with CoW Sequence Forking
//   - Manages physical page pool [0, max_pages)
//   - Per-page reference counts for zero-copy prefix sharing across forks
//   - Allocates new pages strictly on page_tokens (64) boundaries
//   - Copy-on-Write when appending to a shared tail page (ref_count > 1)
//   - Strict conservation invariant: used_pages() + free_pages() == max_pages()
// ============================================================================
class PagedKvBlockTable {
 public:
  explicit PagedKvBlockTable(uint32_t max_pages = kDefaultMaxPages,
                             uint32_t page_tokens = kPageTokens)
      : max_pages_(max_pages),
        page_tokens_(page_tokens),
        ref_counts_(max_pages, 0U),
        free_list_() {
    free_list_.reserve(max_pages);
    // Push in descending order so initial allocations yield 0, 1, 2, ...
    for (uint32_t i = max_pages; i > 0; --i) {
      free_list_.push_back(i - 1U);
    }
  }

  [[nodiscard]] bool valid_config(std::string* err = nullptr) const noexcept {
    if (max_pages_ == 0 || page_tokens_ == 0) {
      if (err) {
        *err = "PagedKvBlockTable: max_pages and page_tokens must be positive";
      }
      return false;
    }
    return true;
  }

  [[nodiscard]] uint32_t max_pages() const noexcept { return max_pages_; }
  [[nodiscard]] uint32_t page_tokens() const noexcept { return page_tokens_; }
  [[nodiscard]] uint32_t used_pages() const noexcept { return used_pages_; }
  [[nodiscard]] uint32_t free_pages() const noexcept {
    return static_cast<uint32_t>(free_list_.size());
  }
  [[nodiscard]] size_t num_sequences() const noexcept { return sequences_.size(); }

  [[nodiscard]] bool has_sequence(uint64_t seq_id) const noexcept {
    return sequences_.find(seq_id) != sequences_.end();
  }

  [[nodiscard]] uint32_t seq_len(uint64_t seq_id) const noexcept {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
      return 0;
    }
    return it->second.seq_len;
  }

  [[nodiscard]] std::span<const uint32_t> block_table(uint64_t seq_id) const noexcept {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
      return {};
    }
    return std::span<const uint32_t>(it->second.pages);
  }

  [[nodiscard]] uint32_t ref_count(uint32_t phys_page) const noexcept {
    if (phys_page >= max_pages_) {
      return 0;
    }
    return ref_counts_[phys_page];
  }

  // Allocates a new sequence with optional initial_tokens capacity.
  // Allocates ceil(initial_tokens / page_tokens) distinct physical pages (ref_count = 1).
  bool allocate_seq(uint64_t seq_id, uint32_t initial_tokens = 0, std::string* err = nullptr) {
    if (!valid_config(err)) {
      return false;
    }
    if (sequences_.find(seq_id) != sequences_.end()) {
      if (err) {
        *err = "allocate_seq: sequence already exists";
      }
      return false;
    }
    const uint32_t needed_pages = pages_for_tokens(initial_tokens, page_tokens_);
    if (needed_pages > free_pages()) {
      if (err) {
        *err = "allocate_seq: insufficient free physical pages";
      }
      return false;
    }

    SeqState state;
    state.seq_len = initial_tokens;
    state.pages.reserve(needed_pages);
    for (uint32_t i = 0; i < needed_pages; ++i) {
      const uint32_t phys = pop_free_page_unchecked();
      state.pages.push_back(phys);
    }
    sequences_.emplace(seq_id, std::move(state));
    return true;
  }

  // Appends a single token slot to seq_id.
  // - If seq_len % page_tokens == 0, allocates a new physical page.
  // - Else if the tail page has ref_count > 1, performs Copy-on-Write by allocating
  //   a new physical page, decrementing the shared page's ref_count, replacing the
  //   sequence's tail page mapping, and invoking copy_fn(src_phys_page, dst_phys_page).
  // - Otherwise writes in place to the tail page.
  template <typename CopyPageFn>
  bool append_token_with_copy(uint64_t seq_id,
                              CopyPageFn&& copy_fn,
                              uint32_t* out_phys_page = nullptr,
                              uint32_t* out_slot_offset = nullptr,
                              bool* out_did_cow = nullptr,
                              uint32_t* out_cow_src_page = nullptr,
                              std::string* err = nullptr) {
    if (!valid_config(err)) {
      return false;
    }
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
      if (err) {
        *err = "append_token: sequence not found";
      }
      return false;
    }
    SeqState& state = it->second;
    if (state.seq_len == std::numeric_limits<uint32_t>::max()) {
      if (err) {
        *err = "append_token: sequence length overflow";
      }
      return false;
    }

    const uint32_t slot = state.seq_len % page_tokens_;
    uint32_t target_page = kInvalidPageId;
    bool did_cow = false;
    uint32_t cow_src = kInvalidPageId;

    if (slot == 0) {
      // Crossed a page_tokens boundary: allocate a fresh physical page.
      if (free_list_.empty()) {
        if (err) {
          *err = "append_token: out of free physical pages at boundary";
        }
        return false;
      }
      target_page = pop_free_page_unchecked();
      state.pages.push_back(target_page);
    } else {
      if (state.pages.empty()) {
        if (err) {
          *err = "append_token: corrupted sequence block table (empty for non-zero slot)";
        }
        return false;
      }
      const uint32_t tail_page = state.pages.back();
      if (tail_page >= max_pages_ || ref_counts_[tail_page] == 0) {
        if (err) {
          *err = "append_token: corrupted tail physical page metadata";
        }
        return false;
      }
      if (ref_counts_[tail_page] > 1U) {
        // Copy-on-Write isolation: do not mutate the shared physical page.
        if (free_list_.empty()) {
          if (err) {
            *err = "append_token: out of free physical pages during CoW";
          }
          return false;
        }
        const uint32_t new_page = pop_free_page_unchecked();
        // Copy existing page contents from shared src to private dst.
        try {
          copy_fn(tail_page, new_page);
        } catch (...) {
          ref_counts_[new_page] = 0U;
          --used_pages_;
          free_list_.push_back(new_page);
          throw;
        }
        --ref_counts_[tail_page];
        state.pages.back() = new_page;
        target_page = new_page;
        did_cow = true;
        cow_src = tail_page;
      } else {
        target_page = tail_page;
      }
    }

    ++state.seq_len;
    if (out_phys_page) *out_phys_page = target_page;
    if (out_slot_offset) *out_slot_offset = slot;
    if (out_did_cow) *out_did_cow = did_cow;
    if (out_cow_src_page) *out_cow_src_page = cow_src;
    return true;
  }

  // Metadata-only overload (no page-copy callback).
  bool append_token(uint64_t seq_id,
                    uint32_t* out_phys_page = nullptr,
                    uint32_t* out_slot_offset = nullptr,
                    bool* out_did_cow = nullptr,
                    uint32_t* out_cow_src_page = nullptr,
                    std::string* err = nullptr) {
    return append_token_with_copy(
        seq_id, [](uint32_t, uint32_t) noexcept {}, out_phys_page, out_slot_offset, out_did_cow,
        out_cow_src_page, err);
  }

  // Zero-copy Copy-on-Write fork: dst_seq shares all physical pages of src_seq
  // with incremented reference counts and allocates zero new physical pages.
  bool fork_sequence(uint64_t src_seq, uint64_t dst_seq, std::string* err = nullptr) {
    if (!valid_config(err)) {
      return false;
    }
    const auto src_it = sequences_.find(src_seq);
    if (src_it == sequences_.end()) {
      if (err) {
        *err = "fork_sequence: source sequence not found";
      }
      return false;
    }
    if (sequences_.find(dst_seq) != sequences_.end()) {
      if (err) {
        *err = "fork_sequence: destination sequence already exists";
      }
      return false;
    }
    const SeqState& src_state = src_it->second;
    for (uint32_t phys : src_state.pages) {
      if (phys >= max_pages_ || ref_counts_[phys] == 0) {
        if (err) {
          *err = "fork_sequence: corrupted source physical page metadata";
        }
        return false;
      }
      if (ref_counts_[phys] == std::numeric_limits<uint32_t>::max()) {
        if (err) {
          *err = "fork_sequence: ref_count overflow";
        }
        return false;
      }
    }

    SeqState dst_state;
    dst_state.seq_len = src_state.seq_len;
    dst_state.pages = src_state.pages;
    for (uint32_t phys : dst_state.pages) {
      ++ref_counts_[phys];
    }
    sequences_.emplace(dst_seq, std::move(dst_state));
    return true;
  }

  // Frees a sequence, decrementing ref_counts and returning pages with ref_count == 0
  // back to the free list. Strictly preserves used_pages() + free_pages() == max_pages().
  bool free_sequence(uint64_t seq_id, std::string* err = nullptr) {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
      if (err) {
        *err = "free_sequence: sequence not found";
      }
      return false;
    }
    // Wave s11p54: pre-validate all physical pages before mutating ref_counts_ so
    // free_sequence is atomic on corruption (never leaves partial decrements).
    for (uint32_t phys : it->second.pages) {
      if (phys >= max_pages_ || ref_counts_[phys] == 0) {
        if (err) {
          *err = "free_sequence: corrupted physical page ref_count";
        }
        return false;
      }
    }
    for (uint32_t phys : it->second.pages) {
      --ref_counts_[phys];
      if (ref_counts_[phys] == 0) {
        --used_pages_;
        free_list_.push_back(phys);
      }
    }
    sequences_.erase(it);
    return true;
  }

  // Audits all internal invariants:
  //   1. used_pages() + free_pages() == max_pages()
  //   2. Every free_list entry is unique, in bounds, and has ref_count == 0
  //   3. ref_counts match exact reference counts across all active sequences
  //   4. Each sequence has block_table.size() == ceil(seq_len / page_tokens)
  [[nodiscard]] bool check_invariants(std::string* err = nullptr) const {
    if (used_pages_ + free_list_.size() != max_pages_) {
      if (err) {
        *err = "invariant failed: used_pages + free_pages != max_pages";
      }
      return false;
    }
    std::vector<uint8_t> is_free(max_pages_, 0U);
    for (uint32_t phys : free_list_) {
      if (phys >= max_pages_) {
        if (err) {
          *err = "invariant failed: free_list contains out-of-range page";
        }
        return false;
      }
      if (is_free[phys] != 0U) {
        if (err) {
          *err = "invariant failed: duplicate page in free_list";
        }
        return false;
      }
      if (ref_counts_[phys] != 0U) {
        if (err) {
          *err = "invariant failed: free_list page has non-zero ref_count";
        }
        return false;
      }
      is_free[phys] = 1U;
    }

    std::vector<uint32_t> computed_refs(max_pages_, 0U);
    for (const auto& [seq_id, state] : sequences_) {
      (void)seq_id;
      const uint32_t expected_pages = pages_for_tokens(state.seq_len, page_tokens_);
      if (state.pages.size() != expected_pages) {
        if (err) {
          *err = "invariant failed: sequence page count does not match seq_len";
        }
        return false;
      }
      for (uint32_t phys : state.pages) {
        if (phys >= max_pages_) {
          if (err) {
            *err = "invariant failed: sequence block_table contains out-of-range page";
          }
          return false;
        }
        ++computed_refs[phys];
      }
    }

    uint32_t counted_used = 0;
    for (uint32_t p = 0; p < max_pages_; ++p) {
      if (computed_refs[p] != ref_counts_[p]) {
        if (err) {
          *err = "invariant failed: ref_count mismatch";
        }
        return false;
      }
      if (ref_counts_[p] > 0U) {
        if (is_free[p] != 0U) {
          if (err) {
            *err = "invariant failed: referenced page is also in free_list";
          }
          return false;
        }
        ++counted_used;
      } else if (is_free[p] == 0U) {
        if (err) {
          *err = "invariant failed: zero-ref page missing from free_list";
        }
        return false;
      }
    }
    if (counted_used != used_pages_) {
      if (err) {
        *err = "invariant failed: used_pages count mismatch";
      }
      return false;
    }
    return true;
  }

 private:
  struct SeqState {
    uint32_t seq_len = 0;
    std::vector<uint32_t> pages;
  };

  [[nodiscard]] uint32_t pop_free_page_unchecked() noexcept {
    const uint32_t phys = free_list_.back();
    free_list_.pop_back();
    ref_counts_[phys] = 1U;
    ++used_pages_;
    return phys;
  }

  uint32_t max_pages_ = 0;
  uint32_t page_tokens_ = kPageTokens;
  uint32_t used_pages_ = 0;
  std::vector<uint32_t> ref_counts_;
  std::vector<uint32_t> free_list_;
  std::unordered_map<uint64_t, SeqState> sequences_;
};

// ============================================================================
// PagedKvPoolF32: Single-layer FP32 Physical KV Pool Helper
//   Layout: [max_pages, num_kv_heads, page_tokens, head_dim]
// ============================================================================
struct PagedKvPoolF32 {
  uint32_t max_pages = kDefaultMaxPages;
  uint32_t num_kv_heads = kNumKvHeads;
  uint32_t page_tokens = kPageTokens;
  uint32_t head_dim = kHeadDim;
  std::vector<float> k_data;
  std::vector<float> v_data;

  PagedKvPoolF32() = default;

  PagedKvPoolF32(uint32_t max_pages_,
                 uint32_t num_kv_heads_ = kNumKvHeads,
                 uint32_t page_tokens_ = kPageTokens,
                 uint32_t head_dim_ = kHeadDim)
      : max_pages(max_pages_),
        num_kv_heads(num_kv_heads_),
        page_tokens(page_tokens_),
        head_dim(head_dim_) {
    const size_t total = static_cast<size_t>(max_pages) * num_kv_heads * page_tokens * head_dim;
    k_data.assign(total, 0.0f);
    v_data.assign(total, 0.0f);
  }

  [[nodiscard]] size_t page_elems() const noexcept {
    return static_cast<size_t>(num_kv_heads) * page_tokens * head_dim;
  }

  [[nodiscard]] size_t offset(uint32_t phys_page, uint32_t kv_head, uint32_t slot) const noexcept {
    return ((static_cast<size_t>(phys_page) * num_kv_heads + kv_head) * page_tokens + slot) *
           head_dim;
  }

  bool write_token(uint32_t phys_page,
                   uint32_t slot,
                   const float* k_vec,
                   const float* v_vec,
                   std::string* err = nullptr) {
    if (!k_vec || !v_vec) {
      if (err) *err = "write_token: null k_vec or v_vec";
      return false;
    }
    if (phys_page >= max_pages || slot >= page_tokens) {
      if (err) *err = "write_token: physical page or slot out of bounds";
      return false;
    }
    for (uint32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
      const size_t dst_off = offset(phys_page, kvh, slot);
      const size_t src_off = static_cast<size_t>(kvh) * head_dim;
      std::memcpy(k_data.data() + dst_off, k_vec + src_off, head_dim * sizeof(float));
      std::memcpy(v_data.data() + dst_off, v_vec + src_off, head_dim * sizeof(float));
    }
    return true;
  }

  void copy_page(uint32_t src_phys_page, uint32_t dst_phys_page) noexcept {
    if (src_phys_page >= max_pages || dst_phys_page >= max_pages ||
        src_phys_page == dst_phys_page) {
      return;
    }
    const size_t elems = page_elems();
    const size_t bytes = elems * sizeof(float);
    const size_t src_off = static_cast<size_t>(src_phys_page) * elems;
    const size_t dst_off = static_cast<size_t>(dst_phys_page) * elems;
    std::memcpy(k_data.data() + dst_off, k_data.data() + src_off, bytes);
    std::memcpy(v_data.data() + dst_off, v_data.data() + src_off, bytes);
  }
};

// ============================================================================
// PagedAttention v2 Online-Softmax GQA-16:1 Decode Reference Kernel (FP32)
//   - Reads K/V from non-contiguous physical pages via block_table
//   - Physical pool layout: [max_pages, num_kv_heads, page_tokens, head_dim]
//   - Fuses per-element sigmoid(attn_gate) when attn_gate != nullptr
//   - Strict NaN/Inf and bounds guards on all inputs and intermediates
// ============================================================================
[[nodiscard]] inline bool paged_attn_decode_gqa16_f32(
    const float* q,                        // [num_q_heads, head_dim]
    const float* k_pool,                   // [max_pages, num_kv_heads, page_tokens, head_dim]
    const float* v_pool,                   // [max_pages, num_kv_heads, page_tokens, head_dim]
    std::span<const uint32_t> block_table, // >= ceil(seq_len / page_tokens)
    uint32_t seq_len,
    uint32_t max_pages,
    const float* attn_gate,                // [num_q_heads, head_dim] or nullptr (ungated)
    float* out,                            // [num_q_heads, head_dim]
    float attn_scale = kDefaultAttnScale,
    uint32_t page_tokens = kPageTokens,
    uint32_t num_q_heads = kNumQHeads,
    uint32_t num_kv_heads = kNumKvHeads,
    uint32_t head_dim = kHeadDim,
    std::string* err = nullptr) {
  if (!q || !k_pool || !v_pool || !out) {
    if (err) *err = "paged_attn_decode_gqa16_f32: null pointer argument";
    return false;
  }
  if (seq_len == 0) {
    if (err) *err = "paged_attn_decode_gqa16_f32: seq_len must be positive";
    return false;
  }
  if (max_pages == 0 || page_tokens == 0 || num_q_heads == 0 || num_kv_heads == 0 ||
      head_dim == 0) {
    if (err) *err = "paged_attn_decode_gqa16_f32: dimensions must be positive";
    return false;
  }
  if ((num_q_heads % num_kv_heads) != 0) {
    if (err) *err = "paged_attn_decode_gqa16_f32: num_q_heads must be multiple of num_kv_heads";
    return false;
  }
  if (!std::isfinite(attn_scale) || attn_scale <= 0.0f) {
    if (err) *err = "paged_attn_decode_gqa16_f32: attn_scale must be finite and positive";
    return false;
  }

  const uint32_t num_pages = pages_for_tokens(seq_len, page_tokens);
  if (block_table.size() < num_pages) {
    if (err) *err = "paged_attn_decode_gqa16_f32: block_table shorter than required pages";
    return false;
  }
  for (uint32_t lp = 0; lp < num_pages; ++lp) {
    if (block_table[lp] >= max_pages) {
      if (err) *err = "paged_attn_decode_gqa16_f32: physical page ID out of bounds";
      return false;
    }
  }

  const uint32_t gqa_group_size = num_q_heads / num_kv_heads;
  const size_t q_total = static_cast<size_t>(num_q_heads) * head_dim;
  for (size_t i = 0; i < q_total; ++i) {
    if (!std::isfinite(q[i])) {
      if (err) *err = "paged_attn_decode_gqa16_f32: non-finite value in query";
      return false;
    }
    if (attn_gate && !std::isfinite(attn_gate[i])) {
      if (err) *err = "paged_attn_decode_gqa16_f32: non-finite value in attn_gate";
      return false;
    }
  }

  std::vector<float> acc(head_dim, 0.0f);
  const float neg_inf = -std::numeric_limits<float>::infinity();

  for (uint32_t qh = 0; qh < num_q_heads; ++qh) {
    const uint32_t kvh = qh / gqa_group_size;
    const float* q_ptr = q + static_cast<size_t>(qh) * head_dim;

    float m_i = neg_inf;
    float l_i = 0.0f;
    std::fill(acc.begin(), acc.end(), 0.0f);

    for (uint32_t lp = 0; lp < num_pages; ++lp) {
      const uint32_t phys_page = block_table[lp];
      const uint32_t tok_start = lp * page_tokens;
      const uint32_t valid_tokens = std::min(page_tokens, seq_len - tok_start);
      const size_t kv_base_page =
          (static_cast<size_t>(phys_page) * num_kv_heads + kvh) * page_tokens * head_dim;

      for (uint32_t slot = 0; slot < valid_tokens; ++slot) {
        const size_t kv_off = kv_base_page + static_cast<size_t>(slot) * head_dim;
        const float* k_ptr = k_pool + kv_off;
        const float* v_ptr = v_pool + kv_off;

        float dot = 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) {
          const float kv = k_ptr[d];
          if (!std::isfinite(kv)) {
            if (err) *err = "paged_attn_decode_gqa16_f32: non-finite value in K cache";
            return false;
          }
          dot += q_ptr[d] * kv;
        }
        const float score = dot * attn_scale;
        if (!std::isfinite(score)) {
          if (err) *err = "paged_attn_decode_gqa16_f32: non-finite attention logit";
          return false;
        }

        const float m_new = std::max(m_i, score);
        const float alpha = (m_i == neg_inf) ? 0.0f : std::exp(m_i - m_new);
        const float p = std::exp(score - m_new);
        l_i = l_i * alpha + p;

        for (uint32_t d = 0; d < head_dim; ++d) {
          const float vv = v_ptr[d];
          if (!std::isfinite(vv)) {
            if (err) *err = "paged_attn_decode_gqa16_f32: non-finite value in V cache";
            return false;
          }
          acc[d] = acc[d] * alpha + p * vv;
        }
        m_i = m_new;
      }
    }

    if (!std::isfinite(l_i) || l_i <= 0.0f) {
      if (err) *err = "paged_attn_decode_gqa16_f32: invalid softmax denominator";
      return false;
    }

    const float inv_l = 1.0f / l_i;
    float* out_ptr = out + static_cast<size_t>(qh) * head_dim;
    const float* gate_ptr = attn_gate ? (attn_gate + static_cast<size_t>(qh) * head_dim) : nullptr;
    for (uint32_t d = 0; d < head_dim; ++d) {
      float val = acc[d] * inv_l;
      if (gate_ptr) {
        val *= stable_sigmoid(gate_ptr[d]);
      }
      if (!std::isfinite(val)) {
        if (err) *err = "paged_attn_decode_gqa16_f32: non-finite output value";
        return false;
      }
      out_ptr[d] = val;
    }
  }

  return true;
}

}  // namespace strata::glimmer::paged_attn

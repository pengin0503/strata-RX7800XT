#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 11: OpenAI-Compatible Full Serving Pipeline
// Drop-in C++20 header (namespace strata::glimmer::serving_p11)
//
// Integrates Phase 9 + Phase 10 subsystems:
//   - strata::glimmer::cont_batch::ContinuousBatchManager
//   - strata::glimmer::paged_attn::PagedKvBlockTable (with CoW sequence forks)
//   - strata::glimmer::grammar::IncrementalJsonFsm & VocabBitmask202k
//   - strata::glimmer::graph_cache::HipGraphBucketCache
//
// Zero GPU/CUDA/HIP dependencies; compiles cleanly under C++20 with:
//   -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_continuous_batch_manager.hpp"
#include "glimmer_hip_graph_bucket_cache.hpp"
#include "glimmer_json_grammar_masker.hpp"
#include "glimmer_paged_attn_block_table.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer::serving_p11 {

// ============================================================================
// Request, Response (SSE), and Pipeline Statistics Types
// ============================================================================

struct ServingRequest {
  uint64_t request_id = 0ULL;
  std::string model = "muse-glimmer-1.5-30b";
  std::vector<int32_t> prompt_tokens;
  size_t max_tokens = 16U;
  bool json_object_mode = false;                    // response_format: {"type":"json_object"}
  int32_t adapter_id = -1;                          // -1 for base model, >= 0 for LoRA
  std::optional<uint64_t> shared_prefix_parent_id;  // Optional CoW fork source request_id
};

struct SseFrame {
  uint64_t request_id = 0ULL;
  uint64_t seq_index = 0ULL;
  std::string payload;
  bool is_done = false;
};

struct ServingPipelineStats {
  uint64_t total_requests = 0ULL;
  uint64_t completed_requests = 0ULL;
  uint64_t json_requests_valid = 0ULL;
  uint64_t cow_forks_performed = 0ULL;
  double graph_bucket_hit_rate = 0.0;
  uint32_t leaked_kv_pages = 0U;
  uint64_t total_sse_frames = 0ULL;
};

struct ServingPipelineConfig {
  cont_batch::ContinuousBatchConfig batch_cfg{};
  uint32_t kv_max_pages = paged_attn::kDefaultMaxPages;
  uint32_t kv_page_tokens = paged_attn::kPageTokens;
  size_t graph_cache_max_entries = graph_cache::kDefaultMaxCacheEntries;
  uint32_t kv_format_id = 0U;
  uint64_t base_pointer_signature = 0x51A7A110ULL;

  ServingPipelineConfig() {
    batch_cfg.max_kv_pages = kv_max_pages;
    batch_cfg.page_tokens = kv_page_tokens;
    batch_cfg.retain_prefix_cache = false;
  }
};

// ============================================================================
// OpenAiServingPipeline
// ============================================================================
class OpenAiServingPipeline {
 public:
  explicit OpenAiServingPipeline(ServingPipelineConfig cfg = {})
      : cfg_(std::move(cfg)),
        batch_mgr_(make_batch_config(cfg_)),
        block_table_(cfg_.kv_max_pages, cfg_.kv_page_tokens),
        graph_cache_(cfg_.graph_cache_max_entries),
        vocab_pieces_(build_default_vocab()) {
    mask_.clear();
    logits_buf_.assign(vocab_pieces_.size(), 0.0f);
  }

  // Submits a request:
  //   1. Registers with ContinuousBatchManager
  //   2. Allocates or CoW-forks physical KV pages in PagedKvBlockTable
  //   3. Initializes IncrementalJsonFsm if json_object_mode == true
  bool submit_request(const ServingRequest& req, std::string* err = nullptr) {
    if (req.prompt_tokens.empty()) {
      if (err) *err = "submit_request: prompt_tokens must be non-empty";
      return false;
    }
    if (req.max_tokens == 0U) {
      if (err) *err = "submit_request: max_tokens must be positive";
      return false;
    }
    if (req.adapter_id < -1) {
      if (err) *err = "submit_request: adapter_id must be -1 (base) or >= 0 (LoRA)";
      return false;
    }
    if (requests_.find(req.request_id) != requests_.end()) {
      if (err) *err = "submit_request: duplicate request_id";
      return false;
    }

    // 1. Register with ContinuousBatchManager.
    if (!batch_mgr_.submit_request(req.request_id,
                                   std::span<const int32_t>(req.prompt_tokens),
                                   req.max_tokens)) {
      if (err) *err = "submit_request: ContinuousBatchManager rejected request";
      return false;
    }

    // 2. Allocate or CoW-fork physical KV pages in PagedKvBlockTable.
    bool did_fork = false;
    if (req.shared_prefix_parent_id.has_value() &&
        block_table_.has_sequence(*req.shared_prefix_parent_id)) {
      if (!block_table_.fork_sequence(*req.shared_prefix_parent_id, req.request_id, err)) {
        (void)batch_mgr_.cancel_request(req.request_id);
        return false;
      }
      did_fork = true;
      ++cow_forks_performed_;

      // If this request's prompt extends past the forked parent length, append
      // the remaining suffix tokens (triggering CoW on a shared tail page).
      const uint32_t parent_len = block_table_.seq_len(req.request_id);
      const uint32_t target_len = static_cast<uint32_t>(req.prompt_tokens.size());
      for (uint32_t pos = parent_len; pos < target_len; ++pos) {
        if (!block_table_.append_token(req.request_id, nullptr, nullptr, nullptr, nullptr, err)) {
          (void)block_table_.free_sequence(req.request_id);
          (void)batch_mgr_.cancel_request(req.request_id);
          return false;
        }
      }
    } else {
      if (!block_table_.allocate_seq(req.request_id,
                                     static_cast<uint32_t>(req.prompt_tokens.size()),
                                     err)) {
        (void)batch_mgr_.cancel_request(req.request_id);
        return false;
      }
    }

    // 3. Initialize per-request serving state (and IncrementalJsonFsm if JSON mode).
    ActiveRequestState state{};
    state.request = req;
    state.did_cow_fork = did_fork;
    state.prev_generated_tokens = 0U;
    state.next_sse_seq = 0ULL;
    state.completed = false;
    state.json_valid = false;
    if (req.json_object_mode) {
      state.json_fsm.reset();
    }

    requests_.emplace(req.request_id, std::move(state));
    request_order_.push_back(req.request_id);
    ++total_requests_;
    return true;
  }

  // Advances the serving pipeline by one continuous-batch step:
  //   1. Runs ContinuousBatchManager::step() to select active batch M
  //   2. Looks up / captures power-of-2 HIP graph bucket in HipGraphBucketCache
  //   3. Applies VocabBitmask202k JSON grammar mask for JSON-mode requests
  //   4. Advances KV pages in PagedKvBlockTable
  //   5. Emits monotonic OpenAI-compatible SseFrames
  //   6. Frees completed sequences and verifies zero KV page leaks when idle
  std::vector<SseFrame> step_decode_batch() {
    std::vector<SseFrame> emitted;
    if (!batch_mgr_.has_pending_work()) {
      return emitted;
    }

    const cont_batch::StepResult step_res = batch_mgr_.step();
    if (!step_res.has_work) {
      return emitted;
    }

    // Select active batch size M and look up/capture power-of-2 HIP graph bucket.
    const uint32_t active_m =
        (step_res.decode_tokens > 0U) ? step_res.decode_tokens : step_res.total_tokens;
    const graph_cache::GraphBucketKey bucket_key = graph_cache::make_bucket_key(
        active_m,
        /*is_tree_verify=*/false,
        adapter_epoch_,
        cfg_.kv_format_id,
        cfg_.base_pointer_signature);
    (void)graph_cache_.lookup_or_capture(bucket_key);

    // Build fast lookup set of sequences that completed on this step.
    for (uint64_t req_id : request_order_) {
      auto it = requests_.find(req_id);
      if (it == requests_.end() || it->second.completed) {
        continue;
      }
      ActiveRequestState& state = it->second;
      const size_t cur_gen = batch_mgr_.generated_tokens(req_id);
      const bool now_completed =
          (batch_mgr_.request_state(req_id) == cont_batch::RequestState::kCompleted);

      while (state.prev_generated_tokens < cur_gen) {
        const size_t token_idx = state.prev_generated_tokens;
        ++state.prev_generated_tokens;

        // Advance physical KV block table for this generated token (CoW-safe).
        const bool append_ok = block_table_.append_token(req_id);
        assert(append_ok);
        (void)append_ok;

        const bool is_final_token = (token_idx + 1U == state.request.max_tokens);
        const std::string_view piece =
            select_next_token_piece(state, token_idx, is_final_token);

        if (state.request.json_object_mode) {
          const bool accepted = state.json_fsm.advance_bytes(piece);
          assert(accepted);
          (void)accepted;
        }
        state.generated_text.append(piece);

        const std::string_view finish_reason = is_final_token ? "stop" : "";
        emitted.push_back(SseFrame{
            .request_id = req_id,
            .seq_index = state.next_sse_seq++,
            .payload = format_sse_chunk(state.request.request_id,
                                        state.request.model,
                                        piece,
                                        finish_reason),
            .is_done = false,
        });
        ++total_sse_frames_;
      }

      if (now_completed && !state.completed) {
        state.completed = true;
        ++completed_requests_;

        if (state.request.json_object_mode) {
          // Validate generated JSON document with a fresh IncrementalJsonFsm.
          const bool valid = state.json_fsm.is_complete() &&
                             !state.json_fsm.is_error() &&
                             grammar::is_valid_json(state.generated_text);
          state.json_valid = valid;
          if (valid) {
            ++json_requests_valid_;
          }
        }

        // Emit exact OpenAI SSE terminator frame.
        emitted.push_back(SseFrame{
            .request_id = req_id,
            .seq_index = state.next_sse_seq++,
            .payload = "data: [DONE]\n\n",
            .is_done = true,
        });
        ++total_sse_frames_;

        // Free physical KV pages for this completed sequence.
        const bool freed = block_table_.free_sequence(req_id);
        assert(freed);
        (void)freed;
      }
    }

    return emitted;
  }

  [[nodiscard]] bool has_pending_work() const noexcept {
    return batch_mgr_.has_pending_work();
  }

  [[nodiscard]] ServingPipelineStats stats() const noexcept {
    const uint32_t leaked = (completed_requests_ == total_requests_)
                                ? (block_table_.used_pages() + batch_mgr_.used_kv_pages())
                                : 0U;
    return ServingPipelineStats{
        .total_requests = total_requests_,
        .completed_requests = completed_requests_,
        .json_requests_valid = json_requests_valid_,
        .cow_forks_performed = cow_forks_performed_,
        .graph_bucket_hit_rate = graph_cache_.stats().hit_rate(),
        .leaked_kv_pages = leaked,
        .total_sse_frames = total_sse_frames_,
    };
  }

  [[nodiscard]] std::string_view generated_text(uint64_t request_id) const noexcept {
    const auto it = requests_.find(request_id);
    if (it == requests_.end()) {
      return {};
    }
    return it->second.generated_text;
  }

  [[nodiscard]] bool is_json_valid(uint64_t request_id) const noexcept {
    const auto it = requests_.find(request_id);
    if (it == requests_.end()) {
      return false;
    }
    return it->second.json_valid;
  }

  [[nodiscard]] const cont_batch::ContinuousBatchManager& batch_manager() const noexcept {
    return batch_mgr_;
  }
  [[nodiscard]] const paged_attn::PagedKvBlockTable& block_table() const noexcept {
    return block_table_;
  }
  [[nodiscard]] const graph_cache::HipGraphBucketCache& graph_cache() const noexcept {
    return graph_cache_;
  }

 private:
  struct ActiveRequestState {
    ServingRequest request;
    grammar::IncrementalJsonFsm json_fsm{};
    std::string generated_text;
    size_t prev_generated_tokens = 0U;
    uint64_t next_sse_seq = 0ULL;
    bool did_cow_fork = false;
    bool completed = false;
    bool json_valid = false;
  };

  // Compact vocabulary table used with VocabBitmask202k for deterministic
  // grammar-constrained decoding and free-text generation.
  static constexpr size_t kTokOpenBrace = 0U;
  static constexpr size_t kTokCloseBrace = 1U;
  static constexpr size_t kTokKeyStatus = 2U;
  static constexpr size_t kTokColon = 3U;
  static constexpr size_t kTokValOk = 4U;
  static constexpr size_t kTokComma = 5U;
  static constexpr size_t kTokKeyMsg = 6U;
  static constexpr size_t kTokValDone = 7U;
  static constexpr size_t kTokKeyLora = 8U;
  static constexpr size_t kTokBoolTrue = 9U;
  static constexpr size_t kTokBoolFalse = 10U;
  static constexpr size_t kTokKeyCount = 11U;
  static constexpr size_t kTokNum1 = 12U;
  static constexpr size_t kTokSpace = 13U;
  static constexpr size_t kTokPlainHello = 14U;
  static constexpr size_t kTokPlainWorld = 15U;
  static constexpr size_t kTokPlainToken = 16U;
  static constexpr size_t kTokPlainLora = 17U;

  [[nodiscard]] static cont_batch::ContinuousBatchConfig make_batch_config(
      const ServingPipelineConfig& cfg) noexcept {
    cont_batch::ContinuousBatchConfig bcfg = cfg.batch_cfg;
    bcfg.max_kv_pages = cfg.kv_max_pages;
    bcfg.page_tokens = cfg.kv_page_tokens;
    bcfg.retain_prefix_cache = false;
    return bcfg;
  }

  [[nodiscard]] static std::vector<std::string_view> build_default_vocab() {
    return {
        "{",          // 0: kTokOpenBrace
        "}",          // 1: kTokCloseBrace
        "\"status\"", // 2: kTokKeyStatus
        ":",          // 3: kTokColon
        "\"ok\"",     // 4: kTokValOk
        ",",          // 5: kTokComma
        "\"msg\"",    // 6: kTokKeyMsg
        "\"done\"",   // 7: kTokValDone
        "\"lora\"",   // 8: kTokKeyLora
        "true",       // 9: kTokBoolTrue
        "false",      // 10: kTokBoolFalse
        "\"count\"",  // 11: kTokKeyCount
        "1",          // 12: kTokNum1
        " ",          // 13: kTokSpace
        "Hello",      // 14: kTokPlainHello
        " world",     // 15: kTokPlainWorld
        " token",     // 16: kTokPlainToken
        " [lora]",    // 17: kTokPlainLora
    };
  }

  [[nodiscard]] static std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4U);
    for (char ch : s) {
      switch (ch) {
        case '"':
          out += "\\\"";
          break;
        case '\\':
          out += "\\\\";
          break;
        case '\n':
          out += "\\n";
          break;
        case '\r':
          out += "\\r";
          break;
        case '\t':
          out += "\\t";
          break;
        default:
          out.push_back(ch);
          break;
      }
    }
    return out;
  }

  [[nodiscard]] static std::string format_sse_chunk(uint64_t request_id,
                                                    std::string_view model,
                                                    std::string_view content,
                                                    std::string_view finish_reason) {
    std::string out;
    out.reserve(160U + content.size());
    out += "data: {\"id\":\"chatcmpl-";
    out += std::to_string(request_id);
    out += "\",\"object\":\"chat.completion.chunk\",\"model\":\"";
    out += json_escape(model);
    out += "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"";
    out += json_escape(content);
    out += "\"},\"finish_reason\":";
    if (finish_reason.empty()) {
      out += "null";
    } else {
      out += "\"";
      out += json_escape(finish_reason);
      out += "\"";
    }
    out += "}]}\n\n";
    return out;
  }

  [[nodiscard]] std::string_view select_next_token_piece(ActiveRequestState& state,
                                                         size_t token_idx,
                                                         bool is_final_token) {
    (void)is_final_token;
    if (!state.request.json_object_mode) {
      if (state.request.adapter_id >= 0 && token_idx == 0U) {
        return vocab_pieces_[kTokPlainLora];
      }
      if (token_idx == 0U) {
        return vocab_pieces_[kTokPlainHello];
      }
      if (token_idx == 1U) {
        return vocab_pieces_[kTokPlainWorld];
      }
      return vocab_pieces_[kTokPlainToken];
    }

    // JSON object mode: populate VocabBitmask202k from IncrementalJsonFsm.
    const uint32_t allowed = grammar::build_allowed_token_mask(
        state.json_fsm, std::span<const std::string_view>(vocab_pieces_), mask_);
    assert(allowed > 0U);
    (void)allowed;

    // Assign high bias to invalid-for-JSON plain text tokens as well to verify
    // VocabBitmask202k masks them out to -INFINITY.
    std::fill(logits_buf_.begin(), logits_buf_.end(), 0.0f);
    logits_buf_[kTokPlainHello] = 50.0f;
    logits_buf_[kTokPlainWorld] = 45.0f;

    const bool use_lora = (state.request.adapter_id >= 0);
    const size_t remaining = state.request.max_tokens - token_idx;
    if (token_idx == 0U) {
      logits_buf_[kTokOpenBrace] = 10.0f;
    } else if (state.json_fsm.is_complete()) {
      logits_buf_[kTokSpace] = 10.0f;
    } else if (remaining <= 4U) {
      // Closing budget: finish any in-flight member and close the object cleanly.
      if (state.json_fsm.can_accept_bytes("}")) {
        logits_buf_[kTokCloseBrace] = 20.0f;
      } else if (state.json_fsm.can_accept_bytes(":")) {
        logits_buf_[kTokColon] = 20.0f;
      } else if (state.json_fsm.can_accept_bytes("\"ok\"")) {
        logits_buf_[kTokValOk] = 20.0f;
      } else if (state.json_fsm.can_accept_bytes("\"status\"")) {
        logits_buf_[kTokKeyStatus] = 20.0f;
      } else {
        logits_buf_[kTokSpace] = 10.0f;
      }
    } else {
      // Canonical valid JSON object template:
      //   Base: {"status":"ok","msg":"done", ...}
      //   LoRA: {"lora":true,"status":"ok", ...}
      const size_t pattern_idx = (token_idx - 1U) % 8U;
      if (pattern_idx == 0U) {
        logits_buf_[use_lora ? kTokKeyLora : kTokKeyStatus] = 10.0f;
      } else if (pattern_idx == 1U) {
        logits_buf_[kTokColon] = 10.0f;
      } else if (pattern_idx == 2U) {
        logits_buf_[use_lora ? kTokBoolTrue : kTokValOk] = 10.0f;
      } else if (pattern_idx == 3U) {
        // Only emit a comma if there is enough budget for a full key:val} tail.
        logits_buf_[remaining > 5U ? kTokComma : kTokCloseBrace] = 10.0f;
      } else if (pattern_idx == 4U) {
        logits_buf_[kTokKeyMsg] = 10.0f;
      } else if (pattern_idx == 5U) {
        logits_buf_[kTokColon] = 10.0f;
      } else if (pattern_idx == 6U) {
        logits_buf_[kTokValDone] = 10.0f;
      } else {
        logits_buf_[remaining > 5U ? kTokComma : kTokCloseBrace] = 10.0f;
      }
      // Safe fallback priorities for any valid continuation token.
      if (state.json_fsm.can_accept_bytes("\"status\"")) {
        logits_buf_[kTokKeyStatus] = std::max(logits_buf_[kTokKeyStatus], 5.0f);
      }
      if (state.json_fsm.can_accept_bytes("\"ok\"")) {
        logits_buf_[kTokValOk] = std::max(logits_buf_[kTokValOk], 5.0f);
      }
      if (state.json_fsm.can_accept_bytes(":")) {
        logits_buf_[kTokColon] = std::max(logits_buf_[kTokColon], 5.0f);
      }
      if (state.json_fsm.can_accept_bytes(" ")) {
        logits_buf_[kTokSpace] = std::max(logits_buf_[kTokSpace], 1.0f);
      }
    }

    const bool applied = mask_.apply_to_logits(std::span<float>(logits_buf_));
    assert(applied);
    (void)applied;

    // Pick argmax among unmasked (finite) logits.
    size_t best_tok = kTokSpace;
    float best_logit = -std::numeric_limits<float>::infinity();
    for (size_t i = 0U; i < logits_buf_.size(); ++i) {
      if (logits_buf_[i] > best_logit) {
        best_logit = logits_buf_[i];
        best_tok = i;
      }
    }
    assert(std::isfinite(best_logit));
    return vocab_pieces_[best_tok];
  }

  ServingPipelineConfig cfg_{};
  cont_batch::ContinuousBatchManager batch_mgr_;
  paged_attn::PagedKvBlockTable block_table_;
  graph_cache::HipGraphBucketCache graph_cache_;
  std::vector<std::string_view> vocab_pieces_;
  grammar::VocabBitmask202k mask_{};
  std::vector<float> logits_buf_{};
  uint64_t adapter_epoch_ = 0ULL;

  std::unordered_map<uint64_t, ActiveRequestState> requests_;
  std::vector<uint64_t> request_order_;

  uint64_t total_requests_ = 0ULL;
  uint64_t completed_requests_ = 0ULL;
  uint64_t json_requests_valid_ = 0ULL;
  uint64_t cow_forks_performed_ = 0ULL;
  uint64_t total_sse_frames_ = 0ULL;
};

}  // namespace strata::glimmer::serving_p11

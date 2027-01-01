#pragma once

#include "nemochonk_config.hpp"
#include "nemochonk_dsa_kv.hpp"
#include "nemochonk_hisparse_host_kv.hpp"
#include "nemochonk_mall_64mib_residency.hpp"
#include "nemochonk_moe_scheduler.hpp"
#include "nemochonk_mtp_controller.hpp"
#include "nemochonk_prefix_cache.hpp"
#include "nemochonk_quant_draft_lm_head.hpp"
#include "nemochonk_snapshot_prefix_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strata::nemochonk {

// ============================================================================
// Backend-Agnostic Callbacks (CPU / HIP / Synthetic Mock)
// ============================================================================

// Executes a forward pass for `tokens` starting at sequence position `start_pos`.
// - If `return_all_logits == false` (prefill chunks): `out_logits` should contain at least 1
//   vocab-sized logit vector representing the final token in `tokens` (required on the last
//   prefill chunk; ignored on intermediate chunks).
// - If `return_all_logits == true` (decode / speculative verification): `out_logits` must contain
//   exactly `tokens.size()` logit vectors, where `out_logits[i]` corresponds to `tokens[i]`.
// Returns true on success, false on backend failure.
using StepForwardFn = std::function<bool(uint32_t start_pos,
                                         std::span<const TokenId> tokens,
                                         bool return_all_logits,
                                         std::vector<std::vector<float>>& out_logits)>;

// Proposes up to `draft_k` (1..3) speculative draft tokens following `last_committed_token`
// (which will be forwarded at `current_pos`, with drafts placed at `current_pos + 1 .. +draft_k`).
using MtpDraftFn = std::function<std::vector<TokenId>(uint32_t current_pos,
                                                      TokenId last_committed_token,
                                                      uint32_t draft_k)>;

// Optional Phase 6/7 hook: produces up to `draft_k` MTP draft hidden states [hidden_size]
// projected through `QuantizedDraftLmHead` (upcast to FP32) while target verification stays FP32.
using MtpDraftHiddenFn = std::function<std::vector<std::vector<float>>(uint32_t current_pos,
                                                                       TokenId last_committed_token,
                                                                       uint32_t draft_k)>;

// Selects the next token from a vocab logit vector given SamplingConfig.
using SampleTokenFn = std::function<TokenId(std::span<const float> logits,
                                            const SamplingConfig& sampling)>;

// Restores backend GDP-32 recurrent state + DSA-8 paged KV cache from a coupled prefix-cache hit.
using RestorePrefixFn = std::function<bool(const PrefixMatchResult& match)>;

// Optional Phase 6/7 hook: restores backend state from a `SnapshotPrefixCache` hit.
using RestoreSnapshotPrefixFn = std::function<bool(const SnapshotMatchResult& match)>;

// Computes an optional checksum of the backend's current GDP-32 state at `seq_len`.
using ComputeGdpChecksumFn = std::function<uint64_t(uint32_t seq_len)>;

// Associates the backend's current GDP-32 recurrent state + DSA-8 KV pages with a newly
// materialized prefix-cache boundary.
using SavePrefixFn = std::function<bool(const PrefixInsertResult& inserted, uint32_t seq_len)>;

// Optional hook invoked immediately before a speculative verification forward pass.
using BeginSpeculativeFn = std::function<bool(uint32_t base_seq_len, uint32_t draft_k)>;

// Rolls back the backend's coupled GDP-32 recurrent state + DSA-8 KV cache to exact
// `target_seq_len` after partial or full MTP rejection.
using RollbackStateFn = std::function<bool(uint32_t target_seq_len)>;

// Converts a TokenId to UTF-8 text for ThinkStreamTracker dual-TTFT splitting and streaming.
using TokenToTextFn = std::function<std::string(TokenId token)>;

// Monotonic clock source returning milliseconds (defaults to steady_clock).
using ClockNowMsFn = std::function<double()>;

// ============================================================================
// Mistral5#13 MTP Shortcut Aliasing Guard Types
// ============================================================================

enum class ShortcutNormPhase : uint8_t {
  ShortcutNormPreMutation = 0,
  PostAttentionLayernormInPlace = 1,
};

using ShortcutOrderObserverFn = std::function<void(ShortcutNormPhase phase,
                                                   std::span<const float> residual_snapshot)>;

struct MtpShortcutResidualStepResult {
  std::vector<float> shortcut_norm_out;
  std::vector<float> post_attn_norm_out;
  bool pre_norm_order_verified = false;
};

// ============================================================================
// Phase 6/7 Live Runtime Telemetry
// ============================================================================

struct Phase6RuntimeTelemetry {
  // 1. HiSparseHostKvPool (8 DSA layers, host-DRAM KV + GPU hot cache)
  uint64_t hisparse_gather_calls = 0;
  uint64_t hisparse_gpu_hits = 0;
  uint64_t hisparse_dma_misses = 0;
  double hisparse_hit_rate = 0.0;
  uint32_t hisparse_host_pages_allocated = 0;
  uint64_t hisparse_host_bytes_allocated = 0;
  uint64_t hisparse_dma_bytes = 0;

  // 2. SnapshotPrefixCache (tree-based snapshot prefix cache + MTP per-token rollback)
  uint64_t snapshot_cache_hits = 0;
  uint64_t snapshot_cache_misses = 0;
  double snapshot_cache_hit_rate = 0.0;
  uint64_t snapshot_saved_prefill_tokens = 0;
  uint64_t snapshot_commits = 0;
  uint64_t snapshot_mtp_rollbacks = 0;

  // 3. QuantizedDraftLmHead (vllm#75378 quantized draft + FP32 target verification)
  bool quant_draft_lm_head_active = false;
  DraftLmHeadQuantMode quant_draft_mode = DraftLmHeadQuantMode::None_FP32;
  uint64_t quant_draft_steps = 0;
  uint64_t quant_draft_proposals = 0;
  uint64_t quant_draft_verified_tokens = 0;
  double quant_draft_delta_kld = 0.0;

  // 4. Mall64MiBResidencyManager (RX 7800 XT 64 MiB Infinity Cache)
  uint64_t mall_pinned_bytes = 0;         // Pinned GDP state + draft shortlist + guardband
  uint64_t mall_total_resident_bytes = 0; // Total resident across all 4 regions (<= 64 MiB)
  uint64_t mall_hits = 0;
  uint64_t mall_misses = 0;
  double mall_hit_rate = 0.0;
  uint32_t mall_resident_experts = 0;
  double mall_effective_bandwidth_boost = 1.0;

  // 5. Mistral5#13 MTP Shortcut Aliasing Bugfix invariant counter
  uint64_t shortcut_pre_norm_verified_steps = 0;
};

// Streaming callback payload emitted for each committed output token.
struct StreamEvent {
  TokenId token = 0;
  std::string raw_text;
  std::string reasoning_delta;
  std::string answer_delta;
  uint32_t output_index = 0;
  double elapsed_ms = 0.0;
};

// Return true to continue generation, false to stop early ("cancelled").
using StreamCallbackFn = std::function<bool(const StreamEvent& event)>;

// Built-in deterministic greedy argmax sampler (ties broken by smallest token ID).
TokenId greedy_argmax_sample(std::span<const float> logits);

// Default sampler: uses greedy_argmax_sample when temperature <= 0.0f; otherwise applies
// temperature + min_p / top_p filtering with deterministic argmax fallback on degenerate logits.
TokenId default_sample_token(std::span<const float> logits, const SamplingConfig& sampling);

struct NemoChonkBackend {
  StepForwardFn step_forward;
  MtpDraftFn mtp_draft;
  SampleTokenFn sample_token;
  RestorePrefixFn restore_prefix;
  ComputeGdpChecksumFn compute_gdp_checksum;
  SavePrefixFn save_prefix;
  BeginSpeculativeFn begin_speculative;
  RollbackStateFn rollback_state;
  TokenToTextFn token_to_text;
  ClockNowMsFn clock_now_ms;

  // Phase 6/7 optional extensions (safe empty defaults for 100% backward compatibility)
  MtpDraftHiddenFn mtp_draft_hidden;
  RestoreSnapshotPrefixFn restore_snapshot_prefix;
  // An ID-based backend may avoid constructing an unused full KV page table.
  bool prefix_page_table_required=true;
  std::function<bool()> commit_speculative;
  std::function<void()> abort_speculative;
  // Same state transition as step_forward, without evaluating a logit row
  // nobody will read. Empty on legacy adapters; never used during verify.
  std::function<bool(uint32_t,std::span<const TokenId>)> prefill_state_only;

};

struct NemoChonkLoopConfig {
  DsaKvConfig dsa_kv{};
  SamplingConfig sampling{};
  TrunkScaleMode trunk_scale_mode = TrunkScaleMode::E4M3GridRoundOnly;

  uint32_t prefill_chunk_size = 64;

  // Adaptive MTP speculative decoding controls (K in 0..3)
  bool enable_mtp = true;
  uint32_t mtp_initial_k = 2;
  uint32_t mtp_max_k = 3;
  float mtp_ema_alpha = 0.25f;
  uint32_t mtp_reprobe_interval = 32;

  // Coupled Hybrid Prefix Cache controls
  bool enable_prefix_cache = true;
  bool cache_prompt_prefix = true;

  // Stop token IDs (e.g., EOS / end-of-turn)
  std::vector<TokenId> stop_token_ids;

  // Phase 6/7 live module controls (safe defaults; 100% backward compatible)
  bool enable_hisparse_kv = true;
  bool enable_snapshot_prefix_cache = true;
  bool enable_mall_residency = true;
  bool enable_mtp_shortcut_pre_norm_guard = true;
  uint32_t hisparse_sparse_block_tokens = kHiSparseDefaultSparseBlockTokens;
  uint32_t hisparse_gpu_hot_cache_rows = 4096U;
  bool hisparse_kv_grow = false;
  uint32_t hisparse_local_window_tokens = kHiSparseDefaultLocalWindowTokens;
  uint32_t hisparse_top_k = kDsaTopK;
  uint32_t snapshot_cache_block_size_tokens = 64U;
  uint32_t mall_draft_shortlist_rows = 4096U;
  uint64_t mall_draft_shortlist_bytes_per_row = 1024ULL;
};

struct NemoChonkResult {
  bool ok = false;
  std::string error;
  std::string finish_reason; // "stop", "length", "cancelled", or "error"

  std::vector<TokenId> output_tokens;
  std::string reasoning_text;
  std::string answer_text;
  std::string full_text;
  std::vector<std::string> sampling_warnings;

  // Prefix cache & prefill telemetry
  bool prefix_cache_hit = false;
  uint32_t prompt_tokens = 0;
  uint32_t cached_prefix_tokens = 0;
  uint32_t prefilled_tokens = 0;
  uint32_t prefill_chunks = 0;
  GdpSnapshotId restored_gdp_snapshot_id = kInvalidGdpSnapshotId;

  // Decode & Adaptive MTP telemetry
  uint32_t generated_tokens = 0;
  uint32_t final_seq_len = 0;
  uint64_t final_state_epoch = 0;
  uint32_t decode_forward_calls = 0;
  uint64_t mtp_total_drafted = 0;
  uint64_t mtp_total_accepted = 0;
  uint64_t mtp_total_rolled_back = 0;
  uint32_t mtp_final_k = 0;
  float mtp_final_ema_accept = 0.0f;

  // Dual-TTFT & latency telemetry
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double total_ms = 0.0;
  double ttft_first_token_ms = -1.0;
  double ttft_first_visible_answer_ms = -1.0;
  size_t reasoning_chars = 0;
  size_t answer_chars = 0;

  // Phase 6/7 live runtime telemetry snapshot
  Phase6RuntimeTelemetry phase6_telemetry{};
};

// Holds per-request execution state across prefix-cache restore, chunked prefill, and decode.
class NemoChonkSession {
 public:
  explicit NemoChonkSession(const NemoChonkLoopConfig& cfg = NemoChonkLoopConfig{});

  void reset(const NemoChonkLoopConfig& cfg);

  const NemoChonkLoopConfig& config() const { return cfg_; }
  HybridStateCheckpoint& checkpoint() { return checkpoint_; }
  const HybridStateCheckpoint& checkpoint() const { return checkpoint_; }
  AdaptiveMtpController& mtp_controller() { return mtp_controller_; }
  const AdaptiveMtpController& mtp_controller() const { return mtp_controller_; }
  ThinkStreamTracker& think_tracker() { return think_tracker_; }
  const ThinkStreamTracker& think_tracker() const { return think_tracker_; }

  void set_prefix_lease(CoupledHybridPrefixCache::PrefixLease lease);
  bool has_active_prefix_lease() const { return prefix_lease_.active(); }
  void release_prefix_lease() { prefix_lease_.release(); }

 private:
  NemoChonkLoopConfig cfg_;
  HybridStateCheckpoint checkpoint_;
  AdaptiveMtpController mtp_controller_;
  ThinkStreamTracker think_tracker_;
  CoupledHybridPrefixCache::PrefixLease prefix_lease_;
};

// End-to-end NemoChonk inference & Adaptive MTP speculative decode orchestrator.
class NemoChonkLoop {
 public:
  explicit NemoChonkLoop(NemoChonkBackend backend,
                         CoupledHybridPrefixCache* prefix_cache = nullptr);

  void set_prefix_cache(CoupledHybridPrefixCache* prefix_cache) { prefix_cache_ = prefix_cache; }
  CoupledHybridPrefixCache* prefix_cache() const { return prefix_cache_; }

  // Phase 6/7 module configuration & accessors
  bool configure_quant_draft_lm_head(const DraftLmHeadQuantConfig& cfg,
                                     std::span<const float> fp32_weights,
                                     std::string* out_error = nullptr);
  void configure_hisparse_pool(const HiSparsePoolConfig& cfg);
  void configure_snapshot_prefix_cache(const SnapshotPrefixCacheConfig& cfg);
  void configure_mall_residency(const MallBudgetConfig& cfg);

  const HiSparseHostKvPool& hisparse_kv_pool() const noexcept { return *hisparse_kv_pool_; }
  HiSparseHostKvPool& hisparse_kv_pool() noexcept { return *hisparse_kv_pool_; }

  const SnapshotPrefixCache& snapshot_prefix_cache() const noexcept {
    return *snapshot_prefix_cache_;
  }
  SnapshotPrefixCache& snapshot_prefix_cache() noexcept { return *snapshot_prefix_cache_; }

  const QuantizedDraftLmHead& quant_draft_lm_head() const noexcept { return quant_draft_lm_head_; }
  const DraftFp32LogitsCache& draft_logits_cache() const noexcept { return draft_logits_cache_; }

  const Mall64MiBResidencyManager& mall_residency_manager() const noexcept {
    return *mall_manager_;
  }
  Mall64MiBResidencyManager& mall_residency_manager() noexcept { return *mall_manager_; }

  const Phase6RuntimeTelemetry& phase6_telemetry() const noexcept { return phase6_telemetry_; }
  void reset_phase6_telemetry() noexcept;

  // Mistral5#13 MTP Shortcut Aliasing Bugfix:
  // Computes shortcut_norm(residual) strictly BEFORE in-place
  // post_attention_layernorm(attn_out, residual) mutates `residual_inout`.
  // Increments `phase6_telemetry_.shortcut_pre_norm_verified_steps` on verified execution.
  MtpShortcutResidualStepResult apply_mtp_shortcut_residual_step(
      std::span<float> residual_inout,
      std::span<const float> attn_out,
      std::span<const float> shortcut_norm_weight,
      std::span<const float> post_attn_norm_weight,
      float rms_eps = 1.0e-5f,
      const ShortcutOrderObserverFn& observer = nullptr);

  // Runs a complete inference request on a fresh internal NemoChonkSession.
  NemoChonkResult run(const std::vector<TokenId>& prompt_tokens,
                      const NemoChonkLoopConfig& cfg = NemoChonkLoopConfig{},
                      const StreamCallbackFn& stream_cb = nullptr);

  // Runs a complete inference request using a caller-owned NemoChonkSession.
  NemoChonkResult run_session(NemoChonkSession& session,
                              const std::vector<TokenId>& prompt_tokens,
                              const StreamCallbackFn& stream_cb = nullptr);

 private:
  bool is_stop_token(TokenId token, const std::vector<TokenId>& stop_ids) const;
  double now_ms() const;
  void run_hisparse_2level_retrieval(uint32_t query_pos,
                                     uint32_t prefix_cached_tokens,
                                     uint32_t chunk_len,
                                     bool is_prefill,
                                     uint32_t max_context_tokens);
  void record_mall_step_activity(TokenId active_token, uint32_t seq_pos);
  void sync_mall_telemetry() noexcept;

  NemoChonkBackend backend_;
  CoupledHybridPrefixCache* prefix_cache_ = nullptr;

  // Phase 6/7 wired runtime modules
  HiSparsePoolConfig hisparse_pool_cfg_{};
  bool hisparse_cfg_overridden_ = false;
  std::unique_ptr<HiSparseHostKvPool> hisparse_kv_pool_;

  SnapshotPrefixCacheConfig snapshot_cache_cfg_{};
  bool snapshot_cfg_overridden_ = false;
  std::unique_ptr<SnapshotPrefixCache> snapshot_prefix_cache_;

  QuantizedDraftLmHead quant_draft_lm_head_{};
  DraftFp32LogitsCache draft_logits_cache_{};

  std::unique_ptr<Mall64MiBResidencyManager> mall_manager_;

  Phase6RuntimeTelemetry phase6_telemetry_{};
};

} // namespace strata::nemochonk

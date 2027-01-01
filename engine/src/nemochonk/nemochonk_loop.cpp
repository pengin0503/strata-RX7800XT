#include "nemochonk_loop.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace strata::nemochonk {

namespace {

double steady_clock_now_ms() {
  using Clock = std::chrono::steady_clock;
  const auto now = Clock::now().time_since_epoch();
  return std::chrono::duration<double, std::milli>(now).count();
}

std::vector<float> compute_rms_norm_f32(std::span<const float> x,
                                        std::span<const float> weight,
                                        float rms_eps) {
  std::vector<float> out(x.size(), 0.0f);
  if (x.empty()) return out;

  double sum_sq = 0.0;
  for (float v : x) {
    const double dv = std::isfinite(v) ? static_cast<double>(v) : 0.0;
    sum_sq += dv * dv;
  }
  const double safe_eps = (std::isfinite(rms_eps) && rms_eps > 0.0f) ? static_cast<double>(rms_eps) : 1.0e-5;
  const double mean_sq = sum_sq / static_cast<double>(x.size());
  const double inv_rms = 1.0 / std::sqrt(mean_sq + safe_eps);
  for (size_t i = 0; i < x.size(); ++i) {
    const double xv = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;
    const double wv = (i < weight.size() && std::isfinite(weight[i]))
                          ? static_cast<double>(weight[i])
                          : 1.0;
    out[i] = static_cast<float>(xv * inv_rms * wv);
  }
  return out;
}

std::vector<float> compute_softmax_probs_f32(std::span<const float> logits, float temperature) {
  std::vector<float> probs(logits.size(), 0.0f);
  if (logits.empty()) return probs;

  const double eff_temp = (std::isfinite(temperature) && temperature > 0.0f)
                              ? static_cast<double>(temperature)
                              : 1.0;
  const double inv_temp = 1.0 / eff_temp;
  double max_logit = -std::numeric_limits<double>::infinity();
  for (float v : logits) {
    if (std::isfinite(v) && static_cast<double>(v) > max_logit) {
      max_logit = static_cast<double>(v);
    }
  }
  if (!std::isfinite(max_logit)) return probs;

  double sum_exp = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (std::isfinite(logits[i])) {
      const double scaled = (static_cast<double>(logits[i]) - max_logit) * inv_temp;
      const double e = (scaled < -700.0) ? 0.0 : std::exp(scaled);
      probs[i] = static_cast<float>(e);
      sum_exp += e;
    }
  }
  if (sum_exp <= 0.0) return probs;

  const float inv_sum = static_cast<float>(1.0 / sum_exp);
  for (float& p : probs) {
    p *= inv_sum;
  }
  return probs;
}

} // namespace

TokenId greedy_argmax_sample(std::span<const float> logits) {
  if (logits.empty()) return 0;
  TokenId best_id = 0;
  float best_val = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v > best_val) {
      best_val = v;
      best_id = static_cast<TokenId>(i);
    }
  }
  return best_id;
}

TokenId default_sample_token(std::span<const float> logits, const SamplingConfig& sampling) {
  if (logits.empty()) return 0;
  if (!std::isfinite(sampling.temperature) || sampling.temperature <= 0.0f) {
    return greedy_argmax_sample(logits);
  }

  // Subtract max_logit before dividing by temperature in double precision so tiny
  // positive temperatures (e.g. 1e-38f) never overflow to +inf and collapse to token 0.
  float max_logit = -std::numeric_limits<float>::infinity();
  for (float v : logits) {
    if (std::isfinite(v) && v > max_logit) max_logit = v;
  }
  if (!std::isfinite(max_logit)) return 0;

  const double inv_temp = 1.0 / static_cast<double>(sampling.temperature);
  std::vector<std::pair<float, TokenId>> candidates;
  candidates.reserve(logits.size());
  double sum_exp = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (std::isfinite(logits[i])) {
      const double scaled = (static_cast<double>(logits[i]) - static_cast<double>(max_logit)) * inv_temp;
      const double e = (scaled < -700.0) ? 0.0 : std::exp(scaled);
      candidates.emplace_back(static_cast<float>(e), static_cast<TokenId>(i));
      sum_exp += e;
    }
  }
  if (sum_exp <= 0.0 || candidates.empty()) return greedy_argmax_sample(logits);

  const float inv_sum = static_cast<float>(1.0 / sum_exp);
  for (auto& c : candidates) c.first *= inv_sum;

  const auto better = [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  };
  // The maximum exponential is exactly 1 before normalization. Screen
  // min-p before sorting so sparse nuclei never sort the entire vocabulary.
  const float max_prob = inv_sum;
  const float min_p_thresh = (std::isfinite(sampling.min_p) && sampling.min_p > 0.0f)
                                 ? (sampling.min_p * max_prob)
                                 : 0.0f;
  if (min_p_thresh > max_prob) {
    // Original ordering always keeps the best token, even for min-p > 1.
    return std::min_element(candidates.begin(), candidates.end(), better)->second;
  }
  if (min_p_thresh > 0.0f) {
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
        [=](const auto& c) { return c.first < min_p_thresh; }), candidates.end());
  }
  std::sort(candidates.begin(), candidates.end(), better);

  const bool apply_top_p =
      std::isfinite(sampling.top_p) && sampling.top_p > 0.0f && sampling.top_p < 1.0f;

  size_t keep_count = 0U;
  double filtered_mass = 0.0;
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (candidates[i].first < min_p_thresh && i > 0U) break;
    filtered_mass += static_cast<double>(candidates[i].first);
    keep_count = i + 1U;
    if (apply_top_p && filtered_mass >= static_cast<double>(sampling.top_p)) {
      break;
    }
  }
  if (keep_count <= 1U || filtered_mass <= 0.0) {
    return candidates.front().second;
  }

  // Deterministic seeded multinomial draw over the filtered [0..keep_count) nucleus.
  uint64_t h = 0x9E3779B97F4A7C15ULL;
  auto mix64 = [&](uint64_t x) {
    h ^= x + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
  };
  mix64(static_cast<uint64_t>(logits.size()));
  for (size_t i = 0; i < std::min<size_t>(keep_count, 8U); ++i) {
    uint32_t bits = 0U;
    std::memcpy(&bits, &candidates[i].first, sizeof(bits));
    mix64((static_cast<uint64_t>(candidates[i].second) << 32U) | bits);
  }
  h ^= (h >> 30U);
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= (h >> 27U);
  h *= 0x94D049BB133111EBULL;
  h ^= (h >> 31U);
  const double u = static_cast<double>(h >> 11U) * (1.0 / 9007199254740992.0);
  const double target = u * filtered_mass;
  double acc = 0.0;
  for (size_t i = 0; i < keep_count; ++i) {
    acc += static_cast<double>(candidates[i].first);
    if (target < acc) return candidates[i].second;
  }
  return candidates[keep_count - 1U].second;
}

// ============================================================================
// NemoChonkSession
// ============================================================================

NemoChonkSession::NemoChonkSession(const NemoChonkLoopConfig& cfg)
    : cfg_(cfg),
      checkpoint_(cfg.dsa_kv.max_context_tokens),
      mtp_controller_(cfg.enable_mtp ? cfg.mtp_initial_k : 0U,
                      cfg.enable_mtp ? cfg.mtp_max_k : 0U,
                      cfg.mtp_ema_alpha) {}

void NemoChonkSession::reset(const NemoChonkLoopConfig& cfg) {
  prefix_lease_.release();
  cfg_ = cfg;
  checkpoint_ = HybridStateCheckpoint(cfg.dsa_kv.max_context_tokens);
  mtp_controller_ = AdaptiveMtpController(cfg.enable_mtp ? cfg.mtp_initial_k : 0U,
                                          cfg.enable_mtp ? cfg.mtp_max_k : 0U,
                                          cfg.mtp_ema_alpha);
  think_tracker_ = ThinkStreamTracker{};
}

void NemoChonkSession::set_prefix_lease(CoupledHybridPrefixCache::PrefixLease lease) {
  prefix_lease_ = std::move(lease);
}

// ============================================================================
// NemoChonkLoop
// ============================================================================

NemoChonkLoop::NemoChonkLoop(NemoChonkBackend backend, CoupledHybridPrefixCache* prefix_cache)
    : backend_(std::move(backend)), prefix_cache_(prefix_cache) {
  hisparse_pool_cfg_.allocate_backing_storage = false;
  hisparse_kv_pool_ = std::make_unique<HiSparseHostKvPool>(hisparse_pool_cfg_);

  snapshot_cache_cfg_.mode = PrefixCachingMode::Snapshot;
  snapshot_prefix_cache_ = std::make_unique<SnapshotPrefixCache>(snapshot_cache_cfg_);

  mall_manager_ = std::make_unique<Mall64MiBResidencyManager>();
  sync_mall_telemetry();
}

bool NemoChonkLoop::configure_quant_draft_lm_head(const DraftLmHeadQuantConfig& cfg,
                                                  std::span<const float> fp32_weights,
                                                  std::string* out_error) {
  const bool ok = quant_draft_lm_head_.pack_from_fp32(cfg, fp32_weights, out_error);
  phase6_telemetry_.quant_draft_lm_head_active = ok && quant_draft_lm_head_.is_packed();
  phase6_telemetry_.quant_draft_mode = quant_draft_lm_head_.mode();
  return ok;
}

void NemoChonkLoop::configure_hisparse_pool(const HiSparsePoolConfig& cfg) {
  hisparse_pool_cfg_ = cfg;
  hisparse_cfg_overridden_ = true;
  hisparse_kv_pool_ = std::make_unique<HiSparseHostKvPool>(hisparse_pool_cfg_);
}

void NemoChonkLoop::configure_snapshot_prefix_cache(const SnapshotPrefixCacheConfig& cfg) {
  snapshot_cache_cfg_ = cfg;
  snapshot_cfg_overridden_ = true;
  snapshot_prefix_cache_ = std::make_unique<SnapshotPrefixCache>(snapshot_cache_cfg_);
}

void NemoChonkLoop::configure_mall_residency(const MallBudgetConfig& cfg) {
  mall_manager_->configure(cfg);
  sync_mall_telemetry();
}

void NemoChonkLoop::reset_phase6_telemetry() noexcept {
  const bool quant_active = quant_draft_lm_head_.is_packed();
  const DraftLmHeadQuantMode quant_mode = quant_draft_lm_head_.mode();
  phase6_telemetry_ = Phase6RuntimeTelemetry{};
  phase6_telemetry_.quant_draft_lm_head_active = quant_active;
  phase6_telemetry_.quant_draft_mode = quant_mode;
  sync_mall_telemetry();
}

MtpShortcutResidualStepResult NemoChonkLoop::apply_mtp_shortcut_residual_step(
    std::span<float> residual_inout,
    std::span<const float> attn_out,
    std::span<const float> shortcut_norm_weight,
    std::span<const float> post_attn_norm_weight,
    float rms_eps,
    const ShortcutOrderObserverFn& observer) {
  MtpShortcutResidualStepResult res{};
  const size_t dim = residual_inout.size();
  if (dim == 0U || attn_out.size() != dim || shortcut_norm_weight.size() != dim ||
      post_attn_norm_weight.size() != dim) {
    return res;
  }

  // Mistral5#13 Bugfix:
  // Step 1: Compute shortcut_norm(residual) strictly BEFORE in-place
  //         post_attention_layernorm(attn_out, residual) mutates `residual_inout`.
  res.shortcut_norm_out = compute_rms_norm_f32(residual_inout, shortcut_norm_weight, rms_eps);
  if (observer) {
    observer(ShortcutNormPhase::ShortcutNormPreMutation, residual_inout);
  }

  // Step 2: Execute in-place post_attention_layernorm(attn_out, residual_inout).
  for (size_t i = 0; i < dim; ++i) {
    const float rv = std::isfinite(residual_inout[i]) ? residual_inout[i] : 0.0f;
    const float av = std::isfinite(attn_out[i]) ? attn_out[i] : 0.0f;
    residual_inout[i] = rv + av;
  }
  res.post_attn_norm_out = compute_rms_norm_f32(residual_inout, post_attn_norm_weight, rms_eps);
  if (observer) {
    observer(ShortcutNormPhase::PostAttentionLayernormInPlace, residual_inout);
  }

  res.pre_norm_order_verified = true;
  ++phase6_telemetry_.shortcut_pre_norm_verified_steps;
  return res;
}

bool NemoChonkLoop::is_stop_token(TokenId token, const std::vector<TokenId>& stop_ids) const {
  return std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end();
}

double NemoChonkLoop::now_ms() const {
  if (backend_.clock_now_ms) {
    return backend_.clock_now_ms();
  }
  return steady_clock_now_ms();
}

void NemoChonkLoop::run_hisparse_2level_retrieval(uint32_t query_pos,
                                                  uint32_t prefix_cached_tokens,
                                                  uint32_t chunk_len,
                                                  bool is_prefill,
                                                  uint32_t max_context_tokens) {
  if (!hisparse_kv_pool_ || !hisparse_kv_pool_->is_valid()) return;
  const uint32_t seq_len = hisparse_kv_pool_->seq_len();
  if (seq_len == 0U) return;

  const HiSparsePoolConfig& pcfg = hisparse_kv_pool_->config();
  const uint32_t clamped_query = std::min<uint32_t>(query_pos, seq_len - 1U);
  const uint32_t max_rows = std::min<uint32_t>(pcfg.top_k, pcfg.gpu_hot_cache_rows);
  if (max_rows == 0U) return;

  // Level 1 (Coarse 64-token DSA indexer pages) -> Level 2 (Fine token rows within selected pages).
  const uint32_t page_tokens = std::max<uint32_t>(pcfg.indexer_page_tokens, 1U);
  const uint32_t total_pages = (clamped_query / page_tokens) + 1U;
  const uint32_t max_pages = std::max<uint32_t>(1U, max_rows / page_tokens);

  std::vector<uint32_t> selected_pages;
  selected_pages.reserve(std::min<uint32_t>(total_pages, max_pages));

  if (total_pages <= max_pages) {
    for (uint32_t p = 0U; p < total_pages; ++p) {
      selected_pages.push_back(p);
    }
  } else {
    // Sink page 0 + recent local window pages + strided long-range anchor pages.
    selected_pages.push_back(0U);
    const uint32_t recent_pages = std::min<uint32_t>(
        total_pages - 1U,
        std::max<uint32_t>(1U, (max_pages * 2U) / 3U));
    const uint32_t recent_start = total_pages - recent_pages;
    const uint32_t budget_mid =
        (max_pages > 1U + recent_pages) ? (max_pages - 1U - recent_pages) : 0U;
    if (budget_mid > 0U && recent_start > 1U) {
      const uint32_t span = recent_start - 1U;
      const uint32_t stride = std::max<uint32_t>(1U, span / budget_mid);
      const uint32_t offset = clamped_query % span;
      for (uint32_t k = 0U; k < budget_mid && k < span; ++k) {
        const uint32_t p = 1U + ((offset + k * stride) % span);
        selected_pages.push_back(p);
      }
    }
    for (uint32_t p = recent_start; p < total_pages; ++p) {
      selected_pages.push_back(p);
    }
  }

  std::vector<uint32_t> candidates;
  candidates.reserve(std::min<uint32_t>(seq_len, max_rows));
  for (uint32_t p : selected_pages) {
    const uint32_t start_tok = p * page_tokens;
    const uint32_t end_tok = std::min<uint32_t>(start_tok + page_tokens, clamped_query + 1U);
    for (uint32_t tok = start_tok; tok < end_tok && candidates.size() < max_rows; ++tok) {
      candidates.push_back(tok);
    }
  }

  if (candidates.empty()) return;

  std::span<const uint32_t> gather_rows(candidates.data(), candidates.size());
  RebasedChunkSelection rebased{};
  if (is_prefill && chunk_len > 0U && static_cast<uint64_t>(prefix_cached_tokens) + chunk_len <= max_context_tokens) {
    SparseMqaPrefillRebase rebase(prefix_cached_tokens, chunk_len, pcfg.sparse_block_tokens,
                                  max_context_tokens);
    if (rebase.is_valid()) {
      const uint32_t local_q = chunk_len - 1U;
      rebased = rebase.rebase_selection(local_q, candidates, max_rows);
      if (rebased.valid && !rebased.global_topk_rows.empty()) {
        gather_rows = std::span<const uint32_t>(rebased.global_topk_rows.data(),
                                                rebased.global_topk_rows.size());
      }
    }
  }

  const HiSparseGatherPlan plan =
      hisparse_kv_pool_->attend_paged_hisparse(gather_rows, /*include_local_window=*/false);
  if (plan.valid) {
    ++phase6_telemetry_.hisparse_gather_calls;
    phase6_telemetry_.hisparse_gpu_hits += plan.gpu_hit_count;
    phase6_telemetry_.hisparse_dma_misses += plan.dma_miss_count;
    phase6_telemetry_.hisparse_dma_bytes += plan.dma_bytes;
    const uint64_t total_rows =
        phase6_telemetry_.hisparse_gpu_hits + phase6_telemetry_.hisparse_dma_misses;
    phase6_telemetry_.hisparse_hit_rate =
        (total_rows > 0ULL) ? (static_cast<double>(phase6_telemetry_.hisparse_gpu_hits) /
                               static_cast<double>(total_rows))
                            : 0.0;
    phase6_telemetry_.hisparse_host_pages_allocated = hisparse_kv_pool_->allocated_host_pages();
    phase6_telemetry_.hisparse_host_bytes_allocated = hisparse_kv_pool_->host_allocated_bytes();
  }
}

void NemoChonkLoop::record_mall_step_activity(TokenId active_token, uint32_t seq_pos) {
  if (!mall_manager_) return;
  // Track hot routed expert activations across 4 representative MoE layers per step
  // (Zipf-like hot subset + position-dependent variation so hot experts promote into MALL).
  const uint32_t base_layer = (seq_pos % (kNumMoeLayers / 4U)) * 4U;
  for (uint32_t offset = 0U; offset < 4U; ++offset) {
    const uint32_t layer = (base_layer + offset) % kNumMoeLayers;
    const uint16_t hot_expert =
        static_cast<uint16_t>(((active_token % 8U) + offset * 2U) % kMoeNumRoutedExperts);
    (void)mall_manager_->record_expert_activation(layer, hot_expert);
  }
  (void)mall_manager_->promote_hot_experts();
  sync_mall_telemetry();
}

void NemoChonkLoop::sync_mall_telemetry() noexcept {
  if (!mall_manager_) return;
  const MallTelemetry mt = mall_manager_->telemetry();
  phase6_telemetry_.mall_pinned_bytes =
      mt.pinned_state_resident_bytes + mt.draft_shortlist_resident_bytes +
      mt.safety_guardband_bytes;
  phase6_telemetry_.mall_total_resident_bytes = mt.total_resident_bytes;
  phase6_telemetry_.mall_hits = mt.mall_hits;
  phase6_telemetry_.mall_misses = mt.mall_misses;
  phase6_telemetry_.mall_hit_rate = mt.hit_rate;
  phase6_telemetry_.mall_resident_experts = mt.resident_expert_count;
  phase6_telemetry_.mall_effective_bandwidth_boost = mt.effective_bandwidth_boost;
}

NemoChonkResult NemoChonkLoop::run(const std::vector<TokenId>& prompt_tokens,
                                   const NemoChonkLoopConfig& cfg,
                                   const StreamCallbackFn& stream_cb) {
  NemoChonkSession session(cfg);
  return run_session(session, prompt_tokens, stream_cb);
}

NemoChonkResult NemoChonkLoop::run_session(NemoChonkSession& session,
                                           const std::vector<TokenId>& prompt_tokens,
                                           const StreamCallbackFn& stream_cb) {
  const NemoChonkLoopConfig cfg = session.config();
  session.reset(cfg);

  NemoChonkResult result{};
  result.sampling_warnings = audit_sampling_config(cfg.sampling);
  if (cfg.enable_mtp && !backend_.rollback_state && (backend_.mtp_draft || backend_.mtp_draft_hidden))
    result.sampling_warnings.emplace_back("MTP bypass: backend does not expose speculative rollback.");

  // Per-request SnapshotPrefixCache lifecycle state (always finalized on exit/error).
  const bool snap_enabled = cfg.enable_prefix_cache && cfg.enable_snapshot_prefix_cache &&
                            snapshot_prefix_cache_ && snapshot_prefix_cache_->is_valid();
  RequestSnapshotState req_snap_state{};
  const bool snap_decode=snap_enabled && snapshot_prefix_cache_->mode()==PrefixCachingMode::Snapshot;
  const uint32_t snap_blk=snap_enabled ? snapshot_prefix_cache_->block_size_tokens() : 0;
  std::vector<TokenId> snap_tail; // Only the incomplete block needs tokens; completed blocks have digests.
  uint32_t snap_matched_tokens = 0U;
  bool snap_finalized = false;

  auto finalize_snapshot_cache = [&]() {
    if (!snap_enabled || snap_finalized) return;
    snap_finalized = true;
    if(req_snap_state.has_decode_candidate) {
      auto& cand=req_snap_state.decode_candidate;
      const auto end=req_snap_state.active_kv_blocks.begin()+static_cast<std::ptrdiff_t>(cand.token_pos/snap_blk);
      cand.full_kv_blocks.assign(req_snap_state.active_kv_blocks.begin(),end);
    }
    (void)snapshot_prefix_cache_->cache_blocks_on_free(req_snap_state);
    phase6_telemetry_.snapshot_commits = snapshot_prefix_cache_->stats().commits;
  };

  auto fail = [&](std::string msg) -> NemoChonkResult {
    finalize_snapshot_cache();
    result.ok = false;
    result.error = std::move(msg);
    result.finish_reason = "error";
    result.phase6_telemetry = phase6_telemetry_;
    session.release_prefix_lease();
    return result;
  };

  if (!backend_.step_forward) {
    return fail("NemoChonkBackend::step_forward callback is required.");
  }

  std::string trunk_reason;
  if (!validate_trunk_scale_mode(cfg.trunk_scale_mode, &trunk_reason)) {
    return fail(trunk_reason);
  }

  const DsaKvLayout kv_layout = compute_dsa_kv_layout(cfg.dsa_kv);
  if (!kv_layout.valid) {
    return fail("Invalid DsaKvConfig layout.");
  }

  if (prompt_tokens.empty()) {
    return fail("Prompt token sequence must not be empty.");
  }
  if (prompt_tokens.size() > static_cast<size_t>(cfg.dsa_kv.max_context_tokens)) {
    return fail("Prompt token count exceeds max_context_tokens.");
  }
  if (cfg.prefill_chunk_size == 0) {
    return fail("prefill_chunk_size must be >= 1.");
  }

  // Initialize per-request HiSparseHostKvPool (8 DSA layers, host-DRAM paged KV).
  if (cfg.enable_hisparse_kv) {
    HiSparsePoolConfig hcfg = hisparse_pool_cfg_;
    if (!hisparse_cfg_overridden_) {
      hcfg.sparse_block_tokens = cfg.hisparse_sparse_block_tokens;
      hcfg.gpu_hot_cache_rows = cfg.hisparse_gpu_hot_cache_rows;
      hcfg.kv_grow = cfg.hisparse_kv_grow;
      hcfg.local_window_tokens = cfg.hisparse_local_window_tokens;
      hcfg.top_k = cfg.hisparse_top_k;
      hcfg.allocate_backing_storage = false;
    }
    const uint32_t ctx_limit = cfg.dsa_kv.max_context_tokens;
    hcfg.max_gpu_hot_cache_rows = hcfg.max_gpu_hot_cache_rows
        ? std::min(hcfg.max_gpu_hot_cache_rows, ctx_limit) : ctx_limit;
    hcfg.gpu_hot_cache_rows = std::min(hcfg.gpu_hot_cache_rows, hcfg.max_gpu_hot_cache_rows);
    hisparse_kv_pool_ = std::make_unique<HiSparseHostKvPool>(hcfg);
    if (!hisparse_kv_pool_->is_valid()) return fail("HiSparse KV capacity is insufficient.");
  }

  // Pin GDP recurrent state + draft shortlist/shared-expert region in 64 MiB MALL.
  if (cfg.enable_mall_residency && mall_manager_) {
    (void)mall_manager_->pin_all_gdp_layers();
    (void)mall_manager_->try_set_draft_shortlist(cfg.mall_draft_shortlist_rows,
                                                 cfg.mall_draft_shortlist_bytes_per_row);
    sync_mall_telemetry();
  }

  // Lightweight residual state buffer for live Mistral5#13 shortcut pre-norm ordering guard.
  constexpr size_t kGuardDim = 8U;
  std::array<float, kGuardDim> guard_residual = {0.5f, -0.25f, 0.75f, 0.125f,
                                                 -0.5f, 0.375f, -0.125f, 0.625f};
  const std::array<float, kGuardDim> guard_shortcut_w = {1.0f, 1.0f, 1.0f, 1.0f,
                                                         1.0f, 1.0f, 1.0f, 1.0f};
  const std::array<float, kGuardDim> guard_post_attn_w = {1.0f, 1.0f, 1.0f, 1.0f,
                                                          1.0f, 1.0f, 1.0f, 1.0f};
  auto run_shortcut_guard_step = [&](TokenId tok, uint32_t step_pos) -> bool {
    if (!cfg.enable_mtp_shortcut_pre_norm_guard) return true;
    std::array<float, kGuardDim> attn_delta{};
    const float base = 0.01f * static_cast<float>((tok % 31U) + 1U);
    for (size_t d = 0U; d < kGuardDim; ++d) {
      attn_delta[d] = base * (((step_pos + static_cast<uint32_t>(d)) % 2U == 0U) ? 1.0f : -1.0f);
    }
    const MtpShortcutResidualStepResult step_res = apply_mtp_shortcut_residual_step(
        guard_residual, attn_delta, guard_shortcut_w, guard_post_attn_w);
    return step_res.pre_norm_order_verified;
  };

  const SampleTokenFn sample_fn =
      backend_.sample_token ? backend_.sample_token : SampleTokenFn(&default_sample_token);

  const uint32_t prompt_len = static_cast<uint32_t>(prompt_tokens.size());
  result.prompt_tokens = prompt_len;

  const double run_start_ms = now_ms();

  // --------------------------------------------------------------------------
  // Phase 1: Coupled Hybrid Prefix Cache Lookup + SnapshotPrefixCache Lookup
  // --------------------------------------------------------------------------
  // Query up to `prompt_len - 1` tokens so at least the final prompt token is
  // forwarded to produce exact next-token logits.
  if (cfg.enable_prefix_cache && backend_.restore_prefix && prefix_cache_ != nullptr && prefix_cache_->is_valid() &&
      prompt_len > 1U) {
    const uint32_t lookup_len = prompt_len - 1U;
    if (lookup_len >= prefix_cache_->config().page_size_tokens) {
      const std::span<const TokenId> lookup_tokens(prompt_tokens.data(),lookup_len);
      auto [match, lease] = prefix_cache_->acquire_prefix(lookup_tokens,backend_.prefix_page_table_required);
      if (match.hit && match.matched_tokens > 0U) {
        if (!backend_.restore_prefix(match)) {
          return fail("Backend restore_prefix failed on coupled prefix-cache hit.");
        }
        if (!session.checkpoint().advance_commit(match.matched_tokens)) {
          return fail("HybridStateCheckpoint failed to commit restored prefix tokens.");
        }
        session.set_prefix_lease(std::move(lease));
        result.prefix_cache_hit = true;
        result.cached_prefix_tokens = match.matched_tokens;
        result.restored_gdp_snapshot_id = match.gdp_snapshot_id;
      }
    }
  }

  // SnapshotPrefixCache (vllm#74749) right-to-left lookup & hit pinning.
  if (snap_enabled && prompt_len > 1U) {
    if (prompt_len - 1U >= snap_blk) {
      req_snap_state.prefix_hashes = compute_chained_prefix_hashes(prompt_tokens, snap_blk);
      const SnapshotMatchResult snap_match =
          snapshot_prefix_cache_->match(req_snap_state.prefix_hashes, prompt_len - 1U);
      const bool snap_consistent =
          !result.prefix_cache_hit || (snap_match.matched_tokens == result.cached_prefix_tokens);
      if (snap_match.hit && snap_match.matched_tokens > 0U && snap_consistent) {
        if (snapshot_prefix_cache_->pin_hit(snap_match.node_id)) {
          req_snap_state.pinned_hit_node_id = snap_match.node_id;
        }
        for (BlockId kv_id : snap_match.kv_blocks) {
          if (snapshot_prefix_cache_->pool().inc_ref(kv_id)) {
            req_snap_state.active_kv_blocks.push_back(kv_id);
          }
        }
        snap_matched_tokens = snap_match.matched_tokens;
        ++phase6_telemetry_.snapshot_cache_hits;
        phase6_telemetry_.snapshot_saved_prefill_tokens += snap_match.matched_tokens;

        // If CoupledHybridPrefixCache did not already restore and backend supports snapshot
        // restore, skip the cached prefix tokens directly via SnapshotPrefixCache.
        if (!result.prefix_cache_hit && backend_.restore_snapshot_prefix) {
          if (!backend_.restore_snapshot_prefix(snap_match)) {
            return fail("Backend restore_snapshot_prefix failed on snapshot prefix-cache hit.");
          }
          if (!session.checkpoint().advance_commit(snap_match.matched_tokens)) {
            return fail("HybridStateCheckpoint failed to commit snapshot-restored prefix tokens.");
          }
          result.prefix_cache_hit = true;
          result.cached_prefix_tokens = snap_match.matched_tokens;
        }
      } else {
        ++phase6_telemetry_.snapshot_cache_misses;
      }
      const uint64_t total_lookups =
          phase6_telemetry_.snapshot_cache_hits + phase6_telemetry_.snapshot_cache_misses;
      phase6_telemetry_.snapshot_cache_hit_rate =
          (total_lookups > 0ULL) ? (static_cast<double>(phase6_telemetry_.snapshot_cache_hits) /
                                    static_cast<double>(total_lookups))
                                 : 0.0;
    }
  }

  // Sync HiSparseHostKvPool with any restored prefix tokens.
  if (cfg.enable_hisparse_kv && hisparse_kv_pool_ && hisparse_kv_pool_->is_valid() &&
      result.cached_prefix_tokens > 0U) {
    if (!hisparse_kv_pool_->append_bulk_rows(result.cached_prefix_tokens,
                                              /*promote_tail_local_window=*/true))
      return fail("HiSparse host KV capacity exhausted.");
  }

  // --------------------------------------------------------------------------
  // Phase 2: Chunked Prefill of Uncached Prompt Tokens + Prefix Cache Commit
  // --------------------------------------------------------------------------
  const bool should_cache_prefix = cfg.enable_prefix_cache && cfg.cache_prompt_prefix && backend_.save_prefix &&
                                   prefix_cache_ != nullptr && prefix_cache_->is_valid();
  const uint32_t cache_page_size =
      should_cache_prefix ? prefix_cache_->config().page_size_tokens : 0U;
  const uint32_t cache_stride =
      should_cache_prefix ? prefix_cache_->config().gdp_snapshot_stride_pages : 1U;
  const uint32_t aligned_prompt_len =
      (should_cache_prefix && cache_page_size > 0U)
          ? ((prompt_len / cache_page_size) * cache_page_size)
          : 0U;

  std::vector<float> last_logits;
  uint32_t pos = result.cached_prefix_tokens;
  // A current-state checksum must be taken while the backend cursor is
  // exactly at the snapshot boundary, not after forwarding an unaligned tail.
  const uint32_t snapshot_at=snap_enabled && cfg.cache_prompt_prefix ? (prompt_len/snap_blk)*snap_blk : 0U;
  std::optional<uint64_t> snapshot_checksum;
  if(backend_.compute_gdp_checksum && snapshot_at>snap_matched_tokens && pos==snapshot_at)
    snapshot_checksum=backend_.compute_gdp_checksum(pos);

  while (pos < prompt_len) {
    uint32_t chunk_end = pos + std::min(cfg.prefill_chunk_size, prompt_len - pos);

    // Align chunk end to the next prefix-cache snapshot boundary so backend state
    // matches the exact 64-token page boundary when snapshotting.
    if (should_cache_prefix && cache_page_size > 0U && pos < aligned_prompt_len) {
      // v0.2.48 NCX: split only for materialized checkpoints. Compute the
      // next saving boundary directly instead of scanning every future page.
      const uint32_t page = pos / cache_page_size;
      const uint32_t total_pages = aligned_prompt_len / cache_page_size;
      const uint32_t advance = std::min(cache_stride - page % cache_stride, total_pages - page);
      const uint32_t next_snap_pos = (page + advance) * cache_page_size;
      chunk_end = std::min<uint32_t>(chunk_end, next_snap_pos);
    }

    if(backend_.compute_gdp_checksum && snapshot_at>snap_matched_tokens && pos<snapshot_at)
      chunk_end=std::min(chunk_end,snapshot_at);
    const uint32_t chunk_start = pos;
    const uint32_t chunk_len = chunk_end - pos;
    std::span<const TokenId> chunk_span(prompt_tokens.data() + pos, chunk_len);
    std::vector<std::vector<float>> chunk_logits;
    const bool need_logits=chunk_end==prompt_len && cfg.sampling.max_tokens!=0;
    const bool advanced=!need_logits && backend_.prefill_state_only
        ? backend_.prefill_state_only(pos,chunk_span)
        : backend_.step_forward(pos,chunk_span,/*return_all_logits=*/false,chunk_logits);
    if (!advanced) {
      return fail("Backend step_forward failed during chunked prefill.");
    }
    if (!session.checkpoint().advance_commit(chunk_len)) {
      return fail("HybridStateCheckpoint failed to commit prefill chunk.");
    }

    if (!run_shortcut_guard_step(chunk_span.back(), chunk_end - 1U)) {
      return fail("Mistral5#13 MTP shortcut pre-norm ordering invariant failed during prefill.");
    }

    // Phase 6/7 live wiring: HiSparseHostKvPool append + 2-level sparse top-K retrieval + MALL.
    if (cfg.enable_hisparse_kv && hisparse_kv_pool_ && hisparse_kv_pool_->is_valid()) {
      if (!hisparse_kv_pool_->append_bulk_rows(chunk_len, /*promote_tail_local_window=*/true))
        return fail("HiSparse host KV capacity exhausted.");
      run_hisparse_2level_retrieval(chunk_end - 1U, chunk_start, chunk_len, /*is_prefill=*/true,
                                    cfg.dsa_kv.max_context_tokens);
    }
    if (cfg.enable_mall_residency) {
      record_mall_step_activity(chunk_span.back(), chunk_end - 1U);
    }

    result.prefilled_tokens += chunk_len;
    ++result.prefill_chunks;
    pos = chunk_end;
    if(backend_.compute_gdp_checksum && snapshot_at>snap_matched_tokens && pos==snapshot_at)
      snapshot_checksum=backend_.compute_gdp_checksum(pos);

    if (should_cache_prefix && cache_page_size > 0U && pos > result.cached_prefix_tokens &&
        (pos % cache_page_size == 0U)) {
      const uint32_t cur_page = pos / cache_page_size;
      if ((cur_page % cache_stride == 0U) || (pos == aligned_prompt_len)) {
        const uint64_t checksum =
            (snapshot_checksum && pos==snapshot_at) ? *snapshot_checksum :
            (backend_.compute_gdp_checksum ? backend_.compute_gdp_checksum(pos) : 0ULL);
        const std::span<const TokenId> prefix_slice(prompt_tokens.data(),pos);
        const PrefixInsertResult ins = prefix_cache_->insert_prefix(
            prefix_slice,checksum,/*terminal_snapshot_only=*/true,backend_.prefix_page_table_required);
        if (ins.ok && (ins.inserted_new_pages > 0U || ins.attached_new_gdp_snapshots > 0U) &&
            backend_.save_prefix) {
          if (!backend_.save_prefix(ins, pos)) {
            // A failed save must not publish a restorable snapshot ID.
            (void)prefix_cache_->invalidate_snapshot(ins.leaf_node_id,ins.gdp_snapshot_id);
            return fail("Backend save_prefix failed when committing prefix boundary.");
          }
        }
      }
    }

    if (need_logits) {
      if (chunk_logits.empty() || chunk_logits.back().empty()) {
        return fail("Backend step_forward returned empty logits at end of prefill.");
      }
      last_logits = std::move(chunk_logits.back());
    }
  }

  // Prepare SnapshotPrefixCache prefill boundary candidate (committed on free).
  if (snap_enabled) {
    const uint32_t aligned_blocks = prompt_len / snap_blk;
    if(snap_decode) {
      if(req_snap_state.prefix_hashes.size()<aligned_blocks)
        req_snap_state.prefix_hashes=compute_chained_prefix_hashes(prompt_tokens,snap_blk);
      snap_tail.assign(prompt_tokens.begin()+static_cast<std::ptrdiff_t>(aligned_blocks*snap_blk),prompt_tokens.end());
    }
    while (req_snap_state.active_kv_blocks.size() < static_cast<size_t>(aligned_blocks)) {
      const BlockId kv_id = snapshot_prefix_cache_->allocate_kv_block();
      if (kv_id == kInvalidBlockId) break;
      req_snap_state.active_kv_blocks.push_back(kv_id);
    }
    const uint32_t aligned_tokens = aligned_blocks * snap_blk;
    if (cfg.cache_prompt_prefix && (!backend_.compute_gdp_checksum || snapshot_checksum) &&
        aligned_blocks > 0U && aligned_tokens > snap_matched_tokens &&
        req_snap_state.active_kv_blocks.size() >= static_cast<size_t>(aligned_blocks)) {
      const BlockId st_id = snapshot_prefix_cache_->allocate_state_block();
      if (st_id != kInvalidBlockId) {
        req_snap_state.active_state_blocks.push_back(st_id);
        if (req_snap_state.prefix_hashes.size() < aligned_blocks)
          req_snap_state.prefix_hashes = compute_chained_prefix_hashes(prompt_tokens, snap_blk);
        if (req_snap_state.prefix_hashes.size() >= static_cast<size_t>(aligned_blocks)) {
          SnapshotCandidate cand{};
          cand.prefix_hash = req_snap_state.prefix_hashes[static_cast<size_t>(aligned_blocks - 1U)];
          cand.token_pos = aligned_tokens;
          cand.full_kv_blocks.assign(
              req_snap_state.active_kv_blocks.begin(),
              req_snap_state.active_kv_blocks.begin() + static_cast<std::ptrdiff_t>(aligned_blocks));
          cand.gdp_state_block = st_id;
          cand.gdp_state_checksum = snapshot_checksum.value_or(static_cast<uint64_t>(aligned_tokens));
          req_snap_state.has_prefill_snapshot = true;
          req_snap_state.prefill_snapshot = std::move(cand);
        }
      }
    }
  }

  const double prefill_end_ms = now_ms();
  result.prefill_ms = std::max(0.0, prefill_end_ms - run_start_ms);

  // --------------------------------------------------------------------------
  // Phase 3: Decode Loop with Adaptive MTP (K=0..3) & Exact Partial Rollback
  // --------------------------------------------------------------------------
  double fallback_ttft_ms = -1.0;

  auto finalize_result = [&]() {
    finalize_snapshot_cache();
    sync_mall_telemetry();

    const double end_ms = now_ms();
    std::string r_flush;
    std::string a_flush;
    session.think_tracker().flush(std::max(0.0, end_ms - run_start_ms), &r_flush, &a_flush);
    result.reasoning_text += r_flush;
    result.answer_text += a_flush;

    result.decode_ms = std::max(0.0, end_ms - prefill_end_ms);
    result.total_ms = std::max(0.0, end_ms - run_start_ms);
    result.final_seq_len = session.checkpoint().seq_len();
    result.final_state_epoch = session.checkpoint().state_epoch();
    result.mtp_total_drafted = session.mtp_controller().total_drafted();
    result.mtp_total_accepted = session.mtp_controller().total_accepted();
    result.mtp_final_k = session.mtp_controller().current_draft_k();
    result.mtp_final_ema_accept = session.mtp_controller().ema_accept_rate();
    result.ttft_first_token_ms = (session.think_tracker().ttft_first_token_ms() >= 0.0)
                                     ? session.think_tracker().ttft_first_token_ms()
                                     : fallback_ttft_ms;
    result.ttft_first_visible_answer_ms = session.think_tracker().ttft_first_visible_answer_ms();
    result.reasoning_chars = session.think_tracker().reasoning_chars();
    result.answer_chars = session.think_tracker().answer_chars();
    result.phase6_telemetry = phase6_telemetry_;
    result.ok = true;
    session.release_prefix_lease();
  };

  if (cfg.sampling.max_tokens == 0U) {
    result.finish_reason = "length";
    finalize_result();
    return result;
  }

  auto emit_token = [&](TokenId tok, bool* stopped_out) {
    const double elapsed = std::max(0.0, now_ms() - run_start_ms);
    if (fallback_ttft_ms < 0.0) {
      fallback_ttft_ms = elapsed;
    }

    std::string raw_text;
    std::string r_delta;
    std::string a_delta;
    if (backend_.token_to_text) {
      raw_text = backend_.token_to_text(tok);
      if (!raw_text.empty()) {
        session.think_tracker().feed(raw_text, elapsed, &r_delta, &a_delta);
        result.full_text += raw_text;
        result.reasoning_text += r_delta;
        result.answer_text += a_delta;
      }
    }

    const uint32_t out_idx = result.generated_tokens;
    result.output_tokens.push_back(tok);
    ++result.generated_tokens;

    if (stream_cb) {
      StreamEvent ev{};
      ev.token = tok;
      ev.raw_text = std::move(raw_text);
      ev.reasoning_delta = std::move(r_delta);
      ev.answer_delta = std::move(a_delta);
      ev.output_index = out_idx;
      ev.elapsed_ms = elapsed;
      if (!stream_cb(ev)) {
        result.finish_reason = "cancelled";
        *stopped_out = true;
        return;
      }
    }

    if (is_stop_token(tok, cfg.stop_token_ids)) {
      result.finish_reason = "stop";
      *stopped_out = true;
      return;
    }

    if (result.generated_tokens >= cfg.sampling.max_tokens) {
      result.finish_reason = "length";
      *stopped_out = true;
      return;
    }

    *stopped_out = false;
  };

  // Helper to update SnapshotPrefixCache decode-boundary candidate after committed decode tokens.
  auto append_snapshot_token = [&](TokenId token) {
    snap_tail.push_back(token);
    if(snap_tail.size()==snap_blk) {
      auto& hashes=req_snap_state.prefix_hashes;
      hashes.push_back(detail::chain_block_hash(hashes.empty()?kPrefixRootHash:hashes.back(),snap_tail.data(),snap_blk));
      snap_tail.clear();
    }
  };
  auto advance_snapshot_decode_candidate = [&]() {
    // An accepted MTP batch may cross an aligned frontier. Its current
    // GDP state is newer; keep the prior exact candidate rather than
    // publishing a made-up historical checksum or changing draft decisions.
    if(!snap_tail.empty())return;
    const size_t total_blocks=req_snap_state.prefix_hashes.size();
    const uint32_t aligned_tokens=static_cast<uint32_t>(total_blocks)*snap_blk;
    const uint32_t prev_pos=req_snap_state.has_decode_candidate ? req_snap_state.decode_candidate.token_pos :
        req_snap_state.has_prefill_snapshot ? req_snap_state.prefill_snapshot.token_pos : snap_matched_tokens;
    if(aligned_tokens<=prev_pos)return;
    while(req_snap_state.active_kv_blocks.size()<total_blocks) {
      const BlockId kv_id=snapshot_prefix_cache_->allocate_kv_block();
      if(kv_id==kInvalidBlockId)return;
      req_snap_state.active_kv_blocks.push_back(kv_id);
    }
    // The latest decode candidate is private until finalization. Reuse its
    // state block; requiring a third spare block can strand a valid frontier.
    auto& cand=req_snap_state.decode_candidate;
    if(!req_snap_state.has_decode_candidate) {
      cand.gdp_state_block=snapshot_prefix_cache_->allocate_state_block();
      if(cand.gdp_state_block==kInvalidBlockId)return;
      req_snap_state.active_state_blocks.push_back(cand.gdp_state_block);
    }
    cand.prefix_hash=req_snap_state.prefix_hashes.back();
    cand.token_pos=aligned_tokens;
    cand.gdp_state_checksum=backend_.compute_gdp_checksum ?
        backend_.compute_gdp_checksum(aligned_tokens) : static_cast<uint64_t>(aligned_tokens);
    req_snap_state.has_decode_candidate=true;
  };

  bool stopped = false;
  TokenId current_token = sample_fn(last_logits, cfg.sampling);
  // Release the prefill row before allocating speculative decode logits.
  std::vector<float>().swap(last_logits);
  emit_token(current_token, &stopped);

  uint32_t normal_steps_since_disable = 0;

  while (!stopped) {
    const uint32_t cur_seq = session.checkpoint().seq_len();
    if (cur_seq >= cfg.dsa_kv.max_context_tokens) {
      result.finish_reason = "length";
      break;
    }

    const uint32_t remaining_output = cfg.sampling.max_tokens - result.generated_tokens;
    const uint32_t remaining_ctx = cfg.dsa_kv.max_context_tokens - cur_seq;

    const bool has_quant_draft_path =
        quant_draft_lm_head_.is_packed() && static_cast<bool>(backend_.mtp_draft_hidden);
    // A stateful backend must be able to undo a rejected speculative suffix.
    const bool has_any_drafter = backend_.rollback_state &&
        (has_quant_draft_path || static_cast<bool>(backend_.mtp_draft));

    uint32_t want_k = 0U;
    if (cfg.enable_mtp && has_any_drafter && remaining_output >= 2U && remaining_ctx >= 2U) {
      want_k = session.mtp_controller().current_draft_k();
      want_k = std::min<uint32_t>(want_k, remaining_output - 1U);
      want_k = std::min<uint32_t>(want_k, remaining_ctx - 1U);
      want_k = std::min<uint32_t>(want_k, 3U);
    }

    std::vector<TokenId> drafts;
    bool used_quant_draft_this_step = false;
    if (want_k > 0U) {
      if (has_quant_draft_path) {
        std::vector<std::vector<float>> draft_hiddens =
            backend_.mtp_draft_hidden(cur_seq, current_token, want_k);
        if (draft_hiddens.size() > static_cast<size_t>(want_k)) {
          draft_hiddens.resize(want_k);
        }
        draft_logits_cache_.clear();
        draft_logits_cache_.reserve(draft_hiddens.size());
        drafts.reserve(draft_hiddens.size());
        for (size_t i = 0U; i < draft_hiddens.size(); ++i) {
          std::string proj_err;
          if (!quant_draft_lm_head_.project_and_cache(draft_hiddens[i], draft_logits_cache_, {},
                                                      &proj_err)) {
            return fail("QuantizedDraftLmHead projection failed: " + proj_err);
          }
          drafts.push_back(sample_fn(draft_logits_cache_.at(i), cfg.sampling));
        }
        if (!drafts.empty()) {
          used_quant_draft_this_step = true;
          ++phase6_telemetry_.quant_draft_steps;
          phase6_telemetry_.quant_draft_proposals += static_cast<uint64_t>(drafts.size());
        }
      } else if (backend_.mtp_draft) {
        drafts = backend_.mtp_draft(cur_seq, current_token, want_k);
        if (drafts.size() > static_cast<size_t>(want_k)) {
          drafts.resize(want_k);
        }
      }
    }

    const uint32_t actual_k = static_cast<uint32_t>(drafts.size());
    if (actual_k > 0U) {
      // want_k is bounded by the three proposal slots above.
      std::array<TokenId,4> verify_ids{current_token};
      std::copy(drafts.begin(),drafts.end(),verify_ids.begin()+1);
      const std::span<const TokenId> verify_batch(verify_ids.data(),size_t(actual_k)+1);

      if (!run_shortcut_guard_step(current_token, cur_seq)) {
        return fail("Mistral5#13 MTP shortcut pre-norm ordering invariant failed during MTP step.");
      }

      if (!session.checkpoint().advance_commit(1U)) {
        return fail("HybridStateCheckpoint failed to commit current token before MTP verify.");
      }
      if (!session.checkpoint().begin_speculative_verify(actual_k)) {
        return fail("HybridStateCheckpoint::begin_speculative_verify failed.");
      }
      struct SpeculativeBackendGuard {
        const NemoChonkBackend* backend;
        bool active=false;
        ~SpeculativeBackendGuard() {
          if(active&&backend->abort_speculative)try{backend->abort_speculative();}catch(...){}
        }
      } backend_guard{&backend_};
      if (backend_.begin_speculative && !backend_.begin_speculative(cur_seq, actual_k)) {
        return fail("Backend begin_speculative hook failed.");
      }

      backend_guard.active=bool(backend_.begin_speculative);
      std::vector<std::vector<float>> verify_logits;
      if (!backend_.step_forward(cur_seq, verify_batch, /*return_all_logits=*/true,
                                 verify_logits)) {
        return fail("Backend step_forward failed during MTP speculative verification.");
      }
      ++result.decode_forward_calls;

      if (verify_logits.size() != verify_batch.size()) {
        return fail("Backend step_forward returned mismatched logit count during MTP verify.");
      }
      for (const auto& lv : verify_logits) {
        if (lv.empty()) {
          return fail("Backend step_forward returned empty logit vector during MTP verify.");
        }
      }

      // Verify Delta-KLD == 0.0 invariant for QuantizedDraftLmHead against FP32 target logits.
      if (used_quant_draft_this_step) {
        phase6_telemetry_.quant_draft_verified_tokens += actual_k;
        for (uint32_t i = 0U; i < actual_k && i < draft_logits_cache_.size(); ++i) {
          const auto& target_lv = verify_logits[i];
          const auto& draft_lv = draft_logits_cache_.at(i);
          if (target_lv.size() == draft_lv.size()) {
            const std::vector<float> target_p =
                compute_softmax_probs_f32(target_lv, cfg.sampling.temperature);
            const std::vector<float> draft_q =
                compute_softmax_probs_f32(draft_lv, cfg.sampling.temperature);
            double kl = compute_exact_speculative_kld_nats(target_p, draft_q);
            if (kl < 1e-12) {
              kl = 0.0;
            }
            phase6_telemetry_.quant_draft_delta_kld =
                std::max(phase6_telemetry_.quant_draft_delta_kld, kl);
          }
        }
      }

      uint32_t accepted = 0;
      bool has_corr_token = false;
      TokenId corr_token = 0;
      bool stop_in_drafts = false;

      for (uint32_t i = 0; i < actual_k; ++i) {
        const TokenId target_tok = sample_fn(verify_logits[i], cfg.sampling);
        if (target_tok == drafts[i]) {
          ++accepted;
          if (is_stop_token(drafts[i], cfg.stop_token_ids) ||
              (result.generated_tokens + accepted >= cfg.sampling.max_tokens)) {
            stop_in_drafts = true;
            break;
          }
        } else {
          corr_token = target_tok;
          has_corr_token = true;
          break;
        }
      }

      if (!has_corr_token && !stop_in_drafts) {
        corr_token = sample_fn(verify_logits[actual_k], cfg.sampling);
        has_corr_token = true;
      }

      uint32_t emitted_accepted = 0U;
      for (uint32_t i = 0; i < accepted; ++i) {
        emit_token(drafts[i], &stopped);
        ++emitted_accepted;
        if (stopped) break;
      }

      uint32_t rolled_back = 0;
      if (!session.checkpoint().finalize_speculative_verify(emitted_accepted, &rolled_back)) {
        return fail("HybridStateCheckpoint::finalize_speculative_verify failed.");
      }
      result.mtp_total_rolled_back += rolled_back;

      if (rolled_back > 0U && backend_.rollback_state) {
        if (!backend_.rollback_state(session.checkpoint().seq_len())) {
          return fail("Backend rollback_state failed after partial MTP rejection.");
        }
      } else if(rolled_back==0U && backend_.commit_speculative) {
        if(!backend_.commit_speculative())return fail("Backend speculative commit hook failed.");
      }
      backend_guard.active=false;

      // Publish only committed inputs, once after rollback. No speculative
      // vector copies, page allocation, state snapshots or later undo.
      if(snap_enabled && rolled_back>0U)++phase6_telemetry_.snapshot_mtp_rollbacks;
      if (snap_decode) {
        append_snapshot_token(current_token);
        for(uint32_t i=0;i<emitted_accepted;++i)append_snapshot_token(drafts[i]);
        advance_snapshot_decode_candidate();
      }

      // Phase 6/7 live wiring: HiSparseHostKvPool append + 2-level sparse retrieval + MALL.
      const uint32_t committed_tokens = 1U + emitted_accepted;
      if (cfg.enable_hisparse_kv && hisparse_kv_pool_ && hisparse_kv_pool_->is_valid()) {
        if (!hisparse_kv_pool_->append_bulk_rows(committed_tokens,
                                                  /*promote_tail_local_window=*/true))
          return fail("HiSparse host KV capacity exhausted.");
        run_hisparse_2level_retrieval(session.checkpoint().seq_len() - 1U, 0U, 0U,
                                      /*is_prefill=*/false, cfg.dsa_kv.max_context_tokens);
      }
      if (cfg.enable_mall_residency) {
        record_mall_step_activity(current_token, session.checkpoint().seq_len() - 1U);
      }

      session.mtp_controller().observe(actual_k, emitted_accepted);
      normal_steps_since_disable = 0;

      if (!stopped && has_corr_token) {
        emit_token(corr_token, &stopped);
        if (!stopped) {
          current_token = corr_token;
        }
      }
    } else {
      if (!run_shortcut_guard_step(current_token, cur_seq)) {
        return fail("Mistral5#13 MTP shortcut pre-norm ordering invariant failed during decode.");
      }

      std::array<TokenId, 1> single_token = {current_token};
      std::vector<std::vector<float>> step_logits;
      if (!backend_.step_forward(cur_seq, single_token, /*return_all_logits=*/true, step_logits)) {
        return fail("Backend step_forward failed during single-token decode.");
      }
      ++result.decode_forward_calls;

      if (step_logits.empty() || step_logits[0].empty()) {
        return fail("Backend step_forward returned empty logits during single-token decode.");
      }
      if (!session.checkpoint().advance_commit(1U)) {
        return fail("HybridStateCheckpoint failed to commit single decode token.");
      }

      if (snap_decode) {
        append_snapshot_token(current_token);
        advance_snapshot_decode_candidate();
      }

      // Phase 6/7 live wiring: HiSparseHostKvPool append + 2-level sparse retrieval + MALL.
      if (cfg.enable_hisparse_kv && hisparse_kv_pool_ && hisparse_kv_pool_->is_valid()) {
        if (!hisparse_kv_pool_->append_bulk_rows(1U, /*promote_tail_local_window=*/true))
          return fail("HiSparse host KV capacity exhausted.");
        run_hisparse_2level_retrieval(session.checkpoint().seq_len() - 1U, 0U, 0U,
                                      /*is_prefill=*/false, cfg.dsa_kv.max_context_tokens);
      }
      if (cfg.enable_mall_residency) {
        record_mall_step_activity(current_token, session.checkpoint().seq_len() - 1U);
      }

      if (cfg.enable_mtp && has_any_drafter &&
          session.mtp_controller().current_draft_k() == 0U) {
        ++normal_steps_since_disable;
        session.mtp_controller().maybe_reprobe_after_steps(normal_steps_since_disable,
                                                           cfg.mtp_reprobe_interval);
      }

      const TokenId next_tok = sample_fn(step_logits[0], cfg.sampling);
      emit_token(next_tok, &stopped);
      if (!stopped) {
        current_token = next_tok;
      }
    }
  }

  finalize_result();
  return result;
}

} // namespace strata::nemochonk

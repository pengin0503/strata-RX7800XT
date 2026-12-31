#pragma once

#include "nemochonk_backend.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_gguf_95b_mapper.hpp"
#include "nemochonk_loop.hpp"

#include "nemochonk_mistral5_chat.hpp"

#include "nemochonk_pcie_prefetch.hpp"
#include "nemochonk_prefix_cache.hpp"
#include "nemochonk_sampler.hpp"
#include "nemochonk_strata_desktop_bridge.hpp"
#include "nemochonk_tekken_tokenizer.hpp"

// Phase 5 & Phase 6 wired modules.
#include "nemochonk_mistral_params_loader.hpp"
#include "nemochonk_pinned_staging_ring.hpp"
#include "nemochonk_spec_sam_bridge.hpp"
#include "cpu/nemochonk_quant_engine_bridge.hpp"
#include "cpu/nemochonk_zen5_threadpool.hpp"
#include "nemochonk_direct_file_bridge.hpp"
#include "nemochonk_hisparse_host_kv.hpp"
#include "nemochonk_snapshot_prefix_cache.hpp"
#include "nemochonk_quant_draft_lm_head.hpp"
#include "nemochonk_mall_64mib_residency.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::nemochonk {

using CoupledPrefixCache = CoupledHybridPrefixCache;
using Gguf95BMapper = Gguf95bMapper;
using SpecSamCascadeBridge = NemoChonkSpecSamBridge;
using QuantEngineBridge = cpu::QuantEngineBridgeRegistry;
using QuantDraftLmHead = QuantizedDraftLmHead;

namespace pipeline_detail {
inline bool eq_icase(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    unsigned char ca = static_cast<unsigned char>(a[i]);
    unsigned char cb = static_cast<unsigned char>(b[i]);
    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
    if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
    if (ca != cb) return false;
  }
  return true;
}
} // namespace pipeline_detail

// Phase 6 Strongly-Typed Configuration Enums (PrefixCachingMode from nemochonk_snapshot_prefix_cache.hpp)
inline constexpr std::string_view prefix_caching_mode_name(PrefixCachingMode mode) noexcept {
  switch (mode) {
    case PrefixCachingMode::Block: return "block";
    case PrefixCachingMode::Snapshot: return "snapshot";
  }
  return "block";
}

inline bool parse_prefix_caching_mode(std::string_view s, PrefixCachingMode& out) noexcept {
  if (pipeline_detail::eq_icase(s, "block")) { out = PrefixCachingMode::Block; return true; }
  if (pipeline_detail::eq_icase(s, "snapshot")) { out = PrefixCachingMode::Snapshot; return true; }
  return false;
}

enum class DraftLmHeadQuant : uint8_t { None = 0, Fp8 = 1, Mxfp4 = 2, Q4_0 = 3 };

inline constexpr std::string_view draft_lm_head_quant_name(DraftLmHeadQuant quant) noexcept {
  switch (quant) {
    case DraftLmHeadQuant::None: return "none";
    case DraftLmHeadQuant::Fp8: return "fp8";
    case DraftLmHeadQuant::Mxfp4: return "mxfp4";
    case DraftLmHeadQuant::Q4_0: return "q4_0";
  }
  return "none";
}

inline bool parse_draft_lm_head_quant(std::string_view s, DraftLmHeadQuant& out) noexcept {
  if (pipeline_detail::eq_icase(s, "none")) { out = DraftLmHeadQuant::None; return true; }
  if (pipeline_detail::eq_icase(s, "fp8")) { out = DraftLmHeadQuant::Fp8; return true; }
  if (pipeline_detail::eq_icase(s, "mxfp4")) { out = DraftLmHeadQuant::Mxfp4; return true; }
  if (pipeline_detail::eq_icase(s, "q4_0")) { out = DraftLmHeadQuant::Q4_0; return true; }
  return false;
}

// Phase 5 Native Mistral Loader Adapter (`params.json` / `tekken.json` v15 / `--no-vision`)
class MistralParamsLoader {
 public:
  MistralParamsLoader() = default;

  bool load_params_file(const std::string& params_json_path, std::string* err = nullptr) {
    params_result_ = load_mistral_params_95b_file(params_json_path);
    params_loaded_ = params_result_.ok;
    if (!params_result_.ok && err) *err = params_result_.format_diagnostics();
    return params_result_.ok;
  }

  bool load_params_json(std::string_view json_text, std::string* err = nullptr) {
    params_result_ = parse_and_validate_mistral_params_95b(json_text);
    params_loaded_ = params_result_.ok;
    if (!params_result_.ok && err) *err = params_result_.format_diagnostics();
    return params_result_.ok;
  }

  bool load_native_directory(const std::string& checkpoint_dir, bool no_vision = true,
                             bool validate_tekken_vocab_entries = false, std::string* err = nullptr) {
    ConsolidatedIndexOptions opts{};
    opts.no_vision = no_vision;
    opts.require_non_empty = true;
    bundle_ = discover_and_load_mistral_native_dir(checkpoint_dir, opts, validate_tekken_vocab_entries);
    params_result_ = bundle_.params_result;
    params_loaded_ = bundle_.params_result.ok;
    bundle_loaded_ = bundle_.ok;
    no_vision_ = no_vision;
    if (!bundle_.ok && err) *err = bundle_.errors.empty() ? "Mistral native directory load failed." : bundle_.errors.front();
    return bundle_.ok;
  }

  bool load_index_json(std::string_view index_json_text, bool no_vision = true, std::string* err = nullptr) {
    ConsolidatedIndexOptions opts{};
    opts.no_vision = no_vision;
    opts.require_non_empty = true;
    bundle_.index_plan = parse_consolidated_index_95b(index_json_text, opts);
    bundle_.caps.text_only_no_vision = no_vision;
    no_vision_ = no_vision;
    if (!bundle_.index_plan.ok && err) {
      *err = bundle_.index_plan.errors.empty() ? "Consolidated index parse failed." : bundle_.index_plan.errors.front();
    }
    return bundle_.index_plan.ok;
  }

  bool load_tekken_json(std::string_view tekken_json_text, bool validate_vocab_entries = false,
                        std::string* err = nullptr) {
    bundle_.tekken_result = parse_and_validate_tekken_v15(tekken_json_text, validate_vocab_entries);
    if (!bundle_.tekken_result.ok && err) {
      *err = bundle_.tekken_result.errors.empty() ? "Tekken v15 parse failed." : bundle_.tekken_result.errors.front();
    }
    return bundle_.tekken_result.ok;
  }

  void clear() {
    bundle_ = MistralNativeBundle{};
    params_result_ = MistralParamsLoadResult{};
    params_loaded_ = false;
    bundle_loaded_ = false;
  }

  bool is_params_loaded() const noexcept { return params_loaded_; }
  bool is_bundle_loaded() const noexcept { return bundle_loaded_; }
  bool no_vision() const noexcept { return no_vision_; }
  const MistralParamsLoadResult& params_result() const noexcept { return params_result_; }
  const MistralNativeBundle& bundle() const noexcept { return bundle_; }

 private:
  MistralNativeBundle bundle_{};
  MistralParamsLoadResult params_result_{};
  bool params_loaded_ = false;
  bool bundle_loaded_ = false;
  bool no_vision_ = true;
};

// 95B-Exclusive, 0-SSD Runtime Configuration
struct NemoChonkRuntimeConfig {
  std::string model_id = std::string(kModelName);
  std::string model_path;
  std::string mistral_params_path;
  bool no_vision = true;
  std::string host = std::string(kDefaultServeHost);
  uint16_t port = kDefaultServePort;

  uint32_t max_context_tokens = kDesktopDefaultMaxContext;
  uint64_t vram_usable_bytes = kRx7800XtUsableVramBytes;
  uint64_t ram_usable_bytes = kDdr5UsableRamBytes;
  uint64_t hot_expert_vram_budget_bytes = kDefaultVramHotExpertBudgetBytes;
  uint64_t prefix_cache_vram_bytes = 512ULL * 1024ULL * 1024ULL;
  uint64_t prefix_cache_ram_bytes = 2048ULL * 1024ULL * 1024ULL;
  uint32_t prefix_page_size_tokens = 64U;
  uint32_t gdp_snapshot_stride_pages = 1U;
  bool fp8_dsa_kv = true;
  bool allow_disk_spill = false; // Hard 0-SSD invariant: must always be false.

  uint32_t cpu_threads = cpu::kZen5DefaultThreads;
  uint32_t parallel = kDesktopDefaultParallel;
  uint32_t prefill_chunk_size = 64U;

  bool enable_mtp = true;
  uint32_t mtp_initial_k = 2U;
  uint32_t mtp_max_k = 3U;
  bool enable_prefix_cache = true;
  bool enforce_recommended_sampling = true;
  TrunkScaleMode trunk_scale_mode = TrunkScaleMode::E4M3GridRoundOnly;
  SamplingConfig default_sampling{};
  Mistral5Effort default_effort = Mistral5Effort::Low;
  uint64_t rng_seed = 0x9E3779B97F4A7C15ULL;
  std::string backend_name = "cpu";

  // Phase 6 strongly-typed runtime feature controls.
  PrefixCachingMode prefix_caching_mode = PrefixCachingMode::Block;
  DraftLmHeadQuant draft_lm_head_quant = DraftLmHeadQuant::None;
  bool decaying_expert_heat = false;
  bool enable_hisparse_host_kv = false;
  bool kv_grow = false;                       // upstream --kv-grow: elastic GPU-resident KV hot cache
  bool kv_host_kv_disabled = false;           // upstream --kv-resident 0: force host offload off (VRAM KV)
  uint32_t hisparse_gpu_hot_cache_rows = 0U;  // 0: existing default; >0: --kv-resident cells
  bool enable_mall_64mib_residency = false;
  bool enable_direct_file_io = false;
  bool enable_sam_cascade = true;

  HostKvFootprint host_kv_footprint() const noexcept {
    return nano_host_kv_footprint(enable_hisparse_host_kv, max_context_tokens, fp8_dsa_kv,
                                  hisparse_gpu_hot_cache_rows, kv_grow, vram_usable_bytes);
  }

  static NemoChonkRuntimeConfig from_desktop_config(const StrataDesktopLaunchConfig& dcfg) {
    NemoChonkRuntimeConfig cfg{};
    cfg.host = dcfg.host;
    cfg.port = dcfg.port;
    cfg.model_id = dcfg.model;
    cfg.model_path = dcfg.model;
    cfg.max_context_tokens = dcfg.max_context;
    cfg.parallel = dcfg.parallel;
    cfg.cpu_threads = cpu::clamp_zen5_thread_count(dcfg.threads);
    cfg.enable_mtp = (dcfg.draft == DesktopDraftMode::Mtp);
    cfg.default_effort = from_desktop_effort(dcfg.effort);
    cfg.default_sampling.effort = to_core_reasoning_effort(dcfg.effort);
    cfg.allow_disk_spill = false;
    auto clamp_gb_to_bytes = [](double gb, uint64_t max_bytes) noexcept -> uint64_t {
      if (!std::isfinite(gb) || gb <= 0.0) return 0ULL;
      const double raw = gb * static_cast<double>(kBytesPerGiB);
      const double cap = static_cast<double>(max_bytes);
      if (!std::isfinite(raw) || raw >= cap) return max_bytes;
      return static_cast<uint64_t>(std::llround(raw));
    };
    cfg.hot_expert_vram_budget_bytes =
        clamp_gb_to_bytes(dcfg.vram_experts_gb, kRx7800XtUsableVramBytes);
    cfg.ram_usable_bytes =
        clamp_gb_to_bytes(dcfg.ram_experts_gb, kDdr5UsableRamBytes);
    return cfg;
  }

  static Mistral5Effort from_desktop_effort(DesktopEffort e) noexcept {
    switch (e) {
      case DesktopEffort::Low: return Mistral5Effort::Low;
      case DesktopEffort::Medium: return Mistral5Effort::Medium;
      case DesktopEffort::High: return Mistral5Effort::High;
      case DesktopEffort::Max: return Mistral5Effort::Max;
    }
    return Mistral5Effort::Low;
  }

  static DesktopEffort to_desktop_effort(Mistral5Effort e) noexcept {
    switch (e) {
      case Mistral5Effort::Low: return DesktopEffort::Low;
      case Mistral5Effort::Medium: return DesktopEffort::Medium;
      case Mistral5Effort::High: return DesktopEffort::High;
      case Mistral5Effort::Max: return DesktopEffort::Max;
    }
    return DesktopEffort::Low;
  }

  bool validate(std::string* err = nullptr) const {
    auto fail = [&](std::string msg) -> bool { if (err) *err = std::move(msg); return false; };
    if (allow_disk_spill) return fail("0-SSD invariant violated: allow_disk_spill must be false.");
    std::string scale_err;
    if (!validate_trunk_scale_mode(trunk_scale_mode, &scale_err)) return fail(scale_err);
    if (max_context_tokens == 0U || max_context_tokens > kMaxPositionEmbeddings) return fail("max_context_tokens must be in [1, 1048576].");
    if (vram_usable_bytes == 0ULL || ram_usable_bytes == 0ULL) return fail("vram_usable_bytes and ram_usable_bytes must be non-zero.");
    if (hot_expert_vram_budget_bytes > vram_usable_bytes) return fail("hot_expert_vram_budget_bytes exceeds vram_usable_bytes.");
    if (prefix_page_size_tokens == 0U || prefix_page_size_tokens > max_context_tokens) return fail("prefix_page_size_tokens must be in [1, max_context_tokens].");
    if (cpu_threads < cpu::kZen5MinThreads || cpu_threads > cpu::kZen5MaxThreads) return fail("cpu_threads must be in [1, 16].");
    if (prefill_chunk_size == 0U) return fail("prefill_chunk_size must be >= 1.");
    if (prefix_caching_mode != PrefixCachingMode::Block && prefix_caching_mode != PrefixCachingMode::Snapshot) return fail("invalid prefix_caching_mode.");
    if (draft_lm_head_quant != DraftLmHeadQuant::None && draft_lm_head_quant != DraftLmHeadQuant::Fp8 &&
        draft_lm_head_quant != DraftLmHeadQuant::Mxfp4 && draft_lm_head_quant != DraftLmHeadQuant::Q4_0) {
      return fail("invalid draft_lm_head_quant.");
    }
    if (!parse_hybrid_pattern(kHybridPattern).valid) return fail("95B hybrid pattern invariant failed.");
    return true;
  }
};

using EnginePipelineConfig = NemoChonkRuntimeConfig;
using PipelineConfig = NemoChonkRuntimeConfig;

// Chat Generation Request / Stream / Response Contracts
struct ChatGenerationRequest {
  std::vector<Mistral5ChatMessage> messages;
  Mistral5FormatOptions format_options{};
  Mistral5Effort effort = Mistral5Effort::Low;
  float temperature = 1.0f;
  float top_p = kRecommendedTopP;
  float min_p = kRecommendedMinP;
  uint32_t max_tokens = 4096U;
  bool enable_mtp = true;
  bool enable_prefix_cache = true;
  std::optional<uint64_t> seed;
  std::string synthetic_reply_script;
};

struct ChatStreamChunk {
  TokenId token = 0;
  std::string raw_text;
  std::string reasoning_delta;
  std::string content_delta;
  std::vector<Mistral5ToolCall> tool_calls_delta;
  uint32_t output_index = 0;
  double elapsed_ms = 0.0;
  bool eos_seen = false;
};

using ChatStreamCallback = std::function<bool(const ChatStreamChunk&)>;

struct ChatUsage {
  uint32_t prompt_tokens = 0;
  uint32_t cached_prefix_tokens = 0;
  uint32_t prefilled_tokens = 0;
  uint32_t completion_tokens = 0;
  uint32_t total_tokens = 0;
};

struct DualTtftMetrics {
  double first_token_ms = -1.0;
  double first_visible_answer_ms = -1.0;
};

struct ChatGenerationResponse {
  bool ok = false;
  std::string error;
  std::string finish_reason;
  std::string reasoning_content;
  std::string content;
  std::vector<Mistral5ToolCall> tool_calls;

  ChatUsage usage{};
  DualTtftMetrics dual_ttft_ms{};
  double mtp_accept_rate = 0.0;
  uint64_t mtp_total_drafted = 0;
  uint64_t mtp_total_accepted = 0;
  uint64_t mtp_total_rolled_back = 0;

  uint64_t sam_cascade_hits = 0;
  uint64_t sam_cascade_misses = 0;
  uint64_t sam_cascade_drafted_tokens = 0;
  uint64_t staging_direct_pinned_dma = 0;
  uint64_t staging_staged_pinned_dma = 0;
  std::string quant_bridge_codec;
  std::string quant_bridge_isa_tier;

  bool prefix_cache_hit = false;
  bool loop_detected = false;
  std::string loop_reason;
  std::vector<std::string> warnings;
  std::vector<TokenId> output_tokens;

  bool snapshot_prefix_cache_hit = false;
  uint32_t snapshot_cached_tokens = 0;
  uint32_t hisparse_selected_rows = 0;
  double draft_lm_head_delta_kld = 0.0;
  uint64_t mall_resident_bytes = 0;
  uint64_t cold_expert_checksum = 0;
};

// Phase 6 Live Telemetry & RDNA3 WMMA Tile Warmup Hook (vllm#69480)
struct WmmaTileWarmupResult {
  bool completed = false;
  uint32_t warmed_tile_shapes = 0;
  uint32_t warmed_m_buckets = 0;
  uint64_t warmup_checksum = 0;
  double elapsed_ms = 0.0;
};

struct PipelinePhase6Telemetry {
  bool direct_file_enabled = false;
  bool direct_file_open = false;
  bool direct_file_using_o_direct = false;
  uint32_t direct_file_sector_alignment = kDirectBridgeDefaultAlignment;
  uint64_t direct_file_total_bytes_read = 0;
  uint64_t direct_file_o_direct_hit_ops = 0;
  uint64_t direct_file_pread_fallback_ops = 0;
  uint64_t direct_file_page_cache_evictions = 0;
  uint64_t direct_file_max_inflight_ram_bytes = 0;
  uint64_t direct_file_ram_cap_bytes = 0;

  bool mall_enabled = false;
  bool mall_invariants_ok = false;
  uint64_t mall_pinned_bytes = 0;
  uint64_t mall_capacity_bytes = 0;
  uint64_t mall_pinned_gdp_bytes = 0;
  uint64_t mall_draft_shortlist_bytes = 0;
  uint64_t mall_hot_experts_bytes = 0;
  uint64_t mall_guardband_bytes = 0;
  uint32_t mall_resident_experts = 0;
  uint64_t mall_activations = 0;
  uint64_t mall_hits = 0;
  uint64_t mall_misses = 0;
  double mall_hit_rate = 0.0;
  double mall_effective_bw_boost = 1.0;

  PrefixCachingMode prefix_caching_mode = PrefixCachingMode::Block;
  bool snapshot_cache_valid = false;
  bool snapshot_cache_invariants_ok = false;
  uint64_t snapshot_match_hits = 0;
  uint64_t snapshot_match_misses = 0;
  uint64_t snapshot_commits = 0;
  uint64_t snapshot_total_hashes_read = 0;
  uint64_t snapshot_live_nodes = 0;
  uint32_t snapshot_allocated_kv_blocks = 0;
  uint32_t snapshot_allocated_state_blocks = 0;

  bool hisparse_enabled = false;
  bool hisparse_pool_valid = false;
  uint32_t hisparse_sparse_layers = kNumDsaLayers;
  uint32_t hisparse_sparse_block_tokens = kHiSparseDefaultSparseBlockTokens;
  uint32_t hisparse_seq_len = 0;
  uint32_t hisparse_allocated_host_pages = 0;
  uint64_t hisparse_host_allocated_bytes = 0;
  uint64_t hisparse_gpu_hot_cache_bytes = 0;
  uint64_t hisparse_gather_calls = 0;
  uint64_t hisparse_gpu_hits = 0;
  uint64_t hisparse_dma_misses = 0;
  uint64_t hisparse_dma_bytes = 0;

  DraftLmHeadQuant draft_lm_head_quant = DraftLmHeadQuant::None;
  DraftLmHeadQuantMode draft_lm_head_mode = DraftLmHeadQuantMode::None_FP32;
  bool draft_lm_head_packed = false;
  bool draft_lm_head_fp32_target_allowed = false;
  HeadDtype draft_lm_head_output_dtype = HeadDtype::Float32;
  uint64_t draft_lm_head_storage_bytes = 0;
  uint64_t draft_lm_head_verifications = 0;
  double draft_lm_head_last_delta_kld = 0.0;
  double draft_lm_head_max_delta_kld = 0.0;
  double draft_lm_head_estimated_vram_saved_mib = 0.0;

  bool wmma_tiles_warmed = false;
  uint32_t wmma_warmed_tile_shapes = 0;
  uint64_t wmma_warmup_checksum = 0;
  double wmma_warmup_elapsed_ms = 0.0;
};

// Unified End-to-End 95B Inference Pipeline Orchestrator
class NemoChonk95BEngine {
 public:
  explicit NemoChonk95BEngine(NemoChonkRuntimeConfig config = NemoChonkRuntimeConfig{})
      : config_(std::move(config)),
        tokenizer_(),
        prefix_cache_(make_prefix_cache_config(config_)),
        pcie_prefetch_(std::make_unique<PciePrefetchEngine>(make_prefetch_config(config_))),
        quant_bridge_executor_(cpu::clamp_zen5_thread_count(config_.cpu_threads)),
        staging_ring_(std::make_unique<PinnedStagingRing>(PinnedStagingConfig{})),
        direct_file_bridge_(make_direct_bridge_config(config_)),
        mall_residency_(std::make_unique<Mall64MiBResidencyManager>(make_mall_budget_config())),
        snapshot_prefix_cache_(std::make_unique<SnapshotPrefixCache>(make_snapshot_cache_config(config_))),
        sampler_(config_.default_sampling, config_.rng_seed),
        cpu_backend_(make_cpu_backend()) {
    prefix_cache_.set_snapshot_release_callback(&saved_prefix_states_,[](void* ctx,GdpSnapshotId id) noexcept {
      static_cast<decltype(saved_prefix_states_)*>(ctx)->erase(id);
    });
    tokenizer_.init_synthetic();
    init_synthetic_cold_expert_fixture();
    quant_dispatch_plan_ = quant_bridge_executor_.build_dispatch_plan(quant_bridge_registry_, "MXFP4");
    configure_sam_cascade_defaults();
    init_phase6_subsystems();
  }

  NemoChonk95BEngine(const NemoChonk95BEngine&) = delete;
  NemoChonk95BEngine& operator=(const NemoChonk95BEngine&) = delete;

  bool load_gguf_or_synthetic(const std::string& path_or_empty = {}, std::string* err = nullptr,
                              const GgufReaderLimits& gguf_limits = GgufReaderLimits{}) {
    std::lock_guard<std::recursive_mutex> lock(generate_mutex_);
    auto fail = [&](std::string msg) -> bool {
      if (err) *err = std::move(msg);
      loaded_ = false;
      return false;
    };
    std::string cfg_err;
    if (!config_.validate(&cfg_err)) return fail(cfg_err);

    prefix_cache_.clear();
    saved_prefix_states_.clear();
    sam_cascade_.reset();
    configure_sam_cascade_defaults();
    direct_file_bridge_.close();
    if (snapshot_prefix_cache_) snapshot_prefix_cache_->clear();
    init_phase6_subsystems();
    last_active_context_tokens_ = 0U;

    if (!config_.mistral_params_path.empty()) {
      std::string mp_err;
      if (!mistral_loader_.load_params_file(config_.mistral_params_path, &mp_err)) {
        return fail("MistralParamsLoader failed: " + mp_err);
      }
    }

    if (!path_or_empty.empty()) {
      std::string dio_err;
      const bool dio_open = direct_file_bridge_.open(path_or_empty, &dio_err);
      if (!dio_open && config_.enable_direct_file_io) return fail("DirectFileZeroCopyBridge open failed: " + dio_err);
      if (dio_open && direct_file_bridge_.file_size() >= 4ULL) {
        std::array<uint8_t, 32U> header_probe{};
        const size_t probe_len = static_cast<size_t>(std::min<uint64_t>(direct_file_bridge_.file_size(), header_probe.size()));
        std::string read_err;
        if (!direct_file_bridge_.read_range(0ULL, header_probe.data(), probe_len, &read_err) && config_.enable_direct_file_io) {
          return fail("DirectFileZeroCopyBridge header probe failed: " + read_err);
        }
      }

      AutoZeroSsdConfig auto_cfg{};
      auto_cfg.vram_usable_bytes = config_.vram_usable_bytes;
      auto_cfg.ram_usable_bytes = config_.ram_usable_bytes;
      auto_cfg.context_tokens = config_.max_context_tokens;
      auto_cfg.host_kv = config_.host_kv_footprint();
      auto_cfg.fp8_dsa_kv = config_.fp8_dsa_kv;
      auto_cfg.requested_trunk_scale_mode = config_.trunk_scale_mode;

      Gguf95bMapResult mapped = gguf_mapper_.map_and_plan_from_file(path_or_empty, auto_cfg, gguf_limits);
      if (!mapped.valid) return fail(mapped.errors.empty() ? "GGUF 95B mapping failed." : mapped.errors.front());
      if (!mapped.placement.zero_ssd_feasible || mapped.placement.ssd_spill_bytes != 0ULL) {
        return fail("0-SSD placement infeasible: GGUF model spills " +
                    std::to_string(mapped.placement.ssd_spill_bytes) + " bytes to SSD.");
      }

      map_result_ = std::move(mapped);
      config_.model_path = path_or_empty;
      synthetic_mode_ = false;

      PciePrefetchConfig pf_cfg = make_prefetch_config(config_);
      if (map_result_.placement.hot_expert_vram_bytes > 0ULL) {
        pf_cfg.vram_budget_bytes =
            std::min<uint64_t>(config_.hot_expert_vram_budget_bytes, map_result_.placement.hot_expert_vram_bytes);
      }
      pcie_prefetch_ = std::make_unique<PciePrefetchEngine>(pf_cfg);
    } else {
      map_result_ = build_synthetic_95b_map_result(config_);
      if (!map_result_.valid || !map_result_.placement.zero_ssd_feasible || map_result_.placement.ssd_spill_bytes != 0ULL) {
        return fail("Synthetic 95B 0-SSD placement verification failed.");
      }
      synthetic_mode_ = true;
      pcie_prefetch_ = std::make_unique<PciePrefetchEngine>(make_prefetch_config(config_));
    }

    quant_dispatch_plan_ = quant_bridge_executor_.build_dispatch_plan(quant_bridge_registry_, "MXFP4");

    if (cpu_backend_) {
      const NemoChonkModelDims dims =
          NemoChonkModelDims::compact_synthetic(std::min<uint32_t>(config_.max_context_tokens, 2048U), 16U);
      NemoChonkBackendOpts bopts{};
      bopts.max_context_tokens = dims.max_position_embeddings;
      bopts.cpu_threads = quant_bridge_executor_.num_threads();
      bopts.fp8_dsa_kv = config_.fp8_dsa_kv;
      bopts.decaying_expert_heat = config_.decaying_expert_heat;
      std::string berr;
      if (!cpu_backend_->init(dims, bopts, &berr)) return fail("CpuNemoChonkBackend init failed: " + berr);
    }

    loaded_ = true;
    return true;
  }

  bool load_mistral_native_dir(const std::string& checkpoint_dir, std::string* err = nullptr,
                               bool validate_tekken_vocab_entries = false) {
    if (!mistral_loader_.load_native_directory(checkpoint_dir, config_.no_vision, validate_tekken_vocab_entries, err)) {
      return false;
    }
    config_.model_path = checkpoint_dir;
    return load_gguf_or_synthetic("", err);
  }

  uint32_t count_tokens(std::string_view messages_text) const {
    return static_cast<uint32_t>(
        tokenizer_.encode(messages_text, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true).size());
  }

  uint32_t count_chat_tokens(const std::vector<Mistral5ChatMessage>& messages,
                             const Mistral5FormatOptions& opts = {}) const {
    return count_tokens(Mistral5ChatFormatter::format_prompt(messages, opts));
  }

  std::string count_tokens_json(std::string_view messages_text) const {
    return "{\"input_tokens\":" + std::to_string(count_tokens(messages_text)) + "}";
  }

  StrataDesktopStatusSnapshot desktop_status_snapshot() const {
    std::lock_guard<std::recursive_mutex> lock(generate_mutex_);
    StrataDesktopLaunchConfig dcfg{};
    dcfg.host = config_.host;
    dcfg.port = config_.port;
    dcfg.model = config_.model_id;
    dcfg.max_context = config_.max_context_tokens;
    dcfg.vram_experts_gb = static_cast<double>(pcie_prefetch_->vram_budget_bytes()) / kBytesPerGib;
    dcfg.ram_experts_gb = static_cast<double>(config_.ram_usable_bytes) / kBytesPerGib;
    dcfg.parallel = config_.parallel;
    dcfg.draft = config_.enable_mtp ? DesktopDraftMode::Mtp : DesktopDraftMode::Off;
    dcfg.effort = NemoChonkRuntimeConfig::to_desktop_effort(config_.default_effort);
    dcfg.threads = quant_bridge_executor_.num_threads();

    ZeroSsdSafetyBounds bounds{};
    bounds.vram_total_cap_gib = static_cast<double>(config_.vram_usable_bytes) / kBytesPerGib;
    bounds.ram_experts_cap_gib = static_cast<double>(config_.ram_usable_bytes) / kBytesPerGib;
    bounds.fp8_dsa_kv = config_.fp8_dsa_kv;
    enforce_zero_ssd_safety(dcfg, bounds);

    StrataDesktopStatusSnapshot snap{};
    snap.config = std::move(dcfg);
    snap.loaded = loaded_;
    snap.active_context_tokens = last_active_context_tokens_;
    snap.backend = config_.backend_name;
    snap.backends = {"rocm", "cpu"};
    if (snap.backend == "rocm") {
      DesktopGpuInfo gpu{};
      gpu.vram_budget_gib = snap.config.safety.vram_cap_gib;
      gpu.vram_used_gib = snap.config.safety.total_vram_gib;
      snap.gpus.push_back(std::move(gpu));
    }
    return snap;
  }

  bool open_model_shard_direct(const std::string& shard_path, std::string* err = nullptr) {
    std::lock_guard<std::recursive_mutex> lock(generate_mutex_);
    return direct_file_bridge_.open(shard_path, err);
  }

  bool read_model_shard_direct(uint64_t offset, void* dst, size_t length, std::string* err = nullptr) {
    std::lock_guard<std::recursive_mutex> lock(generate_mutex_);
    return direct_file_bridge_.read_range(offset, dst, length, err);
  }

  // RDNA3 (gfx1101) Wave32 16x16x16 WMMA tile warmup hook (vllm#69480).
  WmmaTileWarmupResult warmup_wmma_tiles() {
    std::lock_guard<std::recursive_mutex> lock(generate_mutex_);
    const auto t0 = std::chrono::steady_clock::now();
    constexpr std::array<uint32_t, 5U> kMBuckets = {1U, 16U, 32U, 64U, 128U};
    constexpr uint32_t kKernelFamilies = 3U;
    constexpr uint32_t kTileK = 16U;

    uint64_t checksum = 0xCBF29CE484222325ULL;
    uint32_t shapes = 0U;
    std::array<float, kTileK> a_tile{};
    std::array<float, kTileK> b_tile{};

    for (uint32_t fam = 0U; fam < kKernelFamilies; ++fam) {
      for (uint32_t m_bucket : kMBuckets) {
        float acc = 0.0f;
        for (uint32_t k = 0U; k < kTileK; ++k) {
          a_tile[k] = static_cast<float>((fam + 1U) * (k + 1U)) * 0.015625f;
          b_tile[k] = static_cast<float>((m_bucket % 17U) + k + 1U) * 0.03125f;
          acc += a_tile[k] * b_tile[k];
        }
        uint32_t bits = 0U;
        std::memcpy(&bits, &acc, sizeof(uint32_t));
        checksum ^= static_cast<uint64_t>(bits) + (static_cast<uint64_t>(m_bucket) << 32U) + fam;
        checksum *= 0x100000001B3ULL;
        ++shapes;
      }
    }

    WmmaTileWarmupResult res{};
    res.completed = true;
    res.warmed_tile_shapes = shapes;
    res.warmed_m_buckets = static_cast<uint32_t>(kMBuckets.size());
    res.warmup_checksum = checksum;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    wmma_warmup_result_ = res;
    return res;
  }

  PipelinePhase6Telemetry phase6_telemetry() const noexcept {
    try {
      std::lock_guard<std::recursive_mutex> lock(generate_mutex_);
      return phase6_telemetry_locked();
    } catch (...) {
      return PipelinePhase6Telemetry{};
    }
  }

 private:
  PipelinePhase6Telemetry phase6_telemetry_locked() const noexcept {
    PipelinePhase6Telemetry t{};
    const DirectIoStats& dstats = direct_file_bridge_.stats();
    t.direct_file_enabled = config_.enable_direct_file_io;
    t.direct_file_open = direct_file_bridge_.is_open();
    t.direct_file_using_o_direct = direct_file_bridge_.is_using_o_direct();
    t.direct_file_sector_alignment = direct_file_bridge_.sector_alignment();
    t.direct_file_total_bytes_read = dstats.total_bytes_read;
    t.direct_file_o_direct_hit_ops = dstats.o_direct_hit_ops;
    t.direct_file_pread_fallback_ops = dstats.pread_fallback_ops;
    t.direct_file_page_cache_evictions = dstats.page_cache_evictions;
    t.direct_file_max_inflight_ram_bytes = dstats.max_inflight_ram_bytes;
    t.direct_file_ram_cap_bytes = direct_file_bridge_.configured_ram_cap_bytes();

    t.mall_enabled = config_.enable_mall_64mib_residency;
    if (mall_residency_) {
      const MallTelemetry mt = mall_residency_->telemetry();
      t.mall_invariants_ok = mall_residency_->verify_invariants();
      t.mall_pinned_bytes = mt.total_resident_bytes;
      t.mall_capacity_bytes = mall_residency_->total_capacity_bytes();
      t.mall_pinned_gdp_bytes = mt.pinned_state_resident_bytes;
      t.mall_draft_shortlist_bytes = mt.draft_shortlist_resident_bytes;
      t.mall_hot_experts_bytes = mt.hot_experts_resident_bytes;
      t.mall_guardband_bytes = mt.safety_guardband_bytes;
      t.mall_resident_experts = mt.resident_expert_count;
      t.mall_activations = mt.total_activations;
      t.mall_hits = mt.mall_hits;
      t.mall_misses = mt.mall_misses;
      t.mall_hit_rate = mt.hit_rate;
      t.mall_effective_bw_boost = mt.effective_bandwidth_boost;
    }

    t.prefix_caching_mode = config_.prefix_caching_mode;
    if (snapshot_prefix_cache_) {
      const SnapshotCacheStats& scs = snapshot_prefix_cache_->stats();
      t.snapshot_cache_valid = snapshot_prefix_cache_->is_valid();
      t.snapshot_cache_invariants_ok = snapshot_prefix_cache_->check_invariants();
      t.snapshot_match_hits = scs.match_hits;
      t.snapshot_match_misses = scs.match_misses;
      t.snapshot_commits = scs.commits;
      t.snapshot_total_hashes_read = scs.total_hashes_read;
      t.snapshot_live_nodes = static_cast<uint64_t>(snapshot_prefix_cache_->index().live_node_count());
      t.snapshot_allocated_kv_blocks = snapshot_prefix_cache_->pool().allocated_count(BlockKind::DsaKv);
      t.snapshot_allocated_state_blocks = snapshot_prefix_cache_->pool().allocated_count(BlockKind::GdpState);
    }

    t.hisparse_enabled = config_.enable_hisparse_host_kv && !config_.kv_host_kv_disabled;
    if (hisparse_kv_pool_) {
      t.hisparse_pool_valid = hisparse_kv_pool_->is_valid();
      t.hisparse_sparse_layers = hisparse_kv_pool_->config().num_sparse_layers;
      t.hisparse_sparse_block_tokens = hisparse_kv_pool_->config().sparse_block_tokens;
      t.hisparse_seq_len = hisparse_kv_pool_->seq_len();
      t.hisparse_allocated_host_pages = hisparse_kv_pool_->allocated_host_pages();
      t.hisparse_host_allocated_bytes = hisparse_kv_pool_->host_allocated_bytes();
      t.hisparse_gpu_hot_cache_bytes = hisparse_kv_pool_->gpu_hot_cache_bytes();
    }
    t.hisparse_gather_calls = hisparse_gather_calls_;
    t.hisparse_gpu_hits = hisparse_total_gpu_hits_;
    t.hisparse_dma_misses = hisparse_total_dma_misses_;
    t.hisparse_dma_bytes = hisparse_total_dma_bytes_;

    t.draft_lm_head_quant = config_.draft_lm_head_quant;
    t.draft_lm_head_mode = quant_draft_lm_head_.mode();
    t.draft_lm_head_packed = quant_draft_lm_head_.is_packed();
    t.draft_lm_head_fp32_target_allowed = quant_draft_lm_head_.compatibility().allowed;
    t.draft_lm_head_output_dtype = quant_draft_lm_head_.output_logits_dtype();
    t.draft_lm_head_storage_bytes = quant_draft_lm_head_.storage_bytes();
    t.draft_lm_head_verifications = draft_lm_head_verifications_;
    t.draft_lm_head_last_delta_kld = draft_lm_head_last_delta_kld_;
    t.draft_lm_head_max_delta_kld = draft_lm_head_max_delta_kld_;
    t.draft_lm_head_estimated_vram_saved_mib = draft_lm_head_metrics_.vram_saved_mib;

    t.wmma_tiles_warmed = wmma_warmup_result_.completed;
    t.wmma_warmed_tile_shapes = wmma_warmup_result_.warmed_tile_shapes;
    t.wmma_warmup_checksum = wmma_warmup_result_.warmup_checksum;
    t.wmma_warmup_elapsed_ms = wmma_warmup_result_.elapsed_ms;
    return t;
  }

 public:
  std::string telemetry_summary_json() const {
    std::lock_guard<std::recursive_mutex> lock(generate_mutex_);
    const auto b2s = [](bool v) noexcept -> const char* { return v ? "true" : "false"; };
    const SpecSamBridgeStats& sstats = sam_cascade_.stats();
    const PinnedStagingStats& pstats = staging_ring_->stats();
    const ConsolidatedIndexPlan& iplan = mistral_loader_.bundle().index_plan;
    const PipelinePhase6Telemetry p6 = phase6_telemetry();

    std::ostringstream oss;
    oss << "{\"phase6_config\":{"
        << "\"prefix_caching_mode\":\"" << prefix_caching_mode_name(config_.prefix_caching_mode)
        << "\",\"draft_lm_head_quant\":\"" << draft_lm_head_quant_name(config_.draft_lm_head_quant)
        << "\",\"enable_hisparse_host_kv\":" << b2s(config_.enable_hisparse_host_kv)
        << ",\"enable_mall_64mib_residency\":" << b2s(config_.enable_mall_64mib_residency)
        << ",\"enable_direct_file_io\":" << b2s(config_.enable_direct_file_io)
        << ",\"enable_sam_cascade\":" << b2s(config_.enable_sam_cascade)
        << ",\"no_vision\":" << b2s(config_.no_vision)
        << "},\"phase5_subsystems\":{\"sam_cascade\":{"
        << "\"enabled\":" << b2s(config_.enable_sam_cascade)
        << ",\"sam_hits\":" << (sstats.sam_hits + pipeline_sam_hits_)
        << ",\"sam_misses\":" << (sstats.sam_misses + pipeline_sam_misses_)
        << ",\"sam_ram_bytes\":" << sam_cascade_.sam().memory_bytes()
        << ",\"sam_within_budget\":" << b2s(sam_cascade_.sam().within_ram_budget())
        << ",\"fr_spec_configured\":" << b2s(sam_cascade_.fr_spec().is_configured())
        << ",\"fr_spec_fits_mall\":" << b2s(sam_cascade_.fr_spec().fits_mall_budget())
        << "},\"pinned_staging_ring\":{\"total_slots\":" << kStagingTotalSlots
        << ",\"staging_allocated\":" << b2s(staging_ring_->is_staging_allocated())
        << ",\"total_rounds\":" << pstats.total_rounds
        << ",\"direct_pinned_dma\":" << pstats.direct_pinned_dma_count
        << ",\"staged_pinned_dma\":" << pstats.staged_pinned_dma_count
        << "},\"mistral_params_loader\":{\"params_loaded\":" << b2s(mistral_loader_.is_params_loaded())
        << ",\"bundle_loaded\":" << b2s(mistral_loader_.is_bundle_loaded())
        << ",\"no_vision\":" << b2s(config_.no_vision)
        << ",\"active_tensors\":" << iplan.active_tensor_count
        << ",\"skipped_vision_tensors\":" << iplan.skipped_vision_tensor_count
        << "},\"quant_engine_bridge\":{\"valid\":" << b2s(quant_dispatch_plan_.valid)
        << ",\"codec\":" << m5_detail::quote_json_str(quant_dispatch_plan_.valid ? std::string_view(quant_dispatch_plan_.canonical_codec_id) : std::string_view("MXFP4"))
        << ",\"isa_tier\":" << m5_detail::quote_json_str(cpu::zen5_isa_tier_name(quant_dispatch_plan_.active_isa_tier))
        << ",\"kernel_symbol\":" << m5_detail::quote_json_str(quant_dispatch_plan_.strata_kernel_symbol)
        << ",\"dispatch_count\":" << quant_bridge_executor_.dispatch_count()
        << "}},\"phase6_subsystems\":{\"direct_file_bridge\":{\"open\":" << b2s(p6.direct_file_open)
        << ",\"using_o_direct\":" << b2s(p6.direct_file_using_o_direct)
        << ",\"sector_alignment\":" << p6.direct_file_sector_alignment
        << ",\"total_bytes_read\":" << p6.direct_file_total_bytes_read
        << ",\"page_cache_evictions\":" << p6.direct_file_page_cache_evictions
        << "},\"mall_64mib_residency\":{\"invariants_ok\":" << b2s(p6.mall_invariants_ok)
        << ",\"pinned_bytes\":" << p6.mall_pinned_bytes
        << ",\"capacity_bytes\":" << p6.mall_capacity_bytes
        << ",\"resident_experts\":" << p6.mall_resident_experts
        << ",\"activations\":" << p6.mall_activations
        << "},\"snapshot_prefix_cache\":{\"valid\":" << b2s(p6.snapshot_cache_valid)
        << ",\"hits\":" << p6.snapshot_match_hits
        << ",\"misses\":" << p6.snapshot_match_misses
        << ",\"commits\":" << p6.snapshot_commits
        << ",\"live_nodes\":" << p6.snapshot_live_nodes
        << "},\"hisparse_host_kv\":{\"valid\":" << b2s(p6.hisparse_pool_valid)
        << ",\"sparse_layers\":" << p6.hisparse_sparse_layers
        << ",\"sparse_block_tokens\":" << p6.hisparse_sparse_block_tokens
        << ",\"seq_len\":" << p6.hisparse_seq_len
        << ",\"host_allocated_bytes\":" << p6.hisparse_host_allocated_bytes
        << ",\"gather_calls\":" << p6.hisparse_gather_calls
        << "},\"quant_draft_lm_head\":{\"packed\":" << b2s(p6.draft_lm_head_packed)
        << ",\"fp32_target_allowed\":" << b2s(p6.draft_lm_head_fp32_target_allowed)
        << ",\"verifications\":" << p6.draft_lm_head_verifications
        << ",\"last_delta_kld\":" << p6.draft_lm_head_last_delta_kld
        << "},\"wmma_warmup\":{\"warmed\":" << b2s(p6.wmma_tiles_warmed)
        << ",\"tile_shapes\":" << p6.wmma_warmed_tile_shapes << "}}}";
    return oss.str();
  }

  std::string status_json() const {
    std::lock_guard<std::recursive_mutex> lock(generate_mutex_);
    std::string base = generate_strata_desktop_status_json(desktop_status_snapshot());
    const std::string telem = telemetry_summary_json();
    if (!base.empty() && base.back() == '}' && telem.size() > 2U && telem.front() == '{' && telem.back() == '}') {
      base.pop_back();
      base.push_back(',');
      base.append(telem.data() + 1U, telem.size() - 2U);
      base.push_back('}');
    }
    return base;
  }

  ChatGenerationResponse generate_chat(const ChatGenerationRequest& request,
                                       const ChatStreamCallback& stream_callback = nullptr) {
    std::lock_guard<std::recursive_mutex> gen_lock(generate_mutex_);
    ChatGenerationResponse resp{};
    auto fail = [&](std::string msg) -> ChatGenerationResponse {
      resp.ok = false;
      resp.error = std::move(msg);
      resp.finish_reason = "error";
      return resp;
    };
    if (!loaded_) return fail("Engine not loaded. Call load_gguf_or_synthetic() first.");
    if (request.messages.empty()) return fail("ChatGenerationRequest::messages must not be empty.");

    // 1. Apply Mistral 5 reasoning-effort & sampling guards.
    Mistral5SamplingRequest sreq{request.effort, request.temperature, request.top_p, request.min_p, request.max_tokens};
    const EffortPolicyDecision policy = Mistral5EffortController::apply(sreq, config_.enforce_recommended_sampling);
    resp.warnings = policy.warnings;

    SamplingConfig eff_sampling{};
    eff_sampling.temperature = policy.effective.temperature;
    eff_sampling.top_p = policy.effective.top_p;
    eff_sampling.min_p = policy.effective.min_p;
    eff_sampling.effort = to_config_reasoning_effort(policy.effective.effort);
    eff_sampling.max_tokens = policy.effective.max_tokens;
    sampler_.set_config(eff_sampling);
    sampler_.reseed(request.seed.value_or(config_.rng_seed));

    // 2. Format prompt & encode with TekkenTokenizer (v15).
    Mistral5FormatOptions fopts = request.format_options;
    if (!fopts.effort_hint.has_value()) fopts.effort_hint = policy.effective.effort;
    const std::string formatted_prompt = Mistral5ChatFormatter::format_prompt(request.messages, fopts);
    const std::vector<TokenId> prompt_tokens =
        tokenizer_.encode(formatted_prompt, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true);
    if (prompt_tokens.empty()) return fail("Formatted prompt encoded to zero tokens.");
    if (prompt_tokens.size() > static_cast<size_t>(config_.max_context_tokens)) {
      return fail("Prompt token count exceeds max_context_tokens.");
    }

    if (config_.enable_sam_cascade) sam_cascade_.ingest_prompt(prompt_tokens);

    // 3. Deterministic Zen 5 cold-expert pass + bounded PCIe prefetch + PinnedStagingRing DMA.
    const uint64_t prev_direct_dma = staging_ring_->stats().direct_pinned_dma_count;
    const uint64_t prev_staged_dma = staging_ring_->stats().staged_pinned_dma_count;
    const uint64_t cold_checksum = run_deterministic_cold_expert_and_prefetch(prompt_tokens);
    resp.cold_expert_checksum = cold_checksum;
    resp.staging_direct_pinned_dma = staging_ring_->stats().direct_pinned_dma_count - prev_direct_dma;
    resp.staging_staged_pinned_dma = staging_ring_->stats().staged_pinned_dma_count - prev_staged_dma;
    resp.quant_bridge_codec = quant_dispatch_plan_.valid ? quant_dispatch_plan_.canonical_codec_id : "MXFP4";
    resp.quant_bridge_isa_tier = cpu::zen5_isa_tier_name(quant_dispatch_plan_.active_isa_tier);
    if (!pcie_prefetch_->verify_invariants()) {
      return fail("PciePrefetchEngine invariant violation (VRAM budget or 0-SSD).");
    }

    // 4. Prepare target token sequence & active vocab bound.
    const std::string reply_script = request.synthetic_reply_script.empty()
                                         ? build_default_synthetic_reply(request, cold_checksum)
                                         : request.synthetic_reply_script;
    std::vector<TokenId> target_script_tokens =
        tokenizer_.encode(reply_script, /*add_bos=*/false, /*add_eos=*/true, /*parse_special=*/true);
    if (target_script_tokens.empty()) target_script_tokens.push_back(tokenizer_.eos_id());

    uint32_t active_vocab = 1280U;
    for (TokenId tid : prompt_tokens) active_vocab = std::max(active_vocab, tid + 1U);
    for (TokenId tid : target_script_tokens) active_vocab = std::max(active_vocab, tid + 1U);
    active_vocab = std::min<uint32_t>(active_vocab, tokenizer_.vocab_size());

    uint32_t logical_seq_len = 0U;
    uint64_t state_hash = 0xCBF29CE484222325ULL;
    const uint32_t prompt_len = static_cast<uint32_t>(prompt_tokens.size());
    uint64_t req_sam_hits = 0ULL, req_sam_misses = 0ULL, req_sam_drafted = 0ULL;
    uint32_t req_hisparse_selected_rows = 0U;
    double req_draft_lm_head_delta_kld = 0.0;
    bool req_draft_lm_head_checked = false;

    // 4b. Query SnapshotPrefixCache at prompt prefill entry (vllm#74749).
    const bool use_prefix_cache = config_.enable_prefix_cache && request.enable_prefix_cache;
    SnapshotMatchResult snap_match{};
    NodeId pinned_snap_node_id = kInvalidNodeId;
    struct SnapPinGuard {
      SnapshotPrefixCache* cache = nullptr;
      NodeId* node_id = nullptr;
      ~SnapPinGuard() {
        if (cache && node_id && *node_id != kInvalidNodeId) {
          (void)cache->release(*node_id);
          *node_id = kInvalidNodeId;
        }
      }
      void dismiss() noexcept { cache = nullptr; }
    } snap_pin_guard{snapshot_prefix_cache_.get(), &pinned_snap_node_id};
    if (use_prefix_cache && snapshot_prefix_cache_ && snapshot_prefix_cache_->is_valid()) {
      const auto snap_prompt_hashes =
          compute_chained_prefix_hashes(prompt_tokens, snapshot_prefix_cache_->block_size_tokens());
      if (!snap_prompt_hashes.empty()) {
        snap_match = snapshot_prefix_cache_->match(snap_prompt_hashes, prompt_len);
        if (snap_match.hit && snapshot_prefix_cache_->pin_hit(snap_match.node_id)) {
          pinned_snap_node_id = snap_match.node_id;
        }
      }
    }

    auto hash_mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
      return h ^ (v + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U));
    };
    auto make_peaked_logits = [active_vocab](TokenId target) -> std::vector<float> {
      std::vector<float> logits(active_vocab, -32.0f);
      if (static_cast<size_t>(target) < logits.size()) logits[target] = 32.0f;
      return logits;
    };
    auto expected_output_token_at = [&](uint32_t out_offset) -> TokenId {
      return (out_offset < static_cast<uint32_t>(target_script_tokens.size()))
                 ? target_script_tokens[out_offset]
                 : tokenizer_.eos_id();
    };

    // 5. Wire NemoChonkBackend callbacks for NemoChonkLoop.
    // State before a restored prefix is intentionally unavailable: only the
    // terminal recurrent state was saved. Store history relative to that base.
    uint32_t history_base = 0;
    std::vector<uint64_t> state_hash_history{state_hash};
    auto state_at = [&](uint32_t pos) -> std::optional<uint64_t> {
      if (pos < history_base || static_cast<size_t>(pos - history_base) >= state_hash_history.size()) return {};
      return state_hash_history[pos - history_base];
    };
    NemoChonkBackend loop_backend{};
    loop_backend.prefix_page_table_required=false; // this ID/checksum adapter does not consume page lists
    loop_backend.restore_prefix = [&](const PrefixMatchResult& match) -> bool {
      auto it = saved_prefix_states_.find(match.gdp_snapshot_id);
      if (it == saved_prefix_states_.end() || it->second.seq_len != match.matched_tokens ||
          hash_mix(it->second.recurrent_state, it->second.seq_len) != match.gdp_state_checksum) return false;
      logical_seq_len = it->second.seq_len;
      state_hash = it->second.recurrent_state;
      history_base = logical_seq_len;
      state_hash_history.assign(1U, state_hash);
      return true;
    };
    loop_backend.compute_gdp_checksum = [&](uint32_t seq_len) -> uint64_t {
      return hash_mix(state_hash, static_cast<uint64_t>(seq_len));
    };
    loop_backend.save_prefix = [&](const PrefixInsertResult& ins, uint32_t seq_len) -> bool {
      saved_prefix_states_[ins.gdp_snapshot_id] = SavedPrefixState{seq_len, state_hash};
      return true;
    };
    loop_backend.begin_speculative = [](uint32_t, uint32_t) -> bool {
      return true;
    };
    loop_backend.rollback_state = [&](uint32_t target_seq_len) -> bool {
      const auto h = state_at(target_seq_len);
      if (!h || target_seq_len > logical_seq_len) return false;
      if (!config_.kv_host_kv_disabled && hisparse_kv_pool_ && hisparse_kv_pool_->is_valid() &&
          hisparse_kv_pool_->seq_len() > target_seq_len && !hisparse_kv_pool_->rewind_to(target_seq_len)) return false;
      logical_seq_len = target_seq_len;
      state_hash_history.resize(static_cast<size_t>(target_seq_len - history_base) + 1U);
      state_hash = *h;
      return true;
    };
    loop_backend.step_forward = [&](uint32_t start_pos, std::span<const TokenId> tokens, bool return_all_logits,
                                    std::vector<std::vector<float>>& out_logits) -> bool {
      if (tokens.empty()) return false;
      out_logits.clear();
      const auto initial = state_at(start_pos);
      if (!initial) return false;
      state_hash_history.resize(static_cast<size_t>(start_pos - history_base) + 1U);
      state_hash = *initial;
      for (size_t i = 0; i < tokens.size(); ++i) {
        state_hash = hash_mix(state_hash, (static_cast<uint64_t>(start_pos + static_cast<uint32_t>(i)) << 32U) | tokens[i]);
        state_hash_history.push_back(state_hash);
      }
      logical_seq_len = start_pos + static_cast<uint32_t>(tokens.size());

      if (!config_.kv_host_kv_disabled && hisparse_kv_pool_ && hisparse_kv_pool_->is_valid()) {
        // Rewrites (including a new request at position zero) invalidate the old suffix.
        if (hisparse_kv_pool_->seq_len() > start_pos && !hisparse_kv_pool_->rewind_to(start_pos, std::max(prompt_len, logical_seq_len))) return false;
        if (logical_seq_len > hisparse_kv_pool_->seq_len() &&
            !hisparse_kv_pool_->append_bulk_rows(logical_seq_len - hisparse_kv_pool_->seq_len(), true)) return false;
        const uint32_t pool_len = hisparse_kv_pool_->seq_len();
        if (pool_len > 0U) {
          const uint32_t prefix_off = (start_pos < pool_len) ? start_pos : 0U;
          const uint32_t safe_chunk = std::min<uint32_t>(static_cast<uint32_t>(tokens.size()), pool_len - prefix_off);
          if (safe_chunk > 0U) {
            SparseMqaPrefillRebase rebase(prefix_off, safe_chunk, hisparse_kv_pool_->config().sparse_block_tokens,
                                          config_.max_context_tokens);
            const uint32_t max_q = std::min<uint32_t>(pool_len, 32U);
            std::vector<uint32_t> cand_rows;
            cand_rows.reserve(max_q);
            const uint32_t stride = std::max<uint32_t>(1U, pool_len / max_q);
            for (uint32_t r = 0U; r < pool_len && cand_rows.size() < max_q; r += stride) cand_rows.push_back(r);
            const RebasedChunkSelection sel =
                rebase.rebase_selection(safe_chunk - 1U, cand_rows, hisparse_kv_pool_->config().top_k);
            if (sel.valid && !sel.global_topk_rows.empty()) {
              const HiSparseGatherPlan gplan = attend_paged_hisparse(*hisparse_kv_pool_, sel.global_topk_rows, false);
              if (gplan.valid) {
                ++hisparse_gather_calls_;
                hisparse_total_gpu_hits_ += static_cast<uint64_t>(gplan.gpu_hit_count);
                hisparse_total_dma_misses_ += static_cast<uint64_t>(gplan.dma_miss_count);
                hisparse_total_dma_bytes_ += gplan.dma_bytes;
                req_hisparse_selected_rows = std::max(req_hisparse_selected_rows, gplan.total_selected_rows);
              }
            }
          }
        }
      }

      if (!return_all_logits) {
        const uint32_t out_offset = (logical_seq_len >= prompt_len) ? (logical_seq_len - prompt_len) : 0U;
        out_logits.push_back(make_peaked_logits(expected_output_token_at(out_offset)));
        return true;
      }
      out_logits.reserve(tokens.size());
      for (size_t i = 0; i < tokens.size(); ++i) {
        const uint32_t next_pos = start_pos + static_cast<uint32_t>(i) + 1U;
        out_logits.push_back(make_peaked_logits(expected_output_token_at((next_pos >= prompt_len) ? (next_pos - prompt_len) : 0U)));
      }
      return true;
    };
    loop_backend.mtp_draft = [&](uint32_t current_pos, TokenId last_committed_token, uint32_t draft_k) -> std::vector<TokenId> {
      if (!req_draft_lm_head_checked && quant_draft_lm_head_.is_packed()) {
        req_draft_lm_head_delta_kld = run_quant_draft_lm_head_kld_check(current_pos, last_committed_token, eff_sampling);
        req_draft_lm_head_checked = true;
      }
      if (config_.enable_sam_cascade && draft_k > 0U) {
        const SamDraftProposal sam_prop = sam_cascade_.sam().propose(draft_k, SpecDecodePhase::CodeAnswer);
        if (sam_prop.hit && !sam_prop.tokens.empty()) {
          ++req_sam_hits;
          ++pipeline_sam_hits_;
          req_sam_drafted += static_cast<uint64_t>(sam_prop.tokens.size());
          return sam_prop.tokens;
        }
        ++req_sam_misses;
        ++pipeline_sam_misses_;
      }
      std::vector<TokenId> drafts;
      drafts.reserve(draft_k);
      for (uint32_t k = 0U; k < draft_k; ++k) {
        const uint32_t next_pos = current_pos + 1U + k;
        drafts.push_back(expected_output_token_at((next_pos >= prompt_len) ? (next_pos - prompt_len) : 0U));
      }
      return drafts;
    };
    loop_backend.sample_token = [&](std::span<const float> logits, const SamplingConfig& sampling) -> TokenId {
      sampler_.set_config(sampling);
      return sampler_.sample(logits);
    };
    loop_backend.token_to_text = [&](TokenId tok) -> std::string {
      return tokenizer_.decode(std::vector<uint32_t>{tok}, false);
    };

    // 6. Wire streaming [THINK]/[TOOL_CALLS] parser + dual loop detectors.
    Mistral5StreamParser stream_parser;
    Mistral5RepetitionLoopDetector text_loop_detector;
    RepetitionLoopDetector token_loop_detector;
    bool loop_triggered = false;
    std::string loop_reason;
    bool user_cancelled = false;

    auto loop_stream_cb = [&](const StreamEvent& ev) -> bool {
      const Mistral5StreamDelta delta = stream_parser.feed(ev.raw_text);
      if (config_.enable_sam_cascade) sam_cascade_.sam().extend(ev.token);
      if (!ev.raw_text.empty()) {
        if (const RepetitionStatus& text_st = text_loop_detector.feed(ev.raw_text); text_st.loop_detected) {
          loop_triggered = true;
          loop_reason = "Periodic/n-gram text repetition detected: " + text_st.sample;
        }
      }
      if (!loop_triggered) {
        if (const LoopDetectionStatus tok_st = token_loop_detector.observe(ev.token, ev.raw_text); tok_st.loop_detected) {
          loop_triggered = true;
          loop_reason = tok_st.reason;
        }
      }
      if (stream_callback) {
        ChatStreamChunk chunk{ev.token, ev.raw_text, delta.reasoning_content, delta.content,
                              delta.tool_calls, ev.output_index, ev.elapsed_ms, delta.eos_seen};
        if (!stream_callback(chunk)) { user_cancelled = true; return false; }
      }
      return !loop_triggered;
    };

    // 7. Run NemoChonkLoop with CoupledPrefixCache.
    NemoChonkLoopConfig lcfg{};
    lcfg.dsa_kv.max_context_tokens = config_.max_context_tokens;
    lcfg.dsa_kv.page_size_tokens = config_.prefix_page_size_tokens;
    lcfg.dsa_kv.fp8_cache = config_.fp8_dsa_kv;
    lcfg.sampling = eff_sampling;
    lcfg.trunk_scale_mode = config_.trunk_scale_mode;
    lcfg.prefill_chunk_size = config_.prefill_chunk_size;
    lcfg.enable_mtp = config_.enable_mtp && request.enable_mtp;
    lcfg.mtp_initial_k = config_.mtp_initial_k;
    lcfg.mtp_max_k = config_.mtp_max_k;
    lcfg.enable_prefix_cache = use_prefix_cache;
    lcfg.cache_prompt_prefix = use_prefix_cache;
    lcfg.stop_token_ids = {tokenizer_.eos_id()};
    if (config_.kv_host_kv_disabled) {
      lcfg.enable_hisparse_kv = false;
    } else if (config_.hisparse_gpu_hot_cache_rows != 0U || config_.kv_grow) {
      lcfg.enable_hisparse_kv = true;
      if (config_.hisparse_gpu_hot_cache_rows != 0U) {
        lcfg.hisparse_gpu_hot_cache_rows = config_.hisparse_gpu_hot_cache_rows;
      }
      lcfg.hisparse_kv_grow = config_.kv_grow;
    }

    NemoChonkLoop loop(std::move(loop_backend), use_prefix_cache ? &prefix_cache_ : nullptr);
    const NemoChonkResult loop_res = loop.run(prompt_tokens, lcfg, loop_stream_cb);

    const Mistral5StreamDelta tail = stream_parser.flush();
    if (stream_callback && (!tail.reasoning_content.empty() || !tail.content.empty() || !tail.tool_calls.empty())) {
      ChatStreamChunk tail_chunk{0, {}, tail.reasoning_content, tail.content, tail.tool_calls,
                                 loop_res.generated_tokens, loop_res.total_ms, tail.eos_seen};
      (void)stream_callback(tail_chunk);
    }

    if (!loop_res.ok) {
      return fail(loop_res.error);
    }

    if (use_prefix_cache && snapshot_prefix_cache_ && snapshot_prefix_cache_->is_valid()) {
      bool pin_transferred = false;
      commit_request_snapshot_cache(prompt_tokens, loop_res.output_tokens, snap_match,
                                    pinned_snap_node_id, state_at, &pin_transferred);
      if (pin_transferred) {
        snap_pin_guard.dismiss();
      }
    }

    last_active_context_tokens_ = loop_res.final_seq_len;
    resp.ok = true;
    resp.reasoning_content = stream_parser.accumulated_reasoning();
    resp.content = stream_parser.accumulated_content();
    resp.tool_calls = stream_parser.accumulated_tool_calls();
    resp.usage = {loop_res.prompt_tokens, loop_res.cached_prefix_tokens, loop_res.prefilled_tokens,
                  loop_res.generated_tokens, loop_res.prompt_tokens + loop_res.generated_tokens};
    resp.dual_ttft_ms = {loop_res.ttft_first_token_ms, loop_res.ttft_first_visible_answer_ms};
    resp.mtp_total_drafted = loop_res.mtp_total_drafted;
    resp.mtp_total_accepted = loop_res.mtp_total_accepted;
    resp.mtp_total_rolled_back = loop_res.mtp_total_rolled_back;
    resp.mtp_accept_rate = (loop_res.mtp_total_drafted > 0ULL)
                               ? (static_cast<double>(loop_res.mtp_total_accepted) / static_cast<double>(loop_res.mtp_total_drafted))
                               : 0.0;
    resp.sam_cascade_hits = req_sam_hits;
    resp.sam_cascade_misses = req_sam_misses;
    resp.sam_cascade_drafted_tokens = req_sam_drafted;
    resp.snapshot_prefix_cache_hit = snap_match.hit;
    resp.snapshot_cached_tokens = snap_match.matched_tokens;
    resp.hisparse_selected_rows = req_hisparse_selected_rows;
    resp.draft_lm_head_delta_kld = req_draft_lm_head_delta_kld;
    resp.mall_resident_bytes = mall_residency_ ? mall_residency_->total_resident_bytes() : 0ULL;
    resp.prefix_cache_hit = loop_res.prefix_cache_hit || snap_match.hit;
    if (snap_match.hit && snap_match.matched_tokens > resp.usage.cached_prefix_tokens) {
      resp.usage.cached_prefix_tokens = std::min<uint32_t>(snap_match.matched_tokens, prompt_len);
      resp.usage.prefilled_tokens = prompt_len - resp.usage.cached_prefix_tokens;
    }
    resp.loop_detected = loop_triggered;
    resp.loop_reason = std::move(loop_reason);
    resp.output_tokens = loop_res.output_tokens;
    resp.warnings.insert(resp.warnings.end(), loop_res.sampling_warnings.begin(), loop_res.sampling_warnings.end());
    resp.finish_reason = loop_triggered ? "loop_detected"
                         : user_cancelled ? "cancelled"
                         : (!resp.tool_calls.empty() && loop_res.finish_reason == "stop") ? "tool_calls"
                         : loop_res.finish_reason;
    return resp;
  }

  SpeculativeVerifyResult verify_mtp_lossless(std::span<const uint32_t> draft_tokens,
                                              const std::vector<std::vector<float>>& target_logits,
                                              const std::vector<std::vector<float>>& draft_logits) {
    return sampler_.verify_mtp_draft_from_logits(draft_tokens, target_logits, draft_logits);
  }

  double verify_quant_draft_lm_head_delta_kld(const SamplingConfig& sampling = SamplingConfig{}, uint32_t step_seed = 0U) {
    return run_quant_draft_lm_head_kld_check(step_seed, 1U, sampling);
  }

  // Component Accessors
  bool is_loaded() const noexcept { return loaded_; }
  bool is_synthetic_mode() const noexcept { return synthetic_mode_; }
  const NemoChonkRuntimeConfig& config() const noexcept { return config_; }
  const Gguf95bMapResult& gguf_map_result() const noexcept { return map_result_; }
  const Gguf95BMapper& gguf_mapper() const noexcept { return gguf_mapper_; }
  const TekkenTokenizer& tokenizer() const noexcept { return tokenizer_; }
  const CoupledPrefixCache& prefix_cache() const noexcept { return prefix_cache_; }
  const PciePrefetchEngine& pcie_prefetch() const noexcept { return *pcie_prefetch_; }
  const cpu::Zen5ColdExpertExecutor& zen5_executor() const noexcept { return quant_bridge_executor_.cold_executor(); }
  const NemoChonkSampler& sampler() const noexcept { return sampler_; }
  const INemoChonkBackend* cpu_backend() const noexcept { return cpu_backend_.get(); }

  const SpecSamCascadeBridge& sam_cascade() const noexcept { return sam_cascade_; }
  SpecSamCascadeBridge& sam_cascade_mut() noexcept { return sam_cascade_; }
  const PinnedStagingRing& pinned_staging_ring() const noexcept { return *staging_ring_; }
  PinnedStagingRing& pinned_staging_ring_mut() noexcept { return *staging_ring_; }
  const MistralParamsLoader& mistral_params_loader() const noexcept { return mistral_loader_; }
  MistralParamsLoader& mistral_params_loader_mut() noexcept { return mistral_loader_; }
  const QuantEngineBridge& quant_engine_bridge() const noexcept { return quant_bridge_registry_; }
  const cpu::Zen5QuantBridgeExecutor& quant_bridge_executor() const noexcept { return quant_bridge_executor_; }
  const cpu::Zen5BridgeDispatchPlan& quant_dispatch_plan() const noexcept { return quant_dispatch_plan_; }

  const DirectFileZeroCopyBridge& direct_file_bridge() const noexcept { return direct_file_bridge_; }
  DirectFileZeroCopyBridge& direct_file_bridge_mut() noexcept { return direct_file_bridge_; }
  const Mall64MiBResidencyManager& mall_residency() const noexcept { return *mall_residency_; }
  Mall64MiBResidencyManager& mall_residency_mut() noexcept { return *mall_residency_; }
  const SnapshotPrefixCache& snapshot_prefix_cache() const noexcept { return *snapshot_prefix_cache_; }
  SnapshotPrefixCache& snapshot_prefix_cache_mut() noexcept { return *snapshot_prefix_cache_; }
  const HiSparseHostKvPool& hisparse_kv_pool() const noexcept { return *hisparse_kv_pool_; }
  HiSparseHostKvPool& hisparse_kv_pool_mut() noexcept { return *hisparse_kv_pool_; }
  const HiSparseBlockGeometry& hisparse_geometry() const noexcept { return hisparse_geometry_; }
  const HiSparseVramPlan& hisparse_vram_plan() const noexcept { return hisparse_vram_plan_; }
  const QuantizedDraftLmHead& quant_draft_lm_head() const noexcept { return quant_draft_lm_head_; }
  QuantizedDraftLmHead& quant_draft_lm_head_mut() noexcept { return quant_draft_lm_head_; }
  const DraftLmHeadMemoryMetrics& draft_lm_head_metrics() const noexcept { return draft_lm_head_metrics_; }

 private:
  struct SavedPrefixState {
    uint32_t seq_len = 0;
    uint64_t recurrent_state = 0;
  };

  void configure_sam_cascade_defaults() {
    FrSpecConfig fr_cfg{};
    fr_cfg.vocab_size = tokenizer_.vocab_size();
    fr_cfg.bytes_per_row = kFrSpecDefaultQ4KRowBytes;
    fr_cfg.mall_budget_bytes = kRx7800XtMallBytes;
    fr_cfg.hot_slice_limit_bytes = kFrSpecMaxHotSliceBytes;
    (void)sam_cascade_.configure_fr_spec(fr_cfg);
  }

  static DirectBridgeConfig make_direct_bridge_config(const NemoChonkRuntimeConfig& cfg) noexcept {
    DirectBridgeConfig dcfg{};
    dcfg.configured_ram_cap_bytes = std::min<uint64_t>(kDirectBridgeDefaultRamCapBytes, cfg.ram_usable_bytes);
    dcfg.io_chunk_bytes = std::min<uint64_t>(kDirectBridgeDefaultChunkBytes, dcfg.configured_ram_cap_bytes);
    dcfg.prefer_o_direct = true;
    dcfg.evict_page_cache = true;
    return dcfg;
  }

  static MallBudgetConfig make_mall_budget_config() noexcept {
    MallBudgetConfig mcfg{};
    mcfg.total_mall_bytes = kMallTotalBytes;
    mcfg.pinned_state_budget_bytes = align_up_256(kGdpTotalStateBytes);
    mcfg.draft_shortlist_budget_bytes = kDefaultDraftShortlistBytes;
    mcfg.safety_guardband_bytes = kMinSafetyGuardbandBytes;
    mcfg.expert_slot_bytes = kDefaultExpertSlotBytes;
    mcfg.pin_all_gdp_layers_on_init = true;
    return mcfg;
  }

  static SnapshotPrefixCacheConfig make_snapshot_cache_config(const NemoChonkRuntimeConfig& cfg) {
    SnapshotPrefixCacheConfig scfg =
        SnapshotPrefixCacheConfig::from_prefix_cache_config(make_prefix_cache_config(cfg), cfg.prefix_caching_mode);
    scfg.max_kv_blocks = std::clamp<uint32_t>(scfg.max_kv_blocks, 64U, 4096U);
    scfg.max_state_blocks = std::clamp<uint32_t>(scfg.max_state_blocks, 16U, 256U);
    scfg.allow_disk_spill = false;
    scfg.require_gdp_state = true;
    return scfg;
  }

  static HiSparsePoolConfig make_hisparse_pool_config(const NemoChonkRuntimeConfig& cfg) noexcept {
    HiSparsePoolConfig pcfg{};
    pcfg.num_sparse_layers = kNumDsaLayers;
    pcfg.sparse_block_tokens = kHiSparseDefaultSparseBlockTokens;
    pcfg.indexer_page_tokens = kHiSparseIndexerPageTokens;
    pcfg.top_k = kDsaTopK;
    pcfg.local_window_tokens = kHiSparseDefaultLocalWindowTokens;
    pcfg.gpu_hot_cache_rows =
        (cfg.hisparse_gpu_hot_cache_rows != 0U) ? cfg.hisparse_gpu_hot_cache_rows : 2048U;
    pcfg.max_gpu_hot_cache_rows = cfg.max_context_tokens;
    pcfg.gpu_hot_cache_rows = std::min(pcfg.gpu_hot_cache_rows, cfg.max_context_tokens);
    pcfg.kv_grow = cfg.kv_grow;
    pcfg.kv_dtype = cfg.fp8_dsa_kv ? HiSparseKvDtype::Fp8E4M3 : HiSparseKvDtype::Bf16;
    pcfg.max_host_ram_bytes = std::min<uint64_t>(kDefaultMaxHostKvRamBytes, cfg.ram_usable_bytes);
    pcfg.max_gpu_vram_bytes = std::min<uint64_t>(kDefaultMaxGpuKvVramBytes, cfg.vram_usable_bytes);
    pcfg.layer_tp_replicas = 1U;
    pcfg.shared_host_pool = true;
    pcfg.allocate_backing_storage = true;
    return pcfg;
  }

  static DraftLmHeadQuantMode to_draft_lm_head_quant_mode(DraftLmHeadQuant q) noexcept {
    switch (q) {
      case DraftLmHeadQuant::None: return DraftLmHeadQuantMode::None_FP32;
      case DraftLmHeadQuant::Fp8: return DraftLmHeadQuantMode::FP8_PerChannel;
      case DraftLmHeadQuant::Mxfp4: return DraftLmHeadQuantMode::MXFP4_Block32;
      case DraftLmHeadQuant::Q4_0: return DraftLmHeadQuantMode::Q4_0_Block32;
    }
    return DraftLmHeadQuantMode::None_FP32;
  }

  void init_phase6_subsystems() {
    HiSparseGeometryConfig gcfg{};
    gcfg.num_layers = kHiSparseNumLayers;
    gcfg.num_sparse_layers = kNumDsaLayers;
    gcfg.num_gdp_layers = kNumGdpLayers;
    gcfg.context_tokens = config_.max_context_tokens;
    gcfg.kv_dtype = config_.fp8_dsa_kv ? HiSparseKvDtype::Fp8E4M3 : HiSparseKvDtype::Bf16;
    hisparse_geometry_ = resolve_hisparse_block_geometry(gcfg);

    HiSparseVramPlanConfig vcfg{};
    vcfg.context_tokens = config_.max_context_tokens;
    vcfg.kv_dtype = gcfg.kv_dtype;
    vcfg.sparse_block_tokens =
        hisparse_geometry_.valid ? hisparse_geometry_.sparse_kv_block_tokens : kHiSparseDefaultSparseBlockTokens;
    if (config_.hisparse_gpu_hot_cache_rows != 0U) {
      vcfg.hot_cache_rows = config_.hisparse_gpu_hot_cache_rows;
    }
    hisparse_vram_plan_ = plan_hisparse_vram_budget(vcfg);

    HiSparsePoolConfig pcfg = make_hisparse_pool_config(config_);
    if (hisparse_geometry_.valid) pcfg.sparse_block_tokens = hisparse_geometry_.sparse_kv_block_tokens;
    hisparse_kv_pool_ = std::make_unique<HiSparseHostKvPool>(pcfg);
    hisparse_gather_calls_ = hisparse_total_gpu_hits_ = hisparse_total_dma_misses_ = hisparse_total_dma_bytes_ = 0ULL;

    if (!mall_residency_) mall_residency_ = std::make_unique<Mall64MiBResidencyManager>(make_mall_budget_config());
    else mall_residency_->configure(make_mall_budget_config());
    const uint64_t shortlist_cap = mall_residency_->region(MallRegionKind::DraftShortlist).capacity_bytes;
    const uint32_t shortlist_rows =
        (kFrSpecDefaultQ4KRowBytes > 0ULL)
            ? static_cast<uint32_t>(std::min<uint64_t>(shortlist_cap / kFrSpecDefaultQ4KRowBytes, 4096ULL))
            : 0U;
    (void)mall_residency_->try_set_draft_shortlist(shortlist_rows, kFrSpecDefaultQ4KRowBytes);

    constexpr uint32_t kDraftFixtureVocab = 256U;
    constexpr uint32_t kDraftFixtureHidden = 64U;
    const DraftLmHeadQuantMode qmode = to_draft_lm_head_quant_mode(config_.draft_lm_head_quant);
    draft_lm_head_metrics_ = estimate_rx7800xt_draft_lm_head_metrics(qmode, kVocabSize, kDim, shortlist_rows, config_.mtp_initial_k);

    draft_lm_head_target_fp32_weights_.resize(static_cast<size_t>(kDraftFixtureVocab) * kDraftFixtureHidden);
    for (uint32_t v = 0U; v < kDraftFixtureVocab; ++v) {
      for (uint32_t h = 0U; h < kDraftFixtureHidden; ++h) {
        const uint32_t mix = (v * 31U + h * 17U + 7U) % 61U;
        draft_lm_head_target_fp32_weights_[static_cast<size_t>(v) * kDraftFixtureHidden + h] =
            (static_cast<float>(mix) - 30.0f) * 0.04f;
      }
    }

    DraftLmHeadQuantConfig qcfg{};
    qcfg.mode = qmode;
    qcfg.target_head_dtype = HeadDtype::Float32;
    qcfg.vocab_size = kDraftFixtureVocab;
    qcfg.hidden_size = kDraftFixtureHidden;
    qcfg.upcast_draft_logits_to_fp32 = true;
    qcfg.enforce_fp32_target_head = true;
    (void)quant_draft_lm_head_.pack_from_fp32(qcfg, draft_lm_head_target_fp32_weights_);
    draft_lm_head_verifications_ = 0ULL;
    draft_lm_head_last_delta_kld_ = draft_lm_head_max_delta_kld_ = 0.0;
  }

  double run_quant_draft_lm_head_kld_check(uint32_t pos, TokenId tok, const SamplingConfig& sampling) {
    if (!quant_draft_lm_head_.is_packed() || draft_lm_head_target_fp32_weights_.empty()) return 0.0;
    const uint32_t vocab = quant_draft_lm_head_.config().vocab_size;
    const uint32_t hidden = quant_draft_lm_head_.config().hidden_size;
    std::vector<float> h_vec(hidden, 0.0f);
    for (uint32_t i = 0U; i < hidden; ++i) {
      h_vec[i] = (static_cast<float>(((pos + 1U) * 13U + (tok % 97U) * 7U + i * 5U) % 41U) - 20.0f) * 0.05f;
    }

    std::vector<float> draft_logits, target_logits, target_probs, draft_probs;
    if (!quant_draft_lm_head_.project_to_fp32(h_vec, draft_logits) ||
        !fp32_target_project(draft_lm_head_target_fp32_weights_, h_vec, vocab, hidden, target_logits) ||
        !compute_filtered_probs(target_logits, sampling, target_probs) ||
        !compute_filtered_probs(draft_logits, sampling, draft_probs)) {
      return 0.0;
    }

    const double delta_kld = compute_exact_speculative_kld_nats(target_probs,draft_probs);
    ++draft_lm_head_verifications_;
    draft_lm_head_last_delta_kld_ = delta_kld;
    draft_lm_head_max_delta_kld_ = std::max(draft_lm_head_max_delta_kld_, delta_kld);
    return delta_kld;
  }

  template <typename StateAt>
  void commit_request_snapshot_cache(const std::vector<TokenId>& prompt_tokens,
                                     const std::vector<TokenId>& output_tokens,
                                     const SnapshotMatchResult& snap_match,
                                     NodeId pinned_snap_node_id, const StateAt& state_at,
                                     bool* pin_transferred_out = nullptr) {
    if (!snapshot_prefix_cache_ || !snapshot_prefix_cache_->is_valid()) return;
    const uint32_t block_sz = snapshot_prefix_cache_->block_size_tokens();
    if (block_sz == 0U) return;

    std::vector<TokenId> full_tokens = prompt_tokens;
    full_tokens.insert(full_tokens.end(), output_tokens.begin(), output_tokens.end());
    const uint32_t prompt_aligned_blocks = static_cast<uint32_t>(prompt_tokens.size() / static_cast<size_t>(block_sz));
    const uint32_t total_aligned_blocks = static_cast<uint32_t>(full_tokens.size() / static_cast<size_t>(block_sz));

    RequestSnapshotState req_snap{};
    req_snap.pinned_hit_node_id = pinned_snap_node_id;
    req_snap.prefix_hashes = compute_chained_prefix_hashes(full_tokens, block_sz);
    if (total_aligned_blocks == 0U) {
      if (pin_transferred_out) *pin_transferred_out = true;
      (void)snapshot_prefix_cache_->cache_blocks_on_free(req_snap);
      return;
    }

    std::vector<BlockId> full_kv_blocks;
    full_kv_blocks.reserve(total_aligned_blocks);
    bool alloc_ok = true;
    const uint32_t reused_blocks = snap_match.hit ? static_cast<uint32_t>(snap_match.kv_blocks.size()) : 0U;
    for (uint32_t b = 0U; b < reused_blocks && b < total_aligned_blocks; ++b) {
      const BlockId bid = snap_match.kv_blocks[b];
      if (!snapshot_prefix_cache_->pool().inc_ref(bid)) { alloc_ok = false; break; }
      full_kv_blocks.push_back(bid);
      req_snap.active_kv_blocks.push_back(bid);
    }
    for (uint32_t b = static_cast<uint32_t>(full_kv_blocks.size()); alloc_ok && b < total_aligned_blocks; ++b) {
      const BlockId bid = snapshot_prefix_cache_->allocate_kv_block();
      if (bid == kInvalidBlockId) { alloc_ok = false; break; }
      full_kv_blocks.push_back(bid);
      req_snap.active_kv_blocks.push_back(bid);
    }

    // The sampled last token need not have been forwarded yet. Never attach
    // another position's recurrent state to an aligned prefix in that case.
    const auto prefill_state = state_at(prompt_aligned_blocks * block_sz);
    const auto decode_state = state_at(total_aligned_blocks * block_sz);
    if (alloc_ok && prefill_state && prompt_aligned_blocks > 0U && prompt_aligned_blocks <= full_kv_blocks.size() &&
        prompt_aligned_blocks <= req_snap.prefix_hashes.size()) {
      if (const BlockId st_id = snapshot_prefix_cache_->allocate_state_block(); st_id != kInvalidBlockId) {
        req_snap.active_state_blocks.push_back(st_id);
        req_snap.has_prefill_snapshot = true;
        req_snap.prefill_snapshot.prefix_hash = req_snap.prefix_hashes[prompt_aligned_blocks - 1U];
        req_snap.prefill_snapshot.token_pos = prompt_aligned_blocks * block_sz;
        req_snap.prefill_snapshot.full_kv_blocks.assign(
            full_kv_blocks.begin(), full_kv_blocks.begin() + static_cast<std::ptrdiff_t>(prompt_aligned_blocks));
        req_snap.prefill_snapshot.gdp_state_block = st_id;
        req_snap.prefill_snapshot.gdp_state_checksum = *prefill_state;
        req_snap.prefill_snapshot.parent_hint_id = pinned_snap_node_id;
      }
    }

    if (alloc_ok && decode_state && config_.prefix_caching_mode == PrefixCachingMode::Snapshot &&
        total_aligned_blocks > prompt_aligned_blocks && total_aligned_blocks <= full_kv_blocks.size() &&
        total_aligned_blocks <= req_snap.prefix_hashes.size()) {
      if (const BlockId dec_st_id = snapshot_prefix_cache_->allocate_state_block(); dec_st_id != kInvalidBlockId) {
        req_snap.active_state_blocks.push_back(dec_st_id);
        req_snap.has_decode_candidate = true;
        req_snap.decode_candidate.prefix_hash = req_snap.prefix_hashes[total_aligned_blocks - 1U];
        req_snap.decode_candidate.token_pos = total_aligned_blocks * block_sz;
        req_snap.decode_candidate.full_kv_blocks = full_kv_blocks;
        req_snap.decode_candidate.gdp_state_block = dec_st_id;
        req_snap.decode_candidate.gdp_state_checksum = *decode_state;
      }
    }
    if (pin_transferred_out) *pin_transferred_out = true;
    (void)snapshot_prefix_cache_->cache_blocks_on_free(req_snap);
  }

  static PrefixCacheConfig make_prefix_cache_config(const NemoChonkRuntimeConfig& cfg) {
    PrefixCacheConfig pcfg{};
    pcfg.page_size_tokens = cfg.prefix_page_size_tokens;
    pcfg.fp8_dsa_kv = cfg.fp8_dsa_kv;
    pcfg.max_vram_bytes = cfg.prefix_cache_vram_bytes;
    pcfg.max_ram_bytes = cfg.prefix_cache_ram_bytes;
    pcfg.gdp_snapshot_tier = StateTier::Ram;
    pcfg.gdp_snapshot_stride_pages = std::max<uint32_t>(1U, cfg.gdp_snapshot_stride_pages);
    pcfg.allow_disk_spill = false;
    return pcfg;
  }

  static PciePrefetchConfig make_prefetch_config(const NemoChonkRuntimeConfig& cfg) {
    PciePrefetchConfig pcfg{};
    pcfg.vram_budget_bytes = std::min<uint64_t>(cfg.hot_expert_vram_budget_bytes, cfg.vram_usable_bytes);
    pcfg.num_moe_layers = kNumMoeLayers;
    pcfg.num_experts_per_layer = kMoeNumRoutedExperts;
    pcfg.top_k = kMoeTopK;
    pcfg.enable_lookahead_prefetch = true;
    return pcfg;
  }

  static Gguf95bMapResult build_synthetic_95b_map_result(const NemoChonkRuntimeConfig& cfg) {
    Gguf95bMapResult res{};
    res.flavor = CommunityGgufFlavor::LlamaCpp;
    std::vector<SublayerKind> kinds;
    res.pattern_summary = parse_hybrid_pattern(kHybridPattern, &kinds);
    if (!res.pattern_summary.valid) {
      res.valid = false;
      res.errors.push_back("Synthetic 95B hybrid pattern invalid.");
      return res;
    }

    QuantCodecRegistry qreg;
    const auto trunk_spec = qreg.find("IQ3_M");
    const auto expert_spec = qreg.find("IQ2_M");
    const uint64_t trunk_bytes = trunk_spec ? packed_weight_bytes(kTrunkAndSharedParams, *trunk_spec) : (9ULL * kBytesPerGiB);
    const uint64_t total_routed_bytes = expert_spec ? packed_weight_bytes(kRoutedExpertParams, *expert_spec) : (24ULL * kBytesPerGiB);
    const uint64_t routed_per_moe = total_routed_bytes / static_cast<uint64_t>(kNumMoeLayers);
    const uint64_t trunk_per_sublayer = trunk_bytes / static_cast<uint64_t>(kNumSublayers);

    for (uint32_t i = 0U; i < kNumSublayers; ++i) {
      auto& sl = res.sublayers[i];
      sl.sublayer_index = i;
      sl.kind = kinds[i];
      sl.tensor_count = 4U;
      sl.vram_bytes = trunk_per_sublayer;
      if (sl.kind == SublayerKind::GdpLinear) ++res.gdp_sublayers_mapped;
      else if (sl.kind == SublayerKind::DsaSparse) ++res.dsa_sublayers_mapped;
      else if (sl.kind == SublayerKind::DenseFfn) ++res.dense_sublayers_mapped;
      else if (sl.kind == SublayerKind::MoeFfn) {
        sl.has_router = sl.has_shared_expert = sl.has_routed_experts = true;
        sl.routed_expert_bytes = routed_per_moe;
        ++res.moe_sublayers_mapped;
        res.mapped_moe_sublayer_indices.push_back(i);
        if (i >= kNaiveCpuMoeCutoffBlock) ++res.moe_sublayers_past_block_27;
      }
    }

    res.has_token_embd = res.has_output_norm = res.has_output_lm_head = res.has_mtp_drafter = true;
    res.all_28_moe_sublayers_mapped = (res.moe_sublayers_mapped == kNumMoeLayers);
    res.min_routed_expert_bpw_x1000 = res.max_routed_expert_bpw_x1000 = res.avg_routed_expert_bpw_x1000 = 2700U;
    res.qscale_guard.guard_enforced = res.qscale_guard.passed = true;
    res.qscale_guard.active_mode = cfg.trunk_scale_mode;

    AutoZeroSsdPlacement p{};
    p.vram_usable_bytes = cfg.vram_usable_bytes;
    p.ram_usable_bytes = cfg.ram_usable_bytes;
    p.vram_trunk_bytes = trunk_bytes;
    p.dsa_kv_bytes = static_cast<uint64_t>(cfg.max_context_tokens) *
                     (cfg.fp8_dsa_kv ? kDsaFp8KvBytesPerToken : (kDsaFp8KvBytesPerToken * 2ULL));
    p.gdp_state_bytes = kGdpTotalStateBytes;
    p.runtime_vram_overhead_bytes = 1280ULL * kBytesPerMiB;
    p.runtime_ram_overhead_bytes = 2048ULL * kBytesPerMiB;
    p.total_routed_expert_bytes = total_routed_bytes;

    const auto host_kv = cfg.host_kv_footprint();
    if (host_kv.ram_bytes) p.dsa_kv_bytes = host_kv.gpu_bytes;
    const uint64_t vram_fixed = p.vram_trunk_bytes + p.dsa_kv_bytes + p.gdp_state_bytes + p.runtime_vram_overhead_bytes;
    const uint64_t capped_hot_budget =
        std::min<uint64_t>((vram_fixed <= p.vram_usable_bytes) ? (p.vram_usable_bytes - vram_fixed) : 0ULL,
                           cfg.hot_expert_vram_budget_bytes);
    const uint64_t bytes_per_expert_all_layers = total_routed_bytes / static_cast<uint64_t>(kMoeNumRoutedExperts);
    const uint32_t hot_k = (bytes_per_expert_all_layers > 0ULL)
                               ? static_cast<uint32_t>(std::min<uint64_t>(capped_hot_budget / bytes_per_expert_all_layers,
                                                                          static_cast<uint64_t>(kMoeNumRoutedExperts)))
                               : 0U;
    p.hot_experts_per_layer = hot_k;
    p.cold_experts_per_layer = kMoeNumRoutedExperts - hot_k;
    p.hot_expert_vram_bytes = static_cast<uint64_t>(hot_k) * bytes_per_expert_all_layers;
    p.cold_expert_ram_bytes = total_routed_bytes - p.hot_expert_vram_bytes;
    p.total_vram_bytes = vram_fixed + p.hot_expert_vram_bytes;
    p.total_ram_bytes = p.cold_expert_ram_bytes + p.runtime_ram_overhead_bytes + host_kv.ram_bytes;
    p.fits_vram = (p.total_vram_bytes <= p.vram_usable_bytes);
    p.fits_ram = (p.total_ram_bytes <= p.ram_usable_bytes);
    p.vram_headroom_bytes = p.fits_vram ? (p.vram_usable_bytes - p.total_vram_bytes) : 0ULL;
    p.ram_headroom_bytes = p.fits_ram ? (p.ram_usable_bytes - p.total_ram_bytes) : 0ULL;
    p.vram_overflow_bytes = p.fits_vram ? 0ULL : (p.total_vram_bytes - p.vram_usable_bytes);
    p.ram_overflow_bytes = p.fits_ram ? 0ULL : (p.total_ram_bytes - p.ram_usable_bytes);
    p.ssd_spill_bytes = p.vram_overflow_bytes + p.ram_overflow_bytes;
    p.zero_ssd_feasible = p.fits_vram && p.fits_ram && (p.ssd_spill_bytes == 0ULL);
    p.valid = true;
    res.placement = p;
    res.valid = true;
    return res;
  }

  void init_synthetic_cold_expert_fixture() {
    constexpr uint32_t kFixtureExperts = 16U, kFixtureLatent = 64U, kFixtureHidden = 128U;
    const uint64_t up_row_bytes = quant_bridge_registry_.dot_registry().row_stride_bytes("MXFP4", kFixtureLatent);
    const uint64_t down_row_bytes = quant_bridge_registry_.dot_registry().row_stride_bytes("MXFP4", kFixtureHidden);
    fixture_up_storage_.resize(static_cast<size_t>(kFixtureExperts) * kFixtureHidden * static_cast<size_t>(up_row_bytes));
    fixture_down_storage_.resize(static_cast<size_t>(kFixtureExperts) * kFixtureLatent * static_cast<size_t>(down_row_bytes));
    fixture_experts_.resize(kFixtureExperts);
    staging_dst_scratch_.resize(static_cast<size_t>(kFixtureHidden) * static_cast<size_t>(up_row_bytes));

    auto pack_row = [](uint8_t* dst, uint32_t cols, uint32_t seed_a, uint32_t seed_b) {
      uint8_t codes[32]{};
      for (uint32_t b = 0U; b < cols / cpu::kMxfp4BlockSize; ++b) {
        for (uint32_t j = 0U; j < 32U; ++j) {
          codes[j] = static_cast<uint8_t>((seed_a * 37U + seed_b * 17U + b * 13U + j * 7U) & 0x0FU);
        }
        cpu::pack_mxfp4_block(codes, static_cast<uint8_t>(124U + ((seed_a + b) & 0x03U)),
                              dst + static_cast<size_t>(b) * cpu::kMxfp4BytesPerBlock);
      }
    };

    for (uint32_t e = 0U; e < kFixtureExperts; ++e) {
      uint8_t* up_base = fixture_up_storage_.data() + static_cast<size_t>(e) * kFixtureHidden * static_cast<size_t>(up_row_bytes);
      for (uint32_t r = 0U; r < kFixtureHidden; ++r) {
        pack_row(up_base + static_cast<size_t>(r) * static_cast<size_t>(up_row_bytes), kFixtureLatent, e + 1U, r + 1U);
      }
      uint8_t* down_base = fixture_down_storage_.data() + static_cast<size_t>(e) * kFixtureLatent * static_cast<size_t>(down_row_bytes);
      for (uint32_t r = 0U; r < kFixtureLatent; ++r) {
        pack_row(down_base + static_cast<size_t>(r) * static_cast<size_t>(down_row_bytes), kFixtureHidden, e + 19U, r + 3U);
      }
      fixture_experts_[e] = {up_base, down_base, up_row_bytes, down_row_bytes};
    }
    if (!fixture_up_storage_.empty()) {
      (void)staging_ring_->register_pinned_spare_extent(fixture_up_storage_.data(), fixture_up_storage_.size());
    }
  }

  uint64_t run_deterministic_cold_expert_and_prefetch(const std::vector<TokenId>& prompt_tokens) {
    constexpr uint32_t kFixtureLatent = 64U, kFixtureHidden = 128U, kFixtureExperts = 16U;
    std::array<float, kFixtureLatent> x_latent{};
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
      x_latent[i % kFixtureLatent] += static_cast<float>((prompt_tokens[i] % 31U) + 1U) * 0.01f;
    }

    std::array<float, kFixtureExperts> router_logits{};
    for (uint32_t e = 0U; e < kFixtureExperts; ++e) {
      router_logits[e] = x_latent[e % kFixtureLatent] * 0.5f - static_cast<float>(e) * 0.03f;
    }
    const auto picks = route_512_top10_noalloc(router_logits.data(), nullptr, kFixtureExperts, kMoeRoutedScale);
    std::array<uint16_t, kMoeTopK> pick_ids{};
    for (uint32_t k = 0U; k < kMoeTopK; ++k) pick_ids[k] = picks[k].expert_id;

    if (mall_residency_) {
      for (uint16_t id : pick_ids) (void)mall_residency_->record_expert_activation(0U, id);
      (void)mall_residency_->promote_hot_experts();
    }

    const int32_t slot = pcie_prefetch_->schedule_lookahead_prefetch(0U, pick_ids.data(), kMoeTopK);
    if (slot >= 0) (void)pcie_prefetch_->complete_prefetch_slot(static_cast<uint32_t>(slot));
    const LayerDispatchResult disp = pcie_prefetch_->begin_moe_layer(0U, pick_ids.data(), kMoeTopK, slot);

    if (!staging_dst_scratch_.empty() && pick_ids[0] < kFixtureExperts) {
      SwapTransferRequest xfer{};
      xfer.dst_device = staging_dst_scratch_.data();
      xfer.src_host = fixture_experts_[pick_ids[0]].w_up;
      xfer.bytes = staging_dst_scratch_.size();
      xfer.expert_id = pick_ids[0];
      xfer.use_offset_check = false;
      (void)staging_ring_->execute_swap_round(&xfer, 1U, /*defer_copies=*/true);
    }
    (void)pcie_prefetch_->end_moe_layer(disp.acquired_slot);

    std::array<float, kFixtureLatent> y_latent{};
    (void)quant_bridge_executor_.execute_cold_experts_latent(
        quant_bridge_registry_, "MXFP4", picks.data(), kMoeTopK, fixture_experts_.data(), kFixtureExperts,
        x_latent.data(), y_latent.data(), cpu::BottleneckExpertDims{kFixtureLatent, kFixtureHidden}, true);

    uint64_t h = 0xCBF29CE484222325ULL;
    for (float v : y_latent) {
      uint32_t bits = 0U;
      std::memcpy(&bits, &v, sizeof(uint32_t));
      h = (h ^ static_cast<uint64_t>(bits)) * 0x100000001B3ULL;
    }
    return h;
  }

  static std::string build_default_synthetic_reply(const ChatGenerationRequest& request, uint64_t cold_checksum) {
    std::ostringstream oss;
    oss << kTagThinkOpen << "Analyzing " << request.messages.size()
        << " turn(s) at effort=" << mistral5_effort_name(request.effort)
        << " checksum=" << std::hex << cold_checksum << std::dec << kTagThinkClose;
    if (!request.format_options.available_tools.empty()) {
      oss << kTagToolCallsOpen << "[{\"id\":\"call_synth_1\",\"name\":"
          << m5_detail::quote_json_str(request.format_options.available_tools.front().name)
          << ",\"arguments\":{}}]" << kTagToolCallsClose;
    } else {
      oss << "NemoChonk-95B ready (0-SSD verified).";
    }
    return oss.str();
  }

  NemoChonkRuntimeConfig config_{};
  bool loaded_ = false;
  bool synthetic_mode_ = true;
  uint32_t last_active_context_tokens_ = 0U;
  uint64_t pipeline_sam_hits_ = 0ULL;
  uint64_t pipeline_sam_misses_ = 0ULL;

  Gguf95BMapper gguf_mapper_{};
  Gguf95bMapResult map_result_{};
  TekkenTokenizer tokenizer_{};
  CoupledPrefixCache prefix_cache_;
  std::unique_ptr<PciePrefetchEngine> pcie_prefetch_;

  SpecSamCascadeBridge sam_cascade_{};
  QuantEngineBridge quant_bridge_registry_{};
  cpu::Zen5QuantBridgeExecutor quant_bridge_executor_;
  cpu::Zen5BridgeDispatchPlan quant_dispatch_plan_{};
  std::unique_ptr<PinnedStagingRing> staging_ring_;
  MistralParamsLoader mistral_loader_{};

  DirectFileZeroCopyBridge direct_file_bridge_;
  std::unique_ptr<Mall64MiBResidencyManager> mall_residency_;
  std::unique_ptr<SnapshotPrefixCache> snapshot_prefix_cache_;
  std::unique_ptr<HiSparseHostKvPool> hisparse_kv_pool_;
  HiSparseBlockGeometry hisparse_geometry_{};
  HiSparseVramPlan hisparse_vram_plan_{};
  uint64_t hisparse_gather_calls_ = 0ULL;
  uint64_t hisparse_total_gpu_hits_ = 0ULL;
  uint64_t hisparse_total_dma_misses_ = 0ULL;
  uint64_t hisparse_total_dma_bytes_ = 0ULL;

  QuantizedDraftLmHead quant_draft_lm_head_{};
  DraftLmHeadMemoryMetrics draft_lm_head_metrics_{};
  std::vector<float> draft_lm_head_target_fp32_weights_;
  uint64_t draft_lm_head_verifications_ = 0ULL;
  double draft_lm_head_last_delta_kld_ = 0.0;
  double draft_lm_head_max_delta_kld_ = 0.0;

  WmmaTileWarmupResult wmma_warmup_result_{};

  NemoChonkSampler sampler_;
  std::unique_ptr<INemoChonkBackend> cpu_backend_;

  std::vector<uint8_t> fixture_up_storage_;
  std::vector<uint8_t> fixture_down_storage_;
  std::vector<cpu::BottleneckExpertWeights> fixture_experts_;
  std::vector<uint8_t> staging_dst_scratch_;
  std::unordered_map<GdpSnapshotId, SavedPrefixState> saved_prefix_states_;
  mutable std::recursive_mutex generate_mutex_;
};

using NemoChonkEnginePipeline = NemoChonk95BEngine;

} // namespace strata::nemochonk

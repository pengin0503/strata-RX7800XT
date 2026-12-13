#pragma once
#ifndef STRATA_CORE_SOTA_RUNTIME_ORCHESTRATOR_HPP
#define STRATA_CORE_SOTA_RUNTIME_ORCHESTRATOR_HPP

// engine/include/strata/core/sota_runtime_orchestrator.hpp
// Unified host-only C++20 SOTA Runtime Orchestrator & zero-overhead hook facade
// covering Waves 1-6 (36 tracked modules).
// Hard invariants (fail-closed): STRATA_KV_FP8==0, STRATA_HC_Q8==0, 0-SSD PASS,
// GDN Linear-Only, default OFF.

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>

namespace strata::core {

inline constexpr const char* kEnvSotaAutopilot = "STRATA_SOTA_AUTOPILOT";
inline constexpr const char* kEnvSotaKvFp8Guard = "STRATA_KV_FP8";
inline constexpr const char* kEnvSotaHcQ8Guard = "STRATA_HC_Q8";
inline constexpr const char* kEnvSotaAllowSsdKvSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kEnvSotaGdnQuantUnsafe = "STRATA_GDN_QUANT_UNSAFE";
inline constexpr const char* kEnvSotaZeroSsdPass = "STRATA_ZERO_SSD_PASS";
inline constexpr const char* kEnvSotaGdnLinearOnly = "STRATA_GDN_LINEAR_ONLY";

inline constexpr std::uint64_t kSotaOrchMiB = 1024ULL * 1024ULL;
inline constexpr std::uint64_t kSotaOrchGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t kSotaRx7800XtSafeVramBytes = 14848ULL * kSotaOrchMiB;
inline constexpr std::uint64_t kSotaRtx3060SafeVramBytes = 11468ULL * kSotaOrchMiB;
inline constexpr std::uint64_t kSotaSafeMallPinCapBytes = sota_common::kRx7800XtMallSafePinBytes;
inline constexpr std::uint64_t kSotaDefaultPinnedDdr5Bytes = sota_common::kHostPinnedSafeCapBytes;
inline constexpr std::uint32_t kSotaRdna3WmmaRowThreshold = 16u;
inline constexpr std::uint32_t kSotaRx7800XtCuCount = sota_common::kRx7800XtComputeUnits;
inline constexpr std::uint32_t kSotaRtx3060SmCount = sota_common::kRtx3060SmCount;
inline constexpr std::uint32_t kSotaZen5DefaultCores = sota_common::kZen5PhysicalCores;
inline constexpr std::uint32_t kSotaParallelTreeVerifyMaxNodes = 64u;
inline constexpr std::uint32_t kSotaWave32LaneCount = sota_common::kRx7800XtWaveSize;

namespace sota_orch_detail {

inline bool is_env_char_or_unset(const char* name, char expected) noexcept {
  const char* v = opt::detail::read_env_cstr(name);
  return v == nullptr || v[0] == '\0' || (v[0] == expected && v[1] == '\0');
}

inline bool is_strictly_zero_or_unset(const char* name) noexcept {
  return is_env_char_or_unset(name, '0');
}

inline bool is_strictly_one_or_unset(const char* name) noexcept {
  return is_env_char_or_unset(name, '1');
}

inline bool resolve_module_flag(const char* name, bool autopilot_on) noexcept {
  const char* v = opt::detail::read_env_cstr(name);
  if (v != nullptr && v[1] == '\0') {
    if (v[0] == '1') return true;
    if (v[0] == '0') return false;
  }
  return autopilot_on;
}

inline bool env_zero_ssd_ok(bool request_ssd_spill = false) noexcept {
  return !request_ssd_spill &&
         is_strictly_zero_or_unset(kEnvSotaAllowSsdKvSpill) &&
         is_strictly_one_or_unset(kEnvSotaZeroSsdPass);
}

inline bool env_gdn_linear_ok(bool request_gdn_quant_or_evict = false) noexcept {
  return !request_gdn_quant_or_evict &&
         is_strictly_zero_or_unset(kEnvSotaGdnQuantUnsafe) &&
         is_strictly_one_or_unset(kEnvSotaGdnLinearOnly);
}

inline std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
  return sota_common::saturating_add_u64(a, b);
}

inline std::uint64_t sat_mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
  return sota_common::saturating_mul_u64(a, b);
}

inline double clamp_finite(double v, double lo, double hi, double fallback) noexcept {
  if (!std::isfinite(v)) return fallback;
  return std::clamp(sota_common::sanitize_finite_f64(v, fallback), lo, hi);
}

inline double compute_thermal_scale(double temp_c, double limit_c) noexcept {
  if (!std::isfinite(temp_c) || !std::isfinite(limit_c) || limit_c <= 0.0) return 1.0;
  const double ramp_start = limit_c - 6.0;
  if (temp_c <= ramp_start) return 1.0;
  const double ramp_end = limit_c + 4.0;
  if (temp_c >= ramp_end) return 0.5;
  return 1.0 - 0.5 * ((temp_c - ramp_start) / (ramp_end - ramp_start));
}

inline std::uint32_t compute_splitkv_partitions(std::uint32_t seq_len,
                                                std::uint32_t kv_heads,
                                                std::uint32_t compute_units) noexcept {
  if (seq_len < 1024u || compute_units == 0u) return 1u;
  const std::uint32_t safe_heads = (kv_heads == 0u) ? 1u : kv_heads;
  const std::uint32_t max_by_seq = std::max<std::uint32_t>(1u, seq_len / 256u);
  const std::uint32_t desired = 1u + (std::max<std::uint32_t>(1u, compute_units) - 1u) / safe_heads;
  return std::clamp<std::uint32_t>(desired, 1u, std::min<std::uint32_t>(max_by_seq, 32u));
}

inline void split_two_way_budget(std::uint64_t budget, std::uint64_t a_want, std::uint64_t b_want,
                                 std::uint64_t& a_out, std::uint64_t& b_out) noexcept {
  a_out = 0ULL;
  b_out = 0ULL;
  if (budget == 0ULL || (a_want == 0ULL && b_want == 0ULL)) return;
  if (a_want == 0ULL) { b_out = std::min(budget, b_want); return; }
  if (b_want == 0ULL) { a_out = std::min(budget, a_want); return; }
  if (sat_add_u64(a_want, b_want) <= budget) { a_out = a_want; b_out = b_want; return; }

  const double a_d = static_cast<double>(a_want);
  const double denom = a_d + static_cast<double>(b_want);
  const double frac_a = (denom > 0.0 && std::isfinite(denom)) ? std::clamp(a_d / denom, 0.0, 1.0) : 0.5;
  const double raw_a = std::floor(static_cast<double>(budget) * frac_a);
  std::uint64_t alloc_a = (!std::isfinite(raw_a) || raw_a <= 0.0)
                              ? 0ULL
                              : ((raw_a >= static_cast<double>(budget)) ? budget : static_cast<std::uint64_t>(raw_a));
  alloc_a = std::min(alloc_a, std::min(a_want, budget));
  std::uint64_t rem = budget - alloc_a;
  const std::uint64_t alloc_b = std::min(b_want, rem);
  rem -= alloc_b;
  if (rem > 0ULL && alloc_a < a_want) {
    alloc_a += std::min(rem, a_want - alloc_a);
  }
  a_out = alloc_a;
  b_out = alloc_b;
}

struct MallBudgetAllocation {
  std::uint64_t effective_cap_bytes = 0ULL;
  std::uint64_t moe_budget_bytes = 0ULL;
  std::uint64_t ple_allocated_bytes = 0ULL;
  std::uint64_t zen5_shadow_allocated_bytes = 0ULL;
  bool arbitrated = false;
};

inline MallBudgetAllocation arbitrate_mall_budget(std::uint64_t effective_cap,
                                                  std::uint64_t moe_want,
                                                  std::uint64_t ple_want,
                                                  std::uint64_t shadow_want) noexcept {
  MallBudgetAllocation alloc;
  alloc.effective_cap_bytes = std::min(effective_cap, kSotaSafeMallPinCapBytes);
  const std::uint64_t cap = alloc.effective_cap_bytes;
  const std::uint32_t active = static_cast<std::uint32_t>(moe_want > 0ULL) +
                               static_cast<std::uint32_t>(ple_want > 0ULL) +
                               static_cast<std::uint32_t>(shadow_want > 0ULL);
  if (cap == 0ULL || active == 0u) return alloc;

  alloc.arbitrated = (active > 1u);
  const std::uint64_t non_moe_want = sat_add_u64(ple_want, shadow_want);
  if (sat_add_u64(moe_want, non_moe_want) <= cap) {
    alloc.moe_budget_bytes = moe_want;
    alloc.ple_allocated_bytes = ple_want;
    alloc.zen5_shadow_allocated_bytes = shadow_want;
    return alloc;
  }
  if (moe_want == 0ULL) {
    split_two_way_budget(cap, ple_want, shadow_want, alloc.ple_allocated_bytes, alloc.zen5_shadow_allocated_bytes);
    return alloc;
  }
  if (non_moe_want == 0ULL) {
    alloc.moe_budget_bytes = std::min(cap, moe_want);
    return alloc;
  }
  const std::uint64_t moe_floor = std::min<std::uint64_t>(moe_want, cap / 2ULL);
  split_two_way_budget(cap - moe_floor, ple_want, shadow_want,
                       alloc.ple_allocated_bytes, alloc.zen5_shadow_allocated_bytes);
  alloc.moe_budget_bytes = std::min(moe_want, cap - (alloc.ple_allocated_bytes + alloc.zen5_shadow_allocated_bytes));
  return alloc;
}

}  // namespace sota_orch_detail

inline bool sota_autopilot_enabled() noexcept {
  return opt::env_flag_enabled(kEnvSotaAutopilot);
}

struct SotaOrchestratorFlags {
  bool autopilot = false;
  // Stage 1: Prefill
  bool chunked_prefill_sched = false;
  bool radix_prefix_cache = false;
  bool cacheblend_rag = false;
  // Stage 2: KV Residency & GDN Hybrid
  bool duo_turbo_quest = false;
  bool duo_attention = false;
  bool turboquant_kv = false;
  bool shadowkv_quest = false;
  bool paged_kv_manager = false;
  bool rope_aware_kv_quant = false;
  bool deepseek_nsa = false;
  bool gdn_hybrid_cache = false;
  // Stage 3: MoE Verify & RDNA3 MALL/WMMA
  bool mallpin_spec_moe = false;
  bool rdna3_wmma_planner = false;
  bool infinity_cache_tiler = false;
  bool pregated_moe_sched = false;
  bool wave32_dpp_reduce = false;
  // Stage 4: Speculative Decoding
  bool grammar_spec_tree = false;
  bool eagle3_dynamic_tree = false;
  bool lookahead_decoding = false;
  bool xgrammar_bitmask = false;
  bool entropy_adaptive_spec = false;
  // Stage 5: Hetero Dispatch & Split-KV
  bool hetero_zerobubble = false;
  bool flash_splitkv_planner = false;
  bool overlap_scheduler = false;
  bool thermal_sustain_gov = false;
  // Aux Sampler
  bool advanced_sampler = false;
  // Wave 5 (5)
  bool sink_softcap_attn = false;
  bool spec_cascade_router = false;
  bool incoherence_dequant = false;
  bool ple_mall_prefetch = false;
  bool spec_kv_cow_rollback = false;
  // Wave 6 (5)
  bool cascade_prefix_attn = false;
  bool snapkv_heavy_hitter = false;
  bool parallel_tree_verify = false;
  bool zen5_mall_shadow_cache = false;
  bool adaptive_softcap_kv = false;

  static constexpr std::uint32_t kWave56TrackedModules = 10u;
  static constexpr std::uint32_t kTrackedModules = 36u;

  static SotaOrchestratorFlags from_env() noexcept {
    SotaOrchestratorFlags f;
    f.autopilot = sota_autopilot_enabled();
    auto r = [ap = f.autopilot](const char* k) noexcept {
      return sota_orch_detail::resolve_module_flag(k, ap);
    };
    f.chunked_prefill_sched = r("STRATA_CHUNKED_PREFILL_SCHED");
    f.radix_prefix_cache = r("STRATA_RADIX_PREFIX_CACHE");
    f.cacheblend_rag = r("STRATA_CACHEBLEND_RAG");
    f.duo_turbo_quest = r("STRATA_DUO_TURBO_QUEST");
    f.duo_attention = r("STRATA_DUO_ATTENTION");
    f.turboquant_kv = r("STRATA_TURBOQUANT_KV");
    f.shadowkv_quest = r("STRATA_SHADOWKV_QUEST");
    f.paged_kv_manager = r("STRATA_PAGED_KV_MANAGER");
    f.rope_aware_kv_quant = r("STRATA_ROPE_AWARE_KV_QUANT");
    f.deepseek_nsa = r("STRATA_DEEPSEEK_NSA");
    f.gdn_hybrid_cache = r("STRATA_GDN_HYBRID_CACHE");
    f.mallpin_spec_moe = r("STRATA_MALLPIN_SPEC_MOE");
    f.rdna3_wmma_planner = r("STRATA_RDNA3_WMMA_PLANNER");
    f.infinity_cache_tiler = r("STRATA_INFINITY_CACHE_TILER");
    f.pregated_moe_sched = r("STRATA_PREGATED_MOE_SCHED");
    f.wave32_dpp_reduce = r("STRATA_WAVE32_DPP_REDUCE");
    f.grammar_spec_tree = r("STRATA_GRAMMAR_SPEC_TREE");
    f.eagle3_dynamic_tree = r("STRATA_EAGLE3_DYNAMIC_TREE");
    f.lookahead_decoding = r("STRATA_LOOKAHEAD_DECODING");
    f.xgrammar_bitmask = r("STRATA_XGRAMMAR_BITMASK");
    f.entropy_adaptive_spec = r("STRATA_ENTROPY_ADAPTIVE_SPEC");
    f.hetero_zerobubble = r("STRATA_HETERO_ZEROBUBBLE");
    f.flash_splitkv_planner = r("STRATA_FLASH_SPLITKV_PLANNER");
    f.overlap_scheduler = r("STRATA_OVERLAP_SCHEDULER");
    f.thermal_sustain_gov = r("STRATA_THERMAL_SUSTAIN_GOV");
    f.advanced_sampler = r("STRATA_ADV_SAMPLER");
    f.sink_softcap_attn = r("STRATA_SINK_SOFTCAP_ATTN");
    f.spec_cascade_router = r("STRATA_SPEC_CASCADE_ROUTER");
    f.incoherence_dequant = r("STRATA_INCOHERENCE_DEQUANT");
    f.ple_mall_prefetch = r("STRATA_PLE_MALL_PREFETCH");
    f.spec_kv_cow_rollback = r("STRATA_SPEC_KV_COW_ROLLBACK");
    f.cascade_prefix_attn = r("STRATA_CASCADE_PREFIX_ATTN");
    f.snapkv_heavy_hitter = r("STRATA_SNAPKV_HEAVY_HITTER");
    f.parallel_tree_verify = r("STRATA_PARALLEL_TREE_VERIFY");
    f.zen5_mall_shadow_cache = r("STRATA_ZEN5_MALL_SHADOW_CACHE");
    f.adaptive_softcap_kv = r("STRATA_ADAPTIVE_SOFTCAP_KV");
    return f;
  }

  std::uint32_t enabled_wave56_module_count() const noexcept {
    auto sum = [](auto... b) noexcept -> std::uint32_t { return (static_cast<std::uint32_t>(b) + ...); };
    return sum(sink_softcap_attn, spec_cascade_router, incoherence_dequant, ple_mall_prefetch,
               spec_kv_cow_rollback, cascade_prefix_attn, snapkv_heavy_hitter, parallel_tree_verify,
               zen5_mall_shadow_cache, adaptive_softcap_kv);
  }

  std::uint32_t enabled_module_count() const noexcept {
    auto sum = [](auto... b) noexcept -> std::uint32_t { return (static_cast<std::uint32_t>(b) + ...); };
    return sum(chunked_prefill_sched, radix_prefix_cache, cacheblend_rag, duo_turbo_quest,
               duo_attention, turboquant_kv, shadowkv_quest, paged_kv_manager, rope_aware_kv_quant,
               deepseek_nsa, gdn_hybrid_cache, mallpin_spec_moe, rdna3_wmma_planner,
               infinity_cache_tiler, pregated_moe_sched, wave32_dpp_reduce, grammar_spec_tree,
               eagle3_dynamic_tree, lookahead_decoding, xgrammar_bitmask, entropy_adaptive_spec,
               hetero_zerobubble, flash_splitkv_planner, overlap_scheduler, thermal_sustain_gov,
               advanced_sampler) +
           enabled_wave56_module_count();
  }

  bool any_prefill_active() const noexcept {
    return chunked_prefill_sched || radix_prefix_cache || cacheblend_rag || cascade_prefix_attn;
  }
  bool any_kv_residency_active() const noexcept {
    return duo_turbo_quest || duo_attention || turboquant_kv || shadowkv_quest ||
           paged_kv_manager || rope_aware_kv_quant || deepseek_nsa || gdn_hybrid_cache ||
           sink_softcap_attn || snapkv_heavy_hitter || adaptive_softcap_kv;
  }
  bool any_moe_verify_active() const noexcept {
    return mallpin_spec_moe || rdna3_wmma_planner || infinity_cache_tiler || pregated_moe_sched ||
           wave32_dpp_reduce || incoherence_dequant || ple_mall_prefetch || zen5_mall_shadow_cache;
  }
  bool any_speculative_active() const noexcept {
    return grammar_spec_tree || eagle3_dynamic_tree || lookahead_decoding || xgrammar_bitmask ||
           entropy_adaptive_spec || spec_cascade_router || spec_kv_cow_rollback || parallel_tree_verify;
  }
  bool any_hetero_dispatch_active() const noexcept {
    return hetero_zerobubble || flash_splitkv_planner || overlap_scheduler ||
           thermal_sustain_gov || zen5_mall_shadow_cache;
  }
  bool any_wave56_active() const noexcept { return enabled_wave56_module_count() > 0u; }
  bool any_active() const noexcept { return enabled_module_count() > 0u; }
};

enum class SotaInvariantBit : std::uint32_t {
  None = 0u,
  KvFp8Forbidden = 1u << 0,
  HcQ8Forbidden = 1u << 1,
  SsdSpillForbidden = 1u << 2,
  GdnLinearOnlyViolated = 1u << 3,
};

struct SotaHardInvariantReport {
  bool ok = true;
  bool kv_fp8_zero_ok = true;
  bool hc_q8_zero_ok = true;
  bool zero_ssd_pass_ok = true;
  bool gdn_linear_only_ok = true;
  std::uint32_t violation_mask = 0u;
  std::string diagnostic_summary;
};

struct SotaHardwareProfile {
  bool has_rx7800xt = true;
  bool has_rtx3060 = false;
  std::uint64_t rx7800xt_safe_vram_bytes = kSotaRx7800XtSafeVramBytes;
  std::uint64_t rtx3060_safe_vram_bytes = 0ULL;
  std::uint64_t rx7800xt_mall_pin_cap_bytes = kSotaSafeMallPinCapBytes;
  std::uint64_t pinned_ddr5_bytes = kSotaDefaultPinnedDdr5Bytes;
  std::uint32_t rx7800xt_cu_count = kSotaRx7800XtCuCount;
  std::uint32_t rtx3060_sm_count = 0u;
  std::uint32_t zen5_physical_cores = kSotaZen5DefaultCores;

  static constexpr SotaHardwareProfile rx7800xt_single_gpu() noexcept { return {}; }

  static constexpr SotaHardwareProfile rx7800xt_rtx3060_dual_gpu() noexcept {
    SotaHardwareProfile p{};
    p.has_rtx3060 = true;
    p.rtx3060_safe_vram_bytes = kSotaRtx3060SafeVramBytes;
    p.rtx3060_sm_count = kSotaRtx3060SmCount;
    return p;
  }
};

// Stage 1: Prefill
struct SotaPrefillStageRequest {
  std::uint32_t prompt_tokens = 0u;
  std::uint32_t radix_prefix_matched_tokens = 0u;
  std::uint32_t rag_chunk_count = 0u;
  std::uint32_t rag_reusable_tokens = 0u;
  std::uint32_t active_decode_requests = 0u;
  std::uint32_t max_chunk_budget_tokens = 512u;
  double rag_hkvd_recompute_ratio = 0.15;
  std::uint32_t cascade_shared_prefix_tokens = 0u;
  std::uint32_t cascade_batch_cohort_size = 1u;
  bool is_gdn_linear_layer = false;
};

struct SotaPrefillStageDecision {
  bool hook_applied = false;
  bool invariants_ok = true;
  bool use_radix_prefix_reuse = false;
  bool use_cacheblend_rag_fusion = false;
  bool use_chunked_prefill = false;
  bool interleave_decode_slices = false;
  std::uint32_t reused_prefix_tokens = 0u;
  std::uint32_t rag_recomputed_tokens = 0u;
  std::uint32_t effective_prefill_tokens = 0u;
  std::uint32_t chunk_size_tokens = 0u;
  std::uint32_t scheduled_chunks = 0u;
  bool use_cascade_prefix_attn = false;
  bool cascade_prefix_bypassed_gdn = false;
  std::uint32_t cascade_shared_prefix_tokens = 0u;
};

// Stage 2: KV Residency
struct SotaKvResidencyRequest {
  std::uint64_t context_tokens = 0ULL;
  std::uint32_t num_attention_layers = 24u;
  std::uint32_t num_gdn_linear_layers = 0u;
  std::uint32_t kv_heads = 8u;
  std::uint32_t head_dim = 128u;
  std::uint64_t rx7800xt_available_kv_bytes = 4ULL * kSotaOrchGiB;
  std::uint64_t rtx3060_available_kv_bytes = 6ULL * kSotaOrchGiB;
  std::uint64_t pinned_ddr5_available_bytes = 16ULL * kSotaOrchGiB;
  double retrieval_head_ratio = 0.25;
  bool request_ssd_spill = false;
  bool request_gdn_quant_or_evict = false;
  bool is_gdn_linear_layer = false;
  bool request_fp8_kv = false;
  float attn_logit_softcap = 0.0f;
  bool use_virtual_attn_sink = false;
  std::uint64_t snapkv_target_budget_tokens = 0ULL;
};

struct SotaKvResidencyDecision {
  bool hook_applied = false;
  bool invariants_ok = true;
  bool zero_ssd_pass_enforced = true;
  bool gdn_linear_only_enforced = true;
  bool use_duo_turbo_quest = false;
  bool use_dual_gpu_kv_tier = false;
  bool use_pinned_ddr5_tier = false;
  bool fits_without_ssd = true;
  std::uint32_t active_tier_count = 1u;
  std::uint64_t gdn_recurrent_state_bytes = 0ULL;
  std::uint64_t rx7800xt_hot_kv_bytes = 0ULL;
  std::uint64_t rtx3060_warm_kv_bytes = 0ULL;
  std::uint64_t pinned_ddr5_cold_kv_bytes = 0ULL;
  std::uint64_t ssd_spill_bytes = 0ULL;
  bool use_sink_softcap_attn = false;
  bool use_snapkv_heavy_hitter = false;
  bool use_adaptive_softcap_kv = false;
  bool snapkv_bypassed_gdn = false;
  bool adaptive_softcap_kv_bypassed_gdn = false;
  bool fp8_kv_rejected = false;
  std::uint64_t snapkv_retained_tokens = 0ULL;
};

// Stage 3: MoE Verify
enum class SotaWmmaDispatchMode : std::uint8_t {
  ScalarValu = 0,
  Rdna3WmmaWave32 = 1,
  AmpereMmaWarp32 = 2,
};

inline const char* sota_wmma_dispatch_mode_name(SotaWmmaDispatchMode m) noexcept {
  switch (m) {
    case SotaWmmaDispatchMode::ScalarValu: return "ScalarValu";
    case SotaWmmaDispatchMode::Rdna3WmmaWave32: return "Rdna3WmmaWave32";
    case SotaWmmaDispatchMode::AmpereMmaWarp32: return "AmpereMmaWarp32";
  }
  return "ScalarValu";
}

struct SotaMoeVerifyRequest {
  std::uint32_t verify_token_rows = 1u;
  std::uint32_t active_experts_per_token = 8u;
  std::uint32_t unique_experts_touched = 8u;
  std::uint64_t expert_weight_bytes = 6ULL * kSotaOrchMiB;
  std::uint64_t mall_pin_budget_bytes = kSotaSafeMallPinCapBytes;
  std::uint32_t cold_cpu_experts = 0u;
  std::uint64_t rtx3060_spill_budget_bytes = 256ULL * kSotaOrchMiB;
  bool fp16_or_bf16_weights = true;
  std::uint64_t ple_mall_requested_bytes = 0ULL;
  std::uint64_t zen5_shadow_mall_requested_bytes = 0ULL;
  bool request_fp8_dequant = false;
  std::uint32_t incoherence_weight_bits = 3u;
};

struct SotaMoeVerifyDecision {
  bool hook_applied = false;
  bool invariants_ok = true;
  bool use_mallpin_moe = false;
  bool use_rtx3060_cold_spill = false;
  SotaWmmaDispatchMode wmma_mode = SotaWmmaDispatchMode::ScalarValu;
  std::uint64_t mall_pinned_bytes = 0ULL;
  std::uint32_t mall_pinned_expert_count = 0u;
  std::uint32_t rtx3060_spilled_experts = 0u;
  std::uint32_t zen5_overlap_expert_cap = 0u;
  std::uint32_t zen5_threads_assigned = 0u;
  bool use_ple_mall_prefetch = false;
  bool use_zen5_mall_shadow_cache = false;
  bool use_incoherence_dequant = false;
  bool fp8_dequant_rejected = false;
  bool mall_budget_arbitrated = false;
  std::uint64_t ple_mall_allocated_bytes = 0ULL;
  std::uint64_t zen5_shadow_mall_allocated_bytes = 0ULL;
  std::uint64_t total_mall_allocated_bytes = 0ULL;
};

// Stage 4: Speculative Decoding
enum class SotaSpecStrategy : std::uint8_t {
  BaselineNone = 0,
  GrammarGuidedSpecTree = 1,
  Eagle3DynamicTree = 2,
  LookaheadNgram = 3,
  EntropyAdaptiveLinear = 4,
};

inline const char* sota_spec_strategy_name(SotaSpecStrategy s) noexcept {
  switch (s) {
    case SotaSpecStrategy::BaselineNone: return "BaselineNone";
    case SotaSpecStrategy::GrammarGuidedSpecTree: return "GrammarGuidedSpecTree";
    case SotaSpecStrategy::Eagle3DynamicTree: return "Eagle3DynamicTree";
    case SotaSpecStrategy::LookaheadNgram: return "LookaheadNgram";
    case SotaSpecStrategy::EntropyAdaptiveLinear: return "EntropyAdaptiveLinear";
  }
  return "BaselineNone";
}

enum class SotaSpecCascadeTier : std::uint8_t {
  Disabled = 0,
  Tier0ZeroCostNgram = 1,
  Tier1FastMtpEagle = 2,
  Tier2DirectAutoregressive = 3,
};

inline const char* sota_spec_cascade_tier_name(SotaSpecCascadeTier t) noexcept {
  switch (t) {
    case SotaSpecCascadeTier::Disabled: return "Disabled";
    case SotaSpecCascadeTier::Tier0ZeroCostNgram: return "Tier0ZeroCostNgram";
    case SotaSpecCascadeTier::Tier1FastMtpEagle: return "Tier1FastMtpEagle";
    case SotaSpecCascadeTier::Tier2DirectAutoregressive: return "Tier2DirectAutoregressive";
  }
  return "Disabled";
}

struct SotaSpeculativeRequest {
  double token_entropy_nats = 1.0;
  double recent_acceptance_rate = 0.65;
  bool grammar_constrained = false;
  bool has_eagle3_draft_head = false;
  bool has_lookahead_ngram_hit = false;
  std::uint32_t max_draft_depth = 8u;
  std::uint32_t max_tree_width = 16u;
  double cascade_expected_speedup = 1.25;
  std::uint32_t verify_tree_nodes = 0u;
};

struct SotaSpeculativeDecision {
  bool hook_applied = false;
  bool invariants_ok = true;
  SotaSpecStrategy strategy = SotaSpecStrategy::BaselineNone;
  std::uint32_t target_draft_depth = 0u;
  std::uint32_t target_tree_width = 0u;
  bool enable_jump_forward = false;
  bool enable_bitmask_pruning = false;
  bool use_spec_cascade_router = false;
  SotaSpecCascadeTier cascade_tier = SotaSpecCascadeTier::Disabled;
  bool use_spec_kv_cow_rollback = false;
  bool use_parallel_tree_verify = false;
  std::uint32_t parallel_verify_wave_lanes = 0u;
};

// Stage 5: Heterogeneous Dispatch
struct SotaHeteroDispatchRequest {
  std::uint64_t total_work_units = 0ULL;
  std::uint32_t kv_seq_len = 0u;
  std::uint32_t num_kv_heads = 8u;
  double rx7800xt_temp_c = 65.0;
  double rtx3060_temp_c = 60.0;
  double rx7800xt_thermal_limit_c = 88.0;
  double rtx3060_thermal_limit_c = 83.0;
  double rx7800xt_bw_gbs = 624.0;
  double rtx3060_bw_gbs = 360.0;
  double zen5_bw_gbs = 75.0;
};

struct SotaHeteroDispatchDecision {
  bool hook_applied = false;
  bool invariants_ok = true;
  bool thermal_throttle_active = false;
  bool overlap_host_device_launch = false;
  double rx7800xt_thermal_scale = 1.0;
  double rtx3060_thermal_scale = 1.0;
  std::uint64_t rx7800xt_work_units = 0ULL;
  std::uint64_t rtx3060_work_units = 0ULL;
  std::uint64_t zen5_work_units = 0ULL;
  std::uint32_t split_kv_partitions_rx7800xt = 1u;
  std::uint32_t split_kv_partitions_rtx3060 = 0u;
  bool use_zen5_mall_shadow_cache = false;
};

// Wave 5-6 Cross-Module Conflict Resolution
struct SotaWave56ArbitrationRequest {
  bool is_gdn_linear_layer = false;
  bool request_fp8_dequant = false;
  bool request_fp8_kv = false;
  bool request_ssd_spill = false;
  std::uint64_t mall_cap_override_bytes = kSotaSafeMallPinCapBytes;
  std::uint64_t moe_mall_requested_bytes = 0ULL;
  std::uint64_t ple_mall_requested_bytes = 0ULL;
  std::uint64_t zen5_shadow_mall_requested_bytes = 0ULL;
};

struct SotaWave56ConflictReport {
  bool invariants_ok = true;
  bool zero_ssd_pass_enforced = true;
  bool snapkv_bypassed_gdn = false;
  bool cascade_prefix_bypassed_gdn = false;
  bool adaptive_softcap_kv_bypassed_gdn = false;
  bool fp8_rejected_incoherence_dequant = false;
  bool fp8_rejected_adaptive_softcap_kv = false;
  bool mall_budget_arbitrated = false;
  std::uint64_t effective_mall_cap_bytes = 0ULL;
  std::uint64_t moe_mall_allocated_bytes = 0ULL;
  std::uint64_t ple_mall_allocated_bytes = 0ULL;
  std::uint64_t zen5_shadow_mall_allocated_bytes = 0ULL;
  std::uint64_t total_mall_allocated_bytes = 0ULL;
};

class SotaRuntimeOrchestrator {
 public:
  explicit SotaRuntimeOrchestrator(
      const SotaHardwareProfile& hw = SotaHardwareProfile::rx7800xt_single_gpu()) noexcept
      : hw_(hw) {
    refresh_from_env();
  }

  void refresh_from_env() noexcept {
    flags_ = SotaOrchestratorFlags::from_env();
    any_active_ = flags_.any_active();
  }

  bool any_hook_active() const noexcept { return any_active_; }
  const SotaOrchestratorFlags& flags() const noexcept { return flags_; }
  const SotaHardwareProfile& hardware() const noexcept { return hw_; }
  void set_hardware(const SotaHardwareProfile& hw) noexcept { hw_ = hw; }

  SotaHardInvariantReport verify_hard_invariants(
      bool request_ssd_spill = false,
      bool request_gdn_quant_or_evict = false) const {
    SotaHardInvariantReport rep;
    rep.kv_fp8_zero_ok = sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard);
    rep.hc_q8_zero_ok = sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaHcQ8Guard);
    rep.zero_ssd_pass_ok = sota_orch_detail::env_zero_ssd_ok(request_ssd_spill);
    rep.gdn_linear_only_ok = sota_orch_detail::env_gdn_linear_ok(request_gdn_quant_or_evict);

    if (!rep.kv_fp8_zero_ok) rep.violation_mask |= static_cast<std::uint32_t>(SotaInvariantBit::KvFp8Forbidden);
    if (!rep.hc_q8_zero_ok) rep.violation_mask |= static_cast<std::uint32_t>(SotaInvariantBit::HcQ8Forbidden);
    if (!rep.zero_ssd_pass_ok) rep.violation_mask |= static_cast<std::uint32_t>(SotaInvariantBit::SsdSpillForbidden);
    if (!rep.gdn_linear_only_ok) rep.violation_mask |= static_cast<std::uint32_t>(SotaInvariantBit::GdnLinearOnlyViolated);

    rep.ok = (rep.violation_mask == 0u);
    if (rep.ok) {
      rep.diagnostic_summary = "PASS(KV_FP8=0, HC_Q8=0, 0-SSD_PASS, GDN_LINEAR_ONLY)";
      return rep;
    }
    std::ostringstream oss;
    oss << "FAIL(";
    bool first = true;
    auto append = [&](const char* msg) {
      if (!first) oss << ", ";
      oss << msg;
      first = false;
    };
    if (!rep.kv_fp8_zero_ok) append("STRATA_KV_FP8!=0");
    if (!rep.hc_q8_zero_ok) append("STRATA_HC_Q8!=0");
    if (!rep.zero_ssd_pass_ok) append("0-SSD_PASS_VIOLATED");
    if (!rep.gdn_linear_only_ok) append("GDN_LINEAR_ONLY_VIOLATED");
    oss << ")";
    rep.diagnostic_summary = oss.str();
    return rep;
  }

  SotaWave56ConflictReport resolve_wave56_conflicts(
      const SotaWave56ArbitrationRequest& req) const noexcept {
    SotaWave56ConflictReport rep;
    const bool env_fp8_ok = sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard);
    rep.zero_ssd_pass_enforced = sota_orch_detail::env_zero_ssd_ok(req.request_ssd_spill);
    rep.fp8_rejected_incoherence_dequant =
        (req.request_fp8_dequant || !env_fp8_ok) && (flags_.incoherence_dequant || req.request_fp8_dequant);
    rep.fp8_rejected_adaptive_softcap_kv =
        (req.request_fp8_kv || !env_fp8_ok) && (flags_.adaptive_softcap_kv || req.request_fp8_kv);

    if (!fast_env_invariants_ok(req.request_ssd_spill, false) ||
        req.request_fp8_dequant || req.request_fp8_kv) {
      rep.invariants_ok = false;
      return rep;
    }

    if (req.is_gdn_linear_layer) {
      rep.snapkv_bypassed_gdn = flags_.snapkv_heavy_hitter;
      rep.cascade_prefix_bypassed_gdn = flags_.cascade_prefix_attn;
      rep.adaptive_softcap_kv_bypassed_gdn = flags_.adaptive_softcap_kv;
    }

    const std::uint64_t effective_cap = std::min(
        req.mall_cap_override_bytes,
        std::min(hw_.rx7800xt_mall_pin_cap_bytes, kSotaSafeMallPinCapBytes));
    const auto alloc = sota_orch_detail::arbitrate_mall_budget(
        effective_cap,
        (flags_.mallpin_spec_moe || flags_.infinity_cache_tiler) ? req.moe_mall_requested_bytes : 0ULL,
        flags_.ple_mall_prefetch ? req.ple_mall_requested_bytes : 0ULL,
        flags_.zen5_mall_shadow_cache ? req.zen5_shadow_mall_requested_bytes : 0ULL);
    rep.effective_mall_cap_bytes = alloc.effective_cap_bytes;
    rep.moe_mall_allocated_bytes = alloc.moe_budget_bytes;
    rep.ple_mall_allocated_bytes = alloc.ple_allocated_bytes;
    rep.zen5_shadow_mall_allocated_bytes = alloc.zen5_shadow_allocated_bytes;
    rep.total_mall_allocated_bytes =
        alloc.moe_budget_bytes + alloc.ple_allocated_bytes + alloc.zen5_shadow_allocated_bytes;
    rep.mall_budget_arbitrated = alloc.arbitrated;
    return rep;
  }

  SotaPrefillStageDecision plan_prefill_stage(const SotaPrefillStageRequest& req) const noexcept {
    SotaPrefillStageDecision out;
    out.effective_prefill_tokens = req.prompt_tokens;
    out.chunk_size_tokens = req.prompt_tokens;
    out.scheduled_chunks = (req.prompt_tokens > 0u) ? 1u : 0u;
    if (!any_active_ || !flags_.any_prefill_active()) return out;
    if (!fast_env_invariants_ok(false, false)) { out.invariants_ok = false; return out; }

    std::uint32_t remaining = req.prompt_tokens;
    if (flags_.radix_prefix_cache && req.radix_prefix_matched_tokens > 0u) {
      out.reused_prefix_tokens = std::min(remaining, req.radix_prefix_matched_tokens);
      remaining -= out.reused_prefix_tokens;
      out.use_radix_prefix_reuse = (out.reused_prefix_tokens > 0u);
    }
    if (flags_.cacheblend_rag && req.rag_chunk_count > 1u &&
        req.rag_reusable_tokens > 0u && remaining > 0u) {
      const std::uint32_t rag_cover = std::min(remaining, req.rag_reusable_tokens);
      const double ratio = sota_orch_detail::clamp_finite(req.rag_hkvd_recompute_ratio, 0.0, 1.0, 0.15);
      const auto recompute = static_cast<std::uint32_t>(std::ceil(static_cast<double>(rag_cover) * ratio));
      const std::uint32_t saved = (rag_cover > recompute) ? (rag_cover - recompute) : 0u;
      remaining -= saved;
      out.rag_recomputed_tokens = recompute;
      out.use_cacheblend_rag_fusion = (saved > 0u);
    }
    if (flags_.cascade_prefix_attn) {
      if (req.is_gdn_linear_layer) {
        out.cascade_prefix_bypassed_gdn = true;
      } else if (req.cascade_shared_prefix_tokens > 0u &&
                 req.cascade_batch_cohort_size > 1u && remaining > 0u) {
        out.cascade_shared_prefix_tokens = std::min(remaining, req.cascade_shared_prefix_tokens);
        out.use_cascade_prefix_attn = (out.cascade_shared_prefix_tokens > 0u);
      }
    }

    out.effective_prefill_tokens = remaining;
    const std::uint32_t budget = (req.max_chunk_budget_tokens == 0u) ? 512u : req.max_chunk_budget_tokens;
    if (flags_.chunked_prefill_sched && remaining > budget) {
      out.use_chunked_prefill = true;
      out.chunk_size_tokens = budget;
      out.scheduled_chunks = 1u + (remaining - 1u) / budget;
      out.interleave_decode_slices = (req.active_decode_requests > 0u);
    } else {
      out.chunk_size_tokens = remaining;
      out.scheduled_chunks = (remaining > 0u) ? 1u : 0u;
    }
    out.hook_applied = out.use_radix_prefix_reuse || out.use_cacheblend_rag_fusion ||
                       out.use_cascade_prefix_attn || out.use_chunked_prefill;
    return out;
  }

  SotaKvResidencyDecision plan_kv_residency_stage(const SotaKvResidencyRequest& req) const noexcept {
    SotaKvResidencyDecision out;
    if (req.request_fp8_kv || !sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard)) {
      out.invariants_ok = false;
      out.fp8_kv_rejected = true;
      return out;
    }
    if (!fast_env_invariants_ok(req.request_ssd_spill, req.request_gdn_quant_or_evict)) {
      out.invariants_ok = false;
      out.zero_ssd_pass_enforced = sota_orch_detail::env_zero_ssd_ok(req.request_ssd_spill);
      out.gdn_linear_only_enforced = sota_orch_detail::env_gdn_linear_ok(req.request_gdn_quant_or_evict);
      return out;
    }
    if (!any_active_ || !flags_.any_kv_residency_active()) return out;

    const bool pure_gdn_layer =
        req.is_gdn_linear_layer || (req.num_gdn_linear_layers > 0u && req.num_attention_layers == 0u);
    if (pure_gdn_layer || req.num_gdn_linear_layers > 0u) {
      out.snapkv_bypassed_gdn = flags_.snapkv_heavy_hitter;
      out.adaptive_softcap_kv_bypassed_gdn = flags_.adaptive_softcap_kv;
    }
    if (!pure_gdn_layer && req.num_attention_layers > 0u) {
      if (flags_.sink_softcap_attn &&
          (sota_common::sanitize_finite_f32(req.attn_logit_softcap) > 0.0f || req.use_virtual_attn_sink)) {
        out.use_sink_softcap_attn = true;
      }
      out.use_adaptive_softcap_kv = flags_.adaptive_softcap_kv;
      if (flags_.snapkv_heavy_hitter && req.context_tokens > 0ULL) {
        out.use_snapkv_heavy_hitter = true;
        out.snapkv_retained_tokens =
            (req.snapkv_target_budget_tokens > 0ULL)
                ? std::min(req.context_tokens, req.snapkv_target_budget_tokens)
                : req.context_tokens;
      }
    }

    if (req.num_gdn_linear_layers > 0u) {
      const std::uint64_t state_per_head =
          sota_orch_detail::sat_mul_u64(sota_orch_detail::sat_mul_u64(req.head_dim, req.head_dim), 4ULL);
      out.gdn_recurrent_state_bytes = sota_orch_detail::sat_mul_u64(
          sota_orch_detail::sat_mul_u64(state_per_head, req.kv_heads), req.num_gdn_linear_layers);
    }

    const std::uint64_t primary_cap = std::min(req.rx7800xt_available_kv_bytes, hw_.rx7800xt_safe_vram_bytes);
    const std::uint64_t primary_kv_room =
        (primary_cap > out.gdn_recurrent_state_bytes) ? (primary_cap - out.gdn_recurrent_state_bytes) : 0ULL;
    const double ret_ratio = sota_orch_detail::clamp_finite(req.retrieval_head_ratio, 0.05, 1.0, 0.25);
    const std::uint64_t q8_bytes_per_tok_head = sota_orch_detail::sat_mul_u64(2ULL, req.head_dim);
    const std::uint64_t turbo3_bytes_per_tok_head =
        std::max<std::uint64_t>(16ULL, (q8_bytes_per_tok_head * 7ULL) / 16ULL);
    const std::uint64_t effective_kv_tokens =
        (out.use_snapkv_heavy_hitter && req.snapkv_target_budget_tokens > 0ULL)
            ? out.snapkv_retained_tokens
            : req.context_tokens;
    const std::uint64_t tok_heads_layers = sota_orch_detail::sat_mul_u64(
        sota_orch_detail::sat_mul_u64(effective_kv_tokens, req.kv_heads),
        pure_gdn_layer ? 0u : req.num_attention_layers);

    const double ret_units_d = std::ceil(static_cast<double>(tok_heads_layers) * ret_ratio);
    const std::uint64_t retrieval_units =
        (!std::isfinite(ret_units_d) || ret_units_d >= static_cast<double>(tok_heads_layers))
            ? tok_heads_layers
            : static_cast<std::uint64_t>(std::max(0.0, ret_units_d));
    const std::uint64_t streaming_units =
        (tok_heads_layers > retrieval_units) ? (tok_heads_layers - retrieval_units) : 0ULL;
    const std::uint64_t total_kv_need = sota_orch_detail::sat_add_u64(
        sota_orch_detail::sat_mul_u64(retrieval_units, q8_bytes_per_tok_head),
        sota_orch_detail::sat_mul_u64(streaming_units, turbo3_bytes_per_tok_head));

    out.rx7800xt_hot_kv_bytes = std::min(total_kv_need, primary_kv_room);
    std::uint64_t overflow = total_kv_need - out.rx7800xt_hot_kv_bytes;

    if (overflow > 0ULL && hw_.has_rtx3060 && hw_.rtx3060_safe_vram_bytes > 0ULL) {
      out.rtx3060_warm_kv_bytes =
          std::min(overflow, std::min(req.rtx3060_available_kv_bytes, hw_.rtx3060_safe_vram_bytes));
      overflow -= out.rtx3060_warm_kv_bytes;
      out.use_dual_gpu_kv_tier = (out.rtx3060_warm_kv_bytes > 0ULL);
    }
    if (overflow > 0ULL) {
      out.pinned_ddr5_cold_kv_bytes =
          std::min(overflow, std::min(req.pinned_ddr5_available_bytes, hw_.pinned_ddr5_bytes));
      overflow -= out.pinned_ddr5_cold_kv_bytes;
      out.use_pinned_ddr5_tier = (out.pinned_ddr5_cold_kv_bytes > 0ULL);
    }

    out.ssd_spill_bytes = 0ULL;
    out.fits_without_ssd = (overflow == 0ULL);
    out.use_duo_turbo_quest =
        flags_.duo_turbo_quest || flags_.duo_attention || flags_.turboquant_kv || flags_.shadowkv_quest;
    out.active_tier_count =
        1u + static_cast<std::uint32_t>(out.use_dual_gpu_kv_tier) + static_cast<std::uint32_t>(out.use_pinned_ddr5_tier);
    out.hook_applied = true;
    return out;
  }

  SotaMoeVerifyDecision plan_moe_verify_stage(const SotaMoeVerifyRequest& req) const noexcept {
    SotaMoeVerifyDecision out;
    if (req.request_fp8_dequant || !sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard)) {
      out.invariants_ok = false;
      out.fp8_dequant_rejected = true;
      return out;
    }
    if (!any_active_ || !flags_.any_moe_verify_active()) return out;
    if (!fast_env_invariants_ok(false, false)) { out.invariants_ok = false; return out; }

    const std::uint64_t mall_cap =
        std::min(req.mall_pin_budget_bytes, std::min(hw_.rx7800xt_mall_pin_cap_bytes, kSotaSafeMallPinCapBytes));
    const bool moe_mall_on = flags_.mallpin_spec_moe || flags_.infinity_cache_tiler;
    const std::uint64_t moe_want =
        (moe_mall_on && req.expert_weight_bytes > 0ULL)
            ? sota_orch_detail::sat_mul_u64(req.unique_experts_touched, req.expert_weight_bytes)
            : 0ULL;
    const auto mall_alloc = sota_orch_detail::arbitrate_mall_budget(
        mall_cap, moe_want,
        flags_.ple_mall_prefetch ? req.ple_mall_requested_bytes : 0ULL,
        flags_.zen5_mall_shadow_cache ? req.zen5_shadow_mall_requested_bytes : 0ULL);

    out.ple_mall_allocated_bytes = mall_alloc.ple_allocated_bytes;
    out.use_ple_mall_prefetch = (out.ple_mall_allocated_bytes > 0ULL);
    out.zen5_shadow_mall_allocated_bytes = mall_alloc.zen5_shadow_allocated_bytes;
    out.use_zen5_mall_shadow_cache = (out.zen5_shadow_mall_allocated_bytes > 0ULL);
    out.mall_budget_arbitrated = mall_alloc.arbitrated;

    if (moe_mall_on && req.expert_weight_bytes > 0ULL && mall_alloc.moe_budget_bytes >= req.expert_weight_bytes) {
      const auto pinned = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(mall_alloc.moe_budget_bytes / req.expert_weight_bytes, req.unique_experts_touched));
      out.mall_pinned_expert_count = pinned;
      out.mall_pinned_bytes = sota_orch_detail::sat_mul_u64(pinned, req.expert_weight_bytes);
      out.use_mallpin_moe = (pinned > 0u);
    }
    out.total_mall_allocated_bytes =
        out.mall_pinned_bytes + out.ple_mall_allocated_bytes + out.zen5_shadow_mall_allocated_bytes;
    out.use_incoherence_dequant =
        flags_.incoherence_dequant && req.incoherence_weight_bits >= 2u && req.incoherence_weight_bits <= 4u;
    out.wmma_mode = (flags_.rdna3_wmma_planner && req.fp16_or_bf16_weights &&
                     req.verify_token_rows >= kSotaRdna3WmmaRowThreshold)
                        ? SotaWmmaDispatchMode::Rdna3WmmaWave32
                        : SotaWmmaDispatchMode::ScalarValu;

    std::uint32_t remaining_cold = req.cold_cpu_experts;
    if (remaining_cold > 0u && hw_.has_rtx3060 && req.expert_weight_bytes > 0ULL) {
      out.rtx3060_spilled_experts = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(req.rtx3060_spill_budget_bytes / req.expert_weight_bytes, remaining_cold));
      remaining_cold -= out.rtx3060_spilled_experts;
      out.use_rtx3060_cold_spill = (out.rtx3060_spilled_experts > 0u);
    }
    if (remaining_cold > 0u) {
      out.zen5_overlap_expert_cap =
          std::min(remaining_cold, (hw_.zen5_physical_cores == 0u) ? 1u : hw_.zen5_physical_cores);
      out.zen5_threads_assigned = out.zen5_overlap_expert_cap;
    }
    out.hook_applied = true;
    return out;
  }

  SotaSpeculativeDecision plan_speculative_stage(const SotaSpeculativeRequest& req) const noexcept {
    SotaSpeculativeDecision out;
    if (!any_active_ || !flags_.any_speculative_active()) return out;
    if (!fast_env_invariants_ok(false, false)) { out.invariants_ok = false; return out; }

    const double entropy = sota_orch_detail::clamp_finite(req.token_entropy_nats, 0.0, 12.0, 1.0);
    const double accept = sota_orch_detail::clamp_finite(req.recent_acceptance_rate, 0.0, 1.0, 0.5);
    const std::uint32_t max_depth = std::max<std::uint32_t>(1u, req.max_draft_depth);
    const std::uint32_t max_width = std::max<std::uint32_t>(1u, req.max_tree_width);

    double depth_scale = 0.5;
    if (entropy <= 0.5 && accept >= 0.70) {
      depth_scale = 1.0;
    } else if (entropy > 2.5 || accept < 0.20) {
      depth_scale = 0.25;
    } else {
      const double ent_factor = std::clamp(1.0 - (entropy - 0.5) / 2.5, 0.25, 1.0);
      depth_scale = std::clamp(0.5 * ent_factor + 0.5 * accept, 0.25, 1.0);
    }
    const auto depth = static_cast<std::uint32_t>(std::clamp<std::int64_t>(
        std::llround(static_cast<double>(max_depth) * depth_scale), 1LL, static_cast<std::int64_t>(max_depth)));

    if (req.grammar_constrained && (flags_.grammar_spec_tree || flags_.xgrammar_bitmask)) {
      out.strategy = SotaSpecStrategy::GrammarGuidedSpecTree;
      out.target_draft_depth = depth;
      out.target_tree_width = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(max_width, static_cast<std::uint64_t>(depth) * 2ULL));
      out.enable_jump_forward = true;
      out.enable_bitmask_pruning = true;
      out.hook_applied = true;
    } else if (req.has_eagle3_draft_head && flags_.eagle3_dynamic_tree) {
      out.strategy = SotaSpecStrategy::Eagle3DynamicTree;
      out.target_draft_depth = depth;
      const std::uint32_t min_width = std::min<std::uint32_t>(2u, max_width);
      out.target_tree_width = static_cast<std::uint32_t>(std::clamp<std::int64_t>(
          std::llround(static_cast<double>(max_width) * std::max(0.25, accept)),
          static_cast<std::int64_t>(min_width), static_cast<std::int64_t>(max_width)));
      out.hook_applied = true;
    } else if (req.has_lookahead_ngram_hit && flags_.lookahead_decoding) {
      out.strategy = SotaSpecStrategy::LookaheadNgram;
      out.target_draft_depth = depth;
      out.target_tree_width = std::min<std::uint32_t>(max_width, 4u);
      out.hook_applied = true;
    } else if (flags_.entropy_adaptive_spec) {
      out.strategy = SotaSpecStrategy::EntropyAdaptiveLinear;
      out.target_draft_depth = depth;
      out.target_tree_width = 1u;
      out.hook_applied = true;
    }

    if (flags_.spec_cascade_router) {
      out.use_spec_cascade_router = true;
      const double speedup = sota_orch_detail::clamp_finite(req.cascade_expected_speedup, 0.0, 16.0, 1.25);
      if (req.has_lookahead_ngram_hit) {
        out.cascade_tier = SotaSpecCascadeTier::Tier0ZeroCostNgram;
        if (out.strategy == SotaSpecStrategy::BaselineNone) {
          out.target_draft_depth = depth;
          out.target_tree_width = std::min<std::uint32_t>(max_width, 4u);
        }
      } else if (!req.grammar_constrained && speedup < 1.05) {
        out.cascade_tier = SotaSpecCascadeTier::Tier2DirectAutoregressive;
        if (out.strategy == SotaSpecStrategy::BaselineNone) {
          out.target_draft_depth = 0u;
          out.target_tree_width = 1u;
        }
      } else if (req.has_eagle3_draft_head || out.strategy != SotaSpecStrategy::BaselineNone) {
        out.cascade_tier = SotaSpecCascadeTier::Tier1FastMtpEagle;
        if (out.strategy == SotaSpecStrategy::BaselineNone) {
          out.target_draft_depth = depth;
          out.target_tree_width = std::min<std::uint32_t>(max_width, 2u);
        }
      } else {
        out.cascade_tier = SotaSpecCascadeTier::Tier2DirectAutoregressive;
      }
      out.hook_applied = true;
    }

    if (flags_.spec_kv_cow_rollback && (out.target_draft_depth > 0u || req.verify_tree_nodes > 0u)) {
      out.use_spec_kv_cow_rollback = true;
      out.hook_applied = true;
    }
    if (flags_.parallel_tree_verify &&
        ((out.target_tree_width > 1u && req.verify_tree_nodes == 0u) ||
         (req.verify_tree_nodes > 1u && req.verify_tree_nodes <= kSotaParallelTreeVerifyMaxNodes))) {
      out.use_parallel_tree_verify = true;
      out.parallel_verify_wave_lanes = kSotaWave32LaneCount;
      out.hook_applied = true;
    }
    return out;
  }

  SotaHeteroDispatchDecision plan_hetero_dispatch_stage(
      const SotaHeteroDispatchRequest& req) const noexcept {
    SotaHeteroDispatchDecision out;
    out.rx7800xt_work_units = req.total_work_units;
    if (!any_active_ || !flags_.any_hetero_dispatch_active()) return out;
    if (!fast_env_invariants_ok(false, false)) { out.invariants_ok = false; return out; }

    if (flags_.thermal_sustain_gov) {
      out.rx7800xt_thermal_scale =
          sota_orch_detail::compute_thermal_scale(req.rx7800xt_temp_c, req.rx7800xt_thermal_limit_c);
      if (hw_.has_rtx3060) {
        out.rtx3060_thermal_scale =
            sota_orch_detail::compute_thermal_scale(req.rtx3060_temp_c, req.rtx3060_thermal_limit_c);
      }
      out.thermal_throttle_active =
          (out.rx7800xt_thermal_scale < 0.999) || (hw_.has_rtx3060 && out.rtx3060_thermal_scale < 0.999);
    }

    if (flags_.hetero_zerobubble && req.total_work_units > 0ULL) {
      const double rx_bw =
          std::max(1.0, sota_orch_detail::clamp_finite(req.rx7800xt_bw_gbs, 1.0, 4096.0, 624.0)) *
          out.rx7800xt_thermal_scale;
      const double nv_bw =
          hw_.has_rtx3060
              ? (std::max(1.0, sota_orch_detail::clamp_finite(req.rtx3060_bw_gbs, 1.0, 4096.0, 360.0)) *
                 out.rtx3060_thermal_scale)
              : 0.0;
      const double cpu_bw =
          (req.total_work_units >= 16ULL)
              ? std::max(1.0, sota_orch_detail::clamp_finite(req.zen5_bw_gbs, 1.0, 512.0, 75.0))
              : 0.0;
      const double total_bw = rx_bw + nv_bw + cpu_bw;

      auto scale_work_u64 = [](std::uint64_t total, double frac) noexcept -> std::uint64_t {
        if (total == 0ULL || !std::isfinite(frac) || frac <= 0.0) return 0ULL;
        if (frac >= 1.0) return total;
        const double scaled = std::floor(static_cast<double>(total) * frac);
        if (!std::isfinite(scaled) || scaled <= 0.0) return 0ULL;
        return (scaled >= static_cast<double>(total)) ? total : static_cast<std::uint64_t>(scaled);
      };
      const std::uint64_t nv_units = (nv_bw > 0.0) ? scale_work_u64(req.total_work_units, nv_bw / total_bw) : 0ULL;
      const std::uint64_t rem_after_nv = req.total_work_units - nv_units;
      const std::uint64_t cpu_units =
          (cpu_bw > 0.0) ? std::min(rem_after_nv, scale_work_u64(req.total_work_units, cpu_bw / total_bw)) : 0ULL;
      out.rtx3060_work_units = nv_units;
      out.zen5_work_units = cpu_units;
      out.rx7800xt_work_units = rem_after_nv - cpu_units;
    }

    if (flags_.flash_splitkv_planner) {
      out.split_kv_partitions_rx7800xt =
          sota_orch_detail::compute_splitkv_partitions(req.kv_seq_len, req.num_kv_heads, hw_.rx7800xt_cu_count);
      if (hw_.has_rtx3060) {
        out.split_kv_partitions_rtx3060 =
            sota_orch_detail::compute_splitkv_partitions(req.kv_seq_len, req.num_kv_heads, hw_.rtx3060_sm_count);
      }
    }
    out.overlap_host_device_launch = flags_.overlap_scheduler;
    out.use_zen5_mall_shadow_cache = flags_.zen5_mall_shadow_cache;
    out.hook_applied = true;
    return out;
  }

  std::string format_runtime_telemetry_summary() const {
    const SotaHardInvariantReport inv = verify_hard_invariants();
    std::ostringstream oss;
    oss << "[SOTA-Orch] autopilot=" << (flags_.autopilot ? "ON" : "OFF")
        << " active=" << (any_active_ ? "YES" : "NO")
        << " modules=" << flags_.enabled_module_count() << "/" << SotaOrchestratorFlags::kTrackedModules
        << " wave56=" << flags_.enabled_wave56_module_count() << "/" << SotaOrchestratorFlags::kWave56TrackedModules
        << " hw=" << (hw_.has_rtx3060 ? "RX7800XT(gfx1101)+RTX3060(sm_86)" : "RX7800XT(gfx1101)")
        << "+Zen5(" << hw_.zen5_physical_cores << "c," << (hw_.pinned_ddr5_bytes / kSotaOrchGiB) << "GiB_DDR5)"
        << " mall_cap=" << (hw_.rx7800xt_mall_pin_cap_bytes / kSotaOrchMiB) << "MiB"
        << " stages=[prefill:" << (flags_.any_prefill_active() ? 1 : 0)
        << ",kv:" << (flags_.any_kv_residency_active() ? 1 : 0)
        << ",moe:" << (flags_.any_moe_verify_active() ? 1 : 0)
        << ",spec:" << (flags_.any_speculative_active() ? 1 : 0)
        << ",hetero:" << (flags_.any_hetero_dispatch_active() ? 1 : 0) << "]"
        << " invariants=" << inv.diagnostic_summary;
    return oss.str();
  }

 private:
  bool fast_env_invariants_ok(bool request_ssd_spill, bool request_gdn_quant_or_evict) const noexcept {
    return !sota_common::runtime_invariants_violated() &&
           sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard) &&
           sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaHcQ8Guard) &&
           sota_orch_detail::env_zero_ssd_ok(request_ssd_spill) &&
           sota_orch_detail::env_gdn_linear_ok(request_gdn_quant_or_evict);
  }

  SotaHardwareProfile hw_;
  SotaOrchestratorFlags flags_;
  bool any_active_ = false;
};

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#endif  // STRATA_CORE_SOTA_RUNTIME_ORCHESTRATOR_HPP

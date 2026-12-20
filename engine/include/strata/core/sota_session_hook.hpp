#pragma once
#ifndef STRATA_CORE_SOTA_SESSION_HOOK_HPP
#define STRATA_CORE_SOTA_SESSION_HOOK_HPP

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/sota_session_hook.hpp
// Zero-overhead SOTA session hook wrapping SotaRuntimeOrchestrator + SotaProfilePresets.
// Hard invariants (fail-closed): Default OFF, STRATA_KV_FP8==0, STRATA_HC_Q8==0,
// 0-SSD PASS, GDN Linear-Only, host-safe C++20.

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/sota_profile_presets.hpp"
#include "strata/core/sota_runtime_orchestrator.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <type_traits>

namespace strata::core {

struct SotaPrefillHintInput {
  std::uint32_t prompt_tokens = 0u;
  std::uint32_t radix_prefix_matched_tokens = 0u;
  std::uint32_t rag_chunk_count = 0u;
  std::uint32_t rag_reusable_tokens = 0u;
  std::uint32_t active_decode_requests = 0u;
  std::uint32_t max_chunk_budget_tokens = 512u;
  double rag_hkvd_recompute_ratio = 0.15;
};

struct SotaPrefillHint {
  bool active = false;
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
};

static_assert(std::is_trivially_copyable_v<SotaPrefillHint>,
              "SotaPrefillHint must remain a trivially copyable POD struct.");

struct SotaDecodeStepHintInput {
  std::uint64_t kv_context_tokens = 0ULL;
  std::uint32_t num_attention_layers = 24u;
  std::uint32_t num_gdn_linear_layers = 0u;
  std::uint32_t kv_heads = 8u;
  std::uint32_t head_dim = 128u;
  std::uint32_t verify_token_rows = 1u;
  std::uint32_t unique_experts_touched = 8u;
  std::uint64_t expert_weight_bytes = 6ULL * kSotaOrchMiB;
  std::uint64_t mall_pin_budget_bytes = kSotaSafeMallPinCapBytes;
  double token_entropy_nats = 1.0;
  double recent_acceptance_rate = 0.65;
  bool grammar_constrained = false;
  bool has_eagle3_draft_head = false;
  bool has_lookahead_ngram_hit = false;
  bool fp16_or_bf16_weights = true;
  std::uint32_t max_draft_depth = 8u;
  std::uint32_t max_tree_width = 16u;
  double primary_gpu_temp_c = 65.0;
  double secondary_gpu_temp_c = 60.0;
  double primary_thermal_limit_c = 88.0;
  double secondary_thermal_limit_c = 83.0;
  bool request_ssd_spill = false;
  bool request_gdn_quant_or_evict = false;
};

struct SotaDecodeStepHint {
  bool active = false;
  bool invariants_ok = true;
  bool zero_ssd_pass_enforced = true;
  bool gdn_linear_only_enforced = true;
  bool use_mallpin_moe = false;
  bool use_duo_turbo_quest = false;
  bool use_dual_gpu_kv_tier = false;
  bool use_pinned_ddr5_tier = false;
  bool overlap_host_device_launch = false;
  bool thermal_throttle_active = false;
  bool enable_jump_forward = false;
  bool enable_bitmask_pruning = false;
  SotaWmmaDispatchMode wmma_mode = SotaWmmaDispatchMode::ScalarValu;
  SotaSpecStrategy spec_strategy = SotaSpecStrategy::BaselineNone;
  std::uint32_t target_draft_depth = 0u;
  std::uint32_t target_tree_width = 0u;
  std::uint32_t split_kv_partitions = 1u;
  std::uint32_t mall_pinned_expert_count = 0u;
  std::uint64_t mall_pinned_bytes = 0ULL;
  double primary_thermal_scale = 1.0;
};

static_assert(std::is_trivially_copyable_v<SotaDecodeStepHint>,
              "SotaDecodeStepHint must remain a trivially copyable POD struct.");

struct SotaSessionEffectiveFlags {
  bool radix_prefix_cache = false;
  bool cacheblend_rag = false;
  bool chunked_prefill_sched = false;
  bool duo_turbo_quest = false;
  bool duo_attention = false;
  bool turboquant_kv = false;
  bool shadowkv_quest = false;
  bool paged_kv_manager = false;
  bool rope_aware_kv_quant = false;
  bool deepseek_nsa = false;
  bool gdn_hybrid_cache = false;
  bool mallpin_spec_moe = false;
  bool rdna3_wmma_planner = false;
  bool infinity_cache_tiler = false;
  bool pregated_moe_sched = false;
  bool wave32_dpp_reduce = false;
  bool grammar_spec_tree = false;
  bool eagle3_dynamic_tree = false;
  bool lookahead_decoding = false;
  bool xgrammar_bitmask = false;
  bool entropy_adaptive_spec = false;
  bool hetero_zerobubble = false;
  bool flash_splitkv_planner = false;
  bool overlap_scheduler = false;
  bool thermal_sustain_gov = false;
  bool advanced_sampler = false;
  bool mall_kv_lora_fuser = false;
  bool zen5_dualstream_iq = false;
  bool causal_radix_cacheblend = false;

  static SotaSessionEffectiveFlags merge(const SotaOrchestratorFlags& of,
                                         const SotaProfileModuleFlags& pm) noexcept {
    SotaSessionEffectiveFlags e;
    e.radix_prefix_cache = of.radix_prefix_cache || pm.radix_prefix_cache;
    e.cacheblend_rag = of.cacheblend_rag || pm.cacheblend_rag;
    e.chunked_prefill_sched = of.chunked_prefill_sched || pm.chunked_prefill_sched;
    e.duo_turbo_quest = of.duo_turbo_quest || pm.duo_turbo_quest;
    e.duo_attention = of.duo_attention || pm.duo_attention;
    e.turboquant_kv = of.turboquant_kv || pm.turboquant_kv;
    e.shadowkv_quest = of.shadowkv_quest || pm.shadowkv_quest;
    e.paged_kv_manager = of.paged_kv_manager || pm.paged_kv_manager;
    e.rope_aware_kv_quant = of.rope_aware_kv_quant || pm.rope_aware_kv_quant;
    e.deepseek_nsa = of.deepseek_nsa || pm.deepseek_nsa;
    e.gdn_hybrid_cache = of.gdn_hybrid_cache || pm.gdn_hybrid_compactor;
    e.mallpin_spec_moe = of.mallpin_spec_moe || pm.mallpin_spec_moe;
    e.rdna3_wmma_planner = of.rdna3_wmma_planner || pm.rdna3_wmma_planner;
    e.infinity_cache_tiler = of.infinity_cache_tiler || pm.infinity_cache_tiler;
    e.pregated_moe_sched = of.pregated_moe_sched || pm.pregated_moe_sched;
    e.wave32_dpp_reduce = of.wave32_dpp_reduce || pm.wave32_dpp_reduce;
    e.grammar_spec_tree = of.grammar_spec_tree || pm.grammar_spec_tree;
    e.eagle3_dynamic_tree = of.eagle3_dynamic_tree || pm.eagle3_dynamic_tree;
    e.lookahead_decoding = of.lookahead_decoding || pm.lookahead_decoding;
    e.xgrammar_bitmask = of.xgrammar_bitmask || pm.xgrammar_bitmask;
    e.entropy_adaptive_spec = of.entropy_adaptive_spec || pm.entropy_spec_depth;
    e.hetero_zerobubble = of.hetero_zerobubble || pm.hetero_zerobubble;
    e.flash_splitkv_planner = of.flash_splitkv_planner || pm.flash_splitkv_planner;
    e.overlap_scheduler = of.overlap_scheduler || pm.overlap_scheduler;
    e.thermal_sustain_gov = of.thermal_sustain_gov || pm.thermal_sustain_gov;
    e.advanced_sampler = of.advanced_sampler || pm.advanced_sampler;
    e.mall_kv_lora_fuser = pm.mall_kv_lora_fuser;
    e.zen5_dualstream_iq = pm.zen5_dualstream_iq;
    e.causal_radix_cacheblend = pm.causal_radix_cacheblend;
    return e;
  }

  constexpr std::uint32_t enabled_count() const noexcept {
    auto sum = [](auto... b) constexpr noexcept -> std::uint32_t {
      return (static_cast<std::uint32_t>(b) + ...);
    };
    return sum(radix_prefix_cache, cacheblend_rag, chunked_prefill_sched, duo_turbo_quest,
               duo_attention, turboquant_kv, shadowkv_quest, paged_kv_manager, rope_aware_kv_quant,
               deepseek_nsa, gdn_hybrid_cache, mallpin_spec_moe, rdna3_wmma_planner,
               infinity_cache_tiler, pregated_moe_sched, wave32_dpp_reduce, grammar_spec_tree,
               eagle3_dynamic_tree, lookahead_decoding, xgrammar_bitmask, entropy_adaptive_spec,
               hetero_zerobubble, flash_splitkv_planner, overlap_scheduler, thermal_sustain_gov,
               advanced_sampler, mall_kv_lora_fuser, zen5_dualstream_iq, causal_radix_cacheblend);
  }

  constexpr bool any_prefill_active() const noexcept {
    return radix_prefix_cache || cacheblend_rag || chunked_prefill_sched || causal_radix_cacheblend;
  }
  constexpr bool any_kv_active() const noexcept {
    return duo_turbo_quest || duo_attention || turboquant_kv || shadowkv_quest ||
           paged_kv_manager || rope_aware_kv_quant || deepseek_nsa || gdn_hybrid_cache;
  }
  constexpr bool any_moe_active() const noexcept {
    return mallpin_spec_moe || rdna3_wmma_planner || infinity_cache_tiler ||
           pregated_moe_sched || wave32_dpp_reduce || mall_kv_lora_fuser;
  }
  constexpr bool any_spec_active() const noexcept {
    return grammar_spec_tree || eagle3_dynamic_tree || lookahead_decoding ||
           xgrammar_bitmask || entropy_adaptive_spec;
  }
  constexpr bool any_hetero_active() const noexcept {
    return hetero_zerobubble || flash_splitkv_planner || overlap_scheduler || thermal_sustain_gov;
  }
};

class SotaSessionHook {
 public:
  explicit SotaSessionHook(bool has_secondary_gpu = false) noexcept
      : orch_(has_secondary_gpu ? SotaHardwareProfile::rx7800xt_rtx3060_dual_gpu()
                                : SotaHardwareProfile::rx7800xt_single_gpu()),
        has_secondary_gpu_(has_secondary_gpu) {
    refresh_from_env(has_secondary_gpu);
  }

  void refresh_from_env(bool has_secondary_gpu) noexcept {
    has_secondary_gpu_ = has_secondary_gpu;
    orch_.set_hardware(has_secondary_gpu ? SotaHardwareProfile::rx7800xt_rtx3060_dual_gpu()
                                         : SotaHardwareProfile::rx7800xt_single_gpu());
    orch_.refresh_from_env();

    const char* raw_profile = opt::detail::read_env_cstr("STRATA_SOTA_PROFILE");
    if (raw_profile == nullptr || raw_profile[0] == '\0') {
      profile_id_ = SotaProfileId::BaselineOff;
    } else {
      try {
        profile_id_ = parse_sota_profile_name(std::string_view(raw_profile));
      } catch (...) {
        profile_id_ = SotaProfileId::BaselineOff;
      }
    }
    profile_spec_ = get_sota_profile_spec(profile_id_);
    effective_flags_ = SotaSessionEffectiveFlags::merge(orch_.flags(), profile_spec_.modules);
    any_active_ = orch_.any_hook_active() || (profile_id_ != SotaProfileId::BaselineOff);
  }

  void refresh_from_env() noexcept { refresh_from_env(has_secondary_gpu_); }
  bool any_hook_active() const noexcept { return any_active_; }
  SotaProfileId active_profile_id() const noexcept { return profile_id_; }
  const SotaProfileSpec& active_profile_spec() const noexcept { return profile_spec_; }
  const SotaRuntimeOrchestrator& orchestrator() const noexcept { return orch_; }
  const SotaSessionEffectiveFlags& effective_flags() const noexcept { return effective_flags_; }
  bool has_secondary_gpu() const noexcept { return has_secondary_gpu_; }
  bool banner_logged() const noexcept { return logged_once_; }
  void reset_logged_state() noexcept { logged_once_ = false; }

  SotaHardInvariantReport verify_invariants(
      bool request_ssd_spill = false,
      bool request_gdn_quant_or_evict = false) const {
    return orch_.verify_hard_invariants(request_ssd_spill, request_gdn_quant_or_evict);
  }

  std::string format_banner_line(const char* tag) const {
    const char* safe_tag = (tag != nullptr && tag[0] != '\0') ? tag : "session";
    const SotaHardInvariantReport inv = orch_.verify_hard_invariants();
    const SotaProfileValidationResult prof_val = validate_profile_invariants(profile_spec_);
    std::ostringstream oss;
    oss << "[strata-sota] tag=" << safe_tag
        << " profile=" << sota_profile_name(profile_id_)
        << " autopilot=" << (orch_.flags().autopilot ? 1 : 0)
        << " modules=" << effective_flags_.enabled_count()
        << " hw=" << (has_secondary_gpu_ ? "RX7800XT(gfx1101)+RTX3060(sm_86)" : "RX7800XT(gfx1101)")
        << " dual_gpu_ready=" << ((!profile_spec_.requires_dual_gpu || has_secondary_gpu_) ? 1 : 0)
        << " invariants=" << ((inv.ok && prof_val.ok) ? inv.diagnostic_summary
                                                      : (!inv.ok ? inv.diagnostic_summary
                                                                 : "FAIL(PROFILE_INVARIANT)"));
    return oss.str();
  }

  bool refresh_and_log_once(const char* tag,
                            bool has_secondary_gpu = false,
                            std::FILE* out = stderr) noexcept {
    refresh_from_env(has_secondary_gpu);
    if (!any_hook_active() || logged_once_) return false;
    logged_once_ = true;

    std::FILE* stream = (out != nullptr) ? out : stderr;
    try {
      const std::string line = format_banner_line(tag);
      std::fprintf(stream, "%s\n", line.c_str());
      std::fflush(stream);
    } catch (...) {
      const std::string_view pname = sota_profile_name(profile_id_);
      std::fprintf(stream, "[strata-sota] tag=%s profile=%.*s status=active\n",
                   (tag != nullptr && tag[0] != '\0') ? tag : "session",
                   static_cast<int>(pname.size()), pname.data());
    }
    return true;
  }

  SotaPrefillHint on_prefill_hint(const SotaPrefillHintInput& in) const noexcept {
    SotaPrefillHint hint;
    hint.effective_prefill_tokens = in.prompt_tokens;
    hint.chunk_size_tokens = in.prompt_tokens;
    hint.scheduled_chunks = (in.prompt_tokens > 0u) ? 1u : 0u;
    if (!any_active_) return hint;
    if (!fast_invariants_ok(false, false)) { hint.invariants_ok = false; return hint; }
    if (!effective_flags_.any_prefill_active()) return hint;

    std::uint32_t remaining = in.prompt_tokens;
    if ((effective_flags_.radix_prefix_cache || effective_flags_.causal_radix_cacheblend) &&
        in.radix_prefix_matched_tokens > 0u) {
      hint.reused_prefix_tokens = (std::min)(remaining, in.radix_prefix_matched_tokens);
      remaining -= hint.reused_prefix_tokens;
      hint.use_radix_prefix_reuse = (hint.reused_prefix_tokens > 0u);
    }
    if ((effective_flags_.cacheblend_rag || effective_flags_.causal_radix_cacheblend) &&
        in.rag_chunk_count > 1u && in.rag_reusable_tokens > 0u && remaining > 0u) {
      const std::uint32_t rag_cover = (std::min)(remaining, in.rag_reusable_tokens);
      const double ratio = sota_orch_detail::clamp_finite(in.rag_hkvd_recompute_ratio, 0.0, 1.0, 0.15);
      const auto recompute = static_cast<std::uint32_t>(std::ceil(static_cast<double>(rag_cover) * ratio));
      const std::uint32_t saved = (rag_cover > recompute) ? (rag_cover - recompute) : 0u;
      remaining -= saved;
      hint.rag_recomputed_tokens = recompute;
      hint.use_cacheblend_rag_fusion = (saved > 0u);
    }

    hint.effective_prefill_tokens = remaining;
    const std::uint32_t budget = (in.max_chunk_budget_tokens == 0u) ? 512u : in.max_chunk_budget_tokens;
    if (effective_flags_.chunked_prefill_sched && remaining > budget) {
      hint.use_chunked_prefill = true;
      hint.chunk_size_tokens = budget;
      hint.scheduled_chunks = 1u + (remaining - 1u) / budget;
      hint.interleave_decode_slices = (in.active_decode_requests > 0u);
    } else {
      hint.chunk_size_tokens = remaining;
      hint.scheduled_chunks = (remaining > 0u) ? 1u : 0u;
    }
    hint.active = hint.use_radix_prefix_reuse || hint.use_cacheblend_rag_fusion || hint.use_chunked_prefill;
    return hint;
  }

  SotaPrefillHint on_prefill_hint(std::uint32_t prompt_tokens,
                                  std::uint32_t radix_prefix_matched_tokens = 0u,
                                  std::uint32_t active_decode_requests = 0u,
                                  std::uint32_t max_chunk_budget_tokens = 512u) const noexcept {
    SotaPrefillHintInput in;
    in.prompt_tokens = prompt_tokens;
    in.radix_prefix_matched_tokens = radix_prefix_matched_tokens;
    in.active_decode_requests = active_decode_requests;
    in.max_chunk_budget_tokens = max_chunk_budget_tokens;
    return on_prefill_hint(in);
  }

  SotaDecodeStepHint on_decode_step_hint(const SotaDecodeStepHintInput& in) const noexcept {
    SotaDecodeStepHint hint;
    if (!any_active_) return hint;
    if (!fast_invariants_ok(in.request_ssd_spill, in.request_gdn_quant_or_evict)) {
      hint.invariants_ok = false;
      hint.zero_ssd_pass_enforced = sota_orch_detail::env_zero_ssd_ok(in.request_ssd_spill);
      hint.gdn_linear_only_enforced = sota_orch_detail::env_gdn_linear_ok(in.request_gdn_quant_or_evict);
      return hint;
    }

    bool any_stage_applied = false;
    const SotaHardwareProfile& hw = orch_.hardware();

    if (effective_flags_.any_kv_active()) {
      hint.use_duo_turbo_quest = effective_flags_.duo_turbo_quest || effective_flags_.duo_attention ||
                                 effective_flags_.turboquant_kv || effective_flags_.shadowkv_quest;
      // K+V (2) * FP16/BF16 element size (2 bytes) = 4 bytes per (layer * kv_head * head_dim).
      const std::uint64_t kv_bytes_per_tok = sota_common::saturating_mul_u64(
          sota_common::saturating_mul_u64(in.num_attention_layers, in.kv_heads),
          sota_common::saturating_mul_u64(4ULL, in.head_dim));
      const std::uint64_t est_kv_bytes = sota_common::saturating_mul_u64(in.kv_context_tokens, kv_bytes_per_tok);
      const std::uint64_t primary_kv_budget = 4ULL * kSotaOrchGiB;

      if (est_kv_bytes > primary_kv_budget) {
        std::uint64_t overflow = est_kv_bytes - primary_kv_budget;
        if (hw.has_rtx3060 && hw.rtx3060_safe_vram_bytes > 0ULL) {
          hint.use_dual_gpu_kv_tier = true;
          const std::uint64_t sec_cap = (std::min<std::uint64_t>)(6ULL * kSotaOrchGiB, hw.rtx3060_safe_vram_bytes);
          overflow = (overflow > sec_cap) ? (overflow - sec_cap) : 0ULL;
        }
        if (overflow > 0ULL) hint.use_pinned_ddr5_tier = true;
      }
      any_stage_applied = true;
    }

    if (effective_flags_.any_moe_active()) {
      if (effective_flags_.mallpin_spec_moe || effective_flags_.infinity_cache_tiler ||
          effective_flags_.mall_kv_lora_fuser) {
        const std::uint64_t mall_cap =
            (std::min)(in.mall_pin_budget_bytes, (std::min)(hw.rx7800xt_mall_pin_cap_bytes, kSotaSafeMallPinCapBytes));
        if (in.expert_weight_bytes > 0ULL && mall_cap >= in.expert_weight_bytes) {
          const auto pinned = static_cast<std::uint32_t>(
              (std::min<std::uint64_t>)(mall_cap / in.expert_weight_bytes, in.unique_experts_touched));
          hint.mall_pinned_expert_count = pinned;
          hint.mall_pinned_bytes = sota_common::saturating_mul_u64(pinned, in.expert_weight_bytes);
          hint.use_mallpin_moe = (pinned > 0u);
        }
      }
      hint.wmma_mode = (effective_flags_.rdna3_wmma_planner && in.fp16_or_bf16_weights &&
                        in.verify_token_rows >= kSotaRdna3WmmaRowThreshold)
                           ? SotaWmmaDispatchMode::Rdna3WmmaWave32
                           : SotaWmmaDispatchMode::ScalarValu;
      any_stage_applied = true;
    }

    if (effective_flags_.any_spec_active()) {
      const double entropy = sota_orch_detail::clamp_finite(in.token_entropy_nats, 0.0, 12.0, 1.0);
      const double accept = sota_orch_detail::clamp_finite(in.recent_acceptance_rate, 0.0, 1.0, 0.5);
      const std::uint32_t max_depth = (std::max<std::uint32_t>)(1u, in.max_draft_depth);
      const std::uint32_t max_width = (std::max<std::uint32_t>)(1u, in.max_tree_width);

      double depth_scale = 0.5;
      if (entropy <= 0.5 && accept >= 0.70) {
        depth_scale = 1.0;
      } else if (entropy > 2.5 || accept < 0.20) {
        depth_scale = 0.25;
      } else {
        const double ent_factor = std::clamp(1.0 - (entropy - 0.5) / 2.5, 0.25, 1.0);
        depth_scale = std::clamp(0.5 * ent_factor + 0.5 * accept, 0.25, 1.0);
      }
      const auto depth = static_cast<std::uint32_t>(std::clamp<long long>(
          std::llround(static_cast<double>(max_depth) * depth_scale), 1LL, static_cast<long long>(max_depth)));

      if (in.grammar_constrained && (effective_flags_.grammar_spec_tree || effective_flags_.xgrammar_bitmask)) {
        hint.spec_strategy = SotaSpecStrategy::GrammarGuidedSpecTree;
        hint.target_draft_depth = depth;
        hint.target_tree_width = static_cast<std::uint32_t>(
            (std::min<std::uint64_t>)(max_width, static_cast<std::uint64_t>(depth) * 2ULL));
        hint.enable_jump_forward = true;
        hint.enable_bitmask_pruning = true;
        any_stage_applied = true;
      } else if (in.has_eagle3_draft_head && effective_flags_.eagle3_dynamic_tree) {
        hint.spec_strategy = SotaSpecStrategy::Eagle3DynamicTree;
        hint.target_draft_depth = depth;
        const std::uint32_t min_w = (std::min<std::uint32_t>)(2u, max_width);
        hint.target_tree_width = static_cast<std::uint32_t>(std::clamp<long long>(
            std::llround(static_cast<double>(max_width) * (std::max)(0.25, accept)),
            static_cast<long long>(min_w), static_cast<long long>(max_width)));
        any_stage_applied = true;
      } else if (in.has_lookahead_ngram_hit && effective_flags_.lookahead_decoding) {
        hint.spec_strategy = SotaSpecStrategy::LookaheadNgram;
        hint.target_draft_depth = depth;
        hint.target_tree_width = (std::min<std::uint32_t>)(max_width, 4u);
        any_stage_applied = true;
      } else if (effective_flags_.entropy_adaptive_spec) {
        hint.spec_strategy = SotaSpecStrategy::EntropyAdaptiveLinear;
        hint.target_draft_depth = depth;
        hint.target_tree_width = 1u;
        any_stage_applied = true;
      }
    }

    if (effective_flags_.any_hetero_active()) {
      if (effective_flags_.flash_splitkv_planner) {
        const auto seq_len = static_cast<std::uint32_t>(
            (std::min<std::uint64_t>)(in.kv_context_tokens, static_cast<std::uint64_t>(UINT32_MAX)));
        hint.split_kv_partitions =
            sota_orch_detail::compute_splitkv_partitions(seq_len, in.kv_heads, hw.rx7800xt_cu_count);
      }
      if (effective_flags_.thermal_sustain_gov) {
        hint.primary_thermal_scale =
            sota_orch_detail::compute_thermal_scale(in.primary_gpu_temp_c, in.primary_thermal_limit_c);
        const double secondary_scale =
            hw.has_rtx3060 ? sota_orch_detail::compute_thermal_scale(in.secondary_gpu_temp_c,
                                                                     in.secondary_thermal_limit_c)
                           : 1.0;
        hint.thermal_throttle_active = (hint.primary_thermal_scale < 0.999) || (secondary_scale < 0.999);
      }
      hint.overlap_host_device_launch = effective_flags_.overlap_scheduler;
      any_stage_applied = true;
    }

    hint.active = any_stage_applied;
    return hint;
  }

  SotaDecodeStepHint on_decode_step_hint(std::uint64_t kv_context_tokens,
                                         std::uint32_t verify_token_rows = 1u,
                                         double token_entropy_nats = 1.0,
                                         double recent_acceptance_rate = 0.65,
                                         bool grammar_constrained = false,
                                         double primary_gpu_temp_c = 65.0) const noexcept {
    SotaDecodeStepHintInput in;
    in.kv_context_tokens = kv_context_tokens;
    in.verify_token_rows = verify_token_rows;
    in.token_entropy_nats = token_entropy_nats;
    in.recent_acceptance_rate = recent_acceptance_rate;
    in.grammar_constrained = grammar_constrained;
    in.primary_gpu_temp_c = primary_gpu_temp_c;
    return on_decode_step_hint(in);
  }

 private:
  static bool fast_invariants_ok(bool request_ssd_spill, bool request_gdn_quant_or_evict) noexcept {
    return !sota_common::runtime_invariants_violated() &&
           sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard) &&
           sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaHcQ8Guard) &&
           sota_orch_detail::env_zero_ssd_ok(request_ssd_spill) &&
           sota_orch_detail::env_gdn_linear_ok(request_gdn_quant_or_evict);
  }

  SotaRuntimeOrchestrator orch_;
  SotaProfileId profile_id_ = SotaProfileId::BaselineOff;
  SotaProfileSpec profile_spec_{};
  SotaSessionEffectiveFlags effective_flags_{};
  bool has_secondary_gpu_ = false;
  bool any_active_ = false;
  bool logged_once_ = false;
};

namespace sota_session_hook_detail {
inline std::atomic<bool>& startup_banner_emitted_flag() noexcept {
  static std::atomic<bool> emitted{false};
  return emitted;
}
}  // namespace sota_session_hook_detail

inline bool sota_session_emit_startup_banner_if_active(
    const char* tag = "session",
    bool has_secondary_gpu = false,
    std::FILE* out = stderr) noexcept {
  auto& emitted = sota_session_hook_detail::startup_banner_emitted_flag();
  if (emitted.load(std::memory_order_acquire)) return false;
  SotaSessionHook hook(has_secondary_gpu);
  if (!hook.any_hook_active()) return false;
  bool expected = false;
  if (!emitted.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return false;
  if (!hook.refresh_and_log_once(tag, has_secondary_gpu, out)) {
    emitted.store(false, std::memory_order_release);
    return false;
  }
  return true;
}

inline void sota_session_reset_startup_banner_for_test() noexcept {
  sota_session_hook_detail::startup_banner_emitted_flag().store(false, std::memory_order_release);
}

}  // namespace strata::core

#endif  // STRATA_CORE_SOTA_SESSION_HOOK_HPP

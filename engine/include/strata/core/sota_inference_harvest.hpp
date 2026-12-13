#pragma once

#include <cstdint>

// Shared SOTA Foundation Primitives (Pack 27)
#include "sota_common_primitives.hpp"

// Wave 1 (Pack 19 — 7 SOTA Modules)
#include "advanced_sampler_pipeline.hpp"
#include "chunked_prefill_scheduler.hpp"
#include "eagle3_dynamic_tree.hpp"
#include "flash_splitkv_planner.hpp"
#include "pregated_moe_scheduler.hpp"
#include "radix_prefix_cache.hpp"
#include "turboquant_kv_codec.hpp"

// Wave 2 (Pack 20 — 8 SOTA Modules)
#include "cacheblend_rag_fuser.hpp"
#include "duo_attention_router.hpp"
#include "lookahead_ngram_pool.hpp"
#include "overlap_async_scheduler.hpp"
#include "paged_kv_block_manager.hpp"
#include "rope_aware_mla_quant.hpp"
#include "shadowkv_quest_selector.hpp"
#include "xgrammar_bitmask_fsm.hpp"

// Wave 3 (Pack 21 — 4 RDNA 3 Specialized Imports + 4 Novel Hybrids)
#include "deepseek_nsa_native_sparse.hpp"
#include "duo_turbo_quest_cascade.hpp"
#include "grammar_guided_spec_tree.hpp"
#include "hetero_zerobubble_balancer.hpp"
#include "infinity_cache_tiling_planner.hpp"
#include "mallpin_speculative_moe.hpp"
#include "rdna3_wmma_tile_planner.hpp"
#include "wave32_dpp_reduction_plan.hpp"

// Wave 4 (Pack 22 — 6 Novel Hybrids + 2 Runtime Wiring Bridges)
#include "causal_radix_cacheblend.hpp"
#include "entropy_adaptive_spec_depth.hpp"
#include "gdn_hybrid_state_compactor.hpp"
#include "mall_kv_lora_fuser.hpp"
#include "sota_profile_presets.hpp"
#include "sota_runtime_orchestrator.hpp"
#include "thermal_sustain_governor.hpp"
#include "zen5_dualstream_iq_planner.hpp"

// Wave 5 (Pack 23 — 3 SOTA Imports + 2 Novel Hybrids #11-#12 + Session Wiring Hook)
#include "incoherence_block_dequant_plan.hpp"
#include "ple_mall_joint_prefetch.hpp"
#include "sink_softcap_attention_planner.hpp"
#include "sota_session_hook.hpp"
#include "spec_kv_cow_rollback.hpp"
#include "speculative_cascade_router.hpp"

// Wave 6 (Pack 24 — 3 SOTA Imports + 2 Novel Hybrids #13-#14 + 3 Execution-Loop Hooks)
#include "adaptive_softcap_turbokv.hpp"
#include "cascade_shared_prefix_attention.hpp"
#include "parallel_tree_verify_planner.hpp"
#include "snapkv_heavy_hitter_planner.hpp"
#include "sota_expert_cache_hook.hpp"
#include "sota_mtp_hook.hpp"
#include "sota_verify_hook.hpp"
#include "zen5_mall_shadow_cache.hpp"

// Wave 7 (Pack 25 — 3 SOTA Imports + 2 Novel Hybrids #15-#16 + Prefill Wiring Hook)
#include "iteration_level_batch_scheduler.hpp"
#include "mall_cascade_snapkv_coplanner.hpp"
#include "retrieval_suffix_draft_pool.hpp"
#include "sota_prefill_hook.hpp"
#include "unified_max_flatgemm_planner.hpp"
#include "zerocopy_tree_shadow_verify.hpp"

// Wave 8 (Pack 26 — 5 100% Model-Agnostic Modules [3 SOTA + Novel #17-#18] + Universal Profile Bridge)
#include "adaptive_attention_autotuner.hpp"
#include "draftless_universal_spec_engine.hpp"
#include "hip_graph_bucket_planner.hpp"
#include "multiturn_ram_kv_vault.hpp"
#include "sota_universal_profile_bridge.hpp"
#include "zero_copy_pinned_streamer.hpp"

// Wave 9 (Pack 27 — 4 100% Model-Agnostic Modules [2 SOTA + Novel #19-#20])
#include "dynamic_rope_ntk_yarn_planner.hpp"
#include "paged_kv_defrag_compactor.hpp"
#include "pcie_dual_gpu_kv_pipeline_planner.hpp"
#include "wave32_warp_fused_norm_quant.hpp"

namespace strata::core {

// ============================================================================
// SOTA Inference Harvest Unified Opt-In Snapshot (Packs 19-27: 53 Modules +
// 9 Shared/Runtime Wiring Bridges = 62 Header-Only Subsystems)
//
// Aggregates dynamic runtime opt-in flags (all default OFF; never static-const
// cached) across all 53 SOTA/Novel optimization modules (44/53 = 83% 100%
// model-agnostic). Preserves RX 7800 XT (gfx1101) + RTX 3060 (sm_86) + Zen 5
// invariants: STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS, GDN Linear-Only.
// ============================================================================

struct SotaInferenceHarvestFlags {
  // Wave 1 (Pack 19)
  bool radix_prefix_cache = false;        // STRATA_RADIX_PREFIX_CACHE
  bool eagle3_dynamic_tree = false;       // STRATA_EAGLE3_DYNAMIC_TREE
  bool turboquant_kv = false;             // STRATA_TURBOQUANT_KV
  bool pregated_moe_sched = false;        // STRATA_PREGATED_MOE_SCHED
  bool chunked_prefill_sched = false;     // STRATA_CHUNKED_PREFILL_SCHED
  bool advanced_sampler = false;          // STRATA_ADV_SAMPLER
  bool flash_splitkv_planner = false;     // STRATA_FLASH_SPLITKV_PLANNER

  // Wave 2 (Pack 20)
  bool shadowkv_quest = false;            // STRATA_SHADOWKV_QUEST
  bool duo_attention = false;             // STRATA_DUO_ATTENTION
  bool cacheblend_rag = false;            // STRATA_CACHEBLEND_RAG
  bool xgrammar_bitmask = false;          // STRATA_XGRAMMAR_BITMASK
  bool overlap_scheduler = false;         // STRATA_OVERLAP_SCHEDULER
  bool paged_kv_manager = false;          // STRATA_PAGED_KV_MANAGER
  bool rope_aware_kv_quant = false;       // STRATA_ROPE_AWARE_KV_QUANT
  bool lookahead_decoding = false;        // STRATA_LOOKAHEAD_DECODING

  // Wave 3 (Pack 21)
  bool rdna3_wmma_planner = false;        // STRATA_RDNA3_WMMA_PLANNER
  bool infinity_cache_tiler = false;      // STRATA_INFINITY_CACHE_TILER
  bool wave32_dpp_reduce = false;         // STRATA_WAVE32_DPP_REDUCE
  bool deepseek_nsa = false;              // STRATA_DEEPSEEK_NSA
  bool mallpin_spec_moe = false;          // STRATA_MALLPIN_SPEC_MOE
  bool duo_turbo_quest = false;           // STRATA_DUO_TURBO_QUEST
  bool grammar_spec_tree = false;         // STRATA_GRAMMAR_SPEC_TREE
  bool hetero_zerobubble = false;         // STRATA_HETERO_ZEROBUBBLE

  // Wave 4 (Pack 22)
  bool entropy_spec_depth = false;        // STRATA_ENTROPY_SPEC_DEPTH
  bool zen5_dualstream_iq = false;        // STRATA_ZEN5_DUALSTREAM_IQ
  bool mall_kv_lora_fuser = false;        // STRATA_MALL_KV_LORA_FUSER
  bool gdn_hybrid_compactor = false;      // STRATA_GDN_HYBRID_COMPACTOR
  bool causal_radix_cacheblend = false;   // STRATA_CAUSAL_RADIX_CACHEBLEND
  bool thermal_sustain_gov = false;       // STRATA_THERMAL_SUSTAIN_GOV

  // Wave 5 (Pack 23)
  bool sink_softcap_attn = false;         // STRATA_SINK_SOFTCAP_ATTN
  bool spec_cascade_router = false;       // STRATA_SPEC_CASCADE_ROUTER
  bool incoherence_dequant = false;       // STRATA_INCOHERENCE_DEQUANT
  bool ple_mall_prefetch = false;         // STRATA_PLE_MALL_PREFETCH
  bool spec_kv_cow_rollback = false;      // STRATA_SPEC_KV_COW_ROLLBACK

  // Wave 6 (Pack 24)
  bool cascade_prefix_attn = false;       // STRATA_CASCADE_PREFIX_ATTN
  bool snapkv_heavy_hitter = false;       // STRATA_SNAPKV_HEAVY_HITTER
  bool parallel_tree_verify = false;      // STRATA_PARALLEL_TREE_VERIFY
  bool zen5_mall_shadow_cache = false;    // STRATA_ZEN5_MALL_SHADOW_CACHE
  bool adaptive_softcap_kv = false;       // STRATA_ADAPTIVE_SOFTCAP_KV

  // Wave 7 (Pack 25)
  bool retrieval_suffix_draft = false;    // STRATA_RETRIEVAL_SUFFIX_DRAFT
  bool iter_batch_sched = false;          // STRATA_ITER_BATCH_SCHED
  bool unified_max_flatgemm = false;      // STRATA_UNIFIED_MAX_FLATGEMM
  bool mall_cascade_snapkv = false;       // STRATA_MALL_CASCADE_SNAPKV
  bool zerocopy_tree_shadow = false;      // STRATA_ZEROCOPY_TREE_SHADOW

  // Wave 8 (Pack 26)
  bool hip_graph_bucket = false;          // STRATA_HIP_GRAPH_BUCKET
  bool zero_copy_pinned_stream = false;   // STRATA_ZERO_COPY_PINNED_STREAM
  bool multiturn_ram_kv_vault = false;    // STRATA_MULTITURN_RAM_KV_VAULT
  bool adaptive_attn_autotune = false;    // STRATA_ADAPTIVE_ATTN_AUTOTUNE
  bool draftless_universal_spec = false;  // STRATA_DRAFTLESS_UNIVERSAL_SPEC

  // Wave 9 (Pack 27 — 100% Model-Agnostic)
  bool paged_kv_defrag = false;           // STRATA_PAGED_KV_DEFRAG
  bool dynamic_rope_planner = false;      // STRATA_DYNAMIC_ROPE_PLANNER
  bool wave32_fused_norm_quant = false;   // STRATA_WAVE32_FUSED_NORM_QUANT
  bool dual_gpu_kv_pipeline = false;      // STRATA_DUAL_GPU_KV_PIPELINE

  static constexpr std::uint32_t kTotalModules = 53u;

  static SotaInferenceHarvestFlags from_env() noexcept {
    SotaInferenceHarvestFlags flags;
    // Wave 1
    flags.radix_prefix_cache = radix_prefix_cache_enabled();
    flags.eagle3_dynamic_tree = eagle3_dynamic_tree_enabled();
    flags.turboquant_kv = turboquant_kv_enabled();
    flags.pregated_moe_sched = pregated_moe_sched_enabled();
    flags.chunked_prefill_sched = chunked_prefill_sched_enabled();
    flags.advanced_sampler = advanced_sampler_enabled();
    flags.flash_splitkv_planner = flash_splitkv_planner_enabled();
    // Wave 2
    flags.shadowkv_quest = shadowkv_quest_enabled();
    flags.duo_attention = duo_attention_enabled();
    flags.cacheblend_rag = cacheblend_rag_enabled();
    flags.xgrammar_bitmask = xgrammar_bitmask_enabled();
    flags.overlap_scheduler = overlap_scheduler_enabled();
    flags.paged_kv_manager = paged_kv_manager_enabled();
    flags.rope_aware_kv_quant = rope_aware_kv_quant_enabled();
    flags.lookahead_decoding = lookahead_decoding_enabled();
    // Wave 3
    flags.rdna3_wmma_planner = rdna3_wmma_planner_enabled();
    flags.infinity_cache_tiler = infinity_cache_tiler_enabled();
    flags.wave32_dpp_reduce = wave32_dpp_reduce_enabled();
    flags.deepseek_nsa = deepseek_nsa_enabled();
    flags.mallpin_spec_moe = mallpin_spec_moe_enabled();
    flags.duo_turbo_quest = duo_turbo_quest_enabled();
    flags.grammar_spec_tree = grammar_spec_tree_enabled();
    flags.hetero_zerobubble = hetero_zerobubble_enabled();
    // Wave 4
    flags.entropy_spec_depth = entropy_spec_depth_enabled();
    flags.zen5_dualstream_iq = zen5_dualstream_iq_enabled();
    flags.mall_kv_lora_fuser = mall_kv_lora_fuser_enabled();
    flags.gdn_hybrid_compactor = gdn_hybrid_compactor_enabled();
    flags.causal_radix_cacheblend = causal_radix_cacheblend_enabled();
    flags.thermal_sustain_gov = thermal_sustain_gov_enabled();
    // Wave 5
    flags.sink_softcap_attn = sink_softcap_attn_enabled();
    flags.spec_cascade_router = spec_cascade_router_enabled();
    flags.incoherence_dequant = incoherence_dequant_enabled();
    flags.ple_mall_prefetch = ple_mall_prefetch_enabled();
    flags.spec_kv_cow_rollback = spec_kv_cow_rollback_enabled();
    // Wave 6
    flags.cascade_prefix_attn = cascade_prefix_attn_enabled();
    flags.snapkv_heavy_hitter = snapkv_heavy_hitter_enabled();
    flags.parallel_tree_verify = parallel_tree_verify_enabled();
    flags.zen5_mall_shadow_cache = zen5_mall_shadow_cache_enabled();
    flags.adaptive_softcap_kv = adaptive_softcap_kv_enabled();
    // Wave 7
    flags.retrieval_suffix_draft = retrieval_suffix_draft_enabled();
    flags.iter_batch_sched = iter_batch_sched_enabled();
    flags.unified_max_flatgemm = unified_max_flatgemm_enabled();
    flags.mall_cascade_snapkv = mall_cascade_snapkv_enabled();
    flags.zerocopy_tree_shadow = zerocopy_tree_shadow_enabled();
    // Wave 8
    flags.hip_graph_bucket = hip_graph_bucket_enabled();
    flags.zero_copy_pinned_stream = zero_copy_pinned_stream_enabled();
    flags.multiturn_ram_kv_vault = multiturn_ram_kv_vault_enabled();
    flags.adaptive_attn_autotune = adaptive_attn_autotune_enabled();
    flags.draftless_universal_spec = draftless_universal_spec_enabled();
    // Wave 9
    flags.paged_kv_defrag = paged_kv_defrag_enabled();
    flags.dynamic_rope_planner = dynamic_rope_planner_enabled();
    flags.wave32_fused_norm_quant = wave32_fused_norm_quant_enabled();
    flags.dual_gpu_kv_pipeline = dual_gpu_kv_pipeline_enabled();
    return flags;
  }

  std::uint32_t enabled_count() const noexcept {
    return static_cast<std::uint32_t>(radix_prefix_cache) +
           static_cast<std::uint32_t>(eagle3_dynamic_tree) +
           static_cast<std::uint32_t>(turboquant_kv) +
           static_cast<std::uint32_t>(pregated_moe_sched) +
           static_cast<std::uint32_t>(chunked_prefill_sched) +
           static_cast<std::uint32_t>(advanced_sampler) +
           static_cast<std::uint32_t>(flash_splitkv_planner) +
           static_cast<std::uint32_t>(shadowkv_quest) +
           static_cast<std::uint32_t>(duo_attention) +
           static_cast<std::uint32_t>(cacheblend_rag) +
           static_cast<std::uint32_t>(xgrammar_bitmask) +
           static_cast<std::uint32_t>(overlap_scheduler) +
           static_cast<std::uint32_t>(paged_kv_manager) +
           static_cast<std::uint32_t>(rope_aware_kv_quant) +
           static_cast<std::uint32_t>(lookahead_decoding) +
           static_cast<std::uint32_t>(rdna3_wmma_planner) +
           static_cast<std::uint32_t>(infinity_cache_tiler) +
           static_cast<std::uint32_t>(wave32_dpp_reduce) +
           static_cast<std::uint32_t>(deepseek_nsa) +
           static_cast<std::uint32_t>(mallpin_spec_moe) +
           static_cast<std::uint32_t>(duo_turbo_quest) +
           static_cast<std::uint32_t>(grammar_spec_tree) +
           static_cast<std::uint32_t>(hetero_zerobubble) +
           static_cast<std::uint32_t>(entropy_spec_depth) +
           static_cast<std::uint32_t>(zen5_dualstream_iq) +
           static_cast<std::uint32_t>(mall_kv_lora_fuser) +
           static_cast<std::uint32_t>(gdn_hybrid_compactor) +
           static_cast<std::uint32_t>(causal_radix_cacheblend) +
           static_cast<std::uint32_t>(thermal_sustain_gov) +
           static_cast<std::uint32_t>(sink_softcap_attn) +
           static_cast<std::uint32_t>(spec_cascade_router) +
           static_cast<std::uint32_t>(incoherence_dequant) +
           static_cast<std::uint32_t>(ple_mall_prefetch) +
           static_cast<std::uint32_t>(spec_kv_cow_rollback) +
           static_cast<std::uint32_t>(cascade_prefix_attn) +
           static_cast<std::uint32_t>(snapkv_heavy_hitter) +
           static_cast<std::uint32_t>(parallel_tree_verify) +
           static_cast<std::uint32_t>(zen5_mall_shadow_cache) +
           static_cast<std::uint32_t>(adaptive_softcap_kv) +
           static_cast<std::uint32_t>(retrieval_suffix_draft) +
           static_cast<std::uint32_t>(iter_batch_sched) +
           static_cast<std::uint32_t>(unified_max_flatgemm) +
           static_cast<std::uint32_t>(mall_cascade_snapkv) +
           static_cast<std::uint32_t>(zerocopy_tree_shadow) +
           static_cast<std::uint32_t>(hip_graph_bucket) +
           static_cast<std::uint32_t>(zero_copy_pinned_stream) +
           static_cast<std::uint32_t>(multiturn_ram_kv_vault) +
           static_cast<std::uint32_t>(adaptive_attn_autotune) +
           static_cast<std::uint32_t>(draftless_universal_spec) +
           static_cast<std::uint32_t>(paged_kv_defrag) +
           static_cast<std::uint32_t>(dynamic_rope_planner) +
           static_cast<std::uint32_t>(wave32_fused_norm_quant) +
           static_cast<std::uint32_t>(dual_gpu_kv_pipeline);
  }
};

}  // namespace strata::core

// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/mix/mix_pr27_sota_bridge.hpp
// Opt-in runtime bridge wiring PR #27 model-agnostic SOTA planner headers into strata-mix:
//   - STRATA_HIP_GRAPH_BUCKET=1       (hip_graph_bucket_planner.hpp)
//   - STRATA_ADV_SAMPLER=1            (advanced_sampler_pipeline.hpp)
//   - STRATA_DYNAMIC_ROPE_PLANNER=1   (dynamic_rope_ntk_yarn_planner.hpp)
//   - STRATA_THERMAL_SUSTAIN_GOV=1    (thermal_sustain_governor.hpp)
//   - STRATA_CHUNKED_PREFILL_SCHED=1  (chunked_prefill_scheduler.hpp)
//   - STRATA_INFINITY_CACHE_TILER=1   (infinity_cache_tiling_planner.hpp)
//   - STRATA_FLASH_SPLITKV_PLANNER=1  (flash_splitkv_planner.hpp)
//   - STRATA_WAVE32_DPP_REDUCE=1      (wave32_dpp_reduction_plan.hpp)
//   - STRATA_WAVE32_FUSED_NORM_QUANT=1(wave32_warp_fused_norm_quant.hpp)
//   - STRATA_XGRAMMAR_BITMASK=1       (xgrammar_bitmask_fsm.hpp)
//   - STRATA_GDN_HYBRID_COMPACTOR=1   (gdn_hybrid_state_compactor.hpp)
//   - STRATA_ZERO_COPY_PINNED_STREAM=1(zero_copy_pinned_streamer.hpp)
//   - STRATA_ZEN5_MALL_SHADOW_CACHE=1 (zen5_mall_shadow_cache.hpp)
//   - STRATA_SNAPKV_HEAVY_HITTER=1    (snapkv_heavy_hitter_planner.hpp)
// All flags default OFF and are dynamically evaluated; zero runtime overhead when OFF.

#pragma once

#include "strata/core/advanced_sampler_pipeline.hpp"
#include "strata/core/chunked_prefill_scheduler.hpp"
#include "strata/core/dynamic_rope_ntk_yarn_planner.hpp"
#include "strata/core/flash_splitkv_planner.hpp"
#include "strata/core/gdn_hybrid_state_compactor.hpp"
#include "strata/core/hip_graph_bucket_planner.hpp"
#include "strata/core/infinity_cache_tiling_planner.hpp"
#include "strata/core/snapkv_heavy_hitter_planner.hpp"
#include "strata/core/thermal_sustain_governor.hpp"
#include "strata/core/wave32_dpp_reduction_plan.hpp"
#include "strata/core/wave32_warp_fused_norm_quant.hpp"
#include "strata/core/xgrammar_bitmask_fsm.hpp"
#include "strata/core/zen5_mall_shadow_cache.hpp"
#include "strata/core/zero_copy_pinned_streamer.hpp"

#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>

namespace strata::mix {

struct Pr27SotaMixBridge {
    bool use_hip_graph_bucket = false;
    bool use_advanced_sampler = false;
    bool use_dynamic_rope_yarn = false;
    bool use_thermal_gov = false;
    bool use_chunked_prefill = false;
    bool use_infinity_cache_tiler = false;
    bool use_flash_splitkv = false;
    bool use_wave32_dpp_reduce = false;
    bool use_wave32_fused_norm_quant = false;
    bool use_xgrammar_bitmask = false;
    bool use_gdn_hybrid_compactor = false;
    bool use_zero_copy_pinned = false;
    bool use_zen5_mall_shadow = false;
    bool use_snapkv_heavy_hitter = false;

    strata::core::HipGraphBucketPlanner graph_bucket_planner;
    strata::core::AdvancedSamplerPipeline sampler_pipeline;
    strata::core::ThermalSustainGovernor thermal_gov;
    strata::core::DynamicRopePlanResult rope_plan{};

    void init(int max_ctx, size_t vocab_size) {
        use_hip_graph_bucket = strata::core::hip_graph_bucket_enabled();
        use_advanced_sampler = strata::core::advanced_sampler_enabled();
        use_dynamic_rope_yarn = strata::core::dynamic_rope_planner_enabled();
        use_thermal_gov = strata::core::thermal_sustain_gov_enabled();
        use_chunked_prefill = strata::core::chunked_prefill_sched_enabled();
        use_infinity_cache_tiler = strata::core::infinity_cache_tiler_enabled();
        use_flash_splitkv = strata::core::flash_splitkv_planner_enabled();
        use_wave32_dpp_reduce = strata::core::wave32_dpp_reduce_enabled();
        use_wave32_fused_norm_quant = strata::core::wave32_fused_norm_quant_enabled();
        use_xgrammar_bitmask = strata::core::xgrammar_bitmask_enabled();
        use_gdn_hybrid_compactor = strata::core::gdn_hybrid_compactor_enabled();
        use_zero_copy_pinned = strata::core::zero_copy_pinned_stream_enabled();
        use_zen5_mall_shadow = strata::core::zen5_mall_shadow_cache_enabled();
        use_snapkv_heavy_hitter = strata::core::snapkv_heavy_hitter_enabled();

        if (use_advanced_sampler && vocab_size > 0) {
            sampler_pipeline.reserve(vocab_size);
            std::fprintf(stderr, "[pr27-sota] AdvancedSamplerPipeline active (vocab=%zu)\n", vocab_size);
        }

        if (use_dynamic_rope_yarn && max_ctx > 0) {
            strata::core::DynamicRopePlanModelSpec m{};
            m.num_layers = 10u;
            m.num_kv_heads = 2u;
            m.head_dim = 256u;
            m.rotary_dim = 64u;
            m.original_ctx = 262144u;
            m.base_freq = 10000000.0;
            m.kv_format = strata::core::DynamicRopePlanKvFormat::Q8_0;

            strata::core::DynamicRopePlanScalingSpec s{};
            s.mode = strata::core::DynamicRopePlanMode::Yarn;
            s.target_ctx = static_cast<std::uint32_t>(max_ctx);

            strata::core::DynamicRopePlanBudgetSpec b{};
            b.hw_profile = strata::core::DynamicRopePlanHwProfile::Rx7800Xt16G;
            b.allow_ssd_spill = false;

            rope_plan = strata::core::dynamic_rope_plan_compute(m, s, b);
            std::fprintf(stderr,
                "[pr27-sota] DynamicRoPE/YaRN: target_ctx=%llu scale=%.3f attn_factor=%.4f status=%u\n",
                static_cast<unsigned long long>(rope_plan.requested_target_ctx), rope_plan.scale_factor,
                rope_plan.attn_factor, static_cast<unsigned>(rope_plan.status));
        }

        if (use_hip_graph_bucket) {
            const auto st = graph_bucket_planner.stats();
            std::fprintf(stderr,
                "[pr27-sota] HipGraphBucketPlanner active (max_entries=%zu, vram_budget=%llu B, ssd_spill=%llu B)\n",
                st.max_entries,
                static_cast<unsigned long long>(st.vram_budget_bytes),
                static_cast<unsigned long long>(st.ssd_spill_bytes));
        }

        if (use_thermal_gov) {
            const auto act = poll_thermal_once();
            std::fprintf(stderr,
                "[pr27-sota] ThermalSustainGovernor active (band=%u, governor_active=%d)\n",
                static_cast<unsigned>(act.system_band), act.governor_active ? 1 : 0);
        }

        if (use_chunked_prefill || use_infinity_cache_tiler || use_flash_splitkv ||
            use_wave32_dpp_reduce || use_wave32_fused_norm_quant || use_xgrammar_bitmask ||
            use_gdn_hybrid_compactor || use_zero_copy_pinned || use_zen5_mall_shadow ||
            use_snapkv_heavy_hitter) {
            std::fprintf(stderr,
                "[pr27-sota] Active planners: chunked=%d mall_tiler=%d splitkv=%d dpp_plan=%d norm_q=%d xgram=%d gdn_cmp=%d zc_pin=%d zen5_mall=%d snapkv=%d\n",
                use_chunked_prefill ? 1 : 0, use_infinity_cache_tiler ? 1 : 0,
                use_flash_splitkv ? 1 : 0, use_wave32_dpp_reduce ? 1 : 0,
                use_wave32_fused_norm_quant ? 1 : 0, use_xgrammar_bitmask ? 1 : 0,
                use_gdn_hybrid_compactor ? 1 : 0, use_zero_copy_pinned ? 1 : 0,
                use_zen5_mall_shadow ? 1 : 0, use_snapkv_heavy_hitter ? 1 : 0);
        }
    }

    strata::core::ThermalSustainAction poll_thermal_once() noexcept {
        strata::core::SystemThermalTelemetry tel{};
        double temp_c = 55.0;
        for (int hw = 0; hw < 8; ++hw) {
            std::string p = "/sys/class/hwmon/hwmon" + std::to_string(hw) + "/name";
            std::ifstream nf(p);
            std::string nm;
            if (nf && std::getline(nf, nm) && nm == "amdgpu") {
                std::ifstream tf("/sys/class/hwmon/hwmon" + std::to_string(hw) + "/temp1_input");
                long milli = 0;
                if (tf >> milli && milli > 0) {
                    temp_c = static_cast<double>(milli) / 1000.0;
                }
                break;
            }
        }
        tel.amd_gpu.edge_temp_c = temp_c;
        tel.amd_gpu.hotspot_temp_c = temp_c + 8.0;
        tel.amd_gpu.vram_temp_c = temp_c + 6.0;
        tel.amd_gpu.power_w = 180.0;
        tel.amd_gpu.fan_rpm_pct = 45.0;
        return thermal_gov.update(tel);
    }
};

}  // namespace strata::mix

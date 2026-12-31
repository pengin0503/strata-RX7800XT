"""C++20 integration test runner and source-hygiene guard for engine/src/nemochonk/."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NEMOCHONK_DIR = REPO_ROOT / "engine" / "src" / "nemochonk"

EXPECTED_HEADERS = (
    "nemochonk_config.hpp",
    "nemochonk_quant_codec.hpp",
    "nemochonk_dsa_kv.hpp",
    "nemochonk_moe_scheduler.hpp",
    "nemochonk_mtp_controller.hpp",
)

CPP_TEST_SOURCE = textwrap.dedent(
    r"""
    #include "engine/src/nemochonk/nemochonk_config.hpp"
    #if defined(__GNUC__) && !defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wunused-variable"
    #endif
    #include "engine/src/nemochonk/nemochonk_quant_codec.hpp"
    #if defined(__GNUC__) && !defined(__clang__)
    #pragma GCC diagnostic pop
    #endif
    #include "engine/src/nemochonk/nemochonk_dsa_kv.hpp"
    #include "engine/src/nemochonk/nemochonk_moe_scheduler.hpp"
    #include "engine/src/nemochonk/nemochonk_mtp_controller.hpp"
    // Public loader and codec headers must remain usable with only -I repository root.
    #include "engine/src/nemochonk/nemochonk_gguf_reader.hpp"
    #include "engine/src/nemochonk/nemochonk_safetensors_reader.hpp"
    #include "engine/src/nemochonk/nemochonk_builtin_mtp.hpp"
    #include "engine/src/nemochonk/nemochonk_mistral_params_loader.hpp"
    #include "engine/src/nemochonk/nemochonk_tekken_tokenizer.hpp"
    #include "engine/src/nemochonk/cpu/nemochonk_quant_engine_bridge.hpp"

    #include <cmath>
    #include <cstdint>
    #include <iostream>
    #include <limits>
    #include <set>
    #include <string>
    #include <vector>

    namespace {

    using namespace strata::nemochonk;

    int g_failures = 0;

    void check(bool cond, const char* expr, int line) {
      if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
      }
    }

    #define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

    void test_pattern_and_config() {
      std::vector<SublayerKind> kinds;
      const PatternSummary s = parse_hybrid_pattern(kHybridPattern, &kinds);
      CHECK(s.valid);
      CHECK(s.total == 72U);
      CHECK(s.gdp == 32U);
      CHECK(s.dsa == 8U);
      CHECK(s.moe == 28U);
      CHECK(s.dense == 4U);
      CHECK(kinds.size() == 72U);
      CHECK(kinds[0] == SublayerKind::GdpLinear);
      CHECK(kinds[1] == SublayerKind::DenseFfn);
      CHECK(kinds[5] == SublayerKind::DsaSparse);
      CHECK(kinds[6] == SublayerKind::MoeFfn);
      CHECK(kinds[71] == SublayerKind::DenseFfn);

      // Fixed GDP recurrent state size check.
      CHECK(kGdpStateBytesPerLayer == 811008ULL);
      CHECK(kGdpTotalStateBytes == 32ULL * 811008ULL);

      // Malformed patterns must be rejected.
      CHECK(!parse_hybrid_pattern("").valid);
      CHECK(!parse_hybrid_pattern("M-M-M*X").valid);

      std::string too_short(kHybridPattern.substr(0, kHybridPattern.size() - 1));
      CHECK(!parse_hybrid_pattern(too_short).valid);

      std::string too_long(kHybridPattern);
      too_long.push_back('M');
      CHECK(!parse_hybrid_pattern(too_long).valid);

      // Length 72 but wrong layer counts (swap one 'M' for '*').
      std::string wrong_counts(kHybridPattern);
      wrong_counts[0] = '*';
      const PatternSummary bad = parse_hybrid_pattern(wrong_counts);
      CHECK(bad.total == 72U);
      CHECK(bad.gdp == 31U);
      CHECK(bad.dsa == 9U);
      CHECK(!bad.valid);
    }

    void test_qscale_and_sampling_guards() {
      std::string reason;
      CHECK(validate_trunk_scale_mode(TrunkScaleMode::E4M3GridRoundOnly, &reason));
      CHECK(reason.empty());
      CHECK(validate_trunk_scale_mode(TrunkScaleMode::PreConvertedDirect, &reason));
      CHECK(!validate_trunk_scale_mode(TrunkScaleMode::InvalidMultiplyScale, &reason));
      CHECK(reason.find("qscale_weight") != std::string::npos);
      CHECK(reason.find("448") != std::string::npos);

      // Default sampling config should emit zero warnings.
      SamplingConfig good{};
      CHECK(audit_sampling_config(good).empty());

      // top_p < 1.0 warning.
      SamplingConfig bad_top_p = good;
      bad_top_p.top_p = 0.95f;
      auto w_top_p = audit_sampling_config(bad_top_p);
      CHECK(w_top_p.size() == 1U);
      CHECK(w_top_p[0].find("top_p < 1.0") != std::string::npos);

      // high effort + max_tokens < 4096 warning.
      SamplingConfig bad_high = good;
      bad_high.effort = ReasoningEffort::High;
      bad_high.max_tokens = 2048U;
      auto w_high = audit_sampling_config(bad_high);
      CHECK(w_high.size() == 1U);
      CHECK(w_high[0].find("max_tokens < 4096") != std::string::npos);

      // max effort + max_tokens < 4096 warning.
      SamplingConfig bad_max = good;
      bad_max.effort = ReasoningEffort::Max;
      bad_max.max_tokens = 1024U;
      CHECK(audit_sampling_config(bad_max).size() == 1U);

      // high effort + max_tokens >= 4096 is clean.
      SamplingConfig ok_high = good;
      ok_high.effort = ReasoningEffort::High;
      ok_high.max_tokens = 4096U;
      CHECK(audit_sampling_config(ok_high).empty());

      // Combined violations (top_p, effort+max_tokens, min_p).
      SamplingConfig all_bad{};
      all_bad.top_p = 0.9f;
      all_bad.effort = ReasoningEffort::High;
      all_bad.max_tokens = 1024U;
      all_bad.min_p = 0.5f;
      CHECK(audit_sampling_config(all_bad).size() == 3U);
    }

    void test_quant_codec_and_zero_ssd_plan() {
      QuantCodecRegistry reg;
      const auto names = reg.list_names();
      CHECK(names.size() >= 17U);
      CHECK(reg.find("BF16").has_value());
      CHECK(reg.find("MXFP4").has_value());
      CHECK(reg.find("Q4_K_M").has_value());
      CHECK(reg.find("IQ3_XS").has_value());
      CHECK(reg.find("IQ3_XXS").has_value());
      CHECK(reg.find("BlockGTQ_3_0b").has_value());
      CHECK(!reg.find("NonExistentCodec").has_value());

      // Reject malformed codec registrations.
      CHECK(!reg.register_codec({"", 32, 4000, 0, 64, true, true, true}));
      CHECK(!reg.register_codec({"BadBlock0", 0, 4000, 0, 64, true, true, true}));
      CHECK(!reg.register_codec({"BadBpw0", 32, 0, 0, 64, true, true, true}));

      // Register brand-new future codecs at runtime.
      const QuantFormatSpec ternary{
          "FutureTernary_1_58b", 128, 1580, 2, 64, true, true, true};
      const QuantFormatSpec iq3_ultra{
          "FutureIQ3_Ultra_2_9b", 256, 2900, 0, 64, true, true, true};
      CHECK(reg.register_codec(ternary));
      CHECK(reg.register_codec(iq3_ultra));
      auto got_t = reg.find("FutureTernary_1_58b");
      auto got_u = reg.find("FutureIQ3_Ultra_2_9b");
      CHECK(got_t.has_value() && got_t->bits_per_weight_x1000 == 1580U && got_t->block_size == 128U);
      CHECK(got_u.has_value() && got_u->bits_per_weight_x1000 == 2900U && got_u->block_size == 256U);

      // Exact packed_weight_bytes arithmetic & alignment.
      const auto mxfp4 = *reg.find("MXFP4");
      bool ovf = false;
      // 32 params -> 1 block -> 16B payload + 1B scale = 17B -> aligned to 64B.
      CHECK(packed_weight_bytes(32ULL, mxfp4, &ovf) == 64ULL);
      CHECK(!ovf);
      // 1024 params -> 32 blocks -> 512B payload + 32B scale = 544B -> aligned to 64B = 576B.
      CHECK(packed_weight_bytes(1024ULL, mxfp4, &ovf) == 576ULL);
      CHECK(!ovf);
      CHECK(packed_weight_bytes(0ULL, mxfp4, &ovf) == 0ULL);
      CHECK(!ovf);

      // Overflow detection in checked_mul_u64 and packed_weight_bytes.
      bool mul_ovf = false;
      const uint64_t big = std::numeric_limits<uint64_t>::max() / 2ULL + 10ULL;
      CHECK(checked_mul_u64(big, 4ULL, &mul_ovf) == std::numeric_limits<uint64_t>::max());
      CHECK(mul_ovf);

      bool pack_ovf = false;
      const auto bf16 = *reg.find("BF16");
      CHECK(packed_weight_bytes(std::numeric_limits<uint64_t>::max() / 2ULL, bf16, &pack_ovf) ==
            std::numeric_limits<uint64_t>::max());
      CHECK(pack_ovf);

      // 0-SSD feasible plan using newly registered FutureIQ3_Ultra_2_9b on RX 7800 XT 16GB + 32GB RAM.
      ResidencyBudget rx7800xt{};
      HeterogeneousQuantPlan pass_plan{};
      pass_plan.trunk_codec = "IQ3_XS";
      pass_plan.hot_expert_codec = "FutureIQ3_Ultra_2_9b";
      pass_plan.cold_expert_codec = "FutureIQ3_Ultra_2_9b";
      pass_plan.hot_experts_per_layer = 64U;
      pass_plan.context_tokens = 131072U;
      pass_plan.fp8_dsa_kv = true;

      const ZeroSsdPlanResult pass_res = evaluate_zero_ssd_plan(reg, pass_plan, rx7800xt);
      CHECK(pass_res.valid);
      CHECK(pass_res.fits_vram);
      CHECK(pass_res.fits_ram);
      CHECK(pass_res.zero_ssd_feasible);
      CHECK(pass_res.ssd_spill_bytes == 0ULL);
      CHECK(!pass_res.reasoning_quality_warning);
      CHECK(pass_res.dsa_kv_bytes == 131072ULL * 5120ULL);

      // Also verify 1M context 0-SSD feasibility with FutureTernary_1_58b.
      HeterogeneousQuantPlan pass_1m_plan{};
      pass_1m_plan.trunk_codec = "FutureIQ3_Ultra_2_9b";
      pass_1m_plan.hot_expert_codec = "FutureTernary_1_58b";
      pass_1m_plan.cold_expert_codec = "FutureTernary_1_58b";
      pass_1m_plan.hot_experts_per_layer = 16U;
      pass_1m_plan.context_tokens = kMaxPositionEmbeddings;
      pass_1m_plan.fp8_dsa_kv = true;
      const ZeroSsdPlanResult pass_1m_res = evaluate_zero_ssd_plan(reg, pass_1m_plan, rx7800xt);
      CHECK(pass_1m_res.valid);
      CHECK(pass_1m_res.zero_ssd_feasible);
      CHECK(pass_1m_res.dsa_kv_bytes == 5ULL * 1024ULL * 1024ULL * 1024ULL);

      // Infeasible 0-SSD plan (BF16 trunk + MXFP4 experts blows past 16GB VRAM & 32GB RAM).
      HeterogeneousQuantPlan fail_plan{};
      fail_plan.trunk_codec = "BF16";
      fail_plan.hot_expert_codec = "MXFP4";
      fail_plan.cold_expert_codec = "MXFP4";
      fail_plan.hot_experts_per_layer = 64U;
      fail_plan.context_tokens = 131072U;
      const ZeroSsdPlanResult fail_res = evaluate_zero_ssd_plan(reg, fail_plan, rx7800xt);
      CHECK(fail_res.valid);
      CHECK(!fail_res.fits_vram);
      CHECK(!fail_res.fits_ram);
      CHECK(!fail_res.zero_ssd_feasible);
      CHECK(fail_res.ssd_spill_bytes > 0ULL);

      // Reasoning quality warning triggers on IQ2_XXS.
      HeterogeneousQuantPlan warn_plan = pass_plan;
      warn_plan.cold_expert_codec = "IQ2_XXS";
      const ZeroSsdPlanResult warn_res = evaluate_zero_ssd_plan(reg, warn_plan, rx7800xt);
      CHECK(warn_res.valid);
      CHECK(warn_res.reasoning_quality_warning);

      // Validation error cases.
      HeterogeneousQuantPlan bad_hot = pass_plan;
      bad_hot.hot_experts_per_layer = 513U;
      CHECK(!evaluate_zero_ssd_plan(reg, bad_hot, rx7800xt).valid);

      HeterogeneousQuantPlan bad_ctx = pass_plan;
      bad_ctx.context_tokens = kMaxPositionEmbeddings + 1U;
      CHECK(!evaluate_zero_ssd_plan(reg, bad_ctx, rx7800xt).valid);

      HeterogeneousQuantPlan bad_codec = pass_plan;
      bad_codec.cold_expert_codec = "NoSuchQuant";
      CHECK(!evaluate_zero_ssd_plan(reg, bad_codec, rx7800xt).valid);
    }

    void test_dsa_kv_and_hybrid_checkpoint() {
      // Exact 5 KiB/token -> 5 GiB @ 1M tokens.
      CHECK(kDsaFp8KvBytesPerLayerPerToken == 640ULL);
      CHECK(kDsaFp8KvBytesPerToken == 5120ULL);

      DsaKvConfig cfg_1m{};
      cfg_1m.max_context_tokens = 1048576U;
      cfg_1m.page_size_tokens = 64U;
      cfg_1m.top_k = kDsaTopK;
      cfg_1m.fp8_cache = true;
      const DsaKvLayout lay_1m = compute_dsa_kv_layout(cfg_1m);
      CHECK(lay_1m.valid);
      CHECK(lay_1m.num_pages == 16384U);
      CHECK(lay_1m.bytes_per_page_all_layers == 64ULL * 5120ULL);
      CHECK(lay_1m.total_bytes == 5ULL * 1024ULL * 1024ULL * 1024ULL);

      // FP16 cache doubles footprint to exact 10 GiB @ 1M.
      DsaKvConfig cfg_fp16 = cfg_1m;
      cfg_fp16.fp8_cache = false;
      const DsaKvLayout lay_fp16 = compute_dsa_kv_layout(cfg_fp16);
      CHECK(lay_fp16.valid);
      CHECK(lay_fp16.total_bytes == 10ULL * 1024ULL * 1024ULL * 1024ULL);

      // Non-multiple page rounding & invalid config rejection.
      DsaKvConfig cfg_rem{65U, 64U, 2048U, true};
      CHECK(compute_dsa_kv_layout(cfg_rem).num_pages == 2U);
      CHECK(!compute_dsa_kv_layout({0U, 64U, 2048U, true}).valid);
      CHECK(!compute_dsa_kv_layout({128U, 0U, 2048U, true}).valid);
      CHECK(!compute_dsa_kv_layout({1048577U, 64U, 2048U, true}).valid);
      CHECK(!compute_dsa_kv_layout({128U, 64U, 0U, true}).valid);

      // Top-2048 selection on 5000 tokens with NaN / +/-Inf scores.
      std::vector<float> scores(5000U);
      for (uint32_t i = 0; i < 5000U; ++i) {
        scores[i] = static_cast<float>(i) * 0.001f;
      }
      const float qnan = std::numeric_limits<float>::quiet_NaN();
      const float pinf = std::numeric_limits<float>::infinity();
      const float ninf = -std::numeric_limits<float>::infinity();
      scores[4999] = qnan;
      scores[4998] = pinf;
      scores[4997] = ninf;
      scores[12] = 100.0f;   // Boosted low index must be selected.
      scores[345] = 99.5f;   // Boosted low index must be selected.

      const auto selected = select_dsa_topk_positions(scores, kDsaTopK);
      CHECK(selected.size() == 2048U);
      for (size_t i = 1; i < selected.size(); ++i) {
        CHECK(selected[i - 1] < selected[i]);
      }
      std::set<uint32_t> sel_set(selected.begin(), selected.end());
      CHECK(sel_set.count(12U) == 1U);
      CHECK(sel_set.count(345U) == 1U);
      CHECK(sel_set.count(4996U) == 1U);
      CHECK(sel_set.count(4999U) == 0U);
      CHECK(sel_set.count(4998U) == 0U);
      CHECK(sel_set.count(4997U) == 0U);

      // Short sequence returns all positions; empty returns empty.
      const auto short_sel = select_dsa_topk_positions(std::vector<float>(10U, 1.0f), 2048U);
      CHECK(short_sel.size() == 10U && short_sel.front() == 0U && short_sel.back() == 9U);
      CHECK(select_dsa_topk_positions({}, 2048U).empty());

      // HybridStateCheckpoint MTP speculative rollback exactness.
      HybridStateCheckpoint ckpt(1024U);
      CHECK(ckpt.advance_commit(100U));
      CHECK(ckpt.seq_len() == 100U && ckpt.state_epoch() == 100ULL);

      // Partial accept: draft 3, accept 1 -> rollback 2.
      CHECK(ckpt.begin_speculative_verify(3U));
      CHECK(ckpt.seq_len() == 103U && ckpt.state_epoch() == 103ULL);
      uint32_t rolled_back = 999U;
      CHECK(ckpt.finalize_speculative_verify(1U, &rolled_back));
      CHECK(rolled_back == 2U);
      CHECK(ckpt.seq_len() == 101U && ckpt.state_epoch() == 101ULL);

      // Full reject: draft 3, accept 0 -> exact restore to 101.
      CHECK(ckpt.begin_speculative_verify(3U));
      CHECK(ckpt.finalize_speculative_verify(0U, &rolled_back));
      CHECK(rolled_back == 3U);
      CHECK(ckpt.seq_len() == 101U && ckpt.state_epoch() == 101ULL);

      // Full accept: draft 2, accept 2 -> rollback 0.
      CHECK(ckpt.begin_speculative_verify(2U));
      CHECK(ckpt.finalize_speculative_verify(2U, &rolled_back));
      CHECK(rolled_back == 0U);
      CHECK(ckpt.seq_len() == 103U && ckpt.state_epoch() == 103ULL);

      // Invalid transitions rejected.
      CHECK(!ckpt.begin_speculative_verify(0U));
      CHECK(!ckpt.begin_speculative_verify(4U));
      CHECK(!ckpt.finalize_speculative_verify(0U));
      CHECK(ckpt.begin_speculative_verify(2U));
      CHECK(!ckpt.finalize_speculative_verify(3U));
      CHECK(ckpt.finalize_speculative_verify(1U));
      CHECK(!ckpt.advance_commit(2000U));
    }

    void test_moe_router_cache_and_indices() {
      // 512-expert Top-10 NORMALIZED_SIGMOID router: weight sum == 3.16.
      std::vector<float> logits(kMoeNumRoutedExperts, -2.0f);
      std::vector<float> bias(kMoeNumRoutedExperts, 0.0f);
      for (uint32_t i = 0; i < 15U; ++i) {
        logits[i * 17U] = 1.0f + static_cast<float>(i) * 0.25f;
      }

      const auto picks = route_512_top10_normalized_sigmoid(logits.data(), bias.data());
      float sum_w = 0.0f;
      std::set<uint16_t> seen;
      for (const auto& p : picks) {
        CHECK(p.expert_id < kMoeNumRoutedExperts);
        CHECK(std::isfinite(p.weight) && p.weight > 0.0f);
        sum_w += p.weight;
        seen.insert(p.expert_id);
      }
      CHECK(seen.size() == kMoeTopK);
      CHECK(std::fabs(sum_w - kMoeRoutedScale) < 1e-4f);

      // Load-balancing bias pushes low-logit expert 500 into Top-10 while keeping weight sum == 3.16.
      logits[500] = -1.0f;
      bias[500] = 5.0f;
      const auto biased_picks = route_512_top10_normalized_sigmoid(logits.data(), bias.data());
      bool found_500 = false;
      float biased_sum = 0.0f;
      for (const auto& p : biased_picks) {
        if (p.expert_id == 500U) found_500 = true;
        biased_sum += p.weight;
      }
      CHECK(found_500);
      CHECK(std::fabs(biased_sum - kMoeRoutedScale) < 1e-4f);

      // NaN / Inf safety in logits and bias.
      std::vector<float> nan_logits(kMoeNumRoutedExperts, 0.5f);
      std::vector<float> nan_bias(kMoeNumRoutedExperts, 0.0f);
      nan_logits[0] = std::numeric_limits<float>::quiet_NaN();
      nan_logits[1] = std::numeric_limits<float>::infinity();
      nan_logits[2] = -std::numeric_limits<float>::infinity();
      nan_bias[3] = std::numeric_limits<float>::quiet_NaN();
      const auto safe_picks = route_512_top10_normalized_sigmoid(nan_logits.data(), nan_bias.data());
      float safe_sum = 0.0f;
      for (const auto& p : safe_picks) {
        CHECK(std::isfinite(p.weight));
        CHECK(p.expert_id != 0U && p.expert_id != 1U && p.expert_id != 2U);
        safe_sum += p.weight;
      }
      CHECK(std::fabs(safe_sum - kMoeRoutedScale) < 1e-4f);

      // squared_relu_tanh_clamp16 checks.
      CHECK(squared_relu_tanh_clamp16(-5.0f) == 0.0f);
      CHECK(squared_relu_tanh_clamp16(0.0f) == 0.0f);
      CHECK(squared_relu_tanh_clamp16(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
      CHECK(squared_relu_tanh_clamp16(std::numeric_limits<float>::infinity()) == 0.0f);
      const float expected_1 = (16.0f * std::tanh(1.0f / 16.0f)) * (16.0f * std::tanh(1.0f / 16.0f));
      CHECK(std::fabs(squared_relu_tanh_clamp16(1.0f) - expected_1) < 1e-5f);
      const float sat = squared_relu_tanh_clamp16(1000.0f);
      CHECK(sat <= 256.0f && sat > 255.99f);

      // ZeroSsdExpertTierCache LRU promotion/eviction & hot + cold == 512 conservation.
      ZeroSsdExpertTierCache cache(4U);
      CHECK(cache.hot_capacity() == 4U);
      CHECK(cache.hot_count() == 0U && cache.cold_count() == 512U);
      CHECK(cache.verify_zero_ssd_conservation());

      // Promote experts 10, 20, 30, 40 into VRAM (each requires 2 accesses).
      for (uint16_t e : {uint16_t{10}, uint16_t{20}, uint16_t{30}, uint16_t{40}}) {
        CHECK(!cache.access(e, 2U)); // 1st access: RAM hit, stays cold.
        CHECK(cache.tier_of(e) == ExpertResidencyTier::RamCold);
        CHECK(!cache.access(e, 2U)); // 2nd access: RAM hit, promotes to VRAM.
        CHECK(cache.tier_of(e) == ExpertResidencyTier::VramHot);
        CHECK(cache.verify_zero_ssd_conservation());
      }
      CHECK(cache.hot_count() == 4U && cache.cold_count() == 508U);

      // Touch expert 10 so expert 20 becomes LRU victim.
      CHECK(cache.access(10U, 2U)); // VRAM hit!
      CHECK(cache.vram_hits() == 1ULL);

      // Promote expert 50 -> must evict LRU expert 20 back to RamCold.
      CHECK(!cache.access(50U, 2U));
      CHECK(!cache.access(50U, 2U));
      CHECK(cache.tier_of(50U) == ExpertResidencyTier::VramHot);
      CHECK(cache.tier_of(20U) == ExpertResidencyTier::RamCold);
      CHECK(cache.tier_of(10U) == ExpertResidencyTier::VramHot);
      CHECK(cache.hot_count() == 4U && cache.cold_count() == 508U);
      CHECK(cache.hot_count() + cache.cold_count() == 512U);
      CHECK(cache.verify_zero_ssd_conservation());

      // Stress conservation across 100 pseudo-random accesses + out-of-range guard.
      for (uint32_t step = 0; step < 100U; ++step) {
        const uint16_t eid = static_cast<uint16_t>((step * 37U) % kMoeNumRoutedExperts);
        (void)cache.access(eid, 2U);
        CHECK(cache.verify_zero_ssd_conservation());
      }
      CHECK(!cache.access(512U, 2U));
      CHECK(cache.tier_of(512U) == ExpertResidencyTier::RamCold);
      CHECK(cache.verify_zero_ssd_conservation());

      // extract_all_moe_sublayer_indices: 28 indices spanning past sublayer 27 up to 67 (< 72).
      const auto moe_idx = extract_all_moe_sublayer_indices();
      CHECK(moe_idx.size() == 28U);
      CHECK(moe_idx.front() == 6U);
      CHECK(moe_idx.back() == 67U);
      uint32_t past_27 = 0U;
      for (size_t i = 0; i < moe_idx.size(); ++i) {
        if (i > 0) CHECK(moe_idx[i - 1] < moe_idx[i]);
        CHECK(kHybridPattern[moe_idx[i]] == 'E');
        if (moe_idx[i] > 27U) ++past_27;
      }
      CHECK(past_27 == 18U);
      CHECK(extract_all_moe_sublayer_indices("INVALID").empty());
    }

    void test_mtp_controller_and_think_tracker() {
      AdaptiveMtpController mtp(2U, 3U, 0.5f);
      CHECK(mtp.current_draft_k() == 2U);

      // High acceptance -> K=3.
      CHECK(mtp.observe(2U, 2U) == 3U);
      CHECK(mtp.ema_accept_rate() >= 0.68f);

      // Moderate acceptance -> K=2.
      CHECK(mtp.observe(2U, 0U) == 2U); // ema = 0.5

      // Lower acceptance -> K=1.
      CHECK(mtp.observe(3U, 0U) == 1U); // ema = 0.25

      // Sustained rejection -> K=0.
      CHECK(mtp.observe(1U, 0U) == 0U); // ema = 0.125 < 0.22

      // Reprobe guard: stays 0 before interval, flips to 1 at interval.
      mtp.maybe_reprobe_after_steps(31U, 32U);
      CHECK(mtp.current_draft_k() == 0U);
      mtp.maybe_reprobe_after_steps(32U, 32U);
      CHECK(mtp.current_draft_k() == 1U);

      // Invalid observe calls are ignored.
      const uint64_t d_before = mtp.total_drafted();
      const uint64_t a_before = mtp.total_accepted();
      CHECK(mtp.observe(0U, 0U) == 1U);
      CHECK(mtp.observe(2U, 3U) == 1U);
      CHECK(mtp.total_drafted() == d_before && mtp.total_accepted() == a_before);

      // ThinkStreamTracker with tags split across arbitrary SSE chunks + dual TTFT.
      ThinkStreamTracker tracker;
      std::string r_all, a_all, r_chunk, a_chunk;

      tracker.feed("[THI", 12.5, &r_chunk, &a_chunk);
      r_all += r_chunk;
      a_all += a_chunk;
      CHECK(tracker.ttft_first_token_ms() == 12.5);
      CHECK(tracker.ttft_first_visible_answer_ms() < 0.0);

      tracker.feed("NK]step 1", 20.0, &r_chunk, &a_chunk);
      r_all += r_chunk;
      a_all += a_chunk;
      CHECK(tracker.ttft_first_visible_answer_ms() < 0.0);

      tracker.feed(" step 2[/", 35.0, &r_chunk, &a_chunk);
      r_all += r_chunk;
      a_all += a_chunk;

      tracker.feed("THI", 40.0, &r_chunk, &a_chunk);
      r_all += r_chunk;
      a_all += a_chunk;

      // Whitespace right after [/THINK] must NOT trigger visible answer TTFT.
      tracker.feed("NK]\n  ", 50.0, &r_chunk, &a_chunk);
      r_all += r_chunk;
      a_all += a_chunk;
      CHECK(tracker.ttft_first_visible_answer_ms() < 0.0);

      tracker.feed("Final answer", 85.0, &r_chunk, &a_chunk);
      r_all += r_chunk;
      a_all += a_chunk;
      CHECK(tracker.ttft_first_visible_answer_ms() == 85.0);

      // Trailing partial tag flushed as literal text.
      tracker.feed("[TH", 90.0, &r_chunk, &a_chunk);
      r_all += r_chunk;
      a_all += a_chunk;
      tracker.flush(95.0, &r_chunk, &a_chunk);
      r_all += r_chunk;
      a_all += a_chunk;

      CHECK(r_all == "step 1 step 2");
      CHECK(a_all == "\n  Final answer[TH");
      CHECK(tracker.reasoning_chars() == r_all.size());
      CHECK(tracker.answer_chars() == a_all.size());
    }

    } // namespace

    int main() {
      test_pattern_and_config();
      test_qscale_and_sampling_guards();
      test_quant_codec_and_zero_ssd_plan();
      test_dsa_kv_and_hybrid_checkpoint();
      test_moe_router_cache_and_indices();
      test_mtp_controller_and_think_tracker();
      if (g_failures != 0) {
        std::cerr << "NemoChonk C++20 core test failed with " << g_failures << " failure(s).\n";
        return 1;
      }
      std::cout << "ALL_NEMOCHONK_CORE_CPP20_TESTS_PASSED\n";
      return 0;
    }
    """
).lstrip()


class TestRx7800xtNemochonkCore(unittest.TestCase):
    """Compiles & executes the C++20 NemoChonk core suite and enforces source hygiene."""

    def test_cpp20_core_headers_integration(self) -> None:
        gpp = shutil.which("g++")
        if not gpp:
            self.skipTest("g++ not available on this host")

        with tempfile.TemporaryDirectory(prefix="nemochonk_core_test_") as tmpdir:
            tmp_path = Path(tmpdir)
            src_file = tmp_path / "test_nemochonk_core.cpp"
            ext = ".exe" if os.name == "nt" else ""
            bin_file = tmp_path / f"test_nemochonk_core{ext}"
            src_file.write_text(CPP_TEST_SOURCE, encoding="utf-8")

            compile_cmd = [
                gpp,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wconversion",
                "-Werror",
                f"-I{REPO_ROOT}",
                str(src_file),
                "-o",
                str(bin_file),
            ]
            comp = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"C++20 compilation failed:\nCMD: {' '.join(compile_cmd)}\n"
                f"STDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )

            run = subprocess.run(
                [str(bin_file)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                run.returncode,
                0,
                f"C++20 test binary failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("ALL_NEMOCHONK_CORE_CPP20_TESTS_PASSED", run.stdout)

    def test_nemochonk_source_hygiene_invariants(self) -> None:
        self.assertTrue(NEMOCHONK_DIR.is_dir(), f"Missing directory: {NEMOCHONK_DIR}")
        for hdr in EXPECTED_HEADERS:
            self.assertTrue(
                (NEMOCHONK_DIR / hdr).is_file(),
                f"Missing expected header: {NEMOCHONK_DIR / hdr}",
            )

        static_getenv_re = re.compile(r"\bstatic\b[^;\n]*\bgetenv\s*\(")
        raw_atoi_re = re.compile(r"(?<![A-Za-z0-9_])(?:std::)?atoi\s*\(")
        comment_str_re = re.compile(
            r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
            re.DOTALL,
        )
        source_exts = {".hpp", ".h", ".cpp", ".cc", ".c", ".hip", ".cuh"}

        violations: list[str] = []
        for path in sorted(NEMOCHONK_DIR.rglob("*")):
            if not path.is_file() or path.suffix not in source_exts:
                continue
            raw_text = path.read_text(encoding="utf-8", errors="replace")
            text = comment_str_re.sub(lambda m: "\n" * m.group(0).count("\n"), raw_text)
            for lineno, line in enumerate(text.splitlines(), start=1):
                if static_getenv_re.search(line):
                    violations.append(f"{path.name}:{lineno}: forbidden `static getenv` -> {line.strip()}")
                if raw_atoi_re.search(line):
                    violations.append(f"{path.name}:{lineno}: forbidden raw `atoi` -> {line.strip()}")

        self.assertEqual(
            violations,
            [],
            "Source hygiene violations in engine/src/nemochonk/:\n" + "\n".join(violations),
        )


if __name__ == "__main__":
    unittest.main()

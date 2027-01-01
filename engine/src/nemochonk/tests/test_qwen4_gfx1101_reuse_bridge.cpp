#include "nemochonk_test_util.hpp"
// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/nemochonk/tests/test_qwen4_gfx1101_reuse_bridge.cpp
//
// Verification suite for:
//   1. Qwen4 / RX 7800 XT (gfx1101) existing Tier-S/Tier-A HIP kernel reuse traits
//      adapted for NemoChonk-Nano-95B-A7B shapes.
//   2. ggml-org/llama.cpp#31802 inline quantized KV (Q8_0, Q4_0, F8_E4M3)
//      dequant-in-attention + #29510/#31802 multi-slot `kv_rows` gather
//      vs unfused FP16-materialized reference + exact VRAM scratch savings.

#include "nemochonk_qwen4_gfx1101_reuse_bridge.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::nemochonk;
using namespace strata::nemochonk::hip;

namespace {

void test_quant_contracts_and_arch_guards() {
  // Exact GGML quant IDs & block geometry matching upstream gfx1101 headers
  CHECK(get_quant_kernel_contract(static_cast<GgmlQuantId>(39)).block_bytes==17);
  CHECK(get_quant_kernel_contract(static_cast<GgmlQuantId>(43)).qk==1);
  CHECK(get_quant_kernel_contract(static_cast<GgmlQuantId>(999)).qk==0);
  const auto iq2s = get_quant_kernel_contract(GgmlQuantId::IQ2_S);
  CHECK(static_cast<int32_t>(iq2s.id) == 22);
  CHECK(iq2s.qk == 256U && iq2s.block_bytes == 82U && iq2s.l1_ipb == 8U);
  CHECK(iq2s.l1_lds_bytes == 8192U && iq2s.supports_l1_fused_gemv);

  const auto iq3xxs = get_quant_kernel_contract(GgmlQuantId::IQ3_XXS);
  CHECK(static_cast<int32_t>(iq3xxs.id) == 18);
  CHECK(iq3xxs.qk == 256U && iq3xxs.block_bytes == 98U && iq3xxs.l1_ipb == 8U);
  CHECK(iq3xxs.l1_lds_bytes == 1024U && iq3xxs.supports_l1_fused_gemv);

  const auto q4k = get_quant_kernel_contract(GgmlQuantId::Q4_K);
  CHECK(static_cast<int32_t>(q4k.id) == 12);
  CHECK(q4k.qk == 256U && q4k.block_bytes == 144U && q4k.l1_ipb == 16U);
  CHECK(q4k.l1_lds_bytes == 0U && q4k.supports_l1_fused_gemv);
  CHECK(q4k.supports_l2_wmma_prefill && q4k.l2_weight_format_code == 112 && q4k.l2_k_align == 256U);
  CHECK(q4k.supports_l4_spec_verify && q4k.l4_verify_quant_code == 12);

  const auto q80 = get_quant_kernel_contract(GgmlQuantId::Q8_0);
  CHECK(static_cast<int32_t>(q80.id) == 8);
  CHECK(q80.qk == 32U && q80.block_bytes == 34U);
  CHECK(q80.supports_l2_wmma_prefill && q80.l2_weight_format_code == 108 && q80.l2_k_align == 32U);
  CHECK(q80.supports_l4_spec_verify && q80.l4_verify_quant_code == 8);

  const auto f16 = get_quant_kernel_contract(GgmlQuantId::F16);
  CHECK(f16.supports_l2_wmma_prefill && f16.l2_weight_format_code == 0 && f16.l2_k_align == 32U);

  const auto bf16 = get_quant_kernel_contract(GgmlQuantId::BF16);
  CHECK(bf16.supports_l2_wmma_prefill && bf16.l2_weight_format_code == 1 && bf16.l2_k_align == 32U);

  // Architecture guard checks (exact match with :suffix handling, rejects gfx1152/gfx1030)
  CHECK(is_gfx11_wmma_arch_name("gfx1101"));
  CHECK(is_gfx11_wmma_arch_name("gfx1101:sramecc-:xnack-"));
  CHECK(is_gfx11_wmma_arch_name("gfx1100"));
  CHECK(is_gfx11_wmma_arch_name("gfx1151"));
  CHECK(!is_gfx11_wmma_arch_name("gfx1152"));
  CHECK(!is_gfx11_wmma_arch_name("gfx1030"));
  CHECK(!is_gfx11_wmma_arch_name(""));
}

void test_l1_fused_gemv_nemochonk_shapes() {
  Gfx1101ReuseBridgeConfig cfg{};
  // Default OFF opt-in check
  CHECK(!plan_l1_fused_gemv(cfg, GgmlQuantId::IQ3_XXS, kMoeExpertLatentDim, kMoeExpertHiddenDim).valid);

  cfg.enable_l1_fused_gemv = true;

  // Expert latent K=768 (3 superblocks -> n_items=24 <= 32 -> SUBWARP=8, 32 rows/WG, 0% idle lanes)
  const auto p_latent_iq3 =
      plan_l1_fused_gemv(cfg, GgmlQuantId::IQ3_XXS, kMoeExpertLatentDim, kMoeExpertHiddenDim, 1U);
  CHECK(p_latent_iq3.valid);
  CHECK(p_latent_iq3.subwarp == 8U);
  CHECK(p_latent_iq3.rows_per_block == 32U);
  CHECK(p_latent_iq3.grid_x == kMoeExpertHiddenDim / 32U);
  CHECK(p_latent_iq3.threads_per_block == 256U && p_latent_iq3.min_blocks_per_cu == 4U);
  CHECK(p_latent_iq3.lds_bytes == 1024U);
  CHECK(p_latent_iq3.row_bytes == 3U * 98U);

  // Trunk dim K=3072 (12 superblocks -> IQ2_S n_items=96 <= 96 -> SUBWARP=16; Q4_K n_items=192 -> SUBWARP=32)
  const auto p_dim_iq2s = plan_l1_fused_gemv(cfg, GgmlQuantId::IQ2_S, kDim, kMoeExpertLatentDim, 4U);
  CHECK(p_dim_iq2s.valid);
  CHECK(p_dim_iq2s.subwarp == 16U);
  CHECK(p_dim_iq2s.rows_per_block == 16U);
  CHECK(p_dim_iq2s.lds_bytes == 8192U);
  CHECK(p_dim_iq2s.col_launches == 1U);

  const auto p_dim_q4k = plan_l1_fused_gemv(cfg, GgmlQuantId::Q4_K, kDim, kDim, 5U);
  CHECK(p_dim_q4k.valid);
  CHECK(p_dim_q4k.subwarp == 32U);
  CHECK(p_dim_q4k.rows_per_block == 8U);
  CHECK(p_dim_q4k.lds_bytes == 0U);
  CHECK(p_dim_q4k.col_launches == 2U);

  // Expert hidden K=4096 (16 superblocks -> SUBWARP=32)
  const auto p_hidden_iq3 =
      plan_l1_fused_gemv(cfg, GgmlQuantId::IQ3_XXS, kMoeExpertHiddenDim, kMoeExpertLatentDim, 1U);
  CHECK(p_hidden_iq3.valid);
  CHECK(p_hidden_iq3.subwarp == 32U);
}

void test_l2_wmma_prefill_nemochonk_shapes() {
  Gfx1101ReuseBridgeConfig cfg{};
  CHECK(!plan_l2_wmma_prefill(cfg, GgmlQuantId::Q4_K, 64U, kDim, kDim).valid);

  cfg.enable_l2_wmma_prefill = true;
  cfg.l2_splitk_max = 4U;

  // All 4 WMMA prefill weight formats: F16, BF16, Q8_0, Q4_K
  for (GgmlQuantId fmt : {GgmlQuantId::F16, GgmlQuantId::BF16, GgmlQuantId::Q8_0, GgmlQuantId::Q4_K}) {
    const auto plan = plan_l2_wmma_prefill(cfg, fmt, 64U, kMoeExpertLatentDim, kDim, 16ULL << 20);
    CHECK(plan.valid);
    CHECK(plan.wmma_m == 16U && plan.wmma_n == 16U && plan.wmma_k == 16U);
    CHECK(plan.tile_m == 64U && plan.tile_n == 64U && plan.tile_k == 32U);
    CHECK(plan.threads_per_block == 128U && plan.min_blocks_per_cu == 2U);
    CHECK(plan.lds_bytes == 16384U);
    // base_blocks = ceil(64/64) * ceil(768/64) = 12 < 120 -> Split-K engages (nz = 4)
    CHECK(plan.grid_x == 12U);
    CHECK(plan.grid_z == 4U);
    CHECK(plan.splitk_scratch_used_bytes == 4ULL * 64ULL * kMoeExpertLatentDim * sizeof(float));
  }

  // Zero caller scratch -> falls back cleanly to nz=1
  const auto no_split = plan_l2_wmma_prefill(cfg, GgmlQuantId::Q8_0, 64U, kDim, kMoeExpertHiddenDim, 0ULL);
  CHECK(no_split.valid && no_split.grid_z == 1U && no_split.splitk_scratch_used_bytes == 0ULL);
}

void test_l3_k8v4_hadamard_and_l8_hybrid_traits() {
  Gfx1101ReuseBridgeConfig cfg{};
  CHECK(!plan_l3_k8v4_split_kv(cfg, kDsaTopK, kDsaNumHeads, kDsaNumKvHeads, kDsaHeadDim).valid);

  cfg.enable_l3_k8v4_hadamard = true;
  cfg.enable_l8_hybrid_traits = true;

  // NemoChonk DSA Sparse-MQA: top_k=2048, n_head=16, n_kv_heads=1, head_dim=256
  const auto dsa_plan =
      plan_l3_k8v4_split_kv(cfg, kDsaTopK, kDsaNumHeads, kDsaNumKvHeads, kDsaHeadDim, true, true);
  CHECK(dsa_plan.valid);
  CHECK(dsa_plan.num_splits == 15U);  // ceil(240 / 16) == 15 <= ceil(2048/64)
  CHECK(dsa_plan.threads_per_block == 32U && dsa_plan.min_blocks_per_cu == 8U);
  CHECK(dsa_plan.lds_bytes == 0U);
  CHECK(std::fabs(dsa_plan.fwht_inv_sqrt_n - 0.0625f) < 1e-7f);
  CHECK(dsa_plan.scratch_floats == 15U * kDsaNumHeads * (kDsaHeadDim + 2U));

  // head_dim=128 compatibility (GDP / DSA indexer dim)
  const auto hd128_plan = plan_l3_k8v4_split_kv(cfg, 1024U, 16U, 4U, 128U, false, true);
  CHECK(hd128_plan.valid);
  CHECK(std::fabs(hd128_plan.fwht_inv_sqrt_n - (1.0f / std::sqrt(128.0f))) < 1e-6f);

  // Unsupported head_dim rejected
  CHECK(!plan_l3_k8v4_split_kv(cfg, 1024U, 16U, 1U, 96U).valid);

  // Lane L8 Hybrid traits (GDP StateDim=128 + DSA Indexer IdxDim=128, IdxHeads=4, top_k=2048)
  const auto l8 = build_l8_hybrid_attn_reuse_summary(cfg);
  CHECK(l8.valid);
  CHECK(l8.gdp_state_dim == 128U && l8.gdp_chunk_size == 16U && l8.gdp_threads_per_block == 256U);
  CHECK(l8.gdp_scan_lds_bytes <= kReuseMaxLdsBytes);
  CHECK(l8.dsa_idx_dim == 128U && l8.dsa_idx_heads == 4U && l8.dsa_top_k == 2048U);
  CHECK(l8.dsa_query_lds_bytes <= kReuseMaxLdsBytes / 2U);
}

void test_l4_smallbatch_mtp_verify_guardrails() {
  Gfx1101ReuseBridgeConfig cfg{};
  // Default OFF
  CHECK(!plan_l4_spec_verify_smallbatch(cfg, GgmlQuantId::Q8_0, kDim, kVocabSize, 4U).valid);

  cfg.l4_verify.enable_smallbatch_verify = true;

  // N = 2..5 valid for both Q8_0 (8) and Q4_K (12)
  for (uint32_t n = kMtpVerifyMinN; n <= kMtpVerifyMaxN; ++n) {
    const auto p_q8 = plan_l4_spec_verify_smallbatch(cfg, GgmlQuantId::Q8_0, kDim, kVocabSize, n);
    CHECK(p_q8.valid && p_q8.guardrails_ok && p_q8.verify_quant_code == 8);
    CHECK(p_q8.grid_x == (kVocabSize + 15U) / 16U);

    const auto p_q4k = plan_l4_spec_verify_smallbatch(cfg, GgmlQuantId::Q4_K, kDim, kVocabSize, n);
    CHECK(p_q4k.valid && p_q4k.guardrails_ok && p_q4k.verify_quant_code == 12);
  }

  // N=1 and N=6 out of small-batch range
  CHECK(!plan_l4_spec_verify_smallbatch(cfg, GgmlQuantId::Q8_0, kDim, kVocabSize, 1U).valid);
  CHECK(!plan_l4_spec_verify_smallbatch(cfg, GgmlQuantId::Q8_0, kDim, kVocabSize, 6U).valid);

  // PR #8737 Win11 HIP guardrail enforcement
  {
    auto bad = cfg;
    bad.l4_verify.mtp_cond_graph = true;
    CHECK(!plan_l4_spec_verify_smallbatch(bad, GgmlQuantId::Q8_0, kDim, kVocabSize, 4U).valid);
  }
  {
    auto bad = cfg;
    bad.l4_verify.mtp_dual_stream = true;
    CHECK(!plan_l4_spec_verify_smallbatch(bad, GgmlQuantId::Q8_0, kDim, kVocabSize, 4U).valid);
  }
  {
    auto bad = cfg;
    bad.l4_verify.verify_async_launch = true;
    CHECK(!plan_l4_spec_verify_smallbatch(bad, GgmlQuantId::Q8_0, kDim, kVocabSize, 4U).valid);
  }
  {
    auto bad = cfg;
    bad.l4_verify.tau = 0.5f;
    bad.l4_verify.prob_gate_is_top = false;
    CHECK(!plan_l4_spec_verify_smallbatch(bad, GgmlQuantId::Q8_0, kDim, kVocabSize, 4U).valid);
  }
}

void verify_inline_kv_case(KvCacheQuantType k_type,
                           KvCacheQuantType v_type,
                           uint32_t n_head,
                           uint32_t n_kv_heads,
                           uint32_t head_dim,
                           uint32_t pool_rows,
                           const std::vector<int32_t>& kv_rows,
                           uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

  QuantizedKvPool pool{};
  CHECK(pool.init(k_type, v_type, pool_rows, n_kv_heads, head_dim));

  std::vector<float> k_tmp(head_dim);
  std::vector<float> v_tmp(head_dim);
  for (uint32_t r = 0U; r < pool_rows; ++r) {
    for (uint32_t kvh = 0U; kvh < n_kv_heads; ++kvh) {
      for (uint32_t d = 0U; d < head_dim; ++d) {
        k_tmp[d] = dist(rng);
        v_tmp[d] = dist(rng);
      }
      CHECK(pool.write_row(r, kvh, k_tmp.data(), v_tmp.data()));
    }
  }

  std::vector<float> q(static_cast<std::size_t>(n_head) * head_dim);
  for (float& x : q) x = dist(rng);

  const uint32_t n_kv_active = kv_rows.empty() ? pool_rows : static_cast<uint32_t>(kv_rows.size());
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  std::vector<float> out_inline(q.size(), 0.0f);
  std::vector<float> out_unfused(q.size(), 0.0f);

  InlineQuantKvAttnConfig cfg{};
  cfg.enable_inline_dequant_attn = false;
  cfg.k_type = k_type;
  cfg.v_type = v_type;

  // Verify explicit opt-in default OFF
  CHECK(flash_attention_inline_quant_kv_ref(
             cfg, q.data(), pool, kv_rows, n_kv_active, n_head, attn_scale, out_inline.data()) ==
         InlineKvAttnStatus::DisabledByConfig);

  cfg.enable_inline_dequant_attn = true;
  cfg.enable_multislot_kv_rows = true;
  cfg.wmma_fp16_fragment_round = true;

  KvScratchSavingsReport savings{};
  const auto st_in = flash_attention_inline_quant_kv_ref(
      cfg, q.data(), pool, kv_rows, n_kv_active, n_head, attn_scale, out_inline.data(), &savings);
  CHECK(st_in == InlineKvAttnStatus::Ok);

  uint64_t unfused_scratch_bytes = 0ULL;
  const auto st_ref = flash_attention_unfused_fp16_materialized_ref(
      q.data(), pool, kv_rows, n_kv_active, n_head, attn_scale, out_unfused.data(),
      &unfused_scratch_bytes);
  CHECK(st_ref == InlineKvAttnStatus::Ok);

  // Verify exact VRAM scratch savings match unfused FP16 materialization bytes
  CHECK(savings.total_scratch_saved_bytes == unfused_scratch_bytes);
  if (k_type == KvCacheQuantType::F16 && v_type == KvCacheQuantType::F16) {
    CHECK(savings.total_scratch_saved_bytes == 0ULL);
    CHECK(savings.total_scratch_saved_mib == 0.0);
  } else {
    CHECK(savings.total_scratch_saved_bytes > 0ULL);
    CHECK(savings.total_scratch_saved_mib > 0.0);
  }

  float max_abs_diff = 0.0f;
  for (std::size_t i = 0U; i < out_inline.size(); ++i) {
    CHECK(std::isfinite(out_inline[i]) && std::isfinite(out_unfused[i]));
    const float diff = std::fabs(out_inline[i] - out_unfused[i]);
    if (diff > max_abs_diff) max_abs_diff = diff;
  }
  CHECK(max_abs_diff < 1e-5f);
}

void test_llama_cpp_31802_inline_kv_and_multislot_gather() {
  // 1. Single-slot contiguous KV (NemoChonk DSA MQA shape: n_head=16, n_kv_heads=1, head_dim=256)
  for (KvCacheQuantType qt : {KvCacheQuantType::F16, KvCacheQuantType::Q8_0,
                              KvCacheQuantType::Q4_0, KvCacheQuantType::F8_E4M3}) {
    verify_inline_kv_case(qt, qt, kDsaNumHeads, kDsaNumKvHeads, kDsaHeadDim, 48U, {},
                          100U + static_cast<uint32_t>(qt));
  }

  // 2. Scrambled multi-slot `kv_rows` gather (#29510/#31802) across a 96-row unified pool
  //    Simulates 4 concurrent slots sharing one physical KV pool with non-contiguous/scrambled rows.
  const std::vector<int32_t> scrambled_slot0 = {
      71, 3, 44, 19, 88, 0, 52, 27, 95, 11, 63, 34, 7, 80, 14, 59, 41, 2, 90, 23};
  const std::vector<int32_t> scrambled_slot1 = {
      94, 12, 66, 5, 38, 77, 21, 1, 50, 83, 16, 47, 29, 73, 8, 60};

  for (KvCacheQuantType qt : {KvCacheQuantType::Q8_0, KvCacheQuantType::Q4_0,
                              KvCacheQuantType::F8_E4M3}) {
    // head_dim = 256 (DSA MQA)
    verify_inline_kv_case(qt, qt, kDsaNumHeads, kDsaNumKvHeads, kDsaHeadDim, 96U, scrambled_slot0,
                          200U + static_cast<uint32_t>(qt));
    // head_dim = 128 (GDP / GQA)
    verify_inline_kv_case(qt, qt, 8U, 2U, 128U, 96U, scrambled_slot1,
                          300U + static_cast<uint32_t>(qt));
  }

  // 3. Mixed K/V quantized pairs (Q8_0+Q4_0 and F8_E4M3+Q4_0) with scrambled multi-slot kv_rows
  verify_inline_kv_case(KvCacheQuantType::Q8_0, KvCacheQuantType::Q4_0, 16U, 1U, 256U, 96U,
                        scrambled_slot0, 401U);
  verify_inline_kv_case(KvCacheQuantType::F8_E4M3, KvCacheQuantType::Q4_0, 16U, 1U, 256U, 96U,
                        scrambled_slot1, 402U);

  for (auto kt : {KvCacheQuantType::F16, KvCacheQuantType::Q4_0})
    for (auto vt : {KvCacheQuantType::F16, KvCacheQuantType::Q8_0})
      verify_inline_kv_case(kt, vt, 8U, 2U, 128U, 96U, scrambled_slot1, 403U);
  // Saturating scales must clamp to code range before any conversion to integer.
  float wide[32]{};
  wide[0] = std::numeric_limits<float>::max();
  wide[16] = -wide[0];
  const auto b8 = quantize_block_q8_0(wide);
  const auto b4 = quantize_block_q4_0(wide);
  CHECK(b8.qs[0] == 127 && b8.qs[16] == -127 && b8.qs[1] == 0);
  CHECK(b4.qs[0] == 0xf0 && b4.qs[1] == 0x88);
  QuantizedKvPool reused{};
  CHECK(reused.init(KvCacheQuantType::F16, KvCacheQuantType::Q4_0, 32, 2, 64));
  CHECK(!reused.init(KvCacheQuantType::F16, KvCacheQuantType::F16, UINT32_MAX, UINT32_MAX, 64));
  CHECK(!reused.init(static_cast<KvCacheQuantType>(99), KvCacheQuantType::F16, 1, 1, 64));
  CHECK(reused.total_pool_rows == 32 && reused.k_f16.size() == 4096);
  CHECK(reused.init(KvCacheQuantType::Q8_0, KvCacheQuantType::F16, 4, 1, 64));
  CHECK(reused.k_f16.capacity() == 0 && reused.v_q4_0.capacity() == 0);
  CHECK(reused.k_q8_0.size() == 8 && reused.v_f16.size() == 256);

  // 4. Invalid / out-of-bounds kv_rows guard
  QuantizedKvPool small_pool{};
  CHECK(small_pool.init(KvCacheQuantType::Q8_0, KvCacheQuantType::Q8_0, 8U, 1U, 128U));
  std::vector<float> q(128U, 0.1f);
  std::vector<float> out(128U, 0.0f);
  InlineQuantKvAttnConfig cfg{};
  cfg.enable_inline_dequant_attn = true;
  const std::vector<int32_t> oob_rows = {0, 3, 8};
  const std::vector<int32_t> neg_rows = {0, -1, 2};
  CHECK(flash_attention_inline_quant_kv_ref(
             cfg, q.data(), small_pool, oob_rows, 3U, 1U, 0.088f, out.data()) ==
         InlineKvAttnStatus::InvalidKvRowIndex);
  CHECK(flash_attention_inline_quant_kv_ref(
             cfg, q.data(), small_pool, neg_rows, 3U, 1U, 0.088f, out.data()) ==
         InlineKvAttnStatus::InvalidKvRowIndex);
}

void test_exact_vram_scratch_savings_report() {
  CHECK(kv_plane_storage_bytes(KvCacheQuantType::Q4_0,1,UINT32_MAX)==(uint64_t{1}<<27)*18);
  CHECK(kv_plane_storage_bytes(KvCacheQuantType::Q4_0,UINT64_MAX,64)==UINT64_MAX);
  const auto large = compute_inline_kv_scratch_savings(KvCacheQuantType::Q8_0, KvCacheQuantType::F16,
                                                       UINT32_MAX,UINT32_MAX,2,2,64);
  CHECK(!large.representable && large.fp16_kv_pool_bytes==UINT64_MAX);
  // NemoChonk-95B DSA: 8 layers, 4 concurrent slots, 1 kv_head, top_k=2048, head_dim=256
  // FP16 K+V scratch = 8 * 4 * 1 * 2048 * 256 * 2 B * 2 planes = 67,108,864 B = 64.0 MiB
  const auto f16_rep = compute_inline_kv_scratch_savings(
      KvCacheQuantType::F16, KvCacheQuantType::F16, kNumDsaLayers, 4U, kDsaNumKvHeads, kDsaTopK,
      kDsaHeadDim);
  CHECK(f16_rep.total_scratch_saved_bytes == 0ULL);
  CHECK(f16_rep.total_scratch_saved_mib == 0.0);

  for (KvCacheQuantType qt : {KvCacheQuantType::Q8_0, KvCacheQuantType::Q4_0,
                              KvCacheQuantType::F8_E4M3}) {
    const auto rep = compute_inline_kv_scratch_savings(
        qt, qt, kNumDsaLayers, 4U, kDsaNumKvHeads, kDsaTopK, kDsaHeadDim);
    CHECK(rep.total_scratch_saved_bytes == 64ULL * 1024ULL * 1024ULL);
    CHECK(std::fabs(rep.total_scratch_saved_mib - 64.0) < 1e-9);
    CHECK(rep.quantized_kv_pool_bytes < rep.fp16_kv_pool_bytes);
  }

  // Asymmetric K=Q8_0, V=F16 saves exactly K plane only (32.0 MiB)
  const auto asym = compute_inline_kv_scratch_savings(
      KvCacheQuantType::Q8_0, KvCacheQuantType::F16, kNumDsaLayers, 4U, kDsaNumKvHeads, kDsaTopK,
      kDsaHeadDim);
  CHECK(asym.k_scratch_saved_bytes == 32ULL * 1024ULL * 1024ULL);
  CHECK(asym.v_scratch_saved_bytes == 0ULL);
  CHECK(std::fabs(asym.total_scratch_saved_mib - 32.0) < 1e-9);
}

}  // namespace

int main() {
  test_quant_contracts_and_arch_guards();
  test_l1_fused_gemv_nemochonk_shapes();
  test_l2_wmma_prefill_nemochonk_shapes();
  test_l3_k8v4_hadamard_and_l8_hybrid_traits();
  test_l4_smallbatch_mtp_verify_guardrails();
  test_llama_cpp_31802_inline_kv_and_multislot_gather();
  test_exact_vram_scratch_savings_report();
  std::printf("PASS: test_qwen4_gfx1101_reuse_bridge\n");
  return (strata::nemochonk::test_util::g_failures == 0) ? 0 : 1;
}

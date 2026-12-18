#include "nemochonk_test_util.hpp"
#include "nemochonk_mistral_params_loader.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace strata::nemochonk;

namespace {

void test_valid_95b_params_json() {
  const std::string valid_95b = R"json({
    "model_name": "NemoChonk-Nano-95B-A7B-Preview",
    "dim": 3072,
    "hidden_dim": 12288,
    "n_layers": 72,
    "head_dim": 256,
    "vocab_size": 262144,
    "tied_embeddings": false,
    "rope_theta": 10000.0,
    "hybrid_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    "moe": {
      "num_experts": 512,
      "num_experts_per_tok": 10,
      "shared_expert": true,
      "latent_size": 768,
      "expert_hidden_dim": 4096,
      "routed_scale": 3.16
    },
    "wide_residual": {
      "hyper_connection_count": 3,
      "retention_init": 0.999
    },
    "gdp": {
      "householder_rank": 3,
      "conv_kernel": 4,
      "num_qk_heads": 24,
      "num_v_heads": 24,
      "qk_dim": 128,
      "v_dim": 64
    },
    "dsa": {
      "indexer_top_k": 2048,
      "num_heads": 16,
      "num_kv_heads": 1,
      "head_dim": 256,
      "indexer_heads": 4,
      "indexer_head_dim": 128
    },
    "mtp": {
      "enabled": true,
      "num_layers": 1,
      "mtp_linear.weight": "blk.40.mtp_linear.weight"
    }
  })json";

  const MistralParamsLoadResult res = parse_and_validate_mistral_params_95b(valid_95b);
  assert(res.ok);
  assert(res.errors.empty());
  assert(res.params.dim == 3072U);
  assert(res.params.hidden_dim == 12288U);
  assert(res.params.n_layers == 72U);
  assert(res.params.head_dim == 256U);
  assert(res.params.vocab_size == 262144U);
  assert(!res.params.tied_embeddings);
  assert(res.params.moe.num_experts == 512U);
  assert(res.params.moe.num_experts_per_tok == 10U);
  assert(res.params.moe.shared_expert);
  assert(res.params.moe.num_shared_experts == 1U);
  assert(res.params.moe.latent_size == 768U);
  assert(res.params.wide_residual.hyper_connection_count == 3U);
  assert(res.params.gdp.householder_rank == 3U);
  assert(res.params.gdp.conv_kernel == 4U);
  assert(res.params.dsa.indexer_top_k == 2048U);
  assert(res.params.mtp.enabled);
  assert(res.params.mtp.num_layers == 1U);
  assert(res.params.mtp.has_mtp_linear_weight);
  assert(res.params.mtp.mtp_linear_tensor_name == "blk.40.mtp_linear.weight");

  // Also verify 40-block convention (32 GDP + 8 DSA = 40 blocks, blk.40 is MTP)
  const std::string valid_40blk = R"json({
    "dim": 3072,
    "n_layers": 40,
    "head_dim": 256,
    "vocab_size": 262144,
    "moe": {
      "num_experts": 512,
      "num_experts_per_tok": 10,
      "shared_expert": 1,
      "latent_size": 768
    },
    "wide_residual": { "hyper_connection_count": 3 },
    "gdp": { "householder_rank": 3, "conv_kernel": 4 },
    "dsa": { "indexer_top_k": 2048 }
  })json";
  const MistralParamsLoadResult res40 = parse_and_validate_mistral_params_95b(valid_40blk);
  assert(res40.ok);
  assert(res40.params.n_layers == 40U);
}

void test_reject_422b_and_malformed_params() {
  // Non-95B (422B-class) config must be rejected with clear diagnostics
  const std::string config_422b = R"json({
    "model_name": "NemoChonk-Large-422B",
    "dim": 6144,
    "hidden_dim": 24576,
    "n_layers": 128,
    "head_dim": 256,
    "vocab_size": 262144,
    "tied_embeddings": false,
    "moe": {
      "num_experts": 1024,
      "num_experts_per_tok": 16,
      "shared_expert": true,
      "latent_size": 1536
    },
    "wide_residual": { "hyper_connection_count": 4 },
    "gdp": { "householder_rank": 4, "conv_kernel": 8 },
    "dsa": { "indexer_top_k": 4096 }
  })json";

  const MistralParamsLoadResult res_422b = parse_and_validate_mistral_params_95b(config_422b);
  assert(!res_422b.ok);
  assert(res_422b.errors.size() >= 8U);
  const std::string diag = res_422b.format_diagnostics();
  assert(diag.find("dim=6144") != std::string::npos);
  assert(diag.find("n_layers=128") != std::string::npos);
  assert(diag.find("num_experts=1024") != std::string::npos);
  assert(diag.find("latent_size=1536") != std::string::npos);
  assert(diag.find("hyper_connection_count=4") != std::string::npos);
  assert(diag.find("householder_rank=4") != std::string::npos);
  assert(diag.find("conv_kernel=8") != std::string::npos);
  assert(diag.find("indexer_top_k=4096") != std::string::npos);

  // Malformed JSON
  const MistralParamsLoadResult res_bad_json =
      parse_and_validate_mistral_params_95b("{ \"dim\": 3072, ");
  assert(!res_bad_json.ok);
  assert(!res_bad_json.errors.empty());

  // Wrong types / missing required blocks
  const MistralParamsLoadResult res_missing =
      parse_and_validate_mistral_params_95b(R"json({ "dim": "3072", "vocab_size": 131072 })json");
  assert(!res_missing.ok);
  assert(res_missing.errors.size() >= 4U);

  // Tied embeddings forbidden on 95B
  const std::string tied_cfg = R"json({
    "dim": 3072,
    "n_layers": 72,
    "head_dim": 256,
    "vocab_size": 262144,
    "tied_embeddings": true,
    "moe": {
      "num_experts": 512,
      "num_experts_per_tok": 10,
      "shared_expert": true,
      "latent_size": 768
    },
    "wide_residual": { "hyper_connection_count": 3 },
    "gdp": { "householder_rank": 3, "conv_kernel": 4 },
    "dsa": { "indexer_top_k": 2048 }
  })json";
  const MistralParamsLoadResult res_tied = parse_and_validate_mistral_params_95b(tied_cfg);
  assert(!res_tied.ok);
  assert(res_tied.format_diagnostics().find("tied_embeddings") != std::string::npos);
}

void test_consolidated_index_and_no_vision_skipping() {
  const std::string index_json = R"json({
    "metadata": {
      "total_size": 100000000000
    },
    "weight_map": {
      "tok_embeddings.weight": "consolidated-00001-of-00004.safetensors",
      "layers.0.attention.wq.weight": "consolidated-00001-of-00004.safetensors",
      "layers.39.feed_forward.experts.0.w1.weight": "consolidated-00002-of-00004.safetensors",
      "blk.40.mtp_linear.weight": "consolidated-00002-of-00004.safetensors",
      "output.weight": "consolidated-00003-of-00004.safetensors",
      "vision_encoder.patch_conv.weight": "consolidated-00004-of-00004.safetensors",
      "vision_encoder.transformer.layers.0.attention.wq.weight": "consolidated-00004-of-00004.safetensors",
      "vision_language_adapter.w_in.weight": "consolidated-00004-of-00004.safetensors",
      "vision_language_adapter.w_out.weight": "consolidated-00003-of-00004.safetensors"
    }
  })json";

  const std::unordered_map<std::string, uint64_t> tensor_sizes = {
      {"tok_embeddings.weight", 1610612736ULL},
      {"layers.0.attention.wq.weight", 18874368ULL},
      {"layers.39.feed_forward.experts.0.w1.weight", 50000000000ULL},
      {"blk.40.mtp_linear.weight", 37748736ULL},
      {"output.weight", 1610612736ULL},
      {"vision_encoder.patch_conv.weight", 800000000ULL},
      {"vision_encoder.transformer.layers.0.attention.wq.weight", 400000000ULL},
      {"vision_language_adapter.w_in.weight", 250000000ULL},
      {"vision_language_adapter.w_out.weight", 150000000ULL},
  };

  const uint64_t expected_text_bytes =
      1610612736ULL + 18874368ULL + 50000000000ULL + 37748736ULL + 1610612736ULL;
  const uint64_t expected_vision_bytes =
      800000000ULL + 400000000ULL + 250000000ULL + 150000000ULL;

  // Text-only 0-SSD mode (--no-vision) with a tight budget that fits text-only but NOT vision
  ConsolidatedIndexOptions no_vision_opts{};
  no_vision_opts.no_vision = true;
  no_vision_opts.zero_ssd_budget_bytes = expected_text_bytes + 1024ULL;

  const ConsolidatedIndexPlan plan_nv =
      parse_consolidated_index_95b(index_json, no_vision_opts, &tensor_sizes);
  assert(plan_nv.ok);
  assert(plan_nv.no_vision_applied);
  assert(plan_nv.exact_tensor_size_accounting);
  assert(plan_nv.total_index_tensors == 9U);
  assert(plan_nv.active_tensor_count == 5U);
  assert(plan_nv.skipped_vision_tensor_count == 4U);
  assert(plan_nv.active_weight_bytes == expected_text_bytes);
  assert(plan_nv.skipped_vision_weight_bytes == expected_vision_bytes);
  assert(plan_nv.has_mtp_linear_weight);
  assert(plan_nv.mtp_linear_tensor_name == "blk.40.mtp_linear.weight");
  assert(plan_nv.mtp_linear_shard == "consolidated-00002-of-00004.safetensors");

  // Vision tensors must not be in active_weight_map
  assert(!plan_nv.has_active_tensor("vision_encoder.patch_conv.weight"));
  assert(!plan_nv.has_active_tensor("vision_language_adapter.w_in.weight"));
  assert(!plan_nv.has_active_tensor("vision_language_adapter.w_out.weight"));
  assert(plan_nv.resolve_shard("output.weight") ==
         std::optional<std::string>("consolidated-00003-of-00004.safetensors"));

  // Shard 4 ONLY held vision tensors, so it must be excluded from active_shards
  assert(plan_nv.active_shards.size() == 3U);
  assert(plan_nv.skipped_vision_only_shards.size() == 1U);
  assert(plan_nv.skipped_vision_only_shards[0] == "consolidated-00004-of-00004.safetensors");

  // With --no-vision disabled, the same 0-SSD budget must fail because vision weights push it over
  ConsolidatedIndexOptions with_vision_opts{};
  with_vision_opts.no_vision = false;
  with_vision_opts.zero_ssd_budget_bytes = expected_text_bytes + 1024ULL;

  const ConsolidatedIndexPlan plan_with_v =
      parse_consolidated_index_95b(index_json, with_vision_opts, &tensor_sizes);
  assert(!plan_with_v.ok);
  assert(!plan_with_v.errors.empty());
  assert(plan_with_v.active_tensor_count == 9U);
  assert(plan_with_v.skipped_vision_tensor_count == 0U);
  assert(plan_with_v.active_weight_bytes == expected_text_bytes + expected_vision_bytes);

  // Path traversal shard name must be rejected
  const std::string evil_index = R"json({
    "metadata": { "total_size": 100 },
    "weight_map": {
      "tok_embeddings.weight": "../escape.safetensors"
    }
  })json";
  const ConsolidatedIndexPlan plan_evil = parse_consolidated_index_95b(evil_index);
  assert(!plan_evil.ok);
}

void test_tekken_v15_header_validation() {
  const std::string valid_tekken = R"json({
    "config": {
      "version": "v15",
      "pattern": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+",
      "num_vocab_tokens": 261144,
      "default_vocab_size": 261144,
      "default_num_special_tokens": 1000
    },
    "special_tokens": [
      { "rank": 0, "token_str": "<unk>", "is_control": true },
      { "rank": 1, "token_str": "<s>", "is_control": true },
      { "rank": 2, "token_str": "</s>", "is_control": true },
      { "rank": 3, "token_str": "[INST]", "is_control": true },
      { "rank": 4, "token_str": "[/INST]", "is_control": true },
      { "rank": 35, "token_str": "[THINK]", "is_control": true },
      { "rank": 36, "token_str": "[/THINK]", "is_control": true }
    ],
    "vocab": [
      { "rank": 0, "token_bytes": "QQ==" },
      { "rank": 1, "token_bytes": "aGVsbG8=" }
    ]
  })json";

  const TekkenV15LoadResult res = parse_and_validate_tekken_v15(valid_tekken, /*validate_vocab_entries=*/true);
  assert(res.ok);
  assert(res.errors.empty());
  assert(res.header.version == "v15");
  assert(res.header.default_vocab_size == 261144U);
  assert(res.header.default_num_special_tokens == 1000U);
  assert(res.header.total_vocab_size == 262144U);
  assert(res.header.special_tokens_array_count == 7U);
  assert(res.header.vocab_array_count == 2U);
  assert(res.header.has_bos);
  assert(res.header.has_eos);
  assert(res.header.has_think_tokens);
  assert(res.header.has_inst_tokens);

  // Reject wrong version (v7) and wrong default_vocab_size (131072)
  const std::string bad_tekken = R"json({
    "config": {
      "version": "v7",
      "default_vocab_size": 130072,
      "default_num_special_tokens": 1000
    }
  })json";
  const TekkenV15LoadResult bad_res = parse_and_validate_tekken_v15(bad_tekken);
  assert(!bad_res.ok);
  assert(bad_res.errors.size() >= 3U);

  // Reject invalid base64 when validate_vocab_entries=true
  const std::string bad_b64_tekken = R"json({
    "config": {
      "version": "v15",
      "default_vocab_size": 261144,
      "default_num_special_tokens": 1000
    },
    "vocab": [
      { "rank": 0, "token_bytes": "!!!not_base64!!!" }
    ]
  })json";
  const TekkenV15LoadResult bad_b64 = parse_and_validate_tekken_v15(bad_b64_tekken, true);
  assert(!bad_b64.ok);
}

void test_prompt_last_row_plan_and_logit_equivalence() {
  // 1. Verify 95B 3.22 GB FP32 lm_head savings accounting at T=3072, V=262144, H=3072
  Caps caps{};
  assert(caps.prompt_last_row);
  assert(caps.preserve_full_hidden_for_mtp);

  std::string err;
  const auto plan_95b = PromptLastRowPlan::build(3072U, caps, kDim, kVocabSize, &err);
  assert(plan_95b.has_value());
  assert(plan_95b->projected_rows == 1U);
  assert(plan_95b->last_row_index == 3071U);
  assert(plan_95b->full_logits_fp32_bytes == 3221225472ULL);      // 3.22 GB
  assert(plan_95b->optimized_logits_fp32_bytes == 1048576ULL);    // 1 MiB
  assert(plan_95b->saved_logits_fp32_bytes == 3220176896ULL);     // ~3.22 GB saved
  assert(plan_95b->preserved_hidden_fp32_bytes == 37748736ULL);   // [1, 3072, 3072] FP32 for blk.40 MTP

  // 2. Verify numerical logit equivalence on the last prompt token vs full-sequence lm_head,
  //    and confirm [1, T, H] hidden states remain bit-for-bit intact for blk.40 MTP.
  constexpr uint32_t kT = 17U;
  constexpr uint32_t kH = 64U;
  constexpr uint32_t kV = 128U;

  const auto plan = PromptLastRowPlan::build(kT, caps, kH, kV, &err);
  assert(plan.has_value());
  assert(plan->projected_rows == 1U);
  assert(plan->last_row_index == kT - 1U);

  std::vector<float> hidden_1_T_H(static_cast<size_t>(kT) * static_cast<size_t>(kH));
  for (size_t i = 0; i < hidden_1_T_H.size(); ++i) {
    hidden_1_T_H[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.5f;
  }
  const std::vector<float> hidden_snapshot = hidden_1_T_H;

  std::vector<float> lm_head_V_H(static_cast<size_t>(kV) * static_cast<size_t>(kH));
  for (size_t i = 0; i < lm_head_V_H.size(); ++i) {
    lm_head_V_H[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.25f;
  }

  std::vector<float> last_row_logits;
  assert(plan->project_lm_head_last_row(
      hidden_1_T_H.data(), hidden_1_T_H.size(), lm_head_V_H.data(), lm_head_V_H.size(), last_row_logits, &err));
  assert(last_row_logits.size() == static_cast<size_t>(kV));

  std::vector<float> full_logits;
  assert(plan->project_lm_head_full_sequence(
      hidden_1_T_H.data(), hidden_1_T_H.size(), lm_head_V_H.data(), lm_head_V_H.size(), full_logits, &err));
  assert(full_logits.size() == static_cast<size_t>(kT) * static_cast<size_t>(kV));

  const size_t last_row_offset = static_cast<size_t>(kT - 1U) * static_cast<size_t>(kV);
  for (size_t v = 0; v < static_cast<size_t>(kV); ++v) {
    const float diff = std::fabs(last_row_logits[v] - full_logits[last_row_offset + v]);
    assert(diff <= 1e-6f);
  }

  // Full [1, T, H] hidden states must be completely intact for blk.40 MTP
  assert(hidden_1_T_H.size() == hidden_snapshot.size());
  assert(std::memcmp(hidden_1_T_H.data(),
                     hidden_snapshot.data(),
                     hidden_snapshot.size() * sizeof(float)) == 0);
}

void test_native_directory_discovery() {
  namespace fs = std::filesystem;
  const strata::nemochonk::test_util::ScopedTempDir tmp_guard("nemochonk_test_mistral_native_bundle");
  const fs::path& tmp_dir = tmp_guard.path();

  {
    std::ofstream ofs(tmp_dir / "params.json", std::ios::binary);
    ofs << R"json({
      "dim": 3072,
      "n_layers": 72,
      "head_dim": 256,
      "vocab_size": 262144,
      "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "shared_expert": true,
        "latent_size": 768
      },
      "wide_residual": { "hyper_connection_count": 3 },
      "gdp": { "householder_rank": 3, "conv_kernel": 4 },
      "dsa": { "indexer_top_k": 2048 }
    })json";
  }
  {
    std::ofstream ofs(tmp_dir / "consolidated.safetensors.index.json", std::ios::binary);
    ofs << R"json({
      "metadata": { "total_size": 52000000000, "vision_size": 1600000000 },
      "weight_map": {
        "tok_embeddings.weight": "consolidated-00001-of-00002.safetensors",
        "blk.40.mtp_linear.weight": "consolidated-00001-of-00002.safetensors",
        "vision_encoder.patch_conv.weight": "consolidated-00002-of-00002.safetensors"
      }
    })json";
  }
  {
    std::ofstream ofs(tmp_dir / "tekken.json", std::ios::binary);
    ofs << R"json({
      "config": {
        "version": "v15",
        "default_vocab_size": 261144,
        "default_num_special_tokens": 1000
      }
    })json";
  }

  ConsolidatedIndexOptions opts{};
  opts.no_vision = true;
  const MistralNativeBundle bundle = discover_and_load_mistral_native_dir(tmp_dir.string(), opts);
  assert(bundle.ok);
  assert(bundle.caps.prompt_last_row);
  assert(bundle.params_result.params.mtp.has_mtp_linear_weight);
  assert(bundle.params_result.params.mtp.mtp_linear_tensor_name == "blk.40.mtp_linear.weight");
  assert(bundle.index_plan.active_weight_bytes == 50400000000ULL);
  assert(bundle.index_plan.skipped_vision_weight_bytes == 1600000000ULL);
  assert(bundle.index_plan.skipped_vision_only_shards.size() == 1U);
  assert(bundle.tekken_result.header.total_vocab_size == 262144U);

}

} // namespace

int main() {
  test_valid_95b_params_json();
  test_reject_422b_and_malformed_params();
  test_consolidated_index_and_no_vision_skipping();
  test_tekken_v15_header_validation();
  test_prompt_last_row_plan_and_logit_equivalence();
  test_native_directory_discovery();
  std::cout << "test_mistral_params_loader: ALL PASS\n";
  return 0;
}

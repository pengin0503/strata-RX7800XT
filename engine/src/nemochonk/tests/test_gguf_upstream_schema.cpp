#include "nemochonk_test_util.hpp"
#include "nemochonk_gguf_upstream_schema.hpp"
#include "nemochonk_wide_residual_shortcut.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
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

#undef CHECK
#define CHECK(expr) check((expr), #expr, __LINE__)

using strata::nemochonk::test_util::ScopedTempDir;

void write_bytes_to_file(const std::string& path, const std::vector<uint8_t>& data) {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!data.empty()) {
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
  }
  ofs.flush();
}

void push_u8(std::vector<uint8_t>& b, uint8_t v) { b.push_back(v); }

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (unsigned i = 0; i < 4U; ++i) {
    b.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void push_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (unsigned i = 0; i < 8U; ++i) {
    b.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void push_f32(std::vector<uint8_t>& b, float v) {
  uint32_t bits = 0U;
  std::memcpy(&bits, &v, sizeof(float));
  push_u32(b, bits);
}

void push_gguf_string(std::vector<uint8_t>& b, std::string_view s) {
  push_u64(b, static_cast<uint64_t>(s.size()));
  for (char c : s) {
    b.push_back(static_cast<uint8_t>(c));
  }
}

void pad_to_alignment(std::vector<uint8_t>& b, uint64_t alignment) {
  const uint64_t rem = static_cast<uint64_t>(b.size()) % alignment;
  if (rem != 0ULL) {
    b.insert(b.end(), static_cast<size_t>(alignment - rem), uint8_t{0});
  }
}

std::vector<uint8_t> kv_string(std::string_view key, std::string_view val) {
  std::vector<uint8_t> b;
  push_gguf_string(b, key);
  push_u32(b, static_cast<uint32_t>(GgufValueType::String));
  push_gguf_string(b, val);
  return b;
}

std::vector<uint8_t> kv_u32(std::string_view key, uint32_t val) {
  std::vector<uint8_t> b;
  push_gguf_string(b, key);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Uint32));
  push_u32(b, val);
  return b;
}

std::vector<uint8_t> kv_f32(std::string_view key, float val) {
  std::vector<uint8_t> b;
  push_gguf_string(b, key);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Float32));
  push_f32(b, val);
  return b;
}

std::vector<uint8_t> kv_bool(std::string_view key, bool val) {
  std::vector<uint8_t> b;
  push_gguf_string(b, key);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Bool));
  push_u8(b, val ? uint8_t{1} : uint8_t{0});
  return b;
}

struct SyntheticTensorDef {
  std::string name;
  std::vector<uint64_t> dims = {4ULL};
  uint32_t ggml_type_id = 0U; // F32 (4 bytes/elem -> 16 bytes)
};

std::vector<uint8_t> build_synthetic_gguf(const std::vector<std::vector<uint8_t>>& encoded_kvs,
                                          const std::vector<SyntheticTensorDef>& tensors) {
  constexpr uint64_t kAlign = 32ULL;
  std::vector<uint8_t> buf;
  push_u32(buf, kGgufMagic);
  push_u32(buf, 3U);
  push_u64(buf, static_cast<uint64_t>(tensors.size()));
  push_u64(buf, static_cast<uint64_t>(encoded_kvs.size()));

  for (const auto& kv : encoded_kvs) {
    buf.insert(buf.end(), kv.begin(), kv.end());
  }

  std::vector<uint64_t> payload_sizes;
  std::vector<uint64_t> rel_offsets;
  payload_sizes.reserve(tensors.size());
  rel_offsets.reserve(tensors.size());
  uint64_t cur_off = 0ULL;
  for (const auto& t : tensors) {
    uint64_t elems = 1ULL;
    for (uint64_t d : t.dims) elems *= d;
    const uint64_t bytes = elems * 4ULL; // F32
    payload_sizes.push_back(bytes);
    rel_offsets.push_back(cur_off);
    cur_off += bytes;
    const uint64_t rem = cur_off % kAlign;
    if (rem != 0ULL) cur_off += (kAlign - rem);
  }

  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    push_gguf_string(buf, t.name);
    push_u32(buf, static_cast<uint32_t>(t.dims.size()));
    for (uint64_t d : t.dims) push_u64(buf, d);
    push_u32(buf, t.ggml_type_id);
    push_u64(buf, rel_offsets[i]);
  }

  pad_to_alignment(buf, kAlign);
  for (size_t i = 0; i < tensors.size(); ++i) {
    buf.insert(buf.end(), static_cast<size_t>(payload_sizes[i]), uint8_t{0});
    pad_to_alignment(buf, kAlign);
  }
  return buf;
}

std::vector<std::vector<uint8_t>> make_valid_upstream_kvs(
    std::string_view router_bias_space = "logit",
    uint32_t nextn_predict_layers = 0U,
    uint32_t ssm_householder_count = 3U) {
  return {
      kv_string(kUpstreamArchitectureKey, kUpstreamArchitectureValue),
      kv_u32(kKeyBlockCount, kUpstreamTrunkBlockCount),
      kv_string(kKeyRouterBiasSpace, router_bias_space),
      kv_f32(kKeySsmDecayMin, 1e-4f),
      kv_u32(kKeySsmConvKernel, kUpstreamSsmConvKernel),
      kv_u32(kKeySsmStateSize, kUpstreamSsmStateSize),
      kv_u32(kKeySsmGroupCount, kUpstreamSsmGroupCount),
      kv_u32(kKeySsmTimeStepRank, kUpstreamSsmTimeStepRank),
      kv_u32(kKeySsmInnerSize, kUpstreamSsmInnerSize),
      kv_u32(kKeySsmHouseholderCount, ssm_householder_count),
      kv_u32(kKeyHyperConnectionCount, kUpstreamHyperConnectionCount),
      kv_u32(kKeyMoeLatentSize, kUpstreamMoeLatentSize),
      kv_u32(kKeyExpertCount, kUpstreamExpertCount),
      kv_u32(kKeyExpertUsedCount, kUpstreamExpertUsedCount),
      kv_u32(kKeyExpertSharedCount, kUpstreamExpertSharedCount),
      kv_f32(kKeyExpertWeightsScale, kUpstreamExpertWeightsScale),
      kv_bool(kKeyExpertWeightsNorm, kUpstreamExpertWeightsNorm),
      kv_u32(kKeyNextnPredictLayers, nextn_predict_layers),
      kv_u32(kKeyIndexerHeadCount, kUpstreamIndexerHeadCount),
      kv_u32(kKeyIndexerKeyLength, kUpstreamIndexerKeyLength),
      kv_u32(kKeyIndexerTopK, kUpstreamIndexerTopK),
  };
}

void test_72_to_40_block_folding_and_moe_indices() {
  const UpstreamFoldedLayout trunk =
      fold_hybrid_pattern_to_upstream_blocks(kHybridPattern, /*include_builtin_mtp=*/false);
  CHECK(trunk.valid);
  CHECK(trunk.error.empty());
  CHECK(trunk.consumed_sublayers == 72U);
  CHECK(trunk.trunk_block_count == 40U);
  CHECK(trunk.blocks.size() == 40U);
  CHECK(!trunk.has_builtin_mtp_block);

  // Exact counts: 32 GDP + 8 DSA; 4 dense FFN + 28 MoE FFN + 8 mixer-only.
  CHECK(trunk.gdp_block_count == 32U);
  CHECK(trunk.dsa_block_count == 8U);
  CHECK(trunk.dense_ffn_block_count == 4U);
  CHECK(trunk.moe_ffn_block_count == 28U);
  CHECK(trunk.mixer_only_block_count == 8U);
  CHECK(trunk.gdp_block_count + trunk.dsa_block_count == 40U);
  CHECK(trunk.dense_ffn_block_count + trunk.moe_ffn_block_count + trunk.mixer_only_block_count ==
        40U);

  // Verify exact indices of all 28 MoE blocks.
  CHECK(trunk.moe_block_ids.size() == kCanonicalUpstreamMoeBlockIds.size());
  for (size_t i = 0; i < kCanonicalUpstreamMoeBlockIds.size(); ++i) {
    CHECK(trunk.moe_block_ids[i] == kCanonicalUpstreamMoeBlockIds[i]);
    CHECK(trunk.blocks[kCanonicalUpstreamMoeBlockIds[i]].is_moe());
  }

  // Verify exact indices of 8 DSA, 4 Dense, and 8 mixer-only blocks.
  CHECK(trunk.dsa_block_ids.size() == kCanonicalUpstreamDsaBlockIds.size());
  for (size_t i = 0; i < kCanonicalUpstreamDsaBlockIds.size(); ++i) {
    CHECK(trunk.dsa_block_ids[i] == kCanonicalUpstreamDsaBlockIds[i]);
    CHECK(trunk.blocks[kCanonicalUpstreamDsaBlockIds[i]].is_dsa());
    CHECK(trunk.blocks[kCanonicalUpstreamDsaBlockIds[i]].is_moe());
  }

  CHECK(trunk.dense_block_ids.size() == kCanonicalUpstreamDenseBlockIds.size());
  for (size_t i = 0; i < kCanonicalUpstreamDenseBlockIds.size(); ++i) {
    CHECK(trunk.dense_block_ids[i] == kCanonicalUpstreamDenseBlockIds[i]);
    CHECK(trunk.blocks[kCanonicalUpstreamDenseBlockIds[i]].is_dense());
    CHECK(trunk.blocks[kCanonicalUpstreamDenseBlockIds[i]].is_gdp());
  }

  CHECK(trunk.mixer_only_block_ids.size() == kCanonicalUpstreamMixerOnlyBlockIds.size());
  for (size_t i = 0; i < kCanonicalUpstreamMixerOnlyBlockIds.size(); ++i) {
    CHECK(trunk.mixer_only_block_ids[i] == kCanonicalUpstreamMixerOnlyBlockIds[i]);
    CHECK(trunk.blocks[kCanonicalUpstreamMixerOnlyBlockIds[i]].is_mixer_only());
    CHECK(trunk.blocks[kCanonicalUpstreamMixerOnlyBlockIds[i]].is_gdp());
  }

  // Verify sublayer -> folded block mapping covers all 72 sublayers monotonically.
  CHECK(trunk.sublayer_to_block_id.size() == 72U);
  CHECK(trunk.sublayer_to_block_id[0] == 0U);
  CHECK(trunk.sublayer_to_block_id[1] == 0U);
  CHECK(trunk.sublayer_to_block_id[4] == 2U); // mixer-only M before first *E
  CHECK(trunk.sublayer_to_block_id[5] == 3U); // first DSA *
  CHECK(trunk.sublayer_to_block_id[6] == 3U); // first MoE E
  CHECK(trunk.sublayer_to_block_id[71] == 39U);

  // Verify optional built-in MTP block blk.40 (*E).
  const UpstreamFoldedLayout with_mtp =
      fold_hybrid_pattern_to_upstream_blocks(kHybridPattern, /*include_builtin_mtp=*/true);
  CHECK(with_mtp.valid);
  CHECK(with_mtp.has_builtin_mtp_block);
  CHECK(with_mtp.trunk_block_count == 40U);
  CHECK(with_mtp.blocks.size() == 41U);
  CHECK(with_mtp.blocks[40].block_id == 40U);
  CHECK(with_mtp.blocks[40].is_mtp);
  CHECK(with_mtp.blocks[40].is_dsa());
  CHECK(with_mtp.blocks[40].is_moe());

  // Invalid pattern rejection (leading FFN token, truncated pattern).
  CHECK(!fold_hybrid_pattern_to_upstream_blocks("-M*E").valid);
  CHECK(!fold_hybrid_pattern_to_upstream_blocks("M-M-").valid);
  CHECK(!fold_hybrid_pattern_to_upstream_blocks("").valid);
}

void test_upstream_tensor_name_catalog() {
  // Global / head tensors.
  {
    const auto m = classify_upstream_tensor_name("hc_head_read.weight");
    CHECK(m.matched);
    CHECK(m.kind == UpstreamTensorKind::HcHeadRead);
    CHECK(!m.block_id.has_value());
  }
  CHECK(classify_upstream_tensor_name("token_embd.weight").kind ==
        UpstreamTensorKind::TokenEmbedding);
  CHECK(classify_upstream_tensor_name("output_norm.weight").kind ==
        UpstreamTensorKind::OutputNorm);
  CHECK(classify_upstream_tensor_name("output.weight").kind == UpstreamTensorKind::OutputLmHead);

  // Hyper-connection per-block tensors.
  for (std::string_view s : kUpstreamHcBlockSuffixes) {
    const std::string name = make_upstream_block_tensor_name(7U, s);
    const auto m = classify_upstream_tensor_name(name);
    CHECK(m.matched);
    CHECK(m.block_id.has_value() && *m.block_id == 7U);
  }
  CHECK(classify_upstream_tensor_name("blk.3.hc_moe_read.weight").kind ==
        UpstreamTensorKind::HcMoeRead);

  // MoE tensors.
  for (std::string_view s : kUpstreamMoeBlockSuffixes) {
    const std::string name = make_upstream_block_tensor_name(12U, s);
    const auto m = classify_upstream_tensor_name(name);
    CHECK(m.matched);
    CHECK(m.block_id.has_value() && *m.block_id == 12U);
  }
  CHECK(classify_upstream_tensor_name("blk.3.ffn_pre_exp_norm.weight").kind ==
        UpstreamTensorKind::MoePreExpNorm);
  CHECK(classify_upstream_tensor_name("blk.3.ffn_routed_norm.weight").kind ==
        UpstreamTensorKind::MoeRoutedNorm);
  CHECK(classify_upstream_tensor_name("blk.3.moe_latent_down.weight").kind ==
        UpstreamTensorKind::MoeLatent);
  CHECK(classify_upstream_tensor_name("blk.3.moe_latent_up.weight").kind ==
        UpstreamTensorKind::MoeLatent);
  {
    const auto up = classify_upstream_tensor_name("blk.37.ffn_up_exps.weight");
    const auto dn = classify_upstream_tensor_name("blk.37.ffn_down_exps.weight");
    CHECK(up.matched && up.is_routed_expert && up.kind == UpstreamTensorKind::MoeRoutedExps);
    CHECK(dn.matched && dn.is_routed_expert && dn.kind == UpstreamTensorKind::MoeRoutedExps);
  }
  {
    const auto su = classify_upstream_tensor_name("blk.37.ffn_up_shexp.weight");
    const auto sd = classify_upstream_tensor_name("blk.37.ffn_down_shexp.weight");
    CHECK(su.matched && !su.is_routed_expert && su.kind == UpstreamTensorKind::MoeSharedExp);
    CHECK(sd.matched && !sd.is_routed_expert && sd.kind == UpstreamTensorKind::MoeSharedExp);
  }

  // DSA indexer tensors (`blk.{bid}.indexer_{attn_k,attn_q_b,proj,k_norm,q_norm}.*`).
  const std::vector<std::string> indexer_names = {
      "blk.3.indexer_attn_k.weight",
      "blk.3.indexer_attn_q_b.weight",
      "blk.3.indexer_proj.weight",
      "blk.3.indexer_k_norm.weight",
      "blk.3.indexer_k_norm.bias",
      "blk.3.indexer_q_norm.weight",
  };
  for (const auto& n : indexer_names) {
    const auto m = classify_upstream_tensor_name(n);
    CHECK(m.matched);
    CHECK(m.kind == UpstreamTensorKind::DsaIndexer);
  }

  // GDP / SSM tensors (`blk.{bid}.ssm_{conv1d,alpha,beta,a,dt,norm}.*`).
  const std::vector<std::string> ssm_names = {
      "blk.0.ssm_conv1d.weight",
      "blk.0.ssm_conv1d.bias",
      "blk.0.ssm_alpha.weight",
      "blk.0.ssm_beta.weight",
      "blk.0.ssm_a",
      "blk.0.ssm_a.weight",
      "blk.0.ssm_dt.bias",
      "blk.0.ssm_norm.weight",
  };
  for (const auto& n : ssm_names) {
    const auto m = classify_upstream_tensor_name(n);
    CHECK(m.matched);
    CHECK(m.kind == UpstreamTensorKind::GdpSsm);
  }

  // Built-in MTP blk.40.nextn.* tensors (#35052).
  for (std::string_view mtp_t : kRequiredBuiltinMtpTensors) {
    const auto m = classify_upstream_tensor_name(mtp_t);
    CHECK(m.matched);
    CHECK(m.kind == UpstreamTensorKind::MtpNextn);
    CHECK(m.is_mtp_block);
    CHECK(m.block_id.has_value() && *m.block_id == 40U);
  }
  // nextn tensors on non-40 blocks must NOT match MtpNextn.
  CHECK(!classify_upstream_tensor_name("blk.39.nextn.eh_proj.weight").matched);
  // Unknown tensor rejected.
  CHECK(!classify_upstream_tensor_name("blk.3.bogus_tensor.weight").matched);
  CHECK(!classify_upstream_tensor_name("blk.abc.ssm_norm.weight").matched);
}

void test_validator_metadata_and_mtp_classification(const ScopedTempDir& dir) {
  // Case 1: Valid #35052 GGUF with built-in MTP blk.40 and router_bias_space = "score".
  {
    std::vector<SyntheticTensorDef> tensors = {
        {"token_embd.weight"},
        {"output_norm.weight"},
        {"output.weight"},
        {"hc_head_read.weight"},
        {"blk.0.ssm_conv1d.weight"},
        {"blk.3.indexer_attn_k.weight"},
        {"blk.3.ffn_up_exps.weight"},
        {"blk.3.ffn_down_exps.weight"},
        {"blk.40.nextn.eh_proj.weight"},
        {"blk.40.nextn.enorm.weight"},
        {"blk.40.nextn.hnorm.weight"},
        {"blk.40.nextn.shared_head_norm.weight"},
        {"blk.40.ffn_up_exps.weight"},
    };
    const std::string path = dir.file("valid_builtin_mtp.gguf");
    write_bytes_to_file(path, build_synthetic_gguf(make_valid_upstream_kvs("score", 1U, 3U),
                                                   tensors));
    GgufReader reader;
    std::string err;
    CHECK(reader.open_and_parse(path, &err));

    UpstreamValidationOptions opts;
    opts.reject_unknown_tensors = true;
    const auto res = validate_upstream_nemochonk_gguf(reader, opts);
    CHECK(res.valid);
    CHECK(res.errors.empty());
    CHECK(res.router_bias_space == RouterBiasSpace::Score);
    const float logits[]={1,0}, bias[]={0,.5f};
    UpstreamRouterConfig rc;rc.top_k=1;rc.routed_scale=1;rc.bias_space=res.router_bias_space;
    auto r=route_top10_upstream(logits,bias,2,rc);
    CHECK(r.valid && r.expert_ids[0]==1 && r.weights[0]==1);
    rc.bias_space=parse_router_bias_space("logit");r=route_top10_upstream(logits,bias,2,rc);
    CHECK(r.valid && r.expert_ids[0]==0 && r.weights[0]==1);
    rc.top_k=2;rc.bias_space=RouterBiasSpace::Score;r=route_top10_upstream(logits,bias,2,rc);
    CHECK(r.valid && r.expert_ids[0]==1 && std::abs(r.weights[0]-.5f/(safe_sigmoid(1)+.5f))<1e-6f);
    rc.bias_space=parse_router_bias_space("unknown");CHECK(!route_top10_upstream(logits,bias,2,rc).valid);

    CHECK(res.nextn_predict_layers == 1U);
    CHECK(res.ssm_householder_count == 3U);
    CHECK(res.has_all_builtin_mtp_nextn_tensors);
    CHECK(res.builtin_mtp_nextn_tensor_count == 4U);
    CHECK(res.mtp_status == UpstreamMtpStatus::BuiltinBlk40Present);
    CHECK(res.observed_moe_block_ids.size() == 1U && res.observed_moe_block_ids[0] == 3U);
  }

  // Case 2: Valid #35028 trunk-only GGUF (nextn_predict_layers = 0, no blk.40) -> MtpAbsent,
  // and with mtp_requested = true -> SeparateMtpDraftNeeded.
  {
    std::vector<SyntheticTensorDef> tensors = {
        {"hc_head_read.weight"},
        {"blk.0.hc_attn_read.weight"},
        {"blk.3.ffn_up_exps.weight"},
    };
    const std::string path = dir.file("valid_trunk_only.gguf");
    write_bytes_to_file(path, build_synthetic_gguf(make_valid_upstream_kvs("logit", 0U, 3U),
                                                   tensors));
    GgufReader reader;
    CHECK(reader.open_and_parse(path));

    const auto res_absent = validate_upstream_nemochonk_gguf(reader);
    CHECK(res_absent.valid);
    CHECK(res_absent.router_bias_space == RouterBiasSpace::Logit);
    CHECK(res_absent.mtp_status == UpstreamMtpStatus::MtpAbsent);

    UpstreamValidationOptions req_mtp_opts;
    req_mtp_opts.mtp_requested = true;
    const auto res_sep = validate_upstream_nemochonk_gguf(reader, req_mtp_opts);
    CHECK(res_sep.valid);
    CHECK(res_sep.mtp_status == UpstreamMtpStatus::SeparateMtpDraftNeeded);
  }

  // Case 3: nextn_predict_layers = 1 declared without blk.40.nextn.* -> SeparateMtpDraftNeeded.
  {
    std::vector<SyntheticTensorDef> tensors = {
        {"hc_head_read.weight"},
        {"blk.3.ffn_up_exps.weight"},
    };
    const std::string path = dir.file("separate_mtp_needed.gguf");
    write_bytes_to_file(path, build_synthetic_gguf(make_valid_upstream_kvs("logit", 1U, 3U),
                                                   tensors));
    GgufReader reader;
    CHECK(reader.open_and_parse(path));

    const auto res = validate_upstream_nemochonk_gguf(reader);
    CHECK(res.valid);
    CHECK(!res.has_all_builtin_mtp_nextn_tensors);
    CHECK(res.mtp_status == UpstreamMtpStatus::SeparateMtpDraftNeeded);
    CHECK(!res.warnings.empty());
  }
}

void test_validator_rejections(const ScopedTempDir& dir) {
  // 1. Reject invalid router_bias_space (neither "logit" nor "score").
  {
    const std::string path = dir.file("bad_router_bias_space.gguf");
    write_bytes_to_file(path, build_synthetic_gguf(make_valid_upstream_kvs("softmax", 0U, 3U),
                                                   {{"hc_head_read.weight"}}));
    GgufReader reader;
    CHECK(reader.open_and_parse(path));
    const auto res = validate_upstream_nemochonk_gguf(reader);
    CHECK(!res.valid);
    CHECK(res.router_bias_space == RouterBiasSpace::Invalid);
    CHECK(!res.errors.empty());
  }

  // 2. Reject invalid ssm_householder_count != 3 (test both 2 and 4).
  for (uint32_t bad_hh : {0U, 2U, 4U}) {
    const std::string path = dir.file("bad_householder_" + std::to_string(bad_hh) + ".gguf");
    write_bytes_to_file(path, build_synthetic_gguf(make_valid_upstream_kvs("logit", 0U, bad_hh),
                                                   {{"hc_head_read.weight"}}));
    GgufReader reader;
    CHECK(reader.open_and_parse(path));
    const auto res = validate_upstream_nemochonk_gguf(reader);
    CHECK(!res.valid);
    CHECK(res.ssm_householder_count == bad_hh);
    CHECK(!res.errors.empty());
  }

  // 3. Reject invalid nextn_predict_layers > 1.
  {
    const std::string path = dir.file("bad_nextn.gguf");
    write_bytes_to_file(path, build_synthetic_gguf(make_valid_upstream_kvs("logit", 2U, 3U),
                                                   {{"hc_head_read.weight"}}));
    GgufReader reader;
    CHECK(reader.open_and_parse(path));
    const auto res = validate_upstream_nemochonk_gguf(reader);
    CHECK(!res.valid);
  }

  // 4. Reject wrong general.architecture.
  {
    auto kvs = make_valid_upstream_kvs("logit", 0U, 3U);
    kvs[0] = kv_string(kUpstreamArchitectureKey, "llama");
    const std::string path = dir.file("bad_arch.gguf");
    write_bytes_to_file(path, build_synthetic_gguf(kvs, {{"hc_head_read.weight"}}));
    GgufReader reader;
    CHECK(reader.open_and_parse(path));
    const auto res = validate_upstream_nemochonk_gguf(reader);
    CHECK(!res.valid);
  }

  // 5. Reject out-of-range block index (blk.41.*).
  {
    const std::string path = dir.file("bad_blk41.gguf");
    write_bytes_to_file(path, build_synthetic_gguf(make_valid_upstream_kvs("logit", 1U, 3U),
                                                   {{"blk.41.hc_attn_read.weight"}}));
    GgufReader reader;
    CHECK(reader.open_and_parse(path));
    const auto res = validate_upstream_nemochonk_gguf(reader);
    CHECK(!res.valid);
  }
}

} // namespace

int main() {
  ScopedTempDir dir("nemochonk_test_gguf_upstream_schema");
  test_72_to_40_block_folding_and_moe_indices();
  test_upstream_tensor_name_catalog();
  test_validator_metadata_and_mtp_classification(dir);
  test_validator_rejections(dir);

  if (g_failures > 0) {
    std::cerr << "FAILED with " << g_failures << " assertion(s)\n";
    return 1;
  }
  std::cout << "PASS: test_gguf_upstream_schema\n";
  return 0;
}

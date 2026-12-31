#include "nemochonk_test_util.hpp"
#include "nemochonk_checkpoint_loader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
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

#undef CHECK
#define CHECK(expr) check((expr), #expr, __LINE__)

void write_le_u32(std::vector<uint8_t>& buf, uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) {
    buf.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void write_le_u64(std::vector<uint8_t>& buf, uint64_t v) {
  for (unsigned i = 0; i < 8; ++i) {
    buf.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void write_gguf_str(std::vector<uint8_t>& buf, std::string_view s) {
  write_le_u64(buf, static_cast<uint64_t>(s.size()));
  for (char c : s) buf.push_back(static_cast<uint8_t>(c));
}

void test_qscale_e4m3_grid_guard() {
  // Valid FP8 E4M3 grid marker: max|W| = 0.112, qscale = 0.00025 (1/4000) -> ratio = 448.0
  const float max_abs_w = 0.112f;
  const float qscale = 0.00025f;
  const auto insp = inspect_trunk_qscale_weight(max_abs_w, qscale);
  CHECK(insp.valid_e4m3_grid_marker);
  CHECK(std::fabs(insp.observed_ratio - 448.0f) < 1e-3f);
  CHECK(insp.recommended_mode == TrunkScaleMode::E4M3GridRoundOnly);

  // Exact grid endpoint: must preserve magnitude (0.112), NEVER multiply W * qscale (~0.000028)
  const float rounded_max = round_trunk_bf16_to_e4m3_grid(max_abs_w, qscale);
  CHECK(std::fabs(rounded_max - max_abs_w) < 1e-6f);
  CHECK(rounded_max > max_abs_w * 0.5f); // would fail catastrophically if multiplied by 1/4000

  // Intermediate value: w = 0.0561 -> w/qscale = 224.4 -> E4M3 snaps to 224.0 -> 224.0 * 0.00025 = 0.056
  const float rounded_mid = round_trunk_bf16_to_e4m3_grid(0.0561f, qscale);
  CHECK(std::fabs(rounded_mid - 0.056f) < 1e-6f);

  // Negative value symmetry
  const float rounded_neg = round_trunk_bf16_to_e4m3_grid(-0.0561f, qscale);
  CHECK(std::fabs(rounded_neg + 0.056f) < 1e-6f);

  // Value above 448 * qscale saturates cleanly at +448 * qscale
  const float rounded_sat = round_trunk_bf16_to_e4m3_grid(0.500f, qscale);
  CHECK(std::fabs(rounded_sat - 448.0f * qscale) < 1e-6f);

  // Zero and subnormal handling
  CHECK(round_trunk_bf16_to_e4m3_grid(0.0f, qscale) == 0.0f);
  const float sub_w = (3.0f / 512.0f) * qscale;
  const float rounded_sub = round_trunk_bf16_to_e4m3_grid(sub_w, qscale);
  CHECK(std::fabs(rounded_sub - sub_w) < 1e-9f);

  // Invalid inputs rejected
  CHECK(std::isnan(round_trunk_bf16_to_e4m3_grid(0.1f, 0.0f)));
  CHECK(std::isnan(round_trunk_bf16_to_e4m3_grid(0.1f, -0.001f)));
  CHECK(std::isnan(round_trunk_bf16_to_e4m3_grid(std::numeric_limits<float>::infinity(), qscale)));

  // Bad ratio rejected by inspector
  const auto bad_insp = inspect_trunk_qscale_weight(0.112f, 0.112f); // ratio 1.0 != 448
  CHECK(!bad_insp.valid_e4m3_grid_marker);
  const auto neg_insp = inspect_trunk_qscale_weight(-0.112f, qscale);
  CHECK(!neg_insp.valid_e4m3_grid_marker);

  // Checked wrapper explicitly rejects InvalidMultiplyScale (the "O le le le..." bug)
  float out_w = 0.0f;
  std::string err;
  CHECK(!round_trunk_bf16_to_e4m3_grid_checked(
      max_abs_w, qscale, TrunkScaleMode::InvalidMultiplyScale, out_w, &err));
  CHECK(err.find("O le le le") != std::string::npos);

  CHECK(round_trunk_bf16_to_e4m3_grid_checked(
      max_abs_w, qscale, TrunkScaleMode::E4M3GridRoundOnly, out_w, &err));
  CHECK(std::fabs(out_w - max_abs_w) < 1e-6f);

  CHECK(round_trunk_bf16_to_e4m3_grid_checked(
      0.12345f, qscale, TrunkScaleMode::PreConvertedDirect, out_w, &err));
  CHECK(std::fabs(out_w - 0.12345f) < 1e-6f);
}

void test_overflow_and_strict_parsing() {
  bool ovf = false;
  CHECK(checked_add_u64(std::numeric_limits<uint64_t>::max(), 1ULL, &ovf) ==
        std::numeric_limits<uint64_t>::max());
  CHECK(ovf);

  ovf = false;
  CHECK(checked_mul_u64(1ULL << 40U, 1ULL << 30U, &ovf) ==
        std::numeric_limits<uint64_t>::max());
  CHECK(ovf);

  uint64_t u64 = 0;
  CHECK(parse_u64_strict("262144", u64) && u64 == 262144ULL);
  CHECK(!parse_u64_strict("-1", u64));
  CHECK(!parse_u64_strict(" 123", u64));
  CHECK(!parse_u64_strict("123abc", u64));
  CHECK(!parse_u64_strict("", u64));
  CHECK(!parse_u64_strict("99999999999999999999999999999", u64));

  uint32_t u32 = 0;
  CHECK(parse_u32_strict("72", u32) && u32 == 72U);
  CHECK(!parse_u32_strict("5000000000", u32));

  // Shared packed payload and allocation alignment, including alignment
  // that is not a power of two and a valid UINT64_MAX payload whose
  // allocation length would overflow. Preserve the allocation API's
  // sticky overflow convention.
  QuantFormatSpec fmt{"future_exact_long_name",256,4375,0,96,true,true,true,140};
  bool overflow=false;
  CHECK(packed_weight_payload_bytes(257,fmt,&overflow)==280 && !overflow);
  CHECK(align_packed_weight_bytes(280,fmt.alignment_bytes,&overflow)==288 && !overflow);
  CHECK(packed_weight_bytes(257,fmt,&overflow)==288 && !overflow);
  fmt.exact_block_bytes=0;
  fmt.block_size=128;
  fmt.bits_per_weight_x1000=2500;
  fmt.scale_bytes_per_block=4;
  CHECK(packed_weight_payload_bytes(129,fmt,&overflow)==88 && !overflow);
  CHECK(packed_weight_bytes(129,fmt,&overflow)==96 && !overflow);
  fmt.block_size=1;fmt.exact_block_bytes=1;fmt.alignment_bytes=2;
  CHECK(packed_weight_payload_bytes(UINT64_MAX,fmt,&overflow)==UINT64_MAX && !overflow);
  CHECK(packed_weight_bytes(UINT64_MAX,fmt,&overflow)==UINT64_MAX && overflow);
  CHECK(packed_weight_bytes(0,fmt,&overflow)==0 && overflow);

  // Tensor extent overflow checks
  QuantCodecRegistry reg;
  TensorExtent huge_shape{};
  huge_shape.name = "bad.huge_shape";
  huge_shape.dtype_or_codec = "BF16";
  huge_shape.shape = {1ULL << 34U, 1ULL << 34U};
  auto r1 = validate_tensor_extent(huge_shape, reg, 1024ULL);
  CHECK(!r1.valid && r1.overflow_detected);

  TensorExtent huge_offset{};
  huge_offset.name = "bad.huge_offset";
  huge_offset.dtype_or_codec = "BF16";
  huge_offset.shape = {16, 16};
  huge_offset.data_offset = std::numeric_limits<uint64_t>::max() - 16ULL;
  huge_offset.data_size = 512ULL;
  auto r2 = validate_tensor_extent(huge_offset, reg, std::numeric_limits<uint64_t>::max());
  CHECK(!r2.valid && r2.overflow_detected);

  TensorExtent truncated{};
  truncated.name = "bad.truncated";
  truncated.dtype_or_codec = "BF16";
  truncated.shape = {16, 16}; // expects 512B
  truncated.data_offset = 0;
  truncated.data_size = 256;
  auto r3 = validate_tensor_extent(truncated, reg, 4096ULL);
  CHECK(!r3.valid && !r3.overflow_detected);
}

void test_mistral_safetensors_validation_and_io() {
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "nemochonk_test_mistral_ckpt";
  std::filesystem::create_directories(tmp_dir);

  const std::string params_json = std::string(R"({
    "hybrid_pattern": ")") + std::string(kHybridPattern) + R"(",
    "dim": 3072,
    "hidden_dim": 12288,
    "vocab_size": 262144,
    "n_layers": 72,
    "tied_embeddings": false,
    "rope_theta": 10000.0,
    "mtp_layers": 1,
    "moe": {
      "num_experts": 512,
      "num_experts_per_tok": 10,
      "num_shared_experts": 1
    }
  })";

  const std::string index_json = R"({
    "metadata": { "total_size": 95200000000 },
    "weight_map": {
      "tok_embeddings.weight": "consolidated-00001-of-00012.safetensors",
      "layers.0.attention.wq.weight": "consolidated-00001-of-00012.safetensors",
      "layers.0.attention.wq.qscale_weight": "consolidated-00001-of-00012.safetensors",
      "layers.67.feed_forward.experts.0.w1.weight": "consolidated-00011-of-00012.safetensors",
      "mtp.0.norm.weight": "consolidated-00012-of-00012.safetensors",
      "output.weight": "consolidated-00012-of-00012.safetensors"
    }
  })";

  const std::string tekken_json = R"({
    "config": {
      "version": "v15",
      "default_vocab_size": 262144,
      "default_num_special_tokens": 1000
    },
    "special_tokens": [
      { "rank": 35, "token_str": "[THINK]" },
      { "rank": 36, "token_str": "[/THINK]" }
    ]
  })";

  {
    std::ofstream(tmp_dir / "params.json") << params_json;
    std::ofstream(tmp_dir / "consolidated.safetensors.index.json") << index_json;
    std::ofstream(tmp_dir / "tekken.json") << tekken_json;
  }

  auto res = inspect_mistral_checkpoint_dir(tmp_dir.string(), TrunkScaleMode::E4M3GridRoundOnly);
  CHECK(res.valid);
  CHECK(res.pattern_summary.valid);
  CHECK(res.pattern_summary.total == 72U);
  CHECK(res.pattern_summary.gdp == 32U);
  CHECK(res.pattern_summary.dsa == 8U);
  CHECK(res.pattern_summary.moe == 28U);
  CHECK(res.pattern_summary.dense == 4U);
  CHECK(res.qscale_weight_tensors == 1U);
  CHECK(res.unique_shards == 3U);
  CHECK(res.has_embeddings && res.has_lm_head && res.has_mtp);
  CHECK(res.required_trunk_scale_mode == TrunkScaleMode::E4M3GridRoundOnly);

  // Passing forbidden InvalidMultiplyScale must fail validation
  auto bad_scale = inspect_mistral_checkpoint_dir(tmp_dir.string(), TrunkScaleMode::InvalidMultiplyScale);
  CHECK(!bad_scale.valid);

  // Synthetic binary .safetensors header test
  const std::string st_header =
      R"({"layers.0.attention.wq.weight":{"dtype":"BF16","shape":[8,8],"data_offsets":[0,128]},)"
      R"("layers.0.attention.wq.qscale_weight":{"dtype":"F32","shape":[],"data_offsets":[128,132]}})";
  const std::filesystem::path st_path = tmp_dir / "test_shard.safetensors";
  {
    std::vector<uint8_t> bytes;
    write_le_u64(bytes, static_cast<uint64_t>(st_header.size()));
    bytes.insert(bytes.end(), st_header.begin(), st_header.end());
    bytes.resize(bytes.size() + 132U, 0U);
    std::ofstream ofs(st_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }

  std::vector<TensorExtent> tensors;
  uint64_t data_sz = 0;
  std::string err;
  CHECK(parse_safetensors_file_header(st_path.string(), tensors, data_sz, &err));
  CHECK(tensors.size() == 2U);
  CHECK(data_sz == 132ULL);

  QuantCodecRegistry reg;
  for (const auto& t : tensors) {
    const auto tv = validate_tensor_extent(t, reg, data_sz);
    CHECK(tv.valid);
  }

  // Known primitive byte extents must be valid before any metadata is
  // published to a placement caller. Zero-sized shapes must not overflow.
  const auto write_shard = [&](const std::string& header, size_t payload) {
    std::vector<uint8_t> bytes;
    write_le_u64(bytes, header.size());
    bytes.insert(bytes.end(), header.begin(),header.end());
    bytes.resize(bytes.size()+payload);
    std::ofstream ofs(st_path,std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
  };
  write_shard(R"({"a":{"dtype":"F32","shape":[2048],"data_offsets":[0,4]}})",4);
  CHECK(!parse_safetensors_file_header(st_path.string(),tensors,data_sz,&err));
  CHECK(tensors.empty() && data_sz==0);
  write_shard(R"({"__metadata__":4})",0);
  CHECK(!parse_safetensors_file_header(st_path.string(),tensors,data_sz,&err));
  write_shard(R"({"":{"dtype":"F32","shape":[],"data_offsets":[0,4]}})",4);
  CHECK(!parse_safetensors_file_header(st_path.string(),tensors,data_sz,&err));
  uint64_t zero=42;
  CHECK(checked_tensor_num_elements({UINT64_MAX,UINT64_MAX,0},zero) && zero==0);

  // Wrong tekken version / vocab rejected
  TekkenMetadata bad_tekken{};
  bad_tekken.version = "v7";
  bad_tekken.vocab_size = 131072;
  MistralParamsMetadata parsed_params{};
  SafetensorsIndexMetadata parsed_index{};
  CHECK(parse_mistral_params_json(params_json, parsed_params));
  CHECK(parse_safetensors_index_json(index_json, parsed_index));
  auto bad_tok_res = validate_mistral_checkpoint(parsed_params, parsed_index, bad_tekken);
  CHECK(!bad_tok_res.valid);
  CHECK(bad_tok_res.errors.size() >= 2U);

}

void test_checkpoint_json_plain_spans_and_index_transfer() {
  // Walk every possible quote/backslash/control/ordinary byte over
  // different word boundaries. The previous parser accepts raw high
  // bytes unchanged; this optimization does not add UTF-8 policy.
  for(size_t off=0;off<24;++off) for(unsigned byte=0;byte<256;++byte) {
    const std::string value=std::string(off,'a')+static_cast<char>(byte)+std::string(25,'z');
    detail::JsonValue parsed;
    std::string err;
    const auto json="\""+value+"\"";
    const bool expected=byte>=32 && byte!='"' && byte!='\\';
    CHECK(detail::MiniJsonParser(json).parse(parsed,&err)==expected);
    if(expected) CHECK(parsed.str_val==value);
  }
  for(const std::string prefix : {"", "a", "12345678", "abcdefghijklmnop"}) {
    detail::JsonValue parsed;
    const std::string json="\""+prefix+"\\uD83D\\uDE80\\n\\t\\\"\\\\end\"";
    CHECK(detail::MiniJsonParser(json).parse(parsed));
    CHECK(parsed.str_val==prefix+"\xF0\x9F\x9A\x80\n\t\"\\end");
    CHECK(!detail::MiniJsonParser("\""+prefix+"\\uD800\"").parse(parsed));
    CHECK(!detail::MiniJsonParser("\""+prefix+"\\u0000\"").parse(parsed));
  }
  SafetensorsIndexMetadata index;
  const auto good=R"({"metadata":{"total_size":42},"weight_map":{"model.layers.00001.expert.123.weight":"model-00001-of-00002.safetensors","model.layers.00002.expert.456.weight":"model-00002-of-00002.safetensors"}})";
  CHECK(parse_safetensors_index_json(good,index));
  CHECK(index.declared_total_size==42 && index.weight_map.size()==2);
  CHECK(index.weight_map.at("model.layers.00001.expert.123.weight")=="model-00001-of-00002.safetensors");
  CHECK(index.weight_map.at("model.layers.00002.expert.456.weight")=="model-00002-of-00002.safetensors");
  for(const auto invalid : {R"({"weight_map":{"a":"../x"}})",R"({"weight_map":{"a":""}})",R"({"weight_map":{"a":"x","a":"y"}})",R"({"weight_map":{"a":2}})"})
    CHECK(!parse_safetensors_index_json(invalid,index));
  for(const auto invalid : {
      R"({"weight_map":{"a":"C:relative"}})",
      R"({"weight_map":{"a":"CON"}})",
      R"({"weight_map":{"":"file.safetensors"}})",
      R"({"metadata":{"total_size":-1},"weight_map":{"a":"file.safetensors"}})",
      R"({"metadata":{"total_size":"bad"},"weight_map":{"a":"file.safetensors"}})",
      R"({"metadata":1,"weight_map":{"a":"file.safetensors"}})"}) {
    CHECK(!parse_safetensors_index_json(invalid,index));
    CHECK(index.declared_total_size==42 && index.weight_map.size()==2);
  }
  CHECK(parse_safetensors_index_json(R"({"weight_map":{"new":"file.safetensors"}})",index));
  CHECK(index.weight_map.size()==1 && index.weight_map.at("new")=="file.safetensors");
}

void test_folded_gguf_feed_forward_lengths() {
  const test_util::ScopedTempDir dir("nemochonk_folded_checkpoint");
  const auto path = dir.file("folded.gguf");
  auto write_header = [&](uint32_t blocks, uint32_t elem_type, const std::vector<uint32_t>& lengths) {
    std::vector<uint8_t> buf;
    write_le_u32(buf, kGgufMagic);
    write_le_u32(buf, 3);
    write_le_u64(buf, 0); // no tensor payload needed for metadata validation
    write_le_u64(buf, 7);
    write_gguf_str(buf, "general.architecture");
    write_le_u32(buf, 8);
    write_gguf_str(buf, "nemochonk");
    // Array precedes block_count to exercise order-independent validation.
    write_gguf_str(buf, "nemochonk.feed_forward_length");
    write_le_u32(buf, 9);
    write_le_u32(buf, elem_type);
    write_le_u64(buf, lengths.size());
    for (auto length : lengths) write_le_u32(buf, length);
    auto add = [&](std::string_view key, uint32_t value) {
      write_gguf_str(buf, key);
      write_le_u32(buf, 4);
      write_le_u32(buf, value);
    };
    add("nemochonk.block_count", blocks);
    add("nemochonk.embedding_length", 3072);
    add("nemochonk.vocab_size", 262144);
    add("nemochonk.expert_count", 512);
    add("nemochonk.expert_used_count", 10);
    while (buf.size() % 32) buf.push_back(0);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  };

  GgufMetadata meta;
  std::vector<uint32_t> lengths(40, 0);
  for (unsigned i : {0U, 1U, 38U, 39U}) lengths[i] = 12288;
  write_header(40, 5, lengths); // ARRAY(INT32, 40)
  CHECK(parse_gguf_file_header(path, meta));
  CHECK(meta.block_count == 40 && meta.feed_forward_length == 12288);
  const auto res = validate_gguf_metadata(meta, QuantCodecRegistry{});
  CHECK(res.valid && res.placement_plan.moe_sublayers_covered == 28);
  CHECK(res.placement_plan.per_layer_rules.front().ot_pattern.starts_with("blk\\.3\\."));
  CHECK(res.placement_plan.per_layer_rules.back().ot_pattern.starts_with("blk\\.37\\."));

  write_header(72, 5, lengths);
  CHECK(!parse_gguf_file_header(path, meta));
  write_header(40, 6, lengths); // float array
  CHECK(!parse_gguf_file_header(path, meta));
  lengths[12] = 12288;
  write_header(40, 5, lengths);
  CHECK(!parse_gguf_file_header(path, meta));
  lengths[12] = 0;
  lengths[39] = 0;
  write_header(40, 5, lengths);
  CHECK(!parse_gguf_file_header(path, meta));
  lengths.pop_back();
  write_header(40, 5, lengths);
  CHECK(!parse_gguf_file_header(path, meta));
}

void test_gguf_validation_future_codecs_and_moe_placement() {
  // 1. Full-layer MoE CPU placement across all 28 MoE sublayers up to sublayer 69
  const auto plan = generate_full_layer_moe_cpu_placement(kHybridPattern);
  CHECK(plan.valid);
  CHECK(plan.moe_sublayers_covered == 28U);
  CHECK(plan.per_layer_rules.size() == 28U);
  CHECK(plan.max_sublayer_bound >= 69U);
  CHECK(plan.stranded_gpu_moe_layers.empty());
  CHECK(plan.per_layer_rules.front().sublayer_index == 6U);
  CHECK(plan.per_layer_rules.back().sublayer_index == 67U);

  // Verify partial-range -ot (e.g. 0..59) flags late MoE sublayers 60, 62, 65, 67 as stranded
  std::vector<uint32_t> partial_0_59;
  for (uint32_t i = 0; i <= 59U; ++i) partial_0_59.push_back(i);
  std::vector<uint32_t> stranded;
  CHECK(!verify_moe_placement_covers_all_layers(partial_0_59, kHybridPattern, &stranded));
  CHECK(stranded == (std::vector<uint32_t>{60U, 62U, 65U, 67U}));

  // Verify full-range 0..69 covers all 28 MoE sublayers with 0 stranded
  std::vector<uint32_t> full_0_69;
  for (uint32_t i = 0; i <= 69U; ++i) full_0_69.push_back(i);
  CHECK(verify_moe_placement_covers_all_layers(full_0_69, kHybridPattern, &stranded));
  CHECK(stranded.empty());

  // 2. Register an arbitrary future quantization codec via QuantCodecRegistry + GgufTypeMapper
  QuantCodecRegistry reg;
  CHECK(reg.register_codec({"FutureTernary_1_58b", 64, 1585, 2, 64, true, true, true}));
  GgufTypeMapper mapper;
  CHECK(mapper.register_type_id(250U, "FutureTernary_1_58b"));

  // 3. Build a synthetic binary GGUF v3 file and parse via ScopedFile RAII
  const strata::nemochonk::test_util::ScopedTempDir gguf_guard("nemochonk_test_model_gguf");
  const std::filesystem::path gguf_path = gguf_guard.path() / "model.gguf";
  {
    std::vector<uint8_t> buf;
    write_le_u32(buf, kGgufMagic);
    write_le_u32(buf, 3U); // GGUF v3
    write_le_u64(buf, 2ULL); // 2 tensors
    write_le_u64(buf, 8ULL); // 8 KV entries

    auto add_kv_str = [&](std::string_view k, std::string_view v) {
      write_gguf_str(buf, k);
      write_le_u32(buf, 8U); // STRING
      write_gguf_str(buf, v);
    };
    auto add_kv_u32 = [&](std::string_view k, uint32_t v) {
      write_gguf_str(buf, k);
      write_le_u32(buf, 4U); // UINT32
      write_le_u32(buf, v);
    };

    add_kv_str("general.architecture", "nemochonk");
    add_kv_str("nemochonk.hybrid_pattern", kHybridPattern);
    add_kv_u32("nemochonk.block_count", kNumSublayers);
    add_kv_u32("nemochonk.embedding_length", kDim);
    add_kv_u32("nemochonk.feed_forward_length", kHiddenDim);
    add_kv_u32("nemochonk.vocab_size", kVocabSize);
    add_kv_u32("nemochonk.expert_count", kMoeNumRoutedExperts);
    add_kv_u32("nemochonk.expert_used_count", kMoeTopK);

    // Tensor 0: trunk weight in Q4_K (ggml_type_id=12), shape [256, 4] = 1024 elems -> 576 bytes
    write_gguf_str(buf, "blk.0.attn_q.weight");
    write_le_u32(buf, 2U);
    write_le_u64(buf, 256ULL);
    write_le_u64(buf, 4ULL);
    write_le_u32(buf, 12U); // Q4_K
    write_le_u64(buf, 0ULL);

    // Tensor 1: late MoE expert weight at sublayer 67 in FutureTernary_1_58b (id=250), shape [64, 8]
    write_gguf_str(buf, "blk.67.ffn_gate_exps.weight");
    write_le_u32(buf, 2U);
    write_le_u64(buf, 64ULL);
    write_le_u64(buf, 8ULL);
    write_le_u32(buf, 250U); // FutureTernary_1_58b
    write_le_u64(buf, 1024ULL);

    // Pad to 32-byte alignment + 4096B payload
    while ((buf.size() % 32U) != 0U) buf.push_back(0U);
    buf.resize(buf.size() + 4096U, 0U);

    std::ofstream ofs(gguf_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(buf.size()));
  }

  GgufMetadata parsed{};
  std::string err;
  CHECK(parse_gguf_file_header(gguf_path.string(), parsed, &err));
  CHECK(parsed.architecture == "nemochonk");
  CHECK(parsed.tensors.size() == 2U);
  CHECK(parsed.tensor_data_size == 4096ULL);

  const auto vres = validate_gguf_metadata(parsed, reg, mapper);
  CHECK(vres.valid);
  CHECK(vres.validated_tensors == 2U);
  CHECK(vres.total_tensor_bytes == 576U + 118U);
  CHECK(vres.placement_plan.valid);
  CHECK(vres.placement_plan.moe_sublayers_covered == 28U);
  CHECK(!vres.reasoning_quality_warning);

  // Verify IQ2_XXS triggers reasoning_quality_warning
  GgufMetadata warn_meta = parsed;
  warn_meta.tensors[1].ggml_type_id = 16U; // IQ2_XXS
  warn_meta.tensors[1].dims = {256, 2};
  const auto wres = validate_gguf_metadata(warn_meta, reg, mapper);
  CHECK(wres.valid);
  CHECK(wres.reasoning_quality_warning);
  CHECK(wres.total_tensor_bytes == 576U + 132U);

  auto exact = parsed;
  exact.tensors[1].ggml_type_id = 18U;
  exact.tensors[1].dims = {256, 32};
  exact.tensor_data_size = 1024U + 3136U;
  CHECK(validate_gguf_metadata(exact, reg).valid);
  --exact.tensor_data_size;
  CHECK(!validate_gguf_metadata(exact, reg).valid);
  exact.tensors[1].dims = {128, 2};
  CHECK(!validate_gguf_metadata(exact, reg).valid);

  // Wrong architecture rejected
  GgufMetadata bad_arch = parsed;
  bad_arch.architecture = "llama";
  const auto ares = validate_gguf_metadata(bad_arch, reg, mapper);
  CHECK(!ares.valid);

  // Unregistered future type ID rejected cleanly
  GgufMetadata bad_type = parsed;
  bad_type.tensors[1].ggml_type_id = 999U;
  const auto tres = validate_gguf_metadata(bad_type, reg, mapper);
  CHECK(!tres.valid);

}

} // namespace

int main() {
  test_qscale_e4m3_grid_guard();
  test_overflow_and_strict_parsing();
  test_mistral_safetensors_validation_and_io();
  test_checkpoint_json_plain_spans_and_index_transfer();
  test_gguf_validation_future_codecs_and_moe_placement();
  test_folded_gguf_feed_forward_lengths();

  if (g_failures == 0) {
    std::cout << "ALL CHECKPOINT LOADER TESTS PASSED\n";
    return 0;
  }
  std::cerr << g_failures << " TEST(S) FAILED\n";
  return 1;
}

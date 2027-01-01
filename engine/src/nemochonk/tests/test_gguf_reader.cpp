#include "nemochonk_test_util.hpp"
#include "nemochonk_gguf_reader.hpp"
#include "nemochonk_quant_draft_lm_head.hpp"
#include "nemochonk_backend.hpp"
#include "cpu/nemochonk_packed_gguf_matrix.hpp"
#include "cpu/nemochonk_packed_weight_bank.hpp"
#include "cpu/nemochonk_packed_forward.hpp"
#include <cfenv>
#include <chrono>
#include <cstdlib>

#include <atomic>
#include <cassert>
#include <thread>
#include <tuple>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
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

void push_u16(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(static_cast<uint8_t>(v & 0xFFU));
  b.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
}

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) {
    b.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void push_i32(std::vector<uint8_t>& b, int32_t v) {
  push_u32(b, static_cast<uint32_t>(v));
}

void push_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (unsigned i = 0; i < 8; ++i) {
    b.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void push_f32(std::vector<uint8_t>& b, float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(float));
  push_u32(b, bits);
}

void push_f64(std::vector<uint8_t>& b, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(double));
  push_u64(b, bits);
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
    const uint64_t pad = alignment - rem;
    b.insert(b.end(), static_cast<size_t>(pad), uint8_t{0});
  }
}

struct SyntheticTensorDef {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t ggml_type_id = 0;
  std::vector<uint8_t> payload;
};

// Writes a complete synthetic GGUF v2 or v3 binary file with typed KV metadata,
// 32-byte (or custom) aligned tensor data section, and tensor payloads.
std::vector<uint8_t> build_synthetic_gguf(
    uint32_t version,
    uint64_t alignment,
    const std::vector<std::vector<uint8_t>>& encoded_kvs,
    const std::vector<SyntheticTensorDef>& tensors) {
  std::vector<uint8_t> buf;
  push_u32(buf, kGgufMagic);
  push_u32(buf, version);
  push_u64(buf, static_cast<uint64_t>(tensors.size()));
  push_u64(buf, static_cast<uint64_t>(encoded_kvs.size()));

  for (const auto& kv : encoded_kvs) {
    buf.insert(buf.end(), kv.begin(), kv.end());
  }

  // Compute aligned relative offsets for each tensor in the data section.
  std::vector<uint64_t> rel_offsets;
  rel_offsets.reserve(tensors.size());
  uint64_t cur_off = 0ULL;
  for (const auto& t : tensors) {
    rel_offsets.push_back(cur_off);
    cur_off += static_cast<uint64_t>(t.payload.size());
    const uint64_t rem = cur_off % alignment;
    if (rem != 0ULL) {
      cur_off += (alignment - rem);
    }
  }

  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    push_gguf_string(buf, t.name);
    push_u32(buf, static_cast<uint32_t>(t.dims.size()));
    for (uint64_t d : t.dims) {
      push_u64(buf, d);
    }
    push_u32(buf, t.ggml_type_id);
    push_u64(buf, rel_offsets[i]);
  }

  pad_to_alignment(buf, alignment);

  for (const auto& t : tensors) {
    buf.insert(buf.end(), t.payload.begin(), t.payload.end());
    pad_to_alignment(buf, alignment);
  }
  return buf;
}

std::vector<uint8_t> make_kv_string(std::string_view k, std::string_view v) {
  std::vector<uint8_t> b;
  push_gguf_string(b, k);
  push_u32(b, static_cast<uint32_t>(GgufValueType::String));
  push_gguf_string(b, v);
  return b;
}

std::vector<uint8_t> make_kv_u16(std::string_view k, uint16_t v) {
  std::vector<uint8_t> b;
  push_gguf_string(b, k);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Uint16));
  push_u16(b, v);
  return b;
}

std::vector<uint8_t> make_kv_u32(std::string_view k, uint32_t v) {
  std::vector<uint8_t> b;
  push_gguf_string(b, k);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Uint32));
  push_u32(b, v);
  return b;
}

std::vector<uint8_t> make_kv_i32(std::string_view k, int32_t v) {
  std::vector<uint8_t> b;
  push_gguf_string(b, k);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Int32));
  push_i32(b, v);
  return b;
}

std::vector<uint8_t> make_kv_u64(std::string_view k, uint64_t v) {
  std::vector<uint8_t> b;
  push_gguf_string(b, k);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Uint64));
  push_u64(b, v);
  return b;
}

std::vector<uint8_t> make_kv_f32(std::string_view k, float v) {
  std::vector<uint8_t> b;
  push_gguf_string(b, k);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Float32));
  push_f32(b, v);
  return b;
}

std::vector<uint8_t> make_kv_f64(std::string_view k, double v) {
  std::vector<uint8_t> b;
  push_gguf_string(b, k);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Float64));
  push_f64(b, v);
  return b;
}

std::vector<uint8_t> make_kv_bool(std::string_view k, bool v) {
  std::vector<uint8_t> b;
  push_gguf_string(b, k);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Bool));
  push_u8(b, v ? uint8_t{1} : uint8_t{0});
  return b;
}

std::vector<uint8_t> make_kv_string_array(std::string_view k,
                                          const std::vector<std::string>& vals) {
  std::vector<uint8_t> b;
  push_gguf_string(b, k);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Array));
  push_u32(b, static_cast<uint32_t>(GgufValueType::String));
  push_u64(b, static_cast<uint64_t>(vals.size()));
  for (const auto& s : vals) {
    push_gguf_string(b, s);
  }
  return b;
}

std::vector<uint8_t> make_kv_u32_array(std::string_view k, const std::vector<uint32_t>& vals) {
  std::vector<uint8_t> b;
  push_gguf_string(b, k);
  push_u32(b, static_cast<uint32_t>(GgufValueType::Array));
  push_u32(b, static_cast<uint32_t>(GgufValueType::Uint32));
  push_u64(b, static_cast<uint64_t>(vals.size()));
  for (uint32_t v : vals) {
    push_u32(b, v);
  }
  return b;
}

void test_ggml_wire_layouts(const ScopedTempDir& dir) {
  // All Nemo metadata-enabled wire IDs match generated physical geometry.
  for (uint32_t id=0;id<256;++id) {
    const auto* physical=strata::quant::gguf_wire_layout(id);
    const auto* nemo=ggml_block_layout(id);
    const bool expected=physical!=nullptr;
    CHECK((nemo!=nullptr)==expected);
    if(nemo) CHECK(nemo==physical && ggml_block_layout(nemo->name)==nemo);
  }
  CHECK(ggml_block_layout(43)==strata::quant::gguf_wire_layout(43));
  // Hand-sized blocks from GGML, independent of planning estimates in QuantFormatSpec.
  struct Case {
    uint32_t id;
    const char* name;
    uint64_t width;
    size_t bytes;
  };
  constexpr Case cases[] = {
      {34, "TQ1_0",256,54},{35,"TQ2_0",256,66},{43,"F8_E4M3",4,4},{143,"PTQ1_0",128,28},
      {10, "Q2_K", 256, 84},    {11, "Q3_K", 256, 110},   {12, "Q4_K", 256, 144},
      {13, "Q5_K", 256, 176},   {14, "Q6_K", 256, 210},   {16, "IQ2_XXS", 256, 66},
      {17, "IQ2_XS", 256, 74},  {18, "IQ3_XXS", 256, 98}, {19, "IQ1_S", 256, 50},
      {20, "IQ4_NL", 32, 18},   {21, "IQ3_S", 256, 110},  {22, "IQ2_S", 256, 82},
      {23, "IQ4_XS", 256, 136}, {24, "I8", 1, 1},         {25, "I16", 1, 2},
      {26, "I32", 1, 4},        {39, "MXFP4", 32, 17},    {40, "NVFP4", 64, 36},
  };
  const auto path = dir.file("wire.gguf");
  GgufReader reader;
  GgufTypeMapper mapper;
  CHECK(!mapper.register_type_id(18, "Q8_0"));
  CHECK(!reader.register_ggml_type_mapping(22,"IQ4_XS"));
  CHECK(!reader.register_future_quant_codec(22, {"conflicting",32,4000,0,64,true,true,true}));
  for (const auto& [id, name, width, bytes] : cases) {
    CHECK(reader.resolve_ggml_type_name(id) == name);
    CHECK(mapper.resolve(id) == name);
    const SyntheticTensorDef t{"x", {width}, id, std::vector<uint8_t>(bytes, 0x42)};
    write_bytes_to_file(path, build_synthetic_gguf(3, 32, {}, {t}));
    CHECK(reader.open_and_parse(path));
    const auto* x = reader.find_tensor("x");
    CHECK(x && x->byte_size == bytes);
  }

  // Route by physical type, not filename. Unknown passthrough has no loadable extent.
  {
    const SyntheticTensorDef auxiliary{"model.layers.32.mlp.experts.1.w.weight",{4},250,{0,0,0,0}};
    write_bytes_to_file(path,build_synthetic_gguf(3,32,{}, {auxiliary}));
    GgufReaderLimits lim;lim.allow_unknown_ggml_types=true;
    CHECK(reader.open_and_parse(path,nullptr,lim));
    const auto* t=reader.find_tensor(auxiliary.name);
    CHECK(t&&t->sublayer_index==32&&t->tier==GgufTensorTier::Ddr5RamHotVramCache);
    std::vector<uint8_t> data;CHECK(!reader.read_tensor_bytes(auxiliary.name,data));
    const SyntheticTensorDef run{"fp8.weight",{2,2},43,{0x38,0x40,0x80,0xb8}};
    write_bytes_to_file(path,build_synthetic_gguf(3,32,{}, {run}));
    CHECK(reader.open_and_parse(path));
    cpu::PackedGgufCpuMatrix m;CHECK(m.load(reader,run.name,4));
    std::array<float,2> x{2,3},y{};std::vector<float> tmp;
    CHECK(m.matrix().gemv(x,y,tmp)&&y[0]==8&&y[1]==-3);
    const SyntheticTensorDef tq{"ternary.weight",{256,2},35,std::vector<uint8_t>(132,0x55)};
    write_bytes_to_file(path,build_synthetic_gguf(3,32,{}, {tq}));
    CHECK(reader.open_and_parse(path));m.reset();CHECK(m.load(reader,tq.name,132));
    std::array<float,256> row{};CHECK(m.matrix().decode_row(1,row));
  }

  // 32 IQ3_XXS blocks occupy exactly 3136 bytes, even with no final padding.
  const SyntheticTensorDef matrix{"matrix", {512, 16}, 18, std::vector<uint8_t>(3136)};
  auto data = build_synthetic_gguf(3, 32, {}, {matrix});
  write_bytes_to_file(path, data);
  CHECK(reader.open_and_parse(path));
  CHECK(reader.find_tensor("matrix") && reader.find_tensor("matrix")->byte_size == 3136U);
  data.pop_back();
  write_bytes_to_file(path, data);
  CHECK(!reader.open_and_parse(path));

  // Rows cannot share a block even when the element product is divisible by 256.
  const SyntheticTensorDef partial{"partial", {128, 2}, 18, std::vector<uint8_t>(98)};
  write_bytes_to_file(path, build_synthetic_gguf(3, 32, {}, {partial}));
  CHECK(!reader.open_and_parse(path));

  // A new explicitly sized block type gets strict GGUF row validation
  // without any executable GPU/CPU claim.
  CHECK(reader.register_future_quant_codec(250, {"FutureFixed",64,1585,2,64,false,false,true,16}));
  const SyntheticTensorDef fixed{"fixed", {64,2}, 250, std::vector<uint8_t>(32)};
  write_bytes_to_file(path, build_synthetic_gguf(3,32,{}, {fixed}));
  CHECK(reader.open_and_parse(path));
  CHECK(reader.find_tensor("fixed") && reader.find_tensor("fixed")->byte_size==32U);
  const SyntheticTensorDef fixed_partial{"fixed", {32,4}, 250, std::vector<uint8_t>(32)};
  write_bytes_to_file(path,build_synthetic_gguf(3,32,{}, {fixed_partial}));
  CHECK(!reader.open_and_parse(path));

  // The final two tensors overlap by two bytes (offsets are 32-byte aligned).
  const SyntheticTensorDef first{"first", {8}, 0, std::vector<uint8_t>(32)};
  const SyntheticTensorDef middle{"middle", {256}, 18, std::vector<uint8_t>(96)};
  const SyntheticTensorDef last{"last", {8}, 0, std::vector<uint8_t>(32)};
  write_bytes_to_file(path, build_synthetic_gguf(3, 32, {}, {first, middle, last}));
  CHECK(!reader.open_and_parse(path));

  auto out_of_order = [](uint64_t last_offset) {
    std::vector<uint8_t> wire;
    push_u32(wire,kGgufMagic); push_u32(wire,3); push_u64(wire,3); push_u64(wire,0);
    for (const auto& [name, offset] : std::vector<std::pair<std::string,uint64_t>>{
            {"b",32}, {"a",0}, {"c",last_offset}}) {
      push_gguf_string(wire,name); push_u32(wire,1); push_u64(wire,8); push_u32(wire,0);
      push_u64(wire,offset);
    }
    while(wire.size()%32) wire.push_back(0);
    wire.resize(wire.size()+96);
    return wire;
  };
  write_bytes_to_file(path,out_of_order(64));
  CHECK(reader.open_and_parse(path));
  write_bytes_to_file(path,out_of_order(32));
  CHECK(!reader.open_and_parse(path));
}

void test_tokenizer_metadata_budget(const ScopedTempDir& dir) {
  // Nano has 262144 tokens and over twice as many merges. The memory limit
  // includes the materialized GgufValue for every entry in these four arrays.
  const auto path = dir.file("tokenizer.gguf");
  const auto data = build_synthetic_gguf(3, 32, {
      make_kv_string_array("tokenizer.ggml.tokens", std::vector<std::string>(262144, "token")),
      make_kv_string_array("tokenizer.ggml.merges", std::vector<std::string>(532391, "a b")),
      make_kv_u32_array("tokenizer.ggml.token_type", std::vector<uint32_t>(262144, 1)),
      make_kv_u32_array("tokenizer.ggml.scores", std::vector<uint32_t>(262144, 0))}, {});
  write_bytes_to_file(path, data);
  GgufReader reader;
  CHECK(reader.open_and_parse(path));
  GgufReaderLimits limits{};
  limits.max_total_kv_bytes = 64ULL * 1024 * 1024;
  CHECK(!reader.open_and_parse(path, nullptr, limits));
}

void test_valid_gguf_v3_and_v2_parsing(const ScopedTempDir& dir) {
  std::vector<std::vector<uint8_t>> kvs;
  kvs.push_back(make_kv_string("general.architecture", "nemochonk"));
  kvs.push_back(make_kv_string("nemochonk.hybrid_pattern", kHybridPattern));
  kvs.push_back(make_kv_u32("nemochonk.block_count", kNumSublayers));
  kvs.push_back(make_kv_u32("nemochonk.embedding_length", kDim));
  kvs.push_back(make_kv_u32("nemochonk.expert_count", kMoeNumRoutedExperts));
  kvs.push_back(make_kv_u32("nemochonk.expert_used_count", kMoeTopK));
  kvs.push_back(make_kv_f32("nemochonk.rope.freq_base", kRopeTheta));
  kvs.push_back(make_kv_f64("nemochonk.wide_residual_retention", 0.999));
  kvs.push_back(make_kv_bool("nemochonk.tied_embeddings", false));
  kvs.push_back(make_kv_bool("nemochonk.shortcut_moe_pos1", true));
  kvs.push_back(make_kv_u16("nemochonk.gdp_householder_order", 3U));
  kvs.push_back(make_kv_i32("nemochonk.debug_signed", -42));
  kvs.push_back(make_kv_u64("nemochonk.max_context", 1048576ULL));
  kvs.push_back(make_kv_string_array("tokenizer.ggml.special_tokens", {"[THINK]", "[/THINK]"}));
  kvs.push_back(make_kv_u32_array("nemochonk.sample_indices", {6U, 60U, 62U, 65U, 67U}));

  // Tensors spanning BF16, FP16, Q8_0, MXFP4, Q4_K, IQ3_XXS, IQ2_XXS
  std::vector<SyntheticTensorDef> tensors;
  auto add_tensor = [&](std::string name, std::vector<uint64_t> dims, uint32_t tid,
                        size_t nbytes, uint8_t fill_byte) {
    SyntheticTensorDef td{};
    td.name = std::move(name);
    td.dims = std::move(dims);
    td.ggml_type_id = tid;
    td.payload.assign(static_cast<size_t>(nbytes), fill_byte);
    if (!td.payload.empty()) {
      td.payload.front() = static_cast<uint8_t>(fill_byte ^ 0x5AU);
      td.payload.back() = static_cast<uint8_t>(fill_byte ^ 0xA5U);
    }
    tensors.push_back(std::move(td));
  };

  add_tensor("token_embd.weight", {32, 8}, 30U, 512, 0x11U);
  add_tensor("blk.0.gdp_proj.weight", {32, 4}, 1U, 256, 0x22U);
  add_tensor("blk.5.dsa_q.weight", {64, 4}, 8U, 272, 0x33U);
  add_tensor("blk.6.ffn.exps.gate.weight", {64, 8}, 39U, 272, 0x44U);
  add_tensor("blk.6.ffn_gate_shexp.weight", {256, 2}, 12U, 288, 0x55U);
  add_tensor("blk.67.ffn_down_exps.weight", {256, 2}, 18U, 196, 0x66U);
  add_tensor("blk.65.ffn_up_exps.weight", {256, 2}, 16U, 132, 0x77U);

  const auto bytes_v3 = build_synthetic_gguf(3U, 32ULL, kvs, tensors);
  const std::string path_v3 = dir.file("valid_v3.gguf");
  write_bytes_to_file(path_v3, bytes_v3);

  GgufReader reader;
  std::string err;
  CHECK(reader.open_and_parse(path_v3, &err));
  CHECK(err.empty());
  CHECK(reader.is_parsed());
  CHECK(reader.version() == 3U);
  CHECK(reader.alignment() == 32ULL);
  CHECK(reader.tensor_data_offset() % 32ULL == 0ULL);
  CHECK(reader.kv_count() == kvs.size());
  CHECK(reader.tensor_count() == tensors.size());

  // Verify typed KV values
  CHECK(reader.get_string("general.architecture") == std::optional<std::string>("nemochonk"));
  CHECK(reader.get_string("nemochonk.hybrid_pattern") ==
        std::optional<std::string>(std::string(kHybridPattern)));
  CHECK(reader.get_u32("nemochonk.block_count") == std::optional<uint32_t>(72U));
  CHECK(reader.get_u32("nemochonk.expert_count") == std::optional<uint32_t>(512U));
  CHECK(reader.get_f32("nemochonk.rope.freq_base").has_value());
  CHECK(std::fabs(*reader.get_f32("nemochonk.rope.freq_base") - 10000.0f) < 1e-4f);
  CHECK(reader.get_bool("nemochonk.tied_embeddings") == std::optional<bool>(false));
  CHECK(reader.get_bool("nemochonk.shortcut_moe_pos1") == std::optional<bool>(true));
  CHECK(reader.get_u64("nemochonk.max_context") == std::optional<uint64_t>(1048576ULL));

  const GgufValue* u16_kv = reader.get_kv("nemochonk.gdp_householder_order");
  CHECK(u16_kv != nullptr && u16_kv->as_u16() == std::optional<uint16_t>(3U));
  const GgufValue* signed_kv = reader.get_kv("nemochonk.debug_signed");
  CHECK(signed_kv != nullptr && signed_kv->as_i32() == std::optional<int32_t>(-42));
  const GgufValue* f64_kv = reader.get_kv("nemochonk.wide_residual_retention");
  CHECK(f64_kv != nullptr && f64_kv->as_f64().has_value() &&
        std::fabs(*f64_kv->as_f64() - 0.999) < 1e-9);

  const GgufArray* str_arr = reader.get_array("tokenizer.ggml.special_tokens");
  CHECK(str_arr != nullptr);
  CHECK(str_arr->elem_type == GgufValueType::String);
  CHECK(str_arr->elements.size() == 2U);
  CHECK(str_arr->elements[0].as_string() != nullptr &&
        *str_arr->elements[0].as_string() == "[THINK]");
  CHECK(str_arr->elements[1].as_string() != nullptr &&
        *str_arr->elements[1].as_string() == "[/THINK]");

  const GgufArray* u32_arr = reader.get_array("nemochonk.sample_indices");
  CHECK(u32_arr != nullptr && u32_arr->elements.size() == 5U);
  CHECK(u32_arr->elements[4].as_u32() == std::optional<uint32_t>(67U));

  // Verify tensor descriptors, codec resolution, alignment, warnings, and payload reads
  for (const auto& expected : tensors) {
    const GgufParsedTensor* got = reader.find_tensor(expected.name);
    CHECK(got != nullptr);
    if (!got) continue;
    CHECK(got->dims == expected.dims);
    CHECK(got->ggml_type_id == expected.ggml_type_id);
    CHECK(got->byte_size == expected.payload.size());
    CHECK(got->relative_offset % 32ULL == 0ULL);
    CHECK(got->absolute_offset % 32ULL == 0ULL);

    std::vector<uint8_t> raw;
    CHECK(reader.read_tensor_bytes(expected.name, raw, &err));
    CHECK(raw == expected.payload);
  }

  // Verify reasoning_quality_warning on IQ2_XXS vs IQ3_XXS
  const GgufParsedTensor* iq2 = reader.find_tensor("blk.65.ffn_up_exps.weight");
  const GgufParsedTensor* iq3 = reader.find_tensor("blk.67.ffn_down_exps.weight");
  CHECK(iq2 != nullptr && iq2->reasoning_quality_warning);
  CHECK(iq3 != nullptr && !iq3->reasoning_quality_warning);

  // Also verify GGUF v2 parses cleanly
  const auto bytes_v2 = build_synthetic_gguf(2U, 32ULL, kvs, tensors);
  const std::string path_v2 = dir.file("valid_v2.gguf");
  write_bytes_to_file(path_v2, bytes_v2);
  GgufReader reader_v2;
  CHECK(reader_v2.open_and_parse(path_v2, &err));
  CHECK(reader_v2.version() == 2U);
  CHECK(reader_v2.tensor_count() == tensors.size());
}

void test_future_ggml_type_registration(const ScopedTempDir& dir) {
  constexpr uint32_t kFutureTypeIdBlockGtq = 200U;
  constexpr uint32_t kFutureTypeIdTernary = 201U;

  QuantFormatSpec ternary_spec{};
  ternary_spec.name = "Ternary_1_58b";
  ternary_spec.block_size = 64;
  ternary_spec.bits_per_weight_x1000 = 1585; // 1.585 bpw
  ternary_spec.scale_bytes_per_block = 2;
  ternary_spec.alignment_bytes = 64;
  ternary_spec.supports_rdna3_gpu = true;
  ternary_spec.supports_zen5_avx512 = true;
  ternary_spec.reasoning_quality_safe = true;

  std::vector<std::vector<uint8_t>> kvs;
  kvs.push_back(make_kv_string("general.architecture", "nemochonk"));

  std::vector<SyntheticTensorDef> tensors;
  {
    SyntheticTensorDef t{};
    t.name = "blk.60.ffn.exps.w1.weight";
    t.dims = {64, 4}; // 256 elements
    t.ggml_type_id = kFutureTypeIdBlockGtq;
    t.payload.assign(88, uint8_t{0xABU});
    tensors.push_back(std::move(t));
  }
  {
    SyntheticTensorDef t{};
    t.name = "blk.67.ffn.exps.w2.weight";
    t.dims = {128, 4}; // 512 elements
    t.ggml_type_id = kFutureTypeIdTernary;
    t.payload.assign(118, uint8_t{0xCDU});
    tensors.push_back(std::move(t));
  }

  const auto bytes = build_synthetic_gguf(3U, 32ULL, kvs, tensors);
  const std::string path = dir.file("future_quant_v3.gguf");
  write_bytes_to_file(path, bytes);

  // Before registering future type IDs, reader must cleanly reject unregistered IDs.
  GgufReader reader;
  std::string err;
  CHECK(!reader.open_and_parse(path, &err));
  CHECK(err.find("unregistered") != std::string::npos);

  // Reject empty codec name registration
  CHECK(!reader.register_ggml_type_mapping(kFutureTypeIdBlockGtq, ""));

  // Register future type ID -> existing built-in codec via register_ggml_type_mapping
  CHECK(reader.register_ggml_type_mapping(kFutureTypeIdBlockGtq, "BlockGTQ_2_75b"));
  // Register brand-new future codec + type ID mapping at runtime
  CHECK(reader.register_future_quant_codec(kFutureTypeIdTernary, ternary_spec));

  err.clear();
  CHECK(reader.open_and_parse(path, &err));
  CHECK(err.empty());
  CHECK(reader.tensor_count() == 2U);

  const GgufParsedTensor* t0 = reader.find_tensor("blk.60.ffn.exps.w1.weight");
  const GgufParsedTensor* t1 = reader.find_tensor("blk.67.ffn.exps.w2.weight");
  CHECK(t0 != nullptr && t0->codec_name == "BlockGTQ_2_75b");
  CHECK(t1 != nullptr && t1->codec_name == "Ternary_1_58b");
  CHECK(t0 != nullptr && t0->tier == GgufTensorTier::Ddr5RamHotVramCache);
  CHECK(t1 != nullptr && t1->tier == GgufTensorTier::Ddr5RamHotVramCache);

  auto resolved_spec = reader.resolve_quant_codec(kFutureTypeIdTernary);
  CHECK(resolved_spec.has_value() && resolved_spec->bits_per_weight_x1000 == 1585U);

  std::vector<uint8_t> payload_out;
  CHECK(reader.read_tensor_bytes("blk.67.ffn.exps.w2.weight", payload_out, &err));
  CHECK(payload_out == tensors[1].payload);
}

void test_zero_ssd_72_sublayer_placement_classifier(const ScopedTempDir& dir) {
  // Unit-check individual tensor naming patterns
  CHECK(classify_gguf_tensor_tier("token_embd.weight") == GgufTensorTier::VramResident);
  CHECK(classify_gguf_tensor_tier("output.weight") == GgufTensorTier::VramResident);
  CHECK(classify_gguf_tensor_tier("output_norm.weight") == GgufTensorTier::VramResident);
  CHECK(classify_gguf_tensor_tier("blk.0.gdp_qkv.weight") == GgufTensorTier::VramResident);
  CHECK(classify_gguf_tensor_tier("blk.5.dsa_indexer_k.weight") == GgufTensorTier::VramResident);
  CHECK(classify_gguf_tensor_tier("blk.1.ffn_gate.weight") == GgufTensorTier::VramResident);
  CHECK(classify_gguf_tensor_tier("blk.6.ffn_gate_inp.weight") == GgufTensorTier::VramResident);
  CHECK(classify_gguf_tensor_tier("blk.6.ffn_gate_shexp.weight") == GgufTensorTier::VramResident);
  CHECK(classify_gguf_tensor_tier("blk.67.ffn_shared_exp.weight") == GgufTensorTier::VramResident);
  CHECK(classify_gguf_tensor_tier("mtp.0.attn_q.weight") == GgufTensorTier::VramResident);
  CHECK(classify_gguf_tensor_tier("mtp.0.ffn_gate_exps.weight") == GgufTensorTier::VramResident);

  CHECK(classify_gguf_tensor_tier("blk.6.ffn.exps.gate.weight") ==
        GgufTensorTier::Ddr5RamHotVramCache);
  CHECK(classify_gguf_tensor_tier("blk.67.ffn_down_exps.weight") ==
        GgufTensorTier::Ddr5RamHotVramCache);
  CHECK(classify_gguf_tensor_tier("layers.65.moe.exps.w1.weight") ==
        GgufTensorTier::Ddr5RamHotVramCache);

  // Full 72-sublayer synthetic NemoChonk GGUF v3 file covering all 32 GDP + 8 DSA + 28 MoE + 4 Dense + MTP
  std::vector<SublayerKind> kinds;
  const PatternSummary pat = parse_hybrid_pattern(kHybridPattern, &kinds);
  CHECK(pat.valid && kinds.size() == kNumSublayers);

  std::vector<std::vector<uint8_t>> kvs;
  kvs.push_back(make_kv_string("general.architecture", "nemochonk"));
  kvs.push_back(make_kv_string("nemochonk.hybrid_pattern", kHybridPattern));

  std::vector<SyntheticTensorDef> tensors;
  auto push_small_bf16 = [&](std::string name) {
    SyntheticTensorDef td{};
    td.name = std::move(name);
    td.dims = {16}; // 32 bytes in BF16
    td.ggml_type_id = 30U;
    td.payload.assign(32U, uint8_t{0x01U});
    tensors.push_back(std::move(td));
  };

  push_small_bf16("token_embd.weight");
  push_small_bf16("output.weight");
  push_small_bf16("output_norm.weight");
  push_small_bf16("mtp.0.attn_q.weight");

  uint32_t moe_count = 0;
  for (uint32_t idx = 0; idx < static_cast<uint32_t>(kinds.size()); ++idx) {
    const std::string prefix = "blk." + std::to_string(idx) + ".";
    switch (kinds[idx]) {
      case SublayerKind::GdpLinear:
        push_small_bf16(prefix + "gdp_proj.weight");
        break;
      case SublayerKind::DsaSparse:
        push_small_bf16(prefix + "dsa_q.weight");
        push_small_bf16(prefix + "dsa_indexer.weight");
        break;
      case SublayerKind::DenseFfn:
        push_small_bf16(prefix + "ffn_gate.weight");
        break;
      case SublayerKind::MoeFfn:
        ++moe_count;
        push_small_bf16(prefix + "ffn_gate_inp.weight");   // Router -> VRAM
        push_small_bf16(prefix + "ffn_gate_shexp.weight"); // Shared expert -> VRAM
        push_small_bf16(prefix + "ffn.exps.gate.weight");  // Routed experts (.exps.) -> DDR5/Hot-VRAM
        push_small_bf16(prefix + "ffn_down_exps.weight");  // Routed experts (_exps.) -> DDR5/Hot-VRAM
        break;
    }
  }
  CHECK(moe_count == kNumMoeLayers);

  const auto bytes = build_synthetic_gguf(3U, 32ULL, kvs, tensors);
  const std::string path = dir.file("nemochonk_72layers.gguf");
  write_bytes_to_file(path, bytes);

  GgufReader reader;
  std::string err;
  CHECK(reader.open_and_parse(path, &err));
  CHECK(err.empty());

  const GgufPlacementSummary summary = reader.summarize_placement(kHybridPattern);
  CHECK(summary.all_28_moe_sublayers_routed);
  CHECK(summary.missing_moe_sublayers.empty());
  CHECK(summary.moe_sublayers_routed_to_ram_cache.size() == kNumMoeLayers);
  CHECK(summary.ram_cache_tensor_count == 2ULL * kNumMoeLayers); // 56 routed expert tensors
  // VRAM tensors: 4 global/MTP + 32 GDP + 16 DSA + 4 Dense + 56 (router+shexp for 28 MoE) = 112
  CHECK(summary.vram_tensor_count == 112ULL);
  CHECK(summary.ram_cache_bytes == 56ULL * 32ULL);
  CHECK(summary.vram_bytes == 112ULL * 32ULL);
}

void test_malformed_truncated_and_adversarial_files(const ScopedTempDir& dir) {
  GgufReader reader;
  std::string err;

  // 1. Non-existent file
  CHECK(!reader.open_and_parse(dir.file("does_not_exist.gguf"), &err));
  CHECK(!err.empty());

  // 2. Empty file (0 bytes)
  {
    const std::string p = dir.file("empty.gguf");
    write_bytes_to_file(p, {});
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 3. Truncated header (< 24 bytes)
  {
    const std::string p = dir.file("tiny.gguf");
    write_bytes_to_file(p, {'G', 'G', 'U', 'F', 3, 0, 0, 0});
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 4. Bad magic
  {
    std::vector<uint8_t> b;
    push_u32(b, 0x4C4D4747U); // "GGML"
    push_u32(b, 3U);
    push_u64(b, 0ULL);
    push_u64(b, 0ULL);
    const std::string p = dir.file("bad_magic.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 5. Unsupported versions (v1 and v4)
  for (uint32_t bad_ver : {1U, 4U}) {
    std::vector<uint8_t> b;
    push_u32(b, kGgufMagic);
    push_u32(b, bad_ver);
    push_u64(b, 0ULL);
    push_u64(b, 0ULL);
    const std::string p = dir.file("bad_ver_" + std::to_string(bad_ver) + ".gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 6. Adversarial UINT64_MAX tensor_count (must fail cleanly without OOM or overflow)
  {
    std::vector<uint8_t> b;
    push_u32(b, kGgufMagic);
    push_u32(b, 3U);
    push_u64(b, std::numeric_limits<uint64_t>::max());
    push_u64(b, 0ULL);
    const std::string p = dir.file("oom_tensors.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 7. Adversarial string length = UINT64_MAX - 5 inside KV key (no OOM)
  {
    std::vector<uint8_t> b;
    push_u32(b, kGgufMagic);
    push_u32(b, 3U);
    push_u64(b, 0ULL);
    push_u64(b, 1ULL);
    push_u64(b, std::numeric_limits<uint64_t>::max() - 5ULL);
    push_u32(b, static_cast<uint32_t>(GgufValueType::Uint32));
    push_u32(b, 0U);
    const std::string p = dir.file("oom_string.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 8. Adversarial array element count overflow (must fail before reserving)
  {
    std::vector<uint8_t> b;
    push_u32(b, kGgufMagic);
    push_u32(b, 3U);
    push_u64(b, 0ULL);
    push_u64(b, 1ULL);
    push_gguf_string(b, "adv.arr");
    push_u32(b, static_cast<uint32_t>(GgufValueType::Array));
    push_u32(b, static_cast<uint32_t>(GgufValueType::Uint64));
    push_u64(b, (std::numeric_limits<uint64_t>::max() / 4ULL) + 1ULL);
    const std::string p = dir.file("oom_array.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 9. Invalid BOOL byte (0x02)
  {
    std::vector<uint8_t> kv;
    push_gguf_string(kv, "bad.bool");
    push_u32(kv, static_cast<uint32_t>(GgufValueType::Bool));
    push_u8(kv, 2U);
    const auto b = build_synthetic_gguf(3U, 32ULL, {kv}, {});
    const std::string p = dir.file("bad_bool.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 10. Invalid general.alignment (not a multiple of eight: 7)
  {
    const auto b = build_synthetic_gguf(3U, 32ULL, {make_kv_u32("general.alignment", 7U)}, {});
    const std::string p = dir.file("bad_align.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 11. Tensor dimension product overflow (2^40 * 2^40)
  {
    std::vector<uint8_t> b;
    push_u32(b, kGgufMagic);
    push_u32(b, 3U);
    push_u64(b, 1ULL);
    push_u64(b, 0ULL);
    push_gguf_string(b, "overflow.weight");
    push_u32(b, 2U);
    push_u64(b, 1ULL << 40U);
    push_u64(b, 1ULL << 40U);
    push_u32(b, 30U); // BF16
    push_u64(b, 0ULL);
    pad_to_alignment(b, 32ULL);
    const std::string p = dir.file("dim_overflow.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 12. Tensor offset + size u64 overflow (offset = UINT64_MAX - 31, aligned to 32)
  {
    std::vector<uint8_t> b;
    push_u32(b, kGgufMagic);
    push_u32(b, 3U);
    push_u64(b, 1ULL);
    push_u64(b, 0ULL);
    push_gguf_string(b, "offset_ovf.weight");
    push_u32(b, 1U);
    push_u64(b, 16ULL);
    push_u32(b, 30U); // BF16 (32 bytes)
    push_u64(b, std::numeric_limits<uint64_t>::max() - 31ULL);
    pad_to_alignment(b, 32ULL);
    const std::string p = dir.file("offset_overflow.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 13. Unaligned tensor relative offset (offset = 7 with 32-byte alignment)
  {
    std::vector<uint8_t> b;
    push_u32(b, kGgufMagic);
    push_u32(b, 3U);
    push_u64(b, 1ULL);
    push_u64(b, 0ULL);
    push_gguf_string(b, "unaligned.weight");
    push_u32(b, 1U);
    push_u64(b, 16ULL);
    push_u32(b, 30U);
    push_u64(b, 7ULL); // not a multiple of 32
    pad_to_alignment(b, 32ULL);
    b.insert(b.end(), 64U, uint8_t{0});
    const std::string p = dir.file("unaligned_offset.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 14. Truncated tensor payload (file ends before tensor byte_size completes)
  {
    SyntheticTensorDef td{};
    td.name = "trunc.weight";
    td.dims = {64}; // 128 bytes in BF16
    td.ggml_type_id = 30U;
    td.payload.assign(128U, uint8_t{0xEEU});
    auto b = build_synthetic_gguf(3U, 32ULL, {}, {td});
    b.resize(b.size() - 40U); // truncate last 40 bytes of payload
    const std::string p = dir.file("truncated_payload.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }

  // 15. Duplicate tensor name
  {
    SyntheticTensorDef td{};
    td.name = "dup.weight";
    td.dims = {16};
    td.ggml_type_id = 30U;
    td.payload.assign(32U, uint8_t{0x01U});
    const auto b = build_synthetic_gguf(3U, 32ULL, {}, {td, td});
    const std::string p = dir.file("dup_tensor.gguf");
    write_bytes_to_file(p, b);
    CHECK(!reader.open_and_parse(p, &err));
  }
}


void test_large_directory_and_alignment(const ScopedTempDir& dir) {
  std::vector<SyntheticTensorDef> defs;
  for (uint32_t i=0;i<65537U;++i) {
    defs.push_back({"experts."+std::to_string(i),{1},0,{0,0,128,63}});
  }
  auto path=dir.file("unfused.gguf");
  write_bytes_to_file(path,build_synthetic_gguf(3,32,{},defs));
  GgufReader r;
  CHECK(r.open_and_parse(path));
  CHECK(r.tensor_count()==defs.size());
  auto* t=r.find_tensor("experts.65536");
  uint8_t data[4]{};
  CHECK(t && r.read_tensor_range(*t,0,data,4) && data[2]==128);
  CHECK(t && !r.read_tensor_range(*t,1,data,4));
  for (uint32_t a : {48U,16384U,2097152U}) {
    auto p=dir.file("aligned.gguf");
    write_bytes_to_file(p,build_synthetic_gguf(3,a,{make_kv_u32("general.alignment",a)},{defs.front()}));
    CHECK(r.open_and_parse(p));
    CHECK(r.alignment()==a);
    auto* first=r.find_tensor("experts.0");
    CHECK(first && r.read_tensor_range(*first,0,data,4));
  }
}

void test_projected_sibling_metadata(const ScopedTempDir& dir) {
  const auto first=dir.file("split-00001-of-00002.gguf");
  const auto second=dir.file("split-00002-of-00002.gguf");
  auto base=[](uint32_t n) {
    return std::vector<std::vector<uint8_t>>{
      make_kv_u32("split.no",n), make_kv_u32("split.count",2),
      make_kv_u32("split.tensors.count",2)};
  };
  auto h=base(0), tail=base(1);
  // A sibling may carry a duplicate tokenizer-sized metadata table; the
  // whole reader preserves only first-shard values and sibling geometry.
  tail.push_back(make_kv_u32_array("tokenizer.ggml.token_type",std::vector<uint32_t>(262144,123)));
  auto d1=SyntheticTensorDef{"a.weight",{1},0,{0,0,128,63}};
  auto d2=SyntheticTensorDef{"b.weight",{1},0,{0,0,0,64}};
  write_bytes_to_file(first,build_synthetic_gguf(3,32,h,{d1}));
  write_bytes_to_file(second,build_synthetic_gguf(3,32,tail,{d2}));
  GgufReader r;
  GgufReaderLimits budgets;
  budgets.max_total_kv_bytes=1U<<20;
  CHECK(!r.open_and_parse(second,nullptr,budgets));
  CHECK(r.open_pack_and_parse(first,nullptr,budgets));
  CHECK(r.tensor_count()==2U);
  std::vector<uint8_t> data;
  CHECK(r.read_tensor_bytes("b.weight",data) && data==d2.payload);
  CHECK(r.get_kv("tokenizer.ggml.token_type")==nullptr);
  // Even elided metadata must be well formed.
  std::vector<uint8_t> bad;
  push_gguf_string(bad,"bad.bool");push_u32(bad,static_cast<uint32_t>(GgufValueType::Bool));push_u8(bad,2);
  tail.push_back(bad);
  write_bytes_to_file(second,build_synthetic_gguf(3,32,tail,{d2}));
  CHECK(!r.open_pack_and_parse(first,nullptr,budgets));
  for (auto [f,l,valid] : std::vector<std::tuple<int,int,bool>>{
         {2,-1,true},{2,0,true},{2,1,true},{2,3,false},{3,2,false},
         {0,-1,true},{-1,-1,true},{-1,0,true},{-1,2,false},{-2,-1,false},{2,-2,false}}) {
    auto mk=[&](uint32_t id,int total) {
      auto fields=base(id);fields.pop_back();
      if(total>=0)fields.push_back(make_kv_u32("split.tensors.count",static_cast<uint32_t>(total)));
      if(total==-2)fields.push_back(make_kv_string("split.tensors.count","bad"));
      return fields;
    };
    write_bytes_to_file(first,build_synthetic_gguf(3,32,mk(0,f),{d1}));
    write_bytes_to_file(second,build_synthetic_gguf(3,32,mk(1,l),{d2}));
    CHECK(r.open_pack_and_parse(first,nullptr,budgets)==valid);
    if(valid) CHECK(r.read_tensor_bytes("b.weight",data)&&data==d2.payload);
    else CHECK(!r.is_parsed() && r.tensor_count()==0);
  }
  auto duplicate=base(0);duplicate.push_back(make_kv_u32("split.no",0));
  write_bytes_to_file(first,build_synthetic_gguf(3,32,duplicate,{d1}));
  CHECK(!r.open_and_parse(first));
  CHECK(!r.is_parsed() && r.kv_count()==0 && r.tensor_count()==0);
}

void test_parallel_payload_reads(const ScopedTempDir& dir) {
#if !defined(_WIN32)
  std::vector<SyntheticTensorDef> tensors;
  for (unsigned j=0; j<8; ++j) {
    SyntheticTensorDef t{};
    t.name="tensor."+std::to_string(j);
    t.dims={32768};
    t.ggml_type_id=30U;
    t.payload.assign(65536,static_cast<uint8_t>(j+17));
    tensors.push_back(std::move(t));
  }
  const std::string path=dir.file("parallel.gguf");
  write_bytes_to_file(path,build_synthetic_gguf(3U,32ULL,{},tensors));
  GgufReader reader;
  std::string err;
  CHECK(reader.open_and_parse(path,&err));
  std::atomic<unsigned> ready{0}, mismatch{0};
  std::vector<std::thread> threads;
  for (unsigned j=0;j<8;++j) threads.emplace_back([&,j]{
    std::vector<uint8_t> raw;
    ready.fetch_add(1);
    while(ready.load()!=8) std::this_thread::yield();
    for(unsigned i=0;i<128;++i){
      const auto& t=tensors[(i+j)%tensors.size()];
      if (!reader.read_tensor_bytes(t.name,raw) || raw!=t.payload) mismatch.fetch_add(1);
    }
  });
  for(auto& thread:threads)thread.join();
  CHECK(mismatch.load()==0);
  // A shortened file must not return buffered stale payload or partial bytes.
  std::error_code ec;
  std::filesystem::resize_file(path,std::filesystem::file_size(path)-1,ec);
  if(!ec) {
    std::vector<uint8_t> raw;
    CHECK(!reader.read_tensor_bytes(tensors.back().name,raw,&err) && raw.empty());
  }
#else
  (void)dir; // positional concurrent reads are a Linux contract.
#endif
}

void test_exact_draft_head_wire_loading(const ScopedTempDir& dir) {
  constexpr uint32_t H=32,V=4105;
  SyntheticTensorDef q4{"output.q4",{H,V},2,{}},mx{"output.mx",{H,V},39,{}};
  std::vector<float> x(H),ref_q(V),ref_m(V);
  for(uint32_t i=0;i<H;++i)x[i]=float(int32_t(i%9U)-4)*0.0625f;
  for(uint32_t r=0;r<V;++r) {
    push_u16(q4.payload,0x3c00U); // d=1
    push_u8(mx.payload,127U); // exponent scale=1
    double dq=0,dm=0;
    for(uint32_t j=0;j<16;++j) {
      const uint8_t lo=static_cast<uint8_t>((r+j)%16U),hi=static_cast<uint8_t>((r+2*j+3)%16U);
      const uint8_t q=static_cast<uint8_t>(lo|(hi<<4U));
      push_u8(q4.payload,q);push_u8(mx.payload,q);
      dq+=double(int(lo)-8)*x[j]+double(int(hi)-8)*x[j+16];
      dm+=double(detail::kMxfp4E2M1Lut[lo])*x[j]+double(detail::kMxfp4E2M1Lut[hi])*x[j+16];
    }
    ref_q[r]=static_cast<float>(dq);ref_m[r]=static_cast<float>(dm);
  }
  SyntheticTensorDef bf{"output.bf",{H,1},30,{}},half{"output.f16",{H,1},1,{}},fp{"output.f32",{H,1},0,{}};
  for(uint32_t i=0;i<H;++i){push_u16(bf.payload,0x3f80U);push_u16(half.payload,0x3c00U);push_f32(fp.payload,1.0f);}
  const auto path=dir.file("direct-head.gguf");
  write_bytes_to_file(path,build_synthetic_gguf(3,32,{}, {q4,mx,bf,half,fp}));
  GgufReader reader;
  std::string err;
  CHECK(reader.open_and_parse(path,&err));
  DraftLmHeadQuantConfig cfg{};
  QuantizedDraftLmHead head;
  std::vector<float> y;
  CHECK(head.pack_from_gguf(reader,q4.name,cfg,&err));
  CHECK(head.storage_bytes()==q4.payload.size()&&head.allocated_bytes()==head.storage_bytes());
  CHECK(head.project_to_fp32(x,y)&&y==ref_q);
  CHECK(head.pack_from_gguf(reader,mx.name,cfg,&err));
  CHECK(head.storage_bytes()==mx.payload.size()&&head.allocated_bytes()==head.storage_bytes());
  CHECK(head.project_to_fp32(x,y)&&y==ref_m);
  for(const auto* t:{&bf,&half,&fp}) {
    CHECK(head.pack_from_gguf(reader,t->name,cfg,&err));
    CHECK(head.project_to_fp32(x,y)&& y.size()==1U);
    CHECK(y[0]==std::accumulate(x.begin(),x.end(),0.0f));
    CHECK(head.allocated_bytes()==H*sizeof(float));
  }
  head.reset();CHECK(head.allocated_bytes()==0);
  const auto* t=reader.find_tensor(fp.name);
  CHECK(t!=nullptr);
  std::error_code ec;
  if(t)std::filesystem::resize_file(path,t->absolute_offset+t->byte_size-1U,ec);
  if(!ec)CHECK(!head.pack_from_gguf(reader,fp.name,cfg,&err)&&!head.is_packed()&&head.allocated_bytes()==0);
}
// File-backed, physical GGUF bytes reach the real CPU MoE entry point,
// not a synthetic serve/checksum stand-in. No model weights are downloaded.
void test_packed_cpu_matrix_and_moe(const ScopedTempDir& dir) {
  using namespace strata::nemochonk::cpu;
  constexpr uint32_t E=16,H=64,L=32,D=64;
  SyntheticTensorDef up{"up",{L,H,E},2,{}},down{"down",{H,L,E},30,{}};
  // Q4_0: d=1/8, q nibble=9 -> 1/8 (up).
  for(uint32_t e=0;e<E;++e)for(uint32_t r=0;r<H;++r) {
    push_u16(up.payload,0x3000);
    up.payload.insert(up.payload.end(),16,uint8_t(0x99U+(e%4)*0x11U));
  }
  // BF16: distinct expert values, down stays on its own actual wire type.
  for(uint32_t e=0;e<E;++e)for(uint32_t i=0;i<H*L;++i)
    push_u16(down.payload,static_cast<uint16_t>(0x3d80U+32U*(e%4)));
  std::vector<SyntheticTensorDef> tensors{up,down};
  constexpr uint32_t wire_ids[]={0,1,2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,30,39,40,42};
  for(uint32_t id:wire_ids) {
    const auto* layout=strata::quant::gguf_wire_layout(id);
    assert(layout);
    SyntheticTensorDef t{"q"+std::to_string(id),{256,3},id,{}};
    t.payload.resize(size_t(256/layout->elements)*layout->bytes*3);
    uint32_t rng=3+id;
    for(auto& b:t.payload){rng=rng*1664525U+1013904223U;b=static_cast<uint8_t>(rng>>24);}
    tensors.push_back(std::move(t));
  }
  const size_t wire_end=tensors.size();
  SyntheticTensorDef dense_up{"dense_up",{64,128},2,{}};
  for(uint32_t i=0;i<256;++i) {
    push_u16(dense_up.payload,0x3000);
    dense_up.payload.insert(dense_up.payload.end(),16,uint8_t(0x99+i%4));
  }
  SyntheticTensorDef dense_down{"dense_down",{128,64},30,{}};
  for(uint32_t i=0;i<128*64;++i)push_u16(dense_down.payload,static_cast<uint16_t>(0x3c00+i%4*16));
  SyntheticTensorDef dense_gate{"dense_gate",{64,128},1,{}};
  for(uint32_t i=0;i<64*128;++i)push_u16(dense_gate.payload,static_cast<uint16_t>(0x2800+i%4*16));
  tensors.push_back(dense_up);tensors.push_back(dense_down);tensors.push_back(dense_gate);
  const auto path=(dir.path()/"packed-mixed.gguf").string();
  write_bytes_to_file(path,build_synthetic_gguf(3,32,{},tensors));
  GgufReader reader;std::string err;
  CHECK(reader.open_and_parse(path,&err));
  PackedGgufCpuMatrix u,d,slice;
  CHECK(u.load(reader,"up",up.payload.size(),&err));CHECK(d.load(reader,"down",down.payload.size(),&err));
  CHECK(u.storage_bytes()==up.payload.size()&&u.matrix_count()==E && u.wire_type()==2);
  CHECK(d.storage_bytes()==down.payload.size()&&d.matrix_count()==E && d.wire_type()==30);
  CHECK(slice.load_experts(reader,"up",4,2,2U*H*18U,&err));
  CHECK(slice.matrix_count()==2&&slice.storage_bytes()==2U*H*18U);
  std::vector<float> a(L),b(L);
  CHECK(slice.matrix(1).decode_row(13,a));CHECK(u.matrix(5).decode_row(13,b)&&a==b);
  CHECK(!slice.load_experts(reader,"up",E,1,up.payload.size(),&err));
  CHECK(!slice.load_experts(reader,"up",0,2,2U*H*18U,&err)); // old+new peak budget
  CHECK(slice.matrix(1).decode_row(13,a)&&a==b); // failed reload preserved previous resident
  slice.reset();CHECK(slice.storage_bytes()==0 && !slice.matrix().valid());
  CHECK(slice.load_experts(reader,"up",0,2,2U*H*18U,&err));
  CHECK(!slice.matrix(2).valid()&&!slice.matrix().decode_row(H,a));
  slice.reset();
  CHECK(slice.load_rows(reader,"up",5,12,3,3U*18U,&err));
  CHECK(slice.matrix().rows()==3U&&slice.storage_bytes()==54U);
  CHECK(slice.matrix().decode_row(1,a)&&u.matrix(5).decode_row(13,b)&&a==b);
  CHECK(!slice.load_rows(reader,"up",E,0,2,1024,&err));
  CHECK(!slice.load_rows(reader,"up",5,H-1,2,1024,&err));
  CHECK(!slice.load_rows(reader,"up",5,0,0,1024,&err));


  // All recognized executable formats use the common canonical decoder,
  // with no separate registry admission or quant-guessing by filename.
  for(size_t i=2;i<wire_end;++i) {
    const auto& t=tensors[i];
    PackedGgufCpuMatrix m;
    CHECK(m.load(reader,t.name,t.payload.size(),&err));
    std::vector<float> x(256),r(256),ref(256),y(3),scratch;
    for(size_t k=0;k<x.size();++k)x[k]=float(int(k%17)-8)*0.03125f;
    const auto dec=strata::quant::prepare_f32_row_decoder(static_cast<strata::quant::Type>(t.ggml_type_id),256);
    CHECK(bool(dec));if(!dec)continue;
    CHECK(m.matrix().gemv(x,y,scratch));
    for(uint32_t row=0;row<3;++row) {
      CHECK(m.matrix().decode_row(row,r));
      CHECK(dec.decode(t.payload.data()+size_t(row)*dec.row_bytes(),ref.data()));
      CHECK(std::memcmp(r.data(),ref.data(),r.size()*4U)==0);
      double dot=0.0;
      for(size_t c=0;c<x.size();++c)dot+=double(std::isfinite(ref[c])?ref[c]:0.0f)*double(x[c]);
      const float v=float(dot);
      CHECK(y[row]==(std::isfinite(v)?v:0.0f));
    }
    CHECK(m.storage_bytes()==t.payload.size()&&scratch.size()==(t.ggml_type_id==0?0U:256U));
    std::vector<float> multi(5*256),out(5*3),oracle(5*3);
    for(size_t k=0;k<multi.size();++k)multi[k]=float(int(k%31)-15)*0.015625f;
    multi[256+5]=std::numeric_limits<float>::infinity();
    multi[4*256+2]=std::numeric_limits<float>::quiet_NaN();
    CHECK(m.matrix().gemv_batch(multi,out,scratch));
    for(size_t bidx=0;bidx<5;++bidx)
      CHECK(m.matrix().gemv(std::span<const float>(multi).subspan(bidx*256,256),
                            std::span<float>(oracle).subspan(bidx*3,3),scratch));
    CHECK(std::memcmp(out.data(),oracle.data(),out.size()*sizeof(float))==0);
    const int saved_mode=std::fegetround();
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
      CHECK(std::fesetround(mode)==0);
      for(size_t batch:{2U,3U,4U,5U,8U,9U}) {
        multi.resize(batch*256);out.resize(batch*3);oracle.resize(batch*3);
        for(size_t k=0;k<multi.size();++k)multi[k]=float(int(k%29)-14)*0.03125f;
        multi[256+5]=std::numeric_limits<float>::infinity();
        CHECK(m.matrix().gemv_batch(multi,out,scratch));
        for(size_t t=0;t<batch;++t)
          CHECK(m.matrix().gemv(std::span<const float>(multi).subspan(t*256,256),
                                std::span<float>(oracle).subspan(t*3,3),scratch));
        CHECK(std::memcmp(out.data(),oracle.data(),out.size()*sizeof(float))==0);
      }
    }
    CHECK(std::fesetround(saved_mode)==0);
    const std::array<uint32_t,5> ids{2,2,0,1,1};
    std::vector<float> emb(ids.size()*256);
    CHECK(m.matrix().gather_rows(ids,emb));
    for(size_t n=0;n<ids.size();++n) {
      CHECK(m.matrix().decode_row(ids[n],r));
      CHECK(std::memcmp(emb.data()+n*256,r.data(),r.size()*sizeof(float))==0);
    }
    auto before=emb;
    const std::array<uint32_t,5> badids{2,2,3,1,1};
    CHECK(!m.matrix().gather_rows(badids,emb)&&std::memcmp(emb.data(),before.data(),emb.size()*sizeof(float))==0);

  }

  std::vector<PackedGgufExpertPair> pairs(E);
  for(uint32_t e=0;e<E;++e)pairs[e]={u.matrix(e),d.matrix(e)};
  const auto dims=NemoChonkModelDims::compact_synthetic(16,E);
  CpuNemoChonkBackend backend;
  CHECK(backend.init(dims,NemoChonkBackendOpts{},&err));
  // Identity latent projections; first ten experts chosen by a distinct bias.
  std::vector<float> router(E*D,0),bias(E),ld(D*L,0),lu(D*L,0),x(D,0),y(D),ref(D,0);
  for(uint32_t e=0;e<E;++e)bias[e]=float(E-e);
  for(uint32_t i=0;i<L;++i){ld[size_t(i)*D+i]=1;lu[size_t(i)*L+i]=1;x[i]=float(i%7)*0.125f;}
  MoeStepWeights w{};w.w_router=router.data();w.router_load_balance_bias=bias.data();
  w.w_latent_down=ld.data();w.w_latent_up=lu.data();w.num_routed_experts=E;w.packed_cpu_experts=pairs;
  MoeStepDiagnostics diag;
  CHECK(backend.moe_512_top10_step(0,x.data(),w,y.data(),&diag));
  CHECK(diag.num_picks==kMoeTopK && diag.vram_hits==0 && diag.ram_hits==kMoeTopK);
  // Independent ordered dense reference, without invoking packed GEMV.
  const auto pick=route_512_top10_normalized_sigmoid(router.data(),bias.data(),E,w.routed_scale);
  for(uint32_t p=0;p<kMoeTopK;++p) {
    const uint32_t e=pick[p].expert_id;
    double dot=0.0;
    for(uint32_t i=0;i<L;++i)dot+=double(float(1+e%4)*0.125f)*double(x[i]);
    const float h=squared_relu_tanh_clamp16(float(dot));
    const float dw=strata::quant::f32_from_bf16(static_cast<uint16_t>(0x3d80U+32U*(e%4)));
    double sum=0.0;for(uint32_t j=0;j<H;++j)sum+=double(dw)*double(h);
    for(uint32_t i=0;i<L;++i)ref[i]+=pick[p].weight*float(sum);
  }
  CHECK(y==ref);
  // Actual CPU packed expert execution, not an isolated threadpool shim.
  // Reuse the same immutable resident up/down weights under 1/4/8 threads.
  for(uint32_t threads:{4U,8U}) {
    NemoChonkBackendOpts parallel_opts{};parallel_opts.cpu_threads=threads;
    CpuNemoChonkBackend parallel;
    CHECK(parallel.init(dims,parallel_opts,&err));
    std::vector<float> output(D),serial(D);
    const int prior=std::fegetround();
    for(int mode:{FE_TONEAREST,FE_UPWARD,FE_DOWNWARD}) {
      CHECK(std::fesetround(mode)==0);
      CHECK(backend.moe_512_top10_step(0,x.data(),w,serial.data()));
      CHECK(parallel.moe_512_top10_step(0,x.data(),w,output.data()));
      CHECK(std::memcmp(serial.data(),output.data(),output.size()*sizeof(float))==0);
    }
    std::fesetround(prior);
    CHECK(parallel.stats().packed_parallel_dispatches==3&&parallel.stats().packed_parallel_fallbacks==0);
    CHECK(parallel.stats().moe_vram_hits==0);
  }
  CHECK(backend.stats().moe_ram_hits==7U*kMoeTopK&&backend.stats().moe_vram_hits==0);
  // Resident expert grouping exercises actual identical routes plus varying
  // input and shortcut rows, preserving token-local pick order exactly.
  for(uint32_t threads:{1U,4U,8U})for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD}) {
    const int old_mode=std::fegetround();CHECK(std::fesetround(mode)==0);
    NemoChonkBackendOpts o{};o.cpu_threads=threads;
    CpuNemoChonkBackend serial,tiled;
    CHECK(serial.init(dims,o,&err)&&tiled.init(dims,o,&err));
    std::vector<float> xs(9*D),shortcuts(xs.size()),sout(xs.size()),tout(xs.size());
    for(size_t i=0;i<xs.size();++i){xs[i]=float(int(i%31)-15)*0.125f;shortcuts[i]=float(int(i%13)-6)*0.25f;}
    auto sw=w;sw.apply_shortcut_moe_pos1=true;
    for(size_t t=0;t<9;++t) {
      sw.shortcut_residual=shortcuts.data()+t*D;
      CHECK(serial.moe_512_top10_step(0,xs.data()+t*D,sw,sout.data()+t*D));
    }
    CHECK(tiled.moe_512_top10_batch(0,xs,sw,shortcuts,tout));
    CHECK(std::memcmp(sout.data(),tout.data(),sout.size()*sizeof(float))==0);
    CHECK(tiled.stats().moe_ram_hits==serial.stats().moe_ram_hits&&tiled.stats().moe_vram_hits==0);
    CHECK(std::fesetround(old_mode)==0);
  }

  w.packed_cpu_experts=std::span<const PackedGgufExpertPair>(pairs).first(E-1);
  CHECK(!backend.moe_512_top10_step(0,x.data(),w,y.data(),&diag));
  w.packed_cpu_experts=pairs;
  pairs[0].down={};CHECK(!backend.moe_512_top10_step(0,x.data(),w,y.data(),&diag));

  PackedGgufCpuMatrix du,dd,dg;
  CHECK(du.load(reader,dense_up.name,dense_up.payload.size(),&err));
  CHECK(dd.load(reader,dense_down.name,dense_down.payload.size(),&err));
  CHECK(dg.load(reader,dense_gate.name,dense_gate.payload.size(),&err));
  std::vector<float> uf(64*128),df(128*64),gf(64*128);
  for(uint32_t i=0;i<128;++i) {
    CHECK(du.matrix().decode_row(i,std::span<float>(uf).subspan(i*64,64)));
    CHECK(dg.matrix().decode_row(i,std::span<float>(gf).subspan(i*64,64)));
  }
  for(uint32_t i=0;i<64;++i)CHECK(dd.matrix().decode_row(i,std::span<float>(df).subspan(i*128,128)));
  DenseFfnWeights ff{};ff.w_up=uf.data();ff.w_down=df.data();
  PackedGgufDenseFfnWeights packed_ff{du.matrix(),dd.matrix(),std::nullopt};
  DenseFfnWeights fp{};fp.packed_wire=&packed_ff;
  CHECK(backend.dense_ffn_step(x.data(),ff,ref.data()));
  CHECK(backend.dense_ffn_step(x.data(),fp,y.data())&&y==ref);
  ff.w_gate=gf.data();packed_ff.gate=dg.matrix();
  CHECK(backend.dense_ffn_step(x.data(),ff,ref.data()));
  CHECK(backend.dense_ffn_step(x.data(),fp,y.data())&&y==ref);
  for(bool gated:{false,true}) {
    packed_ff.gate=gated?std::optional<PackedGgufCpuMatrixView>(dg.matrix()):std::nullopt;
    std::vector<float> xs(9*D),result(xs.size()),serial(xs.size());
    for(size_t i=0;i<xs.size();++i)xs[i]=float(int(i%31)-15)*0.0625f;
    CHECK(backend.dense_ffn_batch(xs,fp,result));
    for(size_t t=0;t<9;++t)CHECK(backend.dense_ffn_step(xs.data()+t*D,fp,serial.data()+t*D));
    CHECK(std::memcmp(result.data(),serial.data(),result.size()*sizeof(float))==0);
  }
  // Equal shapes alone do not imply a tied gate. Reuse only the exact
  // physical row interval, format and scale table. Compare against a
  // separately decoded equal-valued but independently owned gate.
  PackedGgufCpuMatrix twin_up;CHECK(twin_up.load(reader,"dense_up",dense_up.payload.size(),&err));
  CHECK(du.matrix().same_storage(du.matrix())&&!du.matrix().same_storage(twin_up.matrix()));
  CHECK(!du.matrix().subrows(0,64).same_storage(du.matrix().subrows(64,64)));
  std::vector<float> gate_x(3*D),tied_y(gate_x.size()),twin_y(gate_x.size());
  for(size_t i=0;i<gate_x.size();++i)gate_x[i]=float(int(i%23)-11)*0.25f;
  packed_ff.gate=twin_up.matrix();CHECK(backend.dense_ffn_batch(gate_x,fp,twin_y));
  packed_ff.gate=du.matrix();CHECK(backend.dense_ffn_batch(gate_x,fp,tied_y));
  CHECK(std::memcmp(twin_y.data(),tied_y.data(),tied_y.size()*sizeof(float))==0);
  packed_ff.gate=dd.matrix();CHECK(!backend.dense_ffn_step(x.data(),fp,y.data()));

  std::vector<float> logits1(128),logits2(128),lb(128,0.125f);
  CHECK(backend.lm_head_logits(x.data(),uf.data(),lb.data(),logits1.data(),128));
  CHECK(backend.lm_head_logits_packed(x,du.matrix(),lb,logits2)&&logits1==logits2);
  CHECK(!backend.lm_head_logits_packed(x,dd.matrix(),lb,logits2));
  std::vector<float> batch(7*64),out_batch(7*128),ref_batch(7*128);
  for(size_t i=0;i<batch.size();++i)batch[i]=float(int(i%15)-7)*0.125f;
  CHECK(backend.lm_head_logits_packed_batch(batch,du.matrix(),lb,out_batch));
  for(size_t i=0;i<7;++i)CHECK(backend.lm_head_logits(batch.data()+i*64,uf.data(),lb.data(),ref_batch.data()+i*128,128));
  CHECK(std::memcmp(out_batch.data(),ref_batch.data(),out_batch.size()*sizeof(float))==0);



  PackedCpuWeightBank bank;
  std::vector<PackedCpuBindingRequest> req{
    {"embed","dense_up",0,0,128,64},
    {"tied_head","dense_up",0,0,128,64},
    {"fused_q","dense_up",0,0,64,64},
    {"fused_k","dense_up",0,64,32,64},
    {"fused_v","dense_up",0,96,32,64},
    {"fused_v","dense_up",0,96,32,64},
    {"subset1","dense_down",0,4,4,128},
    {"subset2","dense_down",0,10,2,128}};
  std::vector<std::string> slots;
  slots.reserve(E);
  for(uint32_t e=0;e<E;++e)slots.push_back("expert"+std::to_string(e));
  for(uint32_t e=0;e<E;++e)req.push_back({slots[e],"up",e,0,H,L});
  const uint64_t expected_bytes=dense_up.payload.size()+up.payload.size()+6U*128U*2U;
  CHECK(bank.load_gguf(reader,req,expected_bytes,&err));
  CHECK(bank.physical_regions()==4&&bank.logical_bindings()==7+E&&bank.storage_bytes()==expected_bytes);
  CHECK(bank.view("embed").rows()==128&&bank.view("tied_head").rows()==128&&!bank.view("missing").valid());
  std::vector<float> row64(64),row64b(64),row128(128);
  CHECK(bank.view("fused_k").decode_row(2,row64)&&du.matrix().decode_row(66,row64b)&&row64==row64b);
  CHECK(bank.view("subset2").decode_row(1,row128)&&dd.matrix().decode_row(11,std::span<float>(df).first(128)));
  CHECK(std::equal(row128.begin(),row128.end(),df.begin()));
  CHECK(bank.view("expert5").decode_row(13,a)&&u.matrix(5).decode_row(13,b)&&a==b);
  CHECK(!bank.load_gguf(reader,req,expected_bytes,&err)); // old + new
  auto conflict=req;conflict.push_back({"embed","dense_down",0,0,64,128});
  CHECK(!bank.load_gguf(reader,conflict,expected_bytes*2,&err)&&bank.storage_bytes()==expected_bytes);
  auto moved=std::move(bank);
  CHECK(!bank.view("embed").valid()&&bank.storage_bytes()==0&&moved.storage_bytes()==expected_bytes);
  bank=std::move(moved);
  CHECK(bank.view("tied_head").decode_row(0,row64)&&!moved.view("embed").valid());
  std::error_code ec;
  const auto* last=reader.find_tensor(tensors.back().name);
  CHECK(last!=nullptr);
  if(last)std::filesystem::resize_file(path,last->absolute_offset+last->byte_size-1,ec);
  if(!ec)CHECK(!slice.load(reader,tensors.back().name,tensors.back().payload.size()+slice.storage_bytes(),&err));
}

struct PackedFixtureMatrix {
  std::string name;
  uint32_t cols=0,rows=0,type=0;
  cpu::PackedGgufCpuMatrix owner;
  std::vector<float> ref;

  SyntheticTensorDef def() const {
    SyntheticTensorDef t{name,{cols,rows},type,{}};
    const uint32_t n=cols*rows;
    if(type==0||type==1||type==30) {
      for(uint32_t i=0;i<n;++i) {
        const float w=float(int((i*13U+17U)%31U)-15)*0.00390625f;
        const uint32_t bits=std::bit_cast<uint32_t>(w);
        if(type==0)push_u32(t.payload,bits);
        else if(type==1)push_u16(t.payload,strata::quant::fp32_to_fp16(w));
        else push_u16(t.payload,static_cast<uint16_t>(bits>>16U));
      }
    }else{
      assert(cols%32==0);
      for(uint32_t b=0;b<n/32;++b) {
        if(type==39){push_u8(t.payload,121U);}
        else push_u16(t.payload,0x2400U); // scale 1/64
        if(type==3)push_u16(t.payload,0xac00U); // offset -1/16
        if(type==8) {
          for(uint32_t j=0;j<32;++j)push_u8(t.payload,static_cast<uint8_t>(int((b*7+j)%17)-8));
        }else{
          for(uint32_t j=0;j<16;++j)push_u8(t.payload,static_cast<uint8_t>((b*13+j*37)&255U));
        }
      }
    }
    return t;
  }

  bool load(const GgufReader& reader,std::string* err) {
    const auto* t=reader.find_tensor(name);
    if(!t||!owner.load(reader,name,t->byte_size,err))return false;
    ref.resize(size_t(rows)*cols);
    for(uint32_t r=0;r<rows;++r)
      if(!owner.matrix().decode_row(r,std::span<float>(ref).subspan(size_t(r)*cols,cols)))return false;
    return true;
  }
  cpu::PackedGgufCpuMatrixView view() const {return owner.matrix();}
};

void test_packed_attention_and_moe_projections(const ScopedTempDir& dir) {
  using namespace strata::nemochonk::cpu;
  // Real file payloads, compact 72-layer architecture dimensions. No
  // model download or claim of full Nano95B native inference.
  PackedFixtureMatrix conv{"conv",4,64,1,{},{}},
    q{"gq",64,32,2,{},{}},k{"gk",64,96,30,{},{}},v{"gv",64,96,3,{},{}},
    beta{"gb",64,6,0,{},{}},decay{"gd",64,2,1,{},{}},z{"gz",64,32,8,{},{}},go{"go",32,64,39,{},{}},
    dq{"dq",64,128,3,{},{}},dk{"dk",64,32,30,{},{}},dv{"dv",64,32,2,{},{}},
    dqi{"dqi",64,64,0,{},{}},dki{"dki",64,16,1,{},{}},doo{"do",128,64,2,{},{}},
    mr{"mr",64,16,30,{},{}},mld{"mld",64,32,2,{},{}},mlu{"mlu",32,64,2,{},{}},
    msu{"msu",64,64,3,{},{}},msd{"msd",64,64,30,{},{}};
  std::array<PackedFixtureMatrix*,19> matrices{&conv,&q,&k,&v,&beta,&decay,&z,&go,&dq,&dk,&dv,&dqi,&dki,&doo,&mr,&mld,&mlu,&msu,&msd};
  std::vector<SyntheticTensorDef> defs;
  for(const auto* m:matrices)defs.push_back(m->def());
  const auto path=(dir.path()/"packed-trunk.gguf").string();
  write_bytes_to_file(path,build_synthetic_gguf(3,32,{},defs));
  GgufReader reader;std::string err;
  CHECK(reader.open_and_parse(path,&err));
  for(auto* m:matrices)CHECK(m->load(reader,&err));
  PackedCpuWeightBank bank;
  std::vector<PackedCpuBindingRequest> bindings;
  uint64_t resident=0;
  for(const auto* m:matrices) {
    bindings.push_back({m->name,m->name,0,0,m->rows,m->cols});
    resident+=m->owner.storage_bytes();
  }
  CHECK(bank.load_gguf(reader,bindings,resident,&err)&&bank.storage_bytes()==resident);
  auto wired=[&](const PackedFixtureMatrix& m){return bank.view(m.name);};

  GdpStepWeights dense_g{};dense_g.conv_weight=conv.ref.data();dense_g.w_q=q.ref.data();
  dense_g.w_k_h3=k.ref.data();dense_g.w_v_h3=v.ref.data();dense_g.w_beta_h3=beta.ref.data();
  dense_g.w_decay=decay.ref.data();dense_g.w_z_gate=z.ref.data();dense_g.w_out=go.ref.data();
  PackedGgufGdpWeights wg{wired(conv),wired(q),wired(k),wired(v),wired(beta),wired(decay),wired(z),wired(go)};
  GdpStepWeights packed_g{};packed_g.packed_wire=&wg;
  // Deliberately mix retained FP32 with packed wire matrices on later runs.
  GdpStepWeights mixed_g=packed_g;mixed_g.w_decay=decay.ref.data();
  PackedGgufGdpWeights mixed_wg=wg;mixed_wg.decay.reset();mixed_g.packed_wire=&mixed_wg;
  DsaStepWeights dense_d{};dense_d.w_q=dq.ref.data();dense_d.w_k=dk.ref.data();dense_d.w_v=dv.ref.data();
  dense_d.w_o=doo.ref.data();dense_d.w_idx_q=dqi.ref.data();dense_d.w_idx_k=dki.ref.data();
  PackedGgufDsaWeights wd{wired(dq),wired(dk),wired(dv),wired(doo),wired(dqi),wired(dki)};
  DsaStepWeights packed_d{};packed_d.packed_wire=&wd;

  const auto dims=NemoChonkModelDims::compact_synthetic(64,16);
  auto huge=dims;huge.gdp_qk_dim=UINT32_MAX;
  CHECK(!huge.validate(&err));
  huge=dims;huge.dsa_head_dim=UINT32_MAX-1U;
  CHECK(!huge.validate(&err));
  for(bool fp8:{false,true}) {
    NemoChonkBackendOpts opts{};opts.fp8_dsa_kv=fp8;
    CpuNemoChonkBackend ref,packed;
    CHECK(ref.init(dims,opts,&err)&&packed.init(dims,opts,&err));
    std::vector<float> x(64),a(64),b(64);
    for(uint32_t t=0;t<32;++t) {
      for(uint32_t i=0;i<64;++i)x[i]=float(int((t*11+i*7)%23)-11)*0.03125f;
      CHECK(ref.gdp_linear_step(0,x.data(),dense_g,a.data()));
      CHECK(packed.gdp_linear_step(0,x.data(),t%2?packed_g:mixed_g,b.data()));
      CHECK(std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0);
      DsaStepDiagnostics da,db;
      CHECK(ref.dsa_sparse_mqa_step(0,t,x.data(),dense_d,a.data(),&da));
      CHECK(packed.dsa_sparse_mqa_step(0,t,x.data(),packed_d,b.data(),&db));
      CHECK(std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0&&da.selected_positions==db.selected_positions);
    }
    NemoChonkStateSnapshot sa,sb;
    CHECK(ref.snapshot_state(sa)&&packed.snapshot_state(sb));
    CHECK(sa.gdp_conv_states==sb.gdp_conv_states&&sa.gdp_recurrent_states==sb.gdp_recurrent_states&&
      sa.dsa_layer_seq_lens==sb.dsa_layer_seq_lens&&sa.dsa_k_fp8==sb.dsa_k_fp8&&sa.dsa_v_fp8==sb.dsa_v_fp8&&
      sa.dsa_idx_k_fp8==sb.dsa_idx_k_fp8&&sa.dsa_k_scales==sb.dsa_k_scales&&sa.dsa_v_scales==sb.dsa_v_scales&&
      sa.dsa_idx_k_scales==sb.dsa_idx_k_scales&&sa.dsa_k_f32==sb.dsa_k_f32&&sa.dsa_v_f32==sb.dsa_v_f32&&
      sa.dsa_idx_k_f32==sb.dsa_idx_k_f32);
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD}) {
      const int old_mode=std::fegetround();CHECK(std::fesetround(mode)==0);
      for(bool raw:{false,true}) {
        CpuNemoChonkBackend serial,tiled;
        CHECK(serial.init(dims,opts,&err)&&tiled.init(dims,opts,&err));
        constexpr size_t N=13;
        std::vector<float> in(N*dims.dim),sout(in.size()),tout(in.size()),
                           s_attn(in.size()),t_attn(in.size());
        for(size_t k=0;k<in.size();++k)in[k]=float(int((k*7+11)%47)-23)*0.015625f;
        const auto& w=raw?dense_g:packed_g;
        for(size_t t=0;t<N;++t)CHECK(serial.gdp_linear_step(0,in.data()+t*dims.dim,w,sout.data()+t*dims.dim));
        CHECK(tiled.gdp_linear_batch(0,in,w,tout));
        CHECK(std::memcmp(sout.data(),tout.data(),sout.size()*sizeof(float))==0);
        for(uint32_t kind=0;kind<3;++kind) {
          serial.reset_state();tiled.reset_state();
          auto d=raw?dense_d:packed_d;
          std::vector<float> idx_weights(dims.dsa_indexer_heads,kind==0?1.f:0.f);
          if(kind==1)idx_weights.back()=1.f;
          d.idx_head_weights=idx_weights.data();
          for(size_t t=0;t<N;++t)CHECK(serial.dsa_sparse_mqa_step(0,static_cast<uint32_t>(t),
              in.data()+t*dims.dim,d,s_attn.data()+t*dims.dim));
          // One tile straddles the dense/sparse boundary, the next appends
          // a sparse-only suffix. Include all/partial/zero head weights.
          const size_t first=10U*dims.dim;
          CHECK(tiled.dsa_sparse_mqa_batch(0,0,std::span<const float>(in).first(first),d,
                                           std::span<float>(t_attn).first(first)));
          CHECK(tiled.dsa_sparse_mqa_batch(0,10,std::span<const float>(in).subspan(first),d,
                                           std::span<float>(t_attn).subspan(first)));
          CHECK(std::memcmp(s_attn.data(),t_attn.data(),s_attn.size()*sizeof(float))==0);
          NemoChonkStateSnapshot p1,p2;CHECK(serial.snapshot_state(p1)&&tiled.snapshot_state(p2));
          CHECK(p1.dsa_layer_seq_lens==p2.dsa_layer_seq_lens&&p1.state_epoch==p2.state_epoch&&
                p1.dsa_k_fp8==p2.dsa_k_fp8&&p1.dsa_v_fp8==p2.dsa_v_fp8&&
                p1.dsa_idx_k_fp8==p2.dsa_idx_k_fp8&&p1.dsa_k_scales==p2.dsa_k_scales&&
                p1.dsa_v_scales==p2.dsa_v_scales&&p1.dsa_idx_k_scales==p2.dsa_idx_k_scales&&
                p1.dsa_k_f32==p2.dsa_k_f32&&p1.dsa_v_f32==p2.dsa_v_f32&&p1.dsa_idx_k_f32==p2.dsa_idx_k_f32);
        }
      }
      CHECK(std::fesetround(old_mode)==0);
    }
    // Present invalid packed view must refuse before committing recurrence,
    // even if a legitimate legacy FP32 pointer exists.
    auto badg=wg;badg.out=q.view();GdpStepWeights g=dense_g;g.packed_wire=&badg;
    CHECK(!packed.gdp_linear_step(0,x.data(),g,b.data()));
    auto badd=wd;badd.idx_q=dk.view();DsaStepWeights d=dense_d;d.packed_wire=&badd;
    CHECK(!packed.dsa_sparse_mqa_step(0,32,x.data(),d,b.data()));
    NemoChonkStateSnapshot after;CHECK(packed.snapshot_state(after));
    CHECK(after.state_epoch==sb.state_epoch&&after.gdp_conv_states==sb.gdp_conv_states&&
          after.gdp_recurrent_states==sb.gdp_recurrent_states&&after.dsa_layer_seq_lens==sb.dsa_layer_seq_lens);
  }

  // Packed router, latent and shared projections against the legacy FP32
  // projections with the same physical routed-expert table.
  std::vector<uint8_t> up(64*17),down(32*34);
  for(size_t i=0;i<up.size();i+=17){up[i]=121;std::fill_n(up.begin()+static_cast<std::ptrdiff_t>(i+1),16,uint8_t(0x11));}
  for(size_t i=0;i<down.size();i+=17){down[i]=121;std::fill_n(down.begin()+static_cast<std::ptrdiff_t>(i+1),16,uint8_t(0x22));}
  std::vector<BottleneckExpertWeights> table(16,{up.data(),down.data(),17,34});
  MoeStepWeights dm{};dm.w_router=mr.ref.data();dm.w_latent_down=mld.ref.data();dm.w_latent_up=mlu.ref.data();
  dm.w_shared_up=msu.ref.data();dm.w_shared_down=msd.ref.data();dm.routed_experts=table.data();dm.num_routed_experts=16;
  PackedGgufMoeWeights wm{wired(mr),wired(mld),wired(mlu),wired(msu),wired(msd)};
  MoeStepWeights mp=dm;mp.w_router=nullptr;mp.w_latent_down=nullptr;mp.w_latent_up=nullptr;mp.w_shared_up=nullptr;mp.w_shared_down=nullptr;mp.packed_wire=&wm;
  CpuNemoChonkBackend ref,packed;
  CHECK(ref.init(dims,NemoChonkBackendOpts{},&err)&&packed.init(dims,NemoChonkBackendOpts{},&err));
  std::vector<float> x(64),a(64),b(64);
  for(uint32_t t=0;t<10;++t) {
    for(uint32_t i=0;i<64;++i)x[i]=float(int((t*11+i*7)%23)-11)*0.03125f;
    CHECK(ref.moe_512_top10_step(0,x.data(),dm,a.data()));
    CHECK(packed.moe_512_top10_step(0,x.data(),mp,b.data()));
    CHECK(std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0);
  }
  auto invalid=wm;invalid.shared_down=go.view();mp.packed_wire=&invalid;
  CHECK(!packed.moe_512_top10_step(0,x.data(),mp,b.data()));
  // A real compact 72-sublayer forward chain on resident file-backed
  // operators. Layer weights intentionally tied for a small test fixture;
  // this is not a downloaded/verified production 95B model.
  mp.packed_wire=&wm;
  PackedGgufDenseFfnWeights dense_wire{wired(dq),wired(doo),std::nullopt};
  DenseFfnWeights dense{};dense.packed_wire=&dense_wire;
  std::vector<float> norm(dims.dim,1.0f);
  std::vector<PackedCpuLayerBinding> layers;
  for(char c:dims.hybrid_pattern) {
    PackedCpuLayerBinding l;l.norm=norm;
    if(c=='M')l.op=packed_g;
    else if(c=='*')l.op=packed_d;
    else if(c=='E'){l.op=mp;l.shortcut_from_previous_mixer=true;}
    else l.op=dense;
    layers.push_back(l);
  }
  PackedCpuForwardPlan plan{wired(dq),wired(dq),layers,norm,{},0};
  // Optional host timing of actual file-backed compact 72-sublayer
  // inference. This is intentionally not a GPU or full 95B benchmark.
  if(std::getenv("NEMOCHONK_PACKED_CPU_BENCH")) {
    std::vector<TokenId> ids(48);for(size_t i=0;i<ids.size();++i)ids[i]=TokenId((i*13+7)%dims.vocab_size);
    for(bool fp8:{false,true}) {
      NemoChonkBackendOpts opts{};opts.fp8_dsa_kv=fp8;opts.cpu_threads=1;
      CpuNemoChonkBackend refs,tiles;
      CHECK(refs.init(dims,opts,&err)&&tiles.init(dims,opts,&err));
      PackedCpuForwardRunner sr(refs,plan,1),tr(tiles,plan,8);
      std::vector<float> a,b;
      CHECK(sr.forward_tokens(0,ids,true,a)&&tr.forward_tokens(0,ids,true,b)&&a==b);
      std::array<double,5> serial{},tiled{};
      auto timed=[&](PackedCpuForwardRunner& r,std::vector<float>& result) {
        r.reset();const auto t0=std::chrono::steady_clock::now();
        CHECK(r.forward_tokens(0,ids,true,result));
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
      };
      for(size_t trial=0;trial<serial.size();++trial) {
        if(trial%2==0){serial[trial]=timed(sr,a);tiled[trial]=timed(tr,b);}
        else {tiled[trial]=timed(tr,b);serial[trial]=timed(sr,a);}
        CHECK(std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0);
      }
      std::sort(serial.begin(),serial.end());std::sort(tiled.begin(),tiled.end());
      std::printf("[CPU_BENCH compact72 T48 %s] tile1 %.3f ms tile8 %.3f ms, identical logits\n",
                   fp8?"FP8KV":"FP32KV",serial[2],tiled[2]);
    }
  }
  CpuNemoChonkBackend one_backend,batch_backend;
  CHECK(one_backend.init(dims,NemoChonkBackendOpts{},&err)&&batch_backend.init(dims,NemoChonkBackendOpts{},&err));
  PackedCpuForwardRunner one(one_backend,plan),batched(batch_backend,plan);
  CHECK(one.valid()&&batched.valid());
  std::array<TokenId,7> prompt{1,8,7,13,29,21,17};
  std::vector<float> a_head,b_head;
  for(uint32_t i=0;i<prompt.size();++i)
    CHECK(one.forward_tokens(i,std::span<const TokenId>(prompt).subspan(i,1),true,a_head));
  CHECK(batched.forward_tokens(0,prompt,false,b_head));
  CHECK(a_head==b_head&&batched.head_rows_projected()==1&&one.head_rows_projected()==prompt.size());
  for(uint32_t tile:{1U,2U,4U,8U,13U}) {
    CpuNemoChonkBackend tb,rb;
    CHECK(tb.init(dims,NemoChonkBackendOpts{},&err)&&rb.init(dims,NemoChonkBackendOpts{},&err));
    PackedCpuForwardRunner tiled(tb,plan,tile),serial(rb,plan,1);
    const std::array<TokenId,13> tokens{1,1,2,3,3,4,5,6,7,9,10,11,12};
    std::vector<float> a,b;
    CHECK(tiled.forward_tokens(0,tokens,true,a)&&serial.forward_tokens(0,tokens,true,b));
    CHECK(std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0);
    NemoChonkStateSnapshot ts,rs;CHECK(tb.snapshot_state(ts)&&rb.snapshot_state(rs));
    CHECK(ts.state_epoch==rs.state_epoch&&ts.seq_len==rs.seq_len&&
          ts.gdp_conv_states==rs.gdp_conv_states&&ts.gdp_recurrent_states==rs.gdp_recurrent_states&&
          ts.dsa_k_fp8==rs.dsa_k_fp8&&ts.dsa_v_fp8==rs.dsa_v_fp8&&ts.dsa_idx_k_fp8==rs.dsa_idx_k_fp8&&
          ts.dsa_k_f32==rs.dsa_k_f32&&ts.dsa_v_f32==rs.dsa_v_f32&&ts.dsa_idx_k_f32==rs.dsa_idx_k_f32);
  }

  CHECK(batched.begin_speculative(7,3));
  const std::array<TokenId,4> verify{4,5,6,7};
  CHECK(batched.forward_tokens(7,verify,true,b_head)&&batched.finish_speculative(9));
  CHECK(batched.replayed_tokens()==2&&batched.position()==9);
  for(uint32_t i=0;i<2;++i) {
    CHECK(one.forward_tokens(7+i,std::span<const TokenId>(verify).subspan(i,1),true,a_head));
    CHECK(std::equal(a_head.begin(),a_head.end(),b_head.begin()+static_cast<std::ptrdiff_t>(i*dims.vocab_size)));
  }
  const std::array<TokenId,1> next{22};
  CHECK(one.forward_tokens(9,next,true,a_head)&&batched.forward_tokens(9,next,true,b_head)&&a_head==b_head);
  CHECK(batched.begin_speculative(10,1));
  const std::array<TokenId,2> accepted{2,3};
  CHECK(batched.forward_tokens(10,accepted,true,b_head)&&batched.finish_speculative(12));
  CHECK(batched.begin_speculative(12,1)); // all accepted released the previous mark
  batched.abort_speculative();
  CHECK(batched.position()==12);
  // Actual NemoChonkLoop hook path on a fresh CPU runner, with no synthetic
  // drafter or prefix-restore routines.
  batched.reset();
  auto hooks=batched.loop_hooks();
  NemoChonkLoop loop(hooks,nullptr);
  NemoChonkLoopConfig cfg{};cfg.enable_prefix_cache=false;cfg.enable_snapshot_prefix_cache=false;
  cfg.enable_hisparse_kv=false;cfg.enable_mall_residency=false;cfg.enable_mtp=false;
  cfg.sampling.max_tokens=2;cfg.sampling.temperature=0;cfg.dsa_kv.max_context_tokens=64;
  auto result=loop.run(std::vector<TokenId>(prompt.begin(),prompt.end()),cfg);
  CHECK(result.ok&&result.output_tokens.size()==2&&batched.position()>=prompt.size());
  // Intermediate prefill results are never sampled; state-only chunks
  // must produce the same subsequent tokens regardless of chunk boundary.
  const auto reference_output=result.output_tokens;
  batched.reset();cfg.prefill_chunk_size=2;
  auto chunked=loop.run(std::vector<TokenId>(prompt.begin(),prompt.end()),cfg);
  CHECK(chunked.ok&&chunked.output_tokens==reference_output);
  CHECK(batched.head_rows_projected()==2); // final prompt and one decode
  batched.reset();cfg.sampling.max_tokens=0;
  const auto prefill_only=loop.run(std::vector<TokenId>(prompt.begin(),prompt.end()),cfg);
  CHECK(prefill_only.ok&&batched.position()==prompt.size()&&batched.head_rows_projected()==0);
  // Actual target logits are used for every verification. The test drafter
  // proposes either a previously observed greedy target token or a wrong
  // ID to exercise both the new commit hook and rollback/replay hook.
  cfg.enable_mtp_shortcut_pre_norm_guard=false;cfg.sampling.max_tokens=8;
  batched.reset();
  NemoChonkLoop plain(batched.loop_hooks(),nullptr);
  const auto baseline=plain.run(std::vector<TokenId>(prompt.begin(),prompt.end()),cfg);
  CHECK(baseline.ok&&baseline.output_tokens.size()==8);
  for(bool reject:{false,true}) {
    batched.reset();
    auto verify_hooks=batched.loop_hooks();
    verify_hooks.mtp_draft=[&](uint32_t pos,TokenId,uint32_t k) {
      std::vector<TokenId> drafts;
      const size_t off=pos-prompt.size()+1;
      for(uint32_t i=0;i<k&&off+i<baseline.output_tokens.size();++i)
        drafts.push_back(reject&&i==0?(baseline.output_tokens[off+i]+1U)%dims.vocab_size:baseline.output_tokens[off+i]);
      return drafts;
    };
    cfg.enable_mtp=true;
    NemoChonkLoop verify_loop(verify_hooks,nullptr);
    const auto verified=verify_loop.run(std::vector<TokenId>(prompt.begin(),prompt.end()),cfg);
    CHECK(verified.ok&&verified.output_tokens==baseline.output_tokens);
    CHECK(reject?verified.mtp_total_rolled_back>0:verified.mtp_total_rolled_back==0);
  }
  std::puts("[PASS] real compact 72-layer packed runner, terminal-only head, batched head, accepted/rejected MTP replay and loop hooks");

  std::puts("[PASS] mixed packed GDP/DSA state and MoE projection reference parity");
}

} // namespace

int main() {
  ScopedTempDir dir("nemochonk_test_gguf_reader");

  test_ggml_wire_layouts(dir);
  test_packed_cpu_matrix_and_moe(dir);
  test_packed_attention_and_moe_projections(dir);
  test_exact_draft_head_wire_loading(dir);
  test_tokenizer_metadata_budget(dir);
  test_large_directory_and_alignment(dir);
  test_projected_sibling_metadata(dir);
  test_valid_gguf_v3_and_v2_parsing(dir);
  test_parallel_payload_reads(dir);
  test_future_ggml_type_registration(dir);
  test_zero_ssd_72_sublayer_placement_classifier(dir);
  test_malformed_truncated_and_adversarial_files(dir);

  if (g_failures != 0) {
    std::cerr << "[FAIL] test_gguf_reader: " << g_failures << " check(s) failed.\n";
    return 1;
  }
  std::cout << "[PASS] test_gguf_reader: all GGUF v2/v3 binary reader, future-quant, "
               "0-SSD placement, and adversarial bounds tests passed.\n";
  return 0;
}

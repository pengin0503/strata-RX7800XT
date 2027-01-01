#include <array>
#include "nemochonk_test_util.hpp"
#include "nemochonk_safetensors_reader.hpp"
#include "cpu/nemochonk_packed_weight_bank.hpp"
#include <cfenv>

#include <cmath>
#include <cstdint>
#include <cstdio>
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

using strata::nemochonk::test_util::ScopedTempDir;

void append_le_u16(std::vector<uint8_t>& buf, uint16_t v) {
  buf.push_back(static_cast<uint8_t>(v & 0xFFU));
  buf.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
}

void append_le_u32(std::vector<uint8_t>& buf, uint32_t v) {
  for (unsigned i = 0; i < 4U; ++i) {
    buf.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void append_le_u64(std::vector<uint8_t>& buf, uint64_t v) {
  for (unsigned i = 0; i < 8U; ++i) {
    buf.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void append_le_f32(std::vector<uint8_t>& buf, float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  append_le_u32(buf, bits);
}

void append_bf16_vec(std::vector<uint8_t>& buf, const std::vector<float>& vals) {
  for (float v : vals) {
    append_le_u16(buf, f32_to_bf16_rne(v));
  }
}

void write_file_bytes(const std::filesystem::path& p, const std::vector<uint8_t>& data) {
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  CHECK(ofs.good());
  if (!data.empty()) {
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
  }
  CHECK(ofs.good());
}

void write_file_text(const std::filesystem::path& p, std::string_view text) {
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  CHECK(ofs.good());
  ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
  CHECK(ofs.good());
}

void write_safetensors_file(const std::filesystem::path& p,
                            std::string_view header_json,
                            const std::vector<uint8_t>& payload) {
  // Write the fixture without assembling a second copy of the weights.
  // The 8-byte wire prefix is fixed, then the header and payload follow.
  std::array<uint8_t,8> prefix{};
  const uint64_t length=static_cast<uint64_t>(header_json.size());
  for (size_t i=0;i<prefix.size();++i)
    prefix[i]=static_cast<uint8_t>((length>>(i*8U))&0xffU);
  std::ofstream ofs(p,std::ios::binary|std::ios::trunc);
  CHECK(ofs.good());
  ofs.write(reinterpret_cast<const char*>(prefix.data()),static_cast<std::streamsize>(prefix.size()));
  ofs.write(header_json.data(),static_cast<std::streamsize>(header_json.size()));
  if(!payload.empty()) ofs.write(reinterpret_cast<const char*>(payload.data()),static_cast<std::streamsize>(payload.size()));
  CHECK(ofs.good());
}

void test_bf16_in_place_widen_all_values() {
  ScopedTempDir tmp("nemochonk_bf16_in_place");
  const auto path=tmp.path()/"all.safetensors";
  constexpr uint32_t count=65536+7; // exercise every BF16 bit image and uneven tail
  std::vector<uint8_t> payload;
  for(uint32_t i=0;i<count;++i)append_le_u16(payload,uint16_t(i));
  const auto json="{\"tensor\":{\"dtype\":\"BF16\",\"shape\":["+
      std::to_string(count)+"],\"data_offsets\":[0,"+std::to_string(payload.size())+"]}}";
  write_safetensors_file(path,json,payload);
  SafetensorsShardReader shard;
  std::string err; CHECK(shard.open(path.string(),&err));
  std::vector<float> out;
  CHECK(shard.read_bf16_as_f32("tensor",out,&err));
  CHECK(out.size()==count);
  for(size_t i=0;i<out.size();++i) {
    uint32_t bits=0;std::memcpy(&bits,&out[i],4);
    CHECK(bits==(uint32_t(uint16_t(i))<<16));
  }
  // A reused vector must clear on short read from the same open descriptor.
  std::error_code ec;
  std::filesystem::resize_file(path,std::filesystem::file_size(path)-1,ec);
  if(!ec) CHECK(!shard.read_bf16_as_f32("tensor",out,&err) && out.empty());
}

void test_multi_shard_valid_loading_and_qscale_guard() {
  ScopedTempDir tmp("nemochonk_test_safetensors_valid");

  // -------------------------------------------------------------------------
  // Shard 1: BF16 trunk weight + paired qscale_weight (ratio max|W/scale| = 448)
  // -------------------------------------------------------------------------
  const float qscale = 0.00025f; // 1/4000; 448 * 0.00025 = 0.112
  const std::vector<float> wq_vals = {
      0.112f, -0.112f, 0.0561f, -0.0561f, 0.0f, 0.028f, -0.014f, 0.007f};
  std::vector<uint8_t> shard1_payload;
  append_bf16_vec(shard1_payload, wq_vals); // [0, 16)
  append_le_f32(shard1_payload, qscale);    // [16, 20)

  const std::string shard1_hdr = R"({
    "__metadata__": {"format": "pt", "model": "NemoChonk-Nano-95B-A7B-Preview"},
    "layers.0.attention.wq.weight": {
      "dtype": "BF16",
      "shape": [2, 4],
      "data_offsets": [0, 16]
    },
    "layers.0.attention.wq.qscale_weight": {
      "dtype": "F32",
      "shape": [],
      "data_offsets": [16, 20]
    }
  })";
  write_safetensors_file(tmp.path() / "consolidated-00001-of-00004.safetensors",
                         shard1_hdr,
                         shard1_payload);

  // -------------------------------------------------------------------------
  // Shard 2: Unpaired BF16 embeddings + cross-shard BF16 trunk weight wk
  // -------------------------------------------------------------------------
  const std::vector<float> emb_vals = {1.0f, -2.0f, 0.5f, 0.25f};
  const float wk_qscale = 0.0005f; // 448 * 0.0005 = 0.224
  const std::vector<float> wk_vals = {0.224f, -0.112f, 0.056f, 0.0f};
  std::vector<uint8_t> shard2_payload;
  append_bf16_vec(shard2_payload, emb_vals); // [0, 8)
  append_bf16_vec(shard2_payload, wk_vals);  // [8, 16)

  const std::string shard2_hdr = R"({
    "tok_embeddings.weight": {
      "dtype": "BF16",
      "shape": [2, 2],
      "data_offsets": [0, 8]
    },
    "layers.1.attention.wk.weight": {
      "dtype": "BF16",
      "shape": [2, 2],
      "data_offsets": [8, 16]
    }
  })";
  write_safetensors_file(tmp.path() / "consolidated-00002-of-00004.safetensors",
                         shard2_hdr,
                         shard2_payload);

  // -------------------------------------------------------------------------
  // Shard 3: Cross-shard qscale_weight for wk + MXFP4 expert tensor (2 blocks = 64 weights)
  // -------------------------------------------------------------------------
  std::vector<uint8_t> shard3_payload;
  append_le_f32(shard3_payload, wk_qscale); // [0, 4)

  // MXFP4 block 0: 16 nibble bytes + 1 E8M0 scale byte (exp = 127 -> scale = 1.0f)
  // Nibble 0 = 0x2 (+1.0), nibble 1 = 0xA (-1.0), nibble 2 = 0x7 (+6.0), nibble 3 = 0xF (-6.0),
  // remaining nibbles = 0x1 (+0.5).
  std::array<uint8_t, 17> blk0{};
  blk0[0] = static_cast<uint8_t>((0xAU << 4U) | 0x2U); // +1.0, -1.0
  blk0[1] = static_cast<uint8_t>((0xFU << 4U) | 0x7U); // +6.0, -6.0
  for (size_t i = 2U; i < 16U; ++i) {
    blk0[i] = static_cast<uint8_t>((0x1U << 4U) | 0x1U); // +0.5, +0.5
  }
  blk0[16] = 127U; // 2^(127-127) = 1.0f

  // MXFP4 block 1: exp = 125 -> scale = 2^-2 = 0.25f; all nibbles = 0x6 (+4.0) -> 4.0 * 0.25 = 1.0f
  std::array<uint8_t, 17> blk1{};
  for (size_t i = 0U; i < 16U; ++i) {
    blk1[i] = static_cast<uint8_t>((0x6U << 4U) | 0x6U);
  }
  blk1[16] = 125U; // 2^-2 = 0.25f

  shard3_payload.insert(shard3_payload.end(), blk0.begin(), blk0.end()); // [4, 21)
  shard3_payload.insert(shard3_payload.end(), blk1.begin(), blk1.end()); // [21, 38)

  const std::string shard3_hdr = R"({
    "layers.1.attention.wk.qscale_weight": {
      "dtype": "F32",
      "shape": [1],
      "data_offsets": [0, 4]
    },
    "layers.10.feed_forward.experts.0.w1.weight": {
      "dtype": "MXFP4",
      "shape": [2, 32],
      "data_offsets": [4, 38]
    }
  })";
  write_safetensors_file(tmp.path() / "consolidated-00003-of-00004.safetensors",
                         shard3_hdr,
                         shard3_payload);

  // -------------------------------------------------------------------------
  // Shard 4: Output head BF16 + 0-element tensor edge case
  // -------------------------------------------------------------------------
  std::vector<uint8_t> shard4_payload;
  append_bf16_vec(shard4_payload, {0.125f, -0.25f, 0.5f, -1.0f}); // [0, 8)
  const std::string shard4_hdr = R"({
    "output.weight": {
      "dtype": "BF16",
      "shape": [2, 2],
      "data_offsets": [0, 8]
    },
    "empty.placeholder": {
      "dtype": "BF16",
      "shape": [0, 4],
      "data_offsets": [8, 8]
    }
  })";
  write_safetensors_file(tmp.path() / "consolidated-00004-of-00004.safetensors",
                         shard4_hdr,
                         shard4_payload);

  // -------------------------------------------------------------------------
  // Consolidated Index JSON
  // -------------------------------------------------------------------------
  const std::string index_json = R"({
    "metadata": { "total_size": 82 },
    "weight_map": {
      "layers.0.attention.wq.weight": "consolidated-00001-of-00004.safetensors",
      "layers.0.attention.wq.qscale_weight": "consolidated-00001-of-00004.safetensors",
      "tok_embeddings.weight": "consolidated-00002-of-00004.safetensors",
      "layers.1.attention.wk.weight": "consolidated-00002-of-00004.safetensors",
      "layers.1.attention.wk.qscale_weight": "consolidated-00003-of-00004.safetensors",
      "layers.10.feed_forward.experts.0.w1.weight": "consolidated-00003-of-00004.safetensors",
      "output.weight": "consolidated-00004-of-00004.safetensors",
      "empty.placeholder": "consolidated-00004-of-00004.safetensors"
    }
  })";
  write_file_text(tmp.path() / "consolidated.safetensors.index.json", index_json);

  // Open consolidated reader
  ConsolidatedSafetensorsReader reader;
  std::string err;
  CHECK(reader.open_directory(tmp.path().string(), &err));
  if (!err.empty()) std::cerr << "unexpected err: " << err << "\n";
  CHECK(reader.is_open());
  CHECK(reader.shard_count() == 4U);
  CHECK(reader.tensor_count() == 8U);
  CHECK(reader.declared_total_size() == 82ULL);

  // Verify resolution metadata & exact offsets
  auto loc_wq = reader.resolve("layers.0.attention.wq.weight", &err);
  CHECK(loc_wq.has_value());
  CHECK(loc_wq->shard_filename == "consolidated-00001-of-00004.safetensors");
  CHECK(loc_wq->tensor.dtype == "BF16");
  CHECK(loc_wq->tensor.num_elements == 8ULL);
  CHECK(loc_wq->tensor.data_begin == 0ULL);
  CHECK(loc_wq->tensor.data_end == 16ULL);
  CHECK(loc_wq->tensor.byte_length == 16ULL);
  CHECK(loc_wq->tensor.file_offset == 8ULL + shard1_hdr.size());

  // 1. Mandatory E4M3 Grid Guard: reject InvalidMultiplyScale
  std::vector<float> out_f32;
  TrunkLoadReport report{};
  err.clear();
  CHECK(!reader.read_bf16_trunk_tensor("layers.0.attention.wq.weight",
                                       out_f32,
                                       TrunkScaleMode::InvalidMultiplyScale,
                                       &report,
                                       &err));
  CHECK(!err.empty());
  CHECK(out_f32.empty());

  // 2. Reject PreConvertedDirect when paired qscale_weight exists
  err.clear();
  CHECK(!reader.read_bf16_trunk_tensor("layers.0.attention.wq.weight",
                                       out_f32,
                                       TrunkScaleMode::PreConvertedDirect,
                                       &report,
                                       &err));
  CHECK(!err.empty());

  // 3. Valid E4M3GridRoundOnly load: rounds to E4M3 grid, NEVER multiplies W * qscale
  err.clear();
  CHECK(reader.read_bf16_trunk_tensor("layers.0.attention.wq.weight",
                                      out_f32,
                                      TrunkScaleMode::E4M3GridRoundOnly,
                                      &report,
                                      &err));
  CHECK(out_f32.size() == 8U);
  CHECK(report.has_qscale_weight);
  CHECK(report.qscale_tensor_name == "layers.0.attention.wq.qscale_weight");
  CHECK(std::fabs(report.qscale_value - qscale) < 1e-8f);
  CHECK(report.applied_mode == TrunkScaleMode::E4M3GridRoundOnly);
  CHECK(report.qscale_inspection.valid_e4m3_grid_marker);
  // Magnitude preserved (~0.112), NOT scaled down by 4000x (~0.000028)!
  CHECK(std::fabs(out_f32[0] - 0.112f) < 1e-3f);
  CHECK(out_f32[0] > 0.05f);
  CHECK(std::fabs(out_f32[1] + 0.112f) < 1e-3f);
  // Intermediate value 0.0561 -> BF16 -> E4M3 grid snap to 224 * 0.00025 = 0.056
  CHECK(std::fabs(out_f32[2] - 0.056f) < 1e-4f);
  CHECK(std::fabs(out_f32[3] + 0.056f) < 1e-4f);
  CHECK(out_f32[4] == 0.0f);

  // 4. Cross-shard BF16 + qscale_weight pair (weight in shard 2, qscale in shard 3)
  err.clear();
  CHECK(reader.read_bf16_trunk_tensor("layers.1.attention.wk.weight",
                                      out_f32,
                                      TrunkScaleMode::E4M3GridRoundOnly,
                                      &report,
                                      &err));
  CHECK(out_f32.size() == 4U);
  CHECK(report.has_qscale_weight);
  CHECK(report.qscale_inspection.valid_e4m3_grid_marker);
  CHECK(std::fabs(out_f32[0] - 0.224f) < 1e-3f);
  CHECK(std::fabs(out_f32[1] + 0.112f) < 1e-3f);

  // A second successful read into an existing sufficiently-large output
  // must reuse the allocation rather than hold two float buffers.
  auto* previous_buffer = out_f32.data();
  CHECK(reader.read_bf16_trunk_tensor("layers.0.attention.wq.weight",
                                      out_f32, TrunkScaleMode::E4M3GridRoundOnly,
                                      &report, &err));
  CHECK(out_f32.data() == previous_buffer);

  // 5. Unpaired BF16 tensor loads cleanly via direct path
  err.clear();
  CHECK(reader.read_bf16_trunk_tensor("tok_embeddings.weight",
                                      out_f32,
                                      TrunkScaleMode::E4M3GridRoundOnly,
                                      &report,
                                      &err));
  CHECK(!report.has_qscale_weight);
  CHECK(report.applied_mode == TrunkScaleMode::PreConvertedDirect);
  CHECK(out_f32.size() == 4U);
  CHECK(std::fabs(out_f32[0] - 1.0f) < 1e-6f);
  CHECK(std::fabs(out_f32[1] + 2.0f) < 1e-6f);

  // 6. MXFP4 expert tensor exact raw byte & dequantization verification
  std::vector<uint8_t> mxfp4_raw;
  err.clear();
  CHECK(reader.read_tensor_bytes("layers.10.feed_forward.experts.0.w1.weight", mxfp4_raw, &err));
  CHECK(mxfp4_raw.size() == 34U);
  std::array<uint8_t,17> packed_slice{};
  constexpr auto name="layers.10.feed_forward.experts.0.w1.weight";
  CHECK(reader.read_tensor_range(name,17,packed_slice,&err));
  CHECK(std::equal(packed_slice.begin(),packed_slice.end(),mxfp4_raw.begin()+17));
  CHECK(!reader.read_tensor_range(name,18,packed_slice,&err));
  CHECK(!reader.read_tensor_range(name,UINT64_MAX,packed_slice,&err));
  CHECK(!reader.read_tensor_range("missing",0,packed_slice,&err));
  CHECK(reader.read_tensor_range(name,34,{},&err));
  CHECK(!reader.read_tensor_bytes(name,mxfp4_raw,&err,33));
  CHECK(reader.read_tensor_bytes(name,mxfp4_raw,&err,34));

  std::vector<float> expert_f32;
  err.clear();
  CHECK(reader.read_mxfp4_expert_tensor("layers.10.feed_forward.experts.0.w1.weight",
                                        expert_f32,
                                        &err));
  CHECK(expert_f32.size() == 64U);
  CHECK(std::fabs(expert_f32[0] - 1.0f) < 1e-6f);
  CHECK(std::fabs(expert_f32[1] + 1.0f) < 1e-6f);
  CHECK(std::fabs(expert_f32[2] - 6.0f) < 1e-6f);
  CHECK(std::fabs(expert_f32[3] + 6.0f) < 1e-6f);
  CHECK(std::fabs(expert_f32[4] - 0.5f) < 1e-6f);
  CHECK(std::fabs(expert_f32[31] - 0.5f) < 1e-6f);
  CHECK(std::fabs(expert_f32[32] - 1.0f) < 1e-6f);
  CHECK(std::fabs(expert_f32[63] - 1.0f) < 1e-6f);

  cpu::PackedGgufCpuMatrix packed;
  for(const std::string tensor:{"layers.0.attention.wq.weight","layers.1.attention.wk.weight","tok_embeddings.weight"}) {
    packed.reset();
    CHECK(packed.load_safetensors(reader,tensor,4096,&err));
    std::vector<float> oracle;
    CHECK(reader.read_bf16_trunk_tensor(tensor,oracle,TrunkScaleMode::E4M3GridRoundOnly,nullptr,&err));
    const auto m=packed.matrix();
    const size_t n=static_cast<size_t>(m.rows())*m.cols();
    std::vector<float> got(n);
    for(uint32_t r=0;r<m.rows();++r)CHECK(m.decode_row(r,std::span<float>(got).subspan(size_t(r)*m.cols(),m.cols())));
    CHECK(oracle.size()==got.size()&&std::memcmp(got.data(),oracle.data(),got.size()*sizeof(float))==0);
    CHECK(packed.uses_scaled_e4m3_grid()==(tensor!="tok_embeddings.weight"));
  }
  packed.reset();CHECK(packed.load_safetensors(reader,name,34,&err));
  CHECK(packed.storage_bytes()==34&&!packed.uses_scaled_e4m3_grid()&&packed.uses_safetensors_mxfp4());
  std::vector<float> mx(64);
  CHECK(packed.matrix().decode_row(0,std::span<float>(mx).first(32)));
  CHECK(packed.matrix().decode_row(1,std::span<float>(mx).last(32)));
  CHECK(mx.size()==expert_f32.size()&&std::memcmp(mx.data(),expert_f32.data(),mx.size()*sizeof(float))==0);


  // Real cross-shard packed bank. Both scaled-grid aliases share a
  // complete validated physical tensor; adjacent MXFP4 rows coalesce,
  // while an unused raw BF16 half is never loaded.
  cpu::PackedCpuWeightBank bank;
  const std::vector<cpu::PackedCpuBindingRequest> req{
    {"grid","layers.0.attention.wq.weight",0,0,2,4},
    {"grid_alias","layers.0.attention.wq.weight",0,1,1,4},
    {"cross","layers.1.attention.wk.weight",0,0,1,2},
    {"mx0",name,0,0,1,32},{"mx1",name,0,1,1,32},
    {"mx1",name,0,1,1,32},{"raw","output.weight",0,1,1,2}};
  CHECK(bank.load_safetensors(reader,req,4096,&err));
  CHECK(bank.physical_regions()==4&&bank.logical_bindings()==6);
  CHECK(bank.storage_bytes()==(1024+8)+(1024+2)+34+4);
  std::vector<float> got(32),same(32),g1(4),g2(4),raw(2);
  CHECK(bank.view("mx0").decode_row(0,got)&&packed.matrix().decode_row(0,same)&&got==same);
  CHECK(bank.view("mx1").decode_row(0,got)&&packed.matrix().decode_row(1,same)&&got==same);
  CHECK(bank.view("grid").decode_row(1,g1)&&bank.view("grid_alias").decode_row(0,g2)&&g1==g2);
  CHECK(bank.view("raw").decode_row(0,raw)&&raw[0]==0.5f&&raw[1]==-1.0f);
  const auto before=bank.storage_bytes();
  CHECK(!bank.load_safetensors(reader,req,before,&err)&&bank.storage_bytes()==before);
  auto bad=req;bad.push_back({"raw","output.weight",0,0,1,2});
  CHECK(!bank.load_safetensors(reader,bad,8192,&err)&&bank.storage_bytes()==before);
  CHECK(bank.view("raw").decode_row(0,raw)&&raw[0]==0.5f);
  bank.clear();CHECK(bank.load_safetensors(reader,req,before,&err));
  CHECK(bank.storage_bytes()==before);

  // 7. Zero-element tensor edge case
  std::vector<uint8_t> empty_bytes;
  CHECK(reader.read_tensor_bytes("empty.placeholder", empty_bytes, &err));
  CHECK(empty_bytes.empty());

  // Bound descriptor pointers remain valid across move construction,
  // move-assignment over a populated directory, and close/reopen.
  ConsolidatedSafetensorsReader moved(std::move(reader));
  CHECK(moved.read_tensor_bytes("layers.10.feed_forward.experts.0.w1.weight", empty_bytes, &err));
  CHECK(empty_bytes == mxfp4_raw);
  CHECK(reader.open_directory(tmp.path().string(), &err));
  reader = std::move(moved);
  CHECK(reader.read_tensor_bytes("layers.10.feed_forward.experts.0.w1.weight", empty_bytes, &err));
  CHECK(empty_bytes == mxfp4_raw);
  CHECK(reader.resolve("layers.0.attention.wq.weight", &err)->tensor.file_offset == loc_wq->tensor.file_offset);
  CHECK(reader.read_bf16_trunk_tensor("layers.0.attention.wq.weight", out_f32,
                                      TrunkScaleMode::E4M3GridRoundOnly, &report, &err));
  reader.close();
  CHECK(!reader.is_open() && reader.tensor_count() == 0U);
  CHECK(!reader.has_tensor("layers.0.attention.wq.weight"));
  CHECK(!reader.read_tensor_bytes("layers.10.feed_forward.experts.0.w1.weight", empty_bytes, &err));
  CHECK(empty_bytes.empty());
  CHECK(reader.open_directory(tmp.path().string(), &err));
  CHECK(reader.read_tensor_bytes("layers.10.feed_forward.experts.0.w1.weight", empty_bytes, &err));
  CHECK(empty_bytes == mxfp4_raw);
}

void test_corrupted_and_out_of_bounds_shards() {
  ScopedTempDir tmp("nemochonk_test_safetensors_corrupt");
  SafetensorsShardReader shard;
  std::string err;

  // 1. File smaller than 8 bytes
  const auto tiny_path = tmp.path() / "tiny.safetensors";
  write_file_bytes(tiny_path, {1, 2, 3, 4});
  CHECK(!shard.open(tiny_path.string(), &err));

  // 2. Zero header length
  const auto zero_hdr = tmp.path() / "zero_hdr.safetensors";
  {
    std::vector<uint8_t> buf;
    append_le_u64(buf, 0ULL);
    write_file_bytes(zero_hdr, buf);
  }
  CHECK(!shard.open(zero_hdr.string(), &err));

  // 3. Header length exceeding 64 MiB cap (and uint64_t overflow attempt)
  const auto huge_hdr = tmp.path() / "huge_hdr.safetensors";
  {
    std::vector<uint8_t> buf;
    append_le_u64(buf, kMaxSafetensorsHeaderBytes + 1ULL);
    write_file_bytes(huge_hdr, buf);
  }
  CHECK(!shard.open(huge_hdr.string(), &err));

  const auto ovf_hdr = tmp.path() / "ovf_hdr.safetensors";
  {
    std::vector<uint8_t> buf;
    append_le_u64(buf, std::numeric_limits<uint64_t>::max() - 2ULL);
    write_file_bytes(ovf_hdr, buf);
  }
  CHECK(!shard.open(ovf_hdr.string(), &err));

  // 4. Truncated header (header_len > file_size - 8)
  const auto trunc_hdr = tmp.path() / "trunc_hdr.safetensors";
  {
    std::vector<uint8_t> buf;
    append_le_u64(buf, 1024ULL);
    buf.push_back('{');
    buf.push_back('}');
    write_file_bytes(trunc_hdr, buf);
  }
  CHECK(!shard.open(trunc_hdr.string(), &err));

  // 5. Inverted data_offsets (begin > end)
  const auto inv_off = tmp.path() / "inv_off.safetensors";
  write_safetensors_file(
      inv_off,
      R"({"t":{"dtype":"BF16","shape":[2],"data_offsets":[8,4]}})",
      std::vector<uint8_t>(16U, 0U));
  CHECK(!shard.open(inv_off.string(), &err));

  // 6. Out-of-bounds data_offsets (end > data_bytes)
  const auto oob_off = tmp.path() / "oob_off.safetensors";
  write_safetensors_file(
      oob_off,
      R"({"t":{"dtype":"BF16","shape":[8],"data_offsets":[0,16]}})",
      std::vector<uint8_t>(12U, 0U)); // only 12 bytes in payload
  CHECK(!shard.open(oob_off.string(), &err));

  // 7. Exact byte-length mismatch (data_offsets valid within file, but != shape * dtype_size)
  const auto mismatch_small = tmp.path() / "mismatch_small.safetensors";
  write_safetensors_file(
      mismatch_small,
      R"({"t":{"dtype":"BF16","shape":[4],"data_offsets":[0,6]}})", // expects 8, got 6
      std::vector<uint8_t>(16U, 0U));
  CHECK(!shard.open(mismatch_small.string(), &err));

  const auto mismatch_large = tmp.path() / "mismatch_large.safetensors";
  write_safetensors_file(
      mismatch_large,
      R"({"t":{"dtype":"BF16","shape":[4],"data_offsets":[0,10]}})", // expects 8, got 10
      std::vector<uint8_t>(16U, 0U));
  CHECK(!shard.open(mismatch_large.string(), &err));

  // 8. Shape product overflow (checked_mul_u64)
  const auto shape_ovf = tmp.path() / "shape_ovf.safetensors";
  write_safetensors_file(
      shape_ovf,
      R"({"t":{"dtype":"U8","shape":[17179869184,17179869184],"data_offsets":[0,0]}})",
      {});
  CHECK(!shard.open(shape_ovf.string(), &err));

  // 9. shape * dtype_size overflow (2^63 * 2 bytes overflows u64)
  const auto dtype_ovf = tmp.path() / "dtype_ovf.safetensors";
  write_safetensors_file(
      dtype_ovf,
      R"({"t":{"dtype":"BF16","shape":[9223372036854775808],"data_offsets":[0,0]}})",
      {});
  CHECK(!shard.open(dtype_ovf.string(), &err));

  // 10. Unsupported dtype
  const auto bad_dtype = tmp.path() / "bad_dtype.safetensors";
  write_safetensors_file(
      bad_dtype,
      R"({"t":{"dtype":"UNKNOWN_DTYPE","shape":[4],"data_offsets":[0,4]}})",
      std::vector<uint8_t>(4U, 0U));
  CHECK(!shard.open(bad_dtype.string(), &err));
}

void test_corrupted_index_and_bad_qscale_ratio() {
  ScopedTempDir tmp("nemochonk_test_safetensors_bad_idx");

  // 1. Path traversal in weight_map rejected
  write_file_text(tmp.path() / "traversal.index.json",
                  R"({"weight_map": {"w": "../escape.safetensors"}})");
  ConsolidatedSafetensorsReader reader;
  std::string err;
  CHECK(!reader.open_directory(tmp.path().string(), &err, "traversal.index.json"));

  // 2. Missing tensor in referenced shard rejected
  write_safetensors_file(tmp.path() / "shard_a.safetensors",
                         R"({"other":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
                         std::vector<uint8_t>(4U, 0U));
  write_file_text(tmp.path() / "missing_tensor.index.json",
                  R"({"weight_map": {"expected_missing": "shard_a.safetensors"}})");
  CHECK(!reader.open_directory(tmp.path().string(), &err, "missing_tensor.index.json"));

  // 3. Bad qscale_weight ratio (max|W/scale| == 1.0 != 448.0) rejected under strict check
  std::vector<uint8_t> bad_q_payload;
  append_bf16_vec(bad_q_payload, {0.5f, -0.5f}); // [0, 4)
  append_le_f32(bad_q_payload, 0.5f);            // [4, 8) -> ratio = 1.0 != 448.0
  write_safetensors_file(
      tmp.path() / "bad_qscale.safetensors",
      R"({
        "layers.0.attention.wv.weight": {"dtype":"BF16","shape":[2],"data_offsets":[0,4]},
        "layers.0.attention.wv.qscale_weight": {"dtype":"F32","shape":[],"data_offsets":[4,8]}
      })",
      bad_q_payload);
  write_file_text(tmp.path() / "bad_qscale.index.json",
                  R"({
                    "weight_map": {
                      "layers.0.attention.wv.weight": "bad_qscale.safetensors",
                      "layers.0.attention.wv.qscale_weight": "bad_qscale.safetensors"
                    }
                  })");
  CHECK(reader.open_directory(tmp.path().string(), &err, "bad_qscale.index.json"));

  std::vector<float> out_f32;
  TrunkLoadReport report{};
  err.clear();
  CHECK(!reader.read_bf16_trunk_tensor("layers.0.attention.wv.weight",
                                       out_f32,
                                       TrunkScaleMode::E4M3GridRoundOnly,
                                       &report,
                                       &err,
                                       true));
  CHECK(!err.empty());
}


void test_bulk_bf16_grid_scalar_parity() {
  // Exercise all finite BF16 bit patterns in the cached path, repeated,
  // at normal/subnormal scale and at a scale that may saturate. Include
  // non-BF16 floats to check the generic scalar fallback.
  std::vector<float> original;
  for (unsigned r=0; r<2; ++r) {
    for (uint32_t bits=0; bits<65536; ++bits) {
      const float w = bf16_to_f32(static_cast<uint16_t>(bits));
      if (std::isfinite(w)) original.push_back(w);
    }
  }
  original.push_back(0.100001f);
  for (float qscale : {0.0005f, std::numeric_limits<float>::denorm_min(), 1.f, 17.3f}) {
    auto out = original;
    float max_abs=0, ref_max=0;
    std::string err;
    CHECK(round_bf16_trunk_grid_bulk(out, qscale, max_abs, &err));
    for (size_t i=0; i<out.size(); ++i) {
      float expected=0;
      CHECK(round_trunk_bf16_to_e4m3_grid_checked(original[i],qscale,
          TrunkScaleMode::E4M3GridRoundOnly,expected,&err));
      CHECK(std::bit_cast<uint32_t>(out[i])==std::bit_cast<uint32_t>(expected));
      ref_max=std::max(ref_max,std::fabs(expected));
    }
    CHECK(max_abs==ref_max);
  }
  auto invalid=original;
  invalid.back()=std::numeric_limits<float>::infinity();
  float max_abs=0;
  CHECK(!round_bf16_trunk_grid_bulk(invalid,1.f,max_abs));
  invalid=original;
  CHECK(!round_bf16_trunk_grid_bulk(invalid,0.f,max_abs));
}


void test_mxfp4_in_place_blocks_and_tails() {
  ScopedTempDir tmp("nemochonk_mxfp4_in_place");
  const auto path = tmp.path()/"weights.safetensors";
  // Every valid exponent, every nibble, and tail lengths 1-33. The scalar
  // reference uses the old ldexp + explicit interleaved nibble formula.
  for (uint32_t n : {1u, 2u, 3u, 4u, 5u, 15u, 16u, 17u, 31u, 32u, 33u, 255u*32u+7u}) {
    const size_t blocks = (n+31)/32;
    std::vector<uint8_t> raw(blocks*17);
    for (size_t b=0; b<blocks; ++b) {
      for (unsigned i=0; i<16; ++i) raw[b*17+i]=static_cast<uint8_t>(i | ((15-i)<<4));
      raw[b*17+16]=static_cast<uint8_t>(b%255);
    }
    const auto json = "{\"x\":{\"dtype\":\"MXFP4\",\"shape\":["+std::to_string(n)+
                      "],\"data_offsets\":[0,"+std::to_string(raw.size())+"]}}";
    write_safetensors_file(path,json,raw);
    SafetensorsShardReader shard;
    std::string err; CHECK(shard.open(path.string(),&err));
    std::vector<float> actual, decoded;
    CHECK(shard.read_mxfp4_as_f32("x",actual,&err));
    CHECK(decode_mxfp4_blocks(raw.data(),raw.size(),n,decoded,&err));
    CHECK(actual.size()==n && decoded.size()==n);
    for (size_t i=0; i<actual.size() && i<decoded.size(); ++i) {
      const size_t b=i/32, j=i%32;
      const auto packed=raw[b*17+j/2];
      const auto code=static_cast<unsigned>((j%2)?packed>>4:packed&15U);
      const float ref=kSharedMxfp4E2M1Lut[code]*std::ldexp(1.f,int(raw[b*17+16])-127);
      CHECK(std::bit_cast<uint32_t>(actual[i])==std::bit_cast<uint32_t>(ref));
      CHECK(std::bit_cast<uint32_t>(decoded[i])==std::bit_cast<uint32_t>(ref));
    }
    // Reopen modified bytes to test strictly invalid E8M0 sentinel.
    raw.back()=255;
    shard.close(); write_safetensors_file(path,json,raw);
    CHECK(shard.open(path.string(),&err));
    CHECK(!shard.read_mxfp4_as_f32("x",actual,&err) && actual.empty());
  }
}


void test_exact_multiblock_wire_geometry() {
  QuantCodecRegistry reg;
  uint64_t elements=0, bytes=0;
  std::string err;
  CHECK(compute_exact_safetensors_byte_length("IQ2_S",{256,4},reg,elements,bytes,&err));
  CHECK(elements==1024 && bytes==328);
  CHECK(compute_exact_safetensors_byte_length("IQ3_S",{256,2},reg,elements,bytes,&err));
  CHECK(elements==512 && bytes==220);
  CHECK(compute_exact_safetensors_byte_length("IQ3_XXS",{256,100},reg,elements,bytes,&err));
  CHECK(elements==25600 && bytes==9800);
  CHECK(!compute_exact_safetensors_byte_length("Q4_K_M",{256,4},reg,elements,bytes,&err));
  CHECK(!reg.register_codec({"IQ2_S",256,2500,0,64,true,true,true,80}));
  CHECK(!reg.register_codec({"IQ2_S",128,2500,0,64,true,true,true,82}));
  CHECK(reg.register_codec({"CustomFixed",64,1585,2,64,true,true,true,16}));
  CHECK(compute_exact_safetensors_byte_length("CustomFixed",{130},reg,elements,bytes,&err));
  CHECK(elements==130 && bytes==48);
  CHECK(reg.register_codec({"LegacyNominal",64,1585,2,64,true,true,true}));
  CHECK(!compute_exact_safetensors_byte_length("LegacyNominal",{130},reg,elements,bytes,&err));
  ScopedTempDir tmp("nemo_exact_physical_wire");
  const auto path=tmp.path()/"weights.safetensors";
  auto header=[](uint64_t bytes){
    return "{\"x\":{\"dtype\":\"IQ2_S\",\"shape\":[256,4],\"data_offsets\":[0,"+
           std::to_string(bytes)+"]}}";
  };
  SafetensorsShardReader shard;
  write_safetensors_file(path,header(328),std::vector<uint8_t>(328));
  CHECK(shard.open(path.string(),&err));
  shard.close();
  write_safetensors_file(path,header(320),std::vector<uint8_t>(320));
  CHECK(!shard.open(path.string(),&err));
}

// All finite BF16 patterns plus repeated values: exact old dense grid
// rounding versus one-byte scaled E4M3 resident codes, across rounding modes.
void test_packed_grid_all_finite_bf16() {
  ScopedTempDir tmp("nemo_packed_grid_all");
  const auto path=tmp.path()/"grid.safetensors";
  std::vector<uint16_t> values;
  for(uint32_t b=0;b<65536;++b)
    if((b&0x7f80U)!=0x7f80U)values.push_back(static_cast<uint16_t>(b));
  values.resize(65536,0x3f80);
  for(float scale:{0.0005f,1.0f,1e-32f,1e30f}) {
    std::vector<uint8_t> raw;
    for(uint16_t b:values)append_le_u16(raw,b);
    append_le_f32(raw,scale);
    const auto n=values.size()*2;
    const std::string hdr="{\"grid.weight\":{\"dtype\":\"BF16\",\"shape\":[256,256],\"data_offsets\":[0,"+
      std::to_string(n)+"]},\"grid.qscale_weight\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":["+
      std::to_string(n)+","+std::to_string(n+4)+"]}}";
    write_safetensors_file(path,hdr,raw);
    SafetensorsShardReader reader;std::string err;
    CHECK(reader.open(path.string(),&err));
    const int prior=std::fegetround();
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
      CHECK(std::fesetround(mode)==0);
      cpu::PackedGgufCpuMatrix packed;
      const uint64_t persistent=values.size()+1024;
      // Tight real RAM budget gives a bounded odd conversion chunk; large
      // budget allows memoization of repeated BF16 bit patterns.
      for(uint64_t budget:{persistent+510,persistent+131072+65536}) {
        packed.reset();
        CHECK(packed.load_safetensors(reader,"grid.weight",budget,&err,false));
        CHECK(packed.storage_bytes()==persistent&&packed.uses_scaled_e4m3_grid());
        std::vector<float> got(256);
        for(uint32_t r=0;r<256;++r) {
          CHECK(packed.matrix().decode_row(r,got));
          for(uint32_t c=0;c<256;++c) {
            const float want=round_trunk_bf16_to_e4m3_grid(bf16_to_f32(values[r*256+c]),scale);
            CHECK(std::bit_cast<uint32_t>(want)==std::bit_cast<uint32_t>(got[c]));
          }
        }
      }
      CHECK(!packed.load_safetensors(reader,"grid.weight",packed.storage_bytes(),&err,false));
      CHECK(packed.uses_scaled_e4m3_grid());
    }
    std::fesetround(prior);
  }
  std::puts("[PASS] 2,097,152 exact packed-grid BF16 conversions (4 scales, 4 rounding modes, 2 budgets)");
}

// Independent wire values, including both nonfinite bytes and both zeros.
void test_day0_physical_numeric_rows() {
  ScopedTempDir tmp("nemo_day0_wires");
  const auto path=tmp.path()/"numeric.safetensors";
  const std::string hdr=R"({"fp":{"dtype":"F8_E4M3","shape":[16,16],"data_offsets":[0,256]},"aux8":{"dtype":"I8","shape":[1,2],"data_offsets":[256,258]},"aux16":{"dtype":"I16","shape":[1,2],"data_offsets":[258,262]}})";
  std::vector<uint8_t> data;
  for(unsigned i=0;i<256;++i)data.push_back(static_cast<uint8_t>(i));
  data.insert(data.end(),{0x80,0x7f,0x00,0x80,0xff,0x7f});
  write_safetensors_file(path,hdr,data);
  write_file_text(tmp.path()/"consolidated.safetensors.index.json",R"({"weight_map":{"fp":"numeric.safetensors","aux8":"numeric.safetensors","aux16":"numeric.safetensors"}})");
  ConsolidatedSafetensorsReader r;std::string err;
  CHECK(r.open_directory(tmp.path().string(),&err));
  cpu::PackedCpuWeightBank bank;
  const std::vector<cpu::PackedCpuBindingRequest> requests{{"a","fp",0,0,16,16},{"b","aux8",0,0,1,2},{"c","aux16",0,0,1,2}};
  CHECK(bank.load_safetensors(r,requests,262,&err));
  std::vector<float> decoded(16*19);const std::array<uint32_t,19> ids{8,3,3,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
  CHECK(bank.view("a").gather_rows(ids,decoded));
  for(size_t j=0;j<decoded.size();++j){
    const unsigned code=16*ids[j/16]+unsigned(j%16),m=code&7U,e=(code>>3)&15U;
    const float v=decoded[j];CHECK(std::signbit(v)==(code>=128));
    if(e==15&&m==7) CHECK(std::isnan(v));
    else {const float a=e?std::ldexp(1.f+float(m)/8,int(e)-7):float(m)/512;
          CHECK(v==(code>=128?-a:a));}
  }
  std::array<float,2> aux{};CHECK(bank.view("b").decode_row(0,aux)&&aux[0]==-128&&aux[1]==127);
  CHECK(bank.view("c").decode_row(0,aux)&&aux[0]==-32768&&aux[1]==32767);
}

void test_grid_partial_whole_tensor_guard() {
  ScopedTempDir tmp("nemo_grid_slice");const auto path=tmp.path()/"grid.safetensors";
  constexpr uint32_t N=32768;
  const std::string hdr=R"({"W.weight":{"dtype":"BF16","shape":[2,256,64],"data_offsets":[0,65536]},"W.qscale_weight":{"dtype":"F32","shape":[],"data_offsets":[65536,65540]}})";
  std::vector<uint8_t> bytes;
  for(size_t i=0;i<N;++i) append_le_u16(bytes,f32_to_bf16_rne(i==0?448.f:-1.f));
  append_le_f32(bytes,1.f); write_safetensors_file(path,hdr,bytes);
  write_file_text(tmp.path()/"consolidated.safetensors.index.json",R"({"weight_map":{"W.weight":"grid.safetensors","W.qscale_weight":"grid.safetensors"}})");
  ConsolidatedSafetensorsReader r;std::string err;CHECK(r.open_directory(tmp.path().string(),&err));
  cpu::PackedCpuWeightBank bank;
  const std::vector<cpu::PackedCpuBindingRequest> req{{"last","W.weight",1,255,1,64}};
  CHECK(bank.load_safetensors(r,req,4096,&err)&&bank.storage_bytes()==1088);
  std::array<float,64> o{};CHECK(bank.view("last").decode_row(0,o)&&o.front()==-1);
  r.close();bytes[0]=0xc0;bytes[1]=0x7f;
  write_safetensors_file(path,hdr,bytes);CHECK(r.open_directory(tmp.path().string(),&err));
  CHECK(!bank.load_safetensors(r,req,8192,&err));
  CHECK(bank.storage_bytes()==1088&&bank.view("last").decode_row(0,o)&&o.back()==-1);
}

void test_packed_rank3_raw_bank() {
  ScopedTempDir tmp("nemo_raw_rank3");
  const auto path=tmp.path()/"raw.safetensors";
  const std::string hdr=R"({"experts":{"dtype":"F32","shape":[4,3,2],"data_offsets":[0,96]}})";
  std::vector<uint8_t> raw;
  for(uint32_t i=0;i<24;++i)append_le_f32(raw,float(i));
  write_safetensors_file(path,hdr,raw);
  write_file_text(tmp.path()/"consolidated.safetensors.index.json",
                  R"({"weight_map":{"experts":"raw.safetensors"}})");
  ConsolidatedSafetensorsReader reader;std::string err;
  CHECK(reader.open_directory(tmp.path().string(),&err));
  cpu::PackedCpuWeightBank bank;
  const std::vector<cpu::PackedCpuBindingRequest> req{
    {"e0","experts",0,1,1,2},{"e1","experts",1,0,3,2},{"e2","experts",2,0,3,2},
    {"e3","experts",3,2,1,2},{"alias","experts",2,1,2,2}};
  CHECK(bank.load_safetensors(reader,req,64,&err));
  CHECK(bank.physical_regions()==3&&bank.logical_bindings()==5&&bank.storage_bytes()==64);
  std::array<float,2> out{};
  CHECK(bank.view("e0").decode_row(0,out)&&out[0]==2.f&&out[1]==3.f);
  CHECK(bank.view("e2").decode_row(2,out)&&out[0]==16.f&&out[1]==17.f);
  CHECK(bank.view("e3").decode_row(0,out)&&out[0]==22.f&&out[1]==23.f);
  CHECK(bank.view("alias").decode_row(0,out)&&out[0]==14.f&&out[1]==15.f);
  cpu::PackedGgufCpuMatrix partial;
  CHECK(!partial.load_safetensors_rows(reader,"experts",0,0,0,0,96,&err));
  CHECK(!partial.load_safetensors_rows(reader,"experts",0,2,1,1,96,&err));
  CHECK(partial.load_safetensors_rows(reader,"experts",2,1,1,1,8,&err));
  CHECK(partial.matrix().decode_row(0,out)&&out[0]==14.f);
  std::error_code ec;std::filesystem::resize_file(path,8U+hdr.size()+95U,ec);
  if(!ec) {
    CHECK(!bank.load_safetensors(reader,req,128,&err));
    CHECK(bank.storage_bytes()==64&&bank.view("e3").decode_row(0,out)&&out[1]==23.f);
  }
}

} // namespace

int main() {
  test_bf16_in_place_widen_all_values();
  test_packed_rank3_raw_bank();
  test_day0_physical_numeric_rows();
  test_grid_partial_whole_tensor_guard();
  test_packed_grid_all_finite_bf16();
  test_bulk_bf16_grid_scalar_parity();
  test_mxfp4_in_place_blocks_and_tails();
  test_exact_multiblock_wire_geometry();
  test_multi_shard_valid_loading_and_qscale_guard();
  test_corrupted_and_out_of_bounds_shards();
  test_corrupted_index_and_bad_qscale_ratio();

  if (g_failures != 0) {
    std::cerr << "[test_safetensors_reader] FAILED with " << g_failures << " failure(s).\n";
    return 1;
  }
  std::cout << "[test_safetensors_reader] ALL TESTS PASSED.\n";
  return 0;
}

#include "nemochonk_test_util.hpp"
#include "nemochonk_gguf_95b_mapper.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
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

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) {
    b.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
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

struct SyntheticKv {
  std::string key;
  GgufValueType type = GgufValueType::String;
  std::string str_val;
  uint32_t u32_val = 0;
};

struct SyntheticTensor {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t ggml_type_id = 0;
  uint64_t virtual_byte_size = 0; // used for header-only 95B files
  std::vector<uint8_t> payload;   // used for full-payload GGUF files
};

uint64_t align_up(uint64_t v, uint64_t a) {
  const uint64_t rem = v % a;
  return (rem == 0ULL) ? v : (v + (a - rem));
}

void write_synthetic_gguf(const std::string& path,
                          const std::vector<SyntheticKv>& kvs,
                          const std::vector<SyntheticTensor>& tensors,
                          bool write_payloads,
                          uint64_t alignment = 32ULL) {
  std::vector<uint8_t> buf;
  buf.reserve(64ULL * 1024ULL);

  // Header: magic, version=3, tensor_count, kv_count
  push_u32(buf, kGgufMagic);
  push_u32(buf, 3U);
  push_u64(buf, static_cast<uint64_t>(tensors.size()));
  push_u64(buf, static_cast<uint64_t>(kvs.size()));

  for (const auto& kv : kvs) {
    push_gguf_string(buf, kv.key);
    push_u32(buf, static_cast<uint32_t>(kv.type));
    if (kv.type == GgufValueType::String) {
      push_gguf_string(buf, kv.str_val);
    } else if (kv.type == GgufValueType::Uint32) {
      push_u32(buf, kv.u32_val);
    }
  }

  uint64_t rel_offset = 0ULL;
  for (const auto& t : tensors) {
    push_gguf_string(buf, t.name);
    push_u32(buf, static_cast<uint32_t>(t.dims.size()));
    for (uint64_t d : t.dims) {
      push_u64(buf, d);
    }
    push_u32(buf, t.ggml_type_id);
    push_u64(buf, rel_offset);

    const uint64_t sz = write_payloads ? static_cast<uint64_t>(t.payload.size()) : t.virtual_byte_size;
    rel_offset = align_up(rel_offset + sz, alignment);
  }

  pad_to_alignment(buf, alignment);

  if (write_payloads) {
    for (const auto& t : tensors) {
      buf.insert(buf.end(), t.payload.begin(), t.payload.end());
      pad_to_alignment(buf, alignment);
    }
  }

  write_bytes_to_file(path, buf);
}

// Builds a realistic full 72-sublayer NemoChonk-Nano-95B-A7B-Preview GGUF tensor list
// matching kHybridPattern (32 GDP + 8 DSA + 28 MoE w/ 512 routed + 1 shared + 4 Dense) + MTP.
std::vector<SyntheticTensor> build_realistic_95b_tensors(uint32_t embd_type_id,
                                                         uint32_t trunk_type_id,
                                                         uint32_t shared_type_id,
                                                         uint32_t routed_gate_type_id,
                                                         uint32_t routed_up_type_id,
                                                         uint32_t routed_down_type_id) {
  std::vector<SyntheticTensor> ts;
  ts.reserve(450);

  auto add = [&](std::string name, std::vector<uint64_t> dims, uint32_t tid) {
    SyntheticTensor t{};
    t.name = std::move(name);
    t.dims = std::move(dims);
    t.ggml_type_id = tid;
    t.virtual_byte_size = 32ULL; // aligned stride for header-only synthetic 95B tests
    ts.push_back(std::move(t));
  };

  // Global untied embeddings + final norm + lm_head
  add("token_embd.weight", {kDim, kVocabSize}, embd_type_id);
  add("output_norm.weight", {kDim}, 0U); // F32
  add("output.weight", {kDim, kVocabSize}, embd_type_id);

  std::vector<SublayerKind> kinds;
  const PatternSummary pat = parse_hybrid_pattern(kHybridPattern, &kinds);
  CHECK(pat.valid);

  for (uint32_t i = 0; i < kNumSublayers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    switch (kinds[i]) {
      case SublayerKind::GdpLinear:
        add(p + "attn_norm.weight", {kDim}, 0U);
        add(p + "ssm_in.weight", {kDim, 49152ULL}, trunk_type_id);
        add(p + "ssm_conv1d.weight", {kGdpConvKernel, kDim}, 0U);
        add(p + "ssm_a", {kGdpNumVHeads}, 0U);
        add(p + "ssm_out.weight", {49152ULL, kDim}, trunk_type_id);
        break;

      case SublayerKind::DsaSparse:
        add(p + "attn_norm.weight", {kDim}, 0U);
        add(p + "attn_q.weight", {kDim, 4096ULL}, trunk_type_id);
        add(p + "attn_k.weight", {kDim, kDsaHeadDim}, trunk_type_id);
        add(p + "attn_v.weight", {kDim, kDsaHeadDim}, trunk_type_id);
        add(p + "attn_indexer.weight", {kDim, 512ULL}, trunk_type_id);
        add(p + "attn_output.weight", {4096ULL, kDim}, trunk_type_id);
        break;

      case SublayerKind::MoeFfn:
        add(p + "ffn_norm.weight", {kDim}, 0U);
        add(p + "ffn_gate_inp.weight", {kDim, kMoeNumRoutedExperts}, 0U); // router
        // 1 shared expert (VRAM-resident)
        add(p + "ffn_gate_shexp.weight", {kDim, kHiddenDim * 2ULL}, shared_type_id);
        add(p + "ffn_up_shexp.weight", {kDim, kHiddenDim * 2ULL}, shared_type_id);
        add(p + "ffn_down_shexp.weight", {kHiddenDim * 2ULL, kDim}, shared_type_id);
        // 512 routed experts (DDR5 RAM / Hot-VRAM cache)
        // Bottleneck latent dimensions matching ~70.5B routed expert params across 28 MoE layers
        add(p + "ffn_gate_exps.weight", {kDim, kMoeExpertLatentDim, kMoeNumRoutedExperts},
            routed_gate_type_id);
        add(p + "ffn_up_exps.weight", {kMoeExpertLatentDim, 256ULL, kMoeNumRoutedExperts},
            routed_up_type_id);
        add(p + "ffn_down_exps.weight", {kMoeExpertLatentDim, kDim, kMoeNumRoutedExperts},
            routed_down_type_id);
        break;

      case SublayerKind::DenseFfn:
        add(p + "ffn_norm.weight", {kDim}, 0U);
        add(p + "ffn_gate.weight", {kDim, kHiddenDim}, trunk_type_id);
        add(p + "ffn_up.weight", {kDim, kHiddenDim}, trunk_type_id);
        add(p + "ffn_down.weight", {kHiddenDim, kDim}, trunk_type_id);
        break;
    }
  }

  // Built-in MTP speculative drafter layer
  add("mtp.norm.weight", {kDim}, 0U);
  add("mtp.eh_proj.weight", {kDim * 2ULL, kDim}, trunk_type_id);
  add("mtp.output.weight", {kDim, kDim}, trunk_type_id);

  return ts;
}

std::vector<SyntheticKv> build_standard_95b_kvs(std::string quantized_by) {
  return {
      {"general.architecture", GgufValueType::String, "nemochonk", 0U},
      {"general.name", GgufValueType::String, "NemoChonk-Nano-95B-A7B-Preview", 0U},
      {"general.quantized_by", GgufValueType::String, std::move(quantized_by), 0U},
      {"nemochonk.hybrid_pattern", GgufValueType::String, std::string(kHybridPattern), 0U},
      {"nemochonk.block_count", GgufValueType::Uint32, "", kNumSublayers},
      {"nemochonk.embedding_length", GgufValueType::Uint32, "", kDim},
      {"nemochonk.expert_count", GgufValueType::Uint32, "", kMoeNumRoutedExperts},
      {"nemochonk.expert_used_count", GgufValueType::Uint32, "", kMoeTopK},
      {"general.alignment", GgufValueType::Uint32, "", 32U},
  };
}

// ============================================================================
// Test 1: Mixed IQ3_S / IQ3_XXS 95B GGUF (ox-ox) -> 0-SSD Feasible,
//         All 28 MoE Sublayers Mapped (Including All 18 Late Blocks Past 27)
// ============================================================================

void test_mixed_iq3_95b_zero_ssd_and_late_moe_mapping(const ScopedTempDir& dir) {
  const std::string path = dir.file("nemochonk_95b_oxox_iq3_mixed.gguf");
  // GGML IDs: 12=Q4_K, 21=IQ3_S, 18=IQ3_XXS
  const auto kvs = build_standard_95b_kvs("ox-ox");
  const auto tensors = build_realistic_95b_tensors(
      /*embd=*/12U, /*trunk=*/21U, /*shared=*/21U,
      /*routed_gate=*/21U, /*routed_up=*/21U, /*routed_down=*/18U);
  write_synthetic_gguf(path, kvs, tensors, /*write_payloads=*/false);

  Gguf95bMapper mapper;
  GgufReaderLimits limits{};
  limits.strict_tensor_bounds = false; // header-only synthetic 95B GGUF

  AutoZeroSsdConfig cfg{}; // Defaults: RX 7800 XT 14.45 GiB VRAM + 28.0 GiB DDR5 RAM
  const Gguf95bMapResult res = mapper.map_and_plan_from_file(path, cfg, limits);

  CHECK(res.valid);
  CHECK(res.errors.empty());
  CHECK(res.flavor == CommunityGgufFlavor::OxOx);
  CHECK(res.has_token_embd);
  CHECK(res.has_output_lm_head);
  CHECK(res.has_output_norm);
  CHECK(res.has_mtp_drafter);

  // Full 72-sublayer breakdown
  CHECK(res.gdp_sublayers_mapped == kNumGdpLayers);
  CHECK(res.dsa_sublayers_mapped == kNumDsaLayers);
  CHECK(res.moe_sublayers_mapped == kNumMoeLayers);
  CHECK(res.dense_sublayers_mapped == kNumDenseLayers);
  CHECK(res.all_28_moe_sublayers_mapped);
  CHECK(res.missing_moe_sublayer_indices.empty());

  // Fix for `--n-cpu-moe 28` pitfall: verify all 18 late MoE sublayers past block 27 are mapped!
  CHECK(res.moe_sublayers_past_block_27 == 18U);
  std::set<uint32_t> moe_set(res.mapped_moe_sublayer_indices.begin(),
                             res.mapped_moe_sublayer_indices.end());
  for (uint32_t late_blk : {28U, 31U, 33U, 35U, 37U, 40U, 42U, 44U, 46U,
                            49U, 51U, 53U, 55U, 58U, 60U, 62U, 65U, 67U}) {
    CHECK(moe_set.count(late_blk) == 1U);
    CHECK(res.sublayers[late_blk].has_routed_experts);
    CHECK(res.sublayers[late_blk].has_router);
    CHECK(res.sublayers[late_blk].has_shared_expert);
    CHECK(res.sublayers[late_blk].routed_expert_bytes > 0ULL);
  }

  // Mixed IQ3 must NOT trigger uniform 2-bit reasoning_loop_risk
  CHECK(!res.reasoning_loop_risk);
  CHECK(!res.uniform_2bit_routed_experts);
  CHECK(res.min_routed_expert_bpw_x1000 == 3060U); // IQ3_XXS
  CHECK(res.max_routed_expert_bpw_x1000 == 3440U); // IQ3_S

  // Exact 0-SSD VRAM + RAM split computed from actual parsed GGUF byte sizes
  CHECK(res.placement.valid);
  CHECK(res.placement.vram_usable_bytes == kRx7800XtUsableVramBytes);
  CHECK(res.placement.ram_usable_bytes == kDdr5UsableRamBytes);
  CHECK(res.placement.fits_vram);
  CHECK(res.placement.fits_ram);
  CHECK(res.placement.zero_ssd_feasible);
  CHECK(res.placement.ssd_spill_bytes == 0ULL);
  CHECK(res.placement.hot_experts_per_layer > 0U);
  CHECK(res.placement.hot_experts_per_layer < kMoeNumRoutedExperts);
  CHECK(res.placement.hot_experts_per_layer + res.placement.cold_experts_per_layer ==
        kMoeNumRoutedExperts);
  CHECK(res.placement.hot_expert_vram_bytes + res.placement.cold_expert_ram_bytes ==
        res.placement.total_routed_expert_bytes);
  CHECK(res.placement.total_vram_bytes <= kRx7800XtUsableVramBytes);
  CHECK(res.placement.total_ram_bytes <= kDdr5UsableRamBytes);
}

// ============================================================================
// Test 2: Uniform IQ2_XXS Routed Experts (unsloth) -> reasoning_loop_risk=true
// ============================================================================

void test_uniform_iq2_xxs_warning(const ScopedTempDir& dir) {
  const std::string path = dir.file("nemochonk_95b_unsloth_iq2_xxs.gguf");
  // GGML IDs: 21=IQ3_S trunk, 16=IQ2_XXS routed experts (2.063 bpw <= 2.1)
  const auto kvs = build_standard_95b_kvs("unsloth");
  const auto tensors = build_realistic_95b_tensors(
      /*embd=*/21U, /*trunk=*/21U, /*shared=*/21U,
      /*routed_gate=*/16U, /*routed_up=*/16U, /*routed_down=*/16U);
  write_synthetic_gguf(path, kvs, tensors, /*write_payloads=*/false);

  Gguf95bMapper mapper;
  GgufReaderLimits limits{};
  limits.strict_tensor_bounds = false;

  const Gguf95bMapResult res = mapper.map_and_plan_from_file(path, AutoZeroSsdConfig{}, limits);

  CHECK(res.valid);
  CHECK(res.flavor == CommunityGgufFlavor::Unsloth);
  CHECK(res.all_28_moe_sublayers_mapped);
  CHECK(res.reasoning_loop_risk);
  CHECK(res.uniform_2bit_routed_experts);
  CHECK(res.avg_routed_expert_bpw_x1000 == 2063U);
  CHECK(!res.warnings.empty());
  CHECK(res.placement.zero_ssd_feasible);
}

// ============================================================================
// Test 3: Oversized Q8_0 95B GGUF (bartowski) -> 0-SSD Spill Rejection
// ============================================================================

void test_oversized_q8_0_spill_rejection(const ScopedTempDir& dir) {
  const std::string path = dir.file("nemochonk_95b_bartowski_q8_0.gguf");
  // GGML ID 8 = Q8_0 (~8.5 bpw) -> ~95+ GiB total, overflows both 14.45 GiB VRAM and 28 GiB RAM
  const auto kvs = build_standard_95b_kvs("bartowski");
  const auto tensors = build_realistic_95b_tensors(
      /*embd=*/8U, /*trunk=*/8U, /*shared=*/8U,
      /*routed_gate=*/8U, /*routed_up=*/8U, /*routed_down=*/8U);
  write_synthetic_gguf(path, kvs, tensors, /*write_payloads=*/false);

  Gguf95bMapper mapper;
  GgufReaderLimits limits{};
  limits.strict_tensor_bounds = false;

  const Gguf95bMapResult res = mapper.map_and_plan_from_file(path, AutoZeroSsdConfig{}, limits);

  CHECK(res.valid); // Parse & mapping succeeded; placement reports exact overflow / spill
  CHECK(res.flavor == CommunityGgufFlavor::Bartowski);
  CHECK(res.all_28_moe_sublayers_mapped);
  CHECK(!res.reasoning_loop_risk);
  CHECK(!res.placement.fits_vram);
  CHECK(!res.placement.fits_ram);
  CHECK(!res.placement.zero_ssd_feasible);
  CHECK(res.placement.vram_overflow_bytes > 0ULL);
  CHECK(res.placement.ram_overflow_bytes > 0ULL);
  CHECK(res.placement.ssd_spill_bytes ==
        res.placement.vram_overflow_bytes + res.placement.ram_overflow_bytes);
}

// ============================================================================
// Test 4: qscale_weight E4M3 Guard (max|W/s| == 448 -> Grid Marker, Never Multiply)
// ============================================================================

void test_qscale_weight_e4m3_guard(const ScopedTempDir& dir) {
  // 4a. Valid E4M3 grid marker payload in full-payload GGUF (max|W| = 2.24, s = 0.005 -> ratio = 448.0)
  {
    const std::string path = dir.file("nemochonk_qscale_valid.gguf");
    const auto kvs = build_standard_95b_kvs("llama.cpp");

    std::vector<uint8_t> w_payload;
    push_f32(w_payload, -2.24f);
    push_f32(w_payload, 1.12f);
    push_f32(w_payload, 0.56f);
    push_f32(w_payload, 2.24f);

    std::vector<uint8_t> s_payload;
    push_f32(s_payload, 0.005f);

    std::vector<SyntheticTensor> tensors = {
        {"blk.0.attn_qkv.weight", {4ULL}, 0U, 0ULL, w_payload},
        {"blk.0.attn_qkv.qscale_weight", {1ULL}, 0U, 0ULL, s_payload},
    };
    write_synthetic_gguf(path, kvs, tensors, /*write_payloads=*/true);

    Gguf95bMapper mapper;
    GgufReaderLimits strict_limits{};
    strict_limits.strict_tensor_bounds = true;

    const Gguf95bMapResult ok_res =
        mapper.map_and_plan_from_file(path, AutoZeroSsdConfig{}, strict_limits);
    CHECK(ok_res.valid);
    CHECK(ok_res.qscale_guard.guard_enforced);
    CHECK(ok_res.qscale_guard.passed);
    CHECK(ok_res.qscale_guard.qscale_tensor_count == 1U);
    CHECK(ok_res.qscale_guard.active_mode == TrunkScaleMode::E4M3GridRoundOnly);
    CHECK(ok_res.qscale_guard.inspections.size() == 1U);
    CHECK(ok_res.qscale_guard.inspections[0].valid_e4m3_grid_marker);
    CHECK(std::fabs(ok_res.qscale_guard.inspections[0].observed_ratio - 448.0f) < 1e-2f);

    bool found_marker = false;
    for (const auto& mt : ok_res.mapped_tensors) {
      if (mt.original_name == "blk.0.attn_qkv.qscale_weight") {
        found_marker = true;
        CHECK(mt.role == MappedTensorRole::QscaleGridMarker);
        CHECK(mt.is_qscale_grid_marker);
        CHECK(mt.never_multiply_scale);
        CHECK(mt.tier == GgufTensorTier::VramResident);
      }
    }
    CHECK(found_marker);

    // Explicitly requesting InvalidMultiplyScale must be rejected!
    AutoZeroSsdConfig bad_cfg{};
    bad_cfg.requested_trunk_scale_mode = TrunkScaleMode::InvalidMultiplyScale;
    const Gguf95bMapResult bad_res = mapper.map_and_plan_from_file(path, bad_cfg, strict_limits);
    CHECK(!bad_res.valid);
    CHECK(!bad_res.qscale_guard.passed);
    CHECK(!bad_res.errors.empty());
  }

  // 4b. Corrupt qscale_weight ratio (max|W/s| == 100.0 != 448.0) -> rejected by guard
  {
    const std::string path = dir.file("nemochonk_qscale_corrupt.gguf");
    const auto kvs = build_standard_95b_kvs("llama.cpp");

    std::vector<uint8_t> w_payload;
    push_f32(w_payload, 1.0f);
    push_f32(w_payload, -0.5f);

    std::vector<uint8_t> s_payload;
    push_f32(s_payload, 0.01f); // ratio = 100.0 != 448.0

    std::vector<SyntheticTensor> tensors = {
        {"blk.0.attn_qkv.weight", {2ULL}, 0U, 0ULL, w_payload},
        {"blk.0.attn_qkv.qscale_weight", {1ULL}, 0U, 0ULL, s_payload},
    };
    write_synthetic_gguf(path, kvs, tensors, /*write_payloads=*/true);

    Gguf95bMapper mapper;
    const Gguf95bMapResult res = mapper.map_and_plan_from_file(path);
    CHECK(!res.valid);
    CHECK(!res.qscale_guard.passed);
    CHECK(res.qscale_guard.inspections.size() == 1U);
    CHECK(!res.qscale_guard.inspections[0].valid_e4m3_grid_marker);
  }
}

// ============================================================================
// Test 5: Custom Future GGUF Quant Type IDs & Community Naming Variants
// ============================================================================

void test_custom_future_quant_id_and_naming_variants(const ScopedTempDir& dir) {
  // 5a. Safe future custom quant ID (2.85 bpw) + unfused/HF naming variants
  {
    const std::string path = dir.file("nemochonk_custom_quant_285.gguf");
    const auto kvs = build_standard_95b_kvs("llama.cpp");

    QuantFormatSpec future_safe{};
    future_safe.name = "BlockGTQ_2_85b";
    future_safe.block_size = 64U;
    future_safe.bits_per_weight_x1000 = 2850U;
    future_safe.alignment_bytes = 1U;
    future_safe.reasoning_quality_safe = true;

    const uint64_t expected_bytes = packed_weight_bytes(4096ULL, future_safe);
    std::vector<uint8_t> payload(static_cast<size_t>(expected_bytes), uint8_t{0x5A});

    std::vector<SyntheticTensor> tensors = {
        {"tok_embeddings.weight", {4096ULL}, 199U, 0ULL, payload},
        {"lm_head.weight", {4096ULL}, 199U, 0ULL, payload},
        {"model.layers.67.experts.12.w1.weight", {4096ULL}, 199U, 0ULL, payload},
        {"layers.65.ffn_latent_down_exps.weight", {4096ULL}, 199U, 0ULL, payload},
        {"nextn.eh_proj.weight", {4096ULL}, 199U, 0ULL, payload},
    };
    write_synthetic_gguf(path, kvs, tensors, /*write_payloads=*/true);

    Gguf95bMapper mapper;
    CHECK(mapper.register_custom_quant_type(199U, future_safe));

    const Gguf95bMapResult res = mapper.map_and_plan_from_file(path);
    CHECK(res.valid);
    CHECK(res.has_token_embd);
    CHECK(res.has_output_lm_head);
    CHECK(res.has_mtp_drafter);
    CHECK(!res.reasoning_loop_risk);
    CHECK(res.min_routed_expert_bpw_x1000 == 2850U);
    CHECK(res.sublayers[67].has_routed_experts);
    CHECK(res.sublayers[65].has_routed_experts);
    CHECK(res.moe_sublayers_past_block_27 == 2U);

    bool found_unfused = false;
    bool found_latent = false;
    for (const auto& mt : res.mapped_tensors) {
      CHECK(mt.codec_name == "BlockGTQ_2_85b");
      CHECK(mt.byte_size == expected_bytes);
      if (mt.original_name == "model.layers.67.experts.12.w1.weight") {
        found_unfused = true;
        CHECK(mt.is_routed_expert);
        CHECK(mt.expert_index.has_value() && *mt.expert_index == 12U);
        CHECK(mt.tier == GgufTensorTier::Ddr5RamHotVramCache);
      }
      if (mt.original_name == "layers.65.ffn_latent_down_exps.weight") {
        found_latent = true;
        CHECK(mt.role == MappedTensorRole::MoeRoutedExpertLatent);
        CHECK(mt.is_routed_expert);
      }
    }
    CHECK(found_unfused);
    CHECK(found_latent);
  }

  // 5b. Custom future ultra-low-bit quant ID (1.90 bpw <= 2.1) -> reasoning_loop_risk=true
  {
    const std::string path = dir.file("nemochonk_custom_quant_190.gguf");
    const auto kvs = build_standard_95b_kvs("llama.cpp");

    QuantFormatSpec future_low{};
    future_low.name = "FutureIQ1_9";
    future_low.block_size = 256U;
    future_low.bits_per_weight_x1000 = 1900U;
    future_low.alignment_bytes = 1U;
    future_low.reasoning_quality_safe = false;

    const uint64_t expected_bytes = packed_weight_bytes(4096ULL, future_low);
    std::vector<uint8_t> payload(static_cast<size_t>(expected_bytes), uint8_t{0xA5});

    std::vector<SyntheticTensor> tensors = {
        {"blk.60.ffn_down_exps.weight", {4096ULL}, 200U, 0ULL, payload},
    };
    write_synthetic_gguf(path, kvs, tensors, /*write_payloads=*/true);

    Gguf95bMapper mapper;
    CHECK(mapper.register_custom_quant_type(200U, future_low));

    const Gguf95bMapResult res = mapper.map_and_plan_from_file(path);
    CHECK(res.valid);
    CHECK(res.reasoning_loop_risk);
    CHECK(res.uniform_2bit_routed_experts);
    CHECK(res.avg_routed_expert_bpw_x1000 == 1900U);
  }
}

// The public 40-block file stores mixer 5 and routed FFN 6 together in block 3.
void test_split_pack(const ScopedTempDir& dir) {
  const auto head = dir.file("model-00001-of-00002.gguf");
  const auto tail = dir.file("model-00002-of-00002.gguf");
  auto split_meta = [](uint32_t id) -> std::vector<SyntheticKv> {
    return {{"split.no",GgufValueType::Uint32,"",id}, {"split.count",GgufValueType::Uint32,"",2},
            {"split.tensors.count",GgufValueType::Uint32,"",2}};
  };
  auto meta = split_meta(0);
  meta.push_back({"nemochonk.block_count",GgufValueType::Uint32,"",41});
  meta.push_back({"nemochonk.nextn_predict_layers",GgufValueType::Uint32,"",1});
  std::vector<uint8_t> a(32,11), b(32,37), got;
  write_synthetic_gguf(head,meta,{{"blk.0.test",{8},0,32,a}},true);
  auto set_tail=[&](std::string name,uint32_t id) {
    write_synthetic_gguf(tail,split_meta(id),{{name,{8},0,32,b}},true);
  };
  Gguf95bMapper mapper;
  CHECK(!mapper.map_and_plan_from_file(head).valid); // missing
  set_tail("blk.40.nextn.eh_proj.weight",1);
  auto merged=mapper.map_and_plan_from_file(head);
  CHECK(merged.valid && merged.has_mtp_drafter && merged.mapped_tensors.size()==2);
  CHECK(merged.mapped_tensors.size()==2 && merged.mapped_tensors[1].shard_index==1);
  CHECK(mapper.reader().read_tensor_bytes("blk.0.test",got) && got==a);
  CHECK(mapper.reader().read_tensor_bytes("blk.40.nextn.eh_proj.weight",got) && got==b);
  CHECK(!mapper.map_and_plan_from_file(tail).valid); // cannot start from shard 2
  set_tail("blk.0.test",1); CHECK(!mapper.map_and_plan_from_file(head).valid);
  CHECK(!mapper.reader().is_parsed());
  set_tail("blk.1.test",0); CHECK(!mapper.map_and_plan_from_file(head).valid);
}

void test_folded_block(const ScopedTempDir& dir) {
  const auto path = dir.file("folded.gguf");
  std::vector<SyntheticTensor> tensors;
  for (auto name : {"blk.3.attn_q.weight", "blk.3.ffn_up_exps.weight",
                    "blk.3.ffn_down_shexp.weight", "blk.3.ffn_gate_inp.weight"}) {
    tensors.push_back({name, {8}, 0, 0, std::vector<uint8_t>(32)});
  }
  write_synthetic_gguf(path, {{"nemochonk.block_count", GgufValueType::Uint32, "", 40}},
                       tensors, true);
  const auto result = Gguf95bMapper{}.map_and_plan_from_file(path);
  CHECK(result.valid);
  CHECK(result.mapped_tensors.size() == 4 && result.mapped_tensors.front().sublayer_index == 5);
  CHECK(result.sublayers[6].routed_expert_bytes == 32);
  CHECK(result.sublayers[6].has_shared_expert && result.sublayers[6].has_router);
}

} // namespace

int main() {
  ScopedTempDir tmp("strata_test_gguf_95b_mapper");

  test_mixed_iq3_95b_zero_ssd_and_late_moe_mapping(tmp);
  test_folded_block(tmp);
  test_split_pack(tmp);
  test_uniform_iq2_xxs_warning(tmp);
  test_oversized_q8_0_spill_rejection(tmp);
  test_qscale_weight_e4m3_guard(tmp);
  test_custom_future_quant_id_and_naming_variants(tmp);

  if (g_failures != 0) {
    std::cerr << "test_gguf_95b_mapper FAILED with " << g_failures << " failure(s).\n";
    return 1;
  }
  std::cout << "test_gguf_95b_mapper PASSED.\n";
  return 0;
}

#include "nemochonk_quant_engine_bridge.hpp"

#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::nemochonk;
using namespace strata::nemochonk::cpu;

// Deterministic PRNG for reproducible test weights and activations.
struct SplitMix32 {
  uint32_t state = 0x9E3779B9U;

  uint32_t next_u32() noexcept {
    state += 0x9E3779B9U;
    uint32_t z = state;
    z = (z ^ (z >> 16U)) * 0x85EBCA6BU;
    z = (z ^ (z >> 13U)) * 0xC2B2AE35U;
    return z ^ (z >> 16U);
  }

  float next_f32(float lo, float hi) noexcept {
    const float u = static_cast<float>(next_u32() & 0x00FFFFFFU) / static_cast<float>(0x01000000U);
    return lo + (hi - lo) * u;
  }
};

bool vectors_bit_identical(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
      return false;
    }
  }
  return true;
}

// ============================================================================
// 1. Standard GGUF & Strata S_K Mapping + Parity Against `engine/src/quant/`
// ============================================================================

void test_gguf_and_sk_contract_parity() {
  QuantEngineBridgeRegistry bridge;
  QuantCodecRegistry codec_reg;

  // Verify GGUF block sizes, byte sizes, activation types, and AVX-512 flags
  // against `engine/src/quant/types.cpp`, `strata-quant-common.h`, and `dot_avx512.cpp`.
  struct ExpectedGguf {
    const char* name;
    StrataGgufTypeId id;
    uint32_t blck;
    uint32_t bytes;
    StrataActivationFormat act;
    bool has_avx512_dot;
    bool has_avx512_x4;
  };

  const ExpectedGguf gguf_cases[] = {
      {"IQ2_XXS", StrataGgufTypeId::kIQ2_XXS, 256U, 66U,  StrataActivationFormat::kQ8_K, false, false},
      {"IQ2_XS",  StrataGgufTypeId::kIQ2_XS,  256U, 74U,  StrataActivationFormat::kQ8_K, false, false},
      {"IQ2_S",   StrataGgufTypeId::kIQ2_S,   256U, 82U,  StrataActivationFormat::kQ8_K, false, false},
      {"IQ3_XXS", StrataGgufTypeId::kIQ3_XXS, 256U, 98U,  StrataActivationFormat::kQ8_K, true,  true},
      {"IQ3_S",   StrataGgufTypeId::kIQ3_S,   256U, 110U, StrataActivationFormat::kQ8_K, true,  false},
      {"IQ4_NL",  StrataGgufTypeId::kIQ4_NL,  32U,  18U,  StrataActivationFormat::kQ8_0, true,  false},
      {"IQ4_XS",  StrataGgufTypeId::kIQ4_XS,  256U, 136U, StrataActivationFormat::kQ8_K, true,  true},
      {"Q4_0",    StrataGgufTypeId::kQ4_0,    32U,  18U,  StrataActivationFormat::kQ8_0, true,  true},
      {"Q4_K",    StrataGgufTypeId::kQ4_K,    256U, 144U, StrataActivationFormat::kQ8_K, true,  true},
      {"Q5_K",    StrataGgufTypeId::kQ5_K,    256U, 176U, StrataActivationFormat::kQ8_K, true,  true},
      {"Q6_K",    StrataGgufTypeId::kQ6_K,    256U, 210U, StrataActivationFormat::kQ8_K, true,  true},
      {"Q8_0",    StrataGgufTypeId::kQ8_0,    32U,  34U,  StrataActivationFormat::kQ8_0, true,  true},
      {"MXFP4_GGUF",   StrataGgufTypeId::kMXFP4,   32U,  17U,  StrataActivationFormat::kQ8_0, true,  true},
      {"NVFP4",   StrataGgufTypeId::kNVFP4,   64U,  36U,  StrataActivationFormat::kQ8_0, true,  false},
      {"F32",     StrataGgufTypeId::kF32,     1U,   4U,   StrataActivationFormat::kF32,  true,  false},
      {"F16",     StrataGgufTypeId::kF16,     1U,   2U,   StrataActivationFormat::kF16,  true,  false},
      {"BF16",    StrataGgufTypeId::kBF16,    1U,   2U,   StrataActivationFormat::kBF16, true,  false},
  };

  for (const auto& tc : gguf_cases) {
    const QuantEngineContract* c = bridge.find_contract(tc.name);
    assert(c != nullptr);
    assert(c->gguf_type_id == tc.id);
    assert(c->block_size == tc.blck);
    assert(c->bytes_per_block == tc.bytes);
    assert(c->alignment_bytes == kStrataCacheLineBytes);
    assert(c->activation_format == tc.act);
    assert(c->has_avx512_dot == tc.has_avx512_dot);
    assert(c->has_avx512_dot_x4 == tc.has_avx512_x4);
    assert(!c->is_custom_codec);
    assert(bridge.find_by_gguf_type(tc.id) == c);
  }

  // A real GGUF descriptor must never resolve the adjacent-nibble
  // local MXFP4 kernel even though both block sizes are 17 bytes.
  assert(bridge.find_by_gguf_type(StrataGgufTypeId::kMXFP4)==bridge.find_contract("MXFP4_GGUF"));
  assert(bridge.find_contract("MXFP4")->gguf_type_id==StrataGgufTypeId::kNone);
  assert(!bridge.has_executable_kernel("MXFP4_GGUF") && bridge.has_executable_kernel("MXFP4"));

  // Verify BF16 requires AVX-512 BF16 feature flag on Zen 5.
  const QuantEngineContract* bf16 = bridge.find_contract("BF16");
  assert(bf16 != nullptr);
  assert((bf16->required_zen5_features & kZen5FeatureAvx512Bf16) != 0U);

  // Verify aliases resolve cleanly.
  assert(bridge.find_contract("FP16") == bridge.find_contract("F16"));
  assert(bridge.find_contract("Q4_K_M") == bridge.find_contract("Q4_K"));
  assert(bridge.find_contract("MXFP8") == bridge.find_contract("MX8"));

  // Verify parity with `QuantCodecRegistry` for shared codecs.
  const char* shared_codecs[] = {
      "BF16", "FP16", "Q8_0", "MXFP4", "MXFP8", "Q4_K_M",
      "IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS", "BlockGTQ_3_0b",
  };
  for (const char* name : shared_codecs) {
    assert(bridge.verify_codec_registry_parity(codec_reg, name));
  }

  // Verify Strata S_K superblock byte formulas (`engine/include/strata/quant/sk_codecs.hpp`).
  struct ExpectedSk {
    const char* name;
    StrataSkCodeId code;
    uint32_t superblock_bytes;
  };

  const ExpectedSk sk_cases[] = {
      {"S1_25", StrataSkCodeId::kS1_25, 48U},
      {"S1_5",  StrataSkCodeId::kS1_5,  58U},
      {"S2_K",  StrataSkCodeId::kS2_K,  70U},
      {"S3_K",  StrataSkCodeId::kS3_K,  102U},
      {"S4_K",  StrataSkCodeId::kS4_K,  134U},
      {"S5_K",  StrataSkCodeId::kS5_K,  166U},
      {"S6_K",  StrataSkCodeId::kS6_K,  198U},
      {"S8_K",  StrataSkCodeId::kS8_K,  262U},
  };

  for (const auto& tc : sk_cases) {
    const QuantEngineContract* c = bridge.find_contract(tc.name);
    assert(c != nullptr);
    assert(c->family == StrataQuantEngineFamily::kStrataSk);
    assert(c->sk_code_id == tc.code);
    assert(c->block_size == kStrataSkQk);
    assert(c->bytes_per_block == tc.superblock_bytes);
    assert(sk_superblock_bytes(tc.code) == tc.superblock_bytes);
    assert(c->alignment_bytes == kStrataCacheLineBytes);
    assert(c->activation_format == StrataActivationFormat::kQ8_1_G64);
    assert((c->required_zen5_features & kZen5FeatureAvx512Vnni) != 0U);
    assert(c->has_avx512_dot);
    assert(c->has_avx512_dot_x4);
    assert(bridge.find_by_sk_code(tc.code) == c);
  }

  // Verify row byte & alignment formulas and non-multiple / overflow edge cases.
  const QuantEngineContract* q4k = bridge.find_contract("Q4_K");
  assert(q4k != nullptr);
  assert(strata_exact_row_bytes(*q4k, 3072ULL) == 12ULL * 144ULL); // 1728 B
  assert(strata_exact_row_bytes(*q4k, 768ULL) == 3ULL * 144ULL);   // 432 B
  assert(strata_exact_row_bytes(*q4k, 4096ULL) == 16ULL * 144ULL); // 2304 B
  assert(strata_exact_row_bytes(*q4k, 300ULL) == 0ULL);            // not a multiple of 256
  assert(strata_aligned_row_stride_bytes(*q4k, 768ULL) == 448ULL); // 432 -> 448 (64B aligned)
  assert((strata_aligned_row_stride_bytes(*q4k, 768ULL) % kStrataCacheLineBytes) == 0ULL);

  const QuantEngineContract* s8k = bridge.find_contract("S8_K");
  assert(s8k != nullptr);
  bool ovf = false;
  (void)strata_exact_row_bytes(*s8k, (std::numeric_limits<uint64_t>::max() / 256ULL) * 256ULL, &ovf);
  assert(ovf);

  std::printf("[PASS] test_gguf_and_sk_contract_parity\n");
}

// ============================================================================
// 2. Dispatch Plan Parity for NemoChonk-95B Dimensions (3072->768->4096->3072)
// ============================================================================

void test_dispatch_plan_95b_dims() {
  QuantEngineBridgeRegistry bridge;
  Zen5QuantBridgeExecutor exec(8U);

  const char* codecs[] = {"IQ2_S", "IQ3_XXS", "IQ3_S", "Q4_K", "Q8_0", "F16", "BF16",
                          "S4_K", "S5_K", "S6_K", "S8_K", "MXFP4"};
  for (const char* name : codecs) {
    const Zen5BridgeDispatchPlan plan = exec.build_dispatch_plan(bridge, name);
    assert(plan.valid);
    assert(plan.num_threads == 8U);
    assert(plan.alignment_bytes == kStrataCacheLineBytes);
    assert(plan.in_proj_row_bytes > 0ULL);
    assert(plan.up_row_bytes > 0ULL);
    assert(plan.down_row_bytes > 0ULL);
    assert(plan.out_proj_row_bytes == plan.up_row_bytes);
    assert(plan.in_proj_tile_rows >= kZen5MinTileRows);
    assert((plan.in_proj_tile_rows % kZen5CacheLineFloats) == 0U);
    assert((plan.up_tile_rows % kZen5CacheLineFloats) == 0U);
    assert((plan.down_tile_rows % kZen5CacheLineFloats) == 0U);
    assert((plan.out_proj_tile_rows % kZen5CacheLineFloats) == 0U);
  }

  // Unknown codec must produce invalid plan.
  assert(!exec.build_dispatch_plan(bridge, "UNKNOWN_CODEC_XYZ").valid);

  std::printf("[PASS] test_dispatch_plan_95b_dims\n");
}

// ============================================================================
// 3. Custom Future Quantization Codec Registration + Execution
// ============================================================================

// Example future codec: 1.58-bit ternary block of 64 weights packed as 16 bytes
// (4 trits/byte: 0->-1, 1->0, 2->+1) + 4-byte float scale = 20 bytes / 64 weights.
struct Ternary158Block64 {
  float scale = 1.0f;
  uint8_t packed[16]{};
};
static_assert(sizeof(Ternary158Block64) == 20U);

float dot_row_ternary158_g64(const uint8_t* weights, const float* act, uint32_t k) {
  if (!weights || !act || k == 0U) return 0.0f;
  const uint32_t blocks = k / 64U;
  double total = 0.0;
  for (uint32_t b = 0; b < blocks; ++b) {
    Ternary158Block64 blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(b) * sizeof(Ternary158Block64), sizeof(blk));
    const float scale = sanitize_finite_f32(blk.scale);
    if (scale == 0.0f) continue;
    const float* a = act + static_cast<size_t>(b) * 64U;
    float acc = 0.0f;
    for (uint32_t i = 0; i < 64U; ++i) {
      const uint8_t code = static_cast<uint8_t>((blk.packed[i >> 2U] >> ((i & 3U) * 2U)) & 0x03U);
      const float w = (code == 2U) ? 1.0f : ((code == 0U) ? -1.0f : 0.0f);
      acc += w * sanitize_finite_f32(a[i]);
    }
    total += static_cast<double>(acc * scale);
  }
  return sanitize_finite_f32(static_cast<float>(total));
}

void test_executable_registry_geometry_lifetime() {
  // A mutable executable registry is not authority to redefine a wire.
  ExpertDequantDotRegistry raw;
  assert(!raw.register_kernel("Q8_0", &dot_row_ternary158_g64,32,1));
  assert(raw.row_stride_bytes("Q8_0",32)==34);
  assert(raw.register_kernel("TernaryOnce",&dot_row_ternary158_g64,64,20));
  assert(!raw.register_kernel("TernaryOnce",&dot_row_ternary158_g64,32,8));
  assert(!raw.register_kernel("broken",&dot_row_ternary158_g64,0,8));
  std::string isa(64,'x');
  assert(raw.register_kernel("OwnedIsa",&dot_row_ternary158_g64,64,20,nullptr,isa.c_str()));
  std::fill(isa.begin(),isa.end(),'y');
  assert(std::string_view(raw.find("OwnedIsa")->active_isa)==std::string(64,'x'));

  QuantEngineBridgeRegistry bridge;
  assert(!bridge.register_alias("Q4_K_M","Q8_0"));
  QuantEngineContract duplicate = *bridge.find_contract("S4_K");
  duplicate.codec_id="AnotherS4";
  assert(!bridge.register_custom_codec(duplicate));
  // A physical external wire ID is recognized even if Nemo's metadata
  // subset does not currently expose it.
  QuantEngineContract invalid_wire;
  invalid_wire.codec_id="WrongTQ";
  invalid_wire.gguf_type_id=static_cast<StrataGgufTypeId>(34);
  invalid_wire.block_size=64;
  invalid_wire.bytes_per_block=20;
  assert(!bridge.register_custom_codec(invalid_wire));

  QuantEngineContract pending;
  pending.codec_id="PendingExact";
  pending.block_size=64;
  pending.bytes_per_block=20;
  assert(bridge.register_custom_codec(pending));
  // The raw registry may contain separately named experimental kernels.
  // A same-name but incompatible one must not claim this contract's plan.
  assert(bridge.dot_registry().register_kernel("PendingExact",&dot_row_ternary158_g64,64,8));
  assert(!bridge.has_executable_kernel("PendingExact"));
  std::vector<uint8_t> packed(20,0U);
  std::vector<float> x(64,1.f), out(1,77.f);
  Zen5QuantBridgeExecutor exec(1);
  assert(!exec.gemv_tiled(bridge,"PendingExact",packed.data(),0,x.data(),out.data(),1,64));
  assert(out[0]==77.f);
  QuantEngineContract raw_first;
  raw_first.codec_id="RawFirst"; raw_first.block_size=64; raw_first.bytes_per_block=20;
  assert(bridge.dot_registry().register_kernel("RawFirst",&dot_row_ternary158_g64,64,8));
  assert(!bridge.register_custom_codec(raw_first));
  // Metadata-only known formats still allow the existing zero-pick
  // no-op, without pretending they have an executable kernel.
  assert(!bridge.has_executable_kernel("Q4_K"));
  std::vector<float> latent(64,1.f),zero(64,44.f);
  assert(exec.execute_cold_experts_latent(bridge,"Q4_K",nullptr,0,nullptr,0,
                                          latent.data(),zero.data(),{64,64},true));
  assert(std::all_of(zero.begin(),zero.end(),[](float v){return v==0.f;}));
}

void test_custom_future_codec_registration_and_determinism() {
  QuantEngineBridgeRegistry bridge;

  // Reject invalid alignment (not power of two).
  QuantEngineContract bad{};
  bad.codec_id = "BadAlign";
  bad.block_size = 64U;
  bad.bytes_per_block = 20U;
  bad.alignment_bytes = 48U;
  assert(!bridge.register_custom_codec(bad, &dot_row_ternary158_g64));

  // Existing physical IDs, names and activations cannot be silently
  // reinterpreted by a custom registry entry.
  QuantEngineContract invalid_wire = *bridge.find_contract("Q8_0");
  invalid_wire.codec_id = "ConflictingQ8";
  invalid_wire.bytes_per_block = 32U;
  assert(!bridge.register_custom_codec(invalid_wire, &dot_row_ternary158_g64));
  invalid_wire = *bridge.find_contract("Q8_0");
  invalid_wire.codec_id = "DuplicateWireQ8";
  assert(!bridge.register_custom_codec(invalid_wire));
  invalid_wire = *bridge.find_contract("Q8_0");
  invalid_wire.activation_format = StrataActivationFormat::kF32;
  assert(!bridge.register_custom_codec(invalid_wire));
  assert(!bridge.register_alias("Q8_0","Q4_K"));

  // Register valid future 1.58-bit ternary codec.
  QuantEngineContract ternary{};
  ternary.codec_id = "Ternary158_G64";
  ternary.family = StrataQuantEngineFamily::kCustomExternal;
  ternary.activation_format = StrataActivationFormat::kF32;
  ternary.block_size = 64U;
  ternary.bytes_per_block = static_cast<uint32_t>(sizeof(Ternary158Block64));
  ternary.alignment_bytes = kStrataCacheLineBytes;
  ternary.preferred_isa_tier = Zen5IsaTier::kAvx512;
  ternary.arith_contract = Zen5ArithContract::kAvx2;
  ternary.required_zen5_features = kZen5Avx512CoreMask;
  ternary.has_avx512_dot = true;

  assert(bridge.register_custom_codec(ternary, &dot_row_ternary158_g64, &dot_row_ternary158_g64));
  const QuantEngineContract* found = bridge.find_contract("Ternary158_G64");
  assert(found != nullptr);
  assert(found->is_custom_codec);
  assert(bridge.has_executable_kernel("Ternary158_G64"));

  // Build synthetic bottleneck expert weights (latent=128, hidden=256) and run 1 vs 8 threads.
  const BottleneckExpertDims dims{128U, 256U};
  const uint32_t num_experts = 6U;
  const size_t up_stride = static_cast<size_t>(strata_exact_row_bytes(*found, dims.latent_dim));
  const size_t down_stride = static_cast<size_t>(strata_exact_row_bytes(*found, dims.hidden_dim));
  assert(up_stride == 2U * 20U);
  assert(down_stride == 4U * 20U);

  SplitMix32 rng{0x12345678U};
  auto make_ternary_matrix = [&](uint32_t rows, uint32_t k) {
    const uint32_t blocks_per_row = k / 64U;
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * blocks_per_row * sizeof(Ternary158Block64));
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t b = 0; b < blocks_per_row; ++b) {
        Ternary158Block64 blk{};
        blk.scale = rng.next_f32(0.05f, 0.25f);
        for (uint32_t j = 0; j < 16U; ++j) {
          uint8_t byte_val = 0U;
          for (uint32_t t = 0; t < 4U; ++t) {
            const uint8_t trit = static_cast<uint8_t>(rng.next_u32() % 3U);
            byte_val = static_cast<uint8_t>(byte_val | static_cast<uint8_t>(trit << (t * 2U)));
          }
          blk.packed[j] = byte_val;
        }
        std::memcpy(buf.data() + (static_cast<size_t>(r) * blocks_per_row + b) * sizeof(blk),
                    &blk, sizeof(blk));
      }
    }
    return buf;
  };

  std::vector<std::vector<uint8_t>> up_storage(num_experts);
  std::vector<std::vector<uint8_t>> down_storage(num_experts);
  std::vector<BottleneckExpertWeights> table(num_experts);
  for (uint32_t e = 0; e < num_experts; ++e) {
    up_storage[e] = make_ternary_matrix(dims.hidden_dim, dims.latent_dim);
    down_storage[e] = make_ternary_matrix(dims.latent_dim, dims.hidden_dim);
    table[e] = BottleneckExpertWeights{up_storage[e].data(), down_storage[e].data(), 0ULL, 0ULL};
  }

  std::vector<float> x_latent(dims.latent_dim);
  for (float& v : x_latent) v = rng.next_f32(-0.5f, 0.5f);

  const RoutedExpertPick picks[4] = {
      {4U, 0.35f}, {1U, 0.25f}, {5U, 0.22f}, {0U, 0.18f},
  };

  Zen5QuantBridgeExecutor exec1(1U);
  Zen5QuantBridgeExecutor exec4(4U);
  Zen5QuantBridgeExecutor exec8(8U);

  std::vector<float> out1(dims.latent_dim, 0.0f);
  std::vector<float> out4(dims.latent_dim, 0.0f);
  std::vector<float> out8(dims.latent_dim, 0.0f);

  assert(exec1.execute_cold_experts_latent(bridge, "Ternary158_G64", picks, 4U,
                                           table.data(), num_experts,
                                           x_latent.data(), out1.data(), dims));
  assert(exec4.execute_cold_experts_latent(bridge, "Ternary158_G64", picks, 4U,
                                           table.data(), num_experts,
                                           x_latent.data(), out4.data(), dims));
  assert(exec8.execute_cold_experts_latent(bridge, "Ternary158_G64", picks, 4U,
                                           table.data(), num_experts,
                                           x_latent.data(), out8.data(), dims));

  assert(vectors_bit_identical(out1, out4));
  assert(vectors_bit_identical(out1, out8));

  bool any_nonzero = false;
  for (float v : out8) {
    assert(std::isfinite(v));
    if (v != 0.0f) any_nonzero = true;
  }
  assert(any_nonzero);

  std::printf("[PASS] test_custom_future_codec_registration_and_determinism\n");
}

// ============================================================================
// 4. Bit-Identical 1-Thread vs 4-Thread vs 8-Thread Full Cold-Expert Pipeline
//    (3072 -> 768 -> 4096 -> 3072) via Zen5QuantBridgeExecutor
// ============================================================================

std::vector<uint8_t> make_q8_0_matrix(uint32_t rows, uint32_t k, SplitMix32& rng) {
  assert((k % kQ8_0BlockSize) == 0U);
  const uint32_t blocks_per_row = k / kQ8_0BlockSize;
  std::vector<uint8_t> buf(static_cast<size_t>(rows) * blocks_per_row * kQ8_0BytesPerBlock);
  int8_t qs[32];
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
      for (uint32_t i = 0; i < 32U; ++i) {
        qs[i] = static_cast<int8_t>(static_cast<int32_t>(rng.next_u32() % 65U) - 32);
      }
      const uint16_t d = fp32_to_fp16(rng.next_f32(0.002f, 0.015f));
      pack_q8_0_block(qs, d,
                      buf.data() + (static_cast<size_t>(r) * blocks_per_row + b) * kQ8_0BytesPerBlock);
    }
  }
  return buf;
}

std::vector<uint8_t> make_mxfp4_matrix(uint32_t rows, uint32_t k, SplitMix32& rng) {
  assert((k % kMxfp4BlockSize) == 0U);
  const uint32_t blocks_per_row = k / kMxfp4BlockSize;
  std::vector<uint8_t> buf(static_cast<size_t>(rows) * blocks_per_row * kMxfp4BytesPerBlock);
  uint8_t codes[32];
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
      for (uint32_t i = 0; i < 32U; ++i) {
        codes[i] = static_cast<uint8_t>(rng.next_u32() & 0x0FU);
      }
      const uint8_t e8m0 = fp32_to_e8m0(rng.next_f32(0.01f, 0.08f));
      pack_mxfp4_block(codes, e8m0,
                       buf.data() + (static_cast<size_t>(r) * blocks_per_row + b) * kMxfp4BytesPerBlock);
    }
  }
  return buf;
}

void test_full_95b_pipeline_bit_identical_1_vs_4_vs_8_threads() {
  QuantEngineBridgeRegistry bridge;

  // Full NemoChonk-95B dimensions: 3072 -> 768 -> 4096 -> 3072 with 10 active cold experts.
  const FullMoeColdExpertDims dims{kDim, kMoeExpertLatentDim, kMoeExpertHiddenDim};
  assert(dims.model_dim == 3072U);
  assert(dims.latent_dim == 768U);
  assert(dims.hidden_dim == 4096U);

  const uint32_t num_experts = 10U;
  SplitMix32 rng{0xCAFEBABEU};

  // Test both MXFP4 (native routed expert format) and Q8_0 (high-precision format).
  const char* codecs_to_test[] = {"MXFP4", "Q8_0"};
  for (const char* codec : codecs_to_test) {
    auto make_mat = [&](uint32_t rows, uint32_t k) {
      return (std::string(codec) == "MXFP4") ? make_mxfp4_matrix(rows, k, rng)
                                             : make_q8_0_matrix(rows, k, rng);
    };

    // Reuse 2 distinct expert weight pairs across 10 picks to keep test RAM light & fast
    // while still exercising 10-expert flattened scheduling and fixed-order reduction.
    std::vector<std::vector<uint8_t>> up_storage(2U);
    std::vector<std::vector<uint8_t>> down_storage(2U);
    for (uint32_t e = 0; e < 2U; ++e) {
      up_storage[e] = make_mat(dims.hidden_dim, dims.latent_dim);
      down_storage[e] = make_mat(dims.latent_dim, dims.hidden_dim);
    }
    std::vector<BottleneckExpertWeights> table(num_experts);
    for (uint32_t e = 0; e < num_experts; ++e) {
      table[e] = BottleneckExpertWeights{
          up_storage[e % 2U].data(), down_storage[e % 2U].data(), 0ULL, 0ULL};
    }

    auto w_in = make_mat(dims.latent_dim, dims.model_dim);
    auto w_out = make_mat(dims.model_dim, dims.latent_dim);
    FullMoeProjectionWeights proj{w_in.data(), w_out.data(), 0ULL, 0ULL};

    std::vector<float> x_model(dims.model_dim);
    for (float& v : x_model) v = rng.next_f32(-0.25f, 0.25f);

    RoutedExpertPick picks[10];
    for (uint32_t p = 0; p < 10U; ++p) {
      picks[p] = RoutedExpertPick{static_cast<uint16_t>((p * 3U) % num_experts),
                                  0.05f + 0.01f * static_cast<float>(p)};
    }

    Zen5QuantBridgeExecutor exec1(1U);
    Zen5QuantBridgeExecutor exec4(4U);
    Zen5QuantBridgeExecutor exec8(8U);

    std::vector<float> y1(dims.model_dim, 0.0f);
    std::vector<float> y4(dims.model_dim, 0.0f);
    std::vector<float> y8(dims.model_dim, 0.0f);

    assert(exec1.execute_cold_experts_full(bridge, codec, proj, picks, 10U,
                                           table.data(), num_experts,
                                           x_model.data(), y1.data(), dims));
    assert(exec4.execute_cold_experts_full(bridge, codec, proj, picks, 10U,
                                           table.data(), num_experts,
                                           x_model.data(), y4.data(), dims));
    assert(exec8.execute_cold_experts_full(bridge, codec, proj, picks, 10U,
                                           table.data(), num_experts,
                                           x_model.data(), y8.data(), dims));

    // Exact IEEE-754 bit-for-bit equality (Delta-KLD = 0.0 across 1, 4, and 8 threads).
    assert(vectors_bit_identical(y1, y4));
    assert(vectors_bit_identical(y1, y8));

    bool any_nonzero = false;
    for (float v : y8) {
      assert(std::isfinite(v));
      if (v != 0.0f) any_nonzero = true;
    }
    assert(any_nonzero);
    assert(exec1.dispatch_count() == 1U);
    assert(exec8.dispatch_count() == 1U);
  }

  std::printf("[PASS] test_full_95b_pipeline_bit_identical_1_vs_4_vs_8_threads\n");
}


// ============================================================================
// 5. Phase 10: Zen 5 AVX-512 VBMI + VNNI Parity (IQ3_XXS / IQ2_S / Q4_K),
//    Tail-Length Safety, and Zero-L3-Pollution NTA Stride Handling
// ============================================================================

std::vector<BlockQ8K> make_q8_k_activations(uint32_t n, SplitMix32& rng) {
  const uint32_t num_blocks = (n + kZen5QuantSuperblockElems - 1U) / kZen5QuantSuperblockElems;
  std::vector<float> act_f32(n);
  for (float& v : act_f32) {
    v = rng.next_f32(-1.5f, 1.5f);
  }
  std::vector<BlockQ8K> q8k(num_blocks);
  quantize_f32_to_q8_k(act_f32.data(), n, q8k.data());
  return q8k;
}

std::vector<uint8_t> make_iq3_xxs_row(uint32_t n, SplitMix32& rng) {
  const uint32_t num_blocks = (n + kZen5QuantSuperblockElems - 1U) / kZen5QuantSuperblockElems;
  std::vector<uint8_t> buf(static_cast<size_t>(num_blocks) * sizeof(BlockIQ3XXS));
  for (uint32_t b = 0; b < num_blocks; ++b) {
    BlockIQ3XXS blk{};
    blk.d = fp32_to_fp16(rng.next_f32(0.005f, 0.04f));
    for (uint32_t i = 0; i < 96U; ++i) {
      blk.qs[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFU);
    }
    std::memcpy(buf.data() + static_cast<size_t>(b) * sizeof(BlockIQ3XXS), &blk, sizeof(blk));
  }
  return buf;
}

std::vector<uint8_t> make_iq2_s_row(uint32_t n, SplitMix32& rng) {
  const uint32_t num_blocks = (n + kZen5QuantSuperblockElems - 1U) / kZen5QuantSuperblockElems;
  std::vector<uint8_t> buf(static_cast<size_t>(num_blocks) * sizeof(BlockIQ2S));
  for (uint32_t b = 0; b < num_blocks; ++b) {
    BlockIQ2S blk{};
    blk.d = fp32_to_fp16(rng.next_f32(0.005f, 0.04f));
    for (uint32_t i = 0; i < 64U; ++i) {
      blk.qs[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFU);
    }
    for (uint32_t i = 0; i < 8U; ++i) {
      blk.qh[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFU);
      blk.scales[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFU);
    }
    std::memcpy(buf.data() + static_cast<size_t>(b) * sizeof(BlockIQ2S), &blk, sizeof(blk));
  }
  return buf;
}

std::vector<uint8_t> make_q4_k_row(uint32_t n, SplitMix32& rng) {
  const uint32_t num_blocks = (n + kZen5QuantSuperblockElems - 1U) / kZen5QuantSuperblockElems;
  std::vector<uint8_t> buf(static_cast<size_t>(num_blocks) * sizeof(BlockQ4K));
  for (uint32_t b = 0; b < num_blocks; ++b) {
    BlockQ4K blk{};
    blk.d = fp32_to_fp16(rng.next_f32(0.002f, 0.02f));
    blk.dmin = fp32_to_fp16(rng.next_f32(0.001f, 0.01f));
    for (uint32_t i = 0; i < 12U; ++i) {
      blk.scales[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFU);
    }
    for (uint32_t i = 0; i < 128U; ++i) {
      blk.qs[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFU);
    }
    std::memcpy(buf.data() + static_cast<size_t>(b) * sizeof(BlockQ4K), &blk, sizeof(blk));
  }
  return buf;
}

void test_phase10_vbmi_vnni_parity() {
  SplitMix32 rng{0x5A17BEEFU};
  const uint32_t lengths[] = {256U, 512U, 768U, 1024U, 1280U, 3072U, 4096U};

  float max_abs_iq3 = 0.0f;
  float max_abs_iq2 = 0.0f;
  float max_abs_q4k = 0.0f;

  for (uint32_t n : lengths) {
    const auto q8k = make_q8_k_activations(n, rng);

    const auto w_iq3 = make_iq3_xxs_row(n, rng);
    const float ref_iq3 = iq3_xxs_scalar_ref_dot_f32(w_iq3.data(), q8k.data(), n);
    const float simd_iq3 = iq3_xxs_vbmi_vnni_dot_f32(w_iq3.data(), q8k.data(), n);
    assert(std::isfinite(ref_iq3) && std::isfinite(simd_iq3));
    const float err_iq3 = std::fabs(ref_iq3 - simd_iq3);
    if (err_iq3 > max_abs_iq3) max_abs_iq3 = err_iq3;
    assert(err_iq3 < 1e-4f);

    const auto w_iq2 = make_iq2_s_row(n, rng);
    const float ref_iq2 = iq2_s_scalar_ref_dot_f32(w_iq2.data(), q8k.data(), n);
    const float simd_iq2 = iq2_s_vbmi_vnni_dot_f32(w_iq2.data(), q8k.data(), n);
    assert(std::isfinite(ref_iq2) && std::isfinite(simd_iq2));
    const float err_iq2 = std::fabs(ref_iq2 - simd_iq2);
    if (err_iq2 > max_abs_iq2) max_abs_iq2 = err_iq2;
    assert(err_iq2 < 1e-4f);

    const auto w_q4k = make_q4_k_row(n, rng);
    const float ref_q4k = q4_k_scalar_ref_dot_f32(w_q4k.data(), q8k.data(), n);
    const float simd_q4k = q4_k_vnni_dot_f32(w_q4k.data(), q8k.data(), n);
    assert(std::isfinite(ref_q4k) && std::isfinite(simd_q4k));
    const float err_q4k = std::fabs(ref_q4k - simd_q4k);
    if (err_q4k > max_abs_q4k) max_abs_q4k = err_q4k;
    assert(err_q4k < 1e-4f);
  }

  // Verify extreme int8_t(-128) activation lanes remain bit-accurate under sign negation.
  {
    BlockQ8K extreme_act{};
    extreme_act.d = 0.05f;
    for (uint32_t i = 0; i < 256U; ++i) {
      extreme_act.qs[i] = static_cast<int8_t>((i & 1U) ? -128 : 127);
    }
    for (uint32_t j = 0; j < 16U; ++j) {
      int32_t s = 0;
      for (uint32_t l = 0; l < 16U; ++l) s += static_cast<int32_t>(extreme_act.qs[j * 16U + l]);
      extreme_act.bsums[j] = static_cast<int16_t>(s);
    }

    const auto w_iq3 = make_iq3_xxs_row(256U, rng);
    const auto w_iq2 = make_iq2_s_row(256U, rng);
    const auto w_q4k = make_q4_k_row(256U, rng);

    assert(std::fabs(iq3_xxs_scalar_ref_dot_f32(w_iq3.data(), &extreme_act, 256U) -
                     iq3_xxs_vbmi_vnni_dot_f32(w_iq3.data(), &extreme_act, 256U)) < 1e-4f);
    assert(std::fabs(iq2_s_scalar_ref_dot_f32(w_iq2.data(), &extreme_act, 256U) -
                     iq2_s_vbmi_vnni_dot_f32(w_iq2.data(), &extreme_act, 256U)) < 1e-4f);
    assert(std::fabs(q4_k_scalar_ref_dot_f32(w_q4k.data(), &extreme_act, 256U) -
                     q4_k_vnni_dot_f32(w_q4k.data(), &extreme_act, 256U)) < 1e-4f);
  }

  std::printf("[PASS] test_phase10_vbmi_vnni_parity (fast_path=%s, max_abs: iq3=%.2e iq2=%.2e q4k=%.2e)\n",
              zen5_vbmi_vnni_fast_path_enabled() ? "avx512_vbmi_vnni" : "scalar_fallback",
              static_cast<double>(max_abs_iq3),
              static_cast<double>(max_abs_iq2),
              static_cast<double>(max_abs_q4k));
}

void test_phase10_tail_length_and_null_safety() {
  SplitMix32 rng{0xDEADBEEFU};

  // Null pointer and zero-length guards.
  BlockQ8K dummy_act{};
  uint8_t dummy_w[256]{};
  assert(iq3_xxs_vbmi_vnni_dot_f32(nullptr, &dummy_act, 256U) == 0.0f);
  assert(iq3_xxs_vbmi_vnni_dot_f32(dummy_w, nullptr, 256U) == 0.0f);
  assert(iq3_xxs_vbmi_vnni_dot_f32(dummy_w, &dummy_act, 0U) == 0.0f);
  assert(iq2_s_vbmi_vnni_dot_f32(nullptr, &dummy_act, 256U) == 0.0f);
  assert(iq2_s_vbmi_vnni_dot_f32(dummy_w, nullptr, 256U) == 0.0f);
  assert(iq2_s_vbmi_vnni_dot_f32(dummy_w, &dummy_act, 0U) == 0.0f);
  assert(q4_k_vnni_dot_f32(nullptr, &dummy_act, 256U) == 0.0f);
  assert(q4_k_vnni_dot_f32(dummy_w, nullptr, 256U) == 0.0f);
  assert(q4_k_vnni_dot_f32(dummy_w, &dummy_act, 0U) == 0.0f);

  // Non-multiple tail lengths (sub-block, cross-chunk, and multi-block + tail).
  const uint32_t tail_lengths[] = {
      1U, 3U, 7U, 15U, 16U, 31U, 32U, 63U, 64U, 127U, 128U, 255U, 257U, 300U, 511U, 777U, 1025U
  };
  for (uint32_t n : tail_lengths) {
    const auto q8k = make_q8_k_activations(n, rng);
    const auto w_iq3 = make_iq3_xxs_row(n, rng);
    const auto w_iq2 = make_iq2_s_row(n, rng);
    const auto w_q4k = make_q4_k_row(n, rng);

    const float r3 = iq3_xxs_scalar_ref_dot_f32(w_iq3.data(), q8k.data(), n);
    const float s3 = iq3_xxs_vbmi_vnni_dot_f32(w_iq3.data(), q8k.data(), n);
    assert(std::isfinite(r3) && std::isfinite(s3) && std::fabs(r3 - s3) < 1e-4f);

    const float r2 = iq2_s_scalar_ref_dot_f32(w_iq2.data(), q8k.data(), n);
    const float s2 = iq2_s_vbmi_vnni_dot_f32(w_iq2.data(), q8k.data(), n);
    assert(std::isfinite(r2) && std::isfinite(s2) && std::fabs(r2 - s2) < 1e-4f);

    const float r4 = q4_k_scalar_ref_dot_f32(w_q4k.data(), q8k.data(), n);
    const float s4 = q4_k_vnni_dot_f32(w_q4k.data(), q8k.data(), n);
    assert(std::isfinite(r4) && std::isfinite(s4) && std::fabs(r4 - s4) < 1e-4f);
  }

  // Non-finite scale / activation sanitization (Inf/NaN FP16 d & float act.d -> 0.0f).
  {
    BlockQ8K nan_act{};
    nan_act.d = std::numeric_limits<float>::quiet_NaN();
    for (int8_t& q : nan_act.qs) q = 17;
    BlockIQ3XXS b3{};
    b3.d = 0x7E00U; // FP16 NaN
    BlockIQ2S b2{};
    b2.d = 0x7C00U; // FP16 +Inf
    BlockQ4K b4{};
    b4.d = 0x7C00U;
    b4.dmin = 0x7E00U;

    assert(iq3_xxs_vbmi_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&b3), &nan_act, 256U) == 0.0f);
    assert(iq2_s_vbmi_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&b2), &nan_act, 256U) == 0.0f);
    assert(q4_k_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&b4), &nan_act, 256U) == 0.0f);

    // P1: Split isolation — finite weight + NaN act, and NaN/Inf weight + finite act separately.
    BlockQ8K finite_act{};
    finite_act.d = 0.25f;
    for (int8_t& q : finite_act.qs) q = 17;
    BlockIQ3XXS ok_b3{};
    ok_b3.d = 0x3C00U; // FP16 1.0
    BlockIQ2S ok_b2{};
    ok_b2.d = 0x3C00U;
    BlockQ4K ok_b4{};
    ok_b4.d = 0x3C00U;
    ok_b4.dmin = 0x3800U;

    assert(iq3_xxs_vbmi_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&ok_b3), &nan_act, 256U) == 0.0f);
    assert(iq2_s_vbmi_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&ok_b2), &nan_act, 256U) == 0.0f);
    assert(q4_k_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&ok_b4), &nan_act, 256U) == 0.0f);

    assert(iq3_xxs_vbmi_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&b3), &finite_act, 256U) == 0.0f);
    assert(iq2_s_vbmi_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&b2), &finite_act, 256U) == 0.0f);
    assert(q4_k_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&b4), &finite_act, 256U) == 0.0f);

    // P1: Misaligned weight buffer pointers (+1 byte offset) must match aligned dot exactly.
    std::vector<uint8_t> mis3(1U + sizeof(BlockIQ3XXS), 0U);
    std::memcpy(mis3.data() + 1U, &ok_b3, sizeof(BlockIQ3XXS));
    assert(iq3_xxs_vbmi_vnni_dot_f32(mis3.data() + 1U, &finite_act, 256U) ==
           iq3_xxs_vbmi_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&ok_b3), &finite_act, 256U));

    std::vector<uint8_t> mis2(1U + sizeof(BlockIQ2S), 0U);
    std::memcpy(mis2.data() + 1U, &ok_b2, sizeof(BlockIQ2S));
    assert(iq2_s_vbmi_vnni_dot_f32(mis2.data() + 1U, &finite_act, 256U) ==
           iq2_s_vbmi_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&ok_b2), &finite_act, 256U));

    std::vector<uint8_t> mis4(1U + sizeof(BlockQ4K), 0U);
    std::memcpy(mis4.data() + 1U, &ok_b4, sizeof(BlockQ4K));
    assert(q4_k_vnni_dot_f32(mis4.data() + 1U, &finite_act, 256U) ==
           q4_k_vnni_dot_f32(reinterpret_cast<const uint8_t*>(&ok_b4), &finite_act, 256U));
  }

  std::printf("[PASS] test_phase10_tail_length_and_null_safety\n");
}

void test_phase10_nta_stride_zero_l3_pollution() {
  uint8_t buf[4096]{};

  // Bounds-checked 128-byte-ahead NTA prefetch invariants.
  assert(kZen5NtaPrefetchAheadBytes == 128U);
  assert(!prefetch_zen5_cold_expert_nta(nullptr, 0U, sizeof(buf)));
  assert(!prefetch_zen5_cold_expert_nta(buf, 0U, 0U));
  assert(!prefetch_zen5_cold_expert_nta(buf, 0U, 128U));   // exact boundary -> no OOB pointer
  assert(prefetch_zen5_cold_expert_nta(buf, 0U, 129U));    // 1 byte past 128 B -> valid
  assert(!prefetch_zen5_cold_expert_nta(buf, 1U, 129U));   // remaining == 128 B -> false
  assert(!prefetch_zen5_cold_expert_nta(buf, 4096U, 4096U));

  // Verify cold-expert streaming stride behavior across IQ3_XXS (98B), IQ2_S (82B), Q4_K (144B).
  const size_t block_bytes_list[] = {sizeof(BlockIQ3XXS), sizeof(BlockIQ2S), sizeof(BlockQ4K)};
  for (size_t blk_bytes : block_bytes_list) {
    // 1-block row: only Q4_K (144 B > 128 B) has an in-bounds 128B prefetch from offset 0.
    const bool single_ok = prefetch_zen5_cold_expert_nta(buf, 0U, blk_bytes);
    assert(single_ok == (blk_bytes > kZen5NtaPrefetchAheadBytes));

    // 16-block row (k=4096 hidden_dim): verify monotonic in-bounds prefetches and clean tail stop.
    const size_t row_bytes = 16U * blk_bytes;
    uint32_t issued = 0U;
    uint32_t suppressed_tail = 0U;
    for (uint32_t b = 0; b < 16U; ++b) {
      const size_t off = static_cast<size_t>(b) * blk_bytes;
      const bool ok = prefetch_zen5_cold_expert_nta(buf, off, row_bytes);
      if (off + kZen5NtaPrefetchAheadBytes < row_bytes) {
        assert(ok);
        ++issued;
      } else {
        assert(!ok);
        ++suppressed_tail;
      }
    }
    assert(issued > 0U);
    if (blk_bytes <= kZen5NtaPrefetchAheadBytes) {
      assert(suppressed_tail > 0U);
    } else {
      assert(suppressed_tail == 0U);
      assert(!prefetch_zen5_cold_expert_nta(buf, row_bytes - kZen5NtaPrefetchAheadBytes, row_bytes));
    }
  }

  std::printf("[PASS] test_phase10_nta_stride_zero_l3_pollution\n");
}

} // namespace

int main() {
  test_gguf_and_sk_contract_parity();
  test_dispatch_plan_95b_dims();
  test_executable_registry_geometry_lifetime();
  test_custom_future_codec_registration_and_determinism();
  test_full_95b_pipeline_bit_identical_1_vs_4_vs_8_threads();
  test_phase10_vbmi_vnni_parity();
  test_phase10_tail_length_and_null_safety();
  test_phase10_nta_stride_zero_l3_pollution();
  std::printf("ALL QUANT ENGINE BRIDGE TESTS PASSED\n");
  return 0;
}

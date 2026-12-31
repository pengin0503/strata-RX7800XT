#include "nemochonk_test_util.hpp"
#include "nemochonk_engine_pipeline.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
int g_checks = 0;

void check(bool cond, const char* expr, int line) {
  ++g_checks;
  if (!cond) {
    std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
    ++g_failures;
  }
}

#undef CHECK
#define CHECK(expr) check((expr), #expr, __LINE__)

using strata::nemochonk::test_util::ScopedTempDir;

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

void push_gguf_string(std::vector<uint8_t>& b, std::string_view s) {
  push_u64(b, static_cast<uint64_t>(s.size()));
  for (char c : s) {
    b.push_back(static_cast<uint8_t>(c));
  }
}

uint64_t align_up(uint64_t v, uint64_t a) {
  const uint64_t rem = v % a;
  return (rem == 0ULL) ? v : (v + (a - rem));
}

// Writes a compact header-only synthetic 95B community GGUF (72 sublayers:
// 32 GDP + 8 DSA + 28 MoE w/ 512 routed + 1 shared + 4 Dense + MTP) that fits 0-SSD.
std::string write_synthetic_95b_gguf_file(const ScopedTempDir& dir) {
  struct Kv {
    std::string key;
    GgufValueType type;
    std::string str_val;
    uint32_t u32_val = 0U;
  };
  struct TensorDesc {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type_id = 0U;
    uint64_t virtual_bytes = 0ULL;
  };

  std::vector<Kv> kvs = {
      {"general.architecture", GgufValueType::String, "nemochonk", 0U},
      {"general.name", GgufValueType::String, "NemoChonk-Nano-95B-A7B-Preview-Synthetic", 0U},
      {"general.quantized_by", GgufValueType::String, "bartowski", 0U},
      {"nemochonk.hybrid_pattern", GgufValueType::String, std::string(kHybridPattern), 0U},
      {"nemochonk.block_count", GgufValueType::Uint32, "", kNumSublayers},
      {"nemochonk.expert_count", GgufValueType::Uint32, "", kMoeNumRoutedExperts},
  };

  constexpr uint32_t kTypeF32 = 0U;
  constexpr uint32_t kTypeQ4K = 12U;
  constexpr uint32_t kTypeQ3K = 11U;
  constexpr uint32_t kTypeIQ3XXS = 18U;

  std::vector<TensorDesc> tensors;
  tensors.reserve(320U);

  auto add = [&](std::string name, std::vector<uint64_t> dims, uint32_t tid, uint64_t vbytes) {
    tensors.push_back(TensorDesc{std::move(name), std::move(dims), tid, vbytes});
  };

  add("token_embd.weight", {3072ULL, 262144ULL}, kTypeQ3K, 390ULL * kBytesPerMiB);
  add("output_norm.weight", {3072ULL}, kTypeF32, 12288ULL);
  add("output.weight", {3072ULL, 262144ULL}, kTypeQ3K, 390ULL * kBytesPerMiB);
  add("mtp.proj.weight", {3072ULL, 3072ULL}, kTypeQ4K, 5ULL * kBytesPerMiB);

  std::vector<SublayerKind> kinds;
  const PatternSummary ps = parse_hybrid_pattern(kHybridPattern, &kinds);
  CHECK(ps.valid);

  for (uint32_t i = 0U; i < kNumSublayers; ++i) {
    const std::string pfx = "blk." + std::to_string(i) + ".";
    add(pfx + "attn_norm.weight", {3072ULL}, kTypeF32, 12288ULL);

    switch (kinds[i]) {
      case SublayerKind::GdpLinear:
        add(pfx + "ssm_in.weight", {3072ULL, 9216ULL}, kTypeQ4K, 16ULL * kBytesPerMiB);
        add(pfx + "ssm_conv1d.weight", {4ULL, 3072ULL}, kTypeF32, 49152ULL);
        add(pfx + "ssm_a.weight", {24ULL}, kTypeF32, 96ULL);
        add(pfx + "ssm_out.weight", {3072ULL, 3072ULL}, kTypeQ4K, 6ULL * kBytesPerMiB);
        break;
      case SublayerKind::DsaSparse:
        add(pfx + "attn_q.weight", {3072ULL, 4096ULL}, kTypeQ4K, 8ULL * kBytesPerMiB);
        add(pfx + "attn_indexer.weight", {3072ULL, 512ULL}, kTypeQ4K, 1ULL * kBytesPerMiB);
        add(pfx + "attn_output.weight", {4096ULL, 3072ULL}, kTypeQ4K, 8ULL * kBytesPerMiB);
        break;
      case SublayerKind::MoeFfn:
        add(pfx + "ffn_gate_inp.weight", {3072ULL, 512ULL}, kTypeF32, 6ULL * kBytesPerMiB);
        add(pfx + "ffn_up_shexp.weight", {3072ULL, 4096ULL}, kTypeQ4K, 7ULL * kBytesPerMiB);
        add(pfx + "ffn_up_exps.weight", {768ULL, 4096ULL, 512ULL}, kTypeIQ3XXS, 588ULL * kBytesPerMiB);
        add(pfx + "ffn_down_exps.weight", {4096ULL, 768ULL, 512ULL}, kTypeIQ3XXS, 588ULL * kBytesPerMiB);
        break;
      case SublayerKind::DenseFfn:
        add(pfx + "ffn_up.weight", {3072ULL, 12288ULL}, kTypeQ4K, 22ULL * kBytesPerMiB);
        add(pfx + "ffn_down.weight", {12288ULL, 3072ULL}, kTypeQ4K, 22ULL * kBytesPerMiB);
        break;
    }
  }

  constexpr uint64_t kAlign = 32ULL;
  std::vector<uint8_t> buf;
  buf.reserve(64ULL * 1024ULL);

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
    rel_offset = align_up(rel_offset + t.virtual_bytes, kAlign);
  }

  const uint64_t rem = static_cast<uint64_t>(buf.size()) % kAlign;
  if (rem != 0ULL) {
    buf.insert(buf.end(), static_cast<size_t>(kAlign - rem), uint8_t{0});
  }

  const std::string out_path = dir.file("nemochonk_95b_synthetic.gguf");
  std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
  ofs.write(reinterpret_cast<const char*>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
  ofs.flush();
  return out_path;
}

void write_text_file(const std::string& path, std::string_view content) {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
  ofs.flush();
}

void test_runtime_config_0ssd_guards() {
  NemoChonkRuntimeConfig cfg{};
  std::string err;
  CHECK(cfg.validate(&err));

  NemoChonkRuntimeConfig bad_ssd = cfg;
  bad_ssd.allow_disk_spill = true;
  CHECK(!bad_ssd.validate(&err));

  NemoChonkRuntimeConfig bad_scale = cfg;
  bad_scale.trunk_scale_mode = TrunkScaleMode::InvalidMultiplyScale;
  CHECK(!bad_scale.validate(&err));

  NemoChonkRuntimeConfig bad_vram = cfg;
  bad_vram.hot_expert_vram_budget_bytes = bad_vram.vram_usable_bytes + 1ULL;
  CHECK(!bad_vram.validate(&err));
}

void test_synthetic_gguf_load_and_0ssd_placement() {
  ScopedTempDir dir("nemochonk_e2e_pipeline_gguf_test");
  const std::string gguf_path = write_synthetic_95b_gguf_file(dir);

  NemoChonkRuntimeConfig cfg{};
  cfg.cpu_threads = 8U;
  cfg.max_context_tokens = 131072U;
  NemoChonk95BEngine engine(cfg);

  GgufReaderLimits header_only_limits{};
  header_only_limits.strict_tensor_bounds = false;
  std::string err;
  CHECK(engine.load_gguf_or_synthetic(gguf_path, &err, header_only_limits));
  CHECK(err.empty());
  CHECK(engine.is_loaded());
  CHECK(!engine.is_synthetic_mode());

  const Gguf95bMapResult& mapped = engine.gguf_map_result();
  CHECK(mapped.valid);
  CHECK(mapped.flavor == CommunityGgufFlavor::Bartowski);
  CHECK(mapped.gdp_sublayers_mapped == kNumGdpLayers);
  CHECK(mapped.dsa_sublayers_mapped == kNumDsaLayers);
  CHECK(mapped.moe_sublayers_mapped == kNumMoeLayers);
  CHECK(mapped.dense_sublayers_mapped == kNumDenseLayers);
  CHECK(mapped.all_28_moe_sublayers_mapped);
  CHECK(mapped.moe_sublayers_past_block_27 == 18U);
  CHECK(mapped.has_mtp_drafter);
  CHECK(mapped.qscale_guard.passed);

  CHECK(mapped.placement.valid);
  CHECK(mapped.placement.total_routed_expert_bytes == 56ULL * 588ULL * kBytesPerMiB);
  CHECK(mapped.placement.fits_vram);
  CHECK(mapped.placement.fits_ram);
  CHECK(mapped.placement.zero_ssd_feasible);
  CHECK(mapped.placement.ssd_spill_bytes == 0ULL);
  CHECK(mapped.placement.total_vram_bytes <= cfg.vram_usable_bytes);
  CHECK(mapped.placement.total_ram_bytes <= cfg.ram_usable_bytes);

  CHECK(engine.pcie_prefetch().vram_used_bytes() <= engine.pcie_prefetch().vram_budget_bytes());
  CHECK(engine.pcie_prefetch().vram_budget_bytes() <= cfg.hot_expert_vram_budget_bytes);
  CHECK(engine.pcie_prefetch().verify_invariants());
}

void test_multiturn_chat_think_toolcalls_streaming_and_prefix_cache() {
  NemoChonkRuntimeConfig cfg{};
  cfg.cpu_threads = 8U;
  cfg.prefix_page_size_tokens = 64U;
  cfg.enable_mtp = true;
  cfg.enable_prefix_cache = true;

  NemoChonk95BEngine engine(cfg);
  std::string err;
  CHECK(engine.load_gguf_or_synthetic("", &err));
  CHECK(err.empty());
  CHECK(engine.is_loaded());
  CHECK(engine.is_synthetic_mode());
  CHECK(engine.gguf_map_result().placement.zero_ssd_feasible);
  CHECK(engine.gguf_map_result().placement.ssd_spill_bytes == 0ULL);

  const std::string long_system_prompt =
      "You are NemoChonk-Nano-95B running on RX 7800 XT with 0-SSD placement. "
      "Always inspect tools carefully, reason concisely inside [THINK] blocks, "
      "and return accurate structured outputs without hallucinating telemetry.";

  Mistral5ToolDefinition weather_tool{};
  weather_tool.name = "get_weather";
  weather_tool.description = "Fetch current weather for a city";
  weather_tool.parameters_json =
      "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}";

  const uint32_t sys_toks = engine.count_tokens(long_system_prompt);
  CHECK(sys_toks >= 64U);
  const std::string count_json = engine.count_tokens_json(long_system_prompt);
  CHECK(count_json == "{\"input_tokens\":" + std::to_string(sys_toks) + "}");

  ChatGenerationRequest turn1{};
  turn1.messages = {
      {"system", long_system_prompt, "", {}, "", ""},
      {"user", "What is the weather in Miyazaki right now?", "", {}, "", ""},
  };
  turn1.format_options.available_tools = {weather_tool};
  turn1.format_options.effort_hint = Mistral5Effort::High;
  turn1.effort = Mistral5Effort::High;
  turn1.max_tokens = 1024U;
  turn1.temperature = 1.0f;
  turn1.top_p = 1.0f;
  turn1.min_p = 0.005f;
  turn1.seed = 42ULL;
  turn1.synthetic_reply_script =
      "[THINK]Need live weather for Miyazaki; invoking get_weather.[/THINK]"
      "[TOOL_CALLS][{\"id\":\"call_w1\",\"name\":\"get_weather\","
      "\"arguments\":{\"city\":\"Miyazaki\"}}][/TOOL_CALLS]";

  std::string streamed_reasoning;
  std::string streamed_content;
  std::vector<Mistral5ToolCall> streamed_tools;
  uint32_t stream_chunks = 0U;

  const ChatGenerationResponse resp1 =
      engine.generate_chat(turn1, [&](const ChatStreamChunk& ch) -> bool {
        ++stream_chunks;
        streamed_reasoning += ch.reasoning_delta;
        streamed_content += ch.content_delta;
        for (const auto& tc : ch.tool_calls_delta) {
          streamed_tools.push_back(tc);
        }
        return true;
      });

  CHECK(resp1.ok);
  CHECK(resp1.finish_reason == "tool_calls");
  CHECK(!resp1.prefix_cache_hit);
  CHECK(resp1.reasoning_content == "Need live weather for Miyazaki; invoking get_weather.");
  CHECK(resp1.content.empty());
  CHECK(resp1.tool_calls.size() == 1U);
  if (resp1.tool_calls.size() == 1U) {
    CHECK(resp1.tool_calls[0].id == "call_w1");
    CHECK(resp1.tool_calls[0].name == "get_weather");
    CHECK(resp1.tool_calls[0].arguments_json.find("Miyazaki") != std::string::npos);
  }
  CHECK(stream_chunks > 0U);
  CHECK(streamed_reasoning == resp1.reasoning_content);
  CHECK(streamed_content == resp1.content);
  CHECK(streamed_tools.size() == resp1.tool_calls.size());
  CHECK(resp1.usage.prompt_tokens == engine.count_chat_tokens(turn1.messages, turn1.format_options));
  CHECK(resp1.usage.completion_tokens > 0U);
  CHECK(resp1.usage.total_tokens == resp1.usage.prompt_tokens + resp1.usage.completion_tokens);
  CHECK(resp1.dual_ttft_ms.first_token_ms >= 0.0);
  CHECK(resp1.mtp_total_drafted > 0ULL);
  CHECK(resp1.mtp_accept_rate > 0.5);
  CHECK(resp1.staging_direct_pinned_dma >= 1ULL);
  CHECK(resp1.quant_bridge_codec == "MXFP4");
  CHECK(!resp1.warnings.empty());
  CHECK(engine.prefix_cache().verify_invariants());

  ChatGenerationRequest turn2 = turn1;
  Mistral5ChatMessage assistant_turn1{};
  assistant_turn1.role = "assistant";
  assistant_turn1.tool_calls = resp1.tool_calls;
  Mistral5ChatMessage tool_result{};
  tool_result.role = "tool";
  tool_result.tool_call_id = "call_w1";
  tool_result.name = "get_weather";
  tool_result.content = "{\"temp_c\":14,\"condition\":\"sunny\"}";

  turn2.messages.push_back(assistant_turn1);
  turn2.messages.push_back(tool_result);
  turn2.effort = Mistral5Effort::Low;
  turn2.max_tokens = 512U;
  turn2.synthetic_reply_script =
      "[THINK]Tool reports 14C and sunny.[/THINK]It is currently 14C and sunny in Miyazaki.";

  std::string t2_stream_reasoning;
  std::string t2_stream_content;
  const ChatGenerationResponse resp2 =
      engine.generate_chat(turn2, [&](const ChatStreamChunk& ch) -> bool {
        t2_stream_reasoning += ch.reasoning_delta;
        t2_stream_content += ch.content_delta;
        return true;
      });

  CHECK(resp2.ok);
  CHECK(resp2.finish_reason == "stop");
  CHECK(resp2.prefix_cache_hit);
  CHECK(resp2.usage.cached_prefix_tokens >= 64U);
  CHECK(resp2.usage.prefilled_tokens < resp2.usage.prompt_tokens);
  CHECK(resp2.reasoning_content == "Tool reports 14C and sunny.");
  CHECK(resp2.content == "It is currently 14C and sunny in Miyazaki.");
  CHECK(t2_stream_reasoning == resp2.reasoning_content);
  CHECK(t2_stream_content == resp2.content);
  CHECK(resp2.dual_ttft_ms.first_token_ms >= 0.0);
  CHECK(resp2.dual_ttft_ms.first_visible_answer_ms >= resp2.dual_ttft_ms.first_token_ms);
  CHECK(resp2.mtp_accept_rate > 0.5);
  CHECK(engine.prefix_cache().stats().cache_hits >= 1ULL);
  CHECK(engine.prefix_cache().verify_invariants());
  CHECK(engine.pcie_prefetch().verify_invariants());
}

void test_status_json_contract() {
  EnginePipelineConfig cfg{};
  cfg.cpu_threads = 8U;
  cfg.max_context_tokens = 131072U;
  cfg.backend_name = "rocm";
  cfg.prefix_caching_mode = PrefixCachingMode::Snapshot;
  cfg.draft_lm_head_quant = DraftLmHeadQuant::Mxfp4;
  cfg.enable_hisparse_host_kv = true;
  cfg.enable_mall_64mib_residency = true;
  cfg.enable_direct_file_io = true;
  cfg.enable_sam_cascade = true;
  cfg.no_vision = true;

  NemoChonk95BEngine engine(cfg);
  CHECK(engine.load_gguf_or_synthetic(""));

  const std::string status = engine.status_json();
  CHECK(status.find("\"service\":\"strata\"") != std::string::npos);
  CHECK(status.find("\"status\":\"ok\"") != std::string::npos);
  CHECK(status.find("\"loaded\":true") != std::string::npos);
  CHECK(status.find("\"arch\":\"nemochonk_95b\"") != std::string::npos);
  CHECK(status.find("\"family\":\"nemochonk-nano-95b\"") != std::string::npos);
  CHECK(status.find("\"component\":\"strata-nemochonk\"") != std::string::npos);
  CHECK(status.find("\"native\":131072") != std::string::npos);
  CHECK(status.find("\"max\":1048576") != std::string::npos);
  CHECK(status.find("\"threads\":8") != std::string::npos);
  CHECK(status.find("\"draft\":\"mtp\"") != std::string::npos);
  CHECK(status.find("\"zero_ssd\":{\"safe\":true") != std::string::npos);

  // Phase 6 strongly-typed config fields surfaced in /v1/status & telemetry summary
  CHECK(status.find("\"phase6_config\":{") != std::string::npos);
  CHECK(status.find("\"prefix_caching_mode\":\"snapshot\"") != std::string::npos);
  CHECK(status.find("\"draft_lm_head_quant\":\"mxfp4\"") != std::string::npos);
  CHECK(status.find("\"enable_hisparse_host_kv\":true") != std::string::npos);
  CHECK(status.find("\"enable_mall_64mib_residency\":true") != std::string::npos);
  CHECK(status.find("\"enable_direct_file_io\":true") != std::string::npos);
  CHECK(status.find("\"enable_sam_cascade\":true") != std::string::npos);
  CHECK(status.find("\"phase5_subsystems\":{") != std::string::npos);
  CHECK(status.find("\"sam_cascade\":{") != std::string::npos);
  CHECK(status.find("\"pinned_staging_ring\":{") != std::string::npos);
  CHECK(status.find("\"mistral_params_loader\":{") != std::string::npos);
  CHECK(status.find("\"quant_engine_bridge\":{") != std::string::npos);
}

void test_phase6_enum_parsers() {
  PrefixCachingMode pm = PrefixCachingMode::Block;
  CHECK(parse_prefix_caching_mode("block", pm) && pm == PrefixCachingMode::Block);
  CHECK(parse_prefix_caching_mode("SNAPSHOT", pm) && pm == PrefixCachingMode::Snapshot);
  CHECK(!parse_prefix_caching_mode("invalid", pm));
  CHECK(prefix_caching_mode_name(PrefixCachingMode::Block) == "block");
  CHECK(prefix_caching_mode_name(PrefixCachingMode::Snapshot) == "snapshot");

  DraftLmHeadQuant dq = DraftLmHeadQuant::None;
  CHECK(parse_draft_lm_head_quant("none", dq) && dq == DraftLmHeadQuant::None);
  CHECK(parse_draft_lm_head_quant("FP8", dq) && dq == DraftLmHeadQuant::Fp8);
  CHECK(parse_draft_lm_head_quant("mxfp4", dq) && dq == DraftLmHeadQuant::Mxfp4);
  CHECK(parse_draft_lm_head_quant("q4_0", dq) && dq == DraftLmHeadQuant::Q4_0);
  CHECK(!parse_draft_lm_head_quant("int2", dq));
  CHECK(draft_lm_head_quant_name(DraftLmHeadQuant::Q4_0) == "q4_0");
}

void test_wired_sam_cascade_and_pinned_staging() {
  PipelineConfig cfg{};
  cfg.enable_sam_cascade = true;
  NemoChonk95BEngine engine(cfg);
  CHECK(engine.load_gguf_or_synthetic(""));

  // Stage 1 Zero-VRAM SAM cascade hit ahead of blk.40 MTP
  const std::array<uint32_t, 12U> repeated = {
      50U, 51U, 52U, 53U, 54U, 55U, 50U, 51U, 52U, 53U, 54U, 55U};
  engine.sam_cascade_mut().ingest_prompt(repeated);
  const SamDraftProposal hit =
      engine.sam_cascade().sam().propose(2U, SpecDecodePhase::CodeAnswer);
  CHECK(hit.hit);
  CHECK(hit.tokens.size() == 2U);
  CHECK(engine.sam_cascade().sam().within_ram_budget());
  CHECK(engine.sam_cascade().sam().memory_bytes() <= kSamHostRamBudgetBytes);
  CHECK(engine.sam_cascade().fr_spec().is_configured());
  CHECK(engine.sam_cascade().fr_spec().fits_mall_budget());

  // Live chat request exercises SAM cascade + PinnedStagingRing direct pinned DMA
  ChatGenerationRequest req{};
  req.messages = {{"user", "alpha beta gamma delta alpha beta gamma delta", "", {}, "", ""}};
  req.synthetic_reply_script =
      "[THINK]alpha beta gamma delta[/THINK]alpha beta gamma delta";
  const ChatGenerationResponse resp = engine.generate_chat(req);
  CHECK(resp.ok);
  CHECK((resp.sam_cascade_hits + resp.sam_cascade_misses) > 0ULL);
  CHECK(resp.staging_direct_pinned_dma >= 1ULL);
  CHECK(!engine.pinned_staging_ring().is_staging_allocated()); // Zero lazy alloc on all-pinned path

  // Now exercise a pageable transfer through the wired PinnedStagingRing -> triggers lazy 32-slot alloc
  std::array<uint8_t, 64U> pageable_src{};
  std::array<uint8_t, 64U> dst{};
  for (size_t i = 0; i < pageable_src.size(); ++i) {
    pageable_src[i] = static_cast<uint8_t>(i ^ 0xA5U);
  }
  SwapTransferRequest preq{};
  preq.dst_device = dst.data();
  preq.src_host = pageable_src.data();
  preq.bytes = pageable_src.size();
  const SwapRoundResult sres =
      engine.pinned_staging_ring_mut().execute_swap_round(&preq, 1U, /*defer_copies=*/true);
  CHECK(sres.staged_pinned_dma == 1U);
  CHECK(engine.pinned_staging_ring().is_staging_allocated());
  CHECK(std::memcmp(dst.data(), pageable_src.data(), pageable_src.size()) == 0);
  engine.pinned_staging_ring_mut().release();
}

void test_wired_mistral_params_loader_and_quant_bridge() {
  ScopedTempDir dir("nemochonk_e2e_mistral_native_dir");
  const std::string valid_params_json =
      "{"
      "\"model_name\":\"NemoChonk-Nano-95B-A7B-Preview\","
      "\"dim\":3072,\"hidden_dim\":12288,\"n_layers\":72,\"head_dim\":256,\"vocab_size\":262144,"
      "\"tied_embeddings\":false,"
      "\"hybrid_pattern\":\"" + std::string(kHybridPattern) + "\","
      "\"moe\":{\"num_experts\":512,\"num_experts_per_tok\":10,\"shared_expert\":true,\"latent_size\":768},"
      "\"wide_residual\":{\"hyper_connection_count\":3},"
      "\"gdp\":{\"householder_rank\":3,\"conv_kernel\":4},"
      "\"dsa\":{\"indexer_top_k\":2048},"
      "\"mtp\":{\"enabled\":true,\"num_layers\":1}"
      "}";
  const std::string index_json =
      "{"
      "\"metadata\":{\"total_size\":8192,\"vision_size\":2048},"
      "\"weight_map\":{"
      "\"model.embed_tokens.weight\":\"consolidated-00001-of-00002.safetensors\","
      "\"mtp_linear.weight\":\"consolidated-00001-of-00002.safetensors\","
      "\"vision_encoder.patch_conv.weight\":\"consolidated-00002-of-00002.safetensors\","
      "\"vision_language_adapter.proj.weight\":\"consolidated-00002-of-00002.safetensors\""
      "}}";
  const std::string tekken_v15_json =
      "{\"config\":{\"version\":\"v15\",\"default_vocab_size\":261144,\"default_num_special_tokens\":1000}}";

  write_text_file(dir.file("params.json"), valid_params_json);
  write_text_file(dir.file("consolidated.safetensors.index.json"), index_json);
  write_text_file(dir.file("tekken.json"), tekken_v15_json);

  EnginePipelineConfig cfg{};
  cfg.no_vision = true;
  cfg.cpu_threads = 8U;
  NemoChonk95BEngine engine(cfg);

  std::string err;
  CHECK(engine.load_mistral_native_dir(dir.dir_path(), &err));
  CHECK(err.empty());
  CHECK(engine.is_loaded());
  CHECK(engine.mistral_params_loader().is_params_loaded());
  CHECK(engine.mistral_params_loader().is_bundle_loaded());
  CHECK(engine.mistral_params_loader().bundle().index_plan.active_tensor_count == 2U);
  CHECK(engine.mistral_params_loader().bundle().index_plan.skipped_vision_tensor_count == 2U);
  CHECK(engine.mistral_params_loader().bundle().index_plan.has_mtp_linear_weight);
  CHECK(engine.mistral_params_loader().bundle().tekken_result.header.total_vocab_size == 262144U);

  // Verify QuantEngineBridge wired contracts & dispatch plan
  CHECK(engine.quant_engine_bridge().find_contract("MXFP4") != nullptr);
  CHECK(engine.quant_engine_bridge().find_contract("Q4_K_M") != nullptr);
  CHECK(engine.quant_dispatch_plan().valid);
  CHECK(engine.quant_dispatch_plan().canonical_codec_id == "MXFP4");
  CHECK(engine.quant_dispatch_plan().in_proj_row_bytes > 0ULL);
  CHECK(engine.quant_dispatch_plan().down_row_bytes > 0ULL);

  const uint64_t dispatches_before = engine.quant_bridge_executor().dispatch_count();
  ChatGenerationRequest req{};
  req.messages = {{"user", "Verify QuantEngineBridge dispatch count", "", {}, "", ""}};
  const ChatGenerationResponse resp = engine.generate_chat(req);
  CHECK(resp.ok);
  CHECK(engine.quant_bridge_executor().dispatch_count() > dispatches_before);
}

void test_deterministic_8_thread_vs_1_thread() {
  NemoChonkRuntimeConfig cfg1{};
  cfg1.cpu_threads = 1U;
  cfg1.rng_seed = 0x123456789ABCDEF0ULL;

  NemoChonkRuntimeConfig cfg8 = cfg1;
  cfg8.cpu_threads = 8U;

  NemoChonk95BEngine engine1(cfg1);
  NemoChonk95BEngine engine8(cfg8);
  CHECK(engine1.load_gguf_or_synthetic(""));
  CHECK(engine8.load_gguf_or_synthetic(""));
  CHECK(engine1.zen5_executor().num_threads() == 1U);
  CHECK(engine8.zen5_executor().num_threads() == 8U);
  CHECK(engine1.quant_bridge_executor().num_threads() == 1U);
  CHECK(engine8.quant_bridge_executor().num_threads() == 8U);

  ChatGenerationRequest req{};
  req.messages = {
      {"system", "Deterministic 8-core Zen 5 cold-expert verification.", "", {}, "", ""},
      {"user", "Run cold expert routing and confirm bit-exact output.", "", {}, "", ""},
  };
  req.effort = Mistral5Effort::Low;
  req.seed = 0xCAFEBABEULL;

  const ChatGenerationResponse r1 = engine1.generate_chat(req);
  const ChatGenerationResponse r8 = engine8.generate_chat(req);
  const ChatGenerationResponse r8_repeat = engine8.generate_chat(req);

  CHECK(r1.ok && r8.ok && r8_repeat.ok);
  CHECK(r1.cold_expert_checksum != 0ULL);
  CHECK(r1.cold_expert_checksum == r8.cold_expert_checksum);
  CHECK(r8.cold_expert_checksum == r8_repeat.cold_expert_checksum);
  CHECK(r1.output_tokens == r8.output_tokens);
  CHECK(r1.reasoning_content == r8.reasoning_content);
  CHECK(r1.content == r8.content);
}

void test_loop_detector_and_lossless_mtp() {
  NemoChonkRuntimeConfig cfg{};
  cfg.cpu_threads = 8U;
  NemoChonk95BEngine engine(cfg);
  CHECK(engine.load_gguf_or_synthetic(""));

  ChatGenerationRequest loop_req{};
  loop_req.messages = {{"user", "Repeat test", "", {}, "", ""}};
  loop_req.synthetic_reply_script =
      "le le le le le le le le le le le le le le le le le le le le";
  const ChatGenerationResponse loop_resp = engine.generate_chat(loop_req);
  CHECK(loop_resp.ok);
  CHECK(loop_resp.loop_detected);
  CHECK(loop_resp.finish_reason == "loop_detected");

  std::vector<uint32_t> drafts = {1U, 2U};
  std::vector<std::vector<float>> target_logits = {
      {-20.0f, 20.0f, -20.0f, -20.0f},
      {-20.0f, -20.0f, 20.0f, -20.0f},
      {-20.0f, -20.0f, -20.0f, 20.0f},
  };
  std::vector<std::vector<float>> draft_logits = {
      {-20.0f, 20.0f, -20.0f, -20.0f},
      {-20.0f, -20.0f, 20.0f, -20.0f},
  };
  const SpeculativeVerifyResult vres =
      engine.verify_mtp_lossless(drafts, target_logits, draft_logits);
  CHECK(vres.valid);
  CHECK(vres.all_accepted);
  CHECK(vres.num_accepted == 2U);
  CHECK(vres.bonus_or_correction_token == 3U);
  CHECK(vres.emitted_tokens.size() == 3U);
}


void test_phase7_wired_direct_file_bridge_and_mall_64mib() {
  ScopedTempDir dir("nemochonk_p7_direct_file_and_mall");
  const std::string gguf_path = write_synthetic_95b_gguf_file(dir);

  NemoChonkRuntimeConfig cfg{};
  cfg.cpu_threads = 8U;
  cfg.enable_direct_file_io = true;
  cfg.enable_mall_64mib_residency = true;
  cfg.enable_hisparse_host_kv = true;
  cfg.prefix_caching_mode = PrefixCachingMode::Snapshot;
  cfg.draft_lm_head_quant = DraftLmHeadQuant::Mxfp4;

  NemoChonkEnginePipeline engine(cfg);
  GgufReaderLimits header_only_limits{};
  header_only_limits.strict_tensor_bounds = false;
  std::string err;
  CHECK(engine.load_gguf_or_synthetic(gguf_path, &err, header_only_limits));
  CHECK(err.empty());

  // 1. DirectFileZeroCopyBridge readiness & aligned/page-cache-bypass read verification
  CHECK(engine.direct_file_bridge().is_open());
  CHECK(engine.direct_file_bridge().sector_alignment() >= kDirectBridgeDefaultAlignment);
  CHECK(engine.direct_file_bridge().configured_ram_cap_bytes() <= kDirectBridgeDefaultRamCapBytes);

  std::array<uint8_t, 4U> magic_bytes{};
  std::string read_err;
  CHECK(engine.read_model_shard_direct(0ULL, magic_bytes.data(), magic_bytes.size(), &read_err));
  CHECK(read_err.empty());
  uint32_t magic = 0U;
  std::memcpy(&magic, magic_bytes.data(), sizeof(uint32_t));
  CHECK(magic == kGgufMagic);

  // 2. Mall64MiBResidencyManager: all 32 GDP layers pinned, shortlist pinned, <= 64 MiB invariant
  for (uint32_t l = 0U; l < kNumGdpLayers; ++l) {
    CHECK(engine.mall_residency().is_gdp_layer_pinned(l));
  }
  CHECK(engine.mall_residency().draft_shortlist_rows() > 0U);
  CHECK(engine.mall_residency().verify_invariants());
  CHECK(engine.mall_residency().total_resident_bytes() <= kMallTotalBytes);

  // Drive two chat requests so MoE layer-0 activations promote hot experts into MALL and register hits
  ChatGenerationRequest req{};
  req.messages = {{"user", "Verify 64 MiB MALL hot-expert residency promotion and hit tracking.", "", {}, "", ""}};
  req.synthetic_reply_script = "[THINK]Checking MALL.[/THINK]MALL residency verified.";
  const ChatGenerationResponse r1 = engine.generate_chat(req);
  const ChatGenerationResponse r2 = engine.generate_chat(req);
  const ChatGenerationResponse r3 = engine.generate_chat(req);
  CHECK(r1.ok && r2.ok && r3.ok);
  CHECK(r3.mall_resident_bytes <= kMallTotalBytes);

  const PipelinePhase6Telemetry t = engine.phase6_telemetry();
  CHECK(t.direct_file_enabled);
  CHECK(t.direct_file_open);
  CHECK(t.direct_file_total_bytes_read >= 8ULL);
  CHECK(t.direct_file_max_inflight_ram_bytes <= t.direct_file_ram_cap_bytes);
  CHECK((t.direct_file_o_direct_hit_ops + t.direct_file_pread_fallback_ops) >= 1ULL);
  CHECK(t.mall_enabled);
  CHECK(t.mall_invariants_ok);
  CHECK(t.mall_pinned_bytes <= kMallTotalBytes);
  CHECK(t.mall_pinned_gdp_bytes >= kGdpTotalStateBytes);
  CHECK(t.mall_activations >= static_cast<uint64_t>(3U * kMoeTopK));
  CHECK(t.mall_resident_experts > 0U);
  CHECK(t.mall_hits > 0ULL);
  CHECK(t.mall_effective_bw_boost >= 1.0);
}

void test_phase7_wired_snapshot_prefix_cache_and_hisparse_kv() {
  NemoChonkRuntimeConfig cfg{};
  cfg.cpu_threads = 8U;
  cfg.prefix_page_size_tokens = 64U;
  cfg.enable_prefix_cache = true;
  cfg.prefix_caching_mode = PrefixCachingMode::Snapshot;
  cfg.enable_hisparse_host_kv = true;
  cfg.enable_mall_64mib_residency = true;
  cfg.draft_lm_head_quant = DraftLmHeadQuant::Mxfp4;

  NemoChonkEnginePipeline engine(cfg);
  std::string err;
  CHECK(engine.load_gguf_or_synthetic("", &err));
  CHECK(err.empty());

  // Verify HiSparse packed hybrid block geometry (vllm#75372) & 0-SSD budget
  CHECK(engine.hisparse_geometry().valid);
  CHECK(engine.hisparse_geometry().sparse_kv_block_tokens > kHiSparseIndexerPageTokens);
  CHECK(engine.hisparse_vram_plan().valid);
  CHECK(engine.hisparse_vram_plan().fits_rx7800xt_vram);
  CHECK(engine.hisparse_vram_plan().fits_host_ddr5_32gib);
  CHECK(engine.hisparse_kv_pool().is_valid());

  const std::string shared_sys =
      "You are NemoChonk-Nano-95B running on AMD Radeon RX 7800 XT (gfx1101) with 16 GiB VRAM, "
      "64 MiB Infinity Cache MALL, 32 GiB DDR5, and strict 0-SSD swap discipline. "
      "Always verify prefix cache hits, sparse MQA KV blocks, and lossless MTP drafting.";

  ChatGenerationRequest req1{};
  req1.messages = {
      {"system", shared_sys, "", {}, "", ""},
      {"user", "Summarize the 8 DSA sparse attention layers and 32 GDP linear attention layers.", "", {}, "", ""},
  };
  req1.synthetic_reply_script =
      "[THINK]Summarizing hybrid 32 GDP + 8 DSA architecture.[/THINK]"
      "NemoChonk-Nano-95B pairs 32 GDP recurrent layers with 8 DSA sparse-MQA layers.";

  // Snapshot payload must correspond to exactly its own aligned token frontier,
  // both for a cold request and for one resumed through a coupled cache hit.
  auto check_frontier = [&](const ChatGenerationRequest& req) {
    auto opts = req.format_options;
    opts.effort_hint = req.effort;
    const auto ids = engine.tokenizer().encode(Mistral5ChatFormatter::format_prompt(req.messages, opts),
                                               false, false, true);
    const auto& cache = engine.snapshot_prefix_cache();
    const auto hashes = compute_chained_prefix_hashes(ids, cache.block_size_tokens());
    const auto m = cache.index().match(hashes, static_cast<uint32_t>(ids.size()));
    CHECK(m.hit);
    CHECK(m.matched_tokens == ids.size() / cache.block_size_tokens() * cache.block_size_tokens());
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0; i < m.matched_tokens; ++i) {
      h ^= ((static_cast<uint64_t>(i) << 32U) | ids[i]) + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
    }
    CHECK(m.gdp_state_checksum == h);
  };
  const ChatGenerationResponse resp1 = engine.generate_chat(req1);
  CHECK(resp1.ok);
  check_frontier(req1);
  CHECK(!resp1.snapshot_prefix_cache_hit);
  CHECK(resp1.hisparse_selected_rows > 0U);

  const PipelinePhase6Telemetry t1 = engine.phase6_telemetry();
  CHECK(t1.snapshot_cache_valid);
  CHECK(t1.snapshot_cache_invariants_ok);
  CHECK(t1.snapshot_commits >= 1ULL);
  CHECK(t1.snapshot_live_nodes >= 1ULL);
  CHECK(t1.hisparse_pool_valid);
  CHECK(t1.hisparse_sparse_layers == kNumDsaLayers);
  CHECK(t1.hisparse_seq_len > 0U);
  CHECK(t1.hisparse_allocated_host_pages >= 1U);
  CHECK(t1.hisparse_host_allocated_bytes > 0ULL);
  CHECK(t1.hisparse_gather_calls >= 1ULL);

  // Repeat prompt with extended turn -> must trigger SnapshotPrefixCache hit and skip prefill tokens
  ChatGenerationRequest req2 = req1;
  req2.messages.push_back({"assistant", resp1.content, "", {}, "", ""});
  req2.messages.push_back({"user", "Now report the exact FP8 KV bytes per token.", "", {}, "", ""});
  req2.synthetic_reply_script =
      "[THINK]Prefix matched in snapshot cache.[/THINK]Each DSA layer uses 528 B/tok in FP8.";

  const ChatGenerationResponse resp2 = engine.generate_chat(req2);
  CHECK(resp2.ok);
  check_frontier(req2);
  CHECK(resp2.snapshot_prefix_cache_hit);
  CHECK(resp2.snapshot_cached_tokens >= 64U);
  CHECK(resp2.prefix_cache_hit);
  CHECK(resp2.usage.cached_prefix_tokens >= 64U);
  CHECK(resp2.usage.prefilled_tokens < resp2.usage.prompt_tokens);

  const PipelinePhase6Telemetry t2 = engine.phase6_telemetry();
  CHECK(t2.snapshot_cache_invariants_ok);
  CHECK(t2.snapshot_match_hits >= 1ULL);
  CHECK(t2.hisparse_gather_calls > t1.hisparse_gather_calls);
  CHECK(t2.hisparse_seq_len >= t1.hisparse_seq_len);
}

void test_phase7_wired_quant_draft_lm_head_and_wmma_warmup() {
  const std::array<DraftLmHeadQuant, 3U> modes = {
      DraftLmHeadQuant::Fp8,
      DraftLmHeadQuant::Mxfp4,
      DraftLmHeadQuant::Q4_0,
  };

  for (DraftLmHeadQuant qmode : modes) {
    NemoChonkRuntimeConfig cfg{};
    cfg.cpu_threads = 8U;
    cfg.enable_mtp = true;
    cfg.draft_lm_head_quant = qmode;
    cfg.prefix_caching_mode = PrefixCachingMode::Snapshot;
    cfg.enable_hisparse_host_kv = true;
    cfg.enable_mall_64mib_residency = true;
    cfg.enable_direct_file_io = true;

    NemoChonkEnginePipeline engine(cfg);
    CHECK(engine.load_gguf_or_synthetic(""));

    // Verify WMMA tile warmup hook (vllm#69480)
    const WmmaTileWarmupResult w1 = engine.warmup_wmma_tiles();
    const WmmaTileWarmupResult w2 = engine.warmup_wmma_tiles();
    CHECK(w1.completed);
    CHECK(w1.warmed_m_buckets == 5U);
    CHECK(w1.warmed_tile_shapes == 15U);
    CHECK(w1.warmup_checksum != 0ULL);
    CHECK(w1.warmup_checksum == w2.warmup_checksum);

    // Run live chat with MTP enabled to exercise QuantDraftLmHead in speculative path
    ChatGenerationRequest req{};
    req.messages = {{"user", "Verify lossless quantized draft lm_head with FP32 target.", "", {}, "", ""}};
    req.synthetic_reply_script = "[THINK]Checking Delta-KLD=0.0.[/THINK]Verified lossless drafting.";
    const ChatGenerationResponse resp = engine.generate_chat(req);
    CHECK(resp.ok);
    CHECK(resp.draft_lm_head_delta_kld < 1.0e-12);

    // Explicit direct Delta-KLD == 0.0 check
    const double explicit_kld = engine.verify_quant_draft_lm_head_delta_kld(cfg.default_sampling, 7U);
    CHECK(explicit_kld < 1.0e-12);

    const PipelinePhase6Telemetry t = engine.phase6_telemetry();
    CHECK(t.draft_lm_head_quant == qmode);
    CHECK(t.draft_lm_head_packed);
    CHECK(t.draft_lm_head_fp32_target_allowed);
    CHECK(t.draft_lm_head_output_dtype == HeadDtype::Float32);
    CHECK(t.draft_lm_head_storage_bytes > 0ULL);
    CHECK(t.draft_lm_head_verifications >= 2ULL);
    CHECK(t.draft_lm_head_last_delta_kld < 1.0e-12);
    CHECK(t.draft_lm_head_max_delta_kld < 1.0e-12);
    CHECK(t.draft_lm_head_estimated_vram_saved_mib > 0.0);
    CHECK(t.wmma_tiles_warmed);
    CHECK(t.wmma_warmed_tile_shapes == 15U);
    CHECK(t.wmma_warmup_checksum == w1.warmup_checksum);

    // Verify status_json surfaces phase6_subsystems live telemetry
    const std::string status = engine.status_json();
    CHECK(status.find("\"phase6_subsystems\":{") != std::string::npos);
    CHECK(status.find("\"direct_file_bridge\":{") != std::string::npos);
    CHECK(status.find("\"mall_64mib_residency\":{") != std::string::npos);
    CHECK(status.find("\"snapshot_prefix_cache\":{") != std::string::npos);
    CHECK(status.find("\"hisparse_host_kv\":{") != std::string::npos);
    CHECK(status.find("\"quant_draft_lm_head\":{") != std::string::npos);
    CHECK(status.find("\"wmma_warmup\":{\"warmed\":true") != std::string::npos);
  }
}

} // namespace

int main() {
  test_runtime_config_0ssd_guards();
  test_synthetic_gguf_load_and_0ssd_placement();
  test_multiturn_chat_think_toolcalls_streaming_and_prefix_cache();
  test_status_json_contract();
  test_phase6_enum_parsers();
  test_wired_sam_cascade_and_pinned_staging();
  test_wired_mistral_params_loader_and_quant_bridge();
  test_deterministic_8_thread_vs_1_thread();
  test_loop_detector_and_lossless_mtp();
  test_phase7_wired_direct_file_bridge_and_mall_64mib();
  test_phase7_wired_snapshot_prefix_cache_and_hisparse_kv();
  test_phase7_wired_quant_draft_lm_head_and_wmma_warmup();

  if (g_failures != 0) {
    std::cerr << "[FAIL] test_engine_pipeline: " << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "[PASS] test_engine_pipeline: all 12 test suites (" << g_checks
            << " checks) passed.\n";
  return 0;
}

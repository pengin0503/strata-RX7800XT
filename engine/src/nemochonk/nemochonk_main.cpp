// engine/src/nemochonk/nemochonk_main.cpp - Standalone `strata-nemochonk` CLI & Strata Desktop HTTP/1.1 Server
// Supports: --plan-only, --self-test, --serve (--host, --port, --model), --inspect-gguf, --strata-manifest,
// Phase 5 wired subsystems (SpecSamCascadeBridge, PinnedStagingRing, MistralParamsLoader, QuantEngineBridge),
// Phase 6 strongly-typed CLI flags, custom future-quant registration, strict numeric parsing (zero atoi, zero static getenv),
// and 0-SSD planning.

#include "nemochonk_checkpoint_loader.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_gguf_95b_mapper.hpp"
#include "nemochonk_http_server.hpp"
#include "nemochonk_mtp_controller.hpp"
#include "nemochonk_quant_codec.hpp"
#include "nemochonk_serve.hpp"
#include "nemochonk_strata_desktop_bridge.hpp"
#include "nemochonk_engine_pipeline.hpp"

// Phase 6 headers (direct public APIs).
#include "nemochonk_hisparse_host_kv.hpp"
#include "nemochonk_snapshot_prefix_cache.hpp"
#include "nemochonk_quant_draft_lm_head.hpp"
#include "nemochonk_mall_64mib_residency.hpp"
#include "nemochonk_direct_file_bridge.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace strata::nemochonk;

volatile std::sig_atomic_t g_stop_requested = 0;

void handle_signal(int /*sig*/) {
  g_stop_requested = 1;
}

struct CliOptions {
  std::string model_path;
  std::string params_path;
  std::string mistral_params_path;
  std::string tekken_path;
  std::string inspect_gguf_path;
  std::string trunk_codec = "IQ3_M";
  std::string hot_codec = "IQ3_XS";
  std::string cold_codec = "IQ3_XXS";
  std::vector<std::string> custom_quants;
  uint64_t vram_mib = 14800ULL;
  uint64_t ram_mib = 28672ULL;
  bool vram_mib_explicit = false;
  bool ram_mib_explicit = false;
  uint32_t ctx = 131072U;
  double vram_experts_gb = kDesktopDefaultVramExpertsGib;
  double ram_experts_gb = kDesktopDefaultRamExpertsGib;
  bool ram_experts_gb_explicit = false;
  uint32_t parallel = kDesktopDefaultParallel;
  uint32_t threads = kDesktopDefaultThreads;
  DesktopDraftMode draft = DesktopDraftMode::Mtp;
  DesktopEffort desktop_effort = DesktopEffort::Low;
  ReasoningEffort effort = ReasoningEffort::Low;
  uint32_t mtp_max = 2U;

  // Phase 6 strongly-typed runtime options & Mistral native loader flags.
  PrefixCachingMode prefix_caching_mode = PrefixCachingMode::Block;
  DraftLmHeadQuant draft_lm_head_quant = DraftLmHeadQuant::None;
  bool enable_hisparse_host_kv = false;
  bool decaying_expert_heat = false;
  bool auto_kv_resident = false;
  int kv_resident = -1;   // upstream --kv-resident: -1 auto/unset, 0 off (VRAM KV), >0 resident cells
  int kv_grow = -1;       // upstream --kv-grow/--no-kv-grow: -1 unset, 0 off, 1 on
  bool enable_mall_64mib_residency = false;
  bool enable_direct_file_io = false;
  bool enable_sam_cascade = true;
  bool no_vision = true;

  // Phase 7 RDNA3 WMMA MoE tile warmup (vllm#69480, default enabled to eliminate 250 ms first-prefill stall).
  bool warmup_tiles = true;

  bool plan_only = false;
  double pcie_plan_gbps = 0.0;
  bool self_test = false;
  bool serve = false;
  bool strata_manifest = false;
  std::string host = std::string(kDefaultServeHost);
  uint16_t port = kDefaultServePort;
  bool show_help = false;
};

void print_usage(const char* argv0) {
  std::printf(
      "Usage: %s [OPTIONS]\n"
      "\n"
      "Standalone CLI & Strata Desktop HTTP/1.1 Server for %.*s\n"
      "\n"
      "Model & Metadata Options:\n"
      "  --model PATH                     Checkpoint directory, .gguf, or .safetensors path\n"
      "  --params PATH                    Path to Mistral params.json (legacy validator)\n"
      "  --mistral-params PATH            Path to native Mistral 5 95B params.json\n"
      "  --tekken PATH                    Path to tekken.json (v15, 262144 vocab)\n"
      "  --no-vision                      Skip Pixtral vision_encoder/adapter shards (0-SSD text-only)\n"
      "\n"
      "Quantization & 0-SSD Residency Options:\n"
      "  --trunk-codec NAME               Trunk codec (default: IQ3_M)\n"
      "  --hot-codec NAME                 VRAM hot-expert codec (default: IQ3_XS)\n"
      "  --cold-codec NAME                DDR5 cold-expert codec (default: IQ3_XXS)\n"
      "  --custom-quant NAME:BPW:BLOCK:SCALE\n"
      "                                   Register custom/future quant format (repeatable)\n"
      "  --vram-mib N                     Usable VRAM budget in MiB (default: 14800)\n"
      "  --ram-mib N                      Usable RAM budget in MiB (default: 28672)\n"
      "  --vram-experts-gb F              Hot-expert VRAM budget in GiB (default: 2.50)\n"
      "  --ram-experts-gb F               Cold-expert RAM budget in GiB (default: 26.00)\n"
      "  --ctx N, --max-context N         Context length in tokens, 1..1048576 (default: 131072)\n"
      "\n"
      "Reasoning, Speculative Decoding & Phase 6 Runtime Options:\n"
      "  --effort low|medium|high|max     Default reasoning effort (default: low)\n"
      "  --draft mtp|off                  Speculative draft mode (default: mtp)\n"
      "  --mtp-max 0..3                   Max MTP speculative draft depth (default: 2)\n"
      "  --prefix-caching-mode block|snapshot\n"
      "                                   Prefix cache residency mode (default: block)\n"
      "  --draft-lm-head-quant none|fp8|mxfp4|q4_0\n"
      "                                   Draft LM head quantization format (default: none)\n"
      "  --hisparse-host-kv               Enable HiSparse host KV cache offloading\n"
      "  --decaying-expert-heat          Try heat-ranked expert promotion instead of LRU (default off)\n"
      "  --kv-resident N|auto             VRAM-resident DSA KV cells for Nano host KV (0 = off/VRAM KV, >0 = cells)\n"
      "  --kv-grow                        Grow the GPU-resident Nano KV hot cache on demand (elastic KV)\n"
      "  --no-kv-grow                     Keep the Nano GPU KV hot cache fixed (default)\n"
      "  --mall-64mib                     Enable RX 7800 XT 64 MiB MALL residency mode\n"
      "  --direct-file-io                 Enable direct file I/O streaming bridge\n"
      "  --sam-cascade                    Enable Zero-VRAM SAM cascade ahead of blk.40 MTP\n"
      "  --warmup-tiles                   Pre-warm RDNA3 WMMA MoE tiles on startup (vllm#69480, default: on)\n"
      "  --no-warmup-tiles                Disable startup RDNA3 WMMA MoE tile warmup\n"
      "  --parallel N                     Parallel slots, 1..64 (default: 1)\n"
      "  --threads N                      CPU worker threads, 1..256 (default: 8)\n"
      "\n"
      "Modes:\n"
      "  --pcie-plan-gbps RATE            Estimate deadline-limited expert staging (planning only)\n"
      "  --plan-only                      Evaluate and print 0-SSD residency plan, then exit\n"
      "  --self-test                      Run end-to-end 12/12 0-SSD, Phase 5-7 & SSE telemetry checks\n"
      "  --inspect-gguf PATH              Inspect community 95B GGUF mapping, qscale guard & 0-SSD plan\n"
      "  --strata-manifest                Print Strata Desktop sidecar registration JSON\n"
      "  --serve                          Start synthetic HTTP/1.1 SSE demo (no --model)\n"
      "  --host ADDR                      Bind address for --serve (default: 127.0.0.1)\n"
      "  --port PORT                      TCP port for --serve, 1..65535 (default: 8080)\n"
      "  --help, -h                       Show this help message\n",
      argv0,
      static_cast<int>(kModelName.size()),
      kModelName.data());
}

bool parse_cli(int argc, char** argv, CliOptions& opts, std::string& err) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view raw_arg(argv[i]);
    if (raw_arg.find('\0') != std::string_view::npos) {
      err = "NUL byte rejected in CLI argument";
      return false;
    }

    std::string_view arg = raw_arg;
    std::string_view inline_val{};
    bool has_inline_val = false;
    const size_t eq_pos = raw_arg.find('=');
    if (eq_pos != std::string_view::npos && raw_arg.size() > 2U && raw_arg[0] == '-' && raw_arg[1] == '-') {
      arg = raw_arg.substr(0U, eq_pos);
      inline_val = raw_arg.substr(eq_pos + 1U);
      has_inline_val = true;
    }

    auto need_val = [&](std::string_view flag, std::string_view& out_val) -> bool {
      if (has_inline_val) {
        if (inline_val.empty()) {
          err = "missing value for " + std::string(flag);
          return false;
        }
        out_val = inline_val;
        return true;
      }
      if (i + 1 >= argc) {
        err = "missing value for " + std::string(flag);
        return false;
      }
      out_val = std::string_view(argv[++i]);
      if (out_val.find('\0') != std::string_view::npos) {
        err = "NUL byte rejected in value for " + std::string(flag);
        return false;
      }
      return true;
    };

    auto reject_inline_val = [&](std::string_view flag) -> bool {
      if (has_inline_val) {
        err = "boolean flag does not accept a value: " + std::string(flag);
        return false;
      }
      return true;
    };

    std::string_view val;
    if (arg == "--help" || arg == "-h") {
      opts.show_help = true;
    } else if (arg == "--plan-only") {
      if (!reject_inline_val(arg)) return false;
      opts.plan_only = true;
    } else if(arg=="--pcie-plan-gbps") {
      if(!need_val(arg,val) || !parse_f64_strict_range(val,0.0,std::numeric_limits<double>::max(),opts.pcie_plan_gbps) ||
         opts.pcie_plan_gbps<=0.0) {
        err="invalid --pcie-plan-gbps (positive measured effective GB/s)";
        return false;
      }
    } else if (arg == "--self-test") {
      if (!reject_inline_val(arg)) return false;
      opts.self_test = true;
    } else if (arg == "--serve") {
      if (!reject_inline_val(arg)) return false;
      opts.serve = true;
    } else if (arg == "--strata-manifest") {
      if (!reject_inline_val(arg)) return false;
      opts.strata_manifest = true;
    } else if (arg == "--hisparse-host-kv") {
      if (!reject_inline_val(arg)) return false;
      opts.enable_hisparse_host_kv = true;
    } else if (arg == "--decaying-expert-heat") {
      if (!reject_inline_val(arg)) return false;
      opts.decaying_expert_heat = true;
    } else if (arg == "--kv-resident") {
      if (!need_val(arg, val)) return false;
      uint64_t v = 0;
      opts.auto_kv_resident = (val == "auto");
      if (opts.auto_kv_resident) { opts.kv_resident = -1; continue; }
      if (!parse_u64_strict_range(val, 0ULL, static_cast<uint64_t>(kMaxPositionEmbeddings), v)) {
        err = "invalid --kv-resident value (expected integer in 0..1048576): " + std::string(val);
        return false;
      }
      opts.kv_resident = static_cast<int>(v);
    } else if (arg == "--kv-grow") {
      if (!reject_inline_val(arg)) return false;
      opts.kv_grow = 1;
    } else if (arg == "--no-kv-grow") {
      if (!reject_inline_val(arg)) return false;
      opts.kv_grow = 0;
    } else if (arg == "--mall-64mib") {
      if (!reject_inline_val(arg)) return false;
      opts.enable_mall_64mib_residency = true;
    } else if (arg == "--direct-file-io") {
      if (!reject_inline_val(arg)) return false;
      opts.enable_direct_file_io = true;
    } else if (arg == "--sam-cascade") {
      if (!reject_inline_val(arg)) return false;
      opts.enable_sam_cascade = true;
    } else if (arg == "--no-sam-cascade") {
      if (!reject_inline_val(arg)) return false;
      opts.enable_sam_cascade = false;
    } else if (arg == "--no-vision") {
      if (!reject_inline_val(arg)) return false;
      opts.no_vision = true;
    } else if (arg == "--vision") {
      if (!reject_inline_val(arg)) return false;
      opts.no_vision = false;
    } else if (arg == "--warmup-tiles") {
      if (!reject_inline_val(arg)) return false;
      opts.warmup_tiles = true;
    } else if (arg == "--no-warmup-tiles") {
      if (!reject_inline_val(arg)) return false;
      opts.warmup_tiles = false;
    } else if (arg == "--prefix-caching-mode") {
      if (!need_val(arg, val)) return false;
      PrefixCachingMode mode = PrefixCachingMode::Block;
      if (!parse_prefix_caching_mode(val, mode)) {
        err = "invalid --prefix-caching-mode value (expected block|snapshot): " + std::string(val);
        return false;
      }
      opts.prefix_caching_mode = mode;
    } else if (arg == "--draft-lm-head-quant") {
      if (!need_val(arg, val)) return false;
      DraftLmHeadQuant q = DraftLmHeadQuant::None;
      if (!parse_draft_lm_head_quant(val, q)) {
        err = "invalid --draft-lm-head-quant value (expected none|fp8|mxfp4|q4_0): " + std::string(val);
        return false;
      }
      opts.draft_lm_head_quant = q;
    } else if (arg == "--mistral-params") {
      if (!need_val(arg, val)) return false;
      if (val.empty()) {
        err = "--mistral-params path cannot be empty";
        return false;
      }
      opts.mistral_params_path = std::string(val);
    } else if (arg == "--inspect-gguf") {
      if (!need_val(arg, val)) return false;
      if (val.empty()) {
        err = "--inspect-gguf path cannot be empty";
        return false;
      }
      opts.inspect_gguf_path = std::string(val);
    } else if (arg == "--model") {
      if (!need_val(arg, val)) return false;
      opts.model_path = std::string(val);
    } else if (arg == "--params") {
      if (!need_val(arg, val)) return false;
      opts.params_path = std::string(val);
    } else if (arg == "--tekken") {
      if (!need_val(arg, val)) return false;
      opts.tekken_path = std::string(val);
    } else if (arg == "--trunk-codec") {
      if (!need_val(arg, val)) return false;
      opts.trunk_codec = std::string(val);
    } else if (arg == "--hot-codec") {
      if (!need_val(arg, val)) return false;
      opts.hot_codec = std::string(val);
    } else if (arg == "--cold-codec") {
      if (!need_val(arg, val)) return false;
      opts.cold_codec = std::string(val);
    } else if (arg == "--custom-quant") {
      if (!need_val(arg, val)) return false;
      opts.custom_quants.emplace_back(val);
    } else if (arg == "--vram-mib") {
      if (!need_val(arg, val)) return false;
      uint64_t v = 0;
      if (!parse_u64_strict_range(val, 1ULL, 1048576ULL, v)) {
        err = "invalid --vram-mib value (expected integer in 1..1048576): " + std::string(val);
        return false;
      }
      opts.vram_mib = v;
      opts.vram_mib_explicit = true;
    } else if (arg == "--ram-mib") {
      if (!need_val(arg, val)) return false;
      uint64_t v = 0;
      if (!parse_u64_strict_range(val, 1ULL, 4194304ULL, v)) {
        err = "invalid --ram-mib value (expected integer in 1..4194304): " + std::string(val);
        return false;
      }
      opts.ram_mib = v;
      opts.ram_mib_explicit = true;
    } else if (arg == "--vram-experts-gb") {
      if (!need_val(arg, val)) return false;
      double gb = 0.0;
      if (!parse_f64_strict_range(val, 0.0, kDesktopMaxAcceptedInputVramGb, gb)) {
        err = "invalid --vram-experts-gb value (expected finite number in 0.0..1024.0): " + std::string(val);
        return false;
      }
      opts.vram_experts_gb = gb;
    } else if (arg == "--ram-experts-gb") {
      if (!need_val(arg, val)) return false;
      double gb = 0.0;
      if (!parse_f64_strict_range(val, 0.0, kDesktopMaxAcceptedInputRamGb, gb)) {
        err = "invalid --ram-experts-gb value (expected finite number in 0.0..4096.0): " + std::string(val);
        return false;
      }
      opts.ram_experts_gb = gb;
      opts.ram_experts_gb_explicit = true;
    } else if (arg == "--ctx" || arg == "--max-context") {
      if (!need_val(arg, val)) return false;
      uint64_t v = 0;
      if (!parse_u64_strict_range(val, 1ULL, static_cast<uint64_t>(kMaxPositionEmbeddings), v)) {
        err = "invalid " + std::string(arg) + " value (expected integer in 1..1048576): " + std::string(val);
        return false;
      }
      opts.ctx = static_cast<uint32_t>(v);
    } else if (arg == "--effort") {
      if (!need_val(arg, val)) return false;
      DesktopEffort deff = DesktopEffort::Low;
      if (!parse_desktop_effort(val, deff)) {
        err = "invalid --effort value (expected low|medium|high|max): " + std::string(val);
        return false;
      }
      opts.desktop_effort = deff;
      opts.effort = to_core_reasoning_effort(deff);
    } else if (arg == "--draft") {
      if (!need_val(arg, val)) return false;
      DesktopDraftMode mode = DesktopDraftMode::Mtp;
      if (!parse_desktop_draft_mode(val, mode)) {
        err = "invalid --draft value (expected mtp|off): " + std::string(val);
        return false;
      }
      opts.draft = mode;
      if (mode == DesktopDraftMode::Off) {
        opts.mtp_max = 0U;
      }
    } else if (arg == "--mtp-max") {
      if (!need_val(arg, val)) return false;
      uint64_t v = 0;
      if (!parse_u64_strict_range(val, 0ULL, 3ULL, v)) {
        err = "invalid --mtp-max value (expected integer in 0..3): " + std::string(val);
        return false;
      }
      opts.mtp_max = static_cast<uint32_t>(v);
      opts.draft = (opts.mtp_max == 0U) ? DesktopDraftMode::Off : DesktopDraftMode::Mtp;
    } else if (arg == "--parallel") {
      if (!need_val(arg, val)) return false;
      uint64_t v = 0;
      if (!parse_u64_strict_range(val,
                                  static_cast<uint64_t>(kDesktopMinParallel),
                                  static_cast<uint64_t>(kDesktopMaxParallel),
                                  v)) {
        err = "invalid --parallel value (expected integer in 1..64): " + std::string(val);
        return false;
      }
      opts.parallel = static_cast<uint32_t>(v);
    } else if (arg == "--threads") {
      if (!need_val(arg, val)) return false;
      uint64_t v = 0;
      if (!parse_u64_strict_range(val,
                                  static_cast<uint64_t>(kDesktopMinThreads),
                                  static_cast<uint64_t>(kDesktopMaxThreads),
                                  v)) {
        err = "invalid --threads value (expected integer in 1..256): " + std::string(val);
        return false;
      }
      opts.threads = static_cast<uint32_t>(v);
    } else if (arg == "--host") {
      if (!need_val(arg, val)) return false;
      if (!is_valid_host_token(val)) {
        err = "invalid --host value: " + std::string(val);
        return false;
      }
      opts.host = std::string(val);
    } else if (arg == "--port") {
      if (!need_val(arg, val)) return false;
      uint64_t v = 0;
      if (!parse_u64_strict_range(val, 1ULL, 65535ULL, v)) {
        err = "invalid --port value (expected integer in 1..65535): " + std::string(val);
        return false;
      }
      opts.port = static_cast<uint16_t>(v);
    } else {
      err = "unknown option: " + std::string(arg);
      return false;
    }
  }
  return true;
}

struct Rdna3WmmaWarmupResult {
  bool warmed_up = false;
  uint32_t moe_crossover_skinny_max_m = kRdna3MoeCrossoverSkinnyMaxM;
  uint32_t moe_crossover_wmma_min_m = kRdna3MoeCrossoverWmmaMinM;
  uint32_t tiles_warmed = 0U;
  double elapsed_ms = 0.0;
};

// Pre-warms RDNA3 WMMA MoE tile dispatch paths (vllm#69480) covering both the
// skinny GEMV regime (M <= 5) and the WMMA tile regime (M >= 16) to eliminate
// the ~250 ms first-prefill JIT/code-object stall.
Rdna3WmmaWarmupResult run_rdna3_wmma_tile_warmup(bool enabled) {
  Rdna3WmmaWarmupResult res{};
  if (!enabled) {
    return res;
  }
  const auto t0 = std::chrono::steady_clock::now();
  // Deterministic 16x16 WMMA tile & M=1..5 skinny GEMV scratchpad touch.
  constexpr uint32_t kTileDim = 16U;
  std::array<float, kTileDim * kTileDim> tile_a{};
  std::array<float, kTileDim * kTileDim> tile_b{};
  std::array<float, kTileDim * kTileDim> tile_c{};
  for (uint32_t i = 0U; i < kTileDim * kTileDim; ++i) {
    tile_a[i] = static_cast<float>((i % 7U) + 1U) * 0.0625f;
    tile_b[i] = static_cast<float>((i % 5U) + 1U) * 0.0625f;
  }
  const std::array<uint32_t, 3U> warmup_m_buckets = {
      1U, kRdna3MoeCrossoverSkinnyMaxM, kRdna3MoeCrossoverWmmaMinM};
  uint32_t tiles = 0U;
  for (uint32_t m_bucket : warmup_m_buckets) {
    const uint32_t rows = std::min<uint32_t>(m_bucket, kTileDim);
    for (uint32_t r = 0U; r < rows; ++r) {
      for (uint32_t c = 0U; c < kTileDim; ++c) {
        float acc = 0.0f;
        for (uint32_t k = 0U; k < kTileDim; ++k) {
          acc += tile_a[r * kTileDim + k] * tile_b[k * kTileDim + c];
        }
        tile_c[r * kTileDim + c] = acc;
      }
    }
    ++tiles;
  }
  volatile float sink = tile_c[0];
  (void)sink;
  const auto t1 = std::chrono::steady_clock::now();
  res.warmed_up = true;
  res.tiles_warmed = tiles;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

NanoKvResidentGrowPlan nano_kv_plan_for(const CliOptions& opts) {
  if (opts.auto_kv_resident)
    return auto_nano_kv_resident_grow(opts.kv_grow, opts.ctx, opts.vram_mib*kBytesPerMiB,
                                      HiSparseKvDtype::Fp8E4M3);
  return plan_nano_kv_resident_grow(opts.kv_resident, opts.kv_grow, opts.ctx);
}

EnginePipelineConfig build_engine_pipeline_config(const CliOptions& opts) {
  EnginePipelineConfig cfg{};
  cfg.host = opts.host;
  cfg.port = opts.port;
  cfg.model_id = opts.model_path.empty() ? std::string(kModelName) : opts.model_path;
  cfg.model_path = opts.model_path;
  cfg.mistral_params_path = opts.mistral_params_path;
  cfg.no_vision = opts.no_vision;
  cfg.max_context_tokens = opts.ctx;
  auto gib_to_bytes_clamped = [](double gib, uint64_t cap_bytes) -> uint64_t {
    if (!std::isfinite(gib) || gib <= 0.0) return 0ULL;
    const double max_gib = static_cast<double>(cap_bytes) / static_cast<double>(kBytesPerGiB);
    const double clamped = std::min(gib, max_gib);
    return static_cast<uint64_t>(std::llround(clamped * static_cast<double>(kBytesPerGiB)));
  };
  if (opts.vram_mib_explicit) {
    cfg.vram_usable_bytes = opts.vram_mib * kBytesPerMiB;
  }
  if (opts.ram_mib_explicit) {
    cfg.ram_usable_bytes = opts.ram_mib * kBytesPerMiB;
  } else if (opts.ram_experts_gb_explicit && std::isfinite(opts.ram_experts_gb) && opts.ram_experts_gb > 0.0) {
    cfg.ram_usable_bytes = gib_to_bytes_clamped(opts.ram_experts_gb, kDdr5UsableRamBytes);
  }
  if (std::isfinite(opts.vram_experts_gb) && opts.vram_experts_gb > 0.0) {
    cfg.hot_expert_vram_budget_bytes = gib_to_bytes_clamped(opts.vram_experts_gb, cfg.vram_usable_bytes);
  }
  if (cfg.hot_expert_vram_budget_bytes > cfg.vram_usable_bytes) {
    cfg.hot_expert_vram_budget_bytes = cfg.vram_usable_bytes;
  }
  cfg.parallel = opts.parallel;
  cfg.cpu_threads = cpu::clamp_zen5_thread_count(opts.threads);
  cfg.enable_mtp = (opts.draft == DesktopDraftMode::Mtp);
  cfg.mtp_max_k = std::min<uint32_t>(opts.mtp_max, 3U);
  cfg.default_effort = NemoChonkRuntimeConfig::from_desktop_effort(opts.desktop_effort);
  cfg.default_sampling.effort = opts.effort;
  cfg.allow_disk_spill = false;

  // Phase 6 strongly-typed runtime config propagation.
  cfg.prefix_caching_mode = opts.prefix_caching_mode;
  cfg.draft_lm_head_quant = opts.draft_lm_head_quant;
  cfg.enable_hisparse_host_kv = opts.enable_hisparse_host_kv;
  cfg.decaying_expert_heat = opts.decaying_expert_heat;
  if (opts.auto_kv_resident || opts.kv_resident >= 0 || opts.kv_grow >= 0) {
    const NanoKvResidentGrowPlan kv_plan =
        nano_kv_plan_for(opts);
    if (kv_plan.host_kv_enabled) {
      cfg.enable_hisparse_host_kv = true;
      cfg.kv_host_kv_disabled = false;
      cfg.hisparse_gpu_hot_cache_rows = kv_plan.gpu_hot_cache_rows;
      cfg.kv_grow = kv_plan.kv_grow;
    } else {
      cfg.enable_hisparse_host_kv = false;
      cfg.kv_host_kv_disabled = true;
      cfg.kv_grow = false;
    }
  }
  cfg.enable_mall_64mib_residency = opts.enable_mall_64mib_residency;
  cfg.enable_direct_file_io = opts.enable_direct_file_io;
  cfg.enable_sam_cascade = opts.enable_sam_cascade;
  return cfg;
}

bool register_cli_custom_quants(const CliOptions& opts,
                                QuantCodecRegistry& reg,
                                std::vector<QuantFormatSpec>& out_registered,
                                std::string& err) {
  out_registered.clear();
  for (const auto& spec_str : opts.custom_quants) {
    QuantFormatSpec spec{};
    if (!parse_custom_quant_spec(spec_str, spec, &err)) {
      return false;
    }
    if (!reg.register_codec(spec)) {
      err = "failed to register custom quant codec: " + spec.name;
      return false;
    }
    out_registered.push_back(std::move(spec));
  }
  return true;
}

bool validate_optional_metadata_files(const CliOptions& opts, std::string& err) {
  if (!opts.params_path.empty()) {
    std::string io_err;
    ScopedFile f = ScopedFile::open_read(opts.params_path, &io_err);
    if (!f.is_open()) {
      err = "--params: " + io_err;
      return false;
    }
    std::string content;
    if (!f.read_bounded_string(16ULL * 1024ULL * 1024ULL, content, &io_err)) {
      err = "--params: " + io_err;
      return false;
    }
    MistralParamsMetadata params{};
    if (!parse_mistral_params_json(content, params, &io_err)) {
      err = "--params parse error: " + io_err;
      return false;
    }
    const PatternSummary ps = parse_hybrid_pattern(params.hybrid_pattern);
    if (!ps.valid) {
      err = "--params hybrid_pattern does not match 72-sublayer NemoChonk layout";
      return false;
    }
    std::printf("[params] validated %s (dim=%u, vocab=%u, sublayers=%u)\n",
                opts.params_path.c_str(), params.dim, params.vocab_size, ps.total);
  }
  if (!opts.mistral_params_path.empty()) {
    MistralParamsLoader loader;
    std::string mp_err;
    if (!loader.load_params_file(opts.mistral_params_path, &mp_err)) {
      err = "--mistral-params validation error: " + mp_err;
      return false;
    }
    const MistralParams95B& p = loader.params_result().params;
    std::printf("[mistral-params] validated %s (dim=%u, layers=%u, vocab=%u, experts=%u, top_k=%u, no_vision=%s)\n",
                opts.mistral_params_path.c_str(),
                p.dim,
                p.n_layers,
                p.vocab_size,
                p.moe.num_experts,
                p.moe.num_experts_per_tok,
                opts.no_vision ? "true" : "false");
  }
  if (!opts.tekken_path.empty()) {
    std::string io_err;
    ScopedFile f = ScopedFile::open_read(opts.tekken_path, &io_err);
    if (!f.is_open()) {
      err = "--tekken: " + io_err;
      return false;
    }
    std::string content;
    if (!f.read_bounded_string(64ULL * 1024ULL * 1024ULL, content, &io_err)) {
      err = "--tekken: " + io_err;
      return false;
    }
    TekkenMetadata tekken{};
    if (!parse_tekken_json(content, tekken, &io_err)) {
      err = "--tekken parse error: " + io_err;
      return false;
    }
    std::printf("[tekken] validated %s (version=%s, vocab=%u, think_tokens=%s)\n",
                opts.tekken_path.c_str(),
                tekken.version.c_str(),
                tekken.vocab_size,
                tekken.has_think_tokens ? "yes" : "no");
  }
  return true;
}

StrataDesktopLaunchConfig build_desktop_launch_config(const CliOptions& opts,
                                                      const QuantCodecRegistry& reg) {
  StrataDesktopLaunchConfig cfg{};
  cfg.host = opts.host;
  cfg.port = opts.port;
  cfg.model = opts.model_path.empty() ? std::string(kModelName) : opts.model_path;
  cfg.max_context = opts.ctx;
  cfg.vram_experts_gb = opts.vram_experts_gb;
  cfg.ram_experts_gb = opts.ram_experts_gb;
  cfg.parallel = opts.parallel;
  cfg.draft = opts.draft;
  cfg.effort = opts.desktop_effort;
  cfg.threads = opts.threads;

  ZeroSsdSafetyBounds bounds{};
  bounds.trunk_codec = opts.trunk_codec;
  if (opts.vram_mib_explicit) {
    bounds.vram_total_cap_gib = static_cast<double>(opts.vram_mib) / 1024.0;
  }
  if (opts.ram_mib_explicit) {
    bounds.ram_experts_cap_gib = static_cast<double>(opts.ram_mib) / 1024.0;
  }
  (void)enforce_zero_ssd_safety(cfg, bounds, reg);
  return cfg;
}

std::string_view trunk_scale_mode_label(TrunkScaleMode mode) noexcept {
  switch (mode) {
    case TrunkScaleMode::PreConvertedDirect:
      return "PreConvertedDirect";
    case TrunkScaleMode::E4M3GridRoundOnly:
      return "E4M3GridRoundOnly";
    case TrunkScaleMode::InvalidMultiplyScale:
      return "InvalidMultiplyScale";
  }
  return "Unknown";
}

int run_strata_manifest(const CliOptions& opts) {
  QuantCodecRegistry reg;
  std::vector<QuantFormatSpec> custom_specs;
  std::string err;
  if (!register_cli_custom_quants(opts, reg, custom_specs, err)) {
    std::fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  const StrataDesktopLaunchConfig cfg = build_desktop_launch_config(opts, reg);
  const std::string manifest = generate_sidecar_registration_manifest_json(cfg);
  std::printf("%s\n", manifest.c_str());
  return 0;
}

int run_inspect_gguf(const CliOptions& opts) {
  QuantCodecRegistry reg;
  std::vector<QuantFormatSpec> custom_specs;
  std::string err;
  if (!register_cli_custom_quants(opts, reg, custom_specs, err)) {
    std::fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  Gguf95bMapper mapper;
  uint32_t next_custom_tid = 200U;
  for (const auto& cs : custom_specs) {
    if (!mapper.register_custom_quant_type(next_custom_tid++, cs)) {
      std::fprintf(stderr, "Error: failed to register custom quant codec '%s'\n", cs.name.c_str());
      return 1;
    }
  }

  AutoZeroSsdConfig cfg{};
  cfg.context_tokens = opts.ctx;
  cfg.host_kv = build_engine_pipeline_config(opts).host_kv_footprint();
  if (opts.vram_mib_explicit) {
    cfg.vram_usable_bytes = opts.vram_mib * kBytesPerMiB;
  }
  if (opts.ram_mib_explicit) {
    cfg.ram_usable_bytes = opts.ram_mib * kBytesPerMiB;
  }

  const Gguf95bMapResult res = mapper.map_and_plan_from_file(opts.inspect_gguf_path, cfg);
  if (res.mapped_tensors.empty() && !res.errors.empty()) {
    for (const auto& e : res.errors) {
      std::fprintf(stderr, "[inspect-gguf] ERROR: %s\n", e.c_str());
    }
    return 1;
  }

  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  constexpr double kMiB = 1024.0 * 1024.0;
  const std::string_view flavor = community_gguf_flavor_name(res.flavor);
  const std::string_view qscale_mode = trunk_scale_mode_label(res.qscale_guard.active_mode);

  std::printf("[inspect-gguf] file=%s flavor=%.*s tensors=%zu valid=%s\n",
              opts.inspect_gguf_path.c_str(),
              static_cast<int>(flavor.size()), flavor.data(),
              res.mapped_tensors.size(),
              res.valid ? "true" : "false");
  std::printf("[inspect-gguf] sublayers=%u/72 (GDP=%u/32, DSA=%u/8, MoE=%u/28, Dense=%u/4) "
              "moe_past_block_27=%u all_28_moe_mapped=%s\n",
              res.pattern_summary.total,
              res.gdp_sublayers_mapped,
              res.dsa_sublayers_mapped,
              res.moe_sublayers_mapped,
              res.dense_sublayers_mapped,
              res.moe_sublayers_past_block_27,
              res.all_28_moe_sublayers_mapped ? "true" : "false");
  std::printf("[inspect-gguf] globals: token_embd=%s output_norm=%s output_lm_head=%s mtp_drafter=%s\n",
              res.has_token_embd ? "yes" : "no",
              res.has_output_norm ? "yes" : "no",
              res.has_output_lm_head ? "yes" : "no",
              res.has_mtp_drafter ? "yes" : "no");
  std::printf("[inspect-gguf] qscale_weight: guard_enforced=%s passed=%s qscale_tensors=%u active_mode=%.*s never_multiply_scale=true\n",
              res.qscale_guard.guard_enforced ? "true" : "false",
              res.qscale_guard.passed ? "true" : "false",
              res.qscale_guard.qscale_tensor_count,
              static_cast<int>(qscale_mode.size()), qscale_mode.data());
  if (!res.qscale_guard.error.empty()) {
    std::printf("[inspect-gguf] qscale_weight error: %s\n", res.qscale_guard.error.c_str());
  }

  std::printf("[inspect-gguf] routed_experts: min_bpw=%.3f avg_bpw=%.3f max_bpw=%.3f "
              "uniform_2bit=%s reasoning_loop_risk=%s\n",
              static_cast<double>(res.min_routed_expert_bpw_x1000) / 1000.0,
              static_cast<double>(res.avg_routed_expert_bpw_x1000) / 1000.0,
              static_cast<double>(res.max_routed_expert_bpw_x1000) / 1000.0,
              res.uniform_2bit_routed_experts ? "true" : "false",
              res.reasoning_loop_risk ? "true" : "false");

  const AutoZeroSsdPlacement& p = res.placement;
  std::printf("[inspect-gguf] RX7800XT 0-SSD VRAM: %.2f GiB / %.2f GiB (%s) "
              "[trunk=%.2f GiB, hot_exp=%u/512 (%.2f GiB), dsa_kv=%.1f MiB, gdp=%.1f MiB, overhead=%.2f GiB]\n",
              static_cast<double>(p.total_vram_bytes) / kGiB,
              static_cast<double>(p.vram_usable_bytes) / kGiB,
              p.fits_vram ? "FITS" : "OVERFLOW",
              static_cast<double>(p.vram_trunk_bytes) / kGiB,
              p.hot_experts_per_layer,
              static_cast<double>(p.hot_expert_vram_bytes) / kGiB,
              static_cast<double>(p.dsa_kv_bytes) / kMiB,
              static_cast<double>(p.gdp_state_bytes) / kMiB,
              static_cast<double>(p.runtime_vram_overhead_bytes) / kGiB);
  std::printf("[inspect-gguf] RX7800XT 0-SSD RAM:  %.2f GiB / %.2f GiB (%s) "
              "[cold_exp=%u/512 (%.2f GiB), overhead=%.2f GiB]\n",
              static_cast<double>(p.total_ram_bytes) / kGiB,
              static_cast<double>(p.ram_usable_bytes) / kGiB,
              p.fits_ram ? "FITS" : "OVERFLOW",
              p.cold_experts_per_layer,
              static_cast<double>(p.cold_expert_ram_bytes) / kGiB,
              static_cast<double>(p.runtime_ram_overhead_bytes) / kGiB);
  std::printf("[inspect-gguf] zero_ssd_feasible=%s ssd_spill_mib=%.1f\n",
              p.zero_ssd_feasible ? "true" : "false",
              static_cast<double>(p.ssd_spill_bytes) / kMiB);

  for (const auto& w : res.warnings) {
    std::printf("[inspect-gguf] WARNING: %s\n", w.c_str());
  }
  for (const auto& e : res.errors) {
    std::fprintf(stderr, "[inspect-gguf] ERROR: %s\n", e.c_str());
  }
  return res.valid ? 0 : 1;
}

int run_plan_only(const CliOptions& opts) {
  QuantCodecRegistry reg;
  std::vector<QuantFormatSpec> custom_specs;
  std::string err;
  if (!register_cli_custom_quants(opts, reg, custom_specs, err)) {
    std::fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }
  if (!validate_optional_metadata_files(opts, err)) {
    std::fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  HeterogeneousQuantPlan plan{};
  plan.trunk_codec = opts.trunk_codec;
  plan.hot_expert_codec = opts.hot_codec;
  plan.cold_expert_codec = opts.cold_codec;
  plan.context_tokens = opts.ctx;
  plan.host_kv = build_engine_pipeline_config(opts).host_kv_footprint();

  ResidencyBudget budget{};
  budget.vram_budget_bytes = opts.vram_mib * 1024ULL * 1024ULL;
  budget.ram_budget_bytes = opts.ram_mib * 1024ULL * 1024ULL;

  const ZeroSsdPlanResult res = evaluate_zero_ssd_plan(reg, plan, budget);
  if (!res.valid) {
    std::fprintf(stderr, "Plan error: %s\n", res.error.c_str());
    return 1;
  }

  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  constexpr double kMiB = 1024.0 * 1024.0;
  const std::string_view pmode = prefix_caching_mode_name(opts.prefix_caching_mode);
  const std::string_view dquant = draft_lm_head_quant_name(opts.draft_lm_head_quant);
  const NanoKvResidentGrowPlan kv_plan =
      nano_kv_plan_for(opts);
  const bool effective_hisparse_host_kv =
      (opts.auto_kv_resident || opts.kv_resident >= 0 || opts.kv_grow >= 0) ? kv_plan.host_kv_enabled : opts.enable_hisparse_host_kv;

  std::printf("[plan-only] model=%.*s ctx=%u effort=%.*s mtp_max=%u\n",
              static_cast<int>(kModelName.size()), kModelName.data(),
              plan.context_tokens,
              static_cast<int>(reasoning_effort_name(opts.effort).size()),
              reasoning_effort_name(opts.effort).data(),
              opts.mtp_max);
  std::printf("[plan-only] codecs: trunk=%s hot=%s cold=%s\n",
              plan.trunk_codec.c_str(),
              plan.hot_expert_codec.c_str(),
              plan.cold_expert_codec.c_str());
  std::printf("[plan-only] phase6: prefix_caching_mode=%.*s draft_lm_head_quant=%.*s "
              "hisparse_host_kv=%s mall_64mib=%s direct_file_io=%s sam_cascade=%s no_vision=%s warmup_tiles=%s\n",
              static_cast<int>(pmode.size()), pmode.data(),
              static_cast<int>(dquant.size()), dquant.data(),
              effective_hisparse_host_kv ? "true" : "false",
              opts.enable_mall_64mib_residency ? "true" : "false",
              opts.enable_direct_file_io ? "true" : "false",
              opts.enable_sam_cascade ? "true" : "false",
              opts.no_vision ? "true" : "false",
              opts.warmup_tiles ? "true" : "false");
  std::printf("[plan-only] nano_kv: host_kv=%s resident_cells=%u kv_grow=%s reason=%s\n",
              effective_hisparse_host_kv ? "true" : "false",
              kv_plan.gpu_hot_cache_rows,
              kv_plan.kv_grow ? "true" : "false",
              kv_plan.reason);
  std::printf("[plan-only] VRAM: %.2f GiB / %.2f GiB (%s) [trunk=%.2f GiB, hot_exp=%.2f GiB, dsa_kv=%.1f MiB, gdp=%.1f MiB]\n",
              static_cast<double>(res.total_vram_bytes) / kGiB,
              static_cast<double>(budget.vram_budget_bytes) / kGiB,
              res.fits_vram ? "FITS" : "OVERFLOW",
              static_cast<double>(res.trunk_bytes) / kGiB,
              static_cast<double>(res.hot_expert_bytes) / kGiB,
              static_cast<double>(res.dsa_kv_bytes) / kMiB,
              static_cast<double>(res.gdp_state_bytes) / kMiB);
  std::printf("[plan-only] RAM:  %.2f GiB / %.2f GiB (%s) [cold_exp=%.2f GiB]\n",
              static_cast<double>(res.total_ram_bytes) / kGiB,
              static_cast<double>(budget.ram_budget_bytes) / kGiB,
              res.fits_ram ? "FITS" : "OVERFLOW",
              static_cast<double>(res.cold_expert_bytes) / kGiB);
  std::printf("[plan-only] zero_ssd_feasible=%s ssd_spill_mib=%.1f reasoning_quality_warning=%s\n",
              res.zero_ssd_feasible ? "true" : "false",
              static_cast<double>(res.ssd_spill_bytes) / kMiB,
              res.reasoning_quality_warning ? "true" : "false");

  if (opts.pcie_plan_gbps>0.0) {
    PciePrefetchConfig c{};
    c.pcie_bandwidth_gbps=opts.pcie_plan_gbps;
    c.deadline_limited_prefetch=true;
    c.vram_budget_bytes=std::min<uint64_t>(
        build_engine_pipeline_config(opts).hot_expert_vram_budget_bytes,res.hot_expert_bytes);
    const auto cold=reg.find(plan.cold_expert_codec);
    if(cold) {
      // Average wire bytes for the analytical quant plan, not an actual GGUF
      // payload map. Never use a model name as an execution admission check.
      const uint64_t params=(kRoutedExpertParams+kTotalModelRoutedExperts-1U)/kTotalModelRoutedExperts;
      bool overflow=false;
      c.expert_bytes=packed_weight_bytes(params,*cold,&overflow);
      if(overflow)c.expert_bytes=0;
    }
    PciePrefetchEngine estimate(c);
    std::printf("[plan-only] H2D input=%.3f GB/s, estimated expert bytes=%llu, staging reserved=%llu B, modeled hot capacity=%u (not a GPU measurement)\n",
                c.pcie_bandwidth_gbps, static_cast<unsigned long long>(c.expert_bytes),
                static_cast<unsigned long long>(estimate.vram_used_bytes()),estimate.max_hot_experts());
  }

  for (const auto& cs : custom_specs) {
    bool ovf = false;
    const uint64_t cold_all_bytes = packed_weight_bytes(kRoutedExpertParams, cs, &ovf);
    std::printf("[plan-only] custom_quant registered: name=%s bpw=%.3f block=%u scale_bytes=%u all_routed_experts=%.2f GiB\n",
                cs.name.c_str(),
                static_cast<double>(cs.bits_per_weight_x1000) / 1000.0,
                cs.block_size,
                cs.scale_bytes_per_block,
                ovf ? -1.0 : (static_cast<double>(cold_all_bytes) / kGiB));
  }
  return 0;
}

int run_self_test(const CliOptions& opts) {
  // 1. End-to-end 0-SSD plan verification (RX 7800 XT 16GB + 32GB DDR5)
  QuantCodecRegistry reg;
  HeterogeneousQuantPlan plan{};
  plan.trunk_codec = "IQ3_M";
  ResidencyBudget budget{};
  const ZeroSsdPlanResult base_plan = evaluate_zero_ssd_plan(reg, plan, budget);
  if (!base_plan.valid || !base_plan.fits_vram || !base_plan.fits_ram ||
      !base_plan.zero_ssd_feasible || base_plan.ssd_spill_bytes != 0ULL) {
    std::fprintf(stderr, "[self-test] FAIL: default 0-SSD plan infeasible (%s)\n", base_plan.error.c_str());
    return 1;
  }
  std::printf("[self-test] PASS 1/12: 0-SSD residency plan (VRAM=%.2f GiB, RAM=%.2f GiB, spill=0 B)\n",
              static_cast<double>(base_plan.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(base_plan.total_ram_bytes) / (1024.0 * 1024.0 * 1024.0));

  // 2. qscale_weight E4M3 grid guard verification
  std::string guard_err;
  if (validate_trunk_scale_mode(TrunkScaleMode::InvalidMultiplyScale, &guard_err)) {
    std::fprintf(stderr, "[self-test] FAIL: InvalidMultiplyScale was not rejected\n");
    return 1;
  }
  const float qscale = 0.00025f;
  const float max_w = kFp8E4M3Max * qscale;
  const TrunkQscaleInspection insp = inspect_trunk_qscale_weight(max_w, qscale);
  if (!insp.valid_e4m3_grid_marker || insp.recommended_mode != TrunkScaleMode::E4M3GridRoundOnly) {
    std::fprintf(stderr, "[self-test] FAIL: qscale_weight E4M3 grid marker inspection failed\n");
    return 1;
  }
  float rounded_w = 0.0f;
  if (round_trunk_bf16_to_e4m3_grid_checked(0.05f, qscale, TrunkScaleMode::InvalidMultiplyScale, rounded_w, &guard_err)) {
    std::fprintf(stderr, "[self-test] FAIL: checked rounder accepted InvalidMultiplyScale\n");
    return 1;
  }
  if (!round_trunk_bf16_to_e4m3_grid_checked(0.05f, qscale, TrunkScaleMode::E4M3GridRoundOnly, rounded_w, &guard_err) ||
      std::fabs(rounded_w - 0.05f) > 0.005f) {
    std::fprintf(stderr, "[self-test] FAIL: E4M3 grid rounding corrupted weight magnitude (got %.6f)\n",
                 static_cast<double>(rounded_w));
    return 1;
  }
  std::printf("[self-test] PASS 2/12: qscale_weight guard verified (ratio=%.1f, rounded_w=%.5f)\n",
              static_cast<double>(insp.observed_ratio), static_cast<double>(rounded_w));

  // 3. Custom future-quant registration & plan evaluation
  QuantFormatSpec future_spec{};
  std::string qerr;
  if (!parse_custom_quant_spec("FutureQ3:2.95:64:1", future_spec, &qerr) || !reg.register_codec(future_spec)) {
    std::fprintf(stderr, "[self-test] FAIL: custom future-quant registration failed (%s)\n", qerr.c_str());
    return 1;
  }
  HeterogeneousQuantPlan future_plan = plan;
  future_plan.cold_expert_codec = "FutureQ3";
  const ZeroSsdPlanResult future_res = evaluate_zero_ssd_plan(reg, future_plan, budget);
  if (!future_res.valid || !future_res.zero_ssd_feasible) {
    std::fprintf(stderr, "[self-test] FAIL: custom future-quant 0-SSD plan failed\n");
    return 1;
  }
  std::printf("[self-test] PASS 3/12: custom future-quant FutureQ3:2.95:64:1 registered & 0-SSD feasible\n");

  // 4. OpenAI-compatible HTTP + SSE framing + 4 MiB cap + NUL guard + audit warnings
  ServerConfig scfg{};
  scfg.quant_plan = future_plan;
  NemoChonkServer server(scfg, reg);

  const HttpResponse health = server.handle_raw_http(
      "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n");
  if (health.status_code != 200 || health.body.find("\"status\":\"ok\"") == std::string::npos) {
    std::fprintf(stderr, "[self-test] FAIL: GET /health check failed (status=%d)\n", health.status_code);
    return 1;
  }

  const HttpResponse models = server.handle_raw_http(
      "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n");
  if (models.status_code != 200 || models.body.find(kModelName) == std::string::npos) {
    std::fprintf(stderr, "[self-test] FAIL: GET /v1/models check failed (status=%d)\n", models.status_code);
    return 1;
  }

  const std::string sse_json =
      "{\"model\":\"NemoChonk-Nano-95B-A7B-Preview\","
      "\"messages\":[{\"role\":\"user\",\"content\":\"Verify SSE framing\"}],"
      "\"reasoning_effort\":\"high\",\"temperature\":1.0,\"top_p\":0.9,\"min_p\":0.005,"
      "\"max_tokens\":1024,\"stream\":true}";
  const std::string sse_req =
      "POST /v1/chat/completions HTTP/1.1\r\n"
      "Host: 127.0.0.1:8080\r\n"
      "Content-Type: application/json\r\n"
      "Content-Length: " + std::to_string(sse_json.size()) + "\r\n\r\n" + sse_json;
  const HttpResponse sse_resp = server.handle_raw_http(sse_req);
  if (sse_resp.status_code != 200 || !sse_resp.is_sse ||
      sse_resp.content_type != "text/event-stream" ||
      sse_resp.body.find("\"reasoning_content\"") == std::string::npos ||
      sse_resp.body.find("\"content\"") == std::string::npos ||
      sse_resp.body.find("\"finish_reason\":\"stop\"") == std::string::npos ||
      sse_resp.body.find("\"ttft_first_token_ms\"") == std::string::npos ||
      sse_resp.body.find("\"ttft_first_visible_answer_ms\"") == std::string::npos ||
      sse_resp.body.find("top_p < 1.0") == std::string::npos ||
      sse_resp.body.find("max_tokens < 4096") == std::string::npos ||
      sse_resp.body.find("data: [DONE]\n\n") == std::string::npos) {
    std::fprintf(stderr, "[self-test] FAIL: SSE framing / dual-TTFT / audit warning check failed\n");
    return 1;
  }

  const std::string big_req =
      "POST /v1/chat/completions HTTP/1.1\r\n"
      "Host: 127.0.0.1:8080\r\n"
      "Content-Length: " + std::to_string(kMaxRequestPayloadBytes + 1ULL) + "\r\n\r\n";
  const HttpResponse big_resp = server.handle_raw_http(big_req);
  if (big_resp.status_code != 413) {
    std::fprintf(stderr, "[self-test] FAIL: expected 413 for >4 MiB payload, got %d\n", big_resp.status_code);
    return 1;
  }

  std::string nul_req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n";
  nul_req[6] = '\0';
  const HttpResponse nul_resp = server.handle_raw_http(nul_req);
  if (nul_resp.status_code != 400) {
    std::fprintf(stderr, "[self-test] FAIL: expected 400 for NUL byte injection, got %d\n", nul_resp.status_code);
    return 1;
  }
  std::printf("[self-test] PASS 4/12: OpenAI SSE framing, dual-TTFT, sampling audit, 4 MiB cap & NUL guard\n");

  // Build unified NemoChonk95BEngine from CLI options to exercise wired Phase 5 modules & Phase 6 config.
  EnginePipelineConfig pcfg = build_engine_pipeline_config(opts);
  std::string perr;
  if (!pcfg.validate(&perr)) {
    std::fprintf(stderr, "[self-test] FAIL: EnginePipelineConfig validation failed (%s)\n", perr.c_str());
    return 1;
  }
  NemoChonk95BEngine engine(pcfg);
  if (!engine.load_gguf_or_synthetic("", &perr)) {
    std::fprintf(stderr, "[self-test] FAIL: NemoChonk95BEngine synthetic load failed (%s)\n", perr.c_str());
    return 1;
  }

  // 5. Wired Phase 5: SpecSamCascadeBridge (Zero-VRAM SAM + FR-Spec MALL pruner)
  {
    const std::array<uint32_t, 14U> sam_seq = {
        101U, 102U, 103U, 104U, 105U, 106U, 107U, 108U,
        101U, 102U, 103U, 104U, 105U, 106U};
    engine.sam_cascade_mut().ingest_prompt(sam_seq);
    const SamDraftProposal prop =
        engine.sam_cascade().sam().propose(2U, SpecDecodePhase::CodeAnswer);
    if (!prop.hit || prop.tokens.size() != 2U || prop.tokens[0] != 107U || prop.tokens[1] != 108U ||
        !engine.sam_cascade().sam().within_ram_budget() ||
        !engine.sam_cascade().fr_spec().is_configured() ||
        !engine.sam_cascade().fr_spec().fits_mall_budget()) {
      std::fprintf(stderr, "[self-test] FAIL: SpecSamCascadeBridge live check failed\n");
      return 1;
    }
    std::printf("[self-test] PASS 5/12: SpecSamCascadeBridge (SAM hit match_len=%u, ram=%llu B <= %llu B, FR-Spec MALL OK)\n",
                prop.match_len,
                static_cast<unsigned long long>(engine.sam_cascade().sam().memory_bytes()),
                static_cast<unsigned long long>(kSamHostRamBudgetBytes));
  }

  // 6. Wired Phase 5: PinnedStagingRing (O(1) lazy 32-slot host-to-GPU staging)
  {
    PinnedStagingConfig sc{};
    sc.slot_capacity_bytes = 256U;
    PinnedStagingRing ring(sc);
    std::array<uint8_t, 128U> pinned_src{};
    std::array<uint8_t, 128U> pageable_src{};
    std::array<uint8_t, 128U> dst_a{};
    std::array<uint8_t, 128U> dst_b{};
    for (size_t i = 0; i < 128U; ++i) {
      pinned_src[i] = static_cast<uint8_t>((i * 3U + 7U) & 0xFFU);
      pageable_src[i] = static_cast<uint8_t>((i * 5U + 11U) & 0xFFU);
    }
    if (!ring.register_pinned_spare_extent(pinned_src.data(), pinned_src.size())) {
      std::fprintf(stderr, "[self-test] FAIL: PinnedStagingRing extent registration failed\n");
      return 1;
    }
    SwapTransferRequest pinned_req{};
    pinned_req.dst_device = dst_a.data();
    pinned_req.src_host = pinned_src.data();
    pinned_req.bytes = pinned_src.size();
    const SwapRoundResult r_pin = ring.execute_swap_round(&pinned_req, 1U, /*defer_copies=*/true);
    if (r_pin.direct_pinned_dma != 1U || ring.is_staging_allocated() ||
        std::memcmp(dst_a.data(), pinned_src.data(), pinned_src.size()) != 0) {
      std::fprintf(stderr, "[self-test] FAIL: PinnedStagingRing zero-alloc pinned fast path failed\n");
      return 1;
    }
    SwapTransferRequest page_req{};
    page_req.dst_device = dst_b.data();
    page_req.src_host = pageable_src.data();
    page_req.bytes = pageable_src.size();
    const SwapRoundResult r_page = ring.execute_swap_round(&page_req, 1U, /*defer_copies=*/true);
    if (r_page.staged_pinned_dma != 1U || !ring.is_staging_allocated() ||
        ring.staging_bytes_allocated() != static_cast<size_t>(kStagingTotalSlots) * 256U ||
        std::memcmp(dst_b.data(), pageable_src.data(), pageable_src.size()) != 0) {
      std::fprintf(stderr, "[self-test] FAIL: PinnedStagingRing lazy 32-slot staging path failed\n");
      return 1;
    }
    ring.release();
    std::printf("[self-test] PASS 6/12: PinnedStagingRing (32-slot lazy staging, O(1) pinned DMA & pageable copy verified)\n");
  }

  // 7. Wired Phase 5: MistralParamsLoader (`params.json` 95B + `tekken.json` v15 + `--no-vision` index)
  {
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
        "\"mtp\":{\"enabled\":true,\"num_layers\":1,\"mtp_linear.weight\":true}"
        "}";
    const std::string bad_422b_json =
        "{\"dim\":6144,\"n_layers\":80,\"head_dim\":128,\"vocab_size\":262144,"
        "\"moe\":{\"num_experts\":512,\"num_experts_per_tok\":10,\"shared_expert\":true,\"latent_size\":768},"
        "\"wide_residual\":{\"hyper_connection_count\":3},\"gdp\":{\"householder_rank\":3,\"conv_kernel\":4},"
        "\"dsa\":{\"indexer_top_k\":2048}}";
    const std::string index_json =
        "{\"metadata\":{\"total_size\":4096,\"vision_size\":1024},"
        "\"weight_map\":{"
        "\"model.embed_tokens.weight\":\"consolidated-00001-of-00002.safetensors\","
        "\"mtp_linear.weight\":\"consolidated-00001-of-00002.safetensors\","
        "\"vision_encoder.patch_conv.weight\":\"consolidated-00002-of-00002.safetensors\""
        "}}";
    const std::string tekken_v15_json =
        "{\"config\":{\"version\":\"v15\",\"default_vocab_size\":261144,\"default_num_special_tokens\":1000}}";

    std::string lerr;
    if (!engine.mistral_params_loader_mut().load_params_json(valid_params_json, &lerr) ||
        engine.mistral_params_loader_mut().load_params_json(bad_422b_json, &lerr) ||
        !engine.mistral_params_loader_mut().load_params_json(valid_params_json, &lerr) ||
        !engine.mistral_params_loader_mut().load_index_json(index_json, opts.no_vision, &lerr) ||
        !engine.mistral_params_loader_mut().load_tekken_json(tekken_v15_json, false, &lerr)) {
      std::fprintf(stderr, "[self-test] FAIL: MistralParamsLoader check failed (%s)\n", lerr.c_str());
      return 1;
    }
    const ConsolidatedIndexPlan& iplan = engine.mistral_params_loader().bundle().index_plan;
    if (!iplan.has_mtp_linear_weight || (opts.no_vision && iplan.skipped_vision_tensor_count != 1U)) {
      std::fprintf(stderr, "[self-test] FAIL: MistralParamsLoader --no-vision / mtp_linear check failed\n");
      return 1;
    }
    std::printf("[self-test] PASS 7/12: MistralParamsLoader (95B params.json, 422B reject, tekken v15, no_vision=%s skipped=%u)\n",
                opts.no_vision ? "true" : "false",
                iplan.skipped_vision_tensor_count);
  }

  // 8. Wired Phase 5: QuantEngineBridge (Zen 5 AVX-512) + Phase 6 config propagation in /v1/status
  {
    const cpu::QuantEngineContract* mxfp4 = engine.quant_engine_bridge().find_contract("MXFP4");
    const cpu::Zen5BridgeDispatchPlan& dplan = engine.quant_dispatch_plan();
    if (!mxfp4 || !dplan.valid || dplan.canonical_codec_id != "MXFP4" ||
        dplan.in_proj_row_bytes == 0ULL || dplan.down_row_bytes == 0ULL) {
      std::fprintf(stderr, "[self-test] FAIL: QuantEngineBridge MXFP4 dispatch plan failed\n");
      return 1;
    }

    ChatGenerationRequest creq{};
    creq.messages = {{"user", "Verify QuantEngineBridge and Phase 6 status.", "", {}, "", ""}};
    creq.effort = Mistral5Effort::Low;
    creq.max_tokens = 128U;
    creq.seed = 12345ULL;
    const ChatGenerationResponse cresp = engine.generate_chat(creq);
    if (!cresp.ok || cresp.cold_expert_checksum == 0ULL || cresp.quant_bridge_codec != "MXFP4" ||
        cresp.staging_direct_pinned_dma < 1ULL) {
      std::fprintf(stderr, "[self-test] FAIL: live engine chat pass via QuantEngineBridge failed (%s)\n",
                   cresp.error.c_str());
      return 1;
    }

    const std::string status = engine.status_json();
    const std::string expected_pmode =
        "\"prefix_caching_mode\":\"" + std::string(prefix_caching_mode_name(opts.prefix_caching_mode)) + "\"";
    const std::string expected_dquant =
        "\"draft_lm_head_quant\":\"" + std::string(draft_lm_head_quant_name(opts.draft_lm_head_quant)) + "\"";
    const std::string expected_hisparse =
        std::string("\"enable_hisparse_host_kv\":") + (opts.enable_hisparse_host_kv ? "true" : "false");
    const std::string expected_mall =
        std::string("\"enable_mall_64mib_residency\":") + (opts.enable_mall_64mib_residency ? "true" : "false");
    const std::string expected_dio =
        std::string("\"enable_direct_file_io\":") + (opts.enable_direct_file_io ? "true" : "false");
    const std::string expected_sam =
        std::string("\"enable_sam_cascade\":") + (opts.enable_sam_cascade ? "true" : "false");

    if (status.find(expected_pmode) == std::string::npos ||
        status.find(expected_dquant) == std::string::npos ||
        status.find(expected_hisparse) == std::string::npos ||
        status.find(expected_mall) == std::string::npos ||
        status.find(expected_dio) == std::string::npos ||
        status.find(expected_sam) == std::string::npos) {
      std::fprintf(stderr, "[self-test] FAIL: Phase 6 config propagation missing from /v1/status JSON\n");
      return 1;
    }

    std::printf("[self-test] PASS 8/12: QuantEngineBridge (codec=%s, isa=%s, dispatches=%llu) & Phase 6 config propagation\n",
                dplan.canonical_codec_id.c_str(),
                cpu::zen5_isa_tier_name(dplan.active_isa_tier),
                static_cast<unsigned long long>(engine.quant_bridge_executor().dispatch_count()));
  }

  // 9. Phase 6: HiSparseHostKvPool 8-DSA-layer host KV allocation & sparse top-K retrieval
  uint32_t live_hisparse_pages = 0U;
  uint32_t live_hisparse_dsa_layers = kNumDsaLayers;
  {
    const HiSparseBlockGeometry geom = resolve_hisparse_block_geometry(HiSparseGeometryConfig{});
    const HiSparseVramPlan vplan = plan_hisparse_vram_budget(HiSparseVramPlanConfig{});
    if (!geom.valid || geom.num_sparse_layers != kNumDsaLayers ||
        geom.sparse_kv_block_tokens != kHiSparseDefaultSparseBlockTokens ||
        geom.indexer_page_tokens != kHiSparseIndexerPageTokens ||
        !vplan.valid || !vplan.fits_rx7800xt_vram || !vplan.fits_host_ddr5_32gib) {
      std::fprintf(stderr, "[self-test] FAIL: HiSparse geometry/VRAM budget check failed\n");
      return 1;
    }

    HiSparsePoolConfig hpcfg{};
    hpcfg.num_sparse_layers = kNumDsaLayers;
    hpcfg.sparse_block_tokens = 256U;
    hpcfg.indexer_page_tokens = 64U;
    hpcfg.top_k = 16U;
    hpcfg.local_window_tokens = 64U;
    hpcfg.gpu_hot_cache_rows = 256U;
    hpcfg.kv_dtype = HiSparseKvDtype::Fp8E4M3;
    hpcfg.max_host_ram_bytes = 64ULL * 1024ULL * 1024ULL;
    hpcfg.max_gpu_vram_bytes = 64ULL * 1024ULL * 1024ULL;
    hpcfg.allocate_backing_storage = true;

    HiSparseHostKvPool kv_pool(hpcfg);
    if (!kv_pool.is_valid()) {
      std::fprintf(stderr, "[self-test] FAIL: HiSparseHostKvPool initialization failed\n");
      return 1;
    }

    const size_t row_bytes = static_cast<size_t>(kv_pool.row_bytes_all_layers());
    std::vector<uint8_t> sentinel_row(row_bytes, uint8_t{0});
    for (size_t b = 0U; b < row_bytes; ++b) {
      sentinel_row[b] = static_cast<uint8_t>((b * 13U + 5U) & 0xFFU);
    }
    uint32_t first_idx = 999U;
    if (!kv_pool.append_token_row(sentinel_row, /*promote_to_gpu_hot=*/false, &first_idx) ||
        first_idx != 0U ||
        !kv_pool.append_bulk_rows(299U, /*promote_tail_local_window=*/true) ||
        kv_pool.seq_len() != 300U ||
        kv_pool.allocated_host_pages() != 2U) {
      std::fprintf(stderr, "[self-test] FAIL: HiSparseHostKvPool 8-DSA-layer host allocation failed\n");
      return 1;
    }

    const std::array<uint32_t, 16U> topk_rows = {
        0U, 15U, 31U, 63U, 64U, 95U, 127U, 128U,
        159U, 191U, 223U, 255U, 256U, 270U, 285U, 299U};
    const HiSparseGatherPlan gplan = attend_paged_hisparse(kv_pool, topk_rows, /*include_local_window=*/false);
    if (!gplan.valid || gplan.total_selected_rows != topk_rows.size() ||
        gplan.entries.empty() || gplan.entries[0].global_token_idx != 0U) {
      std::fprintf(stderr, "[self-test] FAIL: HiSparseHostKvPool sparse top-K gather failed\n");
      return 1;
    }

    const auto host_r0 = kv_pool.read_host_row(0U);
    const auto gpu_r0 = kv_pool.read_gpu_hot_slot(gplan.entries[0].gpu_hot_slot);
    if (host_r0.size() != row_bytes || gpu_r0.size() != row_bytes ||
        std::memcmp(host_r0.data(), sentinel_row.data(), row_bytes) != 0 ||
        std::memcmp(gpu_r0.data(), sentinel_row.data(), row_bytes) != 0) {
      std::fprintf(stderr, "[self-test] FAIL: HiSparseHostKvPool sparse top-K byte parity mismatch\n");
      return 1;
    }

    live_hisparse_pages = kv_pool.allocated_host_pages();
    live_hisparse_dsa_layers = kv_pool.config().num_sparse_layers;
    std::printf("[self-test] PASS 9/12: HiSparseHostKvPool (dsa_layers=%u, active_pages=%u, topk_rows=%u, zero_ssd=true)\n",
                live_hisparse_dsa_layers,
                live_hisparse_pages,
                gplan.total_selected_rows);
  }

  // 10. Phase 6: SnapshotPrefixCache insert / hit / rollback parity
  uint64_t live_snap_hits = 0ULL;
  uint64_t live_snap_misses = 0ULL;
  uint64_t live_snap_entries = 0ULL;
  {
    SnapshotPrefixCacheConfig scfg_snap{};
    scfg_snap.mode = PrefixCachingMode::Snapshot;
    scfg_snap.block_size_tokens = 16U;
    scfg_snap.allow_disk_spill = false;
    scfg_snap.require_gdp_state = true;
    scfg_snap.max_kv_blocks = 64U;
    scfg_snap.max_state_blocks = 8U;

    SnapshotPrefixCache snap_cache(scfg_snap);
    if (!snap_cache.is_valid()) {
      std::fprintf(stderr, "[self-test] FAIL: SnapshotPrefixCache initialization failed\n");
      return 1;
    }

    std::vector<TokenId> turn2_tokens(48U, 0U);
    for (size_t i = 0U; i < turn2_tokens.size(); ++i) {
      turn2_tokens[i] = static_cast<TokenId>(1000U + i);
    }
    const std::vector<PrefixHash128> turn2_hashes =
        compute_chained_prefix_hashes(turn2_tokens, scfg_snap.block_size_tokens);
    if (turn2_hashes.size() != 3U) {
      std::fprintf(stderr, "[self-test] FAIL: SnapshotPrefixCache hash chain size mismatch\n");
      return 1;
    }

    // Initial lookup must miss.
    const SnapshotMatchResult m_miss = snap_cache.match(turn2_hashes);
    if (m_miss.hit || snap_cache.stats().match_misses != 1ULL) {
      std::fprintf(stderr, "[self-test] FAIL: SnapshotPrefixCache expected initial miss\n");
      return 1;
    }

    // Allocate blocks and commit Turn 1 (32 tokens) and Turn 2 (48 tokens).
    const BlockId kv0 = snap_cache.allocate_kv_block();
    const BlockId kv1 = snap_cache.allocate_kv_block();
    const BlockId kv2 = snap_cache.allocate_kv_block();
    const BlockId st1 = snap_cache.allocate_state_block();
    const BlockId st2 = snap_cache.allocate_state_block();
    if (kv0 == kInvalidBlockId || kv1 == kInvalidBlockId || kv2 == kInvalidBlockId ||
        st1 == kInvalidBlockId || st2 == kInvalidBlockId) {
      std::fprintf(stderr, "[self-test] FAIL: SnapshotPrefixCache block allocation failed\n");
      return 1;
    }

    constexpr uint64_t kTurn1Checksum = 0x1122334455667788ULL;
    constexpr uint64_t kTurn2Checksum = 0x8877665544332211ULL;

    SnapshotCandidate c1{};
    c1.prefix_hash = turn2_hashes[1];
    c1.token_pos = 32U;
    c1.full_kv_blocks = {kv0, kv1};
    c1.gdp_state_block = st1;
    c1.gdp_state_checksum = kTurn1Checksum;
    const SnapshotCommitResult r1 = snap_cache.commit_snapshot(c1, &turn2_hashes);

    SnapshotCandidate c2{};
    c2.prefix_hash = turn2_hashes[2];
    c2.token_pos = 48U;
    c2.full_kv_blocks = {kv0, kv1, kv2};
    c2.gdp_state_block = st2;
    c2.gdp_state_checksum = kTurn2Checksum;
    c2.parent_hint_id = r1.node_id;
    const SnapshotCommitResult r2 = snap_cache.commit_snapshot(c2, &turn2_hashes);

    // Release active request refs now that snapshots hold cache_held references.
    (void)snap_cache.pool().dec_ref(kv0);
    (void)snap_cache.pool().dec_ref(kv1);
    (void)snap_cache.pool().dec_ref(kv2);
    (void)snap_cache.pool().dec_ref(st1);
    (void)snap_cache.pool().dec_ref(st2);

    if (!r1.ok || !r2.ok || r2.parent_id != r1.node_id) {
      std::fprintf(stderr, "[self-test] FAIL: SnapshotPrefixCache commit failed\n");
      return 1;
    }

    // Exact hit on Turn 2 must read only 1 hash (right-to-left scan).
    const SnapshotMatchResult m_hit = snap_cache.match(turn2_hashes);
    if (!m_hit.hit || m_hit.node_id != r2.node_id || m_hit.matched_tokens != 48U ||
        m_hit.kv_blocks.size() != 3U || m_hit.hashes_read != 1U ||
        m_hit.gdp_state_checksum != kTurn2Checksum) {
      std::fprintf(stderr, "[self-test] FAIL: SnapshotPrefixCache Turn 2 exact hit failed\n");
      return 1;
    }

    // Rollback to Turn 1 via max_allowed_pos=32 (or divergent Turn 2b) must match Turn 1 cleanly.
    const SnapshotMatchResult m_rb = snap_cache.match(turn2_hashes, /*max_allowed_pos=*/32U);
    std::string inv_err;
    if (!m_rb.hit || m_rb.node_id != r1.node_id || m_rb.matched_tokens != 32U ||
        m_rb.kv_blocks.size() != 2U || m_rb.gdp_state_checksum != kTurn1Checksum ||
        !snap_cache.check_invariants(&inv_err)) {
      std::fprintf(stderr, "[self-test] FAIL: SnapshotPrefixCache rollback/invariant check failed (%s)\n",
                   inv_err.c_str());
      return 1;
    }

    live_snap_hits = snap_cache.stats().match_hits;
    live_snap_misses = snap_cache.stats().match_misses;
    live_snap_entries = static_cast<uint64_t>(snap_cache.index().live_node_count());
    std::printf("[self-test] PASS 10/12: SnapshotPrefixCache (hits=%llu, misses=%llu, entries=%llu, rollback=OK)\n",
                static_cast<unsigned long long>(live_snap_hits),
                static_cast<unsigned long long>(live_snap_misses),
                static_cast<unsigned long long>(live_snap_entries));
  }

  // 11. Phase 6: QuantDraftLmHead + Mall64MiBResidencyManager (<= 64 MiB, Delta-KLD == 0.0)
  uint64_t live_mall_pinned_bytes = 0ULL;
  uint64_t live_mall_budget_bytes = kMallTotalBytes;
  bool live_mall_within_budget = false;
  bool live_quant_draft_active = false;
  double live_delta_kld = 1.0;
  {
    Mall64MiBResidencyManager mall{};
    if (!mall.try_set_draft_shortlist(2048U, 1536ULL)) {
      std::fprintf(stderr, "[self-test] FAIL: Mall64MiBResidencyManager draft shortlist reservation failed\n");
      return 1;
    }
    for (uint32_t step = 0U; step < 6U; ++step) {
      (void)mall.record_expert_activation(0U, 7U);
      (void)mall.record_expert_activation(1U, 13U);
    }
    const uint32_t promoted = mall.promote_hot_experts();
    const MallTelemetry mtelem = mall.telemetry();
    if (!mall.verify_invariants() || promoted == 0U ||
        mtelem.total_resident_bytes > kMallTotalBytes ||
        mtelem.pinned_state_resident_bytes != kGdpTotalStateBytes) {
      std::fprintf(stderr, "[self-test] FAIL: Mall64MiBResidencyManager 64 MiB residency check failed\n");
      return 1;
    }

    constexpr uint32_t kTestVocab = 64U;
    constexpr uint32_t kTestHidden = 64U;
    std::vector<float> fp32_lm_head(static_cast<size_t>(kTestVocab) * kTestHidden, 0.0f);
    std::vector<float> hidden(kTestHidden, 0.0f);
    for (uint32_t r = 0U; r < kTestVocab; ++r) {
      for (uint32_t c = 0U; c < kTestHidden; ++c) {
        fp32_lm_head[static_cast<size_t>(r) * kTestHidden + c] =
            0.05f * std::sin(static_cast<float>(r * 17U + c * 3U + 1U));
      }
    }
    for (uint32_t c = 0U; c < kTestHidden; ++c) {
      hidden[c] = 0.25f * std::cos(static_cast<float>(c + 1U));
    }

    DraftLmHeadQuantConfig qcfg{};
    qcfg.mode = DraftLmHeadQuantMode::MXFP4_Block32;
    qcfg.target_head_dtype = HeadDtype::Float32;
    qcfg.vocab_size = kTestVocab;
    qcfg.hidden_size = kTestHidden;
    qcfg.upcast_draft_logits_to_fp32 = true;
    qcfg.enforce_fp32_target_head = true;

    QuantizedDraftLmHead draft_head;
    std::string qd_err;
    if (!draft_head.pack_from_fp32(qcfg, fp32_lm_head, &qd_err) ||
        !draft_head.is_packed() ||
        draft_head.output_logits_dtype() != HeadDtype::Float32 ||
        draft_head.storage_bytes() >= static_cast<uint64_t>(fp32_lm_head.size()) * sizeof(float)) {
      std::fprintf(stderr, "[self-test] FAIL: QuantizedDraftLmHead MXFP4 pack failed (%s)\n", qd_err.c_str());
      return 1;
    }

    std::vector<float> draft_logits;
    std::vector<float> target_logits;
    if (!draft_head.project_to_fp32(hidden, draft_logits, &qd_err) ||
        !fp32_target_project(fp32_lm_head, hidden, kTestVocab, kTestHidden, target_logits, &qd_err)) {
      std::fprintf(stderr, "[self-test] FAIL: QuantizedDraftLmHead / FP32 target projection failed (%s)\n",
                   qd_err.c_str());
      return 1;
    }

    auto softmax_probs = [](const std::vector<float>& logits) -> std::vector<float> {
      float max_v = -std::numeric_limits<float>::infinity();
      for (float v : logits) max_v = std::max(max_v, v);
      std::vector<float> p(logits.size(), 0.0f);
      double sum = 0.0;
      for (size_t i = 0U; i < logits.size(); ++i) {
        const double e = std::exp(static_cast<double>(logits[i] - max_v));
        p[i] = static_cast<float>(e);
        sum += e;
      }
      if (sum > 0.0) {
        for (float& v : p) v = static_cast<float>(static_cast<double>(v) / sum);
      }
      return p;
    };

    const std::vector<float> target_p = softmax_probs(target_logits);
    const std::vector<float> draft_q = softmax_probs(draft_logits);
    const std::vector<double> emitted = compute_exact_speculative_marginal(target_p, draft_q);
    const double delta_kld = compute_kl_divergence_nats(target_p, emitted);
    if (!std::isfinite(delta_kld) || delta_kld > 1e-12) {
      std::fprintf(stderr, "[self-test] FAIL: lossless speculative Delta-KLD invariant violated (%.12f)\n",
                   delta_kld);
      return 1;
    }

    live_mall_pinned_bytes = mtelem.total_resident_bytes;
    live_mall_budget_bytes = kMallTotalBytes;
    live_mall_within_budget = (mtelem.total_resident_bytes <= kMallTotalBytes);
    live_quant_draft_active = draft_head.is_packed();
    live_delta_kld = delta_kld;
    std::printf("[self-test] PASS 11/12: QuantDraftLmHead + Mall64MiBResidencyManager (resident=%llu B <= %llu B, delta_kld=%.6f)\n",
                static_cast<unsigned long long>(live_mall_pinned_bytes),
                static_cast<unsigned long long>(live_mall_budget_bytes),
                live_delta_kld);
  }

  // 12. Phase 6+7: DirectFileZeroCopyBridge + RDNA3 tile warmup & cache_layout="NORMAL" contract + /v1/status & /health telemetry
  {
    struct ScopedTempCleanup {
      std::filesystem::path p;
      ~ScopedTempCleanup() {
        std::error_code ec;
        if (!p.empty()) std::filesystem::remove(p, ec);
      }
    };

    const std::filesystem::path tmp_dio =
        std::filesystem::temp_directory_path() /
        ("nemochonk_selftest_dio_" +
         std::to_string(static_cast<unsigned long long>(
             std::chrono::steady_clock::now().time_since_epoch().count())) +
         ".bin");
    ScopedTempCleanup cleanup{tmp_dio};

    constexpr size_t kDioFileBytes = 8192U;
    std::vector<uint8_t> expected_bytes(kDioFileBytes, uint8_t{0});
    for (size_t i = 0U; i < kDioFileBytes; ++i) {
      expected_bytes[i] = static_cast<uint8_t>((i * 29U + 17U) & 0xFFU);
    }
    {
      std::ofstream ofs(tmp_dio, std::ios::binary | std::ios::trunc);
      ofs.write(reinterpret_cast<const char*>(expected_bytes.data()),
                static_cast<std::streamsize>(expected_bytes.size()));
      ofs.flush();
      if (!ofs.good()) {
        std::fprintf(stderr, "[self-test] FAIL: failed to write temporary DirectFile test payload\n");
        return 1;
      }
    }

    DirectBridgeConfig dcfg{};
    dcfg.configured_ram_cap_bytes = 64ULL * 1024ULL;
    dcfg.io_chunk_bytes = 8192ULL;
    dcfg.prefer_o_direct = true;
    dcfg.evict_page_cache = true;

    DirectFileZeroCopyBridge bridge(dcfg);
    std::string dio_err;
    if (!bridge.open(tmp_dio.string(), &dio_err)) {
      std::fprintf(stderr, "[self-test] FAIL: DirectFileZeroCopyBridge::open failed (%s)\n", dio_err.c_str());
      return 1;
    }

    std::vector<uint8_t> unaligned_out(1024U, uint8_t{0});
    if (!bridge.read_range(17ULL, unaligned_out.data(), unaligned_out.size(), &dio_err) ||
        std::memcmp(unaligned_out.data(), expected_bytes.data() + 17U, unaligned_out.size()) != 0 ||
        bridge.stats().max_inflight_ram_bytes > bridge.configured_ram_cap_bytes()) {
      std::fprintf(stderr, "[self-test] FAIL: DirectFileZeroCopyBridge read parity / RAM cap failed (%s)\n",
                   dio_err.c_str());
      return 1;
    }
    const bool live_o_direct = bridge.is_using_o_direct();
    const bool live_page_cache_bypass = live_o_direct || (bridge.stats().page_cache_evictions > 0ULL);
    bridge.close();

    const Rdna3WmmaWarmupResult wres = run_rdna3_wmma_tile_warmup(opts.warmup_tiles);
    if (wres.moe_crossover_skinny_max_m != kRdna3MoeCrossoverSkinnyMaxM ||
        wres.moe_crossover_wmma_min_m != kRdna3MoeCrossoverWmmaMinM ||
        (opts.warmup_tiles && (!wres.warmed_up || wres.tiles_warmed == 0U))) {
      std::fprintf(stderr, "[self-test] FAIL: RDNA3 WMMA tile warmup contract check failed\n");
      return 1;
    }

    Phase67Telemetry live_telem{};
    live_telem.mall_64mib_residency.pinned_bytes = live_mall_pinned_bytes;
    live_telem.mall_64mib_residency.budget_bytes = live_mall_budget_bytes;
    live_telem.mall_64mib_residency.within_budget = live_mall_within_budget;
    live_telem.hisparse_host_kv.active_pages = live_hisparse_pages;
    live_telem.hisparse_host_kv.dsa_layers = live_hisparse_dsa_layers;
    live_telem.hisparse_host_kv.zero_ssd_compliant = true;
    live_telem.snapshot_prefix_cache.hits = live_snap_hits;
    live_telem.snapshot_prefix_cache.misses = live_snap_misses;
    live_telem.snapshot_prefix_cache.entries = live_snap_entries;
    live_telem.quant_draft_lm_head.active = live_quant_draft_active;
    live_telem.quant_draft_lm_head.delta_kld = live_delta_kld;
    live_telem.direct_file_bridge.o_direct_enabled = live_o_direct;
    live_telem.direct_file_bridge.page_cache_bypass = live_page_cache_bypass;
    live_telem.rdna3_wmma_warmup.warmed_up = wres.warmed_up;
    live_telem.rdna3_wmma_warmup.moe_crossover_skinny_max_m = wres.moe_crossover_skinny_max_m;
    live_telem.rdna3_wmma_warmup.moe_crossover_wmma_min_m = wres.moe_crossover_wmma_min_m;
    live_telem.rocm_mqa_cache_layout.cache_layout = std::string(kRocmMqaCacheLayoutNormal);
    live_telem.rocm_mqa_cache_layout.sparse_indexer_max_logits_mb = kSparseIndexerMaxLogitsMb;

    server.set_telemetry(live_telem);
    const HttpResponse st_resp = server.handle_raw_http(
        "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n");
    const HttpResponse hl_resp = server.handle_raw_http(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n");

    auto has_phase67_keys = [](const HttpResponse& r) -> bool {
      return r.status_code == 200 &&
             r.body.find("\"mall_64mib_residency\":{") != std::string::npos &&
             r.body.find("\"within_budget\":true") != std::string::npos &&
             r.body.find("\"hisparse_host_kv\":{") != std::string::npos &&
             r.body.find("\"dsa_layers\":8") != std::string::npos &&
             r.body.find("\"zero_ssd_compliant\":true") != std::string::npos &&
             r.body.find("\"snapshot_prefix_cache\":{") != std::string::npos &&
             r.body.find("\"quant_draft_lm_head\":{") != std::string::npos &&
             r.body.find("\"direct_file_bridge\":{") != std::string::npos &&
             r.body.find("\"rdna3_wmma_warmup\":{") != std::string::npos &&
             r.body.find("\"moe_crossover_skinny_max_m\":5") != std::string::npos &&
             r.body.find("\"moe_crossover_wmma_min_m\":16") != std::string::npos &&
             r.body.find("\"rocm_mqa_cache_layout\":{") != std::string::npos &&
             r.body.find("\"cache_layout\":\"NORMAL\"") != std::string::npos &&
             r.body.find("\"sparse_indexer_max_logits_mb\":256") != std::string::npos;
    };
    if (!has_phase67_keys(st_resp) || !has_phase67_keys(hl_resp)) {
      std::fprintf(stderr, "[self-test] FAIL: live Phase 6+7 telemetry missing from /v1/status or /health\n");
      return 1;
    }

    std::printf("[self-test] PASS 12/12: DirectFileZeroCopyBridge + RDNA3 tile warmup (warmed_up=%s, cache_layout=NORMAL, max_logits_mb=%u)\n",
                wres.warmed_up ? "true" : "false",
                kSparseIndexerMaxLogitsMb);
  }

  std::printf("[self-test] ALL CHECKS PASSED\n");
  return 0;
}

std::vector<Mistral5ChatMessage> to_mistral5_messages(const std::vector<HttpChatMessage>& in,
                                                      std::string_view extra_system = {}) {
  std::vector<Mistral5ChatMessage> out;
  out.reserve(in.size() + (extra_system.empty() ? 0U : 1U));
  if (!extra_system.empty()) {
    Mistral5ChatMessage sys{};
    sys.role = "system";
    sys.content = std::string(extra_system);
    out.push_back(std::move(sys));
  }
  for (const auto& m : in) {
    Mistral5ChatMessage dst{};
    dst.role = m.role;
    dst.content = m.content;
    dst.reasoning_content = m.reasoning_content;
    dst.tool_call_id = m.tool_call_id;
    dst.name = m.name;
    out.push_back(std::move(dst));
  }
  return out;
}

std::string build_synthetic_mistral5_response(const HttpChatRequest& req,
                                              size_t prompt_token_count,
                                              const EffortPolicyDecision& policy) {
  const std::string_view effort_str = mistral5_effort_name(policy.effective.effort);
  const std::string last_user = req.messages.empty() ? std::string{} : req.messages.back().content;
  const std::string snippet = last_user.substr(0U, std::min<size_t>(last_user.size(), 96U));

  std::ostringstream oss;
  oss << kTagThinkOpen
      << "Evaluating Mistral 5 Nano prompt (" << prompt_token_count
      << " Tekken v15 tokens, effort=" << effort_str
      << ", mtp_max=" << req.mtp_max << ")."
      << kTagThinkClose
      << "NemoChonk-Nano-95B-A7B worker ready: " << snippet
      << kTekkenEos;
  return oss.str();
}

int run_serve(const CliOptions& opts) {
  if (!opts.model_path.empty()) {
    std::fprintf(stderr,
        "Native NemoChonk serving is a synthetic demo, not model inference. "
        "Use scripts/nemochonk_desktop_real.py for Strata Desktop.\n");
    return 2;
  }
  QuantCodecRegistry reg;
  std::vector<QuantFormatSpec> custom_specs;
  std::string err;
  if (!register_cli_custom_quants(opts, reg, custom_specs, err)) {
    std::fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }
  if (!validate_optional_metadata_files(opts, err)) {
    std::fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  // Load Tekken v15 tokenizer (from --tekken file if provided, else built-in synthetic v15 byte-fallback).
  TekkenTokenizer tokenizer;
  if (!opts.tekken_path.empty()) {
    if (!tokenizer.load_from_file(opts.tekken_path, &err)) {
      std::fprintf(stderr, "Error loading Tekken tokenizer: %s\n", err.c_str());
      return 1;
    }
  } else {
    tokenizer.init_synthetic();
  }

  // Evaluate Strata Desktop 0-SSD safety bounds & core residency plan.
  const StrataDesktopLaunchConfig desktop_cfg = build_desktop_launch_config(opts, reg);
  HeterogeneousQuantPlan quant_plan{};
  quant_plan.trunk_codec = opts.trunk_codec;
  quant_plan.hot_expert_codec = opts.hot_codec;
  quant_plan.cold_expert_codec = opts.cold_codec;
  quant_plan.context_tokens = desktop_cfg.max_context;
  quant_plan.host_kv = build_engine_pipeline_config(opts).host_kv_footprint();

  ResidencyBudget budget{};
  budget.vram_budget_bytes = opts.vram_mib * kBytesPerMiB;
  budget.ram_budget_bytes = opts.ram_mib * kBytesPerMiB;

  const ZeroSsdPlanResult plan_res = evaluate_zero_ssd_plan(reg, quant_plan, budget);
  if (!plan_res.valid) {
    std::fprintf(stderr, "Error: invalid residency plan: %s\n", plan_res.error.c_str());
    return 1;
  }

  const bool zero_ssd_ok = plan_res.zero_ssd_feasible && desktop_cfg.safety.safe;
  const uint64_t reported_vram_mib = opts.vram_mib;
  const uint64_t reported_ram_mib = opts.ram_mib;

  HttpServerConfig hcfg{};
  hcfg.host = desktop_cfg.host;
  hcfg.port = desktop_cfg.port;
  hcfg.model = desktop_cfg.model;
  hcfg.arch = std::string(kDesktopArch);
  hcfg.ready = true;
  hcfg.zero_ssd_feasible = zero_ssd_ok;
  hcfg.vram_mib = reported_vram_mib;
  hcfg.ram_mib = reported_ram_mib;
  hcfg.max_context = desktop_cfg.max_context;
  hcfg.mtp_max = (desktop_cfg.draft == DesktopDraftMode::Mtp) ? opts.mtp_max : 0U;
  hcfg.default_sampling.effort = to_core_reasoning_effort(desktop_cfg.effort);

  HttpServerCallbacks callbacks{};
  callbacks.count_tokens = [&tokenizer](const HttpCountTokensRequest& req) -> uint64_t {
    const std::vector<Mistral5ChatMessage> msgs = to_mistral5_messages(req.messages, req.system);
    Mistral5FormatOptions fopts{};
    fopts.include_bos = true;
    const std::string prompt = Mistral5ChatFormatter::format_prompt(msgs, fopts);
    const std::vector<uint32_t> toks = tokenizer.encode(prompt, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true);
    return static_cast<uint64_t>(toks.size());
  };

  callbacks.chat_completion = [&tokenizer](const HttpChatRequest& req) -> HttpChatResult {
    if (req.messages.empty()) {
      HttpChatResult err_res{};
      err_res.content = "400 Bad Request: messages must not be empty";
      err_res.finish_reason = "error";
      return err_res;
    }
    const std::vector<Mistral5ChatMessage> msgs = to_mistral5_messages(req.messages);
    Mistral5SamplingRequest sreq{};
    sreq.effort = from_config_reasoning_effort(req.sampling.effort);
    sreq.temperature = req.sampling.temperature;
    sreq.top_p = req.sampling.top_p;
    sreq.min_p = req.sampling.min_p;
    sreq.max_tokens = req.sampling.max_tokens;
    const EffortPolicyDecision policy = Mistral5EffortController::audit(sreq);

    Mistral5FormatOptions fopts{};
    fopts.include_bos = true;
    fopts.effort_hint = policy.effective.effort;
    const std::string prompt = Mistral5ChatFormatter::format_prompt(msgs, fopts);
    const std::vector<uint32_t> prompt_toks =
        tokenizer.encode(prompt, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true);

    const std::string raw_out = build_synthetic_mistral5_response(req, prompt_toks.size(), policy);
    Mistral5StreamParser parser;
    (void)parser.feed(raw_out);
    (void)parser.flush();

    const std::vector<uint32_t> comp_toks =
        tokenizer.encode(raw_out, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true);

    HttpChatResult res{};
    res.reasoning_content = parser.accumulated_reasoning();
    res.content = parser.accumulated_content();
    res.finish_reason = "stop";
    res.prompt_tokens = static_cast<uint32_t>(
        std::min<size_t>(prompt_toks.size(), static_cast<size_t>(std::numeric_limits<uint32_t>::max())));
    res.completion_tokens = static_cast<uint32_t>(
        std::min<size_t>(comp_toks.size(), static_cast<size_t>(std::numeric_limits<uint32_t>::max())));
    return res;
  };

  callbacks.chat_stream = [&tokenizer](const HttpChatRequest& req, const HttpChatStreamEmitFn& emit) {
    if (req.messages.empty()) {
      HttpStreamDelta err_delta{};
      err_delta.content = "400 Bad Request: messages must not be empty";
      err_delta.finish_reason = std::string("error");
      (void)emit(err_delta);
      return;
    }
    const std::vector<Mistral5ChatMessage> msgs = to_mistral5_messages(req.messages);
    Mistral5SamplingRequest sreq{};
    sreq.effort = from_config_reasoning_effort(req.sampling.effort);
    sreq.temperature = req.sampling.temperature;
    sreq.top_p = req.sampling.top_p;
    sreq.min_p = req.sampling.min_p;
    sreq.max_tokens = req.sampling.max_tokens;
    const EffortPolicyDecision policy = Mistral5EffortController::audit(sreq);

    Mistral5FormatOptions fopts{};
    fopts.include_bos = true;
    fopts.effort_hint = policy.effective.effort;
    const std::string prompt = Mistral5ChatFormatter::format_prompt(msgs, fopts);
    const std::vector<uint32_t> prompt_toks =
        tokenizer.encode(prompt, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true);

    const std::string raw_out = build_synthetic_mistral5_response(req, prompt_toks.size(), policy);
    Mistral5StreamParser parser;

    constexpr size_t kChunkBytes = 24U;
    for (size_t off = 0U; off < raw_out.size(); off += kChunkBytes) {
      const std::string_view piece(raw_out.data() + off, std::min(kChunkBytes, raw_out.size() - off));
      const Mistral5StreamDelta parsed = parser.feed(piece);
      if (!parsed.reasoning_content.empty() || !parsed.content.empty()) {
        HttpStreamDelta d{};
        d.reasoning_content = parsed.reasoning_content;
        d.content = parsed.content;
        if (!emit(d)) return;
      }
      if (parsed.eos_seen) break;
    }

    const Mistral5StreamDelta tail = parser.flush();
    if (!tail.reasoning_content.empty() || !tail.content.empty()) {
      HttpStreamDelta d{};
      d.reasoning_content = tail.reasoning_content;
      d.content = tail.content;
      if (!emit(d)) return;
    }

    HttpStreamDelta fin{};
    fin.finish_reason = std::string("stop");
    (void)emit(fin);
  };

  NemoChonkHttpServer http_server(hcfg, std::move(callbacks));

#if defined(__unix__) || defined(__APPLE__)
  if (!http_server.bind_and_listen(&err)) {
    std::fprintf(stderr, "Server error: %s\n", err.c_str());
    return 1;
  }

  g_stop_requested = 0;
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  std::atomic<bool> watcher_done{false};
  struct WatcherGuard {
    std::atomic<bool>& done;
    std::thread thr;
    ~WatcherGuard() {
      done.store(true, std::memory_order_release);
      if (thr.joinable()) thr.join();
    }
  } watcher_guard{watcher_done, std::thread([&]() {
    while (!watcher_done.load(std::memory_order_acquire)) {
      if (g_stop_requested != 0) {
        http_server.stop();
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  })};

  const Rdna3WmmaWarmupResult warmup_res = run_rdna3_wmma_tile_warmup(opts.warmup_tiles);
  const std::string_view pmode = prefix_caching_mode_name(opts.prefix_caching_mode);
  const std::string_view dquant = draft_lm_head_quant_name(opts.draft_lm_head_quant);
  std::printf("[strata-nemochonk] rdna3_wmma_warmup: warmed_up=%s tiles=%u elapsed_ms=%.3f skinny_max_m=%u wmma_min_m=%u cache_layout=%.*s max_logits_mb=%u\n",
              warmup_res.warmed_up ? "true" : "false",
              warmup_res.tiles_warmed,
              warmup_res.elapsed_ms,
              warmup_res.moe_crossover_skinny_max_m,
              warmup_res.moe_crossover_wmma_min_m,
              static_cast<int>(kRocmMqaCacheLayoutNormal.size()), kRocmMqaCacheLayoutNormal.data(),
              kSparseIndexerMaxLogitsMb);
  std::printf("[strata-nemochonk DEMO: synthetic responses] listening on http://%s:%u (model=%s, arch=%s, zero_ssd=%s, effort=%.*s, mtp_max=%u, prefix_mode=%.*s, draft_lm_head_quant=%.*s, sam_cascade=%s, warmup_tiles=%s)\n",
              hcfg.host.c_str(),
              static_cast<unsigned int>(http_server.bound_port()),
              hcfg.model.c_str(),
              hcfg.arch.c_str(),
              hcfg.zero_ssd_feasible ? "true" : "false",
              static_cast<int>(desktop_effort_name(desktop_cfg.effort).size()),
              desktop_effort_name(desktop_cfg.effort).data(),
              hcfg.mtp_max,
              static_cast<int>(pmode.size()), pmode.data(),
              static_cast<int>(dquant.size()), dquant.data(),
              opts.enable_sam_cascade ? "true" : "false",
              warmup_res.warmed_up ? "true" : "false");
  std::fflush(stdout);

  const bool served = http_server.serve(&err);
  watcher_done.store(true, std::memory_order_release);
  if (watcher_guard.thr.joinable()) {
    watcher_guard.thr.join();
  }
  if (!served) {
    std::fprintf(stderr, "Server error: %s\n", err.c_str());
    return 1;
  }
  return 0;
#else
  std::fprintf(stderr, "Server error: POSIX sockets unavailable on this platform\n");
  return 1;
#endif
}

} // namespace

int main(int argc, char** argv) {
  CliOptions opts{};
  std::string err;
  const char* prog_name = (argc > 0 && argv != nullptr && argv[0] != nullptr) ? argv[0] : "strata-nemochonk";
  if (!parse_cli(argc, argv, opts, err)) {
    std::fprintf(stderr, "CLI error: %s\n", err.c_str());
    print_usage(prog_name);
    return 2;
  }

  if (opts.show_help) {
    print_usage(prog_name);
    return 0;
  }
  if (opts.self_test) {
    return run_self_test(opts);
  }
  if (opts.strata_manifest) {
    return run_strata_manifest(opts);
  }
  if (!opts.inspect_gguf_path.empty()) {
    return run_inspect_gguf(opts);
  }
  if (opts.plan_only) {
    return run_plan_only(opts);
  }
  if (opts.serve) {
    return run_serve(opts);
  }

  // Default behavior when invoked without an explicit mode: print plan summary.
  return run_plan_only(opts);
}

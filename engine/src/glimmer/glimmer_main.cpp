#include "glimmer_chat_template.hpp"
#include "glimmer_config.hpp"
#include "glimmer_control_vector.hpp"
#include "glimmer_cpu_backend.hpp"
#include "glimmer_dflash2_speculative.hpp"
#include "glimmer_gguf_schema.hpp"
#include "glimmer_hip_graph_plan.hpp"
#include "glimmer_hybrid_kv_cache.hpp"
#include "glimmer_layer_offload_prefetch.hpp"
#include "glimmer_lora_adapter.hpp"
#include "glimmer_mckp_quant_dispatch.hpp"
#include "glimmer_memory_planner.hpp"
#include "glimmer_perception_encoder.hpp"
#include "glimmer_rx7800xt_guard.hpp"
#include "glimmer_http_server.hpp"
#include "glimmer_runtime_engine.hpp"
#include "glimmer_serve.hpp"
#include "glimmer_bench.hpp"
#include "glimmer_async_pipeline.hpp"
#include "glimmer_cascade_attention.hpp"
#include "glimmer_gpu_sampler.hpp"
#include "glimmer_trellis_dequant.hpp"
#include "glimmer_turboquant_kv.hpp"
#include "glimmer_weight_repacker.hpp"
#include "glimmer_fused_down_residual.hpp"
#include "glimmer_mtp_tree_spec.hpp"
#include "glimmer_prefix_radix_cache.hpp"
#include "glimmer_splitk_gemv_autotuner.hpp"
#include "glimmer_vocab_shortlist_lmhead.hpp"
#include "glimmer_swiglu_neuron_pruner.hpp"
#include "glimmer_chunked_prefill_scheduler.hpp"
#include "glimmer_kv_page_compactor.hpp"
#include "glimmer_q8_1_quant_fast.hpp"
#include "glimmer_rdna3_roofline_profiler.hpp"
#include "glimmer_wmma_prefill_tiler.hpp"
#include "glimmer_streaming_gguf_repacker.hpp"
#include "glimmer_flash_prefill_swa.hpp"
#include "glimmer_continuous_batch_manager.hpp"
#include "glimmer_dflash2_adaptive_tree.hpp"
#include "glimmer_gguf_quant_calibrator.hpp"
#include "glimmer_paged_attn_block_table.hpp"
#include "glimmer_batched_lora_sgmv.hpp"
#include "glimmer_json_grammar_masker.hpp"
#include "glimmer_hip_graph_bucket_cache.hpp"
#include "glimmer_gguf_streaming_bridge.hpp"
#include "glimmer_rocm10_microbench_harness.hpp"
#include "glimmer_x86_64_q8_dot_asm.hpp"
#include "glimmer_x86_64_fwht_rmsnorm_asm.hpp"
#include "glimmer_x86_64_swiglu_rope_asm.hpp"
#include "hip/glimmer_rdna3_isa_asm_gfx1101.hpp"
#include "glimmer_phase11_serving_pipeline.hpp"
#include "glimmer_phase11_asm_dispatch.hpp"
#include "glimmer_x86_64_q8_vnni_avx512.hpp"
#include "glimmer_x86_64_grammar_softmax_avx512.hpp"
#include "glimmer_x86_64_q4_f16_asm.hpp"
#include "hip/glimmer_rdna3_dpp_vopd_asm_gfx1101.hpp"
#include "glimmer_phase12_http_live_router.hpp"
#include "glimmer_phase12_avx512_dispatch.hpp"
#include "glimmer_x86_64_q3k_q6k_avx512.hpp"
#include "glimmer_x86_64_fwht128_rope_avx512.hpp"
#include "glimmer_x86_64_flash_attn_kv_avx512.hpp"
#include "glimmer_x86_64_softmax_topk_avx512.hpp"
#include "hip/glimmer_rdna3_rope_swiglu_asm_gfx1101.hpp"
#include "glimmer_phase13_asm_dispatch.hpp"
#include "glimmer_phase14_generic_asm_dispatch.hpp"
#include "hip/glimmer_rdna3_kquant_vopd_asm_gfx1101.hpp"
#include "glimmer_phase15_generic_asm_dispatch.hpp"
#include "hip/glimmer_rdna3_p15_pk_f16_kquant_asm_gfx1101.hpp"
#include "glimmer_phase16_generic_asm_dispatch.hpp"
#include "hip/glimmer_rdna3_p16_kquant_norm_asm_gfx1101.hpp"
#include "glimmer_phase17_generic_asm_dispatch.hpp"
#include "hip/glimmer_rdna3_p17_gqa16_qknorm_asm_gfx1101.hpp"
#include "glimmer_e2e_runner.hpp"
#include <csignal>

#if defined(__has_include)
#if __has_include("strata/common/http_json_core.hpp")
#include "strata/common/http_json_core.hpp"
#else
#include "../../include/strata/common/http_json_core.hpp"
#endif
#else
#include "../../include/strata/common/http_json_core.hpp"
#endif

#include "hip/glimmer_w7_hotpath_dispatch_gfx1101.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

inline constexpr std::size_t kMaxCliAdapters = 64U;

struct CliOptions {
  bool help = false;
  bool self_test = false;
  bool plan_only = false;
  double pcie_plan_gbps = 0.0;
  bool strata_manifest = false;
  bool serve = false;
  bool bench = false;
  bool bench_json = false;
  uint32_t bench_prompt = 16U;
  uint32_t bench_gen = 24U;
  uint32_t bench_repeat = 3U;
  std::string host = "127.0.0.1";
  uint16_t port = 8080U;
  std::string inspect_gguf_path;
  bool run_gpu = false;
  bool direct_answer = false;
  bool verify_gpu_cpu = false;
  std::string model_path;
  std::string prompt_text = "Explain AMD RDNA3 Wave32 in one sentence:";
  uint32_t max_tokens = 32U;
  uint32_t e2e_repeat = 1U;
  std::string gpu_target = "rx7800xt"; // rx7800xt | rx7800xt-display | rx7800xt-headless | rtx3060
  bool vision_ram_loan = false;
  strata::glimmer::mem::Residency global_kv_tier = strata::glimmer::mem::Residency::kGpuVram;
  uint64_t max_ram_kv_bytes = 0ULL;
  std::optional<strata::glimmer::GlimmerPreset> preset;
  strata::glimmer::GlimmerMode mode = strata::glimmer::GlimmerMode::kCoder;
  std::optional<std::string> quant_name;
  std::optional<uint32_t> context_len;
  std::optional<std::string> effort_str;
  std::optional<bool> dflash2;
  std::string dflash_model_path;
  std::string kv_type_k = "q8_0";
  std::string kv_type_v = "q8_0";
  bool kv_type_explicit = false;
  bool flash_attn = true;
  strata::glimmer::vision::VisionMode vision_mode =
      strata::glimmer::vision::VisionMode::kDisabled;
  bool vision_explicit = false;
  strata::glimmer::mem::Residency embd_mode = strata::glimmer::mem::Residency::kAuto;
  bool embd_explicit = false;
  std::optional<strata::glimmer::mem::EmbdQuant> embd_quant;
  bool no_mmproj_offload = false;
  std::vector<strata::glimmer::AdapterEntry> adapters;
  strata::glimmer::LayerRange cv_layer_range{};
  strata::glimmer::SamplingDefaults sampling{};
  bool kv_turbo3 = false;
  bool kv_turbo4 = false;
  bool repack_wave32 = false;
  bool gpu_sample = false;
  bool radix_cache = false;
  bool tree_spec = false;
  bool splitk_autotune = false;
  bool fused_down_norm = false;
  bool lmhead_tiled_topk = false;
  float ffn_sparse_tau = 0.0f;
  bool chunked_prefill = false;
  bool roofline = false;
  bool wmma_prefill = false;
  bool flash_prefill = false;
  bool cont_batch = false;
  bool adaptive_tree = false;
  bool mckp_calibrate = false;
  bool paged_attn = false;
  bool batched_lora = false;
  bool json_grammar = false;
  bool graph_buckets = false;
  bool microbench = false;
  bool rdna3_isa_asm = false;
  bool x86_asm = false;
  bool asm_bench = false;
  bool serve_pipeline_bench = false;
  bool avx512_asm = false;
  bool rdna3_dpp_dot2 = false;
  bool asm_bench_512 = false;
  bool http_router_test = false;
  bool asm_bench_p13 = false;
  bool rdna3_bpermute_rope = false;
  bool rdna3_vopd_swiglu = false;
  bool asm_bench_p14 = false;
  bool rdna3_dual_dot2 = false;
  bool rdna3_bfe_q4k = false;
  bool asm_bench_p15 = false;
  bool rdna3_bfe_q6k = false;
  bool rdna3_dpp_softmax = false;
  bool asm_bench_p16 = false;
  bool rdna3_bfe_iq4xs = false;
  bool rdna3_dpp_ln_gelu = false;
  bool asm_bench_p17 = false;
  bool rdna3_qknorm_gqa16 = false;
  bool rdna3_gated_swa = false;
};

void print_help() {
  std::cout
      << "strata-glimmer — Muse Glimmer 1.5 30B Inference & 0-SSD Optimization CLI\n"
      << "Targets: AMD RX 7800 XT (gfx1101, 16 GiB, 64 MiB MALL) | NVIDIA RTX 3060 (sm_86, 12 GiB)\n\n"
      << "Usage: strata-glimmer [options]\n"
      << "  --pcie-plan-gbps RATE                 Opt-in estimated staging timeline from measured effective H2D GB/s (planning only)\n"
      << "  --plan-only                          Print 0-SSD VRAM/RAM residency & 64 MiB MALL plan\n"
      << "  --self-test                          Run built-in C++20 verification suite\n"
      << "  --run-gpu --direct-answer            Format --prompt as one ATEM user turn and start a direct reply\n"
      << "  --bench [--bench-json]               Run synthetic TTFT/decode/DFlash-2 benchmark\n"
      << "  --bench-prompt N | --bench-gen N | --bench-repeat N  Benchmark sizing\n"
      << "  --inspect-gguf PATH                  Inspect GGUF v2/v3 metadata & Muse Glimmer tensors\n"
      << "  --strata-manifest                    Print JSON architecture & optimization manifest\n"
      << "  --gpu TARGET                         rx7800xt (default) | rx7800xt-display | rx7800xt-headless | rtx3060\n"
      << "  --vision-ram-loan                    Loan mmproj weights to pinned DDR5 RAM (0-SSD)\n"
      << "  --global-kv-tier TIER                gpu | ram | auto (default: gpu)\n"
      << "  --max-ram-kv-gib F                   Max pinned DDR5 GiB for Global KV tier (0 = auto)\n"
      << "  --preset NAME                        magnitude-iq3xxs | kldq-q3km | kldq-iq3s-dflash | unsloth-q3kxl | auto\n"
      << "  --mode NAME                          chat | coder (default: coder)\n"
      << "  --quant NAME                         Magnitude-IQ3_XXS | MCKP-Q3_K_M | MCKP-IQ3_S | UD-Q3_K_XL | IQ3_S | Q4_K | ...\n"
      << "  --ctx N                              Context length up to 524288 (default: 32768 or 131072)\n"
      << "  --effort LEVEL                       low | medium | high | xhigh\n"
      << "  --dflash2 on|off                     Enable/disable DFlash-2 speculative drafter\n"
      << "  --dflash-model PATH                  Path to dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf\n"
      << "  --lora PATH[:SCALE]                  Attach LoRA GGUF (repeatable, <= 64)\n"
      << "  --control-vector PATH[:SCALE]        Attach Control Vector GGUF (repeatable, <= 64)\n"
      << "  --control-vector-layer-range S:E     Inclusive layer range for control vector (default: 0:51)\n"
      << "  -ctk TYPE                            Global K cache quant (q8_0 | q4_0 | q4_1 | f16)\n"
      << "  -ctv TYPE                            Global V cache quant (q8_0 | q4_0 | q4_1 | f16)\n"
      << "  -fa on|off                           FlashAttention toggle (default: on)\n"
      << "  --serve                              Start local POSIX HTTP/1.1 + SSE server\n"
      << "  --host IP                            Bind host for --serve (default: 127.0.0.1)\n"
      << "  --port N                             Bind port for --serve (default: 8080)\n"
      << "  --vision MODE                        off (default) | auto | cpu | gpu\n"
      << "  --no-vision                          Disable ViT-G/14 perception encoder (default)\n"
      << "  --embd-gpu                           Force GPU VRAM residency for token_embd (BF16/Q8_0/Q6_K/Q4_K/IQ3_S)\n"
      << "  --embd-cpu                           Force Pinned CPU RAM residency for token_embd\n"
      << "  --embd-auto                          Auto-place token_embd in GPU VRAM if budget allows\n"
      << "  --embd-quant TYPE                    Planner token_embd quant: bf16 | q8_0 | q6_k | q4_k | iq3_s\n"
      << "  --vision-cpu | --no-mmproj-offload   Offload mmproj Q4_K_M to pinned DDR5 RAM (0 VRAM)\n"
      << "  --temp F | --top-p F | --top-k N     Sampling defaults (default: 1.0 / 0.95 / 64)\n"
      << "  --kv-turbo3                          Enable Phase 6 TurboQuant 3.25 bpw Global KV (2-bit PQ + 1-bit QJL)\n"
      << "  --kv-turbo4                          Enable Phase 6 TurboQuant 4.25 bpw Global KV (3-bit PQ + 1-bit QJL)\n"
      << "  --repack-wave32                      Enable load-time Wave32 weight repacking (Q3_K / IQ3_XXS / IQ3_S / Q4_0)\n"
      << "  --gpu-sample                         Enable GPU-resident zero-sync sampler + DFlash-2 verify (68 B D2H)\n"
      << "  --radix-cache                        Enable Phase 7 RadixAttention prefix KV cache\n"
      << "  --tree-spec                          Enable Phase 7 M=16 Tree-Speculative mask verification\n"
      << "  --splitk-autotune                    Enable Phase 7 Split-K=8 autotuned small-N K/V GEMV\n"
      << "  --fused-down-norm                    Enable Phase 7 fused Down-proj+Res+CV+RMSNorm (364->104)\n"
      << "  --lmhead-tiled-topk                  Enable Phase 8 tiled Q6_K LM-head top-1 (no 808 KB logits)\n"
      << "  --ffn-sparse-tau F                   Phase 8 FFN Down-proj block-sparsity threshold in [0.0, 1.0]\n"
      << "  --chunked-prefill                    Enable Phase 8 chunked prefill scheduling (512 tok/step)\n"
      << "  --roofline                           Print RX 7800 XT (gfx1101) roofline profiler report and exit\n"
      << "  --wmma-prefill                       Enable Phase 9 16x16x16 FP16 prefill GEMM tile\n"
      << "  --flash-prefill                      Enable Phase 9 online-softmax FlashAttn-2 prefill\n"
      << "  --cont-batch                         Enable Phase 9 continuous batching scheduler\n"
      << "  --adaptive-tree                      Enable Phase 9 entropy-driven adaptive DFlash-2 tree\n"
      << "  --mckp-calibrate                     Print Phase 9 MCKP 52-layer bit-allocation report and exit\n"
      << "  --paged-attn                         Enable Phase 10 Wave32 PagedAttention v2 decode (GQA 16:1)\n"
      << "  --batched-lora                       Enable Phase 10 Wave32 SGMV batched LoRA (Q8, max_rank=64)\n"
      << "  --json-grammar                       Enable Phase 10 grammar bitmask logit masker (202048 vocab)\n"
      << "  --graph-buckets                      Enable Phase 10 HIP Graph batch/seq-len bucketing\n"
      << "  --microbench                         Run Phase 10 host microbench + ROCm 10.2 build recipe and exit\n"
      << "  --rdna3-isa-asm                      Enable Phase 11 ROCm 10.2 RDNA3 ISA kernels (VOPD/swizzle/WMMA)\n"
      << "  --x86-asm                            Enable Phase 11 x86-64 AVX2/FMA/F16C GAS assembly fast paths\n"
      << "  --asm-bench                          Run live x86-64 ASM vs C++20 benchmark + RDNA3 ISA occupancy audit\n"
      << "  --serve-pipeline-bench               Run Phase 11 OpenAI serving pipeline (CoW+JSON+Graph+SSE) bench\n"
      << "  --avx512-asm                         Enable Phase 12 x86-64 AVX-512F/BW/VNNI GAS assembly fast paths\n"
      << "  --rdna3-dpp-dot2                     Enable Phase 12 ROCm 10.2 RDNA3 DPP/Dot2 kernels (0 B LDS)\n"
      << "  --asm-bench-512                      Run Phase 12 3-tier (Scalar/AVX2/AVX-512) ASM benchmark and exit\n"
      << "  --http-router-test                   Run Phase 12 OpenAI HTTP/1.1+SSE live router test and exit\n"
      << "  --asm-bench-p13                      Run Phase 13 11-kernel AVX-512 ASM benchmark + RDNA3 audit and exit\n"
      << "  --rdna3-bpermute-rope                Enable Phase 13 zero-LDS Wave32 bpermute RoPE (HEAD_DIM=128)\n"
      << "  --rdna3-vopd-swiglu                  Enable Phase 13 zero-LDS Wave32 VOPD fused SwiGLU (FFN_DIM=19968)\n"
      << "  --asm-bench-p14                      Run Phase 14 model-agnostic AVX-512 (9 kernels) + RDNA3 audit and exit\n"
      << "  --rdna3-dual-dot2                    Enable Phase 14 zero-LDS Wave32 v_dual_dot2acc_f32_f16 GEMV\n"
      << "  --rdna3-bfe-q4k                      Enable Phase 14 zero-LDS Wave32 v_bfe_u32 Q4_K GEMV\n"
      << "  --asm-bench-p15                      Run Phase 15 model-agnostic AVX-512 (10 kernels) + RDNA3 audit and exit\n"
      << "  --rdna3-bfe-q6k                      Enable Phase 15 zero-LDS Wave32 v_bfe_u32 Q6_K GEMV (210 B)\n"
      << "  --rdna3-dpp-softmax                  Enable Phase 15 zero-LDS Wave32 DPP row-wise softmax\n"
      << "  --asm-bench-p16                      Run Phase 16 model-agnostic AVX-512 + RDNA3 audit and exit\n"
      << "  --rdna3-bfe-iq4xs                    Enable Phase 16 zero-LDS Wave32 v_bfe_u32 IQ4_XS GEMV (136 B)\n"
      << "  --rdna3-dpp-ln-gelu                  Enable Phase 16 zero-LDS Wave32 DPP fused LayerNorm + GELU\n"
      << "  --asm-bench-p17                      Run Phase 17 Glimmer 1.5 AVX-512 + RDNA3 audit and exit\n"
      << "  --rdna3-qknorm-gqa16                 Enable Phase 17 zero-LDS Wave32 DPP QK-Norm + cond. RoPE (32Q+2KV)\n"
      << "  --rdna3-gated-swa                    Enable Phase 17 zero-LDS Wave32 Gated-Attn + SWA-4096 ring decode\n"
      << "  -h, --help                           Show this help\n";
}

bool parse_path_scale(std::string_view spec, std::string& path_out, float& scale_out) {
  scale_out = 1.0f;
  const size_t colon = spec.rfind(':');
  // Avoid splitting Windows drive letters like "C:\foo.gguf"
  if (colon != std::string_view::npos && colon > 1) {
    const std::string_view tail = spec.substr(colon + 1);
    if (tail.find('/') == std::string_view::npos && tail.find('\\') == std::string_view::npos) {
      double val = 0.0;
      if (strata::common::parse_f64_strict(tail, -100.0, 100.0, val)) {
        path_out = std::string(spec.substr(0, colon));
        scale_out = static_cast<float>(val);
        return !path_out.empty();
      }
      // Wave s11p53: non-numeric colon tail -> treat whole spec as filename with scale=1.0.
    }
  }
  path_out = std::string(spec);
  return !path_out.empty();
}

bool parse_kv_fmt(std::string_view s, strata::glimmer::mem::KvFormat& out) {
  if (s == "q8_0" || s == "Q8_0") { out = strata::glimmer::mem::KvFormat::kQ8_0; return true; }
  if (s == "q4_0" || s == "Q4_0") { out = strata::glimmer::mem::KvFormat::kQ4_0; return true; }
  if (s == "q4_1" || s == "Q4_1") { out = strata::glimmer::mem::KvFormat::kQ4_1; return true; }
  if (s == "f16" || s == "F16" || s == "fp16") { out = strata::glimmer::mem::KvFormat::kFp16; return true; }
  return false;
}

bool parse_cli(int argc, char** argv, CliOptions& opts, std::string& err) {
  uint32_t lora_idx = 0;
  uint32_t cv_idx = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      opts.help = true;
    } else if (arg == "--self-test") {
      opts.self_test = true;
    } else if (arg == "--plan-only") {
      opts.plan_only = true;
    } else if (arg == "--pcie-plan-gbps" && i+1<argc) {
      if(!strata::common::parse_f64_strict(argv[++i],0.0,std::numeric_limits<double>::max(),opts.pcie_plan_gbps) ||
         opts.pcie_plan_gbps<=0.0) {
        err="invalid --pcie-plan-gbps (positive measured effective GB/s)";
        return false;
      }
    } else if (arg == "--strata-manifest") {
      opts.strata_manifest = true;
    } else if (arg == "--serve") {
      opts.serve = true;
    } else if (arg == "--bench") {
      opts.bench = true;
    } else if (arg == "--bench-json") {
      opts.bench_json = true;
    } else if (arg == "--bench-prompt" && i + 1 < argc) {
      uint64_t val = 0;
      if (!strata::common::parse_u64_strict(argv[++i], 1ULL, 4096ULL, val)) {
        err = "invalid --bench-prompt value";
        return false;
      }
      opts.bench_prompt = static_cast<uint32_t>(val);
    } else if (arg == "--bench-gen" && i + 1 < argc) {
      uint64_t val = 0;
      if (!strata::common::parse_u64_strict(argv[++i], 1ULL, 4096ULL, val)) {
        err = "invalid --bench-gen value";
        return false;
      }
      opts.bench_gen = static_cast<uint32_t>(val);
    } else if (arg == "--bench-repeat" && i + 1 < argc) {
      uint64_t val = 0;
      if (!strata::common::parse_u64_strict(argv[++i], 1ULL, 100ULL, val)) {
        err = "invalid --bench-repeat value";
        return false;
      }
      opts.bench_repeat = static_cast<uint32_t>(val);
    } else if (arg == "--host" && i + 1 < argc) {
      opts.host = argv[++i];
    } else if (arg == "--port" && i + 1 < argc) {
      uint64_t val = 0;
      if (!strata::common::parse_u64_strict(argv[++i], 0ULL, 65535ULL, val)) {
        err = "invalid --port value (expected 0..65535)";
        return false;
      }
      opts.port = static_cast<uint16_t>(val);
    } else if (arg == "--vision" && i + 1 < argc) {
      strata::glimmer::vision::VisionMode vm{};
      if (!strata::glimmer::vision::parse_vision_mode(argv[++i], vm)) {
        err = "invalid --vision value (expected off|auto|cpu|gpu)";
        return false;
      }
      opts.vision_mode = vm;
      opts.vision_explicit = true;
      opts.no_mmproj_offload = (vm == strata::glimmer::vision::VisionMode::kCpuOffload);
    } else if (arg == "--kv-turbo3") {
      opts.kv_turbo3 = true;
      opts.kv_turbo4 = false;
    } else if (arg == "--kv-turbo4") {
      opts.kv_turbo4 = true;
      opts.kv_turbo3 = false;
    } else if (arg == "--repack-wave32") {
      opts.repack_wave32 = true;
    } else if (arg == "--gpu-sample") {
      opts.gpu_sample = true;
    } else if (arg == "--radix-cache") {
      opts.radix_cache = true;
    } else if (arg == "--tree-spec") {
      opts.tree_spec = true;
    } else if (arg == "--splitk-autotune") {
      opts.splitk_autotune = true;
    } else if (arg == "--fused-down-norm") {
      opts.fused_down_norm = true;
    } else if (arg == "--lmhead-tiled-topk") {
      opts.lmhead_tiled_topk = true;
    } else if (arg == "--ffn-sparse-tau" && i + 1 < argc) {
      double val = 0.0;
      if (!strata::common::parse_f64_strict(argv[++i], 0.0, 1.0, val)) {
        err = "invalid --ffn-sparse-tau value (expected finite float in [0.0, 1.0])";
        return false;
      }
      opts.ffn_sparse_tau = static_cast<float>(val);
    } else if (arg == "--chunked-prefill") {
      opts.chunked_prefill = true;
    } else if (arg == "--roofline") {
      opts.roofline = true;
    } else if (arg == "--wmma-prefill") {
      opts.wmma_prefill = true;
    } else if (arg == "--flash-prefill") {
      opts.flash_prefill = true;
    } else if (arg == "--cont-batch") {
      opts.cont_batch = true;
    } else if (arg == "--adaptive-tree") {
      opts.adaptive_tree = true;
    } else if (arg == "--mckp-calibrate") {
      opts.mckp_calibrate = true;
    } else if (arg == "--paged-attn") {
      opts.paged_attn = true;
    } else if (arg == "--batched-lora") {
      opts.batched_lora = true;
    } else if (arg == "--json-grammar") {
      opts.json_grammar = true;
    } else if (arg == "--graph-buckets") {
      opts.graph_buckets = true;
    } else if (arg == "--microbench") {
      opts.microbench = true;
    } else if (arg == "--rdna3-isa-asm") {
      opts.rdna3_isa_asm = true;
    } else if (arg == "--x86-asm") {
      opts.x86_asm = true;
    } else if (arg == "--asm-bench") {
      opts.asm_bench = true;
    } else if (arg == "--serve-pipeline-bench") {
      opts.serve_pipeline_bench = true;
    } else if (arg == "--avx512-asm") {
      opts.avx512_asm = true;
    } else if (arg == "--rdna3-dpp-dot2") {
      opts.rdna3_dpp_dot2 = true;
    } else if (arg == "--asm-bench-512") {
      opts.asm_bench_512 = true;
    } else if (arg == "--http-router-test") {
      opts.http_router_test = true;
    } else if (arg == "--asm-bench-p13") {
      opts.asm_bench_p13 = true;
    } else if (arg == "--rdna3-bpermute-rope") {
      opts.rdna3_bpermute_rope = true;
    } else if (arg == "--rdna3-vopd-swiglu") {
      opts.rdna3_vopd_swiglu = true;
    } else if (arg == "--asm-bench-p14") {
      opts.asm_bench_p14 = true;
    } else if (arg == "--rdna3-dual-dot2") {
      opts.rdna3_dual_dot2 = true;
    } else if (arg == "--rdna3-bfe-q4k") {
      opts.rdna3_bfe_q4k = true;
    } else if (arg == "--asm-bench-p15") {
      opts.asm_bench_p15 = true;
    } else if (arg == "--rdna3-bfe-q6k") {
      opts.rdna3_bfe_q6k = true;
    } else if (arg == "--rdna3-dpp-softmax") {
      opts.rdna3_dpp_softmax = true;
    } else if (arg == "--asm-bench-p16") {
      opts.asm_bench_p16 = true;
    } else if (arg == "--rdna3-bfe-iq4xs") {
      opts.rdna3_bfe_iq4xs = true;
    } else if (arg == "--rdna3-dpp-ln-gelu") {
      opts.rdna3_dpp_ln_gelu = true;
    } else if (arg == "--asm-bench-p17") {
      opts.asm_bench_p17 = true;
    } else if (arg == "--rdna3-qknorm-gqa16") {
      opts.rdna3_qknorm_gqa16 = true;
    } else if (arg == "--rdna3-gated-swa") {
      opts.rdna3_gated_swa = true;
    } else if (arg == "--no-vision") {
      opts.vision_mode = strata::glimmer::vision::VisionMode::kDisabled;
      opts.vision_explicit = true;
    } else if (arg == "--embd-gpu") {
      opts.embd_mode = strata::glimmer::mem::Residency::kGpuVram;
      opts.embd_explicit = true;
    } else if (arg == "--embd-cpu") {
      opts.embd_mode = strata::glimmer::mem::Residency::kPinnedHostRam;
      opts.embd_explicit = true;
    } else if (arg == "--embd-auto") {
      opts.embd_mode = strata::glimmer::mem::Residency::kAuto;
      opts.embd_explicit = true;
      opts.no_mmproj_offload = false;
    } else if (arg == "--embd-quant" && i + 1 < argc) {
      strata::glimmer::mem::EmbdQuant eq{};
      if (!strata::glimmer::mem::parse_embd_quant(argv[++i], eq)) {
        err = "invalid --embd-quant value (expected bf16|q8_0|q6_k|q4_k|iq3_s)";
        return false;
      }
      opts.embd_quant = eq;
    } else if (arg == "--vision-cpu" || arg == "--no-mmproj-offload" || arg == "--vision-ram-loan") {
      opts.vision_mode = strata::glimmer::vision::VisionMode::kCpuOffload;
      opts.vision_explicit = true;
      opts.no_mmproj_offload = true;
      if (arg == "--vision-ram-loan") opts.vision_ram_loan = true;
    } else if (arg == "--global-kv-tier" && i + 1 < argc) {
      const std::string_view v(argv[++i]);
      if (v == "gpu") opts.global_kv_tier = strata::glimmer::mem::Residency::kGpuVram;
      else if (v == "ram") opts.global_kv_tier = strata::glimmer::mem::Residency::kPinnedHostRam;
      else if (v == "auto") opts.global_kv_tier = strata::glimmer::mem::Residency::kAuto;
      else { err = "invalid --global-kv-tier value (expected gpu|ram|auto)"; return false; }
    } else if (arg == "--max-ram-kv-gib" && i + 1 < argc) {
      double gib = 0.0;
      if (!strata::common::parse_f64_strict(argv[++i], 0.0, 20.0, gib)) {
        err = "invalid --max-ram-kv-gib value (expected 0..20)";
        return false;
      }
      opts.max_ram_kv_bytes = static_cast<uint64_t>(gib * static_cast<double>(strata::glimmer::mem::kGiB));
      if (opts.max_ram_kv_bytes > 0ULL &&
          opts.global_kv_tier == strata::glimmer::mem::Residency::kGpuVram) {
        opts.global_kv_tier = strata::glimmer::mem::Residency::kAuto;
      }
    } else if (arg == "--gpu" && i + 1 < argc) {
      opts.gpu_target = argv[++i];
      if (opts.gpu_target != "rx7800xt" && opts.gpu_target != "rx7800xt-display" &&
          opts.gpu_target != "rx7800xt-headless" && opts.gpu_target != "rtx3060") {
        err = "invalid --gpu target (expected rx7800xt|rx7800xt-display|rx7800xt-headless|rtx3060)";
        return false;
      }
    } else if (arg == "--preset" && i + 1 < argc) {
      strata::glimmer::GlimmerPreset p{};
      if (!strata::glimmer::parse_preset(argv[++i], p)) {
        err = "invalid --preset value (expected magnitude-iq3xxs|kldq-q3km|kldq-iq3s-dflash|unsloth-q3kxl|auto)";
        return false;
      }
      opts.preset = p;
    } else if (arg == "--mode" && i + 1 < argc) {
      strata::glimmer::GlimmerMode m{};
      if (!strata::glimmer::parse_mode(argv[++i], m)) {
        err = "invalid --mode value (expected chat|coder)";
        return false;
      }
      opts.mode = m;
    } else if (arg == "--quant" && i + 1 < argc) {
      opts.quant_name = argv[++i];
    } else if (arg == "--ctx" && i + 1 < argc) {
      uint64_t val = 0;
      if (!strata::common::parse_u64_strict(argv[++i], 1ULL, strata::glimmer::GlimmerConfig::kMaxContext, val)) {
        err = "invalid --ctx value (expected 1..524288)";
        return false;
      }
      opts.context_len = static_cast<uint32_t>(val);
    } else if (arg == "--effort" && i + 1 < argc) {
      opts.effort_str = argv[++i];
    } else if (arg == "--dflash2" && i + 1 < argc) {
      const std::string_view v(argv[++i]);
      if (v == "on") opts.dflash2 = true;
      else if (v == "off") opts.dflash2 = false;
      else { err = "invalid --dflash2 value (expected on|off)"; return false; }
    } else if (arg == "--dflash-model" && i + 1 < argc) {
      opts.dflash_model_path = argv[++i];
      if (opts.dflash_model_path.empty()) {
        err = "empty --dflash-model path";
        return false;
      }
      opts.dflash2 = true;
    } else if (arg == "--lora" && i + 1 < argc) {
      if (opts.adapters.size() >= kMaxCliAdapters) {
        err = "too many --lora/--control-vector adapters (max 64)";
        return false;
      }
      std::string p;
      float sc = 1.0f;
      if (!parse_path_scale(argv[++i], p, sc)) {
        err = "invalid --lora argument";
        return false;
      }
      strata::glimmer::AdapterEntry entry{};
      entry.id = "lora-" + std::to_string(lora_idx++);
      entry.kind = "lora";
      entry.path = std::move(p);
      entry.scale = sc;
      entry.enabled = true;
      opts.adapters.push_back(std::move(entry));
    } else if (arg == "--control-vector" && i + 1 < argc) {
      if (opts.adapters.size() >= kMaxCliAdapters) {
        err = "too many --lora/--control-vector adapters (max 64)";
        return false;
      }
      std::string p;
      float sc = 1.0f;
      if (!parse_path_scale(argv[++i], p, sc)) {
        err = "invalid --control-vector argument";
        return false;
      }
      strata::glimmer::AdapterEntry entry{};
      entry.id = "cvec-" + std::to_string(cv_idx++);
      entry.kind = "control_vector";
      entry.path = std::move(p);
      entry.scale = sc;
      entry.enabled = true;
      opts.adapters.push_back(std::move(entry));
    } else if (arg == "--control-vector-layer-range" && i + 1 < argc) {
      const std::string_view rng(argv[++i]);
      const size_t colon = rng.find(':');
      if (colon == std::string_view::npos) {
        err = "invalid --control-vector-layer-range (expected START:END)";
        return false;
      }
      uint64_t s = 0, e = 0;
      if (!strata::common::parse_u64_strict(rng.substr(0, colon), 0ULL, 51ULL, s) ||
          !strata::common::parse_u64_strict(rng.substr(colon + 1), 0ULL, 51ULL, e) ||
          s > e) {
        err = "invalid --control-vector-layer-range bounds (0..51, START <= END)";
        return false;
      }
      opts.cv_layer_range = {static_cast<uint32_t>(s), static_cast<uint32_t>(e)};
    } else if (arg == "-ctk" && i + 1 < argc) {
      opts.kv_type_k = argv[++i];
      opts.kv_type_explicit = true;
      strata::glimmer::mem::KvFormat tmp{};
      if (!parse_kv_fmt(opts.kv_type_k, tmp)) {
        err = "invalid -ctk value (expected q8_0|q4_0|q4_1|f16)";
        return false;
      }
    } else if (arg == "-ctv" && i + 1 < argc) {
      opts.kv_type_v = argv[++i];
      opts.kv_type_explicit = true;
      strata::glimmer::mem::KvFormat tmp{};
      if (!parse_kv_fmt(opts.kv_type_v, tmp)) {
        err = "invalid -ctv value (expected q8_0|q4_0|q4_1|f16)";
        return false;
      }
    } else if (arg == "-fa" && i + 1 < argc) {
      const std::string_view v(argv[++i]);
      if (v == "on" || v == "1" || v == "true") opts.flash_attn = true;
      else if (v == "off" || v == "0" || v == "false") opts.flash_attn = false;
      else { err = "invalid -fa value (expected on|off)"; return false; }
    } else if (arg == "--temp" && i + 1 < argc) {
      double val = 0.0;
      if (!strata::common::parse_f64_strict(argv[++i], 0.0, 100.0, val)) {
        err = "invalid --temp value (expected finite float in [0.0, 100.0])";
        return false;
      }
      opts.sampling.temperature = static_cast<float>(val);
    } else if (arg == "--top-p" && i + 1 < argc) {
      double val = 0.0;
      if (!strata::common::parse_f64_strict(argv[++i], 0.0, 1.0, val) || val <= 0.0) {
        err = "invalid --top-p value (expected finite float in (0.0, 1.0])";
        return false;
      }
      opts.sampling.top_p = static_cast<float>(val);
    } else if (arg == "--top-k" && i + 1 < argc) {
      uint64_t val = 0;
      if (!strata::common::parse_u64_strict(argv[++i], 0ULL, 262144ULL, val)) {
        err = "invalid --top-k value";
        return false;
      }
      opts.sampling.top_k = static_cast<int32_t>(val);
    } else if (arg == "--inspect-gguf" && i + 1 < argc) {
      opts.inspect_gguf_path = argv[++i];
    } else if (arg == "--direct-answer") {
      opts.direct_answer = true;
    } else if (arg == "--run-gpu") {
      opts.run_gpu = true;
    } else if (arg == "--verify-gpu-cpu") {
      opts.verify_gpu_cpu = true;
    } else if ((arg == "--model" || arg == "-m") && i + 1 < argc) {
      opts.model_path = argv[++i];
    } else if ((arg == "--prompt" || arg == "-p") && i + 1 < argc) {
      opts.prompt_text = argv[++i];
    } else if (arg == "--max-tokens" && i + 1 < argc) {
      uint64_t val = 0;
      if (!strata::common::parse_u64_strict(argv[++i], 1ULL, 4096ULL, val)) {
        err = "invalid --max-tokens value";
        return false;
      }
      opts.max_tokens = static_cast<uint32_t>(val);
    } else if (arg == "--e2e-repeat" && i + 1 < argc) {
      uint64_t val = 0;
      if (!strata::common::parse_u64_strict(argv[++i], 1ULL, 20ULL, val)) {
        err = "invalid --e2e-repeat value";
        return false;
      }
      opts.e2e_repeat = static_cast<uint32_t>(val);
    } else {
      err = "unknown or incomplete argument: " + std::string(arg);
      return false;
    }
  }
  // Apply layer range to any attached control vectors
  for (auto& a : opts.adapters) {
    if (a.kind == "control_vector") {
      a.layer_range = opts.cv_layer_range;
    }
  }
  return true;
}

strata::glimmer::mem::TargetHardware resolve_hw(std::string_view name) {
  if (name == "rx7800xt-display") return strata::glimmer::mem::kRx7800XtDisplay;
  if (name == "rx7800xt-headless") return strata::glimmer::mem::kRx7800XtHeadless;
  if (name == "rtx3060") return strata::glimmer::mem::kRtx3060_12G;
  return strata::glimmer::mem::kRx7800XtDesktop;
}

int run_self_test() {
  using namespace strata::glimmer;

  // 1. Config & ModelArchRecipe
  GlimmerConfig cfg;
  std::string err;
  if (!cfg.validate(&err)) {
    std::cerr << "[FAIL] GlimmerConfig::validate: " << err << "\n";
    return 1;
  }
  const auto recipe = build_glimmer_arch_recipe();
  if (!recipe.validate() || recipe.num_layers != 52 || recipe.name != "muse-glimmer") {
    std::cerr << "[FAIL] ModelArchRecipe mismatch\n";
    return 1;
  }

  // 2. CPU backend numerical checks
  if (!cpu::run_cpu_backend_self_test(&err)) {
    std::cerr << "[FAIL] CPU backend self-test: " << err << "\n";
    return 1;
  }

  // 3. Hybrid KV cache + O(1) SWA guard-slot rollback + LruLeafIndex
  kv::HybridKvCacheManager kvm;
  std::vector<int32_t> page_tokens(kv::kGlobalPageTokens, 42);
  if (!kvm.append_committed_tokens(page_tokens)) {
    std::cerr << "[FAIL] KV append_committed_tokens failed\n";
    return 1;
  }
  auto spec_tok = kvm.begin_speculation(15);
  if (!spec_tok.has_value()) {
    std::cerr << "[FAIL] KV begin_speculation failed\n";
    return 1;
  }
  kvm.commit_speculation(*spec_tok, 5);
  if (kvm.committed_pos() != 69) {
    std::cerr << "[FAIL] KV commit_speculation committed_pos mismatch\n";
    return 1;
  }

  // 4. Chat template & streaming ATEM parser
  ReasoningEffort eff = ReasoningEffort::kLow;
  if (!parse_reasoning_effort("high", eff) || to_reasoning_strength(eff) != 256) {
    std::cerr << "[FAIL] reasoning_effort mapping mismatch\n";
    return 1;
  }
  if (parse_reasoning_effort("invalid", eff)) {
    std::cerr << "[FAIL] reasoning_effort failed to reject invalid value\n";
    return 1;
  }

  // 5. Perception Encoder odd-frame replication fix (#35170)
  std::vector<float> dummy_rgb(3 * 14 * 14, 0.5f);
  std::vector<vision::FrameRGB> frames(5, vision::FrameRGB{14, 14, dummy_rgb});
  vision::PackedTemporalBatch packed;
  if (vision::pack_video_frames(frames, packed) != vision::PerceptionStatus::kOk ||
      packed.padded_frames != 6 || packed.source_frame_indices[5] != 4) {
    std::cerr << "[FAIL] Perception Encoder odd-frame packing failed\n";
    return 1;
  }

  // 6. DFlash-2 lossless verification + adaptive controller + CoW bridge
  dflash2::AdaptiveSpecController ctrl;
  for (int i = 0; i < 20; ++i) ctrl.observe(15, 1, 25.0, 10.0); // prose ~6.7%
  if (ctrl.next_draft_len() != 0) {
    std::cerr << "[FAIL] AdaptiveSpecController failed to bypass low-acceptance prose\n";
    return 1;
  }

  // 7. RX 7800 XT 64 MiB MALL guard + LoRA/CV hot-toggle HTTP API
  guard::GlimmerMall64MiBManager mall;
  if (!mall.pin_control_vector(guard::kRefusalControlVecBinBytes) ||
      mall.prefetch_lora_layer(0, guard::kLoraSlotBytes) == UINT64_MAX) {
    std::cerr << "[FAIL] RX 7800 XT 64 MiB MALL guard check failed\n";
    return 1;
  }

  ServeConfig scfg;
  scfg.initial_adapters.push_back(
      AdapterEntry{"lora-0", "lora", "coder-distill.gguf", 1.0f, true, {}});
  GlimmerHttpRouter router(scfg);
  const auto status_resp = router.handle("GET", "/v1/status");
  if (status_resp.status_code != 200 ||
      status_resp.body.find("Muse-Glimmer-1.5-30B") == std::string::npos) {
    std::cerr << "[FAIL] HTTP router /v1/status check failed\n";
    return 1;
  }
  const auto toggle_resp = router.handle(
      "POST", "/v1/adapters", "{\"id\":\"lora-0\",\"enabled\":false,\"scale\":0.0}");
  if (toggle_resp.status_code != 200 || router.adapter_epoch() != 2ULL) {
    std::cerr << "[FAIL] HTTP router /v1/adapters hot-toggle check failed\n";
    return 1;
  }

  // 8. Phase 3: HIP Graph zero-recapture + WDDM/Thermal Pacer + Magnitude IQ3_XXS route
  graph::GlimmerHipGraphPlanner gplanner;
  graph::GlimmerGraphStepInput gin{};
  gin.is_dflash2_verify = false;
  gin.kv_seq_len = 4096U;
  gin.pointer_signature = 0x12345678ULL;
  gin.live_vram_used_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
  const auto graph_step = gplanner.plan_step(gin, /*current_adapter_epoch=*/1ULL);
  if (graph_step.spec_batch_size != 1U || !graph_step.requires_state_upload ||
      gplanner.zero_sync_config().vocab_size != GlimmerConfig::kVocabSize) {
    std::cerr << "[FAIL] HIP Graph planner check failed\n";
    return 1;
  }
  const auto iq3xxs_route = mckp::select_gfx1101_route(
      mckp::GgmlType::kIQ3_XXS, /*m_tokens=*/1, /*k_dim=*/6656, /*has_q8_1_act=*/true);
  if (iq3xxs_route != mckp::KernelRoute::kHipUnslothDp4aMmvq) {
    std::cerr << "[FAIL] Magnitude IQ3_XXS native dp4a route check failed\n";
    return 1;
  }
  guard::GlimmerRuntimePacer pacer(strata::common::PlatformKind::LinuxRocm);
  strata::core::SystemThermalTelemetry tel{};
  const auto pdec = pacer.evaluate_alloc(
      64ULL * 1024ULL * 1024ULL, 16ULL << 30, 12ULL << 30, 16ULL << 30, tel);
  if (!pdec.allow_vram_alloc || pdec.wddm_pacing_active || pdec.disable_hip_graph) {
    std::cerr << "[FAIL] Linux ROCm runtime pacer passthrough check failed\n";
    return 1;
  }

  // 9. Phase 6: External-repo optimizations (TurboQuant KV, Cascade LSE, Trellis, Wave32 Repacker, GPU Sampler, Dual-Stream Async)
  {
    const auto tq3_mib = turboquant::total_global_kv_mib(turboquant::KvCacheFormat::kTurbo3_0, 131072ULL);
    const auto q8_mib = turboquant::total_global_kv_mib(turboquant::KvCacheFormat::kQ8_0, 131072ULL);
    if (!(tq3_mib > 0.0 && tq3_mib < q8_mib * 0.45)) {
      std::cerr << "[FAIL] Phase 6 TurboQuant KV footprint check failed\n";
      return 1;
    }
    const auto trel_rb = trellis::trellis_row_bytes(trellis::TrellisFormat::kIq3Kt, 6656U);
    if (trel_rb != 4U + (6656U / 256U) * 100U) {
      std::cerr << "[FAIL] Phase 6 Trellis row_bytes check failed\n";
      return 1;
    }
    mckp::Phase6LaunchReductionLedger ledger{};
    if (!ledger.consistent() || ledger.total_launches_saved != 208U ||
        mckp::select_phase6_ffn_gate_up_silu_nt_route(mckp::GgmlType::kIQ3_XXS, 6656U, true) !=
            mckp::KernelRoute::kGlimmerFusedFfnGateUpSiluNt ||
        mckp::select_phase6_qkv_attngate_nt_route(mckp::GgmlType::kIQ3_XXS, 6656U, true) !=
            mckp::KernelRoute::kGlimmerFusedQkvAttnGateNt) {
      std::cerr << "[FAIL] Phase 6 launch reduction / route check failed\n";
      return 1;
    }
    async_pipe::DualStreamAsyncPipeline pipe{};
    if (!pipe.initialize()) {
      std::cerr << "[FAIL] Phase 6 dual-stream async pipeline init failed\n";
      return 1;
    }
    std::array<uint64_t, 4> lora_b{524288ULL, 524288ULL, 524288ULL, 524288ULL};
    if (!pipe.run_lora_layered_decode(4U, lora_b) || pipe.trace().host_sync_stalls != 0U) {
      std::cerr << "[FAIL] Phase 6 dual-stream async pipeline trace failed\n";
      return 1;
    }
  }

  // 10. Phase 7: Fused Down+Res+Norm, Split-K=8 KV, Tree-Spec mask attn, Launch Ledger
  {
    mckp::Phase7LaunchReductionLedger p7{};
    if (!p7.consistent() || p7.baseline_attn_ffn_launches != 364U ||
        p7.phase7_fused_launches != 104U || p7.total_launches_saved != 260U ||
        mckp::select_phase7_fused_down_res_rmsnorm_route(
            mckp::GgmlType::kIQ3_XXS, 19968U, 6656U, true) !=
            mckp::KernelRoute::kGlimmerFusedDownResRmsNormQ81 ||
        mckp::select_phase7_splitk_kv_proj_route(
            mckp::GgmlType::kIQ3_XXS, 6656U, 256U, true) !=
            mckp::KernelRoute::kGlimmerSplitKKvProjNt ||
        mckp::select_phase7_tree_verify_mask_attn_route(16U, 128U, true) !=
            mckp::KernelRoute::kGlimmerTreeVerifyMaskAttn) {
      std::cerr << "[FAIL] Phase 7 launch ledger / route selector check failed\n";
      return 1;
    }
  }
  // 11. Phase 8: Block-sparse FFN Down, Tiled Top-1 LM-Head, Zero-LDS Q8_1, Chunked Prefill, KV Compactor, Roofline
  {
    mckp::Phase8OptimizationSummary p8{};
    if (!p8.consistent() ||
        mckp::select_phase8_ffn_down_block_sparse_route(
            mckp::GgmlType::kIQ3_XXS, 19968U, 0.05f, true) !=
            mckp::KernelRoute::kGlimmerFfnDownBlockSparseNt ||
        mckp::select_phase8_ffn_down_block_sparse_route(
            mckp::GgmlType::kIQ3_XXS, 19968U, 0.0f, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase8_lmhead_tiled_topk_route(
            mckp::GgmlType::kQ6_K, 6656U, 202048U, true) !=
            mckp::KernelRoute::kGlimmerLmHeadTiledTopK ||
        mckp::select_phase8_fast_q8_1_quant_route(6656U, true) !=
            mckp::KernelRoute::kGlimmerFastQ81QuantWave32) {
      std::cerr << "[FAIL] Phase 8 optimization summary / route selector check failed\n";
      return 1;
    }
    const auto rec_knobs = roofline::recommend_max_speed_knobs(131072U, false);
    const auto rec_rep = roofline::simulate_rx7800xt_roofline(rec_knobs, 131072U);
    if (!rec_rep.fits_in_15616_mib || rec_rep.m1_ar_tok_s <= 0.0) {
      std::cerr << "[FAIL] Phase 8 RX 7800 XT roofline recommender check failed\n";
      return 1;
    }
  }
  // 12. Phase 9: WMMA prefill, FlashAttn-2 SWA+Gate, RoPE+QK-RMSNorm, MCKP calibrator
  {
    mckp::Phase9OptimizationSummary p9{};
    if (!p9.consistent() ||
        mckp::select_phase9_wmma_prefill_fp16_route(
            mckp::GgmlType::kF16, 128, 6656U, true) !=
            mckp::KernelRoute::kGlimmerWmmaPrefillFp16 ||
        mckp::select_phase9_wmma_prefill_fp16_route(
            mckp::GgmlType::kF16, 1, 6656U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase9_flash_prefill_swa_gate_route(
            256, 128U, 4096U, true) !=
            mckp::KernelRoute::kGlimmerFlashPrefillSwaGate ||
        mckp::select_phase9_flash_prefill_swa_gate_route(
            256, 128U, 8192U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase9_rope_fused_qkv_prefill_route(
            512, 128U, false, true) !=
            mckp::KernelRoute::kGlimmerRopeFusedQkvPrefill ||
        mckp::select_phase9_rope_fused_qkv_prefill_route(
            513, 128U, false, true) !=
            mckp::KernelRoute::kCpuFallback) {
      std::cerr << "[FAIL] Phase 9 prefill / FlashAttn-2 / RoPE route check failed\n";
      return 1;
    }
    const auto prof = quant_cal::build_glimmer_default_sensitivity_profile();
    const uint64_t budget_12_5g = static_cast<uint64_t>(12.5 * 1024.0 * 1024.0 * 1024.0);
    const auto alloc = quant_cal::solve_mckp_bit_allocation(prof, budget_12_5g);
    if (!alloc.feasible || alloc.total_weight_bytes > budget_12_5g) {
      std::cerr << "[FAIL] Phase 9 MCKP 52-layer calibrator check failed\n";
      return 1;
    }
    const auto prefill_est = wmma_prefill::estimate_52_layer_prefill_ms(512U);
    if (!(prefill_est.total_52_layer_gemm_ms > 0.0 && prefill_est.total_52_layer_gemm_flops > 0.0)) {
      std::cerr << "[FAIL] Phase 9 WMMA 52-layer prefill estimate check failed\n";
      return 1;
    }
  }
  // 13. Phase 10: PagedAttention v2 (GQA 16:1), Batched LoRA SGMV (Q8), Grammar Bitmask & GGUF Bridge
  {
    mckp::Phase10OptimizationSummary p10{};
    if (!p10.consistent() ||
        mckp::select_phase10_paged_attn_decode_gqa16_route(128U, 64U, 32U, 2U, true) !=
            mckp::KernelRoute::kGlimmerPagedAttnDecodeGqa16 ||
        mckp::select_phase10_paged_attn_decode_gqa16_route(128U, 32U, 32U, 2U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase10_paged_attn_decode_gqa16_route(128U, 64U, 16U, 2U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase10_batched_lora_sgmv_q8_route(8, 64U, 6656U, true) !=
            mckp::KernelRoute::kGlimmerBatchedLoraSgmvQ8 ||
        mckp::select_phase10_batched_lora_sgmv_q8_route(8, 65U, 6656U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase10_grammar_bitmask_apply_route(202048U, 3157U, true) !=
            mckp::KernelRoute::kGlimmerGrammarBitmaskApply ||
        mckp::select_phase10_grammar_bitmask_apply_route(202048U, 3156U, true) !=
            mckp::KernelRoute::kCpuFallback) {
      std::cerr << "[FAIL] Phase 10 PagedAttn / LoRA SGMV / Grammar Bitmask route check failed\n";
      return 1;
    }
    const auto prof = quant_cal::build_glimmer_default_sensitivity_profile();
    const uint64_t budget_12_5g = static_cast<uint64_t>(12.5 * 1024.0 * 1024.0 * 1024.0);
    const auto alloc = quant_cal::solve_mckp_bit_allocation(prof, budget_12_5g);
    const auto load_plan = gguf_bridge::build_glimmer_52layer_streaming_load_plan(alloc, true);
    std::string bridge_err;
    if (!load_plan.feasible || !load_plan.fits_rx7800xt_15616_mib ||
        !gguf_bridge::verify_streaming_load_plan_integrity(load_plan, &bridge_err)) {
      std::cerr << "[FAIL] Phase 10 GGUF streaming bridge check failed: " << bridge_err << "\n";
      return 1;
    }
  }
  // 14. Phase 11: RDNA3 ISA (VOPD/Swizzle/WMMA), x86-64 AVX2 GAS ASM dispatch & OpenAI Serving Pipeline
  {
    mckp::Phase11OptimizationSummary p11{};
    const auto occ = rdna3_isa::audit_rdna3_isa_kernel(64U, 48U, 2816U, 4U);
    const auto caps = asm_dispatch::detect_cpu_isa();
    const auto reg = asm_dispatch::make_dispatch_registry(true, caps);
    if (!p11.consistent() || p11.uses_raw_v_dot4_i32_i8 || !occ.valid || occ.active_waves_per_simd < 8U ||
        reg.fwht128_inplace == nullptr || reg.q8_0_q8_1_dot == nullptr ||
        mckp::select_phase11_rdna3_vopd_gemv_route(mckp::GgmlType::kF16, 1, 6656U, true) !=
            mckp::KernelRoute::kGlimmerRdna3VopdDualFmacGemv ||
        mckp::select_phase11_rdna3_swizzle_rmsnorm_route(6656U, true, true) !=
            mckp::KernelRoute::kGlimmerRdna3SwizzleRmsNorm ||
        mckp::select_phase11_rdna3_wmma_isa_route(mckp::GgmlType::kF16, 16, 6656U, true) !=
            mckp::KernelRoute::kGlimmerRdna3WmmaIsaPrefill) {
      std::cerr << "[FAIL] Phase 11 RDNA3 ISA / x86-64 ASM dispatch check failed\n";
      return 1;
    }
  }
  // 15. Phase 12: RDNA3 DPP/Dot2 ISA (zero LDS, zero v_dot4_i32_i8) & 3-tier AVX-512/VNNI dispatch
  {
    mckp::Phase12OptimizationSummary p12{};
    const auto p12_reg = asm_dispatch512::make_dispatch_registry512(true);
    if (!p12.consistent() || p12.uses_raw_v_dot4_i32_i8 ||
        p12.dot2_gemv_lds_bytes != 0U || p12.dpp_softmax_lds_bytes != 0U ||
        mckp::select_phase12_rdna3_dot2_gemv_route(mckp::GgmlType::kF16, 1, 6656U, true) !=
            mckp::KernelRoute::kGlimmerRdna3Dot2Fp16Gemv ||
        mckp::select_phase12_rdna3_dot2_gemv_route(mckp::GgmlType::kF16, 1, 6624U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase12_rdna3_dpp_softmax_route(1024U, 0U, true) !=
            mckp::KernelRoute::kGlimmerRdna3DppOnlineSoftmax ||
        mckp::select_phase12_rdna3_dpp_softmax_route(1024U, 256U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        p12_reg.q8_0_q8_1_dot_512 == nullptr ||
        p12_reg.apply_grammar_bitmask_512 == nullptr) {
      std::cerr << "[FAIL] Phase 12 RDNA3 DPP/Dot2 + AVX-512 dispatch check failed\n";
      return 1;
    }
  }
  // 16. Phase 13: RDNA3 Bpermute RoPE / VOPD SwiGLU + 11-kernel AVX-512 ASM dispatcher
  {
    mckp::Phase13OptimizationSummary p13{};
    const auto p13_reg = asm_dispatch_p13::make_dispatch_registry_p13(true);
    if (!p13.consistent() || p13.uses_raw_v_dot4_i32_i8 ||
        p13.bpermute_rope_lds_bytes != 0U || p13.vopd_swiglu_lds_bytes != 0U ||
        mckp::select_phase13_rdna3_bpermute_rope_route(128U, 0U, true) !=
            mckp::KernelRoute::kGlimmerRdna3BpermuteRope ||
        mckp::select_phase13_rdna3_bpermute_rope_route(128U, 64U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase13_rdna3_vopd_swiglu_route(19968U, 0U, true) !=
            mckp::KernelRoute::kGlimmerRdna3VopdFusedSwiglu ||
        mckp::select_phase13_rdna3_vopd_swiglu_route(19968U, 128U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        p13_reg.q3k_q8_dot == nullptr ||
        p13_reg.q6k_q8_dot == nullptr ||
        p13_reg.fwht128_inplace == nullptr ||
        p13_reg.attn_score_d128 == nullptr ||
        p13_reg.softmax_inplace == nullptr) {
      std::cerr << "[FAIL] Phase 13 RDNA3 Bpermute/VOPD + AVX-512 dispatch check failed\n";
      return 1;
    }
  }
  // 17. Phase 14: Model-Agnostic AVX-512 (9 kernels) + RDNA3 Dual-Dot2 & BFE Q4_K
  {
    const auto p14_reg = asm_dispatch_p14::make_dispatch_registry_p14(true);
    const auto p14_rep = asm_dispatch_p14::run_phase14_asm_benchmark(p14_reg, 10U);
    if (!p14_rep.all_passed() || p14_rep.rows.size() != asm_dispatch_p14::kKernelCount) {
      std::cerr << "[FAIL] Phase 14 model-agnostic AVX-512 dispatch benchmark failed\n";
      return 1;
    }
    mckp::Phase14OptimizationSummary p14{};
    if (!p14.consistent() || p14.uses_raw_v_dot4_i32_i8 ||
        p14.dual_dot2_gemv_lds_bytes != 0U || p14.bfe_q4k_lds_bytes != 0U ||
        mckp::select_phase14_rdna3_dual_dot2_gemv_route(mckp::GgmlType::kF16, 1, 6656U, true) !=
            mckp::KernelRoute::kGlimmerRdna3VopdDualDot2Gemv ||
        mckp::select_phase14_rdna3_dual_dot2_gemv_route(mckp::GgmlType::kF16, 1, 6592U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase14_rdna3_dual_dot2_gemv_route(mckp::GgmlType::kQ4_K, 1, 6656U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase14_rdna3_bfe_q4k_route(mckp::GgmlType::kQ4_K, 1, 6656U, 0U, true) !=
            mckp::KernelRoute::kGlimmerRdna3BfeQ4kGemv ||
        mckp::select_phase14_rdna3_bfe_q4k_route(mckp::GgmlType::kQ4_K, 1, 6656U, 64U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase14_rdna3_bfe_q4k_route(mckp::GgmlType::kQ4_K, 1, 6400U, 0U, false) !=
            mckp::KernelRoute::kCpuFallback) {
      std::cerr << "[FAIL] Phase 14 RDNA3 Dual-Dot2 / BFE Q4_K dispatch check failed\n";
      return 1;
    }
  }
  // 18. Phase 15: Model-Agnostic AVX-512 (10 kernels) + RDNA3 BFE Q6_K & DPP Softmax
  {
    const auto p15_reg = asm_dispatch_p15::make_dispatch_registry_p15(true);
    const auto p15_rep = asm_dispatch_p15::run_phase15_asm_benchmark(p15_reg, 10U);
    if (!p15_rep.all_passed() || p15_rep.rows.size() != asm_dispatch_p15::kKernelCount) {
      std::cerr << "[FAIL] Phase 15 model-agnostic AVX-512 dispatch benchmark failed\n";
      return 1;
    }
    mckp::Phase15OptimizationSummary p15{};
    if (!p15.consistent() || p15.uses_raw_v_dot4_i32_i8 ||
        p15.bfe_q6k_block_bytes != 210U || p15.bfe_q6k_lds_bytes != 0U ||
        p15.dpp_softmax_wave_size != 32U || p15.dpp_softmax_lds_bytes != 0U ||
        mckp::select_phase15_rdna3_bfe_q6k_route(mckp::GgmlType::kQ6_K, 1, 6656U, 0U, true) !=
            mckp::KernelRoute::kGlimmerRdna3BfeQ6kGemv ||
        mckp::select_phase15_rdna3_bfe_q6k_route(mckp::GgmlType::kQ6_K, 1, 6656U, 64U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase15_rdna3_bfe_q6k_route(mckp::GgmlType::kQ4_K, 1, 6656U, 0U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase15_rdna3_bfe_q6k_route(mckp::GgmlType::kQ6_K, 1, 6400U, 0U, false) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase15_rdna3_dpp_softmax_route(128U, 0U, true) !=
            mckp::KernelRoute::kGlimmerRdna3DppWave32Softmax ||
        mckp::select_phase15_rdna3_dpp_softmax_route(128U, 64U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase15_rdna3_dpp_softmax_route(0U, 0U, true) !=
            mckp::KernelRoute::kCpuFallback) {
      std::cerr << "[FAIL] Phase 15 RDNA3 BFE Q6_K / DPP Softmax dispatch check failed\n";
      return 1;
    }
  }
  // 19. Phase 16: Model-Agnostic AVX-512 + RDNA3 BFE IQ4_XS & DPP LayerNorm+GELU
  {
    const auto p16_reg = asm_dispatch_p16::make_dispatch_registry_p16(true);
    const auto p16_rep = asm_dispatch_p16::run_phase16_asm_benchmark(p16_reg, 10U);
    if (!p16_rep.all_passed() || p16_rep.rows.size() != asm_dispatch_p16::kKernelCount) {
      std::cerr << "[FAIL] Phase 16 model-agnostic AVX-512 dispatch benchmark failed\n";
      return 1;
    }
    mckp::Phase16OptimizationSummary p16{};
    if (!p16.consistent() || p16.uses_raw_v_dot4_i32_i8 ||
        p16.bfe_iq4xs_block_bytes != 136U || p16.bfe_iq4xs_lds_bytes != 0U ||
        p16.dpp_ln_gelu_wave_size != 32U || p16.dpp_ln_gelu_lds_bytes != 0U ||
        mckp::select_phase16_rdna3_bfe_iq4xs_route(mckp::GgmlType::kIQ4_XS, 1, 6656U, 0U, true) !=
            mckp::KernelRoute::kGlimmerRdna3BfeIq4xsGemv ||
        mckp::select_phase16_rdna3_bfe_iq4xs_route(mckp::GgmlType::kIQ4_XS, 1, 6656U, 64U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase16_rdna3_bfe_iq4xs_route(mckp::GgmlType::kQ4_K, 1, 6656U, 0U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase16_rdna3_bfe_iq4xs_route(mckp::GgmlType::kIQ4_XS, 1, 6400U, 0U, false) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase16_rdna3_dpp_ln_gelu_route(128U, 0U, true) !=
            mckp::KernelRoute::kGlimmerRdna3DppLayerNormGelu ||
        mckp::select_phase16_rdna3_dpp_ln_gelu_route(128U, 64U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase16_rdna3_dpp_ln_gelu_route(0U, 0U, true) !=
            mckp::KernelRoute::kCpuFallback) {
      std::cerr << "[FAIL] Phase 16 RDNA3 BFE IQ4_XS / DPP LayerNorm+GELU dispatch check failed\n";
      return 1;
    }
  }
  // 20. Phase 17: Muse Glimmer 1.5 QK-Norm/GQA16/Gated-SWA AVX-512 + RDNA3
  {
    const auto p17_reg = asm_dispatch_p17::make_dispatch_registry_p17(true);
    const auto p17_rep = asm_dispatch_p17::run_phase17_asm_benchmark(p17_reg, 10U);
    if (!p17_rep.all_passed() || p17_rep.rows.size() != asm_dispatch_p17::kKernelCount) {
      std::cerr << "[FAIL] Phase 17 Glimmer 1.5 AVX-512 dispatch benchmark failed\n";
      return 1;
    }
    mckp::Phase17OptimizationSummary p17{};
    if (!p17.consistent() || p17.uses_raw_v_dot4_i32_i8 ||
        p17.qknorm_head_dim != 128U || p17.qknorm_elems_per_lane != 4U ||
        p17.qknorm_lds_bytes != 0U || p17.gated_swa_lds_bytes != 0U ||
        p17.swa_layers != 39U || p17.global_nope_layers != 13U ||
        p17.swa_ring_window != 4096U || p17.gated_swa_launches_saved != 39U ||
        mckp::select_phase17_rdna3_qknorm_gqa16_route(128U, 32U, 2U, 0U, true) !=
            mckp::KernelRoute::kGlimmerRdna3FusedQkNormRopeGqa16 ||
        mckp::select_phase17_rdna3_qknorm_gqa16_route(128U, 32U, 2U, 64U, true) !=
            mckp::KernelRoute::kCpuFallback ||
        mckp::select_phase17_rdna3_gated_swa_route(128U, 4096U, 32U, 2U, 0U, true) !=
            mckp::KernelRoute::kGlimmerRdna3FusedGatedAttnSwaDecode ||
        mckp::select_phase17_rdna3_gated_swa_route(128U, 3000U, 32U, 2U, 0U, true) !=
            mckp::KernelRoute::kCpuFallback) {
      std::cerr << "[FAIL] Phase 17 RDNA3 QK-Norm+RoPE / Gated-Attn SWA-4096 dispatch check failed\n";
      return 1;
    }
  }
  std::cout << "[PASS] strata-glimmer self-test: all 20 subsystem checks passed.\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  CliOptions opts;
  std::string err;
  if (!parse_cli(argc, argv, opts, err)) {
    std::cerr << "Error: " << err << "\n";
    return 1;
  }
  if (opts.help) {
    print_help();
    return 0;
  }
  if (opts.direct_answer && !opts.run_gpu) {
    std::cerr << "Error: --direct-answer requires --run-gpu\n";
    return 1;
  }
  if (opts.self_test) {
    return run_self_test();
  }
  if (opts.roofline) {
    const uint32_t ctx = opts.context_len.value_or(131072U);
    const bool allow_sparse = (opts.ffn_sparse_tau > 0.0f);
    auto knobs = strata::glimmer::roofline::recommend_max_speed_knobs(ctx, allow_sparse);
    if (opts.kv_turbo3) knobs.kv_quant = strata::glimmer::roofline::KvQuantKind::kTurbo3_0;
    else if (opts.kv_turbo4) knobs.kv_quant = strata::glimmer::roofline::KvQuantKind::kTurbo4_0;
    if (opts.lmhead_tiled_topk) knobs.lmhead_tiled_topk = true;
    const auto rep = strata::glimmer::roofline::simulate_rx7800xt_roofline(knobs, ctx);
    const strata::glimmer::mckp::Phase8OptimizationSummary p8{};
    std::cout << strata::glimmer::roofline::format_roofline_report(rep)
              << "  Phase 8 LM-Head:  " << (p8.lmhead_full_logits_bytes / 1024U)
              << " KiB logits -> " << p8.lmhead_tiled_out_bytes
              << " B top-1 tile output (" << p8.lmhead_tiled_max_wgs << " WGs)\n"
              << "  Phase 8 FFN Down: " << p8.ffn_down_superblocks
              << " super-blocks gated by uint64_t[" << p8.ffn_down_mask_words << "] mask\n";
    return 0;
  }
  if (opts.mckp_calibrate) {
    const auto prof = strata::glimmer::quant_cal::build_glimmer_default_sensitivity_profile();
    const uint64_t budget_12_5g = static_cast<uint64_t>(12.5 * 1024.0 * 1024.0 * 1024.0);
    const auto alloc = strata::glimmer::quant_cal::solve_mckp_bit_allocation(prof, budget_12_5g);
    const strata::glimmer::mckp::Phase9OptimizationSummary p9{};
    std::cout << strata::glimmer::quant_cal::format_mckp_allocation_report(alloc)
              << "  Phase 9 Prefill Tile: BM=" << p9.prefill_tile_bm
              << " BN=" << p9.prefill_tile_bn
              << " BK=" << p9.prefill_tile_bk
              << " LDS_PAD=+" << p9.prefill_lds_pad_half << " half\n"
              << "  Phase 9 FlashAttn-2:  head_dim=" << p9.flash_head_dim
              << " SWA=" << p9.flash_swa_window
              << " | RoPE chunk<=" << p9.rope_max_prefill_chunk << "\n";
    return (alloc.feasible && p9.consistent()) ? 0 : 1;
  }
  if (opts.microbench) {
    const strata::glimmer::mckp::Phase10OptimizationSummary p10{};
    const auto pa_route = strata::glimmer::mckp::select_phase10_paged_attn_decode_gqa16_route(
        p10.paged_attn_head_dim, p10.paged_attn_page_tokens, 32U, 2U, true);
    const auto lora_route = strata::glimmer::mckp::select_phase10_batched_lora_sgmv_q8_route(
        16, p10.lora_sgmv_max_rank, strata::glimmer::GlimmerConfig::kHiddenSize, true);
    const auto grm_route = strata::glimmer::mckp::select_phase10_grammar_bitmask_apply_route(
        p10.grammar_vocab_size, p10.grammar_bitmask_words, true);
    const auto report = strata::glimmer::microbench::run_phase10_host_microbench(20U);
    std::cout << strata::glimmer::microbench::format_microbench_report(report)
              << "\nPhase 10 Kernel Routes (gfx1101, Wave32, 60 CUs)\n"
              << "  PagedAttn v2:   head_dim=" << p10.paged_attn_head_dim
              << " page=" << p10.paged_attn_page_tokens
              << " GQA=" << p10.paged_attn_gqa_ratio << ":1"
              << " route=" << static_cast<int>(pa_route)
              << " (flag=" << (opts.paged_attn ? "ON" : "OFF") << ")\n"
              << "  Batched LoRA:   max_rank=" << p10.lora_sgmv_max_rank
              << " LDS=256 B (s_mid[64])"
              << " route=" << static_cast<int>(lora_route)
              << " (flag=" << (opts.batched_lora ? "ON" : "OFF") << ")\n"
              << "  Grammar Mask:   vocab=" << p10.grammar_vocab_size
              << " words=" << p10.grammar_bitmask_words
              << " (" << (p10.grammar_bitmask_words * 8U) << " B)"
              << " route=" << static_cast<int>(grm_route)
              << " (flag=" << (opts.json_grammar ? "ON" : "OFF") << ")\n"
              << "  Graph Buckets:  " << (opts.graph_buckets ? "ON" : "OFF") << "\n\n"
              << strata::glimmer::microbench::format_rocm10_2_build_recipe();
    return (p10.consistent() && report.all_passed) ? 0 : 1;
  }
  if (opts.asm_bench) {
    const auto caps = strata::glimmer::asm_dispatch::detect_cpu_isa();
    const auto reg = strata::glimmer::asm_dispatch::make_dispatch_registry(true, caps);
    const auto rep = strata::glimmer::asm_dispatch::run_phase11_asm_vs_cpp_benchmark(reg, 400U);
    const auto occ = strata::glimmer::rdna3_isa::audit_rdna3_isa_kernel(64U, 48U, 2816U, 4U);
    const strata::glimmer::mckp::Phase11OptimizationSummary p11{};
    std::cout << strata::glimmer::asm_dispatch::format_phase11_asm_bench_report(rep)
              << "\nPhase 11 RDNA3 ISA Occupancy Audit (gfx1101, 60 CUs, 4 SIMDs/CU)\n"
              << "  WMMA ISA (64 VGPRs -> " << occ.rounded_vgprs
              << " granule, 2816 B LDS): " << occ.active_waves_per_simd
              << " waves/SIMD (" << occ.active_waves_gpu << " waves/GPU)\n"
              << "  VOPD Dual-FMAC GEMV: K=" << p11.vopd_gemv_k_dim
              << " (0 B LDS) | Swizzle RMSNorm: 0 B LDS | Raw v_dot4_i32_i8: NONE\n";
    bool all_rows_ok = !rep.rows.empty();
    for (const auto& r : rep.rows) { all_rows_ok = all_rows_ok && r.passed; }
    return (all_rows_ok && occ.valid && p11.consistent()) ? 0 : 1;
  }
  if (opts.serve_pipeline_bench) {
    strata::glimmer::serving_p11::OpenAiServingPipeline pipe{};
    for (uint32_t i = 0; i < 8U; ++i) {
      strata::glimmer::serving_p11::ServingRequest req{};
      req.request_id = i + 1U;
      req.model = "muse-glimmer-1.5-30b";
      req.prompt_tokens = std::vector<int>(150U, 42);
      req.max_tokens = 24U;
      req.json_object_mode = (i % 2U == 0U);
      req.adapter_id = (i < 2U) ? static_cast<int32_t>(i) : -1;
      req.shared_prefix_parent_id = (i >= 1U && i <= 3U) ? 1U : 0U;
      if (!pipe.submit_request(req)) {
        std::cerr << "[FAIL] Phase 11 serving pipeline submit failed for req " << req.request_id << "\n";
        return 1;
      }
    }
    uint32_t steps = 0U;
    while (pipe.has_pending_work() && steps < 256U) {
      (void)pipe.step_decode_batch();
      ++steps;
    }
    const auto st = pipe.stats();
    std::cout << "Phase 11 OpenAI Serving Pipeline Benchmark (ContinuousBatch + PagedAttn CoW + JSON FSM + Graph Buckets + SSE)\n"
              << "  Steps: " << steps
              << " | Completed: " << st.completed_requests << "/" << st.total_requests
              << " | JSON Valid: " << st.json_requests_valid
              << " | CoW Forks: " << st.cow_forks_performed << "\n"
              << "  HIP Graph Hit Rate: " << (st.graph_bucket_hit_rate * 100.0) << "%"
              << " | Leaked KV Pages: " << st.leaked_kv_pages
              << " | Total SSE Frames: " << st.total_sse_frames << "\n";
    return (st.completed_requests == 8U && st.leaked_kv_pages == 0U && st.json_requests_valid == 4U) ? 0 : 1;
  }
  if (opts.asm_bench_512) {
    const auto rep = strata::glimmer::asm_dispatch512::run_phase12_3tier_asm_benchmark(200U);
    const strata::glimmer::mckp::Phase12OptimizationSummary p12{};
    std::cout << strata::glimmer::asm_dispatch512::format_phase12_3tier_report(rep)
              << "\nPhase 12 RDNA3 DPP+Dot2 Audit\n"
              << "  Dot2 FP16 GEMV: K=" << p12.dot2_gemv_k_dim
              << " (" << p12.dot2_fp16_per_wave_cycle << " FP16/cyc/Wave32, 0 B LDS)\n"
              << "  DPP Online Softmax: tile=" << p12.dpp_softmax_vocab_tile
              << " (0 B LDS) | Raw v_dot4_i32_i8: NONE\n";
    bool all_rows_ok = !rep.rows.empty();
    for (const auto& r : rep.rows) { all_rows_ok = all_rows_ok && r.passed; }
    return (all_rows_ok && p12.consistent()) ? 0 : 1;
  }
  if (opts.http_router_test) {
    strata::glimmer::http_p12::GlimmerOpenAiHttpRouter router;
    const auto r_health = router.handle_request({"GET", "/health", 0U, ""});
    const auto r_models = router.handle_request({"GET", "/v1/models", 0U, ""});
    const auto r_405 = router.handle_request({"GET", "/v1/chat/completions", 0U, ""});
    const std::string sse_body =
        "{\"model\":\"muse-glimmer-1.5-30b\",\"max_tokens\":12,\"stream\":true,"
        "\"response_format\":{\"type\":\"json_object\"},"
        "\"messages\":[{\"role\":\"user\",\"content\":\"Return JSON\"}]}";
    const auto r_sse = router.handle_request(
        {"POST", "/v1/chat/completions", sse_body.size(), sse_body});
    const auto r_metrics = router.handle_request({"GET", "/metrics", 0U, ""});
    const bool ok = (r_health.status_code == 200) &&
                    (r_models.status_code == 200) &&
                    (r_405.status_code == 405) &&
                    (r_sse.status_code == 200) &&
                    r_sse.is_sse &&
                    !r_sse.sse_frames.empty() &&
                    (r_sse.sse_frames.back() == "data: [DONE]\n\n") &&
                    (r_metrics.status_code == 200) &&
                    (r_metrics.body.find("glimmer_leaked_kv_pages 0") != std::string::npos);
    std::cout << "Phase 12 OpenAI HTTP/1.1+SSE Live Router Test: " << (ok ? "PASS" : "FAIL")
              << " | /health=" << r_health.status_code
              << " | /v1/models=" << r_models.status_code
              << " | GET /v1/chat/completions=" << r_405.status_code
              << " | POST SSE=" << r_sse.status_code
              << " (" << r_sse.sse_frames.size() << " frames)"
              << " | /metrics=" << r_metrics.status_code << "\n";
    return ok ? 0 : 1;
  }
  if (opts.asm_bench_p13) {
    const auto rep = strata::glimmer::asm_dispatch_p13::run_phase13_asm_benchmark(200U);
    const strata::glimmer::mckp::Phase13OptimizationSummary p13{};
    std::cout << strata::glimmer::asm_dispatch_p13::format_phase13_asm_report(rep)
              << "\nPhase 13 RDNA3 Bpermute RoPE + VOPD SwiGLU Audit\n"
              << "  Bpermute RoPE: HEAD_DIM=" << p13.bpermute_rope_head_dim
              << " (0 B LDS, lane^1 involution)\n"
              << "  VOPD Fused SwiGLU: FFN_DIM=" << p13.vopd_swiglu_ffn_dim
              << " (" << p13.vopd_swiglu_elems_per_lane << " elems/lane, 0 B LDS) | Raw v_dot4_i32_i8: NONE\n";
    bool all_rows_ok = !rep.rows.empty();
    for (const auto& r : rep.rows) { all_rows_ok = all_rows_ok && r.passed; }
    return (all_rows_ok && p13.consistent()) ? 0 : 1;
  }
  if (opts.asm_bench_p14) {
    const auto reg = strata::glimmer::asm_dispatch_p14::make_dispatch_registry_p14(true);
    const auto rep = strata::glimmer::asm_dispatch_p14::run_phase14_asm_benchmark(reg, 200U);
    std::cout << strata::glimmer::asm_dispatch_p14::format_phase14_asm_report(rep);
    const strata::glimmer::mckp::Phase14OptimizationSummary p14{};
    const auto dot2_route = strata::glimmer::mckp::select_phase14_rdna3_dual_dot2_gemv_route(
        strata::glimmer::mckp::GgmlType::kF16, 1, p14.dual_dot2_gemv_k_dim, true);
    const auto bfe_route = strata::glimmer::mckp::select_phase14_rdna3_bfe_q4k_route(
        strata::glimmer::mckp::GgmlType::kQ4_K, 1, p14.bfe_q4k_k_dim, p14.bfe_q4k_lds_bytes, true);
    std::cout << "\nPhase 14 RDNA3 Dual-Dot2 + Hardware-BFE Q4_K Audit (gfx1101, Wave32, ROCm 10.2)\n"
              << "  Dual-Dot2 GEMV: K=" << p14.dual_dot2_gemv_k_dim
              << " (" << p14.dual_dot2_fp16_per_wave_cycle << " FP16 ops/cyc/Wave32, 0 B LDS)"
              << " | route=" << static_cast<int>(dot2_route) << "\n"
              << "  BFE Q4_K GEMV:  K=" << p14.bfe_q4k_k_dim
              << " (block=" << p14.bfe_q4k_block_bytes << " B, 0 B LDS)"
              << " | route=" << static_cast<int>(bfe_route)
              << " | Raw v_dot4_i32_i8: NONE\n";
    return (rep.all_passed() &&
            p14.consistent() &&
            dot2_route == strata::glimmer::mckp::KernelRoute::kGlimmerRdna3VopdDualDot2Gemv &&
            bfe_route == strata::glimmer::mckp::KernelRoute::kGlimmerRdna3BfeQ4kGemv)
               ? 0
               : 1;
  }
  if (opts.asm_bench_p15) {
    const auto reg = strata::glimmer::asm_dispatch_p15::make_dispatch_registry_p15(true);
    const auto rep = strata::glimmer::asm_dispatch_p15::run_phase15_asm_benchmark(reg, 200U);
    std::cout << strata::glimmer::asm_dispatch_p15::format_phase15_asm_report(rep);
    const strata::glimmer::mckp::Phase15OptimizationSummary p15{};
    const auto q6k_route = strata::glimmer::mckp::select_phase15_rdna3_bfe_q6k_route(
        strata::glimmer::mckp::GgmlType::kQ6_K, 1, p15.bfe_q6k_k_dim, p15.bfe_q6k_lds_bytes, true);
    const auto softmax_route = strata::glimmer::mckp::select_phase15_rdna3_dpp_softmax_route(
        p15.dpp_softmax_wave_size, p15.dpp_softmax_lds_bytes, true);
    std::cout << "\nPhase 15 RDNA3 Hardware-BFE Q6_K + DPP Softmax Audit (gfx1101, Wave32, ROCm 10.2)\n"
              << "  BFE Q6_K GEMV:  K=" << p15.bfe_q6k_k_dim
              << " (block=" << p15.bfe_q6k_block_bytes << " B, 0 B LDS)"
              << " | route=" << static_cast<int>(q6k_route) << "\n"
              << "  DPP Softmax:    wave=" << p15.dpp_softmax_wave_size
              << " (arbitrary N tiled online-softmax, 0 B LDS)"
              << " | route=" << static_cast<int>(softmax_route)
              << " | Raw v_dot4_i32_i8: NONE\n";
    return (rep.all_passed() &&
            p15.consistent() &&
            q6k_route == strata::glimmer::mckp::KernelRoute::kGlimmerRdna3BfeQ6kGemv &&
            softmax_route == strata::glimmer::mckp::KernelRoute::kGlimmerRdna3DppWave32Softmax)
               ? 0
               : 1;
  }
  if (opts.asm_bench_p16) {
    const auto reg = strata::glimmer::asm_dispatch_p16::make_dispatch_registry_p16(true);
    const auto rep = strata::glimmer::asm_dispatch_p16::run_phase16_asm_benchmark(reg, 200U);
    std::cout << strata::glimmer::asm_dispatch_p16::format_phase16_asm_report(rep);
    const strata::glimmer::mckp::Phase16OptimizationSummary p16{};
    const auto iq4xs_route = strata::glimmer::mckp::select_phase16_rdna3_bfe_iq4xs_route(
        strata::glimmer::mckp::GgmlType::kIQ4_XS, 1, p16.bfe_iq4xs_k_dim, p16.bfe_iq4xs_lds_bytes, true);
    const auto ln_gelu_route = strata::glimmer::mckp::select_phase16_rdna3_dpp_ln_gelu_route(
        p16.dpp_ln_gelu_wave_size, p16.dpp_ln_gelu_lds_bytes, true);
    std::cout << "\nPhase 16 RDNA3 Hardware-BFE IQ4_XS + DPP LayerNorm+GELU Audit (gfx1101, Wave32, ROCm 10.2)\n"
              << "  BFE IQ4_XS GEMV:    K=" << p16.bfe_iq4xs_k_dim
              << " (block=" << p16.bfe_iq4xs_block_bytes << " B, 0 B LDS)"
              << " | route=" << static_cast<int>(iq4xs_route) << "\n"
              << "  DPP LayerNorm+GELU: wave=" << p16.dpp_ln_gelu_wave_size
              << " (N==32 fast + arbitrary N tiled, 0 B LDS)"
              << " | route=" << static_cast<int>(ln_gelu_route)
              << " | Raw v_dot4_i32_i8: NONE\n";
    return (rep.all_passed() &&
            p16.consistent() &&
            iq4xs_route == strata::glimmer::mckp::KernelRoute::kGlimmerRdna3BfeIq4xsGemv &&
            ln_gelu_route == strata::glimmer::mckp::KernelRoute::kGlimmerRdna3DppLayerNormGelu)
               ? 0
               : 1;
  }
  if (opts.asm_bench_p17) {
    const auto reg = strata::glimmer::asm_dispatch_p17::make_dispatch_registry_p17(true);
    const auto rep = strata::glimmer::asm_dispatch_p17::run_phase17_asm_benchmark(reg, 200U);
    std::cout << strata::glimmer::asm_dispatch_p17::format_phase17_asm_report(rep);
    const strata::glimmer::mckp::Phase17OptimizationSummary p17{};
    const auto qknorm_route = strata::glimmer::mckp::select_phase17_rdna3_qknorm_gqa16_route(
        p17.qknorm_head_dim, p17.qknorm_num_q_heads, p17.qknorm_num_kv_heads,
        p17.qknorm_lds_bytes, true);
    const auto gated_swa_route = strata::glimmer::mckp::select_phase17_rdna3_gated_swa_route(
        p17.qknorm_head_dim, p17.swa_ring_window, p17.qknorm_num_q_heads,
        p17.qknorm_num_kv_heads, p17.gated_swa_lds_bytes, true);
    std::cout << "\nPhase 17 RDNA3 QK-Norm+RoPE (GQA 16:1) + Gated-Attn SWA-4096 Audit (gfx1101, Wave32, ROCm 10.2)\n"
              << "  QK-Norm+RoPE GQA16: D=" << p17.qknorm_head_dim
              << " (" << p17.qknorm_num_q_heads << "Q+" << p17.qknorm_num_kv_heads << "KV, "
              << p17.qknorm_elems_per_lane << " elems/lane, "
              << p17.swa_layers << " SWA RoPE / " << p17.global_nope_layers << " Global NoPE, 0 B LDS)"
              << " | route=" << static_cast<int>(qknorm_route) << "\n"
              << "  Gated-Attn SWA:     window=" << p17.swa_ring_window
              << " (GQA " << p17.gated_swa_gqa_ratio << ":1, -"
              << p17.gated_swa_launches_saved << " launches/tok, 0 B LDS)"
              << " | route=" << static_cast<int>(gated_swa_route)
              << " | Raw v_dot4_i32_i8: NONE\n";
    return (rep.all_passed() &&
            p17.consistent() &&
            qknorm_route == strata::glimmer::mckp::KernelRoute::kGlimmerRdna3FusedQkNormRopeGqa16 &&
            gated_swa_route == strata::glimmer::mckp::KernelRoute::kGlimmerRdna3FusedGatedAttnSwaDecode)
               ? 0
               : 1;
  }
  if (opts.bench) {
    strata::glimmer::bench::BenchConfig bcfg{};
    bcfg.prompt_len = opts.bench_prompt;
    bcfg.gen_tokens = opts.bench_gen;
    bcfg.repeat = opts.bench_repeat;
    bcfg.enable_dflash2 = opts.dflash2.value_or(true);
    const auto rep = strata::glimmer::bench::run_synthetic_bench(bcfg);
    std::cout << (opts.bench_json ? strata::glimmer::bench::format_bench_json(rep)
                                  : strata::glimmer::bench::format_bench_human(rep));
    return rep.ok ? 0 : 1;
  }

  if (opts.run_gpu) {
    const auto w8_11 = strata::glimmer::w7_hotpath::probe_w8_w11_arm_status();
    const int32_t active_arms = strata::glimmer::w7_hotpath::count_active_w8_w11_arms(w8_11);
    const uint32_t mall_group_m = strata::glimmer::w7_hotpath::mall_recommend_group_m_w7(
        64U, 64U, 1024ULL * 1024ULL);
    std::cout << "[W7-W11] dispatch_master=" << (w8_11.master_enabled ? 1 : 0)
              << " active_arms=" << active_arms << "/"
              << strata::glimmer::w7_hotpath::kW8ToW11HeaderCount
              << " mall_group_m=" << mall_group_m << "\n";
    strata::glimmer::e2e::E2ERunRequest req{};
    req.model_path = opts.model_path;
    req.dflash_model_path = opts.dflash_model_path;
    req.direct_answer = opts.direct_answer;
    if (opts.direct_answer) {
      strata::glimmer::ReasoningEffort effort{};
      if (!strata::glimmer::parse_reasoning_effort(opts.effort_str, effort, &err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
      }
      req.prompt_text = strata::glimmer::render_direct_answer_prompt(opts.prompt_text, effort);
    } else {
      req.prompt_text = opts.prompt_text;
    }
    req.max_ctx = opts.context_len.value_or(4096U);
    req.max_tokens = opts.max_tokens;
    req.repeat = opts.e2e_repeat;
    req.verify_gpu_cpu = opts.verify_gpu_cpu;
    for (const auto& ad : opts.adapters) {
      if (ad.kind == "lora") req.loras.emplace_back(ad.path, ad.scale);
    }
    return strata::glimmer::e2e::run_e2e_gpu_cli(req);
  }

  if (opts.serve && !opts.model_path.empty()) {
    strata::glimmer::e2e::E2EServeRequest sreq{};
    sreq.model_path = opts.model_path;
    sreq.dflash_model_path = opts.dflash_model_path;
    sreq.host = opts.host;
    sreq.port = opts.port;
    sreq.max_ctx = opts.context_len.value_or(262144U);
    for (const auto& ad : opts.adapters) {
      if (ad.kind == "lora") sreq.loras.emplace_back(ad.path, ad.scale);
    }
    return strata::glimmer::e2e::run_e2e_gpu_serve(sreq);
  }

  if (!opts.inspect_gguf_path.empty()) {
    strata::glimmer::GlimmerGgufSummary summary;
    if (!strata::glimmer::inspect_glimmer_gguf(opts.inspect_gguf_path, summary, err)) {
      std::cerr << "Error inspecting GGUF: " << err << "\n";
      return 1;
    }
    std::cout << "GGUF v" << summary.version
              << " | arch=" << summary.architecture
              << " | layers=" << summary.parsed_config.num_layers
              << " | hidden=" << summary.parsed_config.hidden_size
              << " | tensors=" << summary.tensor_count << "\n";
    return 0;
  }

  const auto hw = resolve_hw(opts.gpu_target);
  const strata::glimmer::GlimmerPreset active_preset =
      opts.preset.value_or(strata::glimmer::GlimmerPreset::kCustom);

  strata::glimmer::mem::PlanRequest req{};
  const uint32_t default_ctx =
      (active_preset == strata::glimmer::GlimmerPreset::kMagnitudeIq3Xxs || !opts.preset.has_value())
          ? 131072U
          : 32768U;
  const uint32_t ctx = opts.context_len.value_or(default_ctx);

  bool has_lora = false;
  bool has_cv = false;
  for (const auto& a : opts.adapters) {
    if (a.kind == "lora" && a.enabled) has_lora = true;
    if (a.kind == "control_vector" && a.enabled) has_cv = true;
  }

  if (active_preset == strata::glimmer::GlimmerPreset::kMagnitudeIq3Xxs) {
    req = strata::glimmer::mem::preset_7800xt_magnitude_iq3xxs(
        ctx, /*enable_dflash2=*/true, /*enable_lora=*/true, /*enable_cv=*/true,
        opts.no_mmproj_offload);
  } else if (active_preset == strata::glimmer::GlimmerPreset::kKldqQ3km) {
    req = strata::glimmer::mem::preset_7800xt_kldq_q3km(
        ctx, /*enable_lora=*/true, /*enable_cv=*/true, opts.no_mmproj_offload);
  } else if (active_preset == strata::glimmer::GlimmerPreset::kKldqIq3sDflash) {
    req = strata::glimmer::mem::preset_7800xt_kldq_iq3s_dflash_q40(
        ctx, /*enable_lora=*/true, /*enable_cv=*/true);
  } else if (active_preset == strata::glimmer::GlimmerPreset::kUnslothQ3kxl) {
    req = strata::glimmer::mem::preset_7800xt_unsloth_ud_q3kxl_mmproj_cpu(
        ctx, has_lora, has_cv);
  } else if (active_preset == strata::glimmer::GlimmerPreset::kAuto) {
    const auto pm = (opts.mode == strata::glimmer::GlimmerMode::kCoder)
                        ? strata::glimmer::mem::ProfileMode::kCoder
                        : strata::glimmer::mem::ProfileMode::kChat;
    req = strata::glimmer::mem::build_7800xt_auto_profile(pm, ctx, opts.no_mmproj_offload);
  } else {
    strata::glimmer::mem::WeightQuant quant = strata::glimmer::mem::WeightQuant::kMagnitudeIq3Xxs;
    if (opts.quant_name.has_value()) {
      if (!strata::glimmer::mem::parse_weight_quant(*opts.quant_name, quant)) {
        std::cerr << "Error: unknown --quant " << *opts.quant_name << "\n";
        return 1;
      }
    }
    req.quant = quant;
    req.context_len = ctx;
    req.dflash2 = opts.dflash2.value_or(true) ? strata::glimmer::mem::Residency::kGpuVram
                                              : strata::glimmer::mem::Residency::kDisabled;
    req.vision = (opts.vision_mode == strata::glimmer::vision::VisionMode::kAuto)
                     ? strata::glimmer::mem::Residency::kAuto
                 : (opts.vision_mode == strata::glimmer::vision::VisionMode::kGpu)
                     ? strata::glimmer::mem::Residency::kGpuVram
                 : (opts.vision_mode == strata::glimmer::vision::VisionMode::kCpuOffload)
                     ? strata::glimmer::mem::Residency::kPinnedHostRam
                     : strata::glimmer::mem::Residency::kDisabled;
    req.lora = has_lora ? strata::glimmer::mem::Residency::kGpuVram
                        : strata::glimmer::mem::Residency::kDisabled;
    req.control_vector = has_cv ? strata::glimmer::mem::Residency::kGpuVram
                                : strata::glimmer::mem::Residency::kDisabled;
  }

  // Apply explicit CLI overrides on top of preset
  if (opts.quant_name.has_value() && opts.preset.has_value()) {
    if (!strata::glimmer::mem::parse_weight_quant(*opts.quant_name, req.quant)) {
      std::cerr << "Error: unknown --quant " << *opts.quant_name << "\n";
      return 1;
    }
  }
  if (opts.dflash2.has_value()) {
    req.dflash2 = *opts.dflash2 ? strata::glimmer::mem::Residency::kGpuVram
                                : strata::glimmer::mem::Residency::kDisabled;
    if (!opts.dflash_model_path.empty()) {
      const bool is_q4k =
          (opts.dflash_model_path.find("Q4_K") != std::string::npos) ||
          (opts.dflash_model_path.find("q4_k") != std::string::npos);
      req.dflash2_bytes = is_q4k ? strata::glimmer::mem::kDFlash2Q4_KBytes
                                 : strata::glimmer::mem::kDFlash2Q4_0Bytes;
    }
  }
  if (opts.embd_quant.has_value()) {
    req.token_embd_bytes = strata::glimmer::mem::embed_bytes(*opts.embd_quant);
  } else if (!opts.model_path.empty()) {
    std::string mp_low = opts.model_path;
    for (char& ch : mp_low) {
      if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (mp_low.find("embd-q6_k") != std::string::npos ||
        mp_low.find("embd_q6_k") != std::string::npos ||
        mp_low.find("embd-q6k") != std::string::npos ||
        mp_low.find("q6_k_embd") != std::string::npos) {
      req.token_embd_bytes = strata::glimmer::mem::ModelParams::kEmbedQ6KBytes;
    } else if (mp_low.find("embd-q8_0") != std::string::npos ||
               mp_low.find("embd_q8_0") != std::string::npos ||
               mp_low.find("embd-q8") != std::string::npos ||
               mp_low.find("q8_0_embd") != std::string::npos) {
      req.token_embd_bytes = strata::glimmer::mem::ModelParams::kEmbedQ8_0Bytes;
    } else if (mp_low.find("embd-q4_k") != std::string::npos ||
               mp_low.find("embd_q4_k") != std::string::npos ||
               mp_low.find("embd-q4k") != std::string::npos ||
               mp_low.find("q4_k_embd") != std::string::npos) {
      req.token_embd_bytes = strata::glimmer::mem::ModelParams::kEmbedQ4KBytes;
    }
  }
  if (opts.embd_explicit) {
    req.token_embd = opts.embd_mode;
    if (req.token_embd_bytes == 0ULL && req.quant != strata::glimmer::mem::WeightQuant::kKldqIq3S) {
      req.token_embd_bytes = strata::glimmer::mem::ModelParams::kEmbedBf16Bytes;
    }
  }
  if (opts.vision_explicit || opts.vision_mode != strata::glimmer::vision::VisionMode::kDisabled) {
    req.vision = (opts.vision_mode == strata::glimmer::vision::VisionMode::kDisabled)
                     ? strata::glimmer::mem::Residency::kDisabled
                 : (opts.vision_mode == strata::glimmer::vision::VisionMode::kAuto)
                     ? strata::glimmer::mem::Residency::kAuto
                 : (opts.vision_mode == strata::glimmer::vision::VisionMode::kGpu)
                     ? strata::glimmer::mem::Residency::kGpuVram
                     : strata::glimmer::mem::Residency::kPinnedHostRam;
  }
  if (opts.kv_type_explicit) {
    strata::glimmer::mem::KvFormat kf{};
    strata::glimmer::mem::KvFormat vf{};
    if (!parse_kv_fmt(opts.kv_type_k, kf) || !parse_kv_fmt(opts.kv_type_v, vf)) {
      std::cerr << "Error: invalid -ctk/-ctv KV format\n";
      return 1;
    }
    if (kf == vf) {
      req.global_kv_fmt = kf;
    } else if (kf == strata::glimmer::mem::KvFormat::kQ8_0 &&
               vf == strata::glimmer::mem::KvFormat::kQ4_0) {
      req.global_kv_fmt = strata::glimmer::mem::KvFormat::kK8V4;
    } else {
      std::cerr << "Error: unsupported asymmetric -ctk/-ctv pair (" << opts.kv_type_k
                << " / " << opts.kv_type_v << "; supported asymmetric pair is q8_0/q4_0)\n";
      return 1;
    }
  }

  const std::string effort_str =
      opts.effort_str.value_or(
          (opts.mode == strata::glimmer::GlimmerMode::kChat) ? "medium" : "xhigh");
  strata::glimmer::ReasoningEffort effort = strata::glimmer::ReasoningEffort::kXHigh;
  if (!strata::glimmer::parse_reasoning_effort(effort_str, effort, &err)) {
    std::cerr << "Error: " << err << "\n";
    return 1;
  }

  const auto plan = strata::glimmer::mem::plan_0ssd(hw, req);
  strata::glimmer::offload::StepTelemetry step_tel{};
  if(opts.pcie_plan_gbps>0.0) {
    const uint64_t layer_bytes=strata::glimmer::mem::layer_bytes_exact(req.quant);
    step_tel.bounded_dma_timeline=true;
    step_tel.ema_h2d_ms_per_layer=strata::common::pcie_transfer_us(layer_bytes,opts.pcie_plan_gbps,4.0)/1000.0;
    step_tel.staging_slots=layer_bytes?static_cast<uint32_t>(std::min<uint64_t>(2U,plan.vram_margin/layer_bytes)):0U;
  }
  const auto m1_sched = strata::glimmer::offload::build_hybrid_dispatch_plan(plan.gpu_layers, 1,step_tel);
  const auto m16_sched = strata::glimmer::offload::build_hybrid_dispatch_plan(plan.gpu_layers, 16,step_tel);

  if (opts.strata_manifest || opts.serve) {
    strata::glimmer::ServeConfig scfg;
    scfg.hardware = hw;
    scfg.plan_req = req;
    scfg.preset = active_preset;
    scfg.mode = opts.mode;
    scfg.default_effort = effort;
    scfg.dflash2_enabled = (req.dflash2 != strata::glimmer::mem::Residency::kDisabled);
    scfg.flash_attn = opts.flash_attn;
    scfg.kv_type_k = opts.kv_type_k;
    scfg.kv_type_v = opts.kv_type_v;
    scfg.dflash_model_path = opts.dflash_model_path;
    scfg.sampling = opts.sampling;
    scfg.initial_adapters = opts.adapters;
    strata::glimmer::GlimmerHttpRouter router(scfg);
    if (opts.strata_manifest) {
      std::cout << router.handle("GET", "/v1/status").body << "\n";
      return 0;
    }
    static volatile std::sig_atomic_t g_stop_signal = 0;
    auto sig_handler = [](int) { g_stop_signal = 1; };
    std::signal(SIGINT, sig_handler);
    std::signal(SIGTERM, sig_handler);
    strata::glimmer::http::PosixServerConfig pcfg{};
    pcfg.host = opts.host;
    pcfg.port = opts.port;
    strata::glimmer::http::GlimmerPosixHttpServer server(router, pcfg);
    if (!server.bind_and_listen(err)) {
      std::cerr << "Error: " << err << "\n";
      return 1;
    }
    std::cout << "strata-glimmer listening on http://" << opts.host << ":"
              << server.bound_port() << " (Ctrl+C to stop)\n";
    server.serve_loop(&g_stop_signal);
    server.stop_and_close();
    return 0;
  }

  const char* gkv_name =
      (req.global_kv_fmt == strata::glimmer::mem::KvFormat::kQ8_0)   ? "Q8_0"
      : (req.global_kv_fmt == strata::glimmer::mem::KvFormat::kK8V4) ? "K8V4"
      : (req.global_kv_fmt == strata::glimmer::mem::KvFormat::kQ4_0) ? "Q4_0"
      : (req.global_kv_fmt == strata::glimmer::mem::KvFormat::kQ4_1) ? "Q4_1"
                                                                     : "FP16";

  if(opts.pcie_plan_gbps>0.0)
    std::cout << "[plan-only] H2D input=" << opts.pcie_plan_gbps << " GB/s, stage_slots=" << step_tel.staging_slots
              << ", est_layer_ms=" << step_tel.ema_h2d_ms_per_layer
              << ", M1 estimated step ms=" << m1_sched.est_step_ms
              << ", M16 estimated step ms=" << m16_sched.est_step_ms << " (not a GPU measurement)\n";
  std::cout << "Muse Glimmer 1.5 30B 0-SSD Plan (" << hw.name << ", " << hw.arch << ")\n"
            << "  Preset/Mode:  " << strata::glimmer::preset_name(active_preset)
            << " / " << strata::glimmer::mode_name(opts.mode)
            << " | FlashAttn: " << (opts.flash_attn ? "ON" : "OFF") << "\n"
            << "  Quant:        " << strata::glimmer::mem::get_quant_spec(req.quant).name
            << " | Context: " << req.context_len
            << " | Effort: " << effort_str
            << " (Reasoning strength: " << strata::glimmer::to_reasoning_strength(effort) << ")\n"
            << "  Feasible:     " << (plan.feasible ? "YES" : "NO")
            << " | Layers: " << plan.gpu_layers << "/52 VRAM, " << plan.ram_layers
            << "/52 Pinned DDR5\n"
            << "  VRAM:         " << (plan.vram_used / strata::glimmer::mem::kMiB) << " / "
            << (plan.vram_usable / strata::glimmer::mem::kMiB) << " MiB (margin: +"
            << (plan.vram_margin / strata::glimmer::mem::kMiB) << " MiB)\n"
            << "  Adapters:     " << (plan.adapter_vram_bytes / strata::glimmer::mem::kMiB)
            << " MiB VRAM | DFlash-2: "
            << (req.dflash2 == strata::glimmer::mem::Residency::kGpuVram ? "VRAM" : "OFF")
            << " | mmproj: "
            << (plan.resolved_vision == strata::glimmer::mem::Residency::kGpuVram        ? "GPU-VRAM"
                : plan.resolved_vision == strata::glimmer::mem::Residency::kPinnedHostRam ? "CPU-RAM"
                                                                                          : "OFF")
            << " | token_embd: "
            << (plan.resolved_token_embd == strata::glimmer::mem::Residency::kGpuVram        ? "GPU-VRAM"
                : plan.resolved_token_embd == strata::glimmer::mem::Residency::kPinnedHostRam ? "CPU-RAM"
                                                                                              : "OFF")
            << " (" << ((plan.resolved_token_embd == strata::glimmer::mem::Residency::kGpuVram)
                            ? ((plan.resolved_token_embd_bytes > 0ULL
                                    ? plan.resolved_token_embd_bytes
                                    : strata::glimmer::mem::ModelParams::kEmbedBf16Bytes) /
                               strata::glimmer::mem::kMiB)
                            : 0ULL)
            << " MiB VRAM)\n"
            << "  Hybrid KV:    SWA FP16=" << (plan.kv_swa_bytes / strata::glimmer::mem::kMiB)
            << " MiB + Global " << gkv_name << "=" << (plan.kv_glob_bytes / strata::glimmer::mem::kMiB)
            << " MiB\n"
            << "  64 MiB MALL:  CV 1.5 + LoRA 8.0 + GlobalSink 4.5 + SWA 40.0 + DFlash2 8.0 + Guard 2.0 MiB\n"
            << "  Pinned RAM:   " << (plan.ram_pinned / strata::glimmer::mem::kMiB) << " MiB\n"
            << "  Dispatch M=1: " << m1_sched.resident_count << " GPU / " << m1_sched.dma_count
            << " DMA / " << m1_sched.cpu_count << " Zen5 CPU\n"
            << "  Dispatch M=16:" << m16_sched.resident_count << " GPU / " << m16_sched.dma_count
            << " DMA / " << m16_sched.cpu_count << " Zen5 CPU\n"
            << "  Phase 6 Opts: KV="
            << (opts.kv_turbo3 ? "TURBO3_0(3.25bpw)" : (opts.kv_turbo4 ? "TURBO4_0(4.25bpw)" : gkv_name))
            << " | RepackWave32=" << (opts.repack_wave32 ? "ON" : "OFF")
            << " | GpuSample=" << (opts.gpu_sample ? "ON(68B D2H)" : "OFF") << "\n"
            << "  Phase 7 Opts: RadixCache=" << (opts.radix_cache ? "ON" : "OFF")
            << " | TreeSpec=" << (opts.tree_spec ? "ON(M=16)" : "OFF")
            << " | SplitKAutotune=" << (opts.splitk_autotune ? "ON(K=8)" : "OFF")
            << " | FusedDownNorm=" << (opts.fused_down_norm ? "ON(364->104)" : "OFF") << "\n"
            << "  Phase 8 Opts: LmHeadTiledTopK=" << (opts.lmhead_tiled_topk ? "ON" : "OFF")
            << " | FfnSparseTau=" << opts.ffn_sparse_tau
            << " | ChunkedPrefill=" << (opts.chunked_prefill ? "ON(512)" : "OFF") << "\n"
            << "  Phase 9 Opts: WmmaPrefill=" << (opts.wmma_prefill ? "ON" : "OFF")
            << " | FlashPrefill=" << (opts.flash_prefill ? "ON" : "OFF")
            << " | ContBatch=" << (opts.cont_batch ? "ON(16)" : "OFF")
            << " | AdaptiveTree=" << (opts.adaptive_tree ? "ON" : "OFF") << "\n"
            << "  Phase 10 Opts: PagedAttn=" << (opts.paged_attn ? "ON(GQA16)" : "OFF")
            << " | BatchedLora=" << (opts.batched_lora ? "ON(Q8/r64)" : "OFF")
            << " | JsonGrammar=" << (opts.json_grammar ? "ON(3157w)" : "OFF")
            << " | GraphBuckets=" << (opts.graph_buckets ? "ON" : "OFF") << "\n"
            << "  Phase 11 Opts: Rdna3IsaAsm=" << (opts.rdna3_isa_asm ? "ON(VOPD/WMMA)" : "OFF")
            << " | X86Asm=" << (opts.x86_asm ? "ON(AVX2/FMA)" : "OFF") << "\n"
            << "  Phase 12 Opts: Avx512Asm=" << (opts.avx512_asm ? "ON" : "OFF")
            << " | Rdna3DppDot2=" << (opts.rdna3_dpp_dot2 ? "ON(Dot2/DPP-0LDS)" : "OFF")
            << " | AsmBench512=" << (opts.asm_bench_512 ? "ON" : "OFF")
            << " | HttpRouterTest=" << (opts.http_router_test ? "ON" : "OFF") << "\n"
            << "  Phase 13 Opts: AsmBenchP13=" << (opts.asm_bench_p13 ? "ON" : "OFF")
            << " | Rdna3BpermuteRope=" << (opts.rdna3_bpermute_rope ? "ON(0LDS)" : "OFF")
            << " | Rdna3VopdSwiglu=" << (opts.rdna3_vopd_swiglu ? "ON(0LDS)" : "OFF") << "\n"
            << "  Phase 14 Opts: AsmBenchP14=" << (opts.asm_bench_p14 ? "ON" : "OFF")
            << " | Rdna3DualDot2=" << (opts.rdna3_dual_dot2 ? "ON(128op/cyc,0LDS)" : "OFF")
            << " | Rdna3BfeQ4k=" << (opts.rdna3_bfe_q4k ? "ON(v_bfe_u32,0LDS)" : "OFF") << "\n"
            << "  Phase 15 Opts: AsmBenchP15=" << (opts.asm_bench_p15 ? "ON" : "OFF")
            << " | Rdna3BfeQ6k=" << (opts.rdna3_bfe_q6k ? "ON(210B,0LDS)" : "OFF")
            << " | Rdna3DppSoftmax=" << (opts.rdna3_dpp_softmax ? "ON(Wave32,0LDS)" : "OFF") << "\n";
  std::cout << "  Phase 16 Opts: AsmBenchP16=" << (opts.asm_bench_p16 ? "ON" : "OFF")
            << " | Rdna3BfeIq4xs=" << (opts.rdna3_bfe_iq4xs ? "ON(136B,0LDS)" : "OFF")
            << " | Rdna3DppLnGelu=" << (opts.rdna3_dpp_ln_gelu ? "ON(Wave32,0LDS)" : "OFF") << "\n";
  std::cout << "  Phase 17 Opts: AsmBenchP17=" << (opts.asm_bench_p17 ? "ON" : "OFF")
            << " | Rdna3QkNormGqa16=" << (opts.rdna3_qknorm_gqa16 ? "ON(D128,32Q+2KV,0LDS)" : "OFF")
            << " | Rdna3GatedSwa=" << (opts.rdna3_gated_swa ? "ON(SWA4096,-39L,0LDS)" : "OFF") << "\n";
  return plan.feasible ? 0 : 2;
}

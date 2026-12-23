# Strata Model Deduplication Architecture / モデル共通化アーキテクチャ

## 0. Mandatory Ongoing Deduplication Policy / 今後の共通化必須ルール (全開発・AIエージェント厳守)

**Policy (Owner Directive, Permanent / 恒久ルール):**
今後もすべての新機能追加・最適化・バグ修正・モデル対応・スクリプト作成において、**共通化できるロジックを個別ファイルへ再実装・コピペすることを禁止する**。

1. **Search Before Writing / 書く前に必ず既存 SSOT を確認する**: 新しいヘルパーやプリミティブを書く前に、§2 および §7 の SSOT レジストリを確認し、既存の共通ヘッダ／共通モジュールを `#include` / `import` して委譲すること。
2. **Promote on 2nd Use / 2箇所目で即共通層へ昇格する**: 同じまたは同等のロジック（Wave32 reduction、safe SiLU/sigmoid/exp/rsqrt、16B alignment check、FP16/BF16 bit 変換、SWAR/sudot4、env パース、ソケット送信、strict JSON パース/サニタイズ、RX 7800 XT VRAM/DDR5 予算・ROCm env 設定、prefill chunk loop 等）が 2 箇所に現れた時点で、即座に正規 SSOT ヘッダ／モジュールへ抽出し、両呼び出し元から委譲すること。
3. **Never Fork Per-Model or Per-File / モデル別・ファイル別に複製しない**: `engine/src/{q4lite,prefill,kernels,glimmer,core}/`、`terminal/{serve,strata_control,strata_cli}/`、`tools/` のいずれでも、ローカルに同名・類似ヘルパーを再定義せず、必要なら薄いエイリアス（`using` / 1行委譲 / re-export）のみを残すこと。
4. **Keep Allowlist at Zero / Allowlist は常に 0 件を維持する**: `tools/kernel_dedup_allowlist.json` に新規例外を追加せず、マージ前に必ず以下 2 コマンドが **0 violations (PASS)** であることを確認すること:
   - `python3 tools/check_kernel_dedup.py`
   - `python3 tools/check_kernel_dedup.py --check-env-hygiene`
5. **Update This Registry / 新規 SSOT 追加時は本書を更新する**: 新たに共通モジュールを作成した場合は、§7 の SSOT レジストリ表に配置先と責務を追記し、将来の開発者・AIエージェントが迷わず再利用できるようにすること。

## 1. 3-Layer Separation / 3層分離アーキテクチャ

Strata separates GPU/CPU math, runtime orchestration, and model-specific geometry into three strict layers so new model families never fork kernels or loaders.  
Strata では、新しいモデルファミリー追加時にカーネルやローダーが複製されないよう、以下の3層に厳密に分離します。

| Layer / 層 | Responsibility / 責務 | Canonical Location / 配置先 |
|---|---|---|
| **Layer 1: Shared Kernels**<br>共通カーネル層 | Wave32/CUDA shuffles & reductions, WGP-safe LDS barriers, FP16/BF16 bit conversion, FWHT, DP4A, PDL, WMMA/MMA, SwiGLU/SiLU, RoPE/M-RoPE, MLA/GDN/QSA/MoE kernels | `engine/include/strata/core/hip_wave32_primitives.cuh`<br>`engine/include/strata/kernels/*`<br>`engine/src/kernels/`, `engine/src/prefill/` |
| **Layer 2: Shared Runtime**<br>共通ランタイム層 | Strict env parsing, host RAM/VRAM guards, FNV-1a hashing, GGUF wire/readers, radix prefix cache, pinned extent ring, KV paging, expert cache, speculative decoding, serving loop | `engine/include/strata/platform/host_helpers.hpp`<br>`engine/include/strata/common/*`<br>`engine/src/core/`, `engine/src/artifact/` |
| **Layer 3: Thin Model Recipes**<br>薄型モデルレシピ層 | Architecture constants, per-layer block schedule (`AttentionKind` × `FfnKind`), and tensor-name mapping rules only (**zero copied kernels**) | `engine/include/strata/common/model_recipe.hpp`<br>`engine/include/strata/core/geometries/*`<br>Per-model `<family>_recipe.hpp` + `<family>_mapper.hpp` |

## 2. Canonical Shared Headers / 正規共通ヘッダ一覧

Model families (`qwen35`, `ling32`, `q4lite`, `nemochonk`, `inkling2`, `split`, and future models) must `#include` and delegate to these headers rather than defining local copies:

- **Glimmer target KV** uses `GlimmerConfig::target_swa_capacity` and `kMaxPrefillRows` in the E2E runtime, memory planner and PF64 guard. Physical capacity is independent of causal window size and the draft ring. One `gqa_attn_swa_shared_kv_gqa8x_kernel<Rows>` handles both row counts. `guard::can_keep_draft` uses the existing batched scratch estimate and `strata::memory::r22::read_env_vram_safe_cap_mib` for the display ceiling.
- **Prompt position index** — `engine/src/spec/position_index.hpp` owns bounded open addressing for `SuffixDrafter` and `DualOrderSuffixDrafter`. The callers own key equality, position width and candidate limits. Index state stays request-local.
- **Glimmer history and tokenization** — `glimmer_history_proposal.hpp` delegates to `spec::DualOrderSuffixDrafter` and `spec::HybridNgramControl` for CLI and streaming. Both share `commit_linear_round`, `trace_commit`, `prepare_generation_layout` and `forward_ar`. `glimmer_rx7800xt_guard.hpp` defines `needs_mixed_projection_backend` and `use_batched_prefill`. Packed AR uses the existing width-one batched verify path. `glimmer_tokenizer.hpp` owns optional llama4 pre-splitting and shares `merge_bpe_piece` with byte fallback. `tools/glimmer_history_ab.py` delegates runner construction to `rx7800xt_glimmer_i8_quality_gate`. Both share `tools/verify_kld_gate.py` for `load_logit_dump`, `compute_row_kl_tv_top` and `compute_row_kl`. Only map private dumps after the writer exits.
- **Glimmer mixed IQ3 FFN** shares `stage_iq3_signed_grid` across XXS decoders and `glimmer_silu_mul_exp2` across the separate and mixed kernels in `glimmer_dflash2_gfx1101.hip`. The mixed specialization preserves the separate path’s FP16 rounding before down-input quantization. `glimmer_rx7800xt_guard.hpp` owns shape and adapter eligibility.
- **Glimmer Split-K** uses `SplitScratch` in `engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip` for SWA, Q8/Q4 and DFlash-2 partials. SWA and DFlash-2 share `gqa_attn_swa_splitk_reduce_kernel<ApplyGate>`. The matching header defines `kSplitScratchBytes`.
- **Glimmer WMMA FlashAttention-2 prefill** (`engine/src/glimmer/hip/glimmer_w12_wmma_prefill_gfx1101.hpp`) reuses `hip_common::gfx_half16_t` / `hip_common::load_half16_lds` for WMMA A/B fragments, `strata::core::wave32_shfl_xor_f32/u32` for softmax/P-fragment exchange, and is dispatched from `launch_gqa_attn_causal_gated_batched` / `launch_gqa_attn_flash2_q8_prefill` only for M ≥ 32 under opt-in env switches.
- **Device primitives & reductions**: `engine/include/strata/core/hip_wave32_primitives.cuh` (`STRATA_HIP_LDS_BARRIER`, `wave32_shfl_xor_*`, `wave32_reduce_{sum,max}_f32`)
- **FP16 / BF16 conversions & scalar codecs**: `engine/include/strata/kernels/f16_bits.hpp`, `engine/include/strata/kernels/bf16_bits.hpp`, `engine/include/strata/quant/scalar_codecs.hpp`
- **Walsh–Hadamard transforms (Wave 2 SSOT)**: `engine/include/strata/kernels/fwht.cuh` (canonical Wave32/block FWHT butterfly primitives shared across `ling32`, `q4lite`, and `qwen35`)
- **Integer dot & Tensor Core / PDL**: `engine/include/strata/kernels/dp4a.hpp` (`STRATA_DP4A`), `engine/include/strata/kernels/pdl.hpp`, `engine/include/strata/kernels/hip_unsloth_wmma.hpp`
- **Activations, RoPE & MLA**: `engine/include/strata/kernels/swiglu.cuh`, `engine/include/strata/kernels/rope.hpp`, `engine/include/strata/kernels/mrope.hpp`, `engine/include/strata/kernels/mla_latent_attn.hpp`
- **GGUF wire & metadata parsing (Wave 2 SSOT)**: `engine/include/strata/common/gguf_wire.hpp` (canonical GGUF binary wire framing/type/KV decoding shared across `nemochonk`, `qwen35`, and `split`)
- **Prefix / radix KV cache core (Wave 2 SSOT)**: `engine/include/strata/common/radix_cache_core.hpp` (canonical radix-tree prefix matching & eviction core)
- **Pinned staging extent ring (Wave 2 SSOT)**: `engine/include/strata/common/pinned_extent_ring.hpp` (canonical host-pinned DMA staging ring buffer)
- **Host platform & CPU SIMD/threadpool helpers**: `engine/include/strata/platform/host_helpers.hpp` (`parse_env_int`, `env_flag`, `env_bool`, `setenv_opt`, `host_avail_ram_bytes`, `fnv1a_64`), `engine/include/strata/common/cpu_simd_utils.hpp`, `engine/include/strata/common/static_thread_pool.hpp` — pure C++17/20, no GPU headers, no `static const ... getenv`, no raw `std::atoi`.
- **Thin model-recipe contract**: `engine/include/strata/common/model_recipe.hpp` (`AttentionKind`, `FfnKind`, `RopeKind`, `LayerBlockRecipe`, `TensorNameRule`, `ModelArchRecipe`).

## 3. Adding a New Model Without Duplicating Kernels / カーネル複製なしで新モデルを追加する手順

1. **Define the recipe (`~1 header`)**: Instantiate `strata::common::ModelArchRecipe` and an array of `LayerBlockRecipe` entries (choosing `AttentionKind`, `FfnKind`, `RopeKind`, and `has_shared_expert`). Verify invariants at compile time with `static_assert(kMyModelRecipe.validate());`.
2. **Define the tensor-name mapper (`~1 header`)**: Declare a table of `strata::common::TensorNameRule` mapping upstream checkpoint tensor names (GGUF / Safetensors / `.strata`) to canonical Strata roles.
3. **Wire dispatch, never copy kernels**: Call existing Layer 1/2 entry points. If a genuinely new GPU primitive is required, add it once under `engine/include/strata/kernels/` or `engine/include/strata/core/` and delegate from the model family.
4. **Keep host helpers unified**: Use `strata::platform::parse_env_int`, `env_flag`, `env_bool`, `host_avail_ram_bytes`, and `fnv1a_64` from `strata/platform/host_helpers.hpp`.

新モデル追加時は (1) `ModelArchRecipe` と `LayerBlockRecipe` を定義したレシピヘッダ、(2) `TensorNameRule` によるテンソル名マッパーの **計2ファイル程度** のみを追加し、GPU/CPU カーネルや環境変数パーサーは必ず Layer 1 / Layer 2 の正規ヘッダへ委譲します。

## 4. Wave 2 Native Deduplication & Zero-Allowlist Status / Wave 2 共通化と Allowlist ゼロ化

- **All 6 model directories unified in-tree**: Wave 2 unfroze `engine/src/inkling2/` and `engine/src/split/` for native in-tree deduplication alongside `qwen35`, `ling32`, `q4lite`, and `nemochonk`, while preserving `tools/patches/*.patch` isolation untouched.
- **4 new Wave 2 SSOT headers**:
  - `engine/include/strata/kernels/fwht.cuh`
  - `engine/include/strata/common/gguf_wire.hpp`
  - `engine/include/strata/common/radix_cache_core.hpp`
  - `engine/include/strata/common/pinned_extent_ring.hpp`
- **Zero legacy allowlist debt (`10 → 0`)**: All 10 legacy ratchet entries in `tools/kernel_dedup_allowlist.json` (`fwht128_kernel`, `gguf_loader` ×3, `gw_acc_to_b`, `hc_quad_bcast`, `w32_shfl_xor_f32` ×2, `fwht_shfl_xor`, `fwht256_row`) were eliminated by delegating to the canonical SSOT headers, bringing the allowlist to **0 entries** across all 6 model directories.
- **Expanded static guard coverage**: `tools/check_kernel_dedup.py` now enforces deduplication rules across all 6 model directories (`qwen35`, `ling32`, `q4lite`, `nemochonk`, `inkling2`, `split`), catching duplicate global kernels, private Wave32/FWHT primitives, forked GGUF loaders, radix/pinned-ring duplicates, and host helper anti-patterns.

## 5. Wave 3 Deeper Deduplication & Telemetry SSOT / Wave 3 さらなる共通化とテレメトリ SSOT

- **`engine/src/core/` env-parser deduplication**: Unified ad-hoc `getenv`/`atoi` parsers across `verify*`, `session.cpp`, `dflash2*`, and `conversation_*` onto canonical `strata::platform::host_helpers.hpp` (`parse_env_int`, `env_flag`, `env_bool`).
- **Deeper 6-model deduplication**:
  - `engine/src/inkling2/`: eliminated **284 RDNA3 P0** hazards and brought raw `atoi(getenv(...))` calls to **0**.
  - `engine/src/split/`: delegated duplicated device math, checked I/O (`checked_io`), and scalar codecs to canonical Layer 1/2 headers.
  - `engine/src/q4lite/` & `engine/src/ling32/`: consolidated remaining local helpers and kernel primitives onto canonical shared headers.
  - `engine/src/qwen35/` & `engine/src/nemochonk/`: aligned env parsing, GGUF/codec utilities, and shared runtime helpers onto the canonical SSOT headers.
- **`DUP_RAW_ATOI_GETENV` default guard & `--check-env-hygiene`**: `tools/check_kernel_dedup.py` now enforces `DUP_RAW_ATOI_GETENV` by default across all 6 model directories and provides `--check-env-hygiene` to audit core runtime directories (`engine/src/core/`, etc.) for raw `atoi`/`atol`/`atoll`/`atof(getenv(...))` and cached `static const ... getenv` anti-patterns.
- **Host/GPU telemetry SSOT (`tools/rx7800xt_telemetry_common.py`)**: Consolidated AMDGPU sysfs + hwmon + `/proc` live background sampling (`BackgroundTelemetrySampler`, `read_gpu_telemetry_sample`, `read_swap_and_fault_snapshot`, `read_process_rss_mib`) and all 5 Strata binary output parsers (`parse_strata_inference_metrics`) into a single shared Python module consumed by `tools/rx7800xt_fast_board_loop.py` and `tools/ROCM-TELEMETRY-WATCH-LINUX.sh` (mapped in `docs/TELEMETRY_METRICS_MAP.md`).

## 6. Running the Kernel Deduplication Guard / 重複検知チェックの実行

Before opening or merging a PR that touches `engine/src/`, run the static deduplication check:

```bash
python3 tools/check_kernel_dedup.py
python3 tools/check_kernel_dedup.py --check-env-hygiene
```

- Fails if forbidden duplicate device primitives (e.g., private Wave32 DPP shuffle loops, FWHT copies, raw `atoi(getenv(...))` (`DUP_RAW_ATOI_GETENV`) or cached `getenv`, duplicate FP16/BF16 converters, forked GGUF loaders, or copied WMMA/PDL wrappers) are introduced outside canonical shared headers.
- Run alongside RDNA3 invariant checks (e.g., `python3 tools/test_rx7800xt_ling32_core_p0_invariants.py`) and Gate 9 (`tests/test_check_kernel_dedup_ci.py`) to confirm `P0=0` hygiene across all 6 model directories.


## 7. Wave s11p67 Engine / Glimmer / Python SSOT Registry / 全層共通化レジストリ

In addition to Layer 1/2 headers under `engine/include/strata/` (§2), Wave s11p67 established header-only C++/HIP SSOT files under `engine/src/` (zero CMake edits required) and shared Python SSOT modules under `terminal/strata_control/`:

| Domain / 領域 | Canonical SSOT Path / 正規配置先 | Consolidated Symbols & Responsibilities / 共通化対象 | Delegating Callers / 委譲元 |
|---|---|---|---|
| **Engine Device Math** | `engine/src/common/device_math.cuh` | `is_aligned16`, `all_aligned16`, `safe_exp_f32`, `safe_decay_exp_f32`, `safe_sigmoid_88`, `safe_silu_88`, `safe_sigmoid_80_fast`, `safe_silu_80_fast`, `safe_rsqrt_f32`, `safe_rsqrt_norm_f32` | `q4lite/q4_hc_kernels.cuh`, `q4lite/q4_mtp_kernels.cuh`, `q4lite/q4_gdn.cu`, `q4lite/q4_gdn_wmma.cu`, `prefill/kernels_gdn_base.cuh`, `kernels/cuda/fused_gdn.cu` |
| **Engine Env Parsing** | `engine/src/common/env_util.hpp` | `env_eq1`, `env_starts1`, `env_present_cached`, `env_flag_cached`, `CachedEnvInt` (also fixed 4 sentinel-mismatch flags in `prefill/kernels.cu`) | `prefill/kernels.cu`, `kernels/cuda/fused_gdn.cu` (`core/verify.cpp` also cleaned of static `getenv` so `--check-env-hygiene` passes with 0 violations) |
| **Glimmer prefill X tiles** | `engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip` | `stage_prefill_x`, `load_prefill_x` share 16 KiB of activations. `dispatch_prefill_tile` selects 128 or 256 threads for eligible projections. `stage_xxs_grid` shares the XXS codebook loader. | IQ3_S, IQ3_XXS, Q4_K, fused XXS gate/up (128 threads) |
| **Glimmer HIP Device Primitives** | `engine/src/glimmer/hip/glimmer_device_common.cuh` | `wave32_sum`, `wave32_max`, `ld_u16_unaligned`, `ld_u32_unaligned`, `fast_ld_u16`, `fast_ld_u32_align{2,4}`, `f16_bits_to_f32`, `f32_to_f16_bits`, `bf16_to_f32`, `get_scale_min_k4_dev`, `swar_sign_negate_i8x4`, `rdna3_sudot4_{su,ss}` | `glimmer/hip/glimmer_e2e_gfx1101.hip`, `glimmer/hip/glimmer_dflash2_gfx1101.hip` |
| **Glimmer Host Quant / FP16** | `engine/src/glimmer/glimmer_quant_dequant.hpp` | `read_le_u16`, `read_le_f32`, `fp16_to_fp32_safe`, `bf16_to_fp32_safe`, `fp32_to_fp16_safe` (also fixed finite overflow → NaN bug in `glimmer_pf64_kv_q8_gfx1101.hpp`) | `glimmer/glimmer_cpu_embd_lookup.hpp`, `glimmer/hip/glimmer_global_q8_w3_gfx1101.hpp`, `glimmer/hip/glimmer_pf64_kv_q8_gfx1101.hpp` |
| **Glimmer SSE / Socket & Prefill** | `engine/src/glimmer/glimmer_serve_sse_utils.hpp` + `glimmer_e2e_runner.cpp::run_prefill_chunks` | `serve_sse::send_all`, `serve_sse::json_escape` (removed dead duplicate `serve_json_escape`), shared chunked prefill loop `run_prefill_chunks` | `glimmer/glimmer_e2e_runner.cpp` (`generate_and_bench` & `generate_stream`) |
| **Bounded arithmetic scoring** | `tools/release_grid/cell_runner.py` | `run_tool("calculator", ...)` delegates to the restricted AST interpreter. Glimmer accepts only short integer sums, differences and products. | `tools/glimmer_short_answer_ab.py` |
| **Python Strict JSON & Sanitization** | `terminal/strata_control/json_helpers.py` | `reject_json_constant`, `strict_json_loads`, `sanitize_json_value`, `encode_compact_json_safe`, `json_dumps_safe` | `serve/{frontend,responses,structured,agent_harness,server}.py`, `serve/server_parts/http_api.py`, `strata_cli/cli.py`, `strata_control/{drafting,updater,management}.py` |
| **Python RX 7800 XT Budget & ROCm Env** | `terminal/strata_control/rx7800xt_budget.py` | `DEFAULT_TOTAL_RAM_MIB`, `DEFAULT_OS_RESERVE_MIB`, `DEFAULT_HOST_RUNTIME_MIB`, `DEFAULT_PCACHE_MIB`, `GLIMMER_DEFAULT_MAX_CTX`, `GLIMMER_BF16_EMBD_REF_BYTES`, `TRACK14_YARN_TARGET_CTXS`, `align_ctx_64`, `compute_glimmer_ddr5_ram_budget`, `preserve_rocm_env` | `strata_control/gguf_preflight.py`, `serve/vram_ledger.py`, `serve/server_parts/{engines_mix,http_sampling}.py`, `strata_cli/cli.py`, `strata_control/updater.py` |

## 8. Wave s11p68 Full-Repo SSOT Registry & `DUP_SSOT_HELPER` CI Guard

With owner authorization, Wave s11p68 extended SSOT consolidation into `engine/include/strata/`, `engine/src/mix/`, `engine/src/split/`, `engine/src/inkling2/`, remaining `engine/src/{glimmer,kernels,prefill,q4lite,core}/`, `terminal/`, and `tools/`, and upgraded `tools/check_kernel_dedup.py` with permanent `DUP_SSOT_HELPER` enforcement and `engine/src/mix/` hygiene monitoring:

| Domain / 領域 | Canonical SSOT Path / 正規配置先 | Consolidated Symbols & Fixes / 共通化・バグ修正内容 | Delegating Callers / 委譲元 |
|---|---|---|---|
| **FP16 / BF16 RNE Conversion** | `engine/include/strata/quant/fp16.hpp` | `fp16_to_fp32`, `bf16_to_fp32`, NaN-safe `fp32_to_bf16_rne` (fixes `0x7FFFxxxx` wrap-to-`-0.0bf16` bug) | `strata/artifact/dequant.hpp`, `mix/mix_mtp_drafter.hpp`, `mix/mix_longctx_yarn_leansparse.hpp`, `split/src/engine_common.cu`, `core/alesha_v3_loop.cpp` |
| **Core Primitives & Case-Insensitive Env** | `engine/include/strata/core/sota_common_primitives.hpp` + `strata/kernels/rdna3_bf16_wmma_fa.hpp` | `sat_add_u64`, `ascii_iequals`, `clamp_unit`, `is_finite_positive`, `ceil_div_u32`, `is_power_of_two_u32`, `sub_clamped_u64` (fixes mixed-case `env_flag_tristate` bug in `rdna3_wave32_primitives.hpp` and missing `__GFX12__` WMMA guard) | `strata/common/{rdna3_wave32_primitives,rx7800xt_kv_tiered_pager,rx7800xt_os_mem_guard,zen5_hybrid_scheduler}.hpp`, `strata/kernels/rdna3_bf16_wmma_fa.hpp` |
| **Safe Device Math & Alignment (`DUP_SSOT_HELPER`)** | `engine/src/common/device_math.cuh` | `is_aligned16`, `safe_exp_f32` (fixes finite `diff > 88.72` overflow), `safe_sigmoid_80_fast`, `safe_silu_80_fast` (adds `isfinite` guards in `inkling2/`) | `split/src/moe_mma.cu`, `inkling2/{ep_dual_gpu.cu,hip/ink_hip_common.hip.h}`, `glimmer/glimmer_cpu_backend.cpp`, `kernels/cuda/{qsa_pattn,ple,s2_expert_grouped,shared_expert}.cu`, `kernels/hip/gfx1101_kv_k8v4_hadamard.cuh`, `q4lite/{q4_attn,q4_glue,q4_hc,q4_mixers_fn,q4_spec}.cu` |
| **Env Parsing & Static Latch Hygiene** | `engine/include/strata/platform/env_parse.hpp` + `engine/src/common/env_util.hpp` | `parse_env_int`, `env_eq1`, `env_starts1` (fixes `std::atoi`/`strtol` and static `getenv` latches in `mix/`, `split/`, `inkling2/`, `prefill/`, `kernels/`) | `mix/mix_l2_pf.hpp`, `split/tools/fnx_run.cpp`, `inkling2/cuda/ink_sm120_cfg.cuh`, `prefill/dense_fp4_tc.cu`, `kernels/cuda/{dequant_bf16,verify_kernels,qsa_decode_attn}.cu`, `kernels/cuda/iq_kernels_dequant.cuh` |
| **Glimmer HIP Device Primitives** | `engine/src/glimmer/hip/glimmer_device_common.cuh` | Added `nt_ld<NT, T>`, `rdna3_fdot2_u32`; wired remaining `swar_sign_negate_i8x4` & unaligned loads | `glimmer/hip/{glimmer_e2e_gfx1101,glimmer_dflash2_gfx1101,glimmer_mckp_q3k_iq3s_gfx1101}.hip` |
| **Python Atomic File & Strict JSON I/O** | `terminal/strata_control/atomic.py` + `terminal/strata_control/json_helpers.py` | `atomic.{write_text,write_bytes,write_json}` (`mkdir`/`fsync`/`prefix`/`mode`, RFC 8259 `allow_nan=False`), `json_helpers.{is_finite_number,clone_json_value,canonical_json_dumps}` (also fixed missing `allow_nan=False` in `http_api.py` SSE encoder & `tune_commands.py`) | `strata_control/{models_move,updater,presets,tune_apply,drafting_fetch,feed,native_helpers,drafting,tune_engine,tune_session,runtime,vram_fit}.py`, `strata_cli/{tune_commands,launch/catalog}.py`, `serve/{responses,runconfig,agent_harness,context_compress,oomd_pacer,thinking_budget_v2,vision_dynamic_policy}.py`, `tools/nemochonk_quant_transcoder.py` |
| **Python YaRN & ROCm Env SSOT** | `terminal/strata_control/rx7800xt_budget.py` | `validate_yarn_target_ctx`, `preserve_rocm_env(..., include_cuda, scan_versioned_rocm)` (also removed dead unreachable code in `engines_mix.py`) | `serve/server_parts/{engines_mix,http_sampling}.py`, `strata_control/{runtime,inkling_probe}.py`, `strata_cli/launch/runner.py` |
| **Permanent CI Enforcement** | `tools/check_kernel_dedup.py` | Added `DUP_SSOT_HELPER` rule + `engine/src/mix` in `DEFAULT_CORE_HYGIENE_DIRS` (verified 0 violations across 889 scanned files) | Enforced automatically by `tests/test_check_kernel_dedup_ci.py` (Gate 9) |


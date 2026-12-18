# Strata Model Deduplication Architecture / モデル共通化アーキテクチャ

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

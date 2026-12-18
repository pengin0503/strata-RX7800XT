# MiniCPM5-15B-A2.5B + DSpark Runtime Wiring Guide (`RX 7800 XT` / `gfx1101`)

> **Scope**: Engineering reference for PR #22 (`feat/rx7800xt-minicpm5-opt`).
> **Hard Invariants**:
> 1. All **12** `STRATA_MINICPM5_*` flags are **opt-in default-OFF** (`ΔKLD = 0.0` when unset or `0`).
> 2. `GPU_MAX_HW_QUEUES` remains strictly **unset**.
> 3. **Strict 0-SSD** (`SwapUsed == 0 kB`, `ssd_spill_gib == 0.0`) across all Linux and Windows 11 profiles.
> 4. `ink_*` files are completely untouched.

---

## 1. Architecture & Target Hardware Summary

- **Target Model**: `MiniCPM5-15B-A2.5B` — **28 layers** total: Layer 0 dense FFN (`8192`) + Layers 1–27 MoE (**160 routed experts**, top-16 sigmoid router with `exp_probs_b.bias`, `norm_topk_prob`, `3.66` scaling, `n_ff_exp=512`, plus **1 shared expert**). All 28 attention layers use **Gated GQA** (`32 Q / 2 KV` heads, `G=16`, `head_dim=128`, sigmoid output gate `σ(gate) ⊙ attn_out`).
- **Speculative Drafter**: `openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF` — **5-layer** block-diffusion drafter (`428.6M` params, tapping target layers `[1, 7, 13, 19, 25]`, shared embeddings & LM head). Combined KV cache spans **33 layers** (`28 + 5`).
- **Host Hardware**:
  - **GPU**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, Wave32, 64 MiB MALL, 16 GB GDDR6).
  - **Linux Cap**: Ubuntu 24.04.5 LTS + ROCm 10.2.0 — **`15.50 GiB` (`15,872 MiB`)** safe VRAM, **`27.50 GiB`** usable DDR5-5600.
  - **Win11 Cap**: Windows 11 WDDM — **`14.50 GiB` (`14,848 MiB`)** safe VRAM, **`25.50 GiB`** usable DDR5-5600.
  - **CPU**: AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512; cores `0–6` for cold-expert compute, core `7` reserved for HIP/KFD/WDDM submit).

---

## 2. Complete 12-Flag Runtime Wiring Map (`strata-llama`)

Every flag is checked via `std::getenv` / `_dupenv_s` and activates **only** when explicitly set to `"1"`.

### 2.1 Native MiniCPM5 Flags (6)

| # | Flag (`Default=0`) | Header (`engine/include/strata/...`) | `strata-llama` Runtime Files | `ΔKLD` Contract | Runtime Mechanism |
|---:|---|---|---|---|---|
| 1 | `STRATA_MINICPM5_RDNA3_FA` | `kernels/minicpm5_rdna3.hpp` | `ggml/src/ggml-cuda/fattn.cu`, `ggml/src/ggml-cuda/fattn-tile.cuh`, `src/models/minicpm5-moe.cpp` | `0.0` (lossless) | `head_dim=128` RDNA 3 WMMA FlashAttention (`G=16 → M=16`) + fused Gated Attention (`σ(gate) ⊙ attn_out`). |
| 2 | `STRATA_MINICPM5_MOE_RDNA3` | `kernels/minicpm5_rdna3.hpp` | `ggml/src/ggml-cuda/topk-moe.cu`, `src/models/minicpm5-moe.cpp` | `0.0` (lossless) | 160E top-16 sigmoid router (`exp_probs_b.bias`, `norm_topk_prob`, `3.66` scale) + Wave32 `n_ff_exp=512` SiLU-GLU. |
| 3 | `STRATA_MINICPM5_DUAL_STREAM` | `kernels/minicpm5_rdna3.hpp` | `src/models/minicpm5-moe.cpp`, `src/llama-context.cpp` | `0.0` (lossless) | Dual-Stream Shared (`8 CU`) + 16 Routed MoE (`52 CU`) overlap without setting `GPU_MAX_HW_QUEUES`. |
| 4 | `STRATA_MINICPM5_NT_MALL` | `kernels/minicpm5_rdna3.hpp` | `ggml/src/ggml-cuda/mmq.cu`, `src/llama-model.cpp` | `0.0` (lossless) | GFX11 64 MiB MALL policy: `NT_STREAMING` for cold routed experts, `L2_PINNED` for L0 dense + 27 shared + 5L DSpark. |
| 5 | `STRATA_MINICPM5_PREFETCH_ROUTE` | `kernels/minicpm5_rdna3.hpp` | `src/models/minicpm5-moe.cpp`, `src/llama-context.cpp` | `0.0` (lossless) | LES 1.0 1-layer lookahead prefetch-routing (`attn_norm` → `exp_probs_b.bias` overlap). |
| 6 | `STRATA_MINICPM5_DSPARK` | `kernels/minicpm5_dspark_rdna3.hpp` | `src/models/dflash.cpp`, `src/llama-context.cpp` | `0.0` (lossless) | Lossless DSpark block-7 speculative verification, adaptive `7/5/4` block sizing, and `<= 16` short-output guard. |

### 2.2 Qwen4-Ported MiniCPM5 Flags (6)

| # | Flag (`Default=0`) | Header (`engine/include/strata/...`) | `strata-llama` Runtime Files | `ΔKLD` Contract | Runtime Mechanism |
|---:|---|---|---|---|---|
| 7 | `STRATA_MINICPM5_OCTAVE_KV` | `kernels/minicpm5_octave_kv_rdna3.hpp` | `src/llama-kv-cache.cpp`, `ggml/src/ggml-cuda/fattn.cu`, `ggml/src/ggml-cuda/fattn-tile.cuh` | `0.0` OFF / `<= 0.005` ON | Wave32 Hadamard-rotated OctaveKV 3.0–3.5-bit KV codec across 33L (`head_dim=128`, 120 splits on 60 CUs) with 128-tok sink + 2048-tok recent window protection. |
| 8 | `STRATA_MINICPM5_HOTSET_REBALANCE` | `core/minicpm5_hotset_rebalancer.hpp` | `src/llama-model.cpp`, `src/llama-context.cpp`, `src/llama-kv-cache.cpp` | `0.0` (lossless) | MIRA `HOT(85%)+STAGE(15%)` probationary expert cache + O(1) EMA Zipf router hotset tracker + Elastic VRAM↔DDR5 RAM rebalancer (0-SSD). |
| 9 | `STRATA_MINICPM5_ZEN5_COLD_EXPERT` | `kernels/minicpm5_zen5_cold_expert.hpp` | `src/llama-context.cpp`, `src/models/minicpm5-moe.cpp` | `0.0` (lossless) | Zen 5 AVX-512 VNNI cold-expert compute on cores `0–6` (core `7` reserved for GPU submit) + 64B cache-line-aligned lock-free SPSC GPU↔CPU mailbox. |
| 10 | `STRATA_MINICPM5_TRUSTKL_TOPK` | `core/minicpm5_trustkl_topk.hpp` | `ggml/src/ggml-cuda/topk-moe.cu`, `src/models/minicpm5-moe.cpp` | `0.0` OFF / `<= 0.005` ON | ReMoE Trust-KL dynamic top-K cold-tail pruning (`K=16 → K_min=12`, VRAM hot experts untouched, exact `3.66` weight renorm; Gold `<= 0.001`, `> 0.005` auto-backoff). |
| 11 | `STRATA_MINICPM5_MONOMOE` | `kernels/minicpm5_monomoe_gfx1101.hpp` | `ggml/src/ggml-cuda/mmq.cu`, `ggml/src/ggml-cuda/topk-moe.cu`, `src/models/minicpm5-moe.cpp` | `0.0` (lossless) | 60-CU persistent MonoMoE fused dispatch, format-agnostic `Q5_K_M`/`Q4_K_M`/`IQ4_NL` dispatch, 256-bit GDDR6 `dwordx4` tile planner & WGP-safe LDS barrier. *(Bench alias: `STRATA_MINICPM5_MONOMOE_WASTECUT`.)* |
| 12 | `STRATA_MINICPM5_OS_TUNE` | `platform/minicpm5_os_tune.hpp` | `src/llama-model.cpp`, `src/llama-context.cpp` | `0.0` (lossless) | Linux `MADV_WILLNEED \| MADV_HUGEPAGE` + `mlock` (`2.5 GiB` RAM floor) + `amdgpu` sysfs `15,872 MiB` cap; Win11 DXGI `WddmDxgiReclaimTracker` (`14,848 MiB` cap, `STRATA_HIP_GRAPH=0`). *(Bench alias: `STRATA_MINICPM5_OS_MEM_TUNE`.)* |

---

## 3. Default-OFF Guarantees (`ΔKLD = 0.0`)

1. **Unset / Zero Equivalence**: When all 12 `STRATA_MINICPM5_*` environment variables are unset or `"0"`, `strata-llama` executes the stock `minicpm5_moe` and `dflash` paths with zero kernel overrides, zero KV quantization beyond explicit `-ctk`/`-ctv`, and zero top-K pruning (`ΔKLD = 0.0` exact).
2. **Baseline Reference Preset**: `tools/SERVE-MINICPM5-RX7800XT-LINUX.sh --preset baseline` explicitly exports all 12 flags `=0` at `128K` `f16` KV (`temp=0.0`).
3. **Quality Gate Enforcement**: `tools/BENCH-MINICPM5-RX7800XT-LINUX.sh` (Gate 2 & Gate 5) and `tools/AGY-VERIFY-MINICPM5-256K-512K-LINUX.sh` assert `default_off == 0.0`, **Gold `<= 0.001`**, **Silver `<= 0.005`**, and **REJECT** (`> 0.005`, triggering Trust-KL auto-backoff).

---

## 4. DSpark Draft Tradeoffs: BF16 (`0.8032 GiB` Default) vs. `Q4_K_M` (`~0.30 GiB` Optional)

| DSpark Draft Variant | Exact Size | VRAM Delta | Mean Acceptance (`tok/step`) | Target `ΔKLD` | Recommended Use |
|---|---:|---:|---|---|---|
| **BF16 (Default)** `MiniCPM5-15B-A2.5B-DSpark.gguf` | `862,445,472` B (**`0.8032 GiB`**) | Baseline (`0.0`) | **4.12–5.77** (Math `5.77`, Code `4.66`, Thinking Agg `4.12`) | `0.0` (lossless) | Default for all 256K–512K Linux & Win11 profiles (`Q5_K_M`, `Q4_K_M`, `IQ4_NL`). |
| **Q4_K_M (Optional)** `MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf` | `~0.30 GiB` | **`-0.50 GiB`** | Slightly lower due to draft-logit quant noise | `0.0` (lossless) | Optional fallback when Win11 WDDM (`14.50 GiB` cap) or higher-bpw target quants (`Q6_K`) need `+0.50 GiB` extra VRAM margin. |

- **Adaptive Block Sizing**: `block_size=7` in 100% VRAM profiles, `5` in light RAM-hybrid (`Profile 2B/2C`), `4` in heavy RAM-hybrid, plus a short-output guard (`<= 16` tokens) that bypasses speculative drafting overhead.

---

## 5. 256K–512K Linux & Windows 11 VRAM / RAM Budgets (33 Layers + `0.70 GiB` Scratch)

Host caps: **Linux ROCm 10.2.0** (`15.50 GiB` VRAM / `27.50 GiB` usable DDR5) | **Win11 WDDM** (`14.50 GiB` VRAM / `25.50 GiB` usable DDR5). All profiles enforce **`SwapUsed == 0` (0-SSD)**.

| Profile | OS / Runtime | Target Quant + DSpark BF16 | Context | KV Format | 33L KV | Peak VRAM | DDR5 Spill | VRAM Headroom | DSpark Block | Mode |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| **1A** | Linux ROCm 10.2.0 | `Q5_K_M` (`10.8355`) + `0.8032` | **256K** | `Q4_0/Q4_0` | `2.320 GiB` | `14.659 GiB` | `0.000 GiB` | `+0.841 GiB` | `7` | **100% VRAM** |
| **1B** | Linux ROCm 10.2.0 | `Q5_K_M` (`10.8355`) + `0.8032` | **256K** | `OctaveKV 3-bit` | `1.525 GiB` | `13.864 GiB` | `0.000 GiB` | `+1.636 GiB` | `7` | **100% VRAM** |
| **1C** | Windows 11 WDDM | `Q5_K_M` (`10.8355`) + `0.8032` | **256K** | `OctaveKV 3-bit` | `1.525 GiB` | `13.864 GiB` | `0.000 GiB` | `+0.636 GiB` | `7` | **100% VRAM** |
| **2A** | Linux ROCm 10.2.0 | `Q5_K_M` (`10.8355`) + `0.8032` | **512K** | `OctaveKV 3-bit` | `3.050 GiB` | `15.389 GiB` | `0.000 GiB` | `+0.111 GiB` | `7` | **100% VRAM** |
| **2B** | Linux ROCm 10.2.0 | `Q5_K_M` (`10.8355`) + `0.8032` | **512K** | `Q4_0/Q4_0` | `4.641 GiB` | `14.420 GiB` | `2.559 GiB` | `+1.080 GiB` | `5` | **RAM-Hybrid 0-SSD** |
| **2C** | Windows 11 WDDM | `Q5_K_M` (`10.8355`) + `0.8032` | **512K** | `OctaveKV 3-bit` | `3.050 GiB` | `13.420 GiB` | `1.969 GiB` | `+1.080 GiB` | `5` | **RAM-Hybrid 0-SSD** |
| **3A** | Linux ROCm 10.2.0 | `Q4_K_M`/`IQ4_NL` (`9.1046`) + `0.8032` | **512K** | `Q4_0/Q4_0` | `4.641 GiB` | `15.248 GiB` | `0.000 GiB` | `+0.252 GiB` | `7` | **100% VRAM** |
| **3B** | Linux ROCm 10.2.0 | `Q4_K_M`/`IQ4_NL` (`9.1046`) + `0.8032` | **512K** | `OctaveKV 3-bit` | `3.050 GiB` | `13.658 GiB` | `0.000 GiB` | `+1.842 GiB` | `7` | **100% VRAM** |
| **3C** | Windows 11 WDDM | `Q4_K_M`/`IQ4_NL` (`9.1046`) + `0.8032` | **512K** | `OctaveKV 3-bit` | `3.050 GiB` | `13.658 GiB` | `0.000 GiB` | `+0.842 GiB` | `7` | **100% VRAM** |

---

## 6. Patch Verification & Build Commands

```bash
# 1. Verify minicpm5_moe_arch.patch and all 9 strata-llama runtime hook files
bash tools/APPLY-MINICPM5-PATCH.sh --check

# 2. Apply arch patch idempotently (if not already applied) and verify hooks
bash tools/APPLY-MINICPM5-PATCH.sh

# 3. Build strata-llama for gfx1101 + run hipBLASLt 1.5.0 tuning + 5-gate self-test
bash tools/BUILD-AND-TUNE-MINICPM5-ROCM102-LINUX.sh
bash tools/BENCH-MINICPM5-RX7800XT-LINUX.sh --self-test
```

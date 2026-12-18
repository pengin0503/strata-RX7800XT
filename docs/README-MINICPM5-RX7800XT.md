# MiniCPM5-15B-A2.5B + DSpark Optimization for AMD Radeon RX 7800 XT (16 GB, `gfx1101`)

> **Primary Target**: **Windows 11 WDDM** (`14.50 GiB` / `14,848 MiB` WDDM anti-sawtooth VRAM cap, `25.50 GiB` usable DDR5 RAM on Ryzen 7 9700X + 32 GB DDR5) with full parity for **Ubuntu 24.04.5 LTS + ROCm 10.2.0** (`15.50 GiB` / `15,872 MiB` VRAM cap, `27.50 GiB` usable DDR5 RAM).
> **Branch / Scope**: Dedicated branch `feat/rx7800xt-minicpm5-opt` (base: `rx7800xt-opt`), completely isolated from PR #20 (Qwen4) and PR #21 (Gemma 4 + Gemma-Next).
> **Hard Invariants**: All **12** `STRATA_MINICPM5_*` optimization flags (6 native MiniCPM5 + 6 Qwen4-ported) are **opt-in default-OFF** (`ΔKLD = 0.0` when unset; `ΔKLD <= 0.005` Silver / `<= 0.001` Gold when enabled), **strict 0-SSD** (`Pagefile / SwapUsed == 0`, `ssd_spill_gib == 0.0`), and `ink_*` files are completely untouched.

## Target Model Stack (256K–512K Dual-Quant Premise for Windows 11 Primary / Linux Parity)

| Role / Target Profile | Model / Quant | Exact Size | Context / KV | Notes |
| --- | --- | --- | --- | --- |
| **Profile 1 (256K 100% VRAM Primary)** | [`bartowski/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) — **`Q5_K_M`** ([file](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF/blob/main/MiniCPM5-15B-A2.5B-Q5_K_M.gguf)) | `11,634,537,760` B (**`10.8355 GiB`**) | **Win11 100% VRAM**: 256K `OctaveKV 3-bit` (`+0.636 GiB` headroom); Linux: 256K `Q4_0/Q4_0` or `OctaveKV 3-bit` | `auto_quant_v2` + `calibration-v6` imatrix (`6.20 bpw`); keeps all 28 attention layers, Layer 0 dense FFN, all 27 shared experts, `token_embd`, and `output.weight` at **`Q8_0`** |
| **Profile 2 (512K High-Quality Dual-Mode)** | [`bartowski/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) — **`Q5_K_M`** ([file](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF/blob/main/MiniCPM5-15B-A2.5B-Q5_K_M.gguf)) | `11,634,537,760` B (**`10.8355 GiB`**) | **Win11 RAM-hybrid 0-SSD**: 512K `OctaveKV 3-bit` (`1.969 GiB` DDR5 spill); Linux: 512K `OctaveKV 3-bit` (100% VRAM) or `Q4_0/Q4_0` (`2.559 GiB` DDR5 spill) | Pairs with Zen 5 AVX-512 cold-expert mailbox + MIRA elastic hotset rebalancer (`3,148/4,320` hot experts pinned in VRAM, `0-SSD`) |
| **Profile 3 (512K 100% VRAM Dual-Quant)** | [`bartowski/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) — **`Q4_K_M`** / **`IQ4_NL`** | `9,775,936,800` B (**`9.1046 GiB`**) | **Win11 & Linux 100% VRAM**: 512K `OctaveKV 3-bit`; Linux also fits 512K `Q4_0/Q4_0` | `5.21 bpw` dual-quant (`Q4_K_M` or non-linear `IQ4_NL`); leaves **`+0.842 GiB`** VRAM headroom on Windows 11 WDDM (`+1.842 GiB` on Linux ROCm 10.2.0) |
| **Speculative Draft (DSpark)** | [`openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF) — **`BF16`** ([file](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/blob/main/MiniCPM5-15B-A2.5B-DSpark.gguf)) | `862,445,472` B (**`0.8032 GiB`**) | Shared embeddings & LM head, 5 layers tapping `[1, 7, 13, 19, 25]` | Official block-diffusion speculative draft (`block_size=7` in 100% VRAM, `5` in light RAM-hybrid, lossless target distribution, mean acceptance 4.12–5.77 tok/step) |

## Exact 33-Layer Combined VRAM Budget (28L Target + 5L DSpark + `0.70 GiB` Scratch)

Host caps: **Windows 11 WDDM (Primary)** (`14.50 GiB` / `14,848 MiB` VRAM, `25.50 GiB` usable DDR5 RAM) | **Ubuntu 24.04.5 LTS + ROCm 10.2.0 (Secondary)** (`15.50 GiB` / `15,872 MiB` VRAM, `27.50 GiB` usable DDR5 RAM).

| Profile | Platform | Quant + DSpark | Context | KV Format | 33L KV | Peak VRAM | DDR5 RAM Spill | Headroom | DSpark Block | Mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Profile 1C (Primary)** | **Windows 11 WDDM** | `Q5_K_M` (`10.8355`) + DSpark (`0.8032`) | **256K** | `OctaveKV 3-bit` | `1.525 GiB` | **`13.864 GiB`** | `0.000 GiB` | `+0.636 GiB` | `7` | **100% VRAM** |
| **Profile 2C** | **Windows 11 WDDM** | `Q5_K_M` (`10.8355`) + DSpark (`0.8032`) | **512K** | `OctaveKV 3-bit` | `3.050 GiB` | **`13.420 GiB`** | `1.969 GiB` (`0-SSD`) | `+1.080 GiB` | `5` | **RAM-Hybrid 0-SSD** |
| **Profile 3C** | **Windows 11 WDDM** | `Q4_K_M` / `IQ4_NL` (`9.1046`) + DSpark (`0.8032`) | **512K** | `OctaveKV 3-bit` | `3.050 GiB` | **`13.658 GiB`** | `0.000 GiB` | `+0.842 GiB` | `7` | **100% VRAM** |
| **Profile 1A** | Linux ROCm 10.2.0 | `Q5_K_M` (`10.8355`) + DSpark (`0.8032`) | **256K** | `Q4_0/Q4_0` | `2.320 GiB` | **`14.659 GiB`** | `0.000 GiB` | `+0.841 GiB` | `7` | **100% VRAM** |
| **Profile 1B** | Linux ROCm 10.2.0 | `Q5_K_M` (`10.8355`) + DSpark (`0.8032`) | **256K** | `OctaveKV 3-bit` | `1.525 GiB` | **`13.864 GiB`** | `0.000 GiB` | `+1.636 GiB` | `7` | **100% VRAM** |
| **Profile 2A** | Linux ROCm 10.2.0 | `Q5_K_M` (`10.8355`) + DSpark (`0.8032`) | **512K** | `OctaveKV 3-bit` | `3.050 GiB` | **`15.389 GiB`** | `0.000 GiB` | `+0.111 GiB` | `7` | **100% VRAM** |
| **Profile 2B** | Linux ROCm 10.2.0 | `Q5_K_M` (`10.8355`) + DSpark (`0.8032`) | **512K** | `Q4_0/Q4_0` | `4.641 GiB` | **`14.420 GiB`** | `2.559 GiB` (`0-SSD`) | `+1.080 GiB` | `5` | **RAM-Hybrid 0-SSD** |
| **Profile 3A** | Linux ROCm 10.2.0 | `Q4_K_M` / `IQ4_NL` (`9.1046`) + DSpark (`0.8032`) | **512K** | `Q4_0/Q4_0` | `4.641 GiB` | **`15.248 GiB`** | `0.000 GiB` | `+0.252 GiB` | `7` | **100% VRAM** |
| **Profile 3B** | Linux ROCm 10.2.0 | `Q4_K_M` / `IQ4_NL` (`9.1046`) + DSpark (`0.8032`) | **512K** | `OctaveKV 3-bit` | `3.050 GiB` | **`13.658 GiB`** | `0.000 GiB` | `+1.842 GiB` | `7` | **100% VRAM** |
| **128K Reference** | Win11 / Linux | `Q5_K_M` (`10.8355`) + DSpark (`0.8032`) | 128K | `K8V4` (Win) / `Q8_0` (Lin) | `1.676` / `2.191 GiB` | `14.015` / `14.530 GiB` | `0.000 GiB` | `+0.485` / `+0.970 GiB` | `7` | **100% VRAM** |

## All 12 Opt-In Default-OFF Flags (`ΔKLD = 0.0` When Unset)

### 6 Native MiniCPM5 Flags

| Environment Variable | Default | Header | Purpose |
| --- | --- | --- | --- |
| `STRATA_MINICPM5_RDNA3_FA` | `0` | `engine/include/strata/kernels/minicpm5_rdna3.hpp` | `head_dim=128` RDNA 3 WMMA FlashAttention + fused Gated Attention (`σ(gate) ⊙ attn_out`) |
| `STRATA_MINICPM5_MOE_RDNA3` | `0` | `engine/include/strata/kernels/minicpm5_rdna3.hpp` | 160E top-16 sigmoid router (`exp_probs_b.bias`, `norm_topk_prob`, `3.66` scaling) + Wave32 `n_ff_exp=512` SiLU-GLU |
| `STRATA_MINICPM5_DUAL_STREAM` | `0` | `engine/include/strata/kernels/minicpm5_rdna3.hpp` | Dual-Stream Shared + Routed MoE overlap (without setting `GPU_MAX_HW_QUEUES`) |
| `STRATA_MINICPM5_NT_MALL` | `0` | `engine/include/strata/kernels/minicpm5_rdna3.hpp` | GFX11 64 MiB MALL policy: `NT_STREAMING` for cold routed experts, `L2_PINNED` for L0 dense + 27 shared experts + 5L DSpark |
| `STRATA_MINICPM5_PREFETCH_ROUTE` | `0` | `engine/include/strata/kernels/minicpm5_rdna3.hpp` | LES 1.0 prefetch-routing (`attn_norm` → `exp_probs_b.bias` overlap) |
| `STRATA_MINICPM5_DSPARK` | `0` | `engine/include/strata/kernels/minicpm5_dspark_rdna3.hpp` | Lossless DSpark block-7 speculative verification + adaptive 7/5/4 block sizing & short-output (`<=16`) guard |

### 6 Qwen4-Ported MiniCPM5 Flags

| Environment Variable | Default | Header | Purpose |
| --- | --- | --- | --- |
| `STRATA_MINICPM5_OCTAVE_KV` | `0` | `engine/include/strata/kernels/minicpm5_octave_kv_rdna3.hpp` | OctaveKV / Polar 3.0-bit & 3.5-bit KV compression with 128-token sink + 2048-token recent window protection (`3.050 GiB` @ 512K 33L, `ΔKLD <= 0.005`) |
| `STRATA_MINICPM5_HOTSET_REBALANCE` | `0` | `engine/include/strata/core/minicpm5_hotset_rebalancer.hpp` | Unified MIRA hot-stage cache, EMA Zipf online router hotset tracker, RDNA 3 MALL pinning, and elastic VRAM–RAM rebalancer (strict 0-SSD) |
| `STRATA_MINICPM5_ZEN5_COLD_EXPERT` | `0` | `engine/include/strata/kernels/minicpm5_zen5_cold_expert.hpp` | Ryzen 7 9700X Zen 5 AVX-512 cold-expert fastpath (cores 0–6) + lock-free zero-copy MoE mailbox (Core 7 reserved for WDDM/HIP/KFD submit) |
| `STRATA_MINICPM5_TRUSTKL_TOPK` | `0` | `engine/include/strata/core/minicpm5_trustkl_topk.hpp` | ReMoE Trust-KL dynamic top-K router & cold-tail pruner (`K=16` preserved in VRAM/high-entropy; cold tail pruned down to `K_min=12` with `ΔKLD <= 0.005` and exact `3.66` weight re-normalization) |
| `STRATA_MINICPM5_MONOMOE` | `0` | `engine/include/strata/kernels/minicpm5_monomoe_gfx1101.hpp` | 60-CU persistent MonoMoE fused dispatch, format-agnostic dequant tile selector (`Q5_K_M`/`Q4_K_M`/`IQ4_NL`), 256-bit GDDR6 `dwordx4` tile planner & waste-cut |
| `STRATA_MINICPM5_OS_TUNE` | `0` | `engine/include/strata/platform/minicpm5_os_tune.hpp` | Win11 `14,848 MiB` WDDM anti-sawtooth hysteresis + `SeLockMemoryPrivilege` 2 MiB large pages & Linux THP (`MADV_HUGEPAGE`) + `MADV_WILLNEED` + `mlock` + `SwapUsed == 0` verifier (`15,872 MiB` cap) |

## Quick Start — Windows 11 (Primary, 14,848 MiB WDDM Cap)

See [`docs/MINICPM5_RUNTIME_WIRING_GUIDE.md`](MINICPM5_RUNTIME_WIRING_GUIDE.md) for the complete 12-flag `strata-llama` runtime wiring map, DSpark BF16 vs. `Q4_K_M` tradeoffs, and 256K–512K VRAM/RAM budgets.

```powershell
# 1. Download MiniCPM5 GGUF stack (Q5_K_M / Q4_K_M / IQ4_NL + DSpark BF16)
.\tools\DOWNLOAD-MINICPM5-STACK-WIN11.ps1

# 2. Build for gfx1101 + tune hipBLASLt for MiniCPM5 GEMM shapes
.\tools\BUILD-AND-TUNE-MINICPM5-WIN11.ps1

# 3. Serve 256K primary (Q5_K_M + DSpark + OctaveKV 3-bit, 100% VRAM @ 13.864 GiB) or 512K (IQ4_NL 100% VRAM @ 13.658 GiB)
.\tools\SERVE-MINICPM5-RX7800XT-WIN11.ps1 -Preset q5-256k-octave -EnableOpt -EnableQwen4Ports
.\tools\SERVE-MINICPM5-RX7800XT-WIN11.ps1 -Preset iq4nl-512k-vram -EnableOpt -EnableQwen4Ports

# 4. Watch live Dedicated/Shared VRAM, System RAM & Pagefile 0-SSD alerts (>14.50 GiB VRAM / >25.50 GiB RAM)
.\tools\ROCM-TELEMETRY-MINICPM5-WIN11.ps1 -Format table -Interval 1
.\tools\ROCM-TELEMETRY-MINICPM5-WIN11.ps1 -DryRun

# 5. Install & manage Windows Task Scheduler background service (-Action install|uninstall|status|start|stop)
.\tools\INSTALL-MINICPM5-SERVICE-WIN11.ps1 -Action install `
  -Preset q5-256k-octave `
  -ModelPath "K:\Strata\models\minicpm5\MiniCPM5-15B-A2.5B-Q5_K_M.gguf" `
  -EnableOpt -EnableQwen4Ports -StartNow
.\tools\INSTALL-MINICPM5-SERVICE-WIN11.ps1 -Action status
```

## Secondary Platform — Ubuntu 24.04.5 LTS + ROCm 10.2.0 (15,872 MiB Cap)

```bash
# 1. Download MiniCPM5 GGUF stack & verify arch patch / runtime-wired STRATA_MINICPM5_* hooks
bash tools/DOWNLOAD-MINICPM5-STACK-LINUX.sh
bash tools/APPLY-MINICPM5-PATCH.sh --check

# 2. Build for gfx1101 + tune hipBLASLt 1.5.0 for MiniCPM5 GEMM shapes
bash tools/BUILD-AND-TUNE-MINICPM5-ROCM102-LINUX.sh

# 3. Serve 256K primary (Q5_K_M + DSpark, 100% VRAM) or 512K (Q5_K_M OctaveKV / Q4_K_M / IQ4_NL)
bash tools/SERVE-MINICPM5-RX7800XT-LINUX.sh \
  --preset 256k-q5-vram \
  --model /path/to/MiniCPM5-15B-A2.5B-Q5_K_M.gguf \
  --draft /path/to/MiniCPM5-15B-A2.5B-DSpark.gguf \
  --enable-opt --pin-zen5-cores

# 4. Watch live ROCm & SwapUsed==0 telemetry or install systemd user service
bash tools/ROCM-TELEMETRY-MINICPM5-LINUX.sh --dry-run
bash tools/INSTALL-MINICPM5-SERVICE-LINUX.sh --dry-run

# 5. Run Antigravity 256K-512K turnkey verification & 5-gate benchmark (sandbox-safe --self-test / --dry-run)
bash tools/AGY-VERIFY-MINICPM5-256K-512K-LINUX.sh --self-test
bash tools/AGY-VERIFY-MINICPM5-256K-512K-LINUX.sh --dry-run
bash tools/BENCH-MINICPM5-RX7800XT-LINUX.sh --self-test
```

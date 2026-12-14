# Strata — personal fork, tuned for one RX 7800 XT machine

> **This is a personal fork. It is not a general-purpose release.**
>
> Everything here is tuned for the single PC listed below. There is no
> support for other hardware, and issues or pull requests about this fork
> will not be answered — please use the upstream project instead:
> **https://github.com/Niko1221/Strata**

日本語: これは個人用のフォークです。下記の1台のPC専用に最適化しており、
他の環境での動作は保証しません。不具合の報告や質問は本家
[Niko1221/Strata](https://github.com/Niko1221/Strata) へお願いします。

## Target machine & supported Linux scope (Round 32, 2026-12-14)

| | |
|---|---|
| Primary GPU | AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM, 60 CUs, Wave32, 64 MiB MALL) — ROCm 10.2 (`STRATA_HIP_SAFE_CAP_MIB=15872` headless) |
| Secondary / Expansion GPU | NVIDIA GeForce RTX 3060 (`sm_86`, Linux CUDA, multi-GPU / split-engine preserved) |
| CPU | AMD Ryzen 7 9700X (Zen 5 AVX-512; AVX2 & portable fallbacks preserved) |
| RAM | 32 GB DDR5 |
| OS | **Ubuntu 24.04.5 LTS (Linux exclusive — Windows/WDDM/DXGI support retired in R32)** |

The optimisations live on the **`rx7800xt-opt`** branch. The `main` branch
is an unmodified mirror of upstream.

### Round 17–32 Highlights (`Qwen4-35B-A3B` Swift GGUF & Engine Quality)

- **4-in-1 Fused PLE Kernel (`STRATA_Q4_FUSED_PLE=1`, default ON, `Delta-KLD=0.0`)**: Fuses `hc_norm(ple_key)` + `hc_norm(h)` + `ple_gate` + `hc_norm(gv)` into a single `ple_norm_gate_norm_fused` launch (`engine/src/q4lite/q4_glue.cu`), keeping `D=2048` in VGPRs across both `gfx1101` (ROCm 10.2) and `sm_86` (CUDA RTX 3060) and eliminating 3 launches + 6 global VRAM passes per PLE layer.
- **Wave32 DPP Consolidation & Zero Alignment Violations**: Unified Wave32 butterfly shuffles/reductions onto `strata::core::wave32_*` (`hip_wave32_primitives.cuh`), fixed `old=0, bound_ctrl=false` DPP bugs and strict-aliasing UB, and achieved **P0=0 / P1=0 / P2=0** across 234 GPU kernel files (`tools/audit_shared_align.py`).
- **Ubuntu Linux Exclusive Slimming (R32)**: Retired Windows/WDDM/DXGI scripts, `.ps1`/`.bat` tooling, and `win11_wddm_fixed_arena.hpp` while keeping Linux CUDA (`sm_86`), multi-GPU/split-engine, and CPU AVX2/portable fallbacks intact.
- **Full RX 7800 XT Feature Wiring (R31)**: Wired all non-rejected RX 7800 XT engine/serve/UI modules (`pending_cuda_error`, `rx7800xt_waste_cut`, `layer_knapsack_cache`, `mtp_expert_prefetch`, `kv_elastic_rx7800xt`, `mix_spec_prob`, `agent_harness`, `entropy_spec_coscheduler`, `vram_ledger`, `Rx7800XtHeaderPill`, `os-runtime-profile`, `LocalRlhfSetting`, `LocalRlhfCompareCard`), while keeping benchmark-rejected experiments (`alesha-v3`, `rdna3_bf16_wmma_fa`, `qsa_indexer_int8_hip`) OFF.

## Qwen4-35B-A3B (newest work, 2026-12-07)

This fork also runs **Qwen4-35B-A3B** (`qwen4_exp`, both Unsloth `UD-IQ3_S` and
`SC117 GSQ-RCO IQ3_XXS + PLE Q5_1 + LPFchan Multilingual-Fix-LoRA`) on the
RX 7800 XT. Upstream's Qwen4 path (PR #7774) targets NVIDIA / V100 and fails on
gfx1101; this fork ports and tunes it for RDNA3 through Wave 25 + PR #20.

Final mainline (`rx7800xt-opt`, Wave 21–25 + PR #20): the Wave 10–15 default-ON
4-switch combo (`STRATA_GDN_CHUNK=2`, `STRATA_GGUF_HEADER_CACHE=1`,
`STRATA_GDN_NAN_GUARD=1`, `STRATA_ZEN5_6WORKERS=1`) plus Windows HIP default
sliced prefix pinning (`14848 MiB` safe cap, without `GPU_MAX_HW_QUEUES=1`),
native GPU `lm_head` LoRA (`verify_kernels.cu`), and opt-in
`STRATA_EXP_MODE_DEC=7` (decode-only LDS MoE `gate/up` + `down` kernels for
`IQ3_XXS`/`IQ2_XXS`/`IQ2_XS`), with `--mtp mtp-rt-q4 --spec 3 --kv int8`.
Measured on the target machine, against llama.cpp b12973 (Vulkan):

| Metric | This fork (`rx7800xt-opt`) | llama.cpp b12973 | Delta |
|---|---:|---:|---:|
| Decode 32K — `IQ3_XXS` (`STRATA_EXP_MODE_DEC=7`, no LoRA / GPU LoRA) | **126.42** (`ja`) / **109.73** (`ja` + LoRA) / **161.03 tok/s** (`code` + LoRA) | 36.26 / 40.85 tok/s (MTP on) | **3.49x / 3.94x** |
| Decode 32K — `UD-IQ3_S` (Japanese / code) | **118.00 / 143.47 tok/s** (peak **121.50 / 144.99**) | 36.26 / 40.85 tok/s (MTP on) | **3.25x / 3.51x** |
| Prefill 16K | **3,989 tok/s** (`--prefill 16384`: **4,152 tok/s**, peak **4,163**; `IQ3_XXS` + LoRA: **3,904 / 4,092**) | — | |
| Prefill 96K (128K ctx) | **3,732 tok/s**, needle 3/3 (decode **111.35**) | does not fit | |
| Prefill 192K (256K ctx) | **3,271 tok/s**, needle 3/3 (decode **96.39**) | does not fit | |
| System RAM | **~24 GB** | 29.6–30.4 GB | **-5 to -6 GB** |

Details: `docs/RX7800XT_2026-12-07_SUMMARY.md`, `docs/RX7800XT_MEASURED_LEDGER.md`,
`docs/QWEN4_35B.md`, and `docs/research/qwen4-wave*-results.md`.
The PLE (n-gram) table (~11.5 GB) is still read from SSD by design;
everything else is resident in VRAM + RAM.

## Inkling 2 Mini — what is different from upstream

Engine changes for the Inkling 2 HIP path (based on upstream engine
0.1.70), plus the upstream 0.2.24 app refresh with the 7-day archived-chat
auto-deletion disabled by fork policy:

- Fused SWA prefill (chunk 2048), fused loop control, Q8_G32 dense trunk
- IQ3_S LDS look-up-table fast paths, FP8 KV cache, 60-CU resource fix
- Prefill MoE IQ3_S LDS decode and split-KV decode for long contexts
- Q8_G32 WMMA prefill with early BF16 trunk release
- Fused O-projection + ShortConv4 + residual path, branchless IQ3_S LDS LUT
- LDS-cached, vectorised F_Q8ROW unembed and DFlash 2 head (uint4 loads)
- MALL (64 MB Infinity Cache) non-temporal bypass for B=1 IQ3_S MoE W13
- GSQ-RCO fast paths for the remaining MoE tensors: `w13` for
  `IQ2_S` / `IQ2_XS` / `IQ1_S`, and `w2` `Q2_0` (type 42) — 48/48 MoE
  tensors covered, with RDNA3 NT-bypass + `fdot2_f32`
- Fast `IQ4_NL` / `Q2_0` 16-element decode in the `w2` prefill WMMA
  kernels (24/24 layers)
- KV-pool pre-sizing, with opt-in `STRATA_INK_KV_PRESIZE_MAX_CTX`
  (default `32768` in the desktop app host; see Context below)
- DXGI WDDM video-memory budget monitoring (ported from the Qwen engine)
- Adopted upstream work: PRs #7442 and #7446 in full; #7443, #7445 and
  #7460 in part; #7009 (8-wave grouped MoE) and #7110 (prefill chunk knob);
  #7112 (tiled ViT full attention); issues #6748 (opt-in zero-copy mmap
  for experts), #7497 (RNG seed fix), #7561 (VRAM reserve knob) and
  #7578 (Windows iGPU guard)

## Inkling 2 Mini — measured results

All numbers below are the latest measured on the target machine
(Abiray IQ3_S pack, KV fp8, DFlash 2 where noted), compared with stock
upstream 0.1.70 on the same machine. Earlier intermediate results have
been removed — the git history keeps them.

| Metric | Stock upstream 0.1.70 | This fork (`rx7800xt-opt`) | Delta |
|---|---:|---:|---:|
| Trunk VRAM | 1,780 MiB | **551 MiB** | **-69%** |
| Max context | 32K (fp16) | **128K daily / 192K verified** (153K needle PASS) | **4x–6x** |
| Bench prefill (4K) | 1,391.9 tok/s | **2,237.1 tok/s** | **+60.7%** |
| Bench decode (4K, plain) | 42.5 tok/s | **64.6 tok/s** | **+52.0%** |
| Probe plain (code / chat) | 49.8 / 49.7 tok/s | **73.97 / 73.94 tok/s** | **+48.5% / +48.8%** |
| Probe DFlash 2 (code / chat) | 72.8 / 45.7 tok/s | **106.25 / 70.29 tok/s** | **+45.9% / +53.8%** |

Vision (tiled ViT full attention, #7112), measured on the same GPU:
**2.64 s** at 1024×1024 and **9.73 s** at 2048×2048.

## Context and KV pre-sizing

Phase 1 S1/S2 (`fc7f72f3`) + KV-pool pre-sizing (`c093f0d3`),
PC-verified 2026-12-03 on HEAD `21af3ec6`:

- KV pools pre-size cleanly at 128K (Global 2,056 MiB + SWA 85 MiB at
  slot allocation); bench decode at 128K context is 56.7–58.2 tok/s
  (long-context figure — not comparable with the 4K bench above)
- Context raised to **192K (196608), all gates passed**: selfcheck clean,
  64-token greedy parity vs 128K exact, 153K-token needle test passed
  (prefill 639.9 tok/s, decode 13.2 tok/s at 153K context)
- 256K reaches the VRAM reserve wall (SWA pool falls back to lazy
  allocation, no corruption); 192K is the highest fully pre-sized context
- Note: full 128K pre-sizing trades expert-arena residency for KV
  capacity; setting `STRATA_INK_KV_PRESIZE_MAX_CTX=32768` (default in
  the desktop app host) restores +1.54 GiB VRAM headroom and full
  DFlash 2 speed

## No warranty, no support

This fork is published as-is for transparency and personal backup. If you
download it for a different machine, expect it to be untested there —
the stock upstream release is the right choice for almost everyone.

## License

This fork as a whole is **LGPL-3.0-or-later**: the combined work and this
fork's original additions and modifications are released under the GNU
Lesser General Public License v3 or later (see [NOTICE](NOTICE),
[COPYING.LESSER](COPYING.LESSER), and [COPYING](COPYING)).

Upstream components remain MIT under their original notices, preserved
unchanged: Strata (Niko1221 and contributors — the [LICENSES/MIT.txt](LICENSES/MIT.txt)
is that upstream MIT text), ggml, and llama.cpp.

The mix/MIX1 components derived from MistVVK's XeStrata /
llm-weight-tools are **0BSD AND LGPL-3.0-or-later**; the per-file
`SPDX-License-Identifier` headers in those files govern.

Components under `notices/` and `third_party/` keep their own licenses.

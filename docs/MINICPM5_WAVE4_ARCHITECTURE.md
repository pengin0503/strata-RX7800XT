# MiniCPM5-15B-A2.5B + DSpark Wave 4 Optimization Architecture (`RX 7800 XT` / `gfx1101` + `Ryzen 7 9700X`)

> **Scope**: Wave 4 architecture specification for `openbmb/MiniCPM5-15B-A2.5B` (28 layers: Layer 0 dense FFN `n_ff=8192` + Layers 1–27 MoE `160E top-16`, `n_ff_exp=512`, `1 shared expert`, Gated GQA `32Q/2KV`, `head_dim=128`) paired with `openbmb/MiniCPM5-15B-A2.5B-DSpark` (5-layer block-diffusion draft, `33L` combined KV).
> **Target Hosts**:
> - **Ubuntu 24.04.5 LTS + ROCm 10.2.0**: RX 7800 XT (`gfx1101`, `15.50 GiB` / `15,872 MiB` safe VRAM, `27.50 GiB` usable DDR5-5600 RAM).
> - **Windows 11 WDDM**: RX 7800 XT (`gfx1101`, `14.50 GiB` / `14,848 MiB` safe VRAM, `25.50 GiB` usable DDR5-5600 RAM).
> - **CPU**: AMD Ryzen 7 9700X (8C/16T Zen 5, native 512-bit AVX-512, 32 GiB DDR5-5600).
> **Hard Invariants**: All **12** `STRATA_MINICPM5_*` flags are strictly **opt-in default-OFF** (`ΔKLD = 0.0` when unset or `"0"`), `GPU_MAX_HW_QUEUES` remains unset, `SwapUsed == 0` (**strict 0-SSD**), and `ink_*` files remain untouched.

---

## 1. RDNA 3 Wave32 WMMA, LDS Swizzle, `fattn-tile`/`fattn-vec` NT-MALL Bypass & `mmvq` GEMV

### 1.1 `gfx1101` Compute & Memory Geometry
The RX 7800 XT (`gfx1101`) provides **60 CUs (30 WGPs)**, **Wave32** native execution, **64 KiB LDS per CU** (`32` banks × `4 B` = `128 B` bank stripe), **64 MiB Infinity Cache (MALL)** (`~2,100 GB/s`), and a **256-bit GDDR6** bus (`624 GB/s` peak, `~500 GB/s` effective).

### 1.2 Wave32 WMMA FlashAttention + Fused Gated Attention (`STRATA_MINICPM5_RDNA3_FA=1`)
- **1:1 GQA-to-WMMA Mapping**: MiniCPM5 uses `32 Q / 2 KV` heads (`G = 16`, `head_dim = 128`). In `WmmaFaGatedContract` (`engine/include/strata/kernels/minicpm5_rdna3.hpp`), `G = 16` maps directly to `16×64×16` RDNA 3 WMMA tiles (`4 waves/WG = 128 threads`, `<= 64 VGPRs` target, `<= 64 KiB` LDS).
- **Fused Gated-Attention + RoPE + RMSNorm LDS Contract**: `FusedGatedAttnLdsContract` stages `attn_out ⊙ σ(gate)` (`wqkv_gate` sigmoid) in Wave32 LDS (`12,816 B` total LDS footprint) before the `wo` projection, eliminating one full GDDR6 write+read round-trip of `n_embd_q = 4096` FP16 across all 28 layers (`229,376 B/tok` write + `458,752 B/tok` round-trip saved).
- **LDS XOR Bank Swizzle**: `lds_xor_swizzle_col` (`engine/include/strata/kernels/minicpm5_monomoe_gfx1101.hpp`) applies XOR bank-swizzle addressing for 128-bit (`dwordx4`) LDS vector loads/stores across the 32 LDS banks with zero extra LDS capacity overhead.

### 1.3 `fattn-tile` / `fattn-vec` NT-MALL Bypass (`STRATA_MINICPM5_NT_MALL=1`)
- **Long-Context KV Streaming**: In `fattn-tile.cuh` and `fattn.cu`, when `STRATA_MINICPM5_NT_MALL=1` and `seq_kv > 32768`, cold KV cache reads in `fattn-tile` / `fattn-vec` use non-temporal (`NT_STREAMING` / `__builtin_nontemporal_load`) hints to bypass the 64 MiB MALL.
- **48 MiB Hot Pin Budget**: `evaluate_gfx11_mall_policy` and `plan_minicpm5_rdna3_mall` reserve up to **48 MiB** of the 64 MiB MALL (`L2_PINNED`) for Layer 0 dense FFN, 27 shared experts, routers, and 5L DSpark draft weights, preventing cold routed experts and >32K KV pages from thrashing hot weights out of MALL.

### 1.4 `mmvq` Wave32 GEMV (`strata_is_minicpm5_mmvq_target`)
- For decode (`batch = 1..4`) quantized matrix-vector projections in `mmvq.cu`, `strata_is_minicpm5_mmvq_target` enables `rdna3_4rows` Wave32 tiling (`calc_nwarps(..., rdna3_4rows=true)`) paired with `strata_mmvq_nt_mall_prefetch` when `STRATA_MINICPM5_NT_MALL=1`, saturating the 256-bit GDDR6 channels with coalesced `dwordx4` (`16 B`) loads.

---

## 2. MoE 160-Expert Bucket Pack, Fused SwiGLU-Q8_1 Epilogue & Trust-KL Top-K

### 2.1 160-Expert Topology & Wave32 Tile Contract
Layers `1–27` (27 MoE layers) each contain **160 routed experts** (`top-16`, `n_ff_exp = 512`, `n_embd = 2048`) plus **1 shared expert** (`n_ff_exp = 512`). The router computes FP32 `sigmoid(logits) + exp_probs_b.bias`, selects top-16, normalizes (`norm_topk_prob = true`), and scales by `3.66`.
- `MoeWave32TileContract` (`16×32×32` tiles) divides `n_ff_exp = 512` into **16** `N_tile = 32` tiles and `n_embd = 2048` into **64** `K_tile = 32` tiles—completely tail-free at `48 VGPRs` and `6,144 B` LDS.

### 2.2 160-Expert Bucket Pack + Fused SwiGLU-Q8_1 Epilogue (`STRATA_MINICPM5_MOE_RDNA3=1`, `STRATA_MINICPM5_MONOMOE=1`)
- **Bucket Pack & Persistent 60-CU Grid**: `mmq.cu`, `mmid.cu`, and `minicpm5_monomoe_gfx1101.hpp` pack active `(token, expert)` pairs into contiguous 160-expert buckets and dispatch a persistent **60-CU MonoMoE grid** with format-agnostic dequant tile selection (`Q5_K_M`, `Q4_K_M`, `IQ4_NL`) and zero-work launch elimination (`waste-cut`).
- **Fused SwiGLU-Q8_1 Epilogue**: The `gate` and `up` projections (`2048 → 512`) fuse `SiLU(gate) * up` directly in registers/LDS and quantize the `512`-dim intermediate activation to `Q8_1` (`16` blocks of `32` elements, tail-free) in the epilogue before the `down` projection (`512 → 2048`), eliminating intermediate FP16/FP32 global memory writeback.

### 2.3 ReMoE Trust-KL Dynamic Top-K (`STRATA_MINICPM5_TRUSTKL_TOPK=1`)
- `minicpm5_trustkl_topk.hpp` preserves full `K = 16` whenever all selected experts are VRAM-resident or token routing entropy (`H(p) / ln(16) > 0.98`) is high.
- For skewed tokens with RAM-resident cold-tail experts, it prunes up to 4 low-mass tail experts (`K_min = 12`, `0 MiB` extra VRAM), enforcing `ΔKLD <= 0.005` (`sqrt(2 * kld_cap)` tail mass bound) and exact `3.66` weight renormalization with automatic unmodified backoff on any violation.

---

## 3. Adaptive DSpark Speculative Tree & Lossless Verifier (`ΔKLD = 0.0`)

### 3.1 5-Layer DSpark Draft & Feature Tap Ring Cache
- **Weights**: `openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF` (5 layers, `428.6M` params): **`862,445,472 B` (`0.8032 GiB`) BF16** by default, or **`~0.30 GiB` `Q4_K_M`** via `STRATA_MINICPM5_DSPARK_QUANT=q4_k_m` for tight Win11/high-bpw VRAM budgets.
- **5-Layer Feature Tap Ring Cache**: `FeatureTapRingCache` (`engine/include/strata/kernels/minicpm5_dspark_rdna3.hpp`) captures target hidden states at layers `[1, 7, 13, 19, 25]`, reuses accepted prefix taps (`reuse_accepted_prefix`), and invalidates rejected speculative positions.

### 3.2 Temperature-Aware Markov Speculative Tree (`STRATA_MINICPM5_DSPARK=1`)
- **Adaptive Block & Branch Sizing** (`DSparkPolicy::resolve_dynamic`, `MarkovTreeConfig::from_temperature`):
  - **Greedy / Coding (`temp <= 0.2`)**: Narrow chain (`max_branch = 1`), `block_size = 7` (100% VRAM), `5` (light RAM-hybrid, `spill <= 25%`), or `4` (heavy RAM-hybrid, `spill > 25%`).
  - **Creative / High-Entropy (`temp > 0.2`)**: Wider Markov tree (`max_branch = 2..3`, up to `16` nodes, `min_cum_survival` domain prior) to recover acceptance.
  - **Short-Output Guard**: Bypasses speculative drafting when `max_new_tokens <= 16`.
- **Lossless Verifier (`ΔKLD = 0.0`)**: `verify_block7_greedy` and `MarkovSpecTree::verify_greedy` verify draft paths against the target model's exact distribution, guaranteeing `ΔKLD = 0.0` (bit-equivalent target output).

---

## 4. 3-Tier Paged KV (`33L`) & Dual-Stream Zen 5 + GPU Scheduler

### 4.1 3-Tier Paged KV Architecture (`STRATA_MINICPM5_OCTAVE_KV=1`, `STRATA_MINICPM5_HOTSET_REBALANCE=1`)
Combined KV spans **33 layers** (`28L target + 5L DSpark`, `2 KV heads`, `head_dim = 128`, `16-token` pages):
1. **Tier 1 — Protected Sink + Recent Window (`2,176` tokens)**: First **128 sink tokens** (`8` pages) + last **2,048 recent tokens** (`128` pages) remain protected in `F16` (`512 B/tok/head`) or `Q8_0` (`272 B/tok/head`).
2. **Tier 2 — Polar OctaveKV (`3.0-bit` / `3.5-bit`)**: Older middle tokens undergo a Wave32 7-stage FWHT 128-dim Hadamard rotation (`O(D log D) = 896` ops vs `16,384` dense matmul ops) followed by Polar `3.0-bit` (`100 B/tok/head`) or `3.5-bit` (`118 B/tok/head`, K3+1QJL / V3) quantization—compressing 512K `33L` KV to **`3.050 GiB`** at `ΔKLD <= 0.005`.
3. **Tier 3 — 0-SSD DDR5-5600 RAM & Elastic Rebalancer**: `MiniCpm5ElasticRebalancer` + `MiniCpm5MiraHotStageCache` (`85% HOT / 15% STAGE`) + O(1) EMA Zipf hotset tracker spill excess cold routed experts to DDR5-5600 RAM while enforcing **`SwapUsed == 0`** (`<= 27.50 GiB` Linux / `<= 25.50 GiB` Win11).

### 4.2 256K & 512K 0-SSD VRAM / RAM Budgets (`33L` + `0.75 GiB` Scratch)

| Profile | Platform | Target + DSpark (`0.8032 GiB`) | Context | KV Format | Mode |
| --- | --- | --- | --- | --- | --- |
| **1A / 1B** | Linux ROCm 10.2.0 (`15.50 GiB`) | `Q5_K_M` (`10.8355 GiB`) | **256K** | `Q4_0` / `OctavePolar3_5` | **100% VRAM** (`0-SSD`) |
| **1C** | Win11 WDDM (`14.50 GiB`) | `Q5_K_M` (`10.8355 GiB`) | **256K** | `OctavePolar3_5` | **100% VRAM** (`0-SSD`) |
| **2A** | Linux ROCm 10.2.0 (`15.50 GiB`) | `Q5_K_M` (`10.8355 GiB`) | **512K** | `OctavePolar3_0` | **100% VRAM** (`0-SSD`) |
| **2B / 2C** | Linux / Win11 | `Q5_K_M` (`10.8355 GiB`) | **512K** | `Q4_0` (Lin) / `Octave3` (Win) | **RAM-Hybrid 0-SSD** |
| **3A / 3B / 3C** | Linux / Win11 | `Q4_K_M` / `IQ4_NL` (`9.1046 GiB`) | **512K** | `Q4_0` / `OctavePolar3_0` | **100% VRAM** (`0-SSD`) |

### 4.3 Dual-Stream Zen 5 + GPU Scheduler (`DUAL_STREAM`, `PREFETCH_ROUTE`, `ZEN5_COLD_EXPERT`, `OS_TUNE`)
- **GPU Dual-Stream + LES 1.0**: `build_dual_stream_moe_plan` (`STRATA_MINICPM5_DUAL_STREAM=1`) partitions the 60 CUs into **8 CUs** (shared expert) + **52 CUs** (16 routed experts) without setting `GPU_MAX_HW_QUEUES`. `build_les_prefetch_plan` (`STRATA_MINICPM5_PREFETCH_ROUTE=1`) predicts top-16 experts for layer `L+1` during layer `L`.
- **Zen 5 AVX-512 Cold-Expert Fastpath**: `minicpm5_zen5_cold_expert.hpp` (`STRATA_MINICPM5_ZEN5_COLD_EXPERT=1`) pins **cores `0–6`** to `n_ff_exp = 512` (`32` tail-free 16-wide AVX-512 tiles) cold-expert workers and reserves **core `7`** exclusively for HIP/KFD/WDDM GPU dispatch, communicating over a 64-byte cache-line-aligned lock-free SPSC `MiniCpm5ZeroCopyMoeMailboxSlot`.
- **OS Memory & WDDM Guardrails**: `STRATA_MINICPM5_OS_TUNE=1` (`minicpm5_os_tune.hpp`) applies Linux `MADV_WILLNEED | MADV_HUGEPAGE` + `mlock` (`SwapUsed == 0`) and Win11 DXGI `14,848 MiB` anti-sawtooth hysteresis (`STRATA_HIP_GRAPH=0`).

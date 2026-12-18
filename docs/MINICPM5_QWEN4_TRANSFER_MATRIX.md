# MiniCPM5-15B-A2.5B ← Qwen4-35B-A3B Optimization Transfer Matrix (RX 7800 XT / `gfx1101`)

> **Date**: 2026-12-07
> **Source Audit**: `pengin0503/Strata` PR #18 / PR #19 / PR #20 (`feat/rx7800xt-breakthrough-phase-abc`)
> **Target Branch**: `feat/rx7800xt-minicpm5-opt` (isolated from Qwen4 PR #20 and Gemma 4 PR #21; `ink_*` untouched)
> **Target Host**: Stock-clocked **AMD Radeon RX 7800 XT** (`gfx1101`, 60 CUs / 30 WGPs, Wave32, 64 MiB MALL, 16 GB VRAM; Linux ROCm 10.2.0 cap `15,872 MiB` / Win11 WDDM cap `14,848 MiB`) + **Ryzen 7 9700X** (8C/16T Zen 5 AVX-512) + **32 GB DDR5-5600** (**strict 0-SSD**, `SwapUsed == 0 kB`)

---

## 1. Architectural Delta: Qwen4-35B-A3B vs. MiniCPM5-15B-A2.5B

| Dimension | Qwen4-35B-A3B (PR #18/#19/#20 Source) | MiniCPM5-15B-A2.5B (Transfer Target) | Transfer Implication |
| :--- | :--- | :--- | :--- |
| **Total / Active Params** | `56.0B` total (`35.0B` backbone + `20.5B` Engram PLE + `0.45B` vision) / `3B` active | `15B` total / `2.5B` active (`Q5_K_M` = `10.8355 GiB`, `Q4_K_M` = `9.1046 GiB`) | No 14.31 GiB PLE table in Host RAM → full 32 GB DDR5 available for 256K/512K KV + cold-expert spillover |
| **Layer Structure** | 40 layers: **30 GatedDeltaNet (GDN)** + **10 QSA sparse attention** + 4-stream Hyper-Connections | 28 layers: **Layer 0 Dense MLP** (`8192`) + **Layers 1–27 MoE**; all 28 layers **pure Gated GQA** | GDN, QSA, PLE, MLA, and 4-stream HC are **not applicable**; RDNA3 WMMA FA applies to all 28 layers |
| **Attention Geometry** | 10 QSA layers, 2 KV heads, `head_dim=256`, block-4 INT8/FP32 sparse indexer | 28 Gated GQA layers, **32 Q / 2 KV heads** (`G=16`), **`head_dim=128`**, sigmoid output gate `σ(gate) ⊙ attn_out` | `G=16` maps 1:1 to RDNA3 WMMA `M=16`; `head_dim=128` divides evenly by `K=16` and halves per-layer KV footprint |
| **MoE Topology** | 40L × 256 routed experts (top-8) + 1 shared expert | 27L × **160 routed experts (top-16)** + 1 shared expert (`n_ff_exp=512`, sigmoid + `bias`, `3.66` scale) | 160E = 5 exact Wave32 passes; `n_ff_exp=512` is Wave32 tail-free; top-16 makes hotset, Trust-KL, and MonoMoE high-ROI |
| **Speculative Drafting** | Built-in `blk.40` MTP (`--spec 2..3`) + DFlash-2 (`16H/2KV`) | Official **DSpark** 5-layer block-diffusion draft (`0.8032 GiB` BF16, `block_size=7`, 4.12–5.77 tok/step, lossless) | Combined KV spans **33 layers** (28 target + 5 DSpark); lossless verification (`ΔKLD = 0.0`) |
| **Max Context** | 1,048,576 native (256K VRAM-Fast / 512K Zero-SSD) | **524,288 native** (128K–256K 100% VRAM / 512K 0-SSD) | OctaveKV + Hotset RAM-Spill eliminates SSD swap even on `Q5_K_M`/`Q6_K`/`Q8_0` at 256K–512K |

---

## 2. Qwen4 → MiniCPM5 Transfer Matrix

### (a) Ported & Applicable to MiniCPM5

| Optimization Family | Qwen4 Source (PR #18/#19/#20) | MiniCPM5 Ported Flag (Default OFF) | MiniCPM5 Adaptation & Mechanism | Quality Contract (`ΔKLD`) |
| :--- | :--- | :--- | :--- | :--- |
| **1. OctaveKV / TurboQuant** | `octave_kv_gfx1101.hpp`, `octave_kv.hpp`, `turboquant_kv.hpp` (`STRATA_OCTAVE_KV_GFX1101`, `STRATA_TURBOQUANT_KV`, `STRATA_KV_ROT`) | `STRATA_MINICPM5_OCTAVE_KV` | Adapts Wave32 Hadamard-rotated K3V4 / 3.5-bit TurboQuant+QJL KV codec from `head_dim=256` (10 QSA) to **`head_dim=128`** across **33 layers** (28 target + 5 DSpark), using 120 splits (`2 splits/CU` on 60-CU `gfx1101`) with subnormal/NaN/Inf FP16 scale clamping. Compresses 256K/512K KV by ~3.5–4.5× vs FP16 under the `15,872 MiB` Linux / `14,848 MiB` Win11 cap. | `0.0` when OFF; `≤ 0.005` Silver (`≤ 0.001` Gold for K8V4/Hadamard) |
| **2. MIRA Hotset + Elastic VRAM-RAM Rebalancer** | `mira_hot_stage_cache.hpp` (`STRATA_MIRA_HOT_STAGE`, `STRATA_EXPERT_CACHE_PER_LAYER`), `online_router_hotset_tracker.hpp` (`STRATA_ONLINE_HOTSET_TRACKER`), `elastic_vram_rebalancer.hpp` (`STRATA_ELASTIC_VRAM_REBALANCE`), `kv_grow_rules.hpp` | `STRATA_MINICPM5_HOTSET_REBALANCE` | Ports Mira `HOT` (85%) + `STAGE` (15%) probationary cache (`promote_threshold >= 2`, exponential decay `0.90`), O(1) EWMA hotset tracker across **27 MoE layers × 160E**, and lossless Elastic VRAM↔RAM KV/Expert Rebalancer. Keeps all 28 attention layers, Layer 0 dense FFN, 27 shared experts, and 5L DSpark pinned in VRAM while spilling only cold routed experts / cold KV pages to 32 GB DDR5 (**strict 0-SSD**). | Strictly **`0.0`** (100% lossless placement/paging) |
| **3. Zen 5 AVX-512 Cold Expert + Zero-Copy Mailbox** | `iq_avx512.{hpp,cpp}`, `pool.cpp` (`STRATA_ZEN5_PHYS_CAP`), `zero_copy_moe_mailbox.hpp` (`STRATA_ZERO_COPY_MOE_MAILBOX`) | `STRATA_MINICPM5_ZEN5_COLD_EXPERT` | Ports Ryzen 7 9700X physical-core cap (`<= 8` Zen 5 cores), AVX-512 VNNI bit-exact cold-expert dot/SwiGLU kernels (`n_ff_exp=512`, `d_model=2048`), and the 64-byte cache-line-aligned lock-free SPSC coherent GPU↔CPU mailbox for hybrid RAM-spill cold experts (when running `Q6_K`/`Q8_0` or 512K hybrid). | Strictly **`0.0`** (bitwise-equivalent accumulation) |
| **4. ReMoE Trust-KL Dynamic Top-K** | `remoe_trustkl_router.hpp` (`STRATA_REMOE_TRUSTKL_ROUTER`), `cold_dynamic_topk.hpp` (`STRATA_COLD_DYNAMIC_TOPK`) | `STRATA_MINICPM5_TRUSTKL_TOPK` | Adapts ReMoE temporal-locality router biasing + Cold-Miss-Only Dynamic Top-K tail pruning to MiniCPM5's **160E top-16 sigmoid router** (`bias` + `3.66` renorm). Never prunes VRAM-resident hot experts; prunes only low-weight CPU-offloaded tail cold experts (e.g., up to 2–4 cold tails, floor `>= 12` active) under the Fixed-Baseline Trust-KL controller (`Gold <= 0.001`, `Silver <= 0.005`, `> 0.005` auto-backoff to `0.0`). | `0.0` when OFF; **`≤ 0.005`** enforced (Gold `≤ 0.001` target) |
| **5. RDNA3 MonoMoE + Format-Agnostic + Waste-Cut** | `rdna3_monomoe_contract.hpp` (`STRATA_RDNA3_MONOMOE`, `STRATA_DRAFT_VOCAB_D2T`), `format_agnostic_opt.hpp`, `rx7800xt_waste_cut.hpp` (`STRATA_RX7800XT_WASTE_CUT`), `rdna3_bf16_wmma_fa.hpp` (WGP-safe `hip_lds_barrier`) | `STRATA_MINICPM5_MONOMOE` | Ports the 60-CU persistent MonoMoE grid + self-reset parity counter (eliminating per-layer launch overhead across 27 MoE layers), format-agnostic dispatch across GGUF quant tiers (`Q4_K_M`/`Q5_K_M`/`Q6_K`/`Q8_0`), WGP-safe LDS barriers (`s_wait_dscnt 0x0`), and bit-exact RDNA3 Waste-Cut bundle while keeping `GPU_MAX_HW_QUEUES` strictly unset. | Strictly **`0.0`** (bit-exact dispatch/fusion) |
| **6. Linux Mem Tune + Win11 WDDM Anti-Sawtooth** | `linux_mem_tune.hpp` (`STRATA_LINUX_PLE_MLOCK`), `mira_hot_stage_cache.hpp` (`STRATA_SYSFS_VRAM_ACCOUNTING`), `wddm_anti_sawtooth.hpp` (`STRATA_WDDM_ANTI_SAWTOOTH`, `STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB`) | `STRATA_MINICPM5_OS_TUNE` | Repurposes `linux_mem_tune` (`madvise(MADV_WILLNEED \| MADV_HUGEPAGE)` + `mlock` with `2.5 GiB` RAM headroom floor) from PLE to MiniCPM5's Host-RAM cold-expert / KV spill arena + Linux `amdgpu` sysfs VRAM accounting (`<= 15,872 MiB`); on Win11 enables single-margin DXGI `WddmDxgiReclaimTracker` (`768–1024 MiB` reserve, `<= 14,848 MiB` cap, `STRATA_HIP_GRAPH=0`), recovering `~1.75 GiB` VRAM without Shrink↔Grow sawtooth. | Strictly **`0.0`** (OS memory/allocator policy only) |

> **Speculative Drafting Cross-Mapping**: Qwen4's DFlash-2 (`STRATA_DFLASH2_BLOCK_DRAFT`) maps directly in role to MiniCPM5's native **DSpark** block-7 speculative drafter (`STRATA_MINICPM5_DSPARK=1`, already implemented in `minicpm5_dspark_rdna3.hpp`, `ΔKLD = 0.0`).

---

### (b) Not Applicable to MiniCPM5 & Why

| Qwen4 / Strata Optimization | Source Files / Flags in `strata` | Why Not Applicable to MiniCPM5-15B-A2.5B |
| :--- | :--- | :--- |
| **GDN / GatedDeltaNet** | `fused_gdn.cu`, `gdn_replay_ssm.hpp`, `q4_mixers_fn.cu`, `STRATA_GDN_MMA`, `STRATA_GDN_AB_SMALLBLK`, `STRATA_GDN_VERIFY_RDNA3`, `STRATA_GDN_VGPR_VERIFY`, `STRATA_GDN_REPLAY_SSM`, `STRATA_FUSED_GDN_GFX1101` | Qwen4-35B-A3B has **30 GatedDeltaNet linear-recurrence layers**. MiniCPM5-15B-A2.5B has **zero linear/SSM layers** — all 28 layers are pure **Gated GQA (32Q/2KV, `D=128`)**. |
| **PLE (Per-Layer Embedding / Engram N-gram Table)** | `ple_reader.{hpp,cpp}`, `ngram.cpp`, `STRATA_PLE_Q5_1_SIMD`, `STRATA_PLE_RAM_NOPIN`, `STRATA_PLE_PREFETCH_OVERLAP`, `STRATA_PLE_PREFETCH_LOOKAHEAD`, `STRATA_LINUX_PLE_MLOCK` (PLE target) | Qwen4-35B-A3B relies on a **20.5B Engram N-gram table** (`14.31 GiB` in `Q5_1`) in Layer 2. MiniCPM5-15B-A2.5B has **no PLE / Engram table** — only standard `token_embd` + `output.weight` (`Q8_0` resident in VRAM). |
| **QSA (Qwen Sparse Attention + Indexer + PHOTON)** | `qsa_select.cu`, `qsa_decode_attn.cu`, `qsa_pattn.cu`, `qsa_prompt_attn.cu`, `qsa_indexer_int8*.{hpp,cuh}`, `qsa_photon_*.hpp`, `qsa_host_kv_offload.hpp`, `STRATA_QSA_ROWS`, `STRATA_QSA_INDEXER_INT8`, `STRATA_QSA_PHOTON_HIP`, `STRATA_SCORES_DX_NQ16`, `STRATA_QSA_PATTN_W32`, `STRATA_QSA_DECODE_PERMLANE`, `STRATA_ATTN_PRE75` | Qwen4-35B-A3B uses **10 QSA sparse-attention layers** (`head_dim=256`, 4-head block-4 top-512 block indexer). MiniCPM5-15B-A2.5B uses **dense FlashAttention over pure Gated GQA (32Q/2KV, `D=128`)** with elementwise/per-head sigmoid gating and **no sparse block indexer**. |
| **MLA (Multi-Head Latent Attention)** | DeepSeek / latent-KV projection & weight-absorption paths | MiniCPM5-15B-A2.5B uses **standard explicit K/V heads** (`n_head_kv=2`, `head_dim=128`, GQA group size `16`), **not** compressed low-rank latent KV vectors (`c_KV`). |
| **4-Stream Hyper-Connections (Gated Residual)** | `q4_hc.cu`, `STRATA_PF_HC_FUSE`, `STRATA_Q4_HC_WAVE32_FUSE`, `STRATA_Q4_HC_UPMIX` | Qwen4-35B-A3B maintains **4 persistent Hyper-Connection residual streams** (`hc write` / `hc read: down+silu / up / inject`). MiniCPM5-15B-A2.5B uses standard **single-stream Pre-RMSNorm residuals**. |

---

## 3. Complete Registry of All 12 Opt-In Default-OFF `STRATA_MINICPM5_*` Environment Variables

> **Hard Safety Invariant**: Every flag below defaults to **`0` (OFF)** when unset, guaranteeing **`ΔKLD = 0.0`** baseline equivalence. `GPU_MAX_HW_QUEUES` must remain strictly **UNSET**; IQ2 is strictly forbidden; `SwapUsed == 0 kB` (**strict 0-SSD**) is enforced across all profiles.

### 3.1 Original MiniCPM5 Flags (6)

| # | Environment Variable | Default | Origin | `ΔKLD` Contract | Purpose |
|---:|---|:---:|---|---|---|
| 1 | `STRATA_MINICPM5_RDNA3_FA` | `0` | Original (`minicpm5_rdna3.hpp`) | `0.0` (lossless) | `head_dim=128` RDNA 3 WMMA FlashAttention (`G=16 → M=16`) + fused Gated Attention (`σ(gate) ⊙ attn_out`) |
| 2 | `STRATA_MINICPM5_MOE_RDNA3` | `0` | Original (`minicpm5_rdna3.hpp`) | `0.0` (lossless) | 160E top-16 sigmoid router (`exp_probs_b.bias`, `norm_topk_prob`, `3.66` scaling) + Wave32 `n_ff_exp=512` SiLU-GLU |
| 3 | `STRATA_MINICPM5_DUAL_STREAM` | `0` | Original (`minicpm5_rdna3.hpp`) | `0.0` (lossless) | Dual-Stream Shared (`8 CU`) + 16 Routed MoE (`52 CU`) overlap without setting `GPU_MAX_HW_QUEUES` |
| 4 | `STRATA_MINICPM5_NT_MALL` | `0` | Original (`minicpm5_rdna3.hpp`) | `0.0` (lossless) | GFX11 64 MiB MALL policy: `NT_STREAMING` for cold routed experts, `L2_PINNED` for L0 dense + 27 shared + 5L DSpark |
| 5 | `STRATA_MINICPM5_PREFETCH_ROUTE` | `0` | Original (`minicpm5_rdna3.hpp`) | `0.0` (lossless) | LES 1.0 native 1-layer lookahead prefetch-routing (`attn_norm` → `exp_probs_b.bias` overlap) |
| 6 | `STRATA_MINICPM5_DSPARK` | `0` | Original (`minicpm5_dspark_rdna3.hpp`) | `0.0` (lossless) | Lossless DSpark block-7 speculative verification + adaptive `7/5/4` block sizing & short-output (`<=16`) guard |

### 3.2 Ported-from-Qwen4 Flags (6)

| # | Environment Variable | Default | Origin (Qwen4 PR #18/#19/#20) | `ΔKLD` Contract | Purpose |
|---:|---|:---:|---|---|---|
| 7 | `STRATA_MINICPM5_OCTAVE_KV` | `0` | Ported (`octave_kv_gfx1101.hpp`, `turboquant_kv.hpp`) | `0.0` OFF / `≤ 0.005` ON | Wave32 Hadamard-rotated K3V4 / 3.5-bit TurboQuant+QJL KV compression for 33L (`head_dim=128`, 120 splits on 60 CUs) at 256K–512K |
| 8 | `STRATA_MINICPM5_HOTSET_REBALANCE` | `0` | Ported (`mira_hot_stage_cache.hpp`, `online_router_hotset_tracker.hpp`, `elastic_vram_rebalancer.hpp`) | `0.0` (lossless) | Mira `HOT(85%)+STAGE(15%)` probationary expert cache + O(1) EWMA hotset tracker + Elastic VRAM↔RAM KV/Expert Rebalancer (0-SSD RAM spill) |
| 9 | `STRATA_MINICPM5_ZEN5_COLD_EXPERT` | `0` | Ported (`iq_avx512.hpp`, `pool.cpp`, `zero_copy_moe_mailbox.hpp`) | `0.0` (lossless) | Zen 5 `<= 8` physical-core AVX-512 VNNI cold-expert compute + 64B cache-line-aligned lock-free SPSC GPU↔CPU coherent mailbox |
| 10 | `STRATA_MINICPM5_TRUSTKL_TOPK` | `0` | Ported (`remoe_trustkl_router.hpp`, `cold_dynamic_topk.hpp`) | `0.0` OFF / **`≤ 0.005`** ON | ReMoE temporal-locality router + Cold-Miss-Only Dynamic Top-K tail pruning (VRAM hot experts untouched; Fixed-Baseline Gold `≤ 0.001` / Silver `≤ 0.005` auto-backoff) |
| 11 | `STRATA_MINICPM5_MONOMOE` | `0` | Ported (`rdna3_monomoe_contract.hpp`, `format_agnostic_opt.hpp`, `rx7800xt_waste_cut.hpp`) | `0.0` (lossless) | 60-CU persistent MonoMoE grid + self-reset parity counter + format-agnostic dispatch + bit-exact RDNA3 Waste-Cut bundle (`hip_lds_barrier`) |
| 12 | `STRATA_MINICPM5_OS_TUNE` | `0` | Ported (`linux_mem_tune.hpp`, `wddm_anti_sawtooth.hpp`, sysfs VRAM) | `0.0` (lossless) | Linux `MADV_WILLNEED`/`MADV_HUGEPAGE` + `mlock` (2.5 GiB RAM floor) + `amdgpu` sysfs VRAM accounting (`<= 15,872 MiB`); Win11 DXGI `WDDM_ANTI_SAWTOOTH` (`<= 14,848 MiB`, `STRATA_HIP_GRAPH=0`) |

---

## 4. Gate 5 Verification Contract (256K / 512K Long-Context)

Verified by `tools/BENCH-MINICPM5-RX7800XT-LINUX.sh --self-test` (Gate 5):

| Check | 256K Target (`262,144` tok) | 512K Target (`524,288` tok) | Hard Gate |
| :--- | :--- | :--- | :--- |
| **OctaveKV / Compressed KV** | 33L `head_dim=128` OctaveKV (`~1.55–2.32 GiB`) | 33L `head_dim=128` OctaveKV (`~3.10–4.64 GiB`) | Peak VRAM `<= 15,872 MiB` (Linux) / `<= 14,848 MiB` (Win11) |
| **Hotset RAM-Spill & 0-SSD** | Hotset hit `>= 0.85`, RAM spill `<= 28,160 MiB` | Hotset hit `>= 0.85`, RAM spill `<= 28,160 MiB` | `SwapUsed == 0 kB`, `swap_io == 0` |
| **Trust-KL Dynamic Top-K** | `kld_off == 0.0`, `kld_opt <= 0.005` | `kld_off == 0.0`, `kld_opt <= 0.005` | Gold `<= 0.001` / Silver `<= 0.005` / `> 0.005` REJECT |
| **12-Flag Default-OFF Audit** | All 12 `STRATA_MINICPM5_*` vars default `0` | All 12 `STRATA_MINICPM5_*` vars default `0` | Zero non-zero defaults when unset (`ΔKLD = 0.0`) |

# 28 GB Heterogeneous 2-GPU Architecture Blueprint (`RX 7800 XT` KFD + `RTX 3060` CUDA `sm_86`)

- **Date:** 2026-12-27
- **Branch / Base Commit:** `rx7800xt-opt` @ `f2310fb92`
- **Target Hardware (Stock-Clocked, Single-Host Linux):**
  - **Primary GPU:** AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GB VRAM / `15,872 MiB` headless / `15,360 MiB` display, `624 GB/s` HBM, `~37 TFLOPS` FP16 WMMA, **0-HIP / 0-ROCr** direct `/dev/kfd` + PM4 + SDMA v6)
  - **Secondary GPU:** NVIDIA GeForce RTX 3060 LHR (`sm_86`, 28 SMs, 112 Tensor Cores, `12,157 MiB` VRAM, `360 GB/s` GDDR6, `~25.5 TFLOPS` FP16→FP32 Tensor Core, ClosedRM `595.112.07`, `NVreg_EnableGpuFirmware=0`, **PCIe Gen3 x4** verified `3.19 / 3.38 GB/s` pinned DMA with **`+0` replays**)
  - **Combined Hardware Envelope:** **`28.0 GiB` VRAM** (`15.5 + 11.87 GiB` usable), **`984 GB/s` aggregate memory bandwidth**, **`~62.5 TFLOPS` FP16→FP32 matrix compute**, Ryzen 7 9700X (8C/16T Zen 5 AVX-512), 32 GB DDR5-5600 (`SWAP = 0 B`, `vm.swappiness = 0`).
- **Verified Baseline (`f2310fb92`, 2026-12-27):**
  - `2-GPU Q4_K_M` (`15.77 GiB`): Verify16 **`33.60 ms/r`** (`min 33.29`, `k=19`, `Argmax 16/16`, **KLD `0.000400` GOLD**), PF512 **`1,133.3 tok/s`**, 2K Prefill **`870.4 tok/s`** (`k=20`, `Q6_K PF128` **KLD `0.000014` GOLD**), 14-prompt Fixed Decode **`143.00 tok/s`** (even under display load).
  - `1-GPU IQ3_S`: Verify16 **`39.30 ms/r`** (`min 39.00`), DFlash-2 Draft **`4.709 ms/r`**, Fixed Decode **`139.38 tok/s`**, Needle `3/3`.
  - Formal proofs: [StrataHetero2GpuProofs.lean](../../proofs/lean/StrataHetero2GpuProofs.lean) **53/53 theorems PASS** (`0 sorry / 0 admit / 0 axiom / 0 warnings`).

---

## Executive Summary: Why Move Beyond Uniform FFN-Only Tensor Parallel

Currently, RTX 3060 (`12,157 MiB`) participates **only** in the FFN block (`gate/up/down`, uniform `k` blocks across all 52 layers) and uses only `3.0–4.7 GiB` of its `12.16 GiB` VRAM (leaving **`7.4–9.1 GiB` idle**), while sitting **100% idle** during:
- DFlash-2 speculative drafting (`4.709 ms/r` serial on RX 7800 XT, occupying `1.76–2.94 GiB` of scarce RX 7800 XT VRAM),
- Attention Q/Gate/K/V/O projections (`8.7 ms/r`, 26% of `Q4_K_M` Verify16; `94.7 ms/tile`, 21% of PF512),
- 202K LM-Head (`1.45 ms/r`, 4.3% of Verify16, plus `502 MiB` `head_screen` VRAM on RX 7800 XT),
- Long-context Global Attention (13 layers of 256K–1M KV cache).

This blueprint restructures the engine around **5 architectural pillars** so RX 7800 XT and RTX 3060 operate as a unified **28 GB / 984 GB/s / 62.5 TFLOPS** co-processor with strict zero-swap, `+0` PCIe replay, and `ΔKLD <= 0.006` guarantees.

---

## Pillar 1: Full DFlash-2 Drafter Residency on RTX 3060 + Async Pipelined Speculation (Highest Priority / Immediate Impact)

### Current Bottleneck
- `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1,761 MiB` + KV/scratch ≈ `1.82 GiB`, or `2.94 GiB` for a future v1.5 `Q8_0` drafter) resides on RX 7800 XT (`kfd_df2_speculative.hpp`), eating 12–19% of RX 7800 XT VRAM and forcing `Q4_K_M` into higher `k` (`k=22..30`) or compressing long-context KV prematurely.
- Draft execution runs **serially** after Verify16 (`4.709 ms/r`, ~12.3% of total round time `38.3 ms/r`).

### Architecture Design
1. **Full Drafter Relocation to RTX 3060 (`CudaDFlash2Engine`):**
   - Host the entire 5-layer DFlash-2 network (`fc`, `enc.output_norm`, `output_norm`, `selector_hidden/predecessor/successor`, 5× `attn_q/k/v/o` + `ffn_gate/up/down` + `conv_proj/base`), its ring KV cache (`0.31 MiB`), and a sliced `65K` (`358 MiB`) or full `202K` (`1,104 MiB`) Q6_K LM-Head + `tok_embd` (`~0.6–1.0 GiB`) inside RTX 3060's unused `7–9 GiB` VRAM pool.
   - **VRAM Budget Check on RTX 3060 (`12,157 MiB`):**
     - `Q4_K_M` FFN slice `k=19..20`: `2,882–3,033 MiB`
     - `DFlash-2 INT4-Q4_K` (`1,825 MiB`) + `65K` Q6_K LM-Head (`358 MiB`) + `tok_embd` (`~1,000 MiB`) = `3,183 MiB` (or `~4,300 MiB` with a future v1.5 `Q8_0` drafter)
     - **Total NV VRAM:** `6.1–7.3 GiB <= 12,157 MiB` (`> 4.8 GiB` headroom!).
   - **VRAM Reclaimed on RX 7800 XT:** **`+1.82 to +2.94 GiB`** freed immediately!
     - `Q4_K_M (k=20)` AMD VRAM drops from `~15.5 GiB` → **`~13.4 GiB`** (fits even with 1.2 GiB desktop display OR gives `~2.4 GiB` extra uncompressed FP16 Global KV headroom on headless `15,872 MiB`!).
     - Opens headroom for higher-precision / larger v1.5 drafters (`Q8_0` / deeper drafter) to raise `avg_accept` directly (coequal quality + speed win).
2. **Async Tap Streaming & Pipelined Speculation Overlapping Verify16 Tail:**
   - `strata_glimmer_kfd.cpp` **already** splits Verify16 into `ib_pre` (Layers `0..49`, capturing `kTapLayers = {2, 14, 26, 38, 50}`) and `ib_post` (Layers `50..51` + final RMSNorm + 202K LM-Head, taking **`~2.7–3.5 ms`**).
   - **Progressive Tap H2D:** Stream each tap (`16 × 6,656 × 2 B = 213 KiB`, `~67 µs` over Gen3 x4) asynchronously right after Layers `1, 13, 25, 37, 49` (`taps 0..3` arrive on RTX 3060 *before* Layer 49 finishes; only `213 KiB / ~67 µs` remains at the `ib_pre` boundary!).
   - **Overlap Modes (Incremental Rollout):**
     - **Phase 1A (Exact Context-Projection Overlap, Zero Speculation Waste):** Immediately upon `ib_pre` `seq_tap_done` (while RX 7800 XT runs Layers 50–51 + LM-Head for `~3.0 ms`), RTX 3060 executes `fc` + `enc.output_norm` + context-side `K/V` projections for all 16 verify rows (completely independent of which verify prefix gets accepted!). Once RX 7800 XT returns `accepted_nodes` + `bonus_token`, RTX 3060 commits the accepted subset directly into its 5-layer KV ring and runs only the remaining draft tree forward pass.
     - **Phase 1B (Pipelined Top-1 Lookahead Speculation):** Immediately after `ib_pre`, RTX 3060 speculatively launches a full draft tree assuming the previous round's predicted Top-1 root continuation (or high-confidence path `p >= tau`), using an **ephemeral scratch KV overlay** (never mutating committed KV ring until RX 7800 XT confirms `accepted_len` + `bonus_token`). On hit, **entire `4.7 ms` Draft latency is hidden behind `ib_post` (`~3.0 ms`)** (`effective Draft overhead -> ~0–1.5 ms/r`, `+10–13%` committed tok/s!); on miss, RTX 3060 falls back cleanly to exact draft with zero state corruption (`KL = 0`).

### Primary Touchpoints & Verification
- **New/Modified Files:** `engine/src/kfd_native/cuda_df2_sm86.cu` / `.hpp`, `engine/src/kfd_native/kfd_hetero_2gpu.hpp`, `engine/src/kfd_native/strata_glimmer_kfd.cpp`.
- **Invariants:** Zero `cudaHostRegisterMapped`; committed draft KV ring only updated after exact Verify16 commit; exact Verify16 greedy/KLD (`ΔKLD = 0` vs RX-hosted drafter); `avg_accept` parity >= 99%.

---

## Pillar 2: Extend 2-GPU Parallelism Beyond FFN to Attention (`attn_gate` / `O-proj`) & 202K LM-Head

### Current Idle Gap on RTX 3060
In `2-GPU Q4_K_M` Verify16 (`33.60 ms/r`), RTX 3060 is idle during:
- `qkv + attn_gate (x52)`: `4.70 ms/r` (`14.0%`)
- `o_proj (Q5_K, x52)`: `2.53 ms/r` (`7.5%`)
- `qknorm + attn (x52)`: `1.43 ms/r` (`4.3%`)
- `lm_head_q6k + red (x1)`: `1.45 ms/r` (`4.3%`, plus `502 MiB` `head_screen` on AMD)
- Total idle stages = **`10.11 ms/r` (`30.1%` of Verify16)**! And in PF512 (`451.8 ms/tile`): `qkv_proj = 64.8 ms` (`14.3%`) + `o_proj = 29.9 ms` (`6.6%`) = **`94.7 ms/tile` (`21.0%`)**!

### Architecture Design
1. **Parallel `attn_gate` Offload (`52` layers, `Q = 4,096`, `K = 6,656`):**
   - In Muse-Glimmer 1.5, `attn_q` (`4,096 × 6,656`) and `attn_gate` (`4,096 × 6,656`) are **mathematically independent** and share the exact same input `d_xf16`!
   - **Verify16 (`M = 16`):** Input `d_xf16` is `16 × 6,656 × 2 B = 213 KiB` (`~67 µs` H2D), output `d_gate` FP16 is `16 × 4,096 × 2 B = 131 KiB` (`~39 µs` D2H). While RX 7800 XT computes `Q + K + V` (`~60 µs`) + `QKNorm/RoPE/KV-store` (`~15 µs`), RTX 3060 computes `attn_gate` (`15.33 MB` Q4_K -> `~60 µs` on GA106!) concurrently and delivers `d_gate` right before gated GQA Attention!
   - **Prefill (`PF512`):** `attn_gate` is `~29 ms/tile` of `qkv_proj (64.8 ms)` — streaming 3-stream double-buffered chunks to RTX 3060 overlaps `attn_gate` behind RX 7800 XT's `Q + K + V + SWA/Global Attention` (`~20–25 ms/tile` potential gain, **`+5%` PF512 throughput**), and frees **`797 MiB`** of `attn_gate` weights from RX 7800 XT!
2. **Column-Split `O-proj` (`52` layers, `H = 6,656`, `Q = 4,096`):**
   - Split `attn_output.weight` along the reduction dimension `Q` (input heads `0..23` on AMD, `24..31` on NV, 75%/25% split = `3,072 / 1,024`) OR along output dimension `H` (partial FP16 D2H `16 × 1,664 × 2 B = 53 KiB` = `~16 µs`, zero reduction drift!).
   - Output-row split (`H_amd = 4,864`, `H_nv = 1,792`) eliminates partial-sum reduction completely (`KL = 0` exact!), transfers only `57 KiB` D2H per layer, and cuts `o_proj` (`2.53 ms/r` Verify16 / `29.9 ms/tile` PF512) by **`~25%`** while freeing `~244 MiB` on RX 7800 XT.
3. **Vocabulary-Parallel 202K `Q6_K` LM-Head (`70%` AMD / `30%` NV):**
   - Partition `output.weight` (`V = 202,048`, `1,103.5 MiB` Q6_K) into disjoint vocabulary ranges:
     - RX 7800 XT: `V_amd = 141,440` (`70.0%`, `772.5 MiB`)
     - RTX 3060: `V_nv = 60,608` (`30.0%`, `331.0 MiB`)
   - **D2H Payload for Greedy Argmax (`M = 16`):** RTX 3060 reduces its own `60,608` vocab locally and returns **only `(float max_logit, int32_t argmax_id)` per row = `16 × 8 B = 128 bytes` total** (`< 1 µs` PCIe latency!!).
   - RX 7800 XT merges `(max_amd, id_amd)` with `(max_nv, id_nv)` in 1 warp (`argmax` is strictly associative -> **bit-exact `KL = 0`**!).
   - **Dual Benefit:** Cuts full exact `lm_head_q6k` latency by **`~30%`** (`~1.45 → ~1.0 ms/r`) **AND eliminates the `502 MiB` `head_screen` approximation table on RX 7800 XT** (total **`+833 MiB` VRAM freed on RX 7800 XT** = `331 MiB` split weight + `502 MiB` `head_screen`!), while guaranteeing exact full-vocab argmax with zero screening misses!
   - *(Note: For non-greedy sampling `temp > 0` or `--dump-logits`, fall back cleanly to returning top-K `(val, id)` pairs or full vocab slices only when requested.)*

### Primary Touchpoints & Verification
- **Modified Files:** `engine/src/kfd_native/cuda_ffn_sm86.cu` (add `attn_gate`, row-split `o_proj`, and `lm_head_q6k_argmax_sm86`), `engine/src/kfd_native/kfd_hetero_2gpu.hpp`, `engine/src/kfd_native/strata_glimmer_kfd.cpp`.

---

## Pillar 3: Non-Uniform Per-Layer `k[l]`, Prefill Micro-Batch Pipeline Parallel, & Context-Parallel Split-KV Attention

### 3A. Layer-Wise Non-Uniform FFN Split `k[l]` + `Q6_K`-Only Symmetric INT8 Tensor Core MMA on RTX 3060
- **Problem:** `Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf` mixes `ffn_down` quantizations across layers (`14 × Q4_K`, `29 × Q5_K`, `9 × Q6_K`, plus `3` IQ3/mixed FFN layers), yet `HeteroSplitPlan` forces a single scalar `k` across all 52 layers. Thus `Q4_K` layers finish early on AMD while `Q6_K`/`Q5_K` layers wait on NV (or vice versa).
- **Design:**
  - Replace scalar `I_amd / I_nv` with a per-layer vector `k[l] ∈ [1, 74]` (`I_nv[l] = 256 * k[l]`, `I_amd[l] = 19,968 - I_nv[l]`), solved at load time by minimizing `max(T_amd(l, k[l]), T_nv(l, k[l]))` subject to `sum_l vram_amd(l, k[l]) <= amd_cap` and `sum_l vram_nv(l, k[l]) <= nv_cap`.
  - **Reopen Condition Met for `Q6_K`-Only Symmetric INT8 MMA on RTX 3060:** In our `2026-12-27` SSOT ledger, `Q4_K/Q5_K` INT8 MMA was rejected due to per-32 affine `-dm * xsum` overhead, **but symmetric `Q6_K` `ffn_down` alone was `-22%` faster (`0.358 → 0.279 ms @ M=64`)** because `Q6_K` has **no `dmin` term**! Enabling symmetric `mma.m16n8k32.s8` **exclusively on `qt_down == Q6_K` (9 layers)** while keeping FP16 MMA on `Q4_K/Q5_K` lets those 9 heavy `Q6_K` layers carry higher `k[l]` on RTX 3060 (`e.g. k[l] = 23..24` on Q6_K vs `k[l] = 18..19` on Q4_K), collapsing per-layer `hetero_wait_nv` variance to near zero across all 52 layers!

### 3B. Long-Prefill Micro-Batch Pipeline Parallel (1F Pipeline vs 104× TP Crossings)
- **Problem:** Tensor Parallel crosses PCIe Gen3 x4 **104 times per prefill tile** (2× per layer × 52 layers). At `8K–256K` prefill, PCIe serialization and chunk synchronization cap effective dual-GPU scaling.
- **Design (Memory-Conscious Hybrid / Dedicated Prefill Pipeline):**
  - Partition layers across a **single boundary** (e.g., Layers `0..34` on RX 7800 XT = 67%, Layers `35..51` on RTX 3060 = 33%) and stream `512`-token micro-batches through a 2-stage pipeline (`Stage 0` AMD → single `512 × 6,656 × 2 B = 6.5 MiB` FP16 activation handoff = **`2.0 ms`** vs 104 crossings! → `Stage 1` NV).
  - **PCIe Traffic Reduction:** **`1 / 52`** of TP crossings (`6.5 MiB` once per 512 tokens vs `> 500 MiB` across 52 layers!).
  - **Compute Utilization:** Combines both GPUs (`37 + 25.5 = 62.5 TFLOPS`) with near-zero pipeline bubble for `prompt_len >= 2,048` (`>= 4` micro-batches: bubble fraction `1 / (N_mb + 1) <= 20%`, `< 6%` at 8K!).
  - **Adversarial Design Note (Weight Placement Trade-Off):** Pure Pipeline Parallel places whole layers `35..51` on RTX 3060, which conflicts with Tensor Parallel weight sharding during Decode/Verify16 unless weights are either (a) used in a **Pipeline-Only Serving Mode** (for long-prompt prefill-heavy batch jobs / offline ingestion) or (b) run as **Hybrid Stage-TP**: Layers `35..51` already store their FFN slice on NV, and Attention weights for Layers `35..51` are only `17 × ~40 MB = 680 MiB`! Storing full Attention for a contiguous subset of layers on NV or choosing TP vs PP per-deployment profile avoids duplicating 10+ GiB of FFN weights. We must explicitly verify zero weight-duplication bloat in Lean 4 before coding!

### 3C. Context-Parallel Split-KV Attention (True 256K–1M Context Engine)
- **Problem:** At `256K–1M` tokens, the 13 Global Attention layers dominate both VRAM (`3,328 MiB` at 256K FP16; `13,312 MiB` at 1M FP16, or `4,234 MiB` at 1M `RotG4:k5v4`) and memory bandwidth during decode/verify.
- **Design (FlashDecoding / Ring-Attention Style Exact Split-KV):**
  - Partition the 13 Global KV caches along the **sequence/time dimension** `[0, T)`:
    - **Older History `[0, T_nv)`** → resident in RTX 3060 VRAM (`360 GB/s` GDDR6, up to `~6–7 GiB` capacity -> holds **`~500K` FP16** or **`> 1M` `RotG4:k5v4`** tokens with **0 B DDR5 / 0 B SSD**!).
    - **Recent History `[T_nv, T)` + Sink-64 + SWA-2048** → resident in RX 7800 XT VRAM (`624 GB/s` HBM).
  - **Constant Context-Independent PCIe Transfer per Global Layer (`M = 16`):**
    - H2D (AMD → NV): `Q` (`16 × 32 × 128 × 2 B = 131,072 B = 128 KiB`)
    - D2H (NV → AMD): `O_nv` (`128 KiB` FP16) + `LSE_nv` (`16 × 32 × 4 B = 2 KiB` FP32)
    - **Total = `258 KiB / global layer`** (`~80 µs` over Gen3 x4), **completely independent of `T` whether `T = 64K`, `256K`, or `1,048,576`!!**
  - **Exact Online-Softmax Merge on RX 7800 XT:**
    - Given `(O_amd, LSE_amd)` and `(O_nv, LSE_nv)` per `(row, head)`:
      $$m = \max(\text{LSE}_{\text{amd}}, \text{LSE}_{\text{nv}}), \quad w_a = e^{\text{LSE}_{\text{amd}} - m}, \quad w_n = e^{\text{LSE}_{\text{nv}} - m}, \quad O = \frac{w_a O_{\text{amd}} + w_n O_{\text{nv}}}{w_a + w_n}$$
    - **Mathematical Exactness:** Equivalent to single-GPU full-sequence attention up to FP32 associativity (**`ΔKLD ≈ 0.000000`**, zero approximation loss!) while unlocking the full **`624 + 360 = 984 GB/s`** combined memory bandwidth and **28 GB VRAM** for native 1M-token context!

---

## Pillar 4: Eliminate Host Mediation — CUDA Graph Capture + Zero-CPU-`memcpy` DMA Sharing

### Current Structural Overhead in `cuda_ffn_sm86.cu` & `kfd_hetero_2gpu.hpp`
While RX 7800 XT executes all 52 layers via a single pre-baked PM4 `StaticIB` (1 doorbell), RTX 3060 currently incurs two host-side overheads per layer:
1. **Per-Layer CUDA Runtime Launch Overhead:** The relay thread calls `cudaMemcpyAsync` (H2D) → `launch_gu` → `launch_down` → `cudaMemcpyAsync` (D2H) → `cudaEventRecord` / `cudaEventSynchronize` 52 times/round (`~5–10 µs/layer` driver + CPU jitter = `0.3–0.5 ms/r`).
2. **Double Host Copy (`104 × std::memcpy` per step):** Currently data flows `KfdBuffer (GttCoherent)` → `std::memcpy` → `cudaHostAlloc` → `cudaMemcpyAsync` (H2D) and back `cudaMemcpyAsync` (D2H) → `cudaHostAlloc` → `std::memcpy` → `KfdBuffer (GttCoherent)`. At Verify16 (`M=16`), that is `104` CPU copies (`~23 MB/round`); at PF512 (`M=512`), `~832` CPU copies (`~550 MB/tile`) burning Zen 5 L3 bandwidth and adding tail latency.

### Architecture Design
1. **Pre-Captured Per-Layer / Per-Mode `cudaGraphExec_t`:**
   - During `CudaFfnEngine::finalize_uploads()`, capture exact fixed-shape CUDA Graphs for `M=1` (AR), `M=16` (Verify16), `M=32` (Tree32), and `M=64` (Prefill chunk) per `(layer, slot)` (`52 × 2` lightweight graph execs; only device pointers + fixed shapes).
   - At runtime, each layer reduces to a single `cudaGraphLaunch(graph_exec[l][slot], stream)` + event wait, cutting host launch latency to `< 2 µs/layer` and eliminating jitter spikes (like the occasional `max = 36.59 ms` outlier).
2. **Zero-`memcpy` DMA-Engine-Only Shared Pinned Exchange (Strictly Respecting Forbidden-Mapped Invariant!):**
   - **HARD INVARIANT (FROM SSOT 2026-12-26):** **`cudaHostRegisterMapped` / GPU SM zero-copy direct PCIe writes are PERMANENTLY FORBIDDEN** on RTX 3060 over B650 chipset PCIe Gen3 x4 (caused `nvidia.ko` hung task / `100°C / 0 MHz` sensor dropout).
   - **Safe DMA-Only Probe Protocol:** Test sharing a single 2 MiB-aligned host buffer registered with **KFD Userptr** (`AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` with `USERPTR`) AND **`cudaHostRegister(..., cudaHostRegisterPortable)`** (**WITHOUT `cudaHostRegisterMapped`**, accessed exclusively by the RTX 3060 Copy Engine via `cudaMemcpyAsync` — NEVER dereferenced by CUDA SM kernels!).
   - **Mandatory Stress Gate Before Adoption:** Run a standalone 10,000-iteration bidirectional `16 KiB`–`4 MiB` DMA + concurrent RX 7800 XT KFD kernel stress probe verifying:
     1. **`Replays Since Reset` delta = `+0`**, `Rollovers = 0`
     2. Zero `dmesg` / `nvidia.ko` / `amdgpu` warnings or sensor dropouts
     3. Exact byte checksum match across all 10,000 iterations
   - If the hardware/driver rejects or degrades `Userptr + cudaHostRegisterPortable`, fail closed automatically to the proven `cudaHostAllocDefault` staging path.

---

## Pillar 5: 28 GB-Native Model & Quality Strategy (Beyond 16 GB Compression Limits)

Now that `2-GPU Q4_K_M` (`15.77 GiB`) is **already `1.17×` faster than `1-GPU IQ3_S`** (`Verify16 33.60 vs 39.30 ms/r`, `Fixed Decode 143.00 vs 139.38 tok/s`) with **`GOLD` KLD (`0.000400`)**, the historical constraint of "compressing aggressively to squeeze into 16 GB" is broken.

### Role Specialization Across 28 GB VRAM
- **RX 7800 XT (`16 GB`, `624 GB/s`, `37 TFLOPS`):** High-bandwidth compute engine + hot layers (`SWA`, recent Global KV, primary `70–75%` FFN/Attention shards).
- **RTX 3060 (`12 GB`, `360 GB/s`, `25.5 TFLOPS`):** Large VRAM capacity pool + asynchronous parallel accelerator (full DFlash-2 drafter, `25–30%` FFN/Attention/LM-Head shards, cold Global KV half, PLE tables).

### Concrete High-Quality 28 GB Model Targets (Aligned with Coequal Quality Mission)
| Target Model / Configuration | Total Weight Size | AMD (`<= 15.5 GiB`) | NV (`<= 11.87 GiB`) | Key Quality & Speed Benefit |
|---|---:|---:|---:|---|
| **`Muse-Glimmer-1.5-30B Q5_K_M / Q6_K`** | `~20.5–24.0 GiB` | `~13.5–14.5 GiB` | `~7.0–9.5 GiB` | Near-FP16 reasoning, coding, and Japanese fidelity without 3-bit quantization loss; zero swap (`0 B` DDR5/SSD). |
| **`Muse-Glimmer-1.5-30B Q4_K_M` + Future v1.5 `DFlash-2 Q8_0`** | `18.7 GiB` | `~12.5 GiB` (+`3 GiB` KV!) | `~6.2 GiB` | Full drafter on NV frees `+2.9 GiB` on AMD and raises `avg_accept` via higher-precision drafting. |
| **`Qwen4-35B-A3B` + `11.45 GiB` Q4 PLE (0-DDR5 / 0-SSD)** | `~26.0 GiB` | `~14.6 GiB` (backbone + KV) | `~11.45 GiB` (100% PLE!) | Eliminates DDR5/SSD PLE bottleneck completely (already proved in `StrataHetero2GpuProofs.lean` Section 9!). |
| **`Gemma 4 31B Q4_0` / `26B Q8_0`** | `~21–27 GiB` | `~14.5–15.6 GiB` | `~7.0–11.8 GiB` | 100% VRAM residency across 28 GB with `0 B` swap (already proved in `StrataHetero2GpuProofs.lean` Theorems 43–44). |

---

## Planned Lean 4 Formal Proof Extensions (`proofs/lean/StrataHetero2GpuProofs.lean`, Theorems 54+)

Before implementing each pillar, prove its core invariants from axioms with `0 sorry / 0 admit / 0 axiom / 0 warnings`:
- **Section 12 (Pillar 1 — NV DFlash-2 & Pipelined Speculation):**
  - `nv_df2_residency_fits_with_ffn`: `Q4_K_M (k=20)` FFN (`3,033 MiB`) + `DF2 INT4-Q4_K` (`1,825 MiB`) + `65K Q6_K LM-Head` (`358 MiB`) + `tok_embd` (`1,000 MiB`) `<= 12,157 MiB` AND AMD VRAM drops `<= 13,500 MiB`.
  - `pipelined_spec_kv_isolation`: Ephemeral draft KV write indices are disjoint from committed ring `[0, committed_len)` until Verify16 commit succeeds.
- **Section 13 (Pillar 2 — Parallel `attn_gate`, Row-Split `O-proj`, Split-Vocab LM-Head):**
  - `split_vocab_argmax_exact`: Disjoint partition `V = V_amd + V_nv` (`141,440 + 60,608 = 202,048`) with `(max_amd, id_amd)` merged with `(max_nv, id_nv)` equals exact global argmax, transferring `16 * 8 = 128 B` D2H.
  - `row_split_oproj_exact_partition`: `H_amd + H_nv = 6,656` with `256`-aligned blocks requires zero cross-GPU reduction.
- **Section 14 (Pillar 3 — Non-Uniform `k[l]` & Split-KV Online-Softmax):**
  - `nonuniform_kl_vram_and_alignment`: Every `k[l] ∈ [1, 74]` preserves `I_amd[l] + I_nv[l] = 19,968`, `256`-alignment, and global AMD/NV VRAM bounds.
  - `split_kv_transfer_length_invariant`: Per-layer PCIe bytes (`258 KiB`) are strictly constant for all `ctx ∈ [4096, 1048576]` and `1M RotG4:k5v4` fits 100% in 28 GB VRAM (`0 B` swap).
- **Section 15 (Pillar 4 — CUDA Graph & DMA Buffer Safety):**
  - `graph_double_buffer_slot_disjoint`: Even/odd layer graph slots `l % 2` never overlap in host DMA staging or device activation buffers.

---

## Recommended Implementation Order & Strict Verification Gates

Execute strictly **one variable / one pillar at a time** with real-hardware A/B validation:

1. **Stage 1 — Pillar 4A (`cudaGraphExec_t` capture in `cuda_ffn_sm86.cu`) + Pillar 3A (`Q6_K`-only symmetric INT8 MMA + per-layer `k[l]`):** Low risk, immediate Verify16 (`33.6 → ~32.5 ms/r`) & jitter reduction, zero architectural churn.
2. **Stage 2 — Pillar 2C (Vocabulary-Parallel 202K LM-Head `70/30` AMD/NV):** Smallest surface area (`128 B` D2H), immediately frees **`+833 MiB` VRAM** on RX 7800 XT (eliminating `head_screen`!) and cuts `lm_head` `-30%`.
3. **Stage 3 — Pillar 1 (Full DFlash-2 Drafter on RTX 3060 + Async Tap Overlap / Pipelined Speculation):** Biggest E2E decode & VRAM leap (`+1.8–2.9 GiB` freed on RX 7800 XT, hides `4.71 ms/r` Draft behind `ib_post`).
4. **Stage 4 — Pillar 2A/2B (Parallel `attn_gate` + Row-Split `O-proj`) & Pillar 4B (DMA-Only `Userptr + cudaHostRegisterPortable` 10k-iter stress probe):** Unlocks next Verify16 (`< 28 ms/r`) and PF512 (`> 1,300 tok/s`) tier.
5. **Stage 5 — Pillar 3C (Context-Parallel Split-KV Attention for 256K–1M `0-SSD`) & Pillar 3B (Prefill Micro-Batch Pipeline) & Pillar 5 (`Q5_K_M / Q6_K` & `Qwen4-35B-A3B` 100% NV PLE):** Pushes toward native `1,048,576`-token context and maximum practical model quality.

**Mandatory Gate on Every Stage:**
- `--strict-gfx1101` (`0 B` scratch, Wave32, `<= 32 KiB` LDS) + `ptxas` `0 B` spills
- Full-vocab `tools/verify_kld_gate.py`: `ΔKLD <= 0.006` (target `GOLD <= 0.001` / `SILVER <= 0.005`)
- Needle-in-a-Haystack `3/3` PASS
- `Replays Since Reset` delta **`+0`**, `Rollovers = 0`
- `/proc/vmstat` `pswpin/pswpout = (0, 0)` (`0 B` swap, `STRATA_DRIVE_TEMP` UNSET)
- Lean 4 proofs (`0 sorry / 0 warnings`) + `tools/ci_hardware_free_all.py --kfd-fast` PASS

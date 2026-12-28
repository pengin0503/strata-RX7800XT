# RX 7800 XT (`gfx1101`) + RTX 3060 (`sm_86`) Next-Phase Architecture Design: `RotG4` Cooperative Decode, 2-GPU 202K LM-Head Split, Citri v3 Audit & iGPU EGL Reclamation

**Date:** 2026-12-28  
**Branch / Base:** `rx7800xt-opt` (post `23654c685` Citri ports v3 + 2026-12-28 real-HW wins: Writeback DRM fix, MALL X-Group Swizzle `GU=16 / QK_DOWN=8`, `Q6_K` LM-Head `NT_STAGGER+LDS+VGPR115`, Spill-aware `head_screen` planner)  
**Status:** **Research & Design Only — Zero Implementation in This Step.**  
**Target Hardware:** Ubuntu 24.04.5 LTS · AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GB VRAM, `15,872 MiB` headless cap) + NVIDIA GeForce RTX 3060 LHR (`sm_86`, 28 SMs, 12 GB VRAM, ClosedRM `595.112.07`, PCIe Gen3 x4, `+0` replays) + Ryzen 7 9700X (`gfx1036` iGPU display).

---

## 0. Measured Evidence Driving This Design (2026-12-28 Real Hardware)

All priorities below come directly from real-silicon profiles collected on 2026-12-28 (`SWAP=(0,0)`, PCIe `Replays=0`, `Rollovers=0`, `strict-gfx1101 PASS`, `ptxas 0 B spills`):

| Measured Profile (2026-12-28) | Headline Timing | Dominant Unsolved Bottleneck | Target Design |
| --- | --- | --- | --- |
| **1-GPU `IQ3_S` 38.4K `RotG4:k5v4` (`--kv-2bit --ctx 262144`)** | Verify16 **`104.80 ms/r`** (`min 104.19 ms/r`); Prefill **`383.4 tok/s`** (`38,401 tok` in `100.16 s`) | **`qknorm+attn (x52) = 68.91 ms` (65.76% of Verify16!)** — 13 Global `RotG4` layers alone consume `~67.6 ms` (`5.20 ms/layer`) for only `13.7 MiB/layer` of KV (`2.6 GB/s` effective!) | **Design 1** (`RotG4` Cooperative GQA-16 / Multi-Row Shared Decode + Split-K) |
| **2-GPU `Q4_K_M` Verify16 & PF512 8K (`--gpu2 cuda`)** | Default Verify16 **`37.00 ms/r`** (`k=25`, `1.15 GiB` desktop EGL resident) / **`35.31 ms/r`** (`k=22`, `0.74 GiB` resident); PF512 **`1,066.3 tok/s`** (`k=24`) | `lm_head_q6k+red = 2.026 ms` (5.5%) + `hetero_wait_nv = 2.95–5.71 ms` (8–15%) because RX 7800 XT still holds full `1,054 MiB` `output.weight` and `720–1,170 MiB` Wayland desktop EGL buffers | **Design 2** (70/30 Vocab-Parallel 202K `Q6_K` LM-Head) + **Design 4** (Mutter iGPU primary EGL reclamation) |
| **Citri v3 (`23654c685`, 18 files)** | `defer_gate` & `--pf384` wired; `test_citri_ports_cxx23` 9/9 PASS; Lean 4 PASS | 4 kernel/policy components remain unwired or uncalibrated on real `gfx1101` (`track9_q4k_strips16_rmsnorm`, `int8_wmma_prefill_64x64`, `w9_q4k_scale_probe`, `select_verify_width` PR #25) | **Design 3** (Evidence-based wiring triage & calibration plan) |

---

## Design 1 (Priority 1 — Highest Leverage): `RotG4:k5v4` Long-Context Cooperative GQA-16 / Multi-Row Shared Decode (`KL = 0`)

### 1.1 Root-Cause Anatomy of the `68.91 ms` (65.8%) Wall

Inspecting [`glimmer_gqa16_global_rotg4_rows_kernel`](../../engine/src/glimmer/hip/glimmer_global_kv_2bit_gfx1101.hpp#L768-L932) and its ELF metadata (`vgpr_count = 42`, `sgpr_count = 42`, `LDS = 0 B`, `scratch = 0 B`):

1. **256× Redundant Dequantization & Memory Reads (Compute + L1/Constant Bound):**
   - Launch geometry is `grid = (32 Q heads, 16 rows)`, `block = (32, 1, 1)` = **1 Wave32 per block**.
   - Every KV head (`kvh = qh >> 4 ∈ {0, 1}`) is shared by **16 Q heads × 16 Verify rows = 256 independent blocks**.
   - Each of the 256 blocks independently reads `k_u8` (`88 B/tok`) and `v_u8` (`72 B/tok`) and executes `decode_128_rot4<5u>` + `decode_128_rot4<4u>` across all `cold_toks = 36,288` tokens:
     $$\text{Total decodes per Verify16} = 13 \text{ layers} \times 512 \text{ waves} \times 36,288 \text{ toks} = 2.415 \times 10^8 \text{ K+V decodes}$$
   - Even though `13.7 MiB/layer` fits completely inside RX 7800 XT's 64 MiB Infinity Cache (MALL), executing ~35–40 ALU/LUT/shift/FP16-cvt instructions per K+V decode × `2.415e8` across 60 CUs @ 2.4 GHz takes **`~65 ms`**, matching the measured **`67.6 ms`** almost to the millisecond.
2. **32× Redundant Uniform Header Loads per Wave:**
   - Inside `decode_128_rot4<kBits>`, all 32 lanes read the identical 8-byte token header (`load_hdr(slot_ptr, kSlotBytes)` at non-128B-aligned stride `88 B` / `72 B`) instead of loading once into SGPR via lane 0 + `__builtin_amdgcn_readfirstlane`.
3. **Zero Split-K Parallelism for Short Batches (`M = 1` AR, `M = 4`, or 256K Context):**
   - At `M = 1`, `grid = (32, 1)` launches only 32 waves across 60 CUs (nearly 50% of CUs completely idle!). Even at `M = 16`, 256K context (`253,952` cold tokens) runs a single monolithic loop per wave with no Split-K reduction.
4. **Prefill Amplification:**
   - During `--kv-2bit` prefill, 64-row tiles invoke `glimmer_gqa16_global_rotg4_rows_kernel` repeatedly (600 calls across 38.4K tokens), pulling 38.4K prefill down to `383.4 tok/s`.

### 1.2 Staged `KL = 0` Architecture (Strict 1-Variable A/B Stages)

Every stage below preserves **exact FP32 accumulation order** (`t = 0 .. cold_toks - 1`, exact online softmax, single inverse RHT-128, **zero FP16 re-quantization of decoded KV**, mathematical **`ΔKLD = 0`**):

#### Stage 1A: Uniform SGPR Header + Register-LUT `decode_128_rot4` + KV-Head Row Grouping (`0 B` LDS, Drop-In)
- **Uniform Header Broadcast:** Load the 8-byte header (`svec`, `mode`, 4×6-bit `rg`) once in lane 0 (or two aligned 32-bit loads where applicable) and broadcast via `__builtin_amdgcn_readfirstlane` into SGPRs; compute `group_scale` for all 4 groups in SGPR/VALU once.
- **Wave32 Register LUT (`__shfl`) for `kG5F32[32]` and `kG4F32[16]`:**
  - Because Wave32 has **32 lanes**, lane `i ∈ [0, 31]` can hold `const float lut_g5 = kG5F32[lane]` and `const float lut_g4 = kG4F32[lane & 15]` permanently in **2 VGPRs**!
  - Replacing constant/global table lookups `kG5F32[code5]` / `kG4F32[code4]` with `__shfl(lut_g5, code5, 32)` (`ds_bpermute_b32` — single-cycle cross-lane permute, zero memory/L1 traffic!) eliminates 8 memory/constant-cache loads per token per wave!
- **KV-Head Row Grouping (`RX7800XT_INFINITY_CACHE_AND_GPU_CONTROL.md` §2):**
  - Keep `grid = (32, rows)` unchanged (so `stored` computation stays invariant); remap `(blockIdx.x, blockIdx.y)` by a proven bijection grouping `G ∈ {2, 4}` rows per `kvh` (`Row 0 Q0..15 → Row 1 Q0..15 → Row 0 Q16..31 → Row 1 Q16..31`) so MALL serves each KV head across consecutive waves.

#### Stage 1B (Main Breakthrough): Zero-LDS Register-Resident Multi-Q Cooperative Wave (`Q_GRP = 4` Q-Heads per Wave32)
- **Key Insight:** Current kernel uses only **`42 VGPR`**, leaving **`86 VGPR` free** under the `128 VGPR` (2× occupancy) ceiling and **`0 B` LDS**!
- **Geometry:** Launch `grid = (8, rows)` (instead of `(32, rows)`), `block = (32, 1, 1)` — **each Wave32 owns 4 consecutive Q heads** `qh_base = blockIdx.x * 4 + {0, 1, 2, 3}` (all 4 guaranteed to share the exact same `kvh = blockIdx.x >> 2`, because `16 % 4 == 0`!).
- **Register Budget (Zero LDS, Zero Barriers, `0 B` Scratch):**
  - `q_rot[4][4]` = 16 VGPRs, `a_rot[4][4]` = 16 VGPRs, `m_rot[4]` + `l_rot[4]` = 8 VGPRs, `k_rot[4]` + `v_rot[4]` = 8 VGPRs, temporaries + 2 LUT VGPRs ≈ **`~84–96 VGPR <= 128`** (preserves 2× occupancy!).
- **Inner Cold Loop (4× Fewer Decodes, Identical FP32 Math):**
  1. Decode `k_rot[4]` **once** (`decode_128_rot4<5u>`) and `v_rot[4]` **once** (`decode_128_rot4<4u>`).
  2. For `q = 0..3`: compute `dot_q = reduce_sum_f32(dot4(q_rot[q], k_rot))` and update `(m_rot[q], l_rot[q], a_rot[q][0..3])`.
  3. After loop: run `wht128_warp(a_rot[q])` + inverse sign + merge with Sink-64 / Recent-2048 + gate + store for `q = 0..3`.
- **Expected Speedup (38.4K Verify16):**
  - Cuts total `decode_128_rot4` calls from **`256× → 64×` (`4.0×` reduction)** with **zero LDS, zero barriers, zero extra memory, and `ΔKLD = 0`**.
  - Expected `qknorm+attn`: **`68.91 ms → ~18–22 ms` (`-47 to -51 ms/r`)** → 38.4K Verify16 drops **`104.80 → ~54–58 ms/r` (`~1.85×` faster)**!

#### Stage 1C (Full Roofline): Cooperative 4-Wave Block + `16-Token` FP32 LDS Tile + Split-K (`16×–64×` Decode Reduction)
- **Geometry:** `block = (128, 1, 1)` (4 Wave32s), `grid = (2 KV heads, num_row_groups * num_splits, 1)` where each block handles **all 16 Q heads of 1 KV head × `R_BLK` rows** (`R_BLK = 1` for `M = 1`, `R_BLK = 4` for `M = 16/64`):
  - Wave `w ∈ {0..3}` holds `4` Q heads × `R_BLK` rows (for `R_BLK = 1`: 4 Q/wave; for `R_BLK = 4`: 4 rows × 1 Q-group per pass, or 16 Q heads × 4 rows tiled cleanly).
- **Sequential Reuse of `8,192 B` LDS (`<= 32 KiB` Cap, Zero FP16 Rounding!):**
  - Cooperative 4-wave decode of **16 cold tokens** into `__shared__ float s_kv[16][128]` (`8,192 B` = **4 tokens per wave**!):
    1. All 4 waves decode 16 K vectors (`4 toks/wave`) into `s_kv[16][128]` → `__syncthreads()`.
    2. Each wave reads `s_kv[0..15]` from LDS and computes all `16 × Q_PER_WAVE` dot products (`scores[16]`) → `__syncthreads()`.
    3. All 4 waves decode 16 V vectors (`4 toks/wave`) into the **same** `s_kv[16][128]` buffer → `__syncthreads()`.
    4. Each wave runs exact online softmax over `scores[0..15]` and accumulates `a_rot` from `s_kv[0..15]`.
- **Arithmetic & Bandwidth Result:**
  - **Decode count reduction:** **`16×`** (at `R_BLK = 1`) to **`64×`** (at `R_BLK = 4`, Verify16/Prefill64)!!
  - **LDS:** `8,192 B` (only 25% of 32 KiB limit → high CU occupancy!).
  - **Split-K (`num_splits ∈ {1, 4, 8, 16}`):** Uses the existing `SharedRowAttn` partial combine pattern (`part_o`, `part_m`, `part_l`) so even `M = 1` AR and `256K` context saturate all 60 CUs!
  - **Expected 38.4K Verify16:** `qknorm+attn` **`68.91 ms → ~7–11 ms` (`-58 to -62 ms/r`)** → **38.4K Verify16 `104.80 → ~44–48 ms/r` (`2.2–2.4×` faster!)**, **38.4K Prefill `383 → ~700+ tok/s`**, and **256K Verify16 becomes practical at `~75–100 ms/r`**!

### 1.3 Lean 4 Proof Plan for Design 1 (`proofs/lean/StrataCitriPortsProofs.lean`, Section 9)
1. `rotg4_row_group_bijection`: KV-head row grouping `(blockIdx.x, blockIdx.y) ↔ (qh, row)` is a bijection on `[0, 32) × [0, R)` for all `R, G > 0` (`0` duplicates, `0` drops).
2. `rotg4_qgrp4_same_kvh`: For `qh_base = bx * 4`, all `q ∈ {0,1,2,3}` satisfy `(qh_base + q) / 16 = bx / 4` (strictly identical KV head).
3. `rotg4_coop_lds_fits`: `16 * 128 * 4 = 8,192 ≤ 32,768` (`gfx1101` LDS cap) and `4 * 4 = 16` tokens covered exactly with zero overlap across 4 waves.
4. `rotg4_splitk_partition_exact`: Split-K token ranges `[beg(s), end(s))` partition `[0, cold_toks)` disjointly and completely.

---

## Design 2 (Priority 2 — 2-GPU 28 GB Breakthrough): 70/30 Vocabulary-Parallel 202K `Q6_K` LM-Head (Pillar 2C)

### 2.1 Why Pillar 2C Unlocks a Compound Double-Win on `2-GPU Q4_K_M`

Our 2026-12-28 measurements proved that reserving `502 MiB` for the 3-bit `head_screen` on `2-GPU Q4_K_M` pushed `+3–4` FFN blocks onto RTX 3060, losing `-0.89 ms/r` on Verify16 and `-41 ms/tile` on PF512. With our new spill-aware planner skipping `head_screen` on tight `Q4_K_M` splits, full `Q6_K` LM-Head (`lm_head_q6k+red`) takes **`2.026 ms/r`** (`5.5%` of Verify16) while `output.weight` (`V = 202,048`, `Q6_K`) occupies **`1,054.3 MiB`** on RX 7800 XT.

Splitting `output.weight` along the vocabulary dimension (`70%` AMD / `30%` NV):
- **Vocabulary Partition (128-row aligned on AMD, 32-row aligned on NV):**
  - `V_total = 202,048`
  - **`V_amd = 141,440`** (`70.003%`, `141,440 = 1,105 × 128`, **`738.0 MiB`** on RX 7800 XT — **frees `-316.3 MiB` AMD VRAM!**)
  - **`V_nv  =  60,608`** (`29.997%`, `60,608  = 1,894 × 32`, **`316.3 MiB`** on RTX 3060 — trivially fits in RTX 3060's ~8 GiB spare VRAM!)
- **PCIe Gen3 x4 Transfer Budget (Zero Amplification):**
  - **H2D (`x_f16[M, 6656]`):** `M = 16 → 213.0 KiB` (**~65 µs** at `3.2 GB/s`); `M = 1 → 13.3 KiB` (**~11 µs**).
  - **NV Compute (`60,608 × 6,656` `Q6_K`, `316.3 MiB`):** at RTX 3060 measured `Q6_K` throughput (`~270–300 GB/s`), **`~1.05–1.15 ms`** for both `M = 1` and `M = 16`!
  - **D2H (`(float max_val, int32_t argmax_id)[M]`):** `M = 16 → 16 × 8 B = 128 B` (**`< 2 µs`**!!); `M = 1 → 8 B`!
  - **AMD Compute (`141,440 × 6,656` `Q6_K`, `738.0 MiB`):** `2.026 ms × 0.70 =` **`1.42 ms`**!
- **Parallel Wall Time & Compound Effect:**
  - **LM-Head wall time:** `max(1.42 ms AMD, 0.065 + 1.15 + 0.002 = 1.22 ms NV)` = **`1.42 ms` (`-0.60 ms/r` vs `2.026 ms`, strictly exact `KL = 0`, 0 MiB `head_screen`!)**
  - **Freed `-316.3 MiB` AMD VRAM:** drops `Q4_K_M` auto-split by **`-2` blocks** (`k = 22 → k = 20` on V16; `k = 24 → k = 22` on PF512), saving another **`-2.0 to -2.6 ms/r`** in `hetero_wait_nv` on Verify16 and **`-30 to -40 ms/tile`** on PF512!
  - **Combined Target:** `2-GPU Q4_K_M` Verify16 **`35.31 → ~32.2–32.7 ms/r`** (`1.20×` faster than 1-GPU `IQ3_S`, GOLD `Q4_K_M` quality!), PF512 **`1,066 → ~1,140+ tok/s`**!

### 2.2 Clean Implementation Blueprint (Zero HIP/ROCr, Zero `cudaHostRegisterMapped`)

1. **RTX 3060 Kernel (`engine/src/kfd_native/cuda_ffn_sm86.cu`):**
   - Reuse existing `repack_q6k_tile8_kernel(d_raw, d_w_lm_nv, V_nv, H / 256)` (`1,680 B` per 8-row × 256-K Tile-8-SOA, already proven `0 B` spills and `cos = 0.9999999`).
   - Add two lightweight argmax-fused kernels mirroring `ffn_down_m1_q6k_kernel` (for `M = 1`) and `ffn_down_mma_q6k_xor_kernel<1>` (for `M = 2..32`, `MT = 1` or `MT = 2`):
     - Instead of storing `[M, V_nv]` logits to VRAM, each block (`4` warps = `32` vocab rows) applies `sign_mul` (`output_mult`), runs warp+block argmax reduction with tie-break (`val > best || (val == best && idx < best_idx)`), and writes `(part_val[m][bx], part_idx[m][bx])` (`bx ∈ [0, 1894)`).
     - Launch 1 small 256-thread reduction block per row `m ∈ [0, M)` writing `NvArgmaxPair { float val; int32_t idx; }[M]` (`idx` shifted by `+V_amd`), then D2H `M * 8 B` into `cudaHostAlloc` pinned memory (`0 B` spills, pre-capturable into `cudaGraphExec_t` for `M = 1, 16, 32`!).
2. **RX 7800 XT Side (`engine/src/kfd_native/strata_glimmer_kfd.cpp`):**
   - When `hetero_on && !dump_logits_mode && t_out_w->ggml_type == 14u`:
     - Allocate & repack only `V_amd` rows of `output.weight` on RX 7800 XT (`-316.3 MiB`); upload rows `[V_amd, V)` to RTX 3060.
     - Existing `k_lm_q6k` / `k_lm_q6k_4` / `k_lm_red` run unchanged with `V = V_amd` (`lm_tiles = V_amd / 64`).
     - Trigger NV LM-Head via the existing `HeteroGttLayout` doorbell right after `post_ffn_norm` of layer `L-1` writes `d_xf16` (1-row or 16-row mirror into GTT, exact same safe `cudaHostAlloc` + `cudaMemcpyAsync` relay!).
     - Wait on NV LM-Head completion after RX 7800 XT `ib_post` finishes; merge `(amd_val[m], amd_idx[m])` with `(nv_val[m], nv_idx[m])` on CPU in `16` comparisons (`< 0.1 µs`):
       ```cpp
       const bool nv_wins = (nv.val > amd.val) || (nv.val == amd.val && nv.idx < amd.idx);
       final_argmax[m] = nv_wins ? nv.idx : amd.idx;
       ```
   - **Full-Vocab `--dump-logits` Compatibility:** When `--dump-logits` is requested for KLD verification, either keep `V_amd = V` (single-GPU LM-Head) or copy NV logits `[M, V_nv]` into the upper slice of `dump_logits_buf` so full-vocab KLD can be verified directly against the unsplit 202K baseline (`expected ΔKLD = 0.000000`, Top-1 `100.00%`).

### 2.3 Lean 4 Proof Plan for Design 2 (`proofs/lean/StrataCitriPortsProofs.lean`, Section 10)
1. `vocab_split_exact_partition`: `V_amd + V_nv = 202048`, `V_amd % 128 = 0`, `V_nv % 32 = 0`, disjoint index intervals `[0, V_amd)` and `[V_amd, V_total)`.
2. `argmax_pair_merge_assoc_exact`: Deterministic `(val, idx)` lexicographic max (`val` desc, `idx` asc) over `[0, V_amd) ∪ [V_amd, V)` equals the global argmax over `[0, V)` (associativity + strict tie-break invariance → `KL = 0`).
3. `vocab_split_vram_reclaim`: AMD VRAM drops by `316+ MiB` and total NV VRAM stays `<= 12,157 - 384 MiB`.

---

## Design 3: Citri v3 (`23654c685`) Unwired Components Audit & Evidence-Based Triage

Commit `23654c685` added 18 files (all passing `test_citri_ports_cxx23` 9/9 and Lean 4 after our 2026-12-28 fixes). Auditing actual call sites against real RX 7800 XT profiles yields a clear accept / defer / reject verdict for every component:

| Component in `23654c685` | Current Wiring Status | Real-HW Evidence & Engineering Assessment | Verdict / Next Action |
| --- | --- | --- | --- |
| `defer_gate` in `strata_glimmer_kfd.cpp` + `kfd_shared_row_attn.hpp` | **WIRED** (rows `<= 16` shared-row path) | Overlaps `attn_gate` behind `k_sr_split`; verified passing strict-gfx1101 & C++23 tests. | **KEEP** (already live) |
| `--pf384` (`STRATA_KFD_PF384=1`) in `kfd_pf64_prefill.hpp` + `strata_glimmer_kfd.cpp` | **WIRED (opt-in)** | Useful for prompts `384..511` or tails `384` mod `512` (saves `256+128` two-pass split). | **KEEP / BENCHMARK** on 384-tok & 1K–4K tail prompts in next session |
| `glimmer_dflash2_adaptive_width.hpp` (`select_verify_width` PR #25 cost model) | **HEADER + UNIT TEST ONLY** (`strata_glimmer_kfd.cpp` includes header but does not invoke `select_verify_width`) | **HIGH VALUE at long context!** Prior uses XTX→7800XT bandwidth ratio (`1.5385×`), predicting `v16 - v8` grows with `pos`. At 38.4K (`104.8 ms/r`), skipping wide Verify16 when draft confidence is low can save `30–40%` on low-accept turns, **strictly distribution-preserving (`ΔKLD = 0`)**. | **WIRE AFTER DESIGN 1** (re-calibrate `v8_full_ms` / `v16_full_ms` coefficients using post-Design-1 real 8K/32K/128K measurements!) |
| `glimmer_wmma_gqa16_verify_gfx1101.hpp` (PR #22 single-barrier double-buffered K-loop, `21,216 B` LDS) | **COMPILED in `glimmer_dflash2_gfx1101.hip`** (via `glimmer_w12_wmma_prefill_gfx1101.hpp`) | Active on FP16 Verify attention; `21,216 B <= 32,768 B` passes strict-gfx1101 (`0 B` scratch). | **BENCHMARK** at FP16 16K–32K context to confirm gain vs single-buffered baseline |
| `glimmer_track9_q4k_strips16_rmsnorm_gfx1101.hip` (`q4k_strips16_matvec_w32` + `rmsnorm_f32_w32_1024`) | **UNWIRED** (not in `CMakeLists.txt` `_hip_sources`) | 1) `rmsnorm_f32_w32_1024` is standalone FP32 RMSNorm; our production hot path already fuses `post_attn_norm` (`0.43 ms/52L`) & `post_ffn_norm` (`0.49 ms/52L`) with residual-add + FP16/INT8 quantize — unfusing would **regress**. 2) `q4k_strips16_matvec_w32` requires **uniform sub-block scales (`sc=1, m=0`)** and targets `M = 1` matvec (`132 B` vs `144 B` = `-8.3%`). | **DO NOT WIRE `rmsnorm_f32_w32_1024`** (superseded by fused norms). **PROBE FIRST** on `Q4_K_M` weights using `probe_q4k_uniform_superblocks_w9_report` — wire `q4k_strips16_matvec_w32` **only if** real uniform super-block rate > 50% (otherwise defer/retire). |
| `int8_wmma_prefill_64x64.hpp` (`int8_wmma_prefill_64x64x128_kernel`) | **HEADER + UNIT TEST ONLY** (`EnableSwiglu` `static_assert` unimplemented) | Assumes pre-dequantized dense `[N, K]` INT8 weight matrix (`1.0 B/weight`, 2.0–2.4× larger than `Q4_K`/`IQ3_S` in VRAM!). Our FP16 WMMA PF128 fused GU + MALL `G=16` already hits **`1,004 tok/s` (1-GPU `IQ3_S`)** / **`1,066 tok/s` (2-GPU `Q4_K_M`)** directly from compressed weights with `0 B` extra VRAM. | **DEFER** unless fused on-the-fly `Q4_K/IQ3_S → INT8` dequant + `EnableSwiglu` + `<= 0.006` KLD is demonstrated faster than FP16 WMMA PF128. |

---

## Design 4 (Zero-Code `+720–1,170 MiB` VRAM Reclamation): Ubuntu Wayland Mutter Primary GPU Fix

### 4.1 Measured Root Cause (2026-12-28)
Even though the physical monitor is plugged into Ryzen 7 9700X iGPU (`/sys/class/drm/card3-DP-3/status = connected`, and all RX 7800 XT physical connectors `card1-{DP-1,DP-2,HDMI-A-1,HDMI-A-2}` are `disconnected`), `/proc/*/fdinfo` and `glxinfo -B` revealed that **GNOME Mutter selected RX 7800 XT (`0000:03:00.0`) as the default Wayland/OpenGL EGL renderer**:
- `gnome-shell`: **`377 MiB`** on `0000:03:00.0`
- `coolercontrol`: **`502 MiB`** on `0000:03:00.0`
- `antigravity-app --type=gpu-process`: **`259 MiB`** on `0000:03:00.0`
- Total external VRAM stolen from RX 7800 XT: **`720–1,170 MiB`**, pushing `2-GPU Q4_K_M` from `k = 20` (`33.6 ms/r`, `1,133 tok/s`) up to `k = 25–27` (`37.0 ms/r`, `960 tok/s`)!

### 4.2 Fully Reversible User-Approved Procedure (Requires `sudo` — Do Not Run Without Explicit Approval)
1. Create `/etc/udev/rules.d/61-mutter-primary-gpu.rules` pinning `0000:0f:00.0` (`Ryzen 7 9700X iGPU`, `card3`) as Mutter's preferred primary renderer:
   ```udev
   ENV{DEVNAME}=="/dev/dri/card*", KERNELS=="0000:0f:00.0", SUBSYSTEM=="drm", TAG+="mutter-device-preferred-primary"
   ```
2. Reload udev (`sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=drm`) and log out / log back in (or reboot).
3. Verify `glxinfo -B | grep "OpenGL renderer"` reports `AMD Ryzen 7 9700X ... (radeonsi, raphael_mendocino)` and `cat /sys/class/drm/card1/device/mem_info_vram_used` drops from `~1,228 MB` to **`< 64 MB`**.
4. **Rollback:** `sudo rm /etc/udev/rules.d/61-mutter-primary-gpu.rules` + relogin restores prior behavior completely.
5. **Immediate Zero-Code Gain:** Reclaims **`~1.1 GiB`** on RX 7800 XT → `2-GPU Q4_K_M` auto-plans `k = 20–21` (with Design 2: `k = 20` + `head_screen` unneeded!) → Verify16 drops **`37.0 → ~33.5 ms/r`** (`~32.2 ms/r` with Design 2) and PF512 climbs **`960 → 1,135+ tok/s`**!

---

## Adversarial Review & Hard Invariant Checklist (Pre-Implementation Gate)

- **Hard Invariants Enforced on Every Stage:**
  - `0 B` flat-scratch, Wave32, `<= 32,768 B` LDS (`--strict-gfx1101` PASS on ROCm 10.2).
  - `0 B` stack frame / `0 B` spills in `ptxas -v` on `sm_86`.
  - **NEVER** `cudaHostRegisterMapped` zero-copy GPU writes on RTX 3060; always `cudaHostAlloc` + `cudaMemcpyAsync`.
  - PCIe Gen3 x4 **`+0` replays** (`Replays Since Reset` unchanged, `Rollovers = 0`).
  - **`SWAP = (0, 0)`**, `STRATA_DRIVE_TEMP` UNSET, zero unintended SSD spill.
  - **`ΔKLD <= 0.006`** (Design 1 & Design 2 target exact **`ΔKLD = 0`**), **Needle `3/3`**, exact token hash parity.
  - Every new layout/bijection/merge invariant proved in Lean 4 (`0 sorry / 0 admit / 0 axiom / 0 warnings`) **before** benchmark adoption.

---

## Recommended Next-Session Execution Sequence

1. **(Optional User-Approved System Fix — Design 4):** Apply Mutter iGPU primary udev rule (with explicit user `sudo` confirmation) to reclaim `~1.1 GiB` RX 7800 XT VRAM immediately.
2. **Stage 1 (Design 1A → 1B → 1C):** Prove Section 9 Lean 4 theorems, then implement `RotG4:k5v4` Cooperative Multi-Q (`Q_GRP=4` → 4-Wave 16-tok FP32 LDS + Split-K) with strict 1-variable A/B at `8K / 38.4K / 128K / 256K` (`target: 68.91 ms → < 12 ms`, `ΔKLD = 0`).
3. **Stage 2 (Design 2 — Pillar 2C):** Prove Section 10 Lean 4 theorems, then implement 70/30 Vocab-Parallel 202K `Q6_K` LM-Head (`V_amd=141,440 / V_nv=60,608`, `128 B` D2H exact merge, `-316 MiB` AMD VRAM) with strict 1-variable A/B on `2-GPU Q4_K_M` (`target: Verify16 ~32.2 ms/r`, `PF512 ~1,150 tok/s`, full-vocab `ΔKLD = 0`).
4. **Stage 3 (Design 3):** Calibrate and wire `select_verify_width` (PR #25) for long-context adaptive Verify8/Verify16 (`ΔKLD = 0`), and run `probe_q4k_uniform_superblocks_w9_report` on `Q4_K_M` to make a final keep/retire decision on `track9_q4k_strips16`.

# RX 7800 XT (`gfx1101`) Next-Gen Optimization & Practical Quality Detailed Design Specification (Tracks #1–#10)

- **Date:** 2026-12-25 (Base commit: `5e60a79af`, Branch: `rx7800xt-opt`)
- **Target Hardware:** Ubuntu 24.04.5 LTS + apt ROCm 10.2 / Native `/dev/kfd` (`0-HIP / 0-ROCr`) · Stock AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GiB VRAM, Headless `15,872 MiB` safe cap via `gfx1036` iGPU) · Ryzen 7 9700X · 32 GiB DDR5-5600
- **Target Models:** `Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf` (`11,931 MiB`) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1,784 MiB`), plus MoE dual-track `Qwen4-35B-A3B`
- **Evidence Basis:** Real-hardware `--profile-v16`, `--profile-df2`, `--profile-pf`, GGUF 52-layer full tensor audit, HSACO register/LDS metadata audit (`glimmer_hsaco_metadata_gen.hpp`), `docs/RX7800XT_REJECTED_EXPERIMENTS_SSOT.md`, `kusuriya-labs/shelf` (`main` + `experimental/muse-glimmer-sidecar` 2026-12-25), and external SOTA research.

---

## 0. Physics Roofline, Measured Baselines & Gap Analysis

### 0.1 Stock RX 7800 XT (`gfx1101`) Hardware Limits
| Resource | Theoretical Peak | Sustained Measured Ceiling |
|---|---:|---:|
| HBM / GDDR6 Bandwidth | `624 GB/s` | `~510–535 GB/s` (`lm_head_q6k`: `484 GB/s`, `M=1`: `418 GB/s`) |
| FP16 WMMA (`v_wmma_f32_16x16x16_f16`) | `74.6 TFLOPS` | `~55–62 TFLOPS` (current `ffn_gu128`: `50.6 TFLOPS` = 68%) |
| INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) | `149.3 TOPS` | `~105–125 TOPS` (`2×` FP16 peak) |
| MALL (Infinity Cache) / L2 | `64 MiB` / `4 MiB` | `d_x + d_proj_out + d_xf16 = 34 MiB < 64 MiB` |
| Headless VRAM Safe Cap | `15,872 MiB` | 4K+HS: `~14,507 MiB` / 256K `RotG4`+HS: `~15,465 MiB` |

### 0.2 Measured Baseline (`5e60a79af`) vs Physical Limit vs Mission Spec
| Metric | Measured (`5e60a79af`) | Dense 30B (`12.51 GB`) Physical Ceiling | Mission Spec | Breakthrough Lever |
|---|---:|---:|---:|---|
| Non-Speculative Decode (`M=1`) | `33.4 tok/s` (`29.96 ms`) | `49.9 tok/s` (peak) / `~42.5 tok/s` (sustained) | `260 tok/s` | Dense full-read DRAM ceiling is `50 tok/s`; requires **block-sparse FFN (`CATS/TEAL`)** or **MoE (`Qwen4-35B-A3B`, ~1.8 GB active → 346 tok/s ceiling)** |
| Speculative Decode (Fixed / Chat / Prose) | `125.0` / `91.3` / `58.9 tok/s` | Verify16 HBM floor `~23.4 ms/r` × `acc 15` = `~640 tok/s` | `1,000 tok/s` | Verify16 `41.0 → ~34–36 ms/r` + Draft `5.1 → ~3.8 ms/r` + `tree32` 8-wave lockstep + Suffix grafting (MoE reaches `1,000 tok/s`) |
| Fresh 8K Prefill (`--prefill512`) | `769 tok/s` (`pos=0: 906.5`) | FP16 WMMA `1,484 tok/s` / **INT8 WMMA `2,960 tok/s`** | `12,000 tok/s` | **`MX-Q8_K` INT8 WMMA** (`2×` compute ceiling) + **`Q_rows=64` FA2** (eliminating `+119 ms/tile` `attn_global` tax) + SLC Non-Temporal FFN |
| Long Context (`256K → 1M`) | 256K `RotG4:k5v4` (`max_kl=0.003855`) | 256K `1,058 MiB` / 1M `RotG4` `4.1 GiB` | `1,048,576 tok` | **Cooperative WMMA GQA-16 Verify (`6–8×`)** + **FP8 Cuboid Sparse Attention (`O(1)` decode)** + **NoPE `.sfkvbank`** |
| Practical Quality (Math/Code/JP) | Greedy baseline (no overthink/loop guard) | — | Coequal primary | **`MuseReasoningGuard` (`StopToAnswer` `reserve=384`)**: proven `66 → 92/100` (`+26 pt`, LCB `40%→93.3%`, wall time `-24%`) |

### 0.3 Measured Hotspots (`5e60a79af`)
- **Verify16 (`41.02 ms/r`):** `ffn_gu` `18.71 ms` (`45.6%`) + `ffn_down_iq3s/xxs` `7.28 ms` (`17.7%`) + `o_proj_q4k/ffn_down_q4k/q5k` `5.05 ms` (`12.3%`) + `qkv` `4.87 ms` (`11.9%`) + `lm_head(3b HS)` `1.68 ms` (`4.1%`) + `qknorm+attn @4K` `1.42 ms` (`3.5%`, explodes to `25–120 ms` at 32K–256K) + `post_norm` `1.25 ms` (`3.0%`).
- **8K Prefill (`pos=0: 564.8 ms/tile`, `8K avg: 684.0 ms/tile`):** `ffn_gu128` `279.7 ms` (`49.5%`) + `ffn_down` `159.5 ms` (`28.2%`) + `qkv` `64.1 ms` (`11.4%`) + `o_proj` `30.6 ms` (`5.4%`) + `post_ffn_norm` `16.0 ms` (`2.8%`, `4.5×` slower than `post_attn_norm` `3.56 ms` due to MALL eviction by 192 MiB FFN weights) + **`attn_global` growth `+119.2 ms/tile` (`17.4%` of 8K total!)**.
- **DFlash-2 Draft (`5.08 ms/r`):** `ffn_gu_q4k` `1.72 ms` + `ffn_down_q4k` `0.98 ms` + `qkv_q4k + o_proj_q4k` `0.69 ms` (= **`3.39 ms`, `66.7%` un-quantized FP16 WMMA!**) + `lm_head+topk` `0.71 ms` + `conv_proj_bf16` `0.50 ms` + misc `0.48 ms`.

---

## 1. Four Critical Adversarial Review Catches (Resolved Pre-Implementation)

Before editing any code, direct audits of the 52-layer GGUF, HSACO metadata, and `shelf` sources uncovered 4 critical traps:

| # | Trap Discovered | Measured Evidence | Resolved Architecture |
|---|---|---|---|
| **C1** | Static RMSNorm weight outlier splitting misses dynamic spikes | Full 52L GGUF audit: `attn_norm max/med = 2.6×`, `ffn_norm = 1.6×` (flat weights; spikes are dynamic residual/SwiGLU activations) | Replace static norm split with **`MX-Q8_K` (`E3M0` 3-bit per-32 micro-exponent `p ∈ [0..6]`, `64×` dynamic range, `0 B` extra VRAM, strictly non-overflowing `v_mad_i32_i24`)** |
| **C2** | Naive `M_TILES=2` for `tree32` spills VGPRs (`SCR > 0 B`) | `glimmer_hsaco_metadata_gen.hpp`: `iq3xxs_i8_fused_gu_silu` already uses **`233/256 VGPRs`**, `iq3s_gu` uses `226 VGPRs` (`+16` spills!) | Use **8-Wave (`256t`) Lockstep Split-Row `M=32`** (`wave 0..3` = rows `0..15`, `wave 4..7` = rows `16..31` sharing identical `grp` weights in L1: **`+0 VGPRs`**, `SCR = 0 B` guaranteed!) |
| **C3** | `shelf` `verify_megakernel.hip` uses RDNA4 (`gfx12`) 8-elem/lane WMMA | `verify_megakernel.hip` L360–478 uses `gfx12` `m = hi*8+e`, no lane replication | Derive exact RDNA3 (`gfx1101`) `half16_t` 16-elem/lane replication, `m = vg*2+is_hi`, `n = lane16`, and `__shfl_xor(...,16)` `P`-matrix repack in `10,640 B` bank-free LDS |
| **C4** | `MuseReasoningGuard` firing mid-speculative-commit corrupts KV | `muse_reasoning_guard.cpp` L495–595 | Feed `guard.ingest_token` token-by-token **before** KV compaction; truncate `accepted_len = i* + 1` at trigger index `i*`, then inject 4/6-token bridge cleanly |

---

## 2. Implementation-Ready Specifications (Tracks #1–#10)

### 2.1 [P0] Track #9 — `MuseReasoningGuard` (`StopToAnswer` `reserve=384` + Repeat-8-gram)
- **File:** `engine/src/kfd_native/kfd_reasoning_guard.hpp` (pure C++23, `0 B` VRAM, `0 µs` GPU overhead).
- **Evidence (`shelf` 2026-12-25 30B 100-question real-hardware A/B):**
  - `OFF`: `66/100` (GSM8K `26/30`, MATH-500 `28/40`, LCB Code `12/30`, 30 truncations, `502.3s`)
  - `StopToAnswer (reserve=384)`: **`92/100` (`+26 pt`)** (GSM8K `30/30`, MATH-500 `34/40`, **LCB Code `28/30 (93.3%)`**, 2 truncations, **`382.1s (-24%)`**).
- **Negative-result guard (DO NOT implement):** `shelf` Gate A step-metadata early-stop classifier (`AUROC 0.45–0.63` within MATH-500, NO-GO) and `surgical_loop_mode` (regressed LCB `28/30 → 24/30` at `reserve=384`).
- **Exact Muse-Glimmer token IDs & FSM:**
  - `kTokEom=200007, kTokEot=200008, kTokStart=200022, kTokMessage=200023, kTokAssistant=140680, kTokSpaceTo=328, kTokEqSelf=19669, kTokEqUser=76976`.
  - Effective reserve: `reserve = min(384, max(32, max_tokens / 4))`; `hard_cap = min(floor(max_tokens * 0.85), max_tokens - reserve)`.
  - Normal bridge (6 tok): `[200007, 200022, 140680, 328, 76976, 200023]`.
  - Tool-enabled bridge (4 tok): `[200007, 200022, 140680, 328]` + 1-step ban on `kTokEqSelf (19669)`.
  - Repeat-8-gram detector over 128-token ring (`min_think_steps=128`, `min_t_ratio=0.25`, `repeat_trigger=4`).
  - Speculative integration: evaluate `ingest_token` on `acc_toks[0..k-1]` **before** KV compaction; if triggered at `i*`, set `commit_k = i* + 1`, compact KV, flush `forced_queue` via `tail_ib` / M=1, and resume DFlash-2 immediately. Default ON for `--chat` / desktop chat; inert on raw fixed-length prompts (`14/14` exact parity preserved).

### 2.2 [P0] Track #2 — `Q4_K` / `Q5_K` Mixed-Sign INT8 WMMA (`o_proj`, `ffn_down`, & Draft All 5L)
- **File:** `engine/src/glimmer/hip/glimmer_kquant_i8_wmma_gfx1101.hpp`.
- **Exact GGUF coverage:** `o_proj_q4k` (`40L`, `2.23 ms`) + `ffn_down_q4k` (`7L`, `1.35 ms`) + `ffn_down_q5k` (`6L`, `1.47 ms`) = **`5.05 ms/r`** on Verify16; ALL 20 `Q4_K` tensors (`3.39 ms/r`, `66.7%`) on DFlash-2 Draft.
- **RDNA3 Hardware Primitive:** `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(/*A_signed=*/true, a_s8, /*B_signed=*/false, b_u8, c_i32, false)`.
- **Bit-exact SWAR unpack (0 FP32 `fmaf`, 0 FP16 casts):**
  - `Q4_K`: `out.u[w] = (q16_w >> (hi_nib ? 4u : 0u)) & 0x0F0F0F0Fu;` (**4–8 VALU** vs ~52 VALU FP16 dequant!)
  - `Q5_K`: `out.u[w] = ((q16_w >> ((ib32 & 1) ? 4u : 0u)) & 0x0F0F0F0Fu) | (((qh16_w >> ib32) & 0x01010101u) << 4);` (**16 VALU** vs ~70 VALU!)
- **Exact affine reconstruction (`KL <= 0.0005`, `0 B` extra weight VRAM):**
  - Co-locate `d_xsum[nb32 * M]` (`13.3 KiB`, raw INT8 sum per 32-element block) alongside `d_xscale` — emitted directly inside existing `tree_attn`, `fused_gu_silu`, `df2_conv_s0`, and `df2_bidir_attn` (0 extra launches).
  - Inner rescale (strictly FP32 `ds`/`dm`, never `DB_H2`): `acc[vg] = fmaf(fmaf(ds, float(iv[vg]), -dm * xsum[vg]), dx[vg], acc[vg]);`
  - LDS drops `8,192 B → 5,120 B` (`s_X 4096 + s_dx 512 + s_xs 512`), expected `VGPR <= 96`, `SCR = 0 B`.
- **Expected gain:** Verify16 **`-1.4 to -1.7 ms/r`**, Draft **`-1.1 to -1.3 ms/r`** (`5.08 → ~3.8 ms/r`).

### 2.3 [P1] Track #1 — `MX-Q8_K` (`E3M0` 3-Bit Micro-Exponent + `v_mad_i32_i24`)
- **Goal:** Unlock `v_mad_i32_i24` on Verify16 (`-2.5 to -3.5 ms/r`) AND `149.3 TOPS` INT8 WMMA on Prefill (`769 → ~1,400–1,650 tok/s`) with `0 B` extra weight VRAM and `max_kl <= 0.006`.
- **Format per 256-K super-block `kb`:**
  - Per-row base scale `d_256[m, kb] = A[m] / (127.0f * 64.0f)`.
  - Per-`ib32` 3-bit power-of-2 exponent `p[ib32] ∈ {0..6}` (`2^p >= 64 * max_m(amax[m, ib32] / A[m])`), packed as 1 `uint32_t` (`8 × 4 bit`) per `(m_tile, kb)` (`104 B` total!).
  - Quantize `q8 = clamp(round(x / (d_256[m] * (1 << p[ib32]))), -127, 127)` → recovers `+3..6` bits of SNR on non-spike sub-blocks across `64×` dynamic range!
- **Inner loop (`1 VALU/vg`, strictly non-overflowing):**
  - `sc_eff = (1 + 2 * sc_nib) << p` (`1..1,984 << 2^{23}`), `|iv| <= 117,856 << 2^{23}`, `|acc_i32| <= 8 * 117,856 * 1,984 = 1,870,610,432 < 2,147,483,647 = INT32_MAX`.
  - Rescale to FP32 **once per 256-K super-block** (`8×` fewer `v_cvt/v_mul/v_fma` ops).
- **Safety gate:** Validate full-vocab `max_kl <= 0.006` on Verify16 first; if SwiGLU `ffn_down` exceeds `0.006` under tile-shared `p`, apply tile-shared `p` to RMSNorm projections (`K=6656`, 57.5% of Verify / 61% of Prefill) and per-row `p` or exact Per-32 to `ffn_down`.

### 2.4 [P1] Track #4 — Adaptive Tree (`w256`) × Online Suffix Automaton Direct Branch Grafting
- **ABI Extension inside existing `GttControlSlot` (`3,712 + 128 = 3,840 B <= 4,096 B`, 0 new GTT allocs):**
  - `gpu_suffix_tokens[16]`, `gpu_suffix_len`, `gpu_suffix_match_len`, `gpu_suffix_base_prob`, `gpu_suffix_gamma`.
- **Host O(1) 4-gram hash index (`OnlineSuffixIndex`):** `head[65536]` + `prev[ctx_ring]` (`~2 MiB` host RAM, max 16 chain hops → `< 5 µs/r` even at 256K).
- **GPU grafting (`df2_adaptive_tree16_w256_kernel`):**
  - Inject `c_1` at root (`reach = gpu_suffix_base_prob`) and chain `c_2..c_L` (`reach *= gpu_suffix_gamma`) directly into the Best-First pool (deduping identical `(parent, tok)` and boosting neural nodes if aligned).
  - Bypass linear `p_lock` fast path whenever `gpu_suffix_match_len >= 4`.
  - Retain `CopyOnly` Draft skip (`-5.0 ms/r`) when `match_len >= 6 && avail_len >= 4 && agree_rate >= 0.60 && cooldown == 0`.
- **Expected gain:** `+30% to +100%` on code/editing/agent prompts, `0` overhead on prose, `KL = 0.000000`.

### 2.5 [P1] Track #6 — RDNA3 `gfx1101` Cooperative WMMA GQA-16 Verify Attention (FP16 & `RotG4:k5v4`)
- **Geometry:** `GQA = 16` (`32 Q / 2 KV`) × `16 KV tok` maps 1:1 onto RDNA3 `v_wmma_f32_16x16x16_f16_w32`!
- **Grid / Block:** `Grid = (2, num_splits * row_groups, 1)`, `Block = (256, 1, 1)` (8 waves = 8 query rows sharing 1 cooperatively decoded 16-tok KV tile).
- **LDS (`10,640 B <= 32 KiB`, bank-conflict free, `SCR = 0 B`):** `s_k[16][136]` (`4,352 B`) + `s_v[128][24]` (`6,144 B`) + `s_ks/s_vs/s_pos/s_ok` (`208 B`).
- **Exact RDNA3 lane mapping:**
  - `S = K_tile × Q^T`: `scores[vg]` holds `tok = vg * 2 + is_hi`, `qhead = lane16`.
  - Online softmax: 1 `__shfl_xor(..., 16, 32)` for `m_tile` and 1 for `l_sub` (each `lane16` owns 1 Q head independently).
  - `P` repack: 4 `__shfl_xor(..., 16, 32)` swaps interleave even/odd `pv_h` into identical `half16_t p_frag` on both half-waves (`is_hi=0,1`).
  - `O += V_tile × P`: `o_acc[ns][vg]` holds `dim = ns * 16 + vg * 2 + is_hi`, `qhead = lane16`.
  - `RotG4:k5v4`: accumulate entire Region 1 in rotated space, apply single inverse RHT-128 epilogue + sigmoid gate + direct `out_q8/scale/sum` write for Track #2 `o_proj_q4k`.
- **Expected gain:** **`6–8×` speedup** on 32K–256K Verify16 Attention (`25–120 ms/r → 3–15 ms/r`).

### 2.6 [P2] Track #7 — `Q_rows=64` FA2 Prefill + SLC Non-Temporal FFN + FP8 Cuboid Sparse Attention
1. **`Q_rows=64` FA2 Prefill:** 4 waves share 16-tok KV tile in `8.7 KiB` LDS → `4×` fewer Global KV reads (`32 → 8` per 512-row chunk), slashing `+119 ms/tile` 8K tax to `~30 ms/tile`.
2. **SLC Non-Temporal FFN Weight Loads:** `__builtin_nontemporal_load` on PF128 FFN weight streams keeps `d_x` (`13.6 MB`) and `d_proj_out` (`13.6 MB`) hot in 64 MiB MALL → `post_ffn_norm` drops `16.0 → ~4–5 ms/tile`.
3. **FP8 Cuboid Bounding-Box Sparse Attention (64K–1M Global 13L):** Per-16-tok page `(k_min_fp8[128], k_max_fp8[128])` (`16 B/tok` = `52 MiB` at 256K). Exact interval-product upper bound guarantees true max-score pages are never pruned; selects Sink + Recent + Top-256 pages (`4,096 tok`) for `O(N)` prefill and `O(1)` decode at 256K–1M.

### 2.7 [P2] Track #3 — `tree32` 8-Wave Lockstep Split-Row Verify (`+0 VGPR`, `SCR = 0 B`)
- `Block = 256` (8 waves): `m_half = wave >> 2` (`0..15` vs `16..31`), `w4 = wave & 3` (`grp = blockIdx.x * 4 + w4`).
- Sibling waves `(w4, w4+4)` consume the identical Tile16 weight group at the exact same `kb` (1.0× HBM read via L1 hit), `s_X[32][256]` (`8 KiB`), `LDS = 11 KiB` (`IQ3_S`) / `25 KiB` (`IQ3_XXS`) `<= 32 KiB`, **`+0 VGPRs` vs M=16 (`SCR = 0 B` guaranteed)**.
- Cuts `tree32` Verify `76.5 → ~44–46 ms/r`.

### 2.8 [P3] Track #8 (`.sfkvbank` + QSA) & Track #5 (DFlash-2 Online LoRA)
- **NoPE `.sfkvbank`:** Stores only NoPE Global 13L `RotG4:k5v4` user/tool KV pages (`4,160 B/tok` + QSA INT8 keys `832 B/tok` ≈ `5.0 KB/tok` → `100K` tok in `~500 MiB` VRAM or `1M` tok in `5.0 GiB` Host DDR5 mmap). Zero-trigger QSA gate preserves `KL = 0.000000` on unrelated prompts.
- **DFlash-2 Online LoRA:** Single SwiGLU-LoRA (`rank=16`, `640 KiB` VRAM, `< 25 µs/r`) before DFlash-2 head; Target untouched (`KL = 0.000000`).

### 2.9 [P4] Track #10 — Block-Sparse FFN (`CATS/TEAL`) & `Qwen4-35B-A3B` MoE Dual-Track
- **Tile16-aligned `CATS`:** Skip `Up` + `Down` Tile16 blocks when `max_{i=0..15} |SiLU(gate_i)| < τ_l` (must pass per-layer calibrated `max_kl <= 0.006` and 0% regression on 100-question practical suite).
- **MoE Cross-Pollination (`Qwen4-35B-A3B`):** Port the 6 proven KFD Native pillars to the `~1.8 GB` active-weight MoE path to physically reach the `260 tok/s` non-speculative and `1,000 tok/s` speculative mission targets.

---

## 3. Lean 4 Formal Verification Plan (Theorems 62–71)

All tracks must ship with `0 sorry / 0 warnings` proofs in `proofs/lean/StrataKfdWavePortsProofs.lean`:
- **Thm 62 (#2):** `Q4_K`/`Q5_K` SWAR unpack `BitVec` exactness + affine dot-product identity with `d_xsum`.
- **Thm 63 (#1):** `MX-Q8_K` (`p ∈ [0..6]`) 24-bit input bounds (`117,856 < 2^{23}`, `1,984 < 2^{23}`) & 32-bit non-overflow (`1,870,610,432 < 2^{31}`).
- **Thm 64 (#4):** Post-graft 16-node strict topological order (`parent[i] < i`), uniqueness, and ancestor mask closure.
- **Thm 65 (#6):** RDNA3 WMMA `m = vg*2+is_hi` + `__shfl_xor(...,16)` `P` repack bijection & `10,640 B <= 32 KiB` LDS.
- **Thm 66 (#3):** 8-wave lockstep `M=32` row partition bijection, sibling weight sharing, and `<= 25 KiB` LDS.
- **Thm 67 (#7):** FP8 Cuboid interval-product upper-bound soundness (`q·k <= max(4 corners)`).
- **Thm 68 (#7):** `Q_rows=64` tile partition (`512/64 = 8`) & 256K Cuboid VRAM cap (`<= 15,872 MiB`).
- **Thm 69 (#9):** `MuseReasoningGuard` reserve monotonicity, bridge termination, and speculative `commit_k <= k` KV consistency.
- **Thm 70 (#8/#5):** `.sfkvbank` `4,160 B/tok` layout alignment, zero-trigger `KL=0`, and Online LoRA `640 KiB` budget.
- **Thm 71 (#10):** Tile16 block-sparse `CATS` index bijection (`19968 = 1248 × 16`).

---

## 4. Recommended Implementation Sequence & Mandatory Gates

Execute sequentially, enforcing `--strict-gfx1101` (`0 B` scratch), Lean 4 `0 sorry`, `SWAP=(0,0)`, `<= 15,872 MiB`, and `max_kl <= 0.006` / Needle 3/3 at every step:
1. `#9 MuseReasoningGuard` (`reserve=384` + 100-question baseline A/B)
2. `#2 Q4_K/Q5_K Mixed-Sign INT8 WMMA` (Verify16 + Draft)
3. `#4 Adaptive Tree × Online Suffix Automaton Direct Grafting`
4. `#1 MX-Q8_K` (Verify16 KL gate first → then Prefill `149.3 TOPS` INT8 WMMA)
5. `#6 Cooperative WMMA GQA-16 Verify` (FP16 & `RotG4:k5v4`)
6. `#7 Q_rows=64 FA2 + SLC Non-Temporal FFN + FP8 Cuboid Sparse Attention`
7. `#3 tree32 8-Wave Lockstep Split-Row Verify`
8. `#8 NoPE .sfkvbank` + `#5 DFlash-2 Online LoRA`
9. `#10 CATS Block-Sparse FFN` + `Qwen4-35B-A3B` MoE cross-pollination

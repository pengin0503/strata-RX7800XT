# RX 7800 XT (`gfx1101`) Rejected & Neutral Experiments — SSOT Do-Not-Repeat Ledger

**Branch:** `rx7800xt-opt` | **Base HEAD:** `23654c685`+ | **Updated:** 2026-12-28
**Scope:** Canonical do-not-repeat ledger shared by Codex and AGY covering **W12–W22** and **Wave A–D** (plus pre-W12 critical traps from `docs/RX7800XT_MEASURED_LEDGER.md`).
**Rule:** Do **not** re-enable, re-implement, or re-benchmark any entry below unless its **Reopen Condition** is explicitly met. Every figure traces to `docs/RX7800XT_MEASURED_LEDGER.md`, `docs/research/RX7800XT_RDNA3_PORTS_2026_12_24.md`, or `docs/bench-results/kfd-*/results.json`.

---

## 2026-12-26..28 — Heterogeneous 2-GPU & `gfx1101` MALL / LM-Head Hardware & Pipeline Traps

| Track | Experiment / Configuration | Date | Observed Failure / Regression | Root Cause | Status | Reopen Condition |
|---|---|---|---|---|---|---|
| **`gfx1101` MALL** | X-Group Swizzle (`G=16` / `G=8`) on `ffn_down_iq3s` (`54.5 MiB`) & `ffn_down_xxs` (`48.5 MiB`) PF128 kernels | 2026-12-28 | `ffn_down_iq3s` regressed **`78.96 → 79.34–79.39 ms` (`+0.37–0.43 ms`)** vs unswizzled `0` (while `ffn_gu128` `97–143 MiB` won **`-11.3 ms`** at `G=16` and `q4k/q5k` down `71–87 MiB` won at `G=8`) | `48–55 MiB` weights already fit completely inside RX 7800 XT's 64 MiB Infinity Cache (MALL); extra column banding only fragments wave scheduling across `gx=52` tiles | **REJECTED / REVERTED** | Reopen only for matrices whose per-layer weight footprint exceeds 64 MiB MALL |
| **`gfx1101` LM-Head** | `#pragma unroll 1` on `n128` loop inside `gemm_wmma_q6k_lmhead_argmax_kernel` | 2026-12-28 | VGPR exploded **`158 → 230`**, `lm_head_q6k+red` regressed **`2.137 → 2.407 ms` (`+270 µs/r`)** on 1-GPU and **`2.078 → 2.281 ms`** on 2-GPU | Runtime `n128` prevented constant folding of `(n128 == 0)` scale selection and address offsets; keeping `#pragma unroll` + `__builtin_amdgcn_sched_barrier(0)` dropped VGPR to **`115`** (`2.123 ms` / `2.025 ms`) | **REJECTED / REVERTED** | Keep `#pragma unroll` + `sched_barrier(0)` (`VGPR=115`, `0 B` scratch) |
| **`gfx1101` LM-Head** | `NT_STAGGER` on `gemm_wmma_q6k_lmhead_argmax_kernel<2>` (`M=1` AR, 64 threads) | 2026-12-28 | `1-GPU IQ3_S` `M=1` AR regressed **`1,795.3 → 1,800.9 ms` (`+0.089 ms/tok`)** | `BN_WAVES=2` (`64t`) loses minor L2/prefetch regularity on 1-row `X` compared to `BN_WAVES=4` (`M=16` Verify16 where `NT_STAGGER + 8 KiB LDS` wins `-42 to -104 µs/r`) | **REJECTED / REVERTED** | Keep `kNtStagger = (BN_WAVES == 4)` |
| **2-GPU `Q4_K_M`** | Unconditional `502 MiB` `head_screen` reservation in `HeteroSplitPlan` when it pushes extra FFN blocks onto RTX 3060 | 2026-12-28 | Pushing `k=22→26` / `k=24→27` to reserve `502 MiB` `head_screen` regressed Verify16 **`35.31 → 36.20 ms/r` (`+0.89 ms/r`)** and PF512 8K **`480.2 → 521.3 ms/tile` (`10K: 905.4 → 848.9 tok/s`, `-6.7%`)** | `+3–4` extra NV FFN blocks add `+1.7–4.3 ms/r` (V16) and `+41 ms/tile` (PF512) in `hetero_wait_nv`, far outweighing `head_screen`'s `-0.77 ms/r` V16 gain (and `0 ms` PF gain) | **SUPERSEDED** | Replaced by Lean-4-proved `compute_hetero_split_with_optional_head_screen` (admits `head_screen` iff `kHs ≤ kNo`) |
| **2-GPU PCIe** | BIOS `PCIEX16_2` set to **Gen4 x4** (chipset slot + riser/card) | 2026-12-26 | `+2,063` PCIe replays in 200 KB DMA (`Replays Since Reset`), H2D stalled to `0.02–0.13 GB/s` | Signal integrity / replay storm on B650 chipset `PCIEX16_2` at 16 GT/s; Gen3 x4 holds **`+0` replays** & `3.19/3.38 GB/s` | **REJECTED / HARDWARE LIMIT** | Never re-enable Gen4 on `PCIEX16_2` without hardware replacement |
| **2-GPU DMA** | `cudaHostRegister(posix_memalign, cudaHostRegisterMapped)` GPU zero-copy writes on RTX 3060 | 2026-12-26 | Triggered `nvidia.ko` kernel hung task / GPU reset (`100°C / 0 MHz` sensor dropout) | Direct mapped PCIe zero-copy writes from Ampere SMs over B650 chipset Gen3 x4 | **FORBIDDEN / REMOVED** | Always use `cudaHostAlloc(..., cudaHostAllocDefault)` + `cudaMemcpyAsync` |
| **2-GPU Prefill** | Serial 1-stream `F16_F32` (`MT=2`, 8× `M=64` chunks, `20.45 MB/layer` PCIe) | 2026-12-26 | 2K prefill regressed **`779.6 → 556.3 tok/s` (`-21.9%`)** (`11.96 ms/l` NV vs `6.18 ms/l` AMD) | Unpipelined FP16 H2D + FP32 D2H (`6 B/elem`) stalled RX 7800 XT by `295–450 ms` | **SUPERSEDED** | Replaced by 3-stream double-buffered `I8RM_F16` + `MT=4` (`+18.8%` 2K / `+19.6%` 8K) |
| **2-GPU `sm_86`** | `Q4_K`/`Q5_K` INT8 Tensor Core MMA (`mma.m16n8k32.s8`) on RTX 3060 | 2026-12-27 | Passed 12/12 parity (`cos=0.99997..0.99999`) & `Q6_K down` `-22%` (`0.358→0.279 ms @ M=64`), **but** E2E `Q4_K_M Verify16 k=22` regressed **`36.59 → 41.80 ms/r` (`+5.21 ms/r`)** and 2K prefill **`807.5 → 772.6 tok/s`** | Per-32 affine post-processing (`acc += ds*dx*r - dm*xsum` inside `for mt`) + register pressure (`192–205` regs or `48 B` stack) | **REJECTED / REVERTED** | Reopen only for `Q6_K`-only symmetric INT8 MMA (no `dm*xsum` affine term) without affecting `Q4_K`/`Q5_K` FP16 MMA |
| **2-GPU `sm_86`** | `BK=128` (`16 KiB` smem) + `__hfma2` FP16 MMA on RTX 3060 | 2026-12-27 | `M=64` neutral/regressed (`blk.36 0.932→0.957 ms`, `blk.3 1.003→1.020 ms`), `cos 0.99999985→0.99999941` | Doubled `__syncthreads()`, raised `MT=4` regs (`126→156–159`); `BK=256 MT=4` already hits ~83% (`19.8/~24 TFLOPS`) of GA106 FP16->FP32 Tensor Core roof | **REJECTED / REVERTED** | Keep `BK=256 MT=4` with 100 KiB SMEM carveout |
| **`gfx1101` `Q4_K`** | `is_hi ? b_oth : b_own` ternary K-order swap in `gemm_wmma_q4k_fused_gu_silu_kernel` & `gemm_wmma_q4k_qkv_m16_kernel` | 2026-12-27 | Verify16 `ffn_gu_q4k_fused` regressed **`11.50 → 12.82 ms/r` (`+1.32 ms/r`)**, `qkv` **`4.70 → 4.91 ms/r`**, Draft `ffn_gu_q4k` **`1.54 → 1.71 ms/r`** | `256× v_cndmask_b32_e64` per `kb` + crossed `128` VGPR occupancy cliff (`127 → 130` VGPRs); 0-`cndmask` path already passes **`GOLD` KLD (`0.000400`)** | **REJECTED / REVERTED** | Reopen only with zero-`v_cndmask` (`<= 127` VGPR) K-order swap |
| **DFlash-2 Q8_0** | `Muse-Glimmer-30B-DFlash2-Q8_0.gguf` (on-disk v1.0 drafter) paired with `Muse-Glimmer-1.5-30B` target | 2026-12-27 | Full 49-tensor Q8_0 support works (`Loaded 2902.43 MiB`), **but** `avg_accept = 1.016` on v1.5 target | Metadata confirms `base_model='Muse Glimmer 30B'`, `dflash.context_length=131072`, weight cosine `-0.07..+0.07` vs v1.5 (`[WARN] [DF2 BASE-MODEL MISMATCH]` now emitted automatically) | **INVALID PAIR (v1.0 ≠ v1.5)** | Reopen when a genuine `Muse-Glimmer-1.5-30B` Q8_0 drafter checkpoint is available |

---

## 2026-12-25 — Tree16 draft regressions

[Linux-ROCm10.2-headless] OS-specific to this runner and GGUF pair. [Evidence and replay](bench-results/kfd-history-vocabulary-20261225/README.md).

- **Regression** Including the synthetic BOS in prompt evidence raised raw CSV verification from 12 to 15 rounds. Fixed decode fell from 132.652 to 128.656 tok/s. [Replay patch](bench-results/kfd-history-vocabulary-20261225/include-bos.patch). Reopen if special tokens can be represented without evicting useful rows.
- **Neutral** A fixed 40,960-row budget gave the same round counts as 49,152. Try adaptive coverage only with measured candidate recall on held-out prompts.
- **Regression** Partitioning only committed KV before adding tree nodes gave maximum KL 0.0265502 against the concurrent reference on a long quotation. Changing the number of accepted tokens moved keys between partial softmax reductions. Reopen only with partition invariance or a proven numerical bound.

## 2026-12-25 — Packed affine and GPU history

[Measurements and replay](bench-results/kfd-affine-history-20261225/README.md). INT8 peaked at KL 0.0104802 and changed two argmax rows. Down with draft reached 0.0074542. Reopen with improved scaling and clear gains over exact. Stronger history weighting recovered short quotes but cost an edit round. Reopen with better confidence estimates.

## KFD eight-wave tree attention (2026-12-24)

Eight waves on the committed FP16 prefix passed all 14 text hashes but the inventory calculation peaked at KL 0.00782753. Separate compiled entry points reproduced the same drift. Four waves with short-prompt gating peaked at 0.00349090 across the same forced inputs. Reopen eight waves with a different accumulation/merge strategy and new unseen continuations. Unconditional four-wave dispatch also changed two short chats. [Evidence](bench-results/kfd-split-attention-20261224/README.md)

## KFD global KV accuracy (2026-12-24; superseded at `ctx <= 458,752` by `RotG4:k5v4` on 2026-12-25)

Early 2-bit eviction plus the changed global attention path exceeded KL 0.006. Peak 0.166570 on forced rows at 2182 prompt tokens, despite identical decoded text. Keep the raw 2-bit path experimental (`ctx > 458,752`); `RotG4:k5v4` (`2026-12-25`) passed `replay.py --force-cold` with `max_kl = 0.001684` (1 eviction) and `0.003855` (2 evictions, `<= 0.006`). [Evidence](bench-results/kfd-kv-budget-20261224/README.md)

## 2026-12-25 — Track 1 / Track 2A / Track 2B / Head-Screen Rejected Experiments (`gfx1101` Headless `15,872 MiB`)

| Track | Experiment / Variant | Date | Measured Regression / KL | Root Cause | Status | Reopen Condition |
|---|---|---|---|---|---|---|
| **Track 1** | `use_bn128 = (N >= 16384 && rows >= 128u)` (`128t` on `N=4096/6656` at `rows=512`) | 2026-12-25 | `ffn_down_iq3s` regressed **`+47.3%`** | Halved N-tiles / wave starvation on medium `N` | **REJECTED / REVERTED** | Keep `BN=128` gated to wide `N >= 16384` |
| **Track 1** | `gemm_wmma_iq3_pair_pf128_kernel` (128-row fused `Q+Gate`) | 2026-12-25 | `qkv_proj` regressed **`+6.3 ms`** | Register/LDS pressure on `Q=4096` fused pair at 128 rows | **REJECTED / REVERTED** | Keep 64-row/separate wide tiles for QKV |
| **Track 1** | `Q4_K`/`Q5_K` PF128 with `BK=128` (`32 KiB` LDS) | 2026-12-25 | Regressed **`+1.0 ms`** vs `BK=64` (`16 KiB` LDS) | 32 KiB LDS halved CU occupancy vs native `j64` `BK=64` | **REJECTED / REVERTED** | Keep `BK=64` matching native `j64` super-block |
| **Track 1** | `iq3s_i8_decode_fragment_fast` inline asm in `glimmer_wmma_iq3s_i8_kernel` | 2026-12-25 | Regressed **`+0.34 ms`** | Inline asm blocked LLVM dual-issue / instruction scheduling | **REJECTED / REVERTED** | Let LLVM schedule full-rate C++ SWAR intrinsics |
| **Track 2A** | Draft Direct-A / 1-wave / 2-wave (`df2_gemm_wmma_q4k_fused_gu_silu_m16_direct_a_kernel`, `gemm_wmma_bf16_m16_1wave_kernel`, `k_q4k_qkv2`) | 2026-12-25 | All regressed Draft round time | Lost 4-wave `s_X` LDS reuse / occupancy balance | **REJECTED / REVERTED** | Keep 4-wave 128t `s_X` LDS + Split-K=4 |
| **Track 2A** | Draft `dequant_q4k_16_u4_h2` / `DB_H2` on `Q4_K` | 2026-12-25 | Collapsed `avg_accept` **`5.08 → 1.63`** | FP16 scale/min rounding corrupted Q4_K draft logits | **REJECTED / REVERTED** | Keep FP32 `ds`/`dm` in Q4_K dequant |
| **Track 2B** | Full Per-64 `v_mad_i32_i24` on IQ3 M=16 Verify (`41.73 → 40.14 ms/r`) | 2026-12-25 | Full-vocab forced probe **`max_kl = 0.016147 > 0.006`** (cases 2/4/6/8: `0.0076/0.0090/0.0120/0.0161`), `r0` accept `6.10 → 2.61` (`131.09 → 56.56 tok/s`) | RMSNorm outlier spikes inside one 32-elem half crush precision of adjacent 32-elem half | **REJECTED / REVERTED** | Reopen only with explicit outlier-channel split/protection + full-vocab `max_kl <= 0.006` |
| **Track 2B** | Exact Per-32 + `__mul24` + hoisted `d_blk` (`acc_kb`) | 2026-12-25 | Verify16 regressed **`41.73 → 42.15 ms/r`** (`+0.42 ms/r`) | Extra VGPR pressure from hoisting `acc_kb` | **REJECTED / REVERTED** | Keep direct per-`ib32` `fmaf` without `acc_kb` |
| **Shelf #3** | Removing `s_X[16][256]` LDS + software prefetch from `lm_head_3bit_screen_m16_kernel` | 2026-12-25 | `lm_hs_screen3b` regressed **`1.389 → 1.655 ms`** (`+0.266 ms`) | Lost 8-wave `s_X` sharing & HBM prefetch latency hiding | **REJECTED / REVERTED** | Keep XOR `s_X[16][256]` + tile prefetch + per-128-K INT32 accumulation (`1.139 ms`) |

## 1. W12–W22 Rejected & Neutral Experiments (HIP / ROCm 10.2 Display `15,360 MiB`)

| Wave | Experiment / Switch | Commit / Base / Date | Measured Regression or Neutrality | Root Cause | Status | Reopen Condition |
|---|---|---|---|---|---|---|
| **W12** | `IQ3_S PF64` pre-converted FP16 grid LUT (`uint2 s_grid_h2[512]`, 4 KiB LDS) + 4-subblock `qs/sg` prefetch + half2 `db` mul + `unroll 1` + `sched_barrier(0)` | `219a506ea` era, 2026-12-23 | 3.78K prefill `6,541.2/6,562.3 -> 6,514.6/6,551.8 ms` (`+0.3-0.4%`, noise), ID `21752` identical | LUT/prefetch alone does not address `IQ3_S PF64` bottleneck (36.6% of prefill time) | **NEUTRAL / REVERTED** | Structural tile/bandwidth/FMA change (not LUT+prefetch alone) |
| **W13** | Unrestricted `STRATA_GLIMMER_IQ3S_PF128=1` on narrow projections | `219a506ea` base, 2026-12-23 | `M=512 N=256 K=6656`: `0.166 -> 0.297 ms`; `M=128 N=4096`: `0.215 -> 0.319 ms` | Extra K barriers and fewer workgroups hurt small projections | **REJECTED (unguarded)** | Keep guard `>= 64 N groups && >= 104 full CTAs`; split tails to PF64 |
| **W13** | `STRATA_GLIMMER_SWA_BULK_RING=1` parity vs old 2064-slot ring | `573686767`, 2026-12-23 | Early Needle mean KL `0.622062`, max KL `1.866185` (`> 0.006` gate) | Old 2064-slot ring overwrote up to 495 live KV positions at `M=512` | **REJECTED (vs buggy ref)** | Use unwrapped linear-cache control (`swa_layout_ = {max_ctx_, max_ctx_}`) |
| **W13** | Unconditional 8-token history lookup substitution | 2026-12-23 | Config prompt: `7 -> 9` rounds, `223.01 -> 179.18 tok/s` (`-19.7%`) | Two mispredictions under unconditional rule | **REJECTED** | Use `HybridDraftArbitrator` with online EV + agreement + mis-copy cooldown |
| **W13** | History substitution immediately after opening-prefix match | 2026-12-23 | TypeScript edit task: round 2 committed `7` vs `16`, `3 -> 4` rounds, `238.935 -> 190.885 tok/s` | Matching unchanged opening mispredicted edited status | **REJECTED** | Keep 1-round neural holdback / HybridMerge arbitration |
| **W14** | Initial padded `IQ3_XXS PF128` (`M=512 N=K=6656`) | `219a506ea` + PF128, 2026-12-23 | `SQ_WAIT_INST_LDS`: `262.1M -> 309.5M`; VGPR `224 -> 248`; `N=256` `0.17 -> 0.30 ms` | LDS bank conflicts and VGPR pressure offset fewer weight visits | **REJECTED** | Replaced by XOR-permuted `PF128` (`STRATA_GLIMMER_XXS_XOR=1`) |
| **W14** | `STRATA_GLIMMER_XXS_XOR=1` on narrow `N=256` projections | `c7b6aaf4`, 2026-12-23 | `2.4-6.0%` slower at `N=256` even with XOR PF64 | Insufficient N parallelism for XOR tile overhead | **REJECTED (`N < 4096`)** | Keep padded fallback for `N < 4096` |
| **W15** | 256-row `IQ3_S` prefill prototype | `201d4a53 -> 6e35c779`, 2026-12-23 | Lost up to `8.8%` on smaller projections | Reduced grid occupancy / wave starvation | **REJECTED** | Only revisit if both `M` and `N` saturate 60 CUs |
| **W15** | 8-wave fused `IQ3_XXS` gate/up (`XXS_GU_XOR` 8-wave) | `6e35c779`, 2026-12-23 | Slowed `7.2-8.0%` across all 4 fused shapes | Layout/register pressure at 8 waves for fused GU | **REJECTED / REMOVED** | Different activation/weight staging layout |
| **W15** | Forcing full unroll on padded `Q4_K`, or removing unroll throughout `XXS` | `6e35c779`, 2026-12-23 | Padded `Q4_K`: `~-10%`; unroll-removed `XXS`: up to `-30%` | Layout-sensitive ILP/VGPR trade-off | **REJECTED** | Keep compile-time per-layout unroll selection |
| **W15** | Reverting `XXS PF64` to 128 threads | `8e723101`, 2026-12-23 | `XXS PF64` sum `1,242.77 -> 1,303.24 ms` | Thread-count cap did not explain W14 delta | **REJECTED / REVERTED** | Re-profile with hardware counters on natural prompts |
| **W15** | Automatic direct-answer routing on 12-case short probe | `6e35c779`, 2026-12-23 | Reasoning `3/4 -> 2/4` | Direct-answer template hurts multi-step reasoning | **REJECTED (auto-route)** | Keep `--direct-answer` opt-in |
| **W16** | Pre-W16 target-only (`--dflash2 off`) unconfigured baseline (`23.37 tok/s`) | Pre-`9ba93a22`, 2026-12-23 | Silent fallback emitted wrong initial ID `10752` vs `21752` | Disabled GSQ launchers returned `false`, ignored by caller | **REJECTED / INVALID** | Never cite pre-W16 target-only `tok/s`; use W16+ Tile16 path |
| **W17** | Fixed-size `STRATA_SPEC_COMPACT_PROMPT=1` default-ON | `893b519f`, 2026-12-23 | RSS `6,468 -> 7,416 KiB` at 131K; decode ABBA neutral (`200.62 vs 200.58`) | Small table build saving (`< 1 ms`) dwarfed by decode | **NEUTRAL / OPT-IN** | Keep opt-in with start-small/expand-once (`5,500 KiB`) |
| **W19** | `STRATA_GLIMMER_VERIFY_BN2=1` (64-thread 2-wave/CTA on `N=6656`) | `ad4f4184c`+, 2026-12-23 | Verify `47.78 -> 49.20 ms/r` (`+1.42 ms/r`) | `2x` `s_X` staging overhead | **REJECTED / REVERTED** | Eliminate `s_X` duplication without hurting MLP |
| **W19** | `STRATA_GLIMMER_DF2_DRAFT_FUSE=1` (`Q4_K` M=16 Direct-A) | `ad4f4184c`+, 2026-12-23 | Verify `49.12 -> 51.05 ms/r` (`+1.93 ms/r`) | Direct-A loses LDS reuse on `Q4_K` verify | **REJECTED / REVERTED** | New `Q4_K` tile geometry or wave mapping |
| **W19** | `STRATA_GLIMMER_IQ3_I8_GRID_CONST=1` on `KLDQ-v4` | `ad4f4184c`+, 2026-12-23 | Verify `47.80 -> 48.60 ms/r` (`+0.80 ms/r`) | Constant-memory grid slower than LDS table on `gfx1101` | **REJECTED / REVERTED** | Hardware change or different grid indexing |
| **W19** | 1 KiB SWAR + `kUnroll=4` in mixed `iq3s_i8_fused_gu_silu<true>` | `ad4f4184c`+, 2026-12-23 | Kernel `5.743 -> 6.017 ms/r` (`+0.274 ms/r`) | Extra SWAR VALU overhead vs 16 KiB signed table | **REJECTED / REVERTED** | Reopen only if occupancy strictly requires `< 16 KiB` LDS |
| **W19** | `unroll 2` on mixed IQ3 fused gate/up (`STRATA_GLIMMER_MIXED_IQ3_GU=1`) | 2026-12-23 | Mixed GU `6.657 -> 7.180 ms/r` (`139 VGPR`) | Reduced memory-level parallelism vs `unroll 8` (`5.553 ms/r`) | **REJECTED** | Change to memory/instruction schedule |
| **W21A** | `IQ3_S`/`IQ3_XXS` `INT8` WMMA prefill at `M >= 64` | 2026-12-23 | Prefill `705.1 -> 401.7 tok/s` (`-43%`) | Per-`ib32` block scaling needs `8 x MT` `v_cvt_f32_i32 + fmaf` per `ib32` | **REJECTED** | Fused/amortized block scaling without per-`ib32` float convert |
| **W21B** | Fused FP16 WMMA `IQ3_S`/`XXS` Gate+Up+SiLU `PF64` | 2026-12-23 | Prefill `704.4 -> 666.4 tok/s` (`-5.4%`) | `PF128` (`Rows=128`) 2x weight reuse beats `PF64` fusion at `M >= 512` | **REJECTED** | Only if `PF128`-width fusion fits without spilling |
| **W22A** | `IQ3_XXS` 1 KiB SWAR LDS + `#pragma unroll 2` at `M=16` | 2026-12-23 | Verify `45.36 -> 52.88 ms/r`; 16 KiB signed grid beat 1 KiB SWAR by `-14%` | `#pragma unroll 2` crushes HBM load-hoisting MLP | **REJECTED** | Architecture with lower LDS cap or free sign-decode instructions |

---

## 2. Native KFD Wave A–D Rejected & Neutral Experiments (`gfx1101` Headless `15,872 MiB`)

| Wave | Experiment / Variant | Commit / Base / Date | Measured Regression / Neutrality / KL | Root Cause | Status | Reopen Condition |
|---|---|---|---|---|---|---|
| **Wave A** | `GRID_LDS=false` (disable LDS grid table) | `bcb4deb`/`84339da`, 2026-12-24 | Verify `49.6 -> 262.9 ms/r` (`5.3x` slower) | Uncached global grid lookups destroy latency hiding | **REJECTED / ROLLED BACK** | Never retry on `gfx1101` without on-chip LUT |
| **Wave A** | `#pragma unroll 2` on `iq3*_i8` | `bcb4deb`/`84339da`, 2026-12-24 | Verify `44.17 -> 51.30 ms/r` (`+16.1%`) | Destroys `ib32` memory ILP | **REJECTED / ROLLED BACK** | Only if register spills force lower unroll on a new kernel |
| **Wave A** | Compact `IQ3_XXS` FFN grid (`proj`, `248/268 B` scratch) | `3d30a8817` (`kfd-wave-ac-20261224`), 2026-12-24 | JP `verify16` `44.26/44.39 -> 45.06 ms/r` (`+0.66-0.79 ms/r`) | Flat-scratch spilling (`248/268 B`) + SWAR overhead | **REJECTED** | Zero-scratch (`0 B`) implementation |
| **Wave A** | Projection ping-pong double-buffer (`dual`) | `3d30a8817` (`kfd-wave-ac-20261224`), 2026-12-24 | JP `verify16` `44.26/44.39 -> 45.02 ms/r` (`+0.63-0.75 ms/r`) | Extra LDS/VGPR pressure outweighs barrier reduction | **REJECTED** | New tile layout reducing register/LDS pressure |
| **Wave A** | `IQ3_S` ping-pong double-buffer (`iqs`) | `3d30a8817` (`kfd-wave-ac-20261224`), 2026-12-24 | JP `verify16` `44.26/44.39 -> 44.72 ms/r` (`+0.33-0.46 ms/r`) | Double-buffer overhead exceeds saved syncs | **REJECTED** | Same as `dual` |
| **Wave C** | Row-dependent FP16 K order in tree verify (`pre_order`) | `3d30a8817` (`kfd-wave-ac-20261224`), 2026-12-24 | Peak KL `0.006079` over 253 aligned rows | Even/odd rows used different FP16 K accumulation order | **REJECTED** | Always enforce fixed low-then-high K order across row halves |
| **Wave C** | Primary-depth node reservation predictor (`kfd-depth-20261224`) | `3d30a8817`, 2026-12-24 | 4 fixed prompts (1024 tok): `104.14 -> 104.17 tok/s` (`+0.03%`), `190 -> 190` rounds | Heuristic did not eliminate any verification round | **NEUTRAL / REMOVED** | Base branching on actual first missed successor & measured EV |
| **Wave D** | `--prefill16` (WMMA M=16 prefill) as default | `3d30a8817` (`kfd-row-prefill-20261224`), 2026-12-24 | Case 4 (`binary search`) row 11 peak KL **`0.069357`** (`mean 0.007887`, 0/17 identical) | WMMA accumulation drift vs scalar M=1 in cached prefix | **REJECTED (default)** | Isolate layer-by-layer and pass `KL=0` / gate on all forced rows |
| **Wave D** | `pack16` (16 IQ3 rows/WG, scalar tail) | `kfd-row-prefill-20261224`, 2026-12-24 | 301-tok subset: `134.19 tok/s` vs `pack8` `139.27 tok/s` (`-3.6%`) | 16 accumulators cause register/occupancy pressure vs 8 | **REJECTED** | Retain `pack8` (`8` rows/WG) |
| **Wave D** | `rdna` (1-wave Q4_K MMVQ, PR #23528 port) | `kfd-row-prefill-20261224`, 2026-12-24 | 301-tok subset: `156.77` vs `156.85 tok/s` (`-0.05%`) | Q4_K share is small on `IQ3_S` MCKP target | **NEUTRAL / DEFERRED** | Reopen only for Q4_K-dominated models |
| **Wave D** | `finish` (terminal-row rotation to physical row 0) | `kfd-row-prefill-20261224`, 2026-12-24 | 301-tok subset: `156.27` vs `156.85 tok/s`; slower on all 3 + logit drift (`KL 0.000637`) | Rotation/inverse-mapping overhead > saved final-block work | **REJECTED** | Final block dominates prefill AND terminal row selected without reordering |

---

## 3. Cross-Wave Critical Traps (Always Enforce)

- `GPU_MAX_HW_QUEUES=1`: 16K prefill `-38.1%` — **MUST BE UNSET**.
- `GPU_MAX_HW_QUEUES=6`: Hang/instability risk (ROCm/TheRock #9306) — **FORBIDDEN**.
- `STRATA_L2_PF=2`: `KLD = 0.006608` (`const volatile` bypasses MALL) — **REJECTED**.
- `STRATA_GLIMMER_SWA_FLASH2` default-ON: leaves 52/60 CU idle on `M=16` (`+4.8 ms/r`) — keep default OFF + `M >= 128` guard.
- `STRATA_GLIMMER_IQ3_I8_PF64=1` (`M > 16`): `2,364 ms` vs FP16 `1,226 ms` — use INT8 for `M <= 16`, FP16 for `M > 16`.
- `z-lab/Muse-Glimmer-30B-DFlash2-Q4_K_M` on v1.5: `acc = 1.00` (built for v1.0) — keep `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (SHA-256 `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`).

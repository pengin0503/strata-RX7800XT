# RX 7800 XT (`gfx1101`) Rejected & Neutral Experiments — SSOT Do-Not-Repeat Ledger

**Branch:** `rx7800xt-opt` | **Base HEAD:** `59f494b45c4131ad78502c4d677f8feb3087335a` | **Updated:** 2026-12-24
**Scope:** Canonical do-not-repeat ledger shared by Codex and AGY covering **W12–W22** and **Wave A–D** (plus pre-W12 critical traps from `docs/RX7800XT_MEASURED_LEDGER.md`).
**Rule:** Do **not** re-enable, re-implement, or re-benchmark any entry below unless its **Reopen Condition** is explicitly met. Every figure traces to `docs/RX7800XT_MEASURED_LEDGER.md`, `docs/research/RX7800XT_RDNA3_PORTS_2026_12_24.md`, or `docs/bench-results/kfd-*/results.json`.

---

## KFD eight-wave tree attention (2026-12-24)

Eight waves on the committed FP16 prefix passed all 14 text hashes but the inventory calculation peaked at KL 0.00782753. Separate compiled entry points reproduced the same drift. Four waves with short-prompt gating peaked at 0.00349090 across the same forced inputs. Reopen eight waves with a different accumulation/merge strategy and new unseen continuations. Unconditional four-wave dispatch also changed two short chats. [Evidence](bench-results/kfd-split-attention-20261224/README.md)

## KFD global KV accuracy (2026-12-24)

Early 2-bit eviction plus the changed global attention path exceeded KL 0.006. Peak 0.166570 on forced rows at 2182 prompt tokens, despite identical decoded text. Keep this experimental. Reopen for measured improvements in attention parity, protected outlier channels or mixed precision. Compare zero, one and two evictions separately. [Evidence](bench-results/kfd-kv-budget-20261224/README.md)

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

# Swift R19: 9-Pillar Optimization Roadmap & Post-R18 Roofline Re-Analysis (RX 7800 XT)

**Date:** 2026-12-16  
**Target:** AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB GDDR6, 624 GB/s raw bandwidth, 60 CUs, Wave32, 64 MiB MALL, Ubuntu 24.04.5 LTS, ROCm 10.2) + Ryzen 7 9700X (Zen 5 AVX-512, 32 GiB DDR5)  
**Baseline Commit:** `54f00ff3` (R18)  
**Policy:**
- **Track A (Strict Exact, Default OFF opt-in):** `Delta-KLD = 0.0`, bit-exact or exact-argmax output parity, `0-SSD` unintended spill, matched `--expert-cache-slots` and `--decode-wall-receipt`, physical RX 7800 XT ABBA verification required before promotion.
- **Track B (Algorithm Co-Design Experimental, Separate Opt-in Arm):** Dynamic speculative depth (`T_adapt`), draft/KV adaptive compression, and non-exact shortlist/pruning trials isolated in dedicated opt-in arms with independent quality/Needle/KLD gates.

---

## 1. Post-R18 Roofline Re-Analysis (Pillar #6 & #7)

From R8 (`SWIFT_ROOFLINE_R8_2026_12_16.md`), the single-pass logical projection payload for Swift-Qwen4-35B-A3B (`IQ3_XXS` + BF16 HC + Q8_0 PLE) on T=1 decode is **2,540,904,448 B/token**. At RX 7800 XT's nominal **624 GB/s** raw GDDR6 bandwidth, the 260 tok/s plain-T1 goal allows at most **2,400,000,000 B/token** (before KV, activations, state, cache-line padding, and launch gaps).

After R10–R18's exact Q8_0 HC Up/Down compact replay (`-317.03 MB/token` logical HC weight reduction), the remaining logical projection budget is **2,223,874,048 B/token**:

| Rank | Projection Family | Logical Bytes / T1 Token | Share of Post-HC Total | Status after R18 | R19+ Primary Lever |
|---:|---|---:|---:|---|---|
| **1** | **GDN (30 layers)** | **641,138,688 B** (611.4 MiB) | **28.8%** | Prefill LDS/decay/RMS/conv-norm work removed (R16–R18); Decode weight stream unchanged | Compact exact/near-exact GDN decode weight representation + fused recurrent-step state residency + Prefill/Decode layout split |
| **2** | **Target Output Head + Final HC** | **425,566,208 B** (405.9 MiB) | **19.1%** | R10 `q6-head-reduce` cut 1.86 MB logit roundtrip; 417.18 MB Q6_K weight stream unchanged | **Track A:** Exact Cauchy-Schwarz block-norm branch-and-bound pruning (`ExactBlockNormHeadPruner`, `Delta-KLD = 0.0` for greedy) / **Track B:** Speculative draft-shortlist + exact fallback |
| **3** | **Routed MoE (40L × top-8)** | **378,404,864 B** (360.9 MiB) | **17.0%** | R17/R18 removed Prefill metadata/copy overhead; T3 unique expert traffic scales as `32R[1-(31/32)^T]` | Cross-row expert deduplication (`CrossRowExpertDedupPlanner`), MALL-aware expert grouping, async DMA overlap with GDN/QSA |
| 4 | HC Attention + FFN (exact Q8) | 359,301,120 B (342.7 MiB) | 16.2% | R10/R18 compact Q8 Up + Down mirrors implemented (opt-in) | Physical A/B screen to validate VGPR/occupancy tradeoff on gfx1101 |
| 5 | QSA (10 layers) | 201,719,808 B (192.4 MiB) | 9.1% | R17/R18 identity pages, RoPE share, merge owner, index tail | Long-context 32K+ KV traffic reduction + staged INT8 residency |
| 6 | Shared Experts | 133,857,280 B (127.7 MiB) | 6.0% | Fused Q8 SwiGLU implemented | Fuse with routed MoE combine boundary to eliminate activation roundtrip |
| 7 | Router + PLE Projections | 83,886,080 B (80.0 MiB) | 3.8% | R8 `ple-q8-groups` deduplicates Prefill PLE H2D (`-32%` in replay) | Keep pinned/MALL-friendly; zero extra launch boundaries |
| **Total** | **Post-HC Logical Projection** | **2,223,874,048 B** | **100.0%** | **Still needs 578.2 GB/s @ 260 T1** | **Target: < 1,600 MB/token effective GDDR read via data reduction + cross-row reuse** |

### Why Speculative Decode Cost-per-Committed-Token Dominates T3+
With common weights `C_post_hc = 1,845,469,184 B` and single-row routed experts `R = 378,404,864 B`, the expected distinct projection bytes per speculative window of width `T` under independent uniform top-8 routing is:
```
B(T) = C_post_hc + 32 * R * (1 - (31/32)^T)
```
Under geometric token acceptance probability `alpha`, expected committed tokens per window is `E[commits(T, alpha)] = (1 - alpha^T) / (1 - alpha)`.
Therefore, **effective GDDR bytes per committed token** is `B(T) / E[commits(T, alpha)]`:
- At low acceptance (`alpha = 0.35`, hard novel code/reasoning): `T=3` wastes routed expert bandwidth and draft compute; `T=1` or `T=2` minimizes bytes/commit.
- At moderate acceptance (`alpha = 0.65`, typical JA/code): `T=3` or `T=4` cuts common-weight `C` amortization by ~2.0–2.4×.
- At high acceptance (`alpha = 0.85+`, repetitive edits/boilerplate/templates): `T=4..6` cuts effective bytes/commit below `900 MB/commit`, breaking the GDDR ceiling toward 600–1,000 tok/s.

---

## 2. Mapping All 9 Optimization Pillars (R18 Completed → R19+ Action Plan)

| # | Pillar | What R8–R18 Built | R19+ Concrete Action & Artifacts |
|---|---|---|---|
| **1** | **Memory & Data Movement** | Compact HC Up (`-146 MiB` VRAM, `-316 MiB` vs mirror), PLE Q8 group interning, zero-copy prompt prefix wire | Unified byte budget (`tools/rx7800xt_r19_roofline_triage.py`), `CrossRowExpertDedupPlanner` for T≥2 MoE windows, eliminate redundant GDN/Head DRAM passes |
| **2** | **Kernel Fusion & Async** | `gdn-direct-out`, `moe-group-copy-pair`, `mtp-fuse-qkv`, `qsa-index-tail`, `fetch-rebase` | Fuse only when launch/barrier/DRAM traffic strictly drops without VGPR spill; overlap cold MoE H2D with GDN/QSA compute on dedicated HIP copy stream |
| **3** | **Prefill / Decode Separation** | Compact HC Up (Q8 resident for Decode, 4 MiB scoped BF16 view for Prefill) | Extend representation-lifetime separation to **GDN** (compact decode reader vs WMMA-friendly scoped prefill tile) and **Target Head** (full Q6_K only when logits/sampling needed; norm-pruned exact greedy for T1/T3) |
| **4** | **Algorithm Co-Design** | `mtp-tail-relay`, `mtp-id-only`, `mtp-unused-prob` | **Track A:** `ExactBlockNormHeadPruner` (exact Cauchy-Schwarz greedy pruning, `Delta-KLD = 0.0`). **Track B (separate opt-in):** `RooflineAdaptiveSpecController` (online EWMA `alpha` → optimal `T ∈ {1,2,3,4,6}` minimizing `B(T)/E[commits]`) |
| **5** | **Fast Measurement & Verification Loop** | `--decode-wall-receipt`, `STRATA_ROUTE_STATS=1:layers`, early pruning in `swift_structural_search.py` | `tools/RUN-R19-FAST-SCREEN-LINUX.sh` + `tools/rx7800xt_r19_roofline_triage.py`: 1-command host-parity + Roofline audit + fast 2-stage ABBA screening |
| **6** | **Stop Micro-Tuning & Roofline Re-Analysis** | R8 Roofline stopped VGPR/knob sweeps | Automated Roofline gap inversion in `rx7800xt_r19_roofline_triage.py` enforcing byte-budget gates before any kernel work |
| **7** | **Shift from Compute Speedup to Data Volume / Access Count Reduction** | HC Q8 exact replay, Q6_K logit reduction, causal upper-P zero skip | Target top-3 remaining byte consumers: **GDN (641 MB)**, **Target Head (425 MB)**, **Routed MoE (378 MB)** — measure every candidate in **MB/committed-token saved** |
| **8** | **Execution Granularity & Pipeline Redesign (Breaking Boundaries)** | `mtp-round-chain` (2 graphs → 1), `pf-draft-hc-view`, `idwirecap1` | Collapse multi-row MoE gather/rebase/dispatch boundaries via `CrossRowExpertDedupPlanner` + fuse Shared Expert & Routed MoE residual accumulation |
| **9** | **Automated Search & Data-Driven Approach** | `swift_structural_search.py` (4 contrasts, fixed order) | Expand to **all R8–R18 + R19 opt-in arms** using UCB1 + Roofline-prioritized triage (`rx7800xt_r19_roofline_triage.py`) with strict ABBA early-rejection and zero promotion without physical receipts |

---

## 3. R19 Deliverables Added in This Commit

1. **`docs/research/SWIFT_R19_NINE_PILLAR_ROADMAP_2026_12_16.md`** — This post-R18 Roofline & 9-pillar execution plan.
2. **`tools/rx7800xt_r19_roofline_triage.py`** — Zero-dependency Python Roofline analyzer, adaptive-`T` crossover calculator, norm-pruning ROI estimator, and UCB1/ABBA multi-arm screening planner for all R8–R19 opt-in arms.
3. **`tools/test_rx7800xt_r19_roofline_triage.py`** — Hardware-free unit tests validating all Roofline math, adaptive-`T` optimality, and triage scheduling invariants.
4. **`engine/include/strata/spec/r19_adaptive_depth_and_head_bound.hpp`** — Self-contained C++20 header implementing:
   - `ExactBlockNormHeadPruner` (Track A, `Delta-KLD = 0.0` Cauchy-Schwarz block-norm pruning for the 248,320-row Target Head)
   - `RooflineAdaptiveSpecController` (Track B opt-in, Roofline-optimal dynamic `T ∈ {1,2,3,4,6}` selector)
   - `CrossRowExpertDedupPlanner` (Track A, exact cross-row MoE expert deduplication & async DMA batching planner)
5. **`engine/tests/r19_nine_pillar_primitives_test.cpp`** — Standalone C++20 verification suite proving exact greedy argmax parity (`0` mismatches across adversarial/random distributions), adaptive-`T` Roofline monotonicity, and cross-row MoE deduplication correctness.
6. **`tools/RUN-R19-FAST-SCREEN-LINUX.sh`** — One-command Ubuntu 24.04.5 + ROCm 10.2 fast verification & screening entry point.

---

## 4. Next Physical Verification Steps on RX 7800 XT (Ubuntu 24.04.5 / ROCm 10.2)

```bash
# 1. Run hardware-free R19 self-tests + Roofline triage plan (< 5 seconds)
bash tools/RUN-R19-FAST-SCREEN-LINUX.sh --dry-run

# 2. Generate prioritized R8–R18 opt-in screening commands for your physical assets
python3 tools/rx7800xt_r19_roofline_triage.py --mode plan --max-arms 8 --out r19_triage_plan.json
```

**Hard Rule:** No arm is promoted to default-ON from modeled byte counts, CPU replays, or compiler output. Promotion requires matched `--expert-cache-slots`, `--decode-wall-receipt`, exact output IDs (Track A) or passed quality/Needle/KLD gates (Track B), `0-SSD` unintended spill, and sustained stability.

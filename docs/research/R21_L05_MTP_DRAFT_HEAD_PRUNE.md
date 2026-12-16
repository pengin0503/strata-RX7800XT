# R21 Lane 05: Exact MTP Draft Head Pruning & KV-Catchup Delta Elision

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, 60 CUs, Wave32, 64 MiB MALL, ROCm 10.2)
- **Date**: 2026-12-16
- **Track / Pillars**: Track A Exact (`Delta-KLD = 0.0`), Pillars #4 (Memory-Bandwidth Reduction) & #7 (Speculative Overhead Elimination)
- **Deliverables**:
  - `engine/include/strata/spec/r21_mtp_draft_head_prune.hpp`
  - `engine/tests/r21_mtp_draft_head_prune_test.cpp`

## 1. Problem Statement

On the 95,324-ID JA+Code MTP draft vocabulary (Q6_K), each MTP draft head projection streams **160.14 MB** of weights from VRAM. In a $T=3$ speculative round (2 draft steps), the draft head alone consumes **320.29 MB/round** (~0.51 ms/round at 624 GB/s peak, often 0.7–1.1 ms/round at realistic GEMV bandwidth), even though greedy drafting only requires the single argmax token ID.

Second, after target verification, naive MTP KV-catchup rewrites the root/step-0 row (already computed from the verified target hidden state) and launches a KV-catchup kernel even on zero-accept rounds (`accepted_count == 0`).

## 2. Design & Exactness Guarantees (`Delta-KLD = 0.0`)

### 2.1 `MtpDraftHeadExactPruner` (2-Level Cauchy-Schwarz + Warm-Start)
- **2-Level Norm Hierarchy (`V = 95,324`)**:
  - Level 2 (Superblocks of 1,024 rows): $\lceil 95324 / 1024 \rceil = 94$ `float` max L2 norms (`376 B`).
  - Level 1 (Blocks of 256 rows): $\lceil 95324 / 256 \rceil = 373$ `float` max L2 norms (`1,492 B`).
  - **Total metadata footprint**: **1,868 bytes** (permanently resident in L0/L1 cache).
- **Suffix + Bigram Warm-Start Seeding**: Evaluates up to `max_warmstart_seeds` (default 16) suffix-match and online bigram candidates first to establish a tight lower bound `best_val` before scanning blocks.
- **Exact Pruning Inequality**:
  $$\text{upper}(M, \|h\|_2) = M \cdot \|h\|_2 \cdot (1 + \epsilon_{\text{rel}}) + \epsilon_{\text{abs}} < \text{best\_val}$$
  - Strict `<` with positive slack ($\epsilon_{\text{rel}} = 10^{-5}$, $\epsilon_{\text{abs}} = 10^{-6}$) preserves lowest-ID tie-breaking and absorbs FP32 accumulation rounding.
  - All-negative logit distributions (`best_val < 0 <= upper`) and non-finite `||h||_2` never prune, guaranteeing **0 argmax drift**.

### 2.2 `MtpKvCatchupDeltaPlanner` (Dirty-Row Tracking)
- Tracks `clean_kv_len` (rows written with verified target hidden states) separately from `draft_kv_len` (speculative rows).
- Draft step 0 uses the verified target hidden state $\implies$ row `round_base_pos` is immediately clean (`clean_kv_len = round_base_pos + 1`).
- After target verification with `accepted_count` $\in [0, T-1]$:
  - **Dirty rows written**: `[round_base_pos + 1, round_base_pos + 1 + accepted_count)` (`accepted_count` rows).
  - **Zero-accept round (`accepted_count == 0`)**: `catchup_row_count = 0`, `skip_catchup_kernel = true` (eliminates 100% of catchup kernel launch + KV writes).
  - Clean prefix rows `[0, round_base_pos]` are never rewritten; rejected speculative rows beyond `new_clean_kv_len` are truncated.

### 2.3 Hard Invariants
- Both `MtpDraftHeadPruneConfig` and `MtpKvCatchupConfig` are **default-OFF** (`enabled = false`).
- All public structs are `alignas(16)`.
- **Zero** `std::getenv` / `getenv` / `atoi` calls and **zero** unchecked DPP flags.

## 3. Projected Per-Round Memory-Bandwidth Savings ($T = 3$)

| Block Skip Rate | Draft Head Read / Step | Draft Head Read / $T=3$ Round | Saved / Step | Saved / $T=3$ Round |
| :--- | ---: | ---: | ---: | ---: |
| 0% (Baseline) | 160.14 MB | 320.29 MB | 0.00 MB | 0.00 MB |
| 40% (Moderate) | 96.08 MB | 192.17 MB | 64.06 MB | 128.12 MB |
| 60% (Typical Peaked) | 64.06 MB | 128.12 MB | 96.08 MB | 192.17 MB |
| 75% (Norm-Sorted JA+Code) | 40.04 MB | 80.07 MB | 120.11 MB | 240.22 MB |

In addition, `MtpKvCatchupDeltaPlanner` eliminates 1 redundant KV row write per round (every accepted count `0..T-1`) and eliminates the entire catchup kernel dispatch on 100% of zero-accept rounds.

## 4. Physical RX 7800 XT (`gfx1101`) A/B Promotion Gate

Both features remain **default-OFF** until physical paired A/B testing on Ubuntu 24.04.5 LTS + ROCm 10.2 passes all criteria:
1. **Exactness**: `Delta-KLD = 0.0`, 0 greedy draft token ID mismatches across >= 1,000 JA+Code decode steps vs default-OFF baseline.
2. **VRAM & Spill**: `0-SSD` unintended spill, `STRATA_HIP_SAFE_CAP_MIB=15872` respected, metadata overhead <= 2 KiB.
3. **Audit**: `audit_shared_align.py` reports `P0=0 P1=0 P2=0`; zero env-read or DPP `bound_ctrl=false` hazards.
4. **Throughput**: Paired A/B shows >= +3% end-to-end decode tok/s improvement (or >= 40% draft-head kernel time reduction) with p95 regression <= 0% across prompt lengths 512 / 4096 / 16384.

# R22 Lane 01: Multi-Token Weight-Stationary Target Output Head Batch Fusion & Wave32 Online Log-Sum-Exp / Greedy-Verify Early-Exit

- **Repository**: `pengin0503/strata-RX7800XT`
- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GiB GDDR6, 624 GB/s raw / 540 GB/s empirical)
- **Track**: Track A (Mathematically Exact, `Delta-KLD = 0.0`, Default-OFF opt-in)
- **Opt-In Flag**: `STRATA_R22_TARGET_HEAD_BATCH_FUSE=0` (default OFF)
- **Date**: 2026-12-16

## 1. Problem Statement & Bottleneck Analysis

During speculative draft verification ($T \in [1, 6]$ draft tokens per round) on the target output head ($V = 95{,}324$, $K = 2{,}048$, Q6\_K row width $1{,}680\text{ B}$):

1. **MALL Thrashing on Unfused Per-Token Streaming**:
   - The full target output head occupies $95{,}324 \times 1{,}680 = 160{,}144{,}320\text{ B}$ ($\approx 152.73\text{ MiB}$), which exceeds the RX 7800 XT's $64\text{ MiB}$ Infinity Cache (MALL) by $2.39\times$.
   - Streaming surviving weight rows separately per draft token forces $T$ cold GDDR6 passes—up to $960{,}865{,}920\text{ B}$ ($\approx 916.35\text{ MiB}$) at $T = 6$, consuming $\approx 1.78\text{ ms}$/round at $540\text{ GB/s}$ empirical GDDR6 bandwidth.
2. **Full-Vocab FP32 Logit DRAM Writeback**:
   - Materializing FP32 logits writes $95{,}324 \times 4 \times T$ bytes to GDDR6 ($381{,}296\text{ B}$ at $T=1$ up to $2{,}287{,}776\text{ B}$ at $T=6$), and a subsequent two-pass softmax/argmax kernel reads that buffer back twice ($3\times V \cdot 4 \cdot T$ total logit DRAM traffic).

## 2. Fused Kernel Architecture (`r22_target_head_batch_fusion.hpp`)

### 2.1 Weight-Stationary Micro-Batch GEMV ($M = T \le 6$)
- Each surviving output head weight row $w_v$ is loaded **once** into VGPRs and immediately multiplied against all active draft hidden vectors $h_0, \dots, h_{T-1}$ in registers.
- Eliminates $(T-1)/T$ of weight DRAM traffic even in full-vocab mode (up to **83.33%** at $T=6$).

### 2.2 Exact Branch-and-Bound Early Exit (`GreedyVerifyEarlyExit`)
- Builds a compact $4{,}852\text{ B}$ norm index (`373` blocks of 256 rows, `94` superblocks of 1,024 rows, descending-norm visitation order `sorted_block_order`, and monotonic `suffix_max_norms`), resident in L0/L1/MALL.
- Deduplicates and evaluates draft warm-start token rows first in a single weight-stationary pass to establish tight exact lower bounds `running_best[t]`.
- At each block step $s$, computes conservative upward-rounded Cauchy-Schwarz upper bounds:
  $$U^{\text{rem}}_{t, s} = \text{nextafter}\!\left(1.0005 \cdot \|h_t\|_2^{\uparrow} \cdot \text{suffix\_max\_norms}[s] + 10^{-5}\right)$$
  Whenever `running_best[t].score > U_rem(t, s)`, token $t$ permanently exits (`active_mask &= ~(1u << t)`). Once `active_mask == 0`, the entire batch exits early without loading remaining blocks.
- Any non-finite hidden norm or dot product triggers a sticky `nonfinite_guard` and falls back cleanly to an exact unpruned weight-stationary scan.

### 2.3 Wave32 Online Log-Sum-Exp & Zero Logit DRAM Writeback (`OnlineLseFullVocab`)
- Each Wave32 lane accumulates an online FP64 `(max_val, sum_exp)` state alongside a 16-byte-aligned `Wave32ScoreIdGuard` (`score`, `token_id`, `nonfinite_guard`) for every token $t \in [0, T-1]$, capturing `draft_logit[t]` on the fly.
- A deterministic 5-stage binary tree reduction (`stride = 16, 8, 4, 2, 1`) in `alignas(16)` LDS (`Wave32BatchHeadLdsStaging`, $6{,}144\text{ B}$ / Wave32 = 9.375% of 64 KiB CU LDS) merges all 32 lanes with zero unsafe DPP bound-control reductions and **zero** global logit buffer writeback.

## 3. Hard Invariant Compliance

| Invariant | Status | Enforcement |
| :--- | :--- | :--- |
| Zero static-cached `std::getenv` | Verified | `read_target_head_batch_fuse_env()` queries live `std::getenv` on every call |
| Zero raw `atoi(getenv)` | Verified | Explicit case-insensitive token parser (`1`, `true`, `on`, `yes`) |
| Zero unsafe DPP `bound_ctrl` | Verified | Explicit 5-stage `alignas(16)` Wave32 LDS tree reduction |
| `alignas(16)` on all LDS structs | Verified | `Wave32ScoreIdGuard` (16 B), `Wave32OnlineLseLaneState` (32 B), `Wave32BatchHeadLdsStaging` (6,144 B) |
| Default-OFF opt-in flag | Verified | `STRATA_R22_TARGET_HEAD_BATCH_FUSE=0`, `TargetHeadBatchFuseConfig::enabled = false` |
| Bit-exact argmax & `Delta-KLD = 0.0` | Verified | Tested across $T \in \{1, 3, 4, 6\}$, tie-breaking, and NaN/Inf fallback |

## 4. Verified Host Test Metrics ($V = 95{,}324$, Q6\_K $K = 2{,}048$)

Compiled and executed with:
```bash
g++ -std=c++20 -O2 -Wall -Wextra \
  -Iartifacts/r22_swarm/lane_01/engine/include \
  artifacts/r22_swarm/lane_01/engine/tests/r22_target_head_batch_fusion_test.cpp \
  -o /tmp/r22_l01_test && /tmp/r22_l01_test
```

| Batch $T$ | Mode | Argmax Mismatches | Max Logit Err | Max LSE FP64 Err | FP32 $\Delta$-KLD | Blocks Loaded | Weight Bytes Saved | Logit WB Eliminated | Total Bytes Saved / Round | Est. Saved @ 540 GB/s |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `OnlineLseFullVocab` | 0 | `0.00e+00` | `1.78e-15` | `0.0` | 373 / 373 | 0 B (0.00%) | 381,296 B | 381,296 B | 0.001 ms |
| 1 | `GreedyVerifyEarlyExit` | 0 | `0.00e+00` | N/A (argmax) | `0.0` | 1 / 373 | 159,712,560 B (99.73%) | 381,296 B | 160,093,856 B | 0.296 ms |
| 3 | `OnlineLseFullVocab` | 0 | `0.00e+00` | `2.84e-14` | `0.0` | 373 / 373 | 320,288,640 B (66.67%) | 1,143,888 B | 321,432,528 B | 0.595 ms |
| 3 | `GreedyVerifyEarlyExit` | 0 | `0.00e+00` | N/A (argmax) | `0.0` | 5 / 373 | 478,277,520 B (99.55%) | 1,143,888 B | 479,421,408 B | 0.888 ms |
| 4 | `OnlineLseFullVocab` | 0 | `0.00e+00` | `2.84e-14` | `0.0` | 373 / 373 | 480,432,960 B (75.00%) | 1,525,184 B | 481,958,144 B | 0.893 ms |
| 4 | `GreedyVerifyEarlyExit` | 0 | `0.00e+00` | N/A (argmax) | `0.0` | 10 / 373 | 636,269,760 B (99.33%) | 1,525,184 B | 637,794,944 B | 1.181 ms |
| 6 | `OnlineLseFullVocab` | 0 | `0.00e+00` | `2.84e-14` | `0.0` | 373 / 373 | 800,721,600 B (83.33%) | 2,287,776 B | 803,009,376 B | 1.487 ms |
| 6 | `GreedyVerifyEarlyExit` | 0 | `0.00e+00` | N/A (argmax) | `0.0` | 25 / 373 | 950,103,840 B (98.88%) | 2,287,776 B | 952,391,616 B | 1.764 ms |

*Note*: If the unfused baseline uses a 2-pass softmax that writes logits once and reads them back twice, total eliminated logit DRAM traffic is $3\times$ the writeback column ($1{,}143{,}888\text{ B}$ at $T=1$ up to $6{,}863{,}328\text{ B}$ at $T=6$).

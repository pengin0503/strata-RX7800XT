# R22 Lane 10: Non-Double-Counted R20+R21+R22 Cumulative Roofline Ledger

- **Repository / Branch**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`)
- **Hardware / Stack**: AMD Radeon RX 7800 XT (`gfx1101`, `60 CUs`, `64 MiB` MALL, 16 GiB GDDR6, `624.0 GB/s` raw / `540.0 GB/s` empirical sustained, `74.6 TFLOP/s` raw / `56.0 TFLOP/s` empirical sustained FP16, `STRATA_HIP_SAFE_CAP_MIB=15872`), ROCm 10.2, Ubuntu 24.04.5 LTS
- **Pillars**: #6 (Stop Dead-End Micro-Tuning / Roofline Grounding), #7 (Non-Double-Counted Cumulative Elimination Accounting)
- **Date**: 2026-12-16
- **Implementation**:
  - `tools/r22_cumulative_elimination_ledger.py` (zero-dependency Python 3.10+ CLI)
  - `tools/test_r22_cumulative_elimination_ledger.py` (`unittest` verification suite)

## 1. Accounting Rules & Hard Invariants

1. **Preserved R21 Anchors**: Every verified R8, R18, R20 Track A, R20+R21 Track A, and R20+R21 Track A+B anchor is preserved verbatim without modification.
2. **Zero Double-Counting**: All 30 lanes (`R20_L01`–`R20_L10`, `R21_L01`–`R21_L10`, `R22_L01`–`R22_L10`) own globally unique `claim_key` identifiers mapped to explicit `budget_pool` buckets. Component pool residuals are enforced strictly non-negative (`>= 0.0 MB/tok`) across all four regimes (`T1`, `T3`, `PREFILL_8K`, `DECODE_32K`) even under combined Track A+B composition.
3. **Monotonic Non-Increasing DRAM Bytes**: Across every regime, cumulative DRAM traffic is verified monotonic non-increasing across waves (`R8 >= R18 >= R20 Track A >= R20+R21 Track A >= R20+R21+R22 Track A`, and `Track A >= Track A+B`).
4. **Strict Track A vs Track B Isolation**:
   - **Track A (25 lanes)**: `Delta-KLD = 0.0` strictly enforced across R20, R21, and R22 (`R22_L01`–`R22_L07`, `R22_L09`–`R22_L10`).
   - **Track B (5 lanes, opt-in default-OFF)**: Co-design optimizations with bounded `max_delta_kld > 0.0` (`R20_L06`, `R20_L07`, `R21_L07`, `R21_L08`, and `R22_L08`), applied strictly to post-prior-wave residual pools.
5. **Orthogonal Resource Separation**: GDDR6 DRAM MB/tok, LDS MB/tok, FP16 GFLOP/tok, and kernel launches/tok are tracked separately. Launch-compaction lanes (`R21_L09`, `R22_L07`) claim `0.00 MB/tok` DRAM.
6. **Directory Invariant Auditor (`--audit-dir`)**: Retains the full C/C++/HIP comment-stripping scanner enforcing `0` forbidden env patterns (`static const ... getenv`, raw `atoi(getenv)`, `GPU_MAX_HW_QUEUES`), `0` unchecked DPP patterns (`bound_ctrl=false` / `bound_ctrl:0`), and `#pragma once` on every C++ header.

## 2. Unified R20+R21+R22 Roofline Progression (RX 7800 XT)

| Regime | Stage | DRAM MB/t | LDS MB/t | GFLOP/t | Launches | Raw Ceiling (`624 GB/s`) | Emp Ceiling (`540 GB/s`) | Bound |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **T1** | R8 Baseline | 2,540.90 | 12.400 | 6.20 | 520 | 245.58 tok/s | 212.52 tok/s | `GDDR6_BW` |
| **T1** | R18 Baseline | 2,223.90 | 12.400 | 6.20 | 520 | 280.59 tok/s | 242.82 tok/s | `GDDR6_BW` |
| **T1** | R20 Track A (`Delta-KLD=0.0`) | 1,712.16 | 12.405 | 5.69 | 440 | 364.45 tok/s | 315.39 tok/s | `GDDR6_BW` |
| **T1** | R20+R21 Track A (`Delta-KLD=0.0`) | 1,479.81 | 12.501 | 5.69 | 120 | 421.68 tok/s | 364.91 tok/s | `GDDR6_BW` |
| **T1** | R20+R21 Track A+B (Co-Design) | 1,295.52 | 12.501 | 5.51 | 120 | 481.66 tok/s | 416.82 tok/s | `GDDR6_BW` |
| **T1** | **R20+R21+R22 Track A (`Delta-KLD=0.0`)** | **1,435.06** | **12.573** | **5.69** | **75** | **434.83 tok/s** | **376.29 tok/s** | `GDDR6_BW` |
| **T1** | **R20+R21+R22 Track A+B (Co-Design)** | **1,250.77** | **12.573** | **5.51** | **75** | **498.89 tok/s** | **431.73 tok/s** | `GDDR6_BW` |
| **T3** | R8 Baseline | 1,153.83 | 14.800 | 8.40 | 245 | 540.81 tok/s | 468.01 tok/s | `GDDR6_BW` |
| **T3** | R18 Baseline | 1,034.21 | 14.800 | 8.40 | 245 | 603.36 tok/s | 522.14 tok/s | `GDDR6_BW` |
| **T3** | R20+R21 Track A (`Delta-KLD=0.0`) | 704.83 | 14.901 | 8.21 | 80 | 885.32 tok/s | 766.14 tok/s | `GDDR6_BW` |
| **T3** | R20+R21 Track A+B (Co-Design) | 557.90 | 14.901 | 7.04 | 58 | 1,118.48 tok/s | 967.92 tok/s | `GDDR6_BW` |
| **T3** | **R20+R21+R22 Track A (`Delta-KLD=0.0`)** | **652.82** | **15.021** | **8.21** | **50** | **955.85 tok/s** | **827.18 tok/s** | `GDDR6_BW` |
| **T3** | **R20+R21+R22 Track A+B (Co-Design)** | **505.89** | **15.021** | **7.04** | **28** | **1,233.47 tok/s** | **1,067.43 tok/s** | `GDDR6_BW` |
| **8K Prefill** | R8 Baseline | 72.40 | 4.200 | 6.20 | 180 | 8,618.78 tok/s | 7,458.56 tok/s | `GDDR6_BW` |
| **8K Prefill** | R20+R21 Track A (`Delta-KLD=0.0`) | 29.85 | 4.648 | 4.65 | 5 | 16,043.01 tok/s | 12,043.01 tok/s | `FP16_COMPUTE` |
| **8K Prefill** | **R20+R21+R22 Track A (`Delta-KLD=0.0`)** | **26.72** | **4.808** | **4.65** | **4** | **16,043.01 tok/s** | **12,043.01 tok/s** | `FP16_COMPUTE` |
| **8K Prefill** | **R20+R21+R22 Track A+B (Co-Design)** | **22.03** | **4.808** | **4.65** | **4** | **16,043.01 tok/s** | **12,043.01 tok/s** | `FP16_COMPUTE` |
| **32K Decode** | R8 Baseline | 3,211.99 | 16.800 | 6.85 | 540 | 194.27 tok/s | 168.12 tok/s | `GDDR6_BW` |
| **32K Decode** | R20+R21 Track A (`Delta-KLD=0.0`) | 2,150.90 | 16.901 | 6.34 | 140 | 290.11 tok/s | 251.06 tok/s | `GDDR6_BW` |
| **32K Decode** | R20+R21 Track A+B (Co-Design) | 1,387.27 | 16.901 | 5.74 | 140 | 449.80 tok/s | 389.25 tok/s | `GDDR6_BW` |
| **32K Decode** | **R20+R21+R22 Track A (`Delta-KLD=0.0`)** | **2,120.53** | **16.973** | **6.34** | **95** | **294.27 tok/s** | **254.65 tok/s** | `GDDR6_BW` |
| **32K Decode** | **R20+R21+R22 Track A+B (Co-Design)** | **1,324.79** | **16.973** | **5.62** | **95** | **471.02 tok/s** | **407.61 tok/s** | `GDDR6_BW` |

## 3. Incremental R22 Lane Accounting (L01–L10, Zero Double-Counting)

| Lane | Track | Budget Pool | T1 DRAM | T3 DRAM | 8K Prefill DRAM | 32K DRAM | T1/T3 Launch | Non-Overlap Basis |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **R22_L01** Target Head T3 Batch Reuse | A | `target_head_q6k` | 0.00 MB | -14.33 MB | 0.00 MB | 0.00 MB | 0 / -2 | 25% batch reuse strictly on post-R20_L02/R21_L08 T3 residual (`57.32 -> 42.99 MB`). |
| **R22_L02** GDN Conv1d+SiLU Ring Fusion | A | `activations_state_overhead` | -6.40 MB | -2.50 MB | -0.45 MB | -6.40 MB | -15 / -6 | Eliminates residual 30L Conv1d circular-ring + SiLU staging beyond `R21_L03`. |
| **R22_L03** MoE Token-Group Weight Reuse | A | `routed_moe_weights` | 0.00 MB | -12.03 MB | -1.74 MB | 0.00 MB | 0 / -6 | Multi-token expert grouping strictly on post-`R20_L03`/`R21_L05`/`R21_L07` residuals; `0.0 MB` on T1/32K. |
| **R22_L04** MALL 64 MiB Hot-Residency Credit | A | `hc_weights_q8` | -28.75 MB | -10.85 MB | -0.19 MB | -14.37 MB | 0 / 0 | Targets previously uncredited `hc_weights_q8` pool (8% T1/T3/Prefill, halved to 4% under 32K KV MALL pressure). |
| **R22_L05** SwiGLU Register Fusion | A | `activations_state_overhead` | -9.60 MB | -3.80 MB | -0.75 MB | -9.60 MB | -20 / -8 | Eliminates FFN gate/up intermediate DRAM traffic in Wave32 VGPRs (`28.06 MB` T1 residual preserved). |
| **R22_L06** Zero-Copy Speculative Rollback | A | `spec_draft_overhead` | 0.00 MB | -8.50 MB | 0.00 MB | 0.00 MB | 0 / -4 | O(1) ring-pointer rewind eliminates rejected-draft copy traffic on post-`R20_L06` T3 residual (`51.60 -> 43.10 MB`). |
| **R22_L07** Wave32 Async Prefetch & Launch Compaction | A | `launch_overhead` | 0.00 MB | 0.00 MB | 0.00 MB | 0.00 MB | -10 / -4 | Strictly launch-boundary domain beyond `R21_L09`; `0.00 MB` DRAM claim. |
| **R22_L08** Tiered Q4_0 Ultra-Cold KV Tail (32K) | B | `qsa_kv_32k` | 0.00 MB | 0.00 MB | 0.00 MB | -32.11 MB | 0 / 0 | Opt-in Track B (`max_delta_kld=0.008`): 35% compression on post-`R20_L07` residual KV (`91.75 -> 59.64 MB`). |
| **R22_L09** Automated Physical ABBA & Regression Gate | A | `governance_audit` | 0.00 MB | 0.00 MB | 0.00 MB | 0.00 MB | 0 / 0 | Governance gate; zero DRAM/launch credit. |
| **R22_L10** Cumulative Elimination Ledger & Audit | A | `governance_audit` | 0.00 MB | 0.00 MB | 0.00 MB | 0.00 MB | 0 / 0 | Master 30-lane Roofline ledger & invariant auditor. |

## 4. Verification Commands

```bash
python3 -m unittest artifacts/r22_swarm/lane_10/tools/test_r22_cumulative_elimination_ledger.py -v
python3 artifacts/r22_swarm/lane_10/tools/r22_cumulative_elimination_ledger.py
python3 artifacts/r22_swarm/lane_10/tools/r22_cumulative_elimination_ledger.py --json
```

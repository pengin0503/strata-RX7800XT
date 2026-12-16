# R21 Lane 10: Cumulative Elimination Ledger & Unified R20+R21 Roofline Audit

- **Repository / Branch**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`)
- **Hardware / Stack**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB GDDR6, `624.0 GB/s` raw / `540.0 GB/s` sustained, `74.6 TFLOP/s` raw / `56.0 TFLOP/s` sustained FP16, `64 MiB` MALL, `STRATA_HIP_SAFE_CAP_MIB=15872`), ROCm 10.2, Ubuntu 24.04.5 LTS
- **Pillars**: #5 (Cumulative Elimination Accounting), #6 (Stop Dead-End Micro-Tuning), #9 (Automated Governance & Roofline Audit)
- **Date**: 2026-12-16
- **Implementation**:
  - `tools/r21_cumulative_elimination_ledger.py` (zero-dependency Python 3.10+ CLI)
  - `tools/test_r21_cumulative_elimination_ledger.py` (`unittest` verification suite)

## 1. Accounting Rules & Hard Invariants

1. **Zero Double-Counting**: Every lane owns a unique `claim_key` inside an explicit `budget_pool`. Pool residuals are enforced non-negative across all four regimes (`T1`, `T3`, `PREFILL_8K`, `DECODE_32K`), preventing any byte reduction from being claimed twice across R20 and R21.
2. **Orthogonal Resource Separation**: GDDR6 DRAM bytes/token, LDS bytes/token, FP16 GFLOPs/token, and kernel launch boundaries/token are tracked independently. Launch-compaction lanes (such as `R21_L09` Linux HIP Graph capture) claim `0.00 MB/tok` DRAM.
3. **Strict Track A vs Track B Isolation**:
   - **Track A (16 lanes)**: `Delta-KLD = 0.0` strictly enforced (bit-exact representation-lifetime splits, exact Cauchy-Schwarz greedy pruning, exact CSR expert deduplication, epilogue/state fusion, and governance/audit).
   - **Track B (4 lanes, opt-in default-OFF)**: Co-design optimizations with bounded KLD (`R20_L06`, `R20_L07`, `R21_L07`, `R21_L08`), applied strictly to post-Track-A residual byte pools.
4. **Directory Invariant Auditor (`--audit-dir`)**: Strips C/C++ comments while preserving line numbers and verifies `0` forbidden env patterns (`static const ... getenv`, raw `atoi(getenv)`, `GPU_MAX_HW_QUEUES`), `0` unchecked DPP patterns (`bound_ctrl=false` / `bound_ctrl:0`), and `#pragma once` on every C++ header (`.h`, `.hpp`, `.hh`, `.cuh`).

## 2. Unified Roofline Progression (RX 7800 XT)

| Regime | Stage | DRAM MB/tok | LDS MB/tok | GFLOP/tok | Launches/tok | Raw Ceiling (`624 GB/s`) | Emp Ceiling (`540 GB/s`) | Bound |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **T1** | R8 Baseline | 2,540.90 | 12.400 | 6.20 | 520 | 245.58 tok/s | 212.52 tok/s | `GDDR6_BW` |
| **T1** | R18 Baseline | 2,223.90 | 12.400 | 6.20 | 520 | 280.59 tok/s | 242.82 tok/s | `GDDR6_BW` |
| **T1** | R20 Track A (`Delta-KLD=0.0`) | 1,712.16 | 12.405 | 5.69 | 440 | 364.45 tok/s | 315.39 tok/s | `GDDR6_BW` |
| **T1** | **R20+R21 Track A (`Delta-KLD=0.0`)** | **1,479.81** | **12.501** | **5.69** | **120** | **421.68 tok/s** | **364.91 tok/s** | `GDDR6_BW` |
| **T1** | R20+R21 Track A+B (Co-Design) | 1,295.52 | 12.501 | 5.51 | 120 | 481.66 tok/s | 416.82 tok/s | `GDDR6_BW` |
| **T3** | R18 Baseline | 1,034.21 | 14.800 | 8.40 | 245 | 603.36 tok/s | 522.14 tok/s | `GDDR6_BW` |
| **T3** | **R20+R21 Track A (`Delta-KLD=0.0`)** | **704.83** | **14.901** | **8.21** | **80** | **885.32 tok/s** | **766.14 tok/s** | `GDDR6_BW` |
| **T3** | R20+R21 Track A+B (Co-Design) | 557.90 | 14.901 | 7.04 | 58 | 1,118.48 tok/s | 967.92 tok/s | `GDDR6_BW` |
| **8K Prefill** | R18 Baseline | 64.80 | 4.200 | 6.20 | 180 | 9,629.63 tok/s | 8,333.33 tok/s | `GDDR6_BW` |
| **8K Prefill** | **R20+R21 Track A (`Delta-KLD=0.0`)** | **29.85** | **4.648** | **4.65** | **5** | **16,043.01 tok/s** | **12,043.01 tok/s** | `FP16_COMPUTE` |
| **32K Decode** | R18 Baseline | 2,894.99 | 16.800 | 6.85 | 540 | 215.54 tok/s | 186.53 tok/s | `GDDR6_BW` |
| **32K Decode** | **R20+R21 Track A (`Delta-KLD=0.0`)** | **2,150.90** | **16.901** | **6.34** | **140** | **290.11 tok/s** | **251.06 tok/s** | `GDDR6_BW` |
| **32K Decode** | R20+R21 Track A+B (Co-Design) | 1,387.27 | 16.901 | 5.74 | 140 | 449.80 tok/s | 389.25 tok/s | `GDDR6_BW` |

## 3. Master 20-Lane Catalog (R20 L01–L10 + R21 L01–L10)

| Lane | Track | Domain | Budget Pool | T1 DRAM Delta | T3 DRAM Delta | 32K DRAM Delta | T1 Launch Delta |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: |
| **R20_L01** GDN 30L Compact Q8_0 Slab | A | `GDDR_DRAM` | `gdn_weights` | -300.53 MB | -113.41 MB | -300.53 MB | 0 |
| **R20_L02** Q6_K Output Head Cauchy-Schwarz Pruner | A | `GDDR_DRAM` | `target_head_q6k` | -208.59 MB | -78.71 MB | -208.59 MB | 0 |
| **R20_L03** Cross-Row MoE Expert Dedup & Async DMA | A | `GDDR_DRAM` | `routed_moe_weights` | 0.00 MB | -42.84 MB | 0.00 MB | 0 |
| **R20_L04** MoE Shared + Routed Combine Epilogue Fusion | A | `LAUNCH_BOUNDARY` | `activations_state_overhead` | -2.62 MB | -2.62 MB | -2.62 MB | -80 |
| **R20_L05** Prefill vs Decode VRAM Arena Planner | A | `GOVERNANCE` | `vram_residency_arena` | 0.00 MB | 0.00 MB | 0.00 MB | 0 |
| **R20_L06** Adaptive Speculative Horizon & Cutoff | B | `GDDR_DRAM` | `spec_draft_overhead` | 0.00 MB | -68.40 MB | 0.00 MB | 0 |
| **R20_L07** Long-Context QSA 2-Tier INT8 KV Window | B | `GDDR_DRAM` | `qsa_kv_32k` | 0.00 MB | 0.00 MB | -579.34 MB | 0 |
| **R20_L08** Sub-Second Physical ABBA Receipt Verifier | A | `GOVERNANCE` | `governance_audit` | 0.00 MB | 0.00 MB | 0.00 MB | 0 |
| **R20_L09** Roofline Counter Inverter | A | `GOVERNANCE` | `governance_audit` | 0.00 MB | 0.00 MB | 0.00 MB | 0 |
| **R20_L10** Pareto Frontier & Conflict-Aware Arm Search | A | `GOVERNANCE` | `governance_audit` | 0.00 MB | 0.00 MB | 0.00 MB | 0 |
| **R21_L01** QSA 10L Compact Q8_0 Static Weight Slab | A | `GDDR_DRAM` | `qsa_static_weights` | -94.56 MB | -35.68 MB | -94.56 MB | 0 |
| **R21_L02** MoE Shared Expert 40L Compact Q8_0 Slab | A | `GDDR_DRAM` | `shared_expert_weights` | -62.75 MB | -23.68 MB | -62.75 MB | 0 |
| **R21_L03** GDN State In-Place Wave32 + Conv1D Fusion | A | `GDDR_DRAM` | `activations_state_overhead` | -24.80 MB | -10.20 MB | -24.80 MB | -60 |
| **R21_L04** HC + RMSNorm + QKV-Gate Persistent Fusion | A | `LAUNCH_BOUNDARY` | `activations_state_overhead` | -12.40 MB | -5.10 MB | -12.40 MB | -80 |
| **R21_L05** MALL-Pinned Hot-Expert L2 Residency | A | `GDDR_DRAM` | `routed_moe_weights` | -37.84 MB | -17.14 MB | -37.84 MB | -40 |
| **R21_L06** Prefill 8K Tiled WMMA & Scoped Q8 Pipeline | A | `FLOPS` | `prefill_8k_pipeline` | 0.00 MB | 0.00 MB | 0.00 MB | 0 |
| **R21_L07** Dynamic-Bitwidth Q4_K Cold Routed MoE | B | `GDDR_DRAM` | `routed_moe_weights` | -119.20 MB | -53.97 MB | -119.20 MB | 0 |
| **R21_L08** Speculative Sub-Vocab Output Head Shortlist | B | `GDDR_DRAM` | `target_head_q6k` | -65.09 MB | -24.56 MB | -65.09 MB | 0 |
| **R21_L09** Linux HIP Graph Launch Compaction | A | `LAUNCH_BOUNDARY` | `launch_overhead` | 0.00 MB | 0.00 MB | 0.00 MB | -140 |
| **R21_L10** Cumulative Elimination Ledger & Audit | A | `GOVERNANCE` | `governance_audit` | 0.00 MB | 0.00 MB | 0.00 MB | 0 |

## 4. Verification Commands

```bash
python3 -m unittest -v tools/test_r21_cumulative_elimination_ledger.py
python3 tools/r21_cumulative_elimination_ledger.py --summary
python3 tools/r21_cumulative_elimination_ledger.py --audit-dir /path/to/repo/engine
```

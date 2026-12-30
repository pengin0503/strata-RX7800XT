# SUMMARY.md — [HISTORICAL / ARCHIVED] Qwen4-35B-A3B Wave 9 on `rx7800xt-opt`

> **⚠️ ARCHIVED SNAPSHOT (superseded by 2026-12-29 28 GB 2-GPU records).** This file is NOT the current repo status. For active hardware (RX 7800 XT 16 GB + RTX 3060 12 GB), rules, and current priorities, read **[AGENTS.md](AGENTS.md)**, **[docs/NEXT_ACTION.md](docs/NEXT_ACTION.md)**, and **[docs/RX7800XT_MEASURED_LEDGER.md](docs/RX7800XT_MEASURED_LEDGER.md)**.

## Status
**HISTORICAL TASK_DONE (Wave 9):** Completed Step 0 (`w9_base` baseline lock), Step 1 (dequant path audit, tail audit, zero-code A/B), Step 2 (`STRATA_PF_MOE_FUSED_DEQUANT=1` fused dequant+WMMA GEMM implementation & A/B), and Step 3 (`w9_final` full suite including 256K 192K-needle 3/3 recall).

## Key Highlights (`docs/research/qwen4-wave9-results.md`)
- **Step 1 (Audit & Zero-Code A/B)**:
  - Confirmed all 40 layers of `UD-IQ3_S` ran on the independent FP16 dequant path (`iq_dequant_gu_f16` + `iq_dequant_f16`: 6.0 MiB write + 6.0 MiB read = 12.0 MiB/expert, ~2.31 TB intermediate VRAM traffic over 96K prefill).
  - `--prefill 4096` alone boosted 16K prefill to **3,000.29 tok/s (+11.9%)** and 96K prefill to **2,421.38 tok/s (+19.9%)**. `--vram-reserve-mib` reduction gave 0% gain.
- **Step 2 (`STRATA_PF_MOE_FUSED_DEQUANT=1`, opt-in, default OFF)**:
  - Enabled `native_h11p_kernel` (on-the-fly register/LDS dequant + FP16 WMMA GEMM) for all 256-value super-block `down` formats when `D_ROWS_K % 256 == 0` (`q4_lite` `n_ff=512`) on `gfx11` WMMA (`engine/src/prefill/moe_fused_iq.cu`, `engine/src/prefill/prefill.cpp`).
  - Passed all KLD gates (`ΔKLD ≤ 0.003075`), 100% top-1 match, zero decode regression.
- **Step 3 (`w9_final` = `w8_base` + `STRATA_PF_MOE_FUSED_DEQUANT=1` + `--prefill 4096`)**:
  - **16K prefill**: `2,680.13 → 3,575.17 tok/s` (**+33.4%**), decode `130.39 tok/s`, `ΔKLD=0.000016`, `top1=True`.
  - **96K needle (128K)**: `2,019.38 → 3,071.98 tok/s` (**+52.1%**), decode `100.11 tok/s`, **3/3 exact recall**, `ΔKLD=0.003075`.
  - **192K needle (256K)**: `1,883.07 (w8) → 2,505.92 tok/s` (**+33.1%**), decode `88.47 tok/s`, **3/3 exact recall**.
  - **32K decode**: `ja` **112.49 tok/s** (+4.7%), `code` **139.40 tok/s** (+5.8%).

## Deliverables
- `docs/research/qwen4-wave9-results.md`
- `implementation.patch`
- `PROGRESS.md`
- `SUMMARY.md`

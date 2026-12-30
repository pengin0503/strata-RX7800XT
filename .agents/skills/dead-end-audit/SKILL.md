---
name: dead-end-audit
description: Mandatory pre-flight audit BEFORE implementing, toggling, or benchmarking any new Strata RX 7800 XT optimization hypothesis. Checks historical ledgers, historical failures, and OS-specific failure boundaries so zero-history agy sessions avoid unchanged retries.
---

# Dead-End Audit (Pre-Implementation Gate)

Run this skill **BEFORE** editing any kernel, toggling runtime flags, or launching a GPU benchmark. After chat history loss, never trust intuition alone—verify every hypothesis against measured history first.

## Audit Checklist

### 1. Search Measured & KLD Ledgers
Search both ledgers for the target kernel, flag, or technique (exact symbol and short keywords):
```bash
rg -i "<kernel|flag|technique>" docs/RX7800XT_MEASURED_LEDGER.md tools/agy_kld_gate_ledger.py
```
Check:
- Was this exact flag/kernel already tested?
- Which active Linux tag was it tested on (`[Linux-ROCm10.2-headless]` `15872 MiB` default, `[Linux-ROCm10.2-display]` `15360 MiB` fallback, or 2-GPU RX 7800 XT + RTX 3060 `sm_86` `--gpu2`)? (Note: `[Win11-WDDM-ROCm10.2]` entries are historical archive-only; active machine is Ubuntu 24.04.5 LTS Linux-only.)
- Did it fail throughput, VRAM/0-SSD invariants, stability/TDR, or KLD quality gating?

### 2. Screen Against Known Historical Failures
**NEVER retry** any of the following without a **fundamentally new architectural reason** (e.g., new ISA/compiler path, changed data layout, or explicit regime gating that eliminates the documented root cause):

- `GPU_MAX_HW_QUEUES=1` or `GPU_MAX_HW_QUEUES=6` — confirmed regression / queue contention; keep default hardware queues.
- `STRATA_HC_Q8=1` — confirmed quality/throughput dead end.
- `STRATA_KV_FP8=1` — confirmed regression / KLD quality gate failure on RX 7800 XT.
- `STRATA_HIP_GRAPH=1` **on historical Win11 WDDM** (`[Win11-WDDM-ROCm10.2]`) — WDDM-only historical dead end (NOT a blocker on active Ubuntu 24.04.5 LTS Linux KFD).
- **2-GPU PCIe / DMA traps**: BIOS `PCIEX16_2` Gen4 x4 (causes replay storm; keep OCuLink Gen3 x4) and `cudaHostRegisterMapped` zero-copy GPU writes on RTX 3060 (`sm_86`).
- **Wide per-thread register arrays** (e.g., `lm_head_lora_proj_b_kernel MAX_T=8`) — causes VGPR spilling and severe occupancy collapse on RDNA 3 (`gfx1101`).
- **Global LDS-staged MoE on long prefill without batch-size gating** — regresses on long-prefill prompts unless explicitly gated to small-batch/decode regimes.

### 3. Distinguish OS-Specific vs. OS-Agnostic Dead Ends
Before blocking an experiment, check whether the prior failure was caused by **OS/driver stack behavior** or **hardware/algorithmic limits**:

- **OS-Specific Dead Ends (Valid to A/B re-test on the other OS)**:
  - Example: `STRATA_HIP_GRAPH=1` failed on `[Win11-WDDM-ROCm10.2]` due to WDDM 2-second TDR timeouts and WDDM submission overhead. It **IS valid** to A/B re-test on Linux KFD (`[Linux-ROCm10.2-display]` / `[Linux-ROCm10.2-headless]`), where KFD avoids WDDM TDR.
  - Other WDDM-only scheduling, display-preemption, or launch-latency failures may be re-tested on Linux KFD if explicitly tagged as a cross-OS re-test.
- **OS-Agnostic Failures (require a changed mechanism)**:
  - `gfx1101` VGPR/occupancy spills (`MAX_T=8`), KLD/accuracy gate failures (`STRATA_HC_Q8=1`, `STRATA_KV_FP8=1`), and ungated algorithmic regressions (LDS-staged MoE on long prefill) do not resolve by switching OS.

### 4. Output the Mandatory 3-Line Go / No-Go Verdict
Emit this exact 3-line block **before** touching any source file or running a benchmark:

```text
Target: <kernel / flag / technique> on <OS tag>
Prior Evidence: <ledger & KLD match + OS scope, or "None found">
Verdict: <GO | NO-GO | CONDITIONAL-GO> — <one-line architectural or OS-boundary rationale>
```

- **`NO-GO`**: Reject the unchanged configuration. A materially changed implementation or assumption can justify a new experiment; document the mechanism, prior evidence, safety limits and validation plan as CONDITIONAL-GO. The checker is advisory for such redesigned experiments; hardware safety and adoption gates remain mandatory.
- **`GO` / `CONDITIONAL-GO`**: Proceed to implementation and log the outcome with `log-result`.

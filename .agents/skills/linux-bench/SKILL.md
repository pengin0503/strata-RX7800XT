---
name: linux-bench
description: Run reproducible RX 7800 XT A/B benchmarks, long-context needle tests, and fixed-baseline KLD verification on Ubuntu 24.04.5 LTS + ROCm 10.2 (gfx1101) for Qwen4-35B-A3B (IQ3_XXS + PLE Q5_1 + GPU LoRA) with zero prior chat history.
---

# Linux RX 7800 XT Benchmark & Verification

Use this skill for all Ubuntu 24.04.5 LTS + ROCm 10.2 (`gfx1101`, Radeon RX 7800 XT 16 GiB) benchmarking and quality-gate runs on **Qwen4-35B-A3B (`IQ3_XXS + PLE Q5_1 + GPU LoRA`)**.

## Strict Linux OS Profile

Active machine is **Ubuntu 24.04.5 LTS Linux-only** (display on Ryzen 7 9700X iGPU `gfx1036`, RX 7800 XT headless `15872 MiB` + RTX 3060 12 GB `sm_86` `--gpu2` 2-GPU hetero). Select the active Linux VRAM cap based on display routing:

- **Display on RX 7800 XT (fallback):** `STRATA_HIP_SAFE_CAP_MIB=15360` (`15.00 GiB`)
- **Headless (display moved to Ryzen 7 9700X iGPU):** `STRATA_HIP_SAFE_CAP_MIB=15872` (`15.50 GiB`)

Always log which Linux profile (`headless` `15872 MiB` default vs `display` `15360 MiB` fallback, and 1-GPU vs 2-GPU `--gpu2` RTX 3060 `sm_86`) was active; never mix profiles in an A/B pair.

## Pre-Flight Checklist (Mandatory Every Session)

1. **Read-only NTFS model mount:** Models stay on Windows `K:\Models` (`nvme1n1`) and may be deliberately placed on Linux SSD for a measured experiment; do not write to the read-only NTFS mount. Verify `/mnt/win-k-models` is mounted `ro`; if missing, run `tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh`:
   ```bash
   mount | grep -q '/mnt/win-k-models.*ro' || sudo bash tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh
   ```
2. **Hard invariants (must hold before every run):**
   ```bash
   unset GPU_MAX_HW_QUEUES
   unset HSA_OVERRIDE_GFX_VERSION
   unset STRATA_DRIVE_TEMP
   export STRATA_HC_Q8=0
   export STRATA_KV_FP8=0
   ```
3. **Zero SSD swap check (pre- and post-run):**
   ```bash
   free -m
   grep -E '^(pswpin|pswpout) ' /proc/vmstat
   ```
   Require `0 B` swap used in `free -m` and `0` delta on both `pswpin` and `pswpout` across the entire run.

## Baseline & Linux-Native Opt-In Flags

### Recommended Baseline Opt-In Flags

```bash
export STRATA_HIP_SAFE_CAP_MIB=15872   # active headless default (display on Ryzen 7 9700X iGPU); use 15360 only if display is on RX 7800 XT
export STRATA_EXP_MODE_DEC=7
export STRATA_DECODE_MEGA_FUSE=1
export STRATA_QSA_DECODE_PERMLANE=1
export STRATA_GDN_STATE_VEC2=1
export STRATA_PF_HC_FUSE=1
export STRATA_GDN_CHUNKED=1
export STRATA_GDN_FUSE_GFX11=1
```

### Linux-Native Advantages to A/B Test (Opt-In, One Lever per Pair)

- **HIP Graphs:** `STRATA_HIP_GRAPH=0` vs `STRATA_HIP_GRAPH=1` (native KFD has no Windows WDDM 2 s TDR timeout).
- **2 MiB HugePages:** Verify allocation in `/proc/meminfo` (`HugePages_Total`, `HugePages_Free`) before enabling.
- **PLE RAM Pinning:** `STRATA_LINUX_PLE_MLOCK=1` to lock host PLE tables in RAM without paging.
- **Swappiness:** Confirm `sysctl -n vm.swappiness` equals `0` (`vm.swappiness=0`).

## Existing Linux Scripts (`tools/`)

| Script | Purpose |
| --- | --- |
| `tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh` | Mount and verify Windows `K:\Models` (`nvme1n1`) read-only at `/mnt/win-k-models`. |
| `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh` | Core Qwen4-35B-A3B (`IQ3_XXS + PLE Q5_1 + GPU LoRA`) throughput and VRAM benchmark. |
| `tools/BENCH-LONGCTX-RX7800XT-LINUX.sh` | Long-context prefill/decode scaling and needle recall verification. |
| `tools/BENCH-WAVE-XY-AB-LINUX.sh` | Same-day interleaved A/B benchmark driver (`A -> B -> A -> B`). |
| `tools/rx7800xt_dual_os_ab.py` | Historical Linux vs archived Win11 baseline comparative summary (optional read-only reference). |
| `tools/agy_kld_gate_ledger.py` | Fixed-baseline KLD gate runner and ledger check against `base_w9`. |

## Execution Protocol

1. Complete the **Pre-Flight Checklist** (`ro` mount, hard invariants, pre-run `free -m` and `/proc/vmstat` snapshot, active cap).
2. Run **same-day interleaved A/B** (`A -> B -> A -> B`) via `tools/BENCH-WAVE-XY-AB-LINUX.sh` (or paired runs of `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh`) with identical binary, `/mnt/win-k-models` weights, prompt, and seed; vary only the candidate flag or patch.
3. Run **KLD & needle verification** whenever kernels, fusion, quantization, or KV/attention paths change:
   - Log KLD against fixed `base_w9` with `tools/agy_kld_gate_ledger.py`.
   - Verify long-context stability and needle recall with `tools/BENCH-LONGCTX-RX7800XT-LINUX.sh`.
4. Take the **post-run swap snapshot** (`free -m` and `/proc/vmstat`) and reject the run immediately if any swap activity occurred.
5. For cross-OS tracking, pass separate Linux and Windows outputs to `tools/rx7800xt_dual_os_ab.py`.

## Adoption Gates (All Mandatory)

Linux VRAM caps are reference values; controlled retuning requires measured safe headroom. Precision baselines may vary in experiments. Explicit PLE SSD reads are not unintended spill.

- **Same-day interleaved A/B:** Candidate beats or matches baseline across interleaved pairs on the same Linux profile (`15360` or `15872 MiB`).
- **Peak VRAM:** Strictly below the active Linux cap (`<= 15360 MiB` display on RX 7800 XT; `<= 15872 MiB` headless on 9700X iGPU).
- **Zero SSD spill:** `0 B` swap used (`free -m`), `0` delta on `/proc/vmstat` `pswpin`/`pswpout`, `STRATA_DRIVE_TEMP` unset, and models served read-only from `/mnt/win-k-models`.
- **Fixed-baseline KLD vs `base_w9`:**
  - Exact-math changes (fusion, scheduling, HIP graphs): **`ΔKLD = 0`**
  - Non-exact changes: **Gold `<= 0.001`**, **Silver `<= 0.005`**, **hard cap `0.006`** (reject any run `> 0.006`)
- **Needle check:** 100% exact needle recall pass on `tools/BENCH-LONGCTX-RX7800XT-LINUX.sh` when context, KV, or attention code is modified.

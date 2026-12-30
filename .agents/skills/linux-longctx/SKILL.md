---
name: linux-longctx
description: >
  Run Priority 5 long-context 96K, 192K, and 256K VRAM-Fast + Needle-in-a-Haystack 3/3
  verification on Ubuntu 24.04.5 LTS headless RX 7800 XT (15872 MiB) with /proc/vmstat
  0-SSD swap guard, KLD regression gate (<= 0.005 target / <= 0.006 hard cap), and 2-GPU RX 7800 XT + RTX 3060 256K Needle 3/3 verification.
  長文コンテキスト（96K/192K/256K）、ニードル3/3、VRAM-Fast、0-SSD検証、KLD品質ゲートに使用。
---

# Linux Long-Context & Needle 3/3 Verification (`linux-longctx`)

Use this skill for Priority 5 long-context (`96K / 192K / 256K`) validation under the
headless RX 7800 XT `15872 MiB` (`15.50 GiB`) profile on Ubuntu 24.04.5 LTS + apt ROCm 10.2.

## Workflow

1. **Verify Headless `15872 MiB` & Clean ROCm 10.2 Environment**:
   ```bash
   bash tools/ROCM-ENV-DOCTOR-LINUX.sh
   bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh
   ```
2. **Run Priority 5 Long-Context Suite (`96K / 192K / 256K` + `/proc/vmstat` 0-SSD Guard)**:
   ```bash
   bash tools/LINUX-LONGCTX-NEEDLE-BENCH.sh \
     --execute --contexts 96k,192k,256k \
     --vram-cap-mib 15872 --needles 3 \
     --json-out /tmp/longctx_summary.json
   ```
3. **Enforce Fixed-Baseline KLD & Needle `3/3` Regression Gate**:
   ```bash
   python3 tools/agy_kld_regression_guard.py \
     --kld <measured_kld> --needle-passed 3 --needle-total 3 \
     --swap-in-delta 0 --swap-out-delta 0 \
     --os-tag "[Linux-ROCm10.2-headless]" --context-len 256k
   ```
4. **Compare Against Preserved Win11 `2026-12-07` Anchors (`UD-IQ3_S`: `96K 3,732`, `192K 3,271`, needle `3/3`)**:
   ```bash
   python3 tools/linux_vs_win11_ab_reporter.py --input <linux_runs.jsonl> --format markdown
   ```

## Hard Invariants

- Strict `0-SSD` invariant: `/proc/vmstat` `pswpin` + `pswpout` delta MUST equal `0`.
- Reject any candidate with `KLD > 0.006` (target `<= 0.005`) or Needle `< 3/3`.
- Active profile is `[Linux-ROCm10.2-headless]` (`15872 MiB` + optional RTX 3060 `sm_86` `--gpu2`); treat historical `2026-12-07` Win11 anchors as read-only archive baselines.
- Never run `amdgpu-install`, never set `HSA_OVERRIDE_GFX_VERSION`; engine changes are permitted under AGENTS.md.

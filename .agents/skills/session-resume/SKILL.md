---
name: session-resume
description: Zero-history cold-start workflow for continuing RX 7800 XT (gfx1101) optimization in pengin0503/strata-RX7800XT across Ubuntu 24.04.5 LTS (ROCm 10.2) and Windows 11. Automatically activates on fresh chats or when the user says "resume", "continue optimization", "pick up where we left off", "cold start", "続きから", "最適化を再開", "チャット履歴なし", or "Linux移行".
compatibility: Requires Python 3 and git in the Strata repository root on Ubuntu 24.04.5 LTS (ROCm 10.2 KFD) or Windows 11 (WDDM).
metadata:
  repo: pengin0503/strata-RX7800XT
  target: gfx1101
  updated: "2026-12-09"
---

# Session Resume (Zero-History Cold Start)

Reconstruct full RX 7800 XT (`gfx1101`) optimization state in under 60 seconds with **zero prior chat history**. Use relevant steps to recover state; skip hardware-only steps when working remotely and do not repeat completed checks without reason.

## Step 1: Capture Live Environment & Context Pack

Run the compact context pack from the repository root:

```bash
python3 tools/agy_context_pack.py --compact
```

Confirm all eight fields in the output before proceeding:
- **OS**: Ubuntu 24.04.5 LTS (Linux KFD) vs. Windows 11 (WDDM)
- **ROCm 10.2 status**: driver/runtime availability (`amdrocm10.2-gfx1101` on Linux)
- **Model mount**: `/mnt/win-k-models` mounted read-only (Linux) or `K:\Models` accessible (Win11)
- **Swap / 0-SSD status**: zero SSD swap/paging/spill invariants intact
- **Git state**: current branch and `HEAD` commit
- **Latest benchmarks**: most recent measured tok/s and latency records
- **Active queue**: top pending optimization item
- **Recent dead ends**: rejected ideas not to retry

## Step 2: Load Source-of-Truth State & Measured Ledger

Read both files before proposing any hypothesis or experiment:

1. `docs/NEXT_ACTION.md` — single source of truth for mutable session state, active blockers, and the evidence-driven priorities.
2. `docs/RX7800XT_MEASURED_LEDGER.md` — verified benchmark ledger and dead-end log. Never re-run a logged dead end unless a listed invalidation condition (e.g., new ROCm 10.2 kernel or KFD switch) has changed.

## Step 3: Verify Branch, Working Tree & CI Baseline

Check git hygiene and run the fast hardware-free CI gate:

```bash
git status --short --branch
python3 tools/ci_hardware_free_all.py --quick
```

- Expected active branches: `rx7800xt-opt` or the current experiment branch.
- If the working tree has unexpected dirty files or you are on `main`, stop and reconcile before touching code.
- Do not start new optimization edits if `ci_hardware_free_all.py --quick` fails; diagnose or log the baseline regression first.

## Step 4: Route to the Correct OS Skill Chain

Select the workflow matching the OS detected in Step 1—never mix OS toolchains:

- **Ubuntu 24.04.5 LTS (ROCm 10.2 / KFD)**:
  1. `/linux-build` — compile targeting `gfx1101`
  2. `/linux-bench` — run standardized Linux benchmark suite
  3. `/linux-profile` — capture kernel/ROCm profiler traces when optimizing hotspots
- **Windows 11 (WDDM)**:
  1. `/win11-build` — compile Windows HIP/ROCm build
  2. `/win11-bench` — run standardized Windows 11 benchmark suite

## Step 5: Enforce Strict OS Profile Separation

Linux KFD and Windows 11 WDDM have different VRAM allocation limits and HIP Graph stability. Keep profiles strictly isolated:

| Parameter | Ubuntu 24.04.5 LTS (KFD, dGPU Display) | Ubuntu 24.04.5 LTS (KFD, Headless iGPU) | Windows 11 (WDDM) |
| --- | --- | --- | --- |
| VRAM Budget | `15360 MiB` (`15.00 GiB`) | `15872 MiB` (`15.50 GiB`) | `14848 MiB` (`14.50 GiB`) |
| HIP Graph | opt-in A/B (`0` vs `1`) | opt-in A/B (`0` vs `1`) | `STRATA_HIP_GRAPH=0` |
| Model Path | `/mnt/win-k-models` (read-only) | `/mnt/win-k-models` (read-only) | `K:\Models` |

**Hard rules:**
- Never copy Win11's `14848 MiB` / `STRATA_HIP_GRAPH=0` defaults blindly onto Linux KFD.
- Never push Linux's `15360`/`15872 MiB` or `STRATA_HIP_GRAPH=1` settings onto Win11 WDDM.
- Preserve 0-SSD invariants on both OSes (no SSD swap activation, no unintended disk-backed KV spill; explicit PLE SSD placement is allowed).

## Step 6: Close Every Optimization Wave Cleanly

Before ending the session or switching tasks, persist all measurements and state so the **next** zero-history chat resumes cleanly:

1. Invoke `/log-result` to record benchmark numbers, deltas, verdicts, or dead ends into `docs/RX7800XT_MEASURED_LEDGER.md` and update `docs/NEXT_ACTION.md`.
2. Generate the fresh handoff snapshot:

```bash
python3 tools/agy_context_pack.py --write-handoff
```

3. Re-check `git status --short` to ensure no stray temporary build/profile artifacts remain untracked.

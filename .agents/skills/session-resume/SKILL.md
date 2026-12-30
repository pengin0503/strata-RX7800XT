---
name: session-resume
description: Zero-history cold-start workflow for continuing RX 7800 XT (gfx1101) optimization in pengin0503/strata-RX7800XT across Ubuntu 24.04.5 LTS (ROCm 10.2) and Windows 11. Automatically activates on fresh chats or when the user says "resume", "continue optimization", "pick up where we left off", "cold start", "続きから", "最適化を再開", "チャット履歴なし", or "Linux移行".
compatibility: Requires Python 3 and git in the Strata repository root on Ubuntu 24.04.5 LTS (ROCm 10.2 KFD + CUDA sm_86 2-GPU).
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
- **OS**: Ubuntu 24.04.5 LTS ONLY (Linux KFD + NVIDIA CUDA `sm_86` 2-GPU hetero; no active Windows/WDDM)
- **ROCm 10.2 status**: driver/runtime availability (`amdrocm10.2-gfx1101` on Linux)
- **Model mount**: `/mnt/win-k-models` (or local Linux model path) accessible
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
- **2-GPU Hetero (RX 7800 XT + RTX 3060 `sm_86`)**:
  1. Verify RX 7800 XT (`gfx1101`, headless iGPU display, `15872 MiB` cap) + RTX 3060 12 GB (`sm_86`, OCuLink Gen3 x4, `--gpu2`, `28 GB` combined).
  2. Run `python3 tools/check_context_ssot.py` whenever modifying docs, rules, or skills.

## Step 5: Enforce Active Linux & 2-GPU Hardware Invariants

Active development is **Ubuntu 24.04.5 LTS Linux-only** (Windows/WDDM is dropped; historical Win11 baselines in `docs/bench-results/` remain read-only archive):

| Parameter | Primary: Headless iGPU Display (`9700X gfx1036`) | Fallback: Display on RX 7800 XT | Second GPU: RTX 3060 (`sm_86`, `--gpu2`) |
| --- | --- | --- | --- |
| VRAM Budget | **`15872 MiB`** (`15.50 GiB`, default) | `15360 MiB` (`15.00 GiB`) | **`12 GB`** (OCuLink PCIe Gen3 x4; `28 GB` combined) |
| Graph / Kernel | `STRATA_HIP_GRAPH` A/B (`0` vs `1`, native KFD) | `STRATA_HIP_GRAPH` A/B (`0` vs `1`) | CUDA `sm_86` kernels (`0 B` spills) |
| Model Path | `/mnt/win-k-models` (read-only) | `/mnt/win-k-models` (read-only) | Same host |

**Hard rules:**
- Quality / memory gates: `ΔKLD <= 0.005` (hard cap `0.006`), Needle `3/3`, `0 B` OS swap, `0 B` unintended SSD spill (explicit PLE SSD placement is allowed).
- Zero protected or frozen engine paths; actively keep and optimize both RX 7800 XT (`gfx1101`) and RTX 3060 (`sm_86`, `--gpu2`) paths.

## Step 6: Close Every Optimization Wave Cleanly

Before ending the session or switching tasks, persist all measurements and state so the **next** zero-history chat resumes cleanly:

1. Invoke `/log-result` to record benchmark numbers, deltas, verdicts, or dead ends into `docs/RX7800XT_MEASURED_LEDGER.md` and update `docs/NEXT_ACTION.md`.
2. Generate the fresh handoff snapshot:

```bash
python3 tools/agy_context_pack.py --write-handoff
```

3. Re-check `git status --short` to ensure no stray temporary build/profile artifacts remain untracked.

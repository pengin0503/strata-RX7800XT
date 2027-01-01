---
name: log-result
description: Record every measured Strata RX 7800 XT (gfx1101) + RTX 3060 (sm_86) 2-GPU benchmark win, neutral result, regression, or dead end on Ubuntu 24.04.5 LTS (Linux-only), advance the canonical handoff and publish after focused verification.
---

# Log Measured Result (Ubuntu 24.04.5 LTS: RX 7800 XT + RTX 3060 2-GPU)

Use this skill immediately after any benchmark, KLD gate check, or optimization experiment on `pengin0503/strata-RX7800XT` so zero-history `agy` sessions never lose verified data or conflate OS profiles.

## Strict OS-Tagging Rule

Every entry appended to `docs/RX7800XT_MEASURED_LEDGER.md` **MUST** include exactly one OS profile tag:

- `[Linux-ROCm10.2-display]` — Ubuntu 24.04.5 LTS with active desktop/display compositor
- `[Linux-ROCm10.2-headless]` — Ubuntu 24.04.5 LTS headless / no display compositor
- `[Linux-ROCm10.2-headless]` + `2-GPU hetero (--gpu2 RTX 3060 sm_86, OCuLink Gen3 x4, 28 GB combined VRAM)` — primary active machine configuration
- *(Historical archive only — do not log new runs)* `[Win11-WDDM-ROCm10.2]` — preserved read-only historical baseline; active development is Ubuntu 24.04.5 LTS Linux-only.

**NEVER conflate OS numbers.** A/B deltas (`baseline` vs `candidate`) must share the exact same OS tag. Never compare a Linux KFD measurement against a Win11 WDDM baseline (or display against headless) to claim a speedup or regression.

## Required Workflow

### 1. Append Entry to `docs/RX7800XT_MEASURED_LEDGER.md`
Record all of the following fields concisely:
- **Date & Profile Tag**: `YYYY-MM-DD` + `[Linux-ROCm10.2-headless]` (default `15872 MiB`, + RTX 3060 `sm_86` `--gpu2` if 2-GPU) or `[Linux-ROCm10.2-display]` (`15360 MiB` fallback)
- **Branch & Commit**: current branch + short SHA
- **Experiment**: kernel / env flag / technique tested + exact model/quant
- **A/B Metrics**: same-OS baseline vs candidate (`pp` tok/s, `tg` tok/s, VRAM / 0-SSD status, and KLD/quality gate result if run)
- **Verdict & Scope**: `WIN`, `NEUTRAL`, `REGRESSION`, or `DEAD-END`
  - For `REGRESSION` or `DEAD-END`, explicitly label scope as **`OS-agnostic (permanent)`** or **`OS-specific (<OS tag> only)`** so `dead-end-audit` knows whether cross-OS A/B re-testing is valid.

### 2. Advance the canonical queue

Read `AGENTS.md` and the existing `docs/NEXT_ACTION.md`. Replace the matching ID, not the whole queue from memory: record the outcome, evidence and remaining board-only work; promote the next executable row (or WAIT with a real unblock condition when no executable work remains). Use `python3 tools/next_action.py --apply CANDIDATE --expect BASE_SHA256` with the digest from `python3 tools/next_action.py`. It validates before replacing and refuses a stale base. Every previously active ID stays in the queue or moves once to HOST/MEASURED/DONE with evidence. Superseded/discarded work closes as DONE with its reason, not a silent removal. When a record ages out, --apply writes its append-only evidence in `docs/history/next-action/<ID>.md` before replacing the live page. Stage that receipt with the queue. Validate the same proposed tree and base when publishing via API (no hook runs there). Cold starts look up only queued IDs and changed receipts; these historical files do not feed the active prompt. The latest available committed transition is also checked after an API push; no fetch or waiting for CI. A shallow/source-only checkout reports when the predecessor is unavailable. Use the original ID for the same experiment, not a new spelling. To reopen a recorded ID, prefix the gate with `REOPEN: ` and explain the changed condition.

### 3. Verify and publish

Run focused checks for the changed path, not a full build for a handoff-only edit. Keep real hardware/quality gates for adopting a new default. Check the intended diff on `rx7800xt-opt`; do not publish measurements for unexecuted paths. For an optional local snapshot use `python3 tools/agy_context_pack.py --write-handoff`; never use an exported snapshot as a queue.

---
name: log-result
description: Record every measured Strata RX 7800 XT (gfx1101) + RTX 3060 (sm_86) 2-GPU benchmark win, neutral result, regression, or dead end on Ubuntu 24.04.5 LTS (Linux-only), refresh zero-history handoff state, run hardware-free CI, and push safely.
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

### 2. Update `docs/NEXT_ACTION.md`
- Remove or mark complete the experiment you just logged.
- Update the current best verified baseline for the relevant OS tag without overwriting the other OS's baseline.
- State the single next concrete action and target branch.

### 3. Regenerate the Zero-History Handoff Pack
Run immediately after updating the ledger and `docs/NEXT_ACTION.md`:
```bash
python3 tools/agy_context_pack.py --write-handoff
```
This guarantees the next zero-history chat boots with the exact latest measured state.

### 4. Run Hardware-Free Pre-Commit CI
Run before staging or committing any changes:
```bash
python3 tools/ci_hardware_free_all.py --quick
```
Fix any failures before committing. Do not commit on a red quick-CI run.

### 5. Commit and Push (Ubuntu 24.04.5 LTS)
Check the active branch first (`git branch --show-current`):
- **Primary optimization branch**: `rx7800xt-opt`
- **Active experiment**: current task branch

Commit only the intended ledger, handoff, and code files with an OS-tagged summary message, then push using the OS-appropriate command:

- **Ubuntu 24.04.5 LTS (Linux)**:
  ```bash
  git push origin <branch>
  ```
- **Windows 11** (OpenSSL backend required):
  ```powershell
  git -c http.sslBackend=openssl push origin <branch>
  ```

## Completion Gate
Do not mark the task done until all 5 checks pass:
- [ ] `docs/RX7800XT_MEASURED_LEDGER.md` updated with exact OS tag and scope
- [ ] `docs/NEXT_ACTION.md` updated with next step
- [ ] `python3 tools/agy_context_pack.py --write-handoff` executed cleanly
- [ ] `python3 tools/ci_hardware_free_all.py --quick` passed (exit 0)
- [ ] Committed and pushed to the intended branch (`rx7800xt-opt` or current task branch)

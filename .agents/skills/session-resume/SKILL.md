---
name: session-resume
description: Zero-history cold-start workflow for continuing RX 7800 XT (gfx1101) optimization in pengin0503/strata-RX7800XT on Ubuntu 24.04.5 LTS (ROCm 10.2 KFD + CUDA). Automatically activates on fresh chats or when the user says "resume", "continue optimization", "pick up where we left off", "cold start", "続きから", "最適化を再開", "チャット履歴なし", or "Linux移行".
compatibility: Requires Python 3 and git in the Strata repository root on Ubuntu 24.04.5 LTS (ROCm 10.2 KFD + CUDA sm_86 2-GPU).
metadata:
  repo: pengin0503/strata-RX7800XT
  target: gfx1101
  updated: "2026-12-09"
---

# Session Resume

Read `AGENTS.md` and `docs/NEXT_ACTION.md` on the current `rx7800xt-opt` HEAD. They are sufficient to start; no chat history, generated snapshot, or full ledger scan.

1. Check `git status --short --branch`. Preserve other people's work. Run `python3 tools/next_action.py` for the current ID, finish condition, evidence and edit base. If invalid, repair the page; never choose work from its archive.
2. Start NOW. WAIT is a reason to pause, not executable work. NEXT is ordered; BOARD requires the target machine. Check the linked implementation before rebuilding or redoing a finished row. Read detailed rules and evidence for that task only.
3. Test the affected path. Run hardware/quality gates for promotion, not a full suite merely to open a session. Optional environment details: `python3 tools/agy_context_pack.py --compact`.
4. Write raw evidence to its ledger/report. Replace the completed card and select the new NOW in one update; run the local validator. No mandatory tracked handoff export.

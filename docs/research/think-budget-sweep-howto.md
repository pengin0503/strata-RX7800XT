# Thinking-Budget Sweep How-To

This guide explains how to run the 18-task thinking-budget × accuracy × speed sweep (`tools/think_budget_sweep.py`) against a running Strata server and how to interpret the resulting comparison table.

## What Each Arm Means

| Arm | `max_tokens` | `reasoning_budget_tokens` | Effective Thinking Cap | Purpose |
| --- | ---: | ---: | ---: | --- |
| `server_reserve_2048` | 2048 | *(omitted)* | 1536 (server auto-cap) | Reproduces the legacy default harness arm where `answer_room` caps thinking tightly. |
| `app_default_8192` | 8192 | *(omitted)* | 6144 (server auto-cap) | App-style large `max_tokens` with no explicit budget; still auto-capped by `answer_room`. |
| `budget768` | 8192 | 768 | 768 | Fast, tightly bounded thinking with ample answer headroom. |
| `budget2048` | 8192 | 2048 | 2048 | Balanced thinking budget with ample answer headroom. |
| `budget4096` | 8192 | 4096 | 4096 | Generous thinking budget while keeping 4096 tokens available for the final answer. |

## How `answer_room` Interacts with Budgets

The Strata server (`terminal/serve/server.py`, `answer_room` enabled by default) reserves room for the final answer whenever a request omits `reasoning_budget_tokens` and sets `max_tokens >= 1024`:

```text
reserve = min(max(512, max_tokens // 4), max_tokens // 2)
effective_thinking_cap = max_tokens - reserve
```

- At `max_tokens = 2048` with no budget, thinking is auto-capped at **1536** (not unlimited).
- At `max_tokens = 8192` with no budget, thinking is auto-capped at **6144** (not unlimited).
- When you explicitly set `reasoning_budget_tokens` below `max_tokens - reserve` (e.g., `768`, `2048`, or `4096` with `max_tokens = 8192`), the server honors your budget as-is and **never cuts it down**.

## How to Run on Your PC (Windows 11)

1. Start your Strata server as usual (default port `8095`).
2. Run the one-command PowerShell runner from the repo root:

```powershell
pwsh tools/RUN-THINK-BUDGET-SWEEP-WIN11.ps1
```

Optional parameters:
- `-Port 8095` — server port (default `8095`)
- `-Repeats 3` — full-dataset repeats per arm (default `3`)
- `-Model qwen4-35b-a3b` — model name sent in the request
- `-Arms "server_reserve_2048,budget2048"` — run a subset of arms

Results are written to `bench-results/think-budget-sweep/<yyyyMMdd-HHmmss>/`:
- `<arm>.json` — full per-item harness output for each arm
- `sweep.json` — combined arm summaries
- `sweep.md` — Markdown comparison table

## How to Read the Table

Read the columns in this order:

1. **Answer Trunc % & Think Trunc % first**: High answer truncation (`finish_reason == "length"`) means the model ran out of tokens before finishing its answer and invalidates accuracy comparisons.
2. **Overall Pass %, JA Score Mean, Code Pass, Reason Pass next**: Compare quality across arms that have low/zero truncation.
3. **Median Think Tok, Total Wall (s), Aggregate Output (tok/s) last**: Pick the smallest thinking budget that achieves your quality target for the best speed and token efficiency.

> **Statistical caution**: The benchmark has 18 items, so **1 item = 5.6pp**. Treat small single-run deltas as noise and prefer `repeats >= 3` before changing defaults.

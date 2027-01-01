# `mix-s` Adapter Policy: `OS-Software` Integrated LoRA Primary & Control Vector Fallback

> Historical dated design / transfer record. Current project policy and task selection: AGENTS.md and docs/NEXT_ACTION.md. The old manifest/preferences below are not active rules.

- **Date**: 2026-12-10
- **Base Model**: `MistVVK/Qwen4-35B-A3B-MIX1` (`Qwen4-35B-A3B-mix-s.mix`, `12.437 GiB` VRAM — stock aligned `Qwen/Qwen4-35B-A3B` weights) + `Q5_1` PLE (`14.31 GiB` RAM, strict 0-SSD)
- **Related Docs**: `docs/agy/EXISTING_JA_LORA_AB_EVAL_SPEC.md` (`M9`), `docs/agy/USER_OPERATING_PREFERENCES.json`

---

## 1. Active Primary Adapter (Replacing `LPFchan`)

- **Selected Adapter**: [`OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA`](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA)
  - File: `heretic-v2/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf` (`240.2 MB`)
- **Retired / Replaced Adapter**: `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (`13.85 MiB`, previously listed in PR #20).
- **No-Stacking Invariant**: Load **only** the `OS-Software` integrated LoRA — do **not** stack it on top of `LPFchan`, because Japanese-fix weights are already merged into the `240.2 MB` file.
- **Why Primary (Quality & KL)**:
  - **Low KL drift**: JA `0.056` / EN `0.068` (vs `0.2318` for the `lilcheaty` Control Vector).
  - **Japanese purity** (`OS-Software` benchmark on `UD-IQ4_XS`): stray English words `6.86 -> 0.27` per 1,000 JA chars (`87.8%` clean), Chinese-only/Hangul `66.7% -> 1.7%`, Cyrillic `16/288 -> 1/288`.
  - **Mild refusal reduction (prevents false-positive game/fiction refusals without degrading reasoning)**: Thinking OFF `17/208` (`8.2%`), Thinking ON `3/47` (`6.4%`), fitted on both JA & EN prompts.

---

## 2. Throughput Watchpoint & Lightweight Fallback (`>= 100 tok/s` Gate)

- **Watchpoint**: `OS-Software` Heretic v2 LoRA includes low-rank weights on Routed Experts (`blk.18..31.ffn_down_exps`, rank 2) in addition to attention/shared projections, which can add decode overhead compared to output-head-only adapters.
- **A/B Measurement (`M9`)**:
  1. Benchmark base `mix-s` (no adapter) vs `mix-s` + `OS-Software` integrated LoRA (`240.2 MB`) on RX 7800 XT (Ubuntu 24.04.5 LTS, ROCm 10.2) for Code/JA decode tok/s, VRAM delta, and JA quality.
  2. **Keep primary** if optimized decode stays at/above the user's **`>= 100 tok/s`** target (or within minor acceptable delta).
  3. **Fallback option if MoE LoRA overhead severely impacts tok/s**:
     - Use base `mix-s` (or lightweight `LPFchan` `13.85 MiB`) + on-demand Control Vector [`lilcheaty/Qwen4-35B-A3B-refusal-projection-gguf`](https://huggingface.co/lilcheaty/Qwen4-35B-A3B-refusal-projection-gguf) (`321 KB`, `--control-vector-layer-range 12 29 --cvec-mode project`, `0 MiB` VRAM overhead, near-zero speed penalty, tradeoff: higher KL drift `0.2318`).

# Swift Super-LoRA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax.

**Goal:** Training-free Swift-specific seven-adapter Super-LoRA.
**Architecture:** Separate catalog preset, reuse merge engine, preset-specific benchmark candidates, then inference-only sensitivity compression.
**Tech Stack:** Python, NumPy, GGUF, existing HIP runtime.
**Spec:** docs/superpowers/specs/2026-12-13-swift-super-lora-design.md

## Global Constraints
Preserve legacy defaults, CUDA, HC_Q8=0, KV_FP8=0, OS caps, no unintended spill or swap, no post-training. No quality or speed claims without measurements.

## Review Focus
Wrong base model; missing adapter; legacy preset drift; infeasible rank budget; mismatched benchmark scales. Fail closed on known incompatibility, missing data, or failed quality gates.

## Task 1: Catalog
Files: scripts/mix_lora_tool.py, tests/test_mix_lora_tool.py.
- [ ] Test _PRESETS_BY_ID["swift_super_lora"] has exactly seven approved IDs and scale overrides, neither Heretic nor repair; legacy remains nine.
- [ ] Run python3 -m pytest tests/test_mix_lora_tool.py -q; confirm new test fails.
- [ ] Add preset with explicit approved scales, no uncensored pillar; preserve defaults.
- [ ] Test build-super-lora --preset swift_super_lora --dry-run and catalog/download resolution; run tests and commit.

## Task 2: Benchmark integration
Files: scripts/bench_mix_lora.py, tests/test_bench_mix_lora.py.
- [ ] Test build_auto_tune_super_lora_plan(preset_id="swift_super_lora") uses seven exact catalog entries, distinct output paths, and 96/80/64 MiB candidates; legacy plan unchanged.
- [ ] Run python3 -m pytest tests/test_bench_mix_lora.py -q; confirm new test fails.
- [ ] Derive Swift benchmark profile from catalog; select Swift-specific candidate set with unconstrained KnOTS, 96/80/64 MiB KnOTS, TIES and orthogonal. Correct hardcoded nine-adapter report text for Swift. Keep explicit model path and verify actual backend supports LoRA.
- [ ] Run tests; commit.

## Task 3: Compatibility and quality
Files: scripts/mix_lora_tool.py, scripts/bench_mix_lora.py and corresponding tests.
- [ ] Test missing/mismatched tensor dimensions and unknown provenance cannot be marked verified; invalid budget and nonfinite metrics rejected.
- [ ] Add base GGUF tensor/provenance validation before claiming compatibility; preserve existing verify behavior for legacy callers. Record base and adapter hashes, actual bytes and peak VRAM.
- [ ] Add held-out task comparisons against Swift without LoRA and unmerged seven; optional repair comparison, KLD, throughput, answer completion time, swap/spill checks. Require actual measurements before promotion.
- [ ] Run corresponding pytest suites; commit.

## Task 4: Training-free compression
Files: scripts/mix_lora_merge.py, tests/test_mix_lora_merge.py.
- [ ] Test activation-weighted low-rank approximation on synthetic matrices; uniform statistics recover unweighted behavior; missing statistics explicitly fall back; enforce rank budget and finite output.
- [ ] Implement inference-statistics weighted rank allocation, including per-expert sensitivity and minimum rank protection; avoid dense full-model allocations. Reuse Q8 ALS and pruning. Keep opt-in.
- [ ] Run python3 -m pytest tests/test_mix_lora_merge.py -q; commit.

## Task 5: Integration and hardware validation
- [ ] Inspect Desktop bridge/UI preset discovery and add explicit Swift selection if not dynamic; keep legacy defaults.
- [ ] Run relevant Python tests and existing CI; inspect failures.
- [ ] On actual gfx1101, generate and verify candidates, benchmark with explicit Swift model path and supported PLE/MTP configuration, compare no-LoRA/unmerged/merged, record results. If hardware unavailable mark pending.
- [ ] Document commands and measured Pareto frontier; do not promote candidates without quality evidence.

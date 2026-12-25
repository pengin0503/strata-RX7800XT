# KFD history and draft vocabulary implementation plan

> **For agentic workers:** Use superpowers:executing-plans or superpowers:subagent-driven-development. Track each step below.

**Goal** Increase useful progress per target pass in tree16.

**Architecture** Evaluate continuation confidence in the host index. Evaluate a separate Q6_K slice on Wave32 with an original-ID mapping before the selector.

**Tech stack** Linux C++23, gfx1101 offline Clang, KFD PM4, Python.

**Spec** [Approved design](../specs/2026-12-25-kfd-history-vocabulary-design.md)

## Global constraints

Use the fixed GGUFs, greedy verification, no input-specific routing, 15872 MiB headless, zero swap and unintended spill, KL ≤ 0.006 and Needle 3/3. Only keep changes that help on practical inputs.

## Review focus

1. A tie with different continuations must stop before the conflict.
2. A short overlapping occurrence must cap confidence.
3. A truncated chain must not imply uniqueness.
4. Invalid, repeated and out-of-range IDs must not displace useful rows.
5. The selector and target must receive original token IDs even for tail rows.

### Task 1: History arbitration

- [x] Extend `engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp`. For tied successors [7,8,9] and [7,8,10] assert `match.common_len == 2`. Check overlapping copies and 513 earlier windows. Check shared-path agreement and mismatch.
- [x] Run `ninja -C build-kfd-native test_kfd_wave_abcd_ports` and confirm the missing field.
- [x] In `kfd_df2_wave_bc.hpp` extend `OnlineSuffixIndex::find` and `HybridDraftArbitrator::decide` with a bounded common prefix and last verified distance. Pass its depth and score in `strata_glimmer_kfd.cpp`.
- [x] Rebuild and run the native test, then measure the unchanged HSACOs with the new runner. Save the isolated result.

### Task 2: Sliced draft head

- [x] In the same test suite exercise a sorted map of distinct 16-row tiles, invalid IDs, full vocabulary, tail saturation and slot-to-token round trips. Confirm failure before adding the map.
- [x] Build the map in `kfd_df2_wave_bc.hpp` from the prompt. Wire it in `kfd_df2_speculative.hpp` and `strata_glimmer_kfd.cpp` once per request. In `engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip` read mapped Q6_K tiles and translate winning slots before selector scoring.
- [x] Run both C++ suites and `ninja -C build-kfd-native-hsaco glimmer_hsaco_offline`. Compare slice and contiguous runs holding history fixed.

### Task 3: Real workload gates and record

- [x] In `docs/bench-results/kfd-history-vocabulary-20261225/` save matched reports from `tools/kfd_unified_bench.py --variant prefill64 --include-wrap`, repeated auto-width practical tasks and multi-round committed-row logits. Check aligned tokens and KL separately.
- [x] Reject regressions with a replay patch. Record provenance, measured results, outstanding risks and the next experiment in the ledgers and `docs/NEXT_ACTION.md`.
- [x] Run `python3 tools/ci_hardware_free_all.py --quick` and `git diff --check`. Review changes against the spec before handoff.

# R21 Lane 07: Bounded-Probe Exact PLE Window Deduplication

**Target:** `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, Q8_0 Direct PLE, ROCm 10.2)  
**Track:** Track A Exact (`Delta-KLD = 0.0`, Pillars #1 & #7)  
**Date:** 2026-12-16  
**Status:** Standalone C++20 implementation and bit-exact unit verification complete (default-OFF pending physical RX 7800 XT A/B gate)

## 1. Objective

Per-Layer Embedding (PLE) lookups execute 16 n-gram head gathers per token (`16 * T` total row reads for a window of `T` tokens). During speculative decode verification windows (`T >= 2`) and prompt tails, recurring morphemes, Japanese particles, code indentation, and syntactic boilerplate frequently request identical `(table_id, row_key)` rows across tokens within the same window.

`PleWindowDedupTable` deduplicates `(table_id, row_key)` pairs across all `16 * T` requests before CPU/PCIe row gathering, emitting:
- A compact `unique_reads` list of deduplicated `(table_id, row_key)` entries.
- An `inverse_map` of length `16 * T` mapping each logical `(token, head)` slot back to its index in `unique_reads`.
- Exact read-count and byte accounting (`PleWindowDedupStats`) relative to naive `16 * T` gathers.

## 2. Design & Hard Invariants

- **Exact Key Equality (`Delta-KLD = 0.0`):** Deduplication compares the full composite `PleRowKey{table_id, row_key}` (`operator==`), never hash-only equality. For every slot `i < 16 * T`, `unique_reads[inverse_map[i]] == window_keys[i]` holds unconditionally, guaranteeing bit-exact row reconstruction (`std::memcmp == 0`).
- **Bounded Linear Probe (`<= 8` probes) + Safe Fallback:** Open addressing uses a power-of-two table (`TableCapacity >= 2 * MaxTokens * 16`, load factor `<= 0.5`) with a SplitMix64 mixer and linear probing strictly clamped to `clamp(cfg.max_probes, 1, 8)`. If all probed slots hold distinct keys, the entry is appended directly to `unique_reads` without evicting or aliasing any existing slot (`probe_limit_fallbacks++`), guaranteeing bounded worst-case lookup latency and zero silent corruption.
- **Zero Dynamic Heap Allocation on Hot Path:** `PleWindowDedupTable` stores `slots_`, `unique_reads_`, and `inverse_map_` in fixed-capacity `std::array` arenas. Per-window reset uses an `O(1)` generation stamp (`generation_`), avoiding full-table `memset` on every decode step.
- **Strict Default-OFF & Hygiene:** `PleWindowDedupConfig{}.enabled` is `false` by default (enforced via `static_assert`), performing an exact 1:1 passthrough when disabled or when `T < min_window_tokens` (`min_window_tokens >= 2`). The header contains zero `std::getenv` / `getenv` calls and zero unchecked DPP flags.

## 3. Verified Gather Reduction Metrics

Compiled and verified with `g++ -std=c++20 -O2 -Wall -Wextra -Werror` (exit code `0`, zero warnings, `Delta-KLD = 0.0` bit-exact `memcmp` across all cases, Q8_0 Direct PLE row size = `272` bytes = 8 Q8_0 blocks × 34 B):

| Workload | Window `T` | Naive Reads (`16*T`) | Unique Reads | Dedup Hits | Gather Reduction | Bytes Saved (272 B/row) | Max Probes | Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Japanese Speculative Window | 8 | 128 | 112 | 16 | 12.50% | 4,352 B | 2 | 0 |
| Japanese Prompt Tail | 16 | 256 | 200 | 56 | 21.88% | 15,232 B | 3 | 0 |
| Japanese Long Tail | 32 | 512 | 264 | 248 | 48.44% | 67,456 B | 3 | 0 |
| Code Speculative Window | 8 | 128 | 124 | 4 | 3.12% | 1,088 B | 3 | 0 |
| Code Prompt Tail | 16 | 256 | 208 | 48 | 18.75% | 13,056 B | 3 | 0 |
| Code Long Tail | 32 | 512 | 356 | 156 | 30.47% | 42,432 B | 3 | 0 |
| Adversarial All-Collide (`p<=8`) | 4 | 64 | 28 | 36 | 56.25% | 9,792 B | 8 | 20 |
| Adversarial All-Collide (`p<=4`) | 4 | 64 | 44 | 20 | 31.25% | 5,440 B | 4 | 40 |

## 4. Physical RX 7800 XT A/B Promotion Gate

`PleWindowDedupConfig::enabled` MUST remain `false` by default until all of the following pass on the physical RX 7800 XT (`gfx1101`, Ubuntu 24.04.5 LTS, ROCm 10.2, `STRATA_HIP_SAFE_CAP_MIB=15872`):

1. **Bit-Exactness (`Delta-KLD = 0.0`):** Paired greedy/logprob comparison on Japanese and code prompts with speculative decode (`T = 4, 8`) and prompt tail (`T = 16, 32`) produces `0.0` KL divergence and identical token sequences.
2. **Zero Spill & Alignment Invariants:** `0-SSD` unintended spill verified under `STRATA_HIP_SAFE_CAP_MIB=15872`; `audit_shared_align.py` reports `P0=0 P1=0 P2=0`.
3. **Paired Latency / Throughput Win:** Net positive improvement (or neutral within noise floor on `T = 2..4`, strictly positive on `T >= 8` repetitive Japanese/code windows) in end-to-end tok/s and CPU/PCIe PLE gather microseconds over at least 5 alternating A/B trials without increasing p99 decode step latency.
4. **Zero Heap / Zero Env Regression:** Static audit confirms zero new heap allocations on the decode hot path, zero `getenv` calls, and zero unchecked DPP flags.

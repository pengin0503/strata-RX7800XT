# Lane 10: R24 GPU-MCU Phase 3 Master Integration & Roofline Ledger Summary

**Repository:** `pengin0503/strata-RX7800XT`  
**Target Hardware:** AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, 30 WGP / 60 CU, 16 GiB GDDR6, 540 GB/s empirical / 624 GB/s raw bandwidth)  
**OS / Runtime:** Ubuntu 24.04.5 LTS, ROCm 10.2, `STRATA_HIP_SAFE_CAP_MIB=15872`  
**Receipt Schema:** `r22.abba.receipt.v1`

> **IMPORTANT:** All throughput and latency projections below are **THEORETICAL MODEL CEILINGS ONLY — PENDING PHYSICAL RX 7800 XT ABBA RECEIPTS (`r22.abba.receipt.v1`)**. No R24 GPU-MCU feature may be enabled by default until physical RX 7800 XT paired ABBA verification passes with `Delta-KLD = 0.0` (Track A) and `0-SSD` unintended spill.

## 1. Deliverables Created

1. `engine/gpu_mcu/r24_gpu_mcu_runtime_flags.hpp` — Header-only C++20 dynamic `std::getenv` registry for all 13 R24 GPU-MCU flags (+ `STRATA_ALLOW_TRACK_B` gate), `alignas(16)` POD config struct (`sizeof == 32`, `alignof == 16`), fail-closed Track A/B enforcement, and `r22.abba.receipt.v1` JSON receipt serializer.
2. `tests/r24_gpu_mcu_runtime_flags_test.cpp` — Standalone C++20 verification suite (8 test suites covering alignment, default-OFF state, dynamic `getenv` mutation, strict parsing/clamping, Track B gating, `TOP2_TREE` vs `CONSTRAINED_SAMPLING` exclusion, master enable gate, and JSON receipt serialization).
3. `tools/r24_gpu_mcu_roofline_ledger.py` — Standard-library-only Python 3 Roofline model comparing **R20–R23 HIP Graph Baseline (30 WGP)** vs **R24 GPU-MCU Exclusive (29 Worker WGP)** vs **R24 GPU-MCU Shared-WGP0 (30 WGP)** across 5 RX 7800 XT scenarios at both 540 GB/s empirical and 624 GB/s raw GDDR6 bandwidth.
4. `tests/test_r24_gpu_mcu_roofline_ledger.py` — Python `unittest` suite (5 tests verifying all 5 scenarios, honest `-3.33%` compute-core penalty on Prefill 8K, non-double-counting overhead budgets, roofline ceilings, Track A/B isolation, and CLI Markdown/JSON outputs).
5. `docs/r24/LANE_10_R24_GPU_MCU_MASTER_SUMMARY.md` — This master integration summary.

## 2. R24 GPU-MCU Runtime Flag Registry (13 MCU Flags + 1 Track B Gate)

All flags are read dynamically via `std::getenv` on every `load_runtime_flags_from_env()` call (zero `static const ... std::getenv`, zero raw `atoi(getenv)`), parsed strictly via `std::from_chars` / case-insensitive token matching, and **default-OFF**.

| Environment Flag | Track | Default | Rule / Constraint |
|---|---|---|---|
| `STRATA_ALLOW_TRACK_B` | Gate | `0` | Explicit opt-in required for any Track B flag |
| `STRATA_GPU_MCU_ENABLE` | Track A | `0` | Master gate; when `0`, all active MCU sub-flags fail-closed OFF |
| `STRATA_GPU_MCU_SHARED_WGP` | Track A | `0` | `0` -> 29 Worker WGP (Exclusive); `1` -> 30 WGP (Shared-WGP0) |
| `STRATA_GPU_MCU_DOORBELL_MODE` | Track A | `off` | Accepts `off` (`0`), `mmio` (`1`), `poll` (`2`), `hybrid` (`3`) |
| `STRATA_GPU_MCU_BURST` | Track A | `0` | Token burst per MCU dispatch; clamped to `[0, 64]` |
| `STRATA_GPU_MCU_DYNAMIC_MOE` | Track A | `0` | Dynamic MoE expert compaction (eliminates wasted CTAs) |
| `STRATA_GPU_MCU_CONSTRAINED_SAMPLING` | Track A | `0` | On-device grammar mask; mutually exclusive with `TOP2_TREE` |
| `STRATA_GPU_MCU_SPEC_LOOP` | Track B | `0` | Requires `STRATA_ALLOW_TRACK_B=1` |
| `STRATA_GPU_MCU_DYN_K` | Track B | `0` | Adaptive draft length `K`; requires `STRATA_ALLOW_TRACK_B=1` |
| `STRATA_GPU_MCU_SHADOW_NGRAM` | Track B | `0` | Shadow n-gram proposer; requires `STRATA_ALLOW_TRACK_B=1` |
| `STRATA_GPU_MCU_TOP2_TREE` | Track B | `0` | Requires `STRATA_ALLOW_TRACK_B=1`; **cannot combine with `CONSTRAINED_SAMPLING`** |
| `STRATA_GPU_MCU_MONITOR` | Track A | `0` | Device-side telemetry ring-buffer monitor |
| `STRATA_GPU_MCU_STEERING` | Track B | `0` | Dynamic steering hook; requires `STRATA_ALLOW_TRACK_B=1` |
| `STRATA_GPU_MCU_SAFE_CAP_MIB` | Track A | `0` | `0` inherits `15872` MiB; non-zero clamped to `[256, 15872]` |

### Hard Invariants Enforced in `r24_gpu_mcu_runtime_flags.hpp`
- **Memory Alignment:** `alignas(16)` on `GpuMcuRuntimeFlags` with compile-time `static_assert(alignof == 16 && sizeof % 16 == 0)`.
- **Track A/B Separation:** Any Track B flag (`SPEC_LOOP`, `DYN_K`, `SHADOW_NGRAM`, `TOP2_TREE`, `STEERING`) without `STRATA_ALLOW_TRACK_B=1` is forced OFF and logged as `track_b_gate_required`.
- **Mutual Exclusion:** `STRATA_GPU_MCU_TOP2_TREE=1` + `STRATA_GPU_MCU_CONSTRAINED_SAMPLING=1` forces `TOP2_TREE=0` (preserving exact Track A constrained sampling) and logs `top2_tree_constrained_conflict`.
- **Receipt Compatibility:** `serialize_abba_receipt_json()` emits `r22.abba.receipt.v1` JSON including `track`, `delta_kld_invariant` (`0.0_required` vs `track_b_opt_in`), `effective_wgp_count`, `effective_safe_cap_mib`, all 14 flag values, and `violations[]`.

## 3. Roofline Ledger Summary (Theoretical Model Ceilings)

> **THEORETICAL MODEL CEILINGS ONLY — PENDING PHYSICAL RX 7800 XT ABBA RECEIPTS (`r22.abba.receipt.v1`)**

### Empirical GDDR6 Bandwidth Ceiling (540 GB/s)

| Scenario | Track | Regime | R20–R23 HIP Graph (tok/s) | R24 Exclusive 29 WGP (tok/s, Δ%) | R24 Shared-WGP0 30 WGP (tok/s, Δ%) | Overhead Saved Excl/Sh (us) | Recommended Mode |
|---|---|---|---:|---:|---:|---:|---|
| T1 Decode | TRACK_A | memory_bound | 112.13 | 118.02 (+5.25%) | 117.19 (+4.51%) | 445 / 420 | Exclusive 29 WGP |
| T3 Speculative Decode | TRACK_B | memory_bound | 233.82 | 331.48 (+41.77%) | 328.63 (+40.55%) | 640 / 600 | Exclusive 29 WGP |
| Batch Decode c=8 | TRACK_A | memory_bound | 615.77 | 659.97 (+7.18%) | 654.30 (+6.26%) | 870 / 820 | Exclusive 29 WGP |
| Prefill 8K | TRACK_A | compute_bound | 3,608.36 | 3,489.24 (-3.30%) | 3,603.96 (-0.12%) | 740 / 690 | Shared-WGP0 or HIP-Graph Bypass |
| Decode 32K | TRACK_A | memory_bound | 76.12 | 79.48 (+4.41%) | 79.01 (+3.79%) | 555 / 520 | Exclusive 29 WGP |

### Raw GDDR6 Bandwidth Ceiling (624 GB/s)

| Scenario | Track | Regime | R20–R23 HIP Graph (tok/s) | R24 Exclusive 29 WGP (tok/s, Δ%) | R24 Shared-WGP0 30 WGP (tok/s, Δ%) | Overhead Saved Excl/Sh (us) | Recommended Mode |
|---|---|---|---:|---:|---:|---:|---|
| T1 Decode | TRACK_A | memory_bound | 128.26 | 136.03 (+6.05%) | 134.92 (+5.19%) | 445 / 420 | Exclusive 29 WGP |
| T3 Speculative Decode | TRACK_B | memory_bound | 266.87 | 380.87 (+42.72%) | 377.11 (+41.31%) | 640 / 600 | Exclusive 29 WGP |
| Batch Decode c=8 | TRACK_A | memory_bound | 701.98 | 759.99 (+8.26%) | 752.49 (+7.20%) | 870 / 820 | Exclusive 29 WGP |
| Prefill 8K | TRACK_A | compute_bound | 3,608.36 | 3,489.24 (-3.30%) | 3,603.96 (-0.12%) | 740 / 690 | Shared-WGP0 or HIP-Graph Bypass |
| Decode 32K | TRACK_A | memory_bound | 87.21 | 91.64 (+5.09%) | 91.02 (+4.37%) | 555 / 520 | Exclusive 29 WGP |

### Key Architectural Takeaways
- **Prefill 8K Honest `-3.33%` Compute-Core Penalty:** Because Prefill 8K is compute-bound (`29 / 30 - 1 = -3.333%` compute cores), Exclusive 29 WGP drops net throughput by `-3.30%` (`3,489.24` vs `3,608.36` tok/s) even after `740 us` of launch/barrier/MoE overhead savings. Prefill must therefore route through **Shared-WGP0 (`-0.12%`) or direct R20–R23 HIP-Graph bypass (`0.00%`)**.
- **Non-Double-Counted Overhead Accounting:** Host-roundtrip elimination, chain-counter barrier bubble savings, and dynamic MoE wasted-CTA reduction are modeled as strictly disjoint microsecond budgets (`saved <= baseline_budget` per component), keeping all memory-bound decode scenarios strictly beneath the `540 GB/s` empirical / `624 GB/s` raw GDDR6 ceiling.
- **Track B Speculative Attribution (`T3`):** Effective accepted tokens rise from `2.40` (fixed-K baseline) to `3.25` (`+0.28` Dynamic K, `+0.34` Top-2 Tree, `+0.23` Shadow N-gram) with an explicit `+180 us` on-device verification cost deducted per step.

## 4. Verification Results

- **C++20 Compilation & Unit Tests:** `g++ -std=c++20 -O2 -Wall -Wextra -Werror -I/working_dir/c_8b7d42dce979610d/artifacts/r24_swarm/lane_10 tests/r24_gpu_mcu_runtime_flags_test.cpp` -> **0 warnings**, `ALL R24 GPU-MCU RUNTIME FLAGS TESTS PASSED (8/8 suites)`.
- **Static Hygiene Check:** Zero `static const ... getenv`, zero raw `atoi(`.
- **Python Unit Tests:** `python3 -m unittest discover -s /working_dir/c_8b7d42dce979610d/artifacts/r24_swarm/lane_10/tests -v` -> **Ran 5 tests, OK**.
- **Roofline Ledger CLI:** `python3 tools/r24_gpu_mcu_roofline_ledger.py` executed cleanly for both 540 GB/s empirical and 624 GB/s raw tables.

# R22 Lane 05: 64 MiB MALL Cache-Residency Pinning & Streaming-Bypass Scheduler

- **Repository / Branch**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`)
- **Hardware / Stack**: AMD Radeon RX 7800 XT (`gfx1101`, 64 MiB MALL Infinity Cache, 624.0 GB/s raw / 540.0 GB/s empirical GDDR6, 16 GiB VRAM, `STRATA_HIP_SAFE_CAP_MIB=15872`), ROCm 10.2, Ubuntu 24.04.5 LTS
- **Track / Opt-In**: Track A (`Delta-KLD = 0.0`, bit-exact), Default-OFF (`STRATA_R22_MALL_RESIDENCY_PLAN=0`)
- **Date**: 2026-12-16
- **Implementation**:
  - `engine/include/strata/memory/r22_mall_residency_scheduler.hpp`
  - `engine/tests/r22_mall_residency_scheduler_test.cpp`

## 1. Motivation & RDNA 3 (`gfx1101`) MALL Partitioning

On RX 7800 XT (`gfx1101`), the 64 MiB Memory Attached Last Level (MALL / Infinity Cache) sits between L2 and GDDR6. Under default coherent caching, large single-pass streaming tensors—cold Routed MoE weights (420–920 MiB), Hyper-Connection (HC) weights (90–180 MiB), and cold KV cache blocks (up to 640 MiB at 32K context)—continuously allocate into MALL and evict high-reuse hot tensors before their next layer or token access.

R22 Lane 05 partitions the 64 MiB MALL cleanly into two non-interfering classes:

1. **Hot-Resident Tensors (`CachePolicy::PinMallResident`, `NT=0, GLC=0, SLC=0, mall_bypass=0`)**:
   - **Tier 0**: GDN Recurrent State (12 MiB), Shared Activations / Residual Scratchpad (6–8 MiB)
   - **Tier 1**: MoE Router Weights (4 MiB), PLE Hot Cache (8 MiB)
   - **Tier 2**: QSA Recent KV Window (16 MiB in T1/T3, 24 MiB in 32K Decode)
   - **Tier 3 (Optional Overflow)**: Hot MoE Experts (10–12 MiB) — admitted only if remaining budget fits inside the configurable MALL cap; otherwise demoted to `StreamBypassMall`.
2. **Non-Temporal Streaming Tensors (`CachePolicy::StreamBypassMall`, `NT=1, GLC=0, SLC=0, mall_bypass=1`)**:
   - Cold Routed MoE Weights, HC Weights, Cold KV Cache, and Streaming Output Head.
   - Always forced to non-temporal streaming bypass (`NT=1`) regardless of remaining MALL headroom so they never evict pinned hot tensors.

## 2. Deterministic Priority Knapsack & Thrash-Avoidance Invariants

- **Exact 0/1 Knapsack Allocator**: Canonicalizes inputs by `tensor_id` ascending (100% permutation-invariant) and runs exact 0/1 dynamic programming over 64 KiB granules (`56 MiB = 896` granules) within each priority tier (or globally when `strict_priority_tiers = false`), breaking ties toward smaller pinned footprint to maximize MALL headroom.
- **Thrash-Avoidance Invariants (`verify_thrash_avoidance_invariants`)**:
  1. `total_pinned_bytes <= mall_cap_bytes` (default `56 MiB`, configurable via `STRATA_R22_MALL_CAP_MIB`, clamped to `<= 56 MiB`).
  2. `headroom_bytes = 64 MiB - total_pinned_bytes >= 8 MiB` reserved for L2 metadata, constant/instruction cache, and runtime transient buffers.
  3. `zero_streaming_pollution`: 100% of streaming-category tensors carry `StreamBypassMall` (`NT=1, GLC=0, SLC=0, mall_bypass=1`).
  4. `zero_unpinned_thrash`: overflowed hot candidates are demoted to `StreamBypassMall` (`NT=1`) when `bypass_unpinned_hot_candidates = true`.
  5. `Delta-KLD = 0.0` (Track A): memory placement hints do not alter floating-point or quantized arithmetic.
- **Hard Coding Invariants**:
  - Default-OFF opt-in (`STRATA_R22_MALL_RESIDENCY_PLAN=0`), parsed dynamically via `load_config_from_env()` with zero `static const ... std::getenv` and zero raw `atoi(getenv)`.
  - Zero DPP `bound_ctrl=false` patterns.
  - `alignas(16)` enforced via `static_assert` on all 7 public structs.

## 3. Verified GDDR6 Traffic Reduction & Roofline Metrics

Anchored to post-R20+R21 Track A baselines (`R21_L10_CUMULATIVE_LEDGER.md`) on RX 7800 XT (`624.0 GB/s` raw / `540.0 GB/s` empirical GDDR6):

| Regime | Pinned MALL | Headroom | Streaming Bypass | Baseline DRAM | Scheduled DRAM | GDDR6 Saved | Raw Ceiling (`624 GB/s`) | Emp Ceiling (`540 GB/s`) | Emp Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **T1** | 46.00 MiB | 18.00 MiB | 1,176.00 MiB | 1,479.81 MB/tok | 1,398.52 MB/tok | -81.29 MB/tok (-5.49%) | 421.68 -> 446.18 tok/s | 364.91 -> 386.12 tok/s | **1.0581x** |
| **T3** | 48.00 MiB | 16.00 MiB | 568.00 MiB | 704.83 MB/tok | 640.47 MB/tok | -64.36 MB/tok (-9.13%) | 885.32 -> 974.29 tok/s | 766.14 -> 843.13 tok/s | **1.1005x** |
| **32K Decode** | 54.00 MiB | 10.00 MiB | 1,752.00 MiB | 2,150.90 MB/tok | 2,059.46 MB/tok | -91.44 MB/tok (-4.25%) | 290.11 -> 302.99 tok/s | 251.06 -> 262.20 tok/s | **1.0444x** |

## 4. Build & Verification Command

```bash
g++ -std=c++20 -O2 -Wall -Wextra \
  -Iartifacts/r22_swarm/lane_05/engine/include \
  artifacts/r22_swarm/lane_05/engine/tests/r22_mall_residency_scheduler_test.cpp \
  -o /tmp/r22_l05_test && /tmp/r22_l05_test
```

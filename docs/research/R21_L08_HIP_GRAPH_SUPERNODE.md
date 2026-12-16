# R21 Lane 08: 40-Layer HIP Graph Super-Node & Ring-Buffered Zero-Sync Completion Scheduler

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, ROCm 10.2, `STRATA_HIP_GRAPH=1`)
- **Track & Pillars**: Track A Exact (`Delta-KLD = 0.0`), Pillars #2 (Dispatch/Launch Overhead) & #8 (Host/Device Sync Elimination)
- **Date**: 2026-12-16
- **Header**: `engine/include/strata/core/r21_hip_graph_supernode_plan.hpp`
- **Test**: `engine/tests/r21_hip_graph_supernode_plan_test.cpp`

## 1. Problem Statement
R8 profiling identified a **~127 ms wall-vs-GPU interval gap** driven by:
1. **Per-kernel host-to-device launch gaps**: A 40-layer transformer/MoE decode round issues ~412 individual HIP kernel launches (`40 layers × 10 ops/layer + 12 head/tail ops`), incurring repeated host dispatch latency and stream queue bubbles.
2. **Per-round CPU/GPU sync barriers**: Synchronous `hipStreamSynchronize` calls between rounds stall CPU preparation of the next token/round until the GPU queue drains completely.

## 2. Design Overview

### 2.1 40-Layer Super-Node Graph Partitioning
`HipGraphSupernodeScheduler` partitions the 40-layer forward pass into fused HIP Graph super-nodes without altering any kernel math or tensor values (`Delta-KLD = 0.0`):
- **All-Resident Fast Path (0 cold PCIe DMA layers)**: Collapses all 40 layers + head/tail ops into **1 single super-node** (`[0, 40)`, 412 fused ops -> **1 graph submission/round**).
- **Cold-DMA Bounded Split Path**: Splits the graph **only** at cold PCIe DMA layer boundaries so every contiguous VRAM-resident run remains fused (e.g., 3 cold DMA layers `{7, 19, 31}` -> **4 super-node segments**: `[0,7)`, `[7,19)`, `[19,31)`, `[31,40)`, conserving all 412 ops). If cold DMA layers exceed `max_cold_dma_splits` (default `8`), the scheduler falls back to eager launch to prevent graph fragmentation.

### 2.2 Graph Cache Keying & Bounded LRU
To eliminate redundant HIP graph recaptures across steady-state decode rounds, captured topologies are indexed by:
```cpp
GraphCacheKey { width_t, kv_bucket, active_flags_mask }
```
Each cache entry also validates the 64-bit `cold_dma_mask` so topology changes trigger safe recapture rather than stale replay. Cache size is bounded (`max_cached_graphs = 64`) with LRU eviction.

### 2.3 Ring-Buffered Zero-Sync Completion Scheduler (`depth = 4`)
`RingCompletionBuffer` replaces per-round `hipStreamSynchronize` stalls with a 4-slot ring of pinned host completion markers/events:
- Normal pipelined rounds acquire the next `Free` or `Completed` slot with **0 blocking CPU/GPU syncs**.
- Non-blocking `poll_completions(gpu_completed_seq)` retires completed slots asynchronously.
- **Wrap-around safety**: If all 4 slots are still `InFlight` when wrapping back to `slot 0`, `acquire()` safely blocks to retire only that oldest slot before reuse, preventing overwrite of in-flight pinned completion memory.

### 2.4 Safety Rails
- **Default-OFF**: `HipGraphSupernodeConfig::enabled = false` until the physical RX 7800 XT A/B gate passes.
- **Zero env reads & zero unchecked DPP flags**: Pure explicit configuration struct; no `std::getenv`, no `atoi`, no inline DPP assembly.
- **Automatic Eager Fallback**: Transparently falls back to eager launch on capture failure (without poisoning the cache), dynamic shape miss (`width_t == 0`, `width_t > max_supported_width_t`, `kv_bucket > max_kv_bucket`), invalid layer index, or cold-DMA split budget overflow.

## 3. Modeled Launch-Boundary & Overhead Reduction

Modeled per-round host dispatch + sync overhead (`eager_launch = 12.5 us`, `graph_launch = 18.0 us`, `sync_barrier = 120.0 us`, `40 layers × 10 ops + 12 head/tail = 412 ops`):

| Mode | Cold DMA Layers | Launches / Round | Launch Reduction | Sync Barriers / Round | Modeled Host Overhead | Overhead Saved / Round |
|---|---:|---:|---:|---:|---:|---:|
| Eager Baseline | Any | 412 | 1.0x | 1 | 5,270.00 us | 0.00 us (0.0%) |
| Super-Node + Ring | 0 (All VRAM) | 1 | 412.0x | 0 | 18.00 us | 5,252.00 us (-99.66%) |
| Super-Node + Ring | 3 (`{7,19,31}`) | 4 | 103.0x | 0 | 72.00 us | 5,198.00 us (-98.63%) |

Across a 25-round decode burst, eliminating ~5.2 ms/round of host dispatch + sync stalls directly targets the ~127 ms wall-vs-GPU interval gap observed in R8.

## 4. Physical RX 7800 XT A/B Gate (Before Flipping Default-OFF -> ON)
Run paired A/B on Ubuntu 24.04.5 LTS, RX 7800 XT (`gfx1101`, ROCm 10.2, `STRATA_HIP_GRAPH=1`, `STRATA_HIP_SAFE_CAP_MIB=15872`):
1. **Exactness**: `Delta-KLD == 0.0` (bit-identical logits/tokens vs eager baseline across greedy + temperature probes).
2. **Memory**: `0-SSD` unintended spill; VRAM delta `<= 64 MiB` for 64 cached graph descriptors + 4 pinned completion slots.
3. **Latency & Throughput**: Measurable reduction in wall-vs-GPU interval gap (`>= 50%` gap reduction on all-resident decode) and net positive steady-state `tok/s` with zero regression on 3-cold-DMA rounds.
4. **Stability**: Zero ROCm 10.2 capture errors or ring-slot stalls over 10,000 consecutive decode steps including dynamic `width_t` and `kv_bucket` transitions.

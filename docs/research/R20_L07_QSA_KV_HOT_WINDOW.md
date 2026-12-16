# R20 Lane 07: Long-Context QSA 2-Tier KV Hot-Window Planner

**Target:** `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, 64 MiB MALL, 624 GB/s GDDR6, 10 QSA layers)  
**Tracks / Pillars:** Track A (Exact) + Track B (Opt-in INT8/Q4), Pillars #1, #4, #7  
**Date:** 2026-12-16

## 1. Bottleneck Analysis

Recorded S3 decode throughput beyond 32K context drops to **111.99 tok/s** (vs. **950 tok/s** target). Across the **10 QSA layers** (201.72 MB static weights), dense KV cache reads scale linearly with sequence length and rapidly saturate the 624 GB/s GDDR6 bus while thrashing the 64 MiB MALL:

- Reference QSA KV geometry: 10 layers, 4 KV heads, `head_dim = 128`, `page_tokens = 64`, BF16/FP16 (`128 KiB/page/layer`, `1.25 MiB/page` across all 10 QSA layers).
- At 32K context (512 pages), dense FP16 KV traffic is **640 MiB/token** (>1.02 ms/token on GDDR6 alone, capping decode well below 950 tok/s even before weight reads).
- At 128K (2,048 pages) and 512K (8,192 pages), dense FP16 KV traffic reaches **2.50 GiB/token** and **10.00 GiB/token**, making long-context decode strictly HBM-bandwidth-bound.

## 2. Architecture: Exact 2-Tier KV Page Partitioning

`QsaKvHotWindowPlanner` (`engine/include/strata/kernels/r20_qsa_kv_hot_window.hpp`) partitions `[0, total_pages)` into two strictly disjoint tiers:

1. **Tier 1 — MALL-Resident Hot Window (Exact Identity, Zero Indirection):**
   - **Tier 1a (Attention Sink):** `[0, sink_pages)` (default 4 pages = 256 tokens).
   - **Tier 1b (Recent Hot Window):** `[total_pages - recent_hot_pages, total_pages)` (default 32 pages = 2,048 tokens).
   - Total default hot footprint across all 10 QSA layers: `36 × 1.25 MiB = 45.00 MiB`, strictly within the **48 MiB** MALL budget (leaving 16 MiB of the 64 MiB MALL for active weights and activations). When `enforce_strict_mall_budget` is enabled, `sink_pages` is preserved first and `recent_hot_pages` is clamped to `max_hot_pages_for_mall(cfg) - sink_pages`.
2. **Tier 2 — Cold Indexed INT8/Q4 Pages:**
   - Strictly restricted to the middle interval `[sink_end, recent_start)` and sorted by ascending `page_id` with full deduplication (zero duplicate page reads).
   - **Track A (Exact Mode):** Retains every page in `explicit_indexer_selected_pages` with **zero dropped pages** (`dropped_selected_count == 0`). Falls back to dense coverage if no indexer scores are supplied.
   - **Track B (Opt-in Compressed Mode):** Bounds cold reads to `cold_topk_pages` (default 64 pages = 4,096 tokens) quantized in **INT8** (`68 KiB/page/layer` with FP16 per-32 scales) or **Q4** (`40 KiB/page/layer` with FP16 scale+min).

## 3. KV Bandwidth Reduction (10 QSA Layers, 4 KV Heads, `head_dim=128`, `page=64`)

| Context | Dense FP16 KV | Hot Tier (MALL) | Cold Tier (64p INT8) | Total Planned KV | Total Reduction | Off-Chip Cold-Only Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **32K** (512p) | 640.0 MiB | 45.0 MiB | 42.5 MiB | 87.5 MiB | **7.31×** | **15.06×** |
| **128K** (2,048p) | 2,560.0 MiB | 45.0 MiB | 42.5 MiB | 87.5 MiB | **29.26×** | **60.24×** |
| **512K** (8,192p) | 10,240.0 MiB | 45.0 MiB | 42.5 MiB | 87.5 MiB | **117.03×** | **240.94×** |

With Track B **Q4** cold pages (`25.0 MiB` across 10 layers for 64 pages) and a 32 MiB MALL cap (`25` hot pages = `31.25 MiB`), total KV traffic drops to **56.25 MiB** (**45.51×** at 128K; **182.04×** at 512K).

## 4. Hard Invariants & Physical Acceptance Gate

- **Default-OFF:** `QsaKvHotWindowConfig::enabled = false` by default; disabled mode emits an exact dense identity range with zero indirection.
- **Zero Environment Reads:** Zero `getenv` calls or static environment caches; all tuning is explicit struct state.
- **LDS Alignment Contract:** `QsaHotWindowRange`, `QsaColdPageDescriptor`, and `QsaLdsPageTileHeader` enforce `alignas(16)` and 16-byte multiple sizes via `static_assert` and runtime verification in `QsaKvInvariantChecker`.
- **Needle 3/3 Physical Acceptance Gate:** Before enabling by default on RX 7800 XT (`gfx1101`), paired A/B validation on physical hardware must pass:
  1. **Needle-in-a-Haystack 3/3** exact recall at 10%, 50%, and 85% depth across 32K, 128K, and 512K contexts (`missing_needle_count == 0`).
  2. **Track A Exact Parity:** `Delta-KLD = 0.0`, `dropped_selected_count == 0`, `duplicate_page_count == 0`, `0-SSD` unintended spill.
  3. **MALL & Throughput Win:** `hot_tier_bytes_all_layers <= mall_budget_bytes <= 64 MiB` and statistically significant paired S3 decode speedup over the 111.99 tok/s baseline.

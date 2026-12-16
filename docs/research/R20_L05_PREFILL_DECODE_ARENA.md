# R20 Lane 05: Prefill vs Decode VRAM Lifetime & Arena Separation Spec

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`) — AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB GDDR6, Ubuntu 24.04.5 LTS, ROCm 10.2)
- **Model**: `Swift-Qwen4-35B-A3B` (40 MoE layers × 256 routed experts, 30 GDN layers, 10 QSA full-attention KV layers)
- **Track & Pillars**: Track A Exact (`Delta-KLD = 0.0`), Pillars #1 & #3
- **Caps & Hard Invariants**:
  - Headless cap: **`15,872 MiB`** (`STRATA_HIP_SAFE_CAP_MIB=15872`)
  - Display cap: **`15,360 MiB`**
  - **`0-SSD` unintended spill**: `total_vram_mib <= cap_mib` and `vram_spill_mib = ssd_spill_mib = 0.0`
  - **Zero duplicate BF16**: `duplicate_bf16_mib == 0.0` (compact Decode Q8_0 slabs never coexist with persistent Prefill BF16 weight copies)
  - **Bounded Prefill Scoped View**: `4.0 <= prefill_scoped_view_mib <= 16.0` MiB (reused tile-by-tile during Prefill; released/recycled at Prefill exit)

## 1. Arena Separation & Lifetime Contract

| Arena | Lifetime | Contents | Compact Q8 Accounting |
|---|---|---|---|
| **Arena A — Persistent Decode Slabs** | Model load → unload | HC (40L), GDN (30L), Target Head + Final HC, QSA (10L), Shared Experts, Router, PLE projections, Norms/Conv | Single canonical representation (`HC Q8_0 = 342.66 MiB`, `GDN Q8_0 = 1,023.98 MiB`, `Other Trunk = 829.88 MiB`). Persistent BF16 duplicate = **`0.00 MiB`**. |
| **Arena B — Persistent State & INT8 KV** | Session / Context | Active GDN FP32 recurrent state (30L = `61.40 MiB`), INT8 Q8_0 KV cache (`10,880 B/tok`), LeanSparse Indexer (`16 + 40 × ctx/256K` MiB) | `85.00 MiB` @ 8K, `340.00 MiB` @ 32K, `1,360.00 MiB` @ 128K, `5,440.00 MiB` @ 512K. |
| **Arena C — Runtime & Scoped Prefill View** | Transient per-layer / per-batch | Base HIP runtime + activation workspace (`950.00 MiB`) + **Bounded Prefill Scoped View** (`8.0 MiB` for HC-only double-buffered `8192×260` BF16 tile; `16.0 MiB` for HC + tiled GDN unpack) | Strictly bounded to **`4–16 MiB`**; replaces `645.00 MiB` (HC) and `1,927.50 MiB` (GDN) persistent BF16 slabs. |
| **Arena D — Hot MoE Expert Cache** | Persistent LRU / pinned | Hot routed MoE experts (`1.1277 MiB/expert`, **`45.1094 MiB`** per `--expert-cache-slots` across 40 layers, max `256` slots/layer) | Absorbs all freed VRAM up to `min(256, floor((cap - non_expert) / 45.1094))` without ever exceeding `cap_mib`. |

### Exact Slab Savings vs Stock BF16

- **HC Compact Q8**: `645.00 - 342.66 - 8.00 (scoped view) = +294.34 MiB` net recovered (`+6` to `+7` `--expert-cache-slots` / layer, `+240` to `+280` total experts).
- **HC+GDN Compact Q8**: `(645.00 - 342.66) + (1,927.50 - 1,023.98) - 16.00 (scoped view) = +1,189.86 MiB` net recovered (`+26` to `+27` `--expert-cache-slots` / layer at 128K–512K, `+1,040` to `+1,080` total experts; saturates **100% resident MoE = 256/256 slots/layer** at 8K and 32K under both caps).

## 2. Exact MiB Residency Tables

### Headless Cap (`15,872 MiB`)

| Ctx | Mode | HC (MiB) | GDN (MiB) | INT8 KV (MiB) | Prefill View (MiB) | Non-Expert (MiB) | `--expert-cache-slots` | Recovered Slots/L | Total VRAM (MiB) | Free (MiB) | Spill (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | Stock BF16 | 645.00 | 1927.50 | 85.00 | 0.0 | 4516.03 | 251 | base | 15838.49 | 33.51 | 0.0 |
| 8K | HC Compact Q8 | 342.66 | 1927.50 | 85.00 | 8.0 | 4221.69 | **256** (100%) | +5 (+200 exp) | 15769.69 | 102.31 | 0.0 |
| 8K | HC+GDN Compact Q8 | 342.66 | 1023.98 | 85.00 | 16.0 | 3326.17 | **256** (100%) | +5 (+200 exp) | 14874.17 | 997.83 | 0.0 |
| 32K | Stock BF16 | 645.00 | 1927.50 | 340.00 | 0.0 | 4774.78 | 246 | base | 15871.69 | 0.31 | 0.0 |
| 32K | HC Compact Q8 | 342.66 | 1927.50 | 340.00 | 8.0 | 4480.44 | 252 | +6 (+240 exp) | 15848.00 | 24.00 | 0.0 |
| 32K | HC+GDN Compact Q8 | 342.66 | 1023.98 | 340.00 | 16.0 | 3584.92 | **256** (100%) | +10 (+400 exp) | 15132.92 | 739.08 | 0.0 |
| 128K | Stock BF16 | 645.00 | 1927.50 | 1360.00 | 0.0 | 5809.78 | 223 | base | 15869.17 | 2.83 | 0.0 |
| 128K | HC Compact Q8 | 342.66 | 1927.50 | 1360.00 | 8.0 | 5515.44 | 229 | +6 (+240 exp) | 15845.49 | 26.51 | 0.0 |
| 128K | HC+GDN Compact Q8 | 342.66 | 1023.98 | 1360.00 | 16.0 | 4619.92 | **249** | **+26 (+1,040 exp)** | 15852.16 | 19.84 | 0.0 |
| 512K | Stock BF16 | 645.00 | 1927.50 | 5440.00 | 0.0 | 9949.78 | 131 | base | 15859.11 | 12.89 | 0.0 |
| 512K | HC Compact Q8 | 342.66 | 1927.50 | 5440.00 | 8.0 | 9655.44 | 137 | +6 (+240 exp) | 15835.42 | 36.58 | 0.0 |
| 512K | HC+GDN Compact Q8 | 342.66 | 1023.98 | 5440.00 | 16.0 | 8759.92 | **157** | **+26 (+1,040 exp)** | 15842.10 | 29.90 | 0.0 |

### Display Cap (`15,360 MiB`)

| Ctx | Mode | HC (MiB) | GDN (MiB) | INT8 KV (MiB) | Prefill View (MiB) | Non-Expert (MiB) | `--expert-cache-slots` | Recovered Slots/L | Total VRAM (MiB) | Free (MiB) | Spill (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | Stock BF16 | 645.00 | 1927.50 | 85.00 | 0.0 | 4516.03 | 240 | base | 15342.28 | 17.72 | 0.0 |
| 8K | HC Compact Q8 | 342.66 | 1927.50 | 85.00 | 8.0 | 4221.69 | 246 | +6 (+240 exp) | 15318.60 | 41.40 | 0.0 |
| 8K | HC+GDN Compact Q8 | 342.66 | 1023.98 | 85.00 | 16.0 | 3326.17 | **256** (100%) | +16 (+640 exp) | 14874.17 | 485.83 | 0.0 |
| 32K | Stock BF16 | 645.00 | 1927.50 | 340.00 | 0.0 | 4774.78 | 234 | base | 15330.38 | 29.62 | 0.0 |
| 32K | HC Compact Q8 | 342.66 | 1927.50 | 340.00 | 8.0 | 4480.44 | 241 | +7 (+280 exp) | 15351.80 | 8.20 | 0.0 |
| 32K | HC+GDN Compact Q8 | 342.66 | 1023.98 | 340.00 | 16.0 | 3584.92 | **256** (100%) | +22 (+880 exp) | 15132.92 | 227.08 | 0.0 |
| 128K | Stock BF16 | 645.00 | 1927.50 | 1360.00 | 0.0 | 5809.78 | 211 | base | 15327.86 | 32.14 | 0.0 |
| 128K | HC Compact Q8 | 342.66 | 1927.50 | 1360.00 | 8.0 | 5515.44 | 218 | +7 (+280 exp) | 15349.28 | 10.72 | 0.0 |
| 128K | HC+GDN Compact Q8 | 342.66 | 1023.98 | 1360.00 | 16.0 | 4619.92 | **238** | **+27 (+1,080 exp)** | 15355.95 | 4.05 | 0.0 |
| 512K | Stock BF16 | 645.00 | 1927.50 | 5440.00 | 0.0 | 9949.78 | 119 | base | 15317.80 | 42.20 | 0.0 |
| 512K | HC Compact Q8 | 342.66 | 1927.50 | 5440.00 | 8.0 | 9655.44 | 126 | +7 (+280 exp) | 15339.22 | 20.78 | 0.0 |
| 512K | HC+GDN Compact Q8 | 342.66 | 1023.98 | 5440.00 | 16.0 | 8759.92 | **146** | **+27 (+1,080 exp)** | 15345.89 | 14.11 | 0.0 |

## 3. Verification Commands

```bash
python3 -m unittest -v tools/test_r20_prefill_decode_arena_planner.py
python3 tools/r20_prefill_decode_arena_planner.py --summary
python3 tools/r20_prefill_decode_arena_planner.py --cap-profile headless --ctx 512k --mode hc_gdn_compact_q8 --requested-slots 157
```

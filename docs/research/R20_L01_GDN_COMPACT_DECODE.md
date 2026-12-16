# R20 Lane 01: GDN 30-Layer Compact Decode Slab & Prefill/Decode Lifetime Split

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`)
- **Hardware / Stack**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB GDDR6, 624 GB/s peak, 64 MiB MALL, 60 CUs, Wave32), ROCm 10.2, Ubuntu 24.04.5 LTS
- **Track / Pillars**: Track A Exact (`Delta-KLD = 0.0`), Pillars #1 (Decode Bandwidth), #3 (Representation-Lifetime Split), #7 (Strict Admission & Atomic Rollback)
- **Default State**: **OFF** (`GdnCompactDecodeConfig::enabled = false`) until physical RX 7800 XT paired A/B passes.

## 1. Bottleneck & Exact Logical Byte Accounting

After R18, the 30 GDN layers (`in_proj_qkvz`, `in_proj_ba`, `out_proj`) are the #1 remaining decode bandwidth bottleneck at **641,138,688 B/token** (28.8% of post-HC decode read traffic) when materialized as persistent BF16 weights.

Each GGUF `Q8_0` block stores 32 weights in **34 bytes** (2 B IEEE 754 `binary16` scale `d` + 32 B `int8` quants `qs[32]`), versus **64 bytes** for 32 BF16 weights (`32 * 2 B`).

| Metric | R18 BF16 Decode | R20 Compact Q8_0 Decode | Exact Delta |
| :--- | ---: | ---: | ---: |
| Elements per token (30 GDN layers) | 320,569,344 | 320,569,344 | 0 |
| Q8_0 blocks (32 elem/block) | 10,017,792 | 10,017,792 | 0 |
| Bytes per 32-weight block | 64 B | 34 B | -30 B (-46.875%) |
| Logical decode read (B/token) | 641,138,688 B | 340,604,928 B | **-300,533,760 B** |
| Logical decode read (MiB/token) | 611.44 MiB | 324.83 MiB | **-286.61 MiB** |
| Reduction ratio | — | `17 / 32` (`53.125%`) | **`15 / 32` (`46.875%`)** |
| Ideal GDDR6 time saved @ 624 GB/s | 1.027 ms/tok | 0.546 ms/tok | **-0.482 ms/tok** |
| Effective GDDR6 time saved @ ~500 GB/s | 1.282 ms/tok | 0.681 ms/tok | **-0.601 ms/tok** |

## 2. Bit-Exactness Proof (`Delta-KLD = 0.0`)

For every finite FP16 scale $d \in \mathbb{F}_{16}$ and every quantized weight $q \in [-128, 127]$:

1. $d$ has an 11-bit significand and exponent in $[-24, 15]$; $q$ has at most an 8-bit magnitude.
2. The exact real product $d \cdot q$ requires at most $11 + 8 = 19 \le 24$ significand bits and lies in $\{0\} \cup [2^{-24}, 65504 \times 128]$, strictly within IEEE 754 `binary32` normal range $[2^{-126}, 2^{128})$.
3. Therefore `float prod = fp16_to_fp32(d) * static_cast<float>(q)` is **mathematically exact** (zero intermediate rounding, zero double-rounding), and `fp32_to_bf16_rne(prod)` produces the exact IEEE 754 round-to-nearest-even BF16 bit pattern.
4. Exhaustively verified in `r20_gdn_compact_decode_test.cpp` across all $63{,}488 \times 256 = 16{,}252{,}928$ finite `(FP16, int8)` pairs against an independent `double`-precision RNE oracle with **0 mismatches**.

## 3. Prefill / Decode Representation-Lifetime Split

To avoid holding both a 340.6 MB Q8_0 slab and a 641.1 MB BF16 copy in 16 GiB VRAM:

- **Decode lifetime (`ExecutionPhase::Decode`)**:
  - Reads `GdnCompactDecodeSlab::decode_view(layer, proj)` directly from the contiguous `Q8_0` slab (`in_proj_qkvz`, `in_proj_ba`, `out_proj`).
  - Zero persistent BF16 weight allocation; saves **286.61 MiB** of decode read traffic per token and eliminates **611.44 MiB** of duplicate persistent BF16 weight residency.
- **Prefill lifetime (`ExecutionPhase::Prefill`)**:
  - Uses `GdnPrefillScopedTileMaterializer` backed by a **single reusable BF16 scratch tile** (`prefill_tile_rows * max_cols * 2 B`, e.g., `128 * 4096 * 2 B = 1.00 MiB`).
  - `ScopedBf16TileView` enforces an RAII single-active-tile invariant so Prefill GEMMs consume exact BF16 tiles on demand without duplicating persistent BF16 weights across the 30 GDN layers.

## 4. Strict Admission Validator & Hard Invariants

Before `GdnCompactDecodeSlab::try_admit_and_publish(...)` exposes any decode pointer:

1. **Default-OFF gate**: Returns `DisabledByConfig` when `config.enabled == false`.
2. **Shape & bounds gate**: Requires exact `expected_gdn_layers * 3` unique `(layer, projection)` descriptors, `rows > 0`, `cols > 0`, `cols % 32 == 0`, and in-bounds slab/reference spans.
3. **Nonfinite scale gate**: Rejects all 2,048 nonfinite FP16 patterns (`+Inf`, `-Inf`, `qNaN`, `sNaN`) with `NonFiniteScale`.
4. **Single-bit BF16 parity gate**: Dequantizes every `Q8_0` block with `dequantize_q8_0_block_to_bf16_rne` and compares all 16 bits against reference BF16 weights; any 1-bit mismatch returns `BitMismatch` with exact `(layer, projection, block, element)` coordinates.
5. **Atomic rollback**: Any validation failure calls `rollback()`, withdrawing all published pointers so corrupt or partially validated slabs are never observable.
6. **Project hard invariants**:
   - Zero `static const ... std::getenv` and zero raw `atoi(getenv)`.
   - All LDS/shared staging structs (`GdnCompactLdsTileHeader`, `GdnQ8BlockLdsStaging`) carry `alignas(16)` with `static_assert` enforcement (`audit_shared_align.py` `P0=0 P1=0 P2=0`).

## 5. Physical RX 7800 XT A/B Acceptance Gate

The flag remains **default OFF** until a paired A/B run on the physical RX 7800 XT (`gfx1101`, ROCm 10.2, Ubuntu 24.04.5, `STRATA_HIP_SAFE_CAP_MIB=15872`) passes all gates:

1. **Exactness (`Delta-KLD = 0.0`)**: Bit-identical greedy decode token stream and `0.0` KLD across prompt suite (`128`, `1024`, `4096` context).
2. **Zero Spill (`0-SSD`)**: Peak VRAM strictly `<= 15872 MiB` with zero host/SSD paging and verified persistent VRAM reduction when BF16 GDN copies are dropped.
3. **Decode Speedup**: Median GDN projection decode kernel time reduced by `>= 25%` (consistent with `46.875%` logical byte reduction) and positive end-to-end decode tok/s uplift across 5+ paired repeats.
4. **Prefill Neutrality**: Prefill TTFT regression `<= 1.0%` using the single scoped BF16 tile materializer (`prefill_tile_rows = 128`).
5. **Static & Runtime Hygiene**: `audit_shared_align.py` reports `P0=0 P1=0 P2=0`; zero HIP illegal address / wave stall faults across a 30-minute soak test.

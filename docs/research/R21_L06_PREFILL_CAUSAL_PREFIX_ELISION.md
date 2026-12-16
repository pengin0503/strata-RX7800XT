# R21 Lane 06: Prefill Causal Tile Elision & Exact Prefix Block Reuse

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, 60 CUs, Wave32, 64 MiB MALL, ROCm 10.2)
- **Track / Pillars**: Track A Exact (`Delta-KLD = 0.0`), Pillars #3, #7, #8
- **Date**: 2026-12-16
- **Header**: `engine/include/strata/prefill/r21_prefill_causal_prefix_elision.hpp`
- **Test**: `engine/tests/r21_prefill_causal_prefix_elision_test.cpp`

## 1. Mechanism & Exactness Invariants

1. **Pre-WMMA Strictly Upper-Triangular Tile Elision (`PrefillCausalTileScheduler`)**:
   - For a query chunk `[0, q_len)` at KV cache offset `kv_offset` (`kv_len = kv_offset + q_len`) and tile dimensions `(M_tile, N_tile)`:
     - A tile covering `q in [q_start, q_end)` and `k in [k_start, k_end)` has `abs_q_min = kv_offset + q_start`, `abs_q_max = kv_offset + q_end - 1`, `k_min = k_start`, `k_max = k_end - 1`.
     - **StrictlyFuture** (`k_min > abs_q_max`): zero valid causal pairs; elided before CTA launch and WMMA LDS/VGPR staging.
     - **FullUnmasked** (`k_max <= abs_q_min`): 100% valid causal pairs; executes unmasked WMMA inner loop.
     - **PartialDiagonal** (`k_min <= abs_q_max && k_max > abs_q_min`): applies exact causal mask.
   - Optional LPT (longest-row-first) Q-row ordering balances long causal rows across RX 7800 XT's 60 CUs to minimize tail-wave idle bubbles.
2. **Exact Token-ID Prefix Block Reuse (`PrefixBlockHashReusePlanner`)**:
   - Segments committed prompts into fixed `prefix_block_tokens` (default `256`) blocks with a chained 64-bit SplitMix64 rolling hash.
   - Hash equality is strictly a fast filter: every matching block undergoes mandatory element-wise `std::equal` token-ID verification against the cached block before reuse. Any hash collision halts prefix matching immediately, guaranteeing `Delta-KLD = 0.0`.
   - When a prompt matches 100%, `keep_min_one_suffix_token = true` retains the trailing block as suffix so final-token logits are always produced.
3. **Hard Safety Invariants**:
   - Explicit config struct `PrefillCausalPrefixElisionConfig` defaults **OFF** (`enable_causal_tile_elision = false`, `enable_prefix_block_reuse = false`).
   - Zero environment-variable reads and zero unchecked DPP flags.

## 2. Exact Tile & Attention WMMA FLOP Savings (`M_tile = 64, N_tile = 64`)

Attention WMMA GEMM FLOPs ($Q K^T + P V = 4 \cdot M_{\text{tile}} \cdot N_{\text{tile}} \cdot d$ per tile per head) scale linearly with launched tiles.

| Scenario | `q_len` | `kv_offset` | Rect Tiles | Active Tiles (`Full` + `Diag`) | Elided Future Tiles | Tile / Attn FLOP Savings |
|---|---:|---:|---:|---:|---:|---:|
| Cold 8K Prefill | 8,192 | 0 | 16,384 | 8,256 (8,128 + 128) | 8,128 | **49.61%** (1.98x) |
| Chunked 8K Suffix @ 16K | 8,192 | 8,192 | 32,768 | 24,640 (24,512 + 128) | 8,128 | **24.80%** vs chunk rect (**62.40%** vs 16K rect) |
| Cold 32K Prefill | 32,768 | 0 | 262,144 | 131,328 (130,816 + 512) | 130,816 | **49.90%** (2.00x) |
| Chunked 32K Suffix @ 40K | 32,768 | 8,192 | 327,680 | 196,864 (196,352 + 512) | 130,816 | **39.92%** vs chunk rect |
| Multi-turn 8K (75% prefix reuse) | 2,048 | 6,144 | 16,384 (full 8K) | 3,600 (3,568 + 32) | 12,784 total elided | **78.03%** vs 8K rect / **56.40%** vs 8K causal (+75% linear/MLP elision) |
| Multi-turn 32K (75% prefix reuse) | 8,192 | 24,576 | 262,144 (full 32K) | 57,408 (57,280 + 128) | 204,736 total elided | **78.10%** vs 32K rect / **56.29%** vs 32K causal (+75% linear/MLP elision) |

- At 8K/32K cold prefill, **98.45% / 99.61%** of active tiles are `FullUnmasked`, eliminating per-element causal mask instructions inside the WMMA loop.

## 3. Physical RX 7800 XT A/B Promotion Gate

Before flipping either `enable_causal_tile_elision` or `enable_prefix_block_reuse` from default-OFF to ON on `rx7800xt-opt`:

1. **Exactness Gate (`Delta-KLD = 0.0`)**:
   - Greedy argmax token-ID match = 100% across 8K cold, 32K cold, and 4-turn system-prompt reuse prompts; max logit L-inf diff $\le 10^{-5}$ (FP16/BF16 accumulation tolerance) and `Delta-KLD = 0.0`.
2. **Paired Physical A/B Throughput Gate (Ubuntu 24.04.5 LTS, ROCm 10.2, `gfx1101`)**:
   - Warmed-up paired A/B (`N >= 5` alternating runs, fixed clocks/power cap, `STRATA_HIP_SAFE_CAP_MIB=15872`):
     - Cold Prefill 8K / 32K: statistically significant tok/s gain toward **12,000 / 11,000 tok/s** with zero regression on short prompts (`<= 512` tokens).
     - Multi-turn Prefill (75% shared prefix): $\ge 2.5\times$ TTFT speedup on 8K and 32K turns.
3. **Memory & Audit Gate**:
   - `0-SSD` unintended spill, peak VRAM delta $\le 0$ MiB for causal tile elision, `audit_shared_align.py` `P0=0 P1=0 P2=0`.

# R20 Lane 02: Two-Level Hierarchical Cauchy-Schwarz Pruner for Q6_K Output Head

**Target:** `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, 16 GiB GDDR6, 624 GB/s, Wave32, 64 MiB MALL, ROCm 10.2)  
**Track:** Track A Exact (`Delta-KLD = 0.0`, Pillars #4, #7)  
**Date:** 2026-12-16  
**Status:** Host-verified C++20 reference & test suite (`default-OFF` until physical RX 7800 XT paired A/B passes)

## 1. Bottleneck & Exactness Guarantee

After R18, the **Target Output Head Q6_K** (`248,320 x 2,048`) is the #2 remaining decode bandwidth bottleneck:
- Row footprint: `(2,048 / 256) * 210 B = 1,680 B/row`
- Matrix footprint: `248,320 * 1,680 B = 417,177,600 B` (`+ final HC = 425,566,208 B/token`, **19.1%** of decode memory traffic)
- Minimum theoretical read time at 624 GB/s GDDR6 peak: `~0.669 ms/token` (`~0.78–0.85 ms/token` at realistic 80–85% sustained bandwidth).

For greedy argmax (`temperature = 0` or exact greedy verification), any block $b$ whose rows satisfy:
$$\max_{v \in b} \langle w_v, x \rangle \le \max_{v \in b} \|w_v\|_2 \cdot \|x\|_2 \cdot (1 + \epsilon_{\text{ulp}}) + \delta_{\text{abs}} < \text{best\_score}$$
cannot contain a row that beats or ties `best_score`. Skipping its Q6_K weight loads is mathematically exact (`Delta-KLD = 0.0`):

1. **Upward-Rounded Norms:** Both per-row $\|w_v\|_2$ (computed once in FP64 at load time) and per-token $\|x\|_2$ are rounded upward via `std::nextafter(val, +inf)` so stored FP32 bounds never underestimate the true L2 norm.
2. **Conservative FP32 ULP Margin:** For $K = 2,048$, worst-case FP32 accumulation rounding satisfies $\gamma_{2048} = \frac{2048 u}{1 - 2048 u} \approx 1.221 \times 10^{-4}$ ($u = 2^{-24}$). Default `ulp_safety_factor = 1.0005f` ($>4\times$ margin) plus `abs_safety_epsilon = 1.0e-5f` eliminates false pruning from rounding drift; config values below `1.0f` / `0.0f` are clamped.
3. **Strict Tie-Break & All-Negative Safety:** Pruning uses strict `<` (never `<=`), guaranteeing lowest-ID tie-breaking even if a higher-ID tied token is injected via warm-start. Because the upper bound is non-negative, `best_score <= 0` automatically prunes 0 blocks.
4. **Nonfinite Guard Fallback:** Any `NaN`/`Inf` in `hidden_state`, norm metadata, warm-start scores, or evaluated rows trips `nonfinite_guard = 1` and forces a full unpruned scan matching the brute-force 16-stripe contract.

## 2. Metadata Footprint

| Level | Granularity | Entry Count (`V = 248,320`) | Type | Footprint | Cache Residency |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Level 1 (Superblock) | 1,024 rows | 243 | FP32 | 972 B | L0 / L1 / LDS |
| Level 2 (Block) | 256 rows | 970 | FP32 | 3,880 B | L0 / L1 / LDS |
| **Total Metadata** | **2-Level** | **1,213** | **FP32** | **4,852 B** | **0.00116% of Q6_K head** |

- Built once at model load from dequantized Q6_K row norms via `HeadNormTable::build_from_row_norms` (no dense FP32 weight copy required).
- `4,852 B` fits entirely inside a single CU's L1 cache or LDS and adds zero measurable VRAM pressure (`0-SSD` spill invariant preserved).

## 3. Wave32 Dispatch & Reduction Contract (`gfx1101`, ROCm 10.2)

- **Record Layout (`alignas(16) ScoreIdGuard`, 16 B):**
  - `float score` (4 B, init `-inf`)
  - `uint32_t token_id` (4 B, init `UINT32_MAX`)
  - `uint32_t nonfinite_guard` (4 B, sticky bitwise OR across Wave32 lanes & 16 stripes)
  - `uint32_t stripe_mask` (4 B, lower 16 bits tracking stripe participation)
- **Phase 0 — Input Norm & MTP Warm-Start (1 Wave32):**
  - Compute upward-rounded $\|x\|_2$ across `K = 2,048` (64 elements/lane). If nonfinite, set fallback flag and launch standard unpruned Q6_K head kernel.
  - Evaluate up to `32` MTP draft / prior top candidate token IDs in 1 Wave32 to raise `running_best.score` before scanning bulk blocks.
- **Phase 1–2 — Hierarchical Pruned Q6_K Head Dispatch:**
  - Grid maps 1 workgroup (8 Wave32s = 256 threads, 1 row/thread or 8 rows/Wave32) per 256-row block (`970` logical blocks grouped into `243` superblocks of 4 blocks).
  - Wave0 reads `superblock_max_norms[b >> 2]` and `block_max_norms[b]` (broadcast via scalar SGPRs) and compares against the current global lower bound before issuing any `global_load_dwordx4` Q6_K weight loads.
  - Active blocks reduce lane winners via Wave32 LDS / `ds_bpermute` tree (`wave32_reduce_argmax`) into the 16-stripe `ScoreIdGuard` array (`reduce_16_stripes`), with **zero DPP `bound_ctrl=false` instructions**.
  - If any stripe reports `nonfinite_guard != 0`, host/device falls back to the unpruned reference kernel.
- **Hard Invariants Enforced:**
  - Zero `static const ... std::getenv`
  - Zero raw `atoi(getenv)`
  - Zero DPP `bound_ctrl=false`
  - Explicit `HeadNormPruneConfig` is **default-OFF** (`enabled = false`)

## 4. Physical RX 7800 XT A/B Acceptance Gate

Before flipping `enabled` or wiring into default opt-in presets on `rx7800xt-opt`, the HIP kernel implementation must pass all gates on physical hardware (Ubuntu 24.04.5 LTS, RX 7800 XT `gfx1101`, ROCm 10.2, `STRATA_HIP_SAFE_CAP_MIB=15872`):

1. **Exactness (`Delta-KLD = 0.0`):** `0` token mismatches and `0` logit mismatches against the unpruned Q6_K head across $\ge 10,000$ greedy decode tokens (coding, reasoning, multilingual, and long-context prompts), plus synthetic exact-tie, all-negative, and NaN/Inf injection tests.
2. **Memory & Alignment Safety:** `audit_shared_align.py` reports `P0=0 P1=0 P2=0`; `0-SSD` spill; peak VRAM delta $\le +1\text{ MiB}$.
3. **Performance Uplift (Paired A/B):**
   - Block skip rate $\ge 50\%$ on standard greedy decode with MTP warm-start ($\ge 40\%$ effective Q6_K head read bandwidth reduction).
   - End-to-end greedy decode throughput improvement $\ge +5\%$ (target $+7.5\%$ to $+12\%$ when combined with R18) on `gfx1101` with `p < 0.01` paired significance.
   - Worst-case overhead on flat/all-negative distributions (0% skipped) $\le 1.0\%$ vs. baseline.

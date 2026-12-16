# R22 Lane 03: Routed MoE Weight-Stationary Token-Group Packing & Dead-Expert Zero-Work Elision

**Target:** `pengin0503/strata-RX7800XT` — AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, Wave32, 60 CUs, 64 MiB MALL, 624 GB/s GDDR6)  
**Track:** Track A (`Delta-KLD = 0.0`, 0-ULP FP32 bit-exact parity, default-OFF opt-in via `STRATA_R22_MOE_TOKEN_GROUP_PACK=0`)  
**Date:** 2026-12-16  
**Deliverables:**
- `engine/include/strata/kernels/r22_moe_token_group_pack.hpp`
- `engine/tests/r22_moe_token_group_pack_test.cpp`
- `docs/research/R22_L03_MOE_TOKEN_GROUP_PACK.md`

## 1. Problem & Bottleneck on RX 7800 XT (`gfx1101`)

During multi-token speculative verification (`T = 3, 4, 6`) and prefill micro-batches (`T = 16, 32, 64`) on 128-expert or 256-expert top-8 routed MoE models:
1. **Redundant GDDR6 Expert Weight Streaming:** Naive per-token MoE dispatches `T * K` independent expert evaluations per layer. Whenever multiple tokens in a micro-batch route to the same expert `e`, that expert's `gate`, `up`, and `down` weight matrices (`~2.531 MiB/expert` at Q4_K_M 4.5 bpw for `d_model=2048, d_ff=768`) are re-streamed from GDDR6 once per token instead of once per batch.
2. **Dead-Expert Workgroup Waste:** Naive fixed-grid expert dispatch launches all `E` experts (`128` or `256`) per layer, wasting wave slots and dispatch overhead on inactive experts (`token_bitmask == 0`). On `T = 3..6`, 65%–93% of experts are completely inactive in every layer.

## 2. Architecture & Bit-Exact FP32 Contract (`Delta-KLD = 0.0`)

`r22_moe_token_group_pack.hpp` implements a deterministic two-stage contract in `strata::kernels`:

1. **Deterministic Packing & Dead-Expert Zero-Work Elision (`MoeTokenGroupPacker::build_plan`):**
   - Builds an exact `std::uint64_t expert_token_bitmask[E]` mapping each expert to the subset of tokens (`T <= 64`) selecting it, validating non-null inputs, range bounds `[0, E)`, and duplicate-free top-K routing per token.
   - Compacts only active experts (`token_bitmask != 0`) into `active_expert_list[0..active_expert_count)` in strict ascending `expert_id` order, with each `MoePackedGroupDescriptor` storing ascending `token_ids`, original routing `slot_ids`, and `router_weights`.
   - Inactive experts (`token_bitmask == 0`) are excluded from `active_expert_list`, incurring **zero** workgroup launches and **zero** GDDR6 weight reads.

2. **Weight-Stationary Execution with MALL-Resident Slot-Indexed Reduction (`run_packed_weight_stationary_moe_fp32`):**
   - Launches strictly `active_expert_count` workgroups per layer. Each workgroup loads each weight tile of `W_gate[e]`, `W_up[e]`, and `W_down[e]` **once** into VGPRs / 16-byte aligned LDS (`MoeTokenGroupLdsStaging`, `alignas(16)`, `sizeof % 16 == 0`) and reuses it across all `m = popcount(token_bitmask)` tokens in identical inner-loop `i`/`j` order.
   - Writes each `(token, slot)` result without atomics into a deterministic slot buffer `[T, K, d_model]` and reduces `k = 0..K-1` in exact router order.
   - For `d_model = 2048, K = 8` (FP32), the slot buffer is only `192 KiB` (`T=3`), `384 KiB` (`T=6`), and `4.0 MiB` (`T=64`)—well inside RX 7800 XT's **64 MiB MALL** (`0.3%`–`6.25%` of MALL).
   - Because both intra-expert dot products and cross-expert slot reductions execute in the exact same FP32 operation order as naive per-token MoE, output parity is **strictly bit-exact (`0 ULP`, `max_abs_diff = 0.0`, `Delta-KLD = 0.0`)**.

## 3. Hard Invariant Compliance

| Invariant | Status | Verification |
|---|---|---|
| Default-OFF opt-in (`STRATA_R22_MOE_TOKEN_GROUP_PACK=0`) | PASS | Dynamic runtime `is_r22_moe_token_group_pack_enabled()` tested across unset/`0`/`false`/`1`/`TRUE`/`on`/re-toggle |
| Zero `static const ... std::getenv` | PASS | No static caching of env pointers or booleans |
| Zero raw `atoi(getenv)` | PASS | Explicit byte-level parser `parse_r22_optin_flag()` |
| Zero DPP `bound_ctrl=false` | PASS | Zero DPP `bound_ctrl=false` patterns in code |
| `alignas(16)` on LDS & packed structs | PASS | `static_assert(alignof >= 16 && sizeof % 16 == 0)` on `MoeTokenGroupLdsStaging`, `MoePackedGroupDescriptor`, `MoeTokenGroupPackPlan` |
| Bit-exact FP32 parity (`Delta-KLD = 0.0`) | PASS | 30/30 matrix cases (`E ∈ {128, 256}`, `T ∈ {3, 4, 6, 16, 32}`, Uniform / Zipf-1.0 / Zipf-1.2): `0 ULP`, `max_abs_diff = 0.0`, `Delta-KLD = 0.0`, `dead_expert_launches = 0` |

## 4. Verified 40-Layer MoE Metrics (`g++ -std=c++20 -O2 -Wall -Wextra`)

Reference expert weight footprint: `d_model = 2048`, `d_ff = 768`, Q4_K_M (`4.5 bpw = 9/16 B/weight`) → **`2.531 MiB/expert`** (weight-read reduction `%` is invariant to quantization format).

### 4.1 128 Experts, Top-8, 40 MoE Layers

| Dist | T | Active/L | Weight-Read Red. (%) | Weight Reuse | Naive Per-Token (40L) | Packed Active (40L) | Saved vs Per-Token (40L) | Saved vs Full-Grid (40L) | Saved GDDR6 Read (MiB / 40L) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 3 | 22.90 | 4.58% | 1.05x | 960 | 916 | 44 | 4,204 | 111.4 |
| Uniform | 4 | 28.98 | 9.45% | 1.10x | 1,280 | 1,159 | 121 | 3,961 | 306.3 |
| Uniform | 6 | 40.85 | 14.90% | 1.18x | 1,920 | 1,634 | 286 | 3,486 | 723.9 |
| Uniform | 16 | 82.72 | 35.37% | 1.55x | 5,120 | 3,309 | 1,811 | 1,811 | 4,584.1 |
| Uniform | 32 | 110.95 | 56.66% | 2.31x | 10,240 | 4,438 | 5,802 | 682 | 14,686.3 |
| Uniform | 64 | 126.33 | 75.33% | 4.05x | 20,480 | 5,053 | 15,427 | 67 | 39,049.6 |
| Zipf-1.0 | 3 | 19.15 | 20.21% | 1.25x | 960 | 766 | 194 | 4,354 | 491.1 |
| Zipf-1.0 | 4 | 23.40 | 26.88% | 1.37x | 1,280 | 936 | 344 | 4,184 | 870.8 |
| Zipf-1.0 | 6 | 30.75 | 35.94% | 1.56x | 1,920 | 1,230 | 690 | 3,890 | 1,746.6 |
| Zipf-1.0 | 16 | 57.33 | 55.21% | 2.23x | 5,120 | 2,293 | 2,827 | 2,827 | 7,155.8 |
| Zipf-1.0 | 32 | 81.88 | 68.02% | 3.13x | 10,240 | 3,275 | 6,965 | 1,845 | 17,630.2 |
| Zipf-1.0 | 64 | 105.70 | 79.36% | 4.84x | 20,480 | 4,228 | 16,252 | 892 | 41,137.9 |
| Zipf-1.2 | 3 | 17.75 | 26.04% | 1.35x | 960 | 710 | 250 | 4,410 | 632.8 |
| Zipf-1.2 | 4 | 21.40 | 33.13% | 1.50x | 1,280 | 856 | 424 | 4,264 | 1,073.2 |
| Zipf-1.2 | 6 | 28.15 | 41.35% | 1.71x | 1,920 | 1,126 | 794 | 3,994 | 2,009.8 |
| Zipf-1.2 | 16 | 50.98 | 60.18% | 2.51x | 5,120 | 2,039 | 3,081 | 3,081 | 7,798.8 |
| Zipf-1.2 | 32 | 71.47 | 72.08% | 3.58x | 10,240 | 2,859 | 7,381 | 2,261 | 18,683.2 |
| Zipf-1.2 | 64 | 95.30 | 81.39% | 5.37x | 20,480 | 3,812 | 16,668 | 1,308 | 42,190.9 |

### 4.2 256 Experts, Top-8, 40 MoE Layers

| Dist | T | Active/L | Weight-Read Red. (%) | Weight Reuse | Naive Per-Token (40L) | Packed Active (40L) | Saved vs Per-Token (40L) | Saved vs Full-Grid (40L) | Saved GDDR6 Read (MiB / 40L) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 3 | 23.43 | 2.40% | 1.02x | 960 | 937 | 23 | 9,303 | 58.2 |
| Uniform | 4 | 30.65 | 4.22% | 1.04x | 1,280 | 1,226 | 54 | 9,014 | 136.7 |
| Uniform | 6 | 44.40 | 7.50% | 1.08x | 1,920 | 1,776 | 144 | 8,464 | 364.5 |
| Uniform | 16 | 101.72 | 20.53% | 1.26x | 5,120 | 4,069 | 1,051 | 6,171 | 2,660.3 |
| Uniform | 32 | 162.65 | 36.46% | 1.57x | 10,240 | 6,506 | 3,734 | 3,734 | 9,451.7 |
| Uniform | 64 | 222.53 | 56.54% | 2.30x | 20,480 | 8,901 | 11,579 | 1,339 | 29,309.3 |
| Zipf-1.0 | 3 | 19.55 | 18.54% | 1.23x | 960 | 782 | 178 | 9,458 | 450.6 |
| Zipf-1.0 | 4 | 24.75 | 22.66% | 1.29x | 1,280 | 990 | 290 | 9,250 | 734.1 |
| Zipf-1.0 | 6 | 33.98 | 29.22% | 1.41x | 1,920 | 1,359 | 561 | 8,881 | 1,420.0 |
| Zipf-1.0 | 16 | 68.88 | 46.19% | 1.86x | 5,120 | 2,755 | 2,365 | 7,485 | 5,986.4 |
| Zipf-1.0 | 32 | 107.80 | 57.89% | 2.37x | 10,240 | 4,312 | 5,928 | 5,928 | 15,005.2 |
| Zipf-1.0 | 64 | 151.97 | 70.32% | 3.37x | 20,480 | 6,079 | 14,401 | 4,161 | 36,452.5 |
| Zipf-1.2 | 3 | 18.15 | 24.38% | 1.32x | 960 | 726 | 234 | 9,514 | 592.3 |
| Zipf-1.2 | 4 | 22.38 | 30.08% | 1.43x | 1,280 | 895 | 385 | 9,345 | 974.5 |
| Zipf-1.2 | 6 | 30.30 | 36.88% | 1.58x | 1,920 | 1,212 | 708 | 9,028 | 1,792.1 |
| Zipf-1.2 | 16 | 58.23 | 54.51% | 2.20x | 5,120 | 2,329 | 2,791 | 7,911 | 7,064.7 |
| Zipf-1.2 | 32 | 87.30 | 65.90% | 2.93x | 10,240 | 3,492 | 6,748 | 6,748 | 17,080.9 |
| Zipf-1.2 | 64 | 126.80 | 75.23% | 4.04x | 20,480 | 5,072 | 15,408 | 5,168 | 39,001.5 |

## 5. Key Takeaways for Physical RX 7800 XT A/B Validation

- **Speculative Verification (`T = 3, 4, 6`):** Under realistic Zipf-1.0 / Zipf-1.2 routing, weight-stationary packing cuts GDDR6 MoE weight reads by **20.21%–41.35%** (`E = 128`) and **18.54%–36.88%** (`E = 256`), saving **450.6–2,009.8 MiB** of GDDR6 bandwidth per 40-layer verification step while eliding **3,890–9,514** dead-expert launches vs. full-grid dispatch.
- **Prefill Micro-Batches (`T = 16, 32, 64`):** Cuts GDDR6 MoE weight reads by **46.19%–81.39%** (up to **5.37x** weight reuse) and saves **5,986–42,191 MiB** per 40-layer micro-batch, while keeping the deterministic slot reduction buffer well inside the **64 MiB MALL**.
- **Rollout Gate:** Remains **default-OFF** (`STRATA_R22_MOE_TOKEN_GROUP_PACK=0`) until paired A/B testing on physical RX 7800 XT (`gfx1101`, ROCm 10.2) confirms end-to-end speedup with `Delta-KLD = 0.0`.

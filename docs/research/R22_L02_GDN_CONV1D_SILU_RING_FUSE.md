# R22 Lane 02: GDN Causal Depthwise Conv1d (k=4) + SiLU + Ring-Buffer Shift Fusion

- **Date:** 2026-12-16
- **Target:** `pengin0503/strata-RX7800XT` (AMD Radeon RX 7800 XT `gfx1101`, Wave32, 60 CUs, 64 MiB MALL)
- **Track:** Track A (Zero Quality Drift, `Delta-KLD = 0.0`, 0 ULP FP32 parity)
- **Opt-In Flag:** `STRATA_R22_GDN_CONV1D_RING_FUSE=0` (Default-OFF)
- **Header:** `engine/include/strata/kernels/r22_gdn_conv1d_silu_ring_fuse.hpp`
- **Test:** `engine/tests/r22_gdn_conv1d_silu_ring_fuse_test.cpp`

## 1. Motivation & Relationship to R21 Lane 01

R21 Lane 01 (`r21_gdn_state_vgpr_fusion.hpp`) fused the 30-layer Gated DeltaNet (GDN) recurrent state update $S_t$ into Wave32 VGPRs across speculative windows $T \in \{1, 3, 4, 6\}$. Immediately preceding that recurrence in every GDN layer is a causal depthwise 1D convolution (`d_conv = 4`, `d_inner = 4096` configurable) followed by `SiLU` and a 3-slot history shift.

In the unfused baseline, every speculative step $t \in [0, T-1]$ issues three separate launches per GDN layer (`Conv1d` -> `LinearStateShift` -> `SiLU`), materializing intermediate `conv_out` in DRAM, reloading weights/bias/history every step, and requiring a full `3 * d_inner` history snapshot copy whenever speculative verification partially accepts (`accepted < T`).

R22 Lane 02 collapses all three operations across all $T$ speculative steps into **1 fused Wave32 launch per GDN layer** (30 launches total per decode window) using a power-of-two ring buffer (`kRingCapacity = 16`, `kRingMask = 15`) with **exact O(1) rollback**.

## 2. Ring-Buffer Architecture & Exact O(1) Rollback

Each GDN layer maintains a ring buffer of shape `[16, d_inner]` and a committed scalar index `write_pos` $\in [0, 15]$.

- **Committed History Addressing:** Prior to a speculative window starting at `W = committed_write_pos`, the 3 logical history slots are `(W - 3) & 15`, `(W - 2) & 15`, and `(W - 1) & 15`.
- **Single-Pass VGPR Streaming:** Each Wave32 lane loads `h0, h1, h2`, `w0..w3`, and `bias` **once** (with `alignas(16)` LDS staging `GdnConv1dWeightTileLds` = 640 B, `GdnConv1dRingTileLds` = 1552 B). For each step $t = 0 \dots T-1$:
  1. Computes `conv = bias + h0*w0 + h1*w1 + h2*w2 + x[t]*w3` in exact deterministic FP32 order (`detail::conv1d_dot4_fp32`).
  2. Computes `y[t] = silu_fp32(conv)` immediately in VGPRs—zero intermediate `conv_out` DRAM traffic.
  3. Appends `x[t]` into ring slot `(W + t) & 15`.
  4. Shifts `(h0, h1, h2) <- (h1, h2, x[t])` purely in VGPRs.
- **Non-Aliasing O(1) Rollback Proof:** Because `kRingCapacity = 16 >= kConvHistoryLen (3) + kMaxSpecWindow (6) = 9`, writing speculative slots `W .. W + T - 1` never overwrites committed history `(W - 3) .. (W - 1)`. When verification returns `accepted` $\in [0, T]$, rolling back or committing is a single scalar update:
  ```cpp
  ring.write_pos = (checkpoint.committed_write_pos + accepted_steps) & kRingMask;
  ```
  This costs **0 DRAM bytes**, **0 launches**, and **0 memory copies** regardless of `accepted < T`.

## 3. Exact 30-Layer Traffic, Launch & MALL Accounting

Configured for 30 GDN layers, `d_conv = 4`, `d_inner = 4096`, FP32 (`sizeof(float) = 4`, bias enabled):

| Speculative Window (`T`) | Accepted (`accepted`) | Baseline DRAM (MiB) | Fused DRAM (MiB) | Saved DRAM (MiB) | DRAM Saved (%) | Baseline Launches | Fused Launches | Saved Launches |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 1 | 8.438 | 5.156 | 3.281 | 38.889% | 90 | 30 | 60 |
| 3 | 3 | 25.312 | 7.969 | 17.344 | 68.519% | 270 | 30 | 240 |
| 3 | 1 (rollback) | 28.125 | 7.969 | 20.156 | 71.667% | 300 | 30 | 270 |
| 4 | 4 | 33.750 | 9.375 | 24.375 | 72.222% | 360 | 30 | 330 |
| 4 | 2 (rollback) | 36.562 | 9.375 | 27.188 | 74.359% | 390 | 30 | 360 |
| 6 | 6 | 50.625 | 12.188 | 38.438 | 75.926% | 540 | 30 | 510 |
| 6 | 3 (rollback) | 53.438 | 12.188 | 41.250 | 77.193% | 570 | 30 | 540 |

- **Ring-Buffer State Footprint (30 layers, `R = 16`, `d_inner = 4096`, FP32):** `7.50 MiB` (**11.72%** of the RX 7800 XT's 64 MiB MALL), vs. `1.41 MiB` for linear 3-slot history.
- **Rollback Traffic:** `0 B` in fused path vs. `2.8125 MiB` (`30 * 6 * 4096 * 4 B`) per partial-accept window in the unfused linear baseline.

## 4. Hard Invariants & Verification Results

- **Default-OFF Opt-In:** `GdnConv1dRingFuseConfig{}.enabled == false` (`static_assert` enforced); `STRATA_R22_GDN_CONV1D_RING_FUSE=0` dynamically parsed via `load_gdn_conv1d_ring_fuse_config()` without `static const` caching or raw numeric conversions.
- **LDS Alignment:** `alignof(GdnConv1dWeightTileLds) == 16` (`640 B`), `alignof(GdnConv1dRingTileLds) == 16` (`1552 B`), both verified via `static_assert`.
- **Zero Unchecked DPP Flags:** No cross-lane DPP instructions are needed or emitted; depthwise Conv1d + SiLU is strictly lane-independent across Wave32.
- **Host Verification (`g++ -std=c++20 -O2 -Wall -Wextra`):**
  - **Cases Passed:** `134` (covering `T in {1, 3, 4, 6}`, all `accepted in [0, T]`, `d_inner in {77, 256, 4096}`, bias on/off, default-OFF fallback, 25-window deferred O(1) rollback wraparound stress test, and numerical edge cases).
  - **FP32 Elements Verified:** `1,253,934`
  - **Max ULP Error:** `0` (`Delta-KLD = 0.0`)

## 5. Promotion Gate (RX 7800 XT Hardware)

`STRATA_R22_GDN_CONV1D_RING_FUSE` remains default-OFF (`0`) until validated on the physical RX 7800 XT (`gfx1101`, Ubuntu 24.04.5 LTS, ROCm 10.2, `STRATA_HIP_SAFE_CAP_MIB=15872`) with:
1. Paired A/B decode throughput benchmark (`N >= 5` alternating runs, `T in {1, 3, 4, 6}`) confirming net latency reduction and `0-SSD` unintended spill.
2. End-to-end token-level `Delta-KLD = 0.0` verification against unfused Conv1d + SiLU + linear shift.

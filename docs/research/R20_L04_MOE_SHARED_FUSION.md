# R20 Lane 04: MoE Shared Expert + Routed Combine + Residual Add Epilogue Fusion

- **Repository / Branch**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`)
- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA 3, 60 CUs, Wave32, 64 MiB MALL, 16 GiB VRAM, ROCm 10.2)
- **Track / Pillars**: Track A Exact (`Delta-KLD = 0.0`), Pillars #2 (Kernel Fusion) & #8 (Pipeline Boundary Removal)
- **Date**: 2026-12-16
- **Header / Test**:
  - `engine/include/strata/kernels/r20_moe_shared_fusion_plan.hpp`
  - `engine/tests/r20_moe_shared_fusion_plan_test.cpp`

## 1. Problem Statement & Pipeline Boundaries

During single-token autoregressive decode (`batch_tokens = 1`) across a 40-layer MoE model with Shared Experts (`133.86 MB/token` weight footprint) and top-8 routed experts, the unfused post-MLP path executes three separate kernel launches per layer separated by two global-memory pipeline barriers:

1. **Kernel 1 (Shared Expert down-proj)**: Computes `shared_out[H]` and writes it to global memory.
2. **Barrier 1**: Synchronizes Shared Expert completion before downstream consumption.
3. **Kernel 2 (Routed MoE top-8 combine)**: Reads `routed_expert_outs[8][H]` and `routing_weights[8]`, accumulates weighted FP32 sum, and writes `routed_combined[H]` to global memory.
4. **Barrier 2**: Synchronizes Routed Combine completion before residual injection.
5. **Kernel 3 (Residual Add)**: Reads `residual_in[H]`, `shared_out[H]`, and `routed_combined[H]`, sums them, and writes `residual_out[H]`.

Across 40 layers, this introduces **120 launches**, **80 inter-kernel barriers** (40 shared-to-combine + 40 combine-to-residual boundaries), and **80 intermediate activation roundtrips** (`shared_out` write+read and `routed_combined` write+read per layer) per token.

## 2. Fused Epilogue Architecture & Eliminated Traffic

Fusing the Routed MoE weighted top-8 combine and Residual Add directly into the Shared Expert down-proj epilogue collapses the 3-kernel chain into **1 kernel per layer**:

| Metric (40 Layers, `batch_tokens = 1`) | Unfused (3 Kernels/Layer) | Fused Epilogue (1 Kernel/Layer) | Eliminated / Saved |
| :--- | ---: | ---: | ---: |
| Kernel launches / token | 120 | 40 | **80 launches (-66.7%)** |
| Inter-kernel barriers / token | 80 | 0 | **80 barriers (-100%)** |
| Shared-to-Combine boundaries / token | 40 | 0 | **40 boundaries** |
| Combine-to-Residual boundaries / token | 40 | 0 | **40 boundaries** |
| Intermediate activation traffic (`H=4096`, FP32) | 2,621,440 B (2.50 MiB) | 0 B | **2.50 MiB/token** |
| Intermediate activation traffic (`H=5120`, FP32) | 3,276,800 B (3.125 MiB) | 0 B | **3.125 MiB/token** |
| Intermediate activation traffic (`H=4096`, BF16/FP16) | 1,310,720 B (1.25 MiB) | 0 B | **1.25 MiB/token** |

Per layer, the eliminated intermediate logical activation traffic is:

$$\Delta B_{\text{layer}} = 4 \cdot B_{\text{tokens}} \cdot H \cdot \text{sizeof}(\text{act})$$

Eliminating these 80 global roundtrips per token also removes unnecessary cache-line churn from the 64 MiB MALL while the `133.86 MB/token` Shared Expert weight stream is active, and reduces HIP dispatch/barrier overhead on decode critical paths (complementing `STRATA_HIP_GRAPH=1`).

## 3. Exact Numerical Contract (`Delta-KLD = 0.0`)

Both the unfused 3-kernel baseline and the fused single-pass epilogue enforce identical IEEE-754 FP32 accumulation order:

1. Accumulate routed experts in ascending index order `k = 0 .. top_k - 1` via explicit `std::fmaf(w[k], routed[k, h], acc)` (matching `v_fma_f32` on `gfx1101`).
2. Add Shared Expert output to the incoming residual first: `with_shared = residual_in[h] + shared_out[h]`.
3. Add the routed sum last: `residual_out[h] = with_shared + acc`.

Because intermediate values remain in FP32 registers without intermediate narrowing or re-association, output parity is **bit-exact (0 ULP, 0 bit mismatches, `Delta-KLD = 0.0`)** across both single-layer edge cases (subnormals, `-0.0f`, catastrophic cancellation) and 40-layer chained residual streams.

## 4. gfx1101 Wave32 Occupancy/VGPR Guard & Hard Invariants

Per the R18 rule (*"A fusion that raises register pressure without removing critical-path work is not an improvement"*), `plan_moe_shared_fusion()` refuses fusion and falls back cleanly to the unfused path if any of the following fail:

- **Default-OFF Opt-In**: `MoeSharedFusionConfig::enabled` defaults to `false`. Zero `static const ... std::getenv` and zero raw `atoi(getenv)` exist anywhere in the implementation.
- **Zero Scratch Spills**: Any `projected_scratch_spill_bytes > 0` triggers `RejectedScratchSpill`.
- **VGPR & Wave32 Occupancy Budget**: Uses RDNA 3 `gfx1101` allocation granularity (`24` VGPRs, `1536` VGPRs/SIMD32, max `16` waves/SIMD32, `64 KiB` LDS/CU). Default guard enforces `aligned_vgprs <= 192` and `effective_waves_per_simd >= 8` (50% theoretical Wave32 occupancy floor).
- **R18 Critical-Path Guard**: Rejects any fusion that increases VGPRs (`extra_fusion_vgprs > 0`) when `critical_path_launches_removed_per_layer == 0`.
- **LDS Alignment Contract**: `MoeSharedFusionLdsTile` is `alignas(16)` with compile-time `static_assert` checks on alignment, member offsets, and 16-byte size multiplicity (`audit_shared_align.py` `P0=0 P1=0 P2=0`).

## 5. Physical RX 7800 XT A/B Acceptance Gate

Before promoting `MoeSharedFusionConfig::enabled` from default-OFF to an opt-in preset winner on physical RX 7800 XT (`gfx1101`, Ubuntu 24.04.5 LTS, ROCm 10.2, `STRATA_HIP_SAFE_CAP_MIB=15872`), the fused HIP kernel must pass all gates in a paired A/B run:

1. **Numerical Exactness**: `Delta-KLD == 0.0` (0 bit mismatches / 0 ULP on FP32 epilogue validation; identical greedy token stream on benchmark prompts).
2. **Compiler & Spill Audit**: `rocobjdump` / ISA metadata confirms `scratch_segment_size == 0`, `vgpr_count <= 192`, and `audit_shared_align.py` reports `P0=0 P1=0 P2=0`.
3. **Zero SSD / VRAM Spill**: `0-SSD` unintended spill and VRAM peak stays within `STRATA_HIP_SAFE_CAP_MIB=15872`.
4. **Measured Performance Gain**: Paired A/B decode benchmark shows statistically significant positive tok/s gain (or median per-token latency reduction across 40 layers) with no p99 regression; otherwise keep default-OFF.

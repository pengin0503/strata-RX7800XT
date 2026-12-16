# R21 Lane 04: Shared `Q8_1` Activation Reuse & Single-Pass `||x||_2` Fusion

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, Wave32, 40 layers, ROCm 10.2)
- **Track**: Track A Exact (`Delta-KLD = 0.0`)
- **Pillars**: #1 (Launch Overhead Reduction), #7 (Memory Traffic Reduction), #8 (Fused Exact Metadata)
- **Date**: 2026-12-16

## 1. Problem Statement

In the 40-layer decode pipeline (`N = 2048`), sibling linear projections that consume the exact same normalized hidden state `x_norm` independently launch `FP16/FP32 -> Q8_1` quantization kernels and re-read `x_norm` from global memory:

1. **Attention Pre-Norm (`40` sites)**: Q, K, V, and Indexer projections (`4` siblings).
2. **FFN Pre-Norm (`40` sites)**: Gate, Up, Shared Expert, and Router projections (`4` siblings).
3. **Final Norm (`1` site)**: Target Head `Q8_1` quantization plus a separate `||x||_2` scan for the R20 L02 pruner (`2` consumers).

Each duplicate pass issues an extra HIP kernel launch, re-reads `x_norm` from VRAM/L2, and (for layer sites) writes an identical `Q8_1` activation buffer.

## 2. Design & Single-Pass Wave32 Fusion

`SharedQ8ActQuantizer` (`engine/include/strata/kernels/r21_shared_q8_act_reuse.hpp`) executes **one** block-32 (`Wave32`) pass per norm site:

1. Reads `x_norm` once (FP16 or FP32) in 32-element Wave32 blocks (`64` blocks for `N = 2048`).
2. Computes block `amax`, `d = amax / 127.0f`, `qs[0..31]`, integer `q_sum`, `s = d * q_sum`, and IEEE-754 binary16 `d_f16`/`s_f16` into `alignas(16) BlockQ8_1` (48 bytes).
3. Simultaneously accumulates exact scale-normalized FP32 `||x||_2` (`global_amax * sqrt(sum((x/global_amax)^2))`), avoiding both FP32 square-overflow on saturated inputs (`±1e30`) and underflow-to-zero on subnormals (`denorm_min`).
4. Publishes an immutable `SharedQ8ActHandle` (`std::shared_ptr<const SharedQ8ActPayload>`) consumed by all sibling projections with zero re-quantization and zero re-reads of `x_norm`.

### Strict Invariants

- **Default-OFF**: `SharedQ8ActConfig::enabled` defaults to `false` (verified by `static_assert`).
- **Alignment**: `BlockQ8_1` is strictly `alignas(16)` with `sizeof(BlockQ8_1) == 48` (3 × 16B).
- **No Hidden State**: Zero environment variable reads (`getenv` / `std::getenv`) and zero unchecked DPP flags.
- **Bit-Exactness**: Identical `qs`, `d`, `s`, `d_f16`, `s_f16`, `q_sum`, and `||x||_2` vs. independent per-projection quantization (`Delta-KLD = 0.0`).

## 3. Launch & Global Memory Traffic Accounting (40 Layers, `N = 2048`)

| Norm Site | Sites | Baseline Launches | Optimized Launches | Eliminated Launches | Eliminated `x_norm` Reads |
|---|---:|---:|---:|---:|---:|
| Attention Pre-Norm (Q/K/V/Indexer) | 40 | 160 | 40 | 120 | 120 |
| FFN Pre-Norm (Gate/Up/Shared/Router) | 40 | 160 | 40 | 120 | 120 |
| Final Norm (Target Head + R20 L02 `\|\|x\|\|_2`) | 1 | 2 | 1 | 1 | 1 |
| **Total / Decode Token** | **81** | **322** | **81** | **241 (-74.84%)** | **241 (-74.84%)** |

- **Global `x_norm` read traffic saved (FP16, `4,096 B/vec`)**: `241 × 4,096 B = 987,136 B/token` (`0.941 MiB/token`).
- **Global `x_norm` read traffic saved (FP32, `8,192 B/vec`)**: `241 × 8,192 B = 1,974,272 B/token` (`1.883 MiB/token`).
- **Global `Q8_1` wire write traffic saved (`2,304 B/vec`, 240 redundant layer writes)**: `240 × 2,304 B = 552,960 B/token` (`0.527 MiB/token`).

## 4. Physical A/B Gate (RX 7800 XT `gfx1101`, ROCm 10.2)

Before enabling `SharedQ8ActConfig::enabled = true` by default in `rx7800xt-opt`, the integrated HIP path must pass all gates on physical hardware:

1. **Bit-Exactness Gate**: `0` differing bits across all `BlockQ8_1` fields (`qs`, `d`, `s`, `d_f16`, `s_f16`) and `||x||_2` against baseline across 1,024 decode tokens; **Delta-KLD = 0.000000**.
2. **Launch Count Gate**: `rocprofv3` / HIP dispatch counter confirms `>= 240` fewer quantization/norm dispatches per decode token across the 40 layers + final norm.
3. **Throughput & Latency Gate**: Median decode `tok/s` (`B=1`, `ctx=2048` and `ctx=8192`) is `>= +0.5%` faster with `p99` token latency non-regressing (`<= 1.00x` baseline).
4. **Memory & Rollback Gate**: Peak VRAM delta `<= +16 KiB` (single shared scratch buffer per active norm site); setting `SharedQ8ActConfig::enabled = false` restores bit-identical baseline dispatch graph with zero residual state.

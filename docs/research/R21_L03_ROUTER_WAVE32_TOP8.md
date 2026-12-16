# R21 Lane 03: Single-Wave32 Fused 256-Way Router Top-8 & Softmax Emitter

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, Wave32, 40 MoE layers, 256 experts, top-8, ROCm 10.2)
- **Track**: Track A Exact (`Delta-KLD = 0.0`), Pillars #4, #7, #8
- **Date**: 2026-12-16
- **Header**: `engine/include/strata/kernels/r21_router_wave32_top8_fuse.hpp`
- **Test**: `engine/tests/r21_router_wave32_top8_fuse_test.cpp`

## 1. Problem Statement

Across 40 MoE layers with 256 experts and top-8 routing, an unfused router path executes three distinct global-memory stages per layer:
1. Full 256-way softmax (max reduction, exponentiation, denominator sum, write-back to global scratch).
2. Full 256-way sort (reading/writing 256 `(value, id)` staging pairs in global scratch).
3. Top-8 gather and optional gate renormalization.

This incurs 120 router kernel launches per decode step, 3 global-memory passes over the router logits/probabilities per layer, and 3,072 bytes/token of global scratch staging.

## 2. Fused Single-Wave32 Design (`Wave32RouterTop8Fuser`)

Each token's 256 router logits map onto a single RDNA3 Wave32 (32 lanes × 8 logits/lane):

1. **Coalesced Strided Load & Lane-Local Sort**: Lane `l` (`0..31`) loads `logits[l + 32*i]` for `i = 0..7` (eight coalesced 128-byte cache-line transactions per wave), keeps all 8 logits resident in VGPRs, computes `lane_max`, and sorts its 8 local `(logit, expert_id)` candidates in descending order with deterministic lowest-ID tie-breaking (`a.value > b.value || (a.value == b.value && a.id < b.id)`).
2. **5-Stage Wave32 Tree Reduction & Top-8 Merge**: Over 5 stages (`stride = 16, 8, 4, 2, 1`), the wave computes the exact `global_max` and merges paired sorted 8-element arrays into the exact global top-8. Because `(value desc, id asc)` is a strict total order, the tree merge produces the exact same 8 expert IDs as a full 256-way sort.
3. **Single-Pass Exact Softmax Emission**: Without reloading global memory, each lane evaluates max-shifted exponentials from its 8 resident logits and reduces the full-256 denominator via a 5-stage pairwise tree sum.
   - **Full-256 Mode (`renormalize_top8 = false`)**: Emits `exp(l_k - global_max) / sum_{j=0}^{255} exp(l_j - global_max)`, preserving exact `Delta-KLD = 0.0`.
   - **Top-8 Renormalized Mode (`renormalize_top8 = true`)**: Emits `exp(l_k - global_max) / sum_{j in top8} exp(l_j - global_max)` in the same fused pass.
4. **Underflow & Zero-Contribution Guards**: Reports `zero_contribution_experts`, `non_finite_logits_sanitized`, and `denominator_underflow_guarded` (falling back deterministically to uniform `1/8` over the top-8 IDs if the denominator underflows below `underflow_epsilon`).

## 3. Launch, Memory-Pass, and Scratch Savings (40 MoE Layers)

| Metric (per decode token) | Baseline Unfused | Fused Wave32 (`R21 L03`) | Savings |
| :--- | ---: | ---: | ---: |
| Router kernel launches / layer | 3 | 1 | -2 (-66.7%) |
| Total router launches (40 layers) | 120 | 40 | **-80 launches** |
| Global logit/prob passes / layer | 3 | 1 | -2 passes (-66.7%) |
| Global scratch staging / token | 3,072 B | **0 B** | **-3,072 B (-100%)** |
| LDS footprint / wave | N/A | 2,304 B (`alignas(16)`) | Fits 64 KiB CU LDS |

## 4. Invariant Compliance

- **Default-OFF Opt-In**: `Wave32RouterTop8Config::enabled` defaults to `false`; `execute()` returns `false` unless explicitly enabled.
- **16-Byte LDS Alignment Contract**: `Wave32RouterLdsStaging` and `Wave32RouterTop8Result` enforce `alignas(16)` and `sizeof % 16 == 0` via `static_assert` (`audit_shared_align.py` P0=0, P1=0, P2=0).
- **Zero Runtime Environment Reads / Unchecked Lane Flags**: All behavior is controlled strictly through `Wave32RouterTop8Config`.
- **Exactness**: Standalone C++20 test verifies `0` ID mismatches and `< 1e-6` max absolute weight error against a full-sort FP64 reference across 1,000 random, tied, extreme-magnitude, and near-uniform distributions in both full-256 and top-8 renormalized modes.

## 5. Physical RX 7800 XT A/B Gate

Before flipping `Wave32RouterTop8Config::enabled` from `false` to `true` on `rx7800xt-opt`:
1. **Bit/Logit Parity**: Confirm `Delta-KLD = 0.0` (0 top-8 ID divergence, `< 1e-6` gate weight parity) on target MoE checkpoints under ROCm 10.2 (`gfx1101`).
2. **Alignment & Spill Audit**: Pass `audit_shared_align.py` (`P0=0 P1=0 P2=0`) and verify `0-SSD` unintended spill within `STRATA_HIP_SAFE_CAP_MIB=15872`.
3. **Paired A/B Decode Latency**: Run paired A/B (`enabled=false` vs `enabled=true`, warm-up + alternating blocks, HIP graph ON and OFF) on RX 7800 XT and require statistically positive decode tok/s or router kernel wall-time reduction with zero regressions.

# R21 Lane 02: Fused QSA QK-RMSNorm + Shared Per-Position RoPE + INT8 K Quantization

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, AMD Radeon RX 7800 XT `gfx1101`, Wave32, 60 CUs, 64 MiB MALL, ROCm 10.2)
- **Track**: Track A Exact (`Delta-KLD = 0.0`, Pillars #2, #7, #8)
- **Date**: 2026-12-16
- **Status**: Host-verified (bit-exact C++20 reference & accounting); **default-OFF** pending physical RX 7800 XT A/B gate.

## 1. Problem & Fusion Design

Across the 10 QSA layers, single-token decode currently executes three separate kernel launches per layer for Q/K preparation:
1. **QK-RMSNorm**: Reads raw Q and K plus norm weights, writes normalized Q and K to global VRAM.
2. **RoPE**: Reloads normalized Q and K from global VRAM, recomputes per-head `(cos, sin)` pairs, writes rotated Q and K to global VRAM.
3. **Symmetric INT8 K Quantization**: Reloads rotated K from global VRAM, reduces per-head `max(|K|)`, writes INT8 K and per-head FP16/FP32 scale to the KV cache.

`QsaQkNormRopeQuantFuser` (`engine/include/strata/kernels/r21_qsa_qknorm_rope_quant_fuse.hpp`) collapses all three steps into **one Wave32 pass per QSA layer**:
- **Shared Per-Position RoPE in `alignas(16)` LDS**: Computes `(cos, sin)` pairs once per token position in `double` phase precision (preserving exactness through position `524,288`) into `QsaFuseLdsBlock::rope_cos` and `rope_sin`, then reuses them across all `Hq + Hk` heads.
- **Zero Intermediate Global Roundtrips**: Q heads stream directly from RMSNorm + LDS RoPE to global `q_out`. K heads stage rotated FP32 values in `alignas(16)` LDS (`k_head_staging`), run the Wave32 `max(|K|)` reduction in-LDS, and write symmetric INT8 K (`[-127, 127]`) plus per-head FP32/FP16 scale directly to global KV storage.
- **Hard Invariants**:
  - `QsaQkNormRopeQuantConfig::enabled = false` by default (explicit opt-in).
  - `QsaFuseLdsBlock` and every member array are `alignas(16)` with static assertions on alignment, size, and member offsets (`audit_shared_align.py` P0/P1/P2 clean).
  - Zero environment variable lookups and zero unsafe cross-lane boundary flags.

## 2. Launch, Global Traffic, and Transcendental Accounting (10 QSA Layers)

For a representative QSA decode shape (`num_qsa_layers = 10`, `Hq = 32`, `Hk = 8`, `D = 128`, FP16 K scale):

| Metric (per decode token, 10 QSA layers) | Unfused 3-Pass | Fused 1-Pass | Eliminated / Reduction |
| :--- | ---: | ---: | ---: |
| Kernel launches | 30 | 10 | **-20 launches (-66.7%)** |
| Global memory traffic (FP32 activations) | 880,800 B | 389,280 B | **-491,520 B (-55.8%)** |
| Global memory traffic (FP16 activations) | 450,720 B | 204,960 B | **-245,760 B (-54.5%)** |
| RoPE `(cos, sin)` pair evaluations | 25,600 | 640 | **-24,960 pairs (40.0x fewer)** |

Formula for eliminated intermediate global bytes per token:
$$\Delta B_{\text{global}} = L_{\text{QSA}} \cdot (2 H_q + 4 H_k) \cdot D \cdot b_{\text{elem}}$$
where $b_{\text{elem}} \in \{4, 2\}$ for FP32/FP16 intermediate Q/K activations.

## 3. Host Verification Summary

Standalone C++20 test (`engine/tests/r21_qsa_qknorm_rope_quant_fuse_test.cpp`) compiled with `g++ -std=c++20 -O2 -Wall -Wextra`:
- **82 parity cases** across `head_dim ∈ {64, 96, 128, 256}`, both NeoX half-split and interleaved RoPE layouts, and 10 sequence positions spanning `0..524,288` (including all-zero K head edge cases at positions `0` and `524,288`).
- **FP32 Q & K**: `0 ULP` bit-exact match (`std::bit_cast<uint32_t>`) against the unfused 3-pass reference.
- **INT8 K & FP16/FP32 scales**: 100% exact match.
- **Default-OFF check**: Verified `ExecutionPath::UnfusedFallback` when `enabled == false`.

## 4. Physical RX 7800 XT A/B Gate (Required Before Enabling)

Before flipping `QsaQkNormRopeQuantConfig::enabled` to `true` in production:
1. **Correctness Gate**: Run paired greedy-decode logprob audit on RX 7800 XT (`gfx1101`, ROCm 10.2) across short (`512`) and long (`65,536` / `262,144`) contexts; require `Delta-KLD = 0.0` and `0-SSD` unintended spill.
2. **Static Audit Gate**: Run `audit_shared_align.py` on the HIP kernel translation unit; require `P0=0 P1=0 P2=0`.
3. **Performance Gate**: Run paired A/B decode benchmark (`N >= 5` alternating runs, warm MALL) comparing `enabled=false` vs `enabled=true`; require statistically significant decode `tok/s` improvement (or lower per-token QSA kernel latency in `rocprofv3`) with zero regression in prefill or VRAM footprint (`<= 15,872 MiB` safe cap).

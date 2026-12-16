# R22 Lane 07: Register-Resident SwiGLU + Inline Q8_1 Re-Quantization Fusion

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, AMD Radeon RX 7800 XT `gfx1101`, Wave32, 60 CUs, 64 MiB MALL, 40 MoE + Shared layers, ROCm 10.2)
- **Track**: Track A Exact (`Delta-KLD = 0.0`)
- **Opt-In Flag**: `STRATA_R22_SWIGLU_Q8_REG_FUSE=0` (**default-OFF** pending physical RX 7800 XT A/B gate)
- **Date**: 2026-12-16
- **Status**: Host-verified (1,000/1,000 bit-exact FFN blocks, zero compiler warnings under `-std=c++20 -O2 -Wall -Wextra`).

## 1. Problem & Register-Resident Fusion Design

In the unfused 3-pass `down_proj` input preparation path for both **Shared Experts** and **Routed MoE**, each FFN branch incurs three kernel launches and six global VRAM activation passes per layer:
1. **Pass 1 (`gate_proj` + `up_proj`)**: Writes intermediate `gate[N]` and `up[N]` activations to global VRAM ($2 N b$ bytes).
2. **Pass 2 (`SwiGLU`)**: Reloads `gate[N]` and `up[N]` from global VRAM, computes $y_i = \text{silu}(g_i) \cdot u_i$, and writes `swiglu[N]` to global VRAM ($3 N b$ bytes).
3. **Pass 3 (`Q8_1 Quantize`)**: Reloads `swiglu[N]` from global VRAM, reduces per-32-element `amax` and `q_sum`, and writes packed `BlockQ8_1` (`d, s, d_f16, s_f16, qs[32]`) for `down_proj` ($1 N b$ bytes read + Q8_1 write).

`r22_swiglu_dequant_register_fuse.hpp` (`strata::kernels::r22`) fuses Passes 2 and 3 directly into the Wave32 VGPR epilogue of `gate_proj` + `up_proj`:
- **1:1 Wave32-to-Q8_1 Mapping**: Each RDNA3 Wave32 lane $l \in [0, 31]$ keeps its `gate_val` and `up_val` in VGPRs, computes $y_l = (g_l / (1 + e^{-g_l})) \cdot u_l$ in registers, and never materializes `gate`, `up`, or `swiglu` to global VRAM (**0 B intermediate VRAM traffic**).
- **Safe 5-Stage Wave32 Butterfly Reduction**: Computes block `amax` and `int32_t q_sum` via 5-stage `__shfl_xor(..., offset, 32)` (`offset = 16, 8, 4, 2, 1`) with non-finite propagation—zero DPP `bound_ctrl=false` hazards.
- **Full-Range Subnormal-Safe Quantization**: Normalizes each lane via `norm_y = y / amax` before `roundf(norm_y * 127.0f)` so subnormal blocks down to `FLT_TRUE_MIN` and large blocks up to `1e36` quantize without `1/amax` overflow or underflow.
- **Hard Invariants**:
  - `SwiGluRegFuseConfig::enabled == false` by default (enforced by `static_assert`).
  - Zero `std::getenv` / `getenv` / `atoi` calls in the header (stateless `parse_opt_in_flag(std::string_view)` provided for host loader wiring of `STRATA_R22_SWIGLU_Q8_REG_FUSE`).
  - All structs (`SwiGluRegFuseConfig`, `BlockQ8_1`, `SwiGluRegTile32`, `SwiGluRegFuseAccounting`, `SwiGluFuseResult`) are strictly `alignas(16)` with size/alignment `static_assert` checks (`BlockQ8_1` = 48 B = 3 × 16 B).

## 2. Exact Launch & DRAM Byte Savings Across 40 MoE + Shared Layers

Representative 40-layer Strata RX 7800 XT decode geometry: `num_moe_layers = 40`, `shared_experts = 1` (`shared_ffn_dim = 512` -> 20,480 elems / 640 Q8_1 blocks), `routed_top_k = 8` (`routed_ffn_dim = 512` -> 163,840 elems / 5,120 Q8_1 blocks). Total = **184,320 FFN elements** (**5,760 Q8_1 blocks**, 207,360 B wire Q8_1 write at 36 B/block).

| Metric (per decode token, 40 MoE + Shared layers) | Unfused 3-Pass | Register-Fused Wave32 | Eliminated / Reduction |
| :--- | ---: | ---: | ---: |
| Kernel launches (Shared + Routed) | 240 | 80 | **-160 launches (-66.7%)** |
| Intermediate activation DRAM (FP32, $6 N \cdot 4$) | 4,423,680 B | 0 B | **-4,423,680 B (-100.0%)** |
| Total epilogue + Q8_1 DRAM (FP32 + 36B Q8_1) | 4,631,040 B | 207,360 B | **-4,423,680 B (-95.52%)** |
| Intermediate activation DRAM (FP16, $6 N \cdot 2$) | 2,211,840 B | 0 B | **-2,211,840 B (-100.0%)** |
| Total epilogue + Q8_1 DRAM (FP16 + 36B Q8_1) | 2,419,200 B | 207,360 B | **-2,211,840 B (-91.43%)** |

Breakdown of eliminated intermediate DRAM bytes per token:
- **Shared Experts (40L × 1 × 512)**: -491,520 B (FP32) / -245,760 B (FP16) and -80 launches.
- **Routed MoE (40L × 8 × 512)**: -3,932,160 B (FP32) / -1,966,080 B (FP16) and -80 launches.

Formula for eliminated intermediate global VRAM bytes per decode token:
$$\Delta B_{\text{DRAM}} = 6 \cdot L_{\text{MoE}} \cdot (E_{\text{shared}} D_{\text{shared}} + K_{\text{routed}} D_{\text{routed}}) \cdot b_{\text{elem}}$$
where $b_{\text{elem}} \in \{4, 2\}$ for FP32 / FP16 intermediate activations.

## 3. Host Verification Summary

Compiled and executed with:
`g++ -std=c++20 -O2 -Wall -Wextra -Iartifacts/r22_swarm/lane_07/engine/include artifacts/r22_swarm/lane_07/engine/tests/r22_swiglu_dequant_register_fuse_test.cpp -o /tmp/r22_l07_test && /tmp/r22_l07_test`

- **Bit-exact parity**: `1,000 / 1,000` FFN blocks (24 targeted edge-case blocks + 976 randomized blocks, 32,000 elements) matched the unfused 3-pass reference with **0 `qs[32]` mismatches**, **0 metadata (`d`, `s`, `d_f16`, `s_f16`, `q_sum`) mismatches**, and **0 ULP** error across both `ExpertRole::kSharedExpert` and `ExpertRole::kRoutedExpert`.
- **Edge cases verified**: all-zero / negative-zero blocks (`5` zero blocks), `denorm_min` and `1e-42` subnormals, large `1e36` magnitudes, extreme negative gate spikes (`g <= -120`, `silu(g) -> -0.0f`), single-lane negative/positive outlier spikes (`-127` / `+127`), `silu` minimum (`g ≈ -1.2785`), halfway rounding ties, and `+Inf` / `NaN` guards (`2` non-finite blocks guarded identically).
- **Default-OFF check**: Verified `SwiGluRegFuseConfig{}.enabled == false` dispatches to `SwiGluExecutionPath::kUnfusedFallback` and `parse_opt_in_flag` safely parses `STRATA_R22_SWIGLU_Q8_REG_FUSE`.

## 4. Physical RX 7800 XT A/B Gate (Required Before Enabling)

Before flipping `STRATA_R22_SWIGLU_Q8_REG_FUSE` from `0` to `1` by default:
1. **Correctness Gate**: Run paired greedy-decode logprob audit on RX 7800 XT (`gfx1101`, ROCm 10.2); require `Delta-KLD = 0.0` and `0-SSD` spill.
2. **Static Audit Gate**: Run `audit_shared_align.py` on the wired HIP translation unit; require `P0=0 P1=0 P2=0`, zero `static const ... std::getenv`, zero raw `atoi(getenv)`, and zero DPP `bound_ctrl=false`.
3. **Performance Gate**: Run paired A/B decode benchmark (`N >= 5` alternating runs, warm MALL) comparing `STRATA_R22_SWIGLU_Q8_REG_FUSE=0` vs `=1`; verify positive decode `tok/s` gain (reduced launch overhead + saved 4.42 MB/tok FP32 or 2.21 MB/tok FP16 DRAM traffic) with zero VGPR spill regression.

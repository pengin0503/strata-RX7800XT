# R24 GPU-MCU Lane 06 (Phase 2): In-WGP Dynamic MoE Routing, AQL Dispatch Rewriting & `hc=4` Fusion

- **Repository**: `pengin0503/strata-RX7800XT`
- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, 30 WGP / 60 CU, Wave32, 64 KiB CTA-LDS cap)
- **Software Stack**: Ubuntu 24.04.5 LTS, ROCm 10.2, C++20 (`namespace strata::r24::gpu_mcu`)
- **Primary Header**: `engine/gpu_mcu/r24_in_wgp_dynamic_moe.hpp`
- **Verification Suite**: `tests/r24_in_wgp_dynamic_moe_test.cpp`

## 1. Architecture Overview

Lane 06 implements three tightly coupled Phase 2 GPU-MCU building blocks that eliminate host-side MoE routing synchronization, wasted empty-expert CTAs, and intermediate HBM round-trips between MoE Combine, `hc=4` Hyper-Connections, and RMSNorm:

1. **256-Thread In-WGP Cooperative Router (`route_in_wgp_cooperative`)**:
   - Executes across 8 Wave32 waves (256 threads) inside a single WGP.
   - Supports up to 256 experts (`kMaxExperts = 256`), top-k up to 8 (`kMaxTopK = 8`), and micro-batch rows `1..16` (`kMaxBatchRows = 16`).
   - Performs numerically stable max-subtracted softmax using deterministic 5-stage Wave32 DPP butterfly reductions (`bound_ctrl = true`) followed by a 3-stage cross-wave LDS reduction tree.
   - Selects top-k experts deterministically with strict tie-breaking by lower expert index, supports optional top-k weight renormalization, and constructs compact CSR-like routing tables (`active_experts[]`, `expert_row_offsets[]`, `row_token[]`, `row_topk_slot[]`, `row_weight[]`, and `slot_row_of[][]`) strictly inside LDS.

2. **Dynamic AQL Dispatch Rewriter (`rewrite_moe_dispatch_binding`)**:
   - Inspects `num_active_experts` and `max_rows_per_expert` directly from `InWgpMoeRouterLds` on the GPU-MCU without returning to the CPU (`cpu_roundtrip_count = 0`).
   - Rewrites the downstream 64-byte HSA/ROCm `AqlKernelDispatchPacket` in place:
     - Sets `workgroup_count_z = num_active_experts` (`grid_size_z = num_active_experts * workgroup_size_z`) instead of statically launching all 256 experts.
     - Selects `MoeKernelVariant::kVariantDenseWmma` when `max_rows_per_expert >= dense_wmma_row_threshold`, or `MoeKernelVariant::kVariantSparseGemv` otherwise, updating `kernel_object`, `group_segment_size`, and workgroup dimensions accordingly.
   - Computes exact `wasted_ctas_saved` and `cta_reduction_ratio` relative to static all-expert dispatch.

3. **In-WGP `hc=4` Combine + HyperApply + RMSNorm Fusion (`fuse_in_wgp_hc4_combine_hyperapply_rmsnorm`)**:
   - Fuses three previously separate kernels into a single 256-thread WGP pass (`extra_kernel_launches = 0`):
     - **MoE Combine**: `moe_y[r, d] = sum_{k=0}^{K-1} w[slot(r, k)] * expert_out[slot(r, k), d]`.
     - **`hc=4` HyperApply + Readout**: `H_out[r, s, d] = sum_{t=0}^{3} H_res[s, t] * H_in[r, t, d] + H_post[s] * moe_y[r, d]` and `x_pre[r, d] = sum_{s=0}^{3} H_pre[s] * H_out[r, s, d]`.
     - **RMSNorm**: 256-thread Wave32 tree reduction for `sum_sq`, `inv_rms = 1 / sqrt(sum_sq / D + eps)`, and affine scaling `norm_out[r, d] = (x_pre[r, d] * inv_rms) * gamma[d]`.
   - Enforces `#pragma STDC FP_CONTRACT OFF` / `fp-contract=off` and deterministic reduction ordering to guarantee **Track A bit-exact `0-ULP` parity** against the unfused 3-stage reference with zero non-finite outputs.

## 2. LDS Footprint & Alignment Budget

`InWgpMoeRouterLds` is statically asserted to fit inside the 24 KiB router LDS budget (37.5% of the 64 KiB RDNA3 CTA-LDS cap):

| Component | Dimensions / Type | Size (Bytes) |
| :--- | :--- | ---: |
| `probs_scratch` | `float[16][256]` | 16,384 |
| `expert_counts`, `active_experts`, `expert_to_active_slot`, `expert_write_cursor` | `4 x uint16_t[256]` | 2,048 |
| `expert_row_offsets` | `uint16_t[257]` (16B aligned) | 528 |
| `row_token`, `slot_row_of`, `topk_expert` | `3 x uint16_t[128]` | 768 |
| `row_topk_slot` | `uint8_t[128]` | 128 |
| `row_weight`, `topk_weight` | `2 x float[128]` | 1,024 |
| `wave_scratch` + summary scalars | `float[8]` + `8 x uint32_t` | 64 |
| **Total `sizeof(InWgpMoeRouterLds)`** | **`alignas(16)`** | **20,944 / 24,576 (85.2%)** |

## 3. Hard Invariants Verified

- **`alignas(16)`**: Applied to `InWgpMoeRouterLds`, `AqlKernelDispatchPacket` (exact 64B HSA layout), `MoeDispatchBindingConfig`, `MoeDispatchRewriteMetrics`, `Hc4HyperParams`, `Hc4FusionStats`, and internal SIMD/LDS scratch arrays, enforced via `static_assert`.
- **Zero environment-variable lookups**: No `std::getenv`, no `static const ... std::getenv`, and no `atoi(getenv)` anywhere in headers or tests.
- **RDNA3 DPP `bound_ctrl` invariant**: `kRdna3DppBoundCtrl = true` enforced via `static_assert` in all Wave32 butterfly reduction primitives.

## 4. Verification Results

Compiled with `g++ -std=c++20 -O2 -Wall -Wextra` (GCC 12.2.0): **0 warnings, all tests PASS**.

| Test Case | Key Verified Metrics | Result |
| :--- | :--- | :--- |
| Router 256-expert top-8 parity (`B={1,8,16}`, `renorm={false,true}`, ties, +80 logit shift, NaN guard) | `lds_bytes = 20,944 / 24,576`, `max_abs_err = 0`, `exact_index_matches = 400 / 400` | PASS |
| Dynamic AQL Rewrite — Skewed (`B=16, E=256, K=8`) | `kVariantDenseWmma`, `active_z = 8 / 256`, `max_rows = 16`, `ctas = 128 / 4096`, `saved = 3,968`, `reduction = 96.875%`, `cpu_roundtrip = 0` | PASS |
| Dynamic AQL Rewrite — Uniform (`B=16, E=256, K=8`) | `kVariantSparseGemv`, `active_z = 128 / 256`, `max_rows = 1`, `ctas = 2048 / 4096`, `saved = 2,048`, `reduction = 50.000%`, `cpu_roundtrip = 0` | PASS |
| Dynamic AQL Rewrite — Single-Token Decode (`B=1, E=256, K=8`) | `kVariantSparseGemv`, `active_z = 8 / 256`, `max_rows = 1`, `ctas = 128 / 4096`, `saved = 3,968`, `reduction = 96.875%`, `cpu_roundtrip = 0` | PASS |
| `hc=4` Combine + HyperApply + RMSNorm Track-A Fusion (`B=16`, `D={768, 2048}`) | `checked_floats = 225,280`, `max_ulp = 0`, `max_abs_err = 0.000000000`, `non_finite = 0`, `extra_kernel_launches = 0` | PASS |

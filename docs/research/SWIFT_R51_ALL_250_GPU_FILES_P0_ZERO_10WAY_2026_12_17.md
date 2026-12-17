# SWIFT R51 — Full-Codebase 250 GPU Files RDNA3 `P0=0 P1=0 P2=0` & Redundant-Compute Sweep (2026-12-17)

## Target Platform & Milestone
- **GPU**: Single AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM, Wave32, 64 MiB MALL)
- **Host**: Ryzen 7 9700X (Zen 5 AVX-512, 32 GiB DDR5) / Ubuntu 24.04.5 LTS / ROCm 10.2 (`amdrocm10.2-gfx1101`)
- **Base Commit**: `9fbe060f1ae9038c73a39fe30eebb7ed7d106c85` (`rx7800xt-opt`, cumulative R44–R51)
- **Milestone**: Swept **all 250 GPU kernel files** across `engine/src/` (excluding untouched `engine/src/split/` and `engine/src/inkling2/`) from **`P0=149 P1=5 P2=8`** down to **`P0=0 P1=0 P2=0`** on both `audit_shared_align.py --fail-on P2` and `audit_rdna3_roofline.py --fail-on P2 --audit`.

## 10-Way Optimization Summary

| Stream | Scope | P0/P1/P2 Cleared | Key Optimizations |
|---|---|---|---|
| S1 | `rdna_mmvq.cu` | 33 P0 → 0 | Replaced 33× `nontemporal_load` with MALL-preserving cached loads, collapsed duplicate `NT=true` templates, strength-reduced Q6_K/Q4_K/Q5_K/Q8_0 WMMA inner loops, `alignas(16)` LDS + C++20 test |
| S2 | `iq_kernels_{vecdot,amd_lds,dequant}.cuh` | 11 P0 → 0 | MALL-preserving cached loads (4B-aligned 32-bit fast paths), `alignas(16)` LDS, cached scales in `DotG<22/17>`, hoisted duplicate loads |
| S3 | `kv_q8.cu`, `kv_stream.cu`, `kv_q4.cu` | 10 P0 → 0 | MALL-preserving cached KV loads/stores, `kv_q8_nt_stream_on()=false` on AMD, uniform early-exit & self-copy guards + C++20 test |
| S4 | `native_mmvq_{quant_single,packed}.cuh`, `native_bf16.cu` | 7 P0 → 0 | MALL-preserving cached loads, `alignas(16)` LDS, hoisted row/scale pointers, zero-work launch guards, `strtol` env parsing |
| S5 | `verify_kernels.cu`, `dflash2_kernels.cuh`, `mtp_q4_packed.cuh` | 10 P0 → 0 | MALL-preserving `__ldg`, single-pass `route_cold_dynamic_topk`, guarded `df2_gemm_core` `ncols`, skipped dead `bs` wave shuffles + C++20 test |
| S6 | `rdna_gr.cu`, `mix_mad1_gfx1101.cu`, `vhead_bitplane.cu` | 6 P0 → 0 | MALL-preserving `__ldg`, fixed DPP `bound_ctrl=false -> true`, `alignas(16)` LDS, hoisted chunk/row base pointers, `strtol` env parsing |
| S7 | `hip_unsloth_dp4a.cu`, `gfx1101_spec_verify_smallbatch.cuh`, `gfx1101_fused_dequant_gemv.cuh` | 9 P0 → 0 | MALL-preserving cached loads, fixed DPP `bound_ctrl=false -> true`, 3-op SWAR `S4_K_STRATA` nibble unpack, `lane == 0` scaling, shift/mask indexing + C++20 test |
| S8 | `moe_fused_iq_hip_h11p.cuh`, `moe_fused.cu`, `gdn_chunk.cu`, `gdn_wmma12.inc` | 14 P0 → 0 | MALL-preserving cached loads, fixed DPP `bound_ctrl=false -> true`, `alignas(16)`/`__align__(16)` LDS, empty-tile/zero-token skips |
| S9 | `q36_engine_kernels_{seq,attn}.cuh`, `q36_kernels.cuh`, `q36ref.cu` | 15 P0 + 5 P1 + 8 P2 → 0 | Full `alignas(16)`/`__align__(16)` LDS hygiene, fixed DPP `bound_ctrl=false -> true`, two-arg `__launch_bounds__` |
| S10 | `ling32_*` (5 files), `remote_expert_opt.cu`, `q4_elastic.cu`, `q4_gdn_wmma_g12.inc` | 34 P0 → 0 | MALL-preserving cached load in `q4_elastic.cu`, full 16B LDS alignment across all 8 files, `strtol` env parsing |

## Hardware-Free Integrated Verification (VM)
- **Full-Codebase RDNA3 Static Audits (all 250 GPU files, excluding `split/` & `inkling2/`)**:
  - `audit_shared_align.py --fail-on P2`: `Scanned 250 files | P0=0 P1=0 P2=0`
  - `audit_rdna3_roofline.py --fail-on P2 --audit`: `Files: 250 | P0=0 P1=0 P2=0`
- **Python Unit Tests (22 suites)**: ALL PASS.
- **Parallel Hardware-Free CI (`--quick`)**: `8/8 PASS` (`1.42s`), `12/12` HIP prototypes `P0=0 P1=0 P2=0`.
- **New R51 C++20 ASan+UBSan `-Werror` Tests (4 tests)**: `4/4 PASS` (0-ULP bit-exact).
- **Untouched Directories (`engine/src/split/`, `engine/src/inkling2/`)**: `0 violations`.
- *Note*: Physical RX 7800 XT tok/s and VRAM telemetry must be measured on Ubuntu 24.04.5 + ROCm 10.2 via `tools/rx7800xt_single_gpu_sprint.py`.

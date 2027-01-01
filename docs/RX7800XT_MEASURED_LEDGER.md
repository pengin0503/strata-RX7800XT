# RX 7800 XT (`gfx1101`) Measured Optimization Ledger (Wins, Failures & Traps)

**Last Updated:** 2026-12-31 (**Stage 4 Wave 4F 256K `4,000+ tok/s` Universal & 2-GPU `sm_86` Sprint COMPLETE & REAL-HW VERIFIED** [on top of Wave 4A–4E]: **4F-A universal dense `pfg::kernel_bk64` auto `NT_Y` (`66.4 → 69.6 TF`, `93.3%` peak, `+32%` vs `hipBLASLt`) + 2-WG/CU `pfg::kernel_bk64_grouped_64x128` (`27.6 KiB` LDS, `1.08×–1.31×`, `KL=0.0`) + bit-exact `pfg::kernel_hcdown_silu_fold_64x256` (`1.223×`, `0.0e+00` parity)** + **4F-C bit-exact `256t` multi-stream preload `gr_write_norm_rs_4s_kernel`** + **4F-D RTX 3060 `sm_86` CUDA DFlash2 13 default-ON promotions (`GEMM_TC`/`HEAD_SCREEN_2BIT`/11 `sm_86` opts) + `LDS.128` `int4` 2-bit screened head (`n_new=6 1.844 → 1.477 ms/r`, `head 0.467 → 0.335 ms`, `0 B` ptxas spills)** + **4F-E bit-exact `WQT=32` 8-wave MALL-swizzled `block_scores_wmma_fast_wqt32_kernel` (`1.281×`, `max_diff=0.0`)** + **4F-F generalized `prompt_attn_wmma_pair_q4_kernel` (`Group == 8 → 1..16`, `SCR=0B`)**: **Full 256K (`247,999` prompt + `256` dec, ZERO manual speed flags) E2E Prefill `60.97 s (4,067.26 tok/s, +74.5% vs baseline; Compute 60.51 s / 4,098.7 tok/s)`**, **RTX 3060 DFlash2 `1.972 → 1.549 ms/r (-21.5%)` / 256K Decode `17.83 → 17.30 ms/r`**, **256K Bilingual Needle `3/3 PASS` (34/34 bit-exact answer to `<|im_end|>`)**, **`256K KL = 0.003824` (`<= 0.005` SILVER PASS, `Top-1 100%`)**, **all 29 audited `gfx1101` kernels `SCR = 0 B`**, `Rollovers = 0`, `SWAP = (0, 0)`)
**Active Consolidated Branch:** `rx7800xt-opt`  
**Active Target Machine (Stock-Clocked, No OC):** Ubuntu 24.04.5 LTS ONLY · Ryzen 7 9700X (8C/16T Zen 5 AVX-512, iGPU `gfx1036` driving display) · 32 GB DDR5-5600 · Radeon RX 7800 XT (`gfx1101`, 60 CUs, 16 GB VRAM, Headless `15,872 MiB` default / Display `15,360 MiB` fallback) + **NVIDIA RTX 3060 (`sm_86`, 12 GB VRAM, OCuLink PCIe Gen3 x4, active `--gpu2` hetero relay = 28 GB combined)** · Quality Gate: `ΔKLD <= 0.005` (hard cap `0.006`), Needle `3/3`, `0 B` swap *(historical Win11 `14,848 MiB` preserved below as read-only archive)*

> **Purpose:** Single source of truth for `agy` and future optimization sessions. Every entry below is backed by real silicon measurements on the target PC or verified upstream data. **Update this ledger after every real-hardware run (both wins and failures).**

---

## 2027-01-01 — Block32 projection and FFN review [Linux-ROCm10.2-headless]

At `c7a475265`, model-free numerical screens ran separately on RX 7800 XT (KFD) and RTX 3060 (CUDA sm_86). Swap disabled, pswpin/out 0/0 before and after. [Reproducer, per-output data and build fingerprints](bench-results/native-block32-20270101/README.md) · [V1–V6](superpowers/plans/2027-01-01-strata-fixture-assets.md).

- **RX failed all four formats** after byte-exact repacking, before direct M1 or fused GU. For K=1024, N=80, M=S=1, diagnostic dumps with the same HSACOs gave 320/320 identical M16/M32 pairs on two runs and 157/320 differences from the CPU reference. In a separate Q4_0 control with exact dot 0.125, changing only X[1] from +0 to −0 switched all 80 results between adjacent FP32 values. Flipping X[2], X[15] or X[16] individually changed none. The responsible stage remains open.
- **RTX passed 64/64** ordered Gate/Up/Down combinations of Q4_0, Q4_1, Q8_0 and IQ4_NL at H=512, I=256. Four additional mixed combinations passed share-X and compact wide 128/256 parity. Engine scratch accounting dropped 299,008/598,016 B respectively. NVML unavailable due to a version mismatch. Direct CUDA identity matched the driver. No throughput, full-model quality, spill audit or default change.

## 2027-01-01 — Glimmer G1 fix and 2-GPU generation/Verify16 [Linux-ROCm10.2-headless] 2-GPU hetero (--gpu2 RTX 3060 sm_86, OCuLink Gen3 x4, 28 GB combined VRAM)

Branch `rx7800xt-opt`, code commits `352c62e2d` (G1) + `73d639879` (KFD doorbell offset fix) on `28bcb38d2`, headless RX 7800 XT (`15872 MiB` cap, 15697 MiB budget after 174 MiB resident) + RTX 3060 sm_86 (12047.8 MiB free at init), zero swap (`pswpin`/`pswpout` 0 before/after, `/proc/swaps` empty). Models: KLDQ-v4 MCKP-IQ3_S and MCKP-Q4_K_M with DFlash-2 off.

- **G1 counterexample (pre-fix):** GL `test_glimmer_swa_pattern_bool_array` read a type 9 array of element type 7 Bool, length 52, `[1,1,1,0]x13` through file and memory paths and failed with `invalid integer type for GGUF key: muse-glimmer.attention.sliding_window_pattern`. Header layout is shared by IQ3_S and Q4_K_M.
- **G1 fix:** `glimmer_gguf_schema.hpp` branches on Array for the target key, checks `read_array_header` remaining bytes, reads bools with `read_bool`, and retains the mask in `GlimmerConfig` (`has_swa_pattern`, `swa_pattern`). `validate()` checks mask length against `block_count` after metadata scan. Integer period, omitted key and DFlash behavior stay unchanged; shared integer parser and model selection are untouched. `GlimmerConfig::layer_is_global` / `global_layer_count` expose the retained geometry; `matches_fixed_layer_layout` is an execution-plan check (not a file-load condition) wired into `strata_glimmer_kfd.cpp` before GPU allocation.
- **Normal controls:** integer 4 and real array both yield 13 global layers; omitted key keeps period 4 and 13 globals; an 8-layer consistent array is recognized (2 globals) while the fixed 52-layer graph check refuses it; a 52-layer mask differing only at layer 51 is recognized (12 globals) and refused by the fixed graph. Length 51/53, Bool value 2, truncated array and u32 element type are rejected; failed parses keep prior `GlimmerGgufSummary` unchanged; DFlash bool arrays remain accepted. `strata-glimmer --inspect-gguf` on IQ3_S reports `GGUF v3 | arch=muse-glimmer | layers=52 | hidden=6656 | tensors=731`.
- **Hidden blocker found after G1:** real machine reached KFD queue creation and failed `[FAIL] SDMA staging buffer/queue alloc failed`; diagnostic showed `sq_res ... Invalid KFD doorbell offset` for doorbell offset `0xf48ac00000000808`. The R11 guard compared high mmap-metadata bits against signed `off_t` max. Fix `73d639879` validates only the low in-window 8-byte slot and keeps the high metadata bits for mmap; host test `test_kfd_resource_retirement` covers high-bit valid, misaligned and out-of-window offsets.
- **Host verification:** GL `glimmer_test_suite` 130/130 PASS; KF `test_kfd_wave_abcd_ports` 56/56 PASS; KN `test_kfd_native_cxx23` PASS; `test_kfd_resource_retirement` rc=0; CLI preflight PASS (`build-kfd-native/strata-glimmer-kfd`). Note: `build-glimmer-ninja/strata-glimmer` HIP relink is blocked by pre-existing duplicate `pf64_cuboid` device-stub symbols at `28bcb38d2` (unrelated to G1; no HIP link or speed claim).
- **Real hardware, raw prompt (16 BOS-included tokens; ctx 4096 capacity, not input length):**
  - IQ3_S: load+repack+IB 44.418s (final rerun 51.935s), weights 8747.21 MiB, kv 2.4375 MiB; `[REPLAY] M=1 BOS residual and argmax stable (3/3)`; `[VERIFY16] Argmax vs M=1 AR: 16/16 (first=456.146 ms)`, 11 rounds median 445.465 ms/r (min 414.757, max 499.981); final rerun 16/16 (first 422.156 ms), median 438.95 ms/r (min 406.349, max 501.06). Prefill 16 tok 621.947 ms, decode 31 tok 5864.2 ms; token IDs 15369 9037 2301 5659 76577 5680 8490 693 21764 ...; output includes 「東京」.
  - Q4_K_M: load+repack+IB 49.840s, weights 12747.8 MiB, kv 2.4375 MiB; replay 3/3; Verify16 16/16 (first=434.853 ms), 11 rounds median 423.867 ms/r (min 387.031, max 498.974); prefill 16 tok 755.98 ms, decode 31 tok 6113.13 ms; output `答えは「東京」です。` repeated. Physical FFN split IQ3_S I_amd=13312/I_nv=6656 (26/78 blocks), Q4_K_M I_amd=14848/I_nv=5120 (20/78 blocks); 65/35 LM split AMD=131328/NV=70720.
  - Both raw runs completed `[HETERO 2GPU RECEIPT] scope=single completed_steps=48 completed_nv_h2d_bytes=97853184 completed_nv_d2h_bytes=203515800 omitted_tail_layers=0 omitted_relay_bytes=0`.
- **Real hardware, `--chat` (62 BOS-included tokens):** IQ3_S output `日本の首都は東京です。` (6 decode tokens), load+repack 27.577s; Q4_K_M output `東京です。` (3 decode tokens), load+repack 50.429s. Both completed with RX primary + RTX 3060 secondary receipts.
- **Unconfirmed / scope:** G1 is a load-recovery and execution-receipt validation, not a speed optimization; KLD, Needle and long-context are not re-run here. Dedicated SSD I/O tracing unmeasured (`pswp` counters zero, swap off). The CLI's printed HIP baseline (`46.17 ms/r`) is informational, not a matched measurement of this change.

---

## 2027-01-01 — Glimmer G1 reproduction [Linux-ROCm10.2-headless]

`28bcb38d2`, RX 7800 XT headless, 15872 MiB cap. `build-kfd-native/bench_kfd_glimmer_52layer_gfx1101 build-kfd-native-hsaco/hsaco/glimmer_e2e_gfx1101.gfx1101.hsaco` passed on RX. The 209-kernel StaticIB component took 1.58715/1.61018/1.69509 ms minimum/median/p95. Argmax 42317 exact, RMSNorm max absolute error 1.76507e-07. This measures a component only.

The [G1 command](research/GLIMMER_INFERENCE_REVIEW_2027_01_01.md) with `--gpu2 cuda --dflash2 off --bench-verify16` exited 1 on both KLDQ-v4 IQ3_S and Q4_K_M before generation. Both reported `invalid integer type for GGUF key: muse-glimmer.attention.sliding_window_pattern`. CUDA probe in `bench_cuda_ffn_sm86` identified the RTX 3060 sm_86 (12047.8 MiB free), then hit the same error on IQ3_S. NVML reported a driver/library mismatch. No RTX FFN, two-GPU generation, Verify16, throughput or quality result. Swap used 0 B at preflight and pswpin/out stayed 0/0. SSD I/O unmeasured.

## 2026-12-31 — Desktop chat latency [Linux-ROCm10.2-headless]

`rx7800xt-opt` at `91e4722e7`, 15872 MiB cap, RX 7800 XT + RTX 3060. **NEUTRAL** for the packaged chat-only host vs direct replay on the same running server. Matched warm Japanese prose examples (host/direct, approximate streamed tok/s including reasoning) were Glimmer 1.5 KLDQ-v4 KFD DFlash-2 Q4_K_M 32K 39.4/39.4, IQ3_S 32K 43.9/43.8, Q4_K_M 256K 31.4/31.4 and Swift Heretic IQ3_XXS 32K Japanese DFlash-2 93.5/93.4. First visible answer on a short Swift question took 5.431 s with the agent versus 0.772 s in chat only, with 8000 versus 65 input tokens. Different modes and cache states, no kernel change or historical regression claim. Swap usage and paging deltas zero. Prefill throughput, peak VRAM, SSD I/O, KLD and Needle unmeasured. [Design and method](superpowers/specs/2026-12-31-desktop-response-latency.md) · [72 requests](bench-results/desktop-latency-20261231/requests.csv).

<a id="hetero-2gpu-20261231-s4f"></a>

## 2026-12-31 — Stage 4 (Wave 4F): Universal `4,000+ tok/s` 256K Prefill, `Group 1..16` QSA WMMA Q4, `WQT=32` MALL-Swizzled Block Scorer & Zero-Flag `1.48 ms/r` RTX 3060 `sm_86` DFlash2 [Linux-ROCm10.2-headless-iGPU-cable]

Target: AMD Radeon RX 7800 XT (`gfx1101`, headless iGPU display, `15,872 MiB` safe cap) + NVIDIA RTX 3060 LHR (`sm_86`, `12,157 MiB` free, PCIe Gen3 x4, **`Rollovers = 0`, `SWAP = (0, 0)`**). Benchmark prompt: `247,999`-token bilingual 3-needle (`蒼穹観測所・霧島第七棟`, `ORION-84729-K`, `strata_leansparse_ix_pool`) + `256` greedy decode tokens (`--max-context 262144 --kv q4_0 --prefill auto`, zero manual speed flags).

- **1. Wave 4F-A — Universal Dense `NT_Y`, 2-WG/CU Grouped MoE `64×128×64`, & Bit-Exact Folded `kernel_hcdown_silu_fold_64x256` (`engine/src/prefill/wmma_gemm_pfg.cuh`, `wmma_gemm.cu`, 100% quant-agnostic, 14/14 kernels `SCR = 0 B`):**
  - **Dense `pfg::kernel_bk64` auto `NT_Y`:** Enabled `__builtin_nontemporal_store` automatically when `!acc && N >= 4096 && T*N*4 > 64 MiB` (opt-out `STRATA_PF_GEMM_NT_Y=0`). Standalone microbench (`bench_gemm_vs_hiplt.hip`): **`66.4 → 69.6 TFLOPS` (`93.3%` of 74.6 TF peak, `-3.0% to -4.7%` on `GDN_in_qkv`/`QSA_q`/`Dense_10K`, `+32%` faster than ROCm 10.2 `hipBLASLt` `52.7 TF`)**.
  - **2-WG/CU Grouped MoE `pfg::kernel_bk64_grouped_64x128<NtStore>` (`VGPR = 205`, `LDS = 27,648 B <= 32 KiB`, `SCR = 0 B`, opt-out `STRATA_PF_DQ_GRP64=0`):** Cuts MoE M-padding and tail-wave idle (`d.N < 256 || tot128 <= 240 || avg_m < 640`, lowering min `N` `256 → 128`). Standalone microbench (`bench_grp_moe_4w.hip`): **`1.08×–1.31×`** (`-7.5%` 15.5K PowerLaw, `-23.7%` 8K MoE, `max_diff = 0.0e+00`); 1K bisect `only_grp64`: **`KL = 0.00000000`, `max_diff = 0.000000e+00`**.
  - **Bit-exact Folded `pfg::kernel_hcdown_silu_fold_64x256<OUT_F16, NT_X>` (`VGPR = 213`, `LDS = 48,384 B`, `SCR = 0 B`, opt-out `STRATA_PF_HCDOWN_FOLD=0`):** For `ni <= 16 && T >= 3840 && nd_fit`, folds `ni` into `n0 == 0` via waves `0..3` in exact sequential `ks` order with `NT_X` on `X > 32 MiB`, eliminating the 33%-wasted tail N-tile and reading `X` once instead of 3×. Standalone microbench (`bench_hcdown_opt.hip`, `M=15500, K=8192, ldx=8256, nd=256, ni=4`): **`1.6903 → 1.3822 ms` (`1.223×`, `-18.2%`, `lo_diff = 0`, `inj_diff = 0.0e+00`)**.
- **2. Wave 4F-E — Bit-Exact `WQT=32` 8-Wave MALL-Swizzled QSA Block Scorer (`engine/src/kernels/cuda/qsa_select_scores_gemm.cuh`, `qsa_select.cu`, quant-agnostic, `VGPR = 191`, `LDS = 43,648 B`, `SCR = 0 B`, opt-out `STRATA_SELECT_WMMA_WQT32=0`):**
  - Added `block_scores_wmma_fast_wqt32_kernel` (32 queries × 8 warps = 256t, swizzled grid `grid(nq/32, reach/512)` keeping all 60 CUs on the same `pooled` slice in 64 MiB MALL and halving `pooled` reads & FP32→BF16 RNE packing). Standalone microbench (`nq=4096, reach=61440`): **`9.124 → 7.124 ms` (`1.281×`, `-21.9%`, `36.17 TFLOPS`, `max_diff = 0.000e+00`)**.
- **3. Wave 4F-C + 4F-F — Bit-Exact `256t` Multi-Stream Preload `gr_write_norm_rs_4s` & Generalized `1 <= Group <= 16` QSA WMMA Q4 (`kernels_gr.cuh`, `kernels.cu`, `qsa_prompt_attn_wmma.cuh`, all `SCR = 0 B`):**
  - Added parallel multi-stream `rv_all[Streams][kVec]` NT preload in `gr_write_norm_rs_4s_kernel` (`256t` for `Width <= 2048` preserving exact 8-wave reduction order, `512t` for `Width >= 4096`, `VGPR = 53`, `SCR = 0 B`; `bench_gr_bw.hip` `3.235 → 3.143 ms`, `431.8 → 444.4 GB/s`).
  - Generalized `prompt_attn_wmma_pair_q4_kernel` and `launch_wmma_q4` from hardcoded `Group == 8` to **`1 <= Group <= 16`** (`Group <= 8` pairs 2 queries/CTA with bit-identical `Group == 8` codegen; `9..16` runs 1 query/CTA; all 12 compiled instantiations audited `SCR = 0 B`).
- **4. Wave 4F-D — RTX 3060 (`sm_86`) CUDA DFlash2 Default-ON Promotion + `LDS.128` 2-Bit Screened Head (`engine/src/core/cuda_dflash2_sm86.cu`, `engine/src/kernels/cuda/dflash2.cu`, 100% universal `sm_86` DFlash2 asset, `0 B` `ptxas` spills across all kernels):**
  - Promoted all 11 verified `sm_86` DFlash2 optimizations (`PACKET`, `BF16_RING`, `GENERAL_TC_ATTN`, `MASK_REUSE`, `SELECTOR_REUSE`, `TERMINAL_PREFIX`, `LIVE_ROPE`, `SKIP_EMPTY_ATTN`, `SORTED_MERGE`, `LANE_WINNERS`, `CONTEXT_PIPE`) plus `STRATA_DF2_GEMM_TC` (exact INT8 TC MMA) and `STRATA_DF2_HEAD_SCREEN_2BIT` to **default ON on `sm_86`** (explicit `=0` opt-out preserved).
  - Vectorized `df2_cuda_hs2_p1_sm86_kernel` SMEM activations to `int4 s_xqs4[NCOLS][4][32]` (`LDS.128`, 4× fewer LSU ops).
  - Zero-env-var `bench_cuda_dflash2_sm86` (`dflash2-agent-q4.df2p`): **`n_new=6: 1.844 → 1.477 ms/r (-19.9%)`**, **`avg: 1.390 ms/r`**, **`head: 0.467 → 0.335 ms (-28.3%)`**, **`CONTEXT n=512: 10.82 → 7.16 ms (-33.8%)`**, `vram = 437.9 MiB`.
- **5. Final Zero-Flag 256K Gate Receipt (`w4f_v2_aq4`, `Heretic IQ3_XXS + PLE-Q8_0 + RTX 3060 CUDA DFlash2 dflash2-agent-q4.df2p`, `--max-context 262144 --kv q4_0 --prefill auto --vram-reserve-mib 256`, ZERO manual speed flags, `Rollovers = 0`, `SWAP = (0, 0)`):**
  - **248K E2E Prefill:** **`60,974.4 ms` (`4,067.26 tok/s`, `-3.53 s / +5.80%` vs Wave 4E `3,844.47 tok/s`, `-45.43 s / +74.5%` vs Stage 4 baseline `2,330.8 tok/s`!)** | **Compute:** **`60,506.3 ms` (`4,098.7 tok/s`, `-3.78 s / +6.24%` vs Wave 4E `3,858.0 tok/s`, `+75.4%` vs baseline!)** | Refill `467.9 ms` (`3,803` slots) | Host `1,687.0 ms` | PLE `49.7 ms`.
  - **256K Decode & RTX 3060 DFlash2:** Per-round **`17.30 ms/r`** (vs Wave 4E `17.83 ms/r`, **`-0.53 ms/r`**; `117` rounds in `2,023.8 ms`, `126.49 tok/s` at `2.19 tok/r` post-EOS continuation; `10,201/10,240` resident with 175 MiB desktop EGL) | RTX 3060 CUDA DFlash2 **`avg 1.549 ms/r`** (vs Wave 4E `1.972 ms/r`, **`-423 µs/r / -21.5%`**), `2046 ctx rows = 27.2 ms`, `437.9 MiB` NV VRAM (`0 MiB` AMD VRAM).
  - **Quality & Needle Gate:** **256K Bilingual Needle `3/3 PASS`** (`蒼穹観測所・霧島第七棟`, `ORION-84729-K`, `strata_leansparse_ix_pool`, **34/34 tokens bit-exact through `<|im_end|>`** vs Wave 4E `final_256k_aq4`); **256K KLD vs Wave 4E (`w32_256k.f32`): `KL = 0.003824` (`<= 0.005` SILVER PASS, `Top-1 100%`)**.
- **6. Rejected Wave 4F Experiments (all 8 logged in `docs/RX7800XT_REJECTED_EXPERIMENTS_SSOT.md`):** `hipBLASLt` dense (`52.7` vs `69.6 TF`), `STRATA_GDN_FUSE_GFX11=1` (`8,006 → 9,042 ms`, `32K KL=0.0631`), `grp_64x128x32_db`/`grp_128x128x64_4w`, `STAGER_SLEEP=0`/`COPY_EVENT_EVERY=8`, `gr_write_norm_rs` 512t (`256K KL=0.00698 > 0.006`), `hcdown_fold` split-`ks` (`64K KL=0.39`), `block_scores` `WQT=48`/`NT_OUT`/`PIPE_K`, `hs2_p1` SMEM register-diet (`+24 µs/r`).

---

<a id="hetero-2gpu-20261231-s4e"></a>

## 2026-12-31 — Stage 4 (Wave 4E): Universal Future-Model `gfx1101` Assets, Linux HIP Wave32 DPP & `SELECT_LONG` Fix, and Fast Dev-Loop Gate (`256K Prefill 3,844.5 tok/s`, `256K Decode 181.72 tok/s`, `KL = 0.00000000`) [Linux-ROCm10.2-headless-iGPU-cable]

Target: AMD Radeon RX 7800 XT (`gfx1101`, headless iGPU display, `15,872 MiB` safe cap) + NVIDIA RTX 3060 LHR (`sm_86`, `12,157 MiB` free, PCIe Gen3 x4, **`Rollovers = 0`, `TOTAL_ERR_COR = 0`, `SWAP = (0, 0)`**). Benchmark prompt: `247,999`-token bilingual 3-needle (`蒼穹観測所・霧島第七棟`, `ORION-84729-K`, `strata_leansparse_ix_pool` at 12%/50%/88%) + `256` greedy decode tokens (`--max-context 262144 --kv q4_0 --prefill auto`, zero manual speed flags).

- **1. Wave 4E-3 — ROCm 10.2 Clang 24 Wave32 DPP Fix (`engine/include/strata/core/hip_wave32_primitives.cuh`, 100% Universal Model/Quant-Agnostic Permanent Asset):**
  - Root cause: ROCm 10.2 Clang 24 omits `__AMDGCN_WAVEFRONT_SIZE`, silently forcing `STRATA_HIP_DEVICE_WAVE32 = 0` across 40+ HIP kernels and falling back from zero-LDS DPP to `ds_bpermute_b32`.
  - Fix: Added `(!defined(__AMDGCN_WAVEFRONT_SIZE) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12))` so `v_permlanex16_b32`, GFX11/12 DPP `row_xmask` (`0x160 | Offset`), and `v_readlane_b32` activate cleanly across all `gfx11`/`gfx12` kernels (`errs = 0` standalone parity, verified `v_mov_b32_dpp` in ISA).
- **2. Wave 4E-7 — Shape-Generic `gr_write_norm_rs_4s_kernel<Width, Streams>` + MALL-Preserving Grouped GEMM `NT_Y` (`engine/src/prefill/kernels_gr.cuh`, `kernels.cu`, `wmma_gemm_pfg.cuh`, `wmma_gemm.cu`, 100% Universal Assets):**
  - Generalized `gr_write_norm_rs_4s_kernel` from hardcoded `Width == 2048 && Streams == 4` to any `Width % 1024 == 0` (`1024..8192`) and any `Streams` (`1..8`) using `wave32_reduce_sum_f32` (`VGPR = 46`, `SCR = 0 B`).
  - Enabled `__builtin_nontemporal_store` (`NtStore = true`, opt-out `STRATA_PF_GEMM_NT_Y=0`) in `pfg::kernel_bk64_grouped` (`VGPR = 250`, `SCR = 0 B`): `rocprofv3` 64K proved **`2,902.2 → 2,810.5 ms (-91.7 ms / -3.2%, ~-367 ms @ 256K)`** by keeping `48 MiB` dequantized `dq_gu/dq_d` weights hot in RX 7800 XT's 64 MiB MALL (while confirming via ablation that 4B/8B NT stores on `block_scores`/`gr_write` regress `+8.2%..+24%` by breaking L2 write-combining).
- **3. Wave 4E-1 — Fused `inv_fwht256 + sigmoid(qf) + FP16` Epilogue in `prompt_attn_wmma_pair_q4_kernel` (`engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh`, `qsa_prompt_attn.cu`, `engine/src/prefill/prefill_run_qsa.inl`, `prefill_lm_run.inl`, `prefill_helpers.inl`, quant-agnostic Q4_0/K8V4/K8+TQ4):**
  - Aliased `S.epi_o[16][HD+1]` inside `SmemPairQ4` (`0` extra LDS), exact `expf`, `VGPR = 234`, `SCR = 0 B` across all 12 compiled variants. Direct GPU parity: `1,138,688 / 1,138,688` `max_diff = 0.000000e+00`, `p256 KL = 0.000000 Exact GOLD`.
- **4. Wave 4E-2 — Linux HIP `scores_dx` / `topk_multi` Fix (`engine/src/core/verify_helpers.inl`, `verify_init.inl`, `verify_record_qsa.inl`, quant-agnostic):**
  - Removed `#if !defined(STRATA_USE_HIP)` bypasses and fixed `select_long_on()` to honor `STRATA_SELECT_LONG=1` (while preserving explicit wide-masks probes). Unlocked bit-exact `block_scores_dx` + `block_topk_multi` at `ctx >= 64K` on Linux HIP, surging **256K Decode (`dflash2-agent-q4.df2p`) from `157.48 → 181.72 tok/s`** (`+67.5%` vs Stage 4 baseline `108.50 tok/s`, exceeding the `160+ tok/s` target by `+21.7 tok/s`!).
- **5. Wave 4E-4 + Wave 4D-3 Default Promotion + Fast Dev-Loop Gate (`qsa_select.cu`, `gfx11_extra.hpp`, `gfx11_extra_test.cpp`, `tools/agy_fast_dev_gate.py`):**
  - Lowered `block_topk_sample_hip_kernel<false>` threshold `28,672 → 19,456` (`TK_T * 19`), eliminating `block_topk_wide_kernel` (`495 ms`) and `block_topk_reg_kernel<33>` (`144 ms`) at 248K (`KL = 0.000000`, `SCR = 0 B`).
  - Promoted `STRATA_PF_GDN_FP32_BUNDLE=1`, `STRATA_PF_MOE_COMBINE_REUSE=1`, `STRATA_PF_HC_FUSE=1`, `STRATA_PF_GDN_AB=1` to default ON on discrete RDNA3 (`gfx11_extra_test` PASS).
  - Added [`tools/agy_fast_dev_gate.py`](../tools/agy_fast_dev_gate.py) (`elf` <0.4s incremental target build + `llvm-readelf --notes` `SCR == 0 B` & occupancy gate, `micro` <3s standalone `hipcc` parity/microbench with 0 PLE reload, `serve` 0s-reload HTTP check) — audited all 17 modified kernels in 0.4s (**ALL `SCR == 0 B`**).
- **6. Final Zero-Flag 256K Gate & Exact KLD Receipts (`Heretic IQ3_XXS + PLE-Q8_0 + RTX 3060 CUDA DFlash2`, `--max-context 262144 --kv q4_0 --prefill auto`, `10,240/10,240` Zero-Doorbell, `0.0 MB` decode file reads, `Rollovers = 0`, `SWAP = (0, 0)`):**
  - **`final_256k_aq4` (`dflash2-agent-q4.df2p`, `445.5 MiB` NV VRAM, `0 MiB` AMD VRAM):** 248K E2E Prefill **`64,508.0 ms` (`3,844.47 tok/s`, `+64.9%` vs Stage 4 baseline `2,330.8 tok/s`)** | Compute **`64,281.9 ms` (`3,858.0 tok/s`)** | Refill **`225.1 ms`** (`3,799` slots) | Host `5,518.9 ms` | PLE `30.1 ms` | 256K Decode (256 tok): **`1,408.8 ms` (`181.72 tok/s`, `79` rounds, `179/271` acc `66.1%`, `3.27 tok/r`, `1.972 ms/r` CUDA DFlash2, `+67.5%` vs baseline `108.50 tok/s`)** | **Needle `3/3 PASS`** (`256/256` bit-exact vs `w32_256k.out`).
  - **`final_256k_q8` (`dflash2-q8.df2p`, `747.6 MiB` NV VRAM, `0 MiB` AMD VRAM):** 248K E2E Prefill **`65,449.6 ms` (`3,789.16 tok/s`)** | Compute **`65,222.3 ms` (`3,802.4 tok/s`)** | Refill **`225.8 ms`** | 256K Decode (256 tok): **`1,914.7 ms` (`133.71 tok/s`, `111` rounds, `145/287` acc `50.5%`, `2.31 tok/r`, `2.227 ms/r` CUDA DFlash2)** | **Needle `3/3 PASS`**.
  - **Fixed-Baseline KLD (`p256.ids`, `STRATA_DUMP_FIRST_LOGITS` vs Wave 4E baseline `p256_off.f32`):** Both `--max-context 32768` and `--max-context 262144` measured **`KL = 0.00000000`**, `max_diff = 1.55e-6`, `mean_diff = 1.90e-7`, `Top-1/Top-5 100%` (**`EXACT GOLD`**).
- **7. Rejected Wave 4E Experiments (all 8 logged in `docs/RX7800XT_REJECTED_EXPERIMENTS_SSOT.md`):** BF16 `sel_scores` (`KL=0.1038`), FP16 `Dm` (`KL=0.0269`), `iq_dequant_expert_f16` (I$ thrash `1,466 ms`), `DQ_SWIGLU` (`+54 ms`, `KL=0.022`), `DQ=16` (`96 MiB > 64 MiB MALL`, `+7.6%`), `gr_upmix_v2` unroll (`+24%`), 4B/8B NT stores on `block_scores`/`gr_write` (`+24%`/`+8.2%`), `gdn_rec_quad_pp_t<16/8>` (neutral/`+45.8%`), `RES_FIRST=1` (`+594 ms`), `KV_MALL_HINT=1` (`+1.78 s`).

---

<a id="hetero-2gpu-20261230-s4d"></a>

## 2026-12-30 — Stage 4 (Wave 4D): Model/Quant-Agnostic Grouped MoE WMMA PFG GEMM (`DQ=8`) & Linux `gfx11` Page-Cache Fit Auto Chunking (`256K Prefill 3,567–3,687 tok/s`, `Refill 226 ms`, `256K Decode 141.76 tok/s`) [Linux-ROCm10.2-headless-iGPU-cable]

Target: AMD Radeon RX 7800 XT (`gfx1101`, headless iGPU display, `15,872 MiB` safe cap) + NVIDIA RTX 3060 LHR (`sm_86`, `12,157 MiB` free, PCIe Gen3 x4, **`Rollovers = 0`, `SWAP = (0, 0)`**). Benchmark prompt: `247,999`-token bilingual 3-needle (`蒼穹観測所・霧島第七棟`, `ORION-84729-K`, `strata_leansparse_ix_pool` at 12%/50%/88%) + `256` greedy decode tokens (`--max-context 262144 --kv q4_0 --prefill auto`).

- **1. Wave 4D-1 — Grouped MoE FP16 WMMA PFG GEMM (`pfg::kernel_bk64_grouped`, `DQ = 8`, opt-out `STRATA_PF_DQ_GROUP=0`) + Small/Tail-Wave `sb_64x128x64` Routing (`STRATA_PF_SB64=0`) (`engine/src/prefill/wmma_gemm.h`, `wmma_gemm_pfg.cuh`, `wmma_gemm.cu`, `prefill_ring_alloc.inl`, `prefill_run_moe_exec.inl`, 100% model/quant-agnostic):**
  - Replaced serial single-expert MoE GEMM launches (`32` blocks for `gate+up` `1024×1024`, `64` blocks [`60+4` tail] for `down` `1024×2048` on 60 CUs) by widening the borrowed dequant ring (`DQ = 2 → 8`, `+36 MiB` inside borrowed prefill scratch), releasing ring slots immediately after dequant, merging contiguous `swiglu_interleaved` ranges, and flushing up to 8 experts in a single grouped `pfg::kernel_bk64_grouped` launch (`LDS = 55,296 B`, `VGPR = 250`, `SGPR = 16`, **`SCR = 0 B`** via `llvm-readelf --notes`). Also routed small/tail single GEMMs (`ldx==K && ldw==K && (grid64 <= 16 || (grid64 > 60 && grid64 <= 68))`) to `gemm_wmma_rdna3_sb_64x128x64` (`VGPR = 239`, **`SCR = 0 B`**).
  - Standalone microbench (`bench_grouped_pfg`): **`1.82×–2.84×`** faster across all MoE shapes (`GU_m256 2.04×`, `GU_m512 1.82× [46.5 TF]`, `GU_m1024 2.11× [44.6 TF]`, `DN_m512 1.88× [54.5 TF]`, `GU_m512 G=16 2.84×`). Exact parity (`test_grp_parity`): **16/16 `max_diff = 0.000e+00`** across `M = {1, 17, 63, 64, 127, 128, 133, 300}` for both `GU` and `DN`.
  - Real 32K 1-var A/B (`--prefill 8192`): **`12,677.3 ms (2,524 tok/s) → 9,793.5 ms (3,267 tok/s, -2,884 ms / +29.5%)`** with 100% identical output tokens.
- **2. Wave 4D-2 — Linux Discrete `gfx11` Page-Cache Fit Check in Auto Chunk Step-Down (`engine/src/program/generate.cpp`, 100% model/quant-agnostic):**
  - Root cause: On 32 GB RAM hosts (`~8.5 GiB` available RAM while `strata` runs with `10.8 GiB` PLE RAM), `32K` chunk borrows `8.56 GiB` (`> 8.5 GiB`), causing a 100% Belady LRU page-cache thrash across all 8 chunks + refill (`host 38.5 s + refill 4.3 s = 42.8 s` of NVMe reads at `1.85 GB/s`). `#6687`'s `prefill_loan_ram_mib` halved `extra_mib` and failed to step down.
  - Fix (`generate.cpp:12525`, preserving `prefill_loan_ram_mib` so `gfx12_extra_test` stays untouched): when `!o.resident_cpu_experts && strcmp(o.prefill_raise_who, "gfx11") == 0 && full_loan_mib + 1024 > avail_mib`, auto-steps `32768 → 16384` (picking balanced `15,500`-token chunks on 248K, borrowing `3,799` slots = `4.29 GiB` << `8.5 GiB` available RAM so the borrowed working set stays 100% hot in DDR5 page cache).
  - Real 256K impact: **Lent refill `4,274.7 → 226.0 ms` (`18.9×` vs Wave 4C, `68.2×` vs Stage 4 baseline `15,421.5 ms`!)**, **Host streaming stall `38,486.0 → 7,596.5 ms` (`5.07×` less, `-30.9 s`!)**.
- **3. Full 256K E2E & Short-Context Verification (`Heretic IQ3_XXS + PLE-Q8_0 + RTX 3060 CUDA DFlash2`, `--max-context 262144 --kv q4_0 --prefill auto`, `Rollovers = 0`, `SWAP = (0, 0)`):**
  - **Wave 4D Zero-Flag (`w4d_auto`, default):** 248K E2E Prefill **`69,532.1 ms` (`3,566.69 tok/s`, `-9.2 s` vs Wave 4C, `-36.87 s` / `+53.0%` vs baseline `2,330.8 tok/s`)** | Compute **`69,305.3 ms` (`3,578.4 tok/s`)** | Refill **`226.0 ms`** | Host `7,596.5 ms` | PLE `55.4 ms` | 256K Decode (256 tok): **`1,805.8 ms` (`141.76 tok/s`, 89r, `2.93 tok/r`, `+30.7%` vs baseline `108.50 tok/s`, `10,240/10,240` Zero-Doorbell, `538 MiB` free)** | **Needle `3/3 PASS`** | Short KLD **`KL = 0.000000`, `Max |ΔLogit| = 0.000000`, `Exact = YES`, `GOLD`**.
  - **Wave 4D + Opt-in Fusion Candidate (`w4d_opt`: `+STRATA_PF_HC_FUSE=1 STRATA_PF_GDN_AB=1 STRATA_PF_GDN_FP32_BUNDLE=1`, all `SCR = 0 B` audited via `llvm-readelf --notes`):** 248K E2E Prefill **`67,262.5 ms` (`3,687.03 tok/s`, `-39.14 s` / `+58.2%` vs baseline)** | Compute **`67,036.8 ms` (`3,699.4 tok/s`)** | Refill **`224.6 ms`** | Host `5,933.2 ms` | PLE `38.6 ms` | 256K Decode (256 tok): **`2,110.7 ms` (`121.29 tok/s`, 111r, `19.0 ms/r`, `10,240/10,240` Zero-Doorbell, `536 MiB` free)** | **Needle `3/3 PASS`** | Short KLD 1-var ablation: **`STRATA_PF_HC_FUSE=1` `KL=0.000000 Exact GOLD`**, **`STRATA_PF_GDN_FP32_BUNDLE=1` `KL=0.000000 Exact GOLD`**, **`STRATA_PF_GDN_AB=1` `KL=0.001061 SILVER` (`Top-1/Top-5 100%`, `Max |ΔLogit|=0.290`)** (ready to promote the bit-exact `HC_FUSE` + `GDN_FP32_BUNDLE` pair in Wave 4E).
- **4. Rejected Wave 4D Experiments (logged in SSOT):** `STRATA_ARENA_RELEASE=0` on 32 GB RAM (`9,536 → 10,714 ms`, `-11%` page-cache eviction), `gdn_rec_quad_inplace` (`1.019×` serial-latency bound), `gemm_wmma_v2_64x128x32` on MoE/dense (`0.38×–0.82×` vs `pfg::kernel_bk64`).

---

<a id="hetero-2gpu-20261230-s4"></a>

## 2026-12-30 — Stage 4 (Wave 4A+4B+4C): Model/Quant-Agnostic 256K Prefill & Decode Sprint (`Q4_0`/`K8V4` WMMA Prompt Attn, Pipelined `BlobPart` Refill, Fast BF16 WMMA QSA Select, 128-Block GDN) [Linux-ROCm10.2-headless-iGPU-cable]

Target: AMD Radeon RX 7800 XT (`gfx1101`, headless iGPU display, `15,872 MiB` safe cap) + NVIDIA RTX 3060 LHR (`sm_86`, `12,157 MiB` free, PCIe Gen3 x4, **`Rollovers = 0`, `SWAP = (0, 0)`**). Benchmark prompt: `247,999`-token bilingual 3-needle (`蒼穹観測所・霧島第七棟`, `ORION-84729-K`, `strata_leansparse_ix_pool` at 12%/50%/88%) + `256` greedy decode tokens (`--max-context 262144`).

- **1. Wave 4A-1 — Native `gfx1101` HIP RDNA3 WMMA Pair Prompt Attention for `Q4_0`, `K8V4`, `K8+TQ4` (`engine/src/kernels/cuda/qsa_prompt_attn.cu`, `engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh`, 100% model/quant-agnostic):**
  - Added `SmemPairQ4`, `pa_unpack_q4_64_to_i8<TQ4>`, `prompt_attn_wmma_pair_q4_kernel<KV_MODE, NT_KV>`, and `launch_wmma_q4` (opt-out `STRATA_PROMPT_ATTN_Q4=0`) with signed `block_q4_0::d` magnitude reduction (`fabsf(vsc0/1)`). `llvm-readelf`: **all 6 variants `SCR = 0 B`**, `LDS = 18,560 B`, `VGPR = 232–242`.
  - Standalone microbench (`512q × 2048 cells`): `Q4_0` **`4.741 → 1.182 ms` (`4.01×`, `max_abs = 1.132e-5`)**, `K8V4` **`4.588 → 1.212 ms` (`3.79×`, `max_abs = 1.328e-6`)**, `K8+TQ4` **`4.687 → 1.247 ms` (`3.76×`, `max_abs = 4.425e-6`)**.
  - Real 32K E2E `qsa attn`: **`3,098 → 1,013 ms` (`3.06×`)**; 248K `qsa attn`: **`~27 s → 9.01–9.08 s` (`~3.0×`)**, Top-1/Top-5 `100%/100%` vs SIMT.
- **2. Wave 4A-2 — Pipelined `BlobPart` Refill + Headless 2-GPU 384 MiB Auto-Reserve (`engine/include/strata/core/expert_cache.hpp`, `engine/src/core/expert_cache.cpp`, `engine/src/program/generate.cpp`, 100% model/quant-agnostic):**
  - Added `ExpertCache::fill_slot_pipelined_parts` (`kPipeRing = 8`, single `memcpy` from mmap into pinned ring, `0 B` steady-state RAM) with sequential `advise_pairs(..., 256)` on both startup fill and lent-slot refill, plus automatic 384 MiB Linux HIP reserve when RTX 3060 CUDA DFlash2 offload is active.
  - Real-HW verified: `7,408–7,651` lent-slot refill (`8.27–8.53 GiB`) **`15,421.5 → 4,136.3–4,274.7 ms` (`3.6–3.73×` faster, `-11.2 s`)**; zero manual flags at 256K `--kv q4_0` keeps **`10,240/10,240` (100% Zero-Doorbell Graph)** with **`528–536 MiB` free VRAM** (`ΔKLD = 0.000000`).
- **3. Wave 4B — 1-Pass RNE BF16 WMMA QSA Block Scorer & Auto `ctx >= 64K` Decode `scores_dx`/`topk_multi` (`engine/src/kernels/cuda/qsa_select_scores_gemm.cuh`, `engine/src/kernels/cuda/qsa_select.cu`, 100% model/quant-agnostic):**
  - Added `block_scores_wmma_fast_kernel` (1 BF16 WMMA/head/K-step vs 6-product split, `21.8 KiB` LDS incl. intra-warp coalesced 64B writeback transpose, `VGPR = 111`, `SCR = 0 B`, opt-out `STRATA_SELECT_WMMA_FAST=0`). Microbench (`256q × 62,000 blocks`): **`2.158 → 0.617 ms` (`3.50×`, Top-2048 recall `99.731%`)**. Real 248K `qsa select`: **`13,191 → 5,448–5,501 ms` (`2.42×`, `-7.7 s`)**.
  - Auto-enabled bit-exact HIP Wave32 `scores_dx` and `topk_multi` for `max_blocks >= 16384` / `> 16384` (`ctx >= 64K`, leaving 32K `max_blocks = 8194` untouched with zero extra HIP Graph nodes). Microbench (`62,000 blocks`, `T=6`, ×10 QSA layers): **`4.86 → 1.63 ms/r` (`2.98×`, `-3.23 ms/r`, `ΔKLD = 0`)**.
- **4. Wave 4C — Bit-Exact 128-Block `gdn_rec_quad_pp_kernel` for `HV <= 32` (`engine/src/prefill/kernels.cu`, 100% quant-agnostic):**
  - Avoided 64-block (`60 + 4` tail) CU starvation of `gdn_rec_quad2c_kernel` when `HV * (S / C2CB) <= 64` by auto-selecting `gdn_rec_quad_pp_kernel` (128 balanced blocks, `VGPR = 169`, `SCR = 0 B`, bit-exact `ΔKLD = 0`). Microbench (`T=32768`): **`30.467 → 27.277 ms/layer` (`-10.5%`)**. Real 248K `gdn recurrence`: **`6,987 → 6,344 ms` (`-643 ms`)**.
- **5. Full 256K E2E & Short-Context Verification (`Heretic IQ3_XXS + PLE-Q8_0 + RTX 3060 CUDA DFlash2`, `Rollovers=0`, `SWAP=(0,0)`):**
  - **Baseline (`--kv q4_0 --vram-reserve-mib 384 --prefill 8192`):** 248K E2E Prefill **`106,401 ms` (`2,330.8 tok/s`)** | Compute `106,124 ms` (`2,336.9 tok/s`) | 256K Decode **`108.50 tok/s`** (`21.58 ms/r`) | Needle `3/3 PASS`.
  - **Wave 4A+4B+4C (`--kv q4_0 --prefill auto`, ZERO manual reserve/kernel flags):** 248K E2E Prefill **`76,948–78,736 ms` (`3,149.8–3,222.9 tok/s`, `-27.7 to -29.5 s` / `+35.1% to +38.3%`)** | Compute **`72,689–74,459 ms` (`3,330.7–3,411.8 tok/s`, `+42.5% to +46.0%`)** | Lent refill `4,256–4,275 ms` | 256K Decode (256 tok): **`115.75–122.53 tok/s`** (`18.99 ms/r`, `10,240/10,240` Zero-Doorbell, `536 MiB` free) | **Needle `3/3 PASS`**.
  - **Wave 4A+4B+4C (`--kv k8v4 --vram-reserve-mib 256 --prefill auto`):** 248K E2E Prefill **`80,281 ms` (`3,089.2 tok/s`)** | Compute **`72,971 ms` (`3,398.6–3,415.0 tok/s`)** | 256K Decode: **`121.94–124.66 tok/s`** (`9,905/10,240` resident, `324 MiB` free) | **Needle `3/3 PASS`**.
  - **1,024-tok Short-Ctx HIP (zero manual flags):** **`5,152.7 ms` (`198.73 tok/s`, `13.04 ms/r`, `395r`, `629/976` accepted, `10,240/10,240` Zero-Doorbell)** — zero regression vs Stage 3D.
  - **Fixed-Baseline Float32 KLD Gate vs `base.f32`:** **`KL = 0.000000`, `Max |ΔLogit| = 0.000000`, `Top-1 = 100.00%`, `Top-5 = 100.00%`, `Exact = YES`, `GOLD`**.

---

<a id="hetero-2gpu-20261230-s3d"></a>

## 2026-12-30 — Stage 3D: Auto-Promoted `gfx1101` Defaults, Desktop App 28 GB 2-GPU Wiring & Pipelined Sequential Startup Fill (`200+ tok/s` Zero-Flag) [Linux-ROCm10.2-headless-iGPU-cable]

Target: AMD Radeon RX 7800 XT (`gfx1101`, headless iGPU display, `15,872 MiB` safe cap) + NVIDIA RTX 3060 LHR (`sm_86`, `12,157 MiB` free, PCIe Gen3 x4, **`Rollovers = 0`, `SWAP = (0, 0)`**).

- **1. D1 — Pipelined Async H2D + Sequential `(layer, expert)` Startup Expert Fill (`engine/include/strata/core/expert_cache.hpp`, `engine/src/core/expert_cache.cpp`, `engine/src/program/generate.cpp`, 100% model/quant-agnostic):**
  - Added `ExpertCache::fill_slot_pipelined` + `drain_pipelined_fills` (4-buffer `cudaHostAlloc` pinned staging ring + non-blocking async copy stream + `cudaEventDisableTiming` fence; freed immediately on drain for `0 B` steady-state RAM/VRAM overhead) and sorted startup copy & preemption-verify order by ascending `(layer, expert)` while preserving exact profile-order slot admission and residency table.
  - Real-HW startup (`10,240` experts = `11.28 GiB`): **`21.1 s (575 MB/s) → 14.7–14.8 s (819–824 MB/s, -6.4 s, +43.3%)`**; full CLI wall clock **`61.3 → 50.7 s (-10.6 s, -17.3%)`** with `corrupted=0, failed=0`.
- **2. D2 — Auto-Promoted Stage 2/3 Exact `gfx1101` Defaults & Desktop App 28 GB 2-GPU Preset (`engine/include/strata/core/gfx11_extra.hpp`, `engine/src/core/gfx11_extra_test.cpp`, `app/host/server/swift-desktop.mjs`, `app/host/tests/swift-desktop-context.test.mjs`):**
  - Promoted `STRATA_Q6_PACKED_INPLACE=1`, `STRATA_GU_FUSED_N64=1`, `STRATA_GU_FUSED_OCC=4`, `STRATA_SIDE_MIXER=2`, and `STRATA_DF_BRANCH=1` into `gfx11_discrete_exact_env` so all CLI, server, and Desktop callers across any model/quant inherit full Stage 2/3 speed automatically without env vars.
  - Wired `app/host/server/swift-desktop.mjs` (`15872` headless fallback, `STRATA_HEAD_SCREEN_2BIT=1`, `STRATA_DF2_HEAD_SCREEN_2BIT=1`, automatic `STRATA_PLE_CUDA_VRAM=1` + `RESERVE=2048` + `STRICT_ZERO_SSD=1` when `libstrata_cuda_ple_sm86.so` is present, automatic `STRATA_DFLASH2_CUDA=1` + `STRATA_DF2_GEMM_TC=1` for `ctx >= 65536` when `libstrata_cuda_dflash2_sm86.so` is present, never passing `CUDA_VISIBLE_DEVICES` to HIP). Desktop host tests: **9/9 PASS**.
- **3. Real-HW E2E (ZERO Manual Stage 2/3 Kernel Flags), KLD & Silicon Gates (`Rollovers=0`, `SWAP=(0,0)`):**
  - **1,024-tok HIP (`SHA=bd64d577a0b7bb47`, 395r exact):** **`5,105.8–5,112.5 ms` (`200.29–200.55 tok/s`, `12.93–12.94 ms/r`, `-15.2%` cumulative vs Stage 2 `15.26 ms/r`)**.
  - **1,024-tok 2-GPU CUDA (`SHA=7198711a70b685e6`, 377r exact):** **`5,252.5 ms` (`194.95 tok/s`, `13.93 ms/r`)**; **256-tok HIP (`SHA=ce9ff0abc0acb5e3`, 102r exact):** **`1,373.2 ms` (`186.43 tok/s`)**.
  - **Fixed-Baseline Float32 KLD Gate vs `base.f32`:** **`KL = 0.000000`, `Max |ΔLogit| = 0.000000`, `Top-1 = 100.00%`, `Top-5 = 100.00%`, `Exact = YES`, `GOLD`**.
  - **`rocprofv3` Silicon Audit (`s3d_win_results.db`):** **`0` kernels with `SCR > 0`**, `DECODE GPU KERNEL SUM = 1,345.26 ms`.
- **4. Rejected D3 Experiments:** `STRATA_FUSE_CONVAB=1` (`5,105.8→5,131.8 ms`, `+0.51%`, 4 rows/block starves CUs vs 64-block `gdn_ab`), `STRATA_KQ_USE_DS_Y=1` (per-round `12.93→13.54 ms/r`, `+4.7%` slower + `KL=0.001422` drift), and `#pragma unroll` double-buffered `native_down_lds_n16_kernel` (`V=64→119..153` occupancy cliff, reverted).

---

<a id="hetero-2gpu-20261230-s3c"></a>

## 2026-12-30 — Stage 3C: Model/Quant-Agnostic `gfx1101` Decode Sprint (`native_bf16` Multi+AUX & RDNA3 MALL Default, `gdn_ab` 64-Block + `unroll 2`, Batched FP16 `kv_append_steps`) [Linux-ROCm10.2-headless-iGPU-cable]

Target: AMD Radeon RX 7800 XT (`gfx1101`, headless iGPU display, `15,872 MiB` safe cap) + NVIDIA RTX 3060 LHR (`sm_86`, `12,157 MiB` free, PCIe Gen3 x4, **`Rollovers = 0`, `SWAP = (0, 0)`**). Microbench-first verification (`bench_bf16_mmvf`, `bench_gdn_ab`, `mmvf_rows_parity` 432/432, `llvm-readelf --notes` `SCR=0`) followed by batched E2E, fixed-baseline Float32 KLD, and `rocprofv3` trace (`6` engine files).

- **1. C2 — Discrete RDNA3 BF16 GEMV Dispatch + Fused `AUX` (`engine/include/strata/core/gfx11_extra.hpp`, `engine/src/kernels/cuda/native_bf16.cu`, 100% model/quant-agnostic):**
  - Microbench (`bench_bf16_mmvf`) proved across **55/55 combinations** (`n_in = {2048, 2560, 4096}`, `n_out = {128, 256, 512, 2048, 8192}`, `T = {2..6}`, 0 ULP exact FNV-1a hashes) that `bf16_f32_mmvf_multi_kernel` beats `bf16_f32_mmvf_rows_kernel` (`STRATA_MMVF_ROWS=1`, inherited from `gfx1151` iGPU) by **`-21.5%` to `-49.7%`** on RX 7800 XT's 64 MiB MALL + 60 CUs (hitting `572 GB/s = 91.6%` peak GDDR6).
  - Omitted `STRATA_MMVF_ROWS` from `gfx11_discrete_exact_env` (opt-in `STRATA_MMVF_ROWS=1` preserved; `mmvf_rows_parity` **432 cases / 1,660,200 values / 0 mismatches**) and added `bool AUX` support to `bf16_f32_mmvf_multi_kernel` so `bf16_gemv_fp32_mmvf_multi_aux` retains 1-launch `LFUSE` fusion for router + shared-expert gate.
  - Real E2E `rocprofv3` (`s3c_win_results.db`): `bf16_mmvf` family **`69.08 → 41.48 ms (-27.60 ms, -40.0%)`**; router+aux (`3,640x`) **`32.66 → 16.43 ms (-49.7%, 2.0× faster)`**; `V=31..77, SCR=0`.
- **2. C3 — `gdn_ab_multi_kernel` 1-Wave/Block (64 Blocks on 60 CUs) + `#pragma unroll 2` (`engine/src/kernels/cuda/verify_kernels_gdn.cuh`, 100% quant-agnostic):**
  - Eliminated 28/60 CU starvation (`32 → 64` blocks at `h_v=32`) and slashed register explosion (`T=6 V=200→127`, `T=5 V=176→102`, `T=4 V=152→93`, `T=3 V=144→69`, `SCR=0`, 6/6 bit-exact `bench_gdn_ab` FNV-1a hashes).
  - Real E2E `rocprofv3`: `gdn_ab` family **`31.52 → 24.04 ms (-7.48 ms, -23.7%)`**.
- **3. C4 — Batched FP16 `kv_append_steps` (`engine/include/strata/kernels/qsa.hpp`, `engine/src/kernels/cuda/qsa.cu`, `engine/src/core/verify_record_qsa.inl`, `engine/src/core/mtp_bind_record.inl`, 100% model/quant-agnostic):**
  - Added `dim3(grid, n_tok)` batched FP16 KV append matching `kv_append_q8_steps`/`kv_append_q4_steps` (`V=23, SCR=0`, 0 ULP identical).
  - Real E2E `rocprofv3`: `kv_append_kernel<8>` **`3,660 → 1,020` launches (`-2,640` launches in 256-tok / `~10,500` in 1,024-tok decode), `18.53 → 7.25 ms (-11.28 ms, -60.9%)`**.
- **4. Real-HW E2E, KLD & Silicon Gates (`Heretic IQ3_XXS + PLE-Q8_0`, `--spec 6 --draft-cap 6 --draft-conf 0.35 --suffix-draft 0`, `Rollovers=0`, `SWAP=(0,0)`):**
  - **`rocprofv3` Decode GPU Kernel Sum:** **`1,408.48 → 1,346.83 ms (-61.65 ms, -4.38%)`**, **`0` kernels with `SCR > 0`**.
  - **256-tok HIP (`SHA=ce9ff0abc0acb5e3`, 102r exact):** **`1,404.6 → 1,372.0 ms (-32.6 ms, -2.32%)`**, **`182.26 → 186.59 tok/s`**.
  - **1,024-tok HIP (`SHA=bd64d577a0b7bb47`, 395r exact):** **`5,243.0 → 5,214.4 ms` (`13.20 ms/r`, `-13.5%` cumulative vs Stage 2 `15.26 ms/r`, `196.38 tok/s`)**.
  - **1,024-tok 2-GPU CUDA (`SHA=7198711a70b685e6`, 377r exact):** **`5,380.6 → 5,243.9 ms (-136.7 ms, +2.61%)`**, **`14.27 → 13.91 ms/r` (`195.27 tok/s`, within `0.56%` of 1-GPU HIP while freeing `+591 MiB` AMD VRAM)**.
  - **Fixed-Baseline Float32 KLD Gate vs `base.f32`:** **`KL = 0.000000`, `Max |ΔLogit| = 0.000000`, `Top-1 = 100.00%`, `Top-5 = 100.00%`, `Exact = YES`, `GOLD`**.

---

<a id="hetero-2gpu-20261230-s3b"></a>

## 2026-12-30 — Stage 3B: Model/Quant-Agnostic Decode Sprint (`router_top10` 8-Wave + Cache, `head_screen_2bit` `gfx1101` Defaults & View Propagation, `gdn` `MIN_BLOCKS=4`) [Linux-ROCm10.2-headless-iGPU-cable]

Target: AMD Radeon RX 7800 XT (`gfx1101`, headless iGPU display, `15,872 MiB` safe cap) + NVIDIA RTX 3060 LHR (`sm_86`, `12,157 MiB` free, PCIe Gen3 x4, **`Rollovers = 0`, `SWAP = (0, 0)`**). Microbench-first verification (`bench_router_hs2` `<2s`, 0 ULP FNV-1a hashes + `llvm-readelf --notes` `SCR=0` audit) followed by batched E2E, fixed-baseline Float32 KLD, and `rocprofv3` trace (`3` engine files).

- **1. B1 — `router_top10_w32_256` 8-Wave Default-ON + Per-Lane `(cur_v, cur_i)` Cache + Barrier Cut (`engine/src/kernels/cuda/router_top10.cu`, 100% quant-agnostic):**
  - Cached per-lane `(cur_v, cur_i)` so only the 1 winning lane rescans its 8 live elements per top-k iteration (instead of all 32 lanes scanning 8 elements 10×), removed redundant back-to-back `STRATA_HIP_LDS_BARRIER()`, and enabled `STRATA_ROUTER_8WAVE` by default on HIP/RDNA3 (`STRATA_ROUTER_8WAVE=0` opt-out; Lean 4 Theorem 48).
  - Microbench (`bench_router_hs2`, 4/4 bit-exact FNV-1a hashes `T=1,2,4,6`): **`12.25–12.32 → 10.90–10.98 µs (-11.0%)`**. Real E2E `rocprofv3` (`s3b_win_results.db`): `router_top10_w32_256_8wave_kernel` **`43.29 ms (10.6 µs) → 37.09 ms (9.1 µs)` (`-14.3%`)**, `V=34, S=22, LDS=144, SCR=0`.
- **2. B2 — `head_screen_2bit` `gfx1101` Defaults + DFlash2 View Propagation (`engine/src/kernels/cuda/head_screen_2bit.cu`, 100% model/quant-agnostic):**
  - Made `wave_rescore`, `wave_pick`, `cache_x`, and `swift_route=3` default-ON on `gfx1101` (env `=0` opt-out) and propagated all 4 fields from `parent` inside `head_screen_2bit_create_view` (previously left false/0 for DFlash2's 95K pruned view).
  - Microbench (`bench_router_hs2`, 3/3 bit-exact FNV-1a hashes `T=1,4,6`): `HS2_248K T=4 343.8 → 334.1 µs (-9.7 µs)`, `T=6 479.4 → 468.0 µs (-11.4 µs)`. Real E2E `rocprofv3`: `head_screen_2bit_p1_kernel<5>` **`216.4 → 183.9 µs (-15.0%, 25.54 → 18.58 ms)`**, `SCR=0`.
- **3. B3 — GDN `MIN_BLOCKS = 2 → 4` Occupancy Headroom (`engine/src/kernels/cuda/verify_kernels_gdn.cuh`, 100% quant-agnostic):**
  - Raised `__launch_bounds__(32 * RG, 4)` on `gdn_rolling_commit_kernel`, `gdn_fused_commit_kernel`, `gdn_step_split_kernel`, and `gdn_state_replay_kernel`. `llvm-readelf --notes` & `rocprofv3` confirmed **`SCR = 0 B`** across 100% of instantiations with lower register footprint (`gdn_state_replay_kernel<8>` `V=80→77`, `gdn_step_split_kernel` `V=96→91`, neutral runtime `11.7 / 8.8 µs`).
- **4. 1-Var Rejected Toggle:** `STRATA_GDN_ROLLING_COMMIT=1 STRATA_GDN_FUSE_HISTORY=1` on top of Stage 3B produced identical `SHA=bd64d577a0b7bb47` (395 rounds) but regressed **`5243.0 → 5303.2 ms (+60.2 ms, +1.15%)`** on DFlash2 verify → rejected (kept OFF).
- **5. Real-HW E2E, KLD & Silicon Gates (`Heretic IQ3_XXS + PLE-Q8_0`, `--spec 6 --draft-cap 6 --draft-conf 0.35 --suffix-draft 0`, `Rollovers=0`, `SWAP=(0,0)`):**
  - **1,024-tok HIP (bit-for-bit identical 1,024 tokens `SHA=bd64d577a0b7bb47`, 395 rounds, `629/976` accepted):** **`5357.0 → 5243.0 ms (-114.0 ms, +2.18% vs Stage 3A)`**, **`13.56 → 13.27 ms/r`** (**`-13.04%` cumulative vs Stage 2 `15.26 ms/r`**), **`191.15 → 195.31 tok/s`**.
  - **1,024-tok 2-GPU CUDA (`S3B_1024_cuda`):** **`14.34 → 14.27 ms/r`** (`5380.6 ms / 377r`, `190.31 tok/s`).
  - **Fixed-Baseline Float32 KLD Gate vs `base.f32`:** **`KL = 0.000000`, `Max |ΔLogit| = 0.000000`, `Top-1 = 100.00%`, `Top-5 = 100.00%`, `Exact = YES`, `GOLD`**.
  - **`rocprofv3` Silicon Audit (`s3b_win_results.db`):** **`0` kernels with `SCR > 0`**, `Rollovers = 0`, `SWAP = (0, 0)`.

---

<a id="hetero-2gpu-20261230"></a>

## 2026-12-30 — Stage 3A: Model/Quant-Agnostic `gfx1101` Kernel Sprint (`rdna_gr`, Coalesced Single-Pass `rdna_kq/q6k`, `native_down_lds_n16`, `dflash2` RDNA3 GEMM) [Linux-ROCm10.2-headless-iGPU-cable]

Target: AMD Radeon RX 7800 XT (`gfx1101`, headless iGPU display, `15,872 MiB` safe cap) + NVIDIA RTX 3060 LHR (`sm_86`, `12,157 MiB` free, PCIe Gen3 x4, **`Rollovers = 0`, `SWAP = (0, 0)`**). Microbench-first iteration (`<3s` cycle) followed by batched E2E, fixed-baseline Float32 KLD, and `rocprofv3` silicon audit (`5` files, `+43/-22` lines).

- **1. A1 — `rdna_gr_bf16_fused` WGP LDS 72-Block 2-Wave Sweet Spot (`engine/src/kernels/cuda/rdna_gr.cu`, 100% quant-agnostic):**
  - Fixed `fused_gr_safe_blocks` for ROCm 10.2 WGP mode (`units <= 30`, `cus_per_unit = 2`, 128 KiB LDS/WGP, `attr.localSizeBytes == 0`), lifting `T=6` from `48` blocks (3+3 waves) to `72` blocks (`9×8`, exact 2-wave balance for Phase 1 `n_rg=17` and Phase 2 `UB=128`, reserving 6 WGPs for `SIDE_MIXER=2`).
  - Cold-16-layer microbench (`bench_rdna_gr_fused`, `local=0`, 0 ULP bit-exact FNV-1a hashes, `gr_multi_parity` 32/32 PASS): `T=1 22.99 → 22.07 µs (-4.0%)`, `T=2..5` all faster (`24.70 / 27.10 / 27.99 / 33.08 µs`), **`T=6 37.77 → 34.51 µs (-8.6%)`**. Real E2E `rocprofv3`: `rdna_gr_bf16_fused<6>` **`34.8 → 32.9 µs (-5.5%)`**.
- **2. A2 — Coalesced Warp-Load + `__shfl` `Q4_K`/`Q5_K` & Single-Pass `ncols=5..8` for `Q4_K/Q5_K/Q6_K/IQ3_S/IQ4_XS` (`engine/src/kernels/cuda/rdna_mmvq.cu`, `engine/src/kernels/cuda/native_mmvq.cu`, 100% model-agnostic):**
  - Eliminated `2× qs`, `8× qh`, and `32× header` duplicate global/L1 loads in `rdna_kq_row_body` via 4-byte-aligned coalesced `uint64_t` warp loads (`18×8B = 144B` `Q4_K`, `22×8B = 176B` `Q5_K`) + `__shfl` + `MIN_B=2` for all `NC=1..8`, branchless opt-in `UseDsY` (kept default-OFF after micro-parity caught `3,800×` FP16 `ds.y` truncation error), and preserved exact `ncols=1` parity while enabling `rdna_kq_kernel` at `ncols >= 2` (`n_out >= 4096`) / `ncols >= 3` (`n_out < 4096`).
  - Fixed `native_mmvq()` where `w5_mmvq_max_batch` was silently chopping `ncols = 5..8` into two full weight-read launches (`4 + 1/2/3/4`) before `rdna_kq_mmvq` / `rdna_q6k_mmvq` could run — completely eliminating `40.83 ms` (`1,785` calls) of `native_mmvq_multi_kernel` in E2E decode!
  - **`b6_mmvq_bench` (RX 7800 XT) + 72-case exact parity (`types {12,13,23,14} × n_in {2048,2560,6144} × ncols {1..6}`: 0 mismatches `>1e-5`, `rel ≤ 1.46e-7`):**
    - `gdn qkv Q4_K`: `cols=2 0.0574→0.0398 ms (-30.7%)`, `cols=3 0.0784→0.0439 ms (-44.0%)`, `cols=4 0.0562→0.0471 ms (-16.2%)`, **`cols=5 0.0924→0.0504 ms (-45.5%)`**, `cols=8 0.0989→0.0616 ms (-37.7%)`.
    - `gdn qkv Q5_K`: `cols=2 0.0622→0.0444 ms (-28.6%)`, `cols=3 0.0804→0.0480 ms (-40.3%)`, `cols=4 0.0583→0.0504 ms (-13.6%)`, **`cols=5 0.0982→0.0540 ms (-45.0%)`**, `cols=8 0.1026→0.0649 ms (-36.7%)`.
    - `gdn qkv Q6_K`: **`cols=5 0.0618→0.0461 ms (-25.4%)`**, `cols=8 0.0744→0.0558 ms (-25.0%)`. `gdn out Q4_K cols=5`: `0.0533→0.0347 ms (-34.9%)`. `shexp up IQ3_S cols=5`: `0.0153→0.0106 ms (-30.7%)`.
    - `head Q5_K (248K×2560)`: `cols=2 1.364→0.946 ms (-30.6%)`, `cols=3 1.719→1.080 ms (-37.2%)`, `cols=4 1.308→1.194 ms (-8.7%)`, **`cols=5 2.306→1.314 ms (-43.0%)`**, `cols=8 2.595→1.668 ms (-35.7%)`.
- **3. A3 — `native_down_lds_n16_kernel<16/17/18/21/22>` `MIN_BLOCKS = 2 → 4` (`engine/src/kernels/cuda/iq_kernels_lds_fused.cuh`, all 5 Swift IQ formats):**
  - Real `rocprofv3`: `native_down_lds_n16_kernel<21>` **`25.6 → 23.4 µs (-8.6%)`** (`V=64, LDS=4096, SCR=0`), with concurrent `native_gu_fused_n64_kernel<21>` **`46.6 → 42.3 µs (-9.2%)`** and `<22>` **`42.4 → 39.4 µs (-7.1%)`**.
- **4. A4 — `dflash2` RDNA3/4 Q8 GEMM Routing (`engine/src/kernels/cuda/dflash2.cu`, 100% base-model/quant-agnostic):**
  - Auto-selects `v15` (`rows <= 512`) and `v19` (`rows > 512`) on `is_rdna34`, eliminating `V=232` `gemm8_kernel` and slow `v20` (`dflash2_gemm_bench` 0 ULP bitwise: `qkv 37.4→33.8 µs [-9.6%]`, `akp 10.9→7.5 µs [-31.2%]`, `sel 9.5→6.5 µs [-31.6%]`, `dflash2` E2E **`1.56–1.60 → 1.506–1.516 ms/r`**).
- **5. Real-HW E2E, KLD & Silicon Gates (`build-linux-gfx1101-q4lite/strata`, `Heretic IQ3_XXS + PLE-Q8_0`, `--spec 6 --draft-cap 6 --draft-conf 0.35 --suffix-draft 0`, `Rollovers=0`, `SWAP=(0,0)`):**
  - **Per-Round Decode Latency (apples-to-apples):** 1,024-tok HIP **`15.26 → 13.56 ms/r (-1.70 ms/r, -11.1%)`**; 1,024-tok 2-GPU CUDA `DFlash2` **`16.07 → 14.34 ms/r (-1.73 ms/r, -10.8%)`**; 256-tok HIP `14.40 → 13.86 ms/r`, `agent-q8` `14.10 → 13.57 ms/r`.
  - **Fixed-Baseline Float32 KLD Gate (`verify_kld_gate.py --vocab-size 248320 --fail-on-reject` vs Stage 2 `base.f32`):** **`KL = 0.000000`, `Max |ΔLogit| = 0.000000`, `Top-1 = 100.00%`, `Top-5 = 100.00%`, `Exact = YES`, `GOLD`**.
  - **`rocprofv3` Silicon Audit (`s3_win_results.db`):** **`0` kernels with `SCR > 0`**, `native_mmvq_multi_kernel` 100% eliminated, `V=232 gemm8_kernel` 100% eliminated; `CONTEXT SSOT CHECK` 0 violations.

---

<a id="hetero-2gpu-20261229"></a>

## 2026-12-29 — `RotG4:k5v4` Cooperative Split-K Decode (`6.7×–20.2×`), `65/35` Vocab-Parallel 202K `Q6_K` LM-Head (`KL=0`), & Fast Dev-Loop Microbenchmarks [Linux-ROCm10.2-headless-iGPU-cable]

Target: AMD Radeon RX 7800 XT (`gfx1101`, headless iGPU display, `174 MiB` desktop resident → `15,697 MiB` startup VRAM budget; `0-HIP / 0-ROCr` direct `/dev/kfd`) + NVIDIA GeForce RTX 3060 LHR (`sm_86`, `12,047.8 MiB` free, ClosedRM `595.112.07`, PCIe Gen3 x4, **`Rollovers = 0`, `SWAP = (0, 0)`**).

- **1. Design 1 — `RotG4:k5v4` Cooperative Multi-Q + Block-Wise Softmax + 2-Pass Split-K Decode (`glimmer_global_kv_2bit_gfx1101.hpp`, `kfd_global_kv_2bit.hpp`, `strata_glimmer_kfd.cpp`, `bench_kfd_rotg4_gfx1101.cpp`, Lean 4 Section 9):**
  - Replaced single-wave redundant `RotG4` decode with 2-pass Split-K (`S=32` for `M=1`, `S=16` for `M≤16`, `S=4` for `M≤64`, `4.06 MiB` VRAM scratch allocated only when `cold=1`, opt-out `STRATA_KFD_ROTG4_LEGACY=1`):
    - P1 (`glimmer_gqa16_global_rotg4_splitk_p1_kernel`): `VGPR=114, SGPR=30, LDS=8192 B` (0-bank-conflict `s_k[8][4][32]` + `s_v[8][4][32]`), `scratch=0 B`, Wave32, `strata::gfx1101::isa::lds_barrier()` (0 `buffer_gl0_inv`), SGPR uniform header (`readfirstlane`) + Wave32 `__shfl` register LUT + 8-token block-wise online softmax.
    - P2 (`glimmer_gqa16_global_rotg4_splitk_p2_kernel`): `VGPR=61, SGPR=51, LDS=0 B`, `scratch=0 B`, Wave32, deterministic ascending Split-K merge in rotated space + single inverse WHT-128 + 4-Q shared Sink-64/Recent-2048/Tree + gate.
  - **Real RX 7800 XT Microbench (`bench_kfd_rotg4_gfx1101`, DPM boosted, all PASS `max_diff ≤ 4.75e-6`):**
    - `38.4K M=1 AR`: `1L 25.202 → 1.611 ms` (`13L 327.6 → 20.9 ms`, **`15.64×`**, `max_diff=3.46e-7`)
    - `38.4K M=16 Tree`: `1L 25.509 → 3.797 ms` (`13L 331.6 → 49.4 ms`, **`6.72×`**, `max_diff=6.78e-7`)
    - `38.4K M=64 PF64`: `1L 53.694 → 11.287 ms` (`13L 698.0 → 146.7 ms`, **`4.76×`**, `max_diff=7.45e-7`)
    - `128K M=16 Tree`: `1L 85.899 → 10.000 ms` (`13L 1,116.7 → 130.0 ms`, **`8.59×`**, `max_diff=1.75e-6`)
    - `256K M=16 Tree`: `1L 420.712 → 20.796 ms` (`13L 5,469.3 → 270.3 ms`, **`20.23×`**, `max_diff=3.89e-6`)
    - `256K M=64 PF64`: `1L 828.390 → 70.694 ms` (`13L 10,769.1 → 919.0 ms`, **`11.72×`**, `max_diff=4.75e-6`)
  - **Real RX 7800 XT E2E 1-Var A/B (`1-GPU IQ3_S`, `--ctx 262144 --kv-2bit --chat`, `compressed=1 codec=rotg4:k5v4`, 11,143 tok Needle 3/3, `cold_blocks=142`, `SWAP=(0,0)`):**
    - Verify16: **`132.30 → 67.90 ms/r` (`1.95×`)**; Decode: **`54.46 → 102.22 tok/s` (`+87.7%`, `1.88×`)**; Prefill: **`332.37 → 426.33 tok/s` (`+28.3%`)**; Needle **3/3 PASS** (`COBALT-9184, Takahashi, 418.75 mV`), **16/16 exact Token IDs match**.

- **2. Design 2 (Pillar 2C) — `65/35` Vocab-Parallel 202K `Q6_K` LM-Head (`cuda_ffn_sm86.cu/hpp`, `glimmer_attention_gfx1101.hip`, `kfd_hetero_2gpu.hpp`, `kfd_df2_speculative.hpp`, `strata_glimmer_kfd.cpp`, Lean 4 Section 10):**
  - Splits 202,048-row `Q6_K` LM-Head at the measured hardware equilibrium **`V_amd = 131,328` (65.00%, `683.8 MiB`) / `V_nv = 70,720` (35.00%, `368.2 MiB`)** (opt-out `STRATA_KFD_NO_LM_SPLIT=1`, override `STRATA_KFD_LM_V_AMD`).
  - RTX 3060 runs CUDA Graph-captured Tile-8-SOA `lm_head_m1_q6k_argmax_kernel` / `lm_head_mma_q6k_argmax_kernel` + `lm_head_reduce_argmax_kernel` (`0 B` ptxas spills across all 68 kernels; `--lm-only` `M=1 1.003 ms / 330.5 GB/s [91.8% peak]`, `M=16 1.130 ms / 293.4 GB/s`, exact CPU FP32 argmax match) in parallel with RX 7800 XT `k_lm_q6k_4` + `glimmer_reduce_lmhead_argmax_pair_kernel` (`VGPR=10, SGPR=18, 0 B scratch, Wave32`), returning only `M × 8 B` (`128 B` for Verify16) for exact `KL=0` lexicographic argmax merge (with matching `sign_mul = ±1.0f` scaling and `Df2KfdEngine` `V_out_w_` clamp preserving full-202K selector weights).
  - **Real 2-GPU `Q4_K_M` 1-Var A/B (`--gpu2 cuda --dflash2 tree --profile-v16`, `k=20`, exact `27/27` rounds & `100%` identical Token IDs incl. `200007`/`172936`/`200008`, `Argmax 16/16`, `M=1 BOS replay 3/3`):**
    - `OFF` (100% AMD `202,048`): `lm_head_q6k+red = 2.0807 ms`, Verify16 **`34.0006 ms/r` (`min 33.9982`)**, DFlash2 `39.0265 ms/r` (`59.79 tok/s`), `amd_vram = 14,999.9 MiB`.
    - `70/30` (`141,440 / 60,608`): `lm_head_q6k+red = 1.4820 ms (-28.8%)`, Verify16 **`33.6089 ms/r` (`min 33.4908`)**, DFlash2 `38.5339 ms/r` (`60.55 tok/s`), `amd_vram = 14,684.1 MiB (-315.8 MiB)`.
    - **`65/35` (`131,328 / 70,720`, ADOPTED):** `lm_head_q6k+red = 1.3829 ms (-33.5%, -698 µs)`, Verify16 **`33.5083 ms/r` (`min 33.4062`, `-0.492 ms/r`)**, DFlash2 `38.4642 ms/r` (`60.66 tok/s`), `amd_vram = 14,631.4 MiB (-368.5 MiB)`.
  - **Combined 256K `compressed=1` (`RotG4 Split-K` + `65/35 LM-Head`) on `2-GPU Q4_K_M` (`11,143` tok Needle 3/3, `--ctx 262144 --kv-2bit --chat --max-tokens 32000`):**
    - `Prefill = 488.93 tok/s`, `Decode = 104.59 tok/s` (`verify = 66.20 ms/r`, `avg_accept = 7.5 tok/r`), `amd_vram = 15,204.6 MiB` (`<= 15,872 MiB`), `nv_vram = 4,006.2 MiB`, Needle **3/3 PASS** (`COBALT-9184, Takahashi, 418.75 mV`), **16/16 exact Token IDs** matching uncompressed FP16.
  - **Verification Gates:** `test_kfd_native_cxx23` PASS, `test_kfd_wave_abcd_ports` **36/36 PASS**, `test_citri_ports_cxx23` **9/9 PASS**, `bench_cuda_ffn_sm86 --self-test` PASS, `ci_hardware_free_all.py --kfd-fast` **11 PASS / 0 FAIL**, Lean 4 (`StrataCitriPortsProofs.lean` incl. Sections 9–10, `StrataHetero2GpuProofs.lean`, `StrataKfdWavePortsProofs.lean`, `StrataDualGpuHeteroProofs.lean`) **ALL PASS (`0 sorry / 0 axiom / 0 warnings`)**, `SWAP = (0, 0)`, `Rollovers = 0`.

- **3. Qwen4-35B-A3B Swift GGUF — Stage 1: RTX 3060 12 GB VRAM Resident / Tiered PLE Engine (`cuda_ple_sm86.h/cu`, `bench_cuda_ple_sm86.cpp`, `ngram.hpp/cpp`, `generate.cpp`, Lean 4 Section 11):**
  - Built pure-C-ABI shared library `build-kfd-native/libstrata_cuda_ple_sm86.so` (`dlopen` from HIP `build-linux-gfx1101-q4lite/strata` via `STRATA_PLE_CUDA_VRAM=1`, `STRATA_PLE_CUDA_RESERVE_MIB`, zero CUDA/HIP header collision, zero `cudaHostRegisterMapped`, strictly `cudaHostAlloc` + `cudaMemcpyAsync` DMA + pre-captured `T=1..6` CUDA Graphs + overlapped host-tail decode for >12 GB tables). `ptxas -v`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across all 6 kernels (`10–22` regs, `0` barriers, `0 B` smem). Lean 4 Section 11 (`5` theorems) PASS (`0 sorry / 0 axiom / 0 warnings`).
  - Also fixed 8 pre-existing ROCm 10.2 compile errors in `build-linux-gfx1101-q4lite/strata` (`swift_w11_deferred_moe_hc_qsa_gfx1101.hpp`, `strata_reader.cpp`, `swift_rdna3_asm_persistent_dispatch_w6_gfx1101.hpp`, `gfx1101_kv_k5v4_flash_decode.cuh`, `layer_qsa_block_ple.inl`, `dflash2_runtime.inl`, `mtp_prefill_draft.inl`, `prefill_run_qsa.inl`) and guarded `generate.cpp` (`ple_auto_ram`, `ple_direct_rows_per_s`, SSD keep-alive log) against double-loading when `cuda_vram_active()`.
  - **Standalone RTX 3060 Verification (`bench_cuda_ple_sm86`, `Replays 902→902 (+0)`, `Rollovers=0`, `SWAP=(0,0)`):**
    - `Qwen4-35B-A3B-PLE-IQ4_NL.gguf` (`10,986.57 MiB`): **100.0% VRAM resident (`HOST=0 MiB`)**, upload `4.29 s (2.68 GB/s)`, **BIT-EXACT PASS (`max_abs_diff=0.0, f32_bit_mismatches=0, raw_mismatches=0`)**, `T=1 18.7 µs`, `T=6 32.0 µs`, `T=1024 2.59 ms`, `T=8192 20.07 ms (3.11 GB/s)`.
    - `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`20,752.42 MiB`, `RES=1024`): **Tiered `VRAM=10,959.81 MiB (52.8%) + RAM=9,792.61 MiB`**, upload `9.98 s (2.18 GB/s)`, **BIT-EXACT PASS (`0` mismatches)**, `T=1 18.6 µs`, `T=6 32.0 µs`, `T=1024 2.586 ms`, `T=8192 20.034 ms (3.12 GB/s)`.
  - **Same-Process HIP (ROCr 10.2) + CUDA (ClosedRM `595.112.07`) E2E 1-Var A/B (`build-linux-gfx1101-q4lite/strata`, `Heretic IQ3_XXS + PLE-Q8_0 + dflash2-q8.df2p + draft_vocab_ja_code_95k`, `--expert-cache auto` [`10,160` VRAM slots, `0.00` CPU experts], `CUDA_VISIBLE_DEVICES` UNSET, `STRATA_DRIVE_TEMP` UNSET, `Replays 902→902 (+0)`, `Rollovers=0`, `SWAP=(0,0)`):**
    - **Code Decode (`84 → +256` tokens, greedy, ALL 4 arms 100% bit-exact `TOK_SHA=3d8e4941`, `EXIT_RC=0`):**
      - `[B_dir]` `--ple-io direct`: **`148.95 tok/s`**, `verify host = 0.275 ms/r`, `9,384` SSD reads (`39.6 MB`, `blocked 78.99 ms`).
      - `[B_mmap]` `--ple-io mmap`: **`148.40 tok/s`**, `verify host = 0.213 ms/r`.
      - **`[A1]` `STRATA_PLE_CUDA_VRAM=1 RESERVE=2048 STRICT_ZERO_SSD=1`**: **`150.51 tok/s (+1.05%)`**, `verify host = 0.037 ms/r (-86.5%)`, **`0 SSD reads`**, `VRAM=9,933.8 MiB (47.9%) + RAM=10,818.6 MiB` (`-9.70 GiB` RAM vs full `--ple-io ram`, keeping `2,048 MiB` RTX 3060 reserve for Stage 2 `DFlash2`).
      - **`[A2]` `+ STRATA_SWIFT_VERIFY_PLE_Q8=1`**: **`149.91 tok/s`**, `verify host = 0.032 ms/r (-88.4%)`, **`0 SSD reads`**, 100% bit-exact `3d8e4941`.
    - **8K Fresh Prefill (`8,190 → +32` tokens, greedy, ALL 4 arms 100% bit-exact `TOK_SHA=2eb2d03c`, `EXIT_RC=0`):**
      - `[P_dir]` `--ple-io direct`: Prefill **`2,661.19 tok/s`** (`2,751.2` engine), **PLE wait `151.4 ms`**, TTFT `5,936.8 ms`, `64,286` SSD reads (`274.6 MB`, `blocked 297.30 ms`), Decode `106.13 tok/s` (`host 0.120 ms/r`).
      - `[P_mmap]` `--ple-io mmap`: Prefill **`2,574.18 tok/s`** (`2,660.3` engine), **PLE wait `223.4 ms`**, TTFT `6,082.2 ms`, Decode `103.21 tok/s` (`host 0.413 ms/r`).
      - **`[P_A1]` `STRATA_PLE_CUDA_VRAM=1 RESERVE=2048 STRICT_ZERO_SSD=1`**: Prefill **`2,766.07 tok/s (+3.94% vs direct, +7.45% vs mmap; 2,863.4 engine)`**, **PLE wait `3.5 ms` (`-97.7% / 43.3×` vs direct, `-98.4% / 63.8×` vs mmap!)**, **TTFT `5,669.9 ms` (`-266.9 ms` vs direct, `-412.3 ms` vs mmap)**, **`0 SSD reads`**, Decode `105.63 tok/s` (`host 0.041 ms/r`).
      - **`[P_A2]` `+ STRATA_SWIFT_VERIFY_PLE_Q8=1`**: Prefill **`2,763.21 tok/s`** (`2,860.3` engine), **PLE wait `3.5 ms`**, **TTFT `5,694.3 ms`**, **`0 SSD reads`**, Decode `105.02 tok/s` (`host 0.036 ms/r`), 100% bit-exact `2eb2d03c`.
    - **Stage 2 Bottleneck Finding (from Code A/B `18.29 ms/r` wall budget):** `verify wait for rings = 14.15 ms/r (77.4%)`, `dflash2 = 1.96 ms/r (10.7%, 694 MiB RX 7800 XT VRAM)`, and **`~2.05 ms/r (11.2%)` unaccounted host/launch/sync overhead between rounds** — moving `DFlash2 Q8` (`694 MiB`) into the reserved `2,048 MiB` RTX 3060 slot + pipelining + removing the `~2.05 ms/r` gap is the Stage 2 lever to push Qwen4 decode past `250–300+ tok/s`.

- **4. Qwen4-35B-A3B Swift GGUF — Stage 2: RTX 3060 Resident `DFlash2` + `sm_86` 2-Bit Screened Draft Head + Decoupled Low-VGPR MoE `native_gu_fused_n64_kernel<16/17/18/21/22>` (`cuda_dflash2_sm86.h/cu`, `bench_cuda_dflash2_sm86.cpp`, `dflash2.{hpp,cpp}`/`dflash2_{runtime,ring}.inl`, `native_head.{hpp,cpp}`, `iq_kernels_lds_fused.cuh`, `iq_kernels.cu`, `generate.cpp`, Lean 4 Sections 12–13):**
  - **Stage 2A (RTX 3060 `DFlash2` CUDA Engine, `libstrata_cuda_dflash2_sm86.so`, `STRATA_DFLASH2_CUDA=1`):** Pure-C-ABI `dlopen` engine (strictly `cudaHostAlloc` + `cudaMemcpyAsync`, zero `cudaHostRegisterMapped`, 8 pre-captured CUDA Graphs, dual-stream `fork=1`, Tensor Core attention + `STRATA_DF2_GEMM_TC=1`, 2-row/warp planar `Q6_K` head `0.905 → 0.628 ms`, plus opt-in zero-LUT 2-bit screened draft head + planar `Q6_K` Top-256 rescore -> Top-16 under `STRATA_DF2_HEAD_SCREEN_2BIT=1|2` [`+52.4 MiB` NV VRAM, `head+topk 0.697 → 0.469 ms`]). `ptxas -v`: **`0 B` stack frame / `0 B` spill stores / `0 B` spill loads** across all 34 kernels; `bench_cuda_dflash2_sm86` (`M_ROWS = 1116` partial tail CTA selftest) PASS (`max_diff <= 1e-3`): **`dflash2-q8.df2p` `2.144 → 1.924 ms/r`** (`752.5 MiB` NV, `0 MiB` AMD), **`dflash2-q4.df2p` `1.839 → 1.614 ms/r`** (`450.5 MiB` NV, `0 MiB` AMD).
  - **Stage 2B (RX 7800 XT Decoupled Low-VGPR MoE `gu`/`down` Synergy):** Fixed the mutually exclusive dispatch bug where `native_gu_fused_n64_kernel` required `qwen4_subwarp == true` while `native_down_lds_n16_kernel` required `!g_qwen4_subwarp`, and extended `native_gu_fused_n64_kernel` from `{18,21,22}` to all 5 Swift IQ formats `{16,17,18,21,22}` (`iq_kernels_lds_fused.cuh`, `iq_kernels.cu`). Real `rocprofv3` silicon audit (`s2_win_results.db`): **`SCR = 0 B`** across 100% of dispatched kernels; all 5 `native_gu_fused_n64_kernel<16/17/18/21/22>` dropped **`VGPR 200–208 → 64`** (4 waves/SIMD full occupancy), freeing CU registers so `STRATA_SIDE_MIXER=2 + STRATA_DF_BRANCH=1` overlaps cleanly and collapses inter-kernel bubbles **`3.61 → 0.87 ms/r (-76%)`**!
  - **Real 1-Var Isolation (`prompt_code_real.ids`, 84→+256 tok, `--draft-conf 0.35 --draft-cap 6 --suffix-draft 0`, ALL `RC=0`, `Rollovers=0`, `SWAP=(0,0)`):**
    - `B0` (`HS2` + `10,240/10,240 ar_on()`): `1,407.6 ms` (`181.87 tok/s`, `SHA=fe7a688e`, `1,440 MiB` free AMD VRAM).
    - `B1` (`+ SIDE_MIXER=2 DF_BRANCH=1`, without `GU_FUSED_N64`): `1,434.1 ms` (`178.51 tok/s`, `+26.5 ms` CU starvation).
    - `C0` (`+ GU_FUSED_N64=1` alone): `1,396.7 ms` (`183.29 tok/s`, `-10.9 ms`, bit-exact `fe7a688e`).
    - `C2` (`GU_FUSED_N64=1 + DF_BRANCH=1`): `1,362.2 ms` (`187.92 tok/s`, `-34.5 ms`, bit-exact `fe7a688e`).
    - `C1` (`GU_FUSED_N64=1 + SIDE_MIXER=2`): `1,343.7 ms` (`190.52 tok/s`, `-53.0 ms`, bit-exact `fe7a688e`).
    - **`B2` (`GU_FUSED_N64=1 + SIDE_MIXER=2 + DF_BRANCH=1`, ADOPTED):** **`1,339.0 ms` (`191.19 tok/s`, `-68.6 ms` vs `B0` / `-95.1 ms` vs `B1`, `14.40 ms/r`, 100% bit-exact `fe7a688e`)**; with `dflash2-agent-q8.df2p`: **`1,282.7 ms` (`199.58 tok/s`, `2.91 tok/r`)**; with 2-GPU CUDA `dflash2-q4.df2p`: **`1,389.8 ms` (`184.20 tok/s`, `2,088 MiB` free AMD VRAM)**.
  - **Real 1,024-Token C++23 Code Generation (`--draft-conf 0.35 --draft-cap 6 --suffix-draft 0`, `Rollovers=0`, `SWAP=(0,0)`):**
    - Stage 1 Baseline (`L0_base_s1_1024`, `dflash2-q8`, `676 MiB` free AMD VRAM): **`204.20 tok/s`** (`5,014.8 ms`, `18.24 ms/r`, `3.73 tok/r`).
    - **Stage 2 HIP Winner (`L1_stage2_hip_1024`, `agent-q8`, `1,440 MiB` free AMD VRAM):** **`232.14 tok/s`** (`4,411.1 ms`, **`15.26 ms/r [-16.3%]`**; with `dflash2-q8` at `--max-context 16384`: **`230.26 tok/s`**, `15.44 ms/r`).
    - **Stage 2 2-GPU CUDA `DFlash2` Winner (`L2_stage2_cu_1024`, `agent-q8`, `2,088 MiB` [+1,412 MiB] free AMD VRAM):** **`219.76 tok/s`** (`4,659.6 ms`, `16.07 ms/r`, `0 MiB` AMD draft VRAM; `dflash2-q4`: **`213.88 tok/s`** at `--max-context 16384`).
  - **Exact Float32 KLD Gate (`STRATA_DUMP_FIRST_LOGITS` + `tools/verify_kld_gate.py --fail-on-reject`, `1×248320`):**
    - `stage2_n64_side2_dfbr`: **`KL = 0.000000`**, `Max |ΔLogit| = 0.000000`, `Top-1 = 100.00%`, `Top-5 = 100.00%`, `Exact = YES`, **`GOLD`**.
    - `stage2_kq_dsy`: **`KL = 0.000000`**, `Max |ΔLogit| = 0.000000`, `Exact = YES`, **`GOLD`**.
  - **64K (`FP16 KV`) & 128K (`INT8 KV`) Bilingual 3-Needle-in-a-Haystack (`蒼穹観測所・霧島第七棟`, `ORION-84729-K`, `strata_leansparse_ix_pool`, `--prefill 2048`, `Rollovers=0`, `SWAP=(0,0)`):**
    - **64K FP16 KV (`59,999` prompt tokens):** 1-GPU HIP DFlash2 fell off the expert cliff (`9,798/10,240`, `50.7 MB` decode file reads, `1,572.66 tok/s` PF, `112.73 tok/s` Dec, Needle `3/3`) vs **2-GPU RTX 3060 CUDA DFlash2 (`STRATA_DFLASH2_CUDA=1`)**: kept **`10,240/10,240` zero-doorbell all-resident graph + `798 MiB` free**, **`0.0 MB` decode file reads**, **`1,599.86 tok/s` PF (+1.7%)**, **`117.46 tok/s` Dec (+4.2%)**, **Needle `3/3` PASS**!
    - **128K INT8 KV (`121,999` prompt tokens):** 1-GPU HIP DFlash2 fell off the expert cliff (`9,682/10,240`, `88.7 MB` decode file reads, `1,754.98 tok/s` PF, `109.50 tok/s` Dec, Needle `3/3`) vs **2-GPU RTX 3060 CUDA DFlash2 (`STRATA_DFLASH2_CUDA=1`)**: kept **`10,240/10,240` zero-doorbell all-resident graph + `662 MiB` free**, **`0.0 MB` decode file reads**, **`1,781.27 tok/s` PF (+1.5%)**, **`112.26 tok/s` Dec (+2.5%)**, **Needle `3/3` PASS**!
  - **Verification Gates:** `ci_hardware_free_all.py --kfd-fast` **11 PASS / 0 FAIL**, Lean 4 (`StrataCitriPortsProofs.lean` incl. Sections 12–13) PASS (`0 sorry / 0 axiom / 0 warnings`), `test_kfd_native_cxx23` / `test_kfd_wave_abcd_ports` (36/36) / `test_citri_ports_cxx23` (9/9) / `bench_cuda_dflash2_sm86` ALL PASS.

---

<a id="hetero-2gpu-20261228"></a>

## 2026-12-28 — Remote 40-Commit / Citri v3 Silicon Audit, DRM `Writeback` `+512 MiB` Fix, 64 MiB MALL X-Group Swizzle, `Q6_K` LM-Head `NT_STAGGER+LDS`, Spill-Aware `head_screen` Planner, & 38.4K `RotG4` Profile [Linux-ROCm10.2-headless-iGPU-cable]

Target: AMD Radeon RX 7800 XT (`gfx1101`, physical monitor on Ryzen 7 9700X iGPU `card3-DP-3`, `0.72–1.17 GiB` Wayland desktop EGL still resident on `0000:03:00.0`; `0-HIP / 0-ROCr` direct `/dev/kfd`) + NVIDIA GeForce RTX 3060 LHR (`sm_86`, `12,157 MiB`, ClosedRM `595.112.07`, PCIe Gen3 x4, **`Replays Since Reset = 0`, `Rollovers = 0`, `SWAP = (0, 0)`**).

- **1. Remote 40-Commit (`23654c685` Citri v3) Build Fixes & Real-Silicon Verification:**
  - Fixed `kfd_http_server.hpp` (`uint64_t ka_ms` `-Werror=conversion`) and `proofs/lean/StrataCitriPortsProofs.lean` (`Nat.mod_le`); ROCm 10.2 `glimmer_hsaco_offline --strict-gfx1101` passed all 5 HSACOs (`0 B` scratch, Wave32, `<= 32 KiB` LDS); `ptxas -v` confirmed `0 B` spills across all `sm_86` kernels; `test_citri_ports_cxx23` 9/9 PASS.
  - **Static Kernargs in VRAM (`07a75b498`) 1-Variable A/B (`--gtt-kernargs` vs default VRAM):** `1-GPU IQ3_S` Draft **`4.827 → 4.576 ms/r` (`-251 µs/r`, `-5.2%`)**, Verify16 **`39.389 → 39.203 ms/r`** (later `38.94 ms/r`, `min 38.80 ms/r`).
  - **RTX 3060 CUDA Graph (`3d3d4f16b`) + `sm_86` Unpack (`c7c8da60b`/`ef740401d`):** `bench_cuda_ffn_sm86` (`Q4_K_M`, `k=20`) passed `42/42` CPU FP32 cosine (`0.99999985–1.00000000`), exact FP16 RNE & direct-vs-graph byte parity (`M=1/16/32`), `M=64 blk.36` compute **`0.931 → 0.697 ms` (`-25.1%`)**, `M=16 blk.2` graph **`371.8 → 361.2 µs` (`-10.5 µs/layer`)**; E2E `2-GPU Q4_K_M` (`k=29`) Verify16 **`38.611 → 38.491 ms/r` (`min 38.204 ms/r`)**.

- **2. DRM Virtual `Writeback` Connector Bug Fix (`kfd_driver.hpp` + `test_kfd_native_cxx23`):**
  - Linux virtual `card1-Writeback-1/status = "unknown"` had forced `display_on_render_device() == true` on headless dGPUs, clipping `15,872 → 15,360 MiB`. Skipping `Writeback*` reclaimed **`+512 MiB` live budget (`14,634 → 15,143 MiB`)**:
  - `2-GPU Q4_K_M` auto-k Verify16: **`38.491 → 36.198 ms/r` (`-2.293 ms/r`, `+6.33%`, `k=29→26`)**.
  - `2-GPU Q4_K_M` auto-k PF512 8K (`10,081 tok`): **`571.27 → 521.27 ms/tile` (`896.2 → 982.2 tok/s`, `+9.59%`, `k=31→27`)**, 10K Prefill **`785.2 → 848.9 tok/s` (`+8.11%`)**.

- **3. Infinity Cache (64 MiB MALL) X-Group Swizzle (`glimmer_dflash2_gfx1101.hip` + Lean 4 General Bijection Theorems):**
  - Proved general bijection (`mall_swizzle_bounds`, `mall_unswizzle_swizzle_id`, `mall_swizzle_unswizzle_id`) for all `X, R, G > 0` in `proofs/lean/StrataCitriPortsProofs.lean` (`0 sorry / 0 axiom / 0 warnings`).
  - **1-Variable `ffn_gu128_*` Sweep (`1-GPU IQ3_S` PF512 8K, `10,081 tok`, exact `Token IDs` match, `ΔKLD=0`):**
    - `G=0a`: `521.083 ms` (`982.57 tok/s`), `ffn_gu128` `273.27 ms`, 10K `11,942.0 ms` (`844.17 tok/s`)
    - `G=32`: `513.381 ms` (`997.31 tok/s`), `ffn_gu128` `266.91 ms`, 10K `11,792.3 ms` (`854.88 tok/s`)
    - **`G=16` (ADOPTED):** **`509.920 ms` (`1,004.08 tok/s`, `-11.28 ms / +2.19%`)**, `ffn_gu128` **`265.08 ms` (`-8.19 ms`)**, 10K **`11,734.8 ms` (`859.07 tok/s`, `-204 ms / +1.76%`)**
    - `G=8`: `512.403 ms` (`999.21 tok/s`), `ffn_gu128` `266.69 ms`, 10K `11,761.6 ms` (`857.11 tok/s`)
    - `G=0b`: `521.324 ms` (`982.12 tok/s`), `ffn_gu128` `272.74 ms`, 10K `11,934.8 ms` (`844.67 tok/s`)
  - **`2-GPU Q4_K_M` PF512 8K (`k=27`):** `ffn_gu128_q44` **`150.00 → 146.30 ms` (`-3.70 ms`, `-2.47%`)**.
  - **1-Variable `DOWN_G` Sweep (`GU=16` fixed):** Weights `> 64 MiB` (`q4k/q5k/q6k pf128`, `71–104 MiB`) improved at **`G=8`** (`q4k 19.47→19.36 ms`, `q5k 17.21→17.07 ms`, `o_proj_q4k 22.36→22.28 ms`, 10K `11,781 → 11,735 ms`); weights `< 64 MiB` (`iq3s/iq3xxs` down, `48–55 MiB`) regressed `+0.37–0.43 ms` and were kept unswizzled (`0`, logged in SSOT).

- **4. `Q6_K` LM-Head (`gemm_wmma_q6k_lmhead_argmax_kernel<4>`) `NT_STAGGER` + `8 KiB` LDS `s_X` + `sched_barrier`:**
  - Dropped VGPR `158 → 115` (`0 B` scratch, `<= 128` 2× occupancy): `lm_head_q6k+red` **`2.227 → 2.123 ms` (`-104 µs/r`, `-4.7%`)** on `1-GPU IQ3_S` (`V16 40.10 → 39.92 ms/r`, `Argmax 16/16` & `Token IDs` exact) and **`2.067 → 2.025 ms` (`-42 µs/r`)** on `2-GPU Q4_K_M`; `BN_WAVES=2` (`M=1 AR`) kept un-staggered (`35.02 tok/s`, `0` regression).

- **5. Spill-Aware Optional `head_screen` Admission Planner (`kfd_hetero_2gpu.hpp` + Lean 4 Section 8):**
  - 1-Variable `--no-head-screen` A/B proved `head_screen ON` wins `-1.05 ms/r` on `1-GPU IQ3_S` (`38.94 vs 39.99 ms/r`), whereas reserving `502 MiB` on tight `2-GPU Q4_K_M` forces `+3–4` extra NV FFN blocks (`k=22→26`, `k=24→27`), losing `-0.89 ms/r` on V16 and `-41.1 ms/tile` on PF512.
  - Wired `compute_hetero_split_with_optional_head_screen` (proved in Lean 4: never increases `split_blocks` vs no-hs, preserves free win when `kHs ≤ kNo`): on `2-GPU Q4_K_M` (`~736 MiB` desktop EGL), Verify16 **`36.20 → 35.31 ms/r` (`k=22`)**, PF512 8K **`521.3 → 480.2 ms/tile` (`1,066.3 tok/s`, `k=24`)**, 10K Prefill **`848.9 → 905.4 tok/s` (`-742 ms / +6.7%`)**, Decode **`245.97 tok/s`**; under heavy `1.15 GiB` desktop EGL load, default auto-k improved **`38.49 → 37.00 ms/r` (`-1.49 ms/r`)**.

- **6. Long-Context `38.4K` `RotG4:k5v4` (`--kv-2bit --ctx 262144`) Profile Discovery:**
  - `1-GPU IQ3_S` (`38,401` prompt tokens, `VRAM budget 15,150 MiB`, `Target KV commit dispatches=1`, `Argmax 16/16` exact): Verify16 **`104.80 ms/r`**, Prefill **`383.4 tok/s` (`100.16 s`)**, Decode `143.5 tok/s` (`avg_accept=15.75`).
  - **`qknorm+attn (x52) = 68.91 ms (65.76%!)`** — 13 Global `RotG4` layers run 256× redundant single-wave decodes (`VGPR=42, LDS=0 B`). Next-phase cooperative GQA-16 / multi-row shared decode design saved in [`docs/research/RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md`](research/RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md).
  - **Verification Gates:** `ci_hardware_free_all.py --kfd-fast` **11 PASS / 0 FAIL**, `test_kfd_wave_abcd_ports` **32/32 PASS**, `test_kfd_native_cxx23` PASS, `test_citri_ports_cxx23` **9/9 PASS**, Lean 4 (`StrataHetero2GpuProofs.lean` + `StrataCitriPortsProofs.lean` + `StrataKfdWavePortsProofs.lean` + `StrataDualGpuHeteroProofs.lean`) **ALL PASS (`0 sorry / 0 axiom / 0 warnings`)**, `app/host` UI tests **22/22 + 206/206 + `typecheck` + `vite build` PASS**.

---

## 2026-12-27 [Linux-ROCm10.2-headless] Glimmer desktop and dual-GPU prefill

`rx7800xt-opt` from `c47637983`, RX 7800 XT + RTX 3060, KLDQ-v4 MCKP Q4_K_M with INT4 Q4_K DFlash-2. [Measurements and reproduction](bench-results/kfd-desktop-prefill-20261227/README.md).

- **WIN, OS-specific** — matched llama4 input, 12-request prefill. At 256K capacity (48/78), 8.099 → 7.212 s, peak RX 15441 MiB, max KLD 0.0004262. At 32K (29/78), 6.740 → 4.871 s, peak RX 15522.3 MiB, max KLD 0.0002064. Both within 15872 MiB with Needle 3/3, swap 0 B, 38/38 text matches each. Chat prefill/decode 380.59/83.395 and 495.965/111.815 tok/s respectively. Longest input approximately 2K tokens.
- **WIN for transcription, REGRESSION for fixed decode, OS-specific** — at 32K the merged baseline versus the full change yielded 1/4 → 4/4 new transfers, Needle 2/3 → 3/3, chat 104.025 → 111.815 tok/s and fixed 144.908 → 128.031 tok/s. Input IDs changed. Same-ID KLD applies only to the prefill comparison.
- **NEUTRAL, OS-specific** — CUDA Graph at 4K yielded under 0.4% on both decode suites. Excluded. Three desktop profiles including RX-only IQ3_S at 32K passed the multi-turn smoke test.

<a id="hetero-2gpu-20261227"></a>

## 2026-12-27 — `gfx1101` Q6_K PF128, Q6_K Split-K + 8 KiB LDS, Q4/Q5/Q6 `NT_STAGGER`, Fused `Q+Gate`, Full DF2 `Q8_0`, & External VRAM Guard [Linux-ROCm10.2-display]

Target: AMD Radeon RX 7800 XT (`gfx1101`, display attached during this run with `~937–1,260 MiB` external desktop VRAM; `0-HIP / 0-ROCr` direct `/dev/kfd` + PM4 + SDMA v6) + NVIDIA GeForce RTX 3060 LHR (`sm_86`, `12,157 MiB`, ClosedRM `595.112.07`, PCIe Gen3 x4, **`+0` replays across entire session: `Replays Since Reset = 1961 → 1961`, `Rollovers = 0`, `SWAP = (0, 0)`**).

- **1. ROCm 10.2 Strict HSACO Build, Full 49-Tensor `DFlash-2 Q8_0`, Base-Model Guard & External VRAM Cap Guard:**
  - Updated `gen_hsaco_metadata.py` + `test_kfd_hsaco_metadata.py` to accept ROCm 10.2 clang 24 target triple `amdgpu11.01-amd-amdhsa-unknown-gfx1101` (`--strict-gfx1101` PASS: `0 B` scratch, Wave32, `<= 32 KiB` LDS across all kernels; `test_kfd*py` 39/39 PASS).
  - Implemented full 49-tensor `DFlash-2 Q8_0` (`kfd_df2_wave_bc.hpp`, `kfd_df2_speculative.hpp`): native Q8_0 Tile-16-SOA for `conv_proj` (10) + `selector_hidden` (1), 1 MiB chunked Q8_0→BF16 expansion for `selector_predecessor`/`selector_successor` (`+92.49 MiB` VRAM), `+160 MiB` budget margin, and automatic `[WARN] [DF2 BASE-MODEL MISMATCH]` detection via `general.base_model.0.name` / `dflash.context_length` (`glimmer_gguf_schema.hpp`).
  - Added live external desktop VRAM subtraction (`/sys/class/drm/renderD<minor>/device/mem_info_vram_used`) in `strata_glimmer_kfd.cpp` before `HeteroSplitPlan::compute`, fixing `Q4_K_M` display-attached `peak_amd` **`16,161.4 MiB (vram_ok=false) → 15,570.0 MiB (vram_ok=true)`** even with `~1.2 GiB` desktop VRAM resident.
  - **Lean 4 Formal Verification (`proofs/lean/StrataHetero2GpuProofs.lean`):** Fixed Theorem 44 NV split (`11500 → 11800` MiB) and extended to **53/53 theorems PASS** (`0 sorry / 0 admit / 0 axiom / 0 warnings`): Q8_0 `conv_proj`/`selector` alignment & VRAM fit (45–48), `Q6_K PF128` byte partition / 16 KiB LDS / 4× weight reuse (49–51), `Q6_K Verify16` 8 KiB LDS + Split-K=4 partition (52), and `NT_STAGGER` `kb_phase` bijection & row-parity invariance (53).

- **2. RTX 3060 `sm_86` Cleanups + `gfx1101` `Q6_K PF128` + `k_speed=20` Global Optimum (`2-GPU Q4_K_M` Prefill):**
  - `cuda_ffn_sm86.cu`: deleted unused `ffn_gemm_q6k_raw_kernel` (0-warning nvcc), set `100 KiB` SMEM carveout (`cudaSharedmemCarveoutMaxShared`) on `MT=4` kernels, and skipped wasted `quantize_f16_to_i8_sm86_kernel` (`408` launches/PF512 tile) on non-IQ3 layers (`hetero_wait_nv` `58.1 → 49.68 ms` at `k=22`; `MT=4` confirmed at ~83% of GA106 FP16→FP32 Tensor Core roof: `19.8 / ~24 TFLOPS`).
  - `gemm_wmma_q6k_tile16_pf128_kernel<128/256>` (`16,384 B` LDS, `0 B` scratch, Wave32): `ffn_down_other (Q6_K, x9)` **`30.40 ms (3,378 us/call) → 21.79 ms (2,421 us/call)` (`-28.3%` / `1.40×` faster)**; full-vocab KLD vs `PF1` scalar exact (`8 × 202,048`): **mean `0.000002`, max `0.000014` (`GOLD`, Top-1 `100.00%`, Top-5 `100.00%`)**.
  - Updated `HeteroSplitPlan::compute` `heavy_ffn` `k_speed = 20`: **PF512 tile `1,048 → 1,133.3 tok/s` (`+8.1%`, `hetero_wait_nv = 4.60 ms = 1.02%`)**, **2K Prefill `806.3 → 870.4 tok/s` (`+8.0%`)**, M=1 AR `28.49 tok/s`.

- **3. `gfx1101` Verify16 & Draft Kernel Breakthroughs (`Q6_K` Split-K/LDS + `Q4_K` Fused `Q+Gate` + `Q4/Q5/Q6` `NT_STAGGER`):**
  - Enabled `gridDim.z` Split-K (`v16_sk_down=4`) + `8,192 B` LDS X-staging (`kStageX=true`) + `NT_STAGGER` on `gemm_wmma_q6k_tile16_f16_body<1>` (`113` VGPR, `0 B` scratch) and `NT_STAGGER` + prefetch on `gemm_wmma_q5k_tile16_f16_kernel<1>` (`107` VGPR, `0 B` scratch); wired `Q4_K` fused `Q+Gate` pair (`42/52` layers of `Q4_K_M`, `104` VGPR) and `NT_STAGGER` on `k_wmma_q4k` (`110` VGPR) + `k_wmma_q4k_gu` (`127` VGPR).
  - **`2-GPU Q4_K_M` Verify16 (`k=19`):** **`36.51 → 33.60 ms/r` (`-2.91 ms/r` / `+8.66%`, `min = 33.29 ms/r`, `first = 33.49 ms`, `Argmax 16/16` exact, `1.17×` faster than `1-GPU IQ3_S`)**; stage wins: `ffn_down_q6k` `2.508 → 1.755 ms/r` (`-30.0%`), `o_proj_other (Q5_K)` `3.136 → 2.529 ms/r` (`-19.4%`), `ffn_gu_q4k_fused` `11.90 → 11.50 ms/r` (`-3.3%`), `ffn_down_q5k` `4.66 → 4.55 ms/r`, `ffn_down_q4k` `2.07 → 2.02 ms/r`.
  - **Full-Vocab KLD (`16 × 202,048` `Q4_K_M k=20` Verify16 vs `M=1 AR`):** **mean `0.000041`, max `0.000400` (`GOLD`, Top-1 `100.00%`, Top-5 `98.75%`)**.
  - **`1-GPU IQ3_S` Verify16 & DFlash-2 Draft:** Verify16 **`39.61 → 39.30 ms/r`** (`min = 39.00 ms/r`, `o_proj_q4k` `-9.8%`, `ffn_down_q5k` `-3.4%`); Draft **`4.867 → 4.709 ms/r` (`-3.3%`, `ffn_gu_q4k` `-7.0%`, `o_proj_q4k` `-9.6%`, `lm_head_q6k+sel` `-4.7%`)**.
  - **14-Prompt Unified Bench A/B (`--variant prefill512 --ctx 4096 --dflash2 tree --include-wrap`, display on RX 7800 XT):**
    - `1-GPU IQ3_S`: Fixed Decode **`136.62 → 139.38 tok/s` (`+2.02%`)**, `vram_ok=true`, `swap_ok=true`, `needle_ok=true` (`3/3`).
    - `2-GPU Q4_K_M`: Fixed Decode **`125.80 → 143.00 tok/s` (`+13.68%`)**, Fixed Prefill **`135.88 → 146.99 tok/s` (`+8.18%`)**, Chat Prefill `305.96 → 311.32 tok/s`, Peak AMD VRAM `16,161.4 → 15,570.0 MiB` (`vram_ok=true`, `swap_ok=true`; auto-clamped to `k=30` under `1.2 GiB` display load; headless `k=22` will gain another ~10%).
  - **Verification Gates:** `test_kfd_native_cxx23` PASS, `test_kfd_wave_abcd_ports` **31/31 PASS**, `test_kfd*py` **39/39 PASS**, `ci_hardware_free_all.py --kfd-fast` **11 PASS / 0 FAIL**, Lean 4 **53/53 PASS**. Rejected trials (`sm_86 Q45K INT8 MMA`, `sm_86 BK=128+HFMA2`, `gfx1101 v_cndmask K-order`, v1.0 DF2 Q8_0 mismatch) logged in [`RX7800XT_REJECTED_EXPERIMENTS_SSOT.md`](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md).

---

<a id="hetero-2gpu-20261226"></a>

## 2026-12-26 — Heterogeneous 28 GB 2-GPU (RX 7800 XT `gfx1101` KFD + RTX 3060 `sm_86` CUDA): 3-Stream `I8RM_F16` Prefill, Zero-Extra-LDS Coalesced Verify16, & `Q4_K_M` (`15.77 GiB`) + 256K Uncompressed FP16 KV [Linux-ROCm10.2-headless]

Target: Headless AMD Radeon RX 7800 XT (`gfx1101`, `15,872 MiB`, `0-HIP / 0-ROCr` direct `/dev/kfd` + PM4 + SDMA v6, `gfx1036` iGPU display) + NVIDIA GeForce RTX 3060 LHR (`sm_86`, `12,157 MiB`, ClosedRM `595.112.07`, `NVreg_EnableGpuFirmware=0`, PCIe Gen3 x4, `+0` replays across entire session: `Replays Since Reset = 22 → 22`, `Rollovers = 0`, `SWAP = (0, 0)`).

- **Hardware-Verified Foundations & Formal Proofs:**
  - **PCIe Gen3 x4 Stability:** Pinned `16 KB` H2D `11.7 µs` / D2H `10.4 µs`; `4 MiB` `3.15 / 3.35 GB/s`; `16 MiB` `3.19 / 3.38 GB/s`; `+0` replays (BIOS Gen4 on `PCIEX16_2` permanently rejected in SSOT).
  - **Lean 4 Formal Verification (`proofs/lean/StrataHetero2GpuProofs.lean`):** **34/34 theorems PASS** (`0 sorry / 0 admit / 0 axiom / 0 warnings`, wired into `tools/ci_hardware_free_all.py`): exact split-FFN equivalence, super-block/tile byte conservation, 3-stream double-buffered `slot = ci % 2` race freedom, `I8RM_F16` PCIe traffic reduction (`10.65 MB vs 20.45 MB`), zero-extra-LDS `s_q8[0..H)` / `s_nr[H..H+nb32)` disjointness (`32,768 B` exact), `Q6_K` Tile-8-SOA exact byte layout (`1,680 B = 8 × 210 B`), and `Q4_K_M` + DFlash-2 + 256K Uncompressed FP16 Global KV (`3,328 MiB`) dual-GPU 0-swap residency.
  - **Zero-Scratch & Zero-Spill:** `--strict-gfx1101` PASS (`0 B` flat-scratch, `<= 32,768 B` LDS); `ptxas` `0 B` stack frame / `0 B` spills across all Ampere `sm_86` MMA kernels (`MT=1/2/4`); `test_kfd_wave_abcd_ports` 26/26 PASS; `test_kfd_native_cxx23` PASS; `CUDA_SM86=OFF` build 0-warning PASS; `--gpu2 auto` graceful 1-GPU fallback verified (`CUDA_VISIBLE_DEVICES=""` and `CUDA_SM86=OFF`).

- **1. 3-Stream Double-Buffered `I8RM_F16` + `MT=4` Batched Prefill (`IQ3_S`, `-21.9%` Regression → `+19.6%` Win):**
  - Replaced serial 1-stream `F16_F32` (`MT=2`, `20.45 MB/l`) with coalesced `uint32_t` INT8 + row-major `[M, H/32]` scale GTT mirror (`10.65 MB/l`, `-47.9%` PCIe bytes), `MT=4` (`64` rows/CTA) Ampere MMA, and 3-stream (`stream_h2d` / `stream_comp` / `stream_d2h`) double-buffered chunk pipeline.
  - **2K (`2,162` tok) Prefill:** 1-GPU `779.64 tok/s` (`2,773.1 ms`) → 2-GPU `k=17` **`884.44 tok/s` (`+13.4%`, PF512 `1,128.78 tok/s`, `hetero_wait_nv = 0.074 ms`)** → 2-GPU `k=26` **`926.11 tok/s` (`+18.8%` vs 1-GPU, `+66.5%` vs old 556 tok/s, PF512 `1,169.48 tok/s`)**.
  - **Fresh 8K (`8,162` tok) Prefill:** 1-GPU `795.90 tok/s` (`10,255.1 ms`) → 2-GPU `k=17` **`902.13 tok/s` (`+13.3%`)** → 2-GPU `k=26` **`952.21 tok/s` (`8,571.6 ms`, `+19.6%`)**.

- **2. Zero-Extra-LDS (`32,768 B` Exact) Coalesced 128B `mirror_q8` + Row-Major `mirror_scale` Verify16 Optimization:**
  - Eliminated 173,056 scattered 4-byte PCIe TLPs/round in `post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernel` by staging scales in `s_nr[H + blk]` and reusing dead `s_nr` bytes `[0..H)` for coalesced `uint32_t` `mirror_q8` bursts (zero extra LDS).
  - **`IQ3_S (k=17)` Verify16:** `post_attn_norm (x52)` **`2.124 → 1.019 ms` (`-52.0%`)**; Verify16 median **`36.68 → 35.69 ms/r` (`min = 34.00 ms/r`, `first = 35.42 ms`, `-13.0%` vs 1-GPU `41.02 ms/r`, `Argmax 16/16` exact)**.
  - **`Q4_K_M (k=26)` Verify16:** `post_attn_norm (x52)` **`2.079 → 1.032 ms` (`-50.4%`)**; Verify16 median **`39.20 → 37.90 ms/r` (`min = 37.20 ms/r`, `3.12 ms/r` faster than 1-GPU `IQ3_S` `41.02 ms/r`, `Argmax 16/16` exact)**.

- **3. `Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf` (`15.77 GiB`) + DFlash-2 + 256K Uncompressed FP16 Global KV:**
  - Added `Q4_K` `token_embd` dispatch (`23embd_q4k_batched_kernel`), `Q6_K/Q6_K` split-K KV (`k_kv_14_14`), RX 7800 XT fused `Q4_K` GU+SiLU (`k_wmma_q4k_gu`), and RTX 3060 **Q6_K Tile-8-SOA (`1,680 B`) + Fused Q4_K GU+SiLU Ampere MMA** (`bench_cuda_ffn_sm86` CPU FP32 parity **12/12 PASS**, `cos = 0.99999985..0.99999999`, `238.5–270.4 GB/s`).
  - `Q4_K_M` PF512: `354.37 → 962.90 tok/s` (`+171.7%`); 2K prefill `321.56 → 736.32 tok/s` (`+129.0%`); 256K Uncompressed FP16 KV (`k=44`) fits 100% in VRAM (`amd = 15,375.8 <= 15,872 MiB`, `nv = 6,663.5 <= 12,157 MiB`, `SWAP = (0, 0)`).

- **4. Full-Vocab KLD Gate (`verify_kld_gate.py`), Needle-in-a-Haystack (`15/15 PASS`), & Practical A/B (`IQ3_S` vs `Q4_K_M`):**
  - **`IQ3_S` KLD (`33×202,048` vs 1-GPU baseline):** `k=17 FP16-D2H` mean `0.000055` / max **`0.001797` (SILVER)**, `k=26 FP16-D2H` mean `0.000086` / max **`0.002820` (SILVER)**, Top-1 **`100.00%` (33/33)**.
  - **`Q4_K_M` KLD (`80×202,048` vs `k=15 FP32-D2H`):** `k=26 FP16-D2H` (after coalesced GTT burst) mean `0.000114` / max **`0.002117` (SILVER)**, Top-1 **`100.00%` (80/80)**, Top-5 **`99.50%`**. (`k=44 FP16-D2H` mean `0.000241`, max `0.005088 <= 0.006` hard cap, Top-1 `100.00%`; `k=44` M=1 AR max `0.001328` SILVER.)
  - **Needle-in-a-Haystack (`--dflash2 tree --gpu2 cuda`, `15/15 PASS`):** `IQ3_S` 4K `3/3` + 32K `3/3` + 256K Uncompressed FP16 KV `3/3` (`9/9`); `Q4_K_M` 4K `3/3` + 256K Uncompressed FP16 KV `3/3` (`6/6`).
  - **Practical Speed & Quality Head-to-Head (DFlash-2 Tree16 + M=1 AR):**
    - `math_logic` (`20520 W`): `IQ3_S` PASS (`192.81 tok/s, acc=8.59`) vs `Q4_K_M` PASS (`190.55 tok/s, acc=9.00`).
    - `py_coding` (`merge_intervals` exec 4/4): `IQ3_S` PASS (`177.79 tok/s, acc=7.92`; after coalesced GTT `172.92 tok/s`) vs `Q4_K_M` PASS (**`212.51 tok/s, acc=10.00`**; after coalesced GTT **`193.46 tok/s`, `+11.9–19.5%` faster** due to higher DFlash-2 acceptance!).
    - `ja_tech`: `IQ3_S` `42.15 tok/s (acc=1.92)` vs `Q4_K_M` `43.21 tok/s (acc=2.09)`.
    - `json_strict`: `IQ3_S` PASS (`93.14 tok/s, acc=4.12`) vs `Q4_K_M` PARTIAL (`58.24 tok/s`, valid JSON, 6 items instead of 3; reproduced identically on M=1 AR and `k=15`).
    - `ctx256k_fp16`: `IQ3_S` `57.78 tok/s` (`15,326 + 2,502 MiB`) vs `Q4_K_M` `39.67 tok/s` (`15,376 + 6,663 MiB`).
    - `M=1 AR (4K)`: `IQ3_S` `39.77 tok/s` (`25.14 ms/tok`) vs `Q4_K_M` `32.35 tok/s` (`30.91 ms/tok`).
  - **Tooling & Desktop UI:** Wired `--gpu2` / `--ffn-split-nv` / `--gpu2-fp32-d2h` into `tools/kfd_unified_bench.py` (`--self-test` PASS), and exposed `IQ3_S`/`Q4_K_M` quant dropdown + RTX 3060 2-GPU selector & telemetry in `app/host/server/glimmer-launcher.mjs` & `app/host/src/components/GlimmerLocalCard.tsx` (`8/8` unit tests, `npm run typecheck`, `vite build` PASS).

---

## 2026-12-25 — KFD tree16 history, draft vocabulary and logical attention

[Linux-ROCm10.2-headless] **WIN for speculative decode on this GGUF pair** · [Measurements, answer checks and replay](bench-results/kfd-history-vocabulary-20261225/README.md) · [Rejected trials](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md#2026-12-25--tree16-draft-regressions)

- Muse Glimmer 1.5 30B KLDQ-v4 MCKP IQ3_S + DFlash-2 INT4 Q4_K, `72cd6bfdf` with the shared assembler and chat fixes → `a3dc36e5e`. Two PF64 passes pooled. Fixed decode 129.321 → 131.935 tok/s (+2.02%), chat 90.932 → 98.623 (+8.46%). Prefill 192.396 → 191.527 and 342.230 → 340.905 tok/s respectively.
- Auto-width decode on six new requests 117.285 → 156.190 tok/s (+33.17%, two passes in opposite order), 61 → 46 rounds. Eight existing requests 125.283 → 142.080 (+13.41%, one pass). No demonstrated answer accuracy gain. The long arithmetic response still reaches its budget.
- 14/14 unified output hashes matched. Short Needle 3/3, max KL 0.002212113 against original `d354bb1b4`. All 753 logit rows matched the single-root tree16 control. The separate concurrent comparison reached 0.018429901 on the quotation, over 0.006 despite matching IDs. Owner selected the original and same-order control for acceptance.
- Peak sampled board 15,008.582 of 15,872 MiB, swap 0 B. One earlier upload fault remains unexplained. Removing an unused KFD signal event resolved a separate free error. [Lifecycle checks](bench-results/kfd-history-vocabulary-20261225/lifecycle.md) passed 128 SDMA and 16 combined processes.

## 2026-12-25 — Packed affine and GPU history

[Measurements and replay](bench-results/kfd-affine-history-20261225/README.md). [Linux-ROCm10.2-headless] PF64 fixed 125.218 → 129.032 tok/s, chat 91.290 → 90.742. Peak board 15749.27 → 14697.16 MiB. 14/14 matching hashes, short Needle 3/3, swap 0 B. Packed arithmetic separately matched 216/216 logit rows.

<a id="shelf-rdna3-ports-20261225"></a>

## 2026-12-25 — Track 1 PF128 + Track 2A BF16 Split-K=4 + `kusuriya-labs/shelf` RDNA3 Ports (`RotG4:k5v4`, Adaptive Tree w256, 3-bit `head_screen`) [Linux-ROCm10.2-headless]

Target: Headless RX 7800 XT (`gfx1101`, `15,872 MiB` safe cap, `gfx1036` iGPU display), `0-HIP / 0-ROCr` KFD Native (`strata-glimmer-kfd`), GGUF `Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (49,152 shortlist). All adopted kernels pass `--strict-gfx1101` (`0 B` private scratch), `test_kfd_wave_abcd_ports` (19/19), `test_kfd_native_cxx23`, `SWAP=(0,0)`, and **Lean 4 Theorems 54–61 (`LEAN4_PASS`, 61/61 theorems, 0 sorry / 0 warnings)**.

- **Track 1 — Prefill FFN 128-Row Overhaul:** Added permanent `--profile-pf` PM4 profiler, `Q4_K`/`Q5_K` PF128 kernels (`BK=64`, 16 KiB LDS), all-52-layer fused 128-row IQ3 Gate+Up+SiLU (`gemm_wmma_iq3_fused_gu_silu_pf128_kernel<GateXxs, UpXxs, 256>`), bit-exact packed FP16 `IQ3_S` prefill dequant (`dequant_iq3s_8_h2_exact` / `dequant_iq3s_16_h2`), and 1-pass register-cached `post_norm_res_next_norm_batched_f16_kernel`.
  - **Measured:** 8K prefill **`709.63 → 769.13 tok/s` (`+8.38%`)**, PF512 tile **`812.6 → 901.25 tok/s` (`+10.9%`)**, 14/14 exact hashes, Needle 3/3.
- **Track 2A — DFlash-2 Draft BF16 Split-K=4 + `conv_s0_splitk<4>`:** Added permanent `--profile-df2` PM4 profiler, BF16 Split-K=4 (`26 → 104` WGs) + `df2_conv_s0_vec4_f16_splitk_kernel<4>`.
  - **Measured:** `conv_proj_bf16 (x10)` **`0.848 → 0.502 ms/r` (`-40.8%`)**, Draft total **`5.430 → 5.084 ms/r` (`-6.4%`)**, 14/14 exact hashes.
- **Shelf Port #1 — `RotG4:k5v4` 256K Global KV Cache (`glimmer_global_kv_2bit_gfx1101.hpp`, `kfd_global_kv_2bit.hpp`):** Ported RHT-128 orthogonal rotation + `K` 5-bit Gauss5 Lloyd-Max (`88 B/vec`) + `V` 4-bit Adaptive Gauss4/MidRise16 (`72 B/vec`) + Sink-64/Recent-2048 FP16 (`kMaxCtx = 458,752`; 256K = `1,058.43 MiB <= 1,915 MiB` budget; single inverse RHT-128 at end of Region 1; `VGPR=42/52, LDS=0 B, SCR=0 B`).
  - **Measured (`replay.py --force-cold`, EXIT 0 PASS):** Case 6 (1 eviction, 64 cold tok) max KL **`0.031500 → 0.001684` (18.7× reduction)**; Case 7 (2 evictions, 128 cold tok) max KL **`0.167000 → 0.003855` (43.3× reduction)**; Case 8 (0 evictions) max KL **`0.005344 → 0.003436`** (prefill KL `0.000000`).
- **Shelf Port #2 — `DFlash-2 Adaptive Mini-Tree` (`df2_adaptive_tree16_w256_kernel`):** Ported parent-conditioned Markov-selector best-first adaptive tree expansion with 256 threads (`16 threads × 16 candidates`, `LDS=2,776 B, VGPR=63, SGPR=73, SCR=0 B`) and `p_lock=0.85` linear fast path.
  - **Measured:** Prose prompt (`mutex/spinlock/semaphore`) vs `tree-chain`: **`51.90 → 58.94 tok/s` (`+13.6%`, bit-identical output, `avg_accept 2.49 → 2.82`, `branch hits=9/45`, `sel_walk 249 → 174 µs/r`)**; unified Fixed `122.256 → 122.972 tok/s`, 14/14 exact hashes.
- **Shelf Port #3 — 2-Stage 3-Bit Signed `head_screen` for Verify16/32 Q6_K LM-Head (`glimmer_lmhead_screen_gfx1101.hpp`):** VRAM-budget-gated (`+501.15 MiB`, `>= 128 MiB` margin, `5.31 ms` startup build) Stage 1 per-128-K INT8 WMMA with full-rate 5-op SWAR 3-bit signed decode `((sb << 8) - (sb << 2)) | lo` (proved bit-exact in Lean 4 Theorem 61) + Stage 2a 16-CU Wave32 LDS `pick_rows` (`VGPR=14, 0 barriers`) + `dedup_hot` (`VGPR=7`) + Stage 2b exact Q6_K refine (`hs_hot=16`, `max_unique=256`).
  - **Measured:** `lm_head_q6k+red` **`2.281 → 1.680 ms/r` (`-0.601 ms/r`, `-26.4%`)**, Verify16 **`41.89 → 41.02 ms/r` (`min=40.62`, `first=40.33`, `Argmax 16/16` EXACT)**.
  - **Combined `kfd_unified_bench.py --variant prefill64 --include-wrap`:** Fixed decode **`120.924 → 124.998 tok/s` (`+3.37%`)**, Chat decode **`88.705 → 91.321 tok/s` (`+2.95%`)**, `vram_ok=true`, `swap_ok=true`, **`hash_parity_ok=true` (14/14 EXACT, `KL = 0.000000`)**, `needle_ok=true`. `--ctx 262144 --kv-2bit --dflash2 tree` verified with `head_screen` ON (`draft=4.913 ms/r, verify=41.064 ms/r`, `46.01 ms/r`, `SWAP=(0,0)`).
- **Shelf Port #4 (Evaluated):** Direct `/dev/kfd` PM4 `StaticIB` already emits minimal `CS_PARTIAL_FLUSH + ACQUIRE_MEM(GLV_INV|GLK_INV)` with zero `GL2_WB|GL2_INV` (~0.7 µs/barrier vs AQL ~5 µs) and zero redundant barriers in `ib_draft_`; AQL `mcu_chain.h` spin-wait is unnecessary on KFD PM4.
- **Rejected (recorded in SSOT):** Track 2B Per-64 `v_mad_i32_i24` on IQ3 M=16 Verify (`41.73 → 40.14 ms/r`, failed KL gate `max_kl = 0.016147 > 0.006`), exact Per-32 + `__mul24` + `acc_kb` (`+0.42 ms/r` VGPR regression), and 6 additional PF128/Draft trials cleanly reverted.

<a id="split-ffn"></a>

## 2026-12-24 — KFD tree16 Split-K and wide FFN prefill [Linux-ROCm10.2-headless]

[Measurements, probes, profile and reproduction](bench-results/kfd-split-attention-20261224/README.md). Starting from the corrected ordered-attention state immediately below. Same Muse Glimmer 1.5 MCKP IQ3_S model and Q4_K draft, tree16, 49152 shortlist. Auto prefill on both sides for the long tasks. Reversed the order for a second pair on each main case.

- **Keep** four-wave attention for requests starting at 512+ tokens, one wave for shorter prompts. Each wave computes its part of the online softmax before a single LDS merge. Separate short symbols retain 0 B LDS. All four entries compile with 0 B private scratch. Gate+Up reuses weights across 128 rows in the wide 256/512-row FFN dispatches. The isolated FFN change improved 512-row prefill by about 5–6% on the same attention build.
- **Fresh 8192 tokens**, 42 decode, identical middle extraction. Prefill 671.65 → 709.75 tok/s, committed decode 88.09 → 128.37 tok/s, total 12673.52 → 11869.28 ms. At 2060 tokens Japanese transcription decode 142.01 → 183.35 tok/s, total −8.31%. At 1840 tokens safe_ratio edit 145.51 → 193.08 tok/s, total −5.97%. Full text hashes agree on all seven long cases. Short unified PF64 fixed/chat decode −0.80% / −0.88% on one pair.
- **Quality**. Four waves had 216/216 top-1 matches in PF64 probes, peak KL 0.00349090. The automatic-width follow-up matched 80/80 including 17 predictions at 8K. 14/14 unified hashes, short Needle 3/3. Peak observed across automatic-width timing pairs 15558.54 MiB of 15872. Swap 0 B. No direct block I/O trace. The original inventory error and passphrase truncation remain. The 8K result is far from the 12000 tok/s objective.
- **Reject** unconditional four waves for changing c4 and c5. Eight waves reached 187.39 tok/s in transcription but exceeded the KL limit on arithmetic at 0.007828. See the rejection ledger. Full project CI still fails in Python and Node on HEAD and the working tree. The targeted KFD suites and quick CI passed.

<a id="ordered-kv"></a>

## 2026-12-24 — Ordered attention [Linux-ROCm10.2-headless]

[Raw records and reproduction](bench-results/kfd-ordered-attention-20261224/README.md). Corrected Q6_K baseline, tree16, PF64, 49152, IQ3_S MCKP target and Q4_K draft. No prompt-specific branches.

- **Keep**. Eight scores/values in flight, contiguous ring spans, ordered online accumulation, one exponential per update. Full Japanese transcription 2060 input / 88 decode, same 11.0 tok/r. Verify 110.935 → 70.875 ms/r, draft 12.991 → 6.811 ms/r. Decode 88.73 → 141.51 tok/s. Prefill plus decode 5379.58 → 5027.08 ms. Python edit 99.22 → 145.63 tok/s. Record lookup at 4483 tokens 32.47 → 54.48 tok/s. Same token IDs on all six case budgets, 153/153 exact full-vocab rows, KL 0. Intermediate 8-key version already reached 140.05 tok/s on full transcription. The extra single-exponential change is a minor part of the gain.
- **Unified**. The 4K unified run matched all 14 output hashes. Fixed-length decode (512 tokens) went from 117.234 to 120.539 tok/s and chat (359 tokens) from 85.376 to 88.612 tok/s. Short Needle 3/3, peak VRAM 15247.21 MiB of 15872 MiB, no OS swap. The parity guard passed with KL from the separate full-vocabulary probe.
- **Experiment only**. Four-wave in-workgroup Split-K 179.34 tok/s on the same transcription, 189.82 tok/s on the edit. Same IDs on these cases and 153/153 top-1, but just 9/153 exact rows. Peak KL 0.003741. Reproduce separately using the saved patch. Do not mix the host and GPU variants.
- **Limits**. Short controls show smaller gains. Record lookup saved 1.01% over both stages. The repeated passphrase miss persists. No direct SSD trace, no full 256K execution and no cross-GPU claim.

<a id="kfd-budget"></a>

## 2026-12-24 — KFD adaptively sized KV and full Q6_K row coverage [Linux-ROCm10.2-headless]

[Evidence, hashes and commands](bench-results/kfd-kv-budget-20261224/README.md). Base 30e1e14e5. Muse Glimmer KLDQ-v4 MCKP IQ3_S + DFlash2 Q4_K, tree16, PF64, shortlist 49152. Device-wide 50 ms telemetry. No swap delta, no direct SSD trace.

- **Capacity win**. Global 2-bit slab 1895.04 → 491.04 MiB at 262144 capacity. Explicitly exercised full slab with 40000 output budget and short chat stops. Peak observed 15686.32 MiB of 15872 MiB. Real prompts 2111, 2132 and 2182. First compressed M16 implementation vs PF64 on 2132 was 17810.1 → 4628.63 ms. This comparison is internal to the new path. The old binary had no safe compressed tree execution across this boundary.
- **Exact path**. Request lengths up to 38679 global rows fit in FP16 within that budget. Corrected executable at 4096 FP16 vs 262144 adaptive returned identical text hashes 14/14. Fixed prefill 180.53 → 180.19 tok/s, decode 117.234 → 117.220 tok/s. Chat prefill 329.207 → 329.115 and decode 85.376 → 85.445. Neutral throughput. Separate instrumented probe exact 153/153 full rows, peak KL 0. Short Needle 3/3, guard PASS. No 256K-length pass claimed.
- **Experimental only**. Early compression plus different attention arithmetic reached peak KL 0.031074 and 0.166570 with one and two evicted groups under forced continuation, guard REJECT. All paths missed the full passphrase. The explicit 2-bit option warns on entering this stream.
- **Correctness**. M32 Q6_K now projects the second 16-row tile and computes only the final LM row. Restoring only the old projection grid recreated the old hashes for r0, r2 and c3. Scalar output differs on these cases too. Exclude legacy comparisons across changed outputs. The separate 32-token terminal check matches scalar 6/6. Unified schema 2 now checks real output, short Needle and the requested draft path. Prior parser mixed timing logs into hashes and reported unmeasured KL as passing.

<a id="kfd-row"></a>

## 2026-12-24 — KFD packed row prefill on headless gfx1101

[Results](bench-results/kfd-row-prefill-20261224/results.json) · [reproduction](bench-results/kfd-row-prefill-20261224/README.md) · [external techniques](research/RX7800XT_RDNA3_PORTS_2026_12_24.md). Same Muse Glimmer GGUFs as below. Single process, greedy tree, ctx 4096 and shortlist 65536. Scalar baseline from the preceding KV-cut session. Fixed and chat sets are separate.

- **Diagnosis** — The previous WMMA path gave KL 0.00000458 at the first prediction but 0.069357 on forced continuation row 11 of binary search. A scalar final token worsened the peak to 0.077329. A 16-token scalar prefix reached 0.003852 on this input only. No per-prompt dispatch adopted.
- **Architecture** — Keep independent M=1 arithmetic and interleave IQ3 rows inside a weight tile. For the 301-token subset, 1/4/8/16 rows per group gave 72.11/122.08/139.27/134.19 tok/s with full tiles and scalar tails. Staging partial tails raised the eight-row choice to 150.09. Adding an eight-row tail command stream reached 156.85 and the final rebuild measured 156.63. No scratch in the new GEMV specializations. Physical SWA slack of 16 slots costs 624 KiB across 39 layers at ctx 4096. Logical window unchanged.
- **Adopted** — Four raw prompts, 235 prompt and 512 decode tokens. Prefill 37.53 → 148.76 tok/s, decode 103.15 → 103.59 tok/s, summed 11225.47 → 6522.40 ms. All decoded hashes matched. Three paired chats at 251 prompt tokens measured 37.60 → 155.57 tok/s. Six chats reached 155.59 over 561 prompt tokens. All 102 forced logit rows identical versus scalar. Short Needle 3/3. Peak sampled VRAM/GTT 15201.09/23.75 MiB. Swap in/out zero. No independent spill trace. No statistically significant decode claim.
- **Fresh holdouts** — Same final binary, alternate order, 3 chats, 242 prompt tokens, 38.29 → 155.98 tok/s. All decoded hashes matched. The transcription and Python edit succeeded. The age question did not return just two integers within the 64-token budget.
- **Limits** — 2132-token SWA crossing on the width candidate, 73.33 → 15.23 s. Both scalar and candidate generated STONE-40 instead of STONE-4057. Execution agreement only. Earlier full-tile, one-wave and terminal-row alternatives are tabulated in the port notes. No RTX 5090 measurement.

<a id="kfd-prompt"></a>

## 2026-12-24 — KFD prompt execution, stop handling and primary depth

[Per-input records](bench-results/kfd-depth-20261224/results.json) · [Reproduction](bench-results/kfd-depth-20261224/README.md). Same machine, GGUFs, HSACOs, ctx 4096 and shortlist as Wave A/C below. Throughputs are summed tokens divided by summed stage time. Load and repack excluded.

- **Tree depth, neutral** — Four fresh fixed-length prompts in both orders, 1024 decoded tokens per variant. 104.1445 → 104.1727 tok/s, 190 → 190 rounds, identical output hashes. Removed the predictor and retained the experiment patch. Peak sampled device VRAM/GTT 15200.33/23.75 MiB, RSS 13763.86 MiB rounded up.
- **Single-turn chat** — Shared low-effort direct answer template with one BOS, escaped content and stop at EOS or EOT. Raw mode keeps its fixed token count. The Japanese quote appeared once in AR, linear and tree. The Python edit changed the return expression only. The probability answer gave 2/15 but the explanation was cut off. Three of six responses hit 96 tokens. This is a prompt and stopping change, no model retraining or broad quality claim.
- **Default M=1 prefill** — Aligned PM4 command prefixes end at final-layer KV storage on intermediate rows, eliminating the remaining attention, output projection, FFN and vocabulary head. Three paired chat prompts (251 tokens) took 7349.52 → 6675.26 ms, 34.15 → 37.60 tok/s (+10.1%). All six first predictions plus 16 teacher-forced rows per input matched exactly across 202048 logits (102/102 rows, peak KL 0).
- **Fixed-length replay** — Four matched raw prompts, 235 input and 512 decoded tokens. Identical decoded hashes, 16/16 on each. Prefill 34.33 → 37.53 tok/s. Decode 104.57 → 103.15 tok/s on single runs. Combined stage time 11741.1 → 11225.5 ms. Both prefill methods found all three short Needle codes at 365/699/567 prompt tokens. No swap I/O. Sampled default peak VRAM 15200.33 MiB across raw replay and Needle. No dedicated SSD spill tracing or long-context qualification.
- **Experimental M=16 prefill, rejected for default** — Reuses causal verification and ACE context projection. Tree staging commits only live rows including partial tails. Six paired short chat prompts (561 tokens) took 16473.48 → 1520.775 ms, 34.05 → 368.89 tok/s (10.83×). Single timing per prompt. Five decoded outputs matched. The binary search example changed a preposition. The first 17 argmax IDs matched on all six inputs, yet peak KL was 0.069357 on that code case. Other five peaks were below 0.006. No long-context or cross-GPU speed claim.

<a id="kfd-ac"></a>

## 2026-12-24 — Native KFD Wave A replay and Wave C tree (experimental)

[Inputs and measurements](bench-results/kfd-wave-ac-20261224/results.json) · [Reproduction and logit probe](bench-results/kfd-wave-ac-20261224/README.md). Headless gfx1101, Muse Glimmer 1.5 KLDQ-v4 MCKP IQ3_S, INT4 draft, ctx 4096, shortlist 65536.

- Wave A rejected the compact IQ3_XXS FFN grid (248/268 B scratch). Japanese verify16 medians in ms across 11 rounds were 44.2634 and 44.3924 baseline, 45.0566 compact projection, 45.0183 projection ping-pong and 44.724 IQ3_S ping-pong. These early trials had fixed verification IDs but potentially unstable prompt KV.
- Identical BOS replay changed all 6656 residual elements at the first layer. M=1 fused FFN overwrote quantized input and scales before other workgroups finished reading. Redirecting outputs into existing gate/up scratch stabilized replay. Three prompts × two modes × two processes passed 16/16 before tree integration.
- Wave C uses 16 nodes, ancestor masks, temporary target KV (832 KiB), accepted-path compaction and overlapped draft context projection. The initial row-dependent FP16 K order caused a 15/16 bicycle check and peak KL 0.006079 over 253 aligned rows. Rejected. Fixed low-then-high K order across row halves also affects linear execution. Japanese verify median rose to 45.35 ms. Shared HIP and prefill effects remain unverified.

| Input | Ordered linear tok/s | Ordered tree tok/s |
|---|---:|---:|
| Japanese binary search | 39.90 | 44.86 |
| Clamp repair | 86.00 | 91.38 |
| Train arithmetic | 142.74 | 136.05 |
| Bicycle explanation | 45.30 | 52.39 |
| Fresh transcription | 194.15 | 192.77 |
| Fresh Python repair | 82.40 | 86.38 |
| Fresh probability | 72.78 | 72.67 |

Total tokens divided by summed decode time gives 60.81 → 67.03 tok/s for 4 × 159 and 96.69 → 98.28 for 3 × 95. Single pairs, no confidence interval. Pre-order repaired linear reached 65.49 on the first set with different text. No direct gain inferred against that run.

All seven ordered pairs matched decoded hashes and 16/16 checks. All 448 compared full-vocabulary rows were numerically equal (KL 0, PASS). Against pre-order repaired linear, 376 prefix-aligned rows gave peak KL 0.005522 (WARN_PASS). Short Needle substrings 3/3 at 319/653/521 tokens. Both modes repeated the quote, edited outside the requested expression and failed to finish the probability answer within budget. No task-quality gain established. Swap counters remained zero with swap configured. Peak VRAM/GTT, unintended SSD spill, long-context Needle and SWA wrap still require validation. Leave tree opt-in.


### 2026-12-23 — W20 Dedicated M=1 Tile16 GEMV (`+42.2%` AR Decode) + 10-Flag Default-ON Promotion + W21/W22 Empirical Laws

Ubuntu 24.04.5 LTS + ROCm 10.2 (`gfx1101`, Display `15360 MiB`, `SWAP = (0, 0)`, `STRATA_DRIVE_TEMP` UNSET). Model: `Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (zero `STRATA_GLIMMER_*` env vars required after default-ON promotion).

**Implemented & Lean 4 Proved (`StrataOptProofs.lean`: `w20a_m1_tile16_gemv_exact_and_grid`, `w20b_m1_kquant_fdot2_and_hip_graph`, `0 sorry`, 244 total theorems):**
1. **W20A — Dedicated `M=1` Tile16 `rdna3_sudot4_ss` GEMV (`IQ3_S` / `IQ3_XXS` / Fused `Gate+Up+SiLU`, `STRATA_GLIMMER_M1_TILE16_GEMV=1` default ON):** 64 threads/CTA (`2` waves = `32` rows = exact 1 `q8` quantization block), zero `s_X` LDS, zero K-loop `__syncthreads()`, `0 B` extra VRAM, `0 B` scratch, 100% model-agnostic by qtype. Reuses SSOT `rdna3_sudot4_ss` (`glimmer_device_common.cuh`) and `iq3s_swar_neg4`.
2. **W20B — Dedicated `M=1` Tile16 `rdna3_fdot2_u32` GEMV (`Q4_K` / `Q5_K`) + `forward_batched(M=1)` HIP Graph (`verify_graph_exec_m1_`):** 64 threads/CTA (`0 B` LDS, `0 B` scratch) + single-launch indirect HIP Graph eliminating `1.21 ms/tok` CPU launch overhead.
3. **10 Validated Opt-In Flags Promoted to Default ON:** `kDefaultEnableIq3I8Wmma` (`STRATA_GLIMMER_IQ3_I8_WMMA`), `STRATA_GLIMMER_MIXED_IQ3_GU`, `STRATA_GLIMMER_DF2_ATTN_SPLITK`, `STRATA_GLIMMER_SWA_WMMA_PREFILL`, `STRATA_GLIMMER_GLOBAL_Q8_WMMA`, `STRATA_GLIMMER_PREFILL_BN128`, `STRATA_GLIMMER_XXS_XOR`, `STRATA_GLIMMER_XXS_GU_XOR`, `STRATA_GLIMMER_Q4K_XOR`, `STRATA_GLIMMER_IQ3S_PF128` — all toggleable `=0` for A/B.

**Measured Results (RX 7800 XT Display `15360 MiB`, `--temp 0`, `SWAP = (0, 0)`, `Max Scratch_Size = 0 B`):**

| Benchmark (Zero Env Vars Default) | Before (W19) | After (W20 + Default-ON) | Delta |
|---|---:|---:|---:|
| **Non-Speculative AR Decode (`--dflash2 off`, 64 tok, ABBA)** | 23.62 tok/s (`42.34 ms/tok`) | **33.58 tok/s (`29.78 ms/tok`)** (`G0` no-graph: `32.27`) | **`+42.2%` (`-12.56 ms/tok`, `EXACT OUTPUT MATCH`)** |
| **Speculative Decode (`--dflash2 on`, 128 tok, `dot_product`)** | 120.06 tok/s (`verify=45.36 ms/r`, 7 env flags) | **120.01 tok/s (`verify=45.35 ms/r`, 0 env flags)** | Out-of-the-box default |
| **Fresh 4K Prefill (`4064 tok`, 0 env flags)** | 704.4 tok/s (10 env flags) | **703.19 tok/s (0 env flags)** | Out-of-the-box default |
| **8K Needle 3/3 + KLD (`early8k`/`middle8k`/`late8k`, 0 env flags)** | 3/3 (`max_kld=0.0`) | **3/3 (`exact_task=True`, `mean_kld=0.0, max_kld=0.0`)** | Exact parity PASS |

- Per-kernel `M=1` AR GPU time dropped `41.26 → 28.24 ms/tok` (**78.3% of RX 7800 XT 540 GB/s HBM peak**): `IQ3_S` single `7.40 → 3.87 ms/tok` (1.91×, `502 GB/s`), `IQ3_XXS` pair `3.76 → 2.05 ms/tok` (1.83×), `IQ3_XXS` single `2.12 → 1.10 ms/tok` (1.93×), `Q4_K` `3.30 → 2.47 ms/tok`, `Q5_K` `1.50 → 1.07 ms/tok`, `M=1` HIP Graph `30.99 → 29.78 ms/tok`.
- **Abandoned / Reverted (Empirical RDNA3 Laws — do not repeat unchanged):**
  - **W22A (`IQ3_XXS` 1 KiB SWAR LDS + `#pragma unroll 2` at `M=16`):** `#pragma unroll 2` crushed HBM load-hoisting MLP (`verify 45.36 → 52.88 ms/r`); even with 8× unroll, 16 KiB pre-signed `s_signed_grid[4096]` beat 1 KiB SWAR by `-14%` on all `IQ3_XXS` `i8` verify kernels (`290.8 vs 337.5 us`, `80.8 vs 92.8 us`, `141.9 vs 163.9 us`).
  - **W21A (`IQ3_S`/`IQ3_XXS` `INT8` WMMA Prefill at `M >= 64`):** Regressed `705.1 → 401.7 tok/s` (`-43%`) because per-`ib32` block scaling requires `8 × MT` `v_cvt_f32_i32 + fmaf` per `ib32` instead of direct FP16 WMMA accumulation.
  - **W21B (Fused FP16 WMMA `IQ3_S`/`XXS` Gate+Up+SiLU `PF64`):** Regressed `704.4 → 666.4 tok/s` (`-5.4%`) because `PF128` (`Rows=128`) 2× weight reuse beats `PF64` fusion at `M >= 512`.
- **Gates:** Lean 4 PASS (`0 sorry`, 244 theorems), `check_kernel_dedup.py` & `--check-env-hygiene` **0 violations**, `ci_hardware_free_all.py --quick` **12 PASS / 0 FAIL / 2 SKIPPED**, `glimmer_test_suite` **130/130 PASS**, `--self-test` **20/20 PASS**, 8K Needle **3/3 PASS (`max_kld=0.0`)**, `Max Scratch_Size = 0 B`, `SWAP = (0, 0)`.

### 2026-12-23 — W19 Verify (M=16) HBM bandwidth & model-agnostic dispatch optimizations

Ubuntu 24.04.5 LTS + ROCm 10.2 (`gfx1101`, Display `15360 MiB`, `SWAP = (0, 0)`, `STRATA_DRIVE_TEMP` UNSET). Model: `Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`STRATA_GLIMMER_IQ3_I8_WMMA=1 STRATA_GLIMMER_MIXED_IQ3_GU=1 STRATA_GLIMMER_DF2_ATTN_SPLITK=1 STRATA_GLIMMER_SWA_WMMA_PREFILL=1 STRATA_GLIMMER_GLOBAL_Q8_WMMA=1`, `--ctx 4096 --max-tokens 128 --temp 0`).

**Implemented & Lean 4 Proved (`StrataOptProofs.lean`: `w19a_*`, `w19b_*`, `w19d_*`, `w19e_*`, `0 sorry`):**
1. **W19A/B/D — Generic 1-wave KV-Pair Split-K=4 (`Q4_K`/`Q5_K`/`Q6_K`, `M<=16`, `N<=512`, 0 B extra VRAM) + `need_f32_norm` skip:** Replaced 104× 4-CTA (`6.7%` CU occupancy, `5.859 ms/r`) `attn_k`/`attn_v` dispatches with 52× 128-CTA (`dim3(16,2,4)`, `32 threads`, 3×3 static templates) feeding existing `d_bk_part_`/`d_bv_part_` + `reduce4_det_f32` (`5.859 → ~1.55 ms/r`, **3.78×**). Skipped unused `d_bnorm_`/`d_battn_f32_`/`d_bffn_gate_` FP32 writes when `!has_loras && repacked16_` (`~104 MB/r` saved).
2. **W19B/D — `IQ3_S` 2-instruction SWAR magic-multiply sign scatter (`((sb4 * 0x00204081u) & 0x01010101u)`) + `__launch_bounds__(128, 3)` on `<false>` GU + `Q4_K` `M<=16` XOR swizzle (`STRATA_GLIMMER_Q4K_M16_XOR=1`):** `iq3s_i8_fused_gu_silu<false>` `7.319 → 6.654 ms/r` (`-0.665 ms/r`, VGPR `144 → 120`), `q4k<1>` `6.091 → 5.924 ms/r`.
3. **W19E/F — `Q6_K` `uint4` bit-extract 0-scratch fix + SSOT bank-free XOR swizzle `s_X[16][256]` (`iq3_i8_stage_x_xor` / `iq3_i8_load_x_xor`) across all 5 `IQ3_S`/`IQ3_XXS` `i8` kernels:** Eliminated all `32 B` flat-scratch spills across prefill/verify/draft (**`Max Scratch_Size = 0 B`** across all dispatches). `iq3s_i8_kernel` dropped `8.939 → 7.831 ms/r` (`-12.4%`).

**Measured Progression (`dot_product`, 128 tok, `--temp 0`, 24/24 exact token IDs across all arms):**

| Stage | Verify (ms/r) | Draft (ms/r) | Decode (tok/s) | Delta vs Baseline |
|---|---:|---:|---:|---:|
| Baseline (`ad4f4184c`) | 51.24 | 7.65 | 67.40 | — |
| W19A (1-wave Split-K=4 single + `need_f32_norm`) | 49.21 | 7.56 | 69.92 | `-2.03 ms/r` (`+3.7%`) |
| W19B (KV-Pair Split-K=4 + SWAR magic-mul) | 47.78 | 7.55 | 71.73 | `-3.46 ms/r` (`+6.4%`) |
| W19D (3×3 templated KV-Pair + `Q4K_M16_XOR`) | 46.52–46.65 | 7.49 | 73.30–73.48 | `-4.72 ms/r` (`+9.0%`) |
| **W19F (0-scratch `Q6_K` + XOR `s_X` all IQ3 i8)** | **45.77 / 46.12 / 45.78** | **7.55–7.57** | **74.39 (peak 74.43)** | **`-5.46 ms/r` (`-10.7%` verify, `+10.4%` decode)** |

- `bat_and_ball` (`acc=10.25`): `verify = 45.73 ms/r`, Decode = **`192.23 tok/s`**.
- **Abandoned / Reverted (do not repeat unchanged):**
  - `STRATA_GLIMMER_VERIFY_BN2=1` (64-thread 2-wave/CTA on `N=6656` `IQ3_S`/`Q4_K`): regressed `47.78 → 49.20 ms/r` (`+1.42 ms/r`) due to `2×` `s_X` staging overhead.
  - `STRATA_GLIMMER_DF2_DRAFT_FUSE=1` (Q4_K M=16 Direct-A): regressed `49.12 → 51.05 ms/r` (`+1.93 ms/r`).
  - `STRATA_GLIMMER_IQ3_I8_GRID_CONST=1` on `KLDQ-v4`: regressed `47.80 → 48.60 ms/r` (`+0.80 ms/r`).
  - Replacing 16 KiB signed table in mixed `iq3s_i8_fused_gu_silu<true>` with 1 KiB SWAR + `kUnroll=4`: regressed `5.743 → 6.017 ms/r` (`+0.274 ms/r`).
- **Gates:** Lean 4 PASS (`0 sorry`), `check_kernel_dedup.py` & `--check-env-hygiene` **0 violations**, `ci_hardware_free_all.py --quick` **12 PASS / 0 FAIL / 2 SKIPPED**, `glimmer_test_suite` **130/130 PASS**, `--self-test` **20/20 PASS**, 8K Needle **3/3 PASS (`mean_kld=0.0, max_kld=0.0`)**, `Max Scratch_Size = 0 B`, `SWAP = (0, 0)`.

### 2026-12-23 — W17 shared prompt index for speculative history

W16 fixed executable `9ba93a227cd77f0e450e19bc70e21a39b376b1bb62acaf92d33ea9d6cc830823`, W17 `893b519fff2abc308d7b46e4a46d1f7416bc08f8ce9d86864e028fc062f28ec3`. Same Glimmer target and draft as W15. Ubuntu ROCm 10.2 gfx1101 display 15360 MiB, swap unused and pswpin/out 0, drive temp unset.

**Scope.** The shared DualOrderSuffixDrafter can use position-only tables for immutable prompts. Store one head per bucket and one link per token per order. Reuse the first three hash steps when adding the eight-token entry. Resolve collisions using complete keys and verify actual tokens as before. Generated tokens retain separate incremental maps. Up to 65536 prompt tokens use 16-bit positions. Above that use 32 bits. An initial fixed-size version increased 131072-token repetitive input RSS from 6468 to 7416 KiB. Start each table small and expand once based on distinct keys. The same case then used 5500 KiB. Repeated-token lookup in that host probe slowed from 299 to 330 µs per 4096 queries. Keep the switch off by default.

**Host replay.** Source corpus concatenated glimmer_e2e_runner.cpp, glimmer_dflash2_gfx1101.hip and ARCHITECTURE_EXPERIMENT_PROTOCOL.md. Glimmer BPE with llama4 split line by line and Qwen4 PR20 pack-iq3xxs vocab/merges with its pre_pattern and ignore_merges on the full corpus. Replay integer prefixes. SHA256 of space-separated 131072 IDs in order `4525dd8b10dc86ee2b844f261677b5d64b4aa8a2204e2330f0f080f574f92fc5`, `996f10eb186b38565a26e45f362e8dd6b3ce2b2bd5958d2a8736c94cdc864fce`. ABBA fresh processes, seven builds each. Numbers are the mean of the two process medians per arm with full build range, and mean peak process RSS including input and runtime. No inference in this table. Glimmer history uses a 16384 prompt window. The longer runs exercise the shared component directly.

| IDs | Build µs baseline → compact | 4096 lookups µs | Peak RSS KiB |
|---|---|---|---|
| Glimmer 16384 | 885 [758–1257] → 387 [371–427] | 215 → 178 | 5426 → 4356 |
| Qwen4 16384 | 785 [743–1066] → 386 [359–439] | 215 → 181 | 5420 → 4278 |
| Glimmer 131072 | 5598 [5549–7498] → 3455 [3338–4184] | 320 → 309 | 11928 → 7800 |
| Qwen4 131072 | 5552 [5438–6804] → 3419 [3297–3811] | 274 → 275 | 11634 → 7836 |

**Glimmer inference.** Both arms used history and the W15 opt-ins. Three fresh cases fixed before implementing the new index. Source edit in the Python timeline tool, Japanese two-sentence transcription after 4100 characters of project notes and a weekday question with Friday off. The source and transcription were exact. The weekday answer was Wednesday in both arms, expected Tuesday. Preserve that failure. Decode ABBA medians for the edit 200.615 → 200.575 tok/s (three bypasses in six rounds), transcription 156.085 → 156.405 (one in four). No demonstrated generation speedup. Timing of the decode loop includes construction of the history index. All IDs and text agreed in the paired checks, maximum KL 0 across 68 + 41 + 2 + 6 rows including three 8K retrieval probes (3/3). The KLD guard passed. No cross-model inference or general reasoning gain established.

**Replay.** Use W15 exports and model paths with both new prefill switches on. The compact axis activates history in both arms. Use UTF-8 prompt and expected files with intentional trailing whitespace. Never pass expected text to the model. New unseen cases should replace the three development examples for the next generalization check.

```bash
g++ -O3 -std=c++20 -Iengine/include engine/src/spec/suffix_drafter{,_test}.cpp -o /tmp/w17suffix
for a in 0 1 1 0; do
  STRATA_SPEC_COMPACT_PROMPT=$a /usr/bin/time -f 'rss=%M' /tmp/w17suffix --bench-prompt "$ids"
done
python3 tools/glimmer_history_ab.py "${models[@]}" --reference-binary /tmp/w17base --axis compact --files "$prompt_file" "$expected_file" --kld
for c in early8k middle8k late8k; do
  python3 tools/glimmer_history_ab.py "${models[@]}" --reference-binary /tmp/w17base --axis compact --case "$c" --kld-only
done
```

### 2026-12-23 — Glimmer W16 target-only correctness and measured decode

Same Ubuntu display profile, cap and model as W15. Frozen W15 DFlash-2 executable SHA256 `6e35c7791ba20fc713215084a30a53276c4ca3b05a8cb4f8e0e5d916deb79e38`. Final W16 SHA256 `9ba93a227cd77f0e450e19bc70e21a39b376b1bb62acaf92d33ea9d6cc830823`.

**Rejected baseline.** With no draft, the raw IQ3_S, Q5_K and Q6_K projections fell through to optional GSQ dispatch. Disabled launchers returned false and the old caller ignored it. A 512-token repeated prompt gave initial ID 10752 instead of 21752 on both W14 and W15. Disabling WMMA prefill reproduced the error. Discard the apparent 23.37 tok/s. Explicit GSQ mixed mode gave the right first ID but diverged at token four. The optional GSQ path remains unqualified.

**Correction.** If these projections lack a raw backend, prepare Tile16 even without a draft. Explicitly disabling both routes fails before inference. A failed conversion cannot fall through to the raw reader. Packed weights always require batched prefill, including short prompts and when the legacy scalar prefill switch is off. CLI and streaming share the target-only step, including the fallback after a draft offload. One token uses the existing batched verification path, with a single logit row per step and no draft taps. Direct CLI tests cover this path. No end-to-end streaming, offload or LoRA validation is implied.

**Validation.** Fixed W15 DFlash vs W16 target-only greedy, identical W15 opt-ins. Output text and full IDs match, exact 8K Needle 3/3, quote 66 IDs and edit 69 IDs. Across the 139 committed logit rows after the anchors, the largest KL was 3.507752e-30, on the quote fixture. Swap used 0, pswpin/out unchanged at 0. Passed the 8K regression guard. Separate default target-only smoke returned the expected first 24 IDs with no experimental Glimmer environment settings. This is execution parity against W15 on the same quantized model. No FP16 quality comparison.

**Decode.** One run each, 512 prompt tokens and 512 generated, 511 timed after the anchor, full ID tracing. Repeated text matched the expected pattern at every ID. AR 20.37 tok/s (25089.6 ms), DFlash 242.98 tok/s (2103.0 ms, 32 rounds, 15.97 tokens per round, 8.29 ms draft and 57.42 ms verify per round). This input strongly favors speculation. Earlier unfused final normalization prototype 17.93 tok/s AR without tracing. These runs are not matched ABBA. Fresh 8192 DFlash recheck on W16 with tracing 659.86 tok/s, same 24 IDs as W14. All three stretch throughput targets remain open, as does native 1M context.

**Replay.** Use the W15 exports with both candidate switches on. For comparisons keep a W15 copy at `/tmp/w15all`. The reference uses the draft. The candidate only loads the target. Both use the same input and direct-answer formatting. Run the two decode commands with the same prompt, requesting all IDs with tracing.

```bash
unset STRATA_GLIMMER_REPACK16 STRATA_GLIMMER_GSQ_RCO_MIXED
for c in quote edit early8k middle8k late8k; do
  python3 tools/glimmer_history_ab.py "${models[@]}" --reference-binary /tmp/w15all --axis ar --kld-only --case "$c"
done
prompt=$(python3 -c 'print("The sky is blue.\n"*102+"The")')
export STRATA_GLIMMER_TRACE_ROUNDS=1
build-glimmer-ninja/strata-glimmer --run-gpu "${models[@]:0:2}" --dflash2 off --ctx 8192 --temp 0 --max-tokens 512 -p "$prompt"
build-glimmer-ninja/strata-glimmer --run-gpu "${models[@]}" --ctx 8192 --temp 0 --max-tokens 512 -p "$prompt"
```

### 2026-12-23 — Glimmer W15 shared activation tiles and logit verification

Ubuntu ROCm 10.2, stock gfx1101 display, 15360 MiB cap. Same MCKP-IQ3_S and Q4_K draft hashes as W14. Frozen W14 SHA256 `201d4a53f8e09c2be422863ff770216a274547fdeadd5de582b0d8c191af9597`, candidate `6e35c7791ba20fc713215084a30a53276c4ca3b05a8cb4f8e0e5d916deb79e38`. Both use llama4 split and W14 attention, residency and IQ3 paths. The two new switches default off.

**Fresh 8192, synthetic repeated text, new process per run.** ABBA with both switches enabled only in B. Rates in tok/s.

| Run | Prefill | Decode (23 tokens) |
|---|---:|---:|
| A | 629.41 | 89.75 |
| B | 664.76 | 89.62 |
| B | 663.74 | 89.98 |
| A | 627.21 | 89.95 |

All four sequences of 24 IDs match. Prefill median 628.31 → 664.25 (+5.72%), saving 705.45 ms per prompt. Two runs per arm provide limited precision. No sustained decode claim. The 12000 stretch comparison remains 18.07× away. Earlier IQ3-only build 628.80 → 651.47 (+3.61%) in a separate ABBA.

**Mechanism and rejections.** Eight waves cover 128 output columns using the same 16 KiB of X. Select this for eligible repacked projections at M ≥ 512 or M ≥ 128 with N ≥ 16384. Keep the existing IQ3_S PF128 eligibility and tail checks. Q4_K XOR requires the repacked, non-staggered bulk path with M ≥ 128 and N ≥ 4096. Preserve verify kernels. The 256-row IQ3_S prototype lost up to 8.8% on smaller projections. Eight waves slowed fused XXS gate/up by 7.2–8.0% in all four tests, so that specialization was removed. Forcing full unrolling slowed padded Q4_K by about 10%, while removing it throughout cost up to 30% on XXS. Choose unrolling at compile time by layout.

ABBA microbenchmarks across 20 IQ3_S, 20 IQ3_XXS, four fused and eight Q4_K shapes with parity checks. At M=512, elapsed time fell 3.9–10.1% for IQ3_S and 3.9–16.5% for eligible XXS shapes. Q4_K N=6656 went from 0.86735 to 0.68340 ms at K=4096 and 4.3514 to 3.3963 ms at K=19968. The 256-column XXS output stays on the original path.

**Trace.** Single output token 21752, same synthetic 8192, 12400.3 ms prefill. Whole-run dispatch durations sum to 11936.18 ms including repack, overlap 0.147 ms. For the 100 IQ3_S matrices counted in W14, all 1600 launches use 256 threads. X staging falls from 2715.38 to 1357.69 GiB of logical tile requests. Logical packed weights remain 291.69 GiB. Physical DRAM traffic was not measured. Dense-equivalent IQ3_S throughput is approximately 42.7 TFLOP/s excluding unpack. Use `rocprofv3 --kernel-trace --output-format csv` with the candidate command and one output token, then `tools/rocm_timeline_summary.py --resources` on the dispatch CSV using the trace's GPU agent and observation window.

| Kernel | Calls | Sum ms | VGPR | LDS bytes | Scratch bytes |
|---|---:|---:|---:|---:|---:|
| IQ3_S PF128 | 1600 | 4365.32 | 176 | 18432 | 0 |
| XXS fused gate/up | 288 | 1730.30 | 200 | 18432 | 0 |
| XXS PF64 | 1568 | 1242.77 | 224 | 18432 | 0 |
| XXS PF128 | 400 | 1110.62 | 144 | 18432 | 0 |
| Q4_K XOR | 752 | 850.85 | 136 | 16384 | 0 |
| Q4_K fallback | 768 | 106.87 | 224 | 16896 | 0 |

IQ3_S accounts for 36.57% of the sum. Unchanged Q6_K reports 32 scratch bytes. The 4096-column XXS PF64 group slowed vs W14 (1153.74 ms), despite faster isolated tests. Reverting just XXS PF64 to 128 threads in W15 slowed this to 1303.24 ms. ABBA W15 versus that restricted build (SHA256 `8e7231015d513fc1678b45afedd26d3fc8406007d47a7c6de66e545ff8d64eed`) measured 663.63 / 658.48 / 657.57 / 660.12 tok/s with identical IDs. Dropped the restriction and verified the restored binary hash. The W14 difference cannot be attributed solely to thread count.

**W15 parity.** Paired W14 and W15 runs with the same split tokenizer and direct-answer policy. Needle 6/6 including leading zero, repetition and distractors. Quote and code edit both exact. IDs and output match across all nine tasks. Maximum and mean KL 0 across 146 committed rows after prefill (12 retrieval, 65 quote, 68 edit, 1 inventory). Inventory still gives 23 instead of 39 on both executables. Swap used 0, pswpin/out unchanged at 0, drive temp unset. The 8K regression guard passed. This comparison does not measure quantization loss against FP16.

**Task policy, W15 executable.** Greedy 48-token cap per arm on 12 short cases. Raw → direct exact Japanese 1/4 → 3/4, code 2/4 → 3/4, reasoning 3/4 → 2/4, total 6/12 → 8/12 with 293 → 43 generated tokens. Ordering and train traversal regressed. Avoid automatic routing on these fixtures. On six separate arithmetic cases (three Japanese and three English), digits-only strict 0/6, last integer including equation chains 4/6, expression-only with the existing calculator 6/6. Generated tokens 148 vs 63. Same outcome on frozen W14. The development probe is excluded. Its expression (8*6-5+2-6) gives 39. Use `tools/glimmer_short_answer_ab.py` with the model arguments and `--calculate QUESTION` for a single integer expression. Unsupported syntax, truncation and invalid tool results fail closed. The calculator does not validate the model's interpretation. Neither intrinsic model improvement nor end-to-end latency follows from this small evaluation.

**Verification cost.** Both Glimmer gates now share the logit reader and stable KL calculation. Private tmpfs dumps can be mapped after the writer exits. Raw comparison rejects unequal row counts. Speculative traces instead align committed rows and reject missing physical rows. Equal read-only f32 rows still require finite logits. For two equal read-only memoryviews of float32 range(202048), median of seven calls to compute_row_kl fell from 41.57 to 1.75 ms. This measures a single row, excluding dump I/O and model execution.

**Replay.** Set up `models`, `prompt` and the exports above the timing loop of the PF128 entry below. Preserve a W14 executable before rebuilding and check both hashes. Use the same build targets as W14.

```bash
export STRATA_GLIMMER_IQ3S_PF128=1 STRATA_GLIMMER_XXS_XOR=1 STRATA_GLIMMER_XXS_GU_XOR=1 STRATA_GLIMMER_LLAMA4_SPLIT=1
for arm in 0 1 1 0; do
  bin=/tmp/w15base
  if [[ $arm == 1 ]]; then bin=build-glimmer-ninja/strata-glimmer; fi
  export STRATA_GLIMMER_PREFILL_BN128=$arm STRATA_GLIMMER_Q4K_XOR=$arm
  "$bin" --run-gpu "${models[@]}" --ctx 8448 --temp 0 --max-tokens 24 -p "$prompt"
  for op in iq3s xxs q4k; do build-glimmer-ninja/glimmer_swa_test --"$op"-bench; done
done
for c in early8k middle8k late8k zero8k repeat8k decoy8k quote edit inventory; do
  python3 tools/glimmer_history_ab.py "${models[@]}" --reference-binary /tmp/w15base --axis prefill --kld-only --case "$c"
done
export STRATA_GLIMMER_PREFILL_BN128=1 STRATA_GLIMMER_Q4K_XOR=1
python3 tools/glimmer_short_answer_ab.py "${models[@]}" --expression
```

### 2026-12-23 — IQ3_XXS prefill sharing and long numeric retrieval

Glimmer on Ubuntu ROCm 10.2 gfx1101 display, 15360 MiB, stock, drive temp unset. Qwen4 numerical goals are stretch comparisons for Glimmer. Fixed pre-edit W13 executable SHA256 `37c2f936695f1cfbdd93c99c0d75a71ec51ae5b9cb64456ed1e70a3404cfa55e`, W14 projection executable `c7b6aaf451fa29c28721f0c9e644dc8c7c76c0350c53b94d1448751e47890e28`. Source based on 219a506ea with the PF128 changes already in the working tree. Target and Q4_K draft SHA256 respectively `ba47aae11691b819069a15b79110d75e0d8444dddf0fa4d62d2155dbea3a4e50` and `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`.

**Speed.** Fixed W12 attention, bulk ring, keep-if-fits, IQ3_S PF128, default tokenizer. Fresh 8192 ABBA changing only `STRATA_GLIMMER_XXS_XOR`. PF64 padded 571.47 / 567.32 vs XOR 620.39 / 619.24 tok/s, median 569.395 → 619.815 (+8.86%). Same 24 generated IDs in all four runs. Decode 89.90 / 89.56 / 89.63 / 89.73 tok/s over two rounds each. No evidence of a sustained decode speedup. The 12000 stretch comparison is 19.36× away.

- Initial padded PF128 **rejected**. At M512 N=K=6656 the SQ_WAIT_INST_LDS counter rose from 262104175 to 309519187. VGPR 224 → 248. At N256 M512 about 0.17 → 0.30 ms. Fewer weight visits alone did not pay.
- Updated layout uses a common 16 KiB X tile for IQ3_S and XXS, XOR permutation within eight 16-byte vectors, fully unrolled packed subblocks and no scheduling fence on the experimental path. Both single and paired prefill use one shape dispatcher. PF128 visits packed weights four times per M512 instead of eight. PF64 remains preferable on narrow projections. This is a logical reduction, not measured GDDR traffic.
- Final single-projection rocprofv3 counters M512 N=K=6656, original PF64 vs XOR PF128. SQC_LDS_BANK_CONFLICT 54894352 → 5296008, SQ_WAIT_INST_LDS 263951762 → 957053, SQ_INSTS_LDS 15232256 → 13846144, SQ_WAVES 3328 → 1664. Counts are raw events, not time fractions. VGPR 224 → 200, LDS 19456 → 18432 B, scratch 0 B both. Intermediate XOR PF64 alone counted 10592016 bank conflicts. Shared primitives registered in MODEL_DEDUP_ARCHITECTURE.

**Quality.** The original six-digit prompt still failed the middle position with an explicit extra instruction to omit spaces. Switching the existing llama4 pre-tokenizer on for both binaries recovered 842617 without filtering output. The original three tasks scored 2/3 off and 3/3 on. Measured same-tokenizer parity and task success separately. Changing the tokenizer changes the prompt IDs, so KL across tokenizers is not inferred.

The three additional synthetic probes contain two distractors each. W13 default tokenizer got 2/3 with `00 48 31` on the leading-zero task. W13 and W14 with `STRATA_GLIMMER_LLAMA4_SPLIT=1` each got 3/3 including `004831`. The repeated-digit and decoy tasks passed both ways. With splitting on, all six retrieval pairs had the same generated IDs, same literal text and zero maximum KL across 12 committed verify rows. Japanese quote (65 rows) and Python edit (68 rows) also passed exactly for 145 rows total. These are short completions over repetitive synthetic long prompts and two copy/edit tasks. No 32K/256K or native 1M claim. The tokenizer is still opt-in. A switch between tokenizer settings is a separate input-policy experiment.

**Fused experiment.** Reuse the same X permutation on the packed IQ3_XXS fused gate/up SiLU kernel, keeping BM=64 and reducing LDS from 19456 to 18432 B. First fused benchmark dispatch (M128 N19968 K6656) SQC_LDS_BANK_CONFLICT 49113542 → 15886790, VGPR 224 → 200, zero scratch. GPU event M512 N19968 K6656 ABBA 6.6513 / 6.1965 / 6.2433 / 6.6959 ms (−6.8%). Compare separately via `STRATA_GLIMMER_XXS_GU_XOR`. The initial independent projection sweep showed 2.4–6.0% slower N256 even with XOR PF64, so the final dispatch retains padding below N4096. Single projection times decreased by 26.7–42.3% on the 16 larger cases in this sweep. No change to draft verification M≤16.

Fused-only 8192 ABBA with llama4 splitting and XXS XOR on (before the narrow projection fallback) 619.51 / 623.63 / 624.13 / 618.08 tok/s, +0.82%. Small effect, two observations per arm, some host compilation overlapped. Japanese quote and code edit IDs and text matched the projection-only executable with KL 0 over 133 rows. Keep opt-in.

**Final combined measurement.** SHA256 `201d4a53f8e09c2be422863ff770216a274547fdeadd5de582b0d8c191af9597`. Both XXS switches on and N < 4096 falling back for single and paired projections. W13 frozen vs final, both with llama4 split, no simultaneous build. ABBA fresh 8192 tokens, ctx 8448 and 24 generated tokens: 581.13 / 624.34 / 623.90 / 576.82 tok/s. Medians 578.975 → 624.12 (+7.80%). Identical generated IDs. Decode 90.08 / 89.75 / 89.78 / 89.83 tok/s. Do not sum improvements across experiments. No new long-run stability or peak VRAM qualification.

Final combined quality with llama4 split fixed on both executables: original three 8K placements and three held-out 8K placements exact, quote and edit exact, 145 committed rows maximum KL 0. The separate inventory reasoning probe returned `23` in both arms instead of `39`, with one aligned row KL 0. No broad reasoning improvement. System swap used and pswpin/out remained zero. No drive-temp path configured.

**Post-change profile.** Final executable, same 8192 synthetic input, one output token (21752), rocprofv3 kernel trace. Prefill 13143.1 ms. Sum of whole-run dispatch durations 12678.53 ms including repack. Individual groups below are kernel sums, not wall-clock shares. The generic bottleneck hunter groups unrelated Glimmer GEMMs together, so use the concrete kernel names.

| Kernel | Calls | ms | Share |
|---|---:|---:|---:|
| IQ3_S PF128 | 1600 | 4780.70 | 37.71% |
| IQ3_XXS fused GU | 288 | 1794.94 | 14.16% |
| Q4_K | 1520 | 1212.72 | 9.57% |
| IQ3_XXS XOR PF128 | 400 | 1209.74 | 9.54% |
| IQ3_XXS XOR PF64 | 1568 | 1153.74 | 9.10% |
| W12 Q8 + FP16 | 832 | 1580.83 | 12.47% |

Weight and activation traffic model for this run: use `parse_gguf_index` from `tools/requant_glimmer_embd_gguf.py`, filter `blk.*` type 21. There are 34 FFN up, 18 gate, 30 down, 12 attention output and 6 attention Q matrices. The trace agrees with 16 chunks × 100 matrices, including 832 N19968 launches accounting for 2796.44 ms. For P = sum(N×K) over these tensors, weight bytes are P×110/256×(8192/128) = 291.69 GiB of logical tile visits, activation staging is P×2×(8192/64) = 2715.38 GiB and output stores 40.97 GiB. Cache hits and repeated metadata loads preclude interpreting these as GDDR counters. Dense-equivalent 2×8192×P / 4.7807 s = 39.03 TFLOP/s, excluding unpack work. Halving this kernel time would give at most 1.23× on the kernel sum with all else unchanged. Test N-sharing across two adjacent 64-column groups to cut repeated X staging, subject to counters, occupancy and output parity.

**Reproduction.** Use the environment and model paths from the IQ3_S PF128 entry below. Set `STRATA_GLIMMER_IQ3S_PF128=1` throughout. For the projection ABBA, change only `STRATA_GLIMMER_XXS_XOR` in the 8192 loop and leave the fused switch and llama4 split off. For the fused ABBA fix both the projection switch and llama4 split on, varying only the fused switch. Use the following for kernel and task checks. The reference path is a temporary local copy. Verify its hash before reuse. For the combined test substitute `xxs_all` for `xxs_xor` and compare the W13 executable with both XXS switches disabled to the final build with both enabled.

```bash
CCACHE_DIR=/tmp/strata-ccache ninja -C build-glimmer-ninja -j4 strata-glimmer glimmer_swa_test glimmer_test_suite
export STRATA_GLIMMER_IQ3S_PF128=1
for arm in 0 1 1 0; do
  STRATA_GLIMMER_XXS_XOR=$arm STRATA_GLIMMER_XXS_GU_XOR=$arm build-glimmer-ninja/glimmer_swa_test --xxs-bench
done
export STRATA_GLIMMER_LLAMA4_SPLIT=1
for c in early8k middle8k late8k zero8k repeat8k decoy8k quote edit; do
  python3 tools/glimmer_history_ab.py "${models[@]}" --axis xxs_xor --reference-binary /tmp/w14base --case "$c" --kld-only
done
```

### 2026-12-23 — IQ3_S PF128 weight reuse on W12 and arithmetic policy

On Ubuntu display gfx1101 (15360 MiB cap), KLDQ-v4 MCKP-IQ3_S + DFlash-2 Q4_K, baseline source `219a506ea`. Fixed controls below. Only `STRATA_GLIMMER_IQ3S_PF128` changes in the timing comparison. Default remains off.

- Keep 128 threads, four N waves, 16 KiB X and 2 KiB grid. Switch X from 64×128 to 128×64. Per 512 rows the packed weight tile is visited four times instead of eight. For N=K=6656 that is 76,144,640 vs 152,289,280 logical packed bytes before metadata duplication and cache effects. No physical GDDR reduction inferred. X staging volume is unchanged. More K barriers and fewer workgroups hurt small projections.
- ROCprof single-dispatch PMC at M=512 N=K=6656, PF64 vs PF128. SQ_WAVES 3328 → 1664, SQC_LDS_BANK_CONFLICT 6460080 → 3230040, SQ_INSTS_LDS 15242240 → 13851136, SQ_WAIT_INST_LDS 811030 → 756678. Both 200 VGPR, 18432 LDS, zero scratch. Warm events ~1.32 → 1.14 ms. Unrestricted M512 N256 K6656 regressed 0.166 → 0.297 ms and M128 N4096 regressed 0.215 → 0.319 ms. Require ≥64 N groups and ≥104 full CTAs. Split tails onto original dispatch. No changes for M≤16.
- Fresh 8192 synthetic prompt, ctx 8448, temp 0, max 24, ABBA PF64 / PF128 / PF128 / PF64. Prefill 559.03 / 585.17 / 582.72 / 553.52 tok/s. Medians 556.275 → 583.945 (+4.97%). All 24 generated IDs identical. Decode 87.43 / 89.79 / 89.83 / 89.42 tok/s over only two rounds. No sustained decode claim. 12000/583.945 ≈ 20.55× still needed.
- Japanese quote ABBA 4772.75 → 4546.05 ms (−4.75%), exact 66 IDs. Separate tmpfs logit runs max KL 0 over 65 committed verify rows. Short Needle 3/3 exact both arms. Python edit exact both. Inventory reasoning both answered 23 instead of 39. The timing corpus and these checks do not establish general quality. Swap used and pswpin/out zero, drive temp unset. No new peak-residency qualification.
- GPU tests cover PF64 vs full/tail/partial N PF128, guard rows, and scalar and WMMA ring parity separately. Previously the ring check under W12 compared scalar FP32 queries to WMMA half queries and the perf check could time WMMA against itself. Explicit WMMA and forced scalar controls now both detect old-ring corruption and pass linear comparisons. CPU tolerance checks retained.
- **REJECT promotion** on independent long Needle. Frozen pre-edit executable SHA256 `a7f95fa57b73e5d6adcd3a61544d61f27246eaf6d387546333484beef0a29c36` versus PF128. Single paired dump per placement at 8225 / 8226 / 8226 tokens with identical IDs and KL 0 over 2 + 5 + 2 rows. Both exact 2/3. Early 735291 and late 369415 passed. Middle expected 842617, got `84 26 17` on both. No whitespace normalization. Reproduce with the paired runner below adding `--reference-binary /path/to/frozen` and substituting `early8k`, `middle8k`, `late8k` for quote. The CLI includes ABBA timing and returns failure on the middle task even when parity holds.
- Arithmetic experiment with PF128 enabled, 48-token cap, direct ATEM, alternating order. First six excluding the motivating probe scored digits 0/6 exact and equation RHS 2/6. Some digits outputs contained the correct number with extra text. Fresh six (`--transfer`, three Japanese and three English) scored digits 2/6, equation RHS 2/6, recomputing the same equation using the existing calculator 5/6. The bus digits answer included 25 with extra text. Receipt emitted an incomplete equation and was rejected. This is a harness-only policy for integer +, −, ×. No production routing or intrinsic model gain claimed.

Reproduction from repository root with the HIP build and both GGUFs installed

```bash
unset STRATA_DRIVE_TEMP
export HIP_VISIBLE_DEVICES=0 STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_HC_Q8=0 STRATA_KV_FP8=0
export STRATA_GLIMMER_IQ3_I8_WMMA=1 STRATA_GLIMMER_DF2_ATTN_SPLITK=1 STRATA_GLIMMER_MIXED_IQ3_GU=1
export STRATA_GLIMMER_SWA_WMMA_PREFILL=1 STRATA_GLIMMER_GLOBAL_Q8_WMMA=1 STRATA_GLIMMER_SWA_BULK_RING=1 STRATA_GLIMMER_DF2_KEEP_IF_FITS=1
r=$HOME/muse-glimmer-1.5
models=(--model "$r"/KLDQ-v4/*MCKP-IQ3_S.gguf --dflash-model "$r"/dflash-Muse*Q4_K.gguf)
prompt=$(python3 -c 'print("The sky is blue.\n"*1638+"The")')
for arm in 0 1 1 0; do
  STRATA_GLIMMER_IQ3S_PF128=$arm build-glimmer-ninja/strata-glimmer --run-gpu "${models[@]}" --ctx 8448 --temp 0 --max-tokens 24 -p "$prompt"
done
python3 tools/glimmer_history_ab.py "${models[@]}" --axis pf128 --case quote --kld
STRATA_GLIMMER_IQ3S_PF128=1 python3 tools/glimmer_short_answer_ab.py "${models[@]}" --transfer
```

### 2026-12-23 — W12 WMMA FlashAttention-2 Prefill (SWA FP16 + Global Q8)

Stock gfx1101 Linux display, MCKP-IQ3_S + DFlash-2 Q4_K, `STRATA_GLIMMER_IQ3_I8_WMMA=1`, `STRATA_GLIMMER_MIXED_IQ3_GU=1`, `STRATA_GLIMMER_DF2_ATTN_SPLITK=1`, `SWAP=(0,0)`. Opt-in switches `STRATA_GLIMMER_SWA_WMMA_PREFILL=1` and `STRATA_GLIMMER_GLOBAL_Q8_WMMA=1` (M ≥ 32 prefill only; decode M ≤ 16 dispatch unchanged).

**Implementation:** `engine/src/glimmer/hip/glimmer_w12_wmma_prefill_gfx1101.hpp` — BM=16 queries × BN=16 keys, D=128, 4 Wave32 (4 Q-heads sharing one KV-head). Score `S^T = K×Q^T` and value `O^T = V^T×P^T` via `v_wmma_f32_16x16x16_f16_w32`; V loaded transposed to `s_VT[128][24]`; per-lane softmax state is one (m,l) pair with XOR-16 peer exchange; P packed to 4 half2 words and exchanged in registers; epilogue stages 16×32 f32 blocks in freed `s_Q` and emits f32/f16/fused INT8+scale. Supports FP16 and Q8_0 KV. LDS 27,904 B (aligned 28,160), VGPR 248, scratch 0 B, spills 0, 2 CTAs/CU. `load_half16_lds` promoted to `glimmer_device_common.cuh` and shared with existing WMMA kernels.

**Correctness:** `glimmer_swa_test` extended: CPU FP32 references for FP16/Q8 KV, f32/f16/q8 epilogues, rows=19/65 tails, ring cap=2560 and `d_pos_ptr` all PASS (max_abs 1.35e-5..3.45e-4; INT8 dequant 2.07e-4..7.30e-4). Scalar GPU parity M=32..512 max_abs ≤1.235e-5, rel L2 2.11–2.15e-4. Per-layer (base 4096, window 2048): M=32 0.413 vs 0.807 ms (1.95×), 64 0.444 vs 1.508 (3.40×), 128 0.457 vs 2.478 (5.42×), 256 0.874 vs 4.463 (5.10×), 512 1.531 vs 8.183 (5.34×).

**Real model (KLDQ-v4 MCKP-IQ3_S, 3.78K prompt, ctx 6144, `--temp 0`):** Prefill 8,730.6/8,808.6 ms (433.19/429.35 tok/s) → **6,584.2/6,629.7 ms (574.40/570.46 tok/s, +32.4%)**, token ID 21752 identical. 4.5K Needle n=0/250/500 (ctx 8192, max 24): both arms hit 735291 3/3, 24 generated IDs identical per position, prefill 8,736/8,794/8,828 → 6,567/6,595/6,635 ms. 64-token code decode 107.99 → 107.96 tok/s. 3.78K logit dump A/B (16 rows): KL mean 7.7e-40, max 5.6e-39, top1 100% PASS. `pswpin/out = 0`, `/proc/swaps` empty.

**Post-WMMA 3.78K Prefill profile (kernel total 6,301.8 ms):** `gemm_wmma_iq3s_tile16_f16_pf64` 2,306.4 ms (36.6%, 800 calls), `gemm_wmma_iq3xxs_pf64` 1,622.1 ms (25.7%, 984), `gemm_wmma_iq3xxs_fused_gu_silu_pf64` 883.5 ms (14.0%, 144), `gemm_wmma_q4k` 586.0 ms (9.3%, 937), `w12_gqa_attn_prefill` 422.2 ms (6.7%, 416), `gemm_wmma_q5k_tile16_f16` 260.8 ms (4.1%, 576). Attention eliminated as leading bottleneck; IQ3_S/IQ3_XXS GEMMs are next. Full report: `docs/research/RX7800XT_WMMA_PREFILL_ATTENTION_2026_12_23.md`.

**Neutral/reverted follow-up (IQ3_S PF64):** pre-converted FP16 grid LUT (`uint2 s_grid_h2[512]`, 4 KiB LDS), 4-subblock `qs/sg` prefetch, half2 `db` multiply, `unroll 1` + `sched_barrier(0)` measured 3.78K prefill 6,541.2/6,562.3 ms → 6,514.6/6,551.8 ms (+0.3–0.4%, within run-to-run noise), token ID 21752 identical. Reverted to keep the validated state. Do not repeat this LUT/prefetch change unchanged; IQ3_S PF64 (36.6%) still needs a structural improvement (bandwidth/FMA schedule or INT8 path).

**Gates:** Lean PASS (+`w12_wmma_prefill_lds_and_alias_bounds`), dedup & env-hygiene 0 violations, `glimmer_swa_test` PASS, `--self-test` 20/20, `glimmer_test_suite` 130/130, CI quick PASS. Flags remain opt-in OFF until 32K/256K/held-out promotion gate.

---

### 2026-12-23 — Correct long-prefill SWA writes, share four queries and avoid DF2 transfers

Stock gfx1101 Linux display, MCKP-IQ3_S + DF2 Q4_K. Same environment as history runs below, llama4 splitting, history, IQ3 i8, mixed gate/up and DF2 Split-K enabled. Fresh processes. All speed comparisons here use the corrected target ring on both arms.

**Correctness** — Target prefill stores all rows before reading attention. At base 2048, KV positions 1 and 2065 mapped to the same slot in a 2064-row ring. With a bulk write of 512 tokens, up to 495 still-live positions were lost for the first query. The candidate `STRATA_GLIMMER_SWA_BULK_RING=1` reserves 2048 + 512. The planner conservatively reserves the larger capacity in both modes. Physical capacity is separate from the logical SWA window. Direct and indirect AR use the same physical modulus. The separate DF2 ring remains 2064. Actual target allocation grew by 18.890625 MiB. The planner went from a bare 78 MiB window to 97.5 MiB. The OS cap and thermal/safety floors are unchanged.

- The negative control reproduces the old overwrite on GPU. Linear FP16 KV vs ring produced equal FP32 outputs at (start, rows) = (0,65), (2020,129), (2048,512), (5093,511), with sharing disabled/enabled. Includes direct and indirect AR reads at the last row. Lean proves the 2560-slot bound for the union of active positions.
- Correcting the ring changed generated IDs on early raw Needle. Previously retrieved digits were followed by repeated text. The corrected model emitted an ATEM final answer after an EOM, which the CLI now selects only with actual control IDs and a complete user turn. All three 3780-token positions retrieved 735291. Only the first was strictly digits-only. The Japanese quotation remained exact and the failed notice still continued from 109. No claim of general task improvement.

**Historical parity REJECT** — Keep the pre-change target layout by default. A fixed pre-change executable (dirty working tree at 573686767, SHA256 `f57047c444723761887310007dd7a2c90ba6581e614cc4d3c10d3dc0b0b0941d`) and the corrected ring at M512 disagreed after the digits on early Needle. Across the three aligned verify distributions before differing input histories, mean KL 0.622062 and max 1.866185 exceed the 0.006 gate. On the Japanese register case, all IDs matched and maximum KL was 1.26e−37. M256 vs M512 on the candidate had identical IDs and zero KL for all 12 Needle and 6 register verify rows. This demonstrates chunk invariance on those examples only. No default promotion. The short-answer retest with all candidates retained 6/12 raw and 8/12 direct. The final binary with the three new switches off reproduced the historical early Needle IDs and 23 verify rows at KL 0. Tests below isolate performance changes within the candidate.

**Independent storage control** — Built a temporary runner from the same final sources replacing only the target layout assignment with `swa_layout_ = {max_ctx_, max_ctx_};`. Kept the causal window at 2048. Context capacity 6144, chunk size 512, direct answer on register only. Compared the full-model linear-cache control without sharing or retention to the bulk ring with both features on. All generated IDs matched. KL 0 on 12 + 23 + 23 emitted verify rows for the three Needle positions and 6 more on register. Same model and weights, no higher-precision comparison. This supports the overwrite diagnosis while leaving the historical gate rejected. SHA256 of the final runner `3d41349bd7d96362bc13fd94e745e14345a06a64da1267f849cf8cf27470c59c`, linear control `83e1990b1d9067fea8b5690d1dd1354cf3dc8e6c559ac8daa1c08d86821e7a6a`.

**SWA traffic** — `STRATA_GLIMMER_SWA_PREFILL_SHARE=1` groups four adjacent SWA queries on the GQA path for M≥64. The existing Flash2 override takes precedence. Each query retains its own causal bounds and online softmax order. The calculated requested KV bytes over 39 layers are `8 * 39 * 512 * sum(i + R - max(0, i - 2047) for i in range(0,8192,R))`. R=1 gives 2184.15 GiB, R=4 gives 546.84 GiB. This counts per-block loads including cache hits. Physical GDDR6 traffic was not measured.

- 8192 fresh synthetic prefill, max tokens 1. ABBA 341.31 / 342.29 / 342.14 / 336.67 tok/s. Medians 338.99 → 342.215 (+0.95%). All anchor IDs 21752. Small effect relative to variance. Separate rocprofv3 trace showed 624 shared SWA calls, 4482.66 ms, 176 VGPR, scratch 0. Q8 global attention still dominated at 6049.26 ms (26.50%). No decode speed claim.
- Real Japanese quote, 2715 tokens. Median prefill 6075.1 → 6037.65 ms. Complete answer and all 66 generated IDs matched. KL 0 on all 65 emitted verify rows. Three Needle runs matched corrected reference IDs at each position. Keep this switch opt-in.

**Avoid DF2 round trips** — `STRATA_GLIMMER_DF2_KEEP_IF_FITS=1` keeps weights in place if global KV capacity already suffices and full scratch fits below both the display ceiling and reserve. Explicit `STRATA_GLIMMER_DF2_PREFILL_OFFLOAD_MIN` takes precedence. With SWA sharing on, fresh 8192 input and 24 generated IDs, ABBA 342.89 / 347.01 / 346.80 / 340.74 tok/s. Medians 341.815 → 346.905 (+1.49%), 23966.5 → 23614.4 ms. All 24 IDs matched. Avoided one 1,870,902,272-byte copy in each direction and pinned allocation of that size on cold start, derived from executed branches and logged slab size. Warm requests can already have a host mirror. No improvement in decode (97.05 → 96.69 tok/s).

Display cap 15360 MiB. During partial sampling of the 8K residency experiment, 256 DRM fdinfo readings across three processes peaked at 14343.4 MiB for Glimmer, with equal resident and allocated VRAM throughout the samples. Whole-card sysfs readings including display and other clients reached 15672.1 MiB. Process measurements are sampled, not a guaranteed peak. Swap used and kernel pswpin/out remained zero.

The independent Japanese register task requested the part number from record 132 of 230. ABBA latency 12786.0 / 12424.8 / 12411.5 / 12827.6 ms. Median 12806.8 → 12418.15 ms (−3.03%). Both returned the exact expected KX-7406-B and seven matching IDs. Six emitted verify rows had KL 0. This is a small execution parity sample.

Reproduce from the HIP build with the model paths from the history section below. Use `STRATA_GLIMMER_TRACE_ROUNDS=1` to inspect retention decisions. For the 8192 runs use `--ctx 8448 --temp 0`, raw `"The sky is blue.\n" * 1638 + "The"`, toggling one option at a time as above.

```bash
export HIP_VISIBLE_DEVICES=0 STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_HC_Q8=0 STRATA_KV_FP8=0
export STRATA_GLIMMER_IQ3_I8_WMMA=1 STRATA_GLIMMER_DF2_ATTN_SPLITK=1 STRATA_GLIMMER_MIXED_IQ3_GU=1
export STRATA_GLIMMER_HISTORY=1 STRATA_GLIMMER_LLAMA4_SPLIT=1 STRATA_GLIMMER_SWA_BULK_RING=1
unset STRATA_DRIVE_TEMP STRATA_GLIMMER_DF2_PREFILL_OFFLOAD_MIN
ninja -C build-glimmer-ninja strata-glimmer glimmer_swa_test
for share in 0 1; do
  STRATA_GLIMMER_SWA_PREFILL_SHARE=$share build-glimmer-ninja/glimmer_swa_test
done
r=$HOME/muse-glimmer-1.5
models=(--model "$r"/KLDQ-v4/*MCKP-IQ3_S.gguf --dflash-model "$r"/dflash-Muse*Q4_K.gguf)
python3 tools/glimmer_history_ab.py "${models[@]}" --case quote --axis swa --kld
STRATA_GLIMMER_SWA_PREFILL_SHARE=1 python3 tools/glimmer_history_ab.py "${models[@]}" --case register --axis residency --kld
```

### 2026-12-23 — Linear history proposals and llama4 token boundaries

Stock gfx1101 Ubuntu display, 15360 MiB cap, Muse Glimmer 1.5 KLDQ-v4 MCKP-IQ3_S with DF2 Q4_K. Mixed IQ3 fusion and Split-K4 on. Greedy direct answer, 128 token limit, 8192 context. Each cell is speculative decode tok/s, median of two runs in an ABBA pair per tokenizer. Separate dump runs use tmpfs. Comparisons across tokenizers change prompt IDs.

**First policy, before opening-prefix protection**

| Task | Original | Original + history | llama4 | llama4 + history | llama4 rounds off/on | Drafts skipped | Exact text original → llama4 |
|---|---:|---:|---:|---:|---:|---:|---|
| Python limit | 187.97 | 200.54 | 226.84 | 245.14 | 5/5 | 3 | yes → yes |
| Python config | 221.73 | 222.07 | 259.57 | 284.66 | 6/6 | 4 | no → yes |
| Japanese quote | 171.23 | 185.23 | 171.25 | 185.26 | 5/5 | 3 | yes → yes |

- At fixed llama4 boundaries, history improved decode by 8.07%, 9.67% and 8.18%. Target passes were unchanged. Switching tokenizers reduced the two Python tasks from 6 and 7 rounds to 5 and 6. Quote prefill took 5999–6036 ms for 2715 tokens, dwarfing ~29 ms saved in decode. Short runs and thermals limit precision.
- Reject the fixed eight-token rule. On the old config prompt it mispredicted twice, increasing rounds from 7 to 9 and reducing speed from 223.01 to 179.18. Require a full-width match after a perfect neural round. The old tokenizer still generated one extra space per indented line. The new split preserved indentation.
- History off/on gave identical complete generated IDs at fixed tokenizer on all three tasks. Maximum KL 0 for 68 + 94 + 65 emitted verify rows per tokenizer, aligned after the prefill anchor. This measures execution parity only. No comparison of logits between different input IDs or against a higher precision model.
- Raw Needle at 3780 tokens retrieved 735291 at all three positions with both flags. Generated 24 IDs matched prior mixed-fusion reference for each. Rounds fell 5/4/3 → 3/3/2, including repeated unwanted text after the answer. Retrieval 3/3 does not imply digits-only compliance. OS swap used and pswpin/out stayed zero.
- Twelve short probes with history and llama4 gave 6/12 raw and 8/12 direct, unchanged totals and item outcomes. Direct Japanese/code/reasoning 3/4, 3/4, 2/4. Two fresh tasks with history on and fixed generation budget scored 1/2 for each tokenizer. Both changed only the TypeScript status. Both continued from notice 109 instead of extracting 108. Count this as failure even though eight drafts were skipped. Confirmed the three original tasks again with whitespace retained. Keep both flags opt-in.

**Final policy** — An additional TypeScript A/B found a regression. Matching the unchanged opening caused a wrong substitution at the edited status. Round 2 committed 7 instead of 16 and rounds increased from 3 to 4, 238.935 → 190.885 tok/s. After a perfect opening, retain neural prediction for one additional round. The TypeScript task is now a regression test. New llama4 ABBA medians follow.

| Task | History off | History on | Change | Rounds off/on | Drafts skipped |
|---|---:|---:|---:|---:|---:|
| Python limit | 227.26 | 246.61 | +8.5% | 5/5 | 3 |
| Python config | 260.89 | 285.95 | +9.6% | 6/6 | 4 |
| Japanese quote | 172.48 | 181.475 | +5.2% | 5/5 | 2 |
| TypeScript status | 241.465 | 240.41 | −0.4% | 3/3 | 0 |

All four matched the expected text including whitespace, all IDs matched off/on, and all 270 aligned emitted verify rows had KL 0. Quote lost one bypass compared with the first policy. Its decode saved about 19 ms against roughly 6 seconds of prefill. Earlier separate history off/on early Needle comparison gave maximum KL 4.48e−33 across 23 verify rows despite different boundaries. CPU ASan/UBSan stress exercised 5000 periodic 16-row rounds across index resets. No general stability or new model fidelity claim.

Final retest of the failed notice case produced identical 128 IDs and maximum KL 0 over 127 verify rows. Both arms were incorrect (187.25 → 211.185 tok/s, nine rounds each, eight bypasses). Exclude from successful task speedups. Across all five tasks, 4/5 exact with either draft source under llama4, 397 aligned verify rows. The balanced 12-probe retest and all three Needle positions also retained their prior results.

Reproduce from repo root with the HIP build and libpcre2-8 available at configure time.

```bash
export HIP_VISIBLE_DEVICES=0 STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_HC_Q8=0 STRATA_KV_FP8=0
export STRATA_GLIMMER_IQ3_I8_WMMA=1 STRATA_GLIMMER_DF2_ATTN_SPLITK=1 STRATA_GLIMMER_MIXED_IQ3_GU=1
unset STRATA_DRIVE_TEMP
r=$HOME/muse-glimmer-1.5
for split in 0 1; do
  for task in edit table quote patch notice; do
    STRATA_GLIMMER_LLAMA4_SPLIT=$split python3 tools/glimmer_history_ab.py \
      --model "$r"/KLDQ-v4/*MCKP-IQ3_S.gguf --dflash-model "$r"/dflash-Muse*Q4_K.gguf \
      --case "$task" --kld
  done
done
```

**Weight traffic model** — Sum GGUF matrices excluding token embedding lookups. Target 11,927,302,400 B including 8,858,044,416 B FFN and 1,103,182,080 B output. At an assumed 540 GB/s, a full read costs 22.09 ms. This implies ~45.3 tok/s single-row and ~724 tok/s at 16 perfect commits even before KV, drafting and compute. At 624 GB/s, 16 rows yield ~837 tok/s. Reaching 1000 at 540 GB/s requires at least 23 commits per full target read or reducing bytes. Skipping one draft avoids a nominal 1,539,080,192 B of draft matrices plus the shared head, excluding context projection and selector. These are model estimates, not memory counter readings.

**Fresh 8192 prefill** — Both flags on. Raw prompt `"The sky is blue.\n" * 1638 + "The"`, BOS included, `--ctx 8448 --max-tokens 1`. Two separate normal processes measured 24114.2 and 24149.7 ms (339.72 and 339.22 tok/s). Output ID 21752 both times. Fixed the counter between runs. The prefill anchor is not a timed decode step. The old 2669 tok/s single-anchor display was invalid. Reported free VRAM 1860 MiB is a snapshot, not peak usage. Configured swap unused.

Separate `rocprofv3 --kernel-trace --output-format csv` process, 24264.5 ms prefill, 13119 dispatches across the full process. Percent of 23148.6 ms summed kernel durations including setup and repacking.

| Kernel | Calls | ms | % | VGPR | Scratch bytes |
|---|---:|---:|---:|---:|---:|
| gqa_attn_flash2_q8_prefill | 208 | 6067.4 | 26.21 | 200 | 0 |
| gemm_wmma_iq3s_tile16_f16_pf64 | 1600 | 4907.5 | 21.20 | 200 | 0 |
| gqa_attn_swa_shared_kv_gqa8x | 624 | 4627.0 | 19.99 | 176 | 0 |
| gemm_wmma_iq3xxs_pf64 | 1968 | 3480.6 | 15.04 | 224 | 0 |
| gemm_wmma_iq3xxs_fused_gu_silu_pf64 | 288 | 1905.7 | 8.23 | 224 | 0 |

Attention accounts for 46.20%. Q6_K tile16 reported 32 B scratch and only 21.54 ms. Prioritize sharing SWA KV tiles across adjacent prefill queries (currently one query per block, four heads) and reusing global Q8 unpack across heads. Preserve each row's sliding-window start, ring wrap and causal tail. Reprofile on natural input before broad conclusions.

### 2026-12-23 — KLDQ-v4 mixed IQ3 gate/up fusion and single-turn answers

Ubuntu ROCm 10.2, gfx1101 display, local Muse Glimmer 1.5 MCKP-IQ3_S and DFlash Q4_K. Same reference flags as the Split-K4 entry below, with DF2 Split-K4 enabled in both arms. Swap used and pswpin/out remained 0. The swap file is configured. All speed numbers below are speculative decode.

- GGUF inspection found 16 of 52 layers with (gate, up, down) types (18,21,21). At M=16 the separate path runs two GEMMs, SiLU and FP16-to-packed-i8 quantization. The specialization preserves FP16 rounding in registers, consumes the packed output directly and saves 48 launches per round.
- rocprofv3 kernel trace on raw dot_product, 48 tokens, 10 rounds. The sum of the 16 four-launch windows averaged 6.657 ms/r. The fused kernel ran 160 times. Unroll 2 regressed to 7.180 ms/r (139 VGPR). Unroll 8 improved to 5.553 ms/r (197 VGPR, zero VGPR/SGPR spills, zero private segment). Revisit unroll 2 only after changing the memory or instruction schedule.
- Unprofiled dot_product with `--direct-answer`, 61 input tokens, 96 generation limit. ABBA, two repetitions per invocation, four samples per arm. Median verify 52.715 → 52.10 ms/r. Decode 143.21 → 144.63 tok/s (+0.99%). Both accepted 8.64 tok/r. This prompt is particularly predictable. The generated Python function and example parsed as Python, no generated code was executed.
- 3780-token raw Needle, one pair per position. Early 58.64 → 59.04, middle 73.66 → 74.37, later 97.41 → 98.38 tok/s. Verify 68.93 → 68.38, 68.59 → 67.83, 69.13 → 68.27 ms/r respectively. Both retrieved 3/3, all 72 generated IDs matched. Separate first six direct-answer tasks with fusion off/on and `STRATA_GLIMMER_DUMP_LOGITS_MAX_ROUNDS=2` produced one verify round each (96 × 202048 float32 values in total), byte-identical KLD 0. These results cover target verify logits and this fixture only.

**Answer policy** — 12 short-answer probes with 48 generated tokens maximum, fusion on. Raw CLI now removes a leading generated ATEM user header when framed by actual control IDs. It preserves literal text and generated IDs. The opt-in `--direct-answer` renders one escaped ATEM turn with a user-facing recipient. It added 46 prompt tokens per case. The initial six scored 3/6 raw and 6/6 direct. Follow-up cases scored 3/6 raw and 2/6 direct. The follow-up exposed the header issue, so use fresh cases for future comparisons.

| Exact stripped answer | Raw after header fix | Direct |
|---|---:|---:|
| Japanese | 1/4 | 3/4 |
| Code | 2/4 | 3/4 |
| Reasoning | 3/4 | 2/4 |
| Overall | 6/12 | 8/12 |

Do not promote direct answers globally. Direct failed the time change, Python slicing sum, ordering and train questions. Raw got the latter two right. The test mixes formatting and correctness and has unequal input costs. It does not demonstrate general reasoning improvement. Earlier raw scores with leaked headers are not comparable. The original six direct probes added about 84–124 ms of prefill each versus raw.

Reproduce after setting `r` and the environment from the Split-K4 entry below.

```bash
export STRATA_GLIMMER_DF2_ATTN_SPLITK=1
for arm in 0 1 1 0; do
  STRATA_GLIMMER_MIXED_IQ3_GU=$arm build-glimmer-ninja/strata-glimmer --run-gpu \
    -m "$r"/KLDQ-v4/*MCKP-IQ3_S.gguf --dflash-model "$r"/dflash-Muse*Q4_K.gguf \
    --temp 0 --ctx 8192 --max-tokens 96 --e2e-repeat 2 --direct-answer \
    -p 'Write a Python function dot_product(a,b) and include a test.'
done
STRATA_GLIMMER_MIXED_IQ3_GU=1 python3 tools/glimmer_short_answer_ab.py \
  --model "$r"/KLDQ-v4/*MCKP-IQ3_S.gguf --dflash-model "$r"/dflash-Muse*Q4_K.gguf
```

### 2026-12-23 — Glimmer 1.5 KLDQ-v4 MCKP-IQ3_S, DFlash-2 GQA4 Split-K4 (opt-in)

Ubuntu, ROCm 10.2, gfx1101 display 15360 MiB. Same binary, Q4_K drafter, greedy, IQ3 i8 enabled, only `STRATA_GLIMMER_DF2_ATTN_SPLITK` varied. At M=16 the first pass launches 128 CTAs instead of 32. The 540672 B workspace aliases idle logits. ELF Wave32, 63 VGPR vs 62, private segment and spills zero. No new allocation. The environment doctor flagged package detection, absent Windows mount and enabled disk swap. Models came from local Linux storage. Swappiness, swap used and pswpin/out remained zero.

| Prompt | Draft ms/r off → on | Verify ms/r off → on | Decode tok/s off → on | Accepted tok/r |
|---|---|---|---|---|
| 3780 early | 14.16 → 9.43 | 68.06 → 68.88 | 55.94 → 58.74 | 4.60 |
| 3780 middle | 13.98 → 9.46 | 67.61 → 68.44 | 70.47 → 73.81 | 5.75 |
| 3780 later | 14.10 → 9.57 | 68.79 → 69.04 | 92.49 → 97.52 | 7.67 |
| 1155 Japanese code explanation, median of 3 | 10.98 → 8.64 | 59.78 → 60.59 | 30.52 → 31.19 | 2.16 |

One pair per retrieval position, 24 generated IDs equal per pair, code retrieved 3/3 on both arms. Outputs continued after the code. Separate middle-position first verify dump (16 × 202048) exact, KLD 0 via `tools/verify_kld_gate.py`, parity guard PASS. Japanese first displayed text and first 24 IDs matched. No task-quality gain inferred. Verify latency rose in all pairs. Keep default OFF pending broader stability, context and quality tests.

```bash
r=$HOME/muse-glimmer-1.5
export HIP_VISIBLE_DEVICES=0 STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_GLIMMER_IQ3_I8_WMMA=1 STRATA_HC_Q8=0 STRATA_KV_FP8=0
unset STRATA_DRIVE_TEMP
glimmer_pair() {
  for arm in 0 1; do
    grep pswp /proc/vmstat
    STRATA_GLIMMER_DF2_ATTN_SPLITK=$arm build-glimmer-ninja/strata-glimmer --run-gpu \
      -m "$r"/KLDQ-v4/*MCKP-IQ3_S.gguf --dflash-model "$r"/dflash-Muse*Q4_K.gguf \
      --temp 0 --ctx 8192 "$@"
    grep pswp /proc/vmstat
  done
}
for n in 0 250 500; do
  glimmer_pair --max-tokens 24 -p "$(python3 -c 'import sys
n=int(sys.argv[1])
print("Remember the secret code.\n"+"The sky is blue.\n"*n+"The secret code is 735291.\n"+"The sky is blue.\n"*(750-n)+"What is the secret code? Reply only with the digits.\nThe secret code is")' "$n")"
done
glimmer_pair --max-tokens 96 --e2e-repeat 3 -p "$(head -n 65 engine/src/glimmer/glimmer_memory_planner.hpp)
上記のコードでメモリ使用量をどのように計算しているか、日本語で説明してください。"
```

### Session 11 Part 82 (2026-12-23) — `KLDQ-v4 MCKP-IQ3_S` 4段階ボトルネック撃破（`Q5_K`/`Q6_K` Tile-SOA・`Q6_K` `lm_head` 融合・SWA Split-K=4・`IQ3_S` PF64・多形式ドラフター対応）

> Measured on RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS + ROCm 10.2 (`Display 15360 MiB`), `STRATA_GLIMMER_IQ3_I8_WMMA=1`, `--temp 0`, `SWAP = (0, 0)`. Non-selected `GSQ-RCO` & `IQ3_XXS` models deleted per owner approval (~23 GiB freed).

- **新規最適化（Lean 4 Thm 205–211, 計 228/228 PASS, `0 sorry`）:**
  - **Stage 1 (`Q5_K`/`Q6_K` 16行 Tile-SOA インプレースリパック + `Q6_K` `lm_head` 分割 argmax 融合, Thm 205–207):** `Q5_K` (`16×176=2,816 B/tile`)・`Q6_K` (`16×210=3,360 B/tile`) を 0 B 追加 VRAM で coalesced `uint4` 化。`Q6_K` `lm_head` (`V=202,048`) の `12.93 MiB` `d_blogits_` 書き出しを `404 KB`（32× 削減）へ融合し **`2.04 ms`（`538 GB/s` = 持続 HBM 帯域の 97.8%）** に到達。
  - **Stage 2 (`Q6_K` `MTILE=1` Zero-LDS Direct-A + `IQ3_S` `fused_gu_silu` `qh` キャッシュ/先読み + `IQ3_S` pair, Thm 208):** `Q6_K` GEMM を `49.01 → 40.07 ms` (**`-22.3%`**)、`IQ3_S` `fused_gu_silu` を `399.9 → 391.6 us` へ短縮（`Q5_K` `MTILE=1` は LDS 共有が有利だったため `kStageX=true` 維持）。
  - **Stage 3 (SWA/FP16 Split-K=4 + `IQ3_S` `MTILE=4` 半ブロック `s_X[64][128]` Prefill, Thm 209–210):** `d_logits_`（`808 KB`, 非重複フェーズ）を `540,672 B` Split-K ワークスペースへエイリアス（0 B 追加 VRAM）し、`grid=(8, M, 4) = 512` CTA（2,048 wave）で 4.5K verify を **`78.66 → 67.71–67.97 ms/r`（`-10.8 ms/r`, 初期比 `1.93x`）** へ大幅短縮。`IQ3_S` PF64 (`18,432 B` LDS, 3 CTA/CU, 重み帯域 2× 削減) で 4.5K Prefill を **`374.78 → 433.86 tok/s`（初期比 `+42.4%`）** へ高速化（`STRATA_GLIMMER_SWA_FLASH2` は A/B で `0` が `+11.2%` 速いため既定 `false` 維持）。
  - **Stage 4 (多形式 DFlash-2 ドラフターローダー + `conv_proj` BF16 展開, Thm 211):** `Q4_K`/`Q5_K`/`Q6_K` 混在ドラフター対応を実装。実測 A/B により `z-lab/Muse-Glimmer-30B-DFlash2-Q4_K_M` は v1.0 (`Muse Glimmer 30B`, `ctx=131072`) 向けであり v1.5 では `acc=1.00` となることを確定（手元の `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` を主軸継続）。
- **実測成果（`KLDQ-v4 MCKP-IQ3_S` + `INT4-Q4_K`, `SWAP = (0, 0)`, 24/24 トークン一致）:**
  - **4.5K 長文（Needle 3/3 PASS, `--max-tokens 96`）:**
    - Prefill: **`304.76 → 374.78 → 433.12–433.86 tok/s`（累計 `+42.4%`）**
    - Verify: **`130.67 → 78.66 → 67.71–67.97 ms/r`（累計 `-62.9 ms/r`, `1.93x`）**
    - Decode: **`25.57 → 39.91–48.46 → 44.78 (early) / 61.11 (mid) / 64.36 (late) tok/s`（mid 累計 `2.39x`）**
  - **短文:** `dot_product` `verify` **`52.77 → 51.33 ms/r`**（`76.54 tok/s`, 24/24 完全一致）、`hard_logic` **`84.45 tok/s`**（`verify 51.59 ms/r`, `FINAL: 3` PASS）。
- **ゲート:** Lean 4 **228/228 PASS** (`0 sorry`), `check_kernel_dedup.py` & `--check-env-hygiene` **0 violations**, `ci_hardware_free_all.py --quick` **12 PASS / 0 FAIL / 2 SKIPPED**, `glimmer_test_suite` **130/130 PASS**, `--self-test` **20/20 PASS**, 4.5K Needle **3/3 PASS**, `SWAP = (0, 0)`.

---

### Session 11 Part 81 (2026-12-23) — 3モデル品質・速度比較で `KLDQ-v4 MCKP-IQ3_S` 選定・`IQ3_S` Tile-SOA SWAR i8-WMMA & 共有KV GQA-4x SWA 実装

> Measured on RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS + ROCm 10.2 (`Display 15360 MiB`), `--temp 0`, `SWAP = (0, 0)`.

- **3モデル実機品質・速度評価（チャットテンプレート統一、推論・C++20バグ修正・日本語・4.5K Needle 3/3）:**
  - **`KLDQ-v4 MCKP-IQ3_S`（選定・最優秀）:** 4.5K Needle **3/3 完答**（全位置簡潔・正確）、C++20 `a.size() - 1` 符号なしアンダーフロー即検出、Mean KL **`~0.0309`**（Uniform の半分以下の誤差）。
  - **Uniform `IQ3_XXS`:** 4.5K Needle 3/3（early で思考過多・未完）、Eval KL `0.0647`。
  - **`GSQ-RCO IQ3_XXS`（不採用）:** **4.5K Needle 1/3 失格**（`cpp_bugfix`・`needle_mid/late` でプロンプト無限反復崩壊）。1/2-bit 混在による反復劣化を確認。
- **新規最適化（Lean 4 Thm 199–204, 計 221/221 PASS, `0 sorry`）:**
  - **`IQ3_S` 16行 Tile-SOA インプレースリパック（0 B 追加 VRAM, Thm 199）＋ゼロテーブル SWAR 符号反転 INT8/FP16 WMMA ＋ Gate+Up+SiLU 融合（Thm 200–202）:** `KLDQ-v4` の最大ボトルネック（GPU 時間の 29.8%）だった `IQ3_S` 101 テンソルを coalesced Tile-SOA 化。初期実装の `fused_gu_silu` `188 B` スクラッチスピル（`955 us`）をゼロテーブル SWAR + レジスタ分離 + `#pragma unroll 2` で **`0 B` スピル**へ解消。
  - **共有 K/V GQA-4x SWA アテンション（`gqa_attn_swa_shared_kv_gqa8x_kernel`, `grid=(8, M)`, `16,384 B` LDS, 4 CTAs/CU = 240 スロット >= 128 CTAs, Thm 203–204）:** 39 層の SWA-2048 で発生していた 256× 重複 K/V リードおよび 64/60 CU の Wave-2 テールを解消（`STRATA_GLIMMER_SWA_GQA8X=1` 既定 ON）。
- **実測成果（すべて `SWAP = (0, 0)`、24/24 トークン ID 完全一致）:**
  - **`KLDQ-v4 MCKP-IQ3_S` 4.5K 長文（Needle 3/3 PASS）:**
    - 4.5K Prefill: **`304.76 → 374.78 tok/s`（`+23.0%`）**
    - 4.5K Verify: **`130.67 → 78.11–78.66 ms/r`（`-52.5 ms/r`, `1.67x`）**
    - 4.5K Decode: **`25.57 → 39.91 / 45.43 / 48.46 tok/s`（mid `+56.1%`, early/late `45–48 tok/s`）**
  - **`KLDQ-v4 MCKP-IQ3_S` 短文:** `dot_product` **`107.69 → 111.66 tok/s`**（`verify 54.59 → 52.77 ms/r`, 24/24 一致）、`hard_logic` **`88.56 → 105.66 tok/s`（`+19.3%`, `FINAL: 17`）**。
  - **Uniform `IQ3_XXS` 4.5K 長文（共有 SWA 恩恵）:** 4.5K Mid Verify **`120.14 → 68.56 ms/r`（`-51.58 ms/r`, `1.75x`）**、Decode **`41.89 → 55.05 tok/s`（`+31.4%`）**。
- **ゲート:** Lean 4 **221/221 PASS** (`0 sorry`), `check_kernel_dedup.py` & `--check-env-hygiene` **0 violations**, `ci_hardware_free_all.py --quick` **12 PASS / 0 FAIL / 2 SKIPPED**, `glimmer_test_suite` **130/130 PASS**, `--self-test` **20/20 PASS**, 4.5K Needle **3/3 PASS**, `SWAP = (0, 0)`.

---

### Session 11 Part 80 (2026-12-23) — S11P79 実機修正・Uniform `100.82 tok/s` 突破・690 tok Prefill `+6.7%`・`KLDQ-v4 MCKP-IQ3_S` ネイティブ GPU 対応

> Measured on RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS + ROCm 10.2 (`Display 15360 MiB`), fixed prompt (`Write a C++20 function that computes the dot product of two std::vector<float>.`), `--ctx 4096 --temp 0`, `SWAP = (0, 0)`.

- **S11P77/S11P79 実機ビルド＆回帰修正:**
  - コンパイルエラー修正（`glimmer_attention_gfx1101.hip`, `glimmer_lora_packed_gfx1101.hpp`, `glimmer_dflash2_gfx1101.hip` `kLog2E`, `glimmer_e2e_runner.cpp` `GlimmerVisionPipeline`, HIP TU `fp16.hpp` 衝突解消）＋S11P77 で巻き戻っていた DFlash-2 prefill tap commit バッファ 512 行復元＋`test_glimmer_suite.cpp:661` S11P64 仕様整合。
  - **`STRATA_GLIMMER_SWA_FLASH2` 既定 ON 回帰修正（Lean 4 Thm 195）:** `grid=(8, ceil(M/16))` により `M=16` verify で 52/60 CU がアイドルになり `+4.8 ms/r`（690 tok 後 `+55 ms/r`）悪化していた。既定 `false`＋`M >= 128` ガードを追加し、Uniform default **`83.47 → 90.38 tok/s (+8.3%)`**、GSQ-RCO **`84.17 → 91.33 tok/s (+8.5%)`**、690 tok verify **`121.22 → 66.17 ms/r (1.83x)`** を回復。
- **新規カーネル最適化（Lean 4 Thm 195–198, 計 215/215 PASS, `0 sorry`）:**
  - **Uniform `IQ3_XXS` `100.82 tok/s` 突破:** `i8_fused_gu_silu` Gate/Up オーバーラップロード + `i8` single/pair & `Q4_K` drafter 先読み + **1024 スレッド＋レジスタ/LDS キャッシュ化 `post_norm_res_next_norm_batched_f16_i8_vec4_1024_kernel`**（`sub`/`res` グローバルリード各 2→1 回）により、`IQ3_I8_WMMA=1` 128 tok が **`97.58 → 100.82 tok/s`（3回計測: `100.05 / 100.82 / 100.77`, 中央値 `100.77 tok/s`, `verify 43.43 ms/r`, `draft 6.96`, `acc 5.08`）** に到達。
  - **長文 Prefill (`690 tok`) 高速化:** `gemm_wmma_iq3xxs_pf64_kernel` / `fused_gu_silu_pf64_kernel` に 4-way グローバルロード先行発行を導入し、**`1,308.4 ms (527.36 tok/s) → 1,226.4 ms (562.61 tok/s)`（`+6.7%`, 16/16 トークン ID 完全一致）**。
  - **GSQ-RCO 混合 `IQ3_XXS i8-WMMA` 開放:** 混合モデル内の 61 個の `IQ3_XXS` テンソルでも `IQ3_I8_WMMA=1` を有効化し、**`88.62 → 92.53 tok/s`（`verify 57.67 → 55.02 ms/r`, 24/24 トークン ID 完全一致）**。
  - **`KLDQ-v4 MCKP-IQ3_S`（11.66 GiB, Eval KL ~0.0309）ネイティブ GPU 対応:** `embd_iq3s_batched_kernel`（GPU 常駐＋HIP Graph 対応）、`gsq_wmma_decode16<13/14>`（`Q5_K`/`Q6_K` FP16 WMMA）、`w_k`/`w_v` Tile-SOA repack、`try_lmhead_wmma_iq4xs` の `Q6_K(14)`/`Q5_K(13)` 開放により、`verify` **`325.85 → 52.79 ms/r`（6.2 倍速）**、**`67.36 tok/s`**（`acc 4.10`, `VRAM free 2,068 MiB`, 24/24 一致）、690 tok Prefill **`388.87 tok/s`**。
- **棄却/学び（再試行しない）:**
  - `ib32` の `#pragma unroll 1` 化: ソフトウェアパイプライニング消失で `i8` verify `45.10 → 58.80 ms/r`、GSQ-RCO `55.76 → 69.39 ms/r` 悪化（ロールバック済み）。
  - `PF64 IQ3_XXS i8-WMMA` (`M>16`, opt-in `STRATA_GLIMMER_IQ3_I8_PF64=1` 残置): `SCR=0 B` でも `M=64` では `int→float`＋`db*dx` スケーリングが 4 倍（96 VALU/ib32）になり 690 tok `2,364 ms` vs FP16 `1,226 ms`（`M<=16` は INT8、`M>16` は FP16 が最適）。
  - `z-lab/Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf`（1.53 GiB）: `conv_proj`/`selector` が `Q4_K`＋`Q6_K` 混在のため既存 BF16+Q4_K ドラフターローダーでは `acc=1.00`（手元の `INT4-Q4_K` を継続）。
- **ゲート:** Lean 4 **215/215 PASS** (`0 sorry`), `check_kernel_dedup.py` & `--check-env-hygiene` **0 violations**, `ci_hardware_free_all.py --quick` **12 PASS / 0 FAIL / 2 SKIPPED**, `glimmer_test_suite` **130/130 PASS**, `--self-test` **20/20 PASS**, `--verify-gpu-cpu` **8/8 PASS** (`cosine >= 0.99999993`), `SWAP = (0, 0)`.

---

### Session 11 Part 8c (2026-12-22) — GSQ-RCO IQ3_XXS 混合10型 FP16 WMMA + X 共有ステージ最適化（verify 722 → 57 ms/r, 64 tok 1.37 → 61.05 tok/s）

- **Full Report:** [docs/research/RX7800XT_GSQ_RCO_IQ3XXS_E2E_2026_12_22.md](research/RX7800XT_GSQ_RCO_IQ3XXS_E2E_2026_12_22.md)（Section 4）
- **実装:** 混合10型の M-batched FP16 WMMA GEMM + f16 launcher（`glimmer_gsq_rco_mixed_gfx1101.hpp`, `glimmer_dflash2_gfx1101.{hpp,hip}`, `glimmer_e2e_runner.cpp`, `STRATA_GLIMMER_GSQ_NO_WMMA` で A/B）。均一カーネルと同じ `lane16/is_hi` + `shfl_xor16`、共有 LUT（IQ3_S は事前 half2 `uint2`）、wide load + HW fp16 変換、IQ4_XS half2 + shared half LUT、`MTILE=1` の X 断片 16x264 LDS ステージ（4 warps 共有）、IQ2_S/IQ1_S/IQ1_M は 8-warp ブロック。
- **正当性:** 10 型 WMMA selftest M=2/16/19/40/65 の 50/50 PASS（WMMA max_err 9.1e-6..3.5e-4, cos>=0.99999978）; scalar GPU 混合 GEMM も CPU FP32 参照に max_err<=1.6e-7 で一致（計 60/60 checks）。実モデル greedy 出力は scalar f32 混合経路と token 5 付近で分岐（FP16 活性化 X のため。均一 IQ3_XXS の FP16 WMMA と同種の数値差）。
- **既存バグ修正:** DFlash-2 prefill tap commit バッファを 64→512 行へ拡張（`d_g_f32/d_g_f16` 512*H, `d_k/d_v` 512*1024, 約+25 MiB）。M>64 prefill で均一モデルもハング/破損していたのを修正。長文 prefill デフォルトチャンク: GSQ-RCO 319 tok 838ms (381 tok/s), 653 tok 1895ms (345 tok/s); 均一 653 tok 1285ms (508 tok/s)。
- **Needle 簡易 (raw prompt, max-tokens 24, ctx 4096):** GSQ-RCO-WMMA 2/3 PASS (early/middle), 均一 IQ3_XXS 1/3 PASS (early のみ)。公式 Needle 3/3 は未達・要再評価（チャットテンプレート/トークン長）。
- **実測 GSQ-RCO:** prefill 19 tok **810 → 96.1 ms (197.7 tok/s)**。65 tok 64 tok Decode **verify 722 → 57.24 ms/r**, draft 7.25, round 64.50, avg_accept 3.94, **1.37 → 61.05 tok/s**。128 tok: prefill 96.6 ms, verify 58.12 ms/r, round 65.50, avg_accept 5.77, **88.14 tok/s**。
- **均一同条件（IQ3_XXS + DFlash INT4 Q4_K）:** 64 tok prefill 74.5 ms (255.2 tok/s), verify 48.81, draft 6.83, round 55.64, acc 3.32, 59.59 tok/s。128 tok prefill 73.2 ms, verify 49.24, draft 6.90, round 56.14, acc 5.08, 90.49 tok/s。GSQ は 128 tok で -2.6%（verify は 58.1 vs 49.2 だが高 acceptance/少 rounds でほぼ相殺）。出力内容は量子化差あり、KLD/Needle 未実施。
- **型別 verify 内訳:** IQ3_S 10.54ms (227 GB/s, 均一 226 GB/s 相当), IQ2_S 8.71, IQ4_XS 5.65, Q3_K 4.23, Q2_K 2.99, IQ2_XS 2.79, IQ2_XXS 1.93, IQ1_M 1.50, IQ1_S 1.34, Q2_0 1.03 ms。
- **棄却/巻き戻し:** IQ2 事前 half2 LUT + 4KB 符号マスク表（57.06 → 60.38 ms/r 悪化）、IQ3_S LUT 4 コピー（70.3 → 70.7）、共有ダミーで occupancy 制限（70.3 → 72.0）。wide load のみの改善は小幅（Q3_K 5.94→5.31 ms）。
- **ゲート:** `--self-test` 20/20, `glimmer_test_suite` 130/130, uniform `--verify-gpu-cpu` 8/8, `ci_hardware_free_all.py --quick` 12 PASS / 0 FAIL / 2 SKIPPED, `/proc/swaps` empty。混合パスは opt-in default-OFF 継続。
- **Next:** (1) GSQ-RCO KLD/Needle 3/3 品質ゲート、(2) IQ2/IQ1 decode 残差最適化、(3) `MTILE=2` prefill X ステージ、(4) 混合経路 HIP Graph 検証。

### Session 11 Part 8b (2026-12-22) — P59 回帰修正 + GSQ-RCO IQ3_XXS E2E 対応（混在10型カーネル検証, IQ1 grid修正, BF16 CPU embd, drafter LM-head型dispatch）

- **Full Report:** [docs/research/RX7800XT_GSQ_RCO_IQ3XXS_E2E_2026_12_22.md](research/RX7800XT_GSQ_RCO_IQ3XXS_E2E_2026_12_22.md)
- **P59 fixes (`521403b96`):** `launch_qknorm_rope_kvstore_batched` の null-cache ガードで drafter の Q/K norm+RoPE がスキップされ acceptance 5.08→1.12 に低下していた。両方 nullptr を許可し復旧。uniform 128 tok: default `verify=49.14 ms/r, draft=6.91, acc=5.08, 90.65 tok/s`; i8 opt-in `verify=45.86, acc=5.08, 96.39 tok/s`。ビルド修正（`.qtype`, `__threadfence`, 64-bit shfl mask, forward decl, host verify_w2 helper, epoch初回）も同時に実施。
- **GSQ-RCO IQ3_XXS:** `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` 12.63 GB を取得。IQ3_S(65)/Q3_K(30) 未実装のため Wave32 GEMV/GEMM を追加、`iq1s_grid_gpu` のバイト内 low/high ニブル交互配置バグ（IQ1_S/IQ1_M）を修正。実モデル重みで 10 型すべて CPU 参照一致（max err ≤1.5e-7, cos=1.0）。BF16 `token_embd` の自動 CPU 常駐 + batched/drafter CPU embedding + drafter LM-head の IQ4_XS dispatch + `forward_batched`/`forward_token` 混合経路の type dispatch を追加。
- **GSQ-RCO measured:** weights 9465.2 MiB, free 4546/16368 MiB。出力は正常。prefill 19 tok **810 ms (23.4 tok/s)**、32 tok free-run **15.8 tok/s**、DFlash verify **722 ms/r (15x uniform)**, draft 7.5 ms/r, acc 1.00 → **1.37 tok/s**。ボトルネックは混合 10 型の scalar M=16 GEMM（重みを16回再読込）。次は M-batched shared-weight WMMA/DP4A カーネル。
- **Gates:** self-test 20/20, glimmer_test_suite 130/130, --verify-gpu-cpu 8/8 (uniform), ci_hardware_free_all --quick 12 PASS / 0 FAIL / 2 SKIPPED, SWAP = (0, 0).

## 1. Confirmed Mainline Baseline (`rx7800xt-opt`, Wave 21–24)

Measured on Qwen4-35B-A3B (`UD-IQ3_S`, `--mtp mtp-rt-q4 --spec 3 --kv int8 --prefill 8192`, frequency expert profile, **`GPU_MAX_HW_QUEUES` UNSET**):

| Metric | `rx7800xt-opt` (Wave 21–23) | `llama.cpp b12973` (Vulkan) | Delta |
|---|---:|---:|---:|
| Decode 32K (`ja` / `code`) | **117.60 / 142.99 tok/s** | 36.26 / 40.85 tok/s | **3.24x / 3.50x** |
| Prefill 16K (`--prefill 8192` / `16384`) | **3,953 / 4,086 tok/s** | — | Byte-exact |
| Prefill 96K (128K ctx, needle 3/3) | **3,639 tok/s** (decode 111.30) | Does not fit | +17.2% vs W9 |
| Prefill 192K (256K ctx, needle 3/3) | **3,119 tok/s** | Does not fit | +24.5% vs W9 |
| System RAM | **~24 GB** | 29.6–30.4 GB | **-5 to -6 GB** |

### Confirmed Wins (Already Default-ON in `rx7800xt-opt`)

| Wave | Switch / Change | Measured Gain on RX 7800 XT | Quality / Parity |
|---|---|---|---|
| Wave 9 | `STRATA_PF_MOE_FUSED_DEQUANT=1` + `--prefill 4096` | 16K prefill **+33.4%**, 96K **+52.1%**, 192K **+33.1%** | `ΔKLD ≤ 0.0031`, 3/3 needle |
| Wave 10–15 | `STRATA_GDN_CHUNK=2` (64 KiB XOR-swizzled GDN) | Decode **+1.53%** (`137.94 -> 140.05`) | **`ΔKLD = 0`** (bit-exact) |
| Wave 10–15 | `STRATA_ZEN5_6WORKERS=1` (Core 7 free for WDDM/SDMA) | `code` decode **+1.45%** (`137.66 -> 139.65`) | `ΔKLD = 0.0024`, Top-1 exact |
| Wave 10–15 | `STRATA_GGUF_HEADER_CACHE=1` + `STRATA_GDN_NAN_GUARD=1` | Startup `15.91s -> 14.63s`, GDN NaN safety | Pass (`mtime_ns` fix in PR #12) |
| Wave 16–17 | `--prefill 8192` / `16384` + `STRATA_PIN_BY_NEED=0` | 16K prefill **3,953 -> 4,086 tok/s**, decode **148.7** | Byte-exact |
| Wave 21 | Windows HIP sliced prefix pinning (13 GiB ≤64K, auto 11 GiB ≥128K) | 96K **3,639 tok/s**, 192K **3,119 tok/s** | 3/3 needle recall |

---

## 2. Confirmed Failures & Do-Not-Repeat Traps (CRITICAL)

**Agents MUST NOT re-enable or re-benchmark these as candidates unless the underlying architecture changes:**

| Item / Switch | Measured Result on RX 7800 XT | Root Cause / Rule |
|---|---|---|
| **`GPU_MAX_HW_QUEUES=1`** | **16K prefill -38.1% regression** | **MUST BE UNSET** for Qwen4-35B-A3B. (PR #10's `BENCH-PR9-PR10-WIN11.ps1` had accidentally re-added it — fixed in PR #12.) |
| **`GPU_MAX_HW_QUEUES=6`** | Instability / hang risk | **FORBIDDEN** per ROCm/TheRock #9306. |
| **`STRATA_QSA_SEL_BATCH=64`** | `ja` decode **-8.04%**, `code` **-3.19%** | **REJECTED** (Wave 15 followup). Keep default OFF. |
| **`STRATA_L2_PF=2`** | `+0.26 tok/s` (noise), `KLD = 0.006608` (> 0.004) | **REJECTED** (Wave 15). Also `const volatile` bypasses RDNA3 MALL (`glc=1 dlc=1`); test `STRATA_L2_PF=3` instead. |
| **`alesha-v3` post-hoc looping on Qwen4-35B-A3B** | T=2 **0.72x** speed, T=3 **0.55x** speed, no quality lift | **CONFIRMED INEFFECTIVE** on non-loop-pretrained Qwen4 (~98.5% residual bypass at L12; also mutually exclusive with MTP/DFlash2). Keep `AdaptiveLoopController` dormant for future natively looped models only. |
| **`--spec 5`** | Slower than `--spec 3` / `--spec 4` | Regression starts by `--spec 4` on `UD-IQ3_S`; sweep `--spec 0..4` only. |
| **`--vram-reserve-mib` reduction (Wave 9)** | **0% gain** | Bottleneck was intermediate FP16 dequant traffic, not reserve margin. |
| **`expdec_gu` R/MINB sweep (Wave 19)** | Defaults (`R=1 / MINB=2`) fastest | Do not override. |
| **`expdec_gu_64` (Wave 20)** | No-op | Main 40 layers already run on `EXPERT_V2 / WMMA_UNSLOTH`. |
| **7-worker CPU pool & adaptive tier sweep (Wave 22)** | 6 workers (`STRATA_ZEN5_6WORKERS`) fastest | Core 7 must remain free for Windows WDDM/SDMA. |

---

## 3. Windows 11 + ROCm/HIP Build & Measurement Traps

1. **`.cu` files do NOT see `CMAKE_HIP_FLAGS` on Windows** (confirmed in upstream `Niko1221/Strata` #8010): Windows compiles `.cu` via the C++ compiler with `-x hip`, so pass `--rocm-device-lib-path` in `CMAKE_C_FLAGS` / `CMAKE_CXX_FLAGS` and explicitly pass `-DHIP_PLATFORM=amd` to CMake.
2. **Empty `CMAKE_HIP_FLAGS_RELEASE` (`-O0`) trap**: Always verify `-O3` is active in Release builds (`APPLY-PR12-WIN11.ps1` checks this).
3. **MSVC UCRT `-Werror` trap**: Add `-D_CRT_SECURE_NO_WARNINGS` when compiling C++17 host tests on Windows (`std::getenv`).
4. **Target binary name**: Real CMake target is `strata` (`strata.exe`), NOT `strata-generate`.
5. **Cold-start vs Warm measurement**: Always separate cold-start measurements (process launch -> load -> first TTFT) when testing `STRATA_WIN32_PVM_BLOB=1` / `STRATA_IO_PF_SORT_CONF=1`; OS page cache hides I/O effects after warmup.
6. **WDDM VRAM ceiling**: Always enforce `STRATA_HIP_SAFE_CAP_MIB=14848` (`14.50 GiB`) across all runs to prevent silent WDDM system-RAM paging cliffs.

---

## 4. Active Unmeasured Queue (Consolidated in PR #12 — 22 Patches; Status as of Step 17)

All Track 1–4 patches have been audited/integrated into `rx7800xt-opt` and measured through Step 17 (see Sections 6–7 for measured verdicts). Remaining unmeasured runtime items:

### Track 1 — PR #8 (Wave 25) + Upstream #7927 (DFlash2 Qwen4 Complete)
- `patches/wave25_dflash2_qwen4_parity.patch` + `patches/pr12_upstream_7927_dflash2_causal_and_sync.patch`:
  - **Integrated & build-verified (Step 15)**; real-hardware **DFlash2 (`--draft dflash2 --draft-tap block-input --spec 6`) vs MTP `--spec 3` A/B** still pending with a DFlash2 draft pack.
  - Upstream RTX 4090D reference: **+9.3% to +41.0% vs MTP** and **+700–1,350 MiB more free VRAM** than MTP.
- Wave 25 RDNA3 kernels (`STRATA_DP4A_K_USE_DSY=1`, `STRATA_Q8_WAVE=1`, `STRATA_ATTN_RDNA3_DPP=1`, `STRATA_KV_Q8_RDNA3_WIDE=1`, `STRATA_MMVF_WAVE=1`, `STRATA_DP4A_R2=1`): **Measured in Step 16** (see Section 7).

### Track 2 — PR #9–#11 (Batch=1 `gfx1101` + Zen 5 + Win11 I/O + Thinking)
- PR #10 Wave 3–4 kernels: **Measured & rejected/reverted in Steps 11–12** (see Section 6).
- `STRATA_WIN32_PVM_BLOB=1`: **Measured & adopted opt-in in Step 15** (see Section 7).

### Track 3 — Upstream #8212 (`kvg_trim` +19.8% Post-Peak Recovery)
- `patches/pr12_upstream_8212_kvg_trim_refill.patch`: **Integrated & unit/build-verified in Step 15** (`kv_grow_rules_test` PASS).

### Track 4 — Upstream #8213 (Knapsack `hits/MiB` MoE Profiles) + #8280 (`STRATA_PF_KQ_OCC=1` K-Quant Extension)
- `patches/pr12_upstream_8213_knapsack_profiles.patch`: **Measured in Step 14** (see Section 7).
- `patches/pr12_upstream_8280_pf_kq_occ_extend.patch`: **Measured & kept opt-in in Step 13** (see Section 7).

---

## 5. Next Roadmap Backlog (PR #13+)

1. **PR #13 — Non-Destructive Side-by-Side Port of Upstream `0.1.75.2` `engine/src/q4lite/` (`strata-q4-lite.exe`):**
   - Separate CMake subproject (zero impact on `strata.exe`) with `q4_gdn_wmma_g11.inc` (RDNA3 WMMA GDN), plus upstream PRs:
     - `#8285`: Elastic `KvElastic` in `Q4Mtp::init` (**-240 / -496 MiB** upfront VRAM at 128K/256K)
     - `#8284`: Native BF16 router & GDN a/b (**-47.7 MiB VRAM**, +0.8–1.4% decode)
     - `#8282`: `--draft-vocab` zero-repack indexed MTP head (**+4.2%–12.0%** on multilingual/code)
     - `#8283`: `<64 SM` `k_hc_nd` gate (test on 60-CU RX 7800 XT)
     - `#8237` / `#8236` / `#8238`: `q4-lite` HIP WMMA / shared-mem scales / pipelined GDN
   - **Code integrated in `rx7800xt-opt`; build & head-to-head benchmark still pending** (`strata-q4-lite.exe` `.strata` Balanced vs `strata.exe` GGUF `UD-IQ3_S`, plus `UD-IQ4_XS`).
2. **PR #14 — Qwen4-Flash (125B-A6B + 51B PLE) 32 GB DDR5 + NVMe Runtime Wiring:**
   - Wire `router_lookahead_v2.hpp` + `nvme_expert_prefetch_plan.hpp` into `FileExpertSource::warm_scored`
   - Wire `ngq2_ple_avx512.hpp` (51B PLE -> 11.92 GiB in DDR5 with Zen 5 AVX-512 4KB TLUT) and `octave_kv_gfx1101.hpp`.

---

## 6. PR #19 & PR #10 Real-Hardware Ledger Update (2026-12-06, Steps 6–12)

- **ADOPTED (opt-in recommended combo on RX 7800 XT, `GPU_MAX_HW_QUEUES` unset, `STRATA_HIP_GRAPH=0`, `STRATA_HIP_SAFE_CAP_MIB=14848`):**
  - `STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1`:
    - 32K decode (`--prefill 8192`): `ja` **118.00** (peak **121.50**), `code` **143.47** (peak **144.99**), `p16k` pf **3,988.62** / dec **147.80** (`p16k kld=0.0` Gold)
    - 16K max chunk (`--prefill 16384`): **4,152.44 tok/s** (peak **4,163.37**, +1.6% vs 4,086, `kld=0.000002` Gold)
    - 96K (128K ctx): **3,731.60 tok/s** (+2.5% vs 3,639), decode **111.35**, **needle 3/3**
    - 192K (256K ctx): **3,270.79 tok/s** (+4.9% vs 3,119), decode **96.39**, **needle 3/3**
- **CONFIRMED REJECTED / DO-NOT-RETRY (measured slower on RX 7800 XT):**
  - `STRATA_PR18_PACK=zero_kld` / `gold` (all metrics regressed)
  - `STRATA_DOT_X4=1`, `STRATA_NORM_ROPE=1`, `STRATA_SPEC_EWMA_FAST_THROTTLE=1`, `STRATA_ELASTIC_VRAM_REBALANCE=1`
  - `STRATA_MTP_HIP_PRIO=1`, `STRATA_QSA_ROWS=1`, `STRATA_ROUTE_WIN=1`, `STRATA_ZERO_SSD_SPILL=1` (neutral or regressed at full speed)
  - PR #10 Wave 3: `STRATA_GFX1101_EW_FUSE=1` (-13.5% ja / -5.4% code), `STRATA_RDNA3_SCOPED_DOORBELL=1` (-10.4% ja / -3.6% code) — reverted
  - PR #10 Wave 4: `qsa_decode_attn.cu` -81 VGPR bit-reversed carry-stack (-11.1% ja / -5.3% 128K dec), `STRATA_QSA_SEL_NT=1` (-5.6% 128K dec) — reverted
- **Windows ROCm/WDDM operational note:** Killing `strata.exe` mid-run degrades kernel Compute/SDMA state (`pre-filled` drops ~8,000 → ~4,000 MB/s, decode halves); `Win+Ctrl+Shift+B` does not clear it — **PC reboot** restores full speed.

---

## 7. Track 1–4, Wave 25 & Bottleneck Profile Update (2026-12-06, Steps 13–17)

### Step 13 — Upstream #8280 (`STRATA_PF_KQ_OCC=1`, `engine/src/prefill/moe_fused_iq.cu`)
- Evidence: `K:\Strata\bench-results\step13_pf_kq_occ.log` (10/10 `rc=0`, `p16k kld=0.0` bit-exact, `128k needle 3/3`)
- `p16k` (`--prefill 16384`): OFF `4,076.69` → ON **`4,135.60 tok/s` (+1.4%, peak `4,154.02` / dec `147.29`, `kld=0.0` Gold)**
- `128k_needle` (`--prefill 8192`): OFF `3,670.46` → ON **`3,677.86 tok/s` (+0.2%, needle `3/3`)**
- `p16k` (`--prefill 8192`): OFF `3,880.84` → ON `3,834.60` (-1.2%)
- **Verdict:** **KEEP OPT-IN (default OFF)** — enable alongside `--prefill 16384`.

### Step 14 — Upstream #8213 (`make_profile.py` Knapsack `hits/byte` Profile)
- Evidence: `K:\Strata\bench-results\step14_knapsack.log` (16/16 `rc=0`, `top1=True`, 128K/256K `needle 3/3`, 46 traces)
- `freq` vs `knapsack`:
  - 32K: `ja` `112.28` vs `105.12` (-6.4%), `code` `139.31` vs `132.56` (-4.8%), `p16k` pf `3,930.57` vs `3,817.36` / dec `144.42` vs `126.32`
  - 128K `needle_96k`: pf `3,693.89` vs `3,598.76` / dec `101.18` vs `98.87` (`3/3`)
  - 256K `needle_192k`: pf `3,180.90` vs `3,152.66` / dec **`89.61` → `92.75 tok/s` (+3.5%, `3/3`)**
- **Verdict:** Keep **`expert-profile-q4lite-freq.bin`** as default recommendation (fixed-slot `strata.exe` favors `freq` at 32K/128K); retain `knapsack` as opt-in for 256K decode (+3.5%).

### Step 15 — 4-Patch Integration (Wave 25 DFlash2 + #7927 Causal + #8212 `kvg_trim` + PR #11 `WIN32_PVM_BLOB`)
- Evidence: `K:\Strata\bench-results\step15_4patch_verify.log` (6/6 `rc=0`, `p16k kld=0.0` bit-exact, `BUILD_RC=0`)
- **`STRATA_WIN32_PVM_BLOB=1` (ADOPT opt-in):** Reduced wall time across all 3 cases: `ja` `18.81 -> 18.14s`, `code` `18.12 -> 17.11s` (dec **`149.29`**), `p16k` `21.52 -> 18.77s` (**`-2.75s`**, pf `3,898.12` / dec `143.76`, `kld=0.0` Gold).
- Note: DFlash2 (`--draft dflash2 --draft-tap block-input`) is integrated and builds cleanly, but real-hardware DFlash2 vs MTP `--spec 3` A/B with a draft pack has not yet been measured.

### Step 16 — Wave 25 RDNA3 Kernels (`wave25_rdna3_wave32_and_kernels.patch`, 1-Var A/B)
- Evidence: `K:\Strata\bench-results\step16_wave25_rdna3.log` (21/21 `rc=0`, `top1=True`, all `p16k kld=0.0` Gold; base: `ja 106.18 / code 140.65 / p16k pf 3,954.56 / dec 142.96`)
- **`STRATA_DP4A_K_USE_DSY=1` (ADOPT opt-in):** `ja` **`114.12` (+7.5%, `kld=0.000222` Gold)** / `code` **`141.00` (+0.2%, `kld=0.002734`)** / `p16k` pf `3,937.22` / dec `142.74` (`kld=0.0`)
- **`STRATA_Q8_WAVE=1` (KEEP OPT-IN):** `ja` **`113.23` (+6.6%)** / `code` **`142.04` (+1.0%)** / `p16k` pf **`3,964.22`** / dec `142.00` (`kld=0.0`)
- **`STRATA_ATTN_RDNA3_DPP=1` (KEEP OPT-IN):** `ja` **`111.82` (+5.3%, `kld=0.000171` Gold)** / `code` `136.34` / `p16k` pf **`3,961.36`** / dec **`145.09` (+1.5%, `kld=0.0`)**
- `STRATA_KV_Q8_RDNA3_WIDE=1` (`ja 111.29 / p16k 3,963.88`), `STRATA_MMVF_WAVE=1` (`ja 108.24`), `STRATA_DP4A_R2=1` (`ja 109.51`): keep opt-in default OFF.

### Step 17 — Full-Combo Check & Latest Bottleneck Profile
- Evidence: `K:\Strata\bench-results\step17_combo_profile.log`, `K:\Strata\bench-results\step17_combo_profile\p16k_timing.log`
- **6-switch all-on combo:** `ja 110.08 / code 132.75 / p16k 3,831` (regressed vs `STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1` alone → **keep `SPLITK + IQ3S_MT1` as recommended base**).
- **16K Prefill GPU Timeline (`4,060 ms`, `3,999.2 tok/s`):**
  1. MoE `gemm gate/up` (+ fused down): **1,000 ms (24.6%)**
  2. Hyper-Connection total (`hc write` 264 + `down+silu` 257 + `up` 228 + `inject` 105): **854 ms (21.0%)** ← largest untapped prefill bottleneck
  3. QSA total (`attn` 494 + `proj` 213 + `select` 130): **837 ms (20.6%)**
  4. GDN (`gdn` 461): **461 ms (11.4%)**
  5. `wait copy` (PCIe DMA wait): **26 ms (0.6%)** (fully hidden)
- **32K Decode Breakdown (`ja_r1`, `16.0 ms/round`):**
  1. `wait for rings` (GPU 40-layer compute): **11.31 ms (70.7%)**
  2. `mtp` (draft 1-layer × 2): **3.13 ms (19.6%)**
  3. `pool` (CPU MoE): **1.44 ms (9.0%)**

---

## 8. PR #20 + PR #23 (`strata/common`) Build & Sanity Benchmark (2026-12-07)

- **Branch:** `feat/rx7800xt-breakthrough-phase-abc` merged with `origin/rx7800xt-opt` (PR #23 `strata/common`).
- **Build fix:** Fixed HIP host-pass visibility in `engine/include/strata/kernels/qsa_photon_hip_wave32.hpp` (`#if defined(__HIP_DEVICE_COMPILE__)` → `#if defined(__HIPCC__)` for `wave32_butterfly_*`), and linked with Windows SDK `mt.exe` in `PATH` (`build-gfx1101-verify\strata.exe` built cleanly).
- **Measured runs (Qwen4-35B-A3B `UD-IQ3_S`, `GPU_MAX_HW_QUEUES` UNSET, `STRATA_HIP_GRAPH=0`, `STRATA_HIP_SAFE_CAP_MIB=14848`, `STRATA_WMMA_SPLITK_HINTS=1`, `STRATA_IQ3S_MT1=1`, `STRATA_WIN32_PVM_BLOB=1`, `STRATA_PF_MOE_FUSED_DEQUANT=1`, `STRATA_PF_KQ_OCC=1`):**
  - Default reserve (`2560 MiB` WDDM auto): `5,313 slots` → `ja` **87.73 tok/s**, `p16k` (`--prefill 16384`) **2,494.08 tok/s** (`K:\Strata\bench-results\pr20_ja_kvgrow.log`, `pr20_p16k_kvgrow.log`).
  - Step 17-matched (`--vram-reserve-mib 512`, `STRATA_PREFILL_CPU_SHARE=auto`): `5,737 slots` (system had only `2.6 GiB` free RAM / `22.1 GiB` commit left, causing 1-step cache shrink from `6,809` → `5,737 slots`), `pre-filled` bandwidth healthy at **8,026–8,051 MB/s** → `ja` **95.21 tok/s**, `p16k` (`--prefill 16384`) **2,811.09 tok/s** (`K:\Strata\bench-results\pr20_ja_matched.log`, `pr20_p16k_matched.log`).
- **Verdict:** Build & runtime parity confirmed (no WDDM SDMA degradation; `8,051 MB/s` healthy). For a clean 1-var A/B against Step 17 (`6,809 slots`, `118.00 / 4,152 tok/s`), free up host RAM so `6,809 slots` allocate without commit-charge fallback, and test PR #20/#21/#22 target derivative models (`Qwen4-Balanced-Abliterated`, `Qwen4-SC117-UD-IQ4_XS`, `gemma-4-*`, `MiniCPM5-15B-A2.5B`).

### PR #20 New Opt-In Switches — 1-Var A/B & Combo Sweep (`UD-IQ3_S`, `slots=5,737`, 2026-12-07)
- **Batch 1** (`STRATA_PREFILL_CPU_SHARE=auto`, `K:\Strata\bench-results\pr20_ab_batch1\`, 14/14 `rc=0`, all `p16k` output bit-exact):
  - `base`: `ja 85.56` / `p16k 2,743.26 tok/s`
  - **`STRATA_PF_HC_FUSE=1` (ADOPT opt-in):** `p16k` **`3,527.82 tok/s` (+28.6%, `exact=True`)**, `ja 77.50` (-9.4%)
  - **`STRATA_RDNA_Q6K_V2=1` (ADOPT opt-in):** `ja` **`94.34 tok/s` (+10.3%)**, `p16k 2,770.83` (+1.0%, `exact=True`)
  - **`STRATA_ZEN5_FAST_POOL=1` (ADOPT opt-in):** `ja` **`91.11 tok/s` (+6.5%)**, `p16k 2,754.88` (+0.4%, `exact=True`)
  - **`STRATA_QSA_PATTN_W32=1` (ADOPT opt-in):** `ja` **`90.53 tok/s` (+5.8%)**, `p16k 2,788.02` (+1.6%, `exact=True`)
  - `STRATA_RDNA3_WMMA_SWIZZLE=1` (**REJECT**): `p16k 2,468.01` (**-10.0%**), `ja 88.77`
  - `STRATA_QWEN4_DRAFT_HEAD2=1` (neutral/slight regression): `ja 84.54` (-1.2%), `p16k 2,751.64`
- **Batch 2** (`STRATA_PREFILL_CPU_SHARE=0` deterministic, `K:\Strata\bench-results\pr20_ab_batch2\`, 12/12 `rc=0`, all `p16k` output bit-exact):
  - `base_det`: `ja 80.77` (`exact=True`) / `p16k 2,763.70 tok/s` (`exact=True`)
  - **`win4_combo` (`STRATA_PF_HC_FUSE=1 STRATA_RDNA_Q6K_V2=1 STRATA_ZEN5_FAST_POOL=1 STRATA_QSA_PATTN_W32=1`) (ADOPT opt-in combo):** `ja` **`93.39 tok/s` (+15.6%)**, `p16k` **`3,649.10 tok/s` (+32.0%, `exact=True`)**
  - **`STRATA_RDNA_KQ_ALL=1` (ADOPT opt-in):** `ja` **`86.23 tok/s` (+6.8%)**, `p16k 2,797.46` (+1.2%, `exact=True`)
  - `STRATA_GDN_MMA=1` (prefill-only opt-in): `p16k` **`2,887.41` (+4.5%, `exact=True`)**, `ja 74.28` (-8.0%, `exact=True`)
  - `STRATA_NATIVE_ROUTER_256=1` (**REJECT**): `ja 74.95` (-7.2%), `p16k 2,709.65` (-2.0%)
  - `STRATA_HIP_DEQUANT_WIDE=1` (**REJECT**): `ja 78.18` (-3.2%, `exact=True`), `p16k 2,696.83` (-2.4%, `exact=True`)

### PR #20 Windows 11 Regression Root-Cause & `mtp.cpp` Fix (`UD-IQ3_S`, `slots=6,937`, 2026-12-07)
- **Absolute Benchmark Target (Step 17 `rx7800xt-opt`):** `ja` 32K decode **`118.00 tok/s`** (`wait for rings 11.310 ms`, `mtp 3.134 ms`), `p16k` (`--prefill 16384`) **`4,152.44 tok/s`** (`p16k_16k_occ`: `4,117.59 tok/s`, `p16k_timing`: `GPU timeline 4,060 ms`).
- **Root Causes Found (Linux-migration assumptions regressing Windows 11 WDDM):**
  1. **`engine/src/core/mtp.cpp` (`mtp_hip_graph_disabled()`) — FIXED:** PR #20 inherited `STRATA_HIP_GRAPH=0` on `_WIN32` and forced MTP's 1-layer HIP Graph into eager launch (`mtp 3.36 ms → 5.40–6.07 ms/round` and bloated `verify window wait for rings` to `21.43 ms/round`). Changed to explicit opt-in `STRATA_MTP_HIP_GRAPH=0` only (default ON, matching Step 17).
  2. **Prefill default path (`STRATA_PF_HC_FUSE=0`, `GDN_CHUNKED=0`):** Without `STRATA_PF_HC_FUSE=1` + `STRATA_GDN_CHUNKED=1` + `STRATA_GDN_FUSE_GFX11=1`, `p16k` dropped to `2,720.49 tok/s` (`hc read: down+silu 850 ms`, `inject 691 ms`, `gdn recurrence 423 ms`; `K:\Strata\bench-results\pr20_p16k_timing.log`).
- **Measured After `mtp.cpp` Fix (`UD-IQ3_S`, `--expert-cache 6150` → `6,937 slots`, 2026-12-07):**
  - **`p16k` (`--prefill 16384`):**
    - `pr20_mtpfix_p16k.log` (`Step 17 env + PF_HC_FUSE + GDN_CHUNKED + GDN_FUSE_GFX11 + win4_combo`): **`3,952.89 tok/s`** (chunk-only **`4,116.2 tok/s`**, `mtp 3.593 ms/round`, `p16k` 16-tok decode **`77.38 tok/s`**). Remaining gap vs Step 17 `p16k_16k_occ` (`4,117.59 tok/s`, chunk `3,812.6 ms` = `4,297.1 tok/s`) is **+166.4 ms** inside the 1-chunk prefill (`gdn` +98 ms, `ple` +96 ms, `router+shared` +64 ms, `qsa indexer` +57 ms).
    - `pr20_p16k_hcfuse_only.log` (`PF_HC_FUSE=1` without `GDN_CHUNKED`/`GDN_FUSE_GFX11`): `3,639.67 tok/s` (chunk `4,333.5 ms`) → confirms `GDN_CHUNKED=1 + GDN_FUSE_GFX11=1` saves **354 ms**.
    - `pr20_p16k_gdn_mma.log` (`+ STRATA_GDN_MMA=1` on top of `GDN_CHUNKED + GDN_FUSE_GFX11`): `3,822.64 tok/s` (chunk `4,118.1 ms`) → **regresses** vs `3,952.89 tok/s`; do not combine `GDN_MMA` with `GDN_CHUNKED`.
    - `pr20_p16k_bf16fa.log` (`+ STRATA_RDNA3_BF16_FA=1`): `3,375.91 tok/s` (chunk `4,687.1 ms`, bit-exact) → **REJECT** (-14.6%, keep default OFF).
    - `pr20_p16k_clean_win.log` (`PF_HC_FUSE + GDN_CHUNKED + GDN_FUSE_GFX11 + DECODE_MEGA_FUSE + QSA_DECODE_PERMLANE + Q8_WAVE + DP4A_K_USE_DSY`): prefill **`3,942.59 tok/s`** (chunk `3,988.4 ms` = `4,106.4 tok/s`, bit-exact), 16-tok decode **`80.60 tok/s`** (beats Step 17 `p16k_timing` `79.98 tok/s`).
    - `pr20_p16k_clean_nodl.log` (post-download, `5.9 GiB` free RAM, `8,133 MB/s` pre-filled): prefill **`3,966.11 tok/s`** (chunk **`4,130.2 tok/s`**), 16-tok decode **`85.84 tok/s`** (bit-exact). `STRATA_PF_GEMM=0` dropped to `1,629.30 tok/s` (`pr20_p16k_pfgemm0.log`).
    - `hip_lds_barrier()` → `__syncthreads()` A/B (`pr20_syncthreads_p16k.log` / `pr20_syncthreads_ja.log`): `p16k 3,956.53 tok/s`, `ja 104.38 tok/s` (`wait for rings 13.014 ms`) — **neutral** (reverted; WGP-safe `hip_lds_barrier()` kept).
  - **`ja` (32K, 256 tokens, `--prefill 8192`):**
    - `pr20_mtpfix_ja_base.log` (Step 17 env): **`99.35 tok/s`** (`wait for rings 14.013 ms/round`, **`mtp 2.962 ms/round`** [faster than Step 17's `3.134 ms`], **`pool 1.104 ms/round`** [faster than Step 17's `1.441 ms`]).
    - `pr20_mtpfix_ja_vdh.log` (`+ STRATA_VERIFY_DEVICE_HITS=1`): **`100.87 tok/s`** (`wait for rings 13.496 ms/round`, `mtp 2.999 ms/round`, `pool 1.230 ms/round`).
    - `pr20_mtpfix_ja_step16.log` (`+ Q8_WAVE=1 + DP4A_K_USE_DSY=1`): **`101.08 tok/s`** (`wait for rings 13.395 ms/round`, `mtp 3.042 ms`, `pool 1.053 ms`).
    - `pr20_mtpfix_ja_megafuse.log` (`+ STRATA_DECODE_MEGA_FUSE=1`): `99.05 tok/s` (lower acceptance 0.438), **`wait for rings 12.949 ms/round`** (**-0.45 ms/round**), `MTP prompt 38.4 ms`.
    - `pr20_mtpfix_ja_phase_d.log` (`+ GDN_VERIFY_RDNA3=1 + ZERO_SYNC_DECODE=1 + ZERO_COPY_MOE_MAILBOX=1`): `98.53 tok/s` (`wait for rings 12.965 ms/round`, neutral vs `MEGA_FUSE` alone).
    - **`pr20_mtpfix_ja_permlane.log` (`+ STRATA_DECODE_MEGA_FUSE=1 + STRATA_QSA_DECODE_PERMLANE=1`) — ADOPT opt-in:** **`106.85 tok/s`** (`2,395.8 ms`, matches Step 17 `ja_r1` `107.29 tok/s`!), `wait for rings 13.016 ms/round`, **`pool 1.009 ms/round`** (-30% vs Step 17), **`mtp 3.095 ms/round`**, **`MTP prompt 38.2 ms`**.
    - `pr20_mtpfix_ja_opt.log` (`+ RDNA_Q6K_V2 + ZEN5_FAST_POOL + QSA_PATTN_W32 + RDNA_KQ_ALL`): `93.02 tok/s` (`wait for rings 14.178 ms/round`, acceptance `0.450` vs `0.502`).
  - **PR #20 Derived Model Stack (`D:\Models\Qwen4-35B-A3B-PR20`, `SC117 GSQ-RCO IQ3_XXS + PLE Q5_1 + LPFchan LoRA`, 2026-12-07):**
    - Converted `qwen4-35b-a3b-multilingual-fix.gguf` → `.lhl` (`rank=37, 17.67 MiB`), split `trunk40` GGUF, and built `pack-iq3xxs` (`0.63 GiB` compat-bf16, experts/PLE native).
    - **Head-to-head vs `UD-IQ3_S` (same `strata.exe` binary & winning env, default `2560 MiB` reserve → `7,047–7,082 slots` in only `7.72–7.76 GiB` VRAM, `pre-filled 8,484 MB/s`):**
      - `pr20_iq3xxs_pleq5_ja_nolora.log` (**NO LoRA**): `ja` 32K decode **`109.40 tok/s`** (`2,340.0 ms` — **beats `UD-IQ3_S` `104.38–106.85 tok/s` and Step 17 `ja_r1` `107.29 tok/s`!**), `pool` **`0.765 ms/round`**, `mtp` `3.099 ms/round`, `wait for rings` `13.287 ms/round`.
      - `pr20_iq3xxs_pleq5_ja_lora.log` (**WITH LPFchan LoRA, old CPU path**): `ja` 32K decode dropped to `44.46 tok/s` (`5,757.9 ms`, **+25.8 ms/round** PCIe+CPU overhead).
      - **`pr20_iq3xxs_gpulora_ja.log` / `pr20_iq3xxs_gpulora_512_ja.log` / `pr20_iq3xxs_gpulora_512_p16k.log` (NEW Native GPU LoRA kernel in `verify_kernels.cu` + `verify.cpp`, `backend=GPU`) — ADOPTED:**
        - `ja` 32K decode (default reserve, `7,053 slots`): `44.46` → **`88.89 tok/s`** (**+2.00x**)
        - `ja` 32K decode (`--vram-reserve-mib 512`, `7,223 slots`): **`95.58 tok/s`** (**+2.15x**, `pool` **`0.694 ms/round`**, `mtp` **`2.973 ms/round`**)
        - **`pr20_iq3xxs_7650_*` (`--expert-cache 7650` → `8,768 slots` / `9.63 GiB` VRAM = 85.6% resident, safely under `14,848 MiB` cap):**
          - `ja` 32K decode (NO LoRA): **`108.02 tok/s`** (`pool` **`0.275 ms/round`**, 0.10 CPU experts/layer)
          - `ja` 32K decode (**WITH GPU LoRA**): **`103.85 tok/s`** (**+2.34x** vs 44.46 CPU LoRA, `pool` **`0.325 ms/round`**, `mtp` **`2.999 ms/round`**)
          - `p16k` (`--prefill 16384`, **WITH GPU LoRA**): prefill **`3,904.19 tok/s`** (chunk **`4,092.4 tok/s`**), 16-tok decode **`85.49 tok/s`** (`pool` `4.60 → 2.22 ms/round`).
    - **10-Arm Unmeasured Opt-In 1-Var A/B Sweep (`IQ3_XXS`, `8,768 slots`, `ja` 32K, 256 tok, no LoRA):**
      - **`STRATA_GDN_STATE_VEC2=1` (ADOPT opt-in):** **`111.21 tok/s`** (`2,301.8 ms`, +3.19 tok/s vs 108.02 base, `pool 0.263 ms`, `mtp 3.075 ms`).
      - `STRATA_HC_PERSIST=1`: `109.72 tok/s` (`wait for rings 13.633 ms`)
      - `STRATA_EXP8_DYN_LDS_NT=1`: `108.68 tok/s` (`wait for rings 13.914 ms`)
      - `STRATA_SCORES_DX=1`: `107.99 tok/s`, `STRATA_GDN_VGPR_VERIFY=1`: `107.85 tok/s`, `STRATA_TOPK_MULTI=1`: `107.33 tok/s` (neutral)
      - `STRATA_ATTN_RDNA3_DPP=1`: `104.27 tok/s` (lowest `wait for rings` at **`13.453 ms/round`** and `mtp 3.042 ms`, but 132 rounds vs 122)
      - `STRATA_QWEN4_SUBWARP=1` (`103.18`), `STRATA_GR_RDNA=1` (`102.43`), `--spec 4` (`90.64`, `mtp 4.225 ms`): keep OFF / `--spec 3`.
    - **DFlash2 vs MTP A/B (`K:\Qwen4-35B-A3B\dflash2-qwen4-q4.pack` + `draft_vocab_qwen4_full.bin`, `IQ3_XXS`, `8,768 slots`, `ja` 32K):**
      - `pr20_iq3xxs_df2_spec6_ja.log` (`--spec 6`): `74.14 tok/s` (`drafts accepted 0.148`, `1.73 tok/round`, `dflash2 2.560 ms/round` eager due to `df2_hip_graph_disabled()`, `816 MiB` VRAM).
      - `pr20_iq3xxs_df2_spec4_ja.log` (`--spec 4`): `83.12 tok/s` (`drafts accepted 0.242`, `1.72 tok/round`, `dflash2 2.470 ms/round`).
      - **Verdict:** **MTP `--spec 3` (`111.21 tok/s`, `0.524` acceptance, `545 MiB` VRAM) clearly beats DFlash2 on Japanese `ja`**. Keep MTP `--spec 3` as default for `ja`.
    - **`code` 32K Decode (`IQ3_XXS + PLE Q5_1`, `8,768 slots`, `STRATA_GDN_STATE_VEC2=1`, 256 tok) — NEW ALL-TIME RECORD:**
      - `pr20_iq3xxs_8768_code_nolora.log` (NO LoRA): **`152.39 tok/s`** (`1,679.9 ms`, `3.19 tok/round`, `0.863` acceptance, `pool 0.705 ms`, `mtp 3.136 ms`).
      - `pr20_iq3xxs_8768_code_gpulora.log` (**WITH LPFchan GPU LoRA**): **`153.44 tok/s`** (`1,668.4 ms`, `3.27 tok/round`, `0.873` acceptance, `pool 0.691 ms`, `mtp 3.040 ms`) — **beats mainline `142.99 tok/s` by +10.45 tok/s (+7.3%) and Step 17 peak `144.99 tok/s` by +8.45 tok/s!**
    - **Practical Acceptance & Cache-Hit A/B (`IQ3_XXS + GPU LoRA`, `8,768 slots`, `ja` 32K, base `103.85 tok/s`):**
      - `STRATA_MTP_CUM_P=0.25`: `99.94 tok/s` (acceptance `0.488 → 0.650`, `wait for rings 13.56 → 12.81 ms`, but `1.81` vs `1.97 tok/round` — cutoff too aggressive; keep default OFF).
      - `--spec-min-p 0.15`: `99.92 tok/s` (`wait for rings 13.17 ms`, `1.84 tok/round`; keep default `0`).
      - `--adapt-async 1`: `103.68 tok/s` (neutral on 256-tok single turn; recommended for `--serve` multi-turn).
      - `STRATA_COLD_DYNAMIC_TOPK=1`: `102.35 tok/s` (CPU experts `0.14 → 0.11/layer`, `pool 0.325 → 0.275 ms`; minimal gain at 8,768 slots, keep default OFF).
    - **Breakthrough MoE Kernel Sweep (`STRATA_EXP_MODE=6/7/8`, `STRATA_GU_SWIGLU=1`, `IQ3_XXS`, `8,768 slots`) — NEW ALL-TIME DECODE RECORDS:**
      - `lm_head_lora_proj_b_kernel` `MAX_T=8` multi-token register array: regressed `wait for rings` by `+0.4 ms/round` due to VGPR pressure — **reverted** (existing GPU LoRA kernel is already ~0.2 ms/round).
      - 5-arm A/B (`expert-profile.bin`, `ja` GPU LoRA): `BASE 89.14 tok/s` (`wait 13.99 ms`) → `STRATA_GU_SWIGLU=1 96.23` (`13.85 ms`) → `STRATA_EXP_MODE=8 95.17` (`13.86 ms`) → `STRATA_EXP_MODE=6 111.14` (`12.23 ms`) → **`STRATA_EXP_MODE=7 109.71`** (**`wait for rings 11.48 ms/round`, -2.51 ms / -18%**, identical valid Japanese output).
      - **Full-speed records with `STRATA_EXP_MODE=7` + `expert-profile-q4lite-freq.bin` (`IQ3_XXS + PLE Q5_1`, `8,768 slots`):**
        - `pr20_em7_ja_nolora.log` (`ja` 32K, NO LoRA): **`118.71 tok/s`** (`2,156.5 ms`, `wait 12.163 ms`, `pool 0.255 ms`, `0.10 CPU exp/layer`) — **beats mainline `117.60` & Step 17 `118.00 tok/s`!**
        - `pr20_em7_ja_gpulora.log` (`ja` 32K, **WITH GPU LoRA**): **`107.32 tok/s`** (`2,385.4 ms`, `wait 11.938 ms`, `pool 0.235 ms`, +3.47 tok/s vs 103.85).
        - `pr20_em7_code_gpulora.log` (`code` 32K, **WITH GPU LoRA**): **`161.03 tok/s`** (`1,589.7 ms`, `3.08 tok/round`, `0.906` acceptance, `wait 12.968 ms`) — **first 160+ tok/s record on RX 7800 XT (3.94x vs llama.cpp Vulkan 40.85)!**
        - **Caveat on `p16k` (`pr20_em7_p16k_gpulora.log`):** `STRATA_EXP_MODE=7` drops 16K prefill to `3,528.99 tok/s` (chunk `3,663.5` vs `4,092.4` default, -9.6%).
      - **Decode-Only Gate (`STRATA_EXP_MODE_DEC=7`, opt-in default OFF) + `IQ3_XXS/IQ2_XXS/IQ2_XS` LDS `down` Kernel (`iq_kernels.cu`) — NEW ALL-TIME `ja` RECORD:**
        - `pr20_em7dec_ja_nolora.log` (`ja` 32K, NO LoRA): **`126.42 tok/s`** (`2,025.1 ms`, `wait 12.007 ms`, `pool 0.219 ms`, `0.09 CPU exp/layer`, `2.15 tok/round`) — **first 125+ tok/s `ja` record (+8.82 tok/s / +7.5% over mainline `117.60`)!**
        - `pr20_em7dec_ja_gpulora.log` (`ja` 32K, **WITH GPU LoRA**): **`109.73 tok/s`** (`2,333.0 ms`, `wait 11.855 ms`, `pool 0.277 ms`, +5.88 tok/s over 103.85).
        - `pr20_em7dec_code_gpulora.log` (`code` 32K, **WITH GPU LoRA**): `wait for rings` dropped **`12.968 → 12.004 ms/round`** (-0.96 ms/round, `145.63 tok/s` at 98 rounds).
        - `pr20_em7dec_p16k_gpulora.log` (`p16k` GPU LoRA): 16-tok decode recovered **`56.96 → 87.21 tok/s`** (prefill `3,565.86 tok/s`, chunk `3,702.7 tok/s`).
    - **`strata-q4-lite.exe` (PR #13 Standalone HIP `gfx1101`) Build Fix & `Qwen4-Balanced-Abliterated.strata` Benchmark:**
      - Fixed Windows HIP + MSVC `<utility>` `std::min<int64_t>` mangled-name collision in `engine/src/q4lite/q4_elastic.cu`.
      - Benchmarked `K:\Models\Qwen4-Balanced-Abliterated\Qwen4-35B-A3B-Balanced-abliterated.strata` (22.6 GB, ~50% VRAM / ~50% pinned RAM) + `Qwen4-35B-A3B-MTP.strata` (`--spec 3 --max-context 32768 --vram-cap-mib 14848`):
        - `q4lite_balanced_ja.log`: `64.79 tok/s` (`verify 40.1 ms/round, mtp 7.3 ms/round`, no PLE).
        - `q4lite_balanced_code.log`: `68.54 tok/s` (`verify 25.4 ms/round, mtp 7.2 ms/round`).
        - **Verdict:** `SC117 GSQ-RCO IQ3_XXS + PLE Q5_1 + GPU LoRA` on `strata.exe` (`118.71 / 161.03 tok/s`, 85.6% VRAM resident, 10.5 GB) decisively outperforms the 22.6 GB Balanced `.strata` pack on 16 GB RX 7800 XT.


---

## 10. Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101`) Real-Hardware Bring-Up & Native MIX1 (`mix-s`) Verification (`2026-12-09`)

- **OS / Driver Profile (Strictly Separated from Win11 WDDM)**:
  - **OS**: Ubuntu 24.04.5 LTS, apt ROCm 10.2 (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`, Clang 24.0.0)
  - **Display Topology**: `linux-display` (`STRATA_HIP_SAFE_CAP_MIB=15360`, `15.00 GiB`), `Agent 2 = gfx1101`, `Agent 3 = gfx1036`
  - **0-SSD Invariant**: `vm.swappiness=0`, `SwapTotal=0`, `pswpin_delta=0`, `pswpout_delta=0` across all runs
- **PR #24 Real-HW & Upstream CI Gates Resolved**:
  - **Gate 1 (`lgplv3_licenses`)**: Synced official `COPYING.LESSER` (7,652 B) and `COPYING` (35,149 B) via `tools/sync_lgplv3_licenses.py` (preserving upstream MIT `LICENSE` and `NOTICE`).
  - **Gate 2 (`composer_ring_wiring`)**: Wired `Rx7800XtContextRing` into `app/host/src/components/ComposerControls.tsx` and connected `rx7800xtOverrides` / `rx7800xtAutoTune` (`temperature`, `n_ctx`, `n_batch`, `n_ubatch`, `draft_n`, `os_profile`) in `app/host/src/lib/types.ts` and `app/host/src/lib/store.ts`.
  - **Gate 3 (`cmake-cpu` & `py-tools`)**: Restored `engine/src/image/vae/safetensors_lite.hpp`, added repo-root `WORKING_DIRECTORY` to `pr19_*` CTest entries in `engine/CMakeLists.txt` and `engine/tests/CMakeLists.txt`, fixed `GgufFile` header cache collision in `engine/include/strata/artifact/gguf_reader.hpp` (added 4 KiB FNV-1a prefix hash), and guarded SYCL-only `terminal/tools/test_xe_telemetry.py`. Result: **`cmake-cpu` 221/221 PASS (0 FAIL, 3 SKIP)**.
- **First Ubuntu 24.04.5 LTS + ROCm 10.2 (`linux-display`, `15360 MiB`, KFD HIP Graph ON) Real-HW Baseline (`IQ3_XXS + PLE Q5_1`, NVMe)**:
  - Built `build-linux-gfx1101-q4lite/strata` (`-DSTRATA_GEOMETRY=q4_lite`, `gfx1101`).
  - Native KFD HIP Graph capture succeeded cleanly (`1-token` in `16.1 ms`, `3-token` in `3.8 ms`), expert pre-fill `12,096 MB/s` (+42% vs Win11 `8,484 MB/s`), `PCIe 28.5 GB/s`, `0-SSD` verified.
  - `iq3xxs_ja_nolora_nvme_hg1.log` (`ja` 32K, no LoRA, `--ple-io ram`, `RLIMIT_MEMLOCK=3.8 GiB`): **`93.58 tok/s`** (`2,735.6 ms`, `wait for rings 13.925 ms`, `host 3.942 ms/round` due to 25.6 GiB RAM pressure on 32 GB host without `--mmap-experts --resident-cpu-experts`).
  - `iq3xxs_code_nolora_nvme_hg1.log` (`code` 32K, no LoRA, `--ple-io ram`): **`149.71 tok/s`** (`1,710.0 ms`, `3.43 tok/round`, `0.910` acceptance, `host 1.929 ms/round`).
  - **32 GB Linux RAM Boundary Finding**: Locking full 14.3 GiB PLE (`ulimit -l unlimited`) + 11.28 GiB full expert arena (25.6 GiB total) exceeds safe headroom on 32 GB desktop Linux. Use `--mmap-experts --resident-cpu-experts` (~1.7 GiB CPU experts + 14.3 GiB PLE = ~16 GiB RAM) or 100%-VRAM-resident `MIX1` (`mix-s`).
- **Native `MIX1 v1` (`Qwen4-35B-A3B-mix-s.mix`, 12.437 GiB) C++17 Reader & RDNA 3 (`gfx1101`) Wave32 HIP `mix.mad1` Kernel Verification**:
  - Audited `Qwen4-35B-A3B-mix-s.mix` (0BSD `MIX1 v1` ABI): **20,480 MoE expert tensors = `9.872 GiB`** + 250 `u5` dense projections (`0.838 GiB`) + `lm_head` (`0.481 GiB`) + norms/routers (`0.751 GiB`) = **`11.94 GiB` VRAM for 100% resident weights** (zero CPU experts, ~3.06–3.56 GiB VRAM headroom for KV + MTP).
  - Implemented `engine/include/strata/artifact/mix1_reader.hpp` (`Mix1Reader`), `engine/include/strata/kernels/mix_mad1_gfx1101.hpp`, `engine/src/kernels/cuda/mix_mad1_gfx1101.cu` (zero-LUT ALU decode `((m * 0x01010101u) >> 24) - 126`, 16-row sub-run parallel Wave32 GEMV, zero `atomicAdd`), and `engine/tests/mix1_gfx1101_parity_bench.cpp`.
  - **Real RX 7800 XT (`gfx1101`) Parity & Latency Results (7/7 PASS, `cos = 1.00000000`, `max_err <= 1.31e-7`)**:
    - `in_proj_qkv` (`u5 bf16g`, `8192×2048`): `230.77 us` (v1) → **`84.42 us` (`127.8 GB/s`, 2.7×)**
    - `experts.0.gate_up` (`u2 rowf32`, `1024×2048`): `190.49 us` → **`14.69 us` (13.0×)**
    - `experts.8.gate_up` (`u3 rowf32`, `1024×2048`): `193.06 us` → **`17.30 us` (11.2×)**
    - `experts.9.gate_up` (`u4 rowf32`, `1024×2048`): `190.94 us` → **`14.42 us` (13.2×)**
    - `experts.24.down` (`u2 rowf32`, `2048×512`): `190.47 us` → **`9.00 us` (21.2×)**
    - `experts.0.down` (`u3 rowf32`, `2048×512`): `193.09 us` → **`8.79 us` (22.0×)**
    - `experts.8.down` (`u4 rowf32`, `2048×512`): `189.71 us` → **`8.86 us` (21.4×)**
  - **Batched Top-8 Heterogeneous MoE + Full `lm_head` (`i8`) Real-HW Verification (`mix1_gfx1101_parity_bench.cpp`)**:
    - Batched top-8 MoE (`u2/u3/u4` mixed, 8.34 MiB active, `gate_up` + fused `SwiGLU+FWHT128` + weighted `down` combine, zero `atomicAdd`): **`89.53 us/layer` (`3.58 ms` for 40 layers, `97.7 GB/s`, `cos = 1.00000000`, `max_err = 3.87e-9`)**.
    - Full `lm_head.weight` (`248320×2048`, `i8 + bf16g`, 492.6 MiB): **`1.66 ms` (`311.0 GB/s`, `cos = 1.00000000`, `max_err = 5.17e-8`)**.
  - **Full 40-Layer Elastic VRAM `Mix1GpuModel` + Real-Weights Forward Benchmark (`engine/include/strata/core/mix1_gpu_model.hpp`, `engine/tests/mix1_full40l_vram_bench.cpp`)**:
    - Elastic profile-ranked placement under `STRATA_HIP_SAFE_CAP_MIB=15360` (with 3.99 GiB pre-occupied VRAM): **`10.367 GiB VRAM` + `1.571 GiB pinned-RAM`** (`8,564 / 10,240` experts = `83.6%` VRAM resident; `100%` on clean boot/headless `15,872 MiB`), **`1,614 MiB` VRAM free**, **`0-SSD` (`pswpin=0, pswpout=0`)**.
    - Full 40-layer forward pass (`250 dense u5` + `40× top-8 MoE u2/u3/u4` + `lm_head i8`, 1-tok floor without MTP): **Eager (`HIP_GRAPH=0`) `18.48 ms/tok` (`54.1 tok/s`)** vs **Graph (`HIP_GRAPH=1`) `23.95 ms/tok` (`41.8 tok/s`, `0.77×`)** — confirming `HIP_GRAPH=0` is faster on mixed VRAM+mapped-host ~450-node graphs.
  - **Post-Reboot 100% VRAM-Resident 40-Layer Benchmark (`mix1_full40l_vram_bench.cpp`, `linux-display`, `STRATA_HIP_SAFE_CAP_MIB=15360`)**:
    - Loaded **`11.938 GiB VRAM + 0.000 GiB pinned-RAM` (`10,240 / 10,240` experts = `100.0%` VRAM resident)** in `5.02 s` (`3,782 MiB` VRAM free).
    - Full 40-layer real-weights forward (1-tok floor, no MTP): **Eager (`HIP_GRAPH=0`) `13.46 ms/tok` (`74.3 tok/s`)**, **Graph (`HIP_GRAPH=1`) `13.20 ms/tok` (`75.8 tok/s`, `1.02×` speedup)** — confirming `HIP_GRAPH=1` wins once 100% VRAM resident!
  - **First End-to-End Native `strata-mix` Text Generation (`engine/src/mix/mix_main.cpp`, `Qwen4-35B-A3B-mix-s.mix` + `Qwen4-35B-A3B-PLE-IQ4_NL.gguf`)**:
    - Reused `libq4lite_gpu.a` (GDN, QSA, HC, Router, PLE) and `libq4lite_core.a` (`PleTable`) read-only without modifying `engine/src/q4lite/`.
    - Fixed `STRATA_GDN_QH(head, h_k, h_v)` grouped Q/K→V head pairing in `engine/src/kernels/cuda/fused_gdn.cu` (default-OFF when `STRATA_GDN_PAIR_GROUPED` is unset; active for Qwen4 `q4_lite` / `strata-mix` builds).
    - **100% VRAM resident (`11.988 GiB VRAM`, `0.000 GiB` pinned-RAM, `10,240 / 10,240` experts = `100.0%`)**, **`1.50–1.52 s` model load**, **`3,558–3,574 MiB` free VRAM**, **`0-SSD` (`pswpin_delta=0, pswpout_delta=0`, PASS)**.
    - **Unoptimized Eager Baseline (1-tok decode, no HIP Graph, no fused HC/dense, no MTP)**:
      - **Code (`Write a Python function to merge two sorted linked lists.`)**: coherent `ListNode` + `merge_two_lists` Python code at **`42.47 tok/s`** (`23.55 ms/tok`, prefill `44.9 tok/s`).
      - **Japanese (`大規模言語モデルの仕組みを800字程度で説明してください。`)**: fluent structured Japanese explanation at **`42.10 tok/s`** (`23.75 ms/tok`, prefill `45.0 tok/s`).
    - **Wave 1 Optimization (`STRATA_Q4_SPEC_WAVE32=1` + Fused BF16 HC `mix_hc_down_inject_bf16_f32`/`mix_hc_up_mix_bf16_f32` + 32-bit `load_4codes<5>` + Full 40L HIP Graph `--graph 1` via `attn_decode_dev`)**:
      - `rocprofv3` identified top-2 bottlenecks: `mix_mad1_gemv_v2_kernel<5>` (`7.68 ms/tok`, 32.5%) and `mix_bf16_gemv_kernel` (`4.59 ms/tok`, 19.4%).
      - **Code (Eager `--graph 0`)**: **`48.02 tok/s`** (`20.82 ms/tok`, +13.1%, bit-identical output).
      - **Code (HIP Graph `--graph 1`)**: **`50.40 tok/s`** (`19.84 ms/tok`, **+18.7%**, bit-identical output, `0-SSD PASS`).
      - **Japanese (HIP Graph `--graph 1`)**: **`50.02 tok/s`** (`19.99 ms/tok`, **+18.8%**, `0-SSD PASS`).
    - **Wave 2 RDNA 3 Microarchitecture Optimization (Single-Token, No MTP)**:
      - Eliminated quarter-rate 32-bit integer multiplies (`v_mul_lo_u32`) in `mad1_decode_q` via full-rate RDNA 3 **`__umul24` (`v_mad_u32_u24`) + `__builtin_amdgcn_sad_u8(m, 0, -126)`** (fuses `-126` bias directly into `v_sad_u8`).
      - Replaced divergent `u5`/`u3` loads with branch-free coalesced 20-lane/12-lane `uint32_t` loads + `__shfl` + `__builtin_amdgcn_alignbit`.
      - Deferred Wave32 `__shfl_xor` reductions out of the K-block loop in both `mix.mad1` and `lm_head` (`lm_head` jumped **`1.460 ms → 0.899 ms` = `548 GB/s`, 88% of RX 7800 XT peak GDDR6 bandwidth!**).
      - Added 8-row chunk path for `N <= 1024` (saturating all 60 CUs), dual-stream `stream2` shared/MoE overlap inside HIP Graph, fused `mix_moe_add_shared_hc_inject_f32`, and removed duplicate MoE FWHT.
      - **Code (`--graph 1`, 160 tok)**: **`62.54 tok/s`** (`15.99 ms/tok`, **+47.3%** over baseline, bit-identical, `0-SSD PASS`).
      - **Japanese (`--graph 1`, 160 tok)**: **`63.09 tok/s`** (`15.85 ms/tok`, **+49.9%** over baseline, bit-identical, `0-SSD PASS`).
    - **Wave 3 MTP Speculative Decoding (`--mtp Qwen4-35B-A3B-MTP.strata --spec 1..3 --graph 1`, `linux-display`, `15360 MiB`)**:
      - Fixed remaining `head % h_k` → `STRATA_GDN_QH(head, h_k, h_v)` at 4 sites in `engine/src/kernels/cuda/verify_kernels.cu` (required for `gdn_verify`/`gdn_commit_dev` parity under `-DSTRATA_GDN_PAIR_GROUPED=1`).
      - Added zero-spill (`0 B/lane`) `T=1..4` weight-reusing batched kernels in `mix_mad1_gfx1101.cu` (`mix_mad1_gemv_batch_f32`, `mix_i8_bf16g_gemv_batch_f32`, `mix_hc_down_inject/up_mix_bf16_batch_f32`, `mix_mad1_moe_topk_batch_f32` with 8-row `down_combine` at `16 waves/SIMD`).
      - Implemented `engine/src/mix/mix_mtp_drafter.hpp` (`MixMtpDrafter`: BF16 trunk weights, 256 `S_K` experts with normalized `q4lite::gpu::fwht128`, shared `mix-s` `embed_row_f32` + `i8 lm_head`, Refresh/Chain HIP Graph capture; `386.3 MiB` VRAM, `0.18 s` load; total `13,228 MiB` VRAM used, `3,140 MiB` free).
      - Captured full 40-layer Verify + `spec_accept` + PLE/GDN/QSA Commit in a single HIP Graph.
      - **Code (`160 tok`, `--graph 1`, EXACT MATCH vs `--spec 0`, `0-SSD PASS`)**: **`101.10 tok/s`** (`--spec 2`, `9.89 ms/tok`, `2.50 tok/rnd`, `75.0%` acc, **2.38×** vs baseline `42.47` / **+61.7%** vs Wave 2 `62.54`); `--spec 1` `93.91 tok/s` (`88.2%` acc); `--spec 3` `88.31 tok/s` (`60.8%` acc).
      - **Japanese (`160 tok`, `--graph 1`, EXACT MATCH vs `--spec 0`, `0-SSD PASS`)**: **`89.56 tok/s`** (`--spec 1`, `11.17 ms/tok`, `1.77 tok/rnd`, `76.7%` acc, **2.13×** vs baseline `42.10` / **+42.0%** vs Wave 2 `63.09`); `--spec 2` `83.92 tok/s` (`51.9%` acc).
      - **Rejected**: `mix_mad1_gemv_batch_kernel` `CHUNK_ROWS=16` for `T=2,3` regressed Code `--spec 2` `96.47 → 86.91 tok/s` (occupancy drop); reverted to `CHUNK_ROWS=8`.
    - **Wave 4–7A `strata-mix` (`mix-s` + `PLE-Q5_1` + `MTP-1207 e45bb952`, `linux-display`, `15360 MiB`, `0-SSD PASS`, combined `ΔKLD = 0.000`)**:
      - **ADOPTED Wins**:
        - Wave 4A–4E (`6fc4436a9` / `122d982f3`): `PLE-Q5_1` + `MTP-1207` + Deduplicated Batched MoE (`STRATA_MIX_DEDUP_MOE=1`) + `NUM_WAVES=4` (`T>=4, N>=2048`) + Zero-Copy GDN Verify (`-60` D2D copies/rnd) + FR-Spec 48K MALL (`STRATA_MTP_FRSPEC_48K=1`, `49.5 MiB < 64 MiB MALL`, `-212 MiB` VRAM) → Code `116.45 tok/s`.
        - Wave 5B–5E (`8b552efb5` / `bf11261c9`): 4-deep software-pipelined MAD1/MoE decode (`+12.9%`), HC 260-block tail-effect fix (`65 → 260` blocks), native RDNA 3 WMMA FP16 (`128×128` Dense + Fused `BM=32` MoE), GPU `lm_head` LoRA (`--lora *.lhl`, `17.67 MiB`, JA `85.75 tok/s`), Auto-SAM (`STRATA_MTP_AUTOSAM=1`, opt-in for repetitive workloads), dynamic long-ctx `kv_res_mib=20 MiB/1K` → **16K Prefill `1,666.4 tok/s`**, **32K Needle 3/3 `1,572.2 tok/s`**, **96K Needle 3/3 `1,096.6 tok/s` (decode `93.45`, `95.9%` VRAM)**, **192K Needle 3/3 `465.4 tok/s` (decode `34.89`, `0-SSD PASS`)**.
        - Wave 6E (`2073fd823`): `moe_dedup` `CHUNK_ROWS=16` (`C=1,2`) + Win11 `STRATA_GDN_STATE_VEC2=1` / `STRATA_QSA_DECODE_PERMLANE=1` → JA `95.02 tok/s`.
        - **Wave 7A (Bit-Exact Dense Projection Fusion, `STRATA_MIX_FUSE_DENSE_PROJ=1`, opt-in default OFF)**: Fused `qkv+z` (30 GDN layers), `q+k+v` (10 QSA layers), and `sh_gate+sh_up` (40 layers) via `mix_mad1_gemv_pair_batch_f32` / `mix_mad1_gemv_triple_batch_f32` (`-90` launches/round, eliminates 64-block/60-CU tail waste, zero VGPR spill, **`ΔKLD = 0.000` Exact Match**) → **Code `133.09 → 136.15 tok/s` (+2.3%)**, **JA `94.62 → 95.88 tok/s` (+1.3%)**.
        - **Wave 7B-1 (`moe_dedup<MAX_C>` Template VGPR Cut)**: Eliminated unreachable `cnt > T` branches (`VGPR 145 → 112/115` for `T=2`, `124/126` for `T=4`, `SPILL=0`, `ΔKLD = 0.000`) → **JA `95.88 → 97.41 tok/s` (+1.6%)**, Code `135.44 tok/s`.
        - **Wave 7C (MoE Prefill WMMA VGPR Cut)**: Removed dead `case 5` from `mix_mad1_moe_prefill_wmma_kernel` + `__launch_bounds__(128, 3)` (`VGPR 230 → 191`, `SPILL=0`, `ΔKLD = 0.000`) → **16K Prefill `1,666.4 → 1,788.6 tok/s` (+7.3%)**, **32K Prefill `1,572.2 → 1,707.8 tok/s` (+8.6%) + post-32K Decode `103.89 → 115.66 tok/s` (+11.3%, Needle `3/3 PASS`, `0-SSD PASS`)**.
        - **Wave 8A + 8B + Stage 1-1 + Stage 2 (`2026-12-10`, `linux-display`, `15360 MiB`, `SPILL=0`, `0-SSD PASS`)**:
          - **Wave 8A (`STRATA_MIX_DPP_REDUCE=1` + `STRATA_MIX_MOE_DOWN_W2=1`, opt-in default OFF, `ΔKLD = 0.000` Exact Match)**: Replaced 4 of 5 `__shfl_xor` (`ds_bpermute`) stages with RDNA 3 `row_shl:1/2/4/8` DPP (`17,920` `_dpp` ops, `SPILL=0`) across dense + MoE `gate_up`/`down` AND added `NUM_WAVES=2` (64-thread, half-LDS) `moe_dedup_down` (`K=512`). 1-var A/B: Code `134.81 → 140.01` (`DPP=1`) / `140.99` (`W2=1`) / **`144.32 tok/s`** (both + `gate_up` DPP, **+7.1%**, **BEATS Win11 `UD-IQ3_S` `143.47 tok/s`!**); JA `96.34 → 98.59` (`DPP=1`) / `99.50` (`W2=1`) / **`100.05 tok/s`** (both).
          - **Wave 8B (`STRATA_MIX_MICRO_FUSE=1`, opt-in default OFF, `ΔKLD = 0.000` Exact Match)**: Fused GDN `a/b+gates` (`-30` launches/rnd) + shared `swiglu+fwht128` (`-40` launches/rnd) → Code `144.20 avg tok/s`, JA `100.38 avg tok/s` (peak `100.55`).
          - **Stage 2 (`STRATA_MTP_FRSPEC_PROFILE=48k-ja` / `ja`, `ΔKLD = 0.000` Exact Match)**: Rebalanced FR-Spec 48K MALL (`49.5 MiB < 64 MiB MALL`, 20K EN/Code + 100% Kana + 23.1K Kanji = 3.4× more Kanji, 0 extra VRAM) → **JA `100.53 → 102.59 avg` (peak `102.73 tok/s`, +2.0%, accept `55.3% → 58.4%`)**; `ja` 56K (`57.8 MiB`) matched at `102.56 tok/s` with zero MALL eviction.
          - **Stage 1-1 (`--kv int8` / `--kv k8v4`, `--kv fp8` strictly rejected)**: Wired `attn_set_kv_format()` + dynamic `kv_res_mib` (`int8=11`, `k8v4=8 MiB/1K`). **96K `--kv int8`**: **`1,559.3 tok/s`** (**+42.2%** vs `fp16` `1,096.6`, **`10,240/10,240 = 100.0%` experts in VRAM**, `0-SSD=(0,0,0)`). Exact single-token KLD: `int8` `JA-26=0.000084` (Gold) / `Code-21=0.005257` (mean `0.00267 <= 0.005`, `top1=100%`); `k8v4` `JA-26=0.009627` / `Code-21=0.030694` (`top1=100%`, opt-in for 192K/256K).
          - **Wave 9A (`STRATA_MIX_PF_FUSE=1`, opt-in default OFF, `ΔKLD = 0.000` Exact Match)**: Fused `fwht128_to_f16`, `swiglu_fwht128_f16`, and `gather_rows_f32_to_f16` (`16K Prefill`: `1,787.8 → 1,788.6 tok/s`, peak `1,813.0 tok/s`, `0-SSD=(0,0,0)`).
          - **Wave 8C (Extended RDNA 3 DPP on HC/BF16/i8 GEMVs, `STRATA_MIX_DPP_REDUCE=1`, `SPILL=0`, `ΔKLD = 0.000` Exact Match)**: Guided by M13 `rocprofv3` trace (`273.2 ms` across `hc_up_mix`/`hc_down_inject`/`bf16_gemv`/`i8_bf16g_gemv`), converted all 8 batch + 1-tok kernels to `wave32_sum_dpp` → **Code `145.26 avg` (peak `145.52 tok/s`, `6.87 ms/tok`, `+1.4%` vs Win11 `UD-IQ3_S` `143.47`)**, **JA `103.50 avg` (peak `103.62 tok/s`, `9.65 ms/tok`, `48k-ja`)**, `0-SSD PASS`.
          - **Wave 9B (`STRATA_MIX_PF_WMMA_V2=1`, opt-in default OFF, `SPILL=0`, `ΔKLD = 0.000` Exact Match)**: Guided by M13 `rocprofv3` (`1,967 ms` Dense WMMA + `1,708 ms` MoE WMMA + `378 ms` `f32_to_f16`; `hipStreamSynchronize` only `72 ms` = `0.8%`), added register-prefetched `mix_f16_wmma_gemm_128x128_v2_kernel`, `BM=64` `mix_mad1_moe_prefill_wmma_bm64_kernel` (2× fewer weight dequants), and `mix_moe_swiglu_fwht128_batch_f16` → **16K Prefill `1,779.2 → 1,855.3 tok/s` (`1,853.0` avg, `+4.3%`, `-378 ms`, `EXACT` parity, `0-SSD PASS`)**; **192K `--kv k8v4 --prefill-chunk 256`**: `1,128.8 tok/s` (`10,240/10,240 = 100.0%` experts in VRAM, `14,602 MiB`, 0 GTT / 0-SSD). Confirmed `chunk=4096` spills GTT on `15360 MiB`.
          - **Wave 9C (QSA WMMA Prefill + `STRATA_MIX_PF_WMMA_ROUTER=1` + `STRATA_Q4_ROUTER_N=1`, `SPILL=0`, `0-SSD PASS`)**:
            - Enabling `STRATA_QSA_PREFILL_FUSE_GFX11=1 + STRATA_PA_FAST=1 + STRATA_QSA_PATTN_W32=1 + STRATA_QSA_ROWS=1 + STRATA_GDN_FUSE_GFX11=1 + STRATA_GDN_CHUNKED=1` cut 10L QSA attention `2,051 ms → 498.7 ms` (**4.1×**, `1,876.2 → 2,288.3 tok/s`, **`EXACT` parity**). Confirmed `STRATA_RDNA3_BF16_FA=1` (`2,051.8`) slower and `STRATA_QSA_INDEXER_INT8=1` (`757.4`, DIFF) dead end on `gfx1101`. Custom `mix_f16_wmma_gemm_128x128_v2` microbenchmarked **`28.0 TFLOPS`** vs `hipblasGemmEx` `7.8 TFLOPS` (`3.59×`).
            - Replacing scalar `k_router` (`442.5 ms`) with WMMA GEMM + `mix_router_topk_sg_f32` (`STRATA_MIX_PF_WMMA_ROUTER=1`) + PLE `f32_to_f16` dedup pushed **16K Prefill `2,263.9 → 2,419.3 tok/s`** (`2,416.7` avg, `6.77 s`, `+33.4%` cumulative vs `1,813.0`, `ΔKLD=0.00471 <= 0.005` Silver PASS, `top1=100%`).
            - **192K `--kv k8v4 --prefill-chunk 256` Real Needle-in-a-Haystack (`196,608` tok, 15%/50%/85%)**: **`3/3 PASS`** (`7392`/`4816`/`9524`), **`1,196.3 tok/s`** (`164.3 s`, **`2.57×`** vs `fp16` `465.4`), 1-tok decode **`57.63 tok/s`**, `14,586 MiB` VRAM, `100.0%` experts in VRAM, `0-SSD PASS`.
            - **`STRATA_Q4_ROUTER_N=1` Decode**: **Code `145.97 tok/s`** (`6.85 ms/tok`, `+1.7%` vs Win11 `UD-IQ3_S`), **JA `103.67 tok/s`**.
          - **M9 Multi-Layer GGUF LoRA (`mix_gguf_lora.hpp` + FP16 Dense/MoE-r2 GPU kernels, `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf`, 22L + `lm_head` r5, `114.56 MiB` FP16 VRAM, `SPILL=0`, `0-SSD PASS`)**:
            - **Code (`--spec 3`)**: `145.97 → 139.29 tok/s` (`-4.6%`, `>= 100 tok/s` PASS).
            - **JA (`--spec 1`, `48k-ja`)**: `103.14 → ` **`103.47 tok/s`** (**FASTER than Base**, MTP accept **`58.4% → 65.6%`**, `>= 100 tok/s` GATE PASS, `+20.7%` faster than retired `LPFchan` `85.75 tok/s`, clean JA prose with zero stray EN/Cyrillic).
          - **Wave 10 — External-Repo Prefill/LoRA + `MIX_S_1M_HYBRID_KV_DESIGN.md` Step 1 & Step 2 (`linux-display`, `15360 MiB`, `0-SSD PASS`)**:
            - **Avalon Dynamic `ubatch` (`--prefill-chunk auto` / `STRATA_MIX_DYNAMIC_UBATCH=1`)**: `hipMemGetInfo` auto-clamped to OS safe cap (`16K` -> `chunk=2048` at `2,445.7 tok/s`; `16K +MTP +LoRA` -> `chunk=1536` at `2,390.8 tok/s`; `256K` -> `chunk=128`, `0-SSD PASS`).
            - **Multi-Layer GGUF LoRA Wired into `prefill_chunks`**: Full 22-layer dense + MoE-r2 LoRA consistency across prompt & decode (`16K` `2,390.8 tok/s` = only `-2.2%` overhead).
            - **1M Hybrid KV Step 1 (`--kv-hybrid` / `STRATA_MIX_KV_HYBRID=1`, per-layer Hot VRAM `k8v4` + Cold Pinned DDR5 RAM `k8v4`, `ΔKLD=0.000`, `0-SSD PASS`)**:
              - **256K (`262,144`)**: `7/10` VRAM (`1,428 MiB`) + `3/10` Pinned RAM (`612 MiB`), `10,240/10,240 = 100.0%` experts VRAM, `--spec 3 --graph 1` Decode **`134.44 tok/s`** (`7.44 ms/tok`).
              - **512K (`524,288`)**: `2/10` VRAM (`816 MiB`) + `8/10` Pinned RAM (`3,264 MiB`), `10,240/10,240 = 100.0%` experts VRAM, `--spec 3 --graph 1` Decode **`133.02 tok/s`** (`7.52 ms/tok`).
              - **1M (`1,048,576`)**: `0/10` VRAM + `10/10` Pinned RAM (`8,160 MiB`), `9,967/10,240 = 97.3%` experts VRAM, `15,120 MiB` VRAM (`1,248 MiB` free), `--spec 3 --graph 1` Decode **`119.84 tok/s`** (`8.34 ms/tok`, `0-SSD PASS`).
            - **1M Hybrid KV Step 2 (`--kv-cold-q4` / `STRATA_MIX_KV_COLD_Q4=1`, Hot VRAM `k8v4` + Cold Pinned RAM Hadamard-rotated `q4_0`, `0-SSD PASS`)**:
              - **Gold KLD Gate PASS**: `5 VRAM / 5 Cold Q4` **`marginal_dKLD = 0.000016 nats`** (`top1=100%`), `0 VRAM / 10 Cold Q4` **`marginal_dKLD = 0.000105 nats`** (`<= 0.001` Gold).
              - **1M (`1,048,576`) RAM Savings**: Cold RAM KV drops `8,160 → 5,760 MiB` (+ MTP `816 → 576 MiB` = **`-2.58 GiB` RAM saved**), `--spec 3 --graph 1` Decode **`94.10 tok/s`**.
              - **256K Full Prefill + Formal Qwen4 Needle-in-a-Haystack `3/3 PASS` (`262,144` tok) on Display `15,360 MiB`**: `14,608 MiB` VRAM (`1,760 MiB` free, `100.0%` experts VRAM), `7/10` VRAM `k8v4` + `3/10` Pinned RAM `q4_0`, Prefill **`749.7 tok/s`** (`349.7 s`), output **`7392, 4816, 9524<|im_end|>` (3/3 verbatim)**, `0-SSD PASS`.
            - **Wave 10B — Zero-Atomic Fused MoE Combine (`STRATA_MIX_PF_COMBINE=1`) + Pinned Host Routing (`SPILL=0`, `0-SSD PASS`)**:
              - Eliminated pageable staging on 320 layers/16K + dead `h_gu`/`h_dn` D2H copies (`2,445.7 → 2,601.6 tok/s`, `+6.4%`) + replaced `hipMemsetAsync(p_moe_out)` + atomic `mix_scatter_add_weighted` + `mix_moe_add_shared_hc_inject_batch` with single `float4` zero-atomic `mix_pf_moe_combine_hc_inject_f32` → **16K Prefill `2,661.8 tok/s`** (`6,155.1 ms`, **`+8.8%`** vs Wave 9C, **`+46.8%`** vs Wave 9A, `ΔKLD=0.000299` Gold PASS, `top1=100%`).
            - **Wave 11A — `hc.inject` `N=4` 4× Reuse + WMMA L2 2D Tile Swizzle (`GROUP_M=8`) + `f32_to_f16` 4× MLP (`SPILL=0`, `0-SSD PASS`)**:
              - **16K Prefill `2,687.0 tok/s`** (`6,097.5 ms`, **`+11.1%`** vs Wave 9C, **`+48.2%`** vs Wave 9A, `ΔKLD=0.00084 <= 0.001` Gold PASS, `top1=100%`).
              - **Wave 11B/11C Reverted Dead Ends**: `bm64` 32 KiB XOR-swizzled LDS (`2,687 → 2,658 tok/s`, VGPR remained `236 > 192` so still 1 WG/CU), `lm_head` i8 GEMV 2-deep prefetch (`145.97 → 143.81 tok/s`, VGPR pressure); both reverted cleanly.
            - **Wave 10A Confirmed Dead Ends**: `JartX/vllm` `64×32` WMMA (`STRATA_MIX_WMMA_64X32=1`, `2,445.7 → 2,297.8`, `-6.0%`), `STRATA_MIX_PF_HC_FUSE=1` (`2,444.4 → 2,346.3`, `-4.0%`).
      - **CONFIRMED DEAD ENDS (Do Not Retry on `mix-s`)**:
        - Re-quantizing `mix-s` 5-bit MAD1 dense weights (`dense_i8`, `dense_q5_g32`, `dense_q4`) or target `i8 lm_head` (`lmhead_q4`): ALL failed full-vocab teacher-forced KLD gate (`mean_ΔKLD = 0.019–0.228 > 0.01`); reverted.
        - `CurveK K=4` (`--spec 4`, `N=5`) as default: Code regressed `131.95 → 116.95 tok/s` (`-11.4%`); capped `--spec auto` at `K=3` unless `ema_acc > 0.92`.
        - `Auto-SAM` with `min_match=3` on short 160-tok Code: regressed `116.78 → 107.24 tok/s` (`-8.2%`); keep opt-in (`min_match>=4` for repetitive/JSON).
        - 8-col `mix_hc_up_mix_bf16_batch_kernel` (`256` blocks, Wave 7B-2): regressed Code `135.44 → 133.00` and JA `97.41 → 94.22` (LDS bloat + halved grid latency hiding); reverted to 4-col (`512` blocks).
    - **Ubuntu 24.04.5 LTS + ROCm 10.2 (`linux-display`, `15360 MiB`) `strata` Main Binary (`IQ3_XXS + PLE Q5_1`, `--resident-experts --ple-io mmap`, `0-SSD PASS`) — BEATS WIN11 CODE RECORD**:
      - **Env**: `STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_EXP_MODE_DEC=7 STRATA_DECODE_MEGA_FUSE=1 STRATA_QSA_DECODE_PERMLANE=1 STRATA_GDN_STATE_VEC2=1 STRATA_PF_HC_FUSE=1 STRATA_GDN_CHUNKED=1 STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1 STRATA_PF_MOE_FUSED_DEQUANT=1 STRATA_ZEN5_6WORKERS=1`.
      - **`STRATA_HIP_GRAPH=0` vs `1` A/B (`--expert-cache 7650` → `8,768 slots`, `0-SSD PASS`) — Native KFD HIP Graph WINS 4/4**:
        - **Code (no LoRA)**: `HG=0` `159.25 tok/s` → **`HG=1` `161.53 tok/s`** (`1,584.8 ms`, `pool 1.101 ms`, `host 0.327 ms`, **BEATS Win11 all-time Code record `161.03 tok/s`!**)
        - **Code (+GPU LoRA)**: `HG=0` `127.86 tok/s` → **`HG=1` `129.06 tok/s`**
        - **JA (no LoRA)**: `HG=0` `109.45 tok/s` → **`HG=1` `111.52 tok/s`** (`pool 0.548 ms`, `host 0.103 ms`)
        - **JA (+GPU LoRA)**: `HG=0` `96.47 tok/s` → **`HG=1` `97.59 tok/s`**
      - **High-Residency Linux `15360 MiB` Cap (`--expert-cache 8700` → `9,949 / 10,240` experts = `97.2%` VRAM resident, `0.00–0.01 CPU exp/layer`)**:
        - **JA (+GPU LoRA, `STRATA_EXP_MODE=7`)**: **`108.51 tok/s`** (`wait 13.848 ms`, matches Win11 `109.73` within `1.1%`).
        - **16K Prefill (`--prefill 16384`, `--expert-cache 8200`)**: **`3,866.58 tok/s`** (`4,237.1 ms`, `0-SSD PASS`, `2.32×` faster than `strata-mix`).
        - **Cap Limit Recorded**: `--expert-cache 9000` (`4,110 + 11,548 = 15,658 MiB`) cleanly rejected by `15360 MiB` guard (`rc=1`); max safe `linux-display` value is `8700` (`9,949 slots`).
      - **`rocprofv3` Bottleneck Profile (`wait for rings 13.87 ms` vs Win11 `12.00 ms`)**: `native_gu_lds_kernel<21/22>` & `native_down_lds_kernel<21>` confirmed active; top non-MoE decode hotspots on Linux ROCm 10.2 are `native_q6_k_packed_kernel` (`2.79 ms/rnd` verify+MTP), `rdna_gr_up/down` (`2.22 ms/rnd`), `router_top10_fast_kernel` (`1.30 ms/rnd`), and `copy_rows_from_mapped_kernel` (`0.81 ms/rnd`).

## 2026-12-13 [Linux-ROCm10.2-display] mix-s + PLE Q8_0 shared router

**HOLD / quality gate REJECT, OS-specific observation**. Branch `codex/mix-s-ple-q8`, candidate `dd9fa0287`, control uses `680b1c9dc`'s q4_router.cu with the same fresh build, HIP merge fix and other objects. No deployment. Hardware at stock settings, gfx1101 display, 15360 MiB cap, 10240/10240 experts in VRAM. All runs reported zero swap deltas, 8 GiB swap configured but unused. Post-init VRAM 13626–13642 MiB (peak not measured). [Individual runs](bench-results/2026-12-13-mix-s-ple-q8/paired.csv) and [file hashes](bench-results/2026-12-13-mix-s-ple-q8/models.sha256).

- Removed four HIP shared-memory top-k loops in favor of register-held winners, a Wave32 max then minimum tied ID, and parallel output stores. CUDA branch retained. Shared QSA merge fix ensures U=8 in both HIP compilation passes. CMake now builds the actual MIX executable. The old prebuilt objects produced different results and were excluded from this comparison.
- AB/BA/AB, fresh process, graph 1, int8 KV, MTP PTQ e45bb952 spec 3, no LoRA. Each 29-token prompt generated 256 tokens. Median JA decode 91.09 [90.50–91.22] → 91.51 [91.39–91.57] tok/s (+0.46%), code 149.66 [149.55–149.68] → 150.15 [149.92–150.33] (+0.33%). Median prompt 50.2 → 50.6 and 50.1 → 50.4 tok/s. Generated text and all 248320 first-step logits identical per prompt, paired KLD 0. Full CI 10/10 and q4_router_wave_test passed.
- 32,512-token JA, 224 generated, auto chunk 1536, AB/BA. Needle 3/3 in each run. Paired first-step KLD 0.049030 and 0.036319 exceed 0.006. Control vs control 0.044293, candidate vs candidate 0.019196. The same WMMA prefill router on both sides still produced KLD 0.030404 (one pair, both Needle 3/3). Root cause undetermined. No long-context speed claim or sustained stability pass.

Build as in NEXT_ACTION. Reproduce the control by compiling the original router with the same Ninja flags and placing its object before libq4lite_gpu.a on the link line. Compare the raw float32 logits using KL(softmax(control) || softmax(candidate)). Run with arm set to mix-base or strata-mix and prompt set to JA, CODE or NEEDLE.

```bash
unset STRATA_DRIVE_TEMP
export HIP_VISIBLE_DEVICES=0 STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_Q4_ROUTER_N=1 LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib
p=$HOME/models/qwen4-mix-s/Qwen4-35B-A3B
arm=strata-mix
prompt=JA
build-mix-router/$arm --mix "$p-mix-s.mix" --ple "$p-PLE-Q8_0.gguf" --mtp "$p-MTP-ptq-e45bb9529f2e.strata" --spec 3 --kv int8 --max-ctx 32768 --graph 1 --ids-file /tmp/mix-$prompt.txt --max-tokens 256 --dump-logits /tmp/$arm-$prompt.bin
```

JA IDs: `248045,846,198,30576,18602,48213,210812,153178,247555,160026,19054,97990,96724,28452,96044,149657,247359,15685,161736,247206,172808,1710,248046,198,248045,74455,198,248068,248069`

CODE IDs: `248045,846,198,7734,264,12654,436,34810,6297,523,440,615,321,2113,5245,11,913,31144,321,4821,6813,13,248046,198,248045,74455,198,248068,248069`

NEEDLE uses the Japanese fixture from tools/BENCH-LONGCTX-RX7800XT-LINUX.sh lines 614–674, Qwen4 special token parsing enabled, assistant prefix extended by `<think></think>`, target_tokens=32512. Set `--prefill-chunk auto --max-tokens 224`. For the separate WMMA pair set `STRATA_MIX_PF_WMMA_ROUTER=1` on both arms.

## 2026-12-13 [Linux-ROCm10.2-display] Priority 1–3: 32K Determinism Fix + Model/Quant-Agnostic MTP/Prefill Optimizations

**PASS / ADOPTED (on `codex/mix-s-ple-q8`)**. Stock RX 7800 XT (`auto` power profile, `linux-display`, `15360 MiB` cap), `Qwen4-35B-A3B-mix-s.mix` + `PLE-Q8_0` + `MTP-ptq-e45bb9529f2e`, `--spec 3 --kv int8 --max-ctx 32768 --graph 1`, no LoRA, `0-SSD PASS` (`pswpin_delta=0, pswpout_delta=0`), `q4_router_wave_test` PASS, `ci_hardware_free_all.py --quick` 8/8 PASS.

1. **Priority 1 — 32K Long-Prompt Determinism Root-Cause & Fix (`mix_mad1_prefill_dequant.cuh`)**:
   - Bisected non-determinism to Layer 0 `l0_qkv` (`hipBLASLt` GEMM): `STRATA_MIX_PF_HIPBLASLT_AUTOTUNE` defaulted ON, running a live timing race across 16 Tensile algorithms on every fresh launch and picking different kernels (different reduction orders) run-to-run, causing 32K self-comparison `KLD = 0.044293`.
   - Made `STRATA_MIX_PF_HIPBLASLT_AUTOTUNE` opt-in (default OFF, deterministic `heur[0]`). **32,512-token NEEDLE self-comparison is now 100% byte-identical (`max_abs_diff = 0.0`, `KLD = 0.000000`)** across all 248,320 logits (`0-SSD PASS`).
2. **Latent Double-Sigmoid Fix in `mix_router_topk_sg_kernel` (`mix_mad1_prefill_wmma.cuh`)**:
   - `mix_router_topk_sg_kernel` wrote `sigmoid(dot(sgw, x))` to `sg_out`, which `mix_pf_moe_combine_hc_inject_f32` then passed through `sigmoid` a second time (matching `q4_router.cu`'s raw logit contract). Fixed to write raw `sg_acc`, cutting batched short-prompt KLD by ~3,000× (`0.226342 → 0.000072` JA, `0.730063 → 0.000260` Code).
3. **Model- & Quant-Agnostic Decode Fusions (`mix_mad1_batch.cuh`, `mix_mtp_drafter.hpp`)**:
   - Added single-pass `mix_bf16_gemv_batch_kernel<8/12/16>` for batched MTP `fc_hid` (reads `fc_hid` once instead of `n` times), fused `mix_bf16_gemv_quad_batch_f32` (`wq+wk+wv+w_ix`) & `mix_bf16_gemv_triple_batch_f32` (`sh_g+sh_u+sh_gate`) (`-20` launches/verify round), and replaced blocking `hipStreamSynchronize` on `want_next=false` with lightweight `hipEvent_t ev_emb_h2d`.
   - **JA Decode (3-run median)**: `91.09` (base) / `91.51` (router) → **`92.73 tok/s`** (`+1.80%` vs base / `+1.33%` vs router, `KLD = 0.000000`).
   - **Code Decode (3-run median)**: `149.66` (base) / `150.15` (router) → **`152.08 tok/s`** (`+1.62%` vs base / `+1.29%` vs router, `KLD = 0.000000`).
4. **Priority 2 & 3 Opt-In Model/Quant-Agnostic Prefill Accelerators (`mix_main.cpp`)**:
   - Cached `hipblasHandle_t pf_blas` on `MixRuntime` (eliminates per-call `hipblasCreate/Destroy`), enabled universal `use_pf_fuse` outside `enable_spec`.
   - **`STRATA_MIX_SHORT_BATCH_PF=1` (opt-in, preserves 100% MTP KV history via `on_chunk_h` callback)**: 29-tok prompt prefill **`51.0 → 138.0–185.0 tok/s` (`2.7×–3.6×` faster TTFT)**, `JA KLD = 0.000072` (Gold), `Code KLD = 0.000260` (Gold), `top1` exact.
   - **`STRATA_MIX_PF_FP32_ROUTER=1` (opt-in)**: FP32 `hipblasSgemm` prefill router (`2,056 → 2,140 tok/s` at 32K, `+4.1%`, `16K = 2,209 tok/s`, `self_exact = True`).
   - **`STRATA_QSA_PREFILL_FUSE_GFX11=1` (opt-in)**: RDNA 3 WMMA QSA prompt attention (`16K = 2,854.9 tok/s`, `32K = 2,587.7–2,823.9 tok/s`, `+26%–37%`, `self_exact = True`).

## 2026-12-13 [Linux-ROCm10.2-display] Model/Quant-Agnostic Router+Dedup Fusion, Dual-Stream HIP-Graph Overlap & Auto Prefill Ubatch

**PASS / ADOPTED (on `rx7800xt-opt`)**. Stock RX 7800 XT (`auto` power profile, `linux-display`, `15360 MiB` cap), `Qwen4-35B-A3B-mix-s.mix` + `PLE-Q8_0` + `MTP-ptq-e45bb9529f2e`, `--spec 3 --kv int8 --graph 1`, no LoRA, `0-SSD PASS` (`pswpin_delta=0, pswpout_delta=0`), `q4_router_wave_test` PASS, `ci_hardware_free_all.py --quick` 8/8 PASS.

1. **Fused `k_router_n<NT>` + `Mix1DedupPlan` (`engine/src/q4lite/q4_router.cu`, `q4_router.hpp`, `mix_mad1_dedup_mtp.cuh`, `mix_main.cpp`)**:
   - Built `Mix1DedupPlan` in-place inside `k_router_n`'s `is_last` block directly from register-held `wave_topk` winners via LDS, eliminating 5,360 launches of `moe_dedup_plan_kernel` (`-40.31 ms` in `rocprofv3`) with zero change to FMA order (`KLD = 0.000000`).
2. **Fused PLE `key + value` Projection (`engine/src/mix/mix_main.cpp`)**:
   - Merged `L.ple.key` and `L.ple.value` into a single `mix_bf16_gemv_quad_batch_f32` call reading `d_ple_emb` once (`-15` launches/verify round, `KLD = 0.000000`).
3. **Dual-Stream HIP-Graph Overlap (`engine/src/mix/mix_main.cpp`)**:
   - Overlapped independent projections & commits on `stream2` inside the captured HIP Graph (`ev_fork`/`ev_join`, 100% disjoint buffers, `KLD = 0.000000`):
     - PLE `hc_norm(d_h, norm_query)` on `stream2` || `ple key+val` + `norm_key` on `stream`.
     - GDN `mix_gdn_ab_gates_batch_f32` on `stream2` || `fwht128` + `qkv+z` + `gdn_conv_l2_multi` on `stream` (30 layers).
     - QSA `ix_qk` on `stream2` || `fwht128` + `q+k+v` on `stream` (10 layers).
     - Balanced 2-stream commit: `ple_hist_commit` + 10 QSA commits + 12 GDN commits on `stream2` || 18 GDN commits on `stream` (when `STRATA_Q4_GDN_COMMIT_STATE_ONLY != 0`).
4. **Default Dynamic Safe-Cap Prefill Ubatch (`engine/src/mix/mix_main.cpp`)**:
   - Changed default `prefill_chunk` from `128` (`1,064.0 tok/s` at 16K) to `-1` (dynamic ubatch clamped to `STRATA_HIP_SAFE_CAP_MIB - 512 MiB` headroom): **out-of-the-box 16K prefill `1,064.0 → 2,105.0–2,118.7 tok/s` (`+97.8%–99.1%`)**, **32K Needle `2,017.5 tok/s` (`85.89 tok/s` post-32K decode, `self-exact KLD = 0.000000`, Needle `3/3` PASS: `AMBER-7419` / `Morimoto` / `418.75`, `0-SSD PASS`)**.
5. **Real-HW 3-Run Median Decode Results (stock `auto`, exact output parity `KLD = 0.000000`)**:
   - **JA Decode (`29+256`)**: `91.09` (base) / `92.73` (prior sprint) → **`94.69 tok/s`** (`94.81 / 94.69 / 94.62`, **`+3.95%` vs base**, **`+2.11%` vs prior sprint**).
   - **Code Decode (`29+256`)**: `149.66` (base) / `152.08` (prior sprint) → **`155.15 tok/s`** (`155.40 / 155.15 / 155.01`, **`+3.67%` vs base**, **`+2.02%` vs prior sprint**).
6. **Tested & Rejected (Do Not Adopt Default-ON)**:
   - `STRATA_MIX_MOE_DEDUP_VGPR128=1`: JA `93.06 → 78.96 tok/s` (`-15.2%`), Code `152.37 → 132.17 tok/s` (`-13.3%`). Keep opt-in/OFF.
   - `hipBLASLt` direct `HIP_R_32F` output: 16K prefill `2,126 → 1,123 tok/s` (`-47%`, no fast Tensile HSS heuristic on ROCm 10.2). Reverted.
   - `k_router_n` 64-thread (`129` blocks): `+48.58 ms` (`4×` atomic contention + 2-pass serial `wave_topk`). Kept `256`-thread (`33` blocks) + fused `dedup_plan`.
   - `mix_hc_up_mix` 1-col/block (`2048` blocks) & `mix_hc_down_inject` 2-wave (`64` threads): `+9.05 ms` / `+10.02 ms` regression. Reverted.
   - `STRATA_GDN_ROLLING_COMMIT=1` & `STRATA_GDN_FUSE_HISTORY=1`: neutral (`92.95–93.00` JA / `152.33–152.92` Code). Kept opt-in.

## 2026-12-13 (Sprint 2) [Linux-ROCm10.2-display] Zero-`ds_bpermute` MAD1 Unpack, Reduced-VGPR MoE/BM64, GPU Bit-Bucket Compaction & Fast Prefill Defaults

**PASS / ADOPTED (on `rx7800xt-opt`)**. Stock RX 7800 XT (`auto` power profile, `linux-display`, `15360 MiB` cap), `Qwen4-35B-A3B-mix-s.mix` + `PLE-Q8_0` + `MTP-ptq-e45bb9529f2e`, `--spec 3 --kv int8 --graph 1`, no LoRA, `0-SSD PASS` (`pswpin_delta=0, pswpout_delta=0`), `q4_router_wave_test` PASS, `ci_hardware_free_all.py --quick` 8/8 PASS.

1. **Merged `origin/dot/correctness-pass` (`dd9714ce1`) & `origin/dot/inference-review` (`b32797a4e`)**:
   - PLE lifecycle wait fix, PLE spec-mismatch prefetch reuse, QSA Wave32 butterfly deduplication & MALL lane-cell fix, framed prompt allocation.
2. **Zero-`ds_bpermute` Direct MAD1 Unpack (`engine/src/kernels/cuda/mix_mad1_gfx1101.cu`, `mix_mad1_prefill_wmma.cuh`)**:
   - Replaced `2× __shfl` (`ds_bpermute`) per row in decode `load_raw_word<3>` / `<5>` with direct in-bounds 16-bit (`B=3`) and 32-bit (`B=5`) loads; retained `load_raw_word_prefill` for prefill LDS dequant so prefill avoids unaligned L0/LDS contention. 100% bit-exact (`KLD = 0.000000`).
3. **Reduced-VGPR `moe_dedup` (`engine/src/kernels/cuda/mix_mad1_dedup_mtp.cuh`)**:
   - Split `cnt == 2` from `CHUNK_ROWS=16` (`32` acc VGPRs) to `2×8` (`16` acc VGPRs) and raised `__launch_bounds__` occupancy hints (`(128, 4)` / `(NUM_WAVES*32, 4)`), cutting `moe_dedup_gate_up` `359.9 → 338.2 ms` (`-21.7 ms`) and `moe_dedup_down` `252.3 → 227.8 ms` (`-24.5 ms`) with 100% bit-exact parity.
4. **Prefill Breakthroughs (`mix_mad1_bm64_split.cuh`, `qsa_prompt_attn_wmma.cuh`, `mix_main.cpp`)**:
   - Enabled `STRATA_QSA_PREFILL_FUSE_GFX11=1`, `STRATA_MIX_PF_WMMA_ROUTER=1`, and `STRATA_MIX_PF_HC_FUSE=1` by default (still opt-out via `=0`).
   - Added GPU bit-bucket compaction (`mix_bucket_prefill_tasks_kernel`) and sequential `mix_h16` register reuse (`#pragma unroll 1`) in `mix_mad1_bm64_split.cuh` to eliminate 2/3 wasted `tasks[]`/`table[]` VRAM reads and lower live VGPR pressure.
5. **Real-HW Verified Results (`rx7800xt-opt`, stock `auto`, `0-SSD PASS`)**:
   - **JA Decode (`29+256`, `--spec 3`, 3-run median, bit-exact)**: `91.09` → `94.69` → **`96.88 tok/s`** (`96.99 / 96.88 / 96.82`, **`+6.36%` vs base**); **`--spec 2` = `103.92 tok/s`** (`+14.1%`).
   - **Code Decode (`29+256`, `--spec 3`, 3-run median, bit-exact)**: `149.66` → `155.15` → **`158.87 tok/s`** (`159.12 / 158.87 / 158.59`, peak `160.03`, **`+6.15%` vs base**).
   - **16K Prefill (default auto)**: `1,064.0` → `2,115` → **`2,878.6–2,881.3 tok/s`** (**`+171%` vs 1,064**, **`+36.2%` vs 2,115**), `0-SSD PASS`.
   - **32K Needle (`32,512` tok)**: **`2,672.3 tok/s`** prefill (**`+32.5%` vs 2,017.5**), **`90.17 tok/s`** post-32K decode (**`+5.0%` vs 85.89**), **Needle `3/3` PASS** (`AMBER-7419` / `Morimoto` / `418.75`), `0-SSD PASS`.
6. **Tested & Rejected (Do Not Adopt Default-ON)**:
   - `STRATA_MIX_SHORT_BATCH_PF=1` default ON: faster 29-tok TTFT (`566 → 211 ms`), but lowered JA MTP accept `30.1% → 24.5%` (`94.7 → 84.8 tok/s`). Kept opt-in/OFF.
   - `STRATA_MIX_ROCBLAS_F32=1` (`hipblasGemmEx` `F16×F16→F32`): 16K prefill `2,881 → 1,304.7 tok/s` (`-54.7%`). Removed.
   - `STRATA_MIX_STREAM32` (FP16 `x_rot` in LDS): overflowed because `fwht128` is unnormalized (`×128`). Reverted.
   - `STRATA_MIX_LDSACC` (wave reduction + LDS RMW inside `blk_k` loop): `53.62 tok/s` (`-43%`) due to 16× more wave reductions + LDS RMW stalls. Reverted.
   - `router_fused_bf16` in `mix_main.cpp`: `k_router_n` is atomic/sync-latency-bound rather than weight-BW-bound, and `fmaf` order perturbed Code top-8 tie-break (`158.9 → 154.7`). Kept `k_router_bf16_n` `uint4`-vectorized + dedup-plan-fused in `q4_router.cu` for future use, kept bit-exact `router_fused` in `mix_main.cpp`.
   - **Desktop App Crash Investigation**: Checked `~/.local/share/strata/logs/desktop-crash-20261211-*.log` — **not a VRAM OOM** (inference engine stayed alive and fell back to browser mode; Tauri/WebKitGTK window child exited with code `1` under `XDG_SESSION_TYPE=wayland` + `GDK_BACKEND=x11` regardless of `WEBKIT_DISABLE_DMABUF_RENDERER=0/1`).

## 2026-12-13 (Sprint 3) [Linux-ROCm10.2-display] Heretic `GSQ-RCO-IQ3_XXS` + `PLE-Q8_0` on `strata` (`q4_lite`) — Beats Win11 16K Prefill & 32K JA Decode

**PASS / ADOPTED (on `rx7800xt-opt`)**. Stock RX 7800 XT (`auto` power profile, `linux-display`, `15360 MiB` cap), `Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS` (`14.47 GiB` `00001` packed via `qwen4_split_gguf.py` + `iq_pack.py --compat-bf16`) + existing `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`--ple-io direct`, `97K rows/s` O_DIRECT) + `mtp-rt-q4` (`Q4_0/Q4_0`) + `draft_vocab_ja_code_95k.bin` (`95,324` byte-decoded JA+Code tokens), `--spec 3 --kv int8 --resident-experts`, `0-SSD PASS` (`pswpin_delta=0, pswpout_delta=0`), `ci_hardware_free_all.py --quick` 8/8 PASS.

1. **1-Wave Register-Only `router_top10_w32_256_kernel` (`engine/src/kernels/cuda/router_top10.cu`)**:
   - Eliminates LDS `s_ex`, barriers, and 7 idle waves for `n_expert <= 256` on Wave32 (`gfx1101`), 100% bit-exact.
2. **Default-ON Batched 256-Expert Router on `gfx1101` (`engine/src/core/verify_helpers.inl`)**:
   - Enabled `STRATA_NATIVE_ROUTER_256` by default on non-gfx906 HIP (opt-out via `=0`), cutting `router` GPU time `41.32 → 7.14 ms` (`5.0×` faster) and verify window `13.91 → 12.48 ms/round` (`-1.43 ms/round`).
3. **Byte-Decoded JA+Code Draft Vocab (`draft_vocab_ja_code_95k.bin`) & `--ple-io direct`**:
   - `--ple-io direct` eliminated 35 GiB page-cache thrashing (`PLE-Q8_0` 20.3 GiB + `trunk40` 14.5 GiB on 32 GB RAM), cutting startup 2.6× and `host` stall `1.70 → 0.04 ms/round`.
   - `draft_vocab_ja_code_95k.bin` (`95,324` tokens: BPE `0..35999` + all `59,004` byte-decoded JA/CJK + specials) cut MTP drafting `2.79 → 1.72 ms/round` (`65K` `bpe64k` cut to `1.52 ms/round` for Code `156.20 tok/s`) with 100% bit-exact target output.
4. **`terminal/tools/mtp_rt.py` Enhancement**:
   - Added automatic `blk.<N>` selection via `nextn.eh_proj.weight` + generic GGML dequantization (`Q4_K` etc.) for extracting in-file `blk.40` MTP layers from 41-block GGUFs.
5. **Real-HW Verified Results (`Heretic GSQ-RCO-IQ3_XXS + PLE-Q8_0`, stock `auto`, `0-SSD PASS`)**:
   - **16K Prefill (`--prefill 16384`, `STRATA_MTP_ROOM_MIN=4096`)**: **`4,278.3 tok/s`** chunk (`3,829.3 ms`, total `4,046.9 tok/s`, **BEATS Win11 all-time 16K Prefill record `4,152 tok/s`!**).
   - **32K Needle (`32,511` tok, `--prefill 16384`, `STRATA_MTP_ROOM_MIN=4096`)**: **`4,211.6 tok/s`** prefill chunk (`4,096.3` total), **`150.97 tok/s`** post-32K JA decode (`2.93 tok/round`, `78.0%` accept — **BEATS Win11 32K JA `126.42 tok/s` by `+19.4%`!**), **Needle `3/3` PASS** (`AMBER-7419` / `Morimoto` / `418.75`), `0-SSD PASS`.
   - **Short JA (`29+256`, `--spec 3`)**: `92.75` (base) → **`113.13 tok/s`** (**`+21.9%`**, beats `PR20` `112.14 tok/s` on same prompt).
   - **Short Code (`29+256`, `--spec 3`)**: `131.60` (base) → **`154.77 tok/s`** (`95K` vocab) / **`156.20 tok/s`** (`64K` vocab, **`+18.7%`**, beats `PR20` `146.22 tok/s` by `+6.8%`).
6. **Tested & Rejected (Do Not Adopt Default-ON)**:
   - `STRATA_GR_FUSED=1` (`rdna_gr_fused` spinlock barrier): regressed Code `132.24 → 123.65 tok/s` (`wait 13.91 → 14.61 ms`). Keep OFF.
   - `--mtp-q4 all` / `head` on ROCm 10.2: regressed Code `132.24 → 55.59 / 109.88 tok/s`. Keep OFF.
   - `STRATA_HC_Q8=1`: lowered Code MTP accept `76.5% → 62.3%` (`154.06 → 137.93 tok/s`). Keep `STRATA_HC_Q8=0`.
   - `rdna_gr` 3-blocks/CU VGPR streaming: `+0.06 ms/round` neutral/slight regression (lost weight-load/LDS-stage overlap). Reverted.
   - `mtp-heretic` (`Q4_K/Q4_K` experts extracted from `blk.40`): same JA accept (`35.0%` vs `34.2%`) but slower than `mtp-rt-q4` (`Q4_0/Q4_0`, `126.53` vs `132.24 tok/s` Code). Keep `mtp-rt-q4`.

## 2026-12-14 — shared runtime candidates (remote CPU-only, target GPU UNMEASURED)

Base `2f8db4d6daf122081f3c899a44675c966a177fb3`; candidate commits `30266df5` and `ce9c81b6`. This is **not** an RX 7800 XT / Ryzen 9700X inference measurement. Remote x86-64 VM reports AMD EPYC 9V74, five visible vCPUs, GCC 14.2.0; no target model or GPU used.

- Dispatch hash omitted `n_out`: 256 otherwise identical keys had one distinct hash in the original CPU test. Corrected full-field hash and equality; optional 128-entry thread-local cache references stable atomic map counters. Local tests 4/4 pass (concurrent updates, rehash, scope, disabled and opt-in modes); exact Git blob verification. Live reports under the optional fast path are per-counter snapshots; final reports after producer join are exact.
- Synthetic single-thread test (5M calls, 32 output shapes, `g++ -O3 -std=c++17 -pthread`, 5 alternating groups; ns/call median [min,max]): original 63.21 [60.69,95.19]; corrected hash with fast cache OFF 10.18 [9.79,11.45]; corrected hash with fast cache ON 11.47 [10.58,11.73]. Four-thread, 500K calls/thread, 3 alternating pairs: disjoint 32-shape sets OFF 31.90 [30.26,46.92], ON 23.07 [22.74,23.38]; shared 32-shape sets OFF 35.14 [34.78,44.93], ON 28.22 [26.51,29.80]. Synthetic host timings only; keep `STRATA_DISPATCH_FAST_COUNT` default OFF because single-thread performance regressed. No claimed tok/s or percentage improvement in inference.
- Reproducer for single-thread measurement: include `strata/core/dispatch_stats.hpp`, call `Stats::get()` before timing, then loop `i=0..4999999` calling `kernel(kDense,1,7,2048,4096+(i%32)*64,1)`; use steady_clock elapsed nanoseconds divided by 5M, set `STRATA_DISPATCH_STATS=1`, compile against the base and candidate headers, alternate execution order. For four threads use 500K iterations each and add `j*4096` to n_out for disjoint sets, measuring from thread creation through join.
- H2D geometric staging growth (1.5x capped) mock deferred DMA fixture: exact allocation 17 successful allocations versus 3 for 17 ascending 64-byte-spaced requests (1024..2048 bytes); bytes match at every handoff. 52 MiB total staging cap and OOM fallback tested. Existing injected fence/copy failure cases pass. Local optimized and ASan/UBSan builds passed using a minimal `BlobPart` declaration matching the repository header; real SDK/full checkout unavailable. This is allocation-count evidence, not GPU transfer throughput. Default OFF.
- Target adoption: UNMEASURED for both. See NEXT_ACTION for hardware checks and cross-model/quantization acceptance. No model weights, quantization layouts, quality gates or production default feature flags changed; the hash correction itself is active in the candidate binary.

Follow-up: dispatch `ncols` widened from 16 to 32 bits; the new regression test first reproduced the old alias (columns 1, 65,537, and 131,073 reported as one key), then passed in both modes. Five focused dispatch tests now pass. The timing numbers above are for the preceding hash/cache commit, not the widened-key revision; rerun on target before adoption.

### Shared runtime follow-up — 2026-12-14 (remote CPU/mock only)

Same PR #32. `4ca06031` fixes the preceding AGENTS.md regression (6672 bytes exceeded the 6000-byte limit and caused seven dependent Python test failures); the policy remains concise at 5934 bytes. That revision's Hardware-Free CI Tests and RX 7800 XT Hardware-Free Invariants CI both succeeded. These results do not imply later revisions passed.

- `3e07d332`: production PinnedRing pending state is cleared only after a successful fence; unrecorded-event failures recover with a device fence on the owning device, not a possibly destroyed stream. Release retains unfenced resources for retry; persistent failures at destruction may leak rather than permit DMA use-after-free. Owner-device restoration is attempted. Existing direct/pageable fallback behavior is unchanged. New optional ready-slot selection `STRATA_PINNED_RING_READY_SLOT=1` reuses an already allocated, adequate, completed slot (up to four event queries); default OFF. Deferred-DMA mock: one independent-stream case avoided one blocking event wait (1 -> 0) and another variable-size case avoided one additional allocation (1 -> 0), with exact bytes in both arms. Original fixture reproduced unsafe slot reuse after failed fences; intermediate implementation reproduced stale stream use under ASan and stale NotReady status; final optimized and ASan/UBSan builds passed. Actual GPU driver behavior, event polling cost and full inference performance UNMEASURED.
- `4125ae89`: exact token-prefix matching in conversation coverage, checkpoint lookup and retained K/V reuse, with same-width memcmp blocks and mixed signed 32/64-bit block reduction. No token truncation, approximate hashes, image/steering identity changes, cache eviction policy changes or model-specific branches. Independent helper tests passed optimized and ASan/UBSan builds, including 32K/192K, early/middle/late edits, identical low bits but different high bits, unaligned slices, empty ranges and generic vector fallback. Integration call sites and existing conversation-cache test extended; full checkout integration not run locally.
- Remote EPYC 9V74 GCC 14.2.0 single-thread scalar-reference longest-prefix microbench (`-O3 -march=native`, median of 3 alternating groups, equal prefixes, ns/call): 32K int32/int32 10622.57 -> 2348.50 (4.52x), int32/int64 9837.26 -> 3503.24 (2.81x); 192K int32/int32 61545.08 -> 18831.79 (3.27x), int32/int64 59213.98 -> 25077.58 (2.36x). First-token mismatches in the 32K case 1.62 -> 2.33 ns and 1.88 -> 1.97 ns respectively; small overhead, not a universal speedup. Reproducer: fill vector<int32_t> a with int32_t(i*7919), copy to equal vector<int32_t> or vector<int64_t>; compare scalar first-mismatch loop against token_prefix_length(a.data(), b.data(), n) with noinline wrappers and memory compiler barrier per call; repeat max(200,200000000/n), or 10M for mismatch before 8; alternate orders and divide steady-clock elapsed ns by repetitions. This measures the new length helper against a scalar loop, NOT same-width std::equal or full conversation restoration. Vector overloads added later delegate directly. Target-host measurements and model-independent end-to-end gains UNMEASURED.

### Shared H2D follow-up — 2026-12-14 (CPU deferred-DMA mock; target GPU UNMEASURED)

- `c78d8ce`: direct pinned submissions already publish the copy-stream completion to the legacy stream. Reuse the publication only while `legacy_published && !must_drain`; remove one event-record and one stream-wait enqueue per isolated already-published final handoff (forward event/wait pairs 2 -> 1). The final legacy fence stays mandatory. Mixed subsequent transfers, device restoration and failed drain/retry behavior preserved. No new flag; existing async path remains opt-in.
- `5ec12418`: opt-in `STRATA_UNIVERSAL_H2D_PACK=1` combines whole adjacent staged pieces into available space in the current pinned slot before DMA. No added staging capacity; never merge across gaps, overlapping destinations or out-of-order writes; direct borrowed-pinned path remains unchanged. Deferred-DMA fixture with nine nonempty pieces, an empty piece, gap, overlap, capacity boundary and out-of-order write: copy submissions 9 -> 5 (44.4% fewer); including tail clear 10 -> 6 (40% fewer), no new allocations, exact destination bytes including untouched gaps and tail, successful retry after a later DMA fails. Caller source overwritten before the fence to check staging ownership. Default OFF; only exercise where multipart staging is actually reached.
- Verification: for each change, new assertion failed against the preceding production inl (exit 134); full local fixture then passed at GCC 14.2 `-O2` and `-O1 -fsanitize=address,undefined` with leak detection (exit 0). Original inl/test blob SHAs and uploaded candidate blob SHAs matched local files. Used minimal `BlobPart` header matching production declaration, no HIP SDK or full repository checkout; no target hardware, throughput, power or latency claim. Re-run full CI, HIP build and independently controlled target A/B per NEXT_ACTION; preserve KLD <= 0.006, Needle 3/3, stability and zero unintended spill.

### H2D packing capacity follow-up (`92949de0`, remote mock; target GPU UNMEASURED)

When the ring already needs an allocation, opt-in packing now estimates the longest adjacent destination run, bounded to 256 KiB per slot for the additional packing preference. The required individual-piece and optional geometric growth sizes may be larger, within the existing 52 MiB cap. No pack-only growth of a usable ring. OOM retries the original exact required size. The earlier no-extra-capacity observation referred to the previous implementation with preallocated slack.

- Deferred-DMA fixture, eight adjacent 32-byte pieces with noncontiguous source addresses, fresh buffer, exact-growth mode: packing OFF 8 copies; ON 1 copy (87.5% fewer), one successful allocation in both cases; requested pinned bytes 191 vs 575. Injected OOM on the preferred capacity: one failed allocation, one successful exact allocation, 4 copies, exact bytes. Warm 64-byte slots: 4 copies and no reallocation. Large run of 128 contiguous 4096-byte pieces: 2 copies and at most 524351 pinned bytes (2 x 256 KiB + alignment slack), exact bytes. No change to direct pinned borrowing, default OFF, or final synchronization.
- RED: preceding actual inl fails the added OOM fallback assertion (exit 134). GREEN: full existing and new deferred-DMA fixture passes GCC 14 `-O2 -Wall -Wextra -Werror` and ASan/UBSan with leak detection. Local production inl and fixture blob SHAs matched the uploaded version; minimal header matches production BlobPart. Full checkout and real HIP/SSD unavailable; no tok/s or target latency claim. Measure cold/warm transfer traces, pinned RSS, KLD/Needle, zero unintended spill and throughput before adoption.

### PLE direct submission follow-up — 2026-12-14 (`ff9ac384`, local pump mock; target NVMe/GPU UNMEASURED)

Linux `DirectFile` can submit up to 128 native AIO requests at once; `PleReader::Impl::pump` previously limited each submission to 32. New `STRATA_PLE_WIDE_SUBMIT=1`, read at DirectFile open, allows up to 128 without changing queue depth or aligned slab capacity. Default 32. Refill remains immediate, bounded by available slots and queued jobs; keepalive is separate. No change to row formats, cache policy, page pairing, SSD placement or GPU execution.

- Local focused harness compiled the actual `pump()` method excerpt (original and candidate FNV-1a fingerprints `a8003a8f` / `778722c1`, matching fetched source), with mock DirectFile and surrounding slot/job state. Depth 256, 4109 queued 4 KiB reads, completion groups of 64: 129 -> 63 submit_batch calls (51.2% fewer). Old implementation failed the wide-mode expectation (exit 134); candidate passed optimized `-O2 -Wall -Wextra -Werror` and ASan/UBSan with leak detection. Slot conservation and partial-submit cancellation tested, as was separation of keepalive submissions. This is a submission-count test, not a full PleReader build or SSD timing.
- Expanded the existing production PleReader/DirectFile mock integration fixture in place (both caller/worker modes, normal/delayed/out-of-order completion, partial submission/read failures, byte-exact Swift Q8_0 rows). Not executed locally; full CI required. Wider batches may increase individual submission latency and fallback pool burst size. Record real target A/B per NEXT_ACTION; keep the flag OFF until validated. No actual tok/s gain claimed.

### Window PLE and graph execution follow-up — 2026-12-14 (host verified; RX 7800 XT UNMEASURED)

- `e83ed0dd`: grouped prefetch of missing exact token keys, one ticket for a bounded window, wired into solo/pipelined/batch verifier staging under `STRATA_PLE_BATCH_PREFETCH=1` (default off). Same 16 slots and raw buffer capacity; duplicate/reordered/subset hits preserved; full/oversized requests fall back to existing behavior. The local production slot helper with deferred mock reads passed O2 warnings-as-errors and ASan/UBSan across 90/136/170/320-byte row widths, mixed individual/group tickets, reverse collection, capacity overflow and failed-group retirement. Individual issuance arm failed grouped count assertion (exit 134). The real PleReader planner plus mocked DirectFile, in the existing ple_submit_batch_test, verifies four distinct token keys on one page require 4 versus 1 reads with byte-exact raw output; GitHub Actions 49261716096 passed all 52 host tests including that fixture. Extended actual PleTable selftest too, not independently run on target.
- `3a158106`: lazy per-Verifier HostGraphLaunchWorker reuses one host thread when both `STRATA_VERIFY_ASYNC_LAUNCH=1` and `STRATA_VERIFY_REUSE_LAUNCH_THREAD=1`. Existing inline and dedicated worker paths retained. Busy reuse worker falls back rather than waiting behind a graph that needs CPU service. Local exact-header mock verified 64 windows: 64 versus 1 worker thread, blocked launch, busy fallback, device/launch errors, abandonment release before join, reuse after error; O2 and ASan/UBSan passed. Remote EPYC 9V74 (5 visible vCPUs), GCC C++17 O3, 1000 immediate mock launch+finish operations per run, one warmup, seven alternating pairs: fresh-thread median 27.868 us/window [25.492,61.833], reused 15.778 [14.179,21.873], 43.4% less host-only synthetic overhead. Not a HIP Graph or inference benchmark. One idle thread per opted-in live verifier, no GPU allocations.
- `3694be2d`: optional `STRATA_PLE_BATCH_OVERLAP=1` in run_slot_rows only, Direct PLE and stage owns layers 0 and 1, device-plan bypass excluded. Stage keys/issue reads before launch; collect during GPU layer 0 (after publishing its plan for host-serviced variant), then fence and publish existing doorbell. Failure releases graph waits and returns false; storage wait charged to host rather than CPU expert pool. Existing immediate/deferred batch launch and mmap unaffected. Local scheduling helper tests all 32 eligibility combinations and gather/fence/doorbell order, exactly-once collection and failed-gather abort; O2/ASan/UBSan passed. Eager-order control fails expected trace. Actual GPU timing, kernel behavior, split-engine overlap and target model reachability not established; flags remain off. Run isolated A/B before combining, with existing KLD, needle, no-unintended-spill and tail-latency gates.

### Partial PLE and mapped-copy launch follow-up — 2026-12-14 (host verified; target UNMEASURED)

- `74e58204`: `STRATA_PLE_PARTIAL_PREFETCH=1` (default off) extends a partially matched speculative window with one missing-key ticket before collecting existing tickets, only if all unique missing keys fit in the 16-slot store. No extra raw-buffer capacity. No-hit/full-store fallback unchanged; sticky reader errors still fail collection, and every issued group is retired. Exact source-header local deferred-reader test RED exit 134 (baseline serial matching), GREEN O2 warnings-as-errors and ASan/UBSan across 90/136/170/320 byte row widths; two tickets outstanding before any collect, duplicate/reordered bytes correct, capacity/no-hit/error cases covered. Existing real PleReader mocked-DirectFile CI fixture extended to check expected 2 vs 4 outstanding pages and 80 vs 64 requested rows in a clustered partial-hit case; latest CI result not yet established when recorded.
- `3fe9c3af`: `STRATA_MTP_MULTI_COPY_PACK_GRID=1` (default off; global multi-copy override preserved). Build exclusive CTA prefix ranges using actual scalar/vector units; omit zero-length descriptors, keep 32 CTA cap per copy, launch packed only when total CTA count is smaller. Existing copy arithmetic unchanged. Host exact planner tested against 2,000 randomized layouts, each word/vector covered exactly once; baseline RED exit 134, O2 warnings-as-errors and ASan/UBSan GREEN. Example 32768/64/64/64 aligned 32-bit words: 128 to 35 scheduled workgroups (72.7% fewer), identical planned data transfer. No GPU time claim. Added Linux HIP graph-capture/replay parity fixture with mixed alignment, empty descriptors, guard gaps and changed host contents; actual HIP compilation and GPU run pending.
- `9b0f819c`: merge consecutive ascending active commit-slot ranges under existing multi-copy mode, no new flag. Preserve slot order, disjointness and per-slot fallback. Exact source-header mock transfer test RED exit 134, GREEN O2 warnings-as-errors and ASan/UBSan: 16 contiguous slots, 16 descriptors to 1, 2 multi-copy launches to 1, same bytes; 3,000 randomized layouts, inactive slots untouched. Existing test extended rather than adding a separate test target. No real GPU measurements; keep existing quality and no-spill adoption gates.

### Rank-owned MoE direct combine — 2026-12-14 (host helper verified; target UNMEASURED)

- `a1c630dc`: reused the existing GPU rank list and mask, specialized the vector combine to load GPU-owned rows as rounded `0.0f + hit` and CPU-owned rows directly from mapped host output after the existing doorbell. The copied/zeroed parts slab is not touched on the direct arm. Exact source helper RED (bare hit selection loses +0 semantics, exit 134), GREEN GCC 14 C++17 O2 warnings-as-errors and ASan/UBSan with leak detection, 9,180 vector-column reductions across k=1/8/10/15/16 and 1–8 tokens; non-owner null pointer, infinities and NaN checked. These are CPU source/arithmetic checks, not GPU execution. Existing device_hits_plan_test and native_multi_parity extended; GPU graph parity not run remotely.
- Follow-up extends the same contract to host plans: expert_source_adapter.inl publishes resident and staged GPU rank entries in the same P.dst list (counts[1]); both GPU grouped calls and flagB are before the new consumer. CPU flag remains acquired; side streams rejoin before combine. Capture-time opt-in, restricted to existing fused-hit eligibility, G=1, whole stage, no batch/split, device-plan bypass, adaptive gate, peer scatter, profiling or remote. No actual target reachability or performance measured. Logical avoided materialization: 2 * n * K * N * sizeof(float) VRAM bytes per eligible layer (one write + one read, not measured DRAM traffic). E.g. n=4 K=8 N=2048 gives 512 KiB/layer; 40 eligible layers would give 20 MiB/window. Existing allocation remains for fallback. Separate wait+copy arm saves one launch; a fused wait+copy arm has the same launch count because the CPU wait is retained. Direct mapped reads may be slower depending on memory access pattern; adoption requires matched real hardware A/B and quality gates. No change to model/quantization.

### Bounded Direct PLE gather pipeline — 2026-12-14 (host helper verified; target UNMEASURED)

- Experimental `STRATA_PLE_STREAM_GATHER=1` (default OFF): existing Direct reader, collect one chunk then issue the next before CPU decode, bounded two-chunk raw storage (4096 rows each); no new thread, no extra GPU memory, no new SSD spill. Short, RAM, CP2 and diagnostic paths unchanged. Same per-row decode and output order; earlier chunks may be written before a later read fails, but caller must reject the whole failed gather. Every issued ticket is collected before normal return or decode exception. Reader allocation-exception behavior is unchanged. Caller-mode I/O need not overlap; cross-chunk page dedup/sorting can regress, so A/B required.
- Exact helper/test local GCC C++17 `-O2 -Wall -Wextra -Werror` and ASan/UBSan passed across 90/136/170/320-byte rows, 1/16/17/32/33/83-row sizes, every ticket failure and decode exception. Serial one-buffer reference RED exit 134 (chunk bound). Mock checks next ticket outstanding during decode, ordered exact bytes and no unretired tickets. Production PleReader mocked-DirectFile fixture extended for caller/worker, full CI not yet run. No full checkout or HIP SDK, no target throughput, latency, RSS or NVMe measurements. For 16K tokens at 16 rows/token and 136 bytes/row, requested raw-buffer storage is 34 MiB vs 1.0625 MiB (96.875% less; excludes output, I/O/cache buffers and allocator overhead). Gate KLD, needle, stability and zero unintended spill as usual.

### Direct PLE persistent-team decode follow-up — 2026-12-14 (host scheduling verified; target UNMEASURED)

- `STRATA_PLE_DIRECT_PARALLEL_DECODE=1` (default OFF) reuses the mmap path's existing PleGatherPool for collected Direct raw batches or streamed chunks >=2048 rows. No new thread pool, no extra raw slab, no change to row-level dequantization. Partition by the actual team with >=256 rows per worker; serial fallback for small chunks, single-worker, CP2 and diagnostics (the diagnostic counter is mutable). Independently compare with stream gather OFF before testing interaction. Parallel CPU work may contend with DirectFile/expert workers; target evidence required.
- Local exact helper/test: serial-reference RED exit 134; O2 warnings-as-errors and ASan/UBSan GREEN. Actual mock threads with team sizes 1/2/3/8 and sizes 0/255/511/512/2048/2049/8191 verify exactly-once per-row execution, disjoint ranges, result parity and single-worker fallback. Existing streamed-gather error/retirement tests still pass. No full source compile, real dequantizer benchmark, target GPU, RAM or throughput result established in this remote session. Host fixture uses synthetic row outputs; target parity and quality gates remain mandatory.

### PCIe flag completion generations — 2026-12-14 (host mock verified; target UNMEASURED)

- `STRATA_FLAG_B_COMPLETION=1` (Linux HIP only, process-lifetime setting, default OFF) tracks submitted/completed callbacks with independent monotonic host generations. Empty plans bypass a callback only after all earlier callbacks and their DMA complete; new uploads always queue a callback. Pending earlier empty callbacks also block bypass to preserve argument lifetime. Existing final drains, mapped flag ordering, and error handling remain. No new GPU work, VRAM or thread. Host state and callback-slot metadata grow modestly. The original untracked callback path remains the reference.
- Exact preceding flag_order.hpp blob 93c28f1: RED exit 134, candidate O2 warnings-as-errors and ASan/UBSan exit 0. Deferred-stream mock: four empty plans after drain require no callback vs four in baseline; pending uploads/empty callbacks, reused window flag values and rejected callback submission preserve ordering. Not a real HIP timing; actual callback overhead, contention and target performance unknown. Full CI and GPU parity pending.

### Indexed Direct PLE job ordering — 2026-12-14 (remote CPU microbenchmark; target UNMEASURED)

- `STRATA_PLE_INDEXED_JOB_ORDER=1` (read at reader open, default OFF) reuses a bounded compact offset/index scratch for 256–4096 deduplicated pages. Same ascending order, unchanged queue_page pairing, same row payload and I/O volume. No new threads/GPU storage; 4096 entries request 64 KiB on x86_64, freed at close. Other sizes take original sort. Local GCC C++17 O2 warnings-as-errors and ASan/UBSan passed, direct-sort reference failed the no-move assertion (exit 134). Tests cover ascending/reverse/shuffled offsets >32 bits, empty/small/boundary/large batches, payload ownership and reused scratch. Existing production reader mock integration extended, not executed locally.
- Local AMD EPYC 9V74, GCC O3, synthetic 72-byte Job and 16-byte index, randomized distinct pages, pre-reserved job/queue buffers, 9 alternating pairs of 200 iterations, first pair discarded; upper median sort+emit us: 256 pages 5.21 -> 2.62 (-49.7%), 1024 pages 21.09 -> 13.64 (-35.3%), 4096 pages 100.61 -> 68.13 (-32.3%). Excludes real SSD, planner, HIP, and end-to-end inference.
- Conditional scale estimate, not target measurement: 16K tokens * 16 PLE rows/token / 4096 = 64 full batches, if each has 4096 distinct pages and all saved time lies on the critical path, 64 * 32.48 us = 2.08 ms less than a 4.048 s historical Swift 16K total prefill (4046.9 tok/s): ~+0.051% throughput (~+2 tok/s). Smaller/warmer/unreached or overlapped workloads can see zero gain, and platform-specific regressions remain possible. Not a claim of a meaningful standalone inference speedup. KLD, Needle, stability and zero unintended spill gates unchanged.

### Direct PLE retired-slot reuse — 2026-12-14 (host helper verified; target UNMEASURED)

- `STRATA_PLE_RETIRED_PAGES=1` (Linux, default OFF, at open): a 256-entry direct-mapped index borrows already allocated DirectFile slab pages, not a second data cache. Reuse only full pages of successful completed non-keepalive reads, check full 64-bit page identity, allow a straddling row only when both complete pages exist, preserve original row cache and sticky errors. Invalidate both old page entries by slot address before every submit (including failed submit/keepalive); close drops index before freeing slab. Existing reader lock serializes access, no changes to slot count, queueing, file writes or GPU allocation. Index is 4096 bytes on x86_64, optionally allocated, allocation failure falls back. Extra RAM payload = 0. Row-cache hits remain separate from retired_page_hits and io_report reports both.
- Exact local helper/test RED always-miss reference exit 134, O2 warnings-as-errors and ASan/UBSan GREEN; covers 64-bit offsets, complete/incomplete pages, straddles across slots, invalidation, collisions and replacement. Production mocked DirectFile fixture added for caller/worker, one slot with eviction, both planners, reopen; not executed locally. Expected synthetic 7 sequential requests: 7 -> 4 read operations (-42.9%), 32 -> 20 KiB (-37.5%), including a straddling row; actual target hit rate, SSD read volume, power and throughput unmeasured. SSD writes are unchanged. Index may add CPU planning cost; no default adoption before quality and target A/B.

### Demand-only Direct PLE keepalive — 2026-12-14 (host policy verified; target UNMEASURED)

- `STRATA_PLE_KEEPALIVE_DEMAND_ONLY=1` (Linux, default OFF) keeps the configured period/window but uses the last request that queued SSD work instead of every row request; cached rows cannot rearm it. A real miss still wakes the worker through its existing notification. RAM/CP2 and strict-zero-SSD protections unchanged; no new thread or buffer. Local policy RED original semantics exit 134; O2 warnings-as-errors and ASan/UBSan GREEN. Simulated 120 seconds of cache-only requests after a demand, verifies expiry at 60 s, immediate rearm by real demand, reset/error/off and original policy. Production worker scheduling not run locally.
- With generate's default 100 ms period/60 s window, one hour of continuous cache-only requests after the last real demand can keep ~36,000 keepalive page reads alive vs at most ~600 in the demand-only arm (ideal steady cadence, 4 KiB each: ~140.625 -> 2.344 MiB, ~98.3% reduction in keepalive reads). This is a conditional arithmetic estimate, not a target workload or power reading. No reduction in demand reads or SSD writes attributed to this policy. Wake-up latency can regress after expiry; compare p99/TTFT and energy rather than assume a win. Existing opt-in experiment remains reversible.

### Development I/O policy correction — 2026-12-14

- Withdraw the stage-boundary SSD write budget introduced by 4be8a01: the owner explicitly prefers eliminating redundant work over stopping or restarting legitimate work. Restore the original verification orchestrator and concise AGENTS guide; remove the budget helper, wrapper and their dedicated tests. The previous CI failed on the AGENTS 6000-byte size constraint (6705 bytes); restore the exact previously passing guide. Keep historical commits and quality gates. No claim that the user's 1.5 TB write event originated in Strata.

### Eliminate identical CP2 artifact rewrites — 2026-12-14 (host helper verified; target UNMEASURED)

- Shared atomic_unchanged_writer compares bounded 1 MiB slices of the actual generated bytes against an existing same-size regular file. No temp creation, data write, fsync or rename if equal; on mismatch it stages the matched prefix and the new suffix, preserving existing atomic publication and fsync. Identity checks reject observed changes; concurrent writers must remain serialized. The CP2 conversion, fixture writer and source binding now use this helper by default, retaining exact quantization and source identity/hash validation. Size mismatch uses the original write behavior. Symlink destinations are replaced, not followed. No arbitrary stops or new inference resource costs.
- Local Python helper suite 6/6, baseline unconditional staging 3 failures including no-temp/no-sync; new helper passed unchanged data, late mismatch, size changes, failure cleanup, concurrent replacement detection, symlink handling. Integrated converter regression added for unchanged inode/mtime and repair of same-size corruption; full converter suite not run locally (no full checkout).
- Identical repeat conversion avoids one entire payload write (100% of logical output data), e.g. a 41-row test or a 160,001,536 x 128 CP2 table: 24 + 160001536*48 = 7,680,073,752 bytes (~7.68 GB) per identical repeat. New conversion or changed bytes still write the required artifact; comparison reads and quantization remain. No claim about measured device writes, energy, elapsed time or the prior owner's 1.5 TB event.

### Remove redundant verifier commit metadata work — 2026-12-14 (host helper verified; target UNMEASURED)

- The single-token self-commit condition already suppresses the GPU commit graph. Its mapped metadata had no consumer yet was written before the condition; now skip all `max_t_+2` 32-bit stores in that arm. Other commit paths preserve the full captured metadata layout with a contiguous tail fill. Ordinary and pipelined commits update PLE history directly from the last one/two accepted tokens (2 assignments instead of 2*n_keep); batch paths unchanged. No additional allocation, stream, GPU work, precision or file-format change. The original conditions, fences and graph launches remain unchanged. No new switch because host outputs are identical where consumed.
- C++17 O2 -Wall -Wextra -Werror host helper test: baseline always-fill behavior failed self-commit sentinel assertion (exit 134); new helper passed, also ASan/UBSan. Exhaustive keep counts at capacities 1/4/16/128/512, three positions, guard words, PLE reference loop. Integrated HIP build and target A/B pending; no full local checkout. At cap 128 a self-commit avoids 520 logical mapped bytes; PLE at keep=128 eliminates 254 logical stores (compiler may already optimize). These are work counts, not measured traffic or speed; a small host-side optimization, not a claimed material tok/s increase.

### Fuse short-window PLE wait and mapped input copy — 2026-12-14 (host dispatch verified; target UNMEASURED)

- `STRATA_PLE_FUSED_WAIT_COPY=1` (Linux HIP, default OFF) uses the existing per-row mapped copy kernel with a compile-time no-hit-mask specialization and its original system-fenced wait. Only applies when the graph already needs the PLE wait, T=1..8, aligned width <=8192, non-batch, profiler/trace off. At most eight waiting blocks; ordinary long windows, no-wait host plan, and existing masked MoE copies unchanged. No extra allocations, streams or arithmetic changes. One launch instead of two; identical logical payload. At an illustrative 2-5 us launch saving and a historical ~19.4 ms/round, conditional throughput gain ~0.01-0.03%, excluding any polling or bandwidth regression; not a gfx1101 measurement. Useful as part of graph-node elimination, not a claim of a substantial standalone gain.
- Local C++17 dispatch test RED (legacy separate wait/copy reference exit 134), GREEN O2 -Wall -Wextra -Werror and ASan/UBSan (160 combinations, callback order and original fallback). GPU kernel compilation/replay and target A/B not performed locally. Verify exact output, delayed host publication, p99 and sustained stability before enabling by default.

### Batch split-stage mapped handoff — 2026-12-14 (host descriptor test verified; target UNMEASURED)

- `STRATA_VERIFY_HANDOFF_MULTI=1` (Linux HIP, default OFF, profiling/trace off, respects existing global multi-copy disable) batches three aligned R/bo/inj payloads on each ordinary send/receive stream with existing multi-copy kernel. Preserve original packed offsets, 16-byte alignment requirements and separate-copy fallback; overlap publication stays on handoff_publish with its existing synchronization. Receive wait/timeout unchanged. Ordinary split boundary: 6 -> 2 copy launches (-66.7%), overlapped boundary: 3 -> 1 receive copy launches, publication unchanged. Identical payload, no extra RAM/VRAM/streams, no single-GPU impact. At hypothetical 2-5 us per removed launch, 8-20 us per ordinary boundary before bandwidth/occupancy effects; no measured throughput claim.
- Local host descriptor test against minimal matching kernel API mock RED (legacy separate launches exit 134), GREEN O2 -Wall -Wextra -Werror and ASan/UBSan; 16 geometry combinations, both directions and modes, guard words, alignment fallback and stream identity. Actual GPU kernels, split replay and full integration not tested locally.


## 2026-12-15 architecture implementations — hardware-free evidence only

Design/control revision `ab3bbb6d93540e50bfcad0ff82bb880884f16ec1`.
Keep the sole [performance and quality objectives](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md) unchanged.
No new RX 7800 XT speed, full-context, KLD/Needle, task quality or 24-hour stability figures.

| Runtime path | Verified scope | Remaining decision |
|---|---|---|
| Shared Q8 direct SwiGLU | Single-row dispatch changes three launches to two, avoiding 160 KiB of intermediate requests over forty layers; physical traffic not measured. CPU dot-order replay and gfx1101 objects. | Measure ordinary native Swift with no drafts against the strongest existing Wave32 control; record VGPR impact and whether the dispatch executes. |
| [Native MTP lookup handoff](research/SWIFT_MTP_LOOKUP_HANDOFF_2026_12_15.md) | Keeps target verification, uses K/V upkeep when the existing lookup has a strong witness. Large reduction in full MTP work in synthetic copying; historical continuation had a small increase in verify rounds. | Pair copy/edit with novel thinking, require actual bypass counts and compare total wall time and retained state. |
| Wide witnessed lookup chain | Replayed 2 MTP candidates plus 13 witnessed continuation IDs (16 real rows, not padding). Checked 1,664 reject/EOS/limit combinations on CPU. | Record committed extra rows, exact continuation and latency on GPU; 16 rows do not guarantee adequate acceptance or 1,000 tok/s. |
| Selected-page INT8 prefill | 1M configured arena: 1,056 MiB full-layer stage replaced by 8.25 MiB at 8K chunks with DMA, or no append-stage payload with direct mirror. CPU page oracle and gfx1101 compile. | Measure real cache misses/traffic and chunk-dependent launch cost. Capacity arithmetic is not proof that a whole Swift run fits. |
| Native QSA RoPE table omission | 256 MiB less session pricing at 1M when native device angles are already used; same gfx1101 angle-kernel bytes. | Verify actual allocations and exact same-artifact outputs; the FP64-generated reference-table control remains available. |
| [Compact Direct PLE](research/swift_ple_compact_2026_12_15/README.md) | Flatter planned fan-out with byte-identical rows against POSIX pread on Dot tmpfs. Against strong pairing the sampled cold-uniform I/O count is unchanged; planning CPU time falls. | Measure cold and warm NVMe IOPS/p95/p99 and latency under fixed target settings; don't treat tmpfs as NVMe. |
| [Direct PLE next-chunk reuse](research/swift_ple_compact_2026_12_15/README.md#separate-read-only-experiment-same-prompt-chunk-lookahead) | Reused already-read pages in a Linux DirectFile 32K→32K tmpfs probe: 456,529→417,895 logical read requests, exact bytes in every output row. Additional host work; not an NVMe or GPU speed result. | Pair against the compact planner with the same CLOCK and locality; reject if sparse lookup or CPU overhead dominates. |
| [Exact HC weight-format controls](research/hc_exact_io_2026_12_15/README.md) | Byte-exact reconstruction on 16.78M public weight values, but the tested lossless format increases gfx1101 dot instruction pressure. No replacement enabled. | Test exact FP16/FMA-mix as a separate computation candidate; it does not reduce weight bytes. |
| Same-size Q8_0 PLE fit | Held-out BF16 weight reconstruction SSE down 15.91% versus published Q8_0 rows. Identical serialized budget and native reader, not proof of better answers. | Build only from matching source; independently compare held-out task scores and fidelity to each target reference. |

The [paired runner](SWIFT_LONG_AB.md) separates actual single-row ordinary decode
from MTP, uncached 8K prefill, and continuation bins. Native Swift GGUF metadata
declares 1,048,576; the runner budgets input **and** real output. The cloud run
validated a synthetic 1M dry-run and a separate shorter synthetic live
harness case, not physical 1M inference.


### Further structural cuts from `c502110` (no new GPU measurements)

| Path | Verified change and important limit |
|---|---|
| GDN factors | In the 30-GDN-layer Swift geometry, three accepted rows avoid 47.19M repeated KᵀS FMA at commit. The gfx1101 commit kernel's static LDS falls from 1,024 B to 0, but verification writes additional scratch and uses more registers. Test elapsed time for each actual accepted width, especially T1 and a rejected first proposal. |
| HC Up exact FP16 | Uses the same 2-byte resident values and only converts a fully representable matrix. The existing Up path uses FMA_MIX without changing the FP32 reduction. Down lost occupancy and was rejected. On actual hardware require a positive native verifier dispatch and compare both the startup and prefill conversion costs. |
| QSA slab + H09 | The 1M-configured score slab payload falls from 256 to 64 MiB without shortening context. More tile launches are possible. The opt-in pair-local RMS/RoPE port removes 1,024 B LDS and one barrier, but performs a partner load; the original path stays available. |
| MTP KV-only arena | Size/carve parity without the unused indexer: 134,220,912 B less per fully resident 1M drafter; only 3,184 B in an already-ringed drafter. The actual prompt/quality/control model is unchanged. |
| Streamed MoE route grouping | One eligible 8K chunk on one eligible layer avoids 65,536 global placement atomics and adds bounded per-tile scratch traffic. Rank-order combine and layer coverage are explicit; don't extrapolate this to every Swift layer. |
| [Direct PLE](research/swift_ple_compact_2026_12_15/README.md) | A 512 B-reporting alignment mock cut requested 8K cold bytes 546.2→95.2 MB at identical I/O count. Actual KFD/NVMe rates remain unknown. Bounded demand-job emission also starts reads earlier with standard page alignment. For this uniform 8K workload even unlimited gap-free coalescing could save only 0.19% of the requests, so the IOPS limit remains. |
| Projection-guarded PLE fit | At identical Q8_0 bytes, isolated held-out source channels' aggregate K/V error improves 2.09%/1.44% versus the previous fit. Some individual held-out rows worsen; real task scores are not measured. |

PR #39 was not merged wholesale (eight conflicts against `c502110`, failed
hardware-free checks and premature GPU defaults). Preserve its provenance
for the isolated H09 and MTP dense startup contributions. The bounded dense
transfer is optional; the range validation is independent. Its R09 `pread`
approach was not adopted because the tested packed controls increased the
number of actual read syscalls.

### Follow-through from `30e5bd8` — host and offline gfx1101 evidence

The unchanged [first objective](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
still requires physical native Swift testing. No new target rates, physical
1M context result, Needle/KLD, task-quality score or stability result was
measured. Experimental GPU/Scheduling paths remain off by default.

| Path | Verified cut and measurement boundary |
|---|---|
| [Native prompt stream](research/native_prompt_stream_2026_12_15/README.md) | The same native file IDs are read in 64 KiB blocks without whole-text staging. 1M-ID parser alone: 39.91→24.76 ms, 16,600→10,088 KiB process peak in the warm CPU fixture. Not prefill or TTFT. |
| [Context-ceiling output receipts](SWIFT_LONG_AB.md) | Full prompt echo remains checked ID for ID. From 32 long synthetic child launches, 218,479,481 raw stdout bytes were captured in tmpfs and 333,049 bytes retained in result logs. This is not a physical SSD-write test or 1M GPU run. |
| Q6 head DPP fetch | The eligible raw Q6_K T1 head on gfx1101 uses the same representation and arithmetic. Logical per-lane QL/QH requests 256→224 B per block; observed compiler VGPR74→50, zero scratch, 48 stock Q6 kernel texts unchanged. This is not a DRAM byte or throughput measurement. |
| Warm sampled verify join | When the exact legacy split sampler has warm scratch and full logits on the same stream, enqueue before the mandatory fence: two host waits become one. Greedy, lazy logits, proposal, split and other nonmatching paths retain the previous ordering. No GPU timing inferred. |
| Proposal ID reuse | Exact probabilistic verification reuses the graph's own candidate IDs on the opt-in solo route; one redundant H2D call removed, 60 bytes at T=16. The proposal values and unsupported/staged paths are unchanged. |
| Exact QSA page candidates | A 2,051-ID sparse row uses 1,026 instead of 4,101 logical ID reads. First 8K chunk with 8K resident cells: 2,048→193 planned resolves including the dense prefix. Nine stock gfx1101 machine-code sections byte-match; physical transfer and latency stay unmeasured. |
| Short B lifetime in MoE prefill | Eligible gfx1101 h11p MoE paths stage the same activation tiles just before use. Across 10 GU/Down variants, up to 80 B/thread of prior private scratch falls to 0, with 4–8 fewer VGPRs and identical WMMA order. The 130 old GPU functions are byte-identical. Prefetch latency and physical prefill rate remain unmeasured. |
| [Join pending Direct PLE reads](research/swift_ple_compact_2026_12_15/README.md) | A later overlapping small window can wait on the already-submitted extent, without changing decoded rows. Linux DirectFile tmpfs AIO and pread-pool replay: 64→56 requests and 270,336→233,472 requested bytes. Completion, partial submit and exception rollback are tested. No benefit established for standalone cold 8K or for physical NVMe. |
| [Six-guard Q8 refinement, rejected](research/swift_ple_projection_refine_2026_12_15/README.md) | At fixed bytes and frozen settings, 384 held-out rows showed only 0.08–0.49% K/V aggregate SSE reduction, below the declared gate, with individual regressions. Keep the prior fitted artifact and do not tune on this holdout. |

### Follow-through from `fc902d6` — exact runtime changes and continuous-run instrumentation

No new RX 7800 XT throughput, physical 1M inference, task score, or 24-hour
run was measured. Preserve the [same first objective](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md).
The new GPU scheduling experiments are opt-in; compare their active routes
against the strongest matching controls, not all switches at once.

| Path | What the verification supports |
|---|---|
| Paired HC Down workgroups | In the explicit gfx1101 Swift T1 BF16/RW2 route, two old workgroups share unchanged RMS normalization. Injected case uses 72 rather than 136 CTAs; normalized-weight read requests decrease by an estimated 20 MiB/token across Swift's HC halves. This is logical work, not DRAM traffic. |
| Wide QSA count-mask replay | For one 1M selector row, the final emission stage reads 0 instead of 262,144 scores while preserving IDs and tie order. Scoring and radix passes remain. Larger kernel text/VGPR may offset the saving; the stock selector machine code is unchanged in the controlled LLVM build. |
| Fused shared S23 prefill | Eligible Swift Q8/FP16 S23 shared gate/up and SwiGLU use one kernel instead of three, avoiding 64 MiB of logical intermediate FP32 reads/writes for an 8K chunk in one eligible layer. Q8 expansion and the fallback arena remain. |
| MTP live attention chunks | At 32K the elected gfx1101 chunk schedule issues 240 instead of 1,024 workgroups and retains the same query tile across successive live chunks. The exact range/operation order and merge remain. Separate query/value LDS is required and consumes extra capacity; 732 host cases include the first repeated-chunk boundary. |
| [Bounded dense Direct PLE](research/swift_ple_compact_2026_12_15/README.md) | Cold 8K native AIO tmpfs: 126,429→118,205 requests (−6.50%) while returned bytes rise 11.61%. Cold 32K: 456,976→412,786 (−9.67%), bytes +14.60%. Fixed slab, byte-exact output, no new write path. A 25% read-budget cap is local to each planned dense ticket versus its original extents, not a physical aggregate measurement. |
| Native Swift chat effort | Actual public Swift headers reproduce a request-preparation failure for `medium` and a mistaken `high` alias. All three API paths now recognize the template's actual contract, with old families unchanged. This is not a generated answer quality score. |
| Native ROCm/GNU build | Two route scratch arrays keep their 64-byte `thread_local` alignment with valid GCC declaration order; the DFlash validator takes dimensions/bytes rather than naming a private nested type; Q36 capture failure uses the HIP error enum on HIP and retains the CUDA value otherwise. ROCm 10.2/GNU object compilation passes the three formerly blocking translation units without changing quantization or failure-policy guards. |
| [24-hour resource/parity runner](SWIFT_NATIVE_STABILITY.md) | Native single-process protocol, exact known-answer token streams, fresh-input receipts, bounded I/O, and sampled RAM/VRAM, thermal and storage gates. Synthetic child validated failure and success instrumentation only; physical duration/performance/quality remain unmeasured. |

### 2026-12-15 — gfx1101 QSA gate scheduling and GR/RoPE parity

Local candidate on 25ef78e4a, Ubuntu display, RX 7800 XT, ROCm core 10.2, Release HIP, cap 15360 MiB. Synthetic kernel tests only. Swap configured 8 GiB, used 0 B, pswpin/out both 0 throughout sampled checks. No GGUF, PLE or spill-path exercise.

- Fused RMSNorm/RoPE had 4,584 + 4,560 differences. Rounding squares before wave reduction gave 0/221,184 differences with STRATA_NORM_ROPE=1. Changing rotation FMA order alone did not fix it.
- GR initially reported eight failures. Rounding the single-token gated product before accumulation matched the multi-token LDS boundary (5,040/20,480 mixed differences to zero). Fused Q8_1 now mirrors the aligned vec4 sum tree. Counter ownership follows the current local flag between captures. Final six selected CTests pass, including GR direct/graph. GR also passes with Q81_VEC4=0 and separately QFUSE_HC_LOCAL=0 (STRATA_ prefix).
- QSA gate, 24 heads, verify_parity --selftest --require-gate --bench, STRATA_Q81_VEC4=1 STRATA_QSA_GATE_Q8=1, STRATA_QSA_GATE_WAVE32=0/1 in ABBA order four times. All 16 runs passed six packed-output checks each. Times below are median [min,max] microseconds per invocation, 200 iterations in each order. Separate uses both arms pooled. Measurements preceded final shared flag parser extraction, both final schedules passed required parity again.

| HD / rows | Separate | Fused 256 threads | Fused 32 threads |
|---|---|---|---|
|128 / 1|6.567 [6.397,6.702]|3.651 [3.645,3.856]|3.616 [3.613,3.820]|
|128 / 4|6.701 [6.518,6.930]|3.786 [3.702,3.900]|3.734 [3.663,3.826]|
|128 / 8|6.748 [6.684,7.265]|3.848 [3.752,3.908]|3.783 [3.730,3.931]|
|256 / 1|6.445 [6.426,6.911]|3.673 [3.666,3.817]|3.651 [3.637,3.871]|
|256 / 4|6.868 [6.672,7.095]|3.720 [3.716,4.048]|3.751 [3.714,3.880]|
|256 / 8|7.276 [7.041,7.631]|3.911 [3.881,4.012]|3.918 [3.875,3.979]|

Wave32 scheduling is neutral with overlapping ranges and mixed signs. Keep opt-in. Existing fusion saved time against separate launches. No model throughput, KLD, Needle, quality or stability verdict. Single-token GR rounding changes require comparison to the original target. Quick CI 8 pass, 2 skipped. Four historical Wave25 source assertions also fail on unmodified 25ef78e4a.

### 2026-12-15 — Swift per-layer expert cache under the Linux display cap

[Individual runs, binary hashes and input hashes](bench-results/swift-cap-20261215.json). Stock auto power, Ubuntu 24.04.5, ROCm core 10.2, RX 7800 XT display, 15,360 MiB. Release HIP q4_lite. A is clean 25ef78e4a. B has the local parity changes with stock cache sizing. C runs the same build as B with only `STRATA_VRAM_FIT_MODE=cap` added. The screen build predates the empty-quota and single-device checks. The quality-only pre-fit build has the parity changes before cache work.

**Finding.** A requested 10,040 per-layer slots (11,322.45 MiB) at 4,110 MiB used. The 15,360 MiB guard rejected it and the 75% retry left 7,520. An initial HIP-only estimate reached 9,600 slots but card-wide usage sampled at 15,839 MiB. Rejected and stopped the queued repetitions. C uses the larger of sysfs and HIP usage and keeps the operator reserve plus outstanding allocations inside the cap before rounding to whole layers. Existing allocation checks and fallback retries remain.

**Short Japanese.** 256 generated tokens, B/C, C/B, B/C with default CPU sharing. Median [range] decode 113.42 [110.78,120.23] → 122.84 [115.66,124.61] tok/s, TTFT 6642.6 [5999.5,7152.9] → 6239.7 [5569.8,6441.6] ms, RAM expert blobs 3454 → 1619, slots 7520 → 8440. IDs varied even within B. Accepted drafts changed from median 124 to 136. Background test compilation overlapped this screen. Do not attribute the 8.3% difference solely to cache sizing.

**Quality screen.** A vs C, eight committed rows per short prompt, same greedy IDs. Mean/max forward KLD on Japanese 0.000359/0.001722 and code 0.001104/0.004843. The original A vs pre-fit B Japanese maximum was 0.0000338. Distinct logits, no bitwise model parity claim. Single 32,768-token retrieval per A/C returned TQ-81736, OX-49215, SZ-63084 in order before the first end marker. The benchmark continued to 64 tokens, with different post-EOS IDs. Prefill 2453.00 → 2445.44 tok/s, decode 89.13 → 89.21 tok/s, TTFT 18967.1 → 18262.3 ms, RAM expert blobs 2634 → 1554. Guard WARN_PASS on worst short KLD, 3/3 retrieval and zero swap deltas. No long-context KLD or independent reasoning-quality result.

**Reproduction.** Use the local Swift GGUF-in-place pack (no experts.bin for the trunk). The standalone packed-expert benchmark requires a different manifest, so these runs used the native CLI with `bench_swift_q4lite.py` clean environment, parser, swap checks and committed-row comparison. Use the paths in the JSON relative to the model root. Set `STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_NATIVE_ROUTER_256=1 STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_HIP_GRAPH=0`, leave STRATA_DRIVE_TEMP unset. Run each arm in a fresh process. The engine reports capturing verify windows even with the HIP graph variable set.

```bash
"$BUILD/strata" --pack "$PACK" --native "$TRUNK" --ple-gguf "$PLE" --ple-io direct \
  --expert-profile "$PROFILE" --expert-cache auto --expert-cache-per-layer --resident-experts \
  --kv int8 --mtp "$MTP" --mtp-draft-vocab "$VOCAB" --spec 3 --suffix-draft 3 \
  --prefill 16384 --max-context "$CTX" --greedy --tokens-file "$IDS" --max-new "$N"
```

CTX=32768 for short and 33792 for retrieval. N=8 for quality only with STRATA_LOGITS_DUMP to tmpfs. Generate the inputs with terminal/tools on PYTHONPATH, from a scratch directory, replacing the local model path as needed.

```python
from strata_tokenizer import Tokenizer
from pathlib import Path
t=Tokenizer.from_gguf(Path.home()/'models/heretic-iq3xxs/heretic-iq3xxs-trunk40.gguf')
def enc(s):return t.encode(s,parse_special=True)
start='<|im_start|>user\n'
end='<|im_end|>\n<|im_start|>assistant\n<think></think>'
for key,val in [('ja','大規模言語モデルの推論で、プリフィルとデコードのボトルネックが異なる理由を、具体例を交えて日本語で詳しく解説してください。'),('code','Implement a thread-safe LRU cache in Python using OrderedDict, with type hints and tests for eviction and concurrent reads. Return only code.')]:
 ids=enc(start+val+end)
 print(key,len(ids),ids[:4],ids[-6:])
 Path(key+'.ids').write_text(' '.join(map(str,ids)))
suffix=enc('\n以上の記録から、東京、大阪、札幌の保管コードをこの順で正確に3個だけ書いてください。'+end)
ids=enc(start+'記録を読み、最後の質問に答えてください。\n')
for i in range(3000):
 ids+=enc(f'記録{i}。本日の在庫確認は完了し、倉庫の温度は{15+i%9}度でした。\n')
 if len(ids)>=32768:break
for at,s in [(3150,'東京の保管コードはTQ-81736です。'),(15980,'大阪の保管コードはOX-49215です。'),(29000,'札幌の保管コードはSZ-63084です。')]:
 ids[at:at]=enc('\n'+s+'\n')
ids=ids[:32768-len(suffix)]+suffix
Path('needle.ids').write_text(' '.join(map(str,ids)))

```

**Code, final build.** Add `STRATA_PREFILL_CPU_SHARE=0` and `--pcie-frac 1` to both B and C. The six timing runs (gb1, gc1, gc2, gb2, gb3, gc3) reported zero CPU experts and the same 256 output IDs. The first pair overlapped test compilation. B won two more draft acceptances than C (146 vs 144), with 111 vs 113 rounds. Separate eight-token runs klgb/klgc gave forward KLD mean 0.000202, max 0.001198, matching greedy IDs but no byte-identical logits rows. The quality C run had 8440 slots. These comparisons isolate cache policy under the selected compute split. A single original default-routing code sample was faster at 135.20 tok/s and cannot establish a ranking across routing policies.

| Metric | Stock sizing B, median [range] | Cap sizing C, median [range] |
|---|---|---|
| Committed tok/s | 125.41 [124.97,125.51] | 130.35 [129.99,130.49] |
| TTFT ms | 6258.1 [6252.7,6777.6] | 5548.6 [5510.5,5549.7] |
| GPU slots | 7520 | 8480 |
| Resident expert RAM GiB | 7.47 | 6.42 |
| RAM blobs during decode | 3487 | 1665 |
| Peak card MiB sampled every 100 ms | 13764.0 [13761.2,13765.2] | 14839.8 [14835.2,14848.5] |

**Decision.** Experimental. 3.94% higher code median under matched routing, 11.34% lower TTFT and 52.25% fewer host blobs. All retained runs had zero expert file reads for prefill/decode, zero used swap and zero pswpin/out deltas. Swap remained configured. Direct PLE and startup reads are intentional. Card samples can miss brief peaks. Further idle-host runs, longer quality comparisons and sustained validation remain open.

**Verification.** 18/18 selected q4_lite CTests passed, including GR at 2048/4/256 with both Q8_1 trees, both MTP live graph cases, two HC paired modes, three HC FP16 modes, shared prefill fusion, QSA gate Wave32, fused RoPE and 17 cache assertions. Swift benchmark harness 50/50. The four historical Wave25 assertions described above remain separate.

---

### 2026-12-15 (Session 2) — 126th-Token Spec Divergence Fix, Opt-In Sweep, Swift Expert Profile, Low-VGPR `native_down_lds_n16_kernel` & 18-Task Quality Baseline

**Environment:** Ubuntu 24.04.5 LTS, apt ROCm 10.2 (`gfx1101`, RX 7800 XT display `15360 MiB`, `pp_power_profile_mode=5 COMPUTE`), `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_DRIVE_TEMP` UNSET, `0-SSD PASS` (`pswpin=0`, `pswpout=0`, `0` expert file reads across all runs). Target: Swift Heretic `GSQ-RCO-IQ3_XXS` + `PLE-Q8_0` (`--ple-io direct`) + `mtp-rt-q4` + `draft_vocab_ja_code_95k.bin`, `STRATA_VRAM_FIT_MODE=cap`, `--expert-cache auto --expert-cache-per-layer --resident-experts`.

1. **Root-Caused & Fixed Plain vs Speculative 126th-Token Divergence (`verify_record_ffn.inl`):**
   - `STRATA_NATIVE_ROUTER_256=1` called FP32 `native_router_topk` (`route_decode_k<256,8>`) for `T>1` while `T=1` used double-precision Wave32 1-wave `router_top10_w32_256_kernel`, causing `max_abs=0.16155` at `pos=37` accumulating to `KLD=0.136` and a Top-1 flip at token 126 (`pos=161`).
   - Unified `verify_record_ffn.inl` (`NE==256 && K==8`) to call `router_top10(...)`. Result: **256-token plain vs speculative bit-exact match (`max_abs_diff = 0.000000`, `top1_mismatches = 0`)** with faster verify wait (`15.647 → 15.509 ms/rnd`).
2. **8K Prefill (`fresh8.ids`, 8,192 tok) Opt-In Sweep & Combo:**
   - Base (`STRATA_VRAM_FIT_MODE=cap`, `STRATA_PREFILL_CPU_SHARE=0`): `2,194.54 tok/s` (`3,732.9 ms`).
   - Individual wins: `STRATA_PF_HC_FUSE=1` **`2,717.93 tok/s`** (`+23.8%`), `STRATA_PF_MOE_FUSED_DEQUANT=1` **`2,737.78 tok/s`** (`+24.8%`), GDN+WMMA (`STRATA_GDN_CHUNKED=1 STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1`) **`2,271.11 tok/s`** (`+3.5%`).
   - Combined (`+ PF_H11P_B_SHORT + PF_SHARED_PFG + PF_ROUTE_LOCAL + PF_QSA_SCORE_COMPACT + PF_QSA_PAIR_RELOAD + PF_SKIP_ATTN_MIX_STORE`): **`3,858.49 tok/s`** (`2,123.1 ms`, **`+75.8%`**; GPU timeline `1,996 ms` = `4,104 tok/s`: MoE `511 ms`, GDN `489 ms`, QSA `404 ms`, HC `329 ms`, Router+Shared `111 ms`).
3. **Decode 16-Config Opt-In Sweep (Code 256 tok, `--pcie-frac 1`, all bit-exact `hash=19ed652747d4`, `ΔKLD=0`):**
   - Base (`cap`): `127.68 tok/s` (`wait 14.698 ms`, `mtp 1.679 ms`).
   - Confirmed bit-exact winners: `STRATA_SH_STREAM=1` **`134.51 tok/s`** (`+5.35%`, `-0.991 ms/rnd`), `STRATA_EXP_MODE_DEC=7 + MEGA_FUSE + PERMLANE + GDN_STATE_VEC2` **`131.81 tok/s`** (`+3.23%`, `-0.587 ms/rnd`), `--mtp-q4 head + STRATA_MTP_Q4_PACKED=1` **`130.56 tok/s`** (`+2.26%`, `mtp 1.679 → 1.395 ms`), `STRATA_FUSE_DENSE_PROJ=1` **`129.28 tok/s`** (`+1.25%`, `-0.199 ms/rnd`), and on Plain `T=1`: `STRATA_GDN_ROLLING_COMMIT=1` (`87.22 → 89.85 tok/s`, `wait 10.003 → 9.808 ms`).
   - Combined (old `UD-IQ3_S` profile): Code Spec `138.64 tok/s` (exact) / `147.13 tok/s` (CPU-share hybrid, `wait 10.983 ms`); JA Spec `105.82 → 119.20 tok/s` (`+12.6%`); Plain `T=1` `75.28 → 89.85 tok/s` (`+19.4%`).
4. **Swift Heretic Dedicated Expert Profile (`expert-profile-swift-heretic.bin`, 4 disjoint training prompts, knapsack `hits/byte`):**
   - Held-out Code Spec (`--pcie-frac 1`): `139.64 → 147.78 tok/s` (`+5.83%`, PCIe misses `0.57 → 0.38/L`, RAM blobs `-35%`).
   - Held-out Code Plain `T=1`: `90.26 → 91.06 tok/s` (PCIe misses `0.13 → 0.07/L`, RAM blobs `-47%`, bit-exact).
   - Held-out JA Spec: `wait 13.645 → 13.490 ms` (PCIe misses `0.73 → 0.63/L`).
5. **Low-VGPR `native_down_lds_n16_kernel<TD>` (`iq_kernels_lds_fused.cuh`, HIP default ON, `STRATA_DOWN_LDS_N16=0` opt-out):**
   - Eliminated the 200-VGPR occupancy cliff in monolithic `native_down_lds_kernel<21>` (`rocprofv3`) for `n_ff==512` planar IQ formats (`16,17,18,21,22`).
   - Code Spec (`--pcie-frac 1`, bit-exact): `148.22 → 150.62 tok/s` (`wait 13.047 → 12.813 ms`, `+1.62%`).
   - Code Plain `T=1` (`--pcie-frac 1`, bit-exact): `91.22 → 92.10 tok/s` (`wait 9.633 → 9.526 ms`, `+0.96%`).
6. **32K Needle 3/3 Verification (Full Winning Combo + Swift Profile + `n16`):**
   - 32K Prefill (`32,767 tok`): `2,445 → 3,517.63 tok/s` (`+43.9%`, `9,315.1 ms`, TTFT `15,244 ms`), **Needle `3/3` PASS** (`TQ-81736`, `OX-49215`, `SZ-63084`), `0-SSD PASS`.
7. **18-Task Quality Evaluation (`tools/task_quality_harness.py`, `swift-heretic-iq3xxs-q8ple`, `seed=42, temp=0`):**
   - Baseline (`--no-thinking`, `max-tokens 512`, [report](bench-results/swift-quality-18task-base-20261215.json)): **`GOLD` (`16/18`, 88.89%)** — `JA 6/6` (mean `93.3`, hard leaks `0`, soft leaks `3`), `Code 5/6`, `Reason 5/6`, `111.55 tok/s` aggregate (`32.69s`), `0-SSD PASS`.
   - Thinking ON (`--reasoning-budget 512`, `max-tokens 1024`, [report](bench-results/swift-quality-18task-think512-20261215.json)): **`Reason 6/6` (100%)** (`reason_01_mod_exp` fixed; `ja_01/03/06` lifted), but `ja_02` had 1 hard leak and `code_03` hit 1024-token truncation (`15/18`, `121.28 tok/s` aggregate). Actionable takeaway: task-adaptive thinking policy + true `output.weight` (`2048×248320`) JA-fix LoRA / PLE projection-fit repack.


---

### 2026-12-15 (Session 3) — Lean 4 Formal Proofs, Top-K-First `router_top10`, Low-VGPR `native_gu_lds_n1/n2`, `mtp-heretic` & VRAM Cap Headroom Recovery

**Environment:** Ubuntu 24.04.5 LTS, apt ROCm 10.2 (`gfx1101`, RX 7800 XT display `15360 MiB`, `pp_power_profile_mode=5 COMPUTE`), `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_DRIVE_TEMP` UNSET, `0-SSD PASS` (`pswpin=0`, `pswpout=0`). Target: Swift Heretic `GSQ-RCO-IQ3_XXS` + `PLE-Q8_0` (`--ple-io direct`) + `expert-profile-swift-heretic.bin` + `mtp-heretic` + `draft_vocab_ja_code_95k.bin`.

1. **Lean 4 (`v4.37.0`) Formal Verification ([`proofs/lean/StrataOptProofs.lean`](../proofs/lean/StrataOptProofs.lean)):**
   - Mechanically proved (zero `sorry`, zero warnings) three decode optimization invariants:
     - `router_renorm_floor_never_triggers` & `router_denom_cancellation`: for `n_expert <= 256` with any finite logit, `sum_topk / tot >= 2^-8 >> 2^-14` (`kRouterRenormFloor`), proving exact algebraic cancellation of the 256-element softmax denominator during top-k renormalization.
     - `gu_lds_chunk_bounds`: exhaustive partition coverage of `[e0, e1)` for low-VGPR `cn = 1/2` split kernels.
     - `wide_spec_commit_invariant`: commit/rollback bounds for speculative windows `2 <= w <= 16`.
2. **Top-K-First `router_top10_w32_256_kernel` (`engine/src/kernels/cuda/router_top10.cu`, HIP default ON):**
   - Eliminated 248/256 slow (1/16-rate on RDNA3) FP64 `exp()` calls and 24 VGPRs/lane by selecting Top-K in monotonic logit space and evaluating FP64 `exp()` only on the `k` selected lanes.
   - `rocprofv3`: `router_top10_w32_256_kernel<true>` `11.40 -> 7.16 us/call` (`0.479 -> 0.305 ms/rnd`, **`-36.3%`**).
   - Plain decode (`--spec 2 --suffix-draft 0`): `72.52 -> 75.13 tok/s` (`+3.60%`, `-0.48 ms/tok`).
3. **Low-VGPR `native_gu_lds_n1_kernel` & `native_gu_lds_n2_kernel` (`iq_kernels_amd_lds.cuh`, `iq_kernels.cu`, HIP default ON, `STRATA_GU_LDS_LOWVGPR=2`):**
   - Split single-token (`cap_entries <= 8`) and 2-token-paired (`T >= 2`) MoE Gate/Up kernels out of the 128–144 VGPR `dispatch_ntc4` monolithic kernel.
   - `rocprofv3`: MoE Gate/Up `1.183 -> 1.071 ms/rnd` (`-9.5%`); combined with `native_down_lds_n16_kernel` (`0.775 -> 0.614 ms/rnd`, `-20.8%`).
4. **VRAM Cap Double-Reserve Recovery (`--vram-reserve-mib 64`) + `STRATA_HIP_GRAPH=1` + `STRATA_VERIFY_DEVICE_HITS=1` + `mtp-heretic`:**
   - Under `STRATA_VRAM_FIT_MODE=cap` (`15360 MiB`), lowering redundant `--vram-reserve-mib 512 -> 64` reclaimed `+400` GPU expert slots (`8,160 -> 8,560`, Plain `8,760 -> 9,160`) strictly inside the `15360 MiB` cap, cutting PCIe misses `0.38 -> 0.24-0.25/L` (`fetch_blobs_kernel` `1.015 -> 0.484 ms/rnd`, `-52.3%`).
   - Switching from base `mtp-rt-q4` to Swift-matched `mtp-heretic` (`draft_vocab_ja_code_95k.bin`, bit-exact target hash `51db8196917e`): Code Spec `147.17 -> 156.03 tok/s` (`+6.02%`, accept `2.29 -> 2.42 tok/rnd`).
5. **3-Run Median & 32K Needle 3/3 Verification (Full Winning Stack, `--pcie-frac 1`, `0-SSD PASS`):**
   - **Code Spec `T=3` (256 tok, 3-run median):** **`156.06 tok/s`** (`155.77 / 156.06 / 156.09`, 3/3 bit-exact `hash=51db8196917e`, `+22.2%` vs Session 2 base `127.68`).
   - **JA Spec `T=3` (256 tok, 3-run median):** **`127.67 tok/s`** (`127.58 / 127.67 / 127.78`, 3/3 bit-exact `hash=c4b8f32d9b5c`, `+12.9%` vs `113.13`).
   - **32K Needle (`32,767 tok`, `--max-context 33280`):** Prefill **`3,793.80 tok/s`** (`+7.85%` vs `3,517.63`), post-32K decode `111.99 tok/s`, **Needle `3/3` PASS** (`TQ-81736`, `OX-49215`, `SZ-63084`), `0-SSD PASS`.
   - **CI & Proofs:** `lean proofs/lean/StrataOptProofs.lean` PASS, `python3 tools/ci_hardware_free_all.py --quick` `8/8 PASS`.
6. **Confirmed Rejections (Session 3, Do Not Repeat Unchanged):**
   - `STRATA_HC_Q8=1` (`148.91 -> 147.96 tok/s`, output drift + slower) and `+ STRATA_GR_FUSED=1` (`147.20 tok/s`): **REJECTED**.
   - `STRATA_RDNA_GR_STREAM=1` (`141.43 tok/s`), `STRATA_RDNA_GR_FINE_UP=1` (`147.62 tok/s`), and experimental `rdna_gr_up_w32` 32-row serial wave kernel (`146.53 -> 133.82 tok/s`, reverted due to lower MLP): **REJECTED**.
   - `draft_vocab_ja_code_48k.bin` (`156.03 -> 106.59 tok/s`, accept `2.42 -> 1.66`), `--expert-cache-per-layer` off (`148.91 -> 132.23 tok/s`), `STRATA_VERIFY_DEVICE_PLAN=1` (`146.03 -> 143.85 tok/s`), `--spec 4/5/6` with current 1-layer MTP (`139.42 / 127.95 / 114.87 tok/s` due to 4th+ token acceptance drop & PCIe miss growth): **REJECTED**.
7. **Remaining Gap to First-Target Spec (`260 tok/s` Plain / `1,000 tok/s` Spec):**
   - Current verified peaks remain far below `260 / 1,000 tok/s`. Breaking past `200–1,000 tok/s` without degrading quality requires: (a) deeper/higher-acceptance Swift drafter (DFlash2 / self-distilled multi-step drafter for `spec 6..12`), (b) Dense MMVQ + BF16 GEMV (`3.73 ms/rnd`) and HC (`2.21 ms/rnd`) structural fusion, and (c) headless iGPU display (`15872 MiB`) to approach 100% expert VRAM residency.

## 2026-12-16 — Swift four-output HC inject on Linux display

[Per-run data](bench-results/swift-inject4-20261216.json). Base `169e69d54`, Release HIP gfx1101, ROCm 10.2, RX 7800 XT driving the display, 15360 MiB cap. The host has both required apt packages and an existing amdgpu-install package. The expected Windows mount was absent. Used Linux-local Swift IQ3_XXS trunk40, in-place pack, expert-profile-swift-heretic.bin and direct Q8_0 PLE. The host swapfile was enabled and unused. Each benchmark scope had MemorySwapMax=0. No OS settings changed.

**Mechanism.** The stock 8K trace spent 380 of 3787 GPU ms in separate inject. A one-wave BF16 WMMA prototype reduced that phase to 50 ms but failed the matched-history screen (forward KLD 0.014086 and 0.406216, different greedy ID at row 2). Discarded. An isolated rocprofv3 trace showed MT128x32x16 GSU3 followed by PostGSU3. The replacement computes four columns, distributing 16-element groups round-robin over three FP32 accumulators per output and summing in order. No global reduction buffer. A temporary direct comparison against Gemm::bf16 matched all output bits at K=8192, T=256,512,1024,4096,8191,8192,16383,16384 with random inputs. Other library solutions may choose a different order. Keep opt-in.

**Reproduce.** Build `strata` and `hip_pf_cover_test` from the q4_lite tree. Run `STRATA_PF_INJECT4_TEST=1 "$BUILD/hip_pf_cover_test"`. Generate the December 15 ledger's needle input. Use its first 8193 IDs for fresh 8K and all 32768 for retrieval. Use the same CLI and reference environment as that ledger with the Swift profile above. Omit MTP and draft arguments, replace cache and speculation options with `--expert-cache 6500 --spec 5 --suffix-draft 0 --mtp-max-t 1 --pcie-frac 1 --lookup-max-t 0 --adapt-every 0 --adapt-swaps 0`. Set STRATA_PREFILL_CPU_SHARE=0. Set STRATA_PF_INJECT4=0 or 1 and verify used rows. Use 64 greedy tokens, context 32768 or 33792 for retrieval, fresh processes in AB/BA/AB order. Only for separate 8-token quality runs set STRATA_LOGITS_DUMP on tmpfs. The quality control used the earlier binary with the switch off. All six timed runs used a single final binary.

**Unfused result only.** 8K median 2188.31 → 2388.88 tok/s (+9.17%), TTFT 9493.4 → 9168.6 ms. Decode 59.63 → 59.62 tok/s. All 64 IDs matched across the six runs, 8/8 quality rows byte-identical, KLD 0. One 32K pair 2444.33 → 2753.87 tok/s, identical 64 IDs, Needle 3/3 on each. No expert-file reads during inference or swap traffic. 7400 expert slots and 7.61 GiB pinned complement. Partial 1 Hz system samples during A/B and retrieval saw up to 12998 MiB device VRAM and at least 12639 MiB available host memory. No sustained or held-out quality claim. The Session 2 HC fusion already computes inject and therefore bypasses this candidate entirely.

**Fast-stack cross-check.** Use the same fresh 8K input and CLI as above with inject4 off, plus the following Session 2 settings. Measured on the current router and BOOTUP_DEFAULT power profile. The historical COMPUTE profile and historical binaries were not restored. Three fresh processes per setting in blocks, separate 8-row LOGS runs.

```bash
export STRATA_VRAM_FIT_MODE=cap STRATA_PREFILL_CPU_SHARE=0
export STRATA_PF_HC_FUSE=1 STRATA_PF_MOE_FUSED_DEQUANT=1
export STRATA_GDN_CHUNKED=1 STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1
export STRATA_PF_H11P_B_SHORT=1 STRATA_PF_SHARED_PFG=1 STRATA_PF_ROUTE_LOCAL=1
export STRATA_PF_QSA_SCORE_COMPACT=1 STRATA_PF_QSA_PAIR_RELOAD=1 STRATA_PF_SKIP_ATTN_MIX_STORE=1
```

| Arm | CLI changes | 8K median tok/s | TTFT ms | 64-token decode tok/s | Pinned expert GiB |
|---|---|---:|---:|---:|---:|
| s2 | Same 16384 maximum chunk | 3786.41 | 8084.3 | 57.08 | 8.21 |
| fit | `--prefill 8192` | 3790.46 | 6556.2 | 57.23 | 5.79 |
| own | fit plus `--no-prefill-borrow --expert-cache 5400` | 4035.04 | 5517.6 | 52.84 | 4.49 |

**Speed only, rejected for adoption.** s2 and fit both refilled 2241 slots (~114 ms), returned the same 64 IDs and matched each other on 8 raw LOGS rows. Against the unfused reference their first two KLDs were 0.009834 and 0.314461. The own arm removed the refill but changed effective slots from 7400 to 6160, and its output diverged from fit at token 28. Against the unfused reference, own KLD was 0.004310 then 0.382439. In each comparison against the reference, token 2 diverged so later rows were excluded. All timed runs reported zero expert file bytes during inference and zero swap deltas. Do not attribute the own result to the new inject4 kernel, which had zero rows under HC fusion. The input is repetitive inventory text truncated mid-record. This measures execution fidelity and speed, not downstream task quality.

**Isolation runs.** At the own layout, with only VRAM_FIT_MODE=cap added to the reference environment, switching inject4 off/on gave identical raw eight-row dumps (SHA-256 ba3f23a477195420e964856853381519f2a20a5bee37e4f94f3d86faeea1a864). Both diverged from the original reference at token 4, max same-history KLD 12.43471. Adding PF_MOE_FUSED_DEQUANT and PF_H11P_B_SHORT to that inject4 run gave row-1 KLD 0.01929 and changed token 2. Replacing only HC fusion with inject4 on the full own stack also changed token 2 (KLD 0.49886). Isolate cache size, expert execution grouping, chunk capacity and borrowing separately before attributing drift to a specific mechanism.

## 2026-12-16 — Paired GDN alpha and beta on gfx1101

Base `f48361ed0`. Same host and assets as the [four-output projection experiment](#2026-12-16--swift-four-output-hc-inject-on-linux-display). Direct Q8_0 PLE, Linux display cap 15360 MiB, BOOTUP_DEFAULT. [Run data](bench-results/swift-gdn-ab-20261216.json).

* The fast baseline spent 337 ms in GDN input projections of 2038 GPU ms. An independent test of PF_GDN_GRAM_ONCE, PF_GDN_DECAY_ONCE, PF_GDN_FACTORS_ONCE and PF_GDN_GRAM_GATE together showed 2039 ms, with all 30 layers covered and 8 unchanged logit rows. No evidence of a benefit from that combination.
* An isolated 8192 x 32 x 2048 BF16 projection with output stride 64 dispatched MT128x32x16 GSU3 and PostGSU3 in rocprofv3. The opt-in pair projects both 32-column weights into one 64-column buffer in one dispatch, preserving this reduction order. The normal two GEMMs remain the fallback. Other rocBLAS selections or lengths may round differently. Use `STRATA_PF_GDN_AB_TEST=1 STRATA_PF_INJECT4_TEST=1 "$BUILD/hip_pf_cover_test"` to require both paths. Full bit comparisons passed at 64 and 513 rows.
* For timing repeat the **own** CLI and Session 2 environment above with only STRATA_PF_GDN_AB toggled, AB/BA/AB. Separate quality tests use STRATA_PF_KV_AB_PROBE=1, 8 committed rows on tmpfs, and require 30 paired launches. Repeat independently on the unfused 7400-slot reference. The raw LOGS dumps matched their respective controls byte for byte. The fast configuration still differs from the fixed reference. Do not enable it by default.
* Diagnostic only, STRATA_DBG_FEAT on tmpfs with STRATA_DBG_FEAT_LAYERS empty. Compare all 40 layers of 8192 rows, 8 ordered IDs and BF16 routing weights per row. Unfused 6500/16K, 6500/8K, 5400/8K and 5400/8K without borrowing all agreed. The 8-row logits were identical within each cache size but changed between sizes. At 5400/8K without borrowing, adding the Session 2 switches changed layer 0 IDs in 152 rows and weights in 3309 rows. By layer 39 the counts were 8106 and 8192. Matching routing records alone cannot establish identical KV or recurrent state.

**Fast stack.** Median fresh 8K 4029.31 → 4110.75 tok/s (+2.02%), 2033.1 → 1992.8 ms, all three pairs faster with identical 64-token IDs. TTFT 5521.3 → 5511.6 ms. Following plain decode 52.86 → 52.78 tok/s. No decode speedup claim. This is an incremental win only. The own stack's original KLD failure remains, so the result is a speed comparison and not adoption evidence.

**Unfused reference only.** One 32768-token retrieval with the GDN pair active on all 60 layer-chunks recovered the three codes in order and reproduced the previous 64 IDs. Guard passed on unfused 8K KLD 0, Needle 3/3 and zero swap. Inference expert file reads were zero. No independent held-out or long-duration quality claim.

**Layer 0 isolation.** Hold the 5400/8K no-borrow layout fixed. Relative to its unfused control, PF_HC_FUSE alone changed ordered IDs on 75 rows and BF16 weights on 1972 rows at layer 0. GDN_CHUNKED plus GDN_FUSE_GFX11 alone changed 148 and 3293 respectively. Both arms and the full fast stack changed greedy token 2. Forward KLD on rows 1/2 was 0.013637/0.500006, 0.007433/0.393047 and 0.004674/0.358295 respectively. These diagnostics use the same-layout control and not the original 7400-slot reference. The new paired projection was disabled for all isolation runs.

## 2026-12-16 — Swift T1 reference fidelity and task latency

[Paired rows, input IDs, hashes and policy cases](bench-results/swift-recovery-20261216.json) on 5602aaade. Same Swift Qwen4 Heretic GSQ-RCO IQ3_XXS target, direct Q8_0 PLE, no MTP or LoRA. Retain reference expert placement and omit the drifting fast-stack options including HC fusion and chunked GDN. The 4110.75 tok/s stack remains unqualified. No default change.

Use Linux ROCm 10.2 display, clean subshell in a user systemd scope with MemorySwapMax=0. Source tools/swift_quality_t1.env for the candidate. For the control source only its lines preceding STRATA_PF_INJECT4 and set STRATA_PF_INJECT4=0. Use the same binary in both.

```bash
s=$HOME/models/heretic-iq3xxs
build-linux-gfx1101-q4lite/strata --pack "$s/pack-heretic-iq3xxs" --native "$s/heretic-iq3xxs-trunk40.gguf" \
  --ple-gguf "$HOME/models/qwen4-mix-s/Qwen4-35B-A3B-PLE-Q8_0.gguf" --ple-io direct \
  --expert-profile "$s/expert-profile-swift-heretic.bin" --expert-cache 6500 --expert-cache-per-layer \
  --resident-experts --kv int8 --spec 5 --suffix-draft 0 --mtp-max-t 1 --pcie-frac 1 --lookup-max-t 0 \
  --adapt-every 0 --adapt-swaps 0 --prefill 16384 --max-context 32768 --greedy \
  --prompt-cache 0 --conversation-cache-mib 0 --conversation-cache-slots 0 --conversation-spill-mib 0 --serve
```

For quality replace the last line with `--tokens-file INPUT --max-new 32`. Dump STRATA_LOGITS_DUMP to distinct tmpfs files in fresh processes. December 15 needle first 8193 IDs, Japanese and code each matched all 32 rows byte for byte, KLD 0. Diagnostic 8K 2187.99 → 2432.08 tok/s includes instrumentation. For retrieval omit dumps, use 32768 IDs, context 33792 and 64 new tokens. Candidate matched the earlier control's 64 IDs and all three codes, 2791.04 tok/s prefill in one run. Guard passed. Swapfile enabled but unused, zero pswpin/out, no unintended spill.

One server per arm, control first. Send `GEN 256 temperature=0 <comma-separated IDs>` alternating Japanese and code four times each, zero reuse and draft offers. Exclude first pair. Median decode 78.429 → 88.358 and 79.963 → 90.399 tok/s respectively. All paired ID hashes match. No sustained or record claim.

Then use GEN 384, special tokens enabled, template `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>`. Time through DONE excluding load, count all T records including emitted stop tokens. All 15 paired hashes identical, all stopped naturally. Both passed 13/15 on strata_task_bench_v1 Japanese (6/6 heuristic score ≥80 without hard flags), reasoning (6/6 score_reason) and three Python stdout predictions (1/3 exact using held_out.prefix plus trace_cases source). No generated code execution. Both emitted 2371 tokens. Total 40.373 → 36.673 s, median first token 299.762 → 278.226 ms.

Separate candidate server, ten additional Python predictions, same budget, alternating variant order by case. Strip trailing im_end and surrounding whitespace before exact matching. Plain → extra verification instruction before prefix gave 2 → 1 correct, 545 → 815 input tokens, 163 → 200 output tokens, 4.834 → 7.797 s total. Reject this prompt. No demonstrated task-quality improvement. Cases now used for diagnosis need fresh holdouts for adoption.

## 2026-12-16 — Native GGUF dense/head adapters with matched MTP

[Conversion and CLI](NATIVE_LORA.md) and [individual task records](bench-results/native-lora-20261216.json). Same 15 prompts, scoring, direct Q8_0 PLE, cache, executable and display cap as the Swift T1 entry. Original plain data reused from that entry. Fresh process per additional arm, experiment order Japanese-Fix MTP, Japanese-Fix plain, zero-scale MTP, original MTP, STEM MTP. One sweep, greedy GEN 384 with no prompt reuse. Time from request through DONE excludes loading and conversion. Decode rate divides committed tokens by summed server decode seconds. First conversion of Japanese-Fix zero scale overlapped part of the first MTP process, so timing differences between adapters need serial repeats.

Japanese-Fix scale 1 covered 24 dense projections and output.weight. Head subset size rose from 152.7 to 197.8 MiB. Original and Japanese-Fix both changed six output hashes between T1 and MTP on the same tasks. T1 and T3 differ in execution settings as well as drafting. No causal attribution to LoRA or to an earlier divergence. Zero scale and scale 1 on MTP differed in ten hashes with equal aggregate pass counts. A Super-LoRA r8 top12 attempt stopped at unsupported ssm_alpha, without publishing partial weights. STEM RFT v4 uses 12 attention projections. Its initial all-Q8 conversion failed at blk.11.attn_k. Preserving dense BF16 source format for canonical BF16 entries fixed the pack mismatch.

| Arm | Passed | Length stops | Output tokens | Total seconds | Accepted / offered | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| base_plain | 13/15 | 0 | 2371 | 36.673 | 0 / 0 | — |
| base_mtp | 10/15 | 2 | 2446 | 28.766 | 1319 / 2224 | 106.97 |
| zero_mtp | 10/15 | 2 | 2364 | 29.000 | 1253 / 2192 | 102.97 |
| fix_plain | 11/15 | 1 | 2272 | 36.974 | 0 / 0 | 71.45 |
| fix_mtp | 10/15 | 2 | 2356 | 27.714 | 1282 / 2118 | 108.74 |
| stem_mtp | 11/15 | 2 | 2274 | 25.848 | 1266 / 1986 | 114.35 |
| stem_plain | 10/15 | 1 | 2292 | 37.591 | 0 / 0 | 72.50 |

STEM plain ran last. No changes to defaults. No new KLD, Needle, long-run or independent task-quality qualification. MemorySwapMax=0, pswpin/out zero and no expert file traffic reported in measured requests. New target comparisons include quantization effects. The previous baseline lacks per-task decode_ms.

## 2026-12-16 — Native LoRA replay audit [Linux-ROCm10.2-display]

Retrospective on rx7800xt-opt at 36a14bcdd. **NEUTRAL**, OS-specific. No new GPU run. Same 15360 MiB cap, no peak VRAM sample, separate prefill rate or new gate results. [Replay file](bench-results/native-lora-replay-20261216.json) supplements [the seven arms](bench-results/native-lora-20261216.json). Source binary and suite hashes are in [the T1 record](bench-results/swift-recovery-20261216.json).

Reconstructed all 15 inputs from the recorded chat template, task suite and trace_cases with the Swift trunk tokenizer. Input lengths match, original input hashes were unavailable. Recovered output IDs from retained answer strings, including alternative token boundaries and truncated byte sequences. For every request, verified count and SHA-256 of the UTF-8 Python integer list representation against the original row. The 105 rows reference 58 unique sequences by sha. Positions count emitted tokens starting at one. No inference about causality follows from a hash mismatch alone.

| Prompt | Base | Japanese-Fix | STEM RFT v4 |
|---|---:|---:|---:|
| ja_01_tech_rdna3 | 18 | 19 | 18 |
| ja_02_daily_miyazaki | 14 | 14 | 10 |
| ja_03_business_email | 1 | 1 | 2 |
| ja_05_cjk_trap | 27 | 1 | 23 |
| reason_01_mod_exp | 7 | 7 | 7 |
| trace1 | equal | equal | 6 |
| trace2 | 1 | 1 | 5 |

All eight remaining prompts matched within each target. The two base token-one differences also occur with Japanese-Fix. All three targets change ID 220 to 16 at position 7 on reason_01_mod_exp. Start with these early differences before investigating longer continuations. The previously fixed 126th-token issue is separate evidence.

Adapter SHA-256 at conversion was 74452e42d6ed649655cab8750480180f82790af71e6c5d3cdbd3389bd3b4e0f7 for Japanese-Fix and fce81f2a180d900388ce4c2dc0c7e93be0cbd21cd004c4e8a5dce999a7134dba for STEM. The zero-scale Japanese-Fix output hash was a23267cc33c8dcc84f744ffd324a393d9fc933acb5d9a2c90c4bcbbd241f5ac8. Active artifact hashes are in [the conversion guide](NATIVE_LORA.md).

## 2026-12-16 — Swift short prompt width crossover [Linux-ROCm10.2-display]

At 3dfea0d12, same executable SHA-256 as swift-recovery-20261216.json. Direct Q8_0 PLE, IQ3_XXS original, 95K matched MTP, display 15360 MiB, explicit cache 6500 resolved to 7400 slots (8345 MiB). Peak VRAM unmeasured. Reproduce from a clean shell with the same build and local models.

```bash
systemd-run --user --scope -p MemorySwapMax=0 bash tools/swift_window_ab.sh
SUITE=all systemd-run --user --scope -p MemorySwapMax=0 bash tools/swift_window_ab.sh mwide
```

[Early crossover](bench-results/swift-window-early-20261216.json) used fresh servers with no prompt reuse, greedy GEN 384. Order p, m, m2, p2, mwide, narrow. One premature concurrent startup of mwide hit the VRAM guard and was discarded. Retried serially at unchanged cap. The second plain interval is excluded from timing comparisons. OS page cache was not flushed.

| --spec | --mtp-max-t | Arm | First IDs for email, trace2 | Modular arithmetic ID 7 | Entire sequences match |
|---|---|---|---|---|---|
|5|1|p, p2|2, 58|220|archived plain|
|3|3|m, m2|97155, 15|16|archived MTP|
|5|3|mwide|2, 58|220|archived plain|
|3|1|narrow|97155, 15|16|archived MTP|

All three first-row logit hashes grouped by --spec. Greedy emissions match argmax. The serial short read loop uses S = o.spec, independently of S_mtp. The three prompts feed 55, 53 and 42 tokens through this loop before first selection. Changing width alone reproduces the divergence without drafting. Internal numeric source still open.

[Full mwide replay](bench-results/swift-window-all-20261216.json) matched all 2371 IDs across 15 requests, implying the archived plain score 13/15 vs old MTP 10/15. Zero length stops vs two. A null first_diff means equality including length. 1290/2132 accepted, 5143.0 ms prompt and 21112.6 ms decode, 112.30 committed tok/s by summed DONE decode times. One diagnostic sweep with first-logit copies, reordered prompts, no speedup claim or independent quality gain.

32K screen used p then mwide with the same server arguments except context 33792, STRATA_LOGITS_DUMP in tmpfs instead of first-row dumps, GEN 64 temperature=0 on /tmp/swift-inj4/needle.ids (SHA-256 3c3cc036c95da9c91237372c858859d0aaed84fbe5d16ee0caee3f6d4f6d7d61). Strip five position-zero warmups, renumber LOGS, use bench_swift_q4lite.committed starting at 32767 with 25 rows, 25 vs 10 rounds and 0/0 vs 15/18 accepted/offered. Equal FP32 logits throughout, KLD 0. Both stopped after TQ-81736、OX-49215、SZ-63084 and im_end. Needle 3/3. Prompt 11717.7 vs 11767.3 ms, decode 377.1 vs 234.0 ms. Swap enabled but unused, pswpin/out zero, no expert file fetch during requests or unintended spill observed. Model reads at load and direct PLE separate. Guard PASS. No default change pending sustained testing.

## 2026-12-16 — Paired MTP QKV and LoRA target checks [Linux-ROCm10.2-display]

Base 19704b378. Same Swift trunk, direct Q8_0 PLE, greedy, 7400 actual expert slots, matched Q4_K draft, 95324 IDs, --spec 5 and --mtp-max-t 3. Display cap 15360 MiB. Peak VRAM and sustained latency unmeasured. Local Linux model files, tmpfs diagnostics and MemorySwapMax=0. No change to global defaults.

First, with the previous executable (7c6fbffa…), [STEM](bench-results/swift-window-stem-20261216.json) and [Japanese-Fix](bench-results/swift-window-fix-20261216.json) each matched their own archived plain reference for all 15 requests, 2292 and 2272 tokens respectively. Each hit one length limit. This restores the corresponding scores of 10 and 11, both below the original target's 13. No adapter adoption. Build overlapped part of the diagnostic, so exclude timings.

The new two-step graph passes query readiness independently from each front to its tail. Single-row native Q8_0 K/V/Q can share one launch, retaining the selected-row projection for multi-row catch-up. Trials are keyed by catch-up width and leg. The receipt requires actual draft publication. Used gfx1101 HIP binary aaa9df688cb0107fa9c1c6744b4e4da8e0e563f162ca34bbc1d84d2994d0f2a5. Both runs used direct residuals and round chaining. No dumps. [Candidate](bench-results/swift-pair-qkv-1-20261216.json) ran first, then [control](bench-results/swift-pair-qkv-0-20261216.json). Both 2371 tokens, 1290/2132 accepted and identical per-case IDs versus archived plain. Summed decode 21068.6 vs 21173.2 ms (112.54 vs 111.98 committed tok/s). Faster on 8/15 requests. NEUTRAL, a single pair cannot establish a gain.

[Transfer check](bench-results/swift-transfer-20261216.json) used the new binary and a separate [12-question set](../tools/swift_transfer_cases.json) fixed before generation. Context 33792, 32K needle first then short requests, GEN 64, minimal template as in the historical Swift benchmark. Process order paired base, STEM, Japanese-Fix, then plain Japanese-Fix, STEM, base. For each target the paired run matched its own plain run on all 13 outputs. Committed needle logits matched exactly for all 25 positions in each pair, KLD 0, Needle 3/3, guard PASS. Rejected rows excluded via bench_swift_q4lite.committed. All 78 requests had zero expert file blob reads, pswpin/out stayed zero. Transfer strict exact answer after removing stop and surrounding whitespace scored 1/12 for each, with 7/6/5 length stops for base/Fix/STEM. A correct answer embedded in extra prose fails this format test. No generated code executed. Cases are now diagnostic.

Reproduce in a clean environment on the owner machine. Each transfer run leaves about 2 GiB of raw dumps in its printed tmpfs directory.

```bash
for t in stem fix; do
  TARGET=$t SUITE=all systemd-run --user --scope -p MemorySwapMax=0 bash tools/swift_window_ab.sh mwide
done
for q in 1 0; do
  PAIR_QKV=$q SUITE=all systemd-run --user --scope -p MemorySwapMax=0 bash tools/swift_window_ab.sh mwide
done
for t in base fix stem; do
  TARGET=$t SUITE=transfer systemd-run --user --scope -p MemorySwapMax=0 bash tools/swift_window_ab.sh
done
SUITE=effort systemd-run --user --scope -p MemorySwapMax=0 bash tools/swift_window_ab.sh
```

[Effort turn A/B](bench-results/swift-effort-20261216.json) on [12 different cases](../tools/swift_effort_cases.json) with the original target and paired QKV. One server, no reuse, alternating order per case. The GGUF template explicitly emits a system turn saying “Reasoning effort is set to off.” before the user. The archived minimal template omitted this turn. Adding it changed strict passes from 1 to 2 (ja5 gained, ja7 retained), length stops 6 to 4, prompt tokens 482 to 638 and output tokens 412 to 349. Prompt plus decode time from DONE increased from 6384.9 to 6462.1 ms. No exact math/code successes. Zero swap and no expert file reads during requests. Check formatting separately from numerical correctness on future tasks. This small comparison does not establish general improvement.

## 2026-12-16 — Linux display board measurements interrupted by owner

LoRA excluded. At 3ff737186, [pinned Swift assets](bench-results/swift-pin-20261216.json), unmodified executable aaa9df68…, direct Q8_0 PLE, plain greedy 64, 15360 MiB, MemorySwapMax=0. For reproducibility use docs/SWIFT_Q4LITE_AB.md with --inplace-receipt docs/bench-results/swift-pin-20261216.json --receipt-root "$HOME/models" --mtp-expert-layout q4-k --uniform-slot-budget 5400 --expert-cache-slots 6160 --max-new 64 --scratch-dir /dev/shm. First 8192 IDs of the December 32K needle (8191 prefilled). Each registered arm uses its own control. Some build activity overlapped, exclude any promotion claim.

- [gdn-conv-bundle](bench-results/gdn-conv-bundle-20261216.json) AB BA AB, 30 layers witnessed. Median 2335.58 → 2334.66 tok/s, TTFT 7100.5 → 7221.6 ms. No gain. 64 matching IDs, max KL 0 on eight quality rows. Peak sampled card usage 14582980608 bytes at 200 ms intervals (rounded up to 13908 MiB). No swap or expert spill. Needle not run.
- [moe-route-wave8 incomplete](bench-results/moe-route-wave8-partial-20261216.json) 8 quality rows KL 0. Runner saved 1-A only. After stopping the queue the active 1-B process drained (2247.18 tok/s in stdout) without runner validation. No speed conclusion. Repeat from scratch. [lm-kv-reuse](bench-results/lm-kv-reuse-plan-20261216.json) dry-run only. Use full 32768 IDs, --kv-resident 8192 --max-context 40960.
- [Initial HIP tests](bench-results/hip-parity-before-20261216.txt) 30 passed, 1 HC Down skipped (no applicable tuning), 2 failed. Fused QSA gate differed at Q8_1 sum byte 19082 (172 vs 171) and 2954 (180 vs 192). Added an AMD register barrier before reduction. Rebuilt verify_parity --selftest --require-gate passed both STRATA_QSA_GATE_WAVE32=0 and 1 with STRATA_Q81_VEC4=1 STRATA_QSA_GATE_Q8=1, six fused cases each. No tolerance change. Restored missing BF16 wave declaration and built test targets 75–134. Expanded suite and relink of strata with the fix still pending. 119 runner tests passed.

## 2026-12-16 Session 4 — Zero-Duplicate In-Place Q6_K Head, `ROCm/plasm`-Inspired 2-Bit Lloyd-Max `head_screen` (1 KiB LDS LUT + Exact Q6_K Top-256 Rescore) & 100% ALL-RESIDENT (`10,240/10,240`) on Linux Display (`15360 MiB`, `COMPUTE`)

Base `705f45635` (QSA rounding fix relinked and verified 9/9 HIP parity tests PASS, `verify_parity --selftest --require-gate` PASS on `STRATA_QSA_GATE_WAVE32=0/1`), Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101`, `manual` + `pp_power_profile_mode=5 COMPUTE`), display on RX 7800 XT (`STRATA_HIP_SAFE_CAP_MIB=15360`), `MemorySwapMax=0`, `SWAP: 0 0` (0-SSD PASS). Assets: Swift Qwen4 Heretic `GSQ-RCO-IQ3_XXS` single-GGUF trunk + direct `PLE-Q8_0` + `mtp-heretic` (`--mtp-q4 head`, `draft_vocab_ja_code_95k.bin`, `--spec 3 --suffix-draft 3`, no LoRA), inputs `/tmp/swift-inj4/{code,ja,needle}.ids`.

### 1. 21-Arm Decode/Spec Screening & `rank_direct` Fixed-Slot A/B
- Screened 21 implemented Decode/Spec arms (`mmvf_tile2`, `mmvf_index_kq`, `qsa_gate_q8`, `qfuse_hc`, `hc_split_0`, `q6_head_reduce`, `rdna_q6k_v2`, `fetch_rebase`, `fuse_wait`, `fuse_hits`, `mtp_compact_bind`, `mtp_share_q81`, `mtp_pair_qkv`, `mtp_multi_copy`, `gdn_fuse_history`, `gdn_commit_factors`, `one_token_commit`, `terminal_verify_commit`, `qsa_prefix_compact`, `qsa_wave_rank`).
- **Adopted opt-in winners (100% bit-exact at fixed `--expert-cache 8400` = `9,600` per-layer slots, PCIe `0.05/0.12`):**
  - `STRATA_FETCH_REBASE=1`: Code `163.47 → 165.01 tok/s` (`+0.94%`), JA `128.21 → 129.49 tok/s` (`+1.00%`).
  - `+ STRATA_FUSE_HITS=1 STRATA_MOE_RANK_DIRECT=1`: Code `161.63 → 163.94–165.76 tok/s` (`+1.43%`, bit-exact `5aa91c8f5d6e`), JA `127.73 → 129.32–130.16 tok/s` (`+1.25%`, bit-exact `584ddaecaa0a`).
- **Rejected (neutral or slower):** `rdna_q6k_v2` (`-4.59%`), `mtp_compact_bind` (`-1.51%`), `mtp_pair_qkv` (`-1.49%`), `terminal_verify_commit` (`-1.40%`), `mtp_multi_copy` (`-1.27%`), `one_token_commit` (`-1.21%`), `device_plan` + `rank_direct` triple (`164.56 / 128.89` vs `165.76 / 130.16`, `resident_plan` kernel overhead exceeded `wait_copy_i32` saving at 9,600 slots).

### 2. VRAM Breakthrough (`-659.2 MiB` LM Head) → 100% ALL-RESIDENT (`10,240 / 10,240`, `PCIe 0.00/L`)
- Root-caused the `4,196 MiB` non-expert VRAM footprint: `STRATA_Q6_PACKED=1` duplicated `output.weight` (`397.9 MiB × 2 = 795.8 MiB`), blocking `10,240/10,240` all-resident experts by `294 MiB`.
- **Implemented & Lean 4 Verified (`proofs/lean/StrataOptProofs.lean`, Theorems 14–16, 0 errors):**
  1. **`STRATA_Q6_PACKED_INPLACE=1`** (`engine/src/kernels/cuda/native_mmvq_packed.cuh`, `native_head.cpp`, `generate.cpp`): defers Q6_K head packing until after `mtp.bind()` and packs in place (`+1024 B` pad, **saves `397.9 MiB` VRAM**, 100% bit-exact).
  2. **`STRATA_HEAD_SCREEN_2BIT=1`** (`engine/src/kernels/cuda/head_screen_2bit.cu`, inspired by `ROCm/plasm` Lloyd-Max 2-bit `head_screen`): keeps exact Q6_K `output.weight` (`397.9 MiB`) in pinned mapped host memory (`0 MiB` VRAM) and builds a `136.6 MiB` GPU 2-bit Lloyd-Max screen (`group=64`, **total `-659.2 MiB` VRAM saved**). Stage 1 reads `x_q8_1` directly in shared memory with a **1 KiB LDS `s_lut[256]`** (1 lookup = 4×int8 packed for RDNA3 `v_dot4_i32_i8` / `__builtin_amdgcn_sudot4`); Stage 2 runs a zero-sort 256-bucket max (`5.1 us`); Stage 3 rescores the 256 candidates with exact Q6_K×Q8_1 (`53.6 us`) + argmax (`3.8 us`).

### 3. Real-Hardware 3-Run Median & 32K Needle 3/3 Results (Ubuntu Display `15360 MiB`, `COMPUTE`)

| Benchmark (`--spec 3`, `--expert-cache 10240 --expert-cache-per-layer`, `HEAD_SCREEN_2BIT=1`) | Session 4 Base (`705f45635`) | **Session 4 New Record** | Delta | Parity / Gate |
|---|---:|---:|---:|---|
| **Code Spec 256 tok** (`--prefill 8192 --max-context 16384`, 3-run median) | `163.11 tok/s` (`auto`) / `161.63` (`9600`) | **`180.68 tok/s`** (`166.03 / 180.68 / 181.18`, peak **`181.18`**) | **`+10.8%`** (`+17.57 tok/s`) | 3/3 identical hash `a35687824c45`, `PCIe 0.00/L`, `1,278 MiB` free |
| **JA Spec 256 tok** (`--prefill 8192 --max-context 16384`, 3-run median) | `137.36 tok/s` (`auto`) / `127.73` (`9600`) | **`156.44 tok/s`** (`156.24 / 156.46 / 156.44`, peak **`156.46`**) | **`+13.9%`** (`+22.5%` vs `9600`) | 3/3 identical hash `e83f823436ef`, `PCIe 0.00/L`, `1,278 MiB` free |
| **32K Needle 3/3** (`32,767 tok`, `--prefill 16384 --max-context 33792`, 64 tok) | Prefill `4,079.4`, Decode `102.30 tok/s` (`PCIe 1.77/L`) | Prefill **`4,079.5 tok/s`**, Decode **`130.40 tok/s`** (`PCIe 0.00/L`) | **Decode `+27.5%`** (`+28.10 tok/s`) | **Needle `3/3 PASS`** (`TQ-81736`, `OX-49215`, `SZ-63084`), `SWAP 0 0` |

- **CI & Formal Verification:** `~/.elan/bin/lean proofs/lean/StrataOptProofs.lean` (**16 theorems, 0 errors**), `python3 tools/ci_hardware_free_all.py --quick` (**8/8 PASS**).
- **Remaining Gap to First-Target Spec (`260` plain / `1,000` spec / `12,000` 8K prefill / `1M` ctx):** Spec decode reached `180.68 tok/s` Code / `156.44 tok/s` JA (5.5× below `1,000 tok/s`; 1-layer `mtp-heretic` plateaus at `~2.44 tok/rnd`, requiring multi-step DFlash2 `B=8` drafter as proven at `445–535 tok/s` in `ROCm/plasm`, plus iGPU headless `15872 MiB` so full 32K+ context keeps `>1,500 MiB` free VRAM).

## 2026-12-16 Session 5 — Zero-LUT/Zero-Spill `head_screen_2bit`, Multi-WGP Parallel `router_top10_resident_plan`, `72`-Block LDS-Safe `rdna_gr_bf16_fused`, Low-VGPR `native_gu_fused` (`OCC=4`) & DFlash2 Bring-Up → **`194.44 tok/s` Code / `168.65 tok/s` JA** (100% Bit-Exact) on Linux Display (`15360 MiB`, `COMPUTE`)

Base `d84d2d5b5`, Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101`, `manual` + `pp_power_profile_mode=5 COMPUTE`), display on RX 7800 XT (`STRATA_HIP_SAFE_CAP_MIB=15360`, idle VRAM `747.4 MiB`), `MemorySwapMax=0`, `SWAP: 0 0` (`0-SSD PASS`). Assets: Swift Qwen4 Heretic `GSQ-RCO-IQ3_XXS` single-GGUF trunk + direct `PLE-Q8_0` + `mtp-heretic` (`--mtp-q4 head`, `draft_vocab_ja_code_95k.bin`, `--spec 3 --suffix-draft 3 --lookup-max-t 0`, no LoRA), inputs `/tmp/swift-inj4/{code,ja}.ids`.

### 1. Pure-GPU Structural Kernel Upgrades (All Opt-In, 100% Bit-Exact, Lean 4 Verified Theorems 17–22)
1. **Zero-LUT, Zero-Bank-Conflict, Zero-Spill `head_screen_2bit.cu`** (`STRATA_HEAD_SCREEN_2BIT=1`, Lean 4 Theorem 17):
   - Replaced `s_lut[256]` + 16-way bank-conflicted `s_xqs[T][512]` with byte-striped 2-bit codes `q ∈ {0,1,2,3}` representing `(2*q - 3) ∈ {-3,-1,+1,+3}`, decoded via `(word >> (2*k)) & 0x03030303u` directly into RDNA3 `sudot4`, NT loads, register-hoisted `T <= 2`, transposed bank-conflict-free LDS `s_xqs[T][16][32]` for `T = 3..8`, two-half unpack (eliminating `48 B` flat-scratch spill at `T=3`), `maxT = 8`, and configurable `STRATA_HEAD_SCREEN_TOPK=256|512`.
   - `rocprofv3`: `head_screen_2bit_p1_kernel<3>` dropped **`821.2 us → 331.7 us` (`2.48× faster`, `-489.5 us/rnd`)** before zero-spill cleanup; `K=256` and `K=512` gave identical output hashes (`a35687824c45` / `e83f823436ef`).
2. **Multi-WGP Parallel `router_top10_resident_plan`** (`STRATA_FUSE_ROUTER_PLAN=1`, `router_top10.cu` + `verify_record_ffn.inl`, Lean 4 Theorems 18 & 20):
   - Fused `router_top10_w32_256` + `resident_plan` into a single launch (`-40` launches/rnd), launching `gridDim.x = n_tokens` blocks (`NT = 256`) so all `T` tokens evaluate exact FP64 `exp(double)` in parallel across distinct WGPs (`3×` faster FP64 exp at `T=3`), with agent-scope `ACQ_REL` self-resetting last-block arrival counter running `resident_plan`.
3. **LDS-Safe Persistent Co-Resident BF16 HC Fused Down+Up** (`STRATA_GR_BF16_FUSED=1`, `rdna_gr.cu`, Lean 4 Theorems 19 & 22):
   - Fused `rdna_gr_down` + `grid_barrier_bounded` + `rdna_gr_up` (`-81.6` inter-kernel barriers/rnd).
   - Fixed RDNA3 `T=4` LDS co-residency (`16,512 B` → `16,896 B` aligned → `lds_per = floor(65536 / 16896) = 3` blocks/CU, `(30 - 6) * 3 = 72` co-resident blocks with `6 WGPs` compositor margin), eliminating `T=4` persistent-barrier stalls (DFlash2 `conf0.35_cap4` recovered `42.22 → 155.99 tok/s`, `3.69×`!).
4. **Low-VGPR MoE Fused Gate+Up+SwiGLU+Q8 (`STRATA_EXP_MODE_DEC=8`, `STRATA_GU_FUSED_OCC=4`) + Fused GDN History Commit (`STRATA_GDN_FUSE_HISTORY=1`)**:
   - Extended `MIN_BLOCKS=3|4` launch bounds in `iq_kernels.cu` to `TG = 16, 17, 21 (IQ3_S), 22 (IQ2_S)` (formerly `v=192..208` at `MIN_BLOCKS=2`).
   - Added `STRATA_GDN_FUSE_HISTORY=1` alongside `STRATA_GDN_ROLLING_COMMIT=1` so all 30 GDN layers commit state + conv history in batched kernels.

### 2. Real-Hardware 3-Run Median & Diagnostics (Ubuntu Display `15360 MiB`, `COMPUTE`, `Idle VRAM 747.4 MiB`)

| Benchmark (`--spec 3 --suffix-draft 3`, `10,240/10,240` ALL-RESIDENT, `SWAP: 0 0`) | Session 4 Record (`d84d2d5b5`) | **Session 5 Record (Phase 5B)** | Delta vs Session 4 | Parity / VRAM |
|---|---:|---:|---:|---|
| **Code Spec 256 tok** (3-run median, bit-exact) | `180.68 tok/s` (peak `181.18`) | **`194.44 tok/s`** (`194.68 / 194.23 / 194.44`, `12.42 ms/rnd`) | **`+7.62%`** (`+13.76 tok/s`) | 3/3 bit-exact `a35687824c45`, `1,277 MiB` free |
| **JA Spec 256 tok** (3-run median, bit-exact) | `156.44 tok/s` (peak `156.46`) | **`168.65 tok/s`** (`168.65 / 168.40 / 168.84`, `12.34 ms/rnd`) | **`+7.80%`** (`+12.21 tok/s`) | 3/3 bit-exact `e83f823436ef`, `1,273 MiB` free |
| **DFlash2 Q4 (`RadixArk/Qwen4-35B-A3B-Dflash2`, `dflash2-q4.df2p`)** | — | **`155.99 tok/s`** (`cap4`, `12.82 ms/rnd`) / **`158.55 tok/s`** (`cap6`, `13.68 ms/rnd`) | `3.69×` vs pre-LDS-fix `42.22` | `hash=ed887c64d879`, `392 MiB` drafter VRAM (`-254 MiB` vs MTP) |

### 3. Confirmed Opt-In / Rejections from Session 5 (Do Not Enable by Default on Display Mode)
- **`STRATA_HC_EXACT_Q8_FUSED=1`** (Lean 4 Theorem 21, exact Q8_0 fused HC Down+Up, `-300 MiB/rnd` GDDR6 reads): **100% bit-exact** (`a35687824c45` / `e83f823436ef`, `T3_regs=123`, `T3_lds=12392`, 0 stalls), **but mirror mode (`+340 MiB` VRAM, free `1,277 → 936 MiB`, card `15,809 MiB`) triggered GTT paging and regressed to `175.05 / 151.52 tok/s`**. Keep opt-in / OFF on display mode until compact mode (`-150 MiB` net VRAM) or headless iGPU (`15872 MiB`).
- **`STRATA_RDNA_KQ_ALL=1`**: Single-run Code hit `202.12 tok/s` (`1266.6 ms`, hash `059ffa2299f8`, `101` rounds), **but per-round latency was slower (`12.54 ms/rnd` vs bit-exact `12.42 ms/rnd`)** because it disabled `native_mmvq_fused`, and JA regressed on trajectory drift (`149.95` vs `153.36`). Keep OFF.
- **`STRATA_GDN_VERIFY_RDNA3=1`**: Non-exact FMA order drifted JA from `124 → 135` rounds (`-7.2%`). Keep OFF.
- **`STRATA_HIP_ROUTER_FAST_EXP=1` / `STRATA_HIP_ROUTER_LOGIT_FIRST=1` / `STRATA_EXP8_DYN_LDS_NT=1`**: Trajectory drift or slower (`-1.9%` to `-8.1%`). Keep OFF.

- **Repro Env (Session 5 Best Bit-Exact Stack):**
  `STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_HIP_GRAPH=1 STRATA_VRAM_FIT_MODE=cap STRATA_PREFILL_CPU_SHARE=0 STRATA_SH_STREAM=1 STRATA_EXP_MODE_DEC=8 STRATA_DECODE_MEGA_FUSE=1 STRATA_QSA_DECODE_PERMLANE=1 STRATA_GDN_STATE_VEC2=1 STRATA_FUSE_DENSE_PROJ=1 STRATA_MTP_Q4_PACKED=1 STRATA_GDN_ROLLING_COMMIT=1 STRATA_GDN_FUSE_HISTORY=1 STRATA_GU_LDS_LOWVGPR=2 STRATA_GU_FUSED_OCC=4 STRATA_FETCH_REBASE=1 STRATA_FUSE_HITS=1 STRATA_MOE_RANK_DIRECT=1 STRATA_HEAD_SCREEN_2BIT=1 STRATA_FUSE_ROUTER_PLAN=1 STRATA_GR_BF16_FUSED=1` (plus `STRATA_PF_*` prefill switches).
- **CI & Formal Verification:** `~/.elan/bin/lean proofs/lean/StrataOptProofs.lean` (**22/22 theorems PASS, 0 errors, 0 `sorry`**), `python3 tools/ci_hardware_free_all.py --quick` (**8/8 PASS**).
- **Remaining Gap to First-Target Spec (`260` plain / `1,000` spec / `12,000` 8K prefill / `1M` ctx):** Spec decode reached **`194.44 tok/s` Code / `168.65 tok/s` JA** (`12.34–12.42 ms/rnd`, `5.14×` below `1,000 tok/s`). Next session must run pending **32K Needle 3/3**, **Plain `T=1` decode** (`--spec 5 --suffix-draft 0 --mtp-max-t 1` without `--mtp`), **18-task quality evaluation** (`tools/task_quality_harness.py`), fresh **`rocprofv3`** trace, then test **Heretic/Agent-matched DFlash2 drafters** (`dari-ai/Qwen4-35B-A3B-DFlash2-Agent` / `BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2`), **Compact Exact-Q8 HC Up** (`-150 MiB` net VRAM), **8K prefill**, and **headless iGPU (`15872 MiB`)**.

## 2026-12-17 Session 6 — HEAD (`33e1e530b`) Build Fixes, NT Streaming Load Recovery, `head_screen_2bit` `T <= 8`, & `T=1..6` Fused Compact Exact-Q8 HC Up → **`226.83 tok/s` (peak `230.27`) Code / `174.30 tok/s` (peak `177.91`) JA** on DFlash2 Q4 (Linux Display `15360 MiB`, `COMPUTE`)

Base `33e1e530b` (34 external commits after `e68bcc443` including R44–R60 and upstream 0.2.33 DFlash2 tap fix `6b4b23430`), Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101`, `manual` + `pp_power_profile_mode=5 COMPUTE`), display on RX 7800 XT (`STRATA_HIP_SAFE_CAP_MIB=15360`, idle VRAM `~992 MiB`), `MemorySwapMax=0`, `SWAP: 0 0` (`0-SSD PASS`), `10,240/10,240` ALL-RESIDENT (`PCIe 0.00/L`).

### 1. Root-Cause Fixes & Structural Upgrades
1. **HIP Build Fixes (`33e1e530b`):** Fixed two R56–R60 compile errors on ROCm 10.2 (`verify_record.inl:619` `const auto* const up_fp16_p` → `const bool up_fp16_p`; `prefill_init.inl:661` shadowing `const bool off` → `batch_off`).
2. **`rocprofv3` Regression Audit (S5 `e68bcc443` vs unfixed HEAD `33e1e530b`):** Strict alternating 3-run A/B exposed `-2.23%` Code (`193.99 → 189.67`) / `-2.37%` JA (`167.35 → 163.38`) regression on MTP. `rocprofv3` proved HEAD had **`-250 us/r` real wins** (`bf16_f32_mmvf_rows` DPP `-110 us/r`, `native_gu_fused<21>` `-53 us/r`, `rdna_kq` `-24 us/r`, `head_screen_2bit` `-24 us/r`, `native_mmvq` `-22 us/r`) masked by **`+310+ us/r` regression** from R44–R51 removing `__builtin_nontemporal_load` in `>64 MiB` streaming weight kernels (`rdna_gr_bf16_fused` `+174.3 us/r` + MALL eviction across `native_small_mmvq`, `down_lds`, `gdn`).
3. **Restored Aligned NT Streaming Loads (`rdna_gr.cu`, `mtp_q4_packed.cuh`, `head_screen_2bit.cu`, `dflash2_kernels.cuh`):** Recovered MTP per-round latency to **`12.18–12.29 ms/r`** (`-0.18 to -0.24 ms/r` faster than Session 5!) and cut DFlash2 `gemm4_rows_kernel` **`611.3 → 450.1 us/r` (`-26.4%`)**.
4. **Fixed `head_screen_2bit` `HT <= 6` → `HT <= 8` (`verify_record_post.inl:512`):** Eliminated the **`6,951.6 us/r` (`-7.0 ms/r`)** PCIe fallback cliff on `T=7..8` (`DF2 cap8` Code jumped **`147.05 → 208.74 tok/s` (`+41.9%`)**).
5. **Extended `STRATA_HC_MTP_COMPACT_Q8=1` (`-150 MiB` net VRAM, `ΔKLD=0`) to DFlash2 (`generate_cli.hpp:268`) & Fused `rdna_gr_bf16_fused` for `T=1..6` (`rdna_gr.cu`, per-`T` LDS-safe blocks: `72` for `T<=5`, `48` for `T=6`):** Cut `T=6` HC **`1,603.9 → 1,420.4 us/r` (`-183.5 us/r`)**, lifted Plain `T=1` Compact Q8 **`113.14 → 115.84 tok/s`** (`free=2,128 MiB`), and lifted DFlash2 `cap6` to **`226.83` median (peak `230.27`) Code / `174.30` median (peak `177.91`) JA** with **`1,652–1,668 MiB` free VRAM**.

### 2. Real-Hardware Verified Results (Linux Display `15360 MiB`, `COMPUTE`, `SWAP: 0 0`)

| Benchmark (`10,240/10,240` ALL-RESIDENT, `PCIe 0.00/L`) | Session 5 (`e68bcc443`) | **Session 6 Verified Result** | Free VRAM | Parity / Gate |
|---|---:|---:|---:|---|
| **DFlash2 Q4 `cap6` Code (`conf=0.35`, 3-run median)** | `187.59 tok/s` | **`226.83 tok/s`** (peak **`230.27`**, `15.44–15.67 ms/r`, `tpr=3.60`) | **`1,668 MiB`** | 3/3 exact `61bcc77b1d8b` (`+16.7%` vs S5 MTP, `+40.9%` vs Win11) |
| **DFlash2 Q4 `cap6` JA (`conf=0.45`, 3-run median)** | — | **`174.30 tok/s`** (peak **`177.91`**, `12.51–12.77 ms/r`, `tpr=2.25`) | **`1,668 MiB`** | 3/3 exact `c67eb09961d5` (`conf=0.35`: med `170.71`, peak `174.25`) |
| **DFlash2 Q4 `cap8` Code / JA** | — | **`208.74`** / **`173.80 tok/s`** (`+41.9%` vs pre-fix `147.05`) | **`1,644–1,660 MiB`** | `HT <= 8` `head_screen_2bit` active |
| **MTP `spec 3` Code / JA (`CQ8F`, 3-run median)** | `193.99` / `167.35` (`12.45/12.44 ms/r`) | **`194.74`** (peak `194.94`, **`12.27 ms/r`**) / **`167.85`** (**`12.18 ms/r`**) | **`1,458 MiB`** | `+150 MiB` VRAM, `-0.18 to -0.24 ms/r` faster/round |
| **Plain `T=1` Decode Code / JA (`CQ8F` + `FUSE_DENSE_T1=1`)** | `115.80` / `115.16` | **`115.84`** (`8.63 ms/tok`) / **`115.52`** (`8.66 ms/tok`) | **`2,112–2,128 MiB`** | Exact hash match, `+150 MiB` VRAM |
| **32K Needle 3/3 (MTP / DFlash2 `cap6`)** | `130.40` (S4) | Prefill **`3,799.1–3,799.9`**, Decode **`136.38`** (MTP) / **`135.59`** (DF2) | **`1,264 / 1,448 MiB`** | **3/3 PASS** (`dd47845c8bde`, exact) |
| **8K Fresh Prefill (`PF_GDN_AB=1 + PF_QSA_INDEX_TAIL=1`)** | `3,603.5 tok/s` | **`3,783.5 tok/s`** (chunk **`3,992.4 tok/s`**, **`+5.0%`**) | **`1,338+ MiB`** | Exact hash `c4f97c749cfd` |
| **18-Task Quality Harness (`STRATA_HEAD_SCREEN_2BIT=1`)** | `16/18 GOLD` (`93.3`) | **`16/18 GOLD`** (`ja_score = 96.7 ≥ 93.3`, MTP wall `32.69 → 24.44s`) | — | Quality gate PASS |

### 3. Confirmed Neutral / Rejected Opt-Ins Screened in Session 6 (Keep OFF)
- **`STRATA_HC_EXACT_Q8_FUSED=1` (Exact-Q8 Down + Compact Up, `+20 MiB` net VRAM):** Even without GTT paging (`free = 1,482–1,958 MiB`), consistently slower than BF16 Down + Compact Up across all 6 cases (`115.84 → 115.13`, `194.68 → 191.51`, `230.27 → 223.95`, `174.25 → 173.47`) because Exact-Q8 Down unpack is VALU-bound on RDNA3. Keep OFF.
- **`STRATA_MMVQ_NT_WEIGHTS=1` (`rdna_mmvq.cu` unaligned K-quant dense projections):** `-0.3 to -1.1 tok/s` across T=1, MTP, DF2. Keep OFF.
- **`STRATA_GDN_STATE_VEC4=1`**, **`STRATA_HEAD_SCREEN_WAVE_RESCORE/WAVE_PICK/X_CACHE=1`**, **`STRATA_GR_FUSED_BLOCKS=60/90`**, **`STRATA_DF2_GEMM_TC=1`**, **`STRATA_PLE_BATCH_PREFETCH=1`**, **`STRATA_VERIFY_EARLY_PLE_FLAG=1`** (`-0.47 ms/r`), **`STRATA_PF_GEMM=0`** (`1,668 tok/s`): neutral or slower. Keep OFF.
- **CI & Formal Verification:** `~/.elan/bin/lean proofs/lean/StrataOptProofs.lean` (`LEAN_OK`, 22/22 theorems), `python3 tools/ci_hardware_free_all.py --quick` (`8/8 PASS`).
- **Remaining Gap to Theoretical-Limit Spec (`260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx`):** Plain `T=1` `115.84 tok/s` (`2.24×` gap), Spec `226.83` (peak `230.27`) Code / `174.30` (peak `177.91`) JA (`4.41×` gap), 8K Prefill `3,783.5 tok/s` (`3.17×` gap). Next highest-leverage fronts: (1) Heretic/Agent-matched DFlash2 drafters (`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`, `BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2` to push `tpr` `3.60 → 5.0+` = `300–450+ tok/s`), (2) 8K Prefill top-4 kernels (`native_h11p` `494.5 ms`, `pfg::kernel_bk64` `385.7 ms`, `gr_upmix+norm+hcdown` `378.0 ms`, `prompt_attn_wmma` `250.8 ms`), (3) `server.py` DFlash2 enablement for Qwen4 Swift, and (4) headless iGPU (`15872 MiB`) + native 1M context.

## 2026-12-17 Session 6B — Community DFlash2 Drafter Campaign (`RadixArk Q8`, `dari-ai Agent Q4/Q8`, `BlackwellBoy BE`), `serve/server.py` Swift DFlash2 + `--serve` Compact Q8 HC Up → **`234.73 tok/s` Code / `187.39 tok/s` JA / `154.74 tok/s` 32K Needle / `16/18 GOLD` (`ja_score 98.3`, `175.7 tok/s` End-to-End)**

Base `ead57ae9f`, Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101`, `COMPUTE`, Display `15360 MiB`), `MemorySwapMax=0`, `SWAP: 0 0` (`0-SSD PASS`), `10,240/10,240` ALL-RESIDENT (`PCIe 0.00/L`) in CLI and `10,174–10,191` slots in `--serve`.

### 1. Serve & Packaging Changes
1. **`terminal/strata_control/drafting.py`:** Allowed explicit user-configured `--draft dflash2 --draft-model <existing.df2p>` when `"drafting": "dflash2"`, enabling `serve/server.py` (and Desktop/18-task harness) to run verified Swift Qwen4 DFlash2 packs without falling back to MTP/Plain.
2. **`engine/src/program/generate.cpp:6184`:** Enabled `STRATA_HC_MTP_COMPACT_Q8=1` (`-150 MiB` VRAM, `T=1..6` fused Compact Q8 HC Up) for single-request `--serve` (`batch == 0`), expanding `--serve` auto expert cache to `10,174–10,191` slots with `734–742 MiB` free VRAM.
3. **Downloaded & Packed Community DFlash2 Drafters (`~/models/heretic-iq3xxs/`):**
   - `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` → `dflash2-agent-q4.df2p` (`213 MiB`), `dflash2-agent-q8.df2p` (`515 MiB`)
   - `BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2` → `dflash2-be-q4.df2p` (`213 MiB`)
   - `RadixArk/Qwen4-35B-A3B-Dflash2` → `dflash2-q8.df2p` (`515 MiB`, BF16 selector), `dflash2-q8-selq4.df2p` (`341 MiB`, Q4 selector), `dflash2-q4.df2p` (`213 MiB`)

### 2. Real-Hardware 3-Run Median & 18-Task Quality Gate Results (`cap6`, `conf=0.35`, `SWAP: 0 0`)

| Drafter Pack | Code CLI (`10,240`, 3-run med) | JA CLI (`10,240`, 3-run med) | 32K Needle 3/3 | 18-Task Quality (`--serve`) | End-to-End `eff tok/s` (`wall`) |
|---|---:|---:|---:|---|---:|
| **`RadixArk Q8` (`dflash2-q8.df2p`, BF16 sel)** | **`234.73 tok/s`** (peak **`235.45`**, `tpr=3.75`, `1366M` free) | `171.93 tok/s` (`tpr=2.32`) | **`132.73 tok/s`** (**3/3 PASS**) | **`16/18 GOLD`** (**`ja_score=98.3`** vs `93.3` base!) | **`175.7 tok/s`** (**`20.70s`**, `+57.6%` vs base) |
| **`dari-ai Agent Q4` (`dflash2-agent-q4.df2p`)** | `213.27 tok/s` (`tpr=3.12`) | **`187.39 tok/s`** (peak **`187.74`**, `12.86 ms/r`, `tpr=2.42`, `1668M` free) | **`136.91 tok/s`** (**3/3 PASS**) | **`16/18 GOLD`** (**`ja_score=96.7`**) | **`175.3 tok/s`** (`21.32s` / `CQ8 21.06s`) |
| **`RadixArk Q4` (`dflash2-q4.df2p`)** | **`226.83 tok/s`** (peak **`230.86`**, `tpr=3.60`, `1668M` free) | `170.71` (`conf=0.45`: `174.30`) | **`135.59 tok/s`** (**3/3 PASS**) | **`16/18 GOLD`** (`ja_score=95.0–96.7`) | **`175.7 tok/s`** (`21.21s`, `10,191` slots) |
| `dari-ai Agent Q8` (`dflash2-agent-q8.df2p`) | `212.35 tok/s` (`tpr=3.28`) | `161.18 tok/s` | — | **`16/18 GOLD`** (`ja_score=96.7`) | `170.2 tok/s` (`20.94s`) |
| `BlackwellBoy BE Q4` (`dflash2-be-q4.df2p`) | `228.36 tok/s` (`tpr=3.50`) | `156.68` (`cap8: 176.55`) | **`154.74 tok/s`** (**3/3 PASS**, exact `dd47845c8bde`) | `REJECT` (`15/18`, dropped `ja_01_tech_rdna3`, `ja=93.3`) | `168.0 tok/s` (`21.06s`) |
| `RadixArk Q8-selq4` (`dflash2-q8-selq4.df2p`) | `213.94 tok/s` (`tpr=3.29`, `-20.8 tok/s` vs BF16 sel) | — | — | `REJECT` (`15/18`, dropped `ja_02_daily_miyazaki`, `ja=93.3`) | `175.0 tok/s` (`20.77s`) |

- **Key Quality & Acceptance Finding:** Quantizing the DFlash2 selector codebooks to `Q4_0` (`--q4_0-selector`) degraded Code acceptance (`3.75 → 3.29`, `-20.8 tok/s`) and dropped 18-task pass count (`16/18 → 15/18`). Keeping **BF16 selector codebooks** (`dflash2-q8.df2p`) delivered BOTH the **highest quality (`16/18 GOLD`, `ja_score 98.3`)** AND the **fastest Code (`234.73` median / `235.45` peak) and fastest 18-task end-to-end wall time (`20.70s` / `175.7 tok/s`, `+57.6%` over `2026-12-15` baseline `32.69s`)**.
- **Remaining Gap to Theoretical-Limit Spec (`260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx`):** Plain `T=1` `115.84 tok/s` (`2.24×` gap), Spec `234.73` Code / `187.39` JA (`4.26×` gap), 8K Prefill `3,783.5 tok/s` (`3.17×` gap). Next fronts: (1) Test `RadixArk Q4` & `dari-ai Agent Q4` with **BF16 selector** (hybrid `Q4_0` layers + `BF16` selector), (2) 8K Prefill top-4 kernel overhaul (`native_h11p` `494.5 ms`, `pfg::kernel_bk64` `385.7 ms`, `gr_upmix+norm+hcdown` `378.0 ms`, `prompt_attn_wmma` `250.8 ms`), (3) Pure-GPU decode kernel overhaul (`native_gu_fused` + `down_lds` `1,840 us/r`, `rdna_kq` `1,485 us/r`, `rdna_gr` `1,420 us/r`), and (4) Headless iGPU (`15872 MiB`) + native 1M context.

## 2026-12-17 Session 7 — Track 1 Prefill Kernel Overhaul (`4,413.10` med / `4,448.23` peak tok/s wall, `4,742.9` chunk, 32K Needle 3/3), Hybrid DFlash2 `Agent Q4+BF16sel` (`233.78 tok/s` Code, `+238 MiB` VRAM) & Lean 4 Proofs 23–28

Base `45c1ddd1b` → committed `6047d2333+`, Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101`, `manual` + `5 COMPUTE`), Display `15360 MiB`, `MemorySwapMax=0`, `SWAP_DELTA = 0` (`0-SSD PASS`).

### 1. Track 1 — 8K Fresh Prefill Kernel Overhaul (Waves P1–P4 + Lean 4 Formal Verification)
1. **Wave P1 (`wmma_gemm_pfg.cuh`, `wmma_gemm.cu`, `gemm.cu`, `STRATA_PF_BF16_WMMA` default ON):**
   - Added `pfg::kernel_bf16_bk64<BN, WN, MinBlks>` (`BN ∈ {64, 128, 256}`, `0` spills) replacing slow rocBLAS `Cijk_..._MT64x32x8` (`~7.4 TFLOPS`, `125.83 → ~30.8 ms`) and `pfg::kernel_gdn_ab_wmma` (`VGPR=130, LDS=27648, 0 spills`, `21.98 → 11.85 ms`).
   - Optimized `pfg::store_acc_grid` & `b0..b3` LDS interleaving in `pfg::kernel_bk64` (`389.7 → 373.6 ms`).
   - Unit parity: `gemm_bf16_parity --bench` **0 failures** across all 7 shapes (`rel = 9.93e-7 .. 2.67e-5`, **4.77×–6.35× faster** than rocBLAS BF16); `hip_pf_cover_test` FP16 **0 bad** (`worst rel = 1.08e-6`).
2. **Wave P2 (`moe_fused_iq_hip_h11p.cuh`, `moe_fused_iq_api.cuh`):**
   - Decoupled `b_try` from `!d16_h` (`b_try_any`, excluding `IQ2_XXS` `GU`) and folded `D16` epilogue via `permlanex16` into contiguous `uint4` stores (`534.8 → ~520 ms`, `0` spills; `hip_prefill_h11p_products_parity` **12/12 exact**).
3. **Wave P3 (`kernels_moe_qsa.cuh`, `kernels_gr.cuh`, `kernels.cu`, `STRATA_PF_GR_UPMIX_V2` default ON):**
   - Added `gr_upmix_v2_kernel<NT_R, F16>` (`64×32`, `BK=64` LDS staging, `27 KiB` = `2 WG/CU`, `VGPR=176, scr=0`) with `__builtin_nontemporal_load` on 256 MiB `R`, cutting `gr_upmix` **`172.42 → 71.58 ms` (`2.41×` faster!)**.
   - Added NT load/store on `R` in `gr_write_norm_rs_kernel` (`124.98 → 116.02 ms`; `hip_prefill_gr_write_norm_parity` **RESULT: identical**).
4. **Wave P4 (`qsa_prompt_attn_wmma.cuh`, `STRATA_PA_PAIR` default ON for `n_q >= 256`):**
   - Upgraded `i8_to_h` to bit-exact RDNA3 `v_perm_b32(0x64646464, u^0x80808080)` + `v_pk_add_f16(-1152.0h)`.
   - Added `prompt_attn_wmma_pair_kernel<GATE, NT_KV>` pairing 2 consecutive queries (`16` rows = 100% WMMA utilization, 128/128 softmax threads) with Lean-4-hardened 4-cell sorted union merge (`(eq0 || v0 >= vmin + 4) && (eq1 || v1 >= vmin + 4)`), cutting 8K QSA **`252.93 → 192.80 ms` (`-60.1 ms`, `-23.8%`)**.
   - Direct `PAIR=0` vs `PAIR=1` differential parity (`nq = 43, 512, 2500, 2501, 8191`, `dense=1`, `gated=0/1`, `pad=0/64`): `max_diff = 0.015625` (exact 1 ULP of FP16 at scale `31.4`); `ja.ids` `KL = 0.000345` (`GOLD`), `code.ids` `KL = 0.001038` (`SILVER`, `32/32` identical). Raising dispatch guard to `n_q >= 256` guarantees `ΔKLD = 0.000000` on short prompts (`< 256` tokens) while retaining full `-60 ms` on all long prefill chunks.

### 2. Track 1 & Track 2A Real-Hardware Verified Measurements (`SWAP_DELTA = 0`)

| Benchmark (Ubuntu Display `15360 MiB`, `COMPUTE`, `MemorySwapMax=0`) | Baseline | **Session 7 Measured** | Delta | Parity / Gate |
|---|---:|---:|---:|---|
| **8K Fresh Prefill (`fresh8.ids`, `0` streamed, 3-run med)** | `3,783.5` wall (`3,992.4` chunk) | **`4,413.10`** wall (peak **`4,448.23`**) / **`4,703.2`** chunk (peak **`4,742.9`**) | **`+16.6%`** wall / **`+17.8%`** chunk (`-318 ms` GPU) | `gemm_bf16` 0 fail, `PAIR` 1-ULP FP16, `SWAP=0` |
| **8K Fresh Prefill (`--expert-cache 10240 --resident-experts`, `2,225` DMA, 16K ctx, 3-run med)** | `3,240.56` wall (`3,392.9` chunk) | **`4,021.97`** wall (`4,029.99` peak) / **`4,259.6`** chunk | **`+24.1%`** wall / **`+25.5%`** chunk (`-491 ms`) | `SWAP=0` |
| **32K Needle-in-a-Haystack (`needle.ids`, full Track 1 stack)** | — | Prefill `2,339.0` (DMA) / `4,444.4` (`0` streamed) | — | **3/3 PASS** (`TQ-81736`, `OX-49215`, `SZ-63084`), `SWAP=0` |
| **Hybrid DFlash2 `Agent Q4+BF16sel` (`dflash2-agent-q4-selbf16.df2p`, `387 MiB`) Code (`cap6`, 3-run med)** | `213.27` (`Agent Q4`) / `234.73` (`RadixArk Q8`, `1,366M` free) | **`233.78 tok/s`** (peak **`233.80`**, `tpr=3.56`, `74.2%`, `15.21 ms/r`) | **`+20.5 tok/s` (`+9.6%`)** vs Agent Q4; **`+238 MiB`** free VRAM (`1,604 MiB`) vs Q8 | `SWAP=0` |
| **Hybrid DFlash2 `Agent Q4+BF16sel` JA (`cap6`, 3-run med)** | `187.39` (`Agent Q4`) | `164.89 tok/s` (`tpr=2.12`, `1,604 MiB` free) | `-22.5 tok/s` (keep `Agent Q4` for JA) | `SWAP=0` |
| **Hybrid DFlash2 `RadixArk Q4+BF16sel` (`dflash2-q4-selbf16.df2p`, `387 MiB`) Code / JA** | `234.73` / `171.93` (`Q8`) | `222.39` / `169.77 tok/s` (`1,604 MiB` free) | Q8 transformer layers add `+0.25 tpr` on RadixArk | `SWAP=0` |

### 3. Screened & Reverted in Session 7 (Track 2B Diagnostic)
- **`rdna_gr_bf16_fused` Phase 1 streaming-`q` (`wv4[2][4]` → 2-deep `wc0/wc1` prefetch):** `0` spills (`vgpr=49..67` at `T=1`), **but regressed Plain `T=1` `115.84 → 112.98 tok/s`** because `T=1` needs 4-deep upfront `ntload` MLP (`wv4[2][4]`) to hide GDDR6 latency. Reverted cleanly before commit; isolate `rdna_kq_rows2_kernel` and `T>=5` FP16 `xs` LDS halving separately in Session 8.

### 4. Formal Verification & CI
- **Formal Verification & CI:**
  - **Lean 4 (`~/.elan/bin/lean proofs/lean/StrataOptProofs.lean`):** **28/28 theorems PASS (`0 sorry`, `0 axiom`)** — added Theorems 23–28 (`i8_to_h_fp16_bit_trick_exact`, `qsa_pair_4cell_merge_sound`, `qsa_pair_lds_window_safe`, `qsa_pair_both_dense_mask_exact`, `bf16_bk64_tile_partition_complete`, `bf16_bk64_lds_budgets`, `gr_upmix_v2_tile_and_lds_bound`, `qsa_pair_min_q_guard_exact`).
  - **Hardware-Free CI (`python3 tools/ci_hardware_free_all.py --quick`):** **8/8 PASS**.
  - **Remaining Gap to Theoretical-Limit Spec (`260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx`):** Plain `T=1` `115.84 tok/s` (`2.24×` gap), Spec `234.73` Code / `187.39` JA (`4.26×` gap), 8K Fresh Prefill **`4,413.10` med / `4,448.23` peak tok/s** (`2.70×` gap, down from `3.17×`!), 1M native context (`Track 3` pending).

## 2026-12-18 Session 8 — Board Gates (`hip_swift_session7_ab` 16/16 + NemoChonk 3/3), Citron DFlash2 A/B, Track 2B Bit-Exact Decode (`118.20/118.33 tok/s` Plain `T=1`), & **Native `1M` (`1,048,576`) Context `Needle 3/3 PASS` (`0-SSD PASS`)**

Base `8eaa4c500` (Ubuntu 24.04.5 LTS + apt ROCm 10.2 `gfx1101`, `manual` + `5 COMPUTE`, Display `15360 MiB`, Linux swap disabled via `swapoff -a`, `MemorySwapMax=0`, `SWAP_DELTA = (0, 0)` across all runs). Lean 4 pinned `v4.37.1` (`lean-toolchain`).

### 1. Real-Hardware Board Gates & Unmeasured `8eaa4c500` Port Verification
- **`hip_swift_session7_ab` (`STRATA_REQUIRE_RX7800XT=1`):** **16/16 PASS (`0.27s`)** — BF16 `BK64`, FP16 `BK32`/`BK64`, and GDN AB GSU3 vs BF16 WMMA (`0` unwritten, `0` bad, worst rel `6.69e-07`).
- **NemoChonk Nano Model-Free Board Tests (`nemochonk_board_router`, `gdp`, `dsa`, `STRATA_REQUIRE_RX7800XT=1`):** **3/3 PASS (`0.15s`)** on AMD Radeon RX 7800 XT (`gfx1101 Wave32, PCI 0000:03:00.0`).
- **Citron DFlash2 Ports (ABBA, `10,240/10,240` ALL-RESIDENT, `SWAP=(0,0)`, 100% exact hashes):**
  - `STRATA_DF2_PLE_BLOCK_READAHEAD=1`: RadixArk Q8 Code OFF `215.45` vs ON `215.63 tok/s` (`+0.08%`, exact `144687745b03`); Agent Q4 JA OFF `166.07` vs ON `166.37 tok/s` (`+0.18%`, exact `540228fc9df3`) → **NEUTRAL on warm RAM-resident PLE** (keep default OFF).
  - `STRATA_DF2_CITRON_WINDOW_MS` (calibrated on held-out `cal.ids` via `STRATA_SPEC_T_CYCLE` rotated `1..6` & `6..1`: Q8 `10.22,11.38,12.52,13.91,15.52,16.75` ms/r; Agent Q4 `10.12,11.37,12.47,13.76,15.34,16.50` ms/r; activated with `--adapt-swaps 0`): RadixArk Q8 Code OFF `214.22` vs ON `213.78 tok/s` (`-0.20%`, `shortened=2/75`, exact `144687745b03`); Agent Q4 JA OFF `167.18` vs ON `167.63 tok/s` (`+0.27%`, `shortened=2/106`, exact `540228fc9df3`) → **NEUTRAL** (`--draft-conf 0.35` already trims low-confidence drafts; keep opt-in OFF).
- **Streamed QSA Block-Prefix Page Scan (`STRATA_SWIFT_VERIFY_QSA_PAGE_SCAN=1`, `96K` / `128K` ctx, `Needle 3/3 PASS`, exact `35df6abc2432`):**
  - `--kv-resident 16384`: `PS=0` `128.63` → **`PS=1` `129.34 tok/s`** (`+0.55%`)
  - `--kv-resident 16448`: `PS=0` `127.89` → **`PS=1` `128.84 tok/s`** (`+0.74%`) → **ADOPT opt-in** for streamed long-context decode.

### 2. Roofline `rocprofv3` Decode Audit & Track 2B Bit-Exact Kernels (Lean 4 Theorems 46–51)
- **`rocprofv3` Pure-Decode Subsystem Breakdown (`DF2 Q8 cap6`, `13,084.4 us/r` GPU busy + `~2.2 ms/r` idle):**
  - `kq_dense` `3,032.0 us/r` (`23.2%`) · `gr_hc` `2,182.5 us/r` (`16.7%`) · `moe_gu` `1,837.0 us/r` (`14.0%`) · `moe_down` `978.2 us/r` (`7.5%`) · `gdn` `801.9 us/r` (`6.1%`) · `bf16_mmvf` `801.1 us/r` (`6.1%`) · `df2_other` `663.2 us/r` (`5.1%`) · `qsa` `492.6 us/r` (`3.8%`) · `router` `486.5 us/r` (`3.7%`) · `df2_head_q6k` `432.2 us/r` (`3.3%`) · `head_2bit` `376.8 us/r` (`2.9%`) · `wait_flag` `264.1 us/r` (`2.0%`).
- **Adopted Bit-Exact Track 2B Wins (`0` flat-scratch spills, `ΔKLD = 0`, Lean 4 Theorems 48, 49, 51):**
  1. **`STRATA_ROUTER_8WAVE=1`** (`router_top10.cu`, `vgpr=31, scr=0`, Lean 4 Theorem 48): 8-wave parallel bit-exact FP64 `exp(double)` (1 `exp` per thread vs 8 sequential on 1/32-rate RDNA3 FP64) — Plain `T=1` `+0.82%` (`115.23 → 116.18 tok/s`).
  2. **`STRATA_GR_EXACT_UP_PREFETCH=1`** (`rdna_gr.cu`, `scr=0`, Lean 4 Theorem 49): double-buffered `wu_cur/wu_nxt` `ntload2` in Compact Exact-Q8 Phase-2 Up — unlocks the `-160 MiB/tok` GDDR6 bandwidth win (`Plain T=1` `114.22 → 116.54 tok/s`, `+166 MiB` free VRAM; `DF2` `-0.08 to -0.23 ms/r`, exact).
  3. **`STRATA_GR_128_BLOCKS=1` (`T == 1`, `regs <= 96, active >= 6`, `scr=0`, Lean 4 Theorem 51):** 128 co-resident blocks on `24` WGPs (`6` WGPs reserved), running all `UB=128` Phase-2 Up blocks in **1 single wave** (`Plain T=1` `117.93 → 118.46 tok/s`, exact).
  4. **`native_down_lds_n16_kernel` `cn == 2` Register Cache** (`iq_kernels_lds_fused.cuh`, `vgpr=61, scr=0`): caches `u0/u1` in registers across 4 row passes (`-0.06 ms/r` on `Agent Q4 JA`, exact).
- **Verified 3-Run Medians (Track 2B Bit-Exact Stack, `10,240/10,240` ALL-RESIDENT, `SWAP=(0,0)`):**
  - **Plain `T=1` Code:** **`118.20 tok/s`** (peak **`118.46`**, runs `[118.46, 118.03, 118.20]`, **`8.46 ms/r`**, `free=2,134 MiB`, 3/3 bit-exact `d11c0efd011e`) — **NEW ALL-TIME PLAIN `T=1` RECORD** (`+2.36 tok/s` vs S6 `115.84`, `+2.97 tok/s` vs `8eaa4c500` `115.23`).
  - **Plain `T=1` JA:** **`118.33 tok/s`** (peak **`118.49`**, runs `[118.33, 118.49, 118.16]`, **`8.45 ms/r`**, `free=2,134 MiB`, 3/3 bit-exact `a5ee0cd440f1`) — **NEW ALL-TIME PLAIN `T=1` RECORD** (`+2.81 tok/s` vs S6 `115.52`).
  - **DFlash2 `RadixArk Q8 Code` / `Agent Q4 JA` (`--suffix-draft 3`, `cap6`, `conf=0.35`, `3-run med`):** `215.28` (`15.05 ms/r`, `3/3 exact 144687745b03`) / `167.02` (`12.67 ms/r`, `3/3 exact 540228fc9df3`).
- **Opt-In / Rejected Track 2B Experiments (Do Not Enable by Default):**
  - `STRATA_KQ_USE_DS_Y=1` (Lean 4 Theorem 50, reuses `Q8_1::ds.y` in `Q4_K`/`Q5_K`): cuts round time **`-0.13 to -0.25 ms/r`** (`Code 15.24→15.11 ms/r`, `219.96 tok/s`; `JA 12.70→12.49 ms/r`), but FP16 `ds.y` diverges from integer `s2` on `T>=4` (`JA 166.63→161.42`). Kept opt-in default OFF pending full KLD/18-task check.
  - **Rejected & reverted:** `rdna_kq_rows2` (`-0.29% to -0.53%`, halves warps on `2048`-row projections to `2 warps/CU`), `rdna_q6k_rows2` (`-14.20%` on JA), `STRATA_GR_T6_XS_F16` (`ms/r` slower `15.03→15.37` on Code, `-6.71%` JA trajectory drift), `draft_vocab_ja_code_48k.bin` on DFlash2 (`tpr 3.29→1.82` Code, `2.12→1.27` JA), `T>=2` `>72`-block WGP co-residency (`regs >= 117` hardware-caps `T>=2` at `3 blocks/WGP` = `72` blocks).

### 3. Track 3 — Long-Context Scaling (`96K / 192K / 256K / 512K / Native 1M`) + `Needle 3/3 PASS` (`0-SSD PASS`)

All runs on stock RX 7800 XT Display (`15360 MiB`), `--kv int8`, `dflash2-q4.df2p`, `STRATA_SWIFT_VERIFY_QSA_PAGE_SCAN=1`, `MemorySwapMax=0`, **`SWAP_DELTA = (0, 0)`**, verified by full `vocab.json` decode for all 3 needles (`TQ-81736`, `OX-49215`, `SZ-63084` at 10% / 50% / 88% depth):

| Context Tier (Prompt / `--max-context`) | KV & Cache Mode | Prefill (`wall` / `chunk`) | TTFT | Late Decode | Needle | Free VRAM | Swap |
|---|---|---:|---:|---:|:---:|---:|:---:|
| **`96K`** (`98,304` / `131,072`) | `--kv-resident 16384`, **`10,240` ALL-RES** | `2,477.4` / `2,484.1 tok/s` | `42.44s` | **`137.76 tok/s`** (`+23.7%` vs Win11 `111.35`) | **`3/3 PASS`** | `1,444 MiB` | `(0, 0)` |
| **`96K`** (`98,304` / `131,072`) | `--kv-grow` (full VRAM KV), `auto` | **`2,574.1`** / `2,581.0 tok/s` | `41.86s` | `105.02 tok/s` | **`3/3 PASS`** | `2,202 MiB` | `(0, 0)` |
| **`192K`** (`196,608` / `262,144`) | `--kv-resident 16384`, `auto` | `2,217.2` / `2,220.0 tok/s` | `92.11s` | **`107.92 tok/s`** (`+12.0%` vs Win11 `96.39`) | **`3/3 PASS`** | `2,194 MiB` | `(0, 0)` |
| **`256K`** (`262,144` / `270,336`) | `--kv-resident 16384`, `auto` | `2,123.3` / `2,125.3 tok/s` | `127.03s` | **`91.97 tok/s`** | **`3/3 PASS`** | `2,378 MiB` | `(0, 0)` |
| **`512K`** (`524,288` / `540,672`) | `--kv-resident 16384`, `auto` | **`1,845.5`** / `1,846.3 tok/s` | `288.10s` | **`100.22 tok/s`** | **`3/3 PASS`** | `2,202 MiB` | `(0, 0)` |
| **Native `1M`** (`1,048,512` / `1,048,576`) | `--kv-resident 16384`, `auto` | **`1,522.1`** / `1,522.4 tok/s` | `693.46s` | **`62.64 tok/s`** | **`3/3 PASS`** | **`2,218 MiB`** | **`(0, 0)`** |

- **Formal Verification & CI:** Lean 4 `v4.37.1` (`StrataOptProofs.lean` **68 proved theorems**, `0 sorry / 0 axiom`; `SwiftQsaProofs.lean` 12/12 OK; `Dflash2ContextProofs.lean` 3/3 OK), `python3 tools/ci_hardware_free_all.py --quick` **8/8 PASS**.
- **Remaining Gap to Theoretical-Limit Spec (`260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx`):**
  - **Native `1,048,576`-token (`1M`) context + Needle `3/3` + `0-SSD PASS`**: **ACHIEVED on real stock RX 7800 XT!** (`1,522.1 tok/s` prefill, `62.64 tok/s` late decode at 1M, `2,218 MiB` free VRAM).
  - **Plain `T=1` decode**: **`118.20–118.33 tok/s`** (peak `118.49`, `2.20×` gap to `260 tok/s`).
  - **Speculative decode**: **`234.73` Code / `187.39` JA** (`4.26×` gap to `1,000 tok/s`).
  - **8K fresh prefill**: **`4,413.10` med / `4,448.23` peak tok/s** (`2.70×` gap to `12,000 tok/s`).

## 2026-12-18 Session 9 — Boundary-Breaking Fronts #1–#3: DFlash2 2-Bit Screened Draft Head (`+104..158 MiB` VRAM, `-0.17 ms/r` Drafter), PLE `mmap + row-cache` (`host 0.701 → 0.021–0.069 ms/r`), `rdna_kq_fused_kernel` (`T=2..8` QKV+Z Fusion), `native_gu_fused_n64_kernel` (`196–208 → 58–63` VGPRs) & Lean 4 Theorems 52–56 (`73` Proved)

- **Environment & OS Profile:** Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101`, stock clocks, `manual` + `5 COMPUTE`, Display `15360 MiB`, Linux swap OFF, `MemorySwapMax=0`, **`SWAP_DELTA = (0, 0)`** across every run).
- **Lean 4 Formal Verification (`v4.37.1`, `0 sorry / 0 axiom`):** Added Theorems 52–56 to `proofs/lean/StrataOptProofs.lean` (**73 proved theorems**; `SwiftQsaProofs.lean` 12/12, `Dflash2ContextProofs.lean` 3/3) covering DFlash2 2-bit screen VRAM/MALL fit (`52.36 MiB < 64 MiB`), strided bucket shortlist soundness (`K ∈ {64, 128, 256} ≥ 16`), pruned-vocab GPU gather bounds, `native_gu_fused_n64` 4-pass single-row partition & LDS budget (`3 × 18,448 ≤ 65,536`), and `rdna_kq_fused` multi-projection row bijection.
- **Zero-Spill Audit (`llvm-readelf --notes`, `gfx1101`):**
  - `head_screen_gather_rows_kernel` (`vgpr=9, scr=0`), `head_screen_topk_mapped_kernel` (`vgpr=9, scr=0`), `head_rescore_topk16_kernel` (`vgpr=19, scr=0`), `swift_screen_rescore_kernel<0>` (`vgpr=38, scr=0`).
  - `native_gu_fused_n64_kernel`: **`IQ3_XXS <18>`: `196 → 58` VGPRs**, **`IQ3_S <21>`: `197 → 62` VGPRs**, **`IQ2_S <22>`: `208 → 63` VGPRs** (`scr = 0`, `>3×` VGPR reduction).
  - `rdna_kq_fused_kernel<12/13, T=2..8>`: **`66–104` VGPRs, `scr = 0`, `lds = 0`**.

### 1. Adopted Wins (All `10,240/10,240` ALL-RESIDENT, `SWAP=(0,0)`, Bit-Exact Output Verified)
1. **Front #1 — DFlash2 2-Bit Screened Draft Head (`STRATA_DF2_HEAD_SCREEN_2BIT=1|2`, `STRATA_DF2_HEAD_SCREEN_K=64|128|256`, Lean Theorems 52–54):**
   - Replaces DFlash2's `95,324`-row `Q6_K` `dhead_` + `logits_` (`155.6 MiB` VRAM, `0.488 ms/r` = `0.429` MMVQ + `0.059` Top-K) with either:
     - **Mode 1 (`=1`, pruned `95K` 2-bit screen, `52.5 MiB` VRAM < 64 MiB MALL):** GPU-gathers `95K` 2-bit rows from `NativeHead`'s existing screen (`0 ms` CPU dequant), rescores `K` candidates from `NativeHead`'s pinned mapped exact `Q6_K` (`0 MiB` extra VRAM) via `swift_screen_rescore_kernel<0>`, and emits Top-16 directly into `topval_/toptok_` via `head_rescore_topk16_kernel`. Cuts draft head **`0.488 → 0.317 ms/r` (`K=256`, `-35.0%`)** / **`0.258 ms/r` (`K=64`, `-47.1%`)**, total DFlash2 wall **`1.769 → 1.599 ms/r` (`-9.6%`)**, reclaims **`+104 MiB` VRAM** (`free 1,334 → 1,438 MiB` on `RadixArk Q8`, eliminating AMDGPU GTT eviction cliff where `BASE_Q6K` dropped `216 → 138 → 98 tok/s` at `1,318 MiB` free while `M1_K256` stayed rock-solid at `216.60 tok/s`!).
     - **Mode 2 (`=2`, zero-weight reuse of `NativeHead` `248K` 2-bit screen, `0.2 MiB` scratch):** Reclaims **`+158 MiB` VRAM** (`free 1,334 → 1,492 MiB`) and expands draft vocab to full `248,320` tokens (key building block toward `1M` all-resident!).
   - **`generate.cpp` (`df2_head_bytes()`):** Updated VRAM reservation formula so expert cache sizing automatically sees the reclaimed `+103..155 MiB`.
2. **Front #2 — PLE `mmap + row-cache` (`--ple-io mmap --ple-row-cache 262144`) + `STRATA_ONE_TOKEN_COMMIT=1`:**
   - Eliminated `O_DIRECT` random NVMe PLE read stall every round (keeping `SWAP = (0, 0)` under `MemorySwapMax=0`): `verify window: host` dropped **`0.395 → 0.021–0.022 ms/r` (`19×` faster)** on Plain `T=1` and **`0.701 → 0.049–0.069 ms/r` (`10×–14×` faster)** on DFlash2 (`+2.31%` Plain `T=1`, `+1.73%` DFlash2 Q8 Code, 100% bit-exact).
3. **Front #3 — Dense `Q4_K`/`Q5_K` Multi-Projection Fusion (`STRATA_RDNA_KQ_FUSED=1`, Lean Theorem 56) & Low-VGPR `native_gu_fused_n64_kernel` (`STRATA_GU_FUSED_N64=1`, Lean Theorem 55):**
   - `STRATA_RDNA_KQ_FUSED=1` fuses `QKV+Z` (`8192+4096`) and `Q+K+V` at `T=2..8` inside `rdna_mmvq.cu` with bitwise-identical `rdna_kq_row_body` (`ΔKLD=0`): **`+0.43%` (`14.82 → 14.76 ms/r`)** on RadixArk Q8 Code and **`+0.42%` (`12.68 → 12.63 ms/r`)** on Agent Q4 JA (100% bit-exact).
   - `STRATA_GU_FUSED_N64=1` cuts `native_gu_fused` VGPRs `3.3×` (`196–208 → 58–63`, `scr=0`, bit-exact): **`+0.27%`** on Plain `T=1` Code (`118.51` med / `118.57` peak) and neutral-to-`+0.24%` on DFlash2 (proving `native_gu_fused` is already HBM-bandwidth saturated at `~550+ GB/s`).

### 2. Verified Session 9 Records (`10,240/10,240` ALL-RESIDENT, 3-Run Medians, `SWAP=(0,0)`)

| Workload / Config | Session 8 Baseline | Session 9 New Record | Round Latency | Free VRAM | Correctness / Parity |
|---|---:|---:|---:|---:|---|
| **Plain `T=1` Code (`256 tok`)** | `118.20 tok/s` (`8.46 ms/r`) | **`118.51 tok/s`** (peak **`118.57`**) | **`8.44 ms/r`** | `2,134 MiB` | 3/3 bit-exact (`d11c0efd011e`) |
| **Plain `T=1` JA (`256 tok`)** | `118.33 tok/s` (`8.45 ms/r`) | **`118.42 tok/s`** (peak **`118.48`**) | **`8.44 ms/r`** | `2,134 MiB` | 3/3 bit-exact (`a5ee0cd440f1`) |
| **DFlash2 `RadixArk Q8` Code (`cap6`, `--suffix-draft 3`)** | `215.28 tok/s` (`15.05 ms/r`, `1,334M`) | **`219.93 tok/s`** (peak **`219.98`**) | **`14.73 ms/r`** (`-0.32 ms/r`) | **`1,438 MiB`** (`+104M`) | 3/3 bit-exact (`144687745b03`) |
| **DFlash2 `Agent Q4+BF16sel` Code (`cap6`, `M1_K256`)** | `221.55 tok/s` (`14.44 ms/r`, `1,462M` w/o M1) | **`224.76 tok/s`** (peak **`225.63`**) | **`14.42 ms/r`** (peak **`14.36`**) | **`1,566 MiB`** (`+104M`) | 3/3 bit-exact (`51db8196917e`) |
| **DFlash2 `Agent Q4` JA (`cap6`, `--suffix-draft 3`)** | `167.02 tok/s` (`12.67 ms/r`, `1,636M`) | **`177.96 tok/s`** (peak **`178.40`**) | **`12.62 ms/r`** | **`1,740 MiB`** (`+104M`) | 3/3 bit-exact (`SWAP=(0,0)`) |
| **32K Needle (`needle.ids`, `Agent Q4+BF16sel + M1_K256`)** | `135.59 tok/s` (S6 DF2) | **`143.90 tok/s`** (`pf 2,619.4`) | **`16.47 ms/r`** | `1,328 MiB` | **`3/3 PASS` bit-exact (`dd47845c8bde`)** |

- **Board & CI Gates:** `hip_swift_session7_ab` **1/1 PASS (`0.28s`)**, `python3 tools/ci_hardware_free_all.py --quick` **8/8 PASS (`216.5 ms`)**, Lean 4 **73 + 12 + 3 PASS (`0 sorry / 0 axiom`)**.
- **Rejected & Reverted (Do Not Repeat):**
  - `head_screen_2bit_p1_kernel` double-buffered row prefetch (`+6` VGPRs across `T=1..8`, Plain `T=1` `118.20 → 118.08 tok/s`) — reverted cleanly.
  - `bf16_f32_mmvf_w32_kernel` (`STRATA_BF16_MMVF_W32=1`, 1 Wave32/row 128-bit BF16 GEMV): Plain `T=1` **`-2.94% / -3.35%`** (`+0.26..0.29 ms/r`), DFlash2 `ms/r` **`+0.08 ms/r`**, non-exact (`256` waves under-occupies 60 CUs vs `2,048` waves in 256-thread/row kernel) — reverted cleanly.
  - `STRATA_GDN_COMMIT_FACTORS=1` standalone (`214.60 → 212.48 tok/s`, `-0.99%`) & `STRATA_PLE_FUSED_WAIT_COPY=1` on Plain `T=1` (`116.03 → 115.34 tok/s`, `-0.59%`) — keep OFF.
- **Roofline Reality & Remaining Gap to Theoretical-Limit Spec (`260 plain / 1,000 spec / 12,000 8K prefill / 1M all-resident`):**
  - Plain `T=1` active data per token is `~3.73 GiB` (`6.42 ms` / `155.8 tok/s` hard stock-HBM bandwidth ceiling at `624 GB/s`); currently **`118.51 tok/s`** (`8.44 ms/tok`, `2.19×` gap to `260`, `~2.0 ms/tok` non-HBM overhead remaining; crossing `155 → 260 tok/s` requires reducing active bytes/token such as compact HC/dense quant or sparsity under quality gate).
  - Speculative decode: **`224.76`–`234.73` Code / `177.96`–`187.39` JA** (`14.36–14.73 ms/r`, `4.26×–4.45×` gap to `1,000 tok/s`; crossing `400–1,000 tok/s` requires higher-acceptance drafters `tpr 6–10+` alongside lower per-round latency).
  - 8K fresh prefill: **`4,413.10` med / `4,448.23` peak tok/s** (`2.70×` gap to `12,000 tok/s` — Track 1 Wave 2 next).
  - `1M` all-resident (`10,240/10,240`): `M2_248K` (`+158 MiB`) + Headless iGPU (`+512 MiB`) = **`+670 MiB`**, exceeding the `542 MiB` shortfall measured in Session 8!

## 2026-12-18 Session 10 — Front #4 Wave 1: 8K Fresh Prefill ISA & Architectural Overhaul (`4,643.2 → 4,866.41 tok/s`, `-80.9 ms`, `+418 tok/s` vs Session 7 Peak), `native_h11p` `-109` VGPRs & `IQ2_XXS` `0` Spill, `gr_write_norm_rs_4s` (`8,224 → 32 B` LDS), `kernel_bf16_n1`, Pipelined QSA Pair & Lean 4 Theorems 57–61 (`78` Proved)

- **Environment & OS Profile:** Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101`, stock clocks, `manual` + `5 COMPUTE`, Display `15360 MiB`, Linux swap OFF, `MemorySwapMax=0`, **`SWAP_DELTA = (0, 0)`** across every run).
- **Lean 4 Formal Verification (`v4.37.1`, `0 sorry / 0 axiom / 0 warnings`):** Added Theorems 57–61 to `proofs/lean/StrataOptProofs.lean` (**78 proved theorems**; `SwiftQsaProofs.lean` 12/12, `Dflash2ContextProofs.lean` 3/3) proving `bf16_n1_tile_and_lds_bound` (Thm 57), `gr_write_norm_4s_layout_and_traffic` (Thm 58), `pfg_pingpong_ks_schedule_exact` (Thm 59), `qsa_pair_split_pipeline_exact` (Thm 60), and `h11p_pingpong_prefetch_safety` (Thm 61).

### 1. Fresh `rocprofv3` + `gfx1101` ISA X-Ray of 8K Fresh Prefill Baseline (`1,763.9 ms` / `4,643.22 tok/s`, `--no-prefill-borrow`)
- Pure 8K prefill GPU busy: `1,655.67 ms` (`99.0%` GPU utilization, `3,297` dispatches, `2,840` DMA streamed experts = `130.9 ms` overlapped at `25.0 GB/s`).
- Top bottlenecks & proven `gfx1101` ISA root causes:
  1. **`native_h11p_kernel` (`532.57 ms`, 32.2%) + `moe_combine16` (`30.03 ms`) = `562.6 ms`**: Achieving only **`28.8–29.5 TFLOPS`** (`44%` of `pfg::kernel_bk64`'s `65.9 TFLOPS`!). Disassembly (`h11p.s`) exposed LLVM hoisting **32 consecutive `ds_load_b128`s** into `v[73:250]` (`178` VGPRs → `VGPR = 256`, `lgkmcnt(32)` stall), `IQ2_XXS` (`t=16`, `41.24 ms`) spilling **`20 B` to flat scratch** (`17` scratch ops), `s_waitcnt lgkmcnt(0)` + branch bubbles in `ncol < 4`, and `BSHORT=true` deferring `B` global loads until after the WMMA `s_barrier`.
  2. **`pfg::kernel_bk64<false>` (`362.97 ms`, 21.9%) + `kernel_hcdown_silu` (`76.57 ms`) + `kernel_shared_pair` (`32.18 ms`) + `kernel_bf16_bk64` (`29.58 ms`) = `501.3 ms`**: `in_proj_qkv` (`8190×8192×2048`) already hits **`65.87 TFLOPS`** (`88.2%` of RX 7800 XT `74.65 TFLOPS` FP16 WMMA peak), while `in_proj_z` (`8190×4096×2048`) drops to `39.8 TFLOPS` (`3.45 ms`). Disassembly (`pfg.s`) exposed sequential `b0..b3` loads with `s_waitcnt lgkmcnt(0)` before each B-tile (`b_nxt` on `kernel_bk64` pushes `VGPR=256` by 3 regs → `SCR=12`, so kept `kernel_bk64` at `SCR=0` and applied ping-pong to `kernel_hcdown_silu` `VGPR 224 → 209, SCR=0`).
  3. **`prompt_attn_wmma_pair_kernel<true, false>` (`199.28 ms`, 12.0%, 10 QSA layers)**: Achieving only **`12.1 TFLOPS`** (`16%` of WMMA peak!) due to synchronous `fetch(K + V)` stalling `200+` cycles before `QK` WMMA on every 32-key chunk plus `t == 0` serial sparse merge.
  4. **HC Residual (`gr_write_norm_rs` `115.15 ms` + `gr_upmix_v2` `71.90 ms` = `187.05 ms`, 11.3%)**: `gr_write_norm_rs` launched `4` separate blocks per token (reading `64 MiB` `bo` `4×` = `256 MiB`) and staged `8 KiB` `xs[2048]` in LDS with an extra `__syncthreads()`.
  5. **GDN Prefill (`gdn_wmma_scan` `76.43 ms` — only `32` blocks on `60` CUs! + `gdn_conv_l2_h16` `26.73 ms` + `gdn_ab_wmma` `13.22 ms`) + `rocblas_gemvt_kernel` (`34.83 ms` first-layer JIT gap + `5.28 ms` GPU = `40.1 ms` for `N=1` `shared_expert_gate`!)**.

### 2. Implemented Wave 1 Overhauls (`0` Flat-Scratch Spills Verified via `llvm-readelf --notes`)
1. **`pfg::kernel_bf16_n1` (`wmma_gemm_pfg.cuh`, `wmma_gemm.cu`, `gemm.cu`, `STRATA_PF_BF16_N1` default ON, Lean Thm 57):** `VGPR = 21, SCR = 0`. Replaces `rocblas_gemvt_kernel` for BF16 `M × 1 × K` (`shared_expert_gate`), eliminating the `34.8 ms` first-layer rocBLAS JIT stall + `5.3 ms` GPU overhead.
2. **`gr_write_norm_rs_4s_kernel` (`kernels_gr.cuh`, `kernels.cu`, `STRATA_PF_GR_WRITE_4S` default ON, Lean Thm 58):** `VGPR = 56, LDS = 32 B` (down from `8,224 B`!), `SCR = 0`. Consolidates all `HC = 4` streams of token `t` into 1 block: loads `bo[t]` ONCE (`4×` less `bo` traffic), streams all 4 `R` rows via 128-bit NT load/store with a single `__syncthreads()` and register `ss` reduction.
3. **`pfg::kernel_hcdown_silu` scheduling (`wmma_gemm_pfg.cuh`, Lean Thm 59):** `VGPR = 209` (down from `224`), `SCR = 0`. (`pfg::kernel_bk64` `b_nxt` spilled `12 B` at `VGPR = 256` and was immediately reverted to `VGPR = 250, SCR = 0`.)
4. **`prompt_attn_wmma_pair_kernel` Split-Phase Software Pipeline (`qsa_prompt_attn_wmma.cuh`, Lean Thm 60):** `VGPR = 233, LDS = 18,048 B, SCR = 0`. Splits `fetch()` into `fetch_v(cur)` issued before `QK` WMMA (hiding `V` latency behind `QK` + softmax) and `fetch_k(next)` issued before `V` DPP transpose + `PV` WMMA (reusing dead `K[cur]` registers with 0 extra VGPRs, covering both dense and sparse paths!).
5. **`native_h11p_kernel` Ping-Pong WMMA Schedule (`moe_fused_iq_hip_h11p.cuh`, Lean Thm 61):** Replaces LLVM's 32-`ds_load_b128` hoisting explosion (`178` VGPRs) with bounded `A0/A1 + B_cur/B_nxt` + `__builtin_amdgcn_sched_barrier(0)`:
   - **`native_h11p_kernel<21, GU>` (`IQ3_XXS`)**: **`VGPR 256 → 147` (`-109` VGPRs!), `SCR = 0`**
   - **`native_h11p_kernel<21, Down>`**: **`VGPR 248 → 144` (`-104` VGPRs!), `SCR = 0`**
   - **`native_h11p_kernel<16, GU>` (`IQ2_XXS`)**: **`VGPR 256 → 157` (`-99` VGPRs!), `SCR 20 → 0` (flat-scratch spill eliminated!)**

### 3. Verified Session 10 Wave 1 Measurement & Gates (`SWAP = (0, 0)`)
- **8K Fresh Prefill (`fresh8.ids`, `8,190` tok, `--no-prefill-borrow`, `7,333` resident / `2,840` DMA streamed):**
  - Clean Baseline (`2324c8340`): `1,763.9 ms` (`4,643.22 tok/s` wall / `4,643.3` chunk).
  - Existing opt-in flag screen on `2324c8340`: `GDN_SPLIT` `1,805.3 ms` (`-2.3%`, slower), `GDN_COMPACT` `1,788.2 ms` (`-1.4%`, slower), `H11P_OPT` `1,761.3 ms` (neutral), `PAD_SETPRIO` `1,763.7 ms` (neutral).
  - **Session 10 Wave 1 (single verification run; full 3-run A/B + KLD + 32K Needle next):** **`1,683.0 ms` (`4,866.41 tok/s` wall / `4,866.5` chunk, `-80.9 ms` / `+4.81%` vs clean baseline, `+418.2 tok/s` / `+9.4%` vs Session 7 `4,448.2 tok/s` peak!)**, 8/8 greedy output tokens bit-identical (`247327 52122 177474 96284 149063 105242 178498 14876`), `SWAP = (0, 0)`.
- **Gates:** `hip_pf_cover_test` **ALL OK** (`worst rel 2.17e-06`), `python3 tools/ci_hardware_free_all.py --quick` **8/8 PASS (`266.0 ms`)**, Lean 4 **78 + 12 + 3 PASS (`0 sorry / 0 axiom / 0 warnings`)**, `0` flat-scratch spills across all modified/added kernels.
- **Remaining Gap to Theoretical-Limit Spec (`12,000 tok/s` 8K prefill = `682 ms`):** Currently **`4,866.41 tok/s`** (`1,683.0 ms`, `2.47×` gap, down from `2.70×`!). Next Wave 2 immediately unlocks `STRATA_PF_H11P_B_SHORT=0` (now `0` spills at `~147–157` VGPRs so `B` global loads overlap 100% with WMMA!), `native_h11p` double-buffered `BK=32` / `NW_ROWS=64 × TP=256` + fused `moe_combine16`, fused `in_proj_qkv + in_proj_z`, 60-CU fused `gdn_wmma_scan`, and FP16 prefill `R` KLD screen!

## 2026-12-20 Session 11 — Muse Glimmer 1.5-30B (`IQ3_XXS`) Native RX 7800 XT (`gfx1101`) E2E GPU Engine + Wave 1–5 (`26.86 → 40.54 tok/s`, `+49.7%`, `548 GB/s` IQ3_XXS), Fast `1.06s` Incremental Build & Lean 4 Theorems 62–71 (`88` Proved)

- **Environment & OS Profile:** Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101`, stock clocks, Display `15360 MiB`, Linux swap OFF, `MemorySwapMax=0`, **`SWAP = (0, 0)`** across every run).
- **Model Assets (`/home/pengin0503/muse-glimmer-1.5/`):**
  - Base: `IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` (`11 GiB`, 52 layers: 39 SWA `W=2048` + 13 Global NoPE, `H=6656`, `I=19968`, `Q=4096 (32×128)`, `KV=256 (2×128)`, `V=202048`, `312` IQ3_XXS + `104` Q8_0 + `2` Q4_K + `313` F32).
  - LoRAs: `Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` (`8.3 MiB`, `F32, r=1`) and `muse-glimmer-1.5-30b-fable-5.1-coder-distill-lora-f16.gguf` (`200 MiB`, `F16, r=16`).
- **Lean 4 Formal Verification (`v4.37.1`, `0 sorry / 0 axiom / 0 warnings`):** Added Theorems 62–71 to `proofs/lean/StrataOptProofs.lean` (**88 proved theorems total**): VRAM residency fit (Thm 62), SWA ring slot injectivity (Thm 63), GQA16 Wave32 RoPE (Thm 64), LoRA index bounds (Thm 65), Q8_1 `sudot4` LDS & overflow safety (Thm 66), fused post-norm+pre-norm alignment (Thm 67), Wave 2 2-row/warp + LDS norm (Thm 68), Wave 3 `fdot2` LUT soundness (Thm 69), Wave 4 3-op SWAR sign negate exactness (Thm 70), Wave 5 Q4_K LM-Head & Zero-Recapture HIP Graph soundness (Thm 71).
- **Fast Build & Validation Loop (`tools/FAST-BUILD-GLIMMER-LINUX.sh`, `build-glimmer-ninja`):** Standalone Ninja + `ccache` + ROCm `ld.lld` (`-B/opt/rocm/llvm/bin -fuse-ld=lld`) + split E2E TU (`glimmer_e2e_runner.{hpp,cpp}` + `glimmer_e2e_gfx1101.{hpp,hip}`) cut incremental build from `~27s` → **`1.06s`** (`.hip` only) / **`2.77s`** (`.hip` + `.cpp`), model load = **`0.88s`**.
- **Measured RX 7800 XT Progression (64 tok decode, `4K ctx`, VRAM `weights=10,749.8 MiB`, `kv=130.0 MiB`, `free=5,140 MiB`, all kernels `VGPR 6–64, SCR=0 B`, CPU FP32 parity `cosine=1.00000000` on all 5 core kernels, exact real EN/JA/Code output):**

| Stage | Plain EN (3-run med) | Plain JA (`日本の首都は`) | Uncensored LoRA (`F32, r=1`) | Fable 5.1 Coder LoRA (`F16, r=16`) | Key Optimization |
|---|---:|---:|---:|---:|---|
| v0 Initial E2E | `26.86 tok/s` (`37.22 ms/t`) | `27.08 tok/s` | `25.91 tok/s` | `22.60 tok/s` | Real GGUF E2E (`embd_norm` + Interleaved RoPE + attn gate + softcap) |
| Wave 4 | `36.42 tok/s` (`27.46 ms/t`) | `36.92 tok/s` | `34.24 tok/s` | `29.18 tok/s` | 4-blk/warp IQ3_XXS + 2-row/warp + `__popc` + 3-op SWAR sign + `sudot4_ss` (`548 GB/s` = 87.9% peak) |
| **Wave 5 (Current)** | **`39.73 tok/s`** (peak **`39.77`**, `25.15 ms/t`, **`+47.9%`**) | **`40.54 tok/s`** (`24.67 ms/t`, **`+49.7%`**) | **`37.09 tok/s`** (`26.96 ms/t`) | **`31.51 tok/s`** (`31.74 ms/t`) | + 4-blk/warp Q4_K LM-Head `sudot4_su` + LDS-cached fused post/pre-norm + Zero-Recapture Indirect HIP Graph |

- **Rejected & Reverted (Do Not Repeat):**
  - Byte-level `__builtin_nontemporal_load` (`nt_ld_u8`) + per-block 22 KiB `s_xq8` LDS copy: regressed `37.2 → 59.5 ms/tok` (1-byte SLC-bypass instruction explosion + redundant LDS copies).
  - Wave 3 `fdot2` with 4 KiB `s_grid_h2` + `s_sign_h2` LDS LUT (`STRATA_GLIMMER_FDOT2=1`): regressed `34.7 → 40.5 ms/tok` (wide `uint4`/`uint2` random LDS bank conflicts); kept opt-in OFF.
- **Gates:** `glimmer_test_suite` **115/115 PASS**, `strata-glimmer --self-test` **20/20 PASS**, `python3 tools/ci_hardware_free_all.py --quick` **8/8 PASS (`265.5 ms`)**, Lean 4 **88/88 PASS (`0 sorry / 0 axiom / 0 warnings`)**, `SWAP = (0, 0)`.
- **Next:** Commit & push Wave 1–5 → (1) **DFlash-2 Drafter (`1.8 GiB`, `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) + `M=16` Batched Target Verify** (`40 → 120–250+ tok/s`) → (2) **WMMA Batched Prefill** (`42 → 2,000–6,000+ tok/s`), porting RDNA3 ASM & `lxe/inference-optimization` techniques.

### Session 11 Part 2 (2026-12-20) — **DFlash-2 Block-Diffusion Drafter + `M=16` RDNA3 FP16 WMMA Verify (`79.80 tok/s` Code / `73.54 tok/s` Fable Coder LoRA, `2.00×–2.33×` vs Plain) + `PF64` WMMA Batched Prefill (`532.16 tok/s`, `12.4×`) & Lean 4 Theorems 72–76 (`93` Proved)**

- **External Research Ported (`lxe/inference-optimization` + `llama.cpp/src/models/dflash*.cpp`):**
  - Ported exact Muse-Glimmer DFlash-2 architecture (`target_layers=[2,14,26,38,50]`, `mask_token_id=201818`, two-side grouped dynamic conv `attn_conv_base/proj` + `ffn_conv_base/proj`, NeoX RoPE on drafter vs Interleaved RoPE on target, shared zero-copy `token_embd` & `output.weight`, `2064`-slot SWA KV ring with sliding-window prefill pruning, exact Top-16 + BF16 `selector_{hidden,predecessor,successor}` Markov walk, and Zero-Recapture HIP Graphs for both `M=16` Draft and `M=16` Verify).
- **Lean 4 Formal Proofs (`proofs/lean/StrataOptProofs.lean`, Theorems 72–76, `93/93 PASS`, `0 sorry / 0 axiom / 0 warnings`):**
  - Full VRAM residency fit (`12,970 MiB <= 15,360 MiB`, Thm 72), RDNA3 `16×16×16` FP16 WMMA tile bijection & LDS budget (Thm 73), two-side grouped dynamic conv index soundness (Thm 74), `2064`-slot SWA ring headroom (Thm 75), lossless greedy verify progress `1 <= L <= 16` & selector bounds (Thm 76).
- **New Kernels (`engine/src/glimmer/hip/glimmer_dflash2_gfx1101.{hpp,hip}`, `TOTAL KERNELS WITH SCR > 0: 0` via `llvm-readelf --notes`):**
  - Packed FP16 `v_pk_mul_f16` (`__hmul2`) + `s_grid_h2[256]` + `v_permlanex16_b32` (`shfl_xor16_half16`) RDNA3 FP16 WMMA for `IQ3_XXS`, `Q4_K`, `Q8_0` (Split-K=8 on `W_k/W_v`), `BF16`, Fused `W_q+W_gate`, Split-K=2 `FFN_down`, Fused `Gate+Up+SiLU`, and `PF64` (`BM=64, BK=128`, `VGPR=149/216, SCR=0`) Prefill.
- **Measured RX 7800 XT Results (`Display 15360 MiB`, `SWAP = (0, 0)`, `VRAM free = 3,260 MiB` Plain / `3,060 MiB` with Fable Coder LoRA, 100% bit-exact lossless greedy parity vs Plain):**
  - **DFlash-2 Code (Plain, 256 tok, 3-run med):** **`79.54 tok/s`** (peak **`79.80 tok/s`**, `12.53 ms/tok`, **`2.00×`** vs Wave 5 Plain `39.73`, **`2.97×`** vs v0 `26.86`; `avg_accept = 5.31 tok/r`, `66.57 ms/r`: `draft=8.20, verify=57.44, ctx=0.92 ms`).
  - **DFlash-2 + Fable 5.1 Coder LoRA (`F16, r=16`, 256 tok):** **`73.54 tok/s`** (**`2.33×`** vs Wave 5 LoRA `31.51`; `avg_accept = 5.80 tok/r`, `78.81 ms/r`).
  - **DFlash-2 EN (64 tok):** **`47.28 tok/s`** (`avg_accept = 3.06 tok/r`, `64.78 ms/r`, 100% bit-exact token IDs vs Plain).
  - **WMMA Batched Prefill (`PF64`, `0` spills):** `674` tok in **`1,266.5 ms` (`532.16 tok/s`, `12.4×` vs `42.8 tok/s`)**; `2,690` tok in **`6,144.2 ms` (`437.81 tok/s`, `10.2×`)**.
- **Rejected & Reverted (Do Not Repeat on `M=16` `gfx1101`):**
  - `s_W[64][100]` uint16 LDS weight staging (`verify` regressed `64 → 120.5 ms`), `1`-Wave32/block zero-LDS `M=16` WMMA (`64 → 129.9 ms`), `sudot4 M=16` (`64 → 85.4 ms`, compute-bound on `18.7 TOPS` `v_dot4` vs `74.65 TFLOPS` FP16 WMMA), `BN=32` `27 KiB` coop LDS dequant (`64 → 83.9 ms`).
  - Confirmed DFlash-2 A/B invariants: `embd_norm=0 > 1` (`3.53` vs `3.26`), `selector=1 > 0` (`3.53` vs `3.34`), `target_layers=[2,14,26,38,50]` (`3.53` vs `2.82`), `logit_scale=1.0/cap=0` (`3.53` vs `2.40`), `RoPE=NEOX > NORM` (`3.53` vs `2.49`).

### Session 11 Part 3 (2026-12-20) — **16-Row Tile-SOA Weight Repack (`84.16 tok/s` Code / `77.60 tok/s` Fable LoRA) + 256K `Q8_0` Global KV (`1,846.6 MiB` full / `299.6 MiB` auto-grow) + Real GPU SSE `--serve` + Strata Desktop App Integration & Lean 4 Theorems 77–80 (`97` Proved)**

- **Lean 4 Formal Proofs (`proofs/lean/StrataOptProofs.lean`, Theorems 77–80, `97/97 PASS`, `0 sorry / 0 axiom / 0 warnings`):**
  - 16-row Tile-SOA `IQ3_XXS`/`Q4_K` load-time weight repack bijection & `0 B` extra permanent VRAM invariance (Thm 77), 256K `Q8_0` Global 13-layer KV (`1,768 MiB` exact) + 39-layer FP16 SWA (`79 MiB`) VRAM residency fit `14,696 MiB ≤ 15,360 MiB` (Thm 78), single-read tiled Batched LoRA LDS fit `8,192 B ≤ 65,536 B` (Thm 79), and overlapped side-stream DFlash-2 context commit ordering (Thm 80).
- **Measured RX 7800 XT Results (`Display 15360 MiB`, `SWAP = (0, 0)`, 100% bit-exact greedy parity vs Plain):**
  - **16-Row Tile-SOA Repack (`REPACK16`, `67.7 ms` load repack, `0 B` extra VRAM, `≤ 16 MiB` transient) + Fast Single-Read Tiled Batched LoRA:**
    - DFlash-2 Code (Plain, 256 tok): **`84.16 tok/s`** (`+5.8%` vs `79.54`; `verify = 54.53 ms`, `draft = 7.67 ms`, `ctx = 0.92 ms`, `avg_accept = 5.31 tok/r`, 100% bit-exact token IDs).
    - DFlash-2 + Fable 5.1 Coder LoRA (`F16, r=16`, 256 tok): **`77.60 tok/s`** (`+5.5%` vs `73.54`; `avg_accept = 6.07 tok/r`, `verify = 69.89 ms`).
    - DFlash-2 + 256K Context (`--ctx 262144`) + **2 Stacked LoRAs (`Fable 5.1 Coder + Uncensored`)**: **`58.22 tok/s`** (`verify = 69.72 ms/r`, `kv = 299.6 MiB` auto-grow 32K→256K, `VRAM free = 2,886 MiB`, `SWAP = (0, 0)`).
    - DFlash-2 + 256K Full Preallocated (`STRATA_GLIMMER_PREALLOC_KV=1 --ctx 262144`, 0 LoRA): **`kv = 1,846.6 MiB`**, `VRAM free = 1,542 MiB`, **`verify = 52.74 ms/r`**, `SWAP = (0, 0)`, and **3,112-token Needle retrieval beyond 2048 SWA window PASS** (`Q8_0` Global layers verified!).
  - **Real GPU OpenAI-Compatible SSE Server (`strata-glimmer --serve --model ...`) + Strata Desktop App Integration:**
    - Live UTF-8-safe SSE streaming `/v1/chat/completions`, `/v1/models`, `/v1/status`, `/health`, and `0 ms` hot LoRA scale updates via `POST /v1/lora` (no model reload).
    - Integrated into Strata Desktop App (`app/host/server/glimmer-launcher.mjs`, `model-providers.mjs`, `index-routes-core.mjs`, `app/host/src/components/GlimmerLocalCard.tsx`, `Serving.tsx`, `tools/SERVE-GLIMMER-DESKTOP.sh`): `tsc --noEmit` PASS, `vite build` PASS (`2.93s`), `model-providers.test.mjs` **7/7 PASS**.
- **Rejected & Reverted (Do Not Repeat):**
  - `s_sign_mask[16]` LDS LUT + `#pragma unroll 2` on `ib32` inside `REPACK16` WMMA: regressed `verify` `54.53 → 59.47 ms` (extra LDS bank conflicts + reduced ILP).
  - Pre-allocating full 256K KV (`1,847 MiB`) + 2 LoRAs (`209 MiB`) simultaneously on Display GPU (~`1.5 GiB` desktop compositor overhead): pushed total VRAM past Display TTM eviction threshold (`verify` regressed `69 → 284 ms`); fixed via auto-growing `Q8_0` Global KV (`32K → 64K → 128K → 256K`, `VRAM free = 2,886 MiB`) + `16 MiB` repack buffer.
- **All Gates PASS:** `glimmer_test_suite` **115/115**, `strata-glimmer --self-test` **20/20**, `--verify-gpu-cpu` **8/8** (`cosine = 0.99999993–1.00000000`), Lean 4 **97/97**, `ci_hardware_free_all.py --quick` **8/8**, `app/host` typecheck + build + **7/7** tests, `SWAP = (0, 0)`.

---

### Session 11 Part 8 (2026-12-21) — Wave32 DPP Reduction Broadcast Fix + FP16 IQ3 A-Swap + Opt-in Int8-WMMA IQ3 Verify (`verify 50.59 -> 45.72 ms/r`, 128 tok `86.24 -> 94.38 tok/s`)

- **Full Report:** [docs/research/RX7800XT_GLIMMER_IQ3_I8_WMMA_2026_12_21.md](research/RX7800XT_GLIMMER_IQ3_I8_WMMA_2026_12_21.md)
- **Critical Correctness Fix:** `warp_sum32` (`glimmer_dflash2_gfx1101.hip`) and `wave32_sum` / `wave32_max` (`glimmer_e2e_gfx1101.hip`) used DPP `update_dpp(0x108/0x104/0x102/0x101)` as an all-lane reduction, but on `gfx1101` it produced a per-16-lane suffix scan (full sum only in lane 0/16). Added one `v = __shfl(v, 0, 32)` broadcast. Restored `--verify-gpu-cpu` **8/8 PASS** (`rmsnorm_blk0` `max_abs_err 660.9 -> 0.0`, all cosines `0.99999993–1.00000000`) and corrected real model output/quality.
- **FP16 IQ3_XXS A-Swap:** Replaced `is_hi` B-fragment selects with lane-dependent A-fragment K offsets in single/pair/fused_gu WMMA (`M<=16, REPACK16`), bit-exact greedy tokens, ~0.7–0.9 ms/r verify gain.
- **Opt-in int8-WMMA IQ3 Verify (`STRATA_GLIMMER_IQ3_I8_WMMA=1`, default OFF):** Signed-grid 4096-entry LDS LUT + per-32-block int8 activation quantization + `v_wmma_i32_16x16x16_iu8` for fused_gu / pair / single; single uses internal split-2 K-block double buffering; gated to verify (`M<=16 && repacked16_ && (logits_all || !compute_last_logit)`) so prefill stays FP16.
  - 64 tok (3-run med): default `verify=50.59 ms/r, draft=7.64, round=58.23, acc=3.32, 56.94 tok/s`; i8 `verify=45.72 ms/r (-9.6%), draft=7.65, round=53.37, acc=3.00, 56.24 tok/s`.
  - 128 tok (3-run med): default `verify=51.17 ms/r, draft=7.73, round=58.90, acc=5.08, 86.24 tok/s`; i8 `verify=46.14 ms/r (-9.8%), draft=7.69, round=53.83, acc=5.08, 94.38 tok/s (+9.4%)`.
  - Quality proxy (FP16 prefill, first 16-row verify logits over V=202048, 4 prompts): **KL mean 0.000305 / median 0.000260 / p95 0.000986 / max 0.001739**, argmax **64/64**. Full KLD / Needle gate still required before enabling by default.
- **Rejected/Reverted:** direct global A (53.4 ms/r), packed global A (62.2 ms/r), unsigned 256-LUT + SWAR sign (48.7 ms/r), unroll4 (57.2 ms/r), split2 pair (pair 98.8 -> 110.4 us, reverted). split2 single kept (141.1 -> 127.6 us). Next candidate: reduce single VGPR 241 (<=224) to recover 2-block occupancy, extend exact FP16 A-swap to Q4_K/LM-head/draft.
- **Gates (final):** `strata-glimmer --self-test` **20/20**, `glimmer_test_suite` **130/130**, `--verify-gpu-cpu` **8/8**, `ci_hardware_free_all.py --quick` **12 PASS / 0 FAIL / 2 SKIPPED**, `/proc/swaps` empty (`SWAP = (0, 0)`).






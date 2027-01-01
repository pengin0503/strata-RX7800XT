# Strata `MIX1 v1` (`Qwen4-35B-A3B-mix-s.mix`) — Wave 8–11 Engineering Design Document

<!-- docs-status: historical -->
> **履歴 / Historical reference.** 2026-12-09 の設計・調査結果。現在の作業順は別。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

- **Date**: `2026-12-09`
- **Branch / Baseline**: `rx7800xt-opt` (post-PR #24 merge `5b176249c`, Wave 7C `e2d843df3`)
- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 624 GB/s GDDR6, 37.3 TFLOPS FP16 WMMA, 16 GB VRAM) + Ryzen 7 9700X + 32 GB DDR5-5600
- **OS Profile**: Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`linux-display`, `STRATA_HIP_SAFE_CAP_MIB=15360`; `linux-headless` `15872` deferred on user hold)
- **Approved Roadmap**: **Phase C (Balanced)** — Stage 1 (Fast Decode + Prefill + `--kv int8/k8v4`) → Stage 2 (JA FR-Spec + Async PLE) → Stage 3 (Prefill WMMA + QSA FA) → Stage 4 (`strata-mix --serve` + Web UI / Auto-Tuner)
- **Quality & Safety Invariants**:
  - Strict `0 B` SSD spill (`pswpin_delta == 0 && pswpout_delta == 0`, `STRATA_DRIVE_TEMP` UNSET).
  - Precision locks: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`.
  - Combined quality budget: **`ΔKLD <= 0.005`** (hard cap `<= 0.006`, user upper bound `< 0.01`); bit-exact (`ΔKLD = 0.000`) preferred wherever possible.
  - All new optimizations default **OFF (opt-in)** until verified on real `gfx1101` hardware; untouched paths `engine/src/split/` and `engine/src/inkling2/` strictly preserved.

---

## 1. Ground-Truth Wave 7C `rocprofv3` & ISA Baseline

### 1.1 Current Best Measured Performance (`linux-display`, `15360 MiB`, `0-SSD PASS`, `ΔKLD = 0.000`)

| Workload | Wave 7C Current | Phase C Target | Notes |
| --- | ---: | ---: | --- |
| **Code Decode (`160 tok`, `--spec 3`)** | **`136.15 tok/s`** (`7.34 ms/tok`) | **`155–170 tok/s`** | `ΔKLD = 0.000` |
| **JA Decode (`160 tok`, `--spec 1/2`)** | **`97.41 tok/s`** (`10.27 ms/tok`) | **`112–125 tok/s`** | `ΔKLD = 0.000` (with JA FR-Spec) |
| **16K Prefill (`chunk=2048`)** | **`1,788.6 tok/s`** (`9.16 s`) | **`2,600–2,900 tok/s`** | Wave 9A–9C |
| **32K Prefill + Needle 3/3** | **`1,707.8 tok/s`** (dec `115.66`) | **`2,400+ tok/s`** (dec `130+`) | Needle `3/3 PASS` |
| **96K Prefill + Needle 3/3** | **`1,096.6 tok/s`** (dec `93.45`) | **`1,700+ tok/s`** (dec `110+`) | `100%` VRAM via `--kv int8` |
| **192K Prefill + Needle 3/3** | **`465.4 tok/s`** (dec `34.89`) | **`1,200+ tok/s`** (dec **`85–100`**) | `100%` VRAM via `--kv k8v4` |

### 1.2 Exact Steady-State Decode GPU Busy vs. Idle Audit (`rocprofv3`, 10 Rounds, `--spec 3`)

- **Wall time**: `24.29 ms/rnd` (profiled; `22.46 ms/rnd` unprofiled)
- **GPU Busy (union across streams)**: `19.10 ms/rnd` (**78.6%**)
- **Total GPU Idle**: **`5.19 ms/rnd` (21.4%)**
  - **Inter-kernel dispatch gaps (`<= 50 us`)**: `1,248.7` gaps/round × `3.48 us` avg = **`4.35 ms/rnd` (17.9% of total wall time!)**
  - **Host / CPU PLE sync gaps (`> 50 us`)**: `2.1` gaps/round = **`0.84 ms/rnd`** (top gaps `688–824 us`)
- **Total dispatches/round**: **`1,410.7`** — dominated by micro-kernels (`1.2–3.8 us` compute + `3.48 us` KFD dispatch penalty each):
  - `fwht128_batch_kernel`: `160.0/rnd` (`0.187 ms` compute + `0.557 ms` gap = `0.744 ms/rnd`)
  - `hc_norm_w32_kernel`: `99.0/rnd` (`0.212 ms` + `0.345 ms` gap)
  - `__amd_rocclr_copyBuffer`: `51.1/rnd` (`36` inside untouched `q4lite` QSA `attn_window_dev`/`commit_pos`, `~15` in `mix_main.cpp`/`mix_mtp_drafter.hpp`)
  - `hc_inject_w32` (`43`), `mix_swiglu_mul` (`43`), `moe_swiglu_fwht128` (`40`), `moe_dedup_plan` (`40`, `0.285 ms` + `0.14 ms` gap), `norm_rope` (`39`), `k_gemv_pair` (`30`), `mix_gdn_gates` (`30`), `gdn_conv_l2` (`30`), `gdn_conv_commit` (`30`).

### 1.3 AMDGCN ISA Audit (`mix_mad1_gemv_batch_kernel<5, true, 4, 8, 4>`)

From `clang++ -S --cuda-device-only --offload-arch=gfx1101`:
- `v_mad_u32_u24`: `32`, `v_sad_u8`: `32`, `global_load`: `22`
- **`ds_bpermute`: `180`**, **`s_waitcnt`: `182`**
  - `160` `ds_bpermute` from `8 rows × 4 tokens × 5 stages` of `__shfl_xor(..., 32)` reduction + `20` from `unpack_4codes<5>`.
  - Every `ds_bpermute` emits `s_waitcnt lgkmcnt(0)` on `gfx1101`, stalling the SIMD execution pipe.

### 1.4 Qwen4 248,320 Vocabulary & FR-Spec 48K Coverage Audit

Measured directly on `pack-iq3xxs/tokenizer/vocab.json` (`248,320` entries):

| ID Range | Japanese Kana (`0xE3`) | CJK Kanji (`0xE4..0xE9`) | Other (EN/Code/Bytes) |
| --- | ---: | ---: | ---: |
| `0..24,575` | `35` | `6` | `24,535` |
| `24,576..36,863` | `32` | `0` | `12,256` |
| `36,864..99,999` | `134` | `4,275` | `58,727` |
| `100,000..199,999` | `2,797` | `48,352` | `48,851` |
| `200,000..248,319` | `2,576` | `1,127` | `44,617` |
| **Total** | **`5,574`** | **`53,760`** | **`188,986`** |

- **Finding**: Current FR-Spec 48K (`49,152` rows = `49.5 MiB`) reserves `36,864` rows for `0..36863` and `5,507` for Kana, leaving only **`6,741` Kanji rows (12.5% of Kanji)**, overwhelmingly biased toward Chinese-first IDs (`36,864..105,000`).
- **MALL Headroom**: RX 7800 XT has a **`64 MiB` MALL** (`14.5 MiB` currently unused by FR-Spec). Expanding to `57,344` rows (`56K` = `57.8 MiB < 64 MiB`) with `20,480` EN/Code + `5,574` Kana (100%) + **`31,250` Kanji (58.1%, 4.6× more Kanji)** stays 100% MALL-resident at **`ΔKLD = 0.000`**.

---

## 2. Stage-by-Stage Technical Design (Phase C)

### Stage 1: Fast Decode + Prefill + Long-Ctx KV Compression

#### 1-1. `--kv int8` / `--kv k8v4` (`engine/src/mix/mix_main.cpp`)
- **Reuse existing `libq4lite_gpu.a` support**: `strata::q4lite::attn_set_kv_format(fmt)` (`kKvFp16=0`, `kKvInt8=1`, `kKvK8V4=3`; **reject `kKvFp8=2`** to enforce `STRATA_KV_FP8=0`).
- **CLI**: Add `--kv fp16|int8|k8v4` (default `fp16`).
- **Dynamic `kv_res_mib` formula**:
  - `fp16`: `20 MiB / 1K ctx`
  - `int8`: `11 MiB / 1K ctx` (`~1.88 GiB` at 192K)
  - `k8v4`: `9 MiB / 1K ctx` (`~1.44 GiB` at 192K → `11.94 + 1.44 + 0.44 = 13.82 GiB < 15.00 GiB` → **100.0% of all 10,240 experts stay in VRAM at 192K!**)
- **VRAM / Residency Budget (`15360 MiB` display / `15872 MiB` headless)**:
  - `96K` (`--kv int8`): `11.94 + 1.05 + 0.44 = 13.43 GiB` → **100% VRAM**
  - `192K` (`--kv k8v4`): `11.94 + 1.44 + 0.44 = 13.82 GiB` → **100% VRAM**
  - `256K` (`--kv k8v4`): `11.94 + 1.92 + 0.44 = 14.30 GiB` → **100% VRAM** (display) / `1.20 GiB` spare (headless)
- **Gate**: Full-vocab KLD (`int8 <= 0.0005`, `k8v4 <= 0.002`) + 96K/192K/256K Needle `3/3 PASS` + `0-SSD PASS`.

#### 1-2. Wave 8A: RDNA 3 DPP Reduction + `moe_dedup_down` `NUM_WAVES=2` (`mix_mad1_gfx1101.cu`)
- **Opt-in flags**: `STRATA_MIX_DPP_REDUCE=1`, `STRATA_MIX_MOE_DOWN_W2=1` (default OFF).
- **RDNA 3 Wave32 DPP helper** (replaces 4 of 5 `__shfl_xor` stages with 1-cycle zero-`lgkmcnt` VALU DPP):
  ```cpp
  __device__ __forceinline__ float wave32_sum_dpp(float v) {
      v += __hip_ds_swizzlef_N<...>(v); // or __builtin_amdgcn_mov_dpp(v, 0x111, 0xf, 0xf, true) row_shr:1
      // Stages: quad_perm(1,0,3,2) [xor 1], quad_perm(2,3,0,1) [xor 2],
      //         row_shr:4 / row_shl:4 [xor 4], row_shr:8 / row_shl:8 [xor 8],
      //         single __shfl_xor(v, 16, 32) [cross-row 16]
  }
  ```
  - Cuts `ds_bpermute` from `160 → 32` (-80%) in `mix_mad1_gemv_batch_kernel`, `mix_mad1_gemv_multi_batch_kernel`, and `dedup_chunk_body`.
  - **Bit-exactness**: Verify `diff = 0` (`ΔKLD = 0.000`); if FP32 association order differs by 1 ULP, verify `mean_ΔKLD < 1e-6`.
- **`moe_dedup_down` `NUM_WAVES=2` (`K=512`, `nkb=4`) + `C=1` `CHUNK_ROWS=32`**:
  - Currently `NUM_WAVES=4` runs only 1 `blk_k` per wave (`4×` warmup cost for 16 rows).
  - Switching `down` to `NUM_WAVES=2` (`64` threads/WG) gives 2 `blk_k`/wave, halves LDS & barrier count, and increases WGs/SIMD.
  - Adding `CHUNK_ROWS=32` for `C=1` cuts `u2` warmup overhead from `5/16 (31.3%)` → `5/32 (15.6%)`.
  - **Mandatory compile check**: Verify `SPILL == 0` and `VGPR <= 96` via `clang++ -S --offload-arch=gfx1101`.

#### 1-3. Wave 8B: Micro-Kernel Fusion Pack (`-310` dispatches/round, `STRATA_MIX_MICRO_FUSE=1`)
Target the `4.35 ms/rnd` dispatch-gap overhead in `mix_main.cpp` + `mix_mad1_gfx1101.cu` (all `ΔKLD = 0.000`):
1. **`mix_hc_norm_down_inject_bf16_batch_f32`** (`-80` launches/rnd): Compute RMSNorm over `d_h[t, c, d]` inline before `w_down`/`w_inject` dot products, storing `d_hn` for `hc_up_mix`.
2. **`mix_mad1_gemv_hc_inject_batch_f32`** (`-40` launches/rnd): Fuse `hc_inject` (`d_h[t,c,d] += raw[t,c] * y[t,d]`) directly into the epilogue of `gdn.out` (30L) and `attn.o` (10L) where `tid < CHUNK_ROWS * T` already holds `sum = y[t, row]`.
3. **`mix_gdn_ab_gates_batch_f32`** (`-30` launches/rnd): Fuse `gemv_f32_pair(a, b)` + `mix_gdn_gates_f32` (`softplus(a + dt_bias) * ssm_a`, `sigmoid(b)`) into a single 32-row Wave32 kernel.
4. **`mix_swiglu_fwht128_batch_f32`** (`-40` launches/rnd): Fuse `mix_swiglu_mul_f32(d_sh_g, d_sh_u)` + `mix_fwht128_batch_f32(d_sh_a, d_sh_ar)` on `stream2` (same pattern as `moe_swiglu_fwht128_kernel`).
5. **`mix_router_top8_dedup_plan_f32`** (`-40` launches/rnd, cuts `0.63 + 0.285 + 0.14 = 1.05 ms/rnd` → `~0.45 ms/rnd`): Single-launch Wave32 router (`2048×256` BF16/FP32 GEMV + shared-gate + top-8 selection + inline `Mix1DedupPlan` construction in LDS).
6. **`fwht128` epilogue fusion** (`-80` launches/rnd): Fuse `fwht128` into `gdn_step_norm_multi` (30L) and `mix_hc_up_mix` (keep 4-col `512`-block layout proven faster than 8-col; evaluate 2-stage or L2-warm `fwht128` carefully in A/B).

#### 1-4. Wave 9A: Prefill Glue Fusion + GPU MoE Bucketing (`STRATA_MIX_PF_FUSE=1`, `ΔKLD = 0.000`)
Eliminate `~130–160 ms / 2K chunk` (`16K: 1,788 → ~2,200–2,350 tok/s`):
1. **`mix_fwht128_to_f16_kernel`**: Write FP16 directly out of FWHT128, completely deleting `mix_f32_to_f16_kernel` (`47.2 ms / 2K chunk`).
2. **`mix_gdn_conv_l2_prefill_f32`**: Coalesced Wave32 1D depthwise `k=4` causal conv + SiLU + L2 norm (`~450+ GB/s` vs current `q4lite` `41 GB/s`, saving `~40 ms / 2K chunk`).
3. **`mix_router_prefill_wmma_f32`**: Run `M×256` router projection via `mix_f16_wmma_gemm` + lightweight top-8 softmax kernel (`55.8 ms → ~10 ms`, saving `~45 ms / 2K chunk`).
4. **`mix_moe_bucket_gpu_f32`**: 2-pass GPU counting sort (`256` bins in LDS → prefix sum → write `p_gather`, `p_scatter_w`, `p_tasks` directly on GPU). Eliminates **all 40 D2H/H2D host syncs per prefill chunk** (320 stalls per 16K prefill).

---

### Stage 2: Japanese MTP Boost + Async CPU PLE

#### 2-1. Language-Adaptive FR-Spec 56K MALL Profile (`engine/src/mix/mix_mtp_drafter.hpp`)
- **Opt-in flag**: `STRATA_MTP_FRSPEC_PROFILE=default|ja|balanced` (default `default` = existing 48K).
- **`ja` profile (`57,344` rows = `57.8 MiB < 64 MiB MALL`, `ΔKLD = 0.000`)**:
  1. `0..20,479`: `20,480` core ASCII/EN/code/byte tokens.
  2. `248,040..248,079`: `40` chat/thinking special tokens.
  3. All `5,574` Japanese Kana tokens (`100%` coverage).
  4. `31,250` CJK Kanji tokens (`58.1%` coverage, prioritizing JIS Joyo Kanji / Japanese compounds first).
- **A/B Verification**: Measure JA `--spec 1`, `--spec 2`, `--spec 3`, `--spec auto` acceptance rate, `tok/rnd`, and exact output diff (`diff = 0`).

#### 2-2. Async CPU PLE Prefetch + MTP BF16 Pair Fusion
- Overlap CPU PLE row lookup (`~0.65 ms/rnd`) with MTP chain drafting using a dedicated worker thread + double-buffered `h_ple_pinned[2]` + `hipMemcpyAsync` on `stream2`.
- Apply Wave 7A's `pair` fusion to MTP's `mix_bf16_gemv_batch` (`qkv+z`, `sh_gate+sh_up`).

---

### Stage 3: Prefill Roofline Push (`16K: 2,600–2,900 tok/s`)

#### 3-1. Wave 9B: MoE & Dense WMMA Specialization (`ΔKLD = 0.000`)
- Template `mix_mad1_moe_prefill_wmma_kernel<int BITS, bool LARGE_M>` (`BITS ∈ {2,3,4}`, `LARGE_M = (m_len > 16)`) to remove runtime `switch(desc.bits)` and `if (m_len > 16)` register bloat → target **`VGPR 191 → <= 112`** (2× occupancy, `-50–65 ms / 2K chunk`).
- Double-buffer `sA`/`sB` in `mix_f16_wmma_gemm_128x128_kernel` (or test `128×64` tile at `VGPR <= 128`, 2 WGs/SIMD) to lift dense WMMA from `24.2 → ~31 TFLOPS` (`-35–55 ms / 2K chunk`).

#### 3-2. Wave 9C: QSA RDNA 3 WMMA FP16 FlashAttention (`STRATA_MIX_QSA_WMMA_FA=1`, `ΔKLD <= 0.001`)
- Port `tools/patches/hip_prototypes/d256_wmma_fa_gfx1101.cuh` (`d=256`, `P=2`/`P=4` d-partitioned, `<= 31.5 KiB` XOR-swizzled LDS, `<= 120` VGPRs, 0 spills, GQA 8:1) into `strata-mix` prefill attention.
- Cuts 10-layer QSA attention `129.8 ms → ~45 ms` at 2K and gives **+30–50%** speedup at 32K/96K/192K.

---

### Stage 4: Productionization (`strata-mix --serve` + Web UI / Auto-Tuner)

#### 4-1. `engine/src/mix/mix_serve.hpp` (`q4_serve.hpp` Wire-Compatible)
- **Protocol**: Exact `q4_serve.hpp` stdin/stdout line protocol:
  - Startup: `INFO engine=strata-mix-serve-0 arch=qwen4exp_mix1 backend=hip ...` → `READY <max_ctx> stop`
  - Request: `GEN <max_new> [temperature=F top_p=F top_k=N min_p=F seed=N penalty_repeat=F penalty_freq=F penalty_present=F penalty_last_n=N pen_from=N] id,id,...`
  - Stream: `[RESUME n]`, `PP <done> <total> <ms> <tok/s>`, `T <id>`, `STAT ...`, `DONE ...`
  - Control: `STOP`, `QUIT`
- **Sampling**: Reuse existing `engine/include/strata/core/phase_sampling.hpp` (greedy fast-path when `temperature == 0`, full sampler when `temperature > 0`; disable MTP or use coupled draft sampling when `temperature > 0`).
- **Multi-Turn Prefix Reuse (`RESUME n`)**: Keep resident `last_tokens` vector, GDN recurrent state, PLE conv history, and QSA KV cache across requests; if new prompt extends `last_tokens`, skip prefill for the matching prefix and emit `RESUME n`.

#### 4-2. `terminal/serve/server.py` & `app/host` Integration
- Allow `terminal/serve/server.py` (`StrataEngine`) to spawn `strata-mix --serve` with the recommended `mix-s` flags (`STRATA_MIX_DEDUP_MOE=1 STRATA_MIX_FUSE_DENSE_PROJ=1 STRATA_MTP_FRSPEC_48K=1 --kv int8 --graph 1`).
- Connect `app/host/server/rx7800xt/os-runtime-profile.mjs` and `tools/strata_zero_config_autotuner.py` so Web UI / Tauri Desktop users get `mix-s` out of the box with 0-SSD and `Rx7800XtContextRing`.

---

## 3. Confirmed Dead Ends (Do Not Re-Attempt)

1. Lossy GPU re-quantization of `mix-s` 5-bit MAD1 dense weights (`dense_i8/q4/q5`) or target `i8 lm_head` (`lmhead_q4`): `mean_ΔKLD = 0.019–0.228 > 0.01`.
2. `mix_mad1_gemv_batch_kernel` `CHUNK_ROWS=16` for `T >= 2` (`-10%` VGPR pressure).
3. 8-column `mix_hc_up_mix_bf16_batch_kernel` (`256` blocks, `-2.5%` LDS bloat + halved wave hiding).
4. `CurveK K=4` (`--spec 4`) as default (`-11.4%`); keep `--spec auto` capped at `K=3` unless `ema_acc > 0.92`.
5. `Auto-SAM` `min_match=3` on short prose/code (`-8.2%`); use `min_match >= 4` for repetitive/JSON/copy-edit workloads.
6. `STRATA_HC_Q8=1`, `STRATA_KV_FP8=1`, `STRATA_DRIVE_TEMP` set, or LDS LUT for `mad1_decode_q` (20-cycle bank-conflicted LDS slower than 4-cycle `v_mad_u32_u24`+`v_sad_u8`).

---

## 4. Verification & Logging Discipline

For every sub-wave above:
1. Create a feature branch off `rx7800xt-opt` (e.g., `feat/mix-s-wave8-10`).
2. Verify `SPILL == 0` via `clang++ -S --cuda-device-only --offload-arch=gfx1101` before benchmarking.
3. Run 1-variable A/B (`OFF` vs `ON`) on Code (`--spec 3`), JA (`--spec 1/2`), 16K Prefill, and 32K/96K/192K Needle `3/3`, checking `/proc/vmstat` `swap_delta == 0` and exact `ΔKLD`.
4. Record **both wins and failures/dead ends** in `docs/MIX1_OPT_LOG.md` (`<= 15 KB`) and `docs/RX7800XT_MEASURED_LEDGER.md`, then run `python3 tools/ci_hardware_free_all.py --quick` and `python3 tools/agy_pr24_readiness_report.py`.

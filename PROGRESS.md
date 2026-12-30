# PROGRESS.md — Qwen4-35B-A3B port + optimisation on rx7800xt-opt

Branch: `rx7800xt-opt` (unified with `origin/ink-opt/all` at `8e168a467`, remote `ink-opt/all` deleted).

## Branch Setup (completed)
- Fast-forwarded local `rx7800xt-opt` to `origin/rx7800xt-opt` (`0e4acf425`).
- Merged `origin/ink-opt/all` (`4fd9b9533`) cleanly into `rx7800xt-opt` (`8e168a467`).
- Pushed `rx7800xt-opt` to `origin` and deleted remote branch `origin/ink-opt/all`.

## Step 0 — Inkling optimisation harvest & Qwen4 transfer map (completed)
- Audited measured records in `docs/research/kvq-ab-results.md`, `docs/research/kvq-followup-results.md`, and git history.
- Wrote `docs/research/qwen4-transfer-map.md`.

## Step 1 — PR #7774 intake & HIP/gfx1101 build (completed)
- Cherry-picked all 9 commits from upstream PR #7774 (`89561aaaf..a785bd931`) onto `rx7800xt-opt` (`e72c484ce`).
- Zero Inkling files (`ink_*`) modified — Inkling bit-identity preserved.
- Added HIP fallback kernel (`hip_gemm_fallback_kernel<kBf16>`) in `engine/src/prefill/gemm.cu` for shapes where Windows/ROCm `rocBLAS` `cublasGemmEx` returns `hipErrorInvalidDeviceFunction` on `gfx1101` (caches failure once, zero impact on working paths).
- Built `build-q4lite-gfx1101/strata.exe` cleanly for HIP / `gfx1101`.

## Step 2 — GGUF split & pack creation (UD-IQ3_S, no requantisation) (completed)
- Split `UD-IQ3_S` into 40-block trunk view (`1021 tensors, 320 splits, blk.40 MTP excluded`) and packed `pack-trunk40` (`--compat-bf16`, `vocab 248320, pre qwen4`) + 40×256 `expert-profile.bin`.
- UD-Q4_K_M download was not needed.

## Step 3 — Verification gate vs llama.cpp b12973 (PASSED)
- Greedy 128-token generation on RX 7800 XT (`UD-IQ3_S`, 32K, `--kv int8`, `--spec 2`):
  - **ja**: `first_tok_match=True`, `greedy32=18/32` (tokens 1–18 exact match), **57.86 tok/s**, natural Japanese, zero collapse.
  - **code**: `first_tok_match=True`, `greedy32=31/32` exact match, **57.02 tok/s**, valid Python, zero collapse.

## Step 4 — First measurements (32K + 64K/128K/256K sweep) (completed)
- 32K (`p=4K`): prefill **2,045.26 tok/s**, decode **136.21 tok/s** (synth), RAM **23.88 GB / 31.19 GB** (vs `llama.cpp` 29.6–30.4 GB).
- 32K (`p=16K`): prefill **2,213.69 tok/s**, decode **111.17 tok/s** (synth), RAM **23.90 GB**.
- 64K / 128K / 256K (`--kv-resident 20480`, `p=4K`): prefill **2,033 / 2,007 / 1,975 tok/s**, decode **132.9 / 134.0 / 132.5 tok/s** (synth), RAM **24.57 / 25.03 / 26.36 GB**.
- Wrote `docs/research/qwen4-rx7800xt-results.md`, `SUMMARY.md`, and `implementation.patch`.


---

# Phase 0 + Wave 1 (T9 / T10 / 5-4) on `rx7800xt-opt`

## Phase 0 — Measurement Pack & 1-Variable A/B (completed)
- Rebuilt `build-q4lite-gfx1101/strata.exe` and `tune_hipblaslt.exe` from HEAD (`3c9e51f7a`).
- Established baseline KLD vs `llama.cpp` `b12973` Vulkan (`STRATA_DUMP_FIRST_LOGITS` vs `top_logprobs` top-64):
  - `ja`: KLD = `0.000614` (top-1 match True, greedy32 25/32, 58.97 tok/s)
  - `code`: KLD = `0.015768` (top-1 match True, greedy32 31/32, 57.47 tok/s)
- Completed 1-variable A/B sweeps (`STRATA_GDN_CHUNKED=1`, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_WMMA_GEMM=1`, `STRATA_PF_GEMM=1`, `STRATA_PF_GEMM+STRATA_WMMA_GEMM`, `STRATA_ATTN_PRE75=1`, `wmma+gdn`, `hipblaslt_tbl`).
- Generated `terminal/tools/hip/gfx1101-hipblaslt-100500.txt` via `tune_hipblaslt.exe`.
- Wrote `docs/research/qwen4-phase0-results.md`.

## Wave 1 Step 1 — T9 hot-expert frequency profile (partially completed; runtime blocked)
- Fixed hardcoded `N_LAYER = 48` in `terminal/tools/make_profile.py` and `terminal/tools/make_profile_mix.py` by adding `--n-layer` (default `48`) propagated through `read_profile` / `read_trace` / `write_profile` / `rank_profile`.
- Verified `test_make_profile.py` (7/7) and `test_make_profile_mix.py` (2/2) pass.
- Collected 45 balanced `--dump-routing` traces (15 JA + 15 code + 15 EN, `--max-new 256`) and built `K:\Qwen4-35B-A3B\strata-iq3s\expert-profile-q4lite-freq.bin` (10,240 ranked pairs, 10,160 from traces).
- **Blocked**: Loading `expert-profile-q4lite-freq.bin` in `strata.exe` failed twice with `strata generate: prefill: copy stream` (even at `--vram-reserve-mib 1024`), whereas `expert-profile.bin` succeeded. Per brief rules, stopped retrying and kept T9 OFF.

## Wave 1 Step 2 — T10 PLE overlap switches (completed)
- Added 3 opt-in (default OFF) switches in `engine/src/prefill/prefill.cpp`: `STRATA_PLE_COPY_STREAM_GENERIC=1`, `STRATA_PLE_PREISSUE=1`, `STRATA_PLE_WARM_CHUNK`.
- Rebuilt `build-q4lite-gfx1101/strata.exe` cleanly and ran 1-variable A/B at 4K and 16K (with `STRATA_WMMA_GEMM=1`):
  - `t10_base`: 4K 2,064.50 / 16K 2,237.56 tok/s (`ΔKLD=0.0`, `top1_same=True`)
  - `STRATA_PLE_PREISSUE=1`: 4K 2,062.41 / 16K 2,236.16 tok/s (`ΔKLD=0.000065 / 0.000000`, `top1_same=True`)
  - `STRATA_PLE_COPY_STREAM_GENERIC=1`: 4K 2,063.79 / 16K 2,252.27 (+0.7%) tok/s (`ΔKLD=0.000065 / 0.000009`, `top1_same=True`)
  - `STRATA_PLE_WARM_CHUNK=512`: 4K 1,802.54 / 16K 2,159.73 tok/s (`ΔKLD=0.000055 / 0.000098`, `top1_same=True`)

## Wave 1 Step 3 — 5-4 streaming `qwen4_split_gguf.py` + `--mtp-out` (completed)
- Replaced in-memory `add_tensor` + `write_tensors_to_file` in `terminal/tools/qwen4_split_gguf.py` with `add_tensor_info` + 64 MiB chunk streaming copy (`_stream_write_gguf`), and added optional `--mtp-out <path>` (default OFF).
- Added `test_streaming_sha256_and_mtp_out` in `terminal/tools/test_qwen4_split_gguf.py` verifying SHA-256 bit-identity across chunk sizes and exact `blk.<trunk>.*` MTP extraction (PASSED).
- Generated `implementation.patch` and updated `SUMMARY.md`.


---

# Wave 2 (Step 0: T9 Debug / W2-1 GDN / W2-2 WMMA v2 / W2-3 QSA Phase 1) on `rx7800xt-opt`

## Step 0 — T9 Runtime Bug Fix (completed)
- Root cause: `expert-profile-q4lite-freq.bin` fragmented `pin by need` into 4,511 `hipHostRegister` ranges, exhausting Windows ROCm/WDDM handles and failing `prefill: copy stream`.
- Fix: Added Windows HIP safeguard (`if (need_ranges.size() > 512) need_ranges.clear();`) in `engine/src/core/expert_source.cpp`.
- Verified: `ja` 61.64 → **63.78 tok/s (+3.5%)**, `code` 57.73 → **63.22 tok/s (+9.5%)**, `greedy32 = 32/32`, `ΔKLD ≤ 0.004399`.

## W2-1 — T7 GDN Chunked Prefill Split & gfx11 Fuse (completed)
- Implemented `gdn_wmma_scan_split_kernel<H16>` (`STRATA_GDN_CHUNKED_SPLIT=1`) with dedicated `tp` buffer + `gdn_out_norm_kernel` and `STRATA_GDN_FUSE_GFX11=1` (FP16 `h` fusion, FP32 state) in `engine/src/prefill/kernels.cu`.
- Checkpoint 1 A/B vs winner combo (`w2_base` 4K 2,089.11 / 16K 2,282.49):
  - `STRATA_GDN_FUSE_GFX11=1`: 4K **2,125.47 (+1.7%)**, 16K **2,320.63 (+1.7%)**, `ΔKLD ≤ 0.000246`, `top1=True`.
  - `STRATA_GDN_CHUNKED_SPLIT=1`: 4K 2,097.51 (+0.4%), 16K 2,287.93 (+0.2%), `ΔKLD ≤ 0.000083`, `top1=True`.

## W2-2 — T5 WMMA GEMM v2 (`gemm_wmma_v2_64x128x32`) (completed)
- Added `gemm_wmma_v2_64x128x32<ElemT>` (30 KB double-buffered A/B LDS, 8 waves, `__launch_bounds__(256, 2)`) in `engine/src/prefill/wmma_gemm.cu` and `STRATA_WMMA_GEMM_V2` dispatch in `engine/src/prefill/gemm.cu` ahead of `PF_GEMM`.
- A/B: 4K 2,092.04 (+0.1%), 16K **2,306.28 (+1.0%)**, `ΔKLD ≤ 0.000005`, `top1=True`.

## W2-3 — T6 QSA Prefill Fusion Phase 1 (completed; Phase 2 未着手)
- Opened `hip_wmma_auto_pick` / `hip_wmma_usable` to `gfx11` (`arch == 1`, `n_q >= 64`) under `STRATA_QSA_PREFILL_FUSE_GFX11=1` in `engine/src/kernels/cuda/qsa_prompt_attn.cu`.
- A/B: 4K **2,122.22 (+1.6%)**, 16K 2,281.84, `ΔKLD = 0.000000`, `top1=True`.
- Combined `w2_combo` (Step 0 auto-fix + W2-1 + W2-2 + W2-3): **65.83 tok/s JA**, **61.83 tok/s code**, **2,351.39 tok/s 16K prefill**, `ΔKLD ≤ 0.003038`, 4/4 top-1 match.
- W2-3 Phase 2 (`qsa_block_scores_topk_fused_gfx11`): 未着手 (deferred to next brief).
- Wrote `docs/research/qwen4-wave2-results.md`, updated `SUMMARY.md`, generated `implementation.patch`, committed and pushed to `rx7800xt-opt`.


---

# Wave 3 (MTP Sidecar/Tooling + Expert Cache Budget + Rollback Audit) on `rx7800xt-opt`

## Step 1 & Step 2 — MTP Sidecar Dump & `mtp_rt.py` Generalization (completed)
- Dumped all 32 tensors of `MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf` (`qwen4exp`, 1.87 GiB).
- Generalized `terminal/tools/mtp_rt.py` for `qwen4exp` (dynamic `H/FF/NE` and `blk.<N>.` prefix, Q8_0/BF16/F32 type handling, no double `+1.0` on `qwen4exp` norms, `--experts-q4` Q4_0 requantization).
- Converted `mtp-Qwen4-35B-A3B-Q8_0.gguf` to `mtp-rt-q4` (`experts.bin` 432.0 MiB + `dense.bin` 68.1 MiB = 500.1 MiB).

## Step 3 — `STRATA_EXPERT_CACHE_MIB` Budget Mode (completed)
- Implemented `STRATA_EXPERT_CACHE_MIB=<MiB>` (default 0 = OFF) in `engine/src/program/generate.cpp`.
- A/B vs `auto` + `freq_prof`: `ja` 63.86 vs 63.96 tok/s (`ΔKLD=0.002606`, `top1=True`), `code` 63.53 vs 63.21 tok/s (`ΔKLD=0.0`, `top1=True`). Static `auto` + `freq_prof` remains recommended.

## Step 4–8 — `mtp.cpp` Reserve Fix & Deferred Items
- Fixed `MtpDrafter::reserve_mib` hardcoded `512ull` → `kCompiledGeometry.n_expert` in `engine/src/core/mtp.cpp`.
- Full 27-tensor `qwen4exp` MTP forward pass in `mtp.cpp` (Step 4/6), W2-3 Phase 2 (Step 7), and GDN small fusions (Step 8) recorded as deferred / OFF (fail-closed) in `docs/research/qwen4-wave3-results.md`.
- Updated `SUMMARY.md`, generated `implementation.patch`, committed and pushed to `rx7800xt-opt`.


---

# Wave 4 (`qwen4exp` MTP Drafter Integration) on `rx7800xt-opt`

## Step 1–3 — `qwen4exp` MTP Drafter Integration & Benchmark (completed)
- Mapped all 26 `qwen4exp` dense tensors in `terminal/tools/mtp_rt.py` to `MtpDrafter`'s canonical names (splitting `nextn.eh_proj.weight` → `fc_embedding` + `fc_hidden` and `hc_*_down_inject.weight` → `input_mix_weight_down` + `block_inject_weight`, converting router weights to BF16).
- Regenerated `K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4` (`experts.bin` 432.0 MiB Q4_0 + `dense.bin` 64.6 MiB = 544 MiB VRAM with KV).
- Verified live on RX 7800 XT (`w2_combo` + `freq_prof`, 32K):
  - `w4_mtp_d1` (`--mtp --spec 2`): **97.47–105.79 tok/s JA** (84.1% accept, `ΔKLD=0.000679`, **`greedy32=32/32`**), **105.19–105.59 tok/s code** (91.0% accept, `ΔKLD=0.003422`, **`greedy32=32/32`**).
  - `w4_mtp_d2` (`--mtp --spec 3`): **97.96 tok/s JA** (`ΔKLD=0.001261`), **117.54 tok/s code** (`ΔKLD=0.005560`, `greedy32=32/32`).
- Step 4 (W2-3 Phase 2) and Step 5 (GDN small fusions) recorded as 未着手.
- Wrote `docs/research/qwen4-wave4-results.md`, updated `SUMMARY.md`, generated `implementation.patch`, committed and pushed to `rx7800xt-opt`.


---

# Wave 5 (MTP Tuning + 17-Arm Switch Sweep + Hardcoded Geometry Fixes) on `rx7800xt-opt`

## Step 0 — MTP Tuning (completed)
- `--mtp mtp-rt-q4 --spec 3` (d=2) won as single recommendation: **98.89 tok/s JA / 122.81 tok/s code** (`ΔKLD ≤ 0.002041`, 2.55 tok/round on code).

## Step 1 — 17-Arm Switch Sweep (completed)
- **ADOPT**: `STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2` (**97.69 JA / 119.48 code**, `ΔKLD ≤ 0.001797`).
- **HOLD FOR PEN REVIEW**: `STRATA_VERIFY_QDEDUP=1` (**109.41 JA [+15.2%] / 129.86 code [+10.1%]**, `ja ΔKLD=0.000437`, `code ΔKLD=0.007212` in 0.006–0.010 review band).
- **PERMANENTLY OFF**: `STRATA_QFUSE_HC=1` (crash).

## Step 2 — Hardcoded Geometry Fixes (completed & built)
- Fixed `fused_gr.cu` (`LR=256`), `native_flash_attn.cu` (`kCompiledGeometry.n_head`), `wmma_gemm.cu` (`kernel_hcd_exact<256, 128, 8192>`).
- Step 3 & Step 4 recorded as 未着手. Wrote `docs/research/qwen4-wave5-results.md`, updated `SUMMARY.md`, generated `implementation.patch`, committed and pushed to `rx7800xt-opt`.


---

# Wave 6 (`w6_base` Baseline + `SPEC_PROB` Eval + `hip_unsloth_wmma` 128×128 + `STRATA_L2_PF` HIP Port) on `rx7800xt-opt`

## Step 0 — `w6_base` Mainline Baseline (completed)
- `w6_base` (`w5_base` + `STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2 STRATA_VERIFY_QDEDUP=1` + `--mtp mtp-rt-q4 --spec 3`): **104.03 tok/s JA** (`ΔKLD=0.000000`), **134.88 tok/s code** (`ΔKLD=0.004375`), **2,302.49 tok/s 16K prefill**, `top1=2/2`.

## Step 1 — `STRATA_SPEC_PROB=1` + `--coupled-draft` Sampling Evaluation (completed)
- Resolved CLI syntax (`--temperature F --top-p F --seed N`; no code change needed).
- **Non-thinking (`temp=0.7 / top_p=0.80`)**: **109.88 tok/s JA (+0.6%) / 156.25 tok/s code (+18.8%, 93.1% accept, 3.66 tok/round)**, `ΔKLD ≤ 0.005270`, `top1=2/2` → **WIN (recommended ON)**.
- **Thinking (`temp=1.0 / top_p=0.95`)**: 104.90 tok/s JA (-6.5%) / 116.91 tok/s code (-7.4%), `ΔKLD ≤ 0.005270`, `top1=2/2` → **OFF recommended**.

## Step 2 — `hip_unsloth_wmma` 128×128 BK=64 GEMM (completed)
- Added opt-in `STRATA_WMMA_UNSLOTH=1` (default OFF) in `engine/src/prefill/wmma_gemm.cu`.
- **16K prefill**: **2,594.03 tok/s (+12.7% vs `w6_base`)**, `ja ΔKLD=0.000000`, `top1=True` → **ADOPT (opt-in)**.

## Step 3 — `STRATA_L2_PF=1` HIP / RDNA3 Infinity Cache Port (completed)
- Ported `STRATA_L2_PF=1` (default OFF) to HIP in `engine/src/core/verify.cpp` and `engine/src/kernels/cuda/verify_kernels.cu` (read-only 128 B cache-line prefetch, no writes).
- **Decode**: **107.29 tok/s JA (+3.1%, exact 256/256 IDs, `ΔKLD=0.000000`) / 136.02 tok/s code (+0.8%, `ΔKLD=0.005270`, `top1=True`)** → **ADOPT (opt-in)**.

## Step 4 — Optional GDN Small Fusions
- 未着手 (deferred).

## Final Integrated Suite (`w6_final` = `w6_base + STRATA_WMMA_UNSLOTH=1 + STRATA_L2_PF=1`)
- **113.46 tok/s JA (+9.1%) / 135.82 tok/s code (+0.7%) / 2,579.90 tok/s 16K prefill (+12.1%)**, `ΔKLD = 0.000000 / 0.005586` (`≤ 0.006`), `top1=2/2`.
- Wrote `docs/research/qwen4-wave6-results.md`, updated `SUMMARY.md`, generated `implementation.patch`, committed and pushed to `rx7800xt-opt`.


---

# Wave 7 (`w7_base` Mainline + Desktop App Setup + GDN Closure + Long-Context Scope) on `rx7800xt-opt`

## Step 0 — `w7_base` Mainline Baseline (completed)
- `w7_base` (Wave 6 `w6_final` promoted to mainline, 11 `STRATA_*` env switches + `freq_prof` + `--expert-cache auto` + `--mtp mtp-rt-q4 --spec 3`, 32K `--kv int8`): **114.19 tok/s JA** (`ΔKLD=0.000000`), **136.57 tok/s code** (`ΔKLD=0.000057`), **2,661.37 tok/s 16K prefill**, **130.36 tok/s 16K decode**, `top1=2/2`, `7,005` expert slots (`9.85 GiB`).

## Step 1 — Desktop App Qwen4 Registration & Launch Script (completed)
- Registered `C:\Users\pengin0053\AppData\Local\Strata\install\strata-qwen4-35b-a3b-ud-iq3_s.json` with `args`/`user_args`/`args_written` (CLI-equivalent `--ple-gguf`, `--mtp`, `--spec 3`, `--expert-profile`, etc.), embedded 11 `w7_base` `env` switches, and ROCm `lib_dirs`.
- Validated via `run-config-check.mjs` (`ok: true, issues: []`) and `native-user-args.mjs` (`24` user_args tokens preserved); verified env inheritance through `control-runtime.mjs` (`...process.env`) and `terminal/serve/server.py` (`cfg.get("env")`).
- Added `tools/launch-strata-desktop-qwen4.bat` to repo. Manual UI launch & chat check noted for `pen` in `docs/research/qwen4-wave7-results.md`.

## Step 2 — GDN Small Fusions (permanently closed)
- Audited `verify_kernels.cu`, `prefill.cpp`, and `arch_defaults.cpp`: conv1d+L2 (`STRATA_GDN_CONVL2=1` / `STRATA_GDN_FUSE_GFX11=1`), batched/split GDN state commit (`gdn_step_commit_layers_kernel`, `gdn_conv_commit_layers_kernel`, `STRATA_GDN_SPLIT=1`), and multi-row gated RMSNorm (`gdn_out_norm_kernel<Q>`) are already active on `w7_base`. Permanently closed (not carried over).

## Step 3 — Long-Context Scope Measurements (128K & 256K, completed)
- **128K (`--max-context 131072`)**: Loads cleanly (`6,153` slots, `8.65 GiB` expert VRAM, `24.50 GB` RAM); `101.92 tok/s` JA / `130.26 tok/s` code; **96,137-token needle test**: **1,994.97 tok/s** prefill, **104.77 tok/s** decode (MTP 84.5% accept, 3.02 tok/round), **3/3 needles hit** (15% / 50% / 85%) under QSA 2,048-token sparse budget.
- **256K (`--max-context 262144`)**: Loads and generates cleanly with `--kv int8` (`4,998` slots, `7.02 GiB` expert VRAM, `24.46 GB` RAM, `87.40 tok/s` decode).
- Wrote `docs/research/qwen4-wave7-results.md`, updated `SUMMARY.md`, generated `implementation.patch`, committed and pushed to `rx7800xt-opt`.


---

# Wave 8 (Long-Context Finish: QSA Phase 2 Go/No-Go + 256K Checks) on `rx7800xt-opt`

## Step 0 — Baseline Lock (`w8_base`, 32K & 128K Needle) (completed)
- 32K `w8_base`: `ja` **111.43 tok/s** (`ΔKLD=0.002232`, `top1=True`), `code` **139.87 tok/s** (`ΔKLD=0.000907`, `top1=True`), `16K` prefill **2,673.71 tok/s** / decode **130.26 tok/s** (`7,005–7,007` slots).
- 128K `128k_needle` (96,137 tok): prefill **2,009.00 tok/s**, decode **105.09 tok/s**, **3/3 needles hit** (`6,153` slots, `8.65 GiB` VRAM).

## Step 1 — 128K Prefill Breakdown & QSA Phase 2 Go/No-Go (completed; Step 2 Permanently Closed)
- Profiled 96,136-token prefill with `STRATA_PREFILL_TIMING=1` (`GPU timeline 56,142 ms`):
  - **QSA indexer path**: `qsa select` 2,271 ms (4.0%) + `qsa: indexer gemms` 53 ms (0.1%) + `qsa indexer` 1 ms (0.0%) = **2,325 ms (4.14%)**.
  - **MoE**: 37,596 ms (**67.0%**; `gemm gate/up` 24.8%, `gemm down` 18.9%, `dequant` 14.6%).
  - **HC**: 5,209 ms (9.3%); **GDN**: 5,018 ms (8.9%); **QSA other** (`attn`/`proj`/`prep`): 5,638 ms (10.0%).
- **Verdict**: `4.14% < 10%` threshold → **QSA Phase 2 (`qsa_block_scores_topk_fused_gfx11`) permanently closed ("費用対効果なし")**. Step 2 skipped; engine binary unchanged from `w7_base`.

## Step 3 — 256K Long-Context Finish (completed)
- `256k_ja`: **97.90 tok/s** decode (`4,999` slots, `7.02 GiB` VRAM, `24.51 GB` RAM).
- `256k_code`: **115.20 tok/s** decode (`5,000` slots, `7.02 GiB` VRAM, `24.53 GB` RAM).
- `256k_needle` (**192,120 tokens**, ~73% of 256K, 3 needles at 15% / 50% / 85%): prefill **1,883.07 tok/s** (102.0 s), decode **87.83 tok/s**, **3/3 exact recall**, `5,000` slots, `24.61 GB` peak RAM.
- Wrote `docs/research/qwen4-wave8-results.md`, updated `SUMMARY.md`, generated `implementation.patch`, committed and pushed to `rx7800xt-opt`.


---

# Wave 9 (MoE Prefill: Dequant Fusion Audit + Implementation) on `rx7800xt-opt`

## Step 0 — Baseline Lock (`w9_base`) (completed)
- 32K `w9_base`: `ja` **107.42 tok/s** (`ΔKLD=0.002217`, `top1=True`), `code` **131.73 tok/s** (`ΔKLD=0.002713`, `top1=True`), `16K` prefill **2,680.13 tok/s** / decode **130.02 tok/s** (`7,008–7,009` slots).
- 128K `128k_needle` (96,137 tok): prefill **2,019.38 tok/s**, decode **105.53 tok/s**, **3/3 needles hit** (`6,155` slots, `8.65 GiB` VRAM).

## Step 1 — Audit & Zero-Code A/B Sweep (completed)
- **1-1 Dequant audit**: Confirmed all 40 layers of `UD-IQ3_S` ran on the independent FP16 dequant path (`iq_dequant_gu_f16` 4.0 MiB + `iq_dequant_f16` 2.0 MiB = 6.0 MiB write + 6.0 MiB read = 12.0 MiB/expert; ~2.31 TB intermediate VRAM traffic over 96K prefill) because `native_h11p_kernel` only enabled 32-value block `down` types (`Flash-Next` `n_ff=640`), whereas `q4_lite` (`n_ff=512`, `512 % 256 == 0`) uses 256-value super-block `down` types (`IQ4_XS` 16, `Q4_K` 16, `IQ3_S` 8).
- **1-2 Zero-code A/B**: `--prefill 4096` achieved **3,000.29 tok/s (+11.9%)** at 16K (`ΔKLD=0.000007`, `top1=True`) and **2,421.38 tok/s (+19.9%)** at 96K (`top1=True`). `--prefill 1024` regressed (-26.3% / -31.0%). `--vram-reserve-mib 256/128` gave negligible slot recovery (+60 slots max) and 0% prefill gain → keep `512`.
- **1-3 Tail audit**: `--prefill 4096` + `native_h11p_kernel` (128-row pair tile with empty-column skip) eliminates small-chunk underfill; separate Candidate 2 topup kernel closed as unneeded.

## Step 2 — Implementation (`STRATA_PF_MOE_FUSED_DEQUANT=1`, opt-in, default OFF) (completed)
- Added `STRATA_PF_MOE_FUSED_DEQUANT=1` in `engine/src/prefill/moe_fused_iq.cu` and `engine/src/prefill/prefill.cpp` (zero `ink_*` changes; default OFF path byte-identical) to enable `native_h11p_kernel` for all 256-value super-block `down` formats when `D_ROWS_K % 256 == 0` on `gfx11` WMMA.
- Single-variable A/B (`STRATA_PF_MOE_FUSED_DEQUANT=1`): 32K `ja` decode **112.51** (+4.7%, `ΔKLD=0.000555`), `code` decode **137.24** (+4.2%, `ΔKLD=0.001917`), 16K prefill **3,182.31 (+18.7%)** at `pf=2048` / **3,580.33 (+33.6%)** at `pf=4096` (`ΔKLD=0.000016`), 96K prefill **2,597.23 (+28.6%)** at `pf=2048` / **3,078.50 (+52.4%)** at `pf=4096` (`ΔKLD=0.003075`), all `top1=True`. **ADOPTED**.

## Step 3 — Final Suite (`w9_final`) & Mainline Lock (completed)
- Mainline `w9_final`: `w8_base` (11 switches) + **`STRATA_PF_MOE_FUSED_DEQUANT=1`** + **`--prefill 4096`**.
- 32K: `ja` **127.97** pf / **112.49** dec (`ΔKLD=0.001345`), `code` **110.84** pf / **139.40** dec (`top1=True`), `p16k` **3,575.17 (+33.4%)** pf / **130.39** dec (`ΔKLD=0.000016`).
- 128K (`96,137` tok): **3,071.98 (+52.1%)** pf / **100.11** dec, **3/3 needles hit**, `ΔKLD=0.003075`.
- 256K (`192,120` tok): **2,505.92 (+33.1% vs w8)** pf / **88.47** dec, **3/3 needles hit** (`5,000` slots).
- Wrote `docs/research/qwen4-wave9-results.md`, updated `SUMMARY.md`, generated `implementation.patch`, committed and pushed to `rx7800xt-opt`.


---

# PR #19 Real-Hardware Verification (RX 7800 XT `gfx1101` + Ryzen 7 9700X, Windows 11)

- Branch / Commit: `feat/pr19-10lane-full-engine-overhaul` (`65b4825a7`), worktree `K:\strata-pr19`
- Hardware Safety Invariants: `GPU_MAX_HW_QUEUES` UNSET, `STRATA_HIP_GRAPH=0`, `STRATA_HIP_SAFE_CAP_MIB=14848`, Fixed-Baseline KLD vs `K:\Strata\bench-results\opt_sweep_phase2\base_w9`
- [2026-12-06 19:08] Step 1 (Worktree & CMake Fix): `K:\strata-pr19` checked out cleanly at `65b4825a7` (`fix(pr19-w3-ctest): link draft_source.cpp into pr19_w3_spec_sam_suffix_test`).
- [2026-12-06 19:09] Step 2 (Win11 Native Tooling, AGY Preflight & Desktop Tests): `apply_wave_p3_wiring.py --self-test --json-only` PASS (`ok: true`); `AGY-BENCH-PR12-PR18-WIN11.ps1 -PreflightOnly -JsonOnly` `all_hardware_safe: true` (`GPU_MAX_HW_QUEUES` unset, `STRATA_HIP_GRAPH=0`, `14848 MiB` cap); Python `test_pr19_lane09_agy_suite.py` 14/14 OK + 3/3 tool `--self-test` PASS (`strata_startup_cache` 139.8x GGUF / 48.5x SHA-256 on Win11); Node `pr19-*` 17/17 PASS (live RX 7800 XT `hardware.detect` verified).
- [2026-12-06 19:09] Step 3 (Background HIP Build + CTest): Launched `run_pr19_build.ps1` (PID 4668) configuring & building `strata` + 31 PR #18/PR #19 CTest targets for `gfx1101` in `K:\strata-pr19\build-pr19-gfx1101` -> log `K:\strata\bench-results\pr19_build.log`.
- [2026-12-06 19:12] Step 3b (Win11 MSVC STL Fix): Caught `type_info` ambiguity vs global `::type_info` in `engine/tests/pr19_w3_quant_sk_test.cpp` (only failure across all 32 lanes' HIP + C++17 targets); qualified all 5 calls to `strata::quant::type_info(...)` and resumed incremental Ninja build + CTest.
- [2026-12-06 19:16] Step 3 (HIP Build + CTest): **PASSED** (`CMAKE_BUILD_RC=0`, `strata.exe` linked cleanly for `gfx1101`, **31/31 CTest PASS in 1.55s**, `CTEST_RC=0`).
- [2026-12-06 19:16] Step 4 (Real RX 7800 XT Qwen4-35B-A3B Benchmark): Launched `run_pr19_real_bench.py` in background (`pr19_off` vs `pr19_zero_kld` vs `pr19_gold`, `ja`/`code`/`p16k`, 2 runs each, `GPU_MAX_HW_QUEUES` unset, `STRATA_HIP_GRAPH=0`, `STRATA_HIP_SAFE_CAP_MIB=14848`) -> log `K:\strata\bench-results\pr19_real_bench.log`.
- [2026-12-06 19:40] Step 4 (Real RX 7800 XT Benchmark — 回収完了, 18/18 `rc=0`, 18/18 `top1_vs_w9=True`):
  - `pr19_off` (`STRATA_PR18_PACK=off`): `ja` mean **110.88 tok/s** (106.99 / 114.77, `kld_w9=0.002165 / 0.000359`), `code` mean **136.69 tok/s** (139.36 / 134.01, `kld_w9=0.003191 / 0.006194`), `p16k` prefill **1,981.51 tok/s** / decode **41.35 tok/s** (`kld_w9=0.0`, `exact_vs_w9=True`).
  - `pr19_zero_kld` (`STRATA_PR18_PACK=zero_kld`): `ja` mean **105.53 tok/s** (`kld_w9=0.000685 / 0.000941`), `code` mean **137.12 tok/s** (`kld_w9=0.009340 / 0.005841`), `p16k` prefill **1,919.39 tok/s** / decode **72.87 tok/s** (r1 38.73 / r2 **107.01**, `kld_w9=0.000002`).
  - `pr19_gold` (`STRATA_PR18_PACK=gold`): `ja` mean **109.80 tok/s** (`kld_w9=0.000870 / 0.001686`), `code` mean **129.62 tok/s** (`kld_w9=0.007309 / 0.004083`), `p16k` prefill **1,911.24 tok/s** / decode **40.14 tok/s** (`kld_w9=0.000002`).
  - Hardware runtime telemetry verified in `p16k_r1.log`: Win11 WDDM guard (`STRATA_HIP_GRAPH=0`, `14848 MiB` safe cap) + Zen 5 6-worker pinning (`Core 0 host, Cores 1-6 MoE, Core 7 WDDM/SDMA`, logical processors `2,4,6,8,10,12`) active live on RX 7800 XT + Ryzen 7 9700X.
  - Evidence files: `K:\strata\bench-results\pr19_real_bench.log`, `K:\strata\bench-results\pr19_real_bench\summary.json`.
- [2026-12-06 19:43] Step 5 (PR #19 Lossless 1-Variable A/B Sweep on RX 7800 XT): Launching `run_pr19_lossless_ab.py` in background (`base_p4k` vs `STRATA_ROUTE_WIN=1` vs `STRATA_MTP_HIP_PRIO=1` vs `STRATA_QSA_ROWS=1` vs `arm_combo_p8k`, all with `STRATA_PIN_BY_NEED=0`, `GPU_MAX_HW_QUEUES` unset, `STRATA_HIP_GRAPH=0`) -> log `K:\strata\bench-results\pr19_lossless_ab.log`.
- [2026-12-06 19:48] Step 5b (Pin Discovery & Clean Lossless A/B Restart): Confirmed `STRATA_PIN_BY_NEED=0` without Wave 21 sliced-prefix pinning dropped `ja` decode to 57.92–59.55 tok/s; stopped early and restarted `run_pr19_lossless_ab.py` (PID 24596) with default `pin-by-need` + `--prefill 4096` (`base_p4k`, `STRATA_ROUTE_WIN=1`, `STRATA_MTP_HIP_PRIO=1`, `STRATA_QSA_ROWS=1`, `arm_combo_p4k`) -> log `K:\strata\bench-results\pr19_lossless_ab.log`.
- [2026-12-06 20:00] Step 5 (PR #19 Lossless 1-Variable A/B Sweep — 回収完了, 30/30 `rc=0`, 30/30 `top1=True`, `p16k` `kld=0.0` bit-exact):
  - `base_p4k` (`--prefill 4096`): `ja` 58.59/47.80 (mean **53.20**), `code` 90.46/65.99 (mean **78.23**), `p16k` pf **1,675.37** / dec **145.69 tok/s** (`kld=0.0`, +3.5x vs `--prefill 8192` 41.35 tok/s!).
  - `arm_route_win` (`STRATA_ROUTE_WIN=1`): `ja` 56.09/45.86 (**50.98**), `code` 64.07/63.91 (**63.99**), `p16k` pf **1,776.84** (peak 1,877.09, +12%) / dec 43.69/131.51 (**87.60**) -> **KEEP OFF** (decode regression & ring-wait variance on Win11 `gfx1101`).
  - `arm_mtp_prio` (`STRATA_MTP_HIP_PRIO=1`): `ja` 61.30/58.80 (**60.05**, **+12.9%** vs `base_p4k`), `code` 66.30/66.61 (**66.46**), `p16k` pf 1,641.69 / dec **146.53 tok/s** (146.63/146.43, zero variance, `kld=0.0`) -> **ADOPT (opt-in)** for `gfx1101` MTP priority stability.
  - `arm_qsa_rows` (`STRATA_QSA_ROWS=1`): `ja` 47.72/49.90 (**48.81**), `code` 88.93/64.77 (**76.85**), `p16k` pf 1,680.65 / dec **146.31 tok/s** (peak **147.52**, `kld=0.0`) -> **KEEP OPT-IN** (neutral overall, +1.8 tok/s peak on 16K decode).
  - `arm_combo_p4k` (all 3 ON): `ja` 57.39/46.31 (**51.85**), `code` 64.43/63.70 (**64.07**), `p16k` pf **1,878.40** (+12.1%) / dec 142.11/41.55 (**91.83**) -> route_win hurts decode consistency.
  - Evidence files: `K:\strata\bench-results\pr19_lossless_ab.log`, `K:\strata\bench-results\pr19_lossless_ab\summary.json`.

### 2026-12-06 Step 5.5 — 16K Prefill 2倍ギャップ原因調査（進行中）
- `wave21_default_pin\p16k_32k.log` (`--prefill 8192`) vs `pr19_off\p16k_r1.log` (`--prefill 8192`) を突き合わせ:
  - ビルド設定は完全一致 (`CMAKE_BUILD_TYPE=Release`, `-O3 -DNDEBUG`)、expert cache (`6809 slots`)・streamed experts (`9920`, `9144 by DMA`)・resident (`10560`) も完全一致。
  - **決定的な差異**:
    1. Desktop Commander 経由の子プロセスが Windows **`BelowNormal`** 優先度 + 低ディスク優先度（`#4733` 警告発動）を継承していた。
    2. 同一 `9920 experts (9144 by DMA)` の `host` 時間が `3982.4 ms` (`3937.0 tok/s`) vs `8004.6 ms` (`2002.9 tok/s`)、decode `wait for rings` も `35.606 ms` vs `61.408 ms` と約 2 倍遅化。
  - **次のアクション**: `Normal` 優先度で `pr19` vs `wave21` バイナリを 1-run 比較し、原因が「`BelowNormal` 優先度（ベンチ計測環境）」か「PR #19 の `engine/src/` 差分」かを切り分ける。

### 2026-12-06 Step 5.6 — Wave 21 本線バイナリ vs PR #19 直接対決（劣化有無の確定）
- **結論: PR #19 のコード劣化ではない。Desktop Commander (`node.exe`) 親プロセス由来の Windows 11 省電力スロットル（`BelowNormal` + 低ディスク優先度 `#4733` + EcoQoS 継承、`SetProcessInformation` も `rc=0` で拒否）により、Wave 21 本線バイナリ自体が半速化していた。**
- 証拠 (`K:\strata\bench-results\diag_regression.log` & `diag_no_ecoqos.log`):
  - `w21_normal` (`build-gfx1101-verify\strata.exe`): `ja=59.68`, `code=65.82`, `p16k pf=1949.66 / dec=138.23`
  - `pr19_normal` (`build-pr19-gfx1101\strata.exe`): `ja=57.97`, `code=65.69`, `p16k pf=1919.72 / dec=41.73`
  - `w21_noeco`: `ja=48.17`, `p16k pf=1950.48 / dec=42.45` (`EcoQoS_disable_rc=0`)
  - `pr19_noeco`: `ja=57.34`, `p16k pf=1940.08 / dec=40.88`
- 過去の通常 PowerShell 実行 (`step1_baseline_lock\ja_r1.log`: `107.65–114.55 tok/s`, `wave21_default_pin\p16k_32k.log`: `3848.57 tok/s`) には `#4733` 低ディスク優先度警告が一切ないが、今回の Desktop Commander 経由では `w21`・`pr19` ともに `#4733` が発動。

### 2026-12-06 Step 5.7 — 通常優先度 (`#4733=False`) での本線 vs PR #19 比較（新発見）
- Git 同期完了：`K:\strata-pr19` を `b3df67885` へ FF 更新、`K:\strata` (`rx7800xt-opt`) を `221fa7abd` まで push 済み。
- `PriorityClass=Normal` + 高パフォーマンス電源プラン + **`#4733=False`**（全 12 回）で `build-gfx1101-verify\strata.exe` (`w21`) vs `build-pr19-gfx1101\strata.exe` (`pr19`) を比較 (`K:\Strata\bench-results\pr19_normal_verify\summary.json`):
  - `w21_pf8k` vs `pr19_pf8k`: `ja` **59.71** vs **58.52** (`kld=0.002978` 一致), `code` **67.00** vs **66.34** (`kld=0.004838` 一致), `p16k` pf **1,745.05** vs **1,755.53** / dec **150.99** vs **146.13** (`kld=0.0` 一致)
  - `w21_pf4k` vs `pr19_pf4k`: `ja` **60.95** vs **59.15**, `code` **91.02** vs **66.59**, `p16k` pf **1,668.58** vs **1,673.42** / dec **42.33** vs **42.57** (`kld=0.0` 一致)
- **重要所見**: PR #19 にコード劣化は一切ない（本線と速度・KLD とも完全同等）。一方、`Normal` 優先度かつ `#4733=False` でもなお両バイナリとも半速（`p16k` pf ~1,750 vs 過去の 3,937 tok/s、pre-fill 転送も 4,439 vs 6,992 MB/s）であり、原因は BelowNormal/#4733 だけではなく、**現在のシステム/GPU クロック・ドライバ状態または常駐プロセス（MSI Afterburner / HWiNFO64 / WDDM 状態等）**にある可能性が高い。

### 2026-12-06 Step 5.8 — 半速化原因の切り分け完了（WDDM / ROCm ランタイム状態劣化）
- **ハードウェア・OS・常駐ツールの切り分け（すべて正常/無罪）**:
  - CPU `% Processor Performance` = `121.8%`、空き RAM `22.5 GB`、非ページプール `756 MB`、電源プラン=高パフォーマンス、`PriorityClass=Normal`、`#4733=False`。
  - GPU 温度 = アイドル `33℃` / 負荷時 `44℃`、VRAM 使用量 `1.2 GiB`、イベントログに TDR/Display エラーなし。
  - `HWiNFO64` / `MSIAfterburner` / `RadeonSoftware` は OS 起動時（`18:12`）から常駐しており、`19:16–19:21` に本線水準が出ていた時も同一状態だったため原因ではない。
- **タイムラインと ADL2 実測による原因特定**:
  - `19:16–19:21` (`pr19_real_bench`): 同一バイナリ・同一設定（`GPU_MAX_HW_QUEUES` 未設定、`STRATA_HIP_GRAPH=0`、`STRATA_HIP_SAFE_CAP_MIB=14848`）で全 18 回とも `pre-filled 7,768–8,190 MB/s`、`ja` **104.70–114.77 tok/s**、`code` **125.55–139.36 tok/s** を記録。
  - `19:48` (`Step 5b` の `STRATA_PIN_BY_NEED=0` 実験を途中強制終了) 直後から、`pre-filled 3,596–5,252 MB/s`、`ja` **58–60 tok/s**、`code` **66 tok/s** へ半減し継続中。
  - ADL2 PMLogData 計測（`p16k` 実行中）: `GFXCLK` は `2,513–2,546 MHz` まで上昇する一方、`POWER_TOTAL` は **`55–60 W`**（アイドル `41 W` + 15–19 W）に張り付き、GPU が大半の時間を WDDM / SDMA / ROCm の同期・転送待ちでストールしている状態（`mtp` 3.0 → 10.96 ms/round、`wait for rings` 11.1 → 26.6 ms/round）。
- **次のアクション**: ユーザー側で `Win + Ctrl + Shift + B`（GPU ドライバリセット）または PC 再起動を実施し、`pre-filled ~8,000 MB/s`・`ja ~110 tok/s` の回復を確認後、`STRATA_MTP_HIP_PRIO=1` / `STRATA_QSA_ROWS=1` の 1 変数 A/B 再検証へ進む。

### 2026-12-06 Step 5.9 — PC 再起動による本線水準の完全回復確認 & 再発防止策
- `Win + Ctrl + Shift + B`（DWM 表示リセットのみ）では `ja` 58.00 tok/s のまま回復せず、**PC 再起動**後に `ja` **109.96 tok/s**（`wait for rings 10.963 ms/round`、`mtp 3.183 ms/round`、`pre-filled 7,084 slots / 6,380 MB/s`、`#4733=False`）へ完全回復を確認。
- **原因確定**: `strata.exe`（特に 13 GiB pinned arena + WDDM/SDMA 使用中）を途中強制終了（kill）すると、Windows ROCm/WDDM のカーネル側 Compute/SDMA コンテキストが劣化し再起動まで回復しない。
- **再発防止策**: (1) ベンチ実行中の `strata.exe` を強制終了せず自然終了させる、(2) やむを得ず中断した場合は `pre-filled` 帯域（正常 >6,000 MB/s）と `wait for rings`（正常 ~11 ms/round）を 1-run で確認し、半減していれば PC 再起動でリセットする。
- **次のアクション**: 本線水準回復環境で `run_pr19_ab_restored.py`（`base_p4k` vs `STRATA_MTP_HIP_PRIO=1` vs `STRATA_QSA_ROWS=1`、`STRATA_ROUTE_WIN` OFF、18 runs）を実行中。

### 2026-12-06 Step 6 — 本線水準回復環境での PR #19 1 変数 A/B 再検証（完了・18/18 PASS）
- バイナリ: `K:\strata-pr19\build-pr19-gfx1101\strata.exe`（`--prefill 4096`、`GPU_MAX_HW_QUEUES` 未設定、`STRATA_HIP_GRAPH=0`、`STRATA_HIP_SAFE_CAP_MIB=14848`、`STRATA_ROUTE_WIN` OFF、`#4733=False` 全 18 回、`top1_vs_w9=True` 18/18）
- 証拠ファイル: `K:\Strata\bench-results\pr19_ab_restored.log`, `K:\Strata\bench-results\pr19_ab_restored\summary.json`
- 結果（2 runs 平均、ΔKLD は `opt_sweep_phase2\base_w9` 比）:
  - **`base_p4k`（基準）**: `ja` **112.38 tok/s** (106.71/118.06, `max_kld=0.002591`), `code` **142.01 tok/s** (147.96/136.06, `kld=0.002821/0.006758`), `p16k` pf **3,646.70 tok/s** / dec **147.28 tok/s** (`max_kld=0.000003`)
  - **`STRATA_MTP_HIP_PRIO=1`**: `ja` **108.15 tok/s** (-3.8%, `max_kld=0.002630`), `code` **141.83 tok/s** (-0.1%, 142.17/141.48 分散極小, `max_kld=0.004618` Silver), `p16k` pf **3,661.24 tok/s** (+0.4%) / dec **147.24 tok/s** (`max_kld=0.000003` Gold) → **opt-in デフォルト OFF 維持**（分散改善はあるが平均ゲインなし）
  - **`STRATA_QSA_ROWS=1`**: `ja` **113.31 tok/s** (+0.8%, `max_kld=0.003425`), `code` **142.14 tok/s** (+0.1%, `kld=0.005413/0.003052`), `p16k` pf **3,601.51 tok/s** (-1.2%) / dec **142.02 tok/s** (-3.6%, `max_kld=0.000002` Gold) → **opt-in デフォルト OFF 維持**（16K で微減）
- **総括**: `build-pr19-gfx1101\strata.exe` は本線水準（`ja ~112`, `code ~142`, `p16k pf ~3,647 / dec ~147`）を完全に達成・維持。`STRATA_MTP_HIP_PRIO`・`STRATA_QSA_ROWS`・`STRATA_ROUTE_WIN` はいずれもデフォルト ON 昇格不要（opt-in OFF 維持でコード変更不要）。

### 2026-12-06 Step 7 — PR #19 未実測 opt-in スイッチ Wave A スクリーニング（`--prefill 8192`、9 アーム）
- 最高記録基準（README）: `ja 117.60`, `code 142.99`, `p16k pf 3,953` (`--prefill 8192`)
- 証拠: `K:\Strata\bench-results\pr19_opt_sweep_a.log`, `K:\Strata\bench-results\pr19_opt_sweep_a\summary.json`
- 結果（1-run スクリーニング、`GPU_MAX_HW_QUEUES` 未設定、`STRATA_HIP_GRAPH=0`、`STRATA_HIP_SAFE_CAP_MIB=14848`）:
  - **`base_p8k`**: `ja` 112.81 / `code` **144.92** / `p16k` pf **3,987.07** / dec 138.50 (`kld ≤ 0.002797`)
  - **🏆 `STRATA_WMMA_SPLITK_HINTS=1`**: `ja` **119.15 (+5.6%, 新記録候補)** / `code` 142.68 / `p16k` pf **3,996.73 (新記録候補)** / dec **148.09 (+6.9%)** (`kld ≤ 0.003299` Silver, `p16k kld=0.000002` Gold) → **Wave B で 3-run 精密検証へ**
  - **`STRATA_ONLINE_HOTSET_TRACKER=1`**: `ja` **117.32 (+4.0%)** / `code` **143.28** (`kld=0.008212` 要確認) / `p16k` pf 3,976.20 / dec **148.34**
  - **OFF 維持（劣化）**: `STRATA_PR18_PACK=zero_kld` (`ja 99.06 / p16k 3,792.52`), `STRATA_PR18_PACK=gold` (`ja 107.49 / p16k 3,798.10`), `STRATA_DOT_X4=1` (`ja 104.67 / code 125.96`), `STRATA_NORM_ROPE=1` (`ja 105.68 / code 121.69`), `STRATA_SPEC_EWMA_FAST_THROTTLE=1` (`ja 111.42 / code 138.50`)
  - **スキップ**: `STRATA_PLE_CP2_PATH=1`（パス指定用変数のため `rc=1`）
- **次のアクション**: Wave B（`base_p8k` vs `STRATA_WMMA_SPLITK_HINTS=1` 3-run 精密検証 + `STRATA_ELASTIC_VRAM_REBALANCE=1` / `STRATA_IQ3S_MT1=1` / `STRATA_ZERO_SSD_SPILL=1` 1-run スクリーニング）を実行中。

### 2026-12-06 Step 8 — PR #19 Wave B 実測完了（`STRATA_WMMA_SPLITK_HINTS=1` 3-run 完勝・新記録更新！）
- 証拠: `K:\Strata\bench-results\pr19_opt_sweep_b.log`, `K:\Strata\bench-results\pr19_opt_sweep_b\summary.json`（全 27/27 `rc=0`、`top1_vs_w9=True`、`#4733=False`）
- **3-run 精密検証 (`--prefill 8192`)**:
  - **`base_p8k` (3-run 平均)**: `ja` **106.10** (107.12/102.99/108.20), `code` **141.67** (140.94/141.40/142.67), `p16k` pf **3,973.93** / dec **146.51** (`kld ≤ 0.004315`)
  - **🏆 `STRATA_WMMA_SPLITK_HINTS=1` (3-run 平均) — ADOPT (opt-in 推奨)**:
    - `ja`: **114.12 tok/s (+7.6%, peak 121.50 新記録!)**, `max_kld=0.003451` (Silver)
    - `code`: **143.47 tok/s (+1.3%, 3-run 平均で過去最高 142.99 更新, peak 144.99!)**, `max_kld=0.003847` (Silver)
    - `p16k`: pf **3,988.62 tok/s (+0.4%, 過去最高 3,953 更新)** / dec **147.80 tok/s (+0.9%)**, `max_kld=0.000002` (Gold)
- **残りスイッチ 1-run スクリーニング**:
  - `STRATA_IQ3S_MT1=1`: `ja 109.04 (+2.8%) / code 142.11 (+0.3%) / p16k pf 3,987.66 (+0.3%) / dec 145.24` (`kld ≤ 0.00287` Silver) → opt-in 維持（無害・微増）
  - `STRATA_ZERO_SSD_SPILL=1`: `ja 108.51 / code 141.41 / p16k pf 3,962.22 / dec 147.47` (`kld ≤ 0.00386`) → opt-in 維持（中立）
  - `STRATA_ELASTIC_VRAM_REBALANCE=1`: `ja 104.31 / code 133.44 / p16k pf 3,800.80 / dec 121.17` → **OFF 維持（劣化）**

### 2026-12-06 Step 9 — PR #19 + `STRATA_WMMA_SPLITK_HINTS=1` 長文 & 16K 最大チャンク実測（全項目で過去最高記録更新！）
- 証拠: `K:\Strata\bench-results\pr19_step9_longctx.log`, `K:\Strata\bench-results\pr19_step9_longctx\summary.json`
- **Prefill 16K (`--prefill 16384`)**: **4,152.44 tok/s**（r1 `4,141.51` / r2 **`4,163.37`**、過去最高 `4,086` 比 **+1.6% 新記録**、`kld=0.000002` Gold）
- **Prefill 96K (`128K ctx`, `--prefill 8192`)**: **3,731.60 tok/s**（過去最高 `3,639` 比 **+2.5% 新記録**）、decode **111.35 tok/s**（記録 `111.30` 更新）、**needle 3/3**
- **Prefill 192K (`256K ctx`, `--prefill 8192`)**: **3,270.79 tok/s**（過去最高 `3,119` 比 **+4.9% 新記録**）、decode **96.39 tok/s**、**needle 3/3**
- **次のアクション**: Step 10（`STRATA_WMMA_SPLITK_HINTS=1` vs `STRATA_WMMA_SPLITK_HINTS=1 + STRATA_IQ3S_MT1=1` の 3-run コンボ A/B）を実行中。

### 2026-12-06 Step 10 — コンボ 3-run A/B (`STRATA_WMMA_SPLITK_HINTS=1 + STRATA_IQ3S_MT1=1`) 完了
- 証拠: `K:\Strata\bench-results\pr19_step10_combo.log`, `K:\Strata\bench-results\pr19_step10_combo\summary.json`（全 18/18 `rc=0`、`top1_vs_w9=True`、`#4733=False`、`p16k kld=0.0` bit-exact）
- **`splitk_only`** (`STRATA_WMMA_SPLITK_HINTS=1`, 3-run 平均): `ja` **112.89** (`max_kld=0.002549`), `code` **138.18** (`max_kld=0.003468`), `p16k` pf **3,961.25** / dec **146.15** (`kld=0.0`)
- **🏆 `splitk_iq3s`** (`STRATA_WMMA_SPLITK_HINTS=1 + STRATA_IQ3S_MT1=1`, 3-run 平均) — **ADOPT (opt-in 推奨コンボ)**:
  - `ja`: **114.18 (+1.1%)** (`max_kld=0.001484` Silver, r3 `0.000171` Gold)
  - `code`: **140.64 (+1.8%)** (peak `143.36`)
  - `p16k`: pf **3,965.77 (+0.1%, peak 3,991.16)** / dec **146.47 (+0.2%)** (`kld=0.0` bit-exact Gold)

### 2026-12-06 Step 11 — PR #10 Wave 3 (`STRATA_GFX1101_EW_FUSE` / `STRATA_RDNA3_SCOPED_DOORBELL`) 実測（不採用・revert）
- 証拠: `K:\Strata\bench-results\pr10_w3_ab.log`, `K:\Strata\bench-results\pr10_w3_ab\summary.json`（24/24 `rc=0`、`top1_vs_w9=True`、`p16k kld=0.0`、基準は `STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1` at `--prefill 8192`）
- **`base_combo` (基準)**: `ja` **118.00** (117.38/118.62), `code` **137.98**, `p16k` pf **3,931.99** / dec **141.71**
- **`STRATA_GFX1101_EW_FUSE=1`**: `ja` 102.04 (-13.5%), `code` 130.54 (-5.4%), `p16k` pf 3,857.42 / dec 137.51 → **REJECT（劣化）**
- **`STRATA_RDNA3_SCOPED_DOORBELL=1`**: `ja` 105.69 (-10.4%), `code` 133.08 (-3.6%), `p16k` pf 3,853.67 / dec 125.71 → **REJECT（劣化）**
- **`both`**: `ja` 107.73, `code` 131.62, `p16k` pf 3,833.76 / dec 106.87 → **REJECT（劣化）**
- 処置: `engine/src/kernels/cuda/elementwise.cu` をクリーンに revert 済み（再検証禁止リスト入り）。

### 2026-12-06 Step 12 — PR #10 Wave 4 (`qsa_decode_attn.cu` -81 VGPR carry-stack / `STRATA_QSA_SEL_NT=1`) 実測（不採用・revert）
- 証拠: `K:\Strata\bench-results\pr10_w4_ab.log`, `K:\Strata\bench-results\pr10_w4_ab\summary.json`（8/8 `rc=0`、`p16k kld=0.0`、`128k needle 3/3`）
- **`qsa_decode_attn.cu` (-81 VGPR bit-exact carry-stack)**: `ja` 104.89 (-11.1% vs Step 11 `118.00`), `code` 138.83, `p16k` pf 3,897.06 (r1 4,001.94) / dec 123.97, `128k` dec 105.41 (-5.3% vs Step 9 `111.35`) → **REJECT**（bit-reversed ロードによるキャッシュ局所性低下が VGPR 削減効果を上回る）
- **`STRATA_QSA_SEL_NT=1`**: `128k_needle` pf 3,718.72 → 3,715.10 / dec 105.41 → 99.46 (-5.6%) → **REJECT**
- 処置: `qsa_decode_attn.cu`・`qsa_select.cu` をクリーンに revert 済み（再検証禁止リスト入り）。

### 2026-12-06 Step 13 — Track 4 upstream #8280 (`STRATA_PF_KQ_OCC=1` opt-in) 適用・ビルド・実測完了（KEEP OPT-IN）
- 証拠: `K:\Strata\bench-results\step13_pf_kq_occ.log`, `K:\Strata\bench-results\step13_pf_kq_occ\summary.json`（10/10 `rc=0`、`p16k kld=0.0` bit-exact、`128k needle 3/3`）
- **`p16k` (`--prefill 16384`)**: OFF `4,076.69` → ON **`4,135.60 tok/s` (+1.4%, peak `4,154.02` / dec `147.29`, `kld=0.0` Gold)**
- **`128k_needle` (`--prefill 8192`)**: OFF `3,670.46` → ON **`3,677.86 tok/s` (+0.2%, needle `3/3`)**
- **`p16k` (`--prefill 8192`)**: OFF `3,880.84` → ON `3,834.60` (-1.2%)
- 判定: **KEEP OPT-IN（デフォルト OFF）** — `--prefill 16384` の長大チャンクで +1.4% かつ `kld=0.0` のため `engine/src/prefill/moe_fused_iq.cu` に opt-in で統合・push 済み。

### 2026-12-06 Step 14 — Track 4 upstream #8213 (`make_profile.py` Knapsack `hits/byte` プロファイル) 実測完了
- 証拠: `K:\Strata\bench-results\step14_knapsack.log`, `K:\Strata\bench-results\step14_knapsack\summary.json`（16/16 `rc=0`、`top1=True`、128K/256K `needle 3/3`）
- `terminal/tools/make_profile.py` + `test_make_profile.py` に upstream #8213 (`--gguf` / `--layer-bytes` / `--audit`) をクリーン適用（10/10 PASS）、46 トレースから `expert-profile-q4lite-knapsack.bin` を生成して `freq` vs `knapsack` を直接比較:
  - **32K**: `ja` 112.28 vs 105.12 (-6.4%), `code` 139.31 vs 132.56 (-4.8%), `p16k` pf 3,930.57 vs 3,817.36 / dec 144.42 vs 126.32
  - **128K `needle_96k`**: pf 3,693.89 vs 3,598.76 / dec 101.18 vs 98.87 (`3/3`)
  - **256K `needle_192k`**: pf 3,180.90 vs 3,152.66 / dec **89.61 → 92.75 tok/s (+3.5%, `3/3`)**
- 判定: `strata.exe` の固定スロットサイズ実装では 32K/128K で `freq` が優位なため、**推奨プロファイルは `expert-profile-q4lite-freq.bin` を維持**（256K decode +3.5% 用 opt-in として `knapsack` を記録）。`make_profile.py` ツール拡張は `rx7800xt-opt` に統合・push 済み。

### 2026-12-06 Step 15 — 未適用 4 パッチ一括統合（Wave25 DFlash2 + #7927 + #8212 `kvg_trim` + PR #11 `WIN32_PVM_BLOB`）
- 証拠: `K:\Strata\bench-results\step15_4patch_verify.log`, `K:\Strata\bench-results\step15_4patch_verify\summary.json`（6/6 `rc=0`、`p16k kld=0.0` bit-exact）
- 4 パッチすべてコンフリクト 0 適用・`BUILD_RC=0` で `strata.exe` ビルド成功:
  - `patches/wave25_dflash2_qwen4_parity.patch`
  - `patches/pr12_upstream_7927_dflash2_causal_and_sync.patch`
  - `patches/pr12_upstream_8212_kvg_trim_refill.patch`
  - `patches/pr11_wave4_win32_pvm_blob.patch`
- **`STRATA_WIN32_PVM_BLOB=1` (opt-in)**: 全 3 ケースで wall time 短縮（`ja` 18.81→18.14s, `code` 18.12→17.11s [dec **149.29**], `p16k` 21.52→**18.77s** [-2.75s], pf **3,898.12** / dec **143.76**, `kld=0.0` Gold）→ **ADOPT (opt-in 統合)**。

### 2026-12-06 Step 16 — Wave 25 RDNA3 カーネル群 (`wave25_rdna3_wave32_and_kernels.patch`) 統合＆1 変数 A/B 完了
- 証拠: `K:\Strata\bench-results\step16_wave25_rdna3.log`, `K:\Strata\bench-results\step16_wave25_rdna3\summary.json`（21/21 `rc=0`、`top1=True`、全 `p16k kld=0.0` bit-exact Gold）
- 5 ファイル（`strata_gpu_engine.cmake`, `native_bf16.cu`, `native_mmvq.cu`, `qsa_decode_attn.cu`, `hip_unsloth_dp4a.cu`）をコンフリクト 0 適用・`BUILD_RC=0` で統合。
- 結果（基準 `base`: `ja 106.18 / code 140.65 / p16k pf 3,954.56 / dec 142.96`）:
  - **🏆 `STRATA_DP4A_K_USE_DSY=1`**: `ja` **114.12 (+7.5%, `kld=0.000222` Gold)** / `code` **141.00 (+0.2%, `kld=0.002734`)** / `p16k` pf 3,937.22 / dec 142.74 (`kld=0.0`) → **ADOPT (opt-in 推奨)**
  - **🥈 `STRATA_Q8_WAVE=1`**: `ja` **113.23 (+6.6%)** / `code` **142.04 (+1.0%)** / `p16k` pf **3,964.22** / dec 142.00 (`kld=0.0`) → **KEEP OPT-IN**
  - **🥉 `STRATA_ATTN_RDNA3_DPP=1`**: `ja` **111.82 (+5.3%, `kld=0.000171` Gold)** / `code` 136.34 / `p16k` pf **3,961.36** / dec **145.09 (+1.5%, `kld=0.0`)** → **KEEP OPT-IN**
  - `STRATA_KV_Q8_RDNA3_WIDE=1` (`ja 111.29 / p16k 3,963.88`), `STRATA_MMVF_WAVE=1` (`ja 108.24`), `STRATA_DP4A_R2=1` (`ja 109.51`) → opt-in デフォルト OFF 維持。
- **マイルストーン**: これで既存 PR 群（PR #10〜#19 / Wave 25 / Track 1〜4）の未適用・未実測アイテムの棚卸し・統合・実測がすべて完了！

### 2026-12-06 Step 17 — 最終コンボ検証 & 最新ボトルネックプロファイル採取完了
- 証拠: `K:\Strata\bench-results\step17_combo_profile.log`, `K:\Strata\bench-results\step17_combo_profile\p16k_timing.log`
- **6 スイッチ全部盛りコンボ**: `ja 110.08 / code 132.75 / p16k 3,831`（`STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1` 単体より低下 → 推奨ベースは `SPLITK + IQ3S_MT1` を維持）。
- **最新 16K Prefill 内訳 (`GPU timeline 4,060 ms`, `3,999.2 tok/s`)**:
  - ① MoE `gemm gate/up` (+ fused down): **1,000 ms (24.6%)**
  - ② Hyper-Connection 合計 (`hc write` 264 + `down+silu` 257 + `up` 228 + `inject` 105): **854 ms (21.0%)** ← 最大の未開拓ボトルネック
  - ③ QSA 合計 (`attn` 494 + `proj` 213 + `select` 130): **837 ms (20.6%)**
  - ④ GDN (`gdn` 461): **461 ms (11.4%)**
  - `wait copy` (PCIe DMA 待ち): わずか **26 ms (0.6%)**（完全隠蔽済み）
- **最新 32K Decode 内訳 (`ja_r1`, `16.0 ms/round`)**:
  - ① `wait for rings` (GPU 40 層計算): **11.31 ms (70.7%)**
  - ② `mtp` (ドラフト 1 層 × 2): **3.13 ms (19.6%)**
  - ③ `pool` (CPU MoE): **1.44 ms (9.0%)**

---

# Round 32 & Round 33 — Tier S/A/B Universal Core & Dual-OS Tooling (`docs/reorganize-rx7800xt-blueprint`)

### 2026-12-08 / 2026-12-09 Round 32 — Tier S/A/B Universal Core 10-Lane Sprint & World-Combination Synthesis
- **ガバナンス・設計仕様**: `docs/RX7800XT_COMMON_CORE_ARCHITECTURE.md`（Tier S/A/B 3 階層ポータビリティ基準）および `docs/RX7800XT_WORLD_COMBINATION_SYNTHESIS_R32.md` を策定。
- **Tier S（モデル非依存 100% 汎用コア・全 opt-in 既定 OFF）**:
  - **L1**: `engine/src/kernels/hip/gfx1101_fused_dequant_gemv.cuh`（`gfx1101` Wave32 融合 dequant-GEMV コア）
  - **L2**: `engine/src/kernels/hip/gfx1101_universal_wmma_prefill.cuh`（汎用ダブルバッファ WMMA プリフィルコア）
  - **L3**: `engine/src/kernels/hip/gfx1101_kv_k8v4_hadamard.cuh`（汎用 `k8v4` Hadamard KV ＆ 60-CU Split-KV コア）
  - **L4**: `engine/src/kernels/hip/gfx1101_spec_verify_smallbatch.cuh`（Wave32 小バッチ `K=2..4` 投機検証コア）
  - **L5**: `engine/src/platform/win11_wddm_fixed_arena.hpp`（Win11 WDDM 3.2 固定プール ゼロ再割当アリーナ）
  - **L6**: `tools/universal_rx7800xt_packer.py` + `tools/test_universal_rx7800xt_packer.py`（モデル非依存 `14.50 GiB` VRAM / `25.50 GiB` RAM 厳密 0-SSD 自動パッカー）
- **Tier A（アーキテクチャ系汎用コア・全 opt-in 既定 OFF）**:
  - **L7**: `engine/src/ngram/zen5_avx512_table_lookup.hpp`（Zen 5 AVX-512 汎用 RAM テーブル ＆ CP-DMA パイプライン）
  - **L8**: `engine/src/kernels/hip/gfx1101_hybrid_attn_traits.cuh`（ハイブリッド Linear Attention [GDN/Mamba-2/GLA] + Sparse Attention [QSA/CSA2] Wave32 `v_dot4_i32_i8` 抽象トレイト）
  - **L9**: `tools/day0_universal_eval_harness.py` + `tools/test_day0_universal_eval_harness.py`（Day-0 モデル非依存 KLD / Roofline / 電力評価ハーネス）
  - **L10**: `tools/verify_hip_prototypes.py`（Tier S/A/B ガバナンス検証 ＆ `.hpp` サポート追加）
- **合成プロトタイプ・シミュレータ・CI・ランタイム堅牢化**:
  - `tools/ci_hardware_free_all.py`（統一ハードウェア非依存 CI オーケストレータ）、`tools/spec_vocab_optimizer.py`（SpecVocab + MLSys 2026 検証コスト優先最適化）、`tools/ddr5_moe_prefetch_sim.py`（DDR5→VRAM 先読み MoE プリフェッチシミュレータ）を追加。
  - TurboQuant (`PolarQuant+QJL` 3.5-bit KV) および DuoAttention + KVzip + LOCKS QSA の `gfx1101` HIP プロトタイプを追加。
  - Desktop Router / `Rx7800XtDrawer`（Ultra 5-KPI・Governor UI・JA/EN ロケール）および `terminal/serve`（`thinking_budget_v2`）を配線し、`radix-prefix-cache.mjs` / `multitask-governor.mjs` / `sse-guard.mjs` / `ram-guard.mjs` / `agent_harness.py` の有界 LRU・fail-closed 堅牢化と E2E テストを完了。

### 2026-12-09 Round 33 — Non-Engine CI, Dual-OS Linux ROCm Tooling, Presets, Power/Report Analyzers & Wiring Blueprint
- **方針**: C++/HIP エンジンファイル無改変（Non-Engine 10 レーン並列スプリント）で、ハードウェア非依存 CI・Dual-OS 運用性・プリセット・電力/レポート解析・配線設計書を整備。
- **Dual-OS 移行・比較ガイド (L9)**: `docs/research/rx7800xt-linux-rocm-vs-win11-migration-2026-12-09.md` を追加（Native Ubuntu 24.04.5 + ROCm 10.2.0 / KFD vs Win11 WDDM 3.2 比較、`D:` / `K:` モデル共有・移行手順）。
- **非エンジン運用基盤 (L1–L8 並列整備)**: ハードウェア非依存 CI 検証拡充、Linux ROCm 10.2 ツールチェーン補完、Win11/Linux サービングプリセット整理、HWiNFO64 / `rocm-smi` 電力・ベンチマークレポート解析器、および Tier S/A コアの次期エンジン配線ブループリントを整備。
- **ドキュメント同期 (L10)**: `PROGRESS.md` への Round 32 / Round 33 追記（既存履歴の完全保持）および `README-RX7800XT.md` への Section 7「Tier S/A Universal Core & Dual-OS (Win11 / Ubuntu ROCm)」クイックリンク索引の追加を完了。

---

# Thinking-Budget Quality Harness & Sweep (`task_quality_harness` + `think_budget_sweep`)

### Step A — Extend `tools/task_quality_harness.py`
- Added CLI flags `--reasoning-budget`, `--temperature`, `--seed`, `--repeats`.
- Added per-item fields `finish_reason`, `answer_truncated`, `completion_tokens`, `decode_tok_s_approx` (plus `repeat` and `pass_rate` when `repeats > 1`).
- Added summary fields `conditions` (including `server_auto_cap` and `dataset_sha256`), `answer_truncation_rate`, `think_truncation_rate`, `think_tokens_median`, `answer_tokens_median`, `aggregate_output_tok_s`, `overall_pass`, `overall_pass_rate`, `ja_pass_at_1`, `category_pass_counts`, and `item_pass_rates` (when `repeats > 1`), while preserving all existing summary keys and GOLD/SILVER/REJECT grade logic.
- Added loud startup warning when no `--reasoning-budget` is set and `max_tokens >= 1024`.
- Fixed `run_code_tests` isolated (`-I`) runner to insert temp dir into `sys.path` so `from solution import *` works under Python 3.12 `-I`.
- Verified: `python3 tools/task_quality_harness.py --self-test` -> `task_quality_harness self-test OK`.

### Step B & C — Create `tools/think_budget_sweep.py` and Run Mock Proof
- Created `tools/think_budget_sweep.py` (stdlib-only) with 5 default arms (`server_reserve_2048`, `app_default_8192`, `budget768`, `budget2048`, `budget4096`), `--arms` subsetting, `--mock` ephemeral localhost stub server (SSE + JSON), and outputs `<arm>.json`, `sweep.json`, and `sweep.md`.
- Proof command:
  ```bash
  python3 tools/think_budget_sweep.py --mock --repeats 1 --out-dir bench-proof
  ```
- Verified `bench-proof/sweep.json` and `bench-proof/sweep.md` exist with all 5 arms. Head of `bench-proof/sweep.md` (mock plumbing proof only):
  ```markdown
  # Thinking-Budget Sweep Summary

  > **MOCK MODE**: Results below were generated against the local stub server (plumbing proof only, not real GPU/model measurements).

  > **Caution**: 18 items means 1 item = 5.6pp; treat small deltas as noise and prefer `repeats >= 3` for decisions.

  | Arm | Overall Pass % | JA Score Mean | Code Pass | Reason Pass | Answer Trunc % | Think Trunc % | Median Think Tok | Total Wall (s) | Aggregate Output (tok/s) |
  | --- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
  | `server_reserve_2048` | 5.6% | 66.7 | 0/6 | 0/6 | 0.0% | 0.0% | 90.0 | 0.06 | 37741.94 |
  | `app_default_8192` | 5.6% | 66.7 | 0/6 | 0/6 | 0.0% | 0.0% | 150.0 | 0.05 | 65769.23 |
  | `budget768` | 5.6% | 66.7 | 0/6 | 0/6 | 0.0% | 0.0% | 120.0 | 0.05 | 53333.33 |
  | `budget2048` | 5.6% | 66.7 | 0/6 | 0/6 | 0.0% | 0.0% | 120.0 | 0.05 | 57600.00 |
  | `budget4096` | 5.6% | 66.7 | 0/6 | 0/6 | 0.0% | 0.0% | 120.0 | 0.05 | 55384.62 |
  ```

### Step D — Win11 Runner & How-To Doc
- Created `tools/RUN-THINK-BUDGET-SWEEP-WIN11.ps1` (default `-Port 8095`, `-Repeats 3`, enforces Win11 WDDM invariants, writes to `bench-results/think-budget-sweep/<yyyyMMdd-HHmmss>/`).
- Created `docs/research/think-budget-sweep-howto.md` covering arm definitions, `answer_room` interaction, PC run instructions, and table reading order.

### Step E — Unit Tests & Self-Test
- Created `tools/test_task_quality_harness.py` (payload `reasoning_budget_tokens` inclusion/omission, `compute_server_auto_cap` for 2048 -> 1536 and 8192 -> 6144, and summary truncation rates / medians / repeats aggregation).
- Created `tools/test_think_budget_sweep.py` (`render_sweep_md` columns & arm order + `--mock` end-to-end 5-arm smoke test on ephemeral port).
- Test results:
  - `python3 -m pytest ...` -> `No module named pytest` in `/usr/bin/python3`; ran `python3 -m unittest tools/test_task_quality_harness.py tools/test_think_budget_sweep.py -v` -> **Ran 5 tests in 5.010s, OK**.
  - `python3 tools/task_quality_harness.py --self-test` -> **task_quality_harness self-test OK**.

---

# App control sliders (feat/app-control-sliders, BRIEF.md 2026-12-10)

## Session start (starting)
- Read BRIEF.md. Branch feat/app-control-sliders @ 4424503c. Existing PROGRESS.md/SUMMARY.md are from prior engine waves — appending a new section, not redoing/completing those old steps. SUMMARY.md will be replaced for this task (BRIEF requires fresh SUMMARY.md).
- tools/*.ps1 phantom mods ignored per instructions.
- Assumptions so far: none beyond brief; slider design will follow Seg/Select visual language.

## Session resume #1 (2026-12-10, run2) — pre-implementation checks
- Re-read BRIEF.md + BRIEF_RESUME.md; run1 changed no code. Branch feat/app-control-sliders @ 4424503c, clean except pre-existing tools/*.ps1 phantom mods (ignored, not touched).
- Mapped current state: store.ts CHAT_BUDGET_CHOICES=[0,2048,8192,32768] + validChatDefaults rejects others (999999→0); ComposerControls THINKING_BUDGETS menu buttons + effort menu buttons; ChatDefaultsSetting BUDGET_LABELS Selects; NativeSettings DecimalInput for reasoning_budget_tokens + sampling temperature; .st-slider CSS already exists in app.css/liquid.css/kit; context size editable in NativeModels (native path Select over catalog contexts) and ModelRun legacy card (presets 32/64/128/256K + custom K input → beginner.contextLength + expert ctx.length).
- Started `npm ci --include=dev` in app/host (background) for later test/typecheck runs.
- Plan: generic Slider in ui.tsx (detent steps + numeric modes, native range input, aria-valuetext readout); store keeps any integer budget 0..32768 (clamp out-of-range) with new step list incl. 768; composer/chat-defaults/native-settings/context wired to it. Existing chat-defaults test expecting 999999→0 will be updated (brief-intentional: now clamps to 32768) with old→new documented in SUMMARY.md.


## Session resume #2 (watchdog relaunch, 2026-12-10 09:32 JST)
- run2 DIED_OTHER 07:52:53 JST after 189s (mapping done, `npm ci` started in app/host, no code changed). Watchdog relaunched as run3 (`BRIEF_RESUME2.md`, resume_count 2 = LAST automatic resume under the cap). Chain deadline 12:30 JST.

- run3 DIED_OTHER 09:33:26 JST after 37s (one log line only: partial `npm ci` noted, re-run started; no code changed, no PROGRESS.md update). resume_count is now 2 = cap. NO further automatic relaunch; pen decision needed.

## Session resume #3 (run4, 2026-12-10) — Step 0 install + implementation start
- Read BRIEF_RESUME3.md + BRIEF.md + PROGRESS.md (mapping from run2 trusted; context editable fields recorded there: NativeModels native Select over catalog contexts, ModelRun legacy presets 32/64/128/256K + custom K input).
- Step 0 install: first `npm ci --include=dev` FAILED exit 226 (EROFS writing ~/.npm cache — sandbox read-only home). Retried with `--cache $PWD/.npm-cache` in app/host: SUCCESS (added 82 packages, 30s, node_modules/.package-lock.json present). Note: app/host/.npm-cache dir created; must not be committed (gitignored? check before commit — remove or ensure ignored).
- Implementation order per BRIEF_RESUME3: (a) ui.tsx Slider, (b) store.ts budget validation, (c) ComposerControls, (d) ChatDefaultsSetting, (e) NativeSettings, (f) context slider, (g) tests. Deliverables refreshed after each step.
- Assumption: slider covers shared Slider in ui.tsx usable in detent mode (steps array, position=index) and continuous mode (min/max/step number). CSS already has .st-slider styles from run2 mapping — verify and reuse, only add missing.
- Step (a) ui.tsx Slider: added shared `Slider` (detent steps + continuous modes, native range input, aria-valuetext readout, FieldContext labelling) after Seg. CSS: added `.st-slider-field`/`.st-slider__readout` to liquid.css (kit `.st-slider` styles already existed in app.css/liquid.css/kit). Next: (b) store.ts.
- Step (b) store.ts: CHAT_BUDGET_STEPS=[0,256,512,768,1024,2048,4096,8192,16384,32768] (includes 768); CHAT_BUDGET_CHOICES kept as alias (back-compat import). New `validThinkingBudget` accepts any integer 0..32768, clamps out-of-range to nearest bound (999999→32768, brief-intentional; old test expectation 999999→0 will be updated + documented). New `formatThinkingBudget` (0→"No limit", 2048→"2K", 768→"768"). validChatDefaults uses it. Deliverables refreshed next.


## Session resume #4 (watchdog relaunch, 2026-12-10 13:31 JST)
- run4 DIED_OTHER 13:22:47 JST after 158s (install fixed via --cache $PWD/.npm-cache; steps (a) ui.tsx + (b) store.ts done; implementation.patch + SUMMARY.md refreshed and watchdog-verified). CAUTION: run4's last log line claimed step (c) ComposerControls done, but the file is untouched on disk (mtime 2026-12-09 22:40) — the claim was a final-text-turn artifact, not a write. Resume from (c) per BRIEF_RESUME4.md.
- Watchdog relaunched as run5 (BRIEF_RESUME4.md, resume_count 4, chain deadline 16:00 JST). No resume cap per pen's 2026-12-10 Ember policy.
- Session resume #4 (run5): Verified steps (a)-(b) on disk (ui.tsx Slider, store.ts CHAT_BUDGET_STEPS incl 768 + clamp + formatThinkingBudget), node_modules present, ComposerControls untouched. Starting step (c) ComposerControls.tsx.

## Session resume #5 (run6, 2026-12-10) — steps (c) onward
- run5 died after verifying (a)-(b) and logging intent; ComposerControls.tsx untouched, steps (a)-(b) verified on disk (ui.tsx Slider, store.ts CHAT_BUDGET_STEPS incl 768 + validThinkingBudget clamp + formatThinkingBudget), node_modules present.
## Resume #5 (run6) update
- Step (c) ComposerControls.tsx DONE: effort menu buttons replaced with a detent Slider over activeEfforts (value strings unchanged, wired to same thinking preference; hy4 3-detent Off/High/Max preserved; apiOnlyDefault disables slider as before); Token limit THINKING_BUDGETS menu replaced with Slider over CHAT_BUDGET_STEPS + formatThinkingBudget readout (0/256/512/768/1024/2048/4096/8192/16384/32768), keeping collapsible <details> (open when budget!=0) and disabled when effort is Off; apiModel path (no budget UI) unchanged. Added .composer-slider-endpoints CSS (theme tokens). THINKING_BUDGETS constant removed. Refreshing deliverables; next (d) ChatDefaultsSetting.
- Step (d) ChatDefaultsSetting.tsx DONE: effort Select -> detent Slider over CHAT_EFFORT_CHOICES (same thinking strings, wired to setChatDefaults); budget Select + BUDGET_LABELS fixed map removed -> Slider over CHAT_BUDGET_STEPS with formatThinkingBudget-generated labels (no fixed map), disabled when thinking is Off (mirrors composer). Mode Select unchanged. Next: (e) NativeSettings + check native-settings server untouched.
- Step (e) NativeSettings.tsx DONE: reasoning_budget_tokens renders budget Slider (CHAT_BUDGET_STEPS + formatThinkingBudget) PLUS existing DecimalInput (full 0..1048576 kept; server validation in native-settings.mjs untouched); sampling temperature renders continuous Slider (0..2 step 0.05, rounded to 0.01) PLUS existing DecimalInput; other sampling fields unchanged. Inkling hidden-fields set still hides reasoning_budget_tokens unchanged. Next: (f) context slider in NativeModels (verify editable field first).
- Step (f) NativeModels.tsx DONE (verified editable field): 'Conversation context' Select replaced with detent Slider over contextChoices(contextList, context) (catalog contexts + current value when off-list; brief steps 32768..524288 are in default catalog fallback) wired to same setContextPicked(true)+setContext(n) — applies on next model load. ModelRun legacy card (presets 32/64/128/256K + custom K) left unchanged per run2 finding priority (native path is primary). Next: (g) server BUDGETS + tests + typecheck.
- Step (g-part1) server+tests DONE: server/agent/llm-shape.mjs BUDGETS [2048,8192,32768] -> [256,512,768,1024,2048,4096,8192,16384,32768] (positive steps; nearestBudget logic unchanged, 0 stays 0) so a composer-chosen 768 reaches the engine on agent turns. chat-defaults.test.mjs: 999999->0 expectation updated to clamp 32768 (documented old->new); added test: stored 768 survives reload, CHAT_BUDGET_STEPS includes 768, CHAT_EFFORT_CHOICES unchanged, formatThinkingBudget labels. agent-shape.test.mjs BUDGETS/nearestBudget expectations updated (768->768, 5000->4096 nearest). Next: run targeted tests + typecheck, then full suite retry budget.

## Session resume #6 (run7) — step (g-part2) tests + typecheck + full suite + commit prep
- Verified disk state: branch feat/app-control-sliders @ 4424503c; steps (a)-(g-part1) on disk (11 app files modified); node_modules present. implementation.patch regenerated with `git diff -- app/` (37,855 B, 11 files, includes thinking-direct.test.mjs which was missing from the run6 patch); `git apply --check --reverse implementation.patch` passes.
- Typecheck: `npm run typecheck` (tsc --noEmit) in app/host — PASS (exit 0, ~31s, node v24.22.1).
- Targeted tests: `node --test tests/chat-defaults.test.mjs tests/agent-shape.test.mjs tests/thinking-direct.test.mjs` — 14 tests, 13 pass, 0 fail, 1 skipped (agent-shape "native agent requests…512K" skipped: STRATA_HARNESS_DIR not set — pre-existing env skip). Related sweep (native-settings, native-models-context, native-models, api-reasoning-effort, openrouter-reasoning, hy4-family, context-ui, chat-store, harness-budget, model-run): 81 tests, 78 pass, 0 fail, 3 skipped (harness-env guards). No code fixes needed.
- Full suite: `npm test` (scripts/test.mjs, STRATA_TEST_TIMEOUT_MS=240000) — 2536 tests, 2364 pass, 24 fail, 148 skipped, duration 274.7s. ALL 24 failures verified pre-existing/environmental, none caused by the slider changes: every failure opens files under repo-root `terminal/**` (e.g. terminal/serve/web/components.css, terminal/setup.py, terminal/tests/data/gpu_roles_vectors.json, terminal/serve/web/locales/), but this worktree is a sparse checkout (`core.sparseCheckout=true`, patterns app/docs/research/tools only) so the `terminal/` tree (1601 tracked files) is absent on disk. Re-running suspect files in isolation reproduced the same ENOENTs. The 24: catalog-registered, drafting memory, fit-label-rule, fix0215 (b), french-typography-all, german-sie, gpu-roles, ime-fields, kit-copy, kv-choice-family, load-pictures, locale-complete ×4, monitor-gpu-load-hint, native-fit, own-path-fit, rtl-send-arrow ×2, run-config-check, timeskip-real ×2, tune-and-timeskip-routes (spawn python3 ENOENT in the suite's scrubbed env). Log: full-suite-run7.log (workdir root, uncommitted). Fixing = expand sparse-checkout, out of scope/budget; recorded, not hidden.
- Assumption: none beyond brief. Commit next (app/ files only): tools/*.ps1 phantom mods and app/host/.npm-cache untouched/uncommitted.

---

# Heterogeneous 28 GB 2-GPU (`RX 7800 XT` KFD + `RTX 3060` CUDA) Milestone (`rx7800xt-opt`, 2026-12-26)

- **PCIe Gen3 x4 Verified Stable:** Reverted BIOS `PCIEX16_2` from Gen4 to Gen3 x4 (`3.19/3.38 GB/s` pinned DMA, `Replays Since Reset = 22 → 22 (+0 replays)`, `Rollovers = 0`, `SWAP = (0, 0)`).
- **2-GPU Batched Prefill Overhaul (`I8RM_F16` + `MT=4` + 3-Stream Double-Buffered Pipeline):** Turned `-21.9%` prefill regression into **`+18.8%` 2K (`779.6 → 926.1 tok/s`)** and **`+19.6%` fresh 8K (`795.9 → 952.2 tok/s`)** (`hetero_wait_nv = 0.074 ms`).
- **Zero-Extra-LDS (`32,768 B` strict-gfx1101) Coalesced 128B `mirror_q8` + Row-Major `mirror_scale` Verify16:** Cut `post_attn_norm` `-50.4% to -52.0%`; `IQ3_S (k=17)` Verify16 **`36.68 → 35.69 ms/r` (`min = 34.00 ms/r`)**; `Q4_K_M (k=26)` Verify16 **`39.20 → 37.90 ms/r` (`min = 37.20 ms/r`)** — both `Argmax 16/16` exact & SILVER KLD (`max <= 0.00282`).
- **`Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf` (`15.77 GiB`) + 256K Uncompressed FP16 KV:** Added Q4_K `token_embd`, `Q6_K/Q6_K` KV split-K, RX 7800 XT fused Q4_K GU, and RTX 3060 Q6_K Tile-8-SOA + Fused Q4_K GU+SiLU MMA (`12/12` CPU FP32 parity `cos >= 0.99999985`, `238–270 GB/s`); fits 256K FP16 KV 100% in VRAM (`15,376 + 6,663 MiB`, `0 B` swap); **`15/15` Needle PASS** (`IQ3_S` 4K/32K/256K 9/9 + `Q4_K_M` 4K/256K 6/6); Python coding up to **`212.51 tok/s` (`acc=10.00`)**.
- **Lean 4 Formal Verification + Tooling + Desktop UI:** Extended `proofs/lean/StrataHetero2GpuProofs.lean` to **34/34 theorems (`0 sorry / 0 warnings`)** wired into `tools/ci_hardware_free_all.py` (`19 PASS / 0 FAIL`); added `--gpu2` / `--ffn-split-nv` to `tools/kfd_unified_bench.py`; added quant selector + RTX 3060 2-GPU controls to `GlimmerLocalCard.tsx` / `glimmer-launcher.mjs` (`8/8` tests, `typecheck`, `vite build` PASS).

---

# 2026-12-27 — `gfx1101` Q6_K PF128, Q6_K Split-K/LDS, Q4/Q5/Q6 `NT_STAGGER`, Fused `Q+Gate`, & Full DF2 `Q8_0` (`rx7800xt-opt`)

- **ROCm 10.2 Strict HSACO + Full 49-Tensor `DFlash-2 Q8_0` + Safety Guards:** Accepted ROCm 10.2 clang 24 target triple in `gen_hsaco_metadata.py` (`--strict-gfx1101` PASS: `0 B` scratch, Wave32, `<= 32 KiB` LDS); completed full 49-tensor `DFlash-2 Q8_0` (`conv_proj`/`selector_hidden` native Q8_0 Tile-16-SOA + 1 MiB chunked BF16 `selector_predecessor/successor`), added automatic `[WARN] [DF2 BASE-MODEL MISMATCH]` guard, and added live external desktop VRAM subtraction in `strata_glimmer_kfd.cpp` (`Q4_K_M` peak AMD VRAM `16,161.4 → 15,570.0 MiB`, `vram_ok=true`).
- **`2-GPU Q4_K_M` Prefill & Verify16 Records:** Added `gemm_wmma_q6k_tile16_pf128_kernel<128/256>` (`ffn_down_other` `-28.3%` / `1.40×`, KLD **`0.000014` GOLD**), `Q6_K` Verify16 Split-K=4 + `8 KiB` LDS (`ffn_down_q6k` `-30.0%`), `Q4_K` fused `Q+Gate` pair (`42/52` layers), `Q4/Q5/Q6` `NT_STAGGER` (`o_proj_other` `-19.4%`), RTX 3060 `100 KiB` SMEM carveout + non-IQ3 `F16→I8` quant skip, and `k_speed=20`:
  - Verify16 (`k=19`): **`36.51 → 33.60 ms/r`** (`-2.91 ms/r`, `min=33.29 ms/r`, `Argmax 16/16` exact, KLD **`0.000400` GOLD**, `1.17×` faster than 1-GPU `IQ3_S`).
  - Prefill (`k=20`): PF512 **`1,048 → 1,133.3 tok/s`** (`hetero_wait_nv = 1.02%`), 2K Prefill **`806.3 → 870.4 tok/s`** (`+8.0%`).
  - 14-Prompt Fixed Decode: **`125.80 → 143.00 tok/s` (`+13.68%`)** (`1-GPU IQ3_S`: **`136.62 → 139.38 tok/s` (`+2.02%`)**, Draft **`4.867 → 4.709 ms/r` (`-3.3%`)**).
- **Zero-Swap, Zero-Replay & Formal Verification:** PCIe Gen3 x4 **`+0` replays (`1961 → 1961`, `Rollovers = 0`)**, `SWAP = (0, 0)`, Lean 4 **`53/53` theorems PASS (`0 sorry / 0 warnings`)**, `test_kfd_wave_abcd_ports` **31/31 PASS**, `test_kfd*py` **39/39 PASS**, `ci_hardware_free_all.py --kfd-fast` **11 PASS / 0 FAIL**.

---

# 2026-12-28 — Citri v3 Validation, DRM `Writeback` `+512 MiB` Fix, 64 MiB MALL Swizzle, `Q6_K` LM-Head Optimization, Spill-Aware `head_screen`, & Next-Phase Design (`rx7800xt-opt`)

- **Branch Sync & Desktop Integration:** Rebased `desktop-model-picker` onto `origin/rx7800xt-opt` (`23654c685`, +40 remote commits including Citri ports v3 & CUDA Graphs), resolved conflicts in `glimmer-launcher.mjs` and `GlimmerLocalCard.tsx` preserving both unified model picker and `GlimmerReadings` dual-GPU dashboard (`22/22` + `206/206` host tests, `typecheck`, `vite build` PASS); fixed `kfd_http_server.hpp` `-Werror=conversion` and `StrataCitriPortsProofs.lean` `Nat.mod_le`.
- **Real-Silicon Verification & Implemented Wins (`Replays=0`, `Rollovers=0`, `SWAP=(0,0)`, `--strict-gfx1101` PASS, `ptxas 0 B spills`):**
  - **DRM Virtual `Writeback` Fix (`kfd_driver.hpp`):** Reclaimed `+512 MiB` headless VRAM budget (`15,360 → 15,872 MiB`); `2-GPU Q4_K_M` auto-k Verify16 **`38.49 → 36.20 ms/r` (`+6.33%`)**, PF512 8K **`896.2 → 982.2 tok/s` (`+9.59%`)**, 10K Prefill **`785.2 → 848.9 tok/s` (`+8.11%`)**.
  - **Infinity Cache (64 MiB MALL) X-Group Swizzle + Lean 4 General Bijection Proofs (`∀ X, R, G > 0`):** `ffn_gu128_*` (`G=16`) boosted `1-GPU IQ3_S` PF512 **`982.3 → 1,004.1 tok/s` (`-11.3 ms/tile`)** & 10K Prefill **`844.4 → 859.1 tok/s` (`-204 ms`)** (`ΔKLD=0`, exact `Token IDs`); `q4k/q5k/q6k pf128` (`G=8`) improved `>64 MiB` down projections; `iq3s/iq3xxs` down (`<64 MiB`) kept unswizzled.
  - **`Q6_K` LM-Head (`gemm_wmma_q6k_lmhead_argmax_kernel<4>`):** `NT_STAGGER` + `8 KiB` XOR LDS `s_X` + `sched_barrier` dropped VGPR `158 → 115` (`0 B` scratch), cutting `lm_head_q6k+red` **`2.227 → 2.123 ms` (`-104 µs/r`)** on 1-GPU and **`2.067 → 2.025 ms`** on 2-GPU (`Argmax 16/16` exact).
  - **Spill-Aware Optional `head_screen` Planner + Lean 4 Section 8 Proofs:** Admits 502 MiB 3-bit screen iff `kHs ≤ kNo`; on `2-GPU Q4_K_M`, drops `k=26/27 → k=22/24`, boosting Verify16 **`36.20 → 35.31 ms/r`** and PF512 8K **`982.2 → 1,066.3 tok/s`** (10K Prefill **`848.9 → 905.4 tok/s`, `+6.7%`**).
  - **Remote 40-Commit Silicon Confirmation:** Static kernargs in VRAM (`07a75b498`) cut 1-GPU Draft **`4.83 → 4.58 ms/r` (`-5.2%`)**; RTX 3060 CUDA Graph (`3d3d4f16b`) passed byte-exact parity with `M=64 blk.36` compute `-25%` (`0.931 → 0.697 ms`).
- **Next-Phase Architecture Design Saved:** Profiled `38.4K` `RotG4:k5v4` (`Verify16 = 104.80 ms/r`, **`qknorm+attn = 68.91 ms = 65.8%`** due to 256× redundant single-wave decodes) and authored [`docs/research/RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md`](docs/research/RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md) covering (1) `RotG4` Cooperative GQA-16 / Multi-Row Shared Decode + Split-K (`ΔKLD=0`), (2) 70/30 Vocab-Parallel 202K `Q6_K` LM-Head (`-316 MiB` AMD VRAM, `128 B` D2H), (3) Citri v3 unwired component triage, and (4) Mutter iGPU primary EGL reclamation (`+0.72–1.17 GiB` VRAM).
- **CI & Proofs:** `ci_hardware_free_all.py --kfd-fast` **11 PASS / 0 FAIL**, `test_kfd_wave_abcd_ports` **32/32 PASS**, `test_citri_ports_cxx23` **9/9 PASS**, all Lean 4 proofs PASS (`0 sorry / 0 axiom / 0 warnings`).

---

# 2026-12-29 — `RotG4:k5v4` Cooperative Split-K Decode (`6.7×–20.2×`) & `65/35` Vocab-Parallel 202K `Q6_K` LM-Head (`KL=0`) (`rx7800xt-opt`)

- **Design 1 — `RotG4:k5v4` Cooperative Multi-Q + Split-K Decode (`glimmer_global_kv_2bit_gfx1101.hpp`, `kfd_global_kv_2bit.hpp`, `strata_glimmer_kfd.cpp`, `bench_kfd_rotg4_gfx1101.cpp`, Lean 4 Section 9):** 2-pass Split-K (`VGPR=114, LDS=8192 B, 0 B scratch, Wave32, lds_barrier()`, `S=32/16/4`, `4.06 MiB` VRAM scratch when `cold=1`, opt-out `STRATA_KFD_ROTG4_LEGACY=1`). Real RX 7800 XT microbench (`max_diff ≤ 4.75e-6`): **`6.72×–20.23×`** (`38.4K M=1 15.64×`, `38.4K M=16 6.72×`, `128K M=16 8.59×`, `256K M=16 20.23×`, `256K M=64 11.72×`). Real E2E (`1-GPU IQ3_S`, `compressed=1`, 11.1K Needle 3/3): Verify16 **`132.30 → 67.90 ms/r` (`1.95×`)**, Decode **`54.46 → 102.22 tok/s` (`+87.7%`)**, Prefill **`332.37 → 426.33 tok/s` (`+28.3%`)**, 16/16 exact Token IDs.
- **Design 2 — `65/35` Vocab-Parallel 202K `Q6_K` LM-Head (`cuda_ffn_sm86.cu/hpp`, `glimmer_attention_gfx1101.hip`, `kfd_hetero_2gpu.hpp`, `kfd_df2_speculative.hpp`, `strata_glimmer_kfd.cpp`, Lean 4 Section 10):** `V_amd=131,328 / V_nv=70,720`, `128 B` D2H merge (`KL=0`, `0 B` ptxas spills, `sign_mul` scale-matched, `Df2KfdEngine` `V_out_w_` clamp). Real `2-GPU Q4_K_M` 1-Var A/B: `lm_head_q6k+red` **`2.081 → 1.383 ms` (`-33.5%`)**, Verify16 **`34.001 → 33.508 ms/r` (`min 33.406`)**, **`-368.5 MiB` AMD VRAM reclaimed**, 100% exact Token IDs across V16 & 11K Needle. Combined `2-GPU Q4_K_M` `256K` `compressed=1` Needle 3/3: **`104.59 tok/s` decode / `488.93 tok/s` prefill** (`amd_vram 15,204.6 MiB`, 16/16 exact Token IDs).
- **CI, Proofs & Invariants:** `test_kfd_native_cxx23` PASS, `test_kfd_wave_abcd_ports` **36/36 PASS**, `test_citri_ports_cxx23` **9/9 PASS**, `bench_cuda_ffn_sm86 --self-test` PASS, `ci_hardware_free_all.py --kfd-fast` **11 PASS / 0 FAIL**, all 4 Glimmer Lean 4 proof files PASS (`0 sorry / 0 axiom / 0 warnings`), `SWAP = (0, 0)`, `Rollovers = 0`.
- **Qwen4-35B-A3B Swift GGUF — Stage 1 RTX 3060 12 GB VRAM Tiered `PLE-Q8_0` Engine (`libstrata_cuda_ple_sm86.so`, `STRATA_PLE_CUDA_VRAM=1`, Lean 4 Section 11 PASS, `0 B` ptxas spills):**
  - Verified same-process HIP (ROCr 10.2) + CUDA (ClosedRM `595.112.07`) coexistence (`EXIT_RC=0`, `Replays 902→902 [+0]`, `Rollovers=0`, `SWAP=(0,0)`) in `build-linux-gfx1101-q4lite/strata` (after fixing 8 pre-existing ROCm 10.2 build errors and adding `cuda_vram_active()` double-load/keepalive guards in `generate.cpp`).
  - Standalone `bench_cuda_ple_sm86`: `PLE-IQ4_NL` 100% VRAM resident (`0 B` host, `T=1 18.7 µs / T=6 32.0 µs / T=8192 20.07 ms`, 0 mismatches); `PLE-Q8_0` tiered (`10,959.8 MiB VRAM + 9,792.6 MiB RAM`, `T=1 18.6 µs / T=6 32.0 µs / T=8192 20.03 ms`, 0 mismatches).
  - Full 8-arm E2E 1-Var A/B (`Heretic IQ3_XXS + PLE-Q8_0 + dflash2-q8.df2p`, `STRATA_PLE_CUDA_RESERVE_MIB=2048`, `STRATA_STRICT_ZERO_SSD=1`, 100% bit-exact Token IDs across all arms): 8K Prefill PLE wait **`151.4 ms (direct) / 223.4 ms (mmap) → 3.5 ms (-97.7% / -98.4%)`**, 8K Prefill **`2,661 / 2,574 → 2,766 tok/s (+3.94% / +7.45%)`**, TTFT **`-266.9 ms`**, Decode `verify host` **`0.275 → 0.032–0.037 ms/r (-86.5% to -88.4%)`**, `148.95 → 150.51 tok/s`, **`0 SSD reads`**, **`-9.70 GiB` DDR5 RAM saved** vs `--ple-io ram`.
- **Qwen4-35B-A3B Swift GGUF — Stage 2 RTX 3060 `DFlash2` (`sm_86` 2-Bit Screened Head) + Decoupled Low-VGPR MoE `native_gu_fused_n64_kernel<16/17/18/21/22>` (`rx7800xt-opt`, Lean 4 Sections 12–13 PASS, `0 B` ptxas spills, `rocprofv3 SCR=0B`, `KL = 0.000000 GOLD`):**
  - Built `libstrata_cuda_dflash2_sm86.so` (`STRATA_DFLASH2_CUDA=1`, `cudaHostAlloc`+`cudaMemcpyAsync` DMA only, 8 CUDA Graphs, `fork=1`, TC attention, 2-row/warp planar `Q6_K` head `0.905→0.628 ms`, plus zero-LUT 2-bit screened draft head + planar `Q6_K` Top-256 rescore -> Top-16 `0.697→0.469 ms`; `dflash2-q8` `2.144→1.924 ms/r`, `dflash2-q4` `1.839→1.614 ms/r`, `0 MiB` AMD VRAM, `M_ROWS=1116` partial-tail CTA selftest PASS, `0 B` spills across all 34 kernels).
  - Decoupled `native_gu_fused_n64_kernel` from `qwen4_subwarp` (eliminating conflict with `native_down_lds_n16_kernel`) and extended to all 5 Swift IQ types `{16,17,18,21,22}`: `rocprofv3` confirmed **`VGPR 200–208 → 64`** (4 waves/SIMD) across all 5 types, **`SCR=0 B`** on 100% of dispatched kernels, and inter-kernel bubbles cut **`3.61 → 0.87 ms/r (-76%)`** when paired with `STRATA_SIDE_MIXER=2 + STRATA_DF_BRANCH=1` (`-68.6 ms` / `-95.1 ms` bit-exact win on 256-tok code).
  - **Real 1,024-tok C++23 Code:** **`204.20 → 232.14 tok/s`** (`18.24 → 15.26 ms/r`, **`-16.3%`**, `1,440 MiB` free AMD VRAM with HIP DFlash2; **`219.76 tok/s`** with **`2,088 MiB`** free AMD VRAM with 2-GPU CUDA DFlash2). **Exact KLD Gate:** `KL = 0.000000`, `Max |ΔLogit| = 0.000000`, **`GOLD`**.
  - **64K FP16 & 128K INT8 Bilingual Needle `3/3` PASS (`Rollovers=0`, `SWAP=(0,0)`):** 2-GPU RTX 3060 CUDA DFlash2 beat 1-GPU HIP DFlash2 in both prefill and decode (**64K: `117.46 vs 112.73 tok/s` Dec, `1,599.9 vs 1,572.7 tok/s` PF**; **128K: `112.26 vs 109.50 tok/s` Dec, `1,781.3 vs 1,755.0 tok/s` PF**) while keeping **`10,240/10,240` zero-doorbell all-resident experts** and **`0.0 MB` decode file reads** (vs HIP dropping to `9,798` / `9,682` slots with `50.7–88.7 MB` decode file reads). Next: Stage 3 (HF Pareto `UD-Q4_K_M` / `UD-Q4_K_XL` 28 GB 2-GPU evaluation + remaining `rdna_kq_kernel<13>` / `rdna_gr_bf16_fused` / `down_n16 MIN_BLOCKS=4` wins).

---

# wave13-hy-host — GUI host implementation (2026-12-29)

- **Item 1 — `84018895f33cdde02a9e3809c82e20ca8ccd47ba`:** `app/host/server/rx7800xt/optin-control.mjs` + `app/host/tests/rx7800xt-optin-flag-coverage.test.mjs`: exposed 3 existing default-OFF KFD env optimizations (`STRATA_KFD_DROP_GGUF_CACHE`, `STRATA_KFD_STAGING_GAP_FILL`, `STRATA_KFD_ROTG4_FP16_BUDGET`) in the GUI opt-in spec and derived all three presets from `OPTIN_FLAG_SPECS` to eliminate preset drift. Offline targeted tests: 20/20 PASS (`rx7800xt-optin-flag-coverage` + `rx7800xt-desktop-ux-optin`); patch apply/reverse PASS. No hardware/perf claims; GPU NOT RUN.
- **Item 2 — `5d4956b554eb84fe2c46de111ba2bb7838b88601`:** `app/host/src/components/rx7800xt/Rx7800XtDrawer.tsx` + new `optin-flag-recovery.ts` + `tests/rx7800xt-optin-flag-recovery.test.mjs`: on opt-in spec fetch failure, retain the last known spec set and unsaved draft instead of silently shrinking to the 5-flag fallback; show a plain-language alert with a Retry button; pass the refresh AbortSignal consistently. Targeted tests 26/26 PASS; patch apply/reverse PASS. Hardware/GPU NOT RUN.
- **Item 3 — `e308d88cf6ce14c096742cde0dd417f3eb041f38`:** Deleted zero-consumer `app/host/src/app/TaskTree.tsx` (superseded by Sidebar + TaskBoard) and cleaned orphan assertions from `tests/split-qa2-dialogs.test.mjs` and `tests/ui4-fixes.test.mjs`. Targeted tests 6/6 PASS; `npm run typecheck` PASS; patch apply/reverse PASS.
- **Item 4 — `1124780b75a25223ebd5d4d5c76a4b1bf1263e6e`:** `app/host/src/lib/model-picker.ts`, `ChatModelPicker.tsx`, `tests/model-picker-default-fallback.test.mjs`: added `pickerEffectiveInstance` so an errored default instance never appears as the active chat model (falls back to a ready instance), and deduped installed entries lacking a model/config path. Targeted tests 9/9 PASS; `npm run typecheck` PASS; patch apply/reverse PASS.
- **wave14-hy-host Item 1 — `4bfb2444f5de9d2df7aa58c5db36c3c9f1027a6e`:** `app/host/server/rx7800xt/optin-control.mjs` + `tests/rx7800xt-optin-flag-coverage.test.mjs`: exposed 2 additional default-OFF KFD env optimizations (`STRATA_KFD_GGUF_FAST_SKIP`, `STRATA_KFD_OVERLAP_TOKENIZER`) in the GUI opt-in spec; presets derive from `OPTIN_FLAG_SPECS`. Targeted offline tests: 24/24 PASS; patch apply/reverse PASS. No perf claims; GPU NOT RUN.
- **wave14-hy-host Item 2 — `32c889aedc6eef6c72d12f4680607a355d39190d`:** `optin-flag-recovery.ts` + `Rx7800XtDrawer.tsx` + `tests/rx7800xt-optin-flag-recovery.test.mjs`: unusable `specs` in a successful `/api/rx7800xt/optin-flags` response now recover via last-known specs (plain-language alert + Retry) instead of silently shrinking to the 5-flag fallback; deleted hardcoded `OPTIN_PRESETS_FALLBACK` in favor of spec-derived offline presets (`deriveFallbackOptinPresets`) covering all flags. Targeted offline tests: 26/26 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.
- **wave14-hy-host Item 3 — `2c6484aeb72f19749a6a880719390effa3daf911`:** `Rx7800XtZeroCliWizard.tsx` + `tests/zerocli-wizard-error-recovery.test.mjs`: refactored mount settings load into `loadSettings(signal)`; on failure, first-run users now see a plain-language Japanese alert with a direct Retry button in both the minimized bar and the open wizard instead of a silent failure. Targeted offline tests: 15/15 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. Loopback E2E excluded per brief; GPU NOT RUN.
- **wave14-hy-host Item 4 — `2a933f87198079d0f0ef09c433b8e41f5e25ab31`:** Deletion duty: removed 13 zero-consumer declarations plus their private localStorage flag helper across 11 GUI-facing modules (`MetricGrid`, `isTidy`, `hasInitiallyChosenFolder`/`useFolderInitiallyChosen`/`markFolderInitiallyChosen`/`INITIAL_FOLDER_KEY`, `durationText`, `timeSkipNeedsReview`, `resolveOsRuntimeProfile`, `QWEN4_ALL_BUILDS`, `isQwen4GgufBuild`, `worstLevel`, `VOICE_ENGINE_STATES`, `SQLITE_PACK_PRAGMAS`, `SECONDARY_RTX3060_VRAM_CAP_MIB`) and added `tests/dead-gui-exports-deletion.test.mjs`. Targeted offline tests: 18/18 host + 31/31 root PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.

# wave15-hy-host — GUI host implementation (2026-12-29)

- **Item 1 — `ed5e03bf80a74657f4d3ab682a0eba205fb6e5a8`:** `repo/app/host/src/components/rx7800xt/optin-flag-recovery.ts` + `repo/app/host/tests/rx7800xt-optin-flag-recovery.test.mjs`: dedupe opt-in spec keys (first entry wins) and treat a strict subset of last-known specs from `/api/rx7800xt/optin-flags` as a degraded response (retain full specs, saved flags, and unsaved draft with plain-language alert + Retry) instead of silently shrinking toggles and dropping keys on next save. Targeted offline tests: 9/9 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN; no perf claims.
- **Item 2 — `375e3641853e00ba1699afa41d3226ccf02dccad`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + `repo/app/host/tests/rx7800xt-optin-flag-coverage.test.mjs`: exposed 2 further real default-OFF KFD env optimizations (`STRATA_KFD_DIRECT_VRAM_LOAD`, `STRATA_KFD_STAGING_STREAM_COPY`) in the GUI opt-in spec; all presets derive from `OPTIN_FLAG_SPECS`. Targeted offline tests: 27/27 PASS; patch apply/reverse PASS. No perf claims; GPU NOT RUN.
- **Item 3 — `462dc33fdf68c8c7de0be519cd48a6fa06795557`:** Deletion duty: removed zero-consumer `NativeBenchmark` dialog (~85 lines) plus 10 dead imports and its private `formatLocalDate`, `QWEN4_STRATA_BUILDS`, `discoverNvidiaCards`, `Dflash2Support`, `EngineEvent` across 6 GUI-facing modules; cleaned the orphan benchmark-card GUI assertion and added `tests/dead-gui-exports-deletion-wave15.test.mjs`. Targeted offline tests: 11/11 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.
- **Item 4 — `76903816f9e4b3c76867bb86c2a4f3bba23201d0`:** `repo/app/host/src/components/rx7800xt/optin-flag-recovery.ts`, `Rx7800XtDrawer.tsx`, `tests/rx7800xt-optin-flag-recovery.test.mjs`: added `preserveOptinDraft` and ref-synced draft/saved state setters so a successful `/api/rx7800xt/optin-flags` refresh keeps unsaved toggle edits while adopting untouched server values (previously any refresh silently wiped the draft). Targeted offline tests: 28/28 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.
- **wave16-hy-host Item 1 — `38afba0ca8d74958d3313635bc5cb67df5087b3a`:** `repo/app/host/src/components/rx7800xt/optin-flag-recovery.ts` + `repo/app/host/tests/rx7800xt-optin-flag-recovery.test.mjs`: replaced strict-subset check with `isDegradedSpecResponse`, so a `/api/rx7800xt/optin-flags` response dropping any previously-known toggle while padding with unknown keys (same or longer list) is treated as degraded and retains the full last-known spec set instead of silently shrinking toggles; zero-overlap replacement sets and reordered full sets remain accepted. Targeted offline tests: 29/29 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.
- **wave16-hy-host Item 2 — `a3c5b6cae7f3a1c3b8bf46da3af5d62b870fbf4f`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + `repo/app/host/tests/rx7800xt-optin-flag-coverage.test.mjs`: exposed 2 further real default-OFF KFD env optimizations (`STRATA_KFD_FAST_SSE`, `STRATA_KFD_GGUF_MMAP_PARSE`) in `OPTIN_FLAG_SPECS`; all presets derive from specs. Targeted offline tests: 29/29 PASS; patch apply/reverse PASS. No perf claims; GPU NOT RUN.
- **wave16-hy-host Item 3 — `5cbf59920cb2fa39797695a88f32d50eea99253e`:** Deletion duty: removed 12 zero-consumer declarations (`CUSTOM_BADGE`, `diskUsage`, `loadedVariant`, `newDownloadId`, `MARKER_FIELDS`, `compactionChoice`, `maintainHarness`, `setArchived`, `INSTRUCTIONS_SERVER`, `describeCommand`, `currentPort`, `stopPowerShellLoops`), unexported 3 internal-only symbols (`FuzzyResult`, `fuzzyMatch`, `sessionLog`), cleaned 2 now-unused imports (`uid`, `pathToFileURL`), and added `tests/dead-gui-exports-deletion-wave16.test.mjs`. Targeted offline tests: 8/8 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.
- **wave16-hy-host Item 4 — `a881fb8eec245c4a89ae8951fd105d224d80938f`:** `repo/app/host/server/rx7800xt/zero-cli-job-runner.mjs` + `repo/app/host/tests/zero-cli-job-runner-spawn-error.test.mjs`: catch synchronous `spawnImpl` throws (missing binary / EACCES / bad cwd) and record a bounded, visible failed job snapshot with error log, `finishedAt`, and Japanese failure summary instead of throwing to the GUI route; normal lifecycle unchanged. Targeted offline tests: 9/9 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.

# wave17-hy-host — GUI host implementation (2026-12-30)

- **Item 1 — `540c36200f74ba93f979576b820d3cf79986261f`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + `repo/app/host/tests/rx7800xt-optin-flag-coverage.test.mjs`: exposed 3 further real default-OFF KFD env optimizations (`STRATA_KFD_STREAM_REPACK`, `STRATA_KFD_SSE_ASYNC`, `STRATA_KFD_TOKENIZER_FLAT_HASH`) in `OPTIN_FLAG_SPECS`; all presets derive from specs. Targeted offline tests: 29/29 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. No perf claims; GPU NOT RUN.
- **Item 2 — `0705452bb3590d7a9f4a33e311a4c2c5f0febd93`:** Deletion duty: deleted 3 zero-consumer server constants (`REMOVED_DELEGATION_IDS`, `RX7800XT_TOTAL_VRAM_MIB`, `rx7800xtHeadroom`) and unexported 17 file-private GUI symbols across 11 components/lib modules (`MenuCloseContext`, `InstallPart`, `goalStatusText`, `noteLine`, `KldTierInfo`, `AdaptiveBonTelemetry`, `RsdTelemetry`, `VramHeadroomStatus`, `RlvrAutoTestBadge`, `LocalRlhfBonMeta`, `LocalRlhfRsdMeta`, `LocalRlhfKldTierBadge`, `useTweened`, `HelperThreadItem`, `cardTime`, `hostIsPaused`, `dataUrlToBlob`); added `tests/dead-gui-exports-deletion-wave17.test.mjs`. Targeted offline tests: 11/11 PASS (+ 40/40 related host/root tests PASS); `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.
- **Item 3 — `2c0c98aaed4d30825ba10ca543710662927b3503`:** `repo/app/host/server/rx7800xt/zero-cli-job-runner.mjs` + `tests/zero-cli-job-runner-utf8.test.mjs`: replaced per-chunk `Buffer.toString('utf8')` in Zero-CLI job log streaming with `StringDecoder('utf8')` + `decoder.end()` on flush, so a multi-byte Japanese character split across stdout/stderr data chunks is decoded intact instead of becoming U+FFFD in the GUI job log (pristine version reproduced `LoRA ���ージ: ��文ログ 50%`). Targeted offline tests: 11/11 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.

# wave18-hy-host — GUI host implementation (2026-12-30)

- **Item 1 — `8bc551138e5a4de89377577ce115409218f7c3c5`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + `repo/app/host/tests/optin-ab-output-utf8.test.mjs`: replaced per-chunk `Buffer.toString('utf8')` in the opt-in A/B runner's bounded captured-output buffer with `StringDecoder('utf8')` + `decoder.end()` and orphan-surrogate trimming at truncation edges, so split Japanese/emoji bytes in subprocess diagnostics reach the GUI intact instead of U+FFFD (pristine reproduced `LoRA ���������������: ��������������� 50%`). Targeted offline tests: 5/5 PASS (3 new + 2 related); `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN; no perf claims.
- **Item 2 — `b90bc6c588065b9e25d3a2b9fe045498084e0d65`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + `repo/app/host/tests/rx7800xt-optin-flag-coverage.test.mjs`: exposed 3 further real default-OFF KFD env optimizations (`STRATA_KFD_SKIP_ZERO_ALLOC`, `STRATA_KFD_STREAM_COPY_AVX512`, `STRATA_KFD_PF384`) in `OPTIN_FLAG_SPECS`; all presets derive from specs and toggles reach engine env only when enabled. Targeted offline tests: 14/14 PASS (optin coverage + A/B UTF-8 + recovery); `npm run typecheck` PASS; patch apply/reverse PASS. No perf claims; GPU NOT RUN.
- **Item 3 — `1c9a2d0f0561f206a95b8dc849857dcc50dc5bc2`:** `repo/app/host/server/rx7800xt/zero-cli-job-runner.mjs` + `repo/app/host/tests/zero-cli-job-runner-utf8.test.mjs`: handled string chunks after an incomplete `StringDecoder` byte sequence by dropping the trailing U+FFFD produced by `decoder.end()` instead of showing a replacement-character log line, and normalized all binary views through `Buffer` before streaming decode (pristine reproduced `['警告: 本語ログ 50%', '�']`). Targeted offline tests: 4/4 PASS (+ 9/9 spawn-error & coverage related PASS); `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.
- **Item 4 — `33fbc5546777f2bdaef79d9423fc67fe066b06af`:** `app/host/server/rx7800xt/zero-cli-settings-store.mjs` + `app/host/tests/rx7800xt-zero-cli-settings-store.test.mjs`: `inspectPatchFile` now verifies the full gzip stream (CRC32 + ISIZE via bounded `gunzipSync` with `maxOutputLength`) and a unified-diff header before reporting a `.patch.gz` valid to the GUI, instead of accepting any file with the 2-byte gzip magic; truncated/corrupt uploads and non-diff gzip archives are rejected with plain-language Japanese messages. Targeted offline tests: 13/13 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.

# wave19-hy-host — GUI host implementation (2026-12-30)

- **Item 1 — `ae7215cb39e7eb359a962e849b2f0f66cabfd47e`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + new `repo/app/host/tests/optin-ab-cancel-recovery.test.mjs`: `createOptinAbRunner.cancel()` now keeps the child attached until `close`/`error`, keeps `isRunning()`/`start()` accurate while termination is pending, escalates to `SIGKILL` after a bounded grace period when `SIGTERM` is ignored, and settles as `status: 'canceled'` with `finishedAt` so a fresh A/B run can start. Previously `cancel()` detached the child immediately, leaving the GUI stuck in `running` (and blocking all subsequent starts/cancels) whenever the child ignored SIGTERM. Targeted offline tests: 3/3 new + 8/8 related PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN; no perf claims.
- **Item 2 — `5c8c64f13373e0689e63f260b0ee1aaeab4ce063`:** `repo/app/host/server/rx7800xt/zero-cli-job-runner.mjs` + new `repo/app/host/tests/zero-cli-job-runner-active-job-retention.test.mjs`: `pruneHistory()` no longer evicts running jobs when more than `maxHistory` jobs are active (previously the newest active job vanished from the GUI and became uncancellable); `createStreamLineHandler.flush()` drops the trailing U+FFFD produced by an incomplete multi-byte UTF-8 sequence at stream end (e.g. a killed child) instead of showing a replacement-character log line. Targeted offline tests: 2/2 new + 6/6 related PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN.
- **Item 3 — `d7c4da32b74278f518bbdd3884eceef6a4360f9a`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + `repo/app/host/tests/rx7800xt-optin-flag-coverage.test.mjs`: exposed 3 more real default-OFF KFD env optimizations (`STRATA_KFD_PF128_HOT`, `STRATA_KFD_HETERO_CODEC_KV_ESTIMATE`, `STRATA_KFD_SWA_CHECKPOINT`) in `OPTIN_FLAG_SPECS`; all presets derive from specs and toggles reach engine env only when enabled. Targeted offline tests: 17/17 PASS; `npm run typecheck` PASS; patch apply/reverse PASS. No perf claims; GPU NOT RUN.

# wave20-hy-host — GUI host implementation (2026-12-30)

- **Item 1 — `41f7d66eb56b7ff12c854b633a2c320c18dc2a13`:** `repo/app/host/server/rx7800xt/zero-cli-job-runner.mjs` + new `repo/app/host/tests/zero-cli-job-runner-cancel-log.test.mjs`: `cancelJob()` now flushes buffered stdout/stderr partial lines immediately (previously lost while a child ignored SIGTERM or kept stdio open), and `appendLogLine()` freezes `progressHint` once canceled so post-cancel output cannot display a new percentage. Targeted offline tests: 2/2 new + 8/8 related PASS (pristine reproduced missing partial log lines); `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN; no perf claims.
- **Item 2 — `c6b94c185736934e6401489fdf3b30beb6a1d1db`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + `repo/app/host/tests/optin-ab-output-utf8.test.mjs`: `createBoundedOutputBuffer` now drops the trailing U+FFFD produced by `StringDecoder.end()` on a string chunk after incomplete UTF-8 bytes and at stream end, so GUI A/B diagnostics no longer show replacement characters for split Japanese text (pristine reproduced `'警告: �語ログ 50%'` and `'完了: �'`). Targeted offline tests: 2/2 new + 8/8 related PASS; `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN; no perf claims.
- **Item 3 — `65d276a068d13f65d9ddc129f781d122efbb7b73`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + `repo/app/host/tests/rx7800xt-optin-flag-coverage.test.mjs`: exposed 3 further real default-OFF KFD env optimizations (`STRATA_KFD_FAST_UTF8`, `STRATA_KFD_TOKENIZER_FAST_ENCODE`, `STRATA_KFD_HTTP_TUNE`) in `OPTIN_FLAG_SPECS`; all presets derive from specs and toggles reach engine env only when enabled. Targeted offline tests: 19/19 PASS (pristine coverage reproduced missing flags); `npm run typecheck` PASS; patch apply/reverse PASS. No perf claims; GPU NOT RUN.

# wave21-hy-host — GUI host implementation (2026-12-30)

- **Item 1 — `3d810c36840ee88800c92d9a7843687a21956fcd`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + new `repo/app/host/tests/optin-ab-robust-promotion.test.mjs`: `extractArmEnv()` now picks the first *populated* env mapping (an empty nested `arm.env_overrides: {}` no longer masks a populated flat `env_overrides`), and paired `complete()` accepts `all_runs_ok` arms with positive `runs_completed` when `config.runs` is omitted, while keeping every hard gate intact. Targeted offline tests: 2/2 new + 11/11 related PASS (pristine reproduced both rejections); patch apply/reverse PASS. `tsc` unavailable in this workdir (no `tsc` installed); no perf claims; GPU NOT RUN.
- **Item 2 — `a391dea90eea6b771eb83db848524e9a4641ada0`:** `repo/app/host/server/rx7800xt/zero-cli-job-runner.mjs` + new `repo/app/host/tests/zero-cli-job-runner-progress-and-spawn.test.mjs`: `startJob()` now fails visibly when `spawnImpl` returns no child process (previously the job stayed `running` forever with no completion or error event, uncancellable in the GUI); added regression coverage for step-count fallback on an out-of-range percent line. Targeted offline tests: 12/12 PASS (pristine reproduced stuck `running` job); patch apply/reverse PASS. `tsc` unavailable in this workdir; no perf claims; GPU NOT RUN.
- **Item 3 — `622b35c2e978cb210e0dd75d4c5e6512a46cdb12`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + `repo/app/host/tests/rx7800xt-optin-flag-coverage.test.mjs`: exposed 3 further real default-OFF KFD env optimizations (`STRATA_KFD_QUIET_LEND`, `STRATA_KFD_SYSTEM_PREFIX`, `STRATA_KFD_COMPRESSED_ROLLBACK`) in `OPTIN_FLAG_SPECS`; all presets derive from specs and toggles reach engine env only when enabled. Targeted offline tests: 2/2 PASS (pristine reproduced missing flags); patch apply/reverse PASS. `tsc` unavailable in this workdir; no perf claims; GPU NOT RUN.
- **Item 4 — `85d38cbb1b3333d6bba0828682a9ce4fd36bc1bc`:** `repo/app/host/src/components/rx7800xt/Rx7800XtZeroCliWizard.tsx` + new `repo/app/host/tests/zerocli-wizard-settings-reload.test.mjs`: `loadSettings()` now unconditionally syncs `autostartChecked` to `data.autostartEnabled === true` on every successful load/retry, so a server value of `false` clears a stale checked box instead of risking re-enabling autostart on apply. Targeted offline tests: 5/5 PASS (pristine reproduced stale state); patch apply/reverse PASS. `tsc` unavailable in this workdir; no perf claims; GPU NOT RUN.

# wave22-hy-host — GUI host implementation (2026-12-30)

- **Item 1 — `427a72ab549cfdea67882d1d45fd27e0eecf4e4e`:** `repo/app/host/src/components/rx7800xt/optin-flag-recovery.ts` + `repo/app/host/src/components/rx7800xt/Rx7800XtDrawer.tsx` + `repo/app/host/tests/rx7800xt-optin-flag-recovery.test.mjs`: added `liveAbortSignal()` and wired all three drawer loaders to drop an already-aborted `refreshAbortRef` signal; the open/tab effect now owns and clears the active refresh controller on cleanup. Previously an explicit opt-in Retry/Apply after a canceled refresh reused the aborted signal, so the GUI silently skipped the fetch and stayed in the error state. Targeted offline tests: 10/10 PASS (pristine reproduced missing live-signal guard); `tsc --noEmit` PASS; patch apply/reverse PASS. GPU NOT RUN; no perf claims.
- **Item 2 — `d1e77ac0a721c55f09b2f120b4d28305c1dbdc38`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + new `repo/app/host/tests/optin-ab-cancel-process-group.test.mjs`: the GUI A/B benchmark child now launches detached on Linux and `cancel()` signals `-child.pid` (SIGTERM then SIGKILL escalation) before falling back to `child.kill`, so canceling an A/B run no longer leaves orphaned harness/engine children holding GPU work. Targeted offline tests: 15/15 PASS (pristine reproduced missing detached group leader); `tsc --noEmit` PASS; patch apply/reverse PASS. GPU NOT RUN; no perf claims.

# wave23-hy-host — GUI host implementation (2026-12-30)

- **Item 1 — `e8cdd77b41682dbdcc428ce50458a46ec84d2817`:** `app/host/server/rx7800xt/router.mjs`, `repo/app/host/src/components/rx7800xt/Rx7800XtDrawer.tsx`, `app/host/src/locales/rx7800xt-*.json`, `app/host/tests/optin-ab-cancel-route.test.mjs`, `repo/app/host/tests/optin-ab-cancel-gui.test.mjs`: added `POST /api/rx7800xt/optin-ab/cancel` and a Cancel button for running paired A/B benchmarks; normalized the engine `canceled` status in the GUI (previously shown as Idle with an error alert). Targeted offline tests: 3/3 new + 64/64 owned PASS (pristine reproduced 404 and missing canceled UI); `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN; no perf claims.

- **Item 2 — `f6cc9259b5cd1e168b41b0b07bb7e97f17838b23`:** `repo/app/host/src/components/rx7800xt/optin-flag-recovery.ts` + `Rx7800XtDrawer.tsx` + `app/host/src/locales/rx7800xt-*.json` + `repo/app/host/tests/optin-flag-filter.test.mjs`: added `filterOptinSpecs()` and GUI keyword/enabled-only filtering with result count and empty state so 36+ opt-in toggles are navigable without editing saved or draft flags. Targeted offline tests: 4/4 new + 68/68 owned PASS (pristine reproduced missing helper); `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN; no perf claims.

- **Item 3 — `3583e2a7100ba600e5e657430af612112ae2d2b3`:** `repo/app/host/server/rx7800xt/optin-control.mjs` + `zero-cli-job-runner.mjs` + `repo/app/host/tests/cancel-escalation-exited-child.test.mjs`: guarded GUI cancellation against already-terminated children (exitCode/signalCode set while only `close` is pending) so cancel no longer signals a recycled process-group PID or rewrites a 0-exit completed A/B/Zero-CLI job as canceled. Targeted offline tests: 3/3 new + 71/71 owned PASS (pristine reproduced both bugs); `npm run typecheck` PASS; patch apply/reverse PASS. GPU NOT RUN; no perf claims.

# wave24-hy-host — GUI host implementation (2026-12-30)

- **Item 1 — `549ab5d8317b7d9ef8a9788a2b8179a495d7f541`:** `app/host/server/completion-stream.mjs` (new), `app/host/server/inference.mjs`, `app/host/tests/completion-stream-trailing-wait.test.mjs` (new), `app/host/tests/proxy-completion-open-trail.test.mjs` (new): design-origin X02 — extracted pure SSE framing into `readCompletionStream()` and added a fixed 1 s trail deadline after the first `finish_reason` (never extended by duplicate finish reasons), with `[DONE]` immediate exit, bounded reader cancel, abort race, and full timer cleanup. Pristine reproduced the real hang when an engine keeps the SSE connection open without `[DONE]`. Targeted offline tests: 7/7 new + 59/59 owned PASS; `npm run typecheck` PASS; patch apply/reverse PASS. No perf claims; GPU NOT RUN.

- **Followup `20261230T033558-345ad0ed` applied:** GitHub access is API ONLY (`gh_commit.py` / `strata-tip.sh`); no `git fetch`, `git ls-remote`, `git clone`, or https git remote operations from this point on.

- **Item 2 — `694527b8be1372ea49633d3000a10fdb5a1ad8c9`:** `terminal/strata_control/updater.py` + new `terminal/tests/terminal/test_isolated_runtime_probe.py`: design-origin R1 — added `isolated_runtime_probe()` and wired it into `binary_smoke()` after `--version`; the candidate package's own `strata-device --list-devices` runs in a child with isolated env (bounded 30 s); timeout or abnormal exit raises `TestStartFailed` so a broken bundled HSA/HIP runtime cannot be promoted, while GPU-less CI, missing helper and native KFD binaries stay `unverified`. Upstream bad-hash list not copied (not invented). Targeted offline tests: 4/4 new + 14/14 related PASS (pristine reproduced missing probe and promotion); patch apply/reverse PASS. No perf claims; GPU NOT RUN.

- **Item 3 — `a1247ebd171e35937f0dafed9f15f5be7103c406`:** `app/host/server/swift-desktop.mjs`, `app/host/src/lib/local-launch.ts`, `app/host/src/components/GlimmerLocalCard.tsx`, new `app/host/tests/swift-desktop-context.test.mjs`: design-origin D2 — replaced the hardcoded Swift 32768 / `int8` with `swiftLaunchContext()` validating a saved context profile (32K/64K/128K, default 32K) and the only verified KV format (`int8`); one value now drives `--max-context`, config `max_ctx`, the start payload, saved settings and the active display. Pristine reproduced ignoring `ctx: 65536` and `kv: 'fp16'`. Targeted offline tests: 4/4 new + 59/59 owned PASS; `npm run typecheck` PASS; patch apply/reverse PASS. No perf claims; GPU NOT RUN.

# Wave 28–32 (2026-12-30)

- **Wave31 Item 4 — `9b35b30ee80e1b070b628740a88c7dbf2e75b629`:** design-origin D2 run-config diagnostics — `app/host/server/run-config-check.mjs`, new `app/host/tests/run-config-compact-lines.test.mjs`: replaced the line-start-indentation regex in `lineOf` with a JSON token scan of top-level keys, so compact single-line configs, keys indented deeper than eight spaces, BOM and escaped key text report the exact line in the plain-language notice while nested keys never steal a top-level line; existing multi-line and broken-JSON line behavior preserved. 4/4 new offline `node --test` PASS (all 4 fail on pristine head); existing run-config suites unchanged PASS except pre-existing environment-dependent cap assertion; patch apply/reverse PASS. GPU NOT RUN; no perf claims.

- **Wave31 Item 3 — `b38a3aa984eef8b39725b5b833cbb252c1bbe55b`:** design-origin AGENTS.md 0-SSD hard invariant + `os-runtime-profile.mjs` SSOT / D2 — `app/host/server/rx7800xt/os-runtime-profile.mjs`, `app/host/server/native-control-spawn.mjs`, new `app/host/tests/spawn-forbidden-env.test.mjs`: exported frozen `forbiddenPresentEnvKeys()` from the runtime-profile SSOT and used it in `linuxRocmEnv` to strip `STRATA_DRIVE_TEMP`, `GPU_MAX_HW_QUEUES` and `HSA_OVERRIDE_GFX_VERSION` on every native engine spawn (including hand-edited run-config `env`, even with `STRATA_RX7800XT_AUTO_OPT=0`), replacing the two hardcoded deletes so run-config diagnostics and spawn sanitization cannot drift; user overrides and ROCm defaults preserved. 4/4 new offline `node --test` PASS (fail on pristine head); related suites show only pre-existing environment-dependent cap/source-regex failures; patch apply/reverse PASS. GPU NOT RUN; no perf claims.

- **Wave31 Item 2 — `8ff6d75c1c35bc313387ad83ddbc202021d95797`:** design-origin D2 + gfx1101 hard invariants — `app/host/server/run-config-check.mjs`, `app/host/src/lib/run-config-issues.ts`, new `app/host/tests/run-config-forbidden-env.test.mjs`: `validateRunConfig` now checks every hand-edited `env` entry via `validateRuntimeEnvForProfile` (hardware profile when known, universal all-OS invariants otherwise) and emits non-blocking `rx7800xt-env-invariant` warnings naming the key and plain-English reason, without duplicating existing queue/Windows-graph warnings; translated issue sentence added. 4/4 new offline `node --test` PASS (3/4 fail on pristine head); existing run-config-check tests unchanged PASS except pre-existing environment-dependent 15872-vs-15360 cap assertion; patch apply/reverse PASS. GPU NOT RUN; no perf claims.

- **Wave31 Item 1 — `e58315d6ded9a50f198e05df1e60e05032b94ed6`:** design-origin upstream v0.2.45/46 X01/X02 + D1 — `app/host/server/completion-stream.mjs`, `app/host/server/inference.mjs`, new `app/host/server/inline-thought.mjs`, new `app/host/tests/inline-thought.test.mjs`: strict completion framing (fatal UTF-8, strict SSE frames/types, confirmed terminal reason plus substantive answer or successful tool result, reader always released), leading inline `<think>` splitter with split-tag holdback and literal code preservation, and engine-vs-derived `source`/`tpsEstimated` provenance on done frames. 33/33 targeted stream tests PASS (10 previously failing tests now pass); patch apply/reverse PASS. GPU NOT RUN; no perf claims.

- **Item 3 — `3886d78364a924c48239644465a49acaa7a17a28`:** design-origin X19 (duplicate same-job operation suppression) — `app/host/server/native-control-health.mjs`, new `app/host/tests/native-cancel-dedup.test.mjs`: `createJobLifecycle.cancel(id)` caches the in-flight cancel promise per job id so concurrent Stop / destination-change / quit cancels share one `strata_install {cancel:true}` command or one graceful process stop, and a failed cancel clears the guard for retry. 3/3 new tests PASS (all 3 fail on head, verifying the bug); patch apply/reverse PASS. GPU NOT RUN; no perf claims.

- **Wave30 item 0 — `fdd78a6a2fdebdb983e2481beab086d425e18ecd`:** design doc `docs/research/MEDIA_MODELS_DESIGN_2026_12_30.md`: per-modality best + runner-up (image Qwen-Image-2512 / Z-Image-Turbo / FLUX.2 Klein; TTS Qwen3-TTS / Kokoro-82M / Pocket TTS; video Wan 2.2 / LTX-2.5 / HunyuanVideo 1.5), param/VRAM at fp16/fp8/int4, pipeline components, existing kernel reuse, generic kernel needs, 2-GPU phase-isolated split, GUI integration, phased order + measurement gates; unverified candidate numbers explicitly tagged. Patch apply/reverse PASS. GPU NOT RUN; no perf claims.

- **Wave29 Item 1 — `294f9dbf3fea1df1e73e91bc90f971d571450d3c`:** design-origin upstream v0.2.46 #12220 / D4 — `app/host/server/native-control.mjs`, `app/host/server/run-config-check.mjs`, new `app/host/tests/native-mtp-source.test.mjs`: exported `mtpSourceDir(config, native, exists)` prefers a person's existing `own_gguf_dir`, collapses repeated `<main|metal>/<tier>` conversion suffixes from `.strata` paths and resolves to the family folder so `installMtpLayer` no longer doubles the tier path on every restart; also fixed a sparse-array hole in `KNOWN_KEYS` and made `nearestKey` skip non-string candidates so an unknown settings key warns instead of crashing engine load. 13/13 targeted tests PASS (new tests fail on pristine head); patch apply/reverse PASS. GPU NOT RUN; no perf claims.

- **Item 1 — `e1f1f9f112f868a79106becd0ca4438a585b4d81`:** design-origin X22 (upstream v0.2.45 #9281, exact dedicated-prefill recalculation before auto expert-cache shortfall) — new `engine/include/strata/prefill/dedicated_prefill_recalc.hpp`, `engine/src/program/generate.cpp`, new `engine/tests/core/dedicated_prefill_recalc_test.cpp`: default-OFF `STRATA_PF_DEDICATED_RECALC=1` reprices the dedicated prefill buffers from actual owned bytes (`ceil(bytes/MiB) + 64`) before reserve-lowering, halving only auto chunks down to 256 and keeping manual chunks (Swift 8192) and any explicit reserve unchanged; only a successful candidate updates the effective chunk, later estimates and allocation. 6/6 design paths + boundary checks PASS; wiring harness `-Wall -Wextra -Werror` PASS; patch apply/reverse/whitespace PASS. GPU NOT RUN; no perf claims.
- **Wave29 Item 2 — `68a74967d43cd0b68f9440a452c5239062710726`:** design-origin P1b (live prefill progress per request) — `app/host/src/lib/live-prefill.ts`, new `app/host/tests/live-prefill-request-order.test.mjs`: `activeTurnRequestStats` scans `metrics.requests` newest-first (chronological engine order) and takes the newest valid value per field, so a stale or partial request no longer makes the status line attribute an older request's prefill speed or prompt size to the current turn; pre-turn entries remain excluded. 9/9 targeted tests PASS (2/3 new tests fail on pristine head); patch apply/reverse PASS. GPU NOT RUN; no perf claims.
- **Wave29 Item 3 — `3206c8cdd471afb88b8f524565da8e61b1a345ab`:** design-origin X19 (ordered native-state snapshots) — `app/host/src/lib/native.ts`, new `app/host/tests/native-action-generation.test.mjs`: `nativeAction` captures the host snapshot generation before the POST and only performs its optimistic job insert when the generation is unchanged, so a newer SSE/poll snapshot that arrived during the POST stays authoritative and a pre-restart job cannot be resurrected; immediate job display and forced refresh are preserved. 8/8 targeted tests PASS (new bug test fails on pristine head); patch apply/reverse PASS. GPU NOT RUN; no perf claims.
- **Wave30 item 2 — `543bdcfa869090bb4f7b114292cf705366eedf4a`:** generic model/quant-independent VAE tile planner `engine/include/strata/media/vae_tile_planner.hpp` + `engine/tests/media_vae_tile_planner_test.cpp`: feathered 2D border-discard partition with exact FP64 partition-of-unity weights, VRAM-budget tile chooser with 1536 px force-tiling rule, `4n+1` frame validation, 3D causal `CACHE_T` chunk planner. 2,317,819 offline checks PASS (C++20 and C++23, `-Wall -Wextra -Werror`); patch apply/reverse PASS. Pure library, GPU NOT RUN; no perf claims.

- **Item 2 — `39b91353d61b836b35d4a6eca69b58b7c08c9859`:** design-origin X10 (upstream v0.2.45 workspace_plan.hpp, prefill workspace placement/lifetime/overflow guard) — new `engine/include/strata/prefill/workspace_plan_guard.hpp`, `engine/src/prefill/prefill.cpp`, `engine/src/prefill/prefill_ring_alloc.inl`, new `engine/tests/core/workspace_plan_guard_test.cpp`: default-OFF `STRATA_PF_WORKSPACE_GUARD=1` adds checked count*size, 256 B alignment, 2 MiB count_only granule, add/cap overflow and estimate-vs-actual mismatch stop (stop shrinking), plus a CPU plan validator for GDN/QSA/PLE/MoE zero-length, forbidden shared owner pairs and async PLE completion-event overlap. Full unit test + wiring harness `-Wall -Wextra -Werror` (guard off/on) PASS; patch apply/reverse/whitespace PASS. GPU NOT RUN; no perf claims.
- **Wave30 item 3 — `89bc5b1f6739c69298f5bad3833b608e689e7f53`:** generic model/quant-independent streaming audio/AV chunk planner `engine/include/strata/media/audio_chunk_planner.hpp` + `engine/tests/media_audio_chunk_planner_test.cpp`: token->PCM sample chunking with deterministic flush and emit tail, causal complementary linear crossfade partition of unity, continuous-time A/V sync anchor + audio-token mapping. 18,529 offline checks PASS (C++20 and C++23, `-Wall -Wextra -Werror`); patch apply/reverse PASS. Pure library, GPU NOT RUN; no perf claims.
- **Wave30 item 4 — `99dad5916a14fc1fbc3c26e6e8b472cbc3c8cd68`:** design doc §8 followup amendment: editing-capable image primary, Japanese+voice-clone mandatory TTS, best video ceiling, primary-source verification ledger (no network: PRIMARY-UNVERIFIED tagged), in-Strata vs existing-backend comparison with recommendation to integrate sd.cpp + qwentts.cpp, optimization split. Patch apply/reverse PASS; GPU NOT RUN.
- **Wave30 item 5 — `9e3b0dc6a8791a6103273a372801b5500775a6b8`:** `app/host/server/media-integration.mjs` + `app/host/tests/media-integration.mjs`: default-OFF backend/model catalog, Japanese/voice-clone/editing verification gating, VRAM keep/shrink/unload exclusion + 0-swap guard, CLI arg/progress abstraction, single-flight job manager with injected fake runner. 8/8 offline `node --test` PASS; patch apply/reverse PASS. No binary bundled, GPU NOT RUN.
- **Wave30 item 6 — `a9a7f7f8493160169a2987c8baa57fedf66be436`:** default-OFF Media Studio GUI screen (`MediaStudio.tsx`, `MEDIA_STUDIO_VISIBLE=false`, nav/route/client wiring) and `/api/media/*` routes gated by `STRATA_MEDIA_STUDIO=1`; patch apply/reverse PASS. GPU NOT RUN; real backend runner and primary-source card verification remain.
- **Wave28 item 1 — `eb43d41fb58fbc2c989246357de030c5b2784362`:** design-origin X24 (upstream v0.2.45/46 `speculative_controller.hpp`, effective DFlash2 verification width) — new `engine/include/strata/spec/df2_effective_width.hpp`, `engine/src/program/generate.cpp`, new `engine/tests/core/df2_effective_width_test.cpp`: default-OFF `STRATA_SPEC_DINKELBACH=1` with measured width costs (`STRATA_DF2_EFFECTIVE_COSTS_MS`, falling back to `STRATA_DF2_CITRON_WINDOW_MS`) selects the linear DFlash2 width maximizing `E(T) - R*C(T)` from calibrated draft probabilities, recent committed tok/ms rate and end-to-end round cost (Swift cap 6, 12-round warm-up, warm-up graph rounds excluded, 1-GPU / 2-GPU sessions separate); uncalibrated, non-finite, out-of-range or tied states keep the baseline, and default-OFF still records rounds/rate for A/B. 43/43 C++23 checks PASS; wiring harness `-Wall -Wextra -Werror` off/on PASS; patch apply/reverse/whitespace PASS. GPU NOT RUN; no perf claims.

- **Wave32 item 1 — `b0792470116256eca63e884b01e6ab3f8b7dbc0b`:** real media backend runner `app/host/server/media-runner.mjs` + `app/host/server/media-integration.mjs` + `app/host/server/index.mjs` + `app/host/tests/media-runner.test.mjs`: `discoverBackend` (configured override / STRATA_SDCPP_BIN / STRATA_QWENTTS_BIN / common Linux dirs, plain failure diagnostics), `createRealMediaRunner` (line-buffered stdout/stderr progress streaming, output path extraction, SIGTERM->SIGKILL cancel, STRATA_DRIVE_TEMP stripped for 0 B SSD spill), `mapMediaError` (plain-language ENOENT/EACCES/OOM/model/GPU/option/exit messages); double default-OFF gate `STRATA_MEDIA_STUDIO=1` + `STRATA_MEDIA_RUNNER=real`; injected fake runner kept for tests. 13/13 offline `node --test` PASS; patch apply/reverse PASS. GPU NOT RUN; no binaries bundled; no perf claims.
- **Wave28 item 2 — `eb232a9da875f860d60a89412e0967f59af7e279`:** design-origin X05 (upstream v0.2.45 #11266, combined AMD pinned KV+expert RAM cap) — new `engine/include/strata/core/hip_ttm_budget.hpp`, `engine/tests/core/hip_ttm_budget_test.cpp`, `engine/include/strata/core/pin_budget.hpp`, `engine/src/core/layer_qsa_kv.inl`, `engine/src/core/pinned.cu`: default-OFF `STRATA_PF_COMBINED_PIN_CAP=1` sizes one shared AMD pinned ceiling `min(floor(ttm.pages_limit*4096*0.85), MemAvailable)`, accounts pinned bytes by owner (KV/Expert/Other) with atomic check+reserve, distinguishes Unavailable from Exhausted (zero remaining never means unlimited), and returns each reservation once on allocation/registration failure, free, unregister and reload; CUDA-side pinned pages enter via MemAvailable without double-counting AMD TTM owners. 46/46 C++23 checks PASS, wiring harness (off/on) `-Wall -Wextra -Werror` PASS, existing `pin_budget_test` OK with flag off/on; patch apply/reverse/whitespace PASS. GPU NOT RUN; no perf claims.

- **Wave32 item 3 — `5d3fb1ab73c8d31685f461784d8d1d259f88733e`:** `docs/research/MEDIA_MODELS_DESIGN_2026_12_30.md` replaced UNVERIFIED tags with `[VERIFIED-HF-API-2026-12-30]` primary-source notes (Muse via HF API) for Qwen/Qwen-Image-2512 (text-to-image), Qwen/Qwen-Image-Edit-2511 (image-to-image edit), Tongyi-MAI/Z-Image-Turbo (text-to-image), Qwen/Qwen3-TTS-12Hz-1.7B-Base & 0.6B-Base (voice-clone incl ja; CustomVoice/VoiceDesign also apache-2.0) and Wan-AI/Wan2.2-T2V-A14B (text-to-video), all apache-2.0; added §7.1 verified ledger, §7.2 remaining unverified ledger (sizes/topology/packs, FLUX.2 Klein, Kokoro-82M, Pocket TTS, HunyuanVideo 1.5 stay tagged), and §8.6 wave32 integration status. Doc tag conformance check + patch apply/reverse PASS. GPU NOT RUN; no perf claims.
- **Followup `20261230T154752-781bf507` applied:** stop at a clean boundary after the two in-progress design-origin items (X24, X05), no new items started, both pushed and checkpointed above, no unpushed changes; consolidated `work/implementation.patch` (1023 lines = X24 + X05) `git apply --check`, `--reverse --check`, `--whitespace=error --check` PASS on base `5d7fcc29` with all 8 files byte-matching the pushed tip. GPU NOT RUN; no perf claims.

- **Wave32 item 2 — `d9819e973029ecd056e022d0ebe1e61caad27b64`:** model/backend management `app/host/server/media-catalog.mjs` + catalog/download/fit wiring in `media-integration.mjs`, `index.mjs`, `index-routes-core.mjs`, `app/host/src/screens/MediaStudio.tsx`, updated `media-integration.test.mjs` + new `media-catalog.test.mjs`: verified HF API 2026-12-30 IDs, tasks and apache-2.0 licenses for Qwen/Qwen-Image-2512 (text-to-image), Qwen/Qwen-Image-Edit-2511 (image-to-image edit), Tongyi-MAI/Z-Image-Turbo (text-to-image), Qwen/Qwen3-TTS-12Hz-1.7B-Base & 0.6B-Base (voice-clone incl ja; CustomVoice/VoiceDesign also apache-2.0), Wan-AI/Wan2.2-T2V-A14B (text-to-video); remaining unverified entries keep tags; download-state ledger (no network downloader), disk/VRAM/RAM fit check for RX 15872 / RTX 12288 / RAM 32768 MiB, /proc/meminfo swap guard (start refused if swap > 0 B); GUI model cards, backend binary status, fit check and selection. 19/19 offline `node --test` PASS; patch apply/reverse PASS. GPU NOT RUN; sizes [ESTIMATE]; no perf claims.

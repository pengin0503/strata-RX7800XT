# Qwen4-35B-A3B Wave 7 Results (`rx7800xt-opt`, RX 7800 XT `gfx1101`)

Date: 2026-12-04  
Base Commit: `6caba78d`  
Model: `Qwen4-35B-A3B` (`UD-IQ3_S`, 40-layer trunk + `--ple-gguf` + `expert-profile-q4lite-freq.bin` + `mtp-rt-q4`)  
Mainline CLI: `--mtp mtp-rt-q4 --spec 3 --expert-cache auto --kv int8 --prefill 2048 --vram-reserve-mib 512 --max-context 32768`  
Mainline Env (`w7_base`, 11 switches):
```
STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1
STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2 STRATA_VERIFY_QDEDUP=1
STRATA_WMMA_UNSLOTH=1 STRATA_L2_PF=1
```

**Operational Note (Sampling, no code change)**:
- **Non-thinking (`temp=0.7 / top_p=0.80`)**: Enable `STRATA_SPEC_PROB=1 --coupled-draft` (measured **+18.8%** on code in Wave 6, 156.25 tok/s).
- **Thinking (`temp=1.0 / top_p=0.95`)**: Keep `STRATA_SPEC_PROB=1 --coupled-draft` **OFF** (high entropy lowers draft acceptance and causes -6.5% to -7.4% regression).

---

## Step 0 — New Mainline `w7_base` Baseline (32K, 256 tok / 16K prefill)

| Arm | `ja` Decode (tok/s) | `code` Decode (tok/s) | `16K` Prefill (tok/s) | `16K` Decode (tok/s) | Expert Slots / VRAM | ΔKLD vs Wave 6 `w6_final` (`ja` / `code`) | Top-1 |
|---|---:|---:|---:|---:|---|---:|:---:|
| **`w7_base`** | **114.19** | **136.57** | **2,661.37** | **130.36** | 7,005 / 9.85 GiB | **0.000000 / 0.000057** | **2/2** |

All numbers reproduce and slightly exceed the Wave 6 `w6_final` reference (113.46 / 135.82 / 2,579.90 tok/s) with `ΔKLD ≤ 0.000057` and 2/2 top-1 match.

---

## Step 1 — Desktop App Qwen4 Registration & Launch Script

### Registered Run Config
Created `C:\Users\pengin0053\AppData\Local\Strata\install\strata-qwen4-35b-a3b-ud-iq3_s.json` matching the CLI mainline (`w7_base`):
- **`exe`**: `K:\Strata\build-q4lite-gfx1101\strata.exe`
- **`args` / `user_args` / `args_written`**: `--pack`, `--native`, `--native-dense-gguf`, `--ple-gguf` (`Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf`), `--expert-profile` (`expert-profile-q4lite-freq.bin`), `--expert-cache auto`, `--mtp` (`mtp-rt-q4`), `--spec 3`, `--kv int8`, `--prefill 2048`, `--vram-reserve-mib 512`, `--max-context 32768`.
- **`env`**: All 11 `w7_base` `STRATA_*` switches embedded directly in the run config.
- **`lib_dirs`**: ROCm runtime DLL directories (`_rocm_sdk_devel\bin`, `_rocm_sdk_libraries\bin`).
- **`tokenizer`**: `K:\Qwen4-35B-A3B\strata-iq3s\pack-trunk40\tokenizer`.

### Launch Script & Env Inheritance Verification
- Added [`tools/launch-strata-desktop-qwen4.bat`](https://github.com/pengin0503/strata-RX7800XT/blob/1d8beae1bd2daaf66a11afeb4ff98e8cb497f9e8/tools/launch-strata-desktop-qwen4.bat) to set all 11 `w7_base` `STRATA_*` env vars and ROCm `PATH`, then launch `%LOCALAPPDATA%\Programs\Strata\strata-desktop.exe`.
- **Validation**:
  - `app/host/server/run-config-check.mjs` (`checkRunConfig`): **`ok: true, issues: []`** (0 errors, 0 warnings).
  - `app/host/server/native-user-args.mjs` (`capture`): confirmed 24 tokens preserved in `user_args` (`--ple-gguf`, `--mtp`, `--spec`, `--expert-profile` all present).
  - **Env inheritance path verified in source**:
    1. `app/host/server/control-runtime.mjs` (`sourceServerEnvironment` L82–93, `controlEnvironment` L96–109): spreads `...process.env` into child processes without stripping `STRATA_*` speed switches.
    2. `terminal/serve/server.py` (L4218–4219, L4242–4245): applies `cfg.get("env")` and prepends `cfg.get("lib_dirs")` to `PATH` before spawning `strata.exe`.

### Manual Check Items for `pen`
- Launch Strata Desktop via `tools/launch-strata-desktop-qwen4.bat`, select `qwen4-35b-a3b-ud-iq3_s`, and verify model load + interactive chat generation in the desktop UI.

---

## Step 2 — GDN Small Fusions (Final Disposition: Permanently Closed)

Code audit of `engine/src/kernels/cuda/verify_kernels.cu`, `engine/src/prefill/prefill.cpp`, and `engine/src/core/arch_defaults.cpp` established that all three items are already covered on the `w7_base` / `gfx11` mainline:

1. **conv1d + post-conv (L2 norm) fusion**: Already active via `STRATA_GDN_CONVL2=1` (`gdn_conv_l2_multi_kernel` / `gdn_conv_ab_kernel`, `gfx11` default ON) for decode/verify and `STRATA_GDN_FUSE_GFX11=1` (`gdn_conv_recurrence_fused`, Wave 2 adopted) for prefill.
2. **GDN state gather/scatter fusion**: Commit state updates are already batched across all GDN layers into single launches (`gdn_step_commit_layers_kernel`, `gdn_conv_commit_layers_kernel`) and split across 4×32-column blocks (`STRATA_GDN_SPLIT=1`, `gfx11` default ON).
3. **Multi-row gated RMSNorm**: `gdn_out_norm_kernel<Q>` (`verify_kernels.cu:582`, L1370–1372) already launches a 2D grid `dim3(h_v, n_tok - t_out_begin)` with fused Q8_1 quantization (`Q=true`).

**Verdict**: **Permanently closed** (do not carry over to future waves). Remaining micro-restructuring has negligible expected gain relative to implementation and maintenance cost.

---

## Step 3 — Long-Context Scope Measurements (128K & 256K, Measurement Only)

Measured with `w7_base` env + `--mtp mtp-rt-q4 --spec 3 --expert-cache auto --kv int8 --prefill 2048 --vram-reserve-mib 512`:

| Context | Case | Prompt Len | Load / RC | Prefill (tok/s) | Decode (tok/s) | Expert Slots | Expert VRAM | Peak RAM | Notes |
|---|---|---:|:---:|---:|---:|---:|---:|---:|---|
| 32K (ref) | `w7_base` `ja` / `code` | 38 / 33 | OK (0) | 73.80 / 63.13 | 114.19 / 136.57 | 7,005 | 9.85 GiB | ~24.0 GB | Baseline |
| **128K** | `128k_ja` | 38 | **OK (0)** | 74.41 | **101.92** | **6,153** (-852) | **8.65 GiB** | **24.50 GB** | -10.7% vs 32K `ja` |
| **128K** | `128k_code` | 33 | **OK (0)** | 65.32 | **130.26** | **6,153** (-852) | **8.65 GiB** | **24.50 GB** | -4.6% vs 32K `code` |
| **128K** | `128k_needle` | **96,137** | **OK (0)** | **1,994.97** | **104.77** | **6,153** (-852) | **8.65 GiB** | **24.50 GB** | **3/3 needles hit (100%)** |
| **256K** | `256k_load` | 33 | **OK (0)** | 66.45 | **87.40** | **4,998** (-2,007) | **7.02 GiB** | **24.46 GB** | Loads & generates cleanly with `--kv int8` |

### Needle-in-a-Haystack (96,137 tokens inside 128K context)
Three distinct facts were embedded at ~15%, ~50%, and ~85% depth of a 96,137-token archive:
- **Alpha (~15%)**: `AMBER-7419` → **HIT**
- **Beta (~50%)**: `Dr. Kenji Morimoto` → **HIT**
- **Gamma (~85%)**: `418.75 MHz` → **HIT**
- **Result**: **3/3 exact recall** (`104.77 tok/s` decode, MTP draft acceptance **84.5%**, **3.02 tok/round**, 43 rounds, 48.19 s prefill across 47 chunks).

### QSA Sparse Budget (2,048 tok) Observations
- Even at **96,137 tokens** (~47× the 2,048-token sparse budget), QSA's top-k indexer accurately retrieved all three dispersed needles (15% / 50% / 85%) with zero degradation in recall.
- Decode speed at 96K filled context (**104.77 tok/s**) remained comparable to short-prompt 128K decode (`101.92–130.26 tok/s`), confirming that the 2,048-token sparse budget keeps QSA attention cost bounded at long context.
- Prefill throughput at 96K dropped from 2,661 tok/s (16K) to **1,995 tok/s** (-25%), making QSA Phase 2 (`qsa_block_scores_topk_fused_gfx11`) a clear target for long-context prefill acceleration in the next brief.
- **256K** loaded and generated cleanly without OOM under `--kv int8` (`4,998` resident expert slots, `7.02 GiB` expert VRAM, `24.46 GB` RAM), leaving headroom for future 256K prefill/needle testing.

---

## Final Verification Suite (`w7_final`)

| Arm | `ja` Decode (tok/s) | `code` Decode (tok/s) | `16K` Prefill (tok/s) | `16K` Decode (tok/s) | ΔKLD vs `w7_base` (`ja` / `code`) | Top-1 |
|---|---:|---:|---:|---:|---:|:---:|
| `w7_base` | 114.19 | 136.57 | 2,661.37 | 130.36 | 0.000000 / 0.000000 | 2/2 |
| **`w7_final`** | **114.81** | **137.14** | **2,658.15** | **129.75** | **0.000000 / 0.002789** | **2/2** |

Engine binary is unchanged from `w7_base`; all metrics and KLD gates (`≤ 0.006`, `top1=2/2`) pass cleanly.

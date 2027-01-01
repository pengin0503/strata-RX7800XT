# Hardware-Free Track 1–4 Handoff Runbook (`agy` / Neon SSOT)

> Historical dated design / transfer record. Current project policy and task selection: AGENTS.md and docs/NEXT_ACTION.md. The old manifest/preferences below are not active rules.

- **Date:** 2026-12-10
- **Target Repo:** `pengin0503/strata-RX7800XT` (`rx7800xt-opt`)
- **Hardware Baseline:** AMD Radeon RX 7800 XT 16 GiB (`gfx1101`, 60 CUs / 30 WGPs, Wave32, L2 4 MiB, MALL 64 MiB, 624 GB/s ceiling, proven-stable **1050 mV undervolt**) + Ryzen 7 9700X (8C/16T single CCD Zen 5, `-march=znver5`) + 32 GB DDR5-5600 + Ubuntu 24.04.5 LTS / ROCm 10.2 (`amdrocm10.2-gfx1101`).
- **Model Baseline:** `Qwen4-35B-A3B-mix-s.mix` (12.44 GiB VRAM) + `Q5_1` PLE (14.31 GiB RAM) + `1207` MTP (`k8v4` 7.68 MiB/1K; Code 136.15 tok/s, JA 97.41 tok/s, 16K prefill 1,788.6 tok/s).

## Non-Negotiable Invariants & Architectural Rejections

1. **Opt-In Default OFF:** Every new kernel, sampler, drafter, guard, session, long-context, and LUT path in Lanes 1–10 is strictly **opt-in (default OFF)** so the `exact` baseline remains bit-exact (`0.000000`).
2. **Quality & Memory Gates:** All promotions require **`cumulative ΔKLD <= 0.01`** (single-change `ΔKLD <= 0.005`, Gold `<= 0.001`), Needle `3/3`, **`STRATA_HC_Q8=0`**, **`STRATA_KV_FP8=0`**, and strict **`0-SSD`** (`pswpin`/`pswpout`/`pgmajfault` delta == 0, `STRATA_DRIVE_TEMP` unset).
3. **Dual-OS 16 GiB VRAM Caps (`docs/rx7800xt_agent_manifest.json` SSOT):**
   - `ubuntu_2404_display`: Total Cap `15360 MiB` / Safe Ceiling `14848 MiB`
   - `ubuntu_2404_headless`: Total Cap `15872 MiB` / Safe Ceiling `15360 MiB`
   - `windows_11_wddm`: Total Cap `14848 MiB` / Safe Ceiling `14336 MiB`
4. **ext4 `MADV_HUGEPAGE` No-Op:** `MADV_HUGEPAGE` on ext4 file-backed `mmap` is a kernel **no-op** because Ubuntu 24.04 ships with **`CONFIG_READ_ONLY_THP_FOR_FS=n`**. Do not spend tuning cycles expecting file-backed 2 MiB THP on ext4 model weights; reserve THP for anonymous runtime buffers.
5. **Tree-Verify Rejected for GDN (Linear-Only Guard):** Tree-based speculative verification (**Tree-Verify**) is **rejected for GDN** (30-layer Gated DeltaNet recurrent state is **`61.4 MiB`** and cannot branch/rollback cheaply like pure-attention KV caches). Use linear-chain speculative verification (`SuffixV3` + MTP) only.
6. **Driver & Voltage Safety:** Never modify `/opt/rocm` (use per-process `LD_LIBRARY_PATH` / `HIPBLASLT_TENSILE_LIBPATH` overlays verified via `DT_RUNPATH`), never touch `pp_od_clk_voltage` (leave proven-stable **1050 mV** undervolt untouched), and keep Tier 1/2 `rocprofv3` runs strictly separate from Tier 0 tok/s measurements.

## Lane 1–10 Complete Deliverable Index

| Lane | Track | Exact Repo Path | Purpose | Unit-Test Command |
|---|---|---|---|---|
| Lane 1 | Track 1 | `tools/apply_track1_adversarial_hardening.py` | Idempotent anchor-verified patcher: opt-in `mix_bf16_gemm_n4_kernel` guard, Avalon `--prefill-chunk auto` OOM lower bound, `-march=znver5` + `-Wl,--enable-new-dtags` (`DT_RUNPATH`) check, and `alloc/smoke (pos=15)` ledger labeler | `python3 -m unittest tests/test_track1_adversarial_hardening.py` |
| Lane 1 | Track 1 | `tests/test_track1_adversarial_hardening.py` | Unit tests for Track 1 P0/P1 hardening patcher | `python3 -m unittest tests/test_track1_adversarial_hardening.py` |
| Lane 2 | Track 1 | `tools/TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh` | Single-shot Arms 0–4 A/B harness (`STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, 0-SSD) invoking `track1_ab_evaluator.py` | `python3 -m unittest tests/test_track1_cumulative_kld_ab.py` |
| Lane 2 | Track 1 | `tools/track1_ab_evaluator.py` | Evaluates Arms 0–4 against `cumulative ΔKLD <= 0.01` + `0-SSD` and emits compact schema v1.4.0 JSON | `python3 -m unittest tests/test_track1_cumulative_kld_ab.py` |
| Lane 2 | Track 1 | `tests/test_track1_cumulative_kld_ab.py` | Unit tests for Track 1 A/B harness and evaluator | `python3 -m unittest tests/test_track1_cumulative_kld_ab.py` |
| Lane 3 | Track 2 | `engine/src/mix/mix_composite_drafter.hpp` | Opt-in header-only `SuffixV3Drafter` + MTP linear-chain composite drafter (no Tree-Verify) | `python3 -m unittest tests/test_mix_composite_drafter.py` |
| Lane 3 | Track 2 | `tests/test_mix_composite_drafter.cpp` | C++17 unit test suite for `mix_composite_drafter.hpp` | `python3 -m unittest tests/test_mix_composite_drafter.py` |
| Lane 3 | Track 2 | `tests/test_mix_composite_drafter.py` | Python wrapper compiling and running `test_mix_composite_drafter.cpp` | `python3 -m unittest tests/test_mix_composite_drafter.py` |
| Lane 4 | Track 2 | `engine/src/mix/mix_lossless_sampler.hpp` | Opt-in header-only lossless speculative & rejection sampler preserving exact target distribution | `python3 -m unittest tests/test_mix_lossless_sampler.py` |
| Lane 4 | Track 2 | `tests/test_mix_lossless_sampler.cpp` | C++17 unit test suite for `mix_lossless_sampler.hpp` | `python3 -m unittest tests/test_mix_lossless_sampler.py` |
| Lane 4 | Track 2 | `tests/test_mix_lossless_sampler.py` | Python wrapper compiling and running `test_mix_lossless_sampler.cpp` | `python3 -m unittest tests/test_mix_lossless_sampler.py` |
| Lane 5 | Track 3 | `engine/src/mix/mix_quality_guards.hpp` | Opt-in header-only `ThinkLoopGuard` (`<think>` runaway/repetition cap) and JA quality/control-vector guards | `python3 -m unittest tests/test_mix_quality_guards.py` |
| Lane 5 | Track 3 | `tests/test_mix_quality_guards.cpp` | C++17 unit test suite for `mix_quality_guards.hpp` | `python3 -m unittest tests/test_mix_quality_guards.py` |
| Lane 5 | Track 3 | `tests/test_mix_quality_guards.py` | Python wrapper compiling and running `test_mix_quality_guards.cpp` | `python3 -m unittest tests/test_mix_quality_guards.py` |
| Lane 6 | Track 3 | `engine/src/mix/mix_serve_session.hpp` | Opt-in header-only 30-layer GDN FP32 turn-checkpoint RAM ring (`61.4 MiB/turn`, 10-turn / `614 MiB` cap) + startup slab coalescing | `python3 -m unittest tests/test_mix_serve_session.py` |
| Lane 6 | Track 3 | `tests/test_mix_serve_session.cpp` | C++17 unit test suite for `mix_serve_session.hpp` | `python3 -m unittest tests/test_mix_serve_session.py` |
| Lane 6 | Track 3 | `tests/test_mix_serve_session.py` | Python wrapper compiling and running `test_mix_serve_session.cpp` | `python3 -m unittest tests/test_mix_serve_session.py` |
| Lane 7 | Track 3 / Track 4 | `engine/src/mix/mix_longctx_yarn_leansparse.hpp` | Opt-in header-only YaRN RoPE scaling + LeanSparse long-context attention helper (FP16-safe) | `python3 -m unittest tests/test_mix_longctx_yarn_leansparse.py` |
| Lane 7 | Track 4 | `tools/bilingual_needle_512k_suite.py` | Deterministic JA/EN 256K / 512K Needle-in-a-Haystack 3/3 verification suite (Qwen4 special tokens) | `python3 -m unittest tests/test_mix_longctx_yarn_leansparse.py` |
| Lane 7 | Track 3 / Track 4 | `tests/test_mix_longctx_yarn_leansparse.cpp` | C++17 unit test suite for `mix_longctx_yarn_leansparse.hpp` | `python3 -m unittest tests/test_mix_longctx_yarn_leansparse.py` |
| Lane 7 | Track 3 / Track 4 | `tests/test_mix_longctx_yarn_leansparse.py` | Python wrapper compiling and running `test_mix_longctx_yarn_leansparse.cpp` and bilingual needle checks | `python3 -m unittest tests/test_mix_longctx_yarn_leansparse.py` |
| Lane 8 | Track 1 / Track 3 | `tools/rocpd_compact_summarizer.py` | `rocprofv3` `rocpd`/CSV compact JSON summarizer (`<= 400 tokens/run`, Top-3 kernels, L2 hit, BW vs 624 GB/s, RDNA3 AUTO zero-read trap check) | `python3 -m unittest tests/test_rocpd_and_m9_harnesses.py` |
| Lane 8 | Track 1 / Track 3 | `tools/m9_ja_lora_6axis_eval.py` | M9 6-axis 12-prompt JA LoRA A/B evaluator (`<= 250 tokens/run`, no-stacking invariant, `>= 100 tok/s` gate) | `python3 -m unittest tests/test_rocpd_and_m9_harnesses.py` |
| Lane 8 | Track 1 / Track 3 | `tests/test_rocpd_and_m9_harnesses.py` | Unit tests for `rocpd_compact_summarizer.py` and `m9_ja_lora_6axis_eval.py` | `python3 -m unittest tests/test_rocpd_and_m9_harnesses.py` |
| Lane 9 | Track 4 | `configs/gfx1101_mix1_shape_lut.template.json` | `STRATA_GFX1101_SHAPE_LUT` JSON template for 60-CU `gfx1101` post-MIX1 (`M > 5`) kernel shape tuning | `python3 -m unittest tests/test_gfx1101_shape_lut_autotuner.py` |
| Lane 9 | Track 4 | `tools/gfx1101_shape_lut_autotuner.py` | `kernel-anvil` 60-CU Shape LUT autotuner + multi-model OS VRAM budget planner (`display` / `headless` / `windows_11_wddm`) | `python3 -m unittest tests/test_gfx1101_shape_lut_autotuner.py` |
| Lane 9 | Track 4 | `tests/test_gfx1101_shape_lut_autotuner.py` | Unit tests for Shape LUT autotuner and VRAM budget planner | `python3 -m unittest tests/test_gfx1101_shape_lut_autotuner.py` |
| Lane 10 | Track 1 / Track 4 | `tools/RUN-WITH-GFX1101-COMPUTE-PROFILE.sh` | Launch-only `pp_power_profile_mode=5` (`COMPUTE`) + `amd_pstate` EPP=`performance` + `taskset -c 0-7` + `nice -n -10` wrapper with `EXIT INT TERM` auto-restore (1050 mV untouched) | `python3 -m unittest tests/test_linux_wrappers_and_agy_handoff.py` |
| Lane 10 | Track 1 / Track 4 | `tools/RUN-ROCPROFV3-GFX1101-M10-M13.sh` | Launch-only `profile_standard` (`STABLE_STD`) un-gate + `rocprofv3` M10/M13 runner piped into `rocpd_compact_summarizer.py` with `EXIT INT TERM` restore to `auto` | `python3 -m unittest tests/test_linux_wrappers_and_agy_handoff.py` |
| Lane 10 | Track 1 / Track 4 | `tools/VERIFY-ROCM102-OVERLAY-RUNPATH.sh` | Read-only `readelf -d` (`RUNPATH` vs `RPATH`), `ldd` overlay (`LD_LIBRARY_PATH` / `HIPBLASLT_TENSILE_LIBPATH`), and `HIP_VISIBLE_DEVICES=0` / `ROCR_VISIBLE_DEVICES=0` verifier | `python3 -m unittest tests/test_linux_wrappers_and_agy_handoff.py` |
| Lane 10 | Track 1–4 | `docs/agy/HARDWARE_FREE_TRACK1_4_HANDOFF_2026_12_10.md` | This SSOT handoff runbook indexing all Lanes 1–10 files, tests, invariants, and real-HW commands | `python3 -m unittest tests/test_linux_wrappers_and_agy_handoff.py` |
| Lane 10 | Track 1–4 | `tests/test_linux_wrappers_and_agy_handoff.py` | Unit tests validating `bash -n`, `--dry-run`, `trap` restore guards, and handoff doc completeness | `python3 -m unittest tests/test_linux_wrappers_and_agy_handoff.py` |

## Hardware-Free Verification (Run All Lanes)

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

## Real-HW One-Command A/B & Wiring Runbook (RX 7800 XT / Ubuntu 24.04.5 LTS / ROCm 10.2)

### 1. Apply Track 1 Hardening & Verify `DT_RUNPATH` Overlay (Read-Only `/opt/rocm`)

```bash
python3 tools/apply_track1_adversarial_hardening.py --repo-root . --dry-run
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 bash tools/VERIFY-ROCM102-OVERLAY-RUNPATH.sh --binary build-linux-q4lite-hip/strata-mix
```

### 2. Tier 0 Single-Shot Cumulative `ΔKLD <= 0.01` & Zero-Code A/B Under Launch-Only COMPUTE Profile

```bash
bash tools/RUN-WITH-GFX1101-COMPUTE-PROFILE.sh --card card1 --cores 0-7 --nice -10 -- \
  bash tools/TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh --model /mnt/k-drive/Qwen4-35B-A3B-mix-s.mix --out-dir ./artifacts/track1_ab
```

### 3. Tier 1/2 Isolated `rocprofv3` M10 (PMC) + M13 (`rocpd`) Profiling (`profile_standard` Auto-Restore)

```bash
bash tools/RUN-ROCPROFV3-GFX1101-M10-M13.sh --mode both --card card1 --out-dir ./artifacts/rocprofv3_m10_m13 -- \
  build-linux-q4lite-hip/strata-mix --model /mnt/k-drive/Qwen4-35B-A3B-mix-s.mix --n-predict 128
```

### 4. M9 Existing JA LoRA 6-Axis A/B Eval, 512K Needle Suite & Track 4 60-CU Shape LUT Sweep

```bash
python3 tools/m9_ja_lora_6axis_eval.py --help
python3 tools/bilingual_needle_512k_suite.py --help
python3 tools/gfx1101_shape_lut_autotuner.py validate --lut configs/gfx1101_mix1_shape_lut.template.json
```

### 5. Wiring Order for Opt-In C++ Headers (`engine/src/mix/`)

1. Wire `mix_lossless_sampler.hpp` and `mix_composite_drafter.hpp` behind opt-in CLI/env flags (default OFF) and verify linear-chain MTP + `SuffixV3` acceptance without touching GDN recurrence or introducing Tree-Verify.
2. Wire `mix_quality_guards.hpp` (`ThinkLoopGuard` + JA guard) and `mix_serve_session.hpp` (GDN 30-layer FP32 turn checkpoints, `614 MiB` ring cap) behind opt-in serve flags; confirm `0-SSD`.
3. Wire `mix_longctx_yarn_leansparse.hpp` behind opt-in long-context flag and gate every merge on `cumulative ΔKLD <= 0.01`, Needle `3/3`, `STRATA_HC_Q8=0`, and `STRATA_KV_FP8=0`.

## Unified Facade, Cross-Gate Ledger, CI & Adversarial Verification (Added Post-Review)

| Component | Track | Exact Repo Path | Purpose | Unit-Test Command |
|---|---|---|---|---|
| Facade | Track 1–4 | `engine/src/mix/mix_track1_4_runtime_facade.hpp` | Unified opt-in (default OFF) env parser, hard-lock enforcer (`STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `0-SSD`, no Tree-Verify, single LoRA), and multi-turn E2E orchestrator | `python3 -m unittest tests/test_mix_track1_4_runtime_facade.py` |
| Facade | Track 1–4 | `tests/test_mix_track1_4_runtime_facade.cpp` | C++17 E2E tests for `mix_track1_4_runtime_facade.hpp` | `python3 -m unittest tests/test_mix_track1_4_runtime_facade.py` |
| Facade | Track 1–4 | `tests/test_mix_track1_4_runtime_facade.py` | Python wrapper compiling with `-Werror` and running facade tests | `python3 -m unittest tests/test_mix_track1_4_runtime_facade.py` |
| Adversarial | Track 1–4 | `tests/test_adversarial_cpp_edge_cases.cpp` | NaN/Inf, division-by-zero, overflow, UTF-8, JSON DoS, and ASan/UBSan edge-case suite for all 5 C++17 headers | `python3 -m unittest tests/test_adversarial_cpp_edge_cases.py` |
| Adversarial | Track 1–4 | `tests/test_adversarial_cpp_edge_cases.py` | Compiles and runs `test_adversarial_cpp_edge_cases.cpp` under `-O2 -Werror` and `-fsanitize=address,undefined` | `python3 -m unittest tests/test_adversarial_cpp_edge_cases.py` |
| Adversarial | Track 1–4 | `tests/test_adversarial_tools_and_docs.py` | Verifies all documented CLI commands, JSON index paths, Bash injection/trap safety, and Python tool edge cases | `python3 -m unittest tests/test_adversarial_tools_and_docs.py` |
| Ledger | Track 1–4 | `tools/benchmark_record_ledger.py` | Benchmark Record Schema v1.4.0 JSONL ledger, SHA-256 dedup, cross-gate auditor, power math (`31.0 JPY/kWh`), Markdown table renderer | `python3 -m unittest tests/test_benchmark_record_ledger.py` |
| Ledger | Track 1–4 | `tests/test_benchmark_record_ledger.py` | Unit tests for `benchmark_record_ledger.py` | `python3 -m unittest tests/test_benchmark_record_ledger.py` |
| CI | Track 1–4 | `.github/workflows/hardware-free-tests.yml` | GitHub Actions hardware-free CI workflow (`bash -n`, `unittest`, ASan/UBSan C++17, LUT validation, ledger/needle smoke) | `python3 -c "import yaml; yaml.safe_load(open('.github/workflows/hardware-free-tests.yml'))"` |

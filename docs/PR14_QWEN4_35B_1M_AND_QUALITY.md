# PR #14: Qwen4-35B-A3B 1M Context, 0-SSD PLE-CP2, SAM Cascade & Training-Free Quality Boost

<!-- docs-status: historical -->
> **履歴 / Historical reference.** PR #14 の当時の測定・検討範囲。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

Target hardware: Single stock-clocked **AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM, Safe HIP Cap `14848 MiB` = `14.50 GiB`)** + **Ryzen 7 9700X (Zen 5 AVX-512, iGPU display)** + **32 GB DDR5-5600** on Windows 11 (ROCm / TheRock 10.2).

All new engine switches are **opt-in (default OFF)**, `ink_*` is untouched, and `GPU_MAX_HW_QUEUES` is explicitly unset.

## Included Packages (A–E)

| Package | Files | Purpose & Verified Result |
| --- | --- | --- |
| **A: RoPE 1M + SAM Cascade** | `patches/pr14_pkg_a_rope_1m_and_sam.patch`, `engine/tests/pr14_pkg_a_test.cpp` | Native `orig_ctx=1,048,576` for Qwen4 `q4_lite`; opt-in `STRATA_NATIVE_ROPE_AUTO=1` (`-256 MiB` VRAM, `ΔKLD=0`); wires `STRATA_SAM_CASCADE=1` & `STRATA_ADAPTIVE_SPEC_LEN=1`. |
| **B: PLE 2-bit CP2 (0-SSD RAM)** | `tools/convert_ple_to_cp2.py`, `patches/pr14_pkg_b_ple_cp2_reader.patch`, `engine/tests/ple_cp2_roundtrip_test.cpp` | Converts `PLE-Q4` GGUF (~`10.73 GiB`) to `.ple2` (`~4.92–5.07 GiB`, `-52.8%`); opt-in `STRATA_PLE_CP2_PATH` loads into non-pinned RAM with `0 B` SSD reads (`mean_cos=0.942`, 64/64 rows bit-exact vs C++). |
| **C: 1M Context Indexer & Budget** | `engine/include/strata/kernels/qsa_indexer_int8.hpp`, `engine/include/strata/core/kv_1m_budget_planner.hpp`, `engine/tests/pr14_1m_indexer_and_budget_test.cpp` | Compresses QSA `idx_pooled` at 1M from `1,280 MiB` FP32 to `325 MiB` INT8+FP16 (`-955 MiB`) with Two-Pass Exact Top-K (`100%` parity, `ΔKLD=0`); models WDDM non-pinned host KV + Octave K3V4 (`4.844 GiB` @ 1M). |
| **D: GDN Decay Scaling + Best-of-N** | `patches/pr14_pkg_d_gdn_decay_scale.patch`, `tools/tts_best_of_n.py` | Opt-in `STRATA_GDN_DECAY_SCALE` (`1.0` default = bit-exact; `1.5–2.0` reduces redundant thinking tokens per *Forget Faster, Think Shorter*); Majority Vote / Logprob / Python Execution-Verified Best-of-N client for `strata serve`. |
| **E1: TT-RSI & Control Vector** | `tools/tts_ttrsi.py`, `tools/build_reasoning_control_vector.py` | Test-Time Recursive Self-Improvement (multi-draft -> critique -> recursive synthesis + Python verifier + convergence guard); GGUF v3 control vector builder (`--control-vector-scaled` compatible) with JA/EN overthinking-suppression pairs. |
| **E2: TurboQuant 3.5-bit + Win11 Presets** | `engine/include/strata/kernels/turboquant_kv.hpp`, `engine/tests/pr14_turboquant_test.cpp`, `tools/LAUNCH-QWEN4-35B-PRESETS-WIN11.ps1` | Header-only 3.5-bit PolarQuant/RWHT + 1-bit QJL KV prototype (`4.492 GiB` @ 1M 10-layer QSA, `r=0.9896`, `+0.028%` rel bias); 4 one-click Windows 11 presets (`ud-iq4xs-0ssd`, `strata-balanced-0ssd`, `1m-context-safe`, `max-quality-server`). |

## Quickstart on Windows 11 (Stacked on PR #12)

1. Apply PR #14 patches on top of a PR #12-applied tree:
   ```powershell
   .\tools\APPLY-PR14-WIN11.ps1 -CheckOnly
   .\tools\APPLY-PR14-WIN11.ps1
   ```
2. Convert your PLE-Q4 GGUF to 2-bit CP2 (frees ~5.8 GiB DDR5 RAM for 0-SSD `UD-IQ4_XS` or `.strata Balanced`):
   ```powershell
   python tools\convert_ple_to_cp2.py --self-test
   python tools\convert_ple_to_cp2.py path\to\ple-q4.gguf -o path\to\ple-cp2.ple2
   ```
3. Preview or launch a preset (`GPU_MAX_HW_QUEUES` is automatically unset):
   ```powershell
   .\tools\LAUNCH-QWEN4-35B-PRESETS-WIN11.ps1 -Preset ud-iq4xs-0ssd -DryRun
   .\tools\LAUNCH-QWEN4-35B-PRESETS-WIN11.ps1 -Preset 1m-context-safe -DryRun
   ```
4. Run Test-Time Compute quality boost against `strata serve`:
   ```powershell
   python tools\tts_best_of_n.py --self-test
   python tools\tts_ttrsi.py --self-test
   python tools\build_reasoning_control_vector.py --self-test
   ```

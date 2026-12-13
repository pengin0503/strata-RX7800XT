# `terminal/strata_control/`・`engine/src/quant/`・`engine/src/platform/` 補完マップ

- **最終更新**: `2026-12-10`
- **用途**: `docs/RX7800XT_CODE_AND_TOOLS_MAP.md` を補完し、残る中核ディレクトリ（計 118 ファイル）を `agy`（Neon）向けに一発仕分けする。

---

## 1. `terminal/strata_control/`（96 ファイル）

### 1.1 現役 RX 7800 XT Ubuntu コア（改修・参照の主対象）
- **自動チューニング / VRAM フィット**: `autotune.py`（59 KB）, `calibration.py`（39 KB）, `calibration_jobs.py`, `gpu_fit.py`（37 KB）, `vram_fit.py`（26 KB）, `hipblaslt_tuning.py`（17 KB）, `tune_api.py`, `tune_apply.py`, `tune_engine.py`, `tune_history.py`, `tune_knobs.py`, `tune_machine.py`, `tune_report.py`, `tune_session.py`, `tuning.py`（43 KB）
- **ランタイム / モデル / 投機制御**: `runtime.py`（95 KB）, `engine_component.py`（75 KB）, `models.py`（67 KB）, `drafting.py`（130 KB）, `drafting_fetch.py`, `local_engine.py`, `presets.py`, `profiles.py`, `speed_switches.py`, `shape_engine.py`, `split_engine.py`, `benchmarking.py`
- **Linux OS 資源管理**: `cgroup_memory.py`（6.8 KB）, `posix_owner.py`, `doctor.py`, `sysinfo.py`, `procs.py`

### 1.2 大容量ファイル目安（必要箇所のみ部分検索推奨）
- `updater.py`（135 KB — アプリ自動更新）、`drafting.py`（130 KB）、`runtime.py`（95 KB）、`engine_component.py`（75 KB）、`models.py`（67 KB）、`autotune.py`（59 KB）

### 1.3 上流専用 / 他 OS / 他ベンダー（RX 7800 XT 単 GPU Ubuntu では通常対象外）
- **Windows / macOS / Intel / Multi-GPU / APU**: `winproc.py`, `mac_fit.py`, `intel_app.py`, `intel_spec.py`, `amd_four_card.py`, `uma_pool.py`
- **非対象モデル専用**: `hy4_family.py`, `hy4_fit.py`, `hy4_flash.py`, `inkling_family.py`, `inkling_fit.py`, `inkling_probe.py`, `inkling_probe_prompts.py`, `q36_types.py`

---

## 2. `engine/src/quant/`（17 ファイル）

- **現役参照（Track 2 量子化監査 / 復号整合）**: `dequant.cpp`（24 KB）, `sk_codecs.cpp`（47 KB）, `sk_dispatch.cpp`, `sk_tiers.hpp`, `dispatch.cpp`, `dot_generic.cpp`（37 KB）, `types.cpp`, `selfcheck.cpp`, `isa.cpp`, `x86/`
- **非対象**: `arm/`（ARM NEON 専用）

---

## 3. `engine/src/platform/`（5 ファイル）

- **現役 Linux 対象**: `memory.cpp`（15 KB）, `direct_file.cpp`（14 KB）, `io_priority.cpp`（2 KB）, `memory_test.cpp`
- **Win11 専用**: `win11_wddm_fixed_arena.hpp`（30 KB）

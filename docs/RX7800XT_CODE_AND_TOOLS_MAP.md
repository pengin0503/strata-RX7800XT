# `strata-RX7800XT` コード・スクリプト・テスト・CI 統合マップ（SSOT）

- **最終更新**: `2026-12-10`
- **対象環境**: AMD Radeon RX 7800 XT（`gfx1101`, 16 GiB VRAM）+ Ryzen 7 9700X + **Ubuntu 24.04.5 LTS + apt ROCm 10.2**
- **方針**: 既存の履歴・実験ファイルは**一切削除せず保持**し、強い禁止ルールでモデルを縛る代わりに、**「どこに何があるか」「どれが正本か」「どれが大きいファイルか」**を一覧化することで、賢いエージェントが必要なファイルだけ自律的に選べるようにする。
- **姉妹ドキュメント**: ドキュメント分類は `docs/RX7800XT_MASTER_INDEX.md` を参照。

---

## 0. 大容量ファイル目安（トークン節約ヒント・必要時は局所参照 OK）

以下はサイズが大きいため、通常は必要な関数・キーだけ部分検索（grep / 行指定）すると効率的です（調査・修正上必要な場合は自由に参照してください）：

| ファイル | サイズ | 役割・参照のコツ |
| --- | --- | --- |
| `terminal/setup.py` | **800 KB** | 上流ビルド定義。パッケージ設定の確認時のみ該当セクションを参照 |
| `terminal/serve/server.py` | **659 KB** | `--serve` サーバ本体（`import random` 修正・`mix-s` 接続対象）。関数名検索で該当箇所へ直行推奨 |
| `engine/src/prefill/prefill.cpp` | **651 KB** | Prefill 制御本体（Phase C Track 1 対象）。chunk 制御・dispatch 関数を局所参照 |
| `terminal/serve/test_server.py` | **448 KB** | サーバ統合テスト本体 |
| `engine/src/core/expert_source.cpp` | **401 KB** | MoE エキスパート供給・キャッシュ制御 |
| `engine/src/core/verify.cpp` | **386 KB** | 投機復号（MTP / DFlash2 / suffix）検証ループ本体 |
| `engine/src/prefill/moe_fused_iq.cu` | **258 KB** | MoE 融合量子化カーネル（Phase C Track 4 参照先） |
| `engine/src/prefill/kernels.cu` | **229 KB** | Prefill 補助カーネル群 |
| `docs/DETAILS.md` | **207 KB** | 上流の包括仕様書 |
| `terminal/serve/frontend.py` | **182 KB** | Web UI 配信・フロントエンド連携 |
| `engine/src/core/mtp.cpp` | **160 KB** | MTP ドラフタ本体 |
| `patches/rx7800xt_breakthrough_phase_*.patch`（計 4 本） | **157 KB** | 過去フェーズの履歴パッチ群（アーカイブ） |
| `app/host/src/lib/store.ts` | **150 KB** | Desktop アプリ状態管理本体（Rx7800Xt 設定同期先） |
| `tools/cuda_spill_baseline.json` | **108 KB** | NVIDIA CUDA 専用スピル基準値 |
| `PROGRESS.md` | **55 KB** | 累積作業ログ（最新状況は末尾エントリを参照） |
| `configs/rx7800xt_universal_presets.json` | **48 KB** | プリセット定義 JSON（対象モデルキーを局所参照） |

---

## 1. ディレクトリ別ステータス早見表（リポジトリ全体）

| パス | 区分 | RX 7800 XT Ubuntu での位置づけ |
| --- | --- | --- |
| `engine/src/mix/`, `kernels/`, `q4lite/`, `split/`, `inkling2/` | **保護カーネルパス** | 実測検証済みコアおよび不変ガード対象（事前合意なく改変しない） |
| `engine/src/prefill/`, `core/`, `spec/` | **現役 Phase C コア** | 下記 §2 に主要ファイル地図を整理 |
| `engine/src/plan/`, `quant/`, `ngram/`, `program/`, `platform/`, `artifact/` | **現役共通基盤** | 計画・量子化・プラットフォーム抽象化 |
| `engine/src/ling32/`, `image/`, `qwen35/`, `tp/` | **上流専用 / 非対象** | マルチ GPU（`tp/`）・画像生成・旧モデル専用 |
| `terminal/serve/`, `strata_cli/`, `strata_control/`, `bench/` | **現役 CLI / Serve 層** | `--serve`・ベンチ・制御レイヤ（下記 §3） |
| `terminal/setup.py`, `requirements-nvfp4-local.txt`, `crates/`, `ref/` | **上流ビルド / 非対象** | NVFP4（NVIDIA 専用）や上流パッケージ構成 |
| `app/host/src/` | **現役 Desktop UI 層** | Ubuntu Tauri デスクトップアプリ本体（下記 §4） |
| `tools/`（約 175 本） | **混在（下記 §5）** | 現役 Ubuntu コア約 25 本＋重複旧版・Win11・実験・上流ツール |
| `tests/`（約 100 本） | **混在（下記 §6）** | 現役ハードウェア非依存 CI + Desktop `.test.mjs`、実験 `test_hip_proto_*` 16 本 |
| `.github/workflows/`（14 本） | **CI 定義（下記 §7）** | 現役 4 本（`rx7800xt-invariants.yml` 等）＋上流専用 10 本 |
| `.agents/rules/`, `.agents/skills/` | **エージェント規約・スキル（下記 §8）** | 現役ルール 2 本＋Ubuntu スキル 13 本、Win11 専用 2 本 |
| `bench-results/`（19 dir + 21 `run_*.py`） | **実測履歴アーカイブ** | Step 1–4 / Wave 16–25 の過去実測データと再現スクリプト |
| `patches/`（4 `.patch` + `wave_aa/ow/y/z/`） | **履歴アーカイブ** | 過去の突破パッチ群（履歴保持） |
| ルート直下の旧レポート 2 本・Win11 バッチ 2 本 | **履歴 / Win11 専用** | `agy_rx7800xt_wave15_followup_report.md`, `agy_wave10_to_wave15_bench_report.md`（履歴）、`START-HERE.bat`, `UPDATE.bat`（Win11） |

---

## 2. Phase C エンジン層（`engine/src/prefill/`, `core/`, `spec/`）主要ファイル地図

| 領域 | 現役ターゲットファイル | 上流 / NVIDIA / Multi-GPU 系（通常対象外） |
| --- | --- | --- |
| **Prefill / WMMA / GEMM**（Track 1） | `prefill/prefill.cpp`, `wmma_gemm.cu` / `.h`, `gemm.cu`, `kernels.cu`, `prefill_env_config.hpp`, `hipblaslt_tuning.hpp`, `rocblas_tuning.hpp` | `dense_fp4_tc.cu`, `gemm_mxfp8.cuh` |
| **GDN 融合 / Chunk**（Track 3） | `prefill/gdn_chunk.cu`, `gdn_tc.cuh`, `gdn_wmma12.inc`, `gdn_harness.cu`, `gdn_rec_parity.cu` | — |
| **MoE 融合 / Tiling**（Track 4） | `prefill/moe_fused.cu`, `moe_fused_iq.cu`, `moe_f16_common.cuh`, `moe_f16_kq.cu`, `moe_p1a.cu`, `moe_helpers.cu`, `mmq_resident_sort.hpp`, `core/expert_cache.cpp`, `core/expert_source.cpp` | `moe_fp4_tc.cu`, `moe_fp8_mxf_tc.cu`, `moe_fused_iq_q36.cu`, `core/peer_experts.cpp`, `core/remote_experts.cpp`, `core/remote_expert_opt.cu` |
| **Decode / Graph / 既定値**（Track 5, 8） | `core/arch_defaults.cpp`, `core/alesha_v3_loop.cpp`, `core/layer.cpp`, `core/session.cpp`, `core/graph.cpp`, `core/device.cu`, `core/pinned.cu`, `core/vmm.cpp`, `core/weights.cpp` | `core/nv_defaults.cpp`, `core/sm75_series_test.cpp`, `core/pinned_shared_win_test.cpp` |
| **投機復号（MTP / DFlash2 / Suffix）**（Track 6） | `core/mtp.cpp`, `core/dflash2.cpp`, `core/verify.cpp`, `spec/draft_policy.cpp`, `spec/suffix_drafter.cpp`, `spec/controller.cpp`, `spec/draft_source.cpp` | — |

---

## 3. `terminal/serve/` の主要ファイル分類

- **現役ターゲット（RX 7800 XT `--serve` / 思考制御 / 監視）**: `server.py`（`import random` 修正対象）, `thinking_budget_v2.py`, `entropy_spec_coscheduler.py`, `oomd_pacer.py`, `runconfig.py`, `telemetry.py`, `frontend.py`, `responses.py`, `structured.py`, `mcp.py`（＋PR #25 の `mix_serve_adapter.py`）
- **上流モデル・他 OS 専用（通常対象外）**: `hy4_*`, `inkling_*`, `winjob.py`, `test_apple_sensors.py`, `test_telemetry_intel.py`, `test_intel_serve_sampling_keys.py`, `test_winjob*.py`

---

## 4. `app/host/src/`（Ubuntu Desktop UI）の主要ファイル

- **RX 7800 XT 専用コンポーネント**: `components/rx7800xt/Rx7800XtContextRing.tsx`, `Rx7800XtDrawer.tsx`, `Rx7800XtHeaderPill.tsx`（＋PR #25 で追加：`Rx7800XtMixDesktopBar.tsx`, `Rx7800XtThinkingPanel.tsx`）
- **RX 7800 XT ロジック・状態同期**: `lib/zeroConfigAutoTuner.mjs`（＋PR #25 で追加：`lib/mixServeDesktopBridge.mjs`）, `lib/store.ts`, `lib/native-fit.ts`, `lib/native-tune.ts`, `lib/native.ts`

---

## 5. `tools/`（約 175 ファイル）の仕分けと「正本」ガイド

### 5.1 現役 Ubuntu RX 7800 XT コア（日常的に使う最小セット）

| 用途 | 正本ファイル |
| --- | --- |
| **環境構築・診断** | `SETUP-UBUNTU2404-ROCM102-RX7800XT.sh`, `SETUP-LINUX-ZERO-SSD-SYSCTL.sh`, `ROCM-ENV-DOCTOR-LINUX.sh`, `CHECK-TELEMETRY-DEPS-LINUX.sh`, `DETECT-GFX1101-HEADLESS-LINUX.sh`, `MOUNT-WIN-K-MODELS-RO-LINUX.sh`, `AGY-LINUX-ONECLICK-BOOTSTRAP.sh` |
| **ビルド・起動** | `BUILD-STRATA-LINUX-ROCM102.sh`, `BUILD-TAURI-DESKTOP-LINUX.sh`, `LAUNCH-TAURI-DESKTOP-LINUX.sh`, `SERVE-RX7800XT-LINUX.sh` |
| **実測・A/B・ゲート** | `BENCH-XESTRATA-MIX-S-AB.sh`, `BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh`, `LINUX-LONGCTX-NEEDLE-BENCH.sh`, `ZERO-SPILL-AUDIT-LINUX.sh`, `ROCM-HIPGRAPH-AB-LINUX.sh`, `TUNE-HIPBLASLT-SAFE-LINUX.sh` |
| **ハードウェア非依存 CI・監査** | `ci_hardware_free_all.py`, `agy_bottleneck_hunter.py`, `agy_dead_end_checker.py`, `agy_kld_regression_guard.py`, `audit_rdna3_roofline.py`, `sync_lgplv3_licenses.py`, `rocm_verify_window_profiler.py`, `rocm_power_thermal_cost.py`, `strata_zero_config_autotuner.py`, `think_budget_sweep.py` |

### 5.2 重複・機能被りスクリプトの「正本 vs 旧版」使い分け（履歴保持）

| 機能領域 | 正本（まずこちらを使う） | 併存している旧版・別系統（履歴保持） | 使い分け理由 |
| --- | --- | --- | --- |
| **Linux Desktop 起動** | `tools/LAUNCH-TAURI-DESKTOP-LINUX.sh`（1.6 KB） | `tools/LAUNCH-STRATA-DESKTOP-LINUX.sh`（22 KB） | Tauri 本番ランチャーを正本に統一。22 KB 版は旧多機能ラッパーとして履歴保持 |
| **hipBLASLt チューニング** | `tools/TUNE-HIPBLASLT-SAFE-LINUX.sh`（1.9 KB） | `tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh`（29 KB） | 安全キャップ付き軽量版を正本とし、29 KB 版は詳細ベンチ参照時のみ使用 |
| **VRAM / Dual-OS プロファイル計算** | `tools/strata_zero_config_autotuner.py`（および `rx7800xt_dual_os_profile.py`） | `rx7800xt_dual_os_ab.py`, `rx7800xt_dual_os_vram_packer.py`, `rx7800xt_first_boot_ab.py`, `rx7800xt_os_profile_generator.py`, `universal_rx7800xt_packer.py`, `vram_planner_rx7800xt.py`, `vram_ram_packer_512k.py`（計 7 本） | 計算ロジックが分散しているため、新規参照・改修は `strata_zero_config_autotuner.py` を単一正本にする |

### 5.3 Win11 専用・実験履歴・上流メンテナンス
- **Win11 専用（20+ 本）**: `AGY-BENCH-PR12-PR18-WIN11.ps1`, `APPLY-PHASE-BC-PATCH-WIN11.ps1`, `BENCH-*-WIN11.ps1`, `BUILD-TAURI-DESKTOP-WIN11.ps1`, `LAUNCH-QWEN4-*.ps1`, `RUN-PR11-THINK-PRESETS-WIN11.ps1`, `RUN-THINK-BUDGET-SWEEP-WIN11.ps1`, `strata_win11_os_tune.ps1`, `zero_spill_audit.ps1`, `ci_phase0_invariants.ps1`, `BENCH.bat`, `BUILD-CUSTOM-APP.bat`, `win11_hwinfo_telemetry.py`
- **実験・非 `mix-s`・履歴プロトタイプ**: `APPLY-WAVE-AA/OW/Z-PATCHES.sh`, `plamo3_translation_proxy.py`, `strata_gemma4_profile.py`, `qwen4_27b_day0_setup.py`, `frontier_200b_benchmark_gate.py`, `rlm_10m_context_runner.py`, `wudi_harc_moe_merge.py`, `ddr5_moe_prefetch_sim.py`, `ple_moe_bus_coprefetch.py`, `deepconf_v1_infer.py`, `tts_best_of_n.py`, `tts_ttrsi.py`, `shinkaevolve_gfx1101_eval.py`
- **上流メンテナンス専用**: `check`, `check_cuda_spills.py`, `cuda_spill_baseline.json`, `check_no_ggml.py`, `check_no_mmq.py`, `check_vendored.py`, `check_isa_guard.py`, `check_links.py`, `capability_table.py`, `release_manifest.py`, `settings_register.py`, `hy4/`, `hy4_flash/`, `kvq-*`, `nix/`, `docker/`, `packaging/`, `squant/`

---

## 6. `tests/`（約 100 ファイル）の分類

| 区分 | 対象ファイル | 位置づけ |
| --- | --- | --- |
| **現役ハードウェア非依存 CI テスト** | `test_ci_hardware_free_all.py`, `test_rx7800xt_repo_invariants.py`, `test_lgplv3_notice_and_sync.py`, `test_agy_dead_end_checker.py`, `test_agy_kld_regression_guard.py`, `test_audit_rdna3_roofline.py`, `test_strata_zero_config_autotuner.py`, `test_thinking_budget_v2.py`, `test_core_thinking_budget_v2_wiring.py`（＋PR #25 の `test_mix_serve_adapter.py`, `test_phase_c_wave8_11_gates.py`, `test_mix_serve_desktop_parity.py`） | PR マージ前に常時パス対象 |
| **現役 Desktop UI テスト（23 本）** | `rx7800xt-*.test.mjs`, `store-raf-flush.test.mjs` | Ubuntu Desktop UI 変更時に実行 |
| **Win11 専用テスト（1 本）** | `wddm_vram_supervisor_test.mjs` | Windows WDDM 専用 |
| **実験 HIP プロトタイプ仕様テスト（16 本）** | `test_hip_proto_*.py`（16 ファイル） | 過去のカーネル試作・失敗知見の記録（履歴保持） |

---

## 7. `.github/workflows/`（14 本）の分類

| 区分 | ワークフロー | 用途 |
| --- | --- | --- |
| **RX 7800 XT 現役 CI** | `rx7800xt-invariants.yml`, `title-area.yml`, `check.yml`, `scripts-test.yml` | PR ごとの不変条件・Tier S/A/B・タイトルチェック |
| **上流専用 / 非対象 CI** | `intel-runner.yml`（25 KB, Intel SYCL）, `metal-build.yml`（macOS）, `docker-images.yml`, `backends.yml`, `intake.yml`, `reopen.yml`, `snapshot.yml`, `docs.yml`, `terminal-minimal-server.yml`, `terminal-portable-monitor.yml` | 上流リポジトリのマルチプラットフォーム運用用 |

---

## 8. `.agents/`（ルール・スキル）の整理

| パス | 区分 | 位置づけ |
| --- | --- | --- |
| `.agents/rules/dual-os-invariants.md`, `.agents/rules/gfx1101-kernels.md` | **現役必須ルール** | 0-SSD・Dual-OS VRAM 分離・保護カーネルパス |
| `.agents/skills/linux-*`, `dead-end-audit`, `log-result`, `rx7800xt-real-hw-autofix`, `session-resume`, `zero-config-autotune`（計 13 スキル） | **現役 Ubuntu スキル** | Ubuntu 24.04 + ROCm 10.2 作業時に使用 |
| `.agents/skills/win11-bench`, `.agents/skills/win11-build`（計 2 スキル） | **Win11 専用** | Windows 11 切替時のみ使用 |

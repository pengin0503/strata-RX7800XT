# Google Antigravity (`agy`) Linux Cold-Start Playbook (JP / EN)

**Date**: `2026-12-09`
**Target**: `pengin0503/Strata` — RX 7800 XT (`gfx1101`) on Ubuntu 24.04.5 LTS + apt ROCm 10.2
**Preferred Ubuntu Profile**: Ryzen 7 9700X iGPU Display + **Headless RX 7800 XT (`15872 MiB` / `15.50 GiB`)**
**Active Stacked PR**: PR #24 (`docs/reorganize-rx7800xt-blueprint` → `rx7800xt-opt`, `RX 7800 XT Hardware-Free Invariants CI` 100% PASS)

## 1. なぜ過去のチャット履歴がゼロでも問題ないのか / Why 100% Repo-Backed Zero History Works

Windows 11 から Ubuntu 24.04.5 LTS へ移行した直後は、Google Antigravity (`agy`) の過去チャット履歴が空になっています。**100% Repo-Backed Zero-History** 運用を採用しているため、チャット履歴や Windows 側キャッシュの引き継ぎは一切不要です。すべての設計判断・禁止事項・実測値・最適化手順は、Git リポジトリ自体に永続化されています。

All critical context, hardware invariants, verified Win11 benchmarks, and Linux Day-1 priorities live directly in Git as the single source of truth:

1. **[`AGENTS.md`](../AGENTS.md)** — `agy` が最初に読むリポジトリ全体の憲法（`gfx1101` 専用ルール、`0-SSD` 不変条件、9700X iGPU ヘッドレス `15872 MiB` 目標、OS 別 VRAM 上限の厳密分離）。
2. **`.agents/rules/`** — 自動適用されるガードレール（WDDM `14848 MiB` と Linux KFD `15872 MiB` / `15360 MiB` の混同禁止、NTFS 読み取り専用マウント、`tools/check_links.py` 検証など）。
3. **`.agents/skills/`** — `/linux-igpu-headless`、`/linux-build`、`/linux-bench`、`/linux-profile`、`/dead-end-audit`、`/log-result` などの標準手順スキル。
4. **クイックリファレンス（Day-1 ワンクリック＆ヘッドレス手順）**:
   - **`tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh`** — 初回起動時に 9700X iGPU ヘッドレス検知・ROCm 10.2 (`Agent 2 = gfx1101`) 確認・`/mnt/win-k-models` 読み取り専用マウント・`agy_context_pack.py` を一括実行するワンクリックブートストラップ。
   - **[`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md)** — Ryzen 7 9700X iGPU へディスプレイ配線を移し、RX 7800 XT をヘッドレス `15872 MiB`（`15.50 GiB`）で専用計算化する完全ガイド。
   - **新規ヘルパーツール群**: `tools/DETECT-GFX1101-HEADLESS-LINUX.sh`（ヘッドレス判定）、`tools/agy_dead_end_checker.py`（デッドエンド自動監査）、`tools/agy_session_logger.py`（台帳・`PROGRESS.md` 記録）、`tools/ROCM-HIPGRAPH-AB-LINUX.sh`（HIP Graph A/B）、`tools/rocm_verify_window_profiler.py`（`rocprofv3` 40 層内訳計測）。
5. **[`NEXT_ACTION.md`](NEXT_ACTION.md) & [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md)** — Win11 (`2026-12-07`) の確定記録と Ubuntu Day-1 優先キューの正本。

> **基本原則 / Golden Rule**: チャット履歴ではなく **Git リポジトリ（コード＋Docs＋Ledger）** を唯一の正本（Single Source of Truth）として扱います。

## 2. Linux 新規チャット用コピペプロンプト 5 選 / 5 Ready-to-Paste Japanese Prompts

Ubuntu 上の `agy` で新しいチャットを開いたら、目的に応じて以下をそのまま貼り付けてください（すべて **100% Repo-Backed Zero-History**・**9700X iGPU ヘッドレス `15872 MiB`** 前提です）。

### Prompt 1: 初回コールドスタート（9700X iGPU ヘッドレス `15872 MiB` ＋ ワンクリック起動）
```text
Ubuntu 24.04.5 LTS + apt ROCm 10.2 環境での初回コールドスタートです（100% repo-backed zero-history 前提・Windows 履歴の引き継ぎなし）。
ターゲットは Ryzen 7 9700X iGPU 表示 ＋ ヘッドレス RX 7800 XT（`STRATA_HIP_SAFE_CAP_MIB=15872` / `15.50 GiB`）です。
`docs/NEXT_ACTION.md` の Priority 1 に従い、以下を実行して現状を報告してください。

1. `AGENTS.md`、`.agents/rules/`、`.agents/skills/`、`docs/NEXT_ACTION.md`、`docs/RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md` を読む（または `/session-resume` ＋ `/linux-igpu-headless` を実行）
2. `bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh` を実行し、`tools/DETECT-GFX1101-HEADLESS-LINUX.sh` で 9700X iGPU ヘッドレス状態（`15872 MiB`）と `rocminfo`（`Agent 2 = gfx1101`）、`/mnt/win-k-models` の読み取り専用マウント状態を確認する
3. `python3 tools/agy_context_pack.py --compact` を実行して最新コンテキストを取得する
4. 現在のブランチ（PR #24: `docs/reorganize-rx7800xt-blueprint`）、`0-SSD` 不変条件、`15872 MiB` 適用可否を確認したうえで、Priority 2 に進む準備が整っているか簡潔に報告してください。
```

### Prompt 2: Linux ビルド＆初回ヘッドレスベースライン計測（vs Win11 A/B）
```text
`docs/NEXT_ACTION.md` の Priority 2（First-Boot Linux Headless Baseline vs Win11 A/B）を実行してください（100% repo-backed zero-history 前提）。

条件:
- OS プロファイル: Ubuntu 24.04.5 LTS + apt ROCm 10.2（9700X iGPU 表示・RX 7800 XT ヘッドレス）
- `STRATA_HIP_SAFE_CAP_MIB=15872`（15.50 GiB。※もし dGPU 表示のままなら `15360` にフォールバックし理由を明記）
- `STRATA_HIP_GRAPH=0`（まずは Win11 と同条件のベースライン）
- `0-SSD` 不変条件を厳守（ディスクスワップ／SSD スピル厳禁）
- モデル参照先: `/mnt/win-k-models`（read-only NTFS マウント）

作業内容:
1. `/linux-build` に従い Linux 向け ROCm 10.2 (`gfx1101`) ビルドを確認・実行する
2. `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh` と `tools/rx7800xt_dual_os_ab.py` で Qwen 4（`IQ3_XXS` / GPU LoRA 有無 / 16K prefill）の初回 Linux ヘッドレスベースラインを計測する
3. 保存済みの Win11 `2026-12-07` 記録（ja `126.42` / `109.73`、code `161.03`、p16k `3,904.19`、decode `87.21`）との A/B 比較表を作成し、`python3 tools/agy_session_logger.py` を使って `docs/RX7800XT_MEASURED_LEDGER.md` に記録してください。
```

### Prompt 3: `ROCM-HIPGRAPH-AB-LINUX.sh`（`STRATA_HIP_GRAPH=0` vs `1` A/B 最適化ループ）
```text
`docs/NEXT_ACTION.md` の Priority 3 に従い、Linux KFD ヘッドレス環境（`15872 MiB`）で解禁された `STRATA_HIP_GRAPH=1` の A/B 実験を実行してください。

厳守事項:
- 着手前に `python3 tools/agy_dead_end_checker.py`（または `/dead-end-audit`）を実行して 3 行の Go / No-Go 判定を出す
- `bash tools/ROCM-HIPGRAPH-AB-LINUX.sh` を実行し、`STRATA_HIP_GRAPH=0`（ベースライン）と `STRATA_HIP_GRAPH=1`（候補）で `STRATA_HIP_SAFE_CAP_MIB=15872`・モデル・プロンプト・シードを完全一致させる
- 出力品質（固定ベースライン KLD ゲート／needle またはトークン一致）と `0-SSD` 遵守を必ず確認する
- 改善が確認できた場合のみ採用し、悪化・不安定・メモリリークがあれば即座に切り戻して原因を記録する
- すべての計測結果を `python3 tools/agy_session_logger.py`（`/log-result`）で `docs/RX7800XT_MEASURED_LEDGER.md` に追記し、`python3 tools/check_links.py` の PASS を確認してください。
```

### Prompt 4: `rocm_verify_window_profiler.py`（`rocprofv3` 40 層ボトルネック特定）
```text
`docs/NEXT_ACTION.md` の Priority 4 と `/linux-profile` に従い、`python3 tools/rocm_verify_window_profiler.py`（`rocprofv3`）を使ってヘッドレス `15872 MiB` 環境での Qwen 4 40-layer verify window（Win11 基準 `~11.86–12.01 ms/round`）のカーネル内訳を計測してください。

知りたい内訳:
- GDN
- QSA
- MoE
- `lm_head`
- MTP（Win11 基準 `3.0 ms/round`）

作業内容:
1. 1 ラウンドあたりの所要時間（`ms/round`）と構成比（`%`）を降順テーブルにまとめる
2. 次に手を入れるべき最優先カーネル最適化候補を最大 3 件、期待ゲインの根拠付きで提案する
3. 各候補について `python3 tools/agy_dead_end_checker.py` で既知デッドエンドに該当しないことを事前検証し、結果を `python3 tools/agy_session_logger.py` で記録してください。
```

### Prompt 5: セッション終了時の知識永続化（100% Repo-Backed 次チャット引き継ぎ）
```text
このセッションを終了します。次の新しいチャットでも **100% repo-backed zero-history** で即座に再開できるよう、`/log-result` に従って今回の成果をリポジトリに永続化してください。

チェックリスト:
1. `python3 tools/agy_session_logger.py` を使い、今回の確定計測値（OS プロファイル、`STRATA_HIP_SAFE_CAP_MIB=15872`、`STRATA_HIP_GRAPH`、`0-SSD` 結果）を `docs/RX7800XT_MEASURED_LEDGER.md` と `PROGRESS.md` に記録する
2. 完了したタスクと次回最優先アクション（例: Priority 5 の Long-Context 96K/192K/256K VRAM-Fast + Needle `3/3` under `15872 MiB`）を `docs/NEXT_ACTION.md` に反映する（Win11 `2026-12-07` の記録とローカルパス `K:\Strata` 等は絶対に消さない）
3. `python3 tools/agy_context_pack.py --write-handoff` を実行し、新たに判明した制約やデッドエンドがあれば `AGENTS.md`（6,000 バイト未満維持）または `.agents/rules/` に簡潔に追記する
4. `python3 tools/ci_hardware_free_all.py --quick` と `python3 tools/check_links.py` を実行して PASS を確認し、変更ファイル一覧と次回チャットで最初に実行すべき 1 行を出力してください。
```

## 3. Windows 側 `knowledge` フォルダを移行しない理由 / Why We Stay 100% Repo-Backed

Windows 側 `agy` のローカル知識キャッシュ（`%USERPROFILE%\.gemini\antigravity\knowledge`）を Linux 側へコピーする手法もありますが、本リポジトリでは **100% Repo-Backed Zero-History（コピーしない運用）を正式採用**しています。

- ローカルの `knowledge` フォルダには Windows 11 固有の古いパス（`K:\Strata` 等）や WDDM 時代の `14848 MiB` 前提が混在しやすく、Linux KFD ヘッドレス（`15872 MiB`）での判断ノイズになるためです。
- Git 管理されたリポジトリ（[`AGENTS.md`](../AGENTS.md) + `.agents/` + [`NEXT_ACTION.md`](NEXT_ACTION.md) + [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md)）を唯一の正本（Single Source of Truth）とし、毎回 `tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh` と `tools/agy_context_pack.py` でクリーンに再開してください。

## 4. 関連ドキュメント（検証済みリンク / Verified Links）

- [`AGENTS.md`](../AGENTS.md) — リポジトリ共通エージェント規約
- [`NEXT_ACTION.md`](NEXT_ACTION.md) — Dual-OS 実行ランブック（Win11 記録＋Ubuntu Day-1 優先キュー）
- [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md) — Ryzen 7 9700X iGPU 表示＋ヘッドレス RX 7800 XT (`15872 MiB`) 構築ガイド
- [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md) — Win11 / Linux 実測値台帳
- [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](ARCHIVE_RX7800XT_HISTORICAL_LOGS.md) — Ubuntu 24.04.5 LTS + apt ROCm 10.2 環境構築ガイド
- [`RX7800XT_2026-12-07_SUMMARY.md`](ARCHIVE_RX7800XT_HISTORICAL_LOGS.md) — Win11 `2026-12-07` 確定マイルストーン要約

# Google Antigravity (`agy`) ワンクリック検証プロンプト集 — RX 7800 XT + RTX 3060 Ubuntu 24.04.5 LTS

> **主ターゲット環境**: **Ubuntu 24.04.5 LTS ONLY** + Ryzen 7 9700X (Zen 5 AVX-512, **iGPU display**) + **RX 7800 XT 16 GB (`gfx1101`, `15872 MiB` headless cap)** + **RTX 3060 12 GB (`sm_86`, OCuLink Gen3 x4, `--gpu2` active 2-GPU hetero)**  
> **リポジトリ / ブランチ**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`)  
> **必須ハード不変条件**: `GPU_MAX_HW_QUEUES`・`STRATA_DRIVE_TEMP` は**常に未設定**、`STRATA_HIP_SAFE_CAP_MIB=15872`（headless）、保護・凍結エンジンソースパスなし、0-SSD / 0 swap / `ΔKLD <= 0.005 (hard cap 0.006)` / Needle 3/3。  
> **コールドスタート手順**: 最初に `AGENTS.md` を読み、`python3 tools/agy_context_pack.py --compact` を実行して `docs/NEXT_ACTION.md` と `docs/RX7800XT_MEASURED_LEDGER.md` を確認すること。（下の旧 Win11 セクションは歴史的参考のみ）

各セクションのコードブロックをそのまま **Google Antigravity (`agy`)** にコピー＆ペーストして実行してください。上から **1 → 2 → 3 → 5** の順に実行し、異常発生時のみ **4** を貼り付けます。

| # | 用途 | 主な対象 PowerShell スクリプト (`K:\Strata\tools\`) |
|---|---|---|
| **1** | 初回フルセットアップ＆ビルド | `SETUP-WIN11-ROCM-RX7800XT.ps1`（WDDM TDR・HAGS OFF・Large Pages・EcoQoS OFF・Ninja+`clang-cl`） |
| **2** | モデル一括ダウンロード | `DOWNLOAD-QWEN4-STACK-WIN11.ps1` |
| **3** | 6 ステージ全自動ビルド＆検証 | `AGY-VERIFY-RX7800XT-WIN11.ps1` / `ROCM-TELEMETRY-WATCH-WIN11.ps1` / `BENCH-JAPANESE-QUALITY-WIN11.ps1` |
| **4** | 失敗時の自動トリアージ | `base_w9` 不変ルール / KLD `> 0.005` ロールバック / `TUNE-HIPBLASLT-GFX1101-WIN11.ps1` / WDDM 障害修復 |
| **5** | 日常運用サーバー起動＆Task Scheduler 常駐化 | `SERVE-RX7800XT-WIN11.ps1` / `INSTALL-WIN11-TASK-SERVICE.ps1` |

---

## 1. 初回フルセットアップ（`K:\Strata` 同期 ＋ OS/WDDM チューニング ＋ Ninja/`clang-cl` ビルド）

Windows 11 環境で最初に貼り付けます（`-Mode Apply` で HAGS OFF・WDDM TDR 60s・`SeLockMemoryPrivilege`・EcoQoS OFF を適用した後は**再起動**を推奨します）。

```text
Windows 11 24H2+ + AMD HIP SDK / ROCm 10.2 (RX 7800 XT gfx1101 16 GB / Ryzen 7 9700X / 32 GB DDR5) 上の `K:\Strata` で、Strata の初回フルセットアップを順番に実行してください。

【前提ルール】
- `GPU_MAX_HW_QUEUES`、`HSA_OVERRIDE_GFX_VERSION`、`STRATA_LINUX_PLE_MLOCK` は Process/User/Machine の全スコープで必ず未設定を維持すること。
- `STRATA_HIP_GRAPH=0`、VRAM 上限 `14.50 GiB` (`14848 MiB`)、RAM 上限 `25.50 GiB` (`26112 MiB`) を厳守すること。
- OS 変更前は必ず `-Mode Check` / `-Mode DryRun` で事前確認すること。

【実行手順】
1. リポジトリ同期 (`K:\Strata` が未作成なら `https://github.com/pengin0503/Strata.git` を clone):
   - `Set-Location K:\Strata`
   - `git fetch origin`
   - `git checkout feat/rx7800xt-breakthrough-phase-abc`
   - `git pull --ff-only origin feat/rx7800xt-breakthrough-phase-abc`
   - `git status --short` で競合がないか確認。
2. OS / HIP SDK / 権限 / WDDM TDR / EcoQoS 監査＆適用:
   - `.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Check -SkipBuild`
   - `.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode DryRun`
   - 管理者 PowerShell で問題なければ `.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Apply -SkipBuild` を実行（UAC 昇格が必要な場合は私に確認してください）。
3. Ninja + `clang-cl` Release ビルド（`gfx1101`, `-DSTRATA_GEOMETRY=q4_lite`, `-DSTRATA_ENABLE_KV_FP8=OFF`）:
   - `.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Check -BuildDir K:\Strata\build-win11-gfx1101 -Jobs 8`
4. 完了確認:
   - `hipinfo | Select-String -Pattern 'name:|gcnArchName:|totalGlobalMem'`、`whoami /priv | Select-String 'SeLockMemoryPrivilege'`、WDDM TDR (`TdrLevel=3`, `TdrDelay=60`, `HwSchMode=1`)、EcoQoS 状態、ビルド成果物パスを表で報告。
   - 再起動（またはサインアウト→再サインイン）が必要かどうかも明記してください。
```

---

## 2. モデル一括ダウンロード（`IQ3_XXS` ＋ `Q5_1` PLE ＋ `ja-kit` ネイティブヘッド）

初回セットアップ完了後に貼り付けます。空き容量 `>= 36 GB` を事前確認し、公式スタックを `D:\Models\Qwen4-35B-A3B-GSQ-RCO`（または `K:\models`）へ一括取得します。

```text
`K:\Strata\tools\DOWNLOAD-QWEN4-STACK-WIN11.ps1` を使用して、Strata の公式 RX 7800 XT ターゲットスタックを一括ダウンロード・検証してください。

【取得対象スタック】
1. ベースモデル (`IQ3_XXS`, ~15.54 GB):
   - `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`
   - `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`（2 シャード構成の場合は shard 2 も確認）
2. n-gram (PLE) テーブル (`Q5_1`, ~15.36 GB / 14.31 GiB):
   - `ngram\Qwen4-35B-A3B-engram-Q5_1.gguf_file`（※4-bit PLE は非推奨のため使用しない）
3. 日本語出力安定化ヘッド (`ja-kit` v0.4.0, ~397.85 MiB):
   - `executionakata/Qwen4-35B-A3B-ja-kit`
   - `strata\output-head-ja-cond-a20-q6_k.gguf`
   （※多言語 LoRA は任意のため今回は `-WithJaLora` なしで OK）

【実行手順】
1. 保存先ディレクトリを決定（`D:\Models\Qwen4-35B-A3B-GSQ-RCO` が利用可能ならそちらを優先、なければ `K:\models`）。
2. 先にドライランで空き容量 (`>= 36 GB`)・ダウンローダー (`hf` / `huggingface-cli` / `python` / `curl`)・解決済み URL を確認:
   - `.\tools\DOWNLOAD-QWEN4-STACK-WIN11.ps1 -ModelDir D:\Models\Qwen4-35B-A3B-GSQ-RCO -DryRun`
   （※`-PleRepo` の指定が必要な場合は実行前に私へ確認してください）
3. 問題なければ本番ダウンロードを実行:
   - `.\tools\DOWNLOAD-QWEN4-STACK-WIN11.ps1 -ModelDir D:\Models\Qwen4-35B-A3B-GSQ-RCO`（必要な `-PleRepo` を付与）
4. 完了後、取得した各ファイルのフルパスとサイズ (`Get-Item ... | Format-Table Name, Length`)、および次ステップでそのまま使える `$env:STRATA_MODEL_SHARD1` / `$env:STRATA_PLE_Q51` / `$env:STRATA_NATIVE_HEAD_GGUF` の設定行を報告してください。
```

---

## 3. 6 ステージ全自動ビルド＆検証（`AGY-VERIFY-WIN11` ＋ `05b_kld_gate` ＋ テレメトリ ＋ 日本語品質）

モデル配置完了後に貼り付けます。Preflight → Release `gfx1101` ビルド → `ctest` → `hipBLASLt` チューニング → WDDM 0-SSD & A/B ベンチ → Stage `05b_kld_gate` → テレメトリ＆日本語品質検証を一気通貫で実行します。

```text
`K:\Strata`（ブランチ `feat/rx7800xt-breakthrough-phase-abc`）で、Windows 11 + RX 7800 XT (`gfx1101`) 向け 6 ステージ全自動ビルド＆検証を実行してください。

【厳守事項】
- `GPU_MAX_HW_QUEUES`・`HSA_OVERRIDE_GFX_VERSION`・`STRATA_LINUX_PLE_MLOCK` は未設定、`STRATA_HIP_GRAPH=0`、`STRATA_HIP_SAFE_CAP_MIB=14848` (`14.50 GiB`)、`STRATA_RAM_SAFE_CAP_MIB=26112` (`25.50 GiB`) を徹底すること。
- KLD 固定ベースライン `K:\Strata\bench-results\opt_sweep_phase2\base_w9` は**絶対に上書き・自動リベースしない**こと。
- 判定基準: Gold `ΔKLD <= 0.001` / Silver `<= 0.005` / `> 0.005` は即 REJECT。推論中の Pagefile 増分 `== 0`・NVMe 重み読込 `0 B/s`（厳密 0-SSD）。

【実行手順】
1. まずドライラン＋レポート出力で全 6 ステージの解決済み設定を確認:
   - `.\tools\AGY-VERIFY-RX7800XT-WIN11.ps1 -DryRun -WriteReport`
2. 並行 WDDM テレメトリ監視を別プロセスで起動（Dedicated/Shared VRAM、Host RAM、Pagefile 増分を記録）:
   - `.\tools\ROCM-TELEMETRY-WATCH-WIN11.ps1 -IntervalSec 1 -Format jsonl -CsvOut K:\Strata\bench-results\rx7800xt_telemetry.csv -VramAlertGiB 14.50 -RamAlertGiB 25.50`
3. 本番 6 ステージ検証を実行（Stage `05b_kld_gate` を含む）:
   - `.\tools\AGY-VERIFY-RX7800XT-WIN11.ps1 -WriteReport -UseFullRamPle -StrictNvmeZero -ModelShard1 "$env:STRATA_MODEL_SHARD1" -PlePath "$env:STRATA_PLE_Q51"`
4. 日本語＋コーディング品質ベンチを実行（まず `-SelfTest`、サーバー起動済みならライブ検証）:
   - `.\tools\BENCH-JAPANESE-QUALITY-WIN11.ps1 -SelfTest`
   - 必要に応じ `.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile ja_quality -NativeHeadPath "$env:STRATA_NATIVE_HEAD_GGUF"` を起動して `.\tools\BENCH-JAPANESE-QUALITY-WIN11.ps1 -ServerUrl 'http://127.0.0.1:8080/v1' -Model 'qwen4-35b-a3b' -FailOnKldReject` を実行。
5. 完了後にテレメトリ監視プロセスを正常停止し、以下をサマリー表で報告してください:
   - Stage 1〜6 + Stage `05b_kld_gate` の PASS / FAIL と所要時間
   - `256k_vram_fast`（`<= 14.50 GiB` VRAM / `~17.5–19.1 GiB` RAM）および `512k_zero_ssd`（`<= 14.50 GiB` VRAM / `~21.7–22.3 GiB` RAM）の実測 tok/s・ピーク VRAM・ピーク RAM・Pagefile 増分 (`zero_ssd_ok`)
   - `ΔKLD` 実測値（vs `base_w9`）と Gold / Silver / REJECT 判定
   - 日本語品質ベンチ結果（簡体字/キリル/ハングル混入率・Python AST/JSON 合格率・`draft_n_accepted`）
   - 生成された `agy_verify_report.md` / `agy_verify_summary.json` / テレメトリ CSV のパス
```

---

## 4. 失敗時の自動トリアージルール（`base_w9` 不変・KLD REJECT・WDDM/hipBLASLt 修復）

Stage 1〜6 や KLD ゲート、WDDM TDR、hipBLASLt チューニングでエラーや REJECT が出たときに貼り付けます。

```text
直前の Windows 11 (`K:\Strata`) 検証で失敗または REJECT が発生しました。以下の自動トリアージルールを厳守して原因特定と安全修復を行ってください。

【絶対ルール（違反厳禁）】
1. KLD 固定ベースライン `K:\Strata\bench-results\opt_sweep_phase2\base_w9` は**絶対不変**。いかなる理由でも削除・上書き・自動リベースを行わないこと。
2. Stage `05b_kld_gate`（`python tools\verify_kld_gate.py`）で **`ΔKLD > 0.005`（REJECT）** を出したフラグは無理に採用せず、**即座にデフォルト OFF (`0`) へ戻して `zero_kld`（`ΔKLD = 0.0000`）の再現性を確認**すること。
3. `GPU_MAX_HW_QUEUES`・`HSA_OVERRIDE_GFX_VERSION` を設定したり `STRATA_HIP_GRAPH=1` にするワークアラウンドは**禁止**。

【障害種別ごとの修復手順】
- **A. KLD REJECT (`ΔKLD > 0.005`) 発生時**:
  1. 該当アームの環境変数（Wave S/T/U/X/Y/AA/AB）を特定しデフォルト OFF へ戻す。
  2. `.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile zero_kld -DryRun` およびベースライン計測で `ΔKLD = 0.0000` を再確認。
  3. 犯人フラグを 1 つずつ二分割して最小再現条件と差分ログを記録。
- **B. `hipBLASLt` チューニング失敗・`#1233`・`gfx1101` 検出異常時**:
  1. 環境ハイジーン確認: `Get-ChildItem Env: | Where-Object Name -match 'GPU_MAX_HW_QUEUES|HSA_OVERRIDE|ROCM|HIP'`、`hipinfo | Select-String 'gfx1101'`。
  2. バッチ計測で失敗した場合は 1 ケース 1 プロセス隔離モードで再実行:
     `.\tools\TUNE-HIPBLASLT-GFX1101-WIN11.ps1 -Build -Mode isolated -WorkspaceMiB 32 -InstallToRepo -StageToBuild`
  3. 生成された `hipblaslt_gfx1101_win11.txt` の行数・ヘッダ確認後、`-SkipBuild -SkipCTest` で再検証。
- **C. Error 1453 / WDDM TDR リセット / VRAM OOM / 0-SSD 違反時**:
  1. `.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Check -SkipBuild` で HAGS (`HwSchMode=1`), `TdrLevel=3`, `TdrDelay=60`, `SeLockMemoryPrivilege`, EcoQoS を監査。
  2. `STRATA_PLE_AUTO_RAM=0`, `STRATA_PLE_RAM_NOPIN=1`, `STRATA_STRICT_ZERO_SSD=1`, `STRATA_HIP_SAFE_CAP_MIB=14848`, `STRATA_WDDM_ANTI_SAWTOOTH=1`, `STRATA_HIP_GRAPH=0` の漏れを確認。
  3. `.\tools\ROCM-TELEMETRY-WATCH-WIN11.ps1 -Once` で DWM 占有 VRAM と空き RAM を確認（iGPU 画面出力かチェック）。

最後に「根本原因・実施した修復・再検証結果・未解決事項」を簡潔に報告し、コード変更が必要な場合は修正前に差分案を提示してください。
```

---

## 5. 日常運用サーバー起動 ＆ Windows Task Scheduler 常駐化

検証 PASS 後に、OpenAI 互換 API サーバー（`http://127.0.0.1:8080/v1`）を日常起動・Task Scheduler 常駐化するときに貼り付けます。

```text
検証が完了した `K:\Strata` を Windows 11 日常運用向けに起動し、Task Scheduler ユーザーセッションタスクとして常駐化してください。

【利用可能プロファイル（`tools\SERVE-RX7800XT-WIN11.ps1`）】
- `256k_vram_fast`（デフォルト・主ターゲット）: 256K VRAM-Fast (`K8V4`, `--spec 3`, `--think-temp 0.9 --answer-temp 0.6`, Wave S/T/U, `14.50 GiB` VRAM / `25.50 GiB` RAM 厳密 0-SSD)
- `ja_quality`: 日本語チャット最適（256K, `--spec 2`, `--top-k 20`, DRY `0.8/1.75/2`, `-NativeHeadPath` で `ja-kit` 適用、`presence_penalty=0.0` 必須）
- `coding_agent`: 256K コーディングエージェント（Wave S/T/U + Win11 安全 Wave X/AA `ΔKLD=0.0` フラグ、低 answer temp `0.2`）
- `512k_zero_ssd`: 512K Host-RAM KV オフロード（`--kv-resident 32768`, `<= 25.50 GiB` RAM, 厳密 0-SSD）
- `balanced`: 128K デスクトップ併用向け（VRAM/RAM 余裕重視）
- `zero_kld`: 全 Opt-In OFF（`ΔKLD = 0.0` リファレンス比較用）

【実行手順】
1. ドライランで生成される JSON 設定と起動コマンドを確認:
   - `.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile 256k_vram_fast -HostAddr 127.0.0.1 -Port 8080 -PinZen5Cores -DryRun`
   - 日本語チャット運用時は次も確認:
     `.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile ja_quality -NativeHeadPath 'D:\Models\Qwen4-35B-A3B-ja-kit\strata\output-head-ja-cond-a20-q6_k.gguf' -HostAddr 127.0.0.1 -Port 8080 -PinZen5Cores -DryRun`
2. Task Scheduler タスク登録（対話 WDDM GPU セッション維持・EcoQoS 無効・ログオン時自動起動）:
   - `.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action install -RepoDir K:\Strata -Profile 256k_vram_fast -Port 8080 -PinZen5Cores -DryRun`
   - 問題なければ `-StartNow` 付きで登録・起動:
     `.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action install -RepoDir K:\Strata -Profile 256k_vram_fast -Port 8080 -PinZen5Cores -StartNow`
3. 起動・ヘルスチェック確認:
   - `.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action status`
   - `Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/models' | ConvertTo-Json -Depth 4` が正常 JSON を返すことを確認し、利用可能なモデル ID・エンドポイント URL・プロファイル切替コマンドを報告してください。
```

---

## Appendix (Secondary / Optional): Bare-Metal Linux (Ubuntu 24.04.5 LTS + ROCm 10.2.0 / KFD)

Linux デュアルブート環境で実行する場合のセカンダリ手順です。詳細は [`docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md`](../docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md) を参照してください。

```bash
# Secondary / Optional Linux Bare-Metal Workflow (15.25–15.50 GiB VRAM, STRATA_HIP_GRAPH=1)
chmod +x tools/*.sh
./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --dry-run
./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply
./tools/DOWNLOAD-QWEN4-STACK-LINUX.sh
./tools/AGY-VERIFY-RX7800XT-LINUX.sh --write-report
./tools/SERVE-RX7800XT-LINUX.sh --profile 256k-coding --host 127.0.0.1 --port 8080
./tools/INSTALL-SYSTEMD-USER-SERVICE.sh --profile 256k-coding --host 127.0.0.1 --port 8080 --enable
```

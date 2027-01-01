# `MistVVK/XeStrata` (`xe0.2.23-3`) → `strata-RX7800XT` Wave 5 移植マニフェスト

> Historical dated design / transfer record. Current project policy and task selection: AGENTS.md and docs/NEXT_ACTION.md. The old manifest/preferences below are not active rules.

- **上流ソース**: `MistVVK/XeStrata` タグ `xe0.2.23-3`（HEAD `4fab388cd5e079c6ccffe350fe75d619b9bd83bd`）
- **主要アンカーコミット**: `e188886`, `2d2ab03`, `97ec779`, `7c483f4` ほか `xe0.2.23-3` 系列のハードウェア非依存 C++/Python コンポーネント
- **ターゲット環境**: AMD Radeon RX 7800 XT（`gfx1101`, RDNA 3, 16 GiB VRAM, 60 CU）+ Ryzen 7 9700X + 32 GB DDR5-5600（Ubuntu 24.04.5 LTS + apt ROCm 10.2 / Windows 11 WDDM Dual-OS）
- **主力モデル**: Qwen4-35B-A3B `mix-s`（VRAM 本体 `12.437 GiB` + `PLE Q5_1` RAM `14.31 GiB`、`k8v4` KV `7.68 MiB/1K`）
- **ライセンス境界注意**: 上流 `MistVVK/XeStrata` は GNU LGPL v3 派生であり、本リポジトリのライセンスおよび RX 7800 XT ハード不変条件に整合する形で仕様・テスト境界を管理する。

## 1. Wave 5 全 10 レーン移植マッピング（`XeStrata xe0.2.23-3` → `strata-RX7800XT`）

| Lane | 移植機能 | 上流コミット / 出典 | 上流主要ファイル | `strata-RX7800XT` ターゲット領域 | RX 7800 XT 適応要点 |
| --- | --- | --- | --- | --- | --- |
| **1** | **Phase-Aware 3-Phase Sampling & 固定基準 EDT** | `e188886` | `include/strata/program/phase_sampling.hpp`, `include/strata/core/{plain_model,verify}.hpp`, `include/strata/kernels/sampler.hpp`, `src/kernels/sampler_host.cpp`, `serve/server.py` | `engine/include/strata/kernels/sampler_edt_host.hpp`, `engine/include/strata/program/phase_sampling.hpp`, `tests/test_xestrata_phase_sampling_edt.py` | Intel Xe 専用 `src/kernels/xe/sampler.cpp` を除外し、ROCm/HIP・ホスト非依存経路で 3 フェーズ連動サンプリング・Verify 境界 bonus 行分離・固定基準 EDT を適用。 |
| **2** | **75% Monotonic Context Compression** | `2d2ab03` | `serve/context_compress.py`, `serve/test_context_compress.py`, `serve/option_values.py`, `serve/runconfig.py` | `terminal/serve/context_compress.py`, `terminal/serve/test_context_compress.py` | 75% 単調ウォーターマーク自動圧縮を `k8v4` KV 予算と整合させ、16 GiB VRAM 天井手前で KV 膨張とページングを防止。 |
| **3** | **Online Block Draft Window Calibration** | `97ec779` | `include/strata/spec/draft_policy.hpp`, `src/spec/{draft_policy,draft_policy_test}.cpp` | `engine/include/strata/spec/drafter_policy_rx7800xt.hpp`, `tests/test_xestrata_drafter_policy_online.py` | 30 層 GDN に対し **Linear-Only ガード** を維持したまま、DFlash2/BDraft2 ブロック検証ウィンドウ幅を統計分離オンライン校正で最適化。 |
| **4** | **3-Tier Elastic Context Auto-Growth** | `7c483f4` | `include/strata/core/{expert_cache,layer,moe_window,plain_model,verify}.hpp`, `src/core/{expert_cache,layer,plain_model}.cpp`, `serve/autotune.py` | `engine/include/strata/core/kv_elastic_rx7800xt.hpp`, `engine/include/strata/core/context_fit_rx7800xt.hpp`, `tests/test_xestrata_elastic_context_rx7800xt.py` | `--context auto` / `--max-context auto` の 3 階層 VRAM 内自動成長を Dual-OS 安全天井（Ubuntu Display `14,848 MiB` / Headless `15,360 MiB` / Win11 WDDM `14,336 MiB`）で厳格クランプ。 |
| **5** | **Loop Guard & Script Guard** | `xe0.2.23-3` (`4fab388`) | `serve/loop_guard.py`, `serve/script_guard.py`, `serve/test_loop_guard.py` | `engine/include/strata/core/script_guard.hpp`, `terminal/serve/loop_guard.py`, `terminal/serve/test_loop_guard.py`, `tests/test_xestrata_script_guard.py` | 長文推論・エージェント実行時の反復ループ暴走および危険スクリプト実行をサーバー層で検知・遮断。 |
| **6** | **VRAM Ledger & Idle Watch** | `xe0.2.23-3` (`4fab388`) | `serve/vram_ledger.py`, `serve/idle_watch.py`, `serve/test_vram_ledger.py`, `serve/test_idle_watch.py` | `terminal/serve/vram_ledger.py`, `terminal/serve/idle_watch.py`, `terminal/serve/test_vram_ledger_and_idle.py` | 16 GiB Dual-OS VRAM 予算のプロセス間台帳管理と軽量アイドル監視スケジューラを移植（画像生成/学習用 VRAM モデル定義は除外）。 |
| **7** | **Parallel Tool Dispatch & Vision Splice** | `xe0.2.23-3` (`4fab388`) | `serve/tool_parallel.py`, `serve/vision_splice.py` | `terminal/serve/tool_parallel.py`, `terminal/serve/vision_splice.py`, `terminal/serve/test_tool_parallel_and_splice.py` | 並列ツール呼び出しディスパッチとビジョン境界スプライスを移植。Dynamic Vision Loan の `reserve_mib=0` 待機原則と整合。 |
| **8** | **Zero-GPU Copy/Edit/Wide-Copy/N-gram Drafter Pack** | `xe0.2.23-3` (`4fab388`) | `include/strata/spec/{copy_edit,wide_copy,ngram_chain,suffix_drafter,window_hash,window_rule,guess_gate,draft_probe}.hpp`, `src/spec/{copy_edit,wide_copy,ngram_chain,suffix_drafter,guess_gate,draft_probe}.cpp` | `engine/include/strata/spec/copy_draft_pack_rx7800xt.hpp`, `engine/include/strata/spec/suffix_drafter.hpp`, `engine/include/strata/spec/window_rule.hpp`, `tests/test_xestrata_copy_draft_pack.py` | GPU VRAM 消費ゼロ（0 MiB 追加 VRAM）の CPU 側 Copy/Edit/Wide-Copy/N-gram ドラフタ群を移植し、コーディング編集・長文再利用の受理長を向上。 |
| **9** | **Serve Safety Infra (`private_dir` / `file_lock` / `downgrades` / `line_process`)** | `xe0.2.23-3` (`4fab388`) | `serve/private_dir.py`, `serve/file_lock.py`, `serve/downgrades.py`, `serve/line_process.py`, `serve/test_private_dir.py`, `serve/test_line_process.py` | `terminal/serve/file_lock.py`, `terminal/serve/private_dir.py`, `terminal/serve/line_process.py`, `terminal/serve/test_serve_safety_infra.py` | パーミッション隔離ディレクトリ・排他ファイルロック・フォールバック降格記録・行指向サブプロセス管理を Linux/Win11 両対応で移植。 |
| **10** | **Opt-in Disk Watch & Wave 5 Invariants** | `xe0.2.23-3` (`4fab388`) | `serve/disk_watch.py`, `serve/test_disk_watch.py` | `terminal/serve/disk_watch.py`, `docs/XESTRATA_XE0223_WAVE5_PORT_MANIFEST.md`, `tests/test_xestrata_wave5_invariants.py` | **`mix-s` 0-SSD 不変条件のため厳格 opt-in（既定 OFF）** とし、明示有効化時（`STRATA_DISK_WATCH=1` / `enabled=True`）も読み取り専用の空き容量・健全性監視のみ実行（ファイル書き込み・`STRATA_DRIVE_TEMP` 有効化なし）。 |

## 2. RX 7800 XT ハード不変条件（Hard Invariants）

Wave 5 の全 10 レーン移植コードおよび既定設定、ならびに同じ上流タグ `xe0.2.23-3` の [Wave 4 移植マニフェスト](XESTRATA_XE0223_PORT_MANIFEST.md) は、以下のハード不変条件を厳守する（Wave 4 の §2/§3 は本節へ統合済み）。

1. **16 GiB Dual-OS VRAM 上限（`docs/rx7800xt_agent_manifest.json` 正本）**
   - `ubuntu_2404_display`: Total Cap `15,360 MiB` / Safe Ceiling `14,848 MiB`
   - `ubuntu_2404_headless`: Total Cap `15,872 MiB` / Safe Ceiling `15,360 MiB`
   - `windows_11_wddm`: Total Cap `14,848 MiB` / Safe Ceiling `14,336 MiB`
   - Lane 2（75% 圧縮）・Lane 4（3 階層 Elastic Context）・Lane 6（VRAM Ledger）・Lane 7（Vision Splice）は、上記安全天井を超過しない。
   - Wave 4 の Dynamic Vision Loan（Feature 4）と Parked K/V `mlock`（Feature 2）も、同じ安全天井を侵害しない範囲でのみ借用・ロックを実行する。

2. **30 層 GDN Linear-Only ガード（Lane 3 / Lane 8）**
   - Qwen4-35B-A3B の 30 層 GDN（再帰状態 `61.4 MiB`）に対し、分岐ロールバックを伴う Tree-Verify を拒否し、線形ブロック検証（Linear-Only Exact Speculative Sampling）のみ許可する。
   - 拒否時のガード文字列: `Hard lock violation: Tree-Verify is rejected for 30-layer GDN (61.4 MiB state)`。

3. **`mix-s` 厳格 `0-SSD` デフォルト OFF ガード（Lane 10: `disk_watch` ほか全レーン）**
   - `pswpin_delta == 0`、`pswpout_delta == 0`、`pgmajfault_delta == 0` を維持する。
   - `STRATA_DRIVE_TEMP` は既定で **未設定（unset / empty）** とし、Wave 5 非テストファイルでデフォルト ON 代入を一切禁止する。
   - `terminal/serve/disk_watch.py` は既定 OFF（`STRATA_DISK_WATCH` 未設定時は起動しない・I/O ゼロ）であり、明示 opt-in 時も読み取り専用の容量監視のみを行い既定では状態ファイルやロックファイルを書き出さない。
   - Wave 4 の `ConversationDisk` 非同期退避キュー（`--conversation-save` / `--conversation-save-queue-mib` / `--conversation-save-min-tokens`）は、物理的に VRAM+RAM を超過する超大型モデル例外または明示的ユーザー opt-in 時のみ動作する。

4. **量子化・品質ハードロック**
   - `STRATA_HC_Q8=0`（`STRATA_HC_Q8=1` の設定・既定有効化を禁止）
   - `STRATA_KV_FP8=0`（`STRATA_KV_FP8=1` の設定・既定有効化を禁止。KV 量子化は `fp16` / `int8` / `k8v4` のみ）
   - 品質劣化許容上限: **`cumulative ΔKLD <= 0.01`**（単体トラックゲート `ΔKLD <= 0.005`、Needle `3/3`）

5. **保護対象領域のゼロタッチ**
   - `engine/src/split/` および `engine/src/inkling2/` には未追跡（untracked）または変更済み（modified）ファイルを一切配置しない。
   - Wave 5 上流 XeStrata 移植では既存の `.github/workflows/` 配下ワークフローファイルを変更しない。

## 3. 明示的に除外した上流項目（Excluded Upstream Items）

以下は `MistVVK/XeStrata` (`xe0.2.23-3`) に含まれるが、RX 7800 XT（`gfx1101` / ROCm 10.2）のハードウェア構成および運用方針により Wave 5 の移植対象から明示的に除外する。

- **Intel SYCL / Xe / oneMKL / oneDNN 専用カーネル・ランタイム**:
  - `src/kernels/xe/` 配下の SYCL/Xe 固有カーネル（`src/kernels/xe/sampler.cpp`, `src/kernels/xe/dflash2.cpp` 等）、oneMKL / oneDNN 依存コード、Intel Arc A770 専用最適化パス。
   - Intel Arc A770 前提のベンチマーク・ドキュメント・ランチャー固有設定（`docs/INTEL*.md`, `docs/A770*.md`, `terminal/strata_control/intel_*.py` 相当）も対象外。
- **画像・動画生成 DiT / VAE パイプラインおよび学習（Training）パイプライン**:
  - DiT / VAE ベースの画像・動画生成エンジン、`serve/image_aux.py`、LoRA 学習・ファインチューニング系パイプラインおよび `serve/train_vram_models.inc` 相当の学習用 VRAM モデル定義。
- **`mix-m` デフォルト昇格（`mix-m` default promotion）**:
   - 上流コミット `68eb6fe`（`setup.py`）および `ff73e30`（`.claude/skills/release/SKILL.md`, `podman-bench.sh`）。
   - `mix-m`（`15.23 GiB`）を既定プロファイルに昇格する上流変更は、16 GiB VRAM（特に Win11 WDDM `14,848 MiB`）で VRAM 超過・RAM 流出を引き起こすため不採用とし、`strata-RX7800XT` は `mix-s`（`12.437 GiB`）を正本として維持する。
- **GitHub Actions ワークフロー（`.github/workflows/*`）**:
  - Wave 5 上流 XeStrata 移植では、責務分離と安全制約のため既存の `.github/workflows/*` ワークフローファイルを変更しない。
   - Wave 4 移植スコープでも MCP push 制限および責務分離のため、`rx7800xt-invariants.yml` / `intel-runner.yml` 等を変更しない。

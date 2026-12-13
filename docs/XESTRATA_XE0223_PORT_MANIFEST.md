# `MistVVK/XeStrata` (`xe0.2.23-3`) → `strata-RX7800XT` Wave 4 移植マニフェスト

- **上流ソース**: `MistVVK/XeStrata` タグ `xe0.2.23-3`（HEAD `4fab388cd5e079c6ccffe350fe75d619b9bd83bd` / 監査対象範囲 `48dc8b7..4fab388`）
- **監査対象コミット**: `725e13c`, `e4ad10e`, `44fecb4`, `30e16d7`, `a257b0f`, `c2f0c25`, `48dc8b7`, `a9d3d94`, `63a651b`, `4fab388`
- **ターゲット環境**: AMD Radeon RX 7800 XT（`gfx1101`, RDNA 3, 16 GiB VRAM, 60 CU）+ Ryzen 7 9700X + 32 GB DDR5-5600（Ubuntu 24.04.5 LTS + apt ROCm 10.2 / Windows 11 WDDM Dual-OS）
- **主力モデル**: Qwen4-35B-A3B `mix-s`（VRAM 本体 `12.437 GiB` + `PLE Q5_1` RAM `14.31 GiB`、`k8v4` KV `7.68 MiB/1K`）
- **ライセンス境界注意**: 上流 `MistVVK/XeStrata` は GNU LGPL v3 派生であり、本リポジトリのライセンス・不変条件に整合する形で仕様・テスト境界を管理する。

---

## 1. 選定 5 機能の移植マッピング（`XeStrata xe0.2.23-3` → `strata-RX7800XT`）

| # | 移植機能 | 上流コミット | 上流主要ファイル | `strata-RX7800XT` ターゲットファイル | RX 7800 XT 適応要点 |
| --- | --- | --- | --- | --- | --- |
| **1** | **外部ブロックドラフタ Exact Speculative Sampling 接続** | `725e13c` (`b7ad10e`, `e3b02ad`, `421348f`, `bbaaf28`, `f6828f7`) | `include/strata/kernels/dflash2.hpp`, `include/strata/spec/traversal_verify.hpp`, `src/core/{dflash2,bdraft2,dfly2,dspark,dflash2_parity}.cpp`, `src/program/{generate,plain_generate}.cpp` | `engine/include/strata/spec/external_block_drafter_rx7800xt.hpp`, `engine/include/strata/spec/{dflash2_block_draft_planner,draft_policy}.hpp`, `engine/include/strata/core/dflash2.hpp`, `engine/src/core/{dflash2,dflash2_parity}.cpp`, `engine/src/mix/{mix_composite_drafter,mix_lossless_sampler,mix_track1_4_runtime_facade}.hpp` | 30 層 GDN（61.4 MiB 状態）に対し **Linear-Only ガード**（Tree-Verify 厳禁）を適用。Intel Xe 専用 `src/kernels/xe/dflash2.cpp` は除外し ROCm/HIP・ハードウェア非依存検証経路へ接続。 |
| **2** | **Parked K/V 動的 `mlock` & Windows Working-Set 追従** | `e4ad10e` (`305513d`, `2e4ff97`, `90143e0`, `8ad4983`) | `include/strata/platform/working_set.hpp`, `src/platform/{memory,memory_test}.cpp`, `include/strata/core/conversation_cache.hpp`, `src/core/{host_range_lock,conversation_cache_test}.cpp` | `engine/include/strata/platform/{working_set,linux_mem_tune}.hpp`, `engine/include/strata/core/{host_range_lock,conversation_cache}.hpp`, `engine/src/platform/{memory,memory_test}.cpp`, `engine/include/strata/common/rx7800xt_os_mem_guard.hpp`, `tests/test_xestrata_working_set_mlock.py` | 32 GB RAM 上の `PLE Q5_1` (`14.31 GiB`) と共存するため、Parked K/V `mlock` 上限を Dual-OS 上限に連動させ `0-SSD`（スワップゼロ）を厳守。 |
| **3** | **サーバー即効 UX・安全パック（`answer_now` / OOXML・PDF / 取得元ポリシー / `lifeline` / `totals`）** | `44fecb4`, `30e16d7` (`bc6ba64`, `3e84bbf`, `48b734a`, `1cb7210`, `65df3aa`, `d283c08`) | `serve/{live,totals,documents,image_source,lifeline,server,responses,frontend,mcp}.py`, `serve/test_{documents_and_sources,live_and_totals}.py` | `terminal/serve/{live,totals,documents,image_source,lifeline,server,responses,frontend,mcp}.py`, `terminal/serve/server_parts/{http_api,engines}.py`, `terminal/serve/test_{documents_and_sources,live_and_totals,lifeline,totals}.py` | Ubuntu 24.04.5 LTS で `PR_SET_PDEATHSIG` + 常駐アンカースレッドにより子プロセス孤児化を防止。`30e16d7` の `pdftoppm` 実行前ページ上限チェックにより疎テキスト PDF 時のメモリ圧迫を回避。 |
| **4** | **Dynamic Vision Loan & 画像プレフィックス再利用（`MediaCache` / `SVM1` / `--vision dynamic`）** | `a257b0f`, `48dc8b7`, `c2f0c25` (`639d812`) | `include/strata/core/{vision_loan,vision_preprocess,expert_cache}.hpp`, `include/strata/program/{media_cache,vision_loan_cmd,message_boundary}.hpp`, `src/core/{expert_cache,vision_loan_test}.cpp`, `serve/{server,test_vision_dynamic}.py` | `engine/include/strata/core/{vision_loan,vision_preprocess,expert_cache}.hpp`, `engine/include/strata/program/{media_cache,vision_loan_cmd,message_boundary}.hpp`, `engine/src/core/expert_cache.cpp`, `engine/src/program/message_boundary_test.cpp`, `terminal/serve/{server,images,vision_dynamic_policy,test_vision_dynamic_rx7800xt}.py`, `terminal/serve/server_parts/engines.py`, `tests/test_xestrata_vision_loan.py`, `tests/test_xestrata_media_cache.py` | 待機時 `reserve_mib=0` を維持し、16 GiB Dual-OS 安全天井を超える借用要求は `no_room` で CPU サイドカーへフォールバック。256 MiB LRU `MediaCache` と `media_prefix_boundary` により再エンコードを削減。 |
| **5** | **`ConversationDisk` 非同期ディスク退避キュー統合** | `a9d3d94`, `63a651b` | `include/strata/core/conversation_disk.hpp`, `src/core/{conversation_disk,conversation_disk_test}.cpp`, `include/strata/program/shared_options.hpp`, `src/program/{generate,plain_generate}.cpp`, `serve/server.py` | `engine/include/strata/core/{conversation_disk,conversation_file,conversation_spill}.hpp`, `engine/src/core/conversation_disk.cpp`, `terminal/serve/server.py`, `terminal/serve/server_parts/engines.py`, `tests/test_xestrata_conversation_disk_optin.py` | **`mix-s` 厳格 `0-SSD` デフォルト OFF ガード**を必須化。専用ライタースレッド (`strata-disk`)・`blosc2` スレッド上限 (`1..4`)・ゼロ I/O キュー回収機能は opt-in 専用とし、既定起動では無効（`STRATA_DRIVE_TEMP` 未設定）。 |

---

## 2. RX 7800 XT 不変条件・適応ガード（Hard Invariants）

Wave 4 の全移植ファイルおよび既定設定は、以下のハード不変条件を 1 つも破ってはならない。

1. **16 GiB Dual-OS VRAM 上限（`docs/rx7800xt_agent_manifest.json` 正本）**
   - `ubuntu_2404_display`: Total Cap `15,360 MiB` / Safe Ceiling `14,848 MiB`
   - `ubuntu_2404_headless`: Total Cap `15,872 MiB` / Safe Ceiling `15,360 MiB`
   - `windows_11_wddm`: Total Cap `14,848 MiB` / Safe Ceiling `14,336 MiB`
   - Dynamic Vision Loan（Feature 4）および Parked K/V `mlock`（Feature 2）は、上記安全天井を侵害しない範囲でのみ借用・ロックを実行する。

2. **30 層 GDN Linear-Only ガード（Feature 1）**
   - Qwen4-35B-A3B の 30 層 GDN（再帰状態 `61.4 MiB`）では、分岐ロールバックを伴う Tree-Verify を拒否（`Hard lock violation: Tree-Verify is rejected for 30-layer GDN (61.4 MiB state)`）し、線形ブロック検証（Linear-Only Exact Speculative Sampling）のみ許可する。

3. **`mix-s` 厳格 `0-SSD` デフォルト OFF ガード（Feature 5: `ConversationDisk`）**
   - `pswpin_delta == 0`、`pswpout_delta == 0`、`pgmajfault_delta == 0` を維持する。
   - `STRATA_DRIVE_TEMP` は既定で **未設定（unset / empty）** とし、Wave 4 コード・設定・起動スクリプトでデフォルト有効化しない。
   - `ConversationDisk` の非同期退避キュー（`--conversation-save` / `--conversation-save-queue-mib` / `--conversation-save-min-tokens`）は、物理的に VRAM+RAM を超過する超大型モデル例外または明示的ユーザー opt-in 時のみ動作する。

4. **量子化・品質ハードロック**
   - `STRATA_HC_Q8=0`（`STRATA_HC_Q8=1` の設定・既定有効化を禁止）
   - `STRATA_KV_FP8=0`（`STRATA_KV_FP8=1` の設定・既定有効化を禁止。KV 量子化は `fp16` / `int8` / `k8v4` のみ）
   - 品質劣化許容上限: **`cumulative ΔKLD <= 0.01`**（単体トラックゲート `ΔKLD <= 0.005`、Needle `3/3`）

5. **保護対象カーネル領域のゼロタッチ**
   - `engine/src/split/` および `engine/src/inkling2/` には未追跡（untracked）または変更済み（modified）ファイルを一切配置しない。

---

## 3. 明示的に除外した上流項目（Excluded Upstream Items）

以下は `MistVVK/XeStrata` (`xe0.2.23-3`) に含まれるが、RX 7800 XT（`gfx1101` / ROCm 10.2）環境および運用制約により明示的に移植対象外とする。

- **Intel Arc A770 / SYCL / Xe 専用パス**:
  - `src/kernels/xe/dflash2.cpp` ほか `src/kernels/xe/` 配下の SYCL/Xe 固有カーネル実装
  - Intel Arc A770 前提のベンチマーク・ドキュメント・ランチャー固有設定（`docs/INTEL*.md`, `docs/A770*.md`, `terminal/strata_control/intel_*.py` 相当）
- **RX 7800 XT 非適合のモデル自動選定・計測設定**:
  - `68eb6fe`（`setup.py`）および `ff73e30`（`.claude/skills/release/SKILL.md`, `podman-bench.sh`）における `mix-m`（`15.23 GiB`）既定化。16 GiB VRAM（特に Win11 WDDM `14,848 MiB`）では VRAM 超過・RAM 流出を引き起こすため不採用とし、`strata-RX7800XT` は `mix-s`（`12.437 GiB`）を正本とする。
- **GitHub Actions ワークフロー（Wave 4 移植スコープ外）**:
  - Wave 4 上流 XeStrata 移植では MCP push 制限および責務分離のため、既存の `.github/workflows/` 配下ワークフローファイル（`rx7800xt-invariants.yml`, `intel-runner.yml` 等）を変更しない。

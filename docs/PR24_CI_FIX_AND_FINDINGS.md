# PR #24 CI 失敗原因の調査結果・修正内容・実機向け残課題まとめ

<!-- docs-status: historical -->
> **履歴 / Historical reference.** PR #24 の調査時点のCI結果と課題。現行CIや未処理PRの状態ではない。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

- **対象 PR**: `pengin0503/strata-RX7800XT` [PR #24](https://github.com/pengin0503/strata-RX7800XT/pull/24)（`docs/reorganize-rx7800xt-blueprint`、**OPEN 維持・未マージ**）
- **調査ベース HEAD**: `360e3f7c447046983f7b70807d6ce7dfe3c63e0a`（147 コミット、17 チェック中 6 PASS / 11 FAIL）

---

## 1. 今回特定した「純粋な実バグ」3 件（CI 直撃＋実機クラッシュ防止）

上流の `check.yml` 失敗ログ・アノテーション・ローカル再実行で特定した、**実機運用でも踏む本物のバグ 3 件**です。

### (1) `app/host/src/components/rx7800xt/Rx7800XtDrawer.tsx` — `IconName` 型エラー（3 箇所）→ **PR #24 へ修正コミット済み**
- **影響 CI**: `Linux / host typecheck + test + build`、`Windows / host typecheck + test + build`、`macOS / host typecheck + test + build`（計 3 ジョブ）
- **原因**: `app/host/src/components/ui.tsx` の `IconName` ユニオン型に存在しない `"sparkles"`（L457, L593）と `"rotate-ccw"`（L515）が指定されており、`tsc --noEmit` が失敗していた。
- **修正**: `"sparkles"` → `"bolt"`、`"rotate-ccw"` → `"refresh"` に変更。
- **ローカル検証**: `cd app/host && npm run typecheck` **0 errors PASS**、`npm run build` **PASS**、`node --test tests/rx7800xt-drawer-ultra-ui.test.mjs` **3/3 PASS**。

### (2) `terminal/serve/server_parts/core.py:36` — `Detokenizer.feed()` の `\ufffd` 欠落バグ → **PR #24 へ修正コミット済み**
- **影響 CI**: `Linux / Python terminal/serve/`、`Windows / Python terminal/serve/`（`test_hy4_flash.py::test_reasoning_budget_closes_the_hy4_flash_marker` 等）
- **原因**: `if text.endswith("\ufffd"):` の Unicode 置換文字が欠落して `if text.endswith(""):` になっていた。Python では `str.endswith("")` が常に `True` を返すため、`Detokenizer` がフォールバック経路で 1 文字も出力せず空文字 `""` を返し続けていた。
- **修正**: `if text.endswith("\ufffd"):` へ復元（ASCII エスケープ記法で再発防止）。
- **ローカル検証**: `pytest terminal/serve/test_hy4_flash.py` **41/41 PASS**、`pytest tests/test_core_thinking_budget_v2_wiring.py` **7/7 PASS**。

### (3) `terminal/serve/server.py` — `import random` 欠落による HTTP 500 クラッシュ → **実機（agy）側で 1 行適用推奨**
- **影響 CI**: `Linux / Python terminal/serve/`、`Windows / Python terminal/serve/`（`test_hy4_serve_e2e.py`、`test_inkling_e2e.py` 等で大量の 500 エラー）
- **原因**: `terminal/serve/server.py` の 1480 行目で `random.SystemRandom().randrange(1, 2**31)` を呼んでいるにもかかわらず、ファイル冒頭に `import random` が存在しなかった（`rx7800xt-opt` ベースからの欠落）。`temperature > 0` かつ `seed=None` の通常リクエストで `NameError: name 'random' is not defined` を起こして API サーバーが 500 を返す。
- **ローカル検証**: `import random` を 1 行追加した状態で `terminal/serve/` の主要 10 テストファイル（`test_detok.py`, `test_hy4_flash.py`, `test_hy4_serve_e2e.py`, `test_inkling_e2e.py` 他）が **122 passed, 6 skipped, 0 failed**。
- **実機での 1 行適用コマンド**（`server.py` は 644 KB のため実機 git から直接コミットするのが安全）:
  ```bash
  python3 -c 'p="terminal/serve/server.py"; s=open(p).read(); assert "import queue\nimport re\n" in s; open(p,"w").write(s.replace("import queue\nimport re\n","import queue\nimport random\nimport re\n",1))'
  git diff terminal/serve/server.py
  ```

---

## 2. HIP-only RX 7800 XT フォーク特有の残存 CI 失敗（構造的乖離）

ローカル実行（`tools/check`）で判明した通り、残りの失敗の大多数は **コード不具合ではなく、HIP-only RX 7800 XT 専用フォークとして削除したディレクトリを上流 `check.yml` のテストが参照していること** が原因です。

### (A) `Python terminal/tools/`（2,018 passed / 90 failed の内訳）
- **約 80 件以上が削除済みディレクトリ参照（`FileNotFoundError` / `ModuleNotFoundError`）**:
  - `engine/sycl/`（`setup_intel.py`, `CMakeLists.txt`, `iq2xs_host_tables_*`, `server_intel.py`, `strata-sycl.sh` 等）
  - `engine/metal/`（`setup_mac.py`, `resource_path.h`, `iq_host.cpp` 等）
  - `engine/src/image/vae/wan_vae.cu` / `engine/src/image/dit/dit_gemm.cu`（`test_qimage.py`, `test_sdcpp_vae.py`, `test_sdcpp_dit.py`, `test_dit_rope.py`, `test_qi21_*.py`）
  - ※ すでに `terminal/tools/test_xe_telemetry.py` には `'engine/sycl/serve/xe_telemetry.py is omitted in HIP-only RX 7800 XT checkout'` の skip ガードが入っている。同様の skip ガード（または `check.yml` 側での除外）を揃えると `py-tools` はほぼ全緑になる。
- **削除ディレクトリ以外の個別差分（要確認）**:
  - `test_quant_header.py`: `python tools/gen_quant_header.py` による生成物とのヘッダコメント差分。
  - `test_iq_pack.py`: `V31HeaderOnlyLayoutTests` での `AttributeError: 'Model' object has no attribute 'files'`。
  - `test_qwen4_intake.py`: `SyntheticSets.test_an_unknown_pre_tokenizer_is_case_c`（`qwen4` pre-tokenizer が Case `A` 判定になっている）。

### (B) `Python tests/`（非 TUI 449 passed / 0 failed）
- `tests/` 直下の RX 7800 XT テスト群を含む非 TUI テストは **449 passed, 4 skipped, 0 failed** で全 PASS。
- 残りは `tests/terminal/`（Textual TUI テスト）配下の失敗のみ。

### (C) `Windows / cpu CMake preset (MSVC)`
- `Linux / cpu CMake preset` は **PASS** 済み。
- Windows MSVC（`/W4 /WX /permissive-`）のみ約 4 分半で失敗しているため、次回の実機 Windows 環境または Actions アーティファクト（`check-windows-0` の `cmake-cpu.log`）で MSVC 固有の警告・リンクエラーを確認する。

---

## 3. 実機（Ubuntu 24.04.5 LTS + ROCm 10.2 / agy）向けの補足メモ

1. **まず実機側で `git pull` + `server.py` の `import random` 1 行修正を取り込む**
   - 特に `core.py`（`Detokenizer`）と `server.py`（`import random`）は API サーバー実運用で直撃するバグだったため、高速化テストの前に取り込むことを強く推奨。
2. **ROCm 10.2 のオープンソース改造はフルビルド（約 200 GB）を回避**
   - `/opt/rocm/core-10.2` は絶対に上書きしない。
   - 改造する `.so`（`libhipblaslt.so` や `libamdhip64.so` 等）は `~/rocm-custom/lib/` に隔離ビルドし、Strata 起動時のみ `LD_LIBRARY_PATH=~/rocm-custom/lib:$LD_LIBRARY_PATH` で差し替える。
   - 改造着手前に必ず無改造 ROCm 10.2 上で `rocprofv3` を回し、ボトルネック（カーネル起動レイテンシ / GEMM タイル / DDR5↔VRAM SDMA）を実測してから 1 層だけ狙い撃ちする。
3. **RX 7800 XT 独自 CI（`Tier S/A/B & Invariants`、`ubuntu-24.04`、`windows-2022`）はすべて緑**
   - `engine/src/split/` および `engine/src/inkling2/` は無変更、厳格な Dual-OS 分離と 0-SSD 不変条件はすべて維持済み。

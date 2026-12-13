# RX 7800 XT Ubuntu Desktop & `--serve` 配線マップ（エージェント向け実装設計リファレンス）

- **最終更新**: `2026-12-10`
- **用途**: `agy`（Neon）が Ubuntu デスクトップアプリ（`app/host/`）および `--serve`（`terminal/serve/`）の残り接続作業を行う際、巨大ファイル（`store.ts` 150 KB、`server.py` 659 KB）を総当たりせずに**該当ファイル・該当シンボルへ直行**するための配線地図。

---

## 1. PR #25（`feat/phase-c-stage4-hardware-free`）で配線済みの範囲

PR #25（最新 HEAD `60e7b43f`）マージ後、以下はすでに実装・テスト済み（`app/host/src/lib/store.ts` は PR #25 では未改変のため、イベント受信配線は §2 で実施）：

| レイヤ | ファイル | 実装済み内容 |
| --- | --- | --- |
| **Bridge / 永続化** | `app/host/src/lib/mixServeDesktopBridge.mjs`（+ `.d.mts` / `.d.ts`） | Ubuntu 既定 OS プロファイル、`mix-s` 実測重み `12.437 GiB` 基準の VRAM 予算、思考上限スライダー（`256–4096 step 128`）・温度スライダー（`0.00–1.20 step 0.05`）・`+512`/`2x` 延長、`alwaysShowMixBar` 永続化、前回モデル保存（`saveLastLoadedModel` / `loadLastLoadedModel` / `clearLastLoadedModel`） |
| **入力欄バー** | `app/host/src/components/rx7800xt/Rx7800XtMixDesktopBar.tsx` | 入力欄上部に展開される設定バー、トグルボタン（`Rx7800XtMixBarToggleButton`）、再ロードトリガー（`onApplyConfig` は `useRef` 経由で再描画ループ防止済み） |
| **思考パネル** | `app/host/src/components/rx7800xt/Rx7800XtThinkingPanel.tsx` | 折りたたみ可能な `<think>` パネル、ライブ思考トークン数、`+512`/`2x` 延長アクション |
| **送信ボタン横マウント** | `app/host/src/components/rx7800xt/Rx7800XtContextRing.tsx` | `ComposerControls.tsx` 経由で `DictationControl` / 送信ボタン横にすでにマウント済み。`Rx7800XtMixBarToggleButton` と `Rx7800XtMixDesktopBar` を内包し、`strata:rx7800xt-mix-config` / `strata:rx7800xt-reload-model` カスタムイベントを送出 |
| **`--serve` アダプタ & ゲートツール** | `terminal/serve/mix_serve_adapter.py`, `tools/phase_c_gate_checker.py`, `tools/BENCH-PHASE-C-WAVE8-11-LINUX.sh` | `strata-mix --serve` 起動計画・動的 prefill chunk、`pgmajfault_delta == 0` 含む 0-SSD ゲート、OS プロファイル別名解決、Q5_1 PLE 既定ベンチスクリプト、単体・パリティテスト群 |

---

## 2. 残りの Ubuntu Desktop 最終接続（3 箇所）

### 2.1 前回ロードしたモデルの自動記憶＆再ロード受信（+ `store.ts` リスナ接続）
- **対象ファイル**:
  - `app/host/src/components/NativeModels.tsx`（49 KB — モデル選択画面からのロード起点）
  - `app/host/src/components/ChatModelPicker.tsx`（12 KB — チャット画面ピッカーからの切替起点）
  - `app/host/src/lib/store.ts`（150 KB — `strata:rx7800xt-mix-config` / `strata:rx7800xt-reload-model` 受信先）
  - `app/host/src/screens/Models.tsx`（10 KB） / `app/host/src/screens/ModelRun.tsx`（40 KB）
- **接続仕様**:
  1. モデルロード成功時に `saveLastLoadedModel({ path, name, plePath, format, loadedAt })` を呼び出して永続化する。
  2. アプリ起動時または再ロードボタン押下時に `loadLastLoadedModel()` を参照し、毎回ファイル選択ダイアログを開かずワンクリックで再ロードできるようにする（存在しないパスなら静かにクリアしてモデル選択画面へフォールバック）。

### 2.2 `<think>` 折りたたみパネルの実メッセージ表示への接続
- **対象ファイル**: `app/host/src/components/ReasoningBlock.tsx`（4.2 KB）
- **接続仕様**:
  - 既存の思考表示ブロックを `Rx7800XtThinkingPanel` でラップ（または置換）し、思考トークン進捗と `+512` / `2x` 延長コールバックを `store.ts` 経由で接続する。

### 2.3 Ubuntu `.desktop` ランチャー
- **対象**: `tools/LAUNCH-TAURI-DESKTOP-LINUX.sh` を `Exec=` とするユーザーローカル `~/.local/share/applications/strata-rx7800xt.desktop` 生成手順またはインストーラスクリプト連携。

---

## 3. `--serve` 層（`terminal/serve/`）モジュール分割マップ

`terminal/serve/server.py`（659 KB）を丸ごと読まずに済むよう、`server_parts/` の責務と修正点を整理：

| ファイル | サイズ | 責務 / 修正ポイント |
| --- | --- | --- |
| `terminal/serve/server.py` | 659 KB | エントリ・リクエストディスパッチ本体。**即時修正**: `import random` 欠落（`temperature > 0 && seed is None` で HTTP 500） |
| `terminal/serve/server_parts/engines.py` | 63 KB | エンジン子プロセス起動・ライフサイクル管理（PR #25 の `mix_serve_adapter.py` を接続する主戦場） |
| `terminal/serve/server_parts/http_api.py` | 51 KB | HTTP ルーティング・SSE ストリーム |
| `terminal/serve/server_parts/core.py` | 46 KB | スロット・キュー・会話状態管理 |
| `terminal/serve/server_parts/base.py` | 17 KB | 共通基底・定数・型 |
| `terminal/serve/server_parts/openai_api.py` | 14 KB | `/v1/chat/completions` 変換層 |
| `terminal/serve/server_parts/anthropic_api.py` | 2.2 KB | Anthropic 互換 API 変換層 |
| `terminal/serve/thinking_budget_v2.py` | 47 KB | 思考トークン上限・`<think>` 強制クローズ制御 |
| `terminal/serve/entropy_spec_coscheduler.py` | 39 KB | エントロピー連動の投機復号スケジューラ |
| `terminal/serve/oomd_pacer.py` | 30 KB | VRAM/RAM 圧迫時のペーシング（0-SSD 維持の要） |

---

## 4. `engine/src/mix/`（保護パス）との境界

- `engine/src/mix/` は `mix_main.cpp`（83 KB）、`mix_mtp_drafter.hpp`（34 KB）、`mix_auto_sam.hpp`（6.2 KB）の **3 ファイルのみ**で構成されている。
- **保護ルール**: これらは実測検証済みカーネル群のため事前合意なく改変せず、`--serve` プロトコルアダプタや Prefill/GDN/MoE 拡張は `terminal/serve/` および `engine/src/prefill/`・`core/`・`spec/` 側で設計・検証する。

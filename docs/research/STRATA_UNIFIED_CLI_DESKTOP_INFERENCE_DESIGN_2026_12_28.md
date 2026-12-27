# Strata CLI / Desktop 推論基盤 一本化設計書 (`rx7800xt-opt`)

- **作成日**: 2026-12-28
- **対象リポジトリ / ブランチ**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`)
- **対象環境**: Ubuntu 24.04.5 LTS / ROCm 10.2 / AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM) + Ryzen 7 9700X (iGPU `gfx1036`)
- **目的**: CLI（Python）と Desktop App（Tauri + Node.js）で二重化している推論起動・環境変数・モデル判定・HTTP ラッパーを段階的に一本化し、新モデル追加と RX 7800 XT 最適化の保守・拡張コストを大幅に削減する。

## 1. 現状の課題と重複マップ

現状では最下層の C++ 推論エンジンは共有されているものの、その上層が CLI と Desktop で分裂しており、**Desktop UI → Node.js Host → Python (`serve/server.py`) → C++ エンジン** の 3 段ホップと複数経路の重複が発生している。

| 層 | CLI / Python 側 | Desktop / Node.js 側 | 問題点 |
| :--- | :--- | :--- | :--- |
| **モデル判定・メタデータ** | `terminal/strata_control/models.py`, `custom_models.py`, `terminal/serve/*_kind.py` | `app/host/server/native-control.mjs`, `model-providers.mjs`, `app/host/src/lib/custom-models.ts` | 新ファミリー追加のたびに 4〜5 ファイルへ同じ分岐を複製する必要がある |
| **起動・環境変数注入** | `terminal/strata_cli/launch/runner.py`, `terminal/strata_control/setup_config.py`, `vram_fit.py` | `app/host/server/native-control-spawn.mjs`, `rx7800xt/linux-spawn-optimizer.mjs`, `desktop-engine-bridge.mjs` | `STRATA_VRAM_CAP_MIB` や `LINUX_ROCM_RX7800XT_DEFAULTS` が両側に分散し、挙動ズレの原因になる |
| **独自バイパス起動** | `serve/server.py` 経由のみ | `app/host/server/glimmer-launcher.mjs` (`strata-glimmer --serve` 直接起動) | モデルによって `serve/server.py` を通る経路と直結経路が混在する |
| **推論前後ラッパー** | `terminal/serve/server_parts/{chat_api,http_sampling,core,engines}.py` | `app/host/server/inference.mjs`, `index-turns.mjs`, `rx7800xt/{radix-prefix-cache,prefix-kv-cascade,sse-guard}.mjs` | SSE 制御・サンプリング・速度計測・プレフィックス管理が二重化している |
| **パッケージ/ソース分岐** | Python 直接実行 | ソース起動は `serve/server.py` 直接 `spawn`、パッケージ版は `strata_mcp.py` JSON-RPC | 開発時とパッケージ版で起動コードパスが異なる |

## 2. ターゲットアーキテクチャ（最終形）

最終的に **Single Source of Truth（単一定義）** と **Single Inference Daemon（単一推論デーモン）** へ収束させる。

1. **単一データ定義 (`configs/`)**
   - `configs/model_registry.json`: 対応 GGUF アーキテクチャ（`plamo3`, `glimmer`, `hy4`, `inkling`, `qwen` 等）、表示名、デフォルトサンプリング、停止トークン、コンテキスト・KV 要件を一元定義。
   - `configs/rx7800xt_runtime_env.json`: RX 7800 XT (`gfx1101`) Linux ROCm 10.2 の既定環境変数、Headless (`15,872 MiB`) / Display (`15,360 MiB`) VRAM キャップ、安全フラグ（`STRATA_KV_FP8=0`, `STRATA_HIP_GRAPH=1` 等）を一元定義。
2. **単一推論デーモン（C++ ネイティブ OpenAI 互換 API）**
   - `engine/src/kfd_native/kfd_http_server.hpp` や `strata-glimmer --serve` の設計を全ファミリー共通の軽量 HTTP/SSE サーバーへ拡張し、`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/status`, `/health` を C++ エンジンが直接提供する。
3. **Thin Client 化（CLI / Desktop 共通）**
   - **Desktop App (`app/host/server/`)**: UI 表示・会話保存・ユーザー設定・単一デーモンへの HTTP/SSE クライアントに専念し、推論ロジックや環境変数ハードコードを持たない。
   - **CLI (`terminal/strata_cli/`)**: 同じ単一デーモンの起動・状態確認・API 呼び出しのみを行う。

## 3. 段階的移行ロードマップ（Phase 1〜3）

既存機能を壊さずに進めるため、3 段階で移行する。

### Phase 1: モデル定義・RX 7800 XT 環境変数の SSOT 化（最小リスク）
- **対象**: `configs/model_registry.json`, `configs/rx7800xt_runtime_env.json` を新設。
- **変更内容**:
  - Python 側（`terminal/strata_control/models.py`, `setup_config.py`, `terminal/serve/server_parts/http_sampling.py`）と Node.js 側（`app/host/server/native-control-spawn.mjs`, `model-providers.mjs`, `desktop-engine-bridge.mjs`）が、ハードコードの代わりに上記 2 つの JSON を読み込むように変更する。
  - フロントエンド（`app/host/src/lib/custom-models.ts`）はホスト API 経由またはビルド時インポートで同じレジストリを参照し、`"unsupported by Strata"` の判定ズレを根絶する。
- **完了条件**: 新規アーキテクチャ追加時の変更箇所が「C++ 実装 + `model_registry.json`」のみになり、既存の Python / Node / C++ テストがすべて PASS すること。

### Phase 2: 起動・ライフサイクル管理の一本化
- **対象**: `app/host/server/native-control.mjs`, `glimmer-launcher.mjs`, `terminal/strata_cli/launch/runner.py`, `terminal/strata_control/`。
- **変更内容**:
  - モデルの起動・停止・リロード・ヘルスチェック・VRAM キャップ適用を単一のランタイムコントローラ（例: `strata-runtime` サブコマンドまたは統一ローカル管理デーモン）に集約する。
  - Desktop 側のソース起動分岐（直接 `spawn`）と `glimmer-launcher.mjs` の個別管理を共通インターフェース（モデル種別に応じた統一アダプタ）へ統合する。
  - CLI と Desktop でまったく同じ起動コマンド・環境変数・ログ形式・VRAM ガードを通るようにする。
- **完了条件**: CLI 起動と Desktop UI 起動で、最終的なプロセス環境変数・VRAM キャップ・ヘルスチェック結果が 100% 一致すること。

### Phase 3: C++ エンジン直結 HTTP/SSE 化と Python 中間層の段階的廃止
- **対象**: `engine/src/program/generate.cpp`, `engine/src/kfd_native/kfd_http_server.hpp`, `terminal/serve/server.py`, `app/host/server/inference.mjs`。
- **変更内容**:
  - 約 1.9 MB に肥大化している `engine/src/program/generate.cpp` をファミリー別ランナー（`glimmer`, `qwen35`, `plamo3`, `inkling2` 等）と共通 HTTP/SSE フロントエンドへ分割する。
  - `kfd_http_server.hpp` ベースのゼロ依存 POSIX HTTP/1.1 + SSE サーバー（マルチターン Prefix KV 再利用・テレメトリ `/v1/status` 込み）を全ファミリーの標準サービング口にする。
  - Python 側の `terminal/serve/server.py` と Node.js 側の重複ストリーミング/キャッシュ層を段階的に縮退・廃止し、**UI / CLI → C++ エンジン** の 1 ホップ構成へ移行する。
- **完了条件**: 主要モデル（Muse Glimmer 1.5, Qwen4 35B A3B, PLaMo 3 Translate 等）が Desktop UI / CLI 双方から 1 ホップで動作し、TTFT・スループット・マルチターン会話が既存ベースラインと同等以上であること。

## 4. 守るべき不変条件・検証ゲート

各フェーズの実装・マージ時は以下を必須ゲートとする。

1. **RX 7800 XT ハードウェア制約**: `SWAP=(0,0)`、Headless `15,872 MiB` / Display `15,360 MiB` VRAM キャップ厳守、`0 B` scratch、`LDS <= 32,768 B`、Wave32 (`-mno-wavefrontsize64`)。
2. **精度・品質ガード**: すべての推論出力で `ΔKLD <= 0.005`（ハード上限 `0.006`）、Needle `3/3`、マルチターン Prefix 再利用時の決定論的一致を維持。
3. **Desktop App UI 第一**: Desktop UI 上でモデル選択・起動・切替が完結し、不要な設定ウィジェットを増やさないこと。
4. **自動テスト**: `tools/ci_hardware_free_all.py`、C++ ユニットテスト、Node/Python 統合テスト、および関連する Lean 4 形式検証（`0 sorry`）の通過。

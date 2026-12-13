# Tauri Rust Backend（`app/desktop/`）& CLI Launcher（`terminal/strata_cli/launch/`）マップ

- **最終更新**: `2026-12-10`
- **用途**: `agy`（Neon）が Ubuntu デスクトップアプリ本体（Rust / Tauri）や CLI ランチャーを調査・改修する際のファイル座標地図。

---

## 1. `app/desktop/src-tauri/src/`（Tauri Rust バックエンド）

| ファイル / パス | サイズ | 役割 |
| --- | --- | --- |
| `rx7800xt/` | dir | **RX 7800 XT 専用 Rust モジュール群**（最優先確認先） |
| `main.rs` | 78 KB | Tauri コマンド登録・アプリ起動エントリ・ウィンドウ/トレイ制御 |
| `supervisor.rs` | 32 KB | バックエンドエンジン子プロセスの監視・再起動制御 |
| `updater.rs` | 31 KB | アプリ更新機構 |
| `desktoplog.rs` | 29 KB | デスクトップログ収集・診断出力 |
| `shell.rs` | 21 KB | シェル・ファイル/外部起動ブリッジ |
| `fontguard.rs` | 15 KB | フォント描画ガード |
| `recovery.rs` | 12 KB | 異常終了時のリカバリ制御 |
| `renderer_choice.rs` | 5 KB | WebView / GPU レンダラ選択（Linux WebKitGTK 挙動確認先） |
| `identity.rs` | 3.7 KB | アプリ識別子・単一インスタンス管理 |

---

## 2. `app/desktop/scripts/`（パッケージング・E2E テスト）

- **Ubuntu / Linux 向け**: `repack-appimage.sh`, `appimage_elf.py`, `fetch-node.sh`, `flatten-pnpm.mjs`, `stage-control.py`, `stage-harness.mjs`
- **Desktop E2E テスト**: `ui-flows.mjs`（60 KB）, `installed-flow.mjs`（24 KB）, `local-gguf-e2e.mjs`, `first-run-ui.mjs`, `cards-e2e.mjs`, `pics-e2e.mjs`, `vision-e2e.mjs`
- **他 OS 専用（Ubuntu では通常対象外）**: `make-dmg.sh`（macOS）, `fetch-node.ps1`（Windows）

---

## 3. `terminal/strata_cli/launch/`（CLI ランチャー層）

- **大容量ファイル目安**: `runner.py`（**229 KB**）, `screens.py`（**128 KB**）, `cmd.py`（**80 KB**）, `catalog.py`（**50 KB**）
- **主要補助ファイル**: `app.py`（37 KB）, `settings.py`（30 KB）, `harness.py`（27 KB）, `library.py`（27 KB）, `access.py`（24 KB）, `modelstate.py`（22 KB）, `monitor_ext.py`（22 KB）, `adopt.py`（20 KB）, `params.py`（12 KB）, `widgets.py`（11 KB）, `custom.py`（9 KB）, `check.py`（8 KB）, `store.py`（6 KB）

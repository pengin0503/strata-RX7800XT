# PC（`agy`）外部コンテキスト統合ハブ（`docs/agy/`）

- **最終更新**: `2026-12-10`
- **目的**: PC 側の `agy` がこれまで外部コンテキスト（記録・引き継ぎ用 MD）として使っていたファイルをすべて特定し、**既存パスを壊さず（移動・削除せず）に `docs/agy/` から一元参照**できるようにする。

---

## 1. 特定された PC 側の既存外部コンテキスト MD 一覧（既存パス維持）

| パス | サイズ | 役割（これまで PC 側で記録していた内容） |
| --- | --- | --- |
| `docs/MIX1_OPT_LOG.md` | 12.6 KB | **`strata-mix` 最適化の主外部コンテキストログ**（実測推移・設計メモ） |
| `docs/AGY_LAST_HANDOFF.md` | 10.2 KB | **直近セッションの引き継ぎ状態**（環境状態・残件） |
| `docs/NEXT_ACTION.md` | 11.1 KB | **次アクション記録**（着手予定の整理） |
| `docs/RX7800XT_MEASURED_LEDGER.md` | 47.1 KB | **実測台帳 & Dead End 正本**（全採用／不採用の根拠） |
| `PROGRESS.md`（ルート直下） | 55.0 KB | **累積進捗ログ**（全フェーズの時系列記録・末尾に最新エントリ） |
| `docs/RESEARCH_RUNS.md` | 5.2 KB | **リサーチ実行ログ** |
| `docs/TERMINAL_TELEMETRY_FIELDS.md` | 15.9 KB | **公式テレメトリフィールド定義書**（`M1`–`M12` 計測の一次仕様） |

---

## 2. `docs/agy/` 側の外部コンテキスト運用（compact 継続運用向け）

- **最軽量ライブ状態（1.2 KB）**: `docs/agy/LIVE_STATE_SNAPSHOT.json` — compact を重ねてもブレない最小チェックポイント。
- **新規メモ追記先（任意）**: `docs/agy/SESSION_EXTERNAL_CONTEXT.md` — Phase C 以降の自由な外部メモ・実測気づき・LoRA 実験ログを `docs/agy/` 配下にまとめたい場合の追記専用ファイル（既存の `MIX1_OPT_LOG.md` 等と併用可）。
- **機械可読エントリーポイント**: `docs/rx7800xt_agent_manifest.json` — 上記すべてへのリンクを保持。

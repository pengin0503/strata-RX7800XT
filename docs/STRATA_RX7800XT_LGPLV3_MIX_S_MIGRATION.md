# `strata-RX7800XT` へのリネーム・GNU LGPL v3 移行・`mix-s` 統合ガイド

<!-- docs-status: historical -->
> **履歴 / Historical reference.** 移行時点の作業手順と由来。ライセンス正本は現行NOTICEと各ファイルの表記。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

本ドキュメントは、本フォークを `pengin0503/strata-RX7800XT` として **GNU LGPL v3 (or later)** へ移行し、`MistVVK/XeStrata` の **`mix-s`（12.44 GiB, FWHT128 + L=12 トレリス量子化）** を合法的かつクリーンに統合するための手順書である。

## 1. ライセンス整合性（MIT + GNU LGPL v3）

- upstream Strata（MIT）および `ggml`/`llama.cpp`（MIT）は許容型ライセンスであり、**元の著作権表示・MIT ライセンス文を保持したまま** GNU LGPL v3 (or later) の結合成果物へ組み込むことができる（[MistVVK/XeStrata](https://github.com/MistVVK/XeStrata) と同一の法的構成）。
- 移行時にリポジトリ直下へ配置する必須ファイル：
  1. `COPYING.LESSER`（GNU LGPL v3 全文）
  2. `COPYING`（GNU GPL v3 全文 — LGPL v3 が参照するため必須）
  3. `NOTICE`（upstream Strata / `ggml` / `llama.cpp` の MIT 表記の維持、および ROCm / HIP / AMD 数学ライブラリ・OS ランタイムとのリンクに関する GPL v3 Section 7 追加許可）
  4. 既存の `LICENSE`（upstream MIT）は削除せず `LICENSE.MIT-UPSTREAM` 等として保持する。
- **トレードオフ**: LGPL v3 コードを取り込んだコミットは、MIT の upstream Strata 本家へそのまま PR 逆輸入できなくなる（`strata-RX7800XT` 独自フォークとして進化させる前提であれば問題なし）。

## 2. リポジトリ名変更（`Strata` → `strata-RX7800XT`）

GitHub MCP にはリポジトリリネーム API が存在しないため、GitHub Web UI で 10 秒で完了する：

1. `https://github.com/pengin0503/Strata/settings` を開く。
2. **General → Repository name** を `strata-RX7800XT` に変更して **Rename** を押す。
3. GitHub が旧 URL（PR #24 や既存の `git remote` を含む）を自動リダイレクトするため、既存のブランチ・PR・ローカル作業ディレクトリは壊れない。
4. 必要に応じてローカルで `git remote set-url origin https://github.com/pengin0503/strata-RX7800XT.git` を実行する。

## 3. `mix-s`（12.44 GiB）導入ロードマップ

1. **ライセンスファイル追加（PR #24 マージ後または専用コミット）**: `COPYING.LESSER` / `COPYING` / `NOTICE` を配置し、リポジトリライセンスを `LGPL-3.0-or-later` へ切替。
2. **`.mix` ローダー & `FWHT128 + L=12` トレリス復号カーネルの統合**: `MistVVK/XeStrata` から `.mix` コンテナ読み込みおよび `gfx1101`（RDNA 3）向け HIP 復号パスを取り込み、`mix-s`（12.44 GiB）を標準プリセット化。
3. **RX 7800 XT 実測 A/B ゲート**: Ubuntu 24.04 ROCm 10.2（Headless `15,872 MiB`）および Win11 WDDM（`14,848 MiB`）で `mix-s` の実効 `tok/s` と 0-SSD 不変条件を検証し、既存の `gsq-iq3_s` / `strata-compact` と比較記録する。

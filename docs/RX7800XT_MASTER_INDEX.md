# 技術・証拠の索引（作業の優先順位ではない）

現行の作業再開は [AGENTS.md](../AGENTS.md) と [NEXT_ACTION.md](NEXT_ACTION.md) の2つだけ。この索引は選択済みタスクの調査・測定時に使います。[利用者向け資料](README.md) は別です。

| 調べること | 根拠・入口 |
| --- | --- |
| 実機の速度・品質・容量 | [測定台帳](RX7800XT_MEASURED_LEDGER.md)（モデル、日付、フラグで検索）・[測定生データの索引](bench-results/README.md) |
| 不採用・再試行の条件 | [棄却実験](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md)（対応する機構のみ照会） |
| 計画から実装・実機測定を区別 | [実験プロトコル](ARCHITECTURE_EXPERIMENT_PROTOCOL.md)・[共通化設計](MODEL_DEDUP_ARCHITECTURE.md)・[目標の経緯](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md) |
| GPU演算・配置・量子化 | [KFD](KFD_RX7800XT.md)・[2GPU](KFD_2GPU_RELAY.md)・[量子化](QUANTS.md)（上流含む）・[Glimmer 1–35](research/RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md)・[36–47](research/RX7800XT_GLIMMER_PORTS_36_47.md)・[R20共通配置](research/RX7800XT_RTX3060_COMMON_R20_ARCHITECTURE_2027_01_01.md)・[研究](research/) |
| 新規GGUF / 外部エンジン | [Desktop汎用実行](GENERIC_GGUF_DESKTOP_TARGET.md)・[Nano重みなしの実機検査](NEMOCHONK_BOARD_NO_WEIGHTS.md)・[v0.2.48の移植記録](STRATA_V0248_RX.md) |
| 実際のコード | [engine](../engine/)・[tools](../tools/)・[terminal](../terminal/)・[app/host](../app/host/)・[tests](../tests/) |
| 完了済み・過去の状態 | [旧ランブック](NEXT_ACTION_ARCHIVE_2027_01_01.md)・[履歴](history/README.md)・[旧AGY資料所在](ARCHIVE_AGY_LEGACY_BRIEFS.md)・[過去の設計所在](ARCHIVE_RX7800XT_HISTORICAL_LOGS.md)・[旧マスター索引全文](https://github.com/pengin0503/strata-RX7800XT/blob/827ae83a4657265b32a77f24fba5db3cf42eda29/docs/RX7800XT_MASTER_INDEX.md) |
| 過去のOS・実機手順 | [Linux旧検証](AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md)・[Session 11](SESSION11_MASTER_RUNBOOK_JA.md)・[Windows 11](WIN11_ROCM_RX7800XT_RUNBOOK.md)（歴史的再現に限る） |
| 旧機械可読入口 | [マニフェスト互換ポインタ](rx7800xt_agent_manifest.json)。現在の優先順位ではない。 |

## 過去の知見を短く探す

ファイル名・変数・機構・対象モデルを検索して、該当部分だけ確認する。

```bash
# 例:
git grep -n -i -e 'round-yield' -e 'Gen3' -- docs/research docs/RX7800XT_MEASURED_LEDGER.md docs/RX7800XT_REJECTED_EXPERIMENTS_SSOT.md
```

## 文書を更新するとき

- 現在の課題は NEXT_ACTION、環境と運用条件は AGENTS。別の優先順位や状態一覧を作らない。
- 利用手順は対象GPU・エンジン・ビルド経路を明示。実測は機材、モデル、コミット、条件、実行範囲を記録し、未測定を区別する。
- `docs/history/`・`docs/bench-results/` と旧ランブックの固有証拠を保存。パスを廃止する場合は、元のファイルとアンカーが存在するコミットへの固定リンク、またはリポジトリ内の実在する保存先を示す。
- 旧ページの本文とリンクを保ったまま、明らかに終了・置換された手順には冒頭の `<!-- docs-status: historical -->` と履歴用途・現行入口を明記する。日付だけで分類しない。上流の比較資料は上流用と区別し、現行版と混ぜない。
- `python3 tools/check_links.py --anchors` で実在する現行ページと参照先を検査する。文書だけの変更で推論エンジンのフルビルドを要求しない。

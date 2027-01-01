# RX 7800 XT (`gfx1101`) + Ryzen 7 9700X 第 3 段階 最適化調査・設計書 — 旧ページ / ポインタ

<!-- docs-status: historical -->
> **履歴 / Historical reference.** 旧 Stage 3 の統合先を示す履歴ポインタ。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

**作成日（履歴）**: 2026-12-02 / 対象ブランチ: `rx7800xt-opt`（ベース: Strata 0.2.23 / `strata-inkling` 0.1.70） / 対象モデル: Abiray Unbound v3.1 GSQ-RCO IQ3_S + DFlash 2 + KV `fp8` (64K)

> **正本**: 同日・同一モデルで新コミット `2f3de354d` を基準に全体を網羅した [RX7800XT_NEXT_ROADMAP.md](RX7800XT_NEXT_ROADMAP.md) が正本です。旧ページの全固有情報（第 2 段階 `7e2744623` の累計実測と `STRATA_HIP_PROF=2` 内訳、ターゲット A–D のファイル行番号付き設計・期待効果・リスク・実施順）は [RX7800XT_NEXT_ROADMAP.md §7](RX7800XT_NEXT_ROADMAP.md#7-前段-7e2744623-のベースラインと第-3-段階設計旧-stage-3-plan-から統合) へ完全に統合済みです。
>
> **矛盾の解決**: 旧ページは `KSPLITS = 4` → `8` 提案、新レポートは `KSPLITS = 8` → `16` 提案でした。コミットの新旧（`7e2744623` → `2f3de354d`）と現行コードの `KSPLITS=8` を根拠に、新しい側を正本として採用しています（詳細は正本 §7.2）。

外部リンク維持のためファイル名は変更しません。

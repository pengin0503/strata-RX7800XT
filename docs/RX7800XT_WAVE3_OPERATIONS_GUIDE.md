# RX 7800 XT (`gfx1101`) Wave 3 Linux 運用ランブック（Day-1 → Priority 5）— 旧ページ / ポインタ

<!-- docs-status: historical -->
> **履歴 / Historical reference.** 旧 Day-1 Priority 1–5 の統合先。現行キューではない。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

**対象環境（履歴）**: AMD Radeon RX 7800 XT (`gfx1101`) + Ryzen 7 9700X (iGPU `gfx1036` 表示分離) + 32 GB DDR5-5600 / Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`)

> **正本**: 本ランブックの全内容（Dual-OS 厳格分離ルール、Pre-Flight／Day-1 Stage 1–4、31 JPY/kWh 電力・温度サーマルゲート、Priority 5 長文・Needle 3/3、KLD／Needle 回帰ガード、Linux vs Win11 A/B レポート、PR #24 ダッシュボード、関連ドキュメント）は、後続の [RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md) の §1–§5 へ完全に統合済みです。新旧の重複を避けるため本文はポインタへ置換し、外部リンク維持のためファイル名は変更しません。

関連ドキュメント（正本側にも記載）: [`NEXT_ACTION.md`](NEXT_ACTION.md) / [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](AGY_LINUX_COLDSTART_PLAYBOOK.md) / [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md)

# Strata RX 7800 XT + RTX 3060 資料一覧

このフォークは Linux の RX 7800 XT + RTX 3060 向けです。まず [概要・導入・実機実績](../README.md) を参照して、目的に合う資料を選んでください。

## 使う

| 目的 | 手順 |
| --- | --- |
| Desktopを使う・起動できない | [Linux Desktopクイックスタート](DESKTOP_APP_RX7800XT_QUICKSTART_JA.md) |
| GlimmerをCLIで動かす | [KFD単体・ビルド](KFD_RX7800XT.md) / [2-GPU](KFD_2GPU_RELAY.md) |
| SwiftのGGUF、PLE、MTPを準備する | [Swift GGUF](SWIFT_Q4LITE_AB.md) / [HIP＋CUDA](SWIFT_MIXED_NATIVE_CONFIG.md) |
| 新しいGGUFモデル・量子化を試す | [汎用Desktop経路](GENERIC_GGUF_DESKTOP_TARGET.md) / [Nano 95B接続例](NEMOCHONK_DESKTOP.md) |
| iGPU画面出力でVRAMを確保 | [iGPU固定](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md) / [Headless Linux](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md) |
| SSDに明示的にKVを置く | [NVMe KVガイド](KV_DISK_RX7800XT_GUIDE_JA.md)（自動スワップとは別） |

## 測定・技術・開発（必要な範囲だけ）

- 実機結果：[RX7800XT測定台帳](RX7800XT_MEASURED_LEDGER.md)、[生データ索引](bench-results/README.md)、[Swift長文比較](SWIFT_LONG_AB.md)。
- 新規の測定：[実験プロトコル](ARCHITECTURE_EXPERIMENT_PROTOCOL.md)、[一般ベンチマーク手順](BENCHMARK_PROTOCOL.md)。
- 作業再開は [AGENTS.md](../AGENTS.md) と [NEXT_ACTION.md](NEXT_ACTION.md) の2つだけ。詳細は選んだ作業から [技術・証拠の索引](RX7800XT_MASTER_INDEX.md) を開く。
- [研究資料](research/)・[履歴](history/README.md)は参照専用。過去の測定や設計を現在の採用状態とはみなさない。

## 上流Strata参考資料（このフォークのインストーラーではありません）

既存の上流パッケージ/ハードウェア情報を比較用に保持します。This documentation is for version 0.2.24. この版番号は下記の上流リリース資料のものであり、フォークのリリースを表しません。

| 目的 | 参考資料 |
| --- | --- |
| パッケージ導入・更新・ソース | [Install](INSTALL.md) / [Source install](SOURCE_INSTALL.md) / [Docker](DOCKER.md) |
| モデル・量子化・対応マトリクス | [Models](MODELS.md) / [Capabilities (generated)](CAPABILITIES.md) |
| 上流Terminal・外部ツール接続 | [Terminal launch](TERMINAL_LAUNCH.md) / [Terminal reference](TERMINAL.md) |
| GPU別 | [AMD HIP](AMD_HIP.md) / [Strix Halo](STRIX_HALO.md) / [Windows](STRIX_HALO_WINDOWS.md) / [Intel Arc](INTEL_ARC.md) / [Mac](MAC.md) / [Older GPUs](OLDER_GPUS.md) / [Multi-GPU](MULTI_GPU.md) / [Split serving](SPLIT_SERVE.md) |
| 技術・利用状況 | [Troubleshooting](TROUBLESHOOTING.md) / [Safety](SAFETY.md) / [Engine details](DETAILS.md) / [How it works](HOW_IT_WORKS.md) / [KVA](KVA.md) |
| 開発・公開向け | [Contribution](../.github/CONTRIBUTING.md) / [App development](../app/host/README.md) / [Packaging](../tools/packaging/README.md) / [Community benchmarks](COMMUNITY_BENCHMARKS.md) / [AI Setup](AI_SETUP.md) / [AI Reference](AI_REFERENCE.md) / [Media Kit](MEDIA_KIT.md) |

上流のインストール済み `strata launch`、ソースの `setup.sh`、直接エンジンを起動するCLIでは引数が異なります。別の経路のコマンドや測定値をそのまま混用しないでください。

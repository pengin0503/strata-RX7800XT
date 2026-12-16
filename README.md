# Strata RX 7800 XT

Ubuntu 上の **Radeon RX 7800 XT 16 GiB（gfx1101）** 向けに推論を高速化する、[Strata](https://github.com/Niko1221/Strata) の個人用フォークです。開発と検証は **`rx7800xt-opt`** で行っています。一般向けの配布版ではありません。

## はじめに

```bash
git clone --branch rx7800xt-opt https://github.com/pengin0503/strata-RX7800XT.git
cd strata-RX7800XT
bash tools/ROCM-ENV-DOCTOR-LINUX.sh
```

- **CLIで動かす:** [Linuxビルド・実行手順](docs/NEXT_ACTION.md#pre-flight-verification-commands-linux-strata)。Swift用のビルドは `STRATA_GEOMETRY=q4_lite` を指定します。モデル、PLE、MTPは別ファイルです。[Swiftの構成とA/B手順](docs/SWIFT_Q4LITE_AB.md)で組み合わせを確認してください。
- **デスクトップで使う:** [TauriのLinuxビルドスクリプト](tools/BUILD-TAURI-DESKTOP-LINUX.sh)で `.deb` または `.AppImage` を作れます。[画面と自動設定の仕様](docs/STRATA_DESKTOP_AUTOTUNE_RING_DESIGN.md)。
- **長文の速度を比較する:** [短文と32K入力の比較手順](docs/SWIFT_LONG_AB.md)。モデル、出力上限、専門家の配置を揃え、通常生成と投機生成は別々に比較します。

## 対象環境と実測

検証機は Ryzen 7 9700X、32 GB DDR5-5600、ASUS TUF GAMING B650-PLUS WIFI、Ubuntu 24.04.5 LTS、ROCm 10.2。基準モデルは **Qwen4-35B-A3B Swift IQ3_XXS**（ネイティブGGUF、Q8_0 PLE、投機時は対応するMTPと95,324 IDの日本語・コード向け語彙）です。

| 画面出力 | StrataのVRAM上限 |
| --- | ---: |
| RX 7800 XTで画面出力 | 15,360 MiB |
| [iGPUで画面出力し、RX 7800 XTをヘッドレスで使う](docs/ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md) | 15,872 MiB |

OSのスワップと、意図しないSSDへの退避は使いません。意図してSSDに置いたPLEの読み込みは別に計測します。Windows/WDDMは現行の対象外です。RTX 3060（sm_86）を含むLinux CUDAとCPUフォールバックは残していますが、最適化の主対象はRX 7800 XTです。

**実測の目安:** Session 5の短文投機生成は、Code **194.44 tok/s**、日本語 **168.65 tok/s**（各3回の中央値、dGPU画面出力）。通常生成や長文の速度ではなく、後続の変更を含む測定でもありません。構成・比較条件は[実測台帳](docs/RX7800XT_MEASURED_LEDGER.md)に記録しています。

**第一目標（未達）:** 通常生成260 tok/s、投機生成1,000 tok/s、新規8K入力のprefill 12,000 tok/s、ネイティブ1Mコンテキスト。品質と24時間の安定性も同時に求めます。[目標と設計の根拠](docs/research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)。

## 開発と過去の記録

- [作業方針](AGENTS.md) · [次の検証・運用手順](docs/NEXT_ACTION.md) · [CI](https://github.com/pengin0503/strata-RX7800XT/actions)
- [旧MIX1の技術比較](docs/XESTRATA_MIX1_VS_STRATA_RX7800XT_ANALYSIS.md) · [旧README（InklingとWindows時代の実測を含む）](https://github.com/pengin0503/strata-RX7800XT/blob/fc1ffff4f1e65dde305295263ec1568750244a6b/README.md)

## ライセンス

このフォークの結合成果物と独自追加・変更は **LGPL-3.0-or-later**（[NOTICE](NOTICE)・[COPYING.LESSER](COPYING.LESSER)・[COPYING](COPYING)）。上流のStrata、ggml、llama.cpp由来のコードは[元のMITライセンス](LICENSES/MIT.txt)を維持します。XeStrata由来のMIX1コードは **0BSD AND LGPL-3.0-or-later** で、適用範囲は各ファイルのSPDX表記で確認できます。その他の依存関係は個別の通知を参照してください。ROCm等とのリンクに関する追加許可は[NOTICE](NOTICE)に記載しています。

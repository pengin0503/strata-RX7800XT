# Strata RX 7800 XT

**Radeon RX 7800 XTで生成AIモデルをローカル実行する、Ubuntu向けの推論エンジンです。** [Strata](https://github.com/Niko1221/Strata) をベースに、ネイティブGGUFの推論をRDNA 3向けに最適化しています。デスクトップアプリとCLIで使えます。

## 対応環境

| 項目 | 検証した構成 |
| --- | --- |
| GPU | AMD Radeon RX 7800 XT（gfx1101、VRAM 16 GiB） |
| OS・GPUランタイム | Ubuntu 24.04.5 LTS、ROCm 10.2 |
| CPU・メモリ | Ryzen 7 9700X、DDR5-5600 32 GB |
| モデル | Qwen4-35B-A3B Swift IQ3_XXS（ネイティブGGUF） |

Windowsは対象外です。RTX 3060を含むLinux CUDAとCPUの経路もありますが、下の数値はRX 7800 XTのものです。VRAM予算はRX 7800 XTで画面を出す場合15,360 MiB、[iGPUで画面を出してRX 7800 XTを推論専用にする場合](docs/ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md)15,872 MiBです。

## 動かす

```bash
git clone --branch rx7800xt-opt https://github.com/pengin0503/strata-RX7800XT.git
cd strata-RX7800XT
bash tools/ROCM-ENV-DOCTOR-LINUX.sh
```

- **デスクトップアプリ:** `bash tools/BUILD-TAURI-DESKTOP-LINUX.sh` で `.deb` / `.AppImage` を作れます。[ビルドスクリプトの使い方](tools/BUILD-TAURI-DESKTOP-LINUX.sh)
- **CLI:** [Linuxでのビルド・実行手順](docs/NEXT_ACTION.md#pre-flight-verification-commands-linux-strata)。Swiftでは `-DSTRATA_GEOMETRY=q4_lite` を指定します。
- **モデルファイル:** [Swift GGUFと追加ファイルの組み合わせ](docs/SWIFT_Q4LITE_AB.md)。以下の実測は別ファイルのQ8_0 PLEを使用し、投機生成ではSwiftに合うMTPと語彙ファイルも使用しています。モデル本体だけでなく、追加ファイル分の空き容量も用意してください。PLEはSSDに置けます。OSのスワップとは別です。

Mistral 5 Nano 95Bは、対応GGUFを読み込んだllama.cppを[デスクトップのカスタムモデルAPIに接続](docs/NEMOCHONK_DESKTOP.md)して試せます。ネイティブ対応は移植作業中です（gfx1101向けHIPカーネルの検証段階で、実機での動作確認はまだです）。

## RTX 3060を追加する場合（実験的）

Linuxで、RTX 3060にSwiftの先頭層、RX 7800 XTに残りの層と出力を割り当てる[混在GPUの設定手順](docs/SWIFT_MIXED_NATIVE_CONFIG.md)があります。2枚のVRAMは別々に管理され、層の境界だけCPU側の共有メモリを通ります。通常の1枚構成は変わりません。この組み合わせの実機での出力一致・速度は未検証です。初期版はテキスト・直列・投機なしで使います。

## RX 7800 XTの実測

| 条件 | 速度 | 補足 |
| --- | ---: | --- |
| 短いコード、投機あり | **194.44 tok/s** | 出力256トークン、3回の中央値 |
| 短い日本語、投機あり | **168.65 tok/s** | 出力256トークン、3回の中央値 |
| 8K入力 | **4,866.4 tok/s**（入力処理） | fresh prefill、greedy出力8/8 bit一致 |
| 32K入力 | **4,079.5 tok/s**（入力処理）、**130.40 tok/s**（生成） | 文中の情報を取り出す試験で3/3正答 |

いずれもSwift IQ3_XXS、Ubuntu、RX 7800 XTで画面出力。8K・32Kは短文と別の設定での測定です。[測定条件と記録](docs/RX7800XT_MEASURED_LEDGER.md) · [同じ条件で測る手順](docs/SWIFT_LONG_AB.md)

## 開発中の進捗（2026-12-20時点）

上の実測表とは別に、実機検証が完了していない作業も並行して進んでいます。

- **DFlash2投機生成**: 2-bit screened headと `rdna_kq_fused`（T=2..8）をgfx1101向けに実装中です。
- **Wave 1〜4**: dedup／telemetryまわりの累積パッチを投入済みです。有効化条件と実機での効果は検証中です。
- **Mistral 5 Nanoネイティブ移植**: HIPカーネルのgfx1101テストとGGUF shard受け渡しまで進んでいます。実機での生成確認はまだです。
- **形式検証**: 最適化カーネルの契約をLean 4で証明しています（78定理、sorry／axiomなし）。
- **native 1M context**: Needle試験3/3の記録があります。常用設定としての検証はこれからです。
- **CI**: Hardware-Free CIの一部が現在失敗しています（Invariantsは成功）。原因を調査中です。

本流は `rx7800xt-opt` ブランチです。`arch/decode200-*` や `feat/rx7800xt-*-opt` などは実験用ブランチで、内容と状態は各ブランチのコミットを参照してください。

## ライセンス

このフォークの結合成果物と独自の追加・変更は **LGPL-3.0-or-later**（[NOTICE](NOTICE)、[COPYING.LESSER](COPYING.LESSER)、[COPYING](COPYING)）。上流Strata、ggml、llama.cppのコードは[元のMITライセンス](LICENSES/MIT.txt)を維持します。XeStrata由来のMIX1コードの適用範囲は各ファイルのSPDX表記（0BSD AND LGPL-3.0-or-later）を参照してください。

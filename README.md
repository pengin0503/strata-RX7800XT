# Strata RX 7800 XT + RTX 3060 (28 GB 2-GPU)

**AMD Radeon RX 7800 XT（16 GB, `gfx1101`）と NVIDIA RTX 3060（12 GB, `sm_86`）で生成AIをローカル実行する Linux 向け推論エンジンです。** [Strata](https://github.com/Niko1221/Strata) をベースに、AMD のネイティブ KFD と NVIDIA CUDA の異種2-GPU連携を最適化しています。デスクトップとCLIに対応します。

[導入・使い方](#動かす) · [モデルの選び方](#モデル) · [実機測定](#実機測定) · [資料一覧](docs/README.md)

## 対応環境

| 項目 | 検証した構成 |
| --- | --- |
| GPU | RX 7800 XT 16 GB + RTX 3060 12 GB（OCuLink PCIe Gen3 x4） |
| OS・ランタイム | Ubuntu 24.04.5 LTS、AMD KFD Native / ROCm 10.2（HSACOコンパイル・既存HIP経路）、NVIDIA CUDA |
| CPU・RAM | Ryzen 7 9700X、DDR5-5600 32 GB |
| 画面出力 | 9700X iGPU。RX 7800 XT ヘッドレス VRAM 予算 15,872 MiB（[設定方法](docs/ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md)） |

この構成のソースビルド向けです。上流Strataの他環境のパッケージとは別です。実際のVRAM・RAM使用量はモデル、量子化、コンテキストで変わります。

## 動かす

```bash
git clone --branch rx7800xt-opt https://github.com/pengin0503/strata-RX7800XT.git
cd strata-RX7800XT
bash tools/ROCM-ENV-DOCTOR-LINUX.sh
```

- **Desktop:** [Linuxデスクトップ導入・利用手順](docs/DESKTOP_APP_RX7800XT_QUICKSTART_JA.md)。未ビルドの場合は `bash tools/BUILD-TAURI-DESKTOP-LINUX.sh`（[スクリプト](tools/BUILD-TAURI-DESKTOP-LINUX.sh)）。
- **Glimmer CLI:** [ネイティブKFDビルド](docs/KFD_RX7800XT.md#build)、[2-GPU `--gpu2`](docs/KFD_2GPU_RELAY.md)。
- **Swift CLI:** `-DSTRATA_GEOMETRY=q4_lite` を指定して[対応ビルド手順](docs/NEXT_ACTION.md#pre-flight-verification-commands-linux-strata)に従います。

## モデル

| モデル・利用例 | 手順 |
| --- | --- |
| Muse Glimmer 1.5 30B | [1-GPU IQ3_S](docs/KFD_RX7800XT.md) / [2-GPU Q4_K_M](docs/KFD_2GPU_RELAY.md) |
| Qwen4-35B-A3B Swift IQ3_XXS | [GGUFと追加ファイル](docs/SWIFT_Q4LITE_AB.md)、[長文比較](docs/SWIFT_LONG_AB.md) |
| 新モデル・新量子化 | [汎用GGUF Desktop経路](docs/GENERIC_GGUF_DESKTOP_TARGET.md)。ネイティブ未対応時は互換性のある外部エンジンを選べます。 |
| Mistral 5 Nano 95B | [llama.cppによるDesktop接続例](docs/NEMOCHONK_DESKTOP.md)。95Bの実モデルの動作・速度は未検証。 |

上は利用例であり、モデル名のリストによる対応の制限ではありません。実際のGGUF物理形式・演算・利用可能なメモリと実行エンジンにより動作が決まります。Swiftの測定には別のPLE、語彙・MTP、投機生成時のDFlash2 drafterなどが必要です。

## 実機測定

最新の記録（2026-12-31、Swift / RX 7800 XTヘッドレス＋RTX 3060）：約248K入力の処理が **4,067.26 tok/s**（Wave 4F）。256K生成はWave 4E **181.72 tok/s**、Wave 4F **126.49 tok/s**（後者はEOS後の継続を含むため、同じ終了条件での直接比較ではありません）。[測定4E](docs/RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261231-s4e) / [測定4F](docs/RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261231-s4f)。

12月29日の実機測定（Ubuntu / RX 7800 XTヘッドレス + RTX 3060、Gen3 x4）の抜粋。異なるモデルや負荷の速度を直接比較する表ではありません。

| 条件 | 実測値 |
| --- | --- |
| Glimmer Q4_K_M 2-GPU、256K圧縮KV | 生成 **104.59 tok/s**、入力処理 488.93 tok/s、Needle 3/3 |
| Glimmer IQ3_S 1-GPU、RotG4 | 生成 54.46 → **102.22 tok/s**、入力処理 332.37 → 426.33 tok/s |
| Swift IQ3_XXS、2-GPU PLE | 8K入力処理 2,574–2,661 → **2,766 tok/s**、DDR5 RAM 9.70 GiB削減、出力bit一致 |
| Swift DFlash2、1,024出力 C++23 | HIP DF2 **232.14 tok/s** / CUDA DF2 219.76 tok/s、KL 0 |
| Swift 2-GPU、64K / 128K | 64K **117.46 tok/s**、128K **112.26 tok/s**、Bilingual Needle 3/3 |

[測定条件・全記録](docs/RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261229) · [継続計測台帳](docs/RX7800XT_MEASURED_LEDGER.md)。

旧1-GPUのSwift測定（12月17–18日）ではコード投機生成234.73 tok/s、8K入力処理4,866.4 tok/s（単発）、1M入力後の生成62.64 tok/s、Needle 3/3。[当時の全条件・比較表](https://github.com/pengin0503/strata-RX7800XT/blob/ce6f623fd5c69a16a04f80938e58061e32b07c4c/README.md#旧-1-gpu-実測参考アーカイブ2026-12-1718)。これらは新しい量子化や別モデルの速度保証ではありません。

## ライセンス

フォークの追加・変更は **LGPL-3.0-or-later**（[NOTICE](NOTICE)）。上流Strata、ggml、llama.cppのコードは[元のMITライセンス](LICENSES/MIT.txt)を維持します。各ファイルの表記が適用されます。

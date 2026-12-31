# Strata RX 7800 XT + RTX 3060 (28 GB 2-GPU)

**AMD Radeon RX 7800 XT（16 GB, `gfx1101`）+ NVIDIA RTX 3060（12 GB, `sm_86`, OCuLink Gen3 x4）の28 GB 異種2-GPUで生成AIモデルをローカル実行する、Ubuntu専用推論エンジンです。** [Strata](https://github.com/Niko1221/Strata) をベースに、ネイティブGGUF推論をRDNA 3 KFD Native＋CUDA `--gpu2` 異種リレー向けに最適化しています。デスクトップアプリとCLIで使えます。

**Docs navigation:** [AGENTS.md](AGENTS.md) · [docs index](docs/README.md) · [next actions](docs/NEXT_ACTION.md) · [measured ledger](docs/RX7800XT_MEASURED_LEDGER.md) · [KFD 1-GPU](docs/KFD_RX7800XT.md) · [KFD 2-GPU relay](docs/KFD_2GPU_RELAY.md)

| 使いたいモデル | 最初に読む手順 |
| --- | --- |
| Muse Glimmer 1.5 30B（1-GPU IQ3_S / 2-GPU Q4_K_M） | [KFD 1-GPU ビルド・比較](docs/KFD_RX7800XT.md) · [2-GPU `--gpu2` リレー](docs/KFD_2GPU_RELAY.md) |
| Qwen4-35B-A3B Swift IQ3_XXS（28 GB 2-GPU 実機検証済） | [Swift GGUF と追加ファイルの準備](docs/SWIFT_Q4LITE_AB.md)・[実測と再現手順](docs/SWIFT_LONG_AB.md)・[2026-12-29 実測](docs/NEXT_ACTION.md#current-records) |

[本家 v0.2.48 からの移植機能と使い方](docs/STRATA_V0248_RX.md) · 分割 GGUF の準備、API の初回ロード、長文の再利用

## 対応環境

| 項目 | 検証した構成 |
| --- | --- |
| GPU（28 GB 2-GPU） | **AMD Radeon RX 7800 XT（`gfx1101`、16 GB、Wave32、LDS ≤ 32,768 B、ROCm 10.2 / KFD Native）** + **NVIDIA RTX 3060（`sm_86`、12 GB、OCuLink Gen3 x4、`--gpu2` CUDA FFN/PLE/DFlash2/LM-Head 異種リレー）** |
| OS・GPUランタイム | Ubuntu 24.04.5 LTS（Linux専用）、ROCm 10.2 / KFD Native + CUDA ClosedRM `595.112.07` |
| CPU・メモリ | Ryzen 7 9700X（Zen 5 AVX-512、`gfx1036` iGPU 画面出力）、DDR5-5600 32 GB、OS swap 0 B、意図しない SSD spill 0 B |
| モデル | Muse Glimmer 1.5 30B（IQ3_S / Q4_K_M）、Qwen4-35B-A3B Swift IQ3_XXS（ネイティブGGUF） |

Windows/WDDM・SYCL・Metal・非 `gfx1101` AMD アーキテクチャ・ポータブル x86・C++17 への互換性維持義務はありません。**稼働中の RTX 3060（`sm_86`）CUDA / `--gpu2` / 2-GPU 異種経路は常に保持・最適化します。** 画面出力は Ryzen 7 9700X iGPU（`gfx1036`）に固定しており、RX 7800 XT のヘッドレス VRAM 予算は **15,872 MiB** です（[iGPU 固定手順](docs/ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md)。旧 dGPU 画面出力時は 15,360 MiB）。

## 動かす

```bash
git clone --branch rx7800xt-opt https://github.com/pengin0503/strata-RX7800XT.git
cd strata-RX7800XT
bash tools/ROCM-ENV-DOCTOR-LINUX.sh
```

- **デスクトップアプリ:** `bash tools/BUILD-TAURI-DESKTOP-LINUX.sh` で `.deb` / `.AppImage` を作れます。[ビルドスクリプトの使い方](tools/BUILD-TAURI-DESKTOP-LINUX.sh)
- **Glimmer CLI** は [KFD の実機向けビルド](docs/KFD_RX7800XT.md#build)から始めます。GPU コードの事前コンパイルが必要です。
- **Swift CLI** は [Linux でのビルド・実行手順](docs/NEXT_ACTION.md#pre-flight-verification-commands-linux-strata)に従って `-DSTRATA_GEOMETRY=q4_lite` を指定します。
- **モデルファイル:** [Swift GGUFと追加ファイルの組み合わせ](docs/SWIFT_Q4LITE_AB.md)。以下の実測は別ファイルのQ8_0 PLEを使用し、投機生成ではSwiftに合うMTP・語彙ファイル、DFlash2では別途drafterパックも使用しています。モデル本体だけでなく、追加ファイル分の空き容量も用意してください。PLEはSSDに置けます。OSのスワップとは別です。

Mistral 5 Nano 95Bは、対応GGUFを読み込んだllama.cppを[デスクトップのカスタムモデルAPIに接続](docs/NEMOCHONK_DESKTOP.md)して試せます。ネイティブ対応は準備中です。

## 28 GB 2-GPU 実機検証済レコード（2026-12-29、`rx7800xt-opt`）

RX 7800 XT（15,872 MiB ヘッドレス、`gfx1101`）+ RTX 3060（12 GB、`sm_86`、OCuLink Gen3 x4、`Rollovers=0`、`SWAP=(0,0)`）は **本番稼働・実機検証済** です。全詳細は [2026-12-29 測定台帳](docs/RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261229) と [next actions](docs/NEXT_ACTION.md#current-records) を参照してください。

| 構成 | 主な実測値（2026-12-29） | 品質 / メモリ |
| --- | --- | --- |
| **Glimmer 2-GPU `Q4_K_M`（256K `compressed=1`）** | Decode **`104.59 tok/s`**、Prefill **`488.93 tok/s`**、`65/35` LM-Head `2.081 → 1.383 ms` (`-33.5%`、`-368.5 MiB` AMD VRAM) | Needle 3/3、16/16 exact Token IDs、`amd_vram 15,204.6 MiB` |
| **Glimmer 1-GPU `IQ3_S`（`RotG4:k5v4`）** | Verify16 `132.30 → 67.90 ms/r` (`1.95×`)、Decode `54.46 → 102.22 tok/s` (`+87.7%`)、Prefill `332.37 → 426.33 tok/s` | Needle 3/3（11.1K）、16/16 exact Token IDs |
| **Swift Stage 1（`libstrata_cuda_ple_sm86.so`）** | 8K Prefill PLE stall `151.4 / 223.4 → 3.5 ms` (`-97.7% / -98.4%`)、8K Prefill `2,661 / 2,574 → 2,766 tok/s`、TTFT `-266.9 ms` | 0 SSD reads、DDR5 RAM **`-9.70 GiB`**、100% bit-exact |
| **Swift Stage 2（`libstrata_cuda_dflash2_sm86.so`）** | 1,024-tok C++23 code **`232.14 tok/s`**（HIP DF2、`1,440 MiB` 空き）/ **`219.76 tok/s`**（CUDA DF2、`2,088 MiB` 空き、1.92 ms/r Q8 / 1.61 ms/r Q4） | `KL = 0.000000 GOLD`、`SCR=0B`、`0 B` ptxas spills |
| **Swift 64K FP16 / 128K INT8 2-GPU** | 64K: **`117.46 tok/s`** (PF `1,599.9`) / 128K: **`112.26 tok/s`** (PF `1,781.3`) | Bilingual Needle 3/3、`10,240/10,240` 常駐、`0.0 MB` decode file reads |

## 旧 1-GPU 実測（参考アーカイブ、2026-12-17〜18）

Glimmer は [1 枚構成の Tree16 による生成](docs/bench-results/kfd-history-vocabulary-20261225/README.md)と [8K 入力の処理](docs/RX7800XT_MEASURED_LEDGER.md#split-ffn)を参照してください。[最新の変更と検証範囲](docs/KFD_RX7800XT.md#evidence)は別にまとめています。

### Swift の測定条件

いずれもSwift IQ3_XXS、Ubuntu、RX 7800 XTで画面出力（VRAM予算15,360 MiB）、スワップなし。速度は3回測定の中央値です（単発と書いたものを除く）。

### 生成速度（decode、出力256トークン）

| 条件 | 速度 | 補足 |
| --- | ---: | --- |
| コード、DFlash2投機生成 | **234.73 tok/s**（peak 235.45） | RadixArk Q8 drafter使用、2026-12-17 |
| 日本語、DFlash2投機生成 | **187.39 tok/s**（peak 187.74） | dari-ai Agent Q4 drafter使用、2026-12-17 |
| コード、MTP投機生成 | **194.74 tok/s**（peak 194.94） | 追加drafterなし、2026-12-17 |
| 日本語、MTP投機生成 | **167.85 tok/s** | 追加drafterなし、2026-12-17 |
| コード、投機なし | **118.51 tok/s**（peak 118.57） | 8.44 ms/トークン、出力bit一致、2026-12-18 |
| 日本語、投機なし | **118.42 tok/s**（peak 118.48） | 8.44 ms/トークン、出力bit一致、2026-12-18 |

DFlash2の速度はdrafterと設定で変わります。2026-12-18の最新構成での再測では、コード219.93〜224.76 tok/s、日本語177.96 tok/sでした。品質面では18タスク評価で16/18 GOLD（日本語スコア98.3）を記録しています。

### 入力処理と長文

| 条件 | 入力処理 | 生成 | 補足 |
| --- | ---: | ---: | --- |
| 8K入力 | **4,866.4 tok/s** | — | 単発測定、2026-12-18。3回中央値では4,413.1 tok/s |
| 32K入力 | 2,619.4 tok/s | **143.90 tok/s** | 文中の情報を取り出す試験で3/3正答、2026-12-18 |
| 96K入力 | 2,477.4 tok/s | **137.76 tok/s** | 同試験3/3正答 |
| 192K入力 | 2,217.2 tok/s | **107.92 tok/s** | 同試験3/3正答 |
| 512K入力 | 1,845.5 tok/s | **100.22 tok/s** | 同試験3/3正答 |
| 1M入力 | 1,522.1 tok/s | **62.64 tok/s** | 同試験3/3正答、空きVRAM 2,218 MiB |

測定条件の詳細と全記録は[測定台帳](docs/RX7800XT_MEASURED_LEDGER.md)、再現手順は[同じ条件で測る手順](docs/SWIFT_LONG_AB.md)を参照してください。

## ライセンス

このフォークの追加・変更は **LGPL-3.0-or-later**（[NOTICE](NOTICE)）。上流Strata、ggml、llama.cppのコードは[元のMITライセンス](LICENSES/MIT.txt)を維持します。ファイルごとの適用範囲は各ファイルの表記を参照してください。

# strata-RX7800XT (`pengin0503/strata-RX7800XT`)

AMD Radeon RX 7800 XT (`gfx1101`, 16 GB GDDR6) + Ryzen 7 9700X + 32 GB DDR5-5600（ASUS TUF GAMING B650-PLUS WIFI / Ubuntu 24.04.5 LTS・ROCm 10.2）向けの Strata 特化フォーク。

## ライセンス（GNU LGPL v3 or later）

- **結合成果物および独自追加コード**: **GNU LGPL v3 or later**（詳細は [`NOTICE`](NOTICE)）。
- **公式ライセンス全文の同期**: 初回クローン後に `python3 tools/sync_lgplv3_licenses.py` を実行すると、`gnu.org` 公式の `COPYING.LESSER` / `COPYING` がルートへ配置される。
- **上流 MIT の維持**: upstream Strata および `ggml`/`llama.cpp` 由来のコードは元の MIT ライセンス（[`LICENSES/MIT.txt`](LICENSES/MIT.txt)）を保持する。
- **ベンダーライブラリ例外**: AMD ROCm / HIP / rocBLAS / hipBLASLt および OS C/C++ ランタイムとのリンク許可を [`NOTICE`](NOTICE)（GPL v3 Section 7）に記載。

## 現行基準：ネイティブ Swift GGUF

- **Qwen4-35B-A3B Swift IQ3_XXS** をネイティブ `q4_lite` で実行します。現行の測定構成は Q8_0 PLE（`--ple-io direct`）と、95,324 ID の JA+Code MTP 語彙です。投機なしと投機ありは別の測定として扱います。
- [Linux 実行手順](docs/NEXT_ACTION.md)、[同条件のベンチマーク](docs/SWIFT_LONG_AB.md)、[実測記録](docs/RX7800XT_MEASURED_LEDGER.md)、[速度・品質の第一目標](docs/research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)。
- **旧 MIX1 `mix-s`（12.44 GiB）は比較資料**です。[旧量子化比較](docs/XESTRATA_MIX1_VS_STRATA_RX7800XT_ANALYSIS.md)に残し、Swift の測定基準とは混ぜません。

## Linux VRAM 上限と 0-SSD 不変条件

| Linux プロファイル | VRAM 予算 | 備考 |
| --- | ---: | --- |
| Ubuntu 24.04（dGPU 画面出力） | `15,360 MiB` | ROCm 10.2（`amdrocm10.2-gfx1101`） |
| Ubuntu 24.04（iGPU 画面出力） | `15,872 MiB` | RX 7800 XT をヘッドレス利用 |

OS swap と意図しない SSD spill は 0 B。SSD に明示配置した PLE の読み込みは別に計測します。Windows/WDDM は現行のサポート対象外で、[過去の測定](docs/NEXT_ACTION.md#2-historical-windows-11-measurements-2026-12-07--authoritative-win11-baseline)だけを比較資料として保全します。

## ネイティブデスクトップアプリ（Tauri）

ブラウザタブではなくネイティブ実行ファイルとしてビルド・実行する（設計書: [`docs/STRATA_DESKTOP_AUTOTUNE_RING_DESIGN.md`](docs/STRATA_DESKTOP_AUTOTUNE_RING_DESIGN.md)）：

- **0 遅延 Zero-Config Auto-Tuner & `agy` 風円形コンテキストリング**: `app/host/src/lib/zeroConfigAutoTuner.mjs` / `app/host/src/components/rx7800xt/Rx7800XtContextRing.tsx`（クリックで手動上書き・Auto 復帰可能、ポップアップ通知なし）。
- **Ubuntu 24.04（`.deb` / `.AppImage`）ビルド**: `bash tools/BUILD-TAURI-DESKTOP-LINUX.sh`

# strata-RX7800XT (`pengin0503/strata-RX7800XT`)

AMD Radeon RX 7800 XT (`gfx1101`, 16 GB GDDR6) + Ryzen 7 9700X + 32 GB DDR5-5600（ASUS TUF GAMING B650-PLUS WIFI / Win11 + Ubuntu 24.04.5 LTS ROCm 10.2）向けの Strata 特化フォーク。

## ライセンス（GNU LGPL v3 or later）

- **結合成果物および独自追加コード**: **GNU LGPL v3 or later**（詳細は [`NOTICE`](NOTICE)）。
- **公式ライセンス全文の同期**: 初回クローン後に `python3 tools/sync_lgplv3_licenses.py` を実行すると、`gnu.org` 公式の `COPYING.LESSER` / `COPYING` がルートへ配置される。
- **上流 MIT の維持**: upstream Strata および `ggml`/`llama.cpp` 由来のコードは元の MIT ライセンス（[`LICENSES/MIT.txt`](LICENSES/MIT.txt)）を保持する。
- **ベンダーライブラリ例外**: AMD ROCm / HIP / rocBLAS / hipBLASLt および OS C/C++ ランタイムとのリンク許可を [`NOTICE`](NOTICE)（GPL v3 Section 7）に記載。

## 推奨量子化：`mix-s`（12.44 GiB）

- **採用**: XeStrata MIX1 **`mix-s`**（本体 `12.44 GiB`・全体 KL `0.199`・日本語 KL `0.186`）。Ubuntu Headless（`15.50 GiB`）で **`+3.06 GiB`**、Win11 WDDM（`14.50 GiB`）で **`+2.06 GiB`** の余白を確保しつつ `gsq-iq3_s`（`15.47 GiB`, KL `0.202`）を上回る。
- **不採用**: `mix-m`（`15.23 GiB`）は共有 PLE・KV・MTP 込みで VRAM を超過するため見送り。
- 詳細検証・A/B 実測手順: [`docs/XESTRATA_MIX1_VS_STRATA_RX7800XT_ANALYSIS.md`](docs/XESTRATA_MIX1_VS_STRATA_RX7800XT_ANALYSIS.md) / [`docs/STRATA_RX7800XT_LGPLV3_MIX_S_MIGRATION.md`](docs/STRATA_RX7800XT_LGPLV3_MIX_S_MIGRATION.md) / `tools/BENCH-XESTRATA-MIX-S-AB.sh`。

## Dual-OS VRAM 上限と 0-SSD 不変条件

| OS プロファイル | VRAM 予算 | 備考 |
| --- | ---: | --- |
| Windows 11 (WDDM) | `14,848 MiB` | `K:\Strata` / `D:\Models\Qwen4-35B-A3B-PR20` / `K:\Qwen4-35B-A3B\strata-iq3s` |
| Ubuntu 24.04 (Display) | `15,360 MiB` | ROCm 10.2 (`amdrocm10.2-gfx1101`) |
| Ubuntu 24.04 (Headless iGPU) | `15,872 MiB` | iGPU 出力切替構成（最大余白） |

- **Win11 `2026-12-07` 実測アンカー（保全）**: Decode `126.42` / `109.73` / `161.03` / `87.21` tok/s、Prefill `3,904.19` tok/s、`4,152` / `3,732` / `3,271`、`~11.86–12.01 ms/round`。

## ネイティブデスクトップアプリ（Tauri）

ブラウザタブではなくネイティブ実行ファイルとしてビルド・実行する（設計書: [`docs/STRATA_DESKTOP_AUTOTUNE_RING_DESIGN.md`](docs/STRATA_DESKTOP_AUTOTUNE_RING_DESIGN.md)）：

- **0 遅延 Zero-Config Auto-Tuner & `agy` 風円形コンテキストリング**: `app/host/src/lib/zeroConfigAutoTuner.mjs` / `app/host/src/components/rx7800xt/Rx7800XtContextRing.tsx`（クリックで手動上書き・Auto 復帰可能、ポップアップ通知なし）。
- **Windows 11（`.exe`）ビルド**: `powershell -ExecutionPolicy Bypass -File tools/BUILD-TAURI-DESKTOP-WIN11.ps1`
- **Ubuntu 24.04（`.deb` / `.AppImage`）ビルド**: `bash tools/BUILD-TAURI-DESKTOP-LINUX.sh`

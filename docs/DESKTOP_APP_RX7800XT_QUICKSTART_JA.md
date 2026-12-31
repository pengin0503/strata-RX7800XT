# Strata RX 7800 XT デスクトップアプリ クイックスタートガイド（Linux / Ubuntu 24.04）

このガイドは、**Ubuntu 24.04 + ROCm 10.2 + AMD Radeon RX 7800 XT（16 GB VRAM / `gfx1101`）** 専用に整理した、最短セットアップ＆利用手順です。専門用語は最小限にし、コピー＆ペーストだけで使い始められるようにまとめています。

---

## 0. 必要な環境（目安）

| 項目 | 推奨環境 |
|---|---|
| OS | **Ubuntu 24.04 LTS**（Linux 専用） |
| GPU / ドライバ | AMD Radeon RX 7800 XT（16 GB VRAM / `gfx1101`, 9700X iGPU 表示時 `15,872 MiB` headless）+ **ROCm 10.2**（`/opt/rocm`） / 2-GPU 構成時は + **NVIDIA RTX 3060（12 GB / `sm_86` / OCuLink Gen3 x4 / `--gpu2`, 合計 28 GB）** |
| システムメモリ | **32 GB DDR5-5600**（実機構成・`0 B` swap / TTM ピン留め安全上限内で運用） |
| ストレージ | NVMe SSD（Qwen4 の PLE ダイレクト読み込みに推奨） |
| ツール | `node`, `python3`, `cargo`, `rustc`, `pkg-config`, WebKitGTK 4.1 |

> **VRAM 予約の自動適用**: Linux ROCm 10.2 では VRAM 予約 **`512 MiB`** が自動適用されます（`STRATA_KV_FP8=0` も強制有効化）。

---

## 1. 最短1コマンドセットアップ

リポジトリのルートディレクトリで以下を実行するだけで、**環境チェック → リポジトリ整合性確認 → ランチャー検証 → Ubuntu デスクトップアイコン登録** まで一括完了します。

```bash
# まず確認だけ（ファイルは作成しません）
bash tools/RX7800XT-LINUX-ONECLICK-SETUP.sh --dry-run

# 本番実行（~/.local/share/applications/strata-rx7800xt.desktop を登録）
bash tools/RX7800XT-LINUX-ONECLICK-SETUP.sh
```

オプション:
- `--skip-build`: デスクトップバイナリのビルド有無チェックをスキップ
- `--repo-root <dir>`: リポジトリ外から実行する場合にルートディレクトリを指定

### デスクトップアプリが未ビルドの場合

まだネイティブバイナリ（`.deb` / `.AppImage`）をビルドしていない場合は、先に以下を実行します。

```bash
bash tools/BUILD-TAURI-DESKTOP-LINUX.sh --check-only
bash tools/BUILD-TAURI-DESKTOP-LINUX.sh
```

アイコンを削除したい場合:

```bash
bash tools/INSTALL-DESKTOP-LAUNCHER-LINUX.sh --uninstall
```

---

### ローカルモデルを専用エンジンで開く

「モデル」でモデル名や量子化を検索し、推論エンジンを確認して「読み込んでチャット」を押します。検索欄では `q4km muse` のように語順や区切りを変えられます。読み込み後も「設定を変更」から再読み込みできます。モデル画面は実行中のモデルを優先し、停止中は前回読み込んだモデルを選びます。

| モデル | 起動設定 | 確認した構成 |
|---|---|---|
| Muse Glimmer 1.5 IQ3_S | Strata Glimmer · KFD、会話用 32K、DFlash-2 | RX 7800 XT 単体、KV FP16 |
| Muse Glimmer 1.5 KLDQ-v4 IQ3_S / Q4_K_M | Strata Glimmer · KFD、会話用 32K、GPU 自動、DFlash-2 | RX 7800 XT ＋ RTX 3060 |
| Muse Glimmer 1.5 IQ3_S | 長文用 256K、KV キャッシュを圧縮、DFlash-2 | RX 7800 XT 単体 |
| Muse Glimmer 1.5 Q4_K_M | 長文用 256K、GPU 自動、DFlash-2 | RX 7800 XT ＋ RTX 3060、KV FP16 |
| Heretic IQ3_XXS trunk40 | Strata Swift、32K、Agent Q4 / Q8 / オフ | RX 7800 XT 単体、別ファイルの PLE Q8_0 |

まだ専用エンジンが対応していない新しい GGUF は、対応済みの `llama-server` を使う汎用起動経路を選べます。RX 7800 XT 単体または RTX 3060 との層分割を指定し、全層の GPU 配置を確認できた場合にチャットへ接続します。外部エンジンの速度はモデル・ビルドによって異なります。[準備と確認手順](GENERIC_GGUF_DESKTOP_TARGET.md)

Linux のスワップ設定や PC 全体の使用量を理由に、デスクトップ版がモデルの起動を拒否することはありません。OS 設定の変更は不要です。性能測定時の条件は [AGENTS.md](../AGENTS.md) を参照してください。

読み込み中はモデル名、現在の処理、経過秒数が表示されます。画面を開き直しても「キャンセル」で中止できます。モデルを切り替えると、前のモデルの停止と VRAM 解放を待ってから新しいモデルを読み込みます。停止済みのモデルはキャンセルしても自動復帰しません。

- **モデルが起動しない場合**は、表示された原因に応じて設定を変更し、「再試行」を押します。「詳細を表示」でエンジンのログを確認できます。
- **モデルが稼働中でチャットに接続できない場合**は、「接続を再試行」を押します。モデルは読み込んだままチャット接続だけを再登録します。

256K は起動時に確保したコンテキスト長です。短い日本語の質問で応答を確認しました。長文の KV 圧縮は精度に影響し得るため、既定ではオフです。単体で VRAM が不足する場合は IQ3_S の「会話用 32K」を選びます。

Glimmer KFD は `build-kfd-native/strata-glimmer-kfd` と対応する HSACO を使用します。[ビルド手順](KFD_RX7800XT.md)を参照してください。Swift は `build-linux-gfx1101-q4lite/strata` と `terminal/serve/server.py` を使用します。対象は `~/models/heretic-iq3xxs/heretic-iq3xxs-trunk40.gguf` と対応する pack、プロファイル、`~/models/qwen4-mix-s/` の PLE を用意した構成です。不足ファイルは読み込みエラーのログで確認できます。

## 2. 最適化プリセット一覧（4つの定番構成）

RX 7800 XT（16 GB VRAM）向けに調整済みのキュレーション済みプリセットは以下の **4つ** です。いずれも **CPU Vision（`--vision-mode cpu`, VRAM `0.00 GiB`）** と **`STRATA_KV_FP8=0`** を標準適用します。

| プリセット名 | 特徴・向いている用途 | KV 形式 | 最大コンテキスト | PLE I/O | Drafter | Vision | 同時実行上限（<=32K / 64K / >=128K） |
|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B 262K 推奨** | 普段使い・コーディング・長文読解（標準推奨） | `k5v4` | 262K (`262144`) | `direct` | `hybrid-dmtp` | CPU (`0.00 GiB`) | 8 / 4 / 1 |
| **Muse Glimmer 1.5 30B DFlash-2 256K** | 高速応答・創作・マルチターン対話 | `q8_0` | 256K (`262144`) | `auto` | `dflash2` | CPU (`0.00 GiB`) | 4 / 2 / 1 |
| **Qwen4-35B-A3B 512K 単一ストリーム** | リポジトリ全体解析・超長文（1セッション専用） | `k5v4` | 512K (`524288`) | `direct` | `hybrid-dmtp` | CPU (`0.00 GiB`) | 1 / 1 / 1 |
| **NemoChonk-Nano-95B-A7B Compact 16GB ハイブリッド** *(Strata 0.2.36 / 35.53 GiB)* | 95B-A7B 省 VRAM ハイブリッド・マルチモーダル | `k5v4` | 128K (`131072`) | `auto` | **Fast Partial-MTP** (`--drafter dmtp5-partial`) | **CPU Vision** (`0.00 GiB`) | 2 / 1 / 1 |

### Qwen4-35B-A3B の CLI 起動例（参考）

```bash
STRATA_NO_ARENA_THP=1 STRATA_KV_FP8=0 \
./build-rocm/strata-mix \
  --mix models/qwen4-35b-a3b.mix \
  --ple models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --ple-io direct \
  --kv k5v4 \
  --max-ctx 262144 \
  --vision-mode cpu \
  --serve
```

---

## 3. アプリ起動と RX 7800 XT ドロワーの使い方（3ステップ）

1. **アプリを起動**  
   Ubuntu のアプリケーションメニュー（`Super` キー）から **「Strata RX 7800 XT」** を開きます。  
   （CLI から起動する場合: `bash tools/LAUNCH-TAURI-DESKTOP-LINUX.sh`）
2. **「モデル自動検出」＆「ROCm / TTM 85% プリフライト表示」を確認**  
   **「RX 7800 XT 最適化プリセット」** ドロワー内で:
   - **モデル自動検出** ドロップダウンから、ローカルに配置済みのモデル（`.mix` / `.gguf`）を一覧から選択できます（手入力不要）。Qwen4 使用時は PLE ファイルも自動で紐付きます。
   - **ROCm / TTM 85% プリフライト表示** で、ROCm 10.2 の認識状態および `/sys/module/ttm/parameters/pages_limit` に基づく **85% ピン留め RAM 上限（GiB）** の安全余裕を一目で確認できます。
3. **1クリック「適用してリロード」**  
   用途に合うプリセットボタンを選び、**「適用してリロード」** を 1 回クリックするだけで、`kvFormat`・`maxContext`・`--ple-io`・`--drafter`（`Fast Partial-MTP` 等）・`--vision-mode cpu`・VRAM 予約（`512 MiB`）・`STRATA_KV_FP8=0` が一括反映され、そのままチャットを開始できます。

---

## 4. PLE と LoRA のポイント

- **PLE（Per-Layer Embeddings）**: Qwen4-35B-A3B では `--ple-io direct` により NVMe SSD から必要行のみを直接読み込み、システム RAM を節約します。不安定な場合は `--ple-io auto` に切り替えてください。
- **LoRA スタック**: 日本語品質を上げる場合は **日本語Fix + omp-v3 おすすめセット（約 288 MiB）** から始めるのが安全です。VRAM に余裕がない場合は `q8_0` 量子化マージ（`--out-dtype q8_0`）を使ってください。
- **注意**: Uncensored 系 LoRA を **2つ同時に倍率 > 0.5** で有効にすると干渉するため、片方は `0.5` 以下にするかオフにしてください。

---

## 5. 避けるべき設定（よくある落とし穴）

1. **`--kv fp8` は使わない**: `STRATA_KV_FP8=0` は RX 7800 XT（`gfx1101`）の必須ルールです。代わりに `k5v4`（推奨）または `k8v4` を使用してください。
2. **262K 常用で `int8` KV を選ばない**: `int8` は 262K で約 `2.95 GiB` 消費し、`k5v4`（約 `1.52 GiB`）より 1.4 GiB 以上多く VRAM を圧迫します。
3. **16 GB VRAM で 64K×8 並列を動かさない**: プリセットの同時実行上限を守ってください。
4. **NemoChonk 95B で GPU Vision を強制しない**: 16 GB ハイブリッド構成では必ず **`--vision-mode cpu`（`0.00 GiB VRAM`）** と **`Fast Partial-MTP`（`--drafter dmtp5-partial`）** の組み合わせを維持してください。

---

## 6. トラブルシューティング

- **アイコンから起動しても反応しない**: `bash tools/LAUNCH-TAURI-DESKTOP-LINUX.sh --dry-run` を実行し、`APP_BIN` が `<not-built-yet>` でないか確認してください。
- **Wayland / WebKitGTK の描画が崩れる**: ランチャーは自動で `WEBKIT_DISABLE_DMABUF_RENDERER=1` を設定します。改善しない場合は `STRATA_FORCE_CPU_WEBKIT=1 bash tools/LAUNCH-TAURI-DESKTOP-LINUX.sh` を試してください。
- **TTM 85% プリフライトで警告が出る**: 他アプリを終了して空き RAM を確保するか、より省メモリなプリセット（`NemoChonk-Nano-95B-A7B Compact 16GB` または `Qwen4-35B-A3B 262K 推奨`）に切り替えてください。
- **VRAM 不足**: 512K プリセットを使っている場合は **Qwen4-35B-A3B 262K 推奨** に切り替え、不要な LoRA をオフにしてください。

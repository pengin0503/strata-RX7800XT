# Antigravity (`agy`) Linux Bare-Metal + ROCm 10.2.0 検証ハンドオフ Runbook (RX 7800 XT)

<!-- docs-status: historical -->
> **履歴 / Historical reference.** 旧PRの単体GSQ-RCO・デュアルブート検証手順。現在の事前確認は README の Linux doctor、実機コマンドは各モデル手順。古いBIOS/権限変更を一律に実行しない。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

> **用途**: Windows 11 とのデュアルブートで **Ubuntu 24.04.5 LTS (GA 6.8 kernel) + ROCm 10.2.0 (`amdgpu` + `amdrocm-core-dev10.2-gfx1101`)** を構築した直後に、本ファイルをそのまま **Google Antigravity (`agy`)** へ渡してビルド・ベンチマーク・KLD/0-SSD 合否判定までを一気通貫で実行するための手順書です。

## 0. ターゲット環境

| 項目 | 仕様 |
|---|---|
| GPU | AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 16 GiB VRAM, 64 MiB MALL) |
| CPU / RAM | AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512) / 32 GB DDR5-5600 |
| OS / ドライバ | Ubuntu 24.04.5 LTS (**GA 6.8 カーネル**) + ROCm 10.2.0 (`amdgpu` + `amdrocm-core-dev10.2-gfx1101`) |
| ターゲットスタック | `Qwen4-35B-A3B-GSQ-RCO` (`IQ3_XXS`, 15.54 GB) + `Q5_1` PLE (14.31 GiB) + `ja-kit` (`output-head-ja-cond-a20-q6_k.gguf`) |
| 対象リポジトリ | `pengin0503/Strata` (branch: `feat/rx7800xt-breakthrough-phase-abc`) |

---

## 1. BIOS / UEFI チェックリスト（Ubuntu 初回起動前に確認）

| 設定項目 | 推奨値 | 理由 |
|---|---|---|
| **Primary Display / iGPU Multi-Monitor** | **iGPU 優先（画面出力を Ryzen 9700X iGPU へ接続）** | RX 7800 XT の VRAM をディスプレイ占有から解放し、実効 VRAM `~15.4–15.6 GiB` を確保 |
| **Above 4G Decoding** | **Enabled** | 16 GiB VRAM 全域の PCIe BAR マッピングに必須 |
| **Re-Size BAR (Smart Access Memory)** | **Enabled** | KFD / HIP のホスト↔VRAM 転送帯域とエキスパートキャッシュ効率を最大化 |
| **Secure Boot** | **Disabled**（または DKMS 署名済み） | `amdgpu` カーネルモジュール（ROCm 10.2.0）の読込ブロックを防止 |
| **Fast Boot / Windows 高速スタートアップ** | **Disabled** | デュアルブート時の PCIe リンク再初期化および NTFS 共有の破損防止 |
| **DDR5 EXPO / XMP** | **Enabled (DDR5-5600)** | `Q5_1` PLE RAM 参照と `512k_zero_ssd` の Host-RAM KV オフロード帯域に直結 |
| **IOMMU** | **Enabled / Auto** | KFD 正常動作の前提（万一 DMA 異常時のみ `iommu=pt` で切り分け） |

---

## 2. Ubuntu 24.04.5 LTS (GA 6.8) + ROCm 10.2.0 初期設定

### 2.1 カーネル・ROCm 10.2.0 パッケージ・ビルド依存確認

```bash
# 1) GA 6.8 カーネル確認（6.8.x であること）
uname -r

# 2) amdgpu + amdrocm-core-dev10.2-gfx1101 の導入確認
dpkg -l | grep -E 'amdgpu|amdrocm-core-dev10\.2-gfx1101'
lsmod | grep -E '^amdgpu'

# 3) ビルドツール・計測ツール導入
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git python3 python3-pip sysstat
```

### 2.2 `render` / `video` グループ + `memlock unlimited` 設定（必須）

`Q5_1` PLE（14.31 GiB）の RAM 常駐および `/dev/kfd` 直接アクセスに必須です。設定後、**必ずログアウト→再ログイン（または再起動）**してください。

```bash
# 1) render / video グループへ追加
sudo usermod -aG render,video "$USER"

# 2) memlock unlimited を永続化
sudo tee /etc/security/limits.d/99-strata-rocm.conf >/dev/null <<'EOF'
* soft memlock unlimited
* hard memlock unlimited
@render soft memlock unlimited
@render hard memlock unlimited
@video soft memlock unlimited
@video hard memlock unlimited
EOF

# systemd ユーザーセッション側にも反映（GUI/ターミナル経由での制限回避）
sudo mkdir -p /etc/systemd/user.conf.d
sudo tee /etc/systemd/user.conf.d/99-memlock.conf >/dev/null <<'EOF'
[Manager]
DefaultLimitMEMLOCK=infinity
EOF
```

再ログイン後、以下がすべて期待通りであることを確認します。

```bash
# グループ・デバイス権限・memlock・gfx1101 認識確認
id | grep -E 'render.*video|video.*render'
ls -l /dev/kfd /dev/dri/renderD*
ulimit -l   # 期待値: unlimited

export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/lib/llvm/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64:${LD_LIBRARY_PATH:-}"

# 重要: ネイティブ gfx1101 運用のため以下は必ず未設定にする
unset HSA_OVERRIDE_GFX_VERSION GPU_MAX_HW_QUEUES

rocminfo | grep -E 'Name:|Marketing Name:|gfx1101'
rocm-smi --showmeminfo vram
```

> **iGPU とのデバイス番号確認**: `rocminfo` で RX 7800 XT (`gfx1101`) が GPU Agent 0 であることを確認してください。iGPU が 0 番に出る環境のみ `export HIP_VISIBLE_DEVICES=1`（通常は `0`）へ合わせます。

---

## 3. モデル / PLE / ja-kit パス構成

Linux 検証スクリプト（`tools/AGY-VERIFY-RX7800XT-LINUX.sh`, `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh`, `tools/BENCH-LONGCTX-RX7800XT-LINUX.sh`）の標準パスに合わせて `/models` 配下へ配置（または Windows パーティションからコピー／シンボリックリンク）します。

```bash
sudo mkdir -p /models/Qwen4-35B-A3B-GSQ-RCO/ngram /models/Qwen4-35B-A3B-ja-kit/strata
sudo chown -R "$USER:$USER" /models
```

| 役割 | 環境変数 | 標準パス | サイズ |
|---|---|---|---|
| **ベースモデル (Shard 1/2)** | `STRATA_MODEL_SHARD1` | `/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | `15.54 GB` (計2ファイル) |
| **Q5_1 PLE テーブル** | `STRATA_PLE_Q51` | `/models/Qwen4-35B-A3B-GSQ-RCO/ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file` | `15.36 GB` (`14.31 GiB`) |
| **日本語出力ヘッド (任意・推奨)** | `STRATA_NATIVE_HEAD_GGUF` | `/models/Qwen4-35B-A3B-ja-kit/strata/output-head-ja-cond-a20-q6_k.gguf` | `397.85 MiB` |
| **多言語 LoRA (任意)** | `STRATA_LM_HEAD_LORA_PATH` | `/models/Qwen4-35B-A3B-ja-kit/multilingual-fix-v3.lhl` | `tools/convert_lmhead_lora.py` 生成 |

### 3.1 Windows パーティションからコピー（推奨）または HF から取得

```bash
# 例: Windows 側モデルドライブを read-only マウントして ext4 へコピーする場合
# sudo mkdir -p /mnt/win_models && sudo mount -t ntfs3 -o ro /dev/nvmeXnYpZ /mnt/win_models
# cp -v /mnt/win_models/Qwen4-35B-A3B-GSQ-RCO/*IQ3_XXS*.gguf /models/Qwen4-35B-A3B-GSQ-RCO/
# cp -v /mnt/win_models/Qwen4-35B-A3B-GSQ-RCO/ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file /models/Qwen4-35B-A3B-GSQ-RCO/ngram/
# cp -v /mnt/win_models/Qwen4-35B-A3B-ja-kit/strata/output-head-ja-cond-a20-q6_k.gguf /models/Qwen4-35B-A3B-ja-kit/strata/

# 環境変数を現在のシェルへエクスポート
export STRATA_MODEL_SHARD1="/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
export STRATA_PLE_Q51="/models/Qwen4-35B-A3B-GSQ-RCO/ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file"
export STRATA_NATIVE_HEAD_GGUF="/models/Qwen4-35B-A3B-ja-kit/strata/output-head-ja-cond-a20-q6_k.gguf"

# 存在・サイズ確認（3ファイルとも非ゼロであること）
ls -lh \
  "$STRATA_MODEL_SHARD1" \
  "${STRATA_MODEL_SHARD1/00001-of-00002/00002-of-00002}" \
  "$STRATA_PLE_Q51" \
  "$STRATA_NATIVE_HEAD_GGUF"
```

---

## 4. `tools/AGY-VERIFY-RX7800XT-LINUX.sh` 実行手順

### 4.1 リポジトリ同期 & 実行権限付与

```bash
git clone https://github.com/pengin0503/Strata.git ~/Strata || true
cd ~/Strata
git fetch origin
git checkout feat/rx7800xt-breakthrough-phase-abc
git pull --ff-only origin feat/rx7800xt-breakthrough-phase-abc

chmod +x \
  tools/AGY-VERIFY-RX7800XT-LINUX.sh \
  tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh \
  tools/BENCH-LONGCTX-RX7800XT-LINUX.sh \
  tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh
```

### 4.2 一括検証（メインエントリポイント）

まず `--help` / `--dry-run` で解決済みパスとコマンドを確認し、続けて本番実行します。

```bash
# 1) オプション確認 & ドライラン
./tools/AGY-VERIFY-RX7800XT-LINUX.sh --help
./tools/AGY-VERIFY-RX7800XT-LINUX.sh --dry-run

# 2) フルビルド + ユニットテスト + 256k_vram_fast / 512k_zero_ssd / KLD / 0-SSD 一括検証
./tools/AGY-VERIFY-RX7800XT-LINUX.sh \
  --model-shard1 "$STRATA_MODEL_SHARD1" \
  --ple-q51 "$STRATA_PLE_Q51" \
  --native-head-gguf "$STRATA_NATIVE_HEAD_GGUF"
```

### 4.3 補助コマンド（個別深掘り・hipBLASLt チューニング）

必要に応じて以下を単独実行します。

```bash
# 手動 CMake 構成時（Qwen4-35B-A3B では -DSTRATA_GEOMETRY=q4_lite が必須）
cmake -S engine -B build-gfx1101-linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DGPU_TARGETS=gfx1101 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON

# (任意・初回推奨) gfx1101 hipBLASLt チューニングテーブル生成（プリフィル +30〜80%）
./tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh --build --install-to-repo --stage-to-build

# 256K VRAM-Fast プリセット単独計測
./tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh \
  --ple-mode Q5_1 \
  --preset 256k_vram_fast \
  --use-full-ram-ple \
  --native-head-gguf "$STRATA_NATIVE_HEAD_GGUF"

# 512K Zero-SSD プリセット単独計測
./tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh \
  --ple-mode Q5_1 \
  --preset 512k_zero_ssd \
  --use-full-ram-ple \
  --native-head-gguf "$STRATA_NATIVE_HEAD_GGUF"

# 長文脈マトリクス（32K〜256K + Coding/NIAH & 日本語、Silver 超過で非ゼロ終了）
./tools/BENCH-LONGCTX-RX7800XT-LINUX.sh \
  --contexts 32k,64k,128k,256k \
  --workloads code_niah,ja_long \
  --arms LongCtxMatrix,WaveSTMatrix \
  --use-full-ram-ple \
  --native-head-gguf "$STRATA_NATIVE_HEAD_GGUF" \
  --fail-on-reject
```

---

## 5. Exact Acceptance Gates（厳密な合否判定基準）

すべてのゲートを通過した場合のみ **PASS** とします。1項目でも違反した場合は **FAIL / REJECT** としてログを保存します。

| ゲート項目 | 合格条件（厳密値） | 検証コマンド / 確認ポイント |
|---|---|---|
| **KLD Gold（推奨・採用基準）** | **`ΔKLD <= 0.001`** vs Fixed Baseline `base_w9` | `bench-results/opt_sweep_phase2/base_w9` 固定比較（**既存ベースラインの自動リベース・上書き厳禁**） |
| **KLD Silver（許容上限）** | **`ΔKLD <= 0.005`**（`> 0.005` は即 **REJECT**） | `--fail-on-reject` 終了コード `0`、デフォルト OFF 時は `ΔKLD = 0.0000` |
| **厳密 `0-SSD` ゲート** | **推論中の NVMe 読込 = `0 B/s`**（スワップ・ページフォールト退避ゼロ） | `STRATA_PLE_RAM_NOPIN=1` + `STRATA_STRICT_ZERO_SSD=1` + `--ple-io ram` 有効状態で `iostat -d -k 1` / `vmstat 1` の `si/so = 0` |
| **`256k_vram_fast`（主ターゲット）** | **262,144 tok** 全量 `K8V4` KV VRAM 常駐 (`1.99 GiB`)、VRAM **`<= 15.50 GiB`**（`STRATA_HIP_SAFE_CAP_MIB=15616` 既定保守値 `15.25 GiB` / `15872` 最大 `15.50 GiB`；`--native-head-gguf` 併用時は `+0.39 GiB` 分 Expert キャッシュ縮小）、Host RAM `~16.5–18.1 GiB / 32 GB`、OOM ゼロ | `STRATA_HIP_GRAPH=1`, `STRATA_KV_ROT=1`, `STRATA_PF_VRAM_CAP_MIB=2048`, `STRATA_GDN_MMA=1`, `STRATA_QWEN4_SUBWARP=1`, `STRATA_QWEN4_DRAFT_HEAD2=1`, `--think-temp 0.9 --answer-temp 0.6`（`STRATA_QSA_PHOTON_HIP=1` は `QsaAttnPools` 永続 atom bank 待ちのため標準マージへフォールバック・`ΔKLD=0.0`） |
| **`512k_zero_ssd`（拡張ターゲット）** | **524,288 tok** (`--kv-resident 32768`, VRAM KV 窓 `0.25 GiB` + Host RAM KV `3.98 GiB`)、VRAM **`<= 15.50 GiB`**、Host RAM **`20.68 GiB / 32 GB`**（`14.31 + 3.98 + 2.39 GiB`、Spill `1.88` + DMA/RT `0.51`）、厳密 0-SSD・OOM ゼロ | `--max-context 524288 --kv-resident 32768` でクラッシュ・VRAM 溢れ・SSD スワップなし |
| **日本語出力安定性 (`ja-kit`)** | `--stream-token --native-head-gguf` 適用時に簡体字/ハングル混入 **`0.00%`**、code KL **`<= 0.001`** | `presence_penalty=0.0` 必須、`top_k <= 40`（推奨 `20`）または `min_p >= 0.01`（推奨 `0.05`） |

### 0-SSD リアルタイム監視ワンライナー（別ターミナルで並走）

```bash
# 推論実行中に NVMe 読込 (kB_read/s) と swap (si/so) が 0 であることを確認
iostat -d -k 1 &
vmstat 1
```

---

## 6. Google Antigravity (`agy`) へそのまま渡すハンドオフ指示文

Ubuntu 24.04.5 LTS + ROCm 10.2.0 起動後、以下をそのまま `agy` に貼り付けて実行させてください。

```text
Ubuntu 24.04.5 LTS (GA 6.8 kernel) + ROCm 10.2.0 (amdgpu + amdrocm-core-dev10.2-gfx1101) 上で
docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md の手順を上から順に実行してください。

1. プリフライト確認: `uname -r`, `id` (render/video), `ulimit -l` (unlimited), `rocminfo` (gfx1101),
   `HSA_OVERRIDE_GFX_VERSION` / `GPU_MAX_HW_QUEUES` が未設定であること、および `/models` 配下の
   IQ3_XXS shard1/2・Q5_1 PLE・ja-kit head の存在を確認。
2. `tools/AGY-VERIFY-RX7800XT-LINUX.sh` を実行し（必要に応じて `TUNE-HIPBLASLT-GFX1101-LINUX.sh` も実行）、
   ビルド・テスト・`256k_vram_fast`・`512k_zero_ssd`・Fixed-Baseline KLD (`base_w9`)・0-SSD を全計測。
3. 以下の Exact Acceptance Gates を実測値テーブル付きで PASS / FAIL 判定して報告:
   - KLD: Gold <= 0.001 / Silver <= 0.005（既存 base_w9 の自動リベース厳禁）
   - 0-SSD: 推論中 NVMe 読込 = 0 B/s、swap si/so = 0
   - 256k_vram_fast: 262,144 tok, VRAM <= 15.50 GiB, OOM ゼロ
   - 512k_zero_ssd: 524,288 tok, VRAM <= 15.50 GiB, Host RAM ~20.68 GiB / 32 GB, OOM ゼロ
4. 生成されたログ・JSON・Markdown レポートのパスと、失敗アームがあれば原因・エラー抜粋を添付してください。
```

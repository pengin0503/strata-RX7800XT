# NVMe SSD KV キャッシュ（`--kv-disk DIR`）利用ガイド — RX 7800 XT (`gfx1101`) / Ubuntu 24.04.5 LTS + ROCm 10.2

> Wave `s11p31` (2026-12-21) で移植・文書化。
> **移植元:** `jesdga95/basalt` PR #2705（"qwen4exp: Reworked NVMe SSD KV cache (`--kv-disk DIR`)"、2026-12-19 マージ、author: Landhund）
>
> **検証範囲の重要な開示（必ずお読みください）:**
> 本移植のサンドボックス検証は **CPU のみ**（`g++ -std=c++20` 単体検証、Lean 4 証明、静的 ASM/配線監査）で実施されており、**RX 7800 XT 実機での `hipcc` コンパイル、`llvm-readelf` / `llvm-objdump` 監査、およびライブ `tok/s` ベンチマークは未計測（`UNMEASURED`）** です。実運用の前に、必ずお手元の **Ubuntu 24.04.5 LTS + ROCm 10.2** 実機で第 6 章のビルド・検証コマンドを実行してください。

## 1. `--kv-disk DIR` とは？（非プログラマー向け説明）

長い会話や大きなソースコード全体を読み込むと、AI の短期記憶メモ（**KV キャッシュ**）がパソコンのメモリ（RAM）を大量に消費します。

`--kv-disk DIR` を指定すると、**今すぐ使わない古い記憶部分だけを高速な NVMe SSD の一時ファイルへ逃がし、RAM の空き容量を大幅に確保**できます。確保した RAM はモデル本体（MoE エキスパートなど）に回せるため、32 GB RAM 環境でも **128k〜1M トークンの超長文** を扱いやすくなります。

### 仕組みのポイント
- **高速な直接 I/O**: Linux の `O_DIRECT` + `io_uring`（512 エントリの SQ/CQ キュー）で SSD と直接やり取りします。`io_uring` が使えない環境では自動で `pread` スレッドプールへフォールバックします。
- **クラッシュしてもゴミファイルが残らない**: 一時ファイル（スパースファイル）は**開いた直後にディレクトリから登録解除（unlink-on-open）**されます。異常終了や強制停止しても、`DIR` に巨大な残骸ファイルが残りません。
- **省メモリな RAM 常駐構造**: ホスト RAM には、小さな循環ピン留めリングバッファ（**512 ブロック/レイヤー = 2,048 トークン/レイヤー**）と、各ブロックの FP16 スケールのみを保持します。
- **通常速度を落としにくい設計**: 必要な KV がすでに GPU 上にある場合は、ディスクに一切アクセスしない高速パス（**zero-miss GPU fast path**）で動作します。
- **SSD 書き込みのバッチ化**: デコード時のディスク書き出しは **64 ブロック（256 トークン）ごと**にまとめて行い、細かな書き込みオーバーヘッドを抑えます。
- **安全停止（fail-closed）**: ディスク I/O エラーが発生した場合は `wait_abort` とエラーラッチで確実に停止し、壊れた記憶のまま推論を続けません。

## 2. いつ使うべきか？

| 状況 | `--kv-disk DIR` の推奨度 |
| --- | --- |
| **128k〜1M トークンの超長文**を 32 GB RAM 環境で動かしたい | **推奨**（RAM を大幅に節約し、MoE エキスパート用の領域を確保可能） |
| **単一の会話（1 セッション）**でリポジトリ解析や長文読解を行う | **推奨** |
| **32k 以下**の短い普段使い・チャット | **不要**（通常のメモリ運用で十分） |
| **複数会話の同時実行**、会話のパーク（parking）、Split モードを使いたい | **非対応**（本機能は単一アクティブ会話専用） |
| NVMe SSD ではなく HDD や低速 USB ストレージしかない | **非推奨**（退避・復帰時の待ち時間が大きくなる） |

## 3. 上流 PR #2705 の RAM 削減効果（参考値）

以下は `jesdga95/basalt` PR #2705 による**上流での実測値（RTX 5070 Ti 16 GB / 32 GB RAM / Qwen4-35B-A3B）**です。  
**※ RX 7800 XT での実測値ではありません。** お手元の実機では Ubuntu 24.04.5 LTS + ROCm 10.2 上で改めて計測してください。

| コンテキスト長 | `--kv-disk` なし（上流 RAM） | `--kv-disk` あり（上流 RAM） | RAM 削減量（上流差分） | 備考 |
| --- | --- | --- | --- | --- |
| **128k** | `1.29 GiB` | `94.3 MiB` | **`-1.20 GiB`** | — |
| **256k** | *（上流サマリー未記載）* | *（上流サマリー未記載）* | **`-2.45 GiB`** | 差分のみ公開 |
| **512k** | *（上流サマリー未記載）* | *（上流サマリー未記載）* | **`-4.95 GiB`** | 差分のみ公開 |
| **1M** | `10.31 GiB` | `374.3 MiB` | **`-9.95 GiB`** | MoE エキスパート向けに `13.96 GiB` RAM を維持 |

## 4. RX 7800 XT (`gfx1101`) 必須の制約・ロック済み不変条件

1. **`STRATA_KV_FP8=0`**（ロック済み OFF）
2. **`STRATA_HC_Q8=0`**（ロック済み OFF）
3. **`GPU_MAX_HW_QUEUES` は未設定**（`unset GPU_MAX_HW_QUEUES`）
4. **KV 形式は `INT8` のみ**（`--kv int8`）
5. **`--kv-resident >= 20480` が必須**（GPU 上に最低 `20,480` トークン分の常駐領域を確保）
6. **単一アクティブ会話のみ**（同時複数セッション不可）
7. **会話パーク（conversation parking）および Split モード非対応**
8. **カーネル監査ゲート**: 全カーネルで **`SCR = 0 B`**、RDNA3 禁止命令 **`v_dot4_i32_i8` が 0 件**

## 5. 起動コマンド例（128k〜1M コンテキスト）

事前に NVMe SSD 上の空き容量が十分あるディレクトリ（最低 16〜32 GiB 以上の空き）を用意してください。

```bash
unset GPU_MAX_HW_QUEUES
export STRATA_KV_FP8=0
export STRATA_HC_Q8=0

KV_DISK_DIR="$HOME/strata-kv-scratch"
mkdir -p "$KV_DISK_DIR"
sudo swapoff -a

# 128k (131072) / 256k (262144) / 512k (524288) / 1M (1048576)
STRATA_KV_FP8=0 STRATA_HC_Q8=0 \
./build-rx7800xt-fast/strata \
  --model /path/to/qwen4-35b-a3b.gguf \
  --ple /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --ple-io direct \
  --kv int8 \
  --kv-resident 20480 \
  --kv-disk "$KV_DISK_DIR" \
  --max-ctx 1048576 \
  --vision-mode cpu \
  --serve
```

## 6. 実機ビルド・検証コマンド（Ubuntu 24.04.5 LTS + ROCm 10.2）

```bash
unset GPU_MAX_HW_QUEUES
export STRATA_KV_FP8=0
export STRATA_HC_Q8=0

hipcc --version
cmake --build build-rx7800xt-fast -j "$(nproc)"

SWIFT_ELF=build-rx7800xt-fast/strata
llvm-readelf --notes "$SWIFT_ELF" | grep -n "private_segment_fixed_size" | grep -v "0$" \
  && echo "FAIL: SCR > 0 検出" || echo "OK: SCR = 0 B"

llvm-objdump -d --mcpu=gfx1101 "$SWIFT_ELF" > /tmp/s11p31_swift.s
grep -n "v_dot4_i32_i8" /tmp/s11p31_swift.s \
  && echo "FAIL: 禁止命令 v_dot4_i32_i8 検出" || echo "OK: v_dot4_i32_i8 なし"
```

## 7. Wave `s11p32` 品質強化 & SSD 書き込み削減（標準有効）

Wave `s11p32` では、上流 PR #2705 を上回る品質・信頼性を確保しつつ SSD 書き込み量を削減する 5 つの強化を標準有効化しました。

1. **Castagnoli CRC32C ブロック整合性検証（`--kv-disk-crc 1`、既定 ON）**: 全 4 KiB ブロックの CRC32C を RAM に保持（1M でも約 `10 MiB`）し、読み込み時に毎回検証。1 ビットでも化けがあれば即座に fail-closed 停止。
2. **Attention Sink 無劣化保護**: 冒頭 4 ブロック（16 トークン）は常に完全無劣化 INT8 のまま保護。
3. **遅延書き出し（Lazy Spill、`--kv-disk-lazy 1`、既定 ON）**: ホット領域に収まる間は SSD へ `0 B` 書き込み、溢れた分だけ書き出し。
4. **`K8V4-WHT-Asym` コーデック（`--kv-disk-mode k8v4-wht`、既定）**: アテンション経路を決める **Key（K）は 100% 無劣化 INT8**、**Value（V）は 16 点直交 Walsh-Hadamard 回転（WHT-16）＋ 32 要素非対称 4-bit** で保存し、外れ値チャネルの誤差を大幅に抑えつつ SSD 書き込み量を `-25%` 削減（128k: `960 MiB`、1M: `7.50 GiB`）。完全ビット一致が必要な場合は `--kv-disk-mode int8` を指定可能。
5. **FP16 スケール無害化ガード（NaN / Inf / 非正規数クランプ）**: 128k〜1M 推論でソフトマックス破綻を防ぐ安全クランプ（`[5.96e-8, 515.5]`）。

# `strata-mix` マルチ LoRA 技術ガイド（RX 7800 XT / Qwen4-35B-A3B-mix-s）

`strata-mix` で複数の LoRA アダプタ（例：`OS-Software` 日本語 Fix LoRA + `wolfiesch/Qwen4-35B-A3B-omp-v3-lora` + `Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA`）を **0-SSD 不変条件** のまま同時に重ね掛け（加算スタック）するための仕様・設定・Native `Q8_0` GPU 格納・VRAM 予算・動的スケール変更・変換/マージ・ベンチマーク・検証手順をまとめた実用リファレンスです。

> **★ 最推奨フラッグシップ運用 — All-In-One Super-LoRA（KnOTS + Norm-Balanced + Q8_0-Equalized 1 本統合）**: 9 種の主力 LoRA（単一 Uncensored 柱 `Heretic v3` + `Atomic Repair` + 日本語 Fix Lite / `omp-v3` / `AntiSlop v2` / `Swiftfly 2.0` / `Pi-Coding` / `STEM RFT v4` / `CoT-Compress`）を `python3 scripts/mix_lora_tool.py build-super-lora --preset all_in_one_super_lora --method knots --norm-cap-ratio 1.35 --sparse-layer-boost 1.15 --svd-energy 0.99 --out-dtype q8_0 --q8-refine-iters 2 --prune-threshold 0.0001` で **1 本の Native `Q8_0` GGUF Super-LoRA** へ統合し、`python3 scripts/mix_lora_tool.py verify-super-lora <merged_path> --os-profile ubuntu_2404_display` で事前品質証明書（Pre-Flight Quality Certificate）を確認したうえで、`python3 scripts/bench_mix_lora.py --auto-tune-super-lora --preset all_in_one_super_lora --os-profile ubuntu_2404_display` で実機 KLD-Pareto 最適化する運用を第一推奨とします（順序非依存の干渉除去・層別ノルム安定化・疎 RFT 保護・Q8_0 誤差最小化・マルチアダプタ起動オーバーヘッドゼロ・過剰アブレーションゼロ）。ライブ動的切替が必要な場合も、エンジン側の **`kMixLoraBatchMaxSlots = 16`** により 9 本そのままのライブ同時スタックに対応しています（詳細は 7.1 節・9.0 節参照）。

---

## 1. 概要と対応フォーマット

`strata-mix` の LoRA ローダー（`engine/src/mix/mix_gguf_lora.hpp` / `engine/src/mix/mix_main.cpp`）は、起動時に指定された複数の LoRA を GPU VRAM へ常駐させ、各射影層の出力に対して順序どおり加算（`y += eff_scale * B(A x)`）します。`F16` / `BF16` / `F32` テンソルは FP16 GPU バッファへ展開される一方、**`Q8_0` (`ttype=8`) テンソルは CPU 側で FP16 展開を行わずネイティブ `Q8_0` のまま GPU VRAM へ格納**し、`gfx1101` 専用 Q8_0 GEMV カーネルで直接実行します。

### 対応ファイル形式とデータ型

| 形式 | 拡張子 | 対応データ型・GPU 格納方式 | 用途・制限 |
| --- | --- | --- | --- |
| **GGUF LoRA (v2 / v3)** | `.gguf` | `F16` (`ttype=1`) / `BF16` (`ttype=30`) / `F32` (`ttype=0`) → **FP16 GPU 格納**<br>`Q8_0` (`ttype=8`) → **ネイティブ `Q8_0` GPU 格納（CPU FP16 展開なし）** | 全層（QSA / GDN / Shared Expert / MoE `ffn_gate_exps`・`ffn_up_exps`・`ffn_down_exps` / `output.weight`）対応。`adapter.lora.alpha` 未設定または `0.0` の場合は `lora_b` に焼き込み済みとして `eff_scale = user_scale` を適用 |
| **LM Head LoRA** | `.lhl` | `F16` / `F32` → **FP16 GPU 格納** | `output.weight`（`2048 -> vocab`）専用。GPU 実行の対応ランクは `1..64` |

> **スケール計算式**:
> `eff_scale = (alpha > 0) ? (user_scale * alpha / rank) : user_scale`
> `user_scale == 0.0` を指定した場合はファイルの整合性のみ検証し、VRAM を消費せずスキップされます。

### 1.1 ネイティブ `Q8_0` GPU VRAM 格納 & `gfx1101` Q8_0 GEMV カーネル

RX 7800 XT (`gfx1101`, 16 GiB VRAM) での複数 LoRA 常駐ヘッドルームと Decode 帯域効率を両立するため、`Q8_0` (`ttype=8`) 形式の GGUF LoRA に対して **ネイティブ `Q8_0` GPU 格納 + `gfx1101` Q8_0 GEMV 実行経路** を備えています。

- **CPU FP16 展開なし（True Native Q8_0 Storage）**: ロード時に `Q8_0` ブロック（32 要素あたり FP16 スケール `d` 2 bytes + `int8_t qs[32]` 32 bytes = **`34 bytes/block`**）を FP16（`64 bytes/block`）へ展開せず、そのまま GPU VRAM へ転送・常駐させます。ロード時のホスト RAM スパイクも発生しません。
- **実 ~47% の VRAM & メモリ帯域削減**: ブロックサイズ比 `34 / 64 = 0.53125` により、FP16 常駐比で **約 46.9%（~47%）の実 VRAM 削減** と同等の **GPU メモリ読み込み帯域削減** を実現します。Decode（バッチ 1）はメモリ帯域律速であるため、多段 LoRA スタック時のスループット低下を直接抑制できます。
- **`gfx1101` 専用 Q8_0 GEMV カーネル**: RDNA3 (`wave32`) 向けに最適化した Q8_0 GEMV カーネルがレジスタ上でオンザフライ逆量子化（`qs[i] * d_f16`）しつつ `A x` および `B(A x)` の積和を直接加算します。共有 `A` 行列（GDN `attn_qkv_gate` 分割）やゼロスケール完全スキップとも併用できます。
- **変換・生成方法**: 既存の FP16 GGUF LoRA は `scripts/mix_lora_merge.py merge ... --out-dtype q8_0` で `Q8_0` 化できます（詳細は 6.2 節・10.2 節参照）。

### `Qwen4-35B-A3B-mix-s.mix` 全ターゲット対応表（全 40 層）

| モジュール区分 | 対象層数 | GGUF ベーステンソル名（`.lora_a` / `.lora_b`） | 形状 (`K_in -> N_out`) | 内部スロット / 備考 |
| --- | :---: | --- | --- | --- |
| **QSA（Full Attention）** | 10 層 | `blk.L.attn_q.weight` | `2048 -> 8192` | `attn_q` |
| | | `blk.L.attn_k.weight` | `2048 -> 512` | `attn_k` |
| | | `blk.L.attn_v.weight` | `2048 -> 512` | `attn_v` |
| | | `blk.L.attn_output.weight` | `4096 -> 2048` | `attn_out` |
| **GDN（Gated DeltaNet）** | 30 層 | `blk.L.attn_qkv.weight` | `2048 -> 8192` | `gdn_qkv` |
| | | `blk.L.attn_gate.weight` | `2048 -> 4096` | `gdn_z` |
| | | `blk.L.attn_qkv_gate.weight` | `2048 -> 12288` | **自動分割** → `gdn_qkv` + `gdn_z`（次節参照） |
| | | `blk.L.ssm_out.weight` | `4096 -> 2048` | `attn_out`（QSA の `attn_output` と共通スロット） |
| **共有エキスパート** | 全 40 層 | `blk.L.ffn_gate_shexp.weight` | `2048 -> 512` | `sh_gate`（`stream2` 上で非同期実行） |
| | | `blk.L.ffn_up_shexp.weight` | `2048 -> 512` | `sh_up`（`stream2` 上で非同期実行） |
| | | `blk.L.ffn_down_shexp.weight` | `512 -> 2048` | `sh_down`（`stream2` 上で非同期実行） |
| **ルーテッド MoE** | 全 40 層 | `blk.L.ffn_gate_exps.weight` | `2048 -> 512` (`n_exp=256`) | `moe_gate`（3D テンソル `dims = [2048, r, 256]` / `[r, 512, 256]`） |
| | | `blk.L.ffn_up_exps.weight` | `2048 -> 512` (`n_exp=256`) | `moe_up`（3D テンソル `dims = [2048, r, 256]` / `[r, 512, 256]`） |
| | | `blk.L.ffn_down_exps.weight` | `512 -> 2048` (`n_exp=256`) | `moe_down`（3D テンソル `dims = [512, r, 256]` / `[r, 2048, 256]`） |
| **出力層（LM Head）** | 1 箇所 | `output.weight`（または `.lhl`） | `2048 -> vocab` | `lm_head`（1本目は **MTP ドラフターへ Native `Q8_0` のまま自動接続**） |

未対応テンソル名が GGUF 内に含まれる場合はエラー終了せず `skipped_tensors` として警告ログを出力し、対応済みペアのみ安全にロードします。

---

## 2. `wolfiesch/Qwen4-35B-A3B-omp-v3-lora` の仕組み

`omp-v3-lora`（GDN 層に融合テンソル `attn_qkv_gate` を持つ形式）を `strata-mix` の分割済み GDN カーネルへ誤差なく適用するため、以下の 4 つの最適化と整合処理を行っています。

### 2.1 融合テンソル `attn_qkv_gate` の自動分割

`mix_gguf_lora.hpp` は `blk.L.attn_qkv_gate.weight`（`2048 -> 12288`）を検出すると、出力行次元（`n_out = 12288`）を次の境界で自動的に 2 分割します。

- **行 `[0 .. 8192)`** → `layers[L].gdn_qkv`（`kQwen4GdnQkvRows = 8192`）
- **行 `[8192 .. 12288)`** → `layers[L].gdn_z`（`kQwen4GdnZRows = 4096`）

ロード時のログに `split_qkv_gate=30` と表示されれば、全 30 層の GDN 融合テンソルが正常に分割されています。

### 2.2 ランク 32 保持による `alpha / rank = 1.0` の厳密維持

`omp-v3-lora` では `attn_qkv_gate` の `lora_b` がブロック対角構造（前半 8192 行と後半 4096 行でランク 32 を共有、`adapter.lora.alpha = 32.0`）を持ちます。分割時にランクを 16 へ切り詰めず **`rank = 32` のまま保持** することで、

$$\text{eff\_scale} = \text{user\_scale} \times \frac{\alpha}{\text{rank}} = \text{user\_scale} \times \frac{32}{32} = \text{user\_scale} \times 1.0$$

が保たれ、`omp-lora` / `llama.cpp` 実装と数値的に完全一致するスケーリングを維持します（通常ターゲットが `rank = 16, alpha = 32` の場合は `eff_scale = user_scale * 2.0` として個別に計算されます）。

### 2.3 共有 `A` 行列による VRAM / GEMV 最適化

分割後の `gdn_qkv` と `gdn_z` は完全に同一の `A` 行列（`[32, 2048]` FP16 = 128 KiB/層、Q8_0 = 68 KiB/層）を参照します。`mix_main.cpp` の `load_lora()` は `gdn_qkv` と `gdn_z` の `A` 行列一致を自動判定し、GPU メモリ上に **`shared_A` を 1 回だけ確保** して両エントリから共有します。

- **VRAM 削減**: 30 層分の重複 `A` バッファを排除し、`omp-v3-lora` 全体の GPU 常駐サイズを **約 48 MiB（FP16）/ 約 25.5 MiB（Native Q8_0）** に抑えます。
- **キャッシュ効率 / GEMV 最適化**: 同一ポインタ `shared_A` を連続参照するため、RDNA3 L2 キャッシュのヒット率が向上し、`gdn_qkv` / `gdn_z` 間の余分なメモリ転送を防ぎます。

### 2.4 FWHT 非回転活性化への加算

`Qwen4-35B-A3B-mix-s.mix` のベース重みは Fast Walsh-Hadamard Transform（FWHT-128）回転空間で量子化されており、ベース GEMV には回転済み活性化（`d_xr`, `d_mix_rot`, `d_sh_ar`）が入力されます。一方、GGUF LoRA は元の非回転モデル空間で学習されています。

`strata-mix` は各層で以下のように **非回転活性化へ LoRA を直接適用** し、ベース射影結果へ加算します。

| 射影箇所 | ベース MAD1 GEMV 入力（FWHT 回転済み） | LoRA `B(A x)` 入力（非回転） | 加算先バッファ |
| --- | --- | --- | --- |
| QSA `q/k/v` / GDN `qkv/z` | `d_xr = fwht128(d_x)` | **`d_x`** | `d_qkv`, `d_k`, `d_v`, `d_z` |
| QSA `attn_output` / GDN `ssm_out` | `d_mix_rot = fwht128(d_mix_out)` | **`d_mix_out`** | `d_y` |
| Shared Expert `gate` / `up` | `d_xr = fwht128(d_x)` | **`d_x`** | `d_sh_g`, `d_sh_u`（`stream2`） |
| Shared Expert `down` | `d_sh_ar = fwht128(d_sh_a)` | **`d_sh_a`** | `d_sh_y`（`stream2`） |
| Routed MoE `gate` / `up` | `d_xr = fwht128(d_x)` | **`d_x`** | 各ルーテッド Expert の `gate` / `up` 出力 |
| Routed MoE `down` | SwiGLU 後活性化の FWHT 回転 | **非回転 SwiGLU 出力** | MoE 集約出力バッファ |
| LM Head `output.weight` | `d_x`（非回転） | **`d_x`** | `d_logits` |

これにより、FWHT 逆変換コストを一切増やさず、回転空間の不一致による品質劣化も完全に回避できます。

---

## 3. 複数 LoRA スタックの使い方

以下では **`OS-Software` 日本語 Fix LoRA（倍率 `1.0`）** と **`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`（倍率 `0.8`）** を同時適用する実例を示します。

### 3.1 `strata-mix` CLI

CLI フラグは複数回指定でき、指定順にロード・加算されます。

```bash
# 1) --lora-scaled / --lora で複数スタック（推奨）
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --lora /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8 \
  --ctx 65536 --kv int8 --graph 1 --serve
```

```bash
# 2) 環境変数 STRATA_MIX_LORAS で指定（セミコロン区切り、path@scale 形式）
# ※ CLI の --lora / --lora-scaled が 1 つも指定されていない場合に自動読込
export STRATA_MIX_LORAS="/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8"
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --ctx 65536 --kv int8 --graph 1 --serve
```

```bash
# 3) --lora-info で実モデルをロードせず LoRA の構成・分割数・VRAM を見積もり確認
./build/strata-mix \
  --lora-info \
  --lora /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8
```

- `--lora <path>` の直後に `--lora-scale <scale>` を置く書式も利用可能です。
- `scale=0.0` を指定するとロード検証のみ行い推論からは無効化できます。

### 3.2 `terminal/serve` 設定 JSON（`loras`）

`terminal/serve/mix_serve_adapter.py` および `terminal/serve/server_parts/engines.py` は、`loras` キー（配列・オブジェクト・セミコロン区切り文字列）を正規化し、自動的に `--lora` / `--lora-scaled` 引数へ変換します。

```json
{
  "model_path": "/models/Qwen4-35B-A3B-mix-s.mix",
  "ple_path": "/models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf",
  "os_profile": "linux-display",
  "n_ctx": 65536,
  "kv_format": "auto",
  "frspec_profile": "48k-ja",
  "temperature": 0.6,
  "mtp_rejection_sampling": true,
  "loras": [
    {
      "path": "/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf",
      "scale": 1.0,
      "enabled": true
    },
    {
      "path": "/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
      "scale": 0.8,
      "enabled": true
    }
  ]
}
```

- `enabled: false` の行は起動引数から除外されるため、パスを消さずに一時 ON/OFF できます。
- 単一 LoRA の後方互換キーとして `"lora"` または `"lora_path"` + `"lora_scale"` も受け付けます。
- `scale == 1.0` は `--lora <path>`、それ以外は `--lora-scaled <path> <scale>` として `strata-mix` へ渡されます。

### 3.3 Desktop UI（`7800XT` バーの `LoRA` パネル）

`app/host/src/components/rx7800xt/Rx7800XtMixDesktopBar.tsx` / `app/host/src/lib/mixServeDesktopBridge.mjs` に統合されたマルチ LoRA UI から操作できます。

1. 入力欄横の **`7800XT`** トグルボタンをクリックして設定バーを開く（必要なら右端の **常時表示** をチェック）。
2. プリセット行の **`LoRA`** ボタン（適用中は `LoRA (2)` と表示）をクリックして **`マルチLoRAスタック（GGUF / .lhl 複数同時適用）`** パネルを展開。
3. **`+ LoRAを追加`** で行を追加し、以下を設定：
   - **有効チェックボックス**: 行単位で即時 ON/OFF
   - **パス入力欄**: `.gguf` または `.lhl` の絶対パス
   - **倍率スライダー**: `0.00` 〜 `2.00`（`0.05` 刻み、デフォルト `1.00`）
4. 設定は `localStorage`（`strata.rx7800xt.mixUiPrefs.v1`）へ自動保存され、有効行のみが `STRATA_MIX_LORAS="path1@scale1;path2@scale2"` としてバックエンド環境変数へ渡されます。サマリーバッジにも `LoRA:2` が表示されます。

### 3.4 `scripts/mix_lora_tool.py`（`inspect` / `plan` / `verify-super-lora`）

実機ロード前に GGUF テンソル構成・`attn_qkv_gate` 分割有無・FP16 / Native Q8_0 VRAM 増加量・OS 別起動プランを確認するユーティリティです。

```bash
# 1) 単体または複数 LoRA のテンソル構成・alpha/rank・FP16 / Q8_0 VRAM 消費量を検査
python3 scripts/mix_lora_tool.py inspect \
  /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf \
  /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf

# 2) OS プロファイル・コンテキスト長・KV 形式に対する VRAM 予算と起動コマンドを算出
python3 scripts/mix_lora_tool.py plan \
  --os-profile linux-display \
  --ctx 65536 \
  --kv auto \
  --lora /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf@1.0 \
  --lora /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8

# 3) ビルド済み Super-LoRA の事前品質証明書（Pre-Flight Quality Certificate）を発行・監査
python3 scripts/mix_lora_tool.py verify-super-lora   /models/loras/Qwen4-35B-A3B-AllInOne-Super-LoRA-q8_0.gguf   --os-profile ubuntu_2404_display
```

---

## 4. RX 7800 XT (16 GiB) VRAM 予算表と 0-SSD 維持条件

### 固定ベースライン（Dual LoRA 構成: FP16 vs Native `Q8_0`）

| 項目 | 計算根拠（`mix_serve_adapter.py` 準拠） | 常駐 VRAM (FP16) | 常駐 VRAM (Native Q8_0) |
| --- | --- | ---: | ---: |
| `Qwen4-35B-A3B-mix-s.mix` 本体 | `12.437 GiB × 1024` | `12,735.5 MiB` | `12,735.5 MiB` |
| 固定ランタイム / GDN・PLE 状態 | `0.44 GiB × 1024` | `450.6 MiB` | `450.6 MiB` |
| 既存 LoRA（例：`OS-Software` Heretic-v2 日本語 Fix） | GPU 常駐（`Q8_0` は `34/64` 圧縮） | `~240.0 MiB` | `~127.5 MiB` |
| `omp-v3-lora`（共有 `A` 行列最適化込み） | GPU 常駐（`Q8_0` は `34/64` 圧縮） | `~48.0 MiB` | `~25.5 MiB` |
| **ベース + Dual LoRA 小計（KV 除く）** | | **`13,474.1 MiB` (~13.16 GiB)** | **`13,339.1 MiB` (~13.03 GiB)** |

> **KV キャッシュ単価**（`KV_MIB_PER_1K`）: `FP16 = 20.0 MiB/1K` / `INT8 = 11.0 MiB/1K` / `K8V4 = 7.68 MiB/1K`（`FP8` は禁止）。
> **Prefill スクラッチ**: `0.45 MiB/tok` × `prefill_chunk`（`2048`→`921.6 MiB` / `1536`→`691.2 MiB` / `1024`→`460.8 MiB` / `512`→`230.4 MiB` / `256`→`115.2 MiB`）。
> **軽量 5-LoRA スタック（`ja_lite_omp_antislop`）**: `japanese_fix_lite` (`31.7 MiB`) を用いると **FP16 で `~110 MiB`（常駐小計 `13,296 MiB`）、Native Q8_0 で `~59 MiB`（常駐小計 `13,245 MiB`）** まで縮小でき、OS プロファイル全体のヘッドルームがさらに拡大します（9.3 節参照）。

### OS プロファイル別 VRAM 収まり表（Dual LoRA FP16 `+288 MiB` 込み・512 MiB 安全マージン基準）

| OS プロファイル | 上限 (`safe_cap`) / 安全天井 (`-512 MiB`) | コンテキスト & KV | KV VRAM | 常駐合計 | 推奨 Prefill Chunk（推定ピーク） | 判定（0-SSD） |
| --- | --- | --- | ---: | ---: | --- | --- |
| **Win11 WDDM** (`win11-wddm`) | `14,848 MiB` / `14,336 MiB` | 32K `FP16` | `640 MiB` | `14,114 MiB` | `256` (`14,229 MiB`) | **収まる** |
| | | 32K `INT8` | `352 MiB` | `13,826 MiB` | `1024` (`14,287 MiB`) | **余裕あり（推奨）** |
| | | 64K `INT8` | `704 MiB` | `14,178 MiB` | `256` (`14,293 MiB`) | **収まる** |
| | | 96K `K8V4` | `737 MiB` | `14,211 MiB` | `256` (`14,327 MiB`) | **上限付近** |
| | | 96K `INT8` | `1,056 MiB` | `14,530 MiB` | — | **不可**（`K8V4` へ切替） |
| **Ubuntu Display** (`linux-display`) | `15,360 MiB` / `14,848 MiB` | 32K `FP16` | `640 MiB` | `14,114 MiB` | `1536` (`14,805 MiB`) | **余裕あり** |
| | | 64K `INT8` | `704 MiB` | `14,178 MiB` | `1024` (`14,639 MiB`) | **余裕あり（推奨）** |
| | | 96K `INT8` | `1,056 MiB` | `14,530 MiB` | `512` (`14,760 MiB`) | **収まる** |
| | | 128K `K8V4` | `983 MiB` | `14,457 MiB` | `512` (`14,687 MiB`) | **収まる** |
| | | 192K `K8V4` | `1,475 MiB` | `14,949 MiB` | — | **マージン超過**（Headless 推奨） |
| **Ubuntu Headless** (`linux-headless`) | `15,872 MiB` / `15,360 MiB` | 32K `FP16` | `640 MiB` | `14,114 MiB` | `2048` (`15,036 MiB`) | **フル Chunk OK** |
| | | 96K `INT8` | `1,056 MiB` | `14,530 MiB` | `1536` (`15,221 MiB`) | **余裕あり** |
| | | 192K `K8V4` | `1,475 MiB` | `14,949 MiB` | `512` (`15,179 MiB`) | **収まる（推奨）** |
| | | 256K `K8V4` | `1,966 MiB` | `15,440 MiB` | `256` (`15,555 MiB`) | **Dual FP16 はタイト**（※） |

> ※ **Ubuntu Headless で 256K `K8V4` を 512 MiB マージン付きで運用する場合**:
> - `ja_lite_omp_antislop`（Native Q8_0: `~59 MiB`）であれば常駐 `15,211 MiB` + chunk `256`（`115 MiB`）= **`15,326 MiB <= 15,360 MiB`** となり、5 本同時積載のまま安全マージン内へ収まります。
> - `omp-v3-lora` 単体（FP16 `~48 MiB` / Q8_0 `~25.5 MiB`）に絞る場合も同様に `15,360 MiB` 以下へ収まります。

### 0-SSD 維持条件（必須不変条件）

1. **`STRATA_DRIVE_TEMP` を設定しない**（`unset STRATA_DRIVE_TEMP`。`mix_serve_adapter.py` / Desktop Bridge は自動的に unset します）。
2. **精度・安定性フラグを固定する**: `STRATA_HC_Q8=0`、`STRATA_KV_FP8=0`。
3. **OS 別上限を明示する**: `STRATA_HIP_SAFE_CAP_MIB` を `14848`（Win11）/ `15360`（Ubuntu Display）/ `15872`（Ubuntu Headless）に設定し、推定ピーク VRAM を `safe_cap - 512 MiB` 以下に保つ（`STRATA_MIX_PREFILL_CHUNK` を段階的に縮小）。
4. **スワップ・NVMe 退避ゼロの確認**: 実行前後の `/proc/vmstat`（`pswpin` / `pswpout`）が増加していないこと、および `rocm-smi --showmeminfo vram` が `safe_cap` 未満であることを確認する。

---

## 5. 動的スケール変更（`LORA_LIST` / `LORA_SCALE` & HTTP API）

`strata-mix --serve` は **`12.437 GiB` のベースモデルを再ロードせず**、推論セッションの途中で各 LoRA の倍率をリアルタイム変更できます。内部では `set_lora_scale(idx, new_scale)` が全 40 層（QSA / GDN / Shared Expert / MoE `moe_gate`・`moe_up`・`moe_down`）と `lm_head`（および MTP ドラフター）の `eff_scale = base_ratio * new_scale` を更新し、`invalidate_graphs()` で HIP Graph を自動再キャプチャするため、VRAM の再確保や 0-SSD 逸脱は発生しません。

### 5.1 `--serve` ワイヤプロトコル（`LORA_LIST` / `LORA_SCALE`）

起動時の `INFO` 行に `loras=<count> lora_active=<active>` が出力され、ターン間で以下のコマンドを送信できます（`idx` は 0 始まりのロード順）。

| コマンド | 説明 | 正常レスポンス例 |
| --- | --- | --- |
| `LORA_LIST` | ロード済み LoRA の一覧と現在倍率・アクティブ数を取得 | `LORA 0 scale=1 path=/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf`<br>`LORA 1 scale=0.8 path=/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf`<br>`OK LORA_LIST count=2 lora_active=2` |
| `LORA_SCALE <idx> <scale>` | 指定インデックスの倍率を即時変更（`0.0` でゼロオーバーヘッド一時バイパス） | `OK LORA_SCALE idx=1 scale=0.500000` |
| `LORA_LAYER_MASK <idx> <start> <end> <scale>` | 指定レイヤ範囲 `[start, end]`（`0..39`）のみ有効倍率を更新し HIP Graph を再構築 | `OK LORA_LAYER_MASK idx=1 start=10 end=29 scale=0.500000` |

```text
# --serve 標準入出力のやり取り例
> LORA_LIST
< LORA 0 scale=1 path=/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf
< LORA 1 scale=0.8 path=/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf
< OK LORA_LIST count=2

> LORA_SCALE 1 0.5
< OK LORA_SCALE 1 0.500000

> LORA_SCALE 0 0.0
< OK LORA_SCALE 0 0.000000
```

- 範囲外インデックス・`NaN`・`±inf`・引数不足は `ERR ...` を返して既存スケールを維持し、セッションは継続します。
- 倍率変更後も会話プレフィックスが一致すれば KV キャッシュ再利用（`RESUME`）が機能します。

### 5.2 Serve / OpenAI 互換 HTTP API（`GET /v1/loras` / `POST /v1/loras/scale`）

`terminal/serve`（`server_parts/http_api.py`）経由で稼働中の `strata-mix` に対して、HTTP からモデル再起動なしで LoRA 一覧取得と倍率変更を行えます（以下は `http://127.0.0.1:8080` の例）。

```bash
# 1) 現在ロードされている LoRA 一覧と倍率を取得（未ロード時は空配列）
curl -s http://127.0.0.1:8080/v1/loras | jq .

# 2) 2 本目（index=1: omp-v3-lora）の倍率を 0.8 -> 0.5 に動的変更
curl -s -X POST http://127.0.0.1:8080/v1/loras/scale \
  -H "Content-Type: application/json" \
  -d '{"index": 1, "scale": 0.5}' | jq .

# 3) 1 本目（index=0: 日本語 Fix）を一時無効化（scale=0.0、VRAM 保持のままバイパス）
curl -s -X POST http://127.0.0.1:8080/v1/loras/scale \
  -H "Content-Type: application/json" \
  -d '{"index": 0, "scale": 0.0}' | jq .
```

- ベースモデル（`12.437 GiB`）や常駐 LoRA バッファを再読込しないため、A/B 比較やプロンプト別の効き具合調整を即座に切り替えられます。

---

## 6. HuggingFace `safetensors` → GGUF 変換 & 複数 LoRA 事前マージ（`scripts/mix_lora_merge.py`）

HuggingFace PEFT 形式（`adapter_model.safetensors` + `adapter_config.json`）から `strata-mix` 互換の GGUF v3 LoRA への変換、および複数 GGUF LoRA の代数的事前マージ・`Q8_0` 量子化出力を行うツールです。

### 6.1 `from-safetensors`（HuggingFace PEFT → FP16 GGUF v3 変換）

PEFT ディレクトリ（または `--safetensors` / `--config` の個別パス）からテンソル名を `strata-mix` 互換 GGUF v3 形式へ変換します。

```bash
# 1) HuggingFace PEFT ディレクトリから FP16 GGUF v3 を生成
python3 scripts/mix_lora_merge.py from-safetensors \
  /models/hf_loras/my-qwen4-adapter \
  -o /models/loras/my-qwen4-adapter-f16.gguf \
  --architecture qwen4moe \
  --strict

# 2) ファイルパスを明示指定し、JSON サマリーを出力する例
python3 scripts/mix_lora_merge.py from-safetensors \
  --safetensors /models/hf_loras/my-qwen4-adapter/adapter_model.safetensors \
  --config /models/hf_loras/my-qwen4-adapter/adapter_config.json \
  -o /models/loras/my-qwen4-adapter-f16.gguf \
  --json

# 変換直後に strata-mix 互換性と FP16 / Q8_0 VRAM を検査
python3 scripts/mix_lora_tool.py inspect /models/loras/my-qwen4-adapter-f16.gguf
```

### 6.2 `merge`（複数 GGUF LoRA の事前マージ & Native `Q8_0` 出力）

2 本以上の GGUF LoRA を指定倍率（`path@weight`）で代数的に合成し、1 本の FP16 または Native `Q8_0`（`--out-dtype q8_0`）GGUF v3 LoRA へ出力します。

```bash
# 例: japanese_fix_lite (31.7 MiB) + omp-v3 (48 MiB) + antislop_v2 (26.3 MiB) を直交マージ + Q8_0 出力
python3 scripts/mix_lora_merge.py merge \
  /models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf@1.0 \
  /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8 \
  /models/loras/Qwen4-35B-A3B-AntiSlop-v2.gguf@0.8 \
  --method orthogonal --out-dtype q8_0 \
  -o /models/loras/qwen4-ja-lite-omp-antislop-q8_0.gguf \
  --json
```

**ランタイム加算スタックとの使い分け**:
- **ランタイム複数スタック（`--lora` / `--lora-scaled`）**: 推論中に `LORA_SCALE` / `POST /v1/loras/scale` で各 LoRA の倍率を個別調整・一時バイパスしたい場合に推奨（各ファイルが `Q8_0` なら個別のままネイティブ Q8_0 実行可能）。
- **事前マージ（`mix_lora_merge.py merge`）**: 運用倍率が固定済みで、起動オプションを 1 本に簡素化しつつ直交化＋`Q8_0` 圧縮したい場合に有効。

---

## 7. A/B/C ベンチマーク & ΔKLD 検証（`scripts/bench_mix_lora.py`）

RX 7800 XT 上で **A（`base`: LoRA なし、自動追加）/ B（単体 LoRA）/ C（複数 LoRA スタック・マージ）** の速度・ピーク VRAM・0-SSD 監査・ロジット `ΔKLD` ベースラインを一括検証するスクリプトです。

```bash
# 1) --dry-run: 実モデルを起動せず、サニタイズ済みコマンド・環境変数・VRAM 予算（512 MiB マージン）を事前確認
python3 scripts/bench_mix_lora.py \
  --dry-run \
  --binary ./engine/build/hip-gfx1101/strata-mix \
  --model /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --os-profile linux-display \
  --ctx 65536 \
  --kv int8 \
  --case ja-lite=/models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf@1.0 \
  --case lean5=/models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8;/models/loras/Qwen4-35B-A3B-AntiSlop-v2.gguf@0.8;/models/loras/qwen4_stem_rft_v4.gguf@0.5;/models/loras/qwen4_cot_compress_rft.gguf@0.8

# 2) 実機 A/B/C ベンチマーク + FP32 ロジット保存 + Markdown レポート出力（--md-out）
python3 scripts/bench_mix_lora.py \
  --binary ./engine/build/hip-gfx1101/strata-mix \
  --model /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --os-profile linux-display \
  --ctx 65536 \
  --kv int8 \
  --n-gen 64 \
  --case zero-check=/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.0 \
  --case ja-lite=/models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf@1.0 \
  --case lean5=/models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8;/models/loras/Qwen4-35B-A3B-AntiSlop-v2.gguf@0.8;/models/loras/qwen4_stem_rft_v4.gguf@0.5;/models/loras/qwen4_cot_compress_rft.gguf@0.8 \
  --logits-dir /tmp/mix_lora_logits \
  --md-out bench_mix_lora_report.md

# 3) --compare-logits: 保存済み FP32 ロジット同士を比較して ΔKLD / Top-1 一致率を単体検証
python3 scripts/bench_mix_lora.py \
  --compare-logits /tmp/mix_lora_logits/base.logits.bin /tmp/mix_lora_logits/zero-check.logits.bin

# 4) All-In-One Super-LoRA 比較: 未マージ 9-LoRA スタック vs 直交マージ 1 本統合 Native Q8_0 Super-LoRA
python3 scripts/bench_mix_lora.py \
  --dry-run \
  --stack-profile all_in_one_super_lora \
  --super-lora-q8 /models/loras/Qwen4-35B-A3B-AllInOne-Super-LoRA-q8_0.gguf \
  --os-profile linux-display --ctx 65536 --kv int8 --compounding-report \
  --md-out bench_super_lora_compare.md
```

**合格基準**:
- **0-SSD 不変条件**: `STRATA_DRIVE_TEMP` 未設定、`/proc/vmstat` の `pswpin` / `pswpout` 増加 `0`、ピーク VRAM が `safe_cap`（`14848` / `15360` / `15872 MiB`）未満かつ `512 MiB` 安全マージン内。
- **品質ベースライン**: `base` と `scale=0.0` ケースの `--compare-logits` 比較で **`ΔKLD = 0.0`** かつ Top-1 一致率 100%、FP16 LoRA と Native `Q8_0` LoRA 間の量子化誤差比較で **`ΔKLD <= 0.005`** であること。

### 7.1 Super-LoRA 自動チューニングワークフロー（`--auto-tune-super-lora`）

`scripts/bench_mix_lora.py` の `--auto-tune-super-lora` モードは、`all_in_one_super_lora` のビルド設定（KnOTS マージ・ノルム上限比・疎レイヤ保護・SVD エネルギー / `--rank-budget-mib`・`q8_equalize`）と実機ベンチマーク・`ΔKLD` 検証・0-SSD 監査を一気通貫で自動実行するワークフローです。

```bash
# 1) --dry-run: 実機起動・ファイル書込みを行わず、探索計画・VRAM 予算・0-SSD 不変条件を事前監査
python3 scripts/bench_mix_lora.py \
  --auto-tune-super-lora \
  --preset all_in_one_super_lora \
  --os-profile ubuntu_2404_display \
  --dry-run

# 2) 実機オートチューン実行（Ubuntu 24.04 Display: safe_cap 15,360 MiB / 安全天井 14,848 MiB）
python3 scripts/bench_mix_lora.py \
  --auto-tune-super-lora \
  --preset all_in_one_super_lora \
  --os-profile ubuntu_2404_display
```

**ワークフローの動作ステップ**:
1. **OS プロファイル & 不変条件チェック**: 指定した `--os-profile`（例：`ubuntu_2404_display` = `safe_cap 15,360 MiB`・安全天井 `14,848 MiB`；Win11 `14,848 MiB` / `14,336 MiB`；Ubuntu Headless `15,872 MiB` / `15,360 MiB`）に対して `STRATA_DRIVE_TEMP` 未設定・`STRATA_HC_Q8=0`・`STRATA_KV_FP8=0` を強制検証します。
2. **候補 Super-LoRA の生成（`--dry-run` 時は計画のみ）**: `all_in_one_super_lora` プリセット（9 本）を対象に、KnOTS マージ（`--method knots`）・層別ノルム上限（`--norm-cap-ratio`）・疎レイヤ保護（`--sparse-layer-boost`）・SVD エネルギー / `--rank-budget-mib`・`q8_equalize` を組み合わせた候補 Native `Q8_0` Super-LoRA を構築します。
3. **実測評価と KLD-Pareto 選定**: 各候補について未マージ 9 本スタックおよびベースラインと比較し、ロジット差分（`ΔKLD <= 0.005` 基準）・Decode/Prefill `tok/s`・ピーク VRAM・`/proc/vmstat`（`pswpin` / `pswpout` 増分 `0`）を実測記録したうえで、OS 安全天井内で最良の Pareto 解を選定します。

---

## 8. Ubuntu 24.04.5 LTS (ROCm 10.2) ビルド & テスト一括実行ガイド

### 8.1 テスト一括実行ガイド（CTest / `g++` / `unittest` / `node --test`）

GPU を使わず CPU のみで実行できる全レイヤーの回帰テストです。リポジトリルート（`strata-RX7800XT`）から実行します。

```bash
# 1) CMake / CTest（C++17 マルチ LoRA・エッジケース・Q8_0/inspect の 3 テストを一括実行）
cmake -S engine -B engine/build/cpu-tests -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=OFF \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DBUILD_TESTING=ON
cmake --build engine/build/cpu-tests \
  --target test_mix_multi_lora test_mix_lora_edge_cases test_mix_lora_q8_inspect \
  -j"$(nproc)"
ctest --test-dir engine/build/cpu-tests -R "test_mix_.*lora" --output-on-failure

# 2) 単体 g++（CMake を使わず個別に即時コンパイル・実行する場合）
for src in test_mix_multi_lora test_mix_lora_edge_cases test_mix_lora_q8_inspect; do
  g++ -std=c++17 -O2 -Wall -Wextra -Iengine/include -Iengine/src/mix \
    "tests/${src}.cpp" -o "/tmp/${src}" && "/tmp/${src}"
done

# 3) Python unittest（serve アダプタ・ツール・ワイヤプロトコル・ベンチマーク・マージ関連を一括実行）
python3 -m unittest \
  tests/test_mix_serve_adapter.py \
  tests/test_mix_lora_tool.py \
  tests/test_mix_serve_lora_protocol.py \
  tests/test_bench_mix_lora.py -v
# 追加された mix LoRA テストも含めて一括検出実行する場合:
python3 -m unittest discover -s tests -p "test_*mix*lora*.py" -v

# 4) Node.js テスト（Desktop UI / Bridge の LoRA パネル設定永続化・STRATA_MIX_LORAS 生成）
node --test app/host/tests/mix-serve-desktop-bridge.test.mjs
```

### 8.2 ROCm 10.2 (`gfx1101`) での `strata-mix` ビルド

```bash
# ROCm 10.2 環境確認
rocm-smi --showproductname --showmeminfo vram
which hipcc

# CMake / Ninja で gfx1101 単一アーキテクチャビルド
cmake -S engine -B engine/build/hip-gfx1101 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101
cmake --build engine/build/hip-gfx1101 --target strata-mix -j"$(nproc)"
```

### 8.3 実機スモークテスト（マルチスタック + 0-SSD 確認）

```bash
unset STRATA_DRIVE_TEMP
export STRATA_HC_Q8=0
export STRATA_KV_FP8=0
export STRATA_HIP_SAFE_CAP_MIB=15360   # Win11: 14848 / Ubuntu Headless: 15872
export STRATA_MIX_PREFILL_CHUNK=1024

# 1) 事前検査（モデル未ロード）
./engine/build/hip-gfx1101/strata-mix --lora-info \
  --lora /models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8 \
  --lora-scaled /models/loras/Qwen4-35B-A3B-AntiSlop-v2.gguf 0.8

# 2) 実モデル + LoRA スタックで単発生成スモーク
./engine/build/hip-gfx1101/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --lora /models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8 \
  --lora-scaled /models/loras/Qwen4-35B-A3B-AntiSlop-v2.gguf 0.8 \
  --ctx 65536 --kv int8 --graph 1 \
  --ids 151644,872,198,108386,151645,198,151644,77091,198 \
  --max-tokens 64
```

### 確認ポイント（正常ログの目安）

- 各 LoRA ごとに `GGUF LORA LOADED [1]: ...` / `GGUF LORA LOADED [2]: ...` が出力され、Native `Q8_0` ファイルでは FP16 比 ~47% 削減された実 VRAM 消費が表示されること。
- `omp-v3-lora` の行に **`split_qkv_gate=30`** と **`+48.xx MiB FP16 VRAM`**（または Native Q8_0 時は **`+25.xx MiB Q8_0 VRAM`**）が表示されること。
- 実行ログの `PRE-LOAD VRAM` および推論中の `rocm-smi --showmeminfo vram` が `STRATA_HIP_SAFE_CAP_MIB` 未満に収まり、swap 発生ゼロ（0-SSD）であること。

---

## 9. `Qwen4-35B-A3B` `+α` LoRA カタログ & 推奨マルチスタック構成

### 9.0 ★最推奨フラッグシップ：All-In-One Super-LoRA（KnOTS + Norm-Balanced + Q8_0-Equalized 1 本統合）

9 種すべての実戦 LoRA を **順序非依存の干渉除去・層別ノルム安定化・疎 RFT 保護・Q8_0 誤差最小化・二重検閲解除ゼロ・マルチアダプタ起動オーバーヘッドゼロ** で 1 本の Native `Q8_0` GGUF へ統合する、本リポジトリの **第一推奨フラッグシップ構成（`all_in_one_super_lora`）** です。

#### フラッグシップコマンド（SOTA Super-LoRA ビルド & 自動チューニング）

```bash
# 1) フラッグシップ 1 本統合ビルド（KnOTS + Norm-Balanced + Sparse Protection + Q8_0-Equalized + ALS Q8_0 補償 + Dead-Rank 剪定）
python3 scripts/mix_lora_tool.py build-super-lora \
  --preset all_in_one_super_lora \
  --method knots \
  --norm-cap-ratio 1.35 \
  --sparse-layer-boost 1.15 \
  --svd-energy 0.99 \
  --out-dtype q8_0 \
  --q8-refine-iters 2 \
  --prune-threshold 0.0001

# 2) Pre-Flight Quality Certificate（事前品質証明書）検証: Q8_0 SNR (dB)・層別ノルム・OS 別 VRAM 予算・0-SSD 監査
python3 scripts/mix_lora_tool.py verify-super-lora \
  /models/loras/Qwen4-35B-A3B-AllInOne-Super-LoRA-q8_0.gguf \
  --os-profile ubuntu_2404_display

# 3) オートチューン事前監査（--dry-run: VRAM 予算・0-SSD 不変条件・探索計画の確認）
python3 scripts/bench_mix_lora.py \
  --auto-tune-super-lora \
  --preset all_in_one_super_lora \
  --os-profile ubuntu_2404_display \
  --dry-run

# 4) 実機オートチューン実行（KLD-Pareto 最適 Super-LoRA の自動選定）
python3 scripts/bench_mix_lora.py \
  --auto-tune-super-lora \
  --preset all_in_one_super_lora \
  --os-profile ubuntu_2404_display
```

> VRAM 上限を MiB 単位で厳密指定したい場合は、`build-super-lora` に `--rank-budget-mib <MiB>` を併用します（下記の適応型レイヤ別ランク配分を参照）。

#### なぜ 1 本の KnOTS + Norm-Balanced + Q8_0-Equalized Super-LoRA が 9 本の単純スタックを上回るのか

9 本の LoRA を推論時に単純加算（$\Delta W_{\text{naive}} = \sum_{i=1}^{9} s_i B_i A_i$）すると、(a) 複数アダプタ間の逆向き更新が衝突・過ステアリングを起こし、(b) 重複が集中する層で Frobenius ノルムが跳ね上がって MMLU 低下や反復ループを招き、(c) 疎な RFT アダプタが密なアダプタに埋没し、(d) 9 本分のカーネル起動・中間加算と未圧縮ランク分の VRAM/帯域を消費します。新しい SOTA Super-LoRA パイプラインは、以下の **7 段階の数学的最適化** でこれらを同時に解消します。

1. **順序非依存 KnOTS 部分空間マージ（`--method knots`）**
   - **仕組み（数式）**: 各アダプタの有効差分 $\Delta W_i = s_i B_i A_i \in \mathbb{R}^{m \times n}$ を全 $K$ 本まとめて結合し、共通の結合特異値分解（Joint SVD）
     $$[\Delta W_1, \dots, \Delta W_K] = U \Sigma V^\top$$
     で全アダプタを同一の直交基底 $U$ へ射影します（各アダプタの射影係数 $Z_i = U^\top \Delta W_i$）。この共有基底上で TIES のマグニチュード剪定と符号多数決 $s^* = \operatorname{sign}\!\left(\sum_{i=1}^{K} Z_i\right)$ を行い、支配符号と一致する成分のみを統合して $\Delta W_{\text{KnOTS}} = U Z_{\text{elected}}$ を再構成します。
   - **効果**: 従来の逐次 Gram-Schmidt（`--method orthogonal`）と異なり **アダプタの並び順に一切依存せず**、協調する方向成分は互いに補強され、対立する干渉成分のみが正確に剪定されます。

2. **レイヤ別ノルム平滑化（Per-Layer Norm Equalization: `--norm-cap-ratio 1.35`）**
   - **仕組み（数式）**: ターゲット層 $\ell$ における単体アダプタ基準ノルム $N_{\text{ref},\ell} = \max_i \|\Delta W_{i,\ell}\|_F$ に対し、マージ後の Frobenius ノルムが上限比 $\tau = 1.35$ を超えないよう方向を保ったままスケーリングします。
     $$\Delta W'_{\ell} = \Delta W_{\ell} \cdot \min\!\left(1,\; \frac{\tau \cdot N_{\text{ref},\ell}}{\|\Delta W_{\ell}\|_F + \varepsilon}\right)$$
   - **効果**: 複数アダプタが密に重複する中〜後半層（**`blk.18..39`**）での局所的なノルムスパイクを抑え込み、出力分布の破綻による MMLU 劣化や生成ループを防止します。

3. **疎レイヤ保護（Sparse-Layer Protection: `--sparse-layer-boost 1.15`）**
   - **仕組み（数式）**: `stem_rft_v4`（**`blk.11, 15, 19`**）や `cot_compress_rft`（**`blk.3, 7, 11`**）のように少数層へピンポイントで介入する疎 RFT ターゲット層 $\ell \in \mathcal{S}_{\text{sparse}}$ に対し、保護ゲイン $\gamma_{\text{sparse}} = 1.15$ を適用します（上限ノルム制約内で適用）。
     $$\Delta W''_{\ell} = \gamma_{\text{sparse}} \cdot \Delta W'_{\ell} \quad (\ell \in \mathcal{S}_{\text{sparse}})$$
   - **効果**: 全 40 層に作用する密なアダプタ群に埋もれることなく、STEM 推論や CoT 圧縮の局所的な鋭さを維持します。

4. **`Q8_0` スペクトル均衡ファクタ等化（`q8_equalize`）**
   - **仕組み（数式）**: 低ランク分解 $\Delta W = B A$（$B \in \mathbb{R}^{m \times r},\, A \in \mathbb{R}^{r \times n}$）の各ランク成分 $j \in \{1, \dots, r\}$ について、列 $b_j$ と行 $a_j$ の $\ell_\infty$ ノルム比から対角スケーリング行列 $D = \operatorname{diag}(c_1, \dots, c_r)$ を構成します。
     $$c_j = \sqrt{\frac{\|b_j\|_\infty}{\|a_j\|_\infty + \varepsilon}}, \qquad B' = B D^{-1}, \qquad A' = D A$$
     厳密算術上で **$B' A' = (B D^{-1})(D A) = B A$ の完全恒等式** を満たしたまま、各ランクで $\|b'_j\|_\infty = \|a'_j\|_\infty = \sqrt{\|b_j\|_\infty \|a_j\|_\infty}$ に均衡化します。
   - **効果**: 32 要素ブロックごとの最大絶対値で量子化する `Q8_0`（`34 bytes/block`、FP16 比 `34/64 = 0.53125` = `-46.88%`）において、`A` と `B` のダイナミックレンジ偏りによる丸め誤差を最小化し、`ΔKLD <= 0.005` の品質基準を安定して満たします。

5. **適応型レイヤ別ランク配分（Adaptive Per-Layer Rank Allocation: `--rank-budget-mib`）**
   - **仕組み（数式）**: 全層・全射影 $\ell$ の特異値 $\{\sigma_{\ell,1} \ge \sigma_{\ell,2} \ge \dots\}$ と 1 ランク追加あたりの実バイト増分 $\Delta \text{bytes}_\ell$（$m_\ell + n_\ell$ 要素分の `Q8_0` / `FP16` 格納サイズ）から、**1 バイトあたりの限界スペクトルエネルギー** を計算し、モデル全体で大きい順にランクを配分します。
     $$g(\ell, r) = \frac{\sigma_{\ell, r}^2}{\Delta \text{bytes}_\ell}$$
   - **効果**: 全層を一律ランクで切る無駄を排し、情報密度の高い層へ優先的にランクを割り当てながら、指定した `--rank-budget-mib` の VRAM 上限へ正確に収めます。

6. **ALS `Q8_0` 量子化誤差補償（ALS Q8_0 Quantization Error Compensation: `--q8-refine-iters 2`）+ Q8_0 SNR (dB) テレメトリ**
   - **仕組み（数式）**: `out_dtype == "q8_0"` 出力時、等化後のファクタ $(B, A)$ を単純に 1 回丸めるのではなく、交互最小二乗法（Alternating Least Squares, ALS）を `--q8-refine-iters 2` 回反復します。各反復で一方を `Q8_0` 逆量子化済み $\hat{A} = Q_8(A)$ に固定したままターゲット $\Delta W$ に対する残差最小解 $B^* = \Delta W \hat{A}^	op (\hat{A}\hat{A}^	op + \lambda I)^{-1}$ を更新して $\hat{B} = Q_8(B^*)$ を再量子化し、続けて $\hat{B}$ 固定下で $A^* = (\hat{B}^	op \hat{B} + \lambda I)^{-1} \hat{B}^	op \Delta W$ を更新して $\hat{A} = Q_8(A^*)$ を再量子化します。
   - **Q8_0 SNR (dB) テレメトリ**: 各ターゲット層および全体について量子化前後の信号対雑音比
     $$	ext{SNR}_{	ext{Q8\_0}} = 10 \log_{10}\!\left(rac{\|\Delta W\|_F^2}{\|\Delta W - \hat{B}\hat{A}\|_F^2 + arepsilon}ight)\;[	ext{dB}]$$
     を記録・出力します。ALS 2 反復により単純丸め比で Q8_0 SNR (dB) が改善し、`ΔKLD <= 0.005` 基準へのマージンが広がります（`--q8-refine-iters 0` で無効化可能、`--out-dtype f16` では省略）。

7. **デッドランク剪定（Dead-Rank Pruning: `--prune-threshold 1e-4`）**
   - **仕組み（数式）**: SVD 分解後、最大特異値 $\sigma_1$ に対する相対比が閾値未満となる寄与ゼロ近傍の特異成分 $\sigma_k / \sigma_1 < 	au_{	ext{prune}}$（既定 `1e-4` = `0.0001`）を自動的に切り落とします。
   - **効果**: 複数 LoRA 合成時に発生しやすい数値ノイズ由来の「死んだランク」を除去し、無駄な GPU VRAM と Decode 帯域消費を削減しながら `Q8_0` ブロックダイナミックレンジを健全に保ちます（`--prune-threshold 0` で無効化可能）。

#### `verify-super-lora` 事前品質証明書（Pre-Flight Quality Certificate）

ビルド直後の Super-LoRA を実機推論へ投入する前に、1 コマンドで健全性を自動監査する事前検証サブコマンドです。

```bash
python3 scripts/mix_lora_tool.py verify-super-lora \
  /models/loras/Qwen4-35B-A3B-AllInOne-Super-LoRA-q8_0.gguf \
  --os-profile ubuntu_2404_display
```

- **監査項目**:
  1. **GGUF スキーマ & テンソル整合性**: `lora_a` / `lora_b` ペア対応、`Q8_0` ブロック境界（32 要素アラインメント）、`NaN`/`Inf` ゼロ、デッドランク残存有無。
  2. **Q8_0 SNR (dB) & 層別ノルム健全性**: ビルド時テレメトリの Q8_0 SNR (dB) 水準および全 40 層（特に `blk.18..39`）の Frobenius ノルム異常スパイク有無を判定。
  3. **OS プロファイル別 0-SSD VRAM 予算適合**: 指定した `--os-profile`（`windows_11_wddm` `14,848 MiB` / `ubuntu_2404_display` `15,360 MiB` / `ubuntu_2404_headless` `15,872 MiB`）で 512 MiB 安全マージン内に収まるかを検証し、Pre-Flight Quality Certificate（PASS / WARN / FAIL サマリー）を出力。

- **運用上の 4 つの柱（既存不変条件の維持）**:
  1. **単一スロット実行（起動オーバーヘッドゼロ）**: 推論時は 1 本の Native `Q8_0` アダプタとして実行され、9 本個別適用時のカーネルディスパッチ・中間加算オーバーヘッドを排除。
  2. **最小 VRAM フットプリント**: 未マージ 9 本合計の **`394.22 MiB` FP16（未マージ Native `Q8_0`: `209.43 MiB`）** から、KnOTS + SVD `0.99`（または `--rank-budget-mib`）+ `q8_equalize` Native `Q8_0` 圧縮により最小 VRAM へ集約。
  3. **単一 Uncensored 柱（`Heretic v3`）で過剰アブレーションゼロ**: 検閲解除の柱を **`heretic_v3` 1 本のみ** に固定（`Heretic v2` / `Cyber` / `AtomicChat Uncensored` / `OpenUncensored r2` を混在させない）し、補助補修の **`atomic_repair`** を組み合わせることで二重検閲解除競合を完全回避。
  4. **ライブ 9 本同時スタックにも完全対応（`kMixLoraBatchMaxSlots = 16`）**: 推論中に `LORA_SCALE` / `POST /v1/loras/scale` で各アダプタを個別に ON/OFF・微調整したい場合も、エンジン側の Fused Batch 上限 **`kMixLoraBatchMaxSlots = 16`** により 9 本そのままのライブ同時スタック（Native `Q8_0` で `209.43 MiB`）がネイティブ動作します。

#### `all_in_one_super_lora` 構成内訳（9 LoRA・`394.22 MiB` FP16 生合計 / `209.43 MiB` Native `Q8_0` 未マージ）

| # | カタログ ID | ファイル名 | 推奨倍率 | FP16 VRAM | Native `Q8_0` VRAM | 役割・干渉設計 |
| :---: | --- | --- | :---: | ---: | ---: | --- |
| 1 | `japanese_fix_lite` | `Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf` | `1.0` | `32.00 MiB` | `17.00 MiB` | 日本語自然さ・語彙補正（軽量版） |
| 2 | `heretic_v3` | `Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf` | `1.0` | `190.40 MiB` | `101.15 MiB` | **単一 Uncensored 柱**（拒否 `2/208`・MMLU `-0.07pt`・ルーテッド MoE 非接触・MTP 完全一致） |
| 3 | `atomic_repair` | `Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` | `1.0` | `3.82 MiB` | `2.03 MiB` | 整合性・精度・応答効率の超軽量補修（競合ガード除外対象） |
| 4 | `omp_v3` | `Qwen4-35B-A3B-omp-v3-lora-f16.gguf` | `0.8` | `48.00 MiB` | `25.50 MiB` | 推論・指示追従強化（GDN `attn_qkv_gate` 共有 `A` 最適化） |
| 5 | `antislop_v2` | `Qwen4-35B-A3B-AntiSlop-v2.gguf` | `1.0` | `26.00 MiB` | `13.81 MiB` | DPOP 出力品質補正・AI 定型句抑制（MTP 受容率維持） |
| 6 | `swiftfly_2_0` | `Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf` | `0.6` | `43.00 MiB` | `22.84 MiB` | 汎用チャット・高速推論補強（Dense Trunk 競合抑制倍率） |
| 7 | `pi_coding_070` | `Qwen4-35B-A3B-Pi-LoRA-f16.gguf` | `0.5` | `48.00 MiB` | `25.50 MiB` | コーディング・エージェント対話強化（Dense Trunk 競合抑制倍率） |
| 8 | `stem_rft_v4` | `qwen4_stem_rft_v4.gguf` | `0.5` | `1.00 MiB` | `0.53 MiB` | 数学・科学・論理推論 RFT（`blk.11/15/19` 疎ターゲット） |
| 9 | `cot_compress_rft` | `qwen4_cot_compress_rft.gguf` | `0.8` | `2.00 MiB` | `1.06 MiB` | 思考連鎖（CoT）圧縮によるトークン効率向上 |
| **合計** | **`all_in_one_super_lora`** | **9 本未マージ合計 → 1 本 Super-LoRA `Q8_0` へ統合** | — | **`394.22 MiB`** | **`209.43 MiB`** | **二重検閲解除競合 `0`・Fused Batch `kMixLoraBatchMaxSlots = 16` 対応** |

```bash
# 未マージ 9-LoRA スタック vs 1 本統合 Super-LoRA Q8_0 のベンチマーク比較（dry-run / 実機共通）
python3 scripts/bench_mix_lora.py --dry-run \
  --stack-profile all_in_one_super_lora \
  --super-lora-q8 /models/loras/Qwen4-35B-A3B-AllInOne-Super-LoRA-q8_0.gguf \
  --os-profile linux-display --ctx 65536 --kv int8 --compounding-report
```

`strata-mix`（RX 7800 XT / 0-SSD）上で実運用検証済みの **`Qwen4-35B-A3B` 実 LoRA カタログ（全 9 種）** をまとめています。新規検証済みの軽量日本語補正 **`japanese_fix_lite`**（`31.7 MiB` FP16 / `~17 MiB` Q8_0）と DPOP 出力品質補正 **`antislop_v2`**（`26.3 MiB` FP16 / `~14 MiB` Q8_0）を追加し、VRAM 効率と MTP 互換性を両立する軽量 5-LoRA スタック **`ja_lite_omp_antislop`**（`~110 MiB` FP16 / `~59 MiB` Q8_0）を推奨構成として収録しています。全エントリは `scripts/mix_lora_tool.py presets`（`LORA_ALPHA_CATALOG`）からも参照・VRAM 予算チェックが可能です。

### 9.1 `+α` LoRA カタログ一覧（全 9 種）

| LoRA（カタログ ID） | Hugging Face リポジトリ / ファイル名 | FP16 / Native Q8_0 VRAM | ターゲット層 | 推奨倍率 | スタック互換・チューニングメモ |
| --- | --- | ---: | --- | :---: | --- |
| **Japanese-Fix Lite**<br>(`japanese_fix_lite`) ★推奨 | `OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA`<br>`Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf` | `31.7 MiB` / **`~17 MiB`** | 日本語補正ターゲット層（軽量版） | `1.0` | **240 MiB の Heretic-v2 バンドル比で約 208 MiB 削減**する純粋な日本語補正 LoRA。`japanese_fix` とは排他利用（同時積載不要） |
| **AntiSlop v2 (DPOP)**<br>(`antislop_v2`) ★新規 | `Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA`<br>`Qwen4-35B-A3B-AntiSlop-v2.gguf` | `26.3 MiB` / **`~14 MiB`** | Dense Trunk 射影層（DPOP 学習） | `0.8`<br>（範囲 `0.7–1.0`） | AI 特有の冗長定型句・スロップ表現を抑制する DPOP AntiSlop v2。**MTP 投機デコードの受容率を維持**しつつ文体品質を改善 |
| **Japanese-Fix (Heretic-v2)**<br>(`japanese_fix`) | ローカル / OS-Software<br>`Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf` | `~240 MiB` / `~127.5 MiB` | 全 40 層（Attention / GDN / Shared Expert 等） | `1.0` | Heretic-v2 込みのフルバンドル版日本語 Fix。VRAM 優先時は `japanese_fix_lite` へ置換推奨。`OpenUncensored r2` 併用時は後者を控えめにする |
| **omp-v3**<br>(`omp_v3`) | `wolfiesch/Qwen4-35B-A3B-omp-v3-lora`<br>`Qwen4-35B-A3B-omp-v3-lora-f16.gguf` | `~48 MiB` / `~25.5 MiB` | 全 40 層 Dense Trunk（QSA `q/k/v/o`・GDN 融合 `attn_qkv_gate` / `ssm_out`） | `0.8`<br>（3 種併用時 `0.5–0.8`） | 推論・指示追従を強化（共有 `A` 行列最適化込み）。`Swiftfly 2.0`・`Pi Coding` と Dense Trunk 層が重複するため 3 種併用時は倍率を抑える |
| **Swiftfly 2.0**<br>(`swiftfly_2_0`) | `ponzles/Swiftfly-2.0-Qwen4-35B-A3B-LoRA-GGUF`<br>`Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf` | `~43 MiB` / `~22.8 MiB` | Dense Trunk（QSA / GDN Attention・射影層） | `0.7`<br>（3 種併用時 `0.5–0.8`） | 軽量・高速な汎用チャットおよび推論強化。`omp-v3`・`Pi Coding` とターゲットが重複するため同時積載時は過ステアリングに注意 |
| **STEM RFT v4**<br>(`stem_rft_v4`) | `changgunbao/Qwen4-35B-A3B-STEM-LoRA`<br>`qwen4_stem_rft_v4.gguf` | `~1 MiB` / `~0.5 MiB` | **`blk.11` / `blk.15` / `blk.19`**（特定 3 層） | `0.5`<br>（Vision 時は動的 `0.0`） | 数学・科学・論理推論を補強する超軽量 RFT。他 LoRA との干渉が極めて小さく、Vision リクエスト時は `POST /v1/loras/scale` で一時バイパス推奨 |
| **CoT Compress RFT**<br>(`cot_compress_rft`) | `changgunbao/Qwen4-35B-A3B-STEM-LoRA`<br>`qwen4_cot_compress_rft.gguf` | `~2 MiB` / `~1.1 MiB` | 少数ターゲット層（RFT 軽量アダプタ） | `0.8` | 思考連鎖（`<think>`）を圧縮してトークン効率を改善。超軽量で他アダプタと高相性 |
| **Pi Coding Agent LoRA**<br>(`pi_coding_070`) | `AtomicChat/Qwen4-35B-A3B-Pi-LoRA`<br>`Qwen4-35B-A3B-Pi-LoRA-f16.gguf` | `~48 MiB` / `~25.5 MiB` | Dense Trunk（QSA / GDN Attention・射影層） | `0.5`<br>（3 種併用時 `0.5–0.8`） | コーディング・エージェント対話特化。`omp-v3`・`Swiftfly 2.0` と Dense Trunk 層を共有するため 3 種同時適用時は倍率を控えめに調整 |
| **OpenUncensored rank-2 LoRA**<br>(`uncensored_r2`) | `OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`<br>`Qwen4-35B-A3B-Uncensored-LoRA.gguf` | `~138 MiB` / `~73.3 MiB` | 全 40 層（rank-2） | `0.35–0.5`<br>（カタログ既定 `0.5`） | 表現制約の緩和（rank-2）。`Japanese-Fix (Heretic-v2)` と重ねる際は `0.35–0.5` の控えめな倍率を維持。PEFT safetensors からは `mix_lora_merge.py from-safetensors` で変換可能 |

> - **軽量 5-LoRA 推奨スタック（`ja_lite_omp_antislop`）**: `japanese_fix_lite` (`31.7`) + `omp_v3` (`48`) + `antislop_v2` (`26.3`) + `stem_rft_v4` (`1`) + `cot_compress_rft` (`2`) = **`~110 MiB` FP16 / `~59 MiB` Native Q8_0**（ヘッダ・アラインメント端数込み）。
> - **既存 7 種フルスタック（`full_alpha_all`）**: `~521 MiB` FP16 / **`~277 MiB` Native Q8_0**。

### 9.2 互換性・チューニング上の重要ポイント

1. **`japanese_fix_lite` vs `japanese_fix`（Heretic-v2 バンドル）の使い分け**:
   `japanese_fix_lite`（`31.7 MiB` FP16 / `~17 MiB` Q8_0）は 240 MiB の Heretic-v2 バンドル比で **約 208 MiB の VRAM を節約**できます。日本語品質と長コンテキスト／Prefill Chunk のヘッドルームを最優先する日常運用では `japanese_fix_lite` を標準選択とし、`japanese_fix` との重複積載は避けてください。
2. **`antislop_v2`（DPOP AntiSlop v2）の MTP 受容率維持**:
   `antislop_v2`（`26.3 MiB` FP16 / `~14 MiB` Q8_0）は DPOP 学習によりベース分布からの過度な逸脱を抑えているため、`--mtp ... --spec auto` での **MTP 投機受容率を損なわずに** AI 定型句・冗長表現を低減できます。推奨倍率は `0.8`（`0.7–1.0`）です。
3. **`Japanese-Fix (Heretic-v2)` × `OpenUncensored r2` の重複緩和**:
   `japanese_fix` 自体がすでに Heretic ベースで検閲緩和されているため、`OpenUncensored r2` を重ねる場合は倍率を **`0.35–0.5`** と控えめに保ち、出力の崩れや過剰なトーン変化を防いでください。
4. **Dense Trunk 3 種（`omp-v3` / `Swiftfly 2.0` / `Pi Coding`）の同時スタック調整**:
   これら 3 本はいずれも Dense Trunk 側の Attention / GDN 射影層をターゲットに共有します。3 本すべてを同時に積む場合は、過ステアリング（過補正）を避けるため各倍率をやや下げて **`0.5–0.8`** の範囲に収めるか、`mix_lora_merge.py merge --method orthogonal` で直交化してください。
5. **`STEM RFT v4`（`blk.11/15/19`, `~1 MiB`）の Vision 動的バイパス**:
   テキスト・コード推論では **`scale=0.5`** を推奨しますが、Vision（画像入力）リクエスト時はベースモデルを再ロードせず `POST /v1/loras/scale` で動的に **`scale=0.0`** へ切り替え、終了後に `0.5` へ戻してください。

   ```bash
   # 例: index=3 にロードされた STEM RFT v4 を Vision リクエスト中だけ 0.0 へバイパス
   curl -s -X POST http://127.0.0.1:8080/v1/loras/scale \
     -H "Content-Type: application/json" \
     -d '{"index": 3, "scale": 0.0}' | jq .

   # テキスト / コード推論へ戻す際に scale=0.5 へ復帰
   curl -s -X POST http://127.0.0.1:8080/v1/loras/scale \
     -H "Content-Type: application/json" \
     -d '{"index": 3, "scale": 0.5}' | jq .
   ```

6. **`OpenUncensored r2`（PEFT safetensors → GGUF 変換）**:
   Hugging Face から PEFT `adapter_model.safetensors` 形式で取得した場合は、`scripts/mix_lora_merge.py from-safetensors` で `strata-mix` 互換 FP16 GGUF v3 へ変換できます。

   ```bash
   python3 scripts/mix_lora_merge.py from-safetensors \
     /models/hf_loras/Qwen4-35B-A3B-Uncensored-LoRA \
     -o /models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf \
     --architecture qwen4moe \
     --strict

   python3 scripts/mix_lora_tool.py inspect \
     /models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf
   ```

### 9.3 推奨スタック別 VRAM 予算サマリー（0-SSD・512 MiB 安全マージン）

ベースモデル（`12,735.5 MiB`）+ 固定ランタイム（`450.6 MiB`）= **`13,186.1 MiB`** に各スタックを加算した実測ベース予算です。

#### A. 軽量 5-LoRA スタック（`ja_lite_omp_antislop`: `~110 MiB` FP16 / `~59 MiB` Native Q8_0）

常駐小計（KV 除く）: **FP16 `13,296 MiB`** / **Native Q8_0 `13,245 MiB`**。

| OS プロファイル | 上限 (`safe_cap`) / 安全天井 (`-512 MiB`) | コンテキスト & KV | KV VRAM | 常駐合計 (FP16 / Q8_0) | 推奨 Prefill Chunk（推定ピーク Q8_0） | 判定（0-SSD / 512 MiB マージン） |
| --- | --- | --- | ---: | ---: | --- | --- |
| **Win11 WDDM** (`win11-wddm`) | `14,848 MiB` / `14,336 MiB` | 32K `INT8` | `352 MiB` | `13,648` / `13,597 MiB` | `1536` (`14,288 MiB`) | **余裕あり（推奨）** |
| | | 64K `INT8` | `704 MiB` | `14,000` / `13,949 MiB` | `512` (`14,179 MiB`) | **収まる** |
| **Ubuntu Display** (`linux-display`) | `15,360 MiB` / `14,848 MiB` | 64K `INT8` | `704 MiB` | `14,000` / `13,949 MiB` | `1536` (`14,640 MiB`) | **余裕あり（推奨）** |
| | | 128K `K8V4` | `983 MiB` | `14,279` / `14,228 MiB` | `1024` (`14,689 MiB`) | **収まる** |
| **Ubuntu Headless** (`linux-headless`) | `15,872 MiB` / `15,360 MiB` | 192K `K8V4` | `1,475 MiB` | `14,771` / `14,720 MiB` | `1024` (`15,181 MiB`) | **余裕あり（推奨）** |
| | | 256K `K8V4` | `1,966 MiB` | `15,262` / `15,211 MiB` | `256` (`15,326 MiB`) | **Q8_0 で安全マージン内** |

#### B. 全 7 種フルスタック（`full_alpha_all`: `~521 MiB` FP16 / `~277 MiB` Native Q8_0）

常駐小計（KV 除く）: **FP16 `13,707 MiB`** / **Native Q8_0 `13,463 MiB`**。

| OS プロファイル | 上限 (`safe_cap`) / 安全天井 (`-512 MiB`) | コンテキスト & KV | KV VRAM | 常駐合計 (FP16 / Q8_0) | 推奨 Prefill Chunk（推定ピーク FP16） | 判定（0-SSD / 512 MiB マージン） |
| --- | --- | --- | ---: | ---: | --- | --- |
| **Win11 WDDM** (`win11-wddm`) | `14,848 MiB` / `14,336 MiB` | 32K `INT8` | `352 MiB` | `14,059` / `13,815 MiB` | `512` (`14,289 MiB`) | **収まる（Q8_0 なら chunk 1024 可）** |
| | | 64K `K8V4` | `492 MiB` | `14,199` / `13,955 MiB` | `256` (`14,314 MiB`) | **収まる** |
| **Ubuntu Display** (`linux-display`) | `15,360 MiB` / `14,848 MiB` | 32K `INT8` | `352 MiB` | `14,059` / `13,815 MiB` | `1536` (`14,750 MiB`) | **余裕あり** |
| | | 64K `INT8` | `704 MiB` | `14,411` / `14,167 MiB` | `512` (`14,641 MiB`) | **収まる（Q8_0 なら chunk 1024 可）** |
| | | 96K `K8V4` | `737 MiB` | `14,444` / `14,200 MiB` | `512` (`14,675 MiB`) | **収まる** |
| **Ubuntu Headless** (`linux-headless`) | `15,872 MiB` / `15,360 MiB` | 64K `INT8` | `704 MiB` | `14,411` / `14,167 MiB` | `2048` (`15,333 MiB`) | **フル Chunk OK** |
| | | 96K `INT8` | `1,056 MiB` | `14,763` / `14,519 MiB` | `1024` (`15,224 MiB`) | **余裕あり** |
| | | 128K `K8V4` | `983 MiB` | `14,690` / `14,446 MiB` | `1024` (`15,151 MiB`) | **収まる（推奨）** |

```bash
# カタログ定義と全プリセット（ja_lite_omp_antislop / ja_omp_v3 / ja_omp_stem / coding_pi_compact / ja_swiftfly_uncensored / full_alpha_all）の OS 別 VRAM 予算を一括確認
python3 scripts/mix_lora_tool.py presets --ctx 32768 --kv int8
python3 scripts/mix_lora_tool.py presets --ctx 65536 --kv k8v4
```

### 9.4 コピー＆ペースト用 CLI & `STRATA_MIX_LORAS` 実例

#### A. 軽量 5-LoRA 推奨スタック（`ja_lite_omp_antislop`: `~110 MiB` FP16 / `~59 MiB` Native Q8_0）★標準推奨

`japanese_fix_lite`（`31.7 MiB`）+ `omp-v3`（`48 MiB`）+ `antislop_v2`（`26.3 MiB`）+ `stem_rft_v4`（`1 MiB`）+ `cot_compress_rft`（`2 MiB`）の 5 本構成です。従来の 240 MiB Heretic-v2 バンドルを使う 4-LoRA 構成（`~291 MiB`）より **約 181 MiB 軽量** でありながら、日本語補正・推論強化・AntiSlop（MTP 互換）・STEM・思考圧縮を 1 スタックで網羅します。

```bash
# 1) CLI フラグで指定（Ubuntu Display / 64K INT8 例）
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --lora /models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8 \
  --lora-scaled /models/loras/Qwen4-35B-A3B-AntiSlop-v2.gguf 0.8 \
  --lora-scaled /models/loras/qwen4_stem_rft_v4.gguf 0.5 \
  --lora-scaled /models/loras/qwen4_cot_compress_rft.gguf 0.8 \
  --ctx 65536 --kv int8 --graph 1 --serve

# 2) 環境変数 STRATA_MIX_LORAS で指定
export STRATA_MIX_LORAS="/models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8;/models/loras/Qwen4-35B-A3B-AntiSlop-v2.gguf@0.8;/models/loras/qwen4_stem_rft_v4.gguf@0.5;/models/loras/qwen4_cot_compress_rft.gguf@0.8"
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --ctx 65536 --kv int8 --graph 1 --serve
```

#### B. 4-LoRA Heretic-v2 構成（`ja_omp_stem`: `~291 MiB` FP16 / `~155 MiB` Q8_0）

`Japanese-Fix (Heretic-v2)` + `omp-v3` に超軽量な `STEM RFT v4`（`~1 MiB`）と `CoT Compress RFT`（`~2 MiB`）を追加した従来構成です。

```bash
# 1) CLI フラグで指定（Ubuntu Display / 64K INT8 例）
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --lora /models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8 \
  --lora-scaled /models/loras/qwen4_stem_rft_v4.gguf 0.5 \
  --lora-scaled /models/loras/qwen4_cot_compress_rft.gguf 0.8 \
  --ctx 65536 --kv int8 --graph 1 --serve

# 2) 環境変数 STRATA_MIX_LORAS で指定
export STRATA_MIX_LORAS="/models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8;/models/loras/qwen4_stem_rft_v4.gguf@0.5;/models/loras/qwen4_cot_compress_rft.gguf@0.8"
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --ctx 65536 --kv int8 --graph 1 --serve
```

#### C. 7-LoRA フルスタック（`full_alpha_all`: `~521 MiB` FP16 / `~277 MiB` Q8_0）

Dense Trunk 重複 3 種（`omp-v3` / `Swiftfly 2.0` / `Pi Coding`）を `0.5–0.65`、`OpenUncensored r2` を控えめな `0.4` にチューニングした構成例です（必要に応じて起動後に `POST /v1/loras/scale` で個別 ON/OFF・微調整が可能）。

```bash
# 1) CLI フラグで指定（Ubuntu Display / 64K INT8 または Win11 / 32K INT8 例）
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --lora /models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.65 \
  --lora-scaled /models/loras/Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf 0.6 \
  --lora-scaled /models/loras/qwen4_stem_rft_v4.gguf 0.5 \
  --lora-scaled /models/loras/qwen4_cot_compress_rft.gguf 0.8 \
  --lora-scaled /models/loras/Qwen4-35B-A3B-Pi-LoRA-f16.gguf 0.5 \
  --lora-scaled /models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf 0.4 \
  --ctx 65536 --kv int8 --graph 1 --serve

# 2) 環境変数 STRATA_MIX_LORAS で指定
export STRATA_MIX_LORAS="/models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.65;/models/loras/Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf@0.6;/models/loras/qwen4_stem_rft_v4.gguf@0.5;/models/loras/qwen4_cot_compress_rft.gguf@0.8;/models/loras/Qwen4-35B-A3B-Pi-LoRA-f16.gguf@0.5;/models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf@0.4"
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --ctx 65536 --kv int8 --graph 1 --serve
```

### 9.5 Uncensored LoRA ラインナップ（`Heretic v3` フラッグシップ・`Cyber`・`AtomicChat + Repair`・`ZeroWw`）

`Qwen4-35B-A3B` 向けの検閲緩和（Uncensored）LoRA は、Hugging Face 公開メトリクスおよび `strata-mix` の Native `Q8_0`（`34/64 = 0.53125`、実 **`46.88%`** VRAM 削減）適合性に基づき、以下の 4 系統（+ 従来 `Heretic v2` 比較）で整理しています。

| LoRA（役割） | リリース / 方式 | 拒否率 (Refusals) | MMLU Δ / 精度 | KL / 効率メトリクス | FP16 VRAM | Native `Q8_0` VRAM (`-46.88%`) | 特徴・推奨用途 |
| --- | --- | ---: | --- | --- | ---: | ---: | --- |
| **Heretic v3** ★フラッグシップ | `2026-12-12` リリース<br>Dense/Shared 2D 層限定（ルーテッド MoE 非接触） | **`2/208`** | **`-0.07pt`**<br>（`Heretic v2` 比 **`+0.96pt`**） | KL **`0.0465 / 0.0560`**<br>ルーテッド MoE 変更 **`0`** | `190.4 MiB` | **`101.15 MiB`** | **MTP ビット完全一致**・**`launch_mix_lora_batch_2d_q8_0` 100% 対象**。`japanese_fix_lite` との組み合わせで `Heretic v2` を完全置換 |
| **Cyber**（コーディング保護） | coding-PC 直交化（coding-PC orthogonalized） | — | コーディング主成分を直交保護 | コード生成能力の劣化を抑制 | `70.94 MiB` | **`37.69 MiB`** | コーディング用途特化。`Pi-Coding`・`japanese_fix_lite`・`cot_compress_rft` と組み合わせる `ja_cyber_coding_uncensored` 推奨 |
| **AtomicChat Uncensored + Repair** | Uncensored + Repair 2 本ペア | **`0/20`** | **`84.38% -> 86.13%`**<br>（`+1.75pt`） | トークン **`-19.1%`**<br>生成時間 **`-17.1%`** | `102.32 + 3.82 = 106.14 MiB` | **`54.36 + 2.03 = 56.39 MiB`** | 拒否ゼロかつ Repair LoRA で精度向上・思考短縮を両立（`ja_atomic_uncensored_repair`） |
| **ZeroWw GGUF (`OpenUncensored r2`)** | `OpenUncensored r2` の GGUF ビルド済み版 | — | 全 40 層 rank-2 | 手動 `safetensors -> GGUF` 変換不要 | `~138 MiB` | **`~73.31 MiB`** | `OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA` の即時利用向け GGUF ビルド |
| *Heretic v2（旧世代・非推奨）* | 旧フルバンドル（`japanese_fix` 同梱） | `17/208` | `-1.03pt`（対ベース） | ルーテッド MoE 層にも介入 | `240.0 MiB` | `127.50 MiB` | `Heretic v3` + `japanese_fix_lite` により完全後継化 |

#### なぜ `Heretic v3` + `japanese_fix_lite` が `Heretic v2` を置き換えるのか

1. **拒否率の大幅改善（`2/208` vs `17/208`）**: `Heretic v2` の 17 件から 2 件へ削減。
2. **MMLU の実質無劣化（`-0.07pt`、対 `Heretic v2` で `+0.96pt`）**: ベースモデル比 `-0.07pt`（KL `0.0465 / 0.0560`）に抑え、`Heretic v2` の `-1.03pt` から知能低下を解消。
3. **ルーテッド MoE エキスパート接触数 `0` & `launch_mix_lora_batch_2d_q8_0` 100% 適合**: 256 エキスパートの 3D MoE テンソルを一切変更しないため、全テンソルが **Fused Batch 2D Q8_0 LoRA GEMV** の高速バッチ経路へ乗り、MoE ディスパッチのオーバーヘッドが増えません。
4. **MTP ビット完全一致（MTP bit-identical）**: ドラフター側の出力分布を崩さないため、`--mtp ... --spec auto` の投機デコード受容率を維持できます。
5. **モジュール分離と省 VRAM**: `Heretic v3`（`190.4 MiB` FP16 / `101.15 MiB` Q8_0）+ `japanese_fix_lite`（`31.7 MiB` FP16 / `16.84 MiB` Q8_0）の合計は **`222.1 MiB` FP16 / `117.99 MiB` Q8_0** となり、旧 `Heretic v2` 単体（`240.0 MiB` FP16 / `127.50 MiB` Q8_0）より軽量です。

#### 二重検閲解除（Double-Uncensoring）競合ガード

`Heretic v3`・`Heretic v2`・`Cyber`・`AtomicChat Uncensored`・`OpenUncensored r2`（`ZeroWw` 含む）のうち **2 本以上を同時に有効（`scale > 0`）** としてスタックすると、過ステアリングや ΔKLD 急増を招きます。`scripts/bench_mix_lora.py` の干渉チェック（`detect_double_uncensoring_conflicts()` / `evaluate_stack_interference()`）は二重検閲解除構成を自動検出し、`double_uncensoring_flagged=True`・`status="WARN"` として警告します。なお、ペア運用の補助アダプタである **`AtomicChat Repair`** は単独の検閲解除アダプタとは見なされず、`AtomicChat Uncensored` と併用しても誤検知されません。

#### ワンコマンド取得 & Native `Q8_0` 量子化・ベンチマーク

```bash
# 1) フラッグシップ構成（ja_heretic_v3_omp_antislop）を一括ダウンロード＆Native Q8_0 化（-46.88% VRAM）
python3 scripts/mix_lora_tool.py download --preset ja_heretic_v3_omp_antislop --quantize-q8

# 2) 新規 Uncensored 3 プリセットの dry-run VRAM 予算・FP16 vs Q8_0 比較・競合ガード監査
python3 scripts/bench_mix_lora.py --dry-run   --stack-profile ja_heretic_v3_omp_antislop,ja_cyber_coding_uncensored,ja_atomic_uncensored_repair   --os-profile linux-display --ctx 65536 --kv int8
```

---

## 10. 実測ベース最適化アーキテクチャ（Native Q8_0・直交マージ・Fused Batch GEMV・KLD-Pareto 検証）

RX 7800 XT (`gfx1101`, 16 GiB VRAM) 上でのマルチ LoRA 運用では、推測や合成スコアではなく **5 つの実測メトリクス（VRAM ヘッドルーム、アダプタ間コサイン干渉、量子化／マージ誤差 `ΔKLD <= 0.005`、生成スループット `tok/s`、0-SSD 不変条件）** を基準に最適化と受け入れ判定を行います。

### 10.1 Native `Q8_0` GPU 格納 & `gfx1101` Q8_0 GEMV（実 ~47% VRAM・帯域削減）

`Q8_0` (`ttype=8`) 形式の GGUF LoRA は、CPU 側で FP16 へ展開せず **32 要素あたり 34 bytes（FP16 は 64 bytes、比率 `34/64 = 0.53125`）のまま GPU VRAM へ常駐**し、`gfx1101` 専用 Q8_0 GEMV カーネルでオンザフライ逆量子化しながら加算します。

| スタック構成 | FP16 常駐 VRAM | Native `Q8_0` 常駐 VRAM | 実削減量（割合） | 0-SSD ヘッドルームへの効果 |
| --- | ---: | ---: | ---: | --- |
| **`all_in_one_super_lora`**（9 LoRA ★フラッグシップ） | `394.22 MiB` | **`209.43 MiB`**（未マージ） | **`-184.79 MiB` (-46.88%)** | 1 本 SOTA マージ (`--method knots --norm-cap-ratio 1.35 --sparse-layer-boost 1.15 --svd-energy 0.99 --out-dtype q8_0` + `q8_equalize` / `--rank-budget-mib`) で起動オーバーヘッドゼロ・最小 VRAM。ライブ 9 本も `kMixLoraBatchMaxSlots = 16` で実行可 |
| **`ja_lite_omp_antislop`**（5 LoRA 標準推奨） | `109.0 MiB` | **`57.91 MiB`** | **`-51.09 MiB` (-46.88%)** | Ubuntu Headless 256K `K8V4` が 512 MiB マージン内へ収束 |
| **`ja_heretic_v3_omp_antislop`**（フラッグシップ Uncensored） | `299.4 MiB` | **`159.06 MiB`** | **`-140.34 MiB` (-46.88%)** | `Heretic v3` 含む 6 本全量が `launch_mix_lora_batch_2d_q8_0` 対象 |
| **`ja_cyber_coding_uncensored`**（コーディング保護） | `152.94 MiB` | **`81.25 MiB`** | **`-71.69 MiB` (-46.88%)** | coding-PC 直交化 `Cyber` + `Pi-Coding` を省 VRAM で常駐 |
| **`ja_atomic_uncensored_repair`**（AtomicChat + Repair） | `212.14 MiB` | **`112.70 MiB`** | **`-99.44 MiB` (-46.88%)** | Uncensored + Repair + `omp-v3` + `AntiSlop v2` を 113 MiB 未満で運用 |
| **Dual LoRA**（旧 Heretic-v2 + `omp-v3`） | `288.0 MiB` | **`153.00 MiB`** | **`-135.00 MiB` (-46.88%)** | Win11 / Ubuntu Display で Prefill Chunk を 1 段引き上げ可能 |
| **`full_alpha_all`**（7 LoRA フル） | `520.0 MiB` | **`276.25 MiB`** | **`-243.75 MiB` (-46.88%)** | 64K `INT8`（Ubuntu Display）で chunk `512 → 1024` へ拡張可能 |

### 10.2 コサイン干渉計測 & 直交マージ（`scripts/mix_lora_merge.py`）

複数アダプタを同一ターゲット層（特に Dense Trunk の `omp-v3` / `Swiftfly 2.0` / `Pi Coding`）へ単純加算すると、方向成分の衝突による過ステアリングやロジット劣化が生じます。`scripts/mix_lora_merge.py` で事前計測と直交化を行います。

- **干渉診断（`synergy-matrix`）**: 全ペアのターゲット別コサイン類似度と干渉スコアを算出し、高干渉ペアに対する倍率調整・直交化の要否を数値で判定。
- **順序非依存 KnOTS 部分空間マージ（`--method knots` ★フラッグシップ推奨）**: 全アダプタを結合 SVD の共有基底へ揃えてから TIES 符号多数決を行うことで、並び順に依存せず干渉成分を剪定（詳細は 9.0 節）。
- **層別ノルム平滑化・疎レイヤ保護・適応ランク配分（`--norm-cap-ratio 1.35` / `--sparse-layer-boost 1.15` / `--rank-budget-mib`）**: `blk.18..39` のノルムスパイク抑制、`blk.3,7,11,15,19` 等の疎 RFT 保護、限界スペクトルエネルギー／バイト比による厳密 VRAM 配分を適用。
- **Gram-Schmidt 直交射影（`--method orthogonal`）**: 先行アダプタと平行な方向成分を除去し、Dense Trunk 重複アダプタ間の干渉を抑制。
- **TIES / DARE（`--method ties --ties-density 0.5` / `--method dare`）**: 上位マグニチュード抽出＋符号多数決（TIES）または疎リサンプリング（DARE）で衝突を緩和。
- **`Q8_0` スペクトル均衡等化（`q8_equalize`）+ ALS `Q8_0` 誤差補償（`--q8-refine-iters 2`）+ デッドランク剪定（`--prune-threshold 1e-4`）+ Native `Q8_0` 直接出力（`--out-dtype q8_0`）**: `B'A' == BA` 恒等式を保ったままランク別 $\ell_\infty$ ノルムを均衡化し、さらに ALS 2 反復による `Q8_0` 量子化残差補償と相対特異値 `1e-4` 未満のデッドランク剪定を適用。ビルド結果には各層・全体の **Q8_0 SNR (dB) テレメトリ** が出力され、実行時の VRAM とメモリ帯域を約 47%（`34/64`）削減しつつ `ΔKLD <= 0.005` 基準を満たします。

```bash
# 1) アダプタ間のコサイン類似度・干渉マトリクスを事前計測
python3 scripts/mix_lora_merge.py synergy-matrix \
  /models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf@1.0 \
  /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8 \
  /models/loras/Qwen4-35B-A3B-AntiSlop-v2.gguf@0.8

# 2) Gram-Schmidt 直交マージ + Native Q8_0 (~47% 削減) で 1 本へ統合
python3 scripts/mix_lora_merge.py merge \
  /models/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf@1.0 \
  /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8 \
  /models/loras/Qwen4-35B-A3B-AntiSlop-v2.gguf@0.8 \
  --method orthogonal --out-dtype q8_0 \
  -o /models/loras/qwen4-ja-lite-omp-antislop-orthogonal-q8_0.gguf --json
```

### 10.3 Fused Batch GEMV・共有 `A` 行列・ゼロオーバーヘッド実行経路

`engine/src/mix/mix_main.cpp` と `engine/src/mix/mix_mtp_drafter.hpp` では、複数 LoRA 同時適用時のカーネル起動オーバーヘッドとミュート時の無駄な転送を排除しています。

- **Fused Batch 2D Q8_0 LoRA GEMV（`launch_mix_lora_batch_2d_q8_0`・`kMixLoraBatchMaxSlots = 16`）**: 最大 **`kMixLoraBatchMaxSlots = 16` スロット** の 2D Native `Q8_0` LoRA（QSA / GDN / Shared Expert 射影）を 1 回のバッチ融合カーネル起動でまとめて実行し、入力活性化 `x` の再利用と `gfx1101` カーネル起動オーバーヘッド削減を両立します（9 本構成の `all_in_one_super_lora` もライブ同時スタック可能；最高速度・最小 VRAM 狙い時は `build-super-lora` で 1 本へ統合推奨）。ルーテッド MoE エキスパートに触れない `Heretic v3`（0 routed experts）や `japanese_fix_lite`・`omp_v3`・`antislop_v2` は **100% この融合 2D Q8_0 経路の対象** です。分割済み `gdn_qkv` / `gdn_z` では `mix_dense_lora_pair_shared_a_add_*` により `A x` 中間結果を LDS 再利用し 1 カーネルで加算します。
- **Fused Batch 3D MoE `Q8_0` GEMV（`launch_mix_lora_batch_3d_moe_q8_0`）**: ルーテッド MoE 層の全 3 射影（`moe_gate` / `moe_up` / `moe_down`、3D テンソル `n_exp=256`）において、複数 Native `Q8_0` LoRA スロットを 1 回の融合 3D MoE バッチカーネル起動で選択済みトップ-K エキスパートのみへ適用します。アダプタごとの逐次ディスパッチと不要な全エキスパート計算を同時に排除し、RDNA3 (`gfx1101`) 上で 3D MoE LoRA 適用時の帯域・起動オーバーヘッドを最小化します。
- **MTP ドラフター Native `Q8_0` `lm_head` LoRA 対応**: `MixMtpDrafter`（`engine/src/mix/mix_mtp_drafter.hpp`）が `output.weight`（`2048 -> vocab`）の Native `Q8_0` LoRA を CPU 側で FP16 へ逆量子化せず GPU 上で直接実行します。語彙サイズの大きい `lm_head` LoRA でも ~47% の VRAM・帯域削減を維持しつつ、本体と MTP ドラフター間のロジット整合性と投機デコード受容率を保ちます。
- **ゼロスケール完全スキップ（`scale == 0.0f`）**: Decode / Verify / Prefill / MoE（`moe_gate`・`moe_up`・`moe_down`）/ `lm_head` および `MixMtpDrafter` の全ディスパッチ経路で `scale == 0.0f` を即時スキップ。Prefill の H2D 転送や融合 SwiGLU+FWHT 判定も `has_active_lora()` で制御するため、ミュート中のアダプタは **GPU 計算オーバーヘッドゼロ** です。
- **レイヤー別スケーリング live env 配線（`STRATA_MIX_LORA_LAYER_SCALES` & `LORA_LAYER_MASK`）**: 起動時に環境変数 **`STRATA_MIX_LORA_LAYER_SCALES`**（セミコロン区切り `"L:scale"` または `"start-end:scale"` 構文、例：`STRATA_MIX_LORA_LAYER_SCALES="0-17:0.0;18-39:1.0"` や `"8:0.5;27-39:1.2"`）が `parse_mix_lora_layer_scales()` 経由でランタイムへ自動配線され、全 40 層（`blk.0..39`）の層別倍率を即時反映します（不正・非有限エントリは安全に無視）。推論中の動的調整では `LORA_LAYER_MASK <idx> <start_layer> <end_layer> <scale>` により特定層区間（例：`blk.11..19`）のみ倍率を切り替えて本体と MTP の HIP Graph を安全に再キャプチャします。

### 10.4 タスク連動動的ルーティング（`/v1/loras/route` & `/v1/loras/telemetry`）

`terminal/serve` HTTP API および Desktop UI（`Rx7800XtMixDesktopBar`）は、12.437 GiB のベースモデルを再ロードせず、リクエスト種別に応じてロード済み LoRA の有効倍率を切り替えます。

- **`POST /v1/loras/route`**: タスク意図（`vision` / `coding` / `stem` / `japanese` 等）および画像添付有無（`has_images`）を受け取り、`LORA_SCALE` 経由で倍率を即時更新（例：`Vision Safe` では `stem_rft_v4` を `0.0` にミュート）。
- **`GET /v1/loras/telemetry`**: 現在のアクティブ LoRA 数（`lora_active`）、VRAM ヘッドルーム、各アダプタの有効倍率などの運用テレメトリを JSON で返却。

### 10.5 KLD-Pareto 検証と実測受け入れ基準（`scripts/bench_mix_lora.py`）

`scripts/bench_mix_lora.py`（`compute_kld_pareto_frontier()` / `--compare-logits` / `--auto-tune-super-lora`）を用いて、倍率スイープ、SOTA Super-LoRA 自動チューニング（7.1 節）、および FP16 vs Native `Q8_0` 比較の **KLD-Pareto フロンティア（品質劣化 vs `tok/s`・VRAM）** を実測評価します。

| 実測メトリクス | 検証手段 | 合格・運用基準 |
| --- | --- | --- |
| **VRAM ヘッドルーム** | `mix_lora_tool.py plan` / `rocm-smi --showmeminfo vram` | ピーク VRAM `<= safe_cap - 512 MiB`（Win11 `14,336` / Display `14,848` / Headless `15,360 MiB`） |
| **コサイン干渉** | `scripts/mix_lora_merge.py synergy-matrix` | Dense Trunk 重複アダプタ間の高干渉ペアを特定し、スケール減衰または `--method orthogonal` で抑制 |
| **ロジット劣化 (`ΔKLD`)** | `scripts/bench_mix_lora.py --compare-logits` | FP16 ↔ Native `Q8_0` 量子化差分・無害性基準 **`ΔKLD <= 0.005`**（`scale=0.0` / LoRA 無効時は厳密に **`ΔKLD = 0.0`**、Top-1 一致率 100%） |
| **推論速度 (`tok/s`) & MTP 受容率** | `scripts/bench_mix_lora.py`（`--mtp ... --spec auto`） | ベースライン比の Decode / Prefill `tok/s` オーバーヘッドと MTP 受容率を実測記録（`antislop_v2` 等の MTP 互換性を確認） |
| **二重検閲解除ガード** | `bench_mix_lora.py` (`detect_double_uncensoring_conflicts`) | アクティブな Uncensored LoRA は最大 1 本（2 本以上は `WARN` 検知。`AtomicChat Repair` 補助アダプタは除外） |
| **0-SSD 不変条件** | `/proc/vmstat`・環境変数監査 | `STRATA_DRIVE_TEMP` 未設定、`STRATA_HC_Q8=0`、`STRATA_KV_FP8=0`、`pswpin` / `pswpout` 増分 **`0`** |

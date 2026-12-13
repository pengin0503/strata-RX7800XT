# Phase C 10-Track 深掘り技術調査・詳細設計書（RX 7800 XT `gfx1101` / Ubuntu 24.04.5 LTS + ROCm 10.2）

- **作成日**: `2026-12-10`
- **対象リポジトリ**: `pengin0503/strata-RX7800XT`（ブランチ: `rx7800xt-opt`）
- **対象ハードウェア（[AMD ROCm 公式仕様](https://rocm.docs.amd.com/en/docs-6.2.1/reference/gpu-arch-specs.html) 実値）**:
  - **GPU**: AMD Radeon RX 7800 XT（`RDNA 3 / gfx1101`）— VRAM `16 GiB`、`60 CU`（`30 WGP`）、Wavefront `32`、`LDS 128 KiB/WGP`（`64 KiB/CU`）、**`L2 4 MiB`**（7900 XTX の `6 MiB` より 33% 小さい点に注意）、`Infinity Cache (MALL) 64 MiB`、`VGPR 384 KiB/WGP`、`SGPR 20 KiB/WGP`、`L0v 32 KiB / L0s 16 KiB`
  - **CPU / RAM**: Ryzen 7 9700X + 32 GB DDR5-5600
  - **OS / Toolchain**: Ubuntu 24.04.5 LTS + apt ROCm 10.2（Clang 24.0.0）
- **絶対不変条件**:
  - `0-SSD`: `pswpin_delta == 0 && pswpout_delta == 0`、`STRATA_DRIVE_TEMP` 未設定
  - `STRATA_HC_Q8=0`、`STRATA_KV_FP8=0`、`ΔKLD <= 0.005`、Needle `3/3`
  - Dual-OS VRAM 分離: `ubuntu_2404_display = 15,360 MiB`（安全天井 `14,848 MiB`） / `ubuntu_2404_headless = 15,872 MiB`（安全天井 `15,360 MiB`） / `windows_11_wddm = 14,848 MiB`（安全天井 `14,336 MiB`）
- **関連ドキュメント**: `docs/research/phase-c-prefill-rdna3-and-desktop-design-2026-12-10.md`、`docs/MIX1_WAVE8_10_DESIGN.md`

> **注意**: 外部プロジェクトの速度数値はすべて参考値。採用可否は必ず実機 `gfx1101` の同条件 A/B 実測と上記ゲートで判定する。

---

## Track 1: RDNA3 (`gfx1101`) `WMMA` Prefill GEMM と LDS バンクコンフリクト回避設計

### 1.1 現行ボトルネックの数理
- 現行 `mix-s`（`Qwen4-35B-A3B-mix-s.mix`）の 16K prefill は **`1,788.6 tok/s`**（`IQ3_XXS` `3,904 tok/s`・`UD-IQ3_S` `4,152 tok/s` に対し約 2.2 倍の開き）。
- 原因は `mix.mad1`（`FWHT128 + L=12` トレリス量子化）を decode 用 GEMV や小タイル反復で実行すると、トークンごとにトレリス復号 ALU を再計算するため。
- **vLLM Issue #70061（FP16 重み常駐キャッシュ）は不採用**: 重み `11.94 GiB` が約 `4×` になり 16 GiB VRAM を即座に超過するため、**追加 VRAM ゼロの On-the-Fly LDS 展開 + WMMA** を採用する。

### 1.2 Hybrid Dispatch と `64×32` タイル詳細設計
- **振り分け境界**（[vLLM PR #40977](https://github.com/vllm-project/vllm/pull/40977) / [Issue #66491](https://github.com/vllm-project/vllm/issues/66491) 思想）:
  - `M <= 5`（decode + MTP 検証窓）: 現行 Wave32 `mix_mad1_gemv` を維持。
  - `M > 5`（prefill）: **On-the-Fly LDS 復号 + `v_wmma_f32_16x16x16_f16` GEMM** へ切替。
- **ワークグループ構成（`gfx1101` 向け）**:
  - 出力タイル: `BM = 64`（トークン次元）、`BN = 32`（出力チャネル）、`BK = 32`（K 次元は FWHT128 ブロック `128` の 1/4 サブステップ × 4 回で 1 ブロック完結）。
  - スレッド構成: `4 Wave32 = 128 threads/WG`（2×2 Wave 配置：各 Wave が `32×16` 出力を担当し、K-iter ごとに `v_wmma_f32_16x16x16_f16` を 2 発行）。
  - **演算償却比**: `BN×BK = 32×32` 重みタイルのトレリス復号結果を **`BM = 64` トークンで共有**（復号 ALU コストを **1/64 に償却**）。
- **LDS バンクコンフリクト回避（32 バンク × 4B）**:
  - RDNA3 の LDS は 32 バンク（4 バイト幅）。`FP16`（2B）で `BK = 32` の行ストライドをそのまま置くと `32 × 2B = 64B = 16 バンク` 周期で 2-way バンクコンフリクトが起きる。
  - **対策**: 行ストライドを **`BK + 8 = 40` halfs（`80B`）パディング**、または `row ^ (col >> 3)` の XOR スウィズルを採用。
  - **LDS 使用量（ダブルバッファ込み）**:
    - `A_tile (64 × 40 × 2B) = 5,120 B`、`B_tile (32 × 40 × 2B) = 2,560 B` → ダブルバッファで **`15,360 B`（`15 KiB/WG`）**。
    - `gfx1101` は `128 KiB/WGP`（`64 KiB/CU`）のため、1 CU あたり最大 **4 WG（16 Wave32）** 同時常駐でき、LDS 律速にならない。
- **A/B ゲート**: `16K prefill >= 2,800 tok/s`、`cos > 0.99999`、`ΔKLD <= 0.005`、`M <= 5` decode 無劣化。

---

## Track 2: RDNA3 `v_wmma_i32_16x16x16_iu4` 直接実行パスの評価

- **先行知見**（[SILVERTHRONE32/llama.cpp-rdna3-int4](https://www.reddit.com/r/ROCm/comments/1xo8hz9/got_2_faster_qwen_inference_on_my_rx_7900_xt/) / `rdna3-int4-report.pdf`）:
  - RDNA3 では `v_wmma_i32_16x16x16_iu4` が `iu8` の 2 倍レートで動作し、RX 7900 XT 単体で `Q4_K_M` 比 **`2.01×–2.27×` prefill / `1.32×–1.53×` decode**（Qwen3.8-27B で prefill `2,013 tok/s`, decode `50.1 tok/s`）を実証。
- **`mix-s`（`MIX1 v1`）への適用可否**:
  - `mix.mad1` は `u2/u3/u4/u5` のトレリス符号から 8-bit 整数 `q ∈ [-126, 126]`（`((m * 0x01010101u) >> 24) - 126`）を復元する構造のため、**4-bit 値域 `[-8, 7]` には収まらず `iu4` へ直接入れられない**（再量子化するとモデル差し替え・KL 劣化 `~0.024` となる）。
  - したがって **`mix-s` の prefill は Track 1 の `FP16/BF16 WMMA`（または `i8` 活性化量子化 + `v_wmma_i32_16x16x16_iu8`）が正攻法**。
  - 一方、将来的に `mix-s` 以外の INT4 量子化モデル（GPTQ / Hadamard 回転 INT4）を Strata で動かす場合、`iu4 WMMA` は有効な別アームとして位置づける。

---

## Track 3: GDN（Gated Delta Net）Linear-Attention 融合 & Chunked BF16 設計

### 3.1 なぜ Qwen4-35B-A3B で最優先級の効き目があるか
- Qwen4-35B-A3B は 40 層中 **30 層が GDN（Linear Attention）**、10 層が QSA（Sparse Attention）。
- [freriadoc/Avalon](https://github.com/freriadoc/Avalon) は linear-attention 層のカーネル起動回数を **`53 → 39` 回（-26.4%）** へ削減。
- [nasone32/llama.cpp-RDNA3-7900xtx-opt](https://github.com/nasone32/llama.cpp-RDNA3-7900xtx-opt) の RDNA3 実測コミット群：
  - `d7f316ec4` + `33611a98a`: **channels-major SSM conv for GDN**（転置カーネル削除）→ **`+5.93%` / `+7.21%`**
  - `e2188eb26`: contiguous conv-state concat input
  - `4169fbbf5`: **fused chunked BF16/WMMA GDN prefill kernel**（`GGML_CUDA_GDN_CHUNKED_BF16=1`）

### 3.2 `gfx1101`（4 MiB L2）向け融合設計
1. **Channels-Major SSM Conv1D + SiLU + Gate 融合**:
   - `conv_state` の転置コピーを廃止し、channels-major のまま `conv1d + silu + gate` を 1 カーネルで完結させる（1 層あたり 3–4 起動削減 + L2 読み書き半減）。
2. **Chunked BF16 GDN Prefill（`chunk_len = 64`）**:
   - トークン逐次更新（`O(T)` 起動・L2 キャッシュミス多発）を `64` トークン単位の行列チャンク更新へ変換し、内部積を RDNA3 `BF16/FP16 WMMA` で実行。
   - **品質ゲート注意**: `nasone32` でも明記されている通り chunked BF16 は near-lossless（bit-exact ではない）のため、**`ΔKLD <= 0.005` + Needle `3/3`** を通過した場合のみデフォルト有効化（`STRATA_GDN_CHUNKED_BF16=1` オプトイン）。
3. **4 MiB L2 制限への配慮**:
   - GDN 状態行列 `S` のチャンク作業領域を `WGP` 単位で `LDS` に留め、L2 へのスピルを抑制する。

---

## Track 4: MoE ルーティング・Compacted Tiling & Expert Dedup (`T = 1..8`)

- **RDNA3 実測知見（`nasone32`）**:
  - `MoE MMQ sizing RDNA3`: **`+14.32%` / `+5.38%`**
  - `compacted MoE tiling RDNA3`（AMD #63）: **`+4.39%` / `+0.86%`**
  - `TOP_K ROCm wave32/hybrid`（#28313）: **`-6.45%` と `+11.82%` の二極化** → ワークロード別（`M=1`, `M=4..8`, `M>=64`）の自動切替ゲート必須。
- **`T = 1..8` Expert Dedup ダブルバッファ（`satellitedown/qwengine` 知見）**:
  - MTP 検証窓（`T = 4..6` トークン）では複数トークンが同一エキスパートを引く確率が高い。
  - 現行 `STRATA_MIX_DEDUP_MOE=1` を拡張し、`(expert_id -> token_mask)` のソート・圧縮テーブルをダブルバッファ化（次層のルーター計算と現層の MoE 実行をオーバーラップ）することで、MTP 検証時の MoE 重み再読込を最小化する。
- **不要な機構の明示的除外**:
  - `mix-s` は全 20,480 エキスパートテンソル（`9.872 GiB`）が VRAM 常駐しているため、CPU-GPU 間の **MoE expert cache / prefetch は一切不要**（`nasone32` でも prefill 低下要因として無効化）。

---

## Track 5: `MIX1` 形状別カーネル自動チューナー（`kernel-anvil` 方式）と 60-CU 占有率設計

### 5.1 `gfx1101`（60 CU / 4 MiB L2 / 64 MiB MALL）固有の占有率問題
- 現行 `mix_mad1_gemv_v2_kernel` は `kChunkRows = 16` 固定・`NUM_WAVES = (nkb <= 4 ? 4 : 8)`。
- 60 CU 上でのグリッド端数（Tail Effect）監査：

| テンソル種別 | 形状 `(N × K)` | 現行 `chunk_rows=16` WG 数 | `60 CU` あたり WG/CU | 問題点 | 探索候補 `(chunk_rows, num_waves)` |
| --- | --- | ---: | ---: | --- | --- |
| `experts.*.gate_up` | `1024 × 2048` | `64 WG` | **`1.07`**（4 WG 余り） | **Severe Tail Effect（約 1.8× 遅延要因）** | `(8, 4)`=`128 WG`, `(4, 4)`=`256 WG`, `(8, 8)` |
| `experts.*.down` | `2048 × 512` | `128 WG` | `2.13` | `nkb=4` で `4 waves` 固定、MALL 飽和余地 | `(8, 4)`=`256 WG`, `(16, 4)`, `(16, 2)` |
| `in_proj_qkv` (`u5`) | `8192 × 2048` | `512 WG` | `8.53` | VGPR 圧迫・L2 `4 MiB` 競合確認要 | `(16, 8)`, `(16, 4)`, `(32, 8)` |
| `lm_head` | `vocab × 2048` | 多数 | 十分 | 帯域律速、4-wave vs 8-wave 比較 | `(16, 4)`, `(16, 8)`, `(32, 4)` |

### 5.2 1 秒オフライン自動チューナー設計（[apollosenvy/kernel-anvil](https://github.com/apollosenvy/kernel-anvil) 方式）
- モデル読込時にユニーク形状 `(bits, scale_kind, N, K)`（Qwen4-35B-A3B では約 6〜10 種類のみ）を抽出し、各形状で `chunk_rows ∈ {4, 8, 16, 32}` × `num_waves ∈ {2, 4, 8}` を 20 反復マイクロベンチ（合計 **`< 1 秒`**）して `~/.cache/strata/gfx1101-mix1-tune.json` へ保存。
- 再コンパイル不要で起動時に `STRATA_MIX_KERNEL_CONFIG` から読込。既定値より遅い形状は自動で既定値へフォールバック。

---

## Track 6: 複合投機デコード・コストモデル（`MTP + Auto-SAM / suffix-v3 + DFlash2`）

- **知見統合**:
  - `satellitedown/qwengine`: `DFlash2 / MTP / prompt-lookup` の 3 ドラフタをコストモデルで統合選択。
  - `freriadoc/Avalon` / `nasone32`（`10579a736`）: 採択率に応じた適応 MTP 深さ。
  - `llamaperf.com`（RX 7900 XTX Qwen4 実測）: **`MTP + suffix-v3 drafting`** の併用で高採択率（特にコード編集・繰り返し構造）。
- **Strata 向け統合コストモデル設計**:
  - 各ドラフタ $d \in \{\text{MTP}, \text{Auto-SAM/suffix-v3}, \text{DFlash2}\}$ について、直近 32 ターンの EWMA 採択長 $\hat{L}_d$ とドラフト生成時間 $t_{\text{draft}, d}$、検証時間 $t_{\text{verify}}(k)$ から期待スループットを算出：
    $$\text{TPS}_d(k) = \frac{1 + \hat{L}_d(k)}{t_{\text{draft}, d}(k) + t_{\text{verify}}(k)}$$
  - ターンごとに最大 $\text{TPS}_d(k)$ を与える `(drafter, k)` を選択（`Auto-SAM / suffix-v3` は `t_draft ≈ 0 ms` のため、一致長 `>= 3` のときは常に最優先で採用）。
- **安全ガード（[warpfront/hipfire#89](https://github.com/warpfront/hipfire/labels/help%20wanted) 対策）**:
  - 35B-A3B の `<think>` ブロック内で長予算（`2048–4096`）を使うと DFlash 系ドラフタがブロックループに陥る既知バグがある。
  - 対策: `<think>` 内で同一 n-gram（16-tok 以上）が 2 回反復したら一時的に `k = 0`（通常 decode）へ落とし、同時に `thinkBudget` ハード上限を強制する。

---

## Track 7: 動的 Prefill Chunk & 長文コンテキスト（`192K–256K` / `k8v4` / QSA）

- **16 GiB 動的チャンク式（Track 1 連動）**:
  - `headroom_mib = (safe_cap_mib - 512.0) - (12,677.1 + (n_ctx / 1024) * kv_mib_per_1k)`
  - `32K FP16`（Display 余白 `1,531 MiB`）→ `chunk = 3072`、`96K INT8` → `2048`、`192K k8v4` → `1536`（Headless `2048`）、`256K k8v4` → `256`（Headless `1536`）。
- **QSA（10 層）長文高速化**:
  - `nasone32` `#28213`（QSA sparse-attention decode `+1.42%` / `+1.17%`）および `ed11a0d2f`（`D=256` tile flash-attn tuning for RDNA3.5）を `gfx1101` の `4 MiB L2` に合わせて再チューニング。
  - `Dankpaws/DankAttn` の QSA block-select GPU 分散は 512K–1M 向けであり、16 GiB 上限（256K）では優先度低（256K 検証で QSA select がボトルネックになった場合のみ着手）。

---

## Track 8: ROCm 10.2（Clang 24.0.0）コード生成・誤コンパイル検証プロトコル

Phase C の全新規 HIP カーネルに対して、ベンチマーク前に以下 4 点を自動検査する：

1. **ISA 命令監査（`llvm-objdump -d`）**:
   - `v_wmma_f32_16x16x16_f16` / `v_dot2_f32_bf16` が LLVM `InstCombine` でスカラ FMA に畳まれて消えていないか確認（消える場合は `JartX/vllm` の `union` + ポインタキャスト回避策を適用）。
2. **VGPR / Scratch スピル監査（`readelf` / `-Rpass-analysis`）**:
   - `ScratchSize == 0` を必須条件とし、VGPR 数が 128 以下（`>= 6 waves/SIMD32`）に収まっているか確認。
3. **`warpfront/hipfire` PR #28 誤コンパイル 3 項目チェック**:
   - `__restrict__` のエイリアシング誤最適化の有無
   - 大容量 LDS + `__launch_bounds__` でのブロック欠落（silent drop）の有無
   - FP16 dequant の `scale / zp` を FP32 に保たないことによる `argmax` 反転の有無（greedy bit-exact + `ΔKLD <= 0.005` で検証）
4. **プロファイリング計測（`rocprofv3` + `amd-smi` + `sensors -j`）**:
   - 40 層検証窓の内訳（GDN / QSA / MoE / `lm_head` / MTP）と 31 JPY/kWh 効率（`tok/J`）を `docs/RX7800XT_MEASURED_LEDGER.md` へ記録。

---

## Track 9: `strata-mix --serve` プロトコル & `server.py` SSE / Prefix Reuse 設計

- **ワイヤプロトコル状態機械**（`terminal/serve/mix_serve_adapter.py` に実装済み・`docs/MIX1_WAVE8_10_DESIGN.md` Stage 4 準拠）:
  - 起動: `strata-mix --serve` → `INFO` → `READY`
  - 生成: `GEN`（初回）または `RESUME n`（マルチターンで新プロンプトが直前トークン列を**厳密延長**する場合のみ KV 再利用；編集・分岐時は安全に `GEN` へフォールバック）
  - 進捗: `PP`（prefill 速度 `prefillTokS`）→ `T`（トークンストリーム + `<think>` 区間カウント）→ `STAT`（`decodeTokS`, 採択率）→ `DONE`
  - 中断・終了: `STOP` / `QUIT`
- **必須バグ修正**:
  - `terminal/serve/server.py` 冒頭に `import random` を 1 行追加（`temperature > 0` かつ `seed=None` での HTTP 500 解消）。
- **Desktop 連携イベント**:
  - `PP` と `STAT` を SSE の `usage / timings` フィールドで `app/host` へ流し、`Rx7800XtThinkingPanel` のリアルタイム `PP / TG tok/s` 表示へ直結する。

---

## Track 10: Ubuntu 普段使い Tauri デスクトップアプリ完全統合設計

### 10.1 配線済み（PR #25: `feat/phase-c-stage4-hardware-free`）
- `Rx7800XtContextRing.tsx`（`ComposerControls.tsx` の送信ボタン横に配置済み）へ **`Rx7800XtMixBarToggleButton`** と **`Rx7800XtMixDesktopBar`** を直結済み。
- クリックで入力欄の上にバー展開、バー内の **「常時表示」** で固定（`localStorage` 永続化）。
- **思考上限スライダー（`256–4096` step `128`）**、**Temperature スライダー（`0.00–1.20` step `0.05`）**、**`+512` / `2倍` 延長ボタン**、**前回モデル「再ロード」ボタン**（自動ロードなし・1 クリック発火）。

### 10.2 `agy` 側で行う残り 3 箇所の接続 + Ubuntu 仕上げ
1. **モデル選択画面（`NativeModels.tsx` / `ChatModelPicker.tsx`）**:
   - モデルロード完了ハンドラに `saveLastLoadedModel({ path, plePath, name, format })` を 1 行追加。
   - マウント時に `window.addEventListener("strata:rx7800xt-reload-model", (e) => loadModel(e.detail))` を登録。
2. **思考パネル（`ReasoningBlock.tsx`）**:
   - `Rx7800XtThinkingPanel` を組み込み、`thinkingTokens` / `elapsedMs` / `prefillTokS` / `decodeTokS` / `truncated` を渡す。上限到達時の **「思考を伸ばして再生成 (+512)」** で思考上限を更新して再実行。
3. **Ubuntu `.desktop` ランチャー & IME 安全操作**:
   - `~/.local/share/applications/strata-rx7800xt.desktop` を生成し、`tools/LAUNCH-TAURI-DESKTOP-LINUX.sh`（`WEBKIT_DISABLE_DMABUF_RENDERER=1`）を Super キーから一発起動。
   - Fcitx5 / IBus の日本語変換確定 `Enter` 誤送信防止を維持しつつ、`Alt+M` で 7800XT バー開閉、`Esc` で閉じる操作に統一。

---

## 実行ロードマップ総括（`agy` 向け優先順位）

| 優先 | Track | 期待効果 | 必須検証ゲート |
| :---: | --- | --- | --- |
| 1 | Track 1（動的 Chunk + LDS/WMMA Prefill） | 16K prefill `1,788 → 3,000+ tok/s` | `ΔKLD <= 0.005`, `peak_vram <= safe_cap - 512 MiB`, `0-SSD` |
| 2 | Track 3（GDN 融合 + Chunked BF16） | prefill & decode 双方 `+6〜15%` | 起動 `53→39`, Needle `3/3`, `ΔKLD <= 0.005` |
| 3 | Track 4（MoE MMQ/Tiling + Dedup） | MoE 層 `+5〜14%` | `TOP_K` 個別 A/B、`0-SSD` |
| 4 | Track 5（`MIX1` 形状別自動チューナー） | 60 CU Tail Effect 解消（decode 底上げ） | `< 1s` 探索、bit-exact / `ΔKLD <= 0.005` |
| 5 | Track 6（複合ドラフタ + `<think>` ループ防止） | 実効 decode 向上・長思考の安定化 | 採択率計測、`<think>` 反復ガード |
| 6 | Track 8–10（ROCm 10.2 監査 + `server.py` + Desktop 3 箇所接続） | Ubuntu 普段使いの完成 | `llvm-objdump` 確認、`host typecheck + test + build` PASS |

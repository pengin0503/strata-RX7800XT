# RX 7800 XT (`gfx1101`) W23 広範囲調査・総合最適化設計書（速度理論限界 × 実用品質飛躍）

- **作成日:** 2026-12-23
- **基準ブランチ / コミット:** `rx7800xt-opt` (`5ae35b241`, W19 + W20 + 10フラグ既定ON昇格済み)
- **対象ハードウェア / OS:** Ubuntu 24.04.5 LTS + apt ROCm 10.2 / Stock AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GiB VRAM, 持続 HBM 帯域 ~540 GB/s, FP16 WMMA 74.6 TFLOPS, INT8 WMMA 149.2 TOPS) + Ryzen 7 9700X (8C/16T Zen 5 AVX-512, `gfx1036` iGPU) + 32 GiB DDR5-5600
- **対象モデル:**
  - 主力実測対象: `Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf`（Dense 30B, 52層 = 39 SWA-2048 + 13 Global NoPE, `num_q_heads=32`, `num_kv_heads=2`, `head_dim=128`, `H=6656`, `I=19968`, `V=201088`, `11.66 GiB` / 活性重み `11.93 GB`）＋ `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（`1.82 GiB`）
  - 参照比較目標（Qwen4-35B-A3B MoE 3B 活性の理論仕様）: `260 tok/s` 非投機 AR / `1,000 tok/s` 投機 / `12,000 tok/s` 8K Prefill / `1,048,576` ネイティブコンテキスト / 実用高品質
- **ステータス:** 調査・設計のみ（コード変更・新規ビルドなし）

---

## 1. 物理ルーフラインと現状ギャップの厳密分解

### 1.1 ハードウェア物理限界（Stock RX 7800 XT `gfx1101`）

| 軸 | Dense 30B (`KLDQ-v4`, 活性 `11.93 GB`) の物理限界 | 現状実測 (`5ae35b241`, 0 env var) | 達成率 / ギャップ | 理論限界を突破する唯一の構造手段 |
|---|---|---|---|---|
| **非投機 AR (`M=1`)** | HBM 下限: `11.93 GB / 540 GB/s` = **`22.1 ms/tok` (`45.3 tok/s`)** | **`33.58 tok/s`** (`29.78 ms/tok`, GPU `28.24 ms`) | **78.3% HBM**（残余 `~6.1 ms`） | ① `fused_gu_silu` NTロード最適化 (`40+ tok/s`)<br>② より低 bpw かつ高品質な回転量子化 (`QuaRot/SpinQuant` 2.5–3.0 bpw) |
| **投機 Decode (`M=16`)** | `M=16` 上限: `16 tok / (22.1 + 3.0 ms)` = **`~637 tok/s`**<br>現状 verify (`45.35 ms`) では `16 / 52.9 ms` = **`302 tok/s`** | **`120.01 tok/s`** (`acc=6.35`, `dot_product`)<br>**`192.23 tok/s`** (`acc=10.25`, `bat_and_ball`) | Verify HBM効率 **49%**（`45.35 vs 22.1 ms`） | ① Verify LDSバンク衝突解消 (`45.3 → 32 ms/r`)<br>② DF2 `lm_head` FR-Spec 語彙短縮 (`7.5 → 5.5 ms/r`)<br>③ **`M=32` / ツリー検証**で `16 tok/r` の壁を突破 |
| **Fresh 8K Prefill** | FP16 WMMA (`74.6 TFLOPS`): `56 GFLOP/tok` → **`1,332 tok/s`**<br>INT8 WMMA (`149.2 TOPS`): **`2,664 tok/s`** | **`703.19 tok/s`**（4K fresh）<br>（8K 相当 ~664–700 tok/s） | FP16 演算限界の **52.8%** | ① `PF128` 2重バッファ＋`half2` 展開 (`~1,000 tok/s`)<br>② **Superblock-256 INT8 WMMA** で `149.2 TOPS` 解放 (`1,800–2,200 tok/s`)<br>③ Radix Prefix Cache でマルチターン TTFT 10× |
| **ネイティブ 1M コンテキスト** | 13 Global層 × 2 KV × 128 × 1M:<br>`Q8_0` = `7.42 GiB`, `Q4_0` = `3.93 GiB`, **TurboQuant 3.25b** = **`2.84 GiB`** | 現行上限 `kMaxContext = 524,288`（512K） | 0-SSD 物理適合 **可能** | ① `kMaxContext` 1M 拡張 + GPU TurboQuant 3.25b<br>② **ShadowKV / Chunk-Centroid Sparse Attention**（VRAM 90 MiB 索引＋0-SSD Pinned DDR5 退避） |
| **実用品質（推論・コード・日本語・長文）** | FP16 参照品質＋推論時計算による超越 | 8K Needle **3/3 (`KLD=0.0`)**、ただし W15/W17 曜日・在庫推論で誤答残存 | 量子化劣化＋プロンプト推論不足 | ① **`KLDQ-v5`（QuaRot/SpinQuant Hadamard 回転）**<br>② 直交 SVD 剪定マルチ LoRA<br>③ ツール検証（計算機・コード実行）＋適応推論予算 |

---

## 2. Track 1 — 投機デコード飛躍設計（`120–192 → 280–450+ tok/s`）

### 2.1 W23A: DFlash-2 `FR-Spec` 語彙ショートリスト `lm_head`（既存資産の即時配線）
- **現状ボトルネック:** `rocprofv3` 実測で DFlash-2 の `Q6_K` `lm_head`（`201,088` 語彙全計算＋`12.93 MiB` `d_blogits_` 書込＋`df2_topk16`）が **`2.21 ms/r`**（ドラフト時間 `7.55 ms/r` の **29.3%**）を消費している。
- **発見（既存コード資産）:** [glimmer_vocab_shortlist_lmhead.hpp](file:///home/pengin0503/Strata/engine/src/glimmer/glimmer_vocab_shortlist_lmhead.hpp) が既に存在するが、DFlash-2 `lm_head` 実行経路（`glimmer_e2e_runner.cpp:3696`）に未配線。
- **設計:**
  - **FR-Spec（Frequency-Ranked Speculative Sampling, ACL/arXiv 2025）** 方式を採用：日本語・英語・コード頻出上位 **`V_short = 32,768`（または `16,384`）語彙**のインデックス表（`128 KiB`）とパック済み行重みをドラフト時のみ参照。
  - **数学的無劣化保証:** ターゲットモデルの verify `lm_head` は引き続き全 `201,088` 語彙の `Q6_K` を使用するため、出力分布は **100% 厳密保存（`ΔKLD = 0.000000`）**。
  - **期待効果:** DFlash-2 `lm_head` `2.21 → 0.38 ms/r`（**`-1.83 ms/r`**, ドラフト時間 `7.55 → 5.72 ms/r`, 全体 `+3.6%` 即効）。VRAM 追加はショートリスト索引のみ（オンザフライ行インデックス参照なら **0 B 追加 VRAM**）。

### 2.2 W23B: W18 候補源選択・適応検証幅 ＋ `ZeTree`（`M=16`）＆ `M=32` ブロック拡張
- **W18 診断（即時実行候補）:** [W18 設計書](RX7800XT_W18_SPECULATIVE_VERIFICATION_DESIGN_2026_12_23.md) に従い、(A) 同一確定プレフィックスでの履歴コピー vs DFlash-2 候補選択、(B) 検証幅 8 vs 16 の壁時計 A/B を分離計測。
- **既存 `ZeTree`（`STRATA_GLIMMER_ZE_TREE=1`）の実機評価・最適化:**
  - `glimmer_e2e_runner.cpp:3473` に `try_build_ze_tree` / `verify_and_commit_ze_tree` が既に実装済みだが `KLDQ-v4` で未評価。
  - 低マージン位置（`margin < ze_tree_margin_`）にのみ 2 番目の候補を分岐配置し、同じ `M=16` 検証コスト（`45.35 ms/r`）のまま実効受理長を `+15–30%` 引き上げる。
- **`M=32` 2-Step Block Diffusion / Hybrid Tree Verify（`16 tok/r` の壁の突破）:**
  - **物理的根拠:** `M=16` と `M=32` でターゲットが読み出す重み量は同一（`11.93 GB`）。RDNA3 の WMMA `BM=32`（`MT=2`）では HBM 帯域律速領域のままのため、verify 時間は `45.35 → ~50–53 ms/r`（`+12%` のみ）で収まる。
  - ドラフト側で DFlash-2 を 2 ステップ連結（または DFlash-2 16 トークン＋履歴サフィックス延長 16 トークン＝計 32 トークン、あるいは分岐度 2×16 ツリー）にすることで、高受理率タスク（コード補完・定型変換・長文引用）で **`20–28 tok/r` → `350–480+ tok/s`** が物理的に到達可能。

### 2.3 W23C: Draft–Verify ストリーム重畳 & ヘッドレス iGPU 移行（`15,872 MiB`）
- **Draft–Verify 重畳:** 現在 `verify`（`stream_`）の最終層〜`lm_head` 完了後に同期して `df2_draft_block` を開始しているが、Layer 50 タップ（`ev_tap_ready_`）後の `df2_commit_context` と同様に、**ターゲット `argmax` 確定（`d_bargmax_`）をホスト同期なしで直接 `df2_.d_toks[0]` へデバイス間コピー**し、HIP Graph 内で連続起動することでホスト同期バブル（`~0.5–1.0 ms/r`）を消滅させる。
- **ヘッドレス化（`15,360 → 15,872 MiB`）:** Ryzen 7 9700X iGPU（`gfx1036`, マザーボード DP 1.4）へディスプレイ出力を移設することで `+512 MiB` の常駐 VRAM 余裕とコンポジタ割り込み 0% を確保。

---

## 3. Track 2 — Verify (`M=16`) & 非投機 AR (`M=1`) カーネル限界突破

### 3.1 実測 PMC が示した根本原因（W22 調査の確定事実）
- `M=1` AR は W20 で **`28.24 ms/tok`（78.3% HBM）** に達した一方、`M=16` Verify は **`45.35 ms/r`（49% HBM）** に留まっている。
- W22 の `rocprofv3 --pmc` で判明した原因は **2 点のみ**:
  1. **LDS バンク衝突 `30.4%–44.0%`**（`s_grid[512]` / `s_signed_grid[4096]` への 32-lane ランダム LUT 参照）。
  2. **高 VGPR（`200–248`）＋大型 LDS（`21–23.5 KiB`）による占有率低下**（`MemUnitBusy = 51.8–57.7%`）。
- 一方、W22A で証明された RDNA3 経験則として、`#pragma unroll 2` は HBM ロードのループ先頭巻き上げ（MLP）を壊すため厳禁であり、16 KiB 事前符号展開テーブルを単純な 1 KiB SWAR に戻すと ALU 増加で `-14%` 悪化する。

### 3.2 W24A: バンク衝突削減・L2/MALL スウィズル永続 CTA スケジューリング
1. **2× / 4× レプリケート LDS LUT（`IQ3_S` `s_grid[512]` 対象）:**
   - `IQ3_S` の `s_grid` は `2 KiB` と小さい。これを 2 系統（`4 KiB`）に複製して `is_hi`（下位16 lane / 上位16 lane）で別バンク群へ分散、または `s_grid` 参照と `s_X` 参照をインターリーブし、`30.4–42.3%` の `LDSBankConflict` を半減させる。
2. **MALL（64 MiB）局所性を最大化する Persistent CTA / L2 タイル順スウィズル:**
   - 現行の線形 `blockIdx.x` 割当を 2D スウィズル（または 60 CU × 永続ワーカー）に変更し、`s_X` / `Xq` の L2/MALL ヒット率（現在 `9.2–15.4%`）を向上させ、同時起動カーネル間の起動ギャップを削減。
3. **`M=1` `fused_gu_silu` の `nt_ld<true>`（非一時ロード）適用（W24C）:**
   - 現在 `M=1` の `glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel` は `424–452 GB/s`（計 `12.85 ms/tok`）で、単体 `IQ3_S`（`502 GB/s`）より `~14%` 低い。重みロードに `strata::glimmer::hip_common::nt_ld<true>` を適用し、`Xq`（`6.5 KiB`）の L1/L2 追い出しを防ぐことで **`29.78 → ~26–27 ms/tok`（`37–39 tok/s`）** を狙う。

### 3.3 W24B: 将来量子化（`KLDQ-v5`）向け **LUT-Free（バンク衝突 0%）** 量子化パス
- **核心的洞察:** `IQ3_S`/`IQ3_XXS` が 49% HBM で頭打ちになる構造的限界は「コードブック LUT のランダム LDS 参照（`LDSBankConflict = 44%`）」にある。
- 一方、**`Q4_K` / `Q5_K` / `Q6_K` はすべて `LDSBankConflict = 0.0%`** であり、`Q6_K lm_head` は **`538 GB/s`（97.8% HBM）** を記録している。
- したがって、次世代モデル再量子化（`KLDQ-v5`）では、**LUT 不使用のビット演算デコード型（`Q3_K` 改良版 / 3-bit Bit-Sliced 算術展開 / `MXFP4` / `Q4_0` 混合）＋ Hadamard 回転**を組み合わせることで：
  - **LDS バンク衝突 `44% → 0.0%`**
  - Verify 実効帯域を **`260 GB/s → 430–480 GB/s`（Verify `45.35 → ~26–30 ms/r`）** へ引き上げられる。

---

## 4. Track 3 — Prefill 限界突破設計（`703 → 1,100–2,000+ tok/s`）

### 4.1 なぜ W21A（INT8 Prefill）と W21B（PF64 融合）が不採用だったか
- **W21A（`705 → 401 tok/s`）:** `ib32`（K=32）ごとに異なる量子化スケールを乗じるため、`MT=4..8` タイル全てに対して `8×MT` 回の `v_cvt_f32_i32 + fmaf` が発生し、`wmma_i32_16x16x16_iu8` の 2× スループットを相殺した。
- **W21B（`704 → 666 tok/s`）:** `PF64`（64 行）は `PF128`（128 行）に比べ重み読込が 2 倍になるため、中間 FP32 削減より重み帯域増が勝った。

### 4.2 W25A: `PF128`（`BM=128, BN=128`）FP16 WMMA の 2重バッファ＋`half2` 展開（目標 `950–1,050 tok/s`）
- 現状 `gemm_wmma_iq3s_tile16_f16_prefill_kernel<128, 256>` は 37.1%（`1,025 ms` @ 2K）を占め、`MemUnitBusy = 48.6%`・`VGPR = 176`・`48 VALU/ib32`（16回のスカラー `int8→f32→mul→f16`）が律速。
- **改善設計:**
  1. **Packed `half2` デコード（`v_pk_mul_f16`）:** `s_grid` の 4 バイト int8 を `2 × half2` へ変換し、`__hmul2(__half2half2(db_h), w_h2)` を 8 回実行（スカラー 48 VALU → 16 packed VALU、**3× 命令削減**）。
  2. **2-Stage LDS ダブルバッファリング（`s_X[2][128][32]` またはレジスタ・プリフェッチ）:** 次 `part` のグローバルロードを現 `part` の `8×2 = 16` WMMA 演算の裏で発行し、`__syncthreads()` 待ちを完全隠蔽。
  3. **`Q5_K`（`145 ms`, 5.2%）の `PF128` 化:** 現在 `gemm_wmma_q5k_tile16_f16_kernel<2>`（`Rows=32`）で動いており、`Rows=128` 化で重み読込を **4× 削減**。

### 4.3 W25B: Superblock-256 整数スケーリングによる **真の INT8 WMMA Prefill（`149.2 TOPS` 解放）**
- **W21A の壁を破る数学的トリック:**
  - `K=256`（8 個の `ib32`）全体で `X` を **1 つの共通スケール `Xs_256`** に量子化し、重み側の 4-bit サブブロックスケール（`1 + 2*sc_nib ∈ [1..31]`）を **int8 重みに事前乗算（または 2 段ビットシフト分解）** できれば、**`K=256` 全体（`16` 回の `wmma_iu8`）を単一の `int32` アキュムレータへ直接加算**し、**`v_cvt_f32_i32 + fmaf` を `kb`（256 K）あたり 1 回のみ（8× 削減！）** にできる。
  - これにより `wmma_i32_16x16x16_iu8_w32` の **`149.2 TOPS`** がそのまま Prefill 速度へ直結し、Dense 30B で **`1,800–2,200 tok/s`** の領域が開ける。

### 4.4 W25C: SWA 対応 Radix Prefix Cache（マルチターン・エージェント TTFT 10×）
- 既存の [glimmer_serve_prefix_reuse.hpp](file:///home/pengin0503/Strata/engine/src/glimmer/glimmer_serve_prefix_reuse.hpp) を拡張し、システムプロンプト・ツール定義・コードベース共通プレフィックスの **13 Global 層 KV＋直近 2,048 トークンの 39 SWA 層 KV スナップショット**を Pinned DDR5 RAM へキャッシュ。一致プレフィックスの再計算をゼロ化する。

---

## 5. Track 4 — ネイティブ 1,048,576 トークン（1M）0-SSD コンテキスト設計

### 5.1 正確な KV 容量予算（Muse Glimmer 1.5-30B: 13 Global層, `num_kv_heads=2`, `head_dim=128`）

| Global KV 形式 | バイト/トークン（全13層 K+V） | 256K (`262,144`) | 512K (`524,288`) | **1M (`1,048,576`)** | RX 7800 XT 配置方針（0-SSD 厳守） |
|---|---:|---:|---:|---:|---|
| FP16 (16 bpw) | 13,312 B | 3.25 GiB | 6.50 GiB | 13.00 GiB | Pinned DDR5 RAM 常駐 |
| `Q8_0` (8.5 bpw) | 7,072 B | 1.73 GiB | 3.45 GiB | 6.91 GiB | 256K: VRAM / 1M: Pinned DDR5 RAM |
| `Q4_0` (4.5 bpw) | 3,744 B | 0.91 GiB | 1.83 GiB | **3.66 GiB** | 512K: Headless VRAM / 1M: Hybrid VRAM+RAM |
| **TurboQuant 3.25 bpw** | **2,704 B** | **0.66 GiB** | **1.32 GiB** | **2.64 GiB** | **512K: Display/Headless 全 VRAM / 1M: Hybrid（VRAM `1.8 GiB` + RAM `0.84 GiB`）または CPU embd 併用で 100% VRAM** |

### 5.2 W26A: `kMaxContext` 1M 拡張 ＋ GPU HIP TurboQuant 3.25 bpw ＋ 適応 Split-K (`SK=16/32`)
1. `glimmer_config.hpp:45`・`glimmer_main.cpp:534`・`glimmer_serve_prefix_reuse.hpp:48` の上限 `524,288` を **`1,048,576`** へ引き上げ。
2. 既存の CPU AVX-512 実装（[glimmer_turboquant_kv.hpp](file:///home/pengin0503/Strata/engine/src/glimmer/glimmer_turboquant_kv.hpp), [glimmer_x86_64_turboquant_kv_avx512.S](file:///home/pengin0503/Strata/engine/src/glimmer/asm/glimmer_x86_64_turboquant_kv_avx512.S)）と完全一致する **GPU HIP TurboQuant 3.25 bpw（2-bit Lloyd-Max PQ + 1-bit QJL 残差）カーネル**を `gfx1101` 向けに実装。
3. 既存の `d_blogits_`（`12.93 MiB`, 非重複フェーズ）をワークスペースにエイリアスし、**0 B 追加 VRAM** で `SK=16/32` Global Split-K Attention を解放。

### 5.3 W26B: ShadowKV / Chunk-Centroid Sparse Global Attention（1M で `O(1)` 遅延＆Needle 3/3）
- **課題:** 1M トークンで 13 Global 層すべてを密走査（Dense Scan）すると、`2.64 GiB / 540 GB/s = +4.9 ms`（VRAM）または Pinned RAM 経由 PCIe 4.0 x16（`~24 GB/s`）で `+110 ms/r` かかる。
- **解決設計（ShadowKV + Chunk-Centroid Top-K）:**
  - 16 トークン（または 32 トークン）ごとの Key ブロック重心（`min/max` 境界ベクトル＋平均 Key）を **VRAM 常駐（1M で僅か `~85–170 MiB`）**。
  - デコード/検証時は ① 冒頭 Sink（64 tok）＋直近窓（2,048 tok）を常時密参照、② VRAM 上の重心索引を `~0.15 ms` で走査して上位 **`K_blocks = 256–512` ブロック（4K–16K 重要トークン）** を選択、③ 該当ブロックのみ VRAM / Pinned RAM から取得して精密 Attention 計算。
  - **期待効果:** 1M コンテキスト時でも Global Attention 遅延を **`< 1.5 ms/r`** に固定し、**Needle 3/3・多段推論・0-SSD** を両立。

---

## 6. Track 5 — 実用推論・コーディング・日本語・長文品質の抜本向上設計

> オーナー方針（2026-12-15）：「速度だけでなく実用品質の向上も同等の主目的。実行一致（KLD）とタスク正答率を独立評価し、速度のために品質を犠牲にしない。」

### 6.1 W27A: `KLDQ-v5` — `QuaRot` / `SpinQuant` Hadamard 回転 ＋ Hessian 保護量子化
- **現状の課題:** `KLDQ-v4` は Mean KL `~0.0309` まで圧縮したが、`IQ3_XXS`/`IQ3_S` の 3-bit 帯では活性化・重みの外れ値（Outlier）が微細な推論精度（W15/W17 の在庫集計・曜日計算など）を削っている可能性がある。
- **設計:**
  - **オンライン＋オフライン Hadamard 回転（QuaRot / SpinQuant）:** 隠れ層次元 `H=6656`（`6656 = 13 × 512`、`512` ブロック Walsh-Hadamard 変換を `O(H log 512)` で高速適用、重み側へ直交行列 `Q` を事前融合し、計算上の数学的等価性を保ったまま外れ値を全チャネルへ均一分散）。
  - **感度保護層（Global 13層＋先頭2層・末尾2層＋`attn_q`/`attn_k`/`attn_v`）への上位ビット重点配分**＋W24B の LUT-Free 4-bit/3-bit 形式との融合により、**同一サイズ（`~11.5–12.0 GiB`）で Mean KL を `0.0309 → < 0.012`（2.5× 品質回復）** かつ Verify 高速化を同時達成する。

### 6.2 W27B: 直交 SVD 剪定マルチ LoRA 合成 ＋ 適応推論予算・ツール検証
1. **直交 LoRA 合成（Fable-5.1-Coder + 日本語/推論）:**
   - 複数 LoRA の単純加算は干渉で一般推論を劣化させる。特異値分解（SVD）＋TIES/DARE 直交射影により、コーディング特化 LoRA（`200 MiB`）と日本語・指示追従 LoRA の衝突成分を除去して合成し、推論品質の劣化ゼロでコード・日本語品質を底上げ。
2. **適応推論予算 & 検証可能ツール連携:**
   - W15/W17 で観測された「算術・日付・在庫集計の誤答」は、単なる量子化誤差だけでなく「単発生成での暗算限界」に起因する。
   - 既存の計算機ルーティング評価（W12 で 5/6 正答）および構造化出力（JSON/コード実行検証）を、**同予算比較・独立ホールドアウト評価**のもとで安全に統合する。

### 6.3 W27C: 独立ホールドアウト品質評価ハーネス（過適合防止）
- 実行一致（`ΔKLD ≤ 0.006`, 8K/32K/256K/1M Needle 3/3）と、タスク実力（日本語長文要約・多段推論・日付/算術・実コード単体テスト通過率・エージェントツール呼出精度）を **完全分離** して測定し、開発用プロンプトへの過適合を防ぐ。

---

## 7. 推奨実装ロードマップ & Lean 4 先行証明仕様

| 優先度 | Wave | 施策 | 期待効果 | 追加 VRAM | 先行 Lean 4 定理仕様 |
|---:|---|---|---|---|---|
| **P0** | **W23A** | DFlash-2 `FR-Spec` 語彙ショートリスト `lm_head`（既存ヘッダ配線） | Draft `7.55 → ~5.7 ms/r` (`-1.8 ms/r`), `ΔKLD=0` | `0 B`（索引のみ `128 KiB`） | `w23a_frspec_shortlist_index_bounds_and_exact_target` |
| **P0** | **W23B / W18** | W18 候補源 A/B ＋ `ZeTree` (`M=16`) 実測 → `M=32` Verify 拡張 | 投機 Decode `120–192 → 250–400+ tok/s` | `0 B`（既存 `M=32` バッファ） | `w23b_tree_and_m32_mask_invariants` |
| **P1** | **W24C / W24A** | `M=1` `fused_gu_silu` `nt_ld<true>` ＋ `IQ3_S` 2× 複製 LUT | AR `33.6 → 38–40 tok/s`, Verify `45.3 → ~40 ms/r` | `0 B` | `w24a_replicated_lut_bank_partition_and_lds` |
| **P1** | **W25A** | `IQ3_S` `PF128` Packed `half2` デコード＋2重バッファ＋`Q5_K` `PF128` | 8K Prefill `703 → 950–1,050 tok/s` | `0 B` | `w25a_pf128_half2_doublebuf_lds_fit` |
| **P1** | **W26A** | 32K/256K Needle 3/3 認証 → `kMaxContext=1M`＋GPU TurboQuant 3.25b | **ネイティブ 1M コンテキスト 0-SSD** | 512K 全VRAM / 1M Hybrid | `w26a_1m_turboquant3_vram_ram_zero_ssd_fit` |
| **P2** | **W26B** | ShadowKV / Chunk-Centroid Sparse Global Attention (1M `O(1)`) | 1M 推論遅延 `< 1.5 ms/r` (Global) + Needle 3/3 | `~85–170 MiB` | `w26b_centroid_topk_bounds_and_sink_window` |
| **P2** | **W27A / W24B** | `KLDQ-v5`（QuaRot Hadamard 回転 ＋ LUT-Free 量子化） | Mean KL `2.5×` 改善＋Verify `45 → 28 ms/r` | 同等 (`~11.7 GiB`) | `w27a_hadamard_orthogonality_and_lutfree_0bc` |
| **P2** | **W25B** | Superblock-256 整数スケール INT8 WMMA Prefill (`149.2 TOPS`) | 8K Prefill `1,800–2,200 tok/s` | `0 B` | `w25b_sb256_i8_wmma_no_overflow_and_lds` |

---

## 8. 絶対再実行禁止リスト（W12–W22 実機で確定した RDNA3 経験則）

1. **`M=16` `IQ3_S`/`IQ3_XXS` の `ib32` ループで `#pragma unroll 2` に落とさない**（HBM MLP 崩壊で `45.36 → 52.88 ms/r` 悪化）。
2. **`M=16` `IQ3_XXS` で 16 KiB 事前符号展開テーブルを 1 KiB SWAR に置換しない**（ALU 増で `-14%` 悪化）。
3. **`M >= 64` Prefill で `ib32`（K=32）単位スケーリングのまま INT8 WMMA にしない**（`v_cvt_f32_i32 + fmaf` × MT で `705 → 401 tok/s` 悪化。やるなら W25B の Superblock-256 整数化が前提）。
4. **`M >= 512` Prefill で `PF128`（128行）を `PF64`（64行）融合へ下げない**（重み再利用半減で `704 → 666 tok/s` 悪化）。
5. **`M=16` `Q4_K`/`Q5_K` で Direct-A 化や `BN_WAVES=2` 化をしない**（`s_X` 共有喪失で `+1.4–1.9 ms/r` 悪化）。
6. **`KLDQ-v4` で `STRATA_GLIMMER_IQ3_I8_GRID_CONST=1` や `ATTN_FUSED_I8_EPILOGUE=1` を既定化しない**（実測で悪化・中立）。

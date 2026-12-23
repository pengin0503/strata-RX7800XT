# RX 7800 XT (`gfx1101`) `KLDQ-v4 MCKP-IQ3_S` 次期最適化フェーズ調査・設計書

- **作成日:** 2026-12-23
- **対象ブランチ / 基準コミット:** `rx7800xt-opt` (`5c5a6a045`)
- **対象ハードウェア / OS:** Ubuntu 24.04.5 LTS + apt ROCm 10.2 / AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GB VRAM, 持続 HBM 帯域 ~540 GB/s) + Ryzen 7 9700X (8C/16T Zen 5) + 32 GB DDR5-5600
- **対象モデル / ドラフター:**
  - Target: `/home/pengin0503/muse-glimmer-1.5/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf`（11.66 GiB, Mean KL `~0.0309`, 4.5K Needle 3/3 PASS）
  - Drafter: `/home/pengin0503/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（1.82 GiB）
- **目的:** 実装前に `rocprofv3` 実測・GGUF テンソル分布・HBM ルーフライン計算に基づき、目標仕様（260 tok/s 非投機・1,000 tok/s 投機・12,000 tok/s 8K Prefill・1M ネイティブコンテキスト・実用高品質）へ向けた次期 4 Wave の設計と Lean 4 証明仕様を確定する。

---

## 1. HBM ルーフライン分析 & 現状ボトルネック一覧

### 1.1 `KLDQ-v4 MCKP-IQ3_S` の型別バイト量と物理下限（持続 540 GB/s 基準）

| 量子化型 | テンソル数 | 総バイト量 | 物理下限 @ 540 GB/s | 主な担当プロジェクション |
|---|---:|---:|---:|---|
| `IQ3_S` | 101 | 5.472 GB | 10.13 ms | `ffn_up`(34), `ffn_down`(30), `ffn_gate`(18), `attn_o`(12), `attn_q`(6), `token_embd`(1, 577.9 MB) |
| `IQ3_XXS` | 159 | 4.126 GB | 7.64 ms | `ffn_gate`(34), `ffn_up`(18), `attn_gate`(52), `attn_q`(46), `ffn_down`(9) |
| `Q4_K` | 73 | 1.162 GB | 2.15 ms | `attn_o`(40), `ffn_down`(7), `attn_k`(26) |
| `Q6_K` | 13 | 1.120 GB | 2.07 ms | `output.weight`(1, 1,103.2 MB), 他 12 層 |
| `Q5_K` | 72 | 0.626 GB | 1.16 ms | `ffn_down`(6), `attn_v`(40), `attn_k`(26) |
| `F32` | 313 | 0.006 GB | 0.01 ms | RMSNorm 等 |
| **合計** | **731** | **12.511 GB** | **23.17 ms**（`token_embd` 除くと **21.13 ms**） | — |

### 1.2 実測値と物理下限のギャップ

`Q6_K` `lm_head`（`output.weight`, `1,103.2 MB`）は Stage 1 で **`2.04 ms`（`538 GB/s` = 持続 HBM 帯域の 97.8%）** に到達済みである一方、全体のボトルネックは以下の 5 箇所に集中している。

| # | 領域 | 現状実測 (`5c5a6a045`) | 設計目標 | 特定された根本原因 |
|---:|---|---:|---:|---|
| 1 | **短文・全般 Verify (`IQ3_S`/`IQ3_XXS`)** | `51.33 ms/r`（実効 `232 GB/s`, 43%）<br>`IQ3_S`: `254 GB/s` (47%)<br>`IQ3_XXS`: `271 GB/s` (50%) | **`32–42 ms/r`**<br>（`110–150+ tok/s`） | ① **16 層で `ffn_gate(IQ3_XXS)` + `ffn_up(IQ3_S)` が異種ペア未融合**（+32 launch/r, `20.4 MiB/r` 中間 FP32 往復）<br>② `Q5_K`/`Q4_K` の `attn_k`/`attn_v`（`N=1024`, 16 CTA）が **104 回/r で 44/60 CU アイドル**<br>③ `IQ3_S`/`IQ3_XXS` i8-WMMA が `s_X` LDS 2回バリア/kb + `s_grid` バンク衝突 + `N=6656`(104 CTA) Wave-2 テール |
| 2 | **4.5K+ ドラフト (`DF2` 双方向 Attention)** | `14.0 ms/r`（短文 `7.5 ms/r` から **`+6.5 ms/r`** 増） | **`8.0–8.5 ms/r`**<br>（`-5.5 ms/r`） | `df2_bidir_attn_flash2_gqa4_kernel` が `grid=(8, 4)=32 CTA` で **28/60 CU アイドル**＋2,048 KV を直列走査（`1,197.5 us × 5層 = 6.0 ms/r`） |
| 3 | **4.5K+ Prefill SWA/FP16 Attention** | `433.9 tok/s`<br>（Attention 単体 **`2,727 ms`**＝約 40%+） | **`750–1,000+ tok/s`** | `gqa_attn_swa_shared_kv_gqa8x_kernel` も `gqa_attn_flash2_swa_kernel` も **スカラー `fmaf` + `warp_sum32`** で `v_wmma_f32_16x16x16_f16` 未使用 |
| 4 | **4.5K〜256K Verify 残差** | `67.71 ms/r`（短文比 `+16.4 ms/r`） | **`57–60 ms/r`**<br>（長文 `75–85+ tok/s`） | SWA Split-K=4 は効いたがスカラー内積＋ `SK=4` 固定（Global 層は 32K–256K で `SK=8/16` が必要） |
| 5 | **256K/1M 常駐計画 & 受理率** | Display 256K 50/52 VRAM（+41 MiB）<br>`avg_accept = 4.5–5.3` | **Display 256K 52/52 VRAM**<br>**1M 0-SSD / `acc 7+`** | プランナの `token_embd` 計上が `2,565 MiB`（実測 `IQ3_S` は **`577.9 MB`** で ~2 GB 過大見積もり）＋ `--tree-spec` 未評価 |

---

## 2. 詳細設計（Wave 1 〜 Wave 4）

### Wave 1（最速・確実 ROI）：DFlash-2 双方向 Attention Split-K=4 & プランナ `token_embd` 補正

#### 1A. `df2_bidir_attn_flash2_gqa4_splitk_kernel`（`-5.5 ms/r` 長文デコード即改善）
- **対象ファイル:** `engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip` (`df2_bidir_attn_flash2_gqa4_kernel`, L7348 / `launch_df2_bidir_attn_gqa4`, L10615)
- **現状の課題:** `grid = (8, (M+3)/4)` = `M=16` で **`32 CTA`** しか起動せず、RX 7800 XT の `60 CUs` 中 **28 CU が完全アイドル**。各 CTA が `ctx_len`（最大 2,048）× `kBM=4` を直列実行するため `1,197.5 us × 5 層 = 6.0 ms/r` を消費。
- **新設計:**
  - `ctx_len >= 512`（または `d_ctx_len_ptr != nullptr`）時に `SK = 4` で起動：`grid = (8, (M+3)/4, 4)` = **`128 CTA`（`512 wave`、全 60 CU 飽和）**。
  - 各 `sk ∈ {0..3}` は `k_ring`/`v_ring` の `[t_beg, t_end)`（最大 512 トークン）を担当。`sk == 0` のみ現在の 16 トークン双方向ブロック（`K_blk`/`V_blk`）を追加集計。
  - ワークスペースは非重複フェーズの既存 `d_logits_`（`808,192 B`）をエイリアス：`part_o`（`4 × 16 × 32 × 128 × 2 B = 524,288 B`）+ `part_m`（`8,192 B`）+ `part_l`（`8,192 B`）= **`540,672 B ≤ 808,192 B`（0 B 追加 VRAM）**。
  - 既存の `gqa_attn_swa_splitk_reduce_kernel` をテンプレート化（`bool APPLY_GATE`）して共通利用し、`check_kernel_dedup.py` 0 違反を維持。
- **期待効果:** 4.5K〜256K の `draft` が `14.0 → ~8.2 ms/r`（`-5.8 ms/r`）、4.5K Decode が `61–64 → ~68–72 tok/s`。

#### 1B. プランナの `token_embd` VRAM 見積もり補正（`-1,987 MiB` 過大計上の解消）
- **現状の課題:** `--plan-only --quant MCKP-IQ3_S --ctx 262144` で `token_embd` が BF16 相当 `2,565 MiB` と計上され、Display 15,360 MiB で `50/52` 層常駐（余剰 `+41 MiB`）と誤判定される。
- **修正設計:** `MCKP-IQ3_S`（`KLDQ-v4`）の `token_embd` は実測 `IQ3_S` **`577.9 MB`（551 MiB）** のため、プランナの量子化別 `token_embd` サイズ表に `IQ3_S` を反映。これにより Display 15,360 MiB でも **256K 全 52/52 層 VRAM 常駐（余剰 `+2.0 GiB`）** が正しく成立する。

---

### Wave 2（Prefill 大幅躍進）：真の RDNA3 WMMA FlashAttention-2 Prefill カーネル

- **対象:** `M >= 64` の SWA（39 層）および Global FP16 KV（13 層）Prefill（現在 4.5K で **`2,727 ms`＝全 GPU 時間の 40%+**）。
- **設計仕様 (`gqa_attn_wmma_flash2_prefill_kernel`, `M >= 64`):**
  - **タイルサイズ:** `BM = 64`（4 Wave32 × 16 Q トークン/wave）、`BN = 32`（KV 32 トークン）、`D = 128`。
  - **Grid / Block:** `grid = (32, ceil(M / 64))`（`M=512` で `256 CTA`、全 60 CU 飽和）、`block = 128`（4 Wave32）。
  - **LDS 構成（計 `28,672 B ≤ 32,768 B` → 2 CTA/CU = 120 同時 CTA、`0 B` スクラッチスピル）:**
    - `s_Q[64][128]` FP16: `16,384 B`（カーネル冒頭で 1 回ロードし全 KV タイルで再利用）
    - `s_KV[32][128]` FP16: `8,192 B`（`K` ロード → `S = Q·K^T` WMMA → 同一領域へ `V` 上書きロード → `O += P·V` WMMA で LDS 半減）
    - `s_P[64][32]` FP16: `4,096 B`（タイル単位 softmax 後の重み行列）
  - **WMMA パイプライン:**
    1. `S[16×32] = Q[16×128] × K^T[128×32]`: `8` K-step × `2` N-tile = `16` 回の `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` / wave。
    2. 因果マスク (`k_pos > q_pos`) + SWA 窓マスク (`is_swa && k_pos < q_pos - swa_window + 1`) + タイル単位 Online Softmax（`alpha` による `O` リスケールは 32 KV トークンに 1 回のみ）。
    3. `O[16×128] += P[16×32] × V[32×128]`: `2` K-step × `8` D-tile = `16` 回の WMMA / wave。
    4. 最終 `inv_l` 正規化 + Sigmoid Gate 乗算 → `out_f16` / `out_f32`。
- **期待効果:** SWA+Global Prefill Attention が **`2,727 ms → ~250–350 ms`（8–10× 高速化）**、4.5K 全体 Prefill が **`434 → 650–750+ tok/s`**（`IQ3_XXS`/`Q4_K` Prefill 最適化と合わせて **`1,000+ tok/s`** 視野）。

---

### Wave 3（短文・全般 Verify の壁突破）：`KLDQ-v4` 混合型融合 & `K/V` 60-CU 飽和 & `IQ3` 帯域引き上げ

#### 3A. 異種 `FFN Gate(IQ3_XXS) + Up(IQ3_S) + SiLU` 融合カーネル
- **現状:** `KLDQ-v4` の **16 層** で `ffn_gate` と `ffn_up` の型が異なる（`IQ3_XXS` と `IQ3_S`）ため、3 カーネル分離起動（`gate` + `up` + `silu_mul_batched_f16`）となり、ラウンドあたり **+32 launch** と **`16 × 19,968 × 16 × 4 B = 20.4 MiB`** の中間 FP32 読み書きが発生。
- **設計:** `glimmer_wmma_iq3_mixed_i8_fused_gu_silu_kernel<bool GATE_IS_IQ3S>` を追加。`s_X[16][272]` と `s_dx[8][2][8]` を 1 回だけロードし、Gate/Up それぞれに `iq3s_i8_decode_fragment` と `iq3_i8_decode_fragment` を順次適用（レジスタ重複回避で `0 B` スピル維持）→ SiLU + 乗算 + Q8_1 出力まで 1 カーネル完結。
- **期待効果:** **`-3.0〜-4.0 ms/r`**（短文・長文すべてに効く）。

#### 3B. 小 N `attn_k`/`attn_v`（`N=1,024`, `Q5_K`/`Q4_K`）のペア融合 + Split-K=2
- **現状:** `attn_k`（26× `Q5_K` + 26× `Q4_K`）と `attn_v`（40× `Q5_K` + 12× `Q4_K`）が各 `16 CTA` で別起動され、104 回/r にわたり **44/60 CU がアイドル**。
- **設計:** `K+V` ペア融合（同型・異型両対応、`32 CTA`）＋ `Split-K=2`（**`64 CTA ≥ 60 CU`**、既存の `d_bk_part_`/`d_bv_part_` を再利用し 0 B 追加 VRAM）で全 60 CU を飽和。
- **期待効果:** **`-2.5〜-3.5 ms/r`**。

#### 3C. `IQ3_S` / `IQ3_XXS` i8-WMMA の実効 HBM 帯域引き上げ（`260 → 380–450+ GB/s` 調査）
- **現状:** `IQ3_S` (`254 GB/s`) / `IQ3_XXS` (`271 GB/s`) は物理帯域の 47–50%。
- **A/B 検証設計:**
  1. `N = 6,656`（`ffn_down`, `attn_o`）で `BN_WAVES = 2`（`grid = 208 CTA` = 3.47 wave）vs 現行 `BN_WAVES = 4`（`104 CTA` = 1.73 wave, Wave-2 で 16 CU アイドル）の A/B。
  2. `M <= 16` の `Xq`（`16 × 19,968 = 312 KiB`, L2/MALL 常駐）に対する **Direct-L2 `uint4` ロード（Zero-Barrier / Zero-`s_X` LDS）** の A/B（`Q6_K` で `-22.3%` 効いた手法の `IQ3` 適用可否を `rocprofv3` で実測判定）。

---

### Wave 4（超長文 256K/1M & 品質・受理率ゲート）

1. **適応 Split-K（`SK ∈ {1, 4, 8, 16}`）:**
   - 32K〜256K の Global 層（13 層）および SWA 層で、`d_blogits_`（`12.93 MiB`, 非重複フェーズ）をワークスペースにエイリアスすることで **0 B 追加 VRAM のまま `SK=8/16`** まで拡張。
2. **`STRATA_GLIMMER_IQ3_I8_WMMA=1` の公式 KLD ゲート & 既定 ON 昇格:**
   - `KLDQ-v4` 固定ベースライン（FP16 WMMA）に対して `STRATA_GLIMMER_IQ3_I8_WMMA=1` の `ΔKLD` を計測し、`ΔKLD ≤ 0.001`（Gold）および 4.5K/32K/256K Needle 3/3 を確認した上で既定 ON へ昇格。
3. **Tree-Spec (`--tree-spec`) による受理率向上 A/B:**
   - 現在の線形ドラフト（`avg_accept = 4.5–5.3`）に対し、M=16 ツリー投機検証の受理率・verify オーバーヘッド・実効 `tok/s` を `KLDQ-v4` 実機で A/B 計測。
4. **256K / 512K 0-SSD 実測 & デスクトップアプリ（`KLDQ-v4` + LoRA）検証:**
   - `SWAP = (0, 0)`・`VRAM free`・Needle 3/3・Uncensored / Fable-5.1-Coder LoRA 併用時の速度/品質を確認。

---

## 3. 各 Wave で先行証明すべき Lean 4 定理一覧（`proofs/lean/StrataOptProofs.lean`）

| 予定定理番号 | Wave | 証明する不変条件 |
|---:|---|---|
| **Thm 212** | Wave 1 | `DF2` 双方向 Attention Split-K=4 の `540,672 B ≤ 808,192 B`（`d_logits_` エイリアス, 0 B 追加 VRAM）および `grid = 128 CTA` ≥ 60 CU 飽和 |
| **Thm 213** | Wave 2 | WMMA FlashAttention-2 Prefill (`BM=64, BN=32, D=128`) の LDS 合計 `28,672 B ≤ 32,768 B`（2 CTA/CU）および `s_K`/`s_V` エイリアス厳密整合 |
| **Thm 214** | Wave 3 | 異種 `IQ3_XXS + IQ3_S` FFN GU+SiLU 融合の `20.4 MiB/r` 中間 FP32 削減・32 launch/r 削減および `K/V` Split-K=2 の `64 CTA ≥ 60 CU` 飽和 |
| **Thm 215** | Wave 4 | `d_blogits_`（`12,931,072 B`）エイリアスによる `SK=16` Global Attention ワークスペース上限（`2,162,688 B ≤ 12,931,072 B`, 0 B 追加 VRAM）および 256K 52/52 層 VRAM 常駐予算 |

---

## 4. 検証ゲート基準（全 Wave 共通）

- **形式証明:** `~/.elan/bin/lean proofs/lean/StrataOptProofs.lean`（`0 errors / 0 warnings / 0 sorry / 0 axiom`）
- **共通化ガード:** `python3 tools/check_kernel_dedup.py` & `--check-env-hygiene`（`0 violations`）
- **CI / 単体テスト:** `ci_hardware_free_all.py --quick` 12 PASS / 0 FAIL、`glimmer_test_suite` 130/130 PASS、`strata-glimmer --self-test` 20/20 PASS
- **実機品質 & 0-SSD:** `SWAP = (0, 0)`、4.5K（および Wave 4 で 32K/256K）Needle-in-a-Haystack **3/3 PASS**、`ΔKLD ≤ 0.006`（目標 `≤ 0.001`）、`0 B` フラットスクラッチスピル

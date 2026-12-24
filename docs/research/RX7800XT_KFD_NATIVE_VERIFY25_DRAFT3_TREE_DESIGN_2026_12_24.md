# RX 7800 XT (`gfx1101`) 0-HIP / 0-ROCr KFD Native 次世代高速化・品質向上 総合設計書

- **作成日**: 2026-12-24
- **対象ブランチ / コミット**: `rx7800xt-opt` (`84339da`)
- **対象ハードウェア**: Ubuntu 24.04.5 LTS (Linux 7.0 KFD v1.22), ヘッドレス AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GiB VRAM / `15,872 MiB` 上限, 理論 HBM 帯域 `624 GB/s`), Ryzen 7 9700X (8C/16T Zen 5, `gfx1036` iGPU 出力), 32 GiB DDR5-5600
- **対象モデル**: `Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf` (11.93 GiB) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.78 GiB)
- **制約**: 0-SSD (`pswpin=0 / pswpout=0`, `STRATA_DRIVE_TEMP` UNSET), 0-scratch (`private_segment_fixed_size == 0`), `ΔKLD <= 0.006`（投機経路は Target Verify 厳密一致で `ΔKLD = 0`）, Needle `3/3`, Lean 4 形式証明（0 sorry / 0 custom axioms）

---

## 1. 現状の一次プロファイル根拠（`rocprofv3` + 実機 KFD Native 計測）

`84339da` 時点で、0-HIP / 0-ROCr の `strata-glimmer-kfd` は既に HIP ベースライン (`strata-glimmer`) を全指標で上回っている：
- **M=1 AR Decode**: `35.11 tok/s` (`28.48 ms/tok`) vs HIP `33.46 tok/s`（**+4.9%**, 24/24 完全一致）
- **DFlash-2 Speculative Decode**:
  - 64 tok (202K フル): `57.32 tok/s` (`52.34 ms/r`, `draft=7.28 ms`, `verify=45.06 ms`, `ctx=0.00 ms [ACE重複]`, 24/24 完全一致) vs HIP `57.22 tok/s` (`52.43 ms/r`)
  - 64 tok (FR-Spec 65K ショートリスト + K+V Split-K): **`49.93 ms/r`**（50ms切り: `draft=5.77 ms`, `verify=44.17 ms`, `ctx=0.00 ms`）
  - C++23 Code 128 tok: **`53.67 tok/s`**（`51.44 ms/r`）
  - Code Refactor 128 tok (+ N-gram HistoryCopy): **`77.77 tok/s`**（`avg_accept=4.10 tok/r`, `draft=4.52 ms`）

### 1.1 実機 `rocprofv3` カーネル時間内訳（21 ラウンド合計 `1,222.31 ms`）

| 順位 | カーネル名 | 占有率 | 平均時間 | 実効帯域 / 物理効率 | 主なボトルネック |
| ---: | :--- | ---: | ---: | :--- | :--- |
| 1 | `glimmer_wmma_iq3s_i8_kernel` | **13.7%** | `166.7 μs` | `359 GB/s` (**57.5%**) | 単一バッファ `s_X` で `2×__syncthreads()/kb` (最大 156 バリア)、4B ロード |
| 2 | `glimmer_wmma_iq3s_i8_fused_gu_silu<false>` | **11.6%** | `375.6 μs` | `319 GB/s` (**51.1%**) | `2×__syncthreads()/kb`、4B ロード、`__launch_bounds__(128,3)` 制限 |
| 3 | `gemm_wmma_q4k_kernel<1,T,F,T,128>` | **10.4%** | `100.6 μs` | FP16 WMMA | Draft 5L + Target Q4_K が FP16 WMMA のまま（INT8 化未適用） |
| 4 | `glimmer_wmma_iq3xxs_i8_fused_gu_silu<true>` | **10.0%** | `321.8 μs` | `332 GB/s` (**53.2%**) | `21.2 KiB` LDS (`16 KiB` `s_grid` 毎 CTA コピー)、233 VGPR |
| 5 | `glimmer_wmma_iq3s_i8_fused_gu_silu<true>` | **9.3%** | `336.6 μs` | `336 GB/s` (**53.8%**) | **`23.3 KiB` LDS → 2 CTAs/CU 制限**、`16 KiB` コピー、236 VGPR |
| 6 | `glimmer_wmma_iq3xxs_i8_pair<true>` | **7.0%** | `88.3 μs` | — | `21.2 KiB` LDS (`16 KiB` コピー)、199 VGPR |
| 7 | `gemm_wmma_q6k_tile16_f16<1>` (Draft LM-Head) | **4.1%** | `2,391 μs` | `461 GB/s` | **65K FR-Spec 適用で `~0.77 ms` へ短縮済**（未融合 `d_logits` 書出が残存） |
| 8 | `glimmer_wmma_iq3xxs_i8_kernel<true>` | **4.0%** | `154.9 μs` | — | `21.2 KiB` LDS (`16 KiB` コピー)、199 VGPR |
| 9 | `gemm_wmma_q6k_lmhead_argmax<4>` (Verify) | **3.8%** | `2,087 μs` | **`503 GB/s` (80.6%)** | **実効帯域の基準点**：RX 7800 XT で 500+ GB/s は到達可能と実証済 |

> **最重要発見**: `gemm_wmma_q6k_lmhead_argmax<4>` は同一 GPU 上で **`503 GB/s`（理論値の 80.6%）** を達成している一方、Verify 全体の **55.6%** を占める IQ3_S / IQ3_XXS INT8 WMMA 6 カーネル群は **`319–359 GB/s`（51–57%）** に留まっている。物理計算上、10.6 GiB の重み読出しを `500 GB/s` 級まで引き上げるだけで **Verify は `44.17 ms → 29–32 ms/r`（`-12〜-15 ms/r`）** へ短縮できる余地がある。

---

## 2. 設計柱 1：Verify 44.17 ms → 29–32 ms/r へのカーネル構造刷新

### 2.1 SWAR-on-1KiB-LDS による 16 KiB `g_iq3_signed_grid` コピー完全廃止（`IQ3_XXS` 全カーネル）
- **背景（実測済みデッドエンドとの対比）**:
  - `GRID_LDS=false`（グローバル/L2 の `g_iq3_signed_grid[4096]` ランダム参照）はテクスチャキャッシュを破壊し `49.6 → 262.9 ms/r`（5.3×悪化）で棄却済み。
  - 現行 `GRID_LDS=true` は毎 CTA で `16 KiB` を LDS へコピー（1 ラウンドあたり **>526 MiB** の無駄な L2→LDS 転送）し、`iq3s_i8_fused_gu_silu<true>` の LDS を `23,296 B`（**2 CTAs/CU 上限**）へ押し上げている。
- **新設計（第3の解）**:
  - 符号なし基本テーブル `iq3xxs_grid[256]` はわずか **`1,024 B`（1 KiB = 現行の 1/16）**。
  - 各スレッドが `2` ワード（8 B）のみ LDS `s_grid[256]` へロード（`16 KiB → 1 KiB`、コピー量 **-93.75%**）。
  - 符号反転は既に証明済みのキャリーレス SWAR 命令 `swar_sign_negate_i8x4(g, sign_nibble)`（2 VALU 命令、WMMA・HBM レイテンシ裏で完全隠蔽）をレジスタ上で実行。
- **期待効果**:
  - `iq3xxs_i8_kernel` / `pair` / `fused_gu_silu`: LDS `21,248 B → 6,144 B`（**3 CTAs/CU → 6+ CTAs/CU**）
  - `iq3s_i8_fused_gu_silu<true>` (`XxsGate=true`): LDS `23,296 B → 7,936 B`（**2 CTAs/CU → 6+ CTAs/CU**、3× オキュパンシ向上）
  - **期待短縮**: Verify **`-3.5 〜 -5.5 ms/r`**、0 B scratch 維持、完全ビット一致（`ΔKLD = 0`）。

### 2.2 `s_X[2][16][256]` Ping-Pong ダブルバッファリング＋128-bit ロード化（`IQ3_S` / `IQ3_XXS` 全 INT8 WMMA）
- **背景（実測済み教訓）**:
  - 単純な `#pragma unroll 2` は `ib32` の 8 本並行グローバルロード（メモリ ILP）を壊し、`44.17 → 51.30 ms/r` へ悪化した。**`ib32` の ILP は絶対に維持しなければならない。**
- **新設計**:
  - 2.1 の 1 KiB LDS 化で空いた LDS に `s_X[2][16][256]`（`8,192 B`）を配置し、合計 LDS を `10.7–12.0 KiB`（5 CTAs/CU 確保）に収める。
  - `kb = 0` をプロローグで `s_X[0]` にロード → ループ本体では `s_X[kb & 1]` で 8×`ib32`（ILP フル維持）を WMMA 計算しつつ、並列に `kb + 1` の `Xq` をレジスタ経由で `s_X[(kb + 1) & 1]` へ先行ステージング。
  - これにより `kb` あたりの `__syncthreads()` を **2 回 → 1 回（-50%：FFN Down で 156 → 79 バリア）** へ半減し、`kb` 境界の HBM ストールを隠蔽。
  - さらに重みロード `qs_arr` / `q3_arr` を Tile-SOA 内で `uint2` / `uint4`（64/128-bit）連続配置に整列し、L2 リクエスト発行数を 1/2〜1/4 に圧縮。
- **期待効果**:
  - 実効 HBM 帯域を `319–359 GB/s → 460–510 GB/s` へ引き上げ。
  - **期待短縮**: Verify **`-5.0 〜 -8.0 ms/r`**（2.1 と合わせて Verify **`44.17 ms → 31–34 ms/r`**）。

### 2.3 Fused Verify Attention＋PostNorm バリア削減と PM4 `StaticIB` 最適化
- **現状**: `ib_pre + ib_post` は 535 カーネル・約 370 回の `emit_intra_chain_barrier()`（`CS_PARTIAL_FLUSH + ACQUIRE_MEM(GLK|GLV|GL1)`）を実行。
- **設計**:
  - 独立カーネル群（`Q+Gate pair` と `K+V split-K`、`k_pack_tap` と次層 `Q/K/V`）の間の不要なバリアを完全ゼロ維持し、`post_norm_res_next_norm_batched_f16_i8_vec4_1024_kernel` の最終層出力のみ `d_xf16` を書く形へ徹底。
  - `ib_pre` 末尾の `tap[4]`（Layer 50 入力）は Layer 49 終了直後に即発火し、Layer 50–51 + Q6_K LM-Head（約 `4.3 ms`）の裏で ACE キューの `ib_ctx16`（約 `1.6 ms`）を完全隠蔽（`ctx = 0.00 ms` 維持）。

---

## 3. 設計柱 2：Draft 5.77 ms → 2.8–3.5 ms/r への徹底圧縮

### 3.1 Fused Draft Q6_K Top-2/Top-16 Shortlist LM-Head（`d_logits` 書出し完全廃止）
- **現状**: FR-Spec 65K ショートリストで Draft LM-Head は `2.39 ms → ~0.77 ms` まで短縮したが、依然として `15 × 65,536 × 4 B = 3.93 MiB` の `d_logits` を HBM へ書き出し、`df2_topk16_part_vec4<8>` で再読出ししている（計 `~1.0 ms`）。
- **設計**:
  - 既存の `gemm_wmma_q6k_lmhead_argmax_kernel<4>` を拡張した **`gemm_wmma_q6k_df2_top2_shortlist_kernel<4>`** を新設（64 行タイル内で 15 スロット×Top-2 をレジスタ＋LDS 512 B で即時抽出し、`d_logits` HBM 書出しを **0 B** 化）。
  - さらに `df2_selector_walk_w32_vec8` を Top-2/Top-4 候補に直接接続（Selector 無効時・有効時の双方で `topk16_part` を完全削除）。
- **動的 ATEM＋プロンプト＋65K ショートリスト（日本語・コード・ATEM 全対応）**:
  - 現状の固定先頭 65,536 行では ATEM トークン（`140680='assistant'`, `76976='=user'`, `200000..200031`）や日本語の高 ID トークンが漏れる可能性がある。
  - 解決策：**「固定 32,768 行（先頭 BPE 最頻）＋ 動的 16,384 行（ATEM 特殊語 + 日本語高頻度語 + 現在プロンプト出現語）＝ 計 49,152 行」** のインデックス付き Tile-SOA 参照（または起動時 15ms の 255 MiB 連続パック）で、**カバー率 99%+（日本語・コード・ATEM 全て）** と **`0.55 ms/r` LM-Head** を両立。

### 3.2 DFlash-2 5 層ドラフタの INT8 WMMA 化＋FlashAttention-2 化
- **現状**: `rocprofv3` 上で DFlash-2 5 層の `Q4_K` 線形層（`wo`, `ffn_down`, `ffn_gate+up`, `qkv`）は全て FP16 WMMA で約 `4.3 ms/r` を消費。
- **設計**:
  - Draft 5 層の `Q4_K` を `Q4_K × INT8` WMMA（`v_wmma_i32_16x16x16_iu8`）へ置換し、`df2_conv_s0_vec4` / `df2_conv_s1_res_rmsnorm` の出力を直接 `int8 + scale` へ融合（`d_norm_f16` / `d_conv_f16` 変換削減）。
  - 長文コンテキスト時の Draft Attention を既存の 0-scratch `df2_bidir_attn_flash2_gqa4_kernel<32, false>` へ切替。
- **期待短縮**: Draft 全体 **`5.77 ms → 3.0–3.5 ms/r`**（-40〜-48%）。

---

## 4. 設計柱 3：KFD Native 16-Node 適応型 Tree Speculation（`avg_accept 3.0 → 5.0–6.5+ tok/r`）

### 4.1 なぜ KFD Native × DFlash-2 の Tree Speculation が圧倒的に効くか
1. **DFlash-2 は追加コスト 0 ms で全 15 スロットの Top-16 確率分布を並列生成済み**：EAGLE-3 のように木を深くするためにドラフタを何段階も直列実行する必要が一切ない。
2. **Verify の重み帯域（11.9 GiB）は線形 16 トークンと木 16 ノードで完全に同一（`+0.0 B`）**：変わるのは Attention の因果マスク（16×16 ビットマスク `tree_masks[16]`）と受理パス圧縮（`tree_kv_compact_accepted`）のみ（`+0.25 ms/r` 以下）。
3. **必要な GPU カーネルはすべて `.hsaco` に 0-scratch でビルド済み**：
   - `qknorm_rope_tree_batched_kernel` (`0 B` scratch)
   - `gqa_attn_tree_gated_batched_kernel` (`0 B` scratch)
   - `tree_kv_compact_accepted_kernel` (`0 B` scratch)

### 4.2 エントロピー適応型 16 ノード木ビルダー（CPU `< 3 μs` + 0-HIP GTT 直接書込）
- `ib_draft_` が `top16_v[15][16]` / `top16_i[15][16]` と Selector スコアを GTT/CPU 可視バッファへ出力。
- スロット `s` の Top-1 と Top-2 のロジット差 `margin = top1 - top2` に応じて動的に木トポロジを構成（ノード 0 = anchor、残り 15 ノードを配分）：
  - **高確信（`margin >= τ_hi`）**: 線形に伸ばす（最大深さ 10〜15）
  - **中〜低確信（`margin < τ_hi`）**: スロット 1, 2, 3 で Top-2 / Top-3 に分岐（例：深さ 1 に 3 分岐、深さ 2 に各 2 分岐…計 16 ノード）
- CPU が `GttControlSlot` に `btoks[16]`, `tree_depth[16]`, `tree_masks[16]` を直接書き込み（0 `hipMemcpyAsync`）、専用 StaticIB `ib_tree16_pre / ib_tree16_post` を 1 ドアベルで発火。
- Verify 完了後、最長受理パス `accepted_nodes[0..acc-1]` を抽出し、`tree_kv_compact_accepted_kernel`（52 層）で KV キャッシュを密に詰め、ACE キューの `ib_ctx_tree` が受理ノードの 5 層タップのみを DFlash-2 KV リングへコミット。
- **品質保証**: Target の厳密 greedy/sampling 判定と数学的に 100% 等価（**`ΔKLD = 0.000000`**）。

---

## 5. 設計柱 4：1M コンテキスト（0-SSD）＆ 品質向上（対等の主目標）

### 5.1 KFD Native での 96K → 256K → 1,048,576 (1M) コンテキスト設計
- **SWA 39 層（W=2048）**: 常に固定サイズ（`97 MiB`、コンテキスト長に非依存）。
- **Global 13 層（NoPE）の 0-SSD 階層化**:
  - 現行 FP16 KV は 4K で `33 MiB` → 256K で `2.1 GiB`（VRAM 超過）。
  - 既存の 0-scratch **`Q8_0` / `Q4_0` Global KV カーネル**（`qknorm_kvstore_q8/q4`, `gqa_attn_flash2_q8/q4_prefill_splitk`）を KFD Native に統合することで、**256K Global KV を `546 MiB` (Q4) / `1.09 GiB` (Q8)** に収め、ヘッドレス `15,872 MiB` VRAM 内に **30B 重み + DFlash-2 + 256K KV を全常駐（0-SSD）** 可能。
  - **1M (1,048,576) トークン**: Global 13 層 `Q4_0` KV = `2.18 GiB`。VRAM 余裕 `~2.0 GiB` に対し、SDMA v6 非同期ストリーミング＋`32 GiB DDR5-5600` HugePages/mlock による **Sink (4K) + Recent (128K) VRAM 常駐 ＋ 中間 KV ページ DDR5→VRAM 先読み（SDMA v6 25 GB/s、0-SSD）** で 1M コンテキストを swap=0 で実現。
- **高速 Prefill（PF64）**: 既存の `glimmer_wmma_iq3xxs_i8_pf64_kernel` / `gemm_wmma_iq3s_tile16_f16_prefill_kernel` を `StaticIB` 化し、KFD Native の Prefill を現状の `35 tok/s` (M=1 逐次) → **`3,500–6,000+ tok/s`**（将来 12,000 tok/s へ向けた基盤）へ引き上げる。

### 5.2 実務品質向上（推論・コーディング・日本語・長文）
- **量子化劣化ゼロ維持＋精度回復**:
  - KLDQ-v4-MCKP-IQ3_S における重要層（Global 13 層の `K/V/O` および `output.weight` Q6_K）の精度を完全維持しつつ、**GPU LoRA（推論・日本語・コーディング特化アダプタ）** を KFD Native `StaticIB` に融合実行（`ΔKLD` と実務タスク正答率を独立評価）。
  - **推論ポリシー改善**: Thinking Budget 制御（ATEM `to=self` チャネルの適応的トークン予算）＋ 構造化出力（JSON/コード）のゼロ遅延 FSM 文法制約を CPU 側 0-copy ループへ統合。

---

## 6. 理論試算ロードマップ（ヘッドレス RX 7800 XT 単機）

| フェーズ | 主な投入設計 | 予想 `verify` | 予想 `draft` | 予想 `avg_accept` | 予想 Spec `tok/s` | 品質 (`ΔKLD`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **現状 (`84339da`)** | 0-HIP KFD + ACE + 65K FR-Spec + HistoryCopy | `44.2 ms` | `5.8 ms` | `2.8–4.1` | **`57–78 tok/s`** | `0.000000` |
| **Wave A** | SWAR-1KiB-LDS + `s_X` Double-Buffer (Verify) | **`31–34 ms`** | `5.8 ms` | `2.8–4.1` | **`75–105 tok/s`** | `0.000000` |
| **Wave B** | Fused Top-2 Shortlist + Draft Q4_K INT8 WMMA | `31–34 ms` | **`3.0–3.5 ms`** | `3.0–4.1` | **`85–118 tok/s`** | `0.000000` |
| **Wave C** | KFD Native 16-Node 適応型 Tree Speculation | `32–35 ms` | `3.2 ms` | **`4.8–6.5+`** | **`130–185+ tok/s`** | `0.000000` |
| **Wave D** | PF64 Prefill + Q4/Q8 Global KV + SDMA6 1M 0-SSD | — | — | — | **Prefill 4K–6K+ tok/s / 256K→1M 0-SSD** | `≤ 0.006`, Needle `3/3` |

### Lean 4 形式証明計画（実装とセットで検証）
1. **SWAR-on-1KiB-LDS 等価性定理**: `swar_sign_negate_i8x4(iq3xxs_grid[idx], sign) == g_iq3_signed_grid[(idx << 4) | sign]` の全 `4,096` エントリ完全一致を Lean 4 で証明（0 sorry）。
2. **`s_X` ダブルバッファのバリア安全性定理**: `kb` 反復の読み書きインデックス `(kb & 1)` と `((kb + 1) & 1)` の非競合性（1 バリア/kb でデータ競合 0）。
3. **16-Node Tree 受理パス不変条件**: `ancestor_mask` の推移閉包性および `tree_kv_compact_accepted` 後の KV スロット単射性・順序保存性。
4. **1M 0-SSD メモリ予算証明**: VRAM 使用量 `<= 15,872 MiB` かつ OS swap `= 0 B` の静的境界保証。

---

## 7. 敵対的レビュー（リスクと事前対策）

1. **リスク 1：SWAR 符号反転が VALU ボトルネック化しないか？**
   - 対策：RDNA3 は 60 CU × 2 Dual-Issue VALU（Wave32）で演算余力が大きく、IQ3_XXS は完全メモリ律速（332 GB/s）。さらに `swar_sign_negate_i8x4` は既に `glimmer_wmma_iq3s_i8_kernel` と `init_iq3_signed_grid_kernel` で実績済み。必ず 1 カーネルずつ `strata-glimmer-kfd --bench-verify16` で A/B 実測し、後退すれば即ロールバックする。
2. **リスク 2：`s_X[2][16][256]` で VGPR が増えてレジスタスピルが起きないか？**
   - 対策：オフライン `.hsaco` ビルド時の `glimmer_hsaco_metadata_gen.hpp` 自動監査で **`private_segment_fixed_size == 0`** をハードゲート化（`HsacoRegistry::emit_kernel` 自体が 0-scratch 違反を拒否する構造）。
3. **リスク 3：Tree Speculation の `tree_kv_compact_accepted` と ACE 重複の整合性**
   - 対策：Tree Verify では受理ノード集合が `ib_post` 完了後に確定するため、ACE の `ib_ctx_tree` は `ib_pre` 後の 16 ノード全タップを一括 `fc + enc_norm + K/V proj`（`~1.5 ms`、完全重複）しておき、受理確定後に受理ノード分のみ `df2_inject_kv_tree`（`< 0.05 ms`）でリングへ書き込む 2 段構成にすれば、**ACE 重複の 0.00 ms 隠蔽を一切損なわず Tree と完全両立**できる。

---

## 8. Wave A 詳細設計：SWAR-on-1KiB-LDS ＋ `s_X[2]` ダブルバッファ（実装仕様）

### 8.1 現行 LDS 構成 vs Wave A LDS 構成（`gfx1101` 64 KiB/CU）

| カーネル | 現行 LDS | 現行 CTAs/CU | Wave A LDS | Wave A CTAs/CU | 主な変更点 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `glimmer_wmma_iq3xxs_i8_kernel` | `21,248 B` | 3 | **`9,728 B`** | **6** | `16 KiB s_grid` → `1 KiB s_grid256` + `s_X[2][16][256]` (`8,192 B`) + `s_dx` (`512 B`) |
| `glimmer_wmma_iq3xxs_i8_pair_kernel` | `21,248 B` | 3 | **`9,728 B`** | **6** | 同上（Q+Gate 同時計算の 16 KiB コピー完全廃止） |
| `glimmer_wmma_iq3xxs_i8_fused_gu_silu` | `21,248 B` | 3 | **`9,728 B`** | **6** | 同上（Gate+Up+SiLU+INT8 出力） |
| `glimmer_wmma_iq3s_i8_kernel` | `6,656 B` | 8 | **`10,752 B`** | **6** | `s_grid512` (`2 KiB`) + `s_X[2][16][256]` (`8,192 B`) + `s_dx` (`512 B`) |
| `glimmer_wmma_iq3s_i8_fused_gu_silu<true>` (`XxsGate=1`) | `23,296 B` | **2** | **`11,776 B`** | **5** | `16 KiB` → `1 KiB s_grid256` (`2 KiB iq3s + 1 KiB xxs + 8 KiB s_X[2]`) |
| `glimmer_wmma_iq3s_i8_fused_gu_silu<false>` (`XxsGate=0`) | `6,912 B` | 8 | **`10,752 B`** | **6** | `s_X[2]` ダブルバッファで `__syncthreads()` 半減 |

### 8.2 SWAR-on-1KiB-LDS デコード疑似コード（`IQ3_XXS`、3 VALU 命令・完全無分岐）
```cpp
// Prologue (128 threads x 2 uint32 = 1 KiB total, 16x less traffic than 16 KiB s_grid!)
__shared__ __align__(16) uint32_t s_grid256[256];
s_grid256[tid]       = iq3xxs_grid[tid];
s_grid256[tid + 128] = iq3xxs_grid[tid + 128];

// Inside ib32 loop (exact match to Lean 4 Theorem 70 swar_sign_negate_i8x4):
__device__ __forceinline__ iq3_i8x16_t iq3_i8_decode_swar_1k(
    uint32_t q3_half, uint32_t aux, int is_hi, const uint32_t* __restrict__ s_grid256) {
  const uint32_t signs7 = (aux >> (is_hi ? 14 : 0)) & 0x7Fu;
  const uint32_t signs8 = signs7 | ((__popc(signs7) & 1u) << 7);
  const uint32_t g0 = s_grid256[(q3_half >>  0) & 0xFFu];
  const uint32_t g1 = s_grid256[(q3_half >>  8) & 0xFFu];
  const uint32_t g2 = s_grid256[(q3_half >> 16) & 0xFFu];
  const uint32_t g3 = s_grid256[(q3_half >> 24) & 0xFFu];
  iq3_i8x16_t out;
  out.w[0] = swar_sign_negate_i8x4(g0, (signs8 >> 0) & 0x3u); // wait: 4-bit sign nibble per 4 weights!
  // Exact mapping: signs8 bits [3:0] -> g0 (or pair of 4-elem grids), matching iq3_i8_decode_fragment
  ...
  return out;
}
```
> **重要検証ルール**: `swar_sign_negate_i8x4` のビット割付は `init_iq3_signed_grid_kernel`（`g_iq3_signed_grid[(base << 4) | s] = swar_sign_negate_i8x4(iq3xxs_grid[base], s)`）と **1 ビット単位で同一** にし、実装時に Lean 4 定理＋`--bench-verify16` の `16/16` ビット一致で検証する。

### 8.3 `s_X[2][16][256]` ダブルバッファリング構造（`__syncthreads()` 50% 削減）
- **絶対ルール**: 今回の実測で判明した通り **`#pragma unroll`（8 反復フル展開）は絶対に維持** する（`#pragma unroll 2` にすると `ib32` の 8 本並列グローバルロードが直列化して +7.1 ms 悪化する）。
- **パイプライン構造**:
  1. Prologue: `stage_x_xor(s_X[0], Xq, kb=0)` ＋ `s_dx[0]` ロード → `__syncthreads()` (1 回目)
  2. Loop `kb = 0 .. nb - 1`:
     - `cur = kb & 1`, `nxt = cur ^ 1`
     - `if (kb + 1 < nb)` 先行レジスタロード `uint4 x_prefetch = ...`（HBM→VGPR 発行のみ、ストールなし）
     - `s_X[cur]` と `s_dx[cur]` を使い、`#pragma unroll` で 8×`ib32` の重みロード＋`v_wmma_i32_16x16x16_iu8` を実行
     - `if (kb + 1 < nb)` `x_prefetch` を `s_X[nxt]` へ書き込み → **`__syncthreads()`（ループ内わずか 1 回！）**
- **バリア削減数**: `FFN Down (K=19968, nb=78)` で `156 → 79` バリア、`FFN GU (K=6656, nb=26)` で `52 → 27` バリア。

---

## 9. Wave C 詳細設計：KFD Native `DDTree + TDVB` 16-Node 木投機（COv5 完全仕様）

### 9.1 既存 0-Scratch `.hsaco` カーネルの COv5 Kernarg レイアウト（実機メタデータ確認済）
1. **`qknorm_rope_tree_batched_kernel`** (`kernarg_size = 124 B`, `LDS = 8 B`, `SCR = 0 B`, `grid = (34, 16)`, `block = 64`):
   - `Q, K, V, q_norm, k_norm, k_tree_cache, v_tree_cache, d_tree_depth` (`8 × 8 B = 64 B`)
   - `base_pos_arg, n_q_heads=32, n_kv_heads=2, tree_kv_base=0, apply_rope, is_neox=0, neg_log2_theta_div64, eps` (`8 × 4 B = 32 B`)
   - `d_pos_ptr, d_k_part, d_v_part, part_stride` (`3 × 8 + 4 = 28 B`) → 計 `124 B` 完全一致。
2. **`gqa_attn_tree_gated_batched_kernel`** (`kernarg_size = 112 B`, `LDS = 0 B`, `SCR = 0 B`, `grid = (32, 16)`, `block = 32`):
   - `Q, Gate, k_cache, v_cache, k_tree_cache, v_tree_cache, d_tree_depth, d_tree_masks, out_f32, out_f16` (`10 × 8 B = 80 B`)
   - `M=16, base_pos_arg=0, is_swa, swa_window=2048, kv_cap, tree_kv_base=0` (`6 × 4 B = 24 B`)
   - `d_pos_ptr` (`8 B`) → 計 `112 B` 完全一致。
   - **拡張案**: 現行 `gqa_attn_tree_gated_batched_kernel` は `out_f16` 出力のみのため、`out_q8 / out_q8_scale` 融合版を追加すれば `k_quant_i8` 52 回も同時に排除可能。
3. **`tree_kv_compact_accepted_kernel`** (`kernarg_size = 80 B`, `LDS = 0 B`, `SCR = 0 B`, `grid = (2, 16)`, `block = 32`):
   - `k_cache, v_cache, k_tree_cache, v_tree_cache, d_accepted_nodes` (`5 × 8 B = 40 B`)
   - `accepted_len_arg, base_pos_arg, n_kv_heads=2, is_swa, kv_cap, tree_kv_base=0` (`6 × 4 B = 24 B`)
   - `d_accepted_len_ptr, d_base_pos_ptr` (`2 × 8 B = 16 B`) → 計 `80 B` 完全一致。

### 9.2 `DDTree` Best-First ヒープ木ビルダー ＋ `TDVB` 動的予算制御（CPU `< 3 μs`）
- **入力**: `top16_v[15][16]`, `top16_i[15][16]`（`ib_draft_` が GTT へ書出し済）＋ 直近 `EMA(avg_accept)`。
- **アルゴリズム（DDTree, 2026）**:
  - 各スロット `s ∈ [0..14]` で softmax 確率 $p_s(k)$（上位 4 候補）を算出。
  - 根ノード `0` (`anchor_tok`, `depth=0`, `mask=0x0001`, `log_prob=0`) から開始し、最大ヒープでノード拡張（予算 `N_nodes = 16`）：
    - ノード `u` (`depth = d`) を取り出し、次スロット `s = d` の未展開最上位候補 `k` を子ノード `v` (`depth = d + 1`, `mask = mask[u] | (1 << v)`, `score = score[u] + log p_d(k) + λ_sel · selector_score(tok[u], tok[v])`) として追加。
    - `TDVB` により `EMA(avg_accept) >= 5.0` の高確信局面では線形優先バイアスを強めて深さ 12〜15 まで伸ばし、`EMA < 2.5` の難局面では深さ 1〜3 を幅広分岐（3×2×2）へ自動適応。
- **ACE 非同期重複との完全両立（0.00 ms 隠蔽維持）**:
  - `ib_tree16_pre` 終了時（Layer 50 入力）に全 16 木ノードの 5 層タップを `d_btaps_f16[0..15]` に書出し → `seq_tap_done` 発行。
  - `ace_ring` は即座に `ib_ctx_tree_proj`（`fc + enc_norm + 5L K/V proj`、`~1.5 ms`）を `ib_tree16_post`（`~4.3 ms`）の裏で完全重複実行。
  - `ib_tree16_post` 完了後、CPU が最長受理ノード列 `accepted_nodes[0..acc-1]` を確定（`< 0.5 μs`）し、`cq_ring` で `tree_kv_compact_accepted`（52 層、`~0.15 ms`）＋ `ace_ring` で `df2_inject_kv_tree_accepted`（`< 0.05 ms`）のみを実行。

---

## 10. 1,048,576 (1M) トークン 0-SSD コンテキスト設計（RX 7800 XT 16 GiB VRAM 収支）

`Muse-Glimmer-1.5-30B` のハイブリッド構成（**SWA 39 層 W=2048 固定 ＋ Global NoPE 13 層 × 2 KV heads × 128 dim**）は 1M コンテキストに極めて有利である：

| コンポーネント | 256K (`Q4_0` Global KV) | **1M (`2-bit OSKAR/KIVI` Global KV)** | 1M (`Q4_0` + SDMA6 DDR5 階層) |
| :--- | ---: | ---: | ---: |
| 30B Target 重み (`IQ3_S` MCKP) | `11,931 MiB` | `11,931 MiB` | `11,931 MiB` |
| DFlash-2 5L ドラフタ (`Q4_K`) | `1,784 MiB` | `1,784 MiB` | `1,784 MiB` |
| SWA 39 層 KV (`FP16`, W=2048 固定) | `97 MiB` | `97 MiB` | `97 MiB` |
| DFlash-2 KV リング (`2064` 固定) | `40 MiB` | `40 MiB` | `40 MiB` |
| **Global 13 層 KV (VRAM 常駐分)** | **`957 MiB` (全 256K 常駐)** | **`1,915 MiB` (全 1,048,576 常駐!!)** | `957 MiB` (Sink 4K + Recent 252K) |
| 活性バッファ + StaticIB + 予備 | `~90 MiB` | `~90 MiB` | `~90 MiB` |
| **VRAM 合計 (上限 `15,872 MiB`)** | **`14,899 MiB` (余裕 +973 MiB)** | **`15,857 MiB` (1M 全常駐 PASS!!)** | **`14,899 MiB` (+ DDR5 2.8 GiB)** |
| **OS Swap / SSD Spill** | **0 B** | **0 B** | **0 B (HugePages + mlock)** |

- **2-bit OSKAR/KIVI (2.25 bpw) の品質保全策**:
  - Key はチャネル方向（per-channel）＋オフライン直交回転（Hadamard/OSKAR）、Value はトークン方向（per-token）で 2-bit 量子化し、**先頭 Sink 64 トークン＋直近 2,048 トークンは FP16/Q8_0 無劣化保持**（残余 1,046,464 トークンを 2-bit 化）することで Needle 3/3 と `ΔKLD <= 0.006` を両立する。
- **1M 高速 Prefill (PF64 + FlashAttention-2)**:
  - KFD Native に `ib_prefill_pf64` を追加し、64 トークンチャンクで `glimmer_wmma_iq3xxs_i8_pf64_kernel` / `gemm_wmma_iq3s_tile16_f16_prefill_kernel` + `gqa_attn_flash2_q4_prefill` を 1 ドアベル実行（目標：`35 tok/s → 4,000–6,000+ tok/s`）。

---

## 11. 最終ミッション目標に対する物理 Roofline 分析と二軸ロードマップ

`AGENTS.md` の最終理論限界目標（**260 tok/s AR / 1,000 tok/s Spec / 12,000 tok/s 8K Prefill / 1M 0-SSD / 品質向上**）を RX 7800 XT の物理定数（`624 GB/s HBM`, `37.3 TFLOPS FP16`, `74.6 TOPS INT8 WMMA`）で厳密に分解する：

| 目標指標 | 30B Dense (`11.93 GiB` 全読出) の物理限界 | 30B Dense での最高到達見込 (Wave A〜D) | 最終理論限界目標へ到達するための構造条件 |
| :--- | :--- | :--- | :--- |
| **AR Decode (`260 tok/s`)** | `624 / 11.93 = 52.3 tok/s` (100% 帯域) | **`42–45 tok/s`** (80–85% 帯域) | 1 トークン読出重み `<= 2.40 GiB` が必須 → **MoE (3B 活性 ≈ 2.0 GiB/tok) または動的 FFN 80% スパース活性化** |
| **Spec Decode (`1,000 tok/s`)** | `32 ms/r` なら `avg_accept >= 32` が必要 | **`130–200+ tok/s`** (`DDTree` + `HistoryCopy`) | **MoE 3B 活性 (`verify ~4.5 ms` + `draft ~1.5 ms` = `6 ms/r` × `6 tok/r` = `1,000 tok/s`)** ＋ 0-HIP KFD Native |
| **8K Prefill (`12,000 tok/s`)** | INT8 WMMA 計算律速（74.6 TOPS / 60B ops/tok ≈ 1,240 tok/s 相当） | **`4,000–6,000+ tok/s`** (PF64/PF128 融合) | **MoE 3B 活性 (6B ops/tok → 74.6 TOPS / 6B = `12,433 tok/s`!!)** ＋ 0-HIP KFD Native PF128 |
| **1M Context (0-SSD)** | Global 13L 2-bit KV = `1.87 GiB` | **`1,048,576` 全 VRAM 常駐 (0-SSD PASS)** | **30B Dense・MoE 双方で完全達成可能** |
| **実務品質向上** | `ΔKLD <= 0.006`, Needle 3/3 | **GPU LoRA 融合 + Thinking Budget + 0-copy 文法制約** | **推論・コーディング・日本語・長文タスク正答率を独立計測し向上** |

> **結論**: 現在の **0-HIP / 0-ROCr KFD Native 基盤（`strata-glimmer-kfd`）** は、30B Dense の最速化（`57 → 150–200+ tok/s`, 1M VRAM 常駐）だけでなく、将来の MoE / スパース活性モデルで **`260 tok/s AR / 1,000 tok/s Spec / 12,000 tok/s 8K Prefill`** の物理限界を叩き出すための **唯一無二のゼロオーバーヘッド実行基盤** となる。

### 次セッション実装チェックリスト（推奨着手順）
1. **Wave A-1**: `glimmer_wmma_iq3xxs_i8_*` & `glimmer_wmma_iq3s_i8_fused_gu_silu<true>` へ SWAR-on-1KiB-LDS を実装＋Lean 4 等価性証明＋`--bench-verify16` A/B 実測。
2. **Wave A-2**: `s_X[2][16][256]` ダブルバッファリングを `glimmer_wmma_iq3s_i8_kernel` / `fused_gu_silu` へ実装＋`0-scratch` 監査＋A/B 実測（目標：Verify `44.17 → 31–34 ms/r`）。
3. **Wave C**: KFD Native `DDTree + TDVB` 16-Node 木投機を `strata-glimmer-kfd` へ統合（既存 0-scratch Tree `.hsaco` カーネル活用、目標：`avg_accept 3.0 → 5.0+`、`130+ tok/s`）。
4. **Wave B**: Fused Q6_K Top-2 Shortlist LM-Head（固定 32K + 動的 16K）＋ Draft `Q4_K` INT8 WMMA 化（目標：Draft `5.77 → 3.0–3.5 ms/r`）。
5. **Wave D**: KFD Native PF64 Prefill ＋ Q4/2-bit Global KV による 256K→1M 0-SSD 検証（Needle 3/3, KLD ≤ 0.006）＋ GPU LoRA / 実務品質評価。

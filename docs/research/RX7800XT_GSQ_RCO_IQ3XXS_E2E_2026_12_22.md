# GSQ-RCO IQ3_XXS E2E 対応と P59 回帰修正（2026-12-22）

対象: Ubuntu 24.04.5 LTS / ROCm 10.2 (`gfx1101`, RX 7800 XT) / Muse Glimmer 1.5-30B。
OS swap 無効 (`/proc/swaps` 空)。

## 1. P59 HEAD ビルド修正・回帰修正（commit `521403b96`）

### ビルド破損の修正
- `glimmer_e2e_runner.cpp`: `GgufTensorEntry::type` → `.qtype`、`verify_w2_enabled` を host 側ヘルパ `runner_w2::verify_w2_enabled_host()` に分離。
- `glimmer_dflash2_gfx1101.hip`: `store_head128_q8_i8_packed_w32` 前方宣言、`__hip_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)` → `__threadfence()`、`__shfl_xor_sync(0xFFFFFFFFu, ...)` → `0xFFFFFFFFull`（64-bit mask）。
- `glimmer_df2_draft_fused_gfx1101.hpp`: `launch_df2_conv_s1_res_rmsnorm_f16` の inline 重複を削除し `.hip` に非 inline 定義を追加。
- `glimmer_hip_backend.hpp`: 初回の adapter 観測で epoch を増分しないよう修正。

### DFlash-2 draft 回帰の原因と修正
P59 で `launch_qknorm_rope_kvstore_batched` に `!d_k_cache || !d_v_cache` ガードが追加され、
drafter が渡す `nullptr, nullptr`（in-place Q/K norm+RoPE）で即 return していた。
- 修正: `(!d_k_cache != !d_v_cache)` のみ拒否し、両方 nullptr を許可。
- 結果: 64 tok default `verify=48.51 ms/r, draft=6.86, acc=3.32, 59.87 tok/s`（P59 前 50.59/56.94 から改善）。
- 128 tok default `verify=49.14, draft=6.91, acc=5.08, 90.65 tok/s`。i8 opt-in `verify=45.86, acc=5.08, 96.39 tok/s`。
- ゲート: self-test 20/20、`glimmer_test_suite` 130/130、`--verify-gpu-cpu` 8/8、`ci_hardware_free_all.py --quick` 12 PASS / 0 FAIL / 2 SKIPPED。

## 2. GSQ-RCO IQ3_XXS モデル

`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` の `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`
（12,627,774,976 B、731 テンソル）を `/home/pengin0503/muse-glimmer-1.5/GSQ-RCO/` に取得。

型構成（`rco-allocation.txt`）:
`BF16=1 (token_embd), F32=313, Q8_0=104 (K/V), IQ3_XXS=61, IQ3_S=65, Q3_K=30, Q2_K=23, IQ2_XS=22,
IQ2_S=48, IQ2_XXS=19, IQ1_M=13, IQ1_S=11, IQ4_XS=9 (lm_head 含む), Q2_0=8, Q4_K=4`。

### E2E 対応で見つけた未対応・バグ
1. **IQ3_S / Q3_K の GEMV/GEMM 未実装**: `glimmer_gsq_rco_mixed_gfx1101.hpp` に 10 型化して追加
   （`spec` 登録、Wave32 GEMV impl、2D-grid batched GEMM wrapper、ディスパッチ switch）。
2. **IQ1_S / IQ1_M の `iq1s_grid_gpu` 展開バグ**: この表は linear nibble ではなくバイト内
   low/high ニブル交互配置（CUDA と同じ `[n0,n2,n4,n6,n1,n3,n5,n7]`）。修正後、
   10 型すべて CPU 参照と一致（`gemv_max/gemm_max <= 1.5e-7`, `cos = 1.00000000`）。
3. **BF16 `token_embd` の CPU 常駐化とバッチ/ドラフター埋め込み**:
   - BF16 token_embd は自動で CPU 常駐、`enqueue_forward_batched_body` に CPU lookup + H2D + weightless RMSNorm を追加。
   - drafter はターゲット `d_tok_embd_` を Q4_K kernel で参照していたため、CPU 常駐時は
     `df2_.d_toks` を host に読み `lookup_embd_batch` → `df2_.d_h` に供給（nullptr 違法アクセス解消）。
4. **drafter LM-head の型固定バグ**: drafter はターゲット `output.weight` を使うが、常に Q4_K kernel を
   呼んでいた。GSQ-RCO は IQ4_XS なので `-1` drafts になっていた。`qtype_lm_head_` で dispatch し、
   drafter 最終 RMSNorm が f32 も書くよう修正。
5. **`forward_batched` 混合経路の型固定**:
   - `w_o` / FFN gate+up / FFN down を `dispatch_proj_batched_by_qtype` 経由に変更。
   - 混合モデルでは attention 出力・post-norm の f32 を有効化（`need_f32_norm`）。
   - `dump_full_logits` も `output.weight` 型に応じて dispatch（IQ4_XS 対応）。
6. **`forward_token` (q8_1 経路) の混合経路**: `w_o` / FFN gate+up / FFN down を型別 dispatch。
   `use_fdot2_` は均一モデル限定にゲート。

### 実機結果（修正後）
環境: `STRATA_GLIMMER_GSQ_RCO_MIXED=1`、`STRATA_GLIMMER_EMBD_CPU=1`（BF16 は自動でも可）。

- VRAM: weights 9465.2 MiB + kv 130.6 + df2 1824.5、free 4546/16368 MiB。
- 出力は正常・一貫（例: `The function should take two vectors as input and return the dot product as a float...`）。
- **性能は未最適化**:
  - prefill 19 tok: **~810 ms (23.4 tok/s)**
  - 32 tok free-run（WMMA_PREFILL=0）: **15.8 tok/s (63 ms/tok)**
  - 32 tok with DFlash: rounds=31 / avg_accept=1.00 / **verify=722 ms/r, draft=7.5 ms/r, 1.37 tok/s**
- 原因: 混合 10 型（約 250 テンソル）の GEMM が「1 token = 1 grid.y」のスカラー dequant で、
  M=16 verify のたびに重みを 16 回読み直す。uniform の verify 49 ms/r に対し約 15 倍遅い。
- 次の最適化候補: 重み共有 M-batched WMMA/DP4A カーネル（10 型）、既存
  `glimmer_mckp_q3k_iq3s_gfx1101.hip` の Q3_K/IQ3_S WMMA 再利用、repack/融合の拡張。
  品質 KLD / Needle 3/3 は未実施。

## 3. 変更ファイル
- `engine/src/glimmer/glimmer_e2e_runner.cpp`
- `engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp`
- `tests/test_speed_quality_s11p58.cpp`
- 直前 commit `521403b96` の 5 ファイル（ビルド修正 + qknorm ガード）

## 4. M-Batched Mixed WMMA 最適化（2026-12-22 同日・GSQ-RCO E2E 高速化）

対象: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` + DFlash-2 `INT4-Q4_K` drafter、
`STRATA_GLIMMER_GSQ_RCO_MIXED=1`（既定 OFF の opt-in）、`STRATA_GLIMMER_EMBD_CPU=1`、`--ctx 4096 --temp 0`。

### 実装
- `glimmer_gsq_rco_mixed_gfx1101.hpp` に 10 型（Q2_0/Q2_K/Q3_K/IQ2_XXS/IQ2_XS/IQ2_S/IQ1_S/IQ1_M/IQ4_XS/IQ3_S）の
  FP16 WMMA batched GEMM カーネル `/ f16 launcher` を追加し、`dispatch_proj_batched_by_qtype` から
  `STRATA_GLIMMER_GSQ_NO_WMMA` で A/B 可能な形で呼び出し。
- レイアウトを均一 IQ3_XXS WMMA と同じ `lane16/is_hi` 方式 + `shfl_xor16` に変更し、重複デコードを半減。
- 共有メモリ LUT を導入（IQ3_S は事前 half2 変換 `uint2`、IQ2/IQ1 系は raw テーブル）、
  全型 decode16 を u16/u32 ワイドロード + ハードウェア fp16 変換へ変更。
- IQ4_XS は共有 half 16-entry LUT + half2 ベクトル化。
- `MTILE=1`（verify / LM-head `M<=16`）で X 断片を 16x264 の共有メモリへ 1 回ステージし、
  4 warps 共有でグローバル A 再読込（従来 8 重）を廃止。`M=19` prefill（`MTILE=2`）は direct-A のまま。
- 大型 LUT 型（IQ2_S/IQ1_S/IQ1_M）は `WARPS=8` ブロックで共有メモリ当たりの occupancy を改善。
- 10 型すべて実モデル重みで CPU FP32 参照照合 PASS（WMMA: M=2/16/19/40/65 の 50/50、`max_err 9.1e-6..3.5e-4`, `cos >= 0.99999978`。
  scalar GPU 混合 GEMM も `max_err <= 1.6e-7`, `cos = 1.00000000` で CPU 参照と一致）。M=65 は `grid.y=2`（MTILE=4）も検証。
- 実モデル全体の greedy 出力は scalar f32 混合経路と token 5 付近で分岐する（WMMA 経路は活性化 X を FP16 化するため、
  FP16 WMMA を使う均一 IQ3_XXS カーネルと同種の数値差。単一 GEMM の忠実度は上記の通り）。出力文は正常・一貫。
- 既存バグ修正（DFlash-2 prefill tap commit）: `df2_.d_g_f32/d_g_f16`（64×H）と `d_k/d_v`（64×1024）が
  prefill チャンク >64 トークンであふれ、M>64 の長文プロンプトがハング/出力破損していた（均一モデルでも再現）。
  512 行分（約 +25 MiB）へ拡張し、86 tok と 653 tok のデフォルトチャンク実行が両モデルで正常終了。
  長文 prefill（デフォルトチャンク）: GSQ-RCO 319 tok 838 ms (381 tok/s), 653 tok 1895 ms (345 tok/s), 521 tok 1533 ms (340 tok/s)。
  均一 IQ3_XXS: 319 tok 570 ms (560 tok/s), 653 tok 1285 ms (508 tok/s), 521 tok 971 ms (536 tok/s)。
- Needle 簡易確認（`tools/rx7800xt_glimmer_i8_quality_gate.py` の 3 プロンプトを raw prompt / `--max-tokens 24` / `--ctx 4096`）:
  GSQ-RCO-WMMA **2/3 PASS**（early/middle 成功、late は反復文になる）、均一 IQ3_XXS **1/3 PASS**（early のみ）。
  公式の Needle 3/3 ゲートは未達（チャットテンプレート/トークン長/公式スイートでの再評価が必要）。
  KLD は FP16 WMMA を基準にした比較が必要（scalar f32 経路は FP16 活性化差で基準にならない）。

### 実測（RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS + ROCm 10.2, `/proc/swaps` empty）
| 条件 | Prefill 19 tok | verify ms/r | draft ms/r | round ms/r | avg_accept | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| GSQ-RCO 最適化前 (scalar) | 810 ms (23.4 tok/s) | 722.0 | 7.5 | — | 1.00 | 1.37 (32 tok) |
| GSQ-RCO 64 tok (本最適化) | **96.1 ms (197.7 tok/s)** | **57.24** | 7.25 | 64.50 | 3.94 | **61.05** |
| GSQ-RCO 128 tok (本最適化) | **96.6 ms (196.6 tok/s)** | **58.12** | 7.37 | 65.50 | 5.77 | **88.14** |
| 均一 IQ3_XXS 64 tok (同一条件) | 74.5 ms (255.2 tok/s) | 48.81 | 6.83 | 55.64 | 3.32 | 59.59 |
| 均一 IQ3_XXS 128 tok (同一条件) | 73.2 ms (259.5 tok/s) | 49.24 | 6.90 | 56.14 | 5.08 | 90.49 |

- GSQ-RCO verify は 722 → 57 ms/r（約 12.6 倍）、decode は 1.37 → 61.05 tok/s（64 tok, 約 45 倍）。
- 128 tok では均一 IQ3_XXS 比 88.14 vs 90.49 tok/s（-2.6%）。verify は 58.12 vs 49.24 ms/r と未達だが、
  avg_accept 5.77 vs 5.08・rounds 22 vs 25 で decode はほぼ同等まで到達。出力内容はモデル量子化差あり（品質ゲート未実施）。
- 型別 verify 内訳（WMMA 化後, M<=16）: IQ3_S 10.54 ms, IQ2_S 8.71, IQ4_XS 5.65,
  Q3_K 4.23, Q2_K 2.99, IQ2_XS 2.79, IQ2_XXS 1.93, IQ1_M 1.50, IQ1_S 1.34, Q2_0 1.03 ms。
  IQ3_S は 2.396 GB / 10.54 ms = 227 GB/s で均一 IQ3_XXS REPACK16 カーネル（約 226 GB/s）に並ぶ。
- prefill は 810 → 96 ms (8.4x)。`MTILE=2` の X ステージング未適用のため、均一 73 ms との差が残る。

### 棄却・巻き戻し（再試行しない）
- IQ2 系グリッドの共有 half2 事前変換 + 4KB 符号マスク表: verify 57.06 → 60.38 ms/r に悪化（共有メモリ増で occupancy 低下）。
- IQ3_S LUT 4 コピー化: 70.3 → 70.7 ms/r（横ばい/僅差悪化）。
- 共有メモリダミー増による occupancy 制限: 70.3 → 72.0 ms/r。
- 共有 LUT 入替前の wide load みの効果は小幅（Q3_K 5.94→5.31 ms 等）。

### ゲート
- 10 型 CPU 参照 WMMA selftest (`STRATA_GLIMMER_GSQ_WMMA_TEST=1`): **10/10 PASS**。
- 均一 IQ3_XXS `--verify-gpu-cpu`: **8/8 PASS**（`cosine 0.99999993..1.00000000`）。
- `strata-glimmer --self-test`: **20/20 PASS**。
- `glimmer_test_suite`: **130/130 PASS**。
- `tools/ci_hardware_free_all.py --quick`: **12 PASS / 0 FAIL / 2 SKIPPED**。
- `/proc/swaps`: empty（0-SSD）。
- GSQ-RCO のフル KLD / Needle 3/3 品質ゲートは未実施。混合パスは opt-in default-OFF 継続。

### 次の一手
1. GSQ-RCO vs 均一 IQ3_XXS の KLD / Needle 3/3 品質ゲートを実行し、品質差を定量化。
2. verify 残差 8-9 ms/r（均一比）: IQ2_S/IQ2_XS/IQ2_XXS/IQ1_* の decode を削減
   （例: 共有メモリ使用量を増やさないレジスタ/パック LUT、8-warp 適応選択、重みステージング）。
3. `MTILE=2` prefill の X ステージング / f16 WMMA 最適化で prefill 96 → <75 ms。
4. 混合モデル経路の HIP Graph 有効化可否を検証（安全性・決定性確認後）。

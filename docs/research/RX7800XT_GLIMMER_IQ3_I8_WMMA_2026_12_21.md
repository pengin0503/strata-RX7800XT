# RX 7800 XT (`gfx1101`) Muse Glimmer 1.5-30B IQ3_XXS / DFlash-2 最適化記録（2026-12-21）

対象: Ubuntu 24.04.5 LTS / ROCm 10.2 (`gfx1101`, RX 7800 XT 16 GiB) / Muse Glimmer 1.5-30B IQ3_XXS + DFlash-2 INT4 Q4_K。
固定プロンプト: `Write a C++20 function that computes the dot product of two std::vector<float>.` / `--ctx 4096 --temp 0`。
OS swap は無効化済み（`/proc/swaps` 空、全実行で `SWAP = (0, 0)`）。

## 1. 結果サマリ

| 項目 | 結果 |
|---|---|
| HEAD ビルド修正 | `strata-glimmer` / `glimmer_test_suite` がビルド可能に（詳細は §2） |
| 発見・修正した正しさバグ | `warp_sum32` / `wave32_sum` / `wave32_max` の DPP 縮約が全レーンへブロードキャストされず、レーンごとに suffix sum / 0 になっていた。`__shfl(v, 0, 32)` を追加して修正（§3） |
| `--verify-gpu-cpu` | 修正前 1/8 PASS → **8/8 PASS**（`cosine = 0.99999993–1.00000000`） |
| テスト | `strata-glimmer --self-test` **20/20 PASS** / `glimmer_test_suite` **130/130 PASS** / `ci_hardware_free_all.py --quick` **12 PASS, 0 FAIL, 2 SKIPPED** |
| FP16 IQ3 WMMA A-swap | 3 カーネル（single / pair / fused_gu）で lane 依存 K オフセット方式に変更。トークン ID 完全一致、verify 約 0.7–0.9 ms/r 改善 |
| 検証: 64 tok decode | default **verify 50.59 ms/r**, draft 7.64, round 58.23, accept 3.32, **56.94 tok/s** |
| 検証: 64 tok (i8 opt-in) | **verify 45.72 ms/r (-9.6%)**, draft 7.65, round 53.37, accept 3.00, 56.24 tok/s（accept 変動あり） |
| 検証: 128 tok decode | default **verify 51.17 ms/r**, draft 7.73, round 58.90, accept 5.08, **86.24 tok/s** |
| 検証: 128 tok (i8 opt-in) | **verify 46.14 ms/r (-9.8%)**, draft 7.69, round 53.83, accept 5.08, **94.38 tok/s (+9.4%)** |
| i8 品質プロキシ | FP16 prefill 共通・verify 16 行 logits 比較（4 prompt, V=202048）: **KL mean 0.000305, median 0.000260, p95 0.000986, max 0.001739, argmax 64/64 一致** |
| 既定値 | i8 は **opt-in (`STRATA_GLIMMER_IQ3_I8_WMMA=1`) のまま**。全長 KLD / Needle ゲート未実施のため既定 ON にはしない |

## 2. ビルド修正（HEAD がビルドできなかった箇所）

- `engine/src/kernels/hip/rdna3_gfx1101_common.hpp`: 数学/asm ヘルパへ host+device (`STRATA_RDNA3_HD`) を付与。
- wave-header の device inline マクロを host+device 対応にし、`glimmer_lmhead_w3_gfx1101.hpp` の Q4_K WMMA ヘルパ欠落を追加。
- `glimmer_global_q8_w3_gfx1101.hpp` の `std::isfinite`、64-bit mask の `__shfl_xor_sync`、`__launch_bounds__` / `multilora_w4`、`w9_gpu_direct_taps` の host/device を修正。
- `glimmer_dflash2_gfx1101.hip` の重複カーネル/壊れた `df2_draft_fused::*` ラッパを整理し、ヘッダ重複シンボルを `static __global__` 化。
- `glimmer_rdna3_asm_df2_draft_w6_gfx1101.hpp` の不正な生 `v_dual_*` asm を構造化 mul/FMA に置換。
- `glimmer_e2e_runner.cpp` の `destroy_target_graphs()` 欠落と `launch_df2_conv_s1_res_rmsnorm_f16` を修正。
- `test_glimmer_suite.cpp` の古い hook テストを `DFlash2Config::kTargetLayerIds` に更新（130/130 PASS）。
- ZE tree の `qknorm_rope_tree_batched_kernel` を 64-thread の線形等価実装へ修正（tree greedy トークン一致）。

## 3. 重要バグ修正: Wave32 DPP 縮約の非ブロードキャスト

`glimmer_dflash2_gfx1101.hip` の `warp_sum32` と `glimmer_e2e_gfx1101.hip` の `wave32_sum` / `wave32_max` は、
`v_permlanex16` + `update_dpp(0x108/0x104/0x102/0x101)` を「全レーン縮約」として使っていたが、
実機では **16-lane グループ内の suffix scan** になり、full sum は lane 0 / 16 のみ、他レーンは部分和または 0 だった。

検証用マイクロカーネル（lane+1 入力）:

- 入力総和 `528`: レーン別結果 `528 510 490 ... 48`（16 レーンで反復）
- 0..7 のみ非ゼロ入力（総和 `36`）: `36 35 33 30 26 21 15 8 0 0 ...`

影響:

- `rmsnorm_kernel` でレーンごとに異なる `inv_rms` が使われ、`rmsnorm_blk0` が `max_abs_err=660.9, cosine=0.8436` で失敗。
- 実際の batched attention (`gqa_attn_causal_gated_batched_kernel` 等) でも各レーンが誤った attention score を使用し、モデル出力が劣化していた（修正前: "should take two parameters ... return the dot product ..." の反復、修正後: "should take two const references ... Use std::inner_product ... handle the case where sizes differ" と明確に改善）。
- 修正: 既存 DPP scan の後に `v = __shfl(v, 0, 32);` を 1 回追加（lane 0 の完全値を全レーンへブロードキャスト）。`wave32_max` も同様に修正。
- 既存の `warp_max32` は `__shfl_xor` 実装で正しかったため変更なし。

修正後のゲート:

```text
[VERIFY] embd_q4k          max_abs_err=0.000e+00  cosine=1.00000000  PASS
[VERIFY] rmsnorm_blk0      max_abs_err=0.000e+00  cosine=1.00000000  PASS
[VERIFY] gemv_iq3xxs_q64   max_abs_err=1.192e-07  cosine=1.00000000  PASS
[VERIFY] gemv_q8_0_k256    max_abs_err=4.768e-07  cosine=1.00000000  PASS
[VERIFY] lmhead_q4k_r64    max_abs_err=9.537e-07  cosine=1.00000000  PASS
[VERIFY] wmma_iq3xxs_wq_m1 max_abs_err=5.274e-04  cosine=0.99999999  PASS
[VERIFY] wmma_q8_0_wk_m1   max_abs_err=4.830e-04  cosine=0.99999999  PASS
[VERIFY] wmma_q4k_lm_m1    max_abs_err=4.225e-03  cosine=0.99999993  PASS
```

## 4. FP16 IQ3_XXS WMMA A-swap（厳密系の改善）

`gemm_wmma_iq3xxs_kernel` / `pair` / `fused_gu_silu`（`M<=16`, `REPACK16`）で、
`is_hi` に応じた `b0/b1` の選択（`v_cndmask` 連発）を廃止し、A フラグメントの K オフセットを
`is_hi ? 16 : 0` / `is_hi ? 0 : 16` と入れ替える方式に変更。
B フラグメントは `b_own` と `b_oth = shfl_xor16(b_own)` を直接使用。

- 3-run 固定プロンプトでトークン ID 完全一致。
- verify は約 `50.96–51.26 → 50.30–50.36 ms/r`（warp_sum 修正前の比較）。
- warp_sum 修正後の最終 default は 64 tok `verify 50.59 ms/r`、128 tok `verify 51.17 ms/r`。

## 5. IQ3_XXS int8-WMMA 実験パス（opt-in）

`STRATA_GLIMMER_IQ3_I8_WMMA=1`（既定 OFF）。

実装:

- `glimmer_quantize_f16_to_i8_packed_kernel`: 32-K ブロックごとに per-block symmetric int8 (`amax/127`) へ量子化し、
  Q8 活性と scale を出力。
- `glimmer_wmma_iq3xxs_i8_fused_gu_silu_kernel`: gate/up の IQ3_XXS を 4096-entry signed-grid LUT（`init_iq3_signed_grid_kernel` で 16 KiB を生成）から int8 4 個パックへ復号し、
  `v_wmma_i32_16x16x16_iu8` で 2×WMMA + int32→float + scale FMA。
- `glimmer_wmma_iq3xxs_i8_pair_kernel` / `glimmer_wmma_iq3xxs_i8_kernel`: q/gate pair、w_o、ffn_down。
- single カーネルは 2 つの K ブロック（`s_X[2]`, `s_dx[2]`, 2 accumulator）を 1 反復で処理する内部 split-2 構成。
- 適用条件は verify のみ: `M <= 16 && repacked16_ && (logits_all || !compute_last_logit)`。
  短い prompt の prefill (`M<=16`, `compute_last_logit=true`) は FP16 経路を維持し、品質比較の前提を揃える。

実測（warp_sum 修正後・pair は元のベースラインへ戻した最終構成）:

| 条件 | default verify | i8 verify | 変化 | default tok/s | i8 tok/s |
|---|---:|---:|---:|---:|---:|
| 64 tok decode (3-run med) | 50.59 ms/r | 45.72 ms/r | -9.6% | 56.94 | 56.24 |
| 128 tok decode (3-run med) | 51.17 ms/r | 46.14 ms/r | -9.8% | 86.24 | 94.38 (+9.4%) |

64 tok の i8 は draft acceptance が 3.32→3.00 に変動し tok/s は同等だった。128 tok では acceptance 5.08 が同一で +9.4%。

### 5.1 カーネル別内訳（rocprofv3 trace、7 verify rounds、warp_sum 修正前の参考値）

| Kernel | n | avg/call | 1 round 換算 (×52 layer) |
|---|---:|---:|---:|
| `..._i8_fused_gu_silu_kernel` (I=19968, K=6656) | 364 | 299.4 us | 15.57 ms/r |
| `..._i8_kernel` single (w_o + ffn_down) | 728 | 127.6 us (split2) / 141.1 us (baseline) | 13.27 / 14.68 ms/r |
| `..._i8_pair_kernel` (Q=4096, K=6656, 2 matrices) | 364 | 98.8 us (baseline) / 110.4 us (split2) | 5.14 / 5.74 ms/r |
| `glimmer_quantize_f16_to_i8_packed_kernel` | 1456 | ~2.8 us | ~0.58 ms/r |

### 5.2 品質プロキシ（簡易 KLD）

固定 4 プロンプト（code / ja / math / longja）で、prompt 長 >16 tokens のため prefill は両モードとも FP16 経路。
`STRATA_GLIMMER_LMHEAD_SPLIT=0` + 一時 logits dump で、最初の verify batch（16 rows × V=202048）の full logits を取得し、
softmax 分布の KL(FP16 || i8) を算出:

| Prompt | KL mean | KL max | TV mean | argmax 一致 |
|---|---:|---:|---:|---:|
| code | 0.000484 | 0.001739 | 0.010587 | 16/16 |
| ja | 0.000323 | 0.001372 | 0.008023 | 16/16 |
| math | 0.000093 | 0.000489 | 0.003310 | 16/16 |
| longja | 0.000320 | 0.000991 | 0.008412 | 16/16 |
| **合計 (64 rows)** | **0.000305** | **0.001739** | — | **64/64** |

p95 = 0.000986, median = 0.000260。全長シーケンス KLD や Needle 3/3 の完全ゲートではないため、
i8 は opt-in のまま。既定 ON にする場合は別途 full KLD / Needle 検証が必要。

## 6. 失敗・却下した試行（再試行禁止の記録）

| 試行 | 結果 | 理由 |
|---|---|---|
| `STRATA_GLIMMER_IQ3_DIRECT_A=1` | verify 58.45 ms/r（悪化） | 非コアレス global A ロード |
| `STRATA_GLIMMER_DF2_DRAFT_FUSE=1` | draft 9.26 vs 7.66 ms/r（悪化） | draft overhead 増 |
| `STRATA_GLIMMER_M16_SUDOT4=1` | 遅い | v_dot4 計算律速（既知） |
| `STRATA_GLIMMER_VERIFY_W2=1` | acceptance 2.42 vs 2.86（悪化） | 検証経路の品質低下 |
| `DF2_LMHEAD_FUSED`, `LMHEAD_BN=32`, `DRAFT_W4`, `DF2_INT4_G16`, `GLOBAL_Q8_W3` | 中立/悪化 | 既存記録通り |
| `STRATA_GLIMMER_DF2_SELECTOR=0` | acceptance 2.86→2.42 | selector 必要 |
| IQ3 dequant 各案（full-grid magic, table copies, SoA 32-bit, global table, mask multiply, unroll 1/2/4） | 53.2–56.3 ms/r | FP16 dequant 本体より遅い |
| i8 4096-LUT → global `iq3_i8_load_a_global` (row-major) | verify 53.4 ms/r | A ロードが 16 行で完全非コアレス |
| i8 packed global A (`[kb][ib][kh][row][16B]`) | verify 62.2 ms/r | L2 トラフィック 4 倍（s_X 共有の 4×） |
| i8 256-entry unsigned LUT + SWAR sign ALU | verify 48.7 ms/r | 符号 ALU 増、bank conflict 改善せず |
| split2 full unroll `#pragma unroll 4` | verify 57.2 ms/r | LDS 待ち隠蔽の ILP 消失 |
| split2 pair kernel | pair 98.8→110.4 us（-12%） | 1-block occupancy 化で悪化、revert 済み |
| split2 single kernel | 141.1→127.6 us（-9.6%） | **採用**（VGPR 241 で 1-block occupancy だが barrier 半減・ILP 増で正味改善） |
| 一時 logits dump | 品質評価専用 | commit 前に撤去済み |

その他、i8 `__launch_bounds__(128,2)` は VGPR 241 のままで occupancy 改善せず。single の VGPR 削減（<=224 目標）と 2-block occupancy 回復は次の候補。

## 7. 再現コマンド

```bash
bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer
./build-glimmer-ninja/strata-glimmer --self-test
cmake --build build-glimmer-ninja --target glimmer_test_suite -j$(nproc)
./build-glimmer-ninja/glimmer_test_suite
python3 tools/ci_hardware_free_all.py --quick

MODEL=/home/pengin0503/muse-glimmer-1.5/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf
DFLASH=/home/pengin0503/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
PROMPT='Write a C++20 function that computes the dot product of two std::vector<float>.'

# --verify-gpu-cpu は in-place repack 前の非 repack カーネルを検証するため DFlash を付けずに実行
./build-glimmer-ninja/strata-glimmer --run-gpu --verify-gpu-cpu --model "$MODEL"

# default vs i8 (verify <=16 tokens かつ repack16 時のみ i8)
./build-glimmer-ninja/strata-glimmer --run-gpu --model "$MODEL" --dflash-model "$DFLASH" \
  --ctx 4096 --max-tokens 128 --temp 0 --prompt "$PROMPT"
STRATA_GLIMMER_IQ3_I8_WMMA=1 ./build-glimmer-ninja/strata-glimmer --run-gpu \
  --model "$MODEL" --dflash-model "$DFLASH" --ctx 4096 --max-tokens 128 --temp 0 --prompt "$PROMPT"
```

## 8. 変更ファイル

- `engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip`: ビルド修正、ZE tree qknorm、FP16 A-swap、i8 カーネル群、`warp_sum32` ブロードキャスト修正。
- `engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hpp`: i8 API 宣言。
- `engine/src/glimmer/glimmer_e2e_runner.cpp`: i8 スクラッチ/適用、verify gate、ビルド修正。
- `engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip`: `wave32_sum` / `wave32_max` ブロードキャスト修正。
- その他 `engine/src/glimmer/hip/*.hpp`, `engine/src/kernels/hip/rdna3_gfx1101_common.hpp`, `engine/src/glimmer/tests/test_glimmer_suite.cpp`: HEAD ビルド修正。

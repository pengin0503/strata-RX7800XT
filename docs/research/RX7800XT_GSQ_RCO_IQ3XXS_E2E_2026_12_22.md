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

# Phase 18 最適化計画書 — Meta Muse Glimmer 1.5 30B on AMD Radeon RX 7800 XT (`gfx1101`) + Zen 5

- **対象リポジトリ / ブランチ**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, base `b6f68b1`)
- **前提ベースライン (Phase 17 / `v17.patch.gz`)**:
  - 変更規模: 166ファイル、+84,403行（667 KB）
  - Lean 4.37.1 形式証明: **35/35** モジュール（`sorry` 0件）
  - x86-64 GASアセンブリ: **26** `.S` ファイル（64+ 実測ベンチマーク済みカーネル）
  - RDNA3 `gfx1101` ネイティブISA: **7** ヘッダー / **38** HIPカーネル（LDS 0 B / 生 `v_dot4_i32_i8` 0件）
  - 検証実績: **115/115** ユニットテスト、**20/20** `--self-test`（Standalone Release / Parent CMake / ASan+UBSan+LSan 全PASS）

## 1. Phase 18 の狙い

Phase 17 で Muse Glimmer 1.5 30B の **39層 SWA-4096（QK-Norm + RoPE + Gated Attention + リングバッファ）** を徹底的に融合・高速化した。
Phase 18 では、残る **2大ボトルネック** を 10並列体制で一気に潰す。

1. **Global NoPE 13層（長文コンテキスト 131K–512K）のデコード帯域とCU稼働率**:
   - GQA 16:1（`num_q_heads=32`, `num_kv_heads=2`）では、単一トークンデコード（`M=1`）でそのまま並列化すると 2 KVヘッド / 32 Qヘッドしか走らず、RX 7800 XT の **60 CU** を埋めきれない。
   - **Split-K FlashDecoding** と **TurboQuant 3-bit / 4-bit KV** のオンザフライ展開を融合し、全60 CUの稼働率を100%へ引き上げる。
2. **DFlash-2 投機検証ツリー（`M=16`）のバッチアテンション＆LM-Head / MCKP重点層**:
   - 投機検証の `M=16` ドラフトノードを1回のGQA-16:1ツリーアテンションで同時検証し、K/V読み込みを最大 `16x`（GQA）× `16x`（ツリー共有）償却する。
   - 併せて、MCKP量子化配分で多用される **Q3_K / Q6_K（特に202,048語彙のLM-Head）** の **4行同時AVX-512 GEMV** を追加し、ホスト側検証・フォールバック・ハイブリッド実行をさらに底上げする。

## 2. ロック済み制約（Phase 18 でも厳守）

1. `engine/include/strata/` への変更は **0行**（読み取り専用で再利用のみ）。
2. RTX 3060（`sm_86`）コードの削除・変更は **禁止**。変更範囲は `engine/CMakeLists.txt` と `engine/src/glimmer/` のみに限定。
3. RDNA3 HIPヘッダー / カーネル内に **生 `v_dot4_i32_i8` インラインアセンブリを含めない**。
4. GitHubへ直接pushせず、累積gzipパッチ `muse_glimmer_1_5_30b_rx7800xt_v18.patch.gz` として納品する。

## 3. 10並列サブエージェント割り当て

| # | ロール | 主な成果物 | 技術内容・ターゲット |
| --- | --- | --- | --- |
| 1 | Lean Proof Architect P18 Global Split-K | `lean/GlimmerPhase18GlobalSplitK.lean` | Split-K オンラインSoftmax LSE結合律、13層 Global NoPE の TurboQuant-3bit（131K=338 MiB / 256K=676 MiB / 512K=1352 MiB）VRAM安全境界、CU分割の無欠損・無重複性 |
| 2 | Lean Proof Architect P18 DFlash-2 Tree | `lean/GlimmerPhase18Dflash2TreeGqa.lean` | DFlash-2 `M=16` ツリーアテンションの16×16ビットマスク因果性・祖先推移律、GQA-16:1共有KV帯域削減、4行Q3_K/Q6_K GEMVのint32非オーバーフロー |
| 3 | Lean Proof Architect P18 RDNA3 ISA | `lean/GlimmerPhase18Rdna3Isa.lean` | RX 7800 XT 60 CU × Wave32 での Split-K 並列波数、MALL 64 MiB 常駐境界、LDS 0 B 不変条件、PagedAttention ページオフセット境界 |
| 4 | x86-64 AVX-512 Engineer: Global NoPE Split-K | `asm/glimmer_x86_64_global_nope_splitk_avx512.S` + `.hpp` | `splitk_lse_merge_f32_avx512`（複数Split-KチャンクのオンラインLSE＋出力ベクトル統合）、`turboquant3_kv_dot_d128_avx512`（128次元3-bitパッキングKV高速展開＋Q内積） |
| 5 | x86-64 AVX-512 Engineer: DFlash-2 Tree Attn | `asm/glimmer_x86_64_dflash2_tree_attn_avx512.S` + `.hpp` | `dflash2_tree_mask_scores_f32_avx512`（16×16ツリービットマスク適用＋スケール）、`dflash2_verify_greedy_accept_avx512`（16ノード一括ドラフトvsターゲット照合） |
| 6 | x86-64 AVX-512 Engineer: 4-Row Q3_K / Q6_K GEMV | `asm/glimmer_x86_64_q3k_q6k_gemv4_avx512.S` + `.hpp` | `q3k_gemv_4row_avx512`、`q6k_gemv_4row_avx512`（`x_q8_1` 読み込みを4出力行で償却。202,048語彙 Q6_K LM-Head と MCKP層向け） |
| 7 | x86-64 AVX-512 Engineer: Paged KV Gather | `asm/glimmer_x86_64_paged_kv_gather_avx512.S` + `.hpp` | `paged_kv_gather_f16_to_f32_avx512`（ページテーブル経由の非連続ブロックから `d=128` KVを `vcvtph2ps` で連続FP32バッファへ高速ギャザー）、`paged_kv_scatter_f32_to_f16_avx512` |
| 8 | RDNA3 `gfx1101` ISA Engineer P18 | `hip/glimmer_rdna3_p18_splitk_tree_asm_gfx1101.hpp` | Zero-LDS Wave32 DPP Split-K LSE結合プリミティブ（`v_max_f32_dpp` + `v_exp_f32` + `v_add_f32_dpp`）、`v_bfe_u32` TurboQuant-3bit展開、DFlash-2 16-bitツリーマスク判定 + ホスト32レーンシミュレータ |
| 9 | Phase 18 Master ASM Dispatcher | `glimmer_phase18_generic_asm_dispatch.hpp` | Phase 18 全8カーネルの `extern "C"` 宣言、C++20スカラー参照実装、`Phase18GenericKernelRegistry`、`--asm-bench-p18` ハーネス |
| 10 | Phase 18 ROCm 10.2 HIP + CLI Blueprint | `phase18_hip_additions.txt` | **Kernel #39 (`glimmer_rdna3_global_nope_splitk_tq_decode_gfx1101`)**、**Kernel #40 (`glimmer_rdna3_dflash2_tree_gqa16_verify_gfx1101`)**、`glimmer_mckp_quant_dispatch.hpp`（2ルート追加＋`Phase18OptimizationSummary`）、`glimmer_main.cpp`（`--asm-bench-p18`, `--rdna3-global-splitk`, `--rdna3-dflash2-tree`, Self-Test #21） |

## 4. Phase 18 統合・検証ゲート

1. **Stage 0 (Lean 4.37.1)**: 全 **38/38** `.lean` ファイルがエラー・警告・`sorryAx` ゼロで通過。
2. **Stage 1 (Standalone Release)**: `-Wall -Wextra -Wconversion -Werror` でビルド、**122/122** ユニットテスト、**21/21** `--self-test`、`--asm-bench-p18` 全カーネルPASS、`--plan-only --rdna3-global-splitk --rdna3-dflash2-tree` 出力確認。
3. **Stage 2 (Parent CMake)**: `-DSTRATA_BUILD_GLIMMER=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF` で `glimmer_test_suite` / `strata-glimmer` をビルド＆実行。
4. **Stage 3 (ASan + UBSan + LSan)**: メモリリーク・UBゼロで **122/122** テストと **21/21** `--self-test` 通過。
5. **Boundary Audit & パッケージング**:
   - `git diff b6f68b1 -- engine/include/strata/ | wc -l == 0`
   - 生 `v_dot4_i32_i8` 0行
   - `muse_glimmer_1_5_30b_rx7800xt_v18.patch.gz` 生成および `git apply --reverse --check` 終了コード0確認。

## 5. 実機 RX 7800 XT (Ubuntu 24.04 + ROCm 10.2) での確認ステップ（`v17` / `v18` 共通）

Phase 18 に着手する前（または完了後）に、実機環境で以下を実行すると `hipcc` ビルドと実GPUカーネルの動作を実測できる。

```bash
# パッチ適用例 (v17)
gzip -dc muse_glimmer_1_5_30b_rx7800xt_v17.patch.gz | git apply

# ROCm 10.2 (amdrocm10.2-gfx1101) HIPビルド
cmake -S engine -B build_glimmer_rocm102 \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_BUILD_GLIMMER=ON \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101
cmake --build build_glimmer_rocm102 --target glimmer_test_suite strata-glimmer -j$(nproc)

# テスト & ベンチマーク
./build_glimmer_rocm102/src/glimmer/glimmer_test_suite
./build_glimmer_rocm102/src/glimmer/strata-glimmer --self-test
./build_glimmer_rocm102/src/glimmer/strata-glimmer --asm-bench-p17
./build_glimmer_rocm102/src/glimmer/strata-glimmer --bench --bench-prompt 16 --bench-gen 32 --bench-repeat 3
```

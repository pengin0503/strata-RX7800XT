# Session 11 統合サマリ & 実機検証ランブック — Wave `s11p42`〜`s11p59`（RX 7800 XT / `gfx1101`）

<!-- docs-status: historical -->
> **履歴 / Historical reference.** 12月22日時点の単体RX/64 GiB 検証記録。現在の2GPU/32 GB条件に一般化しない。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

- **最終更新**: `2026-12-22`
- **対象リポジトリ / ブランチ**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`、ベース HEAD `c7374cd`)
- **ターゲット環境**: 単体 AMD Radeon RX 7800 XT（`gfx1101`, Wave32, 60 CU / 30 WGP, 16 GiB GDDR6 VRAM, 64 MiB MALL, 64 KB LDS）+ Ryzen 7 9700X + **64 GiB DDR5** + **Ubuntu 24.04.5 LTS + ROCm 10.2**（厳格 0-SSD / swap 0）
- **対象モデル**: Native Strata / Muse Glimmer 1.5-30B（均一 `IQ3_XXS` + DFlash-2 `Q4_K`、および `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` 14種混合精度）

---

## 1. 絶対不変条件（Hard Invariants）

1. **保護ディレクトリの完全無変更**: `engine/include/strata/`・`engine/src/mix/`・`engine/src/split/`・`engine/src/inkling2/` は一切変更しない（`strata-mix` 非使用）。
2. **完全オプトイン（既定 OFF）**: すべての実験的最適化・GSQ-RCO 拡張は既定 OFF。均一 `IQ3_XXS` + `Q4_K` モデルでは 100% ゼロオーバーヘッドの高速パスを維持。
3. **RDNA3 (`gfx1101`) 安全性**: 生の `v_dot4_i32_i8` インラインアセンブリ禁止、ホットパス上のヒープ確保・静的スクラッチポインタ禁止、align-2 安全ロード、`SCR=0 B`。
4. **品質・メモリ安全**: `STRATA_KV_FP8=0`、`STRATA_HC_Q8=0`、`GPU_MAX_HW_QUEUES` 未設定、0-SSD（`pswpin_delta == 0 && pswpout_delta == 0`）、NaN/Inf/`-0.0f` サニタイズ。
5. **形式検証**: すべての追加 Lean 4 モジュールは **Pure Core Lean 4**（`0 imports` / `0 sorry` / `0 admit` / `0 axiom` / `0 warnings`）。

---

## 2. Wave `s11p42`〜`s11p59` 実装タイムライン（18 Wave 累積）

ベースコミット `c7374cd` から積み上げた全 18 Wave の一覧と、各 Wave に対応する Lean 4 形式検証定理数です。

| Wave | 主な実装・最適化テーマ | Lean 4 定理数 |
| --- | --- | ---: |
| `s11p42` | i8-WMMA シングルバッファ LDS 予算（`21,248 B × 3 CTA`）・`gfx1101` 占有率最適化 | 12 |
| `s11p43` | KV split-K=4 分割健全性（`nb32 = 208 = 4 × 52`）・アテンション縮約境界 | 8 |
| `s11p44` | O-proj Q8 vec4 4レーン subgroup 縮約健全性（`gqa16_swa`） | 8 |
| `s11p45` | パディング付きブロック量子化スケーリング・2冪スケール不変条件 | 11 |
| `s11p46` | Glimmer / Prefill / Serve 境界・VRAM バジェットおよびスケジューラ不変条件 | 26 |
| `s11p47` | v0.2.37 移植不変条件（Prefix Radix Cache / Paged Attention / Adaptive Tree 等） | 49 |
| `s11p48` | `IQ3_XXS` / `Q4_K` K-phase スタッガリング全単射（銀行競合・メモリアクセス分散） | 16 |
| `s11p49` | 部分ロード安全性・インデックス境界・数値安定性ガード強化 | 19 |
| `s11p50` | `terminal/serve/` 堅牢化（OOMD pacer / VRAM ledger / SSE / 構造化出力） | 20 |
| `s11p51` | RedStrata#1 Linux TTM ストール排除・`gfx1101` hipBLASLt 形状/アライメント調整 | 18 |
| `s11p52` | サンプラー全語彙ルーティング（`top_k <= 0`）・Logit Bias / Grammar Mask 安全性 | 20 |
| `s11p53` | Glimmer HIP / Prefill / DFlash-2 ドラフタ境界とコストモデル強化 | 20 |
| `s11p54` | 速度・品質 20 不変条件（KV ページコンパクタ / Quest ページプルーナー / 適応幅） | 20 |
| `s11p55` | Prefill / Glimmer HIP / Serve 横断 P0・P1 不変条件の網羅修正 | 20 |
| `s11p56` | Glimmer HIP カーネル・E2E ランナー・制御層の最終ハードニング | 20 |
| `s11p57` | GSQ-RCO 14種混合精度 GGUF スキーマ・MCKP 量子化ディスパッチ基盤 | 20 |
| `s11p58` | GPU Wave32 GSQ-RCO 混合精度 GEMV 8種・量子化 LM-Head 融合 Softcap+Argmax・Tile16 制御 | 20 |
| `s11p59` | **E2E ランタイム完全配線**: CPU常駐 `token_embd` 6形式、M-Batched Wave32 GSQ-RCO GEMM、C++/HIP ABIブリッジ、非`Q8_0` K/V & 非融合Q/Gate フォールバック、HIP Graph 安全ガード、プリフライト推奨環境変数 | 20 |

> **Lean 4 累計**: `proofs/lean/*.lean` 全 **48 ファイル**（`48/48 PASS`、全ファイル合計 `theorem`/`lemma` **973 件**、`sorry=0`）。

---

## 3. Wave `s11p57`〜`s11p59` GSQ-RCO 14種混合精度 E2E アーキテクチャ

`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` を単体 RX 7800 XT (16 GiB VRAM) + 64 GiB DDR5 上で安全・高速に実行するためのエンドツーエンド構成です。

### 3.1 コンポーネント構成
1. **CPU常駐 `token_embd` ルックアップ (`engine/src/glimmer/glimmer_cpu_embd_lookup.hpp`)**
   - 純 C++20・ゼロアロケーションのホスト側行/バッチ逆量子化（`HostEmbdTable`, `lookup_embd_row`, `lookup_embd_batch`, `validate_table`, `checked_row_bytes`）。
   - 対応 6 形式: `F32` (0), `F16` (1), `Q4_K` (12), `Q6_K` (14), `IQ4_XS` (23), `BF16` (30)。
   - 厳格な `[0, vocab_size)` 境界チェック、乗算オーバーフロー検査、NaN/Inf/`-0.0f` サニタイズを実装。
   - H2D 転送量: 1 トークンあたり `26,624 B`（M=16 バッチ時 `425,984 B`）を証明済み。
2. **M-Batched Wave32 GSQ-RCO GEMM (`engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp`)**
   - 全 8 種の GSQ-RCO Wave32 カーネルを `__device__ __forceinline__` 実装へ整理し、1D GEMV と 2D グリッド `(ceil(N/4), M_chunk)` の Batched GEMM (`launch_gsq_rco_gemm_wave32`) を両立。
   - `GGML_COMMON_IMPL_HIP` マクロ分離により、ホスト C++20 コンパイルと HIP デバイスコンパイル間の ODR 衝突を完全に排除。
   - 全 14 型の完全分割 (`2 + 8 + 4 = 14`) を Lean 4 で検証済み。
3. **C++/HIP ABI ブリッジ (`engine/src/glimmer/hip/glimmer_dflash2_gfx1101.{hpp,hip}`)**
   - 非インラインの ABI ラッパ（`launch_gsq_rco_gemv_wave32`, `launch_gsq_rco_gemm_wave32`, `launch_lmhead_quant_fused_softcap_argmax_w3`）を提供。
4. **E2E ランナー配線 & 安全ガード (`engine/src/glimmer/glimmer_e2e_runner.cpp`)**
   - `upload_cpu_embd_row` / `dispatch_gemv_mixed_f32` / `dispatch_proj_batched_by_qtype` / `try_lmhead_quant_argmax_single` / `try_lmhead_quant_argmax_batched` をデコード・バッチ両経路に接続。
   - `!lw.can_fuse_kv()`（非 `Q8_0` K/V）および `!lw.can_fuse_qg()`（非融合 Q/Gate）の安全フォールバックを配線。
   - **HIP Graph 安全ガード**: `use_hip_graph_ = graph_env_on && !embd_cpu_resident_ && is_uniform_iq3xxs_q4k_;` により、CPU常駐埋め込みまたは非均一混合精度モデルでの不正グラフキャプチャを自動抑止。
5. **プリフライト推奨環境変数 (`terminal/strata_control/gguf_preflight.py`, `terminal/serve/server.py`)**
   - `GSQ_RCO_OPT_IN_FLAGS` および `recommend_gsq_rco_runtime_env(..., opt_in=False)` を追加。
   - `server.py` の `child_env()` では `cfg.get("gsq_rco_opt_in") is True` のときのみ伝播（既定 OFF）。

---

## 4. サンドボックス検証結果（Wave `s11p59` 時点）

| 検証項目 | 結果 | 備考 |
| --- | --- | --- |
| Lean 4 全ファイル検証 (`proofs/lean/*.lean`) | **48/48 PASS** | 0 `sorry` / 0 `admit` / 0 `axiom` / 0 warnings |
| C++20 `-Wall -Wextra -Wconversion -Werror` (ASan+UBSan) | **11/11 PASS** | `test_speed_quality_s11p50`〜`s11p59` + `test_glimmer_lmhead_w3` |
| Python ユニットテスト + 配線監査レジストリ | **40 tests OK** | `test_s11p57/58/59_optimizations.py` + `wiring_audit_registry` (1 skipped) |
| 品質ゲート (`tools/rx7800xt_glimmer_i8_quality_gate.py`) | **PASS** | `--self-test` & `--dry-run --profile s11p59` |
| Hardware-Free CI (`tools/ci_hardware_free_all.py --quick`) | **12 PASS / 0 FAIL** | 2 SKIPPED (GPU 実機専用項目) |
| 保護ディレクトリ差分監査 | **0 件（完全無変更）** | `engine/include/strata`, `mix`, `split`, `inkling2` |

> **実機計測ステータス**: 上記はすべて CPU/静的/形式検証による結果です。RX 7800 XT 実機での `hipcc` ビルド、`llvm-readelf` (`SCR=0 B`)、`llvm-objdump` 逆アセンブル監査、およびライブ `tok/s`・全長 KLD・Needle 計測は **UNMEASURED**（次節のコマンドで実機実行）。

---

## 5. RX 7800 XT（Ubuntu 24.04.5 LTS + ROCm 10.2）実機適用・検証コマンド

### 5.1 パッチ適用（ベース `c7374cd` から）
```bash
git checkout rx7800xt-opt
git status -s  # クリーン状態を確認
gzip -dc strata_rx7800xt_s11p59_glimmer_opt_docs_from_c7374cd.patch.gz | git apply --check
gzip -dc strata_rx7800xt_s11p59_glimmer_opt_docs_from_c7374cd.patch.gz | git apply
```

### 5.2 環境変数の安全初期化
```bash
unset GPU_MAX_HW_QUEUES
export STRATA_KV_FP8=0
export STRATA_HC_Q8=0
```

### 5.3 Hardware-Free CI & 品質ゲート確認
```bash
python3 tools/ci_hardware_free_all.py --quick
python3 tools/rx7800xt_glimmer_i8_quality_gate.py --self-test
python3 tools/rx7800xt_glimmer_i8_quality_gate.py --dry-run --profile s11p59
```

### 5.4 `strata-glimmer` 実機ビルド・セルフテスト・GPU/CPU一致検証
```bash
# 例: ROCm 10.2 (gfx1101) Ninja ビルド後
./build-glimmer-ninja/strata-glimmer --self-test
./build-glimmer-ninja/strata-glimmer --verify-gpu-cpu --model /path/to/glimmer.gguf
```

### 5.5 ELF スクラッチ & RDNA3 ISA 静的監査
```bash
# 全カーネルで private_segment_fixed_size == 0 を確認
llvm-readelf --notes ./build-glimmer-ninja/strata-glimmer | grep -i private_segment_fixed_size

# 禁止命令 v_dot4_i32_i8 が 0 件であることを確認
llvm-objdump -d ./build-glimmer-ninja/strata-glimmer | grep -c "v_dot4_i32_i8"
```

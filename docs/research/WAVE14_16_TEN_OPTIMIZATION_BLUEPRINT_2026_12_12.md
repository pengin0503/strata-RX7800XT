# Wave 14–16 広範囲調査・最適化設計ブループリント（RX 7800 XT / `gfx1101` / `strata-mix`）

- **作成日**: 2026-12-12
- **対象環境**: Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GiB VRAM, `COMPUTE` プロファイル有効)
- **対象構成**: `Qwen4-35B-A3B-mix-s.mix` + `PLE-Q8_0` + `MTP-ptq (e45bb952)` + 9-LoRA KnOTS Super-LoRA (`top12`, `6.48 MiB`)
- **ハード不変条件**: `0-SSD PASS` (`pswpin_delta=0, pswpout_delta=0`), `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, GDN Linear-Only, 保護パス不変 (`engine/src/split/`, `engine/src/inkling2/`), CUDA `sm_86` 100% 保護, **全最適化フラグは opt-in / default OFF**

---

## 現在地（Wave 13 完了時点 `e50863e58`）と Win11 目標との差分

| 指標 | 現在ベスト（Ubuntu `linux-display`） | Win11 2026-12-07 記録 | 状況 |
| :--- | :---: | :---: | :--- |
| **JA + Super-LoRA Decode** | **`112.73 tok/s`** (`TOPK_MASS=0.80`) / **`111.55 tok/s`** (`0.85`) | `109.73 tok/s` | **突破済み (+2.7%)** |
| **Code Decode** (`--spec 3`) | **`164.46 tok/s`** (`TOPK_CAP=6`) / **`160.95 tok/s`** (`TOPK_MASS=0.90`) | `161.03 tok/s` | **突破済み (+2.1%)** |
| **16K Prefill** | **`3,245.4 tok/s`** (`5,048.4 ms`, `TOPK_MID=4`) | `4,152 tok/s` | **残り +27.9% 必要** |
| **96K Prefill** | **`2,012.6 tok/s`** (`48.84 s`, `TOPK_MID=4`) | `3,732 tok/s` | **残り +85.4% 必要** |

### 現状 16K Prefill `rocprofv3` 主要ボトルネック（合計 `5,719.4 ms` GPU）
1. `mix_f16_wmma_gemm_128x128_v2/v3`: `1,640.6 ms` (`28.7%`)
2. `mix_mad1_moe_prefill_wmma_bm64_split`: `1,308.3 ms` (`22.9%`)
3. `prompt_attn_wmma`: `492.2 ms` (`8.6%`)
4. `mix_f32_to_f16`: `398.2 ms` (`7.0%`)
5. `__amd_rocclr_copyBuffer`: `230.8 ms` (`4.0%`, 21,202 calls)

---

## 調査・設計した 10 個の最適化案（優先度順）

### #1. [Prefill / HBM] FP16 活性パス維持による `mix_f32_to_f16`（`398.2 ms`）完全排除
- **フラグ**: `STRATA_MIX_PF_F16_ACT=1`（default OFF）
- **根拠**: `rocprofv3` 上で `mix_f32_to_f16` 単体が 16K Prefill の **7.0% (`398.2 ms`)** を消費。現状は `RMSNorm (f32)` → `mix_f32_to_f16` → `hipBLASLt/WMMA` → `f16_to_f32` と毎回 HBM を往復している。
- **設計**:
  - `RMSNorm` / `HC-Read` / `SwiGLU` のエピローグに直接 `__half` 出力版（`uint4` = 8 halfs/store）を追加し、`p_x_bf16` へ直接書き出す。
  - `hipBLASLt` FP16→FP16 出力（`58.5 TFLOPS`）の直後に続く `RoPE` / `GDN` / `Attn` 入力が FP16 を直接読める経路を用意し、中間の `f32↔f16` 変換カーネル起動を 1 層あたり 8 回 → 0〜1 回に削減。
- **期待効果**: 16K Prefill **`-300〜-380 ms` (`+6〜+8%`)**, `ΔKLD <= 0.0005`（Gold）。

### #2. [Prefill / MoE WMMA] `bm64_split`（`1,308.3 ms`）Ping-Pong LDS + `ext_vector_type(4)` Nontemporal Load
- **フラグ**: `STRATA_MIX_BM64_PP_LDS=1`（default OFF）
- **根拠**: `mix_mad1_moe_prefill_wmma_bm64_split` は 16K Prefill の **22.9%** を占める第 2 ボトルネック。現行は単一 LDS ステージのため、`MAD1` 展開と `WMMA` 演算の間に `__syncthreads()` ストールが発生している。
- **設計**:
  - Wave 12 で実績のある `v3` Ping-Pong 40 KiB LDS パターンを `bm64_split<2|3|4>` に移植し、`K`-タイル `k+1` の MAD1 重みロードを `k` の `wmma_f32_16x16x16_f16` 演算と完全オーバーラップさせる。
  - 重みロードに `__builtin_nontemporal_load`（ROCm 10.2 互換の `ext_vector_type(4)` 経由）を適用し、64 MiB MALL（L3）を活性 `p_x_bf16` 専用に温存する。
- **期待効果**: 16K Prefill **`-220〜-320 ms` (`+5〜+7%`)**, `ΔKLD = 0.000000`（Exact）。

### #3. [Prefill / GEMM] `hipBLASLt` FP16→FP16 の全 Dense 射影横展開
- **フラグ**: `STRATA_MIX_PF_HIPBLASLT_ALL=1`（default OFF）
- **根拠**: ROCm 10.2 `gfx1101` では `hipBLASLt` の **FP16→FP16 (`HIP_R_16F`, `HIPBLAS_COMPUTE_32F`) が `58.5 TFLOPS`** を記録する一方、現行は一部 GEMM のみ適用でカスタム WMMA v2/v3 が `1,640.6 ms` (`28.7%`) 残存している。
- **設計**:
  - QKV 射影・Attention Out・GDN `in_proj`/`out_proj`・Shared-MLP (`gate`/`up`/`down`)・Router GEMM のすべてを `hipBLASLt` FP16→FP16 + 事前プロファイル済み `hipblasLtMatmulAlgo_t` キャッシュへ統一。
  - ワークスペースは既存の `LtState` 共有スクラッチ（VRAM 追加増分 `<= 32 MiB`）で賄う。
- **期待効果**: 16K Prefill **`-400〜-650 ms` (`+10〜+15%`)**, `ΔKLD <= 0.0005`（Gold）。

### #4. [Decode / MoE] Speculation-Aware Expert Pruning（EVICT / MoESD 型：検証ドラフト位置別 Top-K 減衰）
- **フラグ**: `STRATA_MIX_SPEC_TOPK_DECAY=1`（default OFF）
- **外部参照**: *MoESD / EVICT / BigMoMo (arXiv 2025–2026)* — Speculative Decoding の検証バッチ（`N = 1 + K`）では、深いドラフト位置（`t=2, 3`）ほど棄却確率が高いにもかかわらず全エキスパートを HBM から読むため「Expert Scatter」が最大のボトルネックになる。
- **設計**:
  - `verify_chunk` (`N = 2..4`) において、トークン位置 `t=0`（確定トークン）は `TOPK_MASS=0.90`、`t=1` は `0.85`、`t>=2` は `0.78`（`min_k=3..4`）のように位置別に動的剪定閾値を強める。
  - 既存の `mix_router_prune_mass_f32` に `float* d_pos_thresh`（または位置依存式）を 5 行追加するだけで実装可能。
- **期待効果**: Code (`--spec 3`) **`164 → 175–185 tok/s`**, JA (`--spec 1/2`) **`112 → 118–125 tok/s`**, `ΔKLD` は確定位置 `t=0` 保護により極小。

### #5. [Decode / MTP] N-Gram + MTP ハイブリッド 2分岐ミニツリー検証（DART / Tree-2x2 型）
- **フラグ**: `STRATA_MTP_TREE_2X2=1`（default OFF）
- **外部参照**: *DART (2025–2026)* / *SpecForge* — 単一チェーン（`K=3`）は 1 ステップ目の外れで全損するが、Top-2 分岐の軽量ツリー（計 4 トークン: root + top2 + top1-child）なら既存 `N=4` の dedup MoE バッチ枠内にそのまま収まる。
- **設計**:
  - MTP 1 ステップ目の Top-2 候補（`p1, p2`）のうち `p2 / p1 >= 0.35` のときのみ 2 分岐ツリーを構成し、`N=4` の検証パスで 1 回で検証（Attention マスクのみ 4×4 ツリーマスクを適用）。
  - GDN 層の状態ロールバックは既存の `snapshot/restore` 機構を利用。
- **期待効果**: 特に日本語（JA）の受理トークン数 $\tau$ を `1.94 → 2.3–2.5` へ引き上げ、JA+LoRA で **`125–135 tok/s`** 狙い（`ΔKLD = 0.000000` Exact！）。

### #6. [Decode / MTP 品質] Self-Distilled MTP Head 再学習（FastMTP 型）
- **対象**: `Qwen4-35B-A3B-MTP-ptq` のオフライン微調整（ツール化）
- **外部参照**: *FastMTP (arXiv 2025–2026)* — 標準 MTP は 1 ステップ先予測のみで学習されているため 2〜3 ステップ目の受理率が急落するが、ターゲットモデル（+ `top12` Super-LoRA）自身の出力で Self-Distillation すると 3 ステップ目受理率が 30–50%+ に跳ね上がる。
- **設計**:
  - `Qwen4-35B-A3B-mix-s + top12 Super-LoRA` で日本語・コード各 2,000 サンプルを生成し、MTP ヘッドのみを軽量 LoRA / 再量子化で蒸留。
  - 推論エンジンの変更ゼロ・`ΔKLD = 0.000000`（Speculative Verification により完全ロスレス）で JA でも `--spec 2/3` が解禁可能。
- **期待効果**: JA+LoRA Decode **`112 → 135–150 tok/s`**, `ΔKLD = 0.000000`（Exact）。

### #7. [Decode / MoE + Shared] Shared-Expert + Active-MoE + HC-Inject 融合 & `stream2` 同期削減
- **フラグ**: `STRATA_MIX_FUSED_SH_MOE=1`（default OFF）
- **根拠**: Decode 1 ステップあたり 40 層で毎回 `hipEventRecord(ev_join, stream2)` + `hipStreamWaitEvent(stream, ev_join, 0)` が発生し、160 トークンで数千回のストリーム間同期＋小カーネル起動オーバーヘッドが蓄積している。
- **設計**:
  - `N=1` 単一トークン Decode 時、Shared-Expert の `gate/up` と `router_fused` を単一ストリーム上の Persistent / Multi-Block 融合カーネルにまとめ、`stream2` イベント同期を 40 回/step → 0 回にする。
  - さらに `HIP_GRAPH`（Linux Native KFD では WDDM 2s TDR なし）と組み合わせ、40 層 Decode ループ全体を 1 回の `hipGraphLaunch` へ集約。
- **期待効果**: Decode 全般 **`+4〜+8%`**, `ΔKLD = 0.000000`（Exact）。

### #8. [Prefill / Decode / GDN] Gated DeltaNet 状態の 64 MiB MALL 常駐最適化 & Extended-WY 融合（FlashQLA 型）
- **フラグ**: `STRATA_GDN_WY_FUSED=1`（default OFF）
- **外部参照**: *FlashQLA (arXiv 2025–2026)* — GDN の chunkwise prefill で累積ゲート項を三角逆行列から括り出し、状態更新と出力射影を融合することで HBM 往復を半減。
- **設計**:
  - 30 層の GDN 層は Qwen4-35B-A3B の 75% を占める。Prefill 時の chunkwise GDN カーネルで中間 `W, Y` バッファを LDS/レジスタ内に完結させ、`__amd_rocclr_copyBuffer`（`230.8 ms`, 21,202 calls）の大部分を占める GDN 周辺コピーを削減。
  - Decode 時は GDN 状態更新と次層の `RMSNorm` を近接配置し、64 MiB MALL ヒット率を最大化。
- **期待効果**: 16K/96K Prefill **`-150〜-250 ms` (`+4〜+6%`)**, Decode **`+2〜+3%`**, `ΔKLD <= 0.0001`。

### #9. [Decode / LoRA] `top12` Super-LoRA の Q8_0 量子化 + Fused Epilogue
- **フラグ**: `STRATA_MIX_LORA_Q8_FUSED=1`（default OFF）
- **根拠**: 現行 `top12` Super-LoRA は FP16 (`6.48 MiB`) で十分軽量だが、各層で別カーネル起動（`A` 射影 → `B` 射影加算）を行っている。
- **設計**:
  - PR #28 で抽出済みの `mix_mad1_lora_q8.cuh` を活用して Super-LoRA を Q8_0 (`~3.4 MiB`, HBM 半減) 化し、`N=1..4` の `A→B` 2 段階を 1 カーネル（レジスタ内 rank=8 中間ベクトル保持）に融合。
- **期待効果**: JA+LoRA Decode **`+2〜+4%`**（カーネル起動回数半減 + HBM 削減）, `ΔKLD <= 0.0003`。

### #10. [System / 96K–192K Prefill] 9700X iGPU ヘッドレス移行（`15,872 MiB`）+ `--prefill-chunk 4096` 解禁 + PLE 非同期重畳
- **対象**: ハードウェア構成（ディスプレイをマザーボード DP 1.4 へ接続）＋ `STRATA_HIP_SAFE_CAP_MIB=15872`
- **根拠**: 現行 `linux-display` (`15,360 MiB`) では `--prefill-chunk 4096` がワークスペース OOM になり `2048` 固定を強いられている。ヘッドレス化で `+512 MiB` VRAM を確保すれば `chunk=4096` が動作し、`hipBLASLt` / `bm64` の演算密度と 96K/192K Prefill の `prompt_attn_wmma` 効率が劇的に向上する。
- **設計**:
  - `tools/DETECT-GFX1101-HEADLESS-LINUX.sh` で `15872 MiB` を検証し、`--prefill-chunk 4096` + `STRATA_MIX_PF_ASYNC_PLE=1`（次チャンクの PLE 読込を GPU 計算裏で完全隠蔽）をセットで有効化。
- **期待効果**: 16K Prefill **`+8〜+12%`**, 96K/192K Prefill **`+20〜+35%`**, `ΔKLD = 0.000000`（Exact）。

---

## 推奨実装ロードマップ（次回セッション向け）

1. **Wave 14（Prefill 4,152 tok/s 突破パック）**: `#1 (PF_F16_ACT)` + `#2 (BM64_PP_LDS)` + `#3 (PF_HIPBLASLT_ALL)` をまとめて実装・一括計測 → 16K Prefill **`3,245 → 4,300+ tok/s`**（Win11 記録突破見込み）。
2. **Wave 15（Decode 130+ / 180+ tok/s 突破パック）**: `#4 (SPEC_TOPK_DECAY)` + `#5 (MTP_TREE_2X2)` + `#7 (FUSED_SH_MOE + HIP Graph)` + `#9 (LORA_Q8_FUSED)` を一括実装・計測。
3. **Wave 16（長文 96K/192K & 品質底上げパック）**: `#8 (GDN_WY_FUSED)` + `#6 (FastMTP Self-Distillation)` + `#10 (iGPU ヘッドレス 15872 MiB + chunk=4096)`。

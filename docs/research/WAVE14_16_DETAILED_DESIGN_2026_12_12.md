# Wave 14–16 詳細設計書: RX 7800 XT (gfx1101 / ROCm 10.2) 16K/96K Prefill & Zero-Loss Decode 突破設計

- **作成日**: 2026-12-12
- **対象ブランチ**: `rx7800xt-opt` (基点 HEAD: `5eeb745`)
- **対象ハードウェア**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA 3, 60 CU, Wave32, 64 KiB LDS/CU, 16 GiB VRAM / `15,360 MiB` Linux display budget)
- **対象モデル**: Qwen4-35B-A3B (`kLayers=40` = 30 GDN + 10 QSA, `kD=2048`, `kHc=4`, `kHD=8192`, `kHcRank=256`, `kNExp=256`, `kTopK=8`, `kIMoe=512`, `kIShared=512`, `kV=248320`)
- **目的**: Ubuntu 24.04.5 LTS (`strata-mix`) の 16K Prefill (`3,245 → 4,200+ tok/s`)、96K Prefill (`2,012 → 3,732+ tok/s`)、および Zero-Loss (`ΔKLD <= 0.001`) Decode の実装可能レベルの設計仕様を確定する。**本設計書は設計ドキュメントのみであり、新規機能コードは未実装（別 Wave で順次実装・実機 A/B 検証する）**。

---

## Section 1: 5大ボトルネックの `file:line` 根本原因分析 (Root-Cause Breakdown)

Wave 13 実機 `rocprofv3` (16K Prefill GPU 合計 `5,719.4 ms`, `chunk=2048`, `3,245.4 tok/s`) および 96K Prefill (`2,012.6 tok/s`, Win11 参考値 `3,732 tok/s`) のホットパスをソースコード行単位で監査した結果、以下 5 つの構造的ボトルネックが特定された。

| # | `rocprofv3` Kernel / 現象 | 16K 時間 (割合) | 96K 影響 | 根本原因 (`file:line`) |
|---|---|---|---|---|
| 1 | `mix_f16_wmma_gemm` / `try_hipblaslt` | `1,640.6 ms` (`28.7%`) | 中 | `mix_mad1_prefill_dequant.cuh:453–460`: `try_hipblaslt_f16_gemm_to_f32` が毎回 FP16 出力を `st.tmp_f16` に書いた直後に `mix_f16_to_f32_from_tail_kernel` を追加起動（1 chunk あたり ~342 回、約 **15.4 GiB/chunk** の余分な HBM R/W）。さらに従来は `heur[0]` 盲目選択だった（今回 defect fix で最大 16 候補の初回 autotune 済み）。 |
| 2 | `mix_mad1_moe_prefill_wmma_bm64_split` | `1,308.3 ms` (`22.9%`) | 大 | `mix_mad1_bm64_split.cuh:50–55, 106, 167, 212–223`: `sX[64][128]` (`16 KiB`) + `sW[4][16][128]` (`16 KiB`) = **32,768 B (32.0 KiB)** で 2 WG/CU を維持しているが、K-tile 毎に `__syncthreads()` が **2 回** 発生。`BK=128` のまま 2-stage Ping-Pong 化すると `64 KiB` となり **1 WG/CU へ占有率半減（トラップ）**。加えて `B ∈ {2,3,4}` で全タスクを **3 回起動して early-exit** (`if (eff_bits != B) return;` at `:61`)。 |
| 3 | `prompt_attn_wmma` (`k8v4` 迂回問題) | `492.2 ms` (`8.6%`) | **支配的 (96K 1.85× 差の主因)** | `qsa_prompt_attn.cu:667–671`: HIP WMMA 経路の入口が `pools.k_q4 == nullptr && pools.v_q4 == nullptr`（**`int8` KV 専用**）を要求。96K/192K/256K で常用される `--kv k8v4`（K=int8, V=q4_0）や `q4_0` では即 `return false` し、`q4_attn.cu:501–508` の非 WMMA フォールバック `qsa_decode_attn_batch` + `fwht256_inplace_cuda` に落下する。さらに `qsa_prompt_attn_wmma.cuh:480` は `Br=1`, `Bc=32`, `grid=(n_q, n_head_kv)` で **Split-K なし**。 |
| 4 | `mix_f32_to_f16` (+ `f16_to_f32`) | `398.2 ms` (`7.0%`) | 大 | `mix_runtime_prefill.inl:240, 267, 279, 372, 475–476, 608, 633`: `PF_FUSE=1` (default ON) でも `hc_read_pf` の `hc.down` (`2048×8192`, 80 回/chunk) が **`STRATA_MIX_PF_HC_FUSE=0`**（-4.0% dead end）のため毎回 FP32→FP16 キャストされ、単独で **7.68 GiB/chunk（16K あたり 61.4 GiB）** の帯域を消費。 |
| 5 | `__amd_rocclr_copyBuffer` (`21,202` 回) | `230.8 ms` (`4.0%`) | 起動時固定 + Prefill 同期ストール | `21,202` 回の大部分はモデルロード時の `hipMemcpyAsync` (`mix_runtime_init.inl:371`)。一方 Prefill ループ内 (`mix_runtime_prefill.inl:350,352,520,600`) では `STRATA_MIX_PF_GPU_ROUTE_PLAN=0` のとき 16K あたり **320 回の `hipStreamSynchronize` + D2H/H2D** が GPU パイプラインを毎回完全停止させている。 |

---

## Section 2: Phase 0 — Zero-Code 実機 A/B 検証プラン

新規カーネルを書く前に、**既存コードに実装済みだが未計測・未デフォルト化の 3 フラグ**を単独 A/B 検証し、即座に得られるベースライン底上げを確定する。

### テスト手順（すべて `0-SSD PASS` かつ `ΔKLD <= 0.001` を必須条件とする）

1. **`STRATA_MIX_PF_GPU_ROUTE_PLAN=1`** (`mix_prefill_router_gpu_plan.cuh:149–204`)
   - **狙い**: 16K Prefill あたり 320 回（96K で 1,920 回）の `hipStreamSynchronize` + CPU ヒストグラム/タスク生成を完全撤廃。
   - **検証項目**: 16K / 96K Prefill `tok/s`、Greedy 64-tok 一致、`ΔKLD == 0.000000` (ビット完全一致相当)、`pswpin_delta=0`。
   - **計測コマンド例**:
     ```bash
     STRATA_MIX_PF_GPU_ROUTE_PLAN=0 ./build-hip/strata-mix ... --prefill 16384 --kv k8v4
     STRATA_MIX_PF_GPU_ROUTE_PLAN=1 ./build-hip/strata-mix ... --prefill 16384 --kv k8v4
     ```
2. **`--graph 1`** (`mix_main.cpp:2453`, `decode_graph_exec` / `verify_graph_exec[2..5]` / MTP `chain_graph`)
   - **狙い**: Decode / Verify 1 ステップあたりの大量 HIP launch オーバーヘッド（~350+ launches/step）と `hipEventRecord`/`hipStreamWaitEvent` の CPU 側ディスパッチ遅延を削減。
   - **検証項目**: JA+Super-LoRA Decode / Code Decode `tok/s`、HIP Graph capture 安定性（`STRATA_MIX_PF_HIPBLASLT_AUTOTUNE` は今回 capture 中自動スキップするよう安全化済み）。
3. **`STRATA_PA_FAST=1`** (`qsa_prompt_attn_wmma.cuh`: single-FP16 WMMA vs 2× hi+lo FP16 split)
   - **狙い**: `int8` KV 時（および Wave 14A 実装後の `k8v4` 時）の `prompt_attn_wmma` WMMA 演算回数を **2× 削減**。
   - **検証項目**: 16K / 96K Prefill `tok/s` および **`ΔKLD <= 0.001` ゲート厳格確認**（もし `ΔKLD > 0.001` なら即不採用・OFF 維持）。

---

## Section 3: Wave 14A — `k8v4`-Native `prompt_attn_wmma` + Split-K (96K: `2,012 → 3,732+ tok/s`)

### 3.1 課題の定量化
- 現在の `qsa_prompt_attn.cu:667–671`:
  ```cpp
  // pools.k_q4 == nullptr && pools.v_q4 == nullptr のみ WMMA 経路を許可
  ```
- 96K コンテキストでは VRAM `15,360 MiB` 制約のため `--kv k8v4`（K=`int8` + scale, V=`q4_0` 4-bit + group scale）が必須。現行実装では全 10 層の QSA 層が WMMA を使えず `qsa_decode_attn_batch`（スカラー/Wave32 デコード向けカーネル）＋ `fwht256_inplace_cuda` に落ちるため、96K Prefill が `2,012 tok/s` まで失速している。

### 3.2 `k8v4`-Native `prompt_attn_wmma_k8v4_kernel` 設計
- **テンプレート追加**: `qsa_prompt_attn_wmma.cuh` に `template <bool V_Q4_0, bool SPLIT_FP16>` を導入（既存 `V_Q4_0=false` の `int8` 経路は 1 ビットも変えず維持）。
- **タイル形状 (gfx1101 Wave32 最適化)**:
  - `Br = 1` (将来拡張で `Br = 16` も検討可。まず既存 GQA 16-row WMMA 構造を流用し `G = n_head_q / n_head_kv` を WMMA M=16 にパック)
  - `Bc = WCH = 32` (KV チャンク長 32 トークン / ループ)
  - `HD = 256` (head dim)、`THREADS = 128` (4 Wave32 × 64 dims/wave)
- **厳密な `SmemWT` LDS レイアウト（合計 `<= 32 KiB` で 2 WG/CU 維持）**:
  - `sQ[16][256]` (FP16): `8,192 B` (8.0 KiB) — 16 query heads × 256 dims、バンクコンフリクト回避のため `+8` パディング可 (`16 × 264 × 2 = 8,448 B`)。
  - `sK[32][256]` (FP16 展開済み K タイル): `32 × 264 × 2 = 16,896 B` (16.5 KiB) — `int8` K を `scale_k` と掛けて FP16 へ展開。
  - `sV_or_P`: `sK` と **union 共有**！QK^T WMMA 完了・`hip_lds_barrier()` 後に同じ 16.5 KiB 領域へ V (`32 × 264` FP16) を展開するため、合計 LDS は `8.25 + 16.5 + 1.5 (scores/softmax) ≈ 26.25 KiB < 32 KiB` (**2 WG/CU 保証**)。
- **`q4_0` V アンパッカ設計 (`V_Q4_0 = true`)**:
  - `q4_0` ブロック（32 要素 = `2 B` FP16 scale `d` + `16 B` packed nibbles = `18 B/block`、または strata 内部の `k8v4` ページレイアウト `v_q4` + `v_scale`）を 128 スレッドで並列ロード。
  - 1 スレッドが 1 回の反復で 8 nibbles (`uint32_t`) を読み、`v_bfe_u32` / シフト＋マスクで `int4 (-8..+7)` を取り出し、`__half2` 演算で `scale` を乗算して `sV[t][d]` に格納。
  - **FWHT 回転整合性**: `k8v4` の V が Hadamard 回転空間で格納されている場合は、最終出力 O（`[16, 256]`）に対してのみカーネル末尾で **1 回だけ** レジスタ内 `fwht256_wave32_inplace` を適用（トークン毎の `fwht256_inplace_cuda` 別カーネル起動＋HBM ラウンドトリップを完全消滅！）。

### 3.3 Split-K (FlashDecoding-style Prefill Split) 設計
- **動機**: 96K Prefill の後半チャンクでは `kv_len` が最大 `98,304` に達する一方、`n_q` が小さい（例: 末尾チャンクや `chunk=256..512`）と `grid=(n_q, n_head_kv)` が 60 CU を埋めきれない。
- **設計**:
  - `kv_len >= 4096` かつ `n_q * n_head_kv < 120` のとき、`SPLIT_K = min(16, ceil(kv_len / 2048))` で `grid=(n_q, n_head_kv, SPLIT_K)` 起動。
  - 各 Split は部分出力 `O_part[split, q, h, d]` (FP32) と log-sum-exp `(m_part, l_part)` (FP32) を小型ワークスペース（`<= 8 MiB`）へ書き出し、軽量 Reduce カーネル 1 回でオンライン softmax 結合。
  - **環境変数ゲート**: `STRATA_PA_K8V4_WMMA=1` / `STRATA_PA_SPLITK=1`（初期 opt-in で `ΔKLD <= 0.001` と 96K Needle 3/3 を検証後に default-ON 昇格）。

---

## Section 4: Wave 14B — 16K Prefill `3,100 → 4,200+ tok/s` 突破設計

### 4.1 `try_hipblaslt_f16_gemm_f16` 直接 FP16 出力パス + `PF_F16_ACT`
- **現状の無駄**: `try_hipblaslt_f16_gemm_to_f32` (`mix_mad1_prefill_dequant.cuh:395–462`) は毎回 `st.tmp_f16` (FP16) へ書き出した直後に `mix_f16_to_f32_from_tail_kernel` で FP32 へ変換している（~342 回/chunk = **15.4 GiB/chunk** の純粋な無駄 HBM 転送）。
- **設計**:
  1. `hipblasLtMatmul` の `D` レイアウトを `HIP_R_32F`（FP16×FP16 → FP32 直接エピローグ、compute=`HIPBLAS_COMPUTE_32F`）で試行し、Tensile がネイティブ FP32 出力カーネルを返せば `mix_f16_to_f32_from_tail_kernel` を完全削除。
  2. さらに次段が即座に FP16 入力を要求する GEMM ペア（例: `sh_gate`/`sh_up` → SwiGLU → `sh_down`、`ple.key` → `ple.val`、`hc.down` → `hc.up`）では、`try_hipblaslt_f16_gemm_f16` を新設して中間バッファを FP16 のまま受け渡し、HBM トラフィックを半減する。
  3. 今回 defect fix で追加した 16 候補 autotune (`STRATA_MIX_PF_HIPBLASLT_AUTOTUNE=1`) により、各 `(M, N, K)` 形状で `gfx1101` 最速 Tensile algo を自動固定する。

### 4.2 `hc_read_pf` 軽量 FP16 エピローグ（`61.4 GiB` キャスト削減）
- **現状**: `hc_read_pf` は `hn_f32` (`[2048, 8192]`) を `mix_f32_to_f16_f32` で `p_x_bf16` に変換してから `hc.down` GEMM に渡している（80 回/chunk = `7.68 GiB/chunk`）。以前の `STRATA_MIX_PF_HC_FUSE` は RMSNorm + `hc.down` の過剰融合により VGPR 圧迫で `-4.0%` 退行した。
- **新設計（過剰融合を避けた 2-step 軽量化）**:
  - `mix_hc_norm_f32_f16_kernel` (`mix_mad1_prefill_dequant.cuh:818`) は既に `hn_f32` と `hn_f16` を同時出力できる！
  - `hc_read_pf` の全 80 箇所で `mix_hc_norm_f32_f16` の出力 `hn_f16` をそのまま `hc.down` GEMM に直接渡し、後続の冗長な `mix_f32_to_f16_f32` 呼び出しを削除する（レジスタ圧迫ゼロで `61.4 GiB` の余分な HBM R/W を完全削減）。

### 4.3 `BK=64` 2-Stage Ping-Pong `bm64_split` (32 KiB / 2 WG/CU 維持) + Bitwidth タスクバケッティング
- **現状の罠**: `mix_mad1_bm64_split.cuh` の `BK=128` (`sX[64][128] + sW[4][16][128] = 32 KiB`) を単純に 2 倍ダブルバッファ化すると **64 KiB** に達し、`gfx1101` の CU あたり 64 KiB LDS を 1 WG が独占して占有率が 2→1 WG/CU へ半減する。
- **厳密なバイト計算 (`BK=64` Half-K Ping-Pong)**:
  - `sX[2][64][64]` (`uint16_t`): `2 × 64 × 64 × 2 B = 16,384 B` (16.0 KiB)
  - `sW[2][4][16][64]` (`uint16_t`): `2 × 64 × 64 × 2 B = 16,384 B` (16.0 KiB)
  - **合計 LDS = `32,768 B` (厳密 32.0 KiB)** → **`__launch_bounds__(128, 2)` の 2 WG/CU 占有率を完全維持！**
  - スウィズル: `col ^ ((row & 3) << 3)`（`BK=64` 上の 8-half `uint4` 単位全単射、16 B アライン、バンクコンフリクト最小）。
  - **バリア半減**: `buf` に対する WMMA 演算（4 回の `kk += 16`）と並行して `nbuf = buf ^ 1` への次 64-K ロード＋`mad1` デクアントを実行し、K-step あたり `__syncthreads()` を 2 回 → **1 回** に削減。
- **Bitwidth タスクバケッティング（3 回全起動 early-exit の解消）**:
  - `mix_prefill_router_gpu_plan.cuh`（または CPU タスク生成）でタスクを `B=2`, `B=3`, `B=4` の 3 区間 `[0..n2)`, `[n2..n2+n3)`, `[n2+n3..n_tasks)` に振り分け、各 `bm64_split<B>` を該当タスク数だけ起動（タスク数 0 の bitwidth は起動自体をスキップ）。空 WG 起動と `table[tk.expert]` 無駄読みを完全ゼロ化。

### 4.4 FlashQLA Decay-Aware GDN Chunking（30 層 GDN Prefill 高速化）
- Qwen4-35B-A3B の 40 層中 **30 層が GDN (Gated DeltaNet)** であり、16K/96K Prefill の一定比率を占める。
- Chunk サイズ `C=64` のチャンク内並列 WY 表現において、指数減衰 `exp(g_t)` が大きいヘッド（急減衰）と小さいヘッドを統一的に安定計算する log-space 累積和 + WMMA FP16 チャンク内自己注意 (`L ⊙ (Q K^T)`) を `q4_gdn.cu` の Prefill パスへ適用し、FP32 状態更新 `S_{c+1} = γ_c S_c + U_c^T W_c` の精度（`ΔKLD <= 0.001`）を保ちつつ 30 層の Prefill 計算密度を引き上げる。

---

## Section 5: Wave 15 — Zero-Loss Decode Win11 突破設計

### 5.1 EVICT (arXiv:2605.00342) Lossless Draft Truncation
- **動機**: MTP 線形ドラフト `K=3` で、ステップ `k` のドラフトトークン最大確率 `p_max(k)` が低い場合、後続の `k+1..K-1` は高確率で棄却されるにもかかわらず、全 `K` ステップ分の MTP 生成＋Verify コストを支払っている。
- **アルゴリズム（数学的 Zero-Loss / `ΔKLD == 0.000`）**:
  - Target モデルの検証分布は一切変更しない（Speculative Decoding の厳密受理条件を維持）。
  - MTP ステップ `k` の出力ロジットからソフトマックス最大確率 `p_max`（または上位 2 確率マージン `logit_1 - logit_2`）を GPU 上で計算し、動的閾値 `τ`（例: `p_max < 0.35`）を下回った時点で以降のドラフトステップを打ち切り、短縮長 `K_eff ∈ {1, 2, 3}` で即 Verify へ移行。
  - **効果**: 不要な MTP ステップと Verify トークン計算（MoE エキスパート読み込み）を削減し、平均受け入れ長を落とさずに実効 `tok/s` を向上。

### 5.2 `MTP_TREE_2X2` (2×2 分岐ツリー推測デコード)
- **現状の制約 (`mix_mtp_drafter.hpp:604–768`, `mix_main.cpp:2918–3022`)**:
  - 現行 MTP は線形チェーン `t0 → t1 → t2` (`K=1..3`) であり、毎ステップ `hipStreamSynchronize` + 4B D2H を行っている。
- **ツリー構造 (N=4 検証ウィンドウに完全収容)**:
  - ルート `t=0`（確定トークン）から MTP ステップ 0 の **Top-2 候補 `(a, b)`** を展開し、`a` の子 `a1` と `b` の子 `b1`（計 4 ノード `[t0, a, b, a1]` または `[t0, a, a1, b]`）を 1 回の Verify (`N=4`) で同時検証。
  - **必須修正 1 — 4-bit Causal Tree Mask in `attn_window_dev`**:
    - `q4_attn.cu` の `attn_window_dev` に `uint16_t tree_mask`（4×4 = 16 bit、`mask & (1 << (q*4 + k))`）を追加。
    - ノード `b` は `t0` のみを参照（`a` をマスク）、`a1` は `{t0, a}` を参照、`b1` は `{t0, b}` を参照。
  - **必須修正 2 — Branch-Aware `gdn_verify` (`t=0` 状態スナップショット)**:
    - GDN (30 層) は再帰状態 `S` と conv1d 状態 `conv_state` を持つため、線形 `t=0 → 1 → 2 → 3` で順次更新すると `b` が `a` の状態を引き継いでしまい**誤計算になる**！
    - **正確な修正設計**:
      1. Verify 開始前に `t=0` 更新直後の `(S_0, conv_0)` を一時バッファ（または `parent_idx[i]` インデックス配列）で参照可能にする。
      2. 各ノード `i ∈ {1, 2, 3}` は `parent[i]` の状態から遷移計算を行い、Verify 完了後に受理された最長パスの末端ノード `best_leaf` の状態のみを本番の `(S, conv_state)` へコミットする。
      3. `S` のコピーコストを避けるため、ツリー幅 2（分岐は `a` と `b` のみ）なら追加バッファは **1 スロット分（`b` 用バックアップのみ）** で済む（`30 層 × 状態サイズ ≈ ~60 MiB`、`15,360 MiB` 予算内）。

### 5.3 Single-Stream Shared-Expert 融合（80 `ev_fork`/`ev_join` 撤廃）
- **現状 (`mix_main.cpp:1390–1460, 1646–1701`)**:
  - 40 層すべてで、Shared Expert (`sh_gate`/`sh_up`/`sh_down`) を `stream2` に逃がすため、**1 ステップあたり 80 回の `hipEventRecord` (`ev_fork` + `ev_join`) と 80 回の `hipStreamWaitEvent`** を発行している。
  - RX 7800 XT の小バッチ Decode (`T=1..4`) では、Shared Expert は超軽量（`kIShared=512`）である一方、クロスストリーム同期イベントのソフトウェア/CP オーバーヘッドが並列実行の利得を食いつぶし、HIP Graph 内の依存ノード数も肥大化させている。
- **設計**:
  - `STRATA_MIX_SINGLE_STREAM_SHARED=1`（実験用 opt-in → 実機検証後に昇格）を導入し、Shared Expert をメイン `stream` 上で直列（または `mix_mad1_gemv_multi_batch_kernel` による `sh_gate`+`sh_up` 1-launch 融合）実行し、80 回の `ev_fork`/`ev_join` 同期を完全削除する。

---

## Section 6: 厳守すべきガードレール & 不変条件 (Hard Invariants)

すべての Phase 0 / Wave 14–16 実装および A/B テストにおいて、以下を**例外なく厳守**する。

1. **品質ゲート (Zero-Loss / Gold)**:
   - 実機計測で **`ΔKLD <= 0.001`**（理想はビット完全一致 `0.000000`）を満たさない最適化は、どれほど高速でも **絶対に default-ON にしない**（`STRATA_MIX_TOPK_MID`, `STRATA_MIX_TOPK_CAP`, `STRATA_MIX_TOPK_MASS`, `STRATA_MIX_PF_WMMA_ROUTER` はすべて default-OFF 維持）。
2. **VRAM / 0-SSD ゲート**:
   - `linux-display` 予算 **`15,360 MiB`** 以内、**`0-SSD PASS` (`pswpin_delta == 0 && pswpout_delta == 0`)** を全ベンチマークで必須とする。
3. **禁止フラグ・確定 Dead-End の厳格維持**:
   - **`STRATA_HC_Q8=0`**、**`STRATA_KV_FP8=0`**、**GDN Linear-Only** を厳守。
   - 確定 Dead-End（`STRATA_MIX_MOE_DEDUP_VGPR128`, `STRATA_ATTN_RDNA3_DPP`, `STRATA_MTP_AUTOSAM`, `STRATA_MIX_WMMA_64X32`, `STRATA_MIX_PF_HC_FUSE`, `DPP_ARGMAX`, `HSA_ENABLE_SDMA=0`）はすべて default-OFF 維持。
4. **CUDA (`sm_86` / RTX 3060) 互換性**:
   - すべての共通カーネル・ヘッダで `#if defined(__HIP_PLATFORM_AMD__)` ガードを厳守し、既存の CUDA `sm_86` パスを一切破壊しない。
5. **保護パス (DO NOT MODIFY)**:
   - `engine/src/split/`, `engine/src/inkling2/`, `.github/workflows/*`, `tools/*.ps1`, `terminal/setup.py`, `terminal/strata_control/models.py`, `engine/src/core/conversation_disk.cpp` には一切触れない。
6. **HIP Graph Capture 安全性**:
   - すべての autotune / イベント計測処理は `hipStreamIsCapturing` を事前チェックし、Graph Capture 中は絶対に同期・イベント生成を行わない。

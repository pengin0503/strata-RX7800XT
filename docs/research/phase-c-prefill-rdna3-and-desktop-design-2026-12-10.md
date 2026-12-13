# Phase C Prefill / RDNA3 (`gfx1101`) 最適化 & Ubuntu デスクトップアプリ統合設計書（2026-12-10）

本書は `pengin0503/strata-RX7800XT`（`RX 7800 XT / gfx1101`・16 GiB VRAM・60 CU・64 MiB MALL / `Ryzen 7 9700X` / 32 GB DDR5-5600 / `Ubuntu 24.04.5 LTS + apt ROCm 10.2`）向けに、**Phase C（Wave 8–11）の prefill 高速化**と **Ubuntu デスクトップアプリ（Tauri）の日常運用統合**を整理した調査・設計ドキュメントである。

> **運用原則**: 本書の外部数値はすべて参考値とし、採用可否は必ず実機（`gfx1101`）での同条件 A/B 実測および既存ゲート（`ΔKLD <= 0.005`、Needle `3/3`、`0-SSD` `pswpin_delta == 0 && pswpout_delta == 0`、`peak_vram <= safe_cap - 512 MiB`、`STRATA_HC_Q8=0`、`STRATA_KV_FP8=0`）で判定する。

---

## 1. 現状ベースラインとボトルネック整理

- **現行 `mix-s`（`Qwen4-35B-A3B-mix-s.mix`）実測（Wave 1–7C / PR #24）**:
  - Decode: `136.15 tok/s`（Code） / `97.41 tok/s`（JA）
  - **Prefill（16K）**: **`1,788.6 tok/s`** ← **最大の伸びしろ**（`IQ3_XXS` 系は 16K prefill `3,904 tok/s`、`UD-IQ3_S` は `4,152 tok/s`）
  - VRAM 構成: 重み常駐 `11.94 GiB`（`12,226.6 MiB`）+ 固定ランタイム `0.44 GiB`（`450.6 MiB`）= **`12,677.1 MiB`**（全エキスパート VRAM 常駐・CPU 退避ゼロ）
  - 品質・安全性: Needle `3/3`、`ΔKLD = 0`、`0-SSD PASS`
- **OS 別 VRAM 上限（厳密分離）**:
  - `ubuntu_2404_display`: `15,360 MiB`（安全天井 `14,848 MiB`）
  - `ubuntu_2404_headless`（9700X iGPU 画面出力時）: `15,872 MiB`（安全天井 `15,360 MiB`）
  - `windows_11_wddm`（参考・保守）: `14,848 MiB`（安全天井 `14,336 MiB`）

---

## 2. Phase C Prefill & RDNA3 最適化設計（優先順 `1 → 4 → 2 → 9`）

### Arm 1: コンテキスト長連動・動的 Prefill Chunk（`freriadoc/Avalon` 動的 ubatch の 16 GiB 向け再設計）

- **根拠**: [freriadoc/Avalon](https://github.com/freriadoc/Avalon) では空き VRAM をプロンプト処理フェーズへ貸し出し `-ub` を拡大することで prefill `+11〜20%` を達成している。一方、16 GiB 環境で固定大チャンクを使うと 192K–256K 時に安全天井（`safe_cap - 512 MiB`）を超過する。
- **設計式（`mix-s` 向け）**:
  - 常駐量: `resident_mib = 12,677.1 + (n_ctx / 1024) * kv_mib_per_1k`（`fp16: 20.0`, `int8: 11.0`, `k8v4: 7.68`）
  - 許容スクラッチ: `headroom_mib = (safe_cap_mib - 512.0) - resident_mib`
  - 動的チャンク上限: `chunk_max = floor(headroom_mib / scratch_mib_per_tok)`（現行見積り `0.45 MiB/tok` を実測値でキャリブレーション）を `{3072, 2048, 1536, 1024, 512, 256}` へスナップ。

| コンテキスト / KV | KV 容量 (MiB) | 常駐合計 (MiB) | Display 余白 (MiB) | Headless 余白 (MiB) | 推奨動的 Chunk (Display / Headless) |
| --- | ---: | ---: | ---: | ---: | --- |
| `32K / FP16` | 640.0 | 13,317.1 | 1,530.9 | 2,042.9 | **`3072` / `3072`**（短中長文の prefill 底上げ） |
| `64K / INT8` | 704.0 | 13,381.1 | 1,466.9 | 1,978.9 | **`2048` / `3072`** |
| `96K / INT8` | 1,056.0 | 13,733.1 | 1,114.9 | 1,626.9 | **`2048` / `2048`** |
| `192K / k8v4` | 1,474.6 | 14,151.7 | 696.3 | 1,208.3 | **`1536` / `2048`** |
| `256K / k8v4` | 1,966.1 | 14,643.2 | 204.8 | 716.8 | **`256` / `1536`**（0-SSD 厳守） |

- **ポイント**: 短中コンテキスト（`<= 64K`）でチャンクを `2048 → 3072` へ引き上げつつ、256K では自動で `256`（Display）へ絞ることで、速度と 0-SSD 安全性を両立する。

### Arm 2: LDS ステージング `MIX1` 復号 + RDNA3 `WMMA` Prefill GEMM（`vllm` PR #40977 / `JartX/vllm` 設計）

- **なぜ `mix-s` の 16K prefill が `1,788 tok/s` で頭打ちか**:
  - `mix.mad1`（`FWHT128 + L=12` トレリス量子化）はメモリ帯域を大幅に節約する反面、decode 向けの GEMV パスや小バッチ反復で prefill を回すと、**トークンごとにトレリス復号 ALU を再計算**してしまい、compute-bound になる。
- **不採用とする設計（事前除外）**:
  - [vLLM Issue #70061](https://docs.vllm.ai/en/v0.35.0/api/vllm/config/) の「重みを FP16 に展開して VRAM に常駐キャッシュする方式」は重みサイズ約 `4×` を要するため、16 GiB の RX 7800 XT では即座に VRAM 溢れ（0-SSD 違反）となるため **不採用**。
- **採用設計（Hybrid Dispatch + On-the-Fly LDS 復号 WMMA）**:
  1. **Hybrid 振り分け（[vLLM PR #40977](https://github.com/vllm-project/vllm/pull/40977) / [Issue #66491](https://github.com/vllm-project/vllm/issues/66491) 思想）**:
     - `M <= 5`（単一 decode + MTP 検証窓）: 既存の Wave32 ストリーミング `mix_mad1_gemv` を維持。
     - `M > 5`（prefill / 大バッチ検証）: **タイル化 `mix.mad1` 復号 → LDS に `FP16/BF16` タイル展開 → RDNA3 `v_wmma_f32_16x16x16_f16`（64×32 タイル、wave あたり 2 WMMA / K-iter）** へ切替。
  2. **演算償却効果**: 16×16 重みタイルのトレリス復号コストを `M = 32〜64` トークンで共有（1/32〜1/64 に償却）しつつ、追加 VRAM はゼロ（LDS のみ）。
  3. **ROCm コンパイラ注意点（`JartX/vllm` 知見）**: ROCm の `InstCombine` が `v_dot2_f32_bf16` を畳んで消す事例があるため、ROCm 10.2（Clang 24.0.0）ビルド後に `llvm-objdump -d` で WMMA / dot2 命令の残存を確認し、消える場合は `union` + ポインタキャスト回避策を適用する。

### Arm 3: GDN Linear-Attention カーネル融合 & RDNA3 Wave32 チューニング（`Avalon` + `nasone32`）

- **GDN カーネル融合（[freriadoc/Avalon](https://github.com/freriadoc/Avalon) / [nasone32/llama.cpp-RDNA3-7900xtx-opt](https://github.com/nasone32/llama.cpp-RDNA3-7900xtx-opt)）**:
  - Avalon は linear-attention 層のカーネル起動回数を **`53 → 39` 回（-26.4%）** へ削減。
  - `nasone32` の RDNA3 実測では **chunked BF16 GDN + channels-major GDN** が **`+5.93%` / `+7.21%`**、**MoE MMQ sizing RDNA3** が **`+14.32%` / `+5.38%`**、**compacted MoE tiling RDNA3** が **`+4.39%` / `+0.86%`** を記録。
  - Qwen4-35B-A3B は 40 層中 30 層が GDN（Linear Attention）のため、GDN の起動削減＋chunked BF16 化は prefill・decode 双方への波及が大きい。
- **要注意項目（無条件導入禁止）**:
  - `nasone32` の `TOP_K ROCm wave32/hybrid` はワークロードにより **`-6.45%` と `+11.82%` の二極化**が報告されている。必ず `prefill 16K` / `decode Code` / `decode JA` の 3 条件で個別 A/B ゲートを通すこと。
  - `nasone32` 同梱の MoE expert cache は作者自身が prefill 低下のため無効化しており、`mix-s`（全エキスパート VRAM 常駐）でも不要。

### Arm 4: `MIX1` 形状別カーネル自動チューナー（`apollosenvy/kernel-anvil` 方式）

- **根拠**: [apollosenvy/kernel-anvil](https://github.com/apollosenvy/kernel-anvil) は `(量子化種, N, K)` ごとに `nwarps` と `rows_per_block` を `< 1 秒` で実機プロファイルし、再コンパイル不要な JSON 設定としてロードする。
- **現行 `mix_mad1_gemv_v2_kernel` の `gfx1101`（60 CU）占有率監査**:
  - 現行実装は `kChunkRows = 16` 固定・`NUM_WAVES = (nkb <= 4 ? 4 : 8)` の単純分岐。
  - `experts.gate_up`（`N = 1024, K = 2048`）ではグリッド数が `1024 / 16 = 64` WG となり、60 CU に対して **`1.07 WG/CU`** しかなく、4 WG が 2 周目へ溢れる **Severe Tail Effect** が起きやすい。
  - `kChunkRows = 8`（128 WG = `2.13 WG/CU`）や `kChunkRows = 4`（256 WG = `4.27 WG/CU`）と `NUM_WAVES ∈ {2, 4, 8}` の組合せを形状別に自動探索すれば、コード変更なしで実効帯域を底上げできる。
- **推奨 JSON スキーマ（`STRATA_MIX_KERNEL_CONFIG` で読込）**:
  ```json
  {
    "arch": "gfx1101",
    "rocm": "10.2",
    "shapes": {
      "u2_rowf32_1024x2048": { "chunk_rows": 8, "num_waves": 4 },
      "u3_rowf32_1024x2048": { "chunk_rows": 8, "num_waves": 4 },
      "u4_rowf32_1024x2048": { "chunk_rows": 8, "num_waves": 4 },
      "u2_rowf32_2048x512":  { "chunk_rows": 8, "num_waves": 4 },
      "u5_bf16g_8192x2048":  { "chunk_rows": 16, "num_waves": 8 }
    }
  }
  ```

---

## 3. ROCm 10.2 コンパイラ & 投機デコード危険箇所チェックリスト

Phase C カーネル実装・検証前に以下を必ずチェックする：

1. **ROCm 誤コンパイル 3 項目（[warpfront/hipfire](https://github.com/warpfront/hipfire) PR #28 知見、ROCm 10.2 / Clang 24.0.0 で再現確認）**:
   - `__restrict__` ポインタのエイリアシング最適化による誤ロードがないか。
   - 大容量 LDS + `__launch_bounds__` 指定時にブロック欠落（silent drop）が起きないか。
   - FP16 dequant の `scale / zero-point` を FP32 に保たないと `argmax` が反転する現象が出ないか（`ΔKLD <= 0.005` + greedy bit-exact 確認）。
2. **`<think>` ブロック内の投機デコード・ループ（[warpfront/hipfire#89](https://github.com/warpfront/hipfire/labels/help%20wanted) 知見）**:
   - A3B 系（35B-A3B）で長い思考予算（`2048–4096`）を使うと DFlash 系ドラフタが `<think>` 内でブロックループに陥る事例がある。`thinkBudget` のハード上限と繰り返し検出を必ず有効に保つ。
3. **`terminal/serve/server.py` の既存バグ修正（PR #24 調査で特定済み）**:
   - `server.py` 冒頭に `import random` が欠落しており、`temperature > 0` かつ `seed=None` のリクエストで HTTP 500 になる（`docs/PR24_CI_FIX_AND_FINDINGS.md` 記載）。デスクトップアプリ常用前に 1 行追加すること。

---

## 4. Ubuntu デスクトップアプリ & `strata-mix --serve` 統合設計

### 4.1 PR #25 で実装・配線済みの範囲（`feat/phase-c-stage4-hardware-free`）

- **`app/host/src/lib/mixServeDesktopBridge.mjs`（+ `.d.mts` / `.d.ts`）**:
  - Ubuntu デフォルト（`ubuntu_2404_display`, `15,360 MiB`, `STRATA_HIP_GRAPH=1`）、`0-SSD`、`STRATA_KV_FP8=0`。
  - スライダー境界（思考上限 `256–4096` step `128`、Temperature `0.00–1.20` step `0.05`）、1 クリック延長（`+512` / `2倍`）。
  - UI 設定永続化（`alwaysShowMixBar` 含む）および前回ロードモデル記憶（`saveLastLoadedModel` / `loadLastLoadedModel` / `clearLastLoadedModel`）。
  - 思考サマリー＆リアルタイム速度フォーマッタ（`formatThinkingSpeedSummary`）。
- **`app/host/src/components/rx7800xt/Rx7800XtContextRing.tsx` & `Rx7800XtMixDesktopBar.tsx`**:
  - `ComposerControls.tsx` の送信ボタン横に配置済みの `Rx7800XtContextRing` 内へ **`Rx7800XtMixBarToggleButton`** を直結済み。
  - ボタンクリックで入力欄の上に **`Rx7800XtMixDesktopBar`** を展開、バー内の **「常時表示」** で固定可能。
  - 前回モデルは自動ロードせず、バー上の **「再ロード」** ボタン 1 クリックで `strata:rx7800xt-reload-model` イベントを発火。
- **`app/host/src/components/rx7800xt/Rx7800XtThinkingPanel.tsx`**:
  - 思考トークン数・経過秒数・`PP / TG tok/s` の折りたたみパネル＋上限到達時の **「思考を伸ばして再生成 (+512)」** ボタン。

### 4.2 Ubuntu 側 `agy` で行う残り 3 箇所の最終接続設計

| # | 対象ファイル | 接続内容 |
| --- | --- | --- |
| 1 | `app/host/src/components/NativeModels.tsx` / `ChatModelPicker.tsx` | モデルロード成功時に `saveLastLoadedModel({ path, plePath, name, format })` を 1 行呼び出す。また `window.addEventListener("strata:rx7800xt-reload-model", e => loadModel(e.detail))` でバー上の **「再ロード」** ボタンと接続する。 |
| 2 | `app/host/src/components/ReasoningBlock.tsx` | 既存の思考表示領域へ `Rx7800XtThinkingPanel` を差し込み、ストリーミング中の `thinkingTokens` / `elapsedMs` / `prefillTokS` / `decodeTokS` / `truncated` を渡す。`onExtendThinking(nextBudget)` で思考上限を更新して再生成する。 |
| 3 | `terminal/serve/server.py` ↔ `terminal/serve/mix_serve_adapter.py` | Stage 4 の `strata-mix --serve`（`INFO / READY / GEN / RESUME / PP / T / STAT / DONE / STOP / QUIT`）と OpenAI 互換 SSE ストリームを接続し、`PP` / `STAT` から `prefillTokS` / `decodeTokS` を UI へ返す。 |

### 4.3 Ubuntu 普段使い UX の追加設計案（次段候補）

1. **Super キー起動用 `.desktop` ランチャー**: `~/.local/share/applications/strata-rx7800xt.desktop` を生成し、`Exec=bash /home/pengin0503/Strata/tools/LAUNCH-TAURI-DESKTOP-LINUX.sh`（`WEBKIT_DISABLE_DMABUF_RENDERER=1` 付き）で端末を開かず一発起動。
2. **IME（Fcitx5 / IBus）安全ショートカット**: 日本語変換確定 `Enter` の誤送信防止を維持しつつ、`Alt+M` で `7800XT` バー開閉、`Esc` で閉じる（実装済み）。
3. **プリセット JSON バックアップ**: `DESKTOP_MIX_UI_PREFS_STORAGE_KEY` の内容をそのままエクスポート／インポート可能にし、OS 再構築や別ビルド検証時も設定を引き継げるようにする。

---

## 5. `agy` 向け Phase C 実行順序と A/B ゲート一覧

| 順 | Arm | 主対象メトリクス | 必須ゲート | 撤退・フォールバック基準 |
| --- | --- | --- | --- | --- |
| 1 | Arm 1（動的 Prefill Chunk） | `16K prefill tok/s`, 256K `peak_vram` | `peak_vram <= safe_cap - 512 MiB`, `0-SSD` | 32K–64K で `+3%` 未満なら 2048 固定維持（256K キャップのみ維持） |
| 2 | Arm 2（LDS 復号 + WMMA Prefill） | `16K prefill tok/s`（目標 `3,000+`） | `ΔKLD <= 0.005`, `cos > 0.99999`, `0-SSD` | `M <= 5` に悪影響が出る場合は `M > 5` 専用パスに厳格分離 |
| 3 | Arm 3（GDN 融合 + RDNA3 チューニング） | `16K prefill` & `Code/JA decode` | 起動回数削減、Needle `3/3`, `ΔKLD <= 0.005` | `TOP_K` 等の二極化項目はワークロード別 A/B でマイナスなら OFF |
| 4 | Arm 4（`MIX1` 形状別自動チューナー） | `Code/JA decode tok/s` | `< 1s` プロファイル、bit-exact / `ΔKLD <= 0.005` | 既定設定より遅い形状は既定値へフォールバック |
| 5 | Desktop 最終接続（4.2 の 3 箇所 + `server.py` `import random`） | Ubuntu 日常操作の快適性 | `host typecheck + test + build` PASS | 既存の `ComposerControls` / モデル選択画面を壊さない |

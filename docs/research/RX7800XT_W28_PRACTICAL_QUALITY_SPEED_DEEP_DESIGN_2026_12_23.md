# RX 7800 XT (`gfx1101`) W28 実務価値・品質・速度 深掘り統合設計書

- **作成日:** 2026-12-23
- **基準ブランチ / コミット:** `rx7800xt-opt` (`5ae35b241`)
- **関連設計書:** [W23 総合最適化設計書](RX7800XT_W23_FULL_SPECTRUM_DESIGN_2026_12_23.md) / [W18 投機検証設計書](RX7800XT_W18_SPECULATIVE_VERIFICATION_DESIGN_2026_12_23.md)
- **目的:** コードベース実査で発見した「**実装済み・テスト済みだが GPU ライブ実行経路に未配線の実務資産群**」を中核に、**速度（tok/s・TTFT）・品質（推論・コード・日本語・ツール呼出精度）・実務実用性（IDE/エージェント連携・100% 構造化出力・マルチセッション無再計算）**を同時に飛躍させるファイル単位・カーネル単位の具体設計を確定する。
- **ステータス:** 調査・設計のみ（コード変更・新規ビルドなし）

---

## 1. コードベース実査で判明した「未配線の大型資産（即戦力）」

`engine/src/glimmer/` の全ヘッダ・実行経路を精査した結果、以下の 4 つの高品質サブシステムが **すでに C++20 / AVX-512 で単体実装・テスト済みであるにもかかわらず、ライブ GPU 推論ループ（`glimmer_e2e_runner.cpp` / `--serve`）から未接続** であることが判明した。

| # | 既存ファイル（行数） | すでに実装済みの機能 | 現状のギャップ（なぜ実務に効いていないか） | 配線＋拡張で得られる実務・速度・品質効果 |
|---:|---|---|---|---|
| **1** | [glimmer_json_grammar_masker.hpp](../../engine/src/glimmer/glimmer_json_grammar_masker.hpp) (775行)<br>[glimmer_x86_64_grammar_softmax_avx512.S](../../engine/src/glimmer/asm/glimmer_x86_64_grammar_softmax_avx512.S) | `VocabBitmask202k` (`25,256 B`), `IncrementalJsonFsm`, **`JsonFsmRollbackStack` (`kMaxHistory=64`, XGrammar/LLGuidance 互換ロールバック)**, `heal_forced_json_tokens` | `--self-test` のみで呼ばれ、ライブ GPU デコード・投機検証・`--serve` `response_format`/`tools` に未接続 | **JSON/Tool-Call 構文成功率 100%** ＋ **Fast-Forward Token による 1.5–2.5× 高速化**（エージェント実務の信頼性劇的向上） |
| **2** | [glimmer_prefix_radix_cache.hpp](../../engine/src/glimmer/glimmer_prefix_radix_cache.hpp) (759行) | 64-tok ページ単位 Radix Tree, `O(1)` Intrusive LRU, LoRA エポック無効化, Cascade Attention ブリッジ | `glimmer_e2e_runner.cpp` は単一線形 `PrefixKvCacheState` のみ保持。IDE（Chat + サブエージェント + FIM 補完）の並列切替で毎回キャッシュ全破棄 | **マルチセッション 32K リポジトリ文脈の TTFT `12s → <100 ms`**（Pinned DDR5 RAM に 8–16 スロット保持、0-SSD） |
| **3** | [glimmer_vocab_shortlist_lmhead.hpp](../../engine/src/glimmer/glimmer_vocab_shortlist_lmhead.hpp) (748行) | `VocabShortlistIndex`（`<=16,384`）, `TopKBuffer`, `tiled_lmhead_topk_f32`（`d_blogits_` 12.93 MiB 書込回避） | CPU 参照実装のみ。DFlash-2 `lm_head`（`2.21 ms/r` = ドラフト時間の 29.3%）に未接続 | **DFlash-2 `lm_head` `2.21 → 0.35 ms/r`（`-1.86 ms/r`）**、ターゲット 201K 語彙不変で **`ΔKLD = 0.000000`** |
| **4** | [glimmer_turboquant_kv.hpp](../../engine/src/glimmer/glimmer_turboquant_kv.hpp) (1,080行)<br>[glimmer_x86_64_turboquant_kv_avx512.S](../../engine/src/glimmer/asm/glimmer_x86_64_turboquant_kv_avx512.S) | `BlockTurbo3_0`（**52 B/head = 3.25 bpw**: 2-bit Lloyd-Max + 1-bit QJL）, **`fwht_128_inplace`（128点高速アダマール変換）**, ブランチレス重心探索 | CPU/AVX-512 のみ。`gfx1101` GPU HIP カーネル未実装 | **Wave32 レジスタ完結 FWHT（0 B LDS, ~28 cycle）**により、① **1M コンテキスト Global KV = `2.64 GiB`**（0-SSD）と ② **`KLDQ-v5` Hadamard 回転量子化**を同時実現 |

---

## 2. W28A — 実務エージェントの信頼性と速度を同時に跳ね上げる「制約付き投機生成（Grammar + Fast-Forward）」

### 2.1 なぜローカル 30B が実務エージェント（OpenCode / Cline / Continue / MCP）で失敗するか
ローカル 30B モデルが実務コーディング・自動化でつまずく最大要因は、推論力不足よりも **① 不正な JSON / 閉じ括弧欠落 / ツール名ハルシネーション**、**② 定型ボイラープレート（`{"tool_calls":[{"name":"...","arguments":{`）の生成遅延** にある。

### 2.2 ゼロオーバーヘッド GPU 制約デコード＋Fast-Forward 設計
既存の `JsonFsmRollbackStack`（`glimmer_json_grammar_masker.hpp:721`）を核に、以下の 3 層で `glimmer_e2e_runner.cpp` へ統合する：

1. **GPU ビットマスク適用カーネル (`apply_vocab_bitmask_f32_kernel`, `< 15 us`)**:
   - `VocabBitmask202k`（`3,157 × uint64_t = 25,256 B`）を Pinned Host → GPU へ非同期 `hipMemcpyAsync`（PCIe 4.0 で `~1.5 us`）し、ターゲット `lm_head` 出力または `d_blogits_` に対して `mask_word & (1ULL << bit) == 0` のロジットを `-INFINITY` に設定。
   - **オーバーラップ実行:** GPU が 52 層の verify（`45.35 ms`）を走らせている間に、Ryzen 7 9700X CPU 側で次ステップの `build_allowed_token_mask`（コンテキスト非依存キャッシュ済みビットマスク＋動的状態遷移、`< 80 us`）を事前計算するため、**CPU マスク計算の壁時計オーバーヘッドは `0.00 ms`**。
2. **投機デコードとの完全整合（Rollback Stack 連携）**:
   - DFlash-2 が 16 トークン候補を生成した直後、CPU 側で `JsonFsmRollbackStack` を用いて候補列を検証・マスク補正（`M=16` で `< 20 us`）。
   - ターゲット verify で `L < 16` トークンが受理されたら `rollback(16 - L)` で O(1) 巻き戻し → ターゲットの確定トークン 1 個で `advance()`。**投機棄却が何度起きても JSON/ツール構文は 100% 厳密維持**。
3. **Fast-Forward Tokens（ゼロエントロピー確定トークンの一括スキップ）**:
   - JSON Schema / ツール定義（例：`{"name":"edit_file","arguments":{"path":"`）で **FSM の許容トークンが 1 個に一意確定する区間（`allowed_count == 1`）** を自動検出し、最大 `k` トークンを連結して **ドラフト呼出ゼロ＋ターゲットのバッチ検証（ミニ Prefill）1 回で一括確定**。
   - **期待効果:** 構造化 JSON / ツール呼出タスクで **構文エラー率 `0.0%`** かつ **実効生成速度 `1.5–2.5×`**。

---

## 3. W28B — 実務コーディング・マルチエージェント向け「マルチスロット Radix KV バンク & FIM 超低遅延」

### 3.1 現状の `--serve` ボトルネック（キャッシュスラッシング問題）
現行 `glimmer_e2e_runner.cpp` は単一の `PrefixKvCacheState` のみを持つため、実務で最も頻発する以下のパターンで毎回キャッシュが全破棄される：
- **パターン A:** メインチャット（32K リポジトリ文脈）の途中で IDE が FIM コード補完リクエスト（2K 文脈）を送る → 32K キャッシュが消滅し、次ターンで 45 秒の再 Prefill が発生。
- **パターン B:** エージェントが 2 つのサブタスク（例：調査＋編集）を交互に実行 → 毎ターン全再計算。

### 3.2 Pinned DDR5 RAM バックエンド付き「マルチスロット Radix KV バンク」設計
既存の [glimmer_prefix_radix_cache.hpp](../../engine/src/glimmer/glimmer_prefix_radix_cache.hpp)（`RadixPrefixCache`, 64-tok ページ, `O(1)` LRU, LoRA エポック保護）を実 KV データへ接続：

- **メモリ階層設計（0-SSD 厳守、32 GiB DDR5-5600 の空き ~18 GiB を活用）:**
  - **1 スロット（32K コンテキスト）の完全状態サイズ:**
    - 13 Global 層 KV（`Q4_0`）: `32,768 × 3,744 B = 117 MiB`（`Q8_0` なら `221 MiB`）
    - 39 SWA 層直近 2,048 トークンリング（FP16）: `39 × 2,048 × 2 × 2 × 128 × 2 B = 78 MiB`（リング末尾スナップショット）
    - **合計わずか `195 MiB / 32K セッション`（`Q4_0`）!!**
  - **Pinned DDR5 RAM に `4 GiB` 割り当てるだけで、32K セッションを最大 20 本同時保持可能！**
  - **復元時間:** `195 MiB / 24 GB/s`（PCIe 4.0 x16 非同期 DMA）= **`8.1 ms`!!**（32K 再 Prefill の `~45,000 ms` に対し **5,500× 高速**!!）
- **FIM（Fill-in-the-Middle）超低遅延エンドポイント (`/v1/completions` + `fim` プリセット):**
  - 編集中ファイルのプレフィックス（ファイル先頭〜カーソル前）を Radix スロットに保持し、差分 16–64 トークンのみ Prefill（`< 50 ms`）＋ W20 `M=1` GEMV / DFlash-2 で 32 トークン補完（`< 250 ms`）→ **ローカル 30B で実用リアルタイム IDE 補完（< 300 ms）** を達成。

---

## 4. W28C — 実用推論品質を底上げする「動的思考予算（Dynamic Thinking Budget）＋ 検証ループ ＋ 実務テレメトリ」

### 4.1 動的思考予算（`--effort` / `reasoning_effort` の厳密トークン制御）
- **現状の課題:** 推論モデルで単純な質問・ツール呼出に 2,000 トークン思考して遅延が爆発したり、逆に `max_tokens` 上限で思考途中に打ち切られて最終回答が空になる事故が起きる。
- **設計（ATEM Thought Budget Controller）:**
  - リクエストごとに `thinking_budget` を設定（`none=0`, `low=128`, `medium=512`, `high=2048`, `xhigh=8192`、または自動判定：`max_tokens` の最大 65%）。
  - 思考トークン数が `thinking_budget` に到達した時点で、**強制的に ATEM 思考終了トークン列を挿入（Fast-Forward 注入）**して確実に最終回答フェーズへ遷移させる（最終回答用の残余トークンを 100% 保証）。
  - **2 段階エスカレーション（Naïve Laddering for Coding Agents）:** ローカル検証器（ユニットテスト・コンパイラ・Linter）が `PASS` なら `low` 予算で即完了、`FAIL` 時のみエラーログを注入して `high` 予算へ自動昇格。平均レイテンシを 3× 削減しつつ実務コード成功率（Pass@1）を向上させる。

### 4.2 OpenAI 互換 `--serve` SSE の実務完全対応
OpenCode / Cline / Continue / Strata Desktop App がそのまま最高品質で動くように以下を統一仕様化：
- `delta.reasoning_content`（思考過程）と `delta.content`（最終回答）および `delta.tool_calls`（構造化ツール呼出）の厳密分離出力。
- `POST /v1/chat/completions` の `response_format`（`json_object` / `json_schema`）、`tools` / `tool_choice`、`reasoning_effort`、およびクライアント切断時の **即座のキャンセル（次 verify ラウンド前に安全中断・KV 整合保護）**。
- SSE 末尾チャンクに `usage.strata_metrics`（`prefill_tok_s`, `decode_tok_s`, `avg_accept`, `prefix_reuse_tokens`, `vram_used_mib`, `gpu_temp_c`, `gpu_power_w`, `est_jpy_per_1m_tok`）を添付し、デスクトップアプリと開発者がリアルタイムで性能・電気代（31 円/kWh）を可視化。

---

## 5. W26A + W27A 共通カーネル深掘り — Wave32 レジスタ完結 128点高速アダマール変換（`fwht_128_wave32`）

**最大の発見（速度・1M コンテキスト・品質を 1 つの SSOT プリミティブで貫く設計）:**
[glimmer_turboquant_kv.hpp](../../engine/src/glimmer/glimmer_turboquant_kv.hpp) の `fwht_128_inplace`（`D=128`, 896 ops）は、RX 7800 XT の **Wave32（32 lane × 4 float/lane = 128 要素）** に完璧に一致する！

```cpp
// Wave32 128-point Fast Walsh-Hadamard Transform (0 B LDS, 0 barriers, ~28 cycles!)
// Each lane l in [0..31] holds v[0..3] = elements {4*l + 0, 4*l + 1, 4*l + 2, 4*l + 3}.
// Stage 1-2 (stride 1, 2): pure in-register 4-element butterfly (8 v_add/sub_f32, 0 shfl)
// Stage 3-7 (stride 4, 8, 16, 32, 64): 5x __shfl_xor(v[j], 1<<s, 32) across lanes (s=0..4)
// Normalization: multiply by 1/sqrt(128) = 0.08838834764831845f
```

### この 1 つの SSOT 関数（`glimmer_device_common.cuh` に配置）が解放する 3 大ブレイクスルー：
1. **GPU TurboQuant 3.25 bpw（1M コンテキスト = `2.64 GiB`）:**
   - Global KV 保存時に 1 Wave32 = 1 KV ヘッド（128 次元）を `~28 cycle` で `rotate_forward_128` ＋ 2-bit Lloyd-Max 量子化 ＋ `qjl_project_forward_128` ＋ 1-bit 符号パック（52 B/head）まで **LDS 0 B・スピル 0 B** で完結。
   - Attention 計算時はクエリ `Q` 側を 1 回だけ `rotate_forward_128(Q)` ＆ `qjl_project_forward_128(Q)` すれば、全 1M トークンの `K` に対して **逆変換なしで直接 2-bit 内積＋1-bit QJL 内積（`__popc(q_sign ^ k_sign)`）** が可能！
2. **`KLDQ-v5` オンライン Hadamard 回転（QuaRot / SpinQuant 品質回復）:**
   - `H = 6,656 = 52 × 128`（完全に 128 で割り切れる！）、`I = 19,968 = 156 × 128`（完全に 128 で割り切れる！）。
   - RMSNorm 直後の融合カーネル内で `fwht_128_wave32` を適用（`52` または `156` Wave32 = 全 60 CU 飽和、`~5 us/層`）し、重み側へ直交変換を事前融合することで、**外れ値を数学的無損失で消滅させ、Mean KL を `0.0309 → < 0.012`（2.5× 改善）** へ引き上げる。
3. **LUT-Free 3-bit/4-bit 量子化との相乗効果:**
   - Hadamard 回転後は重み分布が完全なガウス分布 `N(0, σ²)` に近づくため、複雑な非線形コードブック（`IQ3_S`/`IQ3_XXS` の 44% LDS バンク衝突源）が不要になり、**均一／対称 4-bit または 3-bit 算術展開（LDS バンク衝突 0.0%）** で `IQ3_S` 以上の品質と **`500 GB/s` 級の Verify 速度** を両立できる。

---

## 6. W23A カーネル深掘り — DFlash-2 `Q6_K` FR-Spec 語彙ショートリスト GPU 実装仕様

- **入力:** `d_w_q6k_rep16`（既存の Tile16 SOA `output.weight` を **そのまま流用、追加重み VRAM 0 B**！）、`d_shortlist_tile16_ids[N_tiles]`（`V_short = 16,384` の場合 `1,024` 個の Tile16 グループ ID = **僅か `4 KiB`!!**）、`slots_f16[15 × 6656]`。
- **なぜ Tile16 グループ単位のショートリストが最強か:**
  - `output.weight` は既に 16 行単位の Tile16 SOA（`3,360 B/tile`）でパック済み。
  - **案 A（0 B 追加 VRAM・オフライン行再配置なし）:** 頻度上位 16K–32K 語彙を含む Tile16 グループをそのまま参照、あるいは起動時に上位 `16,384` 語彙の `Q6_K` 行だけを集約した専用 `d_df2_lmhead_short_`（`16,384 × 26 × 210 B = 89.4 MiB`、または `Q4_K` 圧縮なら **`61.3 MiB`**）を 1 回だけ生成。
  - **計算時間:** `61.3 MiB / 540 GB/s = 0.11 ms`（実効 `~0.25–0.35 ms/r`！） vs 現行 `2.21 ms/r` → **`-1.85〜-1.95 ms/r` 即削減**。
  - **さらに `d_blogits_`（`12.93 MiB`）書込も完全消滅:** 1,024 タイル × 16 行 = `16,384` 語彙を `gemm_wmma_q6k_lmhead_argmax_kernel` と同じタイル内 Top-16 リダクションで直接 `df2_.d_top16_v` / `df2_.d_top16_i` へ出力！

---

## 7. 全体統合優先順位（実務 ROI × 速度 × 品質 マトリクス）

| 順位 | Wave | 対象 | 速度効果 | 品質・実務効果 | 工数 / リスク | 先行 Lean 4 定理 |
|---:|---|---|---|---|---|---|
| **1** | **W23A** | DFlash-2 `FR-Spec` 16K 語彙ショートリスト `lm_head` | Draft `7.55 → ~5.7 ms/r` (`-1.85 ms/r`) | `ΔKLD = 0.000000`（完全無劣化） | 小 / 低（既存 `lmhead` 資産活用） | `w23a_frspec_shortlist_exact_target` |
| **2** | **W28A** | `JsonFsmRollbackStack` ライブ GPU 配線＋Fast-Forward | JSON/Tool 出力 **`1.5–2.5×`** | **JSON/Tool-Call 構文エラー 0%** | 中 / 低（FSM・ロールバック実装済） | `w28a_grammar_rollback_and_ff_sound` |
| **3** | **W28B** | マルチスロット Radix KV バンク（Pinned DDR5）＋FIM | 32K 切替 TTFT **`45s → <100 ms`** | IDE 補完 `<300 ms`・並列エージェント対応 | 中 / 低（`RadixPrefixCache` 実装済） | `w28b_radix_multislot_vram_ram_budget` |
| **4** | **W28C** | 動的思考予算（`--effort` 強制終了注入）＋SSE 拡張 | 無駄思考 3× 削減・タイムアウト 0 | 回答途切れ 0%・OpenCode/Cline 完全対応 | 小 / 低 | `w28c_thinking_budget_termination` |
| **5** | **W23B / W18** | `ZeTree` (`M=16`) 実測 ＋ W18 候補源選択 ＋ `M=32` 検証 | 投機 Decode `120–192 → 250–400+ tok/s` | ターゲット完全検証で品質不変 | 中 / 中 | `w23b_tree_and_m32_mask_invariants` |
| **6** | **W26A** | `fwht_128_wave32`（SSOT）＋ GPU TurboQuant 3.25b ＋ `kMaxContext=1M` | 1M KV `2.64 GiB`（0-SSD）＋ `SK=16/32` | 32K/256K/1M Needle 3/3 | 中 / 中 | `w26a_fwht128_wave32_and_1m_budget` |
| **7** | **W25A / W24C** | `PF128` Packed `half2`＋2重バッファ ＋ `M=1` `nt_ld<true>` | Prefill `703 → 1,000 tok/s`, AR `33.6 → 39 tok/s` | `ΔKLD ≤ 0.001` | 中 / 中 | `w25a_pf128_half2_doublebuf_lds_fit` |
| **8** | **W27A / W24B** | `KLDQ-v5`（`fwht_128` Hadamard 回転＋LUT-Free 量子化） | Verify `45.3 → 26–30 ms/r`（バンク衝突 0%） | **Mean KL `2.5×` 改善**（推論・日本語向上） | 大 / 中 | `w27a_hadamard_orthogonality_and_0bc` |

---

## 8. 品質・実務検証ゲート（実装着手時の必須条件）

1. **実行一致とタスク実力の分離:** すべての高速化は `ΔKLD ≤ 0.006`・8K/32K/256K Needle 3/3・`Max Scratch_Size = 0 B`・`SWAP = (0, 0)` を必須ゲートとし、実務品質（JSON/Tool-Call 100% 適合、FIM 補完精度、日本語・コード・日付/在庫推論のホールドアウト正答率）を独立計測する。
2. **共通化 SSOT 維持:** `fwht_128_wave32` は [glimmer_device_common.cuh](../../engine/src/glimmer/hip/glimmer_device_common.cuh) へ単一配置し、`check_kernel_dedup.py` および `--check-env-hygiene` の **0 違反** を永続維持する。
3. **Lean 4 先行証明:** 各 Wave 実装前に [StrataOptProofs.lean](../../proofs/lean/StrataOptProofs.lean) へ不変条件定理を追加・PASS（`0 sorry / 0 axiom / 0 warnings`）させる。

---

## 9. 敵対的レビュー（W23 + W28 設計の 6 大落とし穴と事前対策）

実装前に主要前提を厳しく検証し、失敗リスクが高い 6 点と設計修正を確定した。

| # | 対象 Wave | 敵対的指摘（壊れる条件・見落とし） | 設計修正（安全な回避策） |
|---:|---|---|---|
| **1** | **W23A (`FR-Spec` 16K)** | 英語偏重の 16K ショートリストにすると **日本語 UTF-8・希少コード識別子が脱落し、受理率 `avg_accept` が低下**。1 トークン受理減（`-7.5 ms/r` 相当）で `-1.85 ms/r` の短縮が完全に吹き飛ぶ。 | **32K バランス語彙（英/コード 16K + 日本語 12K + JSON/記号 4K）＋ 現プロンプト内ユニーク語彙の動的追加**を採用。日本語・コード・英語の 3 群で `avg_accept` 低下 `> 2%` なら即リジェクト。 |
| **2** | **W28A (Grammar + Fast-Forward)** | DFlash-2 はターゲット隠れ状態タップ（`d_btaps_f16_`）依存の非因果拡散ドラフタ。Fast-Forward トークンをターゲット未実行で注入すると DFlash-2 の KV/タップがズレて崩壊する。また `df2_topk16` 後にマスクすると全滅し得る。 | Fast-Forward 確定列は **ターゲット `forward_batched(M=k, capture_df2_taps=true)` 1 回で通してタップ・KV を同期**。マスクは **ターゲット verify 必須＋ドラフトは `df2_topk16` 前のみ**（空集合時は未マスクへ安全フォールバック）。 |
| **3** | **W28B (Radix KV バンク)** | 32K セッションの末尾 SWA-2048 リングだけ保存しても、途中位置（例：20,000 トークン目）で分岐すると **39 層の SWA 状態が一致せず全無効化**される。 | **システムプロンプト／ターン境界ごとに SWA スナップショットを保持**。途中分岐時のみ分岐点直前 2,048 トークンを再計算（`~2.9s`、32K 全再計算比 15× 高速、ターン境界一致時は `8.1 ms`）。 |
| **4** | **W27A (`KLDQ-v5` Hadamard 回転)** | 残差ストリーム `x` を直接回転（`x → Qx`）すると、**既存の学習済み DFlash-2 ドラフタ（`d_btaps_f16_`）と既存 LoRA の入力空間が破壊され、受理率が 0 に崩壊**する。 | **RMSNorm 直後・線形層入力側のみのブロック 128 Hadamard 回転**（`W' = W·H_128`, 残差 `x`・`d_btaps_f16_`・`token_embd`・LoRA 入力は非回転のまま維持）とする。既存 DFlash-2 / LoRA と **再学習ゼロで 100% 互換**。 |
| **5** | **W25B (SB-256 INT8 Prefill)** | `IQ3_S` の `ib32` スケール（`1..31`）を重み（`1..15`）へ直接掛けると `465 > 127` で **int8 オーバーフロー**し、256 単位活性化量子化で `ΔKLD > 0.006` 悪化リスクが高い。 | 現行 `KLDQ-v4` では **W25A（`PF128` FP16 `half2`＋2 重バッファ、`ΔKLD=0`）を最優先**。`SB-256 INT8` は Hadamard 回転で外れ値を平坦化した `KLDQ-v5` 前提（または 2 の冪乗シフト量子化）に限定。 |
| **6** | **W28C (動的思考予算)** | 思考トークン上限で計算の途中に機械的に `</thought>` を打ち切ると、結論が破綻・不完全になりやすい。 | 予算の **90% 到達時にソフト収束キュー**を挿入し、**100% でハード `</thought>` 注入**の 2 段階制御にして回答の完結性を保つ。 |


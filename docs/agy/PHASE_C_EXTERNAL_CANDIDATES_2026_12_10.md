# Qwen4 / `strata-mix` 部品・手法の候補リスト（2026-12-10 確認・保存正本）

- **記録日**: `2026-12-10`
- **進め方**: 優先順位は prefill 系の **`1 → 4 → 2 → 9`**。これらは **Phase C（Wave 8–11 設計）の候補アーム**として扱い、各項目とも**同条件 A/B の実測アームを作ってから採否を判定**する。
- **前提注意**: 本リストの解説・数値はすべて参考程度とする。採用可否は実機での同条件 A/B と既存ゲート（bit-exact / ΔKLD）で判定し、著者申告の数値をそのまま前提にしないこと。

---

## 厳守すべき 3 つの適用前提

1. **VRAM / 0-SSD 厳守**: 項目 1 の動的 ubatch 等で空き VRAM を攻める際も、Headless `15,872 MiB` / Win11 `14,848 MiB` 上限と `pswpin` / `pswpout` / `pgmajfault` 増分 `0` を絶対に割らないこと。
2. **`MIX1` 適用面の明確化**: 項目 1・4 の GEMM / Triton 案は IQ4/W4A16 量子化そのものではなく、**「`MIX1`（FWHT128+L=12）復号後の prefill 側 FP16/BF16 GEMM（`M > 5`）」**への適用を前提に検討すること。
3. **`gfx1100 → gfx1101` 再チューニング**: 項目 2・4・12 の 7900 XTX（`96 CU / 96 MB IC`）向けタイル・launch 設定はそのまま固定せず、**RX 7800 XT（`60 CU / 64 MB IC`）で必ず再スイープ**すること。

---

## 候補一覧（1〜12）

### 1. `freriadoc/Avalon`（優先度 1）
- **URL**: https://github.com/freriadoc/Avalon
- **要点**: 現行 `mix-s` の弱点は prefill（16K `1,788 t/s`）。移植候補は次の 3 点：
  - **動的 ubatch**: 空き VRAM をフェーズ間で貸し出し、その時の最大 ubatch を使う方式。Avalon では `-ub 9536 → 32768` 相当で prefill `+11〜20%`。
  - **Qwen4 形状向け FP16 prompt カーネル**: `ik_llama` 系の `IQ4_K`/`IQ5_K`/`IQ6_K` と併せて導入されたもの。
  - **GDN linear-attention のカーネル融合**: 起動回数 `53 → 39`。
- **対象外 / 補足**: expert prefetch / Hosted MoE / RAM arena は `mix-s` では全エキスパート VRAM 常駐のため対象なし。MTP 適応は `--spec auto` 実装済みで、Avalon のコストモデル分のみ未導入。

### 2. `nasone32/llama.cpp-RDNA3-7900xtx-opt`（優先度 3）
- **URL**: https://github.com/nasone32/llama.cpp-RDNA3-7900xtx-opt
- **要点**: RDNA3/3.5 向けカーネルチューニング集（flash-attention / `TOP_K` wave32-native / MMQ / MMVQ / GDN / routed MoE）＋ RDNA Boost パッチ系列。`gfx1100` 実測、`gfx1101` は同族。
- **補足**: 同梱の MoE expert cache は作者自身が prefill 低下を理由に無効化して使用しており、価値はカーネルチューニング側。

### 3. `warpfront/hipfire`
- **URL**: https://github.com/warpfront/hipfire
- **要点**: `gfx1100` ネイティブ HIP エンジン。価値は主に**失敗知識**：ROCm 7.2 の誤コンパイル 3 件（`__restrict__`、大 LDS + `launch_bounds` でブロック欠落、FP16 dequant の `sc`/`zp` を FP32 に保たないと argmax が反転）の修正が PR #28 に記録。現行 ROCm 10.2 で再現するかは未確認、チェックリストとして使う。

### 4. `vllm-project/vllm` PR #40977（優先度 2）
- **URL**: https://github.com/vllm-project/vllm/pull/40977
- **要点**: AMD 投稿・マージ済み。`M <= 5` は HIP skinny GEMM / `M > 5` は Triton fused dequant へ振り分ける Hybrid W4A16（`gfx11`/`12` 対応、チューニング実測は `gfx1151`/`gfx1201` 中心）。
- **RDNA3 実測トリック 2 点（`JartX/vllm` 側コミット）**:
  - WMMA v4 タイル `64×32`（wave あたり `2 wmma/K-iter`）
  - ROCm の `InstCombine` が `v_dot2_f32_bf16` を畳んで消す問題を **`union` + ポインタキャスト** で回避（7900 XTX 実測）

### 5. `0xE2E/qwen4-engine`
- **URL**: https://github.com/0xE2E/qwen4-engine
- **要点**: Qwen4 専用エンジン（CUDA、RTX 5080 Laptop 16 GB で decode `164 t/s`・prefill 約 `4,800 t/s`、12/4 公開、著者申告・第三者未検証）。copy drafting は Strata の Auto-SAM / ngram と同系で新規性は低め。**全最適化 OFF と bit-identical な `exact` プロファイルの設計**は参照可。

### 6. `Dankpaws/DankAttn`
- **URL**: https://github.com/Dankpaws/DankAttn
- **要点**: Metal/M5 の Qwen4 エンジン。DFlash2 selector の Gumbel ノイズ結合（投機 `+16.6%`）は `T > 0` サンプリング時の話で greedy には無関係。QSA block select の GPU 全体への分散は `512K〜1M` 文脈向け（1M で `74 → 94 t/s`）。

### 7. `satellitedown/qwengine`
- **URL**: https://github.com/satellitedown/qwengine
- **要点**: Qwen4 専用 CUDA/Blackwell（NVFP4）。DFlash2 / MTP / prompt-lookup の 3 ドラフタをコストモデルで統合選択、expert dedup の `T=1..8` ダブルバッファ。Blackwell 固有部分は対象外、**統合コストモデルのみ**参照。

### 8. `ddk103/strata-ddkRDNA3`
- **URL**: http://githot.net/projects/ddk103/strata-ddkRDNA3
- **要点**: `gfx1100` 向け Strata フォーク。ただしベースは旧 `0.1.49.1`、検証は Windows/HIP・1 構成のみ（対象モデルも Flash-Next）。スイッチの効く/効かない findings は現行エンジン（`0.2.x` / `mix`）への適用を要検証、参照扱い。

### 9. `apollosenvy/kernel-anvil`（優先度 4）
- **URL**: https://github.com/apollosenvy/kernel-anvil
- **要点**: 形状別カーネル自動チューニング：モデルの `(量子化種, N, K)` 形状ごとに `nwarps` / `rows_per_block` を実機プロファイルして設定化。公称 `2.25x` は基準 `12 t/s` が異常に低く割り引くこと。仕組み自体は**「`MIX1` GEMV の形状別 launch 設定の自動探索」**として移植可能。

### 10. `lxe/inference-optimization`
- **URL**: https://github.com/lxe/inference-optimization
- **要点**: CC0-1.0、手法 798 件・成功/失敗込みのカタログ。`gfx11`/`12` 系＋Strata 由来の 58 件を抽出済み：`docs/research/lxe-inference-optimization-extract-2026-12-10.md`（commit `4424503`）。大半は NVIDIA / `gfx942` 向けで、使うのはこの抽出分のみ。

### 11. SILVERTHRONE32 RDNA3 INT4 WMMA レポート
- **URL**: https://sachinmahesh.com/rdna3-int4-report.pdf
- **要点**: `llama.cpp` を `iu8` 経由でなく `v_wmma_i32_16x16x16_iu4` 直接実行（`iu8` の 2 倍レート）＋ block-Hadamard 回転 GPTQ。量子化自体がモデル差し替え（KL `0.024`）になるため対象はカーネル実行方式のみ。decode のカーネル起動 `847 → 236` 回の削減は項目 1 の融合と同系。

### 12. `llamaperf.com` RX 7900 XTX 実測レポート集
- **URL**: https://llamaperf.com/gpu/rx-7900-xtx/reports?sort=fastest-pp
- **要点**: リポジトリではなくユーザー実測のデータベース。Qwen4 で二枚構成 decode 約 `277 t/s` / prefill 約 `8,400 t/s` の報告（`IQ3_S`、INT8 KV、MTP 1207 + `suffix-v3` drafting、全エキスパート VRAM 常駐）があり、`suffix` drafting が追加ドラフタ手法として記録されている。

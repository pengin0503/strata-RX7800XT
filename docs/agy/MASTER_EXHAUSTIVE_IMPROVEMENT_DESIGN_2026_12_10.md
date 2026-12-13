# `Qwen4-35B-A3B-mix-s` 全層網羅・最終改善カタログ & 敵対的レビュー正本（`累計 ΔKLD <= 0.01` 暫定緩和版）

- **作成日**: `2026-12-10`
- **基準 HEAD**: `7ca5a29e0`（`rx7800xt-opt`）
- **ユーザー暫定品質ゲート**: **累積 `ΔKLD <= ~0.01`（固定 `exact` 基準比）**。ただし KLD 予算は費用対効果（`ΔKLD` あたりの速度/品質ゲイン）で厳格配分し、ハード不変条件（`0-SSD`, `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, MAD1 密重み再量子化禁止）は維持する。
- **ステータス**: **完全調査・設計・敵対的レビュー記録（実装前正本）**

---

## 1. `累計 ΔKLD <= 0.01` 緩和で新たに解禁・再評価される施策

| # | 施策 | 実測 / 推定 `ΔKLD` | 期待効果 | 敵対的レビュー（注意点・条件） |
| :---: | --- | :---: | --- | --- |
| **A1** | **`STRATA_MIX_PF_WMMA_ROUTER=1` 維持** | `0.00471` | 16K Prefill **`+155 tok/s`** | 予算 `0.01` の約半分を消費。残枠 `~0.0053` を他施策へ厳格配分する |
| **A2** | **`--kv q4_0` 全層 VRAM 256K モード**（`1,440 MiB`） | `0.000105` (4K 実測) | **Display `15,360 MiB` のまま 256K が 10/10 層 100% VRAM 常駐**（256K Prefill `749 → 1,100+ tok/s`, Decode `140+`） | **要検証**: 4K での KLD を 256K へ外挿禁止。必ず **256K 正式 Needle 3/3** を実測してから採否判定 |
| **A3** | **`STRATA_ATTN_RDNA3_DPP=1`（既存バイナリ内蔵・未試験！）** | `0.000171` (Win11 実測) | `qsa_decode_attn.cu:1119` に実装済の RDNA3 Wave32 DPP NC=4 カーネル。**コード変更 0 で即時 A/B 可能** | `STRATA_Q8_WAVE`/`STRATA_DP4A_K_USE_DSY` は `q4lite` IQ3_XXS 専用のため対象外；`ATTN_RDNA3_DPP` のみ `strata-mix` に効く |
| **A4** | **Prefill 中間バッファの BF16 化（`f32_to_f16` 削減）** | `~0.001–0.002` 推定 | `mix_f32_to_f16`（`378 ms`）削減＋Prefill スクラッチ VRAM 半減（96K/192K で大 chunk 解禁） | **絶対禁止**: `p_h`（HC 残差）や `p_gu`（SwiGLU 前）に **FP16 は使わない**（>65,504 で `Inf/NaN`）。必ず **BF16** または正規化後出力に限定 |
| **A5** | **変わらず永久 Dead End（`0.01` でも不可）** | `0.019–0.228` | `dense_i8/q5/q4`, `lmhead_q4`, `STRATA_HC_Q8=1`, `STRATA_KV_FP8=1` | すべて `0.01` の 2〜22 倍超過またはハード不変条件違反のため永久除外 |

---

## 2. 未着手の高インパクト改善（カーネル・アーキテクチャ・UX・OS 全層網羅）

### 2.1 GPU カーネル層（`rocprofv3` 残余ホットスポット全潰し）
1. **`conv_l2_kernel` の時間軸タイリング化（16K Prefill `373 ms` → `~85 ms`, `-288 ms` 狙い）**
   - **原因特定済**: [q4_gdn.cu](../../engine/src/q4lite/q4_gdn.cu#L184) は `dim3(N, C/S)` で 1 トークン = 1 ブロック起動するため、`conv1d(k=4)` で `qkv` を **4 倍重複読込**（メモリ帯域の 1/6 しか出ていない）。`prefill/kernels.cu:3487` と同様の `CONV_TILE` 時間軸タイリング版を `mix` 側へ導入すれば `ΔKLD = 0.000` で `-250〜290 ms` 短縮。
2. **`bm64<B>` MoE Prefill WMMA の `bits=2/3/4` テンプレート分割（`1,354 ms` → `~950 ms` 狙い）**
   - 現行 `VGPR=236`＋`34.8 KiB` LDS で `1 WG/CU` 張り付き。`template <int B>` 分割＋`#pragma unroll 2` で **`VGPR <= 192` と `32.0 KiB` XOR スウィズル LDS の同時達成**により `2 WG/CU` 化（`16K 2,687 → 3,000+ tok/s` の本命）。
3. **1M `ix_pooled` の INT8 / 4-bit 圧縮（`LeanSparse`, `1,280 MiB → ~170–320 MiB`）**
   - 1M + MTP 時のエキスパート VRAM 常駐率を `97.3% → 100.0%` へ回復しつつ、実充填 1M 時の `block_scores`（`+2.37 ms/round`）を **4〜8 倍高速化**。
4. **Decode `moe_dedup_gate_up<4>`（`VGPR=152`）& `moe_dedup_down<4>`（`VGPR=150`）の `<= 128 VGPR` 化**
   - 10 → 12 waves/SIMD 化で残余 4–6% の帯域ギャップを詰める。
5. **長文 `phase-aliased-vram-lending`**
   - 長文 Prefill 中のみ `lm_head`（`508 MiB`）＋MTP（`455 MiB`）≒ `963 MiB` を一時貸し出し、256K/512K の `chunk` サイズと VRAM KV 層数を引き上げ。

### 2.2 実用体験・マルチターン・起動速度層（これまで完全未着手だった最大ギャップ）
6. **常駐 `--serve` モード＋厳密プレフィックス再利用 `RESUME n`＋GDN ターン・チェックポイント**
   - 現行 `strata-mix` は 1 ショット CLI のため、マルチターン会話で毎ターン「1.7 秒再ロード＋全履歴再 Prefill」が発生。
   - **GDN 30 層は破壊的再帰状態（`61.4 MiB`）のため、純 Transformer のように KV 切り詰めだけではロールバック不可**。ターン境界ごとに GDN 状態 `61.4 MiB` を DDR5 RAM へスナップショット保存（10 ターン = `614 MiB` RAM）すれば、編集・再生成時も完全整合しつつ **Turn 2〜20 の TTFT を `19〜350 秒 → < 50 ms`（400〜7,000 倍）** へ短縮。
7. **モデル起動時 `hipMemcpy` 20,480 回の層単位スラブ結合**
   - `rocprofv3` で捕捉した起動時 `__amd_rocclr_copyBuffer` `21,286` 回（`243.9 ms`）を 40 回の層単位連続転送へまとめ、コールド起動を `1.70 s → ~0.5 s` へ短縮。
8. **リアルタイム・トークンストリーミング & JSON/GBNF 文法制約デコード**
   - GPU Top-256 候補の CPU 側マスク（`< 5 µs`）で Tool Call / JSON スキーマ適合率 **`100.0%`** を保証。

### 2.3 品質・サンプリング・投機ドラフタ層
9. **`min-p` / `top-p` / `temperature` / `repeat_penalty` / DRY + ロスレス Rejection Sampling**（`argmax` 固定脱却、`T > 0`＋MTP でも分布歪み 0）。
10. **`suffix-v3` 複合ドラフタ＋移動平均受理率 $\hat{\alpha}$ 連動の動的 `K = 1..3`**（Tree-Verify は GDN 30 層状態フォーク不適のため見送り確定）。
11. **`<think>` 自己反復ループ検知＆自然な `\n</think>\n` 注入**（`thinking_budget_v2.py` 統合）。
12. **言語自動ゲート LoRA（`--lora-auto-lang`）＋`M9` 6 軸 `scale` スイープ**（日本語最高品質＋純英語/コード副作用 0・速度 `+4.6%` 回復）。
13. **YaRN RoPE（`--yarn-orig-ctx 262144`）配線**（512K / 1M の実質品質解禁）。

### 2.4 CPU（Ryzen 7 9700X）& ROCm 10.2 / Linux OS 層
14. **ビルド不要の即時 A/B 群**：`pp_power_profile_mode = 5`（`COMPUTE`、終了時自動復元）、`iommu=pt`（PCIe DMA / Hybrid KV 遅延削減）、ROCm ランタイム変数（`HIP_FORCE_DEV_KERNARG=1`, `HSA_NO_SCRATCH_RECLAIM=1`, `HSA_ENABLE_SDMA=0|1`, `HSA_ENABLE_INTERRUPT=0` ※電力監視必須）。
15. **CPU ビルド `-march=znver5`（AVX-512）＋`PleTable` `_mm_prefetch`・物理 8 コア並列化＋`taskset -c 0-7`**（注：本カーネルは `CONFIG_READ_ONLY_THP_FOR_FS=n` のためファイル `mmap` への `MADV_HUGEPAGE` は無効；HugePages を使う場合は匿名 RAM コピー `--ple-io ram` が必要）。
16. **リンク時 `-Wl,--enable-new-dtags`（`DT_RUNPATH` 化）**：システム `/opt/rocm` 無改変で `~/strata-rocm-overlay/lib` の単体 `.so` A/B を可能化。
17. **（任意・ハードウェア）9700X iGPU ケーブル差替 Headless（`+512 MiB` → `15,872 MiB`）**：デスクトップコンポジタ競合排除＋256K `k8v4` 100% VRAM / 1M+MTP 100% エキスパート VRAM。

---

## 3. 統合敵対的レビュー（全 17 項目に対するレッドチーム検証）

| リスク項目 | 重大度 | 技術的根拠と回避策 |
| --- | :---: | --- |
| **1. 512K/1M `pos=15` 速度の誤認** | **P0** | 充填時 1M は `ix_pooled` 走査＋PCIe 疎読込で **`~70–88 tok/s`** が実力。台帳で `alloc/smoke` と `filled` を厳格分離 |
| **2. YaRN 未配線での 512K/1M 崩壊** | **P0** | 256K 超は必ず `--yarn-orig-ctx 262144` を配線＋バイリンガル Needle 3/3 で検証 |
| **3. 累積 `ΔKLD` の未測定ドリフト** | **P0** | 逐次比ではなく **固定 `exact`（全 OFF）に対する一括累積 `ΔKLD <= 0.01`** を毎回計測。`n4` カーネルも opt-in 化必須 |
| **4. 256K `--kv q4_0` の外挿リスク** | **P1** | 4K `0.000105` を 256K に外挿せず、256K Needle 3/3 実測で採否判定 |
| **5. `p_h`/`p_gu` FP16 化による `NaN`** | **P1** | FP16 最大値 65,504 を超える外れ値あり。BF16 のみ許可（FP16 厳禁） |
| **6. `MADV_HUGEPAGE` on ext4 mmap 空振り** | **P1** | `CONFIG_READ_ONLY_THP_FOR_FS=n` 実機確認済。匿名 RAM 化しない限り効果ゼロ |
| **7. GDN 30 層の編集時ロールバック不可** | **P1** | `--serve RESUME n` は厳密プレフィックス延長専用、編集対応にはターン毎の GDN `61.4 MiB` RAM チェックポイント必須 |
| **8. Avalon `auto` 下限 `128` OOM 穴** | **P1** | `headroom < ws(128)` 時の `64 / 32` フォールバック＋警告出力を追加 |
| **9. `prefill_chunks` LoRA FP16 `z` 精度差** | **P1** | Decode（FP32 `z`）とのパリティテストを実施して誤差上限を確認 |
| **10. `HSA_ENABLE_INTERRUPT=0` 電力増** | **P2** | CPU 1 コア 100% で `+15–20 W` 消費。`tok/s` と `tok/J` の両方で判定 |

---

## 4. 結論：これ以上大きな未探索領域は残っていないか？
GPU カーネル（Prefill/Decode/Long-Ctx）・数値精度（`ΔKLD <= 0.01`）・サンプリング/思考/文法・LoRA・マルチターン/起動・CPU キャッシュ/SIMD・ROCm 10.2/Linux カーネルの **全 7 層を実測ベースで網羅完了**。残る未知数は「実装後の実機 1 変数 A/B 計測値」のみであり、設計・調査フェーズとしては完全な網羅状態に到達した。

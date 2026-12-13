# Exact プロファイル & 3 ドラフタ統合・T=1..8 Expert Dedup 拡張メモ（項目 5 / 6 / 7 / 12）

- **最終更新**: `2026-12-10`
- **参照元**: [`0xE2E/qwen4-engine`](https://github.com/0xE2E/qwen4-engine), [`Dankpaws/DankAttn`](https://github.com/Dankpaws/DankAttn), [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine), [`llamaperf.com` RX 7900 XTX Reports](https://llamaperf.com/gpu/rx-7900-xtx/reports?sort=fastest-pp)

## 1. Bit-Identical `exact` リファレンスプロファイル（項目 5 `0xE2E/qwen4-engine` 由来）

最適化アームを増やすほど「どの変更が `ΔKLD` やトークン不一致を引き起こしたか」の切り分けが難しくなる。A/B ゲート用に以下の **決定論リファレンス設定（`exact` プロファイル）** を基準点として持っておくと原因特定が劇的に速い：

- **固定条件**: `temperature = 0`（greedy）、投機復号 OFF、動的 `ubatch` OFF（固定チャンク）、GDN 融合 OFF、WMMA 最適化 OFF（FP32/hipBLASEx 基準）
- **用途**: 新規カーネル（Track 1 / 3 / 4）追加時に、`exact` プロファイルに対して `bit_exact_profile_verified` または `ΔKLD <= 0.001`（Gold）/ `<= 0.005`（Pass）を自動判定する。

## 2. 3 ドラフタ統合コストモデル & `suffix-v3`（項目 7 `qwengine`・項目 12 `llamaperf`）

- **対象 3 ドラフタ**:
  1. `suffix-v3` / Auto-SAM（プロンプト・直近出力の接尾辞一致、ドラフトコスト最小、コード・反復構造で高受理）
  2. `MTP`（`1207` 導入済み、日本語・一般会話の主力）
  3. `DFlash2`（長検証窓向け、低エントロピー帯で強い）
- **統合選択式**: 各ドラフタ $d \in \{\text{suffix}, \text{MTP}, \text{DFlash2}\}$ の移動平均受理率 $\hat{\alpha}_d$ と `rocm_verify_window_profiler.py` で実測した検証コスト $C_{\text{verify}}(K)$ から期待実効速度 $S_d(K, \hat{\alpha}_d)$ を毎ステップ評価し、最大のものへ自動切替する。
- **`DankAttn`（項目 6）の適用境界**: DFlash2 selector の Gumbel ノイズ結合（投機 `+16.6%` 報告）は **`temperature > 0` サンプリング時のみ有効**であり、`T = 0`（greedy）では無関係。また QSA block select 分散は 512K〜1M 文脈向けのため、RX 7800 XT 16 GiB の実用帯（〜256K）では低優先度。

## 3. `T=1..8` Expert Dedup ダブルバッファ（項目 7 `qwengine` → `gfx1101` 適用）

- 投機検証ステップ（`T = 2..8`）で複数トークンが同じ MoE エキスパートを選択した際、エキスパート重みロードを 1 回にまとめるだけでなく、**次エキスパートの非同期プリフェッチと現エキスパートの計算をダブルバッファ**する。
- `M15`（`unique_experts_touched_per_step`・`expert_load_gini_coeff`）で実際の重複率と偏りを測ってから、`64 MiB` MALL に収まるバッチサイズで A/B 検証する。

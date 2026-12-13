# Track 3 / 4 / 5 実装ブループリント: GDN 融合・MoE MMQ/Dedup・60-CU 自動チューナー

- **最終更新**: `2026-12-10`
- **対象ノード**: `N6_TRACK3_GDN_FUSION_CHUNKED`, `N7_TRACK4_MOE_MMQ_DEDUP`, `N8_TRACK5_60CU_AUTOTUNER`

---

## 1. Track 3: GDN 起動削減（`53 -> 39`）+ Chunked BF16 / Channels-Major

### 1.1 削減対象 14 カーネル起動の内訳（ターゲット: `gdn_chunk.cu`, `gdn_tc.cuh`, `gdn_wmma12.inc`）
1. **入力射影後処理の融合（-5 launches）**: `RMSNorm + QKV/gate split + short conv1d prep` を 1 カーネルへ統合。
2. **Conv1D + SiLU + Decay パラメータ計算の融合（-4 launches）**: `depthwise conv1d -> SiLU -> exp(-softplus(A)*dt)` をレジスタ経由で直結し、中間グローバルメモリの読み書きを排除。
3. **Chunk 状態更新 + 出力正規化の融合（-5 launches）**: `state_update + gated RMSNorm + residual add` を epilogue 融合。

### 1.2 Channels-Major レイアウト & Wave32 合体アクセス
- `gfx1101` の L1/L2 キャッシュラインは `128 B`（`32 × FP32` または `64 × BF16`）。
- 状態テンソルを `[batch, head, d_state, d_head]` の channels-major に揃えることで、Wave32 の 32 レーンが連続 `128 B` トランザクション（`global_load_b128`）で読み書きでき、非合体による帯域ロスを防ぐ。
- **品質ゲート**: `gdn_rec_parity.cu` で再帰版と Chunked BF16 版の誤差を確認し、最終的に `ΔKLD <= 0.005` を通過すること。

---

## 2. Track 4: MoE MMQ / Tiling + `T=1..8` エキスパート重複排除

### 2.1 `T=1..8`（投機復号検証窓・小バッチ）の Expert Dedup（ターゲット: `moe_fused.cu`, `moe_fused_iq.cu`, `mmq_resident_sort.hpp`, `expert_source.cpp`）
- 投機復号の検証ステップ（`T = 2..8` トークン同時検証）では、複数トークンが同一エキスパートを引く確率が高い。
- 事前ソート（`mmq_resident_sort.hpp`）で `(expert_id -> token_list)` にグループ化し、**1 回のエキスパート重みロードで該当全トークンをまとめて演算**する。
- **MALL 64 MiB 局所性チェック**:
  - 同一レイヤの活性エキスパート重みが `64 MiB` Infinity Cache（MALL）内に収まる順序でディスパッチすると、`gate_up` と `down` 間のキャッシュヒット率が向上する。

---

## 3. Track 5: 60-CU 形状別自動チューナー（`1.07 WG/CU` Tail Effect 解消）

### 3.1 問題の本質（`experts.gate_up` 等）
- RX 7800 XT は **`60 CU`（`30 WGP`）**。
- 2 の冪乗ベースの標準タイル分割で `64 WG` を発行すると、`64 / 60 = 1.07 WG/CU` となり、**2 波目で 4 CU だけ稼働し残り 56 CU が完全遊休**（実効利用率ほぼ半減）になる。

### 3.2 60-CU 波数最適化テーブル（ターゲット: `arch_defaults.cpp`, `hipblaslt_tuning.hpp`, `rocblas_tuning.hpp`）

| 元の Grid WG 数 | 波数（60 CU 基準） | 効率 | 改善アクション |
| --- | --- | --- | --- |
| `61 – 76` | `1.02 – 1.27`（最悪帯） | **低（約 51–63%）** | `BN` 半減または `Split-K = 2` で **`120` 付近（2.0 WG/CU）** へ引き上げ |
| `121 – 140` | `2.02 – 2.33`（次悪帯） | 中（約 67–78%） | `Split-K` 調整またはタイル幅変更で `120` または `180` へ寄せる |
| `60, 120, 180, 240, 300` | `1.0, 2.0, 3.0, 4.0, 5.0` | **最適（~100%）** | そのまま採用 |

### 3.3 検証手順
1. `bash tools/TUNE-HIPBLASLT-SAFE-LINUX.sh` で形状別最適カーネルを安全 VRAM 天井内で探索
2. `bash tools/BENCH-XESTRATA-MIX-S-AB.sh` で Code / JA 両方の Decode 改善を確認
3. `bash tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh` で 10 分連続熱ドリフト `<= 3%`・`0-SSD` を確認

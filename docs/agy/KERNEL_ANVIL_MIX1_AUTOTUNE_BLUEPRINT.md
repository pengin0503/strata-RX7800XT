# `kernel-anvil`（優先度 4 / 項目 9）→ `MIX1` 60-CU 形状別オートチューナー設計メモ

- **最終更新**: `2026-12-10`
- **参照元**: [`apollosenvy/kernel-anvil`](https://github.com/apollosenvy/kernel-anvil)（[r/ROCm 技術解説](https://www.reddit.com/r/ROCm/comments/1s7jgvl/kernelanvil_2x_decode_speedup_on_7900_xtx_by/)）
- **目的**: `Qwen4-35B-A3B-mix-s` の `(quant_kind, N, K)` 形状ごとに、`gfx1101`（60 CU / 30 WGP / Wave32 / 64 MiB MALL）で最適な起動構成（`nwarps`, `rows_per_block`, grid 分割）を実機プロファイルして **再コンパイル不要の JSON LUT** として適用する。
- **前提注意**: `kernel-anvil` 公称 2.25x（12→27 tok/s）は TurboQuant 込みの低い基準値を含むため数値自体は割り引くこと。価値は「1 秒未満の形状別実機スイープ＋起動時 JSON ロード」の仕組みにある。

## 1. 解決したい `gfx1101` 固有のボトルネック

- 固定の `(nwarps, rows_per_block)` を全層に使うと、`N=1024` の GQA 射影や `experts.gate_up`（64 WG 起動 → `64 / 60 = 1.07 WG/CU` で 2 波目に 56 CU が遊休する Tail Effect）と、大 `N` の密層とで最適構成が食い違う。
- `engine/src/mix/`（保護パス）は改変せず、**`engine/src/core/arch_defaults.cpp` および `engine/src/prefill/` 側の起動設定ルックアップ**として導入する（または保護パス変更が必要なら事前合意を取る）。

## 2. `gfx1101`（60 CU / 30 WGP）向け探索空間

| パラメータ | 候補値（Wave32 / 60 CU 向け） | 狙い |
| --- | --- | --- |
| `nwarps` | `2, 4, 8`（`64, 128, 256` threads/WG） | VGPR 圧迫による occupancy 低下と K 方向リダクション効率の均衡 |
| `rows_per_block` | `1, 2, 4, 8` | `grid_x = ceil(N / rows_per_block)` を **60 の倍数（60, 120, 180, 240）**に近づけて Tail Effect を解消 |
| `split_k`（K-heavy 層のみ） | `1, 2, 4` | `N` が小さく `K` が大きい down-proj 層で 60 CU を使い切る |

## 3. ボトルネック分類ヒューリスティック（`M7` / `M10` 連携）

1. **Tail-Effect 支配（`grid_x % 60` が 1〜20 かつ `grid_x < 180`）**: `rows_per_block` を半減または `split_k=2` を優先スイープ。
2. **VGPR / Occupancy 制限（`vgpr_count_max > 128` または `wg_per_cu < 2`）**: `nwarps` を下げて波面数を確保。
3. **帯域支配（`gddr6_effective_bw_gbs > 480 GB/s` かつ `GL2C` ヒット低）**: 128-bit (`b128`) コアレス維持のまま `rows_per_block` 拡大で入力ベクトル `x` の再利用を最大化。

## 4. ランタイム JSON LUT スキーマ案（再コンパイル不要）

```json
{
  "schema_version": "1.0.0",
  "arch": "gfx1101",
  "cu_count": 60,
  "rocm_version": "10.2",
  "model_signature": "qwen4-35b-a3b-mix-s",
  "shapes": {
    "MIX1_M1_N2048_K4096": { "nwarps": 4, "rows_per_block": 2, "split_k": 1, "measured_us": 18.4 },
    "MIX1_M1_N1024_K4096": { "nwarps": 4, "rows_per_block": 1, "split_k": 2, "measured_us": 12.1 }
  }
}
```

- 環境変数（例: `STRATA_GFX1101_SHAPE_LUT=configs/gfx1101_mix1_shape_lut.json`）で起動時に 1 回だけ読み込み、未登録形状は既存既定値へ安全フォールバックする。
- **採否ゲート**: 同条件 A/B（`M1` Code/JA decode + 16K prefill）で +1% 以上の実測改善、かつ `ΔKLD <= 0.005`・`0-SSD`・VRAM 上限厳守。

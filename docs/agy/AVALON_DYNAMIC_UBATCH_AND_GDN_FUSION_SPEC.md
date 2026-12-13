# Priority 1 (`freriadoc/Avalon`) 動的 `ubatch` & GDN 融合（53→39）詳細仕様（`gfx1101` 16 GiB）

- **最終更新**: `2026-12-10`
- **参照元**: [`freriadoc/Avalon`](https://github.com/freriadoc/Avalon)
- **狙い**: 現行 `mix-s` 最大の弱点である 16K prefill（`1,788.6 tok/s`）を、**OS 別 VRAM 安全天井と `0-SSD`（`pswpin/pswpout/pgmajfault == 0`）を一切割らずに**引き上げる。

## 1. フェーズ間空き VRAM 貸し出しによる動的 `ubatch`

Prefill フェーズと Decode フェーズではスクラッチ VRAM のピーク形状が異なる。Prefill 開始時に `M14`（`hipMemGetInfo` 境界スナップショット）で実空き VRAM を取得し、安全マージンを残した最大 `ubatch` を算出する：

```text
os_safe_cap_mib =
  ubuntu_2404_headless : 15360   (hard cap 15872)
  ubuntu_2404_display  : 14848   (hard cap 15360)
  windows_11_wddm      : 14336   (hard cap 14848)

fixed_resident_mib = vram_weights_mib (12738) + vram_kv_cache_mib + vram_lora_mib + runtime_reserve_mib (256)
avail_for_ubatch_mib = max(0, os_safe_cap_mib - fixed_resident_mib)
ubatch_tokens = clamp(floor(avail_for_ubatch_mib / per_token_prefill_scratch_mib), 128, 4096)
```

| コンテキスト長（`k8v4` `7.68 MiB/1K`） | KV 消費 | Display (`14,848`) での貸出可能余白 | Headless (`15,360`) での貸出可能余白 |
| --- | --- | --- | --- |
| `16K` | `123 MiB` | 約 `1,667 MiB`（大 `ubatch` 最速帯） | 約 `2,179 MiB` |
| `64K` | `492 MiB` | 約 `1,298 MiB` | 約 `1,810 MiB` |
| `192K` | `1,475 MiB` | 約 `315 MiB`（自動で小 `ubatch` へ縮退） | 約 `827 MiB` |
| `256K` | `1,966 MiB` | 非推奨（Headless 専用帯） | 約 `336 MiB`（安全クランプ） |

- **解放タイミング**: Prefill 完了 → Decode 遷移時に prefill スクラッチアリーナを解放（または再利用プールへ返却）し、`hipmalloc_stall_count == 0` を維持する。

## 2. GDN Linear-Attention 融合（起動回数 `53 → 39`）検証チェックリスト

- **対象ファイル**: `engine/src/prefill/gdn_chunk.cu`, `gdn_tc.cuh`, `gdn_wmma12.inc`（`engine/src/mix/` は非改変）
- **削減内訳**: 入力正規化＋QKV/gate split（`-5`）、depthwise conv1d＋SiLU＋decay（`-4`）、state update＋gated RMSNorm＋residual（`-5`）＝計 `-14 launches`
- **実測ゲート**:
  1. `gdn_rec_parity.cu` で再帰版との L2 誤差（`gdn_state_drift_l2`）を確認
  2. `M13`（`rocprofv3 --hip-trace --kernel-trace` 単発）で `gdn_launch_count` が実際に `53 -> 39` へ減ったことと `host_dispatch_gap_pct` の低下を確認
  3. `M1`（16K prefill + Code/JA decode）＋ `M2`（`ΔKLD <= 0.005`, Needle `3/3`）＋ `M5`（`0-SSD`）で採否判定

# Track 1 実装ブループリント: RDNA 3 (`gfx1101`) `64x32` WMMA Prefill GEMM + 動的 ubatch / Prefill Chunk

- **最終更新**: `2026-12-10`
- **対象ノード**: `N5_TRACK1_PREFILL_WMMA_LDS`（最優先・候補優先順位 `1 → 4 → 2 → 9`、目標: `16K prefill 1,788.6 -> >= 3,000 tok/s`, `ΔKLD <= 0.005`, `0-SSD`）
- **適用面の厳密定義**: 本設計は `IQ4`/`W4A16` 量子化そのものではなく、**「`MIX1`（FWHT128+L=12）復号後の prefill 側 FP16/BF16 GEMM（`M > 5`）」**への適用を前提とする（`M <= 5` は従来の HIP skinny GEMM / GEMV を維持、`M > 5` で WMMA / fused prefill GEMM へ振り分け）。
- **対象ファイル**: `engine/src/prefill/wmma_gemm.cu`, `wmma_gemm.h`, `gemm.cu`, `prefill.cpp`, `prefill_env_config.hpp`（保護パス `engine/src/mix/` は非改変）

---

## 1. `64x32x32` RDNA 3 WMMA タイル設計（Wave32 / 128 threads = 4 warps/WG）

### 1.1 スレッド・ワープ割り当て（`vllm` PR #40977 + `JartX/vllm` WMMA v4 参照、`gfx1101` 再スイープ前提）
- **Block / WG サイズ**: `128 threads`（`4 × Wave32`）
- **出力タイル**: `BM = 64`, `BN = 32`, `BK = 32`
- **ワープ分割**: `2 × 2`（各ワープが `32 × 16` の出力サブタイルを担当、`2 wmma / K-iter` × `BK=32` で `4 WMMA / K-step`）
  - アキュムレータ: 各ワープ `16 VGPRs`（**`f32` 固定**）
  - 総 VGPR 使用量目安: **`<= 80–96 VGPR/lane`**（スクラッチスピル `0` 厳守）
  - **注意**: `gfx1100`（96 CU / 96 MB IC）向け設定をそのまま固定せず、**RX 7800 XT（`60 CU / 64 MB IC`）で必ず再スイープ**する。

### 1.2 ダブルバッファ LDS レイアウト & バンクコンフリクト回避
- **RDNA 3 LDS**: `64 KiB / CU`（`128 KiB / WGP`）、32 バンク（4 B 幅）
- **パディング幅**: `BK_PAD = BK + 8 = 40 halfs`（`80 B = 20 banks`）
- **ダブルバッファ LDS 消費量**:
  - `A_lds[2][64][40]`（FP16） = `10,240 B`
  - `B_lds[2][32][40]`（FP16） = `5,120 B`
  - **合計**: **`15,360 B`（`15.0 KiB / WG`）** → `64 KiB / CU` に対して最大 **4 WG / CU（16 waves / CU）** が常駐可能
- **誤コンパイル対策（`hipfire` PR #28 + `JartX/vllm`）**:
  - 復号時のスケール `sc` / ゼロ点 `zp` は **FP32 のまま保持**して計算する（argmax 反転防止）
  - 大 LDS + `__launch_bounds__` 併用時のブロック欠落がないか全出力要素でパリティ検証する
  - `v_dot2_f32_bf16` 使用経路で `InstCombine` 畳み込みが発生する場合は **`union` + ポインタキャスト** で回避する

### 1.3 On-the-Fly レジスタ復号（VRAM 追加消費 `0 MiB`）
- `MIX1`（FWHT128+L=12）復号後の FP16/BF16 タイルを巨大バッファとして VRAM 展開せず、`global_load_b128` → レジスタ復号 → `B_lds` 格納で追加 VRAM を `0 MiB` に抑える。

---

## 2. 60-CU Grid 調整（Tail Effect 回避）
- `grid_x = ceil(N / 32)`, `grid_y = ceil(M / 64)`
- `grid_x × grid_y` が `61–76 WG`（`1.02–1.27 WG/CU`）の最悪帯に入る形状では、`Split-K = 2` または `BN = 16` へ切り替えて `120+ WG`（`>= 2.0 WG/CU`）へ引き上げる。

---

## 3. 16 GiB 動的 ubatch / Prefill Chunk 計算式（Avalon 方式 + 0-SSD 厳守）

空き VRAM をフェーズ間で貸し出し、その時点の最大 ubatch / prefill chunk を使う方式を **`prefill.cpp`** へ適用する。ただし **Headless `15,872 MiB`（安全天井 `15,360 MiB`）/ Display `15,360 MiB`（安全天井 `14,848 MiB`）/ Win11 `14,848 MiB`（安全天井 `14,336 MiB`）と `pswpin`/`pswpout`/`pgmajfault` 増分 `0` を絶対に割らないこと**：

```text
safe_ceiling_mib = (os_profile == "ubuntu_2404_headless") ? 15360 : 14848
kv_vram_mib      = (ctx_len / 1024.0) * 7.68   // k8v4 (192K=1474.6 MiB, 256K=1966.1 MiB)
headroom_mib     = safe_ceiling_mib - model_vram_mib - kv_vram_mib - fixed_scratch_mib
chunk_tokens     = clamp(floor(headroom_mib / per_token_act_mib), 128, 2048)
```

| コンテキスト長 | `k8v4` KV 消費 | 推奨 Chunk 上限目安（Display `14,848 MiB`） | 狙い |
| --- | --- | --- | --- |
| `<= 32K` | `<= 246 MiB` | `1024 – 2048` | WMMA 演算密度を最大化（`16K >= 3,000 tok/s`） |
| `64K – 128K` | `492 – 983 MiB` | `512 – 1024` | 速度とピーク VRAM の両立 |
| `192K – 256K` | `1,475 – 1,966 MiB` | `256 – 512`（動的クランプ） | `peak_vram <= safe_ceiling` と `0-SSD` を絶対維持 |

---

## 4. 検証ゲート（順序厳守・`exact` 基準比較）
1. **Bit-Exact / パリティ基準（`0xE2E/qwen4-engine` 参照）**: 全最適化 OFF の基準出力と `gemm_f32_parity.cu` / `gemm_bf16_parity.cu` で数値誤差・NaN 0 を確認
2. **ISA 監査**: `llvm-objdump -d --mcpu=gfx1101`（`scratch_store/load == 0`, `VGPR <= 96`, `ds_read_b128`, `v_wmma` / `v_dot2` 確認）
3. **同条件実測 A/B**: `bash tools/BENCH-XESTRATA-MIX-S-AB.sh`（Code / JA decode + 16K prefill）
4. **品質・長文脈・0-SSD ゲート**: `python3 tools/agy_kld_regression_guard.py`（`ΔKLD <= 0.005`）+ `bash tools/LINUX-LONGCTX-NEEDLE-BENCH.sh`（Needle `3/3`）+ `bash tools/ZERO-SPILL-AUDIT-LINUX.sh`（`pswpin == 0 && pswpout == 0 && pgmajfault == 0`）

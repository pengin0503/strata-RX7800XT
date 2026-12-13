# ROCm 10.2 (`Clang 24.0.0`) × `gfx1101`（RX 7800 XT）ISA・誤コンパイル監査チェックリスト

- **最終更新**: `2026-12-10`
- **対象**: `agy`（Neon）が Phase C（Track 1 / 3 / 4 / 5 / 8）のカーネル設計・実測チューニング時に参照する機械向け技術チェックリスト。

---

## 1. `gfx1101`（RDNA 3）ハードウェア定数（`gfx1100` との差異に注意）

| 項目 | RX 7800 XT (`gfx1101`) | 参考: 7900 XTX (`gfx1100`) | 設計上の意味 |
| --- | --- | --- | --- |
| **CU / WGP** | **`60 CU` / `30 WGP`** | `96 CU` / `48 WGP` | **`gfx1100` 向けタイル・launch 設定を流用固定せず必ず `60 CU` で再スイープすること**（`64 WG` = `1.07 WG/CU` の Tail Effect 回避） |
| **Wavefront** | `Wave32`（既定） | `Wave32` | RDNA 3 WMMA は Wave32 前提。`__AMDGCN_WAVEFRONT_SIZE == 32` |
| **LDS** | `128 KiB / WGP`（`64 KiB / CU`） | `128 KiB / WGP` | 32 バンク（4 B 幅）。FP16 タイルは `BK + 8`（例：`32 + 8 = 40 halfs`）パディングでバンクコンフリクト回避 |
| **VGPR** | `384 KiB / WGP`（`192 KiB / CU`） | `384 KiB / WGP` | 高占有率維持のため `<= 96 VGPR/lane`（最低 `<= 128`）を目安、スクラッチスピル `0` 必須 |
| **L2 / MALL** | `L2 4 MiB` / **`MALL 64 MiB`** | `L2 6 MiB` / `MALL 96 MiB` | MoE・KV ワーキングセットは 96 MB ではなく **`64 MiB` MALL** 基準で設計する |
| **WMMA / Dot 命令** | `v_wmma_f32_16x16x16_f16` / `bf16` / `v_dot2_f32_bf16` | 同左 | アキュムレータは必ず `f32`（`ΔKLD <= 0.005` 維持） |

---

## 2. ROCm 誤コンパイル & 最適化欠落チェックリスト（`hipfire` PR #28 + `JartX/vllm` 由来）

ROCm 7.2 で確認された既知の誤コンパイル 3 件および `InstCombine` 畳み込み問題が **ROCm 10.2（Clang 24.0.0）で再現しないか**を必ず逆アセンブル＋パリティで確認する：

1. **`__restrict__` 誤最適化（`hipfire` PR #28）**: ポインタ別名解析の誤爆による結果破損が起きていないか（疑わしい場合は `__restrict__` あり/なしで bit-exact 比較）。
2. **大 LDS + `__launch_bounds__` によるブロック欠落（`hipfire` PR #28）**: 大容量 LDS と `launch_bounds` を併用したカーネルで出力タイルの一部が欠落・0 埋めになっていないか（全出力要素のパリティ検証必須）。
3. **FP16 dequant の `sc`/`zp` 精度低下による argmax 反転（`hipfire` PR #28）**: 量子化スケール `sc` / ゼロ点 `zp` は **FP32 のまま保持**して計算すること（FP16 へ丸めると argmax 反転・KLD 悪化のリスク）。
4. **`InstCombine` による `v_dot2_f32_bf16` 消失（`JartX/vllm` 実測）**: ROCm LLVM の `InstCombine` が `v_dot2_f32_bf16` を畳んでスカラ化・消失させていないか `llvm-objdump` で確認する。消失する場合は **`union` + ポインタキャスト** で型変換を遮断して `v_dot2_f32_bf16` 命令発行を維持する。

---

## 3. `llvm-objdump` 5 点監査手順（ROCm 10.2 / Clang 24.0.0）

```bash
/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1101 <kernel.hsaco_or_binary> | less
```

1. **スクラッチスピル 0 確認**: `scratch_store_*` / `scratch_load_*` が `0` 件であること。
2. **VGPR / SGPR メタデータ確認**: `.vgpr_count`・`.sgpr_count`・`.lds_size` が想定占有率（最低 4+ waves/SIMD）を満たしていること。
3. **WMMA / Dot 発行密度**: `v_wmma_f32_16x16x16_f16` や `v_dot2_f32_bf16` が消されず密に並んでいること（`s_waitcnt` 詰まりなし）。
4. **LDS / Global ロード合体**: `ds_read_b128` / `global_load_b128` が生成されていること。
5. **バリア頻度**: 内側 K ループ内の `s_barrier` が最小限であること。

---

## 4. 実測プロファイル・自動チューニング手順

1. **Roofline 監査**: `python3 tools/audit_rdna3_roofline.py`
2. **hipBLASLt 安全チューニング**: `bash tools/TUNE-HIPBLASLT-SAFE-LINUX.sh`
3. **Verify Window / 投機プロファイル**: `python3 tools/rocm_verify_window_profiler.py`
4. **10 分連続・熱/電力ドリフト確認**: `bash tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh` + `python3 tools/rocm_power_thermal_cost.py`
5. **HIP Graph A/B**: `bash tools/ROCM-HIPGRAPH-AB-LINUX.sh`（優位性が実測で確認できた場合のみ有効化）

# ROCm 10.2 `hipBLASLt` & Triton `gfx1101`（RX 7800 XT）チューニング指針（優先度 2 / 項目 4）

- **最終更新**: `2026-12-10`
- **適用面**: **`MIX1`（`FWHT128 + L=12`）復号後の prefill 側 FP16/BF16 GEMM（`M > 5`）**（`M <= 5` は HIP skinny GEMV を維持）
- **対象ハード**: RX 7800 XT（`gfx1101`, 60 CU / 30 WGP, 64 KiB/CU LDS, 64 MiB MALL）— `gfx1100`（96 CU / 96 MiB IC）の固定設定は流用せず必ず再スイープする。

## 1. `hipBLASLt` の `gfx1101` + ROCm 10.2 専用キャリブレーション

Strata 系 HIP バックエンドでは、`STRATA_HIPBLASLT_TUNING_V1` 形式のチューニングテーブルは **GPU アーキテクチャ（`gfx1101`）と `hipBLASLt` バージョンの完全一致が必須**であり、`gfx1100`（7900 XTX）用テーブルは別アーキテクチャとして拒否される（[`OpenMOSE/Strata-GLM-AMD` `docs/AMD_HIP.md`](https://github.com/OpenMOSE/Strata-GLM-AMD/blob/main/docs/AMD_HIP.md)）。

- **正本ツール**: `bash tools/TUNE-HIPBLASLT-SAFE-LINUX.sh`（既存レガシーの `TUNE-HIPBLASLT-GFX1101-LINUX.sh` ではなく SAFE 版を使用）
- **確認手順（実機）**:
  1. `tune_hipblaslt` で `Qwen4-35B-A3B` の実 prefill 形状（`T=512, 1024, 2048, 4096, 8192`）を計測し、`tools/hip/gfx1101-hipblaslt-<version>.txt` として保存。
  2. `hip_prefill_hipblaslt_gemm` スモークテストで BF16 / F16 行が `hipBLASEx` と一致することを確認。
  3. テーブルあり／なしの同条件 A/B で 16K prefill 速度と `ΔKLD <= 0.005` を検証してから採用。

## 2. Triton on RDNA 3 (`gfx1101`) の実測チューニング則（`vLLM #40977` 移植向け）

NVIDIA / CDNA（MI200/MI300）向けの Triton 設定をそのまま `gfx1101` へ持ち込むと、60 CU・Wave32・64 KiB/CU LDS に合わず速度が出ない。RX 7800 XT 実機ベンチマークで検証された RDNA 3 固有の調整則（[r/ROCm 7800 XT Triton 実測](https://www.reddit.com/r/ROCm/comments/1v1fe7z/rdna34tuned_int8int4_triton_kernels_for_comfyui/)）：

1. **Occupancy ノブは `waves_per_eu` を使う**: CDNA MFMA 用の `matrix_instr_nonkdim` ではなく、RDNA 3 ROCm/Triton では `waves_per_eu`（`1, 2, 4`）を autotune キーに入れる。
2. **小さめタイル + 浅いパイプライン**:
   - `BLOCK_M`, `BLOCK_N` は `<= 128`（推奨起点: `64x64`, `64x32`, `128x64` — `JartX/vllm` の WMMA v4 `64x32` と整合）。
   - `num_stages` は **`1` または `2`**（NVIDIA 向けの深い 3〜5 段パイプラインは LDS/VGPR を圧迫して逆効果）。
   - `num_warps` は `4` または `8`（Wave32 なので `4 warps = 128 threads`, `8 warps = 256 threads`）。
3. **K-heavy 層（MLP down-projection 等）**: `BLOCK_K=128` 候補を明示的に含める。
4. **小形状の境界ガード**: `N <= 1536` かつ小 `M` の層は、復号＋量子化オーバーヘッドがペイしないため FP16/BF16 直接経路へフォールバックさせる。
5. **ROCm コンパイラ回避策との併用**: BF16 内積や `v_wmma_f32_16x16x16_f16/bf16` 生成時は、`docs/agy/ROCM102_GFX1101_ISA_CHECKLIST.md` の `union`+ポインタキャスト回避策と `llvm-objdump` でのスピル 0 確認をセットで行う。

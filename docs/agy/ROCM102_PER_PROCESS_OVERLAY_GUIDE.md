# ROCm 10.2 推論プロセス限定オーバーレイ & ランタイム改善ガイド（システム無改変）

- **最終更新**: `2026-12-10`
- **目的**: 年明けの次期 ROCm アップデートを待たずに、**システム `/opt/rocm` やカーネルドライバ（`amdgpu.ko`）を一切壊さず**、「推論エンジン起動時のみ」有効になり終了時に自動で元に戻る形でランタイム・ドライバ挙動を改善する。

## 1. できること／やらないこと（境界線）

| 層 | 推論起動時のみ上書き | 方針 |
| --- | --- | --- |
| **カーネルドライバ本体（`amdgpu.ko` / KFD）** | 不可（Ring 0・再起動必須） | **改変・自前ビルドしない**。代わりに起動〜終了の間だけ sysfs 電力プロファイルを切替え、終了時に `auto` へ戻す。 |
| **ROCm ユーザー空間 `.so`（`libhipblaslt.so` / `libamdhip64.so` / `libhsa-runtime64.so`）** | **可能（`LD_LIBRARY_PATH` 隔離）** | システム `/opt/rocm` は無傷のまま、単体ビルドまたは上流 nightly から抽出した `.so` を `~/strata-rocm-overlay/lib` に置き、起動時のみ優先ロードして A/B 検証する。 |
| **カーネルコード・チューニング表（`.hsaco` / `STRATA_HIPBLASLT_TUNING`）** | **可能（最優先・最安全）** | `gfx1101` 専用 `hipBLASLt` テーブル・`-mllvm` フラグ・`union` 回避策で ROCm 10.2 の既知最適化漏れを即時回避。 |

## 2. ビルド不要・起動時限定で試せるドライバ／ランタイム調整（要 A/B）

1. **`amdgpu` `COMPUTE` 電力プロファイル（起動時のみ切替・終了時自動復元）**:
   - `pp_power_profile_mode` の `5`（`COMPUTE`: `SCLK_UP_HYST=0, SCLK_DOWN_HYST=5`）はトークン間のクロック立ち上がり遅延を抑える（[AMDGPU ArchWiki](https://wiki.archlinux.org/title/AMDGPU), [RX 7800 XT Linux メモ](https://qiita.com/asfdrwe/items/ae05a15ae42fb65c8dd2)）。
   ```bash
   # 起動ラッパー内（trap で終了時に必ず auto / 0 へ戻す）
   echo manual | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level
   echo 5 | sudo tee /sys/class/drm/card*/device/pp_power_profile_mode
   # 終了時（trap EXIT）:
   echo 0 | sudo tee /sys/class/drm/card*/device/pp_power_profile_mode
   echo auto | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level
   ```
   - ※`rocprofv3 --pmc`（Tier 1 診断）時のみ `profile_standard` を使うこと（`manual` + `5` とは排他）。
2. **ROCm 10.2 ランタイム環境変数（起動コマンド先頭のみ付与）**:
   - `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0`: RX 7800 XT のみを露出し、Ryzen 7 9700X 内蔵 iGPU への誤プローブ・VRAM 誤帰属を防止（`HSA_OVERRIDE_GFX_VERSION` は未設定を確認）。
   - `HIP_FORCE_DEV_KERNARG=1`: カーネル引数をデバイスメモリ配置して起動遅延を 2–3 µs 短縮（[ROCm 10.2 Env Vars](https://rocm.docs.amd.com/en/latest/reference/environment-variables/index.html)）。
   - `HSA_ENABLE_SDMA`（`1` vs `0` を A/B 実測）: `Q5_1` PLE 転送や小サイズ H2D/D2H で DMA エンジンと blit シェーダのどちらが低遅延か `M11`/`M13` で判定。

## 3. 単体ユーザー空間オーバーレイ（`LD_LIBRARY_PATH` 隔離サイドロード）

全部ビルドせず、**ボトルネックが特定された 1 コンポーネントだけ**を `~/strata-rocm-overlay/` に隔離配置し、推論コマンド起動時だけ上書きする：

```bash
# 例: カスタムまたは上流 nightly 抽出の libhipblaslt.so + gfx1101 Tensile table のみ上書き
LD_LIBRARY_PATH="$HOME/strata-rocm-overlay/lib:${LD_LIBRARY_PATH:-}" \
STRATA_HIPBLASLT_TUNING="$HOME/strata-rocm-overlay/gfx1101-hipblaslt.txt" \
  bash tools/BENCH-XESTRATA-MIX-S-AB.sh
```

- **ロールバック**: `LD_LIBRARY_PATH` を外すだけで 1 秒で純正 apt ROCm 10.2 に戻る。デスクトップ環境や他アプリへの影響はゼロ。
- **優先順位**: まずは (1) ビルド不要の `COMPUTE` プロファイル＋環境変数 A/B → (2) `TUNE-HIPBLASLT-SAFE-LINUX.sh` テーブル生成 → (3) `M13` で HIP/HSA 層に明確な不具合・遅延が出た場合のみ単体 `.so` オーバーレイを検討。

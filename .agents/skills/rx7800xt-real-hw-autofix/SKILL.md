---
name: rx7800xt-real-hw-autofix
description: Autonomous agy runbook to resolve the remaining real-hardware and upstream-CI gates (LGPL v3 sync, ComposerControls ring wiring, upstream terminal/tools & cpu CMake triage, and mix-s A/B real-hardware verification) on pengin0503/strata-RX7800XT.
---

# `/rx7800xt-real-hw-autofix` — 実機・上流依存ゲート自律修正スキル

実機（RX 7800 XT + Ryzen 7 9700X）またはローカル完全チェックアウト上で、`agy` が残りの 3 項目（実機依存・上流 CI 依存）を自律的に検証・修正するための手順。

## 事前診断（必ず最初に実行）

```bash
python3 tools/agy_autofix_remaining_gates.py --json
```

各ゲートの状態（`PASS` / `ACTION_REQUIRED`）を確認し、`ACTION_REQUIRED` のゲートのみ順に解消する。

## Gate 1: GNU LGPL v3 公式ライセンス同期

```bash
python3 tools/sync_lgplv3_licenses.py
python3 tools/sync_lgplv3_licenses.py --verify-only
```

- `COPYING.LESSER` / `COPYING` を配置し、`LICENSES/MIT.txt`（上流 MIT）と `NOTICE` を保全したままコミットする。

## Gate 2: `Rx7800XtContextRing` の `ComposerControls.tsx` 配線

1. `app/host/src/components/ComposerControls.tsx` を読み、既存の送信ボタン／入力欄ツールバー領域を特定する。
2. `Rx7800XtContextRing`（`./rx7800xt/Rx7800XtContextRing`）を配置し、現在のトークン使用量・入力テキスト・OS プロファイルを接続する。
3. `onOverridesChange` の出力を推論リクエストの `temperature` / `n_ctx` / `n_batch` / `n_ubatch` / `draft_n` へ接続する。
4. 検証：
   ```bash
   npm --prefix app/host run typecheck
   node --test app/host/tests/zero-config-autotuner.test.mjs
   ```

## Gate 3: 上流 CI 失敗ジョブ（`terminal/tools/`・`cpu CMake preset`）の切り分けと修正

1. ローカルで再現する：
   ```bash
   pytest terminal/tools/ -q
   cmake --preset cpu
   ```
2. 環境依存・パス不整合・テスト前提崩れを修正する。**エンジンの保護・凍結パスは一切設けない（0 frozen paths）**。RX 7800 XT (`gfx1101`) および現役の RTX 3060 (`sm_86` / `--gpu2` 2-GPU ヘテロ経路) の両方を積極的に最適化してよい。
3. 既存 Win11 `2026-12-07` 実測アンカー（`126.42`, `109.73`, `161.03`, `3,904.19`, `87.21`）を一切消さないこと。

## Gate 4: `mix-s`（12.44 GiB）実機 A/B 計測と統合判定

1. Ubuntu 24.04 ROCm 10.2（Headless `15,872 MiB`）上で実行：
   ```bash
   STRATA_MODEL=/path/to/qwen4-strata.gguf \
   MIX_S_MODEL=/path/to/qwen4-mix-s.mix \
   bash tools/BENCH-XESTRATA-MIX-S-AB.sh
   ```
2. 判定基準：
   - `/proc/vmstat` の `pswpin` / `pswpout` 増分が **0**、意図しない SSD spill が 0 B。`pgmajfault` はファイル読み込みでも増えるため別途記録・原因分析する。
   - VRAM ピークが Ubuntu 24.04.5 LTS Headless `15,872 MiB` 未満（2-GPU 時は RX 7800 XT `<= 15,872 MiB` + RTX 3060 `sm_86` `<= 12 GB` 安全枠内、`ΔKLD <= 0.005` / ハード上限 `0.006`、0 B swap）。
   - 実測 Decode `tok/s` と品質のバランスが既存ベースラインを上回る場合、LGPL-3.0-or-later 準拠で XeStrata の `.mix`（`FWHT128 + L=12`）ローダー統合へ進む。

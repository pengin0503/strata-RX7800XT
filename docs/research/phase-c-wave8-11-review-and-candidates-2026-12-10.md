# Phase C (Wave 8–11) 実装前レビュー補足（2026-12-10）

- **対象ブランチ / 基準**: `rx7800xt-opt`（Wave 7C `e2d843df` / 設計書 `15acce31` / `lxe` 抽出 `4424503c`）
- **対象設計書**: `docs/MIX1_WAVE8_10_DESIGN.md`
- **不変条件**: `0-SSD`（`pswpin_delta == 0 && pswpout_delta == 0`, `STRATA_DRIVE_TEMP` UNSET）、`STRATA_HC_Q8=0`、`STRATA_KV_FP8=0`、`ΔKLD <= 0.005`（bit-exact 優先）、新最適化はデフォルト OFF（opt-in）、`engine/src/split/`・`engine/src/inkling2/` 保護。

## 実装前チェック（5点）

1. **256K（`--kv k8v4`）時の prefill ピーク VRAM 上限**
   - 設計書の `14.30 GiB` は常駐合計であり、prefill 中の活性値・WMMA スクラッチ・HIP Graph ワークスペースが乗ると `linux-display` 上限（`15,360 MiB`）に接触しやすい。
   - 動的 ubatch や長文脈 prefill を導入する際は、`peak_vram <= STRATA_HIP_SAFE_CAP_MIB - 512 MiB` を満たすよう **長文脈時に prefill chunk を自動縮小するキャップ** を必須にする。
2. **FR-Spec 56K（`57.8 MiB`）の 64 MiB MALL 競合**
   - 推論中は活性値・GDN state・一部重みも 64 MiB MALL を共有するため、48K（`49.5 MiB`）→ 56K（`57.8 MiB`）拡大で MALL 追い出しにより 1-step レイテンシが微増する可能性がある。
   - **「48K のまま EN 枠を削って漢字を増やす配分」と「56K 案」の両方**を日本語 A/B で比較して採否を決める。
3. **Wave 8A（DPP reduction）のレーン集約バグ防止**
   - `row_shr:4 / row_shl:4` は XOR ではなくシフトであり、全レーンへ同じ総和を配る用途では値がズレる（`ds_swizzle` の方が XOR を直接書け、または末尾 `readlane(0)` で明示的にブロードキャストする）。
   - 実装時は必ず `SPILL == 0` 確認と `diff == 0`（または `mean_ΔKLD < 1e-6`）を通す。
4. **Stage 4（`strata-mix --serve`）の `temperature > 0` 時の MTP と `RESUME n`**
   - 実運用デフォルトが `temperature=0.6` のため、`temperature > 0` で MTP を単純に OFF にすると実用速度が大きく低下する（`136 → ~63 tok/s` 級）。Stage 4 では最初から **rejection sampling（`temperature > 0` 対応の投機デコード）** を組み込む前提とする。
   - `RESUME n`（マルチターン prefix 再利用）は GDN recurrent state / PLE conv history の不整合で出力が壊れないよう、完全一致 prefix のみ再利用し不一致時は安全にフル prefill へフォールバックする回帰テストを入れる。
5. **最新コミット `66045f2a`（`.ps1` の `STRATA_THINK_DEFAULT_BUDGET=768`）の Win11 動作確認**
   - `tools/LAUNCH-QWEN4-35B-PRESETS-WIN11.ps1` および `tools/RUN-PR11-THINK-PRESETS-WIN11.ps1` が全行書き換わっている（CRLF→LF 等の改行コード変更の可能性）。Windows PowerShell 5.1 での起動・文字化け有無を確認する。
   - 重いコード推論で思考が途中で切れる場合は、`max-quality-server` のみ `1536–2048` 程度（または環境変数上書き）を検討する。

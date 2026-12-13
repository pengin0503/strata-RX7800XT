# `agy` セッション外部コンテキスト追記ログ（Phase C〜）

- **開始日**: `2026-12-10`
- **用途**: PC 上の `agy`（Neon）が compact をまたいで保持したい最新の気づき・実測メモ・LoRA A/B 観察・ボトルネック仮説を自由に追記する外部メモリ。既存の `docs/MIX1_OPT_LOG.md` / `docs/AGY_LAST_HANDOFF.md` / `docs/RX7800XT_MEASURED_LEDGER.md` はそのまま保持し、ここは Phase C 以降の軽量ワーキングメモリとして使う。

## 2026-12-10 初期状態スナップショット
- **ブランチ**: `rx7800xt-opt`（PR #25 `feat/phase-c-stage4-hardware-free` 敵対的レビュー修正反映済み HEAD `60e7b43f`・マージ待ち）
- **既知の即時修正**: `terminal/serve/server.py` の `import random` 欠落
- **最優先候補順**: Prefill 系 `1 (Avalon) → 4 (vLLM #40977 + JartX/vllm) → 2 (nasone32) → 9 (kernel-anvil)`（適用面は `MIX1 FWHT128+L=12` 復号後の FP16/BF16 GEMM `M > 5`、`gfx1100 → gfx1101` 60 CU / 64 MiB MALL 再スイープ必須）
- **ユーザー運用境界（`docs/agy/USER_OPERATING_PREFERENCES.json` v1.2.0）**:
  - **Ubuntu 標準プロファイル**: Display（上限 `15,360 MiB` / 安全天井 `14,848 MiB`）。複雑な BIOS 設定は避けつつ、マザーボード／iGPU へのシンプルなケーブル差し替えによる Headless（安全天井 `15,360 MiB`）は許容。
  - **`0-SSD`**: `mix-s` 等の収まるモデルでは厳守（`pswpin/pswpout/pgmajfault == 0`）。物理的に不可能な超巨大モデルのみ諦めて許容。
  - **GPU 電力/電圧**: 実測安定済みの **`1050 mV` 低電圧は維持**し、それ以上の低電圧化・過度な OC は非実施。推論時は自動復元の標準 `COMPUTE` プロファイルにとどめる。
  - **LoRA / Control Vector（`docs/agy/LORA_SELECTION_AND_AB_POLICY.md`）**: 主力は `OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA` 統合版 `heretic-v2/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf`（`240.2 MB`）へ一本化（`LPFchan` は併用せず退役）。`>= 100 tok/s` ゲートを割る場合は `lilcheaty` Control Vector（`321 KB`）へフォールバック。新規 LoRA 作成予定なし。
  - **長文脈ロードマップ（`docs/agy/MIX_S_1M_HYBRID_KV_DESIGN.md`）**: `192K`（Display 安全天井内）/ `256K`（Headless 安全天井内）の `k8v4` に加え、Step 1 QSA 階層化 + Step 2 コールド限定 RoPE 保護 `3.5b` で 1M `0-SSD` を視野に入れる。
- **計測領域（`M1`–`M16`）と負荷分離**: `METRICS_AND_PROBES_REGISTRY.json` v1.2.0 で Tier 0（常時ON・誤差 <0.1%）／Tier 1（`rocprofv3`/`perf`/`hip-trace` 診断単発・A/B速度ラン分離）／Tier 2（品質別枠）＋集約 JSON（1ラン ≤400 tokens）による `agy` トークン節約ポリシーを定義済み。

<!-- agy: 以降の実測メモや仮説をここに時系列追記 -->

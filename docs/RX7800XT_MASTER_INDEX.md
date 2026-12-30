# `strata-RX7800XT` 統合マスターインデックス & ステータス台帳（SSOT）

- **最終更新**: `2026-12-30`
- **対象環境**: **Ubuntu 24.04.5 LTS 専用**・Ryzen 7 9700X（Zen 5 AVX-512, `gfx1036` iGPU 表示）+ 32 GB DDR5-5600 + **AMD Radeon RX 7800 XT（`gfx1101`, 16 GB, `15872 MiB` ヘッドレス上限, `60 CU`, `MALL 64 MiB`, apt ROCm 10.2 KFD Native）+ NVIDIA RTX 3060（`sm_86`, 12 GB, OCuLink Gen3 x4, `--gpu2` 現役 2-GPU 混成）** = 28 GB 2-GPU
- **目的**: `docs/`（160+ 件）、`docs/research/`（45+ 件）、`tools/`（175 件）、`tests/`（100 件）に点在する資料・コードの現在地を一覧化し、**「まず読むと早い正本」「実装済み」「未実装」「調査・参照」「上流専用」**を一目で判別できるようにする。

---

## 0. エージェント向けナビゲーション指針（強制ではなく効率化ガイド）

1. **最速コールドスタートは `docs/rx7800xt_agent_manifest.json`（機械可読 SSOT・約 7 KB）を 1 回読むこと**です。ハード仕様・不変条件・PR #25 差分・正本ツール・Track 1–10 ターゲットファイルが 1 枚に凝縮されています。
2. **詳細が必要な領域に応じて下の「現役 SSOT」を開いてください**。重複資料の探索コストを大幅に抑えられます。
3. **「実装済みアーカイブ（§2）」や「上流専用（§5）」、大容量ファイル（`terminal/setup.py` 800 KB、`docs/DETAILS.md` 207 KB 等）は通常タスクでは参照不要です**。ただし過去の経緯確認や上流仕様の突き合わせで必要と判断した場合は、自由に参照・部分検索して構いません。

---

## 1. 現役 SSOT（起点セット）

### 現在のエントリーポイント（ナビゲーション）
- [Repository README](../README.md) · [docs/README.md ナビゲーション索引](README.md) · [NEXT_ACTION.md](NEXT_ACTION.md) · [RX7800XT_MEASURED_LEDGER.md](RX7800XT_MEASURED_LEDGER.md) · [KFD_RX7800XT.md](KFD_RX7800XT.md)

| 役割 | ファイルパス | 内容 |
| --- | --- | --- |
| **機械可読エージェントマニフェスト** | `docs/rx7800xt_agent_manifest.json` | 1 回の読込でハード仕様・不変条件・正本ツール・Track 1–10・PR #25 差分・大容量目安を取得 |
| **ドキュメント全体地図（本書）** | `docs/RX7800XT_MASTER_INDEX.md` | 全ドキュメントのステータス分類（実装済み／未実装／調査／上流専用） |
| **Session 11 マスターランブック** | `docs/SESSION11_MASTER_RUNBOOK_JA.md` | Session 11 全 Wave の環境変数・安全ゲート・ROCm 10.2 検証手順の統合正本 |
| **Wave `s11p42`–`s11p59` 統合サマリ（最新）** | `docs/SESSION11_WAVE_S11P42_S11P59_SUMMARY_JA.md` | Glimmer 1.5-30B 最適化・GSQ-RCO 14種混合精度 E2E 配線・Lean 4 48ファイル検証・実機適用手順 |
| **Glimmer IQ3 / i8-WMMA 最適化記録** | `docs/research/RX7800XT_GLIMMER_IQ3_I8_WMMA_2026_12_21.md` | 2026-12-21 実測記録（Wave32 DPP 修正・FP16 A-swap・i8 opt-in 実機数値） |
| **コード・ツール・テスト・CI 地図** | `docs/RX7800XT_CODE_AND_TOOLS_MAP.md` | `engine/`・`terminal/`・`app/host/`・`tools/`・`tests/`・`.github/workflows/`・`.agents/` の正本とサイズ目安 |
| **Desktop & `--serve` 配線地図** | `docs/RX7800XT_DESKTOP_AND_SERVE_WIRING.md` | PR #25/PR #27 配線済み一覧、Ubuntu Desktop 接続状態、`server_parts/` 分割マップ |
| **Phase C 公式設計** | `docs/MIX1_WAVE8_10_DESIGN.md` | `mix-s` Stage 1–4（KV `fp16/int8/k8v4`、`--serve` プロトコル、Wave 8–10 設計） |
| **Phase C 10-Track 深掘り + Desktop 設計** | `docs/research/phase-c-10track-deep-dive-gfx1101-2026-12-10.md` | Prefill WMMA/LDS、GDN 融合、MoE、60-CU 自動チューナー、複合ドラフタ、ROCm 10.2 監査、Ubuntu Desktop 統合の完全仕様 |
| **実測台帳 & Dead End** | `docs/RX7800XT_MEASURED_LEDGER.md` | 実測記録（`mix-s` `136.15` Code / `97.41` JA / `1,788.6` 16K prefill）および不採用・失敗知見の正本 |
| **XeStrata Wave 4 移植マニフェスト（PR #27）** | `docs/XESTRATA_XE0223_PORT_MANIFEST.md` | `XeStrata xe0.2.23-3` 選定 5 機能（外部ブロックドラフタ・Parked K/V `mlock`・サーバー UX/安全パック・Dynamic Vision Loan・`ConversationDisk`）の移植正本 |
| **XeStrata Wave 5 移植マニフェスト（PR #27）** | `docs/XESTRATA_XE0223_WAVE5_PORT_MANIFEST.md` | `XeStrata xe0.2.23-3` 全 10 レーン（3-Phase Sampling/EDT・75% 圧縮・Online Draft Calibration・3-Tier Elastic Context・各種ガード/安全基盤）の移植正本 |
| **Hardware-Free Track 1–4 ハンドオフ（PR #27）** | `docs/agy/HARDWARE_FREE_TRACK1_4_HANDOFF_2026_12_10.md` | Track 1–4 全 10 レーンのハードウェア非依存実装・統合ファサード・テスト・実機 A/B ランブック正本 |
| **直近ハンドオフ / 残件** | `docs/AGY_LAST_HANDOFF.md` / `docs/PR24_CI_FIX_AND_FINDINGS.md` | 直近の環境状態、`server.py` `import random` 欠落などの即時修正メモ |

### 不変条件（全タスク共通・再確認用）
- **0-SSD**: `pswpin_delta == 0 && pswpout_delta == 0`、`STRATA_DRIVE_TEMP` 未設定
- **品質・量子化**: **ΔKLD ≤ 0.005（hard cap 0.006）**、**Needle 3/3**、安定動作、意図しない SSD スピル・OS スワップ 0 B（エンジンソースの凍結パスなし）
- **Linux 2-GPU VRAM 上限**: RX 7800 XT ヘッドレス（9700X iGPU 常時表示）`STRATA_HIP_SAFE_CAP_MIB=15872`（dGPU 表示時のみ `15360`）+ RTX 3060 12 GB（`sm_86`, OCuLink Gen3 x4, `--gpu2` 現役）
- **設計前チェック 5 項目（統合済み）**: (1) `k8v4` レート `7.68 MiB/1K`（192K `1.44 GiB` / 256K `1.92 GiB`）、(2) 256K 時の動的 prefill chunk キャップ（`<= safe_cap - 512 MiB`）、(3) `temperature > 0` 時の MTP rejection sampling、(4) マルチターン `RESUME n` は厳密延長時のみ再利用、(5) `STRATA_HIP_GRAPH` は Ubuntu で A/B ゲート通過後のみ有効。

---

## 2. 実装済み・完了アーカイブ（履歴保持・通常は再調査不要）

### 2.1 `rx7800xt-opt` マージ済み（Wave 1–7C / PR #24 完了分）
- **ネイティブ `MIX1 v1` リーダー & `gfx1101` Wave32 カーネル**: `docs/MIX1_OPT_LOG.md`, `docs/STRATA_RX7800XT_LGPLV3_MIX_S_MIGRATION.md`, `docs/XESTRATA_MIX1_VS_STRATA_RX7800XT_ANALYSIS.md`
- **Desktop Auto-Tuner & 円形コンテキストリング**: `docs/STRATA_DESKTOP_AUTOTUNE_RING_DESIGN.md`, `docs/STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`
- **旧世代マイルストーン記録**: `docs/PR14_QWEN4_35B_1M_AND_QUALITY.md`, `docs/PR19_10LANE_OVERHAUL.md`, `docs/RX7800XT_2026-12-07_SUMMARY.md`, `docs/Q4LITE_VS_GGUF_RX7800XT.md`, `docs/WAVE_Y_RDNA3_AUDIT.md`, `docs/WAVE_OU_SYNC_MANIFEST.md`

### 2.2 歴史的ログ・統合済み旧設計（過去経緯の確認時のみ参照）
以下は完了または現役 SSOT（§1）へ知見統合済みです：
- **旧 AGY ブリーフ・旧ランブック群（22 件）**: 現役 SSOT（§1）へ統合済みのため削除済み（`AGY_BRIEF_*`, `AGY_DAY0_MULTIMODEL_RUNBOOK_V8.md`, `AGY_EXECUTION_RUNBOOK_*`）
- **旧リサーチ台帳・フェーズ資料（22 件）**: `docs/RX7800XT_RESEARCH_LEDGER_R20_R22.md` 〜 `R29.md`, `docs/RX7800XT_PHASE_G..J_*.md`, `docs/RX7800XT_ROUND4_*.md`, `docs/RX7800XT_STAGE3_PLAN.md`, `docs/RX7800XT_WAVE3_*.md`, `docs/RX7800XT_WAVE5_*.md`, `docs/RX7800XT_BREAKTHROUGH_OPTIMIZATION_SPEC.md`, `docs/RX7800XT_COMMON_CORE_ARCHITECTURE.md`, `docs/RX7800XT_CROSS_ENGINE_AUDIT_R30.md`, `docs/RX7800XT_NOVEL_COMPOSITIONAL_INVENTIONS_R33.md`（52 KB）, `docs/RX7800XT_ULTRA_512K_ROADMAP_R30.md`, `docs/RX7800XT_WORLD_BEST_OPTIMIZATION_BLUEPRINT.md`（91 KB）, `docs/RX7800XT_WORLD_COMBINATION_SYNTHESIS_R32.md`（31 KB）
- **旧 `docs/research/` 完了結果群（30+ 件）**: `qwen4-phase0-results.md` 〜 `qwen4-wave9-results.md`, `kvq-stage0..4-results.md`, `kvq-ab-results.md`, `kvq-followup-results.md`, `rx7800xt-qwen4-optimization-master-guide.md`（94 KB）, `qwen4-35b-a3b-rx7800xt-master-v7-2026-12-05.md`（32 KB）, `wave10..25-*.md`, `rx7800xt-round32/33-*.md`, `phase-c-wave8-11-review-and-candidates-2026-12-10.md`（本書および 10-Track 設計書へ統合済み）, `phase-c-prefill-rdna3-and-desktop-design-2026-12-10.md`（10-Track 設計書へ完全包含）

---

## 3. 未実装・進行中バックログ（次に着手する項目）

| 状態 | 項目 | 詳細仕様の参照先 |
| --- | --- | --- |
| **PR #25 / #27 完了済み** | Stage 4 ハードウェア非依存アダプタ + Ubuntu Desktop バー/スライダー/再ロード/思考パネル（`Rx7800XtContextRing.tsx` 配線済み）+ PR #27 Hardware-Free Track 1–4 / XeStrata Wave 4–5 移植 | PR #25（`feat/phase-c-stage4-hardware-free`） / PR #27 |
| **即時 1 行修正** | `terminal/serve/server.py` の `import random` 欠落（`temperature > 0, seed=None` で HTTP 500） | `docs/PR24_CI_FIX_AND_FINDINGS.md` |
| **未実装（最優先・Prefill）** | Track 1: 動的 Prefill Chunk + On-the-Fly LDS 復号 & RDNA3 `WMMA` Prefill GEMM（目標 `16K >= 3,000 tok/s`） | `docs/research/phase-c-10track-deep-dive-gfx1101-2026-12-10.md` §Track 1 |
| **未実装（高優先・GDN/MoE）** | Track 3–4: GDN 起動削減（`53→39`）+ Chunked BF16 / channels-major GDN、MoE MMQ/Tiling + `T=1..8` Dedup | 同上 §Track 3–4 |
| **未実装（高優先・Decode）** | Track 5: `MIX1` 60-CU 形状別自動チューナー（`experts.gate_up` `1.07 WG/CU` Tail Effect 解消） | 同上 §Track 5 |
| **未実装（中優先・投機）** | Track 6: 複合ドラフタ（`MTP + Auto-SAM/suffix-v3 + DFlash2`）コストモデル + `<think>` ループ防止 | 同上 §Track 6 |
| **PR #27 配線完了（実機確認待ち）** | Track 9–10: `NativeModels.tsx`/`ChatModelPicker.tsx` の前回モデル記憶・再ロード受信、`ReasoningBlock.tsx` への `Rx7800XtThinkingPanel` 接続、`server.py` ↔ `mix_serve_adapter.py`、Ubuntu `.desktop` ランチャー（PR #27 にて配線完了） | `docs/RX7800XT_DESKTOP_AND_SERVE_WIRING.md` |
| **任意（BIOS 設定時）** | 9700X iGPU Headless 出力切替（VRAM `15,360 → 15,872 MiB`） | `docs/ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md` |
| **設計完了（Wave M1–M5 実装待ち）** | 統一メディア推論エンジン（`kfd_native` 画像 `Qwen-Image-2.1` + 動画 `Wan 2.2` + 音声同時生成 `LTX-2.5`、16 GB VRAM / 32 GB RAM / 0 B スワップ厳守、Lean 4 16定理証明済） | `docs/RX7800XT_UNIFIED_MEDIA_ENGINE_DESIGN.md`, `docs/MEDIA_MODEL_SPEC_*.md`, `proofs/lean/StrataMediaEngineProofs.lean` |

---

## 4. 調査・補助リファレンス（必要な時だけ局所参照）

- **外部 798 手法の抽出カタログ（gfx11/12 + Strata 58 件のみ）**: `docs/research/lxe-inference-optimization-extract-2026-12-10.md`
- **Linux 実機手順・プロトコル**: `docs/AGY_LINUX_COLDSTART_PLAYBOOK.md`, `docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md`, `docs/RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`, `docs/RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`, `docs/GDN_CONTRACT.md`, `docs/BENCHMARK_PROTOCOL.md`, `docs/research/think-budget-sweep-howto.md`
- **Win11 切替時のみ参照**: `docs/WIN11_ROCM_RX7800XT_RUNBOOK.md`, `docs/WIN11_TO_LINUX_TOOL_MATRIX.md`

---

## 5. 上流専用・非対象ドキュメント（RX 7800 XT Ubuntu では通常対象外）

upstream Strata 由来であり、本フォークの Linux 2-GPU 構成（RX 7800 XT `gfx1101` + RTX 3060 `sm_86` `--gpu2`）では通常対象外です（**CUDA `sm_86` / `--gpu2` / 2-GPU 混成経路は現役対象のため `docs/KFD_2GPU_RELAY.md` を参照**）：

- **Intel / SYCL 専用**: `docs/A770_SPEED_SPEC.md`, `docs/INTEL.md`, `docs/INTEL_ARC.md`, `docs/INTEL_INT8_EXPERTS.md`
- **Apple / Mac / Metal 専用**: `docs/MAC.md`, `docs/DEEPSEEK_MAC.md`
- **非対象 NVIDIA 世代専用（Blackwell / V100 / SM120 / DGX Spark）**: `docs/DGX_SPARK_LINUX.md`, `docs/INKLING_SM120.md`, `docs/NVFP4.md`, `docs/NVIDIA_V100.md`, `docs/OLDER_GPUS.md`
- **AMD APU / 上流マルチ GPU 参考**: `docs/RADEON_780M.md`, `docs/STRIX_HALO.md`, `docs/STRIX_HALO_WINDOWS.md`（上流参照のみ: `docs/MULTI_GPU.md`, `docs/SECOND_GPU.md`）
- **非対象モデル / 旧量子化専用**: `docs/DEEPSEEK41.md`, `docs/QWEN36.md`, `docs/ORCA.md`, `docs/ORCA_Q4_K_S.md`, `docs/INKLING_KV.md`, `docs/INKLING_TURBO.md`, `docs/GYRO.md`, `docs/EXPERTDEC.md`, `docs/UNSLOTH_Q4.md`, `docs/UNSLOTH_Q6.md`, `docs/research/inkling-*.md`, `docs/research/plamo3-*.md`, `docs/research/qwen4-flash-125b-*.md`, `docs/research/qwen4-neon-*.md`, `docs/research/qwen4-yasakani-*.md`, `docs/research/wave11-mega-sprint-strata-gemma4-*.md`
- **上流一般リファレンス・大型ファイル**: `docs/DETAILS.md`（207 KB）, `docs/AMD_HIP.md`（70 KB）, `docs/BATCHING.md`（69 KB）, `docs/TERMINAL.md`（55 KB）, `docs/SETTINGS.md`（55 KB）, `docs/DEVELOPER_INTEGRATION_HANDOFF.md`（53 KB）, `docs/DOCKER.md`（37 KB）, `docs/MODELS.md`（31 KB）, `docs/TROUBLESHOOTING.md`（31 KB）, `docs/COMMUNITY_BENCHMARKS.md`, `docs/MEDIA_KIT.md`, `docs/release-notes-0.2.*.md`, `docs/lang/`, `docs/history/`, `docs/paper/`

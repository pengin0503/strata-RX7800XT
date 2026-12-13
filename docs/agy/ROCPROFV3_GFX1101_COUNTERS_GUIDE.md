# `gfx1101` (RX 7800 XT) + ROCm 10.2 `rocprofv3` カウンタ & トレース定義書（`M10` / `M13`）

- **最終更新**: `2026-12-10`
- **対象**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA 3, 60 CU / 30 WGP, 4 MiB L2, 64 MiB MALL) + Ubuntu 24.04.5 LTS + ROCm 10.2 (ROCprofiler-SDK 1.4+)
- **負荷区分**: **Tier 1（診断単発専用）**。実行中は 5%〜数倍のオーバーヘッドが出るため、**A/B 速度判定ラン（Tier 0）とは必ず分離**して単発実行すること。

## 1. 最重要トラップ（RDNA 3 `AUTO` モードでのゼロ読み回避）

RDNA 3（Navi3x: `gfx1100` / `gfx1101`）は、既定の GPU 電力モード `auto` のままだと **perfmon クロックがゲートオフされ、`GL2C_HIT` / `GL2C_MISS` / `FETCH_SIZE` / `GRBM_COUNT` / `SQ_INSTS_VALU` がすべて `0` を返す**（[ROCprofiler-SDK Docs](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html), [ROCm/rocm-systems #5953](https://github.com/ROCm/rocm-systems/issues/5953)）。

```bash
# 計測前: perfmon クロックを有効化（STABLE_STD 相当）
echo profile_standard | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level
# または: amd-smi set --perf-level STABLE_STD（ピーククロック固定で測る場合は profile_peak）

# 計測後: 通常の動的クロックへ必ず戻す
echo auto | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level
```

- **ROCm 10.2.0 固有仕様**: `gfx11` の `SQ` カウンタ（`SQ_WAVES` 等）は VMIDs 8–15 のみカウントするよう修正済みのため、デスクトップ描画（Display 環境）のノイズは自動除外される（[ROCm 10.2.0 Release Notes](https://rocm.docs.amd.com/en/latest/about/release-notes.html)）。
- **事前検証**: 初回のみ `rocprofv3 --list-avail` を実行し、実機の `gfx1101` + ROCm 10.2 で有効な基本カウンタ／派生メトリクス名を確認する。

## 2. `M10`（GPU メモリ階層・キャッシュ・演算ストール）推奨カウンタセット

RDNA 3 (`gfx11`) では CDNA (`gfx9`) の `TCC_*` ではなく **`GL2C_*`** を使用する。

### パス 1: L2 / EA メモリ階層 & 帯域（4 MiB L2 → 64 MiB MALL / GDDR6 624 GB/s）
```bash
rocprofv3 \
  --pmc "SQ_WAVES GRBM_COUNT GRBM_GUI_ACTIVE GL2C_HIT GL2C_MISS GL2C_EA_RDREQ GL2C_EA_WRREQ" \
  --output-format rocpd -d /tmp/rocprof_m10 -o m10_mem -- <target_cmd>
```

### パス 2: 演算利用率・帯域・LDS 競合（マルチパスを 1 ランで取る場合）
```bash
rocprofv3 \
  --pmc "SQ_WAVES GRBM_COUNT GL2C_HIT GL2C_MISS FETCH_SIZE WRITE_SIZE" \
  --pmc "SQ_INSTS_VALU MemUnitBusy GRBM_GUI_ACTIVE" \
  --replay-mode kernel --kernel-replay-beta-enabled \
  --output-format rocpd -d /tmp/rocprof_m10 -o m10_full -- <target_cmd>
```

### 派生計算式（集計スクリプト用）
- **L2 キャッシュヒット率 (%)**:
  `100.0 * sum(GL2C_HIT) / (sum(GL2C_HIT) + sum(GL2C_MISS))`
- **実効メモリ帯域 (GB/s)**:
  `(FETCH_SIZE + WRITE_SIZE) * 1024 / (kernel_duration_ns)`（`FETCH_SIZE`/`WRITE_SIZE` は KiB 単位、624 GB/s 理論上限に対する達成率を算出）
- **注意（`gfx11` 制約）**:
  - `GL2C_EA_RDREQ_32B/64B/128B` 等のサイズ分割カウンタはドライバ／ファーム依存で 0 になる報告があるため、まず基本の `GL2C_HIT` / `GL2C_MISS` / `GL2C_EA_RDREQ` / `GL2C_EA_WRREQ` / `FETCH_SIZE` / `WRITE_SIZE` を基準とする。
  - Thread Trace (`--att`) は `gfx1101` では Trace-only（`att-activity` は `gfx9` 専用）。PC Sampling は `host_trap`（time, min interval 512）のみ対応（`stochastic` は非対応）。

## 3. `M13`（カーネル起動回数・Host-GPU ディスパッチ隙間・同期ストール）

Avalon の GDN 融合（起動 53→39 回）や `SILVERTHRONE32` 系の起動削減、HIP Graph A/B の効果を切り分けるための軽量トレース：

```bash
rocprofv3 --hip-trace --kernel-trace --stats \
  --output-format rocpd -d /tmp/rocprof_m13 -o m13_trace -- <target_cmd>

# ROCprofiler-SDK 1.4+ は rocpd (SQLite) が正本（直接 csv 出力は非推奨）
rocpd convert -i /tmp/rocprof_m13/m13_trace_results.db --output-format csv -d /tmp/rocprof_m13/csv
```

- **確認すべき 4 指標**:
  1. `total_hip_launches_per_tok`: `kernel_trace` の総起動回数 ÷ 生成トークン数
  2. `host_dispatch_gap_pct`: `1 - (sum(kernel_busy_ns) / wall_time_ns)`（decode で 15% 超なら HIP Graph / 融合の最優先対象）
  3. `hip_sync_stall_ms`: `hip_api_stats` 中の `hipDeviceSynchronize` / `hipStreamSynchronize` 合計時間
  4. `stream_overlap_ratio_pct`: 複数ストリーム並列時の重複実行率

## 4. `agy`（Neon）向けトークン節約ルール

- `/tmp/rocprof_m10`・`/tmp/rocprof_m13` の生 DB / CSV はそのままプロンプトに読み込まない。
- 短い Python 集計ワンライナーで「実行時間上位 3 カーネルの `GL2C` ヒット率・帯域・起動回数・ディスパッチ隙間」だけを抽出し、`docs/agy/BENCHMARK_RECORD_SCHEMA.json` の `gpu_hw_counters` / `dispatch_sync` フィールド（約 300–400 トークン）に要約して記録する。

# R22 Lane 09: ABBA Scheduling and Statistical Screening Prototype

- **Repository / Branch**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`)
- **Hardware / Stack**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB GDDR6, 60 CUs, Wave32, 64 MiB MALL), Ubuntu 24.04.5 LTS, ROCm 10.2
- **Safe VRAM Caps**: `STRATA_HIP_SAFE_CAP_MIB=15872` (headless) / `15360` (display)
- **Track / Pillars**: Track A (`Delta-KLD == 0.0`), Pillar 5 (Fast Measurement) & Pillar 9 (ABBA Screening)
- **Date**: 2026-12-16
- **Deliverables**:
  - `tools/r22_abba_hardware_runner.py` (zero-dependency Python 3.10+ stdlib CLI & library)
  - `tools/test_r22_abba_hardware_runner.py` (deterministic `unittest` suite)

## 1. Purpose & Design

Unmeasured HIP, MALL, Q8, and speculative-decode opt-in flags across R20, R21, and R22 must remain **default OFF** until verified on the physical RX 7800 XT. Running naive sequential `AAAA -> BBBB` benchmarks on a 16 GiB RDNA3 GPU is vulnerable to thermal clock droop (`sclk_mhz` decay across consecutive runs), ambient environment leakage (`GPU_MAX_HW_QUEUES` or stale `STRATA_*` exports), silent VRAM/SSD spillover, and `Delta-KLD > 0` regressions.

`r22_abba_hardware_runner.py` closes this loop with a single zero-dependency orchestrator that:
1. Schedules **interleaved A-B-B-A blocks** (`repeats >= 1`, 2 pairs / 4 trials per block) so Arm A occupies slots `{0, 3}` (mean position `1.5`) and Arm B occupies slots `{1, 2}` (mean position `1.5`), exactly cancelling linear thermal/clock drift.
2. Enforces **strict pre-flight and post-flight hardware/correctness gates** on the fields supplied by its adapter.
3. Computes paired median/mean deltas (pair-level and drift-cancelled block-level), geometric mean speedup ratio, sign consistency, estimated linear drift slope, and a **deterministic bootstrap 95% confidence interval** (`random.Random(seed)`).
4. Emits a statistical **`PROMOTE` / `HOLD` / `REJECT`** screen alongside a machine-readable JSON receipt (`r22.abba.receipt.v1`) and a concise Markdown summary table.
5. Provides a deterministic **`SimulatedExecutor` (`--dry-run`)** so the entire scheduling, gating, statistical, and receipt pipeline is unit-tested in CI without a live GPU.

## 2. Opt-In Environment Flag Catalog Coverage

The built-in `FLAG_CATALOG` includes **39 candidate flag names**, including unintegrated prototypes. It is not a dispatch registry:
- **Core RX 7800 XT (R8–R19)**: 13 flags (`STRATA_HIP_BF16_SHORT_W32`, `STRATA_HIP_MMVQ_IL_RDNA3`, `STRATA_Q8_INPLACE`, `STRATA_HIP_GRAPH`, `STRATA_MALL_PREFETCH`, `STRATA_PREFILL_CHUNK`, `STRATA_HC_Q8`, `STRATA_HC_UP_EXACT_Q8`, `STRATA_HC_UP_COMPACT_Q8`, `STRATA_MTP_ROUND_CHAIN`, `STRATA_MTP_TAIL_RELAY`, `STRATA_R19_ADAPTIVE_SPEC_DEPTH`, `STRATA_KV_INT8_ZERO_SPILL`).
- **R20 (8 flags)**: `STRATA_R20_GDN_COMPACT_Q8`, `STRATA_R20_Q6_HEAD_PRUNE`, `STRATA_R20_MOE_CROSS_ROW_DMA`, `STRATA_R20_MOE_SHARED_FUSION`, `STRATA_R20_ARENA_PLANNER`, `STRATA_R20_SPEC_TREE_CODESIGN` (Track B), `STRATA_R20_QSA_KV_HOT_WINDOW` (Track B), `STRATA_R20_FA_W32_FUSED`.
- **R21 (9 flags)**: `STRATA_R21_GDN_STATE_VGPR_FUSE`, `STRATA_R21_QSA_QKNORM_ROPE_FUSE`, `STRATA_R21_ROUTER_W32_TOP8`, `STRATA_R21_SHARED_Q8_ACT_REUSE`, `STRATA_R21_MTP_DRAFT_HEAD_PRUNE`, `STRATA_R21_PREFILL_PREFIX_ELISION`, `STRATA_R21_PLE_WINDOW_DEDUP` (Track B), `STRATA_R21_HIP_GRAPH_SUPERNODE`, `STRATA_R21_RESIDUAL_DELTA_GATE` (Track B).
- **R22 (9 flags)**: `STRATA_R22_GDN_MFMA_RECURRENCE`, `STRATA_R22_QSA_W32_SPLITK_KV`, `STRATA_R22_MOE_PERSISTENT_DISPATCH`, `STRATA_R22_SHARED_EXPERT_Q8_PACK`, `STRATA_R22_MTP_SPEC_FUSED_VERIFY`, `STRATA_R22_MALL_PIN_HOT_SLABS`, `STRATA_R22_HIP_GRAPH_DECODE_LOOP`, `STRATA_R22_ADAPTIVE_KV_PRUNE` (Track B), `STRATA_R22_PREFILL_WMMA_STAGE`.

Arbitrary custom flags are also supported via repeatable `--flag KEY=VALUE`, and named suites (`r20-track-a`, `r21-track-a`, `r22-track-a`, `all-track-a`, `all-track-b`, `all-r20-r21-r22`) sweep each flag in isolation.

## 3. Pre-Flight & Post-Flight Gates

| Stage | Gate | Rule | Failure Code(s) |
| :--- | :--- | :--- | :--- |
| Pre-Flight | VRAM Safe Cap | `STRATA_HIP_SAFE_CAP_MIB` enforced at `15872` (headless) or `15360` (display); rejects overrides exceeding mode cap | `SAFE_CAP_MISMATCH`, `SAFE_CAP_EXCEEDS_MODE_LIMIT` |
| Pre-Flight | Forbidden Env | Strips ambient `GPU_MAX_HW_QUEUES`; rejects if explicitly requested in arm overrides | `FORBIDDEN_ENV_VAR` |
| Pre-Flight | Track A Isolation | Track A requires `kld_tolerance == 0.0` and forbids Track B / lossy flags | `TRACK_A_NONZERO_KLD_TOLERANCE`, `TRACK_A_ISOLATION_VIOLATION` |
| Pre-Flight | Mutual Exclusion | Blocks stacking lossy `STRATA_HC_Q8=1` with any exact Q8 flag | `MUTUAL_EXCLUSION_VIOLATION` |
| Post-Flight | Peak VRAM Cap | Every trial `peak_vram_mib <= safe_cap_mib` | `VRAM_CAP_EXCEEDED` |
| Post-Flight | 0-SSD Spill & Swap | Every trial `ssd_spill_bytes == 0` and `swap_bytes == 0` | `SSD_SPILL_DETECTED`, `SWAP_DETECTED` |
| Post-Flight | Delta-KLD Gate | Track A: `delta_kld == 0.0` & exact output hash match; Track B: `delta_kld <= kld_tolerance` (+ optional `needle_score`) | `KLD_DRIFT_TRACK_A`, `KLD_DRIFT_TRACK_B`, `OUTPUT_TOKEN_MISMATCH_TRACK_A` |
| Post-Flight | Structural Parity | Exact ABBA order, identical `expert_cache_slots` & `prompt_sha256`, wall-vs-round gap `<= 5%`, optional B-only dispatch receipts (`A == 0`, `B > 0`) | `ABBA_ORDER_MISMATCH`, `EXPERT_CACHE_SLOT_MISMATCH`, `WALL_ROUND_GAP_EXCEEDED`, `INACTIVE_CANDIDATE_FLAG` |

## 4. Statistical Verdict & Legacy Exit Codes

The generic subprocess interface trusts the caller's JSON and does not
authenticate the board, binary, input assets or selected runtime kernel.
It reports `execution_evidence=unverified`; dry runs report
`execution_evidence=simulated`. Both set `promotion_allowed=false`.
The legacy `PROMOTE` label/zero exit code means the statistical screen
passed, not that the candidate may be enabled by default.

| Verdict | Exit Code | Condition |
| :--- | :---: | :--- |
| **`PROMOTE`** | `0` | All pre-flight & post-flight gates pass, paired median & mean `Δ% >= +2.0%`, deterministic bootstrap 95% CI lower bound `> 0.0%`, and sign consistency `100%` (`<= 3` pairs) or `>= 75%` (`>= 4` pairs). |
| **`REJECT`** (Perf) | `1` | All gates pass, but paired median `Δ% <= -1.0%` or bootstrap 95% CI upper bound `< 0.0%`. |
| **`REJECT`** (Gate) | `2` | Any pre-flight or post-flight gate violation. |
| **`HOLD`** | `3` | All gates pass and no regression, but gain is below `+2.0%`, CI straddles `0.0%`, or pair signs are mixed; collect additional ABBA repeats. |

## 5. Usage Examples

### Dry-Run Single Flag (CI / No GPU)
```bash
python3 tools/r22_abba_hardware_runner.py \
  --arm r22-gdn-mfma-recurrence \
  --mode headless \
  --repeats 3 \
  --dry-run \
  --sim-speedup-pct 5.5 \
  --json-out /tmp/r22_l01_receipt.json \
  --md-out /tmp/r22_l01_summary.md
```

### Physical RX 7800 XT

For native Swift, use the [existing A/B runbook](../SWIFT_Q4LITE_AB.md)
and a registered `tools/bench_swift_q4lite.py --arm` with pinned
binary/assets, matching placement, route coverage and quality receipts.
Do not attempt to run unintegrated research flags by sweeping this catalog.

### Sweep All R22 Track A Flags (Dry-Run)
```bash
python3 tools/r22_abba_hardware_runner.py --suite r22-track-a --dry-run --repeats 2
```

### Verification Command
```bash
python3 -m unittest tools.test_r22_abba_hardware_runner -v
```

# R20 Lane 09: Data-Driven Roofline Counter Inverter & Dead-End Micro-Tuning Detector

- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA 3) — `624 GB/s` raw GDDR6, `74.6 TFLOP/s` FP16, `64 MiB` MALL (Infinity Cache).
- **Tool**: `tools/r20_roofline_counter_inverter.py` (zero-dependency Python 3.10+ CLI).
- **Tests**: `tools/test_r20_roofline_counter_inverter.py` (`unittest`).
- **Pillars**: #6 (Stop Micro-Tuning) & #7 (Roofline Re-Analysis).

## 1. Purpose

Prevent wasted engineering cycles on occupancy, LDS swizzle, wave32/64, or instruction-scheduling micro-tuning when empirical `rocprofv3` hardware counters prove a Strata stage (`GDN`, `HC`, `QSA`, `MoE`, `Target Head`, `MTP`) is fundamentally constrained by external GDDR6 byte volume.

The tool computes the empirical Roofline lower bound:

```text
t_dram_us           = dram_bytes / (emp_dram_bw_gbs * 1e3)
t_mall_us           = mall_bytes / (emp_mall_bw_gbs * 1e3)
t_compute_us        = fp16_ops   / (emp_fp16_tflops * 1e6)
conditional_time_us = max(t_dram_us, t_compute_us)
```

And inverts official throughput targets into hard byte-per-token ceilings:

| Regime | Target Throughput | Time Budget (`us/tok`) | Emp DRAM Ceiling @ `540 GB/s` | Raw DRAM Ceiling @ `624 GB/s` |
| :--- | ---: | ---: | ---: | ---: |
| `T1` | `260 tok/s` | `3,846.15 us` | `2,076.92 MB/tok` | `2,400.00 MB/tok` |
| `T3` | `1,000 tok/s` | `1,000.00 us` | `540.00 MB/tok` | `624.00 MB/tok` |
| `PREFILL` | `12,000 tok/s` | `83.33 us` | `45.00 MB/tok` | `52.00 MB/tok` |

If `current_dram_bytes_per_tok > emp_bw_max_bytes_per_tok`, no kernel micro-tuning can reach the target; the tool emits `required_byte_cut_bytes` / `required_byte_cut_pct` and blocks micro-tuning.

## 2. Input JSON Schema

### 2.1 Calibration JSON (`--calibration` or embedded `profile.calibration`)

```json
{
  "agent": "gfx1101",
  "clock_profile": "high",
  "emp_dram_bw_gbs": 540.0,
  "emp_mall_bw_gbs": 2200.0,
  "emp_fp16_tflops": 58.0,
  "launch_overhead_us": 3.5,
  "raw_dram_bw_gbs": 624.0,
  "peak_fp16_tflops": 74.6,
  "mall_size_mib": 64.0
}
```

### 2.2 Profile / `rocprofv3` Stage Counter JSON (`--profile`)

```json
{
  "agent": "gfx1101",
  "clock_profile": "high",
  "stages": [
    {
      "stage": "MoE",
      "duration_us": 2650.0,
      "dram_bytes": 1240000000,
      "mall_bytes": 180000000,
      "mall_hits": 150000,
      "mall_misses": 850000,
      "fp16_ops": 4800000000,
      "kernel_launches": 28,
      "working_set_bytes": 134217728
    }
  ]
}
```

Field aliases accepted for `rocprofv3` exports:
- `ea_rdreq_bytes` + `ea_wrreq_bytes` when `dram_bytes` is omitted.
- `flops` as an alias for `fp16_ops`.
- `dispatches` as an alias for `kernel_launches`.
- `mall_hit_rate` (`0.0..1.0`) overrides `mall_hits / (mall_hits + mall_misses)`.

### 2.3 `STRATA_ROUTE_STATS` Summary JSON (`--route-stats` or embedded `profile.route_stats`)

```json
{
  "regime": "T1",
  "tokens_per_step": 1.0,
  "stages": {
    "Target Head": {
      "duration_us": 410.0,
      "dram_bytes": 195000000,
      "fp16_ops": 800000000,
      "kernel_launches": 4
    }
  }
}
```

`mode` is accepted as an alias for `regime`; `accepted_tokens` or `batch_tokens` are accepted as aliases for `tokens_per_step`. `rocprofv3` counters take precedence over `STRATA_ROUTE_STATS` when both provide a stage field.

## 3. Calibration Guard

Before inverting any counters, `validate_calibration_match()` checks:
1. Both `calibration.agent` and `profile.agent` are non-empty and match (case-insensitive).
2. Both `calibration.clock_profile` and `profile.clock_profile` are non-empty and match (case-insensitive).

Any mismatch raises `CalibrationMismatchError` (CLI exit code `3`) unless `--allow-calibration-mismatch` is explicitly passed, which downgrades the guard to a visible report warning.

## 4. Decision Thresholds & Classification Hierarchy

Each stage is classified in strict priority order:

| Priority | Classification | Condition | Policy Action |
| :---: | :--- | :--- | :--- |
| 1 | `LAUNCH_BOUND` | `launch_overhead_ratio >= 0.35` AND `dram_bw_util_emp < 0.45` AND `compute_util_emp < 0.45` AND `mall_bw_util_emp < 0.45` | `FUSE_KERNELS_OR_CAPTURE_HIP_GRAPH` |
| 2 | `COMPUTE_BOUND` | `t_compute_us > 0` AND `t_compute_us >= t_dram_us` AND `t_compute_us >= t_mall_us` AND (`compute_util_emp >= 0.50` OR `AI >= emp_ridge_point`) | `ALLOW_COMPUTE_OR_ALGORITHMIC_OPT` |
| 3 | `MALL_BOUND` | `mall_hit_rate >= 0.65` AND (`t_mall_us > t_dram_us` OR (`mall_bw_util_emp >= 0.50` AND `dram_bw_util_emp < 0.45`)) | `OPTIMIZE_MALL_REUSE_AND_TILING` |
| 4 | `DRAM_BOUND` | Fallback when GDDR6 bandwidth dominates conditional time | `BLOCK_MICRO_TUNING_REQUIRE_BYTE_REDUCTION` if `dram_bw_util_emp >= 0.65`, else `INVESTIGATE_DRAM_EFFICIENCY_AND_CUT_BYTES` |

### Dead-End Micro-Tuning Blocker

- **Per-stage block**: `block_micro_tuning = true` when `classification == "DRAM_BOUND"` and `dram_bw_util_emp >= 0.65`.
- **Global block**: `global_micro_tuning_blocked = true` if any stage is blocked OR the active regime's target inversion sets `byte_reduction_mandatory = true` (`bytes_per_tok > emp_bw_max_bytes_per_tok`).
- **CI/Swarm gate**: Passing `--fail-on-blocked` exits with code `2` whenever `global_micro_tuning_blocked` is true.

## 5. CLI Usage

```bash
# Run built-in RX 7800 XT T1 demo
python3 tools/r20_roofline_counter_inverter.py --demo

# Run against empirical files and gate micro-tuning PRs
python3 tools/r20_roofline_counter_inverter.py \
  --calibration cal_gfx1101_high.json \
  --profile rocprof_t1.json \
  --route-stats strata_route_stats_t1.json \
  --format json \
  --fail-on-blocked
```

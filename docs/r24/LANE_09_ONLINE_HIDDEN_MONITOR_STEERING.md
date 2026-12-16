# R24 GPU-MCU Lane 09: Online In-WGP Hidden-State Monitoring & Real-Time Vector Steering

**Target Platform**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, 30 WGP / 60 CU, Wave32, 64 KiB CTA-LDS cap) on Ubuntu 24.04.5 LTS / ROCm 10.2  
**Repository**: `pengin0503/strata-RX7800XT`  
**Phase / Track**: Phase 3 — Track A (Read-Only Passive Monitor, `Delta-KLD = 0.0`) & Track B (Opt-In Online Vector Steering, default-OFF)  
**Header**: `engine/gpu_mcu/r24_online_hidden_monitor_steering.hpp` (`namespace strata::r24::gpu_mcu`)  
**Unit Test**: `tests/r24_online_hidden_monitor_steering_test.cpp`

## 1. Architecture Overview

Lane 09 implements Point 3 of the R24 GPU-MCU architecture: between-layer hidden-state introspection and optional real-time concept/refusal vector steering executed directly inside the dedicated **Control WGP** (256 threads = 8 Wave32s) with zero CPU roundtrip and no bulk activation dump to host RAM.

The engine enforces strict separation between two operating tracks:

1. **Track A — Passive Online Monitor (`MonitorOperatingMode::kPassiveMonitor`, default)**
   - Entry point `evaluate_passive(const float* hidden, ...)` accepts a read-only `const float*` view of `hidden[d_model]`, guaranteeing `Delta-KLD = 0.0` and bit-exact `0-ULP` invariance at the type-system level.
   - Evaluates exact dot product and cosine similarity against up to 16 registered probe vectors (`kMaxProbes = 16`, e.g., refusal direction, hallucination/uncertainty direction, state-transition probes) using `double` accumulation across the 256-thread / 8-Wave32 reduction topology.
   - Tracks a per-probe 4-state hysteresis machine (`kIdle -> kWarning -> kTriggered -> kCooldown -> kIdle`).
   - Emits a compact **32-byte** `MonitorEventRecord` to a lock-free GPU ring buffer (`MonitorRingBuffer<Capacity>`) **only** when `score >= threshold` (according to `ProbeTriggerDirection`) or a state-machine transition occurs.

2. **Track B — Online Vector Steering (`MonitorOperatingMode::kOnlineSteering`, opt-in, default-OFF)**
   - Gated by **both** `config.mode == MonitorOperatingMode::kOnlineSteering` and `config.steering_opt_in == 1` (default `0`). If either gate is unset, `evaluate_and_steer()` immediately delegates to read-only Track A (`0-ULP`).
   - When a probe triggers with `steer_on_trigger == 1` and `steering_alpha != 0.0f`:
     - Performs a read-only dry pass to validate finiteness (`std::isfinite`) and compute exact `||delta||_2`.
     - **Non-finite guard**: Any `NaN`/`Inf` in `hidden[]`, probe vector, or `steering_alpha` aborts intervention before any write, leaving `hidden[]` bit-exact untouched (`0-ULP`) and setting `kFlagNonFiniteGuarded`.
     - **Max-delta clamp**: If `max_delta_norm > 0` and `||delta||_2 > max_delta_norm`, rescales `delta` by `max_delta_norm / ||delta||_2` and sets `kFlagNormClamped`.
     - **Optional L2 norm preservation**: When `preserve_l2_norm` is enabled, rescales `h' = (h + delta) * (||h||_2 / ||h + delta||_2)` and sets `kFlagNormPreserved`.
   - When `alpha == 0.0f` or no probe triggers, skips the write pass completely (`0-ULP`).

## 2. ABI Layout & CTA-LDS Budget (`gfx1101`)

### `MonitorEventRecord` (32 bytes, `alignas(16)`, trivially copyable)

| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0..3` | 4 B | `token_pos` | Decode/prefill token position |
| `4..5` | 2 B | `layer_idx` | Transformer layer index |
| `6` | 1 B | `probe_id` | Registered probe slot `[0..15]` |
| `7` | 1 B | `flags` | Bitmask (`ThresholdCrossed`, `StateTransition`, `SteeringApplied`, `NormClamped`, `NormPreserved`, `NonFiniteGuarded`) |
| `8..9` | 2 B | `prev_state`, `next_state` | `ProbeState` transition pair |
| `10..11` | 2 B | `metric_kind`, `mode` | Metric (`Cosine`/`Dot`) & operating mode |
| `12..15` | 4 B | `score` | Primary score evaluated against threshold |
| `16..19` | 4 B | `dot_product` | Exact `dot(hidden, probe)` |
| `20..23` | 4 B | `hidden_l2_norm` | `||hidden||_2` prior to steering |
| `24..27` | 4 B | `applied_alpha` | `0.0f` in Track A; effective post-clamp alpha in Track B |
| `28..31` | 4 B | `seq_no` | Monotonic lock-free ring sequence number |

### Control WGP LDS Footprint
- `WgpReductionScratch` holds 8-Wave32 partial sums for `hidden_norm2`, 16 probe dots, 16 probe norms, `delta_norm2`, and `post_norm2`.
- Total size: **2,240 bytes** (`3.4%` of the `65,536`-byte `gfx1101` 64 KiB CTA-LDS cap), statically enforced via `static_assert(sizeof(WgpReductionScratch) <= kMaxCtaLdsBytes)`.
- Non-blocking lock-free `MonitorRingBuffer<Capacity>` uses power-of-2 bitmask indexing and atomic overwrite-oldest semantics so Control WGP never stalls decode latency on ring wraparound.

## 3. Bandwidth Comparison (40-Layer FP16 Dump vs Sparse GPU-MCU Ring)

`compute_bandwidth_comparison()` quantifies host-RAM / PCIe transfer savings between dumping full FP16 activations (`num_layers * d_model * 2 * num_tokens`) and emitting sparse 32-byte `MonitorEventRecord` entries (`emitted_events * 32`):

- **Workload**: 40 layers, `d_model = 5120`, FP16 (2 B/elem), 256 tokens (10,240 layer evaluations) with sparse refusal bursts + state-machine transitions (15 emitted events).
- **Full offline FP16 activation dump**: `104,857,600 B` (`100.00 MiB`, `23.44 MiB/s` at 60 tok/s).
- **Sparse GPU-MCU ring events**: `480 B` (`15 * 32 B`).
- **Bandwidth reduction**: **`99.99954%`** (`218,453x` reduction).

## 4. Hard Invariants & Verification Results

Compiled with:
```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror \
  -I/working_dir/c_8b7d42dce979610d/artifacts/r24_swarm/lane_09 \
  tests/r24_online_hidden_monitor_steering_test.cpp -o /tmp/r24_lane09_test
```

- **Compiler warnings**: `0` (verified under `-Wall -Wextra -Werror`).
- **Hard invariants**:
  - `alignas(16)` enforced on all ABI structs (`MonitorEventRecord`, `ProbeDescriptor`, `ProbeRuntimeState`, `OnlineMonitorConfig`, `WgpReductionScratch`, `MonitorRingBuffer`, `ProbeEvaluationResult`, `MonitorStepSummary`, `BandwidthComparisonReport`).
  - Zero environment-variable lookups (`std::getenv` / raw `atoi`).
  - `kDppBoundCtrl == true` statically enforced (zero `bound_ctrl=false`).
  - `sizeof(WgpReductionScratch) == 2240 B <= 65536 B` CTA-LDS cap.
- **Test Metrics (`ALL LANE 09 TESTS PASSED`, 0 failures)**:
  - **(a) Passive & `0-alpha` invariance**: `trackA_bit_diffs = 0`, `optOff_bit_diffs = 0`, `alpha0_bit_diffs = 0` (`0-ULP` verified including `-0.0f` and subnormals).
  - **(b) Exactness (16 probes, `d_model = 5120`)**: `max_dot_abs_err = 1.273e-11`, `max_cos_abs_err = 2.061e-08` vs double-precision reference.
  - **(c) Ring wraparound & bandwidth reduction**: `pushed = 200`, `cap = 64`, `overwritten = 136`, all 64 latest records intact in monotonic order; 40-layer FP16 dump `104,857,600 B` vs sparse `480 B` (`99.99954%` reduction, `218,453x`).
  - **(d) Steering, clamping & non-finite guards**:
    - Refusal suppression + clamp (`alpha = -2.0`, `cap = 0.5`): `cos 0.8000 -> 0.4472`, `||delta||_2 = 0.5000`.
    - Concept amplification + L2 preserve (`alpha = +1.5`): `cos 0.6000 -> 0.7731`, `||h||_2 4.0000 -> 4.0000`.
    - Non-finite guards (`NaN` probe, `Inf` alpha, `NaN` hidden): all aborted with `kFlagNonFiniteGuarded` and `0-ULP` preservation on `hidden[]`.

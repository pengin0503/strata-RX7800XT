# R22 Lane 08: Adaptive Tiered KV-Cache Compression Guard (Track B, Opt-In Experimental)

- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB GDDR6 VRAM, 624 GB/s peak bandwidth, 64 MiB MALL, Wave32, ROCm 10.2)
- **Repository**: `pengin0503/strata-RX7800XT`
- **Track Isolation**: **Track B ONLY** — completely isolated from Track A; **default OFF** (`STRATA_R22_TRACKB_TIERED_KV=0`).
- **Date**: 2026-12-16

## 1. Motivation: The 32K Decode Bandwidth Bottleneck

At 32K context (`seq_len = 32768`) on a 32-layer, 8-KV-head (GQA), `head_dim = 128` model, decoding a single token requires streaming the entire KV cache (both K and V) from GDDR6:

- **FP16 KV cache** (`2.0000 B/elem`, 64 B / 32-elem block): `4,294,967,296 B` (`4096.00 MiB`) per decode step — `6.8830 ms` at RX 7800 XT's 624 GB/s theoretical peak.
- **Q8_0 KV cache** (`1.0625 B/elem`, 34 B / 32-elem block): `2,281,701,376 B` (`2176.00 MiB`) per decode step — `3.6566 ms` at peak.

Uniformly quantizing the entire KV cache to 4-bit degrades attention sinks (initial tokens `[0, S)`) and local recency tokens (`[seq_len - W, seq_len)`), and risks catastrophic retrieval loss on needle-in-a-haystack queries where a single distant token in the cold middle suddenly dominates attention mass.

## 2. Architecture (`r22_tiered_kv_compression_guard.hpp`)

### 2.1 Three-Zone Token Classification
For sequence length `seq_len > S + W` (defaults `S = 64`, `W = 1024`):
1. **Sink Window `[0, S)`** (`TokenTier::LosslessSink`): Always preserved in lossless FP16 or Q8_0 (`0.0` error).
2. **Recent Window `[seq_len - W, seq_len)`** (`TokenTier::LosslessRecent`): Always preserved in lossless FP16 or Q8_0 (`0.0` error).
3. **Cold Middle `[S, seq_len - W)`** (`TokenTier::ColdQ4_0`): Compressed to symmetric 32-element Q4_0 (`18 B` packed per 32-element block: 2 B IEEE-754 FP16 scale `d = amax / 7.0f` + 16 B packed 4-bit signed nibbles in `[-7, +7]`, `0.5625 B/elem`) **only** when the per-head guard approves.

### 2.2 Per-Head Attention-Mass Kill-Switch & KLD/Drift Guard
Each KV head is evaluated independently (`TieredKvCompressionGuard::evaluate_head`) in strict priority order:
1. `STRATA_R22_TRACKB_TIERED_KV` disabled (default `0`) -> `Lossless` (`OptInDisabled`).
2. `seq_len <= S + W` -> `Lossless` (`SequenceBelowColdThreshold`).
3. Non-finite metric (`NaN`/`Inf`) -> instant fallback (`NonFiniteMetric`).
4. **Needle-in-a-Haystack Protection**: `cold_attn_mass > cold_attn_mass_threshold` (default `0.05`, 5%) -> instant per-head fallback to lossless (`ColdAttentionMassSpike`), leaving unaffected heads compressed.
5. **Quality Guard**: `estimated_kld > kld_threshold` (default `0.005`) or `max_abs_drift > max_abs_drift_threshold` (default `0.15`) -> instant per-head fallback (`KldDriftGuardTripped`).
6. **Cooldown / Sticky Lock**: After any kill-switch trip, the head remains lossless for `fallback_cooldown_steps` (default `64`, or sticky lossless when `sticky_fallback_on_trip = true`) to prevent thrashing.

### 2.3 Hard Invariants Verified
- **Default-OFF opt-in**: `STRATA_R22_TRACKB_TIERED_KV=0` when unset or `"0"`.
- **Uncached dynamic env parsing**: Zero static-cached `std::getenv` calls; toggling the env variable dynamically within the same process takes effect immediately.
- **Safe numeric parsing**: Zero raw C `atoi`-family calls; uses `std::strtoul` and `std::strtof` with `endptr` and finite/range checks.
- **Alignment**: `alignas(16)` enforced with `static_assert(alignof(...) >= 16U)` on all structs (`BlockQ4_0`, `BlockQ8_0`, `TieredKvConfig`, `HeadGuardState`, `HeadKillSwitchDecision`, `KldDriftMetrics`, `BandwidthReport`).
- **DPP safety**: Zero unsafe DPP bound-control hazards.

## 3. Verified Metrics (`g++ -std=c++20 -O2 -Wall -Wextra`)

Command executed:
```bash
g++ -std=c++20 -O2 -Wall -Wextra \
  -Iartifacts/r22_swarm/lane_08/engine/include \
  artifacts/r22_swarm/lane_08/engine/tests/r22_tiered_kv_compression_guard_test.cpp \
  -o /tmp/r22_l08_test && /tmp/r22_l08_test
```

### 3.1 Functional & Safety Verification
| Check | Result | Exact Measured Value |
| --- | --- | --- |
| Struct alignment (`alignas(16)`) | PASS | `alignof == 16` across all 7 structs |
| Default-OFF (`STRATA_R22_TRACKB_TIERED_KV=0` / unset) | PASS | `0` compressed heads, `0 B` saved, `0.0%` change |
| Dynamic uncached env toggle | PASS | Live `0 -> 1 -> 0` toggle verified in-process |
| Sink `[0, 64)` lossless preservation | PASS | `max_abs_err = 0.0` (bit-exact) |
| Recent `[seq-1024, seq)` lossless preservation | PASS | `max_abs_err = 0.0` (bit-exact) |
| Cold middle Q4_0 quantization (`seq=2048`, 960 cold tokens) | PASS | `cold_q4_max_err = 0.107056` |
| Needle-in-a-haystack spike (`cold_attn_mass = 0.38 > 0.05` on Head 3) | PASS | Instant fallback (`ColdAttentionMassSpike`), `needle_err = 0.0`, `7/8` other heads stay compressed |
| KLD drift guard trip (Head 5) | PASS | `kld = 0.224624 > 0.005` -> instant fallback (`KldDriftGuardTripped`) |

### 3.2 Exact 32K Decode KV Bandwidth Reduction (32L, 8 KV Heads, `head_dim = 128`, `S = 64`, `W = 1024`)
At `seq_len = 32768`: `1088` hot lossless tokens (`3.3203%`) and `31680` cold Q4_0 tokens (`96.6797%`).

| Configuration | Baseline / Step | Tiered / Step | Saved / Step | BW Reduction | Speedup | RX 7800 XT Peak Read |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 -> Tiered (8/8 heads) | `4096.0000 MiB` (`4,294,967,296 B`) | `1249.7500 MiB` (`1,310,457,856 B`) | `2846.2500 MiB` (`2,984,509,440 B`) | **69.4885%** | **3.2775x** | `6.8830 ms -> 2.1001 ms` |
| FP16 -> Tiered (7/8 heads, 1 needle fallback) | `4096.0000 MiB` | `1605.5312 MiB` | `2490.4688 MiB` | **60.8025%** | **2.5512x** | `6.8830 ms -> 2.6980 ms` |
| Q8_0 -> Tiered (8/8 heads) | `2176.0000 MiB` (`2,281,701,376 B`) | `1186.0000 MiB` (`1,243,611,136 B`) | `990.0000 MiB` (`1,038,090,240 B`) | **45.4963%** | **1.8347x** | `3.6566 ms -> 1.9930 ms` |

## 4. Next Step for Physical RX 7800 XT A/B Validation
Wire `TieredKvCompressionGuard` into the Track B experimental decode attention dispatch behind `STRATA_R22_TRACKB_TIERED_KV=1` and run paired 32K decode + RULER/Needle-in-a-Haystack A/B benchmarks on physical `gfx1101` hardware before any default promotion.

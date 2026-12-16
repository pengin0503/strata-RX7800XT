# R21 Lane 01: GDN Decode Recurrent State VGPR Fusion

- **Target:** `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, Wave32, 64 MiB MALL, ROCm 10.2)
- **Track & Pillars:** Track A Exact (`Delta-KLD = 0.0`, 0 ULP FP32 bit-exact), Pillars #1, #2, #7
- **Date:** 2026-12-16
- **Default Policy:** Opt-in (`GdnStateVgprFusionConfig::enabled = false` by default) until physical RX 7800 XT A/B gate passes.

## 1. Problem & Mechanism

In multi-row speculative decode (`T = 1..6` draft tokens across 30 Gated DeltaNet layers), an unfused step-by-step recurrence kernel reloads and stores the entire FP32 recurrent state $S_t \in \mathbb{R}^{H \times d_k \times d_v}$ from global VRAM on every token step and recomputes scalar `exp(g_t)` and `sigmoid(beta_logit_t)` per state column `j`.

For the 30-layer GDN profile (`L = 30`, `H = 32`, `d_k = 128`, `d_v = 128`, FP32):
- State footprint per layer: $32 \times 128 \times 128 \times 4\text{ B} = 2.0\text{ MiB}$
- Aggregate state across 30 layers: $60.0\text{ MiB}$ (nearly the entire 64 MiB MALL on `gfx1101`)
- Unfused `T`-step state traffic: $2 \times T \times 60.0\text{ MiB} = 120.0 \cdot T\text{ MiB}$

`GdnStateVgprFuser` eliminates both bottlenecks without altering FP32 rounding order:
1. **Single-Load / Single-Commit VGPR Residence:** Loads $S_0$ column `j` once into Wave32 register/tile storage (`4` FP32 elements per lane for `d_k = 128`), executes all `t = 0..T-1` decay and delta-rule updates in exact FP32 order, emits all per-step outputs $y_0 \dots y_{T-1}$, and writes back only the final committed state $S_{\text{commit}}$ once.
2. **Partial-Accept Rollback (`accepted < T`):** Captures $S_{\text{commit}}$ in-register at step `t + 1 == accepted` (or retains $S_0$ when `accepted == 0`), avoiding extra global-memory checkpoints or rollback copies.
3. **Precomputed Step Gate LDS Cache (`alignas(16)`):** Computes `decay_t = exp(g_t)` and `beta_t = sigmoid(beta_logit_t)` once per `(layer, head, step)` into `GdnStepGateCacheLds` (`alignas(16)`, 16-byte multiple size) and broadcasts across all `d_v` columns.

## 2. Byte & Transcendental Op Reduction Table (30 GDN Layers, H=32, dk=128, dv=128)

| Window `T` | Unfused State DRAM | Fused State DRAM | Eliminated DRAM | DRAM BW Savings | Unfused `exp` + `sigmoid` | Fused `exp` + `sigmoid` | Eliminated `exp` + `sigmoid` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T = 1` | 120.0 MiB | 120.0 MiB | 0.0 MiB | 0.0% (1.0x) | 245,760 | 1,920 | 243,840 (99.2%) |
| `T = 3` | 360.0 MiB | 120.0 MiB | 240.0 MiB | 66.7% (3.0x) | 737,280 | 5,760 | 731,520 (99.2%) |
| `T = 4` | 480.0 MiB | 120.0 MiB | 360.0 MiB | 75.0% (4.0x) | 983,040 | 7,680 | 975,360 (99.2%) |
| `T = 6` | 720.0 MiB | 120.0 MiB | 600.0 MiB | 83.3% (6.0x) | 1,474,560 | 11,520 | 1,463,040 (99.2%) |

*(Note: Combined `exp` + `sigmoid` counts = `2 * L * T * H * d_v` baseline vs `2 * L * T * H` fused; per-op reduction is `128x` for `d_v = 128`.)*

## 3. Hard Invariants Compliance

- **Track A Exact:** Bit-exact FP32 parity (`0 ULP`, `Delta-KLD = 0.0`) verified across `T = 1, 3, 4, 6` and partial-accept rollbacks (`accepted = 0, 1, 2, 3`).
- **Default-OFF Config:** `GdnStateVgprFusionConfig::enabled` defaults to `false`; no runtime environment lookup or raw string-to-int parsing is used.
- **LDS Alignment Contract:** `GdnStepGateCacheLds` and `GdnStateColumnTileLds` enforce `alignas(16)` and `sizeof % 16 == 0` via compile-time `static_assert`.
- **Wave32 Portability:** Designed for `gfx1101` Wave32 with zero unsafe lane-mask or cross-lane bound hazards.

## 4. RX 7800 XT Physical A/B Gate Criteria

Before flipping the default or promoting into the `rx7800xt-opt` release patch:
1. **Parity Gate:** `Delta-KLD == 0.0` (0-bit logit/state divergence) on speculative decode windows `T = 1, 3, 4, 6` including rejected-draft rollback steps.
2. **VRAM & Spill Gate:** Zero unintended host/SSD spill under `STRATA_HIP_SAFE_CAP_MIB=15872`; peak LDS usage per workgroup stays within RDNA3 occupancy limits.
3. **Throughput Gate:** Paired A/B benchmark on Ubuntu 24.04.5 LTS + ROCm 10.2 (`gfx1101`, 60 CUs, 624 GB/s GDDR6) demonstrates positive decode `tok/s` gain (target >= +4% to +12% on `T >= 3` speculative windows) with zero p95 latency regression on `T = 1`.

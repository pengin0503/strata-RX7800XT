# R20 Lane 06 — Track B Opt-In Adaptive Speculative Decoding & Confidence-Gated Draft Engine

- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB GDDR6, 624 GB/s peak / ~520 GB/s sustained, 64 MiB MALL Infinity Cache, ROCm 10.2, Ubuntu 24.04.5 LTS)
- **Branch / Track**: `rx7800xt-opt` — **Track B (Separate Opt-In Experimental Arm, Default-OFF)**
- **Pillar**: #4 — Algorithm Co-Design Beyond Fixed `T = 3`
- **Date**: 2026-12-16
- **Implementation**:
  - `engine/include/strata/spec/r20_adaptive_spec_engine.hpp`
  - `engine/tests/r20_adaptive_spec_engine_test.cpp`

## 1. Motivation & Roofline Objective

Fixed draft horizon `T = 3` leaves significant RX 7800 XT memory bandwidth on the table at both ends of the acceptance spectrum:
- **Low-acceptance reasoning (`alpha ~ 0.25`)**: Steps 2 and 3 rarely survive target verification, wasting ~160 MB per draft-head read plus incremental verification KV/activation reads.
- **High-acceptance boilerplate/template (`alpha ~ 0.92`)**: Fixed `T = 3` caps expected commits at ~3.55 tokens/round, under-amortizing the multi-gigabyte target verification read.

`AdaptiveSpecEngine` minimizes modeled effective bytes per committed token over `T in {1, 2, 3, 4, 6}`:

$$J(T; \hat{\alpha}) = \frac{B(T)}{E[\text{commits}(T; \hat{\alpha})]}$$

where:
- $E[\text{commits}(T; \hat{\alpha})] = \frac{1 - \hat{\alpha}^{T+1}}{1 - \hat{\alpha}}$ (exact geometric expectation including the target bonus/correction token).
- $B(T) = B_{\text{target\_base}} + T \cdot \left( B_{\text{draft\_step}}(1 - r_{\text{MALL}}) + B_{\text{verify\_per\_tok}} + t_{\text{launch}} \cdot \text{BW}_{\text{eff}} \right)$, capturing the 160 MB draft-head read, conservative 64 MiB MALL reuse credit, incremental verification traffic, and HIP kernel launch latency.

## 2. Core Mechanisms

1. **Unbiased Geometric Ratio-EWMA Acceptance Estimator**:
   - After each round with `executed` draft steps and `committed` tokens (`accepted = committed - 1`), the engine computes `tested = min(accepted + 1, executed)`.
   - Because $\frac{E[\text{accepted}]}{E[\text{tested}]} = \alpha$ identically for any $T \ge 1$, maintaining separate EWMAs for `accepted` and `tested` yields an unbiased online estimate $\hat{\alpha}$ even as $T$ adapts dynamically.
2. **Per-Step Draft Confidence / Margin Early-Cutoff**:
   - After each completed draft step $k < T_{\text{plan}}$, `should_continue_draft()` evaluates `top1_prob`, `top1 - top2` `logit_margin`, and cumulative survival probability $\prod_{j=1}^k p_j$.
   - When any gate falls below threshold (`min_top1_prob = 0.22`, `min_logit_margin = 0.45`, `min_cumulative_prob = 0.20`), drafting halts immediately, skipping the remaining $(T_{\text{plan}} - k) \times 160\text{ MB}$ draft-head reads before target verification.
3. **Hysteresis**:
   - Switching away from the active horizon requires at least a `1.5%` modeled $B(T)/E[\text{commits}(T)]$ improvement (`min_hysteresis_gain = 0.015`) to prevent horizon oscillation.

## 3. Safety Rails & Hard Invariants

- **Default-OFF**: `AdaptiveSpecConfig::enabled` defaults to `false`. When OFF, `plan_draft_horizon()` always returns `T = 3` and `should_continue_draft()` bypasses early cutoff.
- **Zero Target / Budget Tampering**: `allow_target_verify_mutation` and `allow_reasoning_budget_mutation` are hard-validated to `false`; setting either to `true` forces `RollbackReason::InvalidConfig` and pins `T = 3`. Target verification logits, rejection sampling, and thinking/reasoning token budgets are untouched.
- **Automatic Rollback to Fixed `T = 3`**:
  - *Throughput Regression Guard*: Anchors `baseline_tok_per_sec` over `warmup_rounds` at fixed `T = 3`. If slow-EWMA realized committed `tok/s` drops below `0.88 * baseline_tok_per_sec` for `regression_patience = 8` consecutive rounds, the engine rolls back to `T = 3` (`RollbackReason::ThroughputRegression`) and bypasses early cutoff.
  - *Acceptance Variance Spike Guard*: Tracks micro-window (`8`-round) empirical acceptance standard deviation. If `stddev > 0.28` for `2` consecutive windows, the engine rolls back to `T = 3` (`RollbackReason::AcceptanceVarianceSpike`).
- **Code Hygiene Invariants**: Zero `static const ... std::getenv`, zero raw `atoi(getenv)`, zero hidden global state.

## 4. C++20 Simulation Verification (N = 2,000 Rounds / Regime)

Compiled with `g++ -std=c++20 -O2 -Wall -Wextra -Werror` (0 warnings, exit code 0):

| Workload Regime | Fixed `T=3` (MB/tok) | Track B (MB/tok) | Bytes/tok Delta | Modeled `tok/s` Delta | `avg_T_plan` / `avg_T_exec` | Cutoff Skips | Rollback |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| Novel Hard Reasoning (`alpha=0.25`) | 2236.75 | 2069.18 | **-7.49%** | **+8.10%** | 1.24 / 1.06 | 371 | `none` |
| Mixed Code / JA (`alpha=0.65`) | 1283.68 | 1237.90 | **-3.57%** | **+3.70%** | 3.70 / 2.58 | 2,225 | `none` |
| Repetitive Template (`alpha=0.92`) | 851.35 | 655.20 | **-23.04%** | **+29.94%** | 5.98 / 5.96 | 23 | `none` |

All unit checks passed: default-OFF lock, invalid-config rejection, Roofline monotonicity across `{1, 2, 3, 4, 6}`, per-gate confidence cutoff (`low_top1_prob`, `low_logit_margin`, `low_cumulative_prob`), throughput-regression rollback, and variance-spike rollback.

## 5. Independent Quality, Needle, and KLD Acceptance Gates (Physical RX 7800 XT Promotion)

Track B remains **strictly opt-in (default-OFF)** until all independent hardware gates pass on physical RX 7800 XT (`gfx1101`, ROCm 10.2) in paired A/B evaluation against fixed `T = 3`:

1. **Lossless Distribution Gate (`Delta-KLD`)**:
   - **Pass criterion**: `Delta-KLD == 0.0` (exact lossless equivalence within floating-point reduction tolerance `<= 1e-6` nats on greedy and temperature-sampled logit traces across >= 512 prompts). Any drift in target verification probabilities is an immediate fail.
2. **Long-Context Needle-in-a-Haystack (NIAH) Gate**:
   - **Pass criterion**: 100% parity (0% regression) vs. fixed `T = 3` across 4K, 16K, and 32K context depths (both English and Japanese needles) with identical KV cache quantization and zero reasoning-budget truncation.
3. **Reasoning & Code Quality Parity Gate**:
   - **Pass criterion**: Exact token-stream identity under greedy decoding (`temperature = 0`, fixed seed) and non-inferiority (`|Delta| <= 0.2%`) on math/reasoning and JA/code benchmarks, verifying zero tampering with `<think>` / reasoning token budgets.
4. **Paired Hardware Throughput & Safety Gate**:
   - **Pass criterion**: Net positive committed `tok/s` on extreme regimes (novel reasoning and repetitive template), non-regression (`>= -1.0%`) on mixed code/JA, `0` unexpected SSD/host spills (`STRATA_HIP_SAFE_CAP_MIB=15872`), and verified automatic rollback under synthetic stress injection.
5. **Static & Build Invariant Gate**:
   - **Pass criterion**: `audit_shared_align.py` (`P0=0 P1=0 P2=0`), zero `static const ... std::getenv`, zero raw `atoi(getenv)`, and clean `-Wall -Wextra` build.

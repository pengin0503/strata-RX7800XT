# R21 Lane 09 — Track B Opt-In Spec: Residual-Delta Saturation Gate & Entropy-Aware Draft Shortlist Controller

**Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, ROCm 10.2)  
**Track**: **Track B (Separate Opt-In Experimental Arm)** — Pillars #4 & #7  
**Status**: Self-contained C++20 reference header + unit test (`default-OFF`)  
**Date**: 2026-12-16

## 1. Scope & Separation from Track A

Track A enforces strict lossless equivalence (`KLD = 0.0`). Track B is an isolated, **opt-in-only** algorithm co-design arm for exploratory throughput gains beyond `KLD = 0.0` where bounded, audited quality budgets are explicitly accepted by the operator.

- **Default-OFF**: `TrackBConfig::enable_track_b_opt_in`, `enable_residual_delta_gate`, and `enable_entropy_shortlist_gate` all default to `false`. With default configuration, both controllers are strict no-ops (zero MoE-FFN bypasses, full `248,320` draft vocab).
- **Zero Hidden Triggers**: No `std::getenv` reads and no unchecked AMD DPP / wave-level flags. Every switch is passed explicitly via `TrackBConfig`.

## 2. Mechanisms

### 2.1 `ResidualDeltaGate` (Pillar #4)
Tracks per-layer relative residual norm on deep candidate MoE layers:
$$r_l = \frac{\|\Delta_l\|_2}{\|h_l\|_2 + \epsilon}$$

Optional MoE-FFN bypass is permitted **only** when all conditions hold simultaneously:
1. `enable_track_b_opt_in == true` and `enable_residual_delta_gate == true`.
2. Kill-switch is not tripped (`latest_kld <= max_kld_budget` and `needle_passed == true`).
3. Layer `l` is **not** a protected anchor layer (first `anchor_prefix_layers` and last `anchor_suffix_layers`, with a hard-coded floor excluding layer `0` and layer `L - 1`).
4. Layer `l` is **not** a QSA attention layer (`mark_qsa_layer(l)` hard-blocks bypass).
5. `r_l < saturation_threshold` (default `0.03`) for at least `min_consecutive_saturated_steps` consecutive token steps (default `2`).
6. Adjacent-layer bypasses within the same token step remain below `max_consecutive_bypassed_layers` (default `1`).

### 2.2 `EntropyDraftShortlistGate` (Pillar #7)
Computes numerically stable Shannon entropy $H(p)$ (in nats) of draft logits and selects an adaptive shortlist size $K_{\text{short}}$:
- $H \le 0.50 \rightarrow K_{\text{short}} = 256$ (`TierLowEntropy`)
- $0.50 < H \le 1.50 \rightarrow K_{\text{short}} = 1{,}024$ (`TierMidEntropy`)
- $1.50 < H \le 2.50 \rightarrow K_{\text{short}} = 4{,}096$ (`TierHighEntropy`)
- $H > 2.50$ (or Track B OFF / kill-switch tripped / non-finite logits) $\rightarrow$ **full `248,320` vocab fallback** (`is_full_vocab_fallback = true`).

### 2.3 Latched Kill-Switch & Rollback
Any of the following immediately latches `kill_switch_tripped = true`, blocking all MoE-FFN bypasses and forcing full `248,320` vocab on the draft shortlist:
- `latest_kld > max_kld_budget` (`KillSwitchReason::KldBudgetExceeded`)
- Needle check failure (`KillSwitchReason::NeedleCheckFailed`)
- Any `NaN`/`Inf` or negative norm/entropy/KLD input (`KillSwitchReason::NonFiniteMetric`)

The kill-switch does **not** auto-clear on subsequent low-KLD readings; it requires explicit operator/harness revalidation via `reset_kill_switch_after_revalidation()`.

## 3. Mandatory Track B Promotion & Acceptance Gates

Before any Track B configuration may be promoted from experimental opt-in to a recommended preset, it **must** pass all three gates on the target `gfx1101` / ROCm 10.2 runtime against the Track A (`KLD = 0.0`) baseline:

| Gate | Requirement | Failure Action |
| :--- | :--- | :--- |
| **Held-Out KLD** | Mean & P95 token KLD $\le 0.015$ nats on held-out calibration + evaluation prompts (non-overlapping with threshold tuning data) | Trip `KldBudgetExceeded` kill-switch; reject config |
| **JA / Code Quality** | Zero statistically significant regression on Japanese generation fluency/accuracy and code synthesis pass-rate vs. Track A baseline | Block promotion; tighten `saturation_threshold` or raise `K_short` |
| **Needle 3/3** | **3/3 (100%)** exact retrieval across short, mid, and long-context Needle-in-a-Haystack probes | Trip `NeedleCheckFailed` kill-switch; immediate rollback to Track A |

## 4. Verification Command

```bash
g++ -std=c++20 -O2 -Wall -Wextra \
  -I/working_dir/c_8b7d42dce979610d/artifacts/r21_swarm/lane_09/engine/include \
  /working_dir/c_8b7d42dce979610d/artifacts/r21_swarm/lane_09/engine/tests/r21_residual_delta_gate_test.cpp \
  -o /tmp/r21_residual_delta_gate_test && /tmp/r21_residual_delta_gate_test
```

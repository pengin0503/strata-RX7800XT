# R20 Lane 10: Multi-Objective Pareto Frontier & Conflict-Aware Arm Composition Search Engine

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, 16 GiB VRAM, ROCm 10.2, `STRATA_HIP_SAFE_CAP_MIB=15872`)
- **Pillar**: #9 — Automated Search & Data-Driven Approach
- **Date**: 2026-12-16
- **Implementation**: `tools/r20_pareto_arm_search.py` (zero-dependency Python 3.10+ CLI)
- **Verification**: `tools/test_r20_pareto_arm_search.py` (`unittest`)

## 1. Scope & R8–R20 Opt-In Arm Taxonomy

All opt-in R8–R20 arms are registered in `DEFAULT_ARMS` with explicit track ownership, environment variable bindings, and conflict groups:

- **Track A (Exact, `max_kld == 0.0`)**:
  - `hip-bf16-short-w32` (R8, `STRATA_HIP_BF16_SHORT_W32=1`)
  - `hip-mmvq-il-rdna3` (R9, `STRATA_HIP_MMVQ_IL_RDNA3=1`)
  - `q8-inplace` (R10, `STRATA_Q8_INPLACE=1`)
  - `hip-graph-linux` (R11, `STRATA_HIP_GRAPH=1`)
  - `mall-prefetch-l2` (R12, `STRATA_MALL_PREFETCH=1`)
  - `prefill-auto-16k` (R13, `STRATA_PREFILL_CHUNK=16384`)
  - `hc-up-exact-q8` (R15, `STRATA_HC_UP_EXACT_Q8=1`)
  - `hc-up-compact-q8` (R16, `STRATA_HC_UP_COMPACT_Q8=1`)
  - `mtp-round-chain` (R17, `STRATA_MTP_ROUND_CHAIN=1`)
  - `mtp-tail-relay` (R18, `STRATA_MTP_TAIL_RELAY=1`)
  - `r19-adaptive-spec-depth` (R19, `STRATA_R19_ADAPTIVE_SPEC_DEPTH=1`)
  - `r20-flash-attn-wave32-fused` (R20, `STRATA_R20_FA_W32_FUSED=1`)
- **Track B (Co-Design / Bounded-KLD)**:
  - `hc-lossy-q8` (R14, `STRATA_HC_Q8=1`)
  - `r19-kv-int8-zero-spill` (R19, `STRATA_KV_INT8_ZERO_SPILL=1`)
  - `r20-spec-tree-codesign` (R20, `STRATA_R20_SPEC_TREE_CODESIGN=1`)

## 2. Explicit Mutual-Exclusion Conflict Matrix

`ArmConflictMatrix.validate()` enforces five layers of conflict rejection before any arm composition can enter enumeration, Pareto extraction, or physical benchmarking:

| Rule ID | Mutually Exclusive Set | Rationale |
| :--- | :--- | :--- |
| `MX-HC-UP-Q8` | `hc-up-exact-q8` vs `hc-up-compact-q8` | Single ownership of exact Q8 hot-cache up-projection kernel. |
| `MX-MTP-SCHEDULER` / `MX-MTP-TAIL-VS-R19-R20` / `MX-R19-SPEC-VS-R20-TREE` | `mtp-round-chain` vs `mtp-tail-relay` vs `r19-adaptive-spec-depth` vs `r20-spec-tree-codesign` | Single ownership of the MTP / speculative draft-verify scheduling loop. |
| `MX-LOSSY-HC-Q8-VS-EXACT-Q8` | `hc-lossy-q8` vs `{hc-up-exact-q8, hc-up-compact-q8, q8-inplace}` | Never stack lossy `STRATA_HC_Q8=1` with exact Q8 paths. |
| `MX-ENV-LOSSY-HC-Q8-VS-EXACT-Q8` | Raw env `STRATA_HC_Q8=1` vs any `exact_q8` arm | Prevents accidental lossy env contamination even when `hc-lossy-q8` arm is unnamed. |
| `MX-TRACK-A-ISOLATION` | Track A mode vs any Track B arm or `STRATA_HC_Q8=1` | Preserves strict Track A exactness during search. |

Additional guards reject duplicate arm names, unknown arm names, conflict-group overlaps, and conflicting environment variable values (`MX-ENV-COLLISION`).

## 3. 4D Multi-Objective Pareto Frontier & Track Isolation

Each valid composition is aggregated across its physical samples using mean throughput (`decode_tok_s`, `prefill_tok_s`) and conservative worst-case safety bounds (`max(peak_vram_mib)`, `max(max_kld)`).

- **Objective Vector**: `(decode_tok_s [max], prefill_tok_s [max], peak_vram_mib [min], max_kld [min])`
- **Dominance**: Vector $A$ dominates $B$ iff $A$ is at least as good as $B$ on all four dimensions and strictly better on at least one.
- **Hard Hardware Ceiling**: Any point with `peak_vram_mib > 15872.0` MiB (`STRATA_HIP_SAFE_CAP_MIB`) is quarantined and excluded from both frontiers.
- **Strict Track A vs Track B Isolation**:
  - **Track A Frontier**: Contains only Track A compositions with exact `max_kld == 0.0`. If a Track A composition records `max_kld > 0.0`, it is quarantined (`track_a_kld_nonzero`) rather than silently demoted.
  - **Track B Frontier**: Evaluated independently over Track B compositions (optionally bounded by `--track-b-max-kld`). Track B points never compete with or dominate Track A points.

## 4. Budgeted UCB1 + Sequential ABBA Physical Search Loop

Physical RX 7800 XT benchmarking is expensive and sensitive to GPU thermal/clock drift. `recommend_next_experiment()` implements a deterministic closed-loop selector:

1. **Candidate Generation**: Enumerates only conflict-free combinations up to `max_stack_size` within the requested track.
2. **Utility & Synergy Prior**:
   - Observed combinations use their empirical normalized multi-objective utility (weighted `decode=0.55`, `prefill=0.25`, `vram_headroom=0.15`, `kld_penalty=0.05` relative to baseline).
   - Untested combinations receive an additive gain prior from tested constituent singletons: $\hat{U}(S) = U_{\text{base}} + \sum_{a \in S} (U(\{a\}) - U_{\text{base}})$.
3. **Budget-Scaled UCB1**:
   $$\text{UCB1}(S) = \hat{U}(S) + c \sqrt{\frac{\min(B, 10)}{10}} \sqrt{\frac{\ln(N + 2)}{\max(n_S, 0.5)}}$$
   where $B$ is `budget_remaining`, $N$ is total valid trials, and $n_S$ is prior samples for $S$. Tie-breaking is deterministic: `(score desc, prior_samples asc, stack_size asc, canonical_arms asc)`.
4. **Sequential ABBA Schedule**: The single top candidate `B` is paired against the current track leader (or baseline `()`) as a 4-step `A -> B -> B -> A` schedule with fully resolved environment variables to cancel thermal/boost drift on physical RX 7800 XT.
5. **Loop Termination**: When `budget_remaining <= 0`, returns `status: "budget_exhausted"` cleanly.

## 5. CLI Usage

```bash
# 1. Validate a proposed arm stack against the conflict matrix
python3 tools/r20_pareto_arm_search.py validate \
  --arms hip-bf16-short-w32 hc-up-exact-q8 mtp-round-chain --track track_a

# 2. Enumerate valid Track A combinations up to stack size 2
python3 tools/r20_pareto_arm_search.py enumerate --track track_a --max-stack 2

# 3. Extract isolated Track A and Track B Pareto frontiers
python3 tools/r20_pareto_arm_search.py frontier --observations bench_obs.jsonl

# 4. Recommend the single highest-information next physical ABBA experiment
python3 tools/r20_pareto_arm_search.py recommend \
  --observations bench_obs.jsonl --track track_a --max-stack 2 --budget-remaining 8
```

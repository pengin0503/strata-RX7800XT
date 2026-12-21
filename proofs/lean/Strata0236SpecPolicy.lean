-- SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
-- SPDX-License-Identifier: LGPL-3.0-or-later
--
-- Pure Lean 4 core formalization of Track E (Strata 0.2.36 Speculative Policy):
--   1. full_accept_skips_rollback
--   2. eight_bin_index_bounds
--   3. spec_cpu_env_override_precedence
--
-- Zero `sorry`, zero warnings, no external dependencies.

namespace Strata0236SpecPolicy

/-- Skip redundant KV/state rollback iff all proposed draft tokens were accepted. -/
def shouldSkipRollback (accepted proposed : Nat) : Bool :=
  accepted == proposed

/-- Exact specification of `full_accept_skips_rollback`:
    `accepted = proposed -> shouldSkipRollback accepted proposed = true` and
    `accepted < proposed -> shouldSkipRollback accepted proposed = false`. -/
theorem full_accept_skips_rollback (accepted proposed : Nat) :
    (accepted = proposed → shouldSkipRollback accepted proposed = true) ∧
    (accepted < proposed → shouldSkipRollback accepted proposed = false) := by
  constructor
  · intro h
    simp [shouldSkipRollback, h]
  · intro h
    simp [shouldSkipRollback]
    exact Nat.ne_of_lt h

/-- Pure integer-scaled equivalent of `ConfidenceCalibrator8Bin::bin_index` over [0, 1000]
    corresponding to edges {0.250, 0.450, 0.650, 0.780, 0.880, 0.940, 0.975}. -/
def binIndex (pMilli : Nat) : Nat :=
  if pMilli < 250 then 0
  else if pMilli < 450 then 1
  else if pMilli < 650 then 2
  else if pMilli < 780 then 3
  else if pMilli < 880 then 4
  else if pMilli < 940 then 5
  else if pMilli < 975 then 6
  else 7

/-- Bin index is always strictly less than 8 for all inputs. -/
theorem eight_bin_index_bounds (pMilli : Nat) : binIndex pMilli < 8 := by
  unfold binIndex
  split
  · omega
  · split
    · omega
    · split
      · omega
      · split
        · omega
        · split
          · omega
          · split
            · omega
            · split
              · omega
              · omega

/-- Adaptive CPU-expert speculative policy matching `spec_allow_cpu_experts`:
    explicit `envOverride = some 0` returns `false`, `some 1` returns `true`,
    and otherwise falls back to the heuristic (coverage in (0, 850) per mille and pool active). -/
def specAllowCpuExperts (coverageMilli : Nat) (cpuExpertsActive : Bool) (envOverride : Option Nat) : Bool :=
  match envOverride with
  | some 0 => false
  | some 1 => true
  | _ => cpuExpertsActive && (coverageMilli > 0) && (coverageMilli < 850)

/-- Explicit `0` or `1` environment override always takes precedence over the heuristic. -/
theorem spec_cpu_env_override_precedence (coverageMilli : Nat) (cpuExpertsActive : Bool) :
    specAllowCpuExperts coverageMilli cpuExpertsActive (some 0) = false ∧
    specAllowCpuExperts coverageMilli cpuExpertsActive (some 1) = true := by
  constructor <;> rfl

end Strata0236SpecPolicy

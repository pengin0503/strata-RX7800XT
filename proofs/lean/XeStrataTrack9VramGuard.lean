-- SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
-- Track 9 pure Lean 4 invariants (zero sorry, zero extra axioms)

namespace StrataTrack9

def MiB : Nat := 1024 * 1024
def GiB : Nat := 1024 * MiB
def hipPrefillMargin : Nat := 256 * MiB

def hipMaxAllocProbeCap (total : Nat) : Nat :=
  let quarter := total / 4
  let floored := max (1 * GiB) quarter
  min floored (4 * GiB)

def prefillHipBudgetBytes (free cap : Nat) : Nat :=
  if free ≤ hipPrefillMargin then 0 else min (free - hipPrefillMargin) cap

def disjointRange (off1 sz1 off2 sz2 : Nat) : Prop :=
  sz1 = 0 ∨ sz2 = 0 ∨ off1 + sz1 ≤ off2 ∨ off2 + sz2 ≤ off1

theorem hip_probe_cap_bounds (total : Nat) :
    1 * GiB ≤ hipMaxAllocProbeCap total ∧
    hipMaxAllocProbeCap total ≤ 4 * GiB ∧
    hipMaxAllocProbeCap (16 * GiB) = 4 * GiB := by
  refine ⟨?_, ?_, ?_⟩
  · unfold hipMaxAllocProbeCap
    simp only [GiB, MiB]
    omega
  · unfold hipMaxAllocProbeCap
    simp only [GiB, MiB]
    omega
  · decide

theorem prefill_margin_nonneg_and_headroom (free cap : Nat) :
    prefillHipBudgetBytes free cap ≤ cap ∧
    (free ≤ hipPrefillMargin → prefillHipBudgetBytes free cap = 0) ∧
    (hipPrefillMargin < free → prefillHipBudgetBytes free cap + hipPrefillMargin ≤ free) := by
  unfold prefillHipBudgetBytes
  split <;> omega

theorem rctr_disjoint_from_scratch (rOff rSz sOff sSz : Nat)
    (h : rSz > 0 → sSz > 0 → rOff + rSz ≤ sOff ∨ sOff + sSz ≤ rOff) :
    disjointRange rOff rSz sOff sSz := by
  unfold disjointRange
  by_cases hr : rSz = 0
  · exact Or.inl hr
  · by_cases hs : sSz = 0
    · exact Or.inr (Or.inl hs)
    · exact Or.inr (Or.inr (h (Nat.pos_of_ne_zero hr) (Nat.pos_of_ne_zero hs)))

end StrataTrack9

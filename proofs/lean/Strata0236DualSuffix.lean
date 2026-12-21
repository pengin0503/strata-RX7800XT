/-
  Pure Lean 4 core formalization of Track 4: Strata 0.2.36 Dual-Order
  SuffixDrafter (kShortOrder = 3, kLongOrder = 8) and propose_after precedence.
  Zero `sorry`, zero warnings, no external dependencies.
-/

namespace Strata.Spec.DualSuffix

def kShortOrder : Nat := 3
def kLongOrder  : Nat := 8

/-- A candidate continuation match produced by either the long-order (8-gram)
    or short-order (3-gram) index. -/
structure MatchResult where
  matchLen : Nat
  usedLong : Bool
  cont     : List Int
  deriving Repr, DecidableEq

/-- Dual-order selector matching the C++20 `propose` and `propose_after` contract:
    an exact long-order match takes strict priority over a short-order fallback
    whenever both are present. -/
def selectMatch (longMatch shortMatch : Option MatchResult) : Option MatchResult :=
  match longMatch with
  | some m => some m
  | none   => shortMatch

/-- Bounded draft emission corresponding to `std::min(max_draft, avail)`. -/
def emitDraft (maxDraft : Nat) (m : Option MatchResult) : List Int :=
  match m with
  | none   => []
  | some r => r.cont.take maxDraft

/-- Theorem 1: kShortOrder (3) < kLongOrder (8). -/
theorem long_order_strictly_gt_short_order : kShortOrder < kLongOrder := by
  decide

/-- Theorem 2: Output draft length emitted by `propose` / `propose_after`
    is always bounded by `maxDraft`. -/
theorem propose_len_bounded (maxDraft : Nat) (m : Option MatchResult) :
    (emitDraft maxDraft m).length ≤ maxDraft := by
  cases m with
  | none =>
    simp [emitDraft]
  | some r =>
    simp [emitDraft, List.length_take]
    exact Nat.min_le_left maxDraft r.cont.length

/-- Theorem 3: When both a long-order match and a short-order match exist,
    `selectMatch` (used by `propose_after`) always selects the long-order match. -/
theorem propose_after_precedence (longM shortM : MatchResult) :
    selectMatch (some longM) (some shortM) = some longM := rfl

end Strata.Spec.DualSuffix

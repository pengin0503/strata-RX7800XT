/-
  GlimmerPhase10GrammarAndSpecCache.lean

  Pure Lean 4 core (no Mathlib) verification for:
  1. JSON Grammar Bitmask Indexing & Valid-Selection Soundness (vocab = 202048)
     Matches GlimmerConfig::kVocabSize = 202048 in glimmer_config.hpp.
  2. DFlash-2 Draft KV Ring Rollback Exactness (maxDraft = 15)
     Matches DFlash2Config::kMaxDraftTokens = 15 in glimmer_dflash2_speculative.hpp.

  Zero `sorry`, zero custom `axiom`, zero warnings.
-/

namespace GlimmerPhase10

/-! ## Section 1: JSON Grammar Bitmask Indexing & Valid-Selection Soundness -/

def vocabSize : Nat := 202048
def bitsPerWord : Nat := 64
def bytesPerWord : Nat := 8
def ldsLimitBytes : Nat := 32768

def maskWords : Nat := (vocabSize + 63) / 64
def maskBytes : Nat := maskWords * bytesPerWord

theorem maskWords_eq : maskWords = 3157 := by
  rfl

theorem maskBytes_eq : maskBytes = 25256 := by
  rfl

theorem maskBytes_fits_l0_lds : maskBytes < ldsLimitBytes := by
  decide

theorem bitmask_index_in_bounds (tok : Nat) (h : tok < vocabSize) :
    tok / 64 < 3157 ∧ tok % 64 < 64 := by
  unfold vocabSize at h
  omega

/-- Helper selecting the pair with maximum score from a non-empty list,
    starting from an accumulator pair `(bestTok, bestScore)`. -/
def maxScoreAux (acc : Nat × Nat) : List (Nat × Nat) → Nat × Nat
  | [] => acc
  | (t, s) :: rest =>
      if s > acc.2 then maxScoreAux (t, s) rest
      else maxScoreAux acc rest

/-- Returns the token of maximum score among entries satisfying `allowed`,
    or `none` if no entry satisfies `allowed`. -/
def selectMaxAllowed (allowed : Nat → Bool) (candidates : List (Nat × Nat)) : Option Nat :=
  match candidates.filter (fun p => allowed p.1) with
  | [] => none
  | hd :: tl => some (maxScoreAux hd tl).1

private theorem maxScoreAux_mem (acc : Nat × Nat) (xs : List (Nat × Nat)) :
    maxScoreAux acc xs ∈ acc :: xs := by
  induction xs generalizing acc with
  | nil =>
      simp [maxScoreAux]
  | cons hd tl ih =>
      simp only [maxScoreAux]
      split
      · have h := ih hd
        cases List.mem_cons.mp h with
        | inl heq =>
            rw [heq]
            exact List.mem_cons_of_mem acc (List.mem_cons_self)
        | inr htl =>
            exact List.mem_cons_of_mem acc (List.mem_cons_of_mem hd htl)
      · have h := ih acc
        cases List.mem_cons.mp h with
        | inl heq =>
            rw [heq]
            exact List.mem_cons_self
        | inr htl =>
            exact List.mem_cons_of_mem acc (List.mem_cons_of_mem hd htl)

private theorem maxScoreAux_allowed (allowed : Nat → Bool)
    (acc : Nat × Nat) (xs : List (Nat × Nat))
    (hacc : allowed acc.1 = true)
    (hxs : ∀ p ∈ xs, allowed p.1 = true) :
    allowed (maxScoreAux acc xs).1 = true := by
  have hmem := maxScoreAux_mem acc xs
  cases List.mem_cons.mp hmem with
  | inl heq =>
      rw [heq]
      exact hacc
  | inr hin =>
      exact hxs _ hin

theorem allowed_selection_sound (allowed : Nat → Bool)
    (candidates : List (Nat × Nat)) (t : Nat)
    (hsel : selectMaxAllowed allowed candidates = some t) :
    allowed t = true := by
  unfold selectMaxAllowed at hsel
  split at hsel
  · cases hsel
  · rename_i hd tl hfilt
    injection hsel with ht
    rw [← ht]
    have hall : ∀ p ∈ hd :: tl, allowed p.1 = true := by
      intro p hp
      have hmem : p ∈ candidates.filter (fun q => allowed q.1) := by
        rw [hfilt]
        exact hp
      exact (List.mem_filter.mp hmem).2
    exact maxScoreAux_allowed allowed hd tl
      (hall hd List.mem_cons_self)
      (fun p hp => hall p (List.mem_cons_of_mem hd hp))

/-! ## Section 2: DFlash-2 Draft KV Ring Rollback Exactness -/

def maxDraft : Nat := 15

structure SpecCacheRollbackState where
  committed : Nat
  draftLen : Nat
  accepted : Nat
  draftLen_le_max : draftLen ≤ maxDraft
  accepted_le_draft : accepted ≤ draftLen

def SpecCacheRollbackState.newCommitted (s : SpecCacheRollbackState) : Nat :=
  s.committed + s.accepted

def SpecCacheRollbackState.discarded (s : SpecCacheRollbackState) : Nat :=
  s.draftLen - s.accepted

theorem committed_le_newCommitted (s : SpecCacheRollbackState) :
    s.committed ≤ s.newCommitted := by
  unfold SpecCacheRollbackState.newCommitted
  omega

theorem newCommitted_le_committed_add_draft (s : SpecCacheRollbackState) :
    s.newCommitted ≤ s.committed + s.draftLen := by
  unfold SpecCacheRollbackState.newCommitted
  have h := s.accepted_le_draft
  omega

theorem token_conservation_exact (s : SpecCacheRollbackState) :
    s.newCommitted + s.discarded = s.committed + s.draftLen := by
  unfold SpecCacheRollbackState.newCommitted SpecCacheRollbackState.discarded
  have h := s.accepted_le_draft
  omega

theorem rollback_within_block_cap (s : SpecCacheRollbackState) :
    s.newCommitted ≤ s.committed + maxDraft := by
  have h1 := newCommitted_le_committed_add_draft s
  have h2 := s.draftLen_le_max
  omega

theorem rollback_all_invariants
    (committed draftLen accepted : Nat)
    (hdraft : draftLen ≤ maxDraft)
    (hacc : accepted ≤ draftLen) :
    let newCommitted := committed + accepted
    let discarded := draftLen - accepted
    committed ≤ newCommitted ∧
    newCommitted ≤ committed + draftLen ∧
    newCommitted ≤ committed + maxDraft ∧
    newCommitted + discarded = committed + draftLen := by
  dsimp only
  omega

end GlimmerPhase10

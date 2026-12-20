/-
  GlimmerPhase11ServingAndSse.lean

  Pure Lean 4.37.1 formal verification of Phase 11 OpenAI-compatible
  serving pipeline invariants:
    1. Continuous Batching + PagedAttention CoW Page Conservation
    2. JSON Grammar Constrained Decoding Safety
    3. SSE Stream Framing Monotonicity & Single-Done Termination

  Dependencies: Lean 4 standard library only (zero Mathlib, zero sorry,
  zero custom axioms).
-/

namespace GlimmerPhase11

/-! ## 1. Continuous Batching + PagedAttention CoW Page Conservation -/

/-- Total number of physical KV-cache pages in the serving pool. -/
def maxPages : Nat := 2048

/-- State of the PagedAttention physical page pool. -/
structure PagePool where
  used : Nat
  free : Nat
  refcount : Nat → Nat

/-- Page conservation invariant: `used + free = maxPages`. -/
def PagePool.Conserved (p : PagePool) : Prop :=
  p.used + p.free = maxPages

/-- Initial empty page pool: 0 used, all `maxPages` free. -/
def PagePool.init : PagePool :=
  { used := 0
    free := maxPages
    refcount := fun _ => 0 }

theorem PagePool.init_conserved : PagePool.init.Conserved := by
  simp [PagePool.Conserved, PagePool.init]

/-- Increment refcount on a single shared prefix page without allocating a new page. -/
def PagePool.fork (p : PagePool) (prefixPage : Nat) : PagePool :=
  { used := p.used
    free := p.free
    refcount := fun id => if id = prefixPage then p.refcount id + 1 else p.refcount id }

/-- Increment refcounts across a batch of shared prefix pages without allocating new pages. -/
def PagePool.forkBatch (p : PagePool) : List Nat → PagePool
  | [] => p
  | pg :: rest => (p.fork pg).forkBatch rest

/-- `fork` preserves `used + free = maxPages`. -/
theorem PagePool.fork_conserved (p : PagePool) (prefixPage : Nat)
    (h : p.Conserved) : (p.fork prefixPage).Conserved := by
  simpa [PagePool.Conserved, PagePool.fork] using h

/-- `fork` strictly increments the refcount of the targeted prefix page. -/
theorem PagePool.fork_refcount_self (p : PagePool) (prefixPage : Nat) :
    (p.fork prefixPage).refcount prefixPage = p.refcount prefixPage + 1 := by
  simp [PagePool.fork]

/-- `fork` leaves refcounts of all other pages unchanged. -/
theorem PagePool.fork_refcount_other (p : PagePool) (prefixPage id : Nat)
    (hne : id ≠ prefixPage) :
    (p.fork prefixPage).refcount id = p.refcount id := by
  simp [PagePool.fork, hne]

/-- `forkBatch` preserves `used + free = maxPages`. -/
theorem PagePool.forkBatch_conserved (p : PagePool) (pages : List Nat)
    (h : p.Conserved) : (p.forkBatch pages).Conserved := by
  induction pages generalizing p with
  | nil => exact h
  | cons pg rest ih =>
    exact ih (p.fork pg) (PagePool.fork_conserved p pg h)

/-- Arithmetic conservation lemma for copy-on-write allocation. -/
theorem alloc_cow (used free : Nat) (h : used + free = maxPages) (hf : free > 0) :
    (used + 1) + (free - 1) = maxPages := by
  omega

/-- Allocate a new physical page for copy-on-write when `free > 0`. -/
def PagePool.allocCow (p : PagePool) (newPage : Nat) : PagePool :=
  if _hf : p.free > 0 then
    { used := p.used + 1
      free := p.free - 1
      refcount := fun id => if id = newPage then 1 else p.refcount id }
  else
    p

/-- `allocCow` preserves `used + free = maxPages`. -/
theorem PagePool.allocCow_conserved (p : PagePool) (newPage : Nat)
    (h : p.Conserved) : (p.allocCow newPage).Conserved := by
  unfold PagePool.allocCow
  split
  · rename_i hf
    exact alloc_cow p.used p.free h hf
  · exact h

/-- Arithmetic conservation lemma for releasing the last reference to a page. -/
theorem release_last_ref (used free : Nat) (h : used + free = maxPages) (hu : used > 0) :
    (used - 1) + (free + 1) = maxPages := by
  omega

/-- Release the last reference to an allocated page, returning it to the free pool. -/
def PagePool.releaseLastRef (p : PagePool) (page : Nat) : PagePool :=
  if _hu : p.used > 0 then
    { used := p.used - 1
      free := p.free + 1
      refcount := fun id => if id = page then 0 else p.refcount id }
  else
    p

/-- `releaseLastRef` preserves `used + free = maxPages`. -/
theorem PagePool.releaseLastRef_conserved (p : PagePool) (page : Nat)
    (h : p.Conserved) : (p.releaseLastRef page).Conserved := by
  unfold PagePool.releaseLastRef
  split
  · rename_i hu
    exact release_last_ref p.used p.free h hu
  · exact h

/-- Single-step page pool transition relation. -/
inductive PoolStep : PagePool → PagePool → Prop where
  | fork (p : PagePool) (prefixPage : Nat) :
      PoolStep p (p.fork prefixPage)
  | forkBatch (p : PagePool) (pages : List Nat) :
      PoolStep p (p.forkBatch pages)
  | allocCow (p : PagePool) (newPage : Nat) :
      PoolStep p (p.allocCow newPage)
  | releaseLastRef (p : PagePool) (page : Nat) :
      PoolStep p (p.releaseLastRef page)

/-- Multi-step page pool transition trace. -/
inductive PoolTrace : PagePool → PagePool → Prop where
  | refl (p : PagePool) : PoolTrace p p
  | step {p₁ p₂ p₃ : PagePool} : PoolStep p₁ p₂ → PoolTrace p₂ p₃ → PoolTrace p₁ p₃

/-- Every single pool step preserves `used + free = maxPages`. -/
theorem poolStep_conserved {p₁ p₂ : PagePool} (hStep : PoolStep p₁ p₂)
    (hCons : p₁.Conserved) : p₂.Conserved := by
  cases hStep with
  | fork pg => exact PagePool.fork_conserved p₁ pg hCons
  | forkBatch pgs => exact PagePool.forkBatch_conserved p₁ pgs hCons
  | allocCow pg => exact PagePool.allocCow_conserved p₁ pg hCons
  | releaseLastRef pg => exact PagePool.releaseLastRef_conserved p₁ pg hCons

/-- Page conservation holds across any finite trace of serving operations. -/
theorem poolTrace_conserved {p₁ p₂ : PagePool} (hTrace : PoolTrace p₁ p₂)
    (hCons : p₁.Conserved) : p₂.Conserved := by
  induction hTrace with
  | refl _ => exact hCons
  | step hs _ ih => exact ih (poolStep_conserved hs hCons)


/-! ## 2. JSON Grammar Constrained Decoding Safety -/

/-- Vocabulary size for constrained decoding. -/
def vocabSize : Nat := 202048

/-- Logit representation with explicit `-inf` sentinel for disallowed tokens. -/
inductive Logit where
  | finite (score : Int)
  | negInf
  deriving DecidableEq, Repr

/-- Count how many token IDs strictly below `n` are allowed by `allowed`. -/
def countAllowed (allowed : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => countAllowed allowed n + if allowed n then 1 else 0

/-- The number of allowed tokens below `n` is always at most `n`. -/
theorem countAllowed_le (allowed : Nat → Bool) : ∀ n, countAllowed allowed n ≤ n
  | 0 => Nat.le_refl 0
  | n + 1 => by
    have ih := countAllowed_le allowed n
    simp only [countAllowed]
    split <;> omega

/-- If `countAllowed allowed n > 0`, there exists an allowed token `< n`. -/
theorem exists_allowed_of_countAllowed_pos (allowed : Nat → Bool) :
    ∀ n, countAllowed allowed n > 0 → ∃ tok, tok < n ∧ allowed tok = true
  | 0, h => by simp [countAllowed] at h
  | n + 1, h => by
    simp only [countAllowed] at h
    cases hAllow : allowed n with
    | true =>
      exact ⟨n, Nat.lt_succ_self n, hAllow⟩
    | false =>
      simp [hAllow] at h
      obtain ⟨tok, hlt, ht⟩ := exists_allowed_of_countAllowed_pos allowed n h
      exact ⟨tok, Nat.lt_trans hlt (Nat.lt_succ_self n), ht⟩

/-- A valid non-empty JSON grammar token mask over `[0, vocabSize)`. -/
structure GrammarMask where
  allowed : Nat → Bool
  allowedCount : Nat := countAllowed allowed vocabSize
  hCountEq : allowedCount = countAllowed allowed vocabSize
  hPos : allowedCount > 0
  hBound : allowedCount ≤ vocabSize

/-- Smart constructor checking `allowedCount > 0`; `allowedCount ≤ vocabSize` is proved automatically. -/
def GrammarMask.ofPredicate (allowed : Nat → Bool)
    (hPos : countAllowed allowed vocabSize > 0) : GrammarMask :=
  { allowed := allowed
    allowedCount := countAllowed allowed vocabSize
    hCountEq := rfl
    hPos := hPos
    hBound := countAllowed_le allowed vocabSize }

/-- Mask disallowed tokens to `-inf` and preserve raw scores for allowed tokens. -/
def applyGrammarMask (m : GrammarMask) (rawLogits : Nat → Int) (tok : Nat) : Logit :=
  if m.allowed tok then Logit.finite (rawLogits tok) else Logit.negInf

/-- A token is selectable if it is in vocabulary bounds and its masked logit is not `-inf`. -/
def isSelectable (masked : Nat → Logit) (tok : Nat) : Prop :=
  tok < vocabSize ∧ masked tok ≠ Logit.negInf

/-- Disallowed tokens are always masked to `-inf`. -/
theorem masked_disallowed_eq_negInf (m : GrammarMask) (rawLogits : Nat → Int)
    (tok : Nat) (hDis : m.allowed tok = false) :
    applyGrammarMask m rawLogits tok = Logit.negInf := by
  simp [applyGrammarMask, hDis]

/-- Deadlock-freedom: masking a non-empty grammar mask always leaves at least one selectable token. -/
theorem grammar_mask_deadlock_free (m : GrammarMask) (rawLogits : Nat → Int) :
    ∃ tok, isSelectable (applyGrammarMask m rawLogits) tok := by
  have hCountPos : countAllowed m.allowed vocabSize > 0 := by
    rw [← m.hCountEq]
    exact m.hPos
  obtain ⟨tok, hlt, hAllow⟩ := exists_allowed_of_countAllowed_pos m.allowed vocabSize hCountPos
  refine ⟨tok, hlt, ?_⟩
  simp [applyGrammarMask, hAllow]

/-- Safety: masking never allows selecting a disallowed token. -/
theorem grammar_mask_never_selects_disallowed (m : GrammarMask) (rawLogits : Nat → Int)
    (tok : Nat) (hSel : isSelectable (applyGrammarMask m rawLogits) tok) :
    m.allowed tok = true := by
  have hNotNegInf := hSel.2
  unfold applyGrammarMask at hNotNegInf
  cases hAllow : m.allowed tok with
  | true => rfl
  | false =>
    simp [hAllow] at hNotNegInf


/-! ## 3. SSE Stream Framing Monotonicity & Single-Done Termination -/

/-- State of an OpenAI-compatible Server-Sent Events (SSE) stream. -/
structure SseState where
  emittedChunks : Nat
  doneSent : Bool
  deriving DecidableEq, Repr

/-- Initial SSE stream state before any chunks or `[DONE]` frame are emitted. -/
def SseState.init : SseState :=
  { emittedChunks := 0, doneSent := false }

/-- Transition to emit a data chunk. Permitted only when `doneSent = false`. -/
def emitChunk (s : SseState) : Option SseState :=
  if s.doneSent = false then
    some { emittedChunks := s.emittedChunks + 1, doneSent := false }
  else
    none

/-- Transition to emit the terminal `[DONE]` frame. Permitted only when `doneSent = false`. -/
def emitDone (s : SseState) : Option SseState :=
  if s.doneSent = false then
    some { emittedChunks := s.emittedChunks, doneSent := true }
  else
    none

/-- Single-step SSE framing transition relation. -/
inductive SseStep : SseState → SseState → Prop where
  | chunk {s s' : SseState} (h : emitChunk s = some s') : SseStep s s'
  | done {s s' : SseState} (h : emitDone s = some s') : SseStep s s'

/-- Multi-step SSE framing transition trace. -/
inductive SseTrace : SseState → SseState → Prop where
  | refl (s : SseState) : SseTrace s s
  | step {s₁ s₂ s₃ : SseState} : SseStep s₁ s₂ → SseTrace s₂ s₃ → SseTrace s₁ s₃

/-- `emitChunk` strictly increments `emittedChunks` by 1 when permitted. -/
theorem emitChunk_strict_inc {s s' : SseState} (h : emitChunk s = some s') :
    s'.emittedChunks = s.emittedChunks + 1 := by
  unfold emitChunk at h
  split at h
  · injection h with hs
    subst hs
    rfl
  · cases h

/-- `emitChunk` is monotonically non-decreasing in `emittedChunks`. -/
theorem emitChunk_monotone {s s' : SseState} (h : emitChunk s = some s') :
    s.emittedChunks ≤ s'.emittedChunks := by
  rw [emitChunk_strict_inc h]
  exact Nat.le_succ s.emittedChunks

/-- `emitDone` preserves `emittedChunks` (and hence is non-decreasing). -/
theorem emitDone_preserves_chunks {s s' : SseState} (h : emitDone s = some s') :
    s'.emittedChunks = s.emittedChunks := by
  unfold emitDone at h
  split at h
  · injection h with hs
    subst hs
    rfl
  · cases h

/-- Every single SSE step keeps `emittedChunks` monotonically non-decreasing. -/
theorem sseStep_monotone {s s' : SseState} (h : SseStep s s') :
    s.emittedChunks ≤ s'.emittedChunks := by
  cases h with
  | chunk hc => exact emitChunk_monotone hc
  | done hd =>
    rw [emitDone_preserves_chunks hd]
    exact Nat.le_refl s.emittedChunks

/-- `emittedChunks` is monotonically non-decreasing across any SSE trace. -/
theorem sseTrace_monotone {s s' : SseState} (h : SseTrace s s') :
    s.emittedChunks ≤ s'.emittedChunks := by
  induction h with
  | refl _ => exact Nat.le_refl _
  | step hs _ ih => exact Nat.le_trans (sseStep_monotone hs) ih

/-- Once `doneSent = true`, no further data chunks can be emitted. -/
theorem no_chunk_after_done (s : SseState) (hDone : s.doneSent = true) :
    emitChunk s = none := by
  simp [emitChunk, hDone]

/-- Once `doneSent = true`, no duplicate `[DONE]` frame can be emitted. -/
theorem no_duplicate_done (s : SseState) (hDone : s.doneSent = true) :
    emitDone s = none := by
  simp [emitDone, hDone]

/-- Once `doneSent = true`, no further SSE transition step is possible. -/
theorem no_step_after_done {s s' : SseState} (hDone : s.doneSent = true) :
    ¬ SseStep s s' := by
  intro hStep
  cases hStep with
  | chunk hc =>
    rw [no_chunk_after_done s hDone] at hc
    cases hc
  | done hd =>
    rw [no_duplicate_done s hDone] at hd
    cases hd

/-- Once `doneSent = true`, any valid SSE trace remains stuck at `s` (single-done termination). -/
theorem sseTrace_after_done {s s' : SseState} (hTrace : SseTrace s s')
    (hDone : s.doneSent = true) : s' = s := by
  cases hTrace with
  | refl _ => rfl
  | step hs _ => exact False.elim (no_step_after_done hDone hs)


/-! ## 4. Axiom Audit -/

#print axioms PagePool.init_conserved
#print axioms PagePool.fork_conserved
#print axioms PagePool.forkBatch_conserved
#print axioms alloc_cow
#print axioms PagePool.allocCow_conserved
#print axioms release_last_ref
#print axioms PagePool.releaseLastRef_conserved
#print axioms poolTrace_conserved
#print axioms grammar_mask_deadlock_free
#print axioms grammar_mask_never_selects_disallowed
#print axioms sseTrace_monotone
#print axioms no_chunk_after_done
#print axioms no_duplicate_done
#print axioms sseTrace_after_done

end GlimmerPhase11

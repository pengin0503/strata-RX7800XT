-- Track 1: Strata 0.2.36.1 [pp-pool] Staging Slot Tracking & Safe Restore (#10519)
-- Upstream reference: Niko1221/Strata commit 04fead52f0d02db8fd803fd8061823343f2bc03d
-- Pure Lean 4 core (no Mathlib, 0 sorry, 0 warnings).

namespace Strata02361PpPoolRestore

structure SlotKey where
  layer : Nat
  slotIdx : Nat
deriving DecidableEq, Repr

structure DirtyEntry where
  key : SlotKey
  originalExpertId : Nat
deriving DecidableEq, Repr

structure Tracker where
  capacity : Nat
  dirty : List DirtyEntry
deriving Repr

/-- Well-formedness invariant: tracked dirty slots never exceed pool capacity. -/
def wf (t : Tracker) : Prop :=
  t.dirty.length ≤ t.capacity

/-- Look up the recorded original expert ID for a staging slot key. -/
def findOriginal (entries : List DirtyEntry) (k : SlotKey) : Option Nat :=
  match entries with
  | [] => none
  | e :: rest =>
    if e.key = k then some e.originalExpertId
    else findOriginal rest k

/-- Record a staging slot write `(layer, slotIdx, originalExpertId)`.
    If `k` is already recorded, keep the existing original expert ID.
    If capacity is exhausted, leave the tracker unchanged. -/
def noteWrite (t : Tracker) (k : SlotKey) (origExp : Nat) : Tracker :=
  match findOriginal t.dirty k with
  | some _ => t
  | none =>
    if t.dirty.length < t.capacity then
      { t with dirty := t.dirty ++ [{ key := k, originalExpertId := origExp }] }
    else
      t

/-- Restore all tracked dirty slots and clear the ledger.
    Returns `(restoredEntries, clearedTracker)`. -/
def ppEndRestore (t : Tracker) : List DirtyEntry × Tracker :=
  (t.dirty, { t with dirty := [] })

/-- 1. `restore_idempotent`:
    Calling `ppEndRestore` clears dirty slots, so a second `ppEndRestore`
    returns no entries and leaves the tracker unchanged (a no-op). -/
theorem restore_idempotent (t : Tracker) :
    let (_, t1) := ppEndRestore t
    ppEndRestore t1 = ([], t1) := by
  simp [ppEndRestore]

/-- 2. `first_write_preserves_original`:
    Recording a second overwrite on the same slot keeps the original
    pre-prefill expert ID unchanged. -/
theorem first_write_preserves_original
    (t : Tracker) (k : SlotKey) (orig₁ orig₂ : Nat)
    (h : findOriginal t.dirty k = some orig₁) :
    findOriginal (noteWrite t k orig₂).dirty k = some orig₁ := by
  simp [noteWrite, h]

/-- Helper: appending to the end does not alter an already-found slot key. -/
theorem findOriginal_append_of_some
    (xs ys : List DirtyEntry) (k : SlotKey) (v : Nat)
    (h : findOriginal xs k = some v) :
    findOriginal (xs ++ ys) k = some v := by
  induction xs with
  | nil => simp [findOriginal] at h
  | cons e rest ih =>
    simp only [List.cons_append, findOriginal] at h ⊢
    split at h
    · rename_i heq
      simp [heq] at h ⊢
      exact h
    · rename_i hne
      simp [hne]
      exact ih h

/-- Corollary: starting from a fresh slot with room in the pool, writing `orig₁`
    followed by a second overwrite `orig₂` on the same slot preserves `orig₁`. -/
theorem first_then_second_write_preserves_original
    (t : Tracker) (k : SlotKey) (orig₁ orig₂ : Nat)
    (hfresh : findOriginal t.dirty k = none)
    (hcap : t.dirty.length < t.capacity) :
    findOriginal (noteWrite (noteWrite t k orig₁) k orig₂).dirty k = some orig₁ := by
  have hfind1 : findOriginal (noteWrite t k orig₁).dirty k = some orig₁ := by
    simp only [noteWrite, hfresh, hcap, ↓reduceIte]
    have hgo : ∀ (xs : List DirtyEntry),
        findOriginal xs k = none →
        findOriginal (xs ++ [{ key := k, originalExpertId := orig₁ }]) k = some orig₁ := by
      intro xs
      induction xs with
      | nil => simp [findOriginal]
      | cons e rest ih =>
        intro hf
        simp only [findOriginal] at hf
        split at hf
        · contradiction
        · rename_i hne
          simp only [List.cons_append, findOriginal, hne, ↓reduceIte]
          exact ih hf
    exact hgo t.dirty hfresh
  exact first_write_preserves_original (noteWrite t k orig₁) k orig₁ orig₂ hfind1

/-- 3. `restore_count_le_capacity`:
    For any well-formed tracker, the number of restored (tracked dirty) slots
    never exceeds the pool slot capacity. -/
theorem restore_count_le_capacity (t : Tracker) (hwf : wf t) :
    (ppEndRestore t).1.length ≤ t.capacity := by
  simpa [ppEndRestore, wf] using hwf

/-- `noteWrite` preserves the bounded-capacity invariant `wf`. -/
theorem noteWrite_preserves_wf (t : Tracker) (k : SlotKey) (origExp : Nat) (hwf : wf t) :
    wf (noteWrite t k origExp) := by
  unfold wf noteWrite
  cases findOriginal t.dirty k with
  | some _ => exact hwf
  | none =>
    by_cases hlt : t.dirty.length < t.capacity
    · simp only [hlt, ↓reduceIte, List.length_append, List.length_singleton]
      exact hlt
    · simp only [hlt, ↓reduceIte]
      exact hwf

/-- `ppEndRestore` preserves the bounded-capacity invariant `wf`. -/
theorem ppEndRestore_preserves_wf (t : Tracker) :
    wf (ppEndRestore t).2 := by
  simp [wf, ppEndRestore]

end Strata02361PpPoolRestore

/-!
# Strata 0.2.36 / 0.2.36.1: Deterministic 11+11+10 Radix Top-K & Safe Sampling Proofs

Pure Lean 4 core proofs (no Mathlib, zero `sorry`, zero warnings).
Proves:
  1. `radix_bits_partition_32`: `11 + 11 + 10 = 32` and shifts `(21, 10, 0)` cover
     all 32 bits disjointly.
  2. `radix_hist_sizes`: `2^11 = 2048`, `2^10 = 1024`, total histogram memory
     `<= 16 KiB` (fits in RDNA3 64 KiB LDS with 0 spill).
  3. `ordered_key_tie_break_strict_total`: deterministic `(ordered_key desc, index asc)`
     is a strict total order (irreflexive, asymmetric, transitive, trichotomous).
-/

namespace Strata.Glimmer.RadixTopkSafeSample

/-! ## 1. 11+11+10 Bit Partition of 32-bit Ordered IEEE-754 Key -/

def pass0Bits : Nat := 11
def pass1Bits : Nat := 11
def pass2Bits : Nat := 10

def pass0Shift : Nat := 21
def pass1Shift : Nat := 10
def pass2Shift : Nat := 0

def pass0End : Nat := pass0Shift + pass0Bits  -- 32
def pass1End : Nat := pass1Shift + pass1Bits  -- 21
def pass2End : Nat := pass2Shift + pass2Bits  -- 10

/-- The three radix passes sum to 32 bits and their shift ranges
    `[21, 32)`, `[10, 21)`, `[0, 10)` partition `[0, 32)` disjointly. -/
theorem radix_bits_partition_32 :
    pass0Bits + pass1Bits + pass2Bits = 32 ∧
    pass0Shift = 21 ∧ pass1Shift = 10 ∧ pass2Shift = 0 ∧
    pass2Shift = 0 ∧
    pass2End = pass1Shift ∧
    pass1End = pass0Shift ∧
    pass0End = 32 ∧
    (∀ b : Nat, b < 32 →
      (pass0Shift ≤ b ∧ b < pass0End) ∨
      (pass1Shift ≤ b ∧ b < pass1End) ∨
      (pass2Shift ≤ b ∧ b < pass2End)) ∧
    (∀ b : Nat,
      ¬ ((pass0Shift ≤ b ∧ b < pass0End) ∧ (pass1Shift ≤ b ∧ b < pass1End)) ∧
      ¬ ((pass1Shift ≤ b ∧ b < pass1End) ∧ (pass2Shift ≤ b ∧ b < pass2End)) ∧
      ¬ ((pass0Shift ≤ b ∧ b < pass0End) ∧ (pass2Shift ≤ b ∧ b < pass2End))) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro b hb
    simp only [pass0Shift, pass1Shift, pass2Shift, pass0End, pass1End, pass2End,
               pass0Bits, pass1Bits, pass2Bits]
    omega
  · intro b
    simp only [pass0Shift, pass1Shift, pass2Shift, pass0End, pass1End, pass2End,
               pass0Bits, pass1Bits, pass2Bits]
    refine ⟨?_, ?_, ?_⟩ <;> omega

/-! ## 2. Histogram Sizes and RDNA3 LDS Budget (<= 16 KiB) -/

def pass0Bins : Nat := 2 ^ pass0Bits
def pass1Bins : Nat := 2 ^ pass1Bits
def pass2Bins : Nat := 2 ^ pass2Bits
def bytesPerBin : Nat := 4

def histBytesTotal : Nat := (pass0Bins + pass2Bins) * bytesPerBin
def histBytesReused : Nat := pass0Bins * bytesPerBin
def ldsLimit16KiB : Nat := 16 * 1024
def rdna3Lds64KiB : Nat := 64 * 1024

/-- Histogram bin counts are `2^11 = 2048` and `2^10 = 1024`; total histogram
    memory is `12,288 B <= 16 KiB` (and reused single buffer is `8,192 B`),
    fitting comfortably inside RDNA3 64 KiB LDS with 0 spill. -/
theorem radix_hist_sizes :
    pass0Bins = 2048 ∧
    pass1Bins = 2048 ∧
    pass2Bins = 1024 ∧
    histBytesReused = 8192 ∧
    histBytesTotal = 12288 ∧
    histBytesTotal ≤ ldsLimit16KiB ∧
    histBytesTotal ≤ rdna3Lds64KiB := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩ <;> decide

/-! ## 3. Strict Total Order for Deterministic Tie-Breaking -/

/-- Candidate entry `(ordered_key, index)` where higher `key` ranks first
    and ties break toward the lower `idx`. -/
structure KeyIdx where
  key : Nat
  idx : Nat
deriving DecidableEq, Repr

/-- Deterministic ranking comparator: `(ordered_key desc, index asc)`. -/
def cmpBetter (a b : KeyIdx) : Prop :=
  a.key > b.key ∨ (a.key = b.key ∧ a.idx < b.idx)

theorem cmpBetter_irrefl (a : KeyIdx) : ¬ cmpBetter a a := by
  intro h
  cases h with
  | inl hgt => exact Nat.lt_irrefl a.key hgt
  | inr heq => exact Nat.lt_irrefl a.idx heq.2

theorem cmpBetter_asymm {a b : KeyIdx} (h : cmpBetter a b) : ¬ cmpBetter b a := by
  intro hba
  cases h with
  | inl hgt =>
    cases hba with
    | inl hgt2 => omega
    | inr heq2 => omega
  | inr heq =>
    cases hba with
    | inl hgt2 => omega
    | inr heq2 => omega

theorem cmpBetter_trans {a b c : KeyIdx}
    (hab : cmpBetter a b) (hbc : cmpBetter b c) : cmpBetter a c := by
  cases hab with
  | inl h1 =>
    cases hbc with
    | inl h2 => exact Or.inl (by omega)
    | inr h2 => exact Or.inl (by omega)
  | inr h1 =>
    cases hbc with
    | inl h2 => exact Or.inl (by omega)
    | inr h2 => exact Or.inr ⟨by omega, by omega⟩

theorem cmpBetter_trichotomous (a b : KeyIdx) :
    cmpBetter a b ∨ a = b ∨ cmpBetter b a := by
  cases Nat.lt_trichotomy a.key b.key with
  | inl hlt => exact Or.inr (Or.inr (Or.inl hlt))
  | inr hge =>
    cases hge with
    | inl hkeq =>
      cases Nat.lt_trichotomy a.idx b.idx with
      | inl hilt => exact Or.inl (Or.inr ⟨hkeq, hilt⟩)
      | inr hige =>
        cases hige with
        | inl hieq =>
          exact Or.inr (Or.inl (by cases a; cases b; simp_all))
        | inr higt => exact Or.inr (Or.inr (Or.inr ⟨hkeq.symm, higt⟩))
    | inr hgt => exact Or.inl (Or.inl hgt)

/-- Combined theorem: `(ordered_key desc, index asc)` is a strict total order. -/
theorem ordered_key_tie_break_strict_total :
    (∀ a : KeyIdx, ¬ cmpBetter a a) ∧
    (∀ a b : KeyIdx, cmpBetter a b → ¬ cmpBetter b a) ∧
    (∀ a b c : KeyIdx, cmpBetter a b → cmpBetter b c → cmpBetter a c) ∧
    (∀ a b : KeyIdx, cmpBetter a b ∨ a = b ∨ cmpBetter b a) :=
  ⟨cmpBetter_irrefl, fun _ _ => cmpBetter_asymm, fun _ _ _ => cmpBetter_trans,
   cmpBetter_trichotomous⟩

end Strata.Glimmer.RadixTopkSafeSample

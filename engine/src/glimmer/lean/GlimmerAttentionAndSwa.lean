/-
  GlimmerAttentionAndSwa.lean
  Pure Lean 4 core formal verification (no Mathlib, no sorry, no custom axioms)
  for Meta Muse Glimmer 1.5 30B:
    1. SWA 4096 + 16 guard-slot ring-buffer speculation safety & O(1) rollback
    2. FlashDecode split-K partition completeness & disjointness
    3. 2-stage Cascade Attention split partition, softmax-merge weight conservation,
       and empty-stage identity invariants.

  Ground-truth repo headers inspected (read-only):
    - glimmer_hybrid_kv_cache.hpp (SwaCursor, ring capacity = window + guard)
    - glimmer_cascade_attention.hpp (CascadeAttentionSplit, combine_cascade_lse_f32)
  Note: The C++ header configures kSwaWindow = 2048, kSwaGuardSlots = 32 (ring = 2080).
  This module proves the general ring-buffer safety theorem for arbitrary
  (window, guard) with ring_cap = window + guard, and specializes to
  window = 4096, guard = 16, ring_cap = 4112 (as well as 2048 + 32 = 2080).
-/

namespace Glimmer

-- ============================================================================
-- 1. SWA 4096 + 16 Guard-Slot Ring Buffer Speculation Safety
-- ============================================================================

def swaWindow : Nat := 4096
def swaGuard : Nat := 16
def swaRingCap : Nat := swaWindow + swaGuard

theorem swaRingCap_eq : swaRingCap = 4112 := rfl

def ringSlot (cap pos : Nat) : Nat := pos % cap
def swaSlot (pos : Nat) : Nat := ringSlot swaRingCap pos

def activeWindowStart (window committed : Nat) : Nat :=
  committed - min committed window

/-- Elementary modular non-aliasing lemma:
    If `b < a` and `a - b < cap` (equivalently `a < b + cap`), then
    `a % cap ≠ b % cap`. -/
theorem mod_ne_of_lt_and_sub_lt {a b cap : Nat}
    (hba : b < a) (hdiff : a < b + cap) :
    a % cap ≠ b % cap := by
  intro heq
  have ha := Nat.div_add_mod a cap
  have hb := Nat.div_add_mod b cap
  have hmul_lt : cap * (b / cap) < cap * (a / cap) := by
    omega
  have hdiv_lt : b / cap < a / cap := by
    cases Nat.lt_or_ge (b / cap) (a / cap) with
    | inl hlt => exact hlt
    | inr hge =>
      have : cap * (a / cap) ≤ cap * (b / cap) := Nat.mul_le_mul_left cap hge
      omega
  have hstep : cap * (b / cap + 1) ≤ cap * (a / cap) :=
    Nat.mul_le_mul_left cap hdiv_lt
  rw [Nat.mul_add, Nat.mul_one] at hstep
  omega

/-- General SWA ring-buffer speculation non-clobbering theorem for any
    `window` and `guard` with `ring_cap = window + guard`. -/
theorem swa_ring_no_clobber_general
    (window guard committed k h : Nat)
    (hk : k < guard)
    (h_lo : activeWindowStart window committed ≤ h)
    (h_hi : h < committed) :
    ringSlot (window + guard) (committed + k) ≠ ringSlot (window + guard) h := by
  unfold ringSlot activeWindowStart at *
  apply mod_ne_of_lt_and_sub_lt
  · omega
  · have hmin : min committed window ≤ window := Nat.min_le_right committed window
    omega

/-- Specialized SWA 4096 + 16 guard-slot non-clobbering theorem:
    No speculative draft write at offset `k < 16` ever aliases an active
    committed history slot `h ∈ [committed - min(committed, 4096), committed)`. -/
theorem swa4096_spec_no_clobber
    (committed k h : Nat)
    (hk : k < swaGuard)
    (h_lo : committed - min committed swaWindow ≤ h)
    (h_hi : h < committed) :
    (committed + k) % 4112 ≠ h % 4112 := by
  exact swa_ring_no_clobber_general swaWindow swaGuard committed k h hk h_lo h_hi

/-- Corollary matching the C++ repo's `glimmer_hybrid_kv_cache.hpp` geometry
    (`kSwaWindow = 2048`, `kSwaGuardSlots = 32`, `kSwaRingCapacity = 2080`). -/
theorem swa2048_guard32_spec_no_clobber
    (committed k h : Nat)
    (hk : k < 32)
    (h_lo : committed - min committed 2048 ≤ h)
    (h_hi : h < committed) :
    (committed + k) % 2080 ≠ h % 2080 := by
  exact swa_ring_no_clobber_general 2048 32 committed k h hk h_lo h_hi

/-- Single ring-buffer slot update. -/
def writeSlot {α : Type} (buf : Nat → α) (slot : Nat) (v : α) : Nat → α :=
  fun i => if i = slot then v else buf i

/-- Write `m` speculative draft tokens at offsets `0, 1, ..., m - 1`
    starting from `committed`. -/
def writeSpecPrefix {α : Type} (buf : Nat → α) (committed : Nat) (draft : Nat → α) :
    Nat → (Nat → α)
  | 0 => buf
  | m + 1 => writeSlot (writeSpecPrefix buf committed draft m) (swaSlot (committed + m)) (draft m)

/-- Speculative writes of up to `swaGuard = 16` draft tokens leave every active
    committed SWA window slot bitwise identical. -/
theorem writeSpecPrefix_preserves_window
    {α : Type} (buf : Nat → α) (committed : Nat) (draft : Nat → α)
    (m : Nat) (hm : m ≤ swaGuard)
    (h : Nat)
    (h_lo : committed - min committed swaWindow ≤ h)
    (h_hi : h < committed) :
    writeSpecPrefix buf committed draft m (swaSlot h) = buf (swaSlot h) := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [writeSpecPrefix, writeSlot]
    have hne : swaSlot h ≠ swaSlot (committed + m) := by
      intro heq
      have hcontra := swa4096_spec_no_clobber committed m h (by omega) h_lo h_hi
      exact hcontra heq.symm
    rw [ite_eq_right hne]
    exact ih (by omega)

/-- SWA ring-buffer state for speculation and O(1) rollback. -/
structure SwaState (α : Type) where
  committedPos : Nat
  specPending : Nat
  buf : Nat → α

def SwaState.speculate {α : Type} (s : SwaState α) (draft : Nat → α) (m : Nat) : SwaState α :=
  { committedPos := s.committedPos
    specPending := m
    buf := writeSpecPrefix s.buf s.committedPos draft m }

/-- O(1) rollback simply resets `specPending` to `0` while keeping
    `committedPos` and `buf` untouched. -/
def SwaState.rollback {α : Type} (s : SwaState α) : SwaState α :=
  { committedPos := s.committedPos
    specPending := 0
    buf := s.buf }

theorem swa4096_rollback_preserves_committed_pos
    {α : Type} (s : SwaState α) (draft : Nat → α) (m : Nat) :
    (s.speculate draft m).rollback.committedPos = s.committedPos := rfl

theorem swa4096_rollback_clears_pending
    {α : Type} (s : SwaState α) (draft : Nat → α) (m : Nat) :
    (s.speculate draft m).rollback.specPending = 0 := rfl

/-- Full O(1) rollback safety theorem:
    After speculating `m ≤ 16` draft tokens and rolling back, every active
    committed SWA window slot is bitwise identical to before speculation. -/
theorem swa4096_rollback_preserves_window
    {α : Type} (s : SwaState α) (draft : Nat → α)
    (m : Nat) (hm : m ≤ swaGuard)
    (h : Nat)
    (h_lo : s.committedPos - min s.committedPos swaWindow ≤ h)
    (h_hi : h < s.committedPos) :
    (s.speculate draft m).rollback.buf (swaSlot h) = s.buf (swaSlot h) := by
  exact writeSpecPrefix_preserves_window s.buf s.committedPos draft m hm h h_lo h_hi

-- ============================================================================
-- 2. FlashDecode Split-K Partition Completeness & Disjointness
-- ============================================================================

def flashDecodeChunk (seqLen numSplits : Nat) : Nat :=
  (seqLen + numSplits - 1) / numSplits

def splitStart (seqLen numSplits s : Nat) : Nat :=
  s * flashDecodeChunk seqLen numSplits

def splitEnd (seqLen numSplits s : Nat) : Nat :=
  min seqLen ((s + 1) * flashDecodeChunk seqLen numSplits)

def inSplit (seqLen numSplits s t : Nat) : Prop :=
  splitStart seqLen numSplits s ≤ t ∧ t < splitEnd seqLen numSplits s

theorem flashDecodeChunk_pos {seqLen numSplits : Nat}
    (hseq : 0 < seqLen) (hsplits : 0 < numSplits) :
    0 < flashDecodeChunk seqLen numSplits := by
  unfold flashDecodeChunk
  have hdm := Nat.div_add_mod (seqLen + numSplits - 1) numSplits
  have hmod := Nat.mod_lt (seqLen + numSplits - 1) hsplits
  cases h : (seqLen + numSplits - 1) / numSplits with
  | zero =>
    rw [h, Nat.mul_zero, Nat.zero_add] at hdm
    omega
  | succ k =>
    exact Nat.succ_pos k

theorem flashDecode_covers_seqLen {seqLen numSplits : Nat}
    (hseq : 0 < seqLen) (hsplits : 0 < numSplits) :
    seqLen ≤ numSplits * flashDecodeChunk seqLen numSplits := by
  unfold flashDecodeChunk
  have hdm := Nat.div_add_mod (seqLen + numSplits - 1) numSplits
  have hmod := Nat.mod_lt (seqLen + numSplits - 1) hsplits
  omega

/-- Every token `t < seqLen` belongs to at least one split `s < numSplits`. -/
theorem flashDecode_complete {seqLen numSplits t : Nat}
    (hseq : 0 < seqLen) (hsplits : 0 < numSplits) (ht : t < seqLen) :
    ∃ s, s < numSplits ∧ inSplit seqLen numSplits s t := by
  let chunk := flashDecodeChunk seqLen numSplits
  have hchunk_pos : 0 < chunk := flashDecodeChunk_pos hseq hsplits
  have hcov : seqLen ≤ numSplits * chunk := flashDecode_covers_seqLen hseq hsplits
  let s := t / chunk
  refine ⟨s, ?_, ?_, ?_⟩
  · -- s < numSplits
    cases Nat.lt_or_ge s numSplits with
    | inl hlt => exact hlt
    | inr hge =>
      have hmul : numSplits * chunk ≤ s * chunk := Nat.mul_le_mul_right chunk hge
      have hle : chunk * s ≤ t := Nat.mul_div_le t chunk
      rw [Nat.mul_comm] at hle
      omega
  · -- splitStart ≤ t
    unfold splitStart
    change t / chunk * chunk ≤ t
    rw [Nat.mul_comm]
    exact Nat.mul_div_le t chunk
  · -- t < splitEnd
    unfold splitEnd
    apply Nat.lt_min.mpr
    constructor
    · exact ht
    · have hdm := Nat.div_add_mod t chunk
      have hmod := Nat.mod_lt t hchunk_pos
      change t < (t / chunk + 1) * chunk
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (t / chunk) chunk]
      omega

/-- No token belongs to two distinct splits (disjointness). -/
theorem flashDecode_disjoint {seqLen numSplits s₁ s₂ t : Nat}
    (h1 : inSplit seqLen numSplits s₁ t)
    (h2 : inSplit seqLen numSplits s₂ t) :
    s₁ = s₂ := by
  unfold inSplit splitStart splitEnd at h1 h2
  let chunk := flashDecodeChunk seqLen numSplits
  have h1_hi : t < (s₁ + 1) * chunk := (Nat.lt_min.mp h1.2).2
  have h2_hi : t < (s₂ + 1) * chunk := (Nat.lt_min.mp h2.2).2
  have h1_lo : s₁ * chunk ≤ t := h1.1
  have h2_lo : s₂ * chunk ≤ t := h2.1
  cases Nat.lt_trichotomy s₁ s₂ with
  | inl hlt =>
    have hstep : (s₁ + 1) * chunk ≤ s₂ * chunk := Nat.mul_le_mul_right chunk hlt
    omega
  | inr hor =>
    cases hor with
    | inl heq => exact heq
    | inr hgt =>
      have hstep : (s₂ + 1) * chunk ≤ s₁ * chunk := Nat.mul_le_mul_right chunk hgt
      omega

/-- Combined FlashDecode split-K exact partition theorem:
    Every token `t < seqLen` belongs to a UNIQUE split `s < numSplits`
    (zero missed tokens, zero double-counted tokens). -/
theorem flashDecode_unique_split {seqLen numSplits t : Nat}
    (hseq : 0 < seqLen) (hsplits : 0 < numSplits) (ht : t < seqLen) :
    ∃ s, s < numSplits ∧ inSplit seqLen numSplits s t ∧
      ∀ s', s' < numSplits → inSplit seqLen numSplits s' t → s' = s := by
  obtain ⟨s, hs_lt, hs_in⟩ := flashDecode_complete hseq hsplits ht
  refine ⟨s, hs_lt, hs_in, ?_⟩
  intro s' _ hs'_in
  exact flashDecode_disjoint hs'_in hs_in

-- ============================================================================
-- 3. 2-Stage Cascade Attention Split & Weight Normalization Invariant
-- ============================================================================

def inCascadePrefix (prefixLen t : Nat) : Prop := t < prefixLen
def inCascadeSuffix (prefixLen totalLen t : Nat) : Prop := prefixLen ≤ t ∧ t < totalLen

theorem cascade_split_complete {prefixLen totalLen t : Nat}
    (ht : t < totalLen) :
    inCascadePrefix prefixLen t ∨ inCascadeSuffix prefixLen totalLen t := by
  unfold inCascadePrefix inCascadeSuffix
  by_cases h : t < prefixLen
  · exact Or.inl h
  · exact Or.inr ⟨Nat.le_of_not_lt h, ht⟩

theorem cascade_split_disjoint (prefixLen totalLen t : Nat) :
    ¬ (inCascadePrefix prefixLen t ∧ inCascadeSuffix prefixLen totalLen t) := by
  unfold inCascadePrefix inCascadeSuffix
  intro ⟨h1, h2, _⟩
  omega

/-- For any `prefixLen ≤ totalLen`, `[0, prefixLen)` and `[prefixLen, totalLen)`
    form an exact disjoint partition of `[0, totalLen)`. -/
theorem cascade_split_exact_partition {prefixLen totalLen : Nat}
    (hle : prefixLen ≤ totalLen) :
    (∀ t, t < totalLen ↔ inCascadePrefix prefixLen t ∨ inCascadeSuffix prefixLen totalLen t) ∧
    (∀ t, ¬ (inCascadePrefix prefixLen t ∧ inCascadeSuffix prefixLen totalLen t)) ∧
    prefixLen + (totalLen - prefixLen) = totalLen := by
  refine ⟨?_, cascade_split_disjoint prefixLen totalLen, by omega⟩
  intro t
  constructor
  · exact cascade_split_complete
  · intro hor
    rcases hor with hpre | hsuf
    · unfold inCascadePrefix at hpre; omega
    · exact hsuf.2

/-- Exact non-negative rational representation (pure Lean 4 core). -/
structure Frac where
  num : Nat
  den : Nat
  den_pos : 0 < den

def Frac.equiv (a b : Frac) : Prop :=
  a.num * b.den = b.num * a.den

def Frac.add (a b : Frac) : Frac :=
  { num := a.num * b.den + b.num * a.den
    den := a.den * b.den
    den_pos := Nat.mul_pos a.den_pos b.den_pos }

def Frac.zero : Frac := { num := 0, den := 1, den_pos := by omega }
def Frac.one  : Frac := { num := 1, den := 1, den_pos := by omega }

/-- Algebraic softmax-merge weight conservation:
    For any non-negative scaled exponentials `ep, es` with `ep + es > 0`,
    `ep / (ep + es) + es / (ep + es) = 1`. -/
theorem cascade_softmax_weight_conservation (ep es : Nat) (hpos : 0 < ep + es) :
    let wp : Frac := { num := ep, den := ep + es, den_pos := hpos }
    let ws : Frac := { num := es, den := ep + es, den_pos := hpos }
    Frac.equiv (Frac.add wp ws) Frac.one := by
  simp only [Frac.equiv, Frac.add, Frac.one, Nat.mul_one, Nat.one_mul]
  rw [← Nat.add_mul]

/-- Exact cascade merge weight selector mirroring `combine_cascade_lse_f32`. -/
def cascadeMergeWeights (validP validS : Bool) (ep es : Nat) (hpos : 0 < ep + es) : Frac × Frac :=
  match validP, validS with
  | true,  true  => (⟨ep, ep + es, hpos⟩, ⟨es, ep + es, hpos⟩)
  | true,  false => (Frac.one, Frac.zero)
  | false, true  => (Frac.zero, Frac.one)
  | false, false => (Frac.zero, Frac.zero)

/-- Empty-suffix stage identity: `validP = true, validS = false → wp = 1, ws = 0`. -/
theorem cascade_empty_suffix_identity (ep es : Nat) (hpos : 0 < ep + es) :
    cascadeMergeWeights true false ep es hpos = (Frac.one, Frac.zero) := rfl

/-- Empty-prefix stage identity: `validP = false, validS = true → wp = 0, ws = 1`. -/
theorem cascade_empty_prefix_identity (ep es : Nat) (hpos : 0 < ep + es) :
    cascadeMergeWeights false true ep es hpos = (Frac.zero, Frac.one) := rfl

/-- Both-empty stage guard: `validP = false, validS = false → wp = 0, ws = 0`. -/
theorem cascade_both_empty_zero (ep es : Nat) (hpos : 0 < ep + es) :
    cascadeMergeWeights false false ep es hpos = (Frac.zero, Frac.zero) := rfl

/-- Whenever at least one stage is valid, the merged cascade weights sum to 1. -/
theorem cascade_weights_sum_one
    (validP validS : Bool) (ep es : Nat) (hpos : 0 < ep + es)
    (hvalid : validP = true ∨ validS = true) :
    let (wp, ws) := cascadeMergeWeights validP validS ep es hpos
    Frac.equiv (Frac.add wp ws) Frac.one := by
  cases validP <;> cases validS
  · cases hvalid with
    | inl h => contradiction
    | inr h => contradiction
  · simp [cascadeMergeWeights, Frac.equiv, Frac.add, Frac.zero, Frac.one]
  · simp [cascadeMergeWeights, Frac.equiv, Frac.add, Frac.zero, Frac.one]
  · exact cascade_softmax_weight_conservation ep es hpos

end Glimmer

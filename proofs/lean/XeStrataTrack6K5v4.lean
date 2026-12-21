-- Track 6: Asymmetric 4.75 bpw Rotated KV (k5v4) + Dynamic Attention Sink-16
-- Pure Lean 4 core (zero Mathlib, zero sorry, zero extra axioms).

def k5v4KRowBytes (hd : Nat) : Nat := hd / 2 + hd / 8 + 8
def k5v4VRowBytes (hd : Nat) : Nat := hd / 2 + 8

def k5v4HdrOffset (hd : Nat) (isV : Bool) : Nat :=
  if isV then hd / 2 else hd / 2 + hd / 8

def packK5v4Hdr (sVec mode : Nat) (r : Fin 8 → Nat) : Nat :=
  (sVec % (2 ^ 15))
  + ((mode % 2) <<< 15)
  + ((r ⟨0, by decide⟩ % 64) <<< 16)
  + ((r ⟨1, by decide⟩ % 64) <<< 22)
  + ((r ⟨2, by decide⟩ % 64) <<< 28)
  + ((r ⟨3, by decide⟩ % 64) <<< 34)
  + ((r ⟨4, by decide⟩ % 64) <<< 40)
  + ((r ⟨5, by decide⟩ % 64) <<< 46)
  + ((r ⟨6, by decide⟩ % 64) <<< 52)
  + ((r ⟨7, by decide⟩ % 64) <<< 58)

def kvIsSinkPos (pos nSink : Nat) : Bool := pos < nSink

-- 1. Bitfield disjointness & exact layout width (15 + 1 + 8*6 = 64 bits)
theorem hdr_bitfields_disjoint :
    (15 + 1 + 8 * 6 = 64) ∧
    (∀ (g : Fin 8), 16 + 6 * g.val + 6 ≤ 64) ∧
    (∀ (g1 g2 : Fin 8), g1.val < g2.val → 16 + 6 * g1.val + 6 ≤ 16 + 6 * g2.val) ∧
    (∀ (sVec mode : Nat) (r : Fin 8 → Nat),
      packK5v4Hdr sVec mode r < 2 ^ 64) := by
  refine ⟨by decide, ?_, ?_, ?_⟩
  · intro g
    omega
  · intro g1 g2 h
    omega
  · intro sVec mode r
    unfold packK5v4Hdr
    have hs : sVec % 2 ^ 15 < 2 ^ 15 := Nat.mod_lt _ (by decide)
    have hm : mode % 2 < 2 := Nat.mod_lt _ (by decide)
    have hr : ∀ i : Fin 8, r i % 64 < 64 := fun i => Nat.mod_lt _ (by decide)
    have h0 := hr ⟨0, by decide⟩
    have h1 := hr ⟨1, by decide⟩
    have h2 := hr ⟨2, by decide⟩
    have h3 := hr ⟨3, by decide⟩
    have h4 := hr ⟨4, by decide⟩
    have h5 := hr ⟨5, by decide⟩
    have h6 := hr ⟨6, by decide⟩
    have h7 := hr ⟨7, by decide⟩
    omega

-- 2. Every supported head_dim (64, 128, 256) yields 8-byte aligned K and V rows
theorem k5v4_row_bytes_aligned8 (hd : Nat)
    (hhd : hd = 64 ∨ hd = 128 ∨ hd = 256) (isV : Bool) :
    (if isV then k5v4VRowBytes hd else k5v4KRowBytes hd) % 8 = 0 ∧
    k5v4HdrOffset hd isV % 8 = 0 := by
  rcases hhd with rfl | rfl | rfl <;> cases isV <;> decide

-- 3. Exact byte sizes and 4.75 bpw at HD=256 (168 + 136 = 304 B/head = 19/4 bpw)
theorem k5v4_bpw_hd256 :
    k5v4KRowBytes 256 = 168 ∧
    k5v4VRowBytes 256 = 136 ∧
    k5v4KRowBytes 256 + k5v4VRowBytes 256 = 304 ∧
    (k5v4KRowBytes 256 + k5v4VRowBytes 256) * 8 * 4 = 19 * (2 * 256) := by
  decide

-- 4. Sink-16 partition completeness and disjointness
theorem sink_pos_partition (pos nSink : Nat) :
    (kvIsSinkPos pos nSink = true ↔ pos < nSink) ∧
    (kvIsSinkPos pos nSink = false ↔ nSink ≤ pos) ∧
    (kvIsSinkPos pos nSink = true → ¬ (nSink ≤ pos)) := by
  unfold kvIsSinkPos
  refine ⟨by simp, by simp, ?_⟩
  intro h1 h2
  simp only [decide_eq_true_eq] at h1
  omega

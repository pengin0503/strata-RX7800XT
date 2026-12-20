/-
  GlimmerPhase14TurboQuantAndIq3.lean
  Pure Lean 4.37.1 proof module (zero Mathlib, zero sorry, zero custom axioms).

  Phase 14 invariants:
  1. TurboQuant 2-bit KV packing (head_dim = 128)
     - 4 values per byte: 128 / 4 = 32 bytes
     - Exact 16x compression vs FP32 (512 = 16 * 32) and 4x vs Q8 (128 = 4 * 32)
     - Bijection between 2-bit index idx < 4 and Lloyd-Max levels {-3, -1, +1, +3}
     - 4-value byte pack/unpack roundtrip
  2. IQ3_XXS (98 bytes / 256 weights) layout & LUT
     - 2 (d_fp16) + 64 (qs) + 32 (signs_scales) = 98 bytes
     - 256 weights = 64 groups of 4 weights; 1-byte group index < 256
     - 256 * 4 = 1024-byte magnitude LUT with magnitudes in {1, 3, 5, 7}
     - Int32 non-overflow:
         256 * 7 * 127 = 227584 < 2^31 - 1
         256 * 7 * 127 * 15 = 3413760 < 2^31 - 1
  3. #print axioms audit on key theorems (confirming zero sorryAx).
-/

namespace GlimmerPhase14

/-! ## 1. TurboQuant 2-bit KV packing (`head_dim = 128`) -/

def tqHeadDim : Nat := 128
def tqValuesPerByte : Nat := 4
def tqPackedBytes : Nat := tqHeadDim / tqValuesPerByte
def tqFp32Bytes : Nat := tqHeadDim * 4
def tqQ8Bytes : Nat := tqHeadDim * 1

theorem turboquant_packed_bytes : tqHeadDim / tqValuesPerByte = 32 := by decide

theorem turboquant_no_remainder : tqHeadDim % tqValuesPerByte = 0 := by decide

theorem turboquant_fp32_bytes : tqFp32Bytes = 512 := by decide

theorem turboquant_q8_bytes : tqQ8Bytes = 128 := by decide

theorem turboquant_compression_vs_fp32 : tqFp32Bytes = 16 * tqPackedBytes := by decide

theorem turboquant_compression_vs_q8 : tqQ8Bytes = 4 * tqPackedBytes := by decide

/-- 2-bit index to 4-level Lloyd-Max centroid: `0 ↦ -3, 1 ↦ -1, 2 ↦ +1, 3 ↦ +3`. -/
def lloydMaxLevel (idx : Nat) : Int :=
  2 * (idx : Int) - 3

/-- Inverse map from Lloyd-Max level `{-3, -1, +1, +3}` back to 2-bit index. -/
def lloydMaxInv (lvl : Int) : Nat :=
  ((lvl + 3) / 2).toNat

/-- Membership predicate for the 4 Lloyd-Max levels `{-3, -1, +1, +3}`. -/
def isLloydMaxLevel (y : Int) : Prop :=
  y = -3 ∨ y = -1 ∨ y = 1 ∨ y = 3

theorem lloydMaxLevel_values :
    lloydMaxLevel 0 = -3 ∧
    lloydMaxLevel 1 = -1 ∧
    lloydMaxLevel 2 = 1 ∧
    lloydMaxLevel 3 = 3 := by
  decide

theorem lloydMaxLevel_mem (idx : Nat) (h : idx < 4) :
    isLloydMaxLevel (lloydMaxLevel idx) := by
  match idx with
  | 0 => exact Or.inl rfl
  | 1 => exact Or.inr (Or.inl rfl)
  | 2 => exact Or.inr (Or.inr (Or.inl rfl))
  | 3 => exact Or.inr (Or.inr (Or.inr rfl))
  | n + 4 => omega

theorem lloydMaxLevel_injective (i j : Nat)
    (_hi : i < 4) (_hj : j < 4)
    (heq : lloydMaxLevel i = lloydMaxLevel j) : i = j := by
  unfold lloydMaxLevel at heq
  omega

theorem lloydMaxLevel_surjective (y : Int) (hy : isLloydMaxLevel y) :
    ∃ idx : Nat, idx < 4 ∧ lloydMaxLevel idx = y := by
  rcases hy with rfl | rfl | rfl | rfl
  · exact ⟨0, by decide, by decide⟩
  · exact ⟨1, by decide, by decide⟩
  · exact ⟨2, by decide, by decide⟩
  · exact ⟨3, by decide, by decide⟩

theorem lloydMax_left_inv (idx : Nat) (h : idx < 4) :
    lloydMaxInv (lloydMaxLevel idx) = idx := by
  unfold lloydMaxInv lloydMaxLevel
  omega

theorem lloydMax_right_inv (y : Int) (hy : isLloydMaxLevel y) :
    lloydMaxLevel (lloydMaxInv y) = y := by
  rcases hy with rfl | rfl | rfl | rfl <;> decide

/-- Combined bijection statement for 2-bit indices `< 4` ↔ `{-3, -1, +1, +3}`. -/
theorem lloydMax_bijective :
    (∀ idx, idx < 4 → isLloydMaxLevel (lloydMaxLevel idx)) ∧
    (∀ i j, i < 4 → j < 4 → lloydMaxLevel i = lloydMaxLevel j → i = j) ∧
    (∀ y, isLloydMaxLevel y → ∃ idx, idx < 4 ∧ lloydMaxLevel idx = y) ∧
    (∀ idx, idx < 4 → lloydMaxInv (lloydMaxLevel idx) = idx) ∧
    (∀ y, isLloydMaxLevel y → lloydMaxLevel (lloydMaxInv y) = y) :=
  ⟨lloydMaxLevel_mem, lloydMaxLevel_injective, lloydMaxLevel_surjective,
   lloydMax_left_inv, lloydMax_right_inv⟩

/-- Pack four 2-bit indices into one byte (little-endian 2-bit lanes). -/
def tqPack4 (a b c d : Nat) : Nat :=
  (a &&& 3) ||| ((b &&& 3) <<< 2) ||| ((c &&& 3) <<< 4) ||| ((d &&& 3) <<< 6)

/-- Unpack lane `k ∈ {0, 1, 2, 3}` from a packed byte. -/
def tqUnpackLane (byte lane : Nat) : Nat :=
  (byte >>> (2 * lane)) &&& 3

private theorem and_three_lt_four (n : Nat) : n &&& 3 < 4 := by
  have h : n &&& (2 ^ 2 - 1) = n % 2 ^ 2 := Nat.and_two_pow_sub_one_eq_mod n 2
  have h3 : (2 ^ 2 - 1 : Nat) = 3 := by decide
  rw [h3] at h
  rw [h]
  exact Nat.mod_lt n (by decide)

theorem tq_pack4_lt_256 (a b c d : Nat) : tqPack4 a b c d < 256 := by
  unfold tqPack4
  have ha : a &&& 3 < 2 ^ 8 := Nat.lt_trans (and_three_lt_four a) (by decide)
  have hb : (b &&& 3) <<< 2 < 2 ^ 8 := by
    rw [Nat.shiftLeft_eq]
    have := and_three_lt_four b
    omega
  have hc : (c &&& 3) <<< 4 < 2 ^ 8 := by
    rw [Nat.shiftLeft_eq]
    have := and_three_lt_four c
    omega
  have hd : (d &&& 3) <<< 6 < 2 ^ 8 := by
    rw [Nat.shiftLeft_eq]
    have := and_three_lt_four d
    omega
  have h1 : (a &&& 3) ||| ((b &&& 3) <<< 2) < 2 ^ 8 := Nat.or_lt_two_pow ha hb
  have h2 : ((a &&& 3) ||| ((b &&& 3) <<< 2)) ||| ((c &&& 3) <<< 4) < 2 ^ 8 :=
    Nat.or_lt_two_pow h1 hc
  exact Nat.or_lt_two_pow h2 hd

theorem tq_pack_unpack_roundtrip (a b c d : Nat)
    (ha : a < 4) (hb : b < 4) (hc : c < 4) (hd : d < 4) :
    tqUnpackLane (tqPack4 a b c d) 0 = a ∧
    tqUnpackLane (tqPack4 a b c d) 1 = b ∧
    tqUnpackLane (tqPack4 a b c d) 2 = c ∧
    tqUnpackLane (tqPack4 a b c d) 3 = d := by
  match a, b, c, d with
  | 0, b, c, d | 1, b, c, d | 2, b, c, d | 3, b, c, d =>
    match b with
    | 0 | 1 | 2 | 3 =>
      match c with
      | 0 | 1 | 2 | 3 =>
        match d with
        | 0 | 1 | 2 | 3 => decide
        | n + 4 => omega
      | n + 4 => omega
    | n + 4 => omega
  | n + 4, _, _, _ => omega

/-! ## 2. IQ3_XXS (`98` bytes / `256` weights) layout & LUT -/

def iq3DBytes : Nat := 2
def iq3QsBytes : Nat := 64
def iq3SignsScalesBytes : Nat := 32
def iq3TotalBytes : Nat := iq3DBytes + iq3QsBytes + iq3SignsScalesBytes

def iq3BlockWeights : Nat := 256
def iq3Groups : Nat := 64
def iq3GroupSize : Nat := 4

def iq3LutEntries : Nat := 256
def iq3LutBytes : Nat := iq3LutEntries * iq3GroupSize

theorem iq3_block_bytes : iq3TotalBytes = 98 := by decide

theorem iq3_block_bytes_decomp :
    iq3DBytes + iq3QsBytes + iq3SignsScalesBytes = 98 := by decide

theorem iq3_weight_groups : iq3Groups * iq3GroupSize = iq3BlockWeights := by decide

theorem iq3_weight_groups_eq : 64 * 4 = 256 := by decide

theorem iq3_groups_eq_qs_bytes : iq3Groups = iq3QsBytes := by decide

theorem iq3_group_index_bound (b : UInt8) : b.toNat < iq3LutEntries :=
  b.toNat_lt

theorem iq3_lut_size_bytes : iq3LutBytes = 1024 := by decide

theorem iq3_lut_size_decomp : 256 * 4 = 1024 := by decide

/-- Membership predicate for IQ3_XXS weight magnitudes `{1, 3, 5, 7}`. -/
def isIq3Magnitude (m : Nat) : Prop :=
  m = 1 ∨ m = 3 ∨ m = 5 ∨ m = 7

/-- Map a 2-bit lane code `k < 4` to its IQ3_XXS magnitude `2*k + 1 ∈ {1, 3, 5, 7}`. -/
def iq3MagFrom2Bits (k : Nat) : Nat :=
  2 * k + 1

/-- Magnitude LUT entry lookup for byte index `entry` and lane `lane ∈ {0, 1, 2, 3}`. -/
def iq3LutMag (entry lane : Nat) : Nat :=
  iq3MagFrom2Bits ((entry >>> (2 * lane)) &&& 3)

theorem iq3MagFrom2Bits_mem (k : Nat) (hk : k < 4) :
    isIq3Magnitude (iq3MagFrom2Bits k) := by
  match k with
  | 0 => exact Or.inl rfl
  | 1 => exact Or.inr (Or.inl rfl)
  | 2 => exact Or.inr (Or.inr (Or.inl rfl))
  | 3 => exact Or.inr (Or.inr (Or.inr rfl))
  | n + 4 => omega

theorem iq3LutMag_mem (entry lane : Nat) :
    isIq3Magnitude (iq3LutMag entry lane) := by
  unfold iq3LutMag
  exact iq3MagFrom2Bits_mem _ (and_three_lt_four _)

theorem iq3_magnitude_le_7 (m : Nat) (hm : isIq3Magnitude m) : m ≤ 7 := by
  rcases hm with rfl | rfl | rfl | rfl <;> decide

theorem iq3_magnitude_odd (m : Nat) (hm : isIq3Magnitude m) : m % 2 = 1 := by
  rcases hm with rfl | rfl | rfl | rfl <;> decide

/-! ### Int32 non-overflow bounds -/

def int32Max : Nat := 2 ^ 31 - 1
def iq3MaxMag : Nat := 7
def q8MaxAbs : Nat := 127
def iq3MaxScale4 : Nat := 15

theorem int32Max_eq : int32Max = 2147483647 := by decide

theorem iq3_dot_unscaled_value :
    iq3BlockWeights * iq3MaxMag * q8MaxAbs = 227584 := by decide

theorem iq3_dot_unscaled_fits_int32 :
    iq3BlockWeights * iq3MaxMag * q8MaxAbs < int32Max := by decide

theorem iq3_dot_scaled_value :
    iq3BlockWeights * iq3MaxMag * q8MaxAbs * iq3MaxScale4 = 3413760 := by decide

theorem iq3_dot_scaled_fits_int32 :
    iq3BlockWeights * iq3MaxMag * q8MaxAbs * iq3MaxScale4 < int32Max := by decide

theorem iq3_unscaled_headroom_check :
    256 * 7 * 127 = 227584 ∧ 227584 < 2 ^ 31 - 1 := by decide

theorem iq3_scaled_headroom_check :
    256 * 7 * 127 * 15 = 3413760 ∧ 3413760 < 2 ^ 31 - 1 := by decide

/-- Signed Int32 non-overflow for any bounded IQ3_XXS × Q8 scaled block accumulator. -/
theorem iq3_scaled_acc_in_int32_range (acc : Int)
    (habs : acc.natAbs ≤ iq3BlockWeights * iq3MaxMag * q8MaxAbs * iq3MaxScale4) :
    -(2 ^ 31 : Int) ≤ acc ∧ acc ≤ (2 ^ 31 - 1 : Int) := by
  have hbound : iq3BlockWeights * iq3MaxMag * q8MaxAbs * iq3MaxScale4 < int32Max :=
    iq3_dot_scaled_fits_int32
  unfold int32Max at hbound
  omega

/-! ## 3. Axiom Audit -/

#print axioms turboquant_packed_bytes
#print axioms turboquant_compression_vs_fp32
#print axioms turboquant_compression_vs_q8
#print axioms lloydMax_bijective
#print axioms tq_pack_unpack_roundtrip
#print axioms iq3_block_bytes
#print axioms iq3_weight_groups
#print axioms iq3_lut_size_bytes
#print axioms iq3LutMag_mem
#print axioms iq3_dot_unscaled_fits_int32
#print axioms iq3_dot_scaled_fits_int32
#print axioms iq3_scaled_acc_in_int32_range

end GlimmerPhase14

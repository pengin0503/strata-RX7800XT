namespace Glimmer.Phase16.Quant

/-- Maximum positive signed 32-bit integer (`2^31 - 1`). -/
def int32Max : Nat := 2 ^ 31 - 1

/-- Q4_1 block layout: fp16 scale (2) + fp16 min (2) + 16 packed 4-bit bytes (16) = 20 bytes / 32 weights. -/
def q4_1BlockWeights : Nat := 32
def q4_1ScaleBytes : Nat := 2
def q4_1MinBytes : Nat := 2
def q4_1DataBytes : Nat := 16
def q4_1BlockBytes : Nat := q4_1ScaleBytes + q4_1MinBytes + q4_1DataBytes

theorem q4_1_block_bytes_eq : q4_1BlockBytes = 20 := by
  decide

theorem q4_1_max_dot_no_int32_overflow : 32 * 15 * 127 < 2 ^ 31 - 1 := by
  decide

theorem q4_1_dot_bound_no_int32_overflow (q : Nat) (x : Int)
    (hq : q ≤ 15) (hx : x.natAbs ≤ 127) :
    q4_1BlockWeights * q * x.natAbs < int32Max := by
  have h1 : q * x.natAbs ≤ 15 * 127 := Nat.mul_le_mul hq hx
  have h2 : q4_1BlockWeights * (q * x.natAbs) ≤ q4_1BlockWeights * (15 * 127) :=
    Nat.mul_le_mul_left q4_1BlockWeights h1
  have h3 : q4_1BlockWeights * q * x.natAbs ≤ 32 * 15 * 127 := by
    simpa [q4_1BlockWeights, Nat.mul_assoc] using h2
  exact Nat.lt_of_le_of_lt h3 (by decide : 32 * 15 * 127 < int32Max)

theorem q4_1_dot_abs_no_int32_overflow (q : Nat) (x : Int)
    (hq : q ≤ 15) (hx : x.natAbs ≤ 127) :
    ((q4_1BlockWeights : Int) * (q : Int) * x).natAbs < int32Max := by
  have h := q4_1_dot_bound_no_int32_overflow q x hq hx
  have heq : ((q4_1BlockWeights : Int) * (q : Int) * x).natAbs =
      q4_1BlockWeights * q * x.natAbs := by
    simp [Int.natAbs_mul, Nat.mul_assoc]
  rw [heq]
  exact h

theorem q4_1_tiling_6656 : 6656 = 208 * q4_1BlockWeights ∧ 6656 % q4_1BlockWeights = 0 := by
  decide

theorem q4_1_tiling_19968 : 19968 = 624 * q4_1BlockWeights ∧ 19968 % q4_1BlockWeights = 0 := by
  decide

/-- Q5_1 block layout: fp16 scale (2) + fp16 min (2) + qh bits (4) + 16 packed 4-bit bytes (16) = 24 bytes / 32 weights. -/
def q5_1BlockWeights : Nat := 32
def q5_1ScaleBytes : Nat := 2
def q5_1MinBytes : Nat := 2
def q5_1QhBytes : Nat := 4
def q5_1DataBytes : Nat := 16
def q5_1BlockBytes : Nat := q5_1ScaleBytes + q5_1MinBytes + q5_1QhBytes + q5_1DataBytes

theorem q5_1_block_bytes_eq : q5_1BlockBytes = 24 := by
  decide

theorem q5_1_max_dot_no_int32_overflow : 32 * 31 * 127 < 2 ^ 31 - 1 := by
  decide

theorem q5_1_dot_bound_no_int32_overflow (q : Nat) (x : Int)
    (hq : q ≤ 31) (hx : x.natAbs ≤ 127) :
    q5_1BlockWeights * q * x.natAbs < int32Max := by
  have h1 : q * x.natAbs ≤ 31 * 127 := Nat.mul_le_mul hq hx
  have h2 : q5_1BlockWeights * (q * x.natAbs) ≤ q5_1BlockWeights * (31 * 127) :=
    Nat.mul_le_mul_left q5_1BlockWeights h1
  have h3 : q5_1BlockWeights * q * x.natAbs ≤ 32 * 31 * 127 := by
    simpa [q5_1BlockWeights, Nat.mul_assoc] using h2
  exact Nat.lt_of_le_of_lt h3 (by decide : 32 * 31 * 127 < int32Max)

theorem q5_1_dot_abs_no_int32_overflow (q : Nat) (x : Int)
    (hq : q ≤ 31) (hx : x.natAbs ≤ 127) :
    ((q5_1BlockWeights : Int) * (q : Int) * x).natAbs < int32Max := by
  have h := q5_1_dot_bound_no_int32_overflow q x hq hx
  have heq : ((q5_1BlockWeights : Int) * (q : Int) * x).natAbs =
      q5_1BlockWeights * q * x.natAbs := by
    simp [Int.natAbs_mul, Nat.mul_assoc]
  rw [heq]
  exact h

/-- IQ2_XXS superblock layout: fp16 d (2) + 8 sub-blocks × 8 bytes (64) = 66 bytes / 256 weights. -/
def iq2_xxsSuperblockWeights : Nat := 256
def iq2_xxsScaleBytes : Nat := 2
def iq2_xxsSubblocks : Nat := 8
def iq2_xxsBytesPerSubblock : Nat := 8
def iq2_xxsDataBytes : Nat := iq2_xxsSubblocks * iq2_xxsBytesPerSubblock
def iq2_xxsSuperblockBytes : Nat := iq2_xxsScaleBytes + iq2_xxsDataBytes

theorem iq2_xxs_data_bytes_eq : iq2_xxsDataBytes = 64 := by
  decide

theorem iq2_xxs_superblock_bytes_eq : iq2_xxsSuperblockBytes = 66 := by
  decide

theorem iq2_xxs_tiling_6656 : 6656 = 26 * iq2_xxsSuperblockWeights ∧ 6656 % iq2_xxsSuperblockWeights = 0 := by
  decide

theorem iq2_xxs_tiling_19968 : 19968 = 78 * iq2_xxsSuperblockWeights ∧ 19968 % iq2_xxsSuperblockWeights = 0 := by
  decide

/-- Causal attention mask valid key count for query position `pos`. -/
def causalValidLen (pos : Nat) : Nat := pos + 1

/-- Causal attention mask non-emptiness and in-bounds guarantee. -/
theorem causal_mask_valid_len_bounds (pos seq_len : Nat) (h : seq_len > pos) :
    1 ≤ causalValidLen pos ∧ causalValidLen pos ≤ seq_len := by
  constructor
  · exact Nat.succ_le_succ (Nat.zero_le pos)
  · exact Nat.succ_le_of_lt h

theorem causal_mask_nonzero (pos seq_len : Nat) (h : seq_len > pos) :
    causalValidLen pos ≠ 0 := by
  have hb := (causal_mask_valid_len_bounds pos seq_len h).1
  omega

#print axioms q4_1_block_bytes_eq
#print axioms q4_1_max_dot_no_int32_overflow
#print axioms q4_1_dot_bound_no_int32_overflow
#print axioms q4_1_dot_abs_no_int32_overflow
#print axioms q4_1_tiling_6656
#print axioms q4_1_tiling_19968
#print axioms q5_1_block_bytes_eq
#print axioms q5_1_max_dot_no_int32_overflow
#print axioms q5_1_dot_bound_no_int32_overflow
#print axioms q5_1_dot_abs_no_int32_overflow
#print axioms iq2_xxs_data_bytes_eq
#print axioms iq2_xxs_superblock_bytes_eq
#print axioms iq2_xxs_tiling_6656
#print axioms iq2_xxs_tiling_19968
#print axioms causal_mask_valid_len_bounds
#print axioms causal_mask_nonzero

end Glimmer.Phase16.Quant

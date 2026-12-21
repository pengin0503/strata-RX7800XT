-- track2_lean_theorems.lean
-- Pure Lean 4.37.1 verification for Track 2 (2-Stage INT4-G16 Draft Head).
-- Zero sorry, zero extra axioms.

namespace Track2Int4DraftHead

/-- Sum over a fixed-length vector of 16 integers. -/
def sum16 (f : Fin 16 → Int) : Int :=
  f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 +
  f 8 + f 9 + f 10 + f 11 + f 12 + f 13 + f 14 + f 15

/-- 256-byte ceiling alignment helper matching `df2_align256`. -/
def align256 (n : Nat) : Nat :=
  ((n + 255) / 256) * 256

/-- Exact algebraic equivalence of the INT4-G16 offset correction:
    `(-8 * ∑ x_i) + ∑ (w_i * x_i) = ∑ ((w_i - 8) * x_i)` for any 16 weights and activations. -/
theorem int4_g16_offset_correction_sound (w x : Fin 16 → Int) :
    (-8 : Int) * sum16 x + sum16 (fun i => w i * x i) =
    sum16 (fun i => (w i - 8) * x i) := by
  unfold sum16
  simp only [Int.sub_mul, Int.mul_add, Int.neg_mul]
  omega

/-- For 16 int8 activations bounded in `[-127, 127]`, `|sum16 x| ≤ 2032`
    and `8 * |sum16 x| ≤ 16256` (strictly inside int32 range). -/
theorem int4_g16_sum_bound (x : Fin 16 → Int)
    (hx : ∀ i : Fin 16, -127 ≤ x i ∧ x i ≤ 127) :
    (-2032 ≤ sum16 x ∧ sum16 x ≤ 2032) ∧
    (8 * (sum16 x).natAbs ≤ 16256) := by
  unfold sum16
  have h0 := hx 0
  have h1 := hx 1
  have h2 := hx 2
  have h3 := hx 3
  have h4 := hx 4
  have h5 := hx 5
  have h6 := hx 6
  have h7 := hx 7
  have h8 := hx 8
  have h9 := hx 9
  have h10 := hx 10
  have h11 := hx 11
  have h12 := hx 12
  have h13 := hx 13
  have h14 := hx 14
  have h15 := hx 15
  omega

/-- `align256 n` is always a multiple of 256 and satisfies `n ≤ align256 n`. -/
theorem int4_g16_scratch_aligned256 (n : Nat) :
    align256 n % 256 = 0 ∧ n ≤ align256 n := by
  unfold align256
  constructor
  · exact Nat.mul_mod_left ((n + 255) / 256) 256
  · omega

end Track2Int4DraftHead

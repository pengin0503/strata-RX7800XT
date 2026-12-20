/-
  GlimmerPhase12Avx512AndVnni.lean
  Pure Lean 4.37.1 verification of Phase 12 AVX-512F/BW/VNNI
  (zmm0..zmm31, 64-byte vectors) assembly invariants for Meta Muse Glimmer 1.5 30B.

  Zero Mathlib, zero `sorry`, zero custom axioms, zero warnings.
-/

namespace GlimmerPhase12Avx512AndVnni

/-! ## Architectural Constants -/

/-- Model vocabulary size. -/
def vocab : Nat := 202048

/-- Model hidden dimension. -/
def hidden : Nat := 6656

/-- Model FFN intermediate dimension. -/
def intermediate : Nat := 19968

/-- Attention head dimension. -/
def headDim : Nat := 128

/-- Number of FP32 or INT32 lanes per 512-bit ZMM register (64 bytes / 4 bytes). -/
def zmmLanes : Nat := 16

/-- Byte width of a ZMM vector register. -/
def zmmBytes : Nat := 64

/-- Number of floats processed per iteration under 4-ZMM-accumulator unrolling. -/
def unroll4Floats : Nat := 4 * zmmLanes

/-- Number of bits in an AVX-512 `k1` mask register for 16-lane FP32/INT32 ops. -/
def k1Bits : Nat := 16

/-- Number of bits in a `uint64_t` bitmask word. -/
def u64Bits : Nat := 64

/-- Number of 16-bit `k1` masks packed into one `uint64_t` word. -/
def k1PerU64 : Nat := 4

/-- Number of `uint64_t` words holding the exact vocab bitmask. -/
def vocabU64Words : Nat := 3157

/-- Number of elements in one Q8 quantization block. -/
def q8BlockElems : Nat := 32

/-- Number of Q8 blocks spanning `hidden = 6656`. -/
def hiddenQ8Blocks : Nat := 208

/-- Signed 32-bit maximum value `2^31 - 1`. -/
def int32Max : Nat := 2 ^ 31 - 1

/-- Magnitude of signed 32-bit minimum value `2^31`. -/
def int32MinMag : Nat := 2 ^ 31

/-! ## 1. Exact 16-Float ZMM Coverage & 4-ZMM Unrolling (Zero Scalar Tail) -/

theorem zmm_bytes_eq : zmmLanes * 4 = zmmBytes := rfl

theorem unroll4_eq_64 : unroll4Floats = 64 := rfl

theorem vocab_zmm16_exact : vocab = 12628 * zmmLanes := rfl

theorem vocab_zmm16_no_tail : vocab % zmmLanes = 0 := rfl

theorem hidden_zmm16_exact : hidden = 416 * zmmLanes := rfl

theorem hidden_zmm16_no_tail : hidden % zmmLanes = 0 := rfl

theorem intermediate_zmm16_exact : intermediate = 1248 * zmmLanes := rfl

theorem intermediate_zmm16_no_tail : intermediate % zmmLanes = 0 := rfl

theorem head_dim_zmm16_exact : headDim = 8 * zmmLanes := rfl

theorem head_dim_zmm16_no_tail : headDim % zmmLanes = 0 := rfl

theorem hidden_unroll4_exact : hidden = 104 * unroll4Floats := rfl

theorem hidden_unroll4_no_tail : hidden % unroll4Floats = 0 := rfl

theorem intermediate_unroll4_exact : intermediate = 312 * unroll4Floats := rfl

theorem intermediate_unroll4_no_tail : intermediate % unroll4Floats = 0 := rfl

theorem head_dim_unroll4_exact : headDim = 2 * unroll4Floats := rfl

theorem vocab_unroll4_exact : vocab = 3157 * unroll4Floats := rfl

/-! ## 2. AVX-512 `k1` 16-Bit Mask Register Exact Vocab Bitmask Tiling -/

theorem k1_per_u64_exact : k1PerU64 * k1Bits = u64Bits := rfl

theorem vocab_u64_to_k1_masks : vocabU64Words * k1PerU64 = 12628 := rfl

theorem vocab_k1_masks_exact : (vocabU64Words * k1PerU64) * k1Bits = vocab := rfl

theorem vocab_u64_bits_exact : vocabU64Words * u64Bits = vocab := rfl

theorem vocab_bitmask_zero_trailing_bits : vocabU64Words * u64Bits - vocab = 0 := rfl

theorem vocab_bitmask_no_remainder : vocab % u64Bits = 0 := rfl

theorem k1_slice_offset_in_bounds (j : Nat) (hj : j < k1PerU64) :
    j * k1Bits + k1Bits ≤ u64Bits := by
  unfold k1PerU64 k1Bits u64Bits at *
  omega

/-! ## 3. AVX-512 VNNI `vpdpbusd` Int32 Accumulation No-Overflow -/

/-- One `vpdpbusd` lane sums 4 byte-products: max positive `4 * 255 * 127 = 129540`. -/
theorem vpdpbusd_4prod_max_pos : 4 * 255 * 127 = 129540 := rfl

/-- One `vpdpbusd` lane sums 4 byte-products: max negative magnitude `4 * 255 * 128 = 130560`. -/
theorem vpdpbusd_4prod_max_neg_mag : 4 * 255 * 128 = 130560 := rfl

theorem hidden_q8_blocks_exact : hiddenQ8Blocks * q8BlockElems = hidden := rfl

theorem q8_one_block_no_overflow : q8BlockElems * 128 * 127 = 520192 ∧ 520192 < int32Max := by
  decide

theorem q8_two_blocks_exact : 2 * q8BlockElems = 64 := rfl

theorem q8_two_blocks_pos_exact : 64 * 128 * 127 = 1040384 := rfl

theorem q8_two_blocks_no_overflow : 64 * 128 * 127 < int32Max := by
  decide

theorem hidden_all_blocks_pos_exact : hidden * 128 * 127 = 108199936 := by
  decide

theorem hidden_all_blocks_no_overflow : hidden * 128 * 127 < int32Max := by
  decide

theorem hidden_all_blocks_neg_mag_no_overflow : hidden * 128 * 128 < int32MinMag := by
  decide

/-- Worst-case unsigned byte `255` × signed byte `127` across all `6656` hidden elements. -/
theorem hidden_full_u8_pos_no_overflow :
    hidden * 255 * 127 = 215554560 ∧ hidden * 255 * 127 < int32Max := by
  decide

/-- Worst-case unsigned byte `255` × signed byte `-128` magnitude across all `6656` hidden elements. -/
theorem hidden_full_u8_neg_mag_no_overflow :
    hidden * 255 * 128 = 217251840 ∧ hidden * 255 * 128 < int32MinMag := by
  decide

/-- Parametric single-step `vpdpbusd` accumulation bound for any 4 `(u8, i8)` pairs. -/
theorem vpdpbusd_lane_step_bound
    (u0 u1 u2 u3 : Nat) (s0 s1 s2 s3 : Int)
    (hu0 : u0 ≤ 255) (hu1 : u1 ≤ 255) (hu2 : u2 ≤ 255) (hu3 : u3 ≤ 255)
    (hs0 : -128 ≤ s0 ∧ s0 ≤ 127) (hs1 : -128 ≤ s1 ∧ s1 ≤ 127)
    (hs2 : -128 ≤ s2 ∧ s2 ≤ 127) (hs3 : -128 ≤ s3 ∧ s3 ≤ 127) :
    -(130560 : Int) ≤
      (u0 : Int) * s0 + (u1 : Int) * s1 + (u2 : Int) * s2 + (u3 : Int) * s3 ∧
    (u0 : Int) * s0 + (u1 : Int) * s1 + (u2 : Int) * s2 + (u3 : Int) * s3 ≤
      (129540 : Int) := by
  have term_bound : ∀ (u : Nat) (s : Int), u ≤ 255 → -128 ≤ s ∧ s ≤ 127 →
      -(32640 : Int) ≤ (u : Int) * s ∧ (u : Int) * s ≤ (32385 : Int) := by
    intro u s hu ⟨hs_lo, hs_hi⟩
    have hu_nonneg : (0 : Int) ≤ (u : Int) := Int.natCast_nonneg u
    have hu_hi : (u : Int) ≤ 255 := Int.ofNat_le.mpr hu
    constructor
    · have h1 : (u : Int) * (-128) ≤ (u : Int) * s := Int.mul_le_mul_of_nonneg_left hs_lo hu_nonneg
      have h2 : -(32640 : Int) ≤ (u : Int) * (-128) := by omega
      omega
    · have h1 : (u : Int) * s ≤ (u : Int) * 127 := Int.mul_le_mul_of_nonneg_left hs_hi hu_nonneg
      have h2 : (u : Int) * 127 ≤ (32385 : Int) := by omega
      omega
  have b0 := term_bound u0 s0 hu0 hs0
  have b1 := term_bound u1 s1 hu1 hs1
  have b2 := term_bound u2 s2 hu2 hs2
  have b3 := term_bound u3 s3 hu3 hs3
  omega

/-- Accumulating `k ≤ hidden / 4 = 1664` `vpdpbusd` steps keeps the int32 lane strictly in range. -/
theorem vpdpbusd_hidden_accum_no_overflow (k : Nat) (hk : k ≤ hidden / 4) :
    (k : Int) * 129540 < (int32Max : Int) ∧ (k : Int) * 130560 < (int32MinMag : Int) := by
  have hk' : (k : Int) ≤ 1664 := by
    change k ≤ 1664 at hk
    omega
  constructor
  · unfold int32Max; omega
  · unfold int32MinMag; omega

/-! ## 4. Axiom Verification (Zero `sorryAx`, Zero Custom Axioms) -/

#print axioms vocab_zmm16_exact
#print axioms hidden_zmm16_exact
#print axioms intermediate_zmm16_exact
#print axioms head_dim_zmm16_exact
#print axioms hidden_unroll4_exact
#print axioms intermediate_unroll4_exact
#print axioms vocab_u64_to_k1_masks
#print axioms vocab_k1_masks_exact
#print axioms vocab_bitmask_zero_trailing_bits
#print axioms vpdpbusd_4prod_max_pos
#print axioms q8_two_blocks_no_overflow
#print axioms hidden_all_blocks_no_overflow
#print axioms hidden_full_u8_pos_no_overflow
#print axioms vpdpbusd_lane_step_bound
#print axioms vpdpbusd_hidden_accum_no_overflow

end GlimmerPhase12Avx512AndVnni

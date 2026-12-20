namespace Glimmer.Phase15.Quant

/-!
# Glimmer Phase 15: Quantization Layouts, Overflow Safety, and AVX-512 Tiling

Formal verification of:
1. `IQ4_XS` superblock byte layout, non-linear LUT bound, 6-bit signed scale bound,
   and int32 dot-product overflow safety.
2. `Q5_0` block byte layout, 5-bit signed weight range, int32 dot-product overflow
   safety, and exact zero-tail tiling for dimensions 6656 and 19968.
3. `Q8_K` superblock byte layout and int16 overflow safety for 16-element `bsum`.
4. AVX-512 4-ZMM unroll (64 FP32 elements/iteration) exact zero-tail tiling for
   LayerNorm and GELU at dimensions 6656 and 19968.

Pure Lean 4 Stdlib only (no Mathlib, no `sorry`).
-/

/-- Signed integer bounds. -/
def INT16_MIN : Int := -32768
def INT16_MAX : Int := 32767
def INT32_MIN : Int := -2147483648
def INT32_MAX : Int := 2147483647

theorem int16_bounds_def :
    INT16_MIN = -(2 ^ 15) ∧ INT16_MAX = 2 ^ 15 - 1 := by
  decide

theorem int32_bounds_def :
    INT32_MIN = -(2 ^ 31) ∧ INT32_MAX = 2 ^ 31 - 1 := by
  decide

/-! ## Helper: Bounded list sums -/

private theorem sum_bounds_of_mem_bounds {lo hi : Int} :
    ∀ (xs : List Int), (∀ x ∈ xs, lo ≤ x ∧ x ≤ hi) →
      (xs.length : Int) * lo ≤ xs.sum ∧ xs.sum ≤ (xs.length : Int) * hi
  | [], _ => by simp
  | x :: xs, h => by
    have hx : lo ≤ x ∧ x ≤ hi := h x (List.mem_cons_self)
    have hxs := sum_bounds_of_mem_bounds xs (fun y hy => h y (List.mem_cons_of_mem x hy))
    simp only [List.length_cons, List.sum_cons, Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
    omega

private theorem sum_natAbs_le_of_mem_le {b : Nat} :
    ∀ (xs : List Int), (∀ x ∈ xs, x.natAbs ≤ b) →
      xs.sum.natAbs ≤ xs.length * b
  | [], _ => by simp
  | x :: xs, h => by
    have hx : x.natAbs ≤ b := h x (List.mem_cons_self)
    have hxs := sum_natAbs_le_of_mem_le xs (fun y hy => h y (List.mem_cons_of_mem x hy))
    simp only [List.length_cons, List.sum_cons, Nat.add_mul, Nat.one_mul]
    omega

/-! ## 1. IQ4_XS Superblock Layout & Overflow Safety -/

def iq4xsFp16ScaleBytes : Nat := 2
def iq4xsScalesHighBytes : Nat := 2
def iq4xsScalesLowBytes : Nat := 4
def iq4xsQsBytes : Nat := 128

def iq4xsSuperblockBytes : Nat :=
  iq4xsFp16ScaleBytes + iq4xsScalesHighBytes + iq4xsScalesLowBytes + iq4xsQsBytes

def iq4xsSubblocks : Nat := 8
def iq4xsSubblockWeights : Nat := 32
def iq4xsSuperblockWeights : Nat := iq4xsSubblocks * iq4xsSubblockWeights

theorem iq4xs_superblock_bytes_eq :
    2 + 2 + 4 + 128 = 136 ∧ iq4xsSuperblockBytes = 136 := by
  decide

theorem iq4xs_superblock_weights_eq :
    8 * 32 = 256 ∧ iq4xsSuperblockWeights = 256 := by
  decide

/-- Standard `IQ4_NL` / `IQ4_XS` 16-entry non-linear quantization LUT (`kvalues_iq4nl`). -/
def iq4nlLut : List Int :=
  [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

theorem iq4nl_lut_length : iq4nlLut.length = 16 := by
  decide

theorem iq4nl_lut_abs_le_127 :
    ∀ v ∈ iq4nlLut, v.natAbs ≤ 127 := by
  decide

theorem iq4nl_lut_max_abs_eq_127 :
    ∃ v ∈ iq4nlLut, v.natAbs = 127 := by
  exact ⟨-127, by decide, by decide⟩

/-- 6-bit unsigned sub-block scale `ls ∈ [0, 63]` biased by `-32` satisfies `|ls - 32| ≤ 32`. -/
theorem iq4xs_scale_abs_le_32 (ls : Nat) (hls : ls < 64) :
    -32 ≤ (ls : Int) - 32 ∧ (ls : Int) - 32 ≤ 31 ∧ ((ls : Int) - 32).natAbs ≤ 32 := by
  omega

/-- Concrete worst-case per-superblock int32 dot-product bound for `IQ4_XS`. -/
theorem iq4xs_superblock_dot_no_int32_overflow :
    256 * 127 * 127 * 32 < 2 ^ 31 - 1 ∧
    -(2 ^ 31 : Int) ≤ -(256 * 127 * 127 * 32 : Int) ∧
    (256 * 127 * 127 * 32 : Int) ≤ 2 ^ 31 - 1 := by
  decide

/-- Quantified per-superblock int32 dot-product safety for any 256 terms bounded by `127 * 127 * 32`. -/
theorem iq4xs_superblock_terms_no_int32_overflow
    (terms : List Int)
    (hlen : terms.length = 256)
    (hbound : ∀ t ∈ terms, t.natAbs ≤ 127 * 127 * 32) :
    INT32_MIN ≤ terms.sum ∧ terms.sum ≤ INT32_MAX := by
  have hsum : terms.sum.natAbs ≤ 256 * (127 * 127 * 32) := by
    simpa [hlen] using sum_natAbs_le_of_mem_le terms hbound
  unfold INT32_MIN INT32_MAX
  omega

/-! ## 2. Q5_0 Block Layout, Overflow Safety & Zero-Tail Tiling -/

def q5_0Fp16ScaleBytes : Nat := 2
def q5_0QhBytes : Nat := 4
def q5_0QsBytes : Nat := 16

def q5_0BlockBytes : Nat := q5_0Fp16ScaleBytes + q5_0QhBytes + q5_0QsBytes
def q5_0BlockWeights : Nat := 32

theorem q5_0_block_bytes_eq :
    2 + 4 + 16 = 22 ∧ q5_0BlockBytes = 22 := by
  decide

/-- 5-bit unsigned quantized value `u ∈ [0, 31]` centered by `-16` lies in `[-16, 15]` (`|w| ≤ 16`). -/
theorem q5_0_weight_range (u : Nat) (hu : u < 32) :
    -16 ≤ (u : Int) - 16 ∧ (u : Int) - 16 ≤ 15 ∧ ((u : Int) - 16).natAbs ≤ 16 := by
  omega

/-- Concrete per-block int32 dot-product bound for `Q5_0` against `int8` activations (`|a| ≤ 127`). -/
theorem q5_0_block_dot_no_int32_overflow :
    32 * 16 * 127 < 2 ^ 31 - 1 ∧
    -(2 ^ 31 : Int) ≤ -(32 * 16 * 127 : Int) ∧
    (32 * 16 * 127 : Int) ≤ 2 ^ 31 - 1 := by
  decide

/-- Quantified per-block int32 dot-product safety for `Q5_0`. -/
theorem q5_0_block_terms_no_int32_overflow
    (terms : List Int)
    (hlen : terms.length = 32)
    (hbound : ∀ t ∈ terms, t.natAbs ≤ 16 * 127) :
    INT32_MIN ≤ terms.sum ∧ terms.sum ≤ INT32_MAX := by
  have hsum : terms.sum.natAbs ≤ 32 * (16 * 127) := by
    simpa [hlen] using sum_natAbs_le_of_mem_le terms hbound
  unfold INT32_MIN INT32_MAX
  omega

/-- Exact zero-tail `Q5_0` block tiling for hidden/FFN dimensions 6656 and 19968. -/
theorem q5_0_tiling_6656 :
    6656 / 32 = 208 ∧ 6656 % 32 = 0 ∧ 208 * 32 = 6656 := by
  decide

theorem q5_0_tiling_19968 :
    19968 / 32 = 624 ∧ 19968 % 32 = 0 ∧ 624 * 32 = 19968 := by
  decide

/-! ## 3. Q8_K Superblock Layout & int16 `bsum` Overflow Safety -/

def q8kFp32ScaleBytes : Nat := 4
def q8kQsBytes : Nat := 256
def q8kBsumsBytes : Nat := 32

def q8kSuperblockBytes : Nat := q8kFp32ScaleBytes + q8kQsBytes + q8kBsumsBytes
def q8kSubblocks : Nat := 16
def q8kSubblockWeights : Nat := 16
def q8kSuperblockWeights : Nat := q8kSubblocks * q8kSubblockWeights

theorem q8k_superblock_bytes_eq :
    4 + 256 + 32 = 292 ∧ q8kSuperblockBytes = 292 := by
  decide

theorem q8k_superblock_weights_eq :
    16 * 16 = 256 ∧ q8kSuperblockWeights = 256 := by
  decide

/-- Concrete `int16` bounds for the sum of 16 signed `int8` values in `[-128, 127]`. -/
theorem q8k_bsum_bounds_concrete :
    16 * (-128 : Int) = -2048 ∧
    16 * (127 : Int) = 2032 ∧
    -32768 ≤ (-2048 : Int) ∧
    (2032 : Int) ≤ 32767 := by
  decide

/-- Quantified `int16` overflow safety for any 16-element `int8` sub-block sum `bsum`. -/
theorem q8k_bsum_no_int16_overflow
    (xs : List Int)
    (hlen : xs.length = 16)
    (hbound : ∀ x ∈ xs, -128 ≤ x ∧ x ≤ 127) :
    INT16_MIN ≤ xs.sum ∧ xs.sum ≤ INT16_MAX := by
  have ⟨hlo, hhi⟩ := sum_bounds_of_mem_bounds xs hbound
  simp [hlen] at hlo hhi
  unfold INT16_MIN INT16_MAX
  omega

/-! ## 4. AVX-512 4-ZMM Unroll Zero-Tail Tiling (LayerNorm & GELU) -/

def fp32PerZmm : Nat := 16
def zmmUnrollCount : Nat := 4
def fp32PerIter : Nat := zmmUnrollCount * fp32PerZmm

theorem avx512_4zmm_elements_per_iter :
    fp32PerIter = 64 := by
  decide

/-- Exact zero-tail tiling for LayerNorm at dim = 6656 (`104 * 64 = 6656`). -/
theorem avx512_layernorm_tiling_6656 :
    6656 = 104 * 64 ∧ 6656 / fp32PerIter = 104 ∧ 6656 % fp32PerIter = 0 := by
  decide

/-- Exact zero-tail tiling for LayerNorm at dim = 19968 (`312 * 64 = 19968`). -/
theorem avx512_layernorm_tiling_19968 :
    19968 = 312 * 64 ∧ 19968 / fp32PerIter = 312 ∧ 19968 % fp32PerIter = 0 := by
  decide

/-- Exact zero-tail tiling for GELU at dim = 6656 (`104 * 64 = 6656`). -/
theorem avx512_gelu_tiling_6656 :
    6656 = 104 * 64 ∧ 6656 / fp32PerIter = 104 ∧ 6656 % fp32PerIter = 0 := by
  decide

/-- Exact zero-tail tiling for GELU at dim = 19968 (`312 * 64 = 19968`). -/
theorem avx512_gelu_tiling_19968 :
    19968 = 312 * 64 ∧ 19968 / fp32PerIter = 312 ∧ 19968 % fp32PerIter = 0 := by
  decide

/-! ## Axiom Audits -/

#print axioms iq4xs_superblock_bytes_eq
#print axioms iq4nl_lut_abs_le_127
#print axioms iq4xs_scale_abs_le_32
#print axioms iq4xs_superblock_dot_no_int32_overflow
#print axioms iq4xs_superblock_terms_no_int32_overflow
#print axioms q5_0_block_bytes_eq
#print axioms q5_0_weight_range
#print axioms q5_0_block_dot_no_int32_overflow
#print axioms q5_0_tiling_6656
#print axioms q5_0_tiling_19968
#print axioms q8k_superblock_bytes_eq
#print axioms q8k_bsum_bounds_concrete
#print axioms q8k_bsum_no_int16_overflow
#print axioms avx512_layernorm_tiling_6656
#print axioms avx512_layernorm_tiling_19968
#print axioms avx512_gelu_tiling_6656
#print axioms avx512_gelu_tiling_19968

end Glimmer.Phase15.Quant

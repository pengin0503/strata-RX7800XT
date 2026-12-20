/-!
# Glimmer Phase 14: Model-Agnostic K-Quant & AVX-512F Prefill GEMM Invariants

Pure Lean 4.37.1 (zero Mathlib, zero `sorry`, zero custom axioms) verification of:
1. K-quant superblock byte layouts (`Q4_K`: 144B/256, `Q5_K`: 176B/256, `Q2_K`: 84B/256),
   exact zero-tail tiling for `hidden = 6656` and `intermediate = 19968`, and
   `Int32` accumulator non-overflow bounds.
2. 6×16 AVX-512F Prefill GEMM microkernel register budget and exact zero-tail
   16-column tiling for `6656`, `19968`, and `202048`.
-/

namespace Glimmer.Phase14

/-! ## 1. K-Quant Superblock Layouts (256 elements per superblock) -/

def superblockElems : Nat := 256
def int32Max : Nat := 2 ^ 31 - 1

-- Q4_K layout: d (fp16) + dmin (fp16) + scales (12B) + qs (128B)
def q4kDBytes : Nat := 2
def q4kDminBytes : Nat := 2
def q4kScalesBytes : Nat := 12
def q4kQsBytes : Nat := 128
def q4kSuperblockBytes : Nat := q4kDBytes + q4kDminBytes + q4kScalesBytes + q4kQsBytes

-- Q5_K layout: d (fp16) + dmin (fp16) + scales (12B) + qh (32B) + qs (128B)
def q5kDBytes : Nat := 2
def q5kDminBytes : Nat := 2
def q5kScalesBytes : Nat := 12
def q5kQhBytes : Nat := 32
def q5kQsBytes : Nat := 128
def q5kSuperblockBytes : Nat :=
  q5kDBytes + q5kDminBytes + q5kScalesBytes + q5kQhBytes + q5kQsBytes

-- Q2_K layout: scales (16B) + qs (64B) + d (fp16) + dmin (fp16)
def q2kScalesBytes : Nat := 16
def q2kQsBytes : Nat := 64
def q2kDBytes : Nat := 2
def q2kDminBytes : Nat := 2
def q2kSuperblockBytes : Nat := q2kScalesBytes + q2kQsBytes + q2kDBytes + q2kDminBytes

theorem q4k_superblock_bytes_eq : q4kSuperblockBytes = 144 := rfl
theorem q5k_superblock_bytes_eq : q5kSuperblockBytes = 176 := rfl
theorem q2k_superblock_bytes_eq : q2kSuperblockBytes = 84 := rfl

-- Bit-packing exactness for 256 elements
theorem q4k_qs_covers_256 : q4kQsBytes * 2 = superblockElems := rfl
theorem q5k_qs_covers_256 : q5kQsBytes * 2 = superblockElems := rfl
theorem q5k_qh_covers_256 : q5kQhBytes * 8 = superblockElems := rfl
theorem q2k_qs_covers_256 : q2kQsBytes * 4 = superblockElems := rfl

-- Model dimensions (Phase 14)
def hiddenDim : Nat := 6656
def intermediateDim : Nat := 19968
def vocabDim : Nat := 202048

-- Exact zero-tail superblock tiling
theorem hidden_superblock_tiling : hiddenDim = 26 * superblockElems := rfl
theorem hidden_superblock_mod_zero : hiddenDim % superblockElems = 0 := rfl
theorem intermediate_superblock_tiling : intermediateDim = 78 * superblockElems := rfl
theorem intermediate_superblock_mod_zero : intermediateDim % superblockElems = 0 := rfl

-- Exact row byte sizes per K-quant format
theorem q4k_hidden_row_bytes : 26 * q4kSuperblockBytes = 3744 := rfl
theorem q5k_hidden_row_bytes : 26 * q5kSuperblockBytes = 4576 := rfl
theorem q2k_hidden_row_bytes : 26 * q2kSuperblockBytes = 2184 := rfl

theorem q4k_intermediate_row_bytes : 78 * q4kSuperblockBytes = 11232 := rfl
theorem q5k_intermediate_row_bytes : 78 * q5kSuperblockBytes = 13728 := rfl
theorem q2k_intermediate_row_bytes : 78 * q2kSuperblockBytes = 6552 := rfl

-- Int32 non-overflow proofs for superblock dot-product accumulators
def q4kMaxAccum : Nat := 256 * 15 * 127 * 63
def q5kMaxAccum : Nat := 256 * 31 * 127 * 63
def q2kMaxAccum : Nat := 256 * 3 * 127 * 15

theorem q4k_max_accum_eq : q4kMaxAccum = 30723840 := rfl
theorem q5k_max_accum_eq : q5kMaxAccum = 63495936 := rfl
theorem q2k_max_accum_eq : q2kMaxAccum = 1463040 := rfl

theorem int32_max_eq : int32Max = 2147483647 := rfl

theorem q4k_int32_no_overflow : q4kMaxAccum < int32Max := by decide
theorem q5k_int32_no_overflow : q5kMaxAccum < int32Max := by decide
theorem q2k_int32_no_overflow : q2kMaxAccum < int32Max := by decide

-- Signed symmetric bound: fits strictly inside [-2^31, 2^31 - 1]
theorem kquant_accum_ordering :
    q2kMaxAccum < q4kMaxAccum ∧ q4kMaxAccum < q5kMaxAccum ∧ q5kMaxAccum < int32Max := by
  decide

/-! ## 2. 6×16 AVX-512F Prefill GEMM Microkernel Register Budget -/

def avx512ZmmCount : Nat := 32
def zmmFp32Lanes : Nat := 16
def gemmTileRows : Nat := 6
def gemmTileZmmCols : Nat := 1

def gemmAccumZmms : Nat := gemmTileRows * gemmTileZmmCols
def gemmOutputFloats : Nat := gemmTileRows * (gemmTileZmmCols * zmmFp32Lanes)
def gemmFreeZmms : Nat := avx512ZmmCount - gemmAccumZmms

theorem gemm_accum_zmms_eq : gemmAccumZmms = 6 := rfl
theorem gemm_output_floats_eq : gemmOutputFloats = 96 := rfl
theorem gemm_free_zmms_eq : gemmFreeZmms = 26 := rfl
theorem gemm_no_register_spill : gemmAccumZmms < avx512ZmmCount := by decide
theorem gemm_budget_conservation : gemmAccumZmms + gemmFreeZmms = avx512ZmmCount := rfl

-- Exact zero-tail 16-column vector tiling
theorem hidden_col16_tiling : hiddenDim = 416 * zmmFp32Lanes := rfl
theorem hidden_col16_mod_zero : hiddenDim % zmmFp32Lanes = 0 := rfl

theorem intermediate_col16_tiling : intermediateDim = 1248 * zmmFp32Lanes := rfl
theorem intermediate_col16_mod_zero : intermediateDim % zmmFp32Lanes = 0 := rfl

theorem vocab_col16_tiling : vocabDim = 12628 * zmmFp32Lanes := rfl
theorem vocab_col16_mod_zero : vocabDim % zmmFp32Lanes = 0 := rfl

/-! ## 3. Axiom Audit -/

#print axioms q4k_superblock_bytes_eq
#print axioms q5k_superblock_bytes_eq
#print axioms q2k_superblock_bytes_eq
#print axioms hidden_superblock_tiling
#print axioms intermediate_superblock_tiling
#print axioms q4k_int32_no_overflow
#print axioms q5k_int32_no_overflow
#print axioms q2k_int32_no_overflow
#print axioms gemm_accum_zmms_eq
#print axioms gemm_output_floats_eq
#print axioms gemm_free_zmms_eq
#print axioms gemm_no_register_spill
#print axioms hidden_col16_tiling
#print axioms intermediate_col16_tiling
#print axioms vocab_col16_tiling

end Glimmer.Phase14

namespace Glimmer.Phase16.Embed

/-!
# Glimmer Phase 16: Embed & Mix — Formal Verification Ledger

Pure Lean 4 Stdlib proofs (no Mathlib, no `sorry`, no `native_decide`):
1. AVX-512 4-ZMM unroll (`64` elems/iter) exact zero-tail tiling for
   `F16 x F32` dot, `BF16 x F32` dot, `axpy`, and `elemwise_mul_add`:
   `128 = 2 * 64`, `6656 = 104 * 64`, `19968 = 312 * 64`.
2. Token embedding FP16 table byte-offset safety:
   for `token_id < 202048` and `hidden = 6656`,
   `token_id * hidden * 2 < 202048 * 6656 * 2 = 2689662976 < 2^32 < 2^64`.
3. Exact 16-lane ZMM alignment for `6656 = 416 * 16`, `19968 = 1248 * 16`,
   and `202048 = 12628 * 16`.
-/

/-- Number of 32-bit lanes in an AVX-512 ZMM register. -/
def zmmLanes : Nat := 16

/-- Elements processed per iteration by a 4-ZMM unrolled loop. -/
def unroll4Width : Nat := 4 * zmmLanes

/-- Number of bytes per FP16 element. -/
def fp16Bytes : Nat := 2

/-- Model vocabulary size (embedding table row count). -/
def vocabSize : Nat := 202048

/-- Model hidden dimension. -/
def hiddenDim : Nat := 6656

/-- Expanded mix / FFN dimension. -/
def mixDim : Nat := 19968

/-- Head / tile dimension. -/
def tileDim128 : Nat := 128

/-- Kernels covered by the 4-ZMM unrolled zero-tail schedule. -/
inductive Unroll4Kernel where
  | f16xF32Dot
  | bf16xF32Dot
  | axpy
  | elemwiseMulAdd
  deriving DecidableEq, Repr

/-- Number of elements processed per iteration for each supported kernel. -/
def kernelElemsPerIter : Unroll4Kernel → Nat
  | .f16xF32Dot => unroll4Width
  | .bf16xF32Dot => unroll4Width
  | .axpy => unroll4Width
  | .elemwiseMulAdd => unroll4Width

theorem unroll4Width_eq : unroll4Width = 64 := rfl

theorem kernelElemsPerIter_eq_64 (k : Unroll4Kernel) : kernelElemsPerIter k = 64 := by
  cases k <;> rfl

/-! ## 1. AVX-512 4-ZMM Unroll (`64` elems/iter) Exact Zero-Tail Tiling -/

theorem tile_128_eq : tileDim128 = 2 * unroll4Width := by decide
theorem tile_128_mod : tileDim128 % unroll4Width = 0 := by decide

theorem tile_6656_eq : hiddenDim = 104 * unroll4Width := by decide
theorem tile_6656_mod : hiddenDim % unroll4Width = 0 := by decide

theorem tile_19968_eq : mixDim = 312 * unroll4Width := by decide
theorem tile_19968_mod : mixDim % unroll4Width = 0 := by decide

theorem kernel_zero_tail_128 (k : Unroll4Kernel) :
    128 = 2 * kernelElemsPerIter k ∧ 128 % kernelElemsPerIter k = 0 := by
  rw [kernelElemsPerIter_eq_64]
  decide

theorem kernel_zero_tail_6656 (k : Unroll4Kernel) :
    6656 = 104 * kernelElemsPerIter k ∧ 6656 % kernelElemsPerIter k = 0 := by
  rw [kernelElemsPerIter_eq_64]
  decide

theorem kernel_zero_tail_19968 (k : Unroll4Kernel) :
    19968 = 312 * kernelElemsPerIter k ∧ 19968 % kernelElemsPerIter k = 0 := by
  rw [kernelElemsPerIter_eq_64]
  decide

/-! ## 2. Token Embedding FP16 Table Byte-Offset Safety -/

def embedTableBytes : Nat := vocabSize * hiddenDim * fp16Bytes

theorem embedTableBytes_eq : vocabSize * hiddenDim * fp16Bytes = 2689662976 := by decide

theorem embedTableBytes_lt_u32 : vocabSize * hiddenDim * fp16Bytes < 2 ^ 32 := by decide

theorem embedTableBytes_lt_u64 : vocabSize * hiddenDim * fp16Bytes < 2 ^ 64 := by decide

theorem token_byte_offset_lt_table (token_id : Nat) (h : token_id < vocabSize) :
    token_id * hiddenDim * fp16Bytes < vocabSize * hiddenDim * fp16Bytes := by
  have h1 : token_id * hiddenDim < vocabSize * hiddenDim :=
    Nat.mul_lt_mul_of_pos_right h (by decide : 0 < hiddenDim)
  exact Nat.mul_lt_mul_of_pos_right h1 (by decide : 0 < fp16Bytes)

theorem token_byte_offset_lt_2689662976 (token_id : Nat) (h : token_id < vocabSize) :
    token_id * hiddenDim * fp16Bytes < 2689662976 := by
  rw [← embedTableBytes_eq]
  exact token_byte_offset_lt_table token_id h

theorem token_byte_offset_fits_u32 (token_id : Nat) (h : token_id < vocabSize) :
    token_id * hiddenDim * fp16Bytes < 2 ^ 32 :=
  Nat.lt_trans (token_byte_offset_lt_table token_id h) embedTableBytes_lt_u32

theorem token_byte_offset_fits_u64 (token_id : Nat) (h : token_id < vocabSize) :
    token_id * hiddenDim * fp16Bytes < 2 ^ 64 :=
  Nat.lt_trans (token_byte_offset_lt_table token_id h) embedTableBytes_lt_u64

/-- Row end byte offset `(token_id + 1) * hidden * 2` also fits within `uint32_t` and `size_t`. -/
theorem token_row_end_fits_u32 (token_id : Nat) (h : token_id < vocabSize) :
    (token_id + 1) * hiddenDim * fp16Bytes ≤ 2689662976 ∧
    (token_id + 1) * hiddenDim * fp16Bytes < 2 ^ 32 := by
  have h_le : (token_id + 1) * hiddenDim * fp16Bytes ≤ vocabSize * hiddenDim * fp16Bytes := by
    have h1 : (token_id + 1) * hiddenDim ≤ vocabSize * hiddenDim :=
      Nat.mul_le_mul_right hiddenDim (Nat.succ_le_of_lt h)
    exact Nat.mul_le_mul_right fp16Bytes h1
  constructor
  · rw [← embedTableBytes_eq]
    exact h_le
  · exact Nat.lt_of_le_of_lt h_le embedTableBytes_lt_u32

/-! ## 3. Exact 16-Lane ZMM Alignment -/

theorem zmm_align_6656_eq : hiddenDim = 416 * zmmLanes := by decide
theorem zmm_align_6656_mod : hiddenDim % zmmLanes = 0 := by decide

theorem zmm_align_19968_eq : mixDim = 1248 * zmmLanes := by decide
theorem zmm_align_19968_mod : mixDim % zmmLanes = 0 := by decide

theorem zmm_align_202048_eq : vocabSize = 12628 * zmmLanes := by decide
theorem zmm_align_202048_mod : vocabSize % zmmLanes = 0 := by decide

/-! ## Axiom Audit -/

#print axioms kernel_zero_tail_128
#print axioms kernel_zero_tail_6656
#print axioms kernel_zero_tail_19968
#print axioms embedTableBytes_eq
#print axioms token_byte_offset_fits_u32
#print axioms token_row_end_fits_u32
#print axioms zmm_align_6656_eq
#print axioms zmm_align_19968_eq
#print axioms zmm_align_202048_eq

end Glimmer.Phase16.Embed

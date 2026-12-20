/-!
# Glimmer Phase 17: Quantization, 4-Row GEMV, and Min-P/Top-P Filtering

Pure Lean 4 (no Mathlib) formal verification of:
1. IQ4_NL block layout, codebook bounds, and int32 dot-product overflow safety.
2. 4-row Q4_K GEMV AVX-512 ZMM register budget and superblock divisibility.
3. Min-P filter cardinality bound and nonemptiness when `t ≤ max(logits)`.
4. Vocab 202,048 AVX-512 tiling (16-lane ZMM vectors and 4-ZMM unrolled iterations).
-/

namespace Glimmer.Phase17.QuantAndGemv

/-! ## 1. IQ4_NL Block Layout & Overflow Safety -/

/-- Bytes for the FP16 scale header `d` in an IQ4_NL block. -/
def iq4nlScaleBytes : Nat := 2

/-- Bytes for 32 packed 4-bit nonlinear codebook indices in an IQ4_NL block. -/
def iq4nlQuantBytes : Nat := 16

/-- Total bytes per 32-weight IQ4_NL block. -/
def iq4nlBlockBytes : Nat := iq4nlScaleBytes + iq4nlQuantBytes

/-- Number of weights per IQ4_NL block. -/
def iq4nlBlockSize : Nat := 32

/-- Maximum signed int32 value (`2^31 - 1`). -/
def int32Max : Int := 2147483647

/-- Minimum signed int32 value (`-2^31`). -/
def int32Min : Int := -2147483648

theorem iq4nl_block_bytes_eq : iq4nlBlockBytes = 2 + 16 := by rfl

theorem iq4nl_block_bytes_value : iq4nlBlockBytes = 18 := by rfl

/-- Standard IQ4_NL 16-entry nonlinear codebook (ggml `kvalues_iq4nl`). -/
def iq4nlCodebook : List Int :=
  [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

theorem iq4nl_codebook_len : iq4nlCodebook.length = 16 := by decide

theorem iq4nl_codebook_bounds : ∀ w ∈ iq4nlCodebook, -127 ≤ w ∧ w ≤ 113 := by
  decide

/-- Any weight in `[-127, 113]` satisfies `|w| ≤ 127` (`w.natAbs ≤ 127`). -/
theorem iq4nl_weight_abs_le_127 (w : Int) (hw : -127 ≤ w ∧ w ≤ 113) :
    w.natAbs ≤ 127 := by
  omega

theorem iq4nl_codebook_abs_le_127 : ∀ w ∈ iq4nlCodebook, w.natAbs ≤ 127 := by
  decide

/-- Single product bound for `|w| ≤ 127` and `|x| ≤ 127`. -/
theorem mul_natAbs_le_16129 (w x : Int) (hw : w.natAbs ≤ 127) (hx : x.natAbs ≤ 127) :
    (w * x).natAbs ≤ 127 * 127 := by
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul hw hx

/-- Inductive integer dot product of two lists. -/
def dotInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | w :: ws, x :: xs => w * x + dotInt ws xs

/-- General absolute-value bound for a bounded-element integer dot product. -/
theorem dotInt_natAbs_le :
    ∀ (ws xs : List Int),
      (∀ w ∈ ws, w.natAbs ≤ 127) →
      (∀ x ∈ xs, x.natAbs ≤ 127) →
      (dotInt ws xs).natAbs ≤ ws.length * (127 * 127)
  | [], _, _, _ => by simp [dotInt]
  | _ :: ws, [], _, _ => by simp [dotInt]
  | w :: ws, x :: xs, hw, hx => by
    have h_head : (w * x).natAbs ≤ 127 * 127 :=
      mul_natAbs_le_16129 w x (hw w (by simp)) (hx x (by simp))
    have h_tail : (dotInt ws xs).natAbs ≤ ws.length * (127 * 127) :=
      dotInt_natAbs_le ws xs
        (fun w' hw' => hw w' (by simp [hw']))
        (fun x' hx' => hx x' (by simp [hx']))
    calc
      (dotInt (w :: ws) (x :: xs)).natAbs
          = (w * x + dotInt ws xs).natAbs := rfl
      _ ≤ (w * x).natAbs + (dotInt ws xs).natAbs := Int.natAbs_add_le _ _
      _ ≤ 127 * 127 + ws.length * (127 * 127) := Nat.add_le_add h_head h_tail
      _ = (ws.length + 1) * (127 * 127) := by
          rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]

theorem iq4nl_block_dot_bound_value : 32 * 127 * 127 = 516128 := by decide

theorem iq4nl_block_dot_lt_int32_max : (516128 : Int) < int32Max := by
  decide

theorem iq4nl_int32_max_eq : int32Max = (2 : Int) ^ 31 - 1 := by
  decide

/-- 32-element IQ4_NL block dot product is bounded by `516128 < 2^31 - 1`. -/
theorem iq4nl_block_dot_no_overflow
    (ws xs : List Int)
    (hlen : ws.length = 32)
    (hw : ∀ w ∈ ws, -127 ≤ w ∧ w ≤ 113)
    (hx : ∀ x ∈ xs, x.natAbs ≤ 127) :
    (dotInt ws xs).natAbs ≤ 516128 ∧
    int32Min ≤ dotInt ws xs ∧
    dotInt ws xs ≤ int32Max := by
  have hw_abs : ∀ w ∈ ws, w.natAbs ≤ 127 :=
    fun w hw' => iq4nl_weight_abs_le_127 w (hw w hw')
  have h_le : (dotInt ws xs).natAbs ≤ 32 * (127 * 127) := by
    simpa [hlen] using dotInt_natAbs_le ws xs hw_abs hx
  have h_abs : (dotInt ws xs).natAbs ≤ 516128 := by
    omega
  refine ⟨h_abs, ?_, ?_⟩
  · unfold int32Min; omega
  · unfold int32Max; omega

theorem dim_6656_mod_32 : 6656 % 32 = 0 := by decide
theorem dim_6656_blocks_32 : 6656 / 32 = 208 := by decide
theorem dim_19968_mod_32 : 19968 % 32 = 0 := by decide
theorem dim_19968_blocks_32 : 19968 / 32 = 624 := by decide

/-! ## 2. 4-Row Q4_K GEMV Register Budget -/

/-- ZMM registers allocated to FP32 accumulators (4 rows × 1 ZMM/row). -/
def zmmAccumulators : Nat := 4 * 1

/-- ZMM registers allocated to shared quantized activation `x_q8_1`. -/
def zmmSharedX : Nat := 2

/-- ZMM registers reserved as scratch space for unpacking/FMA. -/
def zmmScratch : Nat := 6

/-- Total ZMM registers live in the 4-row Q4_K GEMV kernel. -/
def zmmTotal : Nat := zmmAccumulators + zmmSharedX + zmmScratch

/-- Total architectural ZMM registers on AVX-512. -/
def avx512ZmmCount : Nat := 32

theorem zmm_accumulators_eq : zmmAccumulators = 4 := by rfl
theorem zmm_total_eq : zmmTotal = 12 := by rfl
theorem zmm_no_register_spill : zmmTotal ≤ avx512ZmmCount := by decide

theorem dim_6656_mod_256 : 6656 % 256 = 0 := by decide
theorem dim_6656_superblocks_256 : 6656 / 256 = 26 := by decide
theorem dim_19968_mod_256 : 19968 % 256 = 0 := by decide
theorem dim_19968_superblocks_256 : 19968 / 256 = 78 := by decide

/-! ## 3. Min-P Filter Cardinality Bound -/

/-- Filtered logits list using integer/order comparison `(· ≥ t)` as a decidable predicate. -/
def minPFilter (t : Int) (logits : List Int) : List Int :=
  logits.filter (fun x => decide (x ≥ t))

/-- General cardinality bound: filtering never increases list length. -/
theorem filter_length_le {α : Type} (p : α → Bool) :
    ∀ (xs : List α), (xs.filter p).length ≤ xs.length
  | [] => by simp
  | x :: xs => by
    by_cases h : p x = true
    · simp only [List.filter_cons, h, ite_true, List.length_cons]
      exact Nat.succ_le_succ (filter_length_le p xs)
    · simp only [List.filter_cons, h]
      exact Nat.le_trans (filter_length_le p xs) (Nat.le_succ _)

/-- Min-P filter cardinality bound for any `logits` and threshold `t`. -/
theorem minPFilter_length_le (logits : List Int) (t : Int) :
    (minPFilter t logits).length ≤ logits.length :=
  filter_length_le (fun x => decide (x ≥ t)) logits

/-- Maximum element of a nonempty `List Int`. -/
def listMax : (xs : List Int) → xs ≠ [] → Int
  | [x], _ => x
  | x :: y :: rest, _ => max x (listMax (y :: rest) (by simp))

/-- `listMax` is an element of the list. -/
theorem listMax_mem : ∀ (xs : List Int) (h : xs ≠ []), listMax xs h ∈ xs
  | [], h => absurd rfl h
  | [x], _ => by simp [listMax]
  | x :: y :: rest, _ => by
    simp only [listMax]
    by_cases hxy : x ≤ listMax (y :: rest) (by simp)
    · have : max x (listMax (y :: rest) (by simp)) = listMax (y :: rest) (by simp) :=
        Int.max_eq_right hxy
      rw [this]
      exact List.mem_cons_of_mem x (listMax_mem (y :: rest) (by simp))
    · have hge : listMax (y :: rest) (by simp) ≤ x := Int.le_of_not_le hxy
      have : max x (listMax (y :: rest) (by simp)) = x := Int.max_eq_left hge
      rw [this]
      exact List.mem_cons_self

/-- If any element satisfies `p`, then `xs.filter p` has length at least `1`. -/
theorem filter_length_pos_of_mem {α : Type} (p : α → Bool) {xs : List α} {a : α}
    (ha : a ∈ xs) (hp : p a = true) : 1 ≤ (xs.filter p).length := by
  have hmem : a ∈ xs.filter p := List.mem_filter.mpr ⟨ha, hp⟩
  exact List.length_pos_of_mem hmem

/-- If `logits` is nonempty and `t ≤ max(logits)`, the Min-P filtered list is nonempty. -/
theorem minPFilter_nonempty_of_le_max
    (logits : List Int) (hne : logits ≠ []) (t : Int)
    (ht : t ≤ listMax logits hne) :
    1 ≤ (minPFilter t logits).length := by
  have hmem : listMax logits hne ∈ logits := listMax_mem logits hne
  have hpred : decide (listMax logits hne ≥ t) = true := decide_eq_true ht
  exact filter_length_pos_of_mem (fun x => decide (x ≥ t)) hmem hpred

/-! ## 4. Vocab 202,048 AVX-512 Tiling -/

/-- Tokenizer vocabulary size. -/
def vocabSize : Nat := 202048

/-- FP32 lanes per AVX-512 ZMM register (512 / 32 = 16). -/
def fp32PerZmm : Nat := 16

/-- FP32 lanes processed per 4-ZMM unrolled loop iteration (4 × 16 = 64). -/
def fp32PerUnroll4 : Nat := 4 * fp32PerZmm

theorem vocab_mod_16 : vocabSize % fp32PerZmm = 0 := by decide
theorem vocab_zmm_vectors : vocabSize / fp32PerZmm = 12628 := by decide
theorem vocab_mod_64 : vocabSize % fp32PerUnroll4 = 0 := by decide
theorem vocab_unroll4_iters : vocabSize / fp32PerUnroll4 = 3157 := by decide

/-! ## Axiom Audit -/

#print axioms iq4nl_block_bytes_value
#print axioms iq4nl_codebook_abs_le_127
#print axioms iq4nl_block_dot_no_overflow
#print axioms zmm_no_register_spill
#print axioms minPFilter_length_le
#print axioms minPFilter_nonempty_of_le_max
#print axioms vocab_mod_16
#print axioms vocab_unroll4_iters

end Glimmer.Phase17.QuantAndGemv

/-
  GlimmerPhase8RooflineAndTree.lean

  Pure Lean 4.37.1 machine-verified proof module (no Mathlib, zero `sorry`,
  zero custom `axiom`, zero warnings) covering:
    1. M=16 Tree-Speculative Attention Mask: Causal & Sibling-Disjointness
       (grounded in `glimmer_mtp_tree_spec.hpp`)
    2. Split-K=8 Exact Block Partition for K = 6656, NB = 26, SPLIT_K = 8
       (grounded in `glimmer_splitk_gemv_autotuner.hpp`)
    3. FFN Block-Sparsity Bandwidth Monotonicity for FFN_NB = 78 super-blocks
       (19968 / 256 = 78, Q4_K / quantized super-block GDDR6 reads)
-/

namespace GlimmerPhase8

/-! ## 1. M=16 Tree-Speculative Attention Mask: Causal & Sibling-Disjointness -/

/-- Valid speculative token tree with `N ≤ 16` nodes matching RDNA3 WMMA M=16
    and `uint16_t` ancestor bitmask in `glimmer_mtp_tree_spec.hpp`. -/
structure ValidSpecTree (N : Nat) where
  hN_pos : 0 < N
  hN_le : N ≤ 16
  parent : Fin N → Fin N
  root_self : parent ⟨0, hN_pos⟩ = ⟨0, hN_pos⟩
  parent_lt : ∀ i : Fin N, 0 < i.val → (parent i).val < i.val

/-- Tree depth computed by well-founded recursion on node index. -/
def depth {N : Nat} (t : ValidSpecTree N) (i : Fin N) : Nat :=
  if h : i.val = 0 then 0
  else 1 + depth t (t.parent i)
termination_by i.val
decreasing_by
  exact t.parent_lt i (Nat.pos_of_ne_zero h)

theorem depth_root {N : Nat} (t : ValidSpecTree N) :
    depth t ⟨0, t.hN_pos⟩ = 0 := by
  unfold depth
  simp

theorem depth_eq_succ_parent {N : Nat} (t : ValidSpecTree N) (i : Fin N) (hi : 0 < i.val) :
    depth t i = 1 + depth t (t.parent i) := by
  have hne : i.val ≠ 0 := Nat.ne_of_gt hi
  rw [depth]
  simp [hne]

theorem depth_parent_lt {N : Nat} (t : ValidSpecTree N) (i : Fin N) (hi : 0 < i.val) :
    depth t (t.parent i) < depth t i := by
  rw [depth_eq_succ_parent t i hi]
  omega

theorem depth_parent_le {N : Nat} (t : ValidSpecTree N) (i : Fin N) :
    depth t (t.parent i) ≤ depth t i := by
  by_cases hi : i.val = 0
  · have hEq : i = ⟨0, t.hN_pos⟩ := Fin.ext hi
    rw [hEq, t.root_self]
    exact Nat.le_refl _
  · exact Nat.le_of_lt (depth_parent_lt t i (Nat.pos_of_ne_zero hi))

theorem parent_val_le {N : Nat} (t : ValidSpecTree N) (i : Fin N) :
    (t.parent i).val ≤ i.val := by
  by_cases hi : i.val = 0
  · have hEq : i = ⟨0, t.hN_pos⟩ := Fin.ext hi
    rw [hEq, t.root_self]
    exact Nat.le_refl _
  · exact Nat.le_of_lt (t.parent_lt i (Nat.pos_of_ne_zero hi))

/-- Inductive ancestor relation matching the `row_mask` traversal in
    `build_tree_attention_mask`: `j` is an ancestor of `i` iff `j = i` or
    `j` is an ancestor of `parent i`. -/
inductive isAncestor {N : Nat} (t : ValidSpecTree N) (j : Fin N) : Fin N → Prop where
  | refl : isAncestor t j j
  | step {i : Fin N} : isAncestor t j (t.parent i) → isAncestor t j i

/-- (a) Reflexivity: every node may attend to itself. -/
theorem isAncestor_refl {N : Nat} (t : ValidSpecTree N) (i : Fin N) :
    isAncestor t i i :=
  isAncestor.refl

/-- (b) Lower-triangularity (causal safety): a query node `i` may only attend
    to key nodes `j` with `j.val ≤ i.val`. -/
theorem isAncestor_causal {N : Nat} (t : ValidSpecTree N) {j i : Fin N}
    (h : isAncestor t j i) : j.val ≤ i.val := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step k _ ih => exact Nat.le_trans ih (parent_val_le t k)

/-- (c) Transitivity: the ancestor mask relation is transitively closed. -/
theorem isAncestor_trans {N : Nat} (t : ValidSpecTree N) {k j i : Fin N}
    (hkj : isAncestor t k j) (hji : isAncestor t j i) : isAncestor t k i := by
  induction hji with
  | refl => exact hkj
  | step _ ih => exact isAncestor.step ih

/-- Depth monotonicity along ancestor chains. -/
theorem isAncestor_depth_le {N : Nat} (t : ValidSpecTree N) {j i : Fin N}
    (h : isAncestor t j i) : depth t j ≤ depth t i := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step k _ ih => exact Nat.le_trans ih (depth_parent_le t k)

/-- Two nodes at the same depth with an ancestor relation must be identical. -/
theorem isAncestor_eq_of_depth_eq {N : Nat} (t : ValidSpecTree N) {j i : Fin N}
    (h : isAncestor t j i) (hd : depth t j = depth t i) : j = i := by
  induction h with
  | refl => rfl
  | @step k hanc ih =>
    by_cases hk : k.val = 0
    · have hk0 : k = ⟨0, t.hN_pos⟩ := Fin.ext hk
      have hp : t.parent k = k := by
        rw [hk0, t.root_self]
      rw [hp] at hanc ih
      exact ih hd
    · have hlt : depth t (t.parent k) < depth t k :=
        depth_parent_lt t k (Nat.pos_of_ne_zero hk)
      have hle : depth t j ≤ depth t (t.parent k) :=
        isAncestor_depth_le t hanc
      omega

/-- (d) Sibling-disjointness: distinct nodes at the same tree depth never
    leak attention to each other in either direction. -/
theorem sibling_disjoint {N : Nat} (t : ValidSpecTree N) {i j : Fin N}
    (hd : depth t i = depth t j) (hne : i ≠ j) :
    ¬ isAncestor t j i ∧ ¬ isAncestor t i j := by
  constructor
  · intro hji
    exact hne (isAncestor_eq_of_depth_eq t hji hd.symm).symm
  · intro hij
    exact hne (isAncestor_eq_of_depth_eq t hij hd)


/-! ## 2. Split-K=8 Exact Block Partition (`K = 6656`, `NB = 26`, `SPLIT_K = 8`) -/

def K : Nat := 6656
def QK : Nat := 256
def NB : Nat := K / QK
def SPLIT_K : Nat := 8
def chunk : Nat := (NB + SPLIT_K - 1) / SPLIT_K

theorem nb_eq : NB = 26 := rfl
theorem k_exact : NB * QK = K := rfl
theorem chunk_eq : chunk = 4 := rfl

/-- Super-block `b` is assigned to Split-K slice `s` under chunk size `chunk = 4`. -/
def inSplit (s b : Nat) : Prop :=
  s * chunk ≤ b ∧ b < (s + 1) * chunk ∧ b < NB

/-- Zero overlap: no super-block `b` belongs to two distinct Split-K slices. -/
theorem splitk_zero_overlap {s₁ s₂ b : Nat}
    (h1 : inSplit s₁ b) (h2 : inSplit s₂ b) : s₁ = s₂ := by
  rcases h1 with ⟨h1l, h1u, _⟩
  rcases h2 with ⟨h2l, h2u, _⟩
  simp only [chunk_eq] at h1l h1u h2l h2u
  omega

/-- Zero missed blocks: every super-block `b < 26` belongs to some slice `s < 8`. -/
theorem splitk_zero_missed (b : Nat) (hb : b < NB) :
    ∃ s : Nat, s < SPLIT_K ∧ inSplit s b := by
  refine ⟨b / chunk, ?_, ?_⟩
  · simp only [SPLIT_K, chunk_eq, nb_eq] at hb ⊢
    omega
  · refine ⟨?_, ?_, hb⟩
    · simp only [chunk_eq]
      omega
    · simp only [chunk_eq]
      omega

/-- Exact partition: every super-block `b < 26` is covered by a unique split `s < 8`
    with zero overlap and zero missed blocks. -/
theorem splitk_exact_partition (b : Nat) (hb : b < NB) :
    ∃ s : Nat, s < SPLIT_K ∧ inSplit s b ∧ (∀ s' : Nat, inSplit s' b → s' = s) := by
  obtain ⟨s, hs_lt, hs_in⟩ := splitk_zero_missed b hb
  exact ⟨s, hs_lt, hs_in, fun _ hs' => splitk_zero_overlap hs' hs_in⟩


/-! ## 3. FFN Block-Sparsity Bandwidth Monotonicity -/

def FFN_INTERMEDIATE : Nat := 19968
def FFN_NB : Nat := FFN_INTERMEDIATE / QK

theorem ffn_nb_eq : FFN_NB = 78 := rfl
theorem ffn_intermediate_exact : FFN_NB * QK = FFN_INTERMEDIATE := rfl

def fullWeightBytes (block_bytes : Nat) : Nat := FFN_NB * block_bytes
def sparseWeightBytes (s block_bytes : Nat) : Nat := (FFN_NB - s) * block_bytes

/-- Exact byte decomposition: full bytes = sparse bytes + skipped bytes. -/
theorem ffn_bandwidth_decomp (s block_bytes : Nat) (hs : s ≤ FFN_NB) :
    fullWeightBytes block_bytes = sparseWeightBytes s block_bytes + s * block_bytes := by
  unfold fullWeightBytes sparseWeightBytes
  rw [← Nat.add_mul, Nat.sub_add_cancel hs]

/-- Monotonicity: skipping `s ≤ 78` blocks never increases GDDR6 weight bytes read. -/
theorem ffn_bandwidth_le (s block_bytes : Nat) (hs : s ≤ FFN_NB) :
    sparseWeightBytes s block_bytes ≤ fullWeightBytes block_bytes := by
  rw [ffn_bandwidth_decomp s block_bytes hs]
  exact Nat.le_add_right _ _

/-- Strict monotonicity: skipping any `s > 0` blocks with `block_bytes > 0`
    strictly reduces GDDR6 weight bytes read. -/
theorem ffn_bandwidth_lt (s block_bytes : Nat)
    (hs : s ≤ FFN_NB) (hs_pos : 0 < s) (hb_pos : 0 < block_bytes) :
    sparseWeightBytes s block_bytes < fullWeightBytes block_bytes := by
  rw [ffn_bandwidth_decomp s block_bytes hs]
  have hsave_pos : 0 < s * block_bytes := Nat.mul_pos hs_pos hb_pos
  omega

end GlimmerPhase8

/-! ## Axiom Footprint Verification (standard Lean 4 axioms only, zero `sorryAx`) -/
#print axioms GlimmerPhase8.isAncestor_refl
#print axioms GlimmerPhase8.isAncestor_causal
#print axioms GlimmerPhase8.isAncestor_trans
#print axioms GlimmerPhase8.sibling_disjoint
#print axioms GlimmerPhase8.splitk_zero_overlap
#print axioms GlimmerPhase8.splitk_zero_missed
#print axioms GlimmerPhase8.splitk_exact_partition
#print axioms GlimmerPhase8.ffn_bandwidth_le
#print axioms GlimmerPhase8.ffn_bandwidth_lt

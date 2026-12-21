-- Track 7: RDNA3 Wave32 Fused QK-Norm + RoPE + Hadamard-128 + k5v4/k8v4 KV-Quant
-- Pure Lean 4 core (zero Mathlib, zero sorry, zero extra axioms).

-- Constants matching engine/src/kernels/hip/gfx1101_fused_qknorm_rope_kvquant.cuh
def kHeadDim : Nat := 128
def kSinkTokens : Nat := 16
def kMaxLdsBytes : Nat := 4096
def kKernelLdsBytes : Nat := 0
def kScratchBytes : Nat := 0

def k5v4KRowBytes (hd : Nat) : Nat := hd / 2 + hd / 8 + 8
def k5v4VRowBytes (hd : Nat) : Nat := hd / 2 + 8
def k8v4KRowBytes (hd : Nat) : Nat := hd + (hd / 64) * 2
def k8v4VRowBytes (hd : Nat) : Nat := hd / 2 + (hd / 32) * 2
def sinkBf16RowBytes (hd : Nat) : Nat := hd * 2

def isSinkPos (pos : Nat) : Bool := pos < kSinkTokens

def kvRowIndex (layer head pos nKvHeads stridePos : Nat) : Nat :=
  (layer * nKvHeads + head) * stridePos + pos

def kvByteOffset (layer head pos nKvHeads stridePos rowBytes : Nat) : Nat :=
  kvRowIndex layer head pos nKvHeads stridePos * rowBytes

-- Symmetric integer clamp in Lean 4 core
def clampInt (x lo hi : Int) : Int :=
  if x < lo then lo else if x > hi then hi else x

def k5Quant (x : Int) : Int := clampInt x (-15) 15
def v4Quant (x : Int) : Int := clampInt x (-7) 7

-- 1. Sink-16 routing partition: completeness & disjointness (pos < 16 vs pos >= 16)
theorem sink16_routing_partition (pos : Nat) :
    (isSinkPos pos = true ↔ pos < 16) ∧
    (isSinkPos pos = false ↔ 16 ≤ pos) ∧
    ¬ (pos < 16 ∧ 16 ≤ pos) := by
  unfold isSinkPos kSinkTokens
  refine ⟨by simp, by simp, ?_⟩
  omega

-- 2. Row index injectivity across (layer, head, pos)
theorem kv_row_index_injective
    (l1 h1 p1 l2 h2 p2 nKvHeads stridePos : Nat)
    (hh1 : h1 < nKvHeads) (hp1 : p1 < stridePos)
    (hh2 : h2 < nKvHeads) (hp2 : p2 < stridePos)
    (heq : kvRowIndex l1 h1 p1 nKvHeads stridePos = kvRowIndex l2 h2 p2 nKvHeads stridePos) :
    l1 = l2 ∧ h1 = h2 ∧ p1 = p2 := by
  unfold kvRowIndex at heq
  have hp : p1 = p2 := by
    have h1m := Nat.mul_add_mod (l1 * nKvHeads + h1) stridePos p1
    have h2m := Nat.mul_add_mod (l2 * nKvHeads + h2) stridePos p2
    have hmod : ((l1 * nKvHeads + h1) * stridePos + p1) % stridePos =
                ((l2 * nKvHeads + h2) * stridePos + p2) % stridePos := congrArg (· % stridePos) heq
    rw [Nat.add_comm ((l1 * nKvHeads + h1) * stridePos) p1,
        Nat.add_comm ((l2 * nKvHeads + h2) * stridePos) p2,
        Nat.add_mul_mod_self_right, Nat.add_mul_mod_self_right,
        Nat.mod_eq_of_lt hp1, Nat.mod_eq_of_lt hp2] at hmod
    exact hmod
  have hlh : l1 * nKvHeads + h1 = l2 * nKvHeads + h2 := by
    have hdiv : ((l1 * nKvHeads + h1) * stridePos + p1) / stridePos =
                ((l2 * nKvHeads + h2) * stridePos + p2) / stridePos := congrArg (· / stridePos) heq
    rw [Nat.add_comm ((l1 * nKvHeads + h1) * stridePos) p1,
        Nat.add_comm ((l2 * nKvHeads + h2) * stridePos) p2,
        Nat.add_mul_div_right _ _ (by omega : 0 < stridePos),
        Nat.add_mul_div_right _ _ (by omega : 0 < stridePos),
        Nat.div_eq_of_lt hp1, Nat.div_eq_of_lt hp2,
        Nat.zero_add, Nat.zero_add] at hdiv
    exact hdiv
  have hh : h1 = h2 := by
    have hmod : (l1 * nKvHeads + h1) % nKvHeads = (l2 * nKvHeads + h2) % nKvHeads :=
      congrArg (· % nKvHeads) hlh
    rw [Nat.add_comm (l1 * nKvHeads) h1,
        Nat.add_comm (l2 * nKvHeads) h2,
        Nat.add_mul_mod_self_right, Nat.add_mul_mod_self_right,
        Nat.mod_eq_of_lt hh1, Nat.mod_eq_of_lt hh2] at hmod
    exact hmod
  have hl : l1 = l2 := by
    have hdiv : (l1 * nKvHeads + h1) / nKvHeads = (l2 * nKvHeads + h2) / nKvHeads :=
      congrArg (· / nKvHeads) hlh
    rw [Nat.add_comm (l1 * nKvHeads) h1,
        Nat.add_comm (l2 * nKvHeads) h2,
        Nat.add_mul_div_right _ _ (by omega : 0 < nKvHeads),
        Nat.add_mul_div_right _ _ (by omega : 0 < nKvHeads),
        Nat.div_eq_of_lt hh1, Nat.div_eq_of_lt hh2,
        Nat.zero_add, Nat.zero_add] at hdiv
    exact hdiv
  exact ⟨hl, hh, hp⟩

-- 3. KV byte offset non-overlap: distinct (layer, head, pos) map to disjoint [off, off + rowBytes)
theorem kv_byte_ranges_disjoint
    (l1 h1 p1 l2 h2 p2 nKvHeads stridePos rowBytes : Nat)
    (hh1 : h1 < nKvHeads) (hp1 : p1 < stridePos)
    (hh2 : h2 < nKvHeads) (hp2 : p2 < stridePos)
    (hneq : ¬ (l1 = l2 ∧ h1 = h2 ∧ p1 = p2)) :
    kvByteOffset l1 h1 p1 nKvHeads stridePos rowBytes + rowBytes ≤
      kvByteOffset l2 h2 p2 nKvHeads stridePos rowBytes ∨
    kvByteOffset l2 h2 p2 nKvHeads stridePos rowBytes + rowBytes ≤
      kvByteOffset l1 h1 p1 nKvHeads stridePos rowBytes := by
  unfold kvByteOffset
  let r1 := kvRowIndex l1 h1 p1 nKvHeads stridePos
  let r2 := kvRowIndex l2 h2 p2 nKvHeads stridePos
  have hne : r1 ≠ r2 := fun heq => hneq (kv_row_index_injective l1 h1 p1 l2 h2 p2 nKvHeads stridePos hh1 hp1 hh2 hp2 heq)
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · left
    have h1 : (r1 + 1) * rowBytes ≤ r2 * rowBytes := Nat.mul_le_mul_right rowBytes hlt
    rw [Nat.add_mul, Nat.one_mul] at h1
    exact h1
  · right
    have h1 : (r2 + 1) * rowBytes ≤ r1 * rowBytes := Nat.mul_le_mul_right rowBytes hgt
    rw [Nat.add_mul, Nat.one_mul] at h1
    exact h1

-- 4. k5v4 5-bit / 4-bit symmetric quantization range bounds ([-15, 15] / [-7, 7])
theorem k5_quant_bounds (x : Int) :
    -15 ≤ k5Quant x ∧ k5Quant x ≤ 15 := by
  unfold k5Quant clampInt
  split <;> rename_i h1
  · omega
  · split <;> rename_i h2 <;> omega

theorem v4_quant_bounds (x : Int) :
    -7 ≤ v4Quant x ∧ v4Quant x ≤ 7 := by
  unfold v4Quant clampInt
  split <;> rename_i h1
  · omega
  · split <;> rename_i h2 <;> omega

-- 5. Unsigned bias encoding fits cleanly in 5 bits (K) and 4 bits (V)
theorem k5_biased_fits_5bit (x : Int) :
    0 ≤ k5Quant x + 15 ∧ k5Quant x + 15 ≤ 30 ∧ k5Quant x + 15 < 32 := by
  have ⟨hlo, hhi⟩ := k5_quant_bounds x
  omega

theorem v4_biased_fits_4bit (x : Int) :
    0 ≤ v4Quant x + 7 ∧ v4Quant x + 7 ≤ 14 ∧ v4Quant x + 7 < 16 := by
  have ⟨hlo, hhi⟩ := v4_quant_bounds x
  omega

-- 6. Architectural & alignment invariants at HD=128
theorem track7_hd128_invariants :
    kKernelLdsBytes ≤ kMaxLdsBytes ∧
    kScratchBytes = 0 ∧
    k5v4KRowBytes kHeadDim = 88 ∧
    k5v4VRowBytes kHeadDim = 72 ∧
    k5v4KRowBytes kHeadDim % 8 = 0 ∧
    k5v4VRowBytes kHeadDim % 8 = 0 ∧
    sinkBf16RowBytes kHeadDim = 256 ∧
    k8v4KRowBytes kHeadDim = 132 ∧
    k8v4VRowBytes kHeadDim = 72 := by
  decide

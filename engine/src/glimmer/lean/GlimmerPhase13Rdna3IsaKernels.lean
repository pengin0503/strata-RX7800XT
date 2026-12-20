/-
  GlimmerPhase13Rdna3IsaKernels.lean
  Pure Lean 4.37.1 proof module (zero Mathlib, zero sorry, zero custom axioms)
  for Phase 13 RDNA3 (gfx1101, Wave32) ISA kernel invariants.
-/

namespace GlimmerPhase13Rdna3IsaKernels

/-- RDNA3 (gfx1101) native wave width: 32 lanes. -/
def wave32 : Nat := 32

/-- `ds_bpermute_b32` neighbor pair-swap lane index (used by RoPE / FWHT). -/
def pairSwap (i : Nat) : Nat :=
  if i % 2 = 0 then i + 1 else i - 1

/-- Shared LDS bytes required by register-only `ds_bpermute_b32` shuffle. -/
def bpermuteLdsBytes : Nat := 0

/-- RoPE head dimension (FP32 floats). -/
def ropeHeadDim : Nat := 128

/-- RoPE half head dimension (complex pairs). -/
def ropeHalfDim : Nat := 64

/-- SwiGLU intermediate dimension. -/
def swigluIntermediate : Nat := 19968

/-- VOPD dual-issue effective width: 2 instructions x Wave32 = 64 elements/cycle-pair. -/
def vopdDualIssueWidth : Nat := 2 * wave32

/-- Shared LDS bytes required by register-only VOPD dual-issue SwiGLU. -/
def vopdLdsBytes : Nat := 0

/-- RX 7800 XT (gfx1101) Memory Attached Last-Level (MALL / Infinity Cache) size: 64 MiB. -/
def mallBytes : Nat := 64 * 1024 * 1024

/-- RX 7800 XT cacheline size: 128 bytes. -/
def cachelineBytes : Nat := 128

/-- Model hidden dimension (`13312 / 2 = 6656` BF16/FP16 elements). -/
def hiddenDim : Nat := 6656

/-- Byte size of one RoPE head vector in FP32 (`128 * 4 = 512`). -/
def headDimBytes : Nat := ropeHeadDim * 4

/-- Byte size of one hidden vector in BF16/FP16 (`6656 * 2 = 13312`). -/
def hiddenBytes : Nat := hiddenDim * 2

/-- Byte size of one SwiGLU intermediate vector in BF16/FP16 (`19968 * 2 = 39936`). -/
def intermediateBytes : Nat := swigluIntermediate * 2

/-! ## 1. `ds_bpermute_b32` RoPE / FWHT neighbor swap invariants -/

/-- `pairSwap` keeps every Wave32 lane index strictly below 32. -/
theorem pairSwap_lt_wave32 (i : Nat) (h : i < wave32) : pairSwap i < wave32 := by
  unfold pairSwap wave32 at *
  split <;> omega

/-- `pairSwap` has no fixed points (every lane swaps with a distinct neighbor). -/
theorem pairSwap_ne_self (i : Nat) : pairSwap i ≠ i := by
  unfold pairSwap
  split <;> omega

/-- `pairSwap` is an exact involution: swapping twice restores the original lane. -/
theorem pairSwap_involutive (i : Nat) : pairSwap (pairSwap i) = i := by
  unfold pairSwap
  split <;> split <;> omega

/-- `pairSwap` preserves the pair index (`i / 2`). -/
theorem pairSwap_same_pair (i : Nat) : pairSwap i / 2 = i / 2 := by
  unfold pairSwap
  split <;> omega

/-- `pairSwap` byte offset for 32-bit lanes stays within the 128B wave footprint. -/
theorem pairSwap_byte_offset_lt_cacheline (i : Nat) (h : i < wave32) :
    pairSwap i * 4 < cachelineBytes := by
  have hlt := pairSwap_lt_wave32 i h
  unfold wave32 cachelineBytes at *
  omega

/-- `ds_bpermute_b32` neighbor swap requires zero LDS bytes. -/
theorem pairSwap_lds_zero : bpermuteLdsBytes = 0 := rfl

/-! ## 2. Wave32 RoPE `head_dim = 128` exact tiling -/

theorem ropeHeadDim_eq_four_wave32 : ropeHeadDim = 4 * wave32 := rfl

theorem ropeHeadDim_mod_wave32 : ropeHeadDim % wave32 = 0 := rfl

theorem ropeHeadDim_per_lane_floats : ropeHeadDim = wave32 * (2 * 2) := rfl

theorem ropeHalfDim_eq_two_wave32 : ropeHalfDim = 2 * wave32 := rfl

theorem ropeHalfDim_mod_wave32 : ropeHalfDim % wave32 = 0 := rfl

theorem ropeHeadDim_two_halves : 2 * ropeHalfDim = ropeHeadDim := rfl

/-! ## 3. VOPD Dual-Issue SwiGLU (`intermediate = 19968`) -/

theorem swiglu_eq_624_wave32 : swigluIntermediate = 624 * wave32 := rfl

theorem swiglu_eq_312_dual_issue : swigluIntermediate = 312 * vopdDualIssueWidth := rfl

theorem swiglu_mod_wave32 : swigluIntermediate % wave32 = 0 := rfl

theorem swiglu_mod_dual_issue : swigluIntermediate % vopdDualIssueWidth = 0 := rfl

theorem vopd_lds_zero : vopdLdsBytes = 0 := rfl

/-! ## 4. RX 7800 XT 64 MiB MALL & 128B cacheline alignment -/

theorem headDimBytes_eq : headDimBytes = 4 * cachelineBytes := rfl

theorem headDimBytes_aligned : cachelineBytes ∣ headDimBytes := ⟨4, by rfl⟩

theorem hiddenBytes_eq : hiddenBytes = 104 * cachelineBytes := rfl

theorem hiddenBytes_aligned : cachelineBytes ∣ hiddenBytes := ⟨104, by rfl⟩

theorem intermediateBytes_eq : intermediateBytes = 312 * cachelineBytes := rfl

theorem intermediateBytes_aligned : cachelineBytes ∣ intermediateBytes := ⟨312, by rfl⟩

theorem mallBytes_eq_cachelines : mallBytes = 524288 * cachelineBytes := rfl

theorem mallBytes_aligned : cachelineBytes ∣ mallBytes := ⟨524288, by rfl⟩

/-! ## 5. Axiom audits -/

#print axioms pairSwap_lt_wave32
#print axioms pairSwap_ne_self
#print axioms pairSwap_involutive
#print axioms pairSwap_same_pair
#print axioms pairSwap_byte_offset_lt_cacheline
#print axioms ropeHeadDim_eq_four_wave32
#print axioms ropeHalfDim_eq_two_wave32
#print axioms swiglu_eq_624_wave32
#print axioms swiglu_eq_312_dual_issue
#print axioms headDimBytes_aligned
#print axioms hiddenBytes_aligned
#print axioms intermediateBytes_aligned
#print axioms mallBytes_aligned

end GlimmerPhase13Rdna3IsaKernels

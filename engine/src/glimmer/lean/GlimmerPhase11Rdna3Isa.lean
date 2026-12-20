/-
  GlimmerPhase11Rdna3Isa.lean
  Pure Lean 4.37.1 proof module for RDNA3 (gfx1101, RX 7800 XT, Wave32) ISA invariants.
  Zero Mathlib, zero sorry, zero custom axioms, zero warnings.
-/

namespace GlimmerPhase11Rdna3Isa

/-! ## Section 1: Wave32 `ds_swizzle_b32` 5-stage butterfly reduction -/

def waveSize : Nat := 32
def butterflyStages : Nat := 5

/-- Five butterfly stages cover the full Wave32 width: 2^5 = 32 = waveSize. -/
theorem wave32_butterfly_stages : 2 ^ butterflyStages = waveSize := by
  decide

/-- The valid XOR masks for a 5-stage Wave32 butterfly reduction. -/
def isButterflyMask (mask : Nat) : Prop :=
  mask = 16 ∨ mask = 8 ∨ mask = 4 ∨ mask = 2 ∨ mask = 1

/-- Every butterfly mask is strictly non-zero. -/
theorem butterfly_mask_nonzero (mask : Nat) (h : isButterflyMask mask) : mask ≠ 0 := by
  rcases h with rfl | rfl | rfl | rfl | rfl <;> decide

/-- Every butterfly mask divides the Wave32 size (32). -/
theorem butterfly_mask_dvd_wave32 (mask : Nat) (h : isButterflyMask mask) :
    mask ∣ waveSize := by
  rcases h with rfl | rfl | rfl | rfl | rfl
  · exact ⟨2, by decide⟩
  · exact ⟨4, by decide⟩
  · exact ⟨8, by decide⟩
  · exact ⟨16, by decide⟩
  · exact ⟨32, by decide⟩

/-- Range closure: XORing any lane `i < 32` with a butterfly mask stays within `[0, 32)`. -/
theorem butterfly_xor_lt_32 (mask i : Nat) (hm : isButterflyMask mask) (hi : i < 32) :
    i ^^^ mask < 32 := by
  have hm_lt : mask < 2 ^ 5 := by
    rcases hm with rfl | rfl | rfl | rfl | rfl <;> decide
  exact Nat.xor_lt_two_pow (n := 5) hi hm_lt

/-- Involution: applying the same XOR mask twice returns the original lane. -/
theorem butterfly_xor_involutive (mask i : Nat) :
    (i ^^^ mask) ^^^ mask = i := by
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- Injectivity: XOR with a fixed mask is injective on all lanes. -/
theorem butterfly_xor_injective (mask : Nat) :
    Function.Injective (fun i : Nat => i ^^^ mask) := by
  intro a b hab
  have h := congrArg (fun x => x ^^^ mask) hab
  simp [butterfly_xor_involutive] at h
  exact h

/-- Surjectivity on `Fin 32`: every target lane `j < 32` has a preimage `j ^^^ mask < 32`. -/
theorem butterfly_xor_surjective_fin32 (mask : Nat) (hm : isButterflyMask mask) :
    ∀ j : Nat, j < 32 → ∃ i : Nat, i < 32 ∧ i ^^^ mask = j := by
  intro j hj
  exact ⟨j ^^^ mask, butterfly_xor_lt_32 mask j hm hj, butterfly_xor_involutive mask j⟩

/-- No lane is paired with itself (derangement) because every butterfly mask is non-zero. -/
theorem butterfly_xor_no_fixed_point (mask i : Nat) (hm : isButterflyMask mask) :
    i ^^^ mask ≠ i := by
  intro h
  have h0 : (i ^^^ mask) ^^^ i = i ^^^ i := congrArg (fun x => x ^^^ i) h
  rw [Nat.xor_comm i mask, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at h0
  exact butterfly_mask_nonzero mask hm h0

/-- Complete Wave32 butterfly pairing as a bijection (injective and surjective) on `Fin 32`. -/
theorem butterfly_fin32_bijection (mask : Nat) (hm : isButterflyMask mask) :
    let f : Fin 32 → Fin 32 :=
      fun lane => ⟨lane.val ^^^ mask, butterfly_xor_lt_32 mask lane.val hm lane.isLt⟩
    Function.Injective f ∧ Function.Surjective f := by
  constructor
  · intro a b hab
    apply Fin.ext
    have hval : a.val ^^^ mask = b.val ^^^ mask := congrArg Fin.val hab
    exact butterfly_xor_injective mask hval
  · intro b
    refine ⟨⟨b.val ^^^ mask, butterfly_xor_lt_32 mask b.val hm b.isLt⟩, ?_⟩
    apply Fin.ext
    exact butterfly_xor_involutive mask b.val

/-! ## Section 2: VOPD Dual-Issue (`v_dual_fmac_f32`) throughput & pairing -/

def vopdFmasPerInstruction : Nat := 2
def flopsPerFma : Nat := 2

/-- A VOPD instruction issues 2 FMAs per cycle per Wave32: 2 * 32 * 2 = 128 FLOPs/cycle/SIMD. -/
def vopdFlopsPerCyclePerSimd : Nat :=
  vopdFmasPerInstruction * waveSize * flopsPerFma

theorem vopd_throughput_128_flops : vopdFlopsPerCyclePerSimd = 128 := by
  decide

/-- Dual-issue unrolled-by-2 Wave32 step width: 2 * 32 = 64 elements per iteration. -/
def dualIssueWave32Step : Nat := 2 * waveSize

theorem dual_issue_step_64 : dualIssueWave32Step = 64 := by
  decide

def hiddenK : Nat := 6656
def intermediateK : Nat := 19968

/-- Hidden dimension K = 6656 has zero tail remainder for dual-issue unrolled-by-2 Wave32 loops. -/
theorem hidden_k_mod_64 : hiddenK % dualIssueWave32Step = 0 := by
  decide

theorem hidden_k_div_64 : hiddenK / dualIssueWave32Step = 104 := by
  decide

theorem hidden_k_exact_factor : hiddenK = 104 * dualIssueWave32Step := by
  decide

/-- Intermediate dimension K = 19968 has zero tail remainder for dual-issue unrolled-by-2 Wave32 loops. -/
theorem intermediate_k_mod_64 : intermediateK % dualIssueWave32Step = 0 := by
  decide

theorem intermediate_k_div_64 : intermediateK / dualIssueWave32Step = 312 := by
  decide

theorem intermediate_k_exact_factor : intermediateK = 312 * dualIssueWave32Step := by
  decide

/-! ## Section 3: RDNA3 `v_wmma_f32_16x16x16_f16` VGPR occupancy ceiling -/

def wmmaM : Nat := 16
def wmmaN : Nat := 16
def wmmaK : Nat := 16

def wmmaAccVgprs : Nat := (wmmaM * wmmaN) / waveSize
def wmmaAVgprs : Nat := 8
def wmmaBVgprs : Nat := 8
def wmmaCoreVgprs : Nat := wmmaAccVgprs + wmmaAVgprs + wmmaBVgprs

theorem wmma_acc_vgprs_eq_8 : wmmaAccVgprs = 8 := by
  decide

theorem wmma_core_vgprs_eq_24 : wmmaCoreVgprs = 24 := by
  decide

/-- With up to 40 scratch/address VGPRs, total VGPRs stay within 64. -/
theorem wmma_total_vgprs_le_64 (scratch : Nat) (h : scratch ≤ 40) :
    wmmaCoreVgprs + scratch ≤ 64 := by
  simp [wmmaCoreVgprs, wmmaAccVgprs, wmmaAVgprs, wmmaBVgprs, wmmaM, wmmaN, waveSize]
  omega

def rdna3VgprsPerSimd : Nat := 1536
def rdna3VgprGranule : Nat := 24

/-- Rounds a requested VGPR count up to the RDNA3 allocation granule of 24 VGPRs. -/
def alignUpGranule (n g : Nat) : Nat :=
  ((n + g - 1) / g) * g

/-- 64 VGPRs rounded up to the RDNA3 24-VGPR granule allocates 72 VGPRs/wave. -/
theorem wmma_allocated_vgprs_eq_72 : alignUpGranule 64 rdna3VgprGranule = 72 := by
  decide

/-- Any total VGPR footprint <= 64 fits inside the 72-VGPR granule allocation. -/
theorem wmma_allocated_vgprs_le_72 (total : Nat) (h : total ≤ 64) :
    alignUpGranule total rdna3VgprGranule ≤ 72 := by
  unfold alignUpGranule rdna3VgprGranule
  omega

/-- At 72 VGPRs/wave on a 1536-VGPR SIMD, at least 8 waves fit concurrently (72 * 8 <= 1536). -/
theorem rdna3_wmma_occupancy_at_least_8_waves : 72 * 8 ≤ rdna3VgprsPerSimd := by
  decide

/-- In fact, the SIMD holds up to 21 waves of 72 VGPRs (72 * 21 = 1512 <= 1536 < 72 * 22). -/
theorem rdna3_wmma_max_waves_72_vgprs :
    rdna3VgprsPerSimd / 72 = 21 ∧ 21 ≥ 8 := by
  decide

/-- `v_wmma_f32_16x16x16_f16` performs 16 * 16 * 16 = 4096 MACs per instruction. -/
def wmmaMacsPerInstr : Nat := wmmaM * wmmaN * wmmaK

/-- Each MAC is 2 FLOPs, giving 8192 FLOPs per instruction. -/
def wmmaFlopsPerInstr : Nat := wmmaMacsPerInstr * 2

theorem wmma_macs_4096 : wmmaMacsPerInstr = 4096 := by
  decide

theorem wmma_flops_8192 : wmmaFlopsPerInstr = 8192 := by
  decide

/-! ## Section 4: Axiom audit -/

#print axioms wave32_butterfly_stages
#print axioms butterfly_mask_nonzero
#print axioms butterfly_mask_dvd_wave32
#print axioms butterfly_fin32_bijection
#print axioms butterfly_xor_no_fixed_point
#print axioms vopd_throughput_128_flops
#print axioms hidden_k_mod_64
#print axioms hidden_k_div_64
#print axioms intermediate_k_mod_64
#print axioms intermediate_k_div_64
#print axioms wmma_core_vgprs_eq_24
#print axioms wmma_total_vgprs_le_64
#print axioms wmma_allocated_vgprs_eq_72
#print axioms rdna3_wmma_occupancy_at_least_8_waves
#print axioms wmma_macs_4096
#print axioms wmma_flops_8192

end GlimmerPhase11Rdna3Isa
